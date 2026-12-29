/*
 * Cinder: engine/kernels/eagle3_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 & NVIDIA CUDA
 * device kernels for the EAGLE-3 speculative drafter (CPU reference:
 * engine/eagle3_model.cpp):
 *   - eagle3_concat_norm : fuse RMSNorm(embed, input_ln_w) and
 *                          RMSNorm(hidden, hidden_norm_w) into [n_rows, 2*H]
 *   - eagle3_kv_append   : write [n_rows, kv_dim] K/V into [kv_start .. kv_start + n_rows)
 *   - eagle3_causal_gqa  : online-softmax causal GQA over [0 .. kv_start + r] (head_dim <= 256)
 *   - eagle3_argmax_d2t  : on-device argmax over [draft_vocab_size] logits (-1 on non-finite)
 *                          + optional d2t lookup writing target token ID
 *
 * Hardware invariants:
 *   - CUDA-compatible under __CUDACC__.
 *   - Wave32 reductions exclusively via hip_common.hip (wave32_sum / wave32_max /
 *     wave32_argmax_lowidx); zero raw __shfl*.
 *   - Zero system-scope PCIe atomics; zero scratch bytes.
 */

#ifndef CINDER_EAGLE3_OPS_HIP
#define CINDER_EAGLE3_OPS_HIP

#include "hip/core/hip_common.hip"

/*
 * Fuse RMSNorm(emb, input_ln_w) and RMSNorm(hid, hidden_norm_w) into contiguous [n_rows, 2 * H].
 * Grid: (n_rows, 2, 1), Block: (256, 1, 1).
 *   blockIdx.y == 0 -> RMSNorm(emb, input_ln_w)    -> out[row * 2 * H + 0 .. H - 1]
 *   blockIdx.y == 1 -> RMSNorm(hid, hidden_norm_w) -> out[row * 2 * H + H .. 2 * H - 1]
 * hidden_norm_w (or input_ln_w) may be null (unit weight).
 */
extern "C" __global__ __launch_bounds__(256) void eagle3_concat_norm(const float *emb,
								     const float *hid,
								     const float *input_ln_w,
								     const float *hidden_norm_w,
								     float       *out,
								     uint32_t     n_rows,
								     uint32_t     H,
								     float        eps)
{
	const uint32_t row     = blockIdx.x;
	const uint32_t half_id = blockIdx.y;
	if (row >= n_rows || half_id >= 2u || H == 0u)
		return;

	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	const float *src = (half_id == 0u)
				   ? (emb + static_cast<uint64_t>(row) * H)
				   : (hid + static_cast<uint64_t>(row) * H);
	const float *w   = (half_id == 0u) ? input_ln_w : hidden_norm_w;
	float       *dst = out + (static_cast<uint64_t>(row) * 2ull + half_id) * H;

	float ss = 0.0f;
	for (uint32_t i = tid; i < H; i += tg_size) {
		const float v = src[i];
		ss            = fmaf(v, v, ss);
	}
	ss = wave32_sum(ss);

	__shared__ float sh_sum[32];
	if (lane == 0u)
		sh_sum[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float val = (lane < n_warps) ? sh_sum[lane] : 0.0f;
		val       = wave32_sum(val);
		if (lane == 0u)
			sh_sum[0] = rsqrtf(val / static_cast<float>(H) + eps);
	}
	__syncthreads();

	const float inv = sh_sum[0];
	if (w != nullptr) {
		for (uint32_t i = tid; i < H; i += tg_size)
			dst[i] = src[i] * inv * w[i];
	} else {
		for (uint32_t i = tid; i < H; i += tg_size)
			dst[i] = src[i] * inv;
	}
}

/*
 * Append [n_rows, kv_dim] K/V rows into linear EAGLE-3 KV cache at [kv_start .. kv_start + n_rows).
 * Grid: (ceil(n_rows * kv_dim / 256), 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void eagle3_kv_append(const float *k_src,
								   const float *v_src,
								   float       *k_cache,
								   float       *v_cache,
								   uint32_t     n_rows,
								   uint32_t     kv_dim,
								   uint32_t     kv_start)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_rows) * kv_dim;
	if (gid >= total)
		return;
	const uint64_t dst = static_cast<uint64_t>(kv_start) * kv_dim + gid;
	k_cache[dst]       = k_src[gid];
	v_cache[dst]       = v_src[gid];
}

/*
 * Causal GQA over EAGLE-3 KV cache [0 .. kv_start + r] using tiled online softmax.
 * Grid: (n_head, n_rows, 1), Block: (256, 1, 1); requires head_dim <= 256, n_kv > 0.
 * Uses zero dynamic shared memory and zero scratch bytes regardless of k_len.
 */
extern "C" __global__ __launch_bounds__(256) void eagle3_causal_gqa(const float *q,
								    const float *k_cache,
								    const float *v_cache,
								    float       *out,
								    uint32_t     n_rows,
								    uint32_t     n_head,
								    uint32_t     n_kv,
								    uint32_t     head_dim,
								    uint32_t     kv_start)
{
	const uint32_t head = blockIdx.x;
	const uint32_t r    = blockIdx.y;
	if (head >= n_head || r >= n_rows || head_dim == 0u || head_dim > 256u || n_kv == 0u)
		return;

	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t kh      = head / (n_head / n_kv);
	const uint32_t q_dim   = n_head * head_dim;
	const uint32_t kv_dim  = n_kv * head_dim;
	const uint32_t k_len   = kv_start + r + 1u;
	const float    scale   = 1.0f / sqrtf(static_cast<float>(head_dim));

	constexpr uint32_t kTileK = 32u;
	__shared__ float sh_q[256];
	__shared__ float sh_scores[kTileK];
	__shared__ float sh_m_prev;
	__shared__ float sh_m_cur;
	__shared__ float sh_alpha;
	__shared__ float sh_l_acc;

	const float *qh = q + (static_cast<uint64_t>(r) * q_dim + static_cast<uint64_t>(head) * head_dim);
	for (uint32_t d = tid; d < head_dim; d += blockDim.x)
		sh_q[d] = qh[d];
	if (tid == 0u) {
		sh_m_prev = -INFINITY;
		sh_l_acc  = 0.0f;
	}
	__syncthreads();

	float acc_o = 0.0f;

	for (uint32_t t0 = 0u; t0 < k_len; t0 += kTileK) {
		const uint32_t tile_len = (k_len - t0 < kTileK) ? (k_len - t0) : kTileK;

		for (uint32_t k_off = warp; k_off < tile_len; k_off += n_warps) {
			const float *kp = k_cache + static_cast<uint64_t>(t0 + k_off) * kv_dim +
					  static_cast<uint64_t>(kh) * head_dim;
			float dot = 0.0f;
			for (uint32_t d = lane; d < head_dim; d += 32u)
				dot = fmaf(sh_q[d], kp[d], dot);
			dot = wave32_sum(dot);
			if (lane == 0u)
				sh_scores[k_off] = dot * scale;
		}
		__syncthreads();

		if (warp == 0u) {
			const float s_val  = (lane < tile_len) ? sh_scores[lane] : -INFINITY;
			const float m_tile = wave32_max(s_val);
			if (lane == 0u) {
				const float m_prev = sh_m_prev;
				const float m_new  = fmaxf(m_prev, m_tile);
				sh_alpha           = (m_new > -INFINITY && m_prev > -INFINITY)
							     ? expf(m_prev - m_new)
							     : 0.0f;
				sh_m_prev          = m_new;
				sh_m_cur           = m_new;
			}
		}
		__syncthreads();

		const float m_cur = sh_m_cur;
		const float alpha = sh_alpha;
		if (warp == 0u) {
			const float w = (lane < tile_len && m_cur > -INFINITY)
						? expf(sh_scores[lane] - m_cur)
						: 0.0f;
			if (lane < tile_len)
				sh_scores[lane] = w;
			const float l_tile = wave32_sum(w);
			if (lane == 0u)
				sh_l_acc = sh_l_acc * alpha + l_tile;
		}
		__syncthreads();

		if (tid < head_dim) {
			acc_o *= alpha;
			for (uint32_t k_off = 0u; k_off < tile_len; k_off++) {
				const float *vp = v_cache + static_cast<uint64_t>(t0 + k_off) * kv_dim +
						  static_cast<uint64_t>(kh) * head_dim;
				acc_o = fmaf(sh_scores[k_off], vp[tid], acc_o);
			}
		}
		__syncthreads();
	}

	if (tid < head_dim) {
		const float l_acc = sh_l_acc;
		out[static_cast<uint64_t>(r) * q_dim + static_cast<uint64_t>(head) * head_dim + tid] =
			(l_acc > 0.0f) ? (acc_o / l_acc) : 0.0f;
	}
}

/*
 * On-device argmax over logits[0 .. draft_vocab_size - 1] with optional d2t lookup.
 * Writes -1 to out_tok[0] (and 0 to next_tok[0] if non-null) on any non-finite logit
 * or out-of-range mapped token ID; otherwise writes the winning target token ID to both
 * out_tok[0] and next_tok[0]. Ties break to the lowest draft index.
 * Grid: (1, 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void eagle3_argmax_d2t(const float   *logits,
								    const int32_t *d2t,
								    int32_t       *out_tok,
								    int32_t       *next_tok,
								    uint32_t       draft_vocab_size,
								    uint32_t       vocab_size)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	float    best_v   = -INFINITY;
	uint32_t best_i   = 0xFFFFFFFFu;
	uint32_t local_nf = 0u;

	for (uint32_t v = tid; v < draft_vocab_size; v += blockDim.x) {
		const float lg = logits[v];
		if (!isfinite(lg)) {
			local_nf = 1u;
		} else if (lg > best_v || (lg == best_v && v < best_i)) {
			best_v = lg;
			best_i = v;
		}
	}

	wave32_argmax_lowidx(best_v, best_i);
	const float nf_sum = wave32_sum(static_cast<float>(local_nf));

	__shared__ float    sh_v[8];
	__shared__ uint32_t sh_i[8];
	__shared__ uint32_t sh_nf[8];
	if (lane == 0u) {
		sh_v[warp]  = best_v;
		sh_i[warp]  = best_i;
		sh_nf[warp] = (nf_sum > 0.0f) ? 1u : 0u;
	}
	__syncthreads();

	if (tid == 0u) {
		uint32_t any_nf = 0u;
		float    bv     = -INFINITY;
		uint32_t bi     = 0xFFFFFFFFu;
		for (uint32_t w = 0u; w < n_warps; w++) {
			any_nf |= sh_nf[w];
			if (sh_i[w] != 0xFFFFFFFFu &&
			    (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi) || bi == 0xFFFFFFFFu)) {
				bv = sh_v[w];
				bi = sh_i[w];
			}
		}
		int32_t tok = -1;
		if (any_nf == 0u && bi != 0xFFFFFFFFu && bi < draft_vocab_size) {
			const int32_t mapped = d2t ? d2t[bi] : static_cast<int32_t>(bi);
			if (mapped >= 0 && static_cast<uint32_t>(mapped) < vocab_size)
				tok = mapped;
		}
		out_tok[0] = tok;
		if (next_tok != nullptr)
			next_tok[0] = (tok >= 0) ? tok : 0;
	}
}

#endif /* CINDER_EAGLE3_OPS_HIP */
