/*
 * Cinder: kernels/hip/models/dflash2_ops.hip
 *
 * DFlash2 block-diffusion speculative drafter kernels for HIP/CUDA.
 */
#ifndef CINDER_HIP_DFLASH2_OPS_HIP
#define CINDER_HIP_DFLASH2_OPS_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* DFlash2 block-diffusion drafter (CPU reference: engine/dflash2_model.cpp)   */
/*                                                                            */
/*   dflash2_capture_tap       one d_model-wide row block (a target layer's    */
/*                             residual, or an mHC trunk's hc_attn readout)    */
/*                             -> one tap column block of the                  */
/*                             [n_tokens, n_taps * d] tap staging buffer       */
/*   dflash2_head_norm_rope    per-head optional RMSNorm + NeoX RoPE (Q, K)    */
/*   dflash2_ring_store        scatter context K / V rows into the KV ring     */
/*   dflash2_causal_conv       one side of the linear DFlashGroupedConv        */
/*   dflash2_sw_gqa_attn       sliding-window GQA over the ring plus the       */
/*                             draft block (bidirectional, or rows [0, b])     */
/*   dflash2_selector_topk     per-position top-K of the raw backbone logits   */
/*   dflash2_selector_greedy   anchor-seeded greedy bilinear candidate walk    */
/*                                                                            */
/* Wave32 reductions only, no atomics. The host (HipBackend::load_dflash2_     */
/* drafter) rejects checkpoints beyond the compile-time limits below.          */
/* -------------------------------------------------------------------------- */

constexpr uint32_t kDflash2MaxTopK = 32u;

/*
 * Tap column block of one target layer: taps[t][col_offset + c] = hidden[t][c] for a d_model-wide [n_tokens, d_model] source.
 */
extern "C" __global__ __launch_bounds__(256) void dflash2_capture_tap(const float *hidden,
								      float       *taps,
								      uint32_t     n_tokens,
								      uint32_t     d_model,
								      uint32_t     row_stride,
								      uint32_t     col_offset)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * d_model;
	if (gid >= total)
		return;
	const uint64_t t = gid / d_model;
	const uint64_t c = gid - t * d_model;
	taps[t * row_stride + col_offset + c] = hidden[gid];
}

/*
 * x[row][head][:] = rope_neox(rmsnorm(x[row][head][:], norm_w), pos0 + row), in place.
 * norm_w may be null (no per-head norm). Grid: (n_heads, n_rows, 1), Block: (128, 1, 1); head_dim <= 256, even.
 */
extern "C" __global__ __launch_bounds__(128) void dflash2_head_norm_rope(float       *x,
									  const float *norm_w,
									  uint32_t     n_heads,
									  uint32_t     head_dim,
									  float        eps,
									  uint32_t     pos0,
									  float        rope_theta)
{
	const uint32_t head    = blockIdx.x;
	const uint32_t row     = blockIdx.y;
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	float *v = x + (static_cast<uint64_t>(row) * n_heads + head) * head_dim;

	__shared__ float sh_v[256];
	__shared__ float sh_red[4];

	float ss = 0.0f;
	for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
		const float e = v[i];
		sh_v[i]       = e;
		ss            = fmaf(e, e, ss);
	}
	if (norm_w) {
		ss = wave32_sum(ss);
		if (lane == 0u)
			sh_red[warp] = ss;
		__syncthreads();
		float total = 0.0f;
		for (uint32_t w = 0u; w < n_warps; w++)
			total += sh_red[w];
		const float inv = 1.0f / sqrtf(total / static_cast<float>(head_dim) + eps);
		for (uint32_t i = tid; i < head_dim; i += blockDim.x)
			sh_v[i] = sh_v[i] * inv * norm_w[i];
	}
	__syncthreads();

	const uint32_t half = head_dim >> 1;
	const float    fpos = static_cast<float>(pos0 + row);
	for (uint32_t i = tid; i < half; i += blockDim.x) {
		const float freq = 1.0f / powf(rope_theta, 2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
		const float ang  = fpos * freq;
		const float c    = cosf(ang);
		const float s    = sinf(ang);
		const float x0   = sh_v[i];
		const float x1   = sh_v[i + half];
		v[i]             = x0 * c - x1 * s;
		v[i + half]      = x0 * s + x1 * c;
	}
}

/* Scatter n_rows K / V rows (already RoPE'd) into the ring: absolute position p lives in slot p % kv_cap. */
extern "C" __global__ __launch_bounds__(256) void dflash2_ring_store(const float *k_src,
								     const float *v_src,
								     float       *ring_k,
								     float       *ring_v,
								     uint32_t     n_rows,
								     uint32_t     kv_dim,
								     uint32_t     first_pos,
								     uint32_t     kv_cap)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_rows) * kv_dim;
	if (gid >= total)
		return;
	const uint32_t row  = static_cast<uint32_t>(gid / kv_dim);
	const uint32_t col  = static_cast<uint32_t>(gid - static_cast<uint64_t>(row) * kv_dim);
	const uint64_t slot = static_cast<uint64_t>((first_pos + row) % kv_cap);
	const uint64_t dst  = slot * kv_dim + col;
	ring_k[dst]         = k_src[gid];
	ring_v[dst]         = v_src[gid];
}

/*
 * One side of the linear DFlashGroupedConv of the draft block rows (dflash2_conv_apply in dflash2_model.cpp):
 *   out[t][c] = sum_{k = 0 .. min(taps - 1, t)} (base[side][k][c] + coeffs[t][side][k][c / group_size]) * src[t - k][c]
 * coeffs is the [block_rows, 2 * taps * n_groups] projection of the sublayer input (layout [side][tap][group] per
 * row), base the [2, taps, hidden] F32 base kernel; side 0 filters the sublayer input, side 1 its output. Taps never
 * cross the block start. Grid: (ceil(hidden / 256), block_rows, 1), Block: (256, 1, 1). Out-of-place: src != out.
 */
extern "C" __global__ __launch_bounds__(256) void dflash2_causal_conv(const float *src,
								      const float *coeffs,
								      const float *base,
								      float       *out,
								      uint32_t     hidden,
								      uint32_t     group_size,
								      uint32_t     taps,
								      uint32_t     side)
{
	const uint32_t t = blockIdx.y;
	const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= hidden)
		return;
	const uint64_t n_groups = (static_cast<uint64_t>(hidden) + group_size - 1u) / group_size;
	const uint64_t g        = c / group_size;
	const float   *cf       = coeffs + static_cast<uint64_t>(t) * 2ull * taps * n_groups +
				  static_cast<uint64_t>(side) * taps * n_groups + g;
	const float   *bs       = base + static_cast<uint64_t>(side) * taps * hidden + c;

	float acc = 0.0f;
	for (uint32_t k = 0u; k < taps && k <= t; k++) {
		const float kernel = bs[static_cast<uint64_t>(k) * hidden] + cf[static_cast<uint64_t>(k) * n_groups];
		acc                = fmaf(kernel, src[static_cast<uint64_t>(t - k) * hidden + c], acc);
	}
	out[static_cast<uint64_t>(t) * hidden + c] = acc;
}

/*
 * Sliding-window GQA of one draft-block row b and head: keys are the ring rows of absolute positions
 * [win_start, win_start + win_len) followed by the block rows (not cached): all block_rows of them (bidirectional) or,
 * with is_causal != 0, only the rows [0, b]. Grid: (n_head, block_rows, 1), Block: (256, 1, 1); head_dim <= 256,
 * Dynamic shared memory holds (win_len + block_rows) floats for the attention scores.
 */
extern "C" __global__ __launch_bounds__(256) void dflash2_sw_gqa_attn(const float *q,
								     const float *k_blk,
								     const float *v_blk,
								     const float *ring_k,
								     const float *ring_v,
								     float       *out,
								     uint32_t     block_rows,
								     uint32_t     n_head,
								     uint32_t     n_kv,
								     uint32_t     head_dim,
								     uint32_t     win_start,
								     uint32_t     win_len,
								     uint32_t     kv_cap,
								     uint32_t     sliding_window,
								     uint32_t     is_causal)
{
	const uint32_t head    = blockIdx.x;
	const uint32_t b       = blockIdx.y;
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t kh      = head / (n_head / n_kv);
	const uint32_t q_dim   = n_head * head_dim;
	const uint32_t kv_dim  = n_kv * head_dim;
	const uint32_t ctx_end = win_len + b + 1u;
	const uint32_t ctx_skip = (sliding_window > 0u && ctx_end > sliding_window)
					  ? min(win_len, ctx_end - sliding_window)
					  : 0u;
	const uint32_t row_win_start = win_start + ctx_skip;
	const uint32_t row_win_len   = win_len - ctx_skip;
	const uint32_t total   = row_win_len + ((is_causal != 0u) ? (b + 1u) : block_rows);

	__shared__ float sh_q[256];
	__shared__ float sh_red[32];
	extern __shared__ float sh_scores[];
	const float *qh = q + static_cast<uint64_t>(b) * q_dim + static_cast<uint64_t>(head) * head_dim;
	for (uint32_t d = tid; d < head_dim; d += blockDim.x)
		sh_q[d] = qh[d];
	__syncthreads();

	/* Scores: one wave per key, lanes stride the head dimension. */
	const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
	for (uint32_t idx = warp; idx < total; idx += n_warps) {
		const float *kp = (idx < row_win_len)
					  ? ring_k + static_cast<uint64_t>((row_win_start + idx) % kv_cap) * kv_dim
					  : k_blk + static_cast<uint64_t>(idx - row_win_len) * kv_dim;
		kp += static_cast<uint64_t>(kh) * head_dim;
		float dot = 0.0f;
		for (uint32_t d = lane; d < head_dim; d += 32u)
			dot = fmaf(sh_q[d], kp[d], dot);
		dot = wave32_sum(dot);
		if (lane == 0u)
			sh_scores[idx] = dot * scale;
	}
	__syncthreads();

	float m = -INFINITY;
	for (uint32_t idx = tid; idx < total; idx += blockDim.x)
		m = fmaxf(m, sh_scores[idx]);
	m = wave32_max(m);
	if (lane == 0u)
		sh_red[warp] = m;
	__syncthreads();
	float mx = sh_red[0];
	for (uint32_t w = 1u; w < n_warps; w++)
		mx = fmaxf(mx, sh_red[w]);

	float s = 0.0f;
	for (uint32_t idx = tid; idx < total; idx += blockDim.x) {
		const float e = expf(sh_scores[idx] - mx);
		sh_scores[idx] = e;
		s += e;
	}
	s = wave32_sum(s);
	if (lane == 0u)
		sh_red[16u + warp] = s;
	__syncthreads();
	float denom = 0.0f;
	for (uint32_t w = 0u; w < n_warps; w++)
		denom += sh_red[16u + w];
	const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

	if (tid < head_dim) {
		float acc = 0.0f;
		for (uint32_t idx = 0u; idx < total; idx++) {
			const float *vp = (idx < row_win_len)
						  ? ring_v + static_cast<uint64_t>((row_win_start + idx) % kv_cap) * kv_dim
						  : v_blk + static_cast<uint64_t>(idx - row_win_len) * kv_dim;
			acc = fmaf(sh_scores[idx], vp[static_cast<uint64_t>(kh) * head_dim + tid], acc);
		}
		out[static_cast<uint64_t>(b) * q_dim + static_cast<uint64_t>(head) * head_dim + tid] = acc * inv;
	}
}

/*
 * Per draft position: the K best tokens of the raw backbone logits by (logit descending, id ascending), written with
 * their logit as the unary score. out_tokens[p] receives the best one (the plain argmax draft when no selector runs).
 * Grid: (n_draft, 1, 1), Block: (256, 1, 1); K <= kDflash2MaxTopK <= V.
 */
extern "C" __global__ __launch_bounds__(256) void dflash2_selector_topk(const float *logits,
									 int32_t     *topk_ids,
									 float       *topk_unary,
									 int32_t     *out_tokens,
									 uint32_t     V,
									 uint32_t     K)
{
	const uint32_t p       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const float   *row     = logits + static_cast<uint64_t>(p) * V;

	__shared__ float    sh_f[8];
	__shared__ uint32_t sh_i[8];
	__shared__ uint32_t sh_nf[8];
	__shared__ float    sh_prev_v;
	__shared__ uint32_t sh_prev_i;
	__shared__ uint32_t sh_row_nf;

	if (tid == 0u) {
		sh_prev_v = INFINITY;
		sh_prev_i = 0u;
		sh_row_nf = 0u;
	}
	__syncthreads();

	for (uint32_t k = 0u; k < K; k++) {
		const float    prev_v   = sh_prev_v;
		const uint32_t prev_i   = sh_prev_i;
		float          best_v   = -INFINITY;
		uint32_t       best_i   = 0xFFFFFFFFu;
		uint32_t       local_nf = 0u;
		for (uint32_t v = tid; v < V; v += blockDim.x) {
			const float lg = row[v];
			if (k == 0u && !isfinite(lg))
				local_nf = 1u;
			/* strictly after the previous winner in (logit descending, id ascending) order */
			const bool after = (k == 0u) || (lg < prev_v) || (lg == prev_v && v > prev_i);
			if (after && isfinite(lg) && (lg > best_v || (lg == best_v && v < best_i))) {
				best_v = lg;
				best_i = v;
			}
		}
		wave32_argmax_lowidx(best_v, best_i);
		if (k == 0u) {
			const float nf_sum = wave32_sum(static_cast<float>(local_nf));
			if (lane == 0u)
				sh_nf[warp] = (nf_sum > 0.0f) ? 1u : 0u;
		}
		if (lane == 0u) {
			sh_f[warp] = best_v;
			sh_i[warp] = best_i;
		}
		__syncthreads();
		if (tid == 0u) {
			if (k == 0u) {
				uint32_t any_nf = 0u;
				for (uint32_t w = 0u; w < n_warps; w++)
					any_nf |= sh_nf[w];
				sh_row_nf = any_nf;
			}
			float    bv = sh_f[0];
			uint32_t bi = sh_i[0];
			for (uint32_t w = 1u; w < n_warps; w++) {
				if (sh_f[w] > bv || (sh_f[w] == bv && sh_i[w] < bi)) {
					bv = sh_f[w];
					bi = sh_i[w];
				}
			}
			const bool bad_row = (sh_row_nf != 0u) || (k == 0u && bi == 0xFFFFFFFFu);
			if (bad_row) {
				topk_ids[static_cast<uint64_t>(p) * K + k]   = (k == 0u) ? -1 : 0;
				topk_unary[static_cast<uint64_t>(p) * K + k] = -INFINITY;
				if (k == 0u)
					out_tokens[p] = -1;
				sh_prev_v = -INFINITY;
				sh_prev_i = 0u;
			} else {
				if (bi == 0xFFFFFFFFu) {
					bi = 0u;
					bv = -INFINITY;
				}
				topk_ids[static_cast<uint64_t>(p) * K + k]   = static_cast<int32_t>(bi);
				topk_unary[static_cast<uint64_t>(p) * K + k] = bv;
				if (k == 0u)
					out_tokens[p] = static_cast<int32_t>(bi);
				sh_prev_v = bv;
				sh_prev_i = bi;
			}
		}
		__syncthreads();
	}
}

/* sum_r pred_cb[pred_tok][r] * hp[r] * succ_cb[succ_tok][r]; every lane of the wave calls it, lane 0 holds the sum */
__device__ __forceinline__ float dflash2_bilinear(const uint16_t *pred_cb,
						  const uint16_t *succ_cb,
						  const float    *hp,
						  uint32_t        pred_tok,
						  uint32_t        succ_tok,
						  uint32_t        R,
						  uint32_t        lane)
{
	const uint16_t *pr  = pred_cb + static_cast<uint64_t>(pred_tok) * R;
	const uint16_t *su  = succ_cb + static_cast<uint64_t>(succ_tok) * R;
	float           acc = 0.0f;
	for (uint32_t r = lane; r < R; r += 32u)
		acc += f16_bits_to_f32(pr[r]) * hp[r] * f16_bits_to_f32(su[r]);
	return wave32_sum(acc);
}

/*
 * Candidate selector (CandidateSelector.greedy_path): the walk is seeded with pred = anchor_token; at draft position p
 * the candidate j maximising unary[p][j] + bilinear(pred, id[p][j]) wins (the lowest j on ties), becomes out_tokens[p]
 * and the predecessor of position p + 1. Single workgroup. Grid: (1, 1, 1), Block: (256, 1, 1); K <= kDflash2MaxTopK.
 */
extern "C" __global__ __launch_bounds__(256) void dflash2_selector_greedy(const int32_t  *topk_ids,
									   const float    *topk_unary,
									   const float    *proj_h,
									   const uint16_t *pred_cb,
									   const uint16_t *succ_cb,
									   int32_t        *out_tokens,
									   int32_t         anchor_token,
									   uint32_t        n_draft,
									   uint32_t        K,
									   uint32_t        R)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	__shared__ float    sh_score[kDflash2MaxTopK];
	__shared__ uint32_t sh_pred;

	if (tid == 0u)
		sh_pred = static_cast<uint32_t>(anchor_token);
	__syncthreads();

	for (uint32_t p = 0u; p < n_draft; p++) {
		const float   *hp   = proj_h + static_cast<uint64_t>(p) * R;
		const int32_t *ids  = topk_ids + static_cast<uint64_t>(p) * K;
		if (ids[0] < 0) {
			if (tid == 0u)
				out_tokens[p] = -1;
			__syncthreads();
			continue;
		}
		const uint32_t pred = sh_pred;
		for (uint32_t j = warp; j < K; j += n_warps) {
			const float sc = dflash2_bilinear(pred_cb, succ_cb, hp, pred, static_cast<uint32_t>(ids[j]), R, lane);
			if (lane == 0u)
				sh_score[j] = topk_unary[static_cast<uint64_t>(p) * K + j] + sc;
		}
		__syncthreads();
		if (tid == 0u) {
			uint32_t best_j = 0u;
			float    best_s = -INFINITY;
			for (uint32_t j = 0u; j < K; j++) {
				if (sh_score[j] > best_s) {
					best_s = sh_score[j];
					best_j = j;
				}
			}
			const int32_t tok = ids[best_j];
			out_tokens[p]     = tok;
			sh_pred           = static_cast<uint32_t>(tok);
		}
		__syncthreads();
	}
}

#endif /* CINDER_HIP_DFLASH2_OPS_HIP */
