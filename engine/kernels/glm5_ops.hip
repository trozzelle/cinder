/*
 * Cinder: engine/kernels/glm5_ops.hip
 *
 * GLM-5.3-Flash (ArchKind::Glm5Next: generalized mHC, Kimi Delta Attention layers, DeepSeek Sparse Attention
 * layers over compressed MLA latent rows, noaux_tc MoE) kernels for AMD Radeon AI PRO R9700 (gfx1201, RDNA 4,
 * Wave32), matching the exact contract of the CPU oracle in engine/glm5_model.{h,cpp} and CpuRefBackend:
 *
 *   glm5_hc_mix_dot           per (token, projection row): fn . x of the flat hc-stream state and sum(x^2)
 *   glm5_hc_pre               RMS gates, pre / post / Sinkhorn-Knopp residual mix, stream collapse, layer RMSNorm
 *   glm5_hc_post              x_new[s] = post[s] * branch + sum_j comb[j][s] * x_old[j]   (in place)
 *
 *   kda_decay_gate            per-key-channel log-decay lower_bound * sigmoid(exp(a_log) * (f + dt_bias)), beta
 *   kda_conv_silu             causal depthwise convolution + SiLU of the q | k | v streams (+ history ring)
 *   kda_decode_step           delta-rule recurrence, token by token, state resident per wave row (+ history ring)
 *   kda_chunk_wy_prep         chunked (C = 32) WY form, stage 1: L2 norms, cumulative decay, the intra-chunk
 *                             decayed Gram matrices, forward substitution to W / U and the decayed q / k
 *   kda_chunk_wy_state        chunked WY form, stage 2: sequential chunk sweep over a [rows x key] state tile
 *   kda_o_norm_gate           per-head RMSNorm * sigmoid(g) output stage
 *
 *   dsa_k_norm_rope_commit    indexer key LayerNorm + RoPE, [key | pool gate] row commit
 *   dsa_kpool_compress        softmax-gated key pooling of completed kpool-token blocks (a one-key block is its own key)
 *   dsa_index_score           block scores sum_h w[h] * relu(q[h] . pool[b])
 *   dsa_topk_select           exact top-(topk / kpool) block selection (ties: lower block), ascending output
 *   mla_decode_sparse_splitk_p1 / p2
 *                             absorbed Split-K FlashDecoding over the selected blocks plus the tail tokens
 *
 *   glm5_moe_gather_rows      rows of x_norm routed to one expert (clamped-SwiGLU expert path)
 *   glm5_moe_scatter_add      out[token] += weight * expert_out[row]
 *   glm5_swiglu_limit_fused   clamped SwiGLU of a fused [gate | up] expert matmul output
 *
 * Weights: every matrix multiplication (q / k / v / f / g / b projections, indexer projections, MLA, experts) goes
 * through the HipQuantRegistry in engine/backend_hip.cpp; the kernels here only see FP32 activations and the small
 * FP32 side parameters (hc fn / base / scale, KDA conv taps, a_log, dt_bias, norms, key-pool ape).
 *
 * Dependencies: #included by r9700_ops.hip AFTER mla_ops.hip. It consumes (never redefines) MLA_MAX_KVL,
 * MLA_MAX_ROPE, MLA_KVL_REGS, MLA_ROPE_REGS and mla_latent_block from mla_ops.hip and the paged-KV helpers, activations
 * and Wave32 reductions of hip_common.hip (zero raw shuffles). Zero atomics on global or host-mapped memory: every
 * reduction is a wave32 shuffle through the shared helpers or an LDS barrier hand-off; the only atomics are LDS
 * histogram counters of dsa_topk_select.
 *
 * Launch contract (all kernels extern "C", plain scalar / pointer arguments; static LDS except where stated):
 *   glm5_hc_mix_dot           grid (rows, n_tokens), block 256
 *   glm5_hc_pre               grid (n_tokens), block 256
 *   glm5_hc_post              grid (ceil(dim / 256), n_tokens), block 256
 *   kda_decay_gate            grid (ceil(n_tokens * width / 256)), block 256
 *   kda_conv_silu             grid (ceil(width / 256), 3, batched ? n_items : 1), block 256
 *   kda_decode_step           grid (n_heads, batched ? n_items : 1), block 128
 *   kda_chunk_wy_prep         grid (n_chunks, n_heads), block 256
 *   kda_chunk_wy_state        grid (n_heads, ceil(head_dim / 16)), block 128
 *   kda_o_norm_gate           grid (n_heads, n_tokens), block 128
 *   dsa_k_norm_rope_commit    grid (n_tokens), block 256
 *   dsa_kpool_compress        grid (n_blocks), block 256
 *   dsa_index_score           grid (ceil(max_blocks / 64), n_items), block 256
 *   dsa_topk_select           grid (n_items), block 256
 *   mla_decode_sparse_splitk_p1  grid (n_heads, n_items, n_splits), block 128
 *   mla_decode_sparse_splitk_p2  grid (n_heads, n_items), block 128
 *   glm5_moe_gather_rows      grid (ceil(dim / 256), n_rows), block 256
 *   glm5_moe_scatter_add      grid (ceil(dim / 256), n_rows), block 256
 *   glm5_swiglu_limit_fused   grid (ceil(d_ff / 256), n_rows), block 256
 *
 * Kernel limits (checked by HipBackend::load_model, defended in-kernel by a block-uniform return):
 *   hc_mult <= GLM5_MAX_HC, KDA head_dim <= KDA_MAX_HD and conv history <= KDA_MAX_CONV_HIST,
 *   indexer head_dim <= DSA_MAX_HD, indexer heads <= DSA_MAX_HEADS, heads * head_dim <= DSA_MAX_QROW, kpool <= DSA_MAX_KPOOL,
 *   blocks per sequence <= DSA_MAX_BLOCKS, selected blocks <= DSA_MAX_BLOCKS, MLA limits of mla_ops.hip.
 */
#ifndef CINDER_GLM5_OPS_HIP
#define CINDER_GLM5_OPS_HIP

#include "hip_common.hip"

static constexpr uint32_t GLM5_MAX_HC       = 16u;   /* residual streams (the CPU oracle's kMaxHc) */
static constexpr uint32_t KDA_CHUNK         = 32u;   /* kKdaChunkSize */
static constexpr uint32_t KDA_MAX_HD        = 128u;  /* KDA head_dim: one wave32 holds <= 4 elements per lane */
static constexpr uint32_t KDA_MAX_CONV_HIST = 7u;    /* conv_kernel - 1 */
static constexpr uint32_t KDA_STATE_TILE_R  = 16u;   /* value rows of the state tile owned by one kda_chunk_wy_state workgroup */
static constexpr uint32_t KDA_HD_LDS        = KDA_MAX_HD + 1u;  /* odd LDS row stride: conflict-free column reads */
static constexpr uint32_t KDA_A_LDS         = KDA_CHUNK + 1u;
static constexpr uint32_t DSA_MAX_HD        = 256u;  /* indexer head_dim */
static constexpr uint32_t DSA_MAX_QROW      = 8192u; /* indexer heads * head_dim staged in LDS by dsa_index_score */
static constexpr uint32_t DSA_MAX_HEADS     = 64u;   /* indexer heads: one weight per head staged in LDS by dsa_index_score */
static constexpr uint32_t DSA_MAX_KPOOL     = 16u;   /* tokens pooled into one block */
static constexpr uint32_t DSA_MAX_BLOCKS    = 65536u;/* pooled blocks per sequence (bitmap words of dsa_topk_select) */
static constexpr uint32_t DSA_SCORE_BLOCKS  = 64u;   /* pooled blocks scored per dsa_index_score workgroup */
static constexpr uint32_t DSA_MAX_WORDS     = DSA_MAX_BLOCKS / 32u;

/* -------------------------------------------------------------------------- */
/* Generalized mHC (hc_mult residual streams, Sinkhorn-Knopp residual mixing)   */
/* -------------------------------------------------------------------------- */

/*
 * One (projection row m, token t) dot product of the flat stream state: dots[t][m] = sum_f fn[m][f] * x[t][f] for
 * f < flat = hc * dim. The workgroup of row 0 also writes sumsq[t] = sum_f x[t][f]^2, which glm5_hc_pre turns into the
 * RMS normalization of the whole mix (the projection is linear, so the scale commutes with the dot product).
 */
extern "C" __global__ __launch_bounds__(256) void glm5_hc_mix_dot(const float *x,
								  const float *fn,
								  float       *dots,
								  float       *sumsq,
								  uint32_t     n_tokens,
								  uint32_t     rows,
								  uint32_t     flat)
{
	const uint32_t m = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (m >= rows || t >= n_tokens)
		return; /* block-uniform */

	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	__shared__ float sh_dot[32];
	__shared__ float sh_ss[32];

	const float *xr = x + static_cast<uint64_t>(t) * static_cast<uint64_t>(flat);
	const float *wr = fn + static_cast<uint64_t>(m) * static_cast<uint64_t>(flat);

	float acc = 0.0f;
	float ss  = 0.0f;
	for (uint32_t i = tid; i < flat; i += blockDim.x) {
		const float xv = xr[i];
		acc = fmaf(xv, wr[i], acc);
		ss  = fmaf(xv, xv, ss);
	}
	acc = wave32_sum(acc);
	ss  = wave32_sum(ss);
	if (lane == 0u) {
		sh_dot[warp] = acc;
		sh_ss[warp]  = ss;
	}
	__syncthreads();

	if (warp == 0u) {
		float a = (lane < n_warps) ? sh_dot[lane] : 0.0f;
		float s = (lane < n_warps) ? sh_ss[lane] : 0.0f;
		a = wave32_sum(a);
		s = wave32_sum(s);
		if (lane == 0u) {
			dots[static_cast<uint64_t>(t) * static_cast<uint64_t>(rows) + m] = a;
			if (m == 0u)
				sumsq[t] = s;
		}
	}
}

/*
 * Per token (one workgroup): with mix = dots * rsqrt(sumsq / flat + rms_eps) and the layer's base / scale,
 *   pre[s]  = sigmoid(mix[s] * scale[0] + base[s]) + hc_eps
 *   post[s] = 2 * sigmoid(mix[hc + s] * scale[1] + base[hc + s])
 *   comb    = sinkhorn(mix[2 hc + i hc + j] * scale[2] + base[2 hc + i hc + j])   (row softmax + hc_eps, column
 *             normalization, then sinkhorn_iters - 1 further row / column rounds, each dividing by sum + hc_eps)
 * post | comb land in inject[t] (hc + hc * hc floats: exactly the record glm5_hc_post consumes); the streams collapse to
 * collapsed[d] = sum_s pre[s] * x[s][d] and the layer's RMSNorm (norm_w, rms_eps) produces x_norm[t].
 */
extern "C" __global__ __launch_bounds__(256) void glm5_hc_pre(const float *x,
							      const float *dots,
							      const float *sumsq,
							      const float *base,
							      const float *scale,
							      const float *norm_w,
							      float       *x_norm,
							      float       *inject,
							      uint32_t     n_tokens,
							      uint32_t     hc,
							      uint32_t     dim,
							      uint32_t     sinkhorn_iters,
							      float        hc_eps,
							      float        rms_eps)
{
	const uint32_t t = blockIdx.x;
	if (t >= n_tokens || hc == 0u || hc > GLM5_MAX_HC || dim == 0u)
		return; /* block-uniform */

	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t rows    = (2u + hc) * hc;
	const uint32_t flat    = hc * dim;
	const uint32_t rec_w   = hc + hc * hc;

	__shared__ float sh_pre[GLM5_MAX_HC];
	__shared__ float sh_post[GLM5_MAX_HC];
	__shared__ float sh_comb[GLM5_MAX_HC * GLM5_MAX_HC];
	__shared__ float sh_red[32];

	const float *drow = dots + static_cast<uint64_t>(t) * static_cast<uint64_t>(rows);
	if (tid == 0u) {
		const float inv_rms = rsqrtf(sumsq[t] / static_cast<float>(flat) + rms_eps);
		const float s0      = scale[0];
		const float s1      = scale[1];
		const float s2      = scale[2];
		for (uint32_t s = 0u; s < hc; s++) {
			sh_pre[s]  = sigmoid_f32(fmaf(drow[s] * inv_rms, s0, base[s])) + hc_eps;
			sh_post[s] = 2.0f * sigmoid_f32(fmaf(drow[hc + s] * inv_rms, s1, base[hc + s]));
		}
		for (uint32_t i = 0u; i < hc * hc; i++)
			sh_comb[i] = fmaf(drow[2u * hc + i] * inv_rms, s2, base[2u * hc + i]);

		for (uint32_t i = 0u; i < hc; i++) {
			float mx = -INFINITY;
			for (uint32_t j = 0u; j < hc; j++)
				mx = fmaxf(mx, sh_comb[i * hc + j]);
			float z = 0.0f;
			for (uint32_t j = 0u; j < hc; j++) {
				const float e = expf(sh_comb[i * hc + j] - mx);
				sh_comb[i * hc + j] = e;
				z += e;
			}
			for (uint32_t j = 0u; j < hc; j++)
				sh_comb[i * hc + j] = sh_comb[i * hc + j] / z + hc_eps;
		}
		if (sinkhorn_iters > 0u) {
			for (uint32_t it = 0u; it < sinkhorn_iters; it++) {
				if (it > 0u) {
					for (uint32_t i = 0u; i < hc; i++) {
						float rs = 0.0f;
						for (uint32_t j = 0u; j < hc; j++)
							rs += sh_comb[i * hc + j];
						for (uint32_t j = 0u; j < hc; j++)
							sh_comb[i * hc + j] /= rs + hc_eps;
					}
				}
				for (uint32_t j = 0u; j < hc; j++) {
					float cs = 0.0f;
					for (uint32_t i = 0u; i < hc; i++)
						cs += sh_comb[i * hc + j];
					for (uint32_t i = 0u; i < hc; i++)
						sh_comb[i * hc + j] /= cs + hc_eps;
				}
			}
		}
	}
	__syncthreads();

	float *rec = inject + static_cast<uint64_t>(t) * static_cast<uint64_t>(rec_w);
	for (uint32_t i = tid; i < rec_w; i += blockDim.x)
		rec[i] = (i < hc) ? sh_post[i] : sh_comb[i - hc];

	/* Collapse the streams by the pre gates; the collapsed row is staged in x_norm and normalized in place. */
	const float *xt = x + static_cast<uint64_t>(t) * static_cast<uint64_t>(flat);
	float       *yt = x_norm + static_cast<uint64_t>(t) * static_cast<uint64_t>(dim);
	float ss = 0.0f;
	for (uint32_t d = tid; d < dim; d += blockDim.x) {
		float c = 0.0f;
		for (uint32_t s = 0u; s < hc; s++)
			c = fmaf(sh_pre[s], xt[static_cast<uint64_t>(s) * static_cast<uint64_t>(dim) + d], c);
		yt[d] = c;
		ss    = fmaf(c, c, ss);
	}
	ss = wave32_sum(ss);
	if (lane == 0u)
		sh_red[warp] = ss;
	__syncthreads();
	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
		v = wave32_sum(v);
		if (lane == 0u)
			sh_red[0] = rsqrtf(v / static_cast<float>(dim) + rms_eps);
	}
	__syncthreads();

	const float inv = sh_red[0];
	for (uint32_t d = tid; d < dim; d += blockDim.x)
		yt[d] = yt[d] * inv * norm_w[d];
}

/*
 * x_new[t][s][d] = post[s] * branch[t][d] + sum_j comb[j][s] * x_old[t][j][d] for every stream s, in place: a thread owns
 * one (t, d) column across all streams and reads the whole old column before it writes any new one.
 */
extern "C" __global__ __launch_bounds__(256) void glm5_hc_post(float       *x,
							       const float *branch,
							       const float *inject,
							       uint32_t     n_tokens,
							       uint32_t     hc,
							       uint32_t     dim)
{
	const uint32_t t = blockIdx.y;
	const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= n_tokens || d >= dim || hc == 0u || hc > GLM5_MAX_HC)
		return;

	const float *rec = inject + static_cast<uint64_t>(t) * static_cast<uint64_t>(hc + hc * hc);
	float       *xt  = x + static_cast<uint64_t>(t) * static_cast<uint64_t>(hc) * static_cast<uint64_t>(dim);
	const float  b   = branch[static_cast<uint64_t>(t) * static_cast<uint64_t>(dim) + d];

	float col[GLM5_MAX_HC];
#pragma unroll
	for (uint32_t j = 0u; j < GLM5_MAX_HC; j++) {
		if (j < hc)
			col[j] = xt[static_cast<uint64_t>(j) * static_cast<uint64_t>(dim) + d];
	}
#pragma unroll
	for (uint32_t s = 0u; s < GLM5_MAX_HC; s++) {
		if (s < hc) {
			float acc = rec[s] * b;
#pragma unroll
			for (uint32_t j = 0u; j < GLM5_MAX_HC; j++) {
				if (j < hc)
					acc = fmaf(rec[hc + j * hc + s], col[j], acc);
			}
			xt[static_cast<uint64_t>(s) * static_cast<uint64_t>(dim) + d] = acc;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Kimi Delta Attention                                                         */
/* -------------------------------------------------------------------------- */

/*
 * In place: f_io[t][c] <- lower_bound * sigmoid(exp(a_log[c / head_dim]) * (f_io[t][c] + dt_bias[c])) (the per-channel
 * log-decay, <= 0) and b_io[t][h] <- sigmoid(b_io[t][h]) (the delta-rule step size beta).
 */
extern "C" __global__ __launch_bounds__(256) void kda_decay_gate(float       *f_io,
								 const float *dt_bias,
								 const float *a_log,
								 float       *b_io,
								 uint32_t     n_tokens,
								 uint32_t     n_heads,
								 uint32_t     head_dim,
								 float        lower_bound)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
			       static_cast<uint64_t>(threadIdx.x);
	const uint32_t width = n_heads * head_dim;
	if (gid < static_cast<uint64_t>(n_tokens) * width) {
		const uint32_t c    = static_cast<uint32_t>(gid % width);
		const float    rate = expf(a_log[c / head_dim]);
		f_io[gid] = lower_bound * sigmoid_f32(rate * (f_io[gid] + dt_bias[c]));
	}
	if (gid < static_cast<uint64_t>(n_tokens) * n_heads)
		b_io[gid] = sigmoid_f32(b_io[gid]);
}

/*
 * Causal depthwise convolution + SiLU of the three projection streams (s = 0 q, 1 k, 2 v; channel ch = s * width + c):
 *   y = silu(sum_{j < K} w[ch][j] * input_{t - (K - 1 - j)}[ch])      input_{i < 0} = the carried history, oldest first.
 * x / y hold the streams [s][stream_stride elements][...] with rows [n_tokens][width]; the state is [3 * width][K - 1]
 * per slot. Unbatched, the n_items tokens run in order for slot_id and the history after each is optionally recorded
 * (slot hist_slot_offset + t of the [3 * width][K - 1] ring, while < max_hist_slots); batched, item i is one token of
 * slot slot_ids[i].
 */
extern "C" __global__ __launch_bounds__(256) void kda_conv_silu(const float    *x,
								const float    *conv_w,
								float          *conv_state,
								float          *y,
								float          *hist_conv,
								const uint32_t *slot_ids,
								uint32_t        n_items,
								uint32_t        width,
								uint32_t        conv_k,
								uint32_t        slot_id,
								uint32_t        stream_stride,
								uint32_t        is_batched,
								uint32_t        record_history,
								uint32_t        max_hist_slots,
								uint32_t        hist_slot_offset)
{
	const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t s = blockIdx.y;
	const uint32_t hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	if (c >= width || s >= 3u || conv_k == 0u || hist > KDA_MAX_CONV_HIST)
		return;

	const uint32_t  ch          = s * width + c;
	const uint64_t  slot_stride = static_cast<uint64_t>(3u) * static_cast<uint64_t>(width) * static_cast<uint64_t>(hist);
	const uint32_t  slot        = (is_batched != 0u) ? slot_ids[blockIdx.z] : slot_id;
	float          *cs_dev      = conv_state + static_cast<uint64_t>(slot) * slot_stride +
				      static_cast<uint64_t>(ch) * static_cast<uint64_t>(hist);
	const float    *wc          = conv_w + static_cast<uint64_t>(ch) * static_cast<uint64_t>(conv_k);
	const float    *xs          = x + static_cast<uint64_t>(s) * static_cast<uint64_t>(stream_stride);
	float          *ys          = y + static_cast<uint64_t>(s) * static_cast<uint64_t>(stream_stride);

	float cs[KDA_MAX_CONV_HIST];
	float w[KDA_MAX_CONV_HIST + 1u];
#pragma unroll
	for (uint32_t j = 0u; j < KDA_MAX_CONV_HIST; j++)
		cs[j] = (j < hist) ? cs_dev[j] : 0.0f;
#pragma unroll
	for (uint32_t j = 0u; j <= KDA_MAX_CONV_HIST; j++)
		w[j] = (j < conv_k) ? wc[j] : 0.0f;

	const uint32_t t_first = (is_batched != 0u) ? blockIdx.z : 0u;
	const uint32_t t_last  = (is_batched != 0u) ? (blockIdx.z + 1u) : n_items;
	for (uint32_t t = t_first; t < t_last; t++) {
		const uint64_t idx   = static_cast<uint64_t>(t) * static_cast<uint64_t>(width) + c;
		const float    x_cur = xs[idx];
		float          acc   = 0.0f;
#pragma unroll
		for (uint32_t j = 0u; j < KDA_MAX_CONV_HIST; j++) {
			if (j < hist)
				acc = fmaf(cs[j], w[j], acc);
		}
		acc = fmaf(x_cur, w[hist], acc);
#pragma unroll
		for (uint32_t j = 0u; j + 1u < KDA_MAX_CONV_HIST; j++) {
			if (j + 1u < hist)
				cs[j] = cs[j + 1u];
		}
		if (hist > 0u)
			cs[hist - 1u] = x_cur;
		ys[idx] = silu_f32(acc);

		const uint32_t hslot = hist_slot_offset + t;
		if (is_batched == 0u && record_history != 0u && hslot < max_hist_slots && hist > 0u) {
			float *hs = hist_conv + static_cast<uint64_t>(hslot) * slot_stride + static_cast<uint64_t>(ch) * hist;
			for (uint32_t j = 0u; j < hist; j++)
				hs[j] = cs[j];
		}
	}
	for (uint32_t j = 0u; j < hist; j++)
		cs_dev[j] = cs[j];
}

/*
 * The single-token delta rule per head h (S = state[h] is [value row][key], q / k L2-normalized, q also scaled):
 *   S[:, d] *= exp(g_log[h][d]);  kv = S k;  delta = (v - kv) * beta[h];  S += delta (x) k;  y = S q.
 * q_conv / k_conv / v_conv are the raw convolved streams [n_tokens][width]; the per-head L2 norms (eps) happen here.
 * One workgroup per (head, item); each of its 4 waves owns value rows wave, wave + 4, ...: the lanes stride the key
 * dimension (<= 4 elements each) and every row reduces through the shared wave32 helpers. Unbatched, the n_items tokens
 * of slot_id run in order and the post-token state is optionally recorded (slot hist_slot_offset + t of the history
 * ring, while < max_hist_slots); batched, item i is a single token of slot slot_ids[i].
 */
extern "C" __global__ __launch_bounds__(128) void kda_decode_step(const float    *q_conv,
								  const float    *k_conv,
								  const float    *v_conv,
								  const float    *g_log,
								  const float    *beta,
								  uint8_t        *state,
								  float          *y,
								  uint8_t        *hist_s,
								  const uint32_t *slot_ids,
								  uint32_t        n_items,
								  uint32_t        n_heads,
								  uint32_t        head_dim,
								  uint32_t        slot_id,
								  uint32_t        is_batched,
								  uint32_t        record_history,
								  uint32_t        max_hist_slots,
								  uint32_t        hist_slot_offset,
								  float           q_scale,
								  float           eps,
								  uint32_t        state_is_bf16)
{
	const uint32_t h = blockIdx.x;
	if (h >= n_heads || head_dim == 0u || head_dim > KDA_MAX_HD || blockDim.x != 128u)
		return; /* block-uniform */

	const uint32_t tid        = threadIdx.x;
	const uint32_t warp       = tid >> 5;
	const uint32_t lane       = tid & 31u;
	const uint32_t width      = n_heads * head_dim;
	const uint64_t elem_bytes = (state_is_bf16 != 0u) ? 2ull : 4ull;
	const uint64_t head_sz    = static_cast<uint64_t>(head_dim) * static_cast<uint64_t>(head_dim);
	const uint64_t slot_sz    = static_cast<uint64_t>(n_heads) * head_sz;
	const uint32_t slot       = (is_batched != 0u) ? slot_ids[blockIdx.y] : slot_id;
	uint8_t       *S          = state + (static_cast<uint64_t>(slot) * slot_sz +
					     static_cast<uint64_t>(h) * head_sz) * elem_bytes;
	__shared__ float sh_q[KDA_MAX_HD];
	__shared__ float sh_k[KDA_MAX_HD];
	__shared__ float sh_dec[KDA_MAX_HD];
	__shared__ float sh_red[2][4];

	const uint32_t t_first = (is_batched != 0u) ? blockIdx.y : 0u;
	const uint32_t t_last  = (is_batched != 0u) ? (blockIdx.y + 1u) : n_items;
	for (uint32_t t = t_first; t < t_last; t++) {
		const uint64_t row = static_cast<uint64_t>(t) * static_cast<uint64_t>(width) +
				     static_cast<uint64_t>(h) * static_cast<uint64_t>(head_dim);

		float q_ss = 0.0f;
		float k_ss = 0.0f;
		for (uint32_t i = tid; i < head_dim; i += 128u) {
			const float qv = q_conv[row + i];
			const float kv = k_conv[row + i];
			sh_q[i]   = qv;
			sh_k[i]   = kv;
			sh_dec[i] = expf(g_log[row + i]);
			q_ss      = fmaf(qv, qv, q_ss);
			k_ss      = fmaf(kv, kv, k_ss);
		}
		q_ss = wave32_sum(q_ss);
		k_ss = wave32_sum(k_ss);
		if (lane == 0u) {
			sh_red[0][warp] = q_ss;
			sh_red[1][warp] = k_ss;
		}
		__syncthreads();
		const float q_inv = rsqrtf(sh_red[0][0] + sh_red[0][1] + sh_red[0][2] + sh_red[0][3] + eps) * q_scale;
		const float k_inv = rsqrtf(sh_red[1][0] + sh_red[1][1] + sh_red[1][2] + sh_red[1][3] + eps);
		for (uint32_t i = tid; i < head_dim; i += 128u) {
			sh_q[i] *= q_inv;
			sh_k[i] *= k_inv;
		}
		__syncthreads();

		const float b = beta[static_cast<uint64_t>(t) * n_heads + h];
		const uint32_t hslot = hist_slot_offset + t;
		const bool     rec   = (is_batched == 0u && record_history != 0u && hslot < max_hist_slots);
		uint8_t *H = rec ? (hist_s + (static_cast<uint64_t>(hslot) * slot_sz +
					      static_cast<uint64_t>(h) * head_sz) * elem_bytes) : nullptr;

		for (uint32_t r = warp; r < head_dim; r += 4u) { /* wave-uniform */
			float sd[4];
			float kvp = 0.0f;
#pragma unroll
			for (uint32_t i = 0u; i < 4u; i++) {
				const uint32_t d = lane + 32u * i;
				sd[i] = (d < head_dim)
						? state_load_f32(S, static_cast<uint64_t>(r) * head_dim + d, state_is_bf16) * sh_dec[d]
						: 0.0f;
				kvp   = fmaf(sd[i], (d < head_dim) ? sh_k[d] : 0.0f, kvp);
			}
			const float kv    = wave32_sum_all(kvp);
			const float delta = (v_conv[row + r] - kv) * b;
			float       yp    = 0.0f;
#pragma unroll
			for (uint32_t i = 0u; i < 4u; i++) {
				const uint32_t d = lane + 32u * i;
				if (d < head_dim) {
					const float    sn  = fmaf(delta, sh_k[d], sd[i]);
					const uint64_t idx = static_cast<uint64_t>(r) * head_dim + d;
					state_store_f32(S, idx, sn, state_is_bf16);
					if (rec)
						state_store_f32(H, idx, sn, state_is_bf16);
					yp = fmaf(sn, sh_q[d], yp);
				}
			}
			yp = wave32_sum(yp);
			if (lane == 0u)
				y[row + r] = yp;
		}
		__syncthreads();
	}
}

/*
 * Chunked (C = 32) WY form of the same recurrence, stage 1: one workgroup per (chunk, head), independent across chunks.
 * With G the cumulative log-decay inside the chunk (G_t = sum_{i <= t} g_i, per key channel), q^ / k^ the L2-normalized
 * (q additionally scaled) rows and L the chunk length:
 *   A[t][i]  = sum_d k^_t[d] k^_i[d] exp(G_t[d] - G_i[d])            i < t
 *   Aq[t][i] = sum_d q^_t[d] k^_i[d] exp(G_t[d] - G_i[d])            i <= t
 *   W_t = beta_t (k^_t exp(G_t) - sum_{i<t} A[t][i] W_i),  U_t = beta_t (v_t - sum_{i<t} A[t][i] U_i)
 * The sweep of stage 2 needs W, U, Aq, q~_t = q^_t exp(G_t), k~_t = k^_t exp(G_{L-1} - G_t) and exp(G_{L-1}); they go to
 * head-major scratch: w / u / qd / kd [h][t][head_dim], aq [h][t][32] (zero above the diagonal), gl [h][chunk][head_dim].
 * Every exponent is a difference of cumulative decays (<= 0), so nothing overflows however negative the gate bound is.
 */
extern "C" __global__ __launch_bounds__(256) void kda_chunk_wy_prep(const float *q_conv,
								    const float *k_conv,
								    const float *v_conv,
								    const float *g_log,
								    const float *beta,
								    float       *w_out,
								    float       *u_out,
								    float       *qd_out,
								    float       *kd_out,
								    float       *aq_out,
								    float       *gl_out,
								    uint32_t     n_tokens,
								    uint32_t     n_chunks,
								    uint32_t     n_heads,
								    uint32_t     head_dim,
								    float        q_scale,
								    float        eps)
{
	const uint32_t c = blockIdx.x;
	const uint32_t h = blockIdx.y;
	if (c >= n_chunks || h >= n_heads || head_dim == 0u || head_dim > KDA_MAX_HD || blockDim.x != 256u)
		return; /* block-uniform */
	const uint32_t c0 = c * KDA_CHUNK;
	if (c0 >= n_tokens)
		return;
	const uint32_t L = (n_tokens - c0 < KDA_CHUNK) ? (n_tokens - c0) : KDA_CHUNK;

	__shared__ float sh_k[KDA_CHUNK * KDA_HD_LDS];
	__shared__ float sh_G[KDA_CHUNK * KDA_HD_LDS];
	__shared__ float sh_A[KDA_CHUNK * KDA_A_LDS];
	__shared__ float sh_Aq[KDA_CHUNK * KDA_A_LDS];
	__shared__ float sh_beta[KDA_CHUNK];
	const uint32_t tid   = threadIdx.x;
	const uint32_t warp  = tid >> 5;
	const uint32_t lane  = tid & 31u;
	const uint32_t width = n_heads * head_dim;
	const uint64_t hcol  = static_cast<uint64_t>(h) * static_cast<uint64_t>(head_dim);
	const uint64_t head_tok = static_cast<uint64_t>(h) * static_cast<uint64_t>(n_tokens);

	float q_hat[4][4] = {};

	/* 1. L2-normalize q (scaled) and k, one wave per token. */
	for (uint32_t m = 0u, i = warp; i < L; i += 8u, m++) {
		const uint64_t row = static_cast<uint64_t>(c0 + i) * static_cast<uint64_t>(width) + hcol;
		float qv[4];
		float kv[4];
		float q_ss = 0.0f;
		float k_ss = 0.0f;
#pragma unroll
		for (uint32_t s = 0u; s < 4u; s++) {
			const uint32_t d = lane + 32u * s;
			qv[s] = (d < head_dim) ? q_conv[row + d] : 0.0f;
			kv[s] = (d < head_dim) ? k_conv[row + d] : 0.0f;
			q_ss  = fmaf(qv[s], qv[s], q_ss);
			k_ss  = fmaf(kv[s], kv[s], k_ss);
		}
		q_ss = wave32_sum_all(q_ss);
		k_ss = wave32_sum_all(k_ss);
		const float q_inv = rsqrtf(q_ss + eps) * q_scale;
		const float k_inv = rsqrtf(k_ss + eps);
#pragma unroll
		for (uint32_t s = 0u; s < 4u; s++) {
			const uint32_t d = lane + 32u * s;
			if (d < head_dim) {
				q_hat[m][s]              = qv[s] * q_inv;
				sh_k[i * KDA_HD_LDS + d] = kv[s] * k_inv;
			}
		}
	}
	/* 2. Cumulative log-decay per key channel, beta per token. */
	if (tid < head_dim) {
		float run = 0.0f;
		for (uint32_t i = 0u; i < L; i++) {
			run += g_log[static_cast<uint64_t>(c0 + i) * static_cast<uint64_t>(width) + hcol + tid];
			sh_G[i * KDA_HD_LDS + tid] = run;
		}
	}
	if (tid < KDA_CHUNK)
		sh_beta[tid] = (tid < L) ? beta[static_cast<uint64_t>(c0 + tid) * n_heads + h] : 0.0f;
	__syncthreads();

	/* 3. The decayed Gram matrices, one wave per (t, i) pair, and qd_out = q^_t * exp(G_t). */
	for (uint32_t m = 0u, t = warp; t < L; t += 8u, m++) {
		const uint64_t row_out = (head_tok + c0 + t) * static_cast<uint64_t>(head_dim);
#pragma unroll
		for (uint32_t s = 0u; s < 4u; s++) {
			const uint32_t d = lane + 32u * s;
			if (d < head_dim)
				qd_out[row_out + d] = q_hat[m][s] * expf(sh_G[t * KDA_HD_LDS + d]);
		}
		for (uint32_t i = 0u; i <= t; i++) {
			float a  = 0.0f;
			float aq = 0.0f;
#pragma unroll
			for (uint32_t s = 0u; s < 4u; s++) {
				const uint32_t d = lane + 32u * s;
				if (d < head_dim) {
					const float e  = expf(sh_G[t * KDA_HD_LDS + d] - sh_G[i * KDA_HD_LDS + d]);
					const float ki = sh_k[i * KDA_HD_LDS + d] * e;
					a  = fmaf(sh_k[t * KDA_HD_LDS + d], ki, a);
					aq = fmaf(q_hat[m][s], ki, aq);
				}
			}
			a  = wave32_sum(a);
			aq = wave32_sum(aq);
			if (lane == 0u) {
				sh_A[t * KDA_A_LDS + i]  = a;
				sh_Aq[t * KDA_A_LDS + i] = aq;
			}
		}
	}
	__syncthreads();

	/* 4. Forward substitution: thread d owns column d of W and U (key and value dimensions are both head_dim). */
	if (tid < head_dim) {
		const uint32_t d = tid;
		float wreg[KDA_CHUNK];
		float ureg[KDA_CHUNK];
		const float g_last = (L > 0u) ? sh_G[(L - 1u) * KDA_HD_LDS + d] : 0.0f;
#pragma unroll
		for (uint32_t t = 0u; t < KDA_CHUNK; t++) {
			if (t < L) {
				const float eg = expf(sh_G[t * KDA_HD_LDS + d]);
				float cw = sh_k[t * KDA_HD_LDS + d] * eg;
				float cu = v_conv[static_cast<uint64_t>(c0 + t) * static_cast<uint64_t>(width) + hcol + d];
#pragma unroll
				for (uint32_t i = 0u; i < KDA_CHUNK; i++) {
					if (i < t) {
						const float a = sh_A[t * KDA_A_LDS + i];
						cw = fmaf(-a, wreg[i], cw);
						cu = fmaf(-a, ureg[i], cu);
					}
				}
				const float b = sh_beta[t];
				wreg[t] = b * cw;
				ureg[t] = b * cu;

				const uint64_t o = (head_tok + c0 + t) * static_cast<uint64_t>(head_dim) + d;
				w_out[o]  = wreg[t];
				u_out[o]  = ureg[t];
				kd_out[o] = sh_k[t * KDA_HD_LDS + d] * expf(g_last - sh_G[t * KDA_HD_LDS + d]);
			}
		}
		gl_out[(static_cast<uint64_t>(h) * n_chunks + c) * static_cast<uint64_t>(head_dim) + d] = expf(g_last);
	}
	for (uint32_t idx = tid; idx < L * KDA_CHUNK; idx += 256u) {
		const uint32_t t = idx / KDA_CHUNK;
		const uint32_t i = idx % KDA_CHUNK;
		aq_out[(head_tok + c0 + t) * KDA_CHUNK + i] = (i <= t) ? sh_Aq[t * KDA_A_LDS + i] : 0.0f;
	}
}

/*
 * Stage 2: the sequential chunk sweep. Rows of the [value][key] state are independent, so a workgroup owns the tile
 * of KDA_STATE_TILE_R value rows [r0, r0 + 16) of one head and walks the chunks in order with that tile resident in LDS:
 *   Delta_t = U_t - S W_t
 *   y_t     = S q~_t + sum_{i <= t} Aq[t][i] Delta_i
 *   S      <- S diag(exp(G_{L-1})) + sum_i Delta_i (x) k~_i
 * The W / q~ / k~ tiles of a chunk stream through one shared LDS buffer in that order (S is read by the first two phases
 * and rewritten by the third). The state is read from and written back to slot_id.
 */
extern "C" __global__ __launch_bounds__(128) void kda_chunk_wy_state(const float *w_in,
								     const float *u_in,
								     const float *qd_in,
								     const float *kd_in,
								     const float *aq_in,
								     const float *gl_in,
								     uint8_t     *state,
								     float       *y,
								     uint32_t     n_tokens,
								     uint32_t     n_chunks,
								     uint32_t     n_heads,
								     uint32_t     head_dim,
								     uint32_t     slot_id,
								     uint32_t     state_is_bf16)
{
	const uint32_t h  = blockIdx.x;
	const uint32_t r0 = blockIdx.y * KDA_STATE_TILE_R;
	if (h >= n_heads || r0 >= head_dim || head_dim == 0u || head_dim > KDA_MAX_HD || blockDim.x != 128u)
		return; /* block-uniform */

	__shared__ float sh_S[KDA_STATE_TILE_R * KDA_HD_LDS];
	__shared__ float sh_X[KDA_CHUNK * KDA_HD_LDS];
	__shared__ float sh_Aq[KDA_CHUNK * KDA_A_LDS];
	__shared__ float sh_D[KDA_CHUNK * (KDA_STATE_TILE_R + 1u)];

	const uint32_t tid        = threadIdx.x;
	const uint32_t tr         = tid & 15u; /* value row of the tile for the Delta / y phases */
	const uint32_t tt         = tid >> 4;  /* token phase 0..7 */
	const uint32_t width      = n_heads * head_dim;
	const uint64_t elem_bytes = (state_is_bf16 != 0u) ? 2ull : 4ull;
	const uint64_t head_sz    = static_cast<uint64_t>(head_dim) * static_cast<uint64_t>(head_dim);
	const uint64_t head_tok   = static_cast<uint64_t>(h) * static_cast<uint64_t>(n_tokens);
	uint8_t       *S          = state + (static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(n_heads) * head_sz +
					     static_cast<uint64_t>(h) * head_sz) * elem_bytes;
	const uint32_t n_rows     = (head_dim - r0 < KDA_STATE_TILE_R) ? (head_dim - r0) : KDA_STATE_TILE_R;

	for (uint32_t idx = tid; idx < KDA_STATE_TILE_R * head_dim; idx += 128u) {
		const uint32_t r = idx / head_dim;
		const uint32_t d = idx % head_dim;
		sh_S[r * KDA_HD_LDS + d] = (r < n_rows)
						   ? state_load_f32(S, static_cast<uint64_t>(r0 + r) * head_dim + d, state_is_bf16)
						   : 0.0f;
	}
	__syncthreads();

	for (uint32_t c = 0u; c < n_chunks; c++) {
		const uint32_t c0 = c * KDA_CHUNK;
		const uint32_t L  = (n_tokens - c0 < KDA_CHUNK) ? (n_tokens - c0) : KDA_CHUNK;

		for (uint32_t idx = tid; idx < L * KDA_CHUNK; idx += 128u) {
			const uint32_t t = idx / KDA_CHUNK;
			const uint32_t i = idx % KDA_CHUNK;
			sh_Aq[t * KDA_A_LDS + i] = aq_in[(head_tok + c0 + t) * KDA_CHUNK + i];
		}

		/* Phase 1: Delta_t[r] = U_t[r] - S[r] . W_t */
		for (uint32_t idx = tid; idx < L * head_dim; idx += 128u) {
			const uint32_t t = idx / head_dim;
			const uint32_t d = idx % head_dim;
			sh_X[t * KDA_HD_LDS + d] = w_in[(head_tok + c0 + t) * head_dim + d];
		}
		__syncthreads();
#pragma unroll
		for (uint32_t j = 0u; j < 4u; j++) {
			const uint32_t t = tt + 8u * j;
			if (t < L && tr < n_rows) {
				float acc = 0.0f;
				for (uint32_t d = 0u; d < head_dim; d++)
					acc = fmaf(sh_S[tr * KDA_HD_LDS + d], sh_X[t * KDA_HD_LDS + d], acc);
				sh_D[t * (KDA_STATE_TILE_R + 1u) + tr] =
					u_in[(head_tok + c0 + t) * head_dim + r0 + tr] - acc;
			}
		}
		__syncthreads();

		/* Phase 2: y_t[r] = S[r] . q~_t + sum_{i <= t} Aq[t][i] Delta_i[r] */
		for (uint32_t idx = tid; idx < L * head_dim; idx += 128u) {
			const uint32_t t = idx / head_dim;
			const uint32_t d = idx % head_dim;
			sh_X[t * KDA_HD_LDS + d] = qd_in[(head_tok + c0 + t) * head_dim + d];
		}
		__syncthreads();
#pragma unroll
		for (uint32_t j = 0u; j < 4u; j++) {
			const uint32_t t = tt + 8u * j;
			if (t < L && tr < n_rows) {
				float acc = 0.0f;
				for (uint32_t d = 0u; d < head_dim; d++)
					acc = fmaf(sh_S[tr * KDA_HD_LDS + d], sh_X[t * KDA_HD_LDS + d], acc);
				for (uint32_t i = 0u; i <= t; i++)
					acc = fmaf(sh_Aq[t * KDA_A_LDS + i], sh_D[i * (KDA_STATE_TILE_R + 1u) + tr], acc);
				y[static_cast<uint64_t>(c0 + t) * width + static_cast<uint64_t>(h) * head_dim + r0 + tr] = acc;
			}
		}
		__syncthreads();

		/* Phase 3: S[r][d] = S[r][d] exp(G_{L-1}[d]) + sum_i Delta_i[r] k~_i[d] */
		for (uint32_t idx = tid; idx < L * head_dim; idx += 128u) {
			const uint32_t t = idx / head_dim;
			const uint32_t d = idx % head_dim;
			sh_X[t * KDA_HD_LDS + d] = kd_in[(head_tok + c0 + t) * head_dim + d];
		}
		__syncthreads();
		const uint32_t ur = tid & 15u;
		for (uint32_t d = tid >> 4; d < head_dim; d += 8u) {
			float acc = sh_S[ur * KDA_HD_LDS + d] * gl_in[(static_cast<uint64_t>(h) * n_chunks + c) * head_dim + d];
			for (uint32_t i = 0u; i < L; i++)
				acc = fmaf(sh_D[i * (KDA_STATE_TILE_R + 1u) + ur], sh_X[i * KDA_HD_LDS + d], acc);
			sh_S[ur * KDA_HD_LDS + d] = acc;
		}
		__syncthreads();
	}

	for (uint32_t idx = tid; idx < n_rows * head_dim; idx += 128u) {
		const uint32_t r = idx / head_dim;
		const uint32_t d = idx % head_dim;
		state_store_f32(S, static_cast<uint64_t>(r0 + r) * head_dim + d, sh_S[r * KDA_HD_LDS + d], state_is_bf16);
	}
}

/*
 * Output stage, in place: y[t][h][d] <- y * rsqrt(mean_d(y^2) + rms_eps) * o_norm[d] * sigmoid(g_raw[t][h][d]).
 */
extern "C" __global__ __launch_bounds__(128) void kda_o_norm_gate(float       *y,
								  const float *g_raw,
								  const float *o_norm,
								  uint32_t     n_tokens,
								  uint32_t     n_heads,
								  uint32_t     head_dim,
								  float        rms_eps)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_tokens || head_dim == 0u)
		return; /* block-uniform */

	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint64_t row     = (static_cast<uint64_t>(t) * n_heads + h) * static_cast<uint64_t>(head_dim);

	__shared__ float sh_red[32];

	float ss = 0.0f;
	for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
		const float v = y[row + d];
		ss = fmaf(v, v, ss);
	}
	ss = wave32_sum(ss);
	if (lane == 0u)
		sh_red[warp] = ss;
	__syncthreads();
	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
		v = wave32_sum(v);
		if (lane == 0u)
			sh_red[0] = rsqrtf(v / static_cast<float>(head_dim) + rms_eps);
	}
	__syncthreads();

	const float inv = sh_red[0];
	for (uint32_t d = tid; d < head_dim; d += blockDim.x)
		y[row + d] = y[row + d] * inv * o_norm[d] * sigmoid_f32(g_raw[row + d]);
}

/* -------------------------------------------------------------------------- */
/* DeepSeek Sparse Attention indexer                                            */
/* -------------------------------------------------------------------------- */

/*
 * One workgroup per token. The raw indexer key ik[t] (head_dim) becomes LayerNorm(ik; ln_w, ln_b, eps), its first
 * rope_dim entries are rotated like mla_apply_rope (pair i turns by pos * inv_freq[i], mscale 1; interleaved pairs
 * (2i, 2i + 1) or, with neox, (i, i + rope_dim / 2)), and [key | ig[t]] (2 * head_dim floats) is committed to
 * idx_rows at row pos of the slot (rows of one slot are [max_seq][2 * head_dim], slots idx_slot_rows rows apart).
 * Without a key-pool gate (has_gate == 0: an uncompressed indexer) the gate half is committed as zeros and ig is not read.
 * Token t sits at position positions[t] of slot slot_ids[t] (is_batched) or pos_base + t of slot_id.
 */
extern "C" __global__ __launch_bounds__(256) void dsa_k_norm_rope_commit(const float    *ik,
									 const float    *ig,
									 const float    *ln_w,
									 const float    *ln_b,
									 const float    *inv_freq,
									 float          *idx_rows,
									 const uint32_t *slot_ids,
									 const uint32_t *positions,
									 uint32_t        n_tokens,
									 uint32_t        head_dim,
									 uint32_t        rope_dim,
									 uint32_t        slot_id,
									 uint32_t        pos_base,
									 uint32_t        idx_slot_rows,
									 uint32_t        is_batched,
									 uint32_t        has_bias,
									 uint32_t        has_gate,
									 uint32_t        neox,
									 float           eps)
{
	const uint32_t t = blockIdx.x;
	if (t >= n_tokens || head_dim == 0u || head_dim > DSA_MAX_HD || rope_dim > head_dim)
		return; /* block-uniform */

	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	__shared__ float sh_k[DSA_MAX_HD];
	__shared__ float sh_red[32];

	const float *kr = ik + static_cast<uint64_t>(t) * static_cast<uint64_t>(head_dim);
	float sum = 0.0f;
	for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
		const float v = kr[i];
		sh_k[i] = v;
		sum += v;
	}
	sum = wave32_sum(sum);
	if (lane == 0u)
		sh_red[warp] = sum;
	__syncthreads();
	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
		v = wave32_sum(v);
		if (lane == 0u)
			sh_red[0] = v / static_cast<float>(head_dim);
	}
	__syncthreads();
	const float mean = sh_red[0];
	__syncthreads();

	float var = 0.0f;
	for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
		const float c = sh_k[i] - mean;
		var = fmaf(c, c, var);
	}
	var = wave32_sum(var);
	if (lane == 0u)
		sh_red[warp] = var;
	__syncthreads();
	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
		v = wave32_sum(v);
		if (lane == 0u)
			sh_red[0] = rsqrtf(v / static_cast<float>(head_dim) + eps);
	}
	__syncthreads();
	const float inv = sh_red[0];
	for (uint32_t i = tid; i < head_dim; i += blockDim.x)
		sh_k[i] = (sh_k[i] - mean) * inv * ln_w[i] + ((has_bias != 0u) ? ln_b[i] : 0.0f);
	__syncthreads();

	const uint32_t sid = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t pos = (is_batched != 0u) ? positions[t] : (pos_base + t);
	const uint32_t half_r = rope_dim >> 1;
	for (uint32_t i = tid; i < half_r; i += blockDim.x) {
		const float    ang = static_cast<float>(pos) * inv_freq[i];
		const float    c   = cosf(ang);
		const float    s   = sinf(ang);
		const uint32_t i0  = (neox != 0u) ? i : (2u * i);
		const uint32_t i1  = (neox != 0u) ? (i + half_r) : (2u * i + 1u);
		const float    x0  = sh_k[i0];
		const float    x1  = sh_k[i1];
		sh_k[i0] = x0 * c - x1 * s;
		sh_k[i1] = x0 * s + x1 * c;
	}
	__syncthreads();

	float *dst = idx_rows + (static_cast<uint64_t>(sid) * static_cast<uint64_t>(idx_slot_rows) + pos) *
				    (2ull * static_cast<uint64_t>(head_dim));
	const float *gr = (has_gate != 0u) ? (ig + static_cast<uint64_t>(t) * static_cast<uint64_t>(head_dim)) : nullptr;
	for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
		dst[i]            = sh_k[i];
		dst[head_dim + i] = (gr != nullptr) ? gr[i] : 0.0f;
	}
}

/*
 * Pools the completed blocks [b_start, b_start + gridDim.x) of one slot: per channel c,
 *   pool[b][c] = sum_j softmax_j(gate[j][c] + ape[j][c]) * key[j][c]        j < kpool, row j = token b * kpool + j
 * with key / gate the two halves of the committed [key | gate] rows (idx_rows / pool point at the slot). Without a gate
 * (has_gate == 0: an uncompressed indexer, kpool == 1) the softmax runs over one element, so the pooled key is the key itself.
 */
extern "C" __global__ __launch_bounds__(256) void dsa_kpool_compress(const float *idx_rows,
								     const float *ape,
								     float       *pool,
								     uint32_t     b_start,
								     uint32_t     kpool,
								     uint32_t     head_dim,
								     uint32_t     has_gate)
{
	if (kpool == 0u || kpool > DSA_MAX_KPOOL || head_dim == 0u || (has_gate == 0u && kpool != 1u))
		return; /* block-uniform */
	if (has_gate == 0u) {
		const float *key = idx_rows + static_cast<uint64_t>(b_start + blockIdx.x) * (2ull * head_dim);
		float       *dst = pool + static_cast<uint64_t>(b_start + blockIdx.x) * head_dim;
		for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x)
			dst[c] = key[c];
		return; /* block-uniform */
	}
	const uint32_t b = b_start + blockIdx.x;
	for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
		float mx = -INFINITY;
		float lg[DSA_MAX_KPOOL];
#pragma unroll
		for (uint32_t j = 0u; j < DSA_MAX_KPOOL; j++) {
			if (j < kpool) {
				const float *row = idx_rows + (static_cast<uint64_t>(b) * kpool + j) * (2ull * head_dim);
				lg[j] = row[head_dim + c] + ape[static_cast<uint64_t>(j) * head_dim + c];
				mx    = fmaxf(mx, lg[j]);
			}
		}
		float z   = 0.0f;
		float acc = 0.0f;
#pragma unroll
		for (uint32_t j = 0u; j < DSA_MAX_KPOOL; j++) {
			if (j < kpool) {
				const float *row = idx_rows + (static_cast<uint64_t>(b) * kpool + j) * (2ull * head_dim);
				const float  e   = expf(lg[j] - mx);
				z += e;
				acc = fmaf(e, row[c], acc);
			}
		}
		pool[static_cast<uint64_t>(b) * head_dim + c] = acc / z;
	}
}

/*
 * Block scores of the queries that need them: scores[t][b] = sum_h iw[t][h] * w_scale * relu(iq[t][h] . pool[b]) for
 * b < np_t = (seq_t) / kpool, seq_t = pos_t + 1. A query with np_t <= keep_blocks attends everything and is skipped.
 * One workgroup scores DSA_SCORE_BLOCKS consecutive blocks of one query: iq[t] is staged in LDS, each wave takes
 * blocks wave, wave + 8, ... and its lanes stride the head dimension. Item t sits at position positions[t] (is_batched)
 * or pos_base + t; the pooled keys of slot slot_ids[t] / slot_id start pool_slot_blocks blocks apart.
 */
extern "C" __global__ __launch_bounds__(256) void dsa_index_score(const float    *iq,
								  const float    *iw,
								  const float    *pool,
								  float          *scores,
								  const uint32_t *slot_ids,
								  const uint32_t *positions,
								  uint32_t        n_items,
								  uint32_t        n_heads,
								  uint32_t        head_dim,
								  uint32_t        kpool,
								  uint32_t        keep_blocks,
								  uint32_t        slot_id,
								  uint32_t        pos_base,
								  uint32_t        pool_slot_blocks,
								  uint32_t        max_blocks,
								  uint32_t        is_batched,
								  float           w_scale)
{
	const uint32_t t = blockIdx.y;
	if (t >= n_items || kpool == 0u || head_dim == 0u || head_dim > DSA_MAX_HD ||
	    n_heads == 0u || n_heads > DSA_MAX_HEADS || n_heads * head_dim > DSA_MAX_QROW)
		return; /* block-uniform */

	const uint32_t seq = ((is_batched != 0u) ? positions[t] : (pos_base + t)) + 1u;
	const uint32_t np  = seq / kpool;
	const uint32_t b0  = blockIdx.x * DSA_SCORE_BLOCKS;
	if (np <= keep_blocks || b0 >= np)
		return; /* block-uniform */

	__shared__ float sh_q[DSA_MAX_QROW];
	__shared__ float sh_w[DSA_MAX_HEADS];

	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;
	const uint32_t sid  = (is_batched != 0u) ? slot_ids[t] : slot_id;

	const float *qrow = iq + static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) * head_dim;
	for (uint32_t i = tid; i < n_heads * head_dim; i += blockDim.x)
		sh_q[i] = qrow[i];
	for (uint32_t h = tid; h < n_heads; h += blockDim.x)
		sh_w[h] = iw[static_cast<uint64_t>(t) * n_heads + h] * w_scale;
	__syncthreads();

	const float *pool_slot = pool + static_cast<uint64_t>(sid) * static_cast<uint64_t>(pool_slot_blocks) * head_dim;
	float       *out       = scores + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_blocks);
	const uint32_t per_lane = (head_dim + 31u) >> 5;
	for (uint32_t k = 0u; k < DSA_SCORE_BLOCKS / 8u; k++) {
		const uint32_t b = b0 + warp + 8u * k; /* wave-uniform */
		if (b >= np)
			break;
		const float *pb = pool_slot + static_cast<uint64_t>(b) * head_dim;
		float pv[DSA_MAX_HD / 32u];
#pragma unroll
		for (uint32_t s = 0u; s < DSA_MAX_HD / 32u; s++) {
			const uint32_t d = lane + 32u * s;
			pv[s] = (s < per_lane && d < head_dim) ? pb[d] : 0.0f;
		}
		float acc = 0.0f;
		for (uint32_t h = 0u; h < n_heads; h++) {
			float dp = 0.0f;
#pragma unroll
			for (uint32_t s = 0u; s < DSA_MAX_HD / 32u; s++) {
				const uint32_t d = lane + 32u * s;
				if (s < per_lane && d < head_dim)
					dp = fmaf(sh_q[h * head_dim + d], pv[s], dp);
			}
			dp = wave32_sum(dp);
			if (lane == 0u)
				acc = fmaf(sh_w[h], fmaxf(dp, 0.0f), acc);
		}
		if (lane == 0u)
			out[b] = acc;
	}
}

/*
 * Exact top-keep_blocks block selection per query, ascending in the output: the keep_blocks blocks with the largest
 * scores (ties: lower block). A query with np <= keep_blocks selects every block 0 .. np - 1 without reading scores.
 * Radix select (4 x 8-bit LDS histograms) finds the keep_blocks-th largest key; every block above it is taken, and of
 * the blocks equal to it the lowest-numbered ones fill the remainder. Selected blocks are marked in a bitmap and
 * compacted by a prefix over its words, so the output is sorted without a sort. sel_counts[t] = number selected.
 */
extern "C" __global__ __launch_bounds__(256) void dsa_topk_select(const float    *scores,
								  const uint32_t *positions,
								  uint32_t       *sel_blocks,
								  uint32_t       *sel_counts,
								  uint32_t        n_items,
								  uint32_t        kpool,
								  uint32_t        keep_blocks,
								  uint32_t        max_blocks,
								  uint32_t        pos_base,
								  uint32_t        is_batched)
{
	const uint32_t t = blockIdx.x;
	if (t >= n_items || kpool == 0u || keep_blocks == 0u)
		return; /* block-uniform */

	const uint32_t seq = ((is_batched != 0u) ? positions[t] : (pos_base + t)) + 1u;
	const uint32_t np  = seq / kpool;
	if (np > DSA_MAX_BLOCKS)
		return; /* block-uniform */

	const uint32_t tid = threadIdx.x;
	uint32_t      *out = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(keep_blocks);

	if (np <= keep_blocks) {
		for (uint32_t b = tid; b < np; b += blockDim.x)
			out[b] = b;
		if (tid == 0u)
			sel_counts[t] = np;
		return; /* block-uniform */
	}

	__shared__ uint32_t sh_hist[256];
	__shared__ uint32_t sh_word[DSA_MAX_WORDS];  /* gt bits, then the selected bits */
	__shared__ uint32_t sh_eq[DSA_MAX_WORDS];
	__shared__ uint32_t sh_scan[256];
	__shared__ uint32_t sh_state[4]; /* prefix, remaining, threshold key, equal blocks to take */

	const float *sc = scores + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_blocks);

	/* 1. Radix select of the keep_blocks-th largest key. */
	if (tid == 0u) {
		sh_state[0] = 0u;
		sh_state[1] = keep_blocks;
	}
	__syncthreads();
	for (uint32_t pass = 0u; pass < 4u; pass++) {
		const uint32_t shift = 24u - 8u * pass;
		for (uint32_t i = tid; i < 256u; i += blockDim.x)
			sh_hist[i] = 0u;
		__syncthreads();
		const uint32_t prefix = sh_state[0];
		for (uint32_t b = tid; b < np; b += blockDim.x) {
			const uint32_t key = cinder_ordered_float_key(sc[b]);
			if (pass == 0u || (key >> (shift + 8u)) == prefix)
				atomicAdd(&sh_hist[(key >> shift) & 255u], 1u);
		}
		__syncthreads();
		if (tid == 0u) {
			uint32_t remaining = sh_state[1];
			uint32_t bin       = 255u;
			for (;; bin--) {
				const uint32_t cnt = sh_hist[bin];
				if (cnt >= remaining || bin == 0u)
					break;
				remaining -= cnt;
			}
			sh_state[0] = (pass == 0u) ? bin : ((prefix << 8) | bin);
			sh_state[1] = remaining;
		}
		__syncthreads();
	}
	if (tid == 0u) {
		sh_state[2] = sh_state[0]; /* threshold key */
		sh_state[3] = sh_state[1]; /* blocks equal to the threshold that make the cut */
	}
	__syncthreads();
	const uint32_t thr     = sh_state[2];
	const uint32_t need_eq = sh_state[3];

	/* 2. Bitmaps of the blocks above and at the threshold; thread tid owns the contiguous words [w0, w1). */
	const uint32_t n_words = (np + 31u) >> 5;
	const uint32_t per_thr = (n_words + blockDim.x - 1u) / blockDim.x;
	const uint32_t w0      = tid * per_thr;
	const uint32_t w1      = (w0 + per_thr < n_words) ? (w0 + per_thr) : n_words;
	uint32_t       eq_cnt  = 0u;
	for (uint32_t w = w0; w < w1; w++) {
		uint32_t gt = 0u;
		uint32_t eq = 0u;
		for (uint32_t j = 0u; j < 32u; j++) {
			const uint32_t b = w * 32u + j;
			if (b < np) {
				const uint32_t key = cinder_ordered_float_key(sc[b]);
				gt |= (key > thr) ? (1u << j) : 0u;
				eq |= (key == thr) ? (1u << j) : 0u;
			}
		}
		sh_word[w] = gt;
		sh_eq[w]   = eq;
		eq_cnt += static_cast<uint32_t>(__popc(eq));
	}

	/* 3. Exclusive prefix of the equal-block counts over threads (Hillis-Steele in LDS). */
	sh_scan[tid] = eq_cnt;
	__syncthreads();
	for (uint32_t off = 1u; off < 256u; off <<= 1) {
		const uint32_t v = (tid >= off) ? sh_scan[tid - off] : 0u;
		__syncthreads();
		sh_scan[tid] += v;
		__syncthreads();
	}
	uint32_t eq_before = sh_scan[tid] - eq_cnt;
	__syncthreads();

	/* 4. Keep the lowest-numbered equal blocks that fit the remainder; count the selected blocks per thread. */
	uint32_t sel_cnt = 0u;
	for (uint32_t w = w0; w < w1; w++) {
		uint32_t eq   = sh_eq[w];
		const uint32_t have = static_cast<uint32_t>(__popc(eq));
		const uint32_t room = (eq_before < need_eq) ? (need_eq - eq_before) : 0u;
		const uint32_t take = (have < room) ? have : room;
		uint32_t taken = 0u;
		for (uint32_t k = 0u; k < take; k++) {
			const uint32_t lowest = eq & (~eq + 1u);
			taken |= lowest;
			eq ^= lowest;
		}
		eq_before += have;
		const uint32_t sel = sh_word[w] | taken;
		sh_word[w] = sel;
		sel_cnt += static_cast<uint32_t>(__popc(sel));
	}
	__syncthreads();

	/* 5. Exclusive prefix of the selected counts, then write the selected blocks in ascending order. */
	sh_scan[tid] = sel_cnt;
	__syncthreads();
	for (uint32_t off = 1u; off < 256u; off <<= 1) {
		const uint32_t v = (tid >= off) ? sh_scan[tid - off] : 0u;
		__syncthreads();
		sh_scan[tid] += v;
		__syncthreads();
	}
	uint32_t o = sh_scan[tid] - sel_cnt;
	for (uint32_t w = w0; w < w1; w++) {
		uint32_t bits = sh_word[w];
		while (bits != 0u) {
			const uint32_t j = static_cast<uint32_t>(__ffs(static_cast<int>(bits))) - 1u;
			bits &= bits - 1u;
			if (o < keep_blocks)
				out[o] = w * 32u + j;
			o++;
		}
	}
	if (tid == 255u)
		sel_counts[t] = (sh_scan[255] < keep_blocks) ? sh_scan[255] : keep_blocks;
}

/*
 * Absorbed Split-K FlashDecoding over the latent rows a DSA query attends: the sel_counts[t] selected blocks of kpool
 * tokens (sel_blocks[t], ascending) and the tail tokens np * kpool .. seq - 1, seq = pos_t + 1, np = seq / kpool.
 * Logical key j of the item walks the selected blocks first, then the tail; a split covers a contiguous run of logical
 * keys. Otherwise identical to mla_decode_splitk_p1 (4 waves take interleaved keys, online-softmax state in registers
 * merged in LDS; the normalized partial and (m, l) go to splitk_o / splitk_ml, a split past the last key writes the
 * empty pair p2 skips).
 */
extern "C" __global__ __launch_bounds__(128) void mla_decode_sparse_splitk_p1(const float    *q_abs,
									      const float    *q,
									      const uint8_t  *k_pool,
									      const uint32_t *block_tables,
									      const uint32_t *sel_blocks,
									      const uint32_t *sel_counts,
									      float          *splitk_o,
									      float          *splitk_ml,
									      const uint32_t *slot_ids,
									      const uint32_t *positions,
									      uint32_t        n_items,
									      uint32_t        n_heads,
									      uint32_t        kv_lora,
									      uint32_t        rope_dim,
									      uint32_t        q_dim,
									      uint32_t        q_pe_off,
									      uint32_t        slot_id,
									      uint32_t        pos_base,
									      uint32_t        max_blocks_per_slot,
									      uint32_t        kv_type,
									      uint32_t        k_row_bytes,
									      uint32_t        is_batched,
									      uint32_t        contiguous,
									      uint32_t        n_splits,
									      uint32_t        kpool,
									      uint32_t        sel_stride,
									      float           scale)
{
	const uint32_t h     = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 32u || split >= n_splits ||
	    kv_lora == 0u || kv_lora > MLA_MAX_KVL || rope_dim > MLA_MAX_ROPE || kpool == 0u)
		return; /* block-uniform */

	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;

	__shared__ float sh_o[4u * MLA_MAX_KVL];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t sid     = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t seq_len = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);
	const uint32_t np      = seq_len / kpool;
	const uint32_t n_sel   = sel_counts[t];
	const uint32_t sel_keys = n_sel * kpool;
	const uint32_t total   = sel_keys + (seq_len - np * kpool);
	const uint32_t per     = (total + n_splits - 1u) / n_splits;
	const uint32_t j0      = split * per;
	const uint32_t j1      = (j0 + per < total) ? (j0 + per) : total;

	const uint64_t ml_idx = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
				static_cast<uint64_t>(n_splits) + split;

	if (j0 >= total) {
		if (tid == 0u) {
			splitk_ml[ml_idx * 2ull]        = -INFINITY;
			splitk_ml[ml_idx * 2ull + 1ull] = 0.0f;
		}
		return;
	}

	const uint32_t  n_kr    = (kv_lora + 31u) >> 5;
	const float    *qa_row  = q_abs + (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
					  static_cast<uint64_t>(kv_lora);
	const float    *qp_row  = q + (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
				      static_cast<uint64_t>(q_dim) + q_pe_off;
	const uint32_t *slot_bt = block_tables +
				  static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot);
	const uint32_t *sel     = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(sel_stride);

	float qa[MLA_KVL_REGS];
	float o[MLA_KVL_REGS];
	float qp[MLA_ROPE_REGS];
#pragma unroll
	for (uint32_t r = 0u; r < MLA_KVL_REGS; r++) {
		const uint32_t j = lane + 32u * r;
		qa[r] = (j < kv_lora) ? qa_row[j] : 0.0f;
		o[r]  = 0.0f;
	}
#pragma unroll
	for (uint32_t r = 0u; r < MLA_ROPE_REGS; r++) {
		const uint32_t i = lane + 32u * r;
		qp[r] = (i < rope_dim) ? qp_row[i] : 0.0f;
	}
	if (kv_type_is_rotated(kv_type) && ((kv_lora & 31u) == 0u) && ((rope_dim & 31u) == 0u)) {
		const uint32_t n_kr = (kv_lora + 31u) >> 5;
#pragma unroll
		for (uint32_t r = 0u; r < MLA_KVL_REGS; r++) {
			if (r < n_kr)
				qa[r] = kv_rht32_forward_wave(qa[r], lane);
		}
		const uint32_t n_rr = rope_dim >> 5;
#pragma unroll
		for (uint32_t r = 0u; r < MLA_ROPE_REGS; r++) {
			if (r < n_rr)
				qp[r] = kv_rht32_forward_wave(qp[r], lane);
		}
	}

	float m_sg = -INFINITY;
	float l_sg = 0.0f;
	for (uint32_t j = j0 + warp; j < j1; j += 4u) {
		const uint32_t pos = (j < sel_keys) ? (sel[j / kpool] * kpool + (j % kpool)) : (np * kpool + (j - sel_keys));
		const uint8_t *blk = mla_latent_block(k_pool, slot_bt, pos >> KV_BLOCK_SHIFT, k_row_bytes, contiguous);
		const uint8_t *row = blk + static_cast<uint64_t>(pos & (KV_BLOCK_SIZE - 1u)) * static_cast<uint64_t>(k_row_bytes);

		float ck[MLA_KVL_REGS];
		float dot = 0.0f;
#pragma unroll
		for (uint32_t r = 0u; r < MLA_KVL_REGS; r++) {
			const uint32_t jj = lane + 32u * r;
			ck[r] = (jj < kv_lora) ? kv_load_elem(kv_type, row, jj) : 0.0f;
			dot   = fmaf(qa[r], ck[r], dot);
		}
#pragma unroll
		for (uint32_t r = 0u; r < MLA_ROPE_REGS; r++) {
			const uint32_t i = lane + 32u * r;
			if (i < rope_dim)
				dot = fmaf(qp[r], kv_load_elem(kv_type, row, kv_lora + i), dot);
		}
		const float sc = warp_sum_32(dot) * scale;

		const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
		const float w     = expf(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;
#pragma unroll
		for (uint32_t r = 0u; r < MLA_KVL_REGS; r++)
			o[r] = fmaf(w, ck[r], o[r] * alpha);
	}

	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
#pragma unroll
	for (uint32_t r = 0u; r < MLA_KVL_REGS; r++) {
		const uint32_t j = lane + 32u * r;
		if (r < n_kr && j < kv_lora)
			sh_o[warp * kv_lora + j] = o[r];
	}
	__syncthreads();

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint32_t k = 0u; k < 4u; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m   = true;
		}
	}
	float l_global = 0.0f;
	float sg_scale[4];
	for (uint32_t k = 0u; k < 4u; k++) {
		if (sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale[k]   = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}

	if (tid == 0u) {
		splitk_ml[ml_idx * 2ull]        = have_m ? m_global : -INFINITY;
		splitk_ml[ml_idx * 2ull + 1ull] = l_global;
	}

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	float *o_dst = splitk_o + ml_idx * static_cast<uint64_t>(kv_lora);
	for (uint32_t j = tid; j < kv_lora; j += blockDim.x) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < 4u; k++)
			acc = fmaf(sh_o[k * kv_lora + j], sg_scale[k], acc);
		o_dst[j] = acc * inv_l;
	}
}

/*
 * Merge the n_splits normalized partials of (item t, head h): with M = max m_s over non-empty splits and
 * w_s = l_s * exp(m_s - M), o_lat = sum_s w_s o_s / sum_s w_s (the partial layout and the merge of mla_decode_splitk_p2;
 * empty splits, l == 0, are skipped).
 */
extern "C" __global__ __launch_bounds__(128) void mla_decode_sparse_splitk_p2(const float *splitk_o,
									      const float *splitk_ml,
									      float       *o_lat,
									      uint32_t     n_items,
									      uint32_t     n_heads,
									      uint32_t     kv_lora,
									      uint32_t     n_splits,
									      uint32_t     kv_type)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 32u)
		return; /* block-uniform */

	const uint32_t tid     = threadIdx.x;
	const uint32_t lane    = tid & 31u;
	const uint32_t tg_size = blockDim.x;

	__shared__ float sh_m[32];
	__shared__ float sh_l[32];
	__shared__ float sh_w[32];

	const uint64_t ml_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
				 static_cast<uint64_t>(n_splits);
	if (tid < n_splits) {
		sh_m[tid] = splitk_ml[(ml_base + static_cast<uint64_t>(tid)) * 2ull];
		sh_l[tid] = splitk_ml[(ml_base + static_cast<uint64_t>(tid)) * 2ull + 1ull];
	}
	__syncthreads();

	if (tid == 0u) {
		bool  have_m   = false;
		float m_global = -INFINITY;
		for (uint32_t s = 0u; s < n_splits; s++) {
			if (sh_l[s] > 0.0f) {
				m_global = have_m ? fmaxf(m_global, sh_m[s]) : sh_m[s];
				have_m   = true;
			}
		}
		float l_sum = 0.0f;
		for (uint32_t s = 0u; s < n_splits; s++) {
			if (sh_l[s] > 0.0f) {
				const float w = sh_l[s] * expf(sh_m[s] - m_global);
				sh_w[s]       = w;
				l_sum += w;
			} else {
				sh_w[s] = 0.0f;
			}
		}
		sh_l[0] = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
	}
	__syncthreads();

	const float    inv_l  = sh_l[0];
	const bool     rot    = kv_type_is_rotated(kv_type) && ((kv_lora & 31u) == 0u);
	const uint64_t o_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
				static_cast<uint64_t>(kv_lora);
	for (uint32_t j = tid; j < kv_lora; j += tg_size) {
		float acc = 0.0f;
		for (uint32_t s = 0u; s < n_splits; s++) {
			const float w = sh_w[s];
			if (w > 0.0f)
				acc = fmaf(splitk_o[(ml_base + static_cast<uint64_t>(s)) * static_cast<uint64_t>(kv_lora) + j], w, acc);
		}
		float val = acc * inv_l;
		if (rot)
			val = kv_rht32_inverse_wave(val, lane);
		o_lat[o_base + j] = val;
	}
}

/* -------------------------------------------------------------------------- */
/* Routed-expert helpers of the clamped-SwiGLU expert path                        */
/* -------------------------------------------------------------------------- */

/* out[r] = x[rows[r]] for r < n_rows (dim floats each): the activations of the tokens routed to one expert. */
extern "C" __global__ __launch_bounds__(256) void glm5_moe_gather_rows(const float    *x,
								       const uint32_t *rows,
								       float          *out,
								       uint32_t        n_rows,
								       uint32_t        dim)
{
	const uint32_t r = blockIdx.y;
	const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
	if (r >= n_rows || d >= dim)
		return;
	out[static_cast<uint64_t>(r) * dim + d] = x[static_cast<uint64_t>(rows[r]) * dim + d];
}

/*
 * out[rows[r]] += weights[r] * src[r] for r < n_rows: one expert's down-projected rows accumulate into the layer output.
 * A token appears at most once per expert (the router picks distinct experts), so launches never race on a row.
 */
extern "C" __global__ __launch_bounds__(256) void glm5_moe_scatter_add(const float    *src,
								       const uint32_t *rows,
								       const float    *weights,
								       float          *out,
								       uint32_t        n_rows,
								       uint32_t        dim)
{
	const uint32_t r = blockIdx.y;
	const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
	if (r >= n_rows || d >= dim)
		return;
	const uint64_t o = static_cast<uint64_t>(rows[r]) * dim + d;
	out[o] = fmaf(weights[r], src[static_cast<uint64_t>(r) * dim + d], out[o]);
}

/*
 * Clamped SwiGLU of a fused gate_up expert matmul: row r of gu is [gate (d_ff) | up (d_ff)], and
 *   out[r][i] = silu(min(gate_i, limit)) * clamp(up_i, -limit, limit)
 * exactly mla_swiglu_limit on the two halves (limit > 0).
 */
extern "C" __global__ __launch_bounds__(256) void glm5_swiglu_limit_fused(const float *gu,
									  float       *out,
									  uint32_t     n_rows,
									  uint32_t     d_ff,
									  float        limit)
{
	const uint32_t r = blockIdx.y;
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (r >= n_rows || i >= d_ff)
		return;
	const float *row = gu + static_cast<uint64_t>(r) * 2ull * static_cast<uint64_t>(d_ff);
	const float  g   = fminf(row[i], limit);
	const float  u   = fminf(fmaxf(row[d_ff + i], -limit), limit);
	out[static_cast<uint64_t>(r) * d_ff + i] = silu_f32(g) * u;
}

#endif /* CINDER_GLM5_OPS_HIP */
