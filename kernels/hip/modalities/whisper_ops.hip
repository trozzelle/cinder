/*
 * Cinder: engine/kernels/whisper_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 kernels for Whisper
 * speech-to-text encoder-decoder inference (engine/whisper_hip.cpp), included by
 * r9700_ops.hip.
 *
 * Weight / activation precision contract:
 *   - Linear, Conv1d, and embedding matrices are FP16 (uint16_t IEEE-754 bits)
 *   - LayerNorm weights/biases, linear/conv biases, activations, KV caches,
 *     and logits are FP32
 *
 * Hardware invariants:
 *   - Zero PCIe/system atomics
 *   - Wave32 reductions exclusively via hip_common.hip helpers (wave32_sum /
 *     wave32_sum_all); zero raw __shfl_down / __shfl_xor calls
 *   - No duplicated helpers from hip_common.hip or hip_wmma.hip
 *   - All kernels are extern "C" with blockDim.x <= 256 and bounds checks
 */
#ifndef CINDER_WHISPER_OPS_HIP
#define CINDER_WHISPER_OPS_HIP

#include "hip/core/hip_common.hip"
#include "hip/core/hip_wmma.hip"

static constexpr uint32_t WH_ATTN_MAX_HEAD_DIM  = 256u;
static constexpr uint32_t WH_ATTN_DIMS_PER_LANE = WH_ATTN_MAX_HEAD_DIM / 32u;
static constexpr uint32_t WH_ATTN_WAVES         = 4u;

/* Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))). */
__device__ __forceinline__ float whisper_gelu_exact(float x)
{
	constexpr float kInvSqrt2 = 0.70710678118654752440f;
	return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

/* Sum across 256 threads (8 wave32 warps); every thread receives the total. */
__device__ __forceinline__ float whisper_block_sum256(float v, float *sh)
{
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t warp = threadIdx.x >> 5;
	v                   = wave32_sum(v);
	if (lane == 0u)
		sh[warp] = v;
	__syncthreads();
	if (warp == 0u) {
		float s = (lane < 8u) ? sh[lane] : 0.0f;
		s       = wave32_sum(s);
		if (lane == 0u)
			sh[0] = s;
	}
	__syncthreads();
	const float total = sh[0];
	__syncthreads();
	return total;
}

/* Load up to 16 consecutive u16 elements at p, zero-padding past avail. */
__device__ __forceinline__ void whisper_ld_u16x16(const uint16_t *p, uint32_t avail, uint32_t (&pk)[8])
{
	if (avail >= 16u && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
		const uint32_t *p32 = reinterpret_cast<const uint32_t *>(p);
#pragma unroll
		for (uint32_t j = 0u; j < 8u; j++)
			pk[j] = p32[j];
	} else {
#pragma unroll
		for (uint32_t j = 0u; j < 8u; j++) {
			const uint32_t lo = (2u * j < avail) ? p[2u * j] : 0u;
			const uint32_t hi = (2u * j + 1u < avail) ? p[2u * j + 1u] : 0u;
			pk[j]             = lo | (hi << 16);
		}
	}
}

/*
 * Shared online-softmax multi-head attention across Q[q_len, D], K[kv_len, D], V[kv_len, D].
 * Grid: (q_len, n_heads, 1), Block: (128, 1, 1). head_dim <= WH_ATTN_MAX_HEAD_DIM.
 */
__device__ __forceinline__ void whisper_mha_impl(const float *Q,
						 const float *K,
						 const float *V,
						 float       *O,
						 uint32_t     q_len,
						 uint32_t     kv_len,
						 uint32_t     n_heads,
						 uint32_t     head_dim,
						 float        scale,
						 bool         causal,
						 uint32_t     start_pos)
{
	const uint32_t qt = blockIdx.x;
	const uint32_t h  = blockIdx.y;
	if (qt >= q_len || h >= n_heads || head_dim == 0u || head_dim > WH_ATTN_MAX_HEAD_DIM)
		return;

	const uint32_t warp   = threadIdx.x >> 5;
	const uint32_t lane   = threadIdx.x & 31u;
	const uint64_t stride = static_cast<uint64_t>(n_heads) * head_dim;
	const uint32_t q_lim  = start_pos + qt + 1u;
	const uint32_t limit  = causal ? ((q_lim < kv_len) ? q_lim : kv_len) : kv_len;

	const float *qh = Q + static_cast<uint64_t>(qt) * stride + static_cast<uint64_t>(h) * head_dim;

	float qreg[WH_ATTN_DIMS_PER_LANE];
	float acc[WH_ATTN_DIMS_PER_LANE];
#pragma unroll
	for (uint32_t j = 0u; j < WH_ATTN_DIMS_PER_LANE; j++) {
		const uint32_t d = lane + 32u * j;
		qreg[j]          = (d < head_dim) ? qh[d] : 0.0f;
		acc[j]           = 0.0f;
	}

	float m = -INFINITY;
	float l = 0.0f;
	for (uint32_t kt = warp; kt < limit; kt += WH_ATTN_WAVES) {
		const float *kr = K + static_cast<uint64_t>(kt) * stride + static_cast<uint64_t>(h) * head_dim;
		const float *vr = V + static_cast<uint64_t>(kt) * stride + static_cast<uint64_t>(h) * head_dim;

		float dot = 0.0f;
#pragma unroll
		for (uint32_t j = 0u; j < WH_ATTN_DIMS_PER_LANE; j++) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim)
				dot = fmaf(qreg[j], kr[d], dot);
		}
		const float s = wave32_sum_all(dot) * scale;

		const float m_new = fmaxf(m, s);
		const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
		const float p     = expf(s - m_new);
		l                 = l * alpha + p;
#pragma unroll
		for (uint32_t j = 0u; j < WH_ATTN_DIMS_PER_LANE; j++) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim)
				acc[j] = acc[j] * alpha + p * vr[d];
		}
		m = m_new;
	}

	__shared__ float sh_m[WH_ATTN_WAVES];
	__shared__ float sh_l[WH_ATTN_WAVES];
	__shared__ float sh_acc[WH_ATTN_WAVES][WH_ATTN_MAX_HEAD_DIM];
	if (lane == 0u) {
		sh_m[warp] = m;
		sh_l[warp] = l;
	}
#pragma unroll
	for (uint32_t j = 0u; j < WH_ATTN_DIMS_PER_LANE; j++) {
		const uint32_t d = lane + 32u * j;
		if (d < head_dim)
			sh_acc[warp][d] = acc[j];
	}
	__syncthreads();

	float m_all = -INFINITY;
	for (uint32_t w = 0u; w < WH_ATTN_WAVES; w++) {
		if (sh_l[w] > 0.0f)
			m_all = fmaxf(m_all, sh_m[w]);
	}

	float l_all = 0.0f;
	float wgt[WH_ATTN_WAVES];
	for (uint32_t w = 0u; w < WH_ATTN_WAVES; w++) {
		wgt[w] = (sh_l[w] > 0.0f) ? expf(sh_m[w] - m_all) : 0.0f;
		l_all += sh_l[w] * wgt[w];
	}
	const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

	float *oh = O + static_cast<uint64_t>(qt) * stride + static_cast<uint64_t>(h) * head_dim;
	for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
		float a = 0.0f;
		for (uint32_t w = 0u; w < WH_ATTN_WAVES; w++)
			a += sh_acc[w][d] * wgt[w];
		oh[d] = a * inv_l;
	}
}

/* -------------------------------------------------------------------------- */
/* Conv1d (k=3, pad=1, stride=1 or 2) + exact GELU                            */
/*   in  [in_ch, in_len] FP32                                                 */
/*   w   [out_ch, in_ch, 3] FP16                                              */
/*   b   [out_ch] FP32                                                        */
/*   out [out_ch, out_len] FP32                                               */
/*   Grid: (ceil(out_len / 256), out_ch, 1), Block: (256, 1, 1)               */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void whisper_conv1d_gelu_f16(const float    *in,
									  const uint16_t *w,
									  const float    *b,
									  float          *out,
									  uint32_t        in_ch,
									  uint32_t        in_len,
									  uint32_t        out_ch,
									  uint32_t        out_len,
									  uint32_t        stride)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t o = blockIdx.y;
	if (t >= out_len || o >= out_ch || stride == 0u || in_len == 0u)
		return;

	const int64_t   base_t = static_cast<int64_t>(t) * static_cast<int64_t>(stride) - 1;
	const int64_t   len64  = static_cast<int64_t>(in_len);
	const uint16_t *w_o    = w + static_cast<uint64_t>(o) * static_cast<uint64_t>(in_ch) * 3ull;
	float           acc    = (b != nullptr) ? b[o] : 0.0f;

	for (uint32_t ic = 0u; ic < in_ch; ic++) {
		const float    *xin = in + static_cast<uint64_t>(ic) * in_len;
		const uint16_t *wic = w_o + static_cast<uint64_t>(ic) * 3ull;
		const float     w0  = f16_bits_to_f32(wic[0]);
		const float     w1  = f16_bits_to_f32(wic[1]);
		const float     w2  = f16_bits_to_f32(wic[2]);
		if (base_t >= 0 && base_t < len64)
			acc = fmaf(xin[base_t], w0, acc);
		const int64_t t1 = base_t + 1;
		if (t1 >= 0 && t1 < len64)
			acc = fmaf(xin[t1], w1, acc);
		const int64_t t2 = base_t + 2;
		if (t2 >= 0 && t2 < len64)
			acc = fmaf(xin[t2], w2, acc);
	}

	out[static_cast<uint64_t>(o) * out_len + t] = whisper_gelu_exact(acc);
}

/* -------------------------------------------------------------------------- */
/* Transpose [d_model, n_frames] conv output to [n_frames, d_model] + pos_emb */
/*   Grid: (ceil(n_frames * d_model / 256), 1, 1), Block: (256, 1, 1)         */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void whisper_add_pos_f16(const float    *conv_out,
								      const uint16_t *pos_emb,
								      float          *out,
								      uint32_t        n_frames,
								      uint32_t        d_model)
{
	if (n_frames == 0u || d_model == 0u)
		return;
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_frames) * d_model;
	if (gid >= total)
		return;

	const uint32_t t = static_cast<uint32_t>(gid / d_model);
	const uint32_t c = static_cast<uint32_t>(gid - static_cast<uint64_t>(t) * d_model);
	out[gid]         = conv_out[static_cast<uint64_t>(c) * n_frames + t] + f16_bits_to_f32(pos_emb[gid]);
}

/* -------------------------------------------------------------------------- */
/* Decoder token + positional embedding lookup (FP16 tables -> FP32)          */
/*   Grid: (ceil(n_tokens * d_model / 256), 1, 1), Block: (256, 1, 1)         */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void whisper_embed_tokens_f16(const int32_t  *token_ids,
									   const uint16_t *tok_emb,
									   const uint16_t *pos_emb,
									   float          *out,
									   uint32_t        n_tokens,
									   uint32_t        start_pos,
									   uint32_t        d_model,
									   uint32_t        vocab_size)
{
	if (n_tokens == 0u || d_model == 0u)
		return;
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * d_model;
	if (gid >= total)
		return;

	const uint32_t i   = static_cast<uint32_t>(gid / d_model);
	const uint32_t j   = static_cast<uint32_t>(gid - static_cast<uint64_t>(i) * d_model);
	const int32_t  tid = token_ids[i];
	if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) {
		out[gid] = 0.0f;
		return;
	}
	const float te = f16_bits_to_f32(tok_emb[static_cast<uint64_t>(tid) * d_model + j]);
	const float pe = f16_bits_to_f32(pos_emb[static_cast<uint64_t>(start_pos + i) * d_model + j]);
	out[gid]       = te + pe;
}

/* -------------------------------------------------------------------------- */
/* Per-row LayerNorm (FP32 activations & affine params; in-place safe)        */
/*   Grid: (n_rows, 1, 1), Block: (256, 1, 1)                                 */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void whisper_layernorm_f16(const float *x,
									const float *w,
									const float *b,
									float       *out,
									uint32_t     n_rows,
									uint32_t     dim,
									float        eps)
{
	__shared__ float sh[8];
	const uint32_t   r = blockIdx.x;
	if (r >= n_rows || dim == 0u)
		return;

	const float *xi = x + static_cast<uint64_t>(r) * dim;
	float       *yo = out + static_cast<uint64_t>(r) * dim;

	float s = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += 256u)
		s += xi[i];
	const float mean = whisper_block_sum256(s, sh) / static_cast<float>(dim);

	float ss = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += 256u) {
		const float d = xi[i] - mean;
		ss            = fmaf(d, d, ss);
	}
	const float inv = rsqrtf(whisper_block_sum256(ss, sh) / static_cast<float>(dim) + eps);

	for (uint32_t i = threadIdx.x; i < dim; i += 256u) {
		float v = (xi[i] - mean) * inv;
		if (w != nullptr)
			v *= w[i];
		if (b != nullptr)
			v += b[i];
		yo[i] = v;
	}
}

/* -------------------------------------------------------------------------- */
/* Linear GEMM (M > 1): C[M, N] = A[M, K] * B[N, K]^T (+ bias) + GELU / res   */
/*   Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (128, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void whisper_gemm_bias_f16(const float    *A,
									const uint16_t *B,
									const float    *bias,
									float          *C,
									uint32_t        M,
									uint32_t        N,
									uint32_t        K,
									uint32_t        has_bias,
									uint32_t        apply_gelu,
									uint32_t        add_residual)
{
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (M == 0u || N == 0u || K == 0u || n0 >= N || m0 >= M)
		return;

	const uint32_t rows_valid = (M - m0 < WMMA_BM) ? (M - m0) : WMMA_BM;
	float         *C_tile     = C + static_cast<uint64_t>(m0) * N;

	hip_wmma_gemm_block_epi<gpu_f16>(
		A + static_cast<uint64_t>(m0) * K, rows_valid, K,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			const uint32_t row = tid >> 1;
			const uint32_t kh  = tid & 1u;
			gpu_f16       *dst = sh_B + row * WMMA_LDS + kh * 16u;
			const uint32_t n   = n0 + row;
			const uint32_t kb  = k0 + kh * 16u;
			if (n >= N || kb >= K) {
				wmma_zero16<gpu_f16>(dst);
				return;
			}
			uint32_t pk[8];
			whisper_ld_u16x16(B + static_cast<uint64_t>(n) * K + kb, K - kb, pk);
			wmma_store_pk16<gpu_f16>(dst, pk);
		},
		[&](const f32x8 (&c)[2][2], uint32_t wave, uint32_t lane) {
			const uint32_t wm = wave >> 1;
			const uint32_t wn = wave & 1u;
#pragma unroll
			for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
				for (uint32_t fj = 0u; fj < 2u; fj++) {
					const uint32_t col_base = n0 + wn * 32u + fj * 16u;
					const uint32_t row_base = wm * 32u + fi * 16u;
#pragma unroll
					for (uint32_t e = 0u; e < 8u; e++) {
						const uint32_t col = col_base + wmma_c_col(lane, e);
						const uint32_t row = row_base + wmma_c_row(lane, e);
						if (col < N && row < rows_valid) {
							float val = c[fi][fj][e];
							if (has_bias != 0u && bias != nullptr)
								val += bias[col];
							if (apply_gelu != 0u)
								val = whisper_gelu_exact(val);
							float *dst = C_tile + static_cast<uint64_t>(row) * N + col;
							*dst       = (add_residual != 0u) ? (*dst + val) : val;
						}
					}
				}
			}
		});
}

/* -------------------------------------------------------------------------- */
/* Linear GEMV (M = 1): y[N] = x[K] * B[N, K]^T (+ bias) + GELU / residual    */
/*   Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1) (1 wave32 per output row)  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void whisper_gemv_bias_f16(const float    *x,
									const uint16_t *B,
									const float    *bias,
									float          *y,
									uint32_t        N,
									uint32_t        K,
									uint32_t        has_bias,
									uint32_t        apply_gelu,
									uint32_t        add_residual)
{
	const uint32_t warp = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t n    = blockIdx.x * 8u + warp;
	if (n >= N || K == 0u)
		return;

	const uint16_t *w   = B + static_cast<uint64_t>(n) * K;
	float           acc = 0.0f;
	for (uint32_t k = lane; k < K; k += 32u)
		acc = fmaf(x[k], f16_bits_to_f32(w[k]), acc);

	acc = wave32_sum(acc);
	if (lane == 0u) {
		float val = acc;
		if (has_bias != 0u && bias != nullptr)
			val += bias[n];
		if (apply_gelu != 0u)
			val = whisper_gelu_exact(val);
		y[n] = (add_residual != 0u) ? (y[n] + val) : val;
	}
}

/* -------------------------------------------------------------------------- */
/* Multi-Head Attention: encoder bidirectional, decoder causal, decoder cross */
/*   Grid: (q_len, n_heads, 1), Block: (128, 1, 1)                            */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void whisper_mha_encoder_f16(const float *Q,
									  const float *K,
									  const float *V,
									  float       *O,
									  uint32_t     n_frames,
									  uint32_t     n_heads,
									  uint32_t     head_dim,
									  float        scale)
{
	if (n_frames == 0u)
		return;
	whisper_mha_impl(Q, K, V, O, n_frames, n_frames, n_heads, head_dim, scale, false, 0u);
}

extern "C" __global__ __launch_bounds__(128) void whisper_mha_self_causal_f16(const float *Q,
									      const float *K_cache,
									      const float *V_cache,
									      float       *O,
									      uint32_t     n_tokens,
									      uint32_t     kv_len,
									      uint32_t     start_pos,
									      uint32_t     n_heads,
									      uint32_t     head_dim,
									      float        scale)
{
	if (n_tokens == 0u || kv_len == 0u)
		return;
	whisper_mha_impl(Q, K_cache, V_cache, O, n_tokens, kv_len, n_heads, head_dim, scale, true, start_pos);
}

extern "C" __global__ __launch_bounds__(128) void whisper_mha_cross_f16(const float *Q,
									const float *K_enc,
									const float *V_enc,
									float       *O,
									uint32_t     n_tokens,
									uint32_t     enc_frames,
									uint32_t     n_heads,
									uint32_t     head_dim,
									float        scale)
{
	if (n_tokens == 0u || enc_frames == 0u)
		return;
	whisper_mha_impl(Q, K_enc, V_enc, O, n_tokens, enc_frames, n_heads, head_dim, scale, false, 0u);
}

/* -------------------------------------------------------------------------- */
/* LM head: logits[v] = sum_{j=0..d_model-1} x[j] * W[v, j]                   */
/*   Grid: (ceil(vocab_size / 8), 1, 1), Block: (256, 1, 1)                   */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void whisper_lm_head_f16(const float    *x,
								      const uint16_t *W,
								      float          *logits,
								      uint32_t        vocab_size,
								      uint32_t        d_model)
{
	const uint32_t warp = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t v    = blockIdx.x * 8u + warp;
	if (v >= vocab_size || d_model == 0u)
		return;

	const uint16_t *wv  = W + static_cast<uint64_t>(v) * d_model;
	float           acc = 0.0f;
	for (uint32_t j = lane; j < d_model; j += 32u)
		acc = fmaf(x[j], f16_bits_to_f32(wv[j]), acc);

	acc = wave32_sum(acc);
	if (lane == 0u)
		logits[v] = acc;
}

#endif /* CINDER_WHISPER_OPS_HIP */
