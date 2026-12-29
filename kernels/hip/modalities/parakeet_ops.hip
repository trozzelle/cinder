/*
 * Cinder: engine/kernels/parakeet_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 kernels for NVIDIA
 * Parakeet FastConformer-TDT speech-to-text inference (engine/parakeet_hip.cpp),
 * included by r9700_ops.hip.
 *
 * Precision contract:
 *   - Linear projection matrices are FP16 (uint16_t IEEE-754 bits)
 *   - Conv2d / depthwise Conv1d (BN-folded) / LSTM weights, LayerNorm affine
 *     params, biases, embeddings, activations, and logits are FP32
 *
 * Hardware invariants:
 *   - Zero PCIe/system atomics
 *   - Wave32 reductions exclusively via hip_common.hip helpers (wave32_sum /
 *     wave32_sum_all); zero raw __shfl_down / __shfl_xor calls
 *   - No duplicated helpers from hip_common.hip or hip_wmma.hip
 *   - Trailing __syncthreads() in shared-memory reductions to prevent WAR races
 *   - Lean register/LDS footprint for 0 scratch across all gfx1201 kernels
 */
#ifndef CINDER_PARAKEET_OPS_HIP
#define CINDER_PARAKEET_OPS_HIP

#include "hip/core/hip_common.hip"
#include "hip/core/hip_wmma.hip"

static constexpr uint32_t PK_ATTN_MAX_HEAD_DIM  = 256u;
static constexpr uint32_t PK_ATTN_DIMS_PER_LANE = PK_ATTN_MAX_HEAD_DIM / 32u;
static constexpr uint32_t PK_ATTN_WAVES         = 4u;

/* Sum across 256 threads (8 wave32 warps); every thread receives the total. */
__device__ __forceinline__ float parakeet_block_sum256(float v, float *sh)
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
__device__ __forceinline__ void parakeet_ld_u16x16(const uint16_t *p, uint32_t avail, uint32_t (&pk)[8])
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

/* -------------------------------------------------------------------------- */
/* Transpose [C, T, W] -> [T, C, W] (covers [F, T] -> [T, F] and subsampling) */
/*   Grid: (ceil((C * T * W) / 256), 1, 1), Block: (256, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void parakeet_transpose_ctw_f32(const float *in,
									     float       *out,
									     uint32_t     C,
									     uint32_t     T,
									     uint32_t     W)
{
	if (C == 0u || T == 0u || W == 0u)
		return;
	const uint64_t total = static_cast<uint64_t>(C) * T * W;
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total)
		return;

	const uint64_t w  = gid % W;
	const uint64_t tc = gid / W;
	const uint64_t c  = tc % C;
	const uint64_t t  = tc / C;
	out[gid]          = in[(c * T + t) * W + w];
}

/* -------------------------------------------------------------------------- */
/* 2D Convolution (grouped or dense) + optional ReLU                          */
/*   in  [groups * in_ch, in_h, in_w] FP32                                    */
/*   w   [out_ch, in_ch, kh, kw] FP32                                         */
/*   b   [out_ch] FP32 (nullable)                                             */
/*   out [out_ch, out_h, out_w] FP32                                          */
/*   Grid: (ceil((out_h * out_w) / 256), out_ch, 1), Block: (256, 1, 1)       */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void parakeet_conv2d_f32(const float *in,
								      const float *w,
								      const float *b,
								      float       *out,
								      uint32_t     in_h,
								      uint32_t     in_w,
								      uint32_t     out_ch,
								      uint32_t     in_ch,
								      uint32_t     kh,
								      uint32_t     kw,
								      uint32_t     groups,
								      uint32_t     stride,
								      uint32_t     pad,
								      uint32_t     out_h,
								      uint32_t     out_w,
								      uint32_t     apply_relu)
{
	const uint64_t total_hw = static_cast<uint64_t>(out_h) * out_w;
	const uint64_t hw       = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint32_t o        = blockIdx.y;
	if (hw >= total_hw || o >= out_ch || groups == 0u || stride == 0u || in_h == 0u || in_w == 0u)
		return;

	const uint32_t out_per_group = out_ch / groups;
	if (out_per_group == 0u)
		return;

	const uint32_t oh      = static_cast<uint32_t>(hw / out_w);
	const uint32_t ow      = static_cast<uint32_t>(hw - static_cast<uint64_t>(oh) * out_w);
	const uint32_t g       = o / out_per_group;
	const uint32_t ic_base = g * in_ch;
	const int64_t  h0      = static_cast<int64_t>(oh) * stride - static_cast<int64_t>(pad);
	const int64_t  w0      = static_cast<int64_t>(ow) * stride - static_cast<int64_t>(pad);
	const int64_t  ih_lim  = static_cast<int64_t>(in_h);
	const int64_t  iw_lim  = static_cast<int64_t>(in_w);

	const float *wo  = w + static_cast<uint64_t>(o) * in_ch * kh * kw;
	float        acc = (b != nullptr) ? b[o] : 0.0f;

	for (uint32_t ic = 0u; ic < in_ch; ic++) {
		const float *xin = in + static_cast<uint64_t>(ic_base + ic) * in_h * in_w;
		const float *wic = wo + static_cast<uint64_t>(ic) * kh * kw;
		for (uint32_t kh_i = 0u; kh_i < kh; kh_i++) {
			const int64_t ih = h0 + static_cast<int64_t>(kh_i);
			if (ih < 0 || ih >= ih_lim)
				continue;
			const float *xrow = xin + static_cast<uint64_t>(ih) * in_w;
			const float *wrow = wic + static_cast<uint64_t>(kh_i) * kw;
			for (uint32_t kw_i = 0u; kw_i < kw; kw_i++) {
				const int64_t iw = w0 + static_cast<int64_t>(kw_i);
				if (iw >= 0 && iw < iw_lim)
					acc = fmaf(xrow[iw], wrow[kw_i], acc);
			}
		}
	}

	if (apply_relu != 0u && acc < 0.0f)
		acc = 0.0f;
	out[static_cast<uint64_t>(o) * total_hw + hw] = acc;
}

/* -------------------------------------------------------------------------- */
/* Per-row LayerNorm (FP32 activations & affine params; in-place safe)        */
/*   Grid: (n_rows, 1, 1), Block: (256, 1, 1)                                 */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void parakeet_layernorm_f32(const float *x,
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
	const float mean = parakeet_block_sum256(s, sh) / static_cast<float>(dim);

	float ss = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += 256u) {
		const float d = xi[i] - mean;
		ss            = fmaf(d, d, ss);
	}
	const float inv = rsqrtf(parakeet_block_sum256(ss, sh) / static_cast<float>(dim) + eps);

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
/* Linear GEMM (M >= 1): C[M, N] = A[M, K] * B[N, K]^T (+ bias) + opt SiLU    */
/*   Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (128, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void parakeet_gemm_f16_f32(const float    *A,
									const uint16_t *B,
									const float    *bias,
									float          *C,
									uint32_t        M,
									uint32_t        N,
									uint32_t        K,
									uint32_t        has_bias,
									uint32_t        apply_silu)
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
			parakeet_ld_u16x16(B + static_cast<uint64_t>(n) * K + kb, K - kb, pk);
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
							if (apply_silu != 0u)
								val = silu_f32(val);
							C_tile[static_cast<uint64_t>(row) * N + col] = val;
						}
					}
				}
			}
		});
}

/* -------------------------------------------------------------------------- */
/* FastConformer Relative-Positional Multi-Head Self-Attention                */
/*   Q, K, V, O: [T, n_heads * head_dim] FP32                                 */
/*   P:          [2 * T - 1, n_heads * head_dim] FP32                         */
/*   pos_bias_u, pos_bias_v: [n_heads, head_dim] FP32                         */
/*   Grid: (T, n_heads, 1), Block: (128, 1, 1)                                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void parakeet_rel_pos_attn_f32(const float *Q,
									    const float *K,
									    const float *V,
									    const float *P,
									    const float *pos_bias_u,
									    const float *pos_bias_v,
									    float       *O,
									    uint32_t     T,
									    uint32_t     n_heads,
									    uint32_t     head_dim,
									    float        scale)
{
	const uint32_t qi = blockIdx.x;
	const uint32_t h  = blockIdx.y;
	if (qi >= T || h >= n_heads || head_dim == 0u || head_dim > PK_ATTN_MAX_HEAD_DIM)
		return;

	const uint32_t warp   = threadIdx.x >> 5;
	const uint32_t lane   = threadIdx.x & 31u;
	const uint64_t stride = static_cast<uint64_t>(n_heads) * head_dim;

	const float *qh = Q + static_cast<uint64_t>(qi) * stride + static_cast<uint64_t>(h) * head_dim;
	const float *bu = pos_bias_u + static_cast<uint64_t>(h) * head_dim;
	const float *bv = pos_bias_v + static_cast<uint64_t>(h) * head_dim;

	float q_u[PK_ATTN_DIMS_PER_LANE];
	float q_v[PK_ATTN_DIMS_PER_LANE];
	float acc[PK_ATTN_DIMS_PER_LANE];
#pragma unroll
	for (uint32_t j = 0u; j < PK_ATTN_DIMS_PER_LANE; j++) {
		const uint32_t d = lane + 32u * j;
		if (d < head_dim) {
			const float qv = qh[d];
			q_u[j]         = qv + bu[d];
			q_v[j]         = qv + bv[d];
		} else {
			q_u[j] = 0.0f;
			q_v[j] = 0.0f;
		}
		acc[j] = 0.0f;
	}

	float m = -INFINITY;
	float l = 0.0f;
	for (uint32_t ki = warp; ki < T; ki += PK_ATTN_WAVES) {
		const float   *kr    = K + static_cast<uint64_t>(ki) * stride + static_cast<uint64_t>(h) * head_dim;
		const float   *vr    = V + static_cast<uint64_t>(ki) * stride + static_cast<uint64_t>(h) * head_dim;
		const uint32_t p_idx = (T - 1u) + ki - qi;
		const float   *pr    = P + static_cast<uint64_t>(p_idx) * stride + static_cast<uint64_t>(h) * head_dim;

		float dot = 0.0f;
#pragma unroll
		for (uint32_t j = 0u; j < PK_ATTN_DIMS_PER_LANE; j++) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim) {
				dot = fmaf(q_u[j], kr[d], dot);
				dot = fmaf(q_v[j], pr[d], dot);
			}
		}
		const float s = wave32_sum_all(dot) * scale;

		const float m_new = fmaxf(m, s);
		const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
		const float p     = expf(s - m_new);
		l                 = l * alpha + p;
#pragma unroll
		for (uint32_t j = 0u; j < PK_ATTN_DIMS_PER_LANE; j++) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim)
				acc[j] = acc[j] * alpha + p * vr[d];
		}
		m = m_new;
	}

	__shared__ float sh_m[PK_ATTN_WAVES];
	__shared__ float sh_l[PK_ATTN_WAVES];
	__shared__ float sh_acc[PK_ATTN_WAVES][PK_ATTN_MAX_HEAD_DIM];
	if (lane == 0u) {
		sh_m[warp] = m;
		sh_l[warp] = l;
	}
#pragma unroll
	for (uint32_t j = 0u; j < PK_ATTN_DIMS_PER_LANE; j++) {
		const uint32_t d = lane + 32u * j;
		if (d < head_dim)
			sh_acc[warp][d] = acc[j];
	}
	__syncthreads();

	float m_all = -INFINITY;
	for (uint32_t w = 0u; w < PK_ATTN_WAVES; w++) {
		if (sh_l[w] > 0.0f)
			m_all = fmaxf(m_all, sh_m[w]);
	}

	float l_all = 0.0f;
	float wgt[PK_ATTN_WAVES];
	for (uint32_t w = 0u; w < PK_ATTN_WAVES; w++) {
		wgt[w] = (sh_l[w] > 0.0f) ? expf(sh_m[w] - m_all) : 0.0f;
		l_all += sh_l[w] * wgt[w];
	}
	const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

	float *oh = O + static_cast<uint64_t>(qi) * stride + static_cast<uint64_t>(h) * head_dim;
	for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
		float a = 0.0f;
		for (uint32_t w = 0u; w < PK_ATTN_WAVES; w++)
			a += sh_acc[w][d] * wgt[w];
		oh[d] = a * inv_l;
	}
}

/* -------------------------------------------------------------------------- */
/* Gated Linear Unit: out[r, c] = in[r, c] * sigmoid(in[r, dim + c])          */
/*   Grid: (ceil((n_rows * dim) / 256), 1, 1), Block: (256, 1, 1)             */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void parakeet_glu_f32(const float *in,
								   float       *out,
								   uint32_t     n_rows,
								   uint32_t     dim)
{
	if (n_rows == 0u || dim == 0u)
		return;
	const uint64_t total = static_cast<uint64_t>(n_rows) * dim;
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total)
		return;

	const uint64_t r       = gid / dim;
	const uint64_t c       = gid - r * dim;
	const uint64_t in_base = r * (2ull * dim) + c;
	out[gid]               = in[in_base] * sigmoid_f32(in[in_base + dim]);
}

/* -------------------------------------------------------------------------- */
/* Depthwise Conv1d (BN folded) + SiLU: in[T, C], w[C, K], b[C] -> out[T, C]  */
/*   Grid: (ceil((T * channels) / 256), 1, 1), Block: (256, 1, 1)             */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void parakeet_dw_conv1d_silu_f32(const float *in,
									       const float *w,
									       const float *b,
									       float       *out,
									       uint32_t     T,
									       uint32_t     channels,
									       uint32_t     kernel_size)
{
	if (T == 0u || channels == 0u || kernel_size == 0u)
		return;
	const uint64_t total = static_cast<uint64_t>(T) * channels;
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total)
		return;

	const uint32_t t   = static_cast<uint32_t>(gid / channels);
	const uint32_t c   = static_cast<uint32_t>(gid - static_cast<uint64_t>(t) * channels);
	const uint32_t pad = (kernel_size - 1u) / 2u;
	const float   *wc  = w + static_cast<uint64_t>(c) * kernel_size;
	const int64_t  t64 = static_cast<int64_t>(T);

	float acc = (b != nullptr) ? b[c] : 0.0f;
	for (uint32_t k = 0u; k < kernel_size; k++) {
		const int64_t src_t = static_cast<int64_t>(t) + static_cast<int64_t>(k) - static_cast<int64_t>(pad);
		if (src_t >= 0 && src_t < t64)
			acc = fmaf(in[static_cast<uint64_t>(src_t) * channels + c], wc[k], acc);
	}
	out[gid] = silu_f32(acc);
}

/* -------------------------------------------------------------------------- */
/* Scaled Residual Add / Scale: out[i] = res[i] + scale * src[i]              */
/*   When res == nullptr: out[i] = scale * src[i] (in-place safe)             */
/*   Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)                          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void parakeet_scaled_res_add_f32(const float *src,
									      const float *res,
									      float       *out,
									      float        scale,
									      uint32_t     n)
{
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	out[i] = (res != nullptr) ? fmaf(scale, src[i], res[i]) : (scale * src[i]);
}

/* -------------------------------------------------------------------------- */
/* Single-layer LSTM Step: gate order [i, f, g, o], wx/wh [4*H, H]            */
/*   x == nullptr treats input vector as zero (SOS / blank_as_pad).           */
/*   Grid: (H, 1, 1), Block: (128, 1, 1) (4 wave32 warps: 1 warp per gate)    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void parakeet_lstm_step_f32(const float *x,
									  const float *h_prev,
									  const float *c_prev,
									  const float *wx,
									  const float *wh,
									  const float *bias,
									  float       *h_next,
									  float       *c_next,
									  uint32_t     H)
{
	const uint32_t j = blockIdx.x;
	if (j >= H || H == 0u)
		return;

	const uint32_t gate = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t row  = gate * H + j;
	const float   *wxr  = wx + static_cast<uint64_t>(row) * H;
	const float   *whr  = wh + static_cast<uint64_t>(row) * H;

	float acc = 0.0f;
	for (uint32_t k = lane; k < H; k += 32u) {
		const float xv = (x != nullptr) ? x[k] : 0.0f;
		acc            = fmaf(xv, wxr[k], acc);
		acc            = fmaf(h_prev[k], whr[k], acc);
	}
	acc = wave32_sum(acc);

	__shared__ float sh_gates[4];
	if (lane == 0u)
		sh_gates[gate] = acc + ((bias != nullptr) ? bias[row] : 0.0f);
	__syncthreads();

	if (threadIdx.x == 0u) {
		const float ig    = sigmoid_f32(sh_gates[0]);
		const float fg    = sigmoid_f32(sh_gates[1]);
		const float gg    = tanhf(sh_gates[2]);
		const float og    = sigmoid_f32(sh_gates[3]);
		const float c_new = fg * c_prev[j] + ig * gg;
		const float h_new = og * tanhf(c_new);
		c_next[j]         = c_new;
		h_next[j]         = h_new;
	}
}

/* -------------------------------------------------------------------------- */
/* Joint ReLU: out[i] = max(0, enc_j[i] + pred_j[i])                          */
/*   Grid: (ceil(dim / 256), 1, 1), Block: (256, 1, 1)                        */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void parakeet_joint_relu_f32(const float *enc_j,
									  const float *pred_j,
									  float       *out,
									  uint32_t     dim)
{
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= dim)
		return;
	const float s = enc_j[i] + pred_j[i];
	out[i]        = (s > 0.0f) ? s : 0.0f;
}

#endif /* CINDER_PARAKEET_OPS_HIP */
