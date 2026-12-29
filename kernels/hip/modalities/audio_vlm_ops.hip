/*
 * Cinder: engine/kernels/audio_vlm_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 kernels for
 * Audio-in-VLM encoders (Gemma 4 USM AudioConformer & Qwen2.5-Omni Audio Tower),
 * included by r9700_ops.hip.
 *
 * Hardware invariants:
 *   - Zero PCIe/system atomics
 *   - Wave32 reductions exclusively via hip_common.hip helpers (wave32_sum /
 *     wave32_sum_all); zero raw __shfl_down / __shfl_xor calls
 *   - Reuses f16_bits_to_f32 / silu_f32 / sigmoid_f32 from hip_common.hip
 *   - 0 scratch spilling on gfx1201 (explicitly unrolled VGPR tiles)
 *   - All kernels are extern "C" with plain scalar/pointer arguments
 */
#ifndef CINDER_AUDIO_VLM_OPS_HIP
#define CINDER_AUDIO_VLM_OPS_HIP

#include "hip/core/hip_common.hip"

static constexpr uint32_t AVLM_ATTN_MAX_HD = 256u;
static constexpr uint32_t AVLM_ATTN_DPL = AVLM_ATTN_MAX_HD / 32u;
static constexpr uint32_t AVLM_ATTN_WAVES = 4u;

__device__ __forceinline__ float avlm_gelu_exact(float x)
{
	constexpr float kInvSqrt2 = 0.70710678118654752440f;
	return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__device__ __forceinline__ float avlm_block_sum(float v, float *sh, uint32_t n_warps)
{
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t warp = threadIdx.x >> 5;
	v = wave32_sum(v);
	if (lane == 0u)
		sh[warp] = v;
	__syncthreads();
	if (warp == 0u) {
		float s = (lane < n_warps) ? sh[lane] : 0.0f;
		s = wave32_sum(s);
		if (lane == 0u)
			sh[0] = s;
	}
	__syncthreads();
	const float total = sh[0];
	__syncthreads();
	return total;
}

__device__ __forceinline__ void avlm_store_gemm_elem(float acc, uint32_t r, uint32_t c, uint32_t M,
                                                     uint32_t N, uint32_t flags, float omin,
                                                     float omax, const float *bias,
                                                     const float *res, float *Y)
{
	if (r >= M || c >= N)
		return;
	if ((flags & 1u) != 0u)
		acc += bias[c];
	if ((flags & 2u) != 0u)
		acc = fminf(fmaxf(acc, omin), omax);
	const uint32_t act = (flags >> 3) & 3u;
	if (act == 1u)
		acc = silu_f32(acc);
	else if (act == 2u)
		acc = avlm_gelu_exact(acc);
	const uint64_t idx = static_cast<uint64_t>(r) * N + c;
	if ((flags & 4u) != 0u)
		acc += res[idx];
	Y[idx] = acc;
}

/* 1. Conv2d [in_ch, in_h, in_w] -> [out_ch, out_h, out_w] + per-(oh, ow) channel RMSNorm + ReLU */
extern "C" __global__ void audio_vlm_conv2d_rmsnorm_relu_f32(const float *in_chw,
                                                             const float *weight,
                                                             const float *bias,
                                                             const float *norm_w,
                                                             float *out_chw,
                                                             uint32_t in_ch,
                                                             uint32_t in_h,
                                                             uint32_t in_w,
                                                             uint32_t out_ch,
                                                             uint32_t out_h,
                                                             uint32_t out_w,
                                                             uint32_t kh,
                                                             uint32_t kw,
                                                             uint32_t stride,
                                                             uint32_t pad,
                                                             uint32_t has_bias,
                                                             float eps)
{
	const uint32_t pos = blockIdx.x;
	const uint32_t total_pos = out_h * out_w;
	if (pos >= total_pos || out_ch == 0u)
		return;
	const uint32_t oh = pos / out_w;
	const uint32_t ow = pos - oh * out_w;
	const uint64_t hw_in = static_cast<uint64_t>(in_h) * in_w;
	const uint64_t hw_out = static_cast<uint64_t>(out_h) * out_w;
	const uint64_t k_hw = static_cast<uint64_t>(kh) * kw;

	float ss = 0.0f;
	for (uint32_t o = threadIdx.x; o < out_ch; o += blockDim.x) {
		float acc = (has_bias != 0u) ? bias[o] : 0.0f;
		for (uint32_t ic = 0u; ic < in_ch; ++ic) {
			const float *xin = in_chw + static_cast<uint64_t>(ic) * hw_in;
			const float *wk =
				weight + (static_cast<uint64_t>(o) * in_ch + ic) * k_hw;
			for (uint32_t fy = 0u; fy < kh; ++fy) {
				const int ih = static_cast<int>(oh * stride + fy) -
				               static_cast<int>(pad);
				if (ih < 0 || ih >= static_cast<int>(in_h))
					continue;
				for (uint32_t fx = 0u; fx < kw; ++fx) {
					const int iw = static_cast<int>(ow * stride + fx) -
					               static_cast<int>(pad);
					if (iw < 0 || iw >= static_cast<int>(in_w))
						continue;
					acc = fmaf(xin[static_cast<uint64_t>(ih) * in_w + iw],
					           wk[static_cast<uint64_t>(fy) * kw + fx], acc);
				}
			}
		}
		out_chw[static_cast<uint64_t>(o) * hw_out + pos] = acc;
		ss = fmaf(acc, acc, ss);
	}

	__shared__ float sh[8];
	const float total_ss = avlm_block_sum(ss, sh, blockDim.x >> 5);
	const float inv = rsqrtf(total_ss / static_cast<float>(out_ch) + eps);

	for (uint32_t o = threadIdx.x; o < out_ch; o += blockDim.x) {
		const uint64_t idx = static_cast<uint64_t>(o) * hw_out + pos;
		const float nv = out_chw[idx] * inv * norm_w[o];
		out_chw[idx] = (nv > 0.0f) ? nv : 0.0f;
	}
}

/* 2. Flatten [C, H_in, F] -> [T_out, F * C] */
extern "C" __global__ void audio_vlm_flatten_chw_to_tfc_f32(const float *in_chw,
                                                            float *out_tfc,
                                                            uint32_t C,
                                                            uint32_t H_in,
                                                            uint32_t T_out,
                                                            uint32_t F)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t flat_dim = F * C;
	const uint32_t total = T_out * flat_dim;
	if (gid >= total)
		return;
	const uint32_t t = gid / flat_dim;
	const uint32_t rem = gid - t * flat_dim;
	const uint32_t f = rem / C;
	const uint32_t c = rem - f * C;
	out_tfc[gid] =
		in_chw[(static_cast<uint64_t>(c) * H_in + t) * F + static_cast<uint64_t>(f)];
}

/* 3. Per-row RMSNorm with optional SiLU (flags & 1) and scaled residual add (flags & 2) */
extern "C" __global__ void audio_vlm_rmsnorm_f32(const float *x,
                                                 const float *w,
                                                 const float *res_in,
                                                 float *y,
                                                 uint32_t rows,
                                                 uint32_t dim,
                                                 float eps,
                                                 float res_scale,
                                                 uint32_t flags)
{
	const uint32_t row = blockIdx.x;
	if (row >= rows || dim == 0u)
		return;
	const float *xr = x + static_cast<uint64_t>(row) * dim;
	const float *rr = res_in + static_cast<uint64_t>(row) * dim;
	float *yr = y + static_cast<uint64_t>(row) * dim;

	float ss = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
		const float v = xr[i];
		ss = fmaf(v, v, ss);
	}
	__shared__ float sh[8];
	const float total_ss = avlm_block_sum(ss, sh, blockDim.x >> 5);
	const float inv = rsqrtf(total_ss / static_cast<float>(dim) + eps);

	const bool apply_silu = (flags & 1u) != 0u;
	const bool add_res = (flags & 2u) != 0u;
	for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
		float v = xr[i] * inv * w[i];
		if (apply_silu)
			v = silu_f32(v);
		if (add_res)
			v = fmaf(res_scale, v, rr[i]);
		yr[i] = v;
	}
}

/* 4. Per-row LayerNorm (Qwen2.5-Omni) */
extern "C" __global__ void audio_vlm_layernorm_f32(const float *x,
                                                   const float *w,
                                                   const float *b,
                                                   float *y,
                                                   uint32_t rows,
                                                   uint32_t dim,
                                                   float eps,
                                                   uint32_t has_bias)
{
	const uint32_t row = blockIdx.x;
	if (row >= rows || dim == 0u)
		return;
	const float *xr = x + static_cast<uint64_t>(row) * dim;
	float *yr = y + static_cast<uint64_t>(row) * dim;

	__shared__ float sh[8];
	float sum = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
		sum += xr[i];
	const float mean = avlm_block_sum(sum, sh, blockDim.x >> 5) / static_cast<float>(dim);

	float var = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
		const float d = xr[i] - mean;
		var = fmaf(d, d, var);
	}
	const float inv = rsqrtf(avlm_block_sum(var, sh, blockDim.x >> 5) /
	                                 static_cast<float>(dim) +
	                         eps);

	for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
		const float nv = (xr[i] - mean) * inv;
		yr[i] = fmaf(nv, w[i], (has_bias != 0u) ? b[i] : 0.0f);
	}
}

/* 5. Clipped FP16-weight GEMM: Y[M, N] = act(clamp(clamp(X) @ W^T + bias)) + optional residual */
extern "C" __global__ void audio_vlm_clipped_gemm_f16(const float *X,
                                                      const uint16_t *W,
                                                      const float *bias,
                                                      const float *res,
                                                      float *Y,
                                                      uint32_t M,
                                                      uint32_t N,
                                                      uint32_t K,
                                                      uint32_t flags,
                                                      float imin,
                                                      float imax,
                                                      float omin,
                                                      float omax)
{
	constexpr uint32_t TK = 16u;
	__shared__ float shX[32][17];
	__shared__ float shW[32][17];

	const uint32_t row0 = blockIdx.y * 32u + threadIdx.y * 2u;
	const uint32_t col0 = blockIdx.x * 32u + threadIdx.x * 2u;
	const bool do_clip = (flags & 2u) != 0u;

	float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

	for (uint32_t k0 = 0u; k0 < K; k0 += TK) {
#pragma unroll
		for (uint32_t dy = 0u; dy < 2u; ++dy) {
			const uint32_t r = blockIdx.y * 32u + threadIdx.y * 2u + dy;
			const uint32_t k = k0 + threadIdx.x;
			float v = (r < M && k < K) ? X[static_cast<uint64_t>(r) * K + k] : 0.0f;
			if (do_clip && r < M && k < K)
				v = fminf(fmaxf(v, imin), imax);
			shX[threadIdx.y * 2u + dy][threadIdx.x] = v;
		}
#pragma unroll
		for (uint32_t dy = 0u; dy < 2u; ++dy) {
			const uint32_t c = blockIdx.x * 32u + threadIdx.y * 2u + dy;
			const uint32_t k = k0 + threadIdx.x;
			float v = (c < N && k < K)
			                  ? f16_bits_to_f32(W[static_cast<uint64_t>(c) * K + k])
			                  : 0.0f;
			shW[threadIdx.y * 2u + dy][threadIdx.x] = v;
		}
		__syncthreads();

		const uint32_t k_end = (K - k0 < TK) ? (K - k0) : TK;
		for (uint32_t kk = 0u; kk < k_end; ++kk) {
			const float x0 = shX[threadIdx.y * 2u + 0u][kk];
			const float x1 = shX[threadIdx.y * 2u + 1u][kk];
			const float w0 = shW[threadIdx.x * 2u + 0u][kk];
			const float w1 = shW[threadIdx.x * 2u + 1u][kk];
			acc00 = fmaf(x0, w0, acc00);
			acc01 = fmaf(x0, w1, acc01);
			acc10 = fmaf(x1, w0, acc10);
			acc11 = fmaf(x1, w1, acc11);
		}
		__syncthreads();
	}

	avlm_store_gemm_elem(acc00, row0 + 0u, col0 + 0u, M, N, flags, omin, omax, bias, res, Y);
	avlm_store_gemm_elem(acc01, row0 + 0u, col0 + 1u, M, N, flags, omin, omax, bias, res, Y);
	avlm_store_gemm_elem(acc10, row0 + 1u, col0 + 0u, M, N, flags, omin, omax, bias, res, Y);
	avlm_store_gemm_elem(acc11, row0 + 1u, col0 + 1u, M, N, flags, omin, omax, bias, res, Y);
}

/* 6. Gemma 4 chunked local relative self-attention (online softmax, 4 waves, hd <= 256) */
extern "C" __global__ void audio_vlm_gemma4_rel_attn_f32(const float *Q,
                                                         const float *K,
                                                         const float *V,
                                                         const float *rel_k,
                                                         const float *q_scale,
                                                         float *O,
                                                         uint32_t T,
                                                         uint32_t n_heads,
                                                         uint32_t head_dim,
                                                         uint32_t n_rel,
                                                         uint32_t chunk,
                                                         uint32_t c_left,
                                                         uint32_t c_right,
                                                         int32_t max_right,
                                                         float logit_cap)
{
	const uint32_t t = blockIdx.x;
	const uint32_t h = blockIdx.y;
	if (t >= T || h >= n_heads || head_dim == 0u || head_dim > AVLM_ATTN_MAX_HD || chunk == 0u)
		return;

	const uint32_t warp = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint64_t stride = static_cast<uint64_t>(n_heads) * head_dim;
	const uint32_t cid = t / chunk;
	const uint32_t c_start = cid * chunk;
	const uint32_t c_end = (c_start + chunk < T) ? (c_start + chunk) : T;
	const uint32_t k_lo = (c_start > c_left) ? (c_start - c_left) : 0u;
	const uint32_t k_hi = (c_end + c_right < T) ? (c_end + c_right) : T;

	const float *qt = Q + static_cast<uint64_t>(t) * stride + static_cast<uint64_t>(h) * head_dim;

	float qreg[AVLM_ATTN_DPL];
	float acc[AVLM_ATTN_DPL];
#pragma unroll
	for (uint32_t j = 0u; j < AVLM_ATTN_DPL; ++j) {
		const uint32_t d = lane + 32u * j;
		qreg[j] = (d < head_dim) ? (qt[d] * q_scale[d]) : 0.0f;
		acc[j] = 0.0f;
	}

	float m = -INFINITY;
	float l = 0.0f;
	for (uint32_t kp = k_lo + warp; kp < k_hi; kp += AVLM_ATTN_WAVES) {
		const float *kt = K + static_cast<uint64_t>(kp) * stride +
		                  static_cast<uint64_t>(h) * head_dim;
		const float *vt = V + static_cast<uint64_t>(kp) * stride +
		                  static_cast<uint64_t>(h) * head_dim;
		const int32_t rel = static_cast<int32_t>(t) - static_cast<int32_t>(kp);
		int32_t ridx = rel + max_right;
		if (ridx < 0)
			ridx = 0;
		else if (ridx >= static_cast<int32_t>(n_rel))
			ridx = static_cast<int32_t>(n_rel) - 1;
		const float *rk = rel_k + static_cast<uint64_t>(ridx) * stride +
		                  static_cast<uint64_t>(h) * head_dim;

		float dot = 0.0f;
#pragma unroll
		for (uint32_t j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim)
				dot = fmaf(qreg[j], kt[d] + rk[d], dot);
		}
		dot = wave32_sum_all(dot);
		if (logit_cap > 0.0f)
			dot = logit_cap * tanhf(dot / logit_cap);

		const float m_new = fmaxf(m, dot);
		const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
		const float beta = expf(dot - m_new);
		l = l * alpha + beta;
#pragma unroll
		for (uint32_t j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint32_t d = lane + 32u * j;
			const float vv = (d < head_dim) ? vt[d] : 0.0f;
			acc[j] = fmaf(beta, vv, acc[j] * alpha);
		}
		m = m_new;
	}

	__shared__ float sh_m[AVLM_ATTN_WAVES];
	__shared__ float sh_l[AVLM_ATTN_WAVES];
	__shared__ float sh_acc[AVLM_ATTN_WAVES][AVLM_ATTN_MAX_HD];

	if (lane == 0u) {
		sh_m[warp] = m;
		sh_l[warp] = l;
	}
#pragma unroll
	for (uint32_t j = 0u; j < AVLM_ATTN_DPL; ++j) {
		const uint32_t d = lane + 32u * j;
		if (d < head_dim)
			sh_acc[warp][d] = acc[j];
	}
	__syncthreads();

	if (warp == 0u) {
		float gm = sh_m[0];
#pragma unroll
		for (uint32_t s = 1u; s < AVLM_ATTN_WAVES; ++s)
			gm = fmaxf(gm, sh_m[s]);
		float w0 = (sh_l[0] > 0.0f) ? expf(sh_m[0] - gm) : 0.0f;
		float w1 = (sh_l[1] > 0.0f) ? expf(sh_m[1] - gm) : 0.0f;
		float w2 = (sh_l[2] > 0.0f) ? expf(sh_m[2] - gm) : 0.0f;
		float w3 = (sh_l[3] > 0.0f) ? expf(sh_m[3] - gm) : 0.0f;
		const float gl = sh_l[0] * w0 + sh_l[1] * w1 + sh_l[2] * w2 + sh_l[3] * w3;
		const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
		float *ot = O + static_cast<uint64_t>(t) * stride +
		            static_cast<uint64_t>(h) * head_dim;
#pragma unroll
		for (uint32_t j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim) {
				const float sum = w0 * sh_acc[0][d] + w1 * sh_acc[1][d] +
				                  w2 * sh_acc[2][d] + w3 * sh_acc[3][d];
				ot[d] = sum * inv;
			}
		}
	}
}

/* 7. GLU split: [T, 2*H] -> [T, H], y = a * sigmoid(b) */
extern "C" __global__ void audio_vlm_glu_f32(const float *src, float *dst, uint32_t T, uint32_t H)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = T * H;
	if (gid >= total)
		return;
	const uint32_t t = gid / H;
	const uint32_t c = gid - t * H;
	const uint64_t base = static_cast<uint64_t>(t) * (2u * H) + c;
	dst[gid] = src[base] * sigmoid_f32(src[base + H]);
}

/* 8. Causal depthwise Conv1d: [T, H] * [H, K] -> [T, H] with left-pad K-1 */
extern "C" __global__ void audio_vlm_causal_dw_conv1d_f32(const float *src,
                                                          const float *w,
                                                          float *dst,
                                                          uint32_t T,
                                                          uint32_t H,
                                                          uint32_t K)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = T * H;
	if (gid >= total)
		return;
	const uint32_t t = gid / H;
	const uint32_t c = gid - t * H;
	const int lpad = static_cast<int>(K) - 1;
	const float *wc = w + static_cast<uint64_t>(c) * K;
	float acc = 0.0f;
	for (uint32_t k = 0u; k < K; ++k) {
		const int pos = static_cast<int>(t) - lpad + static_cast<int>(k);
		if (pos >= 0 && pos < static_cast<int>(T))
			acc = fmaf(src[static_cast<uint64_t>(pos) * H + c], wc[k], acc);
	}
	dst[gid] = acc;
}

/* 9. Qwen2.5-Omni Conv1d (k=3, pad=1, stride=1|2) + exact GELU + optional transpose & pos add */
extern "C" __global__ void audio_vlm_omni_conv1d_gelu_f16(const float *in,
                                                          const uint16_t *w,
                                                          const float *bias,
                                                          const float *pos_emb,
                                                          float *out,
                                                          uint32_t in_ch,
                                                          uint32_t in_len,
                                                          uint32_t out_ch,
                                                          uint32_t out_len,
                                                          uint32_t stride,
                                                          uint32_t flags)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t o = blockIdx.y * blockDim.y + threadIdx.y;
	if (t >= out_len || o >= out_ch)
		return;
	const bool has_bias = (flags & 1u) != 0u;
	const bool transpose_out = (flags & 2u) != 0u;
	const bool add_pos = (flags & 4u) != 0u;

	float acc = has_bias ? bias[o] : 0.0f;
	const uint64_t w_row = static_cast<uint64_t>(o) * in_ch * 3ull;
	const int t_base = static_cast<int>(t * stride) - 1;
	for (uint32_t ic = 0u; ic < in_ch; ++ic) {
		const float *xin = in + static_cast<uint64_t>(ic) * in_len;
		const uint16_t *wk = w + w_row + static_cast<uint64_t>(ic) * 3ull;
#pragma unroll
		for (int k = 0; k < 3; ++k) {
			const int pos = t_base + k;
			if (pos >= 0 && pos < static_cast<int>(in_len))
				acc = fmaf(xin[pos], f16_bits_to_f32(wk[k]), acc);
		}
	}
	float v = avlm_gelu_exact(acc);
	if (transpose_out) {
		const uint64_t idx = static_cast<uint64_t>(t) * out_ch + o;
		if (add_pos)
			v += pos_emb[idx];
		out[idx] = v;
	} else {
		out[static_cast<uint64_t>(o) * out_len + t] = v;
	}
}

/* 10. Qwen2.5-Omni bidirectional MHA (online softmax, 4 waves, hd <= 256) */
extern "C" __global__ void audio_vlm_full_mha_f32(const float *Q,
                                                  const float *K,
                                                  const float *V,
                                                  float *O,
                                                  uint32_t T,
                                                  uint32_t n_heads,
                                                  uint32_t head_dim,
                                                  float scale)
{
	const uint32_t t = blockIdx.x;
	const uint32_t h = blockIdx.y;
	if (t >= T || h >= n_heads || head_dim == 0u || head_dim > AVLM_ATTN_MAX_HD)
		return;

	const uint32_t warp = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint64_t stride = static_cast<uint64_t>(n_heads) * head_dim;
	const float *qt = Q + static_cast<uint64_t>(t) * stride + static_cast<uint64_t>(h) * head_dim;

	float qreg[AVLM_ATTN_DPL];
	float acc[AVLM_ATTN_DPL];
#pragma unroll
	for (uint32_t j = 0u; j < AVLM_ATTN_DPL; ++j) {
		const uint32_t d = lane + 32u * j;
		qreg[j] = (d < head_dim) ? qt[d] : 0.0f;
		acc[j] = 0.0f;
	}

	float m = -INFINITY;
	float l = 0.0f;
	for (uint32_t kp = warp; kp < T; kp += AVLM_ATTN_WAVES) {
		const float *kt = K + static_cast<uint64_t>(kp) * stride +
		                  static_cast<uint64_t>(h) * head_dim;
		const float *vt = V + static_cast<uint64_t>(kp) * stride +
		                  static_cast<uint64_t>(h) * head_dim;

		float dot = 0.0f;
#pragma unroll
		for (uint32_t j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim)
				dot = fmaf(qreg[j], kt[d], dot);
		}
		dot = wave32_sum_all(dot) * scale;

		const float m_new = fmaxf(m, dot);
		const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
		const float beta = expf(dot - m_new);
		l = l * alpha + beta;
#pragma unroll
		for (uint32_t j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint32_t d = lane + 32u * j;
			const float vv = (d < head_dim) ? vt[d] : 0.0f;
			acc[j] = fmaf(beta, vv, acc[j] * alpha);
		}
		m = m_new;
	}

	__shared__ float sh_m[AVLM_ATTN_WAVES];
	__shared__ float sh_l[AVLM_ATTN_WAVES];
	__shared__ float sh_acc[AVLM_ATTN_WAVES][AVLM_ATTN_MAX_HD];

	if (lane == 0u) {
		sh_m[warp] = m;
		sh_l[warp] = l;
	}
#pragma unroll
	for (uint32_t j = 0u; j < AVLM_ATTN_DPL; ++j) {
		const uint32_t d = lane + 32u * j;
		if (d < head_dim)
			sh_acc[warp][d] = acc[j];
	}
	__syncthreads();

	if (warp == 0u) {
		float gm = sh_m[0];
#pragma unroll
		for (uint32_t s = 1u; s < AVLM_ATTN_WAVES; ++s)
			gm = fmaxf(gm, sh_m[s]);
		float w0 = (sh_l[0] > 0.0f) ? expf(sh_m[0] - gm) : 0.0f;
		float w1 = (sh_l[1] > 0.0f) ? expf(sh_m[1] - gm) : 0.0f;
		float w2 = (sh_l[2] > 0.0f) ? expf(sh_m[2] - gm) : 0.0f;
		float w3 = (sh_l[3] > 0.0f) ? expf(sh_m[3] - gm) : 0.0f;
		const float gl = sh_l[0] * w0 + sh_l[1] * w1 + sh_l[2] * w2 + sh_l[3] * w3;
		const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
		float *ot = O + static_cast<uint64_t>(t) * stride +
		            static_cast<uint64_t>(h) * head_dim;
#pragma unroll
		for (uint32_t j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim) {
				const float sum = w0 * sh_acc[0][d] + w1 * sh_acc[1][d] +
				                  w2 * sh_acc[2][d] + w3 * sh_acc[3][d];
				ot[d] = sum * inv;
			}
		}
	}
}

/* 11. AvgPool1d k=2, s=2: [T2, H] -> [T3, H] */
extern "C" __global__ void audio_vlm_avgpool1d_k2_f32(const float *src,
                                                      float *dst,
                                                      uint32_t T2,
                                                      uint32_t T3,
                                                      uint32_t H)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = T3 * H;
	if (gid >= total)
		return;
	const uint32_t t = gid / H;
	const uint32_t d = gid - t * H;
	const uint32_t s0 = t * 2u;
	const uint32_t s1 = (s0 + 1u < T2) ? (s0 + 1u) : (T2 - 1u);
	dst[gid] = 0.5f * (src[static_cast<uint64_t>(s0) * H + d] +
	                   src[static_cast<uint64_t>(s1) * H + d]);
}

#endif /* CINDER_AUDIO_VLM_OPS_HIP */
