/*
 * Cinder: kernels/hip/quant/quant_ggml_gemv.hip
 *
 * GGML vectorized matmul kernels (F32..BF16 narrow, fused gate_up_swiglu, Q4_0, IQ4_NL).
 */
#ifndef CINDER_QUANT_GGML_GEMV_HIP
#define CINDER_QUANT_GGML_GEMV_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* 2. Specialized quantized matrix multiplication kernels (all 26 GGML types) */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 8), 1), Block: (128, 1, 1)          */
/*    Decode (nt == 1) uses vectorized dot_quant_row_wave32<QTYPE>;           */
/*    Prefill (nt > 1) tiles up to 8 tokens per weight load.                  */
/*    Optional 2-plane global scale (has_gs != 0) applied in FP32 epilogue.   */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_f32(const float   *X,
				      const uint8_t *W,
				      const float   *bias,
				      float         *Y,
				      uint32_t       n_tokens,
				      uint32_t       K,
				      uint32_t       R,
				      uint32_t       row_bytes,
				      uint32_t       has_bias,
				      const float   *gs_buf,
				      uint32_t       has_gs)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wraw  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const float    gs    = (has_gs != 0u) ? gs_buf[0] : 1.0f;

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_F32>(xbase, wraw, K, lane) * gs;
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const float *wr = reinterpret_cast<const float *>(wraw);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = wr[i];
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + i], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]) * gs;
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_f16(const float   *X,
				      const uint8_t *W,
				      const float   *bias,
				      float         *Y,
				      uint32_t       n_tokens,
				      uint32_t       K,
				      uint32_t       R,
				      uint32_t       row_bytes,
				      uint32_t       has_bias,
				      const float   *gs_buf,
				      uint32_t       has_gs)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wraw  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	const float gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_F16>(xbase, wraw, K, lane) * gs;
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint16_t *wr = reinterpret_cast<const uint16_t *>(wraw);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = f16_bits_to_f32(wr[i]);
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + i], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]) * gs;
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_bf16(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias,
				       const float   *gs_buf,
				       uint32_t       has_gs)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wraw  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	const float gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_BF16>(xbase, wraw, K, lane) * gs;
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint16_t *wr = reinterpret_cast<const uint16_t *>(wraw);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = bf16_bits_to_f32(wr[i]);
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + i], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]) * gs;
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

/* Multi-warp-per-row narrow-R single-token decode (Grid: (R, 1, 1), Block: (128, 1, 1)). */
template <bool IS_BF16>
__device__ __forceinline__ void matmul_fp16_narrow_impl(const float   *X,
							const uint8_t *W,
							const float   *bias,
							float         *Y,
							uint32_t       K,
							uint32_t       R,
							uint32_t       row_bytes,
							uint32_t       has_bias)
{
	const uint32_t r = blockIdx.x;
	if (r >= R)
		return;
	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;
	const uint8_t *wraw = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	float sum = 0.0f;
	if ((K & 7u) == 0u && ((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(wraw)) & 15u) == 0u) {
		const uint32_t K8 = K >> 3;
		const float4  *x4 = reinterpret_cast<const float4 *>(X);
		const uint4   *w8 = reinterpret_cast<const uint4 *>(wraw);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = tid; i < K8; i += 128u) {
			const uint4  wv = w8[i];
			const float4 x0 = x4[2u * i];
			const float4 x1 = x4[2u * i + 1u];
			float a0, a1, a2, a3, b0, b1, b2, b3;
			if constexpr (IS_BF16) {
				bf16_u32_to_f32_pair(wv.x, a0, a1);
				bf16_u32_to_f32_pair(wv.y, a2, a3);
				bf16_u32_to_f32_pair(wv.z, b0, b1);
				bf16_u32_to_f32_pair(wv.w, b2, b3);
			} else {
				f16_u32_to_f32_pair(wv.x, a0, a1);
				f16_u32_to_f32_pair(wv.y, a2, a3);
				f16_u32_to_f32_pair(wv.z, b0, b1);
				f16_u32_to_f32_pair(wv.w, b2, b3);
			}
			s0 = fmaf(x0.x, a0, fmaf(x1.x, b0, s0));
			s1 = fmaf(x0.y, a1, fmaf(x1.y, b1, s1));
			s2 = fmaf(x0.z, a2, fmaf(x1.z, b2, s2));
			s3 = fmaf(x0.w, a3, fmaf(x1.w, b3, s3));
		}
		sum = (s0 + s1) + (s2 + s3);
	} else {
		const uint16_t *w16 = reinterpret_cast<const uint16_t *>(wraw);
		for (uint32_t i = tid; i < K; i += 128u) {
			const float wv = IS_BF16 ? bf16_bits_to_f32(w16[i]) : f16_bits_to_f32(w16[i]);
			sum = fmaf(X[i], wv, sum);
		}
	}

	sum = wave32_sum(sum);
	__shared__ float sh_warp[4];
	if (lane == 0u)
		sh_warp[warp] = sum;
	__syncthreads();
	if (tid == 0u) {
		float total = (sh_warp[0] + sh_warp[1]) + (sh_warp[2] + sh_warp[3]);
		if (has_bias != 0u)
			total += bias[r];
		Y[r] = total;
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_f16_narrow(const float   *X,
								    const uint8_t *W,
								    const float   *bias,
								    float         *Y,
								    uint32_t       n_tokens,
								    uint32_t       K,
								    uint32_t       R,
								    uint32_t       row_bytes,
								    uint32_t       has_bias)
{
	(void)n_tokens;
	matmul_fp16_narrow_impl<false>(X, W, bias, Y, K, R, row_bytes, has_bias);
}

extern "C" __global__ __launch_bounds__(128) void matmul_bf16_narrow(const float   *X,
								     const uint8_t *W,
								     const float   *bias,
								     float         *Y,
								     uint32_t       n_tokens,
								     uint32_t       K,
								     uint32_t       R,
								     uint32_t       row_bytes,
								     uint32_t       has_bias)
{
	(void)n_tokens;
	matmul_fp16_narrow_impl<true>(X, W, bias, Y, K, R, row_bytes, has_bias);
}

/* Fused dense gate + up + SwiGLU decode (Grid: (ceil(R / 4), n_tokens, 1), Block: (128, 1, 1)). */
template <uint32_t QTYPE>
__device__ __forceinline__ void matmul_gate_up_swiglu_impl(const float   *X,
							   const uint8_t *gate_w,
							   const uint8_t *up_w,
							   float         *Y,
							   uint32_t       n_tokens,
							   uint32_t       K,
							   uint32_t       R,
							   uint32_t       gate_row_bytes,
							   uint32_t       up_row_bytes)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t       = blockIdx.y;
	if (r >= R || t >= n_tokens)
		return;

	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const uint8_t *grow = gate_w + static_cast<uint64_t>(r) * static_cast<uint64_t>(gate_row_bytes);
	const uint8_t *urow = up_w   + static_cast<uint64_t>(r) * static_cast<uint64_t>(up_row_bytes);

	float g, u;
	if constexpr (QTYPE == GGML_BF16) {
		dot_fp16_pair_wave32<true>(xt, grow, urow, K, lane, g, u);
	} else if constexpr (QTYPE == GGML_F16) {
		dot_fp16_pair_wave32<false>(xt, grow, urow, K, lane, g, u);
	} else {
		g = dot_quant_row_wave32<QTYPE>(xt, grow, K, lane);
		u = dot_quant_row_wave32<QTYPE>(xt, urow, K, lane);
	}
	if (lane == 0u)
		Y[static_cast<uint64_t>(t) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = silu_f32(g) * u;
}

#define DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(NAME, QTYPE)                               \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,            \
						       const uint8_t *gate_w,       \
						       const uint8_t *up_w,         \
						       float         *Y,            \
						       uint32_t       n_tokens,     \
						       uint32_t       K,            \
						       uint32_t       R,            \
						       uint32_t       gate_row_bytes,\
						       uint32_t       up_row_bytes) \
{                                                                                   \
	matmul_gate_up_swiglu_impl<QTYPE>(X, gate_w, up_w, Y, n_tokens, K, R,       \
					  gate_row_bytes, up_row_bytes);            \
}

DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_f32,  GGML_F32)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_f16,  GGML_F16)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_bf16, GGML_BF16)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_q4_0, GGML_Q4_0)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_q8_0, GGML_Q8_0)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_q4_k, GGML_Q4_K)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_q6_k, GGML_Q6_K)

#undef DEFINE_MATMUL_GATE_UP_SWIGLU_HIP

extern "C" __global__ __launch_bounds__(128) void matmul_q4_0(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias,
				       const float   *gs_buf,
				       uint32_t       has_gs)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	const float gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q4_0>(xbase, wr, K, lane) * gs;
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float wlo0 = d * static_cast<float>(static_cast<int32_t>(q0 & 0x0Fu) - 8);
		const float wlo1 = d * static_cast<float>(static_cast<int32_t>(q1 & 0x0Fu) - 8);
		const float whi0 = d * static_cast<float>(static_cast<int32_t>(q0 >> 4) - 8);
		const float whi1 = d * static_cast<float>(static_cast<int32_t>(q1 >> 4) - 8);
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float w0 = d * static_cast<float>(static_cast<int32_t>(q & 0x0Fu) - 8);
			const float w1 = d * static_cast<float>(static_cast<int32_t>(q >> 4) - 8);
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]) * gs;
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_iq4_nl(const float   *X,
					 const uint8_t *W,
					 const float   *bias,
					 float         *Y,
					 uint32_t       n_tokens,
					 uint32_t       K,
					 uint32_t       R,
					 uint32_t       row_bytes,
					 uint32_t       has_bias,
					 const float   *gs_buf,
					 uint32_t       has_gs)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	const float gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_IQ4_NL>(xbase, wr, K, lane) * gs;
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float wlo0 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 & 0x0Fu]));
		const float wlo1 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 & 0x0Fu]));
		const float whi0 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 >> 4]));
		const float whi1 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 >> 4]));
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float w0 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q & 0x0Fu]));
			const float w1 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q >> 4]));
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]) * gs;
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

#endif /* CINDER_QUANT_GGML_GEMV_HIP */
