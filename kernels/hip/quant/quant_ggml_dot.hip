/*
 * Cinder: kernels/hip/quant/quant_ggml_dot.hip
 *
 * GGML Wave32 dot-product primitives (F32..Q6_K) for HIP/CUDA.
 */
#ifndef CINDER_QUANT_GGML_DOT_HIP
#define CINDER_QUANT_GGML_DOT_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* Vectorized wave32 dot-product primitives (32 lanes -> valid in lane 0)     */
/* Reused identically by single-token decode matmul AND MoE routed experts!   */
/* -------------------------------------------------------------------------- */

template <uint32_t QTYPE>
__device__ __forceinline__ float dot_quant_row_wave32(const float   *x,
						      const uint8_t *wr,
						      uint32_t       K,
						      uint32_t       lane);

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_F32>(const float   *x,
								const uint8_t *wr,
								uint32_t       K,
								uint32_t       lane)
{
	const float *wf = reinterpret_cast<const float *>(wr);
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
		const uint32_t K4 = K >> 2;
		const float4 *x4 = reinterpret_cast<const float4 *>(x);
		const float4 *w4 = reinterpret_cast<const float4 *>(wf);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K4; i += 32u) {
			const float4 xv = x4[i];
			const float4 wv = w4[i];
			s0 = fmaf(xv.x, wv.x, s0);
			s1 = fmaf(xv.y, wv.y, s1);
			s2 = fmaf(xv.z, wv.z, s2);
			s3 = fmaf(xv.w, wv.w, s3);
		}
		sum = (s0 + s1) + (s2 + s3);
	} else {
		for (uint32_t i = lane; i < K; i += 32u)
			sum = fmaf(x[i], wf[i], sum);
	}
	return wave32_sum(sum);
}

__device__ __forceinline__ void f16_u32_to_f32_pair(uint32_t w, float &f0, float &f1)
{
#ifdef __CUDACC__
	__half2 h2;
	gpu_memcpy(&h2, &w, sizeof(h2));
	const float2 p = __half22float2(h2);
	f0 = p.x;
	f1 = p.y;
#else
	f0 = f16_bits_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
	f1 = f16_bits_to_f32(static_cast<uint16_t>(w >> 16));
#endif
}

__device__ __forceinline__ void bf16_u32_to_f32_pair(uint32_t w, float &f0, float &f1)
{
	f0 = __uint_as_float(w << 16);
	f1 = __uint_as_float(w & 0xFFFF0000u);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_F16>(const float   *x,
								const uint8_t *wr,
								uint32_t       K,
								uint32_t       lane)
{
	const uint16_t *wh = reinterpret_cast<const uint16_t *>(wr);
	float sum = 0.0f;
	if ((K & 7u) == 0u && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wr)) & 15u) == 0u) {
		const uint32_t K8 = K >> 3;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const uint4   *w8 = reinterpret_cast<const uint4 *>(wr);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K8; i += 32u) {
			const uint4  wv = w8[i];
			const float4 x0 = x4[2u * i];
			const float4 x1 = x4[2u * i + 1u];
			float a0, a1, a2, a3, b0, b1, b2, b3;
			f16_u32_to_f32_pair(wv.x, a0, a1);
			f16_u32_to_f32_pair(wv.y, a2, a3);
			f16_u32_to_f32_pair(wv.z, b0, b1);
			f16_u32_to_f32_pair(wv.w, b2, b3);
			s0 = fmaf(x0.x, a0, fmaf(x1.x, b0, s0));
			s1 = fmaf(x0.y, a1, fmaf(x1.y, b1, s1));
			s2 = fmaf(x0.z, a2, fmaf(x1.z, b2, s2));
			s3 = fmaf(x0.w, a3, fmaf(x1.w, b3, s3));
		}
		sum = (s0 + s1) + (s2 + s3);
	} else if ((K & 3u) == 0u) {
		const uint32_t K4 = K >> 2;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const ushort4 *w4 = reinterpret_cast<const ushort4 *>(wh);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K4; i += 32u) {
			const float4  xv = x4[i];
			const ushort4 wv = w4[i];
			s0 = fmaf(xv.x, f16_bits_to_f32(wv.x), s0);
			s1 = fmaf(xv.y, f16_bits_to_f32(wv.y), s1);
			s2 = fmaf(xv.z, f16_bits_to_f32(wv.z), s2);
			s3 = fmaf(xv.w, f16_bits_to_f32(wv.w), s3);
		}
		sum = (s0 + s1) + (s2 + s3);
	} else {
		for (uint32_t i = lane; i < K; i += 32u)
			sum = fmaf(x[i], f16_bits_to_f32(wh[i]), sum);
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_BF16>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint16_t *wb = reinterpret_cast<const uint16_t *>(wr);
	float sum = 0.0f;
	if ((K & 7u) == 0u && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wr)) & 15u) == 0u) {
		const uint32_t K8 = K >> 3;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const uint4   *w8 = reinterpret_cast<const uint4 *>(wr);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K8; i += 32u) {
			const uint4  wv = w8[i];
			const float4 x0 = x4[2u * i];
			const float4 x1 = x4[2u * i + 1u];
			float a0, a1, a2, a3, b0, b1, b2, b3;
			bf16_u32_to_f32_pair(wv.x, a0, a1);
			bf16_u32_to_f32_pair(wv.y, a2, a3);
			bf16_u32_to_f32_pair(wv.z, b0, b1);
			bf16_u32_to_f32_pair(wv.w, b2, b3);
			s0 = fmaf(x0.x, a0, fmaf(x1.x, b0, s0));
			s1 = fmaf(x0.y, a1, fmaf(x1.y, b1, s1));
			s2 = fmaf(x0.z, a2, fmaf(x1.z, b2, s2));
			s3 = fmaf(x0.w, a3, fmaf(x1.w, b3, s3));
		}
		sum = (s0 + s1) + (s2 + s3);
	} else if ((K & 3u) == 0u) {
		const uint32_t K4 = K >> 2;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const ushort4 *w4 = reinterpret_cast<const ushort4 *>(wb);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K4; i += 32u) {
			const float4  xv = x4[i];
			const ushort4 wv = w4[i];
			s0 = fmaf(xv.x, bf16_bits_to_f32(wv.x), s0);
			s1 = fmaf(xv.y, bf16_bits_to_f32(wv.y), s1);
			s2 = fmaf(xv.z, bf16_bits_to_f32(wv.z), s2);
			s3 = fmaf(xv.w, bf16_bits_to_f32(wv.w), s3);
		}
		sum = (s0 + s1) + (s2 + s3);
	} else {
		for (uint32_t i = lane; i < K; i += 32u)
			sum = fmaf(x[i], bf16_bits_to_f32(wb[i]), sum);
	}
	return wave32_sum(sum);
}

template <bool IS_BF16>
__device__ __forceinline__ void dot_fp16_pair_wave32(const float   *x,
						     const uint8_t *gr,
						     const uint8_t *ur,
						     uint32_t       K,
						     uint32_t       lane,
						     float         &g_out,
						     float         &u_out)
{
	if ((K & 7u) == 0u &&
	    ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(gr) | reinterpret_cast<uintptr_t>(ur)) & 15u) == 0u) {
		const uint32_t K8 = K >> 3;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const uint4   *gw = reinterpret_cast<const uint4 *>(gr);
		const uint4   *uw = reinterpret_cast<const uint4 *>(ur);
		float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
		float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
		for (uint32_t i = lane; i < K8; i += 32u) {
			const float4 x0  = x4[2u * i];
			const float4 x1  = x4[2u * i + 1u];
			const uint4  gv  = gw[i];
			const uint4  uv  = uw[i];
			float ga0, ga1, ga2, ga3, gb0, gb1, gb2, gb3;
			float ua0, ua1, ua2, ua3, ub0, ub1, ub2, ub3;
			if constexpr (IS_BF16) {
				bf16_u32_to_f32_pair(gv.x, ga0, ga1);
				bf16_u32_to_f32_pair(gv.y, ga2, ga3);
				bf16_u32_to_f32_pair(gv.z, gb0, gb1);
				bf16_u32_to_f32_pair(gv.w, gb2, gb3);
				bf16_u32_to_f32_pair(uv.x, ua0, ua1);
				bf16_u32_to_f32_pair(uv.y, ua2, ua3);
				bf16_u32_to_f32_pair(uv.z, ub0, ub1);
				bf16_u32_to_f32_pair(uv.w, ub2, ub3);
			} else {
				f16_u32_to_f32_pair(gv.x, ga0, ga1);
				f16_u32_to_f32_pair(gv.y, ga2, ga3);
				f16_u32_to_f32_pair(gv.z, gb0, gb1);
				f16_u32_to_f32_pair(gv.w, gb2, gb3);
				f16_u32_to_f32_pair(uv.x, ua0, ua1);
				f16_u32_to_f32_pair(uv.y, ua2, ua3);
				f16_u32_to_f32_pair(uv.z, ub0, ub1);
				f16_u32_to_f32_pair(uv.w, ub2, ub3);
			}
			g0 = fmaf(x0.x, ga0, fmaf(x1.x, gb0, g0));
			g1 = fmaf(x0.y, ga1, fmaf(x1.y, gb1, g1));
			g2 = fmaf(x0.z, ga2, fmaf(x1.z, gb2, g2));
			g3 = fmaf(x0.w, ga3, fmaf(x1.w, gb3, g3));
			u0 = fmaf(x0.x, ua0, fmaf(x1.x, ub0, u0));
			u1 = fmaf(x0.y, ua1, fmaf(x1.y, ub1, u1));
			u2 = fmaf(x0.z, ua2, fmaf(x1.z, ub2, u2));
			u3 = fmaf(x0.w, ua3, fmaf(x1.w, ub3, u3));
		}
		g_out = wave32_sum((g0 + g1) + (g2 + g3));
		u_out = wave32_sum((u0 + u1) + (u2 + u3));
		return;
	}
	if constexpr (IS_BF16) {
		g_out = dot_quant_row_wave32<GGML_BF16>(x, gr, K, lane);
		u_out = dot_quant_row_wave32<GGML_BF16>(x, ur, K, lane);
	} else {
		g_out = dot_quant_row_wave32<GGML_F16>(x, gr, K, lane);
		u_out = dot_quant_row_wave32<GGML_F16>(x, ur, K, lane);
	}
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q4_0>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bsum = xlo.x * static_cast<float>(static_cast<int32_t>(q0 & 0x0Fu) - 8) +
				   xlo.y * static_cast<float>(static_cast<int32_t>(q1 & 0x0Fu) - 8) +
				   xhi.x * static_cast<float>(static_cast<int32_t>(q0 >> 4) - 8) +
				   xhi.y * static_cast<float>(static_cast<int32_t>(q1 >> 4) - 8);
		sum = fmaf(d, bsum, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float bsum = xb[lane] * static_cast<float>(static_cast<int32_t>(q & 0x0Fu) - 8) +
					   xb[16u + lane] * static_cast<float>(static_cast<int32_t>(q >> 4) - 8);
			sum = fmaf(d, bsum, sum);
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_IQ4_NL>(const float   *x,
								   const uint8_t *wr,
								   uint32_t       K,
								   uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bsum = xlo.x * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 & 0x0Fu])) +
				   xlo.y * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 & 0x0Fu])) +
				   xhi.x * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 >> 4])) +
				   xhi.y * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 >> 4]));
		sum = fmaf(d, bsum, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float bsum = xb[lane] * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q & 0x0Fu])) +
					   xb[16u + lane] * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q >> 4]));
			sum = fmaf(d, bsum, sum);
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q5_0>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
		const float d = read_f16_le(blk);
		const uint32_t qh = read_u32_le(blk + 2u);
		const uint16_t q16 = read_u16_le(blk + 6u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bsum = xlo.x * (static_cast<float>((q0 & 0x0Fu) | xh0_0) - 16.0f) +
				   xlo.y * (static_cast<float>((q1 & 0x0Fu) | xh0_1) - 16.0f) +
				   xhi.x * (static_cast<float>((q0 >> 4) | xh1_0) - 16.0f) +
				   xhi.y * (static_cast<float>((q1 >> 4) | xh1_1) - 16.0f);
		sum = fmaf(d, bsum, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
			const float d = read_f16_le(blk);
			const uint32_t qh = read_u32_le(blk + 2u);
			const uint8_t q = blk[6u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float bsum = xb[lane] * (static_cast<float>((q & 0x0Fu) | xh0) - 16.0f) +
					   xb[16u + lane] * (static_cast<float>((q >> 4) | xh1) - 16.0f);
			sum = fmaf(d, bsum, sum);
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q5_1>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
		const float d = read_f16_le(blk);
		const float m = read_f16_le(blk + 2u);
		const uint32_t qh = read_u32_le(blk + 4u);
		const uint16_t q16 = read_u16_le(blk + 8u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bq = xlo.x * static_cast<float>((q0 & 0x0Fu) | xh0_0) +
				 xlo.y * static_cast<float>((q1 & 0x0Fu) | xh0_1) +
				 xhi.x * static_cast<float>((q0 >> 4) | xh1_0) +
				 xhi.y * static_cast<float>((q1 >> 4) | xh1_1);
		const float bx = (xlo.x + xlo.y) + (xhi.x + xhi.y);
		sum = fmaf(d, bq, fmaf(m, bx, sum));
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
			const float d = read_f16_le(blk);
			const float m = read_f16_le(blk + 2u);
			const uint32_t qh = read_u32_le(blk + 4u);
			const uint8_t q = blk[8u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float x0 = xb[lane];
			const float x1 = xb[16u + lane];
			const float bq = x0 * static_cast<float>((q & 0x0Fu) | xh0) +
					 x1 * static_cast<float>((q >> 4) | xh1);
			sum = fmaf(d, bq, fmaf(m, x0 + x1, sum));
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q8_0>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t off    = (lane & 7u) * 4u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
		const float d = read_f16_le(blk);
		const int8_t *qp = reinterpret_cast<const int8_t *>(blk + 2u + off);
		const float4 xv = *reinterpret_cast<const float4 *>(x + static_cast<uint64_t>(b) * 32ull + off);
		const float bdot = xv.x * static_cast<float>(qp[0]) +
				   xv.y * static_cast<float>(qp[1]) +
				   xv.z * static_cast<float>(qp[2]) +
				   xv.w * static_cast<float>(qp[3]);
		sum = fmaf(d, bdot, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
		const float d = read_f16_le(blk);
		const int32_t q = static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane]));
		sum = fmaf(d, x[b * 32u + lane] * static_cast<float>(q), sum);
	}
	return wave32_sum(sum);
}

/*
 * NVFP4: 64-element block = 4 UE4M3 sub-block scales (one per 16 elements) + 32 E2M1 nibble bytes.
 * Sub-block s owns bytes qs[8 s .. 8 s + 8): byte j holds element 16 s + j (low nibble) and
 * element 16 s + j + 8 (high nibble). One lane = one nibble byte, so a wave covers one block.
 */
template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_NVFP4>(const float   *x,
								  const uint8_t *wr,
								  uint32_t       K,
								  uint32_t       lane)
{
	const uint32_t nb = K >> 6;
	const uint32_t s  = lane >> 3;
	const uint32_t xo = s * 16u + (lane & 7u);
	float sum = 0.0f;
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 36ull;
		const float d = ue4m3_to_f32(blk[s]);
		const uint32_t q = blk[4u + lane];
		const float *xb = x + static_cast<uint64_t>(b) * 64ull + xo;
		const float bdot = xb[0] * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]) +
				   xb[8] * static_cast<float>(kvalues_nvfp4[q >> 4]);
		sum = fmaf(d, bdot, sum);
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q4_K>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb  = K >> 8;
	const uint32_t j   = lane >> 3;
	const uint32_t off = (lane & 7u) * 4u;
	float sum = 0.0f;

	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 144ull;
		const float d    = read_f16_le(blk);
		const float dmin = read_f16_le(blk + 2u);
		uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * static_cast<float>(sc0);
		const float min1 = dmin * static_cast<float>(m0);
		const float d2   = d * static_cast<float>(sc1);
		const float min2 = dmin * static_cast<float>(m1);

		const uint32_t q4 = read_u32_le(blk + 16u + j * 32u + off);
		const float *xb = x + static_cast<uint64_t>(b) * 256ull + j * 64u + off;
		const float4 xv0 = *reinterpret_cast<const float4 *>(xb);
		const float4 xv1 = *reinterpret_cast<const float4 *>(xb + 32u);

		const float dot0 = xv0.x * static_cast<float>(q4 & 0x0Fu) +
				   xv0.y * static_cast<float>((q4 >> 8) & 0x0Fu) +
				   xv0.z * static_cast<float>((q4 >> 16) & 0x0Fu) +
				   xv0.w * static_cast<float>((q4 >> 24) & 0x0Fu);
		const float dot1 = xv1.x * static_cast<float>((q4 >> 4) & 0x0Fu) +
				   xv1.y * static_cast<float>((q4 >> 12) & 0x0Fu) +
				   xv1.z * static_cast<float>((q4 >> 20) & 0x0Fu) +
				   xv1.w * static_cast<float>((q4 >> 28) & 0x0Fu);
		sum = fmaf(d1, dot0, fmaf(-min1, (xv0.x + xv0.y) + (xv0.z + xv0.w), sum));
		sum = fmaf(d2, dot1, fmaf(-min2, (xv1.x + xv1.y) + (xv1.z + xv1.w), sum));
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q5_K>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb  = K >> 8;
	const uint32_t j   = lane >> 3;
	const uint32_t off = (lane & 7u) * 4u;
	const uint32_t u1  = 1u << (2u * j);
	const uint32_t u2  = 2u << (2u * j);
	float sum = 0.0f;

	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 176ull;
		const float d    = read_f16_le(blk);
		const float dmin = read_f16_le(blk + 2u);
		uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * static_cast<float>(sc0);
		const float min1 = dmin * static_cast<float>(m0);
		const float d2   = d * static_cast<float>(sc1);
		const float min2 = dmin * static_cast<float>(m1);

		const uint32_t qh4 = read_u32_le(blk + 16u + off);
		const uint32_t q4  = read_u32_le(blk + 48u + j * 32u + off);

		const float *xb = x + static_cast<uint64_t>(b) * 256ull + j * 64u + off;
		const float4 xv0 = *reinterpret_cast<const float4 *>(xb);
		const float4 xv1 = *reinterpret_cast<const float4 *>(xb + 32u);

		const float dot0 =
			xv0.x * static_cast<float>((q4 & 0x0Fu)         + ((qh4 & u1)         ? 16u : 0u)) +
			xv0.y * static_cast<float>(((q4 >> 8) & 0x0Fu)  + (((qh4 >> 8) & u1)  ? 16u : 0u)) +
			xv0.z * static_cast<float>(((q4 >> 16) & 0x0Fu) + (((qh4 >> 16) & u1) ? 16u : 0u)) +
			xv0.w * static_cast<float>(((q4 >> 24) & 0x0Fu) + (((qh4 >> 24) & u1) ? 16u : 0u));
		const float dot1 =
			xv1.x * static_cast<float>(((q4 >> 4) & 0x0Fu)  + ((qh4 & u2)         ? 16u : 0u)) +
			xv1.y * static_cast<float>(((q4 >> 12) & 0x0Fu) + (((qh4 >> 8) & u2)  ? 16u : 0u)) +
			xv1.z * static_cast<float>(((q4 >> 20) & 0x0Fu) + (((qh4 >> 16) & u2) ? 16u : 0u)) +
			xv1.w * static_cast<float>(((q4 >> 28) & 0x0Fu) + (((qh4 >> 24) & u2) ? 16u : 0u));

		sum = fmaf(d1, dot0, fmaf(-min1, (xv0.x + xv0.y) + (xv0.z + xv0.w), sum));
		sum = fmaf(d2, dot1, fmaf(-min2, (xv1.x + xv1.y) + (xv1.z + xv1.w), sum));
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q6_K>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb  = K >> 8;
	const uint32_t n   = lane >> 4;
	const uint32_t off = (lane & 15u) * 2u;
	const uint32_t is  = (lane & 15u) >> 3;
	float sum = 0.0f;

	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 210ull;
		const uint8_t *qlp = blk + n * 64u;
		const uint8_t *qhp = blk + 128u + n * 32u;
		const int8_t  *scp = reinterpret_cast<const int8_t *>(blk + 192u + n * 8u);
		const float    d   = read_f16_le(blk + 208u);

		const uint16_t ql0_2 = read_u16_le(qlp + off);
		const uint16_t ql1_2 = read_u16_le(qlp + 32u + off);
		const uint16_t qh_2  = read_u16_le(qhp + off);

		const uint8_t ql0a = static_cast<uint8_t>(ql0_2 & 0xFFu), ql0b = static_cast<uint8_t>(ql0_2 >> 8);
		const uint8_t ql1a = static_cast<uint8_t>(ql1_2 & 0xFFu), ql1b = static_cast<uint8_t>(ql1_2 >> 8);
		const uint8_t qha  = static_cast<uint8_t>(qh_2  & 0xFFu), qhb  = static_cast<uint8_t>(qh_2  >> 8);

		const float q1a = static_cast<float>(static_cast<int32_t>((ql0a & 0x0Fu) | (((qha >> 0) & 3u) << 4)) - 32);
		const float q1b = static_cast<float>(static_cast<int32_t>((ql0b & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32);
		const float q2a = static_cast<float>(static_cast<int32_t>((ql1a & 0x0Fu) | (((qha >> 2) & 3u) << 4)) - 32);
		const float q2b = static_cast<float>(static_cast<int32_t>((ql1b & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32);
		const float q3a = static_cast<float>(static_cast<int32_t>((ql0a >> 4)    | (((qha >> 4) & 3u) << 4)) - 32);
		const float q3b = static_cast<float>(static_cast<int32_t>((ql0b >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32);
		const float q4a = static_cast<float>(static_cast<int32_t>((ql1a >> 4)    | (((qha >> 6) & 3u) << 4)) - 32);
		const float q4b = static_cast<float>(static_cast<int32_t>((ql1b >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32);

		const float *xn = x + static_cast<uint64_t>(b) * 256ull + n * 128u + off;
		const float2 x0 = *reinterpret_cast<const float2 *>(xn +  0u);
		const float2 x1 = *reinterpret_cast<const float2 *>(xn + 32u);
		const float2 x2 = *reinterpret_cast<const float2 *>(xn + 64u);
		const float2 x3 = *reinterpret_cast<const float2 *>(xn + 96u);

		const float bsum = static_cast<float>(scp[is + 0u]) * (x0.x * q1a + x0.y * q1b) +
				   static_cast<float>(scp[is + 2u]) * (x1.x * q2a + x1.y * q2b) +
				   static_cast<float>(scp[is + 4u]) * (x2.x * q3a + x2.y * q3b) +
				   static_cast<float>(scp[is + 6u]) * (x3.x * q4a + x3.y * q4b);
		sum = fmaf(d, bsum, sum);
	}
	return wave32_sum(sum);
}

#endif /* CINDER_QUANT_GGML_DOT_HIP */
