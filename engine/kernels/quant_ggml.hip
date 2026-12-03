/*
 * Cinder: engine/kernels/quant_ggml.hip
 *
 * Pure 1-plane GGML block quantization HIP 7 kernels for AMD R9700 (gfx1201, Wave32):
 *   12 GGML types: F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, NVFP4
 *   - embed_lookup
 *   - matmul_<ggml>
 *   - moe_gate_up_swiglu_<ggml> + moe_gate_up_swiglu_generic
 *   - moe_down_weighted_reduce_<ggml>
 *   - moe_gate_up_situ_<ggml> (Inkling 2: per-expert output scale + softcapped SiTU activation)
 *   - matmul_<ggml>_wmma + moe_grouped_gate_up_swiglu_<ggml>_wmma +
 *     moe_grouped_gate_up_situ_<ggml>_wmma + moe_grouped_down_<ggml>_wmma
 *     (RDNA 4 matrix-core prefill and token-grouped MoE)
 */
#ifndef CINDER_QUANT_GGML_HIP
#define CINDER_QUANT_GGML_HIP

#include "hip_common.hip"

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

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_F16>(const float   *x,
								const uint8_t *wr,
								uint32_t       K,
								uint32_t       lane)
{
	const uint16_t *wh = reinterpret_cast<const uint16_t *>(wr);
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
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
	if ((K & 3u) == 0u) {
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

__device__ __forceinline__ float dot_quant_row_any(uint32_t       qtype,
						   const float   *x,
						   const uint8_t *wr,
						   uint32_t       K,
						   uint32_t       lane)
{
	switch (qtype) {
	case GGML_F32:    return dot_quant_row_wave32<GGML_F32>(x, wr, K, lane);
	case GGML_F16:    return dot_quant_row_wave32<GGML_F16>(x, wr, K, lane);
	case GGML_BF16:   return dot_quant_row_wave32<GGML_BF16>(x, wr, K, lane);
	case GGML_Q4_0:   return dot_quant_row_wave32<GGML_Q4_0>(x, wr, K, lane);
	case GGML_Q5_0:   return dot_quant_row_wave32<GGML_Q5_0>(x, wr, K, lane);
	case GGML_Q5_1:   return dot_quant_row_wave32<GGML_Q5_1>(x, wr, K, lane);
	case GGML_Q8_0:   return dot_quant_row_wave32<GGML_Q8_0>(x, wr, K, lane);
	case GGML_Q4_K:   return dot_quant_row_wave32<GGML_Q4_K>(x, wr, K, lane);
	case GGML_Q5_K:   return dot_quant_row_wave32<GGML_Q5_K>(x, wr, K, lane);
	case GGML_Q6_K:   return dot_quant_row_wave32<GGML_Q6_K>(x, wr, K, lane);
	case GGML_IQ4_NL: return dot_quant_row_wave32<GGML_IQ4_NL>(x, wr, K, lane);
	case GGML_NVFP4:  return dot_quant_row_wave32<GGML_NVFP4>(x, wr, K, lane);
	default:          return 0.0f;
	}
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup: dequantize pure GGML token_embd rows -> FP32 [T, d_model] */
/*    Grid: (n_tokens, 1, 1), Block: (256, 1, 1) (8 wave32 warps)             */
/*    If single_tok_id >= 0 (decode fast path), avoids host->device id copy.  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void embed_lookup(const uint8_t *emb_w,
					const int32_t *token_ids,
					float         *out,
					uint32_t       n_tokens,
					uint32_t       d_model,
					uint32_t       row_bytes,
					uint32_t       ggml_type,
					int32_t        single_tok_id)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (tgid >= n_tokens)
		return;

	const uint32_t tok = (single_tok_id >= 0)
			     ? static_cast<uint32_t>(single_tok_id)
			     : static_cast<uint32_t>(token_ids[tgid]);
	const uint8_t *row = emb_w + static_cast<uint64_t>(tok) * static_cast<uint64_t>(row_bytes);
	float *dst = out + static_cast<uint64_t>(tgid) * static_cast<uint64_t>(d_model);

	switch (ggml_type) {
	case GGML_F32: {
		const float *src = reinterpret_cast<const float *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = src[i];
		return;
	}
	case GGML_F16: {
		const uint16_t *src = reinterpret_cast<const uint16_t *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = f16_bits_to_f32(src[i]);
		return;
	}
	case GGML_BF16: {
		const uint16_t *src = reinterpret_cast<const uint16_t *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = bf16_bits_to_f32(src[i]);
		return;
	}
	case GGML_Q4_0: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 18ull;
				const float sc = read_f16_le(blk);
				const uint8_t q = blk[2u + lane];
				dst[b * 32u + lane]       = sc * static_cast<float>(static_cast<int32_t>(q & 0x0Fu) - 8);
				dst[b * 32u + 16u + lane] = sc * static_cast<float>(static_cast<int32_t>(q >> 4) - 8);
			}
		}
		return;
	}
	case GGML_IQ4_NL: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 18ull;
				const float sc = read_f16_le(blk);
				const uint8_t q = blk[2u + lane];
				dst[b * 32u + lane]       = sc * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q & 0x0Fu]));
				dst[b * 32u + 16u + lane] = sc * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q >> 4]));
			}
		}
		return;
	}
	case GGML_Q5_0: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 22ull;
				const float sc = read_f16_le(blk);
				const uint32_t qh = read_u32_le(blk + 2u);
				const uint8_t q = blk[6u + lane];
				const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
				dst[b * 32u + lane]       = sc * (static_cast<float>((q & 0x0Fu) | xh0) - 16.0f);
				dst[b * 32u + 16u + lane] = sc * (static_cast<float>((q >> 4) | xh1) - 16.0f);
			}
		}
		return;
	}
	case GGML_Q5_1: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 24ull;
				const float sc = read_f16_le(blk);
				const float mv = read_f16_le(blk + 2u);
				const uint32_t qh = read_u32_le(blk + 4u);
				const uint8_t q = blk[8u + lane];
				const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
				dst[b * 32u + lane]       = sc * static_cast<float>((q & 0x0Fu) | xh0) + mv;
				dst[b * 32u + 16u + lane] = sc * static_cast<float>((q >> 4) | xh1) + mv;
			}
		}
		return;
	}
	case GGML_Q8_0: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 34ull;
			const float sc = read_f16_le(blk);
			const int32_t q = static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane]));
			dst[b * 32u + lane] = sc * static_cast<float>(q);
		}
		return;
	}
	case GGML_Q4_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_groups = nb * 4u;
		for (uint32_t gj = warp; gj < total_groups; gj += n_warps) {
			const uint32_t b = gj >> 2;
			const uint32_t j = gj & 3u;
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 144ull;
			const float sc = read_f16_le(blk);
			const float dm = read_f16_le(blk + 2u);
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs     = blk + 16u;

			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * static_cast<float>(sc0);
			const float min1 = dm * static_cast<float>(m0);
			const float d2   = sc * static_cast<float>(sc1);
			const float min2 = dm * static_cast<float>(m1);

			const uint8_t q = qs[j * 32u + lane];
			const uint32_t base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * static_cast<float>(q & 0x0Fu) - min1;
			dst[base + 32u + lane] = d2 * static_cast<float>(q >> 4)    - min2;
		}
		return;
	}
	case GGML_Q5_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_groups = nb * 4u;
		for (uint32_t gj = warp; gj < total_groups; gj += n_warps) {
			const uint32_t b = gj >> 2;
			const uint32_t j = gj & 3u;
			const uint8_t *blk    = row + static_cast<uint64_t>(b) * 176ull;
			const float sc        = read_f16_le(blk);
			const float dm        = read_f16_le(blk + 2u);
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh     = blk + 16u;
			const uint8_t *qs     = blk + 48u;

			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * static_cast<float>(sc0);
			const float min1 = dm * static_cast<float>(m0);
			const float d2   = sc * static_cast<float>(sc1);
			const float min2 = dm * static_cast<float>(m1);

			const uint8_t q   = qs[j * 32u + lane];
			const uint8_t qhb = qh[lane];
			const uint8_t u1  = static_cast<uint8_t>(1u << (2u * j));
			const uint8_t u2  = static_cast<uint8_t>(2u << (2u * j));
			const uint32_t q1 = static_cast<uint32_t>(q & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint32_t q2 = static_cast<uint32_t>(q >> 4)    + ((qhb & u2) ? 16u : 0u);
			const uint32_t base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * static_cast<float>(q1) - min1;
			dst[base + 32u + lane] = d2 * static_cast<float>(q2) - min2;
		}
		return;
	}
	case GGML_Q6_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_halves = nb * 2u;
		const uint32_t is = lane >> 4;
		for (uint32_t hn = warp; hn < total_halves; hn += n_warps) {
			const uint32_t b = hn >> 1;
			const uint32_t n = hn & 1u;
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 210ull;
			const uint8_t *qlp = blk + n * 64u;
			const uint8_t *qhp = blk + 128u + n * 32u;
			const int8_t  *scp = reinterpret_cast<const int8_t *>(blk + 192u + n * 8u);
			const float sc = read_f16_le(blk + 208u);

			const uint8_t ql0 = qlp[lane];
			const uint8_t ql1 = qlp[lane + 32u];
			const uint8_t qhv = qhp[lane];

			const int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const uint32_t base = b * 256u + n * 128u;
			dst[base + lane +  0u] = sc * static_cast<float>(scp[is + 0u]) * static_cast<float>(q1);
			dst[base + lane + 32u] = sc * static_cast<float>(scp[is + 2u]) * static_cast<float>(q2);
			dst[base + lane + 64u] = sc * static_cast<float>(scp[is + 4u]) * static_cast<float>(q3);
			dst[base + lane + 96u] = sc * static_cast<float>(scp[is + 6u]) * static_cast<float>(q4);
		}
		return;
	}
	case GGML_NVFP4: {
		const uint32_t nb = d_model >> 6;
		const uint32_t s  = lane >> 3;
		const uint32_t j  = lane & 7u;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 36ull;
			const float d = ue4m3_to_f32(blk[s]);
			const uint32_t q = blk[4u + lane];
			dst[b * 64u + s * 16u + j]      = d * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]);
			dst[b * 64u + s * 16u + j + 8u] = d * static_cast<float>(kvalues_nvfp4[q >> 4]);
		}
		return;
	}
	default:
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = 0.0f;
		return;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. Specialized quantized matrix multiplication kernels (all 12 GGML types) */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 8), 1), Block: (128, 1, 1)          */
/*    Decode (nt == 1) uses vectorized dot_quant_row_wave32<QTYPE>;           */
/*    Prefill (nt > 1) tiles up to 8 tokens per weight load.                  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_f32(const float   *X,
				      const uint8_t *W,
				      const float   *bias,
				      float         *Y,
				      uint32_t       n_tokens,
				      uint32_t       K,
				      uint32_t       R,
				      uint32_t       row_bytes,
				      uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_F32>(xbase, wraw, K, lane);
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
			float total = wave32_sum(sum[ti]);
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
				      uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_F16>(xbase, wraw, K, lane);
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
			float total = wave32_sum(sum[ti]);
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
				       uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_BF16>(xbase, wraw, K, lane);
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
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q4_0(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q4_0>(xbase, wr, K, lane);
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
			float total = wave32_sum(sum[ti]);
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
					 uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_IQ4_NL>(xbase, wr, K, lane);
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
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q5_0(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_0>(xbase, wr, K, lane);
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
		const float wlo0 = d * (static_cast<float>((q0 & 0x0Fu) | xh0_0) - 16.0f);
		const float wlo1 = d * (static_cast<float>((q1 & 0x0Fu) | xh0_1) - 16.0f);
		const float whi0 = d * (static_cast<float>((q0 >> 4) | xh1_0) - 16.0f);
		const float whi1 = d * (static_cast<float>((q1 >> 4) | xh1_1) - 16.0f);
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
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
			const float d = read_f16_le(blk);
			const uint32_t qh = read_u32_le(blk + 2u);
			const uint8_t q = blk[6u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * (static_cast<float>((q & 0x0Fu) | xh0) - 16.0f);
			const float w1 = d * (static_cast<float>((q >> 4) | xh1) - 16.0f);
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
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q5_1(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_1>(xbase, wr, K, lane);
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
		const float wlo0 = d * static_cast<float>((q0 & 0x0Fu) | xh0_0) + m;
		const float wlo1 = d * static_cast<float>((q1 & 0x0Fu) | xh0_1) + m;
		const float whi0 = d * static_cast<float>((q0 >> 4) | xh1_0) + m;
		const float whi1 = d * static_cast<float>((q1 >> 4) | xh1_1) + m;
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
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
			const float d = read_f16_le(blk);
			const float m = read_f16_le(blk + 2u);
			const uint32_t qh = read_u32_le(blk + 4u);
			const uint8_t q = blk[8u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * static_cast<float>((q & 0x0Fu) | xh0) + m;
			const float w1 = d * static_cast<float>((q >> 4) | xh1) + m;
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
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q8_0(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q8_0>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
		const float wv = read_f16_le(blk) * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane])));
		const uint32_t idx = b * 32u + lane;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + idx], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q4_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q4_K>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 144ull;
		const float    d      = read_f16_le(blk);
		const float    dmin   = read_f16_le(blk + 2u);
		const uint8_t *scales = blk + 4u;
		const uint8_t *qs     = blk + 16u;
		const uint64_t b_off  = static_cast<uint64_t>(b) * 256ull;

		for (uint32_t j = 0u; j < 4u; j++) {
			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uint8_t qbyte = qs[j * 32u + lane];
			const float w0 = (d * static_cast<float>(sc0)) * static_cast<float>(qbyte & 0x0Fu) -
					 (dmin * static_cast<float>(m0));
			const float w1 = (d * static_cast<float>(sc1)) * static_cast<float>(qbyte >> 4) -
					 (dmin * static_cast<float>(m1));
			const uint64_t idx0 = b_off + j * 64u + lane;
			const uint64_t idx1 = idx0 + 32ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] = fmaf(xt[idx0], w0, fmaf(xt[idx1], w1, sum[ti]));
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q5_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_K>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 176ull;
		const float    d      = read_f16_le(blk);
		const float    dmin   = read_f16_le(blk + 2u);
		const uint8_t *scales = blk + 4u;
		const uint8_t *qh     = blk + 16u;
		const uint8_t *qs     = blk + 48u;
		const uint64_t b_off  = static_cast<uint64_t>(b) * 256ull;
		const uint8_t  qhb    = qh[lane];

		uint8_t u1 = 1u;
		uint8_t u2 = 2u;
		for (uint32_t j = 0u; j < 4u; j++) {
			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uint8_t  qbyte = qs[j * 32u + lane];
			const uint32_t q1 = static_cast<uint32_t>(qbyte & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint32_t q2 = static_cast<uint32_t>(qbyte >> 4)    + ((qhb & u2) ? 16u : 0u);
			const float w0 = (d * static_cast<float>(sc0)) * static_cast<float>(q1) -
					 (dmin * static_cast<float>(m0));
			const float w1 = (d * static_cast<float>(sc1)) * static_cast<float>(q2) -
					 (dmin * static_cast<float>(m1));
			const uint64_t idx0 = b_off + j * 64u + lane;
			const uint64_t idx1 = idx0 + 32ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] = fmaf(xt[idx0], w0, fmaf(xt[idx1], w1, sum[ti]));
				}
			}
			u1 <<= 2;
			u2 <<= 2;
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q6_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q6_K>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	const uint32_t is = lane >> 4;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 210ull;
		const uint8_t *ql  = blk;
		const uint8_t *qh  = blk + 128u;
		const int8_t  *sc  = reinterpret_cast<const int8_t *>(blk + 192u);
		const float    d   = read_f16_le(blk + 208u);
		const uint64_t b_off = static_cast<uint64_t>(b) * 256ull;

		for (uint32_t n = 0u; n < 2u; n++) {
			const uint8_t *qlp = ql + n * 64u;
			const uint8_t *qhp = qh + n * 32u;
			const int8_t  *scp = sc + n * 8u;

			const uint8_t ql0 = qlp[lane];
			const uint8_t ql1 = qlp[lane + 32u];
			const uint8_t qhv = qhp[lane];

			const int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const float w0 = d * static_cast<float>(scp[is + 0u]) * static_cast<float>(q1);
			const float w1 = d * static_cast<float>(scp[is + 2u]) * static_cast<float>(q2);
			const float w2 = d * static_cast<float>(scp[is + 4u]) * static_cast<float>(q3);
			const float w3 = d * static_cast<float>(scp[is + 6u]) * static_cast<float>(q4);
			const uint64_t base = b_off + n * 128ull + lane;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[base +  0ull] * w0 +
						   xt[base + 32ull] * w1 +
						   xt[base + 64ull] * w2 +
						   xt[base + 96ull] * w3;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_nvfp4(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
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

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_NVFP4>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 6;
	const uint32_t s  = lane >> 3;
	const uint32_t xo = s * 16u + (lane & 7u);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 36ull;
		const float d = ue4m3_to_f32(blk[s]);
		const uint32_t q = blk[4u + lane];
		const float w0 = d * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]);
		const float w1 = d * static_cast<float>(kvalues_nvfp4[q >> 4]);
		const uint64_t idx = static_cast<uint64_t>(b) * 64ull + xo;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				sum[ti] += xt[idx] * w0 + xt[idx + 8ull] * w1;
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 3. MoE Expert Gate+Up SwiGLU & Down Weighted Reduce (all 12 GGML types)    */
/* -------------------------------------------------------------------------- */

/*
 * moe_gate_up_swiglu_<quant>:
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void moe_gate_up_swiglu_impl(const float   *X,
							const uint8_t *gate_w,
							const uint8_t *up_w,
							const int32_t *expert_ids,
							float         *moe_act,
							uint32_t       n_tokens,
							uint32_t       d_model,
							uint32_t       d_ff_exp,
							uint32_t       top_k,
							uint32_t       exp_start,
							uint32_t       exp_end,
							uint32_t       gate_row_bytes,
							uint32_t       up_row_bytes,
							uint64_t       gate_exp_stride,
							uint64_t       up_exp_stride,
							uint64_t       up_base_offset)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
	const uint32_t t  = tk / top_k;
	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const uint8_t *grow = gate_w + static_cast<uint64_t>(le) * gate_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(gate_row_bytes);
	const uint8_t *urow = up_w + up_base_offset + static_cast<uint64_t>(le) * up_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(up_row_bytes);

	const float g = dot_quant_row_wave32<QTYPE>(xt, grow, d_model, lane);
	const float u = dot_quant_row_wave32<QTYPE>(xt, urow, d_model, lane);
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + static_cast<uint64_t>(r)] =
			silu_f32(g) * u;
}

#define DEFINE_MOE_GATE_UP_HIP(NAME, QTYPE)                                         \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,            \
				const uint8_t *gate_w,                              \
				const uint8_t *up_w,                                \
				const int32_t *expert_ids,                          \
				float         *moe_act,                             \
				uint32_t       n_tokens,                            \
				uint32_t       d_model,                             \
				uint32_t       d_ff_exp,                            \
				uint32_t       top_k,                               \
				uint32_t       exp_start,                           \
				uint32_t       exp_end,                             \
				uint32_t       gate_row_bytes,                      \
				uint32_t       up_row_bytes,                        \
				uint64_t       gate_exp_stride,                     \
				uint64_t       up_exp_stride,                       \
				uint64_t       up_base_offset)                      \
{                                                                                   \
	moe_gate_up_swiglu_impl<QTYPE>(X, gate_w, up_w, expert_ids, moe_act,        \
				       n_tokens, d_model, d_ff_exp, top_k,          \
				       exp_start, exp_end, gate_row_bytes,          \
				       up_row_bytes, gate_exp_stride,               \
				       up_exp_stride, up_base_offset);              \
}

DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_f32,    GGML_F32)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_f16,    GGML_F16)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_bf16,   GGML_BF16)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q4_0,   GGML_Q4_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_0,   GGML_Q5_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_1,   GGML_Q5_1)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q8_0,   GGML_Q8_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q4_k,   GGML_Q4_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_k,   GGML_Q5_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q6_k,   GGML_Q6_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq4_nl, GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_nvfp4,  GGML_NVFP4)

#undef DEFINE_MOE_GATE_UP_HIP

extern "C" __global__ __launch_bounds__(128) void moe_gate_up_swiglu_generic(const float   *X,
						      const uint8_t *gate_w,
						      const uint8_t *up_w,
						      const int32_t *expert_ids,
						      float         *moe_act,
						      uint32_t       n_tokens,
						      uint32_t       d_model,
						      uint32_t       d_ff_exp,
						      uint32_t       top_k,
						      uint32_t       exp_start,
						      uint32_t       exp_end,
						      uint32_t       gate_type,
						      uint32_t       up_type,
						      uint32_t       gate_row_bytes,
						      uint32_t       up_row_bytes,
						      uint64_t       gate_exp_stride,
						      uint64_t       up_exp_stride,
						      uint64_t       up_base_offset)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
	const uint32_t t  = tk / top_k;
	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const uint8_t *grow = gate_w + static_cast<uint64_t>(le) * gate_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(gate_row_bytes);
	const uint8_t *urow = up_w + up_base_offset + static_cast<uint64_t>(le) * up_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(up_row_bytes);

	const float g = dot_quant_row_any(gate_type, xt, grow, d_model, lane);
	const float u = dot_quant_row_any(up_type,   xt, urow, d_model, lane);
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + static_cast<uint64_t>(r)] =
			silu_f32(g) * u;
}

/*
 * moe_gate_up_situ_<quant> (Inkling 2): fused gate+up experts with a per-expert output scale and the
 * softcapped SiTU activation
 *   g   = expert_scale[e] * (gate_row . x),  u = expert_scale[e] * (up_row . x)
 *   act = beta * tanh(g / beta) * sigmoid(g) * (linear_beta * tanh(u / linear_beta))
 * Gate rows are rows [0, d_ff_exp) and up rows [d_ff_exp, 2 * d_ff_exp) of every expert plane
 * (up_base_offset = d_ff_exp * row_bytes); expert_scale is indexed by the global expert id.
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void moe_gate_up_situ_impl(const float   *X,
						      const uint8_t *gate_up_w,
						      const int32_t *expert_ids,
						      const float   *expert_scale,
						      float         *moe_act,
						      uint32_t       n_tokens,
						      uint32_t       d_model,
						      uint32_t       d_ff_exp,
						      uint32_t       top_k,
						      uint32_t       exp_start,
						      uint32_t       exp_end,
						      uint32_t       row_bytes,
						      uint64_t       exp_stride,
						      uint64_t       up_base_offset,
						      float          beta,
						      float          linear_beta)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
	const uint32_t t  = tk / top_k;
	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const uint8_t *grow = gate_up_w + static_cast<uint64_t>(le) * exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const uint8_t *urow = grow + up_base_offset;

	const float gs = expert_scale[eid];
	const float g  = dot_quant_row_wave32<QTYPE>(xt, grow, d_model, lane) * gs;
	const float u  = dot_quant_row_wave32<QTYPE>(xt, urow, d_model, lane) * gs;
	if (lane == 0u) {
		const float a = beta * tanhf(g / beta) * sigmoid_f32(g);
		const float b = linear_beta * tanhf(u / linear_beta);
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + static_cast<uint64_t>(r)] = a * b;
	}
}

#define DEFINE_MOE_GATE_UP_SITU_HIP(NAME, QTYPE)                                    \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,            \
				const uint8_t *gate_up_w,                           \
				const int32_t *expert_ids,                          \
				const float   *expert_scale,                        \
				float         *moe_act,                             \
				uint32_t       n_tokens,                            \
				uint32_t       d_model,                             \
				uint32_t       d_ff_exp,                            \
				uint32_t       top_k,                               \
				uint32_t       exp_start,                           \
				uint32_t       exp_end,                             \
				uint32_t       row_bytes,                           \
				uint64_t       exp_stride,                          \
				uint64_t       up_base_offset,                      \
				float          beta,                                \
				float          linear_beta)                         \
{                                                                                   \
	moe_gate_up_situ_impl<QTYPE>(X, gate_up_w, expert_ids, expert_scale,        \
				     moe_act, n_tokens, d_model, d_ff_exp, top_k,   \
				     exp_start, exp_end, row_bytes, exp_stride,     \
				     up_base_offset, beta, linear_beta);            \
}

DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_f32,    GGML_F32)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_f16,    GGML_F16)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_bf16,   GGML_BF16)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q4_0,   GGML_Q4_0)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q5_0,   GGML_Q5_0)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q5_1,   GGML_Q5_1)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q8_0,   GGML_Q8_0)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q4_k,   GGML_Q4_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q5_k,   GGML_Q5_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q6_k,   GGML_Q6_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq4_nl, GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_nvfp4,  GGML_NVFP4)

#undef DEFINE_MOE_GATE_UP_SITU_HIP

/*
 * moe_down_weighted_reduce_<quant>:
 *   Grid: (ceil(d_model / 4), n_tokens, 1), Block: (128, 1, 1)
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void moe_down_weighted_reduce_impl(const float   *moe_act,
							      const uint8_t *down_w,
							      const int32_t *expert_ids,
							      const float   *expert_weights,
							      float         *out,
							      uint32_t       n_tokens,
							      uint32_t       d_model,
							      uint32_t       d_ff_exp,
							      uint32_t       top_k,
							      uint32_t       exp_start,
							      uint32_t       exp_end,
							      uint32_t       down_row_bytes,
							      uint64_t       down_exp_stride)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t       = blockIdx.y;
	if (r >= d_model || t >= n_tokens)
		return;

	float acc = 0.0f;
	for (uint32_t s = 0u; s < top_k; s++) {
		const uint32_t tk = t * top_k + s;
		const int32_t eid = expert_ids[tk];
		if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
			continue;
		const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
		const float   *act  = moe_act + static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp);
		const uint8_t *drow = down_w + static_cast<uint64_t>(le) * down_exp_stride +
				      static_cast<uint64_t>(r) * static_cast<uint64_t>(down_row_bytes);
		const float dv = dot_quant_row_wave32<QTYPE>(act, drow, d_ff_exp, lane);
		acc = fmaf(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + static_cast<uint64_t>(r)] = acc;
}

#define DEFINE_MOE_DOWN_HIP(NAME, QTYPE)                                             \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *moe_act,       \
				const uint8_t *down_w,                               \
				const int32_t *expert_ids,                           \
				const float   *expert_weights,                       \
				float         *out,                                  \
				uint32_t       n_tokens,                             \
				uint32_t       d_model,                              \
				uint32_t       d_ff_exp,                             \
				uint32_t       top_k,                                \
				uint32_t       exp_start,                            \
				uint32_t       exp_end,                              \
				uint32_t       down_row_bytes,                       \
				uint64_t       down_exp_stride)                      \
{                                                                                    \
	moe_down_weighted_reduce_impl<QTYPE>(moe_act, down_w, expert_ids,            \
					     expert_weights, out, n_tokens,          \
					     d_model, d_ff_exp, top_k, exp_start,    \
					     exp_end, down_row_bytes,                \
					     down_exp_stride);                       \
}

DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_f32,    GGML_F32)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_f16,    GGML_F16)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_bf16,   GGML_BF16)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q4_0,   GGML_Q4_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_0,   GGML_Q5_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_1,   GGML_Q5_1)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q8_0,   GGML_Q8_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q4_k,   GGML_Q4_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_k,   GGML_Q5_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q6_k,   GGML_Q6_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq4_nl, GGML_IQ4_NL)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_nvfp4,  GGML_NVFP4)

#undef DEFINE_MOE_DOWN_HIP

/* -------------------------------------------------------------------------- */
/* 4. Matrix-core (WMMA) dense GEMM + token-grouped MoE kernels (12 types)    */
/*    matmul_<type>_wmma, moe_grouped_gate_up_swiglu_<type>_wmma,             */
/*    moe_grouped_gate_up_situ_<type>_wmma and moe_grouped_down_<type>_wmma   */
/*    on 64 x 64 x 32 tiles with 128 threads (4 wave32s). BF16 weights run    */
/*    v_wmma_f32_16x16x16_bf16, every other type decodes into f16 and runs    */
/*    v_wmma_f32_16x16x16_f16. Activations are staged as FP32 -> f16/bf16;    */
/*    accumulation is FP32.                                                   */
/* -------------------------------------------------------------------------- */

template <uint32_t QTYPE>
struct GgmlWmmaElem {
	typedef _Float16 type;
};
template <>
struct GgmlWmmaElem<GGML_BF16> {
	typedef __bf16 type;
};

/* 16 consecutive u16 elements at p, of which `avail` are valid; the rest read as 0. */
__device__ __forceinline__ void ggml_wmma_ld_u16x16(const uint16_t *p, uint32_t avail, uint32_t (&pk)[8])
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
 * Stage B[n0 .. n0 + 64) x [k0, k0 + 32) of one weight matrix (rows of `row_bytes` bytes starting
 * at w) as sh_B[64][WMMA_LDS]. Thread (row = tid >> 1, kh = tid & 1) decodes the 16 elements
 * [k0 + 16 * kh, +16) of row n0 + row; rows >= n_valid and elements >= K are zero. Block formats
 * guarantee K % 32 == 0 (K % 256 == 0 for the K-quants), so a BK step never straddles a block.
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void ggml_wmma_load_b_tile(typename GgmlWmmaElem<QTYPE>::type *sh_B,
						      const uint8_t *w,
						      uint32_t       row_bytes,
						      uint32_t       n0,
						      uint32_t       n_valid,
						      uint32_t       k0,
						      uint32_t       K,
						      uint32_t       tid)
{
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const uint32_t row = tid >> 1;
	const uint32_t kh  = tid & 1u;
	T             *dst = sh_B + row * WMMA_LDS + kh * 16u;
	const uint32_t n   = n0 + row;
	const uint32_t kb  = k0 + kh * 16u;
	if (n >= n_valid || kb >= K) {
		wmma_zero16<T>(dst);
		return;
	}
	const uint8_t *wr = w + static_cast<uint64_t>(n) * static_cast<uint64_t>(row_bytes);

	if constexpr (QTYPE == GGML_F32) {
		const float *wf = reinterpret_cast<const float *>(wr) + kb;
		float        v[16];
		if (kb + 16u <= K && (reinterpret_cast<uintptr_t>(wf) & 15u) == 0u) {
#pragma unroll
			for (uint32_t j = 0u; j < 4u; j++) {
				const float4 f = reinterpret_cast<const float4 *>(wf)[j];
				v[4u * j + 0u] = f.x;
				v[4u * j + 1u] = f.y;
				v[4u * j + 2u] = f.z;
				v[4u * j + 3u] = f.w;
			}
		} else {
#pragma unroll
			for (uint32_t e = 0u; e < 16u; e++)
				v[e] = (kb + e < K) ? wf[e] : 0.0f;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_F16 || QTYPE == GGML_BF16) {
		uint32_t pk[8];
		ggml_wmma_ld_u16x16(reinterpret_cast<const uint16_t *>(wr) + kb, K - kb, pk);
		wmma_store_pk16<T>(dst, pk);
	} else if constexpr (QTYPE == GGML_Q4_0 || QTYPE == GGML_IQ4_NL) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 18ull;
		const float    d   = read_f16_le(blk);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = blk[2u + e];
			const uint32_t nib = (kh != 0u) ? (q >> 4) : (q & 0x0Fu);
			if constexpr (QTYPE == GGML_Q4_0)
				v[e] = d * static_cast<float>(static_cast<int32_t>(nib) - 8);
			else
				v[e] = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[nib]));
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q5_0) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 22ull;
		const float    d   = read_f16_le(blk);
		const uint32_t qh  = read_u32_le(blk + 2u);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = blk[6u + e];
			const uint32_t xh  = ((qh >> (e + 16u * kh)) & 1u) << 4;
			const uint32_t nib = (kh != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = d * (static_cast<float>(nib | xh) - 16.0f);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q5_1) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 24ull;
		const float    d   = read_f16_le(blk);
		const float    m   = read_f16_le(blk + 2u);
		const uint32_t qh  = read_u32_le(blk + 4u);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = blk[8u + e];
			const uint32_t xh  = ((qh >> (e + 16u * kh)) & 1u) << 4;
			const uint32_t nib = (kh != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = d * static_cast<float>(nib | xh) + m;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q8_0) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 34ull;
		const float    d   = read_f16_le(blk);
		const int8_t  *qs  = reinterpret_cast<const int8_t *>(blk + 2u + kh * 16u);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++)
			v[e] = d * static_cast<float>(qs[e]);
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q4_K) {
		/* 32-element step = one half of a 64-element group j: low (hi = 0) or high (hi = 1) nibbles */
		const uint32_t kk  = k0 & 255u;
		const uint32_t j   = kk >> 6;
		const uint32_t hi  = (kk >> 5) & 1u;
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 8) * 144ull;
		uint8_t        sc = 0, mn = 0;
		get_scale_min_k4(2u * j + hi, blk + 4u, sc, mn);
		const float    dd = read_f16_le(blk) * static_cast<float>(sc);
		const float    mm = read_f16_le(blk + 2u) * static_cast<float>(mn);
		const uint8_t *qs = blk + 16u + j * 32u + kh * 16u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = qs[e];
			const uint32_t nib = (hi != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = dd * static_cast<float>(nib) - mm;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q5_K) {
		const uint32_t kk  = k0 & 255u;
		const uint32_t j   = kk >> 6;
		const uint32_t hi  = (kk >> 5) & 1u;
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 8) * 176ull;
		uint8_t        sc = 0, mn = 0;
		get_scale_min_k4(2u * j + hi, blk + 4u, sc, mn);
		const float    dd = read_f16_le(blk) * static_cast<float>(sc);
		const float    mm = read_f16_le(blk + 2u) * static_cast<float>(mn);
		const uint8_t *qh = blk + 16u + kh * 16u;
		const uint8_t *qs = blk + 48u + j * 32u + kh * 16u;
		const uint32_t u  = (hi != 0u) ? (2u << (2u * j)) : (1u << (2u * j));
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = qs[e];
			const uint32_t nib = (hi != 0u) ? (q >> 4) : (q & 0x0Fu);
			const uint32_t q5  = nib + (((qh[e] & u) != 0u) ? 16u : 0u);
			v[e]               = dd * static_cast<float>(q5) - mm;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q6_K) {
		/* 32-element step = quarter qd of 128-element half n; lanes l = 16 * kh + e */
		const uint32_t kk  = k0 & 255u;
		const uint32_t n2  = kk >> 7;
		const uint32_t qd  = (kk >> 5) & 3u;
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 8) * 210ull;
		const uint8_t *ql  = blk + n2 * 64u + (((qd & 1u) != 0u) ? 32u : 0u) + kh * 16u;
		const uint8_t *qh  = blk + 128u + n2 * 32u + kh * 16u;
		const int8_t   sc  = reinterpret_cast<const int8_t *>(blk + 192u)[n2 * 8u + kh + 2u * qd];
		const float    ds  = read_f16_le(blk + 208u) * static_cast<float>(sc);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t lb  = ql[e];
			const uint32_t nib = (qd >= 2u) ? (lb >> 4) : (lb & 0x0Fu);
			const uint32_t h2  = (static_cast<uint32_t>(qh[e]) >> (2u * qd)) & 3u;
			v[e] = ds * static_cast<float>(static_cast<int32_t>(nib | (h2 << 4)) - 32);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_NVFP4) {
		/* A 16-element lane step is exactly one UE4M3 sub-block s of 64-element block kb >> 6 */
		const uint32_t s   = (kb >> 4) & 3u;
		const uint8_t *blk = wr + static_cast<uint64_t>(kb >> 6) * 36ull;
		const float    d   = ue4m3_to_f32(blk[s]);
		const uint8_t *qs  = blk + 4u + s * 8u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 8u; e++) {
			const uint32_t q = qs[e];
			v[e]      = d * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]);
			v[e + 8u] = d * static_cast<float>(kvalues_nvfp4[q >> 4]);
		}
		wmma_store_f32x16<T>(dst, v);
	}
}

template <uint32_t QTYPE>
__device__ __forceinline__ void matmul_ggml_wmma_impl(const float   *X,
						      const uint8_t *W,
						      const float   *bias,
						      float         *Y,
						      uint32_t       n_tokens,
						      uint32_t       K,
						      uint32_t       R,
						      uint32_t       row_bytes,
						      uint32_t       has_bias)
{
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= R || m0 >= n_tokens)
		return;
	const uint32_t rows_valid = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;
	hip_wmma_gemm_block<T>(X + static_cast<uint64_t>(m0) * K, rows_valid, K,
			       Y + static_cast<uint64_t>(m0) * R, R, bias, has_bias, n0, R,
			       [&](T *sh_B, uint32_t k0, uint32_t tid) {
				       ggml_wmma_load_b_tile<QTYPE>(sh_B, W, row_bytes, n0, R, k0, K, tid);
			       });
}

template <uint32_t QTYPE>
__device__ __forceinline__ void moe_grouped_gate_up_ggml_wmma_impl(const float      *sorted_x,
								   const uint8_t    *gate_w,
								   const uint8_t    *up_w,
								   const HipMoeTile *tile_map,
								   const uint32_t   *tile_count,
								   float            *sorted_act,
								   uint32_t          d_model,
								   uint32_t          d_ff_exp,
								   uint32_t          gate_row_bytes,
								   uint32_t          up_row_bytes,
								   uint64_t          gate_exp_stride,
								   uint64_t          up_exp_stride,
								   uint64_t          up_base_offset)
{
	if (blockIdx.y >= tile_count[0])
		return;
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_ff_exp)
		return;
	const uint8_t *gw = gate_w + static_cast<uint64_t>(tile.local_exp) * gate_exp_stride;
	const uint8_t *uw = up_w + up_base_offset + static_cast<uint64_t>(tile.local_exp) * up_exp_stride;
	hip_wmma_gemm2_swiglu_block<T>(sorted_x + static_cast<uint64_t>(tile.m_start) * d_model,
				       tile.m_len, d_model,
				       sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp,
				       d_ff_exp, n0, d_ff_exp,
				       [&](T *sh_B, uint32_t k0, uint32_t tid) {
					       ggml_wmma_load_b_tile<QTYPE>(sh_B, gw, gate_row_bytes, n0,
									    d_ff_exp, k0, d_model, tid);
				       },
				       [&](T *sh_B, uint32_t k0, uint32_t tid) {
					       ggml_wmma_load_b_tile<QTYPE>(sh_B, uw, up_row_bytes, n0,
									    d_ff_exp, k0, d_model, tid);
				       });
}

/* Fused SiTU epilogue (Inkling 2): scaled gate + up -> beta * tanh(g / beta) * sigmoid(g) * (linear_beta * tanh(u / linear_beta)). */
__device__ __forceinline__ void ggml_wmma_epilogue_situ_store(float       *Out,
							      uint32_t     ldo,
							      const f32x8 (&cg)[2][2],
							      const f32x8 (&cu)[2][2],
							      uint32_t     rows_valid,
							      uint32_t     n0,
							      uint32_t     n_valid,
							      float        expert_scale,
							      float        beta,
							      float        linear_beta,
							      uint32_t     wave,
							      uint32_t     lane)
{
	const uint32_t wm = wave >> 1;
	const uint32_t wn = wave & 1u;
#pragma unroll
	for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
		for (uint32_t fj = 0u; fj < 2u; fj++) {
			const uint32_t col = n0 + wn * 32u + fj * 16u + wmma_c_col(lane);
			if (col >= n_valid)
				continue;
#pragma unroll
			for (uint32_t e = 0u; e < 8u; e++) {
				const uint32_t row = wm * 32u + fi * 16u + wmma_c_row(lane, e);
				if (row < rows_valid) {
					const float g = cg[fi][fj][e] * expert_scale;
					const float u = cu[fi][fj][e] * expert_scale;
					const float a = beta * tanhf(g / beta) * sigmoid_f32(g);
					const float b = linear_beta * tanhf(u / linear_beta);
					Out[static_cast<uint64_t>(row) * ldo + col] = a * b;
				}
			}
		}
	}
}

template <typename T, typename GLoad, typename ULoad>
__device__ __forceinline__ void ggml_wmma_gemm2_situ_block(const float *X,
							   uint32_t     rows_valid,
							   uint32_t     K,
							   float       *Out,
							   uint32_t     ldo,
							   uint32_t     n0,
							   uint32_t     n_valid,
							   float        expert_scale,
							   float        beta,
							   float        linear_beta,
							   const GLoad &load_g,
							   const ULoad &load_u)
{
	__shared__ T sh_A[WMMA_BM * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ T sh_Bg[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ T sh_Bu[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));

	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;

	f32x8 cg[2][2];
	f32x8 cu[2][2];
#pragma unroll
	for (uint32_t i = 0u; i < 2u; i++) {
#pragma unroll
		for (uint32_t j = 0u; j < 2u; j++) {
			cg[i][j] = wmma_zero_acc();
			cu[i][j] = wmma_zero_acc();
		}
	}

	for (uint32_t k0 = 0u; k0 < K; k0 += WMMA_BK) {
		hip_wmma_load_a_tile<T>(sh_A, X, rows_valid, k0, K, tid);
		load_g(sh_Bg, k0, tid);
		load_u(sh_Bu, k0, tid);
		__syncthreads();
		hip_wmma_kstep2<T>(sh_A, sh_Bg, sh_Bu, cg, cu, wave, lane);
		__syncthreads();
	}
	ggml_wmma_epilogue_situ_store(Out, ldo, cg, cu, rows_valid, n0, n_valid,
				      expert_scale, beta, linear_beta, wave, lane);
}

template <uint32_t QTYPE>
__device__ __forceinline__ void moe_grouped_gate_up_situ_ggml_wmma_impl(const float      *sorted_x,
									const uint8_t    *gate_up_w,
									const float      *expert_scale,
									const HipMoeTile *tile_map,
									const uint32_t   *tile_count,
									float            *sorted_act,
									uint32_t          d_model,
									uint32_t          d_ff_exp,
									uint32_t          exp_start,
									uint32_t          row_bytes,
									uint64_t          exp_stride,
									uint64_t          up_base_offset,
									float             beta,
									float             linear_beta)
{
	if (blockIdx.y >= tile_count[0])
		return;
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_ff_exp)
		return;
	const uint8_t *gw = gate_up_w + static_cast<uint64_t>(tile.local_exp) * exp_stride;
	const uint8_t *uw = gw + up_base_offset;
	const float    gs = expert_scale[exp_start + tile.local_exp];
	ggml_wmma_gemm2_situ_block<T>(sorted_x + static_cast<uint64_t>(tile.m_start) * d_model,
				      tile.m_len, d_model,
				      sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp,
				      d_ff_exp, n0, d_ff_exp, gs, beta, linear_beta,
				      [&](T *sh_B, uint32_t k0, uint32_t tid) {
					      ggml_wmma_load_b_tile<QTYPE>(sh_B, gw, row_bytes, n0,
									   d_ff_exp, k0, d_model, tid);
				      },
				      [&](T *sh_B, uint32_t k0, uint32_t tid) {
					      ggml_wmma_load_b_tile<QTYPE>(sh_B, uw, row_bytes, n0,
									   d_ff_exp, k0, d_model, tid);
				      });
}

template <uint32_t QTYPE>
__device__ __forceinline__ void moe_grouped_down_ggml_wmma_impl(const float      *sorted_act,
								const uint8_t    *down_w,
								const HipMoeTile *tile_map,
								const uint32_t   *tile_count,
								float            *sorted_out,
								uint32_t          d_ff_exp,
								uint32_t          d_model,
								uint32_t          down_row_bytes,
								uint64_t          down_exp_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_model)
		return;
	const uint8_t *dw = down_w + static_cast<uint64_t>(tile.local_exp) * down_exp_stride;
	hip_wmma_gemm_block<T>(sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp,
			       tile.m_len, d_ff_exp,
			       sorted_out + static_cast<uint64_t>(tile.m_start) * d_model,
			       d_model, nullptr, 0u, n0, d_model,
			       [&](T *sh_B, uint32_t k0, uint32_t tid) {
				       ggml_wmma_load_b_tile<QTYPE>(sh_B, dw, down_row_bytes, n0,
								    d_model, k0, d_ff_exp, tid);
			       });
}

#define DEFINE_GGML_WMMA_HIP(TYPE_NAME, QTYPE)                                             \
extern "C" __global__ __launch_bounds__(128) void matmul_##TYPE_NAME##_wmma(               \
	const float   *X,                                                                  \
	const uint8_t *W,                                                                  \
	const float   *bias,                                                               \
	float         *Y,                                                                  \
	uint32_t       n_tokens,                                                           \
	uint32_t       K,                                                                  \
	uint32_t       R,                                                                  \
	uint32_t       row_bytes,                                                          \
	uint32_t       has_bias)                                                           \
{                                                                                          \
	matmul_ggml_wmma_impl<QTYPE>(X, W, bias, Y, n_tokens, K, R, row_bytes, has_bias);  \
}                                                                                          \
extern "C" __global__ __launch_bounds__(128) void                                          \
moe_grouped_gate_up_swiglu_##TYPE_NAME##_wmma(const float      *sorted_x,                  \
					      const uint8_t    *gate_w,                    \
					      const uint8_t    *up_w,                      \
					      const HipMoeTile *tile_map,                  \
					      const uint32_t   *tile_count,                \
					      float            *sorted_act,                \
					      uint32_t          d_model,                   \
					      uint32_t          d_ff_exp,                  \
					      uint32_t          gate_row_bytes,            \
					      uint32_t          up_row_bytes,              \
					      uint64_t          gate_exp_stride,           \
					      uint64_t          up_exp_stride,             \
					      uint64_t          up_base_offset)            \
{                                                                                          \
	moe_grouped_gate_up_ggml_wmma_impl<QTYPE>(sorted_x, gate_w, up_w, tile_map,        \
						  tile_count, sorted_act, d_model, d_ff_exp, \
						  gate_row_bytes, up_row_bytes,            \
						  gate_exp_stride, up_exp_stride,          \
						  up_base_offset);                         \
}                                                                                          \
extern "C" __global__ __launch_bounds__(128) void                                          \
moe_grouped_gate_up_situ_##TYPE_NAME##_wmma(const float      *sorted_x,                    \
					    const uint8_t    *gate_up_w,                   \
					    const float      *expert_scale,                \
					    const HipMoeTile *tile_map,                    \
					    const uint32_t   *tile_count,                  \
					    float            *sorted_act,                  \
					    uint32_t          d_model,                     \
					    uint32_t          d_ff_exp,                    \
					    uint32_t          exp_start,                   \
					    uint32_t          row_bytes,                   \
					    uint64_t          exp_stride,                  \
					    uint64_t          up_base_offset,              \
					    float             beta,                        \
					    float             linear_beta)                 \
{                                                                                          \
	moe_grouped_gate_up_situ_ggml_wmma_impl<QTYPE>(sorted_x, gate_up_w, expert_scale,  \
						       tile_map, tile_count, sorted_act,   \
						       d_model, d_ff_exp, exp_start,       \
						       row_bytes, exp_stride,              \
						       up_base_offset, beta, linear_beta); \
}                                                                                          \
extern "C" __global__ __launch_bounds__(128) void                                          \
moe_grouped_down_##TYPE_NAME##_wmma(const float      *sorted_act,                          \
				    const uint8_t    *down_w,                              \
				    const HipMoeTile *tile_map,                            \
				    const uint32_t   *tile_count,                          \
				    float            *sorted_out,                          \
				    uint32_t          d_ff_exp,                            \
				    uint32_t          d_model,                             \
				    uint32_t          down_row_bytes,                      \
				    uint64_t          down_exp_stride)                     \
{                                                                                          \
	moe_grouped_down_ggml_wmma_impl<QTYPE>(sorted_act, down_w, tile_map, tile_count,   \
					       sorted_out, d_ff_exp, d_model,              \
					       down_row_bytes, down_exp_stride);           \
}

DEFINE_GGML_WMMA_HIP(f32,    GGML_F32)
DEFINE_GGML_WMMA_HIP(f16,    GGML_F16)
DEFINE_GGML_WMMA_HIP(bf16,   GGML_BF16)
DEFINE_GGML_WMMA_HIP(q4_0,   GGML_Q4_0)
DEFINE_GGML_WMMA_HIP(q5_0,   GGML_Q5_0)
DEFINE_GGML_WMMA_HIP(q5_1,   GGML_Q5_1)
DEFINE_GGML_WMMA_HIP(q8_0,   GGML_Q8_0)
DEFINE_GGML_WMMA_HIP(q4_k,   GGML_Q4_K)
DEFINE_GGML_WMMA_HIP(q5_k,   GGML_Q5_K)
DEFINE_GGML_WMMA_HIP(q6_k,   GGML_Q6_K)
DEFINE_GGML_WMMA_HIP(iq4_nl, GGML_IQ4_NL)
DEFINE_GGML_WMMA_HIP(nvfp4,  GGML_NVFP4)

#undef DEFINE_GGML_WMMA_HIP

#endif /* CINDER_QUANT_GGML_HIP */
