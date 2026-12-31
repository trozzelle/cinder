/*
 * Cinder: kernels/hip/quant/quant_ggml_dot_super.hip
 *
 * GGML Wave32 dot-product primitives (Q4_1, MXFP4, super-blocks) & dynamic dispatch for HIP/CUDA.
 */
#ifndef CINDER_QUANT_GGML_DOT_SUPER_HIP
#define CINDER_QUANT_GGML_DOT_SUPER_HIP

#include "hip/core/hip_common.hip"

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q4_1>(const float   *x,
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
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 20ull;
		const float d = read_f16_le(blk);
		const float m = read_f16_le(blk + 2u);
		const uint16_t q16 = read_u16_le(blk + 4u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bq = xlo.x * static_cast<float>(q0 & 0x0Fu) +
				 xlo.y * static_cast<float>(q1 & 0x0Fu) +
				 xhi.x * static_cast<float>(q0 >> 4) +
				 xhi.y * static_cast<float>(q1 >> 4);
		const float bx = (xlo.x + xlo.y) + (xhi.x + xhi.y);
		sum = fmaf(d, bq, fmaf(m, bx, sum));
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 20ull;
			const float d = read_f16_le(blk);
			const float m = read_f16_le(blk + 2u);
			const uint8_t q = blk[4u + lane];
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float x0 = xb[lane];
			const float x1 = xb[16u + lane];
			const float bq = x0 * static_cast<float>(q & 0x0Fu) +
					 x1 * static_cast<float>(q >> 4);
			sum = fmaf(d, bq, fmaf(m, x0 + x1, sum));
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_MXFP4>(const float   *x,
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
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 17ull;
		const float d = ggml_e8m0_to_fp32_half(blk[0]);
		const uint16_t q16 = read_u16_le(blk + 1u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bsum = xlo.x * static_cast<float>(kvalues_nvfp4[q0 & 0x0Fu]) +
				   xlo.y * static_cast<float>(kvalues_nvfp4[q1 & 0x0Fu]) +
				   xhi.x * static_cast<float>(kvalues_nvfp4[q0 >> 4]) +
				   xhi.y * static_cast<float>(kvalues_nvfp4[q1 >> 4]);
		sum = fmaf(d, bsum, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 17ull;
			const float d = ggml_e8m0_to_fp32_half(blk[0]);
			const uint8_t q = blk[1u + lane];
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float bsum = xb[lane] * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]) +
					   xb[16u + lane] * static_cast<float>(kvalues_nvfp4[q >> 4]);
			sum = fmaf(d, bsum, sum);
		}
	}
	return wave32_sum(sum);
}

/* K-quant / I-quant formats: 256-element super-blocks, all through ggml_super_dot_wave32 */
#define DEFINE_GGML_SUPER_DOT(QT)                                                         \
template <>                                                                               \
__device__ __forceinline__ float dot_quant_row_wave32<QT>(const float   *x,               \
							  const uint8_t *wr,              \
							  uint32_t       K,               \
							  uint32_t       lane)            \
{                                                                                         \
	return ggml_super_dot_wave32<QT>(x, wr, K, lane);                                 \
}

DEFINE_GGML_SUPER_DOT(GGML_Q2_K)
DEFINE_GGML_SUPER_DOT(GGML_Q3_K)
DEFINE_GGML_SUPER_DOT(GGML_IQ3_XXS)
DEFINE_GGML_SUPER_DOT(GGML_IQ3_S)
DEFINE_GGML_SUPER_DOT(GGML_IQ4_XS)
DEFINE_GGML_SUPER_DOT(GGML_IQ2_XXS)
DEFINE_GGML_SUPER_DOT(GGML_IQ2_XS)
DEFINE_GGML_SUPER_DOT(GGML_IQ1_S)
DEFINE_GGML_SUPER_DOT(GGML_IQ2_S)
DEFINE_GGML_SUPER_DOT(GGML_IQ1_M)
DEFINE_GGML_SUPER_DOT(GGML_TQ1_0)
DEFINE_GGML_SUPER_DOT(GGML_TQ2_0)

#undef DEFINE_GGML_SUPER_DOT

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
	case GGML_Q2_K:    return dot_quant_row_wave32<GGML_Q2_K>(x, wr, K, lane);
	case GGML_Q3_K:    return dot_quant_row_wave32<GGML_Q3_K>(x, wr, K, lane);
	case GGML_IQ3_XXS: return dot_quant_row_wave32<GGML_IQ3_XXS>(x, wr, K, lane);
	case GGML_IQ3_S:   return dot_quant_row_wave32<GGML_IQ3_S>(x, wr, K, lane);
	case GGML_IQ4_XS:  return dot_quant_row_wave32<GGML_IQ4_XS>(x, wr, K, lane);
	case GGML_Q4_1:    return dot_quant_row_wave32<GGML_Q4_1>(x, wr, K, lane);
	case GGML_MXFP4:   return dot_quant_row_wave32<GGML_MXFP4>(x, wr, K, lane);
	case GGML_IQ2_XXS: return dot_quant_row_wave32<GGML_IQ2_XXS>(x, wr, K, lane);
	case GGML_IQ2_XS:  return dot_quant_row_wave32<GGML_IQ2_XS>(x, wr, K, lane);
	case GGML_IQ1_S:   return dot_quant_row_wave32<GGML_IQ1_S>(x, wr, K, lane);
	case GGML_IQ2_S:   return dot_quant_row_wave32<GGML_IQ2_S>(x, wr, K, lane);
	case GGML_IQ1_M:   return dot_quant_row_wave32<GGML_IQ1_M>(x, wr, K, lane);
	case GGML_TQ1_0:   return dot_quant_row_wave32<GGML_TQ1_0>(x, wr, K, lane);
	case GGML_TQ2_0:   return dot_quant_row_wave32<GGML_TQ2_0>(x, wr, K, lane);
	default:          return 0.0f;
	}
}

#endif /* CINDER_QUANT_GGML_DOT_SUPER_HIP */
