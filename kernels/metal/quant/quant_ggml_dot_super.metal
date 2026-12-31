/*
 * Cinder: kernels/metal/quant/quant_ggml_dot_super.metal
 *
 * GGML super-block simdgroup dot-product primitives (Q2_K..TQ2_0) & dynamic dispatch for Metal 3.1.
 */
#ifndef CINDER_ENGINE_QUANT_GGML_DOT_SUPER_METAL
#define CINDER_ENGINE_QUANT_GGML_DOT_SUPER_METAL

/*
 * Low-bit super-blocks (Q2_K, Q3_K, IQ3_XXS, IQ3_S, IQ4_XS): lane L decodes elements [8L, 8L + 8)
 * of every 256-element block of the row (ggml_lane_decode8) and dots them with x[8L, 8L + 8).
 */
template <uint QTYPE, uint BLK_BYTES>
inline float ggml_dot_super(device const float *x,
			    device const uchar *wr,
			    uint K,
			    uint lane)
{
	const uint nb = K >> 8;
	float sum = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		float4 wa, wb;
		ggml_lane_decode8<QTYPE>(wr + ulong(b) * ulong(BLK_BYTES), lane, wa, wb);
		device const float *xb = x + ulong(b) * 256ul + lane * 8u;
		sum += dot(*(device const float4 *)xb, wa) + dot(*(device const float4 *)(xb + 4u), wb);
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q2_K>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	return ggml_dot_super<GGML_Q2_K, 84u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_Q3_K>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	return ggml_dot_super<GGML_Q3_K, 110u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ3_XXS>(device const float *x,
					      device const uchar *wr,
					      uint K,
					      uint lane)
{
	return ggml_dot_super<GGML_IQ3_XXS, 98u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ3_S>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_IQ3_S, 110u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ4_XS>(device const float *x,
					     device const uchar *wr,
					     uint K,
					     uint lane)
{
	return ggml_dot_super<GGML_IQ4_XS, 136u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ2_XXS>(device const float *x,
					      device const uchar *wr,
					      uint K,
					      uint lane)
{
	return ggml_dot_super<GGML_IQ2_XXS, 66u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ2_XS>(device const float *x,
					     device const uchar *wr,
					     uint K,
					     uint lane)
{
	return ggml_dot_super<GGML_IQ2_XS, 74u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ1_S>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_IQ1_S, 50u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ2_S>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_IQ2_S, 82u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ1_M>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_IQ1_M, 56u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_TQ1_0>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_TQ1_0, 54u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_TQ2_0>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_TQ2_0, 66u>(x, wr, K, lane);
}

inline float dot_quant_row_any(uint qtype,
			       device const float *x,
			       device const uchar *wr,
			       uint K,
			       uint lane)
{
	switch (qtype) {
	case GGML_F32:         return dot_quant_row_simd<GGML_F32>(x, wr, K, lane);
	case GGML_F16:         return dot_quant_row_simd<GGML_F16>(x, wr, K, lane);
	case GGML_BF16:        return dot_quant_row_simd<GGML_BF16>(x, wr, K, lane);
	case GGML_Q4_0:        return dot_quant_row_simd<GGML_Q4_0>(x, wr, K, lane);
	case GGML_Q4_1:        return dot_quant_row_simd<GGML_Q4_1>(x, wr, K, lane);
	case GGML_Q5_0:        return dot_quant_row_simd<GGML_Q5_0>(x, wr, K, lane);
	case GGML_Q5_1:        return dot_quant_row_simd<GGML_Q5_1>(x, wr, K, lane);
	case GGML_Q8_0:        return dot_quant_row_simd<GGML_Q8_0>(x, wr, K, lane);
	case GGML_Q4_K:        return dot_quant_row_simd<GGML_Q4_K>(x, wr, K, lane);
	case GGML_Q5_K:        return dot_quant_row_simd<GGML_Q5_K>(x, wr, K, lane);
	case GGML_Q6_K:        return dot_quant_row_simd<GGML_Q6_K>(x, wr, K, lane);
	case GGML_IQ4_NL:      return dot_quant_row_simd<GGML_IQ4_NL>(x, wr, K, lane);
	case GGML_MXFP4:       return dot_quant_row_simd<GGML_MXFP4>(x, wr, K, lane);
	case GGML_NVFP4:       return dot_quant_row_simd<GGML_NVFP4>(x, wr, K, lane);
	case GGML_Q2_K:        return dot_quant_row_simd<GGML_Q2_K>(x, wr, K, lane);
	case GGML_Q3_K:        return dot_quant_row_simd<GGML_Q3_K>(x, wr, K, lane);
	case GGML_IQ2_XXS:     return dot_quant_row_simd<GGML_IQ2_XXS>(x, wr, K, lane);
	case GGML_IQ2_XS:      return dot_quant_row_simd<GGML_IQ2_XS>(x, wr, K, lane);
	case GGML_IQ3_XXS:     return dot_quant_row_simd<GGML_IQ3_XXS>(x, wr, K, lane);
	case GGML_IQ1_S:       return dot_quant_row_simd<GGML_IQ1_S>(x, wr, K, lane);
	case GGML_IQ3_S:       return dot_quant_row_simd<GGML_IQ3_S>(x, wr, K, lane);
	case GGML_IQ2_S:       return dot_quant_row_simd<GGML_IQ2_S>(x, wr, K, lane);
	case GGML_IQ4_XS:      return dot_quant_row_simd<GGML_IQ4_XS>(x, wr, K, lane);
	case GGML_IQ1_M:       return dot_quant_row_simd<GGML_IQ1_M>(x, wr, K, lane);
	case GGML_TQ1_0:       return dot_quant_row_simd<GGML_TQ1_0>(x, wr, K, lane);
	case GGML_TQ2_0:       return dot_quant_row_simd<GGML_TQ2_0>(x, wr, K, lane);
	default:               return 0.0f;
	}
}

#endif /* CINDER_ENGINE_QUANT_GGML_DOT_SUPER_METAL */
