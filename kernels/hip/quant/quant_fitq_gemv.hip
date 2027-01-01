/*
 * Cinder: kernels/hip/quant/quant_fitq_gemv.hip
 *
 * Dense FITQ HIP 7 Wave32 decode GEMV and RDNA 4 64x64 WMMA prefill kernels.
 */
#ifndef CINDER_QUANT_FITQ_GEMV_HIP
#define CINDER_QUANT_FITQ_GEMV_HIP

#include "hip/core/hip_common.hip"

extern "C" __global__ __launch_bounds__(128) void matmul_fitq_gemv(
	const float    *X_rot,
	const uint8_t  *W,
	const uint16_t *s_row,
	const float    *bias,
	float          *Y,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        R,
	uint32_t        w_row_bytes,
	uint32_t        kind,
	uint32_t        code,
	uint32_t        rot_out,
	uint32_t        w_words,
	float           unit_f32,
	uint32_t        has_bias)
{
	const uint32_t tok = blockIdx.y;
	if (tok >= n_tokens)
		return;

	const uint32_t tid          = threadIdx.x;
	const uint32_t sg           = tid >> 5;
	const uint32_t lane         = tid & 31u;
	const float   *xrow         = X_rot + static_cast<uint64_t>(tok) * K;
	float         *yrow         = Y + static_cast<uint64_t>(tok) * R;
	const uint32_t add_bias_now = (rot_out <= 1u) ? has_bias : 0u;

	__shared__ float sh_acc[64];
	if (kind == FITQ_KIND_PACKED || kind == FITQ_KIND_PLAIN8) {
		const uint32_t row0 = blockIdx.x * 16u;
		if (row0 >= R)
			return;
		fitq_dot_16rows_wg(W, s_row, xrow, yrow, bias, add_bias_now,
				   row0, row0, K, w_row_bytes,
				   kind, code, unit_f32, w_words, sg, blockDim.x >> 5, lane, sh_acc);
		return;
	}

	const uint32_t r = blockIdx.x * 4u + sg;
	if (r >= R)
		return;
	float v = fitq_dot_row_wave32(W, s_row, xrow, r, K, w_row_bytes,
				      kind, code, unit_f32, w_words, lane);
	if (lane == 0u) {
		if (add_bias_now != 0u)
			v += bias[r];
		yrow[r] = v;
	}
}

/* -------------------------------------------------------------------------- */
/* 5. RDNA 4 (gfx1201) 64x64 FP16 WMMA prefill GEMM (uses hip_wmma.hip)       */
/*    Grid: (ceil(R / 64), ceil(n_tokens / 64), 1), Block: (128, 1, 1)        */
/* -------------------------------------------------------------------------- */

template <bool A8>
__device__ __forceinline__ void fitq_matmul_wmma_impl(
	const float    *X_rot,
	const uint8_t  *W,
	const uint16_t *s_row,
	const float    *bias,
	float          *Y,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        R,
	uint32_t        w_row_bytes,
	uint32_t        kind,
	uint32_t        code,
	uint32_t        rot_out,
	uint32_t        w_words,
	float           unit_f32,
	uint32_t        has_bias)
{
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= R || m0 >= n_tokens)
		return;

	const uint32_t rows_valid   = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;
	/* When rot_out > 1, bias is deferred to the fitq_rotate_out epilogue. */
	const uint32_t add_bias_now = (rot_out <= 1u) ? has_bias : 0u;

#if CINDER_HAS_NATIVE_I8_WMMA
	if constexpr (A8) {
		const bool  has_centre   = (kind == FITQ_KIND_PACKED || kind == FITQ_KIND_PACKEDROW);
		const float delta_centre = has_centre ? (128.0f - fitq_centre_f32(code)) : 0.0f;
		const float eff_unit     = has_centre ? unit_f32 : 1.0f;
		hip_wmma_gemm_block_i8(
			X_rot + static_cast<uint64_t>(m0) * K,
			rows_valid, K, has_centre,
			[&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
				fitq_wmma_load_b_tile_i8(sh_B, W, n0, R, k0, K,
							 w_row_bytes, kind, code, w_words, tid);
			},
			[&](const f32x8 (&c)[2][2], const float *sh_a_sum, uint32_t wave, uint32_t lane) {
				fitq_wmma_epilogue_store_i8(
					Y + static_cast<uint64_t>(m0) * R, R, s_row, bias, add_bias_now,
					eff_unit, delta_centre, c, sh_a_sum, rows_valid, n0, R, wave, lane);
			});
	} else
#endif
	{
		hip_wmma_gemm_block<gpu_f16>(
			X_rot + static_cast<uint64_t>(m0) * K,
			rows_valid, K,
			Y + static_cast<uint64_t>(m0) * R, R,
			bias, add_bias_now, n0, R,
			[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
				fitq_wmma_load_b_tile_f16(sh_B, W, s_row, n0, R, k0, K,
							  w_row_bytes, kind, code, unit_f32, w_words, tid);
			});
	}
}

#define FITQ_DEFINE_MATMUL_WMMA(NAME, A8)                                                                     \
extern "C" __global__ __launch_bounds__(128) void NAME(                                                       \
	const float *X_rot, const uint8_t *W, const uint16_t *s_row, const float *bias, float *Y,             \
	uint32_t n_tokens, uint32_t K, uint32_t R, uint32_t w_row_bytes, uint32_t kind, uint32_t code,        \
	uint32_t rot_out, uint32_t w_words, float unit_f32, uint32_t has_bias)                                \
{                                                                                                             \
	fitq_matmul_wmma_impl<A8>(X_rot, W, s_row, bias, Y, n_tokens, K, R, w_row_bytes, kind, code,          \
				  rot_out, w_words, unit_f32, has_bias);                                      \
}

FITQ_DEFINE_MATMUL_WMMA(matmul_fitq_wmma, false)
#if CINDER_HAS_NATIVE_I8_WMMA
FITQ_DEFINE_MATMUL_WMMA(matmul_fitq_wmma_a8, true)
#endif
#undef FITQ_DEFINE_MATMUL_WMMA


#endif /* CINDER_QUANT_FITQ_GEMV_HIP */
