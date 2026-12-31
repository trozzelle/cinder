/*
 * Cinder: kernels/hip/quant/quant_ggml_wmma.hip
 *
 * GGML WMMA dense GEMM and token-grouped MoE kernels (26 GGML types) for RDNA 4 / CUDA.
 */
#ifndef CINDER_QUANT_GGML_WMMA_HIP
#define CINDER_QUANT_GGML_WMMA_HIP

#include "hip/core/hip_common.hip"

template <uint32_t QTYPE>
__device__ __forceinline__ void matmul_ggml_wmma_impl(const float   *X,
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
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= R || m0 >= n_tokens)
		return;
	const uint32_t rows_valid = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;
	const float    gs         = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	hip_wmma_gemm_block<T>(X + static_cast<uint64_t>(m0) * K, rows_valid, K,
			       Y + static_cast<uint64_t>(m0) * R, R, bias, has_bias, n0, R,
			       [&](T *sh_B, uint32_t k0, uint32_t tid) {
				       ggml_wmma_load_b_tile<QTYPE>(sh_B, W, row_bytes, n0, R, k0, K, tid);
			       },
			       gs);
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
								   uint64_t          up_base_offset,
								   const uint8_t    *gate_gs_buf,
								   uint32_t          gate_has_gs,
								   uint64_t          gate_gs_stride,
								   const uint8_t    *up_gs_buf,
								   uint32_t          up_has_gs,
								   uint64_t          up_gs_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_ff_exp)
		return;
	const uint8_t *gw   = gate_w + static_cast<uint64_t>(tile.local_exp) * gate_exp_stride;
	const uint8_t *uw   = up_w + up_base_offset + static_cast<uint64_t>(tile.local_exp) * up_exp_stride;
	const float    g_gs = ggml_load_expert_gscale(gate_gs_buf, gate_has_gs, gate_gs_stride, tile.local_exp);
	const float    u_gs = ggml_load_expert_gscale(up_gs_buf, up_has_gs, up_gs_stride, tile.local_exp);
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
				       },
				       g_gs, u_gs);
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
		for (uint32_t fj = 0u; fj < 2u; fj++) {
#pragma unroll
			for (uint32_t e = 0u; e < 8u; e++) {
				const uint32_t col = n0 + wn * 32u + fj * 16u + wmma_c_col(lane, e);
				const uint32_t row = wm * 32u + fi * 16u + wmma_c_row(lane, e);
				if (col < n_valid && row < rows_valid) {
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
									float             linear_beta,
									const uint8_t    *w_gs_buf,
									uint32_t          w_has_gs,
									uint64_t          w_gs_stride)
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
	const float    gs = expert_scale[exp_start + tile.local_exp] *
			    ggml_load_expert_gscale(w_gs_buf, w_has_gs, w_gs_stride, tile.local_exp);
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
								uint64_t          down_exp_stride,
								const uint8_t    *down_gs_buf,
								uint32_t          down_has_gs,
								uint64_t          down_gs_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_model)
		return;
	const uint8_t *dw   = down_w + static_cast<uint64_t>(tile.local_exp) * down_exp_stride;
	const float    d_gs = ggml_load_expert_gscale(down_gs_buf, down_has_gs, down_gs_stride, tile.local_exp);
	hip_wmma_gemm_block<T>(sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp,
			       tile.m_len, d_ff_exp,
			       sorted_out + static_cast<uint64_t>(tile.m_start) * d_model,
			       d_model, nullptr, 0u, n0, d_model,
			       [&](T *sh_B, uint32_t k0, uint32_t tid) {
				       ggml_wmma_load_b_tile<QTYPE>(sh_B, dw, down_row_bytes, n0,
								    d_model, k0, d_ff_exp, tid);
			       },
			       d_gs);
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
	uint32_t       has_bias,                                                           \
	const float   *gs_buf,                                                             \
	uint32_t       has_gs)                                                             \
{                                                                                          \
	matmul_ggml_wmma_impl<QTYPE>(X, W, bias, Y, n_tokens, K, R, row_bytes, has_bias,   \
				     gs_buf, has_gs);                                      \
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
					      uint64_t          up_base_offset,            \
					      const uint8_t    *gate_gs_buf,               \
					      uint32_t          gate_has_gs,               \
					      uint64_t          gate_gs_stride,            \
					      const uint8_t    *up_gs_buf,                 \
					      uint32_t          up_has_gs,                 \
					      uint64_t          up_gs_stride)              \
{                                                                                          \
	moe_grouped_gate_up_ggml_wmma_impl<QTYPE>(sorted_x, gate_w, up_w, tile_map,        \
						  tile_count, sorted_act, d_model, d_ff_exp, \
						  gate_row_bytes, up_row_bytes,            \
						  gate_exp_stride, up_exp_stride,          \
						  up_base_offset,                          \
						  gate_gs_buf, gate_has_gs, gate_gs_stride,\
						  up_gs_buf, up_has_gs, up_gs_stride);     \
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
					    float             linear_beta,                 \
					    const uint8_t    *w_gs_buf,                    \
					    uint32_t          w_has_gs,                    \
					    uint64_t          w_gs_stride)                 \
{                                                                                          \
	moe_grouped_gate_up_situ_ggml_wmma_impl<QTYPE>(sorted_x, gate_up_w, expert_scale,  \
						       tile_map, tile_count, sorted_act,   \
						       d_model, d_ff_exp, exp_start,       \
						       row_bytes, exp_stride,              \
						       up_base_offset, beta, linear_beta,  \
						       w_gs_buf, w_has_gs, w_gs_stride);   \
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
				    uint64_t          down_exp_stride,                     \
				    const uint8_t    *down_gs_buf,                         \
				    uint32_t          down_has_gs,                         \
				    uint64_t          down_gs_stride)                      \
{                                                                                          \
	moe_grouped_down_ggml_wmma_impl<QTYPE>(sorted_act, down_w, tile_map, tile_count,   \
					       sorted_out, d_ff_exp, d_model,              \
					       down_row_bytes, down_exp_stride,            \
					       down_gs_buf, down_has_gs, down_gs_stride);  \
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
DEFINE_GGML_WMMA_HIP(q2_k,    GGML_Q2_K)
DEFINE_GGML_WMMA_HIP(q3_k,    GGML_Q3_K)
DEFINE_GGML_WMMA_HIP(iq3_xxs, GGML_IQ3_XXS)
DEFINE_GGML_WMMA_HIP(iq3_s,   GGML_IQ3_S)
DEFINE_GGML_WMMA_HIP(iq4_xs,  GGML_IQ4_XS)
DEFINE_GGML_WMMA_HIP(q4_1,    GGML_Q4_1)
DEFINE_GGML_WMMA_HIP(mxfp4,   GGML_MXFP4)
DEFINE_GGML_WMMA_HIP(iq2_xxs, GGML_IQ2_XXS)
DEFINE_GGML_WMMA_HIP(iq2_xs,  GGML_IQ2_XS)
DEFINE_GGML_WMMA_HIP(iq1_s,   GGML_IQ1_S)
DEFINE_GGML_WMMA_HIP(iq2_s,   GGML_IQ2_S)
DEFINE_GGML_WMMA_HIP(iq1_m,   GGML_IQ1_M)
DEFINE_GGML_WMMA_HIP(tq1_0,   GGML_TQ1_0)
DEFINE_GGML_WMMA_HIP(tq2_0,   GGML_TQ2_0)

#undef DEFINE_GGML_WMMA_HIP

#endif /* CINDER_QUANT_GGML_WMMA_HIP */
