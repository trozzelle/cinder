/*
 * Cinder: engine/kernels/quant_ggml.hip
 *
 * 1-2 plane GGML block quantization HIP 7 kernels for AMD R9700 (gfx1201, Wave32):
 *   26 GGML types: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
 *                  IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M,
 *                  TQ1_0, TQ2_0, MXFP4, NVFP4
 *   + optional 2nd F32 global scale plane (kGgmlFlagHasGlobalScale, applied in FP32 epilogue)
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

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* K-quant (Q2_K, Q3_K) and I-quant (IQ3_XXS, IQ3_S, IQ4_XS) super-blocks      */
/*                                                                            */
/* All five formats store 256-element super-blocks. A wave32 lane owns 8      */
/* elements of every super-block; ggml_lane_decode8 / ggml_lane_load_x8 /     */
/* ggml_lane_store8 share one lane -> element map per format, so the dot,     */
/* multi-token matmul and embedding kernels decode through the same code.     */
/* -------------------------------------------------------------------------- */

/* Upstream GGUF type IDs (cinder::GgmlType) not already in hip_common.hip */
static constexpr uint32_t GGML_Q4_1    = 3u;
static constexpr uint32_t GGML_Q2_K    = 10u;
static constexpr uint32_t GGML_Q3_K    = 11u;
static constexpr uint32_t GGML_IQ2_XXS = 16u;
static constexpr uint32_t GGML_IQ2_XS  = 17u;
static constexpr uint32_t GGML_IQ3_XXS = 18u;
static constexpr uint32_t GGML_IQ1_S   = 19u;
static constexpr uint32_t GGML_IQ3_S   = 21u;
static constexpr uint32_t GGML_IQ2_S   = 22u;
static constexpr uint32_t GGML_IQ4_XS  = 23u;
static constexpr uint32_t GGML_IQ1_M   = 29u;
static constexpr uint32_t GGML_TQ1_0   = 34u;
static constexpr uint32_t GGML_TQ2_0   = 35u;
static constexpr uint32_t GGML_MXFP4   = 39u;

/* Upstream ggml E8M0 half-scale (0.5 * 2^(x - 127)) matching kvalues_nvfp4 (2 * E2M1). */
__device__ __forceinline__ float ggml_e8m0_to_fp32_half(uint8_t x)
{
	const uint32_t bits = (x < 2u) ? (0x00200000u << x)
				       : (static_cast<uint32_t>(x - 1u) << 23);
	return __uint_as_float(bits);
}

__device__ __forceinline__ float ggml_load_expert_gscale(const uint8_t *gs_buf,
							uint32_t       has_gs,
							uint64_t       gs_exp_stride,
							uint64_t       local_exp)
{
	if (has_gs == 0u)
		return 1.0f;
	const uint8_t *p = gs_buf + local_exp * gs_exp_stride;
	float          v = 1.0f;
	__builtin_memcpy(&v, p, sizeof(v));
	return v;
}


#include "hip/quant/ggml_decode_iq_tables_a.hip"
#include "hip/quant/ggml_decode_iq_tables_b.hip"
#include "hip/quant/ggml_decode_super.hip"

#endif /* CINDER_QUANT_GGML_HIP */
