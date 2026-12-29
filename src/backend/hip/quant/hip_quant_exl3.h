/*
 * Cinder: engine/hip_quant_exl3.h
 *
 * HIP handler for WeightFormat::Exl3 (native zero-copy 3-plane ExLlamaV3 trellis + Hadamard
 * weights): the resolved-kernel table (Exl3HipState) and the HipQuantOps vtable that
 * HipQuantRegistry registers as a built-in format. The kernels live in
 * engine/kernels/quant_exl3.hip (build/engine/r9700_ops.hsaco).
 */
#ifndef CINDER_ENGINE_HIP_QUANT_EXL3_H
#define CINDER_ENGINE_HIP_QUANT_EXL3_H

#include "backend/hip/quant/hip_quant_ops.h"

#include <cstddef>
#include <cstdint>

namespace cinder {

/* Hot production (halves, codebook) kernel specializations resolved alongside the generic fallback:
 *   0 = h8_mcg  (4.00 bpw mcg)
 *   1 = h6_mcg  (3.00 bpw mcg)
 *   2 = h5_mul1 (2.50 bpw mul1)
 *   3 = h4_mcg  (2.00 bpw mcg)
 *   4 = h12_mcg (6.00 bpw mcg; head_bits=6 lm_head) */
constexpr uint32_t kExl3HipHotCombos = 5u;

struct Exl3HipSpecKernels {
	hipFunction_t fn_gemv             = nullptr; /* matmul_exl3_gemv_<tag> */
	hipFunction_t fn_gemv_splitk      = nullptr; /* matmul_exl3_gemv_splitk_<tag> */
	hipFunction_t fn_wmma             = nullptr; /* matmul_exl3_wmma_<tag> */
	hipFunction_t fn_moe_gu           = nullptr; /* moe_gate_up_swiglu_exl3_<tag> */
	hipFunction_t fn_moe_gu_partial   = nullptr; /* moe_gate_up_exl3_partial_<tag> */
	hipFunction_t fn_moe_down_partial = nullptr; /* moe_down_exl3_partial_<tag> */
	hipFunction_t fn_gate_up_swiglu   = nullptr; /* matmul_exl3_gate_up_swiglu_<tag> */
	hipFunction_t fn_gate_up_splitk   = nullptr; /* matmul_exl3_gate_up_splitk_<tag> */
};

/* Kernel handles resolved from the HSACO/CUBIN by load_functions (base + hot combos + fused gate+up,
 * plus optional-on-CUDA INT8-activation `_a8` group for --fast-prefill), plus bounded pre-allocated
 * device scratch for deterministic Split-K GEMV, MoE, and fused gate+up passes. */
struct Exl3HipState {
	hipFunction_t fn_gemv                  = nullptr; /* matmul_exl3_gemv */
	hipFunction_t fn_wmma                  = nullptr; /* matmul_exl3_wmma */
	hipFunction_t fn_moe_gu                = nullptr; /* moe_gate_up_swiglu_exl3 */
	hipFunction_t fn_moe_down              = nullptr; /* moe_down_weighted_reduce_exl3 */
	hipFunction_t fn_moe_grouped_gu_wmma   = nullptr; /* moe_grouped_gate_up_swiglu_exl3_wmma */
	hipFunction_t fn_moe_grouped_down_wmma = nullptr; /* moe_grouped_down_exl3_wmma */
	hipFunction_t fn_moe_grouped_down_acc_i32 = nullptr; /* moe_grouped_down_exl3_wmma_acc_i32 */
	hipFunction_t fn_gemv_splitk           = nullptr; /* matmul_exl3_gemv_splitk */
	hipFunction_t fn_splitk_reduce         = nullptr; /* matmul_exl3_splitk_reduce */
	hipFunction_t fn_moe_gu_partial        = nullptr; /* moe_gate_up_exl3_partial */
	hipFunction_t fn_moe_gu_reduce         = nullptr; /* moe_gate_up_exl3_reduce_swiglu */
	hipFunction_t fn_moe_down_partial      = nullptr; /* moe_down_exl3_partial */
	hipFunction_t fn_moe_down_reduce       = nullptr; /* moe_down_exl3_reduce */
	hipFunction_t fn_gate_up_swiglu        = nullptr; /* matmul_exl3_gate_up_swiglu */
	hipFunction_t fn_gate_up_splitk        = nullptr; /* matmul_exl3_gate_up_splitk */
	hipFunction_t fn_gate_up_reduce        = nullptr; /* matmul_exl3_gate_up_reduce_swiglu */

	/* Per-32 INT8-activation group (lossy), selected only for --fast-prefill forwards of >= fast_prefill_min_tokens rows. */
	hipFunction_t fn_wmma_a8                     = nullptr; /* matmul_exl3_wmma_a8 */
	hipFunction_t fn_moe_grouped_gu_wmma_a8      = nullptr; /* moe_grouped_gate_up_swiglu_exl3_wmma_a8 */
	hipFunction_t fn_moe_grouped_down_wmma_a8    = nullptr; /* moe_grouped_down_exl3_wmma_a8 */

	Exl3HipSpecKernels spec[kExl3HipHotCombos] = {};

	void  *scratch_dev   = nullptr; /* optional bounded FP32 scratch via HipQuantDeviceOps */
	size_t scratch_bytes = 0u;
};

/* Vtable for WeightFormat::Exl3; its `state` is an Exl3HipState. */
const HipQuantOps &exl3_hip_ops();

} /* namespace cinder */

#endif /* CINDER_ENGINE_HIP_QUANT_EXL3_H */
