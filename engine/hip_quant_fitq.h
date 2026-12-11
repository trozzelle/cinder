/*
 * Cinder: engine/hip_quant_fitq.h
 *
 * HIP handler for WeightFormat::Fitq (native zero-copy 2-4 plane FITQ v1.0:
 * packed t2..t6, plain8, int8row, packedrow, uniform and mixed-code MoE):
 * the resolved-kernel table + fixed pointer-invariant bounded device scratch
 * state (FitqHipState) and the HipQuantOps vtable registered as a built-in
 * format by HipQuantRegistry. Kernels live in engine/kernels/quant_fitq.hip
 * (build/engine/r9700_ops.hsaco).
 */
#ifndef CINDER_ENGINE_HIP_QUANT_FITQ_H
#define CINDER_ENGINE_HIP_QUANT_FITQ_H

#include "hip_quant_ops.h"

#include <cstddef>

namespace cinder {

/* Kernel handles resolved from the HSACO by load_functions: the 17 base kernels (all or none), plus the
 * optional INT8-activation `_a8` group (--fast-prefill; all 4 or none, absent on an older HSACO) and
 * fixed pointer-invariant bounded device scratch allocated lazily on first
 * prepare_format(WeightFormat::Fitq) during load_model(), keeping 0 bytes VRAM
 * for non-FITQ models while ensuring HIP Graph decode capture and replay never
 * allocate or free GPU memory. */
struct FitqHipState {
	hipFunction_t fn_rotate_in              = nullptr; /* fitq_rotate_in */
	hipFunction_t fn_rotate_out             = nullptr; /* fitq_rotate_out */
	hipFunction_t fn_embed_int8row          = nullptr; /* embed_lookup_fitq_int8row */
	hipFunction_t fn_embed_packedrow        = nullptr; /* embed_lookup_fitq_packedrow */
	hipFunction_t fn_gemv                   = nullptr; /* matmul_fitq_gemv */
	hipFunction_t fn_wmma                   = nullptr; /* matmul_fitq_wmma */
	hipFunction_t fn_rotate_in_moe          = nullptr; /* fitq_rotate_in_moe */
	hipFunction_t fn_moe_gu_gemv            = nullptr; /* moe_gate_up_gemv_fitq */
	hipFunction_t fn_moe_gu                 = nullptr; /* moe_gate_up_swiglu_fitq */
	hipFunction_t fn_moe_down_gemv          = nullptr; /* moe_down_gemv_fitq */
	hipFunction_t fn_moe_down               = nullptr; /* moe_down_weighted_reduce_fitq */
	hipFunction_t fn_rotate_in_grouped      = nullptr; /* fitq_rotate_in_grouped */
	hipFunction_t fn_moe_grouped_gu_wmma    = nullptr; /* moe_grouped_gate_up_fitq_wmma */
	hipFunction_t fn_moe_grouped_gu_epilogue = nullptr; /* moe_grouped_gate_up_swiglu_epilogue_fitq */
	hipFunction_t fn_moe_grouped_down_wmma  = nullptr; /* moe_grouped_down_fitq_wmma */
	hipFunction_t fn_moe_grouped_down_acc_i32 = nullptr; /* moe_grouped_down_fitq_wmma_acc_i32 */
	hipFunction_t fn_rotate_out_grouped     = nullptr; /* fitq_rotate_out_grouped */

	/* Optional per-32 INT8-activation (lossy) variants, selected only when HipQuantLaunchCtx::fast_prefill. */
	hipFunction_t fn_wmma_a8                      = nullptr; /* matmul_fitq_wmma_a8 */
	hipFunction_t fn_moe_grouped_gu_wmma_a8       = nullptr; /* moe_grouped_gate_up_fitq_wmma_a8 */
	hipFunction_t fn_moe_grouped_down_wmma_a8     = nullptr; /* moe_grouped_down_fitq_wmma_a8 */
	hipFunction_t fn_moe_grouped_down_acc_i32_a8  = nullptr; /* moe_grouped_down_fitq_wmma_acc_i32_a8 */

	HipQuantDeviceOps dev_ops{};
	bool              has_dev_ops   = false;
	void             *scratch_dev   = nullptr;
	size_t            scratch_bytes = 0u;
};

/* Vtable for WeightFormat::Fitq; its `state` is a FitqHipState. */
const HipQuantOps &hip_fitq_quant_ops();

} /* namespace cinder */

#endif /* CINDER_ENGINE_HIP_QUANT_FITQ_H */
