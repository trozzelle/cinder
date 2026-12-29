/*
 * Cinder: engine/hip_quant_fp4.h
 *
 * HIP handler for WeightFormat::Fp4 (native zero-copy 2-4 plane NVFP4 block-16
 * and OCP MXFP4 block-32 weights): the resolved-kernel table (Fp4HipState) and
 * the HipQuantOps vtable registered as a built-in format by HipQuantRegistry.
 * Kernels live in engine/kernels/quant_fp4.hip (build/engine/r9700_ops.hsaco).
 */
#ifndef CINDER_ENGINE_HIP_QUANT_FP4_H
#define CINDER_ENGINE_HIP_QUANT_FP4_H

#include "backend/hip/quant/hip_quant_ops.h"

namespace cinder {

/* Kernel handles resolved from the HSACO by load_functions (all 8 or none). */
struct Fp4HipState {
	hipFunction_t fn_embed = nullptr;                 /* embed_lookup_fp4 */
	hipFunction_t fn_gemv                  = nullptr; /* matmul_fp4_gemv */
	hipFunction_t fn_wmma                  = nullptr; /* matmul_fp4_wmma */
	hipFunction_t fn_moe_gu                = nullptr; /* moe_gate_up_swiglu_fp4 */
	hipFunction_t fn_moe_down              = nullptr; /* moe_down_weighted_reduce_fp4 */
	hipFunction_t fn_moe_grouped_gu_wmma   = nullptr; /* moe_grouped_gate_up_swiglu_fp4_wmma */
	hipFunction_t fn_moe_grouped_down_wmma = nullptr; /* moe_grouped_down_fp4_wmma */
	hipFunction_t fn_matmul_blocks         = nullptr; /* matmul_fp4_blocks */
};

/* Vtable for WeightFormat::Fp4; its `state` is an Fp4HipState. */
const HipQuantOps &hip_fp4_quant_ops();

} /* namespace cinder */

#endif /* CINDER_ENGINE_HIP_QUANT_FP4_H */
