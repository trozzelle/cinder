/*
 * Cinder: engine/hip_quant_exl3.h
 *
 * HIP handler for WeightFormat::Exl3 (native zero-copy 3-plane ExLlamaV3 trellis + Hadamard
 * weights): the resolved-kernel table (Exl3HipState) and the HipQuantOps vtable that
 * HipQuantRegistry registers as a built-in format. The six kernels live in
 * engine/kernels/quant_exl3.hip (build/engine/r9700_ops.hsaco).
 */
#ifndef CINDER_ENGINE_HIP_QUANT_EXL3_H
#define CINDER_ENGINE_HIP_QUANT_EXL3_H

#include "hip_quant_ops.h"

namespace cinder {

/* Kernel handles resolved from the HSACO by load_functions (all six or none). */
struct Exl3HipState {
	hipFunction_t fn_gemv                  = nullptr; /* matmul_exl3_gemv */
	hipFunction_t fn_wmma                  = nullptr; /* matmul_exl3_wmma */
	hipFunction_t fn_moe_gu                = nullptr; /* moe_gate_up_swiglu_exl3 */
	hipFunction_t fn_moe_down              = nullptr; /* moe_down_weighted_reduce_exl3 */
	hipFunction_t fn_moe_grouped_gu_wmma   = nullptr; /* moe_grouped_gate_up_swiglu_exl3_wmma */
	hipFunction_t fn_moe_grouped_down_wmma = nullptr; /* moe_grouped_down_exl3_wmma */
};

/* Vtable for WeightFormat::Exl3; its `state` is an Exl3HipState. */
const HipQuantOps &exl3_hip_ops();

} /* namespace cinder */

#endif /* CINDER_ENGINE_HIP_QUANT_EXL3_H */
