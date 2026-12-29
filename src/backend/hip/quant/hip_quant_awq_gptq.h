/*
 * Cinder: engine/hip_quant_awq_gptq.h
 *
 * HIP handler for WeightFormat::AwqGptq (native zero-copy 2-4 plane AutoAWQ gemm/gemv
 * and AutoGPTQ/GPTQModel 4/8-bit, symmetric/asymmetric, gptq/gptq_v2, desc_act
 * false/true weights): the resolved-kernel table (AwqGptqHipState) and the
 * HipQuantOps vtable registered as a built-in format by HipQuantRegistry.
 * Kernels live in engine/kernels/quant_awq_gptq.hip (build/engine/r9700_ops.hsaco).
 */
#ifndef CINDER_ENGINE_HIP_QUANT_AWQ_GPTQ_H
#define CINDER_ENGINE_HIP_QUANT_AWQ_GPTQ_H

#include "backend/hip/quant/hip_quant_ops.h"

namespace cinder
{

/* Kernel handles resolved from the HSACO by load_functions (all 6 or none). */
struct AwqGptqHipState {
	hipFunction_t fn_gemv = nullptr;     /* matmul_awq_gptq_gemv */
	hipFunction_t fn_wmma = nullptr;     /* matmul_awq_gptq_wmma */
	hipFunction_t fn_moe_gu = nullptr;   /* moe_gate_up_swiglu_awq_gptq */
	hipFunction_t fn_moe_down = nullptr; /* moe_down_weighted_reduce_awq_gptq */
	hipFunction_t fn_moe_grouped_gu_wmma =
		nullptr; /* moe_grouped_gate_up_swiglu_awq_gptq_wmma */
	hipFunction_t fn_moe_grouped_down_wmma = nullptr; /* moe_grouped_down_awq_gptq_wmma */
};

/* Vtable for WeightFormat::AwqGptq; its `state` is an AwqGptqHipState. */
const HipQuantOps &hip_awq_gptq_quant_ops();

} /* namespace cinder */

#endif /* CINDER_ENGINE_HIP_QUANT_AWQ_GPTQ_H */
