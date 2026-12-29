/*
 * Cinder: engine/metal_quant_awq_gptq.h
 *
 * Metal handler for WeightFormat::AwqGptq (native zero-copy AutoAWQ gemm/gemv
 * and AutoGPTQ/GPTQModel 4-bit & 8-bit, symmetric & asymmetric, gptq & gptq_v2,
 * desc_act false & true): the MetalQuantOps vtable, its opaque pipeline state,
 * and the hooks MetalQuantRegistry uses to own them (-fno-objc-arc, manual
 * retain/release).
 *
 * Kernels: engine/kernels/quant_awq_gptq.metal (Metal 3.1 GEMV, 4-token scalar
 * GEMM, 32x64 MMA, MoE decode & grouped MoE MMA) and
 * engine/kernels/metal4_quant_awq_gptq.metal (Metal 4 MPP 64x64 dense & grouped MoE).
 */
#ifndef CINDER_ENGINE_METAL_QUANT_AWQ_GPTQ_H
#define CINDER_ENGINE_METAL_QUANT_AWQ_GPTQ_H

#include "backend/metal/quant/metal_quant_ops.h"

namespace cinder
{

/* Static vtable of the AwqGptq handler; `state` is from metal_awq_gptq_state_create(). */
const MetalQuantOps &metal_awq_gptq_quant_ops();

/* Allocates the handler's pipeline state (no GPU objects until init_pipelines()). */
void *metal_awq_gptq_state_create();

/* Frees a state from metal_awq_gptq_state_create(); release_pipelines() must run first. */
void metal_awq_gptq_state_destroy(void *state);

} /* namespace cinder */

#endif /* CINDER_ENGINE_METAL_QUANT_AWQ_GPTQ_H */
