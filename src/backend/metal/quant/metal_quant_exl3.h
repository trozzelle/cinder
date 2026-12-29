/*
 * Cinder: engine/metal_quant_exl3.h
 *
 * Metal handler for WeightFormat::Exl3 (native ExLlamaV3 trellis + Hadamard, 3 planes:
 * [0] I16 OpaqueBlob trellis, [1] suh InputVec, [2] svh OutputVec / Tiled2D(128, 1)):
 * the MetalQuantOps vtable, its opaque pipeline state, and the hooks MetalQuantRegistry
 * uses to own them (-fno-objc-arc, explicit manual retain/release).
 *
 * Kernels: engine/kernels/quant_exl3.metal (Metal 3.1 GEMV, 32 x 128 MMA, MoE) and
 * engine/kernels/metal4_quant_exl3.metal (Metal 4 MPP 64 x 128, optional).
 */
#ifndef CINDER_ENGINE_METAL_QUANT_EXL3_H
#define CINDER_ENGINE_METAL_QUANT_EXL3_H

#include "backend/metal/quant/metal_quant_ops.h"

namespace cinder {

/* Static vtable of the EXL3 handler; `state` is the pointer from exl3_metal_state_create(). */
const MetalQuantOps &exl3_metal_ops();

/* Allocates the handler's pipeline state (no GPU objects until init_pipelines()). */
void *exl3_metal_state_create();

/* Frees a state from exl3_metal_state_create(); release_pipelines() must have run first. */
void exl3_metal_state_destroy(void *state);

} /* namespace cinder */

#endif /* CINDER_ENGINE_METAL_QUANT_EXL3_H */
