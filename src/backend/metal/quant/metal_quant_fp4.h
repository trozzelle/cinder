/*
 * Cinder: engine/metal_quant_fp4.h
 *
 * Metal handler for WeightFormat::Fp4 (native zero-copy NVFP4 block-16 F8E4M3
 * + optional F32 weight_scale_2 / input_scale, and OCP MXFP4 block-32 U8 E8M0):
 * the MetalQuantOps vtable, its opaque pipeline state, and the hooks
 * MetalQuantRegistry uses to own them (-fno-objc-arc, manual retain/release).
 *
 * Kernels: engine/kernels/quant_fp4.metal (Metal 3.1 GEMV, 4-token scalar GEMM,
 * 32x64 MMA, MoE decode & grouped MoE MMA) and
 * engine/kernels/metal4_quant_fp4.metal (Metal 4 MPP 64x64 dense & grouped MoE).
 */
#ifndef CINDER_ENGINE_METAL_QUANT_FP4_H
#define CINDER_ENGINE_METAL_QUANT_FP4_H

#include "backend/metal/quant/metal_quant_ops.h"

namespace cinder {

/* Static vtable of the FP4 handler; `state` is the pointer from metal_fp4_state_create(). */
const MetalQuantOps &metal_fp4_quant_ops();

/* Allocates the handler's pipeline state (no GPU objects until init_pipelines()). */
void *metal_fp4_state_create();

/* Frees a state from metal_fp4_state_create(); release_pipelines() must have run first. */
void metal_fp4_state_destroy(void *state);

} /* namespace cinder */

#endif /* CINDER_ENGINE_METAL_QUANT_FP4_H */
