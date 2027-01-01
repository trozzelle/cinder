/*
 * Cinder: backend/metal/quant/metal_quant_fp8.h
 *
 * Metal 3.1 / Metal 4 handler for WeightFormat::Fp8Block2D (zero-copy
 * 2-plane FP8), owned by MetalQuantRegistry (-fno-objc-arc, explicit
 * manual retain/release).
 */
#ifndef CINDER_BACKEND_METAL_QUANT_METAL_QUANT_FP8_H
#define CINDER_BACKEND_METAL_QUANT_METAL_QUANT_FP8_H

#include "backend/metal/quant/metal_quant_ops.h"

namespace cinder
{

/* Static vtable of the Fp8Block2D handler; `state` is from fp8_metal_state_create(). */
const MetalQuantOps &fp8_metal_ops();

/* Allocates the handler's pipeline state (no GPU objects until init_pipelines()). */
void *fp8_metal_state_create();

/* Frees a state from fp8_metal_state_create(); release_pipelines() must have run first. */
void fp8_metal_state_destroy(void *state);

} /* namespace cinder */

#endif /* CINDER_BACKEND_METAL_QUANT_METAL_QUANT_FP8_H */
