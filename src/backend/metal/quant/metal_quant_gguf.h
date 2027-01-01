/*
 * Cinder: backend/metal/quant/metal_quant_gguf.h
 *
 * Metal 3.1 / Metal 4 handler for WeightFormat::GgmlBlock (1-2 planes,
 * 26 GGML block types), owned by MetalQuantRegistry (-fno-objc-arc,
 * explicit manual retain/release).
 */
#ifndef CINDER_BACKEND_METAL_QUANT_METAL_QUANT_GGUF_H
#define CINDER_BACKEND_METAL_QUANT_METAL_QUANT_GGUF_H

#include "backend/metal/quant/metal_quant_ops.h"

namespace cinder
{

/* Static vtable of the GgmlBlock handler; `state` is from ggml_metal_state_create(). */
const MetalQuantOps &ggml_metal_ops();

/* Allocates the handler's pipeline state (no GPU objects until init_pipelines()). */
void *ggml_metal_state_create();

/* Frees a state from ggml_metal_state_create(); release_pipelines() must have run first. */
void ggml_metal_state_destroy(void *state);

} /* namespace cinder */

#endif /* CINDER_BACKEND_METAL_QUANT_METAL_QUANT_GGUF_H */
