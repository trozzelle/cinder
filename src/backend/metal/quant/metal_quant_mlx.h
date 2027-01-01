/*
 * Cinder: backend/metal/quant/metal_quant_mlx.h
 *
 * Metal 3.1 / Metal 4 handler for WeightFormat::MlxAffine (zero-copy 3-plane),
 * owned by MetalQuantRegistry (-fno-objc-arc, explicit manual retain/release).
 */
#ifndef CINDER_BACKEND_METAL_QUANT_METAL_QUANT_MLX_H
#define CINDER_BACKEND_METAL_QUANT_METAL_QUANT_MLX_H

#include "backend/metal/quant/metal_quant_ops.h"

namespace cinder
{

/* Static vtable of the MlxAffine handler; `state` is from mlx_metal_state_create(). */
const MetalQuantOps &mlx_metal_ops();

/* Allocates the handler's pipeline state (no GPU objects until init_pipelines()). */
void *mlx_metal_state_create();

/* Frees a state from mlx_metal_state_create(); release_pipelines() must have run first. */
void mlx_metal_state_destroy(void *state);

} /* namespace cinder */

#endif /* CINDER_BACKEND_METAL_QUANT_METAL_QUANT_MLX_H */
