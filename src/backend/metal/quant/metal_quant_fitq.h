/*
 * Cinder: engine/metal_quant_fitq.h
 *
 * Metal handler for WeightFormat::Fitq (native zero-copy 2-4 plane FITQ v1.0:
 * packed t2..t6, plain8, int8row, packedrow, uniform and mixed-code MoE):
 * the MetalQuantOps vtable, its opaque pipeline + scratch state, and lifecycle
 * hooks owned by MetalQuantRegistry (-fno-objc-arc, manual retain/release).
 */
#ifndef CINDER_ENGINE_METAL_QUANT_FITQ_H
#define CINDER_ENGINE_METAL_QUANT_FITQ_H

#include "backend/metal/quant/metal_quant_ops.h"

namespace cinder {

const MetalQuantOps &metal_fitq_quant_ops();

void *metal_fitq_state_create();
void  metal_fitq_state_destroy(void *state);

} /* namespace cinder */

#endif /* CINDER_ENGINE_METAL_QUANT_FITQ_H */
