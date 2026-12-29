/*
 * Cinder: engine/backend_hip.h
 *
 * Testable HIP weight-slice metadata derivation helpers exposed by engine/backend_hip.cpp.
 */
#ifndef CINDER_ENGINE_BACKEND_HIP_H
#define CINDER_ENGINE_BACKEND_HIP_H

#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"

#include <cstdint>

namespace cinder
{

/*
 * Validate `tv` and empty expert slice `[exp_start, exp_end)` (`exp_start == exp_end <= tv.dims[2]`)
 * against `quant_registry` and derive zero-allocation `HipExpertWeight` metadata (including
 * per-plane `expert_stride`). Returns 0 on success, -EINVAL on invalid tensor/interval/stride, or
 * the quant-registry validation error.
 */
int derive_hip_empty_expert_slice(const HipQuantRegistry &quant_registry, const TensorView &tv,
                                  uint32_t exp_start, uint32_t exp_end, HipExpertWeight &out);

/* Convenience overload using the default built-in HipQuantRegistry handlers. */
int derive_hip_empty_expert_slice(const TensorView &tv, uint32_t exp_start, uint32_t exp_end,
                                  HipExpertWeight &out);

} /* namespace cinder */

#endif /* CINDER_ENGINE_BACKEND_HIP_H */
