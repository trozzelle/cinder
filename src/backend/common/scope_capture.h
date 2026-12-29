/*
 * Cinder Scope: engine/scope_capture.h
 *
 * Shared zero-GPU capture-buffer sizing and row recording for Transformer and
 * Inkling 2 backends (writes/shares, lens snapshots, and MoE routing).
 */
#ifndef CINDER_ENGINE_SCOPE_CAPTURE_H
#define CINDER_ENGINE_SCOPE_CAPTURE_H

#include "core/model_config.h"
#include "core/scope_types.h"

#include <cstdint>

namespace cinder::scope
{

struct CaptureGeometry {
	uint32_t n_steps = 0u;
	uint32_t write_k = 1u;
	uint32_t read_k = 0u;
	uint32_t n_moe_layers = 0u;
	uint32_t expert_k = 0u;
	uint32_t d_model = 0u;
	uint32_t residual_dim = 0u;
};

CaptureGeometry transformer_capture_geometry(const ModelConfig &cfg);
CaptureGeometry inkling2_capture_geometry(const ModelConfig &cfg, uint32_t n_visits,
                                          uint32_t read_k);

void prepare_capture(const CaptureGeometry &geom, const ScopePlan &plan, ScopeStepCapture &cap);

void record_writes_and_lens_row(uint32_t step_idx, uint32_t d_model, uint32_t hc_mult,
                                bool reset_delta_from_zero, const float *h_before,
                                const float *h_after, const ScopePlan &plan, ScopeStepCapture &cap);

void record_routing(uint32_t moe_slot, uint32_t expert_k, const uint32_t *exp_ids,
                    const float *exp_weights, ScopeStepCapture &cap);

void record_routing(uint32_t moe_slot, uint32_t expert_k, const int32_t *exp_ids,
                    const float *exp_weights, ScopeStepCapture &cap);

} /* namespace cinder::scope */

#endif /* CINDER_ENGINE_SCOPE_CAPTURE_H */
