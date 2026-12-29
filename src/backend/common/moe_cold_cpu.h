/*
 * Cinder: engine/moe_cold_cpu.h
 *
 * Format-agnostic host CPU evaluator for cold MoE experts routed outside the
 * GPU resident cache (ADR 0002 compliant: routes all dot products through
 * ModelStore::materialize_expert_slice() and QuantCpuOps).
 */
#ifndef CINDER_ENGINE_MOE_COLD_CPU_H
#define CINDER_ENGINE_MOE_COLD_CPU_H

#include "core/model_config.h"
#include "formats/model_store.h"
#include "backend/common/moe_expert_cache.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder
{

struct MoeColdLayerViews {
	const TensorView *gate_up = nullptr;      /* fused [d_model, 2*d_ff_exp, E] */
	const TensorView *gate = nullptr;         /* separate [d_model, d_ff_exp, E] */
	const TensorView *up = nullptr;           /* separate [d_model, d_ff_exp, E] */
	const TensorView *down = nullptr;         /* [d_ff_exp, d_model, E] */
	const TensorView *gate_up_bias = nullptr; /* optional [2*d_ff_exp, E] */
	const TensorView *gate_bias = nullptr;    /* optional [d_ff_exp, E] */
	const TensorView *up_bias = nullptr;      /* optional [d_ff_exp, E] */
	const TensorView *down_bias = nullptr;    /* optional [d_model, E] */
	const TensorView *situ_scale = nullptr;   /* optional Inkling 2 [E] */
	uint32_t d_ff_expert = 0u;
	bool fused_gate_up = false;
	bool is_inkling2 = false;
};

/*
 * Evaluate `n_entries` cold MoE (token, expert, weight) pairs on CPU and
 * accumulate (+=) weighted outputs into `out_acc[n_tokens, cfg.d_model]`.
 * Caller owns `out_acc` (must be pre-initialized / zeroed if starting fresh).
 */
int eval_moe_cold_cpu(const ModelStore &store, const ModelConfig &cfg,
                      const MoeColdLayerViews &views, const float *x_in, uint32_t n_tokens,
                      const MoeColdEntry *entries, size_t n_entries, float *out_acc,
                      std::vector<std::vector<uint8_t>> &plane_scratch,
                      std::vector<float> &act_scratch);

} /* namespace cinder */

#endif /* CINDER_ENGINE_MOE_COLD_CPU_H */
