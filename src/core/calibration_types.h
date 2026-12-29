/*
 * Cinder: engine/calibration_types.h
 *
 * Pure zero-GPU calibration override descriptors embedded in EngineOptions
 * without pulling in calibration JSON I/O or model-fit solvers.
 */
#ifndef CINDER_ENGINE_CALIBRATION_TYPES_H
#define CINDER_ENGINE_CALIBRATION_TYPES_H

#include "core/model_config.h"

#include <array>
#include <cstdint>
#include <string>

namespace cinder
{

inline constexpr uint32_t kCalHoldCostsLen = 16u;

/* Explicit-flag bitset recorded by CLI / router so explicit user flags always override calibration. */
struct CalibrationExplicitFlags {
	bool cli_parsed =
		false; /* true once cli::finalize_engine_options() populated these flags */
	bool matmul_path_set = false;
	bool force_staged_set = false;
	bool pd_min_prompt_tokens_set = false;
	bool split_layer_set = false;
	bool expert_ratio_set = false;
	bool prefill_chunk_set = false;
	bool draft_hybrid_agree_set = false;
};

/* Resolved overrides attached to EngineOptions after hardware/model matching. */
struct CalibratedEngineOverrides {
	bool active = false;
	bool metal_active = false;
	bool hip_active = false;
	uint32_t metal_prefill_chunk_dense = 0u;
	uint32_t metal_prefill_chunk_moe = 0u;
	uint32_t hip_prefill_chunk_dense = 0u;
	uint32_t hip_prefill_chunk_moe = 0u;
	float hip_split_ratio = 0.0f;
	bool has_pd_min_prompt_tokens = false;
	uint32_t pd_min_prompt_tokens = 0u;
	bool has_prefer_staged_tb5 = false;
	bool prefer_staged_tb5 = false;
	bool has_matmul_path = false;
	std::string matmul_path; /* "auto" | "wmma" | "mpp" */
	uint32_t max_spec_concurrency = 0u;
	std::array<float, kCalHoldCostsLen> hold_costs_ms{};
	FitCalibrationHint fit_hint{};
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_CALIBRATION_TYPES_H */
