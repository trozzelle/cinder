/*
 * Cinder CLI: src/cli/device_pool/internal/device_pool_internal.h
 *
 * Private implementation declarations shared across DevicePoolManager compilation
 * units under src/cli/device_pool/. Never include outside src/cli/.
 */
#ifndef CINDER_CLI_DEVICE_POOL_INTERNAL_DEVICE_POOL_INTERNAL_H
#define CINDER_CLI_DEVICE_POOL_INTERNAL_DEVICE_POOL_INTERNAL_H

#include "cli/cinder_device_pool.h"
#include "cli/cinder_router_config.h"
#include "core/engine_options.h"
#include "fit/calibration.h"
#include "fit/model_fit.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <sys/types.h>
#include <vector>
#include "core/kv_types.h"
#include "core/model_config.h"

namespace cinder::cli
{

struct DevicePoolManager::Slot {
	RouterModelConfig cfg;
	SlotState state = SlotState::Unloaded;
	bool removed = false;    /* dropped from the config; stopped once idle, then erased */
	uint64_t gen = 0u;       /* fresh next_lease_gen_ per child change; guards stale leases */
	uint64_t child_gen = 0u; /* stable for one Ready->Unloading child lifetime */
	uint32_t active = 0u;    /* live leases (a loading slot counts its requester) */
	uint32_t observers = 0u; /* read-only telemetry leases on child_gen */
	int64_t last_used_ms = 0;
	std::optional<int64_t>
		keep_alive_override_ms; /* per-request keep_alive; reset when the child goes away */
	uint64_t metal_reserved = 0u;
	uint64_t hip_reserved = 0u;
	uint16_t port = 0u;
	pid_t pid = 0;
	std::string token;
	FitPlan plan;
	bool plan_valid = false;
	ModelFootprint footprint;
	uint64_t base_model_weight_bytes =
		0u; /* pre-LoRA checkpoint weight bytes for calibration key */
	std::string resolved_weights;
	uint64_t inspected_pinned_metal = 0u;
	uint64_t inspected_pinned_hip = 0u;
	bool spec_draft_sized = false;
	bool spec_draft_kv_paged = false;
	uint64_t spec_draft_fixed_bytes = 0u;
	uint64_t spec_draft_kv_bytes = 0u;
	uint32_t spec_verify_rows = 0u;
	bool footprint_valid = false;
	bool inspecting = false;
	uint64_t footprint_epoch = 0u; /* bumped when the config makes a cached footprint stale */
	bool has_load_failure = false;
	uint64_t load_failed_gen = 0u;
	std::string last_error;
};

struct DevicePoolManager::Victim {
	Slot *slot = nullptr;
	pid_t pid = 0;
};

/* A pinned model's memory: live (already resident) or planned while pins are validated. */
struct DevicePoolManager::PinReservation {
	std::string id;
	uint64_t metal = 0u;
	uint64_t hip = 0u;
};

namespace device_pool_internal
{

inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

inline uint64_t sat_sub(uint64_t a, uint64_t b)
{
	return a > b ? a - b : 0u;
}

int64_t steady_now_ms();
std::string hex_encode(const unsigned char *data, size_t n);
std::string random_hex_token(size_t nbytes);
uint64_t fnv1a64(const std::string &s);
std::string fmt_double(double v, const char *spec);
const char *device_names(bool metal, bool hip);

struct RouterEffectiveExtraOverrides {
	bool has_target = false;
	GpuChoice target_gpu = GpuChoice::Metal;
	bool has_draft = false;
	GpuChoice draft_gpu = GpuChoice::Hip;
	uint32_t prefill_chunk = 0u;          /* 0 = auto/default; >0 = explicit fixed chunk */
	uint32_t prefill_chunk_auto_cap = 0u; /* >0 = upper-bound cap on auto chunk (auto:<N>) */
	bool has_draft_tokens = false;
	uint32_t draft_tokens = 4u;
	MatmulPath matmul_path = MatmulPath::Auto;
	RecurrentStateFormat state_format = RecurrentStateFormat::Fp32;
	bool prompt_copy = true;
	bool hybrid_agree_set = false;
};

RouterEffectiveExtraOverrides resolve_router_extra_overrides(const RouterModelConfig &m);

int apply_loras_footprint(const std::vector<std::string> &loras, ModelFootprint &fp,
                          std::string *err);
int apply_router_mmproj_footprint(const std::string &mmproj_path, ModelFootprint &fp,
                                  std::string *err);
int inspect_router_drafter(const RouterModelConfig &m, KvCacheType kv_k, KvCacheType kv_v,
                           bool require_on_disk, bool &out_sized, uint64_t &out_bytes,
                           uint64_t &out_kv_bytes, bool &out_kv_paged, std::string *err,
                           uint32_t *out_verify_rows = nullptr);
void apply_router_state_format(const RouterModelConfig &m, ModelFootprint &fp);

struct RouterCalibratedFitHints {
	float hip_split_ratio = 0.0f;
	FitCalibrationHint fit_hint{};
	bool has_profile = false;
	CalibrationProfile profile{};
	CalibrationMatchResult match{};
};

RouterCalibratedFitHints resolve_router_calibrated_hints(const RouterConfig &cfg,
                                                         const HardwareProfile &hw);

FitPlan plan_router_model_fit(const ModelFootprint &fp, const HardwareProfile &hw,
                              const FitRequest &req, const std::string &model_path,
                              uint64_t base_model_weight_bytes,
                              const CalibrationProfile *cal_profile,
                              const CalibrationMatchResult *cal_match,
                              uint32_t prefill_chunk_auto_cap = 0u);

FitRequest make_fit_request(const RouterModelConfig &m, const ModelFootprint &fp,
                            AutoPolicy router_policy, uint64_t locked_metal, uint64_t locked_hip,
                            bool spec_draft_sized = false, uint64_t spec_draft_fixed_bytes = 0u,
                            uint64_t spec_draft_kv_bytes = 0u,
                            float calibrated_hip_split_ratio = 0.0f,
                            const FitCalibrationHint &cal_hint = FitCalibrationHint{},
                            bool router_auto_disagg = false, uint32_t spec_verify_rows = 0u,
                            bool spec_draft_kv_paged = false);

std::vector<const RouterModelConfig *> pinned_in_plan_order(const RouterConfig &cfg);

} /* namespace device_pool_internal */
} /* namespace cinder::cli */

#endif /* CINDER_CLI_DEVICE_POOL_INTERNAL_DEVICE_POOL_INTERNAL_H */
