/*
 * Cinder CLI: src/cli/device_pool/device_pool_fit.cpp
 *
 * Extra-arg option resolution, calibrated fit hints, placement planning, and small utilities.
 */
#include "cli/device_pool/internal/device_pool_internal.h"
#include "cli/cinder_router_config.h"
#include "core/engine_options.h"
#include "fit/calibration.h"
#include "fit/model_fit.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/types.h>
#include <unistd.h>
#include <utility>
#include <vector>
#include "core/kv_types.h"
#include "core/model_config.h"

namespace cinder::cli::device_pool_internal
{

namespace
{

void parse_extra_args_via_schema(const std::vector<std::string> &extra_args, EngineOptions &opts,
                                 EngineCliState &state)
{
	std::string err;
	(void)parse_bound_engine_args_with_arity(extra_args, opts, &state, err,
	                                         /*stop_on_error=*/false);
}

void parse_router_kv_pool_options(const RouterModelConfig &m, uint32_t &out_kv_pool_tokens,
                                  bool &out_kv_pool_grow)
{
	EngineOptions opts{};
	opts.kv_pool_tokens = 0u;
	opts.kv_pool_grow = m.kv_pool_grow.value_or(true);
	EngineCliState state{};
	parse_extra_args_via_schema(m.extra_args, opts, state);
	out_kv_pool_tokens = opts.kv_pool_tokens;
	out_kv_pool_grow = opts.kv_pool_grow;
}

} /* namespace */

int64_t steady_now_ms()
{
	return std::chrono::duration_cast<std::chrono::milliseconds>(
		       std::chrono::steady_clock::now().time_since_epoch())
	        .count();
}

std::string hex_encode(const unsigned char *data, size_t n)
{
	static const char *kHex = "0123456789abcdef";
	std::string out;
	out.reserve(n * 2u);
	for (size_t i = 0u; i < n; ++i) {
		out.push_back(kHex[data[i] >> 4]);
		out.push_back(kHex[data[i] & 0x0Fu]);
	}
	return out;
}

/* nbytes of OS randomness as hex (per-child bearer tokens). */
std::string random_hex_token(size_t nbytes)
{
	std::vector<unsigned char> buf(nbytes, 0u);
	bool filled = false;
	const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
	if (fd >= 0) {
		size_t got = 0u;
		while (got < nbytes) {
			const ssize_t n = ::read(fd, buf.data() + got, nbytes - got);
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0)
				break;
			got += static_cast<size_t>(n);
		}
		::close(fd);
		filled = got == nbytes;
	}
	if (!filled)
		::arc4random_buf(buf.data(), nbytes);
	return hex_encode(buf.data(), buf.size());
}

uint64_t fnv1a64(const std::string &s)
{
	uint64_t h = 1469598103934665603ull;
	for (unsigned char c : s) {
		h ^= c;
		h *= 1099511628211ull;
	}
	return h;
}

std::string fmt_double(double v, const char *spec)
{
	char buf[48];
	std::snprintf(buf, sizeof(buf), spec, v);
	return buf;
}

const char *device_names(bool metal, bool hip)
{
	return metal && hip ? "metal+hip" : (metal ? "metal" : "hip");
}

/*
 * Resolve effective options after applying `m.extra_args` (last wins, matching child argv
 * order where `extra_args` follows typed TOML flags).
 */
RouterEffectiveExtraOverrides resolve_router_extra_overrides(const RouterModelConfig &m)
{
	EngineOptions opts{};
	EngineCliState state{};
	if (m.first_gpu.has_value()) {
		opts.target_gpu = *m.first_gpu;
		state.target_gpu_set = true;
	}
	if (m.second_gpu.has_value()) {
		opts.draft_gpu = *m.second_gpu;
		state.draft_gpu_set = true;
	}
	if (m.draft_tokens.has_value()) {
		opts.draft_tokens = *m.draft_tokens;
		opts.draft_tokens_explicit = true;
	}
	if (!m.matmul_path.empty())
		(void)parse_matmul_path_name(m.matmul_path, opts.matmul_path);

	parse_extra_args_via_schema(m.extra_args, opts, state);

	RouterEffectiveExtraOverrides out{};
	out.has_target = state.target_gpu_set;
	out.target_gpu = opts.target_gpu;
	out.has_draft = state.draft_gpu_set;
	out.draft_gpu = opts.draft_gpu;
	out.prefill_chunk = opts.prefill_chunk_explicit ? opts.prefill_chunk : 0u;
	out.prefill_chunk_auto_cap = opts.prefill_chunk_explicit ? 0u : opts.prefill_chunk_auto_cap;
	out.has_draft_tokens = opts.draft_tokens_explicit;
	out.draft_tokens = opts.draft_tokens;
	out.matmul_path = opts.matmul_path;
	out.state_format = opts.state_format;
	out.prompt_copy = opts.hybrid_draft.enable_prompt_copy;
	out.hybrid_agree_set = state.hybrid_agree_set;

	/* Match engine/cli_options.h: cross-GPU non-External speculation disables hybrid
	 * prompt-copy unless --draft-hybrid-agree explicitly requests it. */
	DraftMode dmode = DraftMode::External;
	if (!m.draft_mode.empty())
		(void)parse_draft_mode_name(m.draft_mode, dmode);
	else if (!m.dflash2_model_path.empty())
		dmode = DraftMode::DFlash2;
	else if (!m.eagle3_model_path.empty())
		dmode = DraftMode::Eagle3;
	else if (!m.mtp_model_path.empty())
		dmode = DraftMode::Mtp;
	const GpuChoice eff_target = out.has_target ? out.target_gpu : GpuChoice::Metal;
	const GpuChoice eff_draft = (dmode == DraftMode::Ngram)
	                                    ? eff_target
	                                    : (out.has_draft ? out.draft_gpu : GpuChoice::Hip);
	if (dmode != DraftMode::External && eff_draft != eff_target && !out.hybrid_agree_set)
		out.prompt_copy = false;

	return out;
}

RouterCalibratedFitHints resolve_router_calibrated_hints(const RouterConfig &cfg,
                                                         const HardwareProfile &hw)
{
	RouterCalibratedFitHints out;
	if (cfg.no_calibration)
		return out;
	if (cfg.calibration_path.empty()) {
		if (const char *env_nc = std::getenv("CINDER_NO_CALIBRATION");
		    env_nc && (std::strcmp(env_nc, "1") == 0 || std::strcmp(env_nc, "true") == 0)) {
			return out;
		}
	}
	const std::string cal_path =
		cfg.calibration_path.empty() ? default_calibration_path() : cfg.calibration_path;
	if (cal_path.empty())
		return out;
	CalibrationProfile prof;
	if (load_calibration_profile(cal_path, prof, nullptr) != 0)
		return out;
	CalibrationHostFingerprint live_fp = detect_local_host_fingerprint(
		hw.hip_available, "", hw.hip_vram_total_bytes, hw.hip_dart_pool_bytes);
	live_fp.host_ram_bytes = hw.host_ram_bytes;
	const CalibrationMatchResult match = match_calibration_hardware(prof.host, live_fp);
	if (match.metal_matches || (hw.hip_available && match.hip_matches)) {
		out.has_profile = true;
		out.profile = std::move(prof);
		out.match = match;
	}
	if (hw.hip_available && match.hip_matches) {
		out.hip_split_ratio = out.profile.defaults.hip_split_ratio;
		out.fit_hint = build_fit_calibration_hint(out.profile, match);
	}
	return out;
}

/*
 * Plan placement and, when the caller did not pin a positive `--prefill-chunk`, resolve the
 * effective runtime auto-chunk (including per-model calibration overrides) within the pool's
 * available headroom so the reserved VRAM matches what `build_child_serve_args` launches.
 */
FitPlan plan_router_model_fit(const ModelFootprint &fp, const HardwareProfile &hw,
                              const FitRequest &req, const std::string &model_path,
                              uint64_t base_model_weight_bytes,
                              const CalibrationProfile *cal_profile,
                              const CalibrationMatchResult *cal_match,
                              uint32_t prefill_chunk_auto_cap)
{
	FitPlan plan = plan_model_fit(fp, hw, req);
	if (!plan.fits || req.prefill_chunk > 0u)
		return plan;

	const GpuChoice dev = fit_auto_prefill_chunk_device(plan.chosen_mode, plan.first_gpu);
	if (dev == GpuChoice::Cpu)
		return plan;

	CalibratedEngineOverrides model_cal{};
	if (cal_profile && cal_match) {
		const uint64_t key_weight_bytes = (base_model_weight_bytes > 0u)
		                                          ? base_model_weight_bytes
		                                          : fp.total_weight_bytes;
		const std::string mkey =
			make_calibration_model_key(fp.arch, fp.weight_format_label, fp.n_layers,
		                                   fp.d_model, key_weight_bytes, model_path);
		model_cal = resolve_calibrated_overrides(*cal_profile, *cal_match, mkey,
		                                         CalibrationExplicitFlags{});
	}
	const uint32_t device_ceiling =
		fit_auto_prefill_chunk_ceiling(dev, fp.n_experts, model_cal);
	const uint32_t ceiling =
		(prefill_chunk_auto_cap > 0u)
			? std::min<uint32_t>(device_ceiling, prefill_chunk_auto_cap)
			: device_ceiling;
	if (ceiling <= kDefaultPrefillChunk || !fp.has_state_cfg) {
		/* Pin the priced default so child-side per-model calibration or heuristics cannot
		 * promote past the pool's reservation. */
		plan.resolved_prefill_chunk = kDefaultPrefillChunk;
		return plan;
	}

	const uint64_t base_bytes = (dev == GpuChoice::Hip) ? plan.hip_bytes : plan.metal_bytes;
	const uint64_t dev_budget =
		(dev == GpuChoice::Hip) ? plan.hip_budget_bytes : plan.metal_budget_bytes;
	const uint64_t dev_locked =
		(dev == GpuChoice::Hip) ? req.hip_locked_bytes : req.metal_locked_bytes;
	const uint64_t avail_dev = (dev_budget > dev_locked) ? (dev_budget - dev_locked) : 0u;
	const uint64_t headroom = (avail_dev > base_bytes) ? (avail_dev - base_bytes) : 0u;

	uint32_t best_chunk = kDefaultPrefillChunk;
	FitPlan best_plan = plan;
	for (uint32_t cand = kDefaultPrefillChunk * 2u; cand <= ceiling; cand *= 2u) {
		FitRequest r_cand = req;
		r_cand.prefill_chunk = cand;
		r_cand.mode_explicit = true;
		r_cand.explicit_mode = plan.chosen_mode;
		r_cand.has_first_gpu = true;
		r_cand.first_gpu = plan.first_gpu;
		r_cand.has_second_gpu = true;
		r_cand.second_gpu = plan.second_gpu;
		r_cand.split_layer = plan.split_layer;
		r_cand.expert_ratio = plan.expert_ratio;
		r_cand.requested_context_len = plan.resolved_context_len;
		if (plan.moe_cache_enabled && plan.moe_cache_slots > 0u)
			r_cand.moe_cache_slots = plan.moe_cache_slots;

		FitPlan cand_plan = plan_model_fit(fp, hw, r_cand);
		if (!cand_plan.fits || cand_plan.moe_cache_enabled != plan.moe_cache_enabled ||
		    (plan.moe_cache_enabled && cand_plan.moe_cache_slots < plan.moe_cache_slots)) {
			break;
		}
		const uint64_t cand_bytes =
			(dev == GpuChoice::Hip) ? cand_plan.hip_bytes : cand_plan.metal_bytes;
		const uint64_t delta = (cand_bytes > base_bytes) ? (cand_bytes - base_bytes) : 0u;
		if (cand_bytes > avail_dev || delta > headroom / 4u)
			break;
		best_chunk = cand;
		best_plan = std::move(cand_plan);
		best_plan.resolved_pd_min_prompt_tokens = plan.resolved_pd_min_prompt_tokens;
		if (cand > ceiling / 2u)
			break;
	}
	best_plan.resolved_prefill_chunk = best_chunk;
	return best_plan;
}

/* The planner input for one model: pinned reservations are locked so placement works around them. */
FitRequest make_fit_request(const RouterModelConfig &m, const ModelFootprint &fp,
                            AutoPolicy router_policy, uint64_t locked_metal, uint64_t locked_hip,
                            bool spec_draft_sized, uint64_t spec_draft_fixed_bytes,
                            uint64_t spec_draft_kv_bytes, float calibrated_hip_split_ratio,
                            const FitCalibrationHint &cal_hint, bool router_auto_disagg,
                            uint32_t spec_verify_rows, bool spec_draft_kv_paged)
{
	FitRequest r;
	r.calibrated_hip_split_ratio = calibrated_hip_split_ratio;
	r.calibration = cal_hint;
	bool is_aux_role = m.role == RouterModelRole::Auto && fp.task != ModelTask::Generation;
	if (m.role == RouterModelRole::Embed || m.role == RouterModelRole::Rerank)
		is_aux_role = true;
	if (m.role == RouterModelRole::Stt || m.role == RouterModelRole::Tts)
		is_aux_role = true;
	AutoPolicy eff_policy = router_policy;
	if (m.auto_policy.has_value()) {
		eff_policy = *m.auto_policy;
	} else if (m.mode_auto && (router_policy == AutoPolicy::HipFirst ||
	                           router_policy == AutoPolicy::PrefillFirst)) {
		if (is_aux_role)
			eff_policy = AutoPolicy::MetalFirst;
	}
	r.policy = eff_policy;
	r.allow_auto_disagg = m.auto_disagg.has_value()
	                              ? *m.auto_disagg
	                              : (is_aux_role ? false : router_auto_disagg);
	r.mode_explicit = !m.mode_auto;
	r.explicit_mode = m.mode;
	r.requested_context_len = m.context_len;
	const RouterEffectiveExtraOverrides eff = resolve_router_extra_overrides(m);
	r.prefill_chunk = (eff.prefill_chunk > 0u)
	                          ? eff.prefill_chunk
	                          : ((eff.prefill_chunk_auto_cap > 0u &&
	                              eff.prefill_chunk_auto_cap < kDefaultPrefillChunk)
	                                     ? eff.prefill_chunk_auto_cap
	                                     : 0u);
	r.max_batch_size = m.max_batch_size.value_or(4u);
	r.matmul_path = eff.matmul_path;
	r.kv_type_k = m.kv_type_k.value_or(KvCacheType::F16);
	r.kv_type_v = m.kv_type_v.value_or(KvCacheType::F16);
	parse_router_kv_pool_options(m, r.kv_pool_tokens, r.kv_pool_grow);
	r.hip_vram_budget_gb = static_cast<float>(m.hip_vram_budget_gb.value_or(0.0));
	r.metal_vram_budget_gb = static_cast<float>(m.metal_vram_budget_gb.value_or(0.0));
	r.moe_cache_gb = static_cast<float>(m.moe_cache_gb.value_or(0.0));
	r.moe_cache_slots = m.moe_cache_slots.value_or(0u);
	if (m.moe_cold_tier == "gpu-stream")
		r.moe_cold_tier = MoeColdTier::GpuStream;
	else if (m.moe_cold_tier == "cpu")
		r.moe_cold_tier = MoeColdTier::Cpu;
	else
		r.moe_cold_tier = MoeColdTier::Auto;
	r.metal_locked_bytes = locked_metal;
	r.hip_locked_bytes = locked_hip;
	if (!m.vision_gpu.empty())
		parse_vision_gpu(m.vision_gpu, r.vision_gpu);
	/* Explicit split settings: budget exactly the layout the child is launched with (the planner
	 * honors them only in explicit modes; the other dual-GPU modes keep their own GPU options). */
	if (!m.mode_auto &&
	    (m.mode == FitExecMode::LayerSplit || m.mode == FitExecMode::ExpertSplit)) {
		r.has_first_gpu = m.first_gpu.has_value();
		r.first_gpu = m.first_gpu.value_or(r.first_gpu);
		r.has_second_gpu = m.second_gpu.has_value();
		r.second_gpu = m.second_gpu.value_or(r.second_gpu);
		r.split_layer = m.split_layer.value_or(0u);
		r.expert_ratio = static_cast<float>(m.expert_ratio.value_or(0.0));
	} else if (!m.mode_auto &&
	           (m.mode == FitExecMode::PrefillDecode || m.mode == FitExecMode::PrefillAccel)) {
		r.has_first_gpu = m.prefill_gpu.has_value();
		r.first_gpu = m.prefill_gpu.value_or(r.first_gpu);
		r.has_second_gpu = m.decode_gpu.has_value();
		r.second_gpu = m.decode_gpu.value_or(r.second_gpu);
		if (m.mode == FitExecMode::PrefillAccel)
			r.split_layer = m.split_layer.value_or(0u);
	} else if (!m.mode_auto && m.mode == FitExecMode::Speculative) {
		r.has_first_gpu = true;
		r.first_gpu = eff.has_target ? eff.target_gpu : GpuChoice::Metal;
		r.has_second_gpu = true;
		r.second_gpu = eff.has_draft ? eff.draft_gpu : GpuChoice::Hip;
		r.spec_draft_sized = spec_draft_sized;
		r.spec_draft_kv_paged = spec_draft_kv_paged;
		r.spec_draft_fixed_bytes = spec_draft_fixed_bytes;
		r.spec_draft_kv_bytes_per_token = spec_draft_kv_bytes;
		if (spec_verify_rows > 0u) {
			r.spec_verify_rows = spec_verify_rows;
		} else {
			EngineOptions eo{};
			if (!m.draft_mode.empty())
				(void)parse_draft_mode_name(m.draft_mode, eo.draft_mode);
			else if (!m.dflash2_model_path.empty())
				eo.draft_mode = DraftMode::DFlash2;
			else if (!m.eagle3_model_path.empty())
				eo.draft_mode = DraftMode::Eagle3;
			else if (!m.mtp_model_path.empty())
				eo.draft_mode = DraftMode::Mtp;
			if (eff.has_draft_tokens) {
				eo.draft_tokens = eff.draft_tokens;
				eo.draft_tokens_explicit = true;
			} else if (eo.draft_mode == DraftMode::Ngram) {
				eo.draft_tokens = 8u;
			}
			eo.hybrid_draft.enable_prompt_copy = eff.prompt_copy;
			r.spec_verify_rows = spec_max_verify_rows(eo);
		}
	}
	return r;
}

/* Pinned models in planning order: explicit placements first (they have no alternatives), then auto. */
std::vector<const RouterModelConfig *> pinned_in_plan_order(const RouterConfig &cfg)
{
	std::vector<const RouterModelConfig *> out;
	for (const auto &m : cfg.models) {
		if (m.pin)
			out.push_back(&m);
	}
	std::stable_sort(out.begin(), out.end(),
	                 [](const RouterModelConfig *a, const RouterModelConfig *b) {
				 return (a->mode_auto ? 1 : 0) < (b->mode_auto ? 1 : 0);
			 });
	return out;
}

} /* namespace cinder::cli::device_pool_internal */
