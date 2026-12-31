#include "runtime/scheduler/internal/scheduler_impl.h"
#include "base/log.h"
#include "fit/calibration.h"
#include "fit/model_fit.h"

#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>

namespace cinder
{
using namespace scheduler_internal;

namespace scheduler_internal
{

/* Two-stage scaling: 0.875 * GiB gives 28.0 for 32 GiB; resolve_hip_budget_bytes then applies its 0.90 * 1e9
 * usable share, preserving the exact legacy 32 GiB split. */
/* Share of the reported HIP VRAM an auto budget claims, and the budget used when the runtime reports none. */
constexpr double kHipAutoBudgetShare = 0.875;
constexpr float kHipFallbackBudgetGb = 28.0f;
constexpr float kCudaFallbackBudgetGb = 21.0f;

/* HIP VRAM reported by `b` when `choice` selects HIP; 0 otherwise or when the runtime cannot say. */
uint64_t hip_total_vram_bytes(GpuChoice choice, const ComputeBackend *b)
{
	return (choice == GpuChoice::Hip && b) ? b->total_vram_bytes() : 0u;
}

/* Discrete GPU VRAM reported by `b` when `choice` selects HIP or CUDA; 0 otherwise. */
uint64_t discrete_total_vram_bytes(GpuChoice choice, const ComputeBackend *b)
{
	return ((choice == GpuChoice::Hip || choice == GpuChoice::Cuda) && b)
	               ? b->total_vram_bytes()
	               : 0u;
}

/*
 * Resolves an auto (0) hip_vram_budget_gb in place from the HIP backend's reported VRAM. Must run once the
 * HIP backend exists and before any split / expert / KV pool sizing reads the budget.
 */
void resolve_auto_hip_budget(EngineOptions &opts, uint64_t hip_total_bytes)
{
	opts.hip_vram_budget_gb =
		resolve_auto_hip_budget_gb(opts.hip_vram_budget_gb, hip_total_bytes);
}

double resolve_discrete_budget_bytes(const EngineOptions &opts, bool is_cuda)
{
	const float budget_gb = is_cuda ? ((std::isfinite(opts.cuda_vram_budget_gb) &&
	                                    opts.cuda_vram_budget_gb > 0.0f)
	                                           ? opts.cuda_vram_budget_gb
	                                           : kCudaFallbackBudgetGb)
	                                : ((std::isfinite(opts.hip_vram_budget_gb) &&
	                                    opts.hip_vram_budget_gb > 0.0f)
	                                           ? opts.hip_vram_budget_gb
	                                           : kHipFallbackBudgetGb);
	return static_cast<double>(std::max(1.0f, budget_gb)) * 1e9 * 0.90;
}

double resolve_hip_budget_bytes(const EngineOptions &opts)
{
	return resolve_discrete_budget_bytes(opts, false);
}

uint32_t resolve_auto_prefill_chunk(AutoChunkDevice device, const ModelStore &store,
                                    const ModelConfig &cfg, const EngineOptions &opts,
                                    uint32_t effective_slots, uint32_t pool_tokens,
                                    uint64_t metal_budget_bytes, uint64_t other_resident_bytes,
                                    uint32_t layer_end, bool has_head, uint32_t moe_cache_slots)
{
	const uint32_t device_ceiling = auto_prefill_chunk_ceiling(device, cfg, opts.calibrated);
	const uint32_t ceiling =
		(opts.prefill_chunk_auto_cap > 0u)
			? std::min<uint32_t>(device_ceiling, opts.prefill_chunk_auto_cap)
			: device_ceiling;
	if (ceiling <= kDefaultPrefillChunk)
		return (opts.prefill_chunk_auto_cap > 0u) ? ceiling : kDefaultPrefillChunk;

	const uint32_t eff_layer_end =
		(layer_end > 0u) ? std::min(layer_end, cfg.n_layers) : cfg.n_layers;
	const uint32_t ctx_len = effective_context_len(cfg, opts);
	const EngineOptions base_opts = with_prefill_chunk(opts, kDefaultPrefillChunk);
	uint64_t headroom = std::numeric_limits<uint64_t>::max();
	if (device == AutoChunkDevice::Hip) {
		const uint64_t used =
			estimate_hip_resident_bytes(store, cfg, base_opts, ctx_len, effective_slots,
		                                    /*hist_slots=*/0u, 0u, eff_layer_end,
		                                    /*has_embed=*/true, has_head,
		                                    /*offloaded_experts=*/0u, moe_cache_slots) +
			static_cast<uint64_t>(pool_tokens) *
				count_paged_kv_layers(cfg, 0u, eff_layer_end) *
				kv_pool_token_bytes(cfg, base_opts) +
			estimate_scratch_vram_bytes(cfg, base_opts, /*experts_only=*/false,
		                                    has_head, ctx_len) +
			other_resident_bytes;
		const double budget = resolve_hip_budget_bytes(base_opts);
		headroom = (budget > static_cast<double>(used))
		                   ? static_cast<uint64_t>(budget - static_cast<double>(used))
		                   : 0u;
	} else if (metal_budget_bytes > 0u) {
		MetalSideSpec side = full_model_side(store, cfg, effective_slots, 0u, pool_tokens,
		                                     moe_cache_slots);
		side.layer_end = eff_layer_end;
		side.has_head = has_head;
		const uint64_t used =
			estimate_metal_side_bytes(base_opts, side) + other_resident_bytes;
		headroom = (metal_budget_bytes > used) ? metal_budget_bytes - used : 0u;
	}
	return fit_auto_prefill_chunk(ceiling, headroom, [&](uint32_t chunk) {
		return estimate_scratch_vram_bytes(cfg, with_prefill_chunk(opts, chunk),
		                                   /*experts_only=*/false, has_head, ctx_len);
	});
}

int resolve_live_fit_plan(const ModelStore &store, const ModelConfig &cfg,
                          const EngineOptions &opts, const ComputeBackend *primary,
                          const ComputeBackend *secondary, GpuChoice first_gpu,
                          GpuChoice second_gpu, FitPlan &out_plan, std::string *err,
                          uint32_t *out_kv_pool_tokens)
{
	ModelFootprint fp;
	inspect_model_footprint_store(store, cfg, opts.kv_type_k, opts.kv_type_v, fp,
	                              opts.state_format);
	if (!opts.mmproj_path.empty() && opts.vision_gpu != VisionGpuChoice::Disabled) {
		std::string merr;
		const int mrc = apply_mmproj_footprint(opts.mmproj_path, fp, &merr);
		if (mrc != 0) {
			set_err(err, "failed to size mmproj '" + opts.mmproj_path + "': " + merr);
			return mrc;
		}
	}
	EngineOptions fit_opts = opts;
	fit_opts.auto_mode = false;
	FitRequest freq;
	const int frc = build_engine_fit_request(fit_opts, store, cfg, freq, err);
	if (frc != 0)
		return frc;

	const uint64_t metal_ws = std::max((first_gpu == GpuChoice::Metal && primary)
	                                           ? primary->recommended_working_set_bytes()
	                                           : 0u,
	                                   (second_gpu == GpuChoice::Metal && secondary)
	                                           ? secondary->recommended_working_set_bytes()
	                                           : 0u);
	const uint64_t metal_max_buf = std::max(
		(first_gpu == GpuChoice::Metal && primary) ? primary->max_buffer_length() : 0u,
		(second_gpu == GpuChoice::Metal && secondary) ? secondary->max_buffer_length()
							      : 0u);
	const uint64_t hip_vram = std::max(hip_total_vram_bytes(first_gpu, primary),
	                                   hip_total_vram_bytes(second_gpu, secondary));
	const bool need_hip = (first_gpu == GpuChoice::Hip || second_gpu == GpuChoice::Hip);
	HardwareProfile hw =
		detect_host_hardware_profile(need_hip, hip_vram, hip_vram, 0u, metal_ws);
	hw.metal_max_buffer_bytes = metal_max_buf;
	out_plan = plan_live_explicit_fit(fp, hw, freq, out_kv_pool_tokens);
	return 0;
}

} /* namespace scheduler_internal */

float resolve_auto_discrete_budget_gb(float requested_gb, uint64_t total_vram_bytes,
                                      float fallback_gb)
{
	if (requested_gb > 0.0f)
		return requested_gb;
	if (total_vram_bytes == 0u)
		return fallback_gb;
	return static_cast<float>(static_cast<double>(total_vram_bytes) /
	                          (1024.0 * 1024.0 * 1024.0) * kHipAutoBudgetShare);
}

float resolve_auto_hip_budget_gb(float requested_gb, uint64_t hip_total_vram_bytes)
{
	return fit_resolve_auto_hip_budget_gb(requested_gb, hip_total_vram_bytes);
}
float resolve_auto_cuda_budget_gb(float requested_gb, uint64_t cuda_total_vram_bytes)
{
	return resolve_auto_discrete_budget_gb(requested_gb, cuda_total_vram_bytes,
	                                       kCudaFallbackBudgetGb);
}

uint64_t resolve_metal_budget_bytes(float requested_gb, uint64_t recommended_ws_bytes)
{
	return fit_resolve_metal_budget_bytes(requested_gb, recommended_ws_bytes);
}

int check_metal_working_set_preflight(uint64_t estimated_metal_bytes, uint64_t metal_budget_bytes,
                                      ExecMode mode, uint32_t split_layer, float expert_ratio,
                                      std::string *err)
{
	if (metal_budget_bytes == 0u || estimated_metal_bytes <= metal_budget_bytes)
		return 0;
	constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
	char msg[512];
	std::snprintf(msg, sizeof(msg),
	              "Metal side needs %.2f GiB, budget is %.2f GiB; try --split-layer / "
	              "--expert-ratio / "
	              "--context-len or --metal-vram-budget-gb (mode=%s split_layer=%u "
	              "expert_ratio=%.2f)",
	              static_cast<double>(estimated_metal_bytes) / kGiB,
	              static_cast<double>(metal_budget_bytes) / kGiB, exec_mode_name(mode),
	              static_cast<unsigned>(split_layer), static_cast<double>(expert_ratio));
	set_err(err, msg);
	return -ENOMEM;
}

AutoChunkDevice auto_prefill_chunk_device(const EngineOptions &opts)
{
	const GpuChoice dev = fit_auto_prefill_chunk_device(opts.mode, opts.prefill_gpu);
	if (dev == GpuChoice::Hip)
		return AutoChunkDevice::Hip;
	if (dev == GpuChoice::Metal)
		return AutoChunkDevice::Metal;
	return AutoChunkDevice::None;
}

uint32_t auto_prefill_chunk_ceiling(AutoChunkDevice device, const ModelConfig &cfg,
                                    const CalibratedEngineOverrides &cal)
{
	const GpuChoice dev =
		(device == AutoChunkDevice::Hip)
			? GpuChoice::Hip
			: ((device == AutoChunkDevice::Metal) ? GpuChoice::Metal : GpuChoice::Cpu);
	return fit_auto_prefill_chunk_ceiling(dev, cfg.n_experts, cal);
}

uint32_t auto_prefill_chunk_ceiling(AutoChunkDevice device, const ModelConfig &cfg)
{
	return auto_prefill_chunk_ceiling(device, cfg, CalibratedEngineOverrides{});
}

void apply_calibration_overrides_to_options(const CalibratedEngineOverrides &ov,
                                            const CalibrationExplicitFlags &explicit_flags,
                                            EngineOptions &opts)
{
	if (!ov.active)
		return;
	opts.calibrated = ov;
	/* Note: calibrated Metal matmul_path stays scoped to opts.calibrated and is applied
	 * only to GpuChoice::Metal backends inside DualGpuEngine::make_backend() so HIP/CUDA/CPU
	 * backends never receive an unsupported Metal-only MatmulPath::Mpp. */
	if (!explicit_flags.force_staged_set && ov.has_prefer_staged_tb5 && ov.prefer_staged_tb5)
		opts.force_staged = true;
	if (!explicit_flags.pd_min_prompt_tokens_set && ov.has_pd_min_prompt_tokens &&
	    ov.pd_min_prompt_tokens > 0u) {
		opts.pd_min_prompt_tokens = ov.pd_min_prompt_tokens;
	}
	if (ov.max_spec_concurrency > 0u)
		opts.hybrid_draft.max_spec_concurrency = ov.max_spec_concurrency;
}

void maybe_load_engine_calibration(const ModelStore &store, const ModelConfig &cfg,
                                   EngineOptions &opts)
{
	if (opts.no_calibration || opts.calibrated.active)
		return;
	if (!opts.auto_mode && opts.mode == ExecMode::SingleCpu)
		return;

	CalibrationExplicitFlags eff_flags = opts.explicit_flags;
	if (!eff_flags.cli_parsed) {
		/* Programmatic C++ callers: honor CINDER_NO_CALIBRATION and infer explicit overrides. */
		if (const char *env_nc = std::getenv("CINDER_NO_CALIBRATION");
		    env_nc && (std::strcmp(env_nc, "1") == 0 || std::strcmp(env_nc, "true") == 0)) {
			opts.no_calibration = true;
			return;
		}
		if (opts.matmul_path != MatmulPath::Auto)
			eff_flags.matmul_path_set = true;
		if (opts.force_staged)
			eff_flags.force_staged_set = true;
		if (opts.split_layer > 0u)
			eff_flags.split_layer_set = true;
		if (opts.expert_ratio > 0.0f)
			eff_flags.expert_ratio_set = true;
		if (opts.prefill_chunk_explicit ||
		    (opts.prefill_chunk > 0u && opts.prefill_chunk != kDefaultPrefillChunk)) {
			eff_flags.prefill_chunk_set = true;
		}
		/* Programmatic EngineOptions defaults pd_min_prompt_tokens to 0 (always offload). */
		eff_flags.pd_min_prompt_tokens_set = true;
	}

	const std::string cal_path =
		opts.calibration_path.empty() ? default_calibration_path() : opts.calibration_path;
	if (cal_path.empty())
		return;
	CalibrationProfile cal_prof;
	std::string cal_err;
	const int crc = load_calibration_profile(cal_path, cal_prof, &cal_err);
	if (crc != 0) {
		if (crc != -ENOENT) {
			CINDER_LOG_WARN("scheduler", "calibration ignored (%s): %s",
			                cal_path.c_str(), cal_err.c_str());
		}
		return;
	}

	bool hip_avail = false;
	uint64_t hip_total = 0u;
	uint64_t hip_free = 0u;
	const bool needs_hip_probe =
		(opts.auto_mode && opts.auto_policy != AutoPolicy::MetalOnly) ||
		(!opts.auto_mode && opts.mode != ExecMode::SingleMetal &&
	         opts.mode != ExecMode::SingleCuda);
	if (needs_hip_probe && cal_prof.host.hip_present)
		hip_avail = probe_hip_device_vram(opts.hip_lib_path, hip_total, hip_free);

	const CalibrationHostFingerprint live_fp =
		detect_local_host_fingerprint(hip_avail, "", hip_total, 0u);
	const CalibrationMatchResult match = match_calibration_hardware(cal_prof.host, live_fp);
	if (!match.metal_matches)
		return;

	ModelFootprint cal_fp;
	std::string model_key;
	if (inspect_model_footprint_store(store, cfg, opts.kv_type_k, opts.kv_type_v, cal_fp,
	                                  opts.state_format) == 0) {
		model_key = make_calibration_model_key(cal_fp.arch, cal_fp.weight_format_label,
		                                       cal_fp.n_layers, cal_fp.d_model,
		                                       cal_fp.total_weight_bytes, opts.model_path);
	}
	const CalibratedEngineOverrides ov =
		resolve_calibrated_overrides(cal_prof, match, model_key, eff_flags);
	apply_calibration_overrides_to_options(ov, eff_flags, opts);
}

uint32_t fit_auto_prefill_chunk(uint32_t ceiling, uint64_t headroom_bytes,
                                const std::function<uint64_t(uint32_t)> &scratch_bytes)
{
	if (ceiling <= kDefaultPrefillChunk)
		return kDefaultPrefillChunk;
	const uint64_t base = scratch_bytes(kDefaultPrefillChunk);
	const uint64_t budget = headroom_bytes / 4u;
	for (uint32_t chunk = ceiling; chunk > kDefaultPrefillChunk; chunk >>= 1) {
		const uint64_t need = scratch_bytes(chunk);
		if (need <= base || need - base <= budget)
			return chunk;
	}
	return kDefaultPrefillChunk;
}

uint32_t clamp_auto_prefill_chunk(uint32_t chunk, uint32_t backend_cap_tokens)
{
	if (backend_cap_tokens == 0u || chunk <= backend_cap_tokens)
		return chunk;
	/* Below the default chunk there is nothing to gain: its grouped launches already exceed the cap. */
	return std::min(chunk, std::max(kDefaultPrefillChunk, backend_cap_tokens));
}

} /* namespace cinder */
