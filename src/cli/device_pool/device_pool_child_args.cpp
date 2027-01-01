/*
 * Cinder CLI: src/cli/device_pool/device_pool_child_args.cpp
 *
 * Construction of `cinder-serve` child command-line arguments from FitPlan + RouterModelConfig.
 */
#include "cli/cinder_device_pool.h"
#include "cli/device_pool/internal/device_pool_internal.h"
#include "base/log.h"
#include "cli/cinder_router_config.h"
#include "core/engine_options.h"
#include "fit/model_fit.h"
#include "formats/lora.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "core/kv_types.h"

namespace cinder::cli
{

using namespace device_pool_internal;

namespace
{

template <typename DstT, typename SrcT>
void set_opt_force(const std::optional<SrcT> &src, DstT &dst, DstT &def, DstT alt)
{
	if (!src.has_value())
		return;
	dst = static_cast<DstT>(*src);
	if (dst == def)
		def = alt;
}

template <typename T> void set_force(T val, T &dst, T &def, T alt)
{
	dst = val;
	if (dst == def)
		def = alt;
}

bool flag_in_list(std::string_view flag, std::span<const std::string_view> list)
{
	return std::find(list.begin(), list.end(), flag) != list.end();
}

bool is_tail_budget_or_cal_spec(const EngineOptionSpec &spec)
{
	static constexpr std::string_view kTailFlags[] = {
		"--hip-vram-budget-gb",
		"--metal-vram-budget-gb",
		"--calibration",
		"--no-calibration",
	};
	return flag_in_list(spec.flag, kTailFlags);
}

bool is_tail_cal_spec(const EngineOptionSpec &spec)
{
	static constexpr std::string_view kCalFlags[] = {
		"--calibration",
		"--no-calibration",
	};
	return flag_in_list(spec.flag, kCalFlags);
}

bool is_placement_or_model_spec(const EngineOptionSpec &spec)
{
	static constexpr std::string_view kPlacementFlags[] = {
		"--model",           "--mode",          "--first-gpu",   "--second-gpu",
		"--target-gpu",      "--draft-gpu",     "--split-layer", "--expert-ratio",
		"--moe-cache-slots", "--moe-cold-tier", "--context-len", "--prefill-chunk",
	};
	return flag_in_list(spec.flag, kPlacementFlags);
}

bool is_mid_engine_spec(const EngineOptionSpec &spec)
{
	return !is_placement_or_model_spec(spec) && !is_tail_budget_or_cal_spec(spec);
}

} /* namespace */

std::vector<std::string> build_child_serve_args(const RouterModelConfig &m, const FitPlan &plan,
                                                const std::string &port_file,
                                                const std::string &calibration_path,
                                                bool no_calibration,
                                                const log::LogConfigOverrides *log_ov)
{
	std::vector<std::string> a;
	auto add = [&](const char *flag, const std::string &value) {
		a.emplace_back(flag);
		a.push_back(value);
	};

	EngineOptions opts{};
	EngineOptions defaults{};
	opts.model_path = m.model_path;
	(void)append_bound_engine_flag("--model", opts, defaults, a);

	/* Wiring into the router: loopback only, ephemeral port published through the port file. The
	 * API key travels in the environment (CINDER_API_KEY), never on the command line. */
	add("--model-alias", m.id);
	add("--host", "127.0.0.1");
	add("--port", "0");
	add("--port-file", port_file);

	/* The placement the pool budgeted for, spelled out so the child cannot choose another. Split
	 * settings from the config reach the child only through the plan (the planner honors explicit
	 * ones), so the launched layout is always the reserved one. */
	opts.mode = plan.chosen_mode;
	opts.auto_mode = false;
	defaults.auto_mode = true;
	(void)append_bound_engine_flag("--mode", opts, defaults, a);

	const bool layer_split = plan.chosen_mode == FitExecMode::LayerSplit;
	const bool expert_split = plan.chosen_mode == FitExecMode::ExpertSplit;
	const bool prefill_decode = plan.chosen_mode == FitExecMode::PrefillDecode;
	const bool prefill_accel = plan.chosen_mode == FitExecMode::PrefillAccel;
	const bool disagg = prefill_decode || prefill_accel;
	const bool speculative = plan.chosen_mode == FitExecMode::Speculative;
	if (layer_split || expert_split) {
		set_force(plan.first_gpu, opts.first_gpu, defaults.first_gpu,
		          plan.first_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		set_force(plan.second_gpu, opts.second_gpu, defaults.second_gpu,
		          plan.second_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		(void)append_bound_engine_flag("--first-gpu", opts, defaults, a);
		(void)append_bound_engine_flag("--second-gpu", opts, defaults, a);
	}
	if (disagg) {
		set_force(plan.first_gpu, opts.prefill_gpu, defaults.prefill_gpu,
		          plan.first_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		set_force(plan.second_gpu, opts.decode_gpu, defaults.decode_gpu,
		          plan.second_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		(void)append_bound_engine_flag("--prefill-gpu", opts, defaults, a);
		(void)append_bound_engine_flag("--decode-gpu", opts, defaults, a);
	}
	if (speculative) {
		set_force(plan.first_gpu, opts.target_gpu, defaults.target_gpu,
		          plan.first_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		set_force(plan.second_gpu, opts.draft_gpu, defaults.draft_gpu,
		          plan.second_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		(void)append_bound_engine_flag("--target-gpu", opts, defaults, a);
		(void)append_bound_engine_flag("--draft-gpu", opts, defaults, a);
	}
	if ((layer_split || prefill_accel) && plan.split_layer > 0u) {
		opts.split_layer = plan.split_layer;
		(void)append_bound_engine_flag("--split-layer", opts, defaults, a);
	}
	if (expert_split && plan.expert_ratio > 0.0f) {
		opts.expert_ratio = plan.expert_ratio;
		(void)append_bound_engine_flag("--expert-ratio", opts, defaults, a);
	}
	if (plan.moe_cache_enabled && plan.moe_cache_slots > 0u) {
		opts.moe_cache_slots = plan.moe_cache_slots;
		(void)append_bound_engine_flag("--moe-cache-slots", opts, defaults, a);
		if (!m.moe_cold_tier.empty()) {
			MoeColdTier tier{};
			if (parse_moe_cold_tier_name(m.moe_cold_tier, tier)) {
				set_force(tier, opts.moe_cold_tier, defaults.moe_cold_tier,
				          tier == MoeColdTier::Auto ? MoeColdTier::Cpu
				                                    : MoeColdTier::Auto);
				(void)append_bound_engine_flag("--moe-cold-tier", opts, defaults,
				                               a);
			}
		}
	}
	set_force(plan.resolved_context_len, opts.context_len, defaults.context_len,
	          plan.resolved_context_len == 0u ? 1u : 0u);
	(void)append_bound_engine_flag("--context-len", opts, defaults, a);

	/* Forward the pool's resolved auto cap for all automatic inputs (including user-supplied
	 * `--prefill-chunk auto:<N>`, which is stripped from extra_args below so the child cannot
	 * exceed the router's headroom-bounded reservation). Preserve explicit fixed chunks. */
	const bool emit_resolved_chunk = (plan.resolved_prefill_chunk > 0u &&
	                                  resolve_router_extra_overrides(m).prefill_chunk == 0u);
	if (emit_resolved_chunk) {
		opts.prefill_chunk_auto_cap = plan.resolved_prefill_chunk;
		(void)append_bound_engine_flag("--prefill-chunk", opts, defaults, a);
	}

	if (m.max_batch_size)
		add("--max-batch-size", std::to_string(*m.max_batch_size));
	/* The router supervises children, so a tripped watchdog makes the child exit (75) and get respawned rather
	 * than linger degraded; 0 turns the watchdog (and with it the exit) off. */
	if (m.gpu_watchdog_sec)
		add("--gpu-watchdog-sec", std::to_string(*m.gpu_watchdog_sec));
	if (!m.gpu_watchdog_sec || *m.gpu_watchdog_sec > 0u)
		a.push_back("--gpu-watchdog-exit");

	/* Populate bound EngineOptions from RouterModelConfig (resetting placement fields already handled). */
	opts = EngineOptions{};
	defaults = EngineOptions{};
	set_opt_force(m.kv_type_k, opts.kv_type_k, defaults.kv_type_k, KvCacheType::BF16);
	set_opt_force(m.kv_type_v, opts.kv_type_v, defaults.kv_type_v, KvCacheType::BF16);
	set_opt_force(m.prefix_cache_mb, opts.prefix_cache_mb, defaults.prefix_cache_mb, size_t{0});
	set_opt_force(m.prefix_cache_slots, opts.prefix_cache_slots, defaults.prefix_cache_slots,
	              0u);
	if (m.prefix_cache_disk_mb && *m.prefix_cache_disk_mb > 0u) {
		set_opt_force(m.prefix_cache_disk_mb, opts.prefix_cache_disk_mb,
		              defaults.prefix_cache_disk_mb, size_t{0});
		opts.prefix_cache_dir = m.prefix_cache_dir;
		set_opt_force(m.prefix_cache_disk_writes_gb, opts.prefix_cache_disk_writes_gb,
		              defaults.prefix_cache_disk_writes_gb, 0u);
		set_opt_force(m.cache_history_spacing, opts.cache_history_spacing,
		              defaults.cache_history_spacing, 0u);
	}
	if (m.kv_pool_grow.has_value()) {
		opts.kv_pool_grow = *m.kv_pool_grow;
		defaults.kv_pool_grow = !*m.kv_pool_grow;
	}
	if (m.kv_swap_disk_mb && *m.kv_swap_disk_mb > 0u) {
		set_opt_force(m.kv_swap_ram_mb, opts.kv_swap_ram_mb, defaults.kv_swap_ram_mb,
		              size_t{0});
		set_opt_force(m.kv_swap_disk_mb, opts.kv_swap_disk_mb, defaults.kv_swap_disk_mb,
		              size_t{0});
		opts.kv_swap_dir = m.kv_swap_dir;
		set_opt_force(m.kv_swap_disk_writes_gb, opts.kv_swap_disk_writes_gb,
		              defaults.kv_swap_disk_writes_gb, 0u);
	}
	if (!disagg) {
		set_opt_force(m.prefill_gpu, opts.prefill_gpu, defaults.prefill_gpu,
		              m.prefill_gpu && *m.prefill_gpu == GpuChoice::Cpu ? GpuChoice::Metal
		                                                                : GpuChoice::Cpu);
		set_opt_force(m.decode_gpu, opts.decode_gpu, defaults.decode_gpu,
		              m.decode_gpu && *m.decode_gpu == GpuChoice::Cpu ? GpuChoice::Metal
		                                                              : GpuChoice::Cpu);
	}
	if (m.pd_min_prompt_tokens) {
		opts.pd_min_prompt_tokens = *m.pd_min_prompt_tokens;
		opts.explicit_flags.pd_min_prompt_tokens_set = true;
	}
	opts.draft_model_path = m.draft_model_path;
	opts.mtp_model_path = m.mtp_model_path;
	opts.dflash2_model_path = m.dflash2_model_path;
	opts.eagle3_model_path = m.eagle3_model_path;
	opts.mmproj_path = m.mmproj_path;
	if (!m.vision_gpu.empty()) {
		VisionGpuChoice vc{};
		if (parse_vision_gpu(m.vision_gpu, vc)) {
			set_force(vc, opts.vision_gpu, defaults.vision_gpu,
			          vc == VisionGpuChoice::Auto ? VisionGpuChoice::Cpu
			                                      : VisionGpuChoice::Auto);
		}
	}
	if (m.allow_image_urls && *m.allow_image_urls)
		opts.allow_image_urls = true;
	set_opt_force(m.max_pdf_pages, opts.max_pdf_pages, defaults.max_pdf_pages, 0u);
	set_opt_force(m.pdf_dpi, opts.pdf_dpi, defaults.pdf_dpi, 0u);
	set_opt_force(m.video_fps, opts.video_fps, defaults.video_fps, 0.0);
	set_opt_force(m.max_video_frames, opts.max_video_frames, defaults.max_video_frames, 0u);
	set_opt_force(m.max_video_bytes, opts.max_video_bytes, defaults.max_video_bytes, size_t{0});
	set_opt_force(m.max_audio_bytes, opts.max_audio_bytes, defaults.max_audio_bytes, size_t{0});
	set_opt_force(m.max_audio_seconds, opts.max_audio_seconds, defaults.max_audio_seconds, 0u);
	set_opt_force(m.max_tts_chars, opts.max_tts_chars, defaults.max_tts_chars, 0u);
	set_opt_force(m.max_tts_seconds, opts.max_tts_seconds, defaults.max_tts_seconds, 0u);
	if (!m.draft_mode.empty()) {
		DraftMode dm{};
		if (parse_draft_mode_name(m.draft_mode, dm)) {
			set_force(dm, opts.draft_mode, defaults.draft_mode,
			          dm == DraftMode::External ? DraftMode::Mtp : DraftMode::External);
		}
	}
	if (m.draft_tokens) {
		opts.draft_tokens = *m.draft_tokens;
		opts.draft_tokens_explicit = true;
	}
	if (!m.weights.empty() && m.weights != "none")
		(void)parse_isq_option(m.weights, opts.isq);
	for (const std::string &lspec : m.loras) {
		LoraSpec sp{};
		if (parse_lora_spec(lspec, sp, nullptr))
			opts.loras.push_back(std::move(sp));
	}
	if (!m.matmul_path.empty()) {
		MatmulPath mp{};
		if (parse_matmul_path_name(m.matmul_path, mp)) {
			opts.matmul_path = mp;
			opts.explicit_flags.matmul_path_set = true;
		}
	}
	opts.no_calibration = no_calibration;
	if (!no_calibration && !calibration_path.empty())
		opts.calibration_path = calibration_path;

	append_bound_engine_argv_filtered(opts, defaults, is_mid_engine_spec, a);

	if (!m.reasoning_format.empty())
		add("--reasoning-format", m.reasoning_format);
	if (m.default_enable_thinking)
		add("--default-enable-thinking", *m.default_enable_thinking ? "true" : "false");

	/* Emit double VRAM budgets directly without narrowing through float so values like 24.1
	 * and 1e-50 preserve full double precision and never underflow to 0 (auto sizing). */
	if (m.hip_vram_budget_gb)
		add("--hip-vram-budget-gb", format_option_f64(*m.hip_vram_budget_gb));
	if (m.metal_vram_budget_gb)
		add("--metal-vram-budget-gb", format_option_f64(*m.metal_vram_budget_gb));

	append_bound_engine_argv_filtered(opts, defaults, is_tail_cal_spec, a);

	/* The router owns the single keep-awake power assertion; children must not take their own. */
	a.push_back("--no-keep-awake");
	if (log_ov != nullptr) {
		add("--log-format", "json");
		if (log_ov->level.has_value())
			add("--log-level", log::log_level_name(*log_ov->level));
		if (log_ov->log_prompts.value_or(false))
			a.push_back("--log-prompts");
		if (log_ov->full_logging.value_or(false))
			a.push_back("--full-logging");
	}
	for (size_t i = 0u; i < m.extra_args.size();) {
		const size_t next_i = next_engine_serve_arg_index(m.extra_args, i);
		if (emit_resolved_chunk && m.extra_args[i] == "--prefill-chunk") {
			i = next_i;
			continue;
		}
		for (size_t j = i; j < next_i; ++j)
			a.push_back(m.extra_args[j]);
		i = next_i;
	}
	return a;
}

} /* namespace cinder::cli */
