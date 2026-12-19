/*
 * Cinder: engine/engine_options.cpp
 *
 * Pure zero-GPU declarative engine option schema shared across the engine,
 * fit planner, CLI subcommands, router config validation, and child argv builder.
 */
#include "engine_options.h"

#include <cstddef>

namespace cinder
{
namespace
{

constexpr EngineOptionSpec kEngineOptionSpecs[] = {
	/* Router-owned / placement-reserved flags (rejected in router.toml extra_args). */
	{"--host", OptionValueKind::String, true, "", false},
	{"--port", OptionValueKind::Int, true, "", false},
	{"--port-file", OptionValueKind::String, true, "", false},
	{"--api-key", OptionValueKind::String, true, "", false},
	{"--cors-origin", OptionValueKind::String, true, "", false},
	{"--model", OptionValueKind::String, true, "", false},
	{"--model-alias", OptionValueKind::String, true, "", false},
	{"--idle-release", OptionValueKind::String, true, "", false},
	{"--keep-awake", OptionValueKind::Flag, true, "[router] keep_awake", false},
	{"--no-keep-awake", OptionValueKind::Flag, true, "[router] keep_awake", false},
	{"--gpu-watchdog-sec", OptionValueKind::Int, true, "gpu_watchdog_sec", false},
	{"--gpu-watchdog-exit", OptionValueKind::Flag, true, "", false},
	{"--no-gpu-watchdog-exit", OptionValueKind::Flag, true, "", false},
	{"--prefix-cache-disk-mb", OptionValueKind::Int, true, "[router] prefix_cache_disk_mb",
         false},
	{"--prefix-cache-dir", OptionValueKind::String, true, "[router] prefix_cache_dir", false},
	{"--prefix-cache-disk-writes-gb", OptionValueKind::Int, true,
         "[router] prefix_cache_disk_writes_gb", false},
	{"--kv-pool-grow", OptionValueKind::Flag, true, "kv_pool_grow", false},
	{"--no-kv-pool-grow", OptionValueKind::Flag, true, "kv_pool_grow", false},
	{"--kv-swap-ram-mb", OptionValueKind::Int, true, "[router] kv_swap_ram_mb", false},
	{"--kv-swap-disk-mb", OptionValueKind::Int, true, "[router] kv_swap_disk_mb", false},
	{"--kv-swap-dir", OptionValueKind::String, true, "[router] kv_swap_dir", false},
	{"--kv-swap-disk-writes-gb", OptionValueKind::Int, true, "[router] kv_swap_disk_writes_gb",
         false},
	{"--cache-history-spacing", OptionValueKind::Int, true, "cache_history_spacing", false},
	{"--mode", OptionValueKind::Enum, true, "mode", false},
	{"--auto-policy", OptionValueKind::Enum, true, "auto_policy", false},
	{"--auto-disagg", OptionValueKind::Flag, true, "auto_disagg", false},
	{"--no-auto-disagg", OptionValueKind::Flag, true, "auto_disagg", false},
	{"--context-len", OptionValueKind::Int, true, "context_len", false},
	{"--context", OptionValueKind::Int, true, "context_len", false},
	{"--weights", OptionValueKind::Enum, true, "weights", false},
	{"--lora", OptionValueKind::String, true, "loras", false},
	{"--kv-type", OptionValueKind::Enum, true, "kv_type", false},
	{"--kv-type-k", OptionValueKind::Enum, true, "kv_type_k", false},
	{"--kv-type-v", OptionValueKind::Enum, true, "kv_type_v", false},
	{"--max-batch-size", OptionValueKind::Int, true, "max_batch_size", false},
	{"--split-layer", OptionValueKind::Int, true, "split_layer", false},
	{"--expert-ratio", OptionValueKind::Float, true, "expert_ratio", false},
	{"--moe-cache-gb", OptionValueKind::Float, true, "moe_cache_gb", false},
	{"--moe-cache-slots", OptionValueKind::Int, true, "moe_cache_slots", false},
	{"--moe-cold-tier", OptionValueKind::Enum, true, "moe_cold_tier", false},
	{"--first-gpu", OptionValueKind::Enum, true, "first_gpu", false},
	{"--second-gpu", OptionValueKind::Enum, true, "second_gpu", false},
	{"--hip-vram-budget-gb", OptionValueKind::Float, true, "hip_vram_budget_gb", false},
	{"--metal-vram-budget-gb", OptionValueKind::Float, true, "metal_vram_budget_gb", false},
	{"--pd-min-prompt-tokens", OptionValueKind::Int, true, "pd_min_prompt_tokens", false},
	{"--draft-mode", OptionValueKind::Enum, true, "draft_mode", false},
	{"--draft-model", OptionValueKind::String, true, "draft_model", false},
	{"--mtp-model", OptionValueKind::String, true, "mtp_model", false},
	{"--dflash2-model", OptionValueKind::String, true, "dflash2_model", false},
	{"--eagle3-model", OptionValueKind::String, true, "eagle3_model", false},
	{"--mmproj", OptionValueKind::String, true, "mmproj", false},
	{"--vision-gpu", OptionValueKind::Enum, true, "vision_gpu", false},
	{"--no-vision", OptionValueKind::Flag, true, "vision_gpu", false},
	{"--allow-image-urls", OptionValueKind::Flag, true, "allow_image_urls", false},
	{"--max-pdf-pages", OptionValueKind::Int, true, "max_pdf_pages", false},
	{"--pdf-dpi", OptionValueKind::Int, true, "pdf_dpi", false},
	{"--video-fps", OptionValueKind::Float, true, "video_fps", false},
	{"--max-video-frames", OptionValueKind::Int, true, "max_video_frames", false},
	{"--max-video-bytes", OptionValueKind::Int, true, "max_video_bytes", false},
	{"--max-audio-bytes", OptionValueKind::Int, true, "max_audio_bytes", false},
	{"--max-audio-seconds", OptionValueKind::Int, true, "max_audio_seconds", false},
	{"--max-tts-chars", OptionValueKind::Int, true, "max_tts_chars", false},
	{"--max-tts-seconds", OptionValueKind::Int, true, "max_tts_seconds", false},

	/* Child-emitted & extra_args engine flags (non-reserved in router.toml extra_args). */
	{"--prefill-gpu", OptionValueKind::Enum, false, "", false},
	{"--decode-gpu", OptionValueKind::Enum, false, "", false},
	{"--target-gpu", OptionValueKind::Enum, false, "", true},
	{"--draft-gpu", OptionValueKind::Enum, false, "", true},
	{"--prefill-chunk", OptionValueKind::String, false, "", true},
	{"--prefix-cache-mb", OptionValueKind::Int, false, "", false},
	{"--prefix-cache-slots", OptionValueKind::Int, false, "", false},
	{"--draft-tokens", OptionValueKind::Int, false, "", false},
	{"--matmul-path", OptionValueKind::Enum, false, "", false},
	{"--reasoning-format", OptionValueKind::Enum, false, "", false},
	{"--default-enable-thinking", OptionValueKind::Enum, false, "", false},
	{"--calibration", OptionValueKind::String, false, "", false},
	{"--no-calibration", OptionValueKind::Flag, false, "", false},

	/* Additional shared engine CLI flags. */
	{"--draft-hybrid-agree", OptionValueKind::Int, false, "", false},
	{"--no-prompt-copy", OptionValueKind::Flag, false, "", false},
	{"--ngram-min-match", OptionValueKind::Int, false, "", false},
	{"--adaptive-draft", OptionValueKind::Flag, false, "", false},
	{"--no-adaptive-draft", OptionValueKind::Flag, false, "", false},
	{"--spec-calibrate", OptionValueKind::Flag, false, "", false},
	{"--no-spec-calibrate", OptionValueKind::Flag, false, "", false},
	{"--no-layer-split-pipeline", OptionValueKind::Flag, false, "", false},
	{"--cuda-vram-budget-gb", OptionValueKind::Float, false, "", false},
	{"--max-tokens", OptionValueKind::Int, false, "", false},
	{"--state-format", OptionValueKind::Enum, false, "", false},
	{"--cached-state-format", OptionValueKind::Enum, false, "", false},
	{"--kv-pool-tokens", OptionValueKind::Int, false, "", true},
	{"--wire-f32", OptionValueKind::Flag, false, "", false},
	{"--force-staged", OptionValueKind::Flag, false, "", false},
	{"--hip-lib", OptionValueKind::String, false, "", false},
	{"--hsaco", OptionValueKind::String, false, "", false},
	{"--no-hip-graph", OptionValueKind::Flag, false, "", false},
	{"--cuda-lib", OptionValueKind::String, false, "", false},
	{"--cubin", OptionValueKind::String, false, "", false},
	{"--no-cuda-graph", OptionValueKind::Flag, false, "", false},
	{"--fast-prefill", OptionValueKind::Flag, false, "", false},
	{"--head-screen", OptionValueKind::Enum, false, "", false},
	{"--chat-template-file", OptionValueKind::String, false, "", false},
	{"--min-p", OptionValueKind::Float, false, "", false},
	{"--typical-p", OptionValueKind::Float, false, "", false},
	{"--repeat-penalty", OptionValueKind::Float, false, "", false},
	{"--repeat-last-n", OptionValueKind::Int, false, "", false},
	{"--xtc-probability", OptionValueKind::Float, false, "", false},
	{"--xtc-threshold", OptionValueKind::Float, false, "", false},
	{"--dry-multiplier", OptionValueKind::Float, false, "", false},
	{"--dry-base", OptionValueKind::Float, false, "", false},
	{"--dry-allowed-length", OptionValueKind::Int, false, "", false},
	{"--dry-penalty-last-n", OptionValueKind::Int, false, "", false},
	{"--dry-sequence-breaker", OptionValueKind::String, false, "", false},
	{"--vision-cache-mb", OptionValueKind::Int, false, "", false},
	{"--snac-model", OptionValueKind::String, false, "", false},
	{"--tts-arch", OptionValueKind::Enum, false, "", false},
};

} /* namespace */

std::span<const EngineOptionSpec> canonical_engine_option_specs()
{
	return kEngineOptionSpecs;
}

const EngineOptionSpec *find_engine_option_spec(std::string_view flag)
{
	for (const EngineOptionSpec &spec : kEngineOptionSpecs) {
		if (spec.flag == flag)
			return &spec;
	}
	return nullptr;
}

std::string join_canonical_names(std::span<const std::string_view> names, std::string_view sep)
{
	std::string out;
	for (size_t i = 0u; i < names.size(); ++i) {
		if (i > 0u)
			out.append(sep);
		out.append(names[i]);
	}
	return out;
}

} /* namespace cinder */
