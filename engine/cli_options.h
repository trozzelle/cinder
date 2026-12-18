/*
 * Cinder Stage 2b.3a: engine/cli_options.h
 *
 * Shared EngineOptions CLI flag and environment parsing helpers used by both
 * `cinder-infer` (engine/main.cpp) and `cinder-serve` (engine/serve_main.cpp).
 */
#ifndef CINDER_ENGINE_CLI_OPTIONS_H
#define CINDER_ENGINE_CLI_OPTIONS_H

#include "scheduler.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace cinder::cli {

inline bool parse_mode(const std::string &s, ExecMode &out)
{
	if (s == "single-cpu" || s == "cpu")     { out = ExecMode::SingleCpu;     return true; }
	if (s == "single-metal" || s == "metal") { out = ExecMode::SingleMetal;   return true; }
	if (s == "single-hip" || s == "hip")     { out = ExecMode::SingleHip;     return true; }
	if (s == "single-cuda" || s == "cuda")   { out = ExecMode::SingleCuda;    return true; }
	if (s == "layer-split")                  { out = ExecMode::LayerSplit;    return true; }
	if (s == "expert-split")                 { out = ExecMode::ExpertSplit;   return true; }
	if (s == "speculative")                  { out = ExecMode::Speculative;   return true; }
	if (s == "prefill-decode")               { out = ExecMode::PrefillDecode; return true; }
	if (s == "prefill-accel") {
		out = ExecMode::PrefillAccel;
		return true;
	}
	return false;
}

inline const char *mode_name(ExecMode m)
{
	return exec_mode_name(m);
}

inline bool parse_draft_mode(const std::string &s, DraftMode &out)
{
	if (s == "external") { out = DraftMode::External; return true; }
	if (s == "mtp")      { out = DraftMode::Mtp;      return true; }
	if (s == "dflash2")  { out = DraftMode::DFlash2;  return true; }
	if (s == "ngram")    { out = DraftMode::Ngram;    return true; }
	if (s == "eagle3") {
		out = DraftMode::Eagle3;
		return true;
	}
	return false;
}

inline bool parse_gpu(const std::string &s, GpuChoice &out)
{
	if (s == "cpu")                  { out = GpuChoice::Cpu;   return true; }
	if (s == "metal")                { out = GpuChoice::Metal; return true; }
	if (s == "hip" || s == "r9700")  { out = GpuChoice::Hip;   return true; }
	if (s == "cuda")                 { out = GpuChoice::Cuda;  return true; }
	return false;
}

inline bool parse_kv_type(const std::string &s, KvCacheType &out)
{
	if (s == "f16")                     { out = KvCacheType::F16;     return true; }
	if (s == "bf16")                    { out = KvCacheType::BF16;    return true; }
	if (s == "f8_e4m3" || s == "fp8")   { out = KvCacheType::F8_E4M3; return true; }
	if (s == "q8_0")                    { out = KvCacheType::Q8_0;    return true; }
	if (s == "q4_0")                    { out = KvCacheType::Q4_0;    return true; }
	if (s == "tq4")                     { out = KvCacheType::TQ4;     return true; }
	if (s == "tq3")                     { out = KvCacheType::TQ3;     return true; }
	return false;
}

inline bool parse_live_state_format(const std::string &s, RecurrentStateFormat &out)
{
	if (s == "fp32") { out = RecurrentStateFormat::Fp32; return true; }
	if (s == "bf16") { out = RecurrentStateFormat::Bf16; return true; }
	return false;
}

inline bool parse_cached_state_format(const std::string &s, RecurrentStateFormat &out, bool &is_auto)
{
	is_auto = false;
	if (s == "auto") { is_auto = true; return true; }
	if (s == "fp32") { out = RecurrentStateFormat::Fp32; return true; }
	if (s == "bf16") { out = RecurrentStateFormat::Bf16; return true; }
	if (s == "q8_0") { out = RecurrentStateFormat::Q8_0; return true; }
	return false;
}

inline bool parse_matmul_path(const std::string &s, MatmulPath &out)
{
	if (s == "auto")   { out = MatmulPath::Auto;   return true; }
	if (s == "scalar") { out = MatmulPath::Scalar; return true; }
	if (s == "wmma")   { out = MatmulPath::Wmma;   return true; }
	if (s == "mpp")    { out = MatmulPath::Mpp;    return true; }
	return false;
}

inline bool parse_head_screen_mode(const std::string &s, HeadScreenMode &out)
{
	if (s == "auto") { out = HeadScreenMode::Auto; return true; }
	if (s == "on")   { out = HeadScreenMode::On;   return true; }
	if (s == "off")  { out = HeadScreenMode::Off;  return true; }
	return false;
}

inline bool parse_moe_cold_tier(const std::string &s, MoeColdTier &out)
{
	if (s == "auto") {
		out = MoeColdTier::Auto;
		return true;
	}
	if (s == "gpu-stream") {
		out = MoeColdTier::GpuStream;
		return true;
	}
	if (s == "cpu") {
		out = MoeColdTier::Cpu;
		return true;
	}
	return false;
}

inline bool parse_u32(const char *s, uint32_t &out)
{
	if (!s || !std::isdigit(static_cast<unsigned char>(s[0])))
		return false;
	char *end = nullptr;
	errno = 0;
	unsigned long v = std::strtoul(s, &end, 10);
	if (errno != 0 || end == s || *end != '\0' || v > 0xFFFFFFFFul)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

inline bool parse_u64(const char *s, uint64_t &out)
{
	if (!s || !std::isdigit(static_cast<unsigned char>(s[0])))
		return false;
	char *end = nullptr;
	errno = 0;
	unsigned long long v = std::strtoull(s, &end, 10);
	if (errno != 0 || end == s || *end != '\0')
		return false;
	out = static_cast<uint64_t>(v);
	return true;
}

inline bool parse_f32(const char *s, float &out)
{
	if (!s || *s == '\0')
		return false;
	char *end = nullptr;
	errno = 0;
	float v = std::strtof(s, &end);
	if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v))
		return false;
	out = v;
	return true;
}

inline bool parse_f64(const char *s, double &out)
{
	if (!s || *s == '\0')
		return false;
	char *end = nullptr;
	errno = 0;
	double v = std::strtod(s, &end);
	if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v))
		return false;
	out = v;
	return true;
}

inline bool parse_i32(const char *s, int32_t &out)
{
	if (!s || *s == '\0')
		return false;
	if (s[0] != '-' && !std::isdigit(static_cast<unsigned char>(s[0])))
		return false;
	char *end = nullptr;
	errno = 0;
	long v = std::strtol(s, &end, 10);
	if (errno != 0 || end == s || *end != '\0' || v < INT32_MIN || v > INT32_MAX)
		return false;
	out = static_cast<int32_t>(v);
	return true;
}

/* Help text for the shared multimodal flags, appended to each binary's usage output. */
inline const char *vision_usage_text()
{
	return "Vision (multimodal):\n"
	       "  --mmproj <path>             External mmproj GGUF / safetensors vision projector "
	       "(default: embedded vision.* tensors)\n"
	       "  --vision-gpu <dev>          Vision encoder device: auto | metal | hip | cpu | "
	       "none | off | disabled (default: auto)\n"
	       "  --no-vision                 Disable the vision encoder (equivalent to "
	       "--vision-gpu disabled)\n"
	       "  --vision-cache-mb <N>       Host RAM cap for the encoded-image embedding cache "
	       "in MiB (default: 512)\n"
	       "  --max-pdf-pages <N>         Max PDF pages rasterized per document, 1..32 "
	       "(default: 16)\n"
	       "  --pdf-dpi <N>               PDF rasterization DPI, 72..300 (default: 150)\n"
	       "  --allow-image-urls          Let the HTTP server fetch http(s) image/video URLs "
	       "(default: off; SSRF-guarded)\n"
	       "  --video-fps <F>             Default video frame sampling rate in FPS, 0.1..30.0 "
	       "(default: 1.0)\n"
	       "  --max-video-frames <N>      Max frames sampled per video, 1..128 (default: 32)\n"
	       "  --max-video-bytes <N>       Max raw video payload bytes, 1 MiB..256 MiB "
	       "(default: 67108864)\n"
	       "\nAudio (speech-to-text):\n"
	       "  --max-audio-bytes <N>       Max raw audio upload size, 1 MiB..256 MiB "
	       "(default: 26214400)\n"
	       "  --max-audio-seconds <N>     Max decoded audio duration in seconds, 1..28800 "
	       "(default: 7200)\n"
	       "\nAudio (text-to-speech):\n"
	       "  --snac-model <path>         SNAC 24 kHz vocoder path for Orpheus-3B TTS\n"
	       "  --tts-arch <arch>           TTS architecture override: auto | qwen3 | orpheus | "
	       "kokoro (default: auto)\n"
	       "  --max-tts-chars <N>         Max TTS input characters, 64..32768 (default: 4096)\n"
	       "  --max-tts-seconds <N>       Max TTS audio duration in seconds, 1..1800 "
	       "(default: 300)\n";
}

inline void apply_engine_env_defaults(EngineOptions &opts)
{
	if (const char *env_hip = std::getenv("CINDER_HIP_LIB"); env_hip && env_hip[0] != '\0')
		opts.hip_lib_path = env_hip;
	else if (const char *env_mhip = std::getenv("MACRDNA_HIP_LIB"); env_mhip && env_mhip[0] != '\0')
		opts.hip_lib_path = env_mhip;
	if (const char *env_hsaco = std::getenv("CINDER_HSACO"); env_hsaco && env_hsaco[0] != '\0')
		opts.hsaco_path = env_hsaco;
	if (const char *env_cuda = std::getenv("CINDER_CUDA_LIB"); env_cuda && env_cuda[0] != '\0')
		opts.cuda_lib_path = env_cuda;
	else if (const char *env_mcuda = std::getenv("MACNV_CUDA_LIB"); env_mcuda && env_mcuda[0] != '\0')
		opts.cuda_lib_path = env_mcuda;
	if (const char *env_cubin = std::getenv("CINDER_CUBIN"); env_cubin && env_cubin[0] != '\0')
		opts.cubin_path = env_cubin;
	if (const char *env_pol = std::getenv("CINDER_AUTO_POLICY"); env_pol && env_pol[0] != '\0') {
		AutoPolicy p{};
		if (parse_auto_policy(env_pol, p))
			opts.auto_policy = p;
	}
	if (const char *env_disagg = std::getenv("CINDER_AUTO_DISAGG");
	    env_disagg &&
	    (std::strcmp(env_disagg, "1") == 0 || std::strcmp(env_disagg, "true") == 0)) {
		opts.allow_auto_disagg = true;
	}
	if (const char *env_nolsp = std::getenv("CINDER_NO_LAYER_SPLIT_PIPELINE");
	    env_nolsp &&
	    (std::strcmp(env_nolsp, "1") == 0 || std::strcmp(env_nolsp, "true") == 0)) {
		opts.layer_split_pipeline = false;
	}
	if (const char *env_pcdir = std::getenv("CINDER_PREFIX_CACHE_DIR"); env_pcdir && env_pcdir[0] != '\0')
		opts.prefix_cache_dir = env_pcdir;
	if (const char *env_swdir = std::getenv("CINDER_KV_SWAP_DIR");
	    env_swdir && env_swdir[0] != '\0')
		opts.kv_swap_dir = env_swdir;
	if (const char *env_cal = std::getenv("CINDER_CALIBRATION_PATH");
	    env_cal && env_cal[0] != '\0')
		opts.calibration_path = env_cal;
	if (const char *env_nocal = std::getenv("CINDER_NO_CALIBRATION");
	    env_nocal && (std::strcmp(env_nocal, "1") == 0 || std::strcmp(env_nocal, "true") == 0))
		opts.no_calibration = true;
}

struct EngineCliState {
	bool first_gpu_set = false;
	bool second_gpu_set = false;
	bool kv_type_k_set = false;
	bool kv_type_v_set = false;
	bool prefix_cache_dir_set = false;
	bool hybrid_agree_set = false;
	bool pd_min_prompt_tokens_set = false;
	bool matmul_path_set = false;
	bool force_staged_set = false;
	bool split_layer_set = false;
	bool expert_ratio_set = false;
};

/*
 * Try to parse a shared EngineOptions CLI flag at argv[i].
 * Returns:
 *   1  if flag was recognized and parsed cleanly
 *   0  if flag is not a shared EngineOptions flag
 *  -1  if flag was recognized but invalid (error already printed to stderr)
 */
inline int try_parse_engine_flag(int argc, char **argv, int &i,
				 EngineOptions &opts, EngineCliState &state)
{
	auto require_arg = [&](const char *flag) -> const char * {
		if (i + 1 >= argc) {
			std::fprintf(stderr, "Error: %s requires a value\n", flag);
			return nullptr;
		}
		return argv[++i];
	};

	const std::string arg(argv[i]);
	if (arg == "--model" || arg == "-m") {
		const char *v = require_arg(arg.c_str());
		if (!v) return -1;
		opts.model_path = v;
		return 1;
	}
	if (arg == "--draft-model") {
		const char *v = require_arg("--draft-model");
		if (!v) return -1;
		opts.draft_model_path = v;
		return 1;
	}
	if (arg == "--mtp-model") {
		const char *v = require_arg("--mtp-model");
		if (!v) return -1;
		opts.mtp_model_path = v;
		return 1;
	}
	if (arg == "--dflash2-model") {
		const char *v = require_arg("--dflash2-model");
		if (!v) return -1;
		opts.dflash2_model_path = v;
		return 1;
	}
	if (arg == "--eagle3-model") {
		const char *v = require_arg("--eagle3-model");
		if (!v)
			return -1;
		opts.eagle3_model_path = v;
		return 1;
	}
	if (arg == "--draft-hybrid-agree") {
		const char *v = require_arg("--draft-hybrid-agree");
		if (!v || !parse_u32(v, opts.hybrid_draft.copy_agree_tokens)) {
			std::fprintf(stderr, "Error: invalid --draft-hybrid-agree (expected a token count >= 0)\n");
			return -1;
		}
		state.hybrid_agree_set = true;
		return 1;
	}
	if (arg == "--no-prompt-copy") {
		opts.hybrid_draft.enable_prompt_copy = false;
		return 1;
	}
	if (arg == "--ngram-min-match") {
		const char *v = require_arg("--ngram-min-match");
		if (!v || !parse_u32(v, opts.ngram_min_match) || opts.ngram_min_match == 0u ||
		    opts.ngram_min_match > 64u) {
			std::fprintf(stderr,
				     "Error: invalid --ngram-min-match (expected integer in 1..64)\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--adaptive-draft") {
		opts.adaptive_draft.enabled  = true;
		opts.adaptive_draft_explicit = true;
		return 1;
	}
	if (arg == "--no-adaptive-draft") {
		opts.adaptive_draft.enabled  = false;
		opts.adaptive_draft_explicit = true;
		return 1;
	}
	if (arg == "--spec-calibrate") {
		opts.spec_calibrate_hold_costs = true;
		return 1;
	}
	if (arg == "--no-spec-calibrate") {
		opts.spec_calibrate_hold_costs = false;
		return 1;
	}
	if (arg == "--mode") {
		const char *v = require_arg("--mode");
		if (!v) {
			std::fprintf(stderr, "Error: invalid --mode ''\n");
			return -1;
		}
		if (std::strcmp(v, "auto") == 0) {
			opts.auto_mode = true;
			opts.mode      = ExecMode::SingleMetal;
			return 1;
		}
		if (!parse_mode(v, opts.mode)) {
			std::fprintf(stderr, "Error: invalid --mode '%s'\n", v);
			return -1;
		}
		opts.auto_mode = false;
		return 1;
	}
	if (arg == "--auto-policy") {
		const char *v = require_arg("--auto-policy");
		if (!v || !parse_auto_policy(v, opts.auto_policy)) {
			std::fprintf(stderr,
			             "Error: invalid --auto-policy '%s' (expected "
			             "hip-first|metal-first|unified-first|metal-only|prefill-first|"
			             "cuda-first)\n",
			             v ? v : "");
			return -1;
		}
		return 1;
	}
	if (arg == "--auto-disagg") {
		opts.allow_auto_disagg = true;
		return 1;
	}
	if (arg == "--no-auto-disagg") {
		opts.allow_auto_disagg = false;
		return 1;
	}
	if (arg == "--no-layer-split-pipeline") {
		opts.layer_split_pipeline = false;
		return 1;
	}
	if (arg == "--split-layer") {
		const char *v = require_arg("--split-layer");
		if (!v || !parse_u32(v, opts.split_layer)) {
			std::fprintf(stderr, "Error: invalid --split-layer\n");
			return -1;
		}
		state.split_layer_set = (opts.split_layer > 0u);
		return 1;
	}
	if (arg == "--hip-vram-budget-gb") {
		const char *v = require_arg("--hip-vram-budget-gb");
		if (!v || !parse_f32(v, opts.hip_vram_budget_gb) || opts.hip_vram_budget_gb < 0.0f) {
			std::fprintf(stderr, "Error: invalid --hip-vram-budget-gb (must be >= 0; 0 = auto)\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--cuda-vram-budget-gb") {
		const char *v = require_arg("--cuda-vram-budget-gb");
		if (!v || !parse_f32(v, opts.cuda_vram_budget_gb) || opts.cuda_vram_budget_gb < 0.0f) {
			std::fprintf(stderr, "Error: invalid --cuda-vram-budget-gb (must be >= 0; 0 = auto)\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--metal-vram-budget-gb") {
		const char *v = require_arg("--metal-vram-budget-gb");
		if (!v || !parse_f32(v, opts.metal_vram_budget_gb) || opts.metal_vram_budget_gb < 0.0f) {
			std::fprintf(stderr, "Error: invalid --metal-vram-budget-gb (must be >= 0; 0 = auto)\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--expert-ratio") {
		const char *v = require_arg("--expert-ratio");
		if (!v || !parse_f32(v, opts.expert_ratio) ||
		    opts.expert_ratio < 0.0f || opts.expert_ratio > 1.0f) {
			std::fprintf(stderr, "Error: invalid --expert-ratio (must be in [0.0, 1.0])\n");
			return -1;
		}
		state.expert_ratio_set = (opts.expert_ratio > 0.0f);
		return 1;
	}
	if (arg == "--moe-cache-gb") {
		const char *v = require_arg("--moe-cache-gb");
		if (!v || !parse_f32(v, opts.moe_cache_gb) || opts.moe_cache_gb < 0.0f) {
			std::fprintf(
				stderr,
				"Error: invalid --moe-cache-gb (must be finite >= 0; 0 = auto)\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--moe-cache-slots") {
		const char *v = require_arg("--moe-cache-slots");
		if (!v || !parse_u32(v, opts.moe_cache_slots)) {
			std::fprintf(stderr, "Error: invalid --moe-cache-slots (must be integer >= "
			                     "0; 0 = auto)\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--moe-cold-tier") {
		const char *v = require_arg("--moe-cold-tier");
		if (!v || !parse_moe_cold_tier(v, opts.moe_cold_tier)) {
			std::fprintf(stderr,
			             "Error: invalid --moe-cold-tier '%s' (expected "
			             "auto|gpu-stream|cpu)\n",
			             v ? v : "");
			return -1;
		}
		return 1;
	}
	if (arg == "--draft-mode") {
		const char *v = require_arg("--draft-mode");
		if (!v || !parse_draft_mode(v, opts.draft_mode)) {
			std::fprintf(stderr, "Error: invalid --draft-mode '%s'\n", v ? v : "");
			return -1;
		}
		return 1;
	}
	if (arg == "--first-gpu") {
		const char *v = require_arg("--first-gpu");
		if (!v || !parse_gpu(v, opts.first_gpu)) {
			std::fprintf(stderr, "Error: invalid --first-gpu\n");
			return -1;
		}
		state.first_gpu_set = true;
		return 1;
	}
	if (arg == "--second-gpu") {
		const char *v = require_arg("--second-gpu");
		if (!v || !parse_gpu(v, opts.second_gpu)) {
			std::fprintf(stderr, "Error: invalid --second-gpu\n");
			return -1;
		}
		state.second_gpu_set = true;
		return 1;
	}
	if (arg == "--prefill-gpu") {
		const char *v = require_arg("--prefill-gpu");
		if (!v || !parse_gpu(v, opts.prefill_gpu)) {
			std::fprintf(stderr, "Error: invalid --prefill-gpu\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--decode-gpu") {
		const char *v = require_arg("--decode-gpu");
		if (!v || !parse_gpu(v, opts.decode_gpu)) {
			std::fprintf(stderr, "Error: invalid --decode-gpu\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--draft-gpu") {
		const char *v = require_arg("--draft-gpu");
		if (!v || !parse_gpu(v, opts.draft_gpu)) {
			std::fprintf(stderr, "Error: invalid --draft-gpu\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--target-gpu") {
		const char *v = require_arg("--target-gpu");
		if (!v || !parse_gpu(v, opts.target_gpu)) {
			std::fprintf(stderr, "Error: invalid --target-gpu\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--draft-tokens") {
		const char *v = require_arg("--draft-tokens");
		if (!v || !parse_u32(v, opts.draft_tokens) || opts.draft_tokens == 0u) {
			std::fprintf(stderr, "Error: invalid --draft-tokens\n");
			return -1;
		}
		opts.draft_tokens_explicit = true;
		return 1;
	}
	if (arg == "--max-tokens") {
		const char *v = require_arg("--max-tokens");
		if (!v || !parse_u32(v, opts.max_tokens)) {
			std::fprintf(stderr, "Error: invalid --max-tokens\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--context-len" || arg == "--context") {
		const char *v = require_arg(arg.c_str());
		if (v && (std::strcmp(v, "auto") == 0 || std::strcmp(v, "0") == 0)) {
			opts.context_len = 0u;
			return 1;
		}
		if (!v || !parse_u32(v, opts.context_len) || opts.context_len == 0u) {
			std::fprintf(stderr, "Error: invalid %s\n", arg.c_str());
			return -1;
		}
		return 1;
	}
	if (arg == "--prefill-chunk") {
		const char *v = require_arg("--prefill-chunk");
		if (!v || !parse_u32(v, opts.prefill_chunk)) {
			std::fprintf(stderr, "Error: invalid --prefill-chunk (must be >= 0; 0 = auto)\n");
			return -1;
		}
		/* 0 asks the engine to size the chunk itself; any positive value is used as given. */
		opts.prefill_chunk_explicit = (opts.prefill_chunk > 0u);
		return 1;
	}
	if (arg == "--prefix-cache-slots") {
		const char *v = require_arg("--prefix-cache-slots");
		if (!v || !parse_u32(v, opts.prefix_cache_slots)) {
			std::fprintf(stderr, "Error: invalid --prefix-cache-slots\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--prefix-cache-mb") {
		const char *v = require_arg("--prefix-cache-mb");
		uint32_t mb = 0u;
		if (!v || !parse_u32(v, mb)) {
			std::fprintf(stderr, "Error: invalid --prefix-cache-mb\n");
			return -1;
		}
		opts.prefix_cache_mb = mb;
		return 1;
	}
	if (arg == "--prefix-cache-disk-mb") {
		const char *v = require_arg("--prefix-cache-disk-mb");
		uint32_t mb = 0u;
		if (!v || !parse_u32(v, mb)) {
			std::fprintf(stderr, "Error: invalid --prefix-cache-disk-mb\n");
			return -1;
		}
		opts.prefix_cache_disk_mb = mb;
		return 1;
	}
	if (arg == "--prefix-cache-dir") {
		const char *v = require_arg("--prefix-cache-dir");
		if (!v || v[0] == '\0') {
			std::fprintf(stderr, "Error: invalid --prefix-cache-dir\n");
			return -1;
		}
		opts.prefix_cache_dir     = v;
		state.prefix_cache_dir_set = true;
		return 1;
	}
	if (arg == "--prefix-cache-disk-writes-gb") {
		const char *v = require_arg("--prefix-cache-disk-writes-gb");
		if (!v || !parse_u32(v, opts.prefix_cache_disk_writes_gb)) {
			std::fprintf(stderr, "Error: invalid --prefix-cache-disk-writes-gb\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--cache-history-spacing") {
		const char *v = require_arg("--cache-history-spacing");
		if (!v || !parse_u32(v, opts.cache_history_spacing)) {
			std::fprintf(stderr, "Error: invalid --cache-history-spacing\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--weights") {
		const char *v = require_arg("--weights");
		if (!v || !parse_isq_option(v, opts.isq)) {
			std::fprintf(stderr,
			             "Error: invalid --weights '%s' (expected "
			             "none|auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4)\n",
			             v ? v : "");
			return -1;
		}
		return 1;
	}
	if (arg == "--lora") {
		const char *v = require_arg("--lora");
		LoraSpec spec{};
		std::string lerr;
		if (!v || !parse_lora_spec(v, spec, &lerr)) {
			std::fprintf(stderr, "Error: invalid --lora '%s': %s\n", v ? v : "",
			             lerr.c_str());
			return -1;
		}
		opts.loras.push_back(std::move(spec));
		return 1;
	}
	if (arg == "--kv-type") {
		const char *v = require_arg("--kv-type");
		KvCacheType t{};
		if (!v || !parse_kv_type(v, t)) {
			std::fprintf(stderr, "Error: invalid --kv-type '%s' (expected f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3)\n",
				     v ? v : "");
			return -1;
		}
		if (!state.kv_type_k_set)
			opts.kv_type_k = t;
		if (!state.kv_type_v_set)
			opts.kv_type_v = t;
		return 1;
	}
	if (arg == "--kv-type-k") {
		const char *v = require_arg("--kv-type-k");
		if (!v || !parse_kv_type(v, opts.kv_type_k)) {
			std::fprintf(stderr, "Error: invalid --kv-type-k '%s' (expected f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3)\n",
				     v ? v : "");
			return -1;
		}
		state.kv_type_k_set = true;
		return 1;
	}
	if (arg == "--kv-type-v") {
		const char *v = require_arg("--kv-type-v");
		if (!v || !parse_kv_type(v, opts.kv_type_v)) {
			std::fprintf(stderr, "Error: invalid --kv-type-v '%s' (expected f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3)\n",
				     v ? v : "");
			return -1;
		}
		state.kv_type_v_set = true;
		return 1;
	}
	if (arg == "--state-format") {
		const char *v = require_arg("--state-format");
		if (!v || !parse_live_state_format(v, opts.state_format)) {
			std::fprintf(stderr, "Error: invalid --state-format '%s' (expected fp32|bf16)\n",
				     v ? v : "");
			return -1;
		}
		return 1;
	}
	if (arg == "--cached-state-format") {
		const char *v = require_arg("--cached-state-format");
		RecurrentStateFormat fmt = opts.cached_state_format;
		bool                 is_auto = false;
		if (!v || !parse_cached_state_format(v, fmt, is_auto)) {
			std::fprintf(stderr, "Error: invalid --cached-state-format '%s' (expected auto|fp32|bf16|q8_0)\n",
				     v ? v : "");
			return -1;
		}
		opts.cached_state_format_auto = is_auto;
		if (!is_auto)
			opts.cached_state_format = fmt;
		return 1;
	}
	if (arg == "--kv-pool-tokens") {
		const char *v = require_arg("--kv-pool-tokens");
		if (!v || !parse_u32(v, opts.kv_pool_tokens)) {
			std::fprintf(stderr, "Error: invalid --kv-pool-tokens\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--kv-pool-grow") {
		opts.kv_pool_grow = true;
		return 1;
	}
	if (arg == "--no-kv-pool-grow") {
		opts.kv_pool_grow = false;
		return 1;
	}
	if (arg == "--kv-swap-ram-mb") {
		const char *v = require_arg("--kv-swap-ram-mb");
		uint32_t mb = 0u;
		if (!v || !parse_u32(v, mb)) {
			std::fprintf(stderr, "Error: invalid --kv-swap-ram-mb\n");
			return -1;
		}
		opts.kv_swap_ram_mb = mb;
		return 1;
	}
	if (arg == "--kv-swap-disk-mb") {
		const char *v = require_arg("--kv-swap-disk-mb");
		uint32_t mb = 0u;
		if (!v || !parse_u32(v, mb)) {
			std::fprintf(stderr, "Error: invalid --kv-swap-disk-mb\n");
			return -1;
		}
		opts.kv_swap_disk_mb = mb;
		return 1;
	}
	if (arg == "--kv-swap-dir") {
		const char *v = require_arg("--kv-swap-dir");
		if (!v || v[0] == '\0') {
			std::fprintf(stderr, "Error: invalid --kv-swap-dir\n");
			return -1;
		}
		opts.kv_swap_dir = v;
		return 1;
	}
	if (arg == "--kv-swap-disk-writes-gb") {
		const char *v = require_arg("--kv-swap-disk-writes-gb");
		if (!v || !parse_u32(v, opts.kv_swap_disk_writes_gb)) {
			std::fprintf(stderr, "Error: invalid --kv-swap-disk-writes-gb\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--matmul-path") {
		const char *v = require_arg("--matmul-path");
		if (!v || !parse_matmul_path(v, opts.matmul_path)) {
			std::fprintf(stderr, "Error: invalid --matmul-path '%s' (expected auto|scalar|wmma|mpp)\n",
				     v ? v : "");
			return -1;
		}
		state.matmul_path_set = true;
		return 1;
	}
	if (arg == "--wire-f32") {
		opts.wire_f32 = true;
		return 1;
	}
	if (arg == "--force-staged") {
		opts.force_staged = true;
		state.force_staged_set = true;
		return 1;
	}
	if (arg == "--calibration") {
		const char *v = require_arg("--calibration");
		if (!v || v[0] == '\0') {
			std::fprintf(stderr, "Error: --calibration requires a non-empty path\n");
			return -1;
		}
		opts.calibration_path = v;
		opts.no_calibration = false;
		return 1;
	}
	if (arg == "--no-calibration") {
		opts.no_calibration = true;
		return 1;
	}
	if (arg == "--hip-lib") {
		const char *v = require_arg("--hip-lib");
		if (!v) return -1;
		opts.hip_lib_path = v;
		return 1;
	}
	if (arg == "--hsaco") {
		const char *v = require_arg("--hsaco");
		if (!v) return -1;
		opts.hsaco_path = v;
		return 1;
	}
	if (arg == "--no-hip-graph") {
		opts.enable_hip_graph = false;
		return 1;
	}
	if (arg == "--cuda-lib") {
		const char *v = require_arg("--cuda-lib");
		if (!v) return -1;
		opts.cuda_lib_path = v;
		return 1;
	}
	if (arg == "--cubin") {
		const char *v = require_arg("--cubin");
		if (!v) return -1;
		opts.cubin_path = v;
		return 1;
	}
	if (arg == "--no-cuda-graph") {
		opts.enable_cuda_graph = false;
		return 1;
	}
	if (arg == "--fast-prefill") {
		opts.fast_prefill = true;
		return 1;
	}
	if (arg == "--head-screen") {
		const char *v = require_arg("--head-screen");
		if (!v || !parse_head_screen_mode(v, opts.head_screen)) {
			std::fprintf(stderr, "Error: invalid --head-screen '%s' (expected auto|on|off)\n",
				     v ? v : "");
			return -1;
		}
		return 1;
	}
	if (arg == "--chat-template-file") {
		const char *v = require_arg("--chat-template-file");
		if (!v) return -1;
		opts.chat_template_file = v;
		return 1;
	}
	if (arg == "--min-p") {
		const char *v = require_arg("--min-p");
		if (!v || !parse_f32(v, opts.min_p) || opts.min_p < 0.0f || opts.min_p > 1.0f) {
			std::fprintf(stderr, "Error: invalid --min-p (must be in [0.0, 1.0])\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--typical-p") {
		const char *v = require_arg("--typical-p");
		if (!v || !parse_f32(v, opts.typical_p) || opts.typical_p <= 0.0f ||
		    opts.typical_p > 1.0f) {
			std::fprintf(stderr,
			             "Error: invalid --typical-p (must be in (0.0, 1.0])\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--repeat-penalty") {
		const char *v = require_arg("--repeat-penalty");
		if (!v || !parse_f32(v, opts.repeat_penalty) || opts.repeat_penalty <= 0.0f ||
		    opts.repeat_penalty > 10.0f) {
			std::fprintf(stderr,
			             "Error: invalid --repeat-penalty (must be in (0.0, 10.0])\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--repeat-last-n") {
		const char *v = require_arg("--repeat-last-n");
		if (!v || !parse_i32(v, opts.repeat_last_n) || opts.repeat_last_n < -1 ||
		    opts.repeat_last_n > 4096) {
			std::fprintf(stderr,
			             "Error: invalid --repeat-last-n (must be -1 or in 0..4096)\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--xtc-probability") {
		const char *v = require_arg("--xtc-probability");
		if (!v || !parse_f32(v, opts.xtc_probability) || opts.xtc_probability < 0.0f ||
		    opts.xtc_probability > 1.0f) {
			std::fprintf(stderr,
			             "Error: invalid --xtc-probability (must be in [0.0, 1.0])\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--xtc-threshold") {
		const char *v = require_arg("--xtc-threshold");
		if (!v || !parse_f32(v, opts.xtc_threshold) || opts.xtc_threshold < 0.0f ||
		    opts.xtc_threshold > 0.5f) {
			std::fprintf(stderr,
			             "Error: invalid --xtc-threshold (must be in [0.0, 0.5])\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--dry-multiplier") {
		const char *v = require_arg("--dry-multiplier");
		if (!v || !parse_f32(v, opts.dry_multiplier) || opts.dry_multiplier < 0.0f ||
		    opts.dry_multiplier > 10.0f) {
			std::fprintf(stderr,
			             "Error: invalid --dry-multiplier (must be in [0.0, 10.0])\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--dry-base") {
		const char *v = require_arg("--dry-base");
		if (!v || !parse_f32(v, opts.dry_base) || opts.dry_base < 1.0f ||
		    opts.dry_base > 10.0f) {
			std::fprintf(stderr,
			             "Error: invalid --dry-base (must be in [1.0, 10.0])\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--dry-allowed-length") {
		const char *v = require_arg("--dry-allowed-length");
		if (!v || !parse_u32(v, opts.dry_allowed_length) || opts.dry_allowed_length < 1u ||
		    opts.dry_allowed_length > 256u) {
			std::fprintf(stderr,
			             "Error: invalid --dry-allowed-length (must be in 1..256)\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--dry-penalty-last-n") {
		const char *v = require_arg("--dry-penalty-last-n");
		if (!v || !parse_i32(v, opts.dry_penalty_last_n) || opts.dry_penalty_last_n < -1 ||
		    opts.dry_penalty_last_n > 4096) {
			std::fprintf(
				stderr,
				"Error: invalid --dry-penalty-last-n (must be -1 or in 0..4096)\n");
			return -1;
		}
		return 1;
	}
	if (arg == "--dry-sequence-breaker") {
		const char *v = require_arg("--dry-sequence-breaker");
		if (!v || v[0] == '\0' || std::strlen(v) > 64u ||
		    opts.dry_sequence_breakers.size() >= 64u) {
			std::fprintf(stderr, "Error: invalid --dry-sequence-breaker\n");
			return -1;
		}
		opts.dry_sequence_breakers.emplace_back(v);
		return 1;
	}
	if (arg == "--mmproj") {
		const char *v = require_arg("--mmproj");
		if (!v || v[0] == '\0') {
			std::fprintf(stderr, "Error: invalid --mmproj\n");
			return -1;
		}
		opts.mmproj_path = v;
		return 1;
	}
	if (arg == "--vision-gpu") {
		const char *v = require_arg("--vision-gpu");
		if (!v || !parse_vision_gpu(v, opts.vision_gpu)) {
			std::fprintf(stderr,
				     "Error: invalid --vision-gpu '%s' (expected auto|metal|hip|cpu|none|off|disabled)\n",
				     v ? v : "");
			return -1;
		}
		return 1;
	}
	if (arg == "--no-vision") {
		opts.vision_gpu = VisionGpuChoice::Disabled;
		return 1;
	}
	if (arg == "--vision-cache-mb") {
		const char *v = require_arg("--vision-cache-mb");
		uint32_t mb = 0u;
		if (!v || !parse_u32(v, mb)) {
			std::fprintf(stderr, "Error: invalid --vision-cache-mb\n");
			return -1;
		}
		opts.vision_cache_mb = mb;
		return 1;
	}
	if (arg == "--max-pdf-pages") {
		const char *v = require_arg("--max-pdf-pages");
		uint32_t pages = 0u;
		if (!v || !parse_u32(v, pages) || pages < 1u || pages > 32u) {
			std::fprintf(stderr, "Error: invalid --max-pdf-pages (must be in 1..32)\n");
			return -1;
		}
		opts.max_pdf_pages = pages;
		return 1;
	}
	if (arg == "--pdf-dpi") {
		const char *v = require_arg("--pdf-dpi");
		uint32_t dpi = 0u;
		if (!v || !parse_u32(v, dpi) || dpi < 72u || dpi > 300u) {
			std::fprintf(stderr, "Error: invalid --pdf-dpi (must be in 72..300)\n");
			return -1;
		}
		opts.pdf_dpi = dpi;
		return 1;
	}
	if (arg == "--allow-image-urls") {
		opts.allow_image_urls = true;
		return 1;
	}
	if (arg == "--video-fps") {
		const char *v = require_arg("--video-fps");
		double fps = 0.0;
		if (!v || !parse_f64(v, fps) || !std::isfinite(fps) || fps < 0.1 || fps > 30.0) {
			std::fprintf(stderr, "Error: invalid --video-fps (must be in 0.1..30.0)\n");
			return -1;
		}
		opts.video_fps = fps;
		return 1;
	}
	if (arg == "--max-video-frames") {
		const char *v = require_arg("--max-video-frames");
		uint32_t mf = 0u;
		if (!v || !parse_u32(v, mf) || mf < 1u || mf > 128u) {
			std::fprintf(stderr,
			             "Error: invalid --max-video-frames (must be in 1..128)\n");
			return -1;
		}
		opts.max_video_frames = mf;
		return 1;
	}
	if (arg == "--max-video-bytes") {
		const char *v = require_arg("--max-video-bytes");
		uint64_t mb = 0u;
		constexpr uint64_t kMinVideoBytes = 1024ull * 1024ull;
		constexpr uint64_t kMaxVideoBytes = 256ull * 1024ull * 1024ull;
		if (!v || !parse_u64(v, mb) || mb < kMinVideoBytes || mb > kMaxVideoBytes) {
			std::fprintf(stderr, "Error: invalid --max-video-bytes (must be in "
			                     "1048576..268435456)\n");
			return -1;
		}
		opts.max_video_bytes = static_cast<size_t>(mb);
		return 1;
	}
	if (arg == "--max-audio-bytes") {
		const char *v = require_arg("--max-audio-bytes");
		uint64_t mb = 0u;
		if (!v || !parse_u64(v, mb) || mb < kMinMaxAudioBytes || mb > kMaxMaxAudioBytes) {
			std::fprintf(stderr,
			             "Error: invalid --max-audio-bytes (must be in %llu..%llu)\n",
			             static_cast<unsigned long long>(kMinMaxAudioBytes),
			             static_cast<unsigned long long>(kMaxMaxAudioBytes));
			return -1;
		}
		opts.max_audio_bytes = static_cast<size_t>(mb);
		return 1;
	}
	if (arg == "--max-audio-seconds") {
		const char *v = require_arg("--max-audio-seconds");
		uint32_t sec = 0u;
		if (!v || !parse_u32(v, sec) || sec < 1u || sec > kMaxAudioSec) {
			std::fprintf(stderr,
			             "Error: invalid --max-audio-seconds (must be in 1..%u)\n",
			             kMaxAudioSec);
			return -1;
		}
		opts.max_audio_seconds = sec;
		return 1;
	}
	if (arg == "--max-tts-chars") {
		const char *v = require_arg("--max-tts-chars");
		uint32_t chars = 0u;
		if (!v || !parse_u32(v, chars) || chars < kMinMaxTtsChars ||
		    chars > kMaxMaxTtsChars) {
			std::fprintf(stderr, "Error: invalid --max-tts-chars (must be in %u..%u)\n",
			             kMinMaxTtsChars, kMaxMaxTtsChars);
			return -1;
		}
		opts.max_tts_chars = chars;
		return 1;
	}
	if (arg == "--snac-model") {
		const char *v = require_arg("--snac-model");
		if (!v || v[0] == '\0') {
			std::fprintf(stderr, "Error: invalid --snac-model\n");
			return -1;
		}
		opts.snac_model_path = v;
		return 1;
	}
	if (arg == "--tts-arch") {
		const char *v = require_arg("--tts-arch");
		if (!v || !parse_tts_arch_override(v, opts.tts_arch)) {
			std::fprintf(stderr,
			             "Error: invalid --tts-arch '%s' (expected auto | qwen3 | "
			             "orpheus | kokoro)\n",
			             v ? v : "");
			return -1;
		}
		return 1;
	}
	if (arg == "--max-tts-seconds") {
		const char *v = require_arg("--max-tts-seconds");
		uint32_t sec = 0u;
		if (!v || !parse_u32(v, sec) || sec < kMinMaxTtsSec || sec > kMaxMaxTtsSec) {
			std::fprintf(stderr,
			             "Error: invalid --max-tts-seconds (must be in %u..%u)\n",
			             kMinMaxTtsSec, kMaxMaxTtsSec);
			return -1;
		}
		opts.max_tts_seconds = sec;
		return 1;
	}
	if (arg == "--pd-min-prompt-tokens") {
		const char *v = require_arg("--pd-min-prompt-tokens");
		if (!v || !parse_u32(v, opts.pd_min_prompt_tokens)) {
			std::fprintf(stderr, "Error: invalid --pd-min-prompt-tokens (expected a "
			                     "token count >= 0)\n");
			return -1;
		}
		state.pd_min_prompt_tokens_set = true;
		return 1;
	}
	return 0;
}

inline void finalize_engine_options(EngineOptions &opts, const EngineCliState &state)
{
	/* Default expert-split placement: Metal primary trunk + HIP worker experts */
	if (opts.mode == ExecMode::ExpertSplit) {
		if (!state.first_gpu_set)
			opts.first_gpu = GpuChoice::Metal;
		if (!state.second_gpu_set)
			opts.second_gpu = GpuChoice::Hip;
	}
	/*
	 * Hybrid prompt-copy widens every verify pass to 17 rows, and the recurrent-state history ring with it. Same-GPU
	 * drafting (dflash2, same-GPU mtp) takes it by default; cross-GPU speculation keeps --draft-tokens + 1 rows unless
	 * --draft-hybrid-agree asks for prompt-copy explicitly.
	 */
	if (opts.mode == ExecMode::Speculative && opts.draft_mode != DraftMode::External &&
	    opts.draft_gpu != opts.target_gpu && !state.hybrid_agree_set)
		opts.hybrid_draft.enable_prompt_copy = false;
	if (!state.pd_min_prompt_tokens_set)
		opts.pd_min_prompt_tokens = kDefaultPdMinPromptTokens;
	opts.explicit_flags.cli_parsed = true;
	opts.explicit_flags.matmul_path_set = state.matmul_path_set;
	opts.explicit_flags.force_staged_set = state.force_staged_set;
	opts.explicit_flags.pd_min_prompt_tokens_set = state.pd_min_prompt_tokens_set;
	opts.explicit_flags.split_layer_set = state.split_layer_set;
	opts.explicit_flags.expert_ratio_set = state.expert_ratio_set;
	opts.explicit_flags.prefill_chunk_set = opts.prefill_chunk_explicit;
}

} /* namespace cinder::cli */

#endif /* CINDER_ENGINE_CLI_OPTIONS_H */
