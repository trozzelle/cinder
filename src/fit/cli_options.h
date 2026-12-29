/*
 * Cinder Stage 2b.3a: engine/cli_options.h
 *
 * Shared EngineOptions CLI flag and environment parsing helpers used by both
 * `cinder-infer` (engine/main.cpp) and `cinder-serve` (engine/serve_main.cpp).
 */
#ifndef CINDER_ENGINE_CLI_OPTIONS_H
#define CINDER_ENGINE_CLI_OPTIONS_H

#include "core/audio_config.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "fit/model_fit.h"
#include "core/tts_config.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace cinder::cli {

inline bool parse_mode(const std::string &s, ExecMode &out)
{
	return cinder::parse_exec_mode(s, out);
}

inline const char *mode_name(ExecMode m)
{
	return cinder::exec_mode_name(m);
}

inline bool parse_draft_mode(const std::string &s, DraftMode &out)
{
	return cinder::parse_draft_mode_name(s, out);
}

inline bool parse_gpu(const std::string &s, GpuChoice &out)
{
	return cinder::parse_backend_kind(s, out);
}

inline bool parse_kv_type(const std::string &s, KvCacheType &out)
{
	return cinder::parse_kv_cache_type(s, out);
}

using cinder::parse_cached_state_format;
using cinder::parse_live_state_format;

inline bool parse_matmul_path(const std::string &s, MatmulPath &out)
{
	return cinder::parse_matmul_path_name(s, out);
}

inline bool parse_head_screen_mode(const std::string &s, HeadScreenMode &out)
{
	return cinder::parse_head_screen_mode_name(s, out);
}

inline bool parse_moe_cold_tier(const std::string &s, MoeColdTier &out)
{
	return cinder::parse_moe_cold_tier_name(s, out);
}

inline bool parse_u32(const char *s, uint32_t &out)
{
	return s != nullptr && cinder::parse_option_u32(s, out);
}

inline bool parse_u64(const char *s, uint64_t &out)
{
	return s != nullptr && cinder::parse_option_u64(s, out);
}

inline bool parse_f32(const char *s, float &out)
{
	return s != nullptr && cinder::parse_option_f32(s, out);
}

inline bool parse_f64(const char *s, double &out)
{
	return s != nullptr && cinder::parse_option_f64(s, out);
}

inline bool parse_i32(const char *s, int32_t &out)
{
	return s != nullptr && cinder::parse_option_i32(s, out);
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

using EngineCliState = cinder::EngineCliState;

/*
 * Try to parse a shared EngineOptions CLI flag at argv[i].
 * Returns:
 *   1  if flag was recognized and parsed cleanly
 *   0  if flag is not a shared EngineOptions flag
 *  -1  if flag was recognized but invalid (error already printed to stderr)
 */
inline int try_parse_engine_flag(int argc, char **argv, int &i, EngineOptions &opts,
                                 EngineCliState &state)
{
	bool handled = false;
	std::string err;
	const int rc =
		cinder::parse_bound_engine_flag(argv[i], i, argc, argv, opts, handled, err, &state);
	if (!handled)
		return 0;
	if (rc != 0) {
		std::fprintf(stderr, "%s\n", err.c_str());
		return -1;
	}
	return 1;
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
	const bool hybrid_agree_set =
		state.hybrid_agree_set || opts.explicit_flags.draft_hybrid_agree_set;
	if (opts.mode == ExecMode::Speculative && opts.draft_mode != DraftMode::External &&
	    opts.draft_gpu != opts.target_gpu && !hybrid_agree_set)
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
	opts.explicit_flags.draft_hybrid_agree_set = hybrid_agree_set;
}

} /* namespace cinder::cli */

#endif /* CINDER_ENGINE_CLI_OPTIONS_H */
