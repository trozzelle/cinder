/*
 * Cinder: core/engine_options/option_binders_placement_kv.cpp
 *
 * Placement, speculative draft, context/prefill-chunk, LoRA, and KV-cache /
 * recurrent state format option callbacks.
 */
#include "core/engine_options/internal/engine_options_internal.h"

#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/kv_types.h"
#include "core/lora_types.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::engine_options_detail
{
namespace
{

bool loras_equal(const std::vector<LoraSpec> &a, const std::vector<LoraSpec> &b)
{
	if (a.size() != b.size())
		return false;
	for (size_t i = 0u; i < a.size(); ++i) {
		if (a[i].name != b[i].name || a[i].path != b[i].path || a[i].scale != b[i].scale)
			return false;
	}
	return true;
}

} /* namespace */

int parse_mode_opt(const EngineOptionSpec &, const char *, const char *val, EngineOptions &opts,
                   EngineCliState *, std::string &err)
{
	if (!val) {
		err = "Error: invalid --mode ''";
		return -EINVAL;
	}
	if (std::string_view(val) == "auto") {
		opts.auto_mode = true;
		opts.mode = ExecMode::SingleMetal;
		return 0;
	}
	ExecMode m{};
	if (!parse_exec_mode(val, m)) {
		err = "Error: invalid --mode '" + std::string(val) + "'";
		return -EINVAL;
	}
	opts.mode = m;
	opts.auto_mode = false;
	return 0;
}

void emit_mode_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                   const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.auto_mode != defaults.auto_mode || opts.mode != defaults.mode) {
		out.emplace_back(spec.flag);
		out.emplace_back(opts.auto_mode ? "auto" : exec_mode_name(opts.mode));
	}
}

int parse_auto_policy_opt(const EngineOptionSpec &, const char *, const char *val,
                          EngineOptions &opts, EngineCliState *, std::string &err)
{
	if (!val || !parse_auto_policy_name(val, opts.auto_policy)) {
		err = "Error: invalid --auto-policy '" + std::string(val ? val : "") +
		      "' (expected hip-first|metal-first|unified-first|metal-only|prefill-first)";
		return -EINVAL;
	}
	return 0;
}

void emit_auto_policy_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                          const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.auto_policy != defaults.auto_policy) {
		out.emplace_back(spec.flag);
		out.emplace_back(auto_policy_name_str(opts.auto_policy));
	}
}

void emit_auto_disagg_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                          const EngineOptions &defaults, std::vector<std::string> &out)
{
	emit_bool_pair<&EngineOptions::allow_auto_disagg>(spec, opts, defaults, out,
	                                                  "--auto-disagg", "--no-auto-disagg");
}

int parse_split_layer_opt(const EngineOptionSpec &spec, const char *flag_used, const char *val,
                          EngineOptions &opts, EngineCliState *state, std::string &err)
{
	const int rc = parse_u32_field<&EngineOptions::split_layer>(spec, flag_used, val, opts,
	                                                            state, err);
	if (rc != 0)
		return rc;
	const bool set = (opts.split_layer > 0u);
	opts.explicit_flags.split_layer_set = set;
	if (state)
		state->split_layer_set = set;
	return 0;
}

int parse_expert_ratio_opt(const EngineOptionSpec &spec, const char *flag_used, const char *val,
                           EngineOptions &opts, EngineCliState *state, std::string &err)
{
	const int rc = parse_f32_field<&EngineOptions::expert_ratio>(spec, flag_used, val, opts,
	                                                             state, err);
	if (rc != 0)
		return rc;
	const bool set = (opts.expert_ratio > 0.0f);
	opts.explicit_flags.expert_ratio_set = set;
	if (state)
		state->expert_ratio_set = set;
	return 0;
}

int parse_moe_cold_tier_opt(const EngineOptionSpec &, const char *, const char *val,
                            EngineOptions &opts, EngineCliState *, std::string &err)
{
	if (!val || !parse_moe_cold_tier_name(val, opts.moe_cold_tier)) {
		err = "Error: invalid --moe-cold-tier '" + std::string(val ? val : "") +
		      "' (expected auto|gpu-stream|cpu)";
		return -EINVAL;
	}
	return 0;
}

void emit_moe_cold_tier_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                            const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.moe_cold_tier != defaults.moe_cold_tier) {
		out.emplace_back(spec.flag);
		out.emplace_back(moe_cold_tier_name(opts.moe_cold_tier));
	}
}

void emit_first_gpu_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                        const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.first_gpu != defaults.first_gpu ||
	    (opts.mode == ExecMode::ExpertSplit && opts.first_gpu != GpuChoice::Metal)) {
		out.emplace_back(spec.flag);
		out.emplace_back(backend_kind_name(opts.first_gpu));
	}
}

void emit_second_gpu_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                         const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.second_gpu != defaults.second_gpu ||
	    (opts.mode == ExecMode::ExpertSplit && opts.second_gpu != GpuChoice::Hip)) {
		out.emplace_back(spec.flag);
		out.emplace_back(backend_kind_name(opts.second_gpu));
	}
}

int parse_pd_min_prompt_tokens_opt(const EngineOptionSpec &spec, const char *flag_used,
                                   const char *val, EngineOptions &opts, EngineCliState *state,
                                   std::string &err)
{
	const int rc = parse_u32_field<&EngineOptions::pd_min_prompt_tokens>(spec, flag_used, val,
	                                                                     opts, state, err);
	if (rc != 0)
		return rc;
	opts.explicit_flags.pd_min_prompt_tokens_set = true;
	if (state)
		state->pd_min_prompt_tokens_set = true;
	return 0;
}

void emit_pd_min_prompt_tokens_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                                   const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.explicit_flags.cli_parsed) {
		if (opts.explicit_flags.pd_min_prompt_tokens_set) {
			out.emplace_back(spec.flag);
			out.push_back(std::to_string(opts.pd_min_prompt_tokens));
		}
		return;
	}
	if (opts.pd_min_prompt_tokens != defaults.pd_min_prompt_tokens ||
	    opts.explicit_flags.pd_min_prompt_tokens_set) {
		out.emplace_back(spec.flag);
		out.push_back(std::to_string(opts.pd_min_prompt_tokens));
	}
}

int parse_draft_mode_opt(const EngineOptionSpec &, const char *, const char *val,
                         EngineOptions &opts, EngineCliState *, std::string &err)
{
	if (!val || !parse_draft_mode_name(val, opts.draft_mode)) {
		err = "Error: invalid --draft-mode '" + std::string(val ? val : "") + "'";
		return -EINVAL;
	}
	return 0;
}

void emit_draft_mode_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                         const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.draft_mode != defaults.draft_mode) {
		out.emplace_back(spec.flag);
		out.emplace_back(draft_mode_name(opts.draft_mode));
	}
}

int parse_draft_tokens_opt(const EngineOptionSpec &spec, const char *flag_used, const char *val,
                           EngineOptions &opts, EngineCliState *state, std::string &err)
{
	const int rc = parse_u32_field<&EngineOptions::draft_tokens>(spec, flag_used, val, opts,
	                                                             state, err);
	if (rc != 0)
		return rc;
	opts.draft_tokens_explicit = true;
	return 0;
}

void emit_draft_tokens_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                           const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.draft_tokens_explicit || opts.draft_tokens != defaults.draft_tokens) {
		out.emplace_back(spec.flag);
		out.push_back(std::to_string(opts.draft_tokens));
	}
}

int parse_draft_hybrid_agree_opt(const EngineOptionSpec &, const char *, const char *val,
                                 EngineOptions &opts, EngineCliState *state, std::string &err)
{
	if (!val || !parse_option_u32(val, opts.hybrid_draft.copy_agree_tokens)) {
		err = "Error: invalid --draft-hybrid-agree (expected a token count >= 0)";
		return -EINVAL;
	}
	opts.explicit_flags.draft_hybrid_agree_set = true;
	if (state)
		state->hybrid_agree_set = true;
	return 0;
}

void emit_draft_hybrid_agree_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                                 const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.hybrid_draft.copy_agree_tokens != defaults.hybrid_draft.copy_agree_tokens ||
	    opts.explicit_flags.draft_hybrid_agree_set) {
		out.emplace_back(spec.flag);
		out.push_back(std::to_string(opts.hybrid_draft.copy_agree_tokens));
	}
}

int parse_no_prompt_copy_opt(const EngineOptionSpec &, const char *, const char *,
                             EngineOptions &opts, EngineCliState *, std::string &)
{
	opts.hybrid_draft.enable_prompt_copy = false;
	return 0;
}

void emit_no_prompt_copy_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                             const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (!opts.hybrid_draft.enable_prompt_copy &&
	    opts.hybrid_draft.enable_prompt_copy != defaults.hybrid_draft.enable_prompt_copy) {
		out.emplace_back(spec.flag);
	}
}

void emit_adaptive_draft_opt(const EngineOptionSpec &, const EngineOptions &opts,
                             const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.adaptive_draft_explicit != defaults.adaptive_draft_explicit ||
	    opts.adaptive_draft.enabled != defaults.adaptive_draft.enabled) {
		out.emplace_back(opts.adaptive_draft.enabled ? "--adaptive-draft"
		                                             : "--no-adaptive-draft");
	}
}

void emit_spec_calibrate_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                             const EngineOptions &defaults, std::vector<std::string> &out)
{
	emit_bool_pair<&EngineOptions::spec_calibrate_hold_costs>(
		spec, opts, defaults, out, "--spec-calibrate", "--no-spec-calibrate");
}

int parse_context_len_opt(const EngineOptionSpec &spec, const char *flag_used, const char *val,
                          EngineOptions &opts, EngineCliState *, std::string &err)
{
	if (val && (std::string_view(val) == "auto" || std::string_view(val) == "0")) {
		opts.context_len = 0u;
		return 0;
	}
	uint32_t parsed = 0u;
	if (!val || !parse_option_u32(val, parsed) ||
	    !check_option_int_bounds(spec, static_cast<int64_t>(parsed))) {
		err = "Error: invalid " + std::string(flag_used ? flag_used : "--context-len");
		return -EINVAL;
	}
	opts.context_len = parsed;
	return 0;
}

int parse_prefill_chunk_opt(const EngineOptionSpec &, const char *, const char *val,
                            EngineOptions &opts, EngineCliState *, std::string &err)
{
	if (!val) {
		err = "Error: invalid --prefill-chunk (must be >= 0; 0 = auto)";
		return -EINVAL;
	}
	uint32_t chunk = 0u;
	bool is_explicit = false;
	uint32_t auto_cap = 0u;
	if (!parse_prefill_chunk_arg(val, chunk, is_explicit, auto_cap)) {
		err = "Error: invalid --prefill-chunk (must be >= 0, 0 = auto, or auto:<N> with "
		      "N >= 1)";
		return -EINVAL;
	}
	opts.prefill_chunk =
		(auto_cap > 0u) ? std::min<uint32_t>(kDefaultPrefillChunk, auto_cap) : chunk;
	opts.prefill_chunk_explicit = is_explicit;
	opts.prefill_chunk_auto_cap = auto_cap;
	opts.explicit_flags.prefill_chunk_set = is_explicit;
	return 0;
}

void emit_prefill_chunk_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                            const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.prefill_chunk_auto_cap > 0u) {
		out.emplace_back(spec.flag);
		out.push_back("auto:" + std::to_string(opts.prefill_chunk_auto_cap));
	} else if (opts.prefill_chunk_explicit != defaults.prefill_chunk_explicit ||
	           opts.prefill_chunk != defaults.prefill_chunk) {
		out.emplace_back(spec.flag);
		out.push_back(std::to_string(opts.prefill_chunk));
	}
}

int parse_prefix_cache_dir_opt(const EngineOptionSpec &spec, const char *flag_used, const char *val,
                               EngineOptions &opts, EngineCliState *state, std::string &err)
{
	const int rc = parse_str_field<&EngineOptions::prefix_cache_dir, false>(
		spec, flag_used, val, opts, state, err);
	if (rc != 0)
		return rc;
	if (state)
		state->prefix_cache_dir_set = true;
	return 0;
}

int parse_lora_opt(const EngineOptionSpec &, const char *, const char *val, EngineOptions &opts,
                   EngineCliState *, std::string &err)
{
	LoraSpec lspec{};
	std::string lerr;
	if (!val || !parse_lora_spec(val, lspec, &lerr)) {
		err = "Error: invalid --lora '" + std::string(val ? val : "") + "': " + lerr;
		return -EINVAL;
	}
	opts.loras.push_back(std::move(lspec));
	return 0;
}

void emit_lora_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                   const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (loras_equal(opts.loras, defaults.loras))
		return;
	for (const LoraSpec &ls : opts.loras) {
		std::string formatted;
		if (!ls.name.empty())
			formatted += ls.name + "=";
		formatted += ls.path + ":" + fmt_float_arg(ls.scale);
		out.emplace_back(spec.flag);
		out.push_back(std::move(formatted));
	}
}

int parse_kv_type_opt(const EngineOptionSpec &, const char *, const char *val, EngineOptions &opts,
                      EngineCliState *state, std::string &err)
{
	KvCacheType t{};
	if (!val || !parse_kv_cache_type(val, t)) {
		err = "Error: invalid --kv-type '" + std::string(val ? val : "") +
		      "' (expected f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3)";
		return -EINVAL;
	}
	if (!state || !state->kv_type_k_set)
		opts.kv_type_k = t;
	if (!state || !state->kv_type_v_set)
		opts.kv_type_v = t;
	return 0;
}

void emit_kv_pool_grow_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                           const EngineOptions &defaults, std::vector<std::string> &out)
{
	emit_bool_pair<&EngineOptions::kv_pool_grow>(spec, opts, defaults, out, "--kv-pool-grow",
	                                             "--no-kv-pool-grow");
}

int parse_state_format_opt(const EngineOptionSpec &, const char *, const char *val,
                           EngineOptions &opts, EngineCliState *, std::string &err)
{
	if (!val || !parse_live_state_format(val, opts.state_format)) {
		err = "Error: invalid --state-format '" + std::string(val ? val : "") +
		      "' (expected fp32|bf16)";
		return -EINVAL;
	}
	return 0;
}

void emit_state_format_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                           const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.state_format != defaults.state_format) {
		out.emplace_back(spec.flag);
		out.emplace_back(recurrent_state_format_name(opts.state_format));
	}
}

int parse_cached_state_format_opt(const EngineOptionSpec &, const char *, const char *val,
                                  EngineOptions &opts, EngineCliState *, std::string &err)
{
	RecurrentStateFormat fmt = opts.cached_state_format;
	bool is_auto = false;
	if (!val || !parse_cached_state_format(val, fmt, is_auto)) {
		err = "Error: invalid --cached-state-format '" + std::string(val ? val : "") +
		      "' (expected auto|fp32|bf16|q8_0)";
		return -EINVAL;
	}
	opts.cached_state_format_auto = is_auto;
	if (!is_auto)
		opts.cached_state_format = fmt;
	return 0;
}

void emit_cached_state_format_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                                  const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.cached_state_format_auto != defaults.cached_state_format_auto ||
	    (!opts.cached_state_format_auto &&
	     opts.cached_state_format != defaults.cached_state_format)) {
		out.emplace_back(spec.flag);
		out.emplace_back(opts.cached_state_format_auto
		                         ? "auto"
		                         : recurrent_state_format_name(opts.cached_state_format));
	}
}

} /* namespace cinder::engine_options_detail */
