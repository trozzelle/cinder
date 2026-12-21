/*
 * Cinder: engine/engine_options.cpp
 *
 * Pure zero-GPU declarative engine option schema shared across the engine,
 * fit planner, CLI subcommands, router config validation, usage formatter,
 * and child argv builder.
 */
#include "engine_options.h"

#include "audio_config.h"
#include "engine_config.h"
#include "tts_config.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>

namespace cinder
{
namespace
{

constexpr OptionIntBounds kU32Any{true, 0, static_cast<int64_t>(UINT32_MAX)};
constexpr OptionIntBounds kU32Pos{true, 1, static_cast<int64_t>(UINT32_MAX)};
constexpr OptionFloatBounds kUnitClosed{true, 0.0, true, 1.0, true};
constexpr OptionFloatBounds kNonNegFinite{true, 0.0, true, 0.0, true, false};

std::string fmt_num_bound(double v)
{
	char buf[40];
	std::snprintf(buf, sizeof(buf), "%.15g", v);
	return buf;
}

std::string fmt_float_arg(float v)
{
	char buf[40];
	std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
	return buf;
}

std::string fmt_double_arg(double v)
{
	char buf[48];
	std::snprintf(buf, sizeof(buf), "%.15g", v);
	return buf;
}

std::string invalid_int_msg(const EngineOptionSpec &spec)
{
	if (!spec.int_bounds.has_bounds)
		return "Error: invalid " + std::string(spec.flag);
	return "Error: invalid " + std::string(spec.flag) + " (must be in " +
	       std::to_string(spec.int_bounds.min_val) + ".." +
	       std::to_string(spec.int_bounds.max_val) + ")";
}

std::string invalid_float_msg(const EngineOptionSpec &spec)
{
	if (!spec.float_bounds.has_bounds)
		return "Error: invalid " + std::string(spec.flag);
	if (!spec.float_bounds.has_max) {
		return "Error: invalid " + std::string(spec.flag) + " (must be " +
		       (spec.float_bounds.min_inclusive ? ">= " : "> ") +
		       fmt_num_bound(spec.float_bounds.min_val) + ")";
	}
	return "Error: invalid " + std::string(spec.flag) + " (must be in " +
	       (spec.float_bounds.min_inclusive ? "[" : "(") +
	       fmt_num_bound(spec.float_bounds.min_val) + ", " +
	       fmt_num_bound(spec.float_bounds.max_val) +
	       (spec.float_bounds.max_inclusive ? "]" : ")") + ")";
}

/* ---- Generic field binder templates ---------------------------------------------------------- */

template <std::string EngineOptions::*Field, bool AllowEmpty>
int parse_str_field(const EngineOptionSpec &spec, const char *, const char *val,
                    EngineOptions &opts, EngineCliState *, std::string &err)
{
	if (!val || (!AllowEmpty && val[0] == '\0')) {
		err = "Error: invalid " + std::string(spec.flag);
		return -EINVAL;
	}
	opts.*Field = val;
	return 0;
}

template <std::string EngineOptions::*Field>
void emit_str_field(const EngineOptionSpec &spec, const EngineOptions &opts,
                    const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.*Field != defaults.*Field && !(opts.*Field).empty()) {
		out.emplace_back(spec.flag);
		out.push_back(opts.*Field);
	}
}

template <uint32_t EngineOptions::*Field>
int parse_u32_field(const EngineOptionSpec &spec, const char *, const char *val,
                    EngineOptions &opts, EngineCliState *, std::string &err)
{
	uint32_t parsed = 0u;
	if (!val || !parse_option_u32(val, parsed) ||
	    !check_option_int_bounds(spec, static_cast<int64_t>(parsed))) {
		err = invalid_int_msg(spec);
		return -EINVAL;
	}
	opts.*Field = parsed;
	return 0;
}

template <uint32_t EngineOptions::*Field>
void emit_u32_field(const EngineOptionSpec &spec, const EngineOptions &opts,
                    const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.*Field != defaults.*Field) {
		out.emplace_back(spec.flag);
		out.push_back(std::to_string(opts.*Field));
	}
}

template <size_t EngineOptions::*Field>
int parse_u32_size_field(const EngineOptionSpec &spec, const char *, const char *val,
                         EngineOptions &opts, EngineCliState *, std::string &err)
{
	uint32_t parsed = 0u;
	if (!val || !parse_option_u32(val, parsed) ||
	    !check_option_int_bounds(spec, static_cast<int64_t>(parsed))) {
		err = invalid_int_msg(spec);
		return -EINVAL;
	}
	opts.*Field = static_cast<size_t>(parsed);
	return 0;
}

template <size_t EngineOptions::*Field>
int parse_u64_size_field(const EngineOptionSpec &spec, const char *, const char *val,
                         EngineOptions &opts, EngineCliState *, std::string &err)
{
	uint64_t parsed = 0u;
	if (!val || !parse_option_u64(val, parsed) || parsed > static_cast<uint64_t>(INT64_MAX) ||
	    !check_option_int_bounds(spec, static_cast<int64_t>(parsed))) {
		err = invalid_int_msg(spec);
		return -EINVAL;
	}
	opts.*Field = static_cast<size_t>(parsed);
	return 0;
}

template <size_t EngineOptions::*Field>
void emit_size_field(const EngineOptionSpec &spec, const EngineOptions &opts,
                     const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.*Field != defaults.*Field) {
		out.emplace_back(spec.flag);
		out.push_back(std::to_string(opts.*Field));
	}
}

template <int32_t EngineOptions::*Field>
int parse_i32_field(const EngineOptionSpec &spec, const char *, const char *val,
                    EngineOptions &opts, EngineCliState *, std::string &err)
{
	int32_t parsed = 0;
	if (!val || !parse_option_i32(val, parsed) ||
	    !check_option_int_bounds(spec, static_cast<int64_t>(parsed))) {
		err = invalid_int_msg(spec);
		return -EINVAL;
	}
	opts.*Field = parsed;
	return 0;
}

template <int32_t EngineOptions::*Field>
void emit_i32_field(const EngineOptionSpec &spec, const EngineOptions &opts,
                    const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.*Field != defaults.*Field) {
		out.emplace_back(spec.flag);
		out.push_back(std::to_string(opts.*Field));
	}
}

template <float EngineOptions::*Field>
int parse_f32_field(const EngineOptionSpec &spec, const char *, const char *val,
                    EngineOptions &opts, EngineCliState *, std::string &err)
{
	float parsed = 0.0f;
	if (!val || !parse_option_f32(val, parsed) ||
	    !check_option_float_bounds(spec, static_cast<double>(parsed))) {
		err = invalid_float_msg(spec);
		return -EINVAL;
	}
	opts.*Field = parsed;
	return 0;
}

template <float EngineOptions::*Field>
void emit_f32_field(const EngineOptionSpec &spec, const EngineOptions &opts,
                    const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.*Field != defaults.*Field) {
		out.emplace_back(spec.flag);
		out.push_back(fmt_float_arg(opts.*Field));
	}
}

template <double EngineOptions::*Field>
int parse_f64_field(const EngineOptionSpec &spec, const char *, const char *val,
                    EngineOptions &opts, EngineCliState *, std::string &err)
{
	double parsed = 0.0;
	if (!val || !parse_option_f64(val, parsed) || !check_option_float_bounds(spec, parsed)) {
		err = invalid_float_msg(spec);
		return -EINVAL;
	}
	opts.*Field = parsed;
	return 0;
}

template <double EngineOptions::*Field>
void emit_f64_field(const EngineOptionSpec &spec, const EngineOptions &opts,
                    const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.*Field != defaults.*Field) {
		out.emplace_back(spec.flag);
		out.push_back(fmt_double_arg(opts.*Field));
	}
}

template <bool EngineOptions::*Field, bool Value>
int parse_bool_const(const EngineOptionSpec &, const char *, const char *, EngineOptions &opts,
                     EngineCliState *, std::string &)
{
	opts.*Field = Value;
	return 0;
}

template <bool EngineOptions::*Field, bool EmitWhen>
void emit_bool_single(const EngineOptionSpec &spec, const EngineOptions &opts,
                      const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.*Field == EmitWhen && opts.*Field != defaults.*Field)
		out.emplace_back(spec.flag);
}

template <bool EngineOptions::*Field>
void emit_bool_pair(const EngineOptionSpec &, const EngineOptions &opts,
                    const EngineOptions &defaults, std::vector<std::string> &out,
                    std::string_view pos_flag, std::string_view neg_flag)
{
	if (opts.*Field != defaults.*Field)
		out.emplace_back(opts.*Field ? pos_flag : neg_flag);
}

template <BackendKind EngineOptions::*Field, bool EngineCliState::*SetFlag>
int parse_gpu_field(const EngineOptionSpec &spec, const char *, const char *val,
                    EngineOptions &opts, EngineCliState *state, std::string &err)
{
	BackendKind g{};
	if (!val || !parse_backend_kind(val, g)) {
		err = "Error: invalid " + std::string(spec.flag);
		return -EINVAL;
	}
	opts.*Field = g;
	if constexpr (SetFlag != nullptr) {
		if (state)
			state->*SetFlag = true;
	}
	return 0;
}

template <BackendKind EngineOptions::*Field>
void emit_gpu_field(const EngineOptionSpec &spec, const EngineOptions &opts,
                    const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.*Field != defaults.*Field) {
		out.emplace_back(spec.flag);
		out.emplace_back(backend_kind_name(opts.*Field));
	}
}

/* ---- Specialized option parsers & emitters --------------------------------------------------- */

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

template <bool Enabled>
int parse_adaptive_draft_opt(const EngineOptionSpec &, const char *, const char *,
                             EngineOptions &opts, EngineCliState *, std::string &)
{
	opts.adaptive_draft.enabled = Enabled;
	opts.adaptive_draft_explicit = true;
	return 0;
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

int parse_weights_opt(const EngineOptionSpec &, const char *, const char *val, EngineOptions &opts,
                      EngineCliState *, std::string &err)
{
	if (!val || !parse_isq_option(val, opts.isq)) {
		err = "Error: invalid --weights '" + std::string(val ? val : "") +
		      "' (expected none|auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4)";
		return -EINVAL;
	}
	return 0;
}

void emit_weights_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                      const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.isq.is_auto != defaults.isq.is_auto || opts.isq.scheme != defaults.isq.scheme) {
		out.emplace_back(spec.flag);
		out.push_back(isq_options_label(opts.isq));
	}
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

template <KvCacheType EngineOptions::*Field, bool EngineCliState::*SetFlag>
int parse_kv_side_opt(const EngineOptionSpec &spec, const char *, const char *val,
                      EngineOptions &opts, EngineCliState *state, std::string &err)
{
	KvCacheType t{};
	if (!val || !parse_kv_cache_type(val, t)) {
		err = "Error: invalid " + std::string(spec.flag) + " '" +
		      std::string(val ? val : "") +
		      "' (expected f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3)";
		return -EINVAL;
	}
	opts.*Field = t;
	if (state)
		state->*SetFlag = true;
	return 0;
}

template <KvCacheType EngineOptions::*Field>
void emit_kv_side_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                      const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.*Field != defaults.*Field) {
		out.emplace_back(spec.flag);
		out.emplace_back(kv_cache_type_name(opts.*Field));
	}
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

int parse_matmul_path_opt(const EngineOptionSpec &, const char *, const char *val,
                          EngineOptions &opts, EngineCliState *state, std::string &err)
{
	if (!val || !parse_matmul_path_name(val, opts.matmul_path)) {
		err = "Error: invalid --matmul-path '" + std::string(val ? val : "") +
		      "' (expected auto|scalar|wmma|mpp)";
		return -EINVAL;
	}
	opts.explicit_flags.matmul_path_set = true;
	if (state)
		state->matmul_path_set = true;
	return 0;
}

void emit_matmul_path_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                          const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.matmul_path != defaults.matmul_path || opts.explicit_flags.matmul_path_set) {
		out.emplace_back(spec.flag);
		out.emplace_back(matmul_path_name(opts.matmul_path));
	}
}

int parse_force_staged_opt(const EngineOptionSpec &, const char *, const char *,
                           EngineOptions &opts, EngineCliState *state, std::string &)
{
	opts.force_staged = true;
	opts.explicit_flags.force_staged_set = true;
	if (state)
		state->force_staged_set = true;
	return 0;
}

int parse_calibration_opt(const EngineOptionSpec &, const char *, const char *val,
                          EngineOptions &opts, EngineCliState *, std::string &err)
{
	if (!val || val[0] == '\0') {
		err = "Error: --calibration requires a non-empty path";
		return -EINVAL;
	}
	opts.calibration_path = val;
	opts.no_calibration = false;
	return 0;
}

void emit_calibration_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                          const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (!opts.no_calibration && !opts.calibration_path.empty() &&
	    opts.calibration_path != defaults.calibration_path) {
		out.emplace_back(spec.flag);
		out.push_back(opts.calibration_path);
	}
}

int parse_head_screen_opt(const EngineOptionSpec &, const char *, const char *val,
                          EngineOptions &opts, EngineCliState *, std::string &err)
{
	if (!val || !parse_head_screen_mode_name(val, opts.head_screen)) {
		err = "Error: invalid --head-screen '" + std::string(val ? val : "") +
		      "' (expected auto|on|off)";
		return -EINVAL;
	}
	return 0;
}

void emit_head_screen_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                          const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.head_screen != defaults.head_screen) {
		out.emplace_back(spec.flag);
		out.emplace_back(head_screen_mode_name(opts.head_screen));
	}
}

int parse_dry_sequence_breaker_opt(const EngineOptionSpec &, const char *, const char *val,
                                   EngineOptions &opts, EngineCliState *, std::string &err)
{
	if (!val || val[0] == '\0' || std::strlen(val) > 64u ||
	    opts.dry_sequence_breakers.size() >= 64u) {
		err = "Error: invalid --dry-sequence-breaker";
		return -EINVAL;
	}
	opts.dry_sequence_breakers.emplace_back(val);
	return 0;
}

void emit_dry_sequence_breaker_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                                   const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.dry_sequence_breakers == defaults.dry_sequence_breakers)
		return;
	for (const std::string &s : opts.dry_sequence_breakers) {
		out.emplace_back(spec.flag);
		out.push_back(s);
	}
}

int parse_vision_gpu_opt(const EngineOptionSpec &, const char *, const char *val,
                         EngineOptions &opts, EngineCliState *, std::string &err)
{
	if (!val || !parse_vision_gpu(val, opts.vision_gpu)) {
		err = "Error: invalid --vision-gpu '" + std::string(val ? val : "") +
		      "' (expected auto|metal|hip|cpu|none|off|disabled)";
		return -EINVAL;
	}
	return 0;
}

void emit_vision_gpu_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                         const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.vision_gpu == defaults.vision_gpu)
		return;
	if (opts.vision_gpu == VisionGpuChoice::Disabled) {
		out.emplace_back("--no-vision");
	} else {
		out.emplace_back(spec.flag);
		out.emplace_back(vision_gpu_name(opts.vision_gpu));
	}
}

int parse_no_vision_opt(const EngineOptionSpec &, const char *, const char *, EngineOptions &opts,
                        EngineCliState *, std::string &)
{
	opts.vision_gpu = VisionGpuChoice::Disabled;
	return 0;
}

int parse_tts_arch_opt(const EngineOptionSpec &, const char *, const char *val, EngineOptions &opts,
                       EngineCliState *, std::string &err)
{
	if (!val || !parse_tts_arch_override(val, opts.tts_arch)) {
		err = "Error: invalid --tts-arch '" + std::string(val ? val : "") +
		      "' (expected auto | qwen3 | orpheus | kokoro)";
		return -EINVAL;
	}
	return 0;
}

void emit_tts_arch_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                       const EngineOptions &defaults, std::vector<std::string> &out)
{
	if (opts.tts_arch != defaults.tts_arch) {
		out.emplace_back(spec.flag);
		out.emplace_back(tts_arch_override_name(opts.tts_arch));
	}
}

/* ---- Canonical EngineOptionSpec Table -------------------------------------------------------- */

constexpr EngineOptionSpec kEngineOptionSpecs[] = {
	/* Router-owned / server-only options (74 router_reserved total across table). */
	{"--host", OptionValueKind::String, true, "", false, false, "", OptionHelpGroup::ServerOnly,
         "<addr>", "Listen address or unix:/path socket (server/router)"},
	{"--port",
         OptionValueKind::Int,
         true,
         "",
         false,
         false,
         "",
         OptionHelpGroup::ServerOnly,
         "<port>",
         "Listen TCP port (server/router)",
         {true, 0, 65535}},
	{"--port-file", OptionValueKind::String, true, "", false, false, "",
         OptionHelpGroup::ServerOnly, "<path>", "Write bound listen port to file (server/router)"},
	{"--api-key", OptionValueKind::String, true, "", false, false, "",
         OptionHelpGroup::ServerOnly, "<secret>", "Require bearer/X-Api-Key auth (server/router)"},
	{"--cors-origin", OptionValueKind::String, true, "", false, false, "",
         OptionHelpGroup::ServerOnly, "<origins>", "Allowed CORS origins for /v1/* (server)"},
	{"--ui-dir", OptionValueKind::String, true, "[router] ui_dir", false, false, "",
         OptionHelpGroup::ServerOnly, "<path>",
         "Serve embedded Web UI static assets from this directory (server/router)"},
	{"--no-ui", OptionValueKind::Flag, true, "[router] no_ui", false, false, "",
         OptionHelpGroup::ServerOnly, "", "Disable embedded Web UI static serving (server/router)"},
	{"--model",
         OptionValueKind::String,
         true,
         "",
         false,
         true,
         "-m",
         OptionHelpGroup::ModelPlacement,
         "<path>",
         "GGUF file or safetensors directory (MLX/FP8/NVFP4/CT/EXL3) (required; alias: -m)",
         {},
         {},
         &parse_str_field<&EngineOptions::model_path, true>,
         &emit_str_field<&EngineOptions::model_path>},
	{"--model-alias", OptionValueKind::String, true, "", false, false, "",
         OptionHelpGroup::ServerOnly, "<name>", "Model ID advertised in /v1/models (server)"},
	{"--idle-release", OptionValueKind::String, true, "", false, false, "",
         OptionHelpGroup::ServerOnly, "<dur>", "Release model memory after idle duration (server)"},
	{"--keep-awake", OptionValueKind::Flag, true, "[router] keep_awake", false, false, "",
         OptionHelpGroup::ServerOnly, "", "Hold macOS power assertion while active (server)"},
	{"--no-keep-awake", OptionValueKind::Flag, true, "[router] keep_awake", false, false, "",
         OptionHelpGroup::ServerOnly, "", "Skip macOS power assertion while active (server)"},
	{"--gpu-watchdog-sec", OptionValueKind::Int, true, "gpu_watchdog_sec", false, false, "",
         OptionHelpGroup::ServerOnly, "<N>",
         "Trip hung-GPU watchdog after N silent seconds (0=off)", kU32Any},
	{"--gpu-watchdog-exit", OptionValueKind::Flag, true, "", false, false, "",
         OptionHelpGroup::ServerOnly, "", "Exit with status 75 on watchdog trip (server)"},
	{"--no-gpu-watchdog-exit", OptionValueKind::Flag, true, "", false, false, "",
         OptionHelpGroup::ServerOnly, "", "Stay up in degraded state on watchdog trip (server)"},
	{"--log-level", OptionValueKind::String, true, "[router] log_level", false, false, "",
         OptionHelpGroup::ServerOnly, "<lvl>",
         "Log level: error|warn|info|debug (default: info) (server)"},
	{"--log-format", OptionValueKind::String, true, "[router] log_format", false, false, "",
         OptionHelpGroup::ServerOnly, "<fmt>", "Log format: text|json (default: text) (server)"},
	{"--log-file", OptionValueKind::String, true, "[router] log_file", false, false, "",
         OptionHelpGroup::ServerOnly, "<path>", "Optional rotating log file path (0600) (server)"},
	{"--log-max-mb",
         OptionValueKind::Int,
         true,
         "[router] log_max_mb",
         false,
         false,
         "",
         OptionHelpGroup::ServerOnly,
         "<MB>",
         "Max size per log file before rotation in MiB (1..1024, default: 50) (server)",
         {true, 1, 1024}},
	{"--log-backups",
         OptionValueKind::Int,
         true,
         "[router] log_backups",
         false,
         false,
         "",
         OptionHelpGroup::ServerOnly,
         "<N>",
         "Max rotated log backup files to retain (0..20, default: 3) (server)",
         {true, 0, 20}},
	{"--os-log", OptionValueKind::Flag, true, "[router] os_log", false, false, "",
         OptionHelpGroup::ServerOnly, "",
         "Emit metadata logs to macOS unified log (dev.cinder.engine) (server)"},
	{"--no-os-log", OptionValueKind::Flag, true, "[router] os_log", false, false, "",
         OptionHelpGroup::ServerOnly, "", "Disable macOS unified log emission (server)"},
	{"--log-prompts", OptionValueKind::Flag, true, "[router] log_prompts", false, false, "",
         OptionHelpGroup::ServerOnly, "",
         "Record full prompt inputs in logs (emits startup warning) (server)"},
	{"--full-logging", OptionValueKind::Flag, true, "[router] full_logging", false, false, "",
         OptionHelpGroup::ServerOnly, "",
         "Enable debug level + untruncated input/output payload logging (server)"},

	/* Placement, mode, and topology options. */
	{"--mode",
         OptionValueKind::Enum,
         true,
         "mode",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<mode>",
         "Execution mode: auto|single-cpu|single-metal|single-hip|single-cuda|layer-split|"
         "expert-split|speculative|prefill-decode|prefill-accel",
         {},
         {},
         &parse_mode_opt,
         &emit_mode_opt},
	{"--auto-policy",
         OptionValueKind::Enum,
         true,
         "auto_policy",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<policy>",
         "Auto placement policy: hip-first|metal-first|unified-first|metal-only|prefill-first",
         {},
         {},
         &parse_auto_policy_opt,
         &emit_auto_policy_opt},
	{"--auto-disagg",
         OptionValueKind::Flag,
         true,
         "auto_disagg",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "",
         "Allow auto-fit to upgrade to calibration-gated prefill-decode / prefill-accel",
         {},
         {},
         &parse_bool_const<&EngineOptions::allow_auto_disagg, true>,
         &emit_auto_disagg_opt},
	{"--no-auto-disagg",
         OptionValueKind::Flag,
         true,
         "auto_disagg",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "",
         "Disable automatic disaggregated prefill upgrade in auto-fit",
         {},
         {},
         &parse_bool_const<&EngineOptions::allow_auto_disagg, false>,
         nullptr},
	{"--no-layer-split-pipeline",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "",
         "Disable primary/secondary pipeline overlap during layer-split decode",
         {},
         {},
         &parse_bool_const<&EngineOptions::layer_split_pipeline, false>,
         &emit_bool_single<&EngineOptions::layer_split_pipeline, false>},
	{"--split-layer",
         OptionValueKind::Int,
         true,
         "split_layer",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<N>",
         "Layer split index for layer-split / prefill-accel (0 = auto)",
         kU32Any,
         {},
         &parse_split_layer_opt,
         &emit_u32_field<&EngineOptions::split_layer>},
	{"--expert-ratio",
         OptionValueKind::Float,
         true,
         "expert_ratio",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<float>",
         "Fraction of routed experts placed on secondary GPU in [0, 1] (0 = auto)",
         {},
         kUnitClosed,
         &parse_expert_ratio_opt,
         &emit_f32_field<&EngineOptions::expert_ratio>},
	{"--moe-cache-gb",
         OptionValueKind::Float,
         true,
         "moe_cache_gb",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<GB>",
         "MoE hot expert cache VRAM cap in GB (0 = auto fallback)",
         {},
         kNonNegFinite,
         &parse_f32_field<&EngineOptions::moe_cache_gb>,
         &emit_f32_field<&EngineOptions::moe_cache_gb>},
	{"--moe-cache-slots",
         OptionValueKind::Int,
         true,
         "moe_cache_slots",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<S>",
         "Resident expert slots per MoE layer (0 = auto)",
         kU32Any,
         {},
         &parse_u32_field<&EngineOptions::moe_cache_slots>,
         &emit_u32_field<&EngineOptions::moe_cache_slots>},
	{"--moe-cold-tier",
         OptionValueKind::Enum,
         true,
         "moe_cold_tier",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<tier>",
         "Cold MoE execution policy: auto|gpu-stream|cpu (default: auto)",
         {},
         {},
         &parse_moe_cold_tier_opt,
         &emit_moe_cold_tier_opt},
	{"--first-gpu",
         OptionValueKind::Enum,
         true,
         "first_gpu",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<dev>",
         "Primary GPU for layer-split/expert-split: cpu|metal|hip|cuda",
         {},
         {},
         &parse_gpu_field<&EngineOptions::first_gpu, &EngineCliState::first_gpu_set>,
         &emit_first_gpu_opt},
	{"--second-gpu",
         OptionValueKind::Enum,
         true,
         "second_gpu",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<dev>",
         "Secondary GPU for layer-split/expert-split: cpu|metal|hip|cuda",
         {},
         {},
         &parse_gpu_field<&EngineOptions::second_gpu, &EngineCliState::second_gpu_set>,
         &emit_second_gpu_opt},
	{"--target-gpu",
         OptionValueKind::Enum,
         false,
         "",
         true,
         true,
         "",
         OptionHelpGroup::Speculative,
         "<dev>",
         "Target GPU for speculative decoding (default: metal)",
         {},
         {},
         &parse_gpu_field<&EngineOptions::target_gpu, &EngineCliState::target_gpu_set>,
         &emit_gpu_field<&EngineOptions::target_gpu>},
	{"--draft-gpu",
         OptionValueKind::Enum,
         false,
         "",
         true,
         true,
         "",
         OptionHelpGroup::Speculative,
         "<dev>",
         "Draft GPU for speculative decoding (default: hip)",
         {},
         {},
         &parse_gpu_field<&EngineOptions::draft_gpu, &EngineCliState::draft_gpu_set>,
         &emit_gpu_field<&EngineOptions::draft_gpu>},

	/* Context, batch & sampling options. */
	{"--context-len",
         OptionValueKind::Int,
         true,
         "context_len",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<N>",
         "Context / KV cache length, or 'auto'/'0' for auto-fit (alias: --context; default: 2048)",
         kU32Pos,
         {},
         &parse_context_len_opt,
         &emit_u32_field<&EngineOptions::context_len>,
         "KV cache context length, or 'auto'/'0' for auto-fit (alias: --context; default: 4096)"},
	{"--context",
         OptionValueKind::Int,
         true,
         "context_len",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<N>",
         "Alias for --context-len",
         kU32Pos,
         {},
         &parse_context_len_opt,
         nullptr},
	{"--max-tokens",
         OptionValueKind::Int,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<N>",
         "Max generated tokens (default: 64)",
         kU32Any,
         {},
         &parse_u32_field<&EngineOptions::max_tokens>,
         &emit_u32_field<&EngineOptions::max_tokens>,
         "Default max_tokens if omitted by client (default: 512)"},
	{"--max-batch-size",
         OptionValueKind::Int,
         true,
         "max_batch_size",
         false,
         false,
         "",
         OptionHelpGroup::ServerOnly,
         "<N>",
         "Concurrent batch slots 1..16 (server)",
         {true, 1, static_cast<int64_t>(kMaxBatchSlots)}},

	/* KV cache, prefix cache, and swap options (ordered for deterministic child argv). */
	{"--kv-type",
         OptionValueKind::Enum,
         true,
         "kv_type",
         false,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "<type>",
         "KV cache format for K and V: f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3 (default: f16)",
         {},
         {},
         &parse_kv_type_opt,
         nullptr},
	{"--kv-type-k",
         OptionValueKind::Enum,
         true,
         "kv_type_k",
         false,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "<type>",
         "Override K cache format: f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3",
         {},
         {},
         &parse_kv_side_opt<&EngineOptions::kv_type_k, &EngineCliState::kv_type_k_set>,
         &emit_kv_side_opt<&EngineOptions::kv_type_k>},
	{"--kv-type-v",
         OptionValueKind::Enum,
         true,
         "kv_type_v",
         false,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "<type>",
         "Override V cache format: f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3",
         {},
         {},
         &parse_kv_side_opt<&EngineOptions::kv_type_v, &EngineCliState::kv_type_v_set>,
         &emit_kv_side_opt<&EngineOptions::kv_type_v>},
	{"--prefix-cache-mb",
         OptionValueKind::Int,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<M>",
         "Prefix cache host RAM cap in MiB (default: 4096)",
         kU32Any,
         {},
         &parse_u32_size_field<&EngineOptions::prefix_cache_mb>,
         &emit_size_field<&EngineOptions::prefix_cache_mb>},
	{"--prefix-cache-slots",
         OptionValueKind::Int,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<N>",
         "Max prefix cache entries (0 disables, default: 0)",
         kU32Any,
         {},
         &parse_u32_field<&EngineOptions::prefix_cache_slots>,
         &emit_u32_field<&EngineOptions::prefix_cache_slots>,
         "Max prefix cache snapshots (0 disables, default: 4)"},
	{"--prefix-cache-disk-mb",
         OptionValueKind::Int,
         true,
         "[router] prefix_cache_disk_mb",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<M>",
         "Persistent SSD prefix cache cap in MiB (0 = off)",
         kU32Any,
         {},
         &parse_u32_size_field<&EngineOptions::prefix_cache_disk_mb>,
         &emit_size_field<&EngineOptions::prefix_cache_disk_mb>},
	{"--prefix-cache-dir",
         OptionValueKind::String,
         true,
         "[router] prefix_cache_dir",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<path>",
         "Persistent SSD prefix cache directory",
         {},
         {},
         &parse_prefix_cache_dir_opt,
         &emit_str_field<&EngineOptions::prefix_cache_dir>},
	{"--prefix-cache-disk-writes-gb",
         OptionValueKind::Int,
         true,
         "[router] prefix_cache_disk_writes_gb",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<GB>",
         "Rolling 24h SSD write-wear cap in GiB for prefix cache (0 = unlimited, default: 20)",
         kU32Any,
         {},
         &parse_u32_field<&EngineOptions::prefix_cache_disk_writes_gb>,
         &emit_u32_field<&EngineOptions::prefix_cache_disk_writes_gb>},
	{"--cache-history-spacing",
         OptionValueKind::Int,
         true,
         "cache_history_spacing",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<N>",
         "Min token gap for superseded SSD checkpoints (0 = keep all, default: 512)",
         kU32Any,
         {},
         &parse_u32_field<&EngineOptions::cache_history_spacing>,
         &emit_u32_field<&EngineOptions::cache_history_spacing>},
	{"--kv-pool-tokens",
         OptionValueKind::Int,
         false,
         "",
         true,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "<N>",
         "Paged KV pool capacity per backend in tokens (0 = auto)",
         kU32Any,
         {},
         &parse_u32_field<&EngineOptions::kv_pool_tokens>,
         &emit_u32_field<&EngineOptions::kv_pool_tokens>},
	{"--kv-pool-grow",
         OptionValueKind::Flag,
         true,
         "kv_pool_grow",
         false,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "",
         "Enable dynamic layer-by-layer KV pool growth (default)",
         {},
         {},
         &parse_bool_const<&EngineOptions::kv_pool_grow, true>,
         &emit_kv_pool_grow_opt},
	{"--no-kv-pool-grow",
         OptionValueKind::Flag,
         true,
         "kv_pool_grow",
         false,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "",
         "Disable dynamic KV pool growth (pre-allocate full pool)",
         {},
         {},
         &parse_bool_const<&EngineOptions::kv_pool_grow, false>,
         nullptr},
	{"--kv-swap-ram-mb",
         OptionValueKind::Int,
         true,
         "[router] kv_swap_ram_mb",
         false,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "<N>",
         "Host-RAM cap in MiB for preempted slot snapshots when disk swap is enabled (default: "
         "2048)",
         kU32Any,
         {},
         &parse_u32_size_field<&EngineOptions::kv_swap_ram_mb>,
         &emit_size_field<&EngineOptions::kv_swap_ram_mb>},
	{"--kv-swap-disk-mb",
         OptionValueKind::Int,
         true,
         "[router] kv_swap_disk_mb",
         false,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "<N>",
         "Ephemeral NVMe KV swap cap in MiB for preempted slots (0 = off)",
         kU32Any,
         {},
         &parse_u32_size_field<&EngineOptions::kv_swap_disk_mb>,
         &emit_size_field<&EngineOptions::kv_swap_disk_mb>},
	{"--kv-swap-dir",
         OptionValueKind::String,
         true,
         "[router] kv_swap_dir",
         false,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "<PATH>",
         "Ephemeral NVMe KV swap directory",
         {},
         {},
         &parse_str_field<&EngineOptions::kv_swap_dir, false>,
         &emit_str_field<&EngineOptions::kv_swap_dir>},
	{"--kv-swap-disk-writes-gb",
         OptionValueKind::Int,
         true,
         "[router] kv_swap_disk_writes_gb",
         false,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "<N>",
         "Rolling 24h SSD write-wear cap in GiB for KV swap (0 = unlimited, default: 40)",
         kU32Any,
         {},
         &parse_u32_field<&EngineOptions::kv_swap_disk_writes_gb>,
         &emit_u32_field<&EngineOptions::kv_swap_disk_writes_gb>},
	{"--state-format",
         OptionValueKind::Enum,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "<fmt>",
         "Live recurrent state format (GDN/KDA): fp32|bf16 (default: fp32)",
         {},
         {},
         &parse_state_format_opt,
         &emit_state_format_opt},
	{"--cached-state-format",
         OptionValueKind::Enum,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::KvCacheAndSwap,
         "<fmt>",
         "Cached snapshot recurrent state format: auto|fp32|bf16|q8_0 (default: auto)",
         {},
         {},
         &parse_cached_state_format_opt,
         &emit_cached_state_format_opt},

	/* Disaggregated prefill & drafter paths. */
	{"--prefill-gpu",
         OptionValueKind::Enum,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<dev>",
         "Prefill GPU for prefill-decode / prefill-accel (default: hip)",
         {},
         {},
         &parse_gpu_field<&EngineOptions::prefill_gpu, nullptr>,
         &emit_gpu_field<&EngineOptions::prefill_gpu>},
	{"--decode-gpu",
         OptionValueKind::Enum,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<dev>",
         "Decode GPU for prefill-decode / prefill-accel (default: metal)",
         {},
         {},
         &parse_gpu_field<&EngineOptions::decode_gpu, nullptr>,
         &emit_gpu_field<&EngineOptions::decode_gpu>},
	{"--pd-min-prompt-tokens",
         OptionValueKind::Int,
         true,
         "pd_min_prompt_tokens",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<N>",
         "Short-prompt decode-GPU bypass threshold for prefill-decode/accel (default: 256; "
         "0=always)",
         kU32Any,
         {},
         &parse_pd_min_prompt_tokens_opt,
         &emit_pd_min_prompt_tokens_opt},
	{"--draft-model",
         OptionValueKind::String,
         true,
         "draft_model",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "<path>",
         "External draft model path (speculative external mode)",
         {},
         {},
         &parse_str_field<&EngineOptions::draft_model_path, true>,
         &emit_str_field<&EngineOptions::draft_model_path>},
	{"--mtp-model",
         OptionValueKind::String,
         true,
         "mtp_model",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "<path>",
         "Separate MTP model path (--draft-mode mtp)",
         {},
         {},
         &parse_str_field<&EngineOptions::mtp_model_path, true>,
         &emit_str_field<&EngineOptions::mtp_model_path>},
	{"--dflash2-model",
         OptionValueKind::String,
         true,
         "dflash2_model",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "<dir>",
         "DFlash2DraftModel checkpoint directory (--draft-mode dflash2; draft-gpu must equal "
         "target-gpu)",
         {},
         {},
         &parse_str_field<&EngineOptions::dflash2_model_path, true>,
         &emit_str_field<&EngineOptions::dflash2_model_path>},
	{"--eagle3-model",
         OptionValueKind::String,
         true,
         "eagle3_model",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "<dir>",
         "EAGLE-3 drafter checkpoint directory (--draft-mode eagle3; draft-gpu must equal "
         "target-gpu)",
         {},
         {},
         &parse_str_field<&EngineOptions::eagle3_model_path, true>,
         &emit_str_field<&EngineOptions::eagle3_model_path>},

	/* Vision, Audio STT, and Audio TTS options. */
	{"--mmproj",
         OptionValueKind::String,
         true,
         "mmproj",
         false,
         true,
         "",
         OptionHelpGroup::Vision,
         "<path>",
         "External mmproj GGUF / safetensors vision projector (default: embedded)",
         {},
         {},
         &parse_str_field<&EngineOptions::mmproj_path, false>,
         &emit_str_field<&EngineOptions::mmproj_path>},
	{"--vision-gpu",
         OptionValueKind::Enum,
         true,
         "vision_gpu",
         false,
         true,
         "",
         OptionHelpGroup::Vision,
         "<dev>",
         "Vision encoder device: auto|metal|hip|cpu|none|off|disabled (default: auto)",
         {},
         {},
         &parse_vision_gpu_opt,
         &emit_vision_gpu_opt},
	{"--no-vision",
         OptionValueKind::Flag,
         true,
         "vision_gpu",
         false,
         true,
         "",
         OptionHelpGroup::Vision,
         "",
         "Disable the vision encoder (equivalent to --vision-gpu disabled)",
         {},
         {},
         &parse_no_vision_opt,
         nullptr},
	{"--vision-cache-mb",
         OptionValueKind::Int,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::Vision,
         "<N>",
         "Host RAM cap for encoded-image embedding cache in MiB (default: 512)",
         kU32Any,
         {},
         &parse_u32_size_field<&EngineOptions::vision_cache_mb>,
         &emit_size_field<&EngineOptions::vision_cache_mb>},
	{"--allow-image-urls",
         OptionValueKind::Flag,
         true,
         "allow_image_urls",
         false,
         true,
         "",
         OptionHelpGroup::Vision,
         "",
         "Allow HTTP server to fetch SSRF-guarded http(s) image/video URLs (default: off)",
         {},
         {},
         &parse_bool_const<&EngineOptions::allow_image_urls, true>,
         &emit_bool_single<&EngineOptions::allow_image_urls, true>},
	{"--max-pdf-pages",
         OptionValueKind::Int,
         true,
         "max_pdf_pages",
         false,
         true,
         "",
         OptionHelpGroup::Vision,
         "<N>",
         "Max PDF pages rasterized per document, 1..32 (default: 16)",
         {true, 1, 32},
         {},
         &parse_u32_field<&EngineOptions::max_pdf_pages>,
         &emit_u32_field<&EngineOptions::max_pdf_pages>},
	{"--pdf-dpi",
         OptionValueKind::Int,
         true,
         "pdf_dpi",
         false,
         true,
         "",
         OptionHelpGroup::Vision,
         "<N>",
         "PDF rasterization DPI, 72..300 (default: 150)",
         {true, 72, 300},
         {},
         &parse_u32_field<&EngineOptions::pdf_dpi>,
         &emit_u32_field<&EngineOptions::pdf_dpi>},
	{"--video-fps",
         OptionValueKind::Float,
         true,
         "video_fps",
         false,
         true,
         "",
         OptionHelpGroup::Vision,
         "<F>",
         "Default video frame sampling rate in FPS, 0.1..30.0 (default: 1.0)",
         {},
         {true, 0.1, true, 30.0, true},
         &parse_f64_field<&EngineOptions::video_fps>,
         &emit_f64_field<&EngineOptions::video_fps>},
	{"--max-video-frames",
         OptionValueKind::Int,
         true,
         "max_video_frames",
         false,
         true,
         "",
         OptionHelpGroup::Vision,
         "<N>",
         "Max frames sampled per video, 1..128 (default: 32)",
         {true, 1, 128},
         {},
         &parse_u32_field<&EngineOptions::max_video_frames>,
         &emit_u32_field<&EngineOptions::max_video_frames>},
	{"--max-video-bytes",
         OptionValueKind::Int,
         true,
         "max_video_bytes",
         false,
         true,
         "",
         OptionHelpGroup::Vision,
         "<N>",
         "Max raw video payload bytes, 1 MiB..256 MiB (default: 67108864)",
         {true, 1048576, 268435456},
         {},
         &parse_u64_size_field<&EngineOptions::max_video_bytes>,
         &emit_size_field<&EngineOptions::max_video_bytes>},
	{"--max-audio-bytes",
         OptionValueKind::Int,
         true,
         "max_audio_bytes",
         false,
         true,
         "",
         OptionHelpGroup::AudioStt,
         "<N>",
         "Max raw audio upload size, 1 MiB..256 MiB (default: 26214400)",
         {true, static_cast<int64_t>(kMinMaxAudioBytes), static_cast<int64_t>(kMaxMaxAudioBytes)},
         {},
         &parse_u64_size_field<&EngineOptions::max_audio_bytes>,
         &emit_size_field<&EngineOptions::max_audio_bytes>},
	{"--max-audio-seconds",
         OptionValueKind::Int,
         true,
         "max_audio_seconds",
         false,
         true,
         "",
         OptionHelpGroup::AudioStt,
         "<N>",
         "Max decoded audio duration in seconds, 1..28800 (default: 7200)",
         {true, 1, static_cast<int64_t>(kMaxAudioSec)},
         {},
         &parse_u32_field<&EngineOptions::max_audio_seconds>,
         &emit_u32_field<&EngineOptions::max_audio_seconds>},
	{"--max-tts-chars",
         OptionValueKind::Int,
         true,
         "max_tts_chars",
         false,
         true,
         "",
         OptionHelpGroup::AudioTts,
         "<N>",
         "Max TTS input characters, 64..32768 (default: 4096)",
         {true, static_cast<int64_t>(kMinMaxTtsChars), static_cast<int64_t>(kMaxMaxTtsChars)},
         {},
         &parse_u32_field<&EngineOptions::max_tts_chars>,
         &emit_u32_field<&EngineOptions::max_tts_chars>},
	{"--max-tts-seconds",
         OptionValueKind::Int,
         true,
         "max_tts_seconds",
         false,
         true,
         "",
         OptionHelpGroup::AudioTts,
         "<N>",
         "Max TTS audio duration in seconds, 1..1800 (default: 300)",
         {true, static_cast<int64_t>(kMinMaxTtsSec), static_cast<int64_t>(kMaxMaxTtsSec)},
         {},
         &parse_u32_field<&EngineOptions::max_tts_seconds>,
         &emit_u32_field<&EngineOptions::max_tts_seconds>},
	{"--snac-model",
         OptionValueKind::String,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::AudioTts,
         "<path>",
         "SNAC 24 kHz vocoder path for Orpheus-3B TTS",
         {},
         {},
         &parse_str_field<&EngineOptions::snac_model_path, false>,
         &emit_str_field<&EngineOptions::snac_model_path>},
	{"--tts-arch",
         OptionValueKind::Enum,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::AudioTts,
         "<arch>",
         "TTS architecture override: auto|qwen3|orpheus|kokoro (default: auto)",
         {},
         {},
         &parse_tts_arch_opt,
         &emit_tts_arch_opt},

	/* Speculative draft parameters & weights/LoRA/matmul. */
	{"--draft-mode",
         OptionValueKind::Enum,
         true,
         "draft_mode",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "<mode>",
         "Speculative drafter: external|mtp|dflash2|ngram|eagle3 (default: external)",
         {},
         {},
         &parse_draft_mode_opt,
         &emit_draft_mode_opt},
	{"--draft-tokens",
         OptionValueKind::Int,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "<K>",
         "Draft tokens per speculative round (default: 4; dflash2: block_size - 1; ngram: 8)",
         kU32Pos,
         {},
         &parse_draft_tokens_opt,
         &emit_draft_tokens_opt},
	{"--draft-hybrid-agree",
         OptionValueKind::Int,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "<N>",
         "Promote prompt-copy continuation (up to 16 drafts, one verify pass) once N tokens "
         "agree with neural drafts (default: 1; 0 = longer; on by default on same-GPU; setting "
         "it enables cross-GPU use)",
         kU32Any,
         {},
         &parse_draft_hybrid_agree_opt,
         &emit_draft_hybrid_agree_opt},
	{"--no-prompt-copy",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "",
         "Disable hybrid prompt-copy lookup for mtp / dflash2 / eagle3 speculation",
         {},
         {},
         &parse_no_prompt_copy_opt,
         &emit_no_prompt_copy_opt},
	{"--ngram-min-match",
         OptionValueKind::Int,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "<N>",
         "Minimum matching tokens for --draft-mode ngram, 1..64 (default: 4)",
         {true, 1, 64},
         {},
         &parse_u32_field<&EngineOptions::ngram_min_match>,
         &emit_u32_field<&EngineOptions::ngram_min_match>},
	{"--adaptive-draft",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "",
         "Enable empirical hold-cost adaptive draft depth",
         {},
         {},
         &parse_adaptive_draft_opt<true>,
         &emit_adaptive_draft_opt},
	{"--no-adaptive-draft",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "",
         "Keep fixed --draft-tokens without adaptive depth",
         {},
         {},
         &parse_adaptive_draft_opt<false>,
         nullptr},
	{"--spec-calibrate",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "",
         "Run startup verify-width warmup calibration for hold_costs",
         {},
         {},
         &parse_bool_const<&EngineOptions::spec_calibrate_hold_costs, true>,
         &emit_spec_calibrate_opt},
	{"--no-spec-calibrate",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::Speculative,
         "",
         "Skip startup verify-width warmup calibration",
         {},
         {},
         &parse_bool_const<&EngineOptions::spec_calibrate_hold_costs, false>,
         nullptr},
	{"--weights",
         OptionValueKind::Enum,
         true,
         "weights",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<mode>",
         "Load-time ISQ for F32/F16/BF16: none|auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4",
         {},
         {},
         &parse_weights_opt,
         &emit_weights_opt},
	{"--lora",
         OptionValueKind::String,
         true,
         "loras",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<spec>",
         "Repeatable runtime LoRA adapter: [<name>=]<path>[:<scale>]",
         {},
         {},
         &parse_lora_opt,
         &emit_lora_opt},
	{"--matmul-path",
         OptionValueKind::Enum,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "<path>",
         "Matrix-core GEMM path: auto|scalar|wmma|mpp (default: auto)",
         {},
         {},
         &parse_matmul_path_opt,
         &emit_matmul_path_opt},

	/* Server-only reasoning defaults (still in canonical schema for router/MCP/child argv). */
	{"--reasoning-format", OptionValueKind::Enum, false, "", false, false, "",
         OptionHelpGroup::ServerOnly, "<fmt>",
         "Reasoning parser format: auto|deepseek|none (server)"},
	{"--default-enable-thinking", OptionValueKind::Enum, false, "", false, false, "",
         OptionHelpGroup::ServerOnly, "<bool>",
         "Default enable_thinking state: true|false (server)"},

	/* VRAM budgets, calibration, fabric, sampling, and template options. */
	{"--hip-vram-budget-gb",
         OptionValueKind::Float,
         true,
         "hip_vram_budget_gb",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<GB>",
         "HIP GPU VRAM budget in GB (0 = auto from GPU VRAM, fallback 28.0)",
         {},
         kNonNegFinite,
         &parse_f32_field<&EngineOptions::hip_vram_budget_gb>,
         &emit_f32_field<&EngineOptions::hip_vram_budget_gb>},
	{"--metal-vram-budget-gb",
         OptionValueKind::Float,
         true,
         "metal_vram_budget_gb",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<GB>",
         "Metal working-set preflight budget in GB (0 = auto, 90% of recommended working set)",
         {},
         kNonNegFinite,
         &parse_f32_field<&EngineOptions::metal_vram_budget_gb>,
         &emit_f32_field<&EngineOptions::metal_vram_budget_gb>},
	{"--cuda-vram-budget-gb",
         OptionValueKind::Float,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::ModelPlacement,
         "<GB>",
         "CUDA GPU VRAM budget in GB for KV pool sizing (0 = auto, fallback 21.0)",
         {},
         kNonNegFinite,
         &parse_f32_field<&EngineOptions::cuda_vram_budget_gb>,
         &emit_f32_field<&EngineOptions::cuda_vram_budget_gb>},
	{"--calibration",
         OptionValueKind::String,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "<path>",
         "Load host/model calibration profile (default: ~/.config/cinder/calibration.json)",
         {},
         {},
         &parse_calibration_opt,
         &emit_calibration_opt},
	{"--no-calibration",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "",
         "Ignore saved host/model calibration profile (or CINDER_NO_CALIBRATION=1)",
         {},
         {},
         &parse_bool_const<&EngineOptions::no_calibration, true>,
         &emit_bool_single<&EngineOptions::no_calibration, true>},
	{"--prefill-chunk",
         OptionValueKind::String,
         false,
         "",
         true,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<N>",
         "Prefill chunk size in tokens (0 = auto, or auto:<N> cap)",
         {},
         {},
         &parse_prefill_chunk_opt,
         &emit_prefill_chunk_opt},
	{"--wire-f32",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "",
         "Transfer FP32 hidden states over TB5 instead of FP16",
         {},
         {},
         &parse_bool_const<&EngineOptions::wire_f32, true>,
         &emit_bool_single<&EngineOptions::wire_f32, true>},
	{"--force-staged",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "",
         "Force staged TB5 copy baseline (A/B test)",
         {},
         {},
         &parse_force_staged_opt,
         &emit_bool_single<&EngineOptions::force_staged, true>},
	{"--hip-lib",
         OptionValueKind::String,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "<path>",
         "Path to libamdhip64.dylib (or CINDER_HIP_LIB)",
         {},
         {},
         &parse_str_field<&EngineOptions::hip_lib_path, true>,
         &emit_str_field<&EngineOptions::hip_lib_path>},
	{"--hsaco",
         OptionValueKind::String,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "<path>",
         "Path to r9700_ops.hsaco (or CINDER_HSACO)",
         {},
         {},
         &parse_str_field<&EngineOptions::hsaco_path, true>,
         &emit_str_field<&EngineOptions::hsaco_path>},
	{"--no-hip-graph",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "",
         "Disable HIP Graph decode capture on HIP GPU (or CINDER_NO_HIP_GRAPH=1)",
         {},
         {},
         &parse_bool_const<&EngineOptions::enable_hip_graph, false>,
         &emit_bool_single<&EngineOptions::enable_hip_graph, false>},
	{"--cuda-lib",
         OptionValueKind::String,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "<path>",
         "Path to libcuda.dylib (or CINDER_CUDA_LIB / MACNV_CUDA_LIB)",
         {},
         {},
         &parse_str_field<&EngineOptions::cuda_lib_path, true>,
         &emit_str_field<&EngineOptions::cuda_lib_path>},
	{"--cubin",
         OptionValueKind::String,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "<path>",
         "Path to cuda_sm<XY>_ops.cubin (or CINDER_CUBIN)",
         {},
         {},
         &parse_str_field<&EngineOptions::cubin_path, true>,
         &emit_str_field<&EngineOptions::cubin_path>},
	{"--no-cuda-graph",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "",
         "Disable CUDA Graph decode capture on CUDA GPU (or CINDER_NO_CUDA_GRAPH=1)",
         {},
         {},
         &parse_bool_const<&EngineOptions::enable_cuda_graph, false>,
         &emit_bool_single<&EngineOptions::enable_cuda_graph, false>},
	{"--fast-prefill",
         OptionValueKind::Flag,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "",
         "Lossy 8-bit activations in R9700 EXL3/FITQ prefill matrix kernels (default: off)",
         {},
         {},
         &parse_bool_const<&EngineOptions::fast_prefill, true>,
         &emit_bool_single<&EngineOptions::fast_prefill, true>},
	{"--head-screen",
         OptionValueKind::Enum,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::FabricAndDiagnostics,
         "<mode>",
         "HeadScreen exact top-k LM head: auto|on|off (default: auto)",
         {},
         {},
         &parse_head_screen_opt,
         &emit_head_screen_opt},
	{"--chat-template-file",
         OptionValueKind::String,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<path>",
         "Override chat template with an explicit Jinja2 file",
         {},
         {},
         &parse_str_field<&EngineOptions::chat_template_file, true>,
         &emit_str_field<&EngineOptions::chat_template_file>},
	{"--min-p",
         OptionValueKind::Float,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<float>",
         "Min-p filter relative to top token when temp > 0 (default: 0.0, off)",
         {},
         kUnitClosed,
         &parse_f32_field<&EngineOptions::min_p>,
         &emit_f32_field<&EngineOptions::min_p>},
	{"--typical-p",
         OptionValueKind::Float,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<float>",
         "Locally typical sampling threshold in (0, 1] when temp > 0 (default: 1.0, off)",
         {},
         {true, 0.0, false, 1.0, true},
         &parse_f32_field<&EngineOptions::typical_p>,
         &emit_f32_field<&EngineOptions::typical_p>},
	{"--repeat-penalty",
         OptionValueKind::Float,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<float>",
         "Repetition penalty in (0, 10] over recent window (default: 1.0, off)",
         {},
         {true, 0.0, false, 10.0, true},
         &parse_f32_field<&EngineOptions::repeat_penalty>,
         &emit_f32_field<&EngineOptions::repeat_penalty>},
	{"--repeat-last-n",
         OptionValueKind::Int,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<N>",
         "Token window for --repeat-penalty (-1 = up to 4096, 0 = off, default: 64)",
         {true, -1, 4096},
         {},
         &parse_i32_field<&EngineOptions::repeat_last_n>,
         &emit_i32_field<&EngineOptions::repeat_last_n>},
	{"--xtc-probability",
         OptionValueKind::Float,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<float>",
         "XTC sampler activation probability in [0, 1] (default: 0.0, off)",
         {},
         kUnitClosed,
         &parse_f32_field<&EngineOptions::xtc_probability>,
         &emit_f32_field<&EngineOptions::xtc_probability>},
	{"--xtc-threshold",
         OptionValueKind::Float,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<float>",
         "XTC candidate probability threshold in [0, 0.5] (default: 0.1)",
         {},
         {true, 0.0, true, 0.5, true},
         &parse_f32_field<&EngineOptions::xtc_threshold>,
         &emit_f32_field<&EngineOptions::xtc_threshold>},
	{"--dry-multiplier",
         OptionValueKind::Float,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<float>",
         "DRY repetition penalty multiplier in [0, 10] (default: 0.0, off)",
         {},
         {true, 0.0, true, 10.0, true},
         &parse_f32_field<&EngineOptions::dry_multiplier>,
         &emit_f32_field<&EngineOptions::dry_multiplier>},
	{"--dry-base",
         OptionValueKind::Float,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<float>",
         "DRY exponential penalty base in [1, 10] (default: 1.75)",
         {},
         {true, 1.0, true, 10.0, true},
         &parse_f32_field<&EngineOptions::dry_base>,
         &emit_f32_field<&EngineOptions::dry_base>},
	{"--dry-allowed-length",
         OptionValueKind::Int,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<N>",
         "DRY minimum match length in 1..256 before penalizing (default: 2)",
         {true, 1, 256},
         {},
         &parse_u32_field<&EngineOptions::dry_allowed_length>,
         &emit_u32_field<&EngineOptions::dry_allowed_length>},
	{"--dry-penalty-last-n",
         OptionValueKind::Int,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<N>",
         "DRY lookback window (-1 = up to 4096, 0 = off, default: -1)",
         {true, -1, 4096},
         {},
         &parse_i32_field<&EngineOptions::dry_penalty_last_n>,
         &emit_i32_field<&EngineOptions::dry_penalty_last_n>},
	{"--dry-sequence-breaker",
         OptionValueKind::String,
         false,
         "",
         false,
         true,
         "",
         OptionHelpGroup::SamplingAndCache,
         "<s>",
         "Repeatable DRY sequence breaker string (default: \\n : \" *)",
         {},
         {},
         &parse_dry_sequence_breaker_opt,
         &emit_dry_sequence_breaker_opt},
};

struct UsageGroupHeader {
	OptionHelpGroup group;
	const char *title;
};

constexpr UsageGroupHeader kUsageGroups[] = {
	{OptionHelpGroup::ModelPlacement, "Model & Mode:"},
	{OptionHelpGroup::Speculative, "Speculative Decoding:"},
	{OptionHelpGroup::SamplingAndCache, "Context, Sampling & Caching:"},
	{OptionHelpGroup::KvCacheAndSwap, "KV Cache & Swap:"},
	{OptionHelpGroup::FabricAndDiagnostics, "Fabric & Diagnostics:"},
	{OptionHelpGroup::Vision, "Vision (multimodal):"},
	{OptionHelpGroup::AudioStt, "Audio (speech-to-text):"},
	{OptionHelpGroup::AudioTts, "Audio (text-to-speech):"},
};

} /* namespace */

bool parse_moe_cold_tier_name(std::string_view s, MoeColdTier &out)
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

const EngineOptionSpec *find_engine_option_by_toml_key(std::string_view toml_key)
{
	if (toml_key.empty())
		return nullptr;
	for (const EngineOptionSpec &spec : kEngineOptionSpecs) {
		if (spec.router_toml_key == toml_key)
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

std::string format_option_int_bounds_error(std::string_view key, const EngineOptionSpec &spec)
{
	if (!spec.int_bounds.has_bounds)
		return "'" + std::string(key) + "' must be an integer";
	return "'" + std::string(key) + "' must be an integer between " +
	       std::to_string(spec.int_bounds.min_val) + " and " +
	       std::to_string(spec.int_bounds.max_val);
}

std::string format_option_float_bounds_error(std::string_view key, const EngineOptionSpec &spec)
{
	if (!spec.float_bounds.has_bounds)
		return "'" + std::string(key) + "' must be a finite number";
	if (!spec.float_bounds.has_max) {
		return "'" + std::string(key) + "' must be a finite number " +
		       (spec.float_bounds.min_inclusive ? ">= " : "> ") +
		       fmt_num_bound(spec.float_bounds.min_val);
	}
	if (!spec.float_bounds.min_inclusive && spec.float_bounds.max_inclusive) {
		return "'" + std::string(key) + "' must be a number greater than " +
		       fmt_num_bound(spec.float_bounds.min_val) + " and at most " +
		       fmt_num_bound(spec.float_bounds.max_val);
	}
	return "'" + std::string(key) + "' must be a number between " +
	       fmt_num_bound(spec.float_bounds.min_val) + " and " +
	       fmt_num_bound(spec.float_bounds.max_val);
}

size_t engine_serve_flag_value_arity(std::string_view arg)
{
	if (arg.empty() || arg.front() != '-' || arg == "-" || arg == "--")
		return 0u;
	/* Inline `--flag=value` carries its value in the same argv token. */
	if (arg.find('=') != std::string_view::npos)
		return 0u;

	for (const EngineOptionSpec &spec : kEngineOptionSpecs) {
		if (spec.flag == arg || (!spec.cli_alias.empty() && spec.cli_alias == arg))
			return spec.value_kind == OptionValueKind::Flag ? 0u : 1u;
	}

	/* Server-only flags handled directly in engine/serve_main.cpp outside kEngineOptionSpecs. */
	static constexpr std::string_view kServeOnlyValueFlags[] = {
		"--scope-dir",
		"--max-queue",
		"--slot-save-path",
		"--responses-store-max",
		"--responses-store-mb",
		"--responses-store-ttl",
		"--thinking-token-budget",
		"--tool-call-parser",
	};
	for (const std::string_view f : kServeOnlyValueFlags) {
		if (arg == f)
			return 1u;
	}
	return 0u;
}

size_t next_engine_serve_arg_index(std::span<const std::string> args, size_t index)
{
	if (index >= args.size())
		return args.size();
	const size_t step = 1u + engine_serve_flag_value_arity(args[index]);
	const size_t rem = args.size() - index;
	return index + std::min(step, rem);
}

int parse_bound_engine_args_with_arity(const std::vector<std::string> &args, EngineOptions &opts,
                                       EngineCliState *state, std::string &err, bool stop_on_error)
{
	err.clear();
	std::vector<std::string> mut = args;
	std::vector<char *> ptrs;
	ptrs.reserve(mut.size() + 1u);
	char prog[] = "cinder";
	ptrs.push_back(prog);
	for (std::string &s : mut)
		ptrs.push_back(s.data());
	const int argc = static_cast<int>(ptrs.size());
	for (int i = 1; i < argc;) {
		const size_t arg_idx = static_cast<size_t>(i - 1);
		const size_t next_idx = next_engine_serve_arg_index(args, arg_idx);
		bool handled = false;
		std::string step_err;
		const int rc = parse_bound_engine_flag(ptrs[i], i, argc, ptrs.data(), opts, handled,
		                                       step_err, state);
		if (handled && rc != 0 && stop_on_error) {
			err = std::move(step_err);
			return rc;
		}
		i = static_cast<int>(next_idx) + 1;
	}
	return 0;
}

std::string format_option_f64(double v)
{
	return fmt_double_arg(v);
}

int parse_bound_engine_flag(const char *arg, int &i, int argc, char **argv, EngineOptions &opts,
                            bool &handled, std::string &err, EngineCliState *state)
{
	handled = false;
	err.clear();
	if (!arg)
		return 0;

	const std::string_view sv(arg);
	const EngineOptionSpec *matched = nullptr;
	for (const EngineOptionSpec &spec : kEngineOptionSpecs) {
		if (!spec.cli_exposed || !spec.parse_cli)
			continue;
		if (spec.flag == sv || (!spec.cli_alias.empty() && spec.cli_alias == sv)) {
			matched = &spec;
			break;
		}
	}
	if (!matched)
		return 0;

	handled = true;
	const char *val = nullptr;
	if (matched->value_kind != OptionValueKind::Flag) {
		if (i + 1 >= argc) {
			err = "Error: " + std::string(arg) + " requires a value";
			return -EINVAL;
		}
		val = argv[++i];
	}
	return matched->parse_cli(*matched, arg, val, opts, state, err);
}

void append_bound_engine_argv(const EngineOptions &opts, const EngineOptions &defaults,
                              std::vector<std::string> &out)
{
	append_bound_engine_argv_filtered(opts, defaults, nullptr, out);
}

void append_bound_engine_argv_filtered(const EngineOptions &opts, const EngineOptions &defaults,
                                       OptionFilterFn filter, std::vector<std::string> &out)
{
	for (const EngineOptionSpec &spec : kEngineOptionSpecs) {
		if (!spec.emit_argv)
			continue;
		if (filter && !filter(spec))
			continue;
		spec.emit_argv(spec, opts, defaults, out);
	}
}

bool append_bound_engine_flag(std::string_view flag, const EngineOptions &opts,
                              const EngineOptions &defaults, std::vector<std::string> &out)
{
	const EngineOptionSpec *spec = find_engine_option_spec(flag);
	if (!spec || !spec->emit_argv)
		return false;
	const size_t before = out.size();
	spec->emit_argv(*spec, opts, defaults, out);
	return out.size() > before;
}

std::string format_engine_options_usage(EngineUsageTarget target)
{
	std::string out;
	constexpr size_t kColWidth = 30u;
	for (size_t gi = 0u; gi < sizeof(kUsageGroups) / sizeof(kUsageGroups[0]); ++gi) {
		const UsageGroupHeader &gh = kUsageGroups[gi];
		bool has_any = false;
		for (const EngineOptionSpec &spec : kEngineOptionSpecs) {
			if (spec.cli_exposed && spec.help_group == gh.group) {
				has_any = true;
				break;
			}
		}
		if (!has_any)
			continue;
		if (!out.empty())
			out.push_back('\n');
		out.append(gh.title);
		out.push_back('\n');
		for (const EngineOptionSpec &spec : kEngineOptionSpecs) {
			if (!spec.cli_exposed || spec.help_group != gh.group)
				continue;
			std::string lhs = "  ";
			lhs.append(spec.flag);
			if (!spec.help_metavar.empty()) {
				lhs.push_back(' ');
				lhs.append(spec.help_metavar);
			}
			out.append(lhs);
			if (lhs.size() + 2u <= kColWidth) {
				out.append(kColWidth - lhs.size(), ' ');
			} else {
				out.append("  ");
			}
			const std::string_view summary = (target == EngineUsageTarget::Serve &&
			                                  !spec.serve_help_summary.empty())
			                                         ? spec.serve_help_summary
			                                         : spec.help_summary;
			out.append(summary);
			out.push_back('\n');
		}
	}
	return out;
}

bool parse_isq_option(std::string_view s, IsqOptions &out)
{
	std::string lc(s);
	for (char &c : lc)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	out.is_auto = false;
	out.scheme = IsqScheme::None;

	if (lc == "none" || lc == "off" || lc == "native") {
		out.scheme = IsqScheme::None;
		return true;
	}
	if (lc == "auto") {
		out.is_auto = true;
		out.scheme = IsqScheme::None;
		return true;
	}
	if (lc == "q8_0" || lc == "q8") {
		out.scheme = IsqScheme::Q8_0;
		return true;
	}
	if (lc == "fp8" || lc == "f8_e4m3") {
		out.scheme = IsqScheme::Fp8;
		return true;
	}
	if (lc == "q4_0") {
		out.scheme = IsqScheme::Q4_0;
		return true;
	}
	if (lc == "mlx8" || lc == "mlx_8bit" || lc == "mlx-8bit") {
		out.scheme = IsqScheme::Mlx8;
		return true;
	}
	if (lc == "mlx4" || lc == "mlx_4bit" || lc == "mlx-4bit") {
		out.scheme = IsqScheme::Mlx4;
		return true;
	}
	if (lc == "mxfp4") {
		out.scheme = IsqScheme::Mxfp4;
		return true;
	}
	return false;
}

const char *isq_scheme_name(IsqScheme scheme)
{
	switch (scheme) {
	case IsqScheme::None:
		return "none";
	case IsqScheme::Q8_0:
		return "q8_0";
	case IsqScheme::Fp8:
		return "fp8";
	case IsqScheme::Q4_0:
		return "q4_0";
	case IsqScheme::Mlx8:
		return "mlx8";
	case IsqScheme::Mlx4:
		return "mlx4";
	case IsqScheme::Mxfp4:
		return "mxfp4";
	}
	return "none";
}

std::string isq_options_label(const IsqOptions &opts)
{
	if (opts.is_auto)
		return "auto";
	return isq_scheme_name(opts.scheme);
}

bool parse_lora_spec(std::string_view s, LoraSpec &out, std::string *err)
{
	auto set_lora_err = [err](const std::string &msg) {
		if (err)
			*err = msg;
	};
	auto is_valid_adapter_name = [](std::string_view name) {
		if (name.empty() || name.size() > 128u || name[0] == '-')
			return false;
		for (unsigned char c : name) {
			if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.'))
				return false;
		}
		return true;
	};

	out = LoraSpec{};
	if (s.empty()) {
		set_lora_err("empty LoRA specification");
		return false;
	}

	/* Optional leading "<name>=" (only when prefix before '=' is a valid adapter name and has no '/'). */
	std::string_view rest = s;
	if (const size_t eq = s.find('='); eq != std::string_view::npos) {
		const std::string_view candidate = s.substr(0u, eq);
		if (candidate.find('/') == std::string_view::npos) {
			if (!is_valid_adapter_name(candidate)) {
				set_lora_err("invalid LoRA adapter name '" +
				             std::string(candidate) +
				             "' (allowed: [A-Za-z0-9_.-], cannot start with '-')");
				return false;
			}
			out.name = std::string(candidate);
			out.default_active = false;
			rest = s.substr(eq + 1u);
		}
	}

	if (rest.empty()) {
		set_lora_err("missing LoRA adapter path");
		return false;
	}

	/*
	 * Optional trailing ":<scale>". When the suffix after the last ':' parses as a
	 * numeric / floating-point literal, require it to be finite and within float range
	 * (rejecting ":nan", ":inf", ":1e99" rather than treating them as part of the path).
	 */
	out.scale = 1.0f;
	if (const size_t colon = rest.rfind(':');
	    colon != std::string_view::npos && colon > 0u && colon + 1u < rest.size()) {
		const std::string_view tail = rest.substr(colon + 1u);
		if (tail.find('/') == std::string_view::npos &&
		    !std::isspace(static_cast<unsigned char>(tail[0]))) {
			const std::string tail_str(tail);
			char *end = nullptr;
			errno = 0;
			const double dv = std::strtod(tail_str.c_str(), &end);
			const bool parsed_entire_token =
				(end != tail_str.c_str() &&
			         end == tail_str.c_str() + tail_str.size());
			if (parsed_entire_token) {
				if ((errno == ERANGE && std::fabs(dv) > 1.0) ||
				    !std::isfinite(dv) ||
				    std::fabs(dv) > static_cast<double>(
							    std::numeric_limits<float>::max())) {
					set_lora_err("LoRA scale must be a finite float: '" +
					             tail_str + "'");
					return false;
				}
				out.scale = static_cast<float>(dv);
				rest = rest.substr(0u, colon);
			}
		}
	}

	if (rest.empty()) {
		set_lora_err("missing LoRA adapter path");
		return false;
	}
	out.path = std::string(rest);
	return true;
}

} /* namespace cinder */
