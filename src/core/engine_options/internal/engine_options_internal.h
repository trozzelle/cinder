/*
 * Cinder: core/engine_options/internal/engine_options_internal.h
 *
 * Internal bounds constants, error formatters, member-pointer binder templates,
 * and callback declarations shared across the split engine_options TUs.
 */
#ifndef CINDER_CORE_ENGINE_OPTIONS_INTERNAL_H
#define CINDER_CORE_ENGINE_OPTIONS_INTERNAL_H

#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/isq_types.h"
#include "core/kv_types.h"
#include "core/lora_types.h"

#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::engine_options_detail
{

inline constexpr OptionIntBounds kU32Any{true, 0, static_cast<int64_t>(UINT32_MAX)};
inline constexpr OptionIntBounds kU32Pos{true, 1, static_cast<int64_t>(UINT32_MAX)};
inline constexpr OptionFloatBounds kUnitClosed{true, 0.0, true, 1.0, true};
inline constexpr OptionFloatBounds kNonNegFinite{true, 0.0, true, 0.0, true, false};

inline std::string fmt_num_bound(double v)
{
	char buf[40];
	std::snprintf(buf, sizeof(buf), "%.15g", v);
	return buf;
}

inline std::string fmt_float_arg(float v)
{
	char buf[40];
	std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
	return buf;
}

inline std::string fmt_double_arg(double v)
{
	char buf[48];
	std::snprintf(buf, sizeof(buf), "%.15g", v);
	return buf;
}

inline std::string invalid_int_msg(const EngineOptionSpec &spec)
{
	if (!spec.int_bounds.has_bounds)
		return "Error: invalid " + std::string(spec.flag);
	return "Error: invalid " + std::string(spec.flag) + " (must be in " +
	       std::to_string(spec.int_bounds.min_val) + ".." +
	       std::to_string(spec.int_bounds.max_val) + ")";
}

inline std::string invalid_float_msg(const EngineOptionSpec &spec)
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

template <bool Enabled>
int parse_adaptive_draft_opt(const EngineOptionSpec &, const char *, const char *,
                             EngineOptions &opts, EngineCliState *, std::string &)
{
	opts.adaptive_draft.enabled = Enabled;
	opts.adaptive_draft_explicit = true;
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

/* ---- Specialized option parser & emitter declarations ---------------------------------------- */

int parse_mode_opt(const EngineOptionSpec &, const char *, const char *val, EngineOptions &opts,
                   EngineCliState *, std::string &err);
void emit_mode_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                   const EngineOptions &defaults, std::vector<std::string> &out);

int parse_auto_policy_opt(const EngineOptionSpec &, const char *, const char *val,
                          EngineOptions &opts, EngineCliState *, std::string &err);
void emit_auto_policy_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                          const EngineOptions &defaults, std::vector<std::string> &out);

void emit_auto_disagg_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                          const EngineOptions &defaults, std::vector<std::string> &out);

int parse_split_layer_opt(const EngineOptionSpec &spec, const char *flag_used, const char *val,
                          EngineOptions &opts, EngineCliState *state, std::string &err);
int parse_expert_ratio_opt(const EngineOptionSpec &spec, const char *flag_used, const char *val,
                           EngineOptions &opts, EngineCliState *state, std::string &err);

int parse_moe_cold_tier_opt(const EngineOptionSpec &, const char *, const char *val,
                            EngineOptions &opts, EngineCliState *, std::string &err);
void emit_moe_cold_tier_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                            const EngineOptions &defaults, std::vector<std::string> &out);

void emit_first_gpu_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                        const EngineOptions &defaults, std::vector<std::string> &out);
void emit_second_gpu_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                         const EngineOptions &defaults, std::vector<std::string> &out);

int parse_pd_min_prompt_tokens_opt(const EngineOptionSpec &spec, const char *flag_used,
                                   const char *val, EngineOptions &opts, EngineCliState *state,
                                   std::string &err);
void emit_pd_min_prompt_tokens_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                                   const EngineOptions &defaults, std::vector<std::string> &out);

int parse_draft_mode_opt(const EngineOptionSpec &, const char *, const char *val,
                         EngineOptions &opts, EngineCliState *, std::string &err);
void emit_draft_mode_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                         const EngineOptions &defaults, std::vector<std::string> &out);

int parse_draft_tokens_opt(const EngineOptionSpec &spec, const char *flag_used, const char *val,
                           EngineOptions &opts, EngineCliState *state, std::string &err);
void emit_draft_tokens_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                           const EngineOptions &defaults, std::vector<std::string> &out);

int parse_draft_hybrid_agree_opt(const EngineOptionSpec &, const char *, const char *val,
                                 EngineOptions &opts, EngineCliState *state, std::string &err);
void emit_draft_hybrid_agree_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                                 const EngineOptions &defaults, std::vector<std::string> &out);

int parse_no_prompt_copy_opt(const EngineOptionSpec &, const char *, const char *,
                             EngineOptions &opts, EngineCliState *, std::string &);
void emit_no_prompt_copy_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                             const EngineOptions &defaults, std::vector<std::string> &out);

void emit_adaptive_draft_opt(const EngineOptionSpec &, const EngineOptions &opts,
                             const EngineOptions &defaults, std::vector<std::string> &out);
void emit_spec_calibrate_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                             const EngineOptions &defaults, std::vector<std::string> &out);

int parse_context_len_opt(const EngineOptionSpec &spec, const char *flag_used, const char *val,
                          EngineOptions &opts, EngineCliState *, std::string &err);
int parse_prefill_chunk_opt(const EngineOptionSpec &, const char *, const char *val,
                            EngineOptions &opts, EngineCliState *, std::string &err);
void emit_prefill_chunk_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                            const EngineOptions &defaults, std::vector<std::string> &out);
int parse_prefix_cache_dir_opt(const EngineOptionSpec &spec, const char *flag_used, const char *val,
                               EngineOptions &opts, EngineCliState *state, std::string &err);

int parse_weights_opt(const EngineOptionSpec &, const char *, const char *val, EngineOptions &opts,
                      EngineCliState *, std::string &err);
void emit_weights_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                      const EngineOptions &defaults, std::vector<std::string> &out);

int parse_lora_opt(const EngineOptionSpec &, const char *, const char *val, EngineOptions &opts,
                   EngineCliState *, std::string &err);
void emit_lora_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                   const EngineOptions &defaults, std::vector<std::string> &out);

int parse_kv_type_opt(const EngineOptionSpec &, const char *, const char *val, EngineOptions &opts,
                      EngineCliState *state, std::string &err);
void emit_kv_pool_grow_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                           const EngineOptions &defaults, std::vector<std::string> &out);

int parse_state_format_opt(const EngineOptionSpec &, const char *, const char *val,
                           EngineOptions &opts, EngineCliState *, std::string &err);
void emit_state_format_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                           const EngineOptions &defaults, std::vector<std::string> &out);
int parse_cached_state_format_opt(const EngineOptionSpec &, const char *, const char *val,
                                  EngineOptions &opts, EngineCliState *, std::string &err);
void emit_cached_state_format_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                                  const EngineOptions &defaults, std::vector<std::string> &out);

int parse_matmul_path_opt(const EngineOptionSpec &, const char *, const char *val,
                          EngineOptions &opts, EngineCliState *state, std::string &err);
void emit_matmul_path_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                          const EngineOptions &defaults, std::vector<std::string> &out);
int parse_force_staged_opt(const EngineOptionSpec &, const char *, const char *,
                           EngineOptions &opts, EngineCliState *state, std::string &);

int parse_calibration_opt(const EngineOptionSpec &, const char *, const char *val,
                          EngineOptions &opts, EngineCliState *, std::string &err);
void emit_calibration_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                          const EngineOptions &defaults, std::vector<std::string> &out);

int parse_head_screen_opt(const EngineOptionSpec &, const char *, const char *val,
                          EngineOptions &opts, EngineCliState *, std::string &err);
void emit_head_screen_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                          const EngineOptions &defaults, std::vector<std::string> &out);

int parse_dry_sequence_breaker_opt(const EngineOptionSpec &, const char *, const char *val,
                                   EngineOptions &opts, EngineCliState *, std::string &err);
void emit_dry_sequence_breaker_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                                   const EngineOptions &defaults, std::vector<std::string> &out);

int parse_vision_gpu_opt(const EngineOptionSpec &, const char *, const char *val,
                         EngineOptions &opts, EngineCliState *, std::string &err);
void emit_vision_gpu_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                         const EngineOptions &defaults, std::vector<std::string> &out);
int parse_no_vision_opt(const EngineOptionSpec &, const char *, const char *, EngineOptions &opts,
                        EngineCliState *, std::string &);

int parse_tts_arch_opt(const EngineOptionSpec &, const char *, const char *val, EngineOptions &opts,
                       EngineCliState *, std::string &err);
void emit_tts_arch_opt(const EngineOptionSpec &spec, const EngineOptions &opts,
                       const EngineOptions &defaults, std::vector<std::string> &out);

} /* namespace cinder::engine_options_detail */

#endif /* CINDER_CORE_ENGINE_OPTIONS_INTERNAL_H */
