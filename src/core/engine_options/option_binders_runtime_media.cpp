/*
 * Cinder: core/engine_options/option_binders_runtime_media.cpp
 *
 * Weights/ISQ, matmul/staged/calibration/head-screen/DRY, vision/TTS option
 * callbacks, plus public MoE cold-tier, ISQ, and LoRA spec parsers.
 */
#include "core/engine_options/internal/engine_options_internal.h"

#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/isq_types.h"
#include "core/lora_types.h"
#include "core/tts_config.h"
#include "core/vision_config.h"
#include "core/vision_types.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{
namespace engine_options_detail
{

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

} /* namespace engine_options_detail */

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
