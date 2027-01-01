/*
 * Cinder: core/engine_options/option_registry_cli.cpp
 *
 * Pure zero-GPU canonical engine option lookup, CLI flag parsing, child argv
 * emission, bounds error formatting, and usage generation.
 */
#include "core/engine_options/internal/engine_options_internal.h"

#include "core/engine_config.h"
#include "core/engine_options.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder
{
namespace
{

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

const EngineOptionSpec *find_engine_option_spec(std::string_view flag)
{
	for (const EngineOptionSpec &spec : canonical_engine_option_specs()) {
		if (spec.flag == flag)
			return &spec;
	}
	return nullptr;
}

const EngineOptionSpec *find_engine_option_by_toml_key(std::string_view toml_key)
{
	if (toml_key.empty())
		return nullptr;
	for (const EngineOptionSpec &spec : canonical_engine_option_specs()) {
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
		       engine_options_detail::fmt_num_bound(spec.float_bounds.min_val);
	}
	if (!spec.float_bounds.min_inclusive && spec.float_bounds.max_inclusive) {
		return "'" + std::string(key) + "' must be a number greater than " +
		       engine_options_detail::fmt_num_bound(spec.float_bounds.min_val) +
		       " and at most " +
		       engine_options_detail::fmt_num_bound(spec.float_bounds.max_val);
	}
	return "'" + std::string(key) + "' must be a number between " +
	       engine_options_detail::fmt_num_bound(spec.float_bounds.min_val) + " and " +
	       engine_options_detail::fmt_num_bound(spec.float_bounds.max_val);
}

size_t engine_serve_flag_value_arity(std::string_view arg)
{
	if (arg.empty() || arg.front() != '-' || arg == "-" || arg == "--")
		return 0u;
	/* Inline `--flag=value` carries its value in the same argv token. */
	if (arg.find('=') != std::string_view::npos)
		return 0u;

	for (const EngineOptionSpec &spec : canonical_engine_option_specs()) {
		if (spec.flag == arg || (!spec.cli_alias.empty() && spec.cli_alias == arg))
			return spec.value_kind == OptionValueKind::Flag ? 0u : 1u;
	}

	/* Server-only flags handled directly in serve_main.cpp outside kEngineOptionSpecs. */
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
	return engine_options_detail::fmt_double_arg(v);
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
	for (const EngineOptionSpec &spec : canonical_engine_option_specs()) {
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
	for (const EngineOptionSpec &spec : canonical_engine_option_specs()) {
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
		for (const EngineOptionSpec &spec : canonical_engine_option_specs()) {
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
		for (const EngineOptionSpec &spec : canonical_engine_option_specs()) {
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

} /* namespace cinder */
