/*
 * Cinder CLI: cli/scope/cli_scope_args.cpp
 *
 * Argument validation helpers and `cinder scope` parser for
 * status, switch, traces, experts, and import subcommands.
 */
#include "cli/cinder_scope.h"
#include "cli/scope/internal/cli_scope_internal.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace cinder::cli
{

namespace scope_detail
{

int take_flag_value(const std::vector<std::string> &args, size_t &i, const std::string &flag,
                    std::string &val_out, std::string &err)
{
	const std::string &a = args[i];
	if (a == flag) {
		if (i + 1u >= args.size()) {
			err = flag + " requires a value";
			return -EINVAL;
		}
		val_out = args[++i];
	} else if (a.rfind(flag + "=", 0u) == 0u) {
		val_out = a.substr(flag.size() + 1u);
	} else {
		return 0;
	}
	if (val_out.empty()) {
		err = flag + " requires a non-empty value";
		return -EINVAL;
	}
	return 1;
}

int parse_positive_u32(const std::string &s, const std::string &flag, uint32_t &out_val,
                       std::string &err)
{
	if (!parse_u32(s, out_val) || out_val == 0u) {
		err = flag + " must be a positive integer";
		return -EINVAL;
	}
	return 0;
}

int parse_positive_int(const std::string &s, const std::string &flag, int &out_val,
                       std::string &err)
{
	uint32_t v = 0u;
	if (!parse_u32(s, v) || v == 0u ||
	    v > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
		err = flag + " must be a positive integer";
		return -EINVAL;
	}
	out_val = static_cast<int>(v);
	return 0;
}

bool is_valid_hhmm(const std::string &hhmm)
{
	if (hhmm.size() < 4u || hhmm.size() > 5u)
		return false;
	const size_t colon = hhmm.find(':');
	if (colon == std::string::npos || colon == 0u || hhmm.size() - colon - 1u != 2u)
		return false;
	int h = 0;
	int m = 0;
	for (size_t i = 0u; i < colon; ++i) {
		if (hhmm[i] < '0' || hhmm[i] > '9')
			return false;
		h = h * 10 + (hhmm[i] - '0');
	}
	for (size_t i = colon + 1u; i < hhmm.size(); ++i) {
		if (hhmm[i] < '0' || hhmm[i] > '9')
			return false;
		m = m * 10 + (hhmm[i] - '0');
	}
	return h >= 0 && h <= 23 && m >= 0 && m <= 59;
}

int validate_url_flag(const std::string &url, std::string &err)
{
	if (url.empty())
		return 0;
	ParsedLoopbackUrl pu;
	return parse_base_url(url, pu, err);
}

} /* namespace scope_detail */

using scope_detail::parse_u32;

int parse_scope_cli_args(const std::vector<std::string> &args, ScopeCliArgs &out, std::string &err)
{
	out = ScopeCliArgs{};
	err.clear();

	if (args.empty()) {
		out.subcommand = ScopeSubcommand::Help;
		return 0;
	}

	const std::string &sub = args[0];
	if (sub == "-h" || sub == "--help" || sub == "help") {
		out.subcommand = ScopeSubcommand::Help;
		return 0;
	}

	if (sub == "status") {
		out.subcommand = ScopeSubcommand::Status;
		for (size_t i = 1u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.status.help = true;
				return 0;
			}
			if (a == "--json") {
				out.status.json = true;
			} else if (a == "--url") {
				if (i + 1u >= args.size()) {
					err = "--url requires a value";
					return -EINVAL;
				}
				out.status.url = args[++i];
			} else if (a.rfind("--url=", 0u) == 0u) {
				out.status.url = a.substr(6u);
			} else {
				err = "unknown option for `cinder scope status`: " + a;
				return -EINVAL;
			}
		}
		return 0;
	}

	if (sub == "switch") {
		out.subcommand = ScopeSubcommand::Switch;
		for (size_t i = 1u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.sw.help = true;
				return 0;
			}
			if (a == "--url") {
				if (i + 1u >= args.size()) {
					err = "--url requires a value";
					return -EINVAL;
				}
				out.sw.url = args[++i];
			} else if (a.rfind("--url=", 0u) == 0u) {
				out.sw.url = a.substr(6u);
			} else if (a == "--mode") {
				if (i + 1u >= args.size()) {
					err = "--mode requires a value";
					return -EINVAL;
				}
				out.sw.mode = args[++i];
			} else if (a.rfind("--mode=", 0u) == 0u) {
				out.sw.mode = a.substr(7u);
			} else if (a == "--ctx") {
				if (i + 1u >= args.size()) {
					err = "--ctx requires a value";
					return -EINVAL;
				}
				out.sw.ctx = std::atoi(args[++i].c_str());
				if (out.sw.ctx <= 0) {
					err = "--ctx must be a positive integer";
					return -EINVAL;
				}
			} else if (a.rfind("--ctx=", 0u) == 0u) {
				out.sw.ctx = std::atoi(a.substr(6u).c_str());
				if (out.sw.ctx <= 0) {
					err = "--ctx must be a positive integer";
					return -EINVAL;
				}
			} else if (a == "--timeout") {
				if (i + 1u >= args.size()) {
					err = "--timeout requires a value";
					return -EINVAL;
				}
				out.sw.timeout_secs = std::atoi(args[++i].c_str());
				if (out.sw.timeout_secs <= 0) {
					err = "--timeout must be a positive integer";
					return -EINVAL;
				}
			} else if (a.rfind("--timeout=", 0u) == 0u) {
				out.sw.timeout_secs = std::atoi(a.substr(10u).c_str());
				if (out.sw.timeout_secs <= 0) {
					err = "--timeout must be a positive integer";
					return -EINVAL;
				}
			} else if (!a.empty() && a[0] == '-') {
				err = "unknown option for `cinder scope switch`: " + a;
				return -EINVAL;
			} else if (out.sw.model.empty()) {
				out.sw.model = a;
			} else {
				err = "unexpected positional argument: " + a;
				return -EINVAL;
			}
		}
		if (!out.sw.help && out.sw.model.empty()) {
			err = "`cinder scope switch` requires <MODEL>";
			return -EINVAL;
		}
		return 0;
	}

	if (sub == "traces") {
		out.subcommand = ScopeSubcommand::Traces;
		out.traces.action = ScopeTracesAction::List;
		if (args.size() == 1u)
			return 0;
		size_t idx = 1u;
		if (args[1] == "-h" || args[1] == "--help") {
			out.traces.help = true;
			return 0;
		}
		if (args[1] == "list") {
			out.traces.action = ScopeTracesAction::List;
			idx = 2u;
		} else if (args[1] == "show") {
			out.traces.action = ScopeTracesAction::Show;
			idx = 2u;
		} else if (args[1] == "rm") {
			out.traces.action = ScopeTracesAction::Rm;
			idx = 2u;
		} else if (!args[1].empty() && args[1][0] != '-') {
			err = "unknown action for `cinder scope traces`: " + args[1];
			return -EINVAL;
		}
		for (size_t i = idx; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.traces.help = true;
				return 0;
			}
			if (a == "--json" && out.traces.action != ScopeTracesAction::Rm) {
				out.traces.json = true;
			} else if (a == "--model" && out.traces.action == ScopeTracesAction::List) {
				if (i + 1u >= args.size()) {
					err = "--model requires a value";
					return -EINVAL;
				}
				out.traces.model = args[++i];
			} else if (a.rfind("--model=", 0u) == 0u &&
			           out.traces.action == ScopeTracesAction::List) {
				out.traces.model = a.substr(8u);
			} else if (a == "--limit" && out.traces.action == ScopeTracesAction::List) {
				if (i + 1u >= args.size()) {
					err = "--limit requires a value";
					return -EINVAL;
				}
				if (!parse_u32(args[++i], out.traces.limit) ||
				    out.traces.limit == 0u) {
					err = "--limit must be a positive integer";
					return -EINVAL;
				}
			} else if (a.rfind("--limit=", 0u) == 0u &&
			           out.traces.action == ScopeTracesAction::List) {
				if (!parse_u32(a.substr(8u), out.traces.limit) ||
				    out.traces.limit == 0u) {
					err = "--limit must be a positive integer";
					return -EINVAL;
				}
			} else if (!a.empty() && a[0] == '-') {
				err = "unknown option for `cinder scope traces`: " + a;
				return -EINVAL;
			} else if (out.traces.action != ScopeTracesAction::List &&
			           out.traces.trace_id.empty()) {
				out.traces.trace_id = a;
			} else {
				err = "unexpected positional argument: " + a;
				return -EINVAL;
			}
		}
		if (!out.traces.help && out.traces.action != ScopeTracesAction::List &&
		    out.traces.trace_id.empty()) {
			err = "`cinder scope traces` requires <id>";
			return -EINVAL;
		}
		return 0;
	}

	if (sub == "experts") {
		out.subcommand = ScopeSubcommand::Experts;
		if (args.size() == 1u || args[1] == "-h" || args[1] == "--help") {
			out.experts.help = true;
			return 0;
		}
		if (args[1] == "specialists") {
			out.experts.action = ScopeExpertsAction::Specialists;
		} else if (args[1] == "expert") {
			out.experts.action = ScopeExpertsAction::Expert;
		} else if (args[1] == "grid") {
			out.experts.action = ScopeExpertsAction::Grid;
		} else {
			err = "unknown action for `cinder scope experts`: " + args[1];
			return -EINVAL;
		}
		for (size_t i = 2u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.experts.help = true;
				return 0;
			}
			if (a == "--json") {
				out.experts.json = true;
			} else if (a == "--layer") {
				if (i + 1u >= args.size()) {
					err = "--layer requires a value";
					return -EINVAL;
				}
				if (!parse_u32(args[++i], out.experts.layer)) {
					err = "--layer must be a non-negative integer";
					return -EINVAL;
				}
				out.experts.has_layer = true;
			} else if (a.rfind("--layer=", 0u) == 0u) {
				if (!parse_u32(a.substr(8u), out.experts.layer)) {
					err = "--layer must be a non-negative integer";
					return -EINVAL;
				}
				out.experts.has_layer = true;
			} else if (a == "--model") {
				if (i + 1u >= args.size()) {
					err = "--model requires a value";
					return -EINVAL;
				}
				out.experts.model = args[++i];
			} else if (a.rfind("--model=", 0u) == 0u) {
				out.experts.model = a.substr(8u);
			} else if (a == "--client" &&
			           out.experts.action != ScopeExpertsAction::Grid) {
				if (i + 1u >= args.size()) {
					err = "--client requires a value";
					return -EINVAL;
				}
				out.experts.client = args[++i];
			} else if (a.rfind("--client=", 0u) == 0u &&
			           out.experts.action != ScopeExpertsAction::Grid) {
				out.experts.client = a.substr(9u);
			} else if (a == "--url") {
				if (i + 1u >= args.size()) {
					err = "--url requires a value";
					return -EINVAL;
				}
				out.experts.url = args[++i];
			} else if (a.rfind("--url=", 0u) == 0u) {
				out.experts.url = a.substr(6u);
			} else if (!a.empty() && a[0] == '-') {
				err = "unknown option for `cinder scope experts`: " + a;
				return -EINVAL;
			} else if (!out.experts.has_layer) {
				if (!parse_u32(a, out.experts.layer)) {
					err = "layer must be a non-negative integer: " + a;
					return -EINVAL;
				}
				out.experts.has_layer = true;
			} else if (out.experts.action == ScopeExpertsAction::Expert &&
			           !out.experts.has_expert) {
				if (!parse_u32(a, out.experts.expert_id)) {
					err = "expert id must be a non-negative integer: " + a;
					return -EINVAL;
				}
				out.experts.has_expert = true;
			} else {
				err = "unexpected positional argument: " + a;
				return -EINVAL;
			}
		}
		if (!out.experts.help) {
			if (!out.experts.has_layer) {
				err = "`cinder scope experts` requires a layer (--layer L or "
				      "positional <L>)";
				return -EINVAL;
			}
			if (out.experts.action == ScopeExpertsAction::Expert &&
			    !out.experts.has_expert) {
				err = "`cinder scope experts expert` requires <L> <E>";
				return -EINVAL;
			}
		}
		return 0;
	}

	if (sub == "import") {
		out.subcommand = ScopeSubcommand::Import;
		if (args.size() == 1u) {
			out.import_args.help = true;
			return 0;
		}
		for (size_t i = 1u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.import_args.help = true;
				return 0;
			}
			if (a == "--json") {
				out.import_args.json = true;
			} else if (a == "--model") {
				if (i + 1u >= args.size()) {
					err = "--model requires a value";
					return -EINVAL;
				}
				out.import_args.model = args[++i];
			} else if (a.rfind("--model=", 0u) == 0u) {
				out.import_args.model = a.substr(8u);
			} else if (a == "--layers") {
				if (i + 1u >= args.size()) {
					err = "--layers requires a value";
					return -EINVAL;
				}
				if (!parse_u32(args[++i], out.import_args.n_layers) ||
				    out.import_args.n_layers == 0u) {
					err = "--layers must be a positive integer";
					return -EINVAL;
				}
			} else if (a.rfind("--layers=", 0u) == 0u) {
				if (!parse_u32(a.substr(9u), out.import_args.n_layers) ||
				    out.import_args.n_layers == 0u) {
					err = "--layers must be a positive integer";
					return -EINVAL;
				}
			} else if (a == "--d-model") {
				if (i + 1u >= args.size()) {
					err = "--d-model requires a value";
					return -EINVAL;
				}
				if (!parse_u32(args[++i], out.import_args.d_model) ||
				    out.import_args.d_model == 0u) {
					err = "--d-model must be a positive integer";
					return -EINVAL;
				}
			} else if (a.rfind("--d-model=", 0u) == 0u) {
				if (!parse_u32(a.substr(10u), out.import_args.d_model) ||
				    out.import_args.d_model == 0u) {
					err = "--d-model must be a positive integer";
					return -EINVAL;
				}
			} else if (!a.empty() && a[0] == '-') {
				err = "unknown option for `cinder scope import`: " + a;
				return -EINVAL;
			} else if (out.import_args.metalscope_dir.empty()) {
				out.import_args.metalscope_dir = a;
			} else {
				err = "unexpected positional argument: " + a;
				return -EINVAL;
			}
		}
		if (!out.import_args.help) {
			if (out.import_args.metalscope_dir.empty()) {
				err = "`cinder scope import` requires <metalscope_dir>";
				return -EINVAL;
			}
			if (out.import_args.model.empty()) {
				err = "`cinder scope import` requires --model <MODEL>";
				return -EINVAL;
			}
		}
		return 0;
	}

	if (sub == "concept") {
		out.subcommand = ScopeSubcommand::Concept;
		return scope_detail::parse_scope_concept_args(args, out.concept_args, err);
	}

	if (sub == "jlens") {
		out.subcommand = ScopeSubcommand::Jlens;
		return scope_detail::parse_scope_jlens_args(args, out.jlens, err);
	}

	if (sub == "jobs") {
		out.subcommand = ScopeSubcommand::Jobs;
		return scope_detail::parse_scope_jobs_args(args, out.jobs, err);
	}

	err = "unknown `cinder scope` subcommand: " + sub;
	return -EINVAL;
}

} /* namespace cinder::cli */
