/*
 * Cinder CLI: cli/scope/cli_scope_args_workflows.cpp
 *
 * Argument parsers for `cinder scope concept`, `jlens`, and `jobs`.
 */
#include "cli/cinder_scope.h"
#include "cli/scope/internal/cli_scope_internal.h"

#include <cerrno>
#include <cstddef>
#include <string>
#include <vector>

namespace cinder::cli::scope_detail
{

int parse_scope_concept_args(const std::vector<std::string> &args, ScopeConceptArgs &out,
                             std::string &err)
{
	if (args.size() == 1u || args[1] == "-h" || args[1] == "--help") {
		out.help = true;
		return 0;
	}
	if (args[1] == "list") {
		out.action = ScopeConceptAction::List;
	} else if (args[1] == "learn") {
		out.action = ScopeConceptAction::Learn;
	} else if (args[1] == "calibrate") {
		out.action = ScopeConceptAction::Calibrate;
	} else if (args[1] == "delete") {
		out.action = ScopeConceptAction::Delete;
	} else {
		err = "unknown action for `cinder scope concept`: " + args[1];
		return -EINVAL;
	}
	const bool is_job_action = (out.action == ScopeConceptAction::Learn ||
	                            out.action == ScopeConceptAction::Calibrate);
	for (size_t i = 2u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			out.help = true;
			return 0;
		}
		std::string val;
		int fr = 0;
		if (a == "--json") {
			out.json = true;
		} else if ((fr = take_flag_value(args, i, "--model", val, err)) != 0) {
			if (fr < 0)
				return fr;
			out.model = val;
		} else if ((fr = take_flag_value(args, i, "--url", val, err)) != 0) {
			if (fr < 0)
				return fr;
			if (validate_url_flag(val, err) != 0)
				return -EINVAL;
			out.url = val;
		} else if (out.action == ScopeConceptAction::Learn &&
		           (fr = take_flag_value(args, i, "--corpus", val, err)) != 0) {
			if (fr < 0)
				return fr;
			out.corpus_path = val;
		} else if (is_job_action && a == "--wait") {
			out.wait = true;
		} else if (is_job_action && a == "--standalone") {
			out.standalone = true;
		} else if (is_job_action &&
		           (fr = take_flag_value(args, i, "--mode", val, err)) != 0) {
			if (fr < 0)
				return fr;
			out.mode = val;
		} else if (is_job_action &&
		           (fr = take_flag_value(args, i, "--ctx", val, err)) != 0) {
			if (fr < 0)
				return fr;
			if (parse_positive_int(val, "--ctx", out.ctx, err) != 0)
				return -EINVAL;
		} else if (!a.empty() && a[0] == '-') {
			err = "unknown option for `cinder scope concept`: " + a;
			return -EINVAL;
		} else if (out.action != ScopeConceptAction::List && out.name.empty()) {
			out.name = a;
		} else if (out.action == ScopeConceptAction::Learn && out.description.empty()) {
			out.description = a;
		} else {
			err = "unexpected positional argument: " + a;
			return -EINVAL;
		}
	}
	if (!out.help) {
		if (out.action != ScopeConceptAction::List && out.name.empty()) {
			err = "`cinder scope concept " + args[1] + "` requires <NAME>";
			return -EINVAL;
		}
		if (out.standalone && !out.url.empty()) {
			err = "--standalone cannot be combined with --url";
			return -EINVAL;
		}
		if (!out.standalone && (!out.mode.empty() || out.ctx > 0)) {
			err = "--mode and --ctx require --standalone";
			return -EINVAL;
		}
		if (out.standalone && out.model.empty()) {
			err = "--standalone requires --model <MODEL>";
			return -EINVAL;
		}
	}
	return 0;
}

int parse_scope_jlens_args(const std::vector<std::string> &args, ScopeJlensArgs &out,
                           std::string &err)
{
	if (args.size() == 1u || args[1] == "-h" || args[1] == "--help") {
		out.help = true;
		return 0;
	}
	if (args[1] == "status") {
		out.action = ScopeJlensAction::Status;
	} else if (args[1] == "use") {
		out.action = ScopeJlensAction::Use;
	} else if (args[1] == "learn") {
		out.action = ScopeJlensAction::Learn;
	} else {
		err = "unknown action for `cinder scope jlens`: " + args[1];
		return -EINVAL;
	}
	const bool is_learn = (out.action == ScopeJlensAction::Learn);
	for (size_t i = 2u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			out.help = true;
			return 0;
		}
		std::string val;
		int fr = 0;
		if (a == "--json") {
			out.json = true;
		} else if ((fr = take_flag_value(args, i, "--model", val, err)) != 0) {
			if (fr < 0)
				return fr;
			out.model = val;
		} else if ((fr = take_flag_value(args, i, "--url", val, err)) != 0) {
			if (fr < 0)
				return fr;
			if (validate_url_flag(val, err) != 0)
				return -EINVAL;
			out.url = val;
		} else if (is_learn &&
		           (fr = take_flag_value(args, i, "--windows", val, err)) != 0) {
			if (fr < 0)
				return fr;
			if (parse_positive_u32(val, "--windows", out.windows, err) != 0)
				return -EINVAL;
		} else if (is_learn && (fr = take_flag_value(args, i, "--until", val, err)) != 0) {
			if (fr < 0)
				return fr;
			if (!is_valid_hhmm(val)) {
				err = "--until must be in HH:MM format: " + val;
				return -EINVAL;
			}
			out.until = val;
		} else if (is_learn &&
		           (fr = take_flag_value(args, i, "--window-tokens", val, err)) != 0) {
			if (fr < 0)
				return fr;
			if (parse_positive_u32(val, "--window-tokens", out.window_tokens, err) != 0)
				return -EINVAL;
		} else if (is_learn && (fr = take_flag_value(args, i, "--stride", val, err)) != 0) {
			if (fr < 0)
				return fr;
			if (parse_positive_u32(val, "--stride", out.stride, err) != 0)
				return -EINVAL;
		} else if (is_learn && a == "--fresh") {
			out.fresh = true;
		} else if (is_learn && a == "--wait") {
			out.wait = true;
		} else if (is_learn && a == "--standalone") {
			out.standalone = true;
		} else if (is_learn && (fr = take_flag_value(args, i, "--mode", val, err)) != 0) {
			if (fr < 0)
				return fr;
			out.mode = val;
		} else if (is_learn && (fr = take_flag_value(args, i, "--ctx", val, err)) != 0) {
			if (fr < 0)
				return fr;
			if (parse_positive_int(val, "--ctx", out.ctx, err) != 0)
				return -EINVAL;
		} else if (!a.empty() && a[0] == '-') {
			err = "unknown option for `cinder scope jlens`: " + a;
			return -EINVAL;
		} else if (out.action == ScopeJlensAction::Use && out.name.empty()) {
			out.name = a;
		} else if (is_learn && out.source_path.empty()) {
			out.source_path = a;
		} else {
			err = "unexpected positional argument: " + a;
			return -EINVAL;
		}
	}
	if (!out.help) {
		if (out.action == ScopeJlensAction::Use && out.name.empty()) {
			err = "`cinder scope jlens use` requires <NAME|logit|jlens>";
			return -EINVAL;
		}
		if (out.action == ScopeJlensAction::Learn && out.windows == 0u &&
		    out.until.empty()) {
			err = "`cinder scope jlens learn` requires --windows <N> or --until "
			      "<HH:MM>";
			return -EINVAL;
		}
		if (out.standalone && !out.url.empty()) {
			err = "--standalone cannot be combined with --url";
			return -EINVAL;
		}
		if (!out.standalone && (!out.mode.empty() || out.ctx > 0)) {
			err = "--mode and --ctx require --standalone";
			return -EINVAL;
		}
		if (out.standalone && out.model.empty()) {
			err = "--standalone requires --model <MODEL>";
			return -EINVAL;
		}
	}
	return 0;
}

int parse_scope_jobs_args(const std::vector<std::string> &args, ScopeJobsArgs &out,
                          std::string &err)
{
	out.action = ScopeJobsAction::List;
	if (args.size() == 1u)
		return 0;
	size_t idx = 1u;
	if (args[1] == "-h" || args[1] == "--help") {
		out.help = true;
		return 0;
	}
	if (args[1] == "list") {
		out.action = ScopeJobsAction::List;
		idx = 2u;
	} else if (args[1] == "cancel") {
		out.action = ScopeJobsAction::Cancel;
		idx = 2u;
	} else if (!args[1].empty() && args[1][0] != '-') {
		err = "unknown action for `cinder scope jobs`: " + args[1];
		return -EINVAL;
	}
	for (size_t i = idx; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			out.help = true;
			return 0;
		}
		std::string val;
		int fr = 0;
		if (a == "--json") {
			out.json = true;
		} else if ((fr = take_flag_value(args, i, "--url", val, err)) != 0) {
			if (fr < 0)
				return fr;
			if (validate_url_flag(val, err) != 0)
				return -EINVAL;
			out.url = val;
		} else if (!a.empty() && a[0] == '-') {
			err = "unknown option for `cinder scope jobs`: " + a;
			return -EINVAL;
		} else if (out.action == ScopeJobsAction::Cancel && out.job_id.empty()) {
			out.job_id = a;
		} else {
			err = "unexpected positional argument: " + a;
			return -EINVAL;
		}
	}
	return 0;
}

} /* namespace cinder::cli::scope_detail */
