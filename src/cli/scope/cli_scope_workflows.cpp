/*
 * Cinder CLI: cli/scope/cli_scope_workflows.cpp
 *
 * `cinder scope concept`, `cinder scope jlens`, and `cinder scope jobs` handlers.
 */
#include "cli/cinder_scope.h"
#include "cli/scope/internal/cli_scope_internal.h"
#include "cli/cinder_paths.h"
#include "base/json.h"
#include "scope/store/scope_store.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <string>

namespace cinder::cli
{

using namespace scope_detail;

namespace
{

int build_local_concepts_json(const std::string &model, std::string &json_out, std::string &err)
{
	cinder::scope::ScopeStore store;
	if (store.open(scope_state_dir(), &err) != 0)
		return -EIO;

	cinder::scope::ScopeModelRecord mrec;
	bool has_mrec = (store.get_model(model, mrec) == 0);
	std::string canon = store.resolve_canonical_checkpoint(model);
	std::string target_model = (has_mrec && !mrec.model_id.empty())
	                                   ? mrec.model_id
	                                   : (canon.empty() ? model : canon);

	bool missing_norms = false;
	auto summaries = store.list_concepts(model, &missing_norms);
	if (!has_mrec && summaries.empty()) {
		err = "unknown model: " + model;
		return -ENOENT;
	}
	json_out = cinder::scope::format_scope_concepts_json(
		target_model, has_mrec ? mrec.steer_enabled : false, missing_norms, summaries);
	return 0;
}

} /* namespace */

int cmd_scope_concept(const InstallPaths &paths, const ScopeConceptArgs &args)
{
	if (args.help) {
		print_concept_usage();
		return 0;
	}

	if (args.action == ScopeConceptAction::List) {
		ParsedLoopbackUrl pu;
		std::string err;
		if (parse_base_url(args.url, pu, err) != 0) {
			std::fprintf(stderr, "cinder scope concept list: %s\n", err.c_str());
			return 1;
		}
		std::string path = "/scope/api/concepts";
		if (!args.model.empty())
			path += "?model=" + url_encode(args.model);
		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_get_loopback(pu.host, pu.port, path, 5000, status, body, &herr);
		if (rc == 0) {
			if (status != 200) {
				std::fprintf(stderr, "cinder scope concept list: %s\n",
				             extract_error_detail(body, status).c_str());
				return 1;
			}
			return render_concepts_output(body, args.json, "cinder scope concept list");
		}
		if (args.url.empty() && !args.model.empty()) {
			std::string local_json;
			std::string serr;
			int lrc = build_local_concepts_json(args.model, local_json, serr);
			if (lrc != 0) {
				if (lrc == -ENOENT) {
					std::fprintf(stderr, "cinder scope concept list: %s\n",
					             serr.c_str());
				} else {
					std::fprintf(stderr,
					             "cinder scope concept list: failed to open "
					             "local ScopeStore: %s\n",
					             serr.c_str());
				}
				return 1;
			}
			return render_concepts_output(local_json, args.json,
			                              "cinder scope concept list");
		}
		std::fprintf(stderr, "cinder scope concept list: failed to reach %s: %s\n",
		             pu.base_url.c_str(), herr.c_str());
		return 1;
	}

	if (args.action == ScopeConceptAction::Learn) {
		cinder::JsonValue req = cinder::JsonValue::make_object();
		req["name"] = cinder::JsonValue(args.name);
		req["origin"] = cinder::JsonValue(std::string("cli"));
		if (!args.description.empty())
			req["description"] = cinder::JsonValue(args.description);
		if (!args.corpus_path.empty())
			req["corpus"] = cinder::JsonValue(args.corpus_path);
		if (!args.model.empty())
			req["model"] = cinder::JsonValue(args.model);
		return submit_scope_job_and_wait(
			paths, args.url, args.standalone, args.wait, args.json, args.model,
			args.mode, args.ctx, "/scope/api/concept/learn", req,
			"cinder scope concept learn", "concept learn for '" + args.name + "'");
	}

	if (args.action == ScopeConceptAction::Calibrate) {
		cinder::JsonValue req = cinder::JsonValue::make_object();
		req["name"] = cinder::JsonValue(args.name);
		req["origin"] = cinder::JsonValue(std::string("cli"));
		if (!args.model.empty())
			req["model"] = cinder::JsonValue(args.model);
		return submit_scope_job_and_wait(paths, args.url, args.standalone, args.wait,
		                                 args.json, args.model, args.mode, args.ctx,
		                                 "/scope/api/concept/calibrate", req,
		                                 "cinder scope concept calibrate",
		                                 "concept calibrate for '" + args.name + "'");
	}

	/* ScopeConceptAction::Delete */
	ParsedLoopbackUrl pu;
	std::string err;
	if (parse_base_url(args.url, pu, err) != 0) {
		std::fprintf(stderr, "cinder scope concept delete: %s\n", err.c_str());
		return 1;
	}
	cinder::JsonValue req = cinder::JsonValue::make_object();
	req["name"] = cinder::JsonValue(args.name);
	if (!args.model.empty())
		req["model"] = cinder::JsonValue(args.model);
	int status = 0;
	std::string body;
	std::string herr;
	int rc = http_post_loopback(pu.host, pu.port, "/scope/api/concept/delete",
	                            cinder::json_stringify(req), 5000, status, body, &herr);
	if (rc != 0) {
		std::fprintf(stderr, "cinder scope concept delete: failed to reach %s: %s\n",
		             pu.base_url.c_str(), herr.c_str());
		return 1;
	}
	if (status != 200) {
		std::fprintf(stderr, "cinder scope concept delete: %s\n",
		             extract_error_detail(body, status).c_str());
		return 1;
	}
	if (args.json)
		std::printf("%s\n", body.c_str());
	else
		std::printf("Deleted concept '%s'\n", args.name.c_str());
	return 0;
}

int cmd_scope_jlens(const InstallPaths &paths, const ScopeJlensArgs &args)
{
	if (args.help) {
		print_jlens_usage();
		return 0;
	}

	if (args.action == ScopeJlensAction::Status) {
		ParsedLoopbackUrl pu;
		std::string err;
		if (parse_base_url(args.url, pu, err) != 0) {
			std::fprintf(stderr, "cinder scope jlens status: %s\n", err.c_str());
			return 1;
		}
		std::string path = "/scope/api/lens";
		if (!args.model.empty())
			path += "?model=" + url_encode(args.model);
		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_get_loopback(pu.host, pu.port, path, 5000, status, body, &herr);
		if (rc != 0) {
			std::fprintf(stderr, "cinder scope jlens status: failed to reach %s: %s\n",
			             pu.base_url.c_str(), herr.c_str());
			return 1;
		}
		if (status != 200) {
			std::fprintf(stderr, "cinder scope jlens status: %s\n",
			             extract_error_detail(body, status).c_str());
			return 1;
		}
		return render_lens_status(body, args.json);
	}

	if (args.action == ScopeJlensAction::Use) {
		ParsedLoopbackUrl pu;
		std::string err;
		if (parse_base_url(args.url, pu, err) != 0) {
			std::fprintf(stderr, "cinder scope jlens use: %s\n", err.c_str());
			return 1;
		}
		cinder::JsonValue req = cinder::JsonValue::make_object();
		req["name"] = cinder::JsonValue(args.name);
		if (!args.model.empty())
			req["model"] = cinder::JsonValue(args.model);
		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_post_loopback(pu.host, pu.port, "/scope/api/lens/use",
		                            cinder::json_stringify(req), 5000, status, body, &herr);
		if (rc != 0) {
			std::fprintf(stderr, "cinder scope jlens use: failed to reach %s: %s\n",
			             pu.base_url.c_str(), herr.c_str());
			return 1;
		}
		if (status != 200) {
			std::fprintf(stderr, "cinder scope jlens use: %s\n",
			             extract_error_detail(body, status).c_str());
			return 1;
		}
		if (args.json) {
			std::printf("%s\n", body.c_str());
			return 0;
		}
		cinder::JsonValue resp;
		std::string chosen = args.name;
		if (cinder::json_parse(body, resp) == 0 && resp.is_object()) {
			if (const cinder::JsonValue *lv = resp.find("lens"); lv && lv->is_string())
				chosen = lv->as_string();
		}
		std::printf("Active lens: %s\n", chosen.c_str());
		return 0;
	}

	/* ScopeJlensAction::Learn */
	cinder::JsonValue req = cinder::JsonValue::make_object();
	req["origin"] = cinder::JsonValue(std::string("cli"));
	if (!args.model.empty())
		req["model"] = cinder::JsonValue(args.model);
	if (!args.source_path.empty())
		req["source"] = cinder::JsonValue(args.source_path);
	if (!args.until.empty())
		req["until"] = cinder::JsonValue(args.until);
	if (args.windows > 0u)
		req["windows"] = cinder::JsonValue(static_cast<int64_t>(args.windows));
	if (args.window_tokens > 0u)
		req["window_tokens"] = cinder::JsonValue(static_cast<int64_t>(args.window_tokens));
	if (args.stride > 0u)
		req["stride"] = cinder::JsonValue(static_cast<int64_t>(args.stride));
	if (args.fresh)
		req["fresh"] = cinder::JsonValue(true);
	return submit_scope_job_and_wait(paths, args.url, args.standalone, args.wait, args.json,
	                                 args.model, args.mode, args.ctx, "/scope/api/lens/learn",
	                                 req, "cinder scope jlens learn", "J-lens learn");
}

int cmd_scope_jobs(const ScopeJobsArgs &args)
{
	if (args.help) {
		print_jobs_usage();
		return 0;
	}

	ParsedLoopbackUrl pu;
	std::string err;
	if (parse_base_url(args.url, pu, err) != 0) {
		std::fprintf(stderr, "cinder scope jobs: %s\n", err.c_str());
		return 1;
	}

	if (args.action == ScopeJobsAction::List) {
		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_get_loopback(pu.host, pu.port, "/scope/api/jobs", 5000, status, body,
		                           &herr);
		if (rc != 0) {
			std::fprintf(stderr, "cinder scope jobs: failed to reach %s: %s\n",
			             pu.base_url.c_str(), herr.c_str());
			return 1;
		}
		if (status != 200) {
			std::fprintf(stderr, "cinder scope jobs: %s\n",
			             extract_error_detail(body, status).c_str());
			return 1;
		}
		return render_jobs_output(body, args.json);
	}

	/* ScopeJobsAction::Cancel */
	std::string target_job_id = args.job_id;
	if (target_job_id.empty()) {
		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_get_loopback(pu.host, pu.port, "/scope/api/jobs", 5000, status, body,
		                           &herr);
		if (rc != 0) {
			std::fprintf(stderr, "cinder scope jobs cancel: failed to reach %s: %s\n",
			             pu.base_url.c_str(), herr.c_str());
			return 1;
		}
		if (status != 200) {
			std::fprintf(stderr, "cinder scope jobs cancel: %s\n",
			             extract_error_detail(body, status).c_str());
			return 1;
		}
		cinder::JsonValue root;
		if (cinder::json_parse(body, root) == 0 && root.is_object()) {
			if (const cinder::JsonValue *latest = root.find("latest");
			    latest && latest->is_object()) {
				const cinder::JsonValue *jv = latest->find("job");
				const cinder::JsonValue *ov = latest->find("outcome");
				bool is_running = (!ov || ov->is_null() ||
				                   (ov->is_string() && ov->as_string().empty()));
				if (is_running && jv && jv->is_string())
					target_job_id = jv->as_string();
			}
		}
		if (target_job_id.empty()) {
			std::fprintf(stderr, "cinder scope jobs cancel: no active job to cancel\n");
			return 1;
		}
	}

	int status = 0;
	std::string body;
	std::string herr;
	const std::string cancel_path = "/scope/api/jobs/" + url_encode(target_job_id) + "/cancel";
	int rc = http_post_loopback(pu.host, pu.port, cancel_path, "{}", 5000, status, body, &herr);
	if (rc != 0) {
		std::fprintf(stderr, "cinder scope jobs cancel: failed to reach %s: %s\n",
		             pu.base_url.c_str(), herr.c_str());
		return 1;
	}
	if (status != 200) {
		std::fprintf(stderr, "cinder scope jobs cancel: %s\n",
		             extract_error_detail(body, status).c_str());
		return 1;
	}
	if (args.json) {
		std::printf("%s\n", body.c_str());
		return 0;
	}
	bool cancelled = false;
	cinder::JsonValue resp;
	if (cinder::json_parse(body, resp) == 0 && resp.is_object()) {
		if (const cinder::JsonValue *cv = resp.find("cancelled"); cv && cv->is_bool())
			cancelled = cv->as_bool();
	}
	if (cancelled)
		std::printf("Cancelled job %s\n", target_job_id.c_str());
	else
		std::printf("Job %s already finished\n", target_job_id.c_str());
	return 0;
}

} /* namespace cinder::cli */
