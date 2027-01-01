/*
 * Cinder Scope: scope/router/scope_router_jobs_lookup.cpp
 *
 * /scope/api/lookup, /scope/api/jobs/.../cancel|seen, and learn/calibrate handlers.
 */
#include "scope/router/internal/scope_router_internal.h"

#include "runtime/scheduler/scheduler.h"
#include "scope/scope_jobs.h"
#include "scope/store/scope_steer.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <set>
#include <utility>
#include <vector>

namespace cinder::scope::router_detail
{

ScopeHttpResponse handle_lookup(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "POST")
		return make_error_response(405, "method not allowed");

	JsonValue jbody;
	std::string jerr;
	if (json_parse(req.body, jbody, &jerr) != 0 || !jbody.is_object())
		return make_error_response(400, "invalid JSON body");

	const JsonValue *trace_v = jbody.find("trace");
	const JsonValue *client_v = jbody.find("client");
	const JsonValue *ask_v = jbody.find("ask");
	const JsonValue *again_v = jbody.find("again");
	const JsonValue *stop_v = jbody.find("stop");
	const std::string trace_id = (trace_v && trace_v->is_string()) ? trace_v->as_string() : "";
	const std::string client = (client_v && client_v->is_string()) ? client_v->as_string() : "";
	const std::string ask_id = (ask_v && ask_v->is_string()) ? ask_v->as_string() : "";
	const bool is_again = (again_v && again_v->is_bool() && again_v->as_bool());
	const bool is_stop = (stop_v && stop_v->is_bool() && stop_v->as_bool());

	if (!deps.lookup_state)
		return make_error_response(503, "lookup state unavailable");

	if (is_stop) {
		bool stopped = false;
		std::lock_guard<std::mutex> lk(deps.lookup_state->mu);
		for (auto &[tid, run] : deps.lookup_state->active) {
			if ((!trace_id.empty() && (tid == trace_id || run->rid == trace_id)) ||
			    (!ask_id.empty() && run->ask_id == ask_id)) {
				run->cancel_flag.store(true, std::memory_order_relaxed);
				stopped = true;
			}
		}
		JsonValue resp = JsonValue::make_object();
		resp["stopped"] = JsonValue(stopped);
		return make_json_response(200, json_stringify(resp));
	}

	if (trace_id.empty())
		return make_error_response(400, "'trace' id is required");

	const ScopeRouterBoundState bound = get_bound(deps);
	if (!bound.store || !bound.store->is_open())
		return make_error_response(503, "scope store unavailable");
	if (!bound.has_ple)
		return make_error_response(400,
		                           "active model does not have PLE/Engram lookup layers");

	bound.store->flush();
	ScopeTraceRecord trec;
	if (bound.store->get_trace(trace_id, trec) != 0)
		return make_error_response(404, "trace not found: " + trace_id);
	if (!trec.model_id.empty() && trec.model_id != bound.model_name)
		return make_error_response(400,
		                           "trace belongs to a different model: " + trec.model_id);
	if (trec.prompt_tokens.empty() || trec.reply_tokens.empty())
		return make_error_response(400, "trace has no prompt/reply tokens to score");

	const std::string canon_trace_id = trec.trace_id.empty() ? trace_id : trec.trace_id;

	uint32_t cached_ng = 0u;
	std::string cached_payload;
	if (bound.store->get_lookup_cache(canon_trace_id, cached_ng, cached_payload) == 0 &&
	    !cached_payload.empty())
		return make_json_response(200, std::move(cached_payload));

	std::shared_ptr<ScopeLookupRun> run;
	bool is_owner = false;
	{
		std::lock_guard<std::mutex> lk(deps.lookup_state->mu);
		auto it = deps.lookup_state->active.find(canon_trace_id);
		if (it != deps.lookup_state->active.end()) {
			run = it->second;
		} else if (!is_again) {
			run = std::make_shared<ScopeLookupRun>();
			run->trace_id = canon_trace_id;
			run->rid = trec.rid;
			run->ask_id = ask_id;
			deps.lookup_state->active.emplace(canon_trace_id, run);
			is_owner = true;
		}
	}

	if (!run)
		return make_error_response(404, "no active lookup for trace: " + canon_trace_id);

	const auto is_stopping = [&]() -> bool {
		return deps.stop_requested && deps.stop_requested->load(std::memory_order_acquire);
	};
	const auto peer_disconnected = [&]() -> bool {
		return deps.is_disconnected && deps.is_disconnected();
	};

	if (!is_owner) {
		std::unique_lock<std::mutex> rlk(run->mu);
		while (!run->done && !is_stopping() && !peer_disconnected())
			run->cv.wait_for(rlk, std::chrono::milliseconds(100));
		if (!run->done) {
			if (peer_disconnected()) {
				ScopeHttpResponse suppressed;
				suppressed.status = 0;
				suppressed.handled = true;
				return suppressed;
			}
			return make_error_response(503, "server stopping");
		}
		return make_json_response(run->http_status, run->body);
	}

	auto finish_run = [&](int status, std::string payload) -> ScopeHttpResponse {
		{
			std::lock_guard<std::mutex> rlk(run->mu);
			run->http_status = status;
			run->body = payload;
			run->done = true;
		}
		run->cv.notify_all();
		{
			std::lock_guard<std::mutex> lk(deps.lookup_state->mu);
			auto it = deps.lookup_state->active.find(canon_trace_id);
			if (it != deps.lookup_state->active.end() && it->second == run)
				deps.lookup_state->active.erase(it);
		}
		return make_json_response(status, std::move(payload));
	};

	if (!bound.engine || !bound.exclusive_runner)
		return finish_run(503, make_detail_json("engine exclusive runner unavailable"));

	std::vector<int32_t> all_tokens;
	all_tokens.reserve(trec.prompt_tokens.size() + trec.reply_tokens.size());
	all_tokens.insert(all_tokens.end(), trec.prompt_tokens.begin(), trec.prompt_tokens.end());
	all_tokens.insert(all_tokens.end(), trec.reply_tokens.begin(), trec.reply_tokens.end());
	const uint32_t score_start = static_cast<uint32_t>(trec.prompt_tokens.size() - 1u);

	ScoreSequenceResult res_on;
	ScoreSequenceResult res_off;
	std::string run_err;
	const int run_rc = bound.exclusive_runner(
		[&](DualGpuEngine &eng, std::string *rerr) -> int {
			auto make_progress = [&](uint32_t reading,
		                                 std::chrono::steady_clock::time_point t0) {
				return [&, reading, t0](uint32_t done_t, uint32_t next_t,
			                                uint32_t total_t) {
					if (client.empty() || total_t == 0u ||
				            !deps.on_lookup_progress)
						return;
					const double elapsed =
						std::chrono::duration<double>(
							std::chrono::steady_clock::now() - t0)
							.count();
					const double done_f = static_cast<double>(done_t) /
				                              static_cast<double>(total_t);
					const double next_f = static_cast<double>(next_t) /
				                              static_cast<double>(total_t);
					const double expect =
						(done_f > 0.05) ? (elapsed / done_f) : 0.0;
					deps.on_lookup_progress(client, ask_id, reading, done_f,
				                                next_f, elapsed, expect);
				};
			};

			ScoreSequenceOptions opt_on;
			opt_on.score_start_pos = score_start;
			opt_on.top_k = 10u;
			opt_on.cancel_flag = &run->cancel_flag;
			opt_on.on_progress = make_progress(0u, std::chrono::steady_clock::now());
			const int rc = eng.score_sequence(all_tokens, opt_on, res_on, rerr);
			if (rc != 0)
				return rc;

			auto off_plan = std::make_shared<ScopePlan>();
			off_plan->disable_lookup = true;
			off_plan->steer_signature = compute_steer_signature({}, true);
			ScoreSequenceOptions opt_off;
			opt_off.scope_plan = std::move(off_plan);
			opt_off.score_start_pos = score_start;
			opt_off.top_k = 10u;
			opt_off.cancel_flag = &run->cancel_flag;
			opt_off.on_progress = make_progress(1u, std::chrono::steady_clock::now());
			return eng.score_sequence(all_tokens, opt_off, res_off, rerr);
		},
		&run->cancel_flag, &run_err);

	if (run_rc == -ECANCELED) {
		const bool stopping = is_stopping();
		return finish_run(
			stopping ? 503 : 409,
			make_detail_json(stopping ? "server stopping" : "lookup cancelled"));
	}
	if (run_rc == -EBUSY || run_rc == -EAGAIN)
		return finish_run(503, make_detail_json(run_err.empty()
		                                                ? "server busy: lookup queue full"
		                                                : run_err));
	if (run_rc == -EINVAL)
		return finish_run(400, make_detail_json(run_err.empty() ? "invalid lookup sequence"
		                                                        : run_err));
	if (run_rc == -ENOSPC)
		return finish_run(503,
		                  make_detail_json(run_err.empty()
		                                           ? "insufficient KV capacity for lookup"
		                                           : run_err));
	if (run_rc != 0)
		return finish_run(
			500, make_detail_json(run_err.empty() ? "lookup scoring failed" : run_err));

	const uint32_t ngram = std::max<uint32_t>(1u, bound.ple_ngram_size);
	JsonValue ans = JsonValue::make_object();
	ans["trace"] = JsonValue(canon_trace_id);
	ans["ngram"] = JsonValue(static_cast<int64_t>(ngram));
	JsonValue j_ids = JsonValue::make_array();
	JsonValue j_lp_on = JsonValue::make_array();
	JsonValue j_lp_off = JsonValue::make_array();
	JsonValue j_top_ids_on = JsonValue::make_array();
	JsonValue j_top_lp_on = JsonValue::make_array();
	JsonValue j_top_ids_off = JsonValue::make_array();
	JsonValue j_top_lp_off = JsonValue::make_array();
	std::set<int32_t> vocab_ids;

	const size_t n_rows = std::min(res_on.target_ids.size(), res_off.target_ids.size());
	for (size_t i = 0u; i < n_rows; i++) {
		j_ids.push_back(JsonValue(static_cast<int64_t>(res_on.target_ids[i])));
		vocab_ids.insert(res_on.target_ids[i]);
		j_lp_on.push_back(JsonValue(static_cast<double>(res_on.target_logprobs[i])));
		j_lp_off.push_back(JsonValue(static_cast<double>(res_off.target_logprobs[i])));

		JsonValue tion = JsonValue::make_array();
		JsonValue tlon = JsonValue::make_array();
		for (size_t k = 0u; k < res_on.top_ids[i].size(); k++) {
			tion.push_back(JsonValue(static_cast<int64_t>(res_on.top_ids[i][k])));
			tlon.push_back(JsonValue(static_cast<double>(res_on.top_logprobs[i][k])));
			vocab_ids.insert(res_on.top_ids[i][k]);
		}
		j_top_ids_on.push_back(std::move(tion));
		j_top_lp_on.push_back(std::move(tlon));

		JsonValue tioff = JsonValue::make_array();
		JsonValue tloff = JsonValue::make_array();
		for (size_t k = 0u; k < res_off.top_ids[i].size(); k++) {
			tioff.push_back(JsonValue(static_cast<int64_t>(res_off.top_ids[i][k])));
			tloff.push_back(JsonValue(static_cast<double>(res_off.top_logprobs[i][k])));
			vocab_ids.insert(res_off.top_ids[i][k]);
		}
		j_top_ids_off.push_back(std::move(tioff));
		j_top_lp_off.push_back(std::move(tloff));
	}

	JsonValue j_vocab = JsonValue::make_object();
	for (int32_t tid : vocab_ids)
		j_vocab[std::to_string(tid)] =
			JsonValue(bound.engine->tokenizer().decode_token(tid));

	ans["ids"] = std::move(j_ids);
	ans["lp_on"] = std::move(j_lp_on);
	ans["lp_off"] = std::move(j_lp_off);
	ans["top_ids_on"] = std::move(j_top_ids_on);
	ans["top_lp_on"] = std::move(j_top_lp_on);
	ans["top_ids_off"] = std::move(j_top_ids_off);
	ans["top_lp_off"] = std::move(j_top_lp_off);
	ans["vocab"] = std::move(j_vocab);

	const std::string payload = json_stringify(ans);
	(void)bound.store->put_lookup_cache(canon_trace_id, ngram, payload);
	return finish_run(200, payload);
}

ScopeHttpResponse handle_job_action(const ScopeHttpRequest &req, const ScopeRouterDeps &deps,
                                    const std::string &job_id, bool bad_id, bool is_cancel)
{
	if (req.method != "POST")
		return make_error_response(405, "method not allowed");
	if (bad_id)
		return make_error_response(400, "invalid job id");

	const ScopeRouterBoundState bound = get_bound(deps);
	if (!bound.store || !bound.store->is_open())
		return make_error_response(503, "scope store unavailable");
	if (!deps.job_manager)
		return make_error_response(503, "scope job manager unavailable");

	std::string jerr;
	if (is_cancel) {
		bool cancelled = false;
		const int rc = deps.job_manager->cancel_job(job_id, cancelled, &jerr);
		if (rc != 0)
			return make_job_errno_response(rc, jerr, "failed to cancel job");
		JsonValue resp = JsonValue::make_object();
		resp["ok"] = JsonValue(true);
		resp["job"] = JsonValue(job_id);
		resp["cancelled"] = JsonValue(cancelled);
		return make_json_response(200, json_stringify(resp));
	}

	const int rc = deps.job_manager->mark_seen(job_id, &jerr);
	if (rc != 0)
		return make_job_errno_response(rc, jerr, "failed to mark job seen");
	JsonValue resp = JsonValue::make_object();
	resp["ok"] = JsonValue(true);
	resp["job"] = JsonValue(job_id);
	return make_json_response(200, json_stringify(resp));
}

ScopeHttpResponse handle_concept_learn(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (!deps.job_manager)
		return make_error_response(503, "scope job manager unavailable");

	if (req.method == "GET") {
		const auto params = parse_query_params(req.query);
		const std::string name = params.count("name") ? params.at("name") : "";
		const std::string model = params.count("model") ? params.at("model") : "";
		const std::string corpus = params.count("corpus") ? params.at("corpus") : "";
		JsonValue plan;
		std::string jerr;
		const int rc =
			deps.job_manager->plan_concept_learn(name, model, corpus, plan, &jerr);
		if (rc != 0)
			return make_job_errno_response(rc, jerr, "failed to plan concept learn");
		return make_json_response(200, json_stringify(plan));
	}
	if (req.method == "POST") {
		JsonValue jbody;
		std::string jerr;
		if (json_parse(req.body, jbody, &jerr) != 0 || !jbody.is_object())
			return make_error_response(400, "invalid JSON body");
		const JsonValue *nv = jbody.find("name");
		if (!nv || !nv->is_string() || nv->as_string().empty())
			return make_error_response(400, "'name' string is required");
		ConceptLearnRequest creq;
		creq.name = nv->as_string();
		std::string ferr;
		if (!parse_opt_string_field(jbody, "description", creq.description, ferr) ||
		    !parse_opt_string_field(jbody, "corpus", creq.corpus_path, ferr) ||
		    !parse_opt_string_field(jbody, "model", creq.model, ferr) ||
		    !parse_opt_origin_field(jbody, creq.origin, ferr))
			return make_error_response(400, ferr);
		std::string job_id;
		const int rc = deps.job_manager->start_concept_learn(creq, job_id, &jerr);
		if (rc != 0)
			return make_job_errno_response(rc, jerr, "failed to start concept learn");
		JsonValue resp = JsonValue::make_object();
		resp["job"] = JsonValue(job_id);
		resp["kind"] = JsonValue(std::string("learn"));
		resp["name"] = JsonValue(creq.name);
		return make_json_response(202, json_stringify(resp));
	}
	return make_error_response(405, "method not allowed");
}

ScopeHttpResponse handle_concept_calibrate(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "POST")
		return make_error_response(405, "method not allowed");
	if (!deps.job_manager)
		return make_error_response(503, "scope job manager unavailable");

	JsonValue jbody;
	std::string jerr;
	if (json_parse(req.body, jbody, &jerr) != 0 || !jbody.is_object())
		return make_error_response(400, "invalid JSON body");
	const JsonValue *nv = jbody.find("name");
	if (!nv || !nv->is_string() || nv->as_string().empty())
		return make_error_response(400, "'name' string is required");
	ConceptCalibrateRequest creq;
	creq.name = nv->as_string();
	std::string ferr;
	if (!parse_opt_string_field(jbody, "model", creq.model, ferr) ||
	    !parse_opt_origin_field(jbody, creq.origin, ferr))
		return make_error_response(400, ferr);
	std::string job_id;
	const int rc = deps.job_manager->start_concept_calibrate(creq, job_id, &jerr);
	if (rc != 0)
		return make_job_errno_response(rc, jerr, "failed to start concept calibration");
	JsonValue resp = JsonValue::make_object();
	resp["job"] = JsonValue(job_id);
	resp["kind"] = JsonValue(std::string("calibrate"));
	resp["name"] = JsonValue(creq.name);
	return make_json_response(202, json_stringify(resp));
}

ScopeHttpResponse handle_lens_learn(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (!deps.job_manager)
		return make_error_response(503, "scope job manager unavailable");

	if (req.method == "GET") {
		const auto params = parse_query_params(req.query);
		const std::string model = params.count("model") ? params.at("model") : "";
		const std::string source = params.count("source") ? params.at("source") : "";
		const std::string until = params.count("until") ? params.at("until") : "";
		uint32_t windows = 0u;
		uint32_t window_tokens = 2048u;
		if (auto it = params.find("windows"); it != params.end() && !it->second.empty()) {
			if (!parse_nonneg_u32(it->second, windows))
				return make_error_response(
					400, "'windows' must be a non-negative integer");
		}
		if (auto it = params.find("window_tokens");
		    it != params.end() && !it->second.empty()) {
			if (!parse_nonneg_u32(it->second, window_tokens) || window_tokens == 0u)
				return make_error_response(
					400, "'window_tokens' must be a positive integer");
		}
		JsonValue plan;
		std::string jerr;
		const int rc = deps.job_manager->plan_lens_learn(model, source, until, windows,
		                                                 window_tokens, plan, &jerr);
		if (rc != 0)
			return make_job_errno_response(rc, jerr, "failed to plan lens learn");
		return make_json_response(200, json_stringify(plan));
	}
	if (req.method == "POST") {
		JsonValue jbody;
		std::string jerr;
		if (json_parse(req.body, jbody, &jerr) != 0 || !jbody.is_object())
			return make_error_response(400, "invalid JSON body");
		LensLearnRequest lreq;
		std::string ferr;
		if (!parse_opt_string_field(jbody, "model", lreq.model, ferr) ||
		    !parse_opt_string_field(jbody, "source", lreq.source_path, ferr) ||
		    !parse_opt_string_field(jbody, "until", lreq.until_hhmm, ferr) ||
		    !parse_opt_u32_field(jbody, "windows", false, lreq.windows, ferr) ||
		    !parse_opt_u32_field(jbody, "window_tokens", true, lreq.window_tokens, ferr) ||
		    !parse_opt_u32_field(jbody, "stride", true, lreq.stride, ferr) ||
		    !parse_opt_origin_field(jbody, lreq.origin, ferr))
			return make_error_response(400, ferr);
		if (const JsonValue *fv = jbody.find("fresh"); fv && !fv->is_null()) {
			if (!fv->is_bool())
				return make_error_response(400, "'fresh' must be a boolean");
			lreq.fresh = fv->as_bool();
		}
		std::string job_id;
		const int rc = deps.job_manager->start_lens_learn(lreq, job_id, &jerr);
		if (rc != 0)
			return make_job_errno_response(rc, jerr, "failed to start lens learn");
		JsonValue resp = JsonValue::make_object();
		resp["job"] = JsonValue(job_id);
		resp["kind"] = JsonValue(std::string("lens-learn"));
		return make_json_response(202, json_stringify(resp));
	}
	return make_error_response(405, "method not allowed");
}

} /* namespace cinder::scope::router_detail */
