/*
 * Cinder Scope: engine/scope_router.cpp
 *
 * Zero-socket HTTP/REST router for /scope/api/... endpoints.
 * Produces pure ScopeHttpResponse payloads; socket I/O, loopback/CORS guards,
 * and /scope/api/live SSE upgrades remain in engine/scope_server.cpp.
 */
#include "scope/scope_router.h"

#include "runtime/scheduler/scheduler.h"
#include "scope/scope_jobs.h"
#include "scope/store/scope_steer.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <utility>

namespace cinder::scope
{

namespace
{

namespace fs = std::filesystem;

int hex_val(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return 10 + (c - 'a');
	if (c >= 'A' && c <= 'F')
		return 10 + (c - 'A');
	return -1;
}

std::string url_decode(std::string_view sv, bool plus_as_space = true)
{
	std::string out;
	out.reserve(sv.size());
	for (size_t i = 0u; i < sv.size(); ++i) {
		char c = sv[i];
		if (plus_as_space && c == '+') {
			out.push_back(' ');
		} else if (c == '%' && i + 2u < sv.size()) {
			int hi = hex_val(sv[i + 1u]);
			int lo = hex_val(sv[i + 2u]);
			if (hi >= 0 && lo >= 0) {
				out.push_back(static_cast<char>((hi << 4) | lo));
				i += 2u;
			} else {
				out.push_back(c);
			}
		} else {
			out.push_back(c);
		}
	}
	return out;
}

std::string make_detail_json(std::string_view detail)
{
	JsonValue obj = JsonValue::make_object();
	obj["detail"] = JsonValue(std::string(detail));
	return json_stringify(obj);
}

ScopeHttpResponse make_json_response(int status, std::string body)
{
	ScopeHttpResponse resp;
	resp.status = status;
	resp.content_type = "application/json";
	resp.body = std::move(body);
	resp.handled = true;
	return resp;
}

ScopeHttpResponse make_error_response(int status, std::string_view detail)
{
	return make_json_response(status, make_detail_json(detail));
}

ScopeHttpResponse make_job_errno_response(int rc, const std::string &err, const char *fallback)
{
	const std::string msg =
		err.empty() ? std::string(fallback ? fallback : "scope job error") : err;
	if (rc == -EINVAL)
		return make_error_response(400, msg);
	if (rc == -ENOENT)
		return make_error_response(404, msg);
	if (rc == -EEXIST)
		return make_error_response(409, msg);
	if (rc == -ENODEV)
		return make_error_response(503, msg);
	return make_error_response(500, msg);
}

bool parse_nonneg_u32(std::string_view sv, uint32_t &out)
{
	if (sv.empty())
		return false;
	uint64_t acc = 0u;
	for (unsigned char c : sv) {
		if (c < '0' || c > '9')
			return false;
		acc = acc * 10u + static_cast<uint64_t>(c - '0');
		if (acc > 0xFFFFFFFFull)
			return false;
	}
	out = static_cast<uint32_t>(acc);
	return true;
}

bool parse_clamped_i64(std::string_view sv, int64_t lo, int64_t hi, int64_t &out)
{
	if (sv.empty())
		return false;
	std::string tmp(sv);
	char *endp = nullptr;
	errno = 0;
	long long val = std::strtoll(tmp.c_str(), &endp, 10);
	if (endp == tmp.c_str() || *endp != '\0')
		return false;
	if (errno == ERANGE)
		val = (tmp[0] == '-') ? lo : hi;
	if (val < lo)
		val = lo;
	if (val > hi)
		val = hi;
	out = static_cast<int64_t>(val);
	return true;
}

bool parse_trace_routing_id(std::string_view path, std::string &raw_id_out)
{
	static constexpr std::string_view kPrefix = "/scope/api/traces/";
	static constexpr std::string_view kSuffix = "/routing";
	if (path.size() <= kPrefix.size() + kSuffix.size())
		return false;
	if (path.compare(0u, kPrefix.size(), kPrefix) != 0)
		return false;
	if (path.compare(path.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0)
		return false;
	std::string_view mid(path.data() + kPrefix.size(),
	                     path.size() - kPrefix.size() - kSuffix.size());
	if (mid.empty() || mid.find('/') != std::string_view::npos)
		return false;
	raw_id_out.assign(mid);
	return true;
}

bool match_job_action_path(std::string_view path, std::string_view suffix, std::string &job_id_out,
                           bool &bad_id_out)
{
	static constexpr std::string_view kPrefix = "/scope/api/jobs/";
	bad_id_out = false;
	if (path.size() < kPrefix.size() + suffix.size())
		return false;
	if (path.compare(0u, kPrefix.size(), kPrefix) != 0)
		return false;
	if (path.compare(path.size() - suffix.size(), suffix.size(), suffix) != 0)
		return false;
	std::string_view mid(path.data() + kPrefix.size(),
	                     path.size() - kPrefix.size() - suffix.size());
	if (mid.empty() || mid.find('/') != std::string_view::npos) {
		bad_id_out = true;
		return true;
	}
	std::string decoded = url_decode(mid, false);
	if (decoded.empty() || decoded == "." || decoded == ".." ||
	    decoded.find('/') != std::string::npos || decoded.find('\0') != std::string::npos) {
		bad_id_out = true;
		return true;
	}
	job_id_out = std::move(decoded);
	return true;
}

bool parse_opt_string_field(const JsonValue &obj, const char *key, std::string &out,
                            std::string &err_out)
{
	const JsonValue *v = obj.find(key);
	if (!v || v->is_null())
		return true;
	if (!v->is_string()) {
		err_out = std::string("'") + key + "' must be a string";
		return false;
	}
	out = v->as_string();
	return true;
}

bool parse_opt_u32_field(const JsonValue &obj, const char *key, bool positive_only, uint32_t &out,
                         std::string &err_out)
{
	const JsonValue *v = obj.find(key);
	if (!v || v->is_null())
		return true;
	if (!v->is_int()) {
		err_out = std::string("'") + key + "' must be an integer";
		return false;
	}
	const int64_t val = v->as_int();
	const int64_t min_val = positive_only ? 1 : 0;
	if (val < min_val || val > 0xFFFFFFFFll) {
		err_out = std::string("'") + key +
		          (positive_only ? "' must be a positive 32-bit integer"
		                         : "' must be a non-negative 32-bit integer");
		return false;
	}
	out = static_cast<uint32_t>(val);
	return true;
}

bool parse_opt_origin_field(const JsonValue &obj, std::string &out, std::string &err_out)
{
	const JsonValue *v = obj.find("origin");
	if (!v || v->is_null())
		return true;
	if (!v->is_string()) {
		err_out = "'origin' must be a string";
		return false;
	}
	const std::string &s = v->as_string();
	if (s != "pi" && s != "cli") {
		err_out = "'origin' must be \"pi\" or \"cli\"";
		return false;
	}
	out = s;
	return true;
}

bool is_safe_lens_name(const std::string &name)
{
	if (name.empty() || name == "." || name == "..")
		return false;
	for (char c : name) {
		if (c == '/' || c == '\\' || c == '\0')
			return false;
	}
	return true;
}

ScopeRouterBoundState get_bound(const ScopeRouterDeps &deps)
{
	return deps.snapshot_bound ? deps.snapshot_bound() : deps.bound;
}

template <typename Fn> ScopeHttpResponse with_locked_bound(const ScopeRouterDeps &deps, Fn &&fn)
{
	ScopeHttpResponse resp;
	if (deps.with_config_lock) {
		deps.with_config_lock([&](const ScopeRouterBoundState &b) { resp = fn(b); });
	} else {
		resp = fn(deps.bound);
	}
	return resp;
}

bool resolve_model_target(const std::string &req_model, const ScopeRouterBoundState &bound,
                          const ScopeStatusSnapshot &snap, std::string &target_out,
                          ScopeModelRecord &mrec_out, ScopeHttpResponse &err_resp)
{
	target_out = req_model.empty()
	                     ? (!bound.model_name.empty() ? bound.model_name : snap.model_name)
	                     : req_model;
	if (target_out.empty()) {
		err_resp = make_error_response(404, "no model bound");
		return false;
	}
	if (!bound.store || !bound.store->is_open()) {
		err_resp = make_error_response(503, "scope store unavailable");
		return false;
	}
	if (bound.store->get_model(target_out, mrec_out) != 0) {
		err_resp = make_error_response(404, "unknown model: " + target_out);
		return false;
	}
	return true;
}

ScopeHttpResponse handle_status(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "GET")
		return make_error_response(405, "method not allowed");

	const ScopeRouterBoundState b = get_bound(deps);
	bool can_edit_at = deps.can_edit_at;
	if (b.engine) {
		auto active_jl = b.engine->active_jlens();
		can_edit_at = (active_jl && active_jl->loaded() && active_jl->has_edit_band);
	}

	JsonValue root = JsonValue::make_object();
	root["engine"] = JsonValue(std::string("cinder"));
	root["version"] = JsonValue(deps.status.version);
	JsonValue caps = JsonValue::make_array();
	if (b.has_ple)
		caps.push_back(JsonValue(std::string("lookup")));
	if (can_edit_at)
		caps.push_back(JsonValue(std::string("edit_at")));
	root["caps"] = std::move(caps);
	root["active"] = JsonValue(static_cast<int64_t>(deps.status.active_requests));
	JsonValue models = JsonValue::make_array();
	JsonValue chat = JsonValue::make_object();
	if (!deps.status.model_name.empty()) {
		JsonValue m = JsonValue::make_object();
		m["name"] = JsonValue(deps.status.model_name);
		models.push_back(std::move(m));

		JsonValue c = JsonValue::make_object();
		c["reasoning"] = JsonValue(deps.status.reasoning);
		c["thinking_format"] = deps.status.thinking_format.empty()
		                               ? JsonValue(nullptr)
		                               : JsonValue(deps.status.thinking_format);
		c["tested"] = JsonValue(true);
		c["edit"] = JsonValue(can_edit_at);
		chat[deps.status.model_name] = std::move(c);
	}
	root["models"] = std::move(models);
	root["chat"] = std::move(chat);
	return make_json_response(200, json_stringify(root));
}

ScopeHttpResponse handle_lens(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "GET")
		return make_error_response(405, "method not allowed");

	const auto params = parse_query_params(req.query);
	const std::string req_model = params.count("model") ? params.at("model") : "";
	const ScopeRouterBoundState bound = get_bound(deps);
	std::string target_model;
	ScopeModelRecord mrec;
	ScopeHttpResponse err_resp;
	if (!resolve_model_target(req_model, bound, deps.status, target_model, mrec, err_resp))
		return err_resp;

	const bool is_served = (target_model == bound.model_name && bound.engine != nullptr);
	const uint32_t m_n_layers = is_served ? bound.n_layers : mrec.n_layers;
	const uint32_t m_d_model = is_served ? bound.d_model : mrec.d_model;
	const std::string active_lens =
		is_served ? bound.active_lens_name
			  : (mrec.active_lens.empty() ? std::string("logit") : mrec.active_lens);

	const auto cands = bound.store->list_lenses(target_model, m_n_layers, m_d_model);
	const std::string lenses_dir = bound.store->lenses_dir_for_model(target_model);

	const LensCandidateInfo *active_cand = nullptr;
	if (active_lens != "logit") {
		for (const auto &c : cands) {
			if (c.name == active_lens) {
				active_cand = &c;
				break;
			}
		}
	}

	JsonValue cand_arr = JsonValue::make_array();
	for (const auto &c : cands) {
		JsonValue entry = JsonValue::make_object();
		entry["name"] = JsonValue(c.name);
		entry["in_use"] = JsonValue(c.name == active_lens);
		entry["why"] = JsonValue(c.source.empty() ? std::string("jlens") : c.source);
		entry["n_prompts"] = JsonValue(static_cast<int64_t>(c.n_prompts));
		entry["hit10"] = (c.hit10 >= 0.0f) ? JsonValue(static_cast<double>(c.hit10))
		                                   : JsonValue(nullptr);
		entry["logit"] = JsonValue(false);
		cand_arr.push_back(std::move(entry));
	}
	if (!cands.empty()) {
		JsonValue logit_entry = JsonValue::make_object();
		logit_entry["name"] = JsonValue(std::string("logit"));
		logit_entry["in_use"] = JsonValue(active_lens == "logit");
		logit_entry["why"] = JsonValue(std::string("raw logit lens"));
		logit_entry["n_prompts"] = JsonValue(static_cast<int64_t>(0));
		logit_entry["hit10"] = JsonValue(nullptr);
		logit_entry["logit"] = JsonValue(true);
		cand_arr.push_back(std::move(logit_entry));
	}

	JsonValue root = JsonValue::make_object();
	root["model"] = JsonValue(target_model);
	root["installed"] = JsonValue(active_cand != nullptr);
	root["path"] = active_cand ? JsonValue(active_cand->dir) : JsonValue(nullptr);
	root["lenses_dir"] = lenses_dir.empty() ? JsonValue(nullptr) : JsonValue(lenses_dir);
	root["source"] = (active_cand && !active_cand->source.empty())
	                         ? JsonValue(active_cand->source)
	                         : JsonValue(nullptr);
	root["hf_model"] = (active_cand && !active_cand->hf_model.empty())
	                           ? JsonValue(active_cand->hf_model)
	                           : JsonValue(nullptr);
	root["n_prompts"] = active_cand ? JsonValue(static_cast<int64_t>(active_cand->n_prompts))
	                                : JsonValue(static_cast<int64_t>(0));
	root["layers"] = active_cand ? JsonValue(static_cast<int64_t>(active_cand->fitted_layers))
	                             : JsonValue(static_cast<int64_t>(0));
	root["candidates"] = std::move(cand_arr);
	return make_json_response(200, json_stringify(root));
}

ScopeHttpResponse handle_lens_layers(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "GET" && req.method != "POST")
		return make_error_response(405, "method not allowed");

	std::string req_model;
	int32_t requested_step = 0;
	const bool is_post = (req.method == "POST");

	if (is_post) {
		JsonValue jbody;
		if (json_parse(req.body, jbody) != 0 || !jbody.is_object())
			return make_error_response(400, "invalid JSON body");
		if (const JsonValue *mv = jbody.find("model")) {
			if (!mv->is_string())
				return make_error_response(400, "'model' must be a string");
			req_model = mv->as_string();
		}
		const JsonValue *sv = jbody.find("step");
		if (!sv || !sv->is_int())
			return make_error_response(400, "'step' must be an integer");
		const int64_t step64 = sv->as_int();
		if (step64 < -1 || step64 > 1000000)
			return make_error_response(400, "'step' out of range");
		requested_step = static_cast<int32_t>(step64);
	} else {
		const auto params = parse_query_params(req.query);
		if (params.count("model"))
			req_model = params.at("model");
	}

	std::string target_model;
	ScopeModelRecord mrec;
	bool is_served = false;
	uint32_t m_n_layers = 0u;
	uint32_t m_d_model = 0u;
	std::vector<LensStepSpec> steps;
	std::string active_lens;
	int32_t at_step = 0;
	std::shared_ptr<ScopeStore> store;
	DualGpuEngine *engine = nullptr;

	if (is_post) {
		ScopeHttpResponse lock_err;
		bool ok = true;
		(void)with_locked_bound(
			deps, [&](const ScopeRouterBoundState &b) -> ScopeHttpResponse {
				if (!b.store || !b.store->is_open()) {
					ok = false;
					lock_err =
						make_error_response(503, "scope store unavailable");
					return lock_err;
				}
				if (!resolve_model_target(req_model, b, deps.status, target_model,
			                                  mrec, lock_err)) {
					ok = false;
					return lock_err;
				}
				is_served = (target_model == b.model_name && b.engine != nullptr);
				m_n_layers = is_served ? b.n_layers : mrec.n_layers;
				m_d_model = is_served ? b.d_model : mrec.d_model;
				steps = is_served ? b.lens_steps : build_lens_steps(m_n_layers);
				const int32_t max_step = static_cast<int32_t>(steps.size()) - 1;
				active_lens =
					is_served ? b.active_lens_name
						  : (mrec.active_lens.empty() ? std::string("logit")
			                                                      : mrec.active_lens);
				if (requested_step < -1 || requested_step > max_step) {
					ok = false;
					lock_err = make_error_response(400, "'step' out of range");
					return lock_err;
				}
				if (b.store->set_active_lens(target_model, active_lens,
			                                     requested_step) != 0) {
					ok = false;
					lock_err = make_error_response(
						500, "failed to persist lens step");
					return lock_err;
				}
				if (is_served && deps.on_active_lens_step_changed)
					deps.on_active_lens_step_changed(target_model,
				                                         requested_step);
				at_step = requested_step;
				store = b.store;
				engine = b.engine;
				return ScopeHttpResponse{};
			});
		if (!ok)
			return lock_err;
	} else {
		const ScopeRouterBoundState b = get_bound(deps);
		ScopeHttpResponse err_resp;
		if (!resolve_model_target(req_model, b, deps.status, target_model, mrec, err_resp))
			return err_resp;
		is_served = (target_model == b.model_name && b.engine != nullptr);
		m_n_layers = is_served ? b.n_layers : mrec.n_layers;
		m_d_model = is_served ? b.d_model : mrec.d_model;
		steps = is_served ? b.lens_steps : build_lens_steps(m_n_layers);
		const int32_t max_step = static_cast<int32_t>(steps.size()) - 1;
		active_lens = is_served ? b.active_lens_name
		                        : (mrec.active_lens.empty() ? std::string("logit")
		                                                    : mrec.active_lens);
		at_step = is_served ? b.active_lens_step : mrec.active_lens_step;
		if (steps.empty())
			at_step = -1;
		else
			at_step = std::clamp(at_step, -1, max_step);
		store = b.store;
		engine = b.engine;
	}

	store->flush();
	const auto timings = store->recent_lens_timings(target_model, 10u);
	std::unordered_map<int32_t, LensStepTiming> timing_by_step;
	for (const auto &t : timings)
		timing_by_step[t.step] = t;

	JsonValue steps_arr = JsonValue::make_array();
	for (size_t idx = 0u; idx < steps.size(); ++idx) {
		const auto &sp = steps[idx];
		JsonValue so = JsonValue::make_object();
		so["name"] = JsonValue(sp.name);
		so["n"] = JsonValue(static_cast<int64_t>(sp.n));
		JsonValue larr = JsonValue::make_array();
		for (uint32_t l : sp.layers)
			larr.push_back(JsonValue(static_cast<int64_t>(l)));
		so["layers"] = std::move(larr);
		auto tit = timing_by_step.find(static_cast<int32_t>(idx));
		if (tit != timing_by_step.end() && tit->second.replies > 0u) {
			so["tps"] = JsonValue(tit->second.tps);
			so["replies"] = JsonValue(static_cast<int64_t>(tit->second.replies));
		} else {
			so["tps"] = JsonValue(nullptr);
			so["replies"] = JsonValue(static_cast<int64_t>(0));
		}
		steps_arr.push_back(std::move(so));
	}

	JsonValue root = JsonValue::make_object();
	root["model"] = JsonValue(target_model);
	root["at"] = JsonValue(static_cast<int64_t>(at_step));
	root["steps"] = std::move(steps_arr);

	bool has_band = false;
	uint32_t band_lo = 0u;
	uint32_t band_hi = 0u;
	if (is_served && engine) {
		auto jl = engine->active_jlens();
		if (jl && jl->has_edit_band) {
			has_band = true;
			band_lo = jl->edit_band_lo;
			band_hi = jl->edit_band_hi;
		}
	} else if (active_lens != "logit") {
		const auto cands = store->list_lenses(target_model, m_n_layers, m_d_model);
		for (const auto &c : cands) {
			if (c.name == active_lens && c.has_edit_band) {
				has_band = true;
				band_lo = c.edit_band_lo;
				band_hi = c.edit_band_hi;
				break;
			}
		}
	}
	if (has_band) {
		JsonValue eb = JsonValue::make_array();
		eb.push_back(JsonValue(static_cast<int64_t>(band_lo)));
		eb.push_back(JsonValue(static_cast<int64_t>(band_hi)));
		root["edit_band"] = std::move(eb);
	}

	return make_json_response(200, json_stringify(root));
}

ScopeHttpResponse handle_lens_use(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "POST")
		return make_error_response(405, "method not allowed");

	JsonValue jbody;
	if (json_parse(req.body, jbody) != 0 || !jbody.is_object())
		return make_error_response(400, "invalid JSON body");

	std::string req_model;
	if (const JsonValue *mv = jbody.find("model")) {
		if (!mv->is_string())
			return make_error_response(400, "'model' must be a string");
		req_model = mv->as_string();
	}
	const JsonValue *nv = jbody.find("name");
	if (!nv || !nv->is_string() || nv->as_string().empty())
		return make_error_response(400, "missing lens 'name'");
	const std::string lens_req = nv->as_string();

	return with_locked_bound(
		deps, [&](const ScopeRouterBoundState &bound) -> ScopeHttpResponse {
			if (!bound.store || !bound.store->is_open())
				return make_error_response(503, "scope store unavailable");

			std::string target_model;
			ScopeModelRecord mrec;
			ScopeHttpResponse err_resp;
			if (!resolve_model_target(req_model, bound, deps.status, target_model, mrec,
		                                  err_resp))
				return err_resp;

			const bool is_served =
				(target_model == bound.model_name && bound.engine != nullptr);
			const uint32_t m_n_layers = is_served ? bound.n_layers : mrec.n_layers;
			const uint32_t m_d_model = is_served ? bound.d_model : mrec.d_model;
			const std::string was_lens =
				is_served ? bound.active_lens_name
					  : (mrec.active_lens.empty() ? std::string("logit")
		                                                      : mrec.active_lens);
			const int32_t cur_step =
				is_served ? bound.active_lens_step : mrec.active_lens_step;

			std::shared_ptr<LoadedJlens> new_jlens;
			std::string chosen_name;

			if (lens_req == "logit") {
				chosen_name = "logit";
			} else if (lens_req == "jlens") {
				const auto cands = bound.store->list_lenses(target_model,
			                                                    m_n_layers, m_d_model);
				if (cands.empty())
					return make_error_response(404,
				                                   "no valid J-lens installed");
				auto jl = std::make_shared<LoadedJlens>();
				std::string jerr;
				if (jl->load_from_dir(cands.front().dir, m_n_layers, m_d_model,
			                              &jerr) != 0)
					return make_error_response(
						400, jerr.empty() ? "invalid J-lens" : jerr);
				chosen_name = jl->name.empty() ? cands.front().name : jl->name;
				new_jlens = std::move(jl);
			} else {
				if (!is_safe_lens_name(lens_req))
					return make_error_response(400, "invalid lens name");
				const std::string lenses_dir =
					bound.store->lenses_dir_for_model(target_model);
				const auto raw_cands =
					bound.store->list_lenses(target_model, 0u, 0u);
				std::string cand_dir;
				for (const auto &c : raw_cands) {
					const std::string base =
						fs::path(c.dir).filename().string();
					if (c.name == lens_req || base == lens_req) {
						cand_dir = c.dir;
						break;
					}
				}
				if (cand_dir.empty() && !lenses_dir.empty()) {
					std::error_code ec;
					const fs::path direct = fs::path(lenses_dir) / lens_req;
					if (fs::exists(direct, ec) && fs::is_directory(direct, ec))
						cand_dir = direct.string();
				}
				if (cand_dir.empty())
					return make_error_response(404,
				                                   "unknown lens: " + lens_req);
				auto jl = std::make_shared<LoadedJlens>();
				std::string jerr;
				if (jl->load_from_dir(cand_dir, m_n_layers, m_d_model, &jerr) != 0)
					return make_error_response(
						400, jerr.empty() ? "invalid J-lens" : jerr);
				chosen_name = jl->name.empty() ? lens_req : jl->name;
				new_jlens = std::move(jl);
			}

			if (bound.store->set_active_lens(target_model, chosen_name, cur_step) != 0)
				return make_error_response(500, "failed to persist active lens");

			if (is_served) {
				bound.engine->set_active_jlens(new_jlens);
				if (deps.on_active_lens_changed)
					deps.on_active_lens_changed(target_model, chosen_name);
			}

			JsonValue root = JsonValue::make_object();
			root["model"] = JsonValue(target_model);
			root["lens"] = JsonValue(chosen_name);
			root["was"] = JsonValue(was_lens);
			root["live"] = is_served ? JsonValue(chosen_name) : JsonValue(nullptr);
			return make_json_response(200, json_stringify(root));
		});
}

ScopeHttpResponse handle_trace_routing(const ScopeHttpRequest &req, const ScopeRouterDeps &deps,
                                       const std::string &raw_trace_id)
{
	if (req.method != "GET")
		return make_error_response(405, "method not allowed");

	const ScopeRouterBoundState bound = get_bound(deps);
	if (!bound.store || !bound.store->is_open())
		return make_error_response(503, "scope store unavailable");

	const std::string trace_id = url_decode(raw_trace_id, false);
	const auto params = parse_query_params(req.query);
	uint32_t last_n = 512u;
	if (auto it = params.find("last"); it != params.end()) {
		int64_t parsed = 0;
		if (!parse_clamped_i64(it->second, 1, 16384, parsed))
			return make_error_response(400, "invalid 'last' parameter");
		last_n = static_cast<uint32_t>(parsed);
	}

	bound.store->flush();
	ScopeTraceRecord rec;
	const int grc = bound.store->get_trace(trace_id, rec);
	if (grc == -ENOENT)
		return make_error_response(404, "trace not found");
	if (grc != 0)
		return make_error_response(500, "failed to load trace");

	if (rec.n_moe_layers == 0u || rec.expert_k == 0u || rec.reply_count == 0u) {
		JsonValue root = JsonValue::make_object();
		root["start"] = JsonValue(static_cast<int64_t>(0));
		root["n"] = JsonValue(static_cast<int64_t>(0));
		root["L"] = JsonValue(static_cast<int64_t>(0));
		root["k"] = JsonValue(static_cast<int64_t>(0));
		root["ids"] = JsonValue(std::string());
		root["w"] = JsonValue(std::string());
		return make_json_response(200, json_stringify(root));
	}

	TraceRoutingSlice slice;
	const int rrc = bound.store->read_trace_routing(trace_id, last_n, slice);
	if (rrc == -ENOENT)
		return make_error_response(404, "trace routing not found");
	if (rrc != 0)
		return make_error_response(500, "failed to read trace routing");

	std::vector<uint8_t> le_ids(slice.ids.size() * 2u);
	for (size_t i = 0u; i < slice.ids.size(); ++i) {
		le_ids[2u * i] = static_cast<uint8_t>(slice.ids[i] & 0xFFu);
		le_ids[2u * i + 1u] = static_cast<uint8_t>((slice.ids[i] >> 8) & 0xFFu);
	}
	JsonValue root = JsonValue::make_object();
	root["start"] = JsonValue(static_cast<int64_t>(slice.start));
	root["n"] = JsonValue(static_cast<int64_t>(slice.n));
	root["L"] = JsonValue(static_cast<int64_t>(slice.L));
	root["k"] = JsonValue(static_cast<int64_t>(slice.k));
	root["ids"] = JsonValue(base64_encode(le_ids.data(), le_ids.size()));
	root["w"] = JsonValue(base64_encode(slice.shares.data(), slice.shares.size()));
	return make_json_response(200, json_stringify(root));
}

ScopeHttpResponse handle_experts_grid(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "GET")
		return make_error_response(405, "method not allowed");

	const auto params = parse_query_params(req.query);
	uint32_t layer = 0u;
	if (auto it = params.find("layer");
	    it == params.end() || !parse_nonneg_u32(it->second, layer))
		return make_error_response(400, "'layer' must be a non-negative integer");

	const std::string req_model = params.count("model") ? params.at("model") : "";
	const ScopeRouterBoundState bound = get_bound(deps);
	std::string target_model;
	ScopeModelRecord mrec;
	ScopeHttpResponse err_resp;
	if (!resolve_model_target(req_model, bound, deps.status, target_model, mrec, err_resp))
		return err_resp;

	const bool is_served = (target_model == bound.model_name && bound.engine != nullptr);
	const uint32_t n_experts = is_served ? bound.n_experts : mrec.n_experts;
	const uint32_t n_layers =
		(is_served && bound.n_moe_layers > 0u) ? bound.n_moe_layers : mrec.n_layers;

	if (n_experts == 0u) {
		JsonValue root = JsonValue::make_object();
		root["cols"] = JsonValue(static_cast<int64_t>(32));
		root["rows"] = JsonValue(nullptr);
		root["pos"] = JsonValue(nullptr);
		root["num_experts"] = JsonValue(nullptr);
		root["n_layers"] = JsonValue(nullptr);
		root["sample_tokens"] = JsonValue(static_cast<int64_t>(0));
		return make_json_response(200, json_stringify(root));
	}

	if (n_layers > 0u && layer >= n_layers)
		return make_error_response(400, "'layer' out of range");

	bound.store->flush();
	ExpertGridResult grid;
	if (bound.store->get_expert_grid(target_model, layer, n_experts, n_layers, grid) != 0)
		return make_error_response(500, "failed to query expert grid");

	JsonValue pos_val(nullptr);
	if (grid.sample_tokens > 0u && !grid.pos.empty()) {
		JsonValue pos_arr = JsonValue::make_array();
		pos_arr.as_array().reserve(grid.pos.size());
		for (uint32_t p : grid.pos)
			pos_arr.push_back(JsonValue(static_cast<int64_t>(p)));
		pos_val = std::move(pos_arr);
	}

	JsonValue root = JsonValue::make_object();
	root["cols"] = JsonValue(static_cast<int64_t>(grid.cols));
	root["rows"] = JsonValue(static_cast<int64_t>(grid.rows));
	root["pos"] = std::move(pos_val);
	root["num_experts"] = JsonValue(static_cast<int64_t>(grid.num_experts));
	root["n_layers"] = JsonValue(static_cast<int64_t>(grid.n_layers));
	root["sample_tokens"] = JsonValue(static_cast<int64_t>(grid.sample_tokens));
	return make_json_response(200, json_stringify(root));
}

std::function<std::string(int32_t)> make_token_decoder(const ScopeRouterBoundState &bound,
                                                       const std::string &target_model)
{
	if (bound.engine && bound.store->resolve_canonical_checkpoint(target_model) ==
	                            bound.store->resolve_canonical_checkpoint(bound.model_name)) {
		DualGpuEngine *eng = bound.engine;
		return [eng](int32_t tid) { return eng->tokenizer().decode_token(tid); };
	}
	return {};
}

ScopeHttpResponse handle_experts_specialists(const ScopeHttpRequest &req,
                                             const ScopeRouterDeps &deps)
{
	if (req.method != "GET")
		return make_error_response(405, "method not allowed");

	const auto params = parse_query_params(req.query);
	uint32_t layer = 0u;
	if (auto it = params.find("layer");
	    it == params.end() || !parse_nonneg_u32(it->second, layer))
		return make_error_response(400, "'layer' must be a non-negative integer");

	const std::string req_model = params.count("model") ? params.at("model") : "";
	const std::string client_id = params.count("client") ? params.at("client") : "";
	const ScopeRouterBoundState bound = get_bound(deps);
	std::string target_model;
	ScopeModelRecord mrec;
	ScopeHttpResponse err_resp;
	if (!resolve_model_target(req_model, bound, deps.status, target_model, mrec, err_resp))
		return err_resp;

	const bool is_served = (target_model == bound.model_name && bound.engine != nullptr);
	const uint32_t n_layers =
		(is_served && bound.n_moe_layers > 0u) ? bound.n_moe_layers : mrec.n_layers;
	if (n_layers > 0u && layer >= n_layers)
		return make_error_response(400, "'layer' out of range");

	auto decode_fn = make_token_decoder(bound, target_model);
	bound.store->flush();
	ExpertSpecialistsResult res;
	if (bound.store->query_expert_specialists(target_model, client_id, layer, decode_fn, res) !=
	    0)
		return make_error_response(500, "failed to query specialists");

	JsonValue exps_arr = JsonValue::make_array();
	for (const auto &e : res.experts) {
		JsonValue item = JsonValue::make_object();
		item["e"] = JsonValue(static_cast<int64_t>(e.e));
		JsonValue top = JsonValue::make_array();
		for (const auto &tok_s : e.top)
			top.push_back(JsonValue(tok_s));
		item["top"] = std::move(top);
		exps_arr.push_back(std::move(item));
	}

	JsonValue root = JsonValue::make_object();
	root["against"] = res.against.empty() ? JsonValue(nullptr) : JsonValue(res.against);
	root["experts"] = std::move(exps_arr);
	return make_json_response(200, json_stringify(root));
}

ScopeHttpResponse handle_experts_expert(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "GET")
		return make_error_response(405, "method not allowed");

	const auto params = parse_query_params(req.query);
	uint32_t layer = 0u;
	if (auto it = params.find("layer");
	    it == params.end() || !parse_nonneg_u32(it->second, layer))
		return make_error_response(400, "'layer' must be a non-negative integer");

	uint32_t expert_id = 0u;
	auto eit = params.find("e");
	if (eit == params.end())
		eit = params.find("expert");
	if (eit == params.end() || !parse_nonneg_u32(eit->second, expert_id))
		return make_error_response(400, "'e' must be a non-negative integer");

	const std::string req_model = params.count("model") ? params.at("model") : "";
	const std::string client_id = params.count("client") ? params.at("client") : "";
	const ScopeRouterBoundState bound = get_bound(deps);
	std::string target_model;
	ScopeModelRecord mrec;
	ScopeHttpResponse err_resp;
	if (!resolve_model_target(req_model, bound, deps.status, target_model, mrec, err_resp))
		return err_resp;

	const bool is_served = (target_model == bound.model_name && bound.engine != nullptr);
	const uint32_t n_experts = is_served ? bound.n_experts : mrec.n_experts;
	const uint32_t n_layers =
		(is_served && bound.n_moe_layers > 0u) ? bound.n_moe_layers : mrec.n_layers;
	if (n_layers > 0u && layer >= n_layers)
		return make_error_response(400, "'layer' out of range");
	if (n_experts > 0u && expert_id >= n_experts)
		return make_error_response(400, "'e' out of range");

	auto decode_fn = make_token_decoder(bound, target_model);
	bound.store->flush();
	ExpertDetailResult res;
	if (bound.store->query_expert_detail(target_model, client_id, layer, expert_id, decode_fn,
	                                     res) != 0)
		return make_error_response(500, "failed to query expert detail");

	JsonValue top_arr = JsonValue::make_array();
	for (const auto &tt : res.top) {
		JsonValue row = JsonValue::make_array();
		row.push_back(JsonValue(tt.text));
		row.push_back(JsonValue(tt.lift));
		row.push_back(JsonValue(static_cast<int64_t>(tt.count)));
		top_arr.push_back(std::move(row));
	}

	JsonValue ov_arr = JsonValue::make_array();
	for (const auto &ov : res.overlaps) {
		JsonValue item = JsonValue::make_object();
		item["e"] = JsonValue(static_cast<int64_t>(ov.e));
		item["lift"] = JsonValue(ov.lift);
		item["co"] = JsonValue(static_cast<int64_t>(ov.co));
		JsonValue ov_top = JsonValue::make_array();
		for (const auto &s : ov.top)
			ov_top.push_back(JsonValue(s));
		item["top"] = std::move(ov_top);
		ov_arr.push_back(std::move(item));
	}

	JsonValue root = JsonValue::make_object();
	root["tokens"] = JsonValue(static_cast<int64_t>(res.tokens));
	root["against"] = res.against.empty() ? JsonValue(nullptr) : JsonValue(res.against);
	root["ranked"] = JsonValue(static_cast<int64_t>(res.ranked));
	root["e"] = JsonValue(static_cast<int64_t>(res.e));
	root["n"] = JsonValue(static_cast<int64_t>(res.n));
	root["share"] = JsonValue(res.share);
	root["rank"] =
		(res.rank >= 1) ? JsonValue(static_cast<int64_t>(res.rank)) : JsonValue(nullptr);
	root["top"] = std::move(top_arr);
	root["overlaps"] = std::move(ov_arr);
	return make_json_response(200, json_stringify(root));
}

ScopeHttpResponse handle_model_link(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method == "GET") {
		const auto params = parse_query_params(req.query);
		const std::string req_model = params.count("model") ? params.at("model") : "";
		const ScopeRouterBoundState bound = get_bound(deps);
		std::string target_model;
		ScopeModelRecord self;
		ScopeHttpResponse err_resp;
		if (!resolve_model_target(req_model, bound, deps.status, target_model, self,
		                          err_resp))
			return err_resp;

		const std::string own_ckpt =
			self.checkpoint_id.empty() ? self.model_id : self.checkpoint_id;
		const bool linked = !self.linked_to.empty();
		const std::string checkpoint = linked ? self.linked_to : own_ckpt;
		const uint32_t self_concepts = bound.store->count_concepts(target_model);
		const uint32_t self_lenses = static_cast<uint32_t>(
			bound.store->list_lenses(target_model, self.n_layers, self.d_model).size());
		const bool has_own = !linked && (self_concepts > 0u || self_lenses > 0u);

		JsonValue shape = JsonValue::make_object();
		shape["n_layers"] = JsonValue(static_cast<int64_t>(self.n_layers));
		shape["width"] = JsonValue(static_cast<int64_t>(self.d_model));

		struct LinkCandRow {
			std::string name;
			uint32_t concepts = 0u;
			uint32_t lenses = 0u;
		};
		std::vector<LinkCandRow> filtered;
		for (const auto &c : bound.store->list_link_candidates(target_model)) {
			if (!c.linked_to.empty())
				continue;
			const uint32_t n_concepts = bound.store->count_concepts(c.model_id);
			const uint32_t n_lenses = static_cast<uint32_t>(
				bound.store->list_lenses(c.model_id, c.n_layers, c.d_model).size());
			if (n_concepts == 0u && n_lenses == 0u)
				continue;
			filtered.push_back(LinkCandRow{c.model_id, n_concepts, n_lenses});
		}
		std::sort(filtered.begin(), filtered.end(),
		          [](const LinkCandRow &a, const LinkCandRow &b) {
				  const uint32_t ta = a.concepts + a.lenses;
				  const uint32_t tb = b.concepts + b.lenses;
				  if (ta != tb)
					  return ta > tb;
				  if (a.concepts != b.concepts)
					  return a.concepts > b.concepts;
				  return a.name < b.name;
			  });

		JsonValue cand_arr = JsonValue::make_array();
		for (const auto &c : filtered) {
			JsonValue item = JsonValue::make_object();
			item["name"] = JsonValue(c.name);
			item["concepts"] = JsonValue(static_cast<int64_t>(c.concepts));
			item["lenses"] = JsonValue(static_cast<int64_t>(c.lenses));
			cand_arr.push_back(std::move(item));
		}

		JsonValue root = JsonValue::make_object();
		root["model"] = JsonValue(target_model);
		root["linked"] = JsonValue(linked);
		root["checkpoint"] = JsonValue(checkpoint);
		root["own"] = JsonValue(has_own);
		root["shape"] = std::move(shape);
		root["candidates"] = std::move(cand_arr);
		return make_json_response(200, json_stringify(root));
	}

	if (req.method == "POST") {
		JsonValue jbody;
		if (json_parse(req.body, jbody) != 0 || !jbody.is_object())
			return make_error_response(400, "invalid JSON body");

		std::string req_model;
		if (const JsonValue *mv = jbody.find("model")) {
			if (!mv->is_string())
				return make_error_response(400, "'model' must be a string");
			req_model = mv->as_string();
		}
		const JsonValue *cv = jbody.find("checkpoint");
		if (!cv || !cv->is_string())
			return make_error_response(400, "missing 'checkpoint' string");
		const std::string target_ckpt = cv->as_string();

		return with_locked_bound(
			deps, [&](const ScopeRouterBoundState &bound) -> ScopeHttpResponse {
				if (!bound.store || !bound.store->is_open())
					return make_error_response(503, "scope store unavailable");

				std::string target_model;
				ScopeModelRecord self;
				ScopeHttpResponse err_resp;
				if (!resolve_model_target(req_model, bound, deps.status,
			                                  target_model, self, err_resp))
					return err_resp;

				if (!target_ckpt.empty()) {
					if (!self.linked_to.empty())
						return make_error_response(
							409, "model is already linked to " +
								     self.linked_to);
					const uint32_t self_concepts =
						bound.store->count_concepts(target_model);
					const uint32_t self_lenses = static_cast<uint32_t>(
						bound.store
							->list_lenses(target_model, self.n_layers,
				                                      self.d_model)
							.size());
					if (self_concepts > 0u || self_lenses > 0u)
						return make_error_response(
							409, "model already has its own concepts "
							     "or lenses");
				}

				std::string link_err;
				const int lrc = bound.store->set_model_link(target_model,
			                                                    target_ckpt, &link_err);
				if (lrc == -ENOENT)
					return make_error_response(
						404, link_err.empty() ? "link target not found"
								      : link_err);
				if (lrc == -EINVAL)
					return make_error_response(
						400, link_err.empty() ? "invalid link target"
								      : link_err);
				if (lrc != 0)
					return make_error_response(
						500, link_err.empty() ? "failed to set model link"
								      : link_err);

				std::string reload_note;
				if (deps.reload_active_jlens)
					deps.reload_active_jlens(target_model, !target_ckpt.empty(),
				                                 &reload_note);

				ScopeModelRecord updated;
				(void)bound.store->get_model(target_model, updated);
				const std::string own_ckpt = updated.checkpoint_id.empty()
			                                             ? target_model
			                                             : updated.checkpoint_id;
				const std::string canon =
					updated.linked_to.empty() ? own_ckpt : updated.linked_to;
				const uint32_t n_concepts =
					bound.store->count_concepts(target_model);
				const uint32_t n_lenses = static_cast<uint32_t>(
					bound.store
						->list_lenses(target_model, updated.n_layers,
			                                      updated.d_model)
						.size());

				JsonValue root = JsonValue::make_object();
				root["model"] = JsonValue(target_model);
				root["checkpoint"] = JsonValue(canon);
				root["concepts"] = JsonValue(static_cast<int64_t>(n_concepts));
				root["lenses"] = JsonValue(static_cast<int64_t>(n_lenses));
				if (!reload_note.empty())
					root["note"] = JsonValue(reload_note);
				return make_json_response(200, json_stringify(root));
			});
	}

	return make_error_response(405, "method not allowed");
}

ScopeHttpResponse handle_concepts(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "GET")
		return make_error_response(405, "method not allowed");

	const auto params = parse_query_params(req.query);
	const std::string req_model = params.count("model") ? params.at("model") : "";
	const ScopeRouterBoundState bound = get_bound(deps);
	std::string target_model;
	ScopeModelRecord mrec;
	ScopeHttpResponse err_resp;
	if (!resolve_model_target(req_model, bound, deps.status, target_model, mrec, err_resp))
		return err_resp;

	bool missing_norms = false;
	auto summaries = bound.store->list_concepts(target_model, &missing_norms);
	return make_json_response(200, format_scope_concepts_json(target_model, mrec.steer_enabled,
	                                                          missing_norms, summaries));
}

ScopeHttpResponse handle_steering(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "GET")
		return make_error_response(405, "method not allowed");

	const auto params = parse_query_params(req.query);
	const std::string req_model = params.count("model")
	                                      ? params.at("model")
	                                      : (params.count("served") ? params.at("served") : "");
	const ScopeRouterBoundState bound = get_bound(deps);
	std::string target_model;
	ScopeModelRecord mrec;
	ScopeHttpResponse err_resp;
	if (!resolve_model_target(req_model, bound, deps.status, target_model, mrec, err_resp))
		return err_resp;

	const std::string canon = bound.store->resolve_canonical_checkpoint(target_model);
	auto summaries = bound.store->list_concepts(target_model);
	JsonValue arr = JsonValue::make_array();
	for (const auto &s : summaries) {
		JsonValue item = JsonValue::make_object();
		item["name"] = JsonValue(s.name);
		item["title"] = JsonValue(s.title);
		item["description"] = JsonValue(s.description);
		if (!s.error.empty())
			item["error"] = JsonValue(s.error);

		int64_t reader_layer = -1;
		if (!s.profile_json.empty()) {
			JsonValue pj;
			if (json_parse(s.profile_json, pj) == 0 && pj.is_object()) {
				if (const JsonValue *r = pj.find("reader"); r && r->is_object()) {
					const JsonValue *l = r->find("layer");
					if (!l || !l->is_number())
						l = r->find("best_layer");
					if (l && l->is_number())
						reader_layer = l->as_int();
				}
			}
		}

		bool chat_stale = false;
		JsonValue cal_obj;
		if (!s.calibration_json.empty() && json_parse(s.calibration_json, cal_obj) == 0 &&
		    cal_obj.is_object()) {
			if (const JsonValue *l = cal_obj.find("layer");
			    l && l->is_number() && reader_layer >= 0 && l->as_int() != reader_layer)
				chat_stale = true;
			JsonValue chat = JsonValue::make_object();
			if (const JsonValue *v = cal_obj.find("layer"))
				chat["layer"] = *v;
			if (const JsonValue *v = cal_obj.find("turns"))
				chat["turns"] = *v;
			if (const JsonValue *v = cal_obj.find("default_dose"))
				chat["default_dose"] = *v;
			else if (const JsonValue *v = cal_obj.find("dose"))
				chat["default_dose"] = *v;
			if (const JsonValue *v = cal_obj.find("good"))
				chat["good"] = *v;
			if (const JsonValue *v = cal_obj.find("plain"))
				chat["plain"] = *v;
			if (const JsonValue *v = cal_obj.find("strengths"))
				chat["strengths"] = *v;
			item["chat"] = std::move(chat);
		}
		item["chat_stale"] = JsonValue(chat_stale);
		arr.push_back(std::move(item));
	}

	JsonValue root = JsonValue::make_object();
	root["checkpoint"] = JsonValue(canon);
	root["concepts"] = std::move(arr);
	return make_json_response(200, json_stringify(root));
}

ScopeHttpResponse handle_steering_chats(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "GET")
		return make_error_response(405, "method not allowed");

	static constexpr size_t kPrefixLen = std::char_traits<char>::length("/scope/api/steering/");
	static constexpr size_t kSuffixLen = std::char_traits<char>::length("/chats");
	const std::string_view raw_name =
		req.path.substr(kPrefixLen, req.path.size() - kPrefixLen - kSuffixLen);
	const std::string cname = url_decode(raw_name, false);
	if (!is_valid_steer_name(cname))
		return make_error_response(400, "invalid concept name");

	const auto params = parse_query_params(req.query);
	const std::string req_model = params.count("model") ? params.at("model") : "";
	const ScopeRouterBoundState bound = get_bound(deps);
	std::string target_model;
	ScopeModelRecord mrec;
	ScopeHttpResponse err_resp;
	if (!resolve_model_target(req_model, bound, deps.status, target_model, mrec, err_resp))
		return err_resp;

	std::string chats_json;
	std::string cerr;
	if (bound.store->get_concept_chats_json(target_model, cname, chats_json, &cerr) != 0)
		return make_error_response(404, cerr.empty() ? "chats not found" : cerr);

	JsonValue parsed;
	if (json_parse(chats_json, parsed) != 0 || !parsed.is_object())
		return make_error_response(500, "corrupt chats.json");

	if (params.count("dose")) {
		if (const JsonValue *by_dose = parsed.find("by_dose");
		    by_dose && by_dose->is_object()) {
			if (const JsonValue *entry = by_dose->find(params.at("dose"));
			    entry && entry->is_object())
				return make_json_response(200, json_stringify(*entry));
		}
	}
	return make_json_response(200, json_stringify(parsed));
}

ScopeHttpResponse handle_steer(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "POST")
		return make_error_response(405, "method not allowed");

	JsonValue jbody;
	std::string jerr;
	if (json_parse(req.body, jbody, &jerr) != 0 || !jbody.is_object())
		return make_error_response(400, "invalid JSON body");

	const JsonValue *en = jbody.find("enabled");
	if (!en || !en->is_bool())
		return make_error_response(400, "boolean 'enabled' field is required");

	const JsonValue *mj = jbody.find("model");
	const std::string req_model = (mj && mj->is_string()) ? mj->as_string() : "";
	const bool enabled = en->as_bool();

	return with_locked_bound(
		deps, [&](const ScopeRouterBoundState &bound) -> ScopeHttpResponse {
			std::string target_model;
			ScopeModelRecord mrec;
			ScopeHttpResponse err_resp;
			if (!resolve_model_target(req_model, bound, deps.status, target_model, mrec,
		                                  err_resp))
				return err_resp;

			if (bound.store->set_steer_enabled(target_model, enabled) != 0)
				return make_error_response(500, "failed to persist steer_enabled");

			JsonValue root = JsonValue::make_object();
			root["model"] = JsonValue(target_model);
			root["steer_enabled"] = JsonValue(enabled);
			return make_json_response(200, json_stringify(root));
		});
}

ScopeHttpResponse handle_steer_words(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "POST")
		return make_error_response(405, "method not allowed");

	JsonValue jbody;
	std::string jerr;
	if (json_parse(req.body, jbody, &jerr) != 0 || !jbody.is_object())
		return make_error_response(400, "invalid JSON body");

	const JsonValue *name_v = jbody.find("name");
	const JsonValue *words_v = jbody.find("words");
	const JsonValue *ids_v = jbody.find("ids");
	const JsonValue *model_v = jbody.find("model");
	if (!name_v || !name_v->is_string() || !is_valid_steer_name(name_v->as_string()))
		return make_error_response(400, "valid 'name' is required");
	if (!words_v || !words_v->is_array() || words_v->as_array().empty())
		return make_error_response(400, "non-empty 'words' string array is required");

	const auto &words_arr = words_v->as_array();
	std::vector<std::string> word_list;
	word_list.reserve(words_arr.size());
	for (const auto &wv : words_arr) {
		if (!wv.is_string() || wv.as_string().empty())
			return make_error_response(
				400, "every entry in 'words' must be a non-empty string");
		word_list.push_back(wv.as_string());
	}

	const std::string wname = name_v->as_string();
	const std::string req_model = (model_v && model_v->is_string()) ? model_v->as_string() : "";
	std::string joined_words;
	for (size_t i = 0u; i < word_list.size(); ++i) {
		if (i > 0u)
			joined_words += ", ";
		joined_words += word_list[i];
	}

	return with_locked_bound(
		deps, [&](const ScopeRouterBoundState &bound) -> ScopeHttpResponse {
			std::string target_model;
			ScopeModelRecord mrec;
			ScopeHttpResponse err_resp;
			if (!resolve_model_target(req_model, bound, deps.status, target_model, mrec,
		                                  err_resp))
				return err_resp;
			if (!bound.engine || target_model != bound.model_name)
				return make_error_response(
					503,
					"word vector synthesis requires the active served model");

			std::shared_ptr<const LoadedJlens> jlens = bound.engine->active_jlens();
			if (!jlens || !jlens->loaded() || !jlens->has_edit_band)
				return make_error_response(400, "an active J-lens with an edit "
			                                        "band is required for word edits");

			const uint32_t vocab_size = bound.engine->config().vocab_size;
			std::vector<int32_t> tok_ids;
			std::vector<std::string> cut_words;
			if (ids_v && !ids_v->is_null()) {
				if (!ids_v->is_array() || ids_v->as_array().empty())
					return make_error_response(400,
				                                   "'ids' must be a non-empty "
				                                   "array of integer token IDs");
				const auto &ids_arr = ids_v->as_array();
				tok_ids.reserve(ids_arr.size());
				for (const auto &iv : ids_arr) {
					if (!iv.is_int())
						return make_error_response(
							400, "invalid token id in 'ids'");
					const int64_t raw_id = iv.as_int();
					if (raw_id < 0 ||
				            static_cast<uint64_t>(raw_id) >= vocab_size)
						return make_error_response(
							400, "token id out of vocabulary range");
					tok_ids.push_back(static_cast<int32_t>(raw_id));
				}
			} else {
				tok_ids.reserve(word_list.size());
				for (const auto &wt : word_list) {
					std::vector<int32_t> enc =
						bound.engine->tokenizer().encode(wt, false);
					if (enc.empty())
						return make_error_response(
							400, "word tokenized to zero tokens");
					if (enc.size() > 1u) {
						std::vector<int32_t> sp_enc =
							bound.engine->tokenizer().encode(" " + wt,
					                                                 false);
						if (sp_enc.size() == 1u)
							enc = std::move(sp_enc);
						else
							cut_words.push_back(wt);
					}
					tok_ids.push_back(enc[0]);
				}
			}

			std::vector<float> lm_row;
			std::vector<float> onorm_w;
			std::string serr;
			for (size_t i = 0u; i < tok_ids.size(); ++i) {
				std::vector<float> cur_row;
				std::vector<float> cur_onorm;
				if (bound.engine->extract_lm_head_row(tok_ids[i], cur_row,
			                                              cur_onorm, &serr) != 0)
					return make_error_response(
						500, serr.empty() ? "failed to extract lm_head row"
								  : serr);
				if (i == 0u) {
					lm_row = std::move(cur_row);
					onorm_w = std::move(cur_onorm);
				} else {
					if (cur_row.size() != lm_row.size())
						return make_error_response(
							500, "inconsistent lm_head row dimension");
					for (size_t j = 0u; j < lm_row.size(); ++j)
						lm_row[j] += cur_row[j];
				}
			}
			if (tok_ids.size() > 1u) {
				const float inv = 1.0f / static_cast<float>(tok_ids.size());
				for (float &x : lm_row)
					x *= inv;
			}

			std::map<std::string, ScopeTensor> tensors;
			std::pair<uint32_t, uint32_t> band{};
			int rc = synthesize_word_vectors(*jlens, lm_row.data(),
		                                         onorm_w.empty() ? nullptr : onorm_w.data(),
		                                         bound.d_model, tensors, band, &serr);
			if (rc != 0)
				return make_error_response(
					400, serr.empty() ? "word vector synthesis failed" : serr);

			rc = bound.store->save_word_vectors(target_model, wname, joined_words,
		                                            tok_ids[0], band.first, band.second,
		                                            tensors, &serr);
			if (rc == -EEXIST)
				return make_error_response(
					409, serr.empty() ? "concept already exists with that name"
							  : serr);
			if (rc != 0)
				return make_error_response(
					500, serr.empty() ? "failed to save word vectors" : serr);

			JsonValue root = JsonValue::make_object();
			root["name"] = JsonValue(wname);
			root["model"] = JsonValue(target_model);
			JsonValue jband = JsonValue::make_array();
			jband.push_back(JsonValue(static_cast<int64_t>(band.first)));
			jband.push_back(JsonValue(static_cast<int64_t>(band.second)));
			root["band"] = std::move(jband);
			JsonValue jcut = JsonValue::make_array();
			for (const auto &cw : cut_words)
				jcut.push_back(JsonValue(cw));
			root["cut"] = std::move(jcut);
			return make_json_response(200, json_stringify(root));
		});
}

ScopeHttpResponse handle_concept_delete(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (req.method != "POST")
		return make_error_response(405, "method not allowed");

	JsonValue jbody;
	std::string jerr;
	if (json_parse(req.body, jbody, &jerr) != 0 || !jbody.is_object())
		return make_error_response(400, "invalid JSON body");

	const JsonValue *name_v = jbody.find("name");
	const JsonValue *model_v = jbody.find("model");
	if (!name_v || !name_v->is_string() || !is_valid_steer_name(name_v->as_string()))
		return make_error_response(400, "valid concept 'name' is required");

	const std::string cname = name_v->as_string();
	const std::string req_model = (model_v && model_v->is_string()) ? model_v->as_string() : "";

	return with_locked_bound(
		deps, [&](const ScopeRouterBoundState &bound) -> ScopeHttpResponse {
			std::string target_model;
			ScopeModelRecord mrec;
			ScopeHttpResponse err_resp;
			if (!resolve_model_target(req_model, bound, deps.status, target_model, mrec,
		                                  err_resp))
				return err_resp;

			std::string canon;
			std::string derr;
			const int rc =
				bound.store->delete_concept(target_model, cname, &canon, &derr);
			if (rc == -ENOENT)
				return make_error_response(404, derr.empty() ? "concept not found"
			                                                     : derr);
			if (rc == -EINVAL)
				return make_error_response(400, derr);
			if (rc == -EPERM)
				return make_error_response(403, derr);
			if (rc != 0)
				return make_error_response(
					500, derr.empty() ? "failed to delete concept" : derr);

			JsonValue root = JsonValue::make_object();
			root["definition"] = JsonValue(false);
			root["checkpoint"] = JsonValue(canon);
			return make_json_response(200, json_stringify(root));
		});
}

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

} /* namespace */

std::unordered_map<std::string, std::string> parse_query_params(std::string_view query)
{
	std::unordered_map<std::string, std::string> out;
	if (!query.empty() && query.front() == '?')
		query.remove_prefix(1u);
	size_t pos = 0u;
	while (pos < query.size()) {
		size_t amp = query.find('&', pos);
		std::string_view pair = (amp == std::string_view::npos)
		                                ? query.substr(pos)
		                                : query.substr(pos, amp - pos);
		if (!pair.empty()) {
			size_t eq = pair.find('=');
			if (eq == std::string_view::npos)
				out[url_decode(pair, true)] = "";
			else
				out[url_decode(pair.substr(0u, eq), true)] =
					url_decode(pair.substr(eq + 1u), true);
		}
		if (amp == std::string_view::npos)
			break;
		pos = amp + 1u;
	}
	return out;
}

ScopeHttpResponse route_scope_request(const ScopeHttpRequest &req, const ScopeRouterDeps &deps)
{
	if (!req.is_loopback)
		return make_error_response(403, "scope API is loopback-only");
	if (!req.headers_valid)
		return make_error_response(403, req.header_error.empty()
		                                        ? "invalid scope request headers"
		                                        : req.header_error);

	if (req.method == "OPTIONS") {
		ScopeHttpResponse resp;
		resp.status = 204;
		resp.content_type = "text/plain";
		resp.handled = true;
		return resp;
	}

	if (!deps.status.ready)
		return make_error_response(503, "server not ready");

	if (req.path == "/scope/api/live") {
		if (req.method != "GET")
			return make_error_response(405, "method not allowed");
		ScopeHttpResponse sse_unhandled;
		sse_unhandled.handled = false;
		return sse_unhandled;
	}

	if (req.path == "/scope/api/status")
		return handle_status(req, deps);
	if (req.path == "/scope/api/lens")
		return handle_lens(req, deps);
	if (req.path == "/scope/api/lens/layers")
		return handle_lens_layers(req, deps);
	if (req.path == "/scope/api/lens/use")
		return handle_lens_use(req, deps);

	std::string raw_trace_id;
	if (parse_trace_routing_id(req.path, raw_trace_id))
		return handle_trace_routing(req, deps, raw_trace_id);

	if (req.path == "/scope/api/experts/grid")
		return handle_experts_grid(req, deps);
	if (req.path == "/scope/api/experts/specialists")
		return handle_experts_specialists(req, deps);
	if (req.path == "/scope/api/experts/expert")
		return handle_experts_expert(req, deps);
	if (req.path == "/scope/api/model/link")
		return handle_model_link(req, deps);
	if (req.path == "/scope/api/concepts")
		return handle_concepts(req, deps);
	if (req.path == "/scope/api/steering")
		return handle_steering(req, deps);

	static constexpr std::string_view kSteerPrefix = "/scope/api/steering/";
	static constexpr std::string_view kChatsSuffix = "/chats";
	if (req.path.size() > kSteerPrefix.size() + kChatsSuffix.size() &&
	    req.path.compare(0u, kSteerPrefix.size(), kSteerPrefix) == 0 &&
	    req.path.compare(req.path.size() - kChatsSuffix.size(), kChatsSuffix.size(),
	                     kChatsSuffix) == 0)
		return handle_steering_chats(req, deps);

	if (req.path == "/scope/api/steer")
		return handle_steer(req, deps);
	if (req.path == "/scope/api/steer/words")
		return handle_steer_words(req, deps);
	if (req.path == "/scope/api/concept/delete")
		return handle_concept_delete(req, deps);
	if (req.path == "/scope/api/lookup")
		return handle_lookup(req, deps);

	if (req.path == "/scope/api/jobs") {
		if (req.method != "GET")
			return make_error_response(405, "method not allowed");
		if (!deps.job_manager)
			return make_error_response(503, "scope job manager unavailable");
		return make_json_response(200, json_stringify(deps.job_manager->get_jobs_json()));
	}

	{
		std::string job_id;
		bool bad_id = false;
		if (match_job_action_path(req.path, "/cancel", job_id, bad_id))
			return handle_job_action(req, deps, job_id, bad_id, /*is_cancel=*/true);
		if (match_job_action_path(req.path, "/seen", job_id, bad_id))
			return handle_job_action(req, deps, job_id, bad_id, /*is_cancel=*/false);
	}

	if (req.path == "/scope/api/concept/learn")
		return handle_concept_learn(req, deps);
	if (req.path == "/scope/api/concept/calibrate")
		return handle_concept_calibrate(req, deps);
	if (req.path == "/scope/api/lens/learn")
		return handle_lens_learn(req, deps);

	if (req.path.rfind("/scope/api/traces/", 0u) == 0u)
		return make_error_response(501, "not available in this build");

	if (req.path.rfind("/scope/", 0u) == 0u)
		return make_error_response(404, "unknown scope endpoint");

	ScopeHttpResponse unhandled;
	unhandled.status = 404;
	unhandled.handled = false;
	return unhandled;
}

} /* namespace cinder::scope */
