/*
 * Cinder Scope: scope/router/scope_router_lens.cpp
 *
 * /scope/api/lens* handlers for J-lens listing, layer stepping, and switching.
 */
#include "scope/router/internal/scope_router_internal.h"

#include "runtime/scheduler/scheduler.h"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder::scope::router_detail
{

namespace
{
namespace fs = std::filesystem;
} /* namespace */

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

} /* namespace cinder::scope::router_detail */
