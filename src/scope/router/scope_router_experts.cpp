/*
 * Cinder Scope: scope/router/scope_router_experts.cpp
 *
 * /scope/api/traces/.../routing, /scope/api/experts/..., and /scope/api/model/link handlers.
 */
#include "scope/router/internal/scope_router_internal.h"

#include "runtime/scheduler/scheduler.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <utility>
#include <vector>

namespace cinder::scope::router_detail
{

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

} /* namespace cinder::scope::router_detail */
