/*
 * Cinder Scope: scope/router/scope_router_steering.cpp
 *
 * /scope/api/concepts, /scope/api/steering*, /scope/api/steer*, and concept delete handlers.
 */
#include "scope/router/internal/scope_router_internal.h"

#include "runtime/scheduler/scheduler.h"
#include "scope/store/scope_steer.h"
#include "text/tokenizer.h"

#include <cerrno>
#include <cstddef>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cinder::scope::router_detail
{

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

} /* namespace cinder::scope::router_detail */
