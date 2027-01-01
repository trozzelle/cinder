/*
 * Cinder Scope: scope/router/internal/scope_router_internal.h
 *
 * Internal helper and route-handler declarations shared across split
 * src/scope/router/ translation units. Never include from public headers.
 */
#ifndef CINDER_SCOPE_ROUTER_INTERNAL_H
#define CINDER_SCOPE_ROUTER_INTERNAL_H

#include "scope/scope_router.h"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace cinder::scope::router_detail
{

std::string url_decode(std::string_view sv, bool plus_as_space = true);
std::string make_detail_json(std::string_view detail);
ScopeHttpResponse make_json_response(int status, std::string body);
ScopeHttpResponse make_error_response(int status, std::string_view detail);
ScopeHttpResponse make_job_errno_response(int rc, const std::string &err, const char *fallback);

bool parse_nonneg_u32(std::string_view sv, uint32_t &out);
bool parse_clamped_i64(std::string_view sv, int64_t lo, int64_t hi, int64_t &out);
bool parse_trace_routing_id(std::string_view path, std::string &raw_id_out);
bool match_job_action_path(std::string_view path, std::string_view suffix, std::string &job_id_out,
                           bool &bad_id_out);
bool parse_opt_string_field(const JsonValue &obj, const char *key, std::string &out,
                            std::string &err_out);
bool parse_opt_u32_field(const JsonValue &obj, const char *key, bool positive_only, uint32_t &out,
                         std::string &err_out);
bool parse_opt_origin_field(const JsonValue &obj, std::string &out, std::string &err_out);
bool is_safe_lens_name(const std::string &name);

ScopeRouterBoundState get_bound(const ScopeRouterDeps &deps);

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
                          ScopeModelRecord &mrec_out, ScopeHttpResponse &err_resp);
std::function<std::string(int32_t)> make_token_decoder(const ScopeRouterBoundState &bound,
                                                       const std::string &target_model);

ScopeHttpResponse handle_status(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_lens(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_lens_layers(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_lens_use(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_trace_routing(const ScopeHttpRequest &req, const ScopeRouterDeps &deps,
                                       const std::string &raw_trace_id);
ScopeHttpResponse handle_experts_grid(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_experts_specialists(const ScopeHttpRequest &req,
                                             const ScopeRouterDeps &deps);
ScopeHttpResponse handle_experts_expert(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_model_link(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_concepts(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_steering(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_steering_chats(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_steer(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_steer_words(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_concept_delete(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_lookup(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_job_action(const ScopeHttpRequest &req, const ScopeRouterDeps &deps,
                                    const std::string &job_id, bool bad_id, bool is_cancel);
ScopeHttpResponse handle_concept_learn(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);
ScopeHttpResponse handle_concept_calibrate(const ScopeHttpRequest &req,
                                           const ScopeRouterDeps &deps);
ScopeHttpResponse handle_lens_learn(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);

} /* namespace cinder::scope::router_detail */

#endif /* CINDER_SCOPE_ROUTER_INTERNAL_H */
