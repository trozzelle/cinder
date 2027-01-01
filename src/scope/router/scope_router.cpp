/*
 * Cinder Scope: scope/router/scope_router.cpp
 *
 * Zero-socket HTTP/REST router entrypoint, query-string parser, and shared
 * router_detail helpers for /scope/api/... endpoints.
 */
#include "scope/router/internal/scope_router_internal.h"

#include "runtime/scheduler/scheduler.h"
#include "scope/scope_jobs.h"

#include <cerrno>
#include <cstdlib>
#include <utility>

namespace cinder::scope
{

namespace
{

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

} /* namespace */

namespace router_detail
{

std::string url_decode(std::string_view sv, bool plus_as_space)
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

} /* namespace router_detail */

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
				out[router_detail::url_decode(pair, true)] = "";
			else
				out[router_detail::url_decode(pair.substr(0u, eq), true)] =
					router_detail::url_decode(pair.substr(eq + 1u), true);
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
		return router_detail::make_error_response(403, "scope API is loopback-only");
	if (!req.headers_valid)
		return router_detail::make_error_response(
			403, req.header_error.empty() ? "invalid scope request headers"
						      : req.header_error);

	if (req.method == "OPTIONS") {
		ScopeHttpResponse resp;
		resp.status = 204;
		resp.content_type = "text/plain";
		resp.handled = true;
		return resp;
	}

	if (!deps.status.ready)
		return router_detail::make_error_response(503, "server not ready");

	if (req.path == "/scope/api/live") {
		if (req.method != "GET")
			return router_detail::make_error_response(405, "method not allowed");
		ScopeHttpResponse sse_unhandled;
		sse_unhandled.handled = false;
		return sse_unhandled;
	}

	if (req.path == "/scope/api/status")
		return router_detail::handle_status(req, deps);
	if (req.path == "/scope/api/lens")
		return router_detail::handle_lens(req, deps);
	if (req.path == "/scope/api/lens/layers")
		return router_detail::handle_lens_layers(req, deps);
	if (req.path == "/scope/api/lens/use")
		return router_detail::handle_lens_use(req, deps);

	std::string raw_trace_id;
	if (router_detail::parse_trace_routing_id(req.path, raw_trace_id))
		return router_detail::handle_trace_routing(req, deps, raw_trace_id);

	if (req.path == "/scope/api/experts/grid")
		return router_detail::handle_experts_grid(req, deps);
	if (req.path == "/scope/api/experts/specialists")
		return router_detail::handle_experts_specialists(req, deps);
	if (req.path == "/scope/api/experts/expert")
		return router_detail::handle_experts_expert(req, deps);
	if (req.path == "/scope/api/model/link")
		return router_detail::handle_model_link(req, deps);
	if (req.path == "/scope/api/concepts")
		return router_detail::handle_concepts(req, deps);
	if (req.path == "/scope/api/steering")
		return router_detail::handle_steering(req, deps);

	static constexpr std::string_view kSteerPrefix = "/scope/api/steering/";
	static constexpr std::string_view kChatsSuffix = "/chats";
	if (req.path.size() > kSteerPrefix.size() + kChatsSuffix.size() &&
	    req.path.compare(0u, kSteerPrefix.size(), kSteerPrefix) == 0 &&
	    req.path.compare(req.path.size() - kChatsSuffix.size(), kChatsSuffix.size(),
	                     kChatsSuffix) == 0)
		return router_detail::handle_steering_chats(req, deps);

	if (req.path == "/scope/api/steer")
		return router_detail::handle_steer(req, deps);
	if (req.path == "/scope/api/steer/words")
		return router_detail::handle_steer_words(req, deps);
	if (req.path == "/scope/api/concept/delete")
		return router_detail::handle_concept_delete(req, deps);
	if (req.path == "/scope/api/lookup")
		return router_detail::handle_lookup(req, deps);

	if (req.path == "/scope/api/jobs") {
		if (req.method != "GET")
			return router_detail::make_error_response(405, "method not allowed");
		if (!deps.job_manager)
			return router_detail::make_error_response(503,
			                                          "scope job manager unavailable");
		return router_detail::make_json_response(
			200, json_stringify(deps.job_manager->get_jobs_json()));
	}

	{
		std::string job_id;
		bool bad_id = false;
		if (router_detail::match_job_action_path(req.path, "/cancel", job_id, bad_id))
			return router_detail::handle_job_action(req, deps, job_id, bad_id,
			                                        /*is_cancel=*/true);
		if (router_detail::match_job_action_path(req.path, "/seen", job_id, bad_id))
			return router_detail::handle_job_action(req, deps, job_id, bad_id,
			                                        /*is_cancel=*/false);
	}

	if (req.path == "/scope/api/concept/learn")
		return router_detail::handle_concept_learn(req, deps);
	if (req.path == "/scope/api/concept/calibrate")
		return router_detail::handle_concept_calibrate(req, deps);
	if (req.path == "/scope/api/lens/learn")
		return router_detail::handle_lens_learn(req, deps);

	if (req.path.rfind("/scope/api/traces/", 0u) == 0u)
		return router_detail::make_error_response(501, "not available in this build");

	if (req.path.rfind("/scope/", 0u) == 0u)
		return router_detail::make_error_response(404, "unknown scope endpoint");

	ScopeHttpResponse unhandled;
	unhandled.status = 404;
	unhandled.handled = false;
	return unhandled;
}

} /* namespace cinder::scope */
