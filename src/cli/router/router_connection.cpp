/*
 * Cinder CLI: src/cli/router/router_connection.cpp
 *
 * HTTP request intake, security/CORS validation, and top-level route dispatch.
 */
#include "cli/cinder_router.h"
#include "cli/router/internal/router_internal.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "base/log.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_router_config.h"

#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <vector>
#include "base/keep_awake.h"
#include "cli/cinder_ollama_store.h"
#include <unordered_map>

namespace cinder::cli
{

using namespace router_internal;

void CinderRouterServer::handle_connection(int client_fd)
{
	http::HttpRequest req;
	std::string rerr;
	const int rrc = http::read_http_request(
		client_fd, req, max_request_body_bytes_.load(std::memory_order_acquire), 30000,
		&rerr);
	if (rrc < 0)
		return;

	std::string incoming_req_id;
	if (auto it = req.headers.find("x-request-id"); it != req.headers.end())
		incoming_req_id = it->second;
	const std::string req_id = log::sanitize_or_generate_request_id(incoming_req_id);
	RouterRequestLogScope req_log(client_fd, req.method.empty() ? "UNKNOWN" : req.method,
	                              req.path.empty() ? "/" : req.path, req_id,
	                              is_router_quiet_poll(req.method, req.path));

	const ErrorEnvelope err_env =
		req.path.empty() ? ErrorEnvelope::OpenAi : error_envelope_for_path(req.path);
	http::HttpReplyContext base_ctx{};
	base_ctx.request_id = req_id;
	if (rrc > 0) {
		if (rrc == 413) {
			send_error_envelope(client_fd, 413, err_env, "invalid_request_error",
			                    "payload_too_large", "request_too_large",
			                    rerr.empty() ? "request payload too large" : rerr,
			                    base_ctx);
		} else {
			send_error_envelope(client_fd, rrc, err_env, "invalid_request_error",
			                    "bad_request", "invalid_request_error",
			                    rerr.empty() ? http::http_status_text(rrc) : rerr,
			                    base_ctx);
		}
		return;
	}

	/* Block DNS rebinding on loopback listeners (matching cinder-serve). */
	if (bound_loopback_) {
		if (auto hit = req.headers.find("host");
		    hit != req.headers.end() && !http::is_loopback_host_header(hit->second)) {
			send_error_envelope(
				client_fd, 403, err_env, "invalid_request_error", "host_forbidden",
				"permission_error",
				"non-loopback Host header rejected on loopback listener", base_ctx);
			return;
		}
	}

	/* Evaluate CORS (preserves request_id). */
	http::HttpReplyContext cors = base_ctx;
	bool origin_rejected = false;
	http::evaluate_cors_policy(req.headers, cors_cfg_, /*allow_scope_hdr=*/false,
	                           /*is_preflight=*/(req.method == "OPTIONS"), cors,
	                           origin_rejected);

	if (origin_rejected) {
		send_error_envelope(client_fd, 403, err_env, "invalid_request_error",
		                    "origin_forbidden", "permission_error",
		                    "Origin not allowed by CORS policy", base_ctx);
		return;
	}

	if (req.method == "OPTIONS") {
		cors.is_preflight = true;
		send_http_response(client_fd, 204, nullptr, "", cors,
		                   "Access-Control-Max-Age: 86400\r\n");
		return;
	}

	/* Reject cross-site browser POST/DELETE requests when no explicit CORS opt-in is configured. */
	if ((req.method == "POST" || req.method == "DELETE") && !cors_cfg_.wildcard &&
	    cors_cfg_.allowed.empty() && http::is_cross_site_fetch(req.headers)) {
		send_error_envelope(client_fd, 403, err_env, "invalid_request_error",
		                    "cross_site_forbidden", "permission_error",
		                    "cross-site browser " + req.method + " rejected", base_ctx);
		return;
	}

	/* Health endpoints are always unauthenticated */
	if (req.path == "/health" || req.path == "/v1/health") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		const RouterConfig cfg = copy_config();
		const PoolStatusSnapshot snap = pool_->snapshot();
		JsonValue out = JsonValue::make_object();
		out["status"] = "ok";
		out["mode"] = "router";
		out["loaded_models"] = static_cast<int64_t>(snap.loaded_count);
		out["configured_models"] = static_cast<int64_t>(cfg.models.size());
		send_http_response(client_fd, 200, "application/json", json_stringify(out), cors);
		return;
	}

	/* Serve embedded Web UI unauthenticated before API-key check so the UI can prompt for keys. */
	{
		webui::StaticServeConfig wcfg;
		{
			std::lock_guard<std::mutex> lk(cfg_mu_);
			wcfg = webui_cfg_;
		}
		if (wcfg.enabled && (req.method == "GET" || req.method == "HEAD") &&
		    !webui::is_api_path(req.path)) {
			const webui::StaticServeResult sr =
				webui::try_serve_static(wcfg, req.method, req.path, req.headers);
			if (sr.handled) {
				req_log.ctx.quiet_poll = true;
				record_router_req_status(client_fd, sr.status);
				webui::send_static_response(client_fd, sr, cors);
				return;
			}
		}
	}

	/* Enforce external API key on all other endpoints */
	if (!http::verify_request_api_key(req.headers, opts_.api_key)) {
		send_error_envelope(client_fd, 401, err_env, "authentication_error",
		                    "invalid_api_key", "authentication_error",
		                    "invalid or missing API key", cors);
		return;
	}

	if (req.path == "/v1/models") {
		handle_v1_models_route(client_fd, cors, req, copy_config(), pool_->snapshot(),
		                       ollama_store_.get());
		return;
	}
	if (req.path == "/api/version") {
		if (req.method != "GET") {
			send_error_envelope(client_fd, 405, ErrorEnvelope::Ollama,
			                    "invalid_request_error", "method_not_allowed",
			                    "invalid_request_error", "method not allowed", cors);
			return;
		}
		JsonValue root = JsonValue::make_object();
		root["version"] = read_cinder_version(paths_);
		send_http_response(client_fd, 200, "application/json", json_stringify(root), cors);
		return;
	}
	if (req.path == "/api/tags") {
		handle_ollama_tags_route(client_fd, cors, req, copy_config(), pool_->snapshot(),
		                         ollama_store_.get());
		return;
	}
	if (req.path == "/api/ps") {
		handle_ollama_ps_route(client_fd, cors, req, copy_config(), pool_->snapshot());
		return;
	}

	/* POST /api/pull, DELETE /api/delete, POST /api/copy, POST /api/create (Ollama model lifecycle) */
	if (req.path == "/api/pull" || req.path == "/api/delete" || req.path == "/api/copy" ||
	    req.path == "/api/create") {
		const char *expected = (req.path == "/api/delete") ? "DELETE" : "POST";
		if (req.method != expected) {
			send_error_envelope(
				client_fd, 405, ErrorEnvelope::Ollama, "invalid_request_error",
				"method_not_allowed", "invalid_request_error",
				std::string("method not allowed; expected ") + expected, cors);
			return;
		}
		if (req.path == "/api/pull")
			handle_ollama_pull(client_fd, cors, req.body);
		else if (req.path == "/api/delete")
			handle_ollama_delete(client_fd, cors, req.body);
		else if (req.path == "/api/copy")
			handle_ollama_copy(client_fd, cors, req.body);
		else
			handle_ollama_create(client_fd, cors, req.body);
		return;
	}

	if (req.path == "/v1/status") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		if (find_query_param(req.target, "model").has_value()) {
			handle_observer_child_get(client_fd, cors, req.target, "/v1/status");
			return;
		}
		handle_v1_status_route(client_fd, cors, copy_config(), pool_->snapshot(),
		                       opts_.enable_daemon_telemetry, opts_.socket_path,
		                       keep_awake_ && keep_awake_->is_active());
		return;
	}
	if (req.path == "/v1/logs" || req.path == "/v1/logs/stream" ||
	    req.path == "/v1/logs/config") {
		const bool is_post = (req.path == "/v1/logs/config");
		if (req.method != (is_post ? "POST" : "GET")) {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		if (req.path == "/v1/logs")
			handle_logs_list(client_fd, cors, req.target, req.headers);
		else if (req.path == "/v1/logs/stream")
			handle_logs_stream(client_fd, cors, req.target, req.headers);
		else
			handle_logs_config(client_fd, cors, req.body, req.headers);
		return;
	}
	if (req.path == "/metrics") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		if (find_query_param(req.target, "model").has_value()) {
			handle_observer_child_get(client_fd, cors, req.target, "/metrics");
			return;
		}
		handle_metrics_route(client_fd, cors, pool_->snapshot(),
		                     keep_awake_ && keep_awake_->is_active());
		return;
	}
	if (req.path == "/slots") {
		if (req.method != "GET") {
			send_error_json(client_fd, 405, false, "invalid_request_error",
			                "method_not_allowed", "invalid_request_error",
			                "method not allowed", cors);
			return;
		}
		if (!find_query_param(req.target, "model").has_value()) {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "model_required", "invalid_request_error",
			                "query parameter 'model' is required", cors);
			return;
		}
		handle_observer_child_get(client_fd, cors, req.target, "/slots");
		return;
	}
	if (req.path == "/v1/models/load") {
		handle_models_load_route(client_fd, cors, req, copy_config(), *pool_,
		                         keep_awake_.get());
		return;
	}
	if (req.path == "/v1/models/unload") {
		handle_models_unload_route(client_fd, cors, req, copy_config(), *pool_);
		return;
	}
	if (req.path == "/v1/memory/release") {
		handle_memory_release_route(client_fd, cors, req, *pool_);
		return;
	}
	if (req.path == "/v1/router/reload") {
		handle_router_reload_route(client_fd, cors, req, *this);
		return;
	}

	/* Stateful /v1/responses/{id} and /v1/responses/{id}/input_items routing */
	{
		std::string resp_item_id;
		bool is_input_items = false;
		if (parse_responses_item_path(req.path, resp_item_id, is_input_items)) {
			const bool method_ok =
				is_input_items ? (req.method == "GET")
					       : (req.method == "GET" || req.method == "DELETE");
			if (!method_ok) {
				send_error_json(client_fd, 405, false, "invalid_request_error",
				                "method_not_allowed", "invalid_request_error",
				                "method not allowed", cors);
				return;
			}
			std::string owner_model_id;
			pid_t owner_pid = 0;
			if (!lookup_response_route(resp_item_id, owner_model_id, owner_pid)) {
				send_response_not_found(client_fd, cors);
				return;
			}
			if (!is_slot_ready_with_pid(owner_model_id, owner_pid)) {
				prune_response_route(resp_item_id, owner_pid);
				send_response_not_found(client_fd, cors);
				return;
			}
			const RouterConfig cfg = copy_config();
			AcquireResult acq = pool_->acquire(
				owner_model_id, saturate_sec_to_ms(cfg.load_wait_timeout_sec));
			if (!acq.ok()) {
				if (acq.error == AcquireError::NotFound) {
					prune_response_route(resp_item_id, owner_pid);
					send_response_not_found(client_fd, cors);
					return;
				}
				const int status =
					(acq.error == AcquireError::LoadFailed) ? 502 : 503;
				send_error_json(client_fd, status, false, "server_error",
				                acquire_error_name(acq.error), "api_error",
				                acq.message, cors);
				return;
			}
			if (acq.lease.pid() != owner_pid) {
				prune_response_route(resp_item_id, owner_pid);
				send_response_not_found(client_fd, cors);
				return;
			}
			forward_http_to_child(client_fd, cors, owner_model_id, acq, req.path,
			                      req.method, req.target, req.headers, "", "", false,
			                      "", false, resp_item_id);
			return;
		}
	}

	RouterInferenceEnv inf_env{
		*this,
		*pool_,
		ollama_store_.get(),
		keep_awake_.get(),
		paths_,
		opts_.allow_auto_pull,
		pull_mu_,
		pull_cv_,
		pulling_models_,
		reload_mu_,
		cfg_mu_,
		cfg_,
		[this](const RouterConfig &c, std::string_view r, const RouterModelConfig *&m,
	               std::optional<RouterProfile> &p, std::vector<std::string> &ad,
	               std::optional<CustomOllamaModel> *cm) {
			return resolve_custom_or_router_model(c, r, m, p, ad, cm);
		},
		[this](const std::string &id, std::string &om, pid_t &op) {
			return lookup_response_route(id, om, op);
		},
		[this](const std::string &id, pid_t pid) {
			return is_slot_ready_with_pid(id, pid);
		},
		[this](const std::string &id, std::optional<pid_t> pid) {
			prune_response_route(id, pid);
		},
		[this, client_fd, &cors, &req](const std::string &cid, AcquireResult &acq,
	                                       std::string_view ct, std::string_view body,
	                                       const std::string &req_m, bool need_rw,
	                                       const std::string &prune_id, bool rec_resp) {
			return forward_http_to_child(client_fd, cors, cid, acq, req.path,
		                                     req.method, req.target, req.headers, ct, body,
		                                     need_rw, req_m, rec_resp, prune_id);
		},
	};
	handle_forwarded_inference_route(client_fd, cors, req, err_env, inf_env);
}

} /* namespace cinder::cli */
