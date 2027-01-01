/*
 * Cinder CLI: src/cli/router/router_routes_inference.cpp
 *
 * Forwarded inference and utility routes: model/role validation, profile overlays,
 * and child acquisition/forwarding.
 */
#include "cli/router/internal/router_internal.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "base/keep_awake.h"
#include "base/ollama_protocol.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_ollama_store.h"
#include "cli/cinder_router.h"
#include "cli/cinder_router_config.h"

#include <ctime>
#include <optional>
#include <string>
#include <sys/types.h>
#include <utility>
#include <vector>

namespace cinder::cli::router_internal
{

void handle_forwarded_inference_route(int client_fd, const http::HttpReplyContext &cors,
                                      const http::HttpRequest &req, ErrorEnvelope err_env,
                                      RouterInferenceEnv &env)
{
	const RouterConfig cfg = env.server.copy_config();
	ParsedInferenceRequest parsed;
	if (!parse_inference_request(client_fd, cors, req, err_env, cfg, env, parsed))
		return;

	const RouterModelConfig *m_ptr = nullptr;
	std::optional<RouterProfile> profile_copy;
	std::vector<std::string> resolved_adapters;
	std::optional<CustomOllamaModel> matched_custom;
	if (!env.resolve_model(cfg, parsed.requested_model, m_ptr, profile_copy, resolved_adapters,
	                       &matched_custom)) {
		send_error_envelope(client_fd, 404, err_env, "invalid_request_error",
		                    "model_not_found", "not_found_error",
		                    "model not found: " + parsed.requested_model, cors);
		return;
	}
	if (req.path == "/api/show" && matched_custom.has_value()) {
		send_ollama_custom_show_response(client_fd, cors, *matched_custom, *m_ptr);
		return;
	}
	std::string selected_lora;
	if (resolved_adapters.size() == 1u)
		selected_lora = resolved_adapters[0];
	const bool has_custom_multi_adapters = (resolved_adapters.size() > 1u);
	if (parsed.is_responses_post && !parsed.prev_resp_id.empty() &&
	    !parsed.required_owner_pid.has_value()) {
		std::string owner_model_id;
		pid_t owner_pid = 0;
		if (env.lookup_response_route(parsed.prev_resp_id, owner_model_id, owner_pid)) {
			if (!env.is_slot_ready_with_pid(owner_model_id, owner_pid)) {
				env.prune_response_route(parsed.prev_resp_id, owner_pid);
				send_response_not_found(client_fd, cors);
				return;
			}
			if (owner_model_id != m_ptr->id) {
				send_response_not_found(client_fd, cors);
				return;
			}
			parsed.required_owner_pid = owner_pid;
		} else {
			/* Unmapped previous_response_id: never cold-load an unloaded child (its in-memory
			 * ResponsesStore would be empty anyway). Only forward if a Ready slot already
			 * exists for m_ptr->id, pinned to that live PID. */
			const PoolStatusSnapshot snap = env.pool.snapshot();
			pid_t ready_pid = 0;
			for (const auto &sl : snap.slots) {
				if (sl.id == m_ptr->id && sl.state == SlotState::Ready) {
					ready_pid = sl.pid;
					break;
				}
			}
			if (ready_pid <= 0) {
				send_response_not_found(client_fd, cors);
				return;
			}
			parsed.required_owner_pid = ready_pid;
		}
	}
	if ((req.path == "/v1/embeddings" || req.path == "/v1/rerank" || req.path == "/rerank" ||
	     req.path == "/api/embed" || req.path == "/api/embeddings" ||
	     req.path == "/v1/audio/speech") &&
	    (!selected_lora.empty() || has_custom_multi_adapters ||
	     parsed.req_json.find("lora") != nullptr ||
	     parsed.req_json.find("adapters") != nullptr)) {
		send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
		                    "unsupported_lora_selection", "invalid_request_error",
		                    "per-request LoRA selection is not supported on " + req.path,
		                    cors);
		return;
	}
	if (is_tts_path(req.path) && m_ptr->role != RouterModelRole::Auto &&
	    m_ptr->role != RouterModelRole::Tts) {
		send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
		                    "invalid_model_role", "invalid_request_error",
		                    "model '" + m_ptr->id + "' has role '" +
		                            router_role_name(m_ptr->role) +
		                            "' and does not serve " + req.path,
		                    cors);
		return;
	}
	if (!is_tts_path(req.path) && req.path != "/api/show" && req.path != "/tokenize" &&
	    req.path != "/detokenize" && m_ptr->role == RouterModelRole::Tts) {
		send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
		                    "invalid_model_role", "invalid_request_error",
		                    "model '" + m_ptr->id +
		                            "' has role 'tts' and only serves /v1/audio/speech and "
		                            "/v1/audio/voices",
		                    cors);
		return;
	}

	const std::string canonical_id = m_ptr->id;
	const bool pending_pull = m_ptr->pending_pull;
	if (has_custom_multi_adapters && parsed.req_json.is_object() &&
	    parsed.req_json.find("lora") == nullptr &&
	    parsed.req_json.find("adapters") == nullptr) {
		JsonValue arr = JsonValue::make_array();
		for (const std::string &ad : resolved_adapters) {
			JsonValue item = JsonValue::make_object();
			item["name"] = ad;
			arr.push_back(std::move(item));
		}
		parsed.req_json["adapters"] = std::move(arr);
	}

	/* Parse Ollama keep_alive and short-circuit empty-request unloads BEFORE auto-pull so
	 * `{"model":"x","keep_alive":0}` or malformed `keep_alive` never downloads weights. */
	OllamaKeepAlive keep_alive;
	bool body_mutated = false;
	bool ollama_lifecycle_only = false;
	if (!handle_ollama_keep_alive_unload(client_fd, cors, req, err_env, canonical_id,
	                                     parsed.requested_model, parsed.req_json, env.pool,
	                                     keep_alive, body_mutated, ollama_lifecycle_only)) {
		return;
	}

	if (pending_pull && env.allow_auto_pull) {
		if (!perform_pending_auto_pull(client_fd, cors, err_env, cfg, *m_ptr, env))
			return;
	}

	if (ollama_lifecycle_only && (req.path == "/api/chat" || req.path == "/api/generate")) {
		const ActiveKeepAwake::Lease keep_awake_load =
			env.keep_awake ? env.keep_awake->acquire_lease() : ActiveKeepAwake::Lease{};
		AcquireResult pre = env.pool.acquire(canonical_id,
		                                     saturate_sec_to_ms(cfg.load_wait_timeout_sec));
		if (!pre.ok()) {
			int status = 503;
			const char *anth_type = "overloaded_error";
			if (pre.error == AcquireError::NotFound) {
				status = 404;
				anth_type = "not_found_error";
			} else if (pre.error == AcquireError::LoadFailed) {
				status = 502;
				anth_type = "api_error";
			}
			send_error_envelope(client_fd, status, err_env, "server_error",
			                    acquire_error_name(pre.error), anth_type, pre.message,
			                    cors);
			return;
		}
		if (keep_alive.present) {
			env.pool.set_slot_keep_alive(canonical_id,
			                             router_keep_alive_pool_sec(keep_alive),
			                             pre.lease.generation());
		}
		const JsonValue *sv = parsed.req_json.find("stream");
		const bool streaming = !(sv && sv->is_bool() && !sv->as_bool());
		const std::string ts = format_rfc3339_utc(std::time(nullptr));
		JsonValue resp = JsonValue::make_object();
		resp["model"] =
			parsed.requested_model.empty() ? canonical_id : parsed.requested_model;
		resp["created_at"] = ts;
		if (req.path == "/api/chat") {
			JsonValue msg = JsonValue::make_object();
			msg["role"] = "assistant";
			msg["content"] = "";
			resp["message"] = std::move(msg);
		} else {
			resp["response"] = "";
		}
		resp["done"] = true;
		resp["done_reason"] = "load";
		std::string payload = json_stringify(resp);
		if (streaming)
			payload += "\n";
		send_http_response(client_fd, 200,
		                   streaming ? "application/x-ndjson" : "application/json", payload,
		                   cors);
		return;
	}

	const std::string target_child_model =
		selected_lora.empty() ? canonical_id : (canonical_id + ":" + selected_lora);
	const bool need_model_rewrite = !parsed.voices_bodyless && !parsed.is_audio_multipart &&
	                                (parsed.requested_model != target_child_model);
	if (has_custom_multi_adapters)
		body_mutated = true;
	std::string outbound_body;
	if (!parsed.is_audio_multipart && profile_copy.has_value() &&
	    is_profile_overlay_path(req.path)) {
		ProfileApiDialect dialect = ProfileApiDialect::OpenAiChat;
		if (is_anthropic_path(req.path))
			dialect = ProfileApiDialect::AnthropicMessages;
		else if (req.path == "/v1/responses")
			dialect = ProfileApiDialect::OpenAiResponses;
		else if (req.path == "/api/chat")
			dialect = ProfileApiDialect::OllamaChat;
		else if (req.path == "/api/generate")
			dialect = ProfileApiDialect::OllamaGenerate;
		apply_profile_overlay(*profile_copy, target_child_model, dialect, parsed.req_json);
		outbound_body =
			json_dumps_python(parsed.req_json, JsonDumpsOptions{.compact = true});
	} else if (need_model_rewrite || parsed.injected_responses_model || body_mutated) {
		parsed.req_json[parsed.model_field_key] = target_child_model;
		outbound_body =
			json_dumps_python(parsed.req_json, JsonDumpsOptions{.compact = true});
	} else {
		outbound_body = req.body;
	}

	/* Held across the cold-load wait and the whole forward to the child. */
	const ActiveKeepAwake::Lease keep_awake_request =
		env.keep_awake ? env.keep_awake->acquire_lease() : ActiveKeepAwake::Lease{};
	AcquireResult acq =
		env.pool.acquire(canonical_id, saturate_sec_to_ms(cfg.load_wait_timeout_sec));
	if (!acq.ok()) {
		int status = 503;
		const char *anth_type = "overloaded_error";
		if (acq.error == AcquireError::NotFound) {
			status = 404;
			anth_type = "not_found_error";
		} else if (acq.error == AcquireError::LoadFailed) {
			status = 502;
			anth_type = "api_error";
		}
		send_error_envelope(client_fd, status, err_env, "server_error",
		                    acquire_error_name(acq.error), anth_type, acq.message, cors);
		return;
	}
	if (parsed.required_owner_pid.has_value() &&
	    acq.lease.pid() != *parsed.required_owner_pid) {
		env.prune_response_route(parsed.prev_resp_id, *parsed.required_owner_pid);
		send_response_not_found(client_fd, cors);
		return;
	}
	const int upstream_status =
		env.forward_to_child(canonical_id, acq, parsed.outbound_content_type, outbound_body,
	                             parsed.requested_model, need_model_rewrite,
	                             parsed.prev_resp_id, parsed.record_responses_route);
	if (keep_alive.present && upstream_status >= 200 && upstream_status < 300) {
		env.pool.set_slot_keep_alive(canonical_id, router_keep_alive_pool_sec(keep_alive),
		                             acq.lease.generation());
	}
}

} /* namespace cinder::cli::router_internal */
