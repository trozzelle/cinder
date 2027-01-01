/*
 * Cinder CLI: src/cli/router/router_inference_prep.cpp
 *
 * Inference request parsing, Ollama keep_alive unload handling, and on-demand auto-pull.
 */
#include "cli/router/internal/router_internal.h"
#include "base/http_multipart.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "base/keep_awake.h"
#include "base/ollama_protocol.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_models.h"
#include "cli/cinder_router.h"
#include "cli/cinder_router_config.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <mutex>
#include <set>
#include <string>
#include <sys/types.h>
#include <utility>
#include <vector>

namespace cinder::cli::router_internal
{

bool parse_inference_request(int client_fd, const http::HttpReplyContext &cors,
                             const http::HttpRequest &req, ErrorEnvelope err_env,
                             const RouterConfig &cfg, RouterInferenceEnv &env,
                             ParsedInferenceRequest &out)
{
	if (!is_forwarded_inference_path(req.path)) {
		send_error_envelope(client_fd, 404, err_env, "invalid_request_error", "not_found",
		                    "not_found_error", "unknown endpoint: " + req.path, cors);
		return false;
	}
	out.voices_bodyless = (req.method == "GET" && is_tts_voices_collection_path(req.path)) ||
	                      (req.method == "DELETE" && is_tts_voices_item_path(req.path));
	if (req.method != "POST" && !out.voices_bodyless) {
		const char *expected = is_tts_voices_collection_path(req.path)
		                               ? "expected GET or POST"
		                       : is_tts_voices_item_path(req.path) ? "expected DELETE"
		                                                           : "expected POST";
		send_error_envelope(client_fd, 405, err_env, "invalid_request_error",
		                    "method_not_allowed", "invalid_request_error", expected, cors);
		return false;
	}

	out.is_audio_multipart = is_audio_multipart_path(req.path);
	out.is_responses_post = (req.path == "/v1/responses");
	if (!out.is_audio_multipart && is_tts_path(req.path)) {
		auto ct_probe = req.headers.find("content-type");
		std::string tmp_b;
		if (ct_probe != req.headers.end() &&
		    parse_multipart_content_type(ct_probe->second, tmp_b, nullptr) == 0) {
			out.is_audio_multipart = true;
		}
	}

	if (out.voices_bodyless) {
		out.requested_model = query_param(req.target, "model");
		if (out.requested_model.empty()) {
			std::string sole_tts;
			size_t tts_count = 0u;
			for (const RouterModelConfig &mc : cfg.models) {
				if (mc.role == RouterModelRole::Tts) {
					sole_tts = mc.id;
					++tts_count;
				}
			}
			if (tts_count == 0u) {
				send_error_envelope(client_fd, 404, err_env,
				                    "invalid_request_error", "model_not_found",
				                    "not_found_error", "no tts model is registered",
				                    cors);
				return false;
			}
			if (tts_count > 1u) {
				send_error_envelope(client_fd, 400, err_env,
				                    "invalid_request_error", "model_required",
				                    "invalid_request_error",
				                    "multiple tts models are registered; pass "
				                    "?model=<id>",
				                    cors);
				return false;
			}
			out.requested_model = sole_tts;
		}
		return true;
	}

	if (out.is_audio_multipart) {
		auto ct_it = req.headers.find("content-type");
		if (ct_it == req.headers.end()) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "invalid_request", "invalid_request_error",
			                    "missing Content-Type: multipart/form-data header",
			                    cors);
			return false;
		}
		out.outbound_content_type = ct_it->second;
		std::string boundary;
		std::string merr;
		if (parse_multipart_content_type(ct_it->second, boundary, &merr) != 0) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "invalid_request", "invalid_request_error",
			                    merr.empty() ? "invalid multipart Content-Type" : merr,
			                    cors);
			return false;
		}
		std::vector<MultipartPart> parts;
		if (parse_multipart_form_data(req.body, boundary, parts, &merr) != 0) {
			send_error_envelope(
				client_fd, 400, err_env, "invalid_request_error", "invalid_request",
				"invalid_request_error",
				merr.empty() ? "invalid multipart/form-data body" : merr, cors);
			return false;
		}
		for (const MultipartPart &p : parts) {
			if (p.name == "model") {
				out.requested_model.assign(p.data.data(), p.data.size());
				break;
			}
		}
		if (out.requested_model.empty()) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "model_required", "invalid_request_error",
			                    "multipart/form-data request must include a non-empty "
			                    "'model' field",
			                    cors);
			return false;
		}
		return true;
	}

	if (json_parse(req.body, out.req_json, nullptr,
	               JsonParseOptions{.preserve_key_order = true}) != 0 ||
	    !out.req_json.is_object()) {
		send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
		                    "invalid_json", "invalid_request_error",
		                    "request body must be a JSON object", cors);
		return false;
	}

	const bool is_show = (req.path == "/api/show");
	const bool is_tok_util = (req.path == "/tokenize" || req.path == "/detokenize");

	if (out.is_responses_post) {
		const JsonValue *sv = out.req_json.find("store");
		const bool store_explicit_false = (sv && sv->is_bool() && !sv->as_bool());
		out.record_responses_route = !store_explicit_false;
		if (const JsonValue *prv = out.req_json.find("previous_response_id");
		    prv && prv->is_string() && !prv->as_string().empty()) {
			out.prev_resp_id = prv->as_string();
		}
	}

	const JsonValue *mv = out.req_json.find("model");
	if (is_show && (!mv || mv->is_null() || (mv->is_string() && mv->as_string().empty()))) {
		if (const JsonValue *nv = out.req_json.find("name"); nv && !nv->is_null()) {
			mv = nv;
			out.model_field_key = "name";
		}
	}

	const bool model_omitted_or_empty =
		!mv || mv->is_null() || (mv->is_string() && mv->as_string().empty());
	if (out.is_responses_post && !out.prev_resp_id.empty() && model_omitted_or_empty) {
		std::string owner_model_id;
		pid_t owner_pid = 0;
		if (!env.lookup_response_route(out.prev_resp_id, owner_model_id, owner_pid)) {
			send_response_not_found(client_fd, cors);
			return false;
		}
		if (!env.is_slot_ready_with_pid(owner_model_id, owner_pid)) {
			env.prune_response_route(out.prev_resp_id, owner_pid);
			send_response_not_found(client_fd, cors);
			return false;
		}
		out.requested_model = owner_model_id;
		out.req_json["model"] = owner_model_id;
		out.injected_responses_model = true;
		out.required_owner_pid = owner_pid;
	} else if (!mv || mv->is_null()) {
		if (is_tok_util) {
			const PoolStatusSnapshot snap = env.pool.snapshot();
			std::string sole_ready;
			size_t ready_count = 0u;
			for (const auto &sl : snap.slots) {
				if (sl.state == SlotState::Ready) {
					sole_ready = sl.id;
					++ready_count;
				}
			}
			if (ready_count == 1u) {
				out.requested_model = sole_ready;
			} else if (cfg.models.size() == 1u) {
				out.requested_model = cfg.models[0].id;
			} else {
				send_error_envelope(client_fd, 400, err_env,
				                    "invalid_request_error", "model_required",
				                    "invalid_request_error", "model is required",
				                    cors);
				return false;
			}
		} else {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "model_required", "invalid_request_error",
			                    "request must include a non-empty 'model' field", cors);
			return false;
		}
	} else if (!mv->is_string() || mv->as_string().empty()) {
		send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
		                    "model_required", "invalid_request_error",
		                    "request must include a non-empty 'model' field", cors);
		return false;
	} else {
		out.requested_model = mv->as_string();
	}
	return true;
}

bool handle_ollama_keep_alive_unload(int client_fd, const http::HttpReplyContext &cors,
                                     const http::HttpRequest &req, ErrorEnvelope err_env,
                                     const std::string &canonical_id,
                                     const std::string &requested_model, JsonValue &req_json,
                                     DevicePoolManager &pool, OllamaKeepAlive &keep_alive,
                                     bool &body_mutated, bool &ollama_lifecycle_only)
{
	const bool is_ollama_keep_alive_path =
		req.path == "/api/chat" || req.path == "/api/generate" ||
		req.path == "/api/embed" || req.path == "/api/embeddings";
	if (!is_ollama_keep_alive_path || !req_json.is_object())
		return true;

	if (const JsonValue *kv = req_json.find("keep_alive")) {
		std::string ka_err;
		if (parse_ollama_keep_alive(*kv, keep_alive, ka_err) != 0) {
			send_error_envelope(client_fd, 400, err_env, "invalid_request_error",
			                    "invalid_keep_alive", "invalid_request_error", ka_err,
			                    cors);
			return false;
		}
		req_json.as_object().erase("keep_alive");
		body_mutated = true;
	}
	if (req.path == "/api/chat") {
		const JsonValue *msgs = req_json.find("messages");
		ollama_lifecycle_only =
			!msgs || msgs->is_null() || (msgs->is_array() && msgs->as_array().empty());
	} else if (req.path == "/api/generate") {
		const JsonValue *pr = req_json.find("prompt");
		const JsonValue *im = req_json.find("images");
		const bool no_prompt =
			!pr || pr->is_null() || (pr->is_string() && pr->as_string().empty());
		const bool no_images =
			!im || im->is_null() || (im->is_array() && im->as_array().empty());
		ollama_lifecycle_only = no_prompt && no_images;
	} else if (req.path == "/api/embed") {
		const JsonValue *in = req_json.find("input");
		ollama_lifecycle_only = !in || in->is_null() ||
		                        (in->is_string() && in->as_string().empty()) ||
		                        (in->is_array() && in->as_array().empty());
	} else if (req.path == "/api/embeddings") {
		const JsonValue *pr = req_json.find("prompt");
		ollama_lifecycle_only =
			!pr || pr->is_null() || (pr->is_string() && pr->as_string().empty());
	}
	if (ollama_lifecycle_only && keep_alive.present && keep_alive.unload_now) {
		pool.set_slot_keep_alive(canonical_id, 0);
		if (req.path == "/api/embed" || req.path == "/api/embeddings") {
			const bool legacy = (req.path == "/api/embeddings");
			JsonValue resp = JsonValue::make_object();
			if (legacy) {
				resp["embedding"] = JsonValue::make_array();
			} else {
				resp["model"] =
					requested_model.empty() ? canonical_id : requested_model;
				resp["embeddings"] = JsonValue::make_array();
				resp["total_duration"] = static_cast<int64_t>(0);
				resp["load_duration"] = static_cast<int64_t>(0);
				resp["prompt_eval_count"] = static_cast<int64_t>(0);
			}
			send_http_response(client_fd, 200, "application/json", json_stringify(resp),
			                   cors);
			return false;
		}
		const JsonValue *sv = req_json.find("stream");
		const bool streaming = !(sv && sv->is_bool() && !sv->as_bool());
		const std::string ts = format_rfc3339_utc(std::time(nullptr));
		JsonValue resp = JsonValue::make_object();
		resp["model"] = requested_model.empty() ? canonical_id : requested_model;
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
		resp["done_reason"] = "unload";
		std::string payload = json_stringify(resp);
		if (streaming)
			payload += "\n";
		send_http_response(client_fd, 200,
		                   streaming ? "application/x-ndjson" : "application/json", payload,
		                   cors);
		return false;
	}
	return true;
}

bool perform_pending_auto_pull(int client_fd, const http::HttpReplyContext &cors,
                               ErrorEnvelope err_env, const RouterConfig &cfg,
                               const RouterModelConfig &model, RouterInferenceEnv &env)
{
	std::string model_ref = model.model;
	std::string draft_model_ref = model.draft_model;
	std::string mtp_model_ref = model.mtp_model;
	std::string dflash2_model_ref = model.dflash2_model;
	std::string eagle3_model_ref = model.eagle3_model;
	std::string cur_model_path = model.model_path;
	std::string cur_draft_path = model.draft_model_path;
	std::string cur_mtp_path = model.mtp_model_path;
	std::string cur_dflash2_path = model.dflash2_model_path;
	std::string cur_eagle3_path = model.eagle3_model_path;
	std::string mmproj_ref = model.mmproj;
	std::string cur_mmproj_path = model.mmproj_path;
	const std::string &canonical_id = model.id;

	bool is_puller = false;
	{
		std::unique_lock<std::mutex> plk(env.pull_mu);
		while (env.pulling_models.count(canonical_id) != 0u)
			env.pull_cv.wait(plk);
		RouterConfig latest = env.server.copy_config();
		bool still_pending = false;
		for (const auto &entry : latest.models) {
			if (entry.id == canonical_id) {
				still_pending = entry.pending_pull;
				model_ref = entry.model;
				draft_model_ref = entry.draft_model;
				mtp_model_ref = entry.mtp_model;
				dflash2_model_ref = entry.dflash2_model;
				eagle3_model_ref = entry.eagle3_model;
				cur_model_path = entry.model_path;
				cur_draft_path = entry.draft_model_path;
				cur_mtp_path = entry.mtp_model_path;
				cur_dflash2_path = entry.dflash2_model_path;
				cur_eagle3_path = entry.eagle3_model_path;
				mmproj_ref = entry.mmproj;
				cur_mmproj_path = entry.mmproj_path;
				break;
			}
		}
		if (still_pending) {
			env.pulling_models.insert(canonical_id);
			is_puller = true;
		}
	}
	if (!is_puller)
		return true;

	const ActiveKeepAwake::Lease keep_awake_pull =
		env.keep_awake ? env.keep_awake->acquire_lease() : ActiveKeepAwake::Lease{};
	struct PullGuard {
		std::mutex &mu;
		std::condition_variable &cv;
		std::set<std::string> &set;
		std::string id;
		~PullGuard()
		{
			{
				std::lock_guard<std::mutex> lk(mu);
				set.erase(id);
			}
			cv.notify_all();
		}
	} guard{env.pull_mu, env.pull_cv, env.pulling_models, canonical_id};

	const std::string models_dir =
		cfg.models_dir.empty() ? default_models_dir() : cfg.models_dir;
	auto pull_if_unresolved = [&](const std::string &ref, const std::string &existing_path,
	                              std::string &out_path, std::string &perr) -> bool {
		if (ref.empty() || !existing_path.empty()) {
			out_path.clear();
			return true;
		}
		bool attempted = false;
		out_path = resolve_or_pull_model_arg(env.paths, ref, models_dir, true, &attempted,
		                                     &perr);
		return !out_path.empty();
	};

	std::string resolved_model, resolved_draft, resolved_mtp, resolved_dflash2, resolved_eagle3,
		resolved_mmproj, pull_err;
	if (!pull_if_unresolved(model_ref, cur_model_path, resolved_model, pull_err) ||
	    !pull_if_unresolved(draft_model_ref, cur_draft_path, resolved_draft, pull_err) ||
	    !pull_if_unresolved(mtp_model_ref, cur_mtp_path, resolved_mtp, pull_err) ||
	    !pull_if_unresolved(dflash2_model_ref, cur_dflash2_path, resolved_dflash2, pull_err) ||
	    !pull_if_unresolved(eagle3_model_ref, cur_eagle3_path, resolved_eagle3, pull_err) ||
	    !pull_if_unresolved(mmproj_ref, cur_mmproj_path, resolved_mmproj, pull_err)) {
		send_error_envelope(
			client_fd, 502, err_env, "server_error", "model_pull_failed", "api_error",
			pull_err.empty() ? ("failed to pull model '" + model_ref + "'") : pull_err,
			cors);
		return false;
	}

	std::string rerr;
	int rrc2 = 0;
	{
		std::lock_guard<std::mutex> rlk(env.reload_mu);
		RouterConfig updated = env.server.copy_config();
		for (auto &entry : updated.models) {
			if (entry.id == canonical_id) {
				if (entry.model_path.empty() && !resolved_model.empty())
					entry.model_path = resolved_model;
				if (entry.draft_model_path.empty() && !resolved_draft.empty())
					entry.draft_model_path = resolved_draft;
				if (entry.mtp_model_path.empty() && !resolved_mtp.empty())
					entry.mtp_model_path = resolved_mtp;
				if (entry.dflash2_model_path.empty() && !resolved_dflash2.empty())
					entry.dflash2_model_path = resolved_dflash2;
				if (entry.eagle3_model_path.empty() && !resolved_eagle3.empty())
					entry.eagle3_model_path = resolved_eagle3;
				if (entry.mmproj_path.empty() && !resolved_mmproj.empty())
					entry.mmproj_path = resolved_mmproj;
				entry.pending_pull = false;
				break;
			}
		}
		rrc2 = env.pool.reload_config(updated, &rerr);
		if (rrc2 == 0) {
			std::lock_guard<std::mutex> clk(env.cfg_mu);
			env.cfg_ref = updated;
		}
	}
	if (rrc2 != 0) {
		send_error_envelope(client_fd, 502, err_env, "server_error", "model_pull_failed",
		                    "api_error",
		                    rerr.empty() ? "failed to register pulled model" : rerr, cors);
		return false;
	}
	return true;
}

} /* namespace cinder::cli::router_internal */
