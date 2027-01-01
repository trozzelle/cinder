/*
 * Cinder server: POSIX accept loop, connection handling, and HTTP route dispatch.
 */
#include "server/internal/server_impl.h"
#include "base/log.h"
#include "server/routes/server_anthropic.h"
#include "server/routes/server_ollama.h"
#include "server/routes/server_responses.h"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace cinder
{
using namespace server_internal;

namespace
{
bool is_quiet_poll_path(std::string_view method, std::string_view path)
{
	if (method != "GET" && method != "HEAD")
		return false;
	return path == "/health" || path == "/v1/health" || path == "/v1/status" ||
	       path == "/metrics" || path == "/slots" || path == "/v1/models" ||
	       path == "/v1/logs" || path == "/v1/logs/stream" || path == "/api/version" ||
	       path == "/api/tags" || path == "/api/ps" || path.rfind("/scope/", 0u) == 0u;
}

bool is_prompt_payload_path(std::string_view method, std::string_view path)
{
	if (method != "POST")
		return false;
	return path == "/v1/chat/completions" || path == "/v1/completions" ||
	       path == "/v1/embeddings" || path == "/v1/rerank" || path == "/rerank" ||
	       path == "/v1/audio/speech" || path == "/v1/messages" ||
	       path == "/v1/messages/count_tokens" || path == "/v1/responses" ||
	       path == "/tokenize" || path == "/detokenize" || path == "/api/chat" ||
	       path == "/api/generate" || path == "/api/embed" || path == "/api/embeddings";
}

bool is_anthropic_path(std::string_view path)
{
	return path == "/v1/messages" || path == "/v1/messages/count_tokens";
}

bool is_ollama_path(const std::string &path)
{
	return path.rfind("/api/", 0u) == 0u;
}
} /* namespace */

void CinderServer::accept_loop()
{
	while (!stop_requested_.load(std::memory_order_acquire)) {
		struct pollfd pfds[2]{};
		pfds[0].fd = listen_sock_.fd;
		pfds[0].events = POLLIN;
		pfds[1].fd = wake_pipe_[0];
		pfds[1].events = POLLIN;

		int rc = ::poll(pfds, 2, -1);
		if (rc < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (pfds[1].revents & POLLIN) {
			char drain[32];
			(void)::read(wake_pipe_[0], drain, sizeof(drain));
			if (stop_requested_.load(std::memory_order_acquire))
				break;
		}
		if (pfds[0].revents & POLLIN) {
			int cfd = ::accept(listen_sock_.fd, nullptr, nullptr);
			if (cfd < 0)
				continue;
			(void)fcntl(cfd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
			int one = 1;
			(void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
			if (!listen_sock_.is_unix) {
				int nodelay = 1;
				(void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay,
				                 sizeof(nodelay));
			}
			struct timeval tv{};
			tv.tv_sec = 30;
			(void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
			(void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

			bool admitted = false;
			{
				std::lock_guard<std::mutex> lk(conn_mu_);
				if (!stop_requested_.load(std::memory_order_acquire) &&
				    active_conns_ < max_conns_) {
					active_conns_++;
					active_fds_.insert(cfd);
					admitted = true;
				}
			}
			if (!admitted) {
				send_json_error(cfd, 503, "too many concurrent connections",
				                http::HttpReplyContext{}, "service_unavailable");
				::close(cfd);
				continue;
			}

			try {
				std::thread([this, cfd]() {
					struct ConnGuard {
						CinderServer *self;
						int fd;
						~ConnGuard()
						{
							{
								std::lock_guard<std::mutex> lk(
									self->conn_mu_);
								self->active_fds_.erase(fd);
								::close(fd);
								self->active_conns_--;
							}
							self->conn_cv_.notify_all();
						}
					} guard{this, cfd};
					try {
						handle_connection(cfd);
					} catch (...) {
						/* Prevent uncaught client-induced exceptions (e.g. bad_alloc) from terminating daemon. */
					}
				}).detach();
			} catch (...) {
				{
					std::lock_guard<std::mutex> lk(conn_mu_);
					active_fds_.erase(cfd);
					active_conns_--;
				}
				conn_cv_.notify_all();
				send_json_error(cfd, 503, "unable to spawn connection handler",
				                http::HttpReplyContext{}, "service_unavailable");
				::close(cfd);
			}
		}
	}
}

void CinderServer::handle_connection(int fd)
{
	http::HttpRequest req;
	const bool vision_capable = (opts_.engine.vision_gpu != VisionGpuChoice::Disabled) &&
	                            vision_capable_.load(std::memory_order_acquire);
	const bool audio_capable = audio_capable_.load(std::memory_order_acquire) ||
	                           audio_vlm_capable_.load(std::memory_order_acquire);
	int rrc = http::read_http_request(
		fd, req, compute_max_http_body_bytes(opts_.engine, vision_capable, audio_capable));
	if (rrc < 0)
		return;

	std::string incoming_req_id;
	if (auto it = req.headers.find("x-request-id"); it != req.headers.end())
		incoming_req_id = it->second;
	const std::string req_id = log::sanitize_or_generate_request_id(incoming_req_id);
	RequestLogScope req_log(fd, req.method.empty() ? "UNKNOWN" : req.method,
	                        req.path.empty() ? "/" : req.path, req_id);
	req_log.ctx.quiet_poll = is_quiet_poll_path(req.method, req.path);
	if (log::log_prompts_enabled() && is_prompt_payload_path(req.method, req.path) &&
	    !req.body.empty()) {
		req_log.ctx.input_payload = log::redact_secrets(req.body);
	}

	http::HttpReplyContext reply_ctx{};
	reply_ctx.request_id = req_id;

	if (rrc > 0) {
		/* The request line may have named the endpoint already: its clients expect its own error envelope. */
		http::HttpReplyContext err_ctx{};
		err_ctx.request_id = req_id;
		if (is_anthropic_path(req.path))
			send_anthropic_error(fd, rrc, http::http_status_text(rrc), err_ctx);
		else if (is_ollama_path(req.path))
			send_ollama_error(fd, rrc, http::http_status_text(rrc), err_ctx);
		else
			send_json_error(fd, rrc, http::http_status_text(rrc), err_ctx);
		return;
	}

	/* Scope routes enforce their own strict loopback peer + Host + Origin + Sec-Fetch-Site gate
	 * (including OPTIONS preflight) and never inherit --cors-origin. */
	if (req.path.rfind("/scope/", 0u) == 0u) {
		req_log.ctx.suppress = true; /* ScopeServer writes directly to fd */
		/* Scope routes read the engine, so a resident one is pinned for the request. The live stream never touches
		 * the engine and stays open indefinitely: it must not keep an idle engine from being released, and it stays
		 * available while the model is listed (dormant or reloading) so a subscriber sees the requests that wake it. */
		EngineLease lease;
		const bool is_live = req.path == "/scope/api/live";
		const bool pinned = !is_live && acquire_engine_lease(lease, /*wake=*/false);
		scope::ScopeStatusSnapshot snap;
		snap.ready = pinned || (is_live && model_listed());
		snap.model_name = model_alias_;
		snap.active_requests = active_requests_.load(std::memory_order_relaxed);
		if (pinned) {
			snap.reasoning = reasoning_enabled_for_model();
			if (snap.reasoning)
				snap.thinking_format =
					(opts_.reasoning_format == ReasoningFormat::DeepSeek)
						? "deepseek"
						: "qwen";
		}
		if (scope_server_)
			scope_server_->handle_http(fd, req.method, req.path, req.query, req.body,
			                           snap, stop_requested_, req.headers);
		return;
	}

	bool origin_rejected = false;
	http::evaluate_cors_policy(req.headers, cors_cfg_, /*allow_scope_hdr=*/true,
	                           /*is_preflight=*/(req.method == "OPTIONS"), reply_ctx,
	                           origin_rejected);

	auto send_forbidden = [&](const std::string &msg) {
		http::HttpReplyContext err_ctx{};
		err_ctx.request_id = req_id;
		if (is_anthropic_path(req.path))
			send_anthropic_error(fd, 403, msg, err_ctx);
		else if (is_ollama_path(req.path))
			send_ollama_error(fd, 403, msg, err_ctx);
		else
			send_json_error(fd, 403, msg, err_ctx, "forbidden");
	};
	/* Block DNS rebinding on loopback listeners (when a non-loopback Host header is sent). */
	if (bound_loopback_) {
		if (auto hit = req.headers.find("host");
		    hit != req.headers.end() && !http::is_loopback_host_header(hit->second)) {
			send_forbidden("non-loopback Host header rejected on loopback listener");
			return;
		}
	}

	if (req.method == "OPTIONS") {
		if (origin_rejected) {
			send_forbidden("origin not allowed by CORS policy");
			return;
		}
		reply_ctx.is_preflight = true;
		send_http_response(fd, 204, "text/plain", "", reply_ctx);
		return;
	}

	/* Reject cross-origin/cross-site browser mutations (stops simple-request CSRF even without preflight). */
	if (req.method == "POST" || req.method == "DELETE") {
		if (origin_rejected) {
			send_forbidden("origin not allowed by CORS policy");
			return;
		}
		if (!cors_cfg_.wildcard && cors_cfg_.allowed.empty() &&
		    http::is_cross_site_fetch(req.headers)) {
			send_forbidden("cross-site browser " + req.method + " rejected");
			return;
		}
	}

	auto require_method = [&](const char *expected) -> bool {
		if (req.method != expected) {
			if (is_ollama_path(req.path))
				send_ollama_error(fd, 405, "method not allowed", reply_ctx);
			else
				send_json_error(fd, 405, "method not allowed", reply_ctx);
			return false;
		}
		return true;
	};

	if (req.path == "/health" || req.path == "/v1/health") {
		if (!require_method("GET"))
			return;
		int code = 200;
		std::string body = format_health_json(code);
		send_http_response(fd, code, "application/json", body, reply_ctx);
		return;
	}
	if (webui_cfg_.enabled && (req.method == "GET" || req.method == "HEAD") &&
	    !webui::is_api_path(req.path)) {
		const webui::StaticServeResult sr =
			webui::try_serve_static(webui_cfg_, req.method, req.path, req.headers);
		if (sr.handled) {
			req_log.ctx.quiet_poll = true;
			record_req_log_status(fd, sr.status);
			webui::send_static_response(fd, sr, reply_ctx);
			return;
		}
	}
	if (!opts_.api_key.empty() && !http::verify_request_api_key(req.headers, opts_.api_key)) {
		if (is_anthropic_path(req.path))
			send_anthropic_error(fd, 401, "invalid or missing API key", reply_ctx);
		else if (is_ollama_path(req.path))
			send_ollama_error(fd, 401, "invalid or missing API key", reply_ctx);
		else
			send_json_error(fd, 401, "invalid or missing API key", reply_ctx,
			                "authentication_error");
		return;
	}
	if (req.path == "/v1/models") {
		if (!require_method("GET"))
			return;
		/* The model list is served without waking a dormant model, so vision facts appear only while it is resident. */
		JsonValue root;
		JsonParseOptions mo;
		mo.preserve_key_order = true;
		if (json_parse(format_models_json(), root, nullptr, mo) != 0 || !root.is_object()) {
			send_json_error(fd, 500, "internal error building the model list",
			                reply_ctx);
			return;
		}
		{
			EngineLease lease;
			const bool resident = acquire_engine_lease(lease, /*wake=*/false);
			const bool is_audio = audio_capable_.load(std::memory_order_acquire);
			const bool is_tts = tts_capable_.load(std::memory_order_acquire);
			const bool is_dedicated = is_audio || is_tts;
			auto &arr = root["data"].as_array();
			for (JsonValue &m : arr) {
				m["audio"] = is_audio;
				m["tts"] = is_tts;
				add_vision_fields(m,
				                  (resident && !is_dedicated) ? &engine_ : nullptr);
			}
			if (!is_dedicated && !arr.empty() && model_listed()) {
				std::vector<LoadedLoraInfo> loras;
				if (resident) {
					loras = engine_.list_loras();
				} else {
					std::lock_guard<std::mutex> mlk(meta_mu_);
					loras = cached_loras_;
				}
				const JsonValue base_entry = arr[0];
				for (const LoadedLoraInfo &li : loras) {
					if (li.draining || li.name.rfind("__default_", 0u) == 0u)
						continue;
					JsonValue lm = base_entry;
					lm["id"] = model_alias_ + ":" + li.name;
					lm["parent"] = model_alias_;
					lm["lora"] = li.name;
					arr.push_back(std::move(lm));
				}
			}
		}
		send_http_response(fd, 200, "application/json", json_stringify(root), reply_ctx);
		return;
	}
	if (req.path == "/v1/loras") {
		if (req.method == "GET") {
			handle_loras_list(fd, reply_ctx);
			return;
		}
		if (req.method == "POST") {
			handle_loras_load(fd, req.body, req.headers, reply_ctx);
			return;
		}
		send_json_error(fd, 405, "method not allowed", reply_ctx, "invalid_request_error");
		return;
	}
	if (req.path.size() > 10u && req.path.compare(0u, 10u, "/v1/loras/") == 0) {
		if (!require_method("DELETE"))
			return;
		handle_loras_delete(fd, req.path.substr(10u), req.headers, reply_ctx);
		return;
	}
	if (req.path == "/v1/status") {
		if (!require_method("GET"))
			return;
		std::string json;
		{
			EngineLease lease;
			json = format_status_json(acquire_engine_lease(lease, /*wake=*/false));
		}
		send_http_response(fd, 200, "application/json", json, reply_ctx);
		return;
	}
	if (req.path == "/v1/logs") {
		if (!require_method("GET"))
			return;
		handle_logs_list(fd, req.query, req.headers, reply_ctx);
		return;
	}
	if (req.path == "/v1/logs/stream") {
		if (!require_method("GET"))
			return;
		handle_logs_stream(fd, req.query, req.headers, reply_ctx);
		return;
	}
	if (req.path == "/v1/logs/config") {
		if (!require_method("POST"))
			return;
		handle_logs_config(fd, req.body, req.headers, reply_ctx);
		return;
	}
	if (req.path == "/metrics") {
		if (!require_method("GET"))
			return;
		std::string text;
		{
			EngineLease lease;
			text = format_metrics(acquire_engine_lease(lease, /*wake=*/false));
		}
		send_http_response(fd, 200, "text/plain; version=0.0.4; charset=utf-8", text,
		                   reply_ctx);
		return;
	}
	if (req.path == "/v1/memory/release") {
		if (!require_method("POST"))
			return;
		std::string msg;
		const int code = request_memory_release(msg);
		if (code == 0) {
			JsonValue root = JsonValue::make_object();
			root["status"] = "released";
			send_http_response(fd, 200, "application/json", json_stringify(root),
			                   reply_ctx);
		} else {
			send_json_error(fd, code, msg, reply_ctx,
			                code == 409 ? "conflict" : "service_unavailable");
		}
		return;
	}
	if (req.path == "/v1/chat/completions") {
		if (!require_method("POST"))
			return;
		handle_chat_completions(fd, req.body, req.headers, reply_ctx);
		return;
	}
	if (req.path == "/v1/completions") {
		if (!require_method("POST"))
			return;
		handle_completions(fd, req.body, req.headers, reply_ctx);
		return;
	}
	if (req.path == "/v1/embeddings") {
		if (!require_method("POST"))
			return;
		handle_embeddings(fd, req.body, reply_ctx);
		return;
	}
	if (req.path == "/v1/rerank" || req.path == "/rerank") {
		if (!require_method("POST"))
			return;
		handle_rerank(fd, req.body, reply_ctx);
		return;
	}
	if (req.path == "/v1/audio/transcriptions" || req.path == "/v1/audio/translations") {
		if (!require_method("POST"))
			return;
		handle_audio_transcription(fd, req.body, req.headers,
		                           req.path == "/v1/audio/translations", reply_ctx);
		return;
	}
	if (req.path == "/v1/audio/speech") {
		if (!require_method("POST"))
			return;
		handle_audio_speech(fd, req.body, req.headers, reply_ctx);
		return;
	}
	if (req.path == "/v1/audio/voices") {
		if (req.method == "GET") {
			handle_audio_voices_list(fd, reply_ctx);
			return;
		}
		if (req.method == "POST") {
			handle_audio_voices_create(fd, req.body, req.headers, reply_ctx);
			return;
		}
		send_json_error(fd, 405, "method not allowed", reply_ctx, "invalid_request_error");
		return;
	}
	if (req.path.size() > std::strlen("/v1/audio/voices/") &&
	    req.path.compare(0u, std::strlen("/v1/audio/voices/"), "/v1/audio/voices/") == 0) {
		if (req.method != "DELETE") {
			send_json_error(fd, 405, "method not allowed", reply_ctx,
			                "invalid_request_error");
			return;
		}
		handle_audio_voices_delete(fd, req.path.substr(std::strlen("/v1/audio/voices/")),
		                           reply_ctx);
		return;
	}
	if (req.path == "/v1/messages") {
		if (req.method != "POST") {
			send_anthropic_error(fd, 405, "method not allowed", reply_ctx);
			return;
		}
		handle_anthropic_messages(fd, req.body, req.headers, reply_ctx);
		return;
	}
	if (req.path == "/v1/messages/count_tokens") {
		if (req.method != "POST") {
			send_anthropic_error(fd, 405, "method not allowed", reply_ctx);
			return;
		}
		handle_anthropic_count_tokens(fd, req.body, reply_ctx);
		return;
	}
	if (req.path == "/tokenize") {
		if (!require_method("POST"))
			return;
		handle_tokenize(fd, req.body, reply_ctx);
		return;
	}
	if (req.path == "/detokenize") {
		if (!require_method("POST"))
			return;
		handle_detokenize(fd, req.body, reply_ctx);
		return;
	}
	if (req.path == "/slots") {
		if (!require_method("GET"))
			return;
		handle_slots_list(fd, reply_ctx);
		return;
	}
	if (req.path.size() > 7u && req.path.compare(0u, 7u, "/slots/") == 0) {
		if (!require_method("POST"))
			return;
		handle_slot_action(fd, req.path.substr(7u), req.query, req.body, reply_ctx);
		return;
	}
	if (req.path == "/v1/responses") {
		if (!require_method("POST"))
			return;
		handle_responses(fd, req.body, req.headers, reply_ctx);
		return;
	}
	if (req.path.size() > 14u && req.path.compare(0u, 14u, "/v1/responses/") == 0) {
		const std::string rest = req.path.substr(14u);
		const size_t slash = rest.find('/');
		if (slash == std::string::npos) {
			if (req.method == "GET") {
				handle_responses_get(fd, rest, reply_ctx);
				return;
			}
			if (req.method == "DELETE") {
				handle_responses_delete(fd, rest, reply_ctx);
				return;
			}
			send_json_error(fd, 405, "method not allowed", reply_ctx,
			                "invalid_request_error");
			return;
		}
		if (rest.substr(slash) == "/input_items" && slash > 0u) {
			if (!require_method("GET"))
				return;
			handle_responses_input_items(fd, rest.substr(0u, slash), req.query,
			                             reply_ctx);
			return;
		}
	}

	if (is_ollama_path(req.path)) {
		const bool get_route = req.path == "/api/version" || req.path == "/api/tags" ||
		                       req.path == "/api/ps";
		const bool post_route = req.path == "/api/show" || req.path == "/api/chat" ||
		                        req.path == "/api/generate" || req.path == "/api/embed" ||
		                        req.path == "/api/embeddings";
		const bool router_only_post = req.path == "/api/pull" || req.path == "/api/copy" ||
		                              req.path == "/api/create";
		const bool router_only_delete = (req.path == "/api/delete");
		if (!get_route && !post_route && !router_only_post && !router_only_delete) {
			send_ollama_error(fd, 404, "unknown endpoint: " + req.path, reply_ctx);
			return;
		}
		if (!require_method(get_route ? "GET" : (router_only_delete ? "DELETE" : "POST")))
			return;
		if (router_only_post || router_only_delete) {
			send_ollama_error(
				fd, 501, req.path + " requires router mode (cinder serve --router)",
				reply_ctx);
			return;
		}
		if (req.path == "/api/version")
			send_http_response(fd, 200, "application/json",
			                   format_ollama_version(ollama_default_version()),
			                   reply_ctx);
		else if (req.path == "/api/tags")
			handle_ollama_tags(fd, reply_ctx);
		else if (req.path == "/api/ps")
			handle_ollama_ps(fd, reply_ctx);
		else if (req.path == "/api/show")
			handle_ollama_show(fd, req.body, reply_ctx);
		else if (req.path == "/api/chat")
			handle_ollama_chat(fd, req.body, req.headers, reply_ctx);
		else if (req.path == "/api/generate")
			handle_ollama_generate(fd, req.body, req.headers, reply_ctx);
		else
			handle_ollama_embed(fd, req.body, /*legacy=*/req.path == "/api/embeddings",
			                    reply_ctx);
		return;
	}

	send_json_error(fd, 404, "unknown endpoint: " + req.path, reply_ctx);
}

} /* namespace cinder */
