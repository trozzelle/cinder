/*
 * Cinder server: Ollama /api/chat and /api/generate handlers.
 */
#include "server/internal/server_impl.h"
#include "base/log.h"
#include "server/media_ingest.h"
#include "server/routes/server_ollama.h"
#include "server/routes/server_openai.h"
#include "text/tool_call.h"
#include <cerrno>
#include <cstring>

namespace cinder
{
using namespace server_internal;

void CinderServer::run_ollama_generation(int fd, OllamaGeneration &g,
                                         const http::HttpReplyContext &reply_ctx)
{
	/* think: true / false / an effort tier over the server's own --thinking-token-budget / --strict-thinking. */
	bool enable = opts_.default_enable_thinking;
	int32_t budget = opts_.thinking_token_budget;
	bool strict = opts_.strict_thinking;
	if (g.think.present) {
		if (!g.think.enabled || !g.think.effort.empty()) {
			const std::string_view effort = g.think.enabled
			                                        ? std::string_view(g.think.effort)
			                                        : std::string_view("none");
			const ReasoningEffortResolution r = resolve_reasoning_effort(effort);
			enable = r.enable_thinking;
			budget = r.budget_tokens;
			strict = r.strict_thinking;
		} else {
			enable = true; /* think: true keeps the server's own budget */
		}
	}
	const OllamaOptions &o = *g.options;
	g.spec.enable_thinking = enable;
	g.spec.has_thinking_override = true;
	g.spec.thinking_budget_tokens = budget;
	g.spec.strict_thinking_override = strict;
	g.spec.max_tokens = o.num_predict > 0 ? static_cast<uint32_t>(o.num_predict) : 0u;
	g.spec.temperature = o.temperature;
	g.spec.top_p = o.top_p;
	g.spec.top_k = o.top_k;
	g.spec.stop_sequences = &o.stop;
	g.spec.ollama_options = g.options;
	g.spec.preparsed_loras = &g.loras;
	g.spec.preparsed_has_explicit_loras = g.has_explicit_loras;
	g.spec.client_fd = fd;
	g.spec.headers = g.headers;

	PreparedGenerationIntake prep;
	std::string perr;
	if (const int code = prepare_generation_intake(g.spec, prep, perr); code != 0) {
		send_ollama_error(fd, code, perr, reply_ctx);
		return;
	}
	const std::shared_ptr<PendingJob> job = prep.job();

	SseStream nd{fd, job->cancel_flag, reply_ctx};
	nd.content_type = "application/x-ndjson";
	OllamaChunk whole; /* what a non-streamed reply carries */
	auto emit = [&](OllamaChunk c) {
		c.model = g.model;
		c.created_at = format_ollama_timestamp(wall_clock_ns());
		(void)nd.send_raw(
			(g.chat ? format_ollama_chat_chunk(c) : format_ollama_generate_chunk(c)) +
			"\n");
	};
	/* A failure is an HTTP error until the first line has gone out, an in-band {"error"} line after. */
	auto fail = [&](int code, const std::string &msg) {
		if (!nd.started) {
			send_ollama_error(fd, code, msg, reply_ctx);
		} else {
			(void)nd.send_raw(format_ollama_error(msg) + "\n");
			nd.finish_eof();
		}
	};
	ServerOutputRouter router(
		prep.split_reasoning, prep.tools_active, prep.tool_format, g.spec.tools,
		prep.constraint() != nullptr,
		/*parallel_calls=*/true,
		ServerOutputRouter::SingleSink{[&](const std::string &t) {
						       if (g.stream) {
							       OllamaChunk c;
							       c.thinking = t;
							       emit(std::move(c));
						       } else {
							       whole.thinking += t;
						       }
					       },
	                                       [&](const std::string &t) {
						       if (g.stream) {
							       OllamaChunk c;
							       c.content = t;
							       emit(std::move(c));
						       } else {
							       whole.content += t;
						       }
					       },
	                                       [&](const ParsedToolCall &tc) {
						       if (g.stream) {
							       OllamaChunk c;
							       c.tool_calls.push_back(tc);
							       emit(std::move(c));
						       } else {
							       whole.tool_calls.push_back(tc);
						       }
					       },
	                                       {}});
	if (!prep.scope_err.edit_reply_prefix.empty())
		router.prime(engine_.tokenizer(), prep.scope_err.edit_reply_prefix);

	job->on_token = [&](int32_t tok_id, const std::string &piece) {
		if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
			return;
		if (http::peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			nd.ok = false;
			return;
		}
		router.feed(piece);
	};

	/* enqueue_and_wait polls the peer every 25 ms while the job is queued or prefilling, writing nothing, and
	 * cancels the job on hang-up. */
	std::string reject_msg;
	if (int rej = enqueue_and_wait(fd, job, reject_msg); rej != 0) {
		send_ollama_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                  reply_ctx);
		return;
	}
	if (job->cancel_flag.load(std::memory_order_relaxed) || !nd.ok) {
		nd.finish_eof(); /* the client went away (or stopped reading) */
		return;
	}
	if (job->stats.cancelled || job->rc != 0) {
		const int err_rc = (job->rc != 0) ? job->rc : -ECANCELED;
		const HttpErrorResult er =
			map_engine_rc_to_http(err_rc, ErrorRouteKind::Generation, job->err);
		fail(er.status, er.message);
		return;
	}
	if (prep.constraint() && prep.constraint()->overflowed()) {
		fail(500, "the format / tool grammar exceeded the decoder's parse-state limit; "
		          "simplify the schema "
		          "(fewer anyOf branches or optional properties)");
		return;
	}

	router.finish();
	const RunStats &st = job->stats;
	if (const size_t n_calls = router.tool_calls(); n_calls > 0u)
		tool_calls_total_.fetch_add(n_calls, std::memory_order_relaxed);
	OllamaChunk &done =
		whole; /* streamed: nothing was collected, so this is just the closing line */
	done.done = true;
	const char *fin = compute_finish_reason(job->req, st, engine_.tokenizer());
	done.done_reason = (std::strcmp(fin, "length") == 0) ? "length" : "stop";
	done.timings.total_duration = ns_since(g.t_start);
	done.timings.load_duration = g.load_ns;
	done.timings.prompt_eval_count = st.prompt_tokens;
	done.timings.prompt_eval_duration = static_cast<int64_t>(st.prefill_ms * 1.0e6);
	done.timings.eval_count = st.generated_tokens;
	done.timings.eval_duration = static_cast<int64_t>(st.decode_ms * 1.0e6);
	if (g.stream) {
		emit(done);
		nd.finish_eof();
		return;
	}
	record_req_log_model(fd, g.model, g.stream);
	record_req_log_finish_reason(fd, done.done_reason);
	done.model = g.model;
	done.created_at = format_ollama_timestamp(wall_clock_ns());
	send_http_response(fd, 200, "application/json",
	                   g.chat ? format_ollama_chat_chunk(done)
	                          : format_ollama_generate_chunk(done),
	                   reply_ctx);
}

/*
 * Ollama's empty "unload" request ({"model": ..., "keep_alive": 0} with no messages / prompt). Answers it without
 * waking a dormant engine. Returns true when the request was fully handled (reply sent), false when it is an ordinary
 * request the caller must continue serving.
 */
bool CinderServer::handle_ollama_lifecycle_unload(int fd, const JsonValue &j, bool chat,
                                                  const http::HttpReplyContext &reply_ctx)
{
	const JsonValue *kav = j.find("keep_alive");
	if (!kav)
		return false;
	OllamaKeepAlive ka;
	std::string kerr;
	if (parse_ollama_keep_alive(*kav, ka, kerr) != 0) {
		send_ollama_error(fd, 400, kerr, reply_ctx);
		return true;
	}
	bool empty;
	if (chat) {
		const JsonValue *m = j.find("messages");
		empty = !m || m->is_null() || (m->is_array() && m->as_array().empty());
	} else {
		const JsonValue *pr = j.find("prompt");
		const JsonValue *im = j.find("images");
		empty = (!pr || pr->is_null() || (pr->is_string() && pr->as_string().empty())) &&
		        (!im || im->is_null() || (im->is_array() && im->as_array().empty()));
	}
	if (!empty || !ka.unload_now)
		return false;
	const Phase ph = phase_.load(std::memory_order_acquire);
	if (ph == Phase::Failed) {
		std::string why = "server not ready";
		{
			std::lock_guard<std::mutex> lk(phase_mu_);
			if (!init_error_.empty())
				why += ": " + init_error_;
		}
		send_ollama_error(fd, 503, why, reply_ctx);
		return true;
	}
	if (ph == Phase::Ready || ph == Phase::Loading)
		apply_keep_alive(ka);
	const JsonValue *mv = j.find("model");
	const bool stream = [&]() {
		const JsonValue *s = j.find("stream");
		return !(s && s->is_bool() && !s->as_bool());
	}();
	OllamaChunk c;
	c.model = (mv && mv->is_string() && !mv->as_string().empty()) ? mv->as_string()
	                                                              : model_alias_;
	c.created_at = format_ollama_timestamp(wall_clock_ns());
	c.done = true;
	c.done_reason = "unload";
	send_http_response(fd, 200, stream ? "application/x-ndjson" : "application/json",
	                   (chat ? format_ollama_chat_chunk(c) : format_ollama_generate_chunk(c)) +
	                           (stream ? "\n" : ""),
	                   reply_ctx);
	return true;
}

static bool parse_ollama_probe_body(int fd, const std::string &body, JsonValue &j,
                                    const http::HttpReplyContext &reply_ctx)
{
	std::string perr;
	JsonParseOptions po;
	po.preserve_key_order = true;
	if (json_parse(body, j, &perr, po) != 0 || !j.is_object()) {
		send_ollama_error(fd, 400, perr.empty() ? "invalid JSON body" : perr, reply_ctx);
		return false;
	}
	return true;
}

void CinderServer::handle_ollama_chat(int fd, const std::string &body,
                                      const std::unordered_map<std::string, std::string> &headers,
                                      const http::HttpReplyContext &reply_ctx)
{
	OllamaGeneration g;
	g.t_start = std::chrono::steady_clock::now();
	JsonValue j;
	if (!parse_ollama_probe_body(fd, body, j, reply_ctx))
		return;
	if (handle_ollama_lifecycle_unload(fd, j, /*chat=*/true, reply_ctx))
		return;
	EngineLease lease;
	if (!acquire_ready_inference_lease(fd, lease, reply_ctx, ApiErrorStyle::Ollama))
		return;
	if (engine_.config().is_encoder_only()) {
		send_ollama_error(fd, 400, "model does not support text generation", reply_ctx);
		return;
	}
	g.load_ns = ns_since(g.t_start);
	OllamaChatRequest p;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	if (parse_ollama_chat_request(j, p, perr, engine_.has_vision() ? &media_opts : nullptr,
	                              kMaxRequestImages) != 0) {
		send_ollama_error(fd, 400, perr, reply_ctx);
		return;
	}
	{
		GenerateRequest lora_req;
		if (const int lcode = parse_request_lora_selection(j, lora_req, perr); lcode != 0) {
			send_ollama_error(fd, lcode, perr, reply_ctx);
			return;
		}
		g.loras = std::move(lora_req.loras);
		g.has_explicit_loras = lora_req.has_explicit_loras;
	}
	g.model = p.model.empty() ? model_alias_ : p.model;
	if (p.messages.empty()) {
		/* Ollama's "load the model" request: answer without generating. */
		OllamaChunk c;
		c.model = g.model;
		c.created_at = format_ollama_timestamp(wall_clock_ns());
		c.done = true;
		c.done_reason = "load";
		c.timings.load_duration = g.load_ns;
		c.timings.total_duration = ns_since(g.t_start);
		apply_keep_alive(p.keep_alive);
		send_http_response(fd, 200, p.stream ? "application/x-ndjson" : "application/json",
		                   format_ollama_chat_chunk(c) + (p.stream ? "\n" : ""), reply_ctx);
		return;
	}
	g.chat = true;
	g.stream = p.stream;
	g.options = &p.options;
	g.think = p.think;
	g.headers = &headers;
	g.spec.messages = &p.messages;
	g.spec.tools = &p.tools;
	g.spec.chat_tools = &p.chat_tools;
	g.spec.images = &p.images;
	g.spec.image_details = &p.image_details;
	if (p.format.kind == OllamaFormat::Kind::JsonObject) {
		g.spec.format.kind = OpenAiResponseFormat::Kind::JsonObject;
	} else if (p.format.kind == OllamaFormat::Kind::JsonSchema) {
		g.spec.format.kind = OpenAiResponseFormat::Kind::JsonSchema;
		g.spec.format.schema = &p.format.schema;
	}
	run_ollama_generation(fd, g, reply_ctx);
	apply_keep_alive(
		p.keep_alive); /* the lease is still held: a keep_alive of 0 unloads once it drops */
}

void CinderServer::handle_ollama_generate(
	int fd, const std::string &body,
	const std::unordered_map<std::string, std::string> &headers,
	const http::HttpReplyContext &reply_ctx)
{
	OllamaGeneration g;
	g.t_start = std::chrono::steady_clock::now();
	JsonValue j;
	if (!parse_ollama_probe_body(fd, body, j, reply_ctx))
		return;
	if (handle_ollama_lifecycle_unload(fd, j, /*chat=*/false, reply_ctx))
		return;
	EngineLease lease;
	if (!acquire_ready_inference_lease(fd, lease, reply_ctx, ApiErrorStyle::Ollama))
		return;
	if (engine_.config().is_encoder_only()) {
		send_ollama_error(fd, 400, "model does not support text generation", reply_ctx);
		return;
	}
	g.load_ns = ns_since(g.t_start);
	OllamaGenerateRequest p;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	if (parse_ollama_generate_request(j, p, perr, engine_.has_vision() ? &media_opts : nullptr,
	                                  kMaxRequestImages) != 0) {
		send_ollama_error(fd, 400, perr, reply_ctx);
		return;
	}
	{
		GenerateRequest lora_req;
		if (const int lcode = parse_request_lora_selection(j, lora_req, perr); lcode != 0) {
			send_ollama_error(fd, lcode, perr, reply_ctx);
			return;
		}
		g.loras = std::move(lora_req.loras);
		g.has_explicit_loras = lora_req.has_explicit_loras;
	}
	g.model = p.model.empty() ? model_alias_ : p.model;
	if (p.prompt.empty()) {
		OllamaChunk c;
		c.model = g.model;
		c.created_at = format_ollama_timestamp(wall_clock_ns());
		c.done = true;
		c.done_reason = "load";
		c.timings.load_duration = g.load_ns;
		c.timings.total_duration = ns_since(g.t_start);
		apply_keep_alive(p.keep_alive);
		send_http_response(fd, 200, p.stream ? "application/x-ndjson" : "application/json",
		                   format_ollama_generate_chunk(c) + (p.stream ? "\n" : ""),
		                   reply_ctx);
		return;
	}
	std::vector<ChatMessage> messages;
	const std::vector<ToolFunction> no_tools;
	if (!p.raw) {
		if (!p.system.empty())
			messages.push_back(ChatMessage{"system", p.system});
		ChatMessage um{"user", p.prompt};
		if (!p.images.empty()) {
			for (size_t k = 0u; k < p.images.size(); k++) {
				ChatContentPart part;
				part.kind = ChatContentPart::Kind::Image;
				part.image_index = k;
				um.parts.push_back(std::move(part));
			}
			ChatContentPart text;
			text.text = p.prompt;
			um.parts.push_back(std::move(text));
		}
		messages.push_back(std::move(um));
	}
	g.chat = false;
	g.stream = p.stream;
	g.options = &p.options;
	g.think = p.think;
	g.headers = &headers;
	g.spec.messages = &messages;
	g.spec.tools = &no_tools;
	g.spec.raw_prompt = p.raw ? &p.prompt : nullptr;
	g.spec.images = &p.images;
	g.spec.image_details = &p.image_details;
	if (p.format.kind == OllamaFormat::Kind::JsonObject) {
		g.spec.format.kind = OpenAiResponseFormat::Kind::JsonObject;
	} else if (p.format.kind == OllamaFormat::Kind::JsonSchema) {
		g.spec.format.kind = OpenAiResponseFormat::Kind::JsonSchema;
		g.spec.format.schema = &p.format.schema;
	}
	run_ollama_generation(fd, g, reply_ctx);
	apply_keep_alive(p.keep_alive);
}

} /* namespace cinder */
