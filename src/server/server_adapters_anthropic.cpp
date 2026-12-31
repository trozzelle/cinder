/*
 * Cinder server: Anthropic /v1/messages and /v1/messages/count_tokens handlers.
 */
#include "server/internal/server_impl.h"
#include "base/log.h"
#include "server/media_ingest.h"
#include "server/routes/server_anthropic.h"
#include "server/routes/server_openai.h"
#include "text/tool_call.h"
#include <cerrno>
#include <cstring>

namespace cinder
{
using namespace server_internal;

void CinderServer::handle_anthropic_messages(
	int fd, const std::string &body,
	const std::unordered_map<std::string, std::string> &headers,
	const http::HttpReplyContext &reply_ctx)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease, reply_ctx, ApiErrorStyle::Anthropic))
		return;
	if (engine_.config().is_encoder_only()) {
		send_anthropic_error(fd, 400, "model does not support text generation", reply_ctx);
		return;
	}
	AnthropicParseResult p;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	if (parse_anthropic_messages_request(j, p, perr,
	                                     engine_.has_vision() ? &media_opts : nullptr,
	                                     kMaxRequestImages) != 0) {
		send_anthropic_error(fd, 400, perr, reply_ctx);
		return;
	}

	GenerationIntakeSpec spec;
	spec.messages = &p.messages;
	spec.tools = &p.tools;
	spec.chat_tools = &p.chat_tools;
	spec.tool_choice = p.tool_choice;
	spec.parallel_tool_calls = p.parallel_tool_calls;
	spec.enable_thinking = p.enable_thinking;
	spec.max_tokens = p.max_tokens;
	spec.temperature = p.temperature;
	spec.top_p = p.top_p;
	spec.top_k = p.top_k;
	spec.stop_sequences = &p.stop_sequences;
	spec.images = &p.images;
	spec.image_details = &p.image_details;
	OpenAiSamplerFields samplers;
	samplers.min_p = p.min_p;
	samplers.repeat_penalty = p.repeat_penalty;
	spec.samplers = &samplers;
	spec.thinking_budget_tokens = p.thinking_budget_tokens;
	spec.lora_json = &j;
	spec.client_fd = fd;
	spec.headers = &headers;
	PreparedGenerationIntake prep;
	if (const int code = prepare_generation_intake(spec, prep, perr); code != 0) {
		send_anthropic_error(fd, code, perr, reply_ctx);
		return;
	}
	const std::shared_ptr<PendingJob> job = prep.job();

	AnthropicMessageBuilder builder(make_anthropic_message_id(), model_alias_, p.stream,
	                                static_cast<uint32_t>(job->req.prompt_ids.size()));
	SseStream sse{fd, job->cancel_flag, reply_ctx};
	auto emit = [&](const std::string &frames) {
		if (!frames.empty())
			(void)sse.send_raw(frames);
	};
	/* A failure is an HTTP error until the first event has gone out, an in-band error event after. */
	auto fail = [&](int code, const std::string &msg) {
		if (!sse.started) {
			send_anthropic_error(fd, code, msg, reply_ctx);
		} else {
			emit(builder.error(anthropic_error_type_for_status(code), msg));
			sse.finish_eof();
		}
	};
	ServerOutputRouter router(
		prep.split_reasoning, prep.tools_active, prep.tool_format, &p.tools,
		prep.constraint() != nullptr, p.parallel_tool_calls,
		ServerOutputRouter::SingleSink{
			[&](const std::string &t) { emit(builder.add_thinking(t)); },
			[&](const std::string &t) { emit(builder.add_text(t)); },
			[&](const ParsedToolCall &c) {
				emit(builder.add_tool_use(make_anthropic_tool_use_id(), c.name,
		                                          c.arguments));
			},
			{}});
	if (!prep.scope_err.edit_reply_prefix.empty())
		router.prime(engine_.tokenizer(), prep.scope_err.edit_reply_prefix);

	job->on_token = [&](int32_t tok_id, const std::string &piece) {
		if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
			return;
		if (http::peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			sse.ok = false;
			return;
		}
		router.feed(piece);
	};

	if (p.stream)
		job->on_keepalive = [&]() {
			return sse.send_raw("event: ping\ndata: {\"type\":\"ping\"}\n\n");
		};

	std::string reject_msg;
	if (int rej = enqueue_and_wait(fd, job, reject_msg); rej != 0) {
		send_anthropic_error(fd, rej,
		                     !reject_msg.empty() ? reject_msg : "service unavailable",
		                     reply_ctx);
		return;
	}
	if (job->cancel_flag.load(std::memory_order_relaxed) || !sse.ok) {
		sse.finish_eof(); /* the client went away (or stopped reading) */
		return;
	}
	if (job->stats.cancelled || job->rc != 0) {
		const int err_rc = (job->rc != 0) ? job->rc : -ECANCELED;
		const HttpErrorResult er =
			map_engine_rc_to_http(err_rc, ErrorRouteKind::Generation, job->err);
		fail(er.status, er.message);
		return;
	}
	/* The grammar outgrew the matcher's state cap mid-decode: report it instead of an empty end_turn. */
	if (prep.constraint() && prep.constraint()->overflowed()) {
		fail(500, "the tool grammar exceeded the decoder's parse-state limit; simplify the "
		          "tool input_schema "
		          "(fewer anyOf branches or optional properties)");
		return;
	}

	router.finish();
	const RunStats &st = job->stats;
	const size_t n_calls = router.tool_calls();
	const bool hit_length =
		std::strcmp(compute_finish_reason(job->req, st, engine_.tokenizer()), "length") ==
		0;
	if (n_calls > 0u)
		tool_calls_total_.fetch_add(n_calls, std::memory_order_relaxed);
	const char *stop_reason =
		anthropic_stop_reason(hit_length, st.stopped_by_sequence, n_calls > 0u);
	const std::string stop_sequence =
		std::strcmp(stop_reason, "stop_sequence") == 0 ? st.matched_stop : std::string();
	const AnthropicUsage usage = anthropic_usage(st.prompt_tokens, st.cached_prompt_tokens,
	                                             st.cache_created_tokens, st.generated_tokens);
	record_req_log_model(fd, model_alias_, p.stream);
	record_req_log_finish_reason(fd, stop_reason);
	emit(builder.finish(stop_reason, stop_sequence, usage));
	if (p.stream) {
		sse.finish_eof();
		return;
	}
	send_http_response(fd, 200, "application/json",
	                   format_anthropic_message_response(builder.id(), model_alias_,
	                                                     builder.blocks(), stop_reason,
	                                                     stop_sequence, usage),
	                   reply_ctx);
}

void CinderServer::handle_anthropic_count_tokens(int fd, const std::string &body,
                                                 const http::HttpReplyContext &reply_ctx)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease, reply_ctx, ApiErrorStyle::Anthropic))
		return;
	AnthropicParseResult p;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	if (parse_anthropic_count_tokens_request(j, p, perr,
	                                         engine_.has_vision() ? &media_opts : nullptr,
	                                         kMaxRequestImages) != 0) {
		send_anthropic_error(fd, 400, perr, reply_ctx);
		return;
	}
	/* The prompt /v1/messages would feed the engine: the same template, tools and thinking flag. */
	const bool tools_active = !p.tools.empty() && p.tool_choice.mode != ToolChoiceMode::None;
	if (tools_active) {
		const ResolvedToolFormat resolved = resolve_tool_call_format(
			opts_.tool_call_parser, engine_.tokenizer().chat_template(),
			engine_.tokenizer(), engine_.config().arch);
		if (resolved.format == ToolCallFormat::None) {
			send_anthropic_error(
				fd, 400,
				"tool calling is not supported for this model's chat template",
				reply_ctx);
			return;
		}
	}
	std::vector<int32_t> ids;
	uint32_t sys_prefix_len = 0u;
	if (engine_.tokenizer().format_messages(
		    engine_.config().arch, p.messages, true, p.enable_thinking, ids,
		    &sys_prefix_len, tools_active ? &p.chat_tools : nullptr, nullptr, &perr) != 0) {
		send_anthropic_error(
			fd, 400, perr.empty() ? "failed to render chat template" : perr, reply_ctx);
		return;
	}
	if (!p.images.empty()) {
		/* Exact count from grid geometry alone: no ViT encode. */
		std::vector<VisionImageSpan> spans;
		if (expand_image_prompt(engine_.tokenizer(), engine_.vision_config(), p.images,
		                        p.image_details, ids, spans, perr) != 0) {
			send_anthropic_error(fd, 400, perr, reply_ctx);
			return;
		}
	}
	JsonValue root = JsonValue::make_object();
	root["input_tokens"] = static_cast<int64_t>(ids.size());
	send_http_response(fd, 200, "application/json", json_stringify(root), reply_ctx);
}

} /* namespace cinder */
