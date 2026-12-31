/*
 * Cinder server: /v1/chat/completions handler.
 */
#include "server/internal/server_impl.h"
#include "base/log.h"
#include "server/media_ingest.h"
#include "server/routes/server_openai.h"
#include "text/grammar_gbnf.h"
#include "text/tool_call.h"
#include <cstring>

namespace cinder
{
using namespace server_internal;

void CinderServer::handle_chat_completions(
	int fd, const std::string &body,
	const std::unordered_map<std::string, std::string> &headers,
	const http::HttpReplyContext &reply_ctx)
{
	JsonValue j;
	EngineLease lease;
	if (!parse_ready_json_request(fd, body, j, lease, reply_ctx))
		return;
	if (engine_.config().is_encoder_only()) {
		send_json_error(fd, 400, "model does not support text generation", reply_ctx);
		return;
	}

	OpenAiChatRequest parsed;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	const VideoLoadOptions video_opts = make_video_options(opts_.engine);
	const bool native_vid =
		engine_.has_vision() && vision_uses_native_video(engine_.vision_config());
	const AudioDecodeOptions audio_vlm_opts =
		make_vlm_audio_options(engine_.audio_vlm_config());
	const uint32_t default_max_tokens =
		opts_.engine.max_tokens > 0u ? opts_.engine.max_tokens : 256u;
	if (parse_openai_chat_request(
		    j, engine_.max_batch_slots(), engine_.config().vocab_size, default_max_tokens,
		    opts_.default_enable_thinking, engine_.has_vision() ? &media_opts : nullptr,
		    engine_.has_vision() ? &video_opts : nullptr, native_vid,
		    engine_.has_audio_vlm() ? &audio_vlm_opts : nullptr, parsed, perr) != 0) {
		send_json_error(fd, 400, perr, reply_ctx);
		return;
	}

	const uint64_t comp_seq = ++req_id_counter_;
	const std::string comp_id = "chatcmpl-" + std::to_string(comp_seq);
	const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

	GenerationIntakeSpec spec;
	spec.messages = &parsed.messages;
	spec.tools = &parsed.tools;
	if (!parsed.chat_tools.is_null())
		spec.chat_tools = &parsed.chat_tools;
	if (parsed.has_chat_template_kwargs)
		spec.chat_template_kwargs = &parsed.chat_template_kwargs;
	spec.tool_choice = parsed.tool_choice;
	spec.parallel_tool_calls = parsed.parallel_tool_calls;
	spec.format.kind = parsed.response_format.kind;
	if (parsed.response_format.kind == OpenAiResponseFormat::Kind::JsonSchema)
		spec.format.schema = &parsed.response_format.schema;
	spec.enable_thinking = parsed.enable_thinking;
	spec.openai_sampling = &parsed.sampling;
	spec.thinking_budget_tokens = parsed.thinking.budget_tokens;
	spec.reasoning_effort = parsed.thinking.effort;
	spec.images = &parsed.media.images;
	spec.image_details = &parsed.media.details;
	spec.videos = &parsed.media.videos;
	spec.video_details = &parsed.media.video_details;
	spec.audios = &parsed.media.audios;
	spec.prompt_cache_key = parsed.extras.prompt_cache_key;
	spec.preferred_slot = parsed.extras.id_slot;
	spec.gbnf_grammar = parsed.extras.grammar;
	spec.n = parsed.extras.n;
	spec.request_seq = comp_seq;
	spec.has_prediction = parsed.extras.has_prediction;
	spec.prediction_text = parsed.extras.prediction_text;
	spec.lora_json = &j;
	spec.client_fd = fd;
	spec.headers = &headers;

	PreparedGenerationIntake intake;
	if (const int code = prepare_generation_intake(spec, intake, perr); code != 0) {
		send_json_error(fd, code, perr, reply_ctx,
		                code == 404 ? "not_found_error" : "invalid_request_error");
		return;
	}

	const uint32_t n_choices = static_cast<uint32_t>(intake.jobs.size());
	const bool stream = parsed.stream;
	const bool include_usage = parsed.include_usage;
	const bool tools_active = intake.tools_active;
	const bool parallel_calls = parsed.parallel_tool_calls;
	const bool split_reason = intake.split_reasoning;

	struct ChatChoiceOutput {
		std::vector<ParsedToolCall> tool_calls;
		std::vector<std::string> tool_call_ids;
		std::string full_reasoning;
		std::string full_content;
		bool sent_role = false;
		std::vector<OpenAiLogprobItem> lp_all;
		std::vector<OpenAiLogprobItem> lp_pending;
	};
	std::vector<ChatChoiceOutput> choice_out(n_choices);

	std::atomic<bool> sse_cancel{false};
	SseStream sse{fd, sse_cancel, reply_ctx};
	auto cancel_all_jobs = [&]() {
		sse_cancel.store(true, std::memory_order_relaxed);
		for (auto &jp : intake.jobs)
			jp->cancel_flag.store(true, std::memory_order_relaxed);
	};

	auto send_sse_delta = [&](uint32_t ci, const std::string &reasoning,
	                          const std::string &content, const char *finish_reason,
	                          const JsonValue *usage_obj,
	                          const JsonValue *tool_calls = nullptr) {
		if (!sse.ok)
			return;
		auto &co = choice_out[ci];
		const bool send_role = (usage_obj == nullptr) && !co.sent_role;
		if (send_role)
			co.sent_role = true;
		const JsonValue chunk = make_openai_chat_chunk(
			comp_id, created_ts, model_alias_, ci, send_role, reasoning, content,
			finish_reason, usage_obj, tool_calls, &engine_.tokenizer(),
			usage_obj == nullptr ? &co.lp_pending : nullptr);
		if (usage_obj == nullptr)
			co.lp_pending.clear();
		(void)sse.send_json(chunk);
		if (!sse.ok)
			cancel_all_jobs();
	};

	ServerOutputRouter::Sink router_sink;
	router_sink.tool_call = [&](uint32_t ci, const ParsedToolCall &c) {
		auto &co = choice_out[ci];
		const std::string call_id = make_tool_call_id();
		const int64_t call_idx = static_cast<int64_t>(co.tool_calls.size());
		co.tool_calls.push_back(c);
		co.tool_call_ids.push_back(call_id);
		if (stream) {
			JsonValue arr = JsonValue::make_array();
			arr.push_back(
				format_openai_tool_call(co.tool_calls.back(), call_id, call_idx));
			send_sse_delta(ci, "", "", nullptr, nullptr, &arr);
		}
	};
	router_sink.logprob = [&](uint32_t ci, OpenAiLogprobItem lp) {
		if (stream)
			choice_out[ci].lp_pending.push_back(std::move(lp));
		else
			choice_out[ci].lp_all.push_back(std::move(lp));
	};
	router_sink.delta = [&](uint32_t ci, const std::string &r, const std::string &t) {
		if (stream) {
			send_sse_delta(ci, r, t, nullptr, nullptr);
		} else {
			choice_out[ci].full_reasoning.append(r);
			choice_out[ci].full_content.append(t);
		}
	};

	ServerOutputRouter router(n_choices, split_reason, tools_active, intake.tool_format,
	                          &parsed.tools, intake.grammar != nullptr, parallel_calls,
	                          std::move(router_sink));
	if (!intake.scope_err.edit_reply_prefix.empty())
		router.prime(0u, engine_.tokenizer(), intake.scope_err.edit_reply_prefix);

	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		intake.jobs[ci]->on_logprob = [&, ci](int32_t, const TokenLogprob &lp) {
			router.feed_logprob(ci, OpenAiLogprobItem{lp.token_id, lp.logprob, lp.top});
		};
		intake.jobs[ci]->on_token = [&, ci](int32_t tok_id, const std::string &piece) {
			if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
				return;
			if (http::peer_disconnected(fd)) {
				sse.ok = false;
				cancel_all_jobs();
				return;
			}
			router.feed(ci, piece);
		};
	}

	std::function<bool()> ka_fn;
	if (stream) {
		ka_fn = [&]() {
			const bool ok = sse.send_keepalive_comment();
			if (!ok)
				cancel_all_jobs();
			return ok;
		};
		if (parsed.return_progress) {
			intake.jobs[0]->on_prefill =
				[&](const PrefillEvent &ev,
			            std::chrono::steady_clock::time_point queued_at) {
					JsonValue chunk = make_openai_chat_chunk(
						comp_id, created_ts, model_alias_, 0u, false, "",
						"", nullptr, nullptr, nullptr, nullptr, nullptr);
					chunk["prompt_progress"] = format_openai_prompt_progress(
						ev.total, ev.cached, ev.processed,
						std::chrono::duration<double, std::milli>(ev.at -
				                                                          queued_at)
							.count());
					if (!sse.send_json(chunk))
						cancel_all_jobs();
				};
		}
	}

	std::string reject_msg;
	if (int rej = enqueue_and_wait_many(fd, intake.jobs, reject_msg, ka_fn); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                reply_ctx, "service_unavailable");
		return;
	}

	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		const auto &jp = intake.jobs[ci];
		if (jp->stats.cancelled || jp->cancel_flag.load(std::memory_order_relaxed) ||
		    !sse.ok) {
			sse.finish_eof();
			return;
		}
		if (jp->rc != 0) {
			const HttpErrorResult er =
				map_engine_rc_to_http(jp->rc, ErrorRouteKind::Generation, jp->err);
			if (!sse.started)
				send_json_error(fd, er.status, er.message, reply_ctx, er.type);
			else
				sse.send_error_and_finish(er.message, er.type);
			return;
		}
		if (intake.constraints[ci] && intake.constraints[ci]->overflowed()) {
			const std::string msg =
				"the response_format / tool / GBNF grammar exceeded the decoder's "
				"parse-state limit; simplify the grammar or schema";
			if (!sse.started)
				send_json_error(fd, 500, msg, reply_ctx, "server_error");
			else
				sse.send_error_and_finish(msg, "server_error");
			return;
		}
	}

	uint64_t total_comp_tokens = 0u;
	std::vector<const char *> finish_reasons(n_choices, "stop");
	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		total_comp_tokens += intake.jobs[ci]->stats.generated_tokens;
		router.finish(ci);
		const size_t n_calls = router.tool_calls(ci);
		if (n_calls > 0u)
			tool_calls_total_.fetch_add(n_calls, std::memory_order_relaxed);
		const char *fr = compute_finish_reason(intake.jobs[ci]->req, intake.jobs[ci]->stats,
		                                       engine_.tokenizer());
		if (n_calls > 0u && std::strcmp(fr, "stop") == 0)
			fr = "tool_calls";
		finish_reasons[ci] = fr;
	}
	const OpenAiUsage usage_stats = to_openai_usage(
		intake.jobs[0]->stats, parsed.extras.has_prediction, total_comp_tokens);
	record_req_log_model(fd, model_alias_, stream);
	record_req_log_finish_reason(fd, finish_reasons[0]);

	if (stream) {
		for (uint32_t ci = 0u; ci < n_choices; ci++)
			send_sse_delta(ci, "", "", finish_reasons[ci], nullptr);
		if (include_usage) {
			const JsonValue usage_json = format_openai_usage(usage_stats);
			send_sse_delta(0u, "", "", nullptr, &usage_json);
		}
		sse.finish_done();
		return;
	}

	std::vector<OpenAiChatChoice> out_choices;
	out_choices.reserve(n_choices);
	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		auto &co = choice_out[ci];
		OpenAiChatChoice c;
		c.index = ci;
		c.reasoning_content = std::move(co.full_reasoning);
		c.content = std::move(co.full_content);
		c.tool_calls = std::move(co.tool_calls);
		c.tool_call_ids = std::move(co.tool_call_ids);
		c.finish_reason = finish_reasons[ci];
		c.include_logprobs = intake.jobs[ci]->req.include_logprobs;
		c.logprobs = std::move(co.lp_all);
		out_choices.push_back(std::move(c));
	}

	send_http_response(fd, 200, "application/json",
	                   format_openai_chat_completion_response(comp_id, created_ts, model_alias_,
	                                                          out_choices, usage_stats,
	                                                          engine_.tokenizer()),
	                   reply_ctx);
}

} /* namespace cinder */
