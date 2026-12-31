/*
 * Cinder server: /v1/completions handler.
 */
#include "server/internal/server_impl.h"
#include "base/log.h"
#include "server/routes/server_openai.h"
#include "text/grammar_gbnf.h"

namespace cinder
{
using namespace server_internal;

void CinderServer::handle_completions(int fd, const std::string &body,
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

	OpenAiCompletionRequest parsed;
	std::string perr;
	const uint32_t default_max_tokens =
		opts_.engine.max_tokens > 0u ? opts_.engine.max_tokens : 256u;
	if (parse_openai_completion_request(j, engine_.max_batch_slots(),
	                                    engine_.config().vocab_size, default_max_tokens, parsed,
	                                    perr) != 0) {
		send_json_error(fd, 400, perr, reply_ctx);
		return;
	}

	const uint64_t comp_seq = ++req_id_counter_;
	const std::string comp_id = "cmpl-" + std::to_string(comp_seq);
	const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

	GenerationIntakeSpec spec;
	spec.raw_prompt = &parsed.prompt;
	spec.raw_add_bos = false;
	spec.apply_thinking_budget = false;
	spec.openai_sampling = &parsed.sampling;
	spec.prompt_cache_key = parsed.extras.prompt_cache_key;
	spec.preferred_slot = parsed.extras.id_slot;
	spec.gbnf_grammar = parsed.extras.grammar;
	spec.n = parsed.extras.n;
	spec.request_seq = comp_seq;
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
	const bool echo = parsed.echo;
	const bool include_usage = parsed.include_usage;
	const std::string echo_prompt =
		echo ? (intake.scope_err.edited
	                        ? engine_.tokenizer().decode(intake.jobs[0]->req.prompt_ids)
	                        : parsed.prompt)
		     : "";

	struct CompletionChoiceState {
		Utf8StreamBuffer utf8_buf;
		std::string full_text;
		bool echo_sent = false;
		std::vector<OpenAiLogprobItem> lp_all;
		std::vector<OpenAiLogprobItem> lp_pending;
		size_t lp_text_offset = 0u;
	};
	std::vector<CompletionChoiceState> states(n_choices);
	for (auto &st : states)
		st.full_text = echo_prompt;

	std::atomic<bool> sse_cancel{false};
	SseStream sse{fd, sse_cancel, reply_ctx};
	auto cancel_all_jobs = [&]() {
		sse_cancel.store(true, std::memory_order_relaxed);
		for (auto &jp : intake.jobs)
			jp->cancel_flag.store(true, std::memory_order_relaxed);
	};

	auto send_sse_text = [&](uint32_t ci, const std::string &txt, const char *finish_reason,
	                         const JsonValue *usage_obj) {
		if (!sse.ok)
			return;
		auto &st = states[ci];
		const JsonValue chunk = make_openai_completion_chunk(
			comp_id, created_ts, model_alias_, ci, txt, finish_reason, usage_obj,
			&engine_.tokenizer(), usage_obj == nullptr ? &st.lp_pending : nullptr,
			&st.lp_text_offset);
		if (usage_obj == nullptr)
			st.lp_pending.clear();
		(void)sse.send_json(chunk);
		if (!sse.ok)
			cancel_all_jobs();
	};

	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		intake.jobs[ci]->on_logprob = [&, ci](int32_t, const TokenLogprob &lp) {
			OpenAiLogprobItem item{lp.token_id, lp.logprob, lp.top};
			if (stream)
				states[ci].lp_pending.push_back(std::move(item));
			else
				states[ci].lp_all.push_back(std::move(item));
		};
		intake.jobs[ci]->on_token = [&, ci](int32_t tok_id, const std::string &piece) {
			if (tok_id >= 0 && engine_.tokenizer().is_eos(tok_id))
				return;
			if (http::peer_disconnected(fd)) {
				sse.ok = false;
				cancel_all_jobs();
				return;
			}
			auto &st = states[ci];
			if (stream) {
				if (echo && !st.echo_sent) {
					st.echo_sent = true;
					send_sse_text(ci, echo_prompt, nullptr, nullptr);
				}
				std::string safe = st.utf8_buf.feed(piece);
				if (!safe.empty())
					send_sse_text(ci, safe, nullptr, nullptr);
			} else {
				st.full_text.append(piece);
			}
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
					JsonValue chunk = make_openai_completion_chunk(
						comp_id, created_ts, model_alias_, 0u, "", nullptr,
						nullptr, nullptr, nullptr, nullptr);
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
				"the GBNF grammar exceeded the decoder's parse-state limit; "
				"simplify the grammar";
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
		finish_reasons[ci] = compute_finish_reason(
			intake.jobs[ci]->req, intake.jobs[ci]->stats, engine_.tokenizer());
	}
	const OpenAiUsage usage_stats =
		to_openai_usage(intake.jobs[0]->stats, false, total_comp_tokens);
	record_req_log_model(fd, model_alias_, stream);
	record_req_log_finish_reason(fd, finish_reasons[0]);

	if (stream) {
		for (uint32_t ci = 0u; ci < n_choices; ci++) {
			auto &st = states[ci];
			if (echo && !st.echo_sent) {
				st.echo_sent = true;
				send_sse_text(ci, echo_prompt, nullptr, nullptr);
			}
			std::string u8_rem = st.utf8_buf.finish();
			if (!u8_rem.empty())
				send_sse_text(ci, u8_rem, nullptr, nullptr);
			send_sse_text(ci, "", finish_reasons[ci], nullptr);
		}
		if (include_usage) {
			const JsonValue usage_json = format_openai_usage(usage_stats);
			send_sse_text(0u, "", nullptr, &usage_json);
		}
		sse.finish_done();
		return;
	}

	std::vector<OpenAiCompletionChoice> out_choices;
	out_choices.reserve(n_choices);
	for (uint32_t ci = 0u; ci < n_choices; ci++) {
		auto &st = states[ci];
		OpenAiCompletionChoice c;
		c.index = ci;
		c.text = std::move(st.full_text);
		c.finish_reason = finish_reasons[ci];
		c.include_logprobs = intake.jobs[ci]->req.include_logprobs;
		c.logprobs = std::move(st.lp_all);
		c.text_offset = st.lp_text_offset;
		out_choices.push_back(std::move(c));
	}

	send_http_response(fd, 200, "application/json",
	                   format_openai_completion_response(comp_id, created_ts, model_alias_,
	                                                     out_choices, usage_stats,
	                                                     engine_.tokenizer()),
	                   reply_ctx);
}

} /* namespace cinder */
