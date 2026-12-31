/*
 * Cinder server: OpenAI /v1/responses stateful handlers.
 */
#include "server/internal/server_impl.h"
#include "base/log.h"
#include "server/media_ingest.h"
#include "server/routes/server_openai.h"
#include "server/routes/server_responses.h"
#include "text/tool_call.h"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <ctime>

namespace cinder
{
using namespace server_internal;

void CinderServer::handle_responses(int fd, const std::string &body,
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
	ResponsesParseResult p;
	std::string perr;
	const MediaLoadOptions media_opts = make_media_options(opts_.engine);
	const VideoLoadOptions video_opts = make_video_options(opts_.engine);
	const bool native_vid =
		engine_.has_vision() && vision_uses_native_video(engine_.vision_config());
	const AudioDecodeOptions audio_vlm_opts =
		make_vlm_audio_options(engine_.audio_vlm_config());
	if (parse_openai_responses_request(
		    j, p, perr, engine_.has_vision() ? &media_opts : nullptr, kMaxRequestImages,
		    engine_.has_vision() ? &video_opts : nullptr, native_vid,
		    engine_.has_audio_vlm() ? &audio_vlm_opts : nullptr) != 0) {
		send_json_error(fd, 400, perr, reply_ctx);
		return;
	}

	const int64_t now_sec = static_cast<int64_t>(std::time(nullptr));
	std::shared_ptr<const StoredResponseRecord> prev_rec;
	std::vector<ChatMessage> chained_messages;
	const std::vector<ChatMessage> *effective_messages = &p.messages;
	if (!p.previous_response_id.empty()) {
		if (responses_store_)
			prev_rec = responses_store_->get(p.previous_response_id, now_sec);
		if (!prev_rec) {
			JsonValue eo = JsonValue::make_object();
			eo["message"] = "Previous response not found: " + p.previous_response_id;
			eo["type"] = "invalid_request_error";
			eo["code"] = "response_not_found";
			JsonValue root = JsonValue::make_object();
			root["error"] = std::move(eo);
			send_http_response(fd, 404, "application/json", json_stringify(root),
			                   reply_ctx);
			return;
		}
		bool prev_has_media = false;
		for (const auto &msg : prev_rec->conversation_messages) {
			for (const auto &part : msg.parts) {
				if (part.kind != ChatContentPart::Kind::Text) {
					prev_has_media = true;
					break;
				}
			}
			if (prev_has_media)
				break;
		}
		if (prev_has_media) {
			send_json_error(
				fd, 400,
				"previous_response_id chaining is not supported for responses "
				"containing image, video, or audio inputs; resend media items in "
				"'input'",
				reply_ctx);
			return;
		}
		if (!p.instructions.empty()) {
			ChatMessage sm;
			sm.role = "system";
			sm.content = p.instructions;
			chained_messages.push_back(std::move(sm));
		}
		chained_messages.insert(chained_messages.end(),
		                        prev_rec->conversation_messages.begin(),
		                        prev_rec->conversation_messages.end());
		chained_messages.insert(chained_messages.end(), p.turn_messages.begin(),
		                        p.turn_messages.end());
		effective_messages = &chained_messages;
	}

	GenerationIntakeSpec spec;
	spec.messages = effective_messages;
	spec.tools = &p.tools;
	spec.chat_tools = &p.chat_tools;
	spec.tool_choice = p.tool_choice;
	spec.parallel_tool_calls = p.parallel_tool_calls;
	spec.images = &p.images;
	spec.image_details = &p.image_details;
	spec.videos = &p.videos;
	spec.video_details = &p.video_details;
	spec.audios = &p.audios;
	spec.prompt_cache_key = p.prompt_cache_key;
	spec.gbnf_grammar = p.grammar;
	if (p.text_format.kind == ResponsesTextFormat::Kind::JsonObject) {
		spec.format.kind = OpenAiResponseFormat::Kind::JsonObject;
	} else if (p.text_format.kind == ResponsesTextFormat::Kind::JsonSchema) {
		spec.format.kind = OpenAiResponseFormat::Kind::JsonSchema;
		spec.format.schema = &p.text_format.schema;
	}
	spec.enable_thinking = p.enable_thinking.value_or(opts_.default_enable_thinking);
	spec.max_tokens = p.max_output_tokens;
	spec.temperature = p.temperature;
	spec.top_p = p.top_p;
	spec.samplers = &p.samplers;
	spec.reasoning_effort = p.reasoning_effort;
	spec.lora_json = &j;
	spec.client_fd = fd;
	spec.headers = &headers;
	PreparedGenerationIntake prep;
	if (const int code = prepare_generation_intake(spec, prep, perr); code != 0) {
		send_json_error(fd, code, perr, reply_ctx,
		                code == 404 ? "not_found_error" : "invalid_request_error");
		return;
	}
	const std::shared_ptr<PendingJob> job = prep.job();

	ResponsesBuilder builder(make_responses_id("resp_"), model_alias_,
	                         static_cast<int64_t>(std::time(nullptr)), p.echo, p.stream);
	SseStream sse{fd, job->cancel_flag, reply_ctx};
	auto emit = [&](const std::string &frames) {
		if (!frames.empty())
			(void)sse.send_raw(frames);
	};
	/* A failure is an HTTP error until the first event has gone out, a response.failed event after. */
	auto fail = [&](int code, const char *err_type, const std::string &msg) {
		if (!sse.started) {
			send_json_error(fd, code, msg, reply_ctx, err_type);
		} else {
			emit(builder.fail(code == 404 ? "not_found_error"
			                              : (code == 400 ? "invalid_request_error"
			                                             : "server_error"),
			                  msg));
			sse.finish_eof();
		}
	};
	ServerOutputRouter router(
		prep.split_reasoning, prep.tools_active, prep.tool_format, &p.tools,
		prep.constraint() != nullptr, p.parallel_tool_calls,
		ServerOutputRouter::SingleSink{
			[&](const std::string &t) { emit(builder.add_reasoning(t)); },
			[&](const std::string &t) { emit(builder.add_text(t)); },
			[&](const ParsedToolCall &c) {
				emit(builder.add_function_call(make_tool_call_id(), c.name,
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
		job->on_keepalive = [&]() { return sse.send_keepalive_comment(); };

	std::string reject_msg;
	if (int rej = enqueue_and_wait(fd, job, reject_msg); rej != 0) {
		send_json_error(fd, rej, !reject_msg.empty() ? reject_msg : "service unavailable",
		                reply_ctx, "service_unavailable");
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
		fail(er.status, er.type, er.message);
		return;
	}
	/* The grammar outgrew the matcher's state cap mid-decode: report it instead of an empty "completed". */
	if (prep.constraint() && prep.constraint()->overflowed()) {
		fail(500, "server_error",
		     "the text.format / tool grammar exceeded the decoder's parse-state limit; "
		     "simplify the schema "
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
	const ResponsesUsage usage =
		responses_usage(st.prompt_tokens, st.cached_prompt_tokens, st.generated_tokens,
	                        router.reasoning_tokens());
	record_req_log_model(fd, model_alias_, p.stream);
	record_req_log_finish_reason(fd, hit_length ? "length" : "completed");
	const std::string finish_frames = builder.finish(hit_length, usage);
	const std::string final_json = builder.response_json();
	if (p.store && responses_store_ && responses_store_->enabled()) {
		StoredResponseRecord rec;
		rec.id = builder.id();
		rec.previous_response_id = p.previous_response_id;
		rec.model = model_alias_;
		rec.created_at = now_sec;
		rec.response_json = final_json;
		if (prev_rec) {
			rec.conversation_messages = prev_rec->conversation_messages;
		}
		rec.conversation_messages.insert(rec.conversation_messages.end(),
		                                 p.turn_messages.begin(), p.turn_messages.end());
		rec.conversation_messages.push_back(
			responses_items_to_assistant_message(builder.items()));
		rec.input_items = p.input_items;
		(void)responses_store_->put(std::move(rec),
		                            static_cast<int64_t>(std::time(nullptr)));
	}
	emit(finish_frames);
	if (p.stream) {
		sse.finish_eof();
		return;
	}
	send_http_response(fd, 200, "application/json", final_json, reply_ctx);
}

void CinderServer::handle_responses_get(int fd, const std::string &id,
                                        const http::HttpReplyContext &reply_ctx)
{
	auto send_not_found = [&]() {
		JsonValue eo = JsonValue::make_object();
		eo["message"] = "Response not found: " + id;
		eo["type"] = "invalid_request_error";
		eo["code"] = "response_not_found";
		JsonValue root = JsonValue::make_object();
		root["error"] = std::move(eo);
		send_http_response(fd, 404, "application/json", json_stringify(root), reply_ctx);
	};
	if (!responses_store_ || id.empty()) {
		send_not_found();
		return;
	}
	auto rec = responses_store_->get(id, static_cast<int64_t>(std::time(nullptr)));
	if (!rec) {
		send_not_found();
		return;
	}
	send_http_response(fd, 200, "application/json", rec->response_json, reply_ctx);
}

void CinderServer::handle_responses_delete(int fd, const std::string &id,
                                           const http::HttpReplyContext &reply_ctx)
{
	if (!responses_store_ || id.empty() || !responses_store_->erase(id)) {
		JsonValue eo = JsonValue::make_object();
		eo["message"] = "Response not found: " + id;
		eo["type"] = "invalid_request_error";
		eo["code"] = "response_not_found";
		JsonValue root = JsonValue::make_object();
		root["error"] = std::move(eo);
		send_http_response(fd, 404, "application/json", json_stringify(root), reply_ctx);
		return;
	}
	JsonValue resp = JsonValue::make_object();
	resp["id"] = id;
	resp["object"] = "response.deleted";
	resp["deleted"] = true;
	send_http_response(fd, 200, "application/json", json_stringify(resp), reply_ctx);
}

void CinderServer::handle_responses_input_items(int fd, const std::string &id,
                                                const std::string &query,
                                                const http::HttpReplyContext &reply_ctx)
{
	auto send_not_found = [&]() {
		JsonValue eo = JsonValue::make_object();
		eo["message"] = "Response not found: " + id;
		eo["type"] = "invalid_request_error";
		eo["code"] = "response_not_found";
		JsonValue root = JsonValue::make_object();
		root["error"] = std::move(eo);
		send_http_response(fd, 404, "application/json", json_stringify(root), reply_ctx);
	};
	if (!responses_store_ || id.empty()) {
		send_not_found();
		return;
	}
	auto rec = responses_store_->get(id, static_cast<int64_t>(std::time(nullptr)));
	if (!rec) {
		send_not_found();
		return;
	}

	size_t limit = 20u;
	std::string limit_s;
	if (find_query_param(query, "limit", limit_s)) {
		bool digits_ok = !limit_s.empty();
		for (char c : limit_s) {
			if (c < '0' || c > '9') {
				digits_ok = false;
				break;
			}
		}
		unsigned long v = 0ul;
		if (digits_ok) {
			char *endp = nullptr;
			errno = 0;
			v = std::strtoul(limit_s.c_str(), &endp, 10);
			if (errno != 0 || !endp || *endp != '\0' || v < 1ul || v > 100ul)
				digits_ok = false;
		}
		if (!digits_ok) {
			send_json_error(fd, 400, "'limit' must be an integer between 1 and 100",
			                reply_ctx);
			return;
		}
		limit = static_cast<size_t>(v);
	}
	bool asc = false;
	std::string order_s;
	if (find_query_param(query, "order", order_s)) {
		if (order_s == "asc") {
			asc = true;
		} else if (order_s == "desc") {
			asc = false;
		} else {
			send_json_error(fd, 400, "'order' must be \"asc\" or \"desc\"", reply_ctx);
			return;
		}
	}
	std::string after_s;
	const bool has_after = find_query_param(query, "after", after_s);
	if (has_after && after_s.empty()) {
		send_json_error(fd, 400, "'after' must not be empty", reply_ctx);
		return;
	}
	std::string before_s;
	const bool has_before = find_query_param(query, "before", before_s);
	if (has_before && before_s.empty()) {
		send_json_error(fd, 400, "'before' must not be empty", reply_ctx);
		return;
	}

	std::vector<JsonValue> ordered = rec->input_items;
	if (!asc)
		std::reverse(ordered.begin(), ordered.end());
	size_t start_idx = 0u;
	size_t end_idx = ordered.size();
	if (has_after) {
		size_t found = ordered.size();
		for (size_t i = 0u; i < ordered.size(); i++) {
			if (const JsonValue *iv = ordered[i].find("id");
			    iv && iv->is_string() && iv->as_string() == after_s) {
				found = i;
				break;
			}
		}
		if (found == ordered.size()) {
			send_json_error(fd, 400, "unknown 'after' cursor: " + after_s, reply_ctx);
			return;
		}
		start_idx = found + 1u;
	}
	if (has_before) {
		size_t found = ordered.size();
		for (size_t i = 0u; i < ordered.size(); i++) {
			if (const JsonValue *iv = ordered[i].find("id");
			    iv && iv->is_string() && iv->as_string() == before_s) {
				found = i;
				break;
			}
		}
		if (found == ordered.size()) {
			send_json_error(fd, 400, "unknown 'before' cursor: " + before_s, reply_ctx);
			return;
		}
		end_idx = found;
	}
	if (start_idx >= end_idx) {
		ordered.clear();
	} else if (start_idx > 0u || end_idx < ordered.size()) {
		std::vector<JsonValue> sliced;
		sliced.reserve(end_idx - start_idx);
		for (size_t i = start_idx; i < end_idx; i++)
			sliced.push_back(std::move(ordered[i]));
		ordered = std::move(sliced);
	}
	const bool has_more = ordered.size() > limit;
	if (has_more)
		ordered.resize(limit);

	JsonValue data = JsonValue::make_array();
	std::string first_id;
	std::string last_id;
	for (size_t i = 0u; i < ordered.size(); i++) {
		if (const JsonValue *iv = ordered[i].find("id"); iv && iv->is_string()) {
			if (i == 0u)
				first_id = iv->as_string();
			last_id = iv->as_string();
		}
		data.push_back(std::move(ordered[i]));
	}

	JsonValue resp = JsonValue::make_object();
	resp["object"] = "list";
	resp["data"] = std::move(data);
	resp["first_id"] = first_id.empty() ? JsonValue(nullptr) : JsonValue(first_id);
	resp["last_id"] = last_id.empty() ? JsonValue(nullptr) : JsonValue(last_id);
	resp["has_more"] = has_more;
	send_http_response(fd, 200, "application/json", json_stringify(resp), reply_ctx);
}

} /* namespace cinder */
