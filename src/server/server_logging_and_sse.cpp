/*
 * Cinder server: request logging, SSE streaming, HTTP reply helpers, and /v1/logs routes.
 */
#include "server/internal/server_impl.h"
#include "base/log.h"
#include "server/routes/server_anthropic.h"
#include <cerrno>
#include <cstdlib>
#include <mutex>

namespace cinder
{

namespace server_internal
{
namespace
{
std::mutex g_req_log_mu;
std::unordered_map<int, RequestLogContext *> g_req_log_by_fd;
} /* namespace */

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string trim_ws(std::string_view s)
{
	size_t a = 0;
	while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n'))
		a++;
	size_t b = s.size();
	while (b > a &&
	       (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n'))
		b--;
	return std::string(s.substr(a, b - a));
}

int64_t steady_now_ns()
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
		       std::chrono::steady_clock::now().time_since_epoch())
	        .count();
}

int64_t wall_clock_ns()
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
		       std::chrono::system_clock::now().time_since_epoch())
	        .count();
}

int64_t ns_since(std::chrono::steady_clock::time_point t0)
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
		       std::chrono::steady_clock::now() - t0)
	        .count();
}

RequestLogContext *find_req_log(int fd)
{
	std::lock_guard<std::mutex> lk(g_req_log_mu);
	auto it = g_req_log_by_fd.find(fd);
	return (it != g_req_log_by_fd.end()) ? it->second : nullptr;
}

void record_req_log_status(int fd, int status, bool is_stream)
{
	std::lock_guard<std::mutex> lk(g_req_log_mu);
	if (auto it = g_req_log_by_fd.find(fd); it != g_req_log_by_fd.end() && it->second) {
		it->second->status = status;
		if (is_stream) {
			it->second->has_stream = true;
			it->second->stream = true;
		}
	}
}

void record_req_log_error(int fd, const std::string &msg)
{
	std::lock_guard<std::mutex> lk(g_req_log_mu);
	if (auto it = g_req_log_by_fd.find(fd); it != g_req_log_by_fd.end() && it->second) {
		if (it->second->error.empty() && !msg.empty())
			it->second->error = msg;
	}
}

void record_req_log_model(int fd, std::string model, std::optional<bool> stream_opt)
{
	std::lock_guard<std::mutex> lk(g_req_log_mu);
	if (auto it = g_req_log_by_fd.find(fd); it != g_req_log_by_fd.end() && it->second) {
		if (!model.empty())
			it->second->model = std::move(model);
		if (stream_opt.has_value()) {
			it->second->has_stream = true;
			it->second->stream = *stream_opt;
		}
	}
}

void record_req_log_finish_reason(int fd, std::string fr)
{
	std::lock_guard<std::mutex> lk(g_req_log_mu);
	if (auto it = g_req_log_by_fd.find(fd); it != g_req_log_by_fd.end() && it->second) {
		if (!fr.empty())
			it->second->finish_reason = std::move(fr);
	}
}

RequestLogScope::RequestLogScope(int client_fd, std::string method, std::string path,
                                 std::string request_id)
    : fd(client_fd)
{
	ctx.method = std::move(method);
	ctx.path = std::move(path);
	ctx.request_id = std::move(request_id);
	ctx.t_start = std::chrono::steady_clock::now();
	std::lock_guard<std::mutex> lk(g_req_log_mu);
	g_req_log_by_fd[fd] = &ctx;
}

RequestLogScope::~RequestLogScope()
{

	{
		std::lock_guard<std::mutex> lk(g_req_log_mu);
		g_req_log_by_fd.erase(fd);
	}
	if (ctx.suppress || ctx.status == 0)
		return;

	log::LogLevel lvl = log::LogLevel::Info;
	if (ctx.status >= 500)
		lvl = log::LogLevel::Error;
	else if (ctx.status >= 400)
		lvl = log::LogLevel::Warn;
	else if (ctx.quiet_poll)
		lvl = log::LogLevel::Debug;

	if (!log::should_log(lvl))
		return;

	const double elapsed_ms = std::chrono::duration<double, std::milli>(
					  std::chrono::steady_clock::now() - ctx.t_start)
	                                  .count();

	log::LogRecord rec;
	rec.level = lvl;
	rec.component = "server";
	rec.request_id = ctx.request_id;
	rec.model = ctx.model;
	rec.message = ctx.method + " " + ctx.path + " " + std::to_string(ctx.status);
	rec.fields.push_back(log::LogField::str("method", ctx.method));
	rec.fields.push_back(log::LogField::str("path", ctx.path));
	rec.fields.push_back(log::LogField::i64("status", ctx.status));
	if (ctx.has_stream)
		rec.fields.push_back(log::LogField::boolean("stream", ctx.stream));
	if (ctx.has_inference_stats) {
		rec.fields.push_back(log::LogField::i64("prompt_tokens",
		                                        static_cast<int64_t>(ctx.prompt_tokens)));
		rec.fields.push_back(log::LogField::i64(
			"completion_tokens", static_cast<int64_t>(ctx.completion_tokens)));
		rec.fields.push_back(log::LogField::f64("ttft_ms", ctx.ttft_ms));
		rec.fields.push_back(log::LogField::f64("tok_s", ctx.tok_s));
		if (!ctx.finish_reason.empty()) {
			rec.fields.push_back(
				log::LogField::str("finish_reason", ctx.finish_reason));
		}
	}
	rec.fields.push_back(log::LogField::f64("elapsed_ms", elapsed_ms));
	if (!ctx.error.empty()) {
		rec.fields.push_back(log::LogField::str("error", log::redact_secrets(ctx.error)));
	}
	if (log::log_prompts_enabled() && !ctx.input_payload.empty())
		rec.input_payload = std::move(ctx.input_payload);
	if (log::full_logging_enabled() && !ctx.output_payload.empty())
		rec.output_payload = std::move(ctx.output_payload);
	log::emit(std::move(rec));
}

std::string url_decode_query(std::string_view raw)
{
	std::string out;
	out.reserve(raw.size());
	auto hexv = [](char c) -> int {
		if (c >= '0' && c <= '9')
			return c - '0';
		if (c >= 'a' && c <= 'f')
			return c - 'a' + 10;
		if (c >= 'A' && c <= 'F')
			return c - 'A' + 10;
		return -1;
	};
	for (size_t i = 0u; i < raw.size(); ++i) {
		if (raw[i] == '+') {
			out.push_back(' ');
		} else if (raw[i] == '%' && i + 2u < raw.size() && hexv(raw[i + 1u]) >= 0 &&
		           hexv(raw[i + 2u]) >= 0) {
			out.push_back(
				static_cast<char>(hexv(raw[i + 1u]) * 16 + hexv(raw[i + 2u])));
			i += 2u;
		} else {
			out.push_back(raw[i]);
		}
	}
	return out;
}

bool parse_strict_u64(std::string_view s, uint64_t &out)
{
	if (s.empty())
		return false;
	for (unsigned char c : s) {
		if (c < '0' || c > '9')
			return false;
	}
	std::string tmp(s);
	char *endp = nullptr;
	errno = 0;
	unsigned long long v = std::strtoull(tmp.c_str(), &endp, 10);
	if (errno != 0 || !endp || *endp != '\0')
		return false;
	out = static_cast<uint64_t>(v);
	return true;
}

JsonValue make_logging_config_json(const log::LogRuntimeState &st)
{
	JsonValue cfg = JsonValue::make_object();
	cfg["level"] = log::log_level_name(st.effective_level);
	cfg["format"] = log::log_format_name(st.format);
	cfg["log_prompts"] = st.log_prompts;
	cfg["full_logging"] = st.full_logging;
	cfg["os_log"] = st.os_log;
	cfg["file_enabled"] = st.file_enabled;
	return cfg;
}

bool parse_log_query_filter(std::string_view query, log::LogFilter &filter, std::string &err,
                            bool *has_after_out)
{
	filter = log::LogFilter{};
	if (has_after_out)
		*has_after_out = false;
	std::string val;
	if (find_query_param(query, "after", val)) {
		val = url_decode_query(val);
		if (!val.empty()) {
			if (!parse_strict_u64(val, filter.after_seq)) {
				err = "'after' must be a non-negative integer";
				return false;
			}
			if (has_after_out)
				*has_after_out = true;
		}
	}
	if (find_query_param(query, "limit", val)) {
		val = url_decode_query(val);
		uint64_t lim = 0u;
		if (!parse_strict_u64(val, lim) || lim < 1u || lim > 2000u) {
			err = "'limit' must be an integer between 1 and 2000";
			return false;
		}
		filter.limit = static_cast<size_t>(lim);
	}
	if (find_query_param(query, "level", val)) {
		val = url_decode_query(val);
		if (!val.empty() && !log::parse_log_level(val, filter.min_level)) {
			err = "invalid 'level' (expected error, warn, info, or debug)";
			return false;
		}
	}
	if (find_query_param(query, "component", val))
		filter.component = url_decode_query(val);
	if (find_query_param(query, "model", val))
		filter.model = url_decode_query(val);
	if (find_query_param(query, "q", val))
		filter.query = url_decode_query(val);
	return true;
}

void send_http_response(int fd, int code, const char *content_type, const std::string &body,
                        const http::HttpReplyContext &reply_ctx)
{
	record_req_log_status(fd, code);
	(void)http::send_http_response(fd, code, content_type ? content_type : "", body, reply_ctx);
}

void send_json_error(int fd, int code, const std::string &msg,
                     const http::HttpReplyContext &reply_ctx, const char *err_type,
                     const char *err_code)
{
	record_req_log_error(fd, msg);
	JsonValue root = JsonValue::make_object();
	JsonValue err = JsonValue::make_object();
	err["message"] = msg;
	err["type"] = err_type;
	if (err_code && err_code[0] != '\0')
		err["code"] = err_code;
	root["error"] = std::move(err);
	send_http_response(fd, code, "application/json", json_stringify(root), reply_ctx);
}

bool start_sse_response(int fd, const http::HttpReplyContext &reply_ctx, const char *content_type)
{
	record_req_log_status(fd, 200, /*is_stream=*/true);
	return http::send_sse_headers(
		fd, reply_ctx, content_type ? content_type : "text/event-stream; charset=utf-8");
}

bool SseStream::ensure_started()
{
	if (!ok)
		return false;
	if (!started) {
		started = true;
		if (!start_sse_response(fd, reply_ctx, content_type)) {
			ok = false;
			cancel_flag.store(true, std::memory_order_relaxed);
			return false;
		}
	}
	return true;
}

bool SseStream::send_json(const JsonValue &chunk)
{
	if (!ensure_started())
		return false;
	std::string line = "data: " + json_stringify(chunk) + "\n\n";
	if (!http::send_chunked_frame(fd, line)) {
		ok = false;
		cancel_flag.store(true, std::memory_order_relaxed);
		return false;
	}
	return true;
}

void SseStream::send_error_and_finish(const std::string &msg, const char *type)
{
	JsonValue err = JsonValue::make_object();
	err["message"] = msg;
	err["type"] = type;
	JsonValue root = JsonValue::make_object();
	root["error"] = std::move(err);
	(void)send_json(root);
	finish_eof();
}

bool SseStream::send_raw(const std::string &frames)
{
	if (!ensure_started())
		return false;
	if (!http::send_chunked_frame(fd, frames)) {
		ok = false;
		cancel_flag.store(true, std::memory_order_relaxed);
		return false;
	}
	return true;
}

bool SseStream::send_keepalive_comment()
{
	return send_raw(": keep-alive\n\n");
}

void SseStream::finish_done()
{
	if (ok) {
		(void)http::send_chunked_frame(fd, "data: [DONE]\n\n");
		(void)http::send_chunked_eof(fd);
	}
}

void SseStream::finish_eof()
{
	if (started && ok)
		(void)http::send_chunked_eof(fd);
}

OpenAiUsage to_openai_usage(const RunStats &st, bool include_prediction_details,
                            uint64_t override_completion_tokens)
{
	OpenAiUsage u;
	u.prompt_tokens = st.prompt_tokens;
	u.cached_prompt_tokens = st.cached_prompt_tokens;
	u.accepted_prediction_tokens = st.accepted_prediction_tokens;
	u.rejected_prediction_tokens = st.rejected_prediction_tokens;
	u.completion_tokens = (override_completion_tokens != UINT64_MAX)
	                              ? override_completion_tokens
	                              : static_cast<uint64_t>(st.generated_tokens);
	u.include_prediction_details = include_prediction_details;
	return u;
}

bool find_query_param(std::string_view query, std::string_view key, std::string &out_val)
{
	out_val.clear();
	size_t pos = 0u;
	while (pos <= query.size()) {
		const size_t amp = query.find('&', pos);
		const std::string_view part = (amp == std::string_view::npos)
		                                      ? query.substr(pos)
		                                      : query.substr(pos, amp - pos);
		const size_t eq = part.find('=');
		const std::string_view k =
			(eq == std::string_view::npos) ? part : part.substr(0u, eq);
		if (k == key) {
			out_val = (eq == std::string_view::npos)
			                  ? std::string()
			                  : std::string(part.substr(eq + 1u));
			return true;
		}
		if (amp == std::string_view::npos)
			break;
		pos = amp + 1u;
	}
	return false;
}

const char *compute_finish_reason(const GenerateRequest &req, const RunStats &st,
                                  const Tokenizer &tok)
{
	(void)req;
	const bool hit_eos = (!st.generated_ids.empty() && tok.is_eos(st.generated_ids.back()));
	const bool hit_len = (!st.stopped_by_sequence && !hit_eos);
	return hit_len ? "length" : "stop";
}

void send_anthropic_error(int fd, int code, const std::string &msg,
                          const http::HttpReplyContext &reply_ctx)
{
	record_req_log_error(fd, msg);
	send_http_response(fd, code, "application/json",
	                   format_anthropic_error(anthropic_error_type_for_status(code), msg),
	                   reply_ctx);
}

void send_ollama_error(int fd, int code, const std::string &msg,
                       const http::HttpReplyContext &reply_ctx)
{
	record_req_log_error(fd, msg);
	send_http_response(fd, code, "application/json", format_ollama_error(msg), reply_ctx);
}

} /* namespace server_internal */

using namespace server_internal;

bool CinderServer::require_logs_loopback(
	int fd, const std::unordered_map<std::string, std::string> &headers,
	const http::HttpReplyContext &reply_ctx, const char *endpoint_label)
{
	if (!opts_.api_key.empty())
		return true;
	http::HttpReplyContext err_ctx{};
	err_ctx.request_id = reply_ctx.request_id;
	if (!http::is_loopback_peer(fd)) {
		send_json_error(fd, 403,
		                std::string(endpoint_label) +
		                        " requires loopback access or --api-key authentication",
		                err_ctx, "permission_error");
		return false;
	}
	std::string hdr_err;
	if (!http::validate_loopback_request_headers(headers, &hdr_err)) {
		send_json_error(fd, 403,
		                hdr_err.empty() ? "cross-origin log request rejected" : hdr_err,
		                err_ctx, "permission_error");
		return false;
	}
	return true;
}

void CinderServer::handle_logs_list(int fd, const std::string &query,
                                    const std::unordered_map<std::string, std::string> &headers,
                                    const http::HttpReplyContext &reply_ctx)
{
	if (!require_logs_loopback(fd, headers, reply_ctx, "GET /v1/logs"))
		return;

	log::LogFilter filter;
	std::string perr;
	bool has_after = false;
	if (!parse_log_query_filter(query, filter, perr, &has_after)) {
		send_json_error(fd, 400, perr, reply_ctx);
		return;
	}

	const bool has_cursor = has_after;
	log::LogFilter snap_filter = filter;
	if (!has_cursor)
		snap_filter.limit = SIZE_MAX;

	uint64_t next_seq = 0u;
	std::vector<log::LogRecord> recs = log::snapshot_ring(snap_filter, &next_seq);
	if (!has_cursor && filter.limit > 0u && recs.size() > filter.limit)
		recs.erase(recs.begin(), recs.end() - static_cast<std::ptrdiff_t>(filter.limit));

	std::string out;
	out.reserve(recs.size() * 256u + 256u);
	out += "{\"records\":[";
	for (size_t i = 0u; i < recs.size(); ++i) {
		if (i > 0u)
			out.push_back(',');
		out += log::format_record_json(recs[i]);
	}
	out += "],\"next_seq\":";
	out += std::to_string(next_seq);
	out += ",\"config\":";
	out += json_stringify(make_logging_config_json(log::runtime_state()));
	out += "}";
	send_http_response(fd, 200, "application/json", out, reply_ctx);
}

void CinderServer::handle_logs_stream(int fd, const std::string &query,
                                      const std::unordered_map<std::string, std::string> &headers,
                                      const http::HttpReplyContext &reply_ctx)
{
	if (!require_logs_loopback(fd, headers, reply_ctx, "GET /v1/logs/stream"))
		return;

	log::LogFilter filter;
	std::string perr;
	bool has_after = false;
	if (!parse_log_query_filter(query, filter, perr, &has_after)) {
		send_json_error(fd, 400, perr, reply_ctx);
		return;
	}
	bool has_last_event_id = false;
	if (auto it = headers.find("last-event-id"); it != headers.end()) {
		uint64_t last_id = 0u;
		const std::string trimmed = trim_ws(it->second);
		if (!trimmed.empty() && parse_strict_u64(trimmed, last_id)) {
			filter.after_seq = last_id;
			has_last_event_id = true;
		}
	}
	const bool has_cursor = has_after || has_last_event_id;

	int cur = active_log_streams_.load(std::memory_order_relaxed);
	while (cur < 8 &&
	       !active_log_streams_.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel,
	                                                  std::memory_order_relaxed)) {}
	if (cur >= 8) {
		send_json_error(fd, 429, "too many concurrent log streams (max 8)", reply_ctx,
		                "rate_limit_error", "too_many_log_streams");
		return;
	}
	struct StreamGuard {
		std::atomic<int> &ctr;
		~StreamGuard()
		{
			ctr.fetch_sub(1, std::memory_order_acq_rel);
		}
	} stream_guard{active_log_streams_};

	if (!start_sse_response(fd, reply_ctx, "text/event-stream; charset=utf-8"))
		return;

	uint64_t last_seq = filter.after_seq;
	auto last_send = std::chrono::steady_clock::now();

	auto send_batch = [&](const std::vector<log::LogRecord> &recs) -> bool {
		for (const log::LogRecord &rec : recs) {
			std::string frame;
			frame.reserve(256u);
			frame += "id: ";
			frame += std::to_string(rec.seq);
			frame += "\nevent: log\ndata: ";
			frame += log::format_record_json(rec);
			frame += "\n\n";
			if (!http::send_chunked_frame(fd, frame))
				return false;
			if (rec.seq > last_seq)
				last_seq = rec.seq;
			last_send = std::chrono::steady_clock::now();
		}
		return true;
	};

	if (!has_cursor) {
		log::LogFilter snap_filter = filter;
		snap_filter.limit = SIZE_MAX;
		uint64_t snap_next = last_seq;
		std::vector<log::LogRecord> batch = log::snapshot_ring(snap_filter, &snap_next);
		if (filter.limit > 0u && batch.size() > filter.limit) {
			batch.erase(batch.begin(),
			            batch.end() - static_cast<std::ptrdiff_t>(filter.limit));
		}
		if (!send_batch(batch))
			return;
		if (snap_next > last_seq)
			last_seq = snap_next;
	} else {
		const size_t backlog_batch = filter.limit > 0u ? filter.limit : 200u;
		while (!stop_requested_.load(std::memory_order_acquire)) {
			uint64_t snap_next = last_seq;
			filter.after_seq = last_seq;
			filter.limit = backlog_batch;
			const std::vector<log::LogRecord> batch =
				log::snapshot_ring(filter, &snap_next);
			if (!send_batch(batch))
				return;
			if (snap_next > last_seq)
				last_seq = snap_next;
			if (batch.size() < backlog_batch)
				break;
		}
	}

	while (!stop_requested_.load(std::memory_order_acquire)) {
		if (http::peer_disconnected(fd))
			return;
		(void)log::wait_for_ring(last_seq, 250);
		if (stop_requested_.load(std::memory_order_acquire) || http::peer_disconnected(fd))
			return;

		uint64_t snap_next = last_seq;
		filter.after_seq = last_seq;
		filter.limit = 2000u;
		const std::vector<log::LogRecord> batch = log::snapshot_ring(filter, &snap_next);
		if (!batch.empty()) {
			if (!send_batch(batch))
				return;
		} else if (std::chrono::steady_clock::now() - last_send >=
		           std::chrono::seconds(15)) {
			if (!http::send_chunked_frame(fd, ": keepalive\n\n"))
				return;
			last_send = std::chrono::steady_clock::now();
		}
		if (snap_next > last_seq)
			last_seq = snap_next;
	}

	(void)http::send_chunked_eof(fd);
}

void CinderServer::handle_logs_config(int fd, const std::string &body,
                                      const std::unordered_map<std::string, std::string> &headers,
                                      const http::HttpReplyContext &reply_ctx)
{
	if (!require_logs_loopback(fd, headers, reply_ctx, "POST /v1/logs/config"))
		return;

	JsonValue j;
	std::string jerr;
	if (json_parse(body, j, &jerr) != 0 || !j.is_object()) {
		send_json_error(fd, 400, jerr.empty() ? "request body must be a JSON object" : jerr,
		                reply_ctx);
		return;
	}

	std::optional<log::LogLevel> level_opt;
	std::optional<bool> log_prompts_opt;
	std::optional<bool> full_logging_opt;

	for (const auto &[k, v] : j.as_object()) {
		if (k == "level") {
			if (!v.is_string()) {
				send_json_error(fd, 400, "'level' must be a string", reply_ctx);
				return;
			}
			log::LogLevel lvl = log::LogLevel::Info;
			if (!log::parse_log_level(v.as_string(), lvl)) {
				send_json_error(
					fd, 400,
					"invalid 'level' (expected error, warn, info, or debug)",
					reply_ctx);
				return;
			}
			level_opt = lvl;
		} else if (k == "log_prompts") {
			if (!v.is_bool()) {
				send_json_error(fd, 400, "'log_prompts' must be a boolean",
				                reply_ctx);
				return;
			}
			log_prompts_opt = v.as_bool();
		} else if (k == "full_logging") {
			if (!v.is_bool()) {
				send_json_error(fd, 400, "'full_logging' must be a boolean",
				                reply_ctx);
				return;
			}
			full_logging_opt = v.as_bool();
		} else {
			send_json_error(fd, 400, "unknown field '" + k + "' in /v1/logs/config",
			                reply_ctx);
			return;
		}
	}

	std::string warning;
	const log::LogRuntimeState st =
		log::update_runtime_config(level_opt, log_prompts_opt, full_logging_opt, &warning);

	JsonValue resp = JsonValue::make_object();
	resp["status"] = "ok";
	resp["config"] = make_logging_config_json(st);
	resp["warning"] = warning;
	send_http_response(fd, 200, "application/json", json_stringify(resp), reply_ctx);
}

} /* namespace cinder */
