/*
 * Cinder CLI: src/cli/router/router_logs.cpp
 *
 * Loopback-guarded /v1/logs, /v1/logs/stream (SSE), and /v1/logs/config handlers.
 */
#include "cli/cinder_router.h"
#include "cli/router/internal/router_internal.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "base/log.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_router_config.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <poll.h>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace cinder::cli
{

using namespace router_internal;

namespace
{

bool parse_router_log_query_filter(int client_fd, const http::HttpReplyContext &cors,
                                   std::string_view req_target, log::LogFilter &filter,
                                   bool &has_after_out)
{
	filter = log::LogFilter{};
	has_after_out = false;
	if (auto v = find_query_param(req_target, "after")) {
		if (!v->empty()) {
			if (!parse_strict_u64(*v, filter.after_seq)) {
				send_error_json(client_fd, 400, false, "invalid_request_error",
				                "invalid_after", "invalid_request_error",
				                "'after' must be a non-negative integer", cors);
				return false;
			}
			has_after_out = true;
		}
	}
	if (auto v = find_query_param(req_target, "limit")) {
		uint64_t lim = 0u;
		if (!parse_strict_u64(*v, lim) || lim < 1u || lim > 2000u) {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "invalid_limit", "invalid_request_error",
			                "'limit' must be an integer between 1 and 2000", cors);
			return false;
		}
		filter.limit = static_cast<size_t>(lim);
	}
	if (auto v = find_query_param(req_target, "level")) {
		if (!v->empty() && !log::parse_log_level(*v, filter.min_level)) {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "invalid_level", "invalid_request_error",
			                "invalid 'level' (expected error, warn, info, or debug)",
			                cors);
			return false;
		}
	}
	if (auto v = find_query_param(req_target, "component"))
		filter.component = *v;
	if (auto v = find_query_param(req_target, "q"))
		filter.query = *v;
	return true;
}

} /* namespace */

bool CinderRouterServer::require_logs_loopback(
	int client_fd, const std::unordered_map<std::string, std::string> &headers,
	const http::HttpReplyContext &cors, const char *endpoint_label)
{
	if (!opts_.api_key.empty())
		return true;
	http::HttpReplyContext err_ctx{};
	err_ctx.request_id = cors.request_id;
	if (!http::is_loopback_peer(client_fd)) {
		send_error_json(client_fd, 403, false, "permission_error", "loopback_required",
		                "permission_error",
		                std::string(endpoint_label) +
		                        " requires loopback access or --api-key authentication",
		                err_ctx);
		return false;
	}
	std::string hdr_err;
	if (!http::validate_loopback_request_headers(headers, &hdr_err)) {
		send_error_json(client_fd, 403, false, "permission_error", "origin_forbidden",
		                "permission_error",
		                hdr_err.empty() ? "cross-origin log request rejected" : hdr_err,
		                err_ctx);
		return false;
	}
	return true;
}

void CinderRouterServer::handle_logs_list(
	int client_fd, const http::HttpReplyContext &cors, std::string_view req_target,
	const std::unordered_map<std::string, std::string> &headers)
{
	if (!require_logs_loopback(client_fd, headers, cors, "GET /v1/logs"))
		return;

	log::LogFilter filter;
	bool has_after = false;
	if (!parse_router_log_query_filter(client_fd, cors, req_target, filter, has_after))
		return;
	const bool has_cursor = has_after;

	const std::optional<std::string> model_q = find_query_param(req_target, "model");
	uint64_t next_seq = 0u;
	std::vector<log::LogRecord> recs;
	if (model_q.has_value()) {
		const RouterConfig cfg = copy_config();
		const RouterModelConfig *m = nullptr;
		const RouterProfile *prof = nullptr;
		if (model_q->empty() || !resolve_router_model_name(cfg, *model_q, m, prof) || !m) {
			send_error_json(client_fd, 404, false, "invalid_request_error",
			                "model_not_found", "not_found_error",
			                "unknown model: " + *model_q, cors);
			return;
		}
		record_router_req_status(client_fd, 200, m->id);
		recs = read_child_log_records(runtime_dir_, m->id, filter, &next_seq, nullptr,
		                              has_cursor);
	} else {
		log::LogFilter snap_filter = filter;
		if (!has_cursor)
			snap_filter.limit = SIZE_MAX;
		recs = log::snapshot_ring(snap_filter, &next_seq);
		if (!has_cursor && filter.limit > 0u && recs.size() > filter.limit) {
			recs.erase(recs.begin(),
			           recs.end() - static_cast<std::ptrdiff_t>(filter.limit));
		}
	}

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
	out += json_stringify(make_router_logging_config_json(log::runtime_state()));
	out += "}";
	send_http_response(client_fd, 200, "application/json", out, cors);
}

void CinderRouterServer::handle_logs_stream(
	int client_fd, const http::HttpReplyContext &cors, std::string_view req_target,
	const std::unordered_map<std::string, std::string> &headers)
{
	if (!require_logs_loopback(client_fd, headers, cors, "GET /v1/logs/stream"))
		return;

	log::LogFilter filter;
	bool has_after = false;
	if (!parse_router_log_query_filter(client_fd, cors, req_target, filter, has_after))
		return;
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

	const std::optional<std::string> model_q = find_query_param(req_target, "model");
	bool child_mode = false;
	std::string target_model_id;
	if (model_q.has_value()) {
		const RouterConfig cfg = copy_config();
		const RouterModelConfig *m = nullptr;
		const RouterProfile *prof = nullptr;
		if (model_q->empty() || !resolve_router_model_name(cfg, *model_q, m, prof) || !m) {
			send_error_json(client_fd, 404, false, "invalid_request_error",
			                "model_not_found", "not_found_error",
			                "unknown model: " + *model_q, cors);
			return;
		}
		child_mode = true;
		target_model_id = m->id;
	}

	int cur = active_log_streams_.load(std::memory_order_relaxed);
	while (cur < 8 &&
	       !active_log_streams_.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel,
	                                                  std::memory_order_relaxed)) {}
	if (cur >= 8) {
		send_error_json(client_fd, 429, false, "rate_limit_error", "too_many_log_streams",
		                "rate_limit_error", "too many concurrent log streams (max 8)",
		                cors);
		return;
	}
	struct StreamGuard {
		std::atomic<int> &ctr;
		~StreamGuard()
		{
			ctr.fetch_sub(1, std::memory_order_acq_rel);
		}
	} stream_guard{active_log_streams_};

	if (!http::send_sse_headers(client_fd, cors, "text/event-stream; charset=utf-8"))
		return;
	record_router_req_status(client_fd, 200, target_model_id, /*stream=*/true);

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
			if (!http::send_chunked_frame(client_fd, frame))
				return false;
			if (rec.seq > last_seq)
				last_seq = rec.seq;
			last_send = std::chrono::steady_clock::now();
		}
		return true;
	};

	auto client_gone = [&]() -> bool {
		if (stop_requested_.load(std::memory_order_acquire))
			return true;
		pollfd pfd{client_fd, POLLIN | POLLHUP | POLLERR, 0};
		const int pr = ::poll(&pfd, 1, 0);
		if (pr > 0 && client_disconnected(client_fd, pfd.revents))
			return true;
		return false;
	};

	if (child_mode) {
		ChildLogCursor cursor;
		uint64_t snap_next = last_seq;
		const std::vector<log::LogRecord> backlog = read_child_log_records(
			runtime_dir_, target_model_id, filter, &snap_next, &cursor, has_cursor);
		if (!send_batch(backlog))
			return;
		if (snap_next > last_seq)
			last_seq = snap_next;

		const size_t backlog_limit = filter.limit > 0u ? filter.limit : 200u;
		bool drain_immediately = has_cursor && (backlog.size() >= backlog_limit);

		while (!stop_requested_.load(std::memory_order_acquire)) {
			if (client_gone())
				return;
			if (!drain_immediately) {
				for (int slice = 0; slice < 4; ++slice) {
					if (stop_requested_.load(std::memory_order_acquire) ||
					    client_gone()) {
						return;
					}
					std::this_thread::sleep_for(std::chrono::milliseconds(50));
				}
			}
			if (stop_requested_.load(std::memory_order_acquire) || client_gone())
				return;

			bool reset = false;
			log::LogFilter poll_filter = filter;
			poll_filter.after_seq = last_seq;
			poll_filter.limit = 2000u;
			const std::vector<log::LogRecord> batch = poll_child_log_records(
				runtime_dir_, target_model_id, poll_filter, cursor, &reset);
			if (reset)
				last_seq = 0u;
			drain_immediately = (batch.size() >= poll_filter.limit);
			if (!batch.empty()) {
				if (!send_batch(batch))
					return;
			} else if (std::chrono::steady_clock::now() - last_send >=
			           std::chrono::seconds(15)) {
				if (!http::send_chunked_frame(client_fd, ": keepalive\n\n"))
					return;
				last_send = std::chrono::steady_clock::now();
			}
		}
	} else {
		if (!has_cursor) {
			log::LogFilter snap_filter = filter;
			snap_filter.limit = SIZE_MAX;
			uint64_t snap_next = last_seq;
			std::vector<log::LogRecord> batch =
				log::snapshot_ring(snap_filter, &snap_next);
			if (filter.limit > 0u && batch.size() > filter.limit) {
				batch.erase(batch.begin(),
				            batch.end() -
				                    static_cast<std::ptrdiff_t>(filter.limit));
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
			if (client_gone())
				return;
			(void)log::wait_for_ring(last_seq, 250);
			if (stop_requested_.load(std::memory_order_acquire) || client_gone())
				return;

			uint64_t snap_next = last_seq;
			filter.after_seq = last_seq;
			filter.limit = 2000u;
			const std::vector<log::LogRecord> batch =
				log::snapshot_ring(filter, &snap_next);
			if (!batch.empty()) {
				if (!send_batch(batch))
					return;
			} else if (std::chrono::steady_clock::now() - last_send >=
			           std::chrono::seconds(15)) {
				if (!http::send_chunked_frame(client_fd, ": keepalive\n\n"))
					return;
				last_send = std::chrono::steady_clock::now();
			}
			if (snap_next > last_seq)
				last_seq = snap_next;
		}
	}

	(void)http::send_chunked_eof(client_fd);
}

void CinderRouterServer::handle_logs_config(
	int client_fd, const http::HttpReplyContext &cors, const std::string &body,
	const std::unordered_map<std::string, std::string> &headers)
{
	if (!require_logs_loopback(client_fd, headers, cors, "POST /v1/logs/config"))
		return;

	JsonValue j;
	std::string jerr;
	if (json_parse(body, j, &jerr) != 0 || !j.is_object()) {
		send_error_json(client_fd, 400, false, "invalid_request_error", "invalid_json",
		                "invalid_request_error",
		                jerr.empty() ? "request body must be a JSON object" : jerr, cors);
		return;
	}

	std::optional<log::LogLevel> level_opt;
	std::optional<bool> log_prompts_opt;
	std::optional<bool> full_logging_opt;

	for (const auto &[k, v] : j.as_object()) {
		if (k == "level") {
			if (!v.is_string()) {
				send_error_json(client_fd, 400, false, "invalid_request_error",
				                "invalid_param", "invalid_request_error",
				                "'level' must be a string", cors);
				return;
			}
			log::LogLevel lvl = log::LogLevel::Info;
			if (!log::parse_log_level(v.as_string(), lvl)) {
				send_error_json(
					client_fd, 400, false, "invalid_request_error",
					"invalid_level", "invalid_request_error",
					"invalid 'level' (expected error, warn, info, or debug)",
					cors);
				return;
			}
			level_opt = lvl;
		} else if (k == "log_prompts") {
			if (!v.is_bool()) {
				send_error_json(client_fd, 400, false, "invalid_request_error",
				                "invalid_param", "invalid_request_error",
				                "'log_prompts' must be a boolean", cors);
				return;
			}
			log_prompts_opt = v.as_bool();
		} else if (k == "full_logging") {
			if (!v.is_bool()) {
				send_error_json(client_fd, 400, false, "invalid_request_error",
				                "invalid_param", "invalid_request_error",
				                "'full_logging' must be a boolean", cors);
				return;
			}
			full_logging_opt = v.as_bool();
		} else {
			send_error_json(client_fd, 400, false, "invalid_request_error",
			                "unknown_field", "invalid_request_error",
			                "unknown field '" + k + "' in /v1/logs/config", cors);
			return;
		}
	}

	std::string warning;
	const log::LogRuntimeState st =
		log::update_runtime_config(level_opt, log_prompts_opt, full_logging_opt, &warning);

	{
		std::lock_guard<std::mutex> clk(cfg_mu_);
		cfg_.log.level = st.configured_level;
		cfg_.log.log_prompts = st.log_prompts;
		cfg_.log.full_logging = st.full_logging;
	}

	if (pool_) {
		pool_->set_runtime_log_overrides(st.configured_level, st.log_prompts,
		                                 st.full_logging);
		JsonValue fwd = JsonValue::make_object();
		fwd["level"] = log::log_level_name(st.configured_level);
		fwd["log_prompts"] = st.log_prompts;
		fwd["full_logging"] = st.full_logging;
		const std::string fwd_body = json_stringify(fwd);

		const PoolStatusSnapshot snap = pool_->snapshot();
		for (const SlotStatus &sl : snap.slots) {
			if (sl.state != SlotState::Ready)
				continue;
			AcquireResult acq = pool_->acquire_observer(sl.id);
			if (!acq.ok())
				continue;
			const uint16_t child_port = acq.lease.port();
			int up_fd = connect_loopback_with_timeout(child_port, 1000);
			if (up_fd < 0)
				continue;
			std::ostringstream up_req;
			up_req << "POST /v1/logs/config HTTP/1.1\r\n"
			       << "Host: 127.0.0.1:" << child_port << "\r\n"
			       << "Authorization: Bearer " << acq.lease.child_token() << "\r\n"
			       << "Content-Type: application/json\r\n"
			       << "Content-Length: " << fwd_body.size() << "\r\n";
			if (!cors.request_id.empty() && !http::has_bare_cr_or_lf(cors.request_id))
				up_req << "X-Request-Id: " << cors.request_id << "\r\n";
			up_req << "Connection: close\r\n\r\n" << fwd_body;
			const std::string req_str = up_req.str();
			if (http::send_all_fd(up_fd, req_str.data(), req_str.size(), 1500)) {
				http::HttpResponseHead ignore_head;
				std::string ignore_left;
				(void)http::read_http_response_head(up_fd, ignore_left, ignore_head,
				                                    1500, nullptr);
			}
			::close(up_fd);
		}
	}

	JsonValue resp = JsonValue::make_object();
	resp["status"] = "ok";
	resp["config"] = make_router_logging_config_json(st);
	resp["warning"] = warning;
	send_http_response(client_fd, 200, "application/json", json_stringify(resp), cors);
}

} /* namespace cinder::cli */
