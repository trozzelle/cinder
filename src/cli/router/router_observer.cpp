/*
 * Cinder CLI: src/cli/router/router_observer.cpp
 *
 * Loopback child connection, client disconnect detection, SSE/NDJSON model rewriting,
 * and non-waking observer child GET proxy (/v1/status?model=, /metrics?model=, /slots?model=).
 */
#include "cli/cinder_router.h"
#include "cli/router/internal/router_internal.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_router_config.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#include <utility>

namespace cinder::cli
{

namespace router_internal
{

int connect_loopback_with_timeout(uint16_t port, int timeout_ms)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return -errno;
	set_nosigpipe(fd);
	set_cloexec(fd);
	set_nonblock(fd);

	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(port);
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

	int rc = ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
	if (rc != 0) {
		if (errno != EINPROGRESS) {
			int e = errno;
			::close(fd);
			return -e;
		}
		pollfd pfd{fd, POLLOUT, 0};
		int pr = ::poll(&pfd, 1, timeout_ms);
		if (pr <= 0) {
			int e = (pr == 0) ? ETIMEDOUT : errno;
			::close(fd);
			return -e;
		}
		int so_err = 0;
		socklen_t slen = sizeof(so_err);
		if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) != 0 || so_err != 0) {
			int e = (so_err != 0) ? so_err : errno;
			::close(fd);
			return -e;
		}
	}

	int fl = ::fcntl(fd, F_GETFL, 0);
	if (fl >= 0)
		(void)::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
	int one = 1;
	(void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
	return fd;
}

bool client_disconnected(int client_fd, short revents)
{
	if (revents & (POLLHUP | POLLERR | POLLNVAL))
		return true;
	if (revents & POLLIN) {
		/* Drain any unexpected pipelined bytes so POLLIN never busy-spins. */
		char discard[256];
		ssize_t n = ::recv(client_fd, discard, sizeof(discard), MSG_DONTWAIT);
		if (n == 0)
			return true;
		if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
			return true;
	}
	return false;
}

std::string_view skip_json_ws(std::string_view sv)
{
	while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' ||
	                       sv.front() == '\n')) {
		sv.remove_prefix(1u);
	}
	return sv;
}

/* Rewrite top-level "model", Anthropic "message.model", and Responses "response.model"
 * in one parsed SSE event and serialize it back into SSE wire framing. */
std::string rewrite_sse_event_model(const http::SseEvent &ev, const std::string &requested_model)
{
	std::string_view payload = skip_json_ws(ev.data);

	std::string rewritten_data;
	bool changed = false;
	if (!payload.empty() && payload != "[DONE]" && payload.front() == '{') {
		JsonValue obj;
		if (json_parse(payload, obj, nullptr,
		               JsonParseOptions{.preserve_key_order = true}) == 0 &&
		    obj.is_object()) {
			if (const JsonValue *mv = obj.find("model"); mv && mv->is_string()) {
				obj["model"] = requested_model;
				changed = true;
			}
			if (const JsonValue *msg = obj.find("message"); msg && msg->is_object()) {
				if (const JsonValue *mm = msg->find("model");
				    mm && mm->is_string()) {
					obj["message"]["model"] = requested_model;
					changed = true;
				}
			}
			if (const JsonValue *resp = obj.find("response");
			    resp && resp->is_object()) {
				if (const JsonValue *rm = resp->find("model");
				    rm && rm->is_string()) {
					obj["response"]["model"] = requested_model;
					changed = true;
				}
			}
			if (changed) {
				rewritten_data =
					json_dumps_python(obj, JsonDumpsOptions{.compact = true});
			}
		}
	}

	if (!changed)
		return http::format_sse_event(ev);
	http::SseEvent out_ev = ev;
	out_ev.data = std::move(rewritten_data);
	return http::format_sse_event(out_ev);
}

bool try_extract_sse_response_id_payload(std::string_view payload, std::string &out_id)
{
	payload = skip_json_ws(payload);
	if (payload.empty() || payload == "[DONE]" || payload.front() != '{')
		return false;

	JsonValue obj;
	if (json_parse(payload, obj) != 0 || !obj.is_object())
		return false;

	if (const JsonValue *resp = obj.find("response"); resp && resp->is_object()) {
		if (const JsonValue *idv = resp->find("id");
		    idv && idv->is_string() && !idv->as_string().empty()) {
			out_id = idv->as_string();
			return true;
		}
	}
	if (const JsonValue *tv = obj.find("type");
	    tv && tv->is_string() && tv->as_string() == "response.created") {
		if (const JsonValue *idv = obj.find("id");
		    idv && idv->is_string() && !idv->as_string().empty()) {
			out_id = idv->as_string();
			return true;
		}
	}
	return false;
}

std::string rewrite_ndjson_line_model(std::string_view line, const std::string &requested_model)
{
	std::string_view ending;
	std::string_view core = line;
	if (core.size() >= 2u && core.substr(core.size() - 2u) == "\r\n") {
		ending = "\r\n";
		core.remove_suffix(2u);
	} else if (!core.empty() && core.back() == '\n') {
		ending = "\n";
		core.remove_suffix(1u);
	}
	const std::string trimmed = trim_ws(core);
	if (trimmed.empty() || trimmed.front() != '{')
		return std::string(line);
	JsonValue obj;
	if (json_parse(trimmed, obj, nullptr, JsonParseOptions{.preserve_key_order = true}) != 0 ||
	    !obj.is_object()) {
		return std::string(line);
	}
	const JsonValue *mv = obj.find("model");
	if (!mv || !mv->is_string())
		return std::string(line);
	obj["model"] = requested_model;
	return json_dumps_python(obj, JsonDumpsOptions{.compact = true}) + std::string(ending);
}

} /* namespace router_internal */

using namespace router_internal;

void CinderRouterServer::handle_observer_child_get(int client_fd,
                                                   const http::HttpReplyContext &cors,
                                                   std::string_view req_target,
                                                   std::string_view child_path)
{
	const std::string requested = query_param(req_target, "model");
	if (requested.empty()) {
		send_error_json(client_fd, 400, false, "invalid_request_error", "model_required",
		                "invalid_request_error", "query parameter 'model' is required",
		                cors);
		return;
	}
	const RouterConfig cfg = copy_config();
	const RouterModelConfig *m = nullptr;
	const RouterProfile *prof = nullptr;
	if (!resolve_router_model_name(cfg, requested, m, prof) || !m) {
		send_error_json(client_fd, 404, false, "invalid_request_error", "model_not_found",
		                "not_found_error", "unknown model: " + requested, cors);
		return;
	}

	AcquireResult acq = pool_->acquire_observer(m->id);
	if (!acq.ok()) {
		int st = 503;
		const char *openai_type = "server_error";
		const char *anthropic_type = "overloaded_error";
		if (acq.error == AcquireError::NotFound) {
			st = 404;
			openai_type = "invalid_request_error";
			anthropic_type = "not_found_error";
		} else if (acq.error == AcquireError::NotLoaded) {
			st = 409;
			openai_type = "invalid_request_error";
			anthropic_type = "invalid_request_error";
		}
		send_error_json(client_fd, st, false, openai_type, acquire_error_name(acq.error),
		                anthropic_type, acq.message, cors);
		return;
	}

	const uint16_t child_port = acq.lease.port();
	int upstream_fd = connect_loopback_with_timeout(child_port, 2000);
	auto fail_telemetry = [&](const std::string &why) {
		send_error_json(client_fd, 502, false, "server_error",
		                "model_telemetry_unavailable", "api_error", why, cors);
	};
	if (upstream_fd < 0) {
		fail_telemetry("failed to connect to model child for '" + m->id +
		               "': " + std::strerror(-upstream_fd));
		return;
	}

	register_upstream_fd(upstream_fd);
	struct UpstreamGuard {
		CinderRouterServer *self;
		int fd;
		~UpstreamGuard()
		{
			if (fd >= 0) {
				self->unregister_upstream_fd(fd);
				::close(fd);
			}
		}
	} up_guard{this, upstream_fd};

	struct timeval tv{};
	tv.tv_sec = 3;
	tv.tv_usec = 0;
	(void)::setsockopt(upstream_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)::setsockopt(upstream_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
	auto remaining_ms = [&]() -> int {
		const auto now = std::chrono::steady_clock::now();
		if (now >= deadline)
			return 0;
		const auto ms =
			std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
				.count();
		return ms <= 0 ? 1 : static_cast<int>(ms);
	};

	std::ostringstream up_req;
	up_req << "GET " << child_path << " HTTP/1.1\r\n"
	       << "Host: 127.0.0.1:" << child_port << "\r\n"
	       << "Authorization: Bearer " << acq.lease.child_token() << "\r\n";
	if (!cors.request_id.empty() && !http::has_bare_cr_or_lf(cors.request_id))
		up_req << "X-Request-Id: " << cors.request_id << "\r\n";
	up_req << "Connection: close\r\n\r\n";
	const std::string up_req_str = up_req.str();
	if (!http::send_all_fd(upstream_fd, up_req_str.data(), up_req_str.size(), remaining_ms())) {
		fail_telemetry("failed to send telemetry request to model child '" + m->id + "'");
		return;
	}

	http::HttpResponseHead up_head;
	std::string leftover;
	std::string head_err;
	if (http::read_http_response_head(upstream_fd, leftover, up_head, remaining_ms(), nullptr,
	                                  &head_err) != 0) {
		fail_telemetry(head_err.empty()
		                       ? ("model child telemetry timed out for '" + m->id + "'")
		                       : head_err);
		return;
	}
	if (up_head.status_code < 200 || up_head.status_code > 599) {
		fail_telemetry("unexpected upstream telemetry status " +
		               std::to_string(up_head.status_code) + " from model child '" + m->id +
		               "'");
		return;
	}

	constexpr size_t kMaxObserverBodyBytes = 4u * 1024u * 1024u;
	std::string resp_body;
	/* RFC 9112 §6.3: 204 and 304 responses never carry a message body, even if
	 * descriptive Content-Length or Transfer-Encoding headers are present. */
	if (up_head.status_code != 204 && up_head.status_code != 304) {
		auto poll_read_ready = [&]() -> bool {
			for (;;) {
				if (stop_requested_.load(std::memory_order_acquire))
					return false;
				const int rem = remaining_ms();
				if (rem <= 0)
					return false;
				pollfd pfd{upstream_fd, POLLIN, 0};
				const int pr = ::poll(&pfd, 1, rem);
				if (pr < 0 && errno == EINTR)
					continue;
				return pr > 0;
			}
		};

		if (up_head.chunked) {
			http::IncrementalChunkDecoder dec;
			std::string chunk_err;
			if (!leftover.empty()) {
				const auto st = dec.feed(leftover, resp_body, kMaxObserverBodyBytes,
				                         &chunk_err);
				if (st == http::IncrementalChunkDecoder::Status::Error) {
					fail_telemetry(chunk_err.empty()
					                       ? "invalid chunked telemetry body"
					                       : chunk_err);
					return;
				}
			}
			char buf[8192];
			while (!dec.finished()) {
				if (!poll_read_ready()) {
					fail_telemetry(
						"model child telemetry timed out reading chunked "
						"body");
					return;
				}
				const ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
				if (n < 0) {
					if (errno == EINTR || errno == EAGAIN ||
					    errno == EWOULDBLOCK) {
						continue;
					}
					fail_telemetry("error reading chunked telemetry body");
					return;
				}
				if (n == 0) {
					fail_telemetry(
						"model child closed connection during chunked "
						"telemetry");
					return;
				}
				const auto st =
					dec.feed(std::string_view(buf, static_cast<size_t>(n)),
				                 resp_body, kMaxObserverBodyBytes, &chunk_err);
				if (st == http::IncrementalChunkDecoder::Status::Error) {
					fail_telemetry(chunk_err.empty()
					                       ? "invalid chunked telemetry body"
					                       : chunk_err);
					return;
				}
			}
		} else if (up_head.has_content_length) {
			if (up_head.content_length > kMaxObserverBodyBytes) {
				fail_telemetry(
					"model child telemetry response exceeds 4 MiB limit");
				return;
			}
			resp_body.reserve(up_head.content_length);
			if (!leftover.empty()) {
				const size_t take =
					std::min(leftover.size(), up_head.content_length);
				resp_body.append(leftover.data(), take);
			}
			char buf[8192];
			while (resp_body.size() < up_head.content_length) {
				if (!poll_read_ready()) {
					fail_telemetry(
						"model child telemetry timed out reading body");
					return;
				}
				const size_t want = std::min(sizeof(buf), up_head.content_length -
				                                                  resp_body.size());
				const ssize_t n = ::recv(upstream_fd, buf, want, 0);
				if (n < 0) {
					if (errno == EINTR || errno == EAGAIN ||
					    errno == EWOULDBLOCK) {
						continue;
					}
					fail_telemetry("error reading model child telemetry body");
					return;
				}
				if (n == 0) {
					fail_telemetry("model child closed connection before "
					               "Content-Length");
					return;
				}
				resp_body.append(buf, static_cast<size_t>(n));
			}
		} else {
			if (leftover.size() > kMaxObserverBodyBytes) {
				fail_telemetry(
					"model child telemetry response exceeds 4 MiB limit");
				return;
			}
			resp_body = std::move(leftover);
			char buf[8192];
			for (;;) {
				if (!poll_read_ready()) {
					fail_telemetry(
						"model child telemetry timed out reading body");
					return;
				}
				const ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
				if (n < 0) {
					if (errno == EINTR || errno == EAGAIN ||
					    errno == EWOULDBLOCK) {
						continue;
					}
					fail_telemetry("error reading model child telemetry body");
					return;
				}
				if (n == 0)
					break;
				if (resp_body.size() + static_cast<size_t>(n) >
				    kMaxObserverBodyBytes) {
					fail_telemetry(
						"model child telemetry response exceeds 4 MiB "
						"limit");
					return;
				}
				resp_body.append(buf, static_cast<size_t>(n));
			}
		}
	}

	std::string content_type;
	if (auto it = up_head.headers.find("content-type"); it != up_head.headers.end())
		content_type = it->second;
	if (content_type.empty()) {
		content_type = (child_path == "/metrics") ? "text/plain; charset=utf-8"
		                                          : "application/json";
	}
	send_http_response(client_fd, up_head.status_code, content_type.c_str(), resp_body, cors);
}

} /* namespace cinder::cli */
