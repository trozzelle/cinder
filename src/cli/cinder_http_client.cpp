/*
 * Cinder CLI: src/cli/cinder_http_client.cpp
 */

#include "cli/cinder_http_client.h"
#include "base/http_transport.h"
#include "base/net_socket.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;

namespace cinder::cli {
namespace {

constexpr size_t kMaxHttpBodyBytes = 16u * 1024u * 1024u;
constexpr int kPollSliceMs = 50;

using Clock = std::chrono::steady_clock;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string trim_ws(std::string_view s)
{
	size_t lo = 0u;
	while (lo < s.size() && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n'))
		++lo;
	size_t hi = s.size();
	while (hi > lo && (s[hi - 1u] == ' ' || s[hi - 1u] == '\t' || s[hi - 1u] == '\r' || s[hi - 1u] == '\n'))
		--hi;
	return std::string(s.substr(lo, hi - lo));
}

struct ScopedFd {
	int fd = -1;
	~ScopedFd()
	{
		if (fd >= 0)
			::close(fd);
	}
};

struct DeadlineSpec {
	bool has_deadline = true;
	Clock::time_point tp{};
};

DeadlineSpec make_deadline(int timeout_ms, int default_ms)
{
	if (timeout_ms < 0)
		return DeadlineSpec{false, {}};
	const int effective_ms = (timeout_ms > 0) ? timeout_ms : default_ms;
	return DeadlineSpec{true, Clock::now() + std::chrono::milliseconds(effective_ms)};
}

int remaining_ms(DeadlineSpec dl)
{
	if (!dl.has_deadline)
		return -1;
	const auto now = Clock::now();
	if (now >= dl.tp)
		return 0;
	const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(dl.tp - now).count();
	return static_cast<int>(std::min<int64_t>(ms, 3600000));
}

/* Connect via the shared TCP/AF_UNIX helper, then restore the non-blocking,
 * SIGPIPE-free mode the poll-driven I/O below expects. */
int connect_endpoint(const cinder::HttpEndpoint &ep, DeadlineSpec dl,
                     const volatile sig_atomic_t *cancel_flag, int &out_fd, std::string *err)
{
	out_fd = -1;
	const int ms = dl.has_deadline ? std::max(1, remaining_ms(dl)) : 5000;
	const int fd = cinder::connect_http_endpoint(ep, ms, cancel_flag, err);
	if (fd < 0)
		return fd;
#ifdef SO_NOSIGPIPE
	int one = 1;
	(void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
	const int flags = ::fcntl(fd, F_GETFL, 0);
	if (flags >= 0)
		(void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
	out_fd = fd;
	return 0;
}

int poll_fd_until(int fd, short events, DeadlineSpec dl, const volatile sig_atomic_t *cancel_flag,
                  std::string *err)
{
	while (true) {
		if (cancel_flag && *cancel_flag) {
			set_err(err, "request cancelled");
			return -ECANCELED;
		}
		int wait_ms = kPollSliceMs;
		if (dl.has_deadline) {
			const int rem = remaining_ms(dl);
			if (rem <= 0) {
				set_err(err, "request timed out");
				return -ETIMEDOUT;
			}
			wait_ms = std::min(rem, kPollSliceMs);
		}
		struct pollfd pfd{};
		pfd.fd     = fd;
		pfd.events = events;
		const int pr = ::poll(&pfd, 1, wait_ms);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			set_err(err, std::string("poll() failed: ") + std::strerror(errno));
			return -errno;
		}
		if (pr == 0)
			continue;
		return 0;
	}
}

int send_all_with_deadline(int fd, std::string_view data, DeadlineSpec dl,
                           const volatile sig_atomic_t *cancel_flag, std::string *err)
{
	if (http::send_all_fd(fd, data.data(), data.size(), remaining_ms(dl), cancel_flag))
		return 0;
	if (cancel_flag && *cancel_flag) {
		set_err(err, "request cancelled");
		return -ECANCELED;
	}
	if (dl.has_deadline && remaining_ms(dl) <= 0) {
		set_err(err, "request timed out");
		return -ETIMEDOUT;
	}
	set_err(err, "failed sending HTTP request");
	return -ECONNRESET;
}

bool valid_header_token(std::string_view s)
{
	return !http::has_bare_cr_or_lf(s) && s.find('\0') == std::string_view::npos;
}

std::string build_http_request_head(const char *method, const cinder::HttpEndpoint &u,
                                    const std::string &bearer_token, const char *accept,
                                    const std::string *body,
                                    const char *content_type = "application/json",
                                    const std::string &last_event_id = {})
{
	std::string req;
	req.reserve(256u);
	req += method;
	req += " ";
	req += u.path;
	req += " HTTP/1.1\r\nHost: ";
	req += u.host_header;
	req += "\r\nAccept: ";
	req += accept;
	if (!bearer_token.empty()) {
		req += "\r\nAuthorization: Bearer ";
		req += bearer_token;
	}
	if (!last_event_id.empty()) {
		req += "\r\nLast-Event-ID: ";
		req += last_event_id;
	}
	if (body != nullptr) {
		req += "\r\nContent-Type: ";
		req += (content_type && content_type[0] != '\0') ? content_type
		                                                 : "application/json";
		req += "\r\nContent-Length: ";
		req += std::to_string(body->size());
	}
	req += "\r\nConnection: close\r\n\r\n";
	return req;
}

int send_http_request(int fd, std::string_view head, const std::string *body, DeadlineSpec dl,
                      const volatile sig_atomic_t *cancel_flag, std::string *err)
{
	int rc = send_all_with_deadline(fd, head, dl, cancel_flag, err);
	if (rc == 0 && body != nullptr && !body->empty())
		rc = send_all_with_deadline(fd, *body, dl, cancel_flag, err);
	return rc;
}

int read_buffered_body(int fd, const http::HttpResponseHead &hdrs, const std::string &leftover,
                       DeadlineSpec dl, const volatile sig_atomic_t *cancel_flag, size_t max_bytes,
                       std::string &out_body, std::string *err)
{
	out_body.clear();
	if (hdrs.chunked) {
		http::IncrementalChunkDecoder dec;
		if (!leftover.empty()) {
			const auto st = dec.feed(leftover, out_body, max_bytes, err);
			if (st == http::IncrementalChunkDecoder::Status::Error)
				return dec.overflowed() ? -EOVERFLOW : -EPROTO;
			if (st == http::IncrementalChunkDecoder::Status::Done)
				return 0;
		}
		char buf[8192];
		while (!dec.finished()) {
			const int pr = poll_fd_until(fd, POLLIN, dl, cancel_flag, err);
			if (pr != 0)
				return pr;
			const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
			if (n < 0) {
				if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
					continue;
				set_err(err, std::string("recv() failed reading chunked body: ") + std::strerror(errno));
				return -errno;
			}
			if (n == 0) {
				set_err(err, "connection closed before chunked response completed");
				return -ECONNRESET;
			}
			const auto st = dec.feed(std::string_view(buf, static_cast<size_t>(n)),
			                         out_body, max_bytes, err);
			if (st == http::IncrementalChunkDecoder::Status::Error)
				return dec.overflowed() ? -EOVERFLOW : -EPROTO;
		}
		return 0;
	}

	if (hdrs.has_content_length) {
		if (hdrs.content_length > max_bytes) {
			set_err(err, "HTTP response body exceeds limit");
			return -EOVERFLOW;
		}
		out_body.reserve(hdrs.content_length);
		if (!leftover.empty()) {
			const size_t take = std::min(leftover.size(), hdrs.content_length);
			out_body.append(leftover.data(), take);
		}
		char buf[8192];
		while (out_body.size() < hdrs.content_length) {
			const int pr = poll_fd_until(fd, POLLIN, dl, cancel_flag, err);
			if (pr != 0)
				return pr;
			const size_t want = std::min(sizeof(buf), hdrs.content_length - out_body.size());
			const ssize_t n = ::recv(fd, buf, want, 0);
			if (n < 0) {
				if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
					continue;
				set_err(err, std::string("recv() failed reading body: ") + std::strerror(errno));
				return -errno;
			}
			if (n == 0) {
				set_err(err, "connection closed before Content-Length satisfied");
				return -ECONNRESET;
			}
			out_body.append(buf, static_cast<size_t>(n));
		}
		return 0;
	}

	/* EOF-delimited body */
	if (leftover.size() > max_bytes) {
		set_err(err, "HTTP response body exceeds limit");
		return -EOVERFLOW;
	}
	out_body = leftover;
	char buf[8192];
	while (true) {
		const int pr = poll_fd_until(fd, POLLIN, dl, cancel_flag, err);
		if (pr != 0)
			return pr;
		const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
				continue;
			set_err(err, std::string("recv() failed reading body: ") + std::strerror(errno));
			return -errno;
		}
		if (n == 0)
			return 0;
		if (out_body.size() + static_cast<size_t>(n) > max_bytes) {
			set_err(err, "HTTP response body exceeds limit");
			return -EOVERFLOW;
		}
		out_body.append(buf, static_cast<size_t>(n));
	}
}

int http_roundtrip_buffered(const char *method, const std::string &url, const char *accept,
                            const std::string &content_type, const std::string *body,
                            const HttpRequestOptions &opts, HttpResponse &out, std::string *err)
{
	out = HttpResponse{};
	if (!valid_header_token(opts.bearer_token)) {
		set_err(err, "bearer token contains CR/LF characters");
		return -EINVAL;
	}
	if (content_type.empty() || !valid_header_token(content_type)) {
		set_err(err, "invalid Content-Type header");
		return -EINVAL;
	}
	cinder::HttpEndpoint u;
	int rc = cinder::parse_http_endpoint(url, u, err);
	if (rc != 0)
		return rc;

	const DeadlineSpec dl = make_deadline(opts.timeout_ms, 30000);

	ScopedFd sock;
	rc = connect_endpoint(u, dl, opts.cancel_flag, sock.fd, err);
	if (rc != 0)
		return rc;

	const std::string req_head = build_http_request_head(method, u, opts.bearer_token, accept,
	                                                     body, content_type.c_str());
	rc = send_http_request(sock.fd, req_head, body, dl, opts.cancel_flag, err);
	if (rc != 0)
		return rc;

	http::HttpResponseHead hdrs;
	std::string leftover;
	rc = http::read_http_response_head(sock.fd, leftover, hdrs, remaining_ms(dl),
	                                   opts.cancel_flag, err);
	if (rc != 0)
		return rc;

	out.status = hdrs.status_code;
	return read_buffered_body(sock.fd, hdrs, leftover, dl, opts.cancel_flag, kMaxHttpBodyBytes,
	                          out.body, err);
}

bool try_read_port_file(const std::string &path, uint16_t &out_port)
{
	const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return false;
	char buf[32];
	size_t total = 0u;
	while (total < sizeof(buf)) {
		const ssize_t n = ::read(fd, buf + total, sizeof(buf) - total);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			::close(fd);
			return false;
		}
		if (n == 0)
			break;
		total += static_cast<size_t>(n);
	}
	::close(fd);

	const std::string s = trim_ws(std::string_view(buf, total));
	if (s.empty())
		return false;
	uint32_t v = 0u;
	for (char c : s) {
		if (c < '0' || c > '9')
			return false;
		v = v * 10u + static_cast<uint32_t>(c - '0');
		if (v > 65535u)
			return false;
	}
	if (v == 0u)
		return false;
	out_port = static_cast<uint16_t>(v);
	return true;
}

} /* namespace */

int http_get(const std::string &url, const HttpRequestOptions &opts, HttpResponse &out,
             std::string *err)
{
	return http_roundtrip_buffered("GET", url, "application/json", "application/json", nullptr,
	                               opts, out, err);
}

int http_post_json(const std::string &url, const std::string &json_body,
                   const HttpRequestOptions &opts, HttpResponse &out, std::string *err)
{
	return http_roundtrip_buffered("POST", url, "application/json", "application/json",
	                               &json_body, opts, out, err);
}

int http_post_raw(const std::string &url, const std::string &content_type,
                  const std::string &raw_body, const HttpRequestOptions &opts, HttpResponse &out,
                  std::string *err)
{
	return http_roundtrip_buffered("POST", url, "*/*", content_type, &raw_body, opts, out, err);
}

bool is_sse_content_type(std::string_view content_type)
{
	return http::is_sse_content_type(content_type);
}

namespace
{

int http_stream_impl(const char *method, const std::string &url, const std::string &content_type,
                     const std::string *request_body, const HttpRequestOptions &opts,
                     HttpStreamResult &out,
                     const std::function<bool(std::string_view chunk)> &on_body_chunk,
                     const std::function<bool(const http::SseEvent &ev)> &on_sse_event,
                     bool require_sse_done, std::string *err)
{
	out = HttpStreamResult{};
	if (!on_body_chunk && !on_sse_event) {
		set_err(err, "stream callback is required");
		return -EINVAL;
	}
	if (!valid_header_token(opts.bearer_token)) {
		set_err(err, "bearer token contains CR/LF characters");
		return -EINVAL;
	}
	if (!valid_header_token(opts.last_event_id)) {
		set_err(err, "Last-Event-ID contains CR/LF characters");
		return -EINVAL;
	}
	if (request_body != nullptr &&
	    (content_type.empty() || !valid_header_token(content_type))) {
		set_err(err, "invalid Content-Type header");
		return -EINVAL;
	}
	cinder::HttpEndpoint u;
	int rc = cinder::parse_http_endpoint(url, u, err);
	if (rc != 0)
		return rc;

	const DeadlineSpec dl = make_deadline(opts.timeout_ms, 300000);

	ScopedFd sock;
	rc = connect_endpoint(u, dl, opts.cancel_flag, sock.fd, err);
	if (rc != 0)
		return rc;

	const char *accept = (on_sse_event && !on_body_chunk) ? "text/event-stream" : "*/*";
	const std::string req_head = build_http_request_head(
		method, u, opts.bearer_token, accept, request_body,
		request_body ? content_type.c_str() : nullptr, opts.last_event_id);
	const int send_rc =
		send_http_request(sock.fd, req_head, request_body, dl, opts.cancel_flag, err);
	if (send_rc == -ECANCELED || send_rc == -ETIMEDOUT)
		return send_rc;
	const std::string send_err_msg = (send_rc != 0 && err) ? *err : std::string{};

	http::HttpResponseHead hdrs;
	std::string leftover;
	const int head_timeout_ms = opts.inactivity_timeout
	                                    ? remaining_ms(make_deadline(opts.timeout_ms, 300000))
	                                    : remaining_ms(dl);
	rc = http::read_http_response_head(sock.fd, leftover, hdrs, head_timeout_ms,
	                                   opts.cancel_flag, err);
	if (rc != 0) {
		if (send_rc != 0) {
			if (!send_err_msg.empty())
				set_err(err, send_err_msg);
			return send_rc;
		}
		return rc;
	}

	out.status = hdrs.status_code;
	if (auto it = hdrs.headers.find("content-type"); it != hdrs.headers.end())
		out.content_type = it->second;

	if (hdrs.status_code < 200 || hdrs.status_code >= 300) {
		constexpr size_t kMaxErrorCap = 65536u;
		auto short_tp = Clock::now() + std::chrono::milliseconds(2000);
		if (dl.has_deadline && dl.tp < short_tp)
			short_tp = dl.tp;
		const DeadlineSpec err_dl{true, short_tp};

		if (hdrs.chunked) {
			http::IncrementalChunkDecoder err_dec;
			if (!leftover.empty()) {
				(void)err_dec.feed(leftover, out.error_body, kMaxErrorCap);
			}
			char ebuf[2048];
			while (!err_dec.finished() && out.error_body.size() < kMaxErrorCap &&
			       !err_dec.overflowed()) {
				std::string ignore;
				const int pr = poll_fd_until(sock.fd, POLLIN, err_dl,
				                             opts.cancel_flag, &ignore);
				if (pr == -ECANCELED) {
					set_err(err, "request cancelled");
					return -ECANCELED;
				}
				if (pr != 0)
					break;
				const ssize_t n = ::recv(sock.fd, ebuf, sizeof(ebuf), 0);
				if (n < 0 &&
				    (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
					continue;
				if (n <= 0)
					break;
				if (err_dec.feed(std::string_view(ebuf, static_cast<size_t>(n)),
				                 out.error_body, kMaxErrorCap) ==
				    http::IncrementalChunkDecoder::Status::Error)
					break;
			}
		} else {
			const size_t cap = hdrs.has_content_length
			                           ? std::min(kMaxErrorCap, hdrs.content_length)
			                           : kMaxErrorCap;
			out.error_body = leftover.substr(0u, cap);
			char ebuf[2048];
			while (out.error_body.size() < cap) {
				std::string ignore;
				const int pr = poll_fd_until(sock.fd, POLLIN, err_dl,
				                             opts.cancel_flag, &ignore);
				if (pr == -ECANCELED) {
					set_err(err, "request cancelled");
					return -ECANCELED;
				}
				if (pr != 0)
					break;
				const ssize_t n = ::recv(
					sock.fd, ebuf,
					std::min(sizeof(ebuf), cap - out.error_body.size()), 0);
				if (n < 0 &&
				    (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
					continue;
				if (n <= 0)
					break;
				out.error_body.append(ebuf, static_cast<size_t>(n));
			}
		}

		if (opts.cancel_flag && *opts.cancel_flag) {
			set_err(err, "request cancelled");
			return -ECANCELED;
		}

		std::string msg = "HTTP " + std::to_string(hdrs.status_code);
		const std::string trimmed = trim_ws(out.error_body);
		if (!trimmed.empty())
			msg += ": " + trimmed.substr(0u, 256u);
		set_err(err, msg);
		return -EIO;
	}

	const bool is_sse_ct = is_sse_content_type(out.content_type);
	const bool sse_mode = (on_sse_event && (is_sse_ct || !on_body_chunk));
	const bool bypass_max_bytes = opts.sse_unbounded && is_sse_ct && sse_mode;
	const size_t max_bytes = (!bypass_max_bytes && opts.max_response_bytes > 0u)
	                                 ? opts.max_response_bytes
	                                 : std::numeric_limits<size_t>::max();
	if (!hdrs.chunked && hdrs.has_content_length && hdrs.content_length > max_bytes) {
		set_err(err, "HTTP response body exceeds limit");
		return -EOVERFLOW;
	}

	http::SseFrameParser sse;
	http::IncrementalChunkDecoder chunked;
	size_t content_read = 0u;
	const size_t max_sse_bytes =
		(opts.max_sse_event_bytes > 0u) ? opts.max_sse_event_bytes : (1024u * 1024u);
	size_t cur_line_bytes = 0u;
	bool saw_done = false;
	bool stopped_by_callback = false;
	bool overflowed = false;

	auto check_line_budget = [&](std::string_view sv) -> bool {
		for (char c : sv) {
			if (c == '\n' || c == '\r') {
				cur_line_bytes = 0u;
			} else if (++cur_line_bytes > max_sse_bytes) {
				overflowed = true;
				return false;
			}
		}
		return true;
	};
	auto dispatch_sse = [&](const http::SseEvent &ev) -> bool {
		if (ev.data.size() > max_sse_bytes) {
			overflowed = true;
			return false;
		}
		if (ev.data == "[DONE]") {
			saw_done = true;
			return false;
		}
		if (!on_sse_event(ev)) {
			stopped_by_callback = true;
			return false;
		}
		return true;
	};
	auto dispatch_payload = [&](std::string_view decoded) -> int {
		if (sse_mode) {
			if (!decoded.empty() && !saw_done && !stopped_by_callback) {
				if (!check_line_budget(decoded)) {
					set_err(err, "SSE event exceeds configured size limit");
					return -EPROTO;
				}
				sse.feed(decoded, dispatch_sse);
				if (overflowed || sse.pending_bytes() > max_sse_bytes) {
					set_err(err, "SSE event exceeds configured size limit");
					return -EPROTO;
				}
			}
		} else if (!decoded.empty() && !stopped_by_callback) {
			if (!on_body_chunk(decoded))
				stopped_by_callback = true;
		}
		if (opts.cancel_flag && *opts.cancel_flag) {
			set_err(err, "request cancelled");
			return -ECANCELED;
		}
		return 0;
	};

	auto feed_raw = [&](std::string_view raw_bytes) -> int {
		if (hdrs.chunked) {
			std::string decoded;
			const auto cst = chunked.feed(raw_bytes, decoded, max_bytes, err);
			if (cst == http::IncrementalChunkDecoder::Status::Error)
				return chunked.overflowed() ? -EOVERFLOW : -EPROTO;
			const int drc = dispatch_payload(decoded);
			if (drc != 0)
				return drc;
			if (stopped_by_callback)
				return 1;
			return (cst == http::IncrementalChunkDecoder::Status::Done) ? 1 : 0;
		}
		std::string_view slice = raw_bytes;
		if (hdrs.has_content_length) {
			const size_t rem = (content_read < hdrs.content_length)
			                           ? (hdrs.content_length - content_read)
			                           : 0u;
			if (slice.size() > rem)
				slice = slice.substr(0u, rem);
		}
		if (max_bytes != std::numeric_limits<size_t>::max() &&
		    (content_read > max_bytes || slice.size() > max_bytes - content_read)) {
			set_err(err, "HTTP response body exceeds limit");
			return -EOVERFLOW;
		}
		content_read += slice.size();
		const int drc = dispatch_payload(slice);
		if (drc != 0)
			return drc;
		if (stopped_by_callback)
			return 1;
		if (hdrs.has_content_length)
			return (content_read >= hdrs.content_length) ? 1 : 0;
		return (sse_mode && saw_done) ? 1 : 0;
	};

	bool stream_complete =
		(!hdrs.chunked && hdrs.has_content_length && hdrs.content_length == 0u);
	if (!stream_complete && !leftover.empty()) {
		const int fr = feed_raw(leftover);
		if (fr < 0)
			return fr;
		if (fr > 0)
			stream_complete = true;
	}

	char buf[16384];
	while (!stream_complete && !stopped_by_callback) {
		const DeadlineSpec recv_dl =
			opts.inactivity_timeout ? make_deadline(opts.timeout_ms, 300000) : dl;
		const int pr = poll_fd_until(sock.fd, POLLIN, recv_dl, opts.cancel_flag, err);
		if (pr != 0)
			return pr;
		const ssize_t n = ::recv(sock.fd, buf, sizeof(buf), 0);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
				continue;
			set_err(err, std::string("recv() failed during stream: ") +
			                     std::strerror(errno));
			return -errno;
		}
		if (n == 0)
			break;
		const int fr = feed_raw(std::string_view(buf, static_cast<size_t>(n)));
		if (fr < 0)
			return fr;
		if (fr > 0) {
			stream_complete = true;
			break;
		}
	}

	if (opts.cancel_flag && *opts.cancel_flag) {
		set_err(err, "request cancelled");
		return -ECANCELED;
	}

	if (sse_mode) {
		if (stopped_by_callback)
			return 0;
		if (hdrs.chunked && !chunked.finished()) {
			set_err(err, "SSE stream closed before chunked terminator");
			return -ECONNRESET;
		}
		if (hdrs.has_content_length && content_read < hdrs.content_length) {
			set_err(err, "SSE stream closed before Content-Length satisfied");
			return -ECONNRESET;
		}
		if (!saw_done)
			sse.flush(dispatch_sse);
		if (opts.cancel_flag && *opts.cancel_flag) {
			set_err(err, "request cancelled");
			return -ECANCELED;
		}
		if (overflowed) {
			set_err(err, "SSE event line exceeds 1 MiB limit");
			return -EPROTO;
		}
		out.sse_saw_done = saw_done;
		if (stopped_by_callback || saw_done || !require_sse_done)
			return 0;
		set_err(err, "SSE stream ended without [DONE] marker");
		return -ECONNRESET;
	}

	if (stopped_by_callback)
		return 0;
	if (hdrs.chunked && !chunked.finished()) {
		set_err(err, "stream closed before chunked terminator");
		return -ECONNRESET;
	}
	if (hdrs.has_content_length && content_read < hdrs.content_length) {
		set_err(err, "stream closed before Content-Length satisfied");
		return -ECONNRESET;
	}
	return 0;
}

} /* namespace */

int http_post_stream(const std::string &url, const std::string &content_type,
                     const std::string &request_body, const HttpRequestOptions &opts,
                     HttpStreamResult &out,
                     const std::function<bool(std::string_view chunk)> &on_body_chunk,
                     const std::function<bool(std::string_view event_data)> &on_sse_event,
                     std::string *err)
{
	std::function<bool(const http::SseEvent &)> wrapped;
	if (on_sse_event) {
		wrapped = [&](const http::SseEvent &ev) -> bool { return on_sse_event(ev.data); };
	}
	return http_stream_impl("POST", url, content_type, &request_body, opts, out, on_body_chunk,
	                        wrapped, opts.require_sse_done, err);
}

int http_get_sse(const std::string &url, const HttpRequestOptions &opts, int &out_status,
                 const std::function<bool(const http::SseEvent &ev)> &on_event, std::string *err)
{
	out_status = 0;
	if (!on_event) {
		set_err(err, "SSE callback is required");
		return -EINVAL;
	}
	HttpRequestOptions stream_opts = opts;
	stream_opts.sse_unbounded = true;
	HttpStreamResult res;
	const int rc = http_stream_impl("GET", url, "", nullptr, stream_opts, res, {}, on_event,
	                                false, err);
	out_status = res.status;
	return rc;
}

int http_post_sse(const std::string &url, const std::string &json_body,
                  const HttpRequestOptions &opts, int &out_status,
                  const std::function<bool(std::string_view event_data)> &on_event,
                  std::string *err)
{
	out_status = 0;
	if (!on_event) {
		set_err(err, "SSE callback is required");
		return -EINVAL;
	}
	HttpStreamResult res;
	const int rc = http_post_stream(url, "application/json", json_body, opts, res, nullptr,
	                                on_event, err);
	out_status = res.status;
	return rc;
}

ManagedServeProcess::~ManagedServeProcess()
{
	stop();
}

int ManagedServeProcess::start(const InstallPaths &paths,
			       const ManagedServeConfig &cfg,
			       std::string *err)
{
	stop();

	for (const auto &a : cfg.extra_args) {
		for (const std::string_view owned : {"--host", "--port", "--port-file"}) {
			if (a == owned ||
			    (a.size() > owned.size() && a.compare(0u, owned.size(), owned) == 0 &&
			     a[owned.size()] == '=')) {
				set_err(err, "extra_args cannot override supervisor-owned flag '" +
				                     std::string(owned) + "'");
				return -EINVAL;
			}
		}
	}

	const std::string bin = cfg.server_bin_override.empty()
					? find_libexec_binary(paths, "cinder-serve")
					: cfg.server_bin_override;
	if (::access(bin.c_str(), X_OK) != 0) {
		set_err(err, "cinder-serve executable not found or not executable: " + bin);
		return -ENOENT;
	}

	std::string tmpdir = "/tmp";
	if (const char *t = std::getenv("TMPDIR"); t && t[0] != '\0') {
		tmpdir = t;
		while (tmpdir.size() > 1u && tmpdir.back() == '/')
			tmpdir.pop_back();
	}

	std::string log_tmpl = tmpdir + "/cinder-serve-XXXXXX";
	const int log_fd = ::mkstemp(log_tmpl.data());
	if (log_fd < 0) {
		set_err(err, std::string("mkstemp() failed: ") + std::strerror(errno));
		return -errno;
	}
	log_path_ = log_tmpl;

	std::string pdir_tmpl = tmpdir + "/cinder-serve-port-XXXXXX";
	if (::mkdtemp(pdir_tmpl.data()) == nullptr) {
		const int e = errno;
		::close(log_fd);
		::unlink(log_path_.c_str());
		log_path_.clear();
		set_err(err, std::string("mkdtemp() failed: ") + std::strerror(e));
		return -e;
	}
	port_dir_ = pdir_tmpl;
	port_file_path_ = port_dir_ + "/port";

	std::vector<std::string> argv_strs;
	argv_strs.push_back(bin);
	if (!cfg.model_path.empty()) {
		argv_strs.push_back("--model");
		argv_strs.push_back(cfg.model_path);
	}
	argv_strs.push_back("--host");
	argv_strs.push_back("127.0.0.1");
	argv_strs.push_back("--port");
	argv_strs.push_back("0");
	argv_strs.push_back("--port-file");
	argv_strs.push_back(port_file_path_);
	for (const auto &a : cfg.extra_args)
		argv_strs.push_back(a);

	/* Prepare argv and envp in the parent so the child performs only async-signal-safe calls. */
	std::vector<char *> cargv;
	cargv.reserve(argv_strs.size() + 1u);
	for (auto &s : argv_strs)
		cargv.push_back(s.data());
	cargv.push_back(nullptr);

	std::vector<std::string> env_strs;
	bool has_hip_lib = false;
	bool has_hsaco   = false;
	bool has_sock    = false;
	if (environ != nullptr) {
		for (char **ep = environ; *ep != nullptr; ++ep) {
			const std::string_view kv(*ep);
			/* Strip CINDER_API_KEY so an ephemeral loopback managed server never mismatches a remote key. */
			if (kv.rfind("CINDER_API_KEY=", 0u) == 0u)
				continue;
			if (kv.rfind("CINDER_HIP_LIB=", 0u) == 0u) {
				if (kv.size() == 15u)
					continue;
				has_hip_lib = true;
			} else if (kv.rfind("CINDER_HSACO=", 0u) == 0u) {
				if (kv.size() == 13u)
					continue;
				has_hsaco = true;
			} else if (kv.rfind("MACRDNA_SOCKET=", 0u) == 0u) {
				if (kv.size() == 15u)
					continue;
				has_sock = true;
			}
			env_strs.emplace_back(kv);
		}
	}
	if (!has_hip_lib) {
		const std::string hip = find_hip_library(paths);
		if (!hip.empty())
			env_strs.push_back("CINDER_HIP_LIB=" + hip);
	}
	if (!has_hsaco) {
		const std::string hsaco = find_hsaco_file(paths);
		if (!hsaco.empty())
			env_strs.push_back("CINDER_HSACO=" + hsaco);
	}
	if (!has_sock) {
		const std::string sock = default_socket_path();
		if (!sock.empty())
			env_strs.push_back("MACRDNA_SOCKET=" + sock);
	}
	std::vector<char *> cenvp;
	cenvp.reserve(env_strs.size() + 1u);
	for (auto &s : env_strs)
		cenvp.push_back(s.data());
	cenvp.push_back(nullptr);

	const char *bin_cstr = bin.c_str();
	char *const *argv_ptr = cargv.data();
	char *const *envp_ptr = cenvp.data();
	const bool isolate_pg = cfg.isolate_process_group;

	const pid_t child = ::fork();
	if (child < 0) {
		const int e = errno;
		::close(log_fd);
		stop();
		set_err(err, std::string("fork() failed: ") + std::strerror(e));
		return -e;
	}

	if (child == 0) {
		if (isolate_pg)
			(void)::setpgid(0, 0);
		const int devnull = ::open("/dev/null", O_RDONLY);
		if (devnull >= 0) {
			(void)::dup2(devnull, STDIN_FILENO);
			if (devnull > STDERR_FILENO)
				::close(devnull);
		}
		(void)::dup2(log_fd, STDOUT_FILENO);
		(void)::dup2(log_fd, STDERR_FILENO);
		if (log_fd > STDERR_FILENO)
			::close(log_fd);

		::execve(bin_cstr, argv_ptr, envp_ptr);
		static constexpr char kFail[] = "cinder: execve failed\n";
		(void)::write(STDERR_FILENO, kFail, sizeof(kFail) - 1u);
		::_exit(127);
	}

	::close(log_fd);
	if (isolate_pg)
		(void)::setpgid(child, child);
	pid_  = child;
	port_ = 0u;

	const uint32_t timeout_sec = (cfg.startup_timeout_sec > 0u) ? cfg.startup_timeout_sec : 120u;
	const auto deadline = Clock::now() + std::chrono::seconds(timeout_sec);
	std::string health_url;

	while (true) {
		if (cfg.cancel_flag && *cfg.cancel_flag) {
			stop();
			set_err(err, "cancelled while waiting for cinder-serve startup");
			return -ECANCELED;
		}

		int st = 0;
		const pid_t w = ::waitpid(pid_, &st, WNOHANG);
		if (w == pid_) {
			pid_ = -1;
			const std::string tail = trim_ws(read_log_tail());
			std::string msg = "cinder-serve exited during startup";
			if (WIFEXITED(st))
				msg += " (exit code " + std::to_string(WEXITSTATUS(st)) + ")";
			else if (WIFSIGNALED(st))
				msg += " (signal " + std::to_string(WTERMSIG(st)) + ")";
			if (!tail.empty())
				msg += "\n" + tail;
			stop();
			set_err(err, msg);
			return -ECHILD;
		}

		if (port_ == 0u) {
			uint16_t discovered = 0u;
			if (try_read_port_file(port_file_path_, discovered)) {
				port_ = discovered;
				health_url = base_url() + "/health";
			}
		}

		if (port_ != 0u) {
			HttpRequestOptions hopts;
			hopts.timeout_ms = 1000;
			hopts.cancel_flag = cfg.cancel_flag;
			HttpResponse resp;
			std::string herr;
			if (http_get(health_url, hopts, resp, &herr) == 0 && resp.status == 200)
				return 0;
		}

		if (Clock::now() >= deadline) {
			const std::string tail = trim_ws(read_log_tail());
			std::string msg = "cinder-serve did not become ready within " + std::to_string(timeout_sec) + "s";
			if (!tail.empty())
				msg += "\n" + tail;
			stop();
			set_err(err, msg);
			return -ETIMEDOUT;
		}
		::usleep(port_ == 0u ? 50000 : 100000);
	}
}

void ManagedServeProcess::stop()
{
	if (pid_ > 0) {
		::kill(pid_, SIGTERM);
		for (int i = 0; i < 60; ++i) {
			int st = 0;
			const pid_t w = ::waitpid(pid_, &st, WNOHANG);
			if (w == pid_ || (w < 0 && errno == ECHILD)) {
				pid_ = -1;
				break;
			}
			::usleep(50000);
		}
		if (pid_ > 0) {
			::kill(pid_, SIGKILL);
			int st = 0;
			while (::waitpid(pid_, &st, 0) < 0 && errno == EINTR) {}
			pid_ = -1;
		}
	}
	port_ = 0u;
	if (!port_file_path_.empty()) {
		::unlink(port_file_path_.c_str());
		::unlink((port_file_path_ + ".tmp").c_str());
		port_file_path_.clear();
	}
	if (!port_dir_.empty()) {
		::rmdir(port_dir_.c_str());
		port_dir_.clear();
	}
	if (!log_path_.empty()) {
		::unlink(log_path_.c_str());
		log_path_.clear();
	}
}

std::string ManagedServeProcess::base_url() const
{
	if (port_ == 0u)
		return {};
	return "http://127.0.0.1:" + std::to_string(port_);
}

std::string ManagedServeProcess::read_log_tail(size_t max_bytes) const
{
	if (log_path_.empty() || max_bytes == 0u)
		return {};
	std::ifstream ifs(log_path_, std::ios::in | std::ios::binary | std::ios::ate);
	if (!ifs.is_open())
		return {};
	const std::streamoff end_pos = ifs.tellg();
	if (end_pos <= 0)
		return {};
	const std::streamoff take  = std::min<std::streamoff>(end_pos, static_cast<std::streamoff>(max_bytes));
	const std::streamoff start = end_pos - take;
	ifs.seekg(start, std::ios::beg);
	std::string s(static_cast<size_t>(take), '\0');
	ifs.read(s.data(), take);
	s.resize(static_cast<size_t>(ifs.gcount()));
	return s;
}

} /* namespace cinder::cli */
