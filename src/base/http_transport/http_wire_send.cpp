/*
 * Cinder: base/http_transport/http_wire_send.cpp
 *
 * POSIX socket write helpers, HTTP response/SSE header writers, and
 * chunked transfer frame senders.
 */

#include "base/http_transport.h"

#include "base/http_transport/internal/http_transport_internal.h"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <limits>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>

namespace cinder::http
{

namespace detail
{

std::string format_cors_reply_headers(const HttpReplyContext &ctx)
{
	if (ctx.allow_origin.empty() || has_bare_cr_or_lf(ctx.allow_origin))
		return {};
	std::string out;
	out += "Access-Control-Allow-Origin: ";
	out += ctx.allow_origin;
	out += "\r\n";
	if (ctx.vary)
		out += "Vary: Origin\r\n";
	if (ctx.is_preflight) {
		out += "Access-Control-Allow-Headers: Content-Type, Authorization, X-Api-Key, "
		       "Anthropic-Version, "
		       "Anthropic-Beta, Anthropic-Dangerous-Direct-Browser-Access";
		if (ctx.allow_scope_hdr)
			out += ", X-Scope-Trace, X-Scope-Trace-Client, X-Scope-Steer, X-Scope-Edit";
		out += "\r\n";
		out += "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n";
	}
	return out;
}

} /* namespace detail */

bool send_all_fd(int fd, const void *data, size_t len, int timeout_ms,
                 const volatile sig_atomic_t *cancel_flag)
{
	if (len == 0u)
		return true;
	if (!data)
		return false;

#ifdef SO_NOSIGPIPE
	{
		int one = 1;
		::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
	}
#endif
	/*
	 * Ensure O_NONBLOCK during send_all_fd so blocking sockets (including
	 * AF_UNIX/TCP on macOS where MSG_DONTWAIT is not honored by send())
	 * return EAGAIN/EWOULDBLOCK and honor deadline / cancel_flag.
	 */
	struct NonblockRestore {
		int fd = -1;
		int orig_flags = -1;
		bool restore = false;
		~NonblockRestore()
		{
			if (restore && fd >= 0)
				::fcntl(fd, F_SETFL, orig_flags);
		}
	} nb_guard;
	{
		const int fl = ::fcntl(fd, F_GETFL);
		if (fl >= 0 && (fl & O_NONBLOCK) == 0 &&
		    ::fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0) {
			nb_guard.fd = fd;
			nb_guard.orig_flags = fl;
			nb_guard.restore = true;
		}
	}

	int send_flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
	send_flags |= MSG_NOSIGNAL;
#endif

	int stall_timeout_ms = -1;
	if (timeout_ms < 0) {
		struct timeval tv{};
		socklen_t tvlen = sizeof(tv);
		if (::getsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, &tvlen) == 0 && tv.tv_sec >= 0 &&
		    tv.tv_usec >= 0 && (tv.tv_sec > 0 || tv.tv_usec > 0)) {
			constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
			constexpr int64_t kMaxSec = kMaxInt / 1000;
			int64_t ms = 0;
			if (tv.tv_sec >= kMaxSec) {
				ms = kMaxInt;
			} else {
				ms = static_cast<int64_t>(tv.tv_sec) * 1000 +
				     static_cast<int64_t>(tv.tv_usec) / 1000 +
				     ((tv.tv_usec % 1000) != 0 ? 1 : 0);
				if (ms > kMaxInt)
					ms = kMaxInt;
			}
			if (ms < 1)
				ms = 1;
			stall_timeout_ms = static_cast<int>(ms);
		}
	}

	const auto *p = static_cast<const uint8_t *>(data);
	const bool has_total_deadline = (timeout_ms >= 0);
	const bool has_stall_deadline = (!has_total_deadline && stall_timeout_ms >= 0);
	const bool has_deadline = has_total_deadline || has_stall_deadline;
	detail::Clock::time_point deadline =
		has_total_deadline
			? (detail::Clock::now() + std::chrono::milliseconds(timeout_ms))
			: (has_stall_deadline ? (detail::Clock::now() +
	                                         std::chrono::milliseconds(stall_timeout_ms))
	                                      : detail::Clock::time_point{});
	size_t off = 0u;
	while (off < len) {
		if (cancel_flag && *cancel_flag)
			return false;
		const ssize_t n = ::send(fd, p + off, len - off, send_flags);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			if (errno == EAGAIN || errno == EWOULDBLOCK) {
				if (detail::poll_fd_io(fd, POLLOUT, has_deadline, deadline,
				                       cancel_flag, nullptr) != 0)
					return false;
				continue;
			}
			return false;
		}
		if (n == 0)
			return false;
		off += static_cast<size_t>(n);
		if (has_stall_deadline)
			deadline =
				detail::Clock::now() + std::chrono::milliseconds(stall_timeout_ms);
	}
	return true;
}

bool peer_disconnected(int fd)
{
	struct pollfd pfd{};
	pfd.fd = fd;
	pfd.events = POLLIN | POLLERR | POLLHUP;
	const int prc = ::poll(&pfd, 1, 0);
	if (prc < 0)
		return errno != EINTR;
	if (prc == 0)
		return false;
	if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))
		return true;
	if (pfd.revents & POLLIN) {
		char peek = 0;
		const ssize_t n = ::recv(fd, &peek, 1u, MSG_PEEK | MSG_DONTWAIT);
		if (n == 0)
			return true;
		if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
			return true;
	}
	return false;
}

const char *http_status_text(int code)
{
	switch (code) {
	case 200:
		return "OK";
	case 201:
		return "Created";
	case 202:
		return "Accepted";
	case 204:
		return "No Content";
	case 400:
		return "Bad Request";
	case 401:
		return "Unauthorized";
	case 403:
		return "Forbidden";
	case 404:
		return "Not Found";
	case 405:
		return "Method Not Allowed";
	case 409:
		return "Conflict";
	case 411:
		return "Length Required";
	case 413:
		return "Payload Too Large";
	case 414:
		return "URI Too Long";
	case 415:
		return "Unsupported Media Type";
	case 429:
		return "Too Many Requests";
	case 431:
		return "Request Header Fields Too Large";
	case 500:
		return "Internal Server Error";
	case 501:
		return "Not Implemented";
	case 502:
		return "Bad Gateway";
	case 503:
		return "Service Unavailable";
	case 504:
		return "Gateway Timeout";
	case 505:
		return "HTTP Version Not Supported";
	default:
		return "Error";
	}
}

bool send_http_response(int fd, int status, std::string_view content_type, std::string_view body,
                        const HttpReplyContext &reply_ctx, std::string_view extra_headers)
{
	std::string hdr =
		"HTTP/1.1 " + std::to_string(status) + " " + http_status_text(status) + "\r\n";
	if (!content_type.empty()) {
		hdr += "Content-Type: ";
		hdr.append(content_type.data(), content_type.size());
		hdr += "\r\n";
	}
	hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
	if (status == 401)
		hdr += "WWW-Authenticate: Bearer\r\n";
	hdr += detail::format_cors_reply_headers(reply_ctx);
	if (!reply_ctx.request_id.empty() && !has_bare_cr_or_lf(reply_ctx.request_id)) {
		hdr += "X-Request-Id: ";
		hdr += reply_ctx.request_id;
		hdr += "\r\n";
	}
	if (!extra_headers.empty()) {
		hdr.append(extra_headers.data(), extra_headers.size());
		if (hdr.size() < 2u || hdr.compare(hdr.size() - 2u, 2u, "\r\n") != 0)
			hdr += "\r\n";
	}
	hdr += "Connection: close\r\n\r\n";

	if (!send_all_fd(fd, hdr.data(), hdr.size()))
		return false;
	if (!body.empty() && !send_all_fd(fd, body.data(), body.size()))
		return false;
	return true;
}

bool send_sse_headers(int fd, const HttpReplyContext &reply_ctx, std::string_view content_type)
{
	std::string hdr = "HTTP/1.1 200 OK\r\n";
	if (!content_type.empty()) {
		hdr += "Content-Type: ";
		hdr.append(content_type.data(), content_type.size());
		hdr += "\r\n";
	}
	hdr += "Cache-Control: no-cache\r\n";
	hdr += "Transfer-Encoding: chunked\r\n";
	hdr += detail::format_cors_reply_headers(reply_ctx);
	if (!reply_ctx.request_id.empty() && !has_bare_cr_or_lf(reply_ctx.request_id)) {
		hdr += "X-Request-Id: ";
		hdr += reply_ctx.request_id;
		hdr += "\r\n";
	}
	hdr += "Connection: close\r\n\r\n";
	return send_all_fd(fd, hdr.data(), hdr.size());
}

bool send_chunked_frame(int fd, std::string_view payload)
{
	if (payload.empty())
		return true;
	char hdr[32];
	const int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
	if (hlen <= 0)
		return false;
	return send_all_fd(fd, hdr, static_cast<size_t>(hlen)) &&
	       send_all_fd(fd, payload.data(), payload.size()) && send_all_fd(fd, "\r\n", 2u);
}

bool send_chunked_eof(int fd)
{
	return send_all_fd(fd, "0\r\n\r\n", 5u);
}

} /* namespace cinder::http */
