/*
 * Cinder: base/http_transport/http_wire_parse.cpp
 *
 * Shared internal wire/string helpers, RFC 9112 validators, and HTTP
 * request/response head parsers and readers.
 */

#include "base/http_transport.h"

#include "base/http_transport/internal/http_transport_internal.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/types.h>
#include <utility>

namespace cinder::http
{

namespace detail
{

void set_err(std::string *err, std::string msg)
{
	if (err)
		*err = std::move(msg);
}

char lower_ascii_char(char c)
{
	return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = lower_ascii_char(c);
	return out;
}

std::string_view trim_ows(std::string_view s)
{
	while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
		s.remove_prefix(1u);
	while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
		s.remove_suffix(1u);
	return s;
}

std::string_view trim_trailing_ows(std::string_view s)
{
	while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
		s.remove_suffix(1u);
	return s;
}

bool has_ctl_except_htab(std::string_view s)
{
	for (unsigned char c : s) {
		if ((c < 0x20u && c != '\t') || c == 0x7Fu)
			return true;
	}
	return false;
}

bool has_ctl_or_ws(std::string_view s)
{
	for (unsigned char c : s) {
		if (c <= 0x20u || c >= 0x7Fu)
			return true;
	}
	return false;
}

bool is_rfc9110_tchar(unsigned char c)
{
	if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))
		return true;
	switch (c) {
	case '!':
	case '#':
	case '$':
	case '%':
	case '&':
	case '\'':
	case '*':
	case '+':
	case '-':
	case '.':
	case '^':
	case '_':
	case '`':
	case '|':
	case '~':
		return true;
	default:
		return false;
	}
}

bool is_valid_port_str(std::string_view port_sv)
{
	if (port_sv.empty() || port_sv.size() > 5u)
		return false;
	uint32_t port = 0u;
	for (unsigned char c : port_sv) {
		if (c < '0' || c > '9')
			return false;
		port = port * 10u + static_cast<uint32_t>(c - '0');
	}
	return port >= 1u && port <= 65535u;
}

bool parse_strict_size_t_dec(std::string_view s, size_t &out, bool &overflowed)
{
	overflowed = false;
	if (s.empty())
		return false;
	size_t acc = 0u;
	for (unsigned char c : s) {
		if (c < '0' || c > '9')
			return false;
		const size_t d = static_cast<size_t>(c - '0');
		if (acc > (std::numeric_limits<size_t>::max() - d) / 10u) {
			overflowed = true;
			return false;
		}
		acc = acc * 10u + d;
	}
	out = acc;
	return true;
}

bool parse_strict_size_t_hex(std::string_view s, size_t &out, bool &overflowed)
{
	overflowed = false;
	if (s.empty())
		return false;
	size_t acc = 0u;
	for (unsigned char c : s) {
		size_t d = 0u;
		if (c >= '0' && c <= '9')
			d = static_cast<size_t>(c - '0');
		else if (c >= 'a' && c <= 'f')
			d = static_cast<size_t>(10 + (c - 'a'));
		else if (c >= 'A' && c <= 'F')
			d = static_cast<size_t>(10 + (c - 'A'));
		else
			return false;
		if (acc > (std::numeric_limits<size_t>::max() - d) / 16u) {
			overflowed = true;
			return false;
		}
		acc = acc * 16u + d;
	}
	out = acc;
	return true;
}

std::string peek_request_path(std::string_view received)
{
	const std::string_view line = received.substr(0u, received.find("\r\n"));
	const size_t sp = line.find(' ');
	if (sp == std::string_view::npos)
		return {};
	const std::string_view target = line.substr(sp + 1u);
	const size_t end = target.find_first_of(" ?");
	return end == std::string_view::npos ? std::string() : std::string(target.substr(0u, end));
}

bool has_bare_line_ending_in_prefix(std::string_view buf, size_t limit)
{
	for (size_t i = 0u; i < limit; ++i) {
		if (buf[i] == '\n') {
			if (i == 0u || buf[i - 1u] != '\r')
				return true;
		} else if (buf[i] == '\r') {
			if (i + 1u < limit && buf[i + 1u] != '\n')
				return true;
		}
	}
	return false;
}

bool header_has_connection_token(std::string_view val, std::string_view token_lower)
{
	size_t pos = 0u;
	while (pos <= val.size()) {
		const size_t comma = val.find(',', pos);
		std::string_view part = (comma == std::string_view::npos)
		                                ? val.substr(pos)
		                                : val.substr(pos, comma - pos);
		if (lower_ascii(trim_ows(part)) == token_lower)
			return true;
		if (comma == std::string_view::npos)
			break;
		pos = comma + 1u;
	}
	return false;
}

int poll_fd_io(int fd, short events, bool has_deadline, Clock::time_point deadline,
               const volatile sig_atomic_t *cancel_flag, std::string *err)
{
	for (;;) {
		if (cancel_flag && *cancel_flag) {
			set_err(err, "request cancelled");
			return -ECANCELED;
		}
		int wait_ms = -1;
		if (has_deadline) {
			const auto now = Clock::now();
			if (now >= deadline) {
				set_err(err, "socket I/O timed out");
				return -ETIMEDOUT;
			}
			const int64_t rem = std::chrono::duration_cast<std::chrono::milliseconds>(
						    deadline - now)
			                            .count() +
			                    1;
			wait_ms = static_cast<int>(std::min<int64_t>(rem, kPollSliceMs));
		} else if (cancel_flag) {
			wait_ms = kPollSliceMs;
		}

		struct pollfd pfd{};
		pfd.fd = fd;
		pfd.events = events;
		const int pr = ::poll(&pfd, 1, wait_ms);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno;
			set_err(err, std::string("poll() failed: ") + std::strerror(e));
			return -e;
		}
		if (pr == 0)
			continue;
		return 0;
	}
}

ssize_t recv_with_timeout(int fd, char *dst, size_t cap, bool has_deadline,
                          Clock::time_point deadline, const volatile sig_atomic_t *cancel_flag,
                          int *err_out, std::string *err)
{
	for (;;) {
		const int pr = poll_fd_io(fd, POLLIN, has_deadline, deadline, cancel_flag, err);
		if (pr != 0) {
			if (err_out)
				*err_out = pr;
			return -1;
		}
		const ssize_t n = ::recv(fd, dst, cap, 0);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
				continue;
			const int e = errno;
			set_err(err, std::string("recv() failed: ") + std::strerror(e));
			if (err_out)
				*err_out = -e;
			return -1;
		}
		if (n == 0) {
			set_err(err, "connection closed by peer");
			if (err_out)
				*err_out = -ECONNRESET;
			return 0;
		}
		return n;
	}
}

} /* namespace detail */

bool has_bare_cr_or_lf(std::string_view s)
{
	return s.find('\r') != std::string_view::npos || s.find('\n') != std::string_view::npos;
}

bool is_valid_http_header_name(std::string_view name)
{
	if (name.empty())
		return false;
	for (unsigned char c : name) {
		if (!detail::is_rfc9110_tchar(c))
			return false;
	}
	return true;
}

bool is_valid_http_origin_literal(std::string_view origin)
{
	if (origin.empty() || detail::has_ctl_or_ws(origin))
		return false;
	const size_t sep = origin.find("://");
	if (sep == std::string_view::npos)
		return false;
	const std::string scheme = detail::lower_ascii(origin.substr(0u, sep));
	if (scheme != "http" && scheme != "https")
		return false;
	const std::string_view auth = origin.substr(sep + 3u);
	if (auth.empty() || auth.find('/') != std::string_view::npos ||
	    auth.find('?') != std::string_view::npos || auth.find('#') != std::string_view::npos ||
	    auth.find('@') != std::string_view::npos || auth.find('\\') != std::string_view::npos)
		return false;
	return true;
}

int parse_http_request_head(std::string_view raw_head, HttpRequest &out, bool &out_chunked,
                            bool &out_has_cl, size_t &out_cl, std::string *err)
{
	out = HttpRequest{};
	out_chunked = false;
	out_has_cl = false;
	out_cl = 0u;

	if (raw_head.size() >= 4u && raw_head.compare(raw_head.size() - 4u, 4u, "\r\n\r\n") == 0) {
		raw_head.remove_suffix(4u);
	}
	if (raw_head.size() > kMaxHttpHeaderBytes) {
		out.path = detail::peek_request_path(raw_head);
		detail::set_err(err, "HTTP request headers exceed maximum size");
		return 413;
	}
	if (raw_head.empty()) {
		detail::set_err(err, "empty HTTP request head");
		return 400;
	}

	const size_t line_end = raw_head.find("\r\n");
	const std::string_view req_line =
		(line_end == std::string_view::npos) ? raw_head : raw_head.substr(0u, line_end);
	if (has_bare_cr_or_lf(req_line)) {
		detail::set_err(err, "bare CR/LF in HTTP request line");
		return 400;
	}

	const size_t sp1 = req_line.find(' ');
	if (sp1 == std::string_view::npos || sp1 == 0u) {
		detail::set_err(err, "malformed HTTP request line");
		return 400;
	}
	const size_t sp2 = req_line.find(' ', sp1 + 1u);
	if (sp2 == std::string_view::npos || sp2 == sp1 + 1u || sp2 + 1u >= req_line.size()) {
		detail::set_err(err, "malformed HTTP request line");
		return 400;
	}
	if (req_line.find(' ', sp2 + 1u) != std::string_view::npos) {
		detail::set_err(err, "unexpected extra space in HTTP request line");
		return 400;
	}

	const std::string_view method = req_line.substr(0u, sp1);
	const std::string_view target = req_line.substr(sp1 + 1u, sp2 - sp1 - 1u);
	const std::string_view version = req_line.substr(sp2 + 1u);
	if (!is_valid_http_header_name(method)) {
		detail::set_err(err, "invalid HTTP request method");
		return 400;
	}
	if (detail::has_ctl_or_ws(target)) {
		detail::set_err(err, "invalid characters in HTTP request target");
		return 400;
	}
	if (version.size() != 8u || version.compare(0u, 5u, "HTTP/") != 0 || version[5] < '0' ||
	    version[5] > '9' || version[6] != '.' || version[7] < '0' || version[7] > '9') {
		detail::set_err(err, "malformed HTTP version");
		return 400;
	}
	if (version[5] != '1') {
		detail::set_err(err, "unsupported HTTP version");
		return 505;
	}

	out.method.assign(method);
	out.target.assign(target);
	out.version.assign(version);
	const size_t qmark = target.find('?');
	if (qmark == std::string_view::npos) {
		out.path.assign(target);
	} else {
		out.path.assign(target.substr(0u, qmark));
		out.query.assign(target.substr(qmark + 1u));
	}

	bool saw_te = false;
	if (line_end != std::string_view::npos) {
		size_t pos = line_end + 2u;
		while (pos < raw_head.size()) {
			const size_t next = raw_head.find("\r\n", pos);
			const std::string_view line = (next == std::string_view::npos)
			                                      ? raw_head.substr(pos)
			                                      : raw_head.substr(pos, next - pos);
			if (line.empty() || has_bare_cr_or_lf(line)) {
				detail::set_err(err, "malformed or empty HTTP header line");
				return 400;
			}
			const size_t colon = line.find(':');
			if (colon == std::string_view::npos) {
				detail::set_err(err, "colon-less HTTP header line");
				return 400;
			}
			const std::string_view raw_name = line.substr(0u, colon);
			if (!is_valid_http_header_name(raw_name)) {
				detail::set_err(err, "invalid HTTP header field name");
				return 400;
			}
			const std::string_view raw_val = detail::trim_ows(line.substr(colon + 1u));
			if (detail::has_ctl_except_htab(raw_val)) {
				detail::set_err(err,
				                "invalid control characters in HTTP header value");
				return 400;
			}
			const std::string k = detail::lower_ascii(raw_name);
			const std::string v(raw_val);

			const bool single_security_hdr =
				(k == "host" || k == "origin" || k == "sec-fetch-site" ||
			         k == "authorization" || k == "x-api-key");
			if (auto it = out.headers.find(k); it != out.headers.end()) {
				if (single_security_hdr) {
					detail::set_err(err, "duplicate security header: " + k);
					return 400;
				}
				if (k != "content-length" && k != "transfer-encoding") {
					it->second += ", ";
					it->second += v;
				}
			} else {
				out.headers.emplace(k, v);
			}

			if (k == "content-length") {
				if (out_has_cl || v.empty()) {
					detail::set_err(err,
					                "duplicate or empty Content-Length header");
					return 400;
				}
				bool overflow = false;
				if (!detail::parse_strict_size_t_dec(v, out_cl, overflow)) {
					detail::set_err(err,
					                overflow ? "Content-Length overflow"
					                         : "invalid Content-Length value");
					return overflow ? 413 : 400;
				}
				out_has_cl = true;
			} else if (k == "transfer-encoding") {
				if (saw_te || v.empty()) {
					detail::set_err(
						err, "duplicate or empty Transfer-Encoding header");
					return 400;
				}
				saw_te = true;
				if (detail::lower_ascii(v) != "chunked") {
					detail::set_err(err, "unsupported Transfer-Encoding value");
					return 501;
				}
				out_chunked = true;
			}

			if (next == std::string_view::npos)
				break;
			pos = next + 2u;
		}
	}

	if (out_chunked && out_has_cl) {
		detail::set_err(err,
		                "Transfer-Encoding combined with Content-Length (RFC 9112 §6.3)");
		return 400;
	}
	return 0;
}

int read_http_request(int fd, HttpRequest &out, size_t max_body_bytes, int idle_timeout_ms,
                      std::string *err)
{
	out = HttpRequest{};
	std::string buf;
	buf.reserve(4096u);
	char tmp[4096];
	size_t hdr_end = std::string::npos;

	const bool has_deadline = (idle_timeout_ms >= 0);

	while (hdr_end == std::string::npos) {
		const size_t search_from = (buf.size() >= 3u) ? (buf.size() - 3u) : 0u;
		const detail::Clock::time_point deadline =
			has_deadline ? (detail::Clock::now() +
		                        std::chrono::milliseconds(idle_timeout_ms))
				     : detail::Clock::time_point{};
		int io_err = 0;
		const ssize_t n = detail::recv_with_timeout(fd, tmp, sizeof(tmp), has_deadline,
		                                            deadline, nullptr, &io_err, err);
		if (n <= 0)
			return -1;
		buf.append(tmp, static_cast<size_t>(n));
		hdr_end = buf.find("\r\n\r\n", search_from);

		const size_t check_limit = (hdr_end == std::string::npos) ? buf.size() : hdr_end;
		if (check_limit > kMaxHttpHeaderBytes) {
			out.path = detail::peek_request_path(buf);
			detail::set_err(err, "HTTP request headers exceed maximum size");
			return 413;
		}
		if (hdr_end == std::string::npos &&
		    detail::has_bare_line_ending_in_prefix(buf, buf.size())) {
			detail::set_err(err, "bare CR/LF in HTTP request headers");
			return 400;
		}
	}

	bool is_chunked = false;
	bool has_cl = false;
	size_t content_len = 0u;
	const int prc = parse_http_request_head(std::string_view(buf.data(), hdr_end), out,
	                                        is_chunked, has_cl, content_len, err);
	if (prc != 0)
		return prc;

	if (has_cl && content_len > max_body_bytes) {
		detail::set_err(err, "HTTP request Content-Length exceeds body limit");
		return 413;
	}

	if (auto exp_it = out.headers.find("expect");
	    exp_it != out.headers.end() && detail::lower_ascii(exp_it->second) == "100-continue") {
		static constexpr const char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
		if (!send_all_fd(fd, kContinue, sizeof(kContinue) - 1u, idle_timeout_ms)) {
			detail::set_err(err, "failed sending 100 Continue");
			return -1;
		}
	}

	size_t body_start = hdr_end + 4u;
	if (is_chunked)
		return read_chunked_body(fd, buf, body_start, out.body, max_body_bytes,
		                         idle_timeout_ms);

	out.body.clear();
	if (content_len == 0u)
		return 0;

	out.body.reserve(content_len);
	if (buf.size() > body_start) {
		const size_t avail = std::min(content_len, buf.size() - body_start);
		out.body.append(buf.data() + body_start, avail);
	}
	while (out.body.size() < content_len) {
		const size_t want = std::min(sizeof(tmp), content_len - out.body.size());
		const detail::Clock::time_point deadline =
			has_deadline ? (detail::Clock::now() +
		                        std::chrono::milliseconds(idle_timeout_ms))
				     : detail::Clock::time_point{};
		int io_err = 0;
		const ssize_t n = detail::recv_with_timeout(fd, tmp, want, has_deadline, deadline,
		                                            nullptr, &io_err, err);
		if (n <= 0)
			return -1;
		out.body.append(tmp, static_cast<size_t>(n));
	}
	return 0;
}

int parse_http_response_head(std::string_view raw_head, HttpResponseHead &out, std::string *err)
{
	out = HttpResponseHead{};
	if (raw_head.size() >= 4u && raw_head.compare(raw_head.size() - 4u, 4u, "\r\n\r\n") == 0) {
		raw_head.remove_suffix(4u);
	}
	if (raw_head.empty() || raw_head.size() > kMaxHttpHeaderBytes) {
		detail::set_err(err, "invalid or oversized HTTP response head");
		return -EPROTO;
	}

	const size_t line_end = raw_head.find("\r\n");
	const std::string_view status_line =
		(line_end == std::string_view::npos) ? raw_head : raw_head.substr(0u, line_end);
	if (has_bare_cr_or_lf(status_line) || status_line.size() < 12u ||
	    status_line.compare(0u, 7u, "HTTP/1.") != 0 || status_line[7] < '0' ||
	    status_line[7] > '9' || status_line[8] != ' ') {
		detail::set_err(err, "malformed HTTP response status line");
		return -EPROTO;
	}
	int code = 0;
	for (size_t i = 9u; i < 12u; ++i) {
		if (status_line[i] < '0' || status_line[i] > '9') {
			detail::set_err(err, "non-numeric HTTP response status code");
			return -EPROTO;
		}
		code = code * 10 + (status_line[i] - '0');
	}
	if (code < 100 || code > 599) {
		detail::set_err(err, "out-of-range HTTP response status code");
		return -EPROTO;
	}
	if (status_line.size() > 12u) {
		if (status_line[12] != ' ') {
			detail::set_err(err, "malformed HTTP response status line");
			return -EPROTO;
		}
		const std::string_view reason = status_line.substr(13u);
		if (detail::has_ctl_except_htab(reason)) {
			detail::set_err(err, "invalid control character in HTTP status text");
			return -EPROTO;
		}
		out.status_text.assign(reason);
	}
	out.status_code = code;

	bool saw_te = false;
	bool saw_conn_close = false;
	bool saw_conn_keepalive = false;
	if (line_end != std::string_view::npos) {
		size_t pos = line_end + 2u;
		while (pos < raw_head.size()) {
			const size_t next = raw_head.find("\r\n", pos);
			const std::string_view line = (next == std::string_view::npos)
			                                      ? raw_head.substr(pos)
			                                      : raw_head.substr(pos, next - pos);
			if (line.empty() || has_bare_cr_or_lf(line)) {
				detail::set_err(err,
				                "malformed or empty HTTP response header line");
				return -EPROTO;
			}
			const size_t colon = line.find(':');
			if (colon == std::string_view::npos) {
				detail::set_err(err, "colon-less HTTP response header line");
				return -EPROTO;
			}
			const std::string_view raw_name = line.substr(0u, colon);
			if (!is_valid_http_header_name(raw_name)) {
				detail::set_err(err, "invalid HTTP response header name");
				return -EPROTO;
			}
			const std::string_view raw_val = detail::trim_ows(line.substr(colon + 1u));
			if (detail::has_ctl_except_htab(raw_val)) {
				detail::set_err(
					err,
					"invalid control character in HTTP response header value");
				return -EPROTO;
			}
			const std::string k = detail::lower_ascii(raw_name);
			const std::string v(raw_val);

			if (k == "content-length") {
				if (out.has_content_length || v.empty()) {
					detail::set_err(
						err,
						"duplicate or empty Content-Length in response");
					return -EPROTO;
				}
				bool overflow = false;
				if (!detail::parse_strict_size_t_dec(v, out.content_length,
				                                     overflow)) {
					detail::set_err(err, "invalid Content-Length in response");
					return -EPROTO;
				}
				out.has_content_length = true;
			} else if (k == "transfer-encoding") {
				if (saw_te || v.empty() || detail::lower_ascii(v) != "chunked") {
					detail::set_err(
						err, "unsupported or duplicate Transfer-Encoding "
						     "in response");
					return -EPROTO;
				}
				saw_te = true;
				out.chunked = true;
			} else if (k == "connection") {
				if (detail::header_has_connection_token(v, "close"))
					saw_conn_close = true;
				if (detail::header_has_connection_token(v, "keep-alive"))
					saw_conn_keepalive = true;
			}

			if (auto it = out.headers.find(k); it != out.headers.end()) {
				if (k != "content-length" && k != "transfer-encoding") {
					it->second += ", ";
					it->second += v;
				}
			} else {
				out.headers.emplace(k, v);
			}

			if (next == std::string_view::npos)
				break;
			pos = next + 2u;
		}
	}

	if (out.chunked && out.has_content_length) {
		detail::set_err(err, "response has both Transfer-Encoding and Content-Length");
		return -EPROTO;
	}
	out.connection_close = saw_conn_close || (status_line[7] == '0' && !saw_conn_keepalive);
	return 0;
}

int read_http_response_head(int fd, std::string &io_buf, HttpResponseHead &out, int timeout_ms,
                            const volatile sig_atomic_t *cancel_flag, std::string *err)
{
	out = HttpResponseHead{};
	const bool has_deadline = (timeout_ms >= 0);
	const detail::Clock::time_point deadline =
		has_deadline ? (detail::Clock::now() + std::chrono::milliseconds(timeout_ms))
			     : detail::Clock::time_point{};

	char tmp[4096];
	size_t hdr_end = io_buf.find("\r\n\r\n");
	while (hdr_end == std::string::npos) {
		if (io_buf.size() > kMaxHttpHeaderBytes) {
			detail::set_err(err, "HTTP response headers exceed limit");
			return -EPROTO;
		}
		if (detail::has_bare_line_ending_in_prefix(io_buf, io_buf.size())) {
			detail::set_err(err, "bare CR/LF in HTTP response headers");
			return -EPROTO;
		}
		const size_t search_from = (io_buf.size() >= 3u) ? (io_buf.size() - 3u) : 0u;
		int io_err = 0;
		const ssize_t n = detail::recv_with_timeout(fd, tmp, sizeof(tmp), has_deadline,
		                                            deadline, cancel_flag, &io_err, err);
		if (n <= 0)
			return (io_err != 0) ? io_err : -ECONNRESET;
		io_buf.append(tmp, static_cast<size_t>(n));
		hdr_end = io_buf.find("\r\n\r\n", search_from);
	}

	if (hdr_end > kMaxHttpHeaderBytes) {
		detail::set_err(err, "HTTP response headers exceed limit");
		return -EPROTO;
	}
	const int rc = parse_http_response_head(std::string_view(io_buf.data(), hdr_end), out, err);
	if (rc != 0)
		return rc;

	io_buf.erase(0u, hdr_end + 4u);
	return 0;
}

} /* namespace cinder::http */
