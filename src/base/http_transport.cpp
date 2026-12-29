/*
 * Cinder: engine/http_transport.cpp
 *
 * Pure zero-GPU POSIX implementation of the shared HTTP/1.1 transport,
 * strict RFC 9112 parser, chunked/SSE codecs, and security helpers.
 */

#include "base/http_transport.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace cinder::http
{

namespace
{

constexpr int kPollSliceMs = 50;

using Clock = std::chrono::steady_clock;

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

} /* namespace */

bool has_bare_cr_or_lf(std::string_view s)
{
	return s.find('\r') != std::string_view::npos || s.find('\n') != std::string_view::npos;
}

bool is_valid_http_header_name(std::string_view name)
{
	if (name.empty())
		return false;
	for (unsigned char c : name) {
		if (!is_rfc9110_tchar(c))
			return false;
	}
	return true;
}

bool is_valid_http_origin_literal(std::string_view origin)
{
	if (origin.empty() || has_ctl_or_ws(origin))
		return false;
	const size_t sep = origin.find("://");
	if (sep == std::string_view::npos)
		return false;
	const std::string scheme = lower_ascii(origin.substr(0u, sep));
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
		out.path = peek_request_path(raw_head);
		set_err(err, "HTTP request headers exceed maximum size");
		return 413;
	}
	if (raw_head.empty()) {
		set_err(err, "empty HTTP request head");
		return 400;
	}

	const size_t line_end = raw_head.find("\r\n");
	const std::string_view req_line =
		(line_end == std::string_view::npos) ? raw_head : raw_head.substr(0u, line_end);
	if (has_bare_cr_or_lf(req_line)) {
		set_err(err, "bare CR/LF in HTTP request line");
		return 400;
	}

	const size_t sp1 = req_line.find(' ');
	if (sp1 == std::string_view::npos || sp1 == 0u) {
		set_err(err, "malformed HTTP request line");
		return 400;
	}
	const size_t sp2 = req_line.find(' ', sp1 + 1u);
	if (sp2 == std::string_view::npos || sp2 == sp1 + 1u || sp2 + 1u >= req_line.size()) {
		set_err(err, "malformed HTTP request line");
		return 400;
	}
	if (req_line.find(' ', sp2 + 1u) != std::string_view::npos) {
		set_err(err, "unexpected extra space in HTTP request line");
		return 400;
	}

	const std::string_view method = req_line.substr(0u, sp1);
	const std::string_view target = req_line.substr(sp1 + 1u, sp2 - sp1 - 1u);
	const std::string_view version = req_line.substr(sp2 + 1u);
	if (!is_valid_http_header_name(method)) {
		set_err(err, "invalid HTTP request method");
		return 400;
	}
	if (has_ctl_or_ws(target)) {
		set_err(err, "invalid characters in HTTP request target");
		return 400;
	}
	if (version.size() != 8u || version.compare(0u, 5u, "HTTP/") != 0 || version[5] < '0' ||
	    version[5] > '9' || version[6] != '.' || version[7] < '0' || version[7] > '9') {
		set_err(err, "malformed HTTP version");
		return 400;
	}
	if (version[5] != '1') {
		set_err(err, "unsupported HTTP version");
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
				set_err(err, "malformed or empty HTTP header line");
				return 400;
			}
			const size_t colon = line.find(':');
			if (colon == std::string_view::npos) {
				set_err(err, "colon-less HTTP header line");
				return 400;
			}
			const std::string_view raw_name = line.substr(0u, colon);
			if (!is_valid_http_header_name(raw_name)) {
				set_err(err, "invalid HTTP header field name");
				return 400;
			}
			const std::string_view raw_val = trim_ows(line.substr(colon + 1u));
			if (has_ctl_except_htab(raw_val)) {
				set_err(err, "invalid control characters in HTTP header value");
				return 400;
			}
			const std::string k = lower_ascii(raw_name);
			const std::string v(raw_val);

			const bool single_security_hdr =
				(k == "host" || k == "origin" || k == "sec-fetch-site" ||
			         k == "authorization" || k == "x-api-key");
			if (auto it = out.headers.find(k); it != out.headers.end()) {
				if (single_security_hdr) {
					set_err(err, "duplicate security header: " + k);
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
					set_err(err, "duplicate or empty Content-Length header");
					return 400;
				}
				bool overflow = false;
				if (!parse_strict_size_t_dec(v, out_cl, overflow)) {
					set_err(err, overflow ? "Content-Length overflow"
					                      : "invalid Content-Length value");
					return overflow ? 413 : 400;
				}
				out_has_cl = true;
			} else if (k == "transfer-encoding") {
				if (saw_te || v.empty()) {
					set_err(err, "duplicate or empty Transfer-Encoding header");
					return 400;
				}
				saw_te = true;
				if (lower_ascii(v) != "chunked") {
					set_err(err, "unsupported Transfer-Encoding value");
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
		set_err(err, "Transfer-Encoding combined with Content-Length (RFC 9112 §6.3)");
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
		const Clock::time_point deadline =
			has_deadline ? (Clock::now() + std::chrono::milliseconds(idle_timeout_ms))
				     : Clock::time_point{};
		int io_err = 0;
		const ssize_t n = recv_with_timeout(fd, tmp, sizeof(tmp), has_deadline, deadline,
		                                    nullptr, &io_err, err);
		if (n <= 0)
			return -1;
		buf.append(tmp, static_cast<size_t>(n));
		hdr_end = buf.find("\r\n\r\n", search_from);

		const size_t check_limit = (hdr_end == std::string::npos) ? buf.size() : hdr_end;
		if (check_limit > kMaxHttpHeaderBytes) {
			out.path = peek_request_path(buf);
			set_err(err, "HTTP request headers exceed maximum size");
			return 413;
		}
		if (hdr_end == std::string::npos &&
		    has_bare_line_ending_in_prefix(buf, buf.size())) {
			set_err(err, "bare CR/LF in HTTP request headers");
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
		set_err(err, "HTTP request Content-Length exceeds body limit");
		return 413;
	}

	if (auto exp_it = out.headers.find("expect");
	    exp_it != out.headers.end() && lower_ascii(exp_it->second) == "100-continue") {
		static constexpr const char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
		if (!send_all_fd(fd, kContinue, sizeof(kContinue) - 1u, idle_timeout_ms)) {
			set_err(err, "failed sending 100 Continue");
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
		const Clock::time_point deadline =
			has_deadline ? (Clock::now() + std::chrono::milliseconds(idle_timeout_ms))
				     : Clock::time_point{};
		int io_err = 0;
		const ssize_t n = recv_with_timeout(fd, tmp, want, has_deadline, deadline, nullptr,
		                                    &io_err, err);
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
		set_err(err, "invalid or oversized HTTP response head");
		return -EPROTO;
	}

	const size_t line_end = raw_head.find("\r\n");
	const std::string_view status_line =
		(line_end == std::string_view::npos) ? raw_head : raw_head.substr(0u, line_end);
	if (has_bare_cr_or_lf(status_line) || status_line.size() < 12u ||
	    status_line.compare(0u, 7u, "HTTP/1.") != 0 || status_line[7] < '0' ||
	    status_line[7] > '9' || status_line[8] != ' ') {
		set_err(err, "malformed HTTP response status line");
		return -EPROTO;
	}
	int code = 0;
	for (size_t i = 9u; i < 12u; ++i) {
		if (status_line[i] < '0' || status_line[i] > '9') {
			set_err(err, "non-numeric HTTP response status code");
			return -EPROTO;
		}
		code = code * 10 + (status_line[i] - '0');
	}
	if (code < 100 || code > 599) {
		set_err(err, "out-of-range HTTP response status code");
		return -EPROTO;
	}
	if (status_line.size() > 12u) {
		if (status_line[12] != ' ') {
			set_err(err, "malformed HTTP response status line");
			return -EPROTO;
		}
		const std::string_view reason = status_line.substr(13u);
		if (has_ctl_except_htab(reason)) {
			set_err(err, "invalid control character in HTTP status text");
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
				set_err(err, "malformed or empty HTTP response header line");
				return -EPROTO;
			}
			const size_t colon = line.find(':');
			if (colon == std::string_view::npos) {
				set_err(err, "colon-less HTTP response header line");
				return -EPROTO;
			}
			const std::string_view raw_name = line.substr(0u, colon);
			if (!is_valid_http_header_name(raw_name)) {
				set_err(err, "invalid HTTP response header name");
				return -EPROTO;
			}
			const std::string_view raw_val = trim_ows(line.substr(colon + 1u));
			if (has_ctl_except_htab(raw_val)) {
				set_err(err,
				        "invalid control character in HTTP response header value");
				return -EPROTO;
			}
			const std::string k = lower_ascii(raw_name);
			const std::string v(raw_val);

			if (k == "content-length") {
				if (out.has_content_length || v.empty()) {
					set_err(err,
					        "duplicate or empty Content-Length in response");
					return -EPROTO;
				}
				bool overflow = false;
				if (!parse_strict_size_t_dec(v, out.content_length, overflow)) {
					set_err(err, "invalid Content-Length in response");
					return -EPROTO;
				}
				out.has_content_length = true;
			} else if (k == "transfer-encoding") {
				if (saw_te || v.empty() || lower_ascii(v) != "chunked") {
					set_err(err, "unsupported or duplicate Transfer-Encoding "
					             "in response");
					return -EPROTO;
				}
				saw_te = true;
				out.chunked = true;
			} else if (k == "connection") {
				if (header_has_connection_token(v, "close"))
					saw_conn_close = true;
				if (header_has_connection_token(v, "keep-alive"))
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
		set_err(err, "response has both Transfer-Encoding and Content-Length");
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
	const Clock::time_point deadline =
		has_deadline ? (Clock::now() + std::chrono::milliseconds(timeout_ms))
			     : Clock::time_point{};

	char tmp[4096];
	size_t hdr_end = io_buf.find("\r\n\r\n");
	while (hdr_end == std::string::npos) {
		if (io_buf.size() > kMaxHttpHeaderBytes) {
			set_err(err, "HTTP response headers exceed limit");
			return -EPROTO;
		}
		if (has_bare_line_ending_in_prefix(io_buf, io_buf.size())) {
			set_err(err, "bare CR/LF in HTTP response headers");
			return -EPROTO;
		}
		const size_t search_from = (io_buf.size() >= 3u) ? (io_buf.size() - 3u) : 0u;
		int io_err = 0;
		const ssize_t n = recv_with_timeout(fd, tmp, sizeof(tmp), has_deadline, deadline,
		                                    cancel_flag, &io_err, err);
		if (n <= 0)
			return (io_err != 0) ? io_err : -ECONNRESET;
		io_buf.append(tmp, static_cast<size_t>(n));
		hdr_end = io_buf.find("\r\n\r\n", search_from);
	}

	if (hdr_end > kMaxHttpHeaderBytes) {
		set_err(err, "HTTP response headers exceed limit");
		return -EPROTO;
	}
	const int rc = parse_http_response_head(std::string_view(io_buf.data(), hdr_end), out, err);
	if (rc != 0)
		return rc;

	io_buf.erase(0u, hdr_end + 4u);
	return 0;
}

IncrementalChunkDecoder::Status IncrementalChunkDecoder::feed(std::string_view data,
                                                              std::string &out_decoded,
                                                              size_t max_decoded_bytes,
                                                              std::string *err)
{
	if (state_ == State::Done)
		return Status::Done;
	if (state_ == State::Error)
		return Status::Error;

	if (!data.empty())
		buf_.append(data.data(), data.size());

	for (;;) {
		if (state_ == State::SizeLine) {
			const size_t nl = buf_.find('\n');
			if (nl == std::string::npos) {
				if (buf_.size() > kMaxChunkLineBytes ||
				    has_bare_line_ending_in_prefix(buf_, buf_.size())) {
					state_ = State::Error;
					set_err(err, "malformed or oversized chunk size line");
					return Status::Error;
				}
				return Status::NeedMore;
			}
			if (nl == 0u || buf_[nl - 1u] != '\r') {
				state_ = State::Error;
				set_err(err, "bare LF in chunk size line");
				return Status::Error;
			}
			const std::string_view line(buf_.data(), nl - 1u);
			if (line.size() > kMaxChunkLineBytes || has_bare_cr_or_lf(line)) {
				state_ = State::Error;
				set_err(err, "malformed or oversized chunk size line");
				return Status::Error;
			}
			const size_t semi = line.find(';');
			const std::string_view raw_size =
				semi == std::string_view::npos ? line : line.substr(0u, semi);
			const std::string_view hex_sv = trim_trailing_ows(raw_size);
			size_t chunk_len = 0u;
			bool overflow = false;
			if (!parse_strict_size_t_hex(hex_sv, chunk_len, overflow)) {
				state_ = State::Error;
				overflowed_ = overflow;
				set_err(err,
				        overflow ? "chunk size overflow" : "invalid chunk size");
				return Status::Error;
			}
			buf_.erase(0u, nl + 1u);
			if (chunk_len == 0u) {
				trailer_bytes_ = 0u;
				state_ = State::Trailers;
				continue;
			}
			if (max_decoded_bytes < decoded_bytes_ ||
			    chunk_len > max_decoded_bytes - decoded_bytes_) {
				state_ = State::Error;
				overflowed_ = true;
				set_err(err, "chunked body exceeds max_decoded_bytes");
				return Status::Error;
			}
			remaining_ = chunk_len;
			state_ = State::Data;
		} else if (state_ == State::Data) {
			if (buf_.empty())
				return Status::NeedMore;
			const size_t take = std::min(remaining_, buf_.size());
			out_decoded.append(buf_.data(), take);
			decoded_bytes_ += take;
			buf_.erase(0u, take);
			remaining_ -= take;
			if (remaining_ == 0u)
				state_ = State::DataCrlf;
		} else if (state_ == State::DataCrlf) {
			if (buf_.empty())
				return Status::NeedMore;
			if (buf_[0] != '\r') {
				state_ = State::Error;
				set_err(err, "missing CRLF after chunk payload");
				return Status::Error;
			}
			if (buf_.size() < 2u)
				return Status::NeedMore;
			if (buf_[1] != '\n') {
				state_ = State::Error;
				set_err(err, "malformed CRLF after chunk payload");
				return Status::Error;
			}
			buf_.erase(0u, 2u);
			state_ = State::SizeLine;
		} else if (state_ == State::Trailers) {
			const size_t nl = buf_.find('\n');
			if (nl == std::string::npos) {
				if (trailer_bytes_ + buf_.size() > kMaxHttpHeaderBytes ||
				    has_bare_line_ending_in_prefix(buf_, buf_.size())) {
					state_ = State::Error;
					set_err(err, "malformed or oversized chunk trailers");
					return Status::Error;
				}
				return Status::NeedMore;
			}
			if (nl == 0u || buf_[nl - 1u] != '\r') {
				state_ = State::Error;
				set_err(err, "bare LF in chunk trailer");
				return Status::Error;
			}
			const std::string_view tline(buf_.data(), nl - 1u);
			if (has_bare_cr_or_lf(tline)) {
				state_ = State::Error;
				set_err(err, "bare CR in chunk trailer");
				return Status::Error;
			}
			if (tline.empty()) {
				buf_.erase(0u, nl + 1u);
				state_ = State::Done;
				return Status::Done;
			}
			const size_t colon = tline.find(':');
			if (colon == std::string_view::npos ||
			    !is_valid_http_header_name(tline.substr(0u, colon))) {
				state_ = State::Error;
				set_err(err, "malformed chunk trailer header");
				return Status::Error;
			}
			trailer_bytes_ += nl + 1u;
			if (trailer_bytes_ > kMaxHttpHeaderBytes) {
				state_ = State::Error;
				overflowed_ = true;
				set_err(err, "chunked trailers exceed kMaxHttpHeaderBytes");
				return Status::Error;
			}
			buf_.erase(0u, nl + 1u);
		} else {
			return (state_ == State::Done) ? Status::Done : Status::Error;
		}
	}
}

bool IncrementalChunkDecoder::finished() const
{
	return state_ == State::Done;
}

size_t IncrementalChunkDecoder::decoded_bytes() const
{
	return decoded_bytes_;
}

bool IncrementalChunkDecoder::overflowed() const
{
	return overflowed_;
}

int read_chunked_body(int fd, std::string &io_buf, size_t &cursor, std::string &out_body,
                      size_t max_body_bytes, int timeout_ms)
{
	out_body.clear();
	IncrementalChunkDecoder dec;

	if (cursor < io_buf.size()) {
		const std::string_view rem(io_buf.data() + cursor, io_buf.size() - cursor);
		cursor = io_buf.size();
		const IncrementalChunkDecoder::Status s = dec.feed(rem, out_body, max_body_bytes);
		if (s == IncrementalChunkDecoder::Status::Done)
			return 0;
		if (s == IncrementalChunkDecoder::Status::Error)
			return dec.overflowed() ? 413 : 400;
	}

	const bool has_deadline = (timeout_ms >= 0);
	char tmp[8192];
	for (;;) {
		const Clock::time_point deadline =
			has_deadline ? (Clock::now() + std::chrono::milliseconds(timeout_ms))
				     : Clock::time_point{};
		int io_err = 0;
		const ssize_t n = recv_with_timeout(fd, tmp, sizeof(tmp), has_deadline, deadline,
		                                    nullptr, &io_err, nullptr);
		if (n <= 0)
			return -1;
		const IncrementalChunkDecoder::Status s = dec.feed(
			std::string_view(tmp, static_cast<size_t>(n)), out_body, max_body_bytes);
		if (s == IncrementalChunkDecoder::Status::Done)
			return 0;
		if (s == IncrementalChunkDecoder::Status::Error)
			return dec.overflowed() ? 413 : 400;
	}
}

bool is_sse_content_type(std::string_view content_type)
{
	const size_t semi = content_type.find(';');
	std::string_view media =
		(semi == std::string_view::npos) ? content_type : content_type.substr(0u, semi);
	while (!media.empty() && (media.front() == ' ' || media.front() == '\t' ||
	                          media.front() == '\r' || media.front() == '\n')) {
		media.remove_prefix(1u);
	}
	while (!media.empty() && (media.back() == ' ' || media.back() == '\t' ||
	                          media.back() == '\r' || media.back() == '\n')) {
		media.remove_suffix(1u);
	}
	if (media.size() != 17u)
		return false;
	static constexpr std::string_view kSse = "text/event-stream";
	for (size_t i = 0u; i < kSse.size(); ++i) {
		unsigned char c = static_cast<unsigned char>(media[i]);
		if (c >= 'A' && c <= 'Z')
			c = static_cast<unsigned char>(c - 'A' + 'a');
		if (static_cast<char>(c) != kSse[i])
			return false;
	}
	return true;
}

void SseFrameParser::process_line(std::string_view line, const EventCallback &on_event,
                                  const CommentCallback &on_comment,
                                  const ControlCallback &on_control)
{
	if (stopped_)
		return;
	if (line.empty()) {
		if (has_data_)
			dispatch_event(on_event);
		else if (cur_.has_id || cur_.has_retry)
			dispatch_control(on_control);
		else
			cur_ = SseEvent{};
		return;
	}
	if (line.front() == ':') {
		if (on_comment && !on_comment(line.substr(1u)))
			stopped_ = true;
		return;
	}

	const size_t colon = line.find(':');
	const std::string_view field =
		(colon == std::string_view::npos) ? line : line.substr(0u, colon);
	std::string_view val =
		(colon == std::string_view::npos) ? std::string_view{} : line.substr(colon + 1u);
	if (!val.empty() && val.front() == ' ')
		val.remove_prefix(1u);

	if (field == "data") {
		if (has_data_)
			cur_.data.push_back('\n');
		cur_.data.append(val.data(), val.size());
		has_data_ = true;
		cur_.has_data = true;
	} else if (field == "event") {
		cur_.event.assign(val.data(), val.size());
	} else if (field == "id") {
		if (val.find('\0') == std::string_view::npos) {
			cur_.id.assign(val.data(), val.size());
			cur_.has_id = true;
		}
	} else if (field == "retry") {
		uint64_t retry_val = 0u;
		bool valid = !val.empty();
		for (unsigned char c : val) {
			if (c < '0' || c > '9') {
				valid = false;
				break;
			}
			const uint64_t d = static_cast<uint64_t>(c - '0');
			if (retry_val > (std::numeric_limits<uint64_t>::max() - d) / 10u) {
				valid = false;
				break;
			}
			retry_val = retry_val * 10u + d;
		}
		if (valid) {
			cur_.has_retry = true;
			cur_.retry_ms = retry_val;
		}
	}
}

void SseFrameParser::dispatch_event(const EventCallback &on_event)
{
	SseEvent ev = std::move(cur_);
	cur_ = SseEvent{};
	has_data_ = false;
	if (on_event && !on_event(ev))
		stopped_ = true;
}

void SseFrameParser::dispatch_control(const ControlCallback &on_control)
{
	SseEvent ev = std::move(cur_);
	cur_ = SseEvent{};
	ev.event.clear();
	if (on_control && !on_control(ev))
		stopped_ = true;
}

void SseFrameParser::feed(std::string_view chunk, const EventCallback &on_event,
                          const CommentCallback &on_comment, const ControlCallback &on_control)
{
	if (stopped_ || chunk.empty())
		return;

	size_t i = 0u;
	if (pending_cr_) {
		pending_cr_ = false;
		if (chunk[0] == '\n')
			i = 1u;
	}

	while (i < chunk.size() && !stopped_) {
		const size_t sep = chunk.find_first_of("\r\n", i);
		if (sep == std::string_view::npos) {
			line_buf_.append(chunk.data() + i, chunk.size() - i);
			break;
		}
		if (line_buf_.empty()) {
			process_line(chunk.substr(i, sep - i), on_event, on_comment, on_control);
		} else {
			line_buf_.append(chunk.data() + i, sep - i);
			process_line(line_buf_, on_event, on_comment, on_control);
			line_buf_.clear();
		}
		if (chunk[sep] == '\r') {
			if (sep + 1u < chunk.size()) {
				i = (chunk[sep + 1u] == '\n') ? (sep + 2u) : (sep + 1u);
			} else {
				pending_cr_ = true;
				break;
			}
		} else {
			i = sep + 1u;
		}
	}
}

void SseFrameParser::flush(const EventCallback &on_event, const CommentCallback &on_comment,
                           const ControlCallback &on_control)
{
	pending_cr_ = false;
	if (stopped_)
		return;
	if (!line_buf_.empty()) {
		const std::string line = std::move(line_buf_);
		line_buf_.clear();
		process_line(line, on_event, on_comment, on_control);
	}
	if (!stopped_) {
		if (has_data_)
			dispatch_event(on_event);
		else if (cur_.has_id || cur_.has_retry)
			dispatch_control(on_control);
	}
}

size_t SseFrameParser::pending_bytes() const
{
	return line_buf_.size() + cur_.event.size() + cur_.data.size() + cur_.id.size();
}

std::string format_sse_event(const SseEvent &ev)
{
	std::string out;
	out.reserve(ev.event.size() + ev.id.size() + ev.data.size() + 48u);
	if (!ev.event.empty()) {
		out += "event: ";
		out += ev.event;
		out += '\n';
	}
	if (ev.has_id || !ev.id.empty()) {
		if (ev.id.empty()) {
			out += "id:\n";
		} else {
			out += "id: ";
			out += ev.id;
			out += '\n';
		}
	}
	if (ev.has_retry) {
		out += "retry: ";
		out += std::to_string(ev.retry_ms);
		out += '\n';
	}
	if (ev.has_data || !ev.data.empty()) {
		const std::string_view data_sv(ev.data);
		size_t pos = 0u;
		while (true) {
			const size_t nl = data_sv.find('\n', pos);
			const std::string_view line = (nl == std::string_view::npos)
			                                      ? data_sv.substr(pos)
			                                      : data_sv.substr(pos, nl - pos);
			out += "data: ";
			out.append(line.data(), line.size());
			out += '\n';
			if (nl == std::string_view::npos)
				break;
			pos = nl + 1u;
		}
	}
	out += '\n';
	return out;
}

std::string format_sse_comment(std::string_view comment)
{
	std::string out;
	out.reserve(comment.size() + 3u);
	out.push_back(':');
	out.append(comment.data(), comment.size());
	out.append("\n\n");
	return out;
}

void NdjsonFrameParser::feed(std::string_view chunk, const LineCallback &on_line)
{
	if (stopped_ || chunk.empty())
		return;
	pending_.append(chunk.data(), chunk.size());
	size_t pos = 0u;
	while (!stopped_) {
		const size_t nl = pending_.find('\n', pos);
		if (nl == std::string::npos)
			break;
		const std::string_view one_line(pending_.data() + pos, nl - pos + 1u);
		pos = nl + 1u;
		if (on_line && !on_line(one_line)) {
			stopped_ = true;
			break;
		}
	}
	if (pos > 0u)
		pending_.erase(0u, pos);
}

void NdjsonFrameParser::flush(const LineCallback &on_line)
{
	if (stopped_ || pending_.empty())
		return;
	const std::string tail = std::move(pending_);
	pending_.clear();
	if (on_line && !on_line(tail))
		stopped_ = true;
}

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
	Clock::time_point deadline =
		has_total_deadline
			? (Clock::now() + std::chrono::milliseconds(timeout_ms))
			: (has_stall_deadline
	                           ? (Clock::now() + std::chrono::milliseconds(stall_timeout_ms))
	                           : Clock::time_point{});
	size_t off = 0u;
	while (off < len) {
		if (cancel_flag && *cancel_flag)
			return false;
		const ssize_t n = ::send(fd, p + off, len - off, send_flags);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			if (errno == EAGAIN || errno == EWOULDBLOCK) {
				if (poll_fd_io(fd, POLLOUT, has_deadline, deadline, cancel_flag,
				               nullptr) != 0)
					return false;
				continue;
			}
			return false;
		}
		if (n == 0)
			return false;
		off += static_cast<size_t>(n);
		if (has_stall_deadline)
			deadline = Clock::now() + std::chrono::milliseconds(stall_timeout_ms);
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
	hdr += format_cors_reply_headers(reply_ctx);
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
	hdr += format_cors_reply_headers(reply_ctx);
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

bool is_valid_api_key(std::string_view key)
{
	if (key.empty())
		return true;
	for (unsigned char c : key) {
		if (c <= 0x20u || c >= 0x7Fu)
			return false;
	}
	return true;
}

bool constant_time_equals(std::string_view input, std::string_view expected)
{
	volatile uint8_t diff = (input.size() == expected.size()) ? 0u : 1u;
	for (size_t i = 0u; i < expected.size(); ++i) {
		const uint8_t ca = (i < input.size()) ? static_cast<uint8_t>(input[i]) : 0u;
		const uint8_t cb = static_cast<uint8_t>(expected[i]);
		diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(ca ^ cb));
	}
	return diff == 0u;
}

bool verify_request_api_key(const std::unordered_map<std::string, std::string> &headers,
                            std::string_view expected_key)
{
	if (expected_key.empty())
		return true;

	bool saw_credential = false;
	if (auto ait = headers.find("authorization"); ait != headers.end()) {
		saw_credential = true;
		const std::string_view v(ait->second);
		const size_t sp = v.find_first_of(" \t");
		if (sp == std::string_view::npos)
			return false;
		if (lower_ascii(v.substr(0u, sp)) != "bearer")
			return false;
		const size_t tok_start = v.find_first_not_of(" \t", sp);
		if (tok_start == std::string_view::npos)
			return false;
		if (!constant_time_equals(v.substr(tok_start), expected_key))
			return false;
	}
	if (auto xit = headers.find("x-api-key"); xit != headers.end()) {
		saw_credential = true;
		if (!constant_time_equals(xit->second, expected_key))
			return false;
	}
	return saw_credential;
}

int parse_cors_origin_config(std::string_view raw, CorsOriginConfig &out, std::string *err)
{
	out = CorsOriginConfig{};
	const std::string_view trimmed = trim_ows(raw);
	if (trimmed.empty())
		return 0;
	if (trimmed == "*") {
		out.wildcard = true;
		return 0;
	}
	size_t pos = 0u;
	while (pos <= trimmed.size()) {
		const size_t comma = trimmed.find(',', pos);
		const std::string_view tok = trim_ows(comma == std::string_view::npos
		                                              ? trimmed.substr(pos)
		                                              : trimmed.substr(pos, comma - pos));
		if (!is_valid_http_origin_literal(tok)) {
			set_err(err, "invalid --cors-origin entry '" + std::string(tok) +
			                     "' (expected '*' or comma-separated "
			                     "http(s)://<host>[:port] origins)");
			out = CorsOriginConfig{};
			return -EINVAL;
		}
		out.allowed.emplace_back(tok);
		if (comma == std::string_view::npos)
			break;
		pos = comma + 1u;
	}
	return 0;
}

void evaluate_cors_policy(const std::unordered_map<std::string, std::string> &headers,
                          const CorsOriginConfig &cfg, bool allow_scope_hdr, bool is_preflight,
                          HttpReplyContext &policy_out, bool &origin_rejected_out)
{
	std::string preserved_req_id = std::move(policy_out.request_id);
	policy_out = HttpReplyContext{};
	policy_out.request_id = std::move(preserved_req_id);
	origin_rejected_out = false;

	auto oit = headers.find("origin");
	if (oit == headers.end()) {
		if (cfg.wildcard) {
			policy_out.allow_origin = "*";
			policy_out.is_preflight = is_preflight;
		}
		return;
	}

	const std::string &req_origin = oit->second;
	if (has_bare_cr_or_lf(req_origin)) {
		origin_rejected_out = true;
		return;
	}
	const bool loopback_origin = is_loopback_origin(req_origin);
	if (cfg.wildcard) {
		policy_out.allow_origin = "*";
		policy_out.allow_scope_hdr = allow_scope_hdr && loopback_origin;
		policy_out.is_preflight = is_preflight;
		return;
	}
	if (!cfg.allowed.empty()) {
		for (const auto &allowed : cfg.allowed) {
			if (allowed == req_origin) {
				policy_out.allow_origin = req_origin;
				policy_out.vary = true;
				policy_out.allow_scope_hdr = allow_scope_hdr && loopback_origin;
				policy_out.is_preflight = is_preflight;
				return;
			}
		}
		origin_rejected_out = true;
		return;
	}
	if (loopback_origin) {
		policy_out.allow_origin = req_origin;
		policy_out.vary = true;
		policy_out.allow_scope_hdr = allow_scope_hdr;
		policy_out.is_preflight = is_preflight;
		return;
	}
	origin_rejected_out = true;
}

bool is_loopback_peer_addr(const struct sockaddr *sa, socklen_t len)
{
	if (!sa)
		return false;
	if (sa->sa_family == AF_UNIX)
		return true;
	if (sa->sa_family == AF_INET) {
		if (len < sizeof(struct sockaddr_in))
			return false;
		const auto *sin = reinterpret_cast<const struct sockaddr_in *>(sa);
		const uint32_t addr = ntohl(sin->sin_addr.s_addr);
		return (addr >> 24) == 127u;
	}
	if (sa->sa_family == AF_INET6) {
		if (len < sizeof(struct sockaddr_in6))
			return false;
		const auto *sin6 = reinterpret_cast<const struct sockaddr_in6 *>(sa);
		if (IN6_IS_ADDR_LOOPBACK(&sin6->sin6_addr))
			return true;
		if (IN6_IS_ADDR_V4MAPPED(&sin6->sin6_addr)) {
			uint32_t v4 = 0u;
			std::memcpy(&v4, &sin6->sin6_addr.s6_addr[12], sizeof(v4));
			return (ntohl(v4) >> 24) == 127u;
		}
		return false;
	}
	return false;
}

bool is_loopback_peer(int fd)
{
	struct sockaddr_storage ss{};
	socklen_t slen = sizeof(ss);
	if (::getpeername(fd, reinterpret_cast<struct sockaddr *>(&ss), &slen) != 0)
		return false;
	return is_loopback_peer_addr(reinterpret_cast<const struct sockaddr *>(&ss), slen);
}

bool is_loopback_host_header(std::string_view host)
{
	if (host.empty() || has_ctl_or_ws(host))
		return false;
	if (host.find('@') != std::string_view::npos || host.find('/') != std::string_view::npos ||
	    host.find('?') != std::string_view::npos || host.find('#') != std::string_view::npos)
		return false;

	if (host.front() == '[') {
		const size_t rb = host.find(']');
		if (rb == std::string_view::npos || rb <= 1u)
			return false;
		const std::string_view ip6 = host.substr(1u, rb - 1u);
		if (ip6.find(':') == std::string_view::npos)
			return false;
		if (rb + 1u < host.size()) {
			if (host[rb + 1u] != ':' || !is_valid_port_str(host.substr(rb + 2u)))
				return false;
		}
		return cinder::is_loopback_host_address(ip6);
	}

	std::string_view hpart = host;
	const size_t colon = host.find(':');
	if (colon != std::string_view::npos) {
		if (host.find(':', colon + 1u) != std::string_view::npos)
			return false;
		hpart = host.substr(0u, colon);
		if (!is_valid_port_str(host.substr(colon + 1u)))
			return false;
	}
	if (hpart.empty())
		return false;
	return cinder::is_loopback_host_address(hpart);
}

bool is_loopback_origin(std::string_view origin)
{
	if (origin.empty() || has_ctl_or_ws(origin))
		return false;
	const size_t sep = origin.find("://");
	if (sep == std::string_view::npos)
		return false;
	const std::string scheme = lower_ascii(origin.substr(0u, sep));
	if (scheme != "http" && scheme != "https")
		return false;
	return is_loopback_host_header(origin.substr(sep + 3u));
}

bool is_cross_site_fetch(const std::unordered_map<std::string, std::string> &headers)
{
	auto it = headers.find("sec-fetch-site");
	if (it == headers.end())
		return false;
	return lower_ascii(trim_ows(it->second)) == "cross-site";
}

bool validate_loopback_request_headers(const std::unordered_map<std::string, std::string> &headers,
                                       std::string *err_out, std::string *allowed_origin_out)
{
	if (allowed_origin_out)
		allowed_origin_out->clear();
	if (auto hit = headers.find("host"); hit != headers.end()) {
		if (!is_loopback_host_header(hit->second)) {
			set_err(err_out, "loopback API requires a loopback Host header");
			return false;
		}
	}
	if (is_cross_site_fetch(headers)) {
		set_err(err_out, "loopback API rejects cross-site browser requests");
		return false;
	}
	if (auto oit = headers.find("origin"); oit != headers.end()) {
		if (!is_loopback_origin(oit->second)) {
			set_err(err_out, "loopback API rejects non-loopback Origin");
			return false;
		}
		if (allowed_origin_out)
			*allowed_origin_out = oit->second;
	}
	return true;
}

size_t compute_max_media_http_body_bytes(size_t floor_bytes, size_t max_video_bytes,
                                         size_t max_audio_bytes, bool has_vision, bool has_audio)
{
	uint64_t cap = static_cast<uint64_t>(floor_bytes);
	if (has_vision) {
		const uint64_t v = static_cast<uint64_t>(max_video_bytes);
		const uint64_t q = (v / 3u) + ((v % 3u) ? 1ull : 0ull);
		const uint64_t b64 = q * 4ull + 4ull * 1024ull * 1024ull;
		cap = std::max(cap, b64);
	}
	if (has_audio) {
		const uint64_t audio_cap =
			static_cast<uint64_t>(max_audio_bytes) + 8ull * 1024ull * 1024ull;
		cap = std::max(cap, audio_cap);
	}
	if (cap > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return std::numeric_limits<size_t>::max();
	return static_cast<size_t>(cap);
}

} /* namespace cinder::http */
