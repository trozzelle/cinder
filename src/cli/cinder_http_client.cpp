/*
 * Cinder CLI: src/cli/cinder_http_client.cpp
 */

#include "cli/cinder_http_client.h"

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

constexpr size_t kMaxHttpHeaderBytes = 64u * 1024u;
constexpr size_t kMaxHttpBodyBytes   = 16u * 1024u * 1024u;
constexpr int    kPollSliceMs        = 50;

using Clock = std::chrono::steady_clock;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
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

bool parse_u32_strict(const std::string &s, uint32_t &out)
{
	if (s.empty())
		return false;
	for (char c : s) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
	}
	errno = 0;
	char *end = nullptr;
	unsigned long v = std::strtoul(s.c_str(), &end, 10);
	if (errno != 0 || !end || *end != '\0' || v > 0xfffffffful)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

struct ParsedUrl {
	std::string host;
	std::string port_str;
	std::string host_header;
	std::string path;
};

int parse_http_url(const std::string &url, ParsedUrl &out, std::string *err)
{
	out = ParsedUrl{};
	for (unsigned char c : url) {
		if (c <= 0x20u || c == 0x7fu) {
			set_err(err, "URL contains whitespace or control characters");
			return -EINVAL;
		}
	}
	constexpr std::string_view kPrefix = "http://";
	if (url.size() <= kPrefix.size() || url.compare(0u, kPrefix.size(), kPrefix) != 0) {
		set_err(err, "URL must start with http://");
		return -EINVAL;
	}

	const std::string rest      = url.substr(kPrefix.size());
	const size_t      slash     = rest.find('/');
	const std::string authority = (slash == std::string::npos) ? rest : rest.substr(0u, slash);
	out.path                    = (slash == std::string::npos) ? "/" : rest.substr(slash);

	if (authority.empty()) {
		set_err(err, "URL missing host");
		return -EINVAL;
	}

	if (authority[0] == '[') {
		const size_t rb = authority.find(']');
		if (rb == std::string::npos || rb == 1u) {
			set_err(err, "invalid IPv6 host in URL");
			return -EINVAL;
		}
		out.host = authority.substr(1u, rb - 1u);
		if (rb + 1u == authority.size()) {
			out.port_str    = "80";
			out.host_header = "[" + out.host + "]";
		} else if (authority[rb + 1u] == ':') {
			out.port_str = authority.substr(rb + 2u);
			uint32_t p = 0u;
			if (!parse_u32_strict(out.port_str, p) || p == 0u || p > 65535u) {
				set_err(err, "invalid port in URL");
				return -EINVAL;
			}
			out.host_header = "[" + out.host + "]:" + out.port_str;
		} else {
			set_err(err, "malformed authority in URL");
			return -EINVAL;
		}
	} else {
		const size_t colon = authority.rfind(':');
		if (colon == std::string::npos) {
			out.host        = authority;
			out.port_str    = "80";
			out.host_header = out.host;
		} else {
			out.host     = authority.substr(0u, colon);
			out.port_str = authority.substr(colon + 1u);
			uint32_t p = 0u;
			if (out.host.empty() || !parse_u32_strict(out.port_str, p) || p == 0u || p > 65535u) {
				set_err(err, "invalid host or port in URL");
				return -EINVAL;
			}
			out.host_header = out.host + ":" + out.port_str;
		}
	}

	if (out.host.empty()) {
		set_err(err, "empty host in URL");
		return -EINVAL;
	}
	return 0;
}

struct ScopedFd {
	int fd = -1;
	~ScopedFd()
	{
		if (fd >= 0)
			::close(fd);
	}
};

int remaining_ms(Clock::time_point deadline)
{
	const auto now = Clock::now();
	if (now >= deadline)
		return 0;
	const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
	return static_cast<int>(std::min<int64_t>(ms, 600000));
}

int poll_fd_until(int fd,
		  short events,
		  Clock::time_point deadline,
		  const volatile sig_atomic_t *cancel_flag,
		  std::string *err)
{
	while (true) {
		if (cancel_flag && *cancel_flag) {
			set_err(err, "request cancelled");
			return -ECANCELED;
		}
		const int rem = remaining_ms(deadline);
		if (rem <= 0) {
			set_err(err, "request timed out");
			return -ETIMEDOUT;
		}
		const int wait_ms = std::min(rem, kPollSliceMs);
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

int connect_tcp(const ParsedUrl &u,
		Clock::time_point deadline,
		const volatile sig_atomic_t *cancel_flag,
		int &out_fd,
		std::string *err)
{
	out_fd = -1;
	if (cancel_flag && *cancel_flag) {
		set_err(err, "request cancelled");
		return -ECANCELED;
	}

	struct addrinfo hints{};
	hints.ai_family   = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;

	struct addrinfo *res = nullptr;
	const int gai = ::getaddrinfo(u.host.c_str(), u.port_str.c_str(), &hints, &res);
	if (gai != 0 || !res) {
		set_err(err, std::string("failed to resolve ") + u.host + ": " + ::gai_strerror(gai));
		return -EHOSTUNREACH;
	}

	int last_errno = ECONNREFUSED;
	for (struct addrinfo *ai = res; ai != nullptr; ai = ai->ai_next) {
		if (cancel_flag && *cancel_flag) {
			::freeaddrinfo(res);
			set_err(err, "request cancelled");
			return -ECANCELED;
		}
		const int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
		if (fd < 0) {
			last_errno = errno;
			continue;
		}
#ifdef SO_NOSIGPIPE
		int one = 1;
		(void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
		const int flags = ::fcntl(fd, F_GETFL, 0);
		if (flags >= 0)
			(void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);

		const int cr = ::connect(fd, ai->ai_addr, ai->ai_addrlen);
		if (cr == 0) {
			::freeaddrinfo(res);
			out_fd = fd;
			return 0;
		}
		if (errno != EINPROGRESS) {
			last_errno = errno;
			::close(fd);
			continue;
		}

		const Clock::time_point attempt_deadline =
			(ai->ai_next != nullptr)
				? std::min(deadline, Clock::now() + std::chrono::seconds(3))
				: deadline;
		const int pr = poll_fd_until(fd, POLLOUT, attempt_deadline, cancel_flag, err);
		if (pr == -ETIMEDOUT && ai->ai_next != nullptr && Clock::now() < deadline) {
			last_errno = ETIMEDOUT;
			::close(fd);
			continue;
		}
		if (pr != 0) {
			::close(fd);
			::freeaddrinfo(res);
			return pr;
		}

		int so_err = 0;
		socklen_t so_len = sizeof(so_err);
		if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len) == 0 && so_err == 0) {
			::freeaddrinfo(res);
			out_fd = fd;
			return 0;
		}
		last_errno = (so_err != 0) ? so_err : ECONNREFUSED;
		::close(fd);
	}

	::freeaddrinfo(res);
	set_err(err, "failed to connect to " + u.host_header + ": " + std::strerror(last_errno));
	return -last_errno;
}

int send_all(int fd,
	     std::string_view data,
	     Clock::time_point deadline,
	     const volatile sig_atomic_t *cancel_flag,
	     std::string *err)
{
	size_t off = 0u;
	while (off < data.size()) {
		const int pr = poll_fd_until(fd, POLLOUT, deadline, cancel_flag, err);
		if (pr != 0)
			return pr;
#if defined(MSG_NOSIGNAL) && !defined(SO_NOSIGPIPE)
		const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
#else
		const ssize_t n = ::send(fd, data.data() + off, data.size() - off, 0);
#endif
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
				continue;
			set_err(err, std::string("send() failed: ") + std::strerror(errno));
			return -errno;
		}
		if (n == 0) {
			set_err(err, "connection closed during send");
			return -ECONNRESET;
		}
		off += static_cast<size_t>(n);
	}
	return 0;
}

struct ParsedHttpHeaders {
	int    status             = 0;
	bool   has_content_length = false;
	size_t content_length     = 0u;
	bool   chunked            = false;
};

int parse_http_headers(std::string_view raw, ParsedHttpHeaders &out, std::string *err)
{
	out = ParsedHttpHeaders{};
	size_t pos = 0u;
	size_t nl  = raw.find('\n');
	std::string_view status_line = (nl == std::string_view::npos) ? raw : raw.substr(0u, nl);
	if (!status_line.empty() && status_line.back() == '\r')
		status_line.remove_suffix(1u);

	const size_t sp1 = status_line.find(' ');
	if (sp1 == std::string_view::npos || status_line.compare(0u, 5u, "HTTP/") != 0) {
		set_err(err, "malformed HTTP status line");
		return -EPROTO;
	}
	size_t code_lo = sp1 + 1u;
	while (code_lo < status_line.size() && status_line[code_lo] == ' ')
		++code_lo;
	size_t code_hi = code_lo;
	while (code_hi < status_line.size() && std::isdigit(static_cast<unsigned char>(status_line[code_hi])))
		++code_hi;
	uint32_t code = 0u;
	if (!parse_u32_strict(std::string(status_line.substr(code_lo, code_hi - code_lo)), code) ||
	    code < 100u || code > 599u) {
		set_err(err, "invalid HTTP status code");
		return -EPROTO;
	}
	out.status = static_cast<int>(code);

	if (nl == std::string_view::npos)
		return 0;
	pos = nl + 1u;
	while (pos < raw.size()) {
		nl = raw.find('\n', pos);
		std::string_view line = (nl == std::string_view::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
		if (!line.empty() && line.back() == '\r')
			line.remove_suffix(1u);
		pos = (nl == std::string_view::npos) ? raw.size() : nl + 1u;

		const size_t colon = line.find(':');
		if (colon == std::string_view::npos)
			continue;
		const std::string key = lower_ascii(trim_ws(line.substr(0u, colon)));
		const std::string val = trim_ws(line.substr(colon + 1u));
		if (key == "content-length") {
			errno = 0;
			char *end = nullptr;
			const unsigned long long cl = std::strtoull(val.c_str(), &end, 10);
			if (errno == 0 && end && *end == '\0' && !val.empty()) {
				out.has_content_length = true;
				out.content_length     = static_cast<size_t>(cl);
			}
		} else if (key == "transfer-encoding") {
			if (lower_ascii(val).find("chunked") != std::string::npos)
				out.chunked = true;
		}
	}
	return 0;
}

int read_headers_poll(int fd,
		      Clock::time_point deadline,
		      const volatile sig_atomic_t *cancel_flag,
		      ParsedHttpHeaders &hdrs,
		      std::string &leftover_body,
		      std::string *err)
{
	std::string raw;
	raw.reserve(1024u);
	char buf[4096];

	while (true) {
		const int pr = poll_fd_until(fd, POLLIN, deadline, cancel_flag, err);
		if (pr != 0)
			return pr;
		const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
				continue;
			set_err(err, std::string("recv() failed reading headers: ") + std::strerror(errno));
			return -errno;
		}
		if (n == 0) {
			set_err(err, "connection closed before HTTP headers completed");
			return -ECONNRESET;
		}
		raw.append(buf, static_cast<size_t>(n));

		const size_t crlf = raw.find("\r\n\r\n");
		const size_t lflf = raw.find("\n\n");
		size_t sep     = std::string::npos;
		size_t sep_len = 0u;
		if (crlf != std::string::npos && (lflf == std::string::npos || crlf <= lflf)) {
			sep     = crlf;
			sep_len = 4u;
		} else if (lflf != std::string::npos) {
			sep     = lflf;
			sep_len = 2u;
		}
		if (sep != std::string::npos) {
			const int hr = parse_http_headers(std::string_view(raw.data(), sep), hdrs, err);
			if (hr != 0)
				return hr;
			leftover_body = raw.substr(sep + sep_len);
			return 0;
		}
		if (raw.size() > kMaxHttpHeaderBytes) {
			set_err(err, "HTTP response headers exceed limit");
			return -EPROTO;
		}
	}
}

class ChunkedDecoder {
public:
	bool done() const { return state_ == State::Done; }

	/* Returns 0 on progress, -EPROTO on malformed framing, or 1 if sink requested stop. */
	int feed(std::string_view chunk,
		 const std::function<bool(std::string_view)> &sink,
		 std::string *err)
	{
		buf_.append(chunk.data(), chunk.size());
		while (state_ != State::Done) {
			if (state_ == State::SizeLine) {
				const size_t nl = buf_.find('\n');
				if (nl == std::string::npos) {
					if (buf_.size() > 1024u) {
						set_err(err, "chunked size line exceeds limit");
						return -EPROTO;
					}
					return 0;
				}
				std::string line = buf_.substr(0u, nl);
				buf_.erase(0u, nl + 1u);
				if (!line.empty() && line.back() == '\r')
					line.pop_back();
				const size_t semi = line.find(';');
				if (semi != std::string::npos)
					line.resize(semi);
				line = trim_ws(line);
				if (line.empty()) {
					set_err(err, "empty chunk size");
					return -EPROTO;
				}
				for (char c : line) {
					if (!std::isxdigit(static_cast<unsigned char>(c))) {
						set_err(err, "invalid hex chunk size");
						return -EPROTO;
					}
				}
				errno = 0;
				char *end = nullptr;
				const unsigned long long sz = std::strtoull(line.c_str(), &end, 16);
				if (errno != 0 || !end || *end != '\0') {
					set_err(err, "chunk size overflow");
					return -EPROTO;
				}
				remaining_ = static_cast<size_t>(sz);
				if (remaining_ == 0u)
					state_ = State::Trailers;
				else
					state_ = State::Data;
			} else if (state_ == State::Data) {
				if (buf_.empty())
					return 0;
				const size_t take = std::min(remaining_, buf_.size());
				const bool keep_going = sink(std::string_view(buf_.data(), take));
				buf_.erase(0u, take);
				remaining_ -= take;
				if (!keep_going) {
					state_ = State::Done;
					return 1;
				}
				if (remaining_ == 0u)
					state_ = State::DataCrLf;
			} else if (state_ == State::DataCrLf) {
				if (buf_.empty())
					return 0;
				if (buf_[0] == '\r') {
					if (buf_.size() < 2u)
						return 0;
					if (buf_[1] != '\n') {
						set_err(err, "malformed chunk CRLF terminator");
						return -EPROTO;
					}
					buf_.erase(0u, 2u);
				} else if (buf_[0] == '\n') {
					buf_.erase(0u, 1u);
				} else {
					set_err(err, "missing chunk terminator");
					return -EPROTO;
				}
				state_ = State::SizeLine;
			} else if (state_ == State::Trailers) {
				const size_t nl = buf_.find('\n');
				if (nl == std::string::npos) {
					if (buf_.size() > kMaxHttpHeaderBytes) {
						set_err(err, "chunked trailers exceed limit");
						return -EPROTO;
					}
					return 0;
				}
				std::string line = buf_.substr(0u, nl);
				buf_.erase(0u, nl + 1u);
				if (!line.empty() && line.back() == '\r')
					line.pop_back();
				if (line.empty()) {
					state_ = State::Done;
					return 0;
				}
			}
		}
		return 0;
	}

private:
	enum class State : uint8_t { SizeLine, Data, DataCrLf, Trailers, Done };
	State       state_     = State::SizeLine;
	size_t      remaining_ = 0u;
	std::string buf_;
};

class SseFrameParser {
public:
	static constexpr size_t kMaxLineBytes = 1024u * 1024u;

	bool done() const { return done_; }
	bool saw_done_marker() const { return saw_done_; }
	bool stopped_by_callback() const { return callback_stopped_; }
	bool overflowed() const { return overflowed_; }

	bool feed(std::string_view bytes,
		  const std::function<bool(std::string_view)> &on_event)
	{
		if (done_ || overflowed_)
			return false;
		if (line_buf_.size() + bytes.size() > kMaxLineBytes) {
			overflowed_ = true;
			return false;
		}
		line_buf_.append(bytes.data(), bytes.size());
		while (!done_) {
			const size_t nl = line_buf_.find('\n');
			if (nl == std::string::npos)
				break;
			std::string line = line_buf_.substr(0u, nl);
			line_buf_.erase(0u, nl + 1u);
			if (!line.empty() && line.back() == '\r')
				line.pop_back();
			if (!process_line(line, on_event))
				return false;
		}
		return !done_;
	}

	void finish(const std::function<bool(std::string_view)> &on_event)
	{
		if (done_ || overflowed_)
			return;
		if (!line_buf_.empty()) {
			if (line_buf_.back() == '\r')
				line_buf_.pop_back();
			(void)process_line(line_buf_, on_event);
			line_buf_.clear();
		}
		if (!done_ && has_data_)
			(void)dispatch_event(on_event);
	}

private:
	bool process_line(const std::string &line,
			  const std::function<bool(std::string_view)> &on_event)
	{
		if (line.empty()) {
			if (has_data_)
				return dispatch_event(on_event);
			return true;
		}
		if (line[0] == ':')
			return true; /* SSE comment */
		constexpr std::string_view kData = "data:";
		if (line.size() >= kData.size() && line.compare(0u, kData.size(), kData) == 0) {
			std::string_view payload(line.data() + kData.size(), line.size() - kData.size());
			if (!payload.empty() && payload[0] == ' ')
				payload.remove_prefix(1u);
			if (event_data_.size() + payload.size() + 1u > kMaxLineBytes) {
				overflowed_ = true;
				return false;
			}
			if (has_data_)
				event_data_.push_back('\n');
			event_data_.append(payload.data(), payload.size());
			has_data_ = true;
		}
		return true;
	}

	bool dispatch_event(const std::function<bool(std::string_view)> &on_event)
	{
		std::string payload = std::move(event_data_);
		event_data_.clear();
		has_data_ = false;
		if (payload == "[DONE]") {
			saw_done_ = true;
			done_     = true;
			return false;
		}
		if (!on_event(payload)) {
			callback_stopped_ = true;
			done_             = true;
			return false;
		}
		return true;
	}

	std::string line_buf_;
	std::string event_data_;
	bool        has_data_         = false;
	bool        done_             = false;
	bool        saw_done_         = false;
	bool        callback_stopped_ = false;
	bool        overflowed_       = false;
};

bool valid_header_token(std::string_view s)
{
	for (unsigned char c : s) {
		if (c == '\r' || c == '\n' || c == '\0')
			return false;
	}
	return true;
}

std::string build_http_request(const char *method,
			       const ParsedUrl &u,
			       const std::string &bearer_token,
			       const char *accept,
			       const std::string *json_body)
{
	std::string req;
	req.reserve(256u + (json_body ? json_body->size() : 0u));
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
	if (json_body != nullptr) {
		req += "\r\nContent-Type: application/json\r\nContent-Length: ";
		req += std::to_string(json_body->size());
	}
	req += "\r\nConnection: close\r\n\r\n";
	if (json_body != nullptr)
		req += *json_body;
	return req;
}

int read_buffered_body(int fd,
		       const ParsedHttpHeaders &hdrs,
		       const std::string &leftover,
		       Clock::time_point deadline,
		       const volatile sig_atomic_t *cancel_flag,
		       size_t max_bytes,
		       std::string &out_body,
		       std::string *err)
{
	out_body.clear();
	if (hdrs.chunked) {
		ChunkedDecoder dec;
		bool overflow = false;
		auto sink = [&](std::string_view piece) -> bool {
			if (out_body.size() + piece.size() > max_bytes) {
				overflow = true;
				return false;
			}
			out_body.append(piece.data(), piece.size());
			return true;
		};
		if (!leftover.empty()) {
			const int cr = dec.feed(leftover, sink, err);
			if (overflow) {
				set_err(err, "HTTP response body exceeds limit");
				return -EOVERFLOW;
			}
			if (cr < 0)
				return cr;
			if (dec.done())
				return 0;
		}
		char buf[8192];
		while (!dec.done()) {
			const int pr = poll_fd_until(fd, POLLIN, deadline, cancel_flag, err);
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
			const int cr = dec.feed(std::string_view(buf, static_cast<size_t>(n)), sink, err);
			if (overflow) {
				set_err(err, "HTTP response body exceeds limit");
				return -EOVERFLOW;
			}
			if (cr < 0)
				return cr;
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
			const int pr = poll_fd_until(fd, POLLIN, deadline, cancel_flag, err);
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
		const int pr = poll_fd_until(fd, POLLIN, deadline, cancel_flag, err);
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

int http_roundtrip_buffered(const char *method,
			    const std::string &url,
			    const std::string *json_body,
			    const HttpRequestOptions &opts,
			    HttpResponse &out,
			    std::string *err)
{
	out = HttpResponse{};
	if (!valid_header_token(opts.bearer_token)) {
		set_err(err, "bearer token contains CR/LF characters");
		return -EINVAL;
	}
	ParsedUrl u;
	int rc = parse_http_url(url, u, err);
	if (rc != 0)
		return rc;

	const int timeout_ms = (opts.timeout_ms > 0) ? opts.timeout_ms : 30000;
	const Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);

	ScopedFd sock;
	rc = connect_tcp(u, deadline, opts.cancel_flag, sock.fd, err);
	if (rc != 0)
		return rc;

	const std::string req = build_http_request(method, u, opts.bearer_token, "application/json", json_body);
	rc = send_all(sock.fd, req, deadline, opts.cancel_flag, err);
	if (rc != 0)
		return rc;

	ParsedHttpHeaders hdrs;
	std::string leftover;
	rc = read_headers_poll(sock.fd, deadline, opts.cancel_flag, hdrs, leftover, err);
	if (rc != 0)
		return rc;

	out.status = hdrs.status;
	return read_buffered_body(sock.fd, hdrs, leftover, deadline, opts.cancel_flag,
				  kMaxHttpBodyBytes, out.body, err);
}

int pick_ephemeral_loopback_port(uint16_t &out_port, std::string *err)
{
	ScopedFd s;
	s.fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (s.fd < 0) {
		set_err(err, std::string("socket() failed: ") + std::strerror(errno));
		return -errno;
	}
	int one = 1;
	(void)::setsockopt(s.fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

	struct sockaddr_in addr{};
	addr.sin_family      = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port        = htons(0);
	if (::bind(s.fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
		set_err(err, std::string("bind(127.0.0.1:0) failed: ") + std::strerror(errno));
		return -errno;
	}
	socklen_t len = sizeof(addr);
	if (::getsockname(s.fd, reinterpret_cast<struct sockaddr *>(&addr), &len) != 0) {
		set_err(err, std::string("getsockname() failed: ") + std::strerror(errno));
		return -errno;
	}
	out_port = ntohs(addr.sin_port);
	return 0;
}

} /* namespace */

int http_get(const std::string &url,
	     const HttpRequestOptions &opts,
	     HttpResponse &out,
	     std::string *err)
{
	return http_roundtrip_buffered("GET", url, nullptr, opts, out, err);
}

int http_post_json(const std::string &url,
		   const std::string &json_body,
		   const HttpRequestOptions &opts,
		   HttpResponse &out,
		   std::string *err)
{
	return http_roundtrip_buffered("POST", url, &json_body, opts, out, err);
}

int http_post_sse(const std::string &url,
		  const std::string &json_body,
		  const HttpRequestOptions &opts,
		  int &out_status,
		  const std::function<bool(std::string_view event_data)> &on_event,
		  std::string *err)
{
	out_status = 0;
	if (!on_event) {
		set_err(err, "SSE callback is required");
		return -EINVAL;
	}
	if (!valid_header_token(opts.bearer_token)) {
		set_err(err, "bearer token contains CR/LF characters");
		return -EINVAL;
	}
	ParsedUrl u;
	int rc = parse_http_url(url, u, err);
	if (rc != 0)
		return rc;

	const int timeout_ms = (opts.timeout_ms > 0) ? opts.timeout_ms : 300000;
	const Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);

	ScopedFd sock;
	rc = connect_tcp(u, deadline, opts.cancel_flag, sock.fd, err);
	if (rc != 0)
		return rc;

	const std::string req = build_http_request("POST", u, opts.bearer_token, "text/event-stream", &json_body);
	rc = send_all(sock.fd, req, deadline, opts.cancel_flag, err);
	if (rc != 0)
		return rc;

	ParsedHttpHeaders hdrs;
	std::string leftover;
	rc = read_headers_poll(sock.fd, deadline, opts.cancel_flag, hdrs, leftover, err);
	if (rc != 0)
		return rc;

	out_status = hdrs.status;
	if (hdrs.status < 200 || hdrs.status >= 300) {
		const size_t cap = hdrs.has_content_length
					   ? std::min<size_t>(4096u, hdrs.content_length)
					   : 4096u;
		std::string err_body = leftover.substr(0u, cap);
		if (err_body.size() < cap) {
			const auto err_deadline = std::min(deadline, Clock::now() + std::chrono::milliseconds(1000));
			char ebuf[1024];
			while (err_body.size() < cap) {
				std::string ignore;
				if (poll_fd_until(sock.fd, POLLIN, err_deadline, opts.cancel_flag, &ignore) != 0)
					break;
				const ssize_t n = ::recv(sock.fd, ebuf, std::min(sizeof(ebuf), cap - err_body.size()), 0);
				if (n <= 0)
					break;
				err_body.append(ebuf, static_cast<size_t>(n));
			}
		}
		std::string msg = "HTTP " + std::to_string(hdrs.status);
		const std::string trimmed = trim_ws(err_body);
		if (!trimmed.empty())
			msg += ": " + trimmed.substr(0u, 256u);
		set_err(err, msg);
		return -EIO;
	}

	SseFrameParser sse;
	ChunkedDecoder chunked;
	size_t content_read = 0u;

	auto feed_payload = [&](std::string_view raw_bytes) -> int {
		if (hdrs.chunked) {
			const int cr = chunked.feed(
				raw_bytes,
				[&](std::string_view decoded) -> bool {
					return sse.feed(decoded, on_event);
				},
				err);
			if (sse.overflowed()) {
				set_err(err, "SSE event line exceeds 1 MiB limit");
				return -EPROTO;
			}
			if (cr < 0)
				return cr;
			return (cr > 0 || sse.done() || chunked.done()) ? 1 : 0;
		}
		std::string_view slice = raw_bytes;
		if (hdrs.has_content_length) {
			const size_t rem = (content_read < hdrs.content_length)
						   ? (hdrs.content_length - content_read)
						   : 0u;
			if (slice.size() > rem)
				slice = slice.substr(0u, rem);
			content_read += slice.size();
		}
		if (!slice.empty())
			(void)sse.feed(slice, on_event);
		if (sse.overflowed()) {
			set_err(err, "SSE event line exceeds 1 MiB limit");
			return -EPROTO;
		}
		if (sse.done())
			return 1;
		if (hdrs.has_content_length && content_read >= hdrs.content_length)
			return 1;
		return 0;
	};

	bool stream_complete = false;
	if (!leftover.empty()) {
		const int fr = feed_payload(leftover);
		if (fr < 0)
			return fr;
		if (fr > 0)
			stream_complete = true;
	}

	char buf[8192];
	while (!stream_complete && !sse.done()) {
		const int pr = poll_fd_until(sock.fd, POLLIN, deadline, opts.cancel_flag, err);
		if (pr != 0)
			return pr;
		const ssize_t n = ::recv(sock.fd, buf, sizeof(buf), 0);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
				continue;
			set_err(err, std::string("recv() failed during SSE stream: ") + std::strerror(errno));
			return -errno;
		}
		if (n == 0)
			break;
		const int fr = feed_payload(std::string_view(buf, static_cast<size_t>(n)));
		if (fr < 0)
			return fr;
		if (fr > 0) {
			stream_complete = true;
			break;
		}
	}

	sse.finish(on_event);
	if (sse.overflowed()) {
		set_err(err, "SSE event line exceeds 1 MiB limit");
		return -EPROTO;
	}
	if (sse.stopped_by_callback() || sse.saw_done_marker())
		return 0;
	if (hdrs.chunked && !chunked.done()) {
		set_err(err, "SSE stream closed before chunked terminator");
		return -ECONNRESET;
	}
	if (hdrs.has_content_length && content_read < hdrs.content_length) {
		set_err(err, "SSE stream closed before Content-Length satisfied");
		return -ECONNRESET;
	}
	set_err(err, "SSE stream ended without [DONE] marker");
	return -ECONNRESET;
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

	const std::string bin = cfg.server_bin_override.empty()
					? find_libexec_binary(paths, "cinder-serve")
					: cfg.server_bin_override;
	if (::access(bin.c_str(), X_OK) != 0) {
		set_err(err, "cinder-serve executable not found or not executable: " + bin);
		return -ENOENT;
	}

	uint16_t chosen_port = 0u;
	int rc = pick_ephemeral_loopback_port(chosen_port, err);
	if (rc != 0)
		return rc;

	char log_tmpl[] = "/tmp/cinder-serve-bench-XXXXXX";
	const int log_fd = ::mkstemp(log_tmpl);
	if (log_fd < 0) {
		set_err(err, std::string("mkstemp() failed: ") + std::strerror(errno));
		return -errno;
	}
	log_path_ = log_tmpl;

	std::vector<std::string> argv_strs;
	argv_strs.push_back(bin);
	if (!cfg.model_path.empty()) {
		argv_strs.push_back("--model");
		argv_strs.push_back(cfg.model_path);
	}
	argv_strs.push_back("--host");
	argv_strs.push_back("127.0.0.1");
	argv_strs.push_back("--port");
	argv_strs.push_back(std::to_string(chosen_port));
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

	const pid_t child = ::fork();
	if (child < 0) {
		const int e = errno;
		::close(log_fd);
		::unlink(log_path_.c_str());
		log_path_.clear();
		set_err(err, std::string("fork() failed: ") + std::strerror(e));
		return -e;
	}

	if (child == 0) {
		if (cfg.isolate_process_group)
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

		::execve(bin.c_str(), cargv.data(), cenvp.data());
		static constexpr char kFail[] = "cinder: execve failed\n";
		(void)::write(STDERR_FILENO, kFail, sizeof(kFail) - 1u);
		::_exit(127);
	}

	::close(log_fd);
	if (cfg.isolate_process_group)
		(void)::setpgid(child, child);
	pid_  = child;
	port_ = chosen_port;

	const uint32_t timeout_sec = (cfg.startup_timeout_sec > 0u) ? cfg.startup_timeout_sec : 120u;
	const auto deadline = Clock::now() + std::chrono::seconds(timeout_sec);
	const std::string health_url = base_url() + "/health";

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

		HttpRequestOptions hopts;
		hopts.timeout_ms  = 1000;
		hopts.cancel_flag = cfg.cancel_flag;
		HttpResponse resp;
		std::string herr;
		if (http_get(health_url, hopts, resp, &herr) == 0 && resp.status == 200)
			return 0;

		if (Clock::now() >= deadline) {
			const std::string tail = trim_ws(read_log_tail());
			std::string msg = "cinder-serve did not become ready within " + std::to_string(timeout_sec) + "s";
			if (!tail.empty())
				msg += "\n" + tail;
			stop();
			set_err(err, msg);
			return -ETIMEDOUT;
		}
		::usleep(100000);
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
