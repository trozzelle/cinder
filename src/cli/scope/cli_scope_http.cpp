/*
 * Cinder CLI: cli/scope/cli_scope_http.cpp
 *
 * Loopback / AF_UNIX URL parsing, non-blocking HTTP/1.1 client,
 * SIGINT/SIGTERM cancellation guard, and atomic scope state file helpers.
 */
#include "cli/cinder_scope.h"
#include "cli/scope/internal/cli_scope_internal.h"
#include "base/http_transport.h"
#include "base/json.h"
#include "base/net_socket.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace cinder::cli
{

namespace scope_detail
{

volatile sig_atomic_t g_scope_signal = 0;

namespace
{

void scope_signal_handler(int sig)
{
	g_scope_signal = sig;
}

} /* namespace */

ScopeSignalGuard::ScopeSignalGuard()
{
	g_scope_signal = 0;
	struct sigaction sa{};
	sa.sa_handler = scope_signal_handler;
	sigemptyset(&sa.sa_mask);
	sa.sa_flags = 0;
	if (::sigaction(SIGINT, &sa, &old_int_) == 0)
		has_int_ = true;
	if (::sigaction(SIGTERM, &sa, &old_term_) == 0)
		has_term_ = true;
}

ScopeSignalGuard::~ScopeSignalGuard()
{
	if (has_int_)
		::sigaction(SIGINT, &old_int_, nullptr);
	if (has_term_)
		::sigaction(SIGTERM, &old_term_, nullptr);
	g_scope_signal = 0;
}

bool is_loopback_host(const std::string &host)
{
	return host == "127.0.0.1" || host == "localhost" || host == "::1";
}

bool is_unix_host(const std::string &host)
{
	return host.rfind(kUnixHostPrefix, 0u) == 0u;
}

bool is_unix_base_url(const std::string &url)
{
	return url.rfind(kUnixHostPrefix, 0u) == 0u || url.rfind("http+unix://", 0u) == 0u;
}

bool parse_port_str(const std::string &s, uint16_t &out_port)
{
	if (s.empty())
		return false;
	unsigned long v = 0;
	for (char c : s) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
		v = v * 10u + static_cast<unsigned long>(c - '0');
		if (v > 65535u)
			return false;
	}
	if (v == 0u)
		return false;
	out_port = static_cast<uint16_t>(v);
	return true;
}

bool parse_u32(const std::string &s, uint32_t &out_val)
{
	if (s.empty())
		return false;
	uint64_t v = 0u;
	for (char c : s) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
		v = v * 10u + static_cast<uint64_t>(c - '0');
		if (v > 0xffffffffu)
			return false;
	}
	out_val = static_cast<uint32_t>(v);
	return true;
}

std::string url_encode(const std::string &s)
{
	static const char hex[] = "0123456789ABCDEF";
	std::string out;
	out.reserve(s.size());
	for (unsigned char c : s) {
		if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
		    c == '-' || c == '_' || c == '.' || c == '~') {
			out.push_back(static_cast<char>(c));
		} else {
			out.push_back('%');
			out.push_back(hex[(c >> 4u) & 0xfu]);
			out.push_back(hex[c & 0xfu]);
		}
	}
	return out;
}

std::string scope_state_dir()
{
	if (const char *env = std::getenv("CINDER_SCOPE_DIR"); env && env[0] != '\0')
		return std::string(env);
	const char *home = std::getenv("HOME");
	std::string base = (home && home[0] != '\0') ? std::string(home) : "/tmp";
	return base + "/.cache/cinder/scope";
}

std::string serving_json_path()
{
	return scope_state_dir() + "/serving.json";
}

int mkdir_p(const std::string &dir)
{
	if (dir.empty())
		return -EINVAL;
	std::string cur;
	if (dir[0] == '/')
		cur = "/";
	size_t i = (dir[0] == '/') ? 1u : 0u;
	while (i <= dir.size()) {
		size_t slash = dir.find('/', i);
		std::string part =
			(slash == std::string::npos) ? dir.substr(i) : dir.substr(i, slash - i);
		if (!part.empty()) {
			if (!cur.empty() && cur.back() != '/')
				cur.push_back('/');
			cur += part;
			if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST)
				return -errno;
		}
		if (slash == std::string::npos)
			break;
		i = slash + 1u;
	}
	return 0;
}

int write_file_atomic(const std::string &path, const std::string &content)
{
	size_t slash = path.rfind('/');
	if (slash != std::string::npos) {
		int rc = mkdir_p(path.substr(0, slash));
		if (rc != 0)
			return rc;
	}
	std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
	int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	if (fd < 0)
		return -errno;
	size_t off = 0u;
	while (off < content.size()) {
		ssize_t n = ::write(fd, content.data() + off, content.size() - off);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			int e = errno;
			::close(fd);
			::unlink(tmp.c_str());
			return -e;
		}
		off += static_cast<size_t>(n);
	}
	if (::close(fd) != 0) {
		int e = errno;
		::unlink(tmp.c_str());
		return -e;
	}
	if (::rename(tmp.c_str(), path.c_str()) != 0) {
		int e = errno;
		::unlink(tmp.c_str());
		return -e;
	}
	return 0;
}

bool read_file_str(const std::string &path, std::string &out)
{
	int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return false;
	out.clear();
	char buf[4096];
	for (;;) {
		ssize_t n = ::read(fd, buf, sizeof(buf));
		if (n < 0) {
			if (errno == EINTR)
				continue;
			::close(fd);
			return false;
		}
		if (n == 0)
			break;
		out.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return true;
}

void interruptible_sleep_ms(int ms)
{
	if (ms <= 0)
		return;
	struct timespec ts{};
	ts.tv_sec = ms / 1000;
	ts.tv_nsec = static_cast<long>(ms % 1000) * 1000000L;
	::nanosleep(&ts, nullptr);
}

std::string extract_error_detail(const std::string &body, int http_status)
{
	cinder::JsonValue j;
	if (!body.empty() && cinder::json_parse(body, j) == 0 && j.is_object()) {
		if (const cinder::JsonValue *d = j.find("detail");
		    d && d->is_string() && !d->as_string().empty())
			return d->as_string();
		if (const cinder::JsonValue *e = j.find("error");
		    e && e->is_string() && !e->as_string().empty())
			return e->as_string();
	}
	return "HTTP " + std::to_string(http_status);
}

int http_request_loopback(const std::string &method, const std::string &host, uint16_t port,
                          const std::string &path, const std::string &content_type,
                          const std::string &req_body, int timeout_ms, int &out_status,
                          std::string &out_body, std::string *err, bool respect_signal)
{
	out_status = 0;
	out_body.clear();
	const volatile sig_atomic_t *cancel_flag = respect_signal ? &g_scope_signal : nullptr;

	const bool unix_target = is_unix_host(host);
	if (!unix_target && !is_loopback_host(host)) {
		set_err(err, "refusing non-loopback host: " + host);
		return -EINVAL;
	}
	if (path.empty() || path[0] != '/' || path.find_first_of(" \t\r\n") != std::string::npos) {
		set_err(err, "invalid HTTP request path");
		return -EINVAL;
	}

	cinder::HttpEndpoint ep;
	std::string host_hdr;
	if (unix_target) {
		ep.is_unix = true;
		ep.unix_path = host.substr(std::strlen(kUnixHostPrefix));
		ep.host_header = "localhost";
		host_hdr = ep.host_header;
	} else {
		const std::string port_str = std::to_string(port);
		ep.host = host;
		ep.port_str = port_str;
		host_hdr = ((host.find(':') != std::string::npos) ? ("[" + host + "]") : host) +
		           ":" + port_str;
		ep.host_header = host_hdr;
	}

	std::string connect_err;
	const int fd = cinder::connect_http_endpoint(ep, timeout_ms, nullptr, &connect_err);
	if (fd < 0) {
		set_err(err, "connect failed: " + connect_err);
		return fd;
	}
#ifdef SO_NOSIGPIPE
	{
		int one = 1;
		::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
	}
#endif
	{
		const int flags = ::fcntl(fd, F_GETFL, 0);
		if (flags >= 0)
			::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
	}

	std::string req = method + " " + path + " HTTP/1.1\r\nHost: " + host_hdr + "\r\n";
	if (!content_type.empty()) {
		req += "Content-Type: " + content_type + "\r\n";
		req += "Content-Length: " + std::to_string(req_body.size()) + "\r\n";
	}
	req += "Connection: close\r\n\r\n";
	req += req_body;

	const auto deadline =
		std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	auto remaining = [&]() -> int {
		if (timeout_ms < 0)
			return -1;
		return static_cast<int>(
			std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::milliseconds>(
						     deadline - std::chrono::steady_clock::now())
		                                     .count()));
	};

	if (!http::send_all_fd(fd, req.data(), req.size(), remaining(), cancel_flag)) {
		::close(fd);
		if (cancel_flag && *cancel_flag != 0) {
			set_err(err, "interrupted");
			return -EINTR;
		}
		if (timeout_ms >= 0 && remaining() <= 0) {
			set_err(err, "send timeout/error");
			return -ETIMEDOUT;
		}
		set_err(err, "send failed");
		return -EIO;
	}

	std::string io_buf;
	http::HttpResponseHead hdrs;
	const int hrc =
		http::read_http_response_head(fd, io_buf, hdrs, remaining(), cancel_flag, err);
	if (hrc != 0) {
		::close(fd);
		return (hrc == -ECANCELED) ? -EINTR : hrc;
	}
	out_status = hdrs.status_code;

	static constexpr size_t kMaxHttpResponseBytes = 16u * 1024u * 1024u;
	http::IncrementalChunkDecoder dec;
	if (hdrs.chunked) {
		if (!io_buf.empty()) {
			const auto st = dec.feed(io_buf, out_body, kMaxHttpResponseBytes, err);
			io_buf.clear();
			if (st == http::IncrementalChunkDecoder::Status::Error) {
				::close(fd);
				return -EPROTO;
			}
			if (st == http::IncrementalChunkDecoder::Status::Done) {
				::close(fd);
				return 0;
			}
		}
	} else {
		if (hdrs.has_content_length && hdrs.content_length > kMaxHttpResponseBytes) {
			::close(fd);
			set_err(err, "HTTP response exceeded 16 MiB limit");
			return -EMSGSIZE;
		}
		if (io_buf.size() > kMaxHttpResponseBytes) {
			::close(fd);
			set_err(err, "HTTP response exceeded 16 MiB limit");
			return -EMSGSIZE;
		}
		if (hdrs.has_content_length && io_buf.size() >= hdrs.content_length) {
			out_body = io_buf.substr(0u, hdrs.content_length);
			::close(fd);
			return 0;
		}
		out_body = std::move(io_buf);
	}

	char buf[4096];
	for (;;) {
		if (hdrs.chunked && dec.finished())
			break;
		if (!hdrs.chunked && hdrs.has_content_length &&
		    out_body.size() >= hdrs.content_length)
			break;
		if (cancel_flag && *cancel_flag != 0) {
			::close(fd);
			set_err(err, "interrupted");
			return -EINTR;
		}
		const int rem = remaining();
		if (timeout_ms >= 0 && rem <= 0) {
			::close(fd);
			set_err(err, "recv timeout");
			return -ETIMEDOUT;
		}
		struct pollfd pfd{};
		pfd.fd = fd;
		pfd.events = POLLIN;
		const int wait_ms = (rem < 0) ? 50 : std::min(rem, 50);
		int pr = ::poll(&pfd, 1, wait_ms);
		if (pr < 0) {
			if (errno == EINTR) {
				if (cancel_flag && *cancel_flag != 0) {
					::close(fd);
					set_err(err, "interrupted");
					return -EINTR;
				}
				continue;
			}
			int e = errno;
			::close(fd);
			set_err(err, std::string("poll failed: ") + std::strerror(e));
			return -e;
		}
		if (pr == 0)
			continue;
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n < 0) {
			if (errno == EINTR) {
				if (cancel_flag && *cancel_flag != 0) {
					::close(fd);
					set_err(err, "interrupted");
					return -EINTR;
				}
				continue;
			}
			if (errno == EAGAIN)
				continue;
			int e = errno;
			::close(fd);
			set_err(err, std::string("recv failed: ") + std::strerror(e));
			return -e;
		}
		if (n == 0)
			break;
		if (hdrs.chunked) {
			const auto st = dec.feed(std::string_view(buf, static_cast<size_t>(n)),
			                         out_body, kMaxHttpResponseBytes, err);
			if (st == http::IncrementalChunkDecoder::Status::Error) {
				::close(fd);
				return -EPROTO;
			}
		} else {
			size_t take = static_cast<size_t>(n);
			if (hdrs.has_content_length)
				take = std::min(take, hdrs.content_length - out_body.size());
			if (out_body.size() + take > kMaxHttpResponseBytes) {
				::close(fd);
				set_err(err, "HTTP response exceeded 16 MiB limit");
				return -EMSGSIZE;
			}
			out_body.append(buf, take);
		}
	}
	::close(fd);
	if (hdrs.chunked && !dec.finished()) {
		set_err(err, "malformed chunked HTTP body");
		return -EPROTO;
	}
	return 0;
}

} /* namespace scope_detail */

int parse_base_url(const std::string &raw_url, ParsedLoopbackUrl &out, std::string &err)
{
	using namespace scope_detail;
	out = ParsedLoopbackUrl{};
	err.clear();

	std::string url = raw_url;
	if (url.empty()) {
		const char *env = std::getenv("CINDER_URL");
		if (env && env[0] != '\0')
			url = env;
		else
			url = "http://127.0.0.1:18080";
	}

	if (is_unix_base_url(url)) {
		/* Scope addresses absolute API paths, so any request path in the URL is dropped. */
		std::string normalized;
		std::string nerr;
		cinder::HttpEndpoint ep;
		if (cinder::normalize_http_base_url(url, normalized, &nerr) != 0 ||
		    cinder::parse_http_endpoint(normalized, ep, &nerr) != 0) {
			err = "invalid unix socket URL: " + url + " (" + nerr + ")";
			return -EINVAL;
		}
		if (cinder::normalize_http_base_url(std::string(kUnixHostPrefix) + ep.unix_path,
		                                    out.base_url, &nerr) != 0) {
			err = "invalid unix socket URL: " + url + " (" + nerr + ")";
			return -EINVAL;
		}
		out.host = std::string(kUnixHostPrefix) + ep.unix_path;
		out.port = 0u;
		return 0;
	}

	while (!url.empty() && url.back() == '/')
		url.pop_back();

	const std::string scheme = "http://";
	if (url.rfind(scheme, 0u) != 0u) {
		err = "only http:// loopback, http+unix:// or unix: URLs are supported: " + url;
		return -EINVAL;
	}

	std::string rest = url.substr(scheme.size());
	size_t slash = rest.find('/');
	if (slash != std::string::npos)
		rest = rest.substr(0, slash);

	std::string host;
	uint16_t port = 18080u;
	if (!rest.empty() && rest[0] == '[') {
		size_t close = rest.find(']');
		if (close == std::string::npos) {
			err = "malformed IPv6 host in URL: " + url;
			return -EINVAL;
		}
		host = rest.substr(1u, close - 1u);
		if (close + 1u < rest.size()) {
			if (rest[close + 1u] != ':') {
				err = "malformed port in URL: " + url;
				return -EINVAL;
			}
			if (!parse_port_str(rest.substr(close + 2u), port)) {
				err = "invalid port in URL: " + url;
				return -EINVAL;
			}
		}
	} else {
		size_t colon = rest.rfind(':');
		if (colon != std::string::npos) {
			host = rest.substr(0, colon);
			if (!parse_port_str(rest.substr(colon + 1u), port)) {
				err = "invalid port in URL: " + url;
				return -EINVAL;
			}
		} else {
			host = rest;
		}
	}

	if (!is_loopback_host(host)) {
		err = "scope URL must be loopback (127.0.0.1, localhost, or ::1): " + host;
		return -EINVAL;
	}

	out.host = host;
	out.port = port;
	if (host == "::1")
		out.base_url = "http://[::1]:" + std::to_string(port);
	else
		out.base_url = "http://" + host + ":" + std::to_string(port);
	return 0;
}

int http_get_loopback(const std::string &host, uint16_t port, const std::string &path,
                      int timeout_ms, int &out_status, std::string &out_body, std::string *err)
{
	return scope_detail::http_request_loopback("GET", host, port, path, "", "", timeout_ms,
	                                           out_status, out_body, err);
}

int http_post_loopback(const std::string &host, uint16_t port, const std::string &path,
                       const std::string &json_body, int timeout_ms, int &status_out,
                       std::string &body_out, std::string *err)
{
	return scope_detail::http_request_loopback("POST", host, port, path, "application/json",
	                                           json_body, timeout_ms, status_out, body_out,
	                                           err);
}

} /* namespace cinder::cli */
