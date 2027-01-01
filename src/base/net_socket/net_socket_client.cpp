/*
 * Cinder: base/net_socket/net_socket_client.cpp
 *
 * HTTP client URL parsing/normalization, loopback checks, and non-blocking
 * connect helpers.
 */

#include "base/net_socket.h"

#include "base/net_socket/internal/net_socket_internal.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstring>
#include <netdb.h>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <utility>

namespace cinder
{

namespace
{

constexpr int kConnectPollSliceMs = 50;

/* ---- percent coding ---- */

int hex_val(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return c - 'a' + 10;
	if (c >= 'A' && c <= 'F')
		return c - 'A' + 10;
	return -1;
}

std::string percent_encode(std::string_view s)
{
	static const char kHex[] = "0123456789ABCDEF";
	std::string out;
	out.reserve(s.size() * 3u);
	for (char ch : s) {
		const unsigned char c = static_cast<unsigned char>(ch);
		const bool unreserved = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
		                        (c >= '0' && c <= '9') || c == '-' || c == '.' ||
		                        c == '_' || c == '~';
		if (unreserved) {
			out.push_back(ch);
		} else {
			out.push_back('%');
			out.push_back(kHex[c >> 4]);
			out.push_back(kHex[c & 0x0f]);
		}
	}
	return out;
}

/* Decodes %XX sequences. Rejects malformed escapes and decoded NUL/control bytes. */
bool percent_decode(std::string_view s, std::string &out, std::string *err)
{
	out.clear();
	out.reserve(s.size());
	for (size_t i = 0; i < s.size(); ++i) {
		unsigned char c = static_cast<unsigned char>(s[i]);
		if (c == '%') {
			if (i + 2 >= s.size()) {
				net_detail::set_err(err, "malformed percent escape in socket path");
				return false;
			}
			const int hi = hex_val(s[i + 1]);
			const int lo = hex_val(s[i + 2]);
			if (hi < 0 || lo < 0) {
				net_detail::set_err(err, "malformed percent escape in socket path");
				return false;
			}
			c = static_cast<unsigned char>((hi << 4) | lo);
			i += 2;
		}
		if (c < 0x20u || c == 0x7fu) {
			net_detail::set_err(err, "control character in socket path");
			return false;
		}
		out.push_back(static_cast<char>(c));
	}
	return true;
}

/* ---- connect helpers ---- */

using Clock = std::chrono::steady_clock;

struct Deadline {
	bool infinite = true;
	Clock::time_point at;
};

Deadline make_deadline(int timeout_ms)
{
	Deadline d;
	if (timeout_ms >= 0) {
		d.infinite = false;
		d.at = Clock::now() + std::chrono::milliseconds(timeout_ms);
	}
	return d;
}

/* Returns the next poll slice in ms, 0 if the deadline passed, or -ECANCELED. */
int next_slice_ms(const Deadline &d, const volatile sig_atomic_t *cancel)
{
	if (cancel && *cancel)
		return -ECANCELED;
	int slice = kConnectPollSliceMs;
	if (!d.infinite) {
		const auto left =
			std::chrono::duration_cast<std::chrono::milliseconds>(d.at - Clock::now())
				.count();
		if (left <= 0)
			return 0;
		slice = static_cast<int>(std::min<long long>(slice, left));
	}
	return slice;
}

/* Waits for an in-progress non-blocking connect to finish. */
int wait_connected(int fd, const Deadline &d, const volatile sig_atomic_t *cancel)
{
	for (;;) {
		const int slice = next_slice_ms(d, cancel);
		if (slice < 0)
			return slice;
		if (slice == 0)
			return -ETIMEDOUT;
		pollfd p{};
		p.fd = fd;
		p.events = POLLOUT;
		const int pr = ::poll(&p, 1, slice);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (pr == 0)
			continue;
		int so_err = 0;
		socklen_t len = sizeof(so_err);
		if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &len) < 0)
			return -errno;
		return so_err != 0 ? -so_err : 0;
	}
}

/* Connects one address. Returns a blocking, close-on-exec fd or a negated errno. */
int connect_one(int family, int socktype, int protocol, const sockaddr *sa, socklen_t salen,
                const Deadline &d, const volatile sig_atomic_t *cancel)
{
	const int fd = ::socket(family, socktype, protocol);
	if (fd < 0)
		return -errno;
	int rc = net_detail::set_cloexec(fd);
	if (rc == 0)
		rc = net_detail::set_nonblocking(fd, true);
	if (rc < 0) {
		::close(fd);
		return rc;
	}
	for (;;) {
		if (::connect(fd, sa, salen) == 0) {
			rc = 0;
			break;
		}
		const int e = errno;
		if (e == EINPROGRESS || e == EINTR) {
			rc = wait_connected(fd, d, cancel);
			break;
		}
		if (e == EAGAIN) {
			/* AF_UNIX listen backlog full: retry until the deadline. */
			const int slice = next_slice_ms(d, cancel);
			if (slice < 0 || slice == 0) {
				rc = slice < 0 ? slice : -ETIMEDOUT;
				break;
			}
			::poll(nullptr, 0, std::min(slice, 10));
			continue;
		}
		rc = -e;
		break;
	}
	if (rc == 0)
		rc = net_detail::set_nonblocking(fd, false);
	if (rc < 0) {
		::close(fd);
		return rc;
	}
	return fd;
}

} /* namespace */

int parse_http_endpoint(std::string_view url, HttpEndpoint &out, std::string *err)
{
	out = HttpEndpoint{};
	if (net_detail::has_ctl_or_space(url)) {
		net_detail::set_err(err, "URL contains whitespace or control characters");
		return -EINVAL;
	}

	if (url.substr(0, 5) == "unix:") {
		const std::string path(url.substr(5));
		if (!net_detail::validate_unix_path_len(path, err))
			return -EINVAL;
		out.is_unix = true;
		out.unix_path = path;
		out.host_header = "localhost";
		out.path = "/";
		return 0;
	}

	constexpr std::string_view kUnixScheme = "http+unix://";
	constexpr std::string_view kTcpScheme = "http://";
	const bool is_unix = net_detail::istarts_with(url, kUnixScheme);
	if (!is_unix && !net_detail::istarts_with(url, kTcpScheme)) {
		net_detail::set_err(
			err, "unsupported URL scheme (expected http://, http+unix:// or unix:)");
		return -EINVAL;
	}
	std::string_view rest = url.substr(is_unix ? kUnixScheme.size() : kTcpScheme.size());
	if (const size_t frag = rest.find('#'); frag != std::string_view::npos)
		rest = rest.substr(0, frag);

	/* Authority ends at the first '/' or '?'; a bare query gets the path "/". */
	const size_t auth_end = rest.find_first_of("/?");
	const std::string_view authority = rest.substr(0, auth_end);
	std::string request_path = "/";
	if (auth_end != std::string_view::npos) {
		request_path = std::string(rest.substr(auth_end));
		if (request_path.front() == '?')
			request_path.insert(request_path.begin(), '/');
	}

	if (is_unix) {
		std::string path;
		if (!percent_decode(authority, path, err))
			return -EINVAL;
		if (!net_detail::validate_unix_path_len(path, err))
			return -EINVAL;
		out.is_unix = true;
		out.unix_path = std::move(path);
		out.host_header = "localhost";
		out.path = std::move(request_path);
		return 0;
	}

	if (authority.find('@') != std::string_view::npos) {
		net_detail::set_err(err, "userinfo is not supported in URL");
		return -EINVAL;
	}
	std::string_view host_part = authority;
	std::string_view port_part;
	bool bracketed = false;
	if (!authority.empty() && authority.front() == '[') {
		const size_t close = authority.find(']');
		if (close == std::string_view::npos) {
			net_detail::set_err(err, "unterminated IPv6 literal in URL");
			return -EINVAL;
		}
		bracketed = true;
		host_part = authority.substr(1, close - 1u);
		const std::string_view tail = authority.substr(close + 1u);
		if (!tail.empty()) {
			if (tail.front() != ':') {
				net_detail::set_err(err,
				                    "unexpected text after IPv6 literal in URL");
				return -EINVAL;
			}
			port_part = tail.substr(1);
			if (port_part.empty()) {
				net_detail::set_err(err, "empty port in URL");
				return -EINVAL;
			}
		}
	} else if (const size_t colon = authority.find(':'); colon != std::string_view::npos) {
		host_part = authority.substr(0, colon);
		port_part = authority.substr(colon + 1u);
		if (port_part.empty()) {
			net_detail::set_err(err, "empty port in URL");
			return -EINVAL;
		}
	}
	if (host_part.empty()) {
		net_detail::set_err(err, "empty host in URL");
		return -EINVAL;
	}
	for (char ch : host_part) {
		const unsigned char c = static_cast<unsigned char>(ch);
		const bool alnum =
			(c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
		const bool ok = bracketed ? (hex_val(ch) >= 0 || c == ':' || c == '.')
		                          : (alnum || c == '.' || c == '-' || c == '_');
		if (!ok) {
			net_detail::set_err(err, "invalid character in URL host");
			return -EINVAL;
		}
	}

	std::string port_str = "80";
	bool explicit_port = false;
	if (!port_part.empty()) {
		unsigned long value = 0;
		for (char ch : port_part) {
			if (ch < '0' || ch > '9') {
				net_detail::set_err(err, "invalid port in URL");
				return -EINVAL;
			}
			value = value * 10ul + static_cast<unsigned long>(ch - '0');
			if (value > 65535ul) {
				net_detail::set_err(err, "port out of range in URL");
				return -EINVAL;
			}
		}
		if (value == 0ul) {
			net_detail::set_err(err, "port out of range in URL");
			return -EINVAL;
		}
		port_str = std::to_string(value);
		explicit_port = true;
	}

	out.host = std::string(host_part);
	out.port_str = port_str;
	out.host_header = bracketed ? "[" + out.host + "]" : out.host;
	if (explicit_port)
		out.host_header += ":" + port_str;
	out.path = std::move(request_path);
	return 0;
}

int normalize_http_base_url(std::string_view raw_url, std::string &out_normalized, std::string *err)
{
	out_normalized.clear();
	if (net_detail::has_ctl_or_space(raw_url)) {
		net_detail::set_err(err, "URL contains whitespace or control characters");
		return -EINVAL;
	}

	std::string norm;
	if (raw_url.substr(0, 5) == "unix:") {
		std::string_view path = raw_url.substr(5);
		while (!path.empty() && path.back() == '/')
			path.remove_suffix(1);
		if (path.empty()) {
			net_detail::set_err(err, "empty socket path");
			return -EINVAL;
		}
		norm = "http+unix://" + percent_encode(path);
	} else {
		constexpr std::string_view kUnixScheme = "http+unix://";
		constexpr std::string_view kTcpScheme = "http://";
		size_t scheme_len = 0;
		if (net_detail::istarts_with(raw_url, kUnixScheme))
			scheme_len = kUnixScheme.size();
		else if (net_detail::istarts_with(raw_url, kTcpScheme))
			scheme_len = kTcpScheme.size();
		else {
			net_detail::set_err(
				err,
				"unsupported URL scheme (expected http://, http+unix:// or unix:)");
			return -EINVAL;
		}
		std::string_view rest = raw_url.substr(scheme_len);
		while (!rest.empty() && rest.back() == '/')
			rest.remove_suffix(1);
		norm = std::string(raw_url.substr(0, scheme_len));
		std::transform(norm.begin(), norm.end(), norm.begin(), net_detail::lower_ascii);
		norm.append(rest);
	}

	HttpEndpoint ep;
	if (const int rc = parse_http_endpoint(norm, ep, err); rc < 0)
		return rc;
	out_normalized = std::move(norm);
	return 0;
}

bool is_loopback_host_address(std::string_view host)
{
	return net_detail::host_is_loopback(net_detail::trim_ws(host));
}

bool is_local_http_endpoint(const HttpEndpoint &ep)
{
	return ep.is_unix || net_detail::host_is_loopback(ep.host);
}

int connect_http_endpoint(const HttpEndpoint &ep, int timeout_ms,
                          const volatile sig_atomic_t *cancel_flag, std::string *err)
{
	const Deadline deadline = make_deadline(timeout_ms);
	if (cancel_flag && *cancel_flag) {
		net_detail::set_err(err, "connect cancelled");
		return -ECANCELED;
	}

	if (ep.is_unix) {
		sockaddr_un sa;
		if (!net_detail::fill_sockaddr_un(ep.unix_path, sa)) {
			net_detail::set_err(err, "invalid unix socket path length");
			return -ENAMETOOLONG;
		}
		const int fd = connect_one(AF_UNIX, SOCK_STREAM, 0,
		                           reinterpret_cast<const sockaddr *>(&sa), sizeof(sa),
		                           deadline, cancel_flag);
		if (fd < 0)
			net_detail::set_err(err, "connect '" + ep.unix_path +
			                                 "': " + net_detail::errno_text(-fd));
		return fd;
	}

	addrinfo hints;
	std::memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	addrinfo *res = nullptr;
	const int gai = ::getaddrinfo(ep.host.c_str(), ep.port_str.c_str(), &hints, &res);
	if (gai != 0) {
		const int e = gai == EAI_SYSTEM ? errno : EHOSTUNREACH;
		net_detail::set_err(err, "getaddrinfo '" + ep.host + "': " + ::gai_strerror(gai));
		return -e;
	}

	int result = -EHOSTUNREACH;
	for (const addrinfo *ai = res; ai; ai = ai->ai_next) {
		if (cancel_flag && *cancel_flag) {
			result = -ECANCELED;
			break;
		}
		if (!deadline.infinite && Clock::now() >= deadline.at) {
			result = -ETIMEDOUT;
			break;
		}
		Deadline attempt_dl = deadline;
		if (ai->ai_next != nullptr) {
			const auto cap = Clock::now() + std::chrono::milliseconds(3000);
			if (attempt_dl.infinite || cap < attempt_dl.at) {
				attempt_dl.infinite = false;
				attempt_dl.at = cap;
			}
		}
		const int fd = connect_one(ai->ai_family, ai->ai_socktype, ai->ai_protocol,
		                           ai->ai_addr, ai->ai_addrlen, attempt_dl, cancel_flag);
		if (fd >= 0) {
			result = fd;
			break;
		}
		result = fd;
		if (fd == -ECANCELED)
			break;
		if (fd == -ETIMEDOUT && !deadline.infinite && Clock::now() >= deadline.at)
			break;
	}
	::freeaddrinfo(res);
	if (result < 0)
		net_detail::set_err(err, "connect '" + ep.host + ":" + ep.port_str +
		                                 "': " + net_detail::errno_text(-result));
	return result;
}

} /* namespace cinder */
