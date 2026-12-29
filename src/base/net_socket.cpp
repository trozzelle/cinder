/*
 * Cinder: engine/net_socket.cpp
 *
 * Pure POSIX implementation of the listen/connect helpers declared in
 * net_socket.h. See the header for the contract.
 */

#include "base/net_socket.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace cinder
{

namespace
{

constexpr size_t kSunPathCap = sizeof(sockaddr_un::sun_path);
constexpr int kConnectPollSliceMs = 50;

void set_err(std::string *err, std::string msg)
{
	if (err)
		*err = std::move(msg);
}

std::string errno_text(int e)
{
	return std::strerror(e);
}

bool is_ctl_or_space(unsigned char c)
{
	return c <= 0x20u || c == 0x7fu;
}

bool has_ctl_or_space(std::string_view s)
{
	return std::any_of(s.begin(), s.end(),
	                   [](char c) { return is_ctl_or_space(static_cast<unsigned char>(c)); });
}

char lower_ascii(char c)
{
	return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool iequals(std::string_view a, std::string_view b)
{
	return a.size() == b.size() &&
	       std::equal(a.begin(), a.end(), b.begin(),
	                  [](char x, char y) { return lower_ascii(x) == lower_ascii(y); });
}

bool istarts_with(std::string_view s, std::string_view prefix)
{
	return s.size() >= prefix.size() && iequals(s.substr(0, prefix.size()), prefix);
}

bool is_ws(char c)
{
	return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

std::string_view trim_ws(std::string_view s)
{
	while (!s.empty() && is_ws(s.front()))
		s.remove_prefix(1);
	while (!s.empty() && is_ws(s.back()))
		s.remove_suffix(1);
	return s;
}

std::string_view strip_brackets(std::string_view h)
{
	if (h.size() >= 2 && h.front() == '[' && h.back() == ']')
		return h.substr(1, h.size() - 2);
	return h;
}

bool host_is_loopback(std::string_view h)
{
	h = strip_brackets(h);
	if (iequals(h, "localhost"))
		return true;
	const std::string z(h);
	in_addr a4;
	if (::inet_pton(AF_INET, z.c_str(), &a4) == 1)
		return (ntohl(a4.s_addr) >> 24) == 127u;
	in6_addr a6;
	if (::inet_pton(AF_INET6, z.c_str(), &a6) == 1)
		return IN6_IS_ADDR_LOOPBACK(&a6) ||
		       (IN6_IS_ADDR_V4MAPPED(&a6) && a6.s6_addr[12] == 127u);
	return false;
}

bool fill_sockaddr_un(const std::string &path, sockaddr_un &sa)
{
	if (path.empty() || path.size() >= kSunPathCap)
		return false;
	std::memset(&sa, 0, sizeof(sa));
	sa.sun_family = AF_UNIX;
	std::memcpy(sa.sun_path, path.data(), path.size());
	return true;
}

int set_cloexec(int fd)
{
	const int flags = ::fcntl(fd, F_GETFD);
	if (flags < 0)
		return -errno;
	if (::fcntl(fd, F_SETFD, flags | FD_CLOEXEC) < 0)
		return -errno;
	return 0;
}

int set_nonblocking(int fd, bool on)
{
	const int flags = ::fcntl(fd, F_GETFL);
	if (flags < 0)
		return -errno;
	const int want = on ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
	if (want != flags && ::fcntl(fd, F_SETFL, want) < 0)
		return -errno;
	return 0;
}

std::string parent_dir_of(const std::string &path)
{
	const size_t slash = path.rfind('/');
	if (slash == std::string::npos)
		return ".";
	if (slash == 0)
		return "/";
	return path.substr(0, slash);
}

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
				set_err(err, "malformed percent escape in socket path");
				return false;
			}
			const int hi = hex_val(s[i + 1]);
			const int lo = hex_val(s[i + 2]);
			if (hi < 0 || lo < 0) {
				set_err(err, "malformed percent escape in socket path");
				return false;
			}
			c = static_cast<unsigned char>((hi << 4) | lo);
			i += 2;
		}
		if (c < 0x20u || c == 0x7fu) {
			set_err(err, "control character in socket path");
			return false;
		}
		out.push_back(static_cast<char>(c));
	}
	return true;
}

bool validate_unix_path_len(const std::string &path, std::string *err)
{
	if (path.empty()) {
		set_err(err, "empty socket path");
		return false;
	}
	if (path.size() >= kSunPathCap) {
		set_err(err, "socket path too long (max " + std::to_string(kSunPathCap - 1u) +
		                     " bytes)");
		return false;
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
	int rc = set_cloexec(fd);
	if (rc == 0)
		rc = set_nonblocking(fd, true);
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
		rc = set_nonblocking(fd, false);
	if (rc < 0) {
		::close(fd);
		return rc;
	}
	return fd;
}

std::mutex g_umask_mu;

} /* namespace */

/* ------------------------------------------------------------------------- */
/* Listen side                                                               */
/* ------------------------------------------------------------------------- */

int parse_listen_endpoint(std::string_view host, uint16_t port, ListenEndpoint &out,
                          std::string *err)
{
	out = ListenEndpoint{};
	constexpr std::string_view kPrefix = "unix:";
	if (host.substr(0, kPrefix.size()) == kPrefix) {
		const std::string_view path = host.substr(kPrefix.size());
		if (path.empty()) {
			set_err(err, "empty unix socket path");
			return -EINVAL;
		}
		if (has_ctl_or_space(path)) {
			set_err(err, "unix socket path contains whitespace or control characters");
			return -EINVAL;
		}
		if (path.back() == '/') {
			set_err(err, "unix socket path must name a file");
			return -EINVAL;
		}
		if (path.size() >= kSunPathCap) {
			set_err(err, "unix socket path too long (max " +
			                     std::to_string(kSunPathCap - 1u) + " bytes)");
			return -EINVAL;
		}
		out.is_unix = true;
		out.unix_path = std::string(path);
		return 0;
	}
	const std::string_view h = trim_ws(host);
	if (std::any_of(h.begin(), h.end(), [](char c) {
		    const unsigned char u = static_cast<unsigned char>(c);
		    return u < 0x20u || u >= 0x7fu;
	    })) {
		set_err(err, "listen host contains control or non-ASCII characters");
		return -EINVAL;
	}
	out.host = std::string(h);
	out.port = port;
	return 0;
}

namespace
{

/* Probes an existing socket file. Returns 0 if stale (safe to unlink). */
int probe_unix_socket(const sockaddr_un &sa, std::string *err)
{
	const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0) {
		const int e = errno;
		set_err(err, "socket: " + errno_text(e));
		return -e;
	}
	int rc = set_cloexec(fd);
	if (rc == 0)
		rc = set_nonblocking(fd, true);
	if (rc < 0) {
		::close(fd);
		set_err(err, "fcntl: " + errno_text(-rc));
		return rc;
	}
	const int crc = ::connect(fd, reinterpret_cast<const sockaddr *>(&sa), sizeof(sa));
	const int e = errno;
	::close(fd);
	if (crc == 0 || e == EINPROGRESS || e == EAGAIN || e == EWOULDBLOCK) {
		set_err(err, "unix socket is in use by a live server");
		return -EADDRINUSE;
	}
	if (e == ECONNREFUSED)
		return 0;
	set_err(err, "cannot probe existing unix socket: " + errno_text(e));
	return -e;
}

int bind_unix(const ListenEndpoint &ep, int backlog, BoundListenSocket &out, std::string *err)
{
	sockaddr_un sa;
	if (!fill_sockaddr_un(ep.unix_path, sa)) {
		set_err(err, "invalid unix socket path length");
		return -ENAMETOOLONG;
	}
	const std::string &path = ep.unix_path;

	struct stat st;
	const std::string parent = parent_dir_of(path);
	if (::stat(parent.c_str(), &st) != 0) {
		const int e = errno;
		set_err(err, "socket directory '" + parent + "': " + errno_text(e));
		return -e;
	}
	if (!S_ISDIR(st.st_mode)) {
		set_err(err, "socket parent '" + parent + "' is not a directory");
		return -ENOTDIR;
	}

	if (::lstat(path.c_str(), &st) == 0) {
		if (!S_ISSOCK(st.st_mode)) {
			set_err(err, "'" + path + "' exists and is not a socket");
			return -EEXIST;
		}
		const int prc = probe_unix_socket(sa, err);
		if (prc < 0)
			return prc;
		if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
			const int e = errno;
			set_err(err, "cannot remove stale socket '" + path + "': " + errno_text(e));
			return -e;
		}
	} else if (errno != ENOENT) {
		const int e = errno;
		set_err(err, "lstat '" + path + "': " + errno_text(e));
		return -e;
	}

	const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0) {
		const int e = errno;
		set_err(err, "socket: " + errno_text(e));
		return -e;
	}
	if (const int rc = set_cloexec(fd); rc < 0) {
		set_err(err, "fcntl: " + errno_text(-rc));
		::close(fd);
		return rc;
	}

	int bind_errno = 0;
	{
		std::lock_guard<std::mutex> lock(g_umask_mu);
		const mode_t old = ::umask(0177);
		const int brc = ::bind(fd, reinterpret_cast<const sockaddr *>(&sa), sizeof(sa));
		bind_errno = brc != 0 ? errno : 0;
		::umask(old);
	}
	if (bind_errno != 0) {
		set_err(err, "bind '" + path + "': " + errno_text(bind_errno));
		::close(fd);
		return -bind_errno;
	}

	/* The path is ours now; any later failure removes exactly this inode. */
	BoundListenSocket bound;
	bound.fd = fd;
	bound.is_unix = true;
	bound.unix_path = path;
	bound.is_loopback = true;
	bound.bound_port = 0u;
	if (::lstat(path.c_str(), &st) != 0) {
		const int e = errno;
		set_err(err, "lstat '" + path + "': " + errno_text(e));
		::close(fd);
		return -e;
	}
	bound.unix_dev = st.st_dev;
	bound.unix_ino = st.st_ino;

	if (::chmod(path.c_str(), 0600) != 0) {
		const int e = errno;
		set_err(err, "chmod '" + path + "': " + errno_text(e));
		cleanup_listen_socket(bound);
		return -e;
	}
	if (::listen(fd, backlog) != 0) {
		const int e = errno;
		set_err(err, "listen '" + path + "': " + errno_text(e));
		cleanup_listen_socket(bound);
		return -e;
	}
	out = std::move(bound);
	return 0;
}

int bind_tcp(const ListenEndpoint &ep, int backlog, BoundListenSocket &out, std::string *err)
{
	const std::string host =
		ep.host.empty() ? std::string("127.0.0.1") : std::string(strip_brackets(ep.host));
	const std::string service = std::to_string(ep.port);

	addrinfo hints;
	std::memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	hints.ai_flags = AI_PASSIVE;
	addrinfo *res = nullptr;
	const int gai = ::getaddrinfo(host.c_str(), service.c_str(), &hints, &res);
	if (gai != 0) {
		const int e = gai == EAI_SYSTEM ? errno : EINVAL;
		set_err(err, "getaddrinfo '" + host + "': " + ::gai_strerror(gai));
		return -e;
	}

	int last_errno = EADDRNOTAVAIL;
	std::string last_step = "bind";
	int fd = -1;
	sockaddr_storage ss;
	socklen_t sslen = 0;
	for (const addrinfo *ai = res; ai; ai = ai->ai_next) {
		const int s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
		if (s < 0) {
			last_errno = errno;
			last_step = "socket";
			continue;
		}
		const int one = 1;
		if (set_cloexec(s) < 0 ||
		    ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) != 0) {
			last_errno = errno;
			last_step = "setsockopt";
			::close(s);
			continue;
		}
		if (::bind(s, ai->ai_addr, ai->ai_addrlen) != 0) {
			last_errno = errno;
			last_step = "bind";
			::close(s);
			continue;
		}
		if (::listen(s, backlog) != 0) {
			last_errno = errno;
			last_step = "listen";
			::close(s);
			continue;
		}
		fd = s;
		sslen = sizeof(ss);
		break;
	}
	::freeaddrinfo(res);
	if (fd < 0) {
		set_err(err,
		        last_step + " '" + host + ":" + service + "': " + errno_text(last_errno));
		return -last_errno;
	}

	uint16_t bound_port = ep.port;
	if (::getsockname(fd, reinterpret_cast<sockaddr *>(&ss), &sslen) == 0) {
		if (ss.ss_family == AF_INET)
			bound_port = ntohs(reinterpret_cast<sockaddr_in *>(&ss)->sin_port);
		else if (ss.ss_family == AF_INET6)
			bound_port = ntohs(reinterpret_cast<sockaddr_in6 *>(&ss)->sin6_port);
	} else {
		const int e = errno;
		set_err(err, "getsockname: " + errno_text(e));
		::close(fd);
		return -e;
	}

	out = BoundListenSocket{};
	out.fd = fd;
	out.is_unix = false;
	out.bound_port = bound_port;
	out.is_loopback = ep.host.empty() || host_is_loopback(host);
	return 0;
}

} /* namespace */

int bind_listen_socket(const ListenEndpoint &ep, int backlog, BoundListenSocket &out,
                       std::string *err)
{
	return ep.is_unix ? bind_unix(ep, backlog, out, err) : bind_tcp(ep, backlog, out, err);
}

void cleanup_listen_socket(BoundListenSocket &sock)
{
	if (sock.fd >= 0)
		::close(sock.fd);
	if (sock.is_unix && !sock.unix_path.empty()) {
		struct stat st;
		if (::lstat(sock.unix_path.c_str(), &st) == 0 && S_ISSOCK(st.st_mode) &&
		    st.st_dev == sock.unix_dev && st.st_ino == sock.unix_ino)
			::unlink(sock.unix_path.c_str());
	}
	sock = BoundListenSocket{};
}

/* ------------------------------------------------------------------------- */
/* HTTP client side                                                          */
/* ------------------------------------------------------------------------- */

int parse_http_endpoint(std::string_view url, HttpEndpoint &out, std::string *err)
{
	out = HttpEndpoint{};
	if (has_ctl_or_space(url)) {
		set_err(err, "URL contains whitespace or control characters");
		return -EINVAL;
	}

	if (url.substr(0, 5) == "unix:") {
		const std::string path(url.substr(5));
		if (!validate_unix_path_len(path, err))
			return -EINVAL;
		out.is_unix = true;
		out.unix_path = path;
		out.host_header = "localhost";
		out.path = "/";
		return 0;
	}

	constexpr std::string_view kUnixScheme = "http+unix://";
	constexpr std::string_view kTcpScheme = "http://";
	const bool is_unix = istarts_with(url, kUnixScheme);
	if (!is_unix && !istarts_with(url, kTcpScheme)) {
		set_err(err, "unsupported URL scheme (expected http://, http+unix:// or unix:)");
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
		if (!validate_unix_path_len(path, err))
			return -EINVAL;
		out.is_unix = true;
		out.unix_path = std::move(path);
		out.host_header = "localhost";
		out.path = std::move(request_path);
		return 0;
	}

	if (authority.find('@') != std::string_view::npos) {
		set_err(err, "userinfo is not supported in URL");
		return -EINVAL;
	}
	std::string_view host_part = authority;
	std::string_view port_part;
	bool bracketed = false;
	if (!authority.empty() && authority.front() == '[') {
		const size_t close = authority.find(']');
		if (close == std::string_view::npos) {
			set_err(err, "unterminated IPv6 literal in URL");
			return -EINVAL;
		}
		bracketed = true;
		host_part = authority.substr(1, close - 1u);
		const std::string_view tail = authority.substr(close + 1u);
		if (!tail.empty()) {
			if (tail.front() != ':') {
				set_err(err, "unexpected text after IPv6 literal in URL");
				return -EINVAL;
			}
			port_part = tail.substr(1);
			if (port_part.empty()) {
				set_err(err, "empty port in URL");
				return -EINVAL;
			}
		}
	} else if (const size_t colon = authority.find(':'); colon != std::string_view::npos) {
		host_part = authority.substr(0, colon);
		port_part = authority.substr(colon + 1u);
		if (port_part.empty()) {
			set_err(err, "empty port in URL");
			return -EINVAL;
		}
	}
	if (host_part.empty()) {
		set_err(err, "empty host in URL");
		return -EINVAL;
	}
	for (char ch : host_part) {
		const unsigned char c = static_cast<unsigned char>(ch);
		const bool alnum =
			(c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
		const bool ok = bracketed ? (hex_val(ch) >= 0 || c == ':' || c == '.')
		                          : (alnum || c == '.' || c == '-' || c == '_');
		if (!ok) {
			set_err(err, "invalid character in URL host");
			return -EINVAL;
		}
	}

	std::string port_str = "80";
	bool explicit_port = false;
	if (!port_part.empty()) {
		unsigned long value = 0;
		for (char ch : port_part) {
			if (ch < '0' || ch > '9') {
				set_err(err, "invalid port in URL");
				return -EINVAL;
			}
			value = value * 10ul + static_cast<unsigned long>(ch - '0');
			if (value > 65535ul) {
				set_err(err, "port out of range in URL");
				return -EINVAL;
			}
		}
		if (value == 0ul) {
			set_err(err, "port out of range in URL");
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
	if (has_ctl_or_space(raw_url)) {
		set_err(err, "URL contains whitespace or control characters");
		return -EINVAL;
	}

	std::string norm;
	if (raw_url.substr(0, 5) == "unix:") {
		std::string_view path = raw_url.substr(5);
		while (!path.empty() && path.back() == '/')
			path.remove_suffix(1);
		if (path.empty()) {
			set_err(err, "empty socket path");
			return -EINVAL;
		}
		norm = "http+unix://" + percent_encode(path);
	} else {
		constexpr std::string_view kUnixScheme = "http+unix://";
		constexpr std::string_view kTcpScheme = "http://";
		size_t scheme_len = 0;
		if (istarts_with(raw_url, kUnixScheme))
			scheme_len = kUnixScheme.size();
		else if (istarts_with(raw_url, kTcpScheme))
			scheme_len = kTcpScheme.size();
		else {
			set_err(err,
			        "unsupported URL scheme (expected http://, http+unix:// or unix:)");
			return -EINVAL;
		}
		std::string_view rest = raw_url.substr(scheme_len);
		while (!rest.empty() && rest.back() == '/')
			rest.remove_suffix(1);
		norm = std::string(raw_url.substr(0, scheme_len));
		std::transform(norm.begin(), norm.end(), norm.begin(), lower_ascii);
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
	return host_is_loopback(trim_ws(host));
}

bool is_local_http_endpoint(const HttpEndpoint &ep)
{
	return ep.is_unix || host_is_loopback(ep.host);
}

int connect_http_endpoint(const HttpEndpoint &ep, int timeout_ms,
                          const volatile sig_atomic_t *cancel_flag, std::string *err)
{
	const Deadline deadline = make_deadline(timeout_ms);
	if (cancel_flag && *cancel_flag) {
		set_err(err, "connect cancelled");
		return -ECANCELED;
	}

	if (ep.is_unix) {
		sockaddr_un sa;
		if (!fill_sockaddr_un(ep.unix_path, sa)) {
			set_err(err, "invalid unix socket path length");
			return -ENAMETOOLONG;
		}
		const int fd = connect_one(AF_UNIX, SOCK_STREAM, 0,
		                           reinterpret_cast<const sockaddr *>(&sa), sizeof(sa),
		                           deadline, cancel_flag);
		if (fd < 0)
			set_err(err, "connect '" + ep.unix_path + "': " + errno_text(-fd));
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
		set_err(err, "getaddrinfo '" + ep.host + "': " + ::gai_strerror(gai));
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
		set_err(err,
		        "connect '" + ep.host + ":" + ep.port_str + "': " + errno_text(-result));
	return result;
}

} /* namespace cinder */
