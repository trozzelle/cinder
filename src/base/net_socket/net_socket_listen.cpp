/*
 * Cinder: base/net_socket/net_socket_listen.cpp
 *
 * Shared internal POSIX/string helpers and TCP / AF_UNIX listen-side helpers.
 */

#include "base/net_socket.h"

#include "base/net_socket/internal/net_socket_internal.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <utility>

namespace cinder
{

namespace net_detail
{

namespace
{

bool is_ws(char c)
{
	return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

} /* namespace */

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

} /* namespace net_detail */

namespace
{

std::mutex g_umask_mu;

std::string parent_dir_of(const std::string &path)
{
	const size_t slash = path.rfind('/');
	if (slash == std::string::npos)
		return ".";
	if (slash == 0)
		return "/";
	return path.substr(0, slash);
}

/* Probes an existing socket file. Returns 0 if stale (safe to unlink). */
int probe_unix_socket(const sockaddr_un &sa, std::string *err)
{
	const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0) {
		const int e = errno;
		net_detail::set_err(err, "socket: " + net_detail::errno_text(e));
		return -e;
	}
	int rc = net_detail::set_cloexec(fd);
	if (rc == 0)
		rc = net_detail::set_nonblocking(fd, true);
	if (rc < 0) {
		::close(fd);
		net_detail::set_err(err, "fcntl: " + net_detail::errno_text(-rc));
		return rc;
	}
	const int crc = ::connect(fd, reinterpret_cast<const sockaddr *>(&sa), sizeof(sa));
	const int e = errno;
	::close(fd);
	if (crc == 0 || e == EINPROGRESS || e == EAGAIN || e == EWOULDBLOCK) {
		net_detail::set_err(err, "unix socket is in use by a live server");
		return -EADDRINUSE;
	}
	if (e == ECONNREFUSED)
		return 0;
	net_detail::set_err(err, "cannot probe existing unix socket: " + net_detail::errno_text(e));
	return -e;
}

int bind_unix(const ListenEndpoint &ep, int backlog, BoundListenSocket &out, std::string *err)
{
	sockaddr_un sa;
	if (!net_detail::fill_sockaddr_un(ep.unix_path, sa)) {
		net_detail::set_err(err, "invalid unix socket path length");
		return -ENAMETOOLONG;
	}
	const std::string &path = ep.unix_path;

	struct stat st;
	const std::string parent = parent_dir_of(path);
	if (::stat(parent.c_str(), &st) != 0) {
		const int e = errno;
		net_detail::set_err(err, "socket directory '" + parent +
		                                 "': " + net_detail::errno_text(e));
		return -e;
	}
	if (!S_ISDIR(st.st_mode)) {
		net_detail::set_err(err, "socket parent '" + parent + "' is not a directory");
		return -ENOTDIR;
	}

	if (::lstat(path.c_str(), &st) == 0) {
		if (!S_ISSOCK(st.st_mode)) {
			net_detail::set_err(err, "'" + path + "' exists and is not a socket");
			return -EEXIST;
		}
		const int prc = probe_unix_socket(sa, err);
		if (prc < 0)
			return prc;
		if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
			const int e = errno;
			net_detail::set_err(err, "cannot remove stale socket '" + path +
			                                 "': " + net_detail::errno_text(e));
			return -e;
		}
	} else if (errno != ENOENT) {
		const int e = errno;
		net_detail::set_err(err, "lstat '" + path + "': " + net_detail::errno_text(e));
		return -e;
	}

	const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0) {
		const int e = errno;
		net_detail::set_err(err, "socket: " + net_detail::errno_text(e));
		return -e;
	}
	if (const int rc = net_detail::set_cloexec(fd); rc < 0) {
		net_detail::set_err(err, "fcntl: " + net_detail::errno_text(-rc));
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
		net_detail::set_err(err,
		                    "bind '" + path + "': " + net_detail::errno_text(bind_errno));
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
		net_detail::set_err(err, "lstat '" + path + "': " + net_detail::errno_text(e));
		::close(fd);
		return -e;
	}
	bound.unix_dev = st.st_dev;
	bound.unix_ino = st.st_ino;

	if (::chmod(path.c_str(), 0600) != 0) {
		const int e = errno;
		net_detail::set_err(err, "chmod '" + path + "': " + net_detail::errno_text(e));
		cleanup_listen_socket(bound);
		return -e;
	}
	if (::listen(fd, backlog) != 0) {
		const int e = errno;
		net_detail::set_err(err, "listen '" + path + "': " + net_detail::errno_text(e));
		cleanup_listen_socket(bound);
		return -e;
	}
	out = std::move(bound);
	return 0;
}

int bind_tcp(const ListenEndpoint &ep, int backlog, BoundListenSocket &out, std::string *err)
{
	const std::string host = ep.host.empty() ? std::string("127.0.0.1")
	                                         : std::string(net_detail::strip_brackets(ep.host));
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
		net_detail::set_err(err, "getaddrinfo '" + host + "': " + ::gai_strerror(gai));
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
		if (net_detail::set_cloexec(s) < 0 ||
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
		net_detail::set_err(err, last_step + " '" + host + ":" + service +
		                                 "': " + net_detail::errno_text(last_errno));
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
		net_detail::set_err(err, "getsockname: " + net_detail::errno_text(e));
		::close(fd);
		return -e;
	}

	out = BoundListenSocket{};
	out.fd = fd;
	out.is_unix = false;
	out.bound_port = bound_port;
	out.is_loopback = ep.host.empty() || net_detail::host_is_loopback(host);
	return 0;
}

} /* namespace */

int parse_listen_endpoint(std::string_view host, uint16_t port, ListenEndpoint &out,
                          std::string *err)
{
	out = ListenEndpoint{};
	constexpr std::string_view kPrefix = "unix:";
	if (host.substr(0, kPrefix.size()) == kPrefix) {
		const std::string_view path = host.substr(kPrefix.size());
		if (path.empty()) {
			net_detail::set_err(err, "empty unix socket path");
			return -EINVAL;
		}
		if (net_detail::has_ctl_or_space(path)) {
			net_detail::set_err(
				err, "unix socket path contains whitespace or control characters");
			return -EINVAL;
		}
		if (path.back() == '/') {
			net_detail::set_err(err, "unix socket path must name a file");
			return -EINVAL;
		}
		if (path.size() >= net_detail::kSunPathCap) {
			net_detail::set_err(err,
			                    "unix socket path too long (max " +
			                            std::to_string(net_detail::kSunPathCap - 1u) +
			                            " bytes)");
			return -EINVAL;
		}
		out.is_unix = true;
		out.unix_path = std::string(path);
		return 0;
	}
	const std::string_view h = net_detail::trim_ws(host);
	if (std::any_of(h.begin(), h.end(), [](char c) {
		    const unsigned char u = static_cast<unsigned char>(c);
		    return u < 0x20u || u >= 0x7fu;
	    })) {
		net_detail::set_err(err, "listen host contains control or non-ASCII characters");
		return -EINVAL;
	}
	out.host = std::string(h);
	out.port = port;
	return 0;
}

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

} /* namespace cinder */
