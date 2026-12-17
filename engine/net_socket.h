/*
 * Cinder: engine/net_socket.h
 *
 * Pure POSIX listen/connect helpers shared by cinder-serve, the cinder CLI and
 * tests: TCP and AF_UNIX ("unix:<path>") server sockets with owner-only
 * permissions and stale-socket recovery, plus the matching HTTP client
 * endpoint parsing and connecting ("http://host[:port]", "http+unix://...",
 * "unix:<path>"). No framework or Objective-C++ dependencies.
 *
 * Functions returning int use 0 (or a non-negative fd) for success and a
 * negated errno on failure; the optional `err` string receives a
 * human-readable reason.
 */
#ifndef CINDER_ENGINE_NET_SOCKET_H
#define CINDER_ENGINE_NET_SOCKET_H

#include <csignal>
#include <cstdint>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>

namespace cinder {

struct ListenEndpoint {
	bool        is_unix = false;
	std::string unix_path; /* non-empty iff is_unix */
	std::string host;      /* TCP host (empty -> "127.0.0.1") */
	uint16_t    port = 0u; /* TCP port */
};

struct BoundListenSocket {
	int         fd          = -1;
	bool        is_unix     = false;
	std::string unix_path;
	dev_t       unix_dev    = 0;
	ino_t       unix_ino    = 0;
	uint16_t    bound_port  = 0u; /* TCP only; 0 for AF_UNIX */
	bool        is_loopback = true;
};

struct HttpEndpoint {
	bool        is_unix = false;
	std::string unix_path;   /* filesystem path when is_unix */
	std::string host;        /* TCP host when !is_unix (IPv6 literals without brackets) */
	std::string port_str;    /* TCP port string when !is_unix */
	std::string host_header; /* HTTP Host header ("localhost" for AF_UNIX) */
	std::string path;        /* HTTP request target starting with '/' */
};

/* Parse a server listen target. Recognizes "unix:<path>" (exact lowercase prefix).
 * Rejects an empty path, a path with whitespace/control characters (<= 0x20, 0x7f),
 * a trailing '/', or a path >= sizeof(sockaddr_un::sun_path). Anything else is a TCP
 * host: surrounding whitespace is trimmed and control characters are rejected. */
int parse_listen_endpoint(std::string_view host, uint16_t port,
                          ListenEndpoint &out, std::string *err = nullptr);

/* Bind and listen on TCP or AF_UNIX.
 * For AF_UNIX:
 *  - Verifies the parent directory exists and is a directory.
 *  - lstat(path): if it exists and is not a socket -> -EEXIST (never unlinks
 *    files, directories or symlinks).
 *  - If it is a socket, probes with a non-blocking AF_UNIX connect():
 *    success/EINPROGRESS/EAGAIN -> live server -> -EADDRINUSE;
 *    ECONNREFUSED -> stale socket -> unlink and proceed;
 *    any other errno -> fail without unlinking.
 *  - Binds under a process-local mutex with umask(0177) so the socket inode is
 *    born 0600, chmods it 0600 before listen(), sets FD_CLOEXEC, and records
 *    (st_dev, st_ino) of the path. is_loopback is true, bound_port is 0.
 * For TCP: getaddrinfo (AF_UNSPEC, AI_PASSIVE), SO_REUSEADDR, FD_CLOEXEC, bind,
 * listen, bound_port from getsockname(), is_loopback from the host. */
int bind_listen_socket(const ListenEndpoint &ep, int backlog,
                       BoundListenSocket &out, std::string *err = nullptr);

/* Close the fd; for AF_UNIX, unlink the path ONLY if it is still a socket with
 * the (st_dev, st_ino) recorded by bind_listen_socket(), so a successor
 * server's socket is never removed. Resets all fields to their defaults. */
void cleanup_listen_socket(BoundListenSocket &sock);

/* Normalize a CLI base URL into out_normalized:
 *  - "unix:/path/to/sock"      -> "http+unix://%2Fpath%2Fto%2Fsock"
 *    (trailing '/' stripped before encoding)
 *  - "http+unix://<enc>[/]"    -> trailing '/' stripped
 *  - "http://host[:port][/]"   -> trailing '/' stripped
 * The result is validated with parse_http_endpoint(). On failure returns
 * -EINVAL and leaves out_normalized empty. */
int normalize_http_base_url(std::string_view raw_url,
                            std::string &out_normalized,
                            std::string *err = nullptr);

/* Parse a full request URL: "http://host[:port][/path]",
 * "http+unix://<pct-encoded-path>[/path]" or "unix:<path>" (request path "/").
 * Validates control characters, percent-decoding, port range (1..65535) and
 * sun_path length. For AF_UNIX host_header is "localhost". */
int parse_http_endpoint(std::string_view url,
                        HttpEndpoint &out,
                        std::string *err = nullptr);

/* True when a host literal or name resolves to loopback ("localhost", 127.0.0.0/8,
 * ::1, [::1], or ::ffff:127.0.0.0/8). */
bool is_loopback_host_address(std::string_view host);

/* True for an AF_UNIX endpoint or a TCP endpoint whose host is a loopback
 * ("localhost", 127.0.0.0/8, ::1). */
bool is_local_http_endpoint(const HttpEndpoint &ep);

/* Connect to a TCP or AF_UNIX endpoint using a non-blocking connect polled in
 * 50 ms slices. timeout_ms < 0 waits without a deadline. `cancel_flag` may be
 * null. Returns a connected blocking fd (>= 0) with FD_CLOEXEC set, or a
 * negated errno (-ETIMEDOUT, -ECANCELED, -ECONNREFUSED, ...). */
int connect_http_endpoint(const HttpEndpoint &ep,
                          int timeout_ms,
                          const volatile sig_atomic_t *cancel_flag,
                          std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_NET_SOCKET_H */
