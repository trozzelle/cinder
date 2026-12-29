/*
 * Cinder: tests/test_net_socket.cpp
 *
 * Offline + ASAN unit tests for engine/net_socket.{h,cpp}: listen/URL
 * parsing, AF_UNIX bind hardening (0600, live/stale/foreign path handling,
 * ownership-checked cleanup), HTTP endpoint normalization and live connects
 * over AF_UNIX and loopback TCP.
 */
#include "base/net_socket.h"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <netinet/in.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define CHECK_EQ(a, b)                                                                             \
	do {                                                                                       \
		auto _a = (a);                                                                     \
		auto _b = (b);                                                                     \
		if (!(_a == _b)) {                                                                 \
			std::fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #a,     \
			             #b);                                                          \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define CHECK_STR(a, b)                                                                            \
	do {                                                                                       \
		std::string _a = (a);                                                              \
		std::string _b = (b);                                                              \
		if (_a != _b) {                                                                    \
			std::fprintf(stderr, "FAIL %s:%d:\n  got:  [%s]\n  want: [%s]\n",          \
			             __FILE__, __LINE__, _a.c_str(), _b.c_str());                  \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

constexpr size_t kSunPathCap = sizeof(sockaddr_un::sun_path);

/* Short temp directory (AF_UNIX paths are limited to ~104 bytes). */
struct TempDir {
	std::string path;
	TempDir()
	{
		char tmpl[] = "/tmp/cndr_ns_XXXXXX";
		const char *p = ::mkdtemp(tmpl);
		if (p)
			path = p;
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	}
	std::string join(const char *name) const
	{
		return path + "/" + name;
	}
};

bool is_sock(const std::string &p, struct stat *out = nullptr)
{
	struct stat st;
	if (::lstat(p.c_str(), &st) != 0)
		return false;
	if (out)
		*out = st;
	return S_ISSOCK(st.st_mode);
}

bool exists(const std::string &p)
{
	struct stat st;
	return ::lstat(p.c_str(), &st) == 0;
}

ListenEndpoint unix_ep(const std::string &path)
{
	ListenEndpoint ep;
	ep.is_unix = true;
	ep.unix_path = path;
	return ep;
}

HttpEndpoint unix_http(const std::string &path)
{
	HttpEndpoint ep;
	CHECK_EQ(parse_http_endpoint("unix:" + path, ep), 0);
	return ep;
}

int accept_timeout(int lfd, int ms)
{
	pollfd p{};
	p.fd = lfd;
	p.events = POLLIN;
	if (::poll(&p, 1, ms) <= 0)
		return -1;
	return ::accept(lfd, nullptr, nullptr);
}

/* Client sends "ping", server echoes "pong"; returns true if both sides agree.
 * Connections that close without data (e.g. a bind-time liveness probe) are skipped. */
bool exchange(int server_listen_fd, int client_fd)
{
	bool ok = ::write(client_fd, "ping", 4) == 4;
	char buf[8] = {};
	int conn = -1;
	for (int i = 0; ok && i < 4; ++i) {
		conn = accept_timeout(server_listen_fd, 2000);
		if (conn < 0)
			return false;
		pollfd p{};
		p.fd = conn;
		p.events = POLLIN;
		if (::poll(&p, 1, 2000) > 0 && ::read(conn, buf, sizeof(buf)) == 4)
			break;
		::close(conn);
		conn = -1;
	}
	if (conn < 0)
		return false;
	ok = ok && std::memcmp(buf, "ping", 4) == 0;
	ok = ok && ::write(conn, "pong", 4) == 4;
	std::memset(buf, 0, sizeof(buf));
	ok = ok && ::read(client_fd, buf, sizeof(buf)) == 4 && std::memcmp(buf, "pong", 4) == 0;
	::close(conn);
	return ok;
}

bool has_cloexec(int fd)
{
	const int f = ::fcntl(fd, F_GETFD);
	return f >= 0 && (f & FD_CLOEXEC) != 0;
}

bool is_blocking(int fd)
{
	const int f = ::fcntl(fd, F_GETFL);
	return f >= 0 && (f & O_NONBLOCK) == 0;
}

/* ---- parse_listen_endpoint ---- */

void test_parse_listen_endpoint()
{
	ListenEndpoint ep;
	std::string err;

	CHECK_EQ(parse_listen_endpoint("unix:/tmp/cinder.sock", 8080, ep, &err), 0);
	CHECK(ep.is_unix);
	CHECK_STR(ep.unix_path, "/tmp/cinder.sock");

	CHECK_EQ(parse_listen_endpoint("unix:relative.sock", 0, ep), 0);
	CHECK_STR(ep.unix_path, "relative.sock");

	/* Rejections */
	CHECK(parse_listen_endpoint("unix:", 0, ep, &err) < 0);
	CHECK(!err.empty());
	CHECK(parse_listen_endpoint("unix:/tmp/a b.sock", 0, ep) < 0);
	CHECK(parse_listen_endpoint("unix:/tmp/a\tb.sock", 0, ep) < 0);
	CHECK(parse_listen_endpoint("unix:/tmp/a\nb.sock", 0, ep) < 0);
	CHECK(parse_listen_endpoint(std::string_view("unix:/tmp/a\0b", 13), 0, ep) < 0);
	CHECK(parse_listen_endpoint("unix:/tmp/a\x7f", 0, ep) < 0);
	CHECK(parse_listen_endpoint("unix:/tmp/dir/", 0, ep) < 0);
	CHECK(parse_listen_endpoint("unix: /tmp/x", 0, ep) < 0);

	/* sun_path boundary */
	const std::string ok_path = "/" + std::string(kSunPathCap - 2u, 'a');
	CHECK_EQ(ok_path.size(), kSunPathCap - 1u);
	CHECK_EQ(parse_listen_endpoint("unix:" + ok_path, 0, ep), 0);
	CHECK_STR(ep.unix_path, ok_path);
	const std::string long_path = "/" + std::string(kSunPathCap - 1u, 'a');
	CHECK_EQ(long_path.size(), kSunPathCap);
	CHECK(parse_listen_endpoint("unix:" + long_path, 0, ep) < 0);

	/* Prefix is exact lowercase: anything else is a TCP host. */
	CHECK_EQ(parse_listen_endpoint("UNIX:/tmp/x", 80, ep), 0);
	CHECK(!ep.is_unix);
	CHECK_STR(ep.host, "UNIX:/tmp/x");

	/* TCP */
	CHECK_EQ(parse_listen_endpoint("  127.0.0.1\t", 9090, ep), 0);
	CHECK(!ep.is_unix);
	CHECK(ep.unix_path.empty());
	CHECK_STR(ep.host, "127.0.0.1");
	CHECK_EQ(ep.port, uint16_t(9090));
	CHECK_EQ(parse_listen_endpoint("", 1234, ep), 0);
	CHECK(ep.host.empty());
	CHECK_EQ(ep.port, uint16_t(1234));
	CHECK(parse_listen_endpoint("local\nhost", 80, ep) < 0);
	CHECK(parse_listen_endpoint(std::string_view("host\0x", 6), 80, ep) < 0);
	CHECK(parse_listen_endpoint("host\x7f", 80, ep) < 0);
}

/* ---- AF_UNIX bind ---- */

void test_unix_bind_basics()
{
	TempDir td;
	CHECK(!td.path.empty());
	const std::string path = td.join("s.sock");

	const mode_t before = ::umask(0);
	::umask(before);

	BoundListenSocket b;
	std::string err;
	CHECK_EQ(bind_listen_socket(unix_ep(path), 8, b, &err), 0);
	CHECK(b.fd >= 0);
	CHECK(b.is_unix);
	CHECK_STR(b.unix_path, path);
	CHECK(b.is_loopback);
	CHECK_EQ(b.bound_port, uint16_t(0));
	CHECK(has_cloexec(b.fd));

	struct stat st;
	CHECK(is_sock(path, &st));
	CHECK_EQ(static_cast<int>(st.st_mode & 0777), 0600);
	CHECK(st.st_dev == b.unix_dev);
	CHECK(st.st_ino == b.unix_ino);

	/* The process umask is restored after bind. */
	const mode_t after = ::umask(0);
	::umask(after);
	CHECK_EQ(static_cast<int>(after), static_cast<int>(before));

	/* Live connect + data exchange. */
	int cfd = connect_http_endpoint(unix_http(path), 2000, nullptr, &err);
	CHECK(cfd >= 0);
	if (cfd >= 0) {
		CHECK(exchange(b.fd, cfd));
		::close(cfd);
	}

	cleanup_listen_socket(b);
	CHECK(!exists(path));
	CHECK_EQ(b.fd, -1);
	CHECK(!b.is_unix);
	CHECK(b.unix_path.empty());
	CHECK(b.unix_ino == 0);
	CHECK(b.is_loopback);

	/* Cleanup of a reset struct is a no-op. */
	cleanup_listen_socket(b);
	BoundListenSocket empty;
	cleanup_listen_socket(empty);
}

void test_unix_bind_umask_independent()
{
	TempDir td;
	const std::string path = td.join("s.sock");
	const mode_t old = ::umask(0);
	BoundListenSocket b;
	CHECK_EQ(bind_listen_socket(unix_ep(path), 4, b), 0);
	::umask(old);
	struct stat st;
	CHECK(is_sock(path, &st));
	CHECK_EQ(static_cast<int>(st.st_mode & 0777), 0600);
	cleanup_listen_socket(b);
}

void test_unix_bind_live_server_rejected()
{
	TempDir td;
	const std::string path = td.join("s.sock");
	BoundListenSocket a;
	CHECK_EQ(bind_listen_socket(unix_ep(path), 4, a), 0);
	struct stat before;
	CHECK(is_sock(path, &before));

	BoundListenSocket b;
	std::string err;
	CHECK_EQ(bind_listen_socket(unix_ep(path), 4, b, &err), -EADDRINUSE);
	CHECK(!err.empty());
	CHECK_EQ(b.fd, -1);

	/* The live server's socket is untouched and still serves. */
	struct stat after;
	CHECK(is_sock(path, &after));
	CHECK(after.st_ino == before.st_ino);
	int cfd = connect_http_endpoint(unix_http(path), 2000, nullptr);
	CHECK(cfd >= 0);
	if (cfd >= 0) {
		CHECK(exchange(a.fd, cfd));
		::close(cfd);
	}
	cleanup_listen_socket(a);
	CHECK(!exists(path));
}

void test_unix_bind_stale_recovery()
{
	TempDir td;
	const std::string path = td.join("s.sock");

	/* Create a stale socket file: bind a socket and close it without unlinking. */
	{
		const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
		CHECK(fd >= 0);
		sockaddr_un sa;
		std::memset(&sa, 0, sizeof(sa));
		sa.sun_family = AF_UNIX;
		std::memcpy(sa.sun_path, path.c_str(), path.size());
		CHECK_EQ(::bind(fd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)), 0);
		::close(fd);
	}
	CHECK(is_sock(path));

	/* Also covers a socket that was bound and listened, then closed (server crash). */
	BoundListenSocket b;
	std::string err;
	CHECK_EQ(bind_listen_socket(unix_ep(path), 4, b, &err), 0);
	CHECK(b.fd >= 0);
	struct stat st;
	CHECK(is_sock(path, &st));
	CHECK_EQ(static_cast<int>(st.st_mode & 0777), 0600);
	int cfd = connect_http_endpoint(unix_http(path), 2000, nullptr);
	CHECK(cfd >= 0);
	if (cfd >= 0) {
		CHECK(exchange(b.fd, cfd));
		::close(cfd);
	}

	/* Crash simulation: drop the fd, leave the file behind, then recover again. */
	::close(b.fd);
	b.fd = -1;
	CHECK(is_sock(path));
	BoundListenSocket c;
	CHECK_EQ(bind_listen_socket(unix_ep(path), 4, c, &err), 0);
	CHECK(is_sock(path));
	cleanup_listen_socket(c);
	CHECK(!exists(path));
	/* The first (already crashed) owner no longer owns anything here. */
	b.fd = -1;
	cleanup_listen_socket(b);
}

void test_unix_bind_foreign_paths_rejected()
{
	TempDir td;

	/* Regular file */
	const std::string file = td.join("file");
	{
		FILE *f = std::fopen(file.c_str(), "w");
		CHECK(f != nullptr);
		if (f) {
			std::fputs("precious", f);
			std::fclose(f);
		}
	}
	BoundListenSocket b;
	std::string err;
	CHECK_EQ(bind_listen_socket(unix_ep(file), 4, b, &err), -EEXIST);
	CHECK(!err.empty());
	CHECK_EQ(b.fd, -1);
	struct stat st;
	CHECK(::lstat(file.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size == 8);

	/* Directory */
	const std::string dir = td.join("dir");
	CHECK_EQ(::mkdir(dir.c_str(), 0700), 0);
	CHECK_EQ(bind_listen_socket(unix_ep(dir), 4, b), -EEXIST);
	CHECK(::lstat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));

	/* Symlink to a regular file */
	const std::string link_file = td.join("link_file");
	CHECK_EQ(::symlink(file.c_str(), link_file.c_str()), 0);
	CHECK_EQ(bind_listen_socket(unix_ep(link_file), 4, b), -EEXIST);
	CHECK(::lstat(link_file.c_str(), &st) == 0 && S_ISLNK(st.st_mode));
	CHECK(::lstat(file.c_str(), &st) == 0 && S_ISREG(st.st_mode));

	/* Symlink to a live socket must not be followed, probed or unlinked. */
	const std::string live = td.join("live.sock");
	BoundListenSocket a;
	CHECK_EQ(bind_listen_socket(unix_ep(live), 4, a), 0);
	const std::string link_sock = td.join("link_sock");
	CHECK_EQ(::symlink(live.c_str(), link_sock.c_str()), 0);
	CHECK_EQ(bind_listen_socket(unix_ep(link_sock), 4, b), -EEXIST);
	CHECK(::lstat(link_sock.c_str(), &st) == 0 && S_ISLNK(st.st_mode));
	CHECK(is_sock(live));

	/* Dangling symlink */
	const std::string dangling = td.join("dangling");
	CHECK_EQ(::symlink(td.join("nowhere").c_str(), dangling.c_str()), 0);
	CHECK_EQ(bind_listen_socket(unix_ep(dangling), 4, b), -EEXIST);
	CHECK(::lstat(dangling.c_str(), &st) == 0 && S_ISLNK(st.st_mode));
	CHECK(!exists(td.join("nowhere")));
	cleanup_listen_socket(a);
}

void test_unix_bind_parent_checks()
{
	TempDir td;
	BoundListenSocket b;
	std::string err;

	CHECK_EQ(bind_listen_socket(unix_ep(td.join("missing/s.sock")), 4, b, &err), -ENOENT);
	CHECK(!err.empty());
	CHECK_EQ(b.fd, -1);

	const std::string file = td.join("notdir");
	{
		FILE *f = std::fopen(file.c_str(), "w");
		CHECK(f != nullptr);
		if (f)
			std::fclose(f);
	}
	CHECK_EQ(bind_listen_socket(unix_ep(file + "/s.sock"), 4, b, &err), -ENOTDIR);

	/* Over-long path never reaches bind(). */
	const std::string long_path = td.path + "/" + std::string(kSunPathCap, 'x');
	CHECK(bind_listen_socket(unix_ep(long_path), 4, b, &err) < 0);
	CHECK_EQ(b.fd, -1);

	/* Relative path in the current directory works. */
	char cwd[1024];
	CHECK(::getcwd(cwd, sizeof(cwd)) != nullptr);
	CHECK_EQ(::chdir(td.path.c_str()), 0);
	CHECK_EQ(bind_listen_socket(unix_ep("rel.sock"), 4, b), 0);
	CHECK(is_sock(td.join("rel.sock")));
	cleanup_listen_socket(b);
	CHECK(!exists(td.join("rel.sock")));
	CHECK_EQ(::chdir(cwd), 0);
}

void test_unix_cleanup_ownership()
{
	TempDir td;
	const std::string path = td.join("s.sock");

	/* Successor server replaced the path: the old owner's cleanup must leave it alone. */
	BoundListenSocket a;
	CHECK_EQ(bind_listen_socket(unix_ep(path), 4, a), 0);
	CHECK_EQ(::unlink(path.c_str()), 0); /* e.g. an operator or supervisor removed it */
	BoundListenSocket b;
	CHECK_EQ(bind_listen_socket(unix_ep(path), 4, b), 0);
	if (a.unix_ino == b.unix_ino && a.unix_dev == b.unix_dev) {
		std::fprintf(stderr, "SKIP successor identity check: inode number reused\n");
	} else {
		cleanup_listen_socket(a);
		CHECK(is_sock(path));
		int cfd = connect_http_endpoint(unix_http(path), 2000, nullptr);
		CHECK(cfd >= 0);
		if (cfd >= 0) {
			CHECK(exchange(b.fd, cfd));
			::close(cfd);
		}
		struct stat st;
		CHECK(is_sock(path, &st));
		CHECK(st.st_ino == b.unix_ino);
	}
	if (a.fd >= 0)
		cleanup_listen_socket(a);
	cleanup_listen_socket(b);
	CHECK(!exists(path));

	/* A regular file that replaced the socket is never removed. */
	BoundListenSocket c;
	CHECK_EQ(bind_listen_socket(unix_ep(path), 4, c), 0);
	CHECK_EQ(::unlink(path.c_str()), 0);
	{
		FILE *f = std::fopen(path.c_str(), "w");
		CHECK(f != nullptr);
		if (f)
			std::fclose(f);
	}
	cleanup_listen_socket(c);
	CHECK(exists(path));
	CHECK_EQ(c.fd, -1);
	::unlink(path.c_str());

	/* A symlink that replaced the socket is never removed. */
	BoundListenSocket d;
	CHECK_EQ(bind_listen_socket(unix_ep(path), 4, d), 0);
	CHECK_EQ(::unlink(path.c_str()), 0);
	CHECK_EQ(::symlink("/dev/null", path.c_str()), 0);
	cleanup_listen_socket(d);
	struct stat st;
	CHECK(::lstat(path.c_str(), &st) == 0 && S_ISLNK(st.st_mode));
}

void test_unix_concurrent_bind_permissions()
{
	TempDir td;
	constexpr int kN = 8;
	std::vector<BoundListenSocket> socks(kN);
	std::vector<int> rcs(kN, -1);
	std::vector<std::thread> threads;
	for (int i = 0; i < kN; ++i) {
		threads.emplace_back([&, i]() {
			const std::string p = td.join(("c" + std::to_string(i) + ".sock").c_str());
			rcs[i] = bind_listen_socket(unix_ep(p), 4, socks[i]);
		});
	}
	for (auto &t : threads)
		t.join();
	for (int i = 0; i < kN; ++i) {
		CHECK_EQ(rcs[i], 0);
		struct stat st;
		CHECK(is_sock(socks[i].unix_path, &st));
		CHECK_EQ(static_cast<int>(st.st_mode & 0777), 0600);
		cleanup_listen_socket(socks[i]);
		CHECK(!exists(td.join(("c" + std::to_string(i) + ".sock").c_str())));
	}
}

/* ---- TCP bind ---- */

void test_tcp_bind()
{
	ListenEndpoint ep;
	ep.host = "127.0.0.1";
	ep.port = 0;
	BoundListenSocket b;
	std::string err;
	CHECK_EQ(bind_listen_socket(ep, 8, b, &err), 0);
	CHECK(b.fd >= 0);
	CHECK(!b.is_unix);
	CHECK(b.unix_path.empty());
	CHECK(b.bound_port != 0u);
	CHECK(b.is_loopback);
	CHECK(has_cloexec(b.fd));

	HttpEndpoint he;
	CHECK_EQ(parse_http_endpoint("http://127.0.0.1:" + std::to_string(b.bound_port) + "/", he),
	         0);
	const int cfd = connect_http_endpoint(he, 2000, nullptr, &err);
	CHECK(cfd >= 0);
	if (cfd >= 0) {
		CHECK(has_cloexec(cfd));
		CHECK(is_blocking(cfd));
		CHECK(exchange(b.fd, cfd));
		::close(cfd);
	}

	/* A second bind to the same live port fails. */
	ListenEndpoint ep2;
	ep2.host = "127.0.0.1";
	ep2.port = b.bound_port;
	BoundListenSocket b2;
	CHECK(bind_listen_socket(ep2, 8, b2, &err) < 0);
	CHECK_EQ(b2.fd, -1);

	cleanup_listen_socket(b);
	CHECK_EQ(b.fd, -1);
	CHECK_EQ(b.bound_port, uint16_t(0));
}

void test_tcp_bind_loopback_classification()
{
	struct Case {
		const char *host;
		bool want_loopback;
	};
	const Case cases[] = {
		{"", true},
		{"localhost", true},
		{"127.0.0.1", true},
		{"0.0.0.0", false},
	};
	for (const Case &c : cases) {
		ListenEndpoint ep;
		ep.host = c.host;
		BoundListenSocket b;
		std::string err;
		const int rc = bind_listen_socket(ep, 4, b, &err);
		if (rc != 0)
			std::fprintf(stderr, "bind failed for host '%s': %s\n", c.host,
			             err.c_str());
		CHECK_EQ(rc, 0);
		if (rc == 0) {
			CHECK_EQ(b.is_loopback, c.want_loopback);
			CHECK(b.bound_port != 0u);
		}
		cleanup_listen_socket(b);
	}

	/* IPv6 loopback (skipped when the host has no IPv6 loopback). */
	for (const char *h : {"::1", "[::1]"}) {
		ListenEndpoint ep;
		ep.host = h;
		BoundListenSocket b;
		const int rc = bind_listen_socket(ep, 4, b);
		if (rc == 0) {
			CHECK(b.is_loopback);
			CHECK(b.bound_port != 0u);
			cleanup_listen_socket(b);
		} else {
			std::fprintf(stderr, "SKIP IPv6 bind '%s': rc=%d\n", h, rc);
		}
	}

	/* Unresolvable host fails cleanly. */
	ListenEndpoint bad;
	bad.host = "no-such-host.invalid";
	BoundListenSocket b;
	std::string err;
	CHECK(bind_listen_socket(bad, 4, b, &err) < 0);
	CHECK(!err.empty());
	CHECK_EQ(b.fd, -1);
}

/* ---- parse_http_endpoint / normalize / is_local ---- */

void test_parse_http_endpoint_tcp()
{
	HttpEndpoint ep;
	std::string err;

	CHECK_EQ(parse_http_endpoint("http://example.com", ep, &err), 0);
	CHECK(!ep.is_unix);
	CHECK_STR(ep.host, "example.com");
	CHECK_STR(ep.port_str, "80");
	CHECK_STR(ep.host_header, "example.com");
	CHECK_STR(ep.path, "/");

	CHECK_EQ(parse_http_endpoint("http://127.0.0.1:8080/v1/models?x=1", ep), 0);
	CHECK_STR(ep.host, "127.0.0.1");
	CHECK_STR(ep.port_str, "8080");
	CHECK_STR(ep.host_header, "127.0.0.1:8080");
	CHECK_STR(ep.path, "/v1/models?x=1");

	CHECK_EQ(parse_http_endpoint("http://localhost:1/", ep), 0);
	CHECK_STR(ep.port_str, "1");
	CHECK_EQ(parse_http_endpoint("http://localhost:65535", ep), 0);
	CHECK_STR(ep.port_str, "65535");

	CHECK_EQ(parse_http_endpoint("http://host?q=1", ep), 0);
	CHECK_STR(ep.path, "/?q=1");
	CHECK_EQ(parse_http_endpoint("http://host/a/b#frag", ep), 0);
	CHECK_STR(ep.path, "/a/b");

	CHECK_EQ(parse_http_endpoint("http://[::1]:9000/x", ep), 0);
	CHECK_STR(ep.host, "::1");
	CHECK_STR(ep.port_str, "9000");
	CHECK_STR(ep.host_header, "[::1]:9000");
	CHECK_STR(ep.path, "/x");
	CHECK_EQ(parse_http_endpoint("http://[::1]", ep), 0);
	CHECK_STR(ep.host_header, "[::1]");
	CHECK_STR(ep.port_str, "80");

	CHECK_EQ(parse_http_endpoint("HTTP://Example.com:81/", ep), 0);
	CHECK_STR(ep.host, "Example.com");

	/* Rejections */
	const char *bad[] = {
		"",
		"http://",
		"http:///path",
		"http://:80/",
		"http://host:/",
		"http://host:0/",
		"http://host:65536/",
		"http://host:99999999999999999999/",
		"http://host:-1/",
		"http://host:8a/",
		"http://us@host/",
		"http://ho st/",
		"http://host/pa th",
		"http://host/\x01",
		"http://host/\x7f",
		"http://[::1/",
		"http://[::1]x/",
		"http://[::1]:/",
		"http://a:b:c/",
		"http://ho%73t/",
		"https://example.com/",
		"ftp://example.com/",
		"example.com",
		"/tmp/sock",
	};
	for (const char *u : bad) {
		const int rc = parse_http_endpoint(u, ep, &err);
		if (rc >= 0)
			std::fprintf(stderr, "unexpectedly accepted: [%s]\n", u);
		CHECK(rc < 0);
	}
	CHECK(parse_http_endpoint(std::string_view("http://host/\0x", 14), ep) < 0);
}

void test_parse_http_endpoint_unix()
{
	HttpEndpoint ep;
	std::string err;

	CHECK_EQ(parse_http_endpoint("unix:/tmp/a.sock", ep, &err), 0);
	CHECK(ep.is_unix);
	CHECK_STR(ep.unix_path, "/tmp/a.sock");
	CHECK_STR(ep.host_header, "localhost");
	CHECK_STR(ep.path, "/");

	CHECK_EQ(parse_http_endpoint("http+unix://%2Ftmp%2Fa.sock", ep), 0);
	CHECK(ep.is_unix);
	CHECK_STR(ep.unix_path, "/tmp/a.sock");
	CHECK_STR(ep.host_header, "localhost");
	CHECK_STR(ep.path, "/");

	CHECK_EQ(parse_http_endpoint("http+unix://%2Ftmp%2Fa.sock/v1/models?x=1", ep), 0);
	CHECK_STR(ep.unix_path, "/tmp/a.sock");
	CHECK_STR(ep.path, "/v1/models?x=1");

	CHECK_EQ(parse_http_endpoint("http+unix://%2ftmp%2fa%20b.sock/", ep), 0);
	CHECK_STR(ep.unix_path, "/tmp/a b.sock");
	CHECK_STR(ep.path, "/");

	CHECK_EQ(parse_http_endpoint("http+unix://%2Ftmp%2Fa.sock?q=1", ep), 0);
	CHECK_STR(ep.path, "/?q=1");

	CHECK_EQ(parse_http_endpoint("HTTP+UNIX://%2Ftmp%2Fa.sock", ep), 0);
	CHECK(ep.is_unix);

	/* sun_path boundary through percent-decoding */
	const std::string ok_path = "/" + std::string(kSunPathCap - 2u, 'a');
	CHECK_EQ(parse_http_endpoint("http+unix://%2F" + std::string(kSunPathCap - 2u, 'a'), ep),
	         0);
	CHECK_STR(ep.unix_path, ok_path);
	CHECK(parse_http_endpoint("http+unix://%2F" + std::string(kSunPathCap - 1u, 'a'), ep) < 0);
	CHECK(parse_http_endpoint("unix:" + ok_path + "a", ep) < 0);
	CHECK_EQ(parse_http_endpoint("unix:" + ok_path, ep), 0);

	const char *bad[] = {
		"unix:",
		"http+unix://",
		"http+unix:///tmp/a.sock",
		"http+unix://%2Ftmp%2Fa.sock%",
		"http+unix://%2Ftmp%2Fa.sock%2",
		"http+unix://%2Ftmp%2Fa.sock%zz",
		"http+unix://%2Ftmp%2Fa.sock%2g",
		"http+unix://%00",
		"http+unix://%2Ftmp%00x",
		"http+unix://%2Ftmp%0Ax",
		"http+unix://%2Ftmp%1Fx",
		"http+unix://%2Ftmp%7Fx",
		"http+unix://%2Ftmp%2Fa b",
		"http+unix://%2Ftmp%2Fa.sock/pa th",
		"unix:/tmp/a b",
		"unix:/tmp/a\tb",
		"unix:/tmp/a\x01",
	};
	for (const char *u : bad) {
		const int rc = parse_http_endpoint(u, ep, &err);
		if (rc >= 0)
			std::fprintf(stderr, "unexpectedly accepted: [%s]\n", u);
		CHECK(rc < 0);
	}
	CHECK(parse_http_endpoint(std::string_view("unix:/tmp/a\0b", 13), ep) < 0);
}

void test_normalize_http_base_url()
{
	std::string out;
	std::string err;

	CHECK_EQ(normalize_http_base_url("unix:/path/to/sock", out, &err), 0);
	CHECK_STR(out, "http+unix://%2Fpath%2Fto%2Fsock");
	CHECK_EQ(normalize_http_base_url("unix:/path/to/sock/", out), 0);
	CHECK_STR(out, "http+unix://%2Fpath%2Fto%2Fsock");
	CHECK_EQ(normalize_http_base_url("unix:/tmp/a%b.sock", out), 0);
	CHECK_STR(out, "http+unix://%2Ftmp%2Fa%25b.sock");
	CHECK_EQ(normalize_http_base_url("unix:rel/s.sock", out), 0);
	CHECK_STR(out, "http+unix://rel%2Fs.sock");

	CHECK_EQ(normalize_http_base_url("http+unix://%2Ftmp%2Fs.sock", out), 0);
	CHECK_STR(out, "http+unix://%2Ftmp%2Fs.sock");
	CHECK_EQ(normalize_http_base_url("http+unix://%2Ftmp%2Fs.sock/", out), 0);
	CHECK_STR(out, "http+unix://%2Ftmp%2Fs.sock");

	CHECK_EQ(normalize_http_base_url("http://127.0.0.1:8080", out), 0);
	CHECK_STR(out, "http://127.0.0.1:8080");
	CHECK_EQ(normalize_http_base_url("http://127.0.0.1:8080/", out), 0);
	CHECK_STR(out, "http://127.0.0.1:8080");
	CHECK_EQ(normalize_http_base_url("http://localhost", out), 0);
	CHECK_STR(out, "http://localhost");
	CHECK_EQ(normalize_http_base_url("http://host:80/base/", out), 0);
	CHECK_STR(out, "http://host:80/base");
	CHECK_EQ(normalize_http_base_url("HTTP://Host:80/", out), 0);
	CHECK_STR(out, "http://Host:80");

	/* The normalized form round-trips through parse_http_endpoint to the same socket. */
	HttpEndpoint ep;
	CHECK_EQ(normalize_http_base_url("unix:/tmp/a b.sock", out), -EINVAL);
	CHECK_EQ(normalize_http_base_url("unix:/tmp/a.sock", out), 0);
	CHECK_EQ(parse_http_endpoint(out, ep), 0);
	CHECK_STR(ep.unix_path, "/tmp/a.sock");

	/* Failure leaves the output empty. */
	const char *bad[] = {
		"",
		"unix:",
		"unix:/",
		"unix:///",
		"http://",
		"http:///",
		"http+unix://",
		"http+unix://%zz",
		"http://host:0",
		"http://host:70000/",
		"https://host",
		"host:8080",
		"http://ho st",
		" http://host",
		"http://host/\x01",
	};
	for (const char *u : bad) {
		out = "stale";
		const int rc = normalize_http_base_url(u, out, &err);
		if (rc >= 0)
			std::fprintf(stderr, "unexpectedly accepted: [%s]\n", u);
		CHECK(rc < 0);
		CHECK(out.empty());
	}
	out = "stale";
	CHECK(normalize_http_base_url("unix:" + std::string(kSunPathCap, 'a'), out) < 0);
	CHECK(out.empty());
}

void test_is_local_http_endpoint()
{
	struct Case {
		const char *url;
		bool local;
	};
	const Case cases[] = {
		{"http://localhost:1", true},
		{"http://LOCALHOST", true},
		{"http://127.0.0.1:8080", true},
		{"http://127.1.2.3", true},
		{"http://[::1]:80", true},
		{"unix:/tmp/s.sock", true},
		{"http+unix://%2Ftmp%2Fs.sock", true},
		{"http://example.com", false},
		{"http://0.0.0.0", false},
		{"http://10.0.0.1", false},
		{"http://128.0.0.1", false},
		{"http://127.evil.example.com", false},
		{"http://localhost.evil.example.com", false},
		{"http://[::2]", false},
		{"http://192.168.1.10:8080", false},
	};
	for (const Case &c : cases) {
		HttpEndpoint ep;
		CHECK_EQ(parse_http_endpoint(c.url, ep), 0);
		if (is_local_http_endpoint(ep) != c.local)
			std::fprintf(stderr, "is_local mismatch for %s\n", c.url);
		CHECK_EQ(is_local_http_endpoint(ep), c.local);
	}
}

/* ---- connect ---- */

void test_connect_errors_and_cancel()
{
	TempDir td;
	std::string err;

	/* Missing unix socket */
	HttpEndpoint missing = unix_http(td.join("nope.sock"));
	CHECK_EQ(connect_http_endpoint(missing, 500, nullptr, &err), -ENOENT);
	CHECK(!err.empty());

	/* Closed TCP port: bind then release a port. */
	ListenEndpoint le;
	le.host = "127.0.0.1";
	BoundListenSocket b;
	CHECK_EQ(bind_listen_socket(le, 4, b), 0);
	const uint16_t port = b.bound_port;
	cleanup_listen_socket(b);
	HttpEndpoint closed;
	CHECK_EQ(parse_http_endpoint("http://127.0.0.1:" + std::to_string(port), closed), 0);
	CHECK_EQ(connect_http_endpoint(closed, 500, nullptr, &err), -ECONNREFUSED);

	/* Stale socket file with no listener */
	const std::string stale = td.join("stale.sock");
	{
		const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
		sockaddr_un sa;
		std::memset(&sa, 0, sizeof(sa));
		sa.sun_family = AF_UNIX;
		std::memcpy(sa.sun_path, stale.c_str(), stale.size());
		CHECK_EQ(::bind(fd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)), 0);
		::close(fd);
	}
	CHECK_EQ(connect_http_endpoint(unix_http(stale), 500, nullptr, &err), -ECONNREFUSED);

	/* Cancel flag set up front wins, even against a live server. */
	BoundListenSocket live;
	CHECK_EQ(bind_listen_socket(unix_ep(td.join("live.sock")), 4, live), 0);
	volatile sig_atomic_t cancel = 1;
	CHECK_EQ(connect_http_endpoint(unix_http(live.unix_path), 1000, &cancel, &err), -ECANCELED);
	CHECK(!err.empty());
	cancel = 0;
	int fd = connect_http_endpoint(unix_http(live.unix_path), 1000, &cancel, &err);
	CHECK(fd >= 0);
	if (fd >= 0)
		::close(fd);
	cleanup_listen_socket(live);

	le.port = 0;
	BoundListenSocket tcp;
	CHECK_EQ(bind_listen_socket(le, 4, tcp), 0);
	HttpEndpoint tcp_ep;
	CHECK_EQ(parse_http_endpoint("http://127.0.0.1:" + std::to_string(tcp.bound_port), tcp_ep),
	         0);
	cancel = 1;
	CHECK_EQ(connect_http_endpoint(tcp_ep, 1000, &cancel, &err), -ECANCELED);
	cancel = 0;
	fd = connect_http_endpoint(tcp_ep, -1, &cancel, &err);
	CHECK(fd >= 0);
	if (fd >= 0)
		::close(fd);
	cleanup_listen_socket(tcp);
}

/* Connects to a TEST-NET-1 address (RFC 5737) that never answers, so the
 * non-blocking connect stays pending until the timeout or the cancel flag.
 * Skips (does not fail) when the host answers immediately, e.g. a sandbox or
 * VPN with no default route returning ENETUNREACH. */
void test_connect_timeout_and_async_cancel()
{
	HttpEndpoint ep;
	CHECK_EQ(parse_http_endpoint("http://192.0.2.1:9", ep), 0);
	std::string err;

	using clock = std::chrono::steady_clock;
	const auto t0 = clock::now();
	const int rc = connect_http_endpoint(ep, 300, nullptr, &err);
	const auto elapsed =
		std::chrono::duration_cast<std::chrono::milliseconds>(clock::now() - t0).count();
	if (rc != -ETIMEDOUT) {
		std::fprintf(stderr, "SKIP timeout/cancel test: unroutable connect returned %d\n",
		             rc);
		if (rc >= 0)
			::close(rc);
		return;
	}
	CHECK(elapsed >= 250);
	CHECK(elapsed < 2000);
	CHECK(!err.empty());

	static volatile sig_atomic_t cancel;
	cancel = 0;
	std::thread t([] {
		std::this_thread::sleep_for(std::chrono::milliseconds(120));
		cancel = 1;
	});
	const auto t1 = clock::now();
	const int rc2 = connect_http_endpoint(ep, 10000, &cancel, &err);
	const auto elapsed2 =
		std::chrono::duration_cast<std::chrono::milliseconds>(clock::now() - t1).count();
	t.join();
	CHECK_EQ(rc2, -ECANCELED);
	CHECK(elapsed2 >= 100);
	CHECK(elapsed2 < 2000);
}

} /* namespace */

int main()
{
	::signal(SIGPIPE, SIG_IGN);
	test_parse_listen_endpoint();
	test_unix_bind_basics();
	test_unix_bind_umask_independent();
	test_unix_bind_live_server_rejected();
	test_unix_bind_stale_recovery();
	test_unix_bind_foreign_paths_rejected();
	test_unix_bind_parent_checks();
	test_unix_cleanup_ownership();
	test_unix_concurrent_bind_permissions();
	test_tcp_bind();
	test_tcp_bind_loopback_classification();
	test_parse_http_endpoint_tcp();
	test_parse_http_endpoint_unix();
	test_normalize_http_base_url();
	test_is_local_http_endpoint();
	test_connect_errors_and_cancel();
	test_connect_timeout_and_async_cancel();
	{
		ListenEndpoint ep;
		std::string err;
		CHECK_EQ(parse_listen_endpoint("bad\x80host", 18080, ep, &err), -EINVAL);
		CHECK(is_loopback_host_address("127.0.0.2"));
		CHECK(is_loopback_host_address("[::1]"));
		CHECK(is_loopback_host_address("::ffff:127.0.0.1"));
		CHECK(!is_loopback_host_address("127.evil.example.com"));
	}

	if (g_failures != 0) {
		std::fprintf(stderr, "test_net_socket: %d failure(s)\n", g_failures);
		return 1;
	}
	std::puts("test_net_socket: all tests passed");
	return 0;
}
