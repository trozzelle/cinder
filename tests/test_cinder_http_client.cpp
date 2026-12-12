/*
 * Cinder CLI unit tests: tests/test_cinder_http_client.cpp
 *
 * Offline loopback tests for cinder_http_client (GET, POST JSON, Bearer auth,
 * Content-Length + chunked SSE streaming, early stop, non-2xx errors, timeout,
 * cancellation, ManagedServeProcess crash detection) and KeepAwakeGuard RAII.
 */

#include "cli/cinder_http_client.h"
#include "cli/cinder_power.h"

#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder::cli;

namespace {

struct MockTcpServer {
	int                                         listen_fd = -1;
	uint16_t                                    port      = 0u;
	std::thread                                 worker;
	std::function<void(int, const std::string &)> handler;

	MockTcpServer(std::function<void(int, const std::string &)> h) : handler(std::move(h))
	{
		listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(listen_fd >= 0);
		int one = 1;
		(void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		struct sockaddr_in addr{};
		addr.sin_family      = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		addr.sin_port        = htons(0);
		assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
		socklen_t len = sizeof(addr);
		assert(::getsockname(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), &len) == 0);
		port = ntohs(addr.sin_port);
		assert(::listen(listen_fd, 4) == 0);

		worker = std::thread([this]() {
			const int cfd = ::accept(listen_fd, nullptr, nullptr);
			if (cfd < 0)
				return;
			std::string req;
			char buf[4096];
			size_t header_end = std::string::npos;
			size_t content_len = 0u;
			while (true) {
				const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
				if (n <= 0)
					break;
				req.append(buf, static_cast<size_t>(n));
				if (header_end == std::string::npos) {
					header_end = req.find("\r\n\r\n");
					if (header_end != std::string::npos) {
						const std::string hdrs = req.substr(0u, header_end);
						const size_t cl = hdrs.find("Content-Length:");
						if (cl != std::string::npos)
							content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl + 15, nullptr, 10));
					}
				}
				if (header_end != std::string::npos && req.size() >= header_end + 4u + content_len)
					break;
			}
			handler(cfd, req);
			::close(cfd);
		});
	}

	~MockTcpServer()
	{
		if (listen_fd >= 0) {
			::shutdown(listen_fd, SHUT_RDWR);
			::close(listen_fd);
		}
		if (worker.joinable())
			worker.join();
	}

	std::string url(const std::string &path) const
	{
		return "http://127.0.0.1:" + std::to_string(port) + path;
	}
};

void write_all(int fd, const std::string &s)
{
	size_t off = 0u;
	while (off < s.size()) {
		const ssize_t n = ::send(fd, s.data() + off, s.size() - off, 0);
		if (n <= 0)
			break;
		off += static_cast<size_t>(n);
	}
}

void test_http_get_with_bearer()
{
	std::string captured_req;
	MockTcpServer srv([&](int cfd, const std::string &req) {
		captured_req = req;
		const std::string body = R"({"ok":true,"id":"m1"})";
		const std::string resp =
			"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
		write_all(cfd, resp);
	});

	HttpRequestOptions opts;
	opts.bearer_token = "secret-token-42";
	HttpResponse resp;
	std::string err;
	const int rc = http_get(srv.url("/v1/models"), opts, resp, &err);
	assert(rc == 0);
	assert(resp.status == 200);
	assert(resp.body == R"({"ok":true,"id":"m1"})");
	assert(captured_req.find("Authorization: Bearer secret-token-42\r\n") != std::string::npos);
	assert(captured_req.find("GET /v1/models HTTP/1.1\r\n") == 0u);
}

void test_http_post_json_chunked()
{
	std::string captured_req;
	MockTcpServer srv([&](int cfd, const std::string &req) {
		captured_req = req;
		const std::string resp =
			"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
			"7\r\n{\"res\":\r\n"
			"4\r\n123}\r\n"
			"0\r\n\r\n";
		write_all(cfd, resp);
	});

	HttpRequestOptions opts;
	HttpResponse resp;
	std::string err;
	const int rc = http_post_json(srv.url("/v1/test"), R"({"x":1})", opts, resp, &err);
	assert(rc == 0);
	assert(resp.status == 200);
	assert(resp.body == R"({"res":123})");
	assert(captured_req.find(R"({"x":1})") != std::string::npos);
}

void test_http_post_sse_content_length_and_done()
{
	MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
		const std::string sse =
			": keep-alive\n\n"
			"data: {\"n\":1}\n\n"
			"data: line1\ndata: line2\n\n"
			"data: [DONE]\n\n"
			"data: {\"should_not_appear\":true}\n\n";
		const std::string resp =
			"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: " +
			std::to_string(sse.size()) + "\r\nConnection: close\r\n\r\n" + sse;
		write_all(cfd, resp);
	});

	std::vector<std::string> events;
	int status = 0;
	std::string err;
	const int rc = http_post_sse(
		srv.url("/v1/completions"),
		R"({"stream":true})",
		HttpRequestOptions{},
		status,
		[&](std::string_view ev) {
			events.emplace_back(ev);
			return true;
		},
		&err);
	assert(rc == 0);
	assert(status == 200);
	assert(events.size() == 2u);
	assert(events[0] == R"({"n":1})");
	assert(events[1] == "line1\nline2");
}

void test_http_post_sse_chunked_and_early_stop()
{
	MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
		const std::string c1 = "data: one\r\n\r\n";
		const std::string c2 = "data: two\r\n\r\ndata: three\r\n\r\n";
		auto hex = [](size_t n) {
			char b[32];
			std::snprintf(b, sizeof(b), "%zx", n);
			return std::string(b);
		};
		const std::string resp =
			"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n" +
			hex(c1.size()) + "\r\n" + c1 + "\r\n" +
			hex(c2.size()) + "\r\n" + c2 + "\r\n" +
			"0\r\n\r\n";
		write_all(cfd, resp);
	});

	std::vector<std::string> events;
	int status = 0;
	std::string err;
	const int rc = http_post_sse(
		srv.url("/v1/completions"),
		"{}",
		HttpRequestOptions{},
		status,
		[&](std::string_view ev) {
			events.emplace_back(ev);
			return events.size() < 2u; /* stop after second event */
		},
		&err);
	assert(rc == 0);
	assert(status == 200);
	assert(events.size() == 2u);
	assert(events[0] == "one");
	assert(events[1] == "two");
}

void test_http_post_sse_non_2xx_status()
{
	MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
		const std::string body = R"({"error":"not found"})";
		const std::string resp =
			"HTTP/1.1 404 Not Found\r\nContent-Length: " + std::to_string(body.size()) +
			"\r\nConnection: close\r\n\r\n" + body;
		write_all(cfd, resp);
	});

	int status = 0;
	std::string err;
	const int rc = http_post_sse(
		srv.url("/v1/completions"),
		"{}",
		HttpRequestOptions{},
		status,
		[](std::string_view) { return true; },
		&err);
	assert(rc == -EIO);
	assert(status == 404);
	assert(err.find("404") != std::string::npos);
}

void test_timeout_and_cancel()
{
	std::atomic<bool> release_srv{false};
	MockTcpServer srv([&](int /*cfd*/, const std::string & /*req*/) {
		while (!release_srv.load())
			::usleep(10000);
	});

	HttpRequestOptions opts;
	opts.timeout_ms = 120;
	HttpResponse resp;
	std::string err;
	const int rc = http_get(srv.url("/slow"), opts, resp, &err);
	release_srv.store(true);
	assert(rc == -ETIMEDOUT);

	volatile sig_atomic_t cancelled = 1;
	HttpRequestOptions copts;
	copts.cancel_flag = &cancelled;
	const int crc = http_get("http://127.0.0.1:1/cancelled", copts, resp, &err);
	assert(crc == -ECANCELED);
}

void test_keep_awake_guard_raii()
{
	KeepAwakeGuard guard;
	assert(!guard.active());
	std::string err;
	const bool ok = guard.acquire("cinder unit test", &err);
#ifdef __APPLE__
	assert(ok);
	assert(guard.active());
#else
	(void)ok;
#endif
	guard.release();
	assert(!guard.active());
	guard.release(); /* idempotent */
	assert(!guard.active());
}

void test_managed_serve_crash_fast_fail()
{
	char tmpl[] = "/tmp/cinder_fake_serve_XXXXXX";
	const int fd = ::mkstemp(tmpl);
	assert(fd >= 0);
	const std::string script = "#!/bin/sh\necho 'simulated startup failure' >&2\nexit 7\n";
	assert(::write(fd, script.data(), script.size()) == static_cast<ssize_t>(script.size()));
	::close(fd);
	assert(::chmod(tmpl, 0755) == 0);

	InstallPaths paths;
	ManagedServeConfig cfg;
	cfg.model_path          = "/nonexistent/model.gguf";
	cfg.startup_timeout_sec = 5u;
	cfg.server_bin_override = tmpl;

	ManagedServeProcess proc;
	std::string err;
	const int rc = proc.start(paths, cfg, &err);
	::unlink(tmpl);

	assert(rc == -ECHILD);
	assert(!proc.running());
	assert(err.find("exit code 7") != std::string::npos);
	assert(err.find("simulated startup failure") != std::string::npos);
}

void test_http_post_sse_truncated_chunked_and_missing_done()
{
	/* Truncated chunked stream (closed before 0\r\n\r\n terminator) -> -ECONNRESET. */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string c1 = "data: {\"ok\":1}\n\n";
			char hex[32];
			std::snprintf(hex, sizeof(hex), "%zx", c1.size());
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n" +
				std::string(hex) + "\r\n" + c1 + "\r\n"; /* missing 0\r\n\r\n */
			write_all(cfd, resp);
		});
		int status = 0;
		std::string err;
		const int rc = http_post_sse(srv.url("/sse"), "{}", HttpRequestOptions{}, status,
					     [](std::string_view) { return true; }, &err);
		assert(rc == -ECONNRESET);
		assert(status == 200);
	}

	/* Content-Length satisfied but missing [DONE] marker -> -ECONNRESET. */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string sse = "data: {\"ok\":1}\n\n";
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: " +
				std::to_string(sse.size()) + "\r\nConnection: close\r\n\r\n" + sse;
			write_all(cfd, resp);
		});
		int status = 0;
		std::string err;
		const int rc = http_post_sse(srv.url("/sse"), "{}", HttpRequestOptions{}, status,
					     [](std::string_view) { return true; }, &err);
		assert(rc == -ECONNRESET);
	}

	/* Mid-stream SSE cancellation -> -ECANCELED. */
	{
		std::atomic<bool> release_srv{false};
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string hdr =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
				"data: {\"n\":1}\n\n";
			write_all(cfd, hdr);
			while (!release_srv.load())
				::usleep(10000);
		});
		volatile sig_atomic_t cancel = 0;
		HttpRequestOptions opts;
		opts.timeout_ms  = 5000;
		opts.cancel_flag = &cancel;
		std::thread killer([&]() {
			::usleep(80000);
			cancel = 1;
		});
		int status = 0;
		std::string err;
		const int rc = http_post_sse(srv.url("/sse"), "{}", opts, status,
					     [](std::string_view) { return true; }, &err);
		release_srv.store(true);
		killer.join();
		assert(rc == -ECANCELED);
	}
}

} /* namespace */

int main()
{
	test_http_get_with_bearer();
	test_http_post_json_chunked();
	test_http_post_sse_content_length_and_done();
	test_http_post_sse_chunked_and_early_stop();
	test_http_post_sse_non_2xx_status();
	test_timeout_and_cancel();
	test_keep_awake_guard_raii();
	test_managed_serve_crash_fast_fail();
	test_http_post_sse_truncated_chunked_and_missing_done();
	std::printf("test_cinder_http_client: ALL PASSED\n");
	return 0;
}
