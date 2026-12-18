/*
 * Cinder CLI unit tests: tests/test_cinder_http_client.cpp
 *
 * Offline loopback tests for cinder_http_client (GET, POST JSON, Bearer auth,
 * Content-Length + chunked SSE streaming, early stop, non-2xx errors, timeout,
 * cancellation, ManagedServeProcess crash detection) and KeepAwakeGuard RAII.
 */

#include "cli/cinder_http_client.h"
#include "cli/cinder_power.h"
#include "net_socket.h"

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
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder::cli;

namespace {

struct UnixTag {
};

struct MockTcpServer {
	int                                         listen_fd = -1;
	uint16_t                                    port      = 0u;
	std::string sock_dir;  /* AF_UNIX only */
	std::string sock_path; /* AF_UNIX only */
	std::thread                                 worker;
	std::function<void(int, const std::string &)> handler;

	/* AF_UNIX variant listening on <tmpdir>/s.sock. */
	MockTcpServer(UnixTag, std::function<void(int, const std::string &)> h)
	    : handler(std::move(h))
	{
		char tmpl[] = "/tmp/cndr_hc_XXXXXX";
		const char *dir = ::mkdtemp(tmpl);
		assert(dir != nullptr);
		sock_dir = dir;
		sock_path = sock_dir + "/s.sock";
		listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
		assert(listen_fd >= 0);
		struct sockaddr_un addr = {};
		addr.sun_family = AF_UNIX;
		assert(sock_path.size() < sizeof(addr.sun_path));
		std::strcpy(addr.sun_path, sock_path.c_str());
		assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr),
		              sizeof(addr)) == 0);
		assert(::listen(listen_fd, 4) == 0);
		start_worker();
	}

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
		start_worker();
	}

	void start_worker()
	{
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
		if (!sock_path.empty()) {
			(void)::unlink(sock_path.c_str());
			(void)::rmdir(sock_dir.c_str());
		}
	}

	std::string url(const std::string &path) const
	{
		return "http://127.0.0.1:" + std::to_string(port) + path;
	}

	/* "unix:<path>" form, normalized into the base URL CLI commands use. */
	std::string normalized_unix_base() const
	{
		std::string out;
		std::string err;
		const int rc = cinder::normalize_http_base_url("unix:" + sock_path, out, &err);
		assert(rc == 0);
		(void)rc;
		return out;
	}

	/* Raw "http+unix://<pct-encoded-path>" form (as users can type it). */
	std::string encoded_unix_base() const
	{
		std::string enc;
		static const char kHex[] = "0123456789ABCDEF";
		for (unsigned char c : sock_path) {
			const bool unreserved = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') ||
			                        (c >= 'a' && c <= 'z') || c == '-' || c == '.' ||
			                        c == '_' || c == '~';
			if (unreserved) {
				enc.push_back(static_cast<char>(c));
			} else {
				enc.push_back('%');
				enc.push_back(kHex[c >> 4]);
				enc.push_back(kHex[c & 0xf]);
			}
		}
		return "http+unix://" + enc;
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

void test_unix_socket_get_post_sse()
{
	const std::string body_json = R"({"ok":true,"transport":"unix"})";
	const std::string sse = "data: {\"n\":1}\n\ndata: [DONE]\n\n";

	for (const bool encoded : {false, true}) {
		/* One accepted connection per request: spin up a fresh server per call. */
		auto base_of = [&](const MockTcpServer &s) {
			return encoded ? s.encoded_unix_base() : s.normalized_unix_base();
		};

		{
			std::string captured;
			MockTcpServer srv(UnixTag{}, [&](int cfd, const std::string &req) {
				captured = req;
				write_all(cfd, "HTTP/1.1 200 OK\r\nContent-Length: " +
				                       std::to_string(body_json.size()) +
				                       "\r\nConnection: close\r\n\r\n" + body_json);
			});
			HttpRequestOptions opts;
			opts.bearer_token = "tok";
			HttpResponse resp;
			std::string err;
			assert(http_get(base_of(srv) + "/v1/models", opts, resp, &err) == 0);
			assert(resp.status == 200);
			assert(resp.body == body_json);
			assert(captured.find("GET /v1/models HTTP/1.1\r\n") == 0u);
			assert(captured.find("Host: localhost\r\n") != std::string::npos);
			assert(captured.find("Authorization: Bearer tok\r\n") != std::string::npos);
		}
		{
			std::string captured;
			MockTcpServer srv(UnixTag{}, [&](int cfd, const std::string &req) {
				captured = req;
				write_all(cfd, "HTTP/1.1 200 OK\r\nContent-Length: " +
				                       std::to_string(body_json.size()) +
				                       "\r\nConnection: close\r\n\r\n" + body_json);
			});
			HttpResponse resp;
			std::string err;
			assert(http_post_json(base_of(srv) + "/v1/test", R"({"x":1})",
			                      HttpRequestOptions{}, resp, &err) == 0);
			assert(resp.status == 200);
			assert(resp.body == body_json);
			assert(captured.find("POST /v1/test HTTP/1.1\r\n") == 0u);
			assert(captured.find(R"({"x":1})") != std::string::npos);
		}
		{
			MockTcpServer srv(UnixTag{}, [&](int cfd, const std::string & /*req*/) {
				write_all(cfd,
				          "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
				          "Content-Length: " +
				                  std::to_string(sse.size()) +
				                  "\r\nConnection: close\r\n\r\n" + sse);
			});
			std::vector<std::string> events;
			int status = 0;
			std::string err;
			assert(http_post_sse(
				       base_of(srv) + "/v1/completions", R"({"stream":true})",
				       HttpRequestOptions{}, status,
				       [&](std::string_view ev) {
					       events.emplace_back(ev);
					       return true;
				       },
				       &err) == 0);
			assert(status == 200);
			assert(events.size() == 1u);
			assert(events[0] == R"({"n":1})");
		}
	}

	/* A missing socket path fails fast with a connect error, not a hang. */
	HttpResponse resp;
	std::string err;
	HttpRequestOptions opts;
	opts.timeout_ms = 2000;
	assert(http_get("http+unix://%2Ftmp%2Fcndr_hc_missing%2Fs.sock/v1/models", opts, resp,
	                &err) != 0);
	assert(!err.empty());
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

void test_http_post_raw_multipart_and_validation()
{
	std::string seen_req;
	const std::string binary_payload("abc\0def\x01\x7f", 9u);
	const std::string binary_reply("RIFF\0\0\0\0WAVE", 12u);

	MockTcpServer srv([&](int cfd, const std::string &req) {
		seen_req = req;
		const std::string resp =
			"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: " +
			std::to_string(binary_reply.size()) + "\r\nConnection: close\r\n\r\n" +
			binary_reply;
		write_all(cfd, resp);
	});

	HttpRequestOptions opts;
	opts.bearer_token = "tok123";
	HttpResponse out;
	std::string err;
	const int rc = http_post_raw(srv.url("/v1/audio/transcriptions"),
	                             "multipart/form-data; boundary=testbound", binary_payload,
	                             opts, out, &err);
	assert(rc == 0);
	assert(out.status == 200);
	assert(out.body == binary_reply);
	assert(seen_req.find("Content-Type: multipart/form-data; boundary=testbound\r\n") !=
	       std::string::npos);
	assert(seen_req.find("Authorization: Bearer tok123\r\n") != std::string::npos);
	assert(seen_req.find(binary_payload) != std::string::npos);

	/* Reject empty or CR/LF-injected Content-Type. */
	assert(http_post_raw(srv.url("/v1/x"), "", "body", opts, out, &err) == -EINVAL);
	assert(http_post_raw(srv.url("/v1/x"), "text/plain\r\nX-Injected: 1", "body", opts, out,
	                     &err) == -EINVAL);
}

} /* namespace */

int main()
{
	test_http_get_with_bearer();
	test_http_post_raw_multipart_and_validation();
	test_http_post_json_chunked();
	test_http_post_sse_content_length_and_done();
	test_unix_socket_get_post_sse();
	test_http_post_sse_chunked_and_early_stop();
	test_http_post_sse_non_2xx_status();
	test_timeout_and_cancel();
	test_keep_awake_guard_raii();
	test_managed_serve_crash_fast_fail();
	test_http_post_sse_truncated_chunked_and_missing_done();
	std::printf("test_cinder_http_client: ALL PASSED\n");
	return 0;
}
