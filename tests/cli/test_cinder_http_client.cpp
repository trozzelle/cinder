/*
 * Cinder CLI unit tests: tests/test_cinder_http_client.cpp
 *
 * Offline loopback tests for cinder_http_client (GET, POST JSON, Bearer auth,
 * Content-Length + chunked SSE streaming, early stop, non-2xx errors, timeout,
 * cancellation, ManagedServeProcess crash detection) and KeepAwakeGuard RAII.
 */

#include "cli/cinder_http_client.h"
#include "cli/cinder_power.h"
#include "base/http_transport.h"
#include "base/net_socket.h"
#include "harness/test_fixtures.h"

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
#include <pthread.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder::cli;
using namespace cinder::test_fixtures;

namespace {

volatile sig_atomic_t g_test_sig_cancel = 0;

void on_test_sigusr1(int /*sig*/)
{
	g_test_sig_cancel = 1;
}

struct ScopedSigusr1Cancel {
	struct sigaction prev{};
	ScopedSigusr1Cancel()
	{
		g_test_sig_cancel = 0;
		struct sigaction sa{};
		sa.sa_handler = on_test_sigusr1;
		sigemptyset(&sa.sa_mask);
		sa.sa_flags = 0;
		assert(::sigaction(SIGUSR1, &sa, &prev) == 0);
	}
	~ScopedSigusr1Cancel()
	{
		(void)::sigaction(SIGUSR1, &prev, nullptr);
		g_test_sig_cancel = 0;
	}
};

/* "unix:<path>" form, normalized into the base URL CLI commands use. */
std::string normalized_unix_base(const MockTcpServer &s)
{
	std::string out;
	std::string err;
	const int rc = cinder::normalize_http_base_url("unix:" + s.sock_path, out, &err);
	assert(rc == 0);
	(void)rc;
	return out;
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
		send_all(cfd, resp);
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
		send_all(cfd, resp);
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
		send_all(cfd, resp);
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
			return encoded ? s.encoded_unix_base() : normalized_unix_base(s);
		};

		{
			std::string captured;
			MockTcpServer srv(UnixTag{}, [&](int cfd, const std::string &req) {
				captured = req;
				send_all(cfd, "HTTP/1.1 200 OK\r\nContent-Length: " +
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
				send_all(cfd, "HTTP/1.1 200 OK\r\nContent-Length: " +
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
				send_all(cfd,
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
		send_all(cfd, resp);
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
		send_all(cfd, resp);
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
			send_all(cfd, resp);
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
			send_all(cfd, resp);
		});
		int status = 0;
		std::string err;
		const int rc = http_post_sse(srv.url("/sse"), "{}", HttpRequestOptions{}, status,
					     [](std::string_view) { return true; }, &err);
		assert(rc == -ECONNRESET);
	}

	/* Mid-stream SSE cancellation -> -ECANCELED (signal-safe pthread_kill). */
	{
		std::atomic<bool> release_srv{false};
		std::atomic<bool> got_first_event{false};
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string hdr =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
				"data: {\"n\":1}\n\n";
			send_all(cfd, hdr);
			while (!release_srv.load())
				::usleep(10000);
		});
		ScopedSigusr1Cancel sig_guard;
		HttpRequestOptions opts;
		opts.timeout_ms  = 5000;
		opts.cancel_flag = &g_test_sig_cancel;
		const pthread_t reader_tid = ::pthread_self();
		std::thread killer([&]() {
			for (int i = 0; i < 200 && !got_first_event.load(); ++i)
				::usleep(5000);
			::usleep(20000);
			(void)::pthread_kill(reader_tid, SIGUSR1);
		});
		int status = 0;
		std::string err;
		const int rc = http_post_sse(
			srv.url("/sse"), "{}", opts, status,
			[&](std::string_view) {
				got_first_event.store(true);
				return true;
			},
			&err);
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
		send_all(cfd, resp);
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

void test_http_post_stream_bearer_and_binary()
{
	const std::string audio_payload("RIFF\x00\x01\x02\x03WAVEfmt ", 16u);
	MultiConnMockServer srv([&](int cfd, const std::string &req) {
		if (req.find("Authorization: Bearer secret-stream-key\r\n") == std::string::npos) {
			const std::string err_body = R"({"error":"unauthorized"})";
			send_all(cfd, "HTTP/1.1 401 Unauthorized\r\nContent-Type: "
			              "application/json\r\nContent-Length: " +
			                      std::to_string(err_body.size()) +
			                      "\r\nConnection: close\r\n\r\n" + err_body);
			return;
		}
		char hx1[32], hx2[32];
		std::snprintf(hx1, sizeof(hx1), "%zx\r\n", size_t{6});
		std::snprintf(hx2, sizeof(hx2), "%zx\r\n", audio_payload.size() - 6u);
		const std::string resp =
			"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nTransfer-Encoding: "
			"chunked\r\nConnection: close\r\n\r\n" +
			std::string(hx1) + audio_payload.substr(0u, 6u) + "\r\n" +
			std::string(hx2) + audio_payload.substr(6u) + "\r\n0\r\n\r\n";
		send_all(cfd, resp);
	});

	const std::string speech_url =
		"http://127.0.0.1:" + std::to_string(srv.port) + "/v1/audio/speech";

	/* Missing Bearer token -> 401 (-EIO) with error_body populated. */
	{
		HttpStreamResult res;
		std::string captured;
		std::string err;
		const int rc = http_post_stream(
			speech_url, "application/json", R"({"input":"hi"})", HttpRequestOptions{},
			res,
			[&](std::string_view chunk) {
				captured.append(chunk.data(), chunk.size());
				return true;
			},
			nullptr, &err);
		assert(rc == -EIO);
		assert(res.status == 401);
		assert(res.error_body.find("unauthorized") != std::string::npos);
		assert(captured.empty());
	}

	/* Valid Bearer token -> 200 streaming binary chunks. */
	{
		HttpRequestOptions opts;
		opts.bearer_token = "secret-stream-key";
		HttpStreamResult res;
		std::string captured;
		std::string err;
		const int rc = http_post_stream(
			speech_url, "application/json", R"({"input":"hi"})", opts, res,
			[&](std::string_view chunk) {
				captured.append(chunk.data(), chunk.size());
				return true;
			},
			nullptr, &err);
		assert(rc == 0);
		assert(res.status == 200);
		assert(res.content_type == "audio/wav");
		assert(captured == audio_payload);
	}
}

void test_http_post_stream_premature_eof_and_sse_multiline_and_cancel()
{
	/* 1. Content-Length: 100 then close after 20 bytes -> -ECONNRESET. */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
				"Content-Length: 100\r\nConnection: close\r\n\r\n" +
				std::string(20u, 'x');
			send_all(cfd, resp);
		});
		HttpStreamResult res;
		std::string got;
		std::string err;
		const int rc = http_post_stream(
			srv.url("/stream"), "application/octet-stream", "req", HttpRequestOptions{},
			res,
			[&](std::string_view chunk) {
				got.append(chunk.data(), chunk.size());
				return true;
			},
			nullptr, &err);
		assert(rc == -ECONNRESET);
		assert(res.status == 200);
		assert(got.size() == 20u);
	}

	/* 2. Two-line SSE data: frame followed by [DONE]. */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string sse =
				"data: part-one\ndata: part-two\n\ndata: [DONE]\n\n";
			const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: "
			                         "text/event-stream; charset=utf-8\r\n"
			                         "Content-Length: " +
			                         std::to_string(sse.size()) +
			                         "\r\nConnection: close\r\n\r\n" + sse;
			send_all(cfd, resp);
		});
		HttpStreamResult res;
		std::vector<std::string> events;
		std::string err;
		const int rc = http_post_stream(
			srv.url("/sse"), "application/json", "{}", HttpRequestOptions{}, res,
			nullptr,
			[&](std::string_view ev) {
				events.emplace_back(ev);
				return true;
			},
			&err);
		assert(rc == 0);
		assert(res.status == 200);
		assert(events.size() == 1u);
		assert(events[0] == "part-one\npart-two");
	}

	/* 3. Stalling server aborted via signal-safe pthread_kill in < 300 ms. */
	{
		std::atomic<bool> release_srv{false};
		std::atomic<bool> got_first_chunk{false};
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string hdr =
				"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
				"Content-Length: 1024\r\nConnection: close\r\n\r\nabcd";
			send_all(cfd, hdr);
			while (!release_srv.load())
				::usleep(10000);
		});
		ScopedSigusr1Cancel sig_guard;
		HttpRequestOptions opts;
		opts.timeout_ms = 5000;
		opts.cancel_flag = &g_test_sig_cancel;
		const pthread_t reader_tid = ::pthread_self();
		std::thread killer([&]() {
			for (int i = 0; i < 200 && !got_first_chunk.load(); ++i)
				::usleep(5000);
			::usleep(20000);
			(void)::pthread_kill(reader_tid, SIGUSR1);
		});
		const auto t0 = std::chrono::steady_clock::now();
		HttpStreamResult res;
		std::string err;
		const int rc = http_post_stream(
			srv.url("/stall"), "application/json", "{}", opts, res,
			[&](std::string_view) {
				got_first_chunk.store(true);
				return true;
			},
			nullptr, &err);
		const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
						std::chrono::steady_clock::now() - t0)
		                                .count();
		release_srv.store(true);
		killer.join();
		assert(rc == -ECANCELED);
		assert(elapsed_ms < 300);
	}
}

void test_done_with_truncated_http_framing()
{
	/* 1. [DONE] followed by truncated chunked framing (missing 0\r\n\r\n) -> -ECONNRESET. */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string c1 = "data: {\"n\":1}\n\ndata: [DONE]\n\n";
			char hex[32];
			std::snprintf(hex, sizeof(hex), "%zx", c1.size());
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
				"Transfer-Encoding: chunked\r\n\r\n" +
				std::string(hex) + "\r\n" + c1 + "\r\n"; /* missing 0\r\n\r\n */
			send_all(cfd, resp);
		});
		int status = 0;
		std::vector<std::string> events;
		std::string err;
		const int rc = http_post_sse(
			srv.url("/sse"), "{}", HttpRequestOptions{}, status,
			[&](std::string_view ev) {
				events.emplace_back(ev);
				return true;
			},
			&err);
		assert(rc == -ECONNRESET);
		assert(status == 200);
		assert(events.size() == 1u);
	}

	/* 2. [DONE] followed by truncated Content-Length -> -ECONNRESET. */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string sse = "data: {\"n\":1}\n\ndata: [DONE]\n\n";
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
				"Content-Length: " +
				std::to_string(sse.size() + 32u) + "\r\nConnection: close\r\n\r\n" +
				sse;
			send_all(cfd, resp);
		});
		int status = 0;
		std::string err;
		const int rc = http_post_sse(
			srv.url("/sse"), "{}", HttpRequestOptions{}, status,
			[](std::string_view) { return true; }, &err);
		assert(rc == -ECONNRESET);
		assert(status == 200);
	}

	/* 3. Unterminated final `data: [DONE]` on truncated chunked -> -ECONNRESET (flush must not succeed). */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string c1 = "data: [DONE]"; /* no \n\n */
			char hex[32];
			std::snprintf(hex, sizeof(hex), "%zx", c1.size());
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
				"Transfer-Encoding: chunked\r\n\r\n" +
				std::string(hex) + "\r\n" + c1 + "\r\n"; /* missing 0\r\n\r\n */
			send_all(cfd, resp);
		});
		int status = 0;
		std::string err;
		const int rc = http_post_sse(
			srv.url("/sse"), "{}", HttpRequestOptions{}, status,
			[](std::string_view) { return true; }, &err);
		assert(rc == -ECONNRESET);
	}

	/* 4. Unterminated final `data: [DONE]` on truncated Content-Length -> -ECONNRESET. */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string sse = "data: [DONE]";
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
				"Content-Length: " +
				std::to_string(sse.size() + 10u) + "\r\nConnection: close\r\n\r\n" +
				sse;
			send_all(cfd, resp);
		});
		int status = 0;
		std::string err;
		const int rc = http_post_sse(
			srv.url("/sse"), "{}", HttpRequestOptions{}, status,
			[](std::string_view) { return true; }, &err);
		assert(rc == -ECONNRESET);
	}

	/* 5. [DONE] stops event delivery while draining remaining valid Content-Length. */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string sse =
				"data: {\"n\":1}\n\ndata: [DONE]\n\ndata: {\"after\":2}\n\n";
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
				"Content-Length: " +
				std::to_string(sse.size()) + "\r\nConnection: close\r\n\r\n" + sse;
			send_all(cfd, resp);
		});
		int status = 0;
		std::vector<std::string> events;
		std::string err;
		const int rc = http_post_sse(
			srv.url("/sse"), "{}", HttpRequestOptions{}, status,
			[&](std::string_view ev) {
				events.emplace_back(ev);
				return true;
			},
			&err);
		assert(rc == 0);
		assert(events.size() == 1u);
		assert(events[0] == R"({"n":1})");
	}
}

void test_stream_response_caps_and_error_ordering()
{
	/* 1. Oversized declared Content-Length rejected before invoking on_body_chunk. */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
				"Content-Length: 100\r\nConnection: close\r\n\r\n" +
				std::string(100u, 'a');
			send_all(cfd, resp);
		});
		HttpRequestOptions opts;
		opts.max_response_bytes = 50u;
		HttpStreamResult res;
		std::string err;
		size_t chunk_calls = 0u;
		const int rc = http_post_stream(
			srv.url("/big"), "application/json", "{}", opts, res,
			[&](std::string_view) {
				++chunk_calls;
				return true;
			},
			nullptr, &err);
		assert(rc == -EOVERFLOW);
		assert(chunk_calls == 0u);
	}

	/* 2. Chunked stream exceeding max_response_bytes -> -EOVERFLOW, overflowing chunk never dispatched.
	 * Deterministic single-buffer error ordering is verified on IncrementalChunkDecoder directly;
	 * over TCP, valid preceding chunks arriving in an earlier segment may dispatch before overflow. */
	{
		cinder::http::IncrementalChunkDecoder dec;
		std::string dec_out;
		std::string dec_err;
		assert(dec.feed("4\r\nabcd\r\n4\r\nefgh\r\n0\r\n\r\n", dec_out, 6u, &dec_err) ==
		       cinder::http::IncrementalChunkDecoder::Status::Error);
		assert(dec.overflowed());
	}
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
				"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
				"4\r\nabcd\r\n4\r\nefgh\r\n0\r\n\r\n";
			send_all(cfd, resp);
		});
		HttpRequestOptions opts;
		opts.max_response_bytes = 6u;
		HttpStreamResult res;
		std::string err;
		std::string got;
		const int rc = http_post_stream(
			srv.url("/chunk-big"), "application/json", "{}", opts, res,
			[&](std::string_view c) {
				got.append(c.data(), c.size());
				return true;
			},
			nullptr, &err);
		assert(rc == -EOVERFLOW);
		assert(got.size() <= 4u);
		assert(std::string_view("abcd").substr(0u, got.size()) == got);
		assert(got.find("efgh") == std::string::npos);
	}

	/* 3. Malformed chunked stream -> -EPROTO; malformed chunk never dispatched. */
	{
		cinder::http::IncrementalChunkDecoder dec;
		std::string dec_out;
		std::string dec_err;
		assert(dec.feed("4\r\nabcd\r\nZZZZ\r\n", dec_out, SIZE_MAX, &dec_err) ==
		       cinder::http::IncrementalChunkDecoder::Status::Error);
		assert(!dec.overflowed());
	}
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
				"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
				"4\r\nabcd\r\nZZZZ\r\n";
			send_all(cfd, resp);
		});
		HttpStreamResult res;
		std::string err;
		std::string got;
		const int rc = http_post_stream(
			srv.url("/chunk-bad"), "application/json", "{}", HttpRequestOptions{}, res,
			[&](std::string_view c) {
				got.append(c.data(), c.size());
				return true;
			},
			nullptr, &err);
		assert(rc == -EPROTO);
		assert(got.size() <= 4u);
		assert(std::string_view("abcd").substr(0u, got.size()) == got);
	}

	/* 4. EOF-delimited stream exceeding max_response_bytes -> -EOVERFLOW, capped at <= 5 bytes. */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
				"Connection: close\r\n\r\n0123456789";
			send_all(cfd, resp);
		});
		HttpRequestOptions opts;
		opts.max_response_bytes = 5u;
		HttpStreamResult res;
		std::string err;
		std::string got;
		const int rc = http_post_stream(
			srv.url("/eof-big"), "application/json", "{}", opts, res,
			[&](std::string_view c) {
				got.append(c.data(), c.size());
				return true;
			},
			nullptr, &err);
		assert(rc == -EOVERFLOW);
		assert(got.size() <= 5u);
		assert(std::string_view("0123456789").substr(0u, got.size()) == got);
	}

	/* 4b. Exact SSE media-type classification rejects non-SSE types containing the substring. */
	{
		assert(is_sse_content_type("text/event-stream"));
		assert(is_sse_content_type("  Text/Event-Stream ; charset=utf-8"));
		assert(!is_sse_content_type("application/json; profile=\"text/event-stream\""));
		assert(!is_sse_content_type("text/event-stream-extra"));
		assert(!is_sse_content_type("application/json"));

		constexpr size_t k64MiB = 64u * 1024u * 1024u;
		for (const char *spoof_ct : {"application/json; profile=\"text/event-stream\"",
		                             "text/event-stream-extra"}) {
			MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
				const std::string resp =
					std::string("HTTP/1.1 200 OK\r\nContent-Type: ") +
					spoof_ct +
					"\r\nContent-Length: " + std::to_string(k64MiB + 1u) +
					"\r\nConnection: close\r\n\r\n{}";
				send_all(cfd, resp);
			});
			HttpRequestOptions opts;
			opts.max_response_bytes = k64MiB;
			opts.sse_unbounded = true;
			opts.require_sse_done = false;
			HttpStreamResult res;
			std::string err;
			const int rc = http_post_stream(
				srv.url("/spoof-ct"), "application/json", "{}", opts, res,
				[](std::string_view) { return true; },
				[](std::string_view) { return true; }, &err);
			assert(rc == -EOVERFLOW);
		}
	}

	/* 4c. Configurable max_sse_event_bytes allows >1 MiB SSE completion events when raised. */
	{
		const std::string big_payload(1200u * 1024u, 'z');
		const std::string body = "data: " + big_payload + "\n\ndata: [DONE]\n\n";
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
				"Content-Length: " +
				std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" +
				body;
			send_all(cfd, resp);
		});
		HttpRequestOptions opts;
		opts.max_sse_event_bytes = 2u * 1024u * 1024u;
		HttpStreamResult res;
		std::string err;
		std::string captured;
		const int rc = http_post_stream(
			srv.url("/big-sse"), "application/json", "{}", opts, res, nullptr,
			[&](std::string_view ev) {
				captured.assign(ev.data(), ev.size());
				return true;
			},
			&err);
		assert(rc == 0);
		assert(res.sse_saw_done);
		assert(captured.size() == big_payload.size());
	}

	/* 4d. inactivity_timeout resets per receive so healthy streams can outlive timeout_ms. */
	{
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string head =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
				"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
			send_all(cfd, head);
			for (int i = 0; i < 5; ++i) {
				::usleep(140000);
				const std::string ev = "data: chunk" + std::to_string(i) + "\n\n";
				char hdr[32];
				std::snprintf(hdr, sizeof(hdr), "%zx\r\n", ev.size());
				send_all(cfd, std::string(hdr) + ev + "\r\n");
			}
			send_all(cfd, "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n");
		});
		HttpRequestOptions opts;
		opts.timeout_ms =
			500; /* 5 * 140ms = 700ms > 500ms total, with 360ms per-gap CI jitter margin */
		opts.inactivity_timeout = true;
		HttpStreamResult res;
		std::string err;
		std::vector<std::string> evs;
		const int rc = http_post_stream(
			srv.url("/inactivity"), "application/json", "{}", opts, res, nullptr,
			[&](std::string_view ev) {
				evs.emplace_back(ev);
				return true;
			},
			&err);
		assert(rc == 0);
		assert(evs.size() == 5u);
	}

	/* 5. sse_unbounded preserves upfront non-SSE cap while allowing unbounded SSE. */
	{
		constexpr size_t k64MiB = 64u * 1024u * 1024u;
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
				"Content-Length: " +
				std::to_string(k64MiB + 1u) +
				"\r\nConnection: close\r\n\r\n{\"text\":";
			send_all(cfd, resp);
		});
		HttpRequestOptions opts;
		opts.max_response_bytes = k64MiB;
		opts.sse_unbounded = true;
		opts.require_sse_done = false;
		HttpStreamResult res;
		std::string err;
		size_t body_calls = 0u;
		size_t sse_calls = 0u;
		const int rc = http_post_stream(
			srv.url("/v1/audio/transcriptions"), "multipart/form-data; boundary=x", "x",
			opts, res,
			[&](std::string_view) {
				++body_calls;
				return true;
			},
			[&](std::string_view) {
				++sse_calls;
				return true;
			},
			&err);
		assert(rc == -EOVERFLOW);
		assert(body_calls == 0u);
		assert(sse_calls == 0u);
	}
	{
		const std::string payload(200u, 'a');
		const std::string sse = "data: {\"n\":1,\"pad\":\"" + payload +
		                        "\"}\n\n"
		                        "data: {\"n\":2,\"pad\":\"" +
		                        payload +
		                        "\"}\n\n"
		                        "data: [DONE]\n\n";
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: "
			                         "text/event-stream; charset=utf-8\r\n"
			                         "Content-Length: " +
			                         std::to_string(sse.size()) +
			                         "\r\nConnection: close\r\n\r\n" + sse;
			send_all(cfd, resp);
		});
		HttpRequestOptions opts;
		opts.max_response_bytes = 64u; /* smaller than sse.size(), lifted for SSE */
		opts.sse_unbounded = true;
		opts.require_sse_done = false;
		HttpStreamResult res;
		std::string err;
		size_t body_calls = 0u;
		std::vector<std::string> events;
		const int rc = http_post_stream(
			srv.url("/v1/audio/transcriptions"), "multipart/form-data; boundary=x", "x",
			opts, res,
			[&](std::string_view) {
				++body_calls;
				return true;
			},
			[&](std::string_view ev) {
				events.emplace_back(ev);
				return true;
			},
			&err);
		assert(rc == 0);
		assert(body_calls == 0u);
		assert(events.size() == 2u);
		assert(res.sse_saw_done);
	}
}

void test_content_length_zero_and_stalled_error_cancel()
{
	/* 1. 2xx Content-Length: 0 completes immediately even while peer keeps socket open. */
	{
		std::atomic<bool> release_srv{false};
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
				"Content-Length: 0\r\n\r\n";
			send_all(cfd, resp);
			while (!release_srv.load())
				::usleep(10000);
		});
		HttpRequestOptions opts;
		opts.timeout_ms = 5000;
		HttpStreamResult res;
		std::string err;
		size_t calls = 0u;
		const auto t0 = std::chrono::steady_clock::now();
		const int rc = http_post_stream(
			srv.url("/empty"), "application/json", "{}", opts, res,
			[&](std::string_view) {
				++calls;
				return true;
			},
			nullptr, &err);
		const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
						std::chrono::steady_clock::now() - t0)
		                                .count();
		release_srv.store(true);
		assert(rc == 0);
		assert(res.status == 200);
		assert(calls == 0u);
		assert(elapsed_ms < 500);
	}

	/* 2. Stalled non-2xx error body cancelled via signal propagates -ECANCELED (not -EIO). */
	for (const bool use_chunked : {false, true}) {
		std::atomic<bool> release_srv{false};
		std::atomic<bool> sent_head{false};
		MockTcpServer srv([&](int cfd, const std::string & /*req*/) {
			const std::string resp =
				use_chunked ? "HTTP/1.1 500 Internal Server Error\r\n"
					      "Content-Type: application/json\r\n"
					      "Transfer-Encoding: chunked\r\n\r\n5\r\n{\"e\":\r\n"
					    : "HTTP/1.1 500 Internal Server Error\r\n"
					      "Content-Type: application/json\r\n"
					      "Content-Length: 1024\r\n\r\n{\"e\":";
			send_all(cfd, resp);
			sent_head.store(true);
			while (!release_srv.load())
				::usleep(10000);
		});
		ScopedSigusr1Cancel sig_guard;
		HttpRequestOptions opts;
		opts.timeout_ms = 5000;
		opts.cancel_flag = &g_test_sig_cancel;
		const pthread_t reader_tid = ::pthread_self();
		std::thread killer([&]() {
			for (int i = 0; i < 200 && !sent_head.load(); ++i)
				::usleep(5000);
			::usleep(20000);
			(void)::pthread_kill(reader_tid, SIGUSR1);
		});
		HttpStreamResult res;
		std::string err;
		const int rc = http_post_stream(
			srv.url("/err-stall"), "application/json", "{}", opts, res,
			[](std::string_view) { return true; }, nullptr, &err);
		release_srv.store(true);
		killer.join();
		assert(rc == -ECANCELED);
		assert(res.status == 500);
	}
}

void test_managed_serve_rejects_owned_extra_args()
{
	InstallPaths paths;
	for (const std::vector<std::string> &bad_args : {
		     std::vector<std::string>{"--host", "0.0.0.0"},
		     std::vector<std::string>{"--host=0.0.0.0"},
		     std::vector<std::string>{"--port", "8080"},
		     std::vector<std::string>{"--port=8080"},
		     std::vector<std::string>{"--port-file", "/tmp/p"},
		     std::vector<std::string>{"--port-file=/tmp/p"},
	     }) {
		ManagedServeConfig cfg;
		cfg.model_path = "/tmp/fake.gguf";
		cfg.extra_args = bad_args;
		cfg.server_bin_override = "/nonexistent/cinder-serve";
		ManagedServeProcess proc;
		std::string err;
		const int rc = proc.start(paths, cfg, &err);
		assert(rc == -EINVAL);
		assert(err.find("supervisor-owned") != std::string::npos);
		assert(!proc.running());
	}
}

void test_managed_serve_atomic_port_file_discovery()
{
	MultiConnMockServer health_srv([](int cfd, const std::string &req) {
		if (req.rfind("GET /health ", 0u) == 0u) {
			const std::string body = R"({"status":"ok"})";
			send_all(cfd, "HTTP/1.1 200 OK\r\nContent-Length: " +
			                      std::to_string(body.size()) +
			                      "\r\nConnection: close\r\n\r\n" + body);
		}
	});

	TempDir td("portfile");
	const std::filesystem::path seen_args_path = td.path / "seen_args.txt";
	const std::filesystem::path script_path = td.path / "fake_serve.sh";
	std::string captured_port_file;

	{
		std::ostringstream sh;
		sh << "#!/bin/sh\n"
		   << "printf '%s\\n' \"$@\" > '" << seen_args_path.string() << "'\n"
		   << "PORT_FILE=''\n"
		   << "PORT_VAL=''\n"
		   << "while [ $# -gt 0 ]; do\n"
		   << "  case \"$1\" in\n"
		   << "    --port) PORT_VAL=\"$2\"; shift 2 ;;\n"
		   << "    --port-file) PORT_FILE=\"$2\"; shift 2 ;;\n"
		   << "    *) shift ;;\n"
		   << "  esac\n"
		   << "done\n"
		   << "if [ \"$PORT_VAL\" != \"0\" ] || [ -z \"$PORT_FILE\" ]; then exit 9; fi\n"
		   << "printf '%s\\n' '" << health_srv.port << "' > \"$PORT_FILE.tmp\"\n"
		   << "mv \"$PORT_FILE.tmp\" \"$PORT_FILE\"\n"
		   << "exec sleep 30\n";
		assert(write_text_file(script_path, sh.str()));
		assert(::chmod(script_path.c_str(), 0755) == 0);
	}

	InstallPaths paths;
	ManagedServeConfig cfg;
	cfg.model_path = "/tmp/fake.gguf";
	cfg.startup_timeout_sec = 5u;
	cfg.server_bin_override = script_path.string();

	ManagedServeProcess proc;
	std::string err;
	const int rc = proc.start(paths, cfg, &err);
	assert(rc == 0);
	assert(proc.running());
	assert(proc.port() == health_srv.port);
	assert(proc.base_url() == "http://127.0.0.1:" + std::to_string(health_srv.port));

	/* Verify --port 0 and --port-file <path> were passed, and port file exists before stop(). */
	std::ifstream ifs(seen_args_path);
	std::vector<std::string> argv_seen;
	std::string line;
	while (std::getline(ifs, line))
		argv_seen.push_back(line);
	bool saw_port_0 = false;
	for (size_t i = 0u; i + 1u < argv_seen.size(); ++i) {
		if (argv_seen[i] == "--port" && argv_seen[i + 1u] == "0")
			saw_port_0 = true;
		if (argv_seen[i] == "--port-file")
			captured_port_file = argv_seen[i + 1u];
	}
	assert(saw_port_0);
	assert(!captured_port_file.empty());
	const std::filesystem::path port_dir =
		std::filesystem::path(captured_port_file).parent_path();
	assert(::access(captured_port_file.c_str(), F_OK) == 0);
	assert(std::filesystem::exists(port_dir));

	proc.stop();
	assert(!proc.running());
	assert(::access(captured_port_file.c_str(), F_OK) != 0);
	assert(!std::filesystem::exists(port_dir));

	/* Cancellation/failure before rename must also remove .tmp file and private port_dir. */
	{
		const std::filesystem::path tmp_port_file_log = td.path / "tmp_port_file.txt";
		const std::filesystem::path cancel_script = td.path / "fake_serve_tmp.sh";
		std::ostringstream csh;
		csh << "#!/bin/sh\n"
		    << "PORT_FILE=''\n"
		    << "while [ $# -gt 0 ]; do\n"
		    << "  case \"$1\" in\n"
		    << "    --port-file) PORT_FILE=\"$2\"; shift 2 ;;\n"
		    << "    *) shift ;;\n"
		    << "  esac\n"
		    << "done\n"
		    << "printf '%s\\n' '12345' > \"$PORT_FILE.tmp\"\n"
		    << "printf '%s' \"$PORT_FILE\" > '" << tmp_port_file_log.string() << "'\n"
		    << "exec sleep 30\n";
		assert(write_text_file(cancel_script, csh.str()));
		assert(::chmod(cancel_script.c_str(), 0755) == 0);

		ScopedSigusr1Cancel sig_guard;
		ManagedServeConfig ccfg;
		ccfg.model_path = "/tmp/fake.gguf";
		ccfg.startup_timeout_sec = 5u;
		ccfg.cancel_flag = &g_test_sig_cancel;
		ccfg.server_bin_override = cancel_script.string();
		const pthread_t starter_tid = ::pthread_self();
		std::thread killer([&]() {
			for (int i = 0; i < 200 && !std::filesystem::exists(tmp_port_file_log); ++i)
				::usleep(5000);
			::usleep(20000);
			(void)::pthread_kill(starter_tid, SIGUSR1);
		});

		ManagedServeProcess cproc;
		std::string cerr;
		const int crc = cproc.start(paths, ccfg, &cerr);
		killer.join();
		assert(crc == -ECANCELED);
		assert(!cproc.running());

		std::ifstream pifs(tmp_port_file_log);
		std::string pfile;
		std::getline(pifs, pfile);
		assert(!pfile.empty());
		const std::filesystem::path cport_dir = std::filesystem::path(pfile).parent_path();
		assert(::access((pfile + ".tmp").c_str(), F_OK) != 0);
		assert(::access(pfile.c_str(), F_OK) != 0);
		assert(!std::filesystem::exists(cport_dir));
	}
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
	test_http_post_stream_bearer_and_binary();
	test_http_post_stream_premature_eof_and_sse_multiline_and_cancel();
	test_done_with_truncated_http_framing();
	test_stream_response_caps_and_error_ordering();
	test_content_length_zero_and_stalled_error_cancel();
	test_managed_serve_rejects_owned_extra_args();
	test_managed_serve_atomic_port_file_discovery();

	/* http_get_sse(): Last-Event-ID, Bearer auth, keepalive comments, EOF without [DONE] */
	{
		std::string captured_req;
		MockTcpServer srv([&](int cfd, const std::string &req) {
			captured_req = req;
			const std::string resp =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; "
				"charset=utf-8\r\n"
				"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
				"d\r\n: keepalive\n\n\r\n"
				"2f\r\nid: 42\nevent: log\ndata: "
				"{\"seq\":42,\"msg\":\"hi\"}\n\n\r\n"
				"0\r\n\r\n";
			send_all(cfd, resp);
		});

		HttpRequestOptions opts;
		opts.bearer_token = "sse-tok";
		opts.last_event_id = "41";
		int status = 0;
		std::vector<cinder::http::SseEvent> evs;
		std::string err;
		const int rc = http_get_sse(
			srv.url("/v1/logs/stream"), opts, status,
			[&](const cinder::http::SseEvent &ev) {
				evs.push_back(ev);
				return true;
			},
			&err);
		assert(rc == 0);
		assert(status == 200);
		assert(captured_req.find("GET /v1/logs/stream HTTP/1.1\r\n") == 0u);
		assert(captured_req.find("Authorization: Bearer sse-tok\r\n") != std::string::npos);
		assert(captured_req.find("Last-Event-ID: 41\r\n") != std::string::npos);
		assert(evs.size() == 1u);
		assert(evs[0].event == "log");
		assert(evs[0].id == "42");
		assert(evs[0].data == "{\"seq\":42,\"msg\":\"hi\"}");
	}

	/* http_get_sse(): unix:PATH + inactivity_timeout + SIGINT/cancel_flag */
	{
		MockTcpServer srv(UnixTag{}, [](int cfd, const std::string &) {
			const std::string hdr =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
				"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
				"16\r\nevent: log\ndata: one\n\n\r\n";
			send_all(cfd, hdr);
			::usleep(600000);
		});

		volatile sig_atomic_t cancel = 0;
		std::thread canceller([&]() {
			::usleep(120000);
			cancel = 1;
		});
		HttpRequestOptions opts;
		opts.inactivity_timeout = true;
		opts.timeout_ms = 5000;
		opts.cancel_flag = &cancel;
		int status = 0;
		std::vector<std::string> got;
		std::string err;
		const int rc = http_get_sse(
			normalized_unix_base(srv) + "/v1/logs/stream", opts, status,
			[&](const cinder::http::SseEvent &ev) {
				got.push_back(ev.data);
				return true;
			},
			&err);
		canceller.join();
		assert(rc == -ECANCELED);
		assert(status == 200);
		assert(got.size() == 1u && got[0] == "one");
	}

	std::printf("test_cinder_http_client: ALL PASSED\n");
	return 0;
}
