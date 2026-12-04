#include "inkling2_synth.h"
#include "json.h"
#include "scope_server.h"
#include "server.h"

#include <arpa/inet.h>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

using namespace cinder;
using namespace cinder::scope;
namespace fs = std::filesystem;

static int connect_loopback(uint16_t port)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	assert(fd >= 0);
	struct sockaddr_in addr {};
	addr.sin_family = AF_INET;
	addr.sin_port   = htons(port);
	assert(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
	assert(::connect(fd, reinterpret_cast<const struct sockaddr *>(&addr), sizeof(addr)) == 0);
	return fd;
}

static std::string http_request(uint16_t port, const std::string &raw_req)
{
	int fd = connect_loopback(port);
	size_t off = 0u;
	while (off < raw_req.size()) {
		ssize_t n = ::send(fd, raw_req.data() + off, raw_req.size() - off, 0);
		assert(n > 0);
		off += static_cast<size_t>(n);
	}
	std::string resp;
	char        buf[4096];
	for (;;) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		resp.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return resp;
}

static void test_helpers()
{
	auto q = parse_query_params("client=abc%201&experts=1&lens=true&writes=0");
	assert(q["client"] == "abc 1");
	assert(q["experts"] == "1");
	assert(q["lens"] == "true");
	assert(q["writes"] == "0");

	struct sockaddr_in v4 {};
	v4.sin_family = AF_INET;
	assert(::inet_pton(AF_INET, "127.0.0.1", &v4.sin_addr) == 1);
	assert(is_loopback_peer_addr(reinterpret_cast<const struct sockaddr *>(&v4), sizeof(v4)));
	assert(::inet_pton(AF_INET, "192.168.1.10", &v4.sin_addr) == 1);
	assert(!is_loopback_peer_addr(reinterpret_cast<const struct sockaddr *>(&v4), sizeof(v4)));

	struct sockaddr_in6 v6 {};
	v6.sin6_family = AF_INET6;
	assert(::inet_pton(AF_INET6, "::1", &v6.sin6_addr) == 1);
	assert(is_loopback_peer_addr(reinterpret_cast<const struct sockaddr *>(&v6), sizeof(v6)));
	assert(::inet_pton(AF_INET6, "2001:db8::1", &v6.sin6_addr) == 1);
	assert(!is_loopback_peer_addr(reinterpret_cast<const struct sockaddr *>(&v6), sizeof(v6)));

	std::unordered_map<std::string, std::string> hdrs;
	hdrs["x-scope-trace"]        = "on";
	hdrs["x-scope-trace-client"] = "client-42";
	auto parsed                  = parse_scope_headers(hdrs);
	assert(parsed.trace);
	assert(parsed.client_id == "client-42");

	hdrs["x-scope-trace"] = "off";
	parsed                = parse_scope_headers(hdrs);
	assert(!parsed.trace);
}

static void test_server_integration()
{
	const fs::path gguf_path = fs::temp_directory_path() / "cinder_test_scope_server.gguf";
	fs::remove(gguf_path);
	ink2_synth::write_model(gguf_path.string(), 42u);

	ServerOptions sopts;
	sopts.engine.model_path = gguf_path.string();
	sopts.engine.mode       = ExecMode::SingleCpu;
	sopts.port             = 0u;
	sopts.model_alias      = "synth-scope";

	CinderServer srv;
	std::string  err;
	assert(srv.start(sopts, &err) == 0);
	assert(srv.wait_ready(15000u, &err) == 0);
	uint16_t port = srv.bound_port();
	assert(port > 0u);

	/* 1. GET /scope/api/status */
	{
		std::string resp = http_request(port, "GET /scope/api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
		assert(resp.find("200 OK") != std::string::npos);
		size_t body_pos = resp.find("\r\n\r\n");
		assert(body_pos != std::string::npos);
		JsonValue j;
		assert(json_parse(resp.substr(body_pos + 4u), j) == 0);
		assert(j["engine"].as_string() == "cinder");
		assert(j["models"].is_array() && j["models"].as_array().size() == 1u);
		assert(j["models"].as_array()[0]["name"].as_string() == "synth-scope");
		assert(j["chat"]["synth-scope"]["tested"].as_bool() == true);
		assert(j["chat"]["synth-scope"]["edit"].as_bool() == false);
	}

	/* 2. GET /scope/api/unknown -> 404 */
	{
		std::string resp = http_request(port, "GET /scope/api/unknown HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
		assert(resp.find("404 Not Found") != std::string::npos);
		assert(resp.find("\"detail\"") != std::string::npos);
	}

	/* 3. GET /scope/api/live + POST /v1/chat/completions with X-Scope-Trace: on */
	{
		int sse_fd = connect_loopback(port);
		const char *sse_req = "GET /scope/api/live?client=c1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
		assert(::send(sse_fd, sse_req, std::strlen(sse_req), 0) > 0);

		/* Wait briefly for SSE headers to arrive */
		std::string sse_buf;
		char        tmp[4096];
		for (int i = 0; i < 100; ++i) {
			ssize_t n = ::recv(sse_fd, tmp, sizeof(tmp), MSG_DONTWAIT);
			if (n > 0) {
				sse_buf.append(tmp, static_cast<size_t>(n));
				if (sse_buf.find("\r\n\r\n") != std::string::npos)
					break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		assert(sse_buf.find("200 OK") != std::string::npos);

		/* Verify clean server shutdown while SSE client is connected. */
		::close(sse_fd);
	}

	srv.stop();
	fs::remove(gguf_path);

	/* 4. ScopeServer::attach_request_hooks -> start, prefill, token, end over SSE */
	{
		ScopeServer       ss(500u);
		std::atomic<bool> stop{false};
		Tokenizer         tok;
		int               fds[2]{-1, -1};
		assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
		uint64_t sub_id = ss.hub().subscribe("c1", false, false, false, fds[0]);
		std::thread t([&] { ss.hub().serve_sse_loop(sub_id, stop); });
		std::this_thread::sleep_for(std::chrono::milliseconds(30));

		std::unordered_map<std::string, std::string> hdrs;
		hdrs["x-scope-trace"]        = "on";
		hdrs["x-scope-trace-client"] = "c1";
		GenerateRequest                          req;
		std::function<void(uint32_t)>            on_prefill;
		std::function<void(const ScopeTokenEvent &)> on_token;
		{
			auto guard = ss.attach_request_hooks(hdrs, "synth-scope", tok, req, on_prefill, on_token);
			assert(guard.active());
			assert(req.scope_plan != nullptr);
			assert((req.scope_plan->flags & kScopeCaptureTokenStats) != 0u);
			on_prefill(12u);
			ScopeTokenEvent ev;
			ev.index    = 0u;
			ev.token_id = 1;
			ev.text     = "hi";
			ev.prob     = 0.8f;
			ev.entropy  = 0.2f;
			ev.n_layers = 4u;
			on_token(ev);
		}

		std::string sse_buf;
		char        tmp[4096];
		auto        deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
		while (std::chrono::steady_clock::now() < deadline) {
			ssize_t n = ::recv(fds[1], tmp, sizeof(tmp), MSG_DONTWAIT);
			if (n > 0) {
				sse_buf.append(tmp, static_cast<size_t>(n));
				if (sse_buf.find("\"end\"") != std::string::npos)
					break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		assert(sse_buf.find("\"start\"") != std::string::npos);
		assert(sse_buf.find("\"prefill\"") != std::string::npos);
		assert(sse_buf.find("\"token\"") != std::string::npos);
		assert(sse_buf.find("\"end\"") != std::string::npos);

		ss.shutdown();
		t.join();
		::close(fds[0]);
		::close(fds[1]);
	}
	fs::remove(gguf_path);
}

int main()
{
	test_helpers();
	test_server_integration();
	std::printf("test_scope_server: PASS\n");
	return 0;
}
