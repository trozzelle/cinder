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

static void write_ascii_llama_gguf(const std::string &path)
{
	using namespace ink2_synth;
	const uint32_t D = 32u, H = 2u, Hkv = 2u, FF = 64u, L = 1u;
	std::vector<std::string> vocab;
	for (char c = 'a'; c <= 'z'; ++c)
		vocab.emplace_back(1u, c);
	for (char c = '0'; c <= '9'; ++c)
		vocab.emplace_back(1u, c);
	vocab.push_back("\xC4\xA0"); /* GPT-2 byte-level space */
	vocab.push_back("\xC4\x8A"); /* GPT-2 byte-level newline */
	vocab.push_back(":");
	vocab.push_back("<|eos|>");
	const uint32_t V = static_cast<uint32_t>(vocab.size());

	Synth s(77u);
	GgufWriter w;
	w.str("general.architecture", "llama");
	w.u32("llama.block_count", L);
	w.u32("llama.context_length", 128u);
	w.u32("llama.embedding_length", D);
	w.u32("llama.feed_forward_length", FF);
	w.u32("llama.attention.head_count", H);
	w.u32("llama.attention.head_count_kv", Hkv);
	w.f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", V - 1u);

	w.tensor("token_embd.weight", {D, V}, kTypeF32, s.f32(D * V, 0.2f));
	w.tensor("output_norm.weight", {D}, kTypeF32, s.f32(D, 0.05f, 1.0f));
	w.tensor("output.weight", {D, V}, kTypeF32, s.f32(D * V, 0.2f));
	w.tensor("blk.0.attn_norm.weight", {D}, kTypeF32, s.f32(D, 0.05f, 1.0f));
	w.tensor("blk.0.attn_q.weight", {D, D}, kTypeF32, s.f32(D * D, 0.1f));
	w.tensor("blk.0.attn_k.weight", {D, D}, kTypeF32, s.f32(D * D, 0.1f));
	w.tensor("blk.0.attn_v.weight", {D, D}, kTypeF32, s.f32(D * D, 0.1f));
	w.tensor("blk.0.attn_output.weight", {D, D}, kTypeF32, s.f32(D * D, 0.1f));
	w.tensor("blk.0.ffn_norm.weight", {D}, kTypeF32, s.f32(D, 0.05f, 1.0f));
	w.tensor("blk.0.ffn_gate.weight", {D, FF}, kTypeF32, s.f32(D * FF, 0.1f));
	w.tensor("blk.0.ffn_up.weight", {D, FF}, kTypeF32, s.f32(D * FF, 0.1f));
	w.tensor("blk.0.ffn_down.weight", {FF, D}, kTypeF32, s.f32(FF * D, 0.1f));
	assert(w.write(path));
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
	write_ascii_llama_gguf(gguf_path.string());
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

	/* 2. GET /scope/api/unknown -> 404, GET /scope/api/jobs -> 501 */
	{
		std::string resp = http_request(port, "GET /scope/api/unknown HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
		assert(resp.find("404 Not Found") != std::string::npos);
		assert(resp.find("\"detail\"") != std::string::npos);

		std::string jobs_resp = http_request(port, "GET /scope/api/jobs HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
		assert(jobs_resp.find("501 Not Implemented") != std::string::npos);
		assert(jobs_resp.find("\"detail\"") != std::string::npos);
	}

	/* 3. GET /scope/api/live + real POST /v1/chat/completions with X-Scope-Trace: on and off */
	{
		int sse_fd = connect_loopback(port);
		const char *sse_req = "GET /scope/api/live?client=c1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
		assert(::send(sse_fd, sse_req, std::strlen(sse_req), 0) > 0);

		/* Wait for SSE headers to arrive */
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

		/* Verify status.active stays 0 while an SSE subscriber is idle (tracks replies, not subscribers). */
		{
			std::string st_resp = http_request(port, "GET /scope/api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
			size_t bp = st_resp.find("\r\n\r\n");
			assert(bp != std::string::npos);
			JsonValue st_j;
			assert(json_parse(st_resp.substr(bp + 4u), st_j) == 0);
			assert(st_j["active"].as_int(-1) == 0);
		}

		/* Fire traced chat completion (without client logprobs) and verify SSE frames + clean OpenAI response. */
		const std::string body = R"({"model":"synth-scope","messages":[{"role":"user","content":"hello"}],"max_tokens":3,"temperature":0})";
		std::string chat_req =
		    "POST /v1/chat/completions HTTP/1.1\r\n"
		    "Host: 127.0.0.1\r\n"
		    "Content-Type: application/json\r\n"
		    "X-Scope-Trace: on\r\n"
		    "X-Scope-Trace-Client: c1\r\n"
		    "Content-Length: " + std::to_string(body.size()) + "\r\n"
		    "Connection: close\r\n\r\n" + body;
		std::string chat_resp = http_request(port, chat_req);
		if (chat_resp.find("200 OK") == std::string::npos) {
			std::fprintf(stderr, "unexpected chat_resp:\n%s\n", chat_resp.c_str());
			assert(false);
		}
		assert(chat_resp.find("\"logprobs\":null") != std::string::npos ||
		       chat_resp.find("\"top_logprobs\"") == std::string::npos);

		auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
		while (std::chrono::steady_clock::now() < deadline) {
			ssize_t n = ::recv(sse_fd, tmp, sizeof(tmp), MSG_DONTWAIT);
			if (n > 0)
				sse_buf.append(tmp, static_cast<size_t>(n));
			size_t end_pos = sse_buf.find("\"type\":\"end\"");
			if (end_pos != std::string::npos && sse_buf.find("\n\n\r\n", end_pos) != std::string::npos)
				break;
			if (n <= 0)
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		if (sse_buf.find("\"type\":\"start\"") == std::string::npos) {
			std::fprintf(stderr, "unexpected sse_buf (%zu bytes):\n%s\n", sse_buf.size(), sse_buf.c_str());
			assert(false);
		}
		assert(sse_buf.find("\"type\":\"prefill\"") != std::string::npos);
		assert(sse_buf.find("\"type\":\"token\"") != std::string::npos);
		assert(sse_buf.find("\"entropy\"") != std::string::npos);
		assert(sse_buf.find("\"alts\"") != std::string::npos);
		assert(sse_buf.find("\"type\":\"end\"") != std::string::npos);

		/* Fire untraced completion (X-Scope-Trace: off) and verify zero new SSE events arrive. */
		size_t before_off = sse_buf.size();
		std::string off_req =
		    "POST /v1/chat/completions HTTP/1.1\r\n"
		    "Host: 127.0.0.1\r\n"
		    "Content-Type: application/json\r\n"
		    "X-Scope-Trace: off\r\n"
		    "X-Scope-Trace-Client: c1\r\n"
		    "Content-Length: " + std::to_string(body.size()) + "\r\n"
		    "Connection: close\r\n\r\n" + body;
		std::string off_resp = http_request(port, off_req);
		assert(off_resp.find("200 OK") != std::string::npos);
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
		for (;;) {
			ssize_t extra = ::recv(sse_fd, tmp, sizeof(tmp), MSG_DONTWAIT);
			if (extra <= 0)
				break;
			sse_buf.append(tmp, static_cast<size_t>(extra));
		}
		assert(sse_buf.find("data:", before_off) == std::string::npos);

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

static void test_non_loopback_trace_and_not_ready()
{
	ScopeServer ss(15000u);
	Tokenizer   tok;

	/* 1. Non-loopback peer must not attach request hooks even with X-Scope-Trace: on. */
	{
		std::unordered_map<std::string, std::string> hdrs{{"x-scope-trace", "on"}, {"x-scope-client", "c1"}};
		GenerateRequest                              req;
		std::function<void(uint32_t)>                on_prefill;
		std::function<void(const ScopeTokenEvent &)> on_token;
		auto guard = ss.attach_request_hooks(hdrs, "m", tok, req, on_prefill, on_token, /*peer_is_loopback=*/false);
		assert(!guard.active());
		assert(!req.scope_plan);
		assert(!on_prefill);
		assert(!on_token);
	}

	/* 2. Loopback /scope/ request when snap.ready == false returns 503 Service Unavailable. */
	{
		int fds[2]{-1, -1};
		assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
		ScopeStatusSnapshot snap;
		snap.ready      = false;
		snap.model_name = "m";
		std::atomic<bool> stop{false};
		ss.handle_http(fds[0], "GET", "/scope/api/status", "", "", snap, stop);
		::close(fds[0]);

		std::string resp;
		char        buf[1024];
		for (;;) {
			ssize_t n = ::recv(fds[1], buf, sizeof(buf), 0);
			if (n <= 0)
				break;
			resp.append(buf, static_cast<size_t>(n));
		}
		::close(fds[1]);
		assert(resp.find("503 Service Unavailable") != std::string::npos);
		assert(resp.find("server not ready") != std::string::npos);
	}
	ss.shutdown();
}

int main()
{
	test_helpers();
	test_server_integration();
	test_non_loopback_trace_and_not_ready();
	std::printf("test_scope_server: PASS\n");
	return 0;
}
