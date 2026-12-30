#include "harness/inkling2_synth.h"
#include "base/json.h"
#include "scope/store/scope_lens.h"
#include "scope/scope_router.h"
#include "scope/store/scope_store.h"
#include "scope/scope_server.h"
#include "server/server.h"

#include <arpa/inet.h>
#include <cassert>
#include <climits>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

using namespace cinder;
using namespace cinder::scope;
namespace fs = std::filesystem;
static fs::path g_self_dir;
static fs::path g_tmp_root;

/* Removes the per-process scratch directory (model files and scope state) on
 * every normal exit path, including early returns and exit(). */
struct TmpRootGuard {
	~TmpRootGuard()
	{
		std::error_code ec;
		if (!g_tmp_root.empty())
			fs::remove_all(g_tmp_root, ec);
	}
};

/* Directory holding the running binary, so sibling tools resolve even when the
 * test is launched through PATH (where argv[0] has no directory component). */
static fs::path resolve_self_dir(const char *argv0)
{
#ifdef __APPLE__
	uint32_t size = 0;
	_NSGetExecutablePath(nullptr, &size);
	std::vector<char> buf(size + 1u, '\0');
	if (size > 0 && _NSGetExecutablePath(buf.data(), &size) == 0) {
		char resolved[PATH_MAX];
		if (::realpath(buf.data(), resolved) != nullptr)
			return fs::path(resolved).parent_path();
	}
#endif
	return fs::weakly_canonical(fs::path(argv0)).parent_path();
}

/* Runs argv[0] with the given arguments, discarding its output, and returns its
 * exit status (or -1 if it did not exit normally). No shell is involved, so
 * paths containing spaces or metacharacters are passed through verbatim. */
static int run_quiet(const std::vector<std::string> &args)
{
	std::vector<char *> argv;
	argv.reserve(args.size() + 1u);
	for (const std::string &a : args)
		argv.push_back(const_cast<char *>(a.c_str()));
	argv.push_back(nullptr);

	pid_t pid = ::fork();
	if (pid < 0)
		return -1;
	if (pid == 0) {
		int devnull = ::open("/dev/null", O_WRONLY);
		if (devnull >= 0) {
			::dup2(devnull, STDOUT_FILENO);
			::dup2(devnull, STDERR_FILENO);
			if (devnull > STDERR_FILENO)
				::close(devnull);
		}
		::execv(argv[0], argv.data());
		::_exit(127);
	}
	int status = 0;
	while (::waitpid(pid, &status, 0) < 0) {
		if (errno != EINTR)
			return -1;
	}
	return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}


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

static void write_ascii_llama_gguf(const std::string &path, uint32_t L = 1u, bool with_think_tokens = false)
{
	using namespace ink2_synth;
	const uint32_t D = 32u, H = 2u, Hkv = 2u, FF = 64u;
	std::vector<std::string> vocab;
	for (char c = 'a'; c <= 'z'; ++c)
		vocab.emplace_back(1u, c);
	for (char c = '0'; c <= '9'; ++c)
		vocab.emplace_back(1u, c);
	vocab.push_back("\xC4\xA0"); /* GPT-2 byte-level space */
	vocab.push_back("\xC4\x8A"); /* GPT-2 byte-level newline */
	vocab.push_back(":");
	if (with_think_tokens) {
		vocab.push_back("<think>");
		vocab.push_back("</think>");
		vocab.push_back("\xC3\x83"); /* GPT-2 byte-level 0xC3 (incomplete 2-byte UTF-8 lead byte) */
		vocab.push_back("\xC2\xA9"); /* GPT-2 byte-level 0xA9 (UTF-8 continuation byte) */
	}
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
	for (uint32_t l = 0u; l < L; ++l) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.tensor(p + "attn_norm.weight", {D}, kTypeF32, s.f32(D, 0.05f, 1.0f));
		w.tensor(p + "attn_q.weight", {D, D}, kTypeF32, s.f32(D * D, 0.1f));
		w.tensor(p + "attn_k.weight", {D, D}, kTypeF32, s.f32(D * D, 0.1f));
		w.tensor(p + "attn_v.weight", {D, D}, kTypeF32, s.f32(D * D, 0.1f));
		w.tensor(p + "attn_output.weight", {D, D}, kTypeF32, s.f32(D * D, 0.1f));
		w.tensor(p + "ffn_norm.weight", {D}, kTypeF32, s.f32(D, 0.05f, 1.0f));
		w.tensor(p + "ffn_gate.weight", {D, FF}, kTypeF32, s.f32(D * FF, 0.1f));
		w.tensor(p + "ffn_up.weight", {D, FF}, kTypeF32, s.f32(D * FF, 0.1f));
		w.tensor(p + "ffn_down.weight", {FF, D}, kTypeF32, s.f32(FF * D, 0.1f));
	}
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

	/* Loopback Host / Origin / Sec-Fetch-Site validation */
	assert(is_loopback_host_header("localhost"));
	assert(is_loopback_host_header("LOCALHOST:18080"));
	assert(is_loopback_host_header("127.0.0.1"));
	assert(is_loopback_host_header("127.0.0.1:8080"));
	assert(is_loopback_host_header("127.1.2.3:9"));
	assert(is_loopback_host_header("[::1]"));
	assert(is_loopback_host_header("[::1]:18080"));
	assert(is_loopback_host_header("[::ffff:127.0.0.1]:18080"));
	assert(!is_loopback_host_header(""));
	assert(!is_loopback_host_header("evil.example"));
	assert(!is_loopback_host_header("evil.example:18080"));
	assert(!is_loopback_host_header("localhost.evil.example"));
	assert(!is_loopback_host_header("127.0.0.1.evil.example"));
	assert(!is_loopback_host_header("192.168.1.10:18080"));
	assert(!is_loopback_host_header("[::2]:18080"));
	assert(!is_loopback_host_header("localhost:0"));
	assert(!is_loopback_host_header("localhost:70000"));
	assert(!is_loopback_host_header("user@127.0.0.1"));
	assert(!is_loopback_host_header("127.0.0.1/path"));

	assert(is_loopback_origin("http://localhost"));
	assert(is_loopback_origin("http://localhost:3000"));
	assert(is_loopback_origin("https://127.0.0.1:8443"));
	assert(is_loopback_origin("http://[::1]:5173"));
	assert(!is_loopback_origin(""));
	assert(!is_loopback_origin("null"));
	assert(!is_loopback_origin("https://evil.example"));
	assert(!is_loopback_origin("http://localhost:3000/extra"));
	assert(!is_loopback_origin("file:///etc/passwd"));
	assert(!is_loopback_origin("http://localhost.evil.example"));

	{
		std::unordered_map<std::string, std::string> h;
		std::string err_s, ao;
		h["host"] = "127.0.0.1:18080";
		assert(validate_scope_request_headers(h, &err_s, &ao));
		assert(ao.empty());

		h["origin"] = "http://localhost:3000";
		assert(validate_scope_request_headers(h, &err_s, &ao));
		assert(ao == "http://localhost:3000");

		h["origin"] = "https://evil.example";
		assert(!validate_scope_request_headers(h, &err_s, &ao));
		assert(ao.empty());

		h.erase("origin");
		h["sec-fetch-site"] = "cross-site";
		assert(!validate_scope_request_headers(h, &err_s, &ao));

		h.erase("sec-fetch-site");
		h["host"] = "rebind.evil.example:18080";
		assert(!validate_scope_request_headers(h, &err_s, &ao));
	}
}
static void test_server_integration()
{
	const fs::path gguf_path = g_tmp_root / "model.gguf";
	const fs::path scope_dir = g_tmp_root / "scope_dir";
	std::error_code ec;
	fs::remove_all(scope_dir, ec);
	fs::remove(gguf_path);
	fs::create_directories(gguf_path.parent_path(), ec);
	write_ascii_llama_gguf(gguf_path.string());
	ServerOptions sopts;
	sopts.engine.model_path = gguf_path.string();
	sopts.engine.mode       = ExecMode::SingleCpu;
	sopts.port             = 0u;
	sopts.model_alias      = "synth-scope";
	sopts.scope_dir        = scope_dir.string();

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
		assert(resp.find("Access-Control-Allow-Origin") == std::string::npos);
		JsonValue j;
		assert(json_parse(resp.substr(body_pos + 4u), j) == 0);
		assert(j["engine"].as_string() == "cinder");
		assert(j["models"].is_array() && j["models"].as_array().size() == 1u);
		assert(j["models"].as_array()[0]["name"].as_string() == "synth-scope");
		assert(j["chat"]["synth-scope"]["tested"].as_bool() == true);
		assert(j["chat"]["synth-scope"]["edit"].as_bool() == false);
	}

	/* 1b. Browser-origin, DNS-rebinding Host, Sec-Fetch-Site, and OPTIONS guards on /scope/api/ */
	{
		/* Loopback Origin is allowed and reflected with Vary: Origin */
		std::string ok_orig = http_request(port,
			"GET /scope/api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:3000\r\nConnection: close\r\n\r\n");
		assert(ok_orig.find("200 OK") != std::string::npos);
		assert(ok_orig.find("Access-Control-Allow-Origin: http://localhost:3000\r\n") != std::string::npos);
		assert(ok_orig.find("Vary: Origin\r\n") != std::string::npos);

		/* Non-loopback Origin is rejected with 403 and no ACAO */
		std::string bad_orig = http_request(port,
			"GET /scope/api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n");
		assert(bad_orig.find("403 Forbidden") != std::string::npos);
		assert(bad_orig.find("Access-Control-Allow-Origin") == std::string::npos);

		/* Sandboxed Origin: null is rejected with 403 */
		std::string null_orig = http_request(port,
			"GET /scope/api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: null\r\nConnection: close\r\n\r\n");
		assert(null_orig.find("403 Forbidden") != std::string::npos);
		assert(null_orig.find("Access-Control-Allow-Origin") == std::string::npos);

		/* DNS-rebinding Host header is rejected with 403 */
		std::string bad_host = http_request(port,
			"GET /scope/api/status HTTP/1.1\r\nHost: evil.example:18080\r\nConnection: close\r\n\r\n");
		assert(bad_host.find("403 Forbidden") != std::string::npos);
		assert(bad_host.find("Access-Control-Allow-Origin") == std::string::npos);

		/* Cross-site fetch metadata is rejected with 403 */
		std::string xsite = http_request(port,
			"GET /scope/api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nSec-Fetch-Site: cross-site\r\nConnection: close\r\n\r\n");
		assert(xsite.find("403 Forbidden") != std::string::npos);

		/* Mutating/file-probing POST with non-loopback Origin is rejected before touching filesystem */
		const std::string learn_body = R"({"source":"/etc/passwd"})";
		std::string bad_post = http_request(port,
			"POST /scope/api/lens/learn HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\n"
			"Content-Type: application/json\r\nContent-Length: " + std::to_string(learn_body.size()) +
			"\r\nConnection: close\r\n\r\n" + learn_body);
		assert(bad_post.find("403 Forbidden") != std::string::npos);
		assert(bad_post.find("Access-Control-Allow-Origin") == std::string::npos);

		/* OPTIONS preflight on /scope/api/ reflects loopback Origin and rejects external Origin */
		std::string opt_ok = http_request(port,
			"OPTIONS /scope/api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:5173\r\nConnection: close\r\n\r\n");
		assert(opt_ok.find("204 No Content") != std::string::npos);
		assert(opt_ok.find("Access-Control-Allow-Origin: http://127.0.0.1:5173\r\n") != std::string::npos);

		std::string opt_bad = http_request(port,
			"OPTIONS /scope/api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n");
		assert(opt_bad.find("403 Forbidden") != std::string::npos);
		assert(opt_bad.find("Access-Control-Allow-Origin") == std::string::npos);
	}

	/* 2. GET /scope/api/unknown -> 404, GET /scope/api/jobs -> 200, GET /scope/api/traces/... -> 501 */
	{
		std::string resp = http_request(port, "GET /scope/api/unknown HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
		assert(resp.find("404 Not Found") != std::string::npos);
		assert(resp.find("\"detail\"") != std::string::npos);

		std::string jobs_resp = http_request(port, "GET /scope/api/jobs HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
		assert(jobs_resp.find("200 OK") != std::string::npos);
		assert(jobs_resp.find("\"jobs\"") != std::string::npos);

		std::string tr_resp = http_request(port, "GET /scope/api/traces/some-id HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
		assert(tr_resp.find("501 Not Implemented") != std::string::npos);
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
		assert(sse_buf.find("Access-Control-Allow-Origin") == std::string::npos);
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
	fs::remove_all(scope_dir, ec);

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

static int http_json_call(uint16_t           port,
                          const std::string &method,
                          const std::string &target,
                          const std::string &body,
                          JsonValue         &out_json)
{
	std::string raw = method + " " + target + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
	if (!body.empty()) {
		raw += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
	}
	raw += "Connection: close\r\n\r\n" + body;
	std::string resp = http_request(port, raw);
	size_t      sp1  = resp.find(' ');
	if (sp1 == std::string::npos)
		return -1;
	int    status   = std::atoi(resp.c_str() + sp1 + 1u);
	size_t body_pos = resp.find("\r\n\r\n");
	if (body_pos != std::string::npos) {
		std::string b = resp.substr(body_pos + 4u);
		if (!b.empty())
			(void)json_parse(b, out_json);
	}
	return status;
}

static std::vector<uint8_t> b64_decode(const std::string &s)
{
	static const int kDec[256] = {
	    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
	    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
	    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
	    52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
	    -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
	    15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
	    -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
	    41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
	    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
	    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
	    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
	    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
	    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
	    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
	    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
	    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
	std::vector<uint8_t> out;
	uint32_t             val  = 0u;
	int                  valb = -8;
	for (unsigned char c : s) {
		if (c == '=')
			break;
		int d = kDec[c];
		if (d < 0)
			continue;
		val = (val << 6) | static_cast<uint32_t>(d);
		valb += 6;
		if (valb >= 0) {
			out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
			valb -= 8;
		}
	}
	return out;
}

static std::string recv_sse_until(int fd, const std::string &needle, std::string &buf, int timeout_ms = 5000)
{
	char       tmp[4096];
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	while (std::chrono::steady_clock::now() < deadline) {
		ssize_t n = ::recv(fd, tmp, sizeof(tmp), MSG_DONTWAIT);
		if (n > 0)
			buf.append(tmp, static_cast<size_t>(n));
		size_t pos = buf.find(needle);
		if (pos != std::string::npos && buf.find("\n\n\r\n", pos) != std::string::npos)
			break;
		if (n <= 0)
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}
	return buf;
}

static std::vector<JsonValue> parse_sse_events(const std::string &raw)
{
	std::vector<JsonValue> out;
	size_t                 pos = 0u;
	while ((pos = raw.find("data: ", pos)) != std::string::npos) {
		pos += 6u;
		size_t end = raw.find("\n\n", pos);
		if (end == std::string::npos)
			break;
		JsonValue j;
		if (json_parse(raw.substr(pos, end - pos), j) == 0 && j.is_object())
			out.push_back(std::move(j));
		pos = end + 2u;
	}
	return out;
}

static void write_synth_jlens_dir(const fs::path &dir,
                                  uint32_t        n_layers,
                                  uint32_t        d_model,
                                  float           hit10,
                                  bool            corrupt,
                                  uint32_t        band_lo = 2u,
                                  uint32_t        band_hi = 5u)
{
	std::error_code ec;
	fs::create_directories(dir, ec);
	const uint32_t                     dim = corrupt ? (d_model + 4u) : d_model;
	std::map<std::string, ScopeTensor> tensors;
	for (uint32_t l = 0u; l < n_layers; ++l) {
		ScopeTensor w;
		w.shape = {dim, dim};
		w.data.assign(static_cast<size_t>(dim) * dim, 0.0f);
		for (uint32_t i = 0u; i < dim; ++i)
			w.data[static_cast<size_t>(i) * dim + i] = 1.0f;
		tensors["J_" + std::to_string(l)] = std::move(w);
	}
	assert(write_scope_safetensors((dir / "jlens.safetensors").string(), tensors) == 0);
	std::ofstream mf(dir / "meta.json");
	mf << R"({"name":")" << dir.filename().string()
	   << R"(","source":"cinder-test","hf_model":"synth/test","n_prompts":64,"hit10":)"
	   << hit10 << R"(,"edit_band":[)" << band_lo << "," << band_hi << R"(]})";
}

static void write_ascii_ink2_moe_gguf(const std::string &path, uint32_t seed)
{
	using namespace ink2_synth;
	Synth             s(seed);
	GgufWriter        w;
	const std::string a = "inkling2_loop.";
	w.str("general.architecture", "inkling2_loop");
	w.u32(a + "block_count", kLayers);
	w.u32(a + "context_length", 4096u);
	w.u32(a + "embedding_length", kD);
	w.u32(a + "feed_forward_length", kFf);
	w.u32_arr(a + "attention.head_count", std::vector<uint32_t>(kLayers, kH));
	w.u32_arr(a + "attention.head_count_kv", std::vector<uint32_t>(kLayers, kHkv));
	w.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
	w.u32(a + "expert_count", kExperts);
	w.u32(a + "expert_used_count", kTopK);
	w.u32(a + "attention.key_length", kHd);
	w.u32(a + "attention.value_length", kHd);
	w.u32(a + "attention.key_length_swa", kHd);
	w.u32(a + "attention.value_length_swa", kHd);
	w.u32(a + "loop.count", kPasses);
	w.u32(a + "loop.start", kLoopStart);
	w.u32(a + "loop.end", kLoopEnd);
	w.u32(a + "loop.gate_rank", kRank);
	w.boolean(a + "loop.varying", false);
	w.u32(a + "vocab_size", kVocabPad);
	w.u32(a + "vocab_size_unpadded", kVocab);
	w.u32(a + "expert_feed_forward_length", kFf);
	w.u32(a + "rope.dimension_count", 0u);
	w.u32(a + "attention.sliding_window", kWindow);
	std::vector<bool> pattern;
	for (uint32_t l = 0u; l < kLayers; l++)
		pattern.push_back(is_swa_layer(l));
	w.bool_arr(a + "attention.sliding_window_pattern", pattern);
	w.u32(a + "shortconv.l_cache", kConv);
	w.f32(a + "expert_weights_scale", 8.0f);
	w.f32(a + "activation.situ_beta", 4.0f);
	w.f32(a + "activation.situ_linear_beta", 25.0f);
	w.u32(a + "attn_res.block_size", kBlock);
	w.f32(a + "final_logit_softcapping", kSoftcap);
	w.u32(a + "attention.relative_length", kRel);
	w.u32(a + "attention.relative_extent", kExtent);
	w.f32(a + "attention.qk_clip", kQkClip);
	w.f32(a + "attention.relative_clip", kRelClip);
	w.u32(a + "attention.log_scale_floor", kLogFloor);
	w.f32(a + "attention.log_scale_alpha", kAlpha);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str("tokenizer.ggml.pre", "inkling2");
	std::vector<std::string> vocab;
	for (char c = 'a'; c <= 'z'; ++c)
		vocab.emplace_back(1u, c);
	for (char c = '0'; c <= '9'; ++c)
		vocab.emplace_back(1u, c);
	vocab.push_back("\xC4\xA0");
	vocab.push_back("\xC4\x8A");
	vocab.push_back(":");
	vocab.push_back("<|eos|>");
	assert(vocab.size() == kVocab);
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", kVocab - 1u);

	const uint32_t qd = kH * kHd, kvd = kHkv * kHd;
	w.tensor("token_embd.weight", {kD, kVocabPad}, kTypeQ8_0, s.q8_0(kD * kVocabPad, 0.01f));
	w.tensor("token_embd_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output.weight", {kD, kVocabPad}, kTypeQ8_0, s.q8_0(kD * kVocabPad, 0.004f));
	w.tensor("output_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
	for (uint32_t l = 0u; l < kLayers; l++) {
		const std::string b   = "blk." + std::to_string(l) + ".";
		const bool        swa = is_swa_layer(l);
		const uint32_t    ext = swa ? kWindow : kExtent;
		w.tensor(b + "attn_q.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_k.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_v.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_output.weight", {qd, kD}, kTypeQ8_0, s.q8_0(qd * kD, 0.003f));
		w.tensor(b + "attn_gate.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_rel.weight", {kD, kH * kRel}, kTypeQ8_0, s.q8_0(kD * kH * kRel, 0.003f));
		w.tensor(b + "attn_sink_proj.weight", {kD, kH}, kTypeBf16, s.bf16(kD * kH, 0.2f));
		w.tensor(b + "attn_q_clip.weight", {kHd, kH}, kTypeF32, s.f32(kHd * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_clip.weight", {kRel, kH}, kTypeF32, s.f32(kRel * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_bias.weight", {kRel, ext}, kTypeF32, s.f32(kRel * ext, 0.8f));
		w.tensor(b + "attn_k_conv.weight", {kConv, kvd}, kTypeF32, s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_v_conv.weight", {kConv, kvd}, kTypeF32, s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_post_conv.weight", {kConv, kD}, kTypeF32, s.f32(kConv * kD, 0.5f));
		w.tensor(b + "ffn_post_conv.weight", {kConv, kD}, kTypeF32, s.f32(kConv * kD, 0.5f));
		if (swa) {
			w.tensor(b + "attn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		} else {
			w.tensor(b + "attn_q_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_v_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16, s.bf16(kD * kConv * kHkv, 0.1f));
			w.tensor(b + "attn_v_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16, s.bf16(kD * kConv * kHkv, 0.1f));
		}
		if (l > 0u) {
			const uint32_t nq = swa ? 1u : 3u;
			w.tensor(b + "attn_res_query.weight", {kD, nq}, kTypeF32, s.f32(kD * nq, 0.5f));
		}
		w.tensor(b + "ffn_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
		w.tensor(b + "ffn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		w.tensor(b + "ffn_gate_inp.weight", {kD, kExperts}, kTypeF32, s.f32(kD * kExperts, 0.3f));
		w.tensor(b + "exp_probs_b.bias", {kExperts}, kTypeF32, s.f32(kExperts, 0.2f));
		if (l < 4u) {
			w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeNvfp4,
			         s.nvfp4(static_cast<size_t>(kD) * 2u * kFf * kExperts));
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeNvfp4,
			         s.nvfp4(static_cast<size_t>(kFf) * kD * kExperts));
			w.tensor(b + "ffn_gate_up_exps.scale", {kExperts}, kTypeF32, s.f32(kExperts, 0.3f, 1.0f));
			w.tensor(b + "ffn_down_exps.scale", {kExperts}, kTypeF32, s.f32(kExperts, 0.3f, 1.0f));
		} else {
			w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeQ8_0,
			         s.q8_0(static_cast<size_t>(kD) * 2u * kFf * kExperts, 0.002f));
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeQ8_0,
			         s.q8_0(static_cast<size_t>(kFf) * kD * kExperts, 0.002f));
		}
		if (l >= kLoopStart && l < kLoopEnd) {
			w.tensor(b + "loop_msg_query.weight", {kD, 4u}, kTypeF32, s.f32(kD * 4u, 0.5f));
			for (const char *c : {"q", "k", "v", "ffn"}) {
				const std::string cb = b + "loop_" + c + "_ctrl_";
				w.tensor(cb + "down.weight", {2u * kD, kRank}, kTypeF32, s.f32(2u * kD * kRank, 0.2f));
				w.tensor(cb + "gain.weight", {kRank, kD}, kTypeF32, s.f32(kRank * kD, 0.3f));
				w.tensor(cb + "forget.weight", {kRank, kD}, kTypeF32, s.f32(kRank * kD, 0.3f));
			}
		}
	}
	assert(w.write(path));
}

static void test_wave2_dense_and_moe()
{
	const fs::path    root  = g_tmp_root / "w2";
	std::error_code   ec;
	fs::remove_all(root, ec);
	fs::create_directories(root, ec);

	/* ---- Part A: Dense Llama (writes/lens/capped/dense routing/405) ---- */
	{
		const fs::path dense_gguf = root / "dense.gguf";
		const fs::path dense_dir  = root / "store_dense";
		write_ascii_llama_gguf(dense_gguf.string());

		ServerOptions opts;
		opts.engine.model_path = dense_gguf.string();
		opts.engine.mode       = ExecMode::SingleCpu;
		opts.port              = 0u;
		opts.model_alias       = "synth-dense";
		opts.scope_dir         = dense_dir.string();

		CinderServer srv;
		std::string  err;
		assert(srv.start(opts, &err) == 0);
		assert(srv.wait_ready(15000u, &err) == 0);
		srv.scope_server()->set_trace_cap_tokens(2u);
		const uint16_t port = srv.bound_port();

		/* 405 on wrong HTTP method */
		{
			JsonValue j;
			int       st = http_json_call(port, "POST", "/scope/api/status", "{}", j);
			assert(st == 405);
			assert(j["detail"].as_string() == "method not allowed");
		}

		/* Dense experts/grid returns null geometry, negative layer -> 400 */
		{
			JsonValue j;
			assert(http_json_call(port, "GET", "/scope/api/experts/grid?layer=0", "", j) == 200);
			assert(j["cols"].as_int() == 32);
			assert(j["rows"].is_null());
			assert(j["pos"].is_null());
			assert(j["num_experts"].is_null());
			assert(j["n_layers"].is_null());

			JsonValue jbad;
			assert(http_json_call(port, "GET", "/scope/api/experts/grid?layer=-1", "", jbad) == 400);
		}

		/* Wave 4 /scope/api/jobs returns 200; /scope/api/traces/:id still returns 501; Wave 3 routes return 200 */
		{
			JsonValue j200, j501;
			assert(http_json_call(port, "GET", "/scope/api/jobs", "", j200) == 200);
			assert(j200["latest"].is_null());
			assert(j200["jobs"].is_array());
			assert(http_json_call(port, "GET", "/scope/api/traces/some-id", "", j501) == 501);
			assert(j501["detail"].as_string() == "not available in this build");
			JsonValue jc, js;
			assert(http_json_call(port, "GET", "/scope/api/concepts", "", jc) == 200);
			assert(jc["steer_enabled"].as_bool() == false);
			assert(http_json_call(port, "GET", "/scope/api/steering", "", js) == 200);
		}

		/* SSE with lens=1&writes=1 + cap exceeded */
		int         sse_fd  = connect_loopback(port);
		const char *sse_req = "GET /scope/api/live?client=cdense&lens=1&writes=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
		assert(::send(sse_fd, sse_req, std::strlen(sse_req), 0) > 0);
		std::string sse_buf;
		for (int i = 0; i < 100; ++i) {
			char    tmp[1024];
			ssize_t n = ::recv(sse_fd, tmp, sizeof(tmp), MSG_DONTWAIT);
			if (n > 0) {
				sse_buf.append(tmp, static_cast<size_t>(n));
				if (sse_buf.find("\r\n\r\n") != std::string::npos)
					break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		assert(sse_buf.find("200 OK") != std::string::npos);

		const std::string chat_body =
		    R"({"model":"synth-dense","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0})";
		const std::string chat_req =
		    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
		    "Content-Type: application/json\r\nX-Scope-Trace: on\r\nX-Scope-Trace-Client: cdense\r\n"
		    "Content-Length: " +
		    std::to_string(chat_body.size()) + "\r\nConnection: close\r\n\r\n" + chat_body;
		std::string chat_resp = http_request(port, chat_req);
		assert(chat_resp.find("200 OK") != std::string::npos);

		recv_sse_until(sse_fd, "\"type\":\"end\"", sse_buf);
		auto evs = parse_sse_events(sse_buf);
		bool saw_token = false, saw_capped = false;
		std::string trace_id;
		for (auto &ev : evs) {
			const std::string ty = ev["type"].as_string();
			if (ty == "token") {
				saw_token = true;
				assert(ev["writes"].is_array() && !ev["writes"].as_array().empty());
				assert(ev["shares"].is_array() && !ev["shares"].as_array().empty());
				assert(ev["lens"].is_array() && !ev["lens"].as_array().empty());
				assert(ev["lens10"].is_object());
				assert(ev["lens_by"].as_string() == "logit");
			} else if (ty == "capped") {
				saw_capped = true;
				assert(ev["tokens"].as_int() == 2);
			} else if (ty == "end") {
				trace_id = ev["trace_id"].as_string();
			}
		}
		assert(saw_token && saw_capped && !trace_id.empty());
		::close(sse_fd);

		/* Dense model with no J-lenses: GET /scope/api/lens returns empty candidates (no bogus logit entry) */
		{
			JsonValue lj_dense;
			assert(http_json_call(port, "GET", "/scope/api/lens", "", lj_dense) == 200);
			assert(lj_dense["installed"].as_bool() == false);
			assert(lj_dense["candidates"].is_array() && lj_dense["candidates"].as_array().empty());
		}

		/* Dock-closed subscriber (no ?lens=1) still receives top-1 lens & records step timing */
		{
			int         min_fd  = connect_loopback(port);
			const char *min_req = "GET /scope/api/live?client=cmin HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
			assert(::send(min_fd, min_req, std::strlen(min_req), 0) > 0);
			std::string min_buf;
			for (int i = 0; i < 100; ++i) {
				char    tmp[1024];
				ssize_t n = ::recv(min_fd, tmp, sizeof(tmp), MSG_DONTWAIT);
				if (n > 0) {
					min_buf.append(tmp, static_cast<size_t>(n));
					if (min_buf.find("\r\n\r\n") != std::string::npos)
						break;
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
			}
			const std::string cbody = R"({"model":"synth-dense","max_tokens":3,"temperature":0,"messages":[{"role":"user","content":"ab"}]})";
			std::string creq = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
			                   "Content-Type: application/json\r\nX-Scope-Trace: on\r\n"
			                   "X-Scope-Trace-Client: cmin\r\nContent-Length: " +
			                   std::to_string(cbody.size()) + "\r\nConnection: close\r\n\r\n" + cbody;
			std::string cresp = http_request(port, creq);
			assert(cresp.find("HTTP/1.1 200 OK") == 0u);
			std::string raw_min = recv_sse_until(min_fd, "\"type\":\"end\"", min_buf, 5000);
			auto        mevs    = parse_sse_events(raw_min);
			bool        saw_top1_without_lens10 = false;
			for (auto &ev : mevs) {
				if (ev["type"].as_string() == "token") {
					assert(ev.find("lens") != nullptr && ev["lens"].is_array());
					assert(ev.find("lens_by") != nullptr && ev["lens_by"].as_string() == "logit");
					assert(ev.find("lens10") == nullptr);
					saw_top1_without_lens10 = true;
				}
			}
			assert(saw_top1_without_lens10);
			::close(min_fd);
		}

		/* Dense trace routing -> empty payload, missing trace -> 404 */
		{
			JsonValue rj;
			assert(http_json_call(port, "GET", "/scope/api/traces/" + trace_id + "/routing", "", rj) == 200);
			assert(rj["n"].as_int() == 0 && rj["L"].as_int() == 0 && rj["ids"].as_string().empty());

			JsonValue r404;
			assert(http_json_call(port, "GET", "/scope/api/traces/no-such-trace/routing", "", r404) == 404);
		}

		srv.stop();
	}

	/* ---- Part B: MoE Inkling-2 (J-lens hot-switch, layers, routing slabs, experts, model/link) ---- */
	{
		const fs::path moe_gguf = root / "moe.gguf";
		const fs::path moe_dir  = root / "store_moe";
		write_ascii_ink2_moe_gguf(moe_gguf.string(), 77u);
		const uint32_t kDepth = 10u; /* ink2_synth: 6 layers, loop [2,4) x 3 passes -> 10 visits */
		const uint32_t kDim   = ink2_synth::kD;

		/* Pre-seed synthetic J-lenses (valid + corrupt) & link candidates in ScopeStore */
		{
			ScopeStore seed;
			assert(seed.open(moe_dir.string()) == 0);
			ScopeModelRecord alt;
			alt.model_id      = "moe-alt";
			alt.checkpoint_id = "ckpt-alt";
			alt.n_layers      = kDepth;
			alt.d_model       = kDim;
			alt.n_experts     = ink2_synth::kExperts;
			alt.top_k         = ink2_synth::kTopK;
			assert(seed.upsert_model(alt) == 0);

			/* Same-shape model with zero data (must be excluded from link candidates). */
			ScopeModelRecord empty_alt = alt;
			empty_alt.model_id         = "moe-empty";
			empty_alt.checkpoint_id    = "ckpt-empty";
			assert(seed.upsert_model(empty_alt) == 0);

			/* Clean same-shape unlinked model to test successful link + auto-activation. */
			ScopeModelRecord fresh_alt = alt;
			fresh_alt.model_id         = "moe-fresh";
			fresh_alt.checkpoint_id    = "ckpt-fresh";
			assert(seed.upsert_model(fresh_alt) == 0);

			ScopeModelRecord mis = alt;
			mis.model_id         = "llama-mismatch";
			mis.checkpoint_id    = "ckpt-mismatch";
			mis.n_layers         = 32u;
			mis.d_model          = 4096u;
			assert(seed.upsert_model(mis) == 0);

			/* Seed a valid J-lens on ckpt-alt and a trace tally on moe-alt to test non-served decode guard. */
			write_synth_jlens_dir(moe_dir / "checkpoints" / "ckpt-alt" / "lenses" / "jlens-alt",
			                      kDepth, kDim, 0.91f, false);
			ScopeTraceWrite alt_tw;
			alt_tw.trace_id      = "alt-trace-1";
			alt_tw.rid           = "alt-rid-1";
			alt_tw.model_id      = "moe-alt";
			alt_tw.checkpoint_id = "ckpt-alt";
			alt_tw.prompt_tokens = {1};
			alt_tw.reply_tokens.assign(20u, 7);
			alt_tw.n_moe_layers = kDepth;
			alt_tw.expert_k     = ink2_synth::kTopK;
			alt_tw.routing_ids.assign(20u * kDepth * ink2_synth::kTopK, 0u);
			alt_tw.routing_shares.assign(20u * kDepth * ink2_synth::kTopK, 200u);
			assert(seed.write_trace_sync(alt_tw) == 0);

			const fs::path lenses_root = moe_dir / "checkpoints" / "synth-moe" / "lenses";
			write_synth_jlens_dir(lenses_root / "jlens-v1", kDepth, kDim, 0.88f, false);
			write_synth_jlens_dir(lenses_root / "bad-jlens", kDepth, kDim, 0.10f, true);
			seed.close();
		}

		ServerOptions opts;
		opts.engine.model_path = moe_gguf.string();
		opts.engine.mode       = ExecMode::SingleCpu;
		opts.port              = 0u;
		opts.model_alias       = "synth-moe";
		opts.scope_dir         = moe_dir.string();

		CinderServer srv;
		std::string  err;
		assert(srv.start(opts, &err) == 0);
		assert(srv.wait_ready(15000u, &err) == 0);
		uint16_t port = srv.bound_port();

		/* 1. GET /scope/api/lens & /scope/api/lens/layers */
		{
			JsonValue lj;
			assert(http_json_call(port, "GET", "/scope/api/lens", "", lj) == 200);
			assert(lj["model"].as_string() == "synth-moe");
			assert(lj["installed"].as_bool() == false);
			assert(lj["candidates"].is_array() && lj["candidates"].as_array().size() == 2u);

			JsonValue step_bad;
			assert(http_json_call(port, "POST", "/scope/api/lens/layers", R"({"step":99})", step_bad) == 400);
			JsonValue step_ok;
			assert(http_json_call(port, "POST", "/scope/api/lens/layers", R"({"step":1})", step_ok) == 200);
			assert(step_ok["at"].as_int() == 1);
			assert(step_ok["steps"].is_array() && step_ok["steps"].as_array().size() == 3u);
		}

		/* 2. POST /scope/api/lens/use: 404 unknown, 400 corrupt, 200 valid hot-switch */
		{
			JsonValue u404;
			assert(http_json_call(port, "POST", "/scope/api/lens/use", R"({"name":"nope"})", u404) == 404);
			JsonValue u400;
			assert(http_json_call(port, "POST", "/scope/api/lens/use", R"({"name":"bad-jlens"})", u400) == 400);
			JsonValue u200;
			assert(http_json_call(port, "POST", "/scope/api/lens/use", R"({"name":"jlens-v1"})", u200) == 200);
			assert(u200["lens"].as_string() == "jlens-v1");
			assert(u200["was"].as_string() == "logit");
			assert(u200["live"].is_string() && u200["live"].as_string() == "jlens-v1");

			JsonValue uauto;
			assert(http_json_call(port, "POST", "/scope/api/lens/use", R"({"name":"jlens"})", uauto) == 200);
			assert(uauto["lens"].as_string() == "jlens-v1");
			assert(uauto["was"].as_string() == "jlens-v1");
			assert(uauto["live"].is_string() && uauto["live"].as_string() == "jlens-v1");

			/* Non-served model returns live: null */
			JsonValue unon;
			assert(http_json_call(port, "POST", "/scope/api/lens/use",
			                      R"({"model":"moe-alt","name":"jlens-alt"})", unon) == 200);
			assert(unon["lens"].as_string() == "jlens-alt");
			assert(unon["live"].is_null());
			JsonValue lj2;
			assert(http_json_call(port, "GET", "/scope/api/lens", "", lj2) == 200);
			assert(lj2["installed"].as_bool() == true);
			assert(lj2["layers"].as_int() == static_cast<int64_t>(kDepth));

			JsonValue lyr;
			assert(http_json_call(port, "GET", "/scope/api/lens/layers", "", lyr) == 200);
			assert(lyr["edit_band"].is_array() && lyr["edit_band"].as_array().size() == 2u);
			assert(lyr["edit_band"].as_array()[0].as_int() == 2);
			assert(lyr["edit_band"].as_array()[1].as_int() == 5);
		}

		/* 3. Live MoE SSE + persist >= 18 tokens so spectral 2D grid computes */
		std::string last_trace_id;
		{
			int         sse_fd  = connect_loopback(port);
			const char *sse_req = "GET /scope/api/live?client=cmoe&experts=1&lens=1&writes=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
			assert(::send(sse_fd, sse_req, std::strlen(sse_req), 0) > 0);
			std::string sse_buf;
			for (int i = 0; i < 100; ++i) {
				char    tmp[1024];
				ssize_t n = ::recv(sse_fd, tmp, sizeof(tmp), MSG_DONTWAIT);
				if (n > 0) {
					sse_buf.append(tmp, static_cast<size_t>(n));
					if (sse_buf.find("\r\n\r\n") != std::string::npos)
						break;
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
			}

			bool verified_jlens_sse = false;
			for (int round = 0; round < 5; ++round) {
				const size_t      prev_sz = sse_buf.size();
				const std::string body =
				    R"({"model":"synth-moe","prompt":"hello","max_tokens":8,"temperature":0})";
				const std::string req =
				    "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
				    "Content-Type: application/json\r\nX-Scope-Trace: on\r\nX-Scope-Trace-Client: cmoe\r\n"
				    "Content-Length: " +
				    std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
				std::string resp = http_request(port, req);
				if (resp.find("200 OK") == std::string::npos) {
					std::fprintf(stderr, "unexpected completions resp:\n%s\n", resp.c_str());
					assert(false);
				}

				std::string slice;
				{
					char       tmp[4096];
					const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
					while (std::chrono::steady_clock::now() < deadline) {
						ssize_t n = ::recv(sse_fd, tmp, sizeof(tmp), MSG_DONTWAIT);
						if (n > 0)
							sse_buf.append(tmp, static_cast<size_t>(n));
						size_t ep = sse_buf.find("\"type\":\"end\"", prev_sz);
						if (ep != std::string::npos && sse_buf.find("\n\n\r\n", ep) != std::string::npos)
							break;
						if (n <= 0)
							std::this_thread::sleep_for(std::chrono::milliseconds(5));
					}
					slice = sse_buf.substr(prev_sz);
				}
				auto evs = parse_sse_events(slice);
				for (auto &ev : evs) {
					if (ev["type"].as_string() == "token") {
						assert(ev["lens_by"].as_string() == "jlens");
						assert(ev["lens10_logit"].is_object());
						assert(ev["experts"].is_array() &&
						       ev["experts"].as_array().size() == kDepth * ink2_synth::kTopK);
						assert(ev["expert_w"].is_array() &&
						       ev["expert_w"].as_array().size() == kDepth * ink2_synth::kTopK);
						assert(ev["expert_k"].as_int() == ink2_synth::kTopK);
						verified_jlens_sse = true;
					} else if (ev["type"].as_string() == "end") {
						last_trace_id = ev["trace_id"].as_string();
					}
				}
			}
			assert(verified_jlens_sse && !last_trace_id.empty());

			/* Verify step 1 rolling tps/replies */
			JsonValue lyr;
			assert(http_json_call(port, "GET", "/scope/api/lens/layers", "", lyr) == 200);
			auto &st1 = lyr["steps"].as_array()[1];
			assert(st1["replies"].as_int() >= 3);
			assert(st1["tps"].is_number() && st1["tps"].as_double() > 0.0);

			/* Switch to LENS_OFF (-1) and logit, verify lens omitted from SSE */
			JsonValue off_j;
			assert(http_json_call(port, "POST", "/scope/api/lens/layers", R"({"step":-1})", off_j) == 200);
			assert(off_j["at"].as_int() == -1);
			JsonValue lg_j;
			assert(http_json_call(port, "POST", "/scope/api/lens/use", R"({"name":"logit"})", lg_j) == 200);
			assert(lg_j["lens"].as_string() == "logit");

			const size_t      prev_sz = sse_buf.size();
			const std::string body = R"({"model":"synth-moe","prompt":"world","max_tokens":2,"temperature":0})";
			const std::string req =
			    "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
			    "Content-Type: application/json\r\nX-Scope-Trace: on\r\nX-Scope-Trace-Client: cmoe\r\n"
			    "Content-Length: " +
			    std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
			assert(http_request(port, req).find("200 OK") != std::string::npos);
			{
				char       tmp[4096];
				const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
				while (std::chrono::steady_clock::now() < deadline) {
					ssize_t n = ::recv(sse_fd, tmp, sizeof(tmp), MSG_DONTWAIT);
					if (n > 0)
						sse_buf.append(tmp, static_cast<size_t>(n));
					size_t ep = sse_buf.find("\"type\":\"end\"", prev_sz);
					if (ep != std::string::npos && sse_buf.find("\n\n\r\n", ep) != std::string::npos)
						break;
					if (n <= 0)
						std::this_thread::sleep_for(std::chrono::milliseconds(5));
				}
			}
			auto evs_off = parse_sse_events(sse_buf.substr(prev_sz));
			for (auto &ev : evs_off) {
				if (ev["type"].as_string() == "token")
					assert(ev.find("lens") == nullptr);
			}
			::close(sse_fd);
		}

		/* 4. GET /scope/api/traces/:id/routing?last=4 */
		{
			JsonValue rj;
			assert(http_json_call(port, "GET", "/scope/api/traces/" + last_trace_id + "/routing?last=4", "", rj) == 200);
			/* Also verify URL-decoded trace ID (%2D -> '-') */
			std::string enc_id = last_trace_id;
			if (size_t dash = enc_id.find('-'); dash != std::string::npos)
				enc_id.replace(dash, 1u, "%2D");
			JsonValue rj_enc;
			assert(http_json_call(port, "GET", "/scope/api/traces/" + enc_id + "/routing?last=4", "", rj_enc) == 200);
			assert(rj_enc["ids"].as_string() == rj["ids"].as_string());
			assert(rj["n"].as_int() == 4);
			assert(rj["L"].as_int() == static_cast<int64_t>(kDepth));
			assert(rj["k"].as_int() == static_cast<int64_t>(ink2_synth::kTopK));
			auto ids_raw = b64_decode(rj["ids"].as_string());
			auto w_raw   = b64_decode(rj["w"].as_string());
			const size_t expected_entries = 4u * kDepth * ink2_synth::kTopK;
			assert(ids_raw.size() == expected_entries * 2u);
			assert(w_raw.size() == expected_entries);
			uint16_t first_expert = static_cast<uint16_t>(ids_raw[0]) |
			                        static_cast<uint16_t>(static_cast<uint16_t>(ids_raw[1]) << 8);
			assert(first_expert < ink2_synth::kExperts);

			/* 5. Experts grid, specialists, expert detail (global & session) */
			JsonValue gj;
			assert(http_json_call(port, "GET", "/scope/api/experts/grid?layer=0", "", gj) == 200);
			assert(gj["num_experts"].as_int() == static_cast<int64_t>(ink2_synth::kExperts));
			assert(gj["n_layers"].as_int() == static_cast<int64_t>(kDepth));
			if (!gj["pos"].is_array() || gj["pos"].as_array().size() != ink2_synth::kExperts) {
				std::fprintf(stderr, "unexpected grid resp: %s\n", json_stringify(gj).c_str());
				assert(false);
			}

			JsonValue sp_all;
			assert(http_json_call(port, "GET", "/scope/api/experts/specialists?layer=0", "", sp_all) == 200);
			assert(sp_all["against"].as_string() == "tally");
			assert(sp_all["experts"].is_array() && !sp_all["experts"].as_array().empty());

			JsonValue sp_sess;
			assert(http_json_call(port, "GET", "/scope/api/experts/specialists?layer=0&client=cmoe", "", sp_sess) == 200);
			assert(sp_sess["against"].as_string() == "session");

			const int active_e = static_cast<int>(sp_all["experts"].as_array()[0]["e"].as_int());
			JsonValue ed;
			assert(http_json_call(port, "GET", "/scope/api/experts/expert?layer=0&e=" + std::to_string(active_e), "", ed) == 200);
			assert(ed["e"].as_int() == active_e);
			assert(ed["tokens"].as_int() >= 18);
			assert(ed["against"].as_string() == "tally");
			assert(ed["n"].as_int() > 0);
			assert(ed["share"].as_double() > 0.0);
			assert(ed["top"].is_array() && !ed["top"].as_array().empty());
			assert(ed["top"].as_array()[0].is_array() && ed["top"].as_array()[0].as_array().size() == 3u);
			assert(ed["overlaps"].is_array());
		}

		/* 6. Non-served ?model= experts query must NOT decode with served model's tokenizer */
		{
			JsonValue alt_ed;
			assert(http_json_call(port, "GET", "/scope/api/experts/expert?layer=0&e=0&model=moe-alt", "", alt_ed) == 200);
			assert(alt_ed["top"].is_array() && !alt_ed["top"].as_array().empty());
			assert(alt_ed["top"].as_array()[0].as_array()[0].as_string() == "#7");
		}

		/* 7. Model linking: boolean own, zero-data exclusion, 409 on own-data, link + auto-activate J-lens, persistence */
		{
			JsonValue gl;
			assert(http_json_call(port, "GET", "/scope/api/model/link", "", gl) == 200);
			assert(gl["linked"].as_bool() == false);
			assert(gl["own"].is_bool() && gl["own"].as_bool() == true);
			assert(gl["shape"]["n_layers"].as_int() == static_cast<int64_t>(kDepth));
			assert(gl["shape"]["width"].as_int() == static_cast<int64_t>(kDim));
			/* Only moe-alt has data; moe-empty and moe-fresh have 0 data and must be excluded. */
			assert(gl["candidates"].is_array() && gl["candidates"].as_array().size() == 1u);
			assert(gl["candidates"].as_array()[0]["name"].as_string() == "moe-alt");
			assert(gl["candidates"].as_array()[0]["lenses"].as_int() == 1);

			/* Linking a model that already has own data returns 409 Conflict. */
			JsonValue own_conflict;
			assert(http_json_call(port, "POST", "/scope/api/model/link", R"({"checkpoint":"moe-alt"})", own_conflict) == 409);

			JsonValue bad_shape;
			assert(http_json_call(port, "POST", "/scope/api/model/link",
			                      R"({"model":"moe-fresh","checkpoint":"llama-mismatch"})", bad_shape) == 400);
			JsonValue missing;
			assert(http_json_call(port, "POST", "/scope/api/model/link",
			                      R"({"model":"moe-fresh","checkpoint":"no-ckpt"})", missing) == 404);

			JsonValue gl_fresh;
			assert(http_json_call(port, "GET", "/scope/api/model/link?model=moe-fresh", "", gl_fresh) == 200);
			assert(gl_fresh["own"].is_bool() && gl_fresh["own"].as_bool() == false);
			assert(gl_fresh["candidates"].is_array() && gl_fresh["candidates"].as_array().size() == 2u);

			JsonValue ok;
			assert(http_json_call(port, "POST", "/scope/api/model/link",
			                      R"({"model":"moe-fresh","checkpoint":"moe-alt"})", ok) == 200);
			assert(ok["checkpoint"].as_string() == "ckpt-alt");
			assert(ok["lenses"].as_int() == 1);
			assert(ok.find("note") == nullptr);

			JsonValue conflict;
			assert(http_json_call(port, "POST", "/scope/api/model/link",
			                      R"({"model":"moe-fresh","checkpoint":"moe-alt"})", conflict) == 409);

			JsonValue unlinked;
			assert(http_json_call(port, "POST", "/scope/api/model/link",
			                      R"({"model":"moe-fresh","checkpoint":""})", unlinked) == 200);

			/* Switch to step 2 + jlens-v1 before stop to verify persistence on restart */
			JsonValue s2, jv1;
			assert(http_json_call(port, "POST", "/scope/api/lens/layers", R"({"step":2})", s2) == 200);
			assert(http_json_call(port, "POST", "/scope/api/lens/use", R"({"name":"jlens-v1"})", jv1) == 200);
		}
		srv.stop();

		/* Restart on same scope_dir and verify persisted step & active J-lens restored */
		CinderServer srv2;
		assert(srv2.start(opts, &err) == 0);
		assert(srv2.wait_ready(15000u, &err) == 0);
		port = srv2.bound_port();
		{
			JsonValue lyr, lj;
			assert(http_json_call(port, "GET", "/scope/api/lens/layers", "", lyr) == 200);
			assert(lyr["at"].as_int() == 2);
			assert(http_json_call(port, "GET", "/scope/api/lens", "", lj) == 200);
			assert(lj["installed"].as_bool() == true);
		}
		srv2.stop();

		/* Serve clean alias moe-fresh (no own lenses), link to moe-alt, verify J-lens auto-activates live */
		ServerOptions opts3 = opts;
		opts3.model_alias   = "moe-fresh";
		CinderServer srv3;
		assert(srv3.start(opts3, &err) == 0);
		assert(srv3.wait_ready(15000u, &err) == 0);
		port = srv3.bound_port();
		{
			JsonValue lj_pre, link_ok, lj_post;
			assert(http_json_call(port, "GET", "/scope/api/lens", "", lj_pre) == 200);
			assert(lj_pre["installed"].as_bool() == false);
			assert(lj_pre["candidates"].is_array() && lj_pre["candidates"].as_array().empty());

			assert(http_json_call(port, "POST", "/scope/api/model/link",
			                      R"({"checkpoint":"moe-alt"})", link_ok) == 200);
			assert(link_ok["checkpoint"].as_string() == "ckpt-alt");
			assert(link_ok["lenses"].as_int() == 1);
			assert(link_ok.find("note") == nullptr);

			assert(http_json_call(port, "GET", "/scope/api/lens", "", lj_post) == 200);
			assert(lj_post["installed"].as_bool() == true);
			assert(lj_post["layers"].as_int() == static_cast<int64_t>(kDepth));
		}
		srv3.stop();
	}

	fs::remove_all(root, ec);
}

static std::string write_ascii_qwen4exp_ple_gguf(const std::string &path, uint32_t seed)
{
	const uint32_t NH = 4u, NKV = 2u, HD = 16u, D = NH * HD;
	const uint32_t conv_k = 4u, ssm_kh = 2u, ssm_vh = 2u, ssm_kd = HD, ssm_vd = HD;
	const uint32_t ssm_in = ssm_vh * ssm_vd, ssm_qkv = 2u * ssm_kh * ssm_kd + ssm_in;
	const uint32_t NE = 4u, TOPK = 2u, DFF_E = 32u, DFF_S = 32u;
	const uint32_t hc_mult = 2u, hc_lr = 16u, hc_dim = D * hc_mult;
	const uint32_t idx_nh = 2u, idx_hd = 16u, idx_topk = 2u, idx_kpool = 2u;
	const uint32_t ple_ng = 3u, ple_nh = 4u, ple_hd = 16u, ple_in = ple_nh * ple_hd;
	const uint32_t ple_ck = 4u, ple_rows = 128u;
	const float    s = 1.0f / std::sqrt(static_cast<float>(D));

	std::vector<std::string> vocab;
	for (char c = 'a'; c <= 'z'; ++c)
		vocab.emplace_back(1u, c);
	for (char c = '0'; c <= '9'; ++c)
		vocab.emplace_back(1u, c);
	vocab.push_back("\xC4\xA0");
	vocab.push_back("\xC4\x8A");
	vocab.push_back(":");
	vocab.push_back("<|eos|>");
	const uint32_t V = static_cast<uint32_t>(vocab.size());

	struct QWriter {
		struct Kv {
			std::string          key;
			uint32_t             type;
			std::vector<uint8_t> val;
		};
		struct Ten {
			std::string           name;
			std::vector<uint64_t> dims;
			std::vector<uint8_t>  data;
		};
		std::vector<Kv>  kvs;
		std::vector<Ten> tens;
		static void pod(std::vector<uint8_t> &b, uint32_t v)
		{
			const auto *p = reinterpret_cast<const uint8_t *>(&v);
			b.insert(b.end(), p, p + sizeof(v));
		}
		static void pod(std::vector<uint8_t> &b, uint64_t v)
		{
			const auto *p = reinterpret_cast<const uint8_t *>(&v);
			b.insert(b.end(), p, p + sizeof(v));
		}
		static void pod(std::vector<uint8_t> &b, float v)
		{
			const auto *p = reinterpret_cast<const uint8_t *>(&v);
			b.insert(b.end(), p, p + sizeof(v));
		}
		static void astr(std::vector<uint8_t> &b, const std::string &x)
		{
			pod(b, uint64_t(x.size()));
			b.insert(b.end(), x.begin(), x.end());
		}
		void u32(const std::string &k, uint32_t v)
		{
			Kv kv{k, 4u, {}};
			pod(kv.val, v);
			kvs.push_back(std::move(kv));
		}
		void f32(const std::string &k, float v)
		{
			Kv kv{k, 6u, {}};
			pod(kv.val, v);
			kvs.push_back(std::move(kv));
		}
		void str(const std::string &k, const std::string &v)
		{
			Kv kv{k, 8u, {}};
			astr(kv.val, v);
			kvs.push_back(std::move(kv));
		}
		void str_arr(const std::string &k, const std::vector<std::string> &v)
		{
			Kv kv{k, 9u, {}};
			pod(kv.val, uint32_t(8u));
			pod(kv.val, uint64_t(v.size()));
			for (const auto &x : v)
				astr(kv.val, x);
			kvs.push_back(std::move(kv));
		}
		void u32_arr(const std::string &k, const std::vector<uint32_t> &v)
		{
			Kv kv{k, 9u, {}};
			pod(kv.val, uint32_t(4u));
			pod(kv.val, uint64_t(v.size()));
			for (uint32_t x : v)
				pod(kv.val, x);
			kvs.push_back(std::move(kv));
		}
		void u64_arr(const std::string &k, const std::vector<uint64_t> &v)
		{
			Kv kv{k, 9u, {}};
			pod(kv.val, uint32_t(10u));
			pod(kv.val, uint64_t(v.size()));
			for (uint64_t x : v)
				pod(kv.val, x);
			kvs.push_back(std::move(kv));
		}
		void f32_ten(const std::string &n, std::vector<uint64_t> dims, const std::vector<float> &vals)
		{
			Ten t{n, std::move(dims), {}};
			t.data.resize(vals.size() * sizeof(float));
			std::memcpy(t.data.data(), vals.data(), t.data.size());
			tens.push_back(std::move(t));
		}
		bool write(const std::string &p) const
		{
			std::vector<uint8_t> b{'G', 'G', 'U', 'F'};
			pod(b, uint32_t(3u));
			pod(b, uint64_t(tens.size()));
			pod(b, uint64_t(kvs.size()));
			for (const auto &kv : kvs) {
				astr(b, kv.key);
				pod(b, kv.type);
				b.insert(b.end(), kv.val.begin(), kv.val.end());
			}
			uint64_t off = 0u;
			for (const auto &t : tens) {
				astr(b, t.name);
				pod(b, uint32_t(t.dims.size()));
				for (uint64_t d : t.dims)
					pod(b, d);
				pod(b, uint32_t(0u));
				pod(b, off);
				off = (off + t.data.size() + 31u) & ~uint64_t(31u);
			}
			while ((b.size() & 31u) != 0u)
				b.push_back(0u);
			for (const auto &t : tens) {
				b.insert(b.end(), t.data.begin(), t.data.end());
				while ((b.size() & 31u) != 0u)
					b.push_back(0u);
			}
			std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
			ofs.write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
			return ofs.good();
		}
	} w;

	std::mt19937 rng(seed);
	auto rf = [&](size_t n, float sc) {
		std::uniform_real_distribution<float> d(-sc, sc);
		std::vector<float>                    out(n);
		for (float &x : out)
			x = d(rng);
		return out;
	};
	auto nf = [&](size_t n) {
		std::uniform_real_distribution<float> d(0.8f, 1.2f);
		std::vector<float>                    out(n);
		for (float &x : out)
			x = d(rng);
		return out;
	};

	const std::string a = "qwen4exp";
	w.str("general.architecture", a);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", V - 1u);
	w.u32(a + ".block_count", 2u);
	w.u32(a + ".embedding_length", D);
	w.u32(a + ".attention.head_count", NH);
	w.u32(a + ".attention.head_count_kv", NKV);
	w.u32(a + ".attention.key_length", HD);
	w.u32(a + ".rope.dimension_count", HD / 2u);
	w.u32(a + ".context_length", 128u);
	w.f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
	w.f32(a + ".rope.freq_base", 10000.0f);
	w.u32(a + ".expert_count", NE);
	w.u32(a + ".expert_used_count", TOPK);
	w.u32(a + ".expert_feed_forward_length", DFF_E);
	w.u32(a + ".expert_shared_feed_forward_length", DFF_S);
	w.u32(a + ".full_attention_interval", 2u);
	w.u32(a + ".ssm.conv_kernel", conv_k);
	w.u32(a + ".ssm.state_size", ssm_kd);
	w.u32(a + ".ssm.group_count", ssm_kh);
	w.u32(a + ".ssm.time_step_rank", ssm_vh);
	w.u32(a + ".ssm.inner_size", ssm_in);
	w.u32(a + ".hyper_connection.count", hc_mult);
	w.u32(a + ".hyper_connection.low_rank", hc_lr);
	w.u32(a + ".attention.indexer.head_count", idx_nh);
	w.u32(a + ".attention.indexer.key_length", idx_hd);
	w.u32(a + ".attention.indexer.top_k", idx_topk);
	w.u32_arr(a + ".attention.compress_ratios", {0u, idx_kpool});
	w.u32_arr(a + ".ple.layers", {0u});
	w.u32(a + ".ple.ngram_size", ple_ng);
	w.u32(a + ".ple.heads_per_ngram", 2u);
	w.u32(a + ".ple.conv_kernel", ple_ck);
	w.u32(a + ".ple.eos_token_id", V - 1u);
	w.u32(a + ".ple.image_token_id", V - 2u);
	w.u32(a + ".embedding_length_per_layer_input", ple_hd);
	w.u64_arr(a + ".ple.layer_multipliers", {23703573157769ull, 20109073645365ull, 8052911324071ull});
	w.u64_arr(a + ".ple.head_offsets", {0ull, 31ull, 61ull, 91ull});
	w.u64_arr(a + ".ple.head_vocab_sizes", {31ull, 29ull, 29ull, 31ull});

	const float shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
	w.f32_ten("token_embd.weight", {D, V}, rf(static_cast<size_t>(D) * V, 0.25f));
	w.f32_ten("output_hc_norm.weight", {hc_dim}, nf(hc_dim));
	w.f32_ten("output_hc_down.weight", {hc_dim, hc_lr}, rf(hc_dim * hc_lr, shc));
	w.f32_ten("output_hc_up.weight", {hc_lr, hc_dim}, rf(hc_lr * hc_dim, 0.15f));
	w.f32_ten("output.weight", {D, V}, rf(static_cast<size_t>(D) * V, s * 2.0f));
	w.f32_ten("per_layer_token_embd.weight", {ple_hd, ple_rows}, rf(ple_hd * ple_rows, 0.65f));

	for (uint32_t l = 0u; l < 2u; ++l) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.f32_ten(p + "hc_attn_norm.weight", {hc_dim}, nf(hc_dim));
		w.f32_ten(p + "hc_attn_down.weight", {hc_dim, hc_lr}, rf(hc_dim * hc_lr, shc));
		w.f32_ten(p + "hc_attn_up.weight", {hc_lr, hc_dim}, rf(hc_lr * hc_dim, 0.15f));
		w.f32_ten(p + "hc_attn_inject.weight", {hc_dim, hc_mult}, rf(hc_dim * hc_mult, shc));
		w.f32_ten(p + "hc_ffn_norm.weight", {hc_dim}, nf(hc_dim));
		w.f32_ten(p + "hc_ffn_down.weight", {hc_dim, hc_lr}, rf(hc_dim * hc_lr, shc));
		w.f32_ten(p + "hc_ffn_up.weight", {hc_lr, hc_dim}, rf(hc_lr * hc_dim, 0.15f));
		w.f32_ten(p + "hc_ffn_inject.weight", {hc_dim, hc_mult}, rf(hc_dim * hc_mult, shc));
		if (l == 0u) {
			w.f32_ten(p + "ple_key.weight", {ple_in, hc_dim}, rf(ple_in * hc_dim, s * 2.0f));
			w.f32_ten(p + "ple_value.weight", {ple_in, D}, rf(ple_in * D, s * 2.0f));
			w.f32_ten(p + "ple_norm_key.weight", {hc_dim}, nf(hc_dim));
			w.f32_ten(p + "ple_norm_query.weight", {hc_dim}, nf(hc_dim));
			w.f32_ten(p + "ple_norm_conv.weight", {hc_dim}, nf(hc_dim));
			w.f32_ten(p + "ple_conv1d.weight", {ple_ck, hc_dim}, rf(ple_ck * hc_dim, 0.35f));
			w.f32_ten(p + "attn_qkv.weight", {D, ssm_qkv}, rf(D * ssm_qkv, s));
			w.f32_ten(p + "attn_gate.weight", {D, ssm_in}, rf(D * ssm_in, s));
			w.f32_ten(p + "ssm_alpha.weight", {D, ssm_vh}, rf(D * ssm_vh, s));
			w.f32_ten(p + "ssm_beta.weight", {D, ssm_vh}, rf(D * ssm_vh, s));
			w.f32_ten(p + "ssm_dt.bias", {ssm_vh}, rf(ssm_vh, 0.2f));
			w.f32_ten(p + "ssm_a", {ssm_vh}, {-0.35f, -0.50f});
			w.f32_ten(p + "ssm_conv1d.weight", {conv_k, ssm_qkv}, rf(conv_k * ssm_qkv, 0.25f));
			w.f32_ten(p + "ssm_norm.weight", {ssm_vd}, nf(ssm_vd));
			w.f32_ten(p + "ssm_out.weight", {ssm_in, D}, rf(ssm_in * D, s * 2.0f));
		} else {
			w.f32_ten(p + "attn_q_norm.weight", {HD}, nf(HD));
			w.f32_ten(p + "attn_k_norm.weight", {HD}, nf(HD));
			w.f32_ten(p + "attn_q.weight", {D, 2u * NH * HD}, rf(D * 2u * NH * HD, s));
			w.f32_ten(p + "attn_k.weight", {D, NKV * HD}, rf(D * NKV * HD, s));
			w.f32_ten(p + "attn_v.weight", {D, NKV * HD}, rf(D * NKV * HD, s));
			w.f32_ten(p + "attn_output.weight", {NH * HD, D}, rf(NH * HD * D, s * 2.0f));
			w.f32_ten(p + "indexer.q_proj.weight", {D, idx_nh * idx_hd}, rf(D * idx_nh * idx_hd, s));
			w.f32_ten(p + "indexer.k_proj.weight", {D, idx_hd}, rf(D * idx_hd, s));
			w.f32_ten(p + "indexer.q_norm.weight", {idx_hd}, nf(idx_hd));
			w.f32_ten(p + "indexer.k_norm.weight", {idx_hd}, nf(idx_hd));
		}
		w.f32_ten(p + "ffn_gate_inp.weight", {D, NE}, rf(D * NE, 0.25f));
		w.f32_ten(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, rf(D * DFF_E * NE, s));
		w.f32_ten(p + "ffn_up_exps.weight", {D, DFF_E, NE}, rf(D * DFF_E * NE, s));
		w.f32_ten(p + "ffn_down_exps.weight", {DFF_E, D, NE}, rf(DFF_E * D * NE, s * 2.0f));
		w.f32_ten(p + "ffn_gate_inp_shexp.weight", {D}, rf(D, 0.2f));
		w.f32_ten(p + "ffn_gate_shexp.weight", {D, DFF_S}, rf(D * DFF_S, s));
		w.f32_ten(p + "ffn_up_shexp.weight", {D, DFF_S}, rf(D * DFF_S, s));
		w.f32_ten(p + "ffn_down_shexp.weight", {DFF_S, D}, rf(DFF_S * D, s * 2.0f));
	}
	return w.write(path) ? path : "";
}

static int http_json_call_hdrs(uint16_t                                                port,
                               const std::string                                      &method,
                               const std::string                                      &path,
                               const std::string                                      &body,
                               const std::vector<std::pair<std::string, std::string>> &extra_hdrs,
                               JsonValue                                              &out)
{
	std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
	for (const auto &kv : extra_hdrs)
		req += kv.first + ": " + kv.second + "\r\n";
	if (!body.empty()) {
		req += "Content-Type: application/json\r\nContent-Length: " +
		       std::to_string(body.size()) + "\r\n";
	}
	req += "Connection: close\r\n\r\n" + body;
	std::string resp = http_request(port, req);
	size_t      sp1  = resp.find(' ');
	assert(sp1 != std::string::npos);
	int    status = std::atoi(resp.c_str() + sp1 + 1u);
	size_t hdr    = resp.find("\r\n\r\n");
	assert(hdr != std::string::npos);
	std::string rbody = resp.substr(hdr + 4u);
	if (!rbody.empty()) {
		int rc = json_parse(rbody, out);
		assert(rc == 0);
	}
	return status;
}

static void test_wave3_steering_words_and_edit()
{
	const fs::path    root  = g_tmp_root / "w3";
	std::error_code   ec;
	fs::remove_all(root, ec);
	fs::create_directories(root, ec);

	const fs::path model_path = root / "dense2.gguf";
	const fs::path scope_dir  = root / "scope";
	write_ascii_llama_gguf(model_path.string(), 2u, /*with_think_tokens=*/true);

	/* Install J-lens with edit_band [0, 1] + 2 concepts ('warm' with norms/profile/cal/chats, 'bare' without norms) */
	write_synth_jlens_dir(scope_dir / "checkpoints" / "synth-steer" / "lenses" / "jlens-edit",
	                      2u, 32u, 0.85f, false, 0u, 1u);
	{
		const fs::path warm_dir = scope_dir / "checkpoints" / "synth-steer" / "concepts" / "warm";
		fs::create_directories(warm_dir, ec);
		std::map<std::string, ScopeTensor> wt;
		ScopeTensor v0;
		v0.shape = {32u};
		v0.data.assign(32u, 0.0f);
		v0.data[0] = 1.0f;
		wt["layer_0"] = v0;
		ScopeTensor v1;
		v1.shape = {32u};
		v1.data.assign(32u, 0.0f);
		v1.data[1] = 1.0f;
		wt["layer_1"] = v1;
		ScopeTensor ln;
		ln.shape = {2u};
		ln.data  = {5.0f, 5.0f};
		wt["layer_norms"] = ln;
		assert(write_scope_safetensors((warm_dir / "vectors.safetensors").string(), wt) == 0);
		std::ofstream(warm_dir / "profile.json")
		    << R"({"title":"Warmth","description":"Warm tone","reader":{"best_layer":0},"steer":{"layer":0,"default_dose":0.5}})";
		std::ofstream(warm_dir / "calibration.json")
		    << R"({"layer":0,"turns":3,"default_dose":0.5,"good":0.9,"plain":0.1,"strengths":[0.25,0.5,1.0]})";
		std::ofstream(warm_dir / "chats.json")
		    << R"({"dose":0.5,"conversations":[{"prompt":"hi","reply":"warm hi"}],"by_dose":{"0.25":{"dose":0.25,"conversations":[{"prompt":"hi","reply":"mild hi"}]}}})";

		const fs::path bare_dir = scope_dir / "checkpoints" / "synth-steer" / "concepts" / "bare";
		fs::create_directories(bare_dir, ec);
		std::map<std::string, ScopeTensor> bt;
		bt["layer_0"] = v0;
		assert(write_scope_safetensors((bare_dir / "vectors.safetensors").string(), bt) == 0);
	}

	ServerOptions opts;
	opts.host                    = "127.0.0.1";
	opts.port                    = 0;
	opts.model_alias             = "synth-steer";
	opts.engine.model_path       = model_path.string();
	opts.engine.mode             = ExecMode::SingleCpu;
	opts.engine.context_len      = 128u;
	opts.engine.max_tokens       = 8u;
	opts.reasoning_format        = ReasoningFormat::DeepSeek;
	opts.scope_dir               = scope_dir.string();

	CinderServer srv;
	std::string  err;
	assert(srv.start(opts, &err) == 0);
	assert(srv.wait_ready(15000u, &err) == 0);
	const uint16_t port = srv.bound_port();

	/* 1. Status caps: edit_at is false before J-lens activation, true after activating jlens-edit */
	{
		JsonValue st0;
		assert(http_json_call(port, "GET", "/scope/api/status", "", st0) == 200);
		assert(st0["chat"]["synth-steer"]["edit"].as_bool() == false);
		JsonValue juse;
		assert(http_json_call(port, "POST", "/scope/api/lens/use", R"({"name":"jlens-edit"})", juse) == 200);

		JsonValue st;
		assert(http_json_call(port, "GET", "/scope/api/status", "", st) == 200);
		assert(st["caps"].is_array());
		bool has_edit_at = false, has_lookup = false;
		for (const auto &c : st["caps"].as_array()) {
			if (c.as_string() == "edit_at")
				has_edit_at = true;
			if (c.as_string() == "lookup")
				has_lookup = true;
		}
		assert(has_edit_at);
		assert(!has_lookup);
		assert(st["chat"]["synth-steer"]["edit"].as_bool() == true);
	}

	/* 2. GET /scope/api/concepts, /scope/api/steering, /scope/api/steering/warm/chats */
	{
		JsonValue jc;
		assert(http_json_call(port, "GET", "/scope/api/concepts", "", jc) == 200);
		assert(jc["model"].as_string() == "synth-steer");
		assert(jc["steer_enabled"].as_bool() == false);
		assert(jc["norms_note"].is_string());
		assert(jc["concepts"].is_array() && jc["concepts"].as_array().size() == 2u);
		assert(jc["library"].is_array() && jc["library"].as_array().empty());

		JsonValue js;
		assert(http_json_call(port, "GET", "/scope/api/steering", "", js) == 200);
		assert(js["checkpoint"].as_string() == "synth-steer");
		assert(js["concepts"].is_array() && js["concepts"].as_array().size() == 2u);
		bool found_warm = false;
		for (const auto &c : js["concepts"].as_array()) {
			if (c.find("name") && c.find("name")->as_string() == "warm") {
				found_warm = true;
				assert(c.find("chat_stale")->as_bool() == false);
				const JsonValue *chat = c.find("chat");
				assert(chat != nullptr && chat->is_object());
				assert(chat->find("layer")->as_int() == 0);
				assert(chat->find("turns")->as_int() == 3);
				assert(chat->find("strengths")->is_array() &&
				       chat->find("strengths")->as_array().size() == 3u);
			}
		}
		assert(found_warm);

		JsonValue jch, jch_d, jch_404;
		assert(http_json_call(port, "GET", "/scope/api/steering/warm/chats", "", jch) == 200);
		assert(std::fabs(jch["dose"].as_double() - 0.5) < 1e-6);
		assert(http_json_call(port, "GET", "/scope/api/steering/warm/chats?dose=0.25", "", jch_d) == 200);
		assert(std::fabs(jch_d["dose"].as_double() - 0.25) < 1e-6);
		assert(http_json_call(port, "GET", "/scope/api/steering/nope/chats", "", jch_404) == 404);
	}

	/* 3. Lookup on dense non-PLE model -> 400 */
	{
		JsonValue jlk;
		assert(http_json_call(port, "POST", "/scope/api/lookup",
		                      R"({"trace":"any","client":"c","ask":"a1"})", jlk) == 400);
	}

	/* 4. Steering disabled -> 403 across all 4 generation endpoints */
	{
		JsonValue j403;
		assert(http_json_call_hdrs(
		           port, "POST", "/v1/chat/completions",
		           R"({"model":"synth-steer","messages":[{"role":"user","content":"abc"}],"max_tokens":4,"temperature":0})",
		           {{"X-Scope-Steer", "warm@2.0/0"}}, j403) == 403);
		assert(http_json_call_hdrs(
		           port, "POST", "/v1/completions",
		           R"({"model":"synth-steer","prompt":"abc","max_tokens":4,"temperature":0})",
		           {{"X-Scope-Steer", "warm@2.0/0"}}, j403) == 403);
		assert(http_json_call_hdrs(
		           port, "POST", "/v1/messages",
		           R"({"model":"synth-steer","messages":[{"role":"user","content":"abc"}],"max_tokens":4,"temperature":0})",
		           {{"X-Scope-Steer", "warm@2.0/0"}}, j403) == 403);
		assert(http_json_call_hdrs(
		           port, "POST", "/v1/responses",
		           R"({"model":"synth-steer","input":"abc","max_tokens":4,"temperature":0})",
		           {{"X-Scope-Steer", "warm@2.0/0"}}, j403) == 403);
	}

	/* 5. Enable steering via POST /scope/api/steer */
	{
		JsonValue jst;
		assert(http_json_call(port, "POST", "/scope/api/steer", R"({"enabled":true})", jst) == 200);
		assert(jst["steer_enabled"].as_bool() == true);
	}

	/* 6. Baseline vs Steered vs Baseline (KV / PrefixCache isolation) + untraced steer */
	std::string base_rid;
	double      base_lp0  = 0.0;
	std::string base_text;
	{
		int         sse_fd  = connect_loopback(port);
		const char *sse_req = "GET /scope/api/live?client=csteer HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
		assert(::send(sse_fd, sse_req, std::strlen(sse_req), 0) > 0);
		std::string sse_buf;
		for (int i = 0; i < 100; ++i) {
			char    tmp[1024];
			ssize_t n = ::recv(sse_fd, tmp, sizeof(tmp), MSG_DONTWAIT);
			if (n > 0) {
				sse_buf.append(tmp, static_cast<size_t>(n));
				if (sse_buf.find("\r\n\r\n") != std::string::npos)
					break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}

		const std::string cbody =
		    R"({"model":"synth-steer","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0,"logprobs":true})";
		JsonValue jbase;
		assert(http_json_call_hdrs(port, "POST", "/v1/chat/completions", cbody,
		                           {{"X-Scope-Trace", "on"}, {"X-Scope-Trace-Client", "csteer"}},
		                           jbase) == 200);
		base_text = jbase["choices"].as_array()[0]["message"]["content"].as_string();
		base_lp0  = jbase["choices"].as_array()[0]["logprobs"]["content"].as_array()[0]["logprob"].as_double();

		recv_sse_until(sse_fd, "\"type\":\"end\"", sse_buf);
		auto evs = parse_sse_events(sse_buf);
		for (const auto &ev : evs) {
			if (ev.find("type") && ev.find("type")->as_string() == "end")
				base_rid = ev.find("trace_id")->as_string();
		}
		assert(!base_rid.empty());

		/* Steered request changes output/logprobs */
		JsonValue jsteer;
		assert(http_json_call_hdrs(port, "POST", "/v1/chat/completions", cbody,
		                           {{"X-Scope-Steer", "warm@8.0/0"}}, jsteer) == 200);
		const double      steer_lp0  = jsteer["choices"].as_array()[0]["logprobs"]["content"].as_array()[0]["logprob"].as_double();
		const std::string steer_text = jsteer["choices"].as_array()[0]["message"]["content"].as_string();
		assert(steer_text != base_text || std::fabs(steer_lp0 - base_lp0) > 1e-4);

		/* Immediate unsteered repeat matches baseline identically (no KV contamination) */
		JsonValue jbase2;
		assert(http_json_call_hdrs(port, "POST", "/v1/chat/completions", cbody, {}, jbase2) == 200);
		assert(jbase2["choices"].as_array()[0]["message"]["content"].as_string() == base_text);
		assert(std::fabs(jbase2["choices"].as_array()[0]["logprobs"]["content"].as_array()[0]["logprob"].as_double() - base_lp0) < 1e-5);

		/* 6b. Non-loopback X-Scope-Steer / X-Scope-Edit rejected with 403 */
		{
			GenerateRequest       dummy_req;
			dummy_req.prompt_ids = {0, 1};
			std::function<void(uint32_t)>                op;
			std::function<void(const ScopeTokenEvent &)> ot;
			ScopeHookError                               herr;
			Tokenizer                                    empty_tok;
			(void)srv.scope_server()->attach_request_hooks(
			    {{"x-scope-steer", "warm@1.0/0"}}, "synth-steer", empty_tok, dummy_req, op, ot,
			    /*peer_is_loopback=*/false, &herr);
			assert(herr.http_status == 403);
			herr = ScopeHookError{};
			(void)srv.scope_server()->attach_request_hooks(
			    {{"x-scope-edit", base_rid + "@1 warm@1.0/0"}}, "synth-steer", empty_tok, dummy_req, op, ot,
			    /*peer_is_loopback=*/false, &herr);
			assert(herr.http_status == 403);
		}

		/* 6c. Steered 200 OK on /v1/completions, /v1/messages, and /v1/responses */
		{
			JsonValue jcomp, jmsg, jresp;
			assert(http_json_call_hdrs(
			           port, "POST", "/v1/completions",
			           R"({"model":"synth-steer","prompt":"abc","max_tokens":3,"temperature":0})",
			           {{"X-Scope-Steer", "warm@4.0/0"}}, jcomp) == 200);
			assert(jcomp["choices"].is_array() && !jcomp["choices"].as_array().empty());
			assert(http_json_call_hdrs(
			           port, "POST", "/v1/messages",
			           R"({"model":"synth-steer","messages":[{"role":"user","content":"abc"}],"max_tokens":3,"temperature":0})",
			           {{"X-Scope-Steer", "warm@4.0/0"}}, jmsg) == 200);
			assert(jmsg["content"].is_array());
			assert(http_json_call_hdrs(
			           port, "POST", "/v1/responses",
			           R"({"model":"synth-steer","input":"abc","max_tokens":3,"temperature":0})",
			           {{"X-Scope-Steer", "warm@4.0/0"}}, jresp) == 200);
			assert(jresp["output"].is_array());
		}

		/* 7. POST /scope/api/steer/words: 409 collision, 400 malformed ids, multi-id/multi-word */
		JsonValue j409, jw_bad1, jw_bad2, jw_id, jw_multi_id, jw_cut;
		assert(http_json_call(port, "POST", "/scope/api/steer/words",
		                      R"({"model":"synth-steer","name":"warm","words":["a"],"ids":[0]})", j409) == 409);
		assert(http_json_call(port, "POST", "/scope/api/steer/words",
		                      R"({"model":"synth-steer","name":"bad1","words":["a"],"ids":3})", jw_bad1) == 400);
		assert(http_json_call(port, "POST", "/scope/api/steer/words",
		                      R"({"model":"synth-steer","name":"bad2","words":["a"],"ids":[]})", jw_bad2) == 400);
		assert(http_json_call(port, "POST", "/scope/api/steer/words",
		                      R"({"model":"synth-steer","name":"tok3","words":["d"],"ids":[3]})", jw_id) == 200);
		assert(jw_id["name"].as_string() == "tok3");
		assert(jw_id["band"].as_array().size() == 2u &&
		       jw_id["band"].as_array()[0].as_int() == 0 && jw_id["band"].as_array()[1].as_int() == 1);
		assert(jw_id["cut"].as_array().empty());
		assert(http_json_call(port, "POST", "/scope/api/steer/words",
		                      R"({"model":"synth-steer","name":"tok03","words":["a","d"],"ids":[0,3]})", jw_multi_id) == 200);
		assert(jw_multi_id["name"].as_string() == "tok03");

		assert(http_json_call(port, "POST", "/scope/api/steer/words",
		                      R"({"model":"synth-steer","name":"multi","words":["a","hello","world"]})", jw_cut) == 200);
		assert(jw_cut["cut"].as_array().size() == 2u &&
		       jw_cut["cut"].as_array()[0].as_string() == "hello" &&
		       jw_cut["cut"].as_array()[1].as_string() == "world");

		/* 8. X-Scope-Edit: splice prefix + emit start.edit + persist edit_of/edit_at */
		sse_buf.clear();
		JsonValue jedit;
		assert(http_json_call_hdrs(port, "POST", "/v1/chat/completions", cbody,
		                           {{"X-Scope-Trace", "on"},
		                            {"X-Scope-Trace-Client", "csteer"},
		                            {"X-Scope-Edit", base_rid + "@2 tok3@6.0/1"}},
		                           jedit) == 200);
		recv_sse_until(sse_fd, "\"type\":\"end\"", sse_buf);
		auto        edit_evs = parse_sse_events(sse_buf);
		bool        saw_edit_start = false;
		std::string edit_rid;
		for (const auto &ev : edit_evs) {
			if (ev.find("type") && ev.find("type")->as_string() == "start" &&
			    ev.find("edit") != nullptr && ev.find("edit")->is_object()) {
				assert(ev.find("edit")->find("of")->as_string() == base_rid);
				assert(ev.find("edit")->find("at")->as_int() == 2);
				saw_edit_start = true;
			}
			if (ev.find("type") && ev.find("type")->as_string() == "end")
				edit_rid = ev.find("trace_id")->as_string();
		}
		assert(saw_edit_start);
		assert(!edit_rid.empty());
		::close(sse_fd);

		/* Verify persisted edit_of, edit_at, and spliced prompt_tokens in SQLite */
		ScopeStore verify_store;
		assert(verify_store.open(scope_dir.string(), &err) == 0);
		ScopeTraceRecord base_rec, edit_rec;
		assert(verify_store.get_trace(base_rid, base_rec) == 0);
		assert(verify_store.get_trace(edit_rid, edit_rec) == 0);
		assert(edit_rec.edit_of == base_rid);
		assert(edit_rec.edit_at == 2);
		assert(edit_rec.prompt_tokens.size() == base_rec.prompt_tokens.size() + 2u);
		assert(edit_rec.prompt_tokens[base_rec.prompt_tokens.size()] == base_rec.reply_tokens[0]);
		assert(edit_rec.prompt_tokens[base_rec.prompt_tokens.size() + 1u] == base_rec.reply_tokens[1]);

		/* 8b. /v1/completions with echo=true + X-Scope-Edit echoes spliced prompt, not original body prompt */
		{
			JsonValue jecho;
			assert(http_json_call_hdrs(
			           port, "POST", "/v1/completions",
			           R"({"model":"synth-steer","prompt":"zzz","echo":true,"max_tokens":2,"temperature":0})",
			           {{"X-Scope-Edit", base_rid + "@1 tok3@1.0/1"}}, jecho) == 200);
			const std::string echoed = jecho["choices"].as_array()[0]["text"].as_string();
			assert(echoed.find("zzz") == std::string::npos);
			assert(echoed.find("hello") != std::string::npos);
		}

		/* 8c. Mid-<think> X-Scope-Edit primes ReasoningStreamParser & OutputRouter */
		{
			/* Vocab layout: a..z(26), 0..9(10), space(36), nl(37), ':'(38), '<think>'(39), '</think>'(40), eos(41) */
			ScopeTraceWrite think_tr;
			think_tr.trace_id      = "tr-think-edit";
			think_tr.rid           = "tr-think-edit";
			think_tr.model_id      = "synth-steer";
			think_tr.checkpoint_id = "synth-steer";
			think_tr.prompt_tokens = {0, 1, 2};
			think_tr.reply_tokens  = {39, 3, 4, 40, 5}; /* <think> d e </think> f */
			assert(verify_store.enqueue_trace(std::move(think_tr)));
			verify_store.flush();

			JsonValue jchat_th;
			assert(http_json_call_hdrs(
			           port, "POST", "/v1/chat/completions",
			           R"({"model":"synth-steer","messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0})",
			           {{"X-Scope-Edit", "tr-think-edit@2 tok3@1.0/1"}}, jchat_th) == 200);
			const JsonValue &msg_obj = jchat_th["choices"].as_array()[0]["message"];
			const JsonValue *rc_v    = msg_obj.find("reasoning_content");
			assert(rc_v != nullptr && rc_v->is_string() && !rc_v->as_string().empty());

			/* Same mid-<think> edit on /v1/messages produces a thinking block */
			JsonValue jmsg_th;
			assert(http_json_call_hdrs(
			           port, "POST", "/v1/messages",
			           R"({"model":"synth-steer","messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0,"thinking":{"type":"enabled"}})",
			           {{"X-Scope-Edit", "tr-think-edit@2 tok3@1.0/1"}}, jmsg_th) == 200);
			bool saw_thinking_block = false;
			for (const auto &blk : jmsg_th["content"].as_array()) {
				if (blk.find("type") && blk.find("type")->as_string() == "thinking")
					saw_thinking_block = true;
			}
			assert(saw_thinking_block);

		/* 8d. Non-streaming /v1/chat/completions X-Scope-Edit ending mid-UTF-8 routes through utf8_buf */
		{
			/* Token 41 is GPT-2 byte-level 0xC3 (incomplete UTF-8 lead byte); token 42 is 0xA9. */
			ScopeTraceWrite u8_tr;
			u8_tr.trace_id      = "tr-utf8-edit";
			u8_tr.rid           = "tr-utf8-edit";
			u8_tr.model_id      = "synth-steer";
			u8_tr.checkpoint_id = "synth-steer";
			u8_tr.prompt_tokens = {0, 1, 2};
			u8_tr.reply_tokens  = {41, 0}; /* lead byte 0xC3, then 'a' */
			assert(verify_store.enqueue_trace(std::move(u8_tr)));
			verify_store.flush();

			/* Lone primed 0xC3 followed by ASCII 'a' is sanitized to valid UTF-8 U+FFFD for JSON. */
			JsonValue jchat_u8;
			assert(http_json_call_hdrs(
				       port, "POST", "/v1/chat/completions",
				       R"({"model":"synth-steer","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0,"logit_bias":{"0":100}})",
				       {{"X-Scope-Edit", "tr-utf8-edit@1 tok3@1.0/1"}},
				       jchat_u8) == 200);
			const std::string out_c = jchat_u8["choices"].as_array()[0]["message"]["content"].as_string();
			assert(out_c == "\xEF\xBF\xBD"
				        "aa");

			/* Valid split-codepoint priming: primed 0xC3 followed by generated 0xA9 -> UTF-8 'é'. */
			JsonValue jchat_u8_valid;
			assert(http_json_call_hdrs(
				       port, "POST", "/v1/chat/completions",
				       R"({"model":"synth-steer","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0,"logit_bias":{"42":100}})",
				       {{"X-Scope-Edit", "tr-utf8-edit@1 tok3@1.0/1"}},
				       jchat_u8_valid) == 200);
			const std::string out_u8_valid =
				jchat_u8_valid["choices"]
					.as_array()[0]["message"]["content"]
					.as_string();
			assert(out_u8_valid == "\xC3\xA9");
		}
		}

		/* X-Scope-Edit error paths: unknown trace -> 404, out-of-range at -> 400, malformed -> 400 */
		JsonValue je;
		assert(http_json_call_hdrs(port, "POST", "/v1/chat/completions", cbody,
		                           {{"X-Scope-Edit", "no-such-trace@1 tok3@1.0/1"}}, je) == 404);
		assert(http_json_call_hdrs(port, "POST", "/v1/chat/completions", cbody,
		                           {{"X-Scope-Edit", base_rid + "@999 tok3@1.0/1"}}, je) == 400);
		assert(http_json_call_hdrs(port, "POST", "/v1/chat/completions", cbody,
		                           {{"X-Scope-Edit", "not-valid-header"}}, je) == 400);
	}

	/* 9. POST /scope/api/concept/delete */
	{
		JsonValue jd, jd404, jd400;
		assert(http_json_call(port, "POST", "/scope/api/concept/delete",
		                      R"({"model":"synth-steer","name":"bare"})", jd) == 200);
		assert(jd["definition"].as_bool() == false);
		assert(jd["checkpoint"].as_string() == "synth-steer");
		assert(http_json_call(port, "POST", "/scope/api/concept/delete",
		                      R"({"model":"synth-steer","name":"bare"})", jd404) == 404);
		assert(http_json_call(port, "POST", "/scope/api/concept/delete",
		                      R"({"model":"synth-steer","name":"../bad"})", jd400) == 400);
	}

	srv.stop();

	/* 10. cinder-infer --steer CLI smoke test (resolved relative to test binary; always runs) */
	{
		const fs::path infer_bin = g_self_dir / "cinder-infer";
		assert(fs::exists(infer_bin));
		const int rc = run_quiet({infer_bin.string(), "--mode", "cpu", "--model", model_path.string(),
		                          "--scope-dir", scope_dir.string(), "--scope-model", "synth-steer",
		                          "--steer", "warm@2.0/0", "--max-tokens", "2", "--temp", "0",
		                          "--prompt", "abc"});
		assert(rc == 0);

		/* Invalid --steer syntax fails fast (exit 2) before loading --model */
		const int bad_rc = run_quiet({infer_bin.string(), "--mode", "cpu", "--model",
		                              "/nonexistent/model.gguf", "--steer", "invalid@@@spec"});
		assert(bad_rc == 2);
	}

	fs::remove_all(root, ec);
}

static void test_wave3_ple_lookup()
{
	const fs::path    root  = g_tmp_root / "w3_ple";
	std::error_code   ec;
	fs::remove_all(root, ec);
	fs::create_directories(root, ec);

	const fs::path model_path = root / "qwen4exp.gguf";
	const fs::path scope_dir  = root / "scope";
	assert(!write_ascii_qwen4exp_ple_gguf(model_path.string(), 101u).empty());

	ServerOptions opts;
	opts.host                    = "127.0.0.1";
	opts.port                    = 0;
	opts.model_alias             = "synth-ple";
	opts.engine.model_path       = model_path.string();
	opts.engine.mode             = ExecMode::SingleCpu;
	opts.engine.context_len      = 128u;
	opts.engine.prefill_chunk    = 4u;
	opts.engine.max_tokens       = 6u;
	opts.scope_dir               = scope_dir.string();

	CinderServer srv;
	std::string  err;
	assert(srv.start(opts, &err) == 0);
	assert(srv.wait_ready(15000u, &err) == 0);
	const uint16_t port = srv.bound_port();

	/* 1. Status caps includes "lookup" */
	{
		JsonValue st;
		assert(http_json_call(port, "GET", "/scope/api/status", "", st) == 200);
		bool has_lookup = false;
		for (const auto &c : st["caps"].as_array()) {
			if (c.as_string() == "lookup")
				has_lookup = true;
		}
		assert(has_lookup);
	}

	/* 2. Generate a traced reply, then run POST /scope/api/lookup and check SSE + SQLite cache */
	int         sse_fd  = connect_loopback(port);
	const char *sse_req = "GET /scope/api/live?client=cple HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
	assert(::send(sse_fd, sse_req, std::strlen(sse_req), 0) > 0);
	std::string sse_buf;
	for (int i = 0; i < 100; ++i) {
		char    tmp[1024];
		ssize_t n = ::recv(sse_fd, tmp, sizeof(tmp), MSG_DONTWAIT);
		if (n > 0) {
			sse_buf.append(tmp, static_cast<size_t>(n));
			if (sse_buf.find("\r\n\r\n") != std::string::npos)
				break;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}

	JsonValue jgen;
	assert(http_json_call_hdrs(
	           port, "POST", "/v1/completions",
	           R"({"model":"synth-ple","prompt":"abcdef","max_tokens":5,"temperature":0})",
	           {{"X-Scope-Trace", "on"}, {"X-Scope-Trace-Client", "cple"}}, jgen) == 200);
	recv_sse_until(sse_fd, "\"type\":\"end\"", sse_buf);
	std::string ple_rid;
	for (const auto &ev : parse_sse_events(sse_buf)) {
		if (ev.find("type") && ev.find("type")->as_string() == "end")
			ple_rid = ev.find("trace_id")->as_string();
	}
	assert(!ple_rid.empty());

	sse_buf.clear();
	JsonValue ans1;
	assert(http_json_call(port, "POST", "/scope/api/lookup",
	                      std::string(R"({"trace":")") + ple_rid + R"(","client":"cple","ask":"ask-ple-1"})",
	                      ans1) == 200);
	assert(ans1["trace"].as_string() == ple_rid);
	assert(ans1["ngram"].as_int() == 3);
	const size_t n_ids = ans1["ids"].as_array().size();
	assert(n_ids >= 1u);
	assert(ans1["lp_on"].as_array().size() == n_ids);
	assert(ans1["lp_off"].as_array().size() == n_ids);
	assert(ans1["top_ids_on"].as_array().size() == n_ids);
	assert(ans1["top_lp_on"].as_array().size() == n_ids);
	assert(ans1["top_ids_off"].as_array().size() == n_ids);
	assert(ans1["top_lp_off"].as_array().size() == n_ids);
	assert(ans1["vocab"].is_object());
	bool any_delta = false;
	for (size_t i = 0u; i < n_ids; ++i) {
		if (std::fabs(ans1["lp_on"].as_array()[i].as_double() - ans1["lp_off"].as_array()[i].as_double()) > 1e-4)
			any_delta = true;
	}
	assert(any_delta);

	/* Verify SSE received lookup progress events for both readings 0 and 1 */
	recv_sse_until(sse_fd, "\"reading\":1", sse_buf, 1000);
	bool saw_r0 = false, saw_r1 = false;
	for (const auto &ev : parse_sse_events(sse_buf)) {
		if (ev.find("type") && ev.find("type")->as_string() == "lookup" &&
		    ev.find("ask") && ev.find("ask")->as_string() == "ask-ple-1") {
			if (ev.find("reading")->as_int() == 0)
				saw_r0 = true;
			if (ev.find("reading")->as_int() == 1)
				saw_r1 = true;
		}
	}
	assert(saw_r0 && saw_r1);
	::close(sse_fd);

	/* Second lookup hits SQLite lookup_cache and returns identical answer */
	JsonValue ans2;
	assert(http_json_call(port, "POST", "/scope/api/lookup",
	                      std::string(R"({"trace":")") + ple_rid + R"(","client":"cple","ask":"ask-ple-2"})",
	                      ans2) == 200);
	assert(json_stringify(ans1) == json_stringify(ans2));
	/* Deleting the trace invalidates cached lookup hits -> 404 */
	{
		ScopeStore del_store;
		assert(del_store.open(scope_dir.string(), &err) == 0);
		assert(del_store.delete_trace(ple_rid, &err) == 0);
		JsonValue jgone;
		assert(http_json_call(port, "POST", "/scope/api/lookup",
		                      std::string(R"({"trace":")") + ple_rid + R"(","client":"cple","ask":"ask-gone"})",
		                      jgone) == 404);
	}

	/* again=true on uncached inactive trace -> 404; stop=true -> 200 */
	JsonValue jagain, jstop;
	assert(http_json_call(port, "POST", "/scope/api/lookup",
	                      R"({"trace":"no-active-trace","again":true})", jagain) == 404);
	assert(http_json_call(port, "POST", "/scope/api/lookup",
	                      R"({"trace":"no-active-trace","ask":"x","stop":true})", jstop) == 200);
	assert(jstop["stopped"].as_bool() == false);

	srv.stop();

	/* 3. Deterministic single-flight lookup join (again=true) + stop=true -> 409 cancellation */
	{
		EngineOptions eopts;
		eopts.model_path    = model_path.string();
		eopts.mode          = ExecMode::SingleCpu;
		eopts.context_len   = 64u;
		eopts.prefill_chunk = 4u;
		DualGpuEngine eng;
		assert(eng.init(eopts, &err) == 0);

		std::atomic<bool> entered{false};
		std::atomic<bool> stop_flag{false};
		ScopeServer       sf_srv(100u);
		auto              latched_runner = [&](std::function<int(DualGpuEngine &, std::string *)>,
						       std::atomic<bool> *cf,
						       std::string       *rerr) -> int {
			entered.store(true, std::memory_order_release);
			while (!(cf && cf->load(std::memory_order_relaxed)) &&
			       !stop_flag.load(std::memory_order_acquire)) {
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
			}
			if (rerr)
				*rerr = "cancelled";
			return -ECANCELED;
		};
		const fs::path sf_dir = root / "scope_sf";
		assert(sf_srv.bind_engine(&eng, "synth-ple", sf_dir.string(), &err, latched_runner) == 0);
		{
			ScopeStore st;
			assert(st.open(sf_dir.string(), &err) == 0);
			ScopeTraceWrite tr;
			tr.trace_id      = "tr-sf-1";
			tr.rid           = "rid-sf-1";
			tr.model_id      = "synth-ple";
			tr.checkpoint_id = "synth-ple";
			tr.prompt_tokens = {0, 1, 2};
			tr.reply_tokens  = {3, 4};
			assert(st.enqueue_trace(std::move(tr)));
			st.flush();
		}
		ScopeStatusSnapshot snap;
		snap.ready      = true;
		snap.model_name = "synth-ple";

		auto call_direct = [&](const std::string &body_s, int &out_status) -> std::string {
			int sv[2] = {-1, -1};
			assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
			/* Use loopback TCP pair so is_loopback_peer() returns true */
			::close(sv[0]);
			::close(sv[1]);
			int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
			assert(lfd >= 0);
			struct sockaddr_in sin {};
			sin.sin_family = AF_INET;
			sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
			sin.sin_port = 0;
			assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&sin), sizeof(sin)) == 0);
			assert(::listen(lfd, 1) == 0);
			socklen_t slen = sizeof(sin);
			assert(::getsockname(lfd, reinterpret_cast<struct sockaddr *>(&sin), &slen) == 0);
			int cfd = connect_loopback(ntohs(sin.sin_port));
			int sfd = ::accept(lfd, nullptr, nullptr);
			assert(sfd >= 0);
			::close(lfd);
			sf_srv.handle_http(sfd, "POST", "/scope/api/lookup", "", body_s, snap, stop_flag);
			::shutdown(sfd, SHUT_WR);
			::close(sfd);
			std::string resp;
			char        buf[1024];
			for (;;) {
				ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
				if (n <= 0)
					break;
				resp.append(buf, static_cast<size_t>(n));
			}
			::close(cfd);
			out_status = 0;
			std::sscanf(resp.c_str(), "HTTP/1.1 %d", &out_status);
			return resp;
		};

		int         owner_status = 0, join_status = 0, stop_status = 0;
		std::thread t_owner([&]() {
			(void)call_direct(R"({"trace":"tr-sf-1","client":"c","ask":"ask-sf"})", owner_status);
		});
		while (!entered.load(std::memory_order_acquire))
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		std::thread t_join([&]() {
			(void)call_direct(R"({"trace":"rid-sf-1","again":true})", join_status);
		});
		std::this_thread::sleep_for(std::chrono::milliseconds(30));
		std::string stop_resp = call_direct(R"({"trace":"rid-sf-1","stop":true})", stop_status);
		t_owner.join();
		t_join.join();
		assert(stop_status == 200 && stop_resp.find("\"stopped\":true") != std::string::npos);
		assert(owner_status == 409);
		assert(join_status == 409);

		sf_srv.unbind_and_flush();
		eng.shutdown();
	}

	fs::remove_all(root, ec);
}

static void test_wave4_scope_jobs()
{
	const fs::path    root  = g_tmp_root / "w4";
	std::error_code   ec;
	fs::remove_all(root, ec);
	fs::create_directories(root, ec);

	const fs::path model_path  = root / "synth_w4.gguf";
	const fs::path scope_dir   = root / "scope_store";
	const fs::path lens_corpus = root / "lens_corpus.txt";
	const fs::path conc_corpus = root / "warm_corpus.json";
	write_ascii_llama_gguf(model_path.string(), /*L=*/2u);

	{
		std::ofstream lf(lens_corpus);
		for (int i = 0; i < 160; ++i)
			lf << "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi ";
	}
	{
		JsonValue cc       = JsonValue::make_object();
		cc["name"]         = JsonValue(std::string("warm"));
		cc["description"]  = JsonValue(std::string("warm conversational tone"));
		JsonValue pairs    = JsonValue::make_array();
		for (int i = 0; i < 4; ++i) {
			JsonValue p = JsonValue::make_object();
			p["prompt"] = JsonValue("prompt number " + std::to_string(i));
			p["positive"] = JsonValue("warm friendly clear answer number " + std::to_string(i));
			p["neutral"]  = JsonValue("cold clipped terse reply number " + std::to_string(i));
			pairs.push_back(std::move(p));
		}
		cc["pairs"] = std::move(pairs);
		std::ofstream cf(conc_corpus);
		cf << json_stringify(cc);
	}

	ServerOptions sopts;
	sopts.engine.model_path     = model_path.string();
	sopts.engine.mode           = ExecMode::SingleCpu;
	sopts.engine.max_batch_size = 2u;
	sopts.engine.context_len    = 128u;
	sopts.port                  = 0u;
	sopts.model_alias           = "synth-w4";
	sopts.scope_dir             = scope_dir.string();

	CinderServer srv;
	std::string  err;
	assert(srv.start(sopts, &err) == 0);
	assert(srv.wait_ready(15000u, &err) == 0);
	const uint16_t port = srv.bound_port();

	auto wait_job_done = [&](const std::string &job_id, JsonValue &out_latest) {
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
		while (std::chrono::steady_clock::now() < deadline) {
			JsonValue j;
			assert(http_json_call(port, "GET", "/scope/api/jobs", "", j) == 200);
			if (j["latest"].is_object() &&
			    j["latest"]["job"].as_string() == job_id &&
			    !j["latest"]["outcome"].is_null()) {
				out_latest = j["latest"];
				return;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(15));
		}
		assert(false && "timed out waiting for scope job");
	};

	/* 1. Empty jobs + method/id/body validation */
	{
		JsonValue j;
		assert(http_json_call(port, "GET", "/scope/api/jobs", "", j) == 200);
		assert(j["latest"].is_null());
		assert(j["jobs"].is_array() && j["jobs"].as_array().empty());

		assert(http_json_call(port, "POST", "/scope/api/jobs", "{}", j) == 405);
		assert(http_json_call(port, "GET", "/scope/api/jobs/j1/cancel", "", j) == 405);
		assert(http_json_call(port, "GET", "/scope/api/jobs/j1/seen", "", j) == 405);
		assert(http_json_call(port, "POST", "/scope/api/jobs//cancel", "", j) == 400);
		assert(http_json_call(port, "POST", "/scope/api/jobs/a/b/cancel", "", j) == 400);
		assert(http_json_call(port, "POST", "/scope/api/jobs//seen", "", j) == 400);
		assert(http_json_call(port, "POST", "/scope/api/jobs/a/b/seen", "", j) == 400);
		assert(http_json_call(port, "POST", "/scope/api/jobs/no-such-job/cancel", "", j) == 404);
		assert(http_json_call(port, "POST", "/scope/api/jobs/no-such-job/seen", "", j) == 404);

		assert(http_json_call(port, "GET", "/scope/api/concept/learn", "", j) == 400);
		assert(http_json_call(port, "POST", "/scope/api/concept/learn", R"({"name":"warm","origin":"web"})", j) == 400);
		assert(http_json_call(port, "POST", "/scope/api/concept/learn", R"({"name":"warm","description":123})", j) == 400);
		assert(http_json_call(port, "POST", "/scope/api/concept/calibrate", R"({"name":"missing"})", j) == 404);
		assert(http_json_call(port, "GET", "/scope/api/lens/learn?windows=-1", "", j) == 400);
		assert(http_json_call(port, "GET", "/scope/api/lens/learn?window_tokens=0", "", j) == 400);
		assert(http_json_call(port, "POST", "/scope/api/lens/learn", R"({"windows":1,"stride":0})", j) == 400);
		assert(http_json_call(port, "POST", "/scope/api/lens/learn", R"({"windows":1.5})", j) == 400);
		assert(http_json_call(port, "POST", "/scope/api/lens/learn", R"({"windows":0})", j) == 400);
	}

	/* 2. Activate a prior J-lens first, then GET + POST /scope/api/lens/learn -> new lens becomes active */
	std::string lens_job_id;
	std::string learned_lens_name;
	{
		write_synth_jlens_dir(scope_dir / "checkpoints" / "synth-w4" / "lenses" / "jlens-prior",
				      /*n_layers=*/2u, /*d_model=*/32u, 0.99f, false);
		JsonValue use_prior;
		assert(http_json_call(port, "POST", "/scope/api/lens/use", R"({"name":"jlens-prior"})", use_prior) == 200);
		assert(use_prior["lens"].as_string() == "jlens-prior");

		JsonValue plan;
		assert(http_json_call(port, "GET",
				      "/scope/api/lens/learn?windows=1&window_tokens=16&source=" + lens_corpus.string(),
				      "", plan) == 200);
		assert(plan["model"].as_string() == "synth-w4");
		assert(plan["windows"].as_int() == 1);
		assert(plan["resume"].as_int() == 0);
		assert(plan["kind"].as_string() == "txt");
		learned_lens_name = plan["lens"].as_string();
		assert(!learned_lens_name.empty());

		JsonValue req = JsonValue::make_object();
		req["source"]        = JsonValue(lens_corpus.string());
		req["windows"]       = JsonValue(static_cast<int64_t>(1));
		req["window_tokens"] = JsonValue(static_cast<int64_t>(16));
		req["stride"]        = JsonValue(static_cast<int64_t>(2));
		req["origin"]        = JsonValue(std::string("cli"));
		JsonValue started;
		assert(http_json_call(port, "POST", "/scope/api/lens/learn", json_stringify(req), started) == 202);
		assert(started["kind"].as_string() == "lens-learn");
		lens_job_id = started["job"].as_string();
		assert(!lens_job_id.empty());

		JsonValue done_j;
		wait_job_done(lens_job_id, done_j);
		assert(done_j["outcome"].as_string() == "done");
		assert(done_j["origin"].as_string() == "cli");
		assert(done_j["result"]["lens"].as_string() == learned_lens_name);
		assert(done_j["result"]["heldout"]["hit10"].is_number());

		JsonValue lens_j;
		assert(http_json_call(port, "GET", "/scope/api/lens", "", lens_j) == 200);
		assert(lens_j["installed"].as_bool() == true);
		bool found_cand  = false;
		bool prior_inuse = true;
		for (const auto &c : lens_j["candidates"].as_array()) {
			if (c.find("name") && c.find("name")->as_string() == learned_lens_name) {
				found_cand = true;
				assert(c.find("in_use") && c.find("in_use")->as_bool() == true);
			}
			if (c.find("name") && c.find("name")->as_string() == "jlens-prior")
				prior_inuse = c.find("in_use") && c.find("in_use")->as_bool();
		}
		assert(found_cand);
		assert(!prior_inuse);

		JsonValue st_j;
		assert(http_json_call(port, "GET", "/scope/api/status", "", st_j) == 200);
		assert(st_j["chat"]["synth-w4"]["edit"].as_bool() == true);

		JsonValue seen_j;
		assert(http_json_call(port, "POST", "/scope/api/jobs/" + lens_job_id + "/seen", "{}", seen_j) == 200);
		assert(seen_j["ok"].as_bool() == true);
		assert(seen_j["job"].as_string() == lens_job_id);
		JsonValue jobs_j;
		assert(http_json_call(port, "GET", "/scope/api/jobs", "", jobs_j) == 200);
		assert(jobs_j["latest"]["seen"].as_bool() == true);
	}

	/* 3. GET + POST /scope/api/concept/learn + POST /scope/api/concept/calibrate + concurrent chat */
	{
		JsonValue cplan;
		assert(http_json_call(port, "GET",
				      "/scope/api/concept/learn?name=warm&corpus=" + conc_corpus.string(),
				      "", cplan) == 200);
		assert(cplan["name"].as_string() == "warm");
		assert(cplan["source"].as_string() == "corpus");
		assert(cplan["taken"].is_null());

		JsonValue creq = JsonValue::make_object();
		creq["name"]        = JsonValue(std::string("warm"));
		creq["description"] = JsonValue(std::string("warm conversational tone"));
		creq["corpus"]      = JsonValue(conc_corpus.string());
		creq["origin"]      = JsonValue(std::string("pi"));
		JsonValue cstart;
		assert(http_json_call(port, "POST", "/scope/api/concept/learn", json_stringify(creq), cstart) == 202);
		assert(cstart["kind"].as_string() == "learn");
		assert(cstart["name"].as_string() == "warm");
		const std::string learn_jid = cstart["job"].as_string();

		JsonValue learn_done;
		wait_job_done(learn_jid, learn_done);
		assert(learn_done["outcome"].as_string() == "done");

		JsonValue concepts_j;
		assert(http_json_call(port, "GET", "/scope/api/concepts", "", concepts_j) == 200);
		bool has_warm = false;
		for (const auto &c : concepts_j["concepts"].as_array()) {
			if (c.find("name") && c.find("name")->as_string() == "warm")
				has_warm = true;
		}
		assert(has_warm);

		JsonValue cal_req = JsonValue::make_object();
		cal_req["name"]   = JsonValue(std::string("warm"));
		cal_req["origin"] = JsonValue(std::string("cli"));
		JsonValue cal_start;
		assert(http_json_call(port, "POST", "/scope/api/concept/calibrate", json_stringify(cal_req), cal_start) == 202);
		assert(cal_start["kind"].as_string() == "calibrate");
		assert(cal_start["name"].as_string() == "warm");
		const std::string cal_jid = cal_start["job"].as_string();

		/* Concurrent chat must succeed (200) while non-exclusive calibration runs via continuous batching. */
		JsonValue chat_j;
		assert(http_json_call(port, "POST", "/v1/chat/completions",
				      R"({"model":"synth-w4","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0})",
				      chat_j) == 200);

		JsonValue cal_done;
		wait_job_done(cal_jid, cal_done);
		assert(cal_done["outcome"].as_string() == "done");
		assert(cal_done["result"]["calibration"]["version"].as_int() == kCalibrationVersion);

		JsonValue seen_j;
		assert(http_json_call(port, "POST", "/scope/api/jobs/" + cal_jid + "/seen", "{}", seen_j) == 200);
		assert(seen_j["ok"].as_bool() == true);
	}

	/* 4. Exclusive lease pause (503 on inference, 200 on /scope/api/jobs, 409 on overlap) + cancel + resume */
	{
		JsonValue req = JsonValue::make_object();
		req["source"]        = JsonValue(lens_corpus.string());
		req["windows"]       = JsonValue(static_cast<int64_t>(1000));
		req["window_tokens"] = JsonValue(static_cast<int64_t>(64));
		req["stride"]        = JsonValue(static_cast<int64_t>(8));
		req["fresh"]         = JsonValue(true);
		req["origin"]        = JsonValue(std::string("cli"));
		JsonValue started;
		assert(http_json_call(port, "POST", "/scope/api/lens/learn", json_stringify(req), started) == 202);
		const std::string slow_jid = started["job"].as_string();

		/* Wait until fitting phase is entered AND exclusive_lease_active_ is held (503 on /v1/embeddings). */
		bool saw_fitting = false;
		bool saw_lease   = false;
		const auto dl    = std::chrono::steady_clock::now() + std::chrono::seconds(10);
		while (std::chrono::steady_clock::now() < dl) {
			JsonValue j;
			assert(http_json_call(port, "GET", "/scope/api/jobs", "", j) == 200);
			if (j["latest"].is_object() && j["latest"]["job"].as_string() == slow_jid) {
				if (!j["latest"]["outcome"].is_null())
					break;
				if (j["latest"]["phase"].as_string() == "fitting") {
					saw_fitting = true;
					JsonValue probe503;
					const int prc = http_json_call(port, "POST", "/v1/embeddings",
								       R"({"input":"hello"})", probe503);
					if (prc == 503) {
						assert(probe503["error"]["message"].as_string().find(
							   "cinder scope jlens learn is fitting") != std::string::npos);
						saw_lease = true;
						break;
					}
				}
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		assert(saw_fitting);
		assert(saw_lease);

		/* Overlap job -> 409 Conflict */
		JsonValue j409;
		assert(http_json_call(port, "POST", "/scope/api/concept/learn",
				      R"({"name":"warm2","description":"test"})", j409) == 409);

		/* /v1/chat/completions, /v1/completions, /v1/messages, /v1/responses -> 503 with pause reason */
		JsonValue chat503;
		assert(http_json_call(port, "POST", "/v1/chat/completions",
				      R"({"model":"synth-w4","messages":[{"role":"user","content":"hi"}],"max_tokens":2})",
				      chat503) == 503);
		assert(chat503["error"]["message"].as_string().find("cinder scope jlens learn is fitting") !=
		       std::string::npos);

		JsonValue comp503;
		assert(http_json_call(port, "POST", "/v1/completions",
				      R"({"model":"synth-w4","prompt":"hello","max_tokens":2})", comp503) == 503);
		assert(comp503["error"]["message"].as_string().find("cinder scope jlens learn is fitting") !=
		       std::string::npos);

		JsonValue ant503;
		assert(http_json_call(port, "POST", "/v1/messages",
				      R"({"model":"synth-w4","max_tokens":2,"messages":[{"role":"user","content":"hi"}]})",
				      ant503) == 503);
		assert(ant503["type"].as_string() == "error");
		assert(ant503["error"]["message"].as_string().find("cinder scope jlens learn is fitting") !=
		       std::string::npos);

		JsonValue resp503;
		assert(http_json_call(port, "POST", "/v1/responses",
				      R"({"model":"synth-w4","input":"hello","max_output_tokens":2})", resp503) == 503);
		assert(resp503["error"]["message"].as_string().find("cinder scope jlens learn is fitting") !=
		       std::string::npos);

		/* /scope/api/jobs, /health, /v1/models, /v1/status, /metrics still respond 200 OK during exclusive lease */
		JsonValue jobs_during, health_during, models_during, status_during;
		assert(http_json_call(port, "GET", "/scope/api/jobs", "", jobs_during) == 200);
		assert(http_json_call(port, "GET", "/health", "", health_during) == 200);
		assert(http_json_call(port, "GET", "/v1/models", "", models_during) == 200);
		assert(http_json_call(port, "GET", "/v1/status", "", status_during) == 200);
		std::string metrics_resp = http_request(port, "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
		assert(metrics_resp.find("200 OK") != std::string::npos);
		/* Cooperative cancel */
		JsonValue cancel_j;
		assert(http_json_call(port, "POST", "/scope/api/jobs/" + slow_jid + "/cancel", "{}", cancel_j) == 200);
		assert(cancel_j["ok"].as_bool() == true);
		assert(cancel_j["job"].as_string() == slow_jid);
		assert(cancel_j["cancelled"].as_bool() == true);

		JsonValue slow_done;
		wait_job_done(slow_jid, slow_done);
		assert(slow_done["outcome"].as_string() == "interrupted");

		/* Normal chat and embeddings resume (200 OK) after exclusive lease clears */
		JsonValue chat_ok;
		assert(http_json_call(port, "POST", "/v1/chat/completions",
				      R"({"model":"synth-w4","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0})",
				      chat_ok) == 200);
		JsonValue emb_ok;
		assert(http_json_call(port, "POST", "/v1/embeddings", R"({"input":"hello"})", emb_ok) == 200);
	}

	/* 5. Clean CinderServer::stop() while a job is running (zero deadlock) */
	{
		JsonValue req = JsonValue::make_object();
		req["source"]        = JsonValue(lens_corpus.string());
		req["windows"]       = JsonValue(static_cast<int64_t>(1000));
		req["window_tokens"] = JsonValue(static_cast<int64_t>(64));
		req["stride"]        = JsonValue(static_cast<int64_t>(8));
		req["fresh"]         = JsonValue(true);
		JsonValue started;
		assert(http_json_call(port, "POST", "/scope/api/lens/learn", json_stringify(req), started) == 202);
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		srv.stop();
	}

	/* 6. POST /scope/api/lookup -> 503 while an exclusive lease is held */
	{
		const fs::path ple_model_path = root / "synth_ple_w4.gguf";
		const fs::path ple_scope_dir  = root / "scope_ple_store";
		assert(!write_ascii_qwen4exp_ple_gguf(ple_model_path.string(), 202u).empty());

		ServerOptions popts;
		popts.host                 = "127.0.0.1";
		popts.port                 = 0u;
		popts.model_alias          = "synth-ple-w4";
		popts.engine.model_path    = ple_model_path.string();
		popts.engine.mode          = ExecMode::SingleCpu;
		popts.engine.context_len   = 128u;
		popts.engine.prefill_chunk = 4u;
		popts.engine.max_tokens    = 6u;
		popts.scope_dir            = ple_scope_dir.string();

		CinderServer srv_ple;
		assert(srv_ple.start(popts, &err) == 0);
		assert(srv_ple.wait_ready(15000u, &err) == 0);
		const uint16_t ple_port = srv_ple.bound_port();

		int         sse_fd  = connect_loopback(ple_port);
		const char *sse_req = "GET /scope/api/live?client=cplew4 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
		assert(::send(sse_fd, sse_req, std::strlen(sse_req), 0) > 0);
		std::string sse_buf;
		for (int i = 0; i < 100; ++i) {
			char    tmp[1024];
			ssize_t n = ::recv(sse_fd, tmp, sizeof(tmp), MSG_DONTWAIT);
			if (n > 0) {
				sse_buf.append(tmp, static_cast<size_t>(n));
				if (sse_buf.find("\r\n\r\n") != std::string::npos)
					break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		JsonValue jgen;
		assert(http_json_call_hdrs(
		           ple_port, "POST", "/v1/completions",
		           R"({"model":"synth-ple-w4","prompt":"abcdef","max_tokens":5,"temperature":0})",
		           {{"X-Scope-Trace", "on"}, {"X-Scope-Trace-Client", "cplew4"}}, jgen) == 200);
		recv_sse_until(sse_fd, "\"type\":\"end\"", sse_buf);
		std::string ple_tid;
		for (const auto &ev : parse_sse_events(sse_buf)) {
			if (ev.find("type") && ev.find("type")->as_string() == "end")
				ple_tid = ev.find("trace_id")->as_string();
		}
		::close(sse_fd);
		assert(!ple_tid.empty());

		JsonValue req = JsonValue::make_object();
		req["source"]        = JsonValue(lens_corpus.string());
		req["windows"]       = JsonValue(static_cast<int64_t>(1000));
		req["window_tokens"] = JsonValue(static_cast<int64_t>(32));
		req["stride"]        = JsonValue(static_cast<int64_t>(8));
		req["fresh"]         = JsonValue(true);
		req["origin"]        = JsonValue(std::string("cli"));
		JsonValue started;
		assert(http_json_call(ple_port, "POST", "/scope/api/lens/learn", json_stringify(req), started) == 202);
		const std::string ple_jid = started["job"].as_string();

		bool       saw_lease = false;
		const auto dl        = std::chrono::steady_clock::now() + std::chrono::seconds(10);
		while (std::chrono::steady_clock::now() < dl) {
			JsonValue emb503;
			if (http_json_call(ple_port, "POST", "/v1/embeddings", R"({"input":"hello"})", emb503) == 503) {
				saw_lease = true;
				break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		assert(saw_lease);

		JsonValue lookup503;
		assert(http_json_call(ple_port, "POST", "/scope/api/lookup",
				      std::string(R"({"trace":")") + ple_tid + R"(","ask":"ask-lease"})",
				      lookup503) == 503);
		assert(lookup503["detail"].as_string().find("cinder scope jlens learn is fitting") !=
		       std::string::npos);

		JsonValue jobs_ok;
		assert(http_json_call(ple_port, "GET", "/scope/api/jobs", "", jobs_ok) == 200);

		JsonValue cancel_j;
		assert(http_json_call(ple_port, "POST", "/scope/api/jobs/" + ple_jid + "/cancel", "{}", cancel_j) == 200);
		const auto wdl = std::chrono::steady_clock::now() + std::chrono::seconds(30);
		bool       ple_done = false;
		while (std::chrono::steady_clock::now() < wdl) {
			JsonValue j;
			assert(http_json_call(ple_port, "GET", "/scope/api/jobs", "", j) == 200);
			if (j["latest"].is_object() &&
			    j["latest"]["job"].as_string() == ple_jid &&
			    !j["latest"]["outcome"].is_null()) {
				assert(j["latest"]["outcome"].as_string() == "interrupted");
				ple_done = true;
				break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(15));
		}
		assert(ple_done);

		JsonValue lookup_ok;
		assert(http_json_call(ple_port, "POST", "/scope/api/lookup",
				      std::string(R"({"trace":")") + ple_tid + R"(","ask":"ask-after"})",
				      lookup_ok) == 200);
		srv_ple.stop();
	}

	fs::remove_all(root, ec);
}

static void test_zero_socket_scope_router()
{
	const fs::path root = g_tmp_root / "router_zero_socket";
	std::error_code ec;
	fs::remove_all(root, ec);
	fs::create_directories(root, ec);

	auto store = std::make_shared<ScopeStore>();
	std::string serr;
	assert(store->open(root.string(), &serr) == 0);

	ScopeModelRecord mrec;
	mrec.model_id = "router-test-model";
	mrec.checkpoint_id = "router-test-model";
	mrec.n_layers = 4u;
	mrec.d_model = 8u;
	mrec.n_experts = 0u;
	mrec.top_k = 0u;
	mrec.hc_mult = 1u;
	mrec.has_ple = true;
	mrec.steer_enabled = true;
	assert(store->upsert_model(mrec, &serr) == 0);

	ScopeModelRecord alt_rec;
	alt_rec.model_id = "router-alt-model";
	alt_rec.checkpoint_id = "router-alt-model";
	alt_rec.n_layers = 4u;
	alt_rec.d_model = 8u;
	assert(store->upsert_model(alt_rec, &serr) == 0);

	{
		std::map<std::string, ScopeTensor> vecs;
		ScopeTensor tv;
		tv.shape = {8u};
		tv.data.assign(8u, 0.25f);
		vecs["layer_0"] = tv;
		ScopeTensor nv;
		nv.shape = {4u};
		nv.data.assign(4u, 1.0f);
		vecs["layer_norms"] = nv;
		const std::string prof =
			R"({"title":"Warmth","description":"friendly tone","reader":{"layer":1,"steerable":true},"steer":{"steerable":true,"layer":1},"texts":"sample"})";
		assert(store->save_concept_artifacts("router-test-model", "warm", vecs, prof, "",
		                                     &serr) == 0);
		const std::string cal =
			R"({"version":4,"layer":1,"turns":3,"default_dose":0.5,"good":3,"plain":1,"strengths":[]})";
		const std::string chats =
			R"({"by_dose":{"0.5":{"dose":0.5,"turns":[{"prompt":"hi","reply":"hello"}]}}})";
		assert(store->save_concept_calibration("router-test-model", "warm", cal, chats,
		                                       &serr) == 0);
	}
	{
		std::map<std::string, ScopeTensor> vecs;
		ScopeTensor tv;
		tv.shape = {8u};
		tv.data.assign(8u, 0.5f);
		vecs["layer_0"] = tv;
		assert(store->save_concept_artifacts(
			       "router-test-model", "bare", vecs,
			       R"({"title":"Bare","description":"no norms","error":"weak signal"})",
			       "", &serr) == 0);
	}

	ScopeLookupState lookup_state;
	int32_t observed_step = -99;
	std::string reloaded_model;
	bool reloaded_best = false;

	ScopeRouterDeps deps;
	deps.status.version = "0.1.0";
	deps.status.model_name = "router-test-model";
	deps.status.active_requests = 2u;
	deps.status.reasoning = true;
	deps.status.thinking_format = "qwen";
	deps.status.ready = true;

	deps.bound.model_name = "router-test-model";
	deps.bound.n_layers = 4u;
	deps.bound.d_model = 8u;
	deps.bound.has_ple = true;
	deps.bound.lens_steps = build_lens_steps(4u);
	deps.bound.active_lens_step = 0;
	deps.bound.active_lens_name = "logit";
	deps.bound.store = store;
	deps.can_edit_at = true;
	deps.lookup_state = &lookup_state;
	deps.on_active_lens_step_changed = [&](const std::string &m, int32_t st) {
		if (m == "router-test-model") {
			observed_step = st;
			deps.bound.active_lens_step = st;
		}
	};
	deps.reload_active_jlens = [&](const std::string &m, bool best, std::string *) {
		reloaded_model = m;
		reloaded_best = best;
	};

	auto make_req = [](std::string_view method, std::string_view path,
	                   std::string_view query = {}, std::string_view body = {}) {
		ScopeHttpRequest r;
		r.method = method;
		r.path = path;
		r.query = query;
		r.body = body;
		return r;
	};

	/* 1. Security guards, OPTIONS preflight, ready=false, and SSE /scope/api/live boundary */
	{
		ScopeHttpRequest r = make_req("GET", "/scope/api/status");
		r.is_loopback = false;
		auto resp = route_scope_request(r, deps);
		assert(resp.handled && resp.status == 403);

		r.is_loopback = true;
		r.headers_valid = false;
		r.header_error = "cross-site fetch rejected";
		resp = route_scope_request(r, deps);
		assert(resp.handled && resp.status == 403);
		assert(resp.body.find("cross-site fetch rejected") != std::string::npos);

		r.headers_valid = true;
		r.method = "OPTIONS";
		resp = route_scope_request(r, deps);
		assert(resp.handled && resp.status == 204 && resp.body.empty());

		ScopeRouterDeps not_ready = deps;
		not_ready.status.ready = false;
		r.method = "GET";
		resp = route_scope_request(r, not_ready);
		assert(resp.handled && resp.status == 503);

		r.path = "/scope/api/live";
		r.method = "GET";
		resp = route_scope_request(r, deps);
		assert(!resp.handled);

		r.method = "POST";
		resp = route_scope_request(r, deps);
		assert(resp.handled && resp.status == 405);
	}

	/* 2. /scope/api/status */
	{
		ScopeHttpRequest r = make_req("GET", "/scope/api/status");
		auto resp = route_scope_request(r, deps);
		assert(resp.handled && resp.status == 200);
		JsonValue j;
		assert(json_parse(resp.body, j) == 0);
		assert(j["engine"].as_string() == "cinder");
		assert(j["active"].as_int() == 2);
		assert(j["caps"].as_array().size() == 2u);
		assert(j["chat"]["router-test-model"]["edit"].as_bool() == true);

		r.method = "DELETE";
		resp = route_scope_request(r, deps);
		assert(resp.handled && resp.status == 405);
	}

	/* 3. /scope/api/concepts matches shared format_scope_concepts_json byte-for-byte */
	{
		ScopeHttpRequest r =
			make_req("GET", "/scope/api/concepts", "model=router-test-model");
		auto resp = route_scope_request(r, deps);
		assert(resp.handled && resp.status == 200);

		bool missing_norms = false;
		auto summaries = store->list_concepts("router-test-model", &missing_norms);
		assert(missing_norms);
		const std::string expected = format_scope_concepts_json("router-test-model", true,
		                                                        missing_norms, summaries);
		assert(resp.body == expected);

		JsonValue j;
		assert(json_parse(resp.body, j) == 0);
		assert(j["steer_enabled"].as_bool() == true);
		assert(j["norms_note"].is_string());
		assert(j["concepts"].as_array().size() == 2u);

		/* Unknown model -> 404 */
		r.query = "model=nonexistent-model";
		resp = route_scope_request(r, deps);
		assert(resp.handled && resp.status == 404);

		/* Wrong method -> 405 */
		r.method = "POST";
		r.query = "";
		resp = route_scope_request(r, deps);
		assert(resp.handled && resp.status == 405);
	}

	/* 4. Steering endpoints: /scope/api/steering, /chats, /steer, /concept/delete */
	{
		auto resp = route_scope_request(make_req("GET", "/scope/api/steering"), deps);
		assert(resp.handled && resp.status == 200);
		JsonValue js;
		assert(json_parse(resp.body, js) == 0);
		assert(js["concepts"].as_array().size() == 2u);

		resp = route_scope_request(
			make_req("GET", "/scope/api/steering/warm/chats", "dose=0.5"), deps);
		assert(resp.handled && resp.status == 200);
		JsonValue jc;
		assert(json_parse(resp.body, jc) == 0);
		assert(jc["dose"].as_double() == 0.5);

		resp = route_scope_request(make_req("GET", "/scope/api/steering/../chats"), deps);
		assert(resp.handled && resp.status == 400);

		resp = route_scope_request(
			make_req("POST", "/scope/api/steer", "", R"({"enabled":false})"), deps);
		assert(resp.handled && resp.status == 200);
		ScopeModelRecord updated;
		assert(store->get_model("router-test-model", updated) == 0 &&
		       !updated.steer_enabled);

		resp = route_scope_request(
			make_req("POST", "/scope/api/concept/delete", "", R"({"name":"bare"})"),
			deps);
		assert(resp.handled && resp.status == 200);
		assert(store->count_concepts("router-test-model") == 1u);
	}

	/* 5. Lens endpoints: /scope/api/lens, /lens/layers, /lens/use */
	{
		auto resp = route_scope_request(make_req("GET", "/scope/api/lens"), deps);
		assert(resp.handled && resp.status == 200);

		resp = route_scope_request(
			make_req("POST", "/scope/api/lens/layers", "", R"({"step":1})"), deps);
		assert(resp.handled && resp.status == 200);
		ScopeModelRecord lr;
		assert(store->get_model("router-test-model", lr) == 0 && lr.active_lens_step == 1);
		(void)observed_step;

		auto get_resp =
			route_scope_request(make_req("GET", "/scope/api/lens/layers"), deps);
		assert(get_resp.handled && get_resp.status == 200);
		JsonValue jl;
		assert(json_parse(get_resp.body, jl) == 0 && jl["at"].as_int() == 1);

		resp = route_scope_request(
			make_req("POST", "/scope/api/lens/layers", "", R"({"step":999})"), deps);
		assert(resp.handled && resp.status == 400);

		resp = route_scope_request(
			make_req("POST", "/scope/api/lens/use", "", R"({"name":"../bad"})"), deps);
		assert(resp.handled && resp.status == 400);

		resp = route_scope_request(
			make_req("POST", "/scope/api/lens/use", "", R"({"name":"logit"})"), deps);
		assert(resp.handled && resp.status == 200);
	}

	/* 6. Model link, experts, traces, jobs (without job_manager), lookup guards, and fallbacks */
	{
		auto resp = route_scope_request(
			make_req(
				"POST", "/scope/api/model/link", "",
				R"({"model":"router-alt-model","checkpoint":"router-test-model"})"),
			deps);
		assert(resp.handled && resp.status == 200);
		assert(reloaded_model == "router-alt-model" && reloaded_best);

		resp = route_scope_request(make_req("GET", "/scope/api/experts/grid", "layer=0"),
		                           deps);
		assert(resp.handled && resp.status == 200);
		JsonValue jg;
		assert(json_parse(resp.body, jg) == 0 && jg["num_experts"].is_null());

		resp = route_scope_request(make_req("GET", "/scope/api/experts/specialists"), deps);
		assert(resp.handled && resp.status == 400);

		resp = route_scope_request(
			make_req("GET", "/scope/api/traces/missing/routing", "last=bad"), deps);
		assert(resp.handled && resp.status == 400);

		resp = route_scope_request(make_req("GET", "/scope/api/traces/missing/routing"),
		                           deps);
		assert(resp.handled && resp.status == 404);

		resp = route_scope_request(make_req("GET", "/scope/api/traces/some-id"), deps);
		assert(resp.handled && resp.status == 501);

		resp = route_scope_request(make_req("GET", "/scope/api/jobs"), deps);
		assert(resp.handled && resp.status == 503);

		resp = route_scope_request(make_req("POST", "/scope/api/jobs//cancel", "", "{}"),
		                           deps);
		assert(resp.handled && resp.status == 400);

		resp = route_scope_request(
			make_req("POST", "/scope/api/lookup", "", R"({"stop":true})"), deps);
		assert(resp.handled && resp.status == 200);
		assert(resp.body == R"({"stopped":false})");

		resp = route_scope_request(
			make_req("POST", "/scope/api/lookup", "", R"({"trace":"missing"})"), deps);
		assert(resp.handled && resp.status == 404);

		resp = route_scope_request(make_req("GET", "/scope/api/does-not-exist"), deps);
		assert(resp.handled && resp.status == 404);

		resp = route_scope_request(make_req("GET", "/v1/models"), deps);
		assert(!resp.handled);
	}

	store->close();
	fs::remove_all(root, ec);
}

int main(int argc, char **argv)
{
	assert(argc >= 1 && argv[0] != nullptr);
	g_self_dir = resolve_self_dir(argv[0]);
	g_tmp_root = fs::temp_directory_path() / ("cinder_scope_srv_" + std::to_string(::getpid()));
	static TmpRootGuard tmp_guard;
	{
		std::error_code ec;
		fs::remove_all(g_tmp_root, ec);
		fs::create_directories(g_tmp_root, ec);
		assert(!ec);
	}
	/* Anything that falls back to the default scope location stays inside the scratch tree. */
	::setenv("CINDER_SCOPE_DIR", (g_tmp_root / "default_scope").c_str(), 1);
	test_helpers();
	test_zero_socket_scope_router();
	test_server_integration();
	test_non_loopback_trace_and_not_ready();
	test_wave2_dense_and_moe();
	test_wave3_steering_words_and_edit();
	test_wave3_ple_lookup();
	test_wave4_scope_jobs();
	std::printf("test_scope_server: PASS\n");
	return 0;
}
