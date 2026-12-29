/*
 * Cinder ASan integration tests: tests/test_engine_server_logging.cpp
 *
 * Offline, zero-GPU verification of CinderServer structured logging & HTTP/SSE API:
 *   1. X-Request-Id generation, sanitization, and response/SSE header echo
 *   2. Quiet polling routes (/health, /v1/status, /v1/models, /v1/logs) at DEBUG vs
 *      inference/control routes at INFO and >=400 at WARN
 *   3. Privacy default vs log_prompts vs full_logging payload capture + secret redaction
 *      across streaming and non-streaming /v1/chat/completions
 *   4. Authenticated GET /v1/logs filtering, pagination, and runtime config reporting
 *   5. Authenticated SSE GET /v1/logs/stream (Last-Event-ID, 429 max-8 cap, disconnect, stop())
 *   6. Authenticated POST /v1/logs/config validation, CSRF rejection, level restoration
 *   7. GET /v1/status top-level "logging" object
 */
#include "base/http_transport.h"
#include "base/json.h"
#include "base/log.h"
#include "server/server.h"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <netinet/in.h>
#include <poll.h>
#include <random>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

uint16_t f32_to_bf16(float f)
{
	uint32_t u = 0;
	std::memcpy(&u, &f, 4);
	return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

void write_text(const fs::path &p, const std::string &s)
{
	std::ofstream f(p, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

struct SfT {
	std::string name, dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void add_bf16(std::vector<SfT> &v, const std::string &name, const std::vector<uint64_t> &shape,
              const std::vector<float> &vals)
{
	SfT t{name, "BF16", shape, std::vector<uint8_t>(vals.size() * 2u)};
	for (size_t i = 0; i < vals.size(); i++) {
		uint16_t b = f32_to_bf16(vals[i]);
		std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
	}
	v.push_back(std::move(t));
}

void write_sf(const fs::path &p, const std::vector<SfT> &ts)
{
	JsonValue hdr = JsonValue::make_object();
	size_t off = 0;
	for (const auto &t : ts) {
		JsonValue e = JsonValue::make_object();
		e["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		e["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
		e["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(e);
		off += t.bytes.size();
	}
	std::string hs = json_stringify(hdr);
	while ((hs.size() % 8u) != 0u)
		hs.push_back(' ');
	uint64_t hlen = hs.size();
	std::ofstream f(p, std::ios::binary);
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
	for (const auto &t : ts)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
		        static_cast<std::streamsize>(t.bytes.size()));
}

void create_tiny_qwen3_dir(const fs::path &dir)
{
	fs::create_directories(dir);
	const uint32_t V = 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;
	std::mt19937 rng(555u);
	std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
	auto rvec = [&](size_t n) {
		std::vector<float> r(n);
		for (float &x : r)
			x = dist(rng);
		return r;
	};

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = 2;
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["tie_word_embeddings"] = false;
	write_text(dir / "config.json", json_stringify(cfg));

	JsonValue vocab = JsonValue::make_object();
	for (uint32_t i = 0; i < V - 4u; i++) {
		std::string s = (i < 26u) ? std::string(1, static_cast<char>('a' + i))
		                          : ("w" + std::to_string(i));
		vocab[s] = static_cast<int64_t>(i);
	}
	JsonValue added = JsonValue::make_array();
	auto sp = [&](uint32_t id, const char *s, bool is_sp) {
		JsonValue a = JsonValue::make_object();
		a["id"] = static_cast<int64_t>(id);
		a["content"] = s;
		a["special"] = is_sp;
		added.push_back(std::move(a));
	};
	sp(V - 4u, "<|im_start|>", true);
	sp(V - 3u, "<|im_end|>", true);
	sp(V - 2u, "<think>", false);
	sp(V - 1u, "</think>", false);

	JsonValue m = JsonValue::make_object();
	m["type"] = "BPE";
	m["vocab"] = std::move(vocab);
	m["merges"] = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object();
	dec["type"] = "ByteLevel";
	JsonValue tj = JsonValue::make_object();
	tj["model"] = std::move(m);
	tj["added_tokens"] = std::move(added);
	tj["decoder"] = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));

	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
	add_bf16(ts, "lm_head.weight", {V, D}, rvec(V * D));
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 0.0f));
	for (int l = 0; l < 2; l++) {
		std::string p = "model.layers." + std::to_string(l) + ".";
		add_bf16(ts, p + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
		add_bf16(ts, p + "post_attention_layernorm.weight", {D},
		         std::vector<float>(D, 0.0f));
		add_bf16(ts, p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
		add_bf16(ts, p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
		add_bf16(ts, p + "self_attn.q_proj.weight", {NH * HD, D}, rvec(NH * HD * D));
		add_bf16(ts, p + "self_attn.k_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
		add_bf16(ts, p + "self_attn.v_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
		add_bf16(ts, p + "self_attn.o_proj.weight", {D, NH * HD}, rvec(D * NH * HD));
		add_bf16(ts, p + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
		add_bf16(ts, p + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
		add_bf16(ts, p + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));
	}
	write_sf(dir / "model.safetensors", ts);
}

int connect_loopback(uint16_t port)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return -1;
	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(port);
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return -1;
	}
	return fd;
}

struct RawResp {
	http::HttpResponseHead head;
	std::string body;
};

bool http_req(uint16_t port, const std::string &method, const std::string &target,
              const std::string &body, const std::string &extra_hdrs, RawResp &out)
{
	out = RawResp{};
	int fd = connect_loopback(port);
	if (fd < 0)
		return false;

	std::string req = method + " " + target + " HTTP/1.1\r\n" +
	                  "Host: 127.0.0.1:" + std::to_string(port) + "\r\n" + extra_hdrs;
	if (!body.empty() || method == "POST") {
		req += "Content-Type: application/json\r\n";
		req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
	}
	req += "Connection: close\r\n\r\n";
	req += body;

	if (!http::send_all_fd(fd, req.data(), req.size())) {
		::close(fd);
		return false;
	}

	std::string raw;
	char buf[4096];
	for (;;) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			break;
		raw.append(buf, static_cast<size_t>(n));
	}
	::close(fd);

	const size_t sep = raw.find("\r\n\r\n");
	if (sep == std::string::npos)
		return false;
	if (http::parse_http_response_head(std::string_view(raw.data(), sep), out.head) != 0)
		return false;
	const std::string rest = raw.substr(sep + 4u);
	if (out.head.chunked) {
		http::IncrementalChunkDecoder dec;
		const auto st = dec.feed(rest, out.body);
		if (st != http::IncrementalChunkDecoder::Status::Done)
			return false;
	} else {
		out.body = rest;
	}
	return true;
}

std::string jstr(const JsonValue &obj, const std::string &k)
{
	const JsonValue *v = obj.find(k);
	return (v && v->is_string()) ? v->as_string() : std::string();
}

int64_t jint(const JsonValue &obj, const std::string &k)
{
	const JsonValue *v = obj.find(k);
	return (v && v->is_int()) ? v->as_int() : 0;
}

bool jbool(const JsonValue &obj, const std::string &k)
{
	const JsonValue *v = obj.find(k);
	return v && v->is_bool() && v->as_bool();
}

void run_tests(const fs::path &tmp_root)
{
	const fs::path model_dir = tmp_root / "q3_srv_log";
	create_tiny_qwen3_dir(model_dir);

	log::LogConfig lcfg;
	lcfg.level = log::LogLevel::Info;
	lcfg.format = log::LogFormat::Text;
	lcfg.stderr_enabled = false;
	CHECK(log::init(lcfg) == 0, "log::init failed");

	ServerOptions sopts;
	sopts.engine.model_path = model_dir.string();
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.context_len = 128u;
	sopts.engine.max_tokens = 4u;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "tiny-qwen3";
	sopts.api_key = "srv-secret-key";
	sopts.keep_awake = false;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0, "srv.start failed: " + err);
	CHECK(srv.wait_ready(30000u, &err) == 0, "srv.wait_ready failed: " + err);
	const uint16_t port = srv.bound_port();
	const std::string auth = "Authorization: Bearer srv-secret-key\r\n";

	/* 1. Auth enforcement on /v1/logs* */
	{
		RawResp r;
		CHECK(http_req(port, "GET", "/v1/logs", "", "", r), "GET /v1/logs unauth");
		CHECK(r.head.status_code == 401, "expected 401 for unauth /v1/logs");
		CHECK(r.head.headers.count("x-request-id") == 1u,
		      "expected X-Request-Id on 401 response");
		CHECK(http_req(port, "GET", "/v1/logs/stream", "", "", r),
		      "GET /v1/logs/stream unauth");
		CHECK(r.head.status_code == 401, "expected 401 for unauth /v1/logs/stream");
		CHECK(http_req(port, "POST", "/v1/logs/config", "{}", "", r),
		      "POST /v1/logs/config unauth");
		CHECK(r.head.status_code == 401, "expected 401 for unauth /v1/logs/config");
	}

	/* 2. X-Request-Id sanitization & echo */
	{
		RawResp r;
		CHECK(http_req(port, "GET", "/health", "", "X-Request-Id: trace-client_1.2:3\r\n",
		               r),
		      "GET /health");
		CHECK(r.head.status_code == 200, "health 200");
		CHECK(r.head.headers["x-request-id"] == "trace-client_1.2:3",
		      "expected valid X-Request-Id echoed");

		CHECK(http_req(port, "GET", "/health", "",
		               "X-Request-Id: invalid id with spaces\r\n", r),
		      "GET /health bad id");
		CHECK(r.head.status_code == 200, "health 200 bad id");
		CHECK(r.head.headers["x-request-id"].rfind("req_", 0u) == 0u,
		      "expected generated req_ ID for invalid incoming X-Request-Id");
	}

	/* 3. /v1/status includes "logging" block */
	{
		RawResp r;
		CHECK(http_req(port, "GET", "/v1/status", "", auth, r), "GET /v1/status");
		CHECK(r.head.status_code == 200, "status 200");
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0 && j.is_object(), "parse /v1/status");
		const JsonValue *lj = j.find("logging");
		CHECK(lj && lj->is_object(), "missing logging block in /v1/status");
		CHECK(jstr(*lj, "level") == "info", "logging.level == info");
		CHECK(jstr(*lj, "format") == "text", "logging.format == text");
		CHECK(!jbool(*lj, "log_prompts"), "logging.log_prompts == false");
		CHECK(!jbool(*lj, "full_logging"), "logging.full_logging == false");
		CHECK(!jbool(*lj, "file_enabled"), "logging.file_enabled == false");
	}

	/* 4. Inference at INFO: quiet polls silent, inference emits completion summary, payloads off */
	{
		RawResp r_snap0;
		CHECK(http_req(port, "GET", "/v1/logs?limit=2000", "", auth, r_snap0),
		      "GET /v1/logs baseline");
		JsonValue j0;
		CHECK(json_parse(r_snap0.body, j0) == 0, "parse baseline logs");
		const uint64_t baseline_seq = static_cast<uint64_t>(j0["next_seq"].as_int());

		/* Quiet polls at INFO should NOT produce INFO records */
		RawResp r_poll;
		CHECK(http_req(port, "GET", "/v1/models", "", auth, r_poll), "GET /v1/models");
		CHECK(r_poll.head.status_code == 200, "models 200");

		/* Non-streaming chat completion */
		RawResp r_chat;
		const std::string chat_body =
			R"({"model":"tiny-qwen3","messages":[{"role":"user","content":"ab"}],"max_tokens":3,"stream":false})";
		CHECK(http_req(port, "POST", "/v1/chat/completions", chat_body,
		               auth + "X-Request-Id: req-chat-1\r\n", r_chat),
		      "POST /v1/chat/completions");
		CHECK(r_chat.head.status_code == 200, "chat 200");
		CHECK(r_chat.head.headers["x-request-id"] == "req-chat-1", "chat X-Request-Id");

		RawResp r_snap1;
		CHECK(http_req(port, "GET",
		               "/v1/logs?after=" + std::to_string(baseline_seq) + "&level=info", "",
		               auth, r_snap1),
		      "GET /v1/logs after chat");
		CHECK(r_snap1.head.status_code == 200, "logs 200");
		JsonValue j1;
		CHECK(json_parse(r_snap1.body, j1) == 0, "parse logs after chat");
		const auto &recs = j1["records"].as_array();
		bool saw_models_poll = false;
		bool saw_chat = false;
		for (const auto &rv : recs) {
			const auto *fv = rv.find("fields");
			if (fv && fv->is_object()) {
				const std::string p = jstr(*fv, "path");
				if (p == "/v1/models")
					saw_models_poll = true;
				if (p == "/v1/chat/completions") {
					saw_chat = true;
					CHECK(jstr(rv, "request_id") == "req-chat-1",
					      "record request_id");
					CHECK(jstr(rv, "model") == "tiny-qwen3", "record model");
					CHECK(jint(*fv, "status") == 200, "status == 200");
					CHECK(!jbool(*fv, "stream"), "stream == false");
					CHECK(jint(*fv, "prompt_tokens") > 0, "prompt_tokens > 0");
					CHECK(jint(*fv, "completion_tokens") > 0,
					      "completion_tokens > 0");
					CHECK(fv->find("ttft_ms") != nullptr, "ttft_ms present");
					CHECK(fv->find("tok_s") != nullptr, "tok_s present");
					CHECK(fv->find("elapsed_ms") != nullptr,
					      "elapsed_ms present");
					CHECK(fv->find("finish_reason") != nullptr,
					      "finish_reason present");
					CHECK(rv.find("input_payload") == nullptr,
					      "privacy: input_payload absent by default");
					CHECK(rv.find("output_payload") == nullptr,
					      "privacy: output_payload absent by default");
				}
			}
		}
		CHECK(!saw_models_poll, "quiet /v1/models should not log at INFO");
		CHECK(saw_chat, "expected INFO completion record for /v1/chat/completions");
	}

	/* 5. POST /v1/logs/config validation, CSRF rejection, log_prompts vs full_logging */
	{
		RawResp r_bad;
		CHECK(http_req(port, "POST", "/v1/logs/config", R"({"unknown":1})", auth, r_bad),
		      "bad field");
		CHECK(r_bad.head.status_code == 400, "expected 400 on unknown field");
		CHECK(http_req(port, "POST", "/v1/logs/config", R"({"level":"verbose"})", auth,
		               r_bad),
		      "bad level");
		CHECK(r_bad.head.status_code == 400, "expected 400 on invalid level");
		CHECK(http_req(port, "POST", "/v1/logs/config", R"({"level":"debug"})",
		               auth + "Sec-Fetch-Site: cross-site\r\n", r_bad),
		      "cross-site");
		CHECK(r_bad.head.status_code == 403, "expected 403 on cross-site POST");

		/* Enable log_prompts only */
		RawResp r_lp;
		CHECK(http_req(port, "POST", "/v1/logs/config", R"({"log_prompts":true})", auth,
		               r_lp),
		      "enable log_prompts");
		CHECK(r_lp.head.status_code == 200, "enable log_prompts 200");
		JsonValue jlp;
		CHECK(json_parse(r_lp.body, jlp) == 0, "parse log_prompts resp");
		CHECK(!jlp["warning"].as_string().empty(), "expected warning for log_prompts");
		const uint64_t seq_lp = log::snapshot_ring(log::LogFilter{}).back().seq;

		RawResp r_chat_lp;
		const std::string prompt_secret =
			R"({"model":"tiny-qwen3","messages":[{"role":"user","content":"hf_AbCdEfGhIjKlMnOpQr"}],"max_tokens":2})";
		CHECK(http_req(port, "POST", "/v1/chat/completions", prompt_secret,
		               auth + "X-Request-Id: req-lp-1\r\n", r_chat_lp),
		      "chat with log_prompts");
		CHECK(r_chat_lp.head.status_code == 200, "chat lp 200");

		RawResp r_get_lp;
		CHECK(http_req(port, "GET", "/v1/logs?after=" + std::to_string(seq_lp), "", auth,
		               r_get_lp),
		      "GET logs after lp");
		JsonValue jget_lp;
		CHECK(json_parse(r_get_lp.body, jget_lp) == 0, "parse get lp");
		bool saw_lp = false;
		for (const auto &rv : jget_lp["records"].as_array()) {
			if (jstr(rv, "request_id") == "req-lp-1") {
				saw_lp = true;
				const std::string inp = jstr(rv, "input_payload");
				CHECK(inp.find("[REDACTED]") != std::string::npos,
				      "expected hf_ token redacted in input_payload");
				CHECK(inp.find("hf_AbCdEfGhIjKlMnOpQr") == std::string::npos,
				      "raw hf_ token leaked in input_payload");
				CHECK(rv.find("output_payload") == nullptr,
				      "output_payload must stay absent when only log_prompts=true");
			}
		}
		CHECK(saw_lp, "expected req-lp-1 log record");

		/* Enable full_logging: captures streaming output_payload + quiet polls at DEBUG */
		RawResp r_fl;
		CHECK(http_req(port, "POST", "/v1/logs/config", R"({"full_logging":true})", auth,
		               r_fl),
		      "enable full_logging");
		CHECK(r_fl.head.status_code == 200, "full_logging 200");
		JsonValue jfl;
		CHECK(json_parse(r_fl.body, jfl) == 0, "parse full_logging resp");
		CHECK(jfl["config"]["level"].as_string() == "debug",
		      "full_logging raises effective level to debug");
		const uint64_t seq_fl = log::snapshot_ring(log::LogFilter{}).back().seq;

		RawResp r_poll_dbg;
		CHECK(http_req(port, "GET", "/v1/models", "", auth, r_poll_dbg),
		      "GET /v1/models under debug");

		RawResp r_stream;
		const std::string stream_body =
			R"({"model":"tiny-qwen3","messages":[{"role":"user","content":"cd"}],"max_tokens":3,"stream":true})";
		CHECK(http_req(port, "POST", "/v1/chat/completions", stream_body,
		               auth + "X-Request-Id: req-fl-stream\r\n", r_stream),
		      "streaming chat under full_logging");
		CHECK(r_stream.head.status_code == 200, "stream chat 200");
		CHECK(r_stream.head.headers["x-request-id"] == "req-fl-stream",
		      "stream X-Request-Id");

		RawResp r_get_fl;
		CHECK(http_req(port, "GET", "/v1/logs?after=" + std::to_string(seq_fl), "", auth,
		               r_get_fl),
		      "GET logs after full_logging");
		JsonValue jget_fl;
		CHECK(json_parse(r_get_fl.body, jget_fl) == 0, "parse get fl");
		bool saw_dbg_poll = false;
		bool saw_stream_fl = false;
		for (const auto &rv : jget_fl["records"].as_array()) {
			const JsonValue *fv = rv.find("fields");
			if (jstr(rv, "level") == "debug" && fv &&
			    jstr(*fv, "path") == "/v1/models") {
				saw_dbg_poll = true;
			}
			if (jstr(rv, "request_id") == "req-fl-stream") {
				saw_stream_fl = true;
				CHECK(fv && jbool(*fv, "stream"), "stream == true");
				CHECK(rv.find("input_payload") != nullptr,
				      "input_payload present under full_logging");
				CHECK(!jstr(rv, "output_payload").empty(),
				      "output_payload captured for streaming under full_logging");
			}
		}
		CHECK(saw_dbg_poll, "expected DEBUG record for /v1/models when level=debug");
		CHECK(saw_stream_fl, "expected streaming full_logging record");

		/* Disable full_logging & log_prompts -> restores configured_level ("info") */
		RawResp r_off;
		CHECK(http_req(port, "POST", "/v1/logs/config",
		               R"({"log_prompts":false,"full_logging":false})", auth, r_off),
		      "disable verbose logging");
		CHECK(r_off.head.status_code == 200, "disable verbose 200");
		JsonValue joff;
		CHECK(json_parse(r_off.body, joff) == 0, "parse disable resp");
		CHECK(joff["config"]["level"].as_string() == "info",
		      "disabling full_logging restores info level");
		CHECK(joff["warning"].as_string().empty(), "warning cleared");
	}

	/* 6. GET /v1/logs filters (component, q, limit) */
	{
		RawResp r_f;
		CHECK(http_req(port, "GET", "/v1/logs?component=server&q=req-fl-stream&limit=10",
		               "", auth, r_f),
		      "GET /v1/logs filtered");
		CHECK(r_f.head.status_code == 200, "filtered 200");
		JsonValue jf;
		CHECK(json_parse(r_f.body, jf) == 0, "parse filtered");
		CHECK(jf["records"].as_array().size() == 1u, "expected 1 matching record");
	}

	/* 7. SSE GET /v1/logs/stream: backlog + Last-Event-ID + live event + 429 cap + disconnect */
	{
		auto open_sse_stream = [&](const std::string &extra_hdrs, int &out_fd,
		                           http::HttpResponseHead &out_head,
		                           std::string &out_leftover) -> bool {
			out_fd = connect_loopback(port);
			if (out_fd < 0)
				return false;
			const std::string req = "GET /v1/logs/stream HTTP/1.1\r\nHost: 127.0.0.1:" +
			                        std::to_string(port) + "\r\n" + auth + extra_hdrs +
			                        "Connection: close\r\n\r\n";
			if (!http::send_all_fd(out_fd, req.data(), req.size())) {
				::close(out_fd);
				out_fd = -1;
				return false;
			}
			if (http::read_http_response_head(out_fd, out_leftover, out_head, 3000,
			                                  nullptr) != 0) {
				::close(out_fd);
				out_fd = -1;
				return false;
			}
			return true;
		};

		/* Test Last-Event-ID + live event arrival */
		const uint64_t pre_seq = log::snapshot_ring(log::LogFilter{}).back().seq;
		int sfd = -1;
		http::HttpResponseHead sh;
		std::string leftover;
		CHECK(open_sse_stream("Last-Event-ID: " + std::to_string(pre_seq) + "\r\n", sfd, sh,
		                      leftover),
		      "open SSE /v1/logs/stream");
		CHECK(sh.status_code == 200, "SSE status 200");
		CHECK(http::is_sse_content_type(sh.headers["content-type"]), "SSE content-type");
		CHECK(sh.headers.count("x-request-id") == 1u, "SSE X-Request-Id");

		/* Emit a live record after stream connects */
		CINDER_LOG_INFO("server", "live_sse_marker_xyz");

		http::IncrementalChunkDecoder cdec;
		http::SseFrameParser sse_parser;
		std::vector<http::SseEvent> events;
		auto feed_bytes = [&](std::string_view chunk) {
			std::string decoded;
			(void)cdec.feed(chunk, decoded);
			if (!decoded.empty()) {
				sse_parser.feed(decoded, [&](const http::SseEvent &ev) {
					events.push_back(ev);
					return false;
				});
			}
		};
		if (!leftover.empty())
			feed_bytes(leftover);

		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
		char rbuf[2048];
		while (events.empty() && std::chrono::steady_clock::now() < deadline) {
			pollfd pfd{sfd, POLLIN, 0};
			if (::poll(&pfd, 1, 100) > 0 && (pfd.revents & POLLIN)) {
				ssize_t n = ::recv(sfd, rbuf, sizeof(rbuf), 0);
				if (n <= 0)
					break;
				feed_bytes(std::string_view(rbuf, static_cast<size_t>(n)));
			}
		}
		::close(sfd);
		CHECK(!events.empty(), "expected live SSE log event");
		CHECK(events[0].event == "log", "SSE event name == log");
		CHECK(events[0].data.find("live_sse_marker_xyz") != std::string::npos,
		      "SSE event contains live marker");

		/* Wait briefly for disconnected stream slot to release */
		std::this_thread::sleep_for(std::chrono::milliseconds(350));

		/* Open 8 concurrent streams -> 9th gets 429 */
		std::vector<int> stream_fds;
		for (int k = 0; k < 8; ++k) {
			int fd_k = -1;
			http::HttpResponseHead hk;
			std::string lk;
			CHECK(open_sse_stream("Last-Event-ID: " + std::to_string(pre_seq) + "\r\n",
			                      fd_k, hk, lk),
			      "open stream #" + std::to_string(k));
			CHECK(hk.status_code == 200, "stream #" + std::to_string(k) + " 200");
			stream_fds.push_back(fd_k);
		}
		{
			RawResp r_429;
			CHECK(http_req(port, "GET", "/v1/logs/stream", "", auth, r_429),
			      "9th stream request");
			CHECK(r_429.head.status_code == 429, "9th stream should return 429");
			CHECK(r_429.body.find("too_many_log_streams") != std::string::npos,
			      "429 body mentions too_many_log_streams");
		}
		/* Keep one stream open across srv.stop() to verify clean stop wakeup! */
		for (size_t k = 1u; k < stream_fds.size(); ++k)
			::close(stream_fds[k]);

		/* Wait for stream slots to release before tail-limit test */
		std::this_thread::sleep_for(std::chrono::milliseconds(350));

		/* 8. Trailing limit (no after / no Last-Event-ID) returns MOST RECENT records */
		for (int i = 0; i < 6; ++i)
			CINDER_LOG_INFO("server", "tail_seq_%d", i);
		{
			RawResp r_tail;
			CHECK(http_req(port, "GET", "/v1/logs?limit=3", "", auth, r_tail),
			      "GET /v1/logs?limit=3");
			CHECK(r_tail.head.status_code == 200, "tail 200");
			JsonValue jt;
			CHECK(json_parse(r_tail.body, jt) == 0, "parse tail logs");
			const auto &arr = jt["records"].as_array();
			CHECK(arr.size() == 3u, "expected 3 trailing records");
			CHECK(jstr(arr[0], "msg") == "tail_seq_3",
			      "oldest of tail == 3, got: " + r_tail.body);
			CHECK(jstr(arr[1], "msg") == "tail_seq_4", "middle of tail == 4");
			CHECK(jstr(arr[2], "msg") == "tail_seq_5", "newest of tail == 5");
		}
		{
			int tfd = connect_loopback(port);
			CHECK(tfd >= 0, "connect SSE tail");
			const std::string treq =
				"GET /v1/logs/stream?limit=2 HTTP/1.1\r\nHost: 127.0.0.1:" +
				std::to_string(port) + "\r\n" + auth + "Connection: close\r\n\r\n";
			CHECK(http::send_all_fd(tfd, treq.data(), treq.size()), "send SSE tail");
			http::HttpResponseHead th;
			std::string tleft;
			CHECK(http::read_http_response_head(tfd, tleft, th, 3000, nullptr) == 0,
			      "read SSE tail head");
			CHECK(th.status_code == 200, "SSE tail 200");

			http::IncrementalChunkDecoder tcdec;
			http::SseFrameParser tparser;
			std::vector<http::SseEvent> tevs;
			auto tfeed = [&](std::string_view sv) {
				std::string dec;
				(void)tcdec.feed(sv, dec);
				if (!dec.empty()) {
					tparser.feed(dec, [&](const http::SseEvent &ev) {
						tevs.push_back(ev);
						return true;
					});
				}
			};
			if (!tleft.empty())
				tfeed(tleft);
			const auto dl1 = std::chrono::steady_clock::now() + std::chrono::seconds(2);
			char tbuf[2048];
			while (tevs.size() < 2u && std::chrono::steady_clock::now() < dl1) {
				pollfd pfd{tfd, POLLIN, 0};
				if (::poll(&pfd, 1, 50) > 0 && (pfd.revents & POLLIN)) {
					ssize_t n = ::recv(tfd, tbuf, sizeof(tbuf), 0);
					if (n <= 0)
						break;
					tfeed(std::string_view(tbuf, static_cast<size_t>(n)));
				}
			}
			CHECK(tevs.size() == 2u, "SSE tail backlog must emit exactly 2 events");
			CHECK(tevs[0].data.find("tail_seq_4") != std::string::npos,
			      "SSE tail backlog[0] == tail_seq_4");
			CHECK(tevs[1].data.find("tail_seq_5") != std::string::npos,
			      "SSE tail backlog[1] == tail_seq_5");

			CINDER_LOG_INFO("server", "tail_live_after_2");
			const auto dl2 = std::chrono::steady_clock::now() + std::chrono::seconds(2);
			while (tevs.size() < 3u && std::chrono::steady_clock::now() < dl2) {
				pollfd pfd{tfd, POLLIN, 0};
				if (::poll(&pfd, 1, 50) > 0 && (pfd.revents & POLLIN)) {
					ssize_t n = ::recv(tfd, tbuf, sizeof(tbuf), 0);
					if (n <= 0)
						break;
					tfeed(std::string_view(tbuf, static_cast<size_t>(n)));
				}
			}
			::close(tfd);
			CHECK(tevs.size() >= 3u &&
			              tevs[2].data.find("tail_live_after_2") != std::string::npos,
			      "SSE tail receives live event after 2-record backlog");
		}

		srv.stop();
		::close(stream_fds[0]);
	}

	log::shutdown();

	/* 9. Loopback & Origin gate when --api-key is unset, even with --cors-origin '*' */
	{
		CHECK(log::init(lcfg) == 0, "log::init #2 failed");
		ServerOptions sopts2;
		sopts2.engine.model_path = model_dir.string();
		sopts2.engine.mode = ExecMode::SingleCpu;
		sopts2.engine.context_len = 128u;
		sopts2.engine.max_tokens = 4u;
		sopts2.host = "127.0.0.1";
		sopts2.port = 0u;
		sopts2.model_alias = "tiny-qwen3";
		sopts2.api_key = "";
		sopts2.cors_origin = "*";
		sopts2.keep_awake = false;

		CinderServer srv2;
		std::string err2;
		CHECK(srv2.start(sopts2, &err2) == 0, "srv2.start failed: " + err2);
		CHECK(srv2.wait_ready(30000u, &err2) == 0, "srv2.wait_ready failed: " + err2);
		const uint16_t port2 = srv2.bound_port();

		const std::string evil_hdr =
			"Origin: https://evil.example\r\nX-Request-Id: req-cors-deny\r\n";
		for (const auto &[method, path, body] :
		     std::vector<std::tuple<std::string, std::string, std::string>>{
			     {"GET", "/v1/logs", ""},
			     {"GET", "/v1/logs/stream", ""},
			     {"POST", "/v1/logs/config", R"({"level":"debug"})"},
		     }) {
			RawResp r;
			CHECK(http_req(port2, method, path, body, evil_hdr, r),
			      "cross-origin " + method + " " + path);
			CHECK(r.head.status_code == 403,
			      "expected 403 for cross-origin " + method + " " + path);
			CHECK(r.head.headers.count("access-control-allow-origin") == 0u,
			      "403 must NOT emit Access-Control-Allow-Origin");
			CHECK(r.head.headers["x-request-id"] == "req-cors-deny",
			      "403 must preserve X-Request-Id");
			JsonValue ej;
			CHECK(json_parse(r.body, ej) == 0, "parse 403 JSON");
			CHECK(jstr(ej["error"], "type") == "permission_error",
			      "403 error.type == permission_error");
		}

		RawResp r_ok;
		CHECK(http_req(port2, "GET", "/v1/logs", "", "", r_ok),
		      "loopback GET /v1/logs without Origin");
		CHECK(r_ok.head.status_code == 200, "loopback GET /v1/logs 200");

		srv2.stop();
		log::shutdown();
	}
}

} /* namespace */

int main()
{
	std::signal(SIGPIPE, SIG_IGN);
	char tmpl[] = "/tmp/cinder_srv_log_test_XXXXXX";
	char *made = ::mkdtemp(tmpl);
	if (!made) {
		std::fprintf(stderr, "mkdtemp failed\n");
		return 1;
	}
	const fs::path tmp_root = made;
	run_tests(tmp_root);
	std::error_code ec;
	fs::remove_all(tmp_root, ec);

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_server_logging: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_server_logging\n");
	return 0;
}
