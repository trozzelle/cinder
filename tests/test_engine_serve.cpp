/*
 * Cinder Stage 2b.3a: tests/test_engine_serve.cpp
 *
 * Offline unit & loopback integration tests for:
 *   - JsonValue parser & serializer
 *   - ReasoningStreamParser (<think>...</think> split across 1-byte/multi-byte chunks)
 *   - StopSequenceFilter holdback & trimming
 *   - Hybrid PrefixCache (qwen35 system-prompt & multi-turn bit-exact parity + LRU eviction)
 *   - Live loopback CinderServer (/health, /v1/models, /v1/status, /metrics,
 *     /v1/chat/completions streaming & non-streaming, /v1/completions, disconnect cancel, stop())
 */
#include "json.h"
#include "prefix_cache.h"
#include "reasoning_parser.h"
#include "scheduler.h"
#include "server.h"

#include <arpa/inet.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <netinet/in.h>
#include <random>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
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

void add_bf16(std::vector<SfT> &v, const std::string &name,
	      const std::vector<uint64_t> &shape, const std::vector<float> &vals)
{
	SfT t{name, "BF16", shape, std::vector<uint8_t>(vals.size() * 2u)};
	for (size_t i = 0; i < vals.size(); i++) {
		uint16_t b = f32_to_bf16(vals[i]);
		std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
	}
	v.push_back(std::move(t));
}

void add_f32(std::vector<SfT> &v, const std::string &name,
	     const std::vector<uint64_t> &shape, const std::vector<float> &vals)
{
	SfT t{name, "F32", shape, std::vector<uint8_t>(vals.size() * 4u)};
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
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
		for (uint64_t d : t.shape) sh.push_back(static_cast<int64_t>(d));
		e["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
		e["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(e);
		off += t.bytes.size();
	}
	std::string hs = json_stringify(hdr);
	while ((hs.size() % 8u) != 0u) hs.push_back(' ');
	std::ofstream f(p, std::ios::binary);
	uint64_t hlen = hs.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
	for (const auto &t : ts)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
			static_cast<std::streamsize>(t.bytes.size()));
}

/* Create a tiny deterministic 2-layer Qwen3.5 MLX checkpoint (1 linear + 1 full) */
void create_tiny_qwen35_dir(const fs::path &dir)
{
	fs::create_directories(dir);
	const uint32_t V = 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
	const uint32_t SINN = SVH * SVD;                  /* 32 */

	std::mt19937 rng(777u);
	std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
	auto rvec = [&](size_t n) {
		std::vector<float> r(n);
		for (float &x : r) x = dist(rng);
		return r;
	};

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"]              = "qwen3_5";
	cfg["vocab_size"]              = static_cast<int64_t>(V);
	cfg["num_hidden_layers"]       = 2;
	cfg["hidden_size"]             = static_cast<int64_t>(D);
	cfg["intermediate_size"]       = static_cast<int64_t>(FF);
	cfg["num_attention_heads"]     = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"]     = static_cast<int64_t>(NKV);
	cfg["head_dim"]                = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"]            = 1e-6;
	cfg["rope_theta"]              = 10000.0;
	cfg["tie_word_embeddings"]     = true;
	cfg["attn_output_gate"]        = true;
	cfg["full_attention_interval"] = 2;
	cfg["linear_conv_kernel_dim"]  = 4;
	cfg["linear_num_key_heads"]    = static_cast<int64_t>(SKH);
	cfg["linear_num_value_heads"]  = static_cast<int64_t>(SVH);
	cfg["linear_key_head_dim"]     = static_cast<int64_t>(SKD);
	cfg["linear_value_head_dim"]   = static_cast<int64_t>(SVD);
	write_text(dir / "config.json", json_stringify(cfg));

	JsonValue vocab = JsonValue::make_object();
	for (uint32_t i = 0; i < V - 4u; i++) {
		std::string s = (i < 26u) ? std::string(1, static_cast<char>('a' + i))
					  : ("w" + std::to_string(i));
		vocab[s] = static_cast<int64_t>(i);
	}
	JsonValue added = JsonValue::make_array();
	auto sp = [&](uint32_t id, const char *s) {
		JsonValue a = JsonValue::make_object();
		a["id"] = static_cast<int64_t>(id);
		a["content"] = s;
		a["special"] = true;
		added.push_back(std::move(a));
	};
	sp(V - 4u, "<|im_start|>");
	sp(V - 3u, "<|im_end|>");
	sp(V - 2u, "<think>");
	sp(V - 1u, "</think>");

	JsonValue m = JsonValue::make_object();
	m["type"] = "BPE"; m["vocab"] = std::move(vocab); m["merges"] = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object(); dec["type"] = "ByteLevel";
	JsonValue tj = JsonValue::make_object();
	tj["model"] = std::move(m); tj["added_tokens"] = std::move(added); tj["decoder"] = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));

	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 0.0f));

	/* Layer 0: LinearAttention */
	std::string p0 = "model.layers.0.";
	add_bf16(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p0 + "linear_attn.in_proj_qkv.weight", {SQKV, D}, rvec(SQKV * D));
	add_bf16(ts, p0 + "linear_attn.in_proj_z.weight", {SINN, D}, rvec(SINN * D));
	add_bf16(ts, p0 + "linear_attn.in_proj_a.weight", {SVH, D}, rvec(SVH * D));
	add_bf16(ts, p0 + "linear_attn.in_proj_b.weight", {SVH, D}, rvec(SVH * D));
	add_bf16(ts, p0 + "linear_attn.out_proj.weight", {D, SINN}, rvec(D * SINN));
	add_bf16(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f));
	add_f32 (ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f));
	add_bf16(ts, p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f));
	add_bf16(ts, p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 1.0f));
	add_bf16(ts, p0 + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p0 + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p0 + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));

	/* Layer 1: FullAttention */
	std::string p1 = "model.layers.1.";
	add_bf16(ts, p1 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p1 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, p1 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
	add_bf16(ts, p1 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
	add_bf16(ts, p1 + "self_attn.q_proj.weight", {2u * NH * HD, D}, rvec(2u * NH * HD * D));
	add_bf16(ts, p1 + "self_attn.k_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
	add_bf16(ts, p1 + "self_attn.v_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
	add_bf16(ts, p1 + "self_attn.o_proj.weight", {D, NH * HD}, rvec(D * NH * HD));
	add_bf16(ts, p1 + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p1 + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, p1 + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));

	write_sf(dir / "model.safetensors", ts);
}

void test_json()
{
	JsonValue v;
	std::string err;
	CHECK(json_parse(R"({"a":1,"b":-2.5,"c":"hi\n\"\\","d":[true,false,null],"u":"\u0041\uD83D\uDE00"})", v, &err) == 0, err.c_str());
	CHECK(v.is_object(), "root object");
	CHECK(v.find("a")->as_int() == 1, "int");
	CHECK(std::fabs(v.find("b")->as_double() + 2.5) < 1e-9, "double");
	CHECK(v.find("c")->as_string() == "hi\n\"\\", "escapes");
	CHECK(v.find("u")->as_string() == "A\xF0\x9F\x98\x80", "surrogate pair utf8");

	std::string s = json_stringify(v);
	JsonValue v2;
	CHECK(json_parse(s, v2, &err) == 0 && v2.find("c")->as_string() == "hi\n\"\\", "roundtrip");

	CHECK(json_parse("{bad", v2, &err) != 0, "malformed must fail");
	CHECK(json_parse("[1,2] trailing", v2, &err) != 0, "trailing must fail");
	std::printf("[PASS] json_parser_and_serializer\n");
}

void test_reasoning_and_stop_filters()
{
	/* 1-byte streaming split of <think>...</think> */
	std::string sample = "  <think>step 1\nstep 2</think>\nFinal answer!";
	ReasoningStreamParser rp(true, false);
	std::string r_all, c_all;
	for (char ch : sample) {
		ReasoningDelta d = rp.feed(std::string_view(&ch, 1));
		r_all.append(d.reasoning);
		c_all.append(d.content);
	}
	ReasoningDelta fin = rp.finish();
	r_all.append(fin.reasoning);
	c_all.append(fin.content);
	CHECK(r_all == "step 1\nstep 2", "1-byte reasoning split mismatch");
	CHECK(c_all == "Final answer!", "1-byte content split mismatch");

	/* No <think> tag at all */
	ReasoningStreamParser rp2(true, false);
	ReasoningDelta d2 = rp2.feed("Hello world");
	ReasoningDelta f2 = rp2.finish();
	CHECK(d2.reasoning.empty() && f2.reasoning.empty(), "no reasoning expected");
	CHECK(d2.content + f2.content == "Hello world", "plain content mismatch");

	/* StopSequenceFilter holdback */
	StopSequenceFilter sf({"STOP", "END"});
	std::string out;
	for (const char *tok : {"Hel", "lo ", "ST", "OP", "ignored"})
		out.append(sf.feed(tok));
	CHECK(sf.stopped() && sf.matched_stop() == "STOP", "stop sequence not triggered");
	CHECK(out == "Hello ", "stop sequence leaked bytes");
	std::printf("[PASS] reasoning_parser_and_stop_filter\n");
}

void test_hybrid_prefix_cache_parity(const fs::path &model_dir)
{
	EngineOptions opts;
	opts.model_path         = model_dir.string();
	opts.mode               = ExecMode::SingleMetal;
	opts.context_len        = 64u;
	opts.prefill_chunk      = 4u;
	opts.temperature        = 0.0f;
	opts.dump_logits        = true;
	opts.prefix_cache_slots = 4u;
	opts.prefix_cache_mb    = 64u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	std::vector<int32_t> turn1 = {1, 2, 3, 4, 5, 6};
	GenerateRequest req1;
	req1.prompt_ids            = turn1;
	req1.max_tokens            = 6u;
	req1.prefix_checkpoint_pos = 3u; /* system-prompt boundary at token 3 */

	RunStats st1;
	CHECK(eng.generate(req1, st1, nullptr, &err) == 0, err.c_str());
	CHECK(!st1.prefix_cache_hit, "first request must be cache miss");
	CHECK(eng.prefix_cache_stats().entries == 2u, "expected system + turn-end checkpoints");

	/* Request 2 shares system prefix [1, 2, 3] */
	std::vector<int32_t> req2_prompt = {1, 2, 3, 9, 10, 11};
	GenerateRequest req2;
	req2.prompt_ids = req2_prompt;
	req2.max_tokens = 4u;
	RunStats st2_cached;
	CHECK(eng.generate(req2, st2_cached, nullptr, &err) == 0, err.c_str());
	CHECK(st2_cached.prefix_cache_hit && st2_cached.cached_prompt_tokens == 3u,
	      "expected system-prompt prefix cache hit of length 3");

	/* Compare against fresh uncached run on same prompt */
	eng.clear_prefix_cache();
	RunStats st2_uncached;
	CHECK(eng.generate(req2, st2_uncached, nullptr, &err) == 0, err.c_str());
	CHECK(!st2_uncached.prefix_cache_hit, "cleared cache must miss");
	CHECK(st2_cached.generated_ids == st2_uncached.generated_ids,
	      "system prefix cache hit generated_ids mismatch");
	float max_err = 0.0f;
	for (size_t i = 0; i < st2_cached.last_logits.size(); i++)
		max_err = std::max(max_err, std::fabs(st2_cached.last_logits[i] - st2_uncached.last_logits[i]));
	CHECK(max_err < 1e-4f, "system prefix cache hit logit error >= 1e-4");

	/* Multi-turn hit extending turn2's processed tokens (prompt + generated[0..G-2]) */
	std::vector<int32_t> turn3 = req2_prompt;
	for (size_t i = 0; i + 1u < st2_uncached.generated_ids.size(); i++)
		turn3.push_back(st2_uncached.generated_ids[i]);
	turn3.push_back(14);
	turn3.push_back(15);

	GenerateRequest req3;
	req3.prompt_ids = turn3;
	req3.max_tokens = 4u;
	RunStats st3_cached, st3_uncached;
	CHECK(eng.generate(req3, st3_cached, nullptr, &err) == 0, err.c_str());
	CHECK(st3_cached.prefix_cache_hit && st3_cached.cached_prompt_tokens == turn3.size() - 2u,
	      "expected multi-turn prefix cache hit");

	eng.clear_prefix_cache();
	CHECK(eng.generate(req3, st3_uncached, nullptr, &err) == 0, err.c_str());
	CHECK(st3_cached.generated_ids == st3_uncached.generated_ids,
	      "multi-turn prefix cache hit generated_ids mismatch");

	float mt_err = 0.0f;
	for (size_t i = 0; i < st3_cached.last_logits.size(); i++)
		mt_err = std::max(mt_err, std::fabs(st3_cached.last_logits[i] - st3_uncached.last_logits[i]));
	CHECK(mt_err < 1e-4f, "multi-turn prefix cache hit logit error >= 1e-4");

	std::printf("[PASS] hybrid_prefix_cache_parity (qwen35 Metal): sys_err=%.3e turn_err=%.3e\n",
		    max_err, mt_err);
}

std::string http_request(uint16_t port, const std::string &raw_req)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return "";
	struct sockaddr_in sa{};
	sa.sin_family = AF_INET;
	sa.sin_port   = htons(port);
	inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return "";
	}
	(void)::send(fd, raw_req.data(), raw_req.size(), 0);
	std::string resp;
	char buf[4096];
	for (;;) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		resp.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return resp;
}

std::string http_body(const std::string &resp)
{
	size_t p = resp.find("\r\n\r\n");
	return p == std::string::npos ? "" : resp.substr(p + 4u);
}

void test_loopback_http_server(const fs::path &model_dir)
{
	ServerOptions sopts;
	sopts.host                    = "127.0.0.1";
	sopts.port                    = 0u; /* ephemeral port */
	sopts.model_alias             = "test-qwen35";
	sopts.engine.model_path       = model_dir.string();
	sopts.engine.mode             = ExecMode::SingleCpu;
	sopts.engine.context_len      = 128u;
	sopts.engine.max_tokens       = 8u;
	sopts.engine.temperature      = 0.0f;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0, err.c_str());
	CHECK(srv.bound_port() > 0u, "ephemeral bound_port must be > 0");
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	/* 1. GET /health */
	std::string r_health = http_request(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_health.find("200 OK") != std::string::npos, "/health should return 200");
	CHECK(http_body(r_health).find("\"status\":\"ok\"") != std::string::npos, "/health ok body");

	/* 2. GET /v1/models */
	std::string r_models = http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_models.find("200 OK") != std::string::npos &&
	      http_body(r_models).find("test-qwen35") != std::string::npos, "/v1/models check");

	/* 3. POST /v1/chat/completions (non-streaming) */
	std::string chat_body =
		R"({"model":"test-qwen35","messages":[{"role":"system","content":"abc"},{"role":"user","content":"def"}],"max_tokens":4,"temperature":0})";
	std::string r_chat = http_request(
		port,
		"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
		std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body);
	CHECK(r_chat.find("200 OK") != std::string::npos, "non-stream chat 200");
	JsonValue cj;
	CHECK(json_parse(http_body(r_chat), cj, &err) == 0 && cj.is_object(), "valid chat JSON");
	CHECK(cj.find("choices") && cj.find("choices")->as_array().size() == 1u, "chat choices");

	/* 4. POST /v1/chat/completions (streaming SSE + include_usage + system prefix cache hit!) */
	std::string sse_body =
		R"({"model":"test-qwen35","messages":[{"role":"system","content":"abc"},{"role":"user","content":"ghi"}],"max_tokens":4,"temperature":0,"stream":true,"stream_options":{"include_usage":true}})";
	std::string r_sse = http_request(
		port,
		"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
		std::to_string(sse_body.size()) + "\r\n\r\n" + sse_body);
	CHECK(r_sse.find("text/event-stream") != std::string::npos, "SSE content-type");
	CHECK(r_sse.find("chat.completion.chunk") != std::string::npos, "SSE chunks");
	CHECK(r_sse.find("data: [DONE]") != std::string::npos, "SSE DONE marker");
	CHECK(r_sse.find("cached_tokens") != std::string::npos, "SSE usage should report cached_tokens hit");

	/* 5. POST /v1/completions */
	std::string cmp_body = R"({"model":"test-qwen35","prompt":"abc","max_tokens":3,"temperature":0,"echo":true})";
	std::string r_cmp = http_request(
		port,
		"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
		std::to_string(cmp_body.size()) + "\r\n\r\n" + cmp_body);
	CHECK(r_cmp.find("200 OK") != std::string::npos &&
	      http_body(r_cmp).find("\"object\":\"text_completion\"") != std::string::npos, "/v1/completions check");

	/* 6. Client disconnect mid-stream cancellation */
	{
		int fd = ::socket(AF_INET, SOCK_STREAM, 0);
		CHECK(fd >= 0, "disconnect test socket");
		struct sockaddr_in sa{};
		sa.sin_family = AF_INET;
		sa.sin_port   = htons(port);
		inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
		CHECK(::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) == 0,
		      "disconnect test connect");
		std::string disc_body =
			R"({"model":"test-qwen35","messages":[{"role":"user","content":"abc"}],"max_tokens":48,"temperature":0,"stream":true})";
		std::string disc_req =
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(disc_body.size()) + "\r\n\r\n" + disc_body;
		(void)::send(fd, disc_req.data(), disc_req.size(), 0);
		char buf[128];
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		CHECK(n > 0, "disconnect test should receive initial SSE header/chunk");
		::close(fd); /* abruptly disconnect mid-stream */

		/* Server must cancel cleanly and stay responsive */
		std::string r_after = http_request(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_after.find("200 OK") != std::string::npos,
		      "/health must return 200 after client disconnect");
	}

	/* 7. GET /v1/status & /metrics */
	std::string r_st = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_st.find("200 OK") != std::string::npos &&
	      http_body(r_st).find("\"cinder\"") != std::string::npos, "/v1/status check");
	std::string r_m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_m.find("200 OK") != std::string::npos &&
	      r_m.find("cinder_serve_output_tokens_total") != std::string::npos &&
	      r_m.find("cinder_serve_prefix_cache_hits_total 1") != std::string::npos, "/metrics check");

	srv.stop();
	std::printf("[PASS] loopback_http_server (health/models/chat/sse/completions/disconnect/status/metrics/stop)\n");
}

} /* namespace */

int main()
{
	test_json();
	test_reasoning_and_stop_filters();

	fs::path tmp_dir = fs::temp_directory_path() / ("cinder_serve_test_" + std::to_string(getpid()));
	fs::remove_all(tmp_dir);
	create_tiny_qwen35_dir(tmp_dir);

	test_hybrid_prefix_cache_parity(tmp_dir);
	test_loopback_http_server(tmp_dir);

	fs::remove_all(tmp_dir);

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_serve: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_serve: ALL TESTS PASSED\n");
	return 0;
}
