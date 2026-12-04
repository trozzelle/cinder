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
#include "backend.h"
#include "inkling2_synth.h"
#include "json.h"
#include "model_config.h"
#include "model_store.h"
#include "prefix_cache.h"
#include "quant_format.h"
#include "reasoning_parser.h"
#include "sampling.h"
#include "scheduler.h"
#include "server.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <netinet/in.h>
#include <random>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, std::string(msg).c_str()); \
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

/* GPT-2 byte-level BPE spelling of raw bytes (bytes_to_unicode mapping). */
std::string gpt2_spell(std::string_view s)
{
	auto printable = [](uint32_t x) { return (x >= 33u && x <= 126u) || (x >= 161u && x <= 172u) || x >= 174u; };
	std::string out;
	for (unsigned char b : s) {
		uint32_t cp = b;
		if (!printable(b)) {
			uint32_t n = 0u;
			for (uint32_t x = 0u; x < b; x++)
				n += printable(x) ? 0u : 1u;
			cp = 256u + n;
		}
		if (cp < 0x80u) {
			out.push_back(static_cast<char>(cp));
		} else {
			out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
			out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
		}
	}
	return out;
}

/* Byte-level vocabulary able to spell JSON and tool-call markup (printable ASCII + newline + common pieces). */
const std::vector<std::string> &json_vocab_pieces()
{
	static const std::vector<std::string> pieces = [] {
		std::vector<std::string> p;
		for (int c = 0x20; c < 0x7F; c++)
			p.emplace_back(1, static_cast<char>(c));
		p.emplace_back("\n");
		for (const char *t : {"true", "false", "null", "{\"", "\":", "\",", "\"}", "\": \"", "Paris", "Rome", "city",
				      "unit", "get_weather", "<function=", "</function>", "<parameter=", "</parameter>"})
			p.emplace_back(t);
		return p;
	}();
	return pieces;
}

/* Added tokens follow the pieces: <|im_start|>, <|im_end|>, <think>, </think>, <tool_call>, </tool_call>. */
uint32_t json_vocab_size() { return static_cast<uint32_t>(json_vocab_pieces().size()) + 6u; }

void write_json_tokenizer(const fs::path &dir)
{
	const auto &pieces = json_vocab_pieces();
	JsonValue vocab = JsonValue::make_object();
	for (size_t i = 0; i < pieces.size(); i++)
		vocab[gpt2_spell(pieces[i])] = static_cast<int64_t>(i);
	JsonValue added = JsonValue::make_array();
	int64_t id = static_cast<int64_t>(pieces.size());
	for (auto [s, is_sp] : std::vector<std::pair<const char *, bool>>{
		     {"<|im_start|>", true}, {"<|im_end|>", true}, {"<think>", false},
		     {"</think>", false}, {"<tool_call>", false}, {"</tool_call>", false}}) {
		JsonValue a = JsonValue::make_object();
		a["id"] = id++;
		a["content"] = s;
		a["special"] = is_sp;
		added.push_back(std::move(a));
	}
	JsonValue m = JsonValue::make_object();
	m["type"] = "BPE"; m["vocab"] = std::move(vocab); m["merges"] = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object(); dec["type"] = "ByteLevel";
	JsonValue tj = JsonValue::make_object();
	tj["model"] = std::move(m); tj["added_tokens"] = std::move(added); tj["decoder"] = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));
}

/* Create a tiny deterministic 2-layer Qwen3.5 MLX checkpoint (1 linear + 1 full) */
void create_tiny_qwen35_dir(const fs::path &dir, bool json_vocab = false)
{
	fs::create_directories(dir);
	const uint32_t V = json_vocab ? json_vocab_size() : 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;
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

	if (json_vocab) {
		write_json_tokenizer(dir);
	} else {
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
	}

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

	/* Out-of-range floats, exact +-2^63 boundaries, and unpaired surrogates */
	CHECK(json_parse(R"({"big":1e30,"neg":-1e30,"sub":1e-320,"p63":9223372036854775808.0,"n63":-9223372036854775808.0})", v2, &err) == 0,
	      "huge, boundary, and subnormal floats must parse");
	CHECK(v2.find("big")->as_int(77) == 77, "out-of-range positive float as_int must return default");
	CHECK(v2.find("neg")->as_int(88) == 88, "out-of-range negative float as_int must return default");
	CHECK(v2.find("p63")->as_int(99) == 99, "exact +2^63 float as_int must return default");
	CHECK(v2.find("n63")->as_int(99) == std::numeric_limits<int64_t>::min(),
	      "exact -2^63 float as_int must return INT64_MIN");
	CHECK(std::isfinite(v2.find("sub")->as_double(1.0)), "subnormal float must remain finite");
	CHECK(json_parse(R"("\uD800")", v2, &err) != 0, "unpaired high surrogate must fail");
	CHECK(json_parse(R"("\uDC00")", v2, &err) != 0, "unpaired low surrogate must fail");
	CHECK(json_parse(R"("\uD800a")", v2, &err) != 0, "high surrogate without low surrogate must fail");
	std::printf("[PASS] json_parser_and_serializer\n");
}

bool is_valid_utf8(std::string_view s)
{
	size_t i = 0;
	while (i < s.size()) {
		unsigned char c = static_cast<unsigned char>(s[i]);
		if (c < 0x80u) {
			i++;
		} else if ((c & 0xE0u) == 0xC0u) {
			if (i + 1 >= s.size() || (static_cast<unsigned char>(s[i + 1]) & 0xC0u) != 0x80u)
				return false;
			i += 2;
		} else if ((c & 0xF0u) == 0xE0u) {
			if (i + 2 >= s.size() ||
			    (static_cast<unsigned char>(s[i + 1]) & 0xC0u) != 0x80u ||
			    (static_cast<unsigned char>(s[i + 2]) & 0xC0u) != 0x80u)
				return false;
			i += 3;
		} else if ((c & 0xF8u) == 0xF0u) {
			if (i + 3 >= s.size() ||
			    (static_cast<unsigned char>(s[i + 1]) & 0xC0u) != 0x80u ||
			    (static_cast<unsigned char>(s[i + 2]) & 0xC0u) != 0x80u ||
			    (static_cast<unsigned char>(s[i + 3]) & 0xC0u) != 0x80u)
				return false;
			i += 4;
		} else {
			return false;
		}
	}
	return true;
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

	/* Multibyte UTF-8 safety: 1-byte feeding must never split UTF-8 codepoints across chunks */
	StopSequenceFilter sf_u8({"STOP_LONG_SEQ"});
	std::string u8_in = "Hi \xF0\x9F\x98\x80 ok \xE4\xB8\xAD STOP_LONG_SEQ tail";
	std::string u8_out;
	for (char ch : u8_in) {
		std::string piece = sf_u8.feed(std::string_view(&ch, 1));
		CHECK(is_valid_utf8(piece), "StopSequenceFilter emitted split UTF-8 chunk");
		u8_out.append(piece);
	}
	CHECK(sf_u8.stopped() && u8_out == "Hi \xF0\x9F\x98\x80 ok \xE4\xB8\xAD ",
	      "UTF-8 StopSequenceFilter output mismatch");

	/* Utf8StreamBuffer without stop sequences: 1-byte and 2-byte split CJK/emoji */
	Utf8StreamBuffer u8_buf;
	std::string u8_stream_in = "A\xE4\xBA\xBA\xF0\x9F\x98\x80Z";
	std::string u8_stream_out;
	for (size_t i = 0; i < u8_stream_in.size(); i++) {
		std::string piece = u8_buf.feed(std::string_view(&u8_stream_in[i], 1));
		CHECK(is_valid_utf8(piece), "Utf8StreamBuffer emitted split UTF-8 chunk");
		u8_stream_out.append(piece);
	}
	u8_stream_out.append(u8_buf.finish());
	CHECK(u8_stream_out == u8_stream_in, "Utf8StreamBuffer reassembled text mismatch");
	std::printf("[PASS] reasoning_parser_and_stop_filter\n");
}

void test_hybrid_prefix_cache_parity(const fs::path &model_dir, bool cpu_only)
{
	EngineOptions opts;
	opts.model_path         = model_dir.string();
	opts.mode               = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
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

	std::printf("[PASS] hybrid_prefix_cache_parity (qwen35 %s): sys_err=%.3e turn_err=%.3e\n",
		    cpu_only ? "CPU" : "Metal", max_err, mt_err);
}

/* Create a tiny pure-attention Qwen3 dir (for partial-prefix & EOS+stop tests) */
void create_tiny_qwen3_dir(const fs::path &dir, bool force_eos_on_second_step = false, bool json_vocab = false)
{
	fs::create_directories(dir);
	const uint32_t V = json_vocab ? json_vocab_size() : 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;
	std::mt19937 rng(555u);
	std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
	auto rvec = [&](size_t n) {
		std::vector<float> r(n);
		for (float &x : r) x = dist(rng);
		return r;
	};

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"]          = "qwen3";
	cfg["vocab_size"]          = static_cast<int64_t>(V);
	cfg["num_hidden_layers"]   = 2;
	cfg["hidden_size"]         = static_cast<int64_t>(D);
	cfg["intermediate_size"]   = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"]            = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"]        = 1e-6;
	cfg["rope_theta"]          = 10000.0;
	cfg["tie_word_embeddings"] = false;
	write_text(dir / "config.json", json_stringify(cfg));

	if (json_vocab) {
		write_json_tokenizer(dir);
	} else {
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
	m["type"] = "BPE"; m["vocab"] = std::move(vocab); m["merges"] = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object(); dec["type"] = "ByteLevel";
	JsonValue tj = JsonValue::make_object();
	tj["model"] = std::move(m); tj["added_tokens"] = std::move(added); tj["decoder"] = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));
	}

	std::vector<SfT> ts;
	std::vector<float> emb = rvec(V * D);
	std::vector<float> head = rvec(V * D);
	if (force_eos_on_second_step) {
		/* Token 0 ("a") has positive dim 0; token 1 ("b") has negative dim 0.
		 * Head row 1 ("b") reads +dim0, head row V-3 ("<|im_end|>") reads -dim0.
		 * With zero layer weights (identity residual), prompt [0] emits "b" then "<|im_end|>"! */
		std::fill(emb.begin(), emb.end(), 0.0f);
		std::fill(head.begin(), head.end(), 0.0f);
		emb[0u * D + 0u] =  2.0f;
		emb[1u * D + 0u] = -2.0f;
		head[1u * D + 0u]       =  5.0f;
		head[(V - 3u) * D + 0u] = -5.0f;
	}
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, emb);
	add_bf16(ts, "lm_head.weight", {V, D}, head);
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));

	for (uint32_t l = 0; l < 2u; l++) {
		std::string pl = "model.layers." + std::to_string(l) + ".";
		auto wvec = [&](size_t n) { return force_eos_on_second_step ? std::vector<float>(n, 0.0f) : rvec(n); };
		add_bf16(ts, pl + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, pl + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, pl + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, pl + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, pl + "self_attn.q_proj.weight", {NH * HD, D}, wvec(NH * HD * D));
		add_bf16(ts, pl + "self_attn.k_proj.weight", {NKV * HD, D}, wvec(NKV * HD * D));
		add_bf16(ts, pl + "self_attn.v_proj.weight", {NKV * HD, D}, wvec(NKV * HD * D));
		add_bf16(ts, pl + "self_attn.o_proj.weight", {D, NH * HD}, wvec(D * NH * HD));
		add_bf16(ts, pl + "mlp.gate_proj.weight", {FF, D}, wvec(FF * D));
		add_bf16(ts, pl + "mlp.up_proj.weight", {FF, D}, wvec(FF * D));
		add_bf16(ts, pl + "mlp.down_proj.weight", {D, FF}, wvec(D * FF));
	}
	write_sf(dir / "model.safetensors", ts);
}

/* Create a tiny Qwen3.5 + embedded Native MTP block directory */
void create_tiny_qwen35_mtp_dir(const fs::path &dir, bool json_vocab = false)
{
	create_tiny_qwen35_dir(dir, json_vocab);
	/* Rewrite config.json with mtp_num_hidden_layers = 1 and append mtp.* tensors */
	const uint32_t V = json_vocab ? json_vocab_size() : 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD;
	const uint32_t SINN = SVH * SVD;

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
	cfg["mtp_num_hidden_layers"]   = 1;
	write_text(dir / "config.json", json_stringify(cfg));

	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, rvec(V * D));
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 0.0f));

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

	/* Embedded MTP nextn block (mapped to blk.2.*) */
	add_bf16(ts, "mtp.pre_fc_norm_embedding.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, "mtp.pre_fc_norm_hidden.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, "mtp.fc.weight", {D, 2u * D}, rvec(D * 2u * D));
	add_bf16(ts, "mtp.norm.weight", {D}, std::vector<float>(D, 0.0f));
	std::string pm = "mtp.layers.0.";
	add_bf16(ts, pm + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, pm + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f));
	add_bf16(ts, pm + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
	add_bf16(ts, pm + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f));
	add_bf16(ts, pm + "self_attn.q_proj.weight", {2u * NH * HD, D}, rvec(2u * NH * HD * D));
	add_bf16(ts, pm + "self_attn.k_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
	add_bf16(ts, pm + "self_attn.v_proj.weight", {NKV * HD, D}, rvec(NKV * HD * D));
	add_bf16(ts, pm + "self_attn.o_proj.weight", {D, NH * HD}, rvec(D * NH * HD));
	add_bf16(ts, pm + "mlp.gate_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, pm + "mlp.up_proj.weight", {FF, D}, rvec(FF * D));
	add_bf16(ts, pm + "mlp.down_proj.weight", {D, FF}, rvec(D * FF));

	write_sf(dir / "model.safetensors", ts);
}

void test_stop_filter_with_eos(const fs::path &tmp_root)
{
	fs::path dir = tmp_root / "q3_eos";
	create_tiny_qwen3_dir(dir, true);

	EngineOptions opts;
	opts.model_path         = dir.string();
	opts.mode               = ExecMode::SingleCpu;
	opts.context_len        = 32u;
	opts.temperature        = 0.0f;
	opts.prefix_cache_slots = 0u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());

	/* Model emits token 1 ("b") then EOS token 45 ("<|im_end|>").
	 * Use stop_strings = {"bx"} so "b" is held back when EOS arrives!
	 * Without the fix, "b" was dropped and EOS tail ("<|im_end|>") leaked. */
	GenerateRequest req;
	req.prompt_ids   = {0};
	req.max_tokens   = 8u;
	req.stop_strings = {"bx"};

	std::string emitted;
	RunStats st;
	int rc = eng.generate(req, st, [&](int32_t tok_id, const std::string &piece) {
		if (tok_id >= 0 && eng.tokenizer().is_eos(tok_id))
			return;
		emitted.append(piece);
	}, &err);
	CHECK(rc == 0, err.c_str());
	CHECK(!st.stopped_by_sequence, "should stop on EOS, not stop sequence");
	CHECK(emitted == "b", "held-back valid token must flush without dropping or leaking EOS");
	std::printf("[PASS] stop_filter_with_eos (emitted='%s')\n", emitted.c_str());
}

void test_prefix_cache_extended(const fs::path &tmp_root, const fs::path &q35_dir, bool cpu_only)
{
	/* 1. PrefixCache LRU slot & byte eviction + record_hit/record_miss */
	{
		PrefixCache pc(2u, 256u);
		StateSnapshot s1; s1.seq_len = 2u; s1.payload.assign(64u, 1u);
		StateSnapshot s2; s2.seq_len = 2u; s2.payload.assign(64u, 2u);
		StateSnapshot s3; s3.seq_len = 2u; s3.payload.assign(64u, 3u);
		pc.insert({1, 2}, s1, StateSnapshot{});
		pc.insert({3, 4}, s2, StateSnapshot{});
		uint32_t mlen = 0u;
		std::shared_ptr<const PrefixCacheEntry> e = pc.find_best_match({1, 2, 9}, true, mlen);
		CHECK(e != nullptr && mlen == 2u, "LRU hit on {1,2}");
		/* Before record_hit, hits must still be 0 */
		CHECK(pc.stats().hits == 0u, "find_best_match must not prematurely increment hits");
		pc.record_hit(e, mlen); /* bumps {1,2} MRU */
		CHECK(pc.stats().hits == 1u && pc.stats().saved_tokens == 2u, "record_hit updates counters");
		/* Inserting {5,6} must evict LRU {3,4}, preserving {1,2} */
		pc.insert({5, 6}, s3, StateSnapshot{});
		CHECK(pc.stats().entries == 2u, "slot cap must evict to 2 entries");
		CHECK(pc.find_best_match({3, 4, 9}, true, mlen) == nullptr, "LRU entry {3,4} must be evicted");
		CHECK(pc.find_best_match({1, 2, 9}, true, mlen) != nullptr, "MRU entry {1,2} must remain");
		/* Clearing cache while caller holds shared_ptr must keep entry alive & intact */
		pc.clear();
		CHECK(pc.stats().entries == 0u && e->tokens == std::vector<int32_t>({1, 2}) &&
		      e->primary_snap.payload.size() == 64u,
		      "returned shared_ptr must stay valid across clear()");
	}

	/* 2. Pure-attention Qwen3 partial prefix matching + parity */
	{
		fs::path q3_dir = tmp_root / "q3_partial";
		create_tiny_qwen3_dir(q3_dir, false);

		EngineOptions opts;
		opts.model_path         = q3_dir.string();
		opts.mode               = ExecMode::SingleCpu;
		opts.context_len        = 64u;
		opts.prefill_chunk      = 4u;
		opts.temperature        = 0.0f;
		opts.dump_logits        = true;
		opts.prefix_cache_slots = 4u;
		opts.prefix_cache_mb    = 64u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		GenerateRequest r1;
		r1.prompt_ids = {1, 2, 3, 4, 5, 6, 7, 8};
		r1.max_tokens = 2u;
		RunStats s1;
		CHECK(eng.generate(r1, s1, nullptr, &err) == 0, err.c_str());

		/* Prompt shares first 5 tokens with cached 9-token snapshot -> partial match len=5 */
		GenerateRequest r2;
		r2.prompt_ids = {1, 2, 3, 4, 5, 20, 21};
		r2.max_tokens = 4u;
		RunStats s2_hit, s2_cold;
		CHECK(eng.generate(r2, s2_hit, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.prefix_cache_hit && s2_hit.cached_prompt_tokens == 5u,
		      "pure-attention model should partial-match 5 tokens");
		eng.clear_prefix_cache();
		CHECK(eng.generate(r2, s2_cold, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.generated_ids == s2_cold.generated_ids, "partial-prefix generated_ids mismatch");
		float perr = 0.0f;
		for (size_t i = 0; i < s2_hit.last_logits.size(); i++)
			perr = std::max(perr, std::fabs(s2_hit.last_logits[i] - s2_cold.last_logits[i]));
		CHECK(perr < 1e-5f, "partial-prefix logit error >= 1e-5");
	}

	/* 3. LayerSplit PrefixCache parity */
	{
		EngineOptions opts;
		opts.model_path         = q35_dir.string();
		opts.mode               = ExecMode::LayerSplit;
		opts.split_layer        = 1u;
		opts.first_gpu          = GpuChoice::Cpu;
		opts.second_gpu         = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		opts.wire_f32           = true;
		opts.context_len        = 64u;
		opts.prefill_chunk      = 4u;
		opts.temperature        = 0.0f;
		opts.dump_logits        = true;
		opts.prefix_cache_slots = 4u;
		opts.prefix_cache_mb    = 64u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		GenerateRequest r1;
		r1.prompt_ids = {1, 2, 3, 4, 5, 6};
		r1.max_tokens = 4u;
		r1.prefix_checkpoint_pos = 3u;
		RunStats s1;
		CHECK(eng.generate(r1, s1, nullptr, &err) == 0, err.c_str());

		GenerateRequest r2;
		r2.prompt_ids = {1, 2, 3, 9, 10, 11};
		r2.max_tokens = 4u;
		RunStats s2_hit, s2_cold;
		CHECK(eng.generate(r2, s2_hit, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.prefix_cache_hit && s2_hit.cached_prompt_tokens == 3u, "LayerSplit cache hit");
		eng.clear_prefix_cache();
		CHECK(eng.generate(r2, s2_cold, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.generated_ids == s2_cold.generated_ids, "LayerSplit cached generated_ids mismatch");
		float lerr = 0.0f;
		for (size_t i = 0; i < s2_hit.last_logits.size(); i++)
			lerr = std::max(lerr, std::fabs(s2_hit.last_logits[i] - s2_cold.last_logits[i]));
		CHECK(lerr < 1e-4f, "LayerSplit cached logit error >= 1e-4");
	}

	/* 4. Native MTP Speculative PrefixCache bit-exact parity (both prefill ckpt & turn-end ckpt!) */
	{
		fs::path mtp_dir = tmp_root / "q35_mtp";
		create_tiny_qwen35_mtp_dir(mtp_dir);

		EngineOptions opts;
		opts.model_path         = mtp_dir.string();
		opts.mode               = ExecMode::Speculative;
		opts.draft_mode         = DraftMode::Mtp;
		opts.target_gpu         = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		opts.draft_gpu          = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		opts.draft_tokens       = 2u;
		opts.wire_f32           = true;
		opts.context_len        = 64u;
		opts.prefill_chunk      = 4u;
		opts.temperature        = 0.0f;
		opts.dump_logits        = true;
		opts.prefix_cache_slots = 4u;
		opts.prefix_cache_mb    = 64u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		/* Turn 1 creates system checkpoint at pos=3 AND turn-end checkpoint */
		GenerateRequest r1;
		r1.prompt_ids            = {1, 2, 3, 4, 5, 6};
		r1.max_tokens            = 5u;
		r1.prefix_checkpoint_pos = 3u;
		RunStats s1;
		CHECK(eng.generate(r1, s1, nullptr, &err) == 0, err.c_str());
		CHECK(eng.prefix_cache_stats().entries == 2u, "MTP should store sys + turn-end checkpoints");

		/* Turn 2a: system-prefix hit at pos=3 */
		GenerateRequest r2;
		r2.prompt_ids = {1, 2, 3, 9, 10, 11};
		r2.max_tokens = 5u;
		RunStats s2_hit, s2_cold;
		CHECK(eng.generate(r2, s2_hit, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.prefix_cache_hit && s2_hit.cached_prompt_tokens == 3u, "MTP sys cache hit");

		/* Turn 2b: extend turn 2a's end-of-turn checkpoint (proves turn-end MTP KV + boundary h!) */
		std::vector<int32_t> turn3 = r2.prompt_ids;
		for (size_t i = 0; i + 1u < s2_hit.generated_ids.size(); i++)
			turn3.push_back(s2_hit.generated_ids[i]);
		turn3.push_back(14);
		turn3.push_back(15);
		GenerateRequest r3;
		r3.prompt_ids = turn3;
		r3.max_tokens = 5u;
		RunStats s3_hit, s3_cold;
		CHECK(eng.generate(r3, s3_hit, nullptr, &err) == 0, err.c_str());
		CHECK(s3_hit.prefix_cache_hit && s3_hit.cached_prompt_tokens == turn3.size() - 2u,
		      "MTP turn-end cache hit");

		/* Compare both against cold runs (including draft/accept counts, proving MTP KV matched!) */
		eng.clear_prefix_cache();
		CHECK(eng.generate(r2, s2_cold, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.generated_ids == s2_cold.generated_ids &&
		      s2_hit.spec_drafted == s2_cold.spec_drafted &&
		      s2_hit.spec_accepted == s2_cold.spec_accepted,
		      "MTP sys-checkpoint cached vs cold mismatch");

		eng.clear_prefix_cache();
		CHECK(eng.generate(r3, s3_cold, nullptr, &err) == 0, err.c_str());
		CHECK(s3_hit.generated_ids == s3_cold.generated_ids &&
		      s3_hit.spec_drafted == s3_cold.spec_drafted &&
		      s3_hit.spec_accepted == s3_cold.spec_accepted,
		      "MTP turn-end-checkpoint cached vs cold mismatch");
	}

	/* 5. StateSnapshot error hardening (oversized restore_seq_len & partial recurrent restore) */
	{
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(q35_dir.string(), store, &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load");
		CHECK(cpu->alloc_state(32u) == 0, "cpu alloc");
		std::vector<int32_t> toks = {1, 2, 3, 4};
		CHECK(cpu->embed_tokens(toks.data(), 4u) == 0 && cpu->run_layer_range(0u, cfg.n_layers, 0u, 4u) == 0, "run");
		StateSnapshot snap;
		CHECK(cpu->capture_state_snapshot(4u, 0u, snap) == 0, "capture");
		CHECK(cpu->restore_state_snapshot(snap, 6u) == -EINVAL, "restore_seq_len > hdr.seq_len must fail");
		CHECK(cpu->restore_state_snapshot(snap, 2u) == -EINVAL, "partial restore on recurrent model must fail");
		CHECK(cpu->restore_state_snapshot(snap, 4u) == 0, "exact restore on recurrent model must succeed");
	}

	std::printf("[PASS] prefix_cache_extended (LRU/partial-attn/LayerSplit/NativeMTP/error-hardening)\n");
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

	/* 6. Client disconnect mid-stream cancellation (verify worker actually stops early) */
	{
		auto parse_metric_u64 = [&](const char *metric_name) -> uint64_t {
			std::string m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
			std::string key = std::string("\n") + metric_name + " ";
			size_t p = m.find(key);
			if (p == std::string::npos)
				return 0u;
			return std::strtoull(m.c_str() + p + key.size(), nullptr, 10);
		};
		const uint64_t before_toks = parse_metric_u64("cinder_serve_output_tokens_total");

		int fd = ::socket(AF_INET, SOCK_STREAM, 0);
		CHECK(fd >= 0, "disconnect test socket");
		struct sockaddr_in sa{};
		sa.sin_family = AF_INET;
		sa.sin_port   = htons(port);
		inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
		CHECK(::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) == 0,
		      "disconnect test connect");
		std::string disc_body =
			R"({"model":"test-qwen35","messages":[{"role":"user","content":"abc"}],"max_tokens":96,"temperature":0,"stream":true})";
		std::string disc_req =
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(disc_body.size()) + "\r\n\r\n" + disc_body;
		(void)::send(fd, disc_req.data(), disc_req.size(), 0);
		char buf[128];
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		CHECK(n > 0, "disconnect test should receive initial SSE header/chunk");
		::close(fd); /* abruptly disconnect mid-stream */

		/* Wait for worker to finish cancelling and return active_requests to 0 */
		for (int w = 0; w < 100; w++) {
			if (parse_metric_u64("cinder_serve_active_requests") == 0u &&
			    parse_metric_u64("cinder_serve_output_tokens_total") > before_toks)
				break;
			usleep(10000);
		}
		const uint64_t after_toks = parse_metric_u64("cinder_serve_output_tokens_total");
		CHECK(parse_metric_u64("cinder_serve_active_requests") == 0u,
		      "active_requests must return to 0 after disconnect");
		CHECK(after_toks - before_toks < 96u,
		      "worker should cancel mid-stream instead of generating all 96 tokens");
	}

	/* 7. Transfer-Encoding: chunked (incl. extensions & trailers) & Expect: 100-continue */
	{
		std::string body =
			R"({"model":"test-qwen35","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"temperature":0})";
		std::string p1 = body.substr(0, 20);
		std::string p2 = body.substr(20);
		char h1[64], h2[64];
		std::snprintf(h1, sizeof(h1), "%zx;ext=foo\r\n", p1.size());
		std::snprintf(h2, sizeof(h2), "%zx;bar=1\r\n", p2.size());
		std::string chunked_req =
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			"Content-Type: application/json\r\n"
			"Transfer-Encoding: chunked\r\n\r\n" +
			std::string(h1) + p1 + "\r\n" +
			std::string(h2) + p2 + "\r\n0;last=true\r\nX-Trailer: ok\r\n\r\n";
		std::string r_chk = http_request(port, chunked_req);
		CHECK(r_chk.find("200 OK") != std::string::npos, "chunked POST with extensions/trailers must return 200 OK");

		std::string exp_req =
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			"Content-Type: application/json\r\n"
			"Expect: 100-continue\r\n"
			"Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
		std::string r_exp = http_request(port, exp_req);
		CHECK(r_exp.find("100 Continue") != std::string::npos &&
		      r_exp.find("200 OK") != std::string::npos, "Expect: 100-continue must succeed");
	}

	/* 8. Negative HTTP framing & RFC 9112 status codes (400 / 404 / 405 / 413) */
	{
		std::string r400_dup = http_request(port,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}");
		CHECK(r400_dup.find("400 Bad Request") != std::string::npos, "duplicate Content-Length -> 400");

		std::string r400_neg = http_request(port,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			"Content-Length: -1\r\n\r\n");
		CHECK(r400_neg.find("400 Bad Request") != std::string::npos, "negative Content-Length -> 400");

		std::string r400_plus = http_request(port,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			"Content-Length: +2\r\n\r\n{}");
		CHECK(r400_plus.find("400 Bad Request") != std::string::npos, "signed Content-Length -> 400");

		std::string r400_both = http_request(port,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			"Content-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
		CHECK(r400_both.find("400 Bad Request") != std::string::npos, "TE+CL smuggling -> 400");

		std::string r400_dupte = http_request(port,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			"Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
		CHECK(r400_dupte.find("400 Bad Request") != std::string::npos, "duplicate Transfer-Encoding -> 400");

		std::string r400_ws = http_request(port,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			"Content-Length : 2\r\n\r\n{}");
		CHECK(r400_ws.find("400 Bad Request") != std::string::npos, "whitespace before ':' -> 400");

		std::string r400_nocolon = http_request(port,
			"GET /health HTTP/1.1\r\nHost: localhost\r\nMalformedHeader\r\n\r\n");
		CHECK(r400_nocolon.find("400 Bad Request") != std::string::npos, "missing ':' -> 400");

		std::string r400_barelf = http_request(port,
			"GET /health HTTP/1.1\r\nHost: localhost\nX-Foo: bar\r\n\r\n");
		CHECK(r400_barelf.find("400 Bad Request") != std::string::npos, "bare LF in headers -> 400");

		std::string r400_badcrlf = http_request(port,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			"Transfer-Encoding: chunked\r\n\r\n2\r\n{}XX0\r\n\r\n");
		CHECK(r400_badcrlf.find("400 Bad Request") != std::string::npos, "malformed chunk CRLF -> 400");

		std::string r405 = http_request(port, "GET /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r405.find("405 Method Not Allowed") != std::string::npos, "wrong method -> 405");

		std::string r404 = http_request(port, "GET /v1/nonexistent HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r404.find("404 Not Found") != std::string::npos, "unknown route -> 404");

		std::string big_hdr(70000u, 'a');
		std::string r413 = http_request(port, "GET /health HTTP/1.1\r\nX-Pad: " + big_hdr + "\r\n\r\n");
		CHECK(r413.find("413 Payload Too Large") != std::string::npos, "oversized header -> 413");
	}

	/* 8b. /v1/completions stream=true, echo=true, max_tokens=0 must still echo prompt cleanly */
	{
		std::string e0_body =
			R"({"model":"test-qwen35","prompt":"abc","max_tokens":0,"temperature":0,"stream":true,"echo":true})";
		std::string r_e0 = http_request(port,
			"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(e0_body.size()) + "\r\n\r\n" + e0_body);
		CHECK(r_e0.rfind("HTTP/1.1 200 OK", 0) == 0 &&
		      r_e0.find("\"text\":\"abc\"") != std::string::npos &&
		      r_e0.find("data: [DONE]") != std::string::npos,
		      "stream+echo with max_tokens=0 must emit echoed prompt and [DONE]");
	}

	/* 9. GET /v1/status & /metrics + concurrent stats polling while generating */
	{
		std::atomic<bool> stop_poll{false};
		std::thread poller([&]() {
			while (!stop_poll.load(std::memory_order_relaxed)) {
				(void)http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
				(void)http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
			}
		});
		for (int k = 0; k < 3; k++) {
			std::string b =
				R"({"model":"test-qwen35","messages":[{"role":"system","content":"abc"},{"role":"user","content":"def"}],"max_tokens":4,"temperature":0})";
			std::string resp = http_request(port,
				"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
				std::to_string(b.size()) + "\r\n\r\n" + b);
			CHECK(resp.find("200 OK") != std::string::npos, "concurrent chat 200");
		}
		stop_poll.store(true, std::memory_order_relaxed);
		poller.join();
	}

	std::string r_st = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_st.find("200 OK") != std::string::npos &&
	      http_body(r_st).find("\"cinder\"") != std::string::npos &&
	      http_body(r_st).find("\"kv_pool\"") != std::string::npos, "/v1/status check");
	std::string r_m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_m.find("200 OK") != std::string::npos &&
	      r_m.find("cinder_serve_output_tokens_total") != std::string::npos &&
	      r_m.find("cinder_serve_prefix_cache_hits_total") != std::string::npos &&
	      r_m.find("cinder_serve_kv_blocks_total") != std::string::npos &&
	      r_m.find("cinder_serve_kv_blocks_used") != std::string::npos &&
	      r_m.find("cinder_serve_kv_blocks_warm") != std::string::npos &&
	      r_m.find("cinder_serve_kv_shared_hits_total") != std::string::npos &&
	      r_m.find("cinder_serve_kv_preemptions_total") != std::string::npos, "/metrics check");

	/* 10. Clean fast stop() even while an idle client socket is still open */
	int idle_fd = ::socket(AF_INET, SOCK_STREAM, 0);
	CHECK(idle_fd >= 0, "idle socket");
	struct sockaddr_in sa_idle{};
	sa_idle.sin_family = AF_INET;
	sa_idle.sin_port   = htons(port);
	inet_pton(AF_INET, "127.0.0.1", &sa_idle.sin_addr);
	CHECK(::connect(idle_fd, reinterpret_cast<struct sockaddr *>(&sa_idle), sizeof(sa_idle)) == 0,
	      "idle connect");
	/* Send partial HTTP request so handler thread is blocked in recv() */
	(void)::send(idle_fd, "GET /health", 11, 0);
	usleep(20000);

	auto t_stop0 = std::chrono::steady_clock::now();
	srv.stop();
	auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
		std::chrono::steady_clock::now() - t_stop0).count();
	::close(idle_fd);
	CHECK(stop_ms < 2000, "srv.stop() hung on idle client socket");

	/* 11. /v1/completions stream+echo under queue-full 503 must NOT emit 200 OK SSE headers */
	{
		ServerOptions qopts = sopts;
		qopts.max_queue = 1u;
		qopts.engine.context_len = 256u;
		CinderServer qsrv;
		CHECK(qsrv.start(qopts, &err) == 0 && qsrv.wait_ready(15000u, &err) == 0, "q-full server");
		const uint16_t qport = qsrv.bound_port();

		std::string slow_body =
			R"({"model":"test-qwen35","prompt":"abc","max_tokens":180,"temperature":0,"stream":true,"echo":true})";
		std::string req_str =
			"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(slow_body.size()) + "\r\n\r\n" + slow_body;

		constexpr size_t kN = 8u;
		std::vector<std::string> resps(kN);
		std::vector<std::thread> ths;
		std::atomic<size_t> ready_cnt{0u};
		std::atomic<bool> go{false};
		for (size_t i = 0; i < kN; i++) {
			ths.emplace_back([&, i]() {
				int fd = ::socket(AF_INET, SOCK_STREAM, 0);
				if (fd < 0)
					return;
				struct sockaddr_in sa{};
				sa.sin_family = AF_INET;
				sa.sin_port   = htons(qport);
				inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
				if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
					::close(fd);
					return;
				}
				ready_cnt.fetch_add(1u, std::memory_order_release);
				while (!go.load(std::memory_order_acquire))
					usleep(100);
				(void)::send(fd, req_str.data(), req_str.size(), 0);
				char buf[4096];
				for (;;) {
					ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
					if (n <= 0)
						break;
					resps[i].append(buf, static_cast<size_t>(n));
				}
				::close(fd);
			});
		}
		while (ready_cnt.load(std::memory_order_acquire) < kN)
			usleep(500);
		go.store(true, std::memory_order_release);
		for (auto &t : ths) t.join();

		size_t saw_503 = 0u, saw_200 = 0u;
		for (const auto &r : resps) {
			if (r.find("503 Service Unavailable") != std::string::npos) {
				saw_503++;
				CHECK(r.rfind("HTTP/1.1 503", 0) == 0,
				      "503 under stream+echo must not prepend 200 OK SSE headers");
			} else {
				saw_200++;
				CHECK(r.rfind("HTTP/1.1 200 OK", 0) == 0 &&
				      r.find("\"text\":\"abc\"") != std::string::npos &&
				      r.find("data: [DONE]") != std::string::npos,
				      "admitted stream+echo completion must be valid SSE with echoed prompt");
			}
		}
		CHECK(saw_503 > 0u, "Test #11 must actually observe >= 1 queue-full 503 response");
		CHECK(saw_200 > 0u, "Test #11 must actually admit >= 1 streaming response");
		qsrv.stop();
	}

	/* 12. Concurrent stop() vs wait_ready(0) during loading (must never deadlock or leave is_ready()) */
	for (int iter = 0; iter < 16; iter++) {
		CinderServer csrv;
		CHECK(csrv.start(sopts, &err) == 0, "concurrent stop/wait start");
		std::atomic<bool> waiter_done{false};
		std::thread waiter([&]() {
			(void)csrv.wait_ready(0u, nullptr);
			waiter_done.store(true, std::memory_order_release);
		});
		if (iter % 2 == 1)
			usleep(1000);
		csrv.stop();
		waiter.join();
		CHECK(waiter_done.load(std::memory_order_acquire), "wait_ready(0) must wake on stop()");
		CHECK(!csrv.is_ready(), "stopped server must never report is_ready() == true");
	}

	std::printf("[PASS] loopback_http_server (health/models/chat/sse/chunked/100-continue/errors/queue503/races/fast-stop)\n");
}

/*
 * Multi-token split UTF-8 streaming test over /v1/chat/completions AND
 * /v1/completions with NO stop sequences:
 *   Token 1 decodes to "\xE4\xBA" (first 2 bytes of U+4EBA '人')
 *   Token 2 decodes to "\xBA"     (final byte of U+4EBA '人')
 *   Token 3 is "<|im_end|>" (EOS)
 * Every emitted SSE JSON chunk must contain valid UTF-8, and the concatenated
 * output must equal "\xE4\xBA\xBA".
 */
void test_utf8_streaming_no_stop(const fs::path &tmp_root)
{
	fs::path dir = tmp_root / "q3_split_utf8";
	fs::create_directories(dir);
	const uint32_t V = 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"]          = "qwen3";
	cfg["vocab_size"]          = static_cast<int64_t>(V);
	cfg["num_hidden_layers"]   = 1;
	cfg["hidden_size"]         = static_cast<int64_t>(D);
	cfg["intermediate_size"]   = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"]            = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"]        = 1e-6;
	cfg["rope_theta"]          = 10000.0;
	cfg["tie_word_embeddings"] = false;
	write_text(dir / "config.json", json_stringify(cfg));

	/* ByteLevel GPT-2 tokens: U+00E4 = 0xE4 ("\xC3\xA4"), U+00BA = 0xBA ("\xC2\xBA"). */
	JsonValue vocab = JsonValue::make_object();
	vocab["a"] = 0;
	vocab["\xC3\xA4\xC2\xBA"] = 1; /* decodes to raw bytes "\xE4\xBA" (incomplete 3-byte UTF-8) */
	vocab["\xC2\xBA"]         = 2; /* decodes to raw byte  "\xBA"     (completes U+4EBA) */
	for (uint32_t i = 3u; i < V - 4u; i++)
		vocab["w" + std::to_string(i)] = static_cast<int64_t>(i);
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
	m["type"] = "BPE"; m["vocab"] = std::move(vocab); m["merges"] = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object(); dec["type"] = "ByteLevel";
	JsonValue tj = JsonValue::make_object();
	tj["model"] = std::move(m); tj["added_tokens"] = std::move(added); tj["decoder"] = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));

	/* Deterministic 3-state identity residual transition:
	 *   any prompt token (dim 0 = +2) -> token 1 (dim 1 = +2) -> token 2 (dim 2 = +2) -> EOS (V-3) */
	std::vector<float> emb(V * D, 0.0f);
	std::vector<float> head(V * D, 0.0f);
	for (uint32_t t = 0; t < V; t++)
		emb[t * D + 0u] = 2.0f;
	emb[1u * D + 0u] = 0.0f; emb[1u * D + 1u] = 2.0f;
	emb[2u * D + 0u] = 0.0f; emb[2u * D + 2u] = 2.0f;
	head[1u * D + 0u]       = 5.0f;
	head[2u * D + 1u]       = 5.0f;
	head[(V - 3u) * D + 2u] = 5.0f;

	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, emb);
	add_bf16(ts, "lm_head.weight", {V, D}, head);
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	std::string p0 = "model.layers.0.";
	add_bf16(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_bf16(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_bf16(ts, p0 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	add_bf16(ts, p0 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	add_bf16(ts, p0 + "self_attn.q_proj.weight", {NH * HD, D}, std::vector<float>(NH * HD * D, 0.0f));
	add_bf16(ts, p0 + "self_attn.k_proj.weight", {NKV * HD, D}, std::vector<float>(NKV * HD * D, 0.0f));
	add_bf16(ts, p0 + "self_attn.v_proj.weight", {NKV * HD, D}, std::vector<float>(NKV * HD * D, 0.0f));
	add_bf16(ts, p0 + "self_attn.o_proj.weight", {D, NH * HD}, std::vector<float>(D * NH * HD, 0.0f));
	add_bf16(ts, p0 + "mlp.gate_proj.weight", {FF, D}, std::vector<float>(FF * D, 0.0f));
	add_bf16(ts, p0 + "mlp.up_proj.weight", {FF, D}, std::vector<float>(FF * D, 0.0f));
	add_bf16(ts, p0 + "mlp.down_proj.weight", {D, FF}, std::vector<float>(D * FF, 0.0f));
	write_sf(dir / "model.safetensors", ts);

	ServerOptions sopts;
	sopts.host                    = "127.0.0.1";
	sopts.port                    = 0u;
	sopts.model_alias             = "utf8-qwen3";
	sopts.reasoning_format        = ReasoningFormat::None;
	sopts.engine.model_path       = dir.string();
	sopts.engine.mode             = ExecMode::SingleCpu;
	sopts.engine.context_len      = 64u;
	sopts.engine.max_tokens       = 8u;
	sopts.engine.temperature      = 0.0f;
	sopts.engine.prefix_cache_slots = 0u;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	auto verify_sse_utf8 = [&](const std::string &endpoint,
				   const std::string &json_body,
				   bool is_chat) {
		std::string resp = http_request(
			port,
			"POST " + endpoint + " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(json_body.size()) + "\r\n\r\n" + json_body);
		CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0, "UTF-8 SSE request must return 200 OK");
		std::string assembled;
		size_t pos = 0;
		size_t data_chunks = 0;
		while ((pos = resp.find("data: ", pos)) != std::string::npos) {
			pos += 6u;
			size_t nl = resp.find('\n', pos);
			std::string payload = (nl == std::string::npos) ? resp.substr(pos) : resp.substr(pos, nl - pos);
			if (!payload.empty() && payload.back() == '\r')
				payload.pop_back();
			if (payload == "[DONE]")
				break;
			CHECK(is_valid_utf8(payload), "SSE JSON payload must be valid UTF-8 (no split codepoints)");
			JsonValue j;
			std::string perr;
			CHECK(json_parse(payload, j, &perr) == 0 && j.is_object(), perr.c_str());
			data_chunks++;
			const JsonValue *choices = j.find("choices");
			if (choices && choices->is_array() && !choices->as_array().empty()) {
				const JsonValue &c0 = choices->as_array()[0];
				if (is_chat) {
					if (const JsonValue *d = c0.find("delta"); d && d->is_object()) {
						if (const JsonValue *ct = d->find("content"); ct && ct->is_string()) {
							CHECK(is_valid_utf8(ct->as_string()), "chat SSE delta.content invalid UTF-8");
							assembled.append(ct->as_string());
						}
					}
				} else {
					if (const JsonValue *tx = c0.find("text"); tx && tx->is_string()) {
						CHECK(is_valid_utf8(tx->as_string()), "completions SSE text invalid UTF-8");
						assembled.append(tx->as_string());
					}
				}
			}
		}
		CHECK(data_chunks >= 2u, "expected streaming SSE chunks");
		CHECK(assembled == "\xE4\xBA\xBA", "reassembled split UTF-8 output mismatch");
	};

	verify_sse_utf8("/v1/chat/completions",
			R"({"model":"utf8-qwen3","messages":[{"role":"user","content":"a"}],"max_tokens":8,"temperature":0,"stream":true})",
			true);
	verify_sse_utf8("/v1/completions",
			R"({"model":"utf8-qwen3","prompt":"a","max_tokens":8,"temperature":0,"stream":true})",
			false);

	srv.stop();
	std::printf("[PASS] utf8_streaming_no_stop (ByteLevel BPE split CJK over chat & completions SSE)\n");
}

std::string extract_sse_content(const std::string &raw)
{
	std::string out;
	size_t pos = 0u;
	while ((pos = raw.find("data: {", pos)) != std::string::npos) {
		size_t eol = raw.find('\n', pos);
		std::string line = (eol == std::string::npos)
				   ? raw.substr(pos + 6u)
				   : raw.substr(pos + 6u, eol - (pos + 6u));
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		JsonValue j;
		if (json_parse(line, j) == 0 && j.is_object()) {
			const JsonValue *choices = j.find("choices");
			if (choices && choices->is_array() && !choices->as_array().empty()) {
				const JsonValue *delta = choices->as_array()[0].find("delta");
				if (delta && delta->is_object()) {
					if (const JsonValue *c = delta->find("content"); c && c->is_string())
						out.append(c->as_string());
					if (const JsonValue *r = delta->find("reasoning_content"); r && r->is_string())
						out.append(r->as_string());
				}
			}
		}
		if (eol == std::string::npos)
			break;
		pos = eol + 1u;
	}
	return out;
}

void test_loopback_concurrent_batch_sse(const fs::path &model_dir, bool cpu_only)
{
	ServerOptions sopts;
	sopts.host                    = "127.0.0.1";
	sopts.port                    = 0u;
	sopts.model_alias             = "batch-qwen35";
	sopts.engine.mode             = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
	sopts.engine.model_path       = model_dir.string();
	sopts.engine.context_len      = 128u;
	sopts.engine.prefill_chunk    = 4u;
	sopts.engine.max_tokens       = 16u;
	sopts.engine.max_batch_size   = 4u;
	sopts.engine.prefix_cache_slots = 4u;
	sopts.engine.prefix_cache_mb  = 64u;
	sopts.reasoning_format        = ReasoningFormat::None;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0, err.c_str());
	CHECK(srv.wait_ready(10000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	/* Check batch telemetry in /v1/status and /metrics */
	std::string r_st = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_st.find("\"max_batch_size\":4") != std::string::npos, "/v1/status max_batch_size=4");
	std::string r_m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_m.find("cinder_serve_max_batch_size 4") != std::string::npos &&
	      r_m.find("cinder_serve_batch_size 0") != std::string::npos &&
	      r_m.find("cinder_serve_spec_mode_active 0") != std::string::npos,
	      "/metrics batch gauges");

	const std::vector<std::string> prompts = {"abc", "def", "ghi", "abcdef"};
	auto make_sse_req = [&](const std::string &prompt, int max_tok) {
		std::string body =
			"{\"model\":\"batch-qwen35\",\"messages\":[{\"role\":\"user\",\"content\":\"" +
			prompt + "\"}],\"max_tokens\":" + std::to_string(max_tok) +
			",\"temperature\":0,\"stream\":true}";
		return "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
		       std::to_string(body.size()) + "\r\n\r\n" + body;
	};

	/* 1. Solo baseline for each prompt */
	std::vector<std::string> baseline(4u);
	for (size_t i = 0u; i < 4u; i++) {
		std::string resp = http_request(port, make_sse_req(prompts[i], 8));
		CHECK(resp.find("200 OK") != std::string::npos &&
		      resp.find("data: [DONE]") != std::string::npos, "baseline SSE ok");
		baseline[i] = extract_sse_content(resp);
		CHECK(!baseline[i].empty(), "baseline content non-empty");
	}

	/* 2. Four concurrent SSE clients */
	{
		std::vector<std::string> got(4u);
		std::vector<bool> ok(4u, false);
		std::vector<std::thread> clients;
		for (size_t i = 0u; i < 4u; i++) {
			clients.emplace_back([&, i]() {
				std::string resp = http_request(port, make_sse_req(prompts[i], 8));
				ok[i]  = (resp.find("200 OK") != std::string::npos &&
					  resp.find("data: [DONE]") != std::string::npos);
				got[i] = extract_sse_content(resp);
			});
		}
		for (auto &t : clients)
			t.join();
		for (size_t i = 0u; i < 4u; i++) {
			CHECK(ok[i], "concurrent SSE client failed");
			CHECK(got[i] == baseline[i], "concurrent SSE output diverged from solo baseline");
		}
	}

	/* 3. Four concurrent SSE clients where client 1 abruptly disconnects mid-stream */
	{
		std::vector<std::string> got(4u);
		std::vector<bool> ok(4u, false);
		std::vector<std::thread> clients;
		for (size_t i = 0u; i < 4u; i++) {
			if (i == 1u) {
				clients.emplace_back([&, i]() {
					int fd = ::socket(AF_INET, SOCK_STREAM, 0);
					if (fd < 0) return;
					struct sockaddr_in sa{};
					sa.sin_family = AF_INET;
					sa.sin_port   = htons(port);
					inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
					if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) == 0) {
						std::string req = make_sse_req(prompts[i], 32);
						(void)::send(fd, req.data(), req.size(), 0);
						char buf[128];
						(void)::recv(fd, buf, sizeof(buf), 0);
						ok[i] = true;
					}
					::close(fd);
				});
			} else {
				clients.emplace_back([&, i]() {
					std::string resp = http_request(port, make_sse_req(prompts[i], 8));
					ok[i]  = (resp.find("200 OK") != std::string::npos &&
						  resp.find("data: [DONE]") != std::string::npos);
					got[i] = extract_sse_content(resp);
				});
			}
		}
		for (auto &t : clients)
			t.join();
		CHECK(ok[1], "disconnect client connected");
		for (size_t i : {0u, 2u, 3u}) {
			CHECK(ok[i], "surviving concurrent SSE client failed");
			CHECK(got[i] == baseline[i], "surviving SSE client output diverged");
		}
	}

	/* Verify server drained cleanly back to batch_size == 0 */
	std::string r_m2 = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_m2.find("cinder_serve_batch_size 0") != std::string::npos, "batch_size must drain to 0");

	srv.stop();
	std::printf("[PASS] loopback_concurrent_batch_sse (4-client SSE + 1-of-4 disconnect + metrics)\n");
}

void test_batched_backpressure_and_queued_cancel(const fs::path &model_dir)
{
	ServerOptions sopts;
	sopts.host                      = "127.0.0.1";
	sopts.port                      = 0u;
	sopts.model_alias               = "bp-qwen35";
	sopts.max_queue                 = 2u;
	sopts.engine.mode               = ExecMode::SingleCpu;
	sopts.engine.model_path         = model_dir.string();
	sopts.engine.context_len        = 2048u;
	sopts.engine.prefill_chunk      = 4u;
	sopts.engine.max_tokens         = 16u;
	sopts.engine.max_batch_size     = 2u;
	sopts.engine.prefix_cache_slots = 0u;
	sopts.reasoning_format          = ReasoningFormat::None;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	auto parse_metric_u64 = [&](const char *metric_name) -> uint64_t {
		std::string m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
		std::string key = std::string("\n") + metric_name + " ";
		size_t p = m.find(key);
		if (p == std::string::npos)
			return 0u;
		return std::strtoull(m.c_str() + p + key.size(), nullptr, 10);
	};

	auto make_req = [&](int max_tok) {
		std::string body =
			"{\"model\":\"bp-qwen35\",\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}],"
			"\"max_tokens\":" + std::to_string(max_tok) + ",\"temperature\":0,\"stream\":true}";
		return "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
		       std::to_string(body.size()) + "\r\n\r\n" + body;
	};

	/* 1. Burst 8 concurrent long SSE clients with max_batch_size=2 & max_queue=2:
	 *    must enforce 503 backpressure AND report queued_requests > 0 in /metrics & /v1/status */
	{
		const std::string req_str = make_req(600);
		constexpr size_t kN = 8u;
		std::vector<std::string> resps(kN);
		std::vector<std::thread> ths;
		std::atomic<size_t> ready_cnt{0u};
		std::atomic<bool> go{false};
		std::atomic<bool> stop_poll{false};
		std::atomic<uint64_t> max_queued_metrics{0u};
		std::atomic<uint64_t> max_queued_status{0u};

		std::thread poller([&]() {
			while (!stop_poll.load(std::memory_order_acquire)) {
				uint64_t qm = parse_metric_u64("cinder_serve_queued_requests");
				uint64_t prev = max_queued_metrics.load(std::memory_order_relaxed);
				while (qm > prev && !max_queued_metrics.compare_exchange_weak(prev, qm)) {}

				std::string st = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
				JsonValue sj;
				if (json_parse(http_body(st), sj) == 0 && sj.is_object()) {
					const JsonValue *data = sj.find("data");
					if (data && data->is_array() && !data->as_array().empty()) {
						const JsonValue *co = data->as_array()[0].find("cinder");
						const JsonValue *so = (co && co->is_object()) ? co->find("status") : nullptr;
						const JsonValue *qv = (so && so->is_object()) ? so->find("queued_requests") : nullptr;
						if (qv && qv->is_number()) {
							uint64_t qs = static_cast<uint64_t>(std::max<int64_t>(0, qv->as_int(0)));
							uint64_t ps = max_queued_status.load(std::memory_order_relaxed);
							while (qs > ps && !max_queued_status.compare_exchange_weak(ps, qs)) {}
						}
					}
				}
				usleep(500);
			}
		});

		for (size_t i = 0u; i < kN; i++) {
			ths.emplace_back([&, i]() {
				int fd = ::socket(AF_INET, SOCK_STREAM, 0);
				if (fd < 0) return;
				struct sockaddr_in sa{};
				sa.sin_family = AF_INET;
				sa.sin_port   = htons(port);
				inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
				if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
					::close(fd);
					return;
				}
				ready_cnt.fetch_add(1u, std::memory_order_release);
				while (!go.load(std::memory_order_acquire))
					usleep(100);
				(void)::send(fd, req_str.data(), req_str.size(), 0);
				char buf[4096];
				for (;;) {
					ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
					if (n <= 0) break;
					resps[i].append(buf, static_cast<size_t>(n));
				}
				::close(fd);
			});
		}

		while (ready_cnt.load(std::memory_order_acquire) < kN)
			usleep(500);
		go.store(true, std::memory_order_release);
		for (auto &t : ths) t.join();
		stop_poll.store(true, std::memory_order_release);
		poller.join();

		size_t saw_503 = 0u, saw_200 = 0u;
		for (const auto &r : resps) {
			if (r.find("503 Service Unavailable") != std::string::npos) {
				saw_503++;
				CHECK(r.rfind("HTTP/1.1 503", 0) == 0, "batched 503 must be clean HTTP 503");
			} else if (r.find("200 OK") != std::string::npos &&
				   r.find("data: [DONE]") != std::string::npos) {
				saw_200++;
			}
		}
		CHECK(saw_503 > 0u, "batched server with max_batch_size=2 max_queue=2 must return >=1 503");
		CHECK(saw_200 >= 2u, "batched server must complete >=2 admitted requests");
		CHECK(max_queued_metrics.load() > 0u && max_queued_status.load() > 0u,
		      "queued_requests telemetry in /metrics and /v1/status must observe waiting requests");
	}

	/* 2. Disconnected queued client must be swept promptly while 2 active slots stay busy */
	{
		const std::string long_req = make_req(1200);
		std::vector<std::string> active_resps(2u);
		std::vector<std::thread> active_ths;
		std::atomic<size_t> act_ready{0u};
		std::atomic<bool> act_go{false};
		for (size_t i = 0u; i < 2u; i++) {
			active_ths.emplace_back([&, i]() {
				int fd = ::socket(AF_INET, SOCK_STREAM, 0);
				if (fd < 0) return;
				struct sockaddr_in sa{};
				sa.sin_family = AF_INET;
				sa.sin_port   = htons(port);
				inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
				if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
					::close(fd);
					return;
				}
				act_ready.fetch_add(1u, std::memory_order_release);
				while (!act_go.load(std::memory_order_acquire))
					usleep(100);
				(void)::send(fd, long_req.data(), long_req.size(), 0);
				char buf[4096];
				for (;;) {
					ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
					if (n <= 0) break;
					active_resps[i].append(buf, static_cast<size_t>(n));
				}
				::close(fd);
			});
		}
		while (act_ready.load(std::memory_order_acquire) < 2u)
			usleep(200);
		act_go.store(true, std::memory_order_release);

		/* Wait until both batch slots are occupied */
		bool saturated = false;
		for (int w = 0; w < 400; w++) {
			if (parse_metric_u64("cinder_serve_batch_size") == 2u) {
				saturated = true;
				break;
			}
			usleep(500);
		}
		CHECK(saturated, "expected batch_size == 2 while 2 long requests run");

		/* Enqueue a 3rd client into queue_, confirm queued_requests >= 1, then abruptly close it */
		int qfd = ::socket(AF_INET, SOCK_STREAM, 0);
		CHECK(qfd >= 0, "queued disconnect socket");
		struct sockaddr_in sa{};
		sa.sin_family = AF_INET;
		sa.sin_port   = htons(port);
		inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
		CHECK(::connect(qfd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) == 0,
		      "queued disconnect connect");
		(void)::send(qfd, long_req.data(), long_req.size(), 0);

		bool saw_queued = false;
		for (int w = 0; w < 200; w++) {
			if (parse_metric_u64("cinder_serve_queued_requests") >= 1u) {
				saw_queued = true;
				break;
			}
			usleep(500);
		}
		::close(qfd); /* Disconnect while queued! */

		bool swept_while_active = false;
		for (int w = 0; w < 400; w++) {
			if (parse_metric_u64("cinder_serve_queued_requests") == 0u) {
				swept_while_active = true;
				break;
			}
			usleep(2000);
		}
		CHECK(saw_queued, "3rd client should have been observed in queue_");
		CHECK(swept_while_active, "disconnected queued client must be swept promptly from queue_");

		for (auto &t : active_ths) t.join();
		CHECK(active_resps[0].find("200 OK") != std::string::npos &&
		      active_resps[0].find("data: [DONE]") != std::string::npos &&
		      active_resps[1].find("200 OK") != std::string::npos &&
		      active_resps[1].find("data: [DONE]") != std::string::npos,
		      "active batch slots must finish cleanly after queued client disconnect");
	}

	srv.stop();
	std::printf("[PASS] batched_backpressure_and_queued_cancel (max_batch=2 max_queue=2 503/metrics/queued-cancel)\n");
}

void test_batched_stop_under_active_load(const fs::path &model_dir)
{
	ServerOptions sopts;
	sopts.host                      = "127.0.0.1";
	sopts.port                      = 0u;
	sopts.model_alias               = "stop-load-qwen35";
	sopts.max_queue                 = 8u;
	sopts.engine.mode               = ExecMode::SingleCpu;
	sopts.engine.model_path         = model_dir.string();
	sopts.engine.context_len        = 2048u;
	sopts.engine.prefill_chunk      = 4u;
	sopts.engine.max_tokens         = 16u;
	sopts.engine.max_batch_size     = 4u;
	sopts.engine.prefix_cache_slots = 0u;
	sopts.reasoning_format          = ReasoningFormat::None;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	auto parse_metric_u64 = [&](const char *metric_name) -> uint64_t {
		std::string m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
		std::string key = std::string("\n") + metric_name + " ";
		size_t p = m.find(key);
		if (p == std::string::npos)
			return 0u;
		return std::strtoull(m.c_str() + p + key.size(), nullptr, 10);
	};

	std::string body =
		R"({"model":"stop-load-qwen35","messages":[{"role":"user","content":"abc"}],"max_tokens":1500,"temperature":0,"stream":true})";
	std::string req_str =
		"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
		std::to_string(body.size()) + "\r\n\r\n" + body;

	/* Launch 6 concurrent streaming clients (4 active batch slots + 2 queued waiters) */
	constexpr size_t kClients = 6u;
	std::vector<std::thread> clients;
	std::atomic<size_t> connected{0u};
	std::atomic<bool> go{false};
	for (size_t i = 0u; i < kClients; i++) {
		clients.emplace_back([&]() {
			int fd = ::socket(AF_INET, SOCK_STREAM, 0);
			if (fd < 0)
				return;
			struct sockaddr_in sa{};
			sa.sin_family = AF_INET;
			sa.sin_port   = htons(port);
			inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
			if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
				::close(fd);
				return;
			}
			connected.fetch_add(1u, std::memory_order_release);
			while (!go.load(std::memory_order_acquire))
				usleep(100);
			(void)::send(fd, req_str.data(), req_str.size(), 0);
			char buf[4096];
			for (;;) {
				ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
				if (n <= 0)
					break;
			}
			::close(fd);
		});
	}

	while (connected.load(std::memory_order_acquire) < kClients)
		usleep(200);
	go.store(true, std::memory_order_release);

	/* Wait until all 4 batch slots are active and >=1 waiter is queued */
	bool saw_loaded = false;
	for (int w = 0; w < 600; w++) {
		if (parse_metric_u64("cinder_serve_batch_size") == 4u &&
		    parse_metric_u64("cinder_serve_queued_requests") >= 1u) {
			saw_loaded = true;
			break;
		}
		usleep(500);
	}
	CHECK(saw_loaded, "expected 4 active batch slots + >=1 queued waiter before stop()");

	auto t0 = std::chrono::steady_clock::now();
	srv.stop();
	auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
		std::chrono::steady_clock::now() - t0).count();

	for (auto &t : clients)
		t.join();

	CHECK(!srv.is_ready(), "stopped multi-slot server must not report is_ready()");
	CHECK(stop_ms < 2000, "CinderServer::stop() under active 4-slot load + queued waiters took >= 2s");
	std::printf("[PASS] batched_stop_under_active_load (4 active + 2 queued drained in %lld ms)\n",
		    static_cast<long long>(stop_ms));
}

void test_serve_kv_pool_quant_and_enospc(const fs::path &model_dir, bool cpu_only)
{
	ServerOptions sopts;
	sopts.host                      = "127.0.0.1";
	sopts.port                      = 0u;
	sopts.model_alias               = "kv-q8-qwen35";
	sopts.engine.model_path         = model_dir.string();
	sopts.engine.mode               = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
	sopts.engine.context_len        = 128u;
	sopts.engine.max_tokens         = 8u;
	sopts.engine.max_batch_size     = 2u;
	sopts.engine.kv_type_k          = KvCacheType::Q8_0;
	sopts.engine.kv_type_v          = KvCacheType::Q8_0;
	sopts.engine.kv_pool_tokens     = 32u; /* 2 blocks */
	sopts.engine.prefix_cache_slots = 0u;
	sopts.reasoning_format          = ReasoningFormat::None;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	/* 1. Validate /v1/status cinder.kv_pool schema */
	{
		std::string r_st = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_st.find("200 OK") != std::string::npos, "kv_pool /v1/status 200");
		JsonValue root;
		CHECK(json_parse(http_body(r_st), root, &err) == 0 && root.is_object(), "kv_pool status JSON");
		const JsonValue *data = root.find("data");
		CHECK(data && data->is_array() && !data->as_array().empty(), "kv_pool status data");
		const JsonValue *cobj = data->as_array()[0].find("cinder");
		CHECK(cobj && cobj->is_object(), "kv_pool status cinder");
		const JsonValue *kv = cobj->find("kv_pool");
		CHECK(kv && kv->is_object(), "cinder.kv_pool object missing");
		CHECK(kv->find("block_size") && kv->find("block_size")->as_int(-1) == 16, "block_size==16");
		CHECK(kv->find("total_blocks") && kv->find("total_blocks")->as_int(-1) == 2, "total_blocks==2");
		CHECK(kv->find("used_blocks") && kv->find("used_blocks")->as_int(-1) == 0, "used_blocks==0");
		CHECK(kv->find("warm_blocks") && kv->find("warm_blocks")->as_int(-1) == 0, "warm_blocks==0");
		CHECK(kv->find("free_blocks") && kv->find("free_blocks")->as_int(-1) == 2, "free_blocks==2");
		CHECK(kv->find("shared_block_hits") && kv->find("shared_block_hits")->as_int(-1) == 0, "shared_hits==0");
		CHECK(kv->find("block_evictions") && kv->find("block_evictions")->as_int(-1) == 0, "evictions==0");
		CHECK(kv->find("preemptions") && kv->find("preemptions")->as_int(-1) == 0, "preemptions==0");
		CHECK(kv->find("kv_type_k") && kv->find("kv_type_k")->as_string() == "q8_0", "kv_type_k==q8_0");
		CHECK(kv->find("kv_type_v") && kv->find("kv_type_v")->as_string() == "q8_0", "kv_type_v==q8_0");
	}

	/* 2. Validate /metrics emits all 5 cinder_serve_kv_* lines */
	{
		std::string r_m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_m.find("200 OK") != std::string::npos, "kv /metrics 200");
		CHECK(r_m.find("cinder_serve_kv_blocks_total 2\n") != std::string::npos, "kv_blocks_total");
		CHECK(r_m.find("cinder_serve_kv_blocks_used 0\n") != std::string::npos, "kv_blocks_used");
		CHECK(r_m.find("cinder_serve_kv_blocks_warm 0\n") != std::string::npos, "kv_blocks_warm");
		CHECK(r_m.find("cinder_serve_kv_shared_hits_total 0\n") != std::string::npos, "kv_shared_hits");
		CHECK(r_m.find("cinder_serve_kv_preemptions_total 0\n") != std::string::npos, "kv_preemptions");
	}

	/* 3. Streaming Q8_0 completion end-to-end */
	{
		std::string body =
			R"({"model":"kv-q8-qwen35","messages":[{"role":"user","content":"abcd"}],"max_tokens":4,"temperature":0,"stream":true})";
		std::string resp = http_request(
			port,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(body.size()) + "\r\n\r\n" + body);
		CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0 &&
		      resp.find("text/event-stream") != std::string::npos &&
		      resp.find("data: [DONE]") != std::string::npos,
		      "Q8_0 streaming chat completion must succeed");
	}

	/* 4. Oversized prompt exceeding tight kv_pool_tokens (40 tokens > 32) maps to HTTP 400 */
	{
		const std::string long_prompt(40u, 'a');
		std::string cmp_body =
			"{\"model\":\"kv-q8-qwen35\",\"prompt\":\"" + long_prompt +
			"\",\"max_tokens\":4,\"temperature\":0,\"stream\":true}";
		std::string r_cmp = http_request(
			port,
			"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(cmp_body.size()) + "\r\n\r\n" + cmp_body);
		CHECK(r_cmp.rfind("HTTP/1.1 400 Bad Request", 0) == 0 &&
		      http_body(r_cmp).find("\"invalid_request_error\"") != std::string::npos,
		      "/v1/completions oversized prompt must map -ENOSPC to HTTP 400 invalid_request_error");

		std::string chat_body =
			"{\"model\":\"kv-q8-qwen35\",\"messages\":[{\"role\":\"user\",\"content\":\"" +
			long_prompt + "\"}],\"max_tokens\":4,\"temperature\":0}";
		std::string r_chat = http_request(
			port,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body);
		CHECK(r_chat.rfind("HTTP/1.1 400 Bad Request", 0) == 0 &&
		      http_body(r_chat).find("\"invalid_request_error\"") != std::string::npos,
		      "/v1/chat/completions oversized prompt must map -ENOSPC to HTTP 400 invalid_request_error");
	}

	srv.stop();
	std::printf("[PASS] serve_kv_pool_quant_and_enospc (%s): /v1/status + /metrics + Q8_0 SSE + 400 -ENOSPC ok\n",
		    cpu_only ? "cpu" : "metal");
}

void test_serve_single_slot_kv_pool_cap_and_cleanup(const fs::path &model_dir, bool cpu_only)
{
	ServerOptions sopts;
	sopts.host                      = "127.0.0.1";
	sopts.port                      = 0u;
	sopts.model_alias               = "kv-cap-single";
	sopts.engine.model_path         = model_dir.string();
	sopts.engine.mode               = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
	sopts.engine.context_len        = 128u;
	sopts.engine.max_tokens         = 32u;
	sopts.engine.max_batch_size     = 1u;   /* exercises DualGpuEngine::generate() path */
	sopts.engine.kv_pool_tokens     = 32u;  /* 2 blocks = 32 tokens < context_len (128) */
	sopts.engine.prefix_cache_slots = 0u;
	sopts.reasoning_format          = ReasoningFormat::None;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	auto check_idle_used_zero = [&](const char *tag) {
		std::string r_st = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_st.find("200 OK") != std::string::npos, tag);
		JsonValue root;
		CHECK(json_parse(http_body(r_st), root, &err) == 0 && root.is_object(), tag);
		const JsonValue *cobj = root.find("data")->as_array()[0].find("cinder");
		const JsonValue *kv   = cobj->find("kv_pool");
		const JsonValue *st   = cobj->find("status");
		CHECK(kv && kv->find("used_blocks") && kv->find("used_blocks")->as_int(-1) == 0,
		      "single-slot generate() must return used_blocks to 0 while idle");
		CHECK(st && st->find("phase") && st->find("phase")->as_string() == "idle",
		      "single-slot server must return to idle phase");
	};

	/* 1. Non-streaming /v1/completions hitting tight 32-token pool mid-decode -> HTTP 200 finish_reason="length" */
	{
		const std::string p24(24u, 'a');
		std::string body = "{\"model\":\"kv-cap-single\",\"prompt\":\"" + p24 +
				   "\",\"max_tokens\":20,\"temperature\":0}";
		std::string resp = http_request(
			port,
			"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(body.size()) + "\r\n\r\n" + body);
		CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0,
		      "single-slot mid-decode pool cap must return HTTP 200, not 400 -ENOSPC");
		JsonValue root;
		CHECK(json_parse(http_body(resp), root, &err) == 0 && root.is_object(), "single cap JSON");
		const JsonValue *choices = root.find("choices");
		CHECK(choices && choices->is_array() && !choices->as_array().empty(), "single cap choices");
		const JsonValue *fr = choices->as_array()[0].find("finish_reason");
		CHECK(fr && fr->as_string() == "length",
		      "single-slot mid-decode pool cap must report finish_reason=length");
		const JsonValue *usage = root.find("usage");
		CHECK(usage && usage->find("completion_tokens") &&
		      usage->find("completion_tokens")->as_int(0) >= 1 &&
		      usage->find("completion_tokens")->as_int(0) <= 9,
		      "single-slot mid-decode pool cap completion_tokens bounded by 32-token pool");
		check_idle_used_zero("idle after non-streaming cap");
	}

	/* 2. Streaming /v1/chat/completions hitting tight 32-token pool mid-decode -> clean SSE length + [DONE] */
	{
		const std::string p12(12u, 'b');
		std::string body =
			"{\"model\":\"kv-cap-single\",\"messages\":[{\"role\":\"user\",\"content\":\"" +
			p12 + "\"}],\"max_tokens\":25,\"temperature\":0,\"stream\":true}";
		std::string resp = http_request(
			port,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(body.size()) + "\r\n\r\n" + body);
		CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0 &&
		      resp.find("text/event-stream") != std::string::npos &&
		      resp.find("\"finish_reason\":\"length\"") != std::string::npos &&
		      resp.find("data: [DONE]") != std::string::npos,
		      "single-slot streaming mid-decode pool cap must emit finish_reason=length and [DONE]");
		check_idle_used_zero("idle after streaming cap");
	}

	/* 3. Oversized prompt exceeding 32-token pool -> HTTP 400 invalid_request_error */
	{
		const std::string p40(40u, 'c');
		std::string body = "{\"model\":\"kv-cap-single\",\"prompt\":\"" + p40 +
				   "\",\"max_tokens\":4,\"temperature\":0}";
		std::string resp = http_request(
			port,
			"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(body.size()) + "\r\n\r\n" + body);
		CHECK(resp.rfind("HTTP/1.1 400 Bad Request", 0) == 0 &&
		      http_body(resp).find("\"invalid_request_error\"") != std::string::npos,
		      "single-slot oversized prompt must return HTTP 400 invalid_request_error");
		check_idle_used_zero("idle after oversized 400");
	}

	srv.stop();
	std::printf("[PASS] serve_single_slot_kv_pool_cap_and_cleanup (%s): 200 length + SSE [DONE] + idle used==0 ok\n",
		    cpu_only ? "cpu" : "metal");
}

/* ---- Tool calling & structured outputs (grammar-constrained decoding) ---- */

std::string post_chat(uint16_t port, const std::string &body)
{
	return http_request(port,
			    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
			    "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
}

JsonValue parse_resp_json(const std::string &resp)
{
	JsonValue j;
	if (json_parse(http_body(resp), j) != 0)
		return JsonValue(nullptr);
	return j;
}

/* choices[0] of a chat completion response, or nullptr when the response has another shape. */
const JsonValue *first_choice(const JsonValue &j)
{
	const JsonValue *c = j.is_object() ? j.find("choices") : nullptr;
	if (!c || !c->is_array() || c->as_array().empty())
		return nullptr;
	return &c->as_array()[0];
}

/* choices[0].message.content as text ("" when absent or null). */
std::string first_content(const JsonValue &j)
{
	const JsonValue *ch = first_choice(j);
	const JsonValue *m  = ch ? ch->find("message") : nullptr;
	const JsonValue *c  = m ? m->find("content") : nullptr;
	return c && c->is_string() ? c->as_string() : std::string();
}

struct SseSummary {
	std::string            content;
	std::vector<JsonValue> tool_calls;
	std::string            finish;
	bool                   done = false;
};

SseSummary summarize_sse(const std::string &raw)
{
	SseSummary s;
	s.done = raw.find("data: [DONE]") != std::string::npos;
	size_t pos = 0u;
	while ((pos = raw.find("data: {", pos)) != std::string::npos) {
		size_t eol = raw.find('\n', pos);
		std::string line = raw.substr(pos + 6u, eol == std::string::npos ? std::string::npos : eol - pos - 6u);
		JsonValue j;
		if (json_parse(line, j) == 0) {
			const JsonValue *choices = j.find("choices");
			if (choices && choices->is_array() && !choices->as_array().empty()) {
				const JsonValue &ch = choices->as_array()[0];
				if (const JsonValue *d = ch.find("delta")) {
					if (const JsonValue *c = d->find("content"); c && c->is_string())
						s.content += c->as_string();
					if (const JsonValue *tc = d->find("tool_calls"); tc && tc->is_array())
						for (const JsonValue &e : tc->as_array())
							s.tool_calls.push_back(e);
				}
				if (const JsonValue *f = ch.find("finish_reason"); f && f->is_string())
					s.finish = f->as_string();
			}
		}
		if (eol == std::string::npos)
			break;
		pos = eol + 1u;
	}
	return s;
}

uint64_t metric_u64(uint16_t port, const char *name)
{
	const std::string m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
	const std::string key = std::string("\n") + name + " ";
	const size_t p = m.find(key);
	return p == std::string::npos ? 0u : std::strtoull(m.c_str() + p + key.size(), nullptr, 10);
}

const char *const kTestSchema =
	R"({"type":"object","properties":{"color":{"enum":["red","green"]},"ok":{"type":"boolean"},)"
	R"("n":{"type":"integer","minimum":1,"maximum":9}},"required":["color","ok","n"]})";

bool schema_output_ok(const std::string &text)
{
	JsonValue j;
	if (json_parse(text, j) != 0 || !j.is_object())
		return false;
	const JsonValue *c = j.find("color"), *ok = j.find("ok"), *n = j.find("n");
	return c && c->is_string() && (c->as_string() == "red" || c->as_string() == "green") && ok && ok->is_bool() &&
	       n && n->is_int() && n->as_int() >= 1 && n->as_int() <= 9 && j.as_object().size() == 3u;
}

const char *const kTestTools =
	R"([{"type":"function","function":{"name":"get_weather","description":"Get the weather","parameters":{"type":"object",)"
	R"("properties":{"city":{"type":"string","enum":["Paris","Rome"]},"unit":{"type":"string","enum":["C","F"]}},)"
	R"("required":["city"]}}},{"type":"function","function":{"name":"get_time","parameters":{"type":"object",)"
	R"("properties":{"tz":{"enum":["UTC","CET"]}},"required":["tz"]}}}])";

bool tool_call_ok(const JsonValue &tc, const char *want_name = nullptr)
{
	const JsonValue *id = tc.find("id"), *type = tc.find("type"), *fn = tc.find("function");
	if (!id || !id->is_string() || id->as_string().rfind("call_", 0) != 0 || !type || type->as_string() != "function" ||
	    !fn || !fn->is_object())
		return false;
	const JsonValue *name = fn->find("name"), *args = fn->find("arguments");
	if (!name || !name->is_string() || !args || !args->is_string())
		return false;
	if (want_name && name->as_string() != want_name)
		return false;
	JsonValue a;
	if (json_parse(args->as_string(), a) != 0 || !a.is_object())
		return false;
	if (name->as_string() == "get_weather") {
		const JsonValue *city = a.find("city"), *unit = a.find("unit");
		return city && (city->as_string() == "Paris" || city->as_string() == "Rome") &&
		       (!unit || unit->as_string() == "C" || unit->as_string() == "F");
	}
	if (name->as_string() == "get_time") {
		const JsonValue *tz = a.find("tz");
		return tz && (tz->as_string() == "UTC" || tz->as_string() == "CET") && a.as_object().size() == 1u;
	}
	return false;
}

ServerOptions constrained_server_opts(const fs::path &dir, const char *alias)
{
	ServerOptions s;
	s.host                  = "127.0.0.1";
	s.port                  = 0u;
	s.model_alias           = alias;
	s.engine.model_path     = dir.string();
	s.engine.mode           = ExecMode::SingleCpu;
	s.engine.context_len    = 4096u;
	s.engine.max_tokens     = 64u;
	s.engine.max_batch_size = 4u;
	s.engine.prefill_chunk  = 256u;
	s.engine.temperature    = 0.0f;
	return s;
}

void test_serve_structured_outputs(const fs::path &dir)
{
	CinderServer srv;
	std::string err;
	CHECK(srv.start(constrained_server_opts(dir, "q3-json"), &err) == 0, err.c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();
	const std::string no_think = R"("chat_template_kwargs":{"enable_thinking":false})";
	/* Bounded schema: whitespace gaps are capped, so 512 tokens always suffice to finish. */
	auto schema_req = [&](bool stream, const std::string &extra) {
		return std::string(R"({"model":"q3-json","messages":[{"role":"user","content":"Pick a color."}],"max_tokens":512,)") +
		       no_think + R"(,"response_format":{"type":"json_schema","json_schema":{"name":"pick","strict":true,"schema":)" +
		       kTestSchema + "}}" + (stream ? R"(,"stream":true)" : "") + extra + "}";
	};

	/* 1. Non-streaming json_schema: schema-valid JSON content, natural stop. */
	{
		std::string r = post_chat(port, schema_req(false, R"(,"temperature":0)"));
		CHECK(r.find("200 OK") != std::string::npos, "json_schema request must succeed: " + http_body(r));
		JsonValue j = parse_resp_json(r);
		const JsonValue &ch = j.find("choices")->as_array()[0];
		const std::string content = ch.find("message")->find("content")->as_string();
		CHECK(schema_output_ok(content), "json_schema content must satisfy the schema: " + http_body(r));
		CHECK(ch.find("finish_reason")->as_string() == "stop", "json_schema finishes with stop");
	}
	/* 2. Streaming json_schema. */
	{
		SseSummary s = summarize_sse(post_chat(port, schema_req(true, R"(,"temperature":0)")));
		CHECK(s.done && s.finish == "stop" && schema_output_ok(s.content), "streamed json_schema content: " + s.content);
	}
	/* 3. json_object: output is a JSON object (or a valid prefix of one when cut by max_tokens). */
	{
		std::string body = R"({"model":"q3-json","messages":[{"role":"user","content":"x"}],"max_tokens":24,)" + no_think +
				   R"(,"response_format":{"type":"json_object"}})";
		JsonValue j = parse_resp_json(post_chat(port, body));
		const JsonValue *chp = first_choice(j);
		CHECK(chp && chp->find("message") && chp->find("finish_reason"), "json_object response shape");
		const JsonValue &ch = *chp;
		const std::string content = first_content(j);
		const size_t first = content.find_first_not_of(" \t\r\n");
		CHECK(first != std::string::npos && content[first] == '{', "json_object output starts an object: " + content);
		JsonValue parsed;
		if (ch.find("finish_reason")->as_string() == "stop")
			CHECK(json_parse(content, parsed) == 0 && parsed.is_object(), "finished json_object output parses");
	}
	/* 4. Validation errors are 400s with explicit messages. */
	{
		auto expect400 = [&](const std::string &rf, const char *needle) -> bool {
			std::string body = R"({"model":"q3-json","messages":[{"role":"user","content":"x"}],"response_format":)" + rf + "}";
			std::string r = post_chat(port, body);
			return r.find("400 Bad Request") != std::string::npos && http_body(r).find(needle) != std::string::npos;
		};
		CHECK(expect400(R"({"type":"xml"})", "unsupported response_format"), "unknown response_format type");
		CHECK(expect400(R"({"type":"json_schema","json_schema":{"name":"x"}})", "schema"), "json_schema without schema");
		CHECK(expect400(R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"array","uniqueItems":true}}})", "uniqueItems"),
		      "unsupported schema keyword");
		CHECK(expect400(R"({"type":"json_schema","json_schema":{"name":"x","schema":{"$ref":"#/$defs/none"}}})", "$ref"),
		      "unresolvable $ref");
		{
			std::string props, branches;
			for (int i = 0; i < 46; i++) {
				props += (i ? "," : "") + std::string("\"f") + std::to_string(i) + R"(":{"type":"string"})";
				branches += (i ? "," : "") + std::string(R"({"required":["f)") + std::to_string(i) + "\"]}";
			}
			CHECK(expect400(R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object","properties":{)" + props +
						R"(},"additionalProperties":false,"anyOf":[)" + branches + "]}}}",
					"ambiguous"),
			      "schema whose anyOf branches overflow the matcher is a 400, not an empty completion");
		}
		CHECK(expect400(R"("json")", "response_format"), "non-object response_format");
		CHECK(expect400(R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"string","pattern":"(a)\\1"}}})",
				"backreference"),
		      "unsupported regex backreference");
		CHECK(expect400(R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object","properties":{"s":{"type":"string"}},"if":{"properties":{"s":{"pattern":"^a"}}},"then":{"required":["s"]}}}})",
				"non-discriminable"),
		      "unsupported non-discriminable if");
	}
	/* 4a. Expanded schema features (pattern, fractional bounds, multipleOf, patternProperties, dependentRequired, contains, if/then/else). */
	{
		const std::string exp_schema = R"({
			"type":"object",
			"properties":{
				"code":{"type":"string","pattern":"^[a-z]{2}-[0-9]{2}$"},
				"score":{"type":"number","exclusiveMinimum":0.25,"maximum":1.75,"multipleOf":0.25},
				"kind":{"enum":["a","b"]},
				"flag":{"type":"integer","minimum":0,"maximum":9},
				"tags":{"type":"array","items":{"type":"integer","minimum":1,"maximum":3},"contains":{"const":2},"minContains":1,"maxContains":1,"maxItems":3}
			},
			"required":["code","score","kind"],
			"patternProperties":{"^m_[a-z]$":{"type":"integer","minimum":1,"maximum":5}},
			"propertyNames":{"pattern":"^(?:code|score|kind|flag|tags|m_[a-z])$"},
			"dependentRequired":{"flag":["tags"]},
			"minProperties":3,
			"maxProperties":5,
			"if":{"properties":{"kind":{"const":"a"}},"required":["kind"]},
			"then":{"required":["flag"]},
			"else":{"properties":{"flag":{"type":"integer","minimum":0,"maximum":1}}}
		})";
		const std::string req = R"({"model":"q3-json","messages":[{"role":"user","content":"Generate record."}],"max_tokens":512,"temperature":0,)" +
					no_think + R"(,"response_format":{"type":"json_schema","json_schema":{"name":"rec","strict":true,"schema":)" +
					exp_schema + "}}}";
		const std::string r = post_chat(port, req);
		CHECK(r.find("200 OK") != std::string::npos, "expanded json_schema request must succeed: " + http_body(r));
		JsonValue j = parse_resp_json(r);
		const JsonValue *chp = first_choice(j);
		CHECK(chp && chp->find("finish_reason") && chp->find("finish_reason")->as_string() == "stop",
		      "expanded json_schema finishes with stop: " + http_body(r));
		JsonValue obj;
		CHECK(json_parse(first_content(j), obj) == 0 && obj.is_object(), "expanded json_schema parses as object: " + first_content(j));
		const JsonValue *code = obj.find("code"), *score = obj.find("score"), *kind = obj.find("kind"),
				*flag = obj.find("flag"), *tags = obj.find("tags");
		const bool code_ok = code && code->is_string() && code->as_string().size() == 5u &&
				     code->as_string()[0] >= 'a' && code->as_string()[0] <= 'z' &&
				     code->as_string()[1] >= 'a' && code->as_string()[1] <= 'z' &&
				     code->as_string()[2] == '-' &&
				     code->as_string()[3] >= '0' && code->as_string()[3] <= '9' &&
				     code->as_string()[4] >= '0' && code->as_string()[4] <= '9';
		const double sv = score && score->is_number() ? score->as_double() : -1.0;
		const bool score_ok = score && score->is_number() && sv > 0.25 && sv <= 1.75 &&
				      std::fabs(sv * 4.0 - std::round(sv * 4.0)) < 1e-9;
		const bool kind_ok = kind && kind->is_string() && (kind->as_string() == "a" || kind->as_string() == "b");
		const bool cond_ok = kind_ok && (kind->as_string() == "a" ? (flag && flag->is_int() && flag->as_int() >= 0 && flag->as_int() <= 9)
									   : (!flag || (flag->is_int() && flag->as_int() >= 0 && flag->as_int() <= 1)));
		bool dep_tags_ok = true;
		if (flag) {
			if (!tags || !tags->is_array() || tags->as_array().empty() || tags->as_array().size() > 3u) {
				dep_tags_ok = false;
			} else {
				int twos = 0;
				for (const JsonValue &tv : tags->as_array())
					if (tv.is_int() && tv.as_int() == 2)
						twos++;
				dep_tags_ok = (twos == 1);
			}
		}
		CHECK(code_ok && score_ok && cond_ok && dep_tags_ok && obj.as_object().size() >= 3u && obj.as_object().size() <= 5u,
		      "expanded json_schema satisfies all constraints: " + first_content(j));
	}
	/* 4b. Branches sharing the prefix {"k":{...}} pass the compile-time check but overflow while decoding. */
	{
		std::string inner = R"({"type":"object","additionalProperties":false,"properties":{)", branches;
		for (int i = 0; i < 64; i++)
			inner += (i ? "," : "") + std::string("\"o") + std::to_string(i) + R"(":{"type":"boolean"})";
		inner += "}}";
		for (int b = 0; b < 32; b++)
			branches += (b ? "," : "") + std::string(R"({"type":"object","additionalProperties":false,"required":["k","b)") +
				    std::to_string(b) + R"("],"properties":{"k":)" + inner + R"(,"b)" + std::to_string(b) + R"(":{"type":"integer"}}})";
		const std::string body = R"({"model":"q3-json","messages":[{"role":"user","content":"x"}],"max_tokens":96,"temperature":0,)" +
					 no_think + R"(,"response_format":{"type":"json_schema","json_schema":{"name":"o","schema":{"anyOf":[)" +
					 branches + "]}}}";
		const std::string r = post_chat(port, body + "}");
		CHECK(r.find("500 Internal Server Error") != std::string::npos && http_body(r).find("parse-state") != std::string::npos,
		      "decode-time grammar overflow is a 500: " + http_body(r));
		const std::string rs = post_chat(port, body + R"(,"stream":true})");
		CHECK(rs.find("data: [DONE]") == std::string::npos && rs.find("\"finish_reason\":\"stop\"") == std::string::npos,
		      "an overflowed stream ends without a finish chunk or [DONE]");
	}
	/* 5. Four concurrent constrained clients (mixed streaming, sampling seeds) in one batch. */
	{
		std::vector<std::string> out(4u);
		std::vector<std::thread> th;
		for (size_t i = 0; i < 4u; i++) {
			th.emplace_back([&, i]() {
				const std::string extra = R"(,"temperature":0.9,"seed":)" + std::to_string(11 + i);
				const std::string r = post_chat(port, schema_req(i % 2u == 0u, extra));
				out[i] = (i % 2u == 0u) ? summarize_sse(r).content : first_content(parse_resp_json(r));
			});
		}
		for (auto &t : th)
			t.join();
		for (size_t i = 0; i < 4u; i++)
			CHECK(schema_output_ok(out[i]), "concurrent constrained client " + std::to_string(i) + ": " + out[i]);
	}
	/* 6. Disconnect mid-stream of a long constrained request: the slot is released. */
	{
		int fd = ::socket(AF_INET, SOCK_STREAM, 0);
		CHECK(fd >= 0, "socket");
		struct sockaddr_in sa{};
		sa.sin_family = AF_INET;
		sa.sin_port   = htons(port);
		inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
		CHECK(::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) == 0, "connect");
		const std::string body = R"({"model":"q3-json","messages":[{"role":"user","content":"x"}],"max_tokens":3000,)" +
					 no_think + R"(,"stream":true,"response_format":{"type":"json_object"}})";
		const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
					"Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
		(void)::send(fd, req.data(), req.size(), 0);
		char buf[256];
		CHECK(::recv(fd, buf, sizeof(buf), 0) > 0, "constrained stream started");
		::close(fd);
		bool drained = false;
		for (int w = 0; w < 300 && !drained; w++) {
			drained = metric_u64(port, "cinder_serve_active_requests") == 0u;
			if (!drained)
				usleep(10000);
		}
		CHECK(drained, "constrained request must be cancelled after disconnect");
	}
	/*
	 * 7. Thinking left at the server default: whether a sampled run opens <think> or answers at once,
	 * any content it produces is schema-valid (never unconstrained text), and some runs do answer.
	 */
	{
		size_t answered = 0u;
		for (int seed = 1; seed <= 12; seed++) {
			const std::string body = R"({"model":"q3-json","messages":[{"role":"user","content":"Pick a color."}],"max_tokens":192,)"
						 R"("temperature":1.0,"seed":)" + std::to_string(seed) +
						 R"(,"response_format":{"type":"json_schema","json_schema":{"name":"pick","schema":)" +
						 std::string(kTestSchema) + "}}";
			for (bool stream : {false, true}) {
				const std::string r = post_chat(port, body + (stream ? R"(,"stream":true})" : "}"));
				std::string content, finish;
				if (stream) {
					SseSummary s = summarize_sse(r);
					CHECK(s.done, "default-thinking stream completes");
					content = s.content;
					finish  = s.finish;
				} else {
					JsonValue j = parse_resp_json(r);
					const JsonValue *ch = first_choice(j);
					CHECK(r.find("200 OK") != std::string::npos && ch && ch->find("finish_reason"),
					      "default-thinking json_schema: " + http_body(r));
					content = first_content(j);
					finish  = ch->find("finish_reason")->as_string();
				}
				if (finish == "length") {
					/* Cut off by max_tokens (thinking or a late answer): whatever answer text exists is a JSON prefix. */
					const size_t f = content.find_first_not_of(" \t\r\n");
					CHECK(f == std::string::npos || content[f] == '{', "a truncated answer is still constrained JSON: " + content);
					continue;
				}
				CHECK(finish == "stop" && schema_output_ok(content),
				      "default-thinking content must satisfy the schema (seed " + std::to_string(seed) + "): " + content);
				answered++;
			}
		}
		CHECK(answered >= 2u, "some default-thinking runs must produce an answer: " + std::to_string(answered));
	}
	/* 8. The constrained counter is incremented by the worker for submitted requests only, so it never exceeds the total. */
	CHECK(metric_u64(port, "cinder_serve_constrained_requests_total") >= 10u &&
		      metric_u64(port, "cinder_serve_constrained_requests_total") <= metric_u64(port, "cinder_serve_requests_total"),
	      "constrained request counter never exceeds submitted requests");
	srv.stop();
	std::printf("[PASS] serve_structured_outputs (json_schema/json_object, SSE, 4-client batch, cancel, 400s)\n");
}

void test_serve_tool_calls(const fs::path &q3_dir, const fs::path &q35_dir)
{
	const std::string no_think = R"("chat_template_kwargs":{"enable_thinking":false})";
	{
		CinderServer srv;
		std::string err;
		CHECK(srv.start(constrained_server_opts(q3_dir, "q3-tools"), &err) == 0, err.c_str());
		CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t port = srv.bound_port();
		auto req = [&](const std::string &choice, const std::string &extra) {
			return std::string(R"({"model":"q3-tools","messages":[{"role":"user","content":"Weather in Paris?"}],)") +
			       no_think + R"(,"temperature":0,"max_tokens":96,"tools":)" + kTestTools + R"(,"tool_choice":)" + choice +
			       extra + "}";
		};

		/* 1. Required, one call, non-streaming (Hermes JSON format). */
		{
			std::string r = post_chat(port, req(R"("required")", R"(,"parallel_tool_calls":false)"));
			CHECK(r.find("200 OK") != std::string::npos, "required tool call request: " + http_body(r));
			JsonValue j = parse_resp_json(r);
			const JsonValue &ch = j.find("choices")->as_array()[0];
			const JsonValue *msg = ch.find("message");
			CHECK(ch.find("finish_reason")->as_string() == "tool_calls", "finish_reason tool_calls");
			CHECK(msg->find("content")->is_null(), "content is null for a pure tool call");
			const JsonValue *tcs = msg->find("tool_calls");
			CHECK(tcs && tcs->as_array().size() == 1u && tool_call_ok(tcs->as_array()[0]),
			      "one schema-valid tool call: " + http_body(r));
		}
		/* 2. Named function, streaming: one complete tool_calls delta + finish_reason tool_calls. */
		{
			SseSummary s = summarize_sse(post_chat(port, req(R"({"type":"function","function":{"name":"get_time"}})",
									 R"(,"stream":true,"parallel_tool_calls":false)")));
			CHECK(s.done && s.finish == "tool_calls" && s.tool_calls.size() == 1u &&
				      s.tool_calls[0].find("index")->as_int(-1) == 0 && tool_call_ok(s.tool_calls[0], "get_time") &&
				      s.content.empty(),
			      "streamed named tool call");
		}
		/* 3. Required with parallel calls allowed: every completed call is valid. */
		{
			JsonValue j = parse_resp_json(post_chat(port, req(R"("required")", R"(,"max_tokens":160)")));
			const JsonValue *chp = first_choice(j);
			CHECK(chp && chp->find("message") && chp->find("finish_reason"), "parallel tool calls response shape");
			const std::string fr = chp->find("finish_reason")->as_string();
			const JsonValue *tcs = chp->find("message")->find("tool_calls");
			CHECK((fr == "tool_calls" || fr == "length") && tcs && !tcs->as_array().empty(), "parallel tool calls");
			for (const JsonValue &tc : tcs->as_array())
				CHECK(tool_call_ok(tc), "parallel tool call valid");
		}
		/* 4. Multi-turn: assistant tool_calls + tool result in history. */
		{
			std::string body = std::string(R"({"model":"q3-tools","messages":[{"role":"system","content":"Be brief."},)"
				R"({"role":"user","content":"Weather in Rome?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1",)"
				R"("type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},)"
				R"({"role":"tool","tool_call_id":"call_1","content":"{\"temp\":21}"}],)") + no_think +
				R"(,"temperature":0,"max_tokens":96,"parallel_tool_calls":false,"tool_choice":"required","tools":)" +
				kTestTools + "}";
			std::string r = post_chat(port, body);
			JsonValue j = parse_resp_json(r);
			const JsonValue *chp = first_choice(j);
			const JsonValue *tcs = (chp && chp->find("message")) ? chp->find("message")->find("tool_calls") : nullptr;
			CHECK(r.find("200 OK") != std::string::npos && tcs && tcs->is_array() && !tcs->as_array().empty() &&
				      tool_call_ok(tcs->as_array()[0]),
			      "multi-turn tool conversation: " + http_body(r));
		}
		/* 5. tool_choice "none": plain completion, no tool parsing. */
		{
			JsonValue j = parse_resp_json(post_chat(port, req(R"("none")", "")));
			const JsonValue *chp = first_choice(j);
			CHECK(chp && chp->find("message") && chp->find("finish_reason"), "tool_choice none response shape");
			CHECK(!chp->find("message")->find("tool_calls") && chp->find("finish_reason")->as_string() != "tool_calls",
			      "tool_choice none yields no tool calls");
		}
		/* 5b. tool_choice "auto" + response_format: either schema-valid tool calls or schema-valid JSON content. */
		{
			const std::string extra = R"(,"max_tokens":256,"response_format":{"type":"json_schema","json_schema":{"name":"pick","schema":)" +
						  std::string(kTestSchema) + "}}";
			std::string r = post_chat(port, req(R"("auto")", extra));
			JsonValue j = parse_resp_json(r);
			const JsonValue *chp = first_choice(j);
			CHECK(r.find("200 OK") != std::string::npos && chp && chp->find("message") && chp->find("finish_reason"),
			      "auto + response_format: " + http_body(r));
			const JsonValue *tcs = chp->find("message")->find("tool_calls");
			const std::string fr = chp->find("finish_reason")->as_string();
			bool ok = false;
			if (fr == "tool_calls" && tcs && tcs->is_array() && !tcs->as_array().empty()) {
				ok = true;
				for (const JsonValue &tc : tcs->as_array())
					ok = ok && tool_call_ok(tc);
			} else {
				ok = fr == "stop" && schema_output_ok(first_content(j));
			}
			CHECK(ok, "auto + response_format yields valid tool calls or schema JSON: " + http_body(r));
		}
		/* 5c. Thinking left at the default: a forced call still comes out, with null content. */
		{
			const std::string body = std::string(R"({"model":"q3-tools","messages":[{"role":"user","content":"Weather in Paris?"}],)") +
						 R"("temperature":0,"max_tokens":512,"parallel_tool_calls":false,"tool_choice":"required","tools":)" +
						 kTestTools + "}";
			std::string r = post_chat(port, body);
			JsonValue j = parse_resp_json(r);
			const JsonValue *chp = first_choice(j);
			const JsonValue *msg = chp ? chp->find("message") : nullptr;
			const JsonValue *tcs = msg ? msg->find("tool_calls") : nullptr;
			CHECK(chp && msg && chp->find("finish_reason")->as_string() == "tool_calls" && tcs && tcs->as_array().size() == 1u &&
				      tool_call_ok(tcs->as_array()[0]) && msg->find("content") && msg->find("content")->is_null(),
			      "default-thinking forced tool call: " + http_body(r));
			SseSummary s = summarize_sse(post_chat(port, body.substr(0, body.size() - 1u) + R"(,"stream":true})"));
			CHECK(s.done && s.finish == "tool_calls" && s.tool_calls.size() == 1u && tool_call_ok(s.tool_calls[0]) &&
				      s.content.empty(),
			      "default-thinking streamed forced call carries no whitespace content: '" + s.content + "'");
		}
		/* 6. Validation errors. */
		{
			auto expect400 = [&](const std::string &body, const char *needle) -> bool {
				std::string r = post_chat(port, body);
				return r.find("400 Bad Request") != std::string::npos && http_body(r).find(needle) != std::string::npos;
			};
			const std::string base = R"({"model":"q3-tools","messages":[{"role":"user","content":"x"}])";
			CHECK(expect400(base + R"(,"tools":{}})", "'tools' must be an array"), "tools must be an array");
			CHECK(expect400(base + R"(,"tools":)" + kTestTools + R"(,"tool_choice":{"type":"function","function":{"name":"nope"}}})",
					"unknown function"),
			      "unknown named function");
			CHECK(expect400(base + R"(,"tool_choice":"required"})", "required"), "required without tools");
			CHECK(expect400(R"({"model":"q3-tools","messages":[{"role":"assistant","tool_calls":[{"function":{}}]}]})", "name"),
			      "malformed message tool_calls");
			CHECK(expect400(base + R"(,"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":)"
						 R"({"type":"object","properties":{"a":{"type":"array","uniqueItems":true}}}}}]})",
					"uniqueItems"),
			      "unsupported tool parameter schema");
			CHECK(expect400(base + R"(,"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":)"
						 R"({"type":"object","properties":{"s":{"type":"string","pattern":"(a)\\1"}}}}}]})",
					"backreference"),
			      "unsupported tool parameter regex backreference");
			CHECK(expect400(base + R"(,"tools":)" + kTestTools + R"(,"parallel_tool_calls":"false"})", "parallel_tool_calls"),
			      "non-boolean parallel_tool_calls");
		}
		/* 6b. Hermes tool call with expanded parameter schema (pattern, fractional bounds, multipleOf, patternProperties, dependentRequired, if/then/else). */
		{
			const std::string exp_tools = R"([{"type":"function","function":{"name":"submit","parameters":{
				"type":"object",
				"properties":{
					"code":{"type":"string","pattern":"^[a-z]{2}[0-9]{2}$"},
					"ratio":{"type":"number","exclusiveMinimum":0.25,"maximum":1.25,"multipleOf":0.25},
					"kind":{"enum":["a","b"]},
					"extra":{"type":"integer","minimum":1,"maximum":5},
					"dep":{"type":"integer","minimum":1,"maximum":5}
				},
				"required":["code","ratio","kind"],
				"patternProperties":{"^k_[a-z]$":{"type":"integer","minimum":0,"maximum":3}},
				"dependentRequired":{"extra":["dep"]},
				"maxProperties":6,
				"if":{"properties":{"kind":{"const":"a"}},"required":["kind"]},
				"then":{"required":["extra"]},
				"else":{"properties":{"extra":{"type":"integer","minimum":1,"maximum":2}}}
			}}}])";
			const std::string body = R"({"model":"q3-tools","messages":[{"role":"user","content":"Submit."}],"max_tokens":512,"temperature":0,)" +
						 no_think + R"(,"parallel_tool_calls":false,"tool_choice":"required","tools":)" + exp_tools + "}";
			const std::string r = post_chat(port, body);
			CHECK(r.find("200 OK") != std::string::npos, "hermes expanded tool call succeeds: " + http_body(r));
			JsonValue j = parse_resp_json(r);
			const JsonValue *chp = first_choice(j);
			const JsonValue *tcs = (chp && chp->find("message")) ? chp->find("message")->find("tool_calls") : nullptr;
			CHECK(chp && chp->find("finish_reason") && chp->find("finish_reason")->as_string() == "tool_calls" &&
				      tcs && tcs->as_array().size() == 1u,
			      "hermes expanded tool call finishes cleanly: " + http_body(r));
			JsonValue args;
			const std::string astr = tcs ? tcs->as_array()[0].find("function")->find("arguments")->as_string() : "";
			CHECK(json_parse(astr, args) == 0 && args.is_object(), "hermes expanded tool args parse: " + astr);
			const JsonValue *code = args.find("code"), *ratio = args.find("ratio"), *kind = args.find("kind"),
					*extra = args.find("extra"), *dep = args.find("dep");
			const bool code_ok = code && code->is_string() && code->as_string().size() == 4u &&
					     code->as_string()[0] >= 'a' && code->as_string()[0] <= 'z' &&
					     code->as_string()[2] >= '0' && code->as_string()[2] <= '9';
			const double rv = ratio && ratio->is_number() ? ratio->as_double() : -1.0;
			const bool ratio_ok = ratio && ratio->is_number() && rv > 0.25 && rv <= 1.25 &&
					      std::fabs(rv * 4.0 - std::round(rv * 4.0)) < 1e-9;
			const bool cond_ok = kind && kind->is_string() &&
					     (kind->as_string() == "a" ? (extra != nullptr) : true) &&
					     (!extra || dep != nullptr);
			CHECK(code_ok && ratio_ok && cond_ok, "hermes expanded tool args satisfy schema: " + astr);
		}
		CHECK(metric_u64(port, "cinder_serve_tool_calls_total") >= 3u, "tool call counter");
		srv.stop();
	}
	/* 7. Qwen XML family (qwen35): required call parsed into typed JSON arguments. */
	{
		CinderServer srv;
		std::string err;
		CHECK(srv.start(constrained_server_opts(q35_dir, "q35-tools"), &err) == 0, err.c_str());
		CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t port = srv.bound_port();
		for (bool stream : {false, true}) {
			std::string body = std::string(R"({"model":"q35-tools","messages":[{"role":"user","content":"Time?"}],)") + no_think +
					   R"(,"temperature":0,"max_tokens":96,"parallel_tool_calls":false,"tool_choice":"required","tools":)" +
					   kTestTools + (stream ? R"(,"stream":true})" : "}");
			std::string r = post_chat(port, body);
			if (stream) {
				SseSummary s = summarize_sse(r);
				CHECK(s.done && s.finish == "tool_calls" && s.tool_calls.size() == 1u && tool_call_ok(s.tool_calls[0]),
				      "qwen xml streamed tool call");
			} else {
				JsonValue j = parse_resp_json(r);
				const JsonValue *chp = first_choice(j);
				const JsonValue *tcs = (chp && chp->find("message")) ? chp->find("message")->find("tool_calls") : nullptr;
				CHECK(chp && chp->find("finish_reason") && chp->find("finish_reason")->as_string() == "tool_calls" && tcs &&
					      tcs->as_array().size() == 1u && tool_call_ok(tcs->as_array()[0]),
				      "qwen xml tool call: " + http_body(r));
			}
		}
		/* Thinking at the default, sampled: some calls follow a reasoning block; every finished call has no content. */
		size_t calls_done = 0u, after_reasoning = 0u;
		for (int seed = 1; seed <= 12; seed++) {
			const std::string sb = std::string(R"({"model":"q35-tools","messages":[{"role":"user","content":"Weather in Paris?"}],)") +
					       R"("temperature":1.0,"seed":)" + std::to_string(seed) +
					       R"(,"max_tokens":256,"parallel_tool_calls":false,"tool_choice":"required","tools":)" + kTestTools;
			JsonValue sj = parse_resp_json(post_chat(port, sb + "}"));
			const JsonValue *sc = first_choice(sj);
			const JsonValue *sm = sc ? sc->find("message") : nullptr;
			CHECK(sc && sm && sc->find("finish_reason"), "sampled forced call response shape");
			const std::string fr = sc->find("finish_reason")->as_string();
			if (fr == "tool_calls") {
				const JsonValue *stc = sm->find("tool_calls");
				CHECK(stc && stc->as_array().size() == 1u && tool_call_ok(stc->as_array()[0]) && sm->find("content") &&
					      sm->find("content")->is_null(),
				      "sampled forced call (seed " + std::to_string(seed) + "): " + json_stringify(sj));
				calls_done++;
				const JsonValue *rc = sm->find("reasoning_content");
				after_reasoning += (rc && rc->is_string() && !rc->as_string().empty()) ? 1u : 0u;
			} else {
				CHECK(fr == "length", "a forced call only ends without a call at max_tokens: " + fr);
			}
			SseSummary ss = summarize_sse(post_chat(port, sb + R"(,"stream":true})"));
			CHECK(ss.done && (ss.finish == "length" ||
					  (ss.finish == "tool_calls" && ss.tool_calls.size() == 1u && tool_call_ok(ss.tool_calls[0]) &&
					   ss.content.empty())),
			      "sampled streamed forced call (seed " + std::to_string(seed) + "): finish=" + ss.finish + " content='" +
				      ss.content + "'");
		}
		CHECK(calls_done >= 2u && after_reasoning >= 1u,
		      "sampled forced calls must include calls after a reasoning block: calls=" + std::to_string(calls_done) +
			      " after_reasoning=" + std::to_string(after_reasoning));
		/* auto + json_object: a JSON answer is never split into tool calls, even when its strings quote tool-call markup. */
		for (int seed = 1; seed <= 12; seed++) {
			const std::string ab = std::string(R"({"model":"q35-tools","messages":[{"role":"user","content":"Weather in Paris?"}],)") +
					       R"("temperature":1.0,"seed":)" + std::to_string(seed) +
					       R"(,"max_tokens":256,"tool_choice":"auto","response_format":{"type":"json_object"},"tools":)" + kTestTools + "}";
			JsonValue aj = parse_resp_json(post_chat(port, ab));
			const JsonValue *ac = first_choice(aj);
			const JsonValue *am = ac ? ac->find("message") : nullptr;
			CHECK(ac && am && ac->find("finish_reason"), "auto + json_object response shape");
			const std::string afr = ac->find("finish_reason")->as_string();
			const JsonValue *atc = am->find("tool_calls");
			bool ok = afr == "length";
			if (afr == "tool_calls") {
				ok = atc && atc->is_array() && !atc->as_array().empty() && am->find("content") && am->find("content")->is_null();
				for (size_t k = 0; ok && k < atc->as_array().size(); k++)
					ok = tool_call_ok(atc->as_array()[k]);
			} else if (afr == "stop") {
				JsonValue parsed;
				ok = !atc && json_parse(first_content(aj), parsed) == 0 && parsed.is_object();
			}
			CHECK(ok, "auto + json_object (seed " + std::to_string(seed) + "): " + json_stringify(aj));
		}
		/* 7b. Qwen XML tool call with raw pattern + nested schema expansion, plus 400 for backreference. */
		{
			const std::string qxml_tools = R"([{"type":"function","function":{"name":"submit","parameters":{
				"type":"object",
				"properties":{
					"code":{"type":"string","pattern":"^[a-z]{2}-[0-9]{2}$"},
					"meta":{"type":"object","properties":{"n":{"type":"number","minimum":0.5,"maximum":1.5,"multipleOf":0.5}},"required":["n"]}
				},
				"required":["code","meta"]
			}}}])";
			const std::string body = R"({"model":"q35-tools","messages":[{"role":"user","content":"Submit."}],"max_tokens":512,"temperature":0,)" +
						 no_think + R"(,"parallel_tool_calls":false,"tool_choice":"required","tools":)" + qxml_tools + "}";
			const std::string r = post_chat(port, body);
			CHECK(r.find("200 OK") != std::string::npos, "qwen xml pattern tool call succeeds: " + http_body(r));
			JsonValue j = parse_resp_json(r);
			const JsonValue *chp = first_choice(j);
			const JsonValue *tcs = (chp && chp->find("message")) ? chp->find("message")->find("tool_calls") : nullptr;
			CHECK(chp && chp->find("finish_reason") && chp->find("finish_reason")->as_string() == "tool_calls" &&
				      tcs && tcs->as_array().size() == 1u,
			      "qwen xml pattern tool call finishes cleanly: " + http_body(r));
			JsonValue args;
			const std::string astr = tcs ? tcs->as_array()[0].find("function")->find("arguments")->as_string() : "";
			CHECK(json_parse(astr, args) == 0 && args.is_object(), "qwen xml pattern args parse: " + astr);
			const JsonValue *code = args.find("code"), *meta = args.find("meta");
			const JsonValue *mn = (meta && meta->is_object()) ? meta->find("n") : nullptr;
			const bool code_ok = code && code->is_string() && code->as_string().size() == 5u && code->as_string()[2] == '-';
			const bool meta_ok = mn && mn->is_number() && mn->as_double() >= 0.5 && mn->as_double() <= 1.5;
			CHECK(code_ok && meta_ok, "qwen xml pattern + nested multipleOf args satisfy schema: " + astr);

			const std::string bad_body = R"({"model":"q35-tools","messages":[{"role":"user","content":"x"}],"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string","pattern":"(a)\\1"}}}}}]})";
			const std::string br = post_chat(port, bad_body);
			CHECK(br.find("400 Bad Request") != std::string::npos && http_body(br).find("backreference") != std::string::npos,
			      "qwen xml tool call rejects regex backreference with 400: " + http_body(br));

			const std::string unsup_body = R"({"model":"q35-tools","messages":[{"role":"user","content":"x"}],"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"string"}},"dependentRequired":{"a":["b"]}}}}]})";
			const std::string ur = post_chat(port, unsup_body);
			CHECK(ur.find("400 Bad Request") != std::string::npos && http_body(ur).find("dependentRequired") != std::string::npos,
			      "qwen xml tool call rejects unsupported root keyword with 400: " + http_body(ur));
		}
		srv.stop();
	}
	std::printf("[PASS] serve_tool_calls (hermes + qwen-xml, required/named/parallel, SSE, multi-turn, none, 400s)\n");
}

/* Thrown from a constraint callback to model an abrupt exit in the middle of a draft window. */
struct InjectedWindowAbort {};

/*
 * Legal tokens alternate parity with the number of accepted tokens, so legality depends on the whole accepted
 * history: a draft token that is never rolled back, or a token accepted twice, corrupts every later mask.
 */
struct ParityConstraint final : TokenConstraint {
	std::vector<int32_t> accepted;
	size_t               saved                = 0u;
	uint32_t             saves                = 0u;
	uint32_t             restores             = 0u;
	bool                 held                 = false; /* between save_checkpoint() and restore_checkpoint() */
	uint32_t             abort_on_held_accept = 0u;    /* n > 0: throw from the n-th accept made while held */
	uint32_t             held_accepts         = 0u;

	void mask_logits(float *logits, uint32_t vocab_size) override
	{
		for (uint32_t i = 0; i < vocab_size; i++) {
			if ((i & 1u) != (accepted.size() & 1u))
				logits[i] = -std::numeric_limits<float>::infinity();
		}
	}
	bool accept_token(int32_t token_id) override
	{
		if (held && abort_on_held_accept != 0u && ++held_accepts == abort_on_held_accept)
			throw InjectedWindowAbort{};
		if ((static_cast<uint32_t>(token_id) & 1u) != (accepted.size() & 1u))
			return false;
		accepted.push_back(token_id);
		return true;
	}
	void save_checkpoint() override
	{
		saved = accepted.size();
		saves++;
		held = true;
	}
	void restore_checkpoint() override
	{
		accepted.resize(saved);
		restores++;
		held = false;
	}
};

/* The tiny native-MTP engine on CPU: slot 0 drafts three tokens per round. */
EngineOptions constrained_mtp_options(const fs::path &mtp_dir)
{
	EngineOptions opts;
	opts.model_path    = mtp_dir.string();
	opts.mode          = ExecMode::Speculative;
	opts.draft_mode    = DraftMode::Mtp;
	opts.target_gpu    = GpuChoice::Cpu;
	opts.draft_gpu     = GpuChoice::Cpu;
	opts.draft_tokens  = 3u;
	opts.wire_f32      = true;
	opts.context_len   = 64u;
	opts.prefill_chunk = 4u;
	opts.temperature   = 0.0f;
	return opts;
}

/* Constrained requests draft speculatively: one checkpoint per round, rolled back to exactly the emitted tokens. */
void check_constrained_speculation_rollback(const fs::path &mtp_dir)
{
	const EngineOptions opts = constrained_mtp_options(mtp_dir);
	GenerateRequest req;
	req.prompt_ids = {1, 2, 3, 4, 5, 6};
	req.max_tokens = 14u;
	std::string err;

	/* The same constrained request decoded one token at a time is the reference. */
	RunStats ref;
	{
		EngineOptions ref_opts = opts;
		ref_opts.mode = ExecMode::SingleCpu;
		DualGpuEngine ref_eng;
		CHECK(ref_eng.init(ref_opts, &err) == 0, err.c_str());
		GenerateRequest r = req;
		r.constraint      = std::make_shared<ParityConstraint>();
		CHECK(ref_eng.generate(r, ref, nullptr, &err) == 0, err.c_str());
		ref_eng.shutdown();
	}
	CHECK(ref.generated_ids.size() >= 4u, "reference constrained run must produce several tokens");

	DualGpuEngine eng;
	CHECK(eng.init(opts, &err) == 0, err.c_str());
	RunStats plain;
	CHECK(eng.generate(req, plain, nullptr, &err) == 0, err.c_str());
	CHECK(plain.spec_drafted > 0u, "unconstrained request uses MTP speculation");

	GenerateRequest constrained = req;
	auto pc                     = std::make_shared<ParityConstraint>();
	constrained.constraint      = pc;
	RunStats sc;
	CHECK(eng.generate(constrained, sc, nullptr, &err) == 0, err.c_str());
	CHECK(sc.spec_rounds > 0u && sc.spec_drafted > 0u,
	      "constrained request must take the speculative path: rounds=" + std::to_string(sc.spec_rounds) +
		      " drafted=" + std::to_string(sc.spec_drafted));
	CHECK(sc.generated_ids == ref.generated_ids, "speculative constrained tokens must equal the non-speculative run");
	for (size_t i = 0; i < sc.generated_ids.size(); i++)
		CHECK((static_cast<uint32_t>(sc.generated_ids[i]) & 1u) == (i & 1u),
		      "token " + std::to_string(i) + " must respect the mask (draft and verify rows are both masked)");
	CHECK(pc->accepted == sc.generated_ids,
	      "after every rollback the constraint must hold exactly the emitted tokens");
	CHECK(pc->saves == sc.spec_rounds && pc->restores == pc->saves,
	      "one checkpoint saved and restored per speculative round: saves=" + std::to_string(pc->saves) +
		      " restores=" + std::to_string(pc->restores) + " rounds=" + std::to_string(sc.spec_rounds));
	eng.shutdown();
	std::printf("[PASS] constrained speculation rollback (MTP, CPU): rounds=%llu drafted=%llu accepted=%llu\n",
		    static_cast<unsigned long long>(sc.spec_rounds), static_cast<unsigned long long>(sc.spec_drafted),
		    static_cast<unsigned long long>(sc.spec_accepted));
}

/*
 * An abrupt exit in the middle of a draft window must not strand the constraint advanced over unemitted drafts with its
 * checkpoint still held. No engine option makes a draft step fail (the KV limit clamps every window and the backends
 * only reject arguments the scheduler never builds), so the exit is injected from the constraint callback: it leaves
 * the round between save_checkpoint() and restore_checkpoint() by the same route a failed draft step takes.
 */
void check_constrained_speculation_aborted_window(const fs::path &mtp_dir)
{
	DualGpuEngine eng;
	std::string   err;
	CHECK(eng.init(constrained_mtp_options(mtp_dir), &err) == 0, err.c_str());

	auto pc                  = std::make_shared<ParityConstraint>();
	pc->abort_on_held_accept = 2u; /* the second draft of the first window */
	std::vector<int32_t> emitted;
	bool                 done = false;
	BatchSubmitItem      item{};
	item.req.prompt_ids = {1, 2, 3, 4, 5, 6};
	item.req.max_tokens = 14u;
	item.req.constraint = pc;
	item.on_token       = [&](int32_t id, const std::string &) { emitted.push_back(id); };
	item.on_done        = [&](int, const RunStats &, const std::string &) { done = true; };
	CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit the constrained request");

	bool        aborted = false;
	std::string step_err;
	try {
		for (int guard = 0; !done; guard++) {
			CHECK(guard < 200, "the request neither finished nor reached a draft window");
			(void)eng.step_batch(&step_err);
		}
	} catch (const InjectedWindowAbort &) {
		aborted = true;
	}
	CHECK(aborted, "the first draft window must be aborted by the injected fault");
	CHECK(pc->saves == 1u && pc->restores == 1u && !pc->held,
	      "the aborted window must still rewind its checkpoint: saves=" + std::to_string(pc->saves) +
		      " restores=" + std::to_string(pc->restores) + (pc->held ? " (still held)" : " (released)"));
	CHECK(emitted.size() == 1u && pc->accepted == emitted,
	      "the constraint must hold exactly the emitted tokens, not the drafts: accepted=" +
		      std::to_string(pc->accepted.size()) + " emitted=" + std::to_string(emitted.size()));

	/* The aborted request is torn down like any cancelled one. */
	eng.cancel_all_batch_requests();
	for (int guard = 0; !done; guard++) {
		CHECK(guard < 50, "a cancel must finish the aborted request");
		(void)eng.step_batch(&step_err);
	}
	CHECK(eng.batch_status().active_slots == 0u, "no slot may stay active after the cancel");
	eng.shutdown();
	std::printf("[PASS] constrained speculation aborted window: checkpoint rewound (saves=%u restores=%u, %zu token emitted)\n",
		    pc->saves, pc->restores, emitted.size());
}

/* A second client arriving mid-speculation moves a grammar-constrained request to batched decode without losing its state. */
void check_constrained_speculation_switch(const fs::path &json_dir)
{
	EngineOptions opts;
	opts.model_path     = json_dir.string();
	opts.mode           = ExecMode::Speculative;
	opts.draft_mode     = DraftMode::Mtp;
	opts.target_gpu     = GpuChoice::Cpu;
	opts.draft_gpu      = GpuChoice::Cpu;
	opts.draft_tokens   = 2u;
	opts.wire_f32       = true;
	opts.context_len    = 512u;
	opts.prefill_chunk  = 8u;
	opts.max_batch_size = 2u;
	opts.temperature    = 0.0f;
	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());
	const auto trie = TokenTrie::build(eng.tokenizer());
	JsonValue schema;
	CHECK(json_parse(kTestSchema, schema, &err) == 0, err.c_str());
	auto grammar = std::make_shared<Grammar>();
	CHECK(build_json_schema_grammar(schema, *grammar, &err) == 0, err.c_str());

	struct Client {
		bool        done = false;
		int         rc   = 0;
		RunStats    stats;
		std::string text;
	};
	Client first, second;
	auto make_item = [&](Client &c) {
		BatchSubmitItem item{};
		item.req.prompt_ids = {1, 2, 3, 4, 5, 6};
		item.req.max_tokens = 96u;
		item.req.constraint = std::make_shared<GrammarConstraint>(grammar, trie);
		item.on_token       = [&c, &eng](int32_t id, const std::string &piece) {
			if (!eng.tokenizer().is_eos(id))
				c.text += piece;
		};
		item.on_done = [&c](int rc, const RunStats &st, const std::string &) {
			c.done  = true;
			c.rc    = rc;
			c.stats = st;
		};
		return item;
	};

	CHECK(eng.submit_batch_request(make_item(first)) == 0, "submit first client");
	std::string step_err;
	for (int guard = 0; eng.batch_status().decoding_slots == 0u && !first.done; guard++) {
		CHECK(guard < 200, "first client never reached decode");
		(void)eng.step_batch(&step_err);
	}
	for (int i = 0; i < 2; i++)
		(void)eng.step_batch(&step_err);
	CHECK(!first.done && eng.batch_status().spec_mode_active,
	      "first client must still be decoding in solo speculative mode when the second arrives");

	CHECK(eng.submit_batch_request(make_item(second)) == 0, "submit second client");
	for (int guard = 0; !(first.done && second.done); guard++) {
		CHECK(guard < 4000, "clients did not finish: " + step_err);
		(void)eng.step_batch(&step_err);
	}
	CHECK(first.rc == 0 && second.rc == 0, "both clients finish cleanly: " + step_err);
	CHECK(schema_output_ok(first.text), "first client (speculative then batched) output: " + first.text);
	CHECK(schema_output_ok(second.text), "second client (batched) output: " + second.text);
	CHECK(first.stats.spec_rounds >= 1u, "first client speculated before the switch");
	CHECK(second.stats.spec_drafted == 0u, "the second client never takes the solo speculative path");
	eng.shutdown();
	std::printf("[PASS] constrained speculation switches to batched decode (first: %llu rounds, both schema-valid)\n",
		    static_cast<unsigned long long>(first.stats.spec_rounds));
}

void test_constrained_requests_use_speculation(const fs::path &tmp_root)
{
	fs::path mtp_dir = tmp_root / "q35_mtp_constrained";
	create_tiny_qwen35_mtp_dir(mtp_dir);
	check_constrained_speculation_rollback(mtp_dir);
	check_constrained_speculation_aborted_window(mtp_dir);

	fs::path json_dir = tmp_root / "q35_mtp_json";
	create_tiny_qwen35_mtp_dir(json_dir, /*json_vocab=*/true);
	check_constrained_speculation_switch(json_dir);

	/* Over HTTP: response_format json_schema and tool_choice required run speculatively and stay schema-valid. */
	ServerOptions so = constrained_server_opts(json_dir, "q35-mtp");
	so.engine.mode           = ExecMode::Speculative;
	so.engine.draft_mode     = DraftMode::Mtp;
	so.engine.target_gpu     = GpuChoice::Cpu;
	so.engine.draft_gpu      = GpuChoice::Cpu;
	so.engine.draft_tokens   = 2u;
	so.engine.wire_f32       = true;
	so.engine.max_batch_size = 2u;
	CinderServer srv;
	std::string err;
	CHECK(srv.start(so, &err) == 0, err.c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port        = srv.bound_port();
	const std::string no_think = R"("chat_template_kwargs":{"enable_thinking":false})";
	const std::string schema_body =
		std::string(R"({"model":"q35-mtp","messages":[{"role":"user","content":"Pick a color."}],"max_tokens":512,)") +
		R"("temperature":0,)" + no_think +
		R"(,"response_format":{"type":"json_schema","json_schema":{"name":"pick","strict":true,"schema":)" +
		kTestSchema + "}}}";
	const std::string tool_body =
		std::string(R"({"model":"q35-mtp","messages":[{"role":"user","content":"Time?"}],)") + no_think +
		R"(,"temperature":0,"max_tokens":96,"parallel_tool_calls":false,"tool_choice":"required",)" +
		R"("tools":)" + kTestTools + "}";

	CHECK(metric_u64(port, "cinder_serve_spec_drafted_total") == 0u, "no draft before the first request");
	{
		const std::string r = post_chat(port, schema_body);
		CHECK(r.find("200 OK") != std::string::npos, "json_schema request must succeed: " + http_body(r));
		CHECK(schema_output_ok(first_content(parse_resp_json(r))),
		      "json_schema content must satisfy the schema: " + http_body(r));
	}
	const uint64_t drafted_after_schema = metric_u64(port, "cinder_serve_spec_drafted_total");
	CHECK(drafted_after_schema > 0u, "a json_schema request must draft speculatively");
	{
		const std::string r = post_chat(port, tool_body);
		CHECK(r.find("200 OK") != std::string::npos, "tool_choice required request must succeed: " + http_body(r));
		JsonValue j          = parse_resp_json(r);
		const JsonValue *chp = first_choice(j);
		const JsonValue *msg = chp ? chp->find("message") : nullptr;
		const JsonValue *tcs = msg ? msg->find("tool_calls") : nullptr;
		CHECK(chp && chp->find("finish_reason") && chp->find("finish_reason")->as_string() == "tool_calls" && tcs &&
			      tcs->as_array().size() == 1u && tool_call_ok(tcs->as_array()[0]),
		      "tool_choice required call must be schema-valid: " + http_body(r));
	}
	CHECK(metric_u64(port, "cinder_serve_spec_drafted_total") > drafted_after_schema,
	      "a tool_choice required request must draft speculatively");

	/* Two concurrent clients: the later arrival moves the earlier request to batched decode. */
	std::string resp_a, resp_b;
	std::thread ta([&]() { resp_a = post_chat(port, schema_body); });
	std::thread tb([&]() { resp_b = post_chat(port, schema_body); });
	ta.join();
	tb.join();
	for (const std::string *r : {&resp_a, &resp_b}) {
		CHECK(r->find("200 OK") != std::string::npos, "concurrent json_schema request must succeed: " + http_body(*r));
		CHECK(schema_output_ok(first_content(parse_resp_json(*r))),
		      "concurrent json_schema content must satisfy the schema: " + http_body(*r));
	}
	CHECK(metric_u64(port, "cinder_serve_constrained_requests_total") >= 4u, "all four requests were constrained");
	srv.stop();
	std::printf("[PASS] constrained_requests_use_speculation (MTP spec mode, CPU: rollback, aborted window, batched switch, "
		    "json_schema + tool_choice over HTTP, 2 concurrent clients)\n");
}

/* ---- OpenAI sampling parity: frequency/presence penalties, logit_bias, logprobs ---- */

constexpr float kInf = std::numeric_limits<float>::infinity();

/* Reference log-softmax in double over the finite entries; every other entry is -inf. */
std::vector<double> ref_log_softmax(const std::vector<float> &lg)
{
	double mx = -std::numeric_limits<double>::infinity();
	for (float v : lg) {
		if (std::isfinite(v))
			mx = std::max(mx, static_cast<double>(v));
	}
	double sum = 0.0;
	for (float v : lg) {
		if (std::isfinite(v))
			sum += std::exp(static_cast<double>(v) - mx);
	}
	std::vector<double> out(lg.size(), -std::numeric_limits<double>::infinity());
	for (size_t i = 0; i < lg.size(); i++) {
		if (std::isfinite(lg[i]))
			out[i] = static_cast<double>(lg[i]) - mx - std::log(sum);
	}
	return out;
}

/* A grammar that only ever allows even token ids. */
struct EvenOnlyConstraint final : TokenConstraint {
	void mask_logits(float *logits, uint32_t vocab_size) override
	{
		for (uint32_t i = 1u; i < vocab_size; i += 2u)
			logits[i] = -kInf;
	}
	bool accept_token(int32_t) override { return true; }
	void save_checkpoint() override {}
	void restore_checkpoint() override {}
};

void test_sampling_penalties_unit()
{
	/* 1. logit -= freq * count + pres for every generated token, then logit += bias. */
	{
		std::vector<float> lg = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
		SamplingPenalties p;
		p.frequency_penalty = 0.5f;
		p.presence_penalty  = 0.25f;
		p.logit_bias        = {{0, 1.5f}, {4, -2.0f}, {3, 0.75f}};
		const std::unordered_map<int32_t, uint32_t> counts = {{1, 3u}, {3, 1u}};
		apply_sampling_penalties_and_bias(lg.data(), 5u, p, counts);
		const float want[5] = {2.5f, 0.25f, 3.0f, 4.0f, 3.0f};
		for (size_t i = 0; i < 5u; i++)
			CHECK(std::fabs(lg[i] - want[i]) < 1e-6f, "penalty arithmetic at id " + std::to_string(i));
	}
	/* 2. Without penalties or bias the row is untouched, whatever has been generated. */
	{
		std::vector<float> lg = {0.5f, -1.0f, 2.0f};
		const std::vector<float> orig = lg;
		apply_sampling_penalties_and_bias(lg.data(), 3u, SamplingPenalties{}, {{0, 5u}, {2, 1u}});
		CHECK(lg == orig, "default penalties must leave the logits bit-identical");
	}
	/* 3. Ids outside the vocabulary are ignored instead of writing out of bounds. */
	{
		std::vector<float> lg = {0.5f, -1.0f, 2.0f};
		const std::vector<float> orig = lg;
		SamplingPenalties p;
		p.frequency_penalty = 1.0f;
		p.logit_bias        = {{-1, 5.0f}, {3, 5.0f}, {100, 5.0f}};
		apply_sampling_penalties_and_bias(lg.data(), 3u, p, {{7, 2u}, {-4, 1u}});
		CHECK(lg == orig, "out-of-range ids must be ignored");
	}
	/* 4. A masked (-inf) logit stays -inf under any penalty or bias. */
	{
		std::vector<float> lg = {-kInf, 1.0f};
		SamplingPenalties p;
		p.frequency_penalty = 1.0f;
		p.logit_bias        = {{0, 100.0f}};
		apply_sampling_penalties_and_bias(lg.data(), 2u, p, {{0, 2u}});
		CHECK(lg[0] == -kInf && lg[1] == 1.0f, "-inf must stay -inf");
	}
	/* 5. Penalties run before the grammar mask, so a positive bias on a forbidden token cannot revive it. */
	{
		std::vector<float> lg(8, 0.0f);
		lg[2] = 1.0f;
		lg[3] = 0.5f;
		SamplingPenalties p;
		p.logit_bias = {{3, 100.0f}};
		apply_sampling_penalties_and_bias(lg.data(), 8u, p, {});
		CHECK(std::fabs(lg[3] - 100.5f) < 1e-4f, "bias is applied before the mask");
		EvenOnlyConstraint c;
		c.mask_logits(lg.data(), 8u);
		CHECK(lg[3] == -kInf, "mask_logits must override a positive logit_bias");
		CHECK(argmax_token(lg.data(), 8u) == 2, "the legal best token wins after masking");
	}
	std::printf("[PASS] sampling_penalties_unit (arithmetic, no-op, out-of-range, -inf, bias-vs-mask ordering)\n");
}

void test_sampling_validation_unit()
{
	const uint32_t V = 300u;
	auto verdict = [&](const SamplingPenalties &p, std::string &msg) {
		msg.clear();
		return validate_sampling_penalties(p, V, &msg);
	};
	std::string msg;
	{
		SamplingPenalties p;
		CHECK(verdict(p, msg) == 0, "defaults are valid");
		p.frequency_penalty = 2.0f;
		p.presence_penalty  = -2.0f;
		CHECK(verdict(p, msg) == 0, "the +-2.0 penalty boundaries are valid: " + msg);
		p.frequency_penalty = -2.0f;
		p.presence_penalty  = 2.0f;
		CHECK(verdict(p, msg) == 0, "the +-2.0 penalty boundaries are valid (swapped): " + msg);
		p.logit_bias.clear();
		for (int32_t i = 0; i < 256; i++)
			p.logit_bias.emplace_back(i, (i & 1) ? 100.0f : -100.0f);
		CHECK(verdict(p, msg) == 0, "256 entries with |bias| == 100 are valid: " + msg);
		p.logit_bias = {{0, 0.0f}, {static_cast<int32_t>(V) - 1, 1.0f}};
		CHECK(verdict(p, msg) == 0, "ids 0 and vocab-1 are valid: " + msg);
	}
	{
		SamplingPenalties p;
		p.frequency_penalty = 2.5f;
		CHECK(verdict(p, msg) == -EINVAL && msg.find("frequency_penalty") != std::string::npos,
		      "frequency_penalty 2.5 must be rejected: " + msg);
		p.frequency_penalty = -2.01f;
		CHECK(verdict(p, msg) == -EINVAL, "frequency_penalty -2.01 must be rejected");
		p.frequency_penalty = std::nanf("");
		CHECK(verdict(p, msg) == -EINVAL, "NaN frequency_penalty must be rejected");
		p.frequency_penalty = kInf;
		CHECK(verdict(p, msg) == -EINVAL, "inf frequency_penalty must be rejected");
	}
	{
		SamplingPenalties p;
		p.presence_penalty = -2.5f;
		CHECK(verdict(p, msg) == -EINVAL && msg.find("presence_penalty") != std::string::npos,
		      "presence_penalty -2.5 must be rejected: " + msg);
		p.presence_penalty = 2.0001f;
		CHECK(verdict(p, msg) == -EINVAL, "presence_penalty 2.0001 must be rejected");
		p.presence_penalty = -kInf;
		CHECK(verdict(p, msg) == -EINVAL, "-inf presence_penalty must be rejected");
	}
	{
		SamplingPenalties p;
		p.logit_bias = {{5, 100.5f}};
		CHECK(verdict(p, msg) == -EINVAL && msg.find("logit_bias") != std::string::npos,
		      "|bias| > 100 must be rejected: " + msg);
		p.logit_bias = {{5, std::nanf("")}};
		CHECK(verdict(p, msg) == -EINVAL, "NaN bias must be rejected");
		p.logit_bias = {{-1, 1.0f}};
		CHECK(verdict(p, msg) == -EINVAL && msg.find("logit_bias") != std::string::npos,
		      "negative token id must be rejected: " + msg);
		p.logit_bias = {{static_cast<int32_t>(V), 1.0f}};
		CHECK(verdict(p, msg) == -EINVAL, "token id == vocab_size must be rejected");
		p.logit_bias.clear();
		for (int32_t i = 0; i < 257; i++)
			p.logit_bias.emplace_back(i, 1.0f);
		CHECK(verdict(p, msg) == -EINVAL && msg.find("256") != std::string::npos,
		      "257 logit_bias entries must be rejected: " + msg);
	}
	/* top_logprobs is capped at 20 and only valid while logprobs are on. */
	{
		auto lp_verdict = [&](bool include, uint32_t top, std::string &m) {
			m.clear();
			return validate_logprobs_request(include, top, &m);
		};
		CHECK(lp_verdict(false, 0u, msg) == 0 && lp_verdict(true, 0u, msg) == 0 && lp_verdict(true, 20u, msg) == 0,
		      "logprobs off, on, and on with top_logprobs == 20 are valid: " + msg);
		CHECK(lp_verdict(true, 21u, msg) == -EINVAL && msg.find("top_logprobs") != std::string::npos,
		      "top_logprobs 21 must be rejected: " + msg);
		CHECK(lp_verdict(false, 1u, msg) == -EINVAL && msg.find("logprobs") != std::string::npos,
		      "top_logprobs without logprobs must be rejected: " + msg);
		CHECK(lp_verdict(false, 21u, msg) == -EINVAL, "top_logprobs 21 without logprobs must be rejected");
	}
	std::printf("[PASS] sampling_validation_unit (caps, boundaries, NaN/inf, ids)\n");
}

void test_sampling_logprob_unit()
{
	/* 1. Exact log-softmax of the chosen token and the sorted top-k against a double reference. */
	{
		const uint32_t V = 300u;
		std::mt19937 rng(12345u);
		std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
		std::vector<float> lg(V);
		for (float &v : lg)
			v = dist(rng);
		const std::vector<double> ref = ref_log_softmax(lg);
		const TokenLogprob lp         = compute_token_logprob(lg.data(), V, 17, 5u);
		CHECK(lp.token_id == 17, "token id echoed");
		CHECK(std::fabs(static_cast<double>(lp.logprob) - ref[17]) < 1e-5, "chosen logprob matches log_softmax");
		CHECK(lp.top.size() == 5u, "top_k entries returned: " + std::to_string(lp.top.size()));

		std::vector<int32_t> order(V);
		for (uint32_t i = 0; i < V; i++)
			order[i] = static_cast<int32_t>(i);
		std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
			return lg[static_cast<size_t>(a)] != lg[static_cast<size_t>(b)]
				       ? lg[static_cast<size_t>(a)] > lg[static_cast<size_t>(b)]
				       : a < b;
		});
		for (size_t k = 0; k < lp.top.size(); k++) {
			CHECK(lp.top[k].first == order[k], "top[" + std::to_string(k) + "] is the k-th most likely token");
			CHECK(std::fabs(static_cast<double>(lp.top[k].second) - ref[static_cast<size_t>(order[k])]) < 1e-5,
			      "top logprob matches log_softmax");
			if (k > 0u)
				CHECK(lp.top[k].second <= lp.top[k - 1u].second, "top is sorted descending");
		}
	}
	/* 2. top_k == 0 keeps only the chosen token; top_k beyond the vocabulary returns every finite token. */
	{
		std::vector<float> lg = {0.5f, 1.5f, -0.5f, 2.5f};
		const std::vector<double> ref = ref_log_softmax(lg);
		TokenLogprob none = compute_token_logprob(lg.data(), 4u, 1, 0u);
		CHECK(none.top.empty() && std::fabs(static_cast<double>(none.logprob) - ref[1]) < 1e-6,
		      "top_k 0 returns no alternatives but the chosen logprob");
		TokenLogprob all = compute_token_logprob(lg.data(), 4u, 3, 99u);
		CHECK(all.top.size() == 4u && all.top[0].first == 3 && all.top[3].first == 2, "top_k > vocab returns all");
		double mass = 0.0;
		for (const auto &t : all.top)
			mass += std::exp(static_cast<double>(t.second));
		CHECK(std::fabs(mass - 1.0) < 1e-6, "probabilities of the full top list sum to 1");
	}
	/* 3. Masked (-inf) and NaN entries take no part in the normalizer or the top list. */
	{
		std::vector<float> lg(10, -kInf);
		lg[2] = 1.0f;
		lg[5] = 3.0f;
		lg[7] = 2.0f;
		const std::vector<double> ref = ref_log_softmax(lg);
		TokenLogprob lp = compute_token_logprob(lg.data(), 10u, 5, 6u);
		CHECK(lp.top.size() == 3u, "only the three finite tokens are listed: " + std::to_string(lp.top.size()));
		CHECK(lp.top[0].first == 5 && lp.top[1].first == 7 && lp.top[2].first == 2, "finite tokens in order");
		CHECK(std::fabs(static_cast<double>(lp.logprob) - ref[5]) < 1e-6, "chosen logprob normalizes over finite logits");
		TokenLogprob masked = compute_token_logprob(lg.data(), 10u, 0, 3u);
		CHECK(masked.logprob == -kInf, "a masked chosen token has logprob -inf, not NaN");

		std::vector<float> nanrow = {0.0f, std::nanf(""), 1.0f};
		TokenLogprob n = compute_token_logprob(nanrow.data(), 3u, 2, 3u);
		CHECK(n.top.size() == 2u && n.top[0].first == 2 && n.top[1].first == 0, "NaN entries are skipped");
		CHECK(compute_token_logprob(nanrow.data(), 3u, 1, 1u).logprob == -kInf, "NaN chosen logit -> -inf");
	}
	/* 4. Large logits stay numerically stable (max-subtracted), ties list the lower id first. */
	{
		std::vector<float> lg = {1000.0f, 1001.0f, -kInf};
		TokenLogprob lp = compute_token_logprob(lg.data(), 3u, 1, 2u);
		CHECK(std::fabs(static_cast<double>(lp.logprob) + std::log1p(std::exp(-1.0))) < 1e-6,
		      "no overflow at logit 1000");
		std::vector<float> ties(4, 0.0f);
		TokenLogprob t = compute_token_logprob(ties.data(), 4u, 3, 2u);
		CHECK(t.top.size() == 2u && t.top[0].first == 0 && t.top[1].first == 1, "ties: lower id first");
		CHECK(std::fabs(static_cast<double>(t.logprob) + std::log(4.0)) < 1e-6, "uniform row -> -log(V)");
	}
	std::printf("[PASS] sampling_logprob_unit (exact log_softmax, sorted top-k, masked/NaN entries, stability)\n");
}

/* Everything a request produced through the batched API, in callback order. */
struct RunCapture {
	RunStats                                     stats;
	std::vector<std::pair<int32_t, std::string>> pieces;
	std::vector<TokenLogprob>                    lps;
	std::vector<int32_t>                         lp_tokens; /* token id of every logprob call */
	std::string                                  text;
	std::vector<int>                             order;     /* 1 = logprob call, 0 = text call */
	bool                                         done = false;
	int                                          rc   = -1;
	std::string                                  err;
};

bool submit_captured(DualGpuEngine &eng, GenerateRequest req, RunCapture &cap)
{
	BatchSubmitItem item{};
	item.req      = std::move(req);
	item.on_token = [&cap](int32_t id, const std::string &piece) {
		cap.pieces.emplace_back(id, piece);
		cap.text += piece;
		cap.order.push_back(0);
	};
	item.on_logprob = [&cap](int32_t id, const TokenLogprob &lp) {
		cap.lp_tokens.push_back(id);
		cap.lps.push_back(lp);
		cap.order.push_back(1);
	};
	item.on_done = [&cap](int rc, const RunStats &st, const std::string &e) {
		cap.rc    = rc;
		cap.stats = st;
		cap.err   = e;
		cap.done  = true;
	};
	return eng.submit_batch_request(std::move(item)) == 0;
}

bool drive_captured(DualGpuEngine &eng, std::initializer_list<RunCapture *> caps)
{
	std::string serr;
	for (int guard = 0; guard < 200000; guard++) {
		bool all_done = true;
		for (const RunCapture *c : caps)
			all_done = all_done && c->done;
		if (all_done)
			return true;
		(void)eng.step_batch(&serr);
	}
	return false;
}

bool run_captured(DualGpuEngine &eng, GenerateRequest req, RunCapture &cap)
{
	return submit_captured(eng, std::move(req), cap) && drive_captured(eng, {&cap}) && cap.rc == 0;
}

/* Forces a scripted token at every step and records the logits row exactly as the engine hands it over. */
struct ForcedSpyConstraint final : TokenConstraint {
	std::vector<int32_t>            script;
	std::vector<std::vector<float>> rows;
	size_t                          step = 0u;

	void mask_logits(float *logits, uint32_t vocab_size) override
	{
		rows.emplace_back(logits, logits + vocab_size);
		const int32_t want = script[std::min(step, script.size() - 1u)];
		for (uint32_t i = 0u; i < vocab_size; i++) {
			if (static_cast<int32_t>(i) != want)
				logits[i] = -kInf;
		}
	}
	bool accept_token(int32_t) override
	{
		step++;
		return true;
	}
	void save_checkpoint() override {}
	void restore_checkpoint() override {}
};

EngineOptions sampling_engine_opts(const fs::path &dir, ExecMode mode)
{
	EngineOptions o;
	o.model_path         = dir.string();
	o.mode               = mode;
	o.context_len        = 128u;
	o.prefill_chunk      = 8u;
	o.max_batch_size     = 2u;
	o.temperature        = 0.0f;
	o.dump_logits        = true;
	o.prefix_cache_slots = 0u;
	return o;
}

/* Tokens of a decode must differ from `ref` only through the request's own sampling controls. */
void test_sampling_engine_parity(const fs::path &q35_dir, bool cpu_only)
{
	DualGpuEngine eng;
	std::string   err;
	CHECK(eng.init(sampling_engine_opts(q35_dir, ExecMode::SingleCpu), &err) == 0, err.c_str());
	const uint32_t V = eng.config().vocab_size;

	GenerateRequest base;
	base.prompt_ids = {1, 2, 3, 4};
	base.max_tokens = 6u;
	RunCapture b0;
	CHECK(run_captured(eng, base, b0), "baseline run: " + b0.err);
	CHECK(b0.stats.generated_ids.size() >= 2u, "baseline must generate at least two tokens");
	CHECK(b0.lps.empty() && b0.order == std::vector<int>(b0.pieces.size(), 0),
	      "without include_logprobs the logprob callback is never called");

	/* 1. logit_bias +100 forces every sampled token: the first one (prefill logits) and every decode step. */
	{
		GenerateRequest r = base;
		r.logit_bias      = {{5, 100.0f}};
		RunCapture c;
		CHECK(run_captured(eng, r, c), "forced-bias run: " + c.err);
		CHECK(c.stats.generated_ids == std::vector<int32_t>(6u, 5), "logit_bias +100 must force every token to id 5");
		CHECK(c.text == "ffffff", "forced text: " + c.text);
	}
	/* 2. -100 on the baseline's first token bans it for the whole decode. */
	{
		const int32_t banned = b0.stats.generated_ids[0];
		GenerateRequest r    = base;
		r.logit_bias         = {{banned, -100.0f}};
		RunCapture c;
		CHECK(run_captured(eng, r, c), "banned-token run: " + c.err);
		for (int32_t t : c.stats.generated_ids)
			CHECK(t != banned, "banned token " + std::to_string(banned) + " must never be sampled");
	}
	/* 3. Two concurrent slots keep their own bias, counts and logprob stream. */
	{
		GenerateRequest ra = base, rb = base;
		ra.logit_bias        = {{5, 100.0f}};
		ra.include_logprobs  = true;
		ra.top_logprobs      = 1u;
		rb.logit_bias        = {{9, 100.0f}};
		rb.frequency_penalty = 0.5f;
		RunCapture ca, cb;
		CHECK(submit_captured(eng, ra, ca) && submit_captured(eng, rb, cb), "submit two requests");
		CHECK(drive_captured(eng, {&ca, &cb}) && ca.rc == 0 && cb.rc == 0, "both requests finish");
		CHECK(ca.stats.generated_ids == std::vector<int32_t>(6u, 5), "slot A: every token is the +100 token");
		CHECK(cb.stats.generated_ids == std::vector<int32_t>(6u, 9), "slot B: its own +100 token beats its small frequency penalty");
		CHECK(ca.lps.size() == 6u && cb.lps.empty(), "only the request that asked for logprobs receives them");
	}
	/* 4. Exact penalty arithmetic on the row the grammar mask sees (prefill token + every decode token). */
	{
		const std::vector<int32_t> script = {3, 3, 7, 3, 7, 7, 9, 3};
		GenerateRequest r                 = base;
		r.max_tokens                      = static_cast<uint32_t>(script.size());

		auto raw_spy    = std::make_shared<ForcedSpyConstraint>();
		raw_spy->script = script;
		GenerateRequest rr = r;
		rr.constraint      = raw_spy;
		RunCapture craw;
		CHECK(run_captured(eng, rr, craw), "raw spy run: " + craw.err);
		CHECK(craw.stats.generated_ids == script && raw_spy->rows.size() == script.size(), "raw spy forces the script");

		const float freq = 0.75f, pres = 0.5f;
		const std::unordered_map<int32_t, float> bias = {{3, 3.0f}, {20, -1.5f}, {41, 100.0f}};
		auto pen_spy    = std::make_shared<ForcedSpyConstraint>();
		pen_spy->script = script;
		GenerateRequest rp   = r;
		rp.constraint        = pen_spy;
		rp.frequency_penalty = freq;
		rp.presence_penalty  = pres;
		rp.logit_bias        = {{3, 3.0f}, {20, -1.5f}, {41, 100.0f}};
		rp.include_logprobs  = true;
		rp.top_logprobs      = 3u;
		RunCapture cpen;
		CHECK(run_captured(eng, rp, cpen), "penalized spy run: " + cpen.err);
		CHECK(cpen.stats.generated_ids == script,
		      "the grammar mask must win over a +100 bias on a forbidden token");
		CHECK(pen_spy->rows.size() == script.size(), "one masked row per sampled token");

		std::unordered_map<int32_t, int> counts;
		for (size_t k = 0; k < script.size(); k++) {
			for (uint32_t id = 0u; id < V; id++) {
				float want = raw_spy->rows[k][id];
				if (auto it = counts.find(static_cast<int32_t>(id)); it != counts.end())
					want -= freq * static_cast<float>(it->second) + pres;
				if (auto bt = bias.find(static_cast<int32_t>(id)); bt != bias.end())
					want += bt->second;
				CHECK(std::fabs(pen_spy->rows[k][id] - want) < 1e-5f,
				      "step " + std::to_string(k) + " id " + std::to_string(id) + ": got " +
					      std::to_string(pen_spy->rows[k][id]) + " want " + std::to_string(want));
			}
			counts[script[k]]++;
		}
		/* Logprobs are computed after the mask: a single legal token has probability 1. */
		CHECK(cpen.lps.size() == script.size(), "one logprob per sampled token");
		for (size_t k = 0; k < script.size(); k++) {
			CHECK(cpen.lps[k].token_id == script[k] && std::fabs(cpen.lps[k].logprob) < 1e-6f,
			      "masked single-token row has logprob 0 at step " + std::to_string(k));
			CHECK(cpen.lps[k].top.size() == 1u && cpen.lps[k].top[0].first == script[k],
			      "grammar-forbidden tokens never appear in top_logprobs");
		}
	}
	/* 5. Logprobs are the log-softmax of the sampled row; strictly before the text of their token. */
	{
		GenerateRequest r = base;
		r.max_tokens      = 1u;
		r.include_logprobs = true;
		r.top_logprobs     = 3u;
		RunCapture c;
		CHECK(run_captured(eng, r, c), "first-token logprob run: " + c.err);
		CHECK(c.lps.size() == 1u && c.stats.last_logits.size() == V, "one logprob for the prefill token");
		const int32_t tok               = c.stats.generated_ids[0];
		const std::vector<double> ref   = ref_log_softmax(c.stats.last_logits);
		CHECK(c.lps[0].token_id == tok && std::fabs(static_cast<double>(c.lps[0].logprob) - ref[static_cast<size_t>(tok)]) < 1e-5,
		      "prefill-token logprob equals log_softmax(last_logits)");
		CHECK(c.lps[0].top.size() == 3u && c.lps[0].top[0].first == tok, "greedy token is the top-1 entry");
		for (const auto &t : c.lps[0].top)
			CHECK(std::fabs(static_cast<double>(t.second) - ref[static_cast<size_t>(t.first)]) < 1e-5, "top entry logprob");
		CHECK(c.order.size() >= 2u && c.order[0] == 1 && c.order[1] == 0, "logprob call precedes its text call");
	}
	/* 6. Under penalties the reported logprob belongs to the penalized row of the final decode step. */
	{
		GenerateRequest r  = base;
		r.max_tokens       = 5u;
		r.frequency_penalty = 1.0f;
		r.presence_penalty  = 0.5f;
		r.include_logprobs  = true;
		r.top_logprobs      = 2u;
		RunCapture c;
		CHECK(run_captured(eng, r, c), "penalized logprob run: " + c.err);
		const auto &gen = c.stats.generated_ids;
		const int32_t last = gen.back();
		CHECK(!eng.tokenizer().is_eos(last) && c.lps.size() == gen.size(),
		      "choose a prompt whose decode does not end on EOS");
		std::vector<float> adj = c.stats.last_logits;
		CHECK(adj.size() == V, "last_logits dumped");
		std::unordered_map<int32_t, int> counts;
		for (size_t i = 0; i + 1u < gen.size(); i++)
			counts[gen[i]]++;
		for (const auto &kv : counts)
			adj[static_cast<size_t>(kv.first)] -= 1.0f * static_cast<float>(kv.second) + 0.5f;
		const std::vector<double> ref = ref_log_softmax(adj);
		CHECK(std::fabs(static_cast<double>(c.lps.back().logprob) - ref[static_cast<size_t>(last)]) < 1e-5,
		      "logprob equals log_softmax of the penalized last row");
		for (size_t i = 0; i < gen.size(); i++)
			CHECK(c.order[2u * i] == 1 && c.order[2u * i + 1u] == 0, "logprob call precedes text call for every token");
	}

	if (!cpu_only) {
		DualGpuEngine meng;
		CHECK(meng.init(sampling_engine_opts(q35_dir, ExecMode::SingleMetal), &err) == 0, err.c_str());
		GenerateRequest r  = base;
		r.logit_bias       = {{5, 100.0f}};
		r.include_logprobs = true;
		r.top_logprobs     = 2u;
		RunCapture c;
		CHECK(run_captured(meng, r, c), "metal forced-bias run: " + c.err);
		CHECK(c.stats.generated_ids == std::vector<int32_t>(6u, 5) && c.lps.size() == 6u,
		      "Metal: bias forces every token and every token reports a logprob");
		CHECK(std::fabs(static_cast<double>(c.lps.back().logprob)) < 1.0 && c.lps.back().top[0].first == 5,
		      "Metal: the forced token is the top-1 entry");
		meng.shutdown();
	}
	eng.shutdown();
	std::printf("[PASS] sampling_engine_parity (%s): bias forces/bans, per-slot isolation, exact penalty rows, logprob reference\n",
		    cpu_only ? "cpu" : "cpu+metal");
}

/* A stop sequence swallows tokens: only tokens that contribute visible text report a logprob. */
void test_sampling_logprobs_with_stop_sequences(const fs::path &json_dir)
{
	auto piece_id = [](const std::string &piece) {
		const auto &p = json_vocab_pieces();
		for (size_t i = 0; i < p.size(); i++) {
			if (p[i] == piece)
				return static_cast<int32_t>(i);
		}
		return static_cast<int32_t>(-1);
	};
	DualGpuEngine eng;
	std::string   err;
	CHECK(eng.init(sampling_engine_opts(json_dir, ExecMode::SingleCpu), &err) == 0, err.c_str());

	struct Case {
		const char              *name;
		std::vector<std::string> script;
		std::string              stop;
		std::string              want_text;
		std::vector<std::string> want_lp;
	};
	const std::vector<Case> cases = {
		{"stop after three visible tokens", {"a", "b", "c", "d", "e", "f", "g"}, "de", "abc", {"a", "b", "c"}},
		{"no stop sequence", {"a", "b", "c", "d", "e"}, "", "abcde", {"a", "b", "c", "d", "e"}},
		{"stop inside one multi-character token", {"true"}, "ue", "tr", {"true"}},
		{"a held partial stop is released with its tokens", {"a", "b", "d", "c"}, "de", "abdc", {"a", "b", "d", "c"}},
		{"held tail is released at max_tokens", {"a", "b", "d"}, "de", "abd", {"a", "b", "d"}},
	};
	for (const Case &cs : cases) {
		GenerateRequest r;
		r.prompt_ids       = {1, 2, 3};
		r.max_tokens       = static_cast<uint32_t>(cs.script.size());
		r.include_logprobs = true;
		r.top_logprobs     = 1u;
		if (!cs.stop.empty())
			r.stop_strings = {cs.stop};
		auto spy = std::make_shared<ForcedSpyConstraint>();
		for (const std::string &p : cs.script) {
			CHECK(piece_id(p) >= 0, "script piece must exist in the test vocabulary");
			spy->script.push_back(piece_id(p));
		}
		r.constraint = spy;
		RunCapture c;
		CHECK(run_captured(eng, r, c), std::string(cs.name) + ": " + c.err);
		CHECK(c.text == cs.want_text, std::string(cs.name) + ": text '" + c.text + "'");
		CHECK(c.lp_tokens.size() == cs.want_lp.size(),
		      std::string(cs.name) + ": logprob count " + std::to_string(c.lp_tokens.size()));
		for (size_t i = 0; i < cs.want_lp.size(); i++)
			CHECK(c.lp_tokens[i] == piece_id(cs.want_lp[i]), std::string(cs.name) + ": logprob token order");
		/* Every logprob call is delivered before the text call that completes its token. */
		size_t lps_seen = 0u, text_bytes = 0u;
		for (size_t i = 0; i < c.order.size(); i++) {
			if (c.order[i] == 1) {
				lps_seen++;
				continue;
			}
			text_bytes += c.pieces[i - lps_seen].second.size();
			size_t fully_visible = 0u, cum = 0u;
			for (const std::string &p : cs.script) {
				cum += p.size();
				if (cum > text_bytes)
					break;
				fully_visible++;
			}
			CHECK(lps_seen >= std::min(fully_visible, cs.want_lp.size()),
			      std::string(cs.name) + ": text delivered before the logprob of a token it completes");
		}
	}
	eng.shutdown();
	std::printf("[PASS] sampling_logprobs_with_stop_sequences (swallowed, straddling, held and flushed tokens)\n");
}

/* Penalties and logprobs decode exactly through the standard path in every ExecMode. */
void test_sampling_exact_in_every_mode(const fs::path &tmp_root, const fs::path &q35_dir)
{
	std::string err;

	GenerateRequest pen;
	pen.prompt_ids         = {1, 2, 3, 4, 5, 6};
	pen.max_tokens         = 14u;
	pen.frequency_penalty  = 1.0f;
	pen.presence_penalty   = 0.5f;
	pen.logit_bias         = {{9, 0.25f}};

	/* Reference: single-CPU decode of the penalized request. */
	RunCapture ref;
	{
		DualGpuEngine eng;
		CHECK(eng.init(sampling_engine_opts(q35_dir, ExecMode::SingleCpu), &err) == 0, err.c_str());
		CHECK(run_captured(eng, pen, ref), "reference run: " + ref.err);
		CHECK(ref.stats.generated_ids.size() >= 4u, "reference decode produces several tokens");
		RunCapture plain;
		GenerateRequest p0 = pen;
		p0.frequency_penalty = 0.0f;
		p0.presence_penalty  = 0.0f;
		p0.logit_bias.clear();
		CHECK(run_captured(eng, p0, plain), "plain reference run: " + plain.err);
		CHECK(plain.stats.generated_ids != ref.stats.generated_ids,
		      "the penalties must actually change this decode (otherwise the check proves nothing)");
		eng.shutdown();
	}

	/* LayerSplit across two CPU backends. */
	{
		EngineOptions o = sampling_engine_opts(q35_dir, ExecMode::LayerSplit);
		o.split_layer   = 1u;
		o.first_gpu     = GpuChoice::Cpu;
		o.second_gpu    = GpuChoice::Cpu;
		o.wire_f32      = true;
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0, err.c_str());
		RunCapture c;
		CHECK(run_captured(eng, pen, c), "layer-split run: " + c.err);
		CHECK(c.stats.generated_ids == ref.stats.generated_ids, "layer-split penalized tokens equal single-CPU");
		eng.shutdown();
	}

	/* Native-MTP speculative engine: requests that use penalties / bias / logprobs never take the solo speculative path. */
	{
		fs::path mtp_dir = tmp_root / "q35_mtp_sampling";
		create_tiny_qwen35_mtp_dir(mtp_dir);
		const EngineOptions mopts = constrained_mtp_options(mtp_dir);

		GenerateRequest base;
		base.prompt_ids = {1, 2, 3, 4, 5, 6};
		base.max_tokens = 14u;

		EngineOptions sopts = mopts;
		sopts.mode          = ExecMode::SingleCpu;
		sopts.dump_logits   = true;
		RunCapture sref_pen, sref_lp, sref_bias;
		GenerateRequest rpen = base, rlp = base, rbias = base;
		rpen.frequency_penalty = 1.0f;
		rlp.include_logprobs   = true;
		rlp.top_logprobs       = 2u;
		rbias.logit_bias       = {{7, 1.0f}};
		{
			DualGpuEngine eng;
			CHECK(eng.init(sopts, &err) == 0, err.c_str());
			CHECK(run_captured(eng, rpen, sref_pen) && run_captured(eng, rlp, sref_lp) &&
				      run_captured(eng, rbias, sref_bias),
			      "single-CPU MTP-model references");
			eng.shutdown();
		}

		DualGpuEngine eng;
		CHECK(eng.init(mopts, &err) == 0, err.c_str());
		RunCapture plain;
		CHECK(run_captured(eng, base, plain), "plain speculative run: " + plain.err);
		CHECK(plain.stats.spec_drafted > 0u, "a plain request speculates (so the checks below are meaningful)");

		RunCapture c_pen, c_lp, c_bias;
		CHECK(run_captured(eng, rpen, c_pen) && run_captured(eng, rlp, c_lp) && run_captured(eng, rbias, c_bias),
		      "speculative engine requests");
		CHECK(c_pen.stats.spec_drafted == 0u && c_lp.stats.spec_drafted == 0u && c_bias.stats.spec_drafted == 0u,
		      "penalty / logprob / bias requests decode through the standard batched path");
		CHECK(c_pen.stats.generated_ids == sref_pen.stats.generated_ids, "penalized tokens equal single-CPU");
		CHECK(c_bias.stats.generated_ids == sref_bias.stats.generated_ids, "biased tokens equal single-CPU");
		CHECK(c_lp.stats.generated_ids == sref_lp.stats.generated_ids && c_lp.lps.size() == c_lp.stats.generated_ids.size(),
		      "logprob request: same tokens, one logprob each");
		for (size_t i = 0; i < c_lp.lps.size(); i++)
			CHECK(std::fabs(c_lp.lps[i].logprob - sref_lp.lps[i].logprob) < 1e-4f,
			      "speculative-engine logprob equals single-CPU at token " + std::to_string(i));
		/* The engine keeps speculating for plain requests afterwards. */
		RunCapture again;
		CHECK(run_captured(eng, base, again) && again.stats.spec_drafted > 0u &&
			      again.stats.generated_ids == plain.stats.generated_ids,
		      "plain requests still speculate after sampling-control requests");
		eng.shutdown();
	}
	std::printf("[PASS] sampling_exact_in_every_mode (layer-split == single-CPU; MTP engine routes penalties/bias/logprobs to standard decode)\n");
}

/* Out-of-range sampling controls are refused at admission for every caller of the batch API, not only over HTTP. */
void test_sampling_engine_admission(const fs::path &q35_dir)
{
	DualGpuEngine eng;
	std::string   err;
	CHECK(eng.init(sampling_engine_opts(q35_dir, ExecMode::SingleCpu), &err) == 0, err.c_str());
	const int32_t V = static_cast<int32_t>(eng.config().vocab_size);

	GenerateRequest base;
	base.prompt_ids = {1, 2, 3};
	base.max_tokens = 3u;

	struct Case {
		std::string     name;
		std::string     field;
		GenerateRequest req;
	};
	std::vector<Case> bad;
	auto add = [&](const char *name, const char *field, auto mutate) {
		GenerateRequest r = base;
		mutate(r);
		bad.push_back({name, field, std::move(r)});
	};
	add("frequency_penalty above 2", "frequency_penalty", [](GenerateRequest &r) { r.frequency_penalty = 2.5f; });
	add("presence_penalty below -2", "presence_penalty", [](GenerateRequest &r) { r.presence_penalty = -2.5f; });
	add("NaN frequency_penalty", "frequency_penalty", [](GenerateRequest &r) { r.frequency_penalty = std::nanf(""); });
	add("bias above 100", "logit_bias", [](GenerateRequest &r) { r.logit_bias = {{3, 101.0f}}; });
	add("bias token outside the vocabulary", "logit_bias", [V](GenerateRequest &r) { r.logit_bias = {{V, 1.0f}}; });
	add("257 bias entries", "logit_bias", [](GenerateRequest &r) {
		for (int32_t i = 0; i < 257; i++)
			r.logit_bias.emplace_back(i % 40, 1.0f);
	});
	add("top_logprobs above 20", "top_logprobs", [](GenerateRequest &r) {
		r.include_logprobs = true;
		r.top_logprobs     = 21u;
	});
	add("top_logprobs without logprobs", "top_logprobs", [](GenerateRequest &r) { r.top_logprobs = 2u; });

	for (const Case &c : bad) {
		RunCapture cap;
		CHECK(submit_captured(eng, c.req, cap) && drive_captured(eng, {&cap}), c.name + ": request must complete");
		CHECK(cap.rc == -EINVAL, c.name + ": must be refused with -EINVAL, rc=" + std::to_string(cap.rc));
		CHECK(cap.err.find(c.field) != std::string::npos, c.name + ": the message must name '" + c.field + "': " + cap.err);
		CHECK(cap.pieces.empty() && cap.lps.empty() && cap.stats.generated_ids.empty(),
		      c.name + ": a refused request generates nothing");
	}

	/* The boundary values themselves are accepted, and refusals do not wedge the engine. */
	GenerateRequest ok   = base;
	ok.frequency_penalty = 2.0f;
	ok.presence_penalty  = -2.0f;
	for (int32_t i = 0; i < 256; i++)
		ok.logit_bias.emplace_back(i % 40, (i & 1) ? 100.0f : -100.0f);
	ok.include_logprobs = true;
	ok.top_logprobs     = 20u;
	RunCapture cok;
	CHECK(run_captured(eng, ok, cok), "boundary-valid sampling controls must run: " + cok.err);
	CHECK(!cok.stats.generated_ids.empty() && cok.lps.size() == cok.stats.generated_ids.size(),
	      "boundary-valid request reports one logprob per token");
	for (const TokenLogprob &lp : cok.lps)
		CHECK(lp.top.size() == 20u, "top_logprobs == 20 returns 20 alternatives");
	RunCapture plain;
	CHECK(run_captured(eng, base, plain) && !plain.stats.generated_ids.empty(), "engine still serves plain requests");
	eng.shutdown();
	std::printf("[PASS] sampling_engine_admission (caps enforced for every batch-API caller, boundaries accepted)\n");
}

/* Penalty counts, logit_bias and the logprob stream survive KV preemption: a preempted request equals a solo one. */
void test_sampling_survives_preemption(const fs::path &q35_dir)
{
	constexpr uint32_t kReqs = 4u, kGen = 28u;

	EngineOptions solo_o     = sampling_engine_opts(q35_dir, ExecMode::SingleCpu);
	solo_o.dump_logits       = false;
	solo_o.prefill_chunk     = 32u;
	solo_o.max_batch_size    = 1u;
	EngineOptions tight_o    = solo_o;
	tight_o.max_batch_size   = kReqs;
	tight_o.kv_pool_tokens   = 96u; /* 6 blocks across 4 slots: concurrent decodes must preempt each other */

	std::string err;
	std::vector<GenerateRequest> reqs(kReqs);
	std::vector<RunCapture>      ref(kReqs);
	{
		DualGpuEngine eng;
		CHECK(eng.init(solo_o, &err) == 0, err.c_str());
		int32_t eos = -1;
		for (uint32_t id = 0u; id < eng.config().vocab_size && eos < 0; id++) {
			if (eng.tokenizer().is_eos(static_cast<int32_t>(id)))
				eos = static_cast<int32_t>(id);
		}
		CHECK(eos >= 0, "tiny model has an EOS token");
		for (uint32_t r = 0u; r < kReqs; r++) {
			GenerateRequest &q = reqs[r];
			q.prompt_ids.resize(24u);
			for (uint32_t i = 0u; i < 24u; i++)
				q.prompt_ids[i] = static_cast<int32_t>((i * 7u + r * 11u + 1u) % 40u);
			q.max_tokens        = kGen;
			q.frequency_penalty = 0.6f;
			q.presence_penalty  = 0.3f;
			/* EOS is banned so every request runs to max_tokens and the pool is genuinely oversubscribed. */
			q.logit_bias        = {{eos, -100.0f}, {static_cast<int32_t>(3u + r), 0.4f}};
			q.include_logprobs  = true;
			q.top_logprobs      = 2u;
			CHECK(run_captured(eng, q, ref[r]), "solo reference " + std::to_string(r) + ": " + ref[r].err);
			CHECK(ref[r].stats.generated_ids.size() == kGen && ref[r].lps.size() == kGen,
			      "reference request generates all tokens, one logprob each");
		}
		eng.shutdown();
	}

	DualGpuEngine eng;
	CHECK(eng.init(tight_o, &err) == 0, err.c_str());
	CHECK(eng.kv_pool_stats().pool.total_blocks == 6u, "expected 6 pool blocks for kv_pool_tokens=96");
	std::vector<RunCapture> got(kReqs);
	for (uint32_t r = 0u; r < kReqs; r++)
		CHECK(submit_captured(eng, reqs[r], got[r]), "submit under a tight pool");
	CHECK(drive_captured(eng, {&got[0], &got[1], &got[2], &got[3]}), "tight-pool batch converges");
	for (uint32_t r = 0u; r < kReqs; r++) {
		const std::string tag = "request " + std::to_string(r) + ": ";
		CHECK(got[r].rc == 0, tag + got[r].err);
		CHECK(got[r].stats.generated_ids == ref[r].stats.generated_ids,
		      tag + "penalized tokens after preemption must equal the solo decode");
		CHECK(got[r].lp_tokens == ref[r].lp_tokens && got[r].lps.size() == ref[r].lps.size(),
		      tag + "logprob stream keeps its tokens across preemption");
		for (size_t i = 0; i < got[r].lps.size() && i < ref[r].lps.size(); i++) {
			CHECK(std::fabs(got[r].lps[i].logprob - ref[r].lps[i].logprob) < 1e-3f,
			      tag + "logprob drifted at token " + std::to_string(i));
			CHECK(got[r].lps[i].top.size() == 2u, tag + "top_logprobs width survives preemption");
		}
		CHECK(got[r].order == ref[r].order, tag + "logprob/text callback order is unchanged by preemption");
		CHECK(got[r].text == ref[r].text, tag + "streamed text is unchanged by preemption");
	}
	const KvPoolRuntimeStats kvs = eng.kv_pool_stats();
	CHECK(kvs.preemptions >= 1u, "the tight pool must preempt at least once (otherwise the test proves nothing)");
	CHECK(kvs.pool.used_blocks == 0u, "all KV blocks are returned after the batch");
	eng.shutdown();
	std::printf("[PASS] sampling_survives_preemption: preemptions=%llu, 4/4 penalized + logprob streams equal solo\n",
		    static_cast<unsigned long long>(kvs.preemptions));
}

std::string post_path(uint16_t port, const char *path, const std::string &body)
{
	return http_request(port,
			    std::string("POST ") + path + " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
			    "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
}

/* Every parsed `data: {...}` event of an SSE response. */
std::vector<JsonValue> sse_data_chunks(const std::string &raw)
{
	std::vector<JsonValue> out;
	size_t pos = 0u;
	while ((pos = raw.find("data: {", pos)) != std::string::npos) {
		const size_t eol  = raw.find('\n', pos);
		const std::string line = raw.substr(pos + 6u, eol == std::string::npos ? std::string::npos : eol - pos - 6u);
		JsonValue j;
		if (json_parse(line, j) == 0)
			out.push_back(std::move(j));
		if (eol == std::string::npos)
			break;
		pos = eol + 1u;
	}
	return out;
}

/* One OpenAI chat logprobs.content entry: token / logprob / bytes plus a sorted top_logprobs list. */
bool chat_logprob_entry_ok(const JsonValue &e, size_t want_top)
{
	const JsonValue *tok = e.find("token"), *lp = e.find("logprob"), *bytes = e.find("bytes"),
			*top = e.find("top_logprobs");
	if (!tok || !tok->is_string() || !lp || !lp->is_number() || !std::isfinite(lp->as_double()) ||
	    lp->as_double() > 1e-6 || !bytes || !bytes->is_array() || !top || !top->is_array() ||
	    top->as_array().size() != want_top)
		return false;
	double prev = 1e9;
	for (const JsonValue &t : top->as_array()) {
		const JsonValue *tt = t.find("token"), *tl = t.find("logprob"), *tb = t.find("bytes");
		if (!tt || !tt->is_string() || !tl || !tl->is_number() || !std::isfinite(tl->as_double()) ||
		    tl->as_double() > prev + 1e-12 || !tb || !tb->is_array())
			return false;
		prev = tl->as_double();
	}
	return true;
}

/* choices[0].logprobs.content of a chat response or chunk (nullptr when absent). */
const JsonValue *chat_logprob_content(const JsonValue &j)
{
	const JsonValue *ch = first_choice(j);
	const JsonValue *lp = ch ? ch->find("logprobs") : nullptr;
	const JsonValue *c  = (lp && lp->is_object()) ? lp->find("content") : nullptr;
	return (c && c->is_array()) ? c : nullptr;
}

void test_serve_sampling_http(const fs::path &dir)
{
	CinderServer srv;
	std::string err;
	CHECK(srv.start(constrained_server_opts(dir, "q35-sampling"), &err) == 0, err.c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();
	const std::string head =
		R"({"model":"q35-sampling","messages":[{"role":"user","content":"abc"}],"max_tokens":4,"temperature":0)";
	auto chat = [&](const std::string &extra) { return post_chat(port, head + extra + "}"); };
	auto completion = [&](const std::string &extra) {
		return post_path(port, "/v1/completions",
				 R"({"model":"q35-sampling","prompt":"abc","max_tokens":4,"temperature":0)" + extra + "}");
	};

	/* 1. Out-of-range sampling controls are HTTP 400 on both endpoints and name the offending field. */
	std::string bias257 = R"(,"logit_bias":{)";
	for (int i = 0; i < 257; i++)
		bias257 += (i ? "," : "") + std::string("\"") + std::to_string(i) + "\":1";
	bias257 += "}";
	struct Bad {
		const char *extra;
		const char *needle;
	};
	const std::vector<Bad> bad = {
		{R"(,"frequency_penalty":3.0)", "frequency_penalty"},
		{R"(,"frequency_penalty":-2.5)", "frequency_penalty"},
		{R"(,"frequency_penalty":"high")", "frequency_penalty"},
		{R"(,"presence_penalty":-2.5)", "presence_penalty"},
		{R"(,"presence_penalty":2.01)", "presence_penalty"},
		{R"(,"presence_penalty":true)", "presence_penalty"},
		{R"(,"logprobs":true,"top_logprobs":21)", "top_logprobs"},
		{R"(,"top_logprobs":5)", "top_logprobs"},
		{R"(,"logprobs":false,"top_logprobs":2)", "top_logprobs"},
		{R"(,"logprobs":true,"top_logprobs":-1)", "top_logprobs"},
		{R"(,"logprobs":true,"top_logprobs":1.5)", "top_logprobs"},
		{R"(,"logprobs":"yes")", "logprobs"},
		{R"(,"logprobs":3)", "logprobs"},
		{R"(,"logit_bias":{"999":1})", "logit_bias"},
		{R"(,"logit_bias":{"5":101})", "logit_bias"},
		{R"(,"logit_bias":{"5":-100.5})", "logit_bias"},
		{R"(,"logit_bias":{"abc":1})", "logit_bias"},
		{R"(,"logit_bias":{"05":1})", "logit_bias"},
		{R"(,"logit_bias":{"-1":1})", "logit_bias"},
		{R"(,"logit_bias":{"5":"x"})", "logit_bias"},
		{R"(,"logit_bias":[1,2])", "logit_bias"},
	};
	for (const Bad &b : bad) {
		const std::string r = chat(b.extra);
		CHECK(r.find("400 Bad Request") != std::string::npos && http_body(r).find(b.needle) != std::string::npos,
		      std::string("chat must reject ") + b.extra + ": " + http_body(r));
		/* The legacy endpoint shares every cap except the chat-only logprobs spelling. */
		if (std::strstr(b.extra, "logprobs") == nullptr) {
			const std::string rc = completion(b.extra);
			CHECK(rc.find("400 Bad Request") != std::string::npos && http_body(rc).find(b.needle) != std::string::npos,
			      std::string("completions must reject ") + b.extra + ": " + http_body(rc));
		}
	}
	{
		const std::string r = chat(bias257);
		CHECK(r.find("400 Bad Request") != std::string::npos && http_body(r).find("256") != std::string::npos,
		      "257 logit_bias entries must be rejected: " + http_body(r));
	}
	for (const char *extra : {R"(,"logprobs":-1)", R"(,"logprobs":21)", R"(,"logprobs":"yes")", R"(,"logprobs":2.5)",
				  R"(,"logprobs":true)", R"(,"logprobs":2,"echo":true)"}) {
		const std::string r = completion(extra);
		CHECK(r.find("400 Bad Request") != std::string::npos && http_body(r).find("logprobs") != std::string::npos,
		      std::string("completions must reject ") + extra + ": " + http_body(r));
	}

	/* 2. The cap boundaries and JSON nulls are accepted. */
	{
		const std::string r = chat(R"(,"frequency_penalty":2.0,"presence_penalty":-2.0,"logit_bias":{"5":100,"6":-100},"logprobs":true,"top_logprobs":20)");
		CHECK(r.find("200 OK") != std::string::npos, "boundary values must be accepted: " + http_body(r));
		const std::string rn = chat(R"(,"frequency_penalty":null,"presence_penalty":null,"logit_bias":null,"logprobs":null,"top_logprobs":null)");
		CHECK(rn.find("200 OK") != std::string::npos && http_body(rn).find("\"logprobs\"") == std::string::npos,
		      "null controls behave as absent: " + http_body(rn));
		const std::string rp = completion(R"(,"logprobs":20)");
		CHECK(rp.find("200 OK") != std::string::npos, "completions logprobs 20 is accepted: " + http_body(rp));
	}

	/* 3. A plain request carries no logprobs field. */
	{
		const std::string r = chat("");
		CHECK(r.find("200 OK") != std::string::npos && http_body(r).find("\"logprobs\"") == std::string::npos,
		      "no logprobs unless requested");
	}

	/* 4. Non-streaming chat logprobs. */
	JsonValue nonstream;
	{
		const std::string r = chat(R"(,"logprobs":true,"top_logprobs":3)");
		CHECK(r.find("200 OK") != std::string::npos, "chat logprobs request: " + http_body(r));
		nonstream             = parse_resp_json(r);
		const JsonValue *cont = chat_logprob_content(nonstream);
		CHECK(cont && !cont->as_array().empty(), "choices[0].logprobs.content must list the sampled tokens: " + http_body(r));
		const JsonValue *ctok = nonstream.find("usage") ? nonstream.find("usage")->find("completion_tokens") : nullptr;
		CHECK(ctok && cont->as_array().size() <= static_cast<size_t>(ctok->as_int()) &&
			      cont->as_array().size() + 1u >= static_cast<size_t>(ctok->as_int()),
		      "one entry per generated token (the closing EOS aside)");
		for (const JsonValue &e : cont->as_array()) {
			CHECK(chat_logprob_entry_ok(e, 3u), "valid logprobs entry: " + json_stringify(e));
			const JsonValue &top0 = e.find("top_logprobs")->as_array()[0];
			CHECK(std::fabs(top0.find("logprob")->as_double() - e.find("logprob")->as_double()) < 1e-6,
			      "greedy decoding samples the top-1 token: " + json_stringify(e));
		}
		const JsonValue *rf = first_choice(nonstream)->find("logprobs")->find("refusal");
		CHECK(rf && rf->is_null(), "refusal is null like OpenAI");
	}
	/* 5. Streaming chat logprobs carry the same entries, spread over the delta chunks. */
	{
		const std::string raw = chat(R"(,"logprobs":true,"top_logprobs":3,"stream":true)");
		CHECK(raw.find("data: [DONE]") != std::string::npos, "stream completes");
		std::vector<const JsonValue *> entries;
		const std::vector<JsonValue> chunks = sse_data_chunks(raw);
		for (const JsonValue &c : chunks) {
			if (const JsonValue *cont = chat_logprob_content(c)) {
				for (const JsonValue &e : cont->as_array())
					entries.push_back(&e);
			}
		}
		const JsonValue *want = chat_logprob_content(nonstream);
		CHECK(entries.size() == want->as_array().size(), "streamed logprob count equals non-streaming: " +
									 std::to_string(entries.size()) + " vs " +
									 std::to_string(want->as_array().size()));
		for (size_t i = 0; i < entries.size(); i++) {
			CHECK(chat_logprob_entry_ok(*entries[i], 3u), "valid streamed entry");
			CHECK(entries[i]->find("token")->as_string() == want->as_array()[i].find("token")->as_string() &&
				      std::fabs(entries[i]->find("logprob")->as_double() -
						want->as_array()[i].find("logprob")->as_double()) < 1e-6,
			      "streamed entry " + std::to_string(i) + " equals the non-streaming one");
		}
	}

	/* 6. Legacy completions logprobs: tokens / token_logprobs / top_logprobs / text_offset, streaming and not. */
	std::vector<std::string> legacy_tokens;
	{
		const std::string r = completion(R"(,"logprobs":2)");
		CHECK(r.find("200 OK") != std::string::npos, "completions logprobs request: " + http_body(r));
		const JsonValue j       = parse_resp_json(r);
		const JsonValue *ch     = first_choice(j);
		const JsonValue *lp     = ch ? ch->find("logprobs") : nullptr;
		const JsonValue *tokens = lp ? lp->find("tokens") : nullptr;
		const JsonValue *tlp    = lp ? lp->find("token_logprobs") : nullptr;
		const JsonValue *top    = lp ? lp->find("top_logprobs") : nullptr;
		const JsonValue *offs   = lp ? lp->find("text_offset") : nullptr;
		CHECK(tokens && tlp && top && offs && tokens->is_array() && tlp->is_array() && top->is_array() && offs->is_array(),
		      "legacy logprobs object shape: " + http_body(r));
		const size_t n = tokens->as_array().size();
		CHECK(n >= 1u && tlp->as_array().size() == n && top->as_array().size() == n && offs->as_array().size() == n,
		      "legacy logprobs arrays are parallel");
		std::string joined;
		int64_t prev_off = -1;
		for (size_t i = 0; i < n; i++) {
			CHECK(tokens->as_array()[i].is_string() && tlp->as_array()[i].is_number() &&
				      std::isfinite(tlp->as_array()[i].as_double()) && tlp->as_array()[i].as_double() <= 1e-6,
			      "legacy token / token_logprob entry");
			CHECK(top->as_array()[i].is_object() && !top->as_array()[i].as_object().empty() &&
				      top->as_array()[i].as_object().size() <= 3u,
			      "legacy top_logprobs holds the top 2 plus the sampled token");
			CHECK(offs->as_array()[i].is_int() && offs->as_array()[i].as_int() >= prev_off, "text_offset is non-decreasing");
			prev_off = offs->as_array()[i].as_int();
			joined += tokens->as_array()[i].as_string();
			legacy_tokens.push_back(tokens->as_array()[i].as_string());
		}
		CHECK(offs->as_array()[0].as_int() == 0, "first text_offset is 0");
		CHECK(joined == ch->find("text")->as_string(), "tokens concatenate to the completion text: " + joined);
	}
	{
		const std::string raw = completion(R"(,"logprobs":2,"stream":true)");
		CHECK(raw.find("data: [DONE]") != std::string::npos, "completion stream completes");
		std::vector<std::string> streamed;
		for (const JsonValue &c : sse_data_chunks(raw)) {
			const JsonValue *ch = first_choice(c);
			const JsonValue *lp = ch ? ch->find("logprobs") : nullptr;
			const JsonValue *tk = (lp && lp->is_object()) ? lp->find("tokens") : nullptr;
			if (tk && tk->is_array()) {
				for (const JsonValue &t : tk->as_array())
					streamed.push_back(t.as_string());
			}
		}
		CHECK(streamed == legacy_tokens, "streamed completion logprob tokens equal the non-streaming ones");
	}

	/* 7. logit_bias reaches the sampler through HTTP: +100 forces the token. */
	{
		const std::string r = completion(R"(,"logit_bias":{"5":100})");
		const JsonValue j   = parse_resp_json(r);
		const JsonValue *ch = first_choice(j);
		CHECK(r.find("200 OK") != std::string::npos && ch && ch->find("text") && ch->find("text")->as_string() == "ffff",
		      "logit_bias +100 forces 'f': " + http_body(r));
		const std::string rc = chat(R"(,"logit_bias":{"5":100},"chat_template_kwargs":{"enable_thinking":false})");
		CHECK(first_content(parse_resp_json(rc)) == "ffff", "chat logit_bias forces 'f': " + http_body(rc));
	}
	srv.stop();
	std::printf("[PASS] serve_sampling_http (400 caps, boundaries, chat + legacy logprobs streaming/non-streaming, bias over HTTP)\n");
}

/* ---- Hidden-state extraction, DualGpuEngine::embed_sequence() and POST /v1/embeddings ---- */

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9f;
	float m = 0.0f;
	for (size_t i = 0; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

double vec_l2(const std::vector<float> &v)
{
	double s = 0.0;
	for (float x : v)
		s += static_cast<double>(x) * static_cast<double>(x);
	return std::sqrt(s);
}

float bf16_to_f32(uint16_t b)
{
	const uint32_t u = static_cast<uint32_t>(b) << 16;
	float f          = 0.0f;
	std::memcpy(&f, &u, 4);
	return f;
}

/*
 * Pooled final hidden state straight from a standalone CPU backend: no engine, no slots, one forward pass.
 * Also checks the backend contract of extract_last_hidden(): the rows are exactly lm_head's input (tied
 * BF16 embedding => logit[v] = dot(row, embed[v])) and extraction leaves the logits path untouched.
 */
bool reference_embedding(const fs::path &dir,
			 const std::vector<int32_t> &ids,
			 EmbedPoolMode pool,
			 std::vector<float> &out,
			 std::string &err)
{
	std::unique_ptr<ModelStore> store;
	if (open_model_store(dir.string(), store, &err) != 0)
		return false;
	ModelConfig cfg;
	if (store->parse_model_config(cfg, &err) != 0)
		return false;
	auto cpu = create_cpu_backend();
	if (cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) != 0 || cpu->alloc_state(64u) != 0) {
		err = "reference backend load";
		return false;
	}
	const uint32_t n = static_cast<uint32_t>(ids.size());
	const uint32_t D = cfg.d_model;
	if (cpu->embed_tokens(ids.data(), n) != 0 || cpu->run_layer_range(0u, cfg.n_layers, 0u, n) != 0) {
		err = "reference forward";
		return false;
	}
	std::vector<float> logits_before(cfg.vocab_size), logits_after(cfg.vocab_size);
	if (cpu->final_norm_and_lm_head(n, true, logits_before.data()) != 0) {
		err = "reference logits";
		return false;
	}
	std::vector<float> rows(static_cast<size_t>(n) * D);
	const int rc = cpu->extract_last_hidden(n, rows.data());
	if (rc != 0) {
		err = "extract_last_hidden rc=" + std::to_string(rc);
		return false;
	}
	if (cpu->final_norm_and_lm_head(n, true, logits_after.data()) != 0 || logits_before != logits_after) {
		err = "extract_last_hidden must not disturb the logits path";
		return false;
	}

	/* logit[v] must equal dot(last row, embed[v]) for the tied lm_head (the store's canonical tensor name). */
	const TensorView *tv = store->find_tensor("token_embd.weight");
	std::vector<uint8_t> scratch;
	const uint8_t *ptr = nullptr;
	size_t nbytes      = 0u;
	if (!tv || store->materialize_tensor(*tv, scratch, &ptr, &nbytes, &err) != 0) {
		err = "tied embedding materialize: " + err;
		return false;
	}
	const size_t vd = static_cast<size_t>(cfg.vocab_size) * D;
	if (!(tv->type == GgmlType::BF16 && nbytes == vd * 2u) && !(tv->type == GgmlType::F32 && nbytes == vd * 4u)) {
		err = "unexpected token_embd layout (" + std::to_string(nbytes) + " bytes)";
		return false;
	}
	const float *last = rows.data() + static_cast<size_t>(n - 1u) * D;
	for (uint32_t v = 0u; v < cfg.vocab_size; v++) {
		double dot = 0.0;
		for (uint32_t d = 0u; d < D; d++) {
			float w = 0.0f;
			if (tv->type == GgmlType::BF16) {
				uint16_t b = 0u;
				std::memcpy(&b, ptr + (static_cast<size_t>(v) * D + d) * 2u, 2u);
				w = bf16_to_f32(b);
			} else {
				std::memcpy(&w, ptr + (static_cast<size_t>(v) * D + d) * 4u, 4u);
			}
			dot += static_cast<double>(last[d]) * static_cast<double>(w);
		}
		if (std::fabs(dot - static_cast<double>(logits_before[v])) > 1e-3) {
			err = "extract_last_hidden row is not lm_head's input at vocab id " + std::to_string(v);
			return false;
		}
	}

	out.assign(D, 0.0f);
	if (pool == EmbedPoolMode::LastToken) {
		std::copy(last, last + D, out.begin());
	} else {
		std::vector<double> acc(D, 0.0);
		for (uint32_t t = 0u; t < n; t++) {
			for (uint32_t d = 0u; d < D; d++)
				acc[d] += static_cast<double>(rows[static_cast<size_t>(t) * D + d]);
		}
		for (uint32_t d = 0u; d < D; d++)
			out[d] = static_cast<float>(acc[d] / static_cast<double>(n));
	}
	return true;
}

void test_embed_sequence_engine(const fs::path &q35_dir, const fs::path &tmp_root, bool cpu_only)
{
	std::string err;
	const std::vector<int32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

	std::vector<float> ref_mean, ref_last;
	CHECK(reference_embedding(q35_dir, ids, EmbedPoolMode::Mean, ref_mean, err), err);
	CHECK(reference_embedding(q35_dir, ids, EmbedPoolMode::LastToken, ref_last, err), err);
	CHECK(max_abs_diff(ref_mean, ref_last) > 1e-4f, "mean and last-token pooling differ on this model");

	EngineOptions opts  = sampling_engine_opts(q35_dir, ExecMode::SingleCpu);
	opts.prefill_chunk  = 4u; /* 10 tokens -> chunks of 4, 4, 2 */
	DualGpuEngine eng;
	CHECK(eng.init(opts, &err) == 0, err.c_str());
	const uint32_t D = eng.config().d_model;

	/* 1. Pooling math across chunk boundaries equals the single-pass reference. */
	std::vector<float> mean_raw, mean_unit, last_raw, last_unit;
	CHECK(eng.embed_sequence(ids, EmbedPoolMode::Mean, false, mean_raw, &err) == 0, err.c_str());
	CHECK(eng.embed_sequence(ids, EmbedPoolMode::Mean, true, mean_unit, &err) == 0, err.c_str());
	CHECK(eng.embed_sequence(ids, EmbedPoolMode::LastToken, false, last_raw, &err) == 0, err.c_str());
	CHECK(eng.embed_sequence(ids, EmbedPoolMode::LastToken, true, last_unit, &err) == 0, err.c_str());
	CHECK(mean_raw.size() == D && mean_unit.size() == D && last_raw.size() == D && last_unit.size() == D,
	      "embeddings have d_model entries");
	CHECK(max_abs_diff(mean_raw, ref_mean) < 1e-4f, "mean pooling equals the reference: " +
								std::to_string(max_abs_diff(mean_raw, ref_mean)));
	CHECK(max_abs_diff(last_raw, ref_last) < 1e-4f, "last-token pooling equals the reference: " +
								std::to_string(max_abs_diff(last_raw, ref_last)));
	CHECK(std::fabs(vec_l2(mean_unit) - 1.0) < 1e-5 && std::fabs(vec_l2(last_unit) - 1.0) < 1e-5,
	      "l2_normalize yields unit vectors");
	{
		std::vector<float> scaled = mean_raw;
		const double n            = vec_l2(mean_raw);
		for (float &x : scaled)
			x = static_cast<float>(static_cast<double>(x) / n);
		CHECK(max_abs_diff(scaled, mean_unit) < 1e-5f, "normalized embedding is the raw one divided by its norm");
	}

	/* 2. Repeatable: the slot is reset after every call. */
	{
		std::vector<float> again;
		CHECK(eng.embed_sequence(ids, EmbedPoolMode::Mean, false, again, &err) == 0 && again == mean_raw,
		      "a second identical call returns bit-identical values");
		std::vector<float> shorter, shorter_ref;
		const std::vector<int32_t> prefix(ids.begin(), ids.begin() + 3);
		CHECK(eng.embed_sequence(prefix, EmbedPoolMode::Mean, false, shorter, &err) == 0, err.c_str());
		CHECK(reference_embedding(q35_dir, prefix, EmbedPoolMode::Mean, shorter_ref, err), err);
		CHECK(max_abs_diff(shorter, shorter_ref) < 1e-4f, "a shorter input after a longer one carries no leftover state");
	}

	/* 3. Invalid input. */
	{
		std::vector<float> o;
		CHECK(eng.embed_sequence({}, EmbedPoolMode::Mean, true, o, &err) == -EINVAL && o.empty(), "empty input");
		const int32_t v = static_cast<int32_t>(eng.config().vocab_size);
		CHECK(eng.embed_sequence({1, v}, EmbedPoolMode::Mean, true, o, &err) == -EINVAL, "id == vocab_size");
		CHECK(eng.embed_sequence({1, -1}, EmbedPoolMode::Mean, true, o, &err) == -EINVAL, "negative id");
		CHECK(eng.embed_sequence(std::vector<int32_t>(129u, 1), EmbedPoolMode::Mean, true, o, &err) == -EINVAL,
		      "longer than context_len");
		CHECK(eng.embed_sequence(ids, static_cast<EmbedPoolMode>(7u), true, o, &err) == -EINVAL, "unknown pooling mode");
	}

	/* 4. Never runs while a request is in flight. */
	{
		BatchSubmitItem item{};
		item.req.prompt_ids = {1, 2, 3};
		item.req.max_tokens = 2u;
		bool finished       = false;
		item.on_done        = [&](int, const RunStats &, const std::string &) { finished = true; };
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit");
		std::vector<float> o;
		CHECK(eng.embed_sequence(ids, EmbedPoolMode::Mean, true, o, &err) == -EBUSY && o.empty(),
		      "embedding with a queued request must be refused with -EBUSY");
		std::string serr;
		for (int guard = 0; (eng.step_batch(&serr) || !finished) && guard < 1000; guard++) {
		}
		CHECK(finished && !eng.step_batch(&serr), "queued request drained");
		CHECK(eng.embed_sequence(ids, EmbedPoolMode::Mean, false, o, &err) == 0 && o == mean_raw,
		      "embedding works again once the engine is idle");
	}
	eng.shutdown();

	/* 5. Embeddings never touch the prefix cache or leak into generation. */
	{
		EngineOptions copts = sampling_engine_opts(q35_dir, ExecMode::SingleCpu);
		copts.prefix_cache_slots = 4u;
		copts.prefix_cache_mb    = 64u;
		GenerateRequest r;
		r.prompt_ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
		r.max_tokens = 5u;
		RunCapture fresh;
		{
			DualGpuEngine e;
			CHECK(e.init(copts, &err) == 0, err.c_str());
			CHECK(run_captured(e, r, fresh), "fresh generation: " + fresh.err);
			e.shutdown();
		}
		DualGpuEngine e;
		CHECK(e.init(copts, &err) == 0, err.c_str());
		std::vector<float> o;
		CHECK(e.embed_sequence(ids, EmbedPoolMode::Mean, true, o, &err) == 0, err.c_str());
		RunCapture g1;
		CHECK(run_captured(e, r, g1) && g1.stats.generated_ids == fresh.stats.generated_ids,
		      "generation after an embedding equals a fresh engine's");
		const PrefixCacheStats before = e.prefix_cache_stats();
		CHECK(e.embed_sequence(r.prompt_ids, EmbedPoolMode::LastToken, true, o, &err) == 0, err.c_str());
		const PrefixCacheStats after = e.prefix_cache_stats();
		CHECK(after.entries == before.entries && after.hits == before.hits && after.misses == before.misses,
		      "embed_sequence neither reads nor writes the prefix cache");
		RunCapture g2;
		CHECK(run_captured(e, r, g2) && g2.stats.generated_ids == fresh.stats.generated_ids,
		      "generation after more embeddings (prefix-cache hit path) still equals a fresh engine's");
		e.shutdown();
	}

	/* 6. Layer-split across two CPU backends: the head lives on the second backend. */
	{
		EngineOptions o = opts;
		o.mode          = ExecMode::LayerSplit;
		o.split_layer   = 1u;
		o.first_gpu     = GpuChoice::Cpu;
		o.second_gpu    = GpuChoice::Cpu;
		o.wire_f32      = true;
		DualGpuEngine e;
		CHECK(e.init(o, &err) == 0, err.c_str());
		std::vector<float> m, l;
		CHECK(e.embed_sequence(ids, EmbedPoolMode::Mean, false, m, &err) == 0, err.c_str());
		CHECK(e.embed_sequence(ids, EmbedPoolMode::LastToken, false, l, &err) == 0, err.c_str());
		CHECK(max_abs_diff(m, ref_mean) < 1e-4f && max_abs_diff(l, ref_last) < 1e-4f,
		      "layer-split embeddings equal the single-backend reference");
		RunCapture g;
		GenerateRequest r;
		r.prompt_ids = {1, 2, 3, 4};
		r.max_tokens = 3u;
		CHECK(run_captured(e, r, g), "layer-split generation after embeddings: " + g.err);
		e.shutdown();
	}

	/* 7. Native-MTP speculative engine: the target embeds, speculation keeps working afterwards. */
	{
		fs::path mtp_dir = tmp_root / "q35_mtp_embed";
		create_tiny_qwen35_mtp_dir(mtp_dir);
		DualGpuEngine e;
		CHECK(e.init(constrained_mtp_options(mtp_dir), &err) == 0, err.c_str());
		GenerateRequest r;
		r.prompt_ids = {1, 2, 3, 4, 5, 6};
		r.max_tokens = 10u;
		RunCapture before, after;
		CHECK(run_captured(e, r, before) && before.stats.spec_drafted > 0u, "speculative baseline");
		std::vector<float> o;
		CHECK(e.embed_sequence({1, 2, 3, 4, 5}, EmbedPoolMode::Mean, true, o, &err) == 0 &&
			      o.size() == e.config().d_model && std::fabs(vec_l2(o) - 1.0) < 1e-5,
		      "speculative engine embeds on its target");
		CHECK(run_captured(e, r, after) && after.stats.generated_ids == before.stats.generated_ids &&
			      after.stats.spec_drafted > 0u,
		      "speculative generation after an embedding is unchanged");
		e.shutdown();
	}

	/* 8. Metal 4: the same pooled vectors as the CPU reference. */
	char metal_note[128] = "";
	if (!cpu_only) {
		EngineOptions mo = opts;
		mo.mode          = ExecMode::SingleMetal;
		DualGpuEngine e;
		CHECK(e.init(mo, &err) == 0, err.c_str());
		std::vector<float> m, l, mu;
		CHECK(e.embed_sequence(ids, EmbedPoolMode::Mean, false, m, &err) == 0, err.c_str());
		CHECK(e.embed_sequence(ids, EmbedPoolMode::LastToken, false, l, &err) == 0, err.c_str());
		CHECK(e.embed_sequence(ids, EmbedPoolMode::Mean, true, mu, &err) == 0, err.c_str());
		const float dm = max_abs_diff(m, mean_raw), dl = max_abs_diff(l, last_raw), du = max_abs_diff(mu, mean_unit);
		CHECK(dm < 1e-3f && dl < 1e-3f && du < 1e-3f,
		      "Metal vs CPU embedding parity: mean " + std::to_string(dm) + " last " + std::to_string(dl) + " unit " +
			      std::to_string(du));
		std::snprintf(metal_note, sizeof(metal_note), ", Metal parity max_abs mean %.2e last %.2e unit %.2e", dm, dl, du);
		GenerateRequest r;
		r.prompt_ids = {1, 2, 3, 4};
		r.max_tokens = 3u;
		RunCapture g;
		CHECK(run_captured(e, r, g), "metal generation after embeddings: " + g.err);
		e.shutdown();
	}
	std::printf("[PASS] embed_sequence_engine (%s): pooling, normalization, idempotence, -EBUSY, prefix-cache isolation, "
		    "layer-split, MTP engine%s\n",
		    cpu_only ? "cpu" : "cpu+metal", metal_note);
}

/*
 * Inkling 2's output head is a depth mix of every block state, so "the hidden state before lm_head" is a
 * model-specific computation on each backend. The rows must be lm_head's exact input, and the engine must pool the
 * same rows in every topology: single device, both layer-split owners, expert split, and CPU vs Metal.
 */
void test_embed_sequence_inkling2(const fs::path &tmp_root, bool cpu_only)
{
	namespace ik           = ink2_synth;
	const std::string path = (tmp_root / "ink2_embed.gguf").string();
	/* The same non-default RMS epsilon as the Metal parity checkpoints: a head that used the wrong norm diverges. */
	CHECK(!ik::write_model(path, 53u, false, ik::kPasses, false, 1e-2f).empty(), "write the synthetic Inkling 2 checkpoint");
	const std::vector<int32_t> ids = {3, 17, 5, 29, 11, 2, 38, 7, 21};
	const uint32_t T = static_cast<uint32_t>(ids.size()), D = ik::kD, V = ik::kVocab;
	std::string err;

	auto unit_of = [](std::vector<float> v) {
		const double n = vec_l2(v);
		for (float &x : v)
			x = static_cast<float>(static_cast<double>(x) / n);
		return v;
	};
	auto cosine = [](const std::vector<float> &a, const std::vector<float> &b) {
		double dot = 0.0, na = 0.0, nb = 0.0;
		for (size_t i = 0u; i < a.size() && i < b.size(); i++) {
			dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
			na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
			nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
		}
		return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
	};

	/* 1. Backend contract on the standalone Inkling 2 CPU backend. */
	std::vector<float> rows(static_cast<size_t>(T) * D);
	{
		std::unique_ptr<ModelStore> store;
		ModelConfig cfg;
		CHECK(open_model_store(path, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0, "open: " + err);
		auto be = create_inkling2_cpu_backend();
		CHECK(be->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "load the Inkling 2 CPU backend");
		KvPoolConfig kv{};
		kv.max_seq_len = 64u;
		kv.max_slots   = 1u;
		CHECK(be->alloc_state_paged(kv) == 0, "allocate paged state");
		CHECK(be->extract_last_hidden(T, rows.data()) == -EINVAL, "before any forward pass there is nothing to extract");
		CHECK(be->embed_tokens(ids.data(), T) == 0 && be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, T) == 0,
		      "prefill the sequence");
		CHECK(be->extract_last_hidden(T, rows.data()) == 0, "extract_last_hidden");
		CHECK(be->extract_last_hidden(0u, rows.data()) == -EINVAL && be->extract_last_hidden(T + 1u, rows.data()) == -EINVAL &&
			      be->extract_last_hidden(T, nullptr) == -EINVAL,
		      "zero rows, rows beyond what ran, and a null buffer are refused");

		std::vector<float> first_row(rows.begin(), rows.begin() + D), last_row(rows.end() - D, rows.end());
		CHECK(max_abs_diff(first_row, last_row) > 1e-3f, "rows of different positions differ (non-degenerate stack)");

		std::vector<float> logits(static_cast<size_t>(T) * V), again(rows.size());
		CHECK(be->final_norm_and_lm_head(T, false, logits.data()) == 0, "lm_head over every row");
		CHECK(be->extract_last_hidden(T, again.data()) == 0 && again == rows,
		      "extraction is repeatable and leaves the finished stack intact");
		std::vector<float> logits2(logits.size());
		CHECK(be->final_norm_and_lm_head(T, false, logits2.data()) == 0 && logits2 == logits,
		      "extraction does not disturb the logits path");

		/* Softcapped lm_head applied to the extracted rows reproduces the backend's logits exactly. */
		std::vector<float> head;
		CHECK(load_weight_f32(store->find_tensor("output.weight"), head) == 0 && head.size() >= static_cast<size_t>(V) * D,
		      "output.weight dequantizes");
		const double cap = cfg.inkling2.final_logit_softcap;
		CHECK(cap > 0.0, "the synthetic checkpoint softcaps its logits");
		double worst = 0.0;
		for (uint32_t t = 0u; t < T; t++) {
			for (uint32_t v = 0u; v < V; v++) {
				double z = 0.0;
				for (uint32_t d = 0u; d < D; d++)
					z += static_cast<double>(head[static_cast<size_t>(v) * D + d]) *
					     static_cast<double>(rows[static_cast<size_t>(t) * D + d]);
				const double want = std::tanh(z / cap) * cap;
				worst             = std::max(worst, std::fabs(want - static_cast<double>(logits[static_cast<size_t>(t) * V + v])));
			}
		}
		CHECK(worst < 1e-4, "softcap(lm_head . extracted row) must equal the logits; worst diff " + std::to_string(worst));
	}

	std::vector<float> want_mean(D, 0.0f), want_last(rows.end() - D, rows.end());
	{
		std::vector<double> acc(D, 0.0);
		for (uint32_t t = 0u; t < T; t++)
			for (uint32_t d = 0u; d < D; d++)
				acc[d] += static_cast<double>(rows[static_cast<size_t>(t) * D + d]);
		for (uint32_t d = 0u; d < D; d++)
			want_mean[d] = static_cast<float>(acc[d] / static_cast<double>(T));
	}
	CHECK(max_abs_diff(want_mean, want_last) > 1e-3f, "mean and last-token pooling differ on this model");

	auto make_opts = [&](ExecMode mode) {
		EngineOptions o;
		o.model_path         = path;
		o.mode               = mode;
		o.context_len        = 48u;
		o.prefill_chunk      = 4u; /* nine tokens run as 4 + 4 + 1 */
		o.prefix_cache_slots = 0u;
		o.max_batch_size     = 2u;
		o.temperature        = 0.0f;
		o.matmul_path        = MatmulPath::Scalar;
		return o;
	};
	struct Pooled {
		std::vector<float> mean, last, unit_mean;
		std::vector<int32_t> gen_after; /* greedy decode of the same prompt after the embeddings */
	};
	auto embed_all = [&](const EngineOptions &o, Pooled &p, std::string &why) -> bool {
		DualGpuEngine e;
		if (e.init(o, &why) != 0)
			return false;
		if (e.embed_sequence(ids, EmbedPoolMode::Mean, false, p.mean, &why) != 0 ||
		    e.embed_sequence(ids, EmbedPoolMode::LastToken, false, p.last, &why) != 0 ||
		    e.embed_sequence(ids, EmbedPoolMode::Mean, true, p.unit_mean, &why) != 0) {
			e.shutdown();
			return false;
		}
		GenerateRequest r;
		r.prompt_ids = ids;
		r.max_tokens = 4u;
		RunCapture g;
		const bool ok = run_captured(e, r, g);
		why           = g.err;
		p.gen_after   = g.stats.generated_ids;
		e.shutdown();
		return ok;
	};
	std::vector<int32_t> gen_plain;
	{
		DualGpuEngine e;
		CHECK(e.init(make_opts(ExecMode::SingleCpu), &err) == 0, err.c_str());
		GenerateRequest r;
		r.prompt_ids = ids;
		r.max_tokens = 4u;
		RunCapture g;
		CHECK(run_captured(e, r, g) && !g.stats.generated_ids.empty(), "plain Inkling 2 decode: " + g.err);
		gen_plain = g.stats.generated_ids;
		e.shutdown();
	}

	/* 2. Engine pooling over chunked prefill equals the pooled backend rows, and generation afterwards is unchanged. */
	Pooled cpu;
	CHECK(embed_all(make_opts(ExecMode::SingleCpu), cpu, err), "single-cpu engine embeddings: " + err);
	CHECK(max_abs_diff(cpu.mean, want_mean) < 1e-4f && max_abs_diff(cpu.last, want_last) < 1e-4f,
	      "engine mean/last pooling equals the pooled backend rows: mean " + std::to_string(max_abs_diff(cpu.mean, want_mean)) +
		      " last " + std::to_string(max_abs_diff(cpu.last, want_last)));
	CHECK(std::fabs(vec_l2(cpu.unit_mean) - 1.0) < 1e-5 && max_abs_diff(cpu.unit_mean, unit_of(want_mean)) < 1e-4f,
	      "L2 normalization is applied to the mean-pooled vector");
	CHECK(cpu.gen_after == gen_plain, "Inkling 2 decode after embeddings equals a decode on a fresh engine");

	/* 3. CPU+CPU topologies hand the rows back from whichever device owns the head. */
	struct Topo {
		const char *name;
		ExecMode    mode;
		uint32_t    split_layer;
	};
	const Topo topos[] = {
		{"layer-split at 0 (head owner holds every layer)", ExecMode::LayerSplit, 0u},
		{"layer-split at loop start", ExecMode::LayerSplit, ik::kLoopStart},
		{"layer-split mid-core (n_bank > 0 boundary)", ExecMode::LayerSplit, ik::kLoopStart + 1u},
		{"layer-split after the loop", ExecMode::LayerSplit, ik::kLoopEnd},
		{"expert-split", ExecMode::ExpertSplit, 0u},
	};
	for (const Topo &tp : topos) {
		EngineOptions o = make_opts(tp.mode);
		o.first_gpu     = GpuChoice::Cpu;
		o.second_gpu    = GpuChoice::Cpu;
		o.wire_f32      = true;
		o.split_layer   = tp.split_layer;
		o.expert_ratio  = 0.5f;
		Pooled p;
		CHECK(embed_all(o, p, err), std::string("cpu+cpu ") + tp.name + ": " + err);
		CHECK(max_abs_diff(p.mean, cpu.mean) < 1e-4f && max_abs_diff(p.last, cpu.last) < 1e-4f &&
			      max_abs_diff(p.unit_mean, cpu.unit_mean) < 1e-4f,
		      std::string("cpu+cpu ") + tp.name + " embeddings equal single-cpu: mean " +
			      std::to_string(max_abs_diff(p.mean, cpu.mean)) + " last " + std::to_string(max_abs_diff(p.last, cpu.last)));
		CHECK(p.gen_after == gen_plain, std::string("cpu+cpu ") + tp.name + ": decode after embeddings is unchanged");
	}

	/* 4. Metal 4: the depth head runs on the GPU for single-Metal and for either layer-split owner. */
	char metal_note[192] = "";
	if (!cpu_only) {
		struct MetalCase {
			const char *name;
			ExecMode    mode;
			GpuChoice   first, second;
			uint32_t    split_layer;
		};
		const MetalCase mcases[] = {
			{"single-metal", ExecMode::SingleMetal, GpuChoice::Metal, GpuChoice::Cpu, 0u},
			{"Metal+CPU layer-split mid-core", ExecMode::LayerSplit, GpuChoice::Metal, GpuChoice::Cpu, ik::kLoopStart + 1u},
			{"CPU+Metal layer-split mid-core", ExecMode::LayerSplit, GpuChoice::Cpu, GpuChoice::Metal, ik::kLoopStart + 1u},
			{"CPU+Metal layer-split at loop start", ExecMode::LayerSplit, GpuChoice::Cpu, GpuChoice::Metal, ik::kLoopStart},
		};
		double worst_raw = 0.0, worst_cos_gap = 0.0;
		for (const MetalCase &mc : mcases) {
			EngineOptions o = make_opts(mc.mode);
			o.first_gpu     = mc.first;
			o.second_gpu    = mc.second;
			o.wire_f32      = true;
			o.split_layer   = mc.split_layer;
			Pooled p;
			CHECK(embed_all(o, p, err), std::string(mc.name) + ": " + err);
			const double dm = max_abs_diff(p.mean, cpu.mean), dl = max_abs_diff(p.last, cpu.last);
			const double cm = cosine(p.mean, cpu.mean), cl = cosine(p.last, cpu.last);
			worst_raw       = std::max({worst_raw, dm, dl});
			worst_cos_gap   = std::max({worst_cos_gap, 1.0 - cm, 1.0 - cl});
			CHECK(dm < 5e-3 && dl < 5e-3 && cm > 0.9999 && cl > 0.9999,
			      std::string(mc.name) + " vs CPU: mean max_abs " + std::to_string(dm) + " last " + std::to_string(dl) +
				      " cosine " + std::to_string(cm) + "/" + std::to_string(cl));
			CHECK(std::fabs(vec_l2(p.unit_mean) - 1.0) < 1e-5, std::string(mc.name) + ": unit-length mean embedding");
			CHECK(!p.gen_after.empty(), std::string(mc.name) + ": decode after embeddings runs");
		}
		std::snprintf(metal_note, sizeof(metal_note), ", Metal parity worst max_abs %.2e (cosine gap %.1e)", worst_raw,
			      worst_cos_gap);
	}
	fs::remove(path);
	std::printf("[PASS] embed_sequence_inkling2 (%s): rows == lm_head input, pooling, single/layer-split/expert-split%s\n",
		    cpu_only ? "cpu" : "cpu+metal", metal_note);
}

bool base64_decode(const std::string &s, std::vector<uint8_t> &out)
{
	static const std::string tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	out.clear();
	uint32_t acc = 0u;
	int bits     = 0;
	for (char c : s) {
		if (c == '=')
			break;
		const size_t p = tbl.find(c);
		if (p == std::string::npos)
			return false;
		acc = (acc << 6) | static_cast<uint32_t>(p);
		bits += 6;
		if (bits >= 8) {
			bits -= 8;
			out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
		}
	}
	return true;
}

/* data[i].embedding as floats, from either encoding_format. */
bool embedding_of(const JsonValue &resp, size_t index, std::vector<float> &out)
{
	out.clear();
	const JsonValue *data = resp.find("data");
	if (!data || !data->is_array() || index >= data->as_array().size())
		return false;
	const JsonValue *e = data->as_array()[index].find("embedding");
	if (!e)
		return false;
	if (e->is_string()) {
		std::vector<uint8_t> bytes;
		if (!base64_decode(e->as_string(), bytes) || bytes.size() % 4u != 0u)
			return false;
		for (size_t i = 0; i < bytes.size(); i += 4u) {
			const uint32_t u = static_cast<uint32_t>(bytes[i]) | (static_cast<uint32_t>(bytes[i + 1u]) << 8) |
					   (static_cast<uint32_t>(bytes[i + 2u]) << 16) | (static_cast<uint32_t>(bytes[i + 3u]) << 24);
			float f = 0.0f;
			std::memcpy(&f, &u, 4);
			out.push_back(f);
		}
		return true;
	}
	if (!e->is_array())
		return false;
	for (const JsonValue &v : e->as_array()) {
		if (!v.is_number() || !std::isfinite(v.as_double()))
			return false;
		out.push_back(static_cast<float>(v.as_double()));
	}
	return true;
}

void test_serve_embeddings(const fs::path &dir, bool cpu_only)
{
	ServerOptions so         = constrained_server_opts(dir, "q35-embed");
	so.engine.prefill_chunk  = 4u;
	so.engine.max_batch_size = 2u;
	CinderServer srv;
	std::string err;
	CHECK(srv.start(so, &err) == 0, err.c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();
	const uint32_t D    = 64u;
	auto embed          = [&](const std::string &body) { return post_path(port, "/v1/embeddings", body); };
	auto parsed         = [&](const std::string &body, JsonValue &j) {
		const std::string r = embed(body);
		j                   = parse_resp_json(r);
		return r.find("200 OK") != std::string::npos && j.is_object();
	};

	/* 1. A string input: the OpenAI list shape, unit-norm d_model floats, usage counts. */
	JsonValue single;
	std::vector<float> single_vec;
	{
		CHECK(parsed(R"({"model":"x","input":"abcdef"})", single), "string input must succeed");
		CHECK(single.find("object") && single.find("object")->as_string() == "list" &&
			      single.find("model") && single.find("model")->as_string() == "q35-embed",
		      "list envelope: " + json_stringify(single).substr(0, 120));
		const JsonValue *data = single.find("data");
		CHECK(data && data->as_array().size() == 1u && data->as_array()[0].find("object")->as_string() == "embedding" &&
			      data->as_array()[0].find("index")->as_int() == 0,
		      "data[0] shape");
		CHECK(embedding_of(single, 0u, single_vec) && single_vec.size() == D, "embedding has d_model floats");
		CHECK(std::fabs(vec_l2(single_vec) - 1.0) < 1e-4, "embeddings are unit length");
		const JsonValue *usage = single.find("usage");
		CHECK(usage && usage->find("prompt_tokens")->as_int() == 6 && usage->find("total_tokens")->as_int() == 6,
		      "usage counts the six prompt tokens");
	}
	/* 2. An array of strings is a batch; equal text gives an equal vector. */
	{
		JsonValue j;
		CHECK(parsed(R"({"input":["abc","def","abcdef"]})", j), "string array must succeed");
		CHECK(j.find("data")->as_array().size() == 3u, "one embedding per input");
		std::vector<float> a, b, c;
		CHECK(embedding_of(j, 0u, a) && embedding_of(j, 1u, b) && embedding_of(j, 2u, c), "all three decode");
		for (size_t i = 0; i < 3u; i++)
			CHECK(j.find("data")->as_array()[i].find("index")->as_int() == static_cast<int64_t>(i), "indices count up");
		CHECK(max_abs_diff(c, single_vec) < 1e-6f, "the same text embeds identically in a batch");
		CHECK(max_abs_diff(a, b) > 1e-4f && max_abs_diff(a, c) > 1e-4f, "different texts embed differently");
		CHECK(j.find("usage")->find("prompt_tokens")->as_int() == 12, "usage sums every input (3 + 3 + 6)");
	}
	/* 3. Token-id inputs: one flat array is one input, an array of arrays is a batch. */
	{
		JsonValue j;
		std::vector<float> v;
		CHECK(parsed(R"({"input":[0,1,2,3,4,5]})", j) && j.find("data")->as_array().size() == 1u, "token-id array");
		CHECK(embedding_of(j, 0u, v) && max_abs_diff(v, single_vec) < 1e-6f,
		      "ids 0..5 are the tokens of \"abcdef\" and give the same vector");
		CHECK(parsed(R"({"input":[[0,1,2],[3,4,5]]})", j) && j.find("data")->as_array().size() == 2u,
		      "array of token-id arrays");
		CHECK(j.find("usage")->find("prompt_tokens")->as_int() == 6, "usage counts token ids");
	}
	/* 4. base64: little-endian IEEE-754 float32, identical values to the float encoding. */
	{
		JsonValue j;
		std::vector<float> v;
		CHECK(parsed(R"({"input":"abcdef","encoding_format":"base64"})", j), "base64 request");
		CHECK(j.find("data")->as_array()[0].find("embedding")->is_string(), "embedding is a base64 string");
		CHECK(embedding_of(j, 0u, v) && v.size() == D && max_abs_diff(v, single_vec) < 1e-7f,
		      "base64 decodes to the float embedding");
		CHECK(parsed(R"({"input":"abcdef","encoding_format":"float"})", j) &&
			      j.find("data")->as_array()[0].find("embedding")->is_array(),
		      "explicit float format");
	}
	/* 5. Matryoshka dimensions: a re-normalized prefix. */
	{
		JsonValue j;
		std::vector<float> v;
		CHECK(parsed(R"({"input":"abcdef","dimensions":16})", j), "dimensions request");
		CHECK(embedding_of(j, 0u, v) && v.size() == 16u && std::fabs(vec_l2(v) - 1.0) < 1e-4,
		      "16 dimensions, unit norm");
		std::vector<float> prefix(single_vec.begin(), single_vec.begin() + 16);
		const double n = vec_l2(prefix);
		for (float &x : prefix)
			x = static_cast<float>(static_cast<double>(x) / n);
		CHECK(max_abs_diff(v, prefix) < 1e-5f, "the truncated vector is the re-normalized prefix");
		CHECK(parsed(R"({"input":"abcdef","dimensions":64})", j) && embedding_of(j, 0u, v) &&
			      max_abs_diff(v, single_vec) < 1e-6f,
		      "dimensions == d_model changes nothing");
	}
	/* 6. Pooling mode. */
	{
		JsonValue j;
		std::vector<float> last, mean;
		CHECK(parsed(R"({"input":"abcdef","pooling":"last"})", j) && embedding_of(j, 0u, last) &&
			      std::fabs(vec_l2(last) - 1.0) < 1e-4,
		      "last-token pooling");
		CHECK(max_abs_diff(last, single_vec) > 1e-4f, "last-token pooling differs from the default mean pooling");
		CHECK(parsed(R"({"input":"abcdef","pooling":"mean"})", j) && embedding_of(j, 0u, mean) &&
			      max_abs_diff(mean, single_vec) < 1e-6f,
		      "explicit mean pooling is the default");
		CHECK(parsed(R"({"input":"x","pooling":"last"})", j), "single-token input with last pooling");
	}
	/* 7. Rejected requests are HTTP 400. */
	{
		std::string many = R"({"input":[)";
		for (int i = 0; i < 65; i++)
			many += (i ? ",\"a\"" : "\"a\"");
		many += "]}";
		std::string sixty_four = R"({"input":[)";
		for (int i = 0; i < 64; i++)
			sixty_four += (i ? ",\"a\"" : "\"a\"");
		sixty_four += "]}";
		JsonValue j;
		CHECK(parsed(sixty_four, j) && j.find("data")->as_array().size() == 64u, "exactly 64 inputs are accepted");
		const std::string long_text = std::string(R"({"input":")") + std::string(5000u, 'a') + "\"}";
		const std::vector<std::pair<std::string, const char *>> bad = {
			{R"({"model":"x"})", "input"},
			{R"({"input":""})", "input"},
			{R"({"input":null})", "input"},
			{R"({"input":[]})", "input"},
			{R"({"input":[""]})", "input"},
			{R"({"input":[[]]})", "input"},
			{R"({"input":5})", "input"},
			{R"({"input":[1,"a"]})", "input"},
			{R"({"input":[-1]})", "token"},
			{R"({"input":[999999]})", "token"},
			{R"({"input":[1.5]})", "input"},
			{many, "64"},
			{R"({"input":"abc","dimensions":0})", "dimensions"},
			{R"({"input":"abc","dimensions":-1})", "dimensions"},
			{R"({"input":"abc","dimensions":65})", "dimensions"},
			{R"({"input":"abc","dimensions":1.5})", "dimensions"},
			{R"({"input":"abc","dimensions":"16"})", "dimensions"},
			{R"({"input":"abc","encoding_format":"int8"})", "encoding_format"},
			{R"({"input":"abc","encoding_format":5})", "encoding_format"},
			{R"({"input":"abc","pooling":"max"})", "pooling"},
			{long_text, "context"},
		};
		for (const auto &b : bad) {
			const std::string r = embed(b.first);
			CHECK(r.find("400 Bad Request") != std::string::npos && http_body(r).find(b.second) != std::string::npos,
			      "must reject " + b.first.substr(0, 80) + ": " + http_body(r));
		}
		const std::string rg = http_request(port, "GET /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(rg.find("405 Method Not Allowed") != std::string::npos, "GET is a 405");
		JsonValue ok;
		CHECK(parsed(R"({"input":"abc","dimensions":null,"encoding_format":null,"pooling":null,"user":"u"})", ok),
		      "null optional fields and user are accepted");
	}
	/* 8. Embeddings interleave with generation: neither corrupts the other, in both directions. */
	{
		const std::string chat_body =
			R"({"model":"q35-embed","messages":[{"role":"user","content":"abcabc"}],"max_tokens":24,"temperature":0})";
		const std::string want_chat = first_content(parse_resp_json(post_chat(port, chat_body)));
		CHECK(!want_chat.empty(), "baseline chat content");
		std::atomic<int> chat_bad{0}, embed_bad{0};
		std::atomic<bool> stop_chat{false};
		std::vector<std::thread> chats;
		for (int t = 0; t < 2; t++) {
			chats.emplace_back([&]() {
				while (!stop_chat.load(std::memory_order_relaxed)) {
					const std::string r = post_chat(port, chat_body);
					if (r.find("200 OK") == std::string::npos || first_content(parse_resp_json(r)) != want_chat)
						chat_bad.fetch_add(1);
				}
			});
		}
		std::thread embedder([&]() {
			for (int i = 0; i < 12; i++) {
				JsonValue j;
				std::vector<float> v;
				if (!parsed(R"({"input":"abcdef"})", j) || !embedding_of(j, 0u, v) || max_abs_diff(v, single_vec) > 1e-6f)
					embed_bad.fetch_add(1);
			}
		});
		embedder.join();
		stop_chat.store(true, std::memory_order_relaxed);
		for (auto &t : chats)
			t.join();
		CHECK(embed_bad.load() == 0, "embeddings under concurrent generation must equal the idle embedding");
		CHECK(chat_bad.load() == 0, "generation under concurrent embeddings must equal the idle generation");

		/* 8b. A flood of embeddings cannot starve generation: after every embedding generation gets a turn.
		 * Each flood request is a 24-input batch, so the worker holds an embedding for far longer than a client
		 * needs to send the next one and the embedding queue is never empty while the flood runs. */
		std::string flood_body = R"({"input":[)";
		for (int i = 0; i < 24; i++)
			flood_body += std::string(i ? "," : "") + R"("abcdefghijklmnopqrstuvwxyzabcdefghijklmn")";
		flood_body += "]}";
		std::vector<float> flood_ref;
		{
			JsonValue j;
			CHECK(parsed(flood_body, j) && embedding_of(j, 0u, flood_ref) && flood_ref.size() == D,
			      "idle flood-batch embedding");
		}
		std::atomic<bool> flood_stop{false};
		std::atomic<int> flood_bad{0};
		std::vector<std::thread> flood;
		for (int t = 0; t < 4; t++) {
			flood.emplace_back([&]() {
				const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
				while (!flood_stop.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
					JsonValue j;
					std::vector<float> v;
					if (!parsed(flood_body, j) || j.find("data")->as_array().size() != 24u ||
					    !embedding_of(j, 23u, v) || max_abs_diff(v, flood_ref) > 1e-6f)
						flood_bad.fetch_add(1);
				}
			});
		}
		/* Let the flood saturate the embedding queue before the first chat arrives. */
		std::this_thread::sleep_for(std::chrono::milliseconds(100));
		const auto chat_t0 = std::chrono::steady_clock::now();
		int chats_ok       = 0;
		for (int i = 0; i < 3; i++)
			chats_ok += (first_content(parse_resp_json(post_chat(port, chat_body))) == want_chat) ? 1 : 0;
		const double chat_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - chat_t0).count();
		flood_stop.store(true, std::memory_order_relaxed);
		for (auto &t : flood)
			t.join();
		CHECK(flood_bad.load() == 0, "embeddings during a flood still equal the idle embedding");
		CHECK(chats_ok == 3, "chat requests during an embedding flood succeed with the idle output");
		CHECK(chat_s < 4.0, "three chat requests took " + std::to_string(chat_s) +
					    " s under an embedding flood: generation starved");
	}
	/* 9. Telemetry. */
	CHECK(metric_u64(port, "cinder_serve_embedding_requests_total") >= 10u, "embedding request counter");
	srv.stop();

	/* 10. Metal 4 server vs CPU server: the same pooled vectors. */
	if (!cpu_only) {
		ServerOptions mo = so;
		mo.engine.mode   = ExecMode::SingleMetal;
		CinderServer msrv;
		CHECK(msrv.start(mo, &err) == 0 && msrv.wait_ready(30000u, &err) == 0, err.c_str());
		const uint16_t mport = msrv.bound_port();
		for (const char *body : {R"({"input":"abcdef","pooling":"last"})", R"({"input":["abc","fedcba"],"dimensions":16})"}) {
			const std::string mr = post_path(mport, "/v1/embeddings", body);
			CHECK(mr.find("200 OK") != std::string::npos, "Metal embeddings: " + http_body(mr));
		}
		std::vector<float> mv;
		const JsonValue mj = parse_resp_json(post_path(mport, "/v1/embeddings", R"({"input":"abcdef"})"));
		CHECK(embedding_of(mj, 0u, mv) && max_abs_diff(mv, single_vec) < 1e-3f,
		      "Metal server embedding matches the CPU server: " + std::to_string(max_abs_diff(mv, single_vec)));
		msrv.stop();
	}
	std::printf("[PASS] serve_embeddings (%s): string/array/token-id inputs, base64, dimensions, pooling, 400s, "
		    "interleaved generation%s\n",
		    cpu_only ? "cpu" : "cpu+metal", cpu_only ? "" : ", Metal parity");
}

/*
 * An embedding occupies the engine like any request: /v1/status and /metrics report the server busy for the whole job and
 * idle again by the time the response arrives. A single-slot speculative server reports speculation only for work that can
 * speculate: never for an embedding, nor for a request with penalties, bias or logprobs.
 */
void test_embedding_telemetry_single_slot(const fs::path &tmp_root)
{
	fs::path mtp_dir = tmp_root / "q35_mtp_telemetry";
	create_tiny_qwen35_mtp_dir(mtp_dir);
	ServerOptions so         = constrained_server_opts(mtp_dir, "q35-spec-telemetry");
	so.engine.mode           = ExecMode::Speculative;
	so.engine.draft_mode     = DraftMode::Mtp;
	so.engine.target_gpu     = GpuChoice::Cpu;
	so.engine.draft_gpu      = GpuChoice::Cpu;
	so.engine.draft_tokens   = 2u;
	so.engine.wire_f32       = true;
	so.engine.max_batch_size = 1u;
	CinderServer srv;
	std::string err;
	CHECK(srv.start(so, &err) == 0, err.c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	struct Snap {
		int64_t active      = -1; /* -1: the sample could not be read */
		int64_t spec        = -1;
		bool    busy_phase  = false;
		bool    from_status = false;
	};
	/* One telemetry snapshot, from /v1/status (JSON) or /metrics (text): both are fed by the same counters. */
	auto sample = [&](bool use_status) {
		Snap s;
		s.from_status = use_status;
		if (use_status) {
			const std::string r = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
			JsonValue root;
			if (json_parse(http_body(r), root) != 0 || !root.is_object() || !root.find("data") ||
			    root.find("data")->as_array().empty())
				return s;
			const JsonValue *c  = root.find("data")->as_array()[0].find("cinder");
			const JsonValue *st = c ? c->find("status") : nullptr;
			const JsonValue *bo = c ? c->find("batch") : nullptr;
			if (!st || !bo || !st->find("active_requests") || !st->find("phase") || !bo->find("spec_mode_active"))
				return s;
			s.active     = st->find("active_requests")->as_int(-1);
			s.busy_phase = st->find("phase")->as_string() == "active";
			s.spec       = bo->find("spec_mode_active")->as_bool(false) ? 1 : 0;
		} else {
			const std::string m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
			auto value          = [&](const char *name) -> int64_t {
				const std::string key = std::string("\n") + name + " ";
				const size_t p        = m.find(key);
				if (p == std::string::npos)
					return -1;
				return static_cast<int64_t>(std::strtoll(m.c_str() + p + key.size(), nullptr, 10));
			};
			s.active     = value("cinder_serve_active_requests");
			s.spec       = value("cinder_serve_spec_mode_active");
			s.busy_phase = s.active > 0;
		}
		return s;
	};
	/* Samples /v1/status and /metrics in turn while `work` runs on another thread. */
	auto observe = [&](auto &&work) {
		std::vector<Snap> snaps;
		std::atomic<bool> finished{false};
		std::thread runner([&]() {
			work();
			finished.store(true, std::memory_order_release);
		});
		for (bool use_status = false; !finished.load(std::memory_order_acquire); use_status = !use_status)
			snaps.push_back(sample(use_status));
		runner.join();
		return snaps;
	};
	struct Seen {
		size_t busy           = 0u; /* samples with the request in flight */
		size_t busy_with_spec = 0u; /* ... that also reported speculation */
		size_t inconsistent   = 0u;
	};
	auto summarize = [](const std::vector<Snap> &snaps) {
		Seen s;
		for (const Snap &x : snaps) {
			if (x.active < 0)
				continue;
			if (x.active == 1) {
				s.busy++;
				if (x.spec == 1)
					s.busy_with_spec++;
			} else if (x.active != 0) {
				s.inconsistent++; /* a single-slot server never has more than one request in flight */
			}
			if (x.from_status && x.busy_phase != (x.active > 0))
				s.inconsistent++; /* the phase must agree with the count it was derived from */
		}
		return s;
	};
	auto idle_now = [&]() {
		const Snap s = sample(true), m = sample(false);
		return s.active == 0 && !s.busy_phase && s.spec == 0 && m.active == 0 && m.spec == 0;
	};

	CHECK(idle_now(), "an idle single-slot speculative server reports 0 active requests and no speculation");

	/* 1. A long embedding batch: busy for the whole job, never speculative, idle the moment the response is out. */
	{
		std::string embed_body = R"({"input":[)";
		for (int i = 0; i < 32; i++) {
			std::string text;
			for (int k = 0; k < 500; k++)
				text.push_back(static_cast<char>('a' + (i + 7 * k) % 26));
			embed_body += std::string(i ? "," : "") + "\"" + text + "\"";
		}
		embed_body += "]}";
		std::string resp;
		const std::vector<Snap> snaps = observe([&]() { resp = post_path(port, "/v1/embeddings", embed_body); });
		CHECK(resp.find("200 OK") != std::string::npos, "the long embedding batch succeeds: " + http_body(resp).substr(0, 200));
		const Seen seen = summarize(snaps);
		CHECK(seen.busy >= 5u, "the embedding must be reported in flight: " + std::to_string(seen.busy) + " busy samples of " +
					       std::to_string(snaps.size()));
		CHECK(seen.busy_with_spec == 0u, "spec_mode_active must stay 0 while an embedding runs (" +
							 std::to_string(seen.busy_with_spec) + " of " + std::to_string(seen.busy) + " busy samples)");
		CHECK(seen.inconsistent == 0u, "phase and active_requests must agree while an embedding runs");
		CHECK(idle_now(), "idle again as soon as the embedding response arrives");
	}

	/* 2. Penalties, bias and logprobs decode exactly through the batched path: no speculation is reported. */
	{
		const std::string body =
			R"({"model":"x","messages":[{"role":"user","content":"abcabc"}],"max_tokens":800,"temperature":0,)"
			R"("frequency_penalty":0.2,"logit_bias":{"45":-100,"46":-100,"47":-100},"logprobs":true,"top_logprobs":2,)"
			R"("chat_template_kwargs":{"enable_thinking":false}})";
		std::string resp;
		const std::vector<Snap> snaps = observe([&]() { resp = post_chat(port, body); });
		CHECK(resp.find("200 OK") != std::string::npos && resp.find("\"top_logprobs\"") != std::string::npos,
		      "the penalized logprob request succeeds with logprobs: " + http_body(resp).substr(0, 200));
		const Seen seen = summarize(snaps);
		CHECK(seen.busy >= 5u, "the penalized request must be reported in flight: " + std::to_string(seen.busy) +
					       " busy samples of " + std::to_string(snaps.size()));
		CHECK(seen.busy_with_spec == 0u, "spec_mode_active must stay 0 for a penalized / logprob request (" +
							 std::to_string(seen.busy_with_spec) + " of " + std::to_string(seen.busy) + " busy samples)");
		CHECK(seen.inconsistent == 0u, "phase and active_requests must agree during a penalized request");
		CHECK(idle_now(), "idle again after the penalized request");
	}

	/* 3. Control: a plain greedy request in the same server does report speculation, so the zeros above are meaningful. */
	{
		bool saw_spec = false;
		for (int attempt = 0; attempt < 6 && !saw_spec; attempt++) {
			std::string prompt;
			for (int k = 0; k < 3000; k++)
				prompt.push_back(static_cast<char>('a' + (attempt + 5 * k) % 26));
			const std::string body = R"({"model":"x","prompt":")" + prompt + R"(","max_tokens":8,"temperature":0})";
			std::string resp;
			const std::vector<Snap> snaps = observe([&]() { resp = post_path(port, "/v1/completions", body); });
			CHECK(resp.find("200 OK") != std::string::npos, "plain long-prompt request: " + http_body(resp).substr(0, 200));
			saw_spec = summarize(snaps).busy_with_spec > 0u;
		}
		CHECK(saw_spec, "a plain greedy request in a single-slot speculative server must report spec_mode_active");
		CHECK(idle_now(), "idle again after the plain request");
	}
	srv.stop();
	std::printf("[PASS] embedding_telemetry_single_slot: active_requests tracks embeddings, spec_mode_active stays 0 for "
		    "embeddings and penalized/logprob decode, plain requests still report speculation\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	bool cpu_only = false;
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--cpu-only") == 0)
			cpu_only = true;
	}

	test_json();
	test_reasoning_and_stop_filters();

	fs::path tmp_dir = fs::temp_directory_path() / ("cinder_serve_test_" + std::to_string(getpid()));
	fs::remove_all(tmp_dir);
	fs::path q35_dir = tmp_dir / "q35";
	create_tiny_qwen35_dir(q35_dir);
	fs::path q3_json_dir = tmp_dir / "q3_json";
	create_tiny_qwen3_dir(q3_json_dir, false, /*json_vocab=*/true);
	fs::path q35_json_dir = tmp_dir / "q35_json";
	create_tiny_qwen35_dir(q35_json_dir, /*json_vocab=*/true);

	test_stop_filter_with_eos(tmp_dir);
	test_hybrid_prefix_cache_parity(q35_dir, cpu_only);
	test_prefix_cache_extended(tmp_dir, q35_dir, cpu_only);
	test_loopback_http_server(q35_dir);
	test_utf8_streaming_no_stop(tmp_dir);
	test_loopback_concurrent_batch_sse(q35_dir, cpu_only);
	test_batched_backpressure_and_queued_cancel(q35_dir);
	test_batched_stop_under_active_load(q35_dir);
	test_serve_kv_pool_quant_and_enospc(q35_dir, /*cpu_only=*/true);
	test_serve_single_slot_kv_pool_cap_and_cleanup(q35_dir, /*cpu_only=*/true);
	test_serve_structured_outputs(q3_json_dir);
	test_serve_tool_calls(q3_json_dir, q35_json_dir);
	test_constrained_requests_use_speculation(tmp_dir);
	test_sampling_penalties_unit();
	test_sampling_validation_unit();
	test_sampling_logprob_unit();
	test_sampling_engine_parity(q35_dir, cpu_only);
	test_sampling_logprobs_with_stop_sequences(q35_json_dir);
	test_sampling_exact_in_every_mode(tmp_dir, q35_dir);
	test_sampling_engine_admission(q35_dir);
	test_sampling_survives_preemption(q35_dir);
	test_serve_sampling_http(q35_dir);
	test_embed_sequence_engine(q35_dir, tmp_dir, cpu_only);
	test_embed_sequence_inkling2(tmp_dir, cpu_only);
	test_serve_embeddings(q35_dir, cpu_only);
	test_embedding_telemetry_single_slot(tmp_dir);
	if (!cpu_only) {
		test_serve_kv_pool_quant_and_enospc(q35_dir, /*cpu_only=*/false);
		test_serve_single_slot_kv_pool_cap_and_cleanup(q35_dir, /*cpu_only=*/false);
	}

	fs::remove_all(tmp_dir);

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_serve: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_serve: ALL TESTS PASSED\n");
	return 0;
}
