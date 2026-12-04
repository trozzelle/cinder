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
#include "inkling2_synth.h"
#include "json.h"
#include "prefix_cache.h"
#include "reasoning_parser.h"
#include "scheduler.h"
#include "server.h"

#include <arpa/inet.h>
#include <atomic>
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

/* The tokens of the Inkling 2 chat template; the end of sampling token is the EOS. */
const char *const kInk2ChatTokens[] = {
	"<|message_user|>",     "<|message_model|>",    "<|message_system|>", "<|message_tool|>",
	"<|content_text|>",     "<|content_thinking|>", "<|content_xml|>",    "<|content_invoke_tool_json|>",
	"<|end_message|>",      "<|content_model_end_sampling|>",
};

/*
 * Synthetic inkling2_loop checkpoint (random weights, the ink2_synth recipe) whose tokenizer spells JSON and carries the Inkling 2
 * chat tokens, so the server can constrain, parse and stream native tool calls. Returns the path ("" on failure).
 */
std::string write_ink2_tool_model(const std::string &path, uint32_t seed)
{
	using namespace ink2_synth;
	std::vector<std::string> vocab;
	std::vector<uint32_t>    types;
	auto add = [&](const std::string &tok, uint32_t type) {
		vocab.push_back(tok);
		types.push_back(type);
	};
	for (int c = 0x20; c < 0x7F; c++)
		add(gpt2_spell(std::string(1, static_cast<char>(c))), 1u);
	add(gpt2_spell("\n"), 1u);
	for (const char *piece : {"get_weather", "get_time", "Paris", "Rome", "city", "unit", "UTC"})
		add(piece, 1u);
	for (const char *marker : kInk2ChatTokens)
		add(marker, 3u);
	const uint32_t V    = static_cast<uint32_t>(vocab.size());
	const uint32_t Vpad = (V + 31u) & ~31u;
	const uint32_t eos  = V - 1u;

	Synth s(seed);
	GgufWriter w;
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
	w.u32(a + "vocab_size", Vpad);
	w.u32(a + "vocab_size_unpadded", V);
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
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32_arr("tokenizer.ggml.token_type", types);
	w.u32("tokenizer.ggml.eos_token_id", eos);

	const uint32_t qd = kH * kHd, kvd = kHkv * kHd;
	w.tensor("token_embd.weight", {kD, Vpad}, kTypeQ8_0, s.q8_0(kD * Vpad, 0.01f));
	w.tensor("token_embd_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output.weight", {kD, Vpad}, kTypeQ8_0, s.q8_0(kD * Vpad, 0.004f));
	w.tensor("output_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
	for (uint32_t l = 0u; l < kLayers; l++) {
		const std::string b = "blk." + std::to_string(l) + ".";
		const bool swa = is_swa_layer(l);
		const uint32_t ext = swa ? kWindow : kExtent;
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
			w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeNvfp4, s.nvfp4(static_cast<size_t>(kFf) * kD * kExperts));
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
	return w.write(path) ? path : std::string();
}

/* choices[0].message.tool_calls of a chat completion (nullptr when absent). */
const JsonValue *message_tool_calls(const JsonValue &j)
{
	const JsonValue *ch  = first_choice(j);
	const JsonValue *msg = ch ? ch->find("message") : nullptr;
	return msg ? msg->find("tool_calls") : nullptr;
}

int64_t usage_prompt_tokens(const JsonValue &j)
{
	const JsonValue *u = j.is_object() ? j.find("usage") : nullptr;
	const JsonValue *p = u ? u->find("prompt_tokens") : nullptr;
	return p ? p->as_int(-1) : -1;
}

/*
 * Inkling 2 serves native tool calls: the prompt carries the declaration, calls and results in the chat template's markup,
 * forced calls are constrained to the exact <|message_model|>NAME<|content_invoke_tool_json|>{...}<|end_message|> form (the
 * marker tokens are emitted as single tokens) and parsed back into OpenAI tool_calls, whole or streamed.
 */
void test_serve_inkling2_tool_calls(const fs::path &tmp_root)
{
	const fs::path model = tmp_root / "ink2_tools.gguf";
	CHECK(!write_ink2_tool_model(model.string(), 11u).empty(), "write the synthetic inkling2 checkpoint");
	GgufFile gf;
	Tokenizer tok;
	std::string err;
	CHECK(gf.open(model.string(), &err) == 0 && tok.load_from_gguf(gf, &err) == 0, err);

	ServerOptions so             = constrained_server_opts(model, "ink2-tools");
	so.engine.prefix_cache_slots = 0u;
	CinderServer srv;
	CHECK(srv.start(so, &err) == 0, err.c_str());
	CHECK(srv.wait_ready(30000u, &err) == 0, err.c_str());
	const uint16_t port        = srv.bound_port();
	const std::string no_think = R"("chat_template_kwargs":{"enable_thinking":false})";
	JsonValue tools_json;
	CHECK(json_parse(kTestTools, tools_json) == 0, "tools JSON");

	auto req = [&](const std::string &messages, const std::string &choice, const std::string &extra) {
		return std::string(R"({"model":"ink2-tools","messages":)") + messages + "," + no_think +
		       R"(,"temperature":0,"max_tokens":400,"tools":)" + kTestTools + R"(,"tool_choice":)" + choice + extra + "}";
	};
	auto prompt_len = [&](const std::vector<ChatMessage> &msgs, bool with_tools) {
		std::vector<int32_t> ids;
		tok.format_messages(ArchKind::Inkling2Loop, msgs, true, /*enable_thinking=*/false, ids, nullptr, with_tools ? &tools_json : nullptr);
		return static_cast<int64_t>(ids.size());
	};
	auto user = [](const char *content) {
		ChatMessage m;
		m.role    = "user";
		m.content = content;
		return m;
	};
	const std::string weather_q = R"([{"role":"user","content":"Weather in Paris?"}])";

	/* 1. Required, one call, non-streaming: schema-valid call, null content, and the prompt is the template's render. */
	{
		const std::string r = post_chat(port, req(weather_q, R"("required")", R"(,"parallel_tool_calls":false)"));
		CHECK(r.find("200 OK") != std::string::npos, "required tool call request: " + http_body(r));
		const JsonValue j    = parse_resp_json(r);
		const JsonValue *chp = first_choice(j);
		const JsonValue *tcs = message_tool_calls(j);
		CHECK(chp && chp->find("finish_reason")->as_string() == "tool_calls" && chp->find("message")->find("content")->is_null() &&
			      tcs && tcs->as_array().size() == 1u && tool_call_ok(tcs->as_array()[0]),
		      "one schema-valid call with null content: " + http_body(r));
		CHECK(usage_prompt_tokens(j) == prompt_len({user("Weather in Paris?")}, true),
		      "the prompt carries the tool declaration: " + std::to_string(usage_prompt_tokens(j)) + " vs " +
			      std::to_string(prompt_len({user("Weather in Paris?")}, true)));
	}
	/* 2. Named function, streaming: one complete tool_calls delta, no content leaks (markers and JSON are held back). */
	{
		const SseSummary s = summarize_sse(post_chat(port, req(weather_q, R"({"type":"function","function":{"name":"get_time"}})",
								       R"(,"stream":true,"parallel_tool_calls":false)")));
		CHECK(s.done && s.finish == "tool_calls" && s.tool_calls.size() == 1u && s.tool_calls[0].find("index")->as_int(-1) == 0 &&
			      tool_call_ok(s.tool_calls[0], "get_time") && s.content.empty(),
		      "streamed named tool call, content='" + s.content + "'");
	}
	/* 3. Required with parallel calls allowed: every completed call is valid. */
	{
		const JsonValue j    = parse_resp_json(post_chat(port, req(weather_q, R"("required")", "")));
		const JsonValue *chp = first_choice(j);
		const JsonValue *tcs = message_tool_calls(j);
		CHECK(chp && chp->find("finish_reason") && tcs && !tcs->as_array().empty(), "parallel tool calls response");
		const std::string fr = chp->find("finish_reason")->as_string();
		CHECK(fr == "tool_calls" || fr == "length", "parallel tool calls finish: " + fr);
		for (const JsonValue &tc : tcs->as_array())
			CHECK(tool_call_ok(tc), "parallel tool call valid: " + json_stringify(tc));
	}
	/* 3b. Streaming parallel calls: indexed in order, each complete and valid. */
	{
		const SseSummary s = summarize_sse(post_chat(port, req(weather_q, R"("required")", R"(,"stream":true)")));
		CHECK(s.done && !s.tool_calls.empty() && (s.finish == "tool_calls" || s.finish == "length"),
		      "streamed parallel calls: finish=" + s.finish);
		for (size_t i = 0; i < s.tool_calls.size(); i++)
			CHECK(s.tool_calls[i].find("index")->as_int(-1) == static_cast<int64_t>(i) && tool_call_ok(s.tool_calls[i]),
			      "streamed parallel call " + std::to_string(i) + ": " + json_stringify(s.tool_calls[i]));
	}
	/* 4. Multi-turn: assistant tool_calls, a tool result and a named tool result in the history render as the template does. */
	{
		const std::string msgs =
			R"([{"role":"system","content":"Be brief."},{"role":"user","content":"Weather in Rome?"},)"
			R"({"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather",)"
			R"("arguments":"{\"city\":\"Rome\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"{\"temp\":21}"}])";
		ChatMessage sys = user("Be brief.");
		sys.role        = "system";
		ChatMessage asst;
		asst.role       = "assistant";
		asst.tool_calls = {ChatToolCall{"call_1", "get_weather", "{\"city\":\"Rome\"}"}};
		ChatMessage res;
		res.role         = "tool";
		res.content      = "{\"temp\":21}";
		res.tool_call_id = "call_1";
		const std::string r = post_chat(port, req(msgs, R"("required")", R"(,"parallel_tool_calls":false)"));
		const JsonValue j    = parse_resp_json(r);
		const JsonValue *tcs = message_tool_calls(j);
		CHECK(r.find("200 OK") != std::string::npos && tcs && tcs->as_array().size() == 1u && tool_call_ok(tcs->as_array()[0]),
		      "multi-turn tool conversation: " + http_body(r));
		CHECK(usage_prompt_tokens(j) == prompt_len({sys, user("Weather in Rome?"), asst, res}, true),
		      "history renders as the template does: " + std::to_string(usage_prompt_tokens(j)));
		/* The prompt ids are the encoding of the rendered template text: no BPE restart at any joint of the markup. */
		const std::vector<ChatMessage> convo = {sys, user("Weather in Rome?"), asst, res};
		std::string rendered;
		for (const ChatSegment &seg : tok.render_messages(ArchKind::Inkling2Loop, convo, true, /*enable_thinking=*/false, &tools_json))
			rendered += seg.text;
		std::vector<int32_t> convo_ids;
		tok.format_messages(ArchKind::Inkling2Loop, convo, true, /*enable_thinking=*/false, convo_ids, nullptr, &tools_json);
		CHECK(convo_ids == tok.encode(rendered, false, true), "prompt ids equal encode() of the rendered text");

		/* An explicit name on the tool message wins over the call it answers; the legacy "function" role is a tool result. */
		const std::string named =
			R"([{"role":"user","content":"Weather in Rome?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1",)"
			R"("type":"function","function":{"name":"get_weather","arguments":"{}"}}]},)"
			R"({"role":"tool","tool_call_id":"call_1","name":"legacy_fn","content":"x"},{"role":"function","name":"only_name","content":"y"}])";
		ChatMessage asst2;
		asst2.role       = "assistant";
		asst2.tool_calls = {ChatToolCall{"call_1", "get_weather", "{}"}};
		ChatMessage t1;
		t1.role         = "tool";
		t1.content      = "x";
		t1.tool_call_id = "call_1";
		t1.name         = "legacy_fn";
		ChatMessage t2;
		t2.role    = "tool";
		t2.content = "y";
		t2.name    = "only_name";
		const JsonValue jn = parse_resp_json(post_chat(port, req(named, R"("required")", R"(,"parallel_tool_calls":false)")));
		CHECK(usage_prompt_tokens(jn) == prompt_len({user("Weather in Rome?"), asst2, t1, t2}, true),
		      "tool message names reach the prompt: " + std::to_string(usage_prompt_tokens(jn)));
	}
	/* 5. tool_choice "none": the declaration is left out and nothing is parsed. */
	{
		const JsonValue j = parse_resp_json(post_chat(port, req(weather_q, R"("none")", "")));
		const JsonValue *chp = first_choice(j);
		CHECK(chp && chp->find("finish_reason") && !message_tool_calls(j) && chp->find("finish_reason")->as_string() != "tool_calls",
		      "tool_choice none yields no tool calls");
		CHECK(usage_prompt_tokens(j) == prompt_len({user("Weather in Paris?")}, false), "tool_choice none leaves the declaration out");
	}
	/* 6. tool_choice "auto": the unconstrained reply of a random model is still parsed into a well-formed response. */
	for (int seed = 1; seed <= 6; seed++) {
		const std::string r = post_chat(port, req(weather_q, R"("auto")", R"(,"temperature":1.0,"max_tokens":120,"seed":)" + std::to_string(seed)));
		const JsonValue j    = parse_resp_json(r);
		const JsonValue *chp = first_choice(j);
		CHECK(r.find("200 OK") != std::string::npos && chp && chp->find("finish_reason"), "auto reply shape: " + http_body(r));
		const std::string fr = chp->find("finish_reason")->as_string();
		CHECK(fr == "stop" || fr == "length" || fr == "tool_calls", "auto finish reason: " + fr);
		if (const JsonValue *tcs = message_tool_calls(j)) {
			CHECK(fr == "tool_calls" || fr == "length", "auto reply with calls: " + fr);
			for (const JsonValue &tc : tcs->as_array())
				CHECK(tc.find("id") && tc.find("function") && tc.find("function")->find("name") && tc.find("function")->find("arguments"),
				      "auto call shape: " + json_stringify(tc));
		}
	}
	/* 7. An unsupported parameter schema is rejected for this format too. */
	{
		const std::string bad = std::string(R"({"model":"ink2-tools","messages":[{"role":"user","content":"x"}],"tool_choice":"required",)") +
					R"("tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"array","uniqueItems":true}}}}}]})";
		const std::string r = post_chat(port, bad);
		CHECK(r.find("400 Bad Request") != std::string::npos && http_body(r).find("uniqueItems") != std::string::npos,
		      "unsupported tool schema: " + http_body(r));
	}
	CHECK(metric_u64(port, "cinder_serve_tool_calls_total") >= 4u, "tool call counter");
	srv.stop();
	std::printf("[PASS] serve_inkling2_tool_calls (required/named/parallel, SSE, prompt template, none, auto, 400)\n");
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
	test_serve_inkling2_tool_calls(tmp_dir);
	test_constrained_requests_use_speculation(tmp_dir);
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
