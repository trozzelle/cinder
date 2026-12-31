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
#include "backend/common/backend.h"
#include "harness/inkling2_synth.h"
#include "base/json.h"
#include "base/model_alias.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "runtime/cache/prefix_cache.h"
#include "quant/quant_format.h"
#include "text/reasoning_parser.h"
#include "text/sampling.h"
#include "runtime/scheduler/scheduler.h"
#include "server/server.h"
#include "server/routes/server_anthropic.h"
#include "server/routes/server_responses.h"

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

void write_json_tokenizer(const fs::path &dir, const std::vector<std::string> &pieces = json_vocab_pieces())
{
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

void test_default_model_alias(const fs::path &tmp_root)
{
	using cinder::engine::derive_default_model_alias;

	/* Regular GGUF files and local model directories keep their leaf name. */
	CHECK(derive_default_model_alias("/path/to/qwen3-8b.gguf") == "qwen3-8b.gguf", "alias: gguf file");
	CHECK(derive_default_model_alias("qwen3-8b.gguf") == "qwen3-8b.gguf", "alias: bare gguf name");
	CHECK(derive_default_model_alias("/path/to/MyModel") == "MyModel", "alias: directory");
	CHECK(derive_default_model_alias("/path/to/MyModel/") == "MyModel", "alias: directory trailing slash");
	CHECK(derive_default_model_alias("/path/to/MyModel///") == "MyModel", "alias: directory trailing slashes");
	CHECK(derive_default_model_alias("") == "cinder-model", "alias: empty path");
	CHECK(derive_default_model_alias("/") == "cinder-model", "alias: root");

	/* Hugging Face Hub cache snapshots resolve to org/repo, or repo alone. */
	const std::string hub = "/home/u/.cache/huggingface/hub/";
	CHECK(derive_default_model_alias(hub + "models--mlx-community--Qwen3-8B-4bit/snapshots/8f3a1b9c0d2e4f5a6b7c8d9e0f1a2b3c4d5e6f70") ==
		      "mlx-community/Qwen3-8B-4bit",
	      "alias: HF snapshot org/repo");
	CHECK(derive_default_model_alias(hub + "models--mlx-community--Qwen3-8B-4bit/snapshots/8f3a1b9c/") ==
		      "mlx-community/Qwen3-8B-4bit",
	      "alias: HF snapshot trailing slash");
	CHECK(derive_default_model_alias(hub + "models--gpt2/snapshots/abc123") == "gpt2", "alias: HF snapshot single segment");
	CHECK(derive_default_model_alias("~/.cache/huggingface/hub/models--a--b/snapshots/rev") == "a/b",
	      "alias: HF snapshot tilde path");

	/* Layouts that merely resemble the Hub cache keep the leaf name. */
	CHECK(derive_default_model_alias("/path/custom/snapshots/v1") == "v1", "alias: non-HF snapshots dir");
	CHECK(derive_default_model_alias("/path/notmodels--a--b/snapshots/v1") == "v1", "alias: prefix must start the dir name");
	CHECK(derive_default_model_alias("/path/models--/snapshots/v1") == "v1", "alias: empty HF repo");
	CHECK(derive_default_model_alias("/path/models----b/snapshots/v1") == "v1", "alias: empty HF org");
	CHECK(derive_default_model_alias("/path/models--a--/snapshots/v1") == "v1", "alias: empty HF repo after org");
	CHECK(derive_default_model_alias("/path/models--a--b/other/v1") == "v1", "alias: HF repo without snapshots dir");
	CHECK(derive_default_model_alias("/path/models--a--b/snapshots/rev/model.gguf") == "model.gguf",
	      "alias: file inside HF snapshot keeps filename");

	/* Relative "." / ".." resolve to the real directory name. */
	const fs::path base = tmp_root / "alias_cwd" / "outer" / "inner";
	fs::create_directories(base);
	const fs::path hf_snap = tmp_root / "alias_cwd" / "models--org--repo" / "snapshots" / "rev1";
	fs::create_directories(hf_snap);
	std::error_code ec;
	const fs::path saved_cwd = fs::current_path(ec);
	CHECK(!ec, "alias: read cwd");
	fs::current_path(base, ec);
	CHECK(!ec, "alias: chdir inner");
	const std::string dot       = derive_default_model_alias(".");
	const std::string dot_slash = derive_default_model_alias("./");
	const std::string dotdot    = derive_default_model_alias("..");
	const std::string trailing  = derive_default_model_alias("../inner/.");
	fs::current_path(hf_snap, ec);
	CHECK(!ec, "alias: chdir HF snapshot");
	const std::string hf_dot = derive_default_model_alias(".");
	fs::current_path(saved_cwd, ec);
	CHECK(!ec, "alias: restore cwd");
	CHECK(dot == "inner", "alias: '.' resolves to directory name");
	CHECK(dot_slash == "inner", "alias: './' resolves to directory name");
	CHECK(dotdot == "outer", "alias: '..' resolves to parent directory name");
	CHECK(trailing == "inner", "alias: trailing '.' component resolves");
	CHECK(hf_dot == "org/repo", "alias: '.' inside HF snapshot resolves to org/repo");

	/* A symlinked .gguf leaf keeps its own (lexical) name rather than its target's. */
	const fs::path link_dir = tmp_root / "alias_link";
	fs::create_directories(link_dir);
	{
		std::ofstream(link_dir / "real-weights.gguf") << "x";
	}
	fs::create_symlink(link_dir / "real-weights.gguf", link_dir / "friendly.gguf", ec);
	CHECK(!ec, "alias: create symlink");
	CHECK(derive_default_model_alias((link_dir / "friendly.gguf").string()) == "friendly.gguf",
	      "alias: symlinked gguf leaf is not dereferenced");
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
		const std::string req_str = make_req(1200);
		constexpr size_t kN = 8u;
		std::vector<std::string> resps(kN);
		std::vector<std::thread> ths;
		std::atomic<size_t> ready_cnt{0u};
		std::atomic<bool> poller_ready{false};
		std::atomic<bool> go{false};
		std::atomic<bool> stop_poll{false};
		std::atomic<uint64_t> max_queued_metrics{0u};
		std::atomic<uint64_t> max_queued_status{0u};

		std::thread poller([&]() {
			poller_ready.store(true, std::memory_order_release);
			while (!stop_poll.load(std::memory_order_acquire)) {
				const bool need_m =
					max_queued_metrics.load(std::memory_order_relaxed) == 0u;
				const bool need_s =
					max_queued_status.load(std::memory_order_relaxed) == 0u;
				if (!need_m && !need_s)
					break;
				if (need_m) {
					uint64_t qm =
						parse_metric_u64("cinder_serve_queued_requests");
					uint64_t prev =
						max_queued_metrics.load(std::memory_order_relaxed);
					while (qm > prev &&
					       !max_queued_metrics.compare_exchange_weak(prev,
					                                                 qm)) {}
				}
				if (need_s) {
					std::string st = http_request(
						port, "GET /v1/status HTTP/1.1\r\nHost: "
						      "localhost\r\n\r\n");
					JsonValue sj;
					if (json_parse(http_body(st), sj) == 0 && sj.is_object()) {
						const JsonValue *data = sj.find("data");
						if (data && data->is_array() &&
						    !data->as_array().empty()) {
							const JsonValue *co =
								data->as_array()[0].find("cinder");
							const JsonValue *so =
								(co && co->is_object())
									? co->find("status")
									: nullptr;
							const JsonValue *qv =
								(so && so->is_object())
									? so->find(
										  "queued_requests")
									: nullptr;
							if (qv && qv->is_number()) {
								uint64_t qs = static_cast<uint64_t>(
									std::max<int64_t>(
										0, qv->as_int(0)));
								uint64_t ps = max_queued_status.load(
									std::memory_order_relaxed);
								while (qs > ps &&
								       !max_queued_status
								                .compare_exchange_weak(
											ps, qs)) {}
							}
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

		while (ready_cnt.load(std::memory_order_acquire) < kN ||
		       !poller_ready.load(std::memory_order_acquire))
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
		for (int w = 0; w < 2000; w++) {
			if (parse_metric_u64("cinder_serve_batch_size") == 2u) {
				saturated = true;
				break;
			}
			usleep(1000);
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
		for (int w = 0; w < 2000; w++) {
			if (parse_metric_u64("cinder_serve_queued_requests") >= 1u) {
				saw_queued = true;
				break;
			}
			usleep(1000);
		}
		::close(qfd); /* Disconnect while queued! */

		bool swept_while_active = false;
		for (int w = 0; w < 2000; w++) {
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
		CHECK(kv->find("state_format") && kv->find("state_format")->as_string() == "fp32", "state_format==fp32");
		CHECK(kv->find("cached_state_format") && kv->find("cached_state_format")->as_string() == "fp32",
		      "cached_state_format==fp32");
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

void test_cpx_recurrent_namespace_isolation_and_validation(const fs::path &tmp_dir,
							   const fs::path &q3_dir,
							   const fs::path &q35_dir)
{
	/* 1. Upfront -EINVAL rejection of invalid live/cached recurrent state formats before weight load. */
	{
		EngineOptions bad{};
		bad.mode         = ExecMode::SingleCpu;
		bad.model_path   = q35_dir.string();
		bad.state_format = RecurrentStateFormat::Q8_0;
		DualGpuEngine eng;
		std::string   err;
		CHECK(eng.init(bad, &err) == -EINVAL, "DualGpuEngine::init rejects Q8_0 live state_format");
		bad.state_format             = RecurrentStateFormat::Fp32;
		bad.cached_state_format_auto = false;
		bad.cached_state_format      = static_cast<RecurrentStateFormat>(99u);
		CHECK(eng.init(bad, &err) == -EINVAL, "DualGpuEngine::init rejects unknown cached_state_format");
	}

	std::vector<int32_t> prompt(16u);
	for (size_t i = 0u; i < prompt.size(); ++i)
		prompt[i] = static_cast<int32_t>(1u + i);

	auto run_and_get_ns = [&](const fs::path &model_dir, const fs::path &cache_dir,
				  ExecMode mode, RecurrentStateFormat live_sf,
				  RecurrentStateFormat cached_sf, std::string &out_ns) {
		out_ns.clear();
		std::error_code ec;
		fs::remove_all(cache_dir, ec);
		EngineOptions o{};
		o.mode                     = mode;
		o.first_gpu                = GpuChoice::Cpu;
		o.second_gpu               = GpuChoice::Cpu;
		o.model_path               = model_dir.string();
		o.context_len              = 64u;
		o.max_tokens               = 2u;
		o.max_batch_size           = 1u;
		o.prefill_chunk            = 32u;
		o.temperature              = 0.0f;
		o.prefix_cache_slots       = 2u;
		o.prefix_cache_mb          = 16u;
		o.prefix_cache_disk_mb     = 16u;
		o.prefix_cache_dir         = cache_dir.string();
		o.state_format             = live_sf;
		o.cached_state_format_auto = false;
		o.cached_state_format      = cached_sf;
		DualGpuEngine eng;
		std::string   err;
		CHECK(eng.init(o, &err) == 0, err.c_str());
		RunStats rs{};
		CHECK(eng.generate(prompt, 1u, rs, nullptr, &err) == 0, err.c_str());
		eng.shutdown();
		for (const auto &entry : fs::directory_iterator(cache_dir, ec)) {
			if (entry.is_directory()) {
				out_ns = entry.path().filename().string();
				return;
			}
		}
	};

	/* 2. Hybrid GDN model isolates all four (live, cached) combinations into distinct .cpx namespaces. */
	const fs::path cdir = tmp_dir / "cpx_rec_ns";
	std::string ns_f32_f32, ns_bf16_f32, ns_f32_q8, ns_bf16_q8;
	run_and_get_ns(q35_dir, cdir, ExecMode::SingleCpu, RecurrentStateFormat::Fp32, RecurrentStateFormat::Fp32,
		       ns_f32_f32);
	run_and_get_ns(q35_dir, cdir, ExecMode::SingleCpu, RecurrentStateFormat::Bf16, RecurrentStateFormat::Fp32,
		       ns_bf16_f32);
	run_and_get_ns(q35_dir, cdir, ExecMode::SingleCpu, RecurrentStateFormat::Fp32, RecurrentStateFormat::Q8_0,
		       ns_f32_q8);
	run_and_get_ns(q35_dir, cdir, ExecMode::SingleCpu, RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0,
		       ns_bf16_q8);
	CHECK(!ns_f32_f32.empty() && !ns_bf16_f32.empty() && !ns_f32_q8.empty() && !ns_bf16_q8.empty(),
	      "hybrid .cpx namespaces created");
	CHECK(ns_f32_f32 != ns_bf16_f32 && ns_f32_f32 != ns_f32_q8 && ns_f32_f32 != ns_bf16_q8 &&
	      ns_bf16_f32 != ns_f32_q8 && ns_bf16_f32 != ns_bf16_q8 && ns_f32_q8 != ns_bf16_q8,
	      "hybrid GDN isolates all (live, cached) state format combinations");

	/* 3. Pure-attention strict-mode model (LayerSplit) ignores recurrent state flags (same namespace). */
	std::string ns_pure_f32, ns_pure_q8;
	run_and_get_ns(q3_dir, cdir, ExecMode::LayerSplit, RecurrentStateFormat::Fp32, RecurrentStateFormat::Fp32,
		       ns_pure_f32);
	run_and_get_ns(q3_dir, cdir, ExecMode::LayerSplit, RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0,
		       ns_pure_q8);
	CHECK(!ns_pure_f32.empty() && ns_pure_f32 == ns_pure_q8,
	      "non-recurrent strict-mode model shares .cpx namespace regardless of recurrent state flags");
	std::printf("[PASS] cpx_recurrent_namespace_isolation_and_validation\n");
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
		for (bool use_status = false; !finished.load(std::memory_order_acquire);
		     use_status = !use_status) {
			snaps.push_back(sample(use_status));
			/* Pace polling so parallel loopback tests do not exhaust macOS ephemeral ports. */
			usleep(2000);
		}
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

/* ---- Anthropic Messages API: POST /v1/messages ---- */

/* Headers a standard Anthropic SDK client sends; the server accepts them and needs neither. */
const char *const kAnthropicHeaders = "anthropic-version: 2023-06-01\r\nx-api-key: test-key\r\n";

std::string post_messages(uint16_t port, const std::string &body, const char *extra_headers = kAnthropicHeaders)
{
	return http_request(port, std::string("POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n"
					      "Content-Type: application/json\r\n") +
					  extra_headers + "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
}

/* One Server-Sent Events frame: "event: <name>\ndata: <json>\n\n". */
struct SseFrame {
	std::string event;
	JsonValue   data;
	bool        ok = false; /* both lines present and data is a JSON object whose "type" equals the event name */
};

/* Splits an SSE payload into frames; a trailing incomplete frame is dropped. */
std::vector<SseFrame> split_sse_frames(const std::string &payload)
{
	std::vector<SseFrame> frames;
	size_t pos = 0u;
	for (;;) {
		const size_t end = payload.find("\n\n", pos);
		if (end == std::string::npos)
			break;
		const std::string frame = payload.substr(pos, end - pos);
		pos = end + 2u;
		SseFrame f;
		const size_t nl = frame.find('\n');
		if (frame.rfind("event: ", 0u) == 0u && nl != std::string::npos && frame.compare(nl + 1u, 6u, "data: ") == 0) {
			f.event = frame.substr(7u, nl - 7u);
			const bool parsed = json_parse(frame.substr(nl + 7u), f.data) == 0 && f.data.is_object();
			const JsonValue *type = parsed ? f.data.find("type") : nullptr;
			f.ok = type && type->is_string() && type->as_string() == f.event;
		}
		frames.push_back(std::move(f));
	}
	return frames;
}

/* The body of a chunked HTTP response with the chunk framing removed. */
std::string dechunked_body(const std::string &resp)
{
	const std::string body = http_body(resp);
	std::string out;
	size_t pos = 0u;
	while (pos < body.size()) {
		const size_t eol = body.find("\r\n", pos);
		if (eol == std::string::npos)
			break;
		const size_t len = std::strtoull(body.substr(pos, eol - pos).c_str(), nullptr, 16);
		if (len == 0u || eol + 2u + len > body.size())
			break;
		out.append(body, eol + 2u, len);
		pos = eol + 2u + len + 2u;
	}
	return out;
}

/* A streamed message rebuilt from its events, in the shape of a non-streamed Message. */
struct AnthropicStream {
	std::string              error; /* empty when the event sequence is well formed */
	std::vector<std::string> events;
	JsonValue                message_start;
	JsonValue                content = JsonValue::make_array();
	std::string              stop_reason;
	JsonValue                stop_sequence;
	JsonValue                delta_usage;
	std::vector<JsonValue>   frames; /* the data of every event */
};

/*
 * Checks the Anthropic event grammar: message_start, then blocks (content_block_start with the next index,
 * deltas of that index, content_block_stop), then message_delta and message_stop, nothing after. Rebuilds the
 * content blocks from the deltas.
 */
AnthropicStream read_anthropic_payload(const std::string &payload)
{
	AnthropicStream s;
	int             phase = 0; /* 0 before message_start, 1 between blocks, 2 inside a block, 3 after message_delta, 4 done */
	JsonValue       block;
	std::string     partial;
	auto bad = [&](const std::string &why) {
		if (s.error.empty())
			s.error = why;
	};
	for (const SseFrame &f : split_sse_frames(payload)) {
		s.events.push_back(f.event);
		s.frames.push_back(f.data);
		if (!f.ok) {
			bad("malformed frame '" + f.event + "'");
			break;
		}
		const std::string &ev = f.event;
		const JsonValue *ix   = f.data.find("index");
		if (phase == 0) {
			if (ev != "message_start") {
				bad("first event is " + ev);
				break;
			}
			s.message_start = f.data;
			phase           = 1;
		} else if (ev == "content_block_start") {
			const JsonValue *cb = f.data.find("content_block");
			if (phase != 1 || !ix || ix->as_int(-1) != static_cast<int64_t>(s.content.as_array().size()) || !cb ||
			    !cb->is_object()) {
				bad("content_block_start out of order");
				break;
			}
			block = *cb;
			partial.clear();
			phase = 2;
		} else if (ev == "content_block_delta") {
			const JsonValue *d  = f.data.find("delta");
			const JsonValue *dt = d ? d->find("type") : nullptr;
			if (phase != 2 || !ix || ix->as_int(-1) != static_cast<int64_t>(s.content.as_array().size()) || !dt ||
			    !dt->is_string()) {
				bad("content_block_delta out of order");
				break;
			}
			const std::string &t = dt->as_string();
			if (t == "text_delta" && d->find("text")) {
				block["text"] = block.find("text")->as_string() + d->find("text")->as_string();
			} else if (t == "thinking_delta" && d->find("thinking")) {
				block["thinking"] = block.find("thinking")->as_string() + d->find("thinking")->as_string();
			} else if (t == "input_json_delta" && d->find("partial_json")) {
				partial += d->find("partial_json")->as_string();
			} else {
				bad("unexpected delta " + t);
				break;
			}
		} else if (ev == "content_block_stop") {
			if (phase != 2 || !ix || ix->as_int(-1) != static_cast<int64_t>(s.content.as_array().size())) {
				bad("content_block_stop out of order");
				break;
			}
			const JsonValue *bt = block.find("type");
			if (bt && bt->is_string() && bt->as_string() == "tool_use") {
				JsonValue input;
				if (json_parse(partial.empty() ? "{}" : partial, input) != 0 || !input.is_object()) {
					bad("tool_use input_json is not an object: " + partial);
					break;
				}
				block["input"] = std::move(input);
			}
			s.content.push_back(block);
			phase = 1;
		} else if (ev == "message_delta") {
			const JsonValue *d = f.data.find("delta"), *u = f.data.find("usage");
			if (phase != 1 || !d || !u) {
				bad("message_delta out of order");
				break;
			}
			const JsonValue *sr = d->find("stop_reason"), *ss = d->find("stop_sequence");
			s.stop_reason       = (sr && sr->is_string()) ? sr->as_string() : std::string();
			s.stop_sequence     = ss ? *ss : JsonValue(nullptr);
			s.delta_usage       = *u;
			phase               = 3;
		} else if (ev == "message_stop") {
			if (phase != 3) {
				bad("message_stop out of order");
				break;
			}
			phase = 4;
		} else {
			bad("unexpected event " + ev + " in phase " + std::to_string(phase));
			break;
		}
	}
	if (s.error.empty() && phase != 4)
		bad("stream ended in phase " + std::to_string(phase));
	return s;
}

AnthropicStream read_anthropic_stream(const std::string &resp) { return read_anthropic_payload(dechunked_body(resp)); }

/* The same event names with every run of content_block_delta collapsed to one. */
std::vector<std::string> collapsed_events(const std::vector<std::string> &events)
{
	std::vector<std::string> out;
	for (const std::string &e : events) {
		if (!(e == "content_block_delta" && !out.empty() && out.back() == e))
			out.push_back(e);
	}
	return out;
}

/* collapsed_events() of a message with two content blocks. */
const std::vector<std::string> kTwoBlockEvents = {"message_start",        "content_block_start", "content_block_delta", "content_block_stop",
						  "content_block_start", "content_block_delta", "content_block_stop", "message_delta",
						  "message_stop"};

int64_t json_int_or(const JsonValue *v, int64_t def = -1) { return (v && v->is_number()) ? v->as_int(def) : def; }

bool json_str_is(const JsonValue *v, const char *s) { return v && v->is_string() && v->as_string() == s; }

/* A content array with every tool_use id replaced, so two runs of the same request compare equal. */
std::string content_without_ids(const JsonValue &content)
{
	JsonValue copy = content;
	if (copy.is_array()) {
		for (JsonValue &b : copy.as_array()) {
			if (b.is_object() && b.find("id"))
				b["id"] = "toolu_ID";
		}
	}
	return json_stringify(copy);
}

/* A tool_use block of a response to kAnthropicTools: toolu_ id, a declared tool, schema-valid input. */
bool anthropic_tool_use_ok(const JsonValue &b, const char *want_name = nullptr)
{
	const JsonValue *id = b.find("id"), *name = b.find("name"), *input = b.find("input");
	if (!json_str_is(b.find("type"), "tool_use") || !id || !id->is_string() || id->as_string().rfind("toolu_", 0u) != 0u ||
	    !name || !name->is_string() || !input || !input->is_object())
		return false;
	if (want_name && name->as_string() != want_name)
		return false;
	if (name->as_string() == "get_weather") {
		const JsonValue *city = input->find("city"), *unit = input->find("unit");
		return city && city->is_string() && (city->as_string() == "Paris" || city->as_string() == "Rome") &&
		       (!unit || (unit->is_string() && (unit->as_string() == "C" || unit->as_string() == "F")));
	}
	if (name->as_string() == "get_time") {
		const JsonValue *tz = input->find("tz");
		return tz && tz->is_string() && (tz->as_string() == "UTC" || tz->as_string() == "CET") &&
		       input->as_object().size() == 1u;
	}
	return false;
}

/* The same two functions as kTestTools, declared the Anthropic way. */
const char *const kAnthropicTools =
	R"([{"name":"get_weather","description":"Get the weather","input_schema":{"type":"object",)"
	R"("properties":{"city":{"type":"string","enum":["Paris","Rome"]},"unit":{"type":"string","enum":["C","F"]}},)"
	R"("required":["city"]}},{"name":"get_time","input_schema":{"type":"object",)"
	R"("properties":{"tz":{"enum":["UTC","CET"]}},"required":["tz"]}}])";

/* An Anthropic error envelope: the HTTP status, error.type and a message containing needle. */
bool anthropic_error_ok(const std::string &resp, int status, const char *type, const char *needle)
{
	if (resp.rfind("HTTP/1.1 " + std::to_string(status) + " ", 0u) != 0u)
		return false;
	const JsonValue j = parse_resp_json(resp);
	const JsonValue *e = j.is_object() ? j.find("error") : nullptr;
	if (!e || !e->is_object() || j.as_object().size() != 2u || !json_str_is(j.find("type"), "error"))
		return false;
	const JsonValue *msg = e->find("message");
	return json_str_is(e->find("type"), type) && msg && msg->is_string() &&
	       msg->as_string().find(needle) != std::string::npos;
}

/* Parses body (key order kept, like the server) and translates it; -EINVAL with err for a rejected request. */
int translate_anthropic(const std::string &body, AnthropicParseResult &out, std::string &err)
{
	JsonValue        j;
	JsonParseOptions po;
	po.preserve_key_order = true;
	if (json_parse(body, j, &err, po) != 0)
		return -EPROTO; /* the test's own JSON is malformed */
	return parse_anthropic_messages_request(j, out, err);
}

void test_anthropic_request_translation()
{
	std::string err;
	AnthropicParseResult r;
	const std::string user_hi = R"("messages":[{"role":"user","content":"hi"}])";

	/* The smallest request, and its defaults. */
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":16,)" + user_hi + "}", r, err) == 0, err);
	CHECK(r.messages.size() == 1u && r.messages[0].role == "user" && r.messages[0].content == "hi", "string content");
	CHECK(r.max_tokens == 16u && r.temperature < 0.0f && r.top_p < 0.0f && r.top_k < 0 && !r.stream &&
		      !r.enable_thinking && r.stop_sequences.empty() && r.tools.empty() &&
		      r.tool_choice.mode == ToolChoiceMode::None && r.parallel_tool_calls,
	      "defaults: server sampling, no stream, no thinking, no tools");

	/* system: a string, or text blocks (extra block fields such as cache_control are ignored). */
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":1,"system":"Be brief.",)" + user_hi + "}", r, err) == 0, err);
	CHECK(r.messages.size() == 2u && r.messages[0].role == "system" && r.messages[0].content == "Be brief." &&
		      r.messages[1].role == "user",
	      "a string system prompt is the first message");
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":1,"system":[{"type":"text","text":"A","cache_control":{"type":"ephemeral"}},)"
				  R"({"type":"text","text":"B"}],"messages":[{"role":"user","content":[{"type":"text","text":"x"},)"
				  R"({"type":"text","text":"y"}]}]})",
				  r, err) == 0,
	      err);
	CHECK(r.messages.size() == 2u && r.messages[0].content == "A\n\nB" && r.messages[1].content == "x\n\ny",
	      "text blocks join with a blank line");
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":1,"system":"",)" + user_hi + "}", r, err) == 0 &&
		      r.messages.size() == 1u,
	      "an empty system prompt adds no message");

	/* Sampling controls, stop sequences, stream and thinking. */
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":9,"temperature":0.25,"top_p":0.5,"top_k":7,)"
				  R"("stop_sequences":["END","\n\n"],"stream":true,"metadata":{"user_id":"u"},)" + user_hi + "}",
				  r, err) == 0,
	      err);
	CHECK(r.temperature == 0.25f && r.top_p == 0.5f && r.top_k == 7 && r.stream && r.stop_sequences.size() == 2u &&
		      r.stop_sequences[0] == "END" && r.stop_sequences[1] == "\n\n",
	      "sampling controls are carried over");
	for (const auto &[thinking, want] : std::vector<std::pair<std::string, bool>>{
		     {R"({"type":"enabled","budget_tokens":2048})", true}, {R"({"type":"enabled"})", true},
		     {R"({"type":"adaptive"})", true},                       {R"({"type":"disabled"})", false}}) {
		CHECK(translate_anthropic(R"({"model":"m","max_tokens":1,"thinking":)" + thinking + "," + user_hi + "}", r, err) == 0,
		      thinking + ": " + err);
		CHECK(r.enable_thinking == want, "thinking " + thinking);
	}
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":1,"temperature":null,"top_k":null,"thinking":null,)" + user_hi + "}",
				  r, err) == 0 &&
		      r.temperature < 0.0f && r.top_k < 0 && !r.enable_thinking,
	      "JSON nulls count as absent");
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":9000000000000,)" + user_hi + "}", r, err) == 0 &&
		      r.max_tokens == static_cast<uint32_t>(std::numeric_limits<int32_t>::max()),
	      "an enormous max_tokens is clamped (the context limit ends generation first)");

	/* An assistant turn: thinking + text + tool_use blocks become one assistant message. */
	CHECK(translate_anthropic(
		      R"({"model":"m","max_tokens":1,"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":[)"
		      R"({"type":"thinking","thinking":"Need a tool.","signature":"sig"},{"type":"redacted_thinking","data":"zzz"},)"
		      R"({"type":"text","text":"Checking."},{"type":"tool_use","id":"toolu_a","name":"get_weather","input":{"city":"Rome","unit":"C"}},)"
		      R"({"type":"tool_use","id":"toolu_b","name":"get_time","input":{}}]},{"role":"user","content":"ok?"}]})",
		      r, err) == 0,
	      err);
	CHECK(r.messages.size() == 3u && r.messages[1].role == "assistant" && r.messages[1].content == "Checking." &&
		      r.messages[1].reasoning_content == "Need a tool." && r.messages[1].tool_calls.size() == 2u,
	      "assistant blocks fold into one message (redacted thinking is dropped)");
	CHECK(r.messages[1].tool_calls[0].id == "toolu_a" && r.messages[1].tool_calls[0].name == "get_weather" &&
		      r.messages[1].tool_calls[0].arguments == R"({"city":"Rome","unit":"C"})" &&
		      r.messages[1].tool_calls[1].id == "toolu_b" && r.messages[1].tool_calls[1].arguments == "{}",
	      "tool_use input becomes the call arguments in the client's key order");

	/* A user turn: tool_result blocks come out as tool messages, then the remaining text as a user message. */
	CHECK(translate_anthropic(
		      R"({"model":"m","max_tokens":1,"messages":[{"role":"user","content":"Go."},{"role":"assistant","content":[)"
		      R"({"type":"tool_use","id":"toolu_a","name":"get_weather","input":{}},{"type":"tool_use","id":"toolu_b","name":"get_time","input":{}}]},)"
		      R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a","content":"21 C"},)"
		      R"({"type":"tool_result","tool_use_id":"toolu_b","is_error":true,"content":[{"type":"text","text":"line1"},{"type":"text","text":"line2"}]},)"
		      R"({"type":"text","text":"Thanks."}]}]})",
		      r, err) == 0,
	      err);
	CHECK(r.messages.size() == 5u && r.messages[2].role == "tool" && r.messages[2].tool_call_id == "toolu_a" &&
		      r.messages[2].content == "21 C" && r.messages[3].role == "tool" && r.messages[3].tool_call_id == "toolu_b" &&
		      r.messages[3].content == "line1\n\nline2" && r.messages[4].role == "user" &&
		      r.messages[4].content == "Thanks.",
	      "tool_result blocks precede the user text");
	CHECK(translate_anthropic(
		      R"({"model":"m","max_tokens":1,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":""}]}]})",
		      r, err) == 0 &&
		      r.messages.size() == 1u && r.messages[0].role == "tool",
	      "a lone tool_result is a single tool message");

	/* tools -> engine tools and the chat-template `tools` array; tool_choice mapping. */
	const std::string with_tools = R"({"model":"m","max_tokens":1,)" + user_hi + R"(,"tools":)" + kAnthropicTools;
	CHECK(translate_anthropic(with_tools + "}", r, err) == 0, err);
	CHECK(r.tools.size() == 2u && r.tools[0].name == "get_weather" && r.tools[0].description == "Get the weather" &&
		      r.tools[0].has_parameters && r.tools[1].name == "get_time" && r.tool_choice.mode == ToolChoiceMode::Auto &&
		      r.parallel_tool_calls,
	      "tools default to tool_choice auto");
	CHECK(json_dumps_python(r.chat_tools) ==
		      R"([{"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": {"type": "object", )"
		      R"("properties": {"city": {"type": "string", "enum": ["Paris", "Rome"]}, "unit": {"type": "string", "enum": ["C", "F"]}}, )"
		      R"("required": ["city"]}}}, {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", )"
		      R"("properties": {"tz": {"enum": ["UTC", "CET"]}}, "required": ["tz"]}}}])",
	      "chat_tools is the OpenAI tools array the chat templates render: " + json_dumps_python(r.chat_tools));
	struct ChoiceCase {
		const char    *json;
		ToolChoiceMode mode;
		const char    *name;
		bool           parallel;
	};
	for (const ChoiceCase &c : {ChoiceCase{R"({"type":"auto"})", ToolChoiceMode::Auto, "", true},
				    ChoiceCase{R"({"type":"auto","disable_parallel_tool_use":true})", ToolChoiceMode::Auto, "", false},
				    ChoiceCase{R"({"type":"any"})", ToolChoiceMode::Required, "", true},
				    ChoiceCase{R"({"type":"any","disable_parallel_tool_use":true})", ToolChoiceMode::Required, "", false},
				    ChoiceCase{R"({"type":"none"})", ToolChoiceMode::None, "", true},
				    ChoiceCase{R"({"type":"tool","name":"get_time"})", ToolChoiceMode::Function, "get_time", true},
				    ChoiceCase{R"({"type":"tool","name":"get_time","disable_parallel_tool_use":true})",
					       ToolChoiceMode::Function, "get_time", false}}) {
		CHECK(translate_anthropic(with_tools + R"(,"tool_choice":)" + c.json + "}", r, err) == 0, std::string(c.json) + ": " + err);
		CHECK(r.tool_choice.mode == c.mode && r.tool_choice.name == c.name && r.parallel_tool_calls == c.parallel,
		      std::string("tool_choice ") + c.json);
	}
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":1,)" + user_hi + R"(,"tool_choice":{"type":"auto"}})", r, err) == 0 &&
		      r.tool_choice.mode == ToolChoiceMode::None,
	      "tool_choice auto without tools is no tool use");

	/* Rejections: every one is -EINVAL and the message names the offending field. */
	auto with = [&](const std::string &extra) { return R"({"model":"m","max_tokens":16,)" + user_hi + "," + extra + "}"; };
	auto msgs = [&](const std::string &messages) { return R"({"model":"m","max_tokens":16,"messages":)" + messages + "}"; };
	const std::string tool_def_ok = R"({"name":"f","input_schema":{"type":"object"}})";
	struct Bad {
		std::string name, body, needle;
	};
	const std::vector<Bad> bad = {
		{"body is not an object", "[1]", "JSON object"},
		{"missing model", R"({"max_tokens":16,)" + user_hi + "}", "model"},
		{"model is a number", R"({"model":5,"max_tokens":16,)" + user_hi + "}", "model"},
		{"missing max_tokens", R"({"model":"m",)" + user_hi + "}", "max_tokens"},
		{"max_tokens 0", R"({"model":"m","max_tokens":0,)" + user_hi + "}", "max_tokens"},
		{"max_tokens negative", R"({"model":"m","max_tokens":-3,)" + user_hi + "}", "max_tokens"},
		{"max_tokens string", R"({"model":"m","max_tokens":"16",)" + user_hi + "}", "max_tokens"},
		{"max_tokens fraction", R"({"model":"m","max_tokens":1.5,)" + user_hi + "}", "max_tokens"},
		{"missing messages", R"({"model":"m","max_tokens":16})", "messages"},
		{"empty messages", msgs("[]"), "messages"},
		{"messages is a string", msgs(R"("hi")"), "messages"},
		{"message is a number", msgs("[1]"), "messages[0]"},
		{"system role in messages", msgs(R"([{"role":"system","content":"x"}])"), "role"},
		{"missing role", msgs(R"([{"content":"x"}])"), "role"},
		{"role is a number", msgs(R"([{"role":5,"content":"x"}])"), "role"},
		{"missing content", msgs(R"([{"role":"user"}])"), "content"},
		{"content is a number", msgs(R"([{"role":"user","content":5}])"), "content"},
		{"image block", msgs(R"([{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]}])"), "image"},
		{"document block", msgs(R"([{"role":"user","content":[{"type":"document","source":{"type":"text","media_type":"text/plain","data":"x"}}]}])"), "document"},
		{"unknown block type", msgs(R"([{"role":"user","content":[{"type":"video"}]}])"), "video"},
		{"block without type", msgs(R"([{"role":"user","content":[{"text":"x"}]}])"), "type"},
		{"block is a string", msgs(R"([{"role":"user","content":["x"]}])"), "messages[0].content[0]"},
		{"text block without text", msgs(R"([{"role":"user","content":[{"type":"text"}]}])"), "text"},
		{"tool_use in a user message", msgs(R"([{"role":"user","content":[{"type":"tool_use","id":"a","name":"f","input":{}}]}])"), "tool_use"},
		{"tool_result in an assistant message",
		 msgs(R"([{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"tool_result","tool_use_id":"a","content":"x"}]},{"role":"user","content":"y"}])"),
		 "tool_result"},
		{"tool_use without id", msgs(R"([{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"tool_use","name":"f","input":{}}]},{"role":"user","content":"y"}])"), "id"},
		{"tool_use without name", msgs(R"([{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"tool_use","id":"a","input":{}}]},{"role":"user","content":"y"}])"), "name"},
		{"tool_use input is an array", msgs(R"([{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"f","input":[]}]},{"role":"user","content":"y"}])"), "input"},
		{"tool_result without tool_use_id", msgs(R"([{"role":"user","content":[{"type":"tool_result","content":"x"}]}])"), "tool_use_id"},
		{"image inside a tool_result", msgs(R"([{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":[{"type":"image","source":{}}]}]}])"), "image"},
		{"assistant message last (prefill)", msgs(R"([{"role":"user","content":"x"},{"role":"assistant","content":"The answer is"}])"), "prefill"},
		{"system is a number", with(R"("system":5)"), "system"},
		{"system block is an image", with(R"("system":[{"type":"image"}])"), "system"},
		{"tools is an object", with(R"("tools":{})"), "tools"},
		{"tool is a string", with(R"("tools":["f"])"), "tools[0]"},
		{"server tool", with(R"("tools":[{"type":"bash_20250124","name":"bash"}])"), "bash_20250124"},
		{"tool without name", with(R"("tools":[{"input_schema":{"type":"object"}}])"), "name"},
		{"tool with a bad name", with(R"("tools":[{"name":"bad name","input_schema":{"type":"object"}}])"), "name"},
		{"duplicate tool", with(R"("tools":[)" + tool_def_ok + "," + tool_def_ok + "]"), "duplicate"},
		{"tool without input_schema", with(R"("tools":[{"name":"f"}])"), "input_schema"},
		{"input_schema is a string", with(R"("tools":[{"name":"f","input_schema":"x"}])"), "input_schema"},
		{"tool description is a number", with(R"("tools":[{"name":"f","description":5,"input_schema":{"type":"object"}}])"), "description"},
		{"tool_choice is a string", with(R"("tools":[)" + tool_def_ok + R"(],"tool_choice":"auto")"), "tool_choice"},
		{"unknown tool_choice type", with(R"("tools":[)" + tool_def_ok + R"(],"tool_choice":{"type":"sometimes"})"), "tool_choice"},
		{"tool_choice tool without name", with(R"("tools":[)" + tool_def_ok + R"(],"tool_choice":{"type":"tool"})"), "tool_choice"},
		{"tool_choice names an unknown tool", with(R"("tools":[)" + tool_def_ok + R"(],"tool_choice":{"type":"tool","name":"g"})"), "'g'"},
		{"tool_choice any without tools", with(R"("tool_choice":{"type":"any"})"), "tool_choice"},
		{"disable_parallel_tool_use is a string", with(R"("tools":[)" + tool_def_ok + R"(],"tool_choice":{"type":"auto","disable_parallel_tool_use":"yes"})"), "disable_parallel_tool_use"},
		{"temperature is a string", with(R"("temperature":"hot")"), "temperature"},
		{"temperature negative", with(R"("temperature":-0.1)"), "temperature"},
		{"temperature too high", with(R"("temperature":2.5)"), "temperature"},
		{"top_p too high", with(R"("top_p":1.5)"), "top_p"},
		{"top_p is a string", with(R"("top_p":"x")"), "top_p"},
		{"top_k negative", with(R"("top_k":-1)"), "top_k"},
		{"top_k fraction", with(R"("top_k":1.5)"), "top_k"},
		{"top_k is a string", with(R"("top_k":"5")"), "top_k"},
		{"stop_sequences is a string", with(R"("stop_sequences":"x")"), "stop_sequences"},
		{"stop_sequences entry is a number", with(R"("stop_sequences":[5])"), "stop_sequences"},
		{"stop_sequences entry is empty", with(R"("stop_sequences":[""])"), "stop_sequences"},
		{"too many stop_sequences", with(R"("stop_sequences":["a","b","c","d","e","f","g","h","i"])"), "stop_sequences"},
		{"stream is a string", with(R"("stream":"yes")"), "stream"},
		{"thinking is a string", with(R"("thinking":"on")"), "thinking"},
		{"unknown thinking type", with(R"("thinking":{"type":"sometimes"})"), "thinking"},
		{"budget_tokens is a string", with(R"("thinking":{"type":"enabled","budget_tokens":"lots"})"), "budget_tokens"},
	};
	for (const Bad &b : bad) {
		AnthropicParseResult br;
		std::string          berr;
		const int            rc = translate_anthropic(b.body, br, berr);
		CHECK(rc == -EINVAL, "rejected with -EINVAL (" + b.name + "), got " + std::to_string(rc));
		CHECK(berr.find(b.needle) != std::string::npos, "error for '" + b.name + "' names '" + b.needle + "': " + berr);
	}
	std::printf("[PASS] anthropic_request_translation (defaults, system, content blocks, tools, tool_choice, %zu rejected requests)\n",
		    bad.size());
}

void test_anthropic_message_builder()
{
	/* Wire envelopes. */
	{
		const JsonValue e = [] {
			JsonValue j;
			json_parse(format_anthropic_error("invalid_request_error", "max_tokens: Field required \"x\""), j);
			return j;
		}();
		const JsonValue *inner = e.find("error");
		CHECK(e.is_object() && e.as_object().size() == 2u && json_str_is(e.find("type"), "error") && inner &&
			      inner->is_object() && json_str_is(inner->find("type"), "invalid_request_error") &&
			      json_str_is(inner->find("message"), "max_tokens: Field required \"x\""),
		      "error envelope: " + json_stringify(e));
		CHECK(std::string(anthropic_error_type_for_status(400)) == "invalid_request_error" &&
			      std::string(anthropic_error_type_for_status(404)) == "not_found_error" &&
			      std::string(anthropic_error_type_for_status(413)) == "request_too_large" &&
			      std::string(anthropic_error_type_for_status(503)) == "overloaded_error" &&
			      std::string(anthropic_error_type_for_status(500)) == "api_error",
		      "error type per HTTP status");
		const std::string a = make_anthropic_message_id(), b = make_anthropic_message_id();
		const std::string t = make_anthropic_tool_use_id();
		auto hex24 = [](const std::string &s, const char *prefix) {
			const size_t n = std::strlen(prefix);
			return s.rfind(prefix, 0u) == 0u && s.size() == n + 24u &&
			       s.find_first_not_of("0123456789abcdef", n) == std::string::npos;
		};
		CHECK(hex24(a, "msg_") && hex24(t, "toolu_") && a != b, "ids: msg_/toolu_ + 24 hex, unique: " + a + " " + t);
	}
	/* stop_reason and the usage split. */
	CHECK(std::string(anthropic_stop_reason(true, false, false)) == "max_tokens" &&
		      std::string(anthropic_stop_reason(true, false, true)) == "max_tokens" &&
		      std::string(anthropic_stop_reason(false, true, false)) == "stop_sequence" &&
		      std::string(anthropic_stop_reason(false, true, true)) == "tool_use" &&
		      std::string(anthropic_stop_reason(false, false, true)) == "tool_use" &&
		      std::string(anthropic_stop_reason(false, false, false)) == "end_turn",
	      "stop_reason precedence: max_tokens, tool_use, stop_sequence, end_turn");
	{
		const AnthropicUsage u = anthropic_usage(100u, 40u, 0u, 7u);
		CHECK(u.input_tokens == 60u && u.cache_read_input_tokens == 40u && u.output_tokens == 7u &&
			      u.cache_creation_input_tokens == 0u,
		      "input excludes cache reads");
		const AnthropicUsage c = anthropic_usage(10u, 50u, 0u, 1u);
		CHECK(c.input_tokens == 0u && c.cache_read_input_tokens == 10u, "cache reads are clamped to the prompt");
		const AnthropicUsage w = anthropic_usage(100u, 0u, 64u, 3u);
		CHECK(w.input_tokens == 36u && w.cache_read_input_tokens == 0u &&
		              w.cache_creation_input_tokens == 64u && w.output_tokens == 3u,
		      "cache creations are split out of the input");
		const AnthropicUsage m = anthropic_usage(100u, 40u, 90u, 3u);
		CHECK(m.cache_read_input_tokens == 40u && m.cache_creation_input_tokens == 60u &&
		              m.input_tokens == 0u,
		      "cache creations are clamped to what the cache reads left of the prompt");
		for (uint32_t prompt : {0u, 1u, 17u, 100u}) {
			for (uint32_t read : {0u, 5u, 200u}) {
				for (uint32_t made : {0u, 9u, 300u}) {
					const AnthropicUsage x =
						anthropic_usage(prompt, read, made, 1u);
					CHECK(x.input_tokens + x.cache_read_input_tokens +
					                      x.cache_creation_input_tokens ==
					              prompt,
					      "input + cache_read + cache_creation == "
					      "prompt_tokens");
				}
			}
		}
	}

	/* A streamed message with every block kind, a repeated kind and an empty piece. */
	AnthropicUsage usage;
	usage.input_tokens            = 30u;
	usage.cache_read_input_tokens = 12u;
	usage.output_tokens           = 9u;
	AnthropicMessageBuilder sb("msg_test", "test-model", /*stream=*/true, /*prompt_tokens=*/42u);
	std::string sse;
	sse += sb.add_thinking("let me ");
	sse += sb.add_thinking("think");
	sse += sb.add_text("Hel");
	sse += sb.add_text("lo");
	sse += sb.add_text("");
	sse += sb.add_tool_use("toolu_1", "get_weather", R"({"city": "Paris"})");
	sse += sb.add_tool_use("toolu_2", "get_time", "{}");
	sse += sb.add_text("bye");
	sse += sb.finish("tool_use", "", usage);
	const AnthropicStream st = read_anthropic_payload(sse);
	CHECK(st.error.empty(), "event grammar: " + st.error);
	const std::vector<std::string> want_events = {
		"message_start",
		"content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
		"content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
		"content_block_start", "content_block_delta", "content_block_stop",
		"content_block_start", "content_block_delta", "content_block_stop",
		"content_block_start", "content_block_delta", "content_block_stop",
		"message_delta", "message_stop"};
	CHECK(st.events == want_events, "event sequence");
	CHECK(json_stringify(st.content) ==
		      R"([{"signature":"","thinking":"let me think","type":"thinking"},{"text":"Hello","type":"text"},)"
		      R"({"id":"toolu_1","input":{"city":"Paris"},"name":"get_weather","type":"tool_use"},)"
		      R"({"id":"toolu_2","input":{},"name":"get_time","type":"tool_use"},{"text":"bye","type":"text"}])",
	      "rebuilt content: " + json_stringify(st.content));
	CHECK(st.stop_reason == "tool_use" && st.stop_sequence.is_null(), "message_delta stop_reason / stop_sequence");
	CHECK(json_int_or(st.delta_usage.find("input_tokens")) == 30 && json_int_or(st.delta_usage.find("cache_read_input_tokens")) == 12 &&
		      json_int_or(st.delta_usage.find("cache_creation_input_tokens")) == 0 &&
		      json_int_or(st.delta_usage.find("output_tokens")) == 9,
	      "message_delta carries the final usage: " + json_stringify(st.delta_usage));
	{
		const JsonValue *m = st.message_start.find("message");
		const JsonValue *u = m ? m->find("usage") : nullptr;
		CHECK(m && u && json_str_is(m->find("id"), "msg_test") && json_str_is(m->find("model"), "test-model") &&
			      json_str_is(m->find("role"), "assistant") && json_str_is(m->find("type"), "message") &&
			      m->find("content") && m->find("content")->is_array() && m->find("content")->as_array().empty() &&
			      m->find("stop_reason") && m->find("stop_reason")->is_null() &&
			      m->find("stop_sequence") && m->find("stop_sequence")->is_null() && json_int_or(u->find("input_tokens")) == 42,
		      "message_start: " + json_stringify(st.message_start));
		/* Block starts open empty; tool_use input is streamed only as input_json_delta. */
		const JsonValue *start0 = st.frames[1].find("content_block"), *start2 = st.frames[9].find("content_block");
		CHECK(start0 && json_str_is(start0->find("type"), "thinking") && json_str_is(start0->find("thinking"), "") &&
			      start2 && json_str_is(start2->find("type"), "tool_use") && json_str_is(start2->find("id"), "toolu_1") &&
			      json_str_is(start2->find("name"), "get_weather") && start2->find("input") && start2->find("input")->is_object() &&
			      start2->find("input")->as_object().empty(),
		      "content_block_start frames");
	}
	/* The non-streamed message is the same content in one object. */
	{
		AnthropicMessageBuilder nb("msg_test", "test-model", /*stream=*/false, 42u);
		std::string none;
		none += nb.add_thinking("let me ");
		none += nb.add_thinking("think");
		none += nb.add_text("Hel");
		none += nb.add_text("lo");
		none += nb.add_tool_use("toolu_1", "get_weather", R"({"city": "Paris"})");
		none += nb.add_tool_use("toolu_2", "get_time", "{}");
		none += nb.add_text("bye");
		none += nb.finish("tool_use", "", usage);
		CHECK(none.empty(), "a non-streaming builder produces no frames");
		CHECK(nb.blocks().size() == 5u, "blocks are merged by kind");
		JsonValue msg;
		CHECK(json_parse(format_anthropic_message_response("msg_test", "test-model", nb.blocks(), "tool_use", "", usage), msg) == 0 &&
			      msg.is_object(),
		      "message JSON parses");
		CHECK(json_stringify(*msg.find("content")) == json_stringify(st.content), "same content as the streamed message");
		CHECK(json_str_is(msg.find("type"), "message") && json_str_is(msg.find("role"), "assistant") &&
			      json_str_is(msg.find("id"), "msg_test") && json_str_is(msg.find("model"), "test-model") &&
			      json_str_is(msg.find("stop_reason"), "tool_use") && msg.find("stop_sequence") &&
			      msg.find("stop_sequence")->is_null(),
		      "message envelope: " + json_stringify(msg));
		const JsonValue *u = msg.find("usage");
		CHECK(u && json_int_or(u->find("input_tokens")) == 30 && json_int_or(u->find("output_tokens")) == 9 &&
			      json_int_or(u->find("cache_read_input_tokens")) == 12 &&
			      json_int_or(u->find("cache_creation_input_tokens")) == 0,
		      "message usage");
		JsonValue stopped;
		CHECK(json_parse(format_anthropic_message_response("m", "x", {}, "stop_sequence", "END", usage), stopped) == 0 &&
			      json_str_is(stopped.find("stop_sequence"), "END") && stopped.find("content")->as_array().empty(),
		      "stop_sequence is reported verbatim; no blocks is an empty content array");
	}
	/*
	 * A call whose arguments are not a JSON object (an unconstrained Hermes call may carry any string) has an empty
	 * input; an object keeps its key order and is written compactly. Streamed or not the input is the same, so a
	 * strict stream consumer can always parse the input_json_delta.
	 */
	{
		struct Args {
			const char *what, *input, *want;
		};
		const std::vector<Args> cases = {
			{"empty text", "", "{}"},
			{"plain text", "Paris", "{}"},
			{"an array", "[1]", "{}"},
			{"null", "null", "{}"},
			{"a JSON string", "\"{}\"", "{}"},
			{"a truncated object", "{\"city\":", "{}"},
			{"a spaced object", "{ \"b\": 1,\n  \"a\": [1, 2] }", "{\"b\":1,\"a\":[1,2]}"},
		};
		for (const Args &c : cases) {
			AnthropicMessageBuilder xs("msg_x", "m", /*stream=*/true, 1u), xn("msg_x", "m", /*stream=*/false, 1u);
			std::string             frames = xs.add_tool_use("toolu_1", "f", c.input);
			frames += xs.finish("tool_use", "", usage);
			(void)xn.add_tool_use("toolu_1", "f", c.input);
			const AnthropicStream s     = read_anthropic_payload(frames);
			const JsonValue      *delta = s.frames.size() > 2u ? s.frames[2].find("delta") : nullptr;
			const JsonValue      *part  = delta ? delta->find("partial_json") : nullptr;
			CHECK(s.error.empty() && part && part->is_string() && part->as_string() == c.want,
			      std::string("input_json_delta for ") + c.what + ": " + s.error + " " +
				      (part && part->is_string() ? part->as_string() : std::string("<none>")));
			JsonValue msg;
			CHECK(json_parse(format_anthropic_message_response("msg_x", "m", xn.blocks(), "tool_use", "", usage), msg) == 0 &&
				      msg.is_object() && json_stringify(*msg.find("content")) == json_stringify(s.content),
			      std::string("the same input without streaming for ") + c.what);
		}
	}
	/* No blocks at all: the message still opens and ends; an error event is a bare frame. */
	{
		AnthropicMessageBuilder eb("msg_e", "m", /*stream=*/true, 5u);
		const AnthropicStream es = read_anthropic_payload(eb.finish("end_turn", "", usage));
		const std::vector<std::string> empty_events = {"message_start", "message_delta", "message_stop"};
		CHECK(es.error.empty() && es.events == empty_events && es.content.as_array().empty() && es.stop_reason == "end_turn",
		      "empty message: " + es.error);
		AnthropicMessageBuilder xb("msg_x", "m", true, 5u);
		(void)xb.add_text("partial");
		const std::vector<SseFrame> ef = split_sse_frames(xb.error("api_error", "engine failed"));
		CHECK(ef.size() == 1u && ef[0].ok && ef[0].event == "error" && ef[0].data.find("error") &&
			      json_str_is(ef[0].data.find("error")->find("type"), "api_error") &&
			      json_str_is(ef[0].data.find("error")->find("message"), "engine failed"),
		      "error event");
	}
	std::printf("[PASS] anthropic_message_builder (event grammar, merged blocks, usage, stop reasons, envelopes)\n");
}

/*
 * A tiny Qwen3 whose greedy output is a fixed token script, whatever the prompt: every attention / MLP weight is
 * zero, so the hidden state of a position is the embedding of its token, and lm_head sends the embedding of each
 * token of the chain  "\n" (the last prompt token of a chat turn) -> script[0] -> ... -> script[n-1] -> <|im_end|>
 * to the next one. Script tokens must be distinct vocabulary pieces: single characters, added tokens such as
 * "<think>", or extra pieces (multi-character tokens the model can emit but the tokenizer never produces from
 * text). A grammar mask overrides the script, so scripted models serve unconstrained requests.
 */
bool create_scripted_qwen3_dir(const fs::path &dir, const std::vector<std::string> &script,
			       const std::vector<std::string> &extra_pieces)
{
	fs::create_directories(dir);
	std::vector<std::string> pieces = json_vocab_pieces();
	pieces.insert(pieces.end(), extra_pieces.begin(), extra_pieces.end());
	const uint32_t n_pieces = static_cast<uint32_t>(pieces.size());
	const uint32_t V = n_pieces + 6u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;
	std::unordered_map<std::string, int32_t> id_of;
	const char *const added[] = {"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"};
	bool unique = true;
	for (uint32_t i = 0; i < n_pieces; i++)
		unique = id_of.emplace(pieces[i], static_cast<int32_t>(i)).second && unique;
	for (uint32_t i = 0; i < 6u; i++)
		id_of.emplace(added[i], static_cast<int32_t>(n_pieces + i));
	std::vector<int32_t> chain{id_of.at("\n")};
	for (const std::string &s : script) {
		const auto it = id_of.find(s);
		if (it == id_of.end() || std::find(chain.begin(), chain.end(), it->second) != chain.end())
			unique = false;
		else
			chain.push_back(it->second);
	}
	chain.push_back(id_of.at("<|im_end|>"));
	if (!unique || chain.size() > D) {
		std::fprintf(stderr, "[FAIL] scripted model: every script token must be a distinct vocabulary piece\n");
		g_fails++;
		return false;
	}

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
	write_json_tokenizer(dir, pieces);

	std::vector<float> emb(static_cast<size_t>(V) * D, 0.0f), head(static_cast<size_t>(V) * D, 0.0f);
	for (size_t i = 0u; i + 1u < chain.size(); i++) {
		emb[static_cast<size_t>(chain[i]) * D + i]       = 4.0f;
		head[static_cast<size_t>(chain[i + 1u]) * D + i] = 2.0f;
	}
	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, emb);
	add_bf16(ts, "lm_head.weight", {V, D}, head);
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	for (uint32_t l = 0; l < 2u; l++) {
		const std::string pl = "model.layers." + std::to_string(l) + ".";
		auto zeros = [](size_t n) { return std::vector<float>(n, 0.0f); };
		add_bf16(ts, pl + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, pl + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, pl + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, pl + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, pl + "self_attn.q_proj.weight", {NH * HD, D}, zeros(NH * HD * D));
		add_bf16(ts, pl + "self_attn.k_proj.weight", {NKV * HD, D}, zeros(NKV * HD * D));
		add_bf16(ts, pl + "self_attn.v_proj.weight", {NKV * HD, D}, zeros(NKV * HD * D));
		add_bf16(ts, pl + "self_attn.o_proj.weight", {D, NH * HD}, zeros(D * NH * HD));
		add_bf16(ts, pl + "mlp.gate_proj.weight", {FF, D}, zeros(FF * D));
		add_bf16(ts, pl + "mlp.up_proj.weight", {FF, D}, zeros(FF * D));
		add_bf16(ts, pl + "mlp.down_proj.weight", {D, FF}, zeros(D * FF));
	}
	write_sf(dir / "model.safetensors", ts);
	return true;
}

/* A cinder-serve over a scripted model; false (and a counted failure) when it does not start. */
struct ScriptedServer {
	CinderServer srv;
	uint16_t     port = 0u;
};

bool start_scripted_server(ScriptedServer &s, const fs::path &dir, const char *alias, const std::vector<std::string> &script,
			   const std::vector<std::string> &extra_pieces = {})
{
	if (!create_scripted_qwen3_dir(dir, script, extra_pieces))
		return false;
	std::string err;
	if (s.srv.start(constrained_server_opts(dir, alias), &err) != 0 || s.srv.wait_ready(15000u, &err) != 0) {
		std::fprintf(stderr, "[FAIL] scripted server '%s': %s\n", alias, err.c_str());
		g_fails++;
		return false;
	}
	s.port = s.srv.bound_port();
	return true;
}

/* A whole tool call as one vocabulary piece (the Hermes JSON format). */
const char *const kCallParis = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
const char *const kCallTime  = "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"UTC\"}}\n</tool_call>";

/* Posts body as a non-streamed and as a streamed request: the events must rebuild exactly the non-streamed message. */
void check_anthropic_stream_matches(uint16_t port, const std::string &body, const std::string &what)
{
	const std::string r  = post_messages(port, body);
	const std::string rs = post_messages(port, body.substr(0u, body.size() - 1u) + R"(,"stream":true})");
	CHECK(r.find("200 OK") != std::string::npos && r.find("application/json") != std::string::npos, what + ": " + http_body(r));
	CHECK(rs.find("200 OK") != std::string::npos && rs.find("text/event-stream") != std::string::npos,
	      what + " (stream): " + rs.substr(0u, 300u));
	const JsonValue j = parse_resp_json(r);
	const AnthropicStream s = read_anthropic_stream(rs);
	const JsonValue *u = j.is_object() ? j.find("usage") : nullptr;
	const JsonValue *c = j.is_object() ? j.find("content") : nullptr;
	const JsonValue *sr = j.is_object() ? j.find("stop_reason") : nullptr;
	const JsonValue *ss = j.is_object() ? j.find("stop_sequence") : nullptr;
	const JsonValue *id = j.is_object() ? j.find("id") : nullptr;
	CHECK(u && c && sr && sr->is_string() && ss && id && id->is_string(), what + ": message shape: " + http_body(r));
	CHECK(s.error.empty(), what + ": " + s.error);
	CHECK(content_without_ids(s.content) == content_without_ids(*c), what + ": streamed " + json_stringify(s.content) + " vs " + http_body(r));
	CHECK(s.stop_reason == sr->as_string() && json_stringify(s.stop_sequence) == json_stringify(*ss),
	      what + ": stop_reason / stop_sequence");
	CHECK(json_int_or(s.delta_usage.find("output_tokens")) == json_int_or(u->find("output_tokens")), what + ": output_tokens");
	/* Input = uncached + cache reads; the second request may hit the cache the first one filled. */
	const int64_t total = json_int_or(u->find("input_tokens")) +
	                      json_int_or(u->find("cache_read_input_tokens")) +
	                      json_int_or(u->find("cache_creation_input_tokens"));
	const int64_t stotal = json_int_or(s.delta_usage.find("input_tokens")) +
	                       json_int_or(s.delta_usage.find("cache_read_input_tokens")) +
	                       json_int_or(s.delta_usage.find("cache_creation_input_tokens"));
	const JsonValue *sm = s.message_start.find("message");
	const JsonValue *su = sm ? sm->find("usage") : nullptr;
	CHECK(total > 0 && stotal == total && su && json_int_or(su->find("input_tokens")) == total,
	      what + ": prompt tokens " + std::to_string(stotal) + " / " + std::to_string(total));
	const JsonValue *sid = sm ? sm->find("id") : nullptr;
	CHECK(sm && json_str_is(sm->find("role"), "assistant") && sid && sid->is_string() &&
		      sid->as_string().rfind("msg_", 0u) == 0u && sid->as_string() != id->as_string(),
	      what + ": message_start identity");
}

void test_serve_anthropic_scripted(const fs::path &tmp_root)
{
	const std::string head = R"({"model":"claude-test","max_tokens":16,"temperature":0,"messages":[{"role":"user","content":"hello"}])";
	/* 1. thinking, then text */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_think", "scripted-think", {"<think>", "t", "</think>", "h", "i"}),
		      "think/text scripted server");
		const std::string think_on = R"(,"thinking":{"type":"enabled","budget_tokens":1024},"system":"Be brief.")";

		/* The same conversation through /v1/chat/completions: the scripted model must split as expected. */
		const std::string chat = post_chat(s.port, R"({"model":"m","messages":[{"role":"system","content":"Be brief."},)"
							   R"({"role":"user","content":"hello"}],"max_tokens":16,"temperature":0,)"
							   R"("chat_template_kwargs":{"enable_thinking":true}})");
		const JsonValue cj = parse_resp_json(chat);
		const JsonValue *cm = first_choice(cj) ? first_choice(cj)->find("message") : nullptr;
		CHECK(cm && json_str_is(cm->find("reasoning_content"), "t") && json_str_is(cm->find("content"), "hi"),
		      "scripted model emits <think>t</think>hi: " + http_body(chat));
		const JsonValue *cu = cj.find("usage");

		const std::string r = post_messages(s.port, head + think_on + "}");
		CHECK(r.find("200 OK") != std::string::npos && r.find("application/json") != std::string::npos, http_body(r));
		const JsonValue j = parse_resp_json(r);
		CHECK(json_str_is(j.find("type"), "message") && json_str_is(j.find("role"), "assistant") &&
			      json_str_is(j.find("model"), "scripted-think") && j.find("id") &&
			      j.find("id")->as_string().rfind("msg_", 0u) == 0u,
		      "message envelope: " + http_body(r));
		CHECK(json_stringify(*j.find("content")) == R"([{"signature":"","thinking":"t","type":"thinking"},{"text":"hi","type":"text"}])",
		      "thinking block then text block: " + http_body(r));
		CHECK(json_str_is(j.find("stop_reason"), "end_turn") && j.find("stop_sequence") && j.find("stop_sequence")->is_null(),
		      "end_turn without a stop sequence");
		const JsonValue *u = j.find("usage");
		CHECK(u && cu &&
		              json_int_or(u->find("output_tokens")) ==
		                      json_int_or(cu->find("completion_tokens")) &&
		              json_int_or(u->find("input_tokens")) +
		                              json_int_or(u->find("cache_read_input_tokens")) +
		                              json_int_or(u->find("cache_creation_input_tokens")) ==
		                      json_int_or(cu->find("prompt_tokens")),
		      "usage matches the OpenAI path token for token: " + http_body(r));

		/* Thinking off (the Anthropic default): the model's <think> text is not split out. */
		for (const std::string &extra : {std::string(), std::string(R"(,"thinking":{"type":"disabled"})")}) {
			const JsonValue off = parse_resp_json(post_messages(s.port, head + extra + "}"));
			CHECK(off.is_object() && json_stringify(*off.find("content")) == R"([{"text":"<think>t</think>hi","type":"text"}])",
			      "no thinking blocks unless enabled: " + json_stringify(off));
		}
		/* Header-less and header-full clients are served alike. */
		CHECK(post_messages(s.port, head + "}", "").find("200 OK") != std::string::npos, "no anthropic headers needed");

		check_anthropic_stream_matches(s.port, head + think_on + "}", "think/text");
		const AnthropicStream st = read_anthropic_stream(post_messages(s.port, head + think_on + R"(,"stream":true})"));
		CHECK(st.error.empty() && collapsed_events(st.events) == kTwoBlockEvents && st.frames[1].find("content_block") &&
			      json_str_is(st.frames[1].find("content_block")->find("type"), "thinking"),
		      "streamed event sequence: " + st.error);

		/* max_tokens cuts the turn short. */
		const std::string cut = R"({"model":"m","max_tokens":3,"temperature":0,"thinking":{"type":"enabled"},)"
					R"("messages":[{"role":"user","content":"hello"}]})";
		const JsonValue cj3 = parse_resp_json(post_messages(s.port, cut));
		CHECK(json_str_is(cj3.find("stop_reason"), "max_tokens") && json_int_or(cj3.find("usage")->find("output_tokens")) == 3 &&
			      json_stringify(*cj3.find("content")) == R"([{"signature":"","thinking":"t","type":"thinking"}])",
		      "max_tokens stop: " + json_stringify(cj3));
		check_anthropic_stream_matches(s.port, cut, "max_tokens");

		/* A repeated system prompt is served from the prefix cache: reported as cache reads, not input. */
		const std::string long_system(160u, 'x');
		const std::string cached = head + R"(,"system":")" + long_system + R"("})";
		const JsonValue first    = parse_resp_json(post_messages(s.port, cached));
		const JsonValue second   = parse_resp_json(post_messages(s.port, cached));
		const JsonValue *u1 = first.find("usage"), *u2 = second.find("usage");
		CHECK(u1 && u2 &&
		              json_int_or(u1->find("input_tokens")) +
		                              json_int_or(u1->find("cache_read_input_tokens")) +
		                              json_int_or(
						      u1->find("cache_creation_input_tokens")) ==
		                      json_int_or(u2->find("input_tokens")) +
		                              json_int_or(u2->find("cache_read_input_tokens")) +
		                              json_int_or(
						      u2->find("cache_creation_input_tokens")) &&
		              json_int_or(u1->find("cache_creation_input_tokens")) > 0 &&
		              json_int_or(u2->find("cache_read_input_tokens")) >
		                      json_int_or(u1->find("cache_read_input_tokens")),
		      "cache reads on a repeated system prompt: " + json_stringify(*u1) + " then " +
		              json_stringify(*u2));
	}
	/* 2. stop sequences */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_words", "scripted-words", {"w", "o", "r", "d", "s", "!"}),
		      "words scripted server");
		const JsonValue plain = parse_resp_json(post_messages(s.port, head + "}"));
		CHECK(json_stringify(*plain.find("content")) == R"([{"text":"words!","type":"text"}])" &&
			      json_str_is(plain.find("stop_reason"), "end_turn"),
		      "script output: " + json_stringify(plain));
		struct StopCase {
			const char *stops, *text, *matched;
		};
		for (const StopCase &c : {StopCase{R"(["!"])", "words", "!"}, StopCase{R"(["zz","s!"])", "word", "s!"},
					  StopCase{R"(["w"])", "", "w"}}) {
			const std::string body = head + R"(,"stop_sequences":)" + c.stops + "}";
			const JsonValue j      = parse_resp_json(post_messages(s.port, body));
			const std::string want = std::string(c.text).empty()
							 ? std::string("[]")
							 : std::string(R"([{"text":")") + c.text + R"(","type":"text"}])";
			CHECK(json_str_is(j.find("stop_reason"), "stop_sequence") && json_str_is(j.find("stop_sequence"), c.matched) &&
				      json_stringify(*j.find("content")) == want,
			      std::string("stop_sequences ") + c.stops + ": " + json_stringify(j));
			check_anthropic_stream_matches(s.port, body, std::string("stop_sequences ") + c.stops);
		}
		/* A stop sequence that never appears changes nothing. */
		const JsonValue none = parse_resp_json(post_messages(s.port, head + R"(,"stop_sequences":["zz"]})"));
		CHECK(json_str_is(none.find("stop_reason"), "end_turn") && none.find("stop_sequence")->is_null(), "unmatched stop sequence");
	}
	std::printf("[PASS] serve_anthropic_scripted (thinking, text, stop sequences, max_tokens, usage, stream == non-stream)\n");
}

void test_serve_anthropic_scripted_tools(const fs::path &tmp_root)
{
	const std::string head =
		std::string(R"({"model":"claude-test","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Weather in Paris?"}],"tools":)") +
		kAnthropicTools;
	/* 1. text, then a tool call that arrives whole in one token */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_tool", "scripted-tool", {"o", "k", kCallParis}, {kCallParis}),
		      "tool scripted server");
		const uint64_t before = metric_u64(s.port, "cinder_serve_tool_calls_total");
		const std::string r   = post_messages(s.port, head + "}");
		const JsonValue j     = parse_resp_json(r);
		const JsonValue *c    = j.is_object() ? j.find("content") : nullptr;
		CHECK(r.find("200 OK") != std::string::npos && c && c->is_array() && c->as_array().size() == 2u &&
			      json_stringify(c->as_array()[0]) == R"({"text":"ok","type":"text"})" &&
			      anthropic_tool_use_ok(c->as_array()[1], "get_weather") &&
			      json_stringify(*c->as_array()[1].find("input")) == R"({"city":"Paris"})",
		      "text then tool_use: " + http_body(r));
		CHECK(json_str_is(j.find("stop_reason"), "tool_use") && j.find("stop_sequence")->is_null(), "stop_reason tool_use");
		check_anthropic_stream_matches(s.port, head + "}", "text + tool call");

		const AnthropicStream st = read_anthropic_stream(post_messages(s.port, head + R"(,"stream":true})"));
		CHECK(st.error.empty() && collapsed_events(st.events) == kTwoBlockEvents, "streamed event sequence: " + st.error);
		size_t tool_start = 0u; /* the content_block_start that opens the tool_use block */
		while (tool_start < st.frames.size() &&
		       !(st.frames[tool_start].find("content_block") &&
			 json_str_is(st.frames[tool_start].find("content_block")->find("type"), "tool_use")))
			tool_start++;
		const JsonValue *tb = tool_start < st.frames.size() ? st.frames[tool_start].find("content_block") : nullptr;
		const JsonValue *td = tool_start + 1u < st.frames.size() ? st.frames[tool_start + 1u].find("delta") : nullptr;
		CHECK(tb && json_str_is(tb->find("type"), "tool_use") && tb->find("input") && tb->find("input")->as_object().empty() &&
			      td && json_str_is(td->find("type"), "input_json_delta") && td->find("partial_json") &&
			      td->find("partial_json")->as_string() == R"({"city":"Paris"})" && st.stop_reason == "tool_use",
		      "tool_use block opens empty and streams its (compact) arguments as input_json_delta");
		/* Four responses so far (plain, stream pair, stream) each carried one call. */
		CHECK(metric_u64(s.port, "cinder_serve_tool_calls_total") == before + 4u, "tool call counter");

		/* tool_choice none / no tools: the call text is plain output. */
		const std::string none_body = std::string(R"({"model":"m","max_tokens":64,"temperature":0,"tools":)") + kAnthropicTools +
					      R"(,"tool_choice":{"type":"none"},"messages":[{"role":"user","content":"x"}]})";
		const JsonValue nj = parse_resp_json(post_messages(s.port, none_body));
		CHECK(nj.is_object() && nj.find("content")->as_array().size() == 1u &&
			      json_str_is(nj.find("content")->as_array()[0].find("type"), "text") &&
			      nj.find("content")->as_array()[0].find("text")->as_string() == std::string("ok") + kCallParis &&
			      json_str_is(nj.find("stop_reason"), "end_turn"),
		      "tool_choice none: " + json_stringify(nj));
		const JsonValue nt = parse_resp_json(post_messages(
			s.port, R"({"model":"m","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"x"}]})"));
		CHECK(nt.is_object() && nt.find("content")->as_array().size() == 1u &&
			      json_str_is(nt.find("content")->as_array()[0].find("type"), "text") && json_str_is(nt.find("stop_reason"), "end_turn"),
		      "no tools: the call text stays text");
	}
	/* 2. a call split over several tokens, after thinking and text */
	{
		ScriptedServer s;
		const std::vector<std::string> extras = {"\n{\"name\": \"", "\", \"arguments\": {\"city\": \"", "\"}}\n"};
		CHECK(start_scripted_server(s, tmp_root / "script_split", "scripted-split",
					    {"<think>", "t", "</think>", "o", "k", "<tool_call>", extras[0], "get_weather", extras[1], "Paris",
					     extras[2], "</tool_call>"},
					    extras),
		      "split-call scripted server");
		const std::string body = head + R"(,"thinking":{"type":"enabled"}})";
		const JsonValue j      = parse_resp_json(post_messages(s.port, body));
		const JsonValue *c     = j.is_object() ? j.find("content") : nullptr;
		CHECK(c && c->as_array().size() == 3u &&
			      json_stringify(c->as_array()[0]) == R"({"signature":"","thinking":"t","type":"thinking"})" &&
			      json_stringify(c->as_array()[1]) == R"({"text":"ok","type":"text"})" &&
			      anthropic_tool_use_ok(c->as_array()[2], "get_weather") &&
			      json_stringify(*c->as_array()[2].find("input")) == R"({"city":"Paris"})" &&
			      json_str_is(j.find("stop_reason"), "tool_use"),
		      "thinking, text, tool_use in order: " + json_stringify(j));
		check_anthropic_stream_matches(s.port, body, "thinking + text + split tool call");
		const AnthropicStream st = read_anthropic_stream(post_messages(s.port, body.substr(0u, body.size() - 1u) + R"(,"stream":true})"));
		CHECK(st.error.empty() && st.content.as_array().size() == 3u && st.frames[st.frames.size() - 2u].find("delta") &&
			      json_str_is(st.frames[st.frames.size() - 2u].find("delta")->find("stop_reason"), "tool_use"),
		      "three blocks with increasing indices: " + st.error);
	}
	/* 3. two calls in one turn; disable_parallel_tool_use keeps the first */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_two", "scripted-two", {kCallParis, kCallTime}, {kCallParis, kCallTime}),
		      "two-call scripted server");
		const JsonValue both = parse_resp_json(post_messages(s.port, head + "}"));
		const JsonValue *c   = both.is_object() ? both.find("content") : nullptr;
		CHECK(c && c->as_array().size() == 2u && anthropic_tool_use_ok(c->as_array()[0], "get_weather") &&
			      anthropic_tool_use_ok(c->as_array()[1], "get_time") &&
			      c->as_array()[0].find("id")->as_string() != c->as_array()[1].find("id")->as_string() &&
			      json_str_is(both.find("stop_reason"), "tool_use"),
		      "two tool_use blocks with distinct ids: " + json_stringify(both));
		const std::string one_body = head + R"(,"tool_choice":{"type":"auto","disable_parallel_tool_use":true}})";
		const JsonValue one        = parse_resp_json(post_messages(s.port, one_body));
		CHECK(one.is_object() && one.find("content")->as_array().size() == 1u &&
			      anthropic_tool_use_ok(one.find("content")->as_array()[0], "get_weather"),
		      "disable_parallel_tool_use keeps one call: " + json_stringify(one));
		check_anthropic_stream_matches(s.port, one_body, "disable_parallel_tool_use");
	}
	/* 4. calls whose string arguments are no JSON object: the input is {} (or the object, compact, in the model's key order) */
	{
		ScriptedServer s;
		auto call = [](const char *name, const std::string &arguments) {
			return std::string("<tool_call>\n{\"name\": \"") + name + "\", \"arguments\": " + json_stringify(JsonValue(arguments)) +
			       "}\n</tool_call>";
		};
		const std::vector<std::string> calls = {call("get_weather", "Paris"), call("get_time", "[1]"), call("get_time", ""),
							call("get_weather", "{ \"unit\": \"C\",  \"city\": \"Paris\" }")};
		CHECK(start_scripted_server(s, tmp_root / "script_args", "scripted-args", calls, calls), "string-arguments scripted server");
		const JsonValue  j = parse_resp_json(post_messages(s.port, head + "}"));
		const JsonValue *c = j.is_object() ? j.find("content") : nullptr;
		const std::vector<std::string> want_input = {"{}", "{}", "{}", R"({"city":"Paris","unit":"C"})"};
		bool shaped = c && c->as_array().size() == want_input.size() && json_str_is(j.find("stop_reason"), "tool_use");
		for (size_t i = 0u; shaped && i < want_input.size(); i++) {
			const JsonValue *in = c->as_array()[i].find("input");
			shaped = json_str_is(c->as_array()[i].find("type"), "tool_use") && in && in->is_object() && json_stringify(*in) == want_input[i];
		}
		CHECK(shaped, "string arguments: a JSON object is the input, anything else is {}: " + json_stringify(j));
		check_anthropic_stream_matches(s.port, head + "}", "string arguments");
		const AnthropicStream st = read_anthropic_stream(post_messages(s.port, head + R"(,"stream":true})"));
		std::vector<std::string> partials;
		for (const JsonValue &f : st.frames) {
			const JsonValue *d = f.find("delta");
			if (d && json_str_is(d->find("type"), "input_json_delta") && d->find("partial_json"))
				partials.push_back(d->find("partial_json")->as_string());
		}
		const std::vector<std::string> want_partials = {"{}", "{}", "{}", R"({"unit":"C","city":"Paris"})"};
		CHECK(st.error.empty() && partials == want_partials, "every input_json_delta is an object, in the model's key order: " + st.error);
	}
	std::printf("[PASS] serve_anthropic_scripted_tools (text + tool_use, split calls, parallel, tool_choice none)\n");
}

void test_serve_anthropic_grammar(const fs::path &q3_dir, const fs::path &q35_dir)
{
	const std::string tools = std::string(R"("tools":)") + kAnthropicTools;
	auto request = [&](const std::string &choice, const std::string &messages, const std::string &extra = "") {
		return std::string(R"({"model":"claude-test","max_tokens":160,"temperature":0,)") + tools + R"(,"tool_choice":)" + choice +
		       R"(,"messages":)" + messages + extra + "}";
	};
	const std::string weather_q = R"([{"role":"user","content":"Weather in Paris?"}])";
	{
		CinderServer srv;
		std::string  err;
		CHECK(srv.start(constrained_server_opts(q3_dir, "q3-anthropic"), &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
		const uint16_t port = srv.bound_port();

		/* tool_choice any / tool force a schema-valid call (Hermes format), streamed or not. */
		const std::string any = request(R"({"type":"any","disable_parallel_tool_use":true})", weather_q);
		const JsonValue j     = parse_resp_json(post_messages(port, any));
		const JsonValue *c    = j.is_object() ? j.find("content") : nullptr;
		CHECK(c && c->as_array().size() == 1u && anthropic_tool_use_ok(c->as_array()[0]) && json_str_is(j.find("stop_reason"), "tool_use"),
		      "tool_choice any: " + json_stringify(j));
		check_anthropic_stream_matches(port, any, "tool_choice any");
		const std::string named = request(R"({"type":"tool","name":"get_time","disable_parallel_tool_use":true})", weather_q);
		const JsonValue nj      = parse_resp_json(post_messages(port, named));
		CHECK(nj.is_object() && nj.find("content")->as_array().size() == 1u &&
			      anthropic_tool_use_ok(nj.find("content")->as_array()[0], "get_time") && json_str_is(nj.find("stop_reason"), "tool_use"),
		      "tool_choice tool: " + json_stringify(nj));
		check_anthropic_stream_matches(port, named, "tool_choice tool");
		/* Parallel calls allowed: every completed call is valid. */
		const JsonValue pj = parse_resp_json(post_messages(port, request(R"({"type":"any"})", weather_q)));
		const JsonValue *pc = pj.is_object() ? pj.find("content") : nullptr;
		bool all_ok = pc && !pc->as_array().empty();
		for (size_t i = 0u; pc && i < pc->as_array().size(); i++)
			all_ok = all_ok && anthropic_tool_use_ok(pc->as_array()[i]);
		CHECK(all_ok, "parallel forced calls: " + json_stringify(pj));

		/* A multi-turn tool conversation renders exactly like its OpenAI chat equivalent: same prompt tokens. */
		const std::string history = R"([{"role":"user","content":"Weather in Rome?"},{"role":"assistant","content":[)"
					    R"({"type":"text","text":"Checking."},{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Rome"}}]},)"
					    R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"{\"temp\":21}"}]}])";
		const std::string mt = request(R"({"type":"any","disable_parallel_tool_use":true})", history, R"(,"system":"Be brief.")");
		const std::string mr = post_messages(port, mt);
		const JsonValue mj   = parse_resp_json(mr);
		CHECK(mr.find("200 OK") != std::string::npos && mj.find("content")->as_array().size() == 1u &&
			      anthropic_tool_use_ok(mj.find("content")->as_array()[0]),
		      "multi-turn tool_result conversation: " + http_body(mr));
		const std::string chat_body =
			std::string(R"({"model":"m","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Weather in Rome?"},)"
				    R"({"role":"assistant","content":"Checking.","tool_calls":[{"id":"toolu_1","type":"function","function":)"
				    R"({"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},{"role":"tool","tool_call_id":"toolu_1","content":"{\"temp\":21}"}],)"
				    R"("temperature":0,"max_tokens":160,"parallel_tool_calls":false,"tool_choice":"required","tools":)") +
			kTestTools + R"(,"chat_template_kwargs":{"enable_thinking":false}})";
		const JsonValue cj = parse_resp_json(post_chat(port, chat_body));
		const JsonValue *au = mj.find("usage"), *cu = cj.find("usage");
		CHECK(au && cu &&
		              json_int_or(au->find("input_tokens")) +
		                              json_int_or(au->find("cache_read_input_tokens")) +
		                              json_int_or(
						      au->find("cache_creation_input_tokens")) ==
		                      json_int_or(cu->find("prompt_tokens")),
		      "tool conversation prompt == OpenAI chat prompt: " + json_stringify(mj) +
		              " vs " + json_stringify(cj));
		/* thinking in the history of an earlier assistant turn is rendered too. */
		const std::string with_thinking = R"([{"role":"user","content":"Weather in Rome?"},{"role":"assistant","content":[)"
						  R"({"type":"thinking","thinking":"Use the tool.","signature":"s"},)"
						  R"({"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Rome"}}]},)"
						  R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"21 C"}]}])";
		const JsonValue tj = parse_resp_json(post_messages(port, request(R"({"type":"any","disable_parallel_tool_use":true})", with_thinking)));
		CHECK(tj.is_object() && tj.find("content") && anthropic_tool_use_ok(tj.find("content")->as_array()[0]),
		      "assistant thinking in history: " + json_stringify(tj));

		/* HTTP errors use the Anthropic envelope. */
		struct Err {
			const char *name;
			std::string body;
			int         status;
			const char *type;
			const char *needle;
		};
		const std::string ok_tail = R"("messages":[{"role":"user","content":"hi"}])";
		const std::string huge(5000u, 'x');
		const std::vector<Err> errs = {
			{"malformed JSON", "{not json", 400, "invalid_request_error", ""},
			{"missing max_tokens", R"({"model":"m",)" + ok_tail + "}", 400, "invalid_request_error", "max_tokens"},
			{"image block",
			 R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"http://x/y.png"}}]}]})",
			 400, "invalid_request_error", "image"},
			{"unknown tool_choice name", request(R"({"type":"tool","name":"nope"})", weather_q), 400, "invalid_request_error", "nope"},
			{"unsupported tool parameter schema",
			 R"({"model":"m","max_tokens":8,"tool_choice":{"type":"any"},"tools":[{"name":"f","input_schema":{"type":"object","properties":{"a":{"type":"array","uniqueItems":true}}}}],)" +
				 ok_tail + "}",
			 400, "invalid_request_error", "uniqueItems"},
			{"prompt beyond the context", R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":")" + huge + R"("}]})", 400,
			 "invalid_request_error", "too long"},
		};
		for (const Err &e : errs) {
			const std::string r = post_messages(port, e.body);
			CHECK(anthropic_error_ok(r, e.status, e.type, e.needle), std::string(e.name) + ": " + r.substr(0u, 400u));
		}
		const std::string get = http_request(port, "GET /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(get.rfind("HTTP/1.1 405 ", 0u) == 0u, "GET /v1/messages is a 405");
		/* Local browser clients preflight the Anthropic headers; external origins are rejected by default. */
		const std::string pre = http_request(port, "OPTIONS /v1/messages HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\n"
							    "Access-Control-Request-Method: POST\r\n"
							    "Access-Control-Request-Headers: x-api-key, anthropic-version\r\n\r\n");
		std::string pre_lower = pre;
		for (char &ch : pre_lower)
			ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
		CHECK(pre.rfind("HTTP/1.1 204 ", 0u) == 0u &&
			      pre.find("Access-Control-Allow-Origin: http://localhost:3000\r\n") != std::string::npos &&
			      pre.find("Vary: Origin\r\n") != std::string::npos &&
			      pre_lower.find("x-api-key") != std::string::npos &&
			      pre_lower.find("anthropic-version") != std::string::npos,
		      "CORS preflight allows loopback origin + x-api-key and anthropic-version: " + pre);
		const std::string pre_bad = http_request(port, "OPTIONS /v1/messages HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\n"
								"Access-Control-Request-Method: POST\r\n"
								"Access-Control-Request-Headers: x-api-key, anthropic-version\r\n\r\n");
		CHECK(pre_bad.rfind("HTTP/1.1 403 ", 0u) == 0u &&
			      pre_bad.find("Access-Control-Allow-Origin") == std::string::npos,
		      "CORS preflight rejects external origin by default: " + pre_bad);
		const std::string post_bad = http_request(port, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\n"
								 "Content-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}");
		CHECK(post_bad.rfind("HTTP/1.1 403 ", 0u) == 0u &&
			      post_bad.find("Access-Control-Allow-Origin") == std::string::npos,
		      "Cross-origin POST rejected without preflight: " + post_bad);
		const std::string rebind_get = http_request(port, "GET /v1/models HTTP/1.1\r\nHost: rebind.evil.example:18080\r\n\r\n");
		CHECK(rebind_get.rfind("HTTP/1.1 403 ", 0u) == 0u &&
			      rebind_get.find("Access-Control-Allow-Origin") == std::string::npos,
		      "DNS-rebinding Host header rejected on loopback listener: " + rebind_get);
		const std::string dup_host = http_request(port, "GET /v1/models HTTP/1.1\r\nHost: evil.example\r\nHost: localhost\r\n\r\n");
		CHECK(dup_host.rfind("HTTP/1.1 400 ", 0u) == 0u,
		      "Duplicate Host header rejected with 400: " + dup_host);
		const std::string dup_origin = http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\nOrigin: http://localhost:3000\r\n\r\n");
		CHECK(dup_origin.rfind("HTTP/1.1 400 ", 0u) == 0u,
		      "Duplicate Origin header rejected with 400: " + dup_origin);
		srv.stop();
	}
	/* Qwen XML family: a forced call is parsed into typed input. */
	{
		CinderServer srv;
		std::string  err;
		CHECK(srv.start(constrained_server_opts(q35_dir, "q35-anthropic"), &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
		const std::string any = request(R"({"type":"any","disable_parallel_tool_use":true})", R"([{"role":"user","content":"Time?"}])");
		const JsonValue j     = parse_resp_json(post_messages(srv.bound_port(), any));
		CHECK(j.is_object() && j.find("content")->as_array().size() == 1u && anthropic_tool_use_ok(j.find("content")->as_array()[0]) &&
			      json_str_is(j.find("stop_reason"), "tool_use"),
		      "qwen xml tool_choice any: " + json_stringify(j));
		check_anthropic_stream_matches(srv.bound_port(), any, "qwen xml tool_choice any");
		srv.stop();
	}
	std::printf("[PASS] serve_anthropic_grammar (tool_choice any/tool, parallel, multi-turn == chat prompt, Qwen XML, 400 envelopes, CORS)\n");
}

/* ---- OpenAI Responses API: POST /v1/responses ---- */

/* A streamed response rebuilt from its events. */
struct ResponsesStream {
	std::string              error; /* empty when the event sequence is well formed */
	std::vector<std::string> events;
	std::vector<JsonValue>   frames; /* the data of every event */
	std::string              terminal;
	JsonValue                created;        /* the response of response.created */
	JsonValue                final_response; /* the response of the terminal event */
	JsonValue                output = JsonValue::make_array(); /* the items as response.output_item.done reports them */
};

/*
 * Checks the Responses event grammar: response.created and response.in_progress, then per output item
 * output_item.added, the content part / delta / done events of its kind and output_item.done, then exactly one
 * terminal event; sequence_number counts 0, 1, 2 ... and every event addresses the open item.
 */
ResponsesStream read_responses_payload(const std::string &payload)
{
	enum class Stage { None, Added, Part, TextDone, PartDone, Args, ArgsDone };
	ResponsesStream s;
	Stage           stage = Stage::None;
	JsonValue       item;
	std::string     text; /* the open item's text, or its arguments */
	std::string     kind; /* message / reasoning / function_call */
	int64_t         seq = 0;
	bool            done = false;
	auto bad = [&](const std::string &why) {
		if (s.error.empty())
			s.error = why;
	};
	for (const SseFrame &f : split_sse_frames(payload)) {
		s.events.push_back(f.event);
		s.frames.push_back(f.data);
		if (!f.ok) {
			bad("malformed frame '" + f.event + "'");
			break;
		}
		if (done) {
			bad("event after the terminal one: " + f.event);
			break;
		}
		const std::string &ev = f.event;
		const JsonValue *sn = f.data.find("sequence_number");
		if (!sn || sn->as_int(-1) != seq) {
			bad("sequence_number out of order at " + ev + " (want " + std::to_string(seq) + ")");
			break;
		}
		seq++;
		const JsonValue *oi = f.data.find("output_index"), *ii = f.data.find("item_id"), *ci = f.data.find("content_index");
		const JsonValue *iid = item.is_object() ? item.find("id") : nullptr;
		const bool at_item = oi && oi->as_int(-1) == static_cast<int64_t>(s.output.as_array().size()) && ii && ii->is_string() &&
				     iid && ii->as_string() == iid->as_string();
		const bool at_part = at_item && ci && ci->as_int(-1) == 0;
		if (s.events.size() == 1u) {
			if (ev != "response.created" || !f.data.find("response")) {
				bad("first event is " + ev);
				break;
			}
			s.created = *f.data.find("response");
		} else if (s.events.size() == 2u) {
			if (ev != "response.in_progress") {
				bad("second event is " + ev);
				break;
			}
		} else if (ev == "response.output_item.added") {
			const JsonValue *it = f.data.find("item");
			const JsonValue *ty = it ? it->find("type") : nullptr;
			if (stage != Stage::None || !oi || oi->as_int(-1) != static_cast<int64_t>(s.output.as_array().size()) || !ty ||
			    !ty->is_string() || !it->find("id")) {
				bad("output_item.added out of order");
				break;
			}
			item  = *it;
			kind  = ty->as_string();
			text.clear();
			stage = Stage::Added;
		} else if (ev == "response.content_part.added") {
			if (stage != Stage::Added || !at_part || kind == "function_call") {
				bad("content_part.added out of order");
				break;
			}
			stage = Stage::Part;
		} else if (ev == "response.output_text.delta" || ev == "response.reasoning_text.delta") {
			const JsonValue *d = f.data.find("delta");
			const bool right_kind = (ev == "response.output_text.delta") == (kind == "message");
			if (stage != Stage::Part || !at_part || !d || !d->is_string() || !right_kind) {
				bad("text delta out of order");
				break;
			}
			text += d->as_string();
		} else if (ev == "response.output_text.done" || ev == "response.reasoning_text.done") {
			const JsonValue *t = f.data.find("text");
			const bool right_kind = (ev == "response.output_text.done") == (kind == "message");
			if (stage != Stage::Part || !at_part || !t || !t->is_string() || t->as_string() != text || !right_kind) {
				bad("text done out of order or not the concatenated deltas");
				break;
			}
			stage = Stage::TextDone;
		} else if (ev == "response.content_part.done") {
			const JsonValue *p  = f.data.find("part");
			const JsonValue *pt = p ? p->find("text") : nullptr;
			if (stage != Stage::TextDone || !at_part || !pt || !pt->is_string() || pt->as_string() != text) {
				bad("content_part.done out of order");
				break;
			}
			stage = Stage::PartDone;
		} else if (ev == "response.function_call_arguments.delta") {
			const JsonValue *d = f.data.find("delta");
			if ((stage != Stage::Added && stage != Stage::Args) || !at_item || kind != "function_call" || !d || !d->is_string()) {
				bad("arguments delta out of order");
				break;
			}
			text += d->as_string();
			stage = Stage::Args;
		} else if (ev == "response.function_call_arguments.done") {
			const JsonValue *a = f.data.find("arguments");
			if (stage != Stage::Args || !at_item || !a || !a->is_string() || a->as_string() != text) {
				bad("arguments done out of order or not the concatenated deltas");
				break;
			}
			stage = Stage::ArgsDone;
		} else if (ev == "response.output_item.done") {
			const JsonValue *it = f.data.find("item");
			const bool closed = (kind == "function_call") ? stage == Stage::ArgsDone : stage == Stage::PartDone;
			if (!closed || !oi || oi->as_int(-1) != static_cast<int64_t>(s.output.as_array().size()) || !it || !it->is_object() ||
			    !json_str_is(it->find("status"), "completed") || !it->find("id") || it->find("id")->as_string() != iid->as_string()) {
				bad("output_item.done out of order");
				break;
			}
			s.output.push_back(*it);
			stage = Stage::None;
		} else if (ev == "response.completed" || ev == "response.incomplete" || ev == "response.failed") {
			const JsonValue *r = f.data.find("response");
			if (stage != Stage::None || !r || !r->is_object()) {
				bad(ev + " with an item still open");
				break;
			}
			s.terminal       = ev;
			s.final_response = *r;
			done             = true;
		} else {
			bad("unexpected event " + ev);
			break;
		}
	}
	if (s.error.empty() && !done)
		bad("stream ended without a terminal event");
	return s;
}

ResponsesStream read_responses_stream(const std::string &resp) { return read_responses_payload(dechunked_body(resp)); }

/* An output array with item and call ids replaced, so two runs of the same request compare equal. */
std::string output_without_ids(const JsonValue &output)
{
	JsonValue copy = output;
	if (copy.is_array()) {
		for (JsonValue &it : copy.as_array()) {
			if (it.is_object() && it.find("id"))
				it["id"] = "ID";
			if (it.is_object() && it.find("call_id"))
				it["call_id"] = "CALL";
		}
	}
	return json_stringify(copy);
}

/* The same two functions as kTestTools, declared the Responses way (flat, no "function" wrapper). */
const char *const kResponsesTools =
	R"([{"type":"function","name":"get_weather","description":"Get the weather","parameters":{"type":"object",)"
	R"("properties":{"city":{"type":"string","enum":["Paris","Rome"]},"unit":{"type":"string","enum":["C","F"]}},)"
	R"("required":["city"]}},{"type":"function","name":"get_time","parameters":{"type":"object",)"
	R"("properties":{"tz":{"enum":["UTC","CET"]}},"required":["tz"]}}])";

/* A function_call output item for kResponsesTools: fc_ id, call_ call_id, declared tool, schema-valid arguments. */
bool function_call_item_ok(const JsonValue &it, const char *want_name = nullptr)
{
	const JsonValue *id = it.find("id"), *call_id = it.find("call_id"), *name = it.find("name"), *args = it.find("arguments");
	if (!json_str_is(it.find("type"), "function_call") || !json_str_is(it.find("status"), "completed") || !id || !id->is_string() ||
	    id->as_string().rfind("fc_", 0u) != 0u || !call_id || !call_id->is_string() || call_id->as_string().rfind("call_", 0u) != 0u ||
	    !name || !name->is_string() || !args || !args->is_string())
		return false;
	if (want_name && name->as_string() != want_name)
		return false;
	JsonValue a;
	if (json_parse(args->as_string(), a) != 0 || !a.is_object())
		return false;
	if (name->as_string() == "get_weather") {
		const JsonValue *city = a.find("city"), *unit = a.find("unit");
		return city && city->is_string() && (city->as_string() == "Paris" || city->as_string() == "Rome") &&
		       (!unit || (unit->is_string() && (unit->as_string() == "C" || unit->as_string() == "F")));
	}
	if (name->as_string() == "get_time") {
		const JsonValue *tz = a.find("tz");
		return tz && tz->is_string() && (tz->as_string() == "UTC" || tz->as_string() == "CET") && a.as_object().size() == 1u;
	}
	return false;
}

/* Parses body (key order kept, like the server) and translates it; -EINVAL with err for a rejected request. */
int translate_responses(const std::string &body, ResponsesParseResult &out, std::string &err)
{
	JsonValue        j;
	JsonParseOptions po;
	po.preserve_key_order = true;
	if (json_parse(body, j, &err, po) != 0)
		return -EPROTO; /* the test's own JSON is malformed */
	return parse_openai_responses_request(j, out, err);
}

void test_responses_request_translation()
{
	std::string err;
	ResponsesParseResult r;

	/* The smallest request, and its defaults. */
	CHECK(translate_responses(R"({"model":"m","input":"hi"})", r, err) == 0, err);
	CHECK(r.messages.size() == 1u && r.messages[0].role == "user" && r.messages[0].content == "hi", "string input is one user message");
	CHECK(r.max_output_tokens == 0u && r.temperature < 0.0f && r.top_p < 0.0f && !r.stream && !r.enable_thinking.has_value() &&
		      r.text_format.kind == ResponsesTextFormat::Kind::Text && r.tools.empty() &&
		      r.tool_choice.mode == ToolChoiceMode::None && r.parallel_tool_calls,
	      "defaults: server sampling, no stream, server thinking default, no tools");
	CHECK(translate_responses(R"({"model":"m","instructions":"Be brief.","input":"hi"})", r, err) == 0 && r.messages.size() == 2u &&
		      r.messages[0].role == "system" && r.messages[0].content == "Be brief." && r.messages[1].role == "user",
	      "instructions are the first (system) message");

	/* Sampling controls, stream, reasoning effort, and fields that are accepted and ignored. */
	CHECK(translate_responses(R"({"model":"m","input":"hi","max_output_tokens":77,"temperature":0.25,"top_p":0.5,"stream":true,)"
				  R"("store":false,"metadata":{"a":"b"},"previous_response_id":null,"truncation":"auto","user":"u",)"
				  R"("include":["reasoning.encrypted_content"],"text":{"verbosity":"low"}})",
				  r, err) == 0,
	      err);
	CHECK(r.max_output_tokens == 77u && r.temperature == 0.25f && r.top_p == 0.5f && r.stream, "sampling controls are carried over");
	for (const auto &[reasoning, want] : std::vector<std::pair<std::string, int>>{
		     {R"({"effort":"none"})", 0}, {R"({"effort":"low"})", 1}, {R"({"effort":"medium","summary":"auto"})", 1},
		     {R"({"effort":"high"})", 1}, {R"({"effort":null})", -1},   {R"({})", -1}}) {
		CHECK(translate_responses(R"({"model":"m","input":"hi","reasoning":)" + reasoning + "}", r, err) == 0, reasoning + ": " + err);
		CHECK((want < 0 ? !r.enable_thinking.has_value() : (r.enable_thinking.has_value() && *r.enable_thinking == (want == 1))),
		      "reasoning " + reasoning);
	}

	/* Message items: with or without `type`, string or part content, developer == system. */
	CHECK(translate_responses(
		      R"({"model":"m","input":[{"type":"message","role":"developer","content":"Rules."},)"
		      R"({"role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_text","text":"b"}]},)"
		      R"({"type":"message","role":"assistant","content":[{"type":"output_text","text":"c","annotations":[]}]},)"
		      R"({"role":"assistant","content":"d"},{"role":"user","content":"e"}]})",
		      r, err) == 0,
	      err);
	CHECK(r.messages.size() == 5u && r.messages[0].role == "system" && r.messages[0].content == "Rules." && r.messages[1].role == "user" &&
		      r.messages[1].content == "a\n\nb" && r.messages[2].role == "assistant" && r.messages[2].content == "c" &&
		      r.messages[3].role == "assistant" && r.messages[3].content == "d" && r.messages[4].content == "e",
	      "message items; consecutive assistant messages stay separate turns");

	/* Function calls fold into the assistant turn; outputs are tool messages. */
	CHECK(translate_responses(
		      R"({"model":"m","input":[{"role":"user","content":"Weather?"},)"
		      R"({"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"Need a tool."}]},)"
		      R"({"type":"message","role":"assistant","content":"Checking."},)"
		      R"({"type":"function_call","call_id":"call_a","name":"get_weather","arguments":"{\"city\":\"Rome\",\"unit\":\"C\"}"},)"
		      R"({"type":"function_call","id":"fc_2","call_id":"call_b","name":"get_time","arguments":{"tz":"UTC"}},)"
		      R"({"type":"function_call_output","call_id":"call_a","output":"21 C"},)"
		      R"({"type":"function_call_output","call_id":"call_b","output":[{"type":"input_text","text":"line1"},{"type":"input_text","text":"line2"}]},)"
		      R"({"role":"user","content":"ok?"}]})",
		      r, err) == 0,
	      err);
	CHECK(r.messages.size() == 5u && r.messages[1].role == "assistant" && r.messages[1].reasoning_content == "Need a tool." &&
		      r.messages[1].content == "Checking." && r.messages[1].tool_calls.size() == 2u,
	      "reasoning + message + calls are one assistant message");
	CHECK(r.messages[1].tool_calls[0].id == "call_a" && r.messages[1].tool_calls[0].name == "get_weather" &&
		      r.messages[1].tool_calls[0].arguments == R"({"city":"Rome","unit":"C"})" && r.messages[1].tool_calls[1].id == "call_b" &&
		      r.messages[1].tool_calls[1].arguments == R"({"tz":"UTC"})",
	      "call arguments (a JSON string, or an object dumped compactly)");
	CHECK(r.messages[2].role == "tool" && r.messages[2].tool_call_id == "call_a" && r.messages[2].content == "21 C" &&
		      r.messages[3].role == "tool" && r.messages[3].tool_call_id == "call_b" && r.messages[3].content == "line1\n\nline2" &&
		      r.messages[4].role == "user" && r.messages[4].content == "ok?",
	      "function_call_output items are tool messages");
	/* A reasoning item without reasoning_text (summary / encrypted content only) adds nothing. */
	CHECK(translate_responses(R"({"model":"m","input":[{"role":"user","content":"x"},{"type":"reasoning","id":"rs_1",)"
				  R"("summary":[{"type":"summary_text","text":"s"}],"encrypted_content":"zz"},{"role":"user","content":"y"}]})",
				  r, err) == 0 &&
		      r.messages.size() == 2u,
	      "summary-only reasoning is dropped");
	/* A call after an assistant message that already has content starts a new turn only for a new message. */
	CHECK(translate_responses(R"({"model":"m","input":[{"role":"user","content":"x"},{"role":"assistant","content":"A"},)"
				  R"({"type":"function_call","call_id":"c","name":"f","arguments":"{}"}]})",
				  r, err) == 0 &&
		      r.messages.size() == 2u && r.messages[1].content == "A" && r.messages[1].tool_calls.size() == 1u && r.messages[1].tool_calls[0].arguments == "{}",
	      "a call joins the open assistant turn");

	/* text.format. */
	const std::string schema = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})";
	CHECK(translate_responses(R"({"model":"m","input":"x","text":{"format":{"type":"json_schema","name":"pick","strict":true,"schema":)" + schema + "}}}",
				  r, err) == 0,
	      err);
	CHECK(r.text_format.kind == ResponsesTextFormat::Kind::JsonSchema && r.text_format.name == "pick" && r.text_format.schema.is_object() &&
		      r.text_format.schema.find("properties") != nullptr,
	      "json_schema text format");
	CHECK(translate_responses(R"({"model":"m","input":"x","text":{"format":{"type":"json_object"}}})", r, err) == 0 &&
		      r.text_format.kind == ResponsesTextFormat::Kind::JsonObject,
	      "json_object text format");
	CHECK(translate_responses(R"({"model":"m","input":"x","text":{"format":{"type":"text"}}})", r, err) == 0 &&
		      r.text_format.kind == ResponsesTextFormat::Kind::Text,
	      "text format");
	/* A json_schema format needs a name: 1 to 64 letters, digits, '_' or '-'. */
	for (const std::string &n : {std::string("a"), std::string("weather_report-v2"), std::string(64u, 'n')}) {
		CHECK(translate_responses(R"({"model":"m","input":"x","text":{"format":{"type":"json_schema","name":")" + n + R"(","schema":)" + schema +
						  "}}}",
					  r, err) == 0 &&
			      r.text_format.name == n,
		      "json_schema name '" + n + "': " + err);
	}

	/* tools, tool_choice and the chat-template `tools` array. */
	const std::string with_tools = R"({"model":"m","input":"x","tools":)" + std::string(kResponsesTools);
	CHECK(translate_responses(with_tools + "}", r, err) == 0, err);
	CHECK(r.tools.size() == 2u && r.tools[0].name == "get_weather" && r.tools[0].description == "Get the weather" && r.tools[0].has_parameters &&
		      r.tools[1].name == "get_time" && r.tool_choice.mode == ToolChoiceMode::Auto && r.parallel_tool_calls,
	      "tools default to tool_choice auto");
	CHECK(json_dumps_python(r.chat_tools) ==
		      R"([{"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": {"type": "object", )"
		      R"("properties": {"city": {"type": "string", "enum": ["Paris", "Rome"]}, "unit": {"type": "string", "enum": ["C", "F"]}}, )"
		      R"("required": ["city"]}}}, {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", )"
		      R"("properties": {"tz": {"enum": ["UTC", "CET"]}}, "required": ["tz"]}}}])",
	      "chat_tools is the OpenAI chat tools array: " + json_dumps_python(r.chat_tools));
	struct ChoiceCase {
		const char    *json;
		ToolChoiceMode mode;
		const char    *name;
	};
	for (const ChoiceCase &c : {ChoiceCase{R"("auto")", ToolChoiceMode::Auto, ""}, ChoiceCase{R"("none")", ToolChoiceMode::None, ""},
				    ChoiceCase{R"("required")", ToolChoiceMode::Required, ""},
				    ChoiceCase{R"({"type":"function","name":"get_time"})", ToolChoiceMode::Function, "get_time"}}) {
		CHECK(translate_responses(with_tools + R"(,"tool_choice":)" + c.json + R"(,"parallel_tool_calls":false})", r, err) == 0,
		      std::string(c.json) + ": " + err);
		CHECK(r.tool_choice.mode == c.mode && r.tool_choice.name == c.name && !r.parallel_tool_calls, std::string("tool_choice ") + c.json);
	}
	CHECK(translate_responses(R"({"model":"m","input":"x","tool_choice":"auto"})", r, err) == 0 && r.tool_choice.mode == ToolChoiceMode::None,
	      "tool_choice auto without tools is no tool use");

	/* The request settings every Response object repeats. */
	CHECK(translate_responses(with_tools + R"(,"instructions":"Be brief.","temperature":0.5,"max_output_tokens":9,"tool_choice":"required"})", r, err) == 0,
	      err);
	{
		const JsonValue *tools = r.echo.find("tools"), *tc = r.echo.find("tool_choice"), *ins = r.echo.find("instructions"),
				*temp = r.echo.find("temperature"), *topp = r.echo.find("top_p"), *mot = r.echo.find("max_output_tokens"),
				*par = r.echo.find("parallel_tool_calls"), *text = r.echo.find("text");
		CHECK(r.echo.is_object() && tools && tools->is_array() && tools->as_array().size() == 2u && json_str_is(tc, "required") &&
			      json_str_is(ins, "Be brief.") && temp && temp->is_number() && temp->as_double() == 0.5 && topp && topp->is_null() &&
			      mot && json_int_or(mot) == 9 && par && par->is_bool() && par->as_bool(false) && text && text->find("format") &&
			      json_str_is(text->find("format")->find("type"), "text"),
		      "echo: " + json_stringify(r.echo));
	}

	/* Rejections: every one is -EINVAL and the message names the offending field. */
	auto with = [&](const std::string &extra) { return R"({"model":"m","input":"hi",)" + extra + "}"; };
	auto items = [&](const std::string &input) { return R"({"model":"m","input":)" + input + "}"; };
	const std::string fn_ok = R"({"type":"function","name":"f","parameters":{"type":"object"}})";
	struct Bad {
		std::string name, body, needle;
	};
	const std::vector<Bad> bad = {
		{"body is not an object", "[1]", "JSON object"},
		{"missing model", R"({"input":"hi"})", "model"},
		{"model is a number", R"({"model":5,"input":"hi"})", "model"},
		{"missing input", R"({"model":"m"})", "input"},
		{"input is null", R"({"model":"m","input":null})", "input"},
		{"input is a number", items("5"), "input"},
		{"empty input string", items(R"("")"), "input"},
		{"empty input array", items("[]"), "input"},
		{"input item is a string", items(R"(["hi"])"), "input[0]"},
		{"web_search_call item", items(R"([{"type":"web_search_call","id":"ws_1","status":"completed"}])"), "web_search_call"},
		{"item_reference item", items(R"([{"type":"item_reference","id":"msg_1"}])"), "item_reference"},
		{"computer_call item", items(R"([{"type":"computer_call","call_id":"c"}])"), "computer_call"},
		{"message role tool", items(R"([{"role":"tool","content":"x"}])"), "role"},
		{"message without role", items(R"([{"type":"message","content":"x"}])"), "role"},
		{"message without content", items(R"([{"role":"user"}])"), "content"},
		{"content is a number", items(R"([{"role":"user","content":5}])"), "content"},
		{"input_image part", items(R"([{"role":"user","content":[{"type":"input_image","image_url":"http://x/y.png"}]}])"), "input_image"},
		{"input_file part", items(R"([{"role":"user","content":[{"type":"input_file","file_id":"file_1"}]}])"), "input_file"},
		{"unknown part type", items(R"([{"role":"user","content":[{"type":"input_video"}]}])"), "input_video"},
		{"text part without text", items(R"([{"role":"user","content":[{"type":"input_text"}]}])"), "text"},
		{"function_call without call_id", items(R"([{"type":"function_call","name":"f","arguments":"{}"}])"), "call_id"},
		{"function_call without name", items(R"([{"type":"function_call","call_id":"c","arguments":"{}"}])"), "name"},
		{"function_call arguments are a number", items(R"([{"type":"function_call","call_id":"c","name":"f","arguments":5}])"), "arguments"},
		{"function_call_output without call_id", items(R"([{"type":"function_call_output","output":"x"}])"), "call_id"},
		{"function_call_output without output", items(R"([{"type":"function_call_output","call_id":"c"}])"), "output"},
		{"previous_response_id is a number", with(R"("previous_response_id":123)"), "previous_response_id"},
		{"conversation", with(R"("conversation":"conv_1")"), "conversation"},
		{"background", with(R"("background":true)"), "background"},
		{"prompt", with(R"("prompt":{"id":"pmpt_1"})"), "prompt"},
		{"instructions is a number", with(R"("instructions":5)"), "instructions"},
		{"tools is an object", with(R"("tools":{})"), "tools"},
		{"tool is a string", with(R"("tools":["f"])"), "tools[0]"},
		{"web_search tool", with(R"("tools":[{"type":"web_search"}])"), "web_search"},
		{"file_search tool", with(R"("tools":[{"type":"file_search","vector_store_ids":["vs_1"]}])"), "file_search"},
		{"code_interpreter tool", with(R"("tools":[{"type":"code_interpreter","container":{"type":"auto"}}])"), "code_interpreter"},
		{"tool without type", with(R"("tools":[{"name":"f"}])"), "tools[0].type"},
		{"function without name", with(R"("tools":[{"type":"function","parameters":{}}])"), "name"},
		{"function with a bad name", with(R"("tools":[{"type":"function","name":"bad name"}])"), "name"},
		{"duplicate function", with(R"("tools":[)" + fn_ok + "," + fn_ok + "]"), "duplicate"},
		{"parameters is a string", with(R"("tools":[{"type":"function","name":"f","parameters":"x"}])"), "parameters"},
		{"description is a number", with(R"("tools":[{"type":"function","name":"f","description":5}])"), "description"},
		{"tool_choice is a number", with(R"("tools":[)" + fn_ok + R"(],"tool_choice":5)"), "tool_choice"},
		{"unknown tool_choice string", with(R"("tools":[)" + fn_ok + R"(],"tool_choice":"sometimes")"), "tool_choice"},
		{"hosted tool_choice", with(R"("tools":[)" + fn_ok + R"(],"tool_choice":{"type":"web_search_preview"})"), "web_search_preview"},
		{"tool_choice function without name", with(R"("tools":[)" + fn_ok + R"(],"tool_choice":{"type":"function"})"), "tool_choice"},
		{"tool_choice names an unknown function", with(R"("tools":[)" + fn_ok + R"(],"tool_choice":{"type":"function","name":"g"})"), "'g'"},
		{"tool_choice required without tools", with(R"("tool_choice":"required")"), "tool_choice"},
		{"parallel_tool_calls is a string", with(R"("parallel_tool_calls":"no")"), "parallel_tool_calls"},
		{"text is a string", with(R"("text":"json")"), "text"},
		{"unknown text format", with(R"("text":{"format":{"type":"xml"}})"), "text.format"},
		{"json_schema without schema", with(R"("text":{"format":{"type":"json_schema","name":"x"}})"), "schema"},
		{"json_schema schema is a string", with(R"("text":{"format":{"type":"json_schema","name":"x","schema":"s"}})"), "schema"},
		{"json_schema without name", with(R"("text":{"format":{"type":"json_schema","schema":{"type":"object"}}})"), "text.format.name"},
		{"json_schema name is null", with(R"("text":{"format":{"type":"json_schema","name":null,"schema":{"type":"object"}}})"), "text.format.name"},
		{"json_schema name is empty", with(R"("text":{"format":{"type":"json_schema","name":"","schema":{"type":"object"}}})"), "text.format.name"},
		{"json_schema name has a space", with(R"("text":{"format":{"type":"json_schema","name":"my schema","schema":{"type":"object"}}})"), "text.format.name"},
		{"json_schema name is a number", with(R"("text":{"format":{"type":"json_schema","name":5,"schema":{"type":"object"}}})"), "text.format.name"},
		{"json_schema name is 65 characters",
		 with(R"("text":{"format":{"type":"json_schema","name":")" + std::string(65u, 'n') + R"(","schema":{"type":"object"}}})"), "text.format.name"},
		{"reasoning is a string", with(R"("reasoning":"high")"), "reasoning"},
		{"effort is a number", with(R"("reasoning":{"effort":3})"), "effort"},
		{"max_output_tokens 0", with(R"("max_output_tokens":0)"), "max_output_tokens"},
		{"max_output_tokens negative", with(R"("max_output_tokens":-1)"), "max_output_tokens"},
		{"max_output_tokens string", with(R"("max_output_tokens":"5")"), "max_output_tokens"},
		{"max_output_tokens fraction", with(R"("max_output_tokens":1.5)"), "max_output_tokens"},
		{"temperature negative", with(R"("temperature":-1)"), "temperature"},
		{"temperature too high", with(R"("temperature":3)"), "temperature"},
		{"temperature is a string", with(R"("temperature":"hot")"), "temperature"},
		{"top_p too high", with(R"("top_p":2)"), "top_p"},
		{"top_p is a string", with(R"("top_p":"x")"), "top_p"},
		{"stream is a string", with(R"("stream":"yes")"), "stream"},
	};
	for (const Bad &b : bad) {
		ResponsesParseResult br;
		std::string          berr;
		const int            rc = translate_responses(b.body, br, berr);
		CHECK(rc == -EINVAL, "rejected with -EINVAL (" + b.name + "), got " + std::to_string(rc));
		CHECK(berr.find(b.needle) != std::string::npos, "error for '" + b.name + "' names '" + b.needle + "': " + berr);
	}
	std::printf("[PASS] responses_request_translation (defaults, items, calls, reasoning, text.format, tools, echo, %zu rejected requests)\n",
		    bad.size());
}

void test_responses_builder()
{
	CHECK(responses_usage(100u, 40u, 7u, 2u).input_tokens == 100u && responses_usage(100u, 40u, 7u, 2u).cached_tokens == 40u &&
		      responses_usage(100u, 40u, 7u, 2u).output_tokens == 7u && responses_usage(100u, 40u, 7u, 2u).reasoning_tokens == 2u,
	      "usage keeps the whole prompt as input");
	CHECK(responses_usage(10u, 50u, 3u, 9u).cached_tokens == 10u && responses_usage(10u, 50u, 3u, 9u).reasoning_tokens == 3u,
	      "cached tokens clamp to the prompt, reasoning tokens to the output");
	{
		const std::string a = make_responses_id("resp_"), b = make_responses_id("resp_");
		CHECK(a.rfind("resp_", 0u) == 0u && a.size() == 5u + 24u && a.find_first_not_of("0123456789abcdef", 5u) == std::string::npos && a != b,
		      "ids: prefix + 24 hex, unique: " + a);
	}
	JsonValue echo = JsonValue::make_object();
	echo["instructions"]        = "Be brief.";
	echo["parallel_tool_calls"] = true;
	echo["tool_choice"]         = "auto";
	echo["tools"]               = JsonValue::make_array();
	ResponsesUsage usage;
	usage.input_tokens     = 30u;
	usage.cached_tokens    = 12u;
	usage.output_tokens    = 9u;
	usage.reasoning_tokens = 2u;

	/* A streamed response with every item kind, a repeated kind and an empty piece. */
	ResponsesBuilder sb("resp_test", "test-model", 1700000000, echo, /*stream=*/true);
	std::string sse;
	sse += sb.add_reasoning("let me ");
	sse += sb.add_reasoning("think");
	sse += sb.add_text("Hel");
	sse += sb.add_text("lo");
	sse += sb.add_text("");
	sse += sb.add_function_call("call_1", "get_weather", R"({"city":"Paris"})");
	sse += sb.add_function_call("call_2", "get_time", "{}");
	sse += sb.add_text("bye");
	sse += sb.finish(false, usage);
	const ResponsesStream st = read_responses_payload(sse);
	CHECK(st.error.empty(), "event grammar: " + st.error);
	const std::vector<std::string> want_events = {
		"response.created", "response.in_progress",
		"response.output_item.added", "response.content_part.added", "response.reasoning_text.delta", "response.reasoning_text.delta",
		"response.reasoning_text.done", "response.content_part.done", "response.output_item.done",
		"response.output_item.added", "response.content_part.added", "response.output_text.delta", "response.output_text.delta",
		"response.output_text.done", "response.content_part.done", "response.output_item.done",
		"response.output_item.added", "response.function_call_arguments.delta", "response.function_call_arguments.done", "response.output_item.done",
		"response.output_item.added", "response.function_call_arguments.delta", "response.function_call_arguments.done", "response.output_item.done",
		"response.output_item.added", "response.content_part.added", "response.output_text.delta",
		"response.output_text.done", "response.content_part.done", "response.output_item.done",
		"response.completed"};
	CHECK(st.events == want_events, "event sequence");
	CHECK(st.terminal == "response.completed", "terminal event");
	{
		const JsonValue *out = st.final_response.find("output");
		CHECK(out && out->is_array() && json_stringify(*out) == json_stringify(st.output),
		      "the terminal response lists exactly the items output_item.done reported");
		const std::string want_out =
			R"([{"content":[{"text":"let me think","type":"reasoning_text"}],"id":"ID","status":"completed","summary":[],"type":"reasoning"},)"
			R"({"content":[{"annotations":[],"logprobs":[],"text":"Hello","type":"output_text"}],"id":"ID","role":"assistant","status":"completed","type":"message"},)"
			R"({"arguments":"{\"city\":\"Paris\"}","call_id":"CALL","id":"ID","name":"get_weather","status":"completed","type":"function_call"},)"
			R"({"arguments":"{}","call_id":"CALL","id":"ID","name":"get_time","status":"completed","type":"function_call"},)"
			R"({"content":[{"annotations":[],"logprobs":[],"text":"bye","type":"output_text"}],"id":"ID","role":"assistant","status":"completed","type":"message"}])";
		CHECK(output_without_ids(st.output) == want_out, "rebuilt output: " + output_without_ids(st.output));
		const JsonValue *id0 = st.output.as_array()[0].find("id"), *id1 = st.output.as_array()[1].find("id"),
				*id2 = st.output.as_array()[2].find("id");
		CHECK(id0 && id1 && id2 && id0->as_string().rfind("rs_", 0u) == 0u && id1->as_string().rfind("msg_", 0u) == 0u &&
			      id2->as_string().rfind("fc_", 0u) == 0u && id0->as_string() != id1->as_string(),
		      "item ids: rs_ / msg_ / fc_");
	}
	{
		const JsonValue &f = st.final_response;
		const JsonValue *u = f.find("usage");
		const JsonValue *ind = u ? u->find("input_tokens_details") : nullptr, *outd = u ? u->find("output_tokens_details") : nullptr;
		CHECK(json_str_is(f.find("id"), "resp_test") && json_str_is(f.find("object"), "response") && json_str_is(f.find("status"), "completed") &&
			      json_str_is(f.find("model"), "test-model") && json_int_or(f.find("created_at")) == 1700000000 && f.find("error") &&
			      f.find("error")->is_null() && f.find("incomplete_details") && f.find("incomplete_details")->is_null() &&
			      json_str_is(f.find("instructions"), "Be brief.") && json_str_is(f.find("tool_choice"), "auto") &&
			      f.find("parallel_tool_calls") && f.find("tools") && f.find("tools")->is_array(),
		      "terminal response envelope + echoed settings: " + json_stringify(f));
		CHECK(u && ind && outd && json_int_or(u->find("input_tokens")) == 30 && json_int_or(u->find("output_tokens")) == 9 &&
			      json_int_or(u->find("total_tokens")) == 39 && json_int_or(ind->find("cached_tokens")) == 12 &&
			      json_int_or(outd->find("reasoning_tokens")) == 2,
		      "usage: " + json_stringify(f));
		const JsonValue &c = st.created;
		CHECK(json_str_is(c.find("id"), "resp_test") && json_str_is(c.find("status"), "in_progress") && c.find("output") &&
			      c.find("output")->is_array() && c.find("output")->as_array().empty() && c.find("usage") && c.find("usage")->is_null() &&
			      json_str_is(c.find("instructions"), "Be brief."),
		      "response.created: an in_progress response with no output yet: " + json_stringify(c));
		const JsonValue *fc = st.frames[st.frames.size() - 1u].find("sequence_number");
		CHECK(fc && json_int_or(fc) == static_cast<int64_t>(st.frames.size()) - 1, "sequence_number counts every event");
	}
	/* The non-streamed response holds the same items. */
	{
		ResponsesBuilder nb("resp_test", "test-model", 1700000000, echo, /*stream=*/false);
		std::string none;
		none += nb.add_reasoning("let me ");
		none += nb.add_reasoning("think");
		none += nb.add_text("Hel");
		none += nb.add_text("lo");
		none += nb.add_function_call("call_1", "get_weather", R"({"city":"Paris"})");
		none += nb.add_function_call("call_2", "get_time", "{}");
		none += nb.add_text("bye");
		none += nb.finish(false, usage);
		CHECK(none.empty(), "a non-streaming builder produces no frames");
		CHECK(nb.items().size() == 5u, "items are merged by kind");
		JsonValue resp;
		CHECK(json_parse(nb.response_json(), resp) == 0 && resp.is_object(), "response JSON parses");
		CHECK(output_without_ids(*resp.find("output")) == output_without_ids(st.output), "same output as the streamed response");
		CHECK(json_str_is(resp.find("status"), "completed") && json_str_is(resp.find("object"), "response") && resp.find("usage") &&
			      json_int_or(resp.find("usage")->find("total_tokens")) == 39,
		      "response envelope: " + json_stringify(resp));
		ResponsesBuilder pb("resp_p", "m", 5, echo, false);
		JsonValue pending;
		CHECK(json_parse(pb.response_json(), pending) == 0 && json_str_is(pending.find("status"), "in_progress") &&
			      pending.find("output")->as_array().empty() && pending.find("usage")->is_null(),
		      "before finish() the response is in_progress with no usage");
	}
	/* An incomplete response ends with response.incomplete; an empty one still opens and ends. */
	{
		ResponsesBuilder ib("resp_i", "m", 5, echo, /*stream=*/true);
		std::string frames = ib.add_text("cut off");
		frames += ib.finish(true, usage);
		const ResponsesStream is = read_responses_payload(frames);
		const JsonValue *det = is.final_response.find("incomplete_details");
		CHECK(is.error.empty() && is.terminal == "response.incomplete" && json_str_is(is.final_response.find("status"), "incomplete") && det &&
			      json_str_is(det->find("reason"), "max_output_tokens"),
		      "response.incomplete: " + is.error);
		ResponsesBuilder eb("resp_e", "m", 5, echo, true);
		const ResponsesStream es = read_responses_payload(eb.finish(false, usage));
		const std::vector<std::string> empty_events = {"response.created", "response.in_progress", "response.completed"};
		CHECK(es.error.empty() && es.events == empty_events && es.output.as_array().empty(), "empty response: " + es.error);
		ResponsesBuilder xb("resp_x", "m", 5, echo, true);
		std::string failed = xb.add_text("partial");
		failed += xb.fail("server_error", "engine failed");
		const std::vector<SseFrame> ff = split_sse_frames(failed.substr(failed.rfind("event: response.failed")));
		const JsonValue *fr = ff.size() == 1u ? ff[0].data.find("response") : nullptr;
		const JsonValue *fe = fr ? fr->find("error") : nullptr;
		CHECK(fr && fe && ff[0].ok && json_str_is(fr->find("status"), "failed") && json_str_is(fe->find("code"), "server_error") &&
			      json_str_is(fe->find("message"), "engine failed"),
		      "response.failed carries the error: " + failed);
	}
	std::printf("[PASS] responses_builder (event grammar, merged items, usage, incomplete/failed, envelopes)\n");
}

/* Posts body as a non-streamed and as a streamed request: the events must rebuild exactly the non-streamed response. */
void check_responses_stream_matches(uint16_t port, const std::string &body, const std::string &what)
{
	const std::string r  = post_path(port, "/v1/responses", body);
	const std::string rs = post_path(port, "/v1/responses", body.substr(0u, body.size() - 1u) + R"(,"stream":true})");
	CHECK(r.find("200 OK") != std::string::npos && r.find("application/json") != std::string::npos, what + ": " + http_body(r));
	CHECK(rs.find("200 OK") != std::string::npos && rs.find("text/event-stream") != std::string::npos,
	      what + " (stream): " + rs.substr(0u, 300u));
	CHECK(rs.find("[DONE]") == std::string::npos, what + ": a Responses stream has no [DONE] sentinel");
	const JsonValue j = parse_resp_json(r);
	const ResponsesStream s = read_responses_stream(rs);
	const JsonValue *out = j.is_object() ? j.find("output") : nullptr, *status = j.is_object() ? j.find("status") : nullptr,
			*u = j.is_object() ? j.find("usage") : nullptr, *id = j.is_object() ? j.find("id") : nullptr;
	CHECK(out && status && status->is_string() && u && id && id->is_string(), what + ": response shape: " + http_body(r));
	CHECK(s.error.empty(), what + ": " + s.error);
	CHECK(output_without_ids(s.output) == output_without_ids(*out), what + ": streamed " + output_without_ids(s.output) + " vs " + http_body(r));
	const std::string want_terminal = status->as_string() == "incomplete" ? "response.incomplete" : "response.completed";
	CHECK(s.terminal == want_terminal && json_str_is(s.final_response.find("status"), status->as_string().c_str()) &&
		      json_stringify(*s.final_response.find("incomplete_details")) == json_stringify(*j.find("incomplete_details")),
	      what + ": terminal event " + s.terminal + " vs status " + status->as_string());
	const JsonValue *su = s.final_response.find("usage");
	CHECK(su && json_int_or(su->find("input_tokens")) == json_int_or(u->find("input_tokens")) &&
		      json_int_or(su->find("output_tokens")) == json_int_or(u->find("output_tokens")) &&
		      json_int_or(su->find("total_tokens")) == json_int_or(u->find("total_tokens")),
	      what + ": usage " + (su ? json_stringify(*su) : std::string("missing")) + " vs " + json_stringify(*u));
	const JsonValue *sid = s.final_response.find("id");
	CHECK(sid && sid->is_string() && sid->as_string().rfind("resp_", 0u) == 0u && sid->as_string() != id->as_string() &&
		      json_str_is(s.created.find("id"), sid->as_string().c_str()),
	      what + ": response id");
}

void test_serve_responses_scripted(const fs::path &tmp_root)
{
	const std::string head = R"({"model":"gpt-test","max_output_tokens":16,"temperature":0,"input":"hello")";
	/* 1. reasoning, then text */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_think_r", "scripted-think-r", {"<think>", "t", "</think>", "h", "i"}),
		      "think/text scripted server");
		const std::string chat = post_chat(s.port, R"({"model":"m","messages":[{"role":"system","content":"Be brief."},)"
							   R"({"role":"user","content":"hello"}],"max_tokens":16,"temperature":0})");
		const JsonValue cj = parse_resp_json(chat);
		const JsonValue *cu = cj.find("usage");
		CHECK(cu, "chat reference: " + http_body(chat));

		const std::string r = post_path(s.port, "/v1/responses", head + R"(,"instructions":"Be brief."})");
		CHECK(r.find("200 OK") != std::string::npos && r.find("application/json") != std::string::npos, http_body(r));
		const JsonValue j  = parse_resp_json(r);
		const JsonValue *o = j.is_object() ? j.find("output") : nullptr;
		CHECK(json_str_is(j.find("object"), "response") && json_str_is(j.find("status"), "completed") && json_str_is(j.find("model"), "scripted-think-r") &&
			      j.find("id") && j.find("id")->as_string().rfind("resp_", 0u) == 0u && json_int_or(j.find("created_at")) > 0 &&
			      j.find("error") && j.find("error")->is_null() && j.find("incomplete_details") && j.find("incomplete_details")->is_null(),
		      "response envelope: " + http_body(r));
		CHECK(o && o->as_array().size() == 2u &&
			      output_without_ids(*o) ==
				      R"([{"content":[{"text":"t","type":"reasoning_text"}],"id":"ID","status":"completed","summary":[],"type":"reasoning"},)"
				      R"({"content":[{"annotations":[],"logprobs":[],"text":"hi","type":"output_text"}],"id":"ID","role":"assistant","status":"completed","type":"message"}])",
		      "reasoning item, then message item: " + http_body(r));
		const JsonValue *u = j.find("usage");
		const JsonValue *ind = u ? u->find("input_tokens_details") : nullptr, *outd = u ? u->find("output_tokens_details") : nullptr;
		CHECK(u && cu && ind && outd && json_int_or(u->find("input_tokens")) == json_int_or(cu->find("prompt_tokens")) &&
			      json_int_or(u->find("output_tokens")) == json_int_or(cu->find("completion_tokens")) &&
			      json_int_or(u->find("total_tokens")) == json_int_or(u->find("input_tokens")) + json_int_or(u->find("output_tokens")) &&
			      json_int_or(outd->find("reasoning_tokens")) == 1 && json_int_or(ind->find("cached_tokens")) >= 0,
		      "usage matches the OpenAI path token for token: " + http_body(r));

		/* reasoning.effort "none" turns thinking off and forbids the model from opening a <think> block: the
		 * scripted model's <think> is masked, so there is no reasoning item and no <think> text. */
		const JsonValue off = parse_resp_json(post_path(s.port, "/v1/responses", head + R"(,"reasoning":{"effort":"none"}})"));
		const JsonValue *oo = off.is_object() ? off.find("output") : nullptr;
		CHECK(oo && oo->as_array().size() == 1u &&
		              output_without_ids(*oo).find("<think>") == std::string::npos &&
		              output_without_ids(*oo).find("reasoning_text") == std::string::npos &&
		              json_int_or(off.find("usage")
		                                  ->find("output_tokens_details")
		                                  ->find("reasoning_tokens")) == 0,
		      "effort none: " + json_stringify(off));
		/* The same conversation through chat with thinking off: identical prompt. */
		const JsonValue cn = parse_resp_json(post_chat(s.port, R"({"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"temperature":0,)"
								       R"("chat_template_kwargs":{"enable_thinking":false}})"));
		CHECK(json_int_or(off.find("usage")->find("input_tokens")) == json_int_or(cn.find("usage")->find("prompt_tokens")),
		      "effort none renders the thinking-off prompt");

		check_responses_stream_matches(s.port, head + R"(,"instructions":"Be brief."})", "reasoning/text");
		const ResponsesStream st = read_responses_stream(post_path(s.port, "/v1/responses", head + R"(,"stream":true})"));
		const std::vector<std::string> want = {
			"response.created", "response.in_progress", "response.output_item.added", "response.content_part.added",
			"response.reasoning_text.delta", "response.reasoning_text.done", "response.content_part.done", "response.output_item.done",
			"response.output_item.added", "response.content_part.added", "response.output_text.delta", "response.output_text.delta",
			"response.output_text.done", "response.content_part.done", "response.output_item.done", "response.completed"};
		CHECK(st.error.empty() && st.events == want, "streamed event sequence: " + st.error);

		/* max_output_tokens cuts the response short: incomplete. */
		const std::string cut = R"({"model":"m","max_output_tokens":3,"temperature":0,"input":"hello"})";
		const JsonValue cj3   = parse_resp_json(post_path(s.port, "/v1/responses", cut));
		const JsonValue *det  = cj3.is_object() ? cj3.find("incomplete_details") : nullptr;
		CHECK(json_str_is(cj3.find("status"), "incomplete") && det && json_str_is(det->find("reason"), "max_output_tokens") &&
			      json_int_or(cj3.find("usage")->find("output_tokens")) == 3,
		      "max_output_tokens: " + json_stringify(cj3));
		check_responses_stream_matches(s.port, cut, "max_output_tokens");
		const ResponsesStream sc = read_responses_stream(post_path(s.port, "/v1/responses", cut.substr(0u, cut.size() - 1u) + R"(,"stream":true})"));
		CHECK(sc.error.empty() && sc.terminal == "response.incomplete", "a cut-off stream ends with response.incomplete: " + sc.error);

		/* A repeated long prompt is served from the prefix cache: cached_tokens. */
		const std::string cached = R"({"model":"m","max_output_tokens":16,"temperature":0,"input":"hello","instructions":")" + std::string(160u, 'x') + R"("})";
		const JsonValue first    = parse_resp_json(post_path(s.port, "/v1/responses", cached));
		const JsonValue second   = parse_resp_json(post_path(s.port, "/v1/responses", cached));
		const JsonValue *u1 = first.find("usage"), *u2 = second.find("usage");
		CHECK(u1 && u2 && json_int_or(u1->find("input_tokens")) == json_int_or(u2->find("input_tokens")) &&
			      json_int_or(u2->find("input_tokens_details")->find("cached_tokens")) > 0 &&
			      json_int_or(u2->find("input_tokens_details")->find("cached_tokens")) <= json_int_or(u2->find("input_tokens")),
		      "cached_tokens on a repeated prompt: " + json_stringify(*u1) + " then " + json_stringify(*u2));
	}
	std::printf("[PASS] serve_responses_scripted (reasoning, text, effort none, incomplete, usage, stream == non-stream)\n");
}

void test_serve_responses_scripted_tools(const fs::path &tmp_root)
{
	const std::string head = std::string(R"({"model":"gpt-test","max_output_tokens":64,"temperature":0,"input":"Weather in Paris?","tools":)") + kResponsesTools;
	/* 1. text, then a call that arrives whole in one token */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_tool_r", "scripted-tool-r", {"o", "k", kCallParis}, {kCallParis}), "tool scripted server");
		const uint64_t before = metric_u64(s.port, "cinder_serve_tool_calls_total");
		const std::string r   = post_path(s.port, "/v1/responses", head + "}");
		const JsonValue j     = parse_resp_json(r);
		const JsonValue *o    = j.is_object() ? j.find("output") : nullptr;
		CHECK(r.find("200 OK") != std::string::npos && o && o->as_array().size() == 2u &&
			      json_stringify(*o->as_array()[0].find("content")) == R"([{"annotations":[],"logprobs":[],"text":"ok","type":"output_text"}])" &&
			      function_call_item_ok(o->as_array()[1], "get_weather") && o->as_array()[1].find("arguments")->as_string() == R"({"city":"Paris"})" &&
			      json_str_is(j.find("status"), "completed"),
		      "message, then function_call: " + http_body(r));
		check_responses_stream_matches(s.port, head + "}", "text + function call");
		const ResponsesStream st = read_responses_stream(post_path(s.port, "/v1/responses", head + R"(,"stream":true})"));
		const std::vector<std::string> want = {
			"response.created", "response.in_progress", "response.output_item.added", "response.content_part.added",
			"response.output_text.delta", "response.output_text.delta", "response.output_text.done", "response.content_part.done",
			"response.output_item.done", "response.output_item.added", "response.function_call_arguments.delta",
			"response.function_call_arguments.done", "response.output_item.done", "response.completed"};
		CHECK(st.error.empty() && st.events == want, "streamed event sequence: " + st.error);
		CHECK(metric_u64(s.port, "cinder_serve_tool_calls_total") == before + 4u, "tool call counter (4 responses, 1 call each)");

		/* tool_choice none / no tools: the call text is plain output. */
		const std::string none_body = std::string(R"({"model":"m","max_output_tokens":64,"temperature":0,"tool_choice":"none","input":"x","tools":)") +
					      kResponsesTools + "}";
		const JsonValue nj  = parse_resp_json(post_path(s.port, "/v1/responses", none_body));
		const JsonValue *no = nj.is_object() ? nj.find("output") : nullptr;
		CHECK(no && no->as_array().size() == 1u && json_str_is(no->as_array()[0].find("type"), "message") &&
			      no->as_array()[0].find("content")->as_array()[0].find("text")->as_string() == std::string("ok") + kCallParis,
		      "tool_choice none: " + json_stringify(nj));
		const JsonValue nt = parse_resp_json(post_path(s.port, "/v1/responses", R"({"model":"m","max_output_tokens":64,"temperature":0,"input":"x"})"));
		CHECK(nt.is_object() && nt.find("output")->as_array().size() == 1u && json_str_is(nt.find("output")->as_array()[0].find("type"), "message"),
		      "no tools: the call text stays text");
	}
	/* 2. reasoning, text and a call split over several tokens */
	{
		ScriptedServer s;
		const std::vector<std::string> extras = {"\n{\"name\": \"", "\", \"arguments\": {\"city\": \"", "\"}}\n"};
		CHECK(start_scripted_server(s, tmp_root / "script_split_r", "scripted-split-r",
					    {"<think>", "t", "</think>", "o", "k", "<tool_call>", extras[0], "get_weather", extras[1], "Paris", extras[2], "</tool_call>"},
					    extras),
		      "split-call scripted server");
		const std::string body = head + "}";
		const JsonValue j      = parse_resp_json(post_path(s.port, "/v1/responses", body));
		const JsonValue *o     = j.is_object() ? j.find("output") : nullptr;
		CHECK(o && o->as_array().size() == 3u && json_str_is(o->as_array()[0].find("type"), "reasoning") &&
			      json_str_is(o->as_array()[1].find("type"), "message") && function_call_item_ok(o->as_array()[2], "get_weather") &&
			      o->as_array()[2].find("arguments")->as_string() == R"({"city":"Paris"})",
		      "reasoning, message, function_call in order: " + json_stringify(j));
		check_responses_stream_matches(s.port, body, "reasoning + text + split function call");
	}
	/* 3. two calls in one turn; parallel_tool_calls false keeps the first */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_two_r", "scripted-two-r", {kCallParis, kCallTime}, {kCallParis, kCallTime}), "two-call scripted server");
		const JsonValue both = parse_resp_json(post_path(s.port, "/v1/responses", head + "}"));
		const JsonValue *o   = both.is_object() ? both.find("output") : nullptr;
		CHECK(o && o->as_array().size() == 2u && function_call_item_ok(o->as_array()[0], "get_weather") &&
			      function_call_item_ok(o->as_array()[1], "get_time") &&
			      o->as_array()[0].find("call_id")->as_string() != o->as_array()[1].find("call_id")->as_string(),
		      "two function_call items with distinct call ids: " + json_stringify(both));
		const std::string one_body = head + R"(,"parallel_tool_calls":false})";
		const JsonValue one        = parse_resp_json(post_path(s.port, "/v1/responses", one_body));
		CHECK(one.is_object() && one.find("output")->as_array().size() == 1u && function_call_item_ok(one.find("output")->as_array()[0], "get_weather"),
		      "parallel_tool_calls false keeps one call: " + json_stringify(one));
		check_responses_stream_matches(s.port, one_body, "parallel_tool_calls false");
	}
	std::printf("[PASS] serve_responses_scripted_tools (message + function_call, split calls, parallel, tool_choice none)\n");
}

void test_serve_responses_grammar(const fs::path &q3_dir, const fs::path &q35_dir)
{
	const std::string tools = std::string(R"("tools":)") + kResponsesTools;
	auto request = [&](const std::string &choice, const std::string &input, const std::string &extra = "") {
		return std::string(R"({"model":"gpt-test","max_output_tokens":160,"temperature":0,"reasoning":{"effort":"none"},)") + tools +
		       R"(,"tool_choice":)" + choice + R"(,"input":)" + input + extra + "}";
	};
	const std::string weather_q = R"("Weather in Paris?")";
	{
		CinderServer srv;
		std::string  err;
		CHECK(srv.start(constrained_server_opts(q3_dir, "q3-responses"), &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
		const uint16_t port = srv.bound_port();

		/* tool_choice required / a named function force a schema-valid call (Hermes format), streamed or not. */
		const std::string required = request(R"("required")", weather_q, R"(,"parallel_tool_calls":false)");
		const JsonValue j          = parse_resp_json(post_path(port, "/v1/responses", required));
		const JsonValue *o         = j.is_object() ? j.find("output") : nullptr;
		CHECK(o && o->as_array().size() == 1u && function_call_item_ok(o->as_array()[0]) && json_str_is(j.find("status"), "completed"),
		      "tool_choice required: " + json_stringify(j));
		check_responses_stream_matches(port, required, "tool_choice required");
		const std::string named = request(R"({"type":"function","name":"get_time"})", weather_q, R"(,"parallel_tool_calls":false)");
		const JsonValue nj      = parse_resp_json(post_path(port, "/v1/responses", named));
		CHECK(nj.is_object() && nj.find("output")->as_array().size() == 1u && function_call_item_ok(nj.find("output")->as_array()[0], "get_time"),
		      "tool_choice function: " + json_stringify(nj));
		check_responses_stream_matches(port, named, "tool_choice function");
		/* Parallel calls allowed: every completed call is valid. */
		const JsonValue pj  = parse_resp_json(post_path(port, "/v1/responses", request(R"("required")", weather_q)));
		const JsonValue *pc = pj.is_object() ? pj.find("output") : nullptr;
		bool all_ok = pc && !pc->as_array().empty();
		for (size_t i = 0u; pc && i < pc->as_array().size(); i++)
			all_ok = all_ok && function_call_item_ok(pc->as_array()[i]);
		CHECK(all_ok, "parallel forced calls: " + json_stringify(pj));

		/* A multi-turn conversation of items renders exactly like its OpenAI chat equivalent: same prompt tokens. */
		const std::string history = R"([{"role":"user","content":"Weather in Rome?"},)"
					    R"({"type":"message","role":"assistant","content":[{"type":"output_text","text":"Checking."}]},)"
					    R"({"type":"function_call","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Rome\"}"},)"
					    R"({"type":"function_call_output","call_id":"call_1","output":"{\"temp\":21}"}])";
		const std::string mt = request(R"("required")", history, R"(,"instructions":"Be brief.","parallel_tool_calls":false)");
		const std::string mr = post_path(port, "/v1/responses", mt);
		const JsonValue mj   = parse_resp_json(mr);
		CHECK(mr.find("200 OK") != std::string::npos && mj.find("output")->as_array().size() == 1u && function_call_item_ok(mj.find("output")->as_array()[0]),
		      "multi-turn function_call_output conversation: " + http_body(mr));
		const std::string chat_body =
			std::string(R"({"model":"m","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Weather in Rome?"},)"
				    R"({"role":"assistant","content":"Checking.","tool_calls":[{"id":"call_1","type":"function","function":)"
				    R"({"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"{\"temp\":21}"}],)"
				    R"("temperature":0,"max_tokens":160,"parallel_tool_calls":false,"tool_choice":"required","tools":)") +
			kTestTools + R"(,"chat_template_kwargs":{"enable_thinking":false}})";
		const JsonValue cj = parse_resp_json(post_chat(port, chat_body));
		CHECK(mj.find("usage") && cj.find("usage") &&
			      json_int_or(mj.find("usage")->find("input_tokens")) == json_int_or(cj.find("usage")->find("prompt_tokens")),
		      "item conversation prompt == OpenAI chat prompt: " + json_stringify(mj) + " vs " + json_stringify(cj));
		/* The input a client echoes back from an earlier response (reasoning item included) is accepted. */
		const std::string echoed = R"([{"role":"user","content":"Weather in Rome?"},)"
					   R"({"id":"rs_1","type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"Use the tool."}],"status":"completed"},)"
					   R"({"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Rome\"}"},)"
					   R"({"type":"function_call_output","call_id":"call_1","output":"21 C"}])";
		const JsonValue ej = parse_resp_json(post_path(port, "/v1/responses", request(R"("required")", echoed, R"(,"parallel_tool_calls":false)")));
		CHECK(ej.is_object() && ej.find("output") && function_call_item_ok(ej.find("output")->as_array()[0]), "echoed response items as input: " + json_stringify(ej));

		/* text.format json_schema / json_object: grammar-constrained output text. */
		const std::string no_think = R"("reasoning":{"effort":"none"})";
		auto schema_req = [&](const std::string &extra) {
			return std::string(R"({"model":"gpt-test","max_output_tokens":512,"temperature":0,)") + no_think +
			       R"(,"input":"Pick a color.","text":{"format":{"type":"json_schema","name":"pick","strict":true,"schema":)" + kTestSchema + "}}" + extra + "}";
		};
		const std::string sr = post_path(port, "/v1/responses", schema_req(""));
		const JsonValue sj   = parse_resp_json(sr);
		const JsonValue *so  = sj.is_object() ? sj.find("output") : nullptr;
		CHECK(sr.find("200 OK") != std::string::npos && so && so->as_array().size() == 1u && json_str_is(sj.find("status"), "completed") &&
			      json_str_is(so->as_array()[0].find("type"), "message") &&
			      schema_output_ok(so->as_array()[0].find("content")->as_array()[0].find("text")->as_string()),
		      "json_schema output satisfies the schema: " + http_body(sr));
		check_responses_stream_matches(port, schema_req(""), "json_schema");
		const std::string objr = post_path(port, "/v1/responses", R"({"model":"m","max_output_tokens":24,"temperature":0,)" + no_think +
								      R"(,"input":"x","text":{"format":{"type":"json_object"}}})");
		const JsonValue oj     = parse_resp_json(objr);
		const JsonValue *oo    = oj.is_object() ? oj.find("output") : nullptr;
		const std::string otext = (oo && !oo->as_array().empty() && oo->as_array()[0].find("content"))
						  ? oo->as_array()[0].find("content")->as_array()[0].find("text")->as_string()
						  : std::string();
		const size_t first = otext.find_first_not_of(" \t\r\n");
		CHECK(first != std::string::npos && otext[first] == '{', "json_object output starts an object: " + http_body(objr));

		/* HTTP errors keep the OpenAI envelope. */
		struct Err {
			const char *name;
			std::string body;
			const char *needle;
		};
		const std::vector<Err> errs = {
			{"malformed JSON", "{not json", ""},
			{"missing input", R"({"model":"m"})", "input"},
			{"hosted tool", R"({"model":"m","input":"x","tools":[{"type":"web_search"}]})", "web_search"},
			{"previous_response_id is a number", R"({"model":"m","input":"x","previous_response_id":123})", "previous_response_id"},
			{"image part", R"({"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"http://x/y.png"}]}]})", "input_image"},
			{"unknown function in tool_choice", request(R"({"type":"function","name":"nope"})", weather_q), "nope"},
			{"unsupported parameter schema",
			 R"({"model":"m","input":"x","tool_choice":"required","tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"a":{"type":"array","uniqueItems":true}}}}]})",
			 "uniqueItems"},
			{"prompt beyond the context", R"({"model":"m","input":")" + std::string(5000u, 'x') + R"("})", "too long"},
			{"json_schema without a name", R"({"model":"m","input":"x","text":{"format":{"type":"json_schema","schema":{"type":"object"}}}})",
			 "text.format.name"},
			{"json_schema with a bad name", R"({"model":"m","input":"x","text":{"format":{"type":"json_schema","name":"my schema","schema":{"type":"object"}}}})",
			 "text.format.name"},
		};
		for (const Err &e : errs) {
			const std::string r = post_path(port, "/v1/responses", e.body);
			const JsonValue ej2 = parse_resp_json(r);
			const JsonValue *ee = ej2.is_object() ? ej2.find("error") : nullptr;
			const JsonValue *em = ee ? ee->find("message") : nullptr;
			CHECK(r.rfind("HTTP/1.1 400 ", 0u) == 0u && ee && json_str_is(ee->find("type"), "invalid_request_error") && em && em->is_string() &&
				      em->as_string().find(e.needle) != std::string::npos,
			      std::string(e.name) + ": " + r.substr(0u, 400u));
		}
		const std::string get = http_request(port, "GET /v1/responses HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(get.rfind("HTTP/1.1 405 ", 0u) == 0u, "GET /v1/responses is a 405");
		srv.stop();
	}
	/* Qwen XML family: a forced call is parsed into typed arguments. */
	{
		CinderServer srv;
		std::string  err;
		CHECK(srv.start(constrained_server_opts(q35_dir, "q35-responses"), &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
		const std::string required = request(R"("required")", R"("Time?")", R"(,"parallel_tool_calls":false)");
		const JsonValue j          = parse_resp_json(post_path(srv.bound_port(), "/v1/responses", required));
		CHECK(j.is_object() && j.find("output")->as_array().size() == 1u && function_call_item_ok(j.find("output")->as_array()[0]),
		      "qwen xml tool_choice required: " + json_stringify(j));
		check_responses_stream_matches(srv.bound_port(), required, "qwen xml tool_choice required");
		srv.stop();
	}
	std::printf("[PASS] serve_responses_grammar (tool_choice required/function, parallel, multi-turn == chat prompt, text.format, Qwen XML, 400s)\n");
}

/* ---- Adapter robustness: UTF-8 on the wire, request limits, backpressure and disconnects ---- */

/* An OpenAI error envelope: the HTTP status, error.type and a message containing needle. */
bool openai_error_ok(const std::string &resp, int status, const char *type, const char *needle)
{
	if (resp.rfind("HTTP/1.1 " + std::to_string(status) + " ", 0u) != 0u)
		return false;
	const JsonValue j = parse_resp_json(resp);
	const JsonValue *e = j.is_object() ? j.find("error") : nullptr;
	if (!e || !e->is_object())
		return false;
	const JsonValue *msg = e->find("message");
	return json_str_is(e->find("type"), type) && msg && msg->is_string() && msg->as_string().find(needle) != std::string::npos;
}

std::string raw_post(const char *path, const std::string &body)
{
	return std::string("POST ") + path + " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
	       std::to_string(body.size()) + "\r\n\r\n" + body;
}

/* Connects to the loopback port and sends raw; the open socket, or -1. */
int connect_and_send(uint16_t port, const std::string &raw)
{
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return -1;
	struct sockaddr_in sa{};
	sa.sin_family = AF_INET;
	sa.sin_port   = htons(port);
	inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return -1;
	}
	(void)::send(fd, raw.data(), raw.size(), 0);
	return fd;
}

bool wait_until_idle(uint16_t port, int timeout_ms)
{
	for (int waited = 0; waited < timeout_ms; waited += 10) {
		if (metric_u64(port, "cinder_serve_active_requests") == 0u && metric_u64(port, "cinder_serve_queued_requests") == 0u)
			return true;
		usleep(10000);
	}
	return false;
}

void test_serve_adapters_utf8(const fs::path &tmp_root)
{
	/* "é" arrives as two byte tokens, then a byte that is not UTF-8 at all, then "!". */
	const std::string lead = "\xC3", cont = "\xA9", bad = "\xFF";
	ScriptedServer s;
	CHECK(start_scripted_server(s, tmp_root / "script_utf8", "scripted-utf8", {lead, cont, bad, "!"}, {lead, cont, bad}),
	      "utf8 scripted server");
	const std::string want = std::string("\xC3\xA9") + "\xEF\xBF\xBD" + "!";

	const std::string amsg = R"({"model":"m","max_tokens":16,"temperature":0,"messages":[{"role":"user","content":"hello"}]})";
	const std::string r    = post_messages(s.port, amsg);
	const JsonValue j      = parse_resp_json(r);
	const JsonValue *c     = j.is_object() ? j.find("content") : nullptr;
	CHECK(is_valid_utf8(http_body(r)) && c && c->as_array().size() == 1u && json_str_is(c->as_array()[0].find("text"), want.c_str()),
	      "Anthropic text is whole UTF-8, the stray byte is U+FFFD: " + http_body(r));
	const AnthropicStream as = read_anthropic_stream(post_messages(s.port, amsg.substr(0u, amsg.size() - 1u) + R"(,"stream":true})"));
	bool whole = as.error.empty();
	for (const JsonValue &f : as.frames) {
		const JsonValue *d = f.find("delta");
		const JsonValue *t = d ? d->find("text") : nullptr;
		whole = whole && (!t || (t->is_string() && is_valid_utf8(t->as_string())));
	}
	CHECK(whole && as.content.as_array().size() == 1u && json_str_is(as.content.as_array()[0].find("text"), want.c_str()),
	      "every Anthropic text_delta is whole UTF-8: " + as.error + " " + json_stringify(as.content));

	const std::string rmsg = R"({"model":"m","max_output_tokens":16,"temperature":0,"reasoning":{"effort":"none"},"input":"hello"})";
	const std::string rr   = post_path(s.port, "/v1/responses", rmsg);
	const JsonValue rj     = parse_resp_json(rr);
	const JsonValue *ro    = rj.is_object() ? rj.find("output") : nullptr;
	CHECK(is_valid_utf8(http_body(rr)) && ro && ro->as_array().size() == 1u &&
		      json_str_is(ro->as_array()[0].find("content")->as_array()[0].find("text"), want.c_str()),
	      "Responses text is whole UTF-8, the stray byte is U+FFFD: " + http_body(rr));
	const ResponsesStream rs = read_responses_stream(post_path(s.port, "/v1/responses", rmsg.substr(0u, rmsg.size() - 1u) + R"(,"stream":true})"));
	bool rwhole = rs.error.empty();
	for (const JsonValue &f : rs.frames) {
		const JsonValue *d = f.find("delta");
		rwhole = rwhole && (!d || (d->is_string() && is_valid_utf8(d->as_string())));
	}
	CHECK(rwhole && rs.output.as_array().size() == 1u &&
		      json_str_is(rs.output.as_array()[0].find("content")->as_array()[0].find("text"), want.c_str()),
	      "every Responses output_text.delta is whole UTF-8: " + rs.error + " " + json_stringify(rs.output));
	std::printf("[PASS] serve_adapters_utf8 (split characters stay whole in deltas, invalid bytes become U+FFFD, both protocols)\n");
}

void test_serve_adapters_limits(const fs::path &q35_dir)
{
	ServerOptions so = constrained_server_opts(q35_dir, "q35-limits");
	so.engine.context_len        = 128u;
	so.engine.kv_pool_tokens     = 32u; /* 2 blocks */
	so.engine.prefix_cache_slots = 0u;
	CinderServer srv;
	std::string  err;
	CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = srv.bound_port();
	const std::string longer(60u, 'a'); /* over the 32-token pool, under the 128-token context */
	const std::string beyond(200u, 'a'); /* over the context */
	for (const std::string &text : {longer, beyond}) {
		const char *needle = text.size() == longer.size() ? "kv-pool-tokens" : "context_len";
		const std::string ra = post_messages(port, R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":")" + text + R"("}]})");
		CHECK(anthropic_error_ok(ra, 400, "invalid_request_error", needle), std::string("Anthropic prompt limit (") + needle + "): " + ra.substr(0u, 300u));
		const std::string rr = post_path(port, "/v1/responses", R"({"model":"m","max_output_tokens":4,"input":")" + text + R"("})");
		CHECK(openai_error_ok(rr, 400, "invalid_request_error", needle), std::string("Responses prompt limit (") + needle + "): " + rr.substr(0u, 300u));
	}
	const std::string ok = post_messages(port, R"({"model":"m","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"abc"}]})");
	const std::string ok2 = post_path(port, "/v1/responses", R"({"model":"m","max_output_tokens":4,"temperature":0,"input":"abc"})");
	CHECK(ok.rfind("HTTP/1.1 200 ", 0u) == 0u && ok2.rfind("HTTP/1.1 200 ", 0u) == 0u, "a small prompt still fits: " + http_body(ok) + http_body(ok2));
	srv.stop();
	std::printf("[PASS] serve_adapters_limits (prompt vs context_len and --kv-pool-tokens: 400 in each protocol's envelope)\n");
}

/*
 * A request that is turned away before its body is read (too large, bad framing) is answered in the error envelope
 * of the endpoint it was addressed to; the request line names the endpoint even when the headers never complete.
 */
void test_serve_adapters_http_framing(const fs::path &q35_dir)
{
	CinderServer srv;
	std::string  err;
	CHECK(srv.start(constrained_server_opts(q35_dir, "q35-framing"), &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = srv.bound_port();

	struct Framing {
		const char *what;
		int         status;
		std::string tail; /* the request after its first two lines */
		const char *anthropic_type;
		const char *message;
	};
	const std::string          pad(70000u, 'a'); /* more header bytes than the server reads (64 KiB) */
	const std::vector<Framing> cases = {
		{"Content-Length over the body limit", 413, "Content-Length: 99999999\r\n\r\n",
	         "request_too_large", "Payload Too Large"},
		{"headers over the limit", 413, "X-Pad: " + pad + "\r\n\r\n", "request_too_large",
	         "Payload Too Large"},
		{"chunk over the body limit", 413, "Transfer-Encoding: chunked\r\n\r\n5000000\r\n",
	         "request_too_large", "Payload Too Large"},
		{"duplicate Content-Length", 400,
	         "Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}", "invalid_request_error",
	         "Bad Request"},
		{"Content-Length with chunked", 400,
	         "Content-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
	         "invalid_request_error", "Bad Request"},
		{"header without a colon", 400, "Malformed\r\n\r\n", "invalid_request_error",
	         "Bad Request"},
		{"bad chunk size", 400, "Transfer-Encoding: chunked\r\n\r\nzz\r\n",
	         "invalid_request_error", "Bad Request"},
	};
	for (const char *path : {"/v1/messages", "/v1/responses", "/v1/chat/completions"}) {
		const bool anthropic = std::strcmp(path, "/v1/messages") == 0;
		for (const Framing &f : cases) {
			const std::string r = http_request(port, std::string("POST ") + path + " HTTP/1.1\r\nHost: localhost\r\n" + f.tail);
			CHECK(anthropic ? anthropic_error_ok(r, f.status, f.anthropic_type, f.message)
					: openai_error_ok(r, f.status, "invalid_request_error", f.message),
			      std::string(path) + ", " + f.what + ": " + r.substr(0u, 300u));
		}
	}
	/* The endpoint is found even in a request line whose target runs past the header limit. */
	const std::string endless = http_request(port, "POST /v1/messages?" + pad + " HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(anthropic_error_ok(endless, 413, "request_too_large", "Payload Too Large"),
	      "Anthropic envelope for an endless request line: " + endless.substr(0u, 300u));
	/* The server carries on. */
	const std::string ok = post_messages(port, R"({"model":"m","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"abc"}]})");
	CHECK(ok.rfind("HTTP/1.1 200 ", 0u) == 0u, "a valid request is still served: " + ok.substr(0u, 200u));
	srv.stop();
	std::printf("[PASS] serve_adapters_http_framing (413 and framing 400s in the addressed endpoint's error envelope)\n");
}

void test_serve_adapters_backpressure_and_disconnect(const fs::path &q3_dir)
{
	ServerOptions so = constrained_server_opts(q3_dir, "q3-bp");
	so.max_queue                 = 1u;
	so.engine.max_batch_size     = 1u;
	so.engine.prefix_cache_slots = 0u;
	CinderServer srv;
	std::string  err;
	CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = srv.bound_port();

	/* A forced call whose free-text argument never closes within 1500 tokens: the engine stays busy for a while. */
	constexpr int kLong = 1500;
	auto long_body = [&](bool anthropic, bool stream) {
		const std::string tail = std::string(stream ? R"(,"stream":true})" : "}");
		if (anthropic)
			return std::string(R"({"model":"m","max_tokens":)") + std::to_string(kLong) +
			       R"(,"temperature":0,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"x"}],)"
			       R"("tools":[{"name":"echo","input_schema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}])" + tail;
		return std::string(R"({"model":"m","max_output_tokens":)") + std::to_string(kLong) +
		       R"(,"temperature":0,"reasoning":{"effort":"none"},"tool_choice":"required","input":"x",)"
		       R"("tools":[{"type":"function","name":"echo","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}])" + tail;
	};
	for (bool anthropic : {true, false}) {
		const char *path = anthropic ? "/v1/messages" : "/v1/responses";
		const std::string what = anthropic ? "Anthropic" : "Responses";

		/* A burst beyond slot + queue is turned away with the protocol's own 503 envelope. */
		constexpr size_t kN = 6u;
		std::vector<std::string> resps(kN);
		std::vector<std::thread> ths;
		for (size_t i = 0u; i < kN; i++)
			ths.emplace_back([&, i]() { resps[i] = post_path(port, path, long_body(anthropic, false)); });
		for (auto &t : ths)
			t.join();
		size_t served = 0u, rejected = 0u;
		for (const std::string &r : resps) {
			if (r.rfind("HTTP/1.1 503 ", 0u) == 0u) {
				CHECK(anthropic ? anthropic_error_ok(r, 503, "overloaded_error", "queue full")
						: openai_error_ok(r, 503, "service_unavailable", "queue full"),
				      what + " 503 envelope: " + r.substr(0u, 300u));
				rejected++;
				continue;
			}
			const JsonValue j  = parse_resp_json(r);
			const JsonValue *u = j.is_object() ? j.find("usage") : nullptr;
			const bool cut = anthropic ? json_str_is(j.find("stop_reason"), "max_tokens") : json_str_is(j.find("status"), "incomplete");
			CHECK(r.rfind("HTTP/1.1 200 ", 0u) == 0u && cut && u && json_int_or(u->find("output_tokens")) == kLong,
			      what + " admitted request runs to its token limit: " + r.substr(0u, 400u));
			served++;
		}
		CHECK(served >= 1u && rejected >= 1u && served + rejected == kN,
		      what + ": served " + std::to_string(served) + ", rejected " + std::to_string(rejected));
		CHECK(wait_until_idle(port, 15000), what + ": idle after the burst");

		/* A client that hangs up mid-generation cancels its request; the engine does not run it to the limit. */
		const uint64_t before = metric_u64(port, "cinder_serve_output_tokens_total");
		const int fd = connect_and_send(port, raw_post(path, long_body(anthropic, /*stream=*/true)));
		CHECK(fd >= 0, what + ": connect");
		for (int waited = 0; waited < 400 && metric_u64(port, "cinder_serve_active_requests") == 0u; waited++)
			usleep(5000);
		CHECK(metric_u64(port, "cinder_serve_active_requests") > 0u, what + ": the streamed request is admitted");
		usleep(100000);
		::close(fd);
		CHECK(wait_until_idle(port, 15000), what + ": the engine is idle again after the client left");
		const uint64_t generated = metric_u64(port, "cinder_serve_output_tokens_total") - before;
		CHECK(generated < static_cast<uint64_t>(kLong), what + ": the cancelled request generated " + std::to_string(generated) +
									" of " + std::to_string(kLong) + " tokens");
		/* The server is still healthy. */
		const std::string after = post_path(port, path, anthropic ? R"({"model":"m","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"x"}]})"
									 : R"({"model":"m","max_output_tokens":4,"temperature":0,"input":"x"})");
		CHECK(after.rfind("HTTP/1.1 200 ", 0u) == 0u, what + ": serves requests after a disconnect: " + after.substr(0u, 200u));
	}
	srv.stop();
	std::printf("[PASS] serve_adapters_backpressure_and_disconnect (503 envelopes, cancelled on hang-up, healthy afterwards)\n");
}

void test_serve_chat_template_and_tool_parser(const fs::path &tmp_dir, const fs::path &q3_json_dir)
{
	/* 1. Invalid --tool-call-parser rejected on start(). */
	{
		ServerOptions bad = constrained_server_opts(q3_json_dir, "bad-parser");
		bad.tool_call_parser = "does_not_exist";
		CinderServer srv;
		std::string  err;
		CHECK(srv.start(bad, &err) == -EINVAL, "invalid tool_call_parser returns -EINVAL");
	}

	/* 2. Missing --chat-template-file fails engine initialization cleanly. */
	{
		ServerOptions missing = constrained_server_opts(q3_json_dir, "missing-tpl");
		missing.engine.chat_template_file = (tmp_dir / "no_such_template.jinja").string();
		CinderServer srv;
		std::string  err;
		CHECK(srv.start(missing, &err) == 0, err.c_str());
		CHECK(srv.wait_ready(15000u, &err) != 0, "missing chat_template_file must fail wait_ready");
		srv.stop();
	}

	/* 3. Syntax-invalid --chat-template-file fails engine initialization cleanly. */
	{
		const fs::path bad_tpl = tmp_dir / "bad_syntax.jinja";
		{
			std::ofstream os(bad_tpl, std::ios::binary);
			os << "{% if unclosed %}hello";
		}
		ServerOptions bad = constrained_server_opts(q3_json_dir, "bad-tpl");
		bad.engine.chat_template_file = bad_tpl.string();
		CinderServer srv;
		std::string  err;
		CHECK(srv.start(bad, &err) == 0, err.c_str());
		CHECK(srv.wait_ready(15000u, &err) != 0, "invalid Jinja syntax in chat_template_file must fail wait_ready");
		srv.stop();
	}

	/* 4. Default status fields reflect resolved template source and auto-detected parser. */
	{
		ServerOptions def = constrained_server_opts(q3_json_dir, "def-tpl");
		CinderServer  srv;
		std::string   err;
		CHECK(srv.start(def, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t port = srv.bound_port();
		const std::string st_resp = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(st_resp.find("200 OK") != std::string::npos, "GET /v1/status ok: " + st_resp);
		JsonValue sj = parse_resp_json(st_resp);
		const JsonValue *data = sj.find("data");
		CHECK(data && data->is_array() && !data->as_array().empty(), "/v1/status data array");
		const JsonValue *cobj = data->as_array()[0].find("cinder");
		CHECK(cobj && cobj->is_object(), "/v1/status cinder object");
		const JsonValue *src = cobj->find("chat_template_source");
		const JsonValue *par = cobj->find("tool_call_parser");
		CHECK(src && src->is_string() && src->as_string() == "builtin",
		      "default chat_template_source is builtin: " + http_body(st_resp));
		CHECK(par && par->is_string() && par->as_string() == "hermes",
		      "default qwen3 tool_call_parser is hermes: " + http_body(st_resp));
		srv.stop();
	}

	/* 5. Custom --chat-template-file + chat_template_kwargs + --tool-call-parser glm_xml. */
	{
		const fs::path tpl_path = tmp_dir / "custom_chat.jinja";
		{
			std::ofstream os(tpl_path, std::ios::binary);
			os << "{%- if custom_tag is defined and custom_tag == 'reject' -%}"
			   << "{{ raise_exception('rejected by custom template') }}"
			   << "{%- endif -%}"
			   << "{%- if enable_thinking is defined and enable_thinking is false -%}NO_THINK_MARKER\n{%- endif -%}"
			   << "{%- for m in messages -%}"
			   << "{{ m.role }}:"
			   << "{%- if custom_tag is defined -%}({{ custom_tag }}){%- endif -%}"
			   << "{{ m.content }}\n"
			   << "{%- endfor -%}"
			   << "{%- if add_generation_prompt -%}assistant:{%- endif -%}";
		}
		ServerOptions so = constrained_server_opts(q3_json_dir, "custom-glm");
		so.engine.chat_template_file = tpl_path.string();
		so.tool_call_parser          = "glm_xml";
		so.default_enable_thinking   = false;
		CinderServer srv;
		std::string  err;
		CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t port = srv.bound_port();

		/* /v1/status reports chat_template_source == "file" and tool_call_parser == "glm-xml". */
		{
			const std::string st_resp = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
			JsonValue         sj      = parse_resp_json(st_resp);
			const JsonValue  *cobj    = sj.find("data")->as_array()[0].find("cinder");
			CHECK(cobj->find("chat_template_source")->as_string() == "file",
			      "file chat_template_source: " + http_body(st_resp));
			CHECK(cobj->find("tool_call_parser")->as_string() == "glm-xml",
			      "overridden tool_call_parser is glm-xml: " + http_body(st_resp));
		}

		/* chat_template_kwargs forwards custom_tag and increases prompt_tokens. */
		int64_t base_ptok = 0;
		int64_t tag_ptok  = 0;
		{
			const std::string body =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":1})";
			const std::string resp = post_chat(port, body);
			CHECK(resp.find("200 OK") != std::string::npos, "base custom template request: " + http_body(resp));
			JsonValue j = parse_resp_json(resp);
			base_ptok   = j.find("usage")->find("prompt_tokens")->as_int(0);
		}
		{
			const std::string body =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":{"custom_tag":"extra_kwargs_payload_value","enable_thinking":false},)"
				R"("temperature":0,"max_tokens":1})";
			const std::string resp = post_chat(port, body);
			CHECK(resp.find("200 OK") != std::string::npos, "kwargs custom template request: " + http_body(resp));
			JsonValue j = parse_resp_json(resp);
			tag_ptok    = j.find("usage")->find("prompt_tokens")->as_int(0);
		}
		CHECK(tag_ptok > base_ptok,
		      "chat_template_kwargs expanded prompt_tokens (" + std::to_string(tag_ptok) + " > " +
			      std::to_string(base_ptok) + ")");

		/* raise_exception() in explicit template file returns HTTP 400 with message. */
		{
			const std::string body =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":{"custom_tag":"reject"},"max_tokens":1})";
			const std::string resp = post_chat(port, body);
			CHECK(resp.rfind("HTTP/1.1 400 ", 0u) == 0u &&
				      resp.find("rejected by custom template") != std::string::npos,
			      "raise_exception returns 400 with message: " + resp);
		}

		/* Non-object chat_template_kwargs rejected with HTTP 400. */
		{
			const std::string body =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":"invalid","max_tokens":1})";
			const std::string resp = post_chat(port, body);
			CHECK(resp.rfind("HTTP/1.1 400 ", 0u) == 0u &&
				      resp.find("chat_template_kwargs") != std::string::npos,
			      "non-object chat_template_kwargs returns 400: " + resp);
		}

		/* Non-boolean chat_template_kwargs.enable_thinking rejected with 400; null inherits server default. */
		{
			const std::string bad_str =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":{"enable_thinking":"false"},"max_tokens":1})";
			const std::string r1 = post_chat(port, bad_str);
			CHECK(r1.rfind("HTTP/1.1 400 ", 0u) == 0u &&
				      r1.find("enable_thinking") != std::string::npos,
			      "string enable_thinking returns 400: " + r1);

			const std::string bad_int =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":{"enable_thinking":0},"max_tokens":1})";
			const std::string r2 = post_chat(port, bad_int);
			CHECK(r2.rfind("HTTP/1.1 400 ", 0u) == 0u &&
				      r2.find("enable_thinking") != std::string::npos,
			      "integer enable_thinking returns 400: " + r2);

			const std::string null_et =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":{"enable_thinking":null},"temperature":0,"max_tokens":1})";
			const std::string r3 = post_chat(port, null_et);
			CHECK(r3.find("200 OK") != std::string::npos, "null enable_thinking succeeds: " + http_body(r3));
			JsonValue j3 = parse_resp_json(r3);
			CHECK(j3.find("usage")->find("prompt_tokens")->as_int(0) == base_ptok,
			      "null enable_thinking normalizes to default boolean false (same prompt_tokens as base)");
		}

		/* Forced tool calling works end-to-end under --tool-call-parser glm_xml. */
		{
			const std::string body =
				std::string(R"({"model":"custom-glm","messages":[{"role":"user","content":"Weather in Paris?"}],)") +
				R"("chat_template_kwargs":{"enable_thinking":false},"temperature":0,"max_tokens":96,)"
				R"("parallel_tool_calls":false,"tool_choice":"required","tools":)" +
				kTestTools + "}";
			const std::string resp = post_chat(port, body);
			CHECK(resp.find("200 OK") != std::string::npos, "glm_xml forced tool call: " + http_body(resp));
			JsonValue        j   = parse_resp_json(resp);
			const JsonValue *chp = first_choice(j);
			const JsonValue *msg = chp ? chp->find("message") : nullptr;
			const JsonValue *tcs = msg ? msg->find("tool_calls") : nullptr;
			CHECK(chp && chp->find("finish_reason")->as_string() == "tool_calls" &&
				      tcs && tcs->is_array() && tcs->as_array().size() == 1u &&
				      tool_call_ok(tcs->as_array()[0]),
			      "glm_xml override produces schema-valid tool_calls: " + http_body(resp));
		}

		srv.stop();
	}

	/* 5b. Embedded tokenizer_config.json chat_template reports chat_template_source == "embedded". */
	{
		const fs::path emb_dir = tmp_dir / "q3_embedded_tpl";
		fs::remove_all(emb_dir);
		fs::copy(q3_json_dir, emb_dir, fs::copy_options::recursive);
		{
			JsonValue cfg = JsonValue::make_object();
			if (fs::exists(emb_dir / "tokenizer_config.json")) {
				std::ifstream is(emb_dir / "tokenizer_config.json", std::ios::binary);
				std::string   cfg_s((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
				CHECK(json_parse(cfg_s, cfg) == 0 && cfg.is_object(), "parse copied tokenizer_config.json");
			}
			cfg["chat_template"] = "{%- for m in messages -%}{{ m.role }}:{{ m.content }}\n{%- endfor -%}";
			std::ofstream os(emb_dir / "tokenizer_config.json", std::ios::binary | std::ios::trunc);
			os << json_stringify(cfg);
		}
		ServerOptions so = constrained_server_opts(emb_dir, "emb-tpl");
		CinderServer  srv;
		std::string   err;
		CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
		const std::string st_resp = http_request(srv.bound_port(), "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		JsonValue         sj      = parse_resp_json(st_resp);
		const JsonValue  *cobj    = sj.find("data")->as_array()[0].find("cinder");
		CHECK(cobj->find("chat_template_source")->as_string() == "embedded",
		      "embedded chat_template reports chat_template_source == embedded: " + http_body(st_resp));
		srv.stop();
	}

	/* 6. --tool-call-parser none disables tool calling cleanly. */
	{
		ServerOptions so   = constrained_server_opts(q3_json_dir, "no-tools");
		so.tool_call_parser = "none";
		CinderServer srv;
		std::string  err;
		CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t    port = srv.bound_port();
		const std::string body =
			std::string(R"({"model":"no-tools","messages":[{"role":"user","content":"hi"}],)") +
			R"("max_tokens":8,"tools":)" + kTestTools + "}";
		const std::string resp = post_chat(port, body);
		CHECK(resp.rfind("HTTP/1.1 400 ", 0u) == 0u,
		      "--tool-call-parser none rejects active tools with 400: " + resp);
		srv.stop();
	}

	std::printf("[PASS] serve_chat_template_and_tool_parser\n");
}

/* ---- PR 2a: count_tokens, cache_control, samplers, thinking budgets, keep-alives, progress, utility endpoints ---- */

void test_anthropic_2a_translation()
{
	const std::string msgs = R"("messages":[{"role":"user","content":"hi"}])";
	AnthropicParseResult p;
	std::string err;

	/* count_tokens: max_tokens is optional, everything else is validated as on /v1/messages. */
	const JsonValue no_max = parse_resp_json("HTTP/1.1 200 OK\r\n\r\n" +
	                                         std::string(R"({"model":"m",)") + msgs + "}");
	CHECK(parse_anthropic_count_tokens_request(no_max, p, err) == 0 && p.max_tokens == 0u,
	      "count_tokens without max_tokens: " + err);
	CHECK(parse_anthropic_messages_request(no_max, p, err) != 0 &&
	              err.find("max_tokens") != std::string::npos,
	      "messages still requires max_tokens");
	const JsonValue with_max =
		parse_resp_json("HTTP/1.1 200 OK\r\n\r\n" +
	                        std::string(R"({"model":"m","max_tokens":9,)") + msgs + "}");
	CHECK(parse_anthropic_count_tokens_request(with_max, p, err) == 0 && p.max_tokens == 9u,
	      "count_tokens keeps a given max_tokens");
	for (const char *bad :
	     {R"({"model":"m","max_tokens":0,"messages":[{"role":"user","content":"hi"}]})",
	      R"({"model":"m","messages":[]})",
	      R"({"max_tokens":3,"messages":[{"role":"user","content":"hi"}]})",
	      R"({"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"name":"bad name","input_schema":{}}]})",
	      R"({"model":"m","messages":[{"role":"assistant","content":"hi"}]})"}) {
		const JsonValue b = parse_resp_json(std::string("HTTP/1.1 200 OK\r\n\r\n") + bad);
		CHECK(parse_anthropic_count_tokens_request(b, p, err) == -EINVAL && !err.empty(),
		      std::string("count_tokens rejects ") + bad);
	}

	/* cache_control: ephemeral (ttl 5m / 1h) on system blocks, content blocks and tools. */
	auto with = [&](const std::string &cc, const char *where) {
		const std::string c = R"("cache_control":)" + cc;
		std::string body;
		if (std::strcmp(where, "system") == 0)
			body = R"({"model":"m","max_tokens":4,"system":[{"type":"text","text":"s",)" +
			       c + R"(}],)" + msgs + "}";
		else if (std::strcmp(where, "text") == 0)
			body = R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":[{"type":"text","text":"x",)" +
			       c + "}]}]}";
		else if (std::strcmp(where, "tool") == 0)
			body = R"({"model":"m","max_tokens":4,)" + msgs +
			       R"(,"tools":[{"name":"t","input_schema":{"type":"object"},)" + c +
			       "}]}";
		else if (std::strcmp(where, "tool_use") == 0)
			body = R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"a"},{"role":"assistant","content":[)"
			       R"({"type":"tool_use","id":"t1","name":"t","input":{},)" +
			       c +
			       R"(}]},{"role":"user","content":[)"
			       R"({"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"r",)" +
			       c + "}]," + c + "}]}]}";
		else
			body = R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"a"},{"role":"assistant","content":[)"
			       R"({"type":"thinking","thinking":"t","signature":"",)" +
			       c +
			       R"(},{"type":"text","text":"b"}]},{"role":"user","content":"c"}]})";
		return parse_resp_json("HTTP/1.1 200 OK\r\n\r\n" + body);
	};
	for (const char *where : {"system", "text", "tool", "tool_use", "thinking"}) {
		for (const char *ok :
		     {R"({"type":"ephemeral"})", R"({"type":"ephemeral","ttl":"5m"})",
		      R"({"type":"ephemeral","ttl":"1h"})"}) {
			const JsonValue j = with(ok, where);
			CHECK(parse_anthropic_messages_request(j, p, err) == 0 &&
			              p.has_cache_control,
			      std::string("cache_control ") + ok + " on " + where + ": " + err);
			CHECK(parse_anthropic_count_tokens_request(j, p, err) == 0 &&
			              p.has_cache_control,
			      "count_tokens accepts cache_control");
		}
		for (const char *bad :
		     {R"({"type":"persistent"})", R"({"type":"ephemeral","ttl":"2h"})",
		      R"({"type":"ephemeral","ttl":5})", R"({"ttl":"5m"})", R"("ephemeral")",
		      R"([])"}) {
			const JsonValue j = with(bad, where);
			CHECK(parse_anthropic_messages_request(j, p, err) == -EINVAL &&
			              err.find("cache_control") != std::string::npos,
			      std::string("cache_control ") + bad + " on " + where +
			              " is rejected: " + err);
		}
	}
	{
		const JsonValue none = parse_resp_json(
			"HTTP/1.1 200 OK\r\n\r\n" + std::string(R"({"model":"m","max_tokens":4,)") +
			msgs + "}");
		CHECK(parse_anthropic_messages_request(none, p, err) == 0 && !p.has_cache_control,
		      "no cache_control: flag stays off");
		const JsonValue null_cc = with("null", "text");
		CHECK(parse_anthropic_messages_request(null_cc, p, err) == 0 &&
		              !p.has_cache_control,
		      "a null cache_control counts as absent");
	}

	/* thinking.budget_tokens, min_p, repeat_penalty. */
	auto req = [&](const std::string &extra) {
		return parse_resp_json("HTTP/1.1 200 OK\r\n\r\n" +
		                       std::string(R"({"model":"m","max_tokens":4,)") + msgs +
		                       extra + "}");
	};
	CHECK(parse_anthropic_messages_request(
		      req(R"(,"thinking":{"type":"enabled","budget_tokens":2048})"), p, err) == 0 &&
	              p.enable_thinking && p.thinking_budget_tokens == 2048,
	      "budget_tokens captured: " + err);
	CHECK(parse_anthropic_messages_request(req(R"(,"thinking":{"type":"enabled"})"), p, err) ==
	                      0 &&
	              p.thinking_budget_tokens == -1,
	      "no budget: unlimited");
	CHECK(parse_anthropic_messages_request(
		      req(R"(,"thinking":{"type":"disabled","budget_tokens":99})"), p, err) == 0 &&
	              !p.enable_thinking && p.thinking_budget_tokens == -1,
	      "a disabled thinking ignores its budget");
	CHECK(parse_anthropic_messages_request(
		      req(R"(,"thinking":{"type":"enabled","budget_tokens":-1})"), p, err) ==
	              -EINVAL,
	      "negative budget");
	CHECK(parse_anthropic_messages_request(req(R"(,"min_p":0.25,"repeat_penalty":1.5)"), p,
	                                       err) == 0 &&
	              p.min_p == 0.25f && p.repeat_penalty == 1.5f,
	      "min_p / repeat_penalty captured: " + err);
	CHECK(parse_anthropic_messages_request(req(""), p, err) == 0 && p.min_p < 0.0f &&
	              p.repeat_penalty < 0.0f,
	      "samplers default to the server's");
	for (const char *bad : {R"(,"min_p":2)", R"(,"min_p":"x")", R"(,"repeat_penalty":0)",
	                        R"(,"repeat_penalty":11)", R"(,"repeat_penalty":"x")"}) {
		CHECK(parse_anthropic_messages_request(req(bad), p, err) == -EINVAL,
		      std::string("rejects ") + bad);
	}
	std::printf("[PASS] anthropic_2a_translation (count_tokens, cache_control, thinking "
	            "budget, min_p, repeat_penalty)\n");
}

void test_responses_2a_translation()
{
	ResponsesParseResult p;
	std::string err;
	auto parse = [&](const std::string &extra) {
		const JsonValue j =
			parse_resp_json("HTTP/1.1 200 OK\r\n\r\n" +
		                        std::string(R"({"model":"m","input":"hi")") + extra + "}");
		return parse_openai_responses_request(j, p, err);
	};
	CHECK(parse("") == 0 && p.reasoning_effort.empty() && p.samplers.min_p < 0.0f &&
	              p.samplers.repeat_last_n == -2 &&
	              p.samplers.dry_allowed_length == UINT32_MAX &&
	              !p.samplers.has_dry_sequence_breakers,
	      "defaults: " + err);
	CHECK(parse(R"(,"reasoning":{"effort":"medium"})") == 0 && p.reasoning_effort == "medium" &&
	              p.enable_thinking == std::optional<bool>(true),
	      "the symbolic effort is preserved: " + err);
	CHECK(parse(R"(,"reasoning":{"effort":"none"})") == 0 && p.reasoning_effort == "none" &&
	              p.enable_thinking == std::optional<bool>(false),
	      "effort none");
	CHECK(parse(R"(,"min_p":0.1,"typical_p":0.9,"repeat_penalty":1.2,"repeat_last_n":32,"xtc_probability":0.5,"xtc_threshold":0.2,)"
	            R"("dry_multiplier":0.8,"dry_base":2,"dry_allowed_length":3,"dry_penalty_last_n":-1,"dry_sequence_breakers":["a","bc"])") ==
	                      0 &&
	              p.samplers.min_p == 0.1f && p.samplers.typical_p == 0.9f &&
	              p.samplers.repeat_penalty == 1.2f && p.samplers.repeat_last_n == 32 &&
	              p.samplers.xtc_probability == 0.5f && p.samplers.xtc_threshold == 0.2f &&
	              p.samplers.dry_multiplier == 0.8f && p.samplers.dry_base == 2.0f &&
	              p.samplers.dry_allowed_length == 3u && p.samplers.dry_penalty_last_n == -1 &&
	              p.samplers.has_dry_sequence_breakers &&
	              p.samplers.dry_sequence_breakers == std::vector<std::string>({"a", "bc"}),
	      "every sampler control is parsed: " + err);
	CHECK(parse(R"(,"min_p":null,"dry_sequence_breakers":null)") == 0 &&
	              p.samplers.min_p < 0.0f && !p.samplers.has_dry_sequence_breakers,
	      "nulls count as absent");
	CHECK(parse(R"(,"dry_sequence_breakers":[])") == 0 &&
	              p.samplers.has_dry_sequence_breakers &&
	              p.samplers.dry_sequence_breakers.empty(),
	      "an empty breaker list is explicit");
	struct Bad {
		const char *extra, *field;
	};
	for (const Bad &b :
	     {Bad{R"(,"min_p":"x")", "min_p"}, Bad{R"(,"typical_p":true)", "typical_p"},
	      Bad{R"(,"repeat_penalty":[])", "repeat_penalty"},
	      Bad{R"(,"repeat_last_n":1.5)", "repeat_last_n"},
	      Bad{R"(,"xtc_probability":{})", "xtc_probability"},
	      Bad{R"(,"dry_allowed_length":"2")", "dry_allowed_length"},
	      Bad{R"(,"dry_penalty_last_n":0.5)", "dry_penalty_last_n"},
	      Bad{R"(,"dry_sequence_breakers":"a")", "dry_sequence_breakers"},
	      Bad{R"(,"dry_sequence_breakers":[1])", "dry_sequence_breakers"}}) {
		CHECK(parse(b.extra) == -EINVAL && err.find(b.field) != std::string::npos,
		      std::string("rejects ") + b.extra + ": " + err);
	}
	std::printf("[PASS] responses_2a_translation (reasoning effort preserved, every sampler "
	            "control, type errors)\n");
}

/* A tiny Qwen3 scripted server: <think> a b c d e </think> h i. */
const std::vector<std::string> kThinkScript = {"<think>", "a",        "b", "c", "d",
                                               "e",       "</think>", "h", "i"};

std::string reasoning_of(const std::string &resp)
{
	const JsonValue j = parse_resp_json(resp);
	const JsonValue *ch = first_choice(j);
	const JsonValue *m = ch ? ch->find("message") : nullptr;
	const JsonValue *r = m ? m->find("reasoning_content") : nullptr;
	return (r && r->is_string()) ? r->as_string() : std::string("<none>");
}

void test_serve_thinking_budget_and_samplers(const fs::path &tmp_root)
{
	ScriptedServer s;
	ServerOptions so = constrained_server_opts(tmp_root / "script_budget", "scripted-budget");
	CHECK(create_scripted_qwen3_dir(tmp_root / "script_budget", kThinkScript, {}),
	      "scripted model");
	so.thinking_token_budget = 2; /* the server default: two reasoning tokens */
	std::string err;
	CHECK(s.srv.start(so, &err) == 0 && s.srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = s.srv.bound_port();
	auto chat = [&](const std::string &extra) {
		return post_chat(
			port,
			R"({"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":14,"temperature":0)" +
				extra + "}");
	};

	/* The three sources, by precedence: explicit budget > reasoning_effort > --thinking-token-budget. */
	CHECK(reasoning_of(chat("")) == "ab", "server default budget (2): " + http_body(chat("")));
	CHECK(reasoning_of(chat(R"(,"thinking_token_budget":4)")) == "abcd",
	      "thinking_token_budget overrides the server default");
	CHECK(reasoning_of(chat(R"(,"thinking_token_budget":1,"reasoning_effort":"high")")) == "a",
	      "explicit budget beats reasoning_effort");
	CHECK(reasoning_of(chat(R"(,"reasoning_effort":"high")")) == "abcde",
	      "reasoning_effort high (16384) beats the server default");
	CHECK(reasoning_of(chat(R"(,"thinking_token_budget":-1)")) == "ab",
	      "-1 means no explicit budget: the server default applies");
	CHECK(reasoning_of(chat(R"(,"thinking_token_budget":0)")).find("a") == std::string::npos,
	      "budget 0 closes the block at once");
	{
		/* effort none: thinking off, <think> forbidden, the output carries no reasoning and no <think>. */
		const std::string r = chat(R"(,"reasoning_effort":"none")");
		const JsonValue j = parse_resp_json(r);
		CHECK(r.find("200 OK") != std::string::npos &&
		              first_content(j).find("<think>") == std::string::npos &&
		              reasoning_of(r) == "<none>",
		      "reasoning_effort none forbids <think>: " + http_body(r));
	}
	/* Streaming obeys the same budget. */
	{
		const std::string raw = post_chat(
			port,
			R"({"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":14,)"
			R"("temperature":0,"stream":true,"thinking_token_budget":3})");
		std::string reasoning;
		for (const JsonValue &c : sse_data_chunks(dechunked_body(raw))) {
			const JsonValue *ch = first_choice(c);
			const JsonValue *d = ch ? ch->find("delta") : nullptr;
			const JsonValue *r = d ? d->find("reasoning_content") : nullptr;
			if (r && r->is_string())
				reasoning += r->as_string();
		}
		CHECK(reasoning == "abc", "streamed reasoning is capped too: " + reasoning);
	}
	/* Anthropic thinking.budget_tokens, OpenAI Responses reasoning.effort. */
	{
		const std::string head =
			R"({"model":"m","max_tokens":14,"temperature":0,"messages":[{"role":"user","content":"hello"}],"thinking":{"type":"enabled","budget_tokens":)";
		const JsonValue a = parse_resp_json(post_messages(port, head + "3}}"));
		const JsonValue *blk = a.is_object() ? a.find("content") : nullptr;
		CHECK(blk && blk->is_array() && !blk->as_array().empty() &&
		              json_str_is(blk->as_array()[0].find("type"), "thinking") &&
		              json_str_is(blk->as_array()[0].find("thinking"), "abc"),
		      "anthropic budget_tokens 3: " + json_stringify(a));
		const JsonValue b = parse_resp_json(post_messages(port, head + "5}}"));
		CHECK(json_str_is(b.find("content")->as_array()[0].find("thinking"), "abcde"),
		      "anthropic budget_tokens 5: " + json_stringify(b));
		const std::string rh =
			R"({"model":"m","max_output_tokens":14,"temperature":0,"input":"hello","reasoning":{"effort":")";
		const JsonValue lo =
			parse_resp_json(post_path(port, "/v1/responses", rh + R"(high"}})"));
		const JsonValue *o = lo.is_object() ? lo.find("output") : nullptr;
		CHECK(o && !o->as_array().empty() &&
		              o->as_array()[0].find("content")->as_array()[0].find("text") &&
		              json_str_is(
				      o->as_array()[0].find("content")->as_array()[0].find("text"),
				      "abcde"),
		      "responses effort high: " + json_stringify(lo));
		const JsonValue def = parse_resp_json(post_path(
			port, "/v1/responses",
			R"({"model":"m","max_output_tokens":14,"temperature":0,"input":"hello"})"));
		CHECK(json_str_is(
			      def.find("output")->as_array()[0].find("content")->as_array()[0].find(
				      "text"),
			      "ab"),
		      "responses default budget: " + json_stringify(def));
	}

	/* 400s for the new thinking and sampler fields, on every endpoint. */
	struct Case {
		const char *extra, *needle;
	};
	const std::vector<Case> cases = {
		{R"(,"reasoning_effort":"extreme")", "reasoning_effort"},
		{R"(,"reasoning_effort":3)", "reasoning_effort"},
		{R"(,"thinking_token_budget":-5)", "thinking_token_budget"},
		{R"(,"thinking_token_budget":"x")", "thinking_token_budget"},
		{R"(,"thinking_token_budget":1.5)", "thinking_token_budget"},
		{R"(,"min_p":1.5)", "min_p"},
		{R"(,"min_p":"x")", "min_p"},
		{R"(,"typical_p":0)", "typical_p"},
		{R"(,"typical_p":2)", "typical_p"},
		{R"(,"typical_p":-1)", "typical_p"},
		{R"(,"min_p":-1)", "min_p"},
		{R"(,"dry_base":0)", "dry_base"},
		{R"(,"xtc_threshold":-1)", "xtc_threshold"},
		{R"(,"repeat_penalty":0)", "repeat_penalty"},
		{R"(,"repeat_penalty":11)", "repeat_penalty"},
		{R"(,"repeat_last_n":5000)", "repeat_last_n"},
		{R"(,"repeat_last_n":-2)", "repeat_last_n"},
		{R"(,"xtc_probability":1.5)", "xtc_probability"},
		{R"(,"xtc_threshold":0.9)", "xtc_threshold"},
		{R"(,"dry_multiplier":-1)", "dry_multiplier"},
		{R"(,"dry_multiplier":11)", "dry_multiplier"},
		{R"(,"dry_base":0.5)", "dry_base"},
		{R"(,"dry_allowed_length":0)", "dry_allowed_length"},
		{R"(,"dry_allowed_length":2000)", "dry_allowed_length"},
		{R"(,"dry_penalty_last_n":9999)", "dry_penalty_last_n"},
		{R"(,"dry_sequence_breakers":"x")", "dry_sequence_breakers"},
		{R"(,"dry_sequence_breakers":[1])", "dry_sequence_breakers"},
		{R"(,"return_progress":"yes")", "return_progress"},
	};
	for (const Case &c : cases) {
		const std::string cr = chat(c.extra);
		CHECK(openai_error_ok(cr, 400, "invalid_request_error", c.needle),
		      std::string("chat ") + c.extra + ": " + cr.substr(0u, 300u));
		const std::string comp =
			post_path(port, "/v1/completions",
		                  std::string(R"({"model":"m","prompt":"abc","max_tokens":4)") +
		                          c.extra + "}");
		const bool chat_only = std::strstr(c.extra, "reasoning_effort") ||
		                       std::strstr(c.extra, "thinking_token_budget");
		if (!chat_only)
			CHECK(openai_error_ok(comp, 400, "invalid_request_error", c.needle),
			      std::string("completions ") + c.extra + ": " + comp.substr(0u, 300u));
		if (!chat_only && !std::strstr(c.extra, "return_progress")) {
			const std::string rr = post_path(
				port, "/v1/responses",
				std::string(R"({"model":"m","input":"hi","max_output_tokens":4)") +
					c.extra + "}");
			CHECK(openai_error_ok(rr, 400, "invalid_request_error", c.needle),
			      std::string("responses ") + c.extra + ": " + rr.substr(0u, 300u));
		}
	}
	CHECK(openai_error_ok(
		      post_path(port, "/v1/responses",
	                        R"({"model":"m","input":"hi","reasoning":{"effort":"extreme"}})"),
		      400, "invalid_request_error", "effort"),
	      "responses: unknown effort");
	for (const char *bad : {R"(,"min_p":2)", R"(,"repeat_penalty":0)", R"(,"min_p":"x")"}) {
		const std::string r = post_messages(
			port,
			std::string(
				R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}])") +
				bad + "}");
		CHECK(anthropic_error_ok(r, 400, "invalid_request_error",
		                         std::strstr(bad, "min_p") ? "min_p" : "repeat_penalty"),
		      std::string("messages ") + bad + ": " + r.substr(0u, 300u));
	}
	/* Valid values are served on every endpoint. */
	const std::string samplers =
		R"(,"min_p":0.05,"typical_p":0.95,"repeat_penalty":1.1,"repeat_last_n":16,"xtc_probability":0.1,"xtc_threshold":0.2,)"
		R"("dry_multiplier":0.5,"dry_base":1.5,"dry_allowed_length":3,"dry_penalty_last_n":32,"dry_sequence_breakers":["\n",":"])";
	CHECK(chat(samplers).find("200 OK") != std::string::npos,
	      "chat serves every sampler control: " + chat(samplers).substr(0u, 300u));
	CHECK(post_path(port, "/v1/completions",
	                R"({"model":"m","prompt":"abc","max_tokens":4)" + samplers + "}")
	                      .find("200 OK") != std::string::npos,
	      "completions serves every sampler control");
	CHECK(post_path(port, "/v1/responses",
	                R"({"model":"m","input":"hi","max_output_tokens":4)" + samplers + "}")
	                      .find("200 OK") != std::string::npos,
	      "responses serves every sampler control");
	CHECK(post_messages(
		      port,
		      R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}],"min_p":0.1,"repeat_penalty":1.1})")
	                      .find("200 OK") != std::string::npos,
	      "messages serves min_p / repeat_penalty");
	s.srv.stop();
	std::printf("[PASS] serve_thinking_budget_and_samplers (precedence, streaming, "
	            "anthropic/responses, 400 envelopes, valid samplers)\n");
}

void test_serve_cache_control_and_count_tokens(const fs::path &tmp_root)
{
	ScriptedServer s;
	CHECK(start_scripted_server(s, tmp_root / "script_cache", "scripted-cache", {"o", "k"}),
	      "scripted server");
	const uint16_t port = s.port;
	const std::string sys = std::string(160u, 'x');
	const std::string base =
		R"({"model":"m","max_tokens":8,"temperature":0,"system":[{"type":"text","text":")" +
		sys +
		R"(","cache_control":{"type":"ephemeral","ttl":"1h"}}],"messages":[{"role":"user","content":[{"type":"text","text":"hello",)"
		R"("cache_control":{"type":"ephemeral"}}]}]})";
	const JsonValue first = parse_resp_json(post_messages(port, base));
	const JsonValue second = parse_resp_json(post_messages(port, base));
	const JsonValue *u1 = first.find("usage"), *u2 = second.find("usage");
	CHECK(u1 && u2, "cache_control requests are served: " + json_stringify(first));
	if (u1 && u2) {
		auto sum = [](const JsonValue *u) {
			return json_int_or(u->find("input_tokens")) +
			       json_int_or(u->find("cache_read_input_tokens")) +
			       json_int_or(u->find("cache_creation_input_tokens"));
		};
		CHECK(sum(u1) == sum(u2) && sum(u1) > 160,
		      "input + cache_read + cache_creation == the prompt: " + json_stringify(*u1));
		CHECK(json_int_or(u1->find("cache_creation_input_tokens")) > 0 &&
		              json_int_or(u1->find("cache_read_input_tokens")) <
		                      json_int_or(u2->find("cache_read_input_tokens")),
		      "the first request creates the cache entry, the second reads it: " +
		              json_stringify(*u1) + " then " + json_stringify(*u2));
		/* The streamed message_start/message_delta carry the same split. */
		const AnthropicStream st = read_anthropic_stream(post_messages(
			port, base.substr(0u, base.size() - 1u) + R"(,"stream":true})"));
		const int64_t total =
			json_int_or(st.delta_usage.find("input_tokens")) +
			json_int_or(st.delta_usage.find("cache_read_input_tokens")) +
			json_int_or(st.delta_usage.find("cache_creation_input_tokens"));
		CHECK(st.error.empty() && total == sum(u1),
		      "streamed usage split: " + st.error + " " + json_stringify(st.delta_usage));
	}
	/* Unknown cache_control shapes are 400s in the Anthropic envelope; a null one is ignored. */
	for (const char *cc : {R"({"type":"persistent"})", R"({"type":"ephemeral","ttl":"2h"})",
	                       R"("x")", R"({})"}) {
		const std::string body =
			R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":)" +
			std::string(cc) + "}]}]}";
		CHECK(anthropic_error_ok(post_messages(port, body), 400, "invalid_request_error",
		                         "cache_control"),
		      std::string("messages rejects ") + cc);
		CHECK(anthropic_error_ok(post_path(port, "/v1/messages/count_tokens", body), 400,
		                         "invalid_request_error", "cache_control"),
		      std::string("count_tokens rejects ") + cc);
	}

	/* count_tokens: the prompt /v1/messages would feed the engine, no max_tokens needed. */
	auto count_req = [&](const std::string &body, const char *method = "POST",
	                     const char *extra = "") {
		return http_request(
			port, std::string(method) +
				      " /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\n"
				      "Content-Type: application/json\r\n" +
				      extra + "Content-Length: " + std::to_string(body.size()) +
				      "\r\n\r\n" + body);
	};
	const std::string cbody =
		R"({"model":"m","system":"Be brief.","messages":[{"role":"user","content":"hello"}]})";
	const std::string cr = count_req(cbody);
	const JsonValue cj = parse_resp_json(cr);
	CHECK(cr.find("200 OK") != std::string::npos &&
	              cr.find("application/json") != std::string::npos && cj.is_object() &&
	              cj.as_object().size() == 1u && json_int_or(cj.find("input_tokens")) > 0,
	      "count_tokens answers {input_tokens}: " + cr.substr(0u, 300u));
	const JsonValue mj = parse_resp_json(post_messages(
		port,
		R"({"model":"m","max_tokens":2,"temperature":0,"system":"Be brief.","messages":[{"role":"user","content":"hello"}]})"));
	const JsonValue *mu = mj.find("usage");
	CHECK(mu && json_int_or(cj.find("input_tokens")) ==
	                      json_int_or(mu->find("input_tokens")) +
	                              json_int_or(mu->find("cache_read_input_tokens")) +
	                              json_int_or(mu->find("cache_creation_input_tokens")),
	      "count_tokens == the prompt tokens /v1/messages reports: " + cr.substr(0u, 200u) +
	              " vs " + json_stringify(mj));
	const JsonValue cj2 = parse_resp_json(count_req(
		R"({"model":"m","max_tokens":3,"system":"Be brief.","messages":[{"role":"user","content":"hello"}]})"));
	CHECK(json_int_or(cj2.find("input_tokens")) == json_int_or(cj.find("input_tokens")),
	      "max_tokens is ignored");
	const JsonValue longer = parse_resp_json(count_req(
		R"({"model":"m","system":"Be brief.","messages":[{"role":"user","content":"hello hello hello hello"}]})"));
	CHECK(json_int_or(longer.find("input_tokens")) > json_int_or(cj.find("input_tokens")),
	      "a longer message counts more tokens");
	const JsonValue thinking_on = parse_resp_json(count_req(
		R"({"model":"m","thinking":{"type":"enabled"},"messages":[{"role":"user","content":"hello"}]})"));
	const JsonValue thinking_off = parse_resp_json(
		count_req(R"({"model":"m","messages":[{"role":"user","content":"hello"}]})"));
	CHECK(json_int_or(thinking_on.find("input_tokens")) > 0 &&
	              json_int_or(thinking_off.find("input_tokens")) > 0,
	      "thinking is rendered like on /v1/messages");
	const std::string tools_body = std::string(
		R"({"model":"m","messages":[{"role":"user","content":"Weather?"}],"tools":[{"name":"get_weather",)"
		R"("description":"d","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}]})");
	const JsonValue with_tools = parse_resp_json(count_req(tools_body));
	if (with_tools.find("input_tokens")) {
		const JsonValue plain = parse_resp_json(count_req(
			R"({"model":"m","messages":[{"role":"user","content":"Weather?"}]})"));
		CHECK(json_int_or(with_tools.find("input_tokens")) >
		              json_int_or(plain.find("input_tokens")),
		      "tool declarations are counted");
	}
	/* Errors use the Anthropic envelope: 400 / 405 / 401 / 403 / 413. */
	CHECK(anthropic_error_ok(count_req(R"({"messages":[{"role":"user","content":"hi"}]})"), 400,
	                         "invalid_request_error", "model"),
	      "count_tokens: model required");
	CHECK(anthropic_error_ok(count_req("not json"), 400, "invalid_request_error", ""),
	      "count_tokens: invalid JSON");
	CHECK(anthropic_error_ok(count_req("", "GET"), 405, "invalid_request_error",
	                         "method not allowed"),
	      "count_tokens: GET is 405");
	CHECK(anthropic_error_ok(http_request(port,
	                                      "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: "
	                                      "localhost\r\nContent-Length: 99999999\r\n\r\n"),
	                         413, "request_too_large", "Payload Too Large"),
	      "count_tokens: 413");
	CHECK(anthropic_error_ok(count_req(cbody, "POST", "Origin: https://evil.example\r\n"), 403,
	                         "permission_error", "origin"),
	      "count_tokens: 403 for a foreign origin");
	s.srv.stop();

	/* 401 with an API key, in the Anthropic envelope. */
	{
		ScriptedServer k;
		ServerOptions ko =
			constrained_server_opts(tmp_root / "script_cache_key", "scripted-key");
		CHECK(create_scripted_qwen3_dir(tmp_root / "script_cache_key", {"o", "k"}, {}),
		      "keyed scripted model");
		ko.api_key = "count-secret-key-01";
		std::string kerr;
		CHECK(k.srv.start(ko, &kerr) == 0 && k.srv.wait_ready(15000u, &kerr) == 0, kerr);
		const std::string body =
			R"({"model":"m","messages":[{"role":"user","content":"hi"}]})";
		const std::string head = "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: "
					 "localhost\r\nContent-Type: application/json\r\n";
		const std::string tail =
			"Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
		CHECK(anthropic_error_ok(http_request(k.srv.bound_port(), head + tail), 401,
		                         "authentication_error", "API key"),
		      "count_tokens: 401");
		const std::string ok = http_request(
			k.srv.bound_port(), head + "x-api-key: count-secret-key-01\r\n" + tail);
		CHECK(ok.find("200 OK") != std::string::npos &&
		              json_int_or(parse_resp_json(ok).find("input_tokens")) > 0,
		      "count_tokens: authorized");
		k.srv.stop();
	}
	std::printf("[PASS] serve_cache_control_and_count_tokens (cache accounting, cache_control "
	            "400s, count_tokens == prompt, error envelopes)\n");
}

void test_serve_keepalive_and_progress(const fs::path &q3_dir)
{
	/* A forced tool call whose free-text argument never closes: it keeps the only slot busy for 1500 tokens. */
	const std::string hold_body =
		R"({"model":"m","max_tokens":1500,"temperature":0,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"x"}],)"
		R"("tools":[{"name":"echo","input_schema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}]})";
	ServerOptions so = constrained_server_opts(q3_dir, "q3-keepalive");
	so.sse_keepalive_ms = 30u;
	so.max_queue = 16u;
	so.engine.max_batch_size = 1u; /* one request at a time: the rest wait in the queue */
	so.engine.prefill_chunk = 4u;
	so.engine.prefix_cache_slots = 8u;
	so.engine.max_tokens = 16u;
	so.reasoning_format = ReasoningFormat::None;
	CinderServer srv;
	std::string err;
	CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = srv.bound_port();

	/* 1. Keep-alives while queued: one long request occupies the only slot, one streamed request per protocol waits. */
	{
		std::string hold_resp;
		std::thread holder([&]() { hold_resp = post_messages(port, hold_body); });
		usleep(150 * 1000);
		struct Waiter {
			const char *path;
			std::string body, reply;
		};
		std::vector<Waiter> waiters = {
			{"/v1/chat/completions",
		         R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":3,"temperature":0,"stream":true})",
		         ""},
			{"/v1/completions",
		         R"({"model":"m","prompt":"abc","max_tokens":3,"temperature":0,"stream":true})",
		         ""},
			{"/v1/responses",
		         R"({"model":"m","input":"abc","max_output_tokens":3,"temperature":0,"stream":true})",
		         ""},
			{"/v1/messages",
		         R"({"model":"m","max_tokens":3,"temperature":0,"messages":[{"role":"user","content":"abc"}],"stream":true})",
		         ""},
		};
		std::vector<std::thread> ths;
		for (Waiter &w : waiters)
			ths.emplace_back(
				[&w, port]() { w.reply = post_path(port, w.path, w.body); });
		for (std::thread &t : ths)
			t.join();
		holder.join();
		CHECK(hold_resp.find("200 OK") != std::string::npos,
		      "the holding request completes: " + hold_resp.substr(0u, 200u));
		for (const Waiter &w : waiters) {
			const std::string body = dechunked_body(w.reply);
			const bool anthropic = std::strcmp(w.path, "/v1/messages") == 0;
			CHECK(w.reply.find("200 OK") != std::string::npos &&
			              w.reply.find("text/event-stream") != std::string::npos,
			      std::string(w.path) + ": an SSE reply: " + w.reply.substr(0u, 200u));
			if (anthropic) {
				CHECK(body.rfind("event: ping\ndata: {\"type\":\"ping\"}\n\n",
				                 0u) == 0u,
				      "/v1/messages opens with ping events while queued: " +
				              body.substr(0u, 200u));
				const AnthropicStream st = read_anthropic_stream(w.reply);
				(void)st; /* pings are valid Anthropic events; the message events follow */
				CHECK(body.find("event: message_start") != std::string::npos &&
				              body.find("event: message_stop") != std::string::npos,
				      "the message follows the pings");
			} else {
				CHECK(body.rfind(": keep-alive\n\n", 0u) == 0u,
				      std::string(w.path) +
				              " opens with keep-alive comments while queued: " +
				              body.substr(0u, 200u));
				const bool responses = std::strcmp(w.path, "/v1/responses") == 0;
				CHECK(responses ? (body.find("response.completed") !=
				                           std::string::npos ||
				                   body.find("response.incomplete") !=
				                           std::string::npos)
				                : body.find("[DONE]") != std::string::npos,
				      std::string(w.path) + " still completes: " +
				              body.substr(body.size() > 300u ? body.size() - 300u
				                                             : 0u));
			}
		}
	}

	/* 2. A client that hangs up while waiting behind a long request is cancelled: the queue empties promptly. */
	{
		std::thread holder([&]() { (void)post_messages(port, hold_body); });
		usleep(100 * 1000);
		int fd = ::socket(AF_INET, SOCK_STREAM, 0);
		struct sockaddr_in sa = {};
		sa.sin_family = AF_INET;
		sa.sin_port = htons(port);
		inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
		CHECK(::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) == 0,
		      "connect");
		const std::string body =
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":3,"stream":true})";
		const std::string req =
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
			"application/json\r\nContent-Length: " +
			std::to_string(body.size()) + "\r\n\r\n" + body;
		(void)::send(fd, req.data(), req.size(), 0);
		char buf[512];
		std::string seen;
		while (seen.find(": keep-alive") == std::string::npos &&
		       seen.size() < 4096u) { /* the headers come first */
			const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
			if (n <= 0)
				break;
			seen.append(buf, static_cast<size_t>(n));
		}
		const bool got_keepalive = seen.find(": keep-alive") != std::string::npos;
		::close(fd);
		holder.join();
		CHECK(got_keepalive, "keep-alive reached the client: " + seen.substr(0u, 300u));
		const std::string metrics =
			http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
		const std::string key = "\ncinder_serve_queued_requests ";
		const size_t q = metrics.find(key);
		CHECK(q != std::string::npos &&
		              std::strtoull(metrics.c_str() + q + key.size(), nullptr, 10) == 0u,
		      "the abandoned request left the queue");
	}

	/* 3. return_progress: prompt_progress chunks while the prompt prefills, before any content. */
	{
		const std::string long_prompt(60u, 'x');
		auto progress_run = [&](const char *path, const std::string &body) {
			std::vector<JsonValue> progress;
			bool content_seen = false, order_ok = true;
			for (const JsonValue &c :
			     sse_data_chunks(dechunked_body(post_path(port, path, body)))) {
				if (const JsonValue *pp = c.find("prompt_progress")) {
					if (content_seen)
						order_ok = false;
					progress.push_back(*pp);
				} else if (const JsonValue *ch = first_choice(c)) {
					const JsonValue *d = ch->find("delta");
					const JsonValue *t =
						d ? d->find("content") : ch->find("text");
					if (t && t->is_string() && !t->as_string().empty())
						content_seen = true;
				}
			}
			return std::make_pair(progress, order_ok);
		};
		const std::string chat_body =
			R"({"model":"m","messages":[{"role":"system","content":")" + long_prompt +
			R"("},{"role":"user","content":"abc"}],"max_tokens":3,"temperature":0,"stream":true,"return_progress":true})";
		auto [cold, cold_order] = progress_run("/v1/chat/completions", chat_body);
		CHECK(cold.size() >= 2u && cold_order,
		      "several prompt_progress chunks precede the content: " +
		              std::to_string(cold.size()));
		int64_t prev = 0;
		for (const JsonValue &pp : cold) {
			CHECK(pp.is_object() && pp.as_object().size() == 4u &&
			              json_int_or(pp.find("total")) > 0 &&
			              json_int_or(pp.find("time_ms"), -1) >= 0 &&
			              json_int_or(pp.find("processed")) > prev &&
			              json_int_or(pp.find("processed")) <=
			                      json_int_or(pp.find("total")) &&
			              json_int_or(pp.find("cache")) >= 0,
			      "progress object: " + json_stringify(pp));
			prev = json_int_or(pp.find("processed"));
		}
		CHECK(!cold.empty() && json_int_or(cold.back().find("processed")) ==
		                               json_int_or(cold.back().find("total")),
		      "the last chunk covers the prompt");
		auto [warm, warm_order] = progress_run("/v1/chat/completions", chat_body);
		CHECK(!warm.empty() && warm_order && json_int_or(warm.front().find("cache")) > 0 &&
		              json_int_or(warm.front().find("processed")) >=
		                      json_int_or(warm.front().find("cache")) &&
		              json_int_or(warm.back().find("total")) ==
		                      json_int_or(cold.back().find("total")),
		      "a prefix-cache hit reports cache > 0: " +
		              (warm.empty() ? std::string("none") : json_stringify(warm.front())));
		/* /v1/completions. */
		auto [cp, cp_order] = progress_run(
			"/v1/completions",
			R"({"model":"m","prompt":")" + long_prompt +
				R"(","max_tokens":3,"temperature":0,"stream":true,"return_progress":true})");
		CHECK(cp.size() >= 2u && cp_order &&
		              json_int_or(cp.back().find("processed")) ==
		                      json_int_or(cp.back().find("total")),
		      "completions progress: " + std::to_string(cp.size()));
		/* Without the flag, or without streaming, no progress is emitted. */
		auto [none1, o1] = progress_run(
			"/v1/chat/completions",
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"stream":true})");
		auto [none2, o2] = progress_run(
			"/v1/chat/completions",
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"return_progress":true})");
		auto [none3, o3] = progress_run(
			"/v1/chat/completions",
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"stream":true,"return_progress":false})");
		CHECK(none1.empty() && none2.empty() && none3.empty() && o1 && o2 && o3,
		      "no progress unless streamed with return_progress");
		const std::string plain = post_chat(
			port,
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"return_progress":true})");
		CHECK(plain.find("200 OK") != std::string::npos &&
		              plain.find("prompt_progress") == std::string::npos,
		      "non-streamed replies stay plain JSON");
	}
	srv.stop();

	/* sse_keepalive_ms == 0 turns keep-alives off. */
	{
		ServerOptions off = so;
		off.sse_keepalive_ms = 0u;
		CinderServer osrv;
		CHECK(osrv.start(off, &err) == 0 && osrv.wait_ready(15000u, &err) == 0, err);
		const uint16_t oport = osrv.bound_port();
		std::thread holder([&]() { (void)post_messages(oport, hold_body); });
		usleep(100 * 1000);
		const std::string reply = post_chat(
			oport,
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"stream":true})");
		holder.join();
		CHECK(reply.find("keep-alive") == std::string::npos &&
		              reply.find("[DONE]") != std::string::npos,
		      "no keep-alives when disabled");
		osrv.stop();
	}
	std::printf("[PASS] serve_keepalive_and_progress (ping / comment keep-alives, cancel on "
	            "hang-up, return_progress chunks)\n");
}

void test_serve_tokenize_and_models(const fs::path &tmp_root)
{
	ScriptedServer s;
	ServerOptions so = constrained_server_opts(tmp_root / "script_util", "scripted-util");
	CHECK(create_scripted_qwen3_dir(tmp_root / "script_util", {"o", "k"}, {}),
	      "scripted model");
	so.engine.context_len = 64u; /* /detokenize accepts at most 2 * context_len tokens */
	std::string err;
	CHECK(s.srv.start(so, &err) == 0 && s.srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = s.srv.bound_port();
	auto tok = [&](const std::string &body, const char *path = "/tokenize") {
		return post_path(port, path, body);
	};

	const JsonValue t = parse_resp_json(tok(R"({"content":"hello world"})"));
	const JsonValue *ids = t.is_object() ? t.find("tokens") : nullptr;
	CHECK(ids && ids->is_array() && ids->as_array().size() == 11u &&
	              json_int_or(t.find("count")) == 11 && t.find("pieces") == nullptr,
	      "tokenize: tokens + count: " + json_stringify(t));
	const JsonValue back =
		parse_resp_json(tok("{\"tokens\":" + json_stringify(*ids) + "}", "/detokenize"));
	CHECK(json_str_is(back.find("content"), "hello world"),
	      "detokenize round-trips: " + json_stringify(back));
	CHECK(json_stringify(parse_resp_json(tok(R"({"prompt":"hello world"})"))) ==
	              json_stringify(t),
	      "prompt is an alias of content");
	CHECK(json_stringify(parse_resp_json(tok(R"({"content":"hello world","prompt":"zzz"})"))) ==
	              json_stringify(t),
	      "content wins over prompt");
	{
		const JsonValue pc =
			parse_resp_json(tok(R"({"content":"hi!","with_pieces":true})"));
		const JsonValue *pieces = pc.is_object() ? pc.find("pieces") : nullptr;
		CHECK(pieces && pieces->is_array() && pieces->as_array().size() == 3u &&
		              json_int_or(pc.find("count")) == 3 &&
		              json_str_is(pieces->as_array()[0].find("piece"), "h") &&
		              json_str_is(pieces->as_array()[2].find("piece"), "!") &&
		              json_int_or(pieces->as_array()[1].find("id")) ==
		                      pc.find("tokens")->as_array()[1].as_int(),
		      "with_pieces: " + json_stringify(pc));
		const JsonValue special =
			parse_resp_json(tok(R"({"content":"hi!","add_special":true})"));
		CHECK(json_int_or(special.find("count")) >= 3,
		      "add_special: " + json_stringify(special));
		const JsonValue empty = parse_resp_json(tok(R"({"content":""})"));
		CHECK(json_int_or(empty.find("count")) == 0 &&
		              empty.find("tokens")->as_array().empty(),
		      "empty content");
	}
	for (const char *bad : {R"({})", R"({"content":3})", R"({"content":null})",
	                        R"({"content":["a"]})", R"({"content":"a","add_special":"yes"})",
	                        R"({"content":"a","with_pieces":1})", R"([])", "not json"}) {
		CHECK(openai_error_ok(tok(bad), 400, "invalid_request_error", ""),
		      std::string("tokenize rejects ") + bad);
	}
	CHECK(openai_error_ok(
		      http_request(port, "GET /tokenize HTTP/1.1\r\nHost: localhost\r\n\r\n"), 405,
		      "invalid_request_error", "method"),
	      "GET /tokenize is 405");
	CHECK(openai_error_ok(
		      http_request(port, "GET /detokenize HTTP/1.1\r\nHost: localhost\r\n\r\n"),
		      405, "invalid_request_error", "method"),
	      "GET /detokenize is 405");

	const JsonValue models0 = parse_resp_json(
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"));
	const uint32_t vocab = static_cast<uint32_t>(json_vocab_size());
	for (const std::string &bad :
	     {std::string(R"({"tokens":[-1]})"), "{\"tokens\":[" + std::to_string(vocab) + "]}",
	      std::string(R"({"tokens":[1.5]})"), std::string(R"({"tokens":["a"]})"),
	      std::string(R"({"tokens":"a"})"), std::string(R"({})"),
	      std::string(R"({"tokens":[1,null]})"), std::string(R"({"tokens":[true]})")}) {
		CHECK(openai_error_ok(tok(bad, "/detokenize"), 400, "invalid_request_error",
		                      "tokens"),
		      "detokenize rejects " + bad);
	}
	CHECK(json_str_is(parse_resp_json(tok(R"({"tokens":[]})", "/detokenize")).find("content"),
	                  ""),
	      "empty tokens decode to the empty string");
	CHECK(tok("{\"tokens\":[" + std::to_string(vocab - 1u) + "]}", "/detokenize")
	                      .find("200 OK") != std::string::npos,
	      "the last vocabulary id is accepted");
	{
		std::string many = "{\"tokens\":[";
		for (int i = 0; i < 128; i++)
			many += std::string(i ? "," : "") + "5";
		CHECK(tok(many + "]}", "/detokenize").find("200 OK") != std::string::npos,
		      "2 * context_len tokens are accepted");
		many.insert(many.size(), ",5");
		CHECK(openai_error_ok(tok(many + "]}", "/detokenize"), 400, "invalid_request_error",
		                      "at most"),
		      "more than 2 * context_len tokens: 400");
	}

	/* Enriched /v1/models, kept while the engine is released. */
	const JsonValue *md = models0.is_object() ? models0.find("data") : nullptr;
	const JsonValue *m0 = (md && md->is_array() && md->as_array().size() == 1u)
	                              ? &md->as_array()[0]
	                              : nullptr;
	CHECK(m0 && json_str_is(m0->find("id"), "scripted-util") &&
	              json_str_is(m0->find("owned_by"), "cinder") &&
	              json_int_or(m0->find("context_length")) == 64 &&
	              json_int_or(m0->find("max_model_len")) > 0 &&
	              json_str_is(m0->find("architecture"), "qwen3") && m0->find("reasoning") &&
	              m0->find("reasoning")->is_bool() && m0->find("reasoning")->as_bool(false),
	      "model metadata: " + json_stringify(models0));
	const std::string rel = post_path(port, "/v1/memory/release", "{}");
	CHECK(rel.find("200 OK") != std::string::npos, "memory release: " + rel.substr(0u, 200u));
	for (int i = 0; i < 100 && s.srv.is_ready(); i++)
		usleep(50 * 1000);
	const JsonValue models1 = parse_resp_json(
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"));
	const JsonValue *md1 = models1.is_object() ? models1.find("data") : nullptr;
	CHECK(!s.srv.is_ready() && md1 && md1->as_array().size() == 1u &&
	              json_int_or(md1->as_array()[0].find("context_length")) == 64 &&
	              json_str_is(md1->as_array()[0].find("architecture"), "qwen3") &&
	              json_int_or(md1->as_array()[0].find("max_model_len")) ==
	                      json_int_or(m0->find("max_model_len")) &&
	              md1->as_array()[0].find("reasoning") &&
	              md1->as_array()[0].find("reasoning")->as_bool(false),
	      "metadata survives the dormant phase: " + json_stringify(models1));
	/* A request wakes the engine and /tokenize works on the reloaded tokenizer. */
	CHECK(json_int_or(parse_resp_json(tok(R"({"content":"hello world"})")).find("count")) == 11,
	      "tokenize after a reload");
	s.srv.stop();
	std::printf("[PASS] serve_tokenize_and_models (tokenize, detokenize validation, enriched "
	            "/v1/models across dormancy)\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	bool cpu_only = false;
	std::string suite = "all";
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--cpu-only") == 0) {
			cpu_only = true;
		} else if (std::strncmp(argv[i], "--suite=", 8) == 0) {
			suite = argv[i] + 8;
		} else if (std::strcmp(argv[i], "--suite") == 0 && i + 1 < argc) {
			suite = argv[++i];
		} else {
			std::fprintf(stderr, "FAIL: unknown argument '%s'\n", argv[i]);
			return 1;
		}
	}
	if (suite != "all" && suite != "core" && suite != "inkling-embed" && suite != "adapters") {
		std::fprintf(
			stderr,
			"FAIL: unknown --suite '%s' (expected all|core|inkling-embed|adapters)\n",
			suite.c_str());
		return 1;
	}
	const bool run_core = (suite == "all" || suite == "core");
	const bool run_inkling_embed = (suite == "all" || suite == "inkling-embed");
	const bool run_adapters = (suite == "all" || suite == "adapters");

	if (run_core) {
		test_json();
		test_reasoning_and_stop_filters();
	}

	fs::path tmp_dir = fs::temp_directory_path() / ("cinder_serve_test_" + std::to_string(getpid()));
	fs::remove_all(tmp_dir);
	/* Removes the scratch tree (models and scope state) on every return path. */
	struct TmpDirGuard {
		const fs::path &dir;
		~TmpDirGuard()
		{
			std::error_code ec;
			fs::remove_all(dir, ec);
		}
	} tmp_guard{tmp_dir};

	/* Keep every CinderServer/ScopeServer off the user's live scope store. */
	const fs::path scope_dir = tmp_dir / "scope";
	fs::create_directories(scope_dir);
	::setenv("CINDER_SCOPE_DIR", scope_dir.c_str(), 1);
	fs::path q35_dir = tmp_dir / "q35";
	create_tiny_qwen35_dir(q35_dir);
	fs::path q3_json_dir = tmp_dir / "q3_json";
	fs::path q35_json_dir = tmp_dir / "q35_json";
	if (run_core || run_adapters) {
		create_tiny_qwen3_dir(q3_json_dir, false, /*json_vocab=*/true);
		create_tiny_qwen35_dir(q35_json_dir, /*json_vocab=*/true);
	}

	if (run_core) {
		test_default_model_alias(tmp_dir);
		test_stop_filter_with_eos(tmp_dir);
		test_hybrid_prefix_cache_parity(q35_dir, cpu_only);
		test_prefix_cache_extended(tmp_dir, q35_dir, cpu_only);
		test_loopback_http_server(q35_dir);
		test_utf8_streaming_no_stop(tmp_dir);
		test_loopback_concurrent_batch_sse(q35_dir, cpu_only);
		test_batched_backpressure_and_queued_cancel(q35_dir);
		test_batched_stop_under_active_load(q35_dir);
		test_serve_kv_pool_quant_and_enospc(q35_dir, /*cpu_only=*/true);
		test_cpx_recurrent_namespace_isolation_and_validation(tmp_dir, q3_json_dir,
		                                                      q35_dir);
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
	}
	if (run_inkling_embed) {
		test_serve_inkling2_tool_calls(tmp_dir);
		test_embed_sequence_engine(q35_dir, tmp_dir, cpu_only);
		test_embed_sequence_inkling2(tmp_dir, cpu_only);
		test_serve_embeddings(q35_dir, cpu_only);
		test_embedding_telemetry_single_slot(tmp_dir);
	}
	if (run_adapters) {
		test_anthropic_request_translation();
		test_anthropic_message_builder();
		test_serve_anthropic_scripted(tmp_dir);
		test_serve_anthropic_scripted_tools(tmp_dir);
		test_serve_anthropic_grammar(q3_json_dir, q35_json_dir);
		test_responses_request_translation();
		test_responses_builder();
		test_serve_responses_scripted(tmp_dir);
		test_serve_responses_scripted_tools(tmp_dir);
		test_serve_responses_grammar(q3_json_dir, q35_json_dir);
		test_serve_adapters_utf8(tmp_dir);
		test_serve_adapters_limits(q35_dir);
		test_serve_adapters_http_framing(q35_dir);
		test_serve_adapters_backpressure_and_disconnect(q3_json_dir);
		test_anthropic_2a_translation();
		test_responses_2a_translation();
		test_serve_thinking_budget_and_samplers(tmp_dir);
		test_serve_cache_control_and_count_tokens(tmp_dir);
		test_serve_keepalive_and_progress(q3_json_dir);
		test_serve_tokenize_and_models(tmp_dir);
	}
	/* Explicit --cors-origin policy: allowlist, wildcard, invalid rejection, and /scope isolation */
	[&]() {
		if (!run_adapters)
			return;
		ServerOptions bad_opts = constrained_server_opts(q35_dir, "cors-bad");
		bad_opts.cors_origin   = "not-a-valid-origin";
		CinderServer bad_srv;
		std::string  berr;
		CHECK(bad_srv.start(bad_opts, &berr) == -EINVAL, "invalid --cors-origin rejected");

		ServerOptions list_opts = constrained_server_opts(q35_dir, "cors-list");
		list_opts.cors_origin   = "https://ui.example.com, https://alt.example:8443";
		CinderServer srv;
		std::string  err;
		CHECK(srv.start(list_opts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
		const uint16_t port = srv.bound_port();

		const std::string opt_ok = http_request(port,
			"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://ui.example.com\r\n\r\n");
		CHECK(opt_ok.rfind("HTTP/1.1 204 ", 0u) == 0u &&
			      opt_ok.find("Access-Control-Allow-Origin: https://ui.example.com\r\n") != std::string::npos &&
			      opt_ok.find("Vary: Origin\r\n") != std::string::npos &&
			      opt_ok.find("X-Scope-Steer") == std::string::npos,
		      "explicit allowlist reflects allowed origin without X-Scope-* headers: " + opt_ok);

		const std::string opt_deny = http_request(port,
			"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://other.example.com\r\n\r\n");
		CHECK(opt_deny.rfind("HTTP/1.1 403 ", 0u) == 0u &&
			      opt_deny.find("Access-Control-Allow-Origin") == std::string::npos,
		      "explicit allowlist rejects unlisted origin: " + opt_deny);

		const std::string scope_deny = http_request(port,
			"GET /scope/api/status HTTP/1.1\r\nHost: localhost\r\nOrigin: https://ui.example.com\r\n\r\n");
		CHECK(scope_deny.rfind("HTTP/1.1 403 ", 0u) == 0u &&
			      scope_deny.find("Access-Control-Allow-Origin") == std::string::npos,
		      "/scope/api/* never inherits --cors-origin allowlist: " + scope_deny);

		const std::string scope_opt_deny = http_request(port,
			"OPTIONS /scope/api/status HTTP/1.1\r\nHost: localhost\r\nOrigin: https://ui.example.com\r\n\r\n");
		CHECK(scope_opt_deny.rfind("HTTP/1.1 403 ", 0u) == 0u &&
			      scope_opt_deny.find("Access-Control-Allow-Origin") == std::string::npos,
		      "OPTIONS /scope/api/* never inherits --cors-origin allowlist: " + scope_opt_deny);

		srv.stop();

		ServerOptions wild_opts = constrained_server_opts(q35_dir, "cors-wild");
		wild_opts.cors_origin   = "*";
		CinderServer wsrv;
		CHECK(wsrv.start(wild_opts, &err) == 0 && wsrv.wait_ready(15000u, &err) == 0, err);
		const uint16_t wport = wsrv.bound_port();

		const std::string wmodels = http_request(wport,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: https://anywhere.example\r\n\r\n");
		CHECK(wmodels.rfind("HTTP/1.1 200 ", 0u) == 0u &&
			      wmodels.find("Access-Control-Allow-Origin: *\r\n") != std::string::npos,
		      "explicit --cors-origin '*' enables wildcard on /v1/*: " + wmodels);

		const std::string wscope = http_request(wport,
			"GET /scope/api/status HTTP/1.1\r\nHost: localhost\r\nOrigin: https://anywhere.example\r\n\r\n");
		CHECK(wscope.rfind("HTTP/1.1 403 ", 0u) == 0u &&
			      wscope.find("Access-Control-Allow-Origin") == std::string::npos,
		      "/scope/api/* stays blocked even with --cors-origin '*': " + wscope);

		const std::string steer_body = R"({"messages":[{"role":"user","content":"hi"}]})";
		const std::string wsteer = http_request(wport,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://anywhere.example\r\n"
			"X-Scope-Steer: foo@1/0\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(steer_body.size()) + "\r\n\r\n" + steer_body);
		CHECK(wsteer.rfind("HTTP/1.1 403 ", 0u) == 0u,
		      "X-Scope-Steer blocked for non-loopback Origin even with --cors-origin '*': " + wsteer);

		wsrv.stop();
		std::printf("[PASS] serve_cors_origin_and_scope_isolation\n");
	}();
	/* Optional API key authentication (--api-key / $CINDER_API_KEY) */
	[&]() {
		if (!run_adapters)
			return;
		ServerOptions bad_key_opts = constrained_server_opts(q35_dir, "auth-bad");
		bad_key_opts.api_key       = "bad key\r\n";
		CinderServer bad_srv;
		std::string  berr;
		CHECK(bad_srv.start(bad_key_opts, &berr) == -EINVAL, "invalid --api-key rejected");

		ServerOptions auth_opts = constrained_server_opts(q35_dir, "auth-ok");
		auth_opts.api_key       = "cinder-secret-key-01";
		CinderServer srv;
		std::string  err;
		CHECK(srv.start(auth_opts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
		const uint16_t port = srv.bound_port();

		/* Health, CORS preflight, and loopback-only Scope routes remain accessible without API key. */
		const std::string health = http_request(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(health.rfind("HTTP/1.1 200 ", 0u) == 0u, "/health stays public with --api-key: " + health);
		const std::string v1_health = http_request(port, "GET /v1/health HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(v1_health.rfind("HTTP/1.1 200 ", 0u) == 0u, "/v1/health stays public with --api-key: " + v1_health);
		const std::string opt_pre = http_request(port,
			"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\n\r\n");
		CHECK(opt_pre.rfind("HTTP/1.1 204 ", 0u) == 0u, "OPTIONS preflight stays public: " + opt_pre);
		const std::string scope_ok = http_request(port,
			"GET /scope/api/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(scope_ok.rfind("HTTP/1.1 200 ", 0u) == 0u, "loopback /scope/* stays accessible: " + scope_ok);

		/* Missing or wrong credentials -> 401 + WWW-Authenticate: Bearer. */
		const std::string no_auth = http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(no_auth.rfind("HTTP/1.1 401 ", 0u) == 0u &&
			      no_auth.find("WWW-Authenticate: Bearer\r\n") != std::string::npos &&
			      no_auth.find("\"authentication_error\"") != std::string::npos,
		      "missing key on /v1/models returns 401: " + no_auth);
		const std::string no_auth_metrics = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(no_auth_metrics.rfind("HTTP/1.1 401 ", 0u) == 0u, "/metrics requires key: " + no_auth_metrics);
		const std::string no_auth_status = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(no_auth_status.rfind("HTTP/1.1 401 ", 0u) == 0u, "/v1/status requires key: " + no_auth_status);
		const std::string wrong_bearer = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong-key\r\n\r\n");
		CHECK(wrong_bearer.rfind("HTTP/1.1 401 ", 0u) == 0u, "wrong Bearer key returns 401: " + wrong_bearer);
		const std::string wrong_scheme = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Basic cinder-secret-key-01\r\n\r\n");
		CHECK(wrong_scheme.rfind("HTTP/1.1 401 ", 0u) == 0u, "non-Bearer scheme returns 401: " + wrong_scheme);
		const std::string mixed_bad = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer cinder-secret-key-01\r\n"
			"X-Api-Key: wrong-key\r\n\r\n");
		CHECK(mixed_bad.rfind("HTTP/1.1 401 ", 0u) == 0u, "mismatched Authorization+X-Api-Key returns 401: " + mixed_bad);
		const std::string mixed_bad_rev = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong-key\r\n"
			"X-Api-Key: cinder-secret-key-01\r\n\r\n");
		CHECK(mixed_bad_rev.rfind("HTTP/1.1 401 ", 0u) == 0u,
		      "wrong Authorization + valid X-Api-Key returns 401: " + mixed_bad_rev);
		const std::string empty_bearer = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer\r\n\r\n");
		CHECK(empty_bearer.rfind("HTTP/1.1 401 ", 0u) == 0u, "empty Bearer returns 401: " + empty_bearer);
		const std::string empty_xkey = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Api-Key:\r\n\r\n");
		CHECK(empty_xkey.rfind("HTTP/1.1 401 ", 0u) == 0u, "empty X-Api-Key returns 401: " + empty_xkey);

		/* CORS headers on 401: allowed loopback Origin receives ACAO+Vary, disallowed Origin does not. */
		const std::string cors_401_ok = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\n\r\n");
		CHECK(cors_401_ok.rfind("HTTP/1.1 401 ", 0u) == 0u &&
			      cors_401_ok.find("Access-Control-Allow-Origin: http://localhost:3000\r\n") != std::string::npos &&
			      cors_401_ok.find("Vary: Origin\r\n") != std::string::npos,
		      "allowed Origin gets CORS headers on 401: " + cors_401_ok);
		const std::string cors_401_deny = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\n\r\n");
		CHECK(cors_401_deny.rfind("HTTP/1.1 401 ", 0u) == 0u &&
			      cors_401_deny.find("Access-Control-Allow-Origin") == std::string::npos,
		      "disallowed Origin gets no ACAO header on 401: " + cors_401_deny);

		/* Anthropic /v1/messages returns Anthropic authentication_error envelope on 401. */
		const std::string msg_body = R"({"model":"auth-ok","max_tokens":1,"messages":[{"role":"user","content":"hi"}]})";
		const std::string no_auth_anth = http_request(port,
			"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(msg_body.size()) + "\r\n\r\n" + msg_body);
		CHECK(no_auth_anth.rfind("HTTP/1.1 401 ", 0u) == 0u &&
			      no_auth_anth.find("WWW-Authenticate: Bearer\r\n") != std::string::npos &&
			      no_auth_anth.find("\"type\":\"error\"") != std::string::npos &&
			      no_auth_anth.find("\"authentication_error\"") != std::string::npos,
		      "/v1/messages 401 uses Anthropic envelope: " + no_auth_anth);

		/* Duplicate Authorization / X-Api-Key headers rejected with 400. */
		const std::string dup_auth = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer a\r\n"
			"Authorization: Bearer cinder-secret-key-01\r\n\r\n");
		CHECK(dup_auth.rfind("HTTP/1.1 400 ", 0u) == 0u, "duplicate Authorization rejected: " + dup_auth);
		const std::string dup_xkey = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: a\r\n"
			"X-Api-Key: cinder-secret-key-01\r\n\r\n");
		CHECK(dup_xkey.rfind("HTTP/1.1 400 ", 0u) == 0u, "duplicate X-Api-Key rejected: " + dup_xkey);

		/* Valid Bearer (case-insensitive scheme) and X-Api-Key succeed. */
		const std::string ok_bearer = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: bearer cinder-secret-key-01\r\n\r\n");
		CHECK(ok_bearer.rfind("HTTP/1.1 200 ", 0u) == 0u, "valid Bearer key succeeds: " + ok_bearer);
		const std::string ok_xkey = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: cinder-secret-key-01\r\n\r\n");
		CHECK(ok_xkey.rfind("HTTP/1.1 200 ", 0u) == 0u, "valid X-Api-Key succeeds: " + ok_xkey);
		const std::string ok_both = http_request(port,
			"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer cinder-secret-key-01\r\n"
			"X-Api-Key: cinder-secret-key-01\r\n\r\n");
		CHECK(ok_both.rfind("HTTP/1.1 200 ", 0u) == 0u, "matching Authorization+X-Api-Key succeeds: " + ok_both);
		const std::string ok_anth_xkey = http_request(port,
			"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: cinder-secret-key-01\r\n"
			"Content-Type: application/json\r\nContent-Length: " +
			std::to_string(msg_body.size()) + "\r\n\r\n" + msg_body);
		CHECK(ok_anth_xkey.rfind("HTTP/1.1 200 ", 0u) == 0u,
		      "POST /v1/messages with valid X-Api-Key succeeds: " + ok_anth_xkey);

		const std::string chat_body = R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":1})";
		const std::string ok_chat = http_request(port,
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer cinder-secret-key-01\r\n"
			"Content-Type: application/json\r\nContent-Length: " +
			std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body);
		CHECK(ok_chat.rfind("HTTP/1.1 200 ", 0u) == 0u, "authorized POST /v1/chat/completions succeeds: " + ok_chat);

		srv.stop();
		std::printf("[PASS] serve_api_key_auth\n");
	}();
	if (run_core)
		[&]() {
			ServerOptions sopts = constrained_server_opts(q35_dir, "ls-pipe");
			sopts.engine.mode = ExecMode::LayerSplit;
			sopts.engine.first_gpu = GpuChoice::Cpu;
			sopts.engine.second_gpu = GpuChoice::Cpu;
			sopts.engine.split_layer = 1u;
			sopts.engine.context_len = 128u;
			sopts.engine.max_batch_size = 4u;
			sopts.engine.prefix_cache_slots = 0u;
			sopts.engine.layer_split_pipeline = true;

			CinderServer srv;
			std::string err;
			CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0,
			      "layer-split telemetry server start: " + err);
			const uint16_t port = srv.bound_port();

			const std::string body =
				R"({"messages":[{"role":"user","content":"hello world"}],"max_tokens":6,"temperature":0})";
			const std::string req =
				"POST /v1/chat/completions HTTP/1.1\r\nHost: "
				"localhost\r\nContent-Type: application/json\r\nContent-Length: " +
				std::to_string(body.size()) + "\r\n\r\n" + body;
			std::string r1, r2;
			std::thread t1([&]() { r1 = http_request(port, req); });
			std::thread t2([&]() { r2 = http_request(port, req); });
			t1.join();
			t2.join();
			CHECK(r1.rfind("HTTP/1.1 200 ", 0u) == 0u &&
			              r2.rfind("HTTP/1.1 200 ", 0u) == 0u,
			      "concurrent layer-split chat requests succeed");

			const std::string st = http_request(
				port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
			CHECK(st.rfind("HTTP/1.1 200 ", 0u) == 0u &&
			              st.find("\"layer_split_pipeline\"") != std::string::npos &&
			              st.find("\"enabled\":true") != std::string::npos &&
			              st.find("\"microbatch_steps\":") != std::string::npos,
			      "/v1/status exposes layer_split_pipeline telemetry: " + st);

			const std::string met = http_request(
				port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
			CHECK(met.rfind("HTTP/1.1 200 ", 0u) == 0u &&
			              met.find("cinder_serve_layer_split_pipe_microbatch_steps_"
			                       "total ") != std::string::npos &&
			              met.find("cinder_serve_layer_split_pipe_solo_attempts_"
			                       "total ") != std::string::npos &&
			              met.find("cinder_serve_layer_split_pipe_solo_hits_total ") !=
			                      std::string::npos &&
			              met.find(
					      "cinder_serve_layer_split_pipe_solo_misses_total ") !=
			                      std::string::npos &&
			              met.find("cinder_serve_layer_split_pipe_solo_rollbacks_"
			                       "total ") != std::string::npos,
			      "/metrics exposes layer_split_pipe counters");

			srv.stop();
			std::printf("[PASS] serve_layer_split_pipeline_telemetry\n");
		}();
	if (run_adapters)
		test_serve_chat_template_and_tool_parser(tmp_dir, q3_json_dir);
	if (run_core && !cpu_only) {
		test_serve_kv_pool_quant_and_enospc(q35_dir, /*cpu_only=*/false);
		test_serve_single_slot_kv_pool_cap_and_cleanup(q35_dir, /*cpu_only=*/false);
	}
	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_serve (%s): %d FAILURES\n", suite.c_str(),
		             g_fails);
		return 1;
	}
	std::printf("test_engine_serve (%s): ALL TESTS PASSED\n", suite.c_str());
	return 0;
}
