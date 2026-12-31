#include "server/serve/serve_test_harness.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <unordered_map>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

int g_fails = 0;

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

void add_f32(std::vector<SfT> &v, const std::string &name, const std::vector<uint64_t> &shape,
             const std::vector<float> &vals)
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
	auto printable = [](uint32_t x) {
		return (x >= 33u && x <= 126u) || (x >= 161u && x <= 172u) || x >= 174u;
	};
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
		for (const char *t : {"true", "false", "null", "{\"", "\":", "\",", "\"}", "\": \"",
		                      "Paris", "Rome", "city", "unit", "get_weather",
		                      "<function=", "</function>", "<parameter=", "</parameter>"})
			p.emplace_back(t);
		return p;
	}();
	return pieces;
}

/* Added tokens follow the pieces: <|im_start|>, <|im_end|>, <think>, </think>, <tool_call>, </tool_call>. */
uint32_t json_vocab_size()
{
	return static_cast<uint32_t>(json_vocab_pieces().size()) + 6u;
}

void write_json_tokenizer(const fs::path &dir, const std::vector<std::string> &pieces)
{
	JsonValue vocab = JsonValue::make_object();
	for (size_t i = 0; i < pieces.size(); i++)
		vocab[gpt2_spell(pieces[i])] = static_cast<int64_t>(i);
	JsonValue added = JsonValue::make_array();
	int64_t id = static_cast<int64_t>(pieces.size());
	for (auto [s, is_sp] :
	     std::vector<std::pair<const char *, bool>>{{"<|im_start|>", true},
	                                                {"<|im_end|>", true},
	                                                {"<think>", false},
	                                                {"</think>", false},
	                                                {"<tool_call>", false},
	                                                {"</tool_call>", false}}) {
		JsonValue a = JsonValue::make_object();
		a["id"] = id++;
		a["content"] = s;
		a["special"] = is_sp;
		added.push_back(std::move(a));
	}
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
}

/* Create a tiny deterministic 2-layer Qwen3.5 MLX checkpoint (1 linear + 1 full) */

void create_tiny_qwen35_dir(const fs::path &dir, bool json_vocab)
{
	fs::create_directories(dir);
	const uint32_t V = json_vocab ? json_vocab_size() : 48u, D = 64u, FF = 64u, NH = 2u,
		       NKV = 1u, HD = 32u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
	const uint32_t SINN = SVH * SVD;                  /* 32 */

	std::mt19937 rng(777u);
	std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
	auto rvec = [&](size_t n) {
		std::vector<float> r(n);
		for (float &x : r)
			x = dist(rng);
		return r;
	};

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3_5";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = 2;
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["tie_word_embeddings"] = true;
	cfg["attn_output_gate"] = true;
	cfg["full_attention_interval"] = 2;
	cfg["linear_conv_kernel_dim"] = 4;
	cfg["linear_num_key_heads"] = static_cast<int64_t>(SKH);
	cfg["linear_num_value_heads"] = static_cast<int64_t>(SVH);
	cfg["linear_key_head_dim"] = static_cast<int64_t>(SKD);
	cfg["linear_value_head_dim"] = static_cast<int64_t>(SVD);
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
	add_bf16(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u},
	         std::vector<float>(SQKV * 4u, 0.1f));
	add_f32(ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f));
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

bool is_valid_utf8(std::string_view s)
{
	size_t i = 0;
	while (i < s.size()) {
		unsigned char c = static_cast<unsigned char>(s[i]);
		if (c < 0x80u) {
			i++;
		} else if ((c & 0xE0u) == 0xC0u) {
			if (i + 1 >= s.size() ||
			    (static_cast<unsigned char>(s[i + 1]) & 0xC0u) != 0x80u)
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

void create_tiny_qwen3_dir(const fs::path &dir, bool force_eos_on_second_step, bool json_vocab)
{
	fs::create_directories(dir);
	const uint32_t V = json_vocab ? json_vocab_size() : 48u, D = 64u, FF = 64u, NH = 2u,
		       NKV = 1u, HD = 32u;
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
		emb[0u * D + 0u] = 2.0f;
		emb[1u * D + 0u] = -2.0f;
		head[1u * D + 0u] = 5.0f;
		head[(V - 3u) * D + 0u] = -5.0f;
	}
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, emb);
	add_bf16(ts, "lm_head.weight", {V, D}, head);
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));

	for (uint32_t l = 0; l < 2u; l++) {
		std::string pl = "model.layers." + std::to_string(l) + ".";
		auto wvec = [&](size_t n) {
			return force_eos_on_second_step ? std::vector<float>(n, 0.0f) : rvec(n);
		};
		add_bf16(ts, pl + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, pl + "post_attention_layernorm.weight", {D},
		         std::vector<float>(D, 1.0f));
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
void create_tiny_qwen35_mtp_dir(const fs::path &dir, bool json_vocab)
{
	create_tiny_qwen35_dir(dir, json_vocab);
	/* Rewrite config.json with mtp_num_hidden_layers = 1 and append mtp.* tensors */
	const uint32_t V = json_vocab ? json_vocab_size() : 48u, D = 64u, FF = 64u, NH = 2u,
		       NKV = 1u, HD = 32u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD;
	const uint32_t SINN = SVH * SVD;

	std::mt19937 rng(777u);
	std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
	auto rvec = [&](size_t n) {
		std::vector<float> r(n);
		for (float &x : r)
			x = dist(rng);
		return r;
	};

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3_5";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = 2;
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["tie_word_embeddings"] = true;
	cfg["attn_output_gate"] = true;
	cfg["full_attention_interval"] = 2;
	cfg["linear_conv_kernel_dim"] = 4;
	cfg["linear_num_key_heads"] = static_cast<int64_t>(SKH);
	cfg["linear_num_value_heads"] = static_cast<int64_t>(SVH);
	cfg["linear_key_head_dim"] = static_cast<int64_t>(SKD);
	cfg["linear_value_head_dim"] = static_cast<int64_t>(SVD);
	cfg["mtp_num_hidden_layers"] = 1;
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
	add_bf16(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u},
	         std::vector<float>(SQKV * 4u, 0.1f));
	add_f32(ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f));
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

ServerOptions constrained_server_opts(const fs::path &dir, const char *alias)
{
	ServerOptions s;
	s.host = "127.0.0.1";
	s.port = 0u;
	s.model_alias = alias;
	s.engine.model_path = dir.string();
	s.engine.mode = ExecMode::SingleCpu;
	s.engine.context_len = 4096u;
	s.engine.max_tokens = 64u;
	s.engine.max_batch_size = 4u;
	s.engine.prefill_chunk = 256u;
	s.engine.temperature = 0.0f;
	return s;
}

bool submit_captured(DualGpuEngine &eng, GenerateRequest req, RunCapture &cap)
{
	BatchSubmitItem item{};
	item.req = std::move(req);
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
		cap.rc = rc;
		cap.stats = st;
		cap.err = e;
		cap.done = true;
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
	return submit_captured(eng, std::move(req), cap) && drive_captured(eng, {&cap}) &&
	       cap.rc == 0;
}

/* Forces a scripted token at every step and records the logits row exactly as the engine hands it over. */

EngineOptions sampling_engine_opts(const fs::path &dir, ExecMode mode)
{
	EngineOptions o;
	o.model_path = dir.string();
	o.mode = mode;
	o.context_len = 128u;
	o.prefill_chunk = 8u;
	o.max_batch_size = 2u;
	o.temperature = 0.0f;
	o.dump_logits = true;
	o.prefix_cache_slots = 0u;
	return o;
}

/* Tokens of a decode must differ from `ref` only through the request's own sampling controls. */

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
	float f = 0.0f;
	std::memcpy(&f, &u, 4);
	return f;
}

/*
 * Pooled final hidden state straight from a standalone CPU backend: no engine, no slots, one forward pass.
 * Also checks the backend contract of extract_last_hidden(): the rows are exactly lm_head's input (tied
 * BF16 embedding => logit[v] = dot(row, embed[v])) and extraction leaves the logits path untouched.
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
	const char *const added[] = {"<|im_start|>", "<|im_end|>",  "<think>",
	                             "</think>",     "<tool_call>", "</tool_call>"};
	bool unique = true;
	for (uint32_t i = 0; i < n_pieces; i++)
		unique = id_of.emplace(pieces[i], static_cast<int32_t>(i)).second && unique;
	for (uint32_t i = 0; i < 6u; i++)
		id_of.emplace(added[i], static_cast<int32_t>(n_pieces + i));
	std::vector<int32_t> chain{id_of.at("\n")};
	for (const std::string &s : script) {
		const auto it = id_of.find(s);
		if (it == id_of.end() ||
		    std::find(chain.begin(), chain.end(), it->second) != chain.end())
			unique = false;
		else
			chain.push_back(it->second);
	}
	chain.push_back(id_of.at("<|im_end|>"));
	if (!unique || chain.size() > D) {
		std::fprintf(stderr, "[FAIL] scripted model: every script token must be a distinct "
		                     "vocabulary piece\n");
		g_fails++;
		return false;
	}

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
	write_json_tokenizer(dir, pieces);

	std::vector<float> emb(static_cast<size_t>(V) * D, 0.0f),
		head(static_cast<size_t>(V) * D, 0.0f);
	for (size_t i = 0u; i + 1u < chain.size(); i++) {
		emb[static_cast<size_t>(chain[i]) * D + i] = 4.0f;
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
		add_bf16(ts, pl + "post_attention_layernorm.weight", {D},
		         std::vector<float>(D, 1.0f));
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

bool start_scripted_server(ScriptedServer &s, const fs::path &dir, const char *alias,
                           const std::vector<std::string> &script,
                           const std::vector<std::string> &extra_pieces)
{
	if (!create_scripted_qwen3_dir(dir, script, extra_pieces))
		return false;
	std::string err;
	if (s.srv.start(constrained_server_opts(dir, alias), &err) != 0 ||
	    s.srv.wait_ready(15000u, &err) != 0) {
		std::fprintf(stderr, "[FAIL] scripted server '%s': %s\n", alias, err.c_str());
		g_fails++;
		return false;
	}
	s.port = s.srv.bound_port();
	return true;
}

/* A whole tool call as one vocabulary piece (the Hermes JSON format). */

EngineOptions constrained_mtp_options(const fs::path &mtp_dir)
{
	EngineOptions opts;
	opts.model_path = mtp_dir.string();
	opts.mode = ExecMode::Speculative;
	opts.draft_mode = DraftMode::Mtp;
	opts.target_gpu = GpuChoice::Cpu;
	opts.draft_gpu = GpuChoice::Cpu;
	opts.draft_tokens = 3u;
	opts.wire_f32 = true;
	opts.context_len = 64u;
	opts.prefill_chunk = 4u;
	opts.temperature = 0.0f;
	return opts;
}

/* Constrained requests draft speculatively: one checkpoint per round, rolled back to exactly the emitted tokens. */

} /* namespace cinder::serve_test */
