/*
 * Cinder Workstream 1: tests/scripted_qwen3_synth.h
 *
 * Synthesizes a tiny Qwen3 safetensors checkpoint whose greedy output is a fixed token script, whatever the
 * prompt (see create_scripted_qwen3_dir). Lets the HTTP tests drive cinder-serve deterministically.
 */
#ifndef CINDER_TESTS_SCRIPTED_QWEN3_SYNTH_H
#define CINDER_TESTS_SCRIPTED_QWEN3_SYNTH_H

#include "base/json.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace scripted_synth
{

namespace fs = std::filesystem;
using cinder::json_stringify;
using cinder::JsonValue;

inline uint16_t f32_to_bf16(float f)
{
	uint32_t u = 0;
	std::memcpy(&u, &f, 4);
	return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline void write_text(const fs::path &p, const std::string &s)
{
	std::ofstream f(p, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

struct SfT {
	std::string name, dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

inline void add_bf16(std::vector<SfT> &v, const std::string &name,
                     const std::vector<uint64_t> &shape, const std::vector<float> &vals)
{
	SfT t{name, "BF16", shape, std::vector<uint8_t>(vals.size() * 2u)};
	for (size_t i = 0; i < vals.size(); i++) {
		uint16_t b = f32_to_bf16(vals[i]);
		std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
	}
	v.push_back(std::move(t));
}

inline void add_f32(std::vector<SfT> &v, const std::string &name,
                    const std::vector<uint64_t> &shape, const std::vector<float> &vals)
{
	SfT t{name, "F32", shape, std::vector<uint8_t>(vals.size() * 4u)};
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	v.push_back(std::move(t));
}

inline void write_sf(const fs::path &p, const std::vector<SfT> &ts)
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
inline std::string gpt2_spell(std::string_view s)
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
inline const std::vector<std::string> &json_vocab_pieces()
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
inline uint32_t json_vocab_size()
{
	return static_cast<uint32_t>(json_vocab_pieces().size()) + 6u;
}

inline void write_json_tokenizer(const fs::path &dir,
                                 const std::vector<std::string> &pieces = json_vocab_pieces())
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

/*
 * A tiny Qwen3 whose greedy output is a fixed token script, whatever the prompt: every attention / MLP weight is
 * zero, so the hidden state of a position is the embedding of its token, and lm_head sends the embedding of each
 * token of the chain  "\n" (the last prompt token of a chat turn) -> script[0] -> ... -> script[n-1] -> <|im_end|>
 * to the next one. Script tokens must be distinct vocabulary pieces: single characters, added tokens such as
 * "<think>", or extra pieces (multi-character tokens the model can emit but the tokenizer never produces from
 * text). A grammar mask overrides the script, so scripted models serve unconstrained requests.
 */
inline bool create_scripted_qwen3_dir(const fs::path &dir, const std::vector<std::string> &script,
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

} /* namespace scripted_synth */

#endif /* CINDER_TESTS_SCRIPTED_QWEN3_SYNTH_H */
