/*
 * Cinder: tests/test_engine_llama4.cpp
 *
 * Offline unit and CPU reference oracle verification for Meta Llama 4 text
 * (ArchKind::Llama4) and Mistral 3 attention temperature tuning
 * (llama_4_scaling_beta):
 *   1. Golden math: attn_temp_multiplier_f32, swa_min_key_pos (sliding vs.
 *      chunked), ModelConfig iRoPE / interleaved-MoE / temp-tuning helpers.
 *   2. HF & GGUF config parsing (multimodal text_config unwrapping,
 *      no_rope_layers / no_rope_layer_interval, attention_chunk_size,
 *      use_qk_norm, attn_temperature_tuning, moe_layers /
 *      interleave_moe_layer_step, intermediate_size vs intermediate_size_mlp,
 *      Mistral 3 llama_4_scaling_beta & llama_4_scaling object), negative
 *      validation checks, feed_forward.* tensor mapping, transposed HF BF16
 *      [E, in, out] -ENOTSUP guard, multimodal vision-key stripping, Llama 4
 *      tokenizer EOG & chat fallback, and model_fit accounting.
 *   3. End-to-end CpuRefBackend parity across synthetic GGUF (split experts),
 *      HF F32 (fused gate_up_proj + stripped vision_model.*), and HF
 *      switch_mlp checkpoints on an interleaved Maverick-style 4-layer model
 *      (3 chunked RoPE + 1 full NoPE, alternating dense/MoE step=2,
 *      weightless post-RoPE QK-norm, NoPE temperature tuning, pre-expert
 *      sigmoid MoE + shared expert), verifying chunk boundary isolation,
 *      pre-expert vs. post-expert sigmoid equivalence, prefill == decode
 *      exactness, DualGpuEngine modes (SingleCpu, LayerSplit, ExpertSplit,
 *      PrefillDecode, PrefillAccel), RAM + .cpx SSD PrefixCache, and
 *      Mistral 3 all-layer temperature scaling.
 */

#include "backend.h"
#include "gguf.h"
#include "hf_config.h"
#include "json.h"
#include "model_config.h"
#include "model_fit.h"
#include "model_store.h"
#include "model_weight_manifest.h"
#include "quant_format.h"
#include "scheduler.h"
#include "tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
namespace fs = std::filesystem;

namespace
{

int g_failures = 0;

void check_impl(bool cond, const std::string &msg, const char *file, int line)
{
	if (!cond) {
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, msg.c_str());
		g_failures++;
	}
}

#define CHECK(cond, msg) check_impl((cond), (msg), __FILE__, __LINE__)

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		static uint64_t seq = 0u;
		path = fs::temp_directory_path() /
		       ("cinder_llama4_" + std::string(tag) + "_" + std::to_string(::getpid()) +
		        "_" + std::to_string(seq++));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.15f)
{
	std::vector<float> out(n);
	uint64_t st = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) << 17);
	for (size_t i = 0u; i < n; i++) {
		st ^= st >> 12;
		st ^= st << 25;
		st ^= st >> 27;
		const uint64_t r = st * 2685821657736338717ULL;
		const float u = static_cast<float>((r >> 40) & 0xFFFFFFu) / 16777216.0f;
		out[i] = (u * 2.0f - 1.0f) * scale;
	}
	return out;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9f;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

bool write_text_file(const fs::path &p, const std::string &text)
{
	std::ofstream f(p, std::ios::binary);
	if (!f)
		return false;
	f.write(text.data(), static_cast<std::streamsize>(text.size()));
	return static_cast<bool>(f);
}

/* Minimal GGUF v3 writer (F32 tensors). */
class MiniGgufWriter
{
public:
	struct Kv {
		std::string key;
		uint32_t type = 0u;
		std::vector<uint8_t> payload;
	};
	struct Tensor {
		std::string name;
		std::vector<uint64_t> dims;
		uint32_t ggml_type = 0u;
		std::vector<uint8_t> data;
	};

	static void push_u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void push_u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void push_f32(std::vector<uint8_t> &b, float v)
	{
		uint32_t bits = 0u;
		std::memcpy(&bits, &v, 4u);
		push_u32(b, bits);
	}
	static void push_str(std::vector<uint8_t> &b, const std::string &s)
	{
		push_u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}

	void add_u32(const std::string &k, uint32_t v)
	{
		Kv kv{k, 4u, {}};
		push_u32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_f32(const std::string &k, float v)
	{
		Kv kv{k, 6u, {}};
		push_f32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_bool(const std::string &k, bool v)
	{
		Kv kv{k, 7u, {static_cast<uint8_t>(v ? 1u : 0u)}};
		kvs_.push_back(std::move(kv));
	}
	void add_str(const std::string &k, const std::string &v)
	{
		Kv kv{k, 8u, {}};
		push_str(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_u32_array(const std::string &k, const std::vector<uint32_t> &vs)
	{
		Kv kv{k, 9u, {}};
		push_u32(kv.payload, 4u);
		push_u64(kv.payload, vs.size());
		for (uint32_t v : vs)
			push_u32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_str_array(const std::string &k, const std::vector<std::string> &vs)
	{
		Kv kv{k, 9u, {}};
		push_u32(kv.payload, 8u);
		push_u64(kv.payload, vs.size());
		for (const auto &s : vs)
			push_str(kv.payload, s);
		kvs_.push_back(std::move(kv));
	}
	void add_f32_tensor(const std::string &name, const std::vector<uint64_t> &dims,
	                    const std::vector<float> &vals)
	{
		Tensor t{name, dims, 0u, std::vector<uint8_t>(vals.size() * sizeof(float))};
		std::memcpy(t.data.data(), vals.data(), t.data.size());
		tensors_.push_back(std::move(t));
	}

	bool write(const fs::path &path) const
	{
		std::vector<uint8_t> hdr;
		hdr.push_back('G');
		hdr.push_back('G');
		hdr.push_back('U');
		hdr.push_back('F');
		push_u32(hdr, 3u);
		push_u64(hdr, tensors_.size());
		push_u64(hdr, kvs_.size());
		for (const auto &kv : kvs_) {
			push_str(hdr, kv.key);
			push_u32(hdr, kv.type);
			hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
		}
		uint64_t off = 0u;
		for (const auto &t : tensors_) {
			push_str(hdr, t.name);
			push_u32(hdr, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				push_u64(hdr, d);
			push_u32(hdr, t.ggml_type);
			push_u64(hdr, off);
			off += (t.data.size() + 31u) & ~31ULL;
		}
		while ((hdr.size() % 32u) != 0u)
			hdr.push_back(0u);
		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(hdr.data()),
		        static_cast<std::streamsize>(hdr.size()));
		for (const auto &t : tensors_) {
			f.write(reinterpret_cast<const char *>(t.data.data()),
			        static_cast<std::streamsize>(t.data.size()));
			const size_t pad = ((t.data.size() + 31u) & ~31ULL) - t.data.size();
			for (size_t i = 0u; i < pad; i++)
				f.put('\0');
		}
		return static_cast<bool>(f);
	}

private:
	std::vector<Kv> kvs_;
	std::vector<Tensor> tensors_;
};

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void sf_add_f32(std::vector<SfTensor> &v, const std::string &name,
                const std::vector<uint64_t> &shape, const std::vector<float> &vals)
{
	SfTensor t{name, "F32", shape, std::vector<uint8_t>(vals.size() * sizeof(float))};
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	v.push_back(std::move(t));
}

bool write_safetensors(const fs::path &path, const std::vector<SfTensor> &ts)
{
	JsonValue hdr = JsonValue::make_object();
	uint64_t off = 0u;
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
	std::ofstream f(path, std::ios::binary);
	if (!f)
		return false;
	const uint64_t hlen = hs.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
	for (const auto &t : ts)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
		        static_cast<std::streamsize>(t.bytes.size()));
	return static_cast<bool>(f);
}

void write_llama4_tokenizer_json(const fs::path &dir, uint32_t vocab_size)
{
	JsonValue tok_json = JsonValue::make_object();
	JsonValue model = JsonValue::make_object();
	model["type"] = "BPE";
	JsonValue vocab = JsonValue::make_object();
	vocab["<|begin_of_text|>"] = 0;
	vocab["<|end_of_text|>"] = 1;
	vocab["<|eot|>"] = 2;
	vocab["<|eom|>"] = 3;
	vocab["<|header_start|>"] = 4;
	vocab["<|header_end|>"] = 5;
	for (uint32_t i = 6u; i < vocab_size; i++)
		vocab["tok" + std::to_string(i)] = static_cast<int64_t>(i);
	model["vocab"] = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	tok_json["model"] = std::move(model);
	JsonValue added = JsonValue::make_array();
	auto add_sp = [&](int id, const char *s) {
		JsonValue a = JsonValue::make_object();
		a["id"] = id;
		a["content"] = s;
		a["special"] = true;
		added.push_back(std::move(a));
	};
	add_sp(0, "<|begin_of_text|>");
	add_sp(1, "<|end_of_text|>");
	add_sp(2, "<|eot|>");
	add_sp(3, "<|eom|>");
	add_sp(4, "<|header_start|>");
	add_sp(5, "<|header_end|>");
	tok_json["added_tokens"] = std::move(added);
	CHECK(write_text_file(dir / "tokenizer.json", json_stringify(tok_json)),
	      "write llama4 tokenizer.json");
}

void test_llama4_math_and_helpers()
{
	/* 1. Attention temperature multiplier */
	CHECK(std::fabs(attn_temp_multiplier_f32(0u, 0.1f, 8192.0f) - 1.0f) < 1e-6f,
	      "attn_temp pos=0 -> 1.0");
	CHECK(std::fabs(attn_temp_multiplier_f32(8190u, 0.1f, 8192.0f) - 1.0f) < 1e-6f,
	      "attn_temp pos=8190 -> bucket 0 -> 1.0");
	const float expect_b1 = 1.0f + 0.1f * std::log1p(1.0f);
	CHECK(std::fabs(attn_temp_multiplier_f32(8191u, 0.1f, 8192.0f) - expect_b1) < 1e-6f,
	      "attn_temp pos=8191 -> bucket 1 -> 1 + 0.1 * ln(2)");
	const float expect_b8 = 1.0f + 0.1f * std::log1p(8.0f);
	CHECK(std::fabs(attn_temp_multiplier_f32(65535u, 0.1f, 8192.0f) - expect_b8) < 1e-6f,
	      "attn_temp pos=65535 -> bucket 8 -> 1 + 0.1 * ln(9)");
	CHECK(std::fabs(attn_temp_multiplier_f32(10000u, 0.0f, 8192.0f) - 1.0f) < 1e-6f,
	      "attn_temp disabled when scale == 0");
	/* Mistral 3 offset = 0.0f: pos=8191 stays in bucket 0, pos=8192 enters bucket 1 */
	CHECK(std::fabs(attn_temp_multiplier_f32(8191u, 0.1f, 8192.0f, 0.0f) - 1.0f) < 1e-6f,
	      "Mistral 3 attn_temp pos=8191 (offset=0) -> bucket 0 -> 1.0");
	CHECK(std::fabs(attn_temp_multiplier_f32(8192u, 0.1f, 8192.0f, 0.0f) - expect_b1) < 1e-6f,
	      "Mistral 3 attn_temp pos=8192 (offset=0) -> bucket 1 -> 1 + 0.1 * ln(2)");

	/* 2. Sliding vs. chunked lower key bound */
	CHECK(swa_min_key_pos(0u, 4u, false) == 0u, "sliding q=0 W=4 -> 0");
	CHECK(swa_min_key_pos(3u, 4u, false) == 0u, "sliding q=3 W=4 -> 0");
	CHECK(swa_min_key_pos(4u, 4u, false) == 1u, "sliding q=4 W=4 -> 1");
	CHECK(swa_min_key_pos(7u, 4u, false) == 4u, "sliding q=7 W=4 -> 4");
	CHECK(swa_min_key_pos(0u, 4u, true) == 0u, "chunked q=0 W=4 -> 0");
	CHECK(swa_min_key_pos(3u, 4u, true) == 0u, "chunked q=3 W=4 -> 0");
	CHECK(swa_min_key_pos(4u, 4u, true) == 4u, "chunked q=4 W=4 -> 4");
	CHECK(swa_min_key_pos(7u, 4u, true) == 4u, "chunked q=7 W=4 -> 4");
	CHECK(swa_min_key_pos(8u, 4u, true) == 8u, "chunked q=8 W=4 -> 8");
	CHECK(swa_min_key_pos(100u, 0u, true) == 0u, "full attn W=0 -> 0");

	/* 3. ModelConfig helpers for Maverick interleaved dense/MoE + iRoPE */
	ModelConfig cfg{};
	cfg.arch = ArchKind::Llama4;
	cfg.n_layers = 4u;
	cfg.n_experts = 16u;
	cfg.n_experts_used = 1u;
	cfg.layer_use_rope = {1u, 1u, 1u, 0u};
	cfg.layer_is_moe = {0u, 1u, 0u, 1u};
	cfg.qk_norm_weightless = true;
	cfg.attn_temp_scale = 0.1f;
	cfg.attn_temp_floor_scale = 8192.0f;
	cfg.attn_temp_nope_only = true;
	CHECK(cfg.layer_uses_rope(0u) && cfg.layer_uses_rope(2u) && !cfg.layer_uses_rope(3u),
	      "iRoPE layer_uses_rope");
	CHECK(!cfg.is_moe_layer(0u) && cfg.is_moe_layer(1u) && !cfg.is_moe_layer(2u) &&
	              cfg.is_moe_layer(3u),
	      "interleaved is_moe_layer");
	CHECK(cfg.has_any_dense_ffn_layer(), "interleaved MoE has dense FFN layers");
	CHECK(cfg.moe_layer_count() == 2u && cfg.moe_layer_count(2u) == 1u,
	      "interleaved moe_layer_count");
	CHECK(cfg.moe_layer_index(0u) == 0xFFFFFFFFu && cfg.moe_layer_index(1u) == 0u &&
	              cfg.moe_layer_index(2u) == 0xFFFFFFFFu && cfg.moe_layer_index(3u) == 1u,
	      "interleaved moe_layer_index");
	CHECK(!cfg.layer_uses_attn_temp(0u) && !cfg.layer_uses_attn_temp(2u) &&
	              cfg.layer_uses_attn_temp(3u),
	      "NoPE-only attn_temp");
	CHECK(cfg.layer_uses_weightless_qk_norm(0u) && !cfg.layer_uses_weightless_qk_norm(3u),
	      "weightless QK-norm on RoPE layers only");
}

void test_llama4_loaders_validation_tokenizer()
{
	/* 1. Multimodal Llama 4 Maverick HF config.json parsing */
	{
		const char *js = R"({
			"model_type": "llama4",
			"vision_config": {
				"model_type": "llama4_vision_model",
				"hidden_size": 1408,
				"num_hidden_layers": 34
			},
			"text_config": {
				"model_type": "llama4_text",
				"vocab_size": 202048,
				"hidden_size": 5120,
				"intermediate_size": 8192,
				"intermediate_size_mlp": 16384,
				"num_hidden_layers": 4,
				"num_attention_heads": 40,
				"num_key_value_heads": 8,
				"head_dim": 128,
				"max_position_embeddings": 1048576,
				"rms_norm_eps": 1e-5,
				"rope_theta": 500000.0,
				"attention_chunk_size": 8192,
				"no_rope_layer_interval": 4,
				"use_qk_norm": true,
				"attn_temperature_tuning": 4,
				"floor_scale": 8192,
				"attn_scale": 0.1,
				"num_local_experts": 128,
				"num_experts_per_tok": 1,
				"interleave_moe_layer_step": 2,
				"rope_scaling": {
					"rope_type": "llama3",
					"factor": 16.0,
					"low_freq_factor": 1.0,
					"high_freq_factor": 1.0,
					"original_max_position_embeddings": 8192
				}
			}
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(js, root, &err) == 0, "parse Llama 4 Maverick JSON: " + err);
		ModelConfig cfg;
		CHECK(hf_parse_model_config_json(root, cfg, &err) == 0,
		      "hf_parse Llama 4 Maverick: " + err);
		CHECK(cfg.arch == ArchKind::Llama4, "arch == Llama4");
		CHECK(!cfg.rope_neox, "Llama 4 uses interleaved RoPE (rope_neox == false)");
		CHECK(cfg.swa_is_chunked && cfg.qk_norm_weightless && !cfg.has_qk_norm,
		      "chunked SWA & weightless QK-norm flags");
		CHECK(cfg.moe_router_sigmoid && cfg.moe_scale_input && !cfg.norm_topk_prob &&
		              cfg.has_shared_expert,
		      "Llama 4 MoE routing flags");
		CHECK(cfg.d_ff == 16384u && cfg.d_ff_expert == 8192u && cfg.d_ff_shared == 8192u,
		      "intermediate_size_mlp vs intermediate_size");
		CHECK(cfg.layer_uses_rope(0u) && cfg.layer_uses_rope(1u) &&
		              cfg.layer_uses_rope(2u) && !cfg.layer_uses_rope(3u),
		      "no_rope_layer_interval=4");
		CHECK(cfg.layer_sliding_window(0u) == 8192u &&
		              cfg.layer_sliding_window(2u) == 8192u &&
		              cfg.layer_sliding_window(3u) == 0u,
		      "chunk size on RoPE layers, full on NoPE");
		CHECK(!cfg.is_moe_layer(0u) && cfg.is_moe_layer(1u) && !cfg.is_moe_layer(2u) &&
		              cfg.is_moe_layer(3u),
		      "interleave_moe_layer_step=2");
		CHECK(std::fabs(cfg.attn_temp_scale - 0.1f) < 1e-6f &&
		              std::fabs(cfg.attn_temp_floor_scale - 8192.0f) < 1e-3f &&
		              cfg.attn_temp_nope_only,
		      "Llama 4 NoPE temperature tuning");
		CHECK(cfg.rope_scaling.type == RopeScalingType::Llama3, "Llama3 RoPE scaling");

		/* Tensor name mapping for Llama 4 feed_forward.* */
		std::string canon;
		int32_t exp_idx = -1;
		std::string exp_kind;
		uint32_t exp_layer = 99u;
		CHECK(hf_map_to_canonical("layers.0.feed_forward.gate_proj.weight", cfg, canon) &&
		              canon == "blk.0.ffn_gate.weight",
		      "map feed_forward.gate_proj.weight");
		CHECK(hf_map_to_canonical("layers.1.feed_forward.router.weight", cfg, canon) &&
		              canon == "blk.1.ffn_gate_inp.weight",
		      "map feed_forward.router.weight");
		CHECK(hf_map_to_canonical("layers.1.feed_forward.shared_expert.down_proj.weight",
		                          cfg, canon) &&
		              canon == "blk.1.ffn_down_shexp.weight",
		      "map feed_forward.shared_expert.down_proj.weight");
		CHECK(hf_map_to_canonical("layers.1.feed_forward.experts.gate_up_proj", cfg,
		                          canon) &&
		              canon == "blk.1.ffn_gate_up_exps.weight",
		      "map bare feed_forward.experts.gate_up_proj");
		CHECK(hf_map_to_canonical("layers.1.feed_forward.experts.down_proj", cfg, canon) &&
		              canon == "blk.1.ffn_down_exps.weight",
		      "map bare feed_forward.experts.down_proj");
		CHECK(hf_map_to_canonical("layers.1.feed_forward.switch_mlp.up_proj.weight", cfg,
		                          canon) &&
		              canon == "blk.1.ffn_up_exps.weight",
		      "map feed_forward.switch_mlp.up_proj.weight");
		CHECK(hf_map_to_canonical("layers.1.feed_forward.experts.5.gate_up_proj.weight",
		                          cfg, canon, &exp_idx, &exp_kind, &exp_layer) &&
		              canon == "blk.1.ffn_gate_up_exps.weight" && exp_idx == 5 &&
		              exp_kind == "gate_up" && exp_layer == 1u,
		      "map per-expert feed_forward.experts.{e}.gate_up_proj.weight");
		CHECK(hf_is_vision_key("vision_model.patch_embedding.weight") &&
		              hf_is_vision_key("multi_modal_projector.linear_1.weight"),
		      "vision_model & multi_modal_projector recognized as vision keys");
	}

	/* 2. Negative config validation + Mistral 3 llama_4_scaling object */
	{
		JsonValue bad;
		std::string err;
		CHECK(json_parse(R"({
			"model_type": "llama4_text",
			"vocab_size": 1024, "hidden_size": 64, "intermediate_size": 32,
			"num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
			"head_dim": 16, "num_local_experts": 4, "num_experts_per_tok": 1,
			"no_rope_layers": [1, 0]
		})",
		                 bad, &err) == 0,
		      "parse bad no_rope_layers json");
		ModelConfig cfg;
		CHECK(hf_parse_model_config_json(bad, cfg, &err) == -EINVAL,
		      "wrong-length no_rope_layers rejected");

		JsonValue bad_moe;
		CHECK(json_parse(R"({
			"model_type": "llama4_text",
			"vocab_size": 1024, "hidden_size": 64, "intermediate_size": 32,
			"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
			"head_dim": 16, "num_local_experts": 4, "num_experts_per_tok": 1,
			"moe_layers": [0, 5]
		})",
		                 bad_moe, &err) == 0,
		      "parse bad moe_layers json");
		CHECK(hf_parse_model_config_json(bad_moe, cfg, &err) == -EINVAL,
		      "out-of-range moe_layers rejected");

		JsonValue m3;
		CHECK(json_parse(R"({
			"model_type": "mistral3",
			"vocab_size": 32000, "hidden_size": 64, "intermediate_size": 128,
			"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
			"llama_4_scaling": { "beta": 0.12, "original_max_position_embeddings": 16384 }
		})",
		                 m3, &err) == 0,
		      "parse Mistral 3 llama_4_scaling object");
		ModelConfig m3_cfg;
		CHECK(hf_parse_model_config_json(m3, m3_cfg, &err) == 0 &&
		              std::fabs(m3_cfg.attn_temp_scale - 0.12f) < 1e-6f &&
		              std::fabs(m3_cfg.attn_temp_floor_scale - 16384.0f) < 1e-3f &&
		              std::fabs(m3_cfg.attn_temp_pos_offset - 0.0f) < 1e-6f &&
		              !m3_cfg.attn_temp_nope_only && m3_cfg.layer_uses_attn_temp(0u),
		      "Mistral 3 llama_4_scaling configures all-layer temp scaling with offset=0");

		/* Explicit null attention_chunk_size in HF JSON disables chunking (full causal). */
		JsonValue l4_null_chunk;
		CHECK(json_parse(R"({
			"model_type": "llama4_text",
			"vocab_size": 1024, "hidden_size": 64, "intermediate_size": 32,
			"num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
			"head_dim": 16, "num_local_experts": 4, "num_experts_per_tok": 1,
			"attention_chunk_size": null
		})",
		                 l4_null_chunk, &err) == 0,
		      "parse Llama 4 null attention_chunk_size json");
		ModelConfig l4_nc_cfg;
		CHECK(hf_parse_model_config_json(l4_null_chunk, l4_nc_cfg, &err) == 0 &&
		              l4_nc_cfg.sliding_window == 0u && !l4_nc_cfg.has_any_swa() &&
		              std::fabs(l4_nc_cfg.attn_temp_pos_offset - 1.0f) < 1e-6f,
		      "Llama 4 null attention_chunk_size preserves full causal attention");
	}

	/* 2b. GGUF Maverick 128E default use_qk_norm=false, attention.scale isolation,
	 *     attention.rope_pattern + wrong-length rejection, explicit sliding_window=0 */
	{
		TempDir td("gguf_compat");
		auto make_min_gguf = [&](const std::string &fname, uint32_t n_exp,
		                         bool add_bad_rope_pat, bool add_good_rope_pat) {
			MiniGgufWriter w;
			w.add_str("general.architecture", "llama4");
			w.add_u32("llama4.block_count", 4u);
			w.add_u32("llama4.embedding_length", 32u);
			w.add_u32("llama4.feed_forward_length", 32u);
			w.add_u32("llama4.expert_count", n_exp);
			w.add_u32("llama4.expert_used_count", 1u);
			w.add_u32("llama4.expert_feed_forward_length", 16u);
			w.add_u32("llama4.attention.head_count", 2u);
			w.add_u32("llama4.attention.head_count_kv", 2u);
			w.add_u32("llama4.attention.key_length", 16u);
			w.add_u32("llama4.attention.value_length", 16u);
			w.add_u32("llama4.context_length", 64u);
			w.add_f32("llama4.attention.layer_norm_rms_epsilon", 1e-5f);
			w.add_f32("llama4.rope.freq_base", 500000.0f);
			/* Softmax KQ attention.scale must NOT be mistaken for attn_temp_scale. */
			w.add_f32("llama4.attention.scale", 0.25f);
			/* Explicit sliding_window=0 disables chunking instead of reverting to 8192. */
			w.add_u32("llama4.attention.sliding_window", 0u);
			if (add_bad_rope_pat)
				w.add_u32_array("llama4.attention.rope_pattern", {1u, 0u});
			else if (add_good_rope_pat)
				w.add_u32_array("llama4.attention.rope_pattern", {0u, 1u, 0u, 1u});
			w.add_str("tokenizer.ggml.model", "gpt2");
			w.add_str_array("tokenizer.ggml.tokens", {"a", "b", "c", "d"});
			w.add_f32_tensor("token_embd.weight", {32u, 4u},
			                 std::vector<float>(32u * 4u, 0.0f));
			const fs::path p = td.path / fname;
			CHECK(w.write(p), "write " + fname);
			return p;
		};
		std::string err;
		GgufFile g1;
		ModelConfig c1;
		CHECK(g1.open(make_min_gguf("mav128.gguf", 128u, false, true).string(), &err) ==
		                      0 &&
		              g1.parse_model_config(c1, &err) == 0,
		      "parse Maverick 128E GGUF: " + err);
		CHECK(!c1.qk_norm_weightless,
		      "Maverick 128E GGUF defaults qk_norm_weightless=false when omitted");
		CHECK(std::fabs(c1.attn_temp_scale - 0.1f) < 1e-6f &&
		              std::fabs(c1.attn_temp_pos_offset - 1.0f) < 1e-6f,
		      "GGUF attention.scale does not overwrite Llama 4 attn_temp_scale");
		CHECK(c1.sliding_window == 0u && !c1.has_any_swa(),
		      "GGUF explicit llama4.attention.sliding_window=0 stays full causal");
		CHECK(!c1.layer_uses_rope(0u) && c1.layer_uses_rope(1u) &&
		              !c1.layer_uses_rope(2u) && c1.layer_uses_rope(3u),
		      "GGUF llama4.attention.rope_pattern applied");

		GgufFile g2;
		ModelConfig c2;
		CHECK(g2.open(make_min_gguf("badpat.gguf", 16u, true, false).string(), &err) == 0 &&
		              g2.parse_model_config(c2, &err) == -EINVAL,
		      "GGUF wrong-length attention.rope_pattern rejected with -EINVAL");
	}

	/* 3. Transposed HF BF16 [E, in, out] expert guard -> -ENOTSUP (store + manifest) */
	{
		TempDir td("transposed");
		write_text_file(td.path / "config.json", R"({
			"model_type": "llama4_text",
			"vocab_size": 32, "hidden_size": 64, "intermediate_size": 24,
			"num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
			"head_dim": 16, "num_local_experts": 4, "num_experts_per_tok": 1,
			"interleave_moe_layer_step": 1
		})");
		write_llama4_tokenizer_json(td.path, 32u);
		std::vector<SfTensor> ts;
		/* Transposed HF BF16 shape [E=4, d_model=64, 2*d_ff_exp=48] */
		sf_add_f32(ts, "model.layers.0.feed_forward.experts.gate_up_proj", {4u, 64u, 48u},
		           std::vector<float>(4u * 64u * 48u, 0.0f));
		CHECK(write_safetensors(td.path / "model.safetensors", ts),
		      "write transposed safetensors");
		std::unique_ptr<ModelStore> store;
		std::string err;
		const int rc = open_model_store(td.path.string(), store, &err);
		CHECK(rc == -ENOTSUP, "transposed HF Llama 4 experts rejected with -ENOTSUP (rc=" +
		                              std::to_string(rc) + ", err=" + err + ")");
	}

	/* 4. Llama 4 tokenizer EOG (<|eot|>, <|eom|>, <|end_of_text|>) & chat fallback */
	{
		TempDir td("tok");
		write_llama4_tokenizer_json(td.path, 32u);
		Tokenizer tok;
		std::string err;
		CHECK(tok.load_from_hf_json(td.path.string(), &err) == 0,
		      "load Llama 4 tokenizer: " + err);
		CHECK(tok.is_eos(1) && tok.is_eos(2) && tok.is_eos(3),
		      "Llama 4 <|end_of_text|>, <|eot|>, <|eom|> registered as EOG");
		const std::string prompt =
			tok.format_chat_prompt(ArchKind::Llama4, "hi", "be helpful");
		CHECK(prompt == "<|begin_of_text|><|header_start|>system<|header_end|>\n\n"
		                "be helpful<|eot|><|header_start|>user<|header_end|>\n\n"
		                "hi<|eot|><|header_start|>assistant<|header_end|>\n\n",
		      "Llama 4 single-turn chat fallback: " + prompt);

		/* Native Llama 4 builtin fallback must not claim tool support / skew prefix count. */
		JsonValue tools;
		CHECK(json_parse(R"([{"type":"function","function":{"name":"f","parameters":{}}}])",
		                 tools, &err) == 0,
		      "parse dummy tools json");
		std::vector<ChatMessage> msgs;
		ChatMessage sys_m;
		sys_m.role = "system";
		sys_m.content = "be helpful";
		msgs.push_back(sys_m);
		ChatMessage usr_m;
		usr_m.role = "user";
		usr_m.content = "hi";
		msgs.push_back(usr_m);
		size_t sys_segs_no_tools = 0u, sys_segs_with_tools = 0u;
		const auto s0 = tok.render_messages(ArchKind::Llama4, msgs, true, false, nullptr,
		                                    &sys_segs_no_tools);
		const auto s1 = tok.render_messages(ArchKind::Llama4, msgs, true, false, &tools,
		                                    &sys_segs_with_tools);
		CHECK(s0.size() == s1.size() && sys_segs_no_tools == sys_segs_with_tools,
		      "Llama 4 builtin render_messages does not falsely enable tools");
	}
}

/* Synthetic 4-layer Maverick-style Llama 4 model:
 *   Layers 0, 1, 2: RoPE + chunked local attention (chunk_size = 4) + weightless post-RoPE QK-norm
 *   Layer  3:       NoPE + full causal attention + position-dependent temperature tuning (floor=4, scale=0.15)
 *   Layers 0, 2:    Dense SwiGLU FFN (d_ff = 48)
 *   Layers 1, 3:    Interleaved MoE (E=4, top_k=2, d_ff_exp=32, pre-expert sigmoid scaling + shared expert)
 */
struct SynthLlama4 {
	uint32_t n_layers = 4u;
	uint32_t d_model = 64u;
	uint32_t d_ff_dense = 48u;
	uint32_t d_ff_exp = 32u;
	uint32_t n_heads = 4u;
	uint32_t n_kv_heads = 2u;
	uint32_t head_dim = 16u;
	uint32_t n_experts = 4u;
	uint32_t n_experts_used = 2u;
	uint32_t vocab = 32u;
	uint32_t chunk_size = 4u;
	uint32_t max_seq = 128u;
	float floor_scale = 4.0f;
	float attn_scale = 0.15f;

	std::vector<float> emb, out_norm, lm_head;
	struct Layer {
		bool is_moe = false;
		std::vector<float> attn_norm, ffn_norm;
		std::vector<float> wq, wk, wv, wo;
		/* Dense FFN (even layers) */
		std::vector<float> fg, fu, fd;
		/* MoE (odd layers) */
		std::vector<float> router_w;
		std::vector<float> gate_w, up_w, down_w; /* [E, out, in] */
		std::vector<float> sh_gate, sh_up, sh_down;
	};
	std::vector<Layer> layers;

	explicit SynthLlama4(uint32_t seed = 6100u)
	{
		emb = det_weights(static_cast<size_t>(vocab) * d_model, seed + 1u, 0.20f);
		out_norm.assign(d_model, 1.0f);
		lm_head = det_weights(static_cast<size_t>(vocab) * d_model, seed + 2u, 0.20f);
		/* Neutralize EOG rows (1=<|end_of_text|>, 2=<|eot|>, 3=<|eom|>) so decode runs full steps. */
		for (uint32_t eid : {1u, 2u, 3u}) {
			std::fill(lm_head.begin() + static_cast<size_t>(eid) * d_model,
			          lm_head.begin() + static_cast<size_t>(eid + 1u) * d_model, 0.0f);
		}
		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		layers.resize(n_layers);
		for (uint32_t l = 0u; l < n_layers; l++) {
			Layer &lw = layers[l];
			lw.is_moe = (((l + 1u) % 2u) == 0u);
			const uint32_t s = seed + (l + 1u) * 100u;
			lw.attn_norm.assign(d_model, 1.0f);
			lw.ffn_norm.assign(d_model, 1.0f);
			lw.wq = det_weights(static_cast<size_t>(qdim) * d_model, s + 1u, 0.14f);
			lw.wk = det_weights(static_cast<size_t>(kvdim) * d_model, s + 2u, 0.14f);
			lw.wv = det_weights(static_cast<size_t>(kvdim) * d_model, s + 3u, 0.14f);
			lw.wo = det_weights(static_cast<size_t>(d_model) * qdim, s + 4u, 0.14f);
			if (!lw.is_moe) {
				lw.fg = det_weights(static_cast<size_t>(d_ff_dense) * d_model,
				                    s + 10u, 0.12f);
				lw.fu = det_weights(static_cast<size_t>(d_ff_dense) * d_model,
				                    s + 11u, 0.12f);
				lw.fd = det_weights(static_cast<size_t>(d_model) * d_ff_dense,
				                    s + 12u, 0.12f);
			} else {
				lw.router_w = det_weights(static_cast<size_t>(n_experts) * d_model,
				                          s + 20u, 0.35f);
				lw.gate_w = det_weights(static_cast<size_t>(n_experts) * d_ff_exp *
				                                d_model,
				                        s + 21u, 0.12f);
				lw.up_w = det_weights(static_cast<size_t>(n_experts) * d_ff_exp *
				                              d_model,
				                      s + 22u, 0.12f);
				lw.down_w = det_weights(static_cast<size_t>(n_experts) * d_model *
				                                d_ff_exp,
				                        s + 23u, 0.12f);
				lw.sh_gate = det_weights(static_cast<size_t>(d_ff_exp) * d_model,
				                         s + 24u, 0.10f);
				lw.sh_up = det_weights(static_cast<size_t>(d_ff_exp) * d_model,
				                       s + 25u, 0.10f);
				lw.sh_down = det_weights(static_cast<size_t>(d_model) * d_ff_exp,
				                         s + 26u, 0.10f);
			}
		}
	}

	std::vector<float> make_fused_gate_up_exps(const Layer &lw) const
	{
		std::vector<float> out(static_cast<size_t>(n_experts) * 2u * d_ff_exp * d_model);
		for (uint32_t e = 0u; e < n_experts; e++) {
			const size_t e_half = static_cast<size_t>(d_ff_exp) * d_model;
			float *dst = out.data() + static_cast<size_t>(e) * 2u * e_half;
			std::memcpy(dst, lw.gate_w.data() + static_cast<size_t>(e) * e_half,
			            e_half * sizeof(float));
			std::memcpy(dst + e_half, lw.up_w.data() + static_cast<size_t>(e) * e_half,
			            e_half * sizeof(float));
		}
		return out;
	}

	bool write_gguf(const fs::path &path) const
	{
		MiniGgufWriter w;
		w.add_str("general.architecture", "llama4");
		w.add_u32("llama4.block_count", n_layers);
		w.add_u32("llama4.embedding_length", d_model);
		w.add_u32("llama4.feed_forward_length", d_ff_dense);
		w.add_u32("llama4.expert_count", n_experts);
		w.add_u32("llama4.expert_used_count", n_experts_used);
		w.add_u32("llama4.expert_feed_forward_length", d_ff_exp);
		w.add_u32("llama4.expert_shared_feed_forward_length", d_ff_exp);
		w.add_u32("llama4.attention.head_count", n_heads);
		w.add_u32("llama4.attention.head_count_kv", n_kv_heads);
		w.add_u32("llama4.attention.key_length", head_dim);
		w.add_u32("llama4.attention.value_length", head_dim);
		w.add_u32("llama4.attention.chunk_size", chunk_size);
		w.add_u32("llama4.no_rope_layer_step", 4u);
		w.add_bool("llama4.use_qk_norm", true);
		w.add_bool("llama4.attention.use_temperature_tuning", true);
		w.add_f32("llama4.attention.floor_scale", floor_scale);
		w.add_f32("llama4.attention.temperature_scale", attn_scale);
		w.add_u32("llama4.interleave_moe_layer_step", 2u);
		w.add_u32("llama4.context_length", max_seq);
		w.add_f32("llama4.attention.layer_norm_rms_epsilon", 1e-5f);
		w.add_f32("llama4.rope.freq_base", 500000.0f);

		std::vector<std::string> toks(vocab);
		toks[0] = "<|begin_of_text|>";
		toks[1] = "<|end_of_text|>";
		toks[2] = "<|eot|>";
		toks[3] = "<|eom|>";
		toks[4] = "<|header_start|>";
		toks[5] = "<|header_end|>";
		for (uint32_t i = 6u; i < vocab; i++)
			toks[i] = "tok" + std::to_string(i);
		w.add_str("tokenizer.ggml.model", "gpt2");
		w.add_str_array("tokenizer.ggml.tokens", toks);
		w.add_u32("tokenizer.ggml.bos_token_id", 0u);
		w.add_u32("tokenizer.ggml.eos_token_id", 1u);

		const uint64_t qdim = static_cast<uint64_t>(n_heads) * head_dim;
		const uint64_t kvdim = static_cast<uint64_t>(n_kv_heads) * head_dim;
		w.add_f32_tensor("token_embd.weight", {d_model, vocab}, emb);
		w.add_f32_tensor("output_norm.weight", {d_model}, out_norm);
		w.add_f32_tensor("output.weight", {d_model, vocab}, lm_head);
		for (uint32_t l = 0u; l < n_layers; l++) {
			const Layer &lw = layers[l];
			const std::string p = "blk." + std::to_string(l) + ".";
			w.add_f32_tensor(p + "attn_norm.weight", {d_model}, lw.attn_norm);
			w.add_f32_tensor(p + "ffn_norm.weight", {d_model}, lw.ffn_norm);
			w.add_f32_tensor(p + "attn_q.weight", {d_model, qdim}, lw.wq);
			w.add_f32_tensor(p + "attn_k.weight", {d_model, kvdim}, lw.wk);
			w.add_f32_tensor(p + "attn_v.weight", {d_model, kvdim}, lw.wv);
			w.add_f32_tensor(p + "attn_output.weight", {qdim, d_model}, lw.wo);
			if (!lw.is_moe) {
				w.add_f32_tensor(p + "ffn_gate.weight", {d_model, d_ff_dense},
				                 lw.fg);
				w.add_f32_tensor(p + "ffn_up.weight", {d_model, d_ff_dense}, lw.fu);
				w.add_f32_tensor(p + "ffn_down.weight", {d_ff_dense, d_model},
				                 lw.fd);
			} else {
				w.add_f32_tensor(p + "ffn_gate_inp.weight", {d_model, n_experts},
				                 lw.router_w);
				w.add_f32_tensor(p + "ffn_gate_exps.weight",
				                 {d_model, d_ff_exp, n_experts}, lw.gate_w);
				w.add_f32_tensor(p + "ffn_up_exps.weight",
				                 {d_model, d_ff_exp, n_experts}, lw.up_w);
				w.add_f32_tensor(p + "ffn_down_exps.weight",
				                 {d_ff_exp, d_model, n_experts}, lw.down_w);
				w.add_f32_tensor(p + "ffn_gate_shexp.weight", {d_model, d_ff_exp},
				                 lw.sh_gate);
				w.add_f32_tensor(p + "ffn_up_shexp.weight", {d_model, d_ff_exp},
				                 lw.sh_up);
				w.add_f32_tensor(p + "ffn_down_shexp.weight", {d_ff_exp, d_model},
				                 lw.sh_down);
			}
		}
		return w.write(path);
	}

	bool write_hf_dir(const fs::path &dir, bool use_switch_mlp, bool include_vision_keys) const
	{
		fs::create_directories(dir);
		JsonValue tc = JsonValue::make_object();
		tc["model_type"] = "llama4_text";
		tc["vocab_size"] = static_cast<int64_t>(vocab);
		tc["hidden_size"] = static_cast<int64_t>(d_model);
		tc["intermediate_size"] = static_cast<int64_t>(d_ff_exp);
		tc["intermediate_size_mlp"] = static_cast<int64_t>(d_ff_dense);
		tc["num_hidden_layers"] = static_cast<int64_t>(n_layers);
		tc["num_attention_heads"] = static_cast<int64_t>(n_heads);
		tc["num_key_value_heads"] = static_cast<int64_t>(n_kv_heads);
		tc["head_dim"] = static_cast<int64_t>(head_dim);
		tc["max_position_embeddings"] = static_cast<int64_t>(max_seq);
		tc["rms_norm_eps"] = 1e-5;
		tc["rope_theta"] = 500000.0;
		tc["attention_chunk_size"] = static_cast<int64_t>(chunk_size);
		tc["no_rope_layer_interval"] = 4;
		tc["use_qk_norm"] = true;
		tc["attn_temperature_tuning"] = true;
		tc["floor_scale"] = static_cast<double>(floor_scale);
		tc["attn_scale"] = static_cast<double>(attn_scale);
		tc["num_local_experts"] = static_cast<int64_t>(n_experts);
		tc["num_experts_per_tok"] = static_cast<int64_t>(n_experts_used);
		tc["interleave_moe_layer_step"] = 2;

		JsonValue cfg_j = JsonValue::make_object();
		if (include_vision_keys) {
			cfg_j["model_type"] = "llama4";
			cfg_j["text_config"] = std::move(tc);
			JsonValue vc = JsonValue::make_object();
			vc["model_type"] = "llama4_vision_model";
			vc["hidden_size"] = 32;
			cfg_j["vision_config"] = std::move(vc);
		} else {
			cfg_j = std::move(tc);
		}
		if (!write_text_file(dir / "config.json", json_stringify(cfg_j)))
			return false;
		write_llama4_tokenizer_json(dir, vocab);

		const std::string pfx = include_vision_keys ? "language_model.model." : "model.";
		const std::string head_key =
			include_vision_keys ? "language_model.lm_head.weight" : "lm_head.weight";
		const uint64_t qdim = static_cast<uint64_t>(n_heads) * head_dim;
		const uint64_t kvdim = static_cast<uint64_t>(n_kv_heads) * head_dim;

		std::vector<SfTensor> ts;
		sf_add_f32(ts, pfx + "embed_tokens.weight", {vocab, d_model}, emb);
		sf_add_f32(ts, pfx + "norm.weight", {d_model}, out_norm);
		sf_add_f32(ts, head_key, {vocab, d_model}, lm_head);
		if (include_vision_keys) {
			/* Dummy multimodal keys that must be ignored cleanly for text-only loading. */
			sf_add_f32(ts, "vision_model.patch_embedding.weight", {16u, 16u},
			           std::vector<float>(256u, 0.0f));
			sf_add_f32(ts, "multi_modal_projector.linear_1.weight", {d_model, 16u},
			           std::vector<float>(static_cast<size_t>(d_model) * 16u, 0.0f));
		}

		for (uint32_t l = 0u; l < n_layers; l++) {
			const Layer &lw = layers[l];
			const std::string lp = pfx + "layers." + std::to_string(l) + ".";
			sf_add_f32(ts, lp + "input_layernorm.weight", {d_model}, lw.attn_norm);
			sf_add_f32(ts, lp + "post_attention_layernorm.weight", {d_model},
			           lw.ffn_norm);
			sf_add_f32(ts, lp + "self_attn.q_proj.weight", {qdim, d_model}, lw.wq);
			sf_add_f32(ts, lp + "self_attn.k_proj.weight", {kvdim, d_model}, lw.wk);
			sf_add_f32(ts, lp + "self_attn.v_proj.weight", {kvdim, d_model}, lw.wv);
			sf_add_f32(ts, lp + "self_attn.o_proj.weight", {d_model, qdim}, lw.wo);
			if (!lw.is_moe) {
				sf_add_f32(ts, lp + "feed_forward.gate_proj.weight",
				           {d_ff_dense, d_model}, lw.fg);
				sf_add_f32(ts, lp + "feed_forward.up_proj.weight",
				           {d_ff_dense, d_model}, lw.fu);
				sf_add_f32(ts, lp + "feed_forward.down_proj.weight",
				           {d_model, d_ff_dense}, lw.fd);
			} else {
				sf_add_f32(ts, lp + "feed_forward.router.weight",
				           {n_experts, d_model}, lw.router_w);
				if (use_switch_mlp) {
					sf_add_f32(ts,
					           lp + "feed_forward.switch_mlp.gate_proj.weight",
					           {n_experts, d_ff_exp, d_model}, lw.gate_w);
					sf_add_f32(ts,
					           lp + "feed_forward.switch_mlp.up_proj.weight",
					           {n_experts, d_ff_exp, d_model}, lw.up_w);
					sf_add_f32(ts,
					           lp + "feed_forward.switch_mlp.down_proj.weight",
					           {n_experts, d_model, d_ff_exp}, lw.down_w);
				} else {
					const auto gu = make_fused_gate_up_exps(lw);
					sf_add_f32(ts, lp + "feed_forward.experts.gate_up_proj",
					           {n_experts, 2u * d_ff_exp, d_model}, gu);
					sf_add_f32(ts, lp + "feed_forward.experts.down_proj",
					           {n_experts, d_model, d_ff_exp}, lw.down_w);
				}
				sf_add_f32(ts, lp + "feed_forward.shared_expert.gate_proj.weight",
				           {d_ff_exp, d_model}, lw.sh_gate);
				sf_add_f32(ts, lp + "feed_forward.shared_expert.up_proj.weight",
				           {d_ff_exp, d_model}, lw.sh_up);
				sf_add_f32(ts, lp + "feed_forward.shared_expert.down_proj.weight",
				           {d_model, d_ff_exp}, lw.sh_down);
			}
		}
		return write_safetensors(dir / "model.safetensors", ts);
	}
};

std::vector<float> run_cpu_prefill_logits(const ModelStore &store, const ModelConfig &cfg,
                                          const std::vector<int32_t> &toks, uint32_t chunk_sz)
{
	auto cpu = create_cpu_backend();
	CHECK(cpu != nullptr, "create_cpu_backend");
	CHECK(cpu->load_model(store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load_model");
	KvPoolConfig kv{};
	kv.max_seq_len = cfg.max_seq_len;
	kv.max_slots = 1u;
	kv.kv_type_k = KvCacheType::F16;
	kv.kv_type_v = KvCacheType::F16;
	kv.prefill_chunk = chunk_sz;
	CHECK(cpu->alloc_state_paged(kv) == 0, "cpu alloc_state_paged");

	std::vector<float> logits(cfg.vocab_size, 0.0f);
	uint32_t pos = 0u;
	while (pos < toks.size()) {
		const uint32_t n =
			std::min<uint32_t>(chunk_sz, static_cast<uint32_t>(toks.size()) - pos);
		BatchItem bi{0u, pos + n - 1u};
		CHECK(cpu->reserve_batch_kv_blocks(&bi, 1u) == 0, "reserve kv");
		CHECK(cpu->embed_tokens(toks.data() + pos, n) == 0, "embed");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, n) == 0, "run layers");
		if (pos + n == toks.size())
			CHECK(cpu->final_norm_and_lm_head(n, true, logits.data()) == 0, "lm_head");
		pos += n;
	}
	return logits;
}

void test_llama4_cpu_oracle_and_modes()
{
	TempDir td("oracle");
	const SynthLlama4 m(6100u);
	const fs::path gguf_path = td.path / "llama4.gguf";
	const fs::path hf_fused_dir = td.path / "llama4_hf_fused_vl";
	const fs::path hf_switch_dir = td.path / "llama4_hf_switch";
	CHECK(m.write_gguf(gguf_path), "write synthetic Llama 4 GGUF");
	CHECK(m.write_hf_dir(hf_fused_dir, false, true),
	      "write synthetic multimodal Llama 4 HF fused safetensors");
	CHECK(m.write_hf_dir(hf_switch_dir, true, false),
	      "write synthetic Llama 4 HF switch_mlp safetensors");

	std::unique_ptr<ModelStore> s_gguf, s_hf, s_sw;
	ModelConfig c_gguf, c_hf, c_sw;
	std::string err;
	CHECK(open_model_store(gguf_path.string(), s_gguf, &err) == 0 &&
	              s_gguf->parse_model_config(c_gguf, &err) == 0,
	      "open/parse Llama 4 GGUF: " + err);
	CHECK(open_model_store(hf_fused_dir.string(), s_hf, &err) == 0 &&
	              s_hf->parse_model_config(c_hf, &err) == 0,
	      "open/parse Llama 4 HF multimodal: " + err);
	CHECK(!s_hf->has_vision_weights(),
	      "Llama 4 multimodal checkpoint strips vision keys cleanly (text-only)");
	CHECK(open_model_store(hf_switch_dir.string(), s_sw, &err) == 0 &&
	              s_sw->parse_model_config(c_sw, &err) == 0,
	      "open/parse Llama 4 HF switch_mlp: " + err);

	/* ModelFit accounting on interleaved Maverick checkpoint */
	{
		ModelFootprint fp{};
		CHECK(inspect_model_footprint_store(*s_gguf, c_gguf, KvCacheType::F16,
		                                    KvCacheType::F16, fp) == 0,
		      "inspect_model_footprint_store");
		CHECK(std::string(fit_arch_name(c_gguf.arch)) == "llama4", "fit_arch_name llama4");
		CHECK(fp.is_moe && fp.routed_expert_bytes > 0u, "Llama 4 footprint tracks experts");
	}

	/* 12-token prompt crosses 3 chunk boundaries (chunk_size=4) & 3 temp buckets (floor=4). */
	std::vector<int32_t> prompt(12u);
	for (size_t i = 0u; i < prompt.size(); i++)
		prompt[i] = static_cast<int32_t>(6u + (i * 5u + 1u) % (m.vocab - 6u));

	const auto logits_gguf_prefill = run_cpu_prefill_logits(*s_gguf, c_gguf, prompt, 12u);
	const auto logits_gguf_step = run_cpu_prefill_logits(*s_gguf, c_gguf, prompt, 1u);
	const auto logits_hf_fused = run_cpu_prefill_logits(*s_hf, c_hf, prompt, 12u);
	const auto logits_hf_switch = run_cpu_prefill_logits(*s_sw, c_sw, prompt, 12u);

	CHECK(max_abs_diff(logits_gguf_prefill, logits_gguf_step) < 1e-4f,
	      "Llama 4 CPU prefill == step-by-step decode");
	CHECK(max_abs_diff(logits_gguf_prefill, logits_hf_fused) < 1e-4f,
	      "Llama 4 GGUF == HF multimodal fused gate_up_proj");
	CHECK(max_abs_diff(logits_gguf_prefill, logits_hf_switch) < 1e-4f,
	      "Llama 4 GGUF == HF switch_mlp");

	/* Verify chunked attention actually isolates chunk 0 [0..3] from chunk 1 [4..7] on RoPE
	 * layers: on a 1-layer RoPE-only chunked model, changing token 0 must NOT change logits at
	 * pos 4 (whereas sliding window W=4 WOULD see pos 1..4 and NoPE full WOULD see pos 0..4). */
	{
		ModelConfig c_chunk = c_gguf;
		c_chunk.n_layers = 1u;
		c_chunk.layer_use_rope = {1u};
		c_chunk.layer_sliding_windows = {4u};
		c_chunk.layer_is_moe = {0u};
		c_chunk.swa_is_chunked = true;
		std::vector<int32_t> p_a = {6, 7, 8, 9, 10, 11};
		std::vector<int32_t> p_b = {15, 16, 17, 18, 10, 11};
		const auto la = run_cpu_prefill_logits(*s_gguf, c_chunk, p_a, 6u);
		const auto lb = run_cpu_prefill_logits(*s_gguf, c_chunk, p_b, 6u);
		CHECK(max_abs_diff(la, lb) < 1e-5f,
		      "chunked attention isolates chunk [4..5] from chunk [0..3]");

		ModelConfig c_slide = c_chunk;
		c_slide.swa_is_chunked = false;
		const auto sa = run_cpu_prefill_logits(*s_gguf, c_slide, p_a, 6u);
		const auto sb = run_cpu_prefill_logits(*s_gguf, c_slide, p_b, 6u);
		CHECK(max_abs_diff(sa, sb) > 1e-3f,
		      "standard sliding window W=4 attends across pos 2..3 (differs from chunked)");
	}

	/* Verify pre-expert sigmoid scaling differs from post-expert scaling on MoE layers. */
	{
		ModelConfig c_post = c_gguf;
		c_post.moe_scale_input = false;
		const auto lp = run_cpu_prefill_logits(*s_gguf, c_post, prompt, 12u);
		CHECK(max_abs_diff(logits_gguf_prefill, lp) > 1e-3f,
		      "moe_scale_input pre-expert scaling differs measurably from post-expert");
	}

	/* Verify Mistral 3 all-layer temperature scaling (attn_temp_nope_only = false) affects
	 * RoPE layers at pos >= floor_scale and matches prefill == step-by-step decode. */
	{
		ModelConfig c_m3 = c_gguf;
		c_m3.n_layers = 1u;
		c_m3.layer_use_rope = {1u};
		c_m3.layer_sliding_windows = {0u};
		c_m3.layer_is_moe = {0u};
		c_m3.swa_is_chunked = false;
		c_m3.attn_temp_nope_only = false;
		c_m3.attn_temp_scale = 0.25f;
		c_m3.attn_temp_floor_scale = 4.0f;
		const auto m3_pre = run_cpu_prefill_logits(*s_gguf, c_m3, prompt, 12u);
		const auto m3_stp = run_cpu_prefill_logits(*s_gguf, c_m3, prompt, 1u);
		CHECK(max_abs_diff(m3_pre, m3_stp) < 1e-4f,
		      "Mistral 3 all-layer attn_temp prefill == step decode");
		ModelConfig c_m3_off = c_m3;
		c_m3_off.attn_temp_scale = 0.0f;
		const auto m3_off = run_cpu_prefill_logits(*s_gguf, c_m3_off, prompt, 12u);
		CHECK(max_abs_diff(m3_pre, m3_off) > 1e-3f,
		      "Mistral 3 all-layer attn_temp actively scales Q at pos >= floor_scale");
	}

	/* DualGpuEngine end-to-end modes + RAM / .cpx SSD PrefixCache on multimodal HF dir */
	std::vector<int32_t> p1(24u), p2(24u), p3(24u);
	for (size_t i = 0u; i < 24u; i++)
		p1[i] = static_cast<int32_t>(6u + (i * 3u + 2u) % (m.vocab - 6u));
	p2 = p1;
	p3 = p1;
	for (size_t i = 16u; i < 24u; i++) {
		p2[i] = static_cast<int32_t>(6u + (i * 7u + 1u) % (m.vocab - 6u));
		p3[i] = static_cast<int32_t>(6u + (i * 11u + 3u) % (m.vocab - 6u));
	}

	EngineOptions base{};
	base.model_path = hf_fused_dir.string();
	base.mode = ExecMode::SingleCpu;
	base.context_len = 128u;
	base.prefill_chunk = 16u;
	base.prefix_cache_slots = 0u;
	base.temperature = 0.0f;

	RunStats ref_p1, ref_p2, ref_p3;
	{
		DualGpuEngine eng;
		CHECK(eng.init(base, &err) == 0 &&
		              eng.generate(p1, 5u, ref_p1, nullptr, &err) == 0 &&
		              eng.generate(p2, 5u, ref_p2, nullptr, &err) == 0 &&
		              eng.generate(p3, 5u, ref_p3, nullptr, &err) == 0,
		      "Llama 4 SingleCpu baseline: " + err);
		CHECK(ref_p1.generated_ids.size() == 5u, "Llama 4 generated 5 tokens");
	}
	{
		EngineOptions ls = base;
		ls.mode = ExecMode::LayerSplit;
		ls.first_gpu = GpuChoice::Cpu;
		ls.second_gpu = GpuChoice::Cpu;
		ls.split_layer = 2u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(ls, &err) == 0 && eng.generate(p1, 5u, st, nullptr, &err) == 0,
		      "Llama 4 LayerSplit: " + err);
		CHECK(st.generated_ids == ref_p1.generated_ids,
		      "Llama 4 LayerSplit matches SingleCpu");
	}
	{
		EngineOptions es = base;
		es.mode = ExecMode::ExpertSplit;
		es.first_gpu = GpuChoice::Cpu;
		es.second_gpu = GpuChoice::Cpu;
		es.expert_ratio = 0.5f;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(es, &err) == 0 && eng.generate(p1, 5u, st, nullptr, &err) == 0,
		      "Llama 4 ExpertSplit (interleaved dense/MoE): " + err);
		CHECK(st.generated_ids == ref_p1.generated_ids,
		      "Llama 4 ExpertSplit matches SingleCpu");
	}
	{
		EngineOptions pd = base;
		pd.mode = ExecMode::PrefillDecode;
		pd.prefill_gpu = GpuChoice::Cpu;
		pd.decode_gpu = GpuChoice::Cpu;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pd, &err) == 0 && eng.generate(p1, 5u, st, nullptr, &err) == 0,
		      "Llama 4 PrefillDecode: " + err);
		CHECK(st.generated_ids == ref_p1.generated_ids,
		      "Llama 4 PrefillDecode matches SingleCpu");
	}
	{
		EngineOptions pa = base;
		pa.mode = ExecMode::PrefillAccel;
		pa.prefill_gpu = GpuChoice::Cpu;
		pa.decode_gpu = GpuChoice::Cpu;
		pa.split_layer = 2u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pa, &err) == 0 && eng.generate(p1, 5u, st, nullptr, &err) == 0,
		      "Llama 4 PrefillAccel: " + err);
		CHECK(st.generated_ids == ref_p1.generated_ids,
		      "Llama 4 PrefillAccel matches SingleCpu");
	}

	const fs::path cache_dir = td.path / "cpx_cache";
	EngineOptions cached = base;
	cached.prefix_cache_slots = 4u;
	cached.prefix_cache_disk_mb = 32u;
	cached.prefix_cache_dir = cache_dir.string();
	{
		DualGpuEngine eng1;
		CHECK(eng1.init(cached, &err) == 0, "Llama 4 PrefixCache eng1 init: " + err);
		GenerateRequest req1{};
		req1.prompt_ids = p1;
		req1.max_tokens = 2u;
		req1.prefix_checkpoint_pos = 16u;
		RunStats st1, st_ram;
		CHECK(eng1.generate(req1, st1, nullptr, &err) == 0, "Llama 4 cold p1");
		CHECK(eng1.generate(p2, 5u, st_ram, nullptr, &err) == 0, "Llama 4 RAM hit p2");
		CHECK(st_ram.prefix_cache_hit && st_ram.cached_prompt_tokens == 16u,
		      "Llama 4 RAM prefix cache hit 16 tokens");
		CHECK(st_ram.generated_ids == ref_p2.generated_ids,
		      "Llama 4 RAM prefix cache matches SingleCpu");
		eng1.shutdown();
	}
	{
		DualGpuEngine eng2;
		CHECK(eng2.init(cached, &err) == 0, "Llama 4 PrefixCache eng2 init: " + err);
		RunStats st_ssd;
		CHECK(eng2.generate(p3, 5u, st_ssd, nullptr, &err) == 0, "Llama 4 SSD hit p3");
		CHECK(st_ssd.prefix_cache_hit && st_ssd.cached_prompt_tokens == 16u,
		      "Llama 4 .cpx SSD prefix cache hit 16 tokens");
		CHECK(eng2.prefix_cache_stats().disk_hits > 0u, "Llama 4 .cpx disk_hits > 0");
		CHECK(st_ssd.generated_ids == ref_p3.generated_ids,
		      "Llama 4 .cpx SSD prefix cache matches SingleCpu");
	}
}

} /* namespace */

int main()
{
	test_llama4_math_and_helpers();
	test_llama4_loaders_validation_tokenizer();
	test_llama4_cpu_oracle_and_modes();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_llama4: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_llama4: ALL PASS\n");
	return 0;
}
