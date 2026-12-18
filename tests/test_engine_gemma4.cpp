/*
 * Cinder: tests/test_engine_gemma4.cpp
 *
 * Offline unit and CPU reference oracle verification for Google Gemma 4 text
 * (ArchKind::Gemma4):
 *   1. Proportional RoPE (partial_rotary_factor denominator = full head_dim &
 *      GGUF rope_freqs_factors parity) and ModelConfig per-layer geometry /
 *      KV-sharing / parallel-MoE / token-PLE helpers.
 *   2. HF & GGUF config parsing (E2B/E4B, 26B-A4B MoE, 31B Dense, multimodal
 *      text_config unwrapping, negative validation, vision/audio key stripping,
 *      <turn|> EOG & <|turn> chat fallback, model_fit VRAM accounting and
 *      LayerSplit KV-sharing boundary clamping).
 *   3. End-to-end CpuRefBackend parity on synthetic E2B/E4B (heterogeneous
 *      head_dim/n_kv_heads, attention_k_eq_v, weightless v_norm, cross-layer
 *      KV sharing, double-wide MLP, stateless token PLE, layer_scalar, final
 *      logit softcapping) across GGUF vs. HF, prefill vs. decode, batched
 *      decode, SingleCpu / LayerSplit (valid + -EINVAL invalid) / PrefillDecode
 *      / PrefillAccel, and RAM + .cpx SSD PrefixCache.
 *   4. End-to-end CpuRefBackend parity on synthetic 26B-A4B (parallel dense
 *      GeGLU + routed GeGLU MoE, Gemma4TextRouter unit-RMS + router_scale +
 *      per_expert_scale, post_ffw_norm_{1,2}, attention_k_eq_v, layer_scalar)
 *      across GGUF vs. HF, SingleCpu / LayerSplit / ExpertSplit / PrefillDecode
 *      / PrefillAccel, and Cinder Scope routing capture.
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
#include "rope_math.h"
#include "scheduler.h"
#include "scope_types.h"
#include "tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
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
		       ("cinder_gemma4_" + std::string(tag) + "_" + std::to_string(::getpid()) +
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

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.14f)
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

std::vector<float> det_pos_weights(size_t n, uint32_t seed, float lo = 0.7f, float hi = 1.3f)
{
	std::vector<float> v = det_weights(n, seed, 1.0f);
	for (float &x : v)
		x = lo + (x * 0.5f + 0.5f) * (hi - lo);
	return v;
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
		uint32_t u = 0u;
		std::memcpy(&u, &v, 4u);
		push_u32(b, u);
	}
	static void push_str(std::vector<uint8_t> &b, const std::string &s)
	{
		push_u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}

	void add_string(const std::string &k, const std::string &v)
	{
		Kv kv{k, 8u, {}};
		push_str(kv.payload, v);
		kvs_.push_back(std::move(kv));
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
		Kv kv{k, 7u, {}};
		kv.payload.push_back(v ? 1u : 0u);
		kvs_.push_back(std::move(kv));
	}
	void add_u32_array(const std::string &k, const std::vector<uint32_t> &arr)
	{
		Kv kv{k, 9u, {}};
		push_u32(kv.payload, 4u);
		push_u64(kv.payload, arr.size());
		for (uint32_t v : arr)
			push_u32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_bool_array(const std::string &k, const std::vector<bool> &arr)
	{
		Kv kv{k, 9u, {}};
		push_u32(kv.payload, 7u);
		push_u64(kv.payload, arr.size());
		for (bool v : arr)
			kv.payload.push_back(v ? 1u : 0u);
		kvs_.push_back(std::move(kv));
	}
	void add_str_array(const std::string &k, const std::vector<std::string> &arr)
	{
		Kv kv{k, 9u, {}};
		push_u32(kv.payload, 8u);
		push_u64(kv.payload, arr.size());
		for (const auto &s : arr)
			push_str(kv.payload, s);
		kvs_.push_back(std::move(kv));
	}
	void add_f32_tensor(const std::string &name, const std::vector<uint64_t> &dims,
	                    const std::vector<float> &vals)
	{
		Tensor t;
		t.name = name;
		t.dims = dims;
		t.ggml_type = 0u; /* F32 */
		t.data.resize(vals.size() * sizeof(float));
		std::memcpy(t.data.data(), vals.data(), t.data.size());
		tensors_.push_back(std::move(t));
	}

	bool write(const fs::path &path) const
	{
		std::vector<uint8_t> hdr;
		hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
		push_u32(hdr, 3u);
		push_u64(hdr, tensors_.size());
		push_u64(hdr, kvs_.size());
		for (const auto &kv : kvs_) {
			push_str(hdr, kv.key);
			push_u32(hdr, kv.type);
			hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
		}

		constexpr uint64_t kAlign = 32u;
		std::vector<uint64_t> offsets(tensors_.size(), 0u);
		uint64_t cur = 0u;
		for (size_t i = 0u; i < tensors_.size(); i++) {
			cur = (cur + kAlign - 1u) & ~(kAlign - 1u);
			offsets[i] = cur;
			cur += tensors_[i].data.size();
		}
		for (size_t i = 0u; i < tensors_.size(); i++) {
			const auto &t = tensors_[i];
			push_str(hdr, t.name);
			push_u32(hdr, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				push_u64(hdr, d);
			push_u32(hdr, t.ggml_type);
			push_u64(hdr, offsets[i]);
		}
		while ((hdr.size() % kAlign) != 0u)
			hdr.push_back(0u);

		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(hdr.data()),
		        static_cast<std::streamsize>(hdr.size()));
		uint64_t written = 0u;
		for (size_t i = 0u; i < tensors_.size(); i++) {
			while (written < offsets[i]) {
				char z = 0;
				f.write(&z, 1);
				written++;
			}
			f.write(reinterpret_cast<const char *>(tensors_[i].data.data()),
			        static_cast<std::streamsize>(tensors_[i].data.size()));
			written += tensors_[i].data.size();
		}
		return static_cast<bool>(f);
	}

private:
	std::vector<Kv> kvs_;
	std::vector<Tensor> tensors_;
};

/* Minimal single-file safetensors writer (F32 tensors). */
class MiniSafetensorsWriter
{
public:
	struct Entry {
		std::string name;
		std::vector<uint64_t> shape;
		std::vector<float> data;
	};

	void add_f32(const std::string &name, const std::vector<uint64_t> &shape,
	             const std::vector<float> &vals)
	{
		entries_.push_back(Entry{name, shape, vals});
	}

	bool write(const fs::path &path) const
	{
		JsonValue hdr = JsonValue::make_object();
		uint64_t off = 0u;
		for (const auto &e : entries_) {
			const uint64_t nb = e.data.size() * sizeof(float);
			JsonValue obj = JsonValue::make_object();
			obj["dtype"] = std::string("F32");
			JsonValue sh = JsonValue::make_array();
			for (uint64_t d : e.shape)
				sh.push_back(static_cast<int64_t>(d));
			obj["shape"] = std::move(sh);
			JsonValue offs = JsonValue::make_array();
			offs.push_back(static_cast<int64_t>(off));
			offs.push_back(static_cast<int64_t>(off + nb));
			obj["data_offsets"] = std::move(offs);
			hdr[e.name] = std::move(obj);
			off += nb;
		}
		std::string hdr_str = json_stringify(hdr);
		while ((hdr_str.size() % 8u) != 0u)
			hdr_str.push_back(' ');
		uint64_t hdr_len = hdr_str.size();

		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(&hdr_len), 8);
		f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
		for (const auto &e : entries_) {
			f.write(reinterpret_cast<const char *>(e.data.data()),
			        static_cast<std::streamsize>(e.data.size() * sizeof(float)));
		}
		return static_cast<bool>(f);
	}

private:
	std::vector<Entry> entries_;
};

std::string make_gemma4_tokenizer_json(uint32_t vocab_size)
{
	JsonValue root = JsonValue::make_object();
	root["version"] = std::string("1.0");
	JsonValue model = JsonValue::make_object();
	model["type"] = std::string("BPE");
	JsonValue vocab = JsonValue::make_object();
	vocab["<bos>"] = 0;
	vocab["<eos>"] = 1;
	vocab["<|turn>"] = 2;
	vocab["<turn|>"] = 3;
	for (uint32_t i = 4u; i < vocab_size; i++)
		vocab["t" + std::to_string(i)] = static_cast<int64_t>(i);
	model["vocab"] = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	root["model"] = std::move(model);
	JsonValue added = JsonValue::make_array();
	const char *specials[] = {"<bos>", "<eos>", "<|turn>", "<turn|>"};
	for (uint32_t i = 0u; i < 4u; i++) {
		JsonValue tok = JsonValue::make_object();
		tok["id"] = static_cast<int64_t>(i);
		tok["content"] = std::string(specials[i]);
		tok["special"] = true;
		added.push_back(std::move(tok));
	}
	root["added_tokens"] = std::move(added);
	return json_stringify(root);
}

/* -------------------------------------------------------------------------- */
/* Test 1: Proportional RoPE & ModelConfig helpers                            */
/* -------------------------------------------------------------------------- */

void test_proportional_rope_and_config_helpers()
{
	/* Proportional RoPE: head_dim=512, theta=1e6, partial_rotary_factor=0.25 -> 64 active, 192 zeros. */
	RopeScalingParams rs{};
	rs.type = RopeScalingType::Proportional;
	rs.partial_rotary_factor = 0.25f;
	std::vector<float> inv_prf;
	float mscale = 0.0f;
	CHECK(compute_rope_inv_freq(512u, 1000000.0f, rs, inv_prf, mscale) == 0,
	      "proportional RoPE compute succeeds");
	CHECK(inv_prf.size() == 256u, "proportional RoPE table has 256 entries for hd=512");
	CHECK(std::fabs(mscale - 1.0f) < 1e-6f, "proportional RoPE mscale == 1.0");
	for (uint32_t i = 0u; i < 64u; i++) {
		const float expect = static_cast<float>(
			1.0 / std::pow(1000000.0, 2.0 * static_cast<double>(i) / 512.0));
		CHECK(std::fabs(inv_prf[i] - expect) < 1e-6f,
		      "proportional RoPE uses full head_dim denominator");
	}
	for (uint32_t i = 64u; i < 256u; i++)
		CHECK(inv_prf[i] == 0.0f, "proportional RoPE zeroes upper tail");

	/* Equivalent GGUF rope_freqs.weight factors (1.0 for active, +inf for zeroed tail). */
	RopeScalingParams rs_gguf{};
	rs_gguf.type = RopeScalingType::Proportional;
	rs_gguf.rope_freqs_factors.assign(256u, std::numeric_limits<float>::infinity());
	for (uint32_t i = 0u; i < 64u; i++)
		rs_gguf.rope_freqs_factors[i] = 1.0f;
	std::vector<float> inv_gguf;
	CHECK(compute_rope_inv_freq(512u, 1000000.0f, rs_gguf, inv_gguf, mscale) == 0,
	      "GGUF rope_freqs_factors proportional RoPE succeeds");
	CHECK(max_abs_diff(inv_prf, inv_gguf) < 1e-7f,
	      "GGUF rope_freqs_factors matches partial_rotary_factor exactly");

	/* Invalid proportional parameters rejected. */
	RopeScalingParams bad{};
	bad.type = RopeScalingType::Proportional;
	bad.partial_rotary_factor = 0.0f;
	std::vector<float> tmp;
	CHECK(compute_rope_inv_freq(512u, 1000000.0f, bad, tmp, mscale) == -EINVAL,
	      "zero partial_rotary_factor rejected");
	bad.partial_rotary_factor = 1.5f;
	CHECK(compute_rope_inv_freq(512u, 1000000.0f, bad, tmp, mscale) == -EINVAL,
	      "> 1.0 partial_rotary_factor rejected");

	/* ModelConfig helpers. */
	ModelConfig cfg{};
	cfg.arch = ArchKind::Gemma4;
	cfg.n_layers = 6u;
	cfg.head_dim = 16u;
	cfg.n_kv_heads = 2u;
	cfg.d_ff = 12u;
	cfg.layer_sliding_windows = {4u, 4u, 0u, 4u, 4u, 0u};
	cfg.layer_head_dims = {8u, 8u, 16u, 8u, 8u, 16u};
	cfg.layer_n_kv_heads = {2u, 2u, 1u, 2u, 2u, 1u};
	cfg.layer_d_ff = {12u, 12u, 12u, 12u, 24u, 24u};
	cfg.layer_kv_source = {-1, -1, -1, -1, 3, 2};
	cfg.attention_k_eq_v = true;
	cfg.gemma4_ple_dim = 8u;

	CHECK(cfg.head_dim_for_layer(0u) == 8u && cfg.head_dim_for_layer(2u) == 16u,
	      "head_dim_for_layer per-layer lookup");
	CHECK(cfg.n_kv_heads_for_layer(0u) == 2u && cfg.n_kv_heads_for_layer(2u) == 1u,
	      "n_kv_heads_for_layer per-layer lookup");
	CHECK(cfg.d_ff_for_layer(3u) == 12u && cfg.d_ff_for_layer(4u) == 24u,
	      "d_ff_for_layer double-wide lookup");
	CHECK(cfg.layer_owns_kv(3u) && !cfg.layer_owns_kv(4u) && cfg.kv_source_layer(5u) == 2,
	      "kv_source_layer & layer_owns_kv");
	CHECK(cfg.has_kv_sharing() && cfg.first_kv_producer_layer() == 2u,
	      "first_kv_producer_layer == 2");
	CHECK(!cfg.layer_k_eq_v(0u) && cfg.layer_k_eq_v(2u) && !cfg.layer_k_eq_v(5u),
	      "layer_k_eq_v true only on unshared global layers");
	CHECK(cfg.max_head_dim() == 16u && cfg.max_n_kv_heads() == 2u && cfg.max_d_ff() == 24u,
	      "max_head_dim / max_n_kv_heads / max_d_ff");
	CHECK(cfg.has_gemma4_ple() && cfg.needs_ple_tokens() && !cfg.has_ple(),
	      "has_gemma4_ple distinct from Qwen4 stateful has_ple");

	ModelConfig moe_cfg{};
	moe_cfg.n_layers = 4u;
	moe_cfg.n_experts = 4u;
	moe_cfg.n_experts_used = 2u;
	moe_cfg.moe_parallel_dense = true;
	CHECK(moe_cfg.has_any_dense_ffn_layer(),
	      "has_any_dense_ffn_layer true under moe_parallel_dense");
}

/* -------------------------------------------------------------------------- */
/* Test 2: HF Config Parsing, Negative Checks, Tokenizer & model_fit          */
/* -------------------------------------------------------------------------- */

void test_hf_config_tokenizer_and_fit()
{
	/* 2a: Multimodal Gemma 4 E2B/E4B config.json */
	const std::string e2b_json = R"({
		"model_type": "gemma4",
		"text_config": {
			"model_type": "gemma4_text",
			"vocab_size": 32,
			"hidden_size": 16,
			"intermediate_size": 12,
			"num_hidden_layers": 6,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"num_global_key_value_heads": 1,
			"head_dim": 8,
			"global_head_dim": 16,
			"sliding_window": 4,
			"layer_types": ["sliding_attention", "sliding_attention", "full_attention",
			                "sliding_attention", "sliding_attention", "full_attention"],
			"attention_k_eq_v": true,
			"num_kv_shared_layers": 2,
			"use_double_wide_mlp": true,
			"hidden_size_per_layer_input": 8,
			"vocab_size_per_layer_input": 32,
			"final_logit_softcapping": 30.0,
			"max_position_embeddings": 128,
			"rms_norm_eps": 1e-6,
			"rope_parameters": {
				"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
				"full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0,
				                   "partial_rotary_factor": 0.25}
			}
		}
	})";
	JsonValue j;
	std::string err;
	CHECK(json_parse(e2b_json, j, &err) == 0, "parse E2B JSON: " + err);
	ModelConfig cfg{};
	CHECK(hf_parse_model_config_json(j, cfg, &err) == 0, "hf_parse_config E2B: " + err);
	CHECK(cfg.arch == ArchKind::Gemma4, "E2B arch == Gemma4");
	CHECK(cfg.tied_embeddings, "Gemma 4 tied_embeddings defaults true");
	CHECK(cfg.has_post_norms && cfg.has_qk_norm && cfg.has_v_norm_weightless,
	      "Gemma 4 post_norms / qk_norm / v_norm_weightless");
	CHECK(std::fabs(cfg.attn_scale_override - 1.0f) < 1e-6f,
	      "Gemma 4 attn_scale_override == 1.0");
	CHECK(std::fabs(cfg.embed_scale - 4.0f) < 1e-6f, "Gemma 4 embed_scale == sqrt(16)");
	CHECK(cfg.ffn_act == FfnActivation::GeGluTanh, "Gemma 4 GeGluTanh");
	CHECK(cfg.head_dim_for_layer(0u) == 8u && cfg.head_dim_for_layer(2u) == 16u,
	      "E2B heterogeneous head_dim");
	CHECK(cfg.n_kv_heads_for_layer(0u) == 2u && cfg.n_kv_heads_for_layer(2u) == 1u,
	      "E2B heterogeneous n_kv_heads");
	CHECK(cfg.kv_source_layer(4u) == 3 && cfg.kv_source_layer(5u) == 2,
	      "E2B cross-layer KV sharing mapping");
	CHECK(cfg.d_ff_for_layer(3u) == 12u && cfg.d_ff_for_layer(4u) == 24u,
	      "E2B double-wide MLP on shared layers");
	CHECK(cfg.gemma4_ple_dim == 8u && cfg.gemma4_ple_vocab_size == 32u,
	      "E2B token PLE dimensions");
	CHECK(cfg.rope_scaling.type == RopeScalingType::Proportional &&
	              std::fabs(cfg.rope_scaling.partial_rotary_factor - 0.25f) < 1e-6f,
	      "E2B proportional RoPE");
	CHECK(std::fabs(cfg.rope_theta - 1000000.0f) < 1.0f &&
	              std::fabs(cfg.rope_theta_local - 10000.0f) < 1.0f,
	      "E2B global/local rope_theta");
	CHECK(!hf_is_zero_centered_norm(ArchKind::Gemma4, "output_norm.weight"),
	      "Gemma 4 uses standard RMSNorm (no +1.0)");

	/* 2b: 26B-A4B MoE & 31B Dense (enable_moe_block: false) */
	const std::string moe_json = R"({
		"model_type": "gemma4_text",
		"vocab_size": 32, "hidden_size": 16, "intermediate_size": 12,
		"num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
		"num_global_key_value_heads": 1, "head_dim": 8, "global_head_dim": 16,
		"sliding_window": 4, "attention_k_eq_v": true,
		"enable_moe_block": true, "num_experts": 4, "top_k_experts": 2,
		"moe_intermediate_size": 10, "max_position_embeddings": 128,
		"rope_parameters": {
			"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
			"full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0,
			                   "partial_rotary_factor": 0.25}
		}
	})";
	CHECK(json_parse(moe_json, j, &err) == 0, "parse 26B JSON");
	ModelConfig moe_cfg{};
	CHECK(hf_parse_model_config_json(j, moe_cfg, &err) == 0, "hf_parse_config 26B: " + err);
	CHECK(moe_cfg.is_moe() && moe_cfg.n_experts == 4u && moe_cfg.n_experts_used == 2u &&
	              moe_cfg.d_ff_expert == 10u,
	      "26B MoE dims");
	CHECK(moe_cfg.moe_parallel_dense && moe_cfg.moe_router_rms_scale &&
	              moe_cfg.moe_ffn_act == FfnActivation::GeGluTanh,
	      "26B parallel dense + router_rms_scale + GeGluTanh");
	/* Default 5:1 pattern forces last layer (index 3) to full_attention. */
	CHECK(moe_cfg.is_swa_layer(0u) && moe_cfg.is_swa_layer(2u) && !moe_cfg.is_swa_layer(3u),
	      "default Gemma 4 SWA pattern forces last layer full");

	const std::string dense31_json = R"({
		"model_type": "gemma4_text",
		"vocab_size": 32, "hidden_size": 16, "intermediate_size": 12,
		"num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
		"head_dim": 8, "global_head_dim": 16, "sliding_window": 4,
		"enable_moe_block": false, "num_experts": 128, "top_k_experts": 8,
		"moe_intermediate_size": 704, "max_position_embeddings": 128
	})";
	CHECK(json_parse(dense31_json, j, &err) == 0, "parse 31B JSON");
	ModelConfig d31_cfg{};
	CHECK(hf_parse_model_config_json(j, d31_cfg, &err) == 0, "hf_parse_config 31B: " + err);
	CHECK(!d31_cfg.is_moe() && d31_cfg.d_ff_expert == 0u && !d31_cfg.moe_parallel_dense,
	      "enable_moe_block=false suppresses MoE fields");
	CHECK(d31_cfg.rope_scaling.type == RopeScalingType::Proportional &&
	              std::fabs(d31_cfg.rope_scaling.partial_rotary_factor - 0.25f) < 1e-6f &&
	              std::fabs(d31_cfg.rope_theta - 1000000.0f) < 1.0f,
	      "Gemma 4 omitted rope_parameters defaults to proportional 0.25 / theta=1e6");

	/* Final layer forced to full_attention even when layer_types ends in sliding_attention. */
	const std::string trailing_swa_json = R"({
		"model_type": "gemma4_text",
		"vocab_size": 32, "hidden_size": 16, "intermediate_size": 12,
		"num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
		"head_dim": 8, "global_head_dim": 16, "sliding_window": 4,
		"layer_types": ["sliding_attention", "sliding_attention", "sliding_attention"],
		"max_position_embeddings": 128
	})";
	CHECK(json_parse(trailing_swa_json, j, &err) == 0, "parse trailing_swa JSON");
	ModelConfig tswa_cfg{};
	CHECK(hf_parse_model_config_json(j, tswa_cfg, &err) == 0, "hf_parse trailing_swa");
	CHECK(tswa_cfg.is_swa_layer(0u) && tswa_cfg.is_swa_layer(1u) && !tswa_cfg.is_swa_layer(2u),
	      "Gemma 4 forces final layer full_attention");

	/* Per-expert Gemma 4 2D stacking key mapping + GGUF model tensor whitelist. */
	{
		std::string canon;
		int32_t eidx = -1;
		std::string ekind;
		uint32_t elayer = 99u;
		CHECK(hf_map_to_canonical("layers.0.experts.2.gate_proj.weight", moe_cfg, canon,
		                          &eidx, &ekind, &elayer),
		      "hf_map_to_canonical maps layers.0.experts.2.gate_proj.weight");
		CHECK(eidx == 2 && elayer == 0u && ekind == "gate",
		      "per-expert Gemma 4 expert index/layer/kind decoded");
	}

	/* 2c: Negative config validation */
	const std::string bad_shared_json = R"({
		"model_type": "gemma4_text",
		"vocab_size": 32, "hidden_size": 16, "intermediate_size": 12,
		"num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
		"head_dim": 8, "sliding_window": 4, "num_kv_shared_layers": 4,
		"max_position_embeddings": 128
	})";
	CHECK(json_parse(bad_shared_json, j, &err) == 0, "parse bad_shared JSON");
	ModelConfig bad_cfg{};
	CHECK(hf_parse_model_config_json(j, bad_cfg, &err) == -EINVAL,
	      "num_kv_shared_layers >= n_layers rejected");

	const std::string g3n_json = R"({"model_type": "gemma3n"})";
	CHECK(json_parse(g3n_json, j, &err) == 0, "parse gemma3n JSON");
	CHECK(hf_parse_model_config_json(j, bad_cfg, &err) == 0 &&
	              bad_cfg.arch == ArchKind::Gemma3n,
	      "gemma3n parses as ArchKind::Gemma3n");

	/* 2d: Multimodal vision/audio key detection */
	CHECK(hf_is_vision_key("model.vision_tower.encoder.weight"), "vision_tower detected");
	CHECK(hf_is_vision_key("model.audio_tower.conformer.weight"), "audio_tower detected");
	CHECK(hf_is_vision_key("model.embed_vision.weight"), "embed_vision detected");
	CHECK(hf_is_vision_key("model.embed_audio.weight"), "embed_audio detected");
	CHECK(hf_is_vision_key("model.multi_modal_projector.linear.weight"), "projector detected");
	CHECK(!hf_is_vision_key("model.language_model.embed_tokens_per_layer.weight"),
	      "text PLE key not stripped");

	/* 2e: Tokenizer <turn|> EOG + <|turn> chat fallback */
	TempDir tok_dir("tok");
	CHECK(write_text_file(tok_dir.path / "tokenizer.json", make_gemma4_tokenizer_json(16u)),
	      "write tokenizer.json");
	Tokenizer tok;
	CHECK(tok.load_from_hf_json(tok_dir.path.string(), &err) == 0, "load HF tokenizer: " + err);
	CHECK(tok.is_eos(3), "<turn|> (id=3) registered as EOG");
	const std::string single = tok.format_chat_prompt(ArchKind::Gemma4, "Hi", "Be concise.");
	CHECK(single == "<|turn>system\nBe concise.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n",
	      "Gemma 4 single-turn format_chat_prompt exact: " + single);
	std::vector<ChatMessage> msgs;
	auto add_m = [&](const char *r, const char *c) {
		ChatMessage m;
		m.role = r;
		m.content = c;
		msgs.push_back(std::move(m));
	};
	add_m("system", "Sys");
	add_m("user", "Hello");
	add_m("assistant", "Hi there");
	add_m("user", "Next");
	const auto segs = tok.render_messages(ArchKind::Gemma4, msgs, true, false);
	std::string rendered;
	for (const auto &s : segs)
		rendered += s.text;
	CHECK(rendered == "<|turn>system\nSys<turn|>\n<|turn>user\nHello<turn|>\n"
	                  "<|turn>model\nHi there<turn|>\n<|turn>user\nNext<turn|>\n<|turn>model\n",
	      "Gemma 4 multi-turn render_messages exact: " + rendered);

	/* 2f: model_fit LayerSplit KV-sharing clamping */
	ModelFootprint fp{};
	fp.arch = ArchKind::Gemma4;
	fp.n_layers = 6u;
	fp.max_split_layer = 2u; /* first_kv_producer_layer() == 2 */
	fp.total_weight_bytes = 24ULL << 30;
	fp.per_layer_bytes = {4ULL << 30, 4ULL << 30, 4ULL << 30,
	                      4ULL << 30, 4ULL << 30, 4ULL << 30};
	fp.kv_bytes_per_token = 4096ULL;
	fp.max_model_context = 8192u;

	HardwareProfile hw{};
	hw.metal_working_set_bytes = 24ULL << 30;
	hw.hip_available = true;
	hw.hip_vram_total_bytes = 24ULL << 30;
	hw.hip_vram_free_bytes = 24ULL << 30;

	FitRequest freq{};
	freq.policy = AutoPolicy::HipFirst;
	freq.requested_context_len = 256u;
	freq.kv_type_k = KvCacheType::F16;
	freq.kv_type_v = KvCacheType::F16;
	FitPlan plan = plan_model_fit(fp, hw, freq);
	CHECK(plan.fits && plan.chosen_mode == FitExecMode::LayerSplit,
	      "model_fit picks LayerSplit when model exceeds single GPU");
	CHECK(plan.split_layer >= 1u && plan.split_layer <= 2u,
	      "model_fit clamps split_layer <= max_split_layer (first_kv_producer_layer)");
}

/* -------------------------------------------------------------------------- */
/* Synthetic Gemma 4 E2B/E4B Builder (GGUF + HF Safetensors)                  */
/* -------------------------------------------------------------------------- */

struct E2bSpec {
	uint32_t vocab = 32u;
	uint32_t d = 16u;
	uint32_t n_layers = 6u;
	uint32_t n_heads = 4u;
	uint32_t swa_kvh = 2u;
	uint32_t global_kvh = 1u;
	uint32_t swa_hd = 8u;
	uint32_t global_hd = 16u;
	uint32_t d_ff = 12u;
	uint32_t swa_win = 4u;
	uint32_t shared_kv = 2u;
	uint32_t ple_dim = 8u;
	float softcap = 30.0f;
};

void build_synthetic_e2b(const E2bSpec &s, const fs::path &gguf_path, const fs::path &hf_dir,
                         bool tok_ple_3d = false)
{
	MiniGgufWriter g;
	MiniSafetensorsWriter sf;

	const std::vector<bool> swa_pat = {true, true, false, true, true, false};
	const std::vector<uint32_t> kvh_arr = {s.swa_kvh, s.swa_kvh, s.global_kvh,
	                                       s.swa_kvh, s.swa_kvh, s.global_kvh};
	const std::vector<uint32_t> dff_arr = {s.d_ff, s.d_ff,      s.d_ff,
	                                       s.d_ff, 2u * s.d_ff, 2u * s.d_ff};

	g.add_string("general.architecture", "gemma4");
	g.add_u32("gemma4.block_count", s.n_layers);
	g.add_u32("gemma4.embedding_length", s.d);
	g.add_u32_array("gemma4.feed_forward_length", dff_arr);
	g.add_u32("gemma4.attention.head_count", s.n_heads);
	g.add_u32_array("gemma4.attention.head_count_kv", kvh_arr);
	g.add_u32("gemma4.attention.key_length", s.global_hd);
	g.add_u32("gemma4.attention.value_length", s.global_hd);
	g.add_u32("gemma4.attention.key_length_swa", s.swa_hd);
	g.add_u32("gemma4.attention.value_length_swa", s.swa_hd);
	g.add_u32("gemma4.attention.sliding_window", s.swa_win);
	g.add_bool_array("gemma4.attention.sliding_window_pattern", swa_pat);
	g.add_u32("gemma4.attention.shared_kv_layers", s.shared_kv);
	g.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
	g.add_f32("gemma4.rope.freq_base", 1000000.0f);
	g.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
	g.add_u32("gemma4.rope.dimension_count", s.global_hd);
	g.add_u32("gemma4.context_length", 128u);
	g.add_u32("gemma4.embedding_length_per_layer_input", s.ple_dim);
	g.add_f32("gemma4.final_logit_softcapping", s.softcap);

	std::vector<std::string> toks = {"<bos>", "<eos>", "<|turn>", "<turn|>"};
	for (uint32_t i = 4u; i < s.vocab; i++)
		toks.push_back("t" + std::to_string(i));
	g.add_string("tokenizer.ggml.model", "gpt2");
	g.add_str_array("tokenizer.ggml.tokens", toks);
	g.add_u32("tokenizer.ggml.bos_token_id", 0u);
	g.add_u32("tokenizer.ggml.eos_token_id", 1u);

	/* Proportional RoPE factors tensor in GGUF: partial_rotary_factor=0.25 on global_hd=16 -> 2 active, 6 inf. */
	std::vector<float> rf(s.global_hd / 2u, std::numeric_limits<float>::infinity());
	rf[0] = 1.0f;
	rf[1] = 1.0f;
	g.add_f32_tensor("rope_freqs.weight", {s.global_hd / 2u}, rf);

	uint32_t seed = 100u;
	auto add_mat = [&](const std::string &gguf_name, const std::string &hf_name,
	                   uint64_t in_dim, uint64_t out_dim, float scale = 0.14f) {
		auto w = det_weights(static_cast<size_t>(in_dim * out_dim), seed++, scale);
		g.add_f32_tensor(gguf_name, {in_dim, out_dim}, w);
		sf.add_f32(hf_name, {out_dim, in_dim}, w);
	};
	auto add_vec = [&](const std::string &gguf_name, const std::string &hf_name, uint64_t len,
	                   bool positive = true) {
		auto w = positive ? det_pos_weights(static_cast<size_t>(len), seed++)
		                  : det_weights(static_cast<size_t>(len), seed++, 0.1f);
		g.add_f32_tensor(gguf_name, {len}, w);
		sf.add_f32(hf_name, {len}, w);
	};

	add_mat("token_embd.weight", "model.language_model.embed_tokens.weight", s.d, s.vocab);
	add_vec("output_norm.weight", "model.language_model.norm.weight", s.d);

	const uint64_t ple_total = static_cast<uint64_t>(s.n_layers) * s.ple_dim;
	{
		auto w = det_weights(static_cast<size_t>(ple_total * s.vocab), seed++, 0.14f);
		if (tok_ple_3d) {
			g.add_f32_tensor("per_layer_token_embd.weight",
			                 {s.ple_dim, s.n_layers, s.vocab}, w);
			sf.add_f32("model.language_model.embed_tokens_per_layer.weight",
			           {s.vocab, s.n_layers, s.ple_dim}, w);
		} else {
			g.add_f32_tensor("per_layer_token_embd.weight", {ple_total, s.vocab}, w);
			sf.add_f32("model.language_model.embed_tokens_per_layer.weight",
			           {s.vocab, ple_total}, w);
		}
	}
	add_mat("per_layer_model_proj.weight",
	        "model.language_model.per_layer_model_projection.weight", s.d, ple_total);
	add_vec("per_layer_proj_norm.weight",
	        "model.language_model.per_layer_projection_norm.weight", s.ple_dim);

	for (uint32_t l = 0u; l < s.n_layers; l++) {
		const bool is_swa = swa_pat[l];
		const bool owns_kv = (l < s.n_layers - s.shared_kv);
		const bool k_eq_v = owns_kv && !is_swa;
		const uint32_t hd = is_swa ? s.swa_hd : s.global_hd;
		const uint32_t kvh = kvh_arr[l];
		const uint32_t dff = dff_arr[l];
		const std::string gp = "blk." + std::to_string(l) + ".";
		const std::string hp = "model.language_model.layers." + std::to_string(l) + ".";

		add_vec(gp + "attn_norm.weight", hp + "input_layernorm.weight", s.d);
		add_vec(gp + "attn_post_norm.weight", hp + "post_attention_layernorm.weight", s.d);
		add_vec(gp + "ffn_norm.weight", hp + "pre_feedforward_layernorm.weight", s.d);
		add_vec(gp + "ffn_post_norm.weight", hp + "post_feedforward_layernorm.weight", s.d);

		add_mat(gp + "attn_q.weight", hp + "self_attn.q_proj.weight", s.d,
		        static_cast<uint64_t>(s.n_heads) * hd);
		add_vec(gp + "attn_q_norm.weight", hp + "self_attn.q_norm.weight", hd);
		if (owns_kv) {
			add_mat(gp + "attn_k.weight", hp + "self_attn.k_proj.weight", s.d,
			        static_cast<uint64_t>(kvh) * hd);
			add_vec(gp + "attn_k_norm.weight", hp + "self_attn.k_norm.weight", hd);
			if (!k_eq_v) {
				add_mat(gp + "attn_v.weight", hp + "self_attn.v_proj.weight", s.d,
				        static_cast<uint64_t>(kvh) * hd);
			}
		}
		add_mat(gp + "attn_output.weight", hp + "self_attn.o_proj.weight",
		        static_cast<uint64_t>(s.n_heads) * hd, s.d);

		add_mat(gp + "ffn_gate.weight", hp + "mlp.gate_proj.weight", s.d, dff);
		add_mat(gp + "ffn_up.weight", hp + "mlp.up_proj.weight", s.d, dff);
		add_mat(gp + "ffn_down.weight", hp + "mlp.down_proj.weight", dff, s.d);

		add_mat(gp + "inp_gate.weight", hp + "per_layer_input_gate.weight", s.d, s.ple_dim);
		add_mat(gp + "proj.weight", hp + "per_layer_projection.weight", s.ple_dim, s.d);
		add_vec(gp + "post_norm.weight", hp + "post_per_layer_input_norm.weight", s.d);

		const std::vector<float> ls = {0.85f + 0.04f * static_cast<float>(l)};
		g.add_f32_tensor(gp + "layer_output_scale.weight", {1u}, ls);
		sf.add_f32(hp + "layer_scalar",
		           tok_ple_3d ? std::vector<uint64_t>{} : std::vector<uint64_t>{1u}, ls);
	}

	/* Add multimodal vision & audio tensors in HF safetensors to verify clean stripping. */
	sf.add_f32("model.vision_tower.patch_emb.weight", {4u, 4u}, det_weights(16u, 9001u));
	sf.add_f32("model.audio_tower.layers.0.self_attn.q_proj.weight", {4u, 4u},
	           det_weights(16u, 9002u));
	sf.add_f32("model.embed_vision.embedding_projection.weight", {4u, 4u},
	           det_weights(16u, 9003u));
	sf.add_f32("model.embed_audio.embedding_projection.weight", {4u, 4u},
	           det_weights(16u, 9004u));
	sf.add_f32("model.multi_modal_projector.linear_1.weight", {4u, 4u},
	           det_weights(16u, 9005u));

	CHECK(g.write(gguf_path), "write synthetic E2B GGUF");
	CHECK(sf.write(hf_dir / "model.safetensors"), "write synthetic E2B safetensors");

	const std::string cfg_json = R"({
		"model_type": "gemma4",
		"text_config": {
			"model_type": "gemma4_text",
			"vocab_size": 32,
			"hidden_size": 16,
			"intermediate_size": 12,
			"num_hidden_layers": 6,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"num_global_key_value_heads": 1,
			"head_dim": 8,
			"global_head_dim": 16,
			"sliding_window": 4,
			"layer_types": ["sliding_attention", "sliding_attention", "full_attention",
			                "sliding_attention", "sliding_attention", "full_attention"],
			"attention_k_eq_v": true,
			"num_kv_shared_layers": 2,
			"use_double_wide_mlp": true,
			"hidden_size_per_layer_input": 8,
			"vocab_size_per_layer_input": 32,
			"final_logit_softcapping": 30.0,
			"max_position_embeddings": 128,
			"rms_norm_eps": 1e-6,
			"tie_word_embeddings": true,
			"rope_parameters": {
				"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
				"full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0,
				                   "partial_rotary_factor": 0.25}
			}
		}
	})";
	CHECK(write_text_file(hf_dir / "config.json", cfg_json), "write E2B config.json");
	CHECK(write_text_file(hf_dir / "tokenizer.json", make_gemma4_tokenizer_json(s.vocab)),
	      "write E2B tokenizer.json");
}

/* -------------------------------------------------------------------------- */
/* Synthetic Gemma 4 26B-A4B Parallel Dense + MoE Builder                     */
/* -------------------------------------------------------------------------- */

struct Moe26bSpec {
	uint32_t vocab = 32u;
	uint32_t d = 16u;
	uint32_t n_layers = 4u;
	uint32_t n_heads = 4u;
	uint32_t swa_kvh = 2u;
	uint32_t global_kvh = 1u;
	uint32_t swa_hd = 8u;
	uint32_t global_hd = 16u;
	uint32_t d_ff = 12u;
	uint32_t n_experts = 4u;
	uint32_t top_k = 2u;
	uint32_t d_ff_exp = 10u;
	uint32_t swa_win = 4u;
	float softcap = 30.0f;
};

void build_synthetic_26b(const Moe26bSpec &s, const fs::path &gguf_path, const fs::path &hf_dir)
{
	MiniGgufWriter g;
	MiniSafetensorsWriter sf;

	const std::vector<bool> swa_pat = {true, true, true, false};
	const std::vector<uint32_t> kvh_arr = {s.swa_kvh, s.swa_kvh, s.swa_kvh, s.global_kvh};

	g.add_string("general.architecture", "gemma4");
	g.add_u32("gemma4.block_count", s.n_layers);
	g.add_u32("gemma4.embedding_length", s.d);
	g.add_u32("gemma4.feed_forward_length", s.d_ff);
	g.add_u32("gemma4.expert_count", s.n_experts);
	g.add_u32("gemma4.expert_used_count", s.top_k);
	g.add_u32("gemma4.expert_feed_forward_length", s.d_ff_exp);
	g.add_u32("gemma4.attention.head_count", s.n_heads);
	g.add_u32_array("gemma4.attention.head_count_kv", kvh_arr);
	g.add_u32("gemma4.attention.key_length", s.global_hd);
	g.add_u32("gemma4.attention.value_length", s.global_hd);
	g.add_u32("gemma4.attention.key_length_swa", s.swa_hd);
	g.add_u32("gemma4.attention.value_length_swa", s.swa_hd);
	g.add_u32("gemma4.attention.sliding_window", s.swa_win);
	g.add_bool_array("gemma4.attention.sliding_window_pattern", swa_pat);
	g.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
	g.add_f32("gemma4.rope.freq_base", 1000000.0f);
	g.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
	g.add_u32("gemma4.rope.dimension_count", s.global_hd);
	g.add_u32("gemma4.context_length", 128u);
	g.add_f32("gemma4.final_logit_softcapping", s.softcap);

	std::vector<std::string> toks = {"<bos>", "<eos>", "<|turn>", "<turn|>"};
	for (uint32_t i = 4u; i < s.vocab; i++)
		toks.push_back("t" + std::to_string(i));
	g.add_string("tokenizer.ggml.model", "gpt2");
	g.add_str_array("tokenizer.ggml.tokens", toks);
	g.add_u32("tokenizer.ggml.bos_token_id", 0u);
	g.add_u32("tokenizer.ggml.eos_token_id", 1u);

	std::vector<float> rf(s.global_hd / 2u, std::numeric_limits<float>::infinity());
	rf[0] = 1.0f;
	rf[1] = 1.0f;
	g.add_f32_tensor("rope_freqs.weight", {s.global_hd / 2u}, rf);

	uint32_t seed = 500u;
	auto add_mat = [&](const std::string &gguf_name, const std::string &hf_name,
	                   uint64_t in_dim, uint64_t out_dim, float scale = 0.14f) {
		auto w = det_weights(static_cast<size_t>(in_dim * out_dim), seed++, scale);
		g.add_f32_tensor(gguf_name, {in_dim, out_dim}, w);
		sf.add_f32(hf_name, {out_dim, in_dim}, w);
	};
	auto add_exp = [&](const std::string &gguf_name, const std::string &hf_name,
	                   uint64_t in_dim, uint64_t out_dim, uint64_t n_exp) {
		auto w = det_weights(static_cast<size_t>(n_exp * out_dim * in_dim), seed++, 0.12f);
		g.add_f32_tensor(gguf_name, {in_dim, out_dim, n_exp}, w);
		sf.add_f32(hf_name, {n_exp, out_dim, in_dim}, w);
	};
	auto add_vec = [&](const std::string &gguf_name, const std::string &hf_name, uint64_t len,
	                   bool positive = true) {
		auto w = positive ? det_pos_weights(static_cast<size_t>(len), seed++)
		                  : det_weights(static_cast<size_t>(len), seed++, 0.15f);
		g.add_f32_tensor(gguf_name, {len}, w);
		sf.add_f32(hf_name, {len}, w);
	};

	add_mat("token_embd.weight", "model.language_model.embed_tokens.weight", s.d, s.vocab);
	add_vec("output_norm.weight", "model.language_model.norm.weight", s.d);

	for (uint32_t l = 0u; l < s.n_layers; l++) {
		const bool is_swa = swa_pat[l];
		const bool k_eq_v = !is_swa;
		const uint32_t hd = is_swa ? s.swa_hd : s.global_hd;
		const uint32_t kvh = kvh_arr[l];
		const std::string gp = "blk." + std::to_string(l) + ".";
		const std::string hp = "model.language_model.layers." + std::to_string(l) + ".";

		add_vec(gp + "attn_norm.weight", hp + "input_layernorm.weight", s.d);
		add_vec(gp + "attn_post_norm.weight", hp + "post_attention_layernorm.weight", s.d);
		add_vec(gp + "ffn_norm.weight", hp + "pre_feedforward_layernorm.weight", s.d);
		add_vec(gp + "ffn_post_norm.weight", hp + "post_feedforward_layernorm.weight", s.d);
		add_vec(gp + "pre_ffw_norm_2.weight", hp + "pre_feedforward_layernorm_2.weight",
		        s.d);
		add_vec(gp + "post_ffw_norm_1.weight", hp + "post_feedforward_layernorm_1.weight",
		        s.d);
		add_vec(gp + "post_ffw_norm_2.weight", hp + "post_feedforward_layernorm_2.weight",
		        s.d);

		add_mat(gp + "attn_q.weight", hp + "self_attn.q_proj.weight", s.d,
		        static_cast<uint64_t>(s.n_heads) * hd);
		add_mat(gp + "attn_k.weight", hp + "self_attn.k_proj.weight", s.d,
		        static_cast<uint64_t>(kvh) * hd);
		if (!k_eq_v) {
			add_mat(gp + "attn_v.weight", hp + "self_attn.v_proj.weight", s.d,
			        static_cast<uint64_t>(kvh) * hd);
		}
		add_mat(gp + "attn_output.weight", hp + "self_attn.o_proj.weight",
		        static_cast<uint64_t>(s.n_heads) * hd, s.d);
		add_vec(gp + "attn_q_norm.weight", hp + "self_attn.q_norm.weight", hd);
		add_vec(gp + "attn_k_norm.weight", hp + "self_attn.k_norm.weight", hd);

		/* Dense branch */
		add_mat(gp + "ffn_gate.weight", hp + "mlp.gate_proj.weight", s.d, s.d_ff);
		add_mat(gp + "ffn_up.weight", hp + "mlp.up_proj.weight", s.d, s.d_ff);
		add_mat(gp + "ffn_down.weight", hp + "mlp.down_proj.weight", s.d_ff, s.d);

		/* Parallel MoE branch */
		add_mat(gp + "ffn_gate_inp.weight", hp + "router.proj.weight", s.d, s.n_experts,
		        0.35f);
		add_vec(gp + "ffn_gate_inp.scale", hp + "router.scale", s.d, true);
		add_vec(gp + "ffn_down_exps.scale", hp + "router.per_expert_scale", s.n_experts,
		        true);
		add_exp(gp + "ffn_gate_up_exps.weight", hp + "experts.gate_up_proj", s.d,
		        2u * s.d_ff_exp, s.n_experts);
		add_exp(gp + "ffn_down_exps.weight", hp + "experts.down_proj", s.d_ff_exp, s.d,
		        s.n_experts);

		const std::vector<float> ls = {0.9f + 0.05f * static_cast<float>(l)};
		g.add_f32_tensor(gp + "layer_output_scale.weight", {1u}, ls);
		sf.add_f32(hp + "layer_scalar", {}, ls); /* 0-D scalar test in HF */
	}

	sf.add_f32("model.vision_tower.weight", {4u, 4u}, det_weights(16u, 9100u));

	CHECK(g.write(gguf_path), "write synthetic 26B GGUF");
	CHECK(sf.write(hf_dir / "model.safetensors"), "write synthetic 26B safetensors");

	const std::string cfg_json = R"({
		"model_type": "gemma4",
		"text_config": {
			"model_type": "gemma4_text",
			"vocab_size": 32,
			"hidden_size": 16,
			"intermediate_size": 12,
			"num_hidden_layers": 4,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"num_global_key_value_heads": 1,
			"head_dim": 8,
			"global_head_dim": 16,
			"sliding_window": 4,
			"layer_types": ["sliding_attention", "sliding_attention",
			                "sliding_attention", "full_attention"],
			"attention_k_eq_v": true,
			"enable_moe_block": true,
			"num_experts": 4,
			"top_k_experts": 2,
			"moe_intermediate_size": 10,
			"final_logit_softcapping": 30.0,
			"max_position_embeddings": 128,
			"rms_norm_eps": 1e-6,
			"tie_word_embeddings": true,
			"rope_parameters": {
				"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
				"full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0,
				                   "partial_rotary_factor": 0.25}
			}
		}
	})";
	CHECK(write_text_file(hf_dir / "config.json", cfg_json), "write 26B config.json");
	CHECK(write_text_file(hf_dir / "tokenizer.json", make_gemma4_tokenizer_json(s.vocab)),
	      "write 26B tokenizer.json");
}

/* -------------------------------------------------------------------------- */
/* Test 3: Synthetic E2B/E4B End-to-End CPU Oracle & DualGpuEngine            */
/* -------------------------------------------------------------------------- */

void test_e2b_end_to_end()
{
	TempDir dir("e2b");
	const fs::path gguf_path = dir.path / "e2b.gguf";
	const fs::path hf_dir = dir.path / "hf";
	fs::create_directories(hf_dir);

	E2bSpec spec{};
	build_synthetic_e2b(spec, gguf_path, hf_dir);

	std::string err;
	std::unique_ptr<ModelStore> g_store, h_store;
	CHECK(open_model_store(gguf_path.string(), g_store, &err) == 0 && g_store != nullptr,
	      "open E2B GGUF store: " + err);
	CHECK(open_model_store(hf_dir.string(), h_store, &err) == 0 && h_store != nullptr,
	      "open E2B HF store: " + err);
	if (!g_store || !h_store)
		return;
	CHECK(!h_store->has_vision_weights(), "HF E2B strips vision/audio keys cleanly");

	ModelConfig g_cfg{}, h_cfg{};
	CHECK(g_store->parse_model_config(g_cfg, &err) == 0, "parse E2B GGUF config: " + err);
	CHECK(h_store->parse_model_config(h_cfg, &err) == 0, "parse E2B HF config: " + err);
	CHECK(g_cfg.ple_head_dim == 0u && h_cfg.ple_head_dim == 0u,
	      "Gemma 4 does not populate Qwen4 ple_head_dim");

	/* ModelFootprint inspection: host PLE excluded from VRAM weights, max_split_layer == 2 */
	{
		ModelFootprint fp{};
		CHECK(inspect_model_footprint_store(*g_store, g_cfg, KvCacheType::F16,
		                                    KvCacheType::F16, fp) == 0,
		      "inspect_model_footprint_store E2B");
		CHECK(std::string(fit_arch_name(g_cfg.arch)) == "gemma4", "fit_arch_name gemma4");
		CHECK(fp.max_split_layer == 2u, "E2B max_split_layer == first_kv_producer_layer");
		/* 1 unshared global layer (1*16 K+V F16 = 64 B/tok); 3 unshared SWA layers live in
		 * fixed SWA rings (recurrent_state_per_slot); 2 shared KV layers contribute 0 bytes. */
		const uint64_t expect_global_kv_tok = 1u * 16u * 2u * 2u;
		CHECK(fp.kv_bytes_per_token == expect_global_kv_tok,
		      "E2B kv_bytes_per_token counts only unshared global layer");
		CHECK(fp.recurrent_state_per_slot > 0u,
		      "E2B unshared SWA layers accounted in recurrent_state_per_slot");
	}

	/* Direct CpuRefBackend prefill vs decode & GGUF vs HF parity. */
	const std::vector<int32_t> prompt = {4, 7, 11, 15, 19, 23};
	auto run_cpu_prefill = [&](const ModelStore &st, const ModelConfig &cfg,
	                           std::vector<float> &logits) {
		auto b = create_cpu_backend();
		CHECK(b->load_model(st, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "E2B CPU load_model");
		KvPoolConfig kvc{};
		kvc.max_slots = 2u;
		kvc.max_seq_len = 128u;
		kvc.kv_type_k = KvCacheType::F16;
		kvc.kv_type_v = KvCacheType::F16;
		kvc.prefill_chunk = 16u;
		CHECK(b->alloc_state_paged(kvc) == 0, "E2B alloc_state_paged");
		BatchItem bi{0u, static_cast<uint32_t>(prompt.size() - 1u)};
		CHECK(b->reserve_batch_kv_blocks(&bi, 1u) == 0, "E2B reserve kv");
		CHECK(b->set_ple_tokens_slot(0u, prompt.data(), 0u,
		                             static_cast<uint32_t>(prompt.size())) == 0,
		      "E2B set_ple_tokens_slot");
		CHECK(b->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0,
		      "E2B embed_tokens");
		CHECK(b->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
		                              static_cast<uint32_t>(prompt.size())) == 0,
		      "E2B run_layer_range_slot");
		logits.resize(cfg.vocab_size);
		CHECK(b->final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
		                                logits.data()) == 0,
		      "E2B final_norm_and_lm_head");
	};

	std::vector<float> g_logits, h_logits;
	run_cpu_prefill(*g_store, g_cfg, g_logits);
	run_cpu_prefill(*h_store, h_cfg, h_logits);
	const float gh_diff = max_abs_diff(g_logits, h_logits);
	CHECK(gh_diff < 1e-4f,
	      "E2B GGUF vs HF exact parity (diff=" + std::to_string(gh_diff) + ")");

	/* 3D per_layer_token_embd.weight + 0-D layer_scalar parity with 2D E2B. */
	{
		const fs::path g3d_path = dir.path / "e2b_3d.gguf";
		const fs::path h3d_dir = dir.path / "e2b_3d_hf";
		fs::create_directories(h3d_dir);
		build_synthetic_e2b(spec, g3d_path, h3d_dir, /*tok_ple_3d=*/true);
		std::unique_ptr<ModelStore> g3d_store, h3d_store;
		CHECK(open_model_store(g3d_path.string(), g3d_store, &err) == 0 && g3d_store,
		      "open 3D-PLE E2B GGUF: " + err);
		CHECK(open_model_store(h3d_dir.string(), h3d_store, &err) == 0 && h3d_store,
		      "open 3D-PLE E2B HF: " + err);
		if (g3d_store && h3d_store) {
			ModelConfig g3d_cfg{}, h3d_cfg{};
			CHECK(g3d_store->parse_model_config(g3d_cfg, &err) == 0,
			      "parse 3D-PLE E2B GGUF cfg");
			CHECK(h3d_store->parse_model_config(h3d_cfg, &err) == 0,
			      "parse 3D-PLE E2B HF cfg");
			std::vector<float> g3d_logits, h3d_logits;
			run_cpu_prefill(*g3d_store, g3d_cfg, g3d_logits);
			run_cpu_prefill(*h3d_store, h3d_cfg, h3d_logits);
			CHECK(max_abs_diff(g_logits, g3d_logits) < 1e-4f,
			      "3D per_layer_token_embd GGUF matches 2D exactly");
			CHECK(max_abs_diff(g_logits, h3d_logits) < 1e-4f,
			      "3D per_layer_token_embd + 0-D layer_scalar HF matches 2D exactly");
		}
	}

	/* ScopePlan::disable_lookup on Gemma 4 token-PLE (fresh solo, stale-free opt_off, mixed batch). */
	{
		auto b = create_cpu_backend();
		CHECK(b->load_model(*g_store, g_cfg, 0u, g_cfg.n_layers, true, true) == 0,
		      "E2B disable_lookup load");
		KvPoolConfig kvc{};
		kvc.max_slots = 2u;
		kvc.max_seq_len = 128u;
		kvc.kv_type_k = KvCacheType::F16;
		kvc.kv_type_v = KvCacheType::F16;
		kvc.prefill_chunk = 16u;
		CHECK(b->alloc_state_paged(kvc) == 0, "E2B disable_lookup alloc");

		scope::ScopePlan off_plan{};
		off_plan.disable_lookup = true;

		auto *b_scope = b->scope_capability();
		CHECK(b_scope != nullptr, "CpuRefBackend must provide ScopeCapability");

		/* Fresh solo run with disable_lookup=true and NO set_ple_tokens_slot call. */
		BatchItem bi0{0u, static_cast<uint32_t>(prompt.size() - 1u)};
		CHECK(b->reserve_batch_kv_blocks(&bi0, 1u) == 0, "E2B opt_off reserve");
		b_scope->set_scope_context(&off_plan, nullptr);
		CHECK(b->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0,
		      "E2B opt_off embed");
		CHECK(b->run_layer_range_slot(0u, g_cfg.n_layers, 0u, 0u,
		                              static_cast<uint32_t>(prompt.size())) == 0,
		      "E2B fresh opt_off run_layer_range_slot");
		std::vector<float> off_fresh(g_cfg.vocab_size);
		CHECK(b->final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
		                                off_fresh.data()) == 0,
		      "E2B opt_off head");
		CHECK(max_abs_diff(g_logits, off_fresh) > 1e-3f,
		      "E2B disable_lookup meaningfully ablates PLE");

		/* Run opt_on (populates gemma4_ple_cur_), then run opt_off again without set_ple_tokens_slot. */
		b_scope->set_scope_context(nullptr, nullptr);
		b->reset_slot(0u);
		CHECK(b->reserve_batch_kv_blocks(&bi0, 1u) == 0, "E2B opt_on reserve");
		CHECK(b->set_ple_tokens_slot(0u, prompt.data(), 0u,
		                             static_cast<uint32_t>(prompt.size())) == 0,
		      "E2B opt_on set_ple");
		CHECK(b->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0,
		      "E2B opt_on embed");
		CHECK(b->run_layer_range_slot(0u, g_cfg.n_layers, 0u, 0u,
		                              static_cast<uint32_t>(prompt.size())) == 0,
		      "E2B opt_on run");
		b->reset_slot(0u);
		CHECK(b->reserve_batch_kv_blocks(&bi0, 1u) == 0, "E2B opt_off2 reserve");
		b_scope->set_scope_context(&off_plan, nullptr);
		CHECK(b->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0,
		      "E2B opt_off2 embed");
		CHECK(b->run_layer_range_slot(0u, g_cfg.n_layers, 0u, 0u,
		                              static_cast<uint32_t>(prompt.size())) == 0,
		      "E2B post-opt_on opt_off run");
		std::vector<float> off_after_on(g_cfg.vocab_size);
		CHECK(b->final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
		                                off_after_on.data()) == 0,
		      "E2B opt_off2 head");
		CHECK(max_abs_diff(off_fresh, off_after_on) < 1e-6f,
		      "E2B opt_off after opt_on does not reuse stale PLE buffer");

		/* Mixed decode batch: item 0 disable_lookup=true, item 1 disable_lookup=false. */
		b_scope->set_scope_context(nullptr, nullptr);
		b->reset_slot(0u);
		b->reset_slot(1u);
		BatchItem p0{0u, 4u}, p1{1u, 4u};
		CHECK(b->reserve_batch_kv_blocks(&p0, 1u) == 0 &&
		              b->reserve_batch_kv_blocks(&p1, 1u) == 0,
		      "E2B mixed reserve");
		b_scope->set_scope_context(&off_plan, nullptr);
		CHECK(b->embed_tokens(prompt.data(), 5u) == 0 &&
		              b->run_layer_range_slot(0u, g_cfg.n_layers, 0u, 0u, 5u) == 0,
		      "E2B mixed slot0 prefill off");
		b_scope->set_scope_context(nullptr, nullptr);
		CHECK(b->set_ple_tokens_slot(1u, prompt.data(), 0u, 5u) == 0 &&
		              b->embed_tokens(prompt.data(), 5u) == 0 &&
		              b->run_layer_range_slot(0u, g_cfg.n_layers, 1u, 0u, 5u) == 0,
		      "E2B mixed slot1 prefill on");
		const BatchItem mitems[2] = {{0u, 5u}, {1u, 5u}};
		const int32_t mtoks[2] = {prompt[5], prompt[5]};
		const scope::ScopePlan *mplans[2] = {&off_plan, nullptr};
		CHECK(b->reserve_batch_kv_blocks(mitems, 2u) == 0, "E2B mixed step reserve");
		b_scope->set_scope_context_batched(mplans, nullptr, 2u);
		CHECK(b->set_ple_tokens_batched(mitems, mtoks, 2u) == 0,
		      "E2B mixed set_ple_tokens_batched");
		CHECK(b->embed_tokens(mtoks, 2u) == 0, "E2B mixed embed");
		CHECK(b->run_layer_range_batched(0u, g_cfg.n_layers, mitems, 2u) == 0,
		      "E2B mixed run_layer_range_batched");
		std::vector<float> mlogits(2u * g_cfg.vocab_size);
		CHECK(b->final_norm_and_lm_head(2u, false, mlogits.data()) == 0, "E2B mixed head");
		std::vector<float> m0(mlogits.begin(), mlogits.begin() + g_cfg.vocab_size);
		std::vector<float> m1(mlogits.begin() + g_cfg.vocab_size, mlogits.end());
		CHECK(max_abs_diff(off_fresh, m0) < 1e-4f,
		      "E2B mixed batch item0 (disable_lookup=true) matches solo opt_off");
		CHECK(max_abs_diff(g_logits, m1) < 1e-4f,
		      "E2B mixed batch item1 (disable_lookup=false) matches solo opt_on");
		b_scope->set_scope_context_batched(nullptr, nullptr, 0u);
	}

	/* Token-by-token decode + batched 2-slot decode parity. */
	{
		auto b = create_cpu_backend();
		CHECK(b->load_model(*g_store, g_cfg, 0u, g_cfg.n_layers, true, true) == 0,
		      "E2B decode load");
		KvPoolConfig kvc{};
		kvc.max_slots = 2u;
		kvc.max_seq_len = 128u;
		kvc.kv_type_k = KvCacheType::F16;
		kvc.kv_type_v = KvCacheType::F16;
		kvc.prefill_chunk = 16u;
		CHECK(b->alloc_state_paged(kvc) == 0, "E2B decode alloc");
		std::vector<float> dec_logits(g_cfg.vocab_size);
		for (uint32_t t = 0u; t < prompt.size(); t++) {
			BatchItem bi{0u, t};
			CHECK(b->reserve_batch_kv_blocks(&bi, 1u) == 0, "E2B decode reserve");
			CHECK(b->set_ple_tokens_slot(0u, &prompt[t], t, 1u) == 0,
			      "E2B decode set_ple");
			CHECK(b->embed_tokens(&prompt[t], 1u) == 0, "E2B decode embed");
			CHECK(b->run_layer_range_slot(0u, g_cfg.n_layers, 0u, t, 1u) == 0,
			      "E2B decode forward");
			if (t + 1u == prompt.size()) {
				CHECK(b->final_norm_and_lm_head(1u, true, dec_logits.data()) == 0,
				      "E2B decode head");
			}
		}
		const float pd_diff = max_abs_diff(g_logits, dec_logits);
		CHECK(pd_diff < 1e-4f, "E2B prefill vs token-by-token decode parity (diff=" +
		                               std::to_string(pd_diff) + ")");

		/* Batched decode across 2 slots (slot 0 at pos=6, slot 1 prefilled to pos=5 then stepped to pos=5). */
		BatchItem bi1{1u, 4u};
		CHECK(b->reserve_batch_kv_blocks(&bi1, 1u) == 0, "E2B slot1 reserve");
		CHECK(b->set_ple_tokens_slot(1u, prompt.data(), 0u, 5u) == 0,
		      "E2B slot1 prefill PLE");
		CHECK(b->embed_tokens(prompt.data(), 5u) == 0, "E2B slot1 prefill embed");
		CHECK(b->run_layer_range_slot(0u, g_cfg.n_layers, 1u, 0u, 5u) == 0,
		      "E2B slot1 prefill");
		const BatchItem items[2] = {{0u, 6u}, {1u, 5u}};
		const int32_t btoks[2] = {7, prompt[5]};
		CHECK(b->reserve_batch_kv_blocks(items, 2u) == 0, "E2B batched reserve");
		CHECK(b->set_ple_tokens_batched(items, btoks, 2u) == 0,
		      "E2B set_ple_tokens_batched");
		CHECK(b->embed_tokens(btoks, 2u) == 0, "E2B batched embed");
		CHECK(b->run_layer_range_batched(0u, g_cfg.n_layers, items, 2u) == 0,
		      "E2B run_layer_range_batched");
		std::vector<float> batch_logits(2u * g_cfg.vocab_size);
		CHECK(b->final_norm_and_lm_head(2u, false, batch_logits.data()) == 0,
		      "E2B batched head");
		std::vector<float> slot1_logits(batch_logits.begin() + g_cfg.vocab_size,
		                                batch_logits.end());
		const float b_diff = max_abs_diff(g_logits, slot1_logits);
		CHECK(b_diff < 1e-4f,
		      "E2B batched decode slot1 parity (diff=" + std::to_string(b_diff) + ")");
	}

	/* DualGpuEngine: SingleCpu, LayerSplit (valid & -EINVAL invalid), PrefillDecode, PrefillAccel, RAM + .cpx PrefixCache */
	std::vector<int32_t> p1(24u), p2(24u), p3(24u);
	for (size_t i = 0u; i < 24u; i++)
		p1[i] = static_cast<int32_t>(4u + (i * 3u + 1u) % (spec.vocab - 4u));
	p2 = p1;
	p3 = p1;
	for (size_t i = 16u; i < 24u; i++) {
		p2[i] = static_cast<int32_t>(4u + (i * 7u + 2u) % (spec.vocab - 4u));
		p3[i] = static_cast<int32_t>(4u + (i * 11u + 5u) % (spec.vocab - 4u));
	}

	EngineOptions base{};
	base.model_path = hf_dir.string();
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
		      "E2B SingleCpu baseline: " + err);
		CHECK(ref_p1.generated_ids.size() == 5u, "E2B generated 5 tokens");
	}
	{
		/* Invalid LayerSplit crossing KV-sharing boundary (split_layer=3 > first_kv_producer_layer=2) */
		EngineOptions bad_ls = base;
		bad_ls.mode = ExecMode::LayerSplit;
		bad_ls.first_gpu = GpuChoice::Cpu;
		bad_ls.second_gpu = GpuChoice::Cpu;
		bad_ls.split_layer = 3u;
		DualGpuEngine eng;
		CHECK(eng.init(bad_ls, &err) == -EINVAL,
		      "E2B LayerSplit split_layer=3 rejected with -EINVAL");
	}
	{
		/* Valid LayerSplit (split_layer=2 <= first_kv_producer_layer=2): secondary uses lazy host PLE! */
		EngineOptions ls = base;
		ls.mode = ExecMode::LayerSplit;
		ls.first_gpu = GpuChoice::Cpu;
		ls.second_gpu = GpuChoice::Cpu;
		ls.split_layer = 2u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(ls, &err) == 0 && eng.generate(p1, 5u, st, nullptr, &err) == 0,
		      "E2B LayerSplit split_layer=2: " + err);
		CHECK(st.generated_ids == ref_p1.generated_ids,
		      "E2B LayerSplit matches SingleCpu (lazy host PLE on secondary)");
	}
	{
		EngineOptions pd = base;
		pd.mode = ExecMode::PrefillDecode;
		pd.prefill_gpu = GpuChoice::Cpu;
		pd.decode_gpu = GpuChoice::Cpu;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pd, &err) == 0 && eng.generate(p1, 5u, st, nullptr, &err) == 0,
		      "E2B PrefillDecode: " + err);
		CHECK(st.generated_ids == ref_p1.generated_ids,
		      "E2B PrefillDecode matches SingleCpu");
	}
	{
		/* PrefillAccel split_layer=4 is valid even past first_kv_producer_layer=2 */
		EngineOptions pa = base;
		pa.mode = ExecMode::PrefillAccel;
		pa.prefill_gpu = GpuChoice::Cpu;
		pa.decode_gpu = GpuChoice::Cpu;
		pa.split_layer = 4u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pa, &err) == 0 && eng.generate(p1, 5u, st, nullptr, &err) == 0,
		      "E2B PrefillAccel split_layer=4: " + err);
		CHECK(st.generated_ids == ref_p1.generated_ids,
		      "E2B PrefillAccel matches SingleCpu");
	}

	/* RAM + .cpx SSD PrefixCache parity */
	const fs::path cache_dir = dir.path / "cpx_cache";
	EngineOptions cached = base;
	cached.prefix_cache_slots = 4u;
	cached.prefix_cache_disk_mb = 32u;
	cached.prefix_cache_dir = cache_dir.string();
	{
		DualGpuEngine eng1;
		CHECK(eng1.init(cached, &err) == 0, "E2B PrefixCache eng1 init: " + err);
		GenerateRequest req1{};
		req1.prompt_ids = p1;
		req1.max_tokens = 2u;
		req1.prefix_checkpoint_pos = 16u;
		RunStats st1, st_ram;
		CHECK(eng1.generate(req1, st1, nullptr, &err) == 0, "E2B cold p1");
		CHECK(eng1.generate(p2, 5u, st_ram, nullptr, &err) == 0, "E2B RAM hit p2");
		CHECK(st_ram.prefix_cache_hit && st_ram.cached_prompt_tokens == 16u,
		      "E2B RAM prefix cache hit 16 tokens");
		CHECK(st_ram.generated_ids == ref_p2.generated_ids,
		      "E2B RAM prefix cache hit matches SingleCpu");
	}
	{
		/* Cold restart hitting .cpx SSD cache */
		DualGpuEngine eng2;
		CHECK(eng2.init(cached, &err) == 0, "E2B SSD PrefixCache eng2 init: " + err);
		RunStats st_ssd;
		CHECK(eng2.generate(p3, 5u, st_ssd, nullptr, &err) == 0, "E2B SSD hit p3");
		CHECK(st_ssd.prefix_cache_hit && st_ssd.cached_prompt_tokens == 16u,
		      "E2B .cpx SSD prefix cache hit 16 tokens");
		CHECK(st_ssd.generated_ids == ref_p3.generated_ids,
		      "E2B .cpx SSD prefix cache hit matches SingleCpu");
	}
}

/* -------------------------------------------------------------------------- */
/* Test 4: Synthetic 26B-A4B Parallel Dense + MoE End-to-End                  */
/* -------------------------------------------------------------------------- */

void test_26b_moe_end_to_end()
{
	TempDir dir("26b");
	const fs::path gguf_path = dir.path / "26b.gguf";
	const fs::path hf_dir = dir.path / "hf";
	fs::create_directories(hf_dir);

	Moe26bSpec spec{};
	build_synthetic_26b(spec, gguf_path, hf_dir);

	std::string err;
	std::unique_ptr<ModelStore> g_store, h_store;
	CHECK(open_model_store(gguf_path.string(), g_store, &err) == 0 && g_store != nullptr,
	      "open 26B GGUF store: " + err);
	CHECK(open_model_store(hf_dir.string(), h_store, &err) == 0 && h_store != nullptr,
	      "open 26B HF store: " + err);
	if (!g_store || !h_store)
		return;
	CHECK(!h_store->has_vision_weights(), "HF 26B strips vision keys cleanly");

	ModelConfig g_cfg{}, h_cfg{};
	CHECK(g_store->parse_model_config(g_cfg, &err) == 0, "parse 26B GGUF config: " + err);
	CHECK(h_store->parse_model_config(h_cfg, &err) == 0, "parse 26B HF config: " + err);

	const std::vector<int32_t> prompt = {4, 7, 11, 15, 22};
	auto run_cpu = [&](const ModelStore &st, const ModelConfig &cfg, std::vector<float> &logits,
	                   bool capture_scope) {
		auto b = create_cpu_backend();
		CHECK(b->load_model(st, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "26B CPU load_model");
		KvPoolConfig kvc{};
		kvc.max_slots = 1u;
		kvc.max_seq_len = 128u;
		kvc.kv_type_k = KvCacheType::F16;
		kvc.kv_type_v = KvCacheType::F16;
		kvc.prefill_chunk = 16u;
		CHECK(b->alloc_state_paged(kvc) == 0, "26B alloc_state_paged");
		BatchItem bi{0u, static_cast<uint32_t>(prompt.size() - 1u)};
		CHECK(b->reserve_batch_kv_blocks(&bi, 1u) == 0, "26B reserve kv");
		scope::ScopePlan splan{};
		scope::ScopeStepCapture scap{};
		if (capture_scope) {
			splan.flags = scope::kScopeCaptureRouting;
			CHECK(b->scope_capability() != nullptr, "ScopeCapability expected");
			b->scope_capability()->set_scope_context(&splan, &scap);
		}
		CHECK(b->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0,
		      "26B embed");
		CHECK(b->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
		                              static_cast<uint32_t>(prompt.size())) == 0,
		      "26B forward");
		if (capture_scope) {
			b->scope_capability()->set_scope_context(nullptr, nullptr);
			CHECK(scap.n_moe_layers == cfg.n_layers &&
			              scap.expert_k == cfg.n_experts_used,
			      "26B Scope captures all 4 parallel MoE layers with top_k=2");
			CHECK(scap.expert_ids.size() ==
			              static_cast<size_t>(cfg.n_layers) * cfg.n_experts_used,
			      "26B Scope expert_ids size matches");
		}
		logits.resize(cfg.vocab_size);
		CHECK(b->final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
		                                logits.data()) == 0,
		      "26B head");
	};

	std::vector<float> g_logits, h_logits;
	run_cpu(*g_store, g_cfg, g_logits, true);
	run_cpu(*h_store, h_cfg, h_logits, false);
	const float gh_diff = max_abs_diff(g_logits, h_logits);
	CHECK(gh_diff < 1e-4f,
	      "26B GGUF vs HF exact parity (diff=" + std::to_string(gh_diff) + ")");

	/* DualGpuEngine: SingleCpu, LayerSplit, ExpertSplit, PrefillDecode, PrefillAccel */
	EngineOptions base{};
	base.model_path = gguf_path.string();
	base.mode = ExecMode::SingleCpu;
	base.context_len = 128u;
	base.prefill_chunk = 16u;
	base.prefix_cache_slots = 0u;
	base.temperature = 0.0f;

	RunStats ref_st;
	{
		DualGpuEngine eng;
		CHECK(eng.init(base, &err) == 0 &&
		              eng.generate(prompt, 5u, ref_st, nullptr, &err) == 0,
		      "26B SingleCpu: " + err);
	}
	{
		EngineOptions ls = base;
		ls.mode = ExecMode::LayerSplit;
		ls.first_gpu = GpuChoice::Cpu;
		ls.second_gpu = GpuChoice::Cpu;
		ls.split_layer = 2u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(ls, &err) == 0 && eng.generate(prompt, 5u, st, nullptr, &err) == 0,
		      "26B LayerSplit: " + err);
		CHECK(st.generated_ids == ref_st.generated_ids, "26B LayerSplit matches SingleCpu");
	}
	{
		EngineOptions es = base;
		es.mode = ExecMode::ExpertSplit;
		es.first_gpu = GpuChoice::Cpu;
		es.second_gpu = GpuChoice::Cpu;
		es.expert_ratio = 0.5f;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(es, &err) == 0 && eng.generate(prompt, 5u, st, nullptr, &err) == 0,
		      "26B ExpertSplit: " + err);
		CHECK(st.generated_ids == ref_st.generated_ids,
		      "26B ExpertSplit matches SingleCpu");
	}
	{
		EngineOptions pd = base;
		pd.mode = ExecMode::PrefillDecode;
		pd.prefill_gpu = GpuChoice::Cpu;
		pd.decode_gpu = GpuChoice::Cpu;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pd, &err) == 0 && eng.generate(prompt, 5u, st, nullptr, &err) == 0,
		      "26B PrefillDecode: " + err);
		CHECK(st.generated_ids == ref_st.generated_ids,
		      "26B PrefillDecode matches SingleCpu");
	}
	{
		EngineOptions pa = base;
		pa.mode = ExecMode::PrefillAccel;
		pa.prefill_gpu = GpuChoice::Cpu;
		pa.decode_gpu = GpuChoice::Cpu;
		pa.split_layer = 2u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pa, &err) == 0 && eng.generate(prompt, 5u, st, nullptr, &err) == 0,
		      "26B PrefillAccel: " + err);
		CHECK(st.generated_ids == ref_st.generated_ids,
		      "26B PrefillAccel matches SingleCpu");
	}
}

} /* anonymous namespace */

int main()
{
	test_proportional_rope_and_config_helpers();
	test_hf_config_tokenizer_and_fit();
	test_e2b_end_to_end();
	test_26b_moe_end_to_end();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_gemma4: %d FAILURE(S)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_gemma4: ALL PASS\n");
	return 0;
}
