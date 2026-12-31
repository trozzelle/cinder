/*
 * Cinder: tests/test_engine_phi4.cpp
 *
 * Unit & CPU reference oracle tests for Phi-3 / Phi-4 (ArchKind::Phi3):
 * LongRoPE math & regime switching, ModelWeightManifest fused QKV & gate_up
 * resolution, HF & GGUF config/tensor loaders, tokenizer (<|end|> EOG & chat
 * fallback), and CpuRefBackend fused vs. split exactness + prefix cache tests.
 */
#include "backend/common/backend.h"
#include "formats/gguf.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "backend/common/kv_block_pool.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "core/rope_math.h"
#include "runtime/scheduler/scheduler.h"
#include "text/tokenizer.h"
#include "text/tool_call.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace cinder;
namespace fs = std::filesystem;

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

struct MiniGgufWriter {
	std::vector<uint8_t> kv_buf;
	std::vector<uint8_t> ti_buf;
	std::vector<uint8_t> data_buf;
	uint64_t n_kv = 0u;
	uint64_t n_tensors = 0u;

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

	void add_str(const std::string &k, const std::string &v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 8u);
		push_str(kv_buf, v);
		n_kv++;
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 4u);
		push_u32(kv_buf, v);
		n_kv++;
	}
	void add_f32(const std::string &k, float v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 6u);
		push_f32(kv_buf, v);
		n_kv++;
	}
	void add_str_arr(const std::string &k, const std::vector<std::string> &vals)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 9u);
		push_u32(kv_buf, 8u);
		push_u64(kv_buf, vals.size());
		for (const std::string &s : vals)
			push_str(kv_buf, s);
		n_kv++;
	}
	void add_f32_tensor_vals(const std::string &name, const std::vector<uint64_t> &dims,
	                         const std::vector<float> &vals)
	{
		while ((data_buf.size() & 31u) != 0u)
			data_buf.push_back(0u);
		const uint64_t off = data_buf.size();
		push_str(ti_buf, name);
		push_u32(ti_buf, static_cast<uint32_t>(dims.size()));
		for (uint64_t d : dims)
			push_u64(ti_buf, d);
		push_u32(ti_buf, 0u);
		push_u64(ti_buf, off);
		const size_t nb = vals.size() * sizeof(float);
		const size_t cur = data_buf.size();
		data_buf.resize(cur + nb);
		std::memcpy(data_buf.data() + cur, vals.data(), nb);
		n_tensors++;
	}

	bool write_file(const std::string &path) const
	{
		std::vector<uint8_t> out;
		out.insert(out.end(), {'G', 'G', 'U', 'F'});
		push_u32(out, 3u);
		push_u64(out, n_tensors);
		push_u64(out, n_kv);
		out.insert(out.end(), kv_buf.begin(), kv_buf.end());
		out.insert(out.end(), ti_buf.begin(), ti_buf.end());
		while ((out.size() & 31u) != 0u)
			out.push_back(0u);
		out.insert(out.end(), data_buf.begin(), data_buf.end());
		FILE *f = std::fopen(path.c_str(), "wb");
		if (!f)
			return false;
		const bool ok = std::fwrite(out.data(), 1u, out.size(), f) == out.size();
		std::fclose(f);
		return ok;
	}
};

std::string make_temp_dir(const char *tag)
{
	std::string tmpl = std::string("/tmp/cinder_") + tag + "_XXXXXX";
	std::vector<char> buf(tmpl.begin(), tmpl.end());
	buf.push_back('\0');
	char *res = ::mkdtemp(buf.data());
	return res ? std::string(res) : std::string();
}

void write_text(const std::string &path, const std::string &content)
{
	std::ofstream f(path, std::ios::binary);
	f.write(content.data(), static_cast<std::streamsize>(content.size()));
}

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.08f)
{
	std::vector<float> v(n);
	uint32_t x = seed ? seed : 1u;
	for (size_t i = 0u; i < n; i++) {
		x ^= x << 13;
		x ^= x >> 17;
		x ^= x << 5;
		const float f =
			static_cast<float>(static_cast<int32_t>(x & 0xFFFFu) - 32768) / 32768.0f;
		v[i] = f * scale;
	}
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

void write_safetensors_f32(
	const std::string &path,
	const std::vector<std::pair<std::string,
                                    std::pair<std::vector<uint64_t>, std::vector<float>>>> &tensors)
{
	JsonValue hdr = JsonValue::make_object();
	std::vector<uint8_t> data;
	for (const auto &entry : tensors) {
		const size_t start = data.size();
		const size_t nb = entry.second.second.size() * sizeof(float);
		data.resize(start + nb);
		if (nb > 0u)
			std::memcpy(data.data() + start, entry.second.second.data(), nb);
		JsonValue info = JsonValue::make_object();
		info["dtype"] = "F32";
		JsonValue shape = JsonValue::make_array();
		for (uint64_t d : entry.second.first)
			shape.push_back(static_cast<int64_t>(d));
		info["shape"] = std::move(shape);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(start));
		offs.push_back(static_cast<int64_t>(start + nb));
		info["data_offsets"] = std::move(offs);
		hdr[entry.first] = std::move(info);
	}
	const std::string hstr = json_stringify(hdr);
	const uint64_t hlen = hstr.size();
	FILE *f = std::fopen(path.c_str(), "wb");
	CHECK(f != nullptr, "open safetensors for write");
	if (!f)
		return;
	uint8_t le[8];
	for (int i = 0; i < 8; i++)
		le[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFu);
	std::fwrite(le, 1u, 8u, f);
	std::fwrite(hstr.data(), 1u, hstr.size(), f);
	if (!data.empty())
		std::fwrite(data.data(), 1u, data.size(), f);
	std::fclose(f);
}

void test_longrope_math()
{
	RopeScalingParams rs;
	rs.type = RopeScalingType::LongRope;
	rs.orig_ctx = 4096u;
	rs.longrope_max_pos = 131072u;
	rs.short_factors = {1.0f, 1.5f, 2.0f, 2.5f};
	rs.long_factors = {2.0f, 4.0f, 8.0f, 16.0f};

	std::vector<float> inv_short, inv_long;
	float ms_short = 0.0f, ms_long = 0.0f;
	CHECK(!rope_longrope_uses_long(rs, 2048u), "ctx <= orig_ctx selects short_factors");
	CHECK(rope_longrope_uses_long(rs, 8192u), "ctx > orig_ctx selects long_factors");
	CHECK(rope_longrope_uses_long(rs, 0u), "runtime_ctx=0 falls back to longrope_max_pos");

	CHECK(compute_rope_inv_freq(8u, 10000.0f, rs, inv_short, ms_short, 2048u) == 0,
	      "compute_rope_inv_freq short regime succeeds");
	CHECK(compute_rope_inv_freq(8u, 10000.0f, rs, inv_long, ms_long, 8192u) == 0,
	      "compute_rope_inv_freq long regime succeeds");

	const float expect_ms =
		static_cast<float>(std::sqrt(1.0 + std::log(131072.0 / 4096.0) / std::log(4096.0)));
	CHECK(std::fabs(ms_short - expect_ms) < 1e-6f, "LongRoPE short mscale matches formula");
	CHECK(std::fabs(ms_long - expect_ms) < 1e-6f, "LongRoPE long mscale matches formula");
	for (uint32_t i = 0u; i < 4u; i++) {
		const float base = static_cast<float>(std::pow(10000.0, -2.0 * i / 8.0));
		CHECK(std::fabs(inv_short[i] - base / rs.short_factors[i]) < 1e-6f,
		      "LongRoPE short inv_freq matches");
		CHECK(std::fabs(inv_long[i] - base / rs.long_factors[i]) < 1e-6f,
		      "LongRoPE long inv_freq matches");
	}

	/* Explicit attention_factor overrides computed mscale. */
	rs.attention_factor = 1.25f;
	CHECK(compute_rope_inv_freq(8u, 10000.0f, rs, inv_short, ms_short, 2048u) == 0,
	      "LongRoPE explicit attention_factor succeeds");
	CHECK(std::fabs(ms_short - 1.25f) < 1e-6f, "LongRoPE explicit attention_factor wins");

	/* Explicit factor > 1.0 drives mscale even when longrope_max_pos == orig_ctx. */
	RopeScalingParams rs_factor = rs;
	rs_factor.attention_factor = 0.0f;
	rs_factor.longrope_max_pos = rs_factor.orig_ctx;
	rs_factor.factor = 8.0f;
	CHECK(compute_rope_inv_freq(8u, 10000.0f, rs_factor, inv_short, ms_short, 2048u) == 0,
	      "LongRoPE explicit scaling.factor succeeds");
	const float expect_factor_ms =
		static_cast<float>(std::sqrt(1.0 + std::log(8.0) / std::log(4096.0)));
	CHECK(std::fabs(ms_short - expect_factor_ms) < 1e-6f,
	      "LongRoPE scaling.factor > 1.0 drives mscale");

	/* Empty short_factors defaults to 1.0. */
	RopeScalingParams rs_long_only = rs;
	rs_long_only.attention_factor = 0.0f;
	rs_long_only.short_factors.clear();
	CHECK(compute_rope_inv_freq(8u, 10000.0f, rs_long_only, inv_short, ms_short, 1024u) == 0,
	      "LongRoPE empty short_factors defaults to 1.0");
	CHECK(std::fabs(inv_short[1] - static_cast<float>(std::pow(10000.0, -2.0 / 8.0))) < 1e-6f,
	      "LongRoPE default factor is 1.0");

	/* Validation error cases. */
	RopeScalingParams bad = rs;
	bad.orig_ctx = 0u;
	CHECK(compute_rope_inv_freq(8u, 10000.0f, bad, inv_short, ms_short, 2048u) == -EINVAL,
	      "LongRoPE rejects orig_ctx == 0");

	bad = rs;
	bad.short_factors = {1.0f, 2.0f};
	CHECK(compute_rope_inv_freq(8u, 10000.0f, bad, inv_short, ms_short, 2048u) == -EINVAL,
	      "LongRoPE rejects wrong-length short_factors");

	bad = rs;
	bad.long_factors[2] = 0.0f;
	CHECK(compute_rope_inv_freq(8u, 10000.0f, bad, inv_short, ms_short, 8192u) == -EINVAL,
	      "LongRoPE rejects non-positive factor");
}

void test_hf_phi4_parsing_and_mapping()
{
	const std::string cfg_str = R"({
		"model_type": "phi3",
		"vocab_size": 100352,
		"hidden_size": 3072,
		"intermediate_size": 8192,
		"num_hidden_layers": 32,
		"num_attention_heads": 24,
		"num_key_value_heads": 8,
		"head_dim": 128,
		"max_position_embeddings": 131072,
		"original_max_position_embeddings": 4096,
		"partial_rotary_factor": 0.75,
		"sliding_window": 2048,
		"rms_norm_eps": 1e-5,
		"rope_theta": 10000.0,
		"rope_scaling": {
			"type": "longrope",
			"short_factor": [1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,
			                 1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,
			                 1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,
			                 1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],
			"long_factor":  [2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,
			                 2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,
			                 2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,
			                 2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0]
		}
	})";
	JsonValue root;
	std::string err;
	CHECK(json_parse(cfg_str, root, &err) == 0, "parse Phi-4 config.json");
	ModelConfig cfg;
	CHECK(hf_parse_model_config_json(root, cfg, &err) == 0, "hf_parse_model_config_json phi3");
	CHECK(cfg.arch == ArchKind::Phi3, "arch == ArchKind::Phi3");
	CHECK(cfg.rope_neox, "Phi3 uses NeoX RoPE");
	CHECK(cfg.rotary_dim == 96u, "partial_rotary_factor=0.75 on head_dim=128 -> rotary_dim=96");
	CHECK(cfg.sliding_window == 2048u, "sliding_window parsed");
	CHECK(cfg.rope_scaling.type == RopeScalingType::LongRope, "LongRoPE type parsed");
	CHECK(cfg.rope_scaling.orig_ctx == 4096u,
	      "original_max_position_embeddings fallback parsed");
	CHECK(cfg.rope_scaling.longrope_max_pos == 131072u, "longrope_max_pos parsed");
	CHECK(cfg.rope_scaling.short_factors.size() == 48u, "short_factors size == 48");
	CHECK(cfg.rope_scaling.long_factors.size() == 48u, "long_factors size == 48");

	/* Tensor canonicalization */
	std::string canon;
	CHECK(hf_map_to_canonical("layers.0.self_attn.qkv_proj.weight", cfg, canon) &&
	              canon == "blk.0.attn_qkv.weight",
	      "map self_attn.qkv_proj.weight");
	CHECK(hf_map_to_canonical("layers.0.self_attn.qkv_proj.bias", cfg, canon) &&
	              canon == "blk.0.attn_qkv.bias",
	      "map self_attn.qkv_proj.bias");
	CHECK(hf_map_to_canonical("layers.0.mlp.gate_up_proj.weight", cfg, canon) &&
	              canon == "blk.0.ffn_gate_up.weight",
	      "map mlp.gate_up_proj.weight");
	CHECK(hf_map_to_canonical("layers.0.mlp.gate_up_proj.bias", cfg, canon) &&
	              canon == "blk.0.ffn_gate_up.bias",
	      "map mlp.gate_up_proj.bias");
	CHECK(hf_map_to_canonical("layers.0.mlp.gate_proj.bias", cfg, canon) &&
	              canon == "blk.0.ffn_gate.bias",
	      "map mlp.gate_proj.bias");

	/* Sentinel sliding_window >= max_position_embeddings clamps to 0 (full causal attention). */
	JsonValue sentinel_root = root;
	sentinel_root["sliding_window"] = 262144;
	ModelConfig sentinel_cfg;
	CHECK(hf_parse_model_config_json(sentinel_root, sentinel_cfg, &err) == 0 &&
	              sentinel_cfg.sliding_window == 0u && !sentinel_cfg.has_any_swa(),
	      "HF Phi3 clamps sentinel sliding_window >= max_seq_len to 0");

	/* Omitted original_max_position_embeddings falls back to max_position_embeddings. */
	JsonValue no_orig_root = root;
	no_orig_root.as_object().erase("original_max_position_embeddings");
	ModelConfig no_orig_cfg;
	CHECK(hf_parse_model_config_json(no_orig_root, no_orig_cfg, &err) == 0 &&
	              no_orig_cfg.rope_scaling.orig_ctx == 131072u,
	      "HF LongRoPE falls back orig_ctx to max_position_embeddings when omitted");

	/* Accept model_type == "phi4" and rope_scaling.type == "su". */
	JsonValue phi4_root = root;
	phi4_root["model_type"] = "phi4";
	phi4_root["rope_scaling"]["type"] = "su";
	ModelConfig phi4_cfg;
	CHECK(hf_parse_model_config_json(phi4_root, phi4_cfg, &err) == 0 &&
	              phi4_cfg.arch == ArchKind::Phi3 &&
	              phi4_cfg.rope_scaling.type == RopeScalingType::LongRope,
	      "model_type=phi4 and rope_scaling.type=su accepted");

	/* Reject invalid partial_rotary_factor. */
	JsonValue bad_prf = root;
	bad_prf["partial_rotary_factor"] = 1.5;
	ModelConfig bad_cfg;
	CHECK(hf_parse_model_config_json(bad_prf, bad_cfg, &err) == -EINVAL,
	      "reject partial_rotary_factor > 1.0");

	JsonValue odd_prf = root;
	odd_prf["head_dim"] = 10;
	odd_prf["partial_rotary_factor"] = 0.7; /* round(7.0) = 7 (odd) */
	CHECK(hf_parse_model_config_json(odd_prf, bad_cfg, &err) == -EINVAL,
	      "reject odd rotary_dim from partial_rotary_factor");
}

struct SyntheticPhiWeights {
	uint32_t vocab = 64u;
	uint32_t d_model = 32u;
	uint32_t n_layers = 2u;
	uint32_t n_heads = 4u;
	uint32_t n_kv_heads = 2u;
	uint32_t head_dim = 8u;
	uint32_t rotary_dim = 6u;
	uint32_t d_ff = 48u;
	uint32_t orig_ctx = 16u;
	uint32_t max_seq = 64u;
	std::vector<float> emb;
	std::vector<float> out_norm;
	std::vector<float> lm_head;
	std::vector<float> rf_short = {1.0f, 1.25f, 1.5f};
	std::vector<float> rf_long = {2.0f, 3.0f, 4.5f};
	struct Layer {
		std::vector<float> attn_norm, ffn_norm;
		std::vector<float> wq, wk, wv, wo;
		std::vector<float> bq, bk, bv, bo;
		std::vector<float> wg, wu, wd;
		std::vector<float> bgu, bd;
	};
	std::vector<Layer> layers;

	SyntheticPhiWeights()
	{
		emb = det_weights(static_cast<size_t>(vocab) * d_model, 101u, 0.25f);
		out_norm.assign(d_model, 1.0f);
		lm_head = det_weights(static_cast<size_t>(vocab) * d_model, 102u, 0.2f);
		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		layers.resize(n_layers);
		for (uint32_t l = 0u; l < n_layers; l++) {
			auto &lw = layers[l];
			const uint32_t b = 1000u + l * 100u;
			lw.attn_norm.assign(d_model, 1.0f);
			lw.ffn_norm.assign(d_model, 1.0f);
			lw.wq = det_weights(static_cast<size_t>(qdim) * d_model, b + 1u);
			lw.wk = det_weights(static_cast<size_t>(kvdim) * d_model, b + 2u);
			lw.wv = det_weights(static_cast<size_t>(kvdim) * d_model, b + 3u);
			lw.wo = det_weights(static_cast<size_t>(d_model) * qdim, b + 4u);
			lw.bq = det_weights(qdim, b + 5u, 0.03f);
			lw.bk = det_weights(kvdim, b + 6u, 0.03f);
			lw.bv = det_weights(kvdim, b + 7u, 0.03f);
			lw.bo = det_weights(d_model, b + 8u, 0.03f);
			lw.wg = det_weights(static_cast<size_t>(d_ff) * d_model, b + 9u);
			lw.wu = det_weights(static_cast<size_t>(d_ff) * d_model, b + 10u);
			lw.wd = det_weights(static_cast<size_t>(d_model) * d_ff, b + 11u);
			lw.bgu = det_weights(2u * d_ff, b + 12u, 0.02f);
			lw.bd = det_weights(d_model, b + 13u, 0.02f);
		}
	}

	bool write_gguf(const std::string &path, bool fused) const
	{
		MiniGgufWriter w;
		w.add_str("general.architecture", "phi3");
		w.add_u32("phi3.context_length", max_seq);
		w.add_u32("phi3.embedding_length", d_model);
		w.add_u32("phi3.block_count", n_layers);
		w.add_u32("phi3.feed_forward_length", d_ff);
		w.add_u32("phi3.attention.head_count", n_heads);
		w.add_u32("phi3.attention.head_count_kv", n_kv_heads);
		w.add_u32("phi3.attention.key_length", head_dim);
		w.add_u32("phi3.rope.dimension_count", rotary_dim);
		w.add_f32("phi3.attention.layer_norm_rms_epsilon", 1e-5f);
		w.add_f32("phi3.rope.freq_base", 10000.0f);
		w.add_u32("phi3.attention.sliding_window",
		          max_seq * 2u); /* sentinel >= max_seq -> clamped to 0 */
		w.add_u32("phi3.rope.scaling.original_context_length", orig_ctx);
		w.add_str("tokenizer.ggml.model", "gpt2");
		std::vector<std::string> toks(vocab);
		for (uint32_t i = 0u; i < vocab; i++)
			toks[i] = "t" + std::to_string(i);
		toks[1] = "<|endoftext|>";
		toks[2] = "<|end|>";
		w.add_str_arr("tokenizer.ggml.tokens", toks);
		w.add_u32("tokenizer.ggml.eos_token_id", 1u);

		w.add_f32_tensor_vals("token_embd.weight", {d_model, vocab}, emb);
		w.add_f32_tensor_vals("output_norm.weight", {d_model}, out_norm);
		w.add_f32_tensor_vals("output.weight", {d_model, vocab}, lm_head);
		w.add_f32_tensor_vals("rope_factors_short.weight", {rotary_dim / 2u}, rf_short);
		w.add_f32_tensor_vals("rope_factors_long.weight", {rotary_dim / 2u}, rf_long);

		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		for (uint32_t l = 0u; l < n_layers; l++) {
			const auto &lw = layers[l];
			const std::string p = "blk." + std::to_string(l) + ".";
			w.add_f32_tensor_vals(p + "attn_norm.weight", {d_model}, lw.attn_norm);
			w.add_f32_tensor_vals(p + "ffn_norm.weight", {d_model}, lw.ffn_norm);
			if (fused) {
				std::vector<float> qkv;
				qkv.insert(qkv.end(), lw.wq.begin(), lw.wq.end());
				qkv.insert(qkv.end(), lw.wk.begin(), lw.wk.end());
				qkv.insert(qkv.end(), lw.wv.begin(), lw.wv.end());
				w.add_f32_tensor_vals(p + "attn_qkv.weight",
				                      {d_model, qdim + 2u * kvdim}, qkv);
				std::vector<float> bqkv;
				bqkv.insert(bqkv.end(), lw.bq.begin(), lw.bq.end());
				bqkv.insert(bqkv.end(), lw.bk.begin(), lw.bk.end());
				bqkv.insert(bqkv.end(), lw.bv.begin(), lw.bv.end());
				w.add_f32_tensor_vals(p + "attn_qkv.bias", {qdim + 2u * kvdim},
				                      bqkv);
			} else {
				w.add_f32_tensor_vals(p + "attn_q.weight", {d_model, qdim}, lw.wq);
				w.add_f32_tensor_vals(p + "attn_k.weight", {d_model, kvdim}, lw.wk);
				w.add_f32_tensor_vals(p + "attn_v.weight", {d_model, kvdim}, lw.wv);
				w.add_f32_tensor_vals(p + "attn_q.bias", {qdim}, lw.bq);
				w.add_f32_tensor_vals(p + "attn_k.bias", {kvdim}, lw.bk);
				w.add_f32_tensor_vals(p + "attn_v.bias", {kvdim}, lw.bv);
			}
			w.add_f32_tensor_vals(p + "attn_output.weight", {qdim, d_model}, lw.wo);
			w.add_f32_tensor_vals(p + "attn_output.bias", {d_model}, lw.bo);

			if (fused) {
				/* GGUF phi3 convention: fused 2*d_ff rows in ffn_up.{weight,bias} (no ffn_gate). */
				std::vector<float> gu;
				gu.insert(gu.end(), lw.wg.begin(), lw.wg.end());
				gu.insert(gu.end(), lw.wu.begin(), lw.wu.end());
				w.add_f32_tensor_vals(p + "ffn_up.weight", {d_model, 2u * d_ff},
				                      gu);
				w.add_f32_tensor_vals(p + "ffn_up.bias", {2u * d_ff}, lw.bgu);
			} else {
				w.add_f32_tensor_vals(p + "ffn_gate.weight", {d_model, d_ff},
				                      lw.wg);
				w.add_f32_tensor_vals(p + "ffn_up.weight", {d_model, d_ff}, lw.wu);
				std::vector<float> bg(lw.bgu.begin(), lw.bgu.begin() + d_ff);
				std::vector<float> bu(lw.bgu.begin() + d_ff, lw.bgu.end());
				w.add_f32_tensor_vals(p + "ffn_gate.bias", {d_ff}, bg);
				w.add_f32_tensor_vals(p + "ffn_up.bias", {d_ff}, bu);
			}
			w.add_f32_tensor_vals(p + "ffn_down.weight", {d_ff, d_model}, lw.wd);
			w.add_f32_tensor_vals(p + "ffn_down.bias", {d_model}, lw.bd);
		}
		return w.write_file(path);
	}

	void write_hf_dir(const std::string &dir) const
	{
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "phi3";
		cfg["vocab_size"] = static_cast<int64_t>(vocab);
		cfg["hidden_size"] = static_cast<int64_t>(d_model);
		cfg["intermediate_size"] = static_cast<int64_t>(d_ff);
		cfg["num_hidden_layers"] = static_cast<int64_t>(n_layers);
		cfg["num_attention_heads"] = static_cast<int64_t>(n_heads);
		cfg["num_key_value_heads"] = static_cast<int64_t>(n_kv_heads);
		cfg["head_dim"] = static_cast<int64_t>(head_dim);
		cfg["partial_rotary_factor"] =
			static_cast<double>(rotary_dim) / static_cast<double>(head_dim);
		cfg["max_position_embeddings"] = static_cast<int64_t>(max_seq);
		cfg["original_max_position_embeddings"] = static_cast<int64_t>(orig_ctx);
		cfg["rms_norm_eps"] = 1e-5;
		cfg["rope_theta"] = 10000.0;
		cfg["tie_word_embeddings"] = false;
		JsonValue rs = JsonValue::make_object();
		rs["type"] = "longrope";
		JsonValue sf = JsonValue::make_array();
		for (float f : rf_short)
			sf.push_back(static_cast<double>(f));
		JsonValue lf = JsonValue::make_array();
		for (float f : rf_long)
			lf.push_back(static_cast<double>(f));
		rs["short_factor"] = std::move(sf);
		rs["long_factor"] = std::move(lf);
		cfg["rope_scaling"] = std::move(rs);
		write_text(dir + "/config.json", json_stringify(cfg));

		std::vector<std::pair<std::string,
		                      std::pair<std::vector<uint64_t>, std::vector<float>>>>
			ts;
		ts.push_back({"model.embed_tokens.weight", {{vocab, d_model}, emb}});
		ts.push_back({"model.norm.weight", {{d_model}, out_norm}});
		ts.push_back({"lm_head.weight", {{vocab, d_model}, lm_head}});
		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		for (uint32_t l = 0u; l < n_layers; l++) {
			const auto &lw = layers[l];
			const std::string p = "model.layers." + std::to_string(l) + ".";
			ts.push_back({p + "input_layernorm.weight", {{d_model}, lw.attn_norm}});
			ts.push_back(
				{p + "post_attention_layernorm.weight", {{d_model}, lw.ffn_norm}});
			std::vector<float> qkv;
			qkv.insert(qkv.end(), lw.wq.begin(), lw.wq.end());
			qkv.insert(qkv.end(), lw.wk.begin(), lw.wk.end());
			qkv.insert(qkv.end(), lw.wv.begin(), lw.wv.end());
			ts.push_back({p + "self_attn.qkv_proj.weight",
			              {{qdim + 2u * kvdim, d_model}, qkv}});
			std::vector<float> bqkv;
			bqkv.insert(bqkv.end(), lw.bq.begin(), lw.bq.end());
			bqkv.insert(bqkv.end(), lw.bk.begin(), lw.bk.end());
			bqkv.insert(bqkv.end(), lw.bv.begin(), lw.bv.end());
			ts.push_back({p + "self_attn.qkv_proj.bias", {{qdim + 2u * kvdim}, bqkv}});
			ts.push_back({p + "self_attn.o_proj.weight", {{d_model, qdim}, lw.wo}});
			ts.push_back({p + "self_attn.o_proj.bias", {{d_model}, lw.bo}});
			std::vector<float> gu;
			gu.insert(gu.end(), lw.wg.begin(), lw.wg.end());
			gu.insert(gu.end(), lw.wu.begin(), lw.wu.end());
			ts.push_back({p + "mlp.gate_up_proj.weight", {{2u * d_ff, d_model}, gu}});
			ts.push_back({p + "mlp.gate_up_proj.bias", {{2u * d_ff}, lw.bgu}});
			ts.push_back({p + "mlp.down_proj.weight", {{d_model, d_ff}, lw.wd}});
			ts.push_back({p + "mlp.down_proj.bias", {{d_model}, lw.bd}});
		}
		write_safetensors_f32(dir + "/model.safetensors", ts);
	}
};

std::vector<float> run_cpu_logits(const std::string &path, uint32_t runtime_ctx,
                                  const std::vector<int32_t> &prompt, bool step_by_step)
{
	std::unique_ptr<ModelStore> store;
	std::string err;
	int rc = open_model_store(path, store, &err);
	CHECK(rc == 0, ("open_model_store failed: " + err).c_str());
	if (rc != 0)
		return {};
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse_model_config");

	auto cpu = create_cpu_backend();
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load_model");
	KvPoolConfig kv{runtime_ctx,
	                2u,
	                0u,
	                KvCacheType::F16,
	                KvCacheType::F16,
	                RecurrentStateFormat::Fp32,
	                RecurrentStateFormat::Fp32,
	                8u};
	CHECK(cpu->alloc_state_paged(kv) == 0, "cpu alloc_state_paged");

	std::vector<float> logits(cfg.vocab_size, 0.0f);
	if (!step_by_step) {
		for (uint32_t p = 0u; p < prompt.size(); p++) {
			BatchItem cur{0u, p};
			CHECK(cpu->reserve_batch_kv_blocks(&cur, 1u) == 0, "reserve kv");
		}
		CHECK(cpu->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0,
		      "embed");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
		                                static_cast<uint32_t>(prompt.size())) == 0,
		      "run_layer_range_slot");
		CHECK(cpu->final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
		                                  logits.data()) == 0,
		      "lm_head");
	} else {
		for (uint32_t p = 0u; p < prompt.size(); p++) {
			BatchItem cur{0u, p};
			CHECK(cpu->reserve_batch_kv_blocks(&cur, 1u) == 0, "reserve kv step");
			CHECK(cpu->embed_tokens(&prompt[p], 1u) == 0, "embed step");
			CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, p, 1u) == 0,
			      "forward step");
		}
		CHECK(cpu->final_norm_and_lm_head(1u, true, logits.data()) == 0, "lm_head step");
	}
	return logits;
}

void test_gguf_hf_cpu_equivalence()
{
	const std::string dir = make_temp_dir("phi4_test");
	CHECK(!dir.empty(), "create temp dir");
	if (dir.empty())
		return;

	const std::string gguf_fused = dir + "/phi4_fused.gguf";
	const std::string gguf_split = dir + "/phi4_split.gguf";
	const std::string hf_dir = dir + "/hf_phi4";
	::mkdir(hf_dir.c_str(), 0700);

	SyntheticPhiWeights w;
	CHECK(w.write_gguf(gguf_fused, true), "write fused Phi-4 GGUF");
	CHECK(w.write_gguf(gguf_split, false), "write split Phi-4 GGUF");
	w.write_hf_dir(hf_dir);

	/* Verify GGUF tokenizer + fallback chat formatting. */
	{
		GgufFile gf;
		std::string err;
		CHECK(gf.open(gguf_fused, &err) == 0, "open fused GGUF");
		ModelConfig gcfg;
		CHECK(gf.parse_model_config(gcfg, &err) == 0, "parse fused GGUF config");
		CHECK(gcfg.arch == ArchKind::Phi3, "GGUF arch == Phi3");
		CHECK(gcfg.rope_neox, "GGUF Phi3 rope_neox == true");
		CHECK(gcfg.sliding_window == 0u && !gcfg.has_any_swa(),
		      "GGUF Phi3 clamps sentinel sliding_window >= max_seq_len to 0");
		CHECK(gcfg.rotary_dim == w.rotary_dim, "GGUF Phi3 rotary_dim matches");
		CHECK(gcfg.rope_scaling.type == RopeScalingType::LongRope,
		      "GGUF Phi3 LongRoPE detected from rope_factors tensors");
		CHECK(gcfg.rope_scaling.short_factors.size() == 3u &&
		              gcfg.rope_scaling.long_factors.size() == 3u,
		      "GGUF Phi3 short/long factor vectors loaded");

		Tokenizer tok;
		CHECK(tok.load_from_store(gf, &err) == 0, "load GGUF tokenizer");
		CHECK(tok.is_eos(2), "<|end|> registered as EOG");
		const std::string chat = tok.format_chat_prompt(ArchKind::Phi3, "Hi", "Sys");
		CHECK(chat == "<|system|>\nSys<|end|>\n<|user|>\nHi<|end|>\n<|assistant|>\n",
		      "Phi3 chat fallback matches expected format");
		CHECK(tool_call_format_for(ArchKind::Phi3, false) == ToolCallFormat::None,
		      "tool_call_format_for(Phi3) == None");

		ModelWeightManifest man;
		WeightLoadPlan lp;
		lp.layer_start = 0u;
		lp.layer_end = gcfg.n_layers;
		lp.load_embed = true;
		lp.load_head = true;
		CHECK(resolve_model_weights(gf, gcfg, lp, man) == 0,
		      "resolve_model_weights on fused GGUF Phi3");
		CHECK(man.layers[0].full_attn.qkv != nullptr &&
		              man.layers[0].dense_ffn.gate_up != nullptr,
		      "manifest resolves fused attn_qkv and ffn_up -> gate_up");
	}

	/* Verify fused GGUF == split GGUF == HF safetensors == step-by-step decode on CPU. */
	const std::vector<int32_t> prompt = {5, 11, 19, 3, 27, 42};
	const auto logits_fused_short = run_cpu_logits(gguf_fused, 16u, prompt, false);
	const auto logits_split_short = run_cpu_logits(gguf_split, 16u, prompt, false);
	const auto logits_hf_short = run_cpu_logits(hf_dir, 16u, prompt, false);
	const auto logits_step_short = run_cpu_logits(gguf_fused, 16u, prompt, true);

	CHECK(max_abs_diff(logits_fused_short, logits_split_short) < 1e-5f,
	      "CPU fused GGUF == split GGUF (short regime)");
	CHECK(max_abs_diff(logits_fused_short, logits_hf_short) < 1e-5f,
	      "CPU fused GGUF == HF safetensors (short regime)");
	CHECK(max_abs_diff(logits_fused_short, logits_step_short) < 1e-4f,
	      "CPU prefill == step-by-step decode (short regime)");

	/* Verify long regime (runtime_ctx = 32 > orig_ctx = 16) uses long_factors and matches split. */
	const auto logits_fused_long = run_cpu_logits(gguf_fused, 32u, prompt, false);
	const auto logits_split_long = run_cpu_logits(gguf_split, 32u, prompt, false);
	const auto logits_hf_long = run_cpu_logits(hf_dir, 32u, prompt, false);
	CHECK(max_abs_diff(logits_fused_long, logits_split_long) < 1e-5f,
	      "CPU fused GGUF == split GGUF (long regime)");
	CHECK(max_abs_diff(logits_fused_long, logits_hf_long) < 1e-5f,
	      "CPU fused GGUF == HF safetensors (long regime)");
	CHECK(max_abs_diff(logits_fused_short, logits_fused_long) > 1e-4f,
	      "LongRoPE short vs. long regime produces distinct logits");

	/* Verify PrefixCache snapshot/restore & batched decode parity on CPU. */
	{
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(gguf_fused, store, &err) == 0, "reopen fused GGUF");
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0, "parse config");
		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "load");
		KvPoolConfig kv{32u,
		                2u,
		                0u,
		                KvCacheType::F16,
		                KvCacheType::F16,
		                RecurrentStateFormat::Fp32,
		                RecurrentStateFormat::Fp32,
		                8u};
		CHECK(cpu->alloc_state_paged(kv) == 0, "alloc paged");

		for (uint32_t p = 0u; p < 4u; p++) {
			BatchItem b{0u, p};
			CHECK(cpu->reserve_batch_kv_blocks(&b, 1u) == 0, "reserve prefix");
		}
		CHECK(cpu->embed_tokens(prompt.data(), 4u) == 0, "embed prefix");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0, "fwd prefix");

		StateSnapshot snap;
		CHECK(cpu->capture_state_snapshot_slot(0u, 4u, 0u, snap) == 0, "capture_state");
		CHECK(cpu->restore_state_snapshot_slot(1u, snap, 4u, 0u) == 0,
		      "restore_state into slot 1");

		/* Decode remaining 2 tokens in batched 2-slot mode and compare to solo long logits. */
		for (uint32_t p = 4u; p < 6u; p++) {
			BatchItem items[2] = {{0u, p}, {1u, p}};
			int32_t toks[2] = {prompt[p], prompt[p]};
			CHECK(cpu->reserve_batch_kv_blocks(items, 2u) == 0, "reserve batch");
			CHECK(cpu->embed_tokens(toks, 2u) == 0, "embed batch");
			CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0,
			      "forward batch");
		}
		std::vector<float> all_l(2u * cfg.vocab_size);
		CHECK(cpu->final_norm_and_lm_head(2u, false, all_l.data()) == 0, "lm_head batch");
		std::vector<float> l0(all_l.begin(), all_l.begin() + cfg.vocab_size);
		std::vector<float> l1(all_l.begin() + cfg.vocab_size, all_l.end());
		CHECK(max_abs_diff(l0, logits_fused_long) < 1e-4f,
		      "batched slot 0 matches solo prefill");
		CHECK(max_abs_diff(l0, l1) < 1e-6f, "restored slot 1 matches slot 0");

		/* Verify rejected alloc_state_paged preserves active short-regime LongRoPE table. */
		KvPoolConfig kv_short{16u,
		                      1u,
		                      0u,
		                      KvCacheType::F16,
		                      KvCacheType::F16,
		                      RecurrentStateFormat::Fp32,
		                      RecurrentStateFormat::Fp32,
		                      8u};
		CHECK(cpu->alloc_state_paged(kv_short) == 0, "switch single backend to short");
		KvPoolConfig kv_bad = kv_short;
		kv_bad.max_seq_len = 0u;
		CHECK(cpu->alloc_state_paged(kv_bad) == -EINVAL,
		      "reject alloc_state_paged with max_seq_len == 0");
		for (uint32_t p = 0u; p < prompt.size(); p++) {
			BatchItem cur{0u, p};
			CHECK(cpu->reserve_batch_kv_blocks(&cur, 1u) == 0, "reserve after reject");
		}
		CHECK(cpu->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0,
		      "embed after reject");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
		                                static_cast<uint32_t>(prompt.size())) == 0,
		      "fwd after reject");
		std::vector<float> l_after_reject(cfg.vocab_size);
		CHECK(cpu->final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
		                                  l_after_reject.data()) == 0,
		      "lm_head after reject");
		CHECK(max_abs_diff(l_after_reject, logits_fused_short) < 1e-6f,
		      "rejected alloc_state_paged preserved short-regime LongRoPE table");
	}

	/* Cleanup temp files. */
	::unlink((hf_dir + "/config.json").c_str());
	::unlink((hf_dir + "/model.safetensors").c_str());
	::rmdir(hf_dir.c_str());
	::unlink(gguf_fused.c_str());
	::unlink(gguf_split.c_str());
	::rmdir(dir.c_str());
}

void test_phi4_model_fit_and_dual_gpu_integration()
{
	/* 1. model_fit sizing for Phi-4 14B (full attention after sentinel SWA clamp)
	 *    and Phi-3.5 / Phi-4-mini (real sliding_window < max_seq_len). */
	class EmptyStore : public ModelStore
	{
	public:
		bool is_open() const override
		{
			return true;
		}
		size_t file_size() const override
		{
			return 0u;
		}
		size_t shard_count() const override
		{
			return 1u;
		}
		int parse_model_config(ModelConfig &, std::string *) const override
		{
			return -ENOTSUP;
		}
		const TensorView *find_tensor(const std::string &) const override
		{
			return nullptr;
		}
		void for_each_tensor(const std::function<void(const std::string &,
		                                              const TensorView &)> &) const override
		{
		}
		int materialize_tensor(const TensorView &, std::vector<uint8_t> &, const uint8_t **,
		                       size_t *, std::string *) const override
		{
			return -ENOTSUP;
		}
	};
	EmptyStore empty_store;

	{
		ModelConfig p4{};
		p4.arch = ArchKind::Phi3;
		p4.n_layers = 40u;
		p4.d_model = 5120u;
		p4.d_ff = 17920u;
		p4.n_heads = 40u;
		p4.n_kv_heads = 10u;
		p4.head_dim = 128u;
		p4.rotary_dim = 128u;
		p4.max_seq_len = 16384u;
		p4.sliding_window = 0u;

		ModelFootprint fp{};
		CHECK(inspect_model_footprint_store(empty_store, p4, KvCacheType::F16,
		                                    KvCacheType::F16, fp) == 0,
		      "model_fit Phi-4 14B footprint succeeds");
		const uint64_t row_bytes = 10ull * (256ull + 256ull);
		CHECK(fp.kv_bytes_per_token == 40ull * row_bytes,
		      "Phi-4 14B charges kv_bytes_per_token across all 40 full-attention layers");
		CHECK(fp.recurrent_state_per_slot == 0u,
		      "Phi-4 14B has zero SWA ring recurrent_state_per_slot");
	}

	{
		ModelConfig p3_swa{};
		p3_swa.arch = ArchKind::Phi3;
		p3_swa.n_layers = 32u;
		p3_swa.d_model = 3072u;
		p3_swa.d_ff = 8192u;
		p3_swa.n_heads = 32u;
		p3_swa.n_kv_heads = 8u;
		p3_swa.head_dim = 96u;
		p3_swa.rotary_dim = 96u;
		p3_swa.max_seq_len = 131072u;
		p3_swa.sliding_window = 2048u;
		p3_swa.layer_sliding_windows.assign(32u, 2048u);

		ModelFootprint fp{};
		CHECK(inspect_model_footprint_store(empty_store, p3_swa, KvCacheType::F16,
		                                    KvCacheType::F16, fp) == 0,
		      "model_fit Phi-3 SWA footprint succeeds");
		const uint64_t row_bytes = 8ull * (192ull + 192ull);
		const uint64_t exp_rblks =
			KvBlockPool::swa_ring_blocks_for(2048u, 131072u, kDefaultPrefillChunk);
		CHECK(fp.kv_bytes_per_token == 0u,
		      "Phi-3 pure SWA charges zero full-attention kv_bytes_per_token");
		CHECK(fp.recurrent_state_per_slot == 32ull * exp_rblks * kKvBlockSize * row_bytes,
		      "Phi-3 SWA bounds all 32 layers in recurrent_state_per_slot");
	}

	/* 2. DualGpuEngine multi-mode integration (SingleCpu, LayerSplit, PrefillDecode,
	 *    PrefillAccel) and RAM + .cpx SSD PrefixCache with LongRoPE regime isolation. */
	const fs::path tmp_dir =
		fs::temp_directory_path() / ("cinder_phi4_int_" + std::to_string(::getpid()));
	std::error_code ec;
	fs::remove_all(tmp_dir, ec);
	fs::create_directories(tmp_dir, ec);
	const fs::path gguf_path = tmp_dir / "phi4_fused.gguf";
	const fs::path cache_dir = tmp_dir / "cpx_cache";

	SyntheticPhiWeights w;
	w.orig_ctx = 32u;
	w.max_seq = 128u;
	/* Keep EOG rows (1=<|endoftext|>, 2=<|end|>) neutral so greedy decode runs all 6 steps. */
	for (uint32_t eos_id : {1u, 2u}) {
		std::fill(w.lm_head.begin() + static_cast<size_t>(eos_id) * w.d_model,
		          w.lm_head.begin() + static_cast<size_t>(eos_id + 1u) * w.d_model, 0.0f);
	}
	CHECK(w.write_gguf(gguf_path.string(), /*fused=*/true), "write phi4 integration GGUF");

	/* 16-token shared prefix + three distinct 8-token suffixes (24 tokens <= orig_ctx=32). */
	std::vector<int32_t> p1(24u), p2(24u), p3(24u);
	for (size_t i = 0u; i < 16u; i++) {
		const int32_t tok = static_cast<int32_t>(3u + (i * 5u) % (w.vocab - 3u));
		p1[i] = tok;
		p2[i] = tok;
		p3[i] = tok;
	}
	for (size_t i = 16u; i < 24u; i++) {
		p1[i] = static_cast<int32_t>(3u + (i * 3u + 1u) % (w.vocab - 3u));
		p2[i] = static_cast<int32_t>(3u + (i * 7u + 2u) % (w.vocab - 3u));
		p3[i] = static_cast<int32_t>(3u + (i * 11u + 4u) % (w.vocab - 3u));
	}

	EngineOptions base{};
	base.model_path = gguf_path.string();
	base.mode = ExecMode::SingleCpu;
	base.context_len = 64u; /* > orig_ctx=32 -> LongRoPE long regime */
	base.prefill_chunk = 16u;
	base.prefix_cache_slots = 0u;
	base.temperature = 0.0f;
	base.matmul_path = MatmulPath::Scalar;

	std::string err;
	RunStats ref_long, ref_long_p3, ref_short_p3;
	{
		DualGpuEngine eng;
		CHECK(eng.init(base, &err) == 0 &&
		              eng.generate(p2, 6u, ref_long, nullptr, &err) == 0,
		      "phi4 DualGpuEngine SingleCpu long baseline");
		CHECK(ref_long.generated_ids.size() == 6u,
		      "phi4 SingleCpu long generated 6 tokens");
		CHECK(eng.generate(p3, 6u, ref_long_p3, nullptr, &err) == 0,
		      "phi4 DualGpuEngine SingleCpu long p3 baseline");
		CHECK(ref_long_p3.generated_ids.size() == 6u,
		      "phi4 SingleCpu long p3 generated 6 tokens");
	}
	{
		EngineOptions short_o = base;
		short_o.context_len = 32u; /* <= orig_ctx=32 -> LongRoPE short regime */
		DualGpuEngine eng;
		CHECK(eng.init(short_o, &err) == 0 &&
		              eng.generate(p3, 6u, ref_short_p3, nullptr, &err) == 0,
		      "phi4 DualGpuEngine SingleCpu short baseline");
		CHECK(ref_short_p3.generated_ids.size() == 6u,
		      "phi4 SingleCpu short generated 6 tokens");
	}

	/* LayerSplit (Cpu + Cpu, split_layer=1) */
	{
		EngineOptions ls = base;
		ls.mode = ExecMode::LayerSplit;
		ls.first_gpu = GpuChoice::Cpu;
		ls.second_gpu = GpuChoice::Cpu;
		ls.split_layer = 1u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(ls, &err) == 0 && eng.generate(p2, 6u, st, nullptr, &err) == 0,
		      "phi4 LayerSplit Cpu+Cpu generate");
		CHECK(st.generated_ids == ref_long.generated_ids,
		      "phi4 LayerSplit matches SingleCpu greedy tokens");
	}

	/* PrefillDecode (Cpu -> Cpu) */
	{
		EngineOptions pd = base;
		pd.mode = ExecMode::PrefillDecode;
		pd.prefill_gpu = GpuChoice::Cpu;
		pd.decode_gpu = GpuChoice::Cpu;
		pd.pd_min_prompt_tokens = 0u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pd, &err) == 0 && eng.generate(p2, 6u, st, nullptr, &err) == 0,
		      "phi4 PrefillDecode Cpu->Cpu generate");
		CHECK(st.generated_ids == ref_long.generated_ids,
		      "phi4 PrefillDecode matches SingleCpu greedy tokens");
	}

	/* PrefillAccel (Cpu -> Cpu, split_layer=1) */
	{
		EngineOptions pa = base;
		pa.mode = ExecMode::PrefillAccel;
		pa.prefill_gpu = GpuChoice::Cpu;
		pa.decode_gpu = GpuChoice::Cpu;
		pa.split_layer = 1u;
		pa.pd_min_prompt_tokens = 0u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pa, &err) == 0 && eng.generate(p2, 6u, st, nullptr, &err) == 0,
		      "phi4 PrefillAccel Cpu->Cpu generate");
		CHECK(st.generated_ids == ref_long.generated_ids,
		      "phi4 PrefillAccel matches SingleCpu greedy tokens");
	}

	/* Host-RAM + .cpx SSD PrefixCache + LongRoPE short/long namespace isolation */
	EngineOptions cached = base;
	cached.prefix_cache_slots = 4u;
	cached.prefix_cache_disk_mb = 32u;
	cached.prefix_cache_dir = cache_dir.string();

	{
		DualGpuEngine eng1;
		CHECK(eng1.init(cached, &err) == 0, "phi4 prefix-cache eng1 init");
		CHECK(eng1.prefix_cache_stats().disk_enabled,
		      "phi4 SingleCpu enables PrefixDiskStore");
		GenerateRequest req1{};
		req1.prompt_ids = p1;
		req1.max_tokens = 2u;
		req1.prefix_checkpoint_pos = 16u;
		RunStats st1;
		CHECK(eng1.generate(req1, st1, nullptr, &err) == 0,
		      "phi4 prefix-cache cold p1 checkpoint");

		RunStats st_ram;
		CHECK(eng1.generate(p2, 6u, st_ram, nullptr, &err) == 0,
		      "phi4 prefix-cache RAM hit p2");
		CHECK(st_ram.prefix_cache_hit && st_ram.cached_prompt_tokens == 16u,
		      "phi4 CPU RAM prefix cache hits 16-token checkpoint");
		CHECK(st_ram.generated_ids == ref_long.generated_ids,
		      "phi4 CPU RAM prefix cache matches SingleCpu greedy tokens");
		eng1.shutdown();
	}

	{
		DualGpuEngine eng2;
		CHECK(eng2.init(cached, &err) == 0, "phi4 prefix-cache eng2 cold restart init");
		RunStats st_ssd;
		CHECK(eng2.generate(p3, 6u, st_ssd, nullptr, &err) == 0,
		      "phi4 prefix-cache SSD hit p3");
		CHECK(st_ssd.prefix_cache_hit && st_ssd.cached_prompt_tokens == 16u,
		      "phi4 CPU .cpx SSD prefix cache hits 16-token checkpoint");
		CHECK(eng2.prefix_cache_stats().disk_hits > 0u,
		      "phi4 CPU .cpx SSD prefix cache records disk_hits > 0");
		CHECK(st_ssd.generated_ids == ref_long_p3.generated_ids,
		      "phi4 CPU .cpx SSD prefix cache matches SingleCpu greedy tokens");
	}

	{
		EngineOptions cached_short = cached;
		cached_short.context_len = 32u; /* short LongRoPE regime must NOT hit long .cpx */
		DualGpuEngine eng3;
		CHECK(eng3.init(cached_short, &err) == 0,
		      "phi4 prefix-cache eng3 short-regime init");
		RunStats st_short;
		CHECK(eng3.generate(p3, 6u, st_short, nullptr, &err) == 0,
		      "phi4 prefix-cache eng3 short-regime generate");
		CHECK(!st_short.prefix_cache_hit && st_short.cached_prompt_tokens == 0u,
		      "phi4 short LongRoPE regime does not reuse long-regime .cpx checkpoint");
		CHECK(st_short.generated_ids == ref_short_p3.generated_ids,
		      "phi4 short-regime generate matches short SingleCpu baseline");
	}

	fs::remove_all(tmp_dir, ec);
}

} /* namespace */

int main()
{
	test_longrope_math();
	test_hf_phi4_parsing_and_mapping();
	test_gguf_hf_cpu_equivalence();
	test_phi4_model_fit_and_dual_gpu_integration();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_phi4: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_phi4: ALL PASS\n");
	return 0;
}
