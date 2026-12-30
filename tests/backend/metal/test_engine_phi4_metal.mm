/*
 * Cinder: tests/test_engine_phi4_metal.mm
 *
 * MetalBackend vs CpuRefBackend parity for Phi-3 / Phi-4 (ArchKind::Phi3):
 *   - Synthetic GGUF (fused attn_qkv + fused 2*d_ff ffn_up, and split attn_q/k/v + ffn_gate/up)
 *   - Synthetic HF safetensors (qkv_proj.{weight,bias}, gate_up_proj.{weight,bias}, o_proj/down_proj biases)
 *   - Partial RoPE (rotary_dim < head_dim), NeoX RoPE, LongRoPE short vs. long regime switching
 *   - FlashAttention prefill (>= 16 tokens), single-token decode, Split-K decode, 2-slot batched decode
 *   - All 7 KV cache types (F16, BF16, F8_E4M3, Q8_0, Q4_0, TQ4, TQ3) and fused vs. split Metal parity
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "base/json.h"
#include "backend/common/kv_block_pool.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
namespace fs = std::filesystem;

namespace
{

int g_fails = 0;
double g_worst = 0.0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

const KvCacheType kAllKvTypes[] = {
	KvCacheType::F16,  KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::Q8_0,
	KvCacheType::Q4_0, KvCacheType::TQ4,  KvCacheType::TQ3,
};

double kv_tol(KvCacheType kt)
{
	switch (kt) {
	case KvCacheType::F16:
	case KvCacheType::BF16:
		return 2e-3;
	case KvCacheType::F8_E4M3:
	case KvCacheType::Q8_0:
		return 8e-3;
	default:
		return 5e-2;
	}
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

double max_abs(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return INFINITY;
	double m = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return INFINITY;
		m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
	}
	return m;
}

double ref_peak(const std::vector<float> &r)
{
	double m = 0.0;
	for (float v : r)
		m = std::max(m, static_cast<double>(std::fabs(v)));
	return m;
}

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_phi4_metal_" + tag + "_" + std::to_string(getpid()));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir()
	{
		fs::remove_all(path);
	}
};

struct GgufWriter {
	std::vector<uint8_t> kv, ti, data;
	uint64_t n_kv = 0u, n_t = 0u;
	static void u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void str(std::vector<uint8_t> &b, const std::string &s)
	{
		u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}
	void kv_str(const std::string &k, const std::string &v)
	{
		str(kv, k);
		u32(kv, 8u);
		str(kv, v);
		n_kv++;
	}
	void kv_u32(const std::string &k, uint32_t v)
	{
		str(kv, k);
		u32(kv, 4u);
		u32(kv, v);
		n_kv++;
	}
	void kv_f32(const std::string &k, float v)
	{
		str(kv, k);
		u32(kv, 6u);
		uint32_t u = 0u;
		std::memcpy(&u, &v, 4u);
		u32(kv, u);
		n_kv++;
	}
	void kv_str_arr(const std::string &k, const std::vector<std::string> &vals)
	{
		str(kv, k);
		u32(kv, 9u);
		u32(kv, 8u);
		u64(kv, vals.size());
		for (const std::string &s : vals)
			str(kv, s);
		n_kv++;
	}
	void f32_tensor(const std::string &name, const std::vector<uint64_t> &dims,
	                const std::vector<float> &vals)
	{
		while ((data.size() & 31u) != 0u)
			data.push_back(0u);
		str(ti, name);
		u32(ti, static_cast<uint32_t>(dims.size()));
		for (uint64_t d : dims)
			u64(ti, d);
		u32(ti, 0u);
		u64(ti, data.size());
		std::vector<uint8_t> b(vals.size() * 4u);
		std::memcpy(b.data(), vals.data(), b.size());
		data.insert(data.end(), b.begin(), b.end());
		n_t++;
	}
	bool write(const fs::path &path) const
	{
		std::vector<uint8_t> out;
		u32(out, 0x46554747u);
		u32(out, 3u);
		u64(out, n_t);
		u64(out, n_kv);
		out.insert(out.end(), kv.begin(), kv.end());
		out.insert(out.end(), ti.begin(), ti.end());
		while ((out.size() & 31u) != 0u)
			out.push_back(0u);
		out.insert(out.end(), data.begin(), data.end());
		std::ofstream f(path, std::ios::binary);
		f.write(reinterpret_cast<const char *>(out.data()),
		        static_cast<std::streamsize>(out.size()));
		return static_cast<bool>(f);
	}
};

void write_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_safetensors_f32(
	const fs::path &path,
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
	std::string hstr = json_stringify(hdr);
	while ((hstr.size() % 8u) != 0u)
		hstr.push_back(' ');
	const uint64_t hlen = hstr.size();
	std::ofstream f(path, std::ios::binary);
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	if (!data.empty())
		f.write(reinterpret_cast<const char *>(data.data()),
		        static_cast<std::streamsize>(data.size()));
}

struct SynthPhi4 {
	uint32_t n_layers = 2u;
	uint32_t d_model = 128u;
	uint32_t d_ff = 256u;
	uint32_t n_heads = 4u;
	uint32_t n_kv_heads = 2u;
	uint32_t head_dim = 64u;
	uint32_t rotary_dim = 48u; /* partial RoPE (0.75 * head_dim) */
	uint32_t vocab = 64u;
	uint32_t orig_ctx = 64u;
	uint32_t max_seq = 1024u;

	std::vector<float> emb, out_norm, lm_head, rf_short, rf_long;
	struct Layer {
		std::vector<float> attn_norm, ffn_norm;
		std::vector<float> wq, wk, wv, wo;
		std::vector<float> bq, bk, bv, bo;
		std::vector<float> wg, wu, wd, bgu, bd;
	};
	std::vector<Layer> layers;

	explicit SynthPhi4(uint32_t seed = 1000u)
	{
		emb = det_weights(static_cast<size_t>(vocab) * d_model, seed + 1u);
		out_norm.assign(d_model, 1.0f);
		lm_head = det_weights(static_cast<size_t>(vocab) * d_model, seed + 2u);
		const uint32_t half_r = rotary_dim / 2u;
		rf_short.resize(half_r);
		rf_long.resize(half_r);
		for (uint32_t i = 0u; i < half_r; i++) {
			rf_short[i] = 1.0f + 0.03f * static_cast<float>(i);
			rf_long[i] = 2.0f + 0.25f * static_cast<float>(i);
		}
		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		layers.resize(n_layers);
		for (uint32_t l = 0u; l < n_layers; l++) {
			Layer &lw = layers[l];
			const uint32_t b = seed + 100u * (l + 1u);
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

	bool write_gguf(const fs::path &path, bool fused, bool include_ffn_bias = false) const
	{
		GgufWriter g;
		g.kv_str("general.architecture", "phi3");
		g.kv_u32("phi3.context_length", max_seq);
		g.kv_u32("phi3.embedding_length", d_model);
		g.kv_u32("phi3.block_count", n_layers);
		g.kv_u32("phi3.feed_forward_length", d_ff);
		g.kv_u32("phi3.attention.head_count", n_heads);
		g.kv_u32("phi3.attention.head_count_kv", n_kv_heads);
		g.kv_u32("phi3.attention.key_length", head_dim);
		g.kv_u32("phi3.rope.dimension_count", rotary_dim);
		g.kv_f32("phi3.attention.layer_norm_rms_epsilon", 1e-5f);
		g.kv_f32("phi3.rope.freq_base", 10000.0f);
		g.kv_u32("phi3.rope.scaling.original_context_length", orig_ctx);
		g.kv_str("tokenizer.ggml.model", "gpt2");
		std::vector<std::string> toks(vocab);
		for (uint32_t i = 0u; i < vocab; i++)
			toks[i] = "t" + std::to_string(i);
		toks[1] = "<|endoftext|>";
		toks[2] = "<|end|>";
		g.kv_str_arr("tokenizer.ggml.tokens", toks);
		g.kv_u32("tokenizer.ggml.eos_token_id", 1u);

		g.f32_tensor("token_embd.weight", {d_model, vocab}, emb);
		g.f32_tensor("output_norm.weight", {d_model}, out_norm);
		g.f32_tensor("output.weight", {d_model, vocab}, lm_head);
		g.f32_tensor("rope_factors_short.weight", {rotary_dim / 2u}, rf_short);
		g.f32_tensor("rope_factors_long.weight", {rotary_dim / 2u}, rf_long);

		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		for (uint32_t l = 0u; l < n_layers; l++) {
			const Layer &lw = layers[l];
			const std::string p = "blk." + std::to_string(l) + ".";
			g.f32_tensor(p + "attn_norm.weight", {d_model}, lw.attn_norm);
			g.f32_tensor(p + "ffn_norm.weight", {d_model}, lw.ffn_norm);
			if (fused) {
				std::vector<float> qkv;
				qkv.insert(qkv.end(), lw.wq.begin(), lw.wq.end());
				qkv.insert(qkv.end(), lw.wk.begin(), lw.wk.end());
				qkv.insert(qkv.end(), lw.wv.begin(), lw.wv.end());
				g.f32_tensor(p + "attn_qkv.weight", {d_model, qdim + 2u * kvdim},
				             qkv);
				std::vector<float> bqkv;
				bqkv.insert(bqkv.end(), lw.bq.begin(), lw.bq.end());
				bqkv.insert(bqkv.end(), lw.bk.begin(), lw.bk.end());
				bqkv.insert(bqkv.end(), lw.bv.begin(), lw.bv.end());
				g.f32_tensor(p + "attn_qkv.bias", {qdim + 2u * kvdim}, bqkv);
			} else {
				g.f32_tensor(p + "attn_q.weight", {d_model, qdim}, lw.wq);
				g.f32_tensor(p + "attn_k.weight", {d_model, kvdim}, lw.wk);
				g.f32_tensor(p + "attn_v.weight", {d_model, kvdim}, lw.wv);
				g.f32_tensor(p + "attn_q.bias", {qdim}, lw.bq);
				g.f32_tensor(p + "attn_k.bias", {kvdim}, lw.bk);
				g.f32_tensor(p + "attn_v.bias", {kvdim}, lw.bv);
			}
			g.f32_tensor(p + "attn_output.weight", {qdim, d_model}, lw.wo);
			g.f32_tensor(p + "attn_output.bias", {d_model}, lw.bo);

			if (fused) {
				std::vector<float> gu;
				gu.insert(gu.end(), lw.wg.begin(), lw.wg.end());
				gu.insert(gu.end(), lw.wu.begin(), lw.wu.end());
				g.f32_tensor(p + "ffn_up.weight", {d_model, 2u * d_ff}, gu);
				if (include_ffn_bias) {
					g.f32_tensor(p + "ffn_up.bias", {2u * d_ff}, lw.bgu);
				}
			} else {
				g.f32_tensor(p + "ffn_gate.weight", {d_model, d_ff}, lw.wg);
				g.f32_tensor(p + "ffn_up.weight", {d_model, d_ff}, lw.wu);
				if (include_ffn_bias) {
					std::vector<float> bg(lw.bgu.begin(),
					                      lw.bgu.begin() + d_ff);
					std::vector<float> bu(lw.bgu.begin() + d_ff, lw.bgu.end());
					g.f32_tensor(p + "ffn_gate.bias", {d_ff}, bg);
					g.f32_tensor(p + "ffn_up.bias", {d_ff}, bu);
				}
			}
			g.f32_tensor(p + "ffn_down.weight", {d_ff, d_model}, lw.wd);
			g.f32_tensor(p + "ffn_down.bias", {d_model}, lw.bd);
		}
		return g.write(path);
	}

	void write_hf_dir(const fs::path &dir, bool include_gate_up_bias) const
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
		write_text(dir / "config.json", json_stringify(cfg));

		std::vector<std::pair<std::string,
		                      std::pair<std::vector<uint64_t>, std::vector<float>>>>
			ts;
		ts.push_back({"model.embed_tokens.weight", {{vocab, d_model}, emb}});
		ts.push_back({"model.norm.weight", {{d_model}, out_norm}});
		ts.push_back({"lm_head.weight", {{vocab, d_model}, lm_head}});
		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		for (uint32_t l = 0u; l < n_layers; l++) {
			const Layer &lw = layers[l];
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
			if (include_gate_up_bias) {
				ts.push_back({p + "mlp.gate_up_proj.bias", {{2u * d_ff}, lw.bgu}});
			}
			ts.push_back({p + "mlp.down_proj.weight", {{d_model, d_ff}, lw.wd}});
			ts.push_back({p + "mlp.down_proj.bias", {{d_model}, lw.bd}});
		}
		write_safetensors_f32(dir / "model.safetensors", ts);
	}
};

struct Scenario {
	uint32_t max_seq = 128u;
	uint32_t max_slots = 1u;
	uint32_t prefill_chunk = 16u;
	uint32_t seq_len = 24u;
	uint32_t n_decode = 2u;
	KvCacheType kv_type = KvCacheType::F16;
	MatmulPath path = MatmulPath::Scalar;
	bool batched_tail = false;
};

bool run_loaded_scenario_body(ComputeBackend &be, const ModelConfig &cfg, const Scenario &sc,
                              std::vector<float> &out)
{
	out.clear();
	const uint32_t V = cfg.vocab_size;
	std::vector<float> row(V);
	std::vector<uint32_t> lens(sc.max_slots);
	for (uint32_t slot = 0u; slot < sc.max_slots; slot++) {
		const uint32_t len = sc.seq_len + 5u * slot;
		lens[slot] = len;
		std::vector<int32_t> toks(len);
		for (uint32_t i = 0u; i < len; i++)
			toks[i] = static_cast<int32_t>((i * 11u + 3u + slot * 5u) % V);
		uint32_t pos = 0u, last_n = 1u;
		while (pos < len) {
			const uint32_t n = std::min(sc.prefill_chunk, len - pos);
			for (uint32_t t = 0u; t < n; t++) {
				BatchItem b{slot, pos + t};
				if (be.reserve_batch_kv_blocks(&b, 1u) != 0)
					return false;
			}
			if (be.embed_tokens(toks.data() + pos, n) != 0 ||
			    be.run_layer_range_slot(0u, cfg.n_layers, slot, pos, n) != 0)
				return false;
			pos += n;
			last_n = n;
		}
		if (be.final_norm_and_lm_head(last_n, true, row.data()) != 0)
			return false;
		out.insert(out.end(), row.begin(), row.end());
	}
	for (uint32_t step = 0u; step < sc.n_decode; step++) {
		const int32_t tok = static_cast<int32_t>((step * 7u + 13u) % V);
		BatchItem b{0u, lens[0] + step};
		if (be.reserve_batch_kv_blocks(&b, 1u) != 0 || be.embed_tokens(&tok, 1u) != 0 ||
		    be.run_layer_range_slot(0u, cfg.n_layers, 0u, lens[0] + step, 1u) != 0 ||
		    be.final_norm_and_lm_head(1u, true, row.data()) != 0)
			return false;
		out.insert(out.end(), row.begin(), row.end());
	}
	if (sc.batched_tail) {
		BatchItem items[kMaxBatchSlots]{};
		int32_t toks[kMaxBatchSlots]{};
		for (uint32_t s = 0u; s < sc.max_slots; s++) {
			items[s] = BatchItem{s, lens[s] + (s == 0u ? sc.n_decode : 0u)};
			toks[s] = static_cast<int32_t>((s * 3u + 5u) % V);
		}
		std::vector<float> bl(static_cast<size_t>(sc.max_slots) * V);
		if (be.reserve_batch_kv_blocks(items, sc.max_slots) != 0 ||
		    be.embed_tokens(toks, sc.max_slots) != 0 ||
		    be.run_layer_range_batched(0u, cfg.n_layers, items, sc.max_slots) != 0 ||
		    be.final_norm_and_lm_head(sc.max_slots, false, bl.data()) != 0)
			return false;
		out.insert(out.end(), bl.begin(), bl.end());
	}
	return true;
}

bool run_scenario(ComputeBackend &be, const ModelStore &store, const ModelConfig &cfg,
                  const Scenario &sc, std::vector<float> &out)
{
	out.clear();
	if (be.load_model(store, cfg, 0u, cfg.n_layers, true, true) != 0)
		return false;
	if (be.kind() == BackendKind::Metal && be.set_matmul_path(sc.path) != 0)
		return false;
	KvPoolConfig kv{};
	kv.max_seq_len = sc.max_seq;
	kv.max_slots = sc.max_slots;
	kv.kv_type_k = sc.kv_type;
	kv.kv_type_v = sc.kv_type;
	kv.prefill_chunk = sc.prefill_chunk;
	if (be.alloc_state_paged(kv) != 0)
		return false;
	return run_loaded_scenario_body(be, cfg, sc, out);
}

void expect_parity(const char *label, const ModelStore &store, const ModelConfig &cfg,
                   const Scenario &sc, double tol)
{
	auto cpu = create_cpu_backend();
	auto metal = create_metal_backend(nullptr);
	CHECK(cpu && metal, std::string(label) + ": create backends");
	std::vector<float> ref, got;
	CHECK(run_scenario(*cpu, store, cfg, sc, ref), std::string(label) + ": cpu run");
	CHECK(run_scenario(*metal, store, cfg, sc, got), std::string(label) + ": metal run");
	const double peak = std::max(1.0, ref_peak(ref));
	const double diff = max_abs(ref, got) / peak;
	g_worst = std::max(g_worst, diff);
	std::printf("  %-44s norm_diff=%.3e (tol=%.1e)\n", label, diff, tol);
	CHECK(diff <= tol, std::string(label) + ": diff exceeded tol");
}

void open_phi4(const fs::path &path, std::unique_ptr<ModelStore> &store, ModelConfig &cfg)
{
	std::string err;
	CHECK(open_model_store(path.string(), store, &err) == 0,
	      "open_model_store " + path.string() + ": " + err);
	CHECK(store->parse_model_config(cfg, &err) == 0,
	      "parse_model_config " + path.string() + ": " + err);
	CHECK(cfg.arch == ArchKind::Phi3 && cfg.rope_scaling.type == RopeScalingType::LongRope,
	      "parsed Phi3 + LongRope config");
}

void test_phi4_gguf_and_hf_parity()
{
	const SynthPhi4 m(1000u);
	TempDir td("parity");
	const fs::path gguf_fused = td.path / "phi4_fused.gguf";
	const fs::path gguf_split = td.path / "phi4_split.gguf";
	const fs::path gguf_fused_bgu = td.path / "phi4_fused_bgu.gguf";
	const fs::path gguf_split_bgu = td.path / "phi4_split_bgu.gguf";
	const fs::path hf_dir = td.path / "phi4_hf";
	const fs::path hf_bias_dir = td.path / "phi4_hf_bgu";
	fs::create_directories(hf_dir);
	fs::create_directories(hf_bias_dir);

	CHECK(m.write_gguf(gguf_fused, true), "write fused GGUF");
	CHECK(m.write_gguf(gguf_split, false), "write split GGUF");
	CHECK(m.write_gguf(gguf_fused_bgu, true, true), "write fused FFN-bias GGUF");
	CHECK(m.write_gguf(gguf_split_bgu, false, true), "write split FFN-bias GGUF");
	m.write_hf_dir(hf_dir, false);
	m.write_hf_dir(hf_bias_dir, true);

	std::unique_ptr<ModelStore> s_fused, s_split, s_fused_bgu, s_split_bgu, s_hf, s_hf_bias;
	ModelConfig c_fused{}, c_split{}, c_fused_bgu{}, c_split_bgu{}, c_hf{}, c_hf_bias{};
	open_phi4(gguf_fused, s_fused, c_fused);
	open_phi4(gguf_split, s_split, c_split);
	open_phi4(gguf_fused_bgu, s_fused_bgu, c_fused_bgu);
	open_phi4(gguf_split_bgu, s_split_bgu, c_split_bgu);
	open_phi4(hf_dir, s_hf, c_hf);
	open_phi4(hf_bias_dir, s_hf_bias, c_hf_bias);

	/* 1. LongRoPE short regime (max_seq = 64 <= orig_ctx = 64): FlashAttention prefill + decode */
	{
		Scenario sc;
		sc.max_seq = 64u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 3u;
		sc.path = MatmulPath::Auto;
		expect_parity("phi4 gguf-fused short flash+decode", *s_fused, c_fused, sc, 3e-3);
		expect_parity("phi4 gguf-split short flash+decode", *s_split, c_split, sc, 3e-3);
		expect_parity("phi4 gguf-fused-bgu short flash+decode", *s_fused_bgu, c_fused_bgu,
		              sc, 3e-3);
		expect_parity("phi4 gguf-split-bgu short flash+decode", *s_split_bgu, c_split_bgu,
		              sc, 3e-3);
		expect_parity("phi4 hf-bgu short flash+decode", *s_hf_bias, c_hf_bias, sc, 3e-3);
	}

	/* 2. LongRoPE long regime (max_seq = 128 > orig_ctx = 64) + fused vs. split Metal parity */
	{
		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 3u;
		sc.path = MatmulPath::Scalar;
		expect_parity("phi4 gguf-fused long scalar", *s_fused, c_fused, sc, 2e-3);
		expect_parity("phi4 gguf-split long scalar", *s_split, c_split, sc, 2e-3);
		expect_parity("phi4 gguf-fused-bgu long scalar", *s_fused_bgu, c_fused_bgu, sc,
		              2e-3);
		expect_parity("phi4 gguf-split-bgu long scalar", *s_split_bgu, c_split_bgu, sc,
		              2e-3);
		expect_parity("phi4 hf-safetensors long scalar", *s_hf, c_hf, sc, 2e-3);
		expect_parity("phi4 hf-bgu long scalar", *s_hf_bias, c_hf_bias, sc, 2e-3);

		auto mf = create_metal_backend(nullptr);
		auto ms = create_metal_backend(nullptr);
		auto mh = create_metal_backend(nullptr);
		auto mfb = create_metal_backend(nullptr);
		auto msb = create_metal_backend(nullptr);
		auto mhb = create_metal_backend(nullptr);
		CHECK(mf && ms && mh && mfb && msb && mhb,
		      "create Metal backends for fused/split parity");
		std::vector<float> out_fused, out_split, out_hf, out_fused_bgu, out_split_bgu,
			out_hf_bgu;
		CHECK(run_scenario(*mf, *s_fused, c_fused, sc, out_fused) &&
		              run_scenario(*ms, *s_split, c_split, sc, out_split) &&
		              run_scenario(*mh, *s_hf, c_hf, sc, out_hf) &&
		              run_scenario(*mfb, *s_fused_bgu, c_fused_bgu, sc, out_fused_bgu) &&
		              run_scenario(*msb, *s_split_bgu, c_split_bgu, sc, out_split_bgu) &&
		              run_scenario(*mhb, *s_hf_bias, c_hf_bias, sc, out_hf_bgu),
		      "run Metal fused/split/HF scenarios");
		const double peak = std::max(1.0, ref_peak(out_fused));
		const double diff_fs = max_abs(out_fused, out_split) / peak;
		const double diff_fh = max_abs(out_fused, out_hf) / peak;
		const double peak_bgu = std::max(1.0, ref_peak(out_fused_bgu));
		const double diff_fs_bgu = max_abs(out_fused_bgu, out_split_bgu) / peak_bgu;
		const double diff_fh_bgu = max_abs(out_fused_bgu, out_hf_bgu) / peak_bgu;
		std::printf("  %-44s norm_diff=%.3e\n", "phi4 metal fused vs split", diff_fs);
		std::printf("  %-44s norm_diff=%.3e\n", "phi4 metal fused gguf vs hf", diff_fh);
		std::printf("  %-44s norm_diff=%.3e\n", "phi4 metal fused vs split (bgu)",
		            diff_fs_bgu);
		std::printf("  %-44s norm_diff=%.3e\n", "phi4 metal fused gguf vs hf (bgu)",
		            diff_fh_bgu);
		CHECK(diff_fs <= 1e-4, "Metal fused vs split parity");
		CHECK(diff_fh <= 1e-4, "Metal fused GGUF vs HF parity");
		CHECK(diff_fs_bgu <= 1e-4, "Metal split ffn_gate.bias+ffn_up.bias vs fused bgu");
		CHECK(diff_fh_bgu <= 1e-4, "Metal fused GGUF vs HF FFN-bias parity");
	}

	/* 3. Single-instance LongRoPE regime switching and rejected alloc_state_paged preservation */
	{
		Scenario sc_short;
		sc_short.max_seq = 64u;
		sc_short.prefill_chunk = 16u;
		sc_short.seq_len = 20u;
		sc_short.n_decode = 1u;
		sc_short.path = MatmulPath::Scalar;

		Scenario sc_long = sc_short;
		sc_long.max_seq = 128u;

		auto cpu_s = create_cpu_backend();
		auto cpu_l = create_cpu_backend();
		auto m_switch = create_metal_backend(nullptr);
		CHECK(cpu_s && cpu_l && m_switch, "create backends for LongRoPE switch test");

		std::vector<float> ref_short, ref_long;
		CHECK(run_scenario(*cpu_s, *s_fused, c_fused, sc_short, ref_short) &&
		              run_scenario(*cpu_l, *s_fused, c_fused, sc_long, ref_long),
		      "run CPU LongRoPE short and long baselines");

		CHECK(m_switch->load_model(*s_fused, c_fused, 0u, c_fused.n_layers, true, true) ==
		              0,
		      "load Metal backend for LongRoPE switch");
		CHECK(m_switch->set_matmul_path(sc_short.path) == 0, "set Metal scalar path");

		KvPoolConfig kv_short{};
		kv_short.max_seq_len = sc_short.max_seq;
		kv_short.max_slots = sc_short.max_slots;
		kv_short.kv_type_k = sc_short.kv_type;
		kv_short.kv_type_v = sc_short.kv_type;
		kv_short.prefill_chunk = sc_short.prefill_chunk;
		CHECK(m_switch->alloc_state_paged(kv_short) == 0, "alloc_state_paged short regime");

		KvPoolConfig kv_bad = kv_short;
		kv_bad.max_seq_len = 0u;
		CHECK(m_switch->alloc_state_paged(kv_bad) == -EINVAL,
		      "reject alloc_state_paged with max_seq_len == 0");

		std::vector<float> out_short, out_long;
		CHECK(run_loaded_scenario_body(*m_switch, c_fused, sc_short, out_short),
		      "run short regime after rejected alloc_state_paged");
		const double diff_short =
			max_abs(ref_short, out_short) / std::max(1.0, ref_peak(ref_short));
		std::printf("  %-44s norm_diff=%.3e\n", "phi4 metal switch short (post-reject)",
		            diff_short);
		CHECK(diff_short <= 2e-3,
		      "rejected alloc_state_paged preserves short-regime Metal parity");

		KvPoolConfig kv_long = kv_short;
		kv_long.max_seq_len = sc_long.max_seq;
		CHECK(m_switch->alloc_state_paged(kv_long) == 0,
		      "re-allocate single Metal backend to long regime");
		CHECK(run_loaded_scenario_body(*m_switch, c_fused, sc_long, out_long),
		      "run long regime after single-instance switch");
		const double diff_long =
			max_abs(ref_long, out_long) / std::max(1.0, ref_peak(ref_long));
		const double regime_diff = max_abs(out_short, out_long);
		std::printf("  %-44s norm_diff=%.3e\n", "phi4 metal switch long", diff_long);
		std::printf("  %-44s abs_diff=%.3e\n", "phi4 metal longrope short vs long",
		            regime_diff);
		CHECK(diff_long <= 2e-3, "single-instance switched Metal long-regime parity");
		CHECK(regime_diff > 1e-4, "LongRoPE short vs. long regime changes Metal logits");
	}

	/* 4. Split-K decode (seq_len >= 512) + FlashAttention prefill (Auto) */
	{
		Scenario sc;
		sc.max_seq = 1024u;
		sc.prefill_chunk = 64u;
		sc.seq_len = 560u;
		sc.n_decode = 2u;
		sc.path = MatmulPath::Auto;
		expect_parity("phi4 gguf-fused splitk seq560", *s_fused, c_fused, sc, 3e-3);
		expect_parity("phi4 hf-bgu splitk seq560", *s_hf_bias, c_hf_bias, sc, 3e-3);
	}

	/* 5. 2-slot batched decode */
	{
		Scenario sc;
		sc.max_seq = 128u;
		sc.max_slots = 2u;
		sc.prefill_chunk = 16u;
		sc.seq_len = 20u;
		sc.n_decode = 2u;
		sc.batched_tail = true;
		sc.path = MatmulPath::Auto;
		expect_parity("phi4 gguf-fused batched2 decode", *s_fused, c_fused, sc, 3e-3);
		expect_parity("phi4 hf-bgu batched2 decode", *s_hf_bias, c_hf_bias, sc, 3e-3);
	}

	/* 6. All 7 KV cache types */
	for (KvCacheType kt : kAllKvTypes) {
		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 2u;
		sc.kv_type = kt;
		sc.path = MatmulPath::Auto;
		expect_parity(("phi4 gguf-fused kv" + std::to_string(static_cast<int>(kt))).c_str(),
		              *s_fused, c_fused, sc, kv_tol(kt));
	}
}

/*
 * Phi-4 DualGpuEngine Metal integration:
 *   - SingleMetal, LayerSplit (Metal+Cpu), PrefillDecode (Metal<->Cpu), PrefillAccel (Metal->Cpu)
 *   - Host-RAM and persistent .cpx SSD PrefixCache + LongRoPE short/long namespace isolation
 */
void test_phi4_metal_dual_gpu_and_prefix_cache()
{
	TempDir td("dual_gpu_cpx");
	SynthPhi4 w(2026u);
	for (uint32_t eos_id : {1u, 2u}) {
		std::fill(w.lm_head.begin() + static_cast<size_t>(eos_id) * w.d_model,
		          w.lm_head.begin() + static_cast<size_t>(eos_id + 1u) * w.d_model, 0.0f);
	}
	const fs::path gguf_path = td.path / "phi4_fused.gguf";
	const fs::path cache_dir = td.path / "cpx_cache";
	CHECK(w.write_gguf(gguf_path, /*fused=*/true, /*include_ffn_bias=*/true),
	      "write phi4 Metal integration GGUF");

	/* 16-token shared prefix + three distinct 8-token suffixes (24 tokens <= orig_ctx=64). */
	std::vector<int32_t> p1(24u), p2(24u), p3(24u);
	for (size_t i = 0u; i < 16u; i++) {
		const int32_t tok = static_cast<int32_t>(3u + (i * 5u + 1u) % (w.vocab - 3u));
		p1[i] = tok;
		p2[i] = tok;
		p3[i] = tok;
	}
	for (size_t i = 16u; i < 24u; i++) {
		p1[i] = static_cast<int32_t>(3u + (i * 3u + 2u) % (w.vocab - 3u));
		p2[i] = static_cast<int32_t>(3u + (i * 11u + 1u) % (w.vocab - 3u));
		p3[i] = static_cast<int32_t>(3u + (i * 13u + 5u) % (w.vocab - 3u));
	}

	EngineOptions ref_opts{};
	ref_opts.model_path = gguf_path.string();
	ref_opts.mode = ExecMode::SingleCpu;
	ref_opts.context_len = 128u; /* > orig_ctx=64 -> LongRoPE long regime */
	ref_opts.prefill_chunk = 16u;
	ref_opts.prefix_cache_slots = 0u;
	ref_opts.temperature = 0.0f;
	ref_opts.matmul_path = MatmulPath::Scalar;

	std::string err;
	RunStats ref_long, ref_long_p3, ref_short_p3;
	{
		DualGpuEngine eng;
		CHECK(eng.init(ref_opts, &err) == 0 &&
		              eng.generate(p2, 6u, ref_long, nullptr, &err) == 0,
		      "phi4 Metal integration CPU long ref: " + err);
		CHECK(ref_long.generated_ids.size() == 6u, "phi4 CPU long ref 6 tokens");
		CHECK(eng.generate(p3, 6u, ref_long_p3, nullptr, &err) == 0,
		      "phi4 Metal integration CPU long p3 ref: " + err);
		CHECK(ref_long_p3.generated_ids.size() == 6u, "phi4 CPU long p3 ref 6 tokens");
	}
	{
		EngineOptions so = ref_opts;
		so.context_len = 64u; /* <= orig_ctx=64 -> LongRoPE short regime */
		DualGpuEngine eng;
		CHECK(eng.init(so, &err) == 0 &&
		              eng.generate(p3, 6u, ref_short_p3, nullptr, &err) == 0,
		      "phi4 Metal integration CPU short ref: " + err);
		CHECK(ref_short_p3.generated_ids.size() == 6u, "phi4 CPU short ref 6 tokens");
	}

	/* SingleMetal (Auto) */
	{
		EngineOptions mo = ref_opts;
		mo.mode = ExecMode::SingleMetal;
		mo.matmul_path = MatmulPath::Auto;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(mo, &err) == 0 && eng.generate(p2, 6u, st, nullptr, &err) == 0,
		      "phi4 SingleMetal generate: " + err);
		CHECK(st.generated_ids == ref_long.generated_ids,
		      "phi4 SingleMetal matches SingleCpu greedy tokens");
	}

	/* LayerSplit (Metal + Cpu, split_layer=1) */
	{
		EngineOptions ls = ref_opts;
		ls.mode = ExecMode::LayerSplit;
		ls.first_gpu = GpuChoice::Metal;
		ls.second_gpu = GpuChoice::Cpu;
		ls.split_layer = 1u;
		ls.matmul_path = MatmulPath::Auto;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(ls, &err) == 0 && eng.generate(p2, 6u, st, nullptr, &err) == 0,
		      "phi4 LayerSplit Metal+Cpu generate: " + err);
		CHECK(st.generated_ids == ref_long.generated_ids,
		      "phi4 LayerSplit Metal+Cpu matches SingleCpu greedy tokens");
	}

	/* PrefillDecode (Metal -> Cpu and Cpu -> Metal) */
	for (int dir = 0; dir < 2; dir++) {
		EngineOptions pd = ref_opts;
		pd.mode = ExecMode::PrefillDecode;
		pd.prefill_gpu = (dir == 0) ? GpuChoice::Metal : GpuChoice::Cpu;
		pd.decode_gpu = (dir == 0) ? GpuChoice::Cpu : GpuChoice::Metal;
		pd.pd_min_prompt_tokens = 0u;
		pd.matmul_path = MatmulPath::Auto;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pd, &err) == 0 && eng.generate(p2, 6u, st, nullptr, &err) == 0,
		      "phi4 PrefillDecode generate: " + err);
		CHECK(st.generated_ids == ref_long.generated_ids,
		      "phi4 PrefillDecode matches SingleCpu greedy tokens");
	}

	/* PrefillAccel (Metal -> Cpu, split_layer=1) */
	{
		EngineOptions pa = ref_opts;
		pa.mode = ExecMode::PrefillAccel;
		pa.prefill_gpu = GpuChoice::Metal;
		pa.decode_gpu = GpuChoice::Cpu;
		pa.split_layer = 1u;
		pa.pd_min_prompt_tokens = 0u;
		pa.matmul_path = MatmulPath::Auto;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pa, &err) == 0 && eng.generate(p2, 6u, st, nullptr, &err) == 0,
		      "phi4 PrefillAccel Metal->Cpu generate: " + err);
		CHECK(st.generated_ids == ref_long.generated_ids,
		      "phi4 PrefillAccel Metal->Cpu matches SingleCpu greedy tokens");
	}

	/* Host-RAM + .cpx SSD PrefixCache on SingleMetal + LongRoPE regime isolation */
	EngineOptions mo = ref_opts;
	mo.mode = ExecMode::SingleMetal;
	mo.matmul_path = MatmulPath::Auto;
	mo.prefix_cache_slots = 4u;
	mo.prefix_cache_disk_mb = 32u;
	mo.prefix_cache_dir = cache_dir.string();

	{
		DualGpuEngine eng1;
		CHECK(eng1.init(mo, &err) == 0, "phi4 Metal prefix-cache eng1 init: " + err);
		CHECK(eng1.prefix_cache_stats().disk_enabled,
		      "phi4 SingleMetal enables PrefixDiskStore");
		GenerateRequest req1{};
		req1.prompt_ids = p1;
		req1.max_tokens = 2u;
		req1.prefix_checkpoint_pos = 16u;
		RunStats st1;
		CHECK(eng1.generate(req1, st1, nullptr, &err) == 0,
		      "phi4 Metal prefix-cache p1 cold: " + err);

		RunStats st_ram;
		CHECK(eng1.generate(p2, 6u, st_ram, nullptr, &err) == 0,
		      "phi4 Metal prefix-cache p2 RAM hit: " + err);
		CHECK(st_ram.prefix_cache_hit && st_ram.cached_prompt_tokens == 16u,
		      "phi4 Metal RAM prefix cache hit 16-token checkpoint");
		CHECK(st_ram.generated_ids == ref_long.generated_ids,
		      "phi4 Metal RAM prefix cache matches SingleCpu greedy tokens");
		eng1.shutdown();
	}

	{
		DualGpuEngine eng2;
		CHECK(eng2.init(mo, &err) == 0, "phi4 Metal prefix-cache eng2 init: " + err);
		RunStats st_ssd;
		CHECK(eng2.generate(p3, 6u, st_ssd, nullptr, &err) == 0,
		      "phi4 Metal prefix-cache p3 SSD hit: " + err);
		CHECK(st_ssd.prefix_cache_hit && st_ssd.cached_prompt_tokens == 16u,
		      "phi4 Metal .cpx SSD prefix cache hit 16-token checkpoint");
		CHECK(eng2.prefix_cache_stats().disk_hits > 0u,
		      "phi4 Metal .cpx SSD prefix cache disk_hits > 0");
		CHECK(st_ssd.generated_ids == ref_long_p3.generated_ids,
		      "phi4 Metal .cpx SSD prefix cache matches SingleCpu greedy tokens");
	}

	{
		EngineOptions mo_short = mo;
		mo_short.context_len = 64u; /* short LongRoPE regime must NOT reuse long .cpx */
		DualGpuEngine eng3;
		CHECK(eng3.init(mo_short, &err) == 0,
		      "phi4 Metal prefix-cache eng3 short init: " + err);
		RunStats st_short;
		CHECK(eng3.generate(p3, 6u, st_short, nullptr, &err) == 0,
		      "phi4 Metal prefix-cache eng3 short generate: " + err);
		CHECK(!st_short.prefix_cache_hit && st_short.cached_prompt_tokens == 0u,
		      "phi4 Metal short LongRoPE regime isolated from long-regime .cpx");
		CHECK(st_short.generated_ids == ref_short_p3.generated_ids,
		      "phi4 Metal short-regime matches short SingleCpu greedy tokens");
		std::printf("  %-44s greedy tokens match\n",
		            "phi4 DualGpuEngine + RAM/SSD .cpx (Metal)");
	}
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_phi4_gguf_and_hf_parity();
		test_phi4_metal_dual_gpu_and_prefix_cache();
	}
	std::printf("worst normalized diff: %.3e\n", g_worst);
	if (g_fails != 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_phi4_metal\n");
	return 0;
}
