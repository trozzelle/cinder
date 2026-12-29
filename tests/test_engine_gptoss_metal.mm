/*
 * Cinder: tests/test_engine_gptoss_metal.mm
 *
 * MetalBackend vs CpuRefBackend parity for OpenAI gpt-oss (ArchKind::GptOss):
 *   - Synthetic GGUF (fused interleaved gate_up + biases, and split gate/up + biases)
 *   - Synthetic HF safetensors (F32 dense experts)
 *   - Synthetic official HF 4D OCP MXFP4 (*_blocks / *_scales) safetensors
 *   - Attention sinks across FlashAttention prefill (>= 16 tokens), single-token decode,
 *     Split-K decode (>= 512 tokens), and 2-slot batched decode
 *   - All 7 KV cache types (F16, BF16, F8_E4M3, Q8_0, Q4_0, TQ4, TQ3)
 *   - DualGpuEngine SingleMetal, LayerSplit (Metal+Cpu), and ExpertSplit (Metal+Cpu, ratio=0.5)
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
		return 3e-3;
	case KvCacheType::F8_E4M3:
	case KvCacheType::Q8_0:
		return 1e-2;
	default:
		return 6e-2;
	}
}

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.12f)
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
		       ("cinder_gptoss_metal_" + tag + "_" + std::to_string(getpid()));
		std::error_code ec;
		fs::remove_all(path, ec);
		fs::create_directories(path, ec);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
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
	static void f32(std::vector<uint8_t> &b, float v)
	{
		uint32_t u = 0u;
		std::memcpy(&u, &v, 4u);
		u32(b, u);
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
		f32(kv, v);
		n_kv++;
	}
	void kv_str_arr(const std::string &k, const std::vector<std::string> &arr)
	{
		str(kv, k);
		u32(kv, 9u);
		u32(kv, 8u);
		u64(kv, arr.size());
		for (const auto &s : arr)
			str(kv, s);
		n_kv++;
	}
	void add_f32(const std::string &name, const std::vector<uint64_t> &dims,
	             const std::vector<float> &vals)
	{
		while ((data.size() % 32u) != 0u)
			data.push_back(0u);
		const uint64_t off = data.size();
		str(ti, name);
		u32(ti, static_cast<uint32_t>(dims.size()));
		for (uint64_t d : dims)
			u64(ti, d);
		u32(ti, 0u); /* GGML_TYPE_F32 */
		u64(ti, off);
		const auto *raw = reinterpret_cast<const uint8_t *>(vals.data());
		data.insert(data.end(), raw, raw + vals.size() * sizeof(float));
		n_t++;
	}
	bool write(const fs::path &path) const
	{
		std::vector<uint8_t> out;
		out.insert(out.end(), {'G', 'G', 'U', 'F'});
		u32(out, 3u);
		u64(out, n_t);
		u64(out, n_kv);
		out.insert(out.end(), kv.begin(), kv.end());
		out.insert(out.end(), ti.begin(), ti.end());
		while ((out.size() % 32u) != 0u)
			out.push_back(0u);
		out.insert(out.end(), data.begin(), data.end());
		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(out.data()),
		        static_cast<std::streamsize>(out.size()));
		return static_cast<bool>(f);
	}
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

void sf_add_u8(std::vector<SfTensor> &v, const std::string &name,
               const std::vector<uint64_t> &shape, const std::vector<uint8_t> &vals)
{
	SfTensor t{name, "U8", shape, vals};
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

void write_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void quantize_mxfp4_3d(const std::vector<float> &src, uint32_t E, uint32_t R, uint32_t K,
                       std::vector<uint8_t> &blocks_out, std::vector<uint8_t> &scales_out)
{
	static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
	const uint32_t G = K / 32u;
	blocks_out.assign(static_cast<size_t>(E) * R * G * 16u, 0u);
	scales_out.assign(static_cast<size_t>(E) * R * G, 127u);

	auto encode_nibble = [](float v) -> uint8_t {
		const uint8_t sign = (v < 0.0f) ? 8u : 0u;
		const float av = std::fabs(v);
		uint8_t best = 0u;
		float best_err = std::fabs(av - kE2M1[0]);
		for (uint8_t i = 1u; i < 8u; i++) {
			const float err = std::fabs(av - kE2M1[i]);
			if (err < best_err) {
				best_err = err;
				best = i;
			}
		}
		return static_cast<uint8_t>(sign | best);
	};

	for (uint32_t e = 0u; e < E; e++) {
		for (uint32_t r = 0u; r < R; r++) {
			const float *row = src.data() + (static_cast<size_t>(e) * R + r) * K;
			for (uint32_t g = 0u; g < G; g++) {
				const float *blk = row + static_cast<size_t>(g) * 32u;
				float amax = 0.0f;
				for (uint32_t i = 0u; i < 32u; i++)
					amax = std::max(amax, std::fabs(blk[i]));
				int exp2_i = 0;
				if (amax > 0.0f)
					exp2_i =
						static_cast<int>(std::ceil(std::log2(amax / 6.0f)));
				const int e8m0_i = std::clamp(exp2_i + 127, 1, 254);
				const uint8_t e8m0 = static_cast<uint8_t>(e8m0_i);
				const float scale = std::ldexp(1.0f, e8m0_i - 127);
				const float inv_s = 1.0f / scale;
				const size_t s_idx = (static_cast<size_t>(e) * R + r) * G + g;
				scales_out[s_idx] = e8m0;
				uint8_t *dst = blocks_out.data() + s_idx * 16u;
				for (uint32_t j = 0u; j < 16u; j++) {
					const uint8_t lo = encode_nibble(blk[2u * j] * inv_s);
					const uint8_t hi = encode_nibble(blk[2u * j + 1u] * inv_s);
					dst[j] = static_cast<uint8_t>((lo & 0x0Fu) |
					                              ((hi & 0x0Fu) << 4));
				}
			}
		}
	}
}

struct SynthGptOss {
	uint32_t n_layers = 2u;
	uint32_t d_model = 64u;
	uint32_t d_ff_exp = 32u;
	uint32_t n_heads = 4u;
	uint32_t n_kv_heads = 2u;
	uint32_t head_dim = 64u; /* >= 64 exercises tiled FlashAttention d64 on Metal */
	uint32_t n_experts = 4u;
	uint32_t n_experts_used = 2u;
	uint32_t vocab = 32u;
	uint32_t sliding_window = 8u;
	uint32_t max_seq = 1024u;
	float swiglu_limit = 7.0f;

	std::vector<float> emb, out_norm, lm_head;
	struct Layer {
		std::vector<float> attn_norm, ffn_norm;
		std::vector<float> wq, wk, wv, wo;
		std::vector<float> bq, bk, bv, bo;
		std::vector<float> sinks;
		std::vector<float> router_w, router_b;
		std::vector<float> gate_w, up_w, down_w;
		std::vector<float> gate_b, up_b, down_b;
	};
	std::vector<Layer> layers;

	explicit SynthGptOss(uint32_t seed = 4100u)
	{
		emb = det_weights(static_cast<size_t>(vocab) * d_model, seed + 1u, 0.20f);
		out_norm.assign(d_model, 1.0f);
		lm_head = det_weights(static_cast<size_t>(vocab) * d_model, seed + 2u, 0.20f);
		/* Neutralize EOG rows (1=<|endoftext|>, 2=<|return|>) so greedy decode runs all steps. */
		for (uint32_t eid : {1u, 2u}) {
			std::fill(lm_head.begin() + static_cast<size_t>(eid) * d_model,
			          lm_head.begin() + static_cast<size_t>(eid + 1u) * d_model, 0.0f);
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
			lw.bq = det_weights(qdim, b + 5u, 0.05f);
			lw.bk = det_weights(kvdim, b + 6u, 0.05f);
			lw.bv = det_weights(kvdim, b + 7u, 0.05f);
			lw.bo = det_weights(d_model, b + 8u, 0.05f);
			lw.sinks.resize(n_heads);
			for (uint32_t h = 0u; h < n_heads; h++)
				lw.sinks[h] = -0.4f + 1.1f * static_cast<float>(h) +
				              0.35f * static_cast<float>(l);
			lw.router_w = det_weights(static_cast<size_t>(n_experts) * d_model, b + 9u,
			                          0.25f);
			lw.router_b = det_weights(n_experts, b + 10u, 0.35f);
			lw.gate_w = det_weights(static_cast<size_t>(n_experts) * d_ff_exp * d_model,
			                        b + 11u, 0.25f);
			lw.up_w = det_weights(static_cast<size_t>(n_experts) * d_ff_exp * d_model,
			                      b + 12u, 0.25f);
			lw.down_w = det_weights(static_cast<size_t>(n_experts) * d_model * d_ff_exp,
			                        b + 13u, 0.25f);
			lw.gate_b = det_weights(static_cast<size_t>(n_experts) * d_ff_exp, b + 14u,
			                        0.30f);
			lw.up_b = det_weights(static_cast<size_t>(n_experts) * d_ff_exp, b + 15u,
			                      0.30f);
			lw.down_b = det_weights(static_cast<size_t>(n_experts) * d_model, b + 16u,
			                        0.20f);
		}
	}

	std::vector<float> make_interleaved_gate_up_w(const Layer &lw) const
	{
		std::vector<float> out(static_cast<size_t>(n_experts) * 2u * d_ff_exp * d_model);
		for (uint32_t e = 0u; e < n_experts; e++) {
			for (uint32_t j = 0u; j < d_ff_exp; j++) {
				const float *gr = lw.gate_w.data() +
				                  (static_cast<size_t>(e) * d_ff_exp + j) * d_model;
				const float *ur = lw.up_w.data() +
				                  (static_cast<size_t>(e) * d_ff_exp + j) * d_model;
				float *dg =
					out.data() +
					(static_cast<size_t>(e) * 2u * d_ff_exp + 2u * j) * d_model;
				float *du = out.data() +
				            (static_cast<size_t>(e) * 2u * d_ff_exp + 2u * j + 1u) *
				                    d_model;
				std::memcpy(dg, gr, d_model * sizeof(float));
				std::memcpy(du, ur, d_model * sizeof(float));
			}
		}
		return out;
	}

	std::vector<float> make_interleaved_gate_up_b(const Layer &lw) const
	{
		std::vector<float> out(static_cast<size_t>(n_experts) * 2u * d_ff_exp);
		for (uint32_t e = 0u; e < n_experts; e++) {
			for (uint32_t j = 0u; j < d_ff_exp; j++) {
				out[static_cast<size_t>(e) * 2u * d_ff_exp + 2u * j] =
					lw.gate_b[static_cast<size_t>(e) * d_ff_exp + j];
				out[static_cast<size_t>(e) * 2u * d_ff_exp + 2u * j + 1u] =
					lw.up_b[static_cast<size_t>(e) * d_ff_exp + j];
			}
		}
		return out;
	}

	bool write_gguf(const fs::path &path, bool fused_interleaved) const
	{
		GgufWriter g;
		g.kv_str("general.architecture", "gpt-oss");
		g.kv_u32("gpt-oss.context_length", max_seq);
		g.kv_u32("gpt-oss.embedding_length", d_model);
		g.kv_u32("gpt-oss.block_count", n_layers);
		g.kv_u32("gpt-oss.feed_forward_length", d_ff_exp);
		g.kv_u32("gpt-oss.expert_count", n_experts);
		g.kv_u32("gpt-oss.expert_used_count", n_experts_used);
		g.kv_u32("gpt-oss.attention.head_count", n_heads);
		g.kv_u32("gpt-oss.attention.head_count_kv", n_kv_heads);
		g.kv_u32("gpt-oss.attention.key_length", head_dim);
		g.kv_u32("gpt-oss.attention.sliding_window", sliding_window);
		g.kv_f32("gpt-oss.attention.layer_norm_rms_epsilon", 1e-5f);
		g.kv_f32("gpt-oss.rope.freq_base", 150000.0f);
		g.kv_f32("gpt-oss.swiglu_limit", swiglu_limit);
		g.kv_str("gpt-oss.rope.scaling.type", "yarn");
		g.kv_f32("gpt-oss.rope.scaling.factor", 4.0f);
		g.kv_u32("gpt-oss.rope.scaling.original_context_length", 32u);
		g.kv_str("tokenizer.ggml.model", "gpt2");
		std::vector<std::string> toks(vocab);
		for (uint32_t i = 0u; i < vocab; i++)
			toks[i] = "t" + std::to_string(i);
		toks[1] = "<|endoftext|>";
		toks[2] = "<|return|>";
		toks[3] = "<|end|>";
		g.kv_str_arr("tokenizer.ggml.tokens", toks);
		g.kv_u32("tokenizer.ggml.eos_token_id", 1u);

		g.add_f32("token_embd.weight", {d_model, vocab}, emb);
		g.add_f32("output_norm.weight", {d_model}, out_norm);
		g.add_f32("output.weight", {d_model, vocab}, lm_head);

		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		for (uint32_t l = 0u; l < n_layers; l++) {
			const Layer &lw = layers[l];
			const std::string p = "blk." + std::to_string(l) + ".";
			g.add_f32(p + "attn_norm.weight", {d_model}, lw.attn_norm);
			g.add_f32(p + "ffn_norm.weight", {d_model}, lw.ffn_norm);
			g.add_f32(p + "attn_q.weight", {d_model, qdim}, lw.wq);
			g.add_f32(p + "attn_k.weight", {d_model, kvdim}, lw.wk);
			g.add_f32(p + "attn_v.weight", {d_model, kvdim}, lw.wv);
			g.add_f32(p + "attn_output.weight", {qdim, d_model}, lw.wo);
			g.add_f32(p + "attn_q.bias", {qdim}, lw.bq);
			g.add_f32(p + "attn_k.bias", {kvdim}, lw.bk);
			g.add_f32(p + "attn_v.bias", {kvdim}, lw.bv);
			g.add_f32(p + "attn_output.bias", {d_model}, lw.bo);
			g.add_f32(p + "attn_sinks.weight", {n_heads}, lw.sinks);
			g.add_f32(p + "ffn_gate_inp.weight", {d_model, n_experts}, lw.router_w);
			g.add_f32(p + "ffn_gate_inp.bias", {n_experts}, lw.router_b);
			if (fused_interleaved) {
				g.add_f32(p + "ffn_gate_up_exps.weight",
				          {d_model, 2u * d_ff_exp, n_experts},
				          make_interleaved_gate_up_w(lw));
				g.add_f32(p + "ffn_gate_up_exps.bias", {2u * d_ff_exp, n_experts},
				          make_interleaved_gate_up_b(lw));
			} else {
				g.add_f32(p + "ffn_gate_exps.weight",
				          {d_model, d_ff_exp, n_experts}, lw.gate_w);
				g.add_f32(p + "ffn_up_exps.weight", {d_model, d_ff_exp, n_experts},
				          lw.up_w);
				g.add_f32(p + "ffn_gate_exps.bias", {d_ff_exp, n_experts},
				          lw.gate_b);
				g.add_f32(p + "ffn_up_exps.bias", {d_ff_exp, n_experts}, lw.up_b);
			}
			g.add_f32(p + "ffn_down_exps.weight", {d_ff_exp, d_model, n_experts},
			          lw.down_w);
			g.add_f32(p + "ffn_down_exps.bias", {d_model, n_experts}, lw.down_b);
		}
		return g.write(path);
	}

	bool write_hf_dir(const fs::path &dir, bool mxfp4_experts) const
	{
		std::error_code ec;
		fs::create_directories(dir, ec);

		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "gpt_oss";
		cfg["vocab_size"] = static_cast<int64_t>(vocab);
		cfg["num_hidden_layers"] = static_cast<int64_t>(n_layers);
		cfg["hidden_size"] = static_cast<int64_t>(d_model);
		cfg["intermediate_size"] = static_cast<int64_t>(d_ff_exp);
		cfg["num_attention_heads"] = static_cast<int64_t>(n_heads);
		cfg["num_key_value_heads"] = static_cast<int64_t>(n_kv_heads);
		cfg["head_dim"] = static_cast<int64_t>(head_dim);
		cfg["max_position_embeddings"] = static_cast<int64_t>(max_seq);
		cfg["rms_norm_eps"] = 1e-5;
		cfg["rope_theta"] = 150000.0;
		cfg["sliding_window"] = static_cast<int64_t>(sliding_window);
		cfg["num_local_experts"] = static_cast<int64_t>(n_experts);
		cfg["experts_per_token"] = static_cast<int64_t>(n_experts_used);
		cfg["swiglu_limit"] = static_cast<double>(swiglu_limit);
		JsonValue lt = JsonValue::make_array();
		lt.push_back("sliding_attention");
		lt.push_back("full_attention");
		cfg["layer_types"] = std::move(lt);
		JsonValue rs = JsonValue::make_object();
		rs["rope_type"] = "yarn";
		rs["factor"] = 4.0;
		rs["original_max_position_embeddings"] = 32;
		cfg["rope_scaling"] = std::move(rs);
		if (mxfp4_experts) {
			JsonValue qc = JsonValue::make_object();
			qc["quant_method"] = "mxfp4";
			cfg["quantization_config"] = std::move(qc);
		}
		write_text(dir / "config.json", json_stringify(cfg));

		JsonValue tok_json = JsonValue::make_object();
		JsonValue tm = JsonValue::make_object();
		tm["type"] = "BPE";
		JsonValue tv = JsonValue::make_object();
		for (uint32_t i = 0u; i < vocab; i++)
			tv["t" + std::to_string(i)] = static_cast<int64_t>(i);
		tm["vocab"] = std::move(tv);
		tm["merges"] = JsonValue::make_array();
		tok_json["model"] = std::move(tm);
		write_text(dir / "tokenizer.json", json_stringify(tok_json));

		std::vector<SfTensor> ts;
		sf_add_f32(ts, "model.embed_tokens.weight", {vocab, d_model}, emb);
		sf_add_f32(ts, "model.norm.weight", {d_model}, out_norm);
		sf_add_f32(ts, "lm_head.weight", {vocab, d_model}, lm_head);

		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		for (uint32_t l = 0u; l < n_layers; l++) {
			const Layer &lw = layers[l];
			const std::string p = "model.layers." + std::to_string(l) + ".";
			sf_add_f32(ts, p + "input_layernorm.weight", {d_model}, lw.attn_norm);
			sf_add_f32(ts, p + "post_attention_layernorm.weight", {d_model},
			           lw.ffn_norm);
			sf_add_f32(ts, p + "self_attn.q_proj.weight", {qdim, d_model}, lw.wq);
			sf_add_f32(ts, p + "self_attn.k_proj.weight", {kvdim, d_model}, lw.wk);
			sf_add_f32(ts, p + "self_attn.v_proj.weight", {kvdim, d_model}, lw.wv);
			sf_add_f32(ts, p + "self_attn.o_proj.weight", {d_model, qdim}, lw.wo);
			sf_add_f32(ts, p + "self_attn.q_proj.bias", {qdim}, lw.bq);
			sf_add_f32(ts, p + "self_attn.k_proj.bias", {kvdim}, lw.bk);
			sf_add_f32(ts, p + "self_attn.v_proj.bias", {kvdim}, lw.bv);
			sf_add_f32(ts, p + "self_attn.o_proj.bias", {d_model}, lw.bo);
			sf_add_f32(ts, p + "self_attn.sinks", {n_heads}, lw.sinks);
			sf_add_f32(ts, p + "mlp.router.weight", {n_experts, d_model}, lw.router_w);
			sf_add_f32(ts, p + "mlp.router.bias", {n_experts}, lw.router_b);

			const auto gu_w = make_interleaved_gate_up_w(lw);
			const auto gu_b = make_interleaved_gate_up_b(lw);
			if (mxfp4_experts) {
				std::vector<uint8_t> gu_blk, gu_sc, dn_blk, dn_sc;
				quantize_mxfp4_3d(gu_w, n_experts, 2u * d_ff_exp, d_model, gu_blk,
				                  gu_sc);
				quantize_mxfp4_3d(lw.down_w, n_experts, d_model, d_ff_exp, dn_blk,
				                  dn_sc);
				sf_add_u8(ts, p + "mlp.experts.gate_up_proj_blocks",
				          {n_experts, 2u * d_ff_exp, d_model / 32u, 16u}, gu_blk);
				sf_add_u8(ts, p + "mlp.experts.gate_up_proj_scales",
				          {n_experts, 2u * d_ff_exp, d_model / 32u}, gu_sc);
				sf_add_u8(ts, p + "mlp.experts.down_proj_blocks",
				          {n_experts, d_model, d_ff_exp / 32u, 16u}, dn_blk);
				sf_add_u8(ts, p + "mlp.experts.down_proj_scales",
				          {n_experts, d_model, d_ff_exp / 32u}, dn_sc);
			} else {
				sf_add_f32(ts, p + "mlp.experts.gate_up_proj.weight",
				           {n_experts, 2u * d_ff_exp, d_model}, gu_w);
				sf_add_f32(ts, p + "mlp.experts.down_proj.weight",
				           {n_experts, d_model, d_ff_exp}, lw.down_w);
			}
			sf_add_f32(ts, p + "mlp.experts.gate_up_proj_bias",
			           {n_experts, 2u * d_ff_exp}, gu_b);
			sf_add_f32(ts, p + "mlp.experts.down_proj_bias", {n_experts, d_model},
			           lw.down_b);
		}
		return write_safetensors(dir / "model.safetensors", ts);
	}
};

struct Scenario {
	uint32_t max_seq = 128u;
	uint32_t max_slots = 1u;
	uint32_t prefill_chunk = 20u;
	uint32_t seq_len = 24u;
	uint32_t n_decode = 2u;
	KvCacheType kv_type = KvCacheType::F16;
	MatmulPath path = MatmulPath::Auto;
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

void open_gptoss(const fs::path &path, std::unique_ptr<ModelStore> &store, ModelConfig &cfg)
{
	std::string err;
	CHECK(open_model_store(path.string(), store, &err) == 0,
	      "open_model_store " + path.string() + ": " + err);
	CHECK(store->parse_model_config(cfg, &err) == 0,
	      "parse_model_config " + path.string() + ": " + err);
	CHECK(cfg.arch == ArchKind::GptOss && cfg.has_attn_sinks && cfg.moe_softmax_after_topk &&
	              cfg.moe_router_bias_pre_gate && cfg.ffn_act == FfnActivation::GptOssSwiGlu,
	      "parsed GptOss config");
}

void test_gptoss_metal_formats_and_attn_paths()
{
	const SynthGptOss m(4100u);
	TempDir td("parity");
	const fs::path gguf_fused = td.path / "gptoss_fused.gguf";
	const fs::path gguf_split = td.path / "gptoss_split.gguf";
	const fs::path hf_f32_dir = td.path / "gptoss_hf_f32";
	const fs::path hf_mxfp4_dir = td.path / "gptoss_hf_mxfp4";

	CHECK(m.write_gguf(gguf_fused, true), "write fused interleaved GGUF");
	CHECK(m.write_gguf(gguf_split, false), "write split GGUF");
	CHECK(m.write_hf_dir(hf_f32_dir, false), "write HF F32 dir");
	CHECK(m.write_hf_dir(hf_mxfp4_dir, true), "write HF 4D MXFP4 dir");

	std::unique_ptr<ModelStore> s_fused, s_split, s_hf_f32, s_hf_mxfp4;
	ModelConfig c_fused{}, c_split{}, c_hf_f32{}, c_hf_mxfp4{};
	open_gptoss(gguf_fused, s_fused, c_fused);
	open_gptoss(gguf_split, s_split, c_split);
	open_gptoss(hf_f32_dir, s_hf_f32, c_hf_f32);
	open_gptoss(hf_mxfp4_dir, s_hf_mxfp4, c_hf_mxfp4);

	/* 1. FlashAttention prefill (>= 16 tokens) + grouped MoE GEMM + decode across all 4 formats */
	{
		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 3u;
		sc.path = MatmulPath::Auto;
		expect_parity("gptoss gguf-fused flash+grouped+decode", *s_fused, c_fused, sc,
		              2e-3);
		expect_parity("gptoss gguf-split flash+grouped+decode", *s_split, c_split, sc,
		              2e-3);
		expect_parity("gptoss hf-f32 flash+grouped+decode", *s_hf_f32, c_hf_f32, sc, 2e-3);
		expect_parity("gptoss hf-mxfp4 flash+grouped+decode", *s_hf_mxfp4, c_hf_mxfp4, sc,
		              3e-3);
	}

	/* 2. Scalar path (paged decode + per-token MoE GEMV) across all 4 formats + fused==split parity */
	{
		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 16u;
		sc.seq_len = 20u;
		sc.n_decode = 3u;
		sc.path = MatmulPath::Scalar;
		expect_parity("gptoss gguf-fused scalar", *s_fused, c_fused, sc, 1e-3);
		expect_parity("gptoss gguf-split scalar", *s_split, c_split, sc, 1e-3);
		expect_parity("gptoss hf-f32 scalar", *s_hf_f32, c_hf_f32, sc, 1e-3);
		expect_parity("gptoss hf-mxfp4 scalar", *s_hf_mxfp4, c_hf_mxfp4, sc, 2e-3);

		auto mf = create_metal_backend(nullptr);
		auto ms = create_metal_backend(nullptr);
		auto mh = create_metal_backend(nullptr);
		CHECK(mf && ms && mh, "create Metal backends for fused/split/hf parity");
		std::vector<float> out_fused, out_split, out_hf;
		CHECK(run_scenario(*mf, *s_fused, c_fused, sc, out_fused) &&
		              run_scenario(*ms, *s_split, c_split, sc, out_split) &&
		              run_scenario(*mh, *s_hf_f32, c_hf_f32, sc, out_hf),
		      "run fused/split/hf on Metal");
		const double fs_diff =
			max_abs(out_fused, out_split) / std::max(1.0, ref_peak(out_fused));
		const double fh_diff =
			max_abs(out_fused, out_hf) / std::max(1.0, ref_peak(out_fused));
		std::printf("  %-44s norm_diff=%.3e\n", "gptoss metal fused vs split", fs_diff);
		std::printf("  %-44s norm_diff=%.3e\n", "gptoss metal fused vs hf-f32", fh_diff);
		CHECK(fs_diff <= 1e-4, "Metal fused interleaved matches Metal split");
		CHECK(fh_diff <= 1e-4, "Metal GGUF fused matches Metal HF F32");

		/* Switching an already-loaded backend from Scalar -> Auto with n_tokens <= scratch_tokens_
		 * must allocate grouped-MoE indirect scratch and preserve parity. */
		CHECK(mf->set_matmul_path(MatmulPath::Auto) == 0,
		      "switch loaded Metal backend from Scalar to Auto");
		mf->reset_slot(0u);
		std::vector<float> out_after_switch;
		CHECK(run_loaded_scenario_body(*mf, c_fused, sc, out_after_switch),
		      "run loaded gptoss backend after Scalar->Auto switch");
		const double sw_diff =
			max_abs(out_fused, out_after_switch) / std::max(1.0, ref_peak(out_fused));
		std::printf("  %-44s norm_diff=%.3e\n", "gptoss metal Scalar->Auto switch",
		            sw_diff);
		CHECK(sw_diff <= 2e-3, "Metal Scalar->Auto switch matches Scalar output");
	}

	/* 3. Split-K decode (seq_len >= 512) + FlashAttention prefill (Auto) */
	{
		Scenario sc;
		sc.max_seq = 1024u;
		sc.prefill_chunk = 64u;
		sc.seq_len = 560u;
		sc.n_decode = 2u;
		sc.path = MatmulPath::Auto;
		expect_parity("gptoss gguf-fused splitk seq560", *s_fused, c_fused, sc, 3e-3);
		expect_parity("gptoss hf-mxfp4 splitk seq560", *s_hf_mxfp4, c_hf_mxfp4, sc, 4e-3);
	}

	/* 4. 2-slot batched decode */
	{
		Scenario sc;
		sc.max_seq = 128u;
		sc.max_slots = 2u;
		sc.prefill_chunk = 16u;
		sc.seq_len = 20u;
		sc.n_decode = 2u;
		sc.batched_tail = true;
		sc.path = MatmulPath::Auto;
		expect_parity("gptoss gguf-fused batched2 decode", *s_fused, c_fused, sc, 3e-3);
		expect_parity("gptoss hf-mxfp4 batched2 decode", *s_hf_mxfp4, c_hf_mxfp4, sc, 3e-3);
	}

	/* 5. All 7 KV cache types */
	for (KvCacheType kt : kAllKvTypes) {
		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 2u;
		sc.kv_type = kt;
		sc.path = MatmulPath::Auto;
		expect_parity(
			("gptoss gguf-fused kv" + std::to_string(static_cast<int>(kt))).c_str(),
			*s_fused, c_fused, sc, kv_tol(kt));
	}
}

void test_gptoss_metal_dual_gpu_modes()
{
	TempDir td("dual_gpu");
	const SynthGptOss w(5200u);
	const fs::path gguf_path = td.path / "gptoss_fused.gguf";
	const fs::path hf_mxfp4_dir = td.path / "gptoss_mxfp4";
	CHECK(w.write_gguf(gguf_path, true), "write gptoss GGUF for DualGpuEngine");
	CHECK(w.write_hf_dir(hf_mxfp4_dir, true), "write gptoss MXFP4 for DualGpuEngine");

	std::vector<int32_t> prompt(24u);
	for (size_t i = 0u; i < prompt.size(); i++)
		prompt[i] = static_cast<int32_t>(4u + (i * 5u + 1u) % (w.vocab - 4u));

	auto check_modes = [&](const char *tag, const fs::path &model_path) {
		EngineOptions base{};
		base.model_path = model_path.string();
		base.mode = ExecMode::SingleCpu;
		base.context_len = 128u;
		base.prefill_chunk = 16u;
		base.prefix_cache_slots = 0u;
		base.temperature = 0.0f;
		base.matmul_path = MatmulPath::Auto;

		std::string err;
		RunStats ref;
		{
			DualGpuEngine eng;
			CHECK(eng.init(base, &err) == 0 &&
			              eng.generate(prompt, 6u, ref, nullptr, &err) == 0,
			      std::string(tag) + " SingleCpu: " + err);
			CHECK(ref.generated_ids.size() == 6u, "SingleCpu generated 6 tokens");
		}
		{
			EngineOptions sm = base;
			sm.mode = ExecMode::SingleMetal;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(sm, &err) == 0 &&
			              eng.generate(prompt, 6u, st, nullptr, &err) == 0,
			      std::string(tag) + " SingleMetal: " + err);
			CHECK(st.generated_ids == ref.generated_ids,
			      std::string(tag) + " SingleMetal matches SingleCpu");
		}
		{
			EngineOptions ls = base;
			ls.mode = ExecMode::LayerSplit;
			ls.first_gpu = GpuChoice::Metal;
			ls.second_gpu = GpuChoice::Cpu;
			ls.split_layer = 1u;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(ls, &err) == 0 &&
			              eng.generate(prompt, 6u, st, nullptr, &err) == 0,
			      std::string(tag) + " LayerSplit (Metal+Cpu): " + err);
			CHECK(st.generated_ids == ref.generated_ids,
			      std::string(tag) + " LayerSplit matches SingleCpu");
		}
		{
			EngineOptions es = base;
			es.mode = ExecMode::ExpertSplit;
			es.first_gpu = GpuChoice::Metal;
			es.second_gpu = GpuChoice::Cpu;
			es.expert_ratio = 0.5f;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(es, &err) == 0 &&
			              eng.generate(prompt, 6u, st, nullptr, &err) == 0,
			      std::string(tag) + " ExpertSplit (Metal+Cpu, ratio=0.5): " + err);
			CHECK(st.generated_ids == ref.generated_ids,
			      std::string(tag) + " ExpertSplit matches SingleCpu");
		}
		for (int dir = 0; dir < 2; dir++) {
			EngineOptions pd = base;
			pd.mode = ExecMode::PrefillDecode;
			pd.prefill_gpu = (dir == 0) ? GpuChoice::Metal : GpuChoice::Cpu;
			pd.decode_gpu = (dir == 0) ? GpuChoice::Cpu : GpuChoice::Metal;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(pd, &err) == 0 &&
			              eng.generate(prompt, 6u, st, nullptr, &err) == 0,
			      std::string(tag) + " PrefillDecode (dir=" + std::to_string(dir) +
			              "): " + err);
			CHECK(st.generated_ids == ref.generated_ids,
			      std::string(tag) + " PrefillDecode (dir=" + std::to_string(dir) +
			              ") matches SingleCpu");
		}
		{
			EngineOptions pa = base;
			pa.mode = ExecMode::PrefillAccel;
			pa.prefill_gpu = GpuChoice::Metal;
			pa.decode_gpu = GpuChoice::Cpu;
			pa.split_layer = 1u;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(pa, &err) == 0 &&
			              eng.generate(prompt, 6u, st, nullptr, &err) == 0,
			      std::string(tag) + " PrefillAccel (Metal->Cpu): " + err);
			CHECK(st.generated_ids == ref.generated_ids,
			      std::string(tag) + " PrefillAccel matches SingleCpu");
		}

		/* RAM + .cpx SSD PrefixCache parity on SingleMetal (preserves alternating SWA ring + sinks). */
		std::vector<int32_t> p2 = prompt;
		std::vector<int32_t> p3 = prompt;
		for (size_t i = 16u; i < p2.size(); i++) {
			p2[i] = static_cast<int32_t>(4u + (i * 7u + 3u) % (w.vocab - 4u));
			p3[i] = static_cast<int32_t>(4u + (i * 11u + 5u) % (w.vocab - 4u));
		}
		RunStats ref_p2, ref_p3;
		{
			DualGpuEngine eng;
			CHECK(eng.init(base, &err) == 0 &&
			              eng.generate(p2, 6u, ref_p2, nullptr, &err) == 0 &&
			              eng.generate(p3, 6u, ref_p3, nullptr, &err) == 0,
			      std::string(tag) + " SingleCpu uncached p2/p3: " + err);
		}
		const fs::path cache_dir = td.path / (std::string("cpx_") + tag);
		EngineOptions cached = base;
		cached.mode = ExecMode::SingleMetal;
		cached.prefix_cache_slots = 4u;
		cached.prefix_cache_dir = cache_dir.string();
		cached.prefix_cache_disk_mb = 32u;
		{
			DualGpuEngine eng;
			GenerateRequest req1{};
			req1.prompt_ids = prompt;
			req1.max_tokens = 6u;
			req1.prefix_checkpoint_pos = 16u;
			RunStats st1, st2;
			CHECK(eng.init(cached, &err) == 0 &&
			              eng.generate(req1, st1, nullptr, &err) == 0 &&
			              eng.generate(p2, 6u, st2, nullptr, &err) == 0,
			      std::string(tag) + " SingleMetal RAM PrefixCache: " + err);
			CHECK(st1.generated_ids == ref.generated_ids,
			      std::string(tag) + " SingleMetal cached prompt matches SingleCpu");
			CHECK(st2.prefix_cache_hit && st2.cached_prompt_tokens == 16u,
			      std::string(tag) + " SingleMetal RAM PrefixCache hit == 16 tokens");
			CHECK(st2.generated_ids == ref_p2.generated_ids,
			      std::string(tag) +
			              " SingleMetal RAM PrefixCache p2 matches SingleCpu");
			eng.shutdown();
		}
		{
			/* Fresh engine instance reloads checkpoint from .cpx SSD PrefixCache. */
			DualGpuEngine eng2;
			RunStats st3;
			CHECK(eng2.init(cached, &err) == 0 &&
			              eng2.generate(p3, 6u, st3, nullptr, &err) == 0,
			      std::string(tag) + " SingleMetal .cpx SSD PrefixCache: " + err);
			CHECK(st3.prefix_cache_hit && st3.cached_prompt_tokens == 16u,
			      std::string(tag) +
			              " SingleMetal .cpx SSD PrefixCache hit == 16 tokens");
			CHECK(eng2.prefix_cache_stats().disk_hits > 0u,
			      std::string(tag) + " SingleMetal .cpx disk_hits > 0");
			CHECK(st3.generated_ids == ref_p3.generated_ids,
			      std::string(tag) +
			              " SingleMetal .cpx SSD PrefixCache p3 matches SingleCpu");
		}
		std::printf("  %-44s greedy match (SingleMetal/LayerSplit/ExpertSplit/"
		            "PrefillDecode/PrefillAccel/PrefixCache)\n",
		            tag);
	};

	check_modes("gptoss gguf-fused", gguf_path);
	check_modes("gptoss hf-mxfp4", hf_mxfp4_dir);
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_gptoss_metal_formats_and_attn_paths();
		test_gptoss_metal_dual_gpu_modes();
	}
	std::printf("worst normalized diff: %.3e\n", g_worst);
	if (g_fails != 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_gptoss_metal\n");
	return 0;
}
