/*
 * Cinder: tests/test_engine_llama4_metal.mm
 *
 * MetalBackend vs CpuRefBackend parity for Meta Llama 4 text (ArchKind::Llama4)
 * and Mistral 3 position-dependent Q temperature scaling (llama_4_scaling_beta):
 *   - Synthetic GGUF (split experts), HF multimodal (fused gate_up_proj + stripped
 *     vision keys), and HF switch_mlp checkpoints on an interleaved 4-layer
 *     Maverick model (3 chunked RoPE + 1 full NoPE, alternating dense/MoE step=2,
 *     weightless post-RoPE QK-norm, NoPE temp scaling, pre-expert sigmoid MoE +
 *     shared expert)
 *   - Chunked local attention boundary isolation on both FlashAttention (Auto) and
 *     Scalar paged attention, weightless post-RoPE QK-norm, NoPE temp scaling,
 *     Mistral 3 (attn_temp_nope_only = false), and Scope routing capture
 *   - Auto (FlashAttention + grouped MoE), Scalar (paged GQA + per-token MoE),
 *     and Scalar -> Auto in-place switching
 *   - Split-K decode (seq_len = 560 across chunked RoPE and full NoPE), 2-slot
 *     batched decode, all 7 KV cache dtypes (F16..TQ3)
 *   - DualGpuEngine modes: SingleMetal, LayerSplit (Metal+Cpu), ExpertSplit
 *     (Metal+Cpu across interleaved dense/MoE), PrefillDecode, PrefillAccel,
 *     and RAM + .cpx SSD PrefixCache
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "base/json.h"
#include "backend/common/kv_block_pool.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"
#include "core/scope_types.h"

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
		static uint64_t seq = 0u;
		path = fs::temp_directory_path() /
		       ("cinder_llama4_metal_" + tag + "_" + std::to_string(getpid()) + "_" +
		        std::to_string(seq++));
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
	void kv_bool(const std::string &k, bool v)
	{
		str(kv, k);
		u32(kv, 7u);
		kv.push_back(v ? 1u : 0u);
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
	write_text(dir / "tokenizer.json", json_stringify(tok_json));
}

/*
 * Synthetic 4-layer Maverick-style Llama 4 model (head_dim = 64 exercises tiled
 * FlashAttention d64 on Metal):
 *   Layers 0, 1, 2: RoPE + chunked local attention + weightless post-RoPE QK-norm
 *   Layer  3:       NoPE + full causal attention + position-dependent temp tuning
 *   Layers 0, 2:    Dense SwiGLU FFN (d_ff = 48)
 *   Layers 1, 3:    Interleaved MoE (E=4, top_k=2, d_ff_exp=32, pre-expert sigmoid + shared)
 */
struct SynthLlama4 {
	uint32_t n_layers = 4u;
	uint32_t d_model = 64u;
	uint32_t d_ff_dense = 48u;
	uint32_t d_ff_exp = 32u;
	uint32_t n_heads = 4u;
	uint32_t n_kv_heads = 2u;
	uint32_t head_dim = 64u;
	uint32_t n_experts = 4u;
	uint32_t n_experts_used = 2u;
	uint32_t vocab = 32u;
	uint32_t chunk_size = 4u;
	uint32_t max_seq = 1024u;
	float floor_scale = 4.0f;
	float attn_scale = 0.15f;

	std::vector<float> emb, out_norm, lm_head;
	struct Layer {
		bool is_moe = false;
		std::vector<float> attn_norm, ffn_norm;
		std::vector<float> wq, wk, wv, wo;
		std::vector<float> fg, fu, fd;
		std::vector<float> router_w;
		std::vector<float> gate_w, up_w, down_w;
		std::vector<float> sh_gate, sh_up, sh_down;
	};
	std::vector<Layer> layers;

	explicit SynthLlama4(uint32_t seed = 6200u, uint32_t chunk_sz = 4u) : chunk_size(chunk_sz)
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
		GgufWriter w;
		w.kv_str("general.architecture", "llama4");
		w.kv_u32("llama4.block_count", n_layers);
		w.kv_u32("llama4.embedding_length", d_model);
		w.kv_u32("llama4.feed_forward_length", d_ff_dense);
		w.kv_u32("llama4.expert_count", n_experts);
		w.kv_u32("llama4.expert_used_count", n_experts_used);
		w.kv_u32("llama4.expert_feed_forward_length", d_ff_exp);
		w.kv_u32("llama4.expert_shared_feed_forward_length", d_ff_exp);
		w.kv_u32("llama4.attention.head_count", n_heads);
		w.kv_u32("llama4.attention.head_count_kv", n_kv_heads);
		w.kv_u32("llama4.attention.key_length", head_dim);
		w.kv_u32("llama4.attention.value_length", head_dim);
		w.kv_u32("llama4.attention.chunk_size", chunk_size);
		w.kv_u32("llama4.no_rope_layer_step", 4u);
		w.kv_bool("llama4.use_qk_norm", true);
		w.kv_bool("llama4.attention.use_temperature_tuning", true);
		w.kv_f32("llama4.attention.floor_scale", floor_scale);
		w.kv_f32("llama4.attention.temperature_scale", attn_scale);
		w.kv_u32("llama4.interleave_moe_layer_step", 2u);
		w.kv_u32("llama4.context_length", max_seq);
		w.kv_f32("llama4.attention.layer_norm_rms_epsilon", 1e-5f);
		w.kv_f32("llama4.rope.freq_base", 500000.0f);

		std::vector<std::string> toks(vocab);
		toks[0] = "<|begin_of_text|>";
		toks[1] = "<|end_of_text|>";
		toks[2] = "<|eot|>";
		toks[3] = "<|eom|>";
		toks[4] = "<|header_start|>";
		toks[5] = "<|header_end|>";
		for (uint32_t i = 6u; i < vocab; i++)
			toks[i] = "tok" + std::to_string(i);
		w.kv_str("tokenizer.ggml.model", "gpt2");
		w.kv_str_arr("tokenizer.ggml.tokens", toks);
		w.kv_u32("tokenizer.ggml.bos_token_id", 0u);
		w.kv_u32("tokenizer.ggml.eos_token_id", 1u);

		const uint64_t qdim = static_cast<uint64_t>(n_heads) * head_dim;
		const uint64_t kvdim = static_cast<uint64_t>(n_kv_heads) * head_dim;
		w.add_f32("token_embd.weight", {d_model, vocab}, emb);
		w.add_f32("output_norm.weight", {d_model}, out_norm);
		w.add_f32("output.weight", {d_model, vocab}, lm_head);
		for (uint32_t l = 0u; l < n_layers; l++) {
			const Layer &lw = layers[l];
			const std::string p = "blk." + std::to_string(l) + ".";
			w.add_f32(p + "attn_norm.weight", {d_model}, lw.attn_norm);
			w.add_f32(p + "ffn_norm.weight", {d_model}, lw.ffn_norm);
			w.add_f32(p + "attn_q.weight", {d_model, qdim}, lw.wq);
			w.add_f32(p + "attn_k.weight", {d_model, kvdim}, lw.wk);
			w.add_f32(p + "attn_v.weight", {d_model, kvdim}, lw.wv);
			w.add_f32(p + "attn_output.weight", {qdim, d_model}, lw.wo);
			if (!lw.is_moe) {
				w.add_f32(p + "ffn_gate.weight", {d_model, d_ff_dense}, lw.fg);
				w.add_f32(p + "ffn_up.weight", {d_model, d_ff_dense}, lw.fu);
				w.add_f32(p + "ffn_down.weight", {d_ff_dense, d_model}, lw.fd);
			} else {
				w.add_f32(p + "ffn_gate_inp.weight", {d_model, n_experts},
				          lw.router_w);
				w.add_f32(p + "ffn_gate_exps.weight",
				          {d_model, d_ff_exp, n_experts}, lw.gate_w);
				w.add_f32(p + "ffn_up_exps.weight", {d_model, d_ff_exp, n_experts},
				          lw.up_w);
				w.add_f32(p + "ffn_down_exps.weight",
				          {d_ff_exp, d_model, n_experts}, lw.down_w);
				w.add_f32(p + "ffn_gate_shexp.weight", {d_model, d_ff_exp},
				          lw.sh_gate);
				w.add_f32(p + "ffn_up_shexp.weight", {d_model, d_ff_exp}, lw.sh_up);
				w.add_f32(p + "ffn_down_shexp.weight", {d_ff_exp, d_model},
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
		write_text(dir / "config.json", json_stringify(cfg_j));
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
                              std::vector<float> &out,
                              const std::vector<int32_t> *custom_toks = nullptr)
{
	out.clear();
	const uint32_t V = cfg.vocab_size;
	std::vector<float> row(V);
	std::vector<uint32_t> lens(sc.max_slots);
	for (uint32_t slot = 0u; slot < sc.max_slots; slot++) {
		const uint32_t len = (custom_toks && slot == 0u)
		                             ? static_cast<uint32_t>(custom_toks->size())
		                             : (sc.seq_len + 5u * slot);
		lens[slot] = len;
		std::vector<int32_t> toks(len);
		if (custom_toks && slot == 0u) {
			toks = *custom_toks;
		} else {
			for (uint32_t i = 0u; i < len; i++)
				toks[i] = static_cast<int32_t>(6u + (i * 11u + 3u + slot * 5u) %
				                                            (V - 6u));
		}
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
		const int32_t tok = static_cast<int32_t>(6u + (step * 7u + 13u) % (V - 6u));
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
			toks[s] = static_cast<int32_t>(6u + (s * 3u + 5u) % (V - 6u));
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
                  const Scenario &sc, std::vector<float> &out,
                  const std::vector<int32_t> *custom_toks = nullptr)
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
	return run_loaded_scenario_body(be, cfg, sc, out, custom_toks);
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

void open_llama4(const fs::path &path, std::unique_ptr<ModelStore> &store, ModelConfig &cfg)
{
	std::string err;
	CHECK(open_model_store(path.string(), store, &err) == 0 && store != nullptr,
	      "open_model_store(" + path.string() + "): " + err);
	CHECK(store->parse_model_config(cfg, &err) == 0,
	      "parse_model_config(" + path.string() + "): " + err);
}

void test_llama4_metal_feature_isolation_and_mistral3()
{
	TempDir td("features");
	const SynthLlama4 w(6200u, 4u);
	const fs::path gguf_path = td.path / "llama4.gguf";
	CHECK(w.write_gguf(gguf_path), "write feature test GGUF");

	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	open_llama4(gguf_path, store, cfg);

	/* 1. Chunked local attention boundary isolation on both FlashAttention (Auto) and Scalar. */
	{
		/* FlashAttention (prefill_chunk = 20 >= 16, chunk_size = 16): tokens [0..15] in chunk 0,
		 * tokens [16..19] in chunk 1. Mutating tokens [0..15] must leave logits at pos 19 untouched. */
		ModelConfig c_fa = cfg;
		c_fa.n_layers = 1u;
		c_fa.layer_use_rope = {1u};
		c_fa.layer_sliding_windows = {16u};
		c_fa.layer_is_moe = {0u};
		c_fa.swa_is_chunked = true;
		c_fa.attn_temp_scale = 0.0f;

		std::vector<int32_t> pa(20u), pb(20u);
		for (uint32_t i = 0u; i < 20u; i++) {
			pa[i] = static_cast<int32_t>(6u + (i * 3u) % (w.vocab - 6u));
			pb[i] = (i < 16u)
			                ? static_cast<int32_t>(6u + (i * 7u + 5u) % (w.vocab - 6u))
			                : pa[i];
		}

		for (MatmulPath path : {MatmulPath::Auto, MatmulPath::Scalar}) {
			Scenario sc;
			sc.max_seq = 64u;
			sc.prefill_chunk = 20u;
			sc.seq_len = 20u;
			sc.n_decode = 0u;
			sc.path = path;
			auto m1 = create_metal_backend(nullptr);
			auto m2 = create_metal_backend(nullptr);
			auto cpu = create_cpu_backend();
			CHECK(m1 && m2 && cpu, "create backends for chunked isolation");
			std::vector<float> oa, ob, oref;
			CHECK(run_scenario(*m1, *store, c_fa, sc, oa, &pa) &&
			              run_scenario(*m2, *store, c_fa, sc, ob, &pb) &&
			              run_scenario(*cpu, *store, c_fa, sc, oref, &pa),
			      "run chunked isolation");
			const double iso_diff = max_abs(oa, ob) / std::max(1.0, ref_peak(oa));
			const double cpu_diff = max_abs(oref, oa) / std::max(1.0, ref_peak(oref));
			std::printf("  %-44s iso=%.3e cpu=%.3e\n",
			            path == MatmulPath::Auto ? "chunked isolation (Auto/Flash)"
			                                     : "chunked isolation (Scalar)",
			            iso_diff, cpu_diff);
			CHECK(iso_diff <= 1e-6, "chunked attention isolated chunk 1 from chunk 0");
			CHECK(cpu_diff <= 1e-3, "chunked attention matches CPU");
		}

		/* Standard sliding window (swa_is_chunked = false) with same tokens MUST differ when chunk 0 changes. */
		ModelConfig c_sl = c_fa;
		c_sl.swa_is_chunked = false;
		Scenario sc;
		sc.max_seq = 64u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 20u;
		sc.n_decode = 0u;
		sc.path = MatmulPath::Auto;
		auto ms1 = create_metal_backend(nullptr);
		auto ms2 = create_metal_backend(nullptr);
		std::vector<float> sa, sb;
		CHECK(run_scenario(*ms1, *store, c_sl, sc, sa, &pa) &&
		              run_scenario(*ms2, *store, c_sl, sc, sb, &pb),
		      "run sliding comparison");
		const double sl_diff = max_abs(sa, sb) / std::max(1.0, ref_peak(sa));
		CHECK(sl_diff > 1e-3, "sliding window W=16 attends across chunk 0 boundary");
	}

	/* 2. Weightless post-RoPE QK-norm vs disabled */
	{
		ModelConfig c_qk = cfg;
		c_qk.n_layers = 1u;
		c_qk.layer_use_rope = {1u};
		c_qk.layer_sliding_windows = {0u};
		c_qk.layer_is_moe = {0u};
		c_qk.qk_norm_weightless = true;
		c_qk.attn_temp_scale = 0.0f;

		ModelConfig c_noqk = c_qk;
		c_noqk.qk_norm_weightless = false;

		Scenario sc;
		sc.max_seq = 64u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 2u;
		sc.path = MatmulPath::Auto;
		expect_parity("llama4 weightless qk-norm", *store, c_qk, sc, 1e-3);

		auto m_on = create_metal_backend(nullptr);
		auto m_off = create_metal_backend(nullptr);
		std::vector<float> o_on, o_off;
		CHECK(run_scenario(*m_on, *store, c_qk, sc, o_on) &&
		              run_scenario(*m_off, *store, c_noqk, sc, o_off),
		      "run weightless qk-norm toggle");
		CHECK(max_abs(o_on, o_off) / std::max(1.0, ref_peak(o_on)) > 1e-3,
		      "weightless post-RoPE QK-norm changes Metal output");
	}

	/* 3. NoPE temp scaling + Mistral 3 all-layer temp scaling (attn_temp_nope_only = false) */
	{
		ModelConfig c_nope = cfg;
		c_nope.n_layers = 1u;
		c_nope.layer_use_rope = {0u};
		c_nope.layer_sliding_windows = {0u};
		c_nope.layer_is_moe = {0u};
		c_nope.qk_norm_weightless = true; /* disabled automatically on NoPE */
		c_nope.attn_temp_nope_only = true;
		c_nope.attn_temp_scale = 0.25f;
		c_nope.attn_temp_floor_scale = 4.0f;

		Scenario sc;
		sc.max_seq = 64u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 2u;
		sc.path = MatmulPath::Auto;
		expect_parity("llama4 NoPE temp scaling (Auto)", *store, c_nope, sc, 1e-3);

		/* Mistral 3: RoPE layer with attn_temp_nope_only = false, pos_offset = 0.0f */
		ModelConfig c_m3 = c_nope;
		c_m3.layer_use_rope = {1u};
		c_m3.qk_norm_weightless = false;
		c_m3.attn_temp_pos_offset = 0.0f;
		c_m3.attn_temp_nope_only = false;
		expect_parity("mistral3 all-layer temp (Auto)", *store, c_m3, sc, 1e-3);

		Scenario sc_s = sc;
		sc_s.path = MatmulPath::Scalar;
		expect_parity("mistral3 all-layer temp (Scalar)", *store, c_m3, sc_s, 1e-3);

		Scenario sc_b;
		sc_b.max_seq = 64u;
		sc_b.max_slots = 2u;
		sc_b.prefill_chunk = 16u;
		sc_b.seq_len = 20u;
		sc_b.n_decode = 2u;
		sc_b.batched_tail = true;
		sc_b.path = MatmulPath::Auto;
		expect_parity("mistral3 all-layer temp (batched2)", *store, c_m3, sc_b, 2e-3);

		ModelConfig c_m3_off = c_m3;
		c_m3_off.attn_temp_scale = 0.0f;
		auto m_on = create_metal_backend(nullptr);
		auto m_off = create_metal_backend(nullptr);
		std::vector<float> o_on, o_off;
		CHECK(run_scenario(*m_on, *store, c_m3, sc, o_on) &&
		              run_scenario(*m_off, *store, c_m3_off, sc, o_off),
		      "run Mistral 3 temp scaling toggle");
		CHECK(max_abs(o_on, o_off) / std::max(1.0, ref_peak(o_on)) > 1e-3,
		      "Mistral 3 attn_temp_nope_only=false scales Q on RoPE layers");
	}

	/* 4. Scope routing capture on interleaved dense/MoE (layers 1 and 3 only) */
	{
		auto cpu = create_cpu_backend();
		auto metal = create_metal_backend(nullptr);
		CHECK(cpu && metal, "create backends for scope routing");

		scope::ScopePlan plan{};
		plan.flags = scope::kScopeCaptureRouting;
		scope::ScopeStepCapture cap_cpu{}, cap_mtl{};

		Scenario sc;
		sc.max_seq = 64u;
		sc.prefill_chunk = 8u;
		sc.seq_len = 8u;
		sc.n_decode = 1u;
		sc.path = MatmulPath::Auto;

		CHECK(cpu->scope_capability() != nullptr && metal->scope_capability() != nullptr,
		      "ScopeCapability expected");
		cpu->scope_capability()->set_scope_context(&plan, &cap_cpu);
		metal->scope_capability()->set_scope_context(&plan, &cap_mtl);
		std::vector<float> o_cpu, o_mtl;
		CHECK(run_scenario(*cpu, *store, cfg, sc, o_cpu) &&
		              run_scenario(*metal, *store, cfg, sc, o_mtl),
		      "run scope routing capture");
		CHECK(cap_cpu.n_moe_layers == 2u && cap_mtl.n_moe_layers == 2u,
		      "Scope interleaved n_moe_layers == 2");
		CHECK(cap_cpu.expert_k == 2u && cap_mtl.expert_k == 2u, "Scope expert_k == 2");
		CHECK(cap_cpu.expert_ids == cap_mtl.expert_ids,
		      "Scope Metal expert_ids match CPU on interleaved dense/MoE");
		CHECK(cap_cpu.expert_shares == cap_mtl.expert_shares,
		      "Scope Metal expert_shares match CPU on interleaved dense/MoE");
		std::printf("  %-44s n_moe=%u k=%u matched CPU\n",
		            "llama4 scope interleaved routing", cap_mtl.n_moe_layers,
		            cap_mtl.expert_k);
	}
}

void test_llama4_metal_formats_and_attn_paths()
{
	TempDir td("parity");
	const SynthLlama4 w(6300u, 4u);
	const fs::path gguf_path = td.path / "llama4_split.gguf";
	const fs::path hf_fused_dir = td.path / "llama4_hf_fused_vl";
	const fs::path hf_switch_dir = td.path / "llama4_hf_switch";
	CHECK(w.write_gguf(gguf_path), "write GGUF split");
	CHECK(w.write_hf_dir(hf_fused_dir, false, true), "write HF multimodal fused");
	CHECK(w.write_hf_dir(hf_switch_dir, true, false), "write HF switch_mlp");

	std::unique_ptr<ModelStore> s_gguf, s_hf, s_sw;
	ModelConfig c_gguf, c_hf, c_sw;
	open_llama4(gguf_path, s_gguf, c_gguf);
	open_llama4(hf_fused_dir, s_hf, c_hf);
	open_llama4(hf_switch_dir, s_sw, c_sw);

	/* 1. Auto path (FlashAttention prefill >= 16 + grouped MoE) across all 3 checkpoint layouts */
	{
		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 2u;
		sc.path = MatmulPath::Auto;
		expect_parity("llama4 gguf-split auto", *s_gguf, c_gguf, sc, 2e-3);
		expect_parity("llama4 hf-fused-vl auto", *s_hf, c_hf, sc, 2e-3);
		expect_parity("llama4 hf-switch auto", *s_sw, c_sw, sc, 2e-3);
	}

	/* 2. Scalar path (paged GQA + per-token MoE) + cross-format consistency + Scalar->Auto switch */
	{
		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 16u;
		sc.seq_len = 20u;
		sc.n_decode = 3u;
		sc.path = MatmulPath::Scalar;
		expect_parity("llama4 gguf-split scalar", *s_gguf, c_gguf, sc, 1e-3);
		expect_parity("llama4 hf-fused-vl scalar", *s_hf, c_hf, sc, 1e-3);
		expect_parity("llama4 hf-switch scalar", *s_sw, c_sw, sc, 1e-3);

		auto mg = create_metal_backend(nullptr);
		auto mh = create_metal_backend(nullptr);
		auto ms = create_metal_backend(nullptr);
		CHECK(mg && mh && ms, "create Metal backends for cross-format parity");
		std::vector<float> out_g, out_h, out_s;
		CHECK(run_scenario(*mg, *s_gguf, c_gguf, sc, out_g) &&
		              run_scenario(*mh, *s_hf, c_hf, sc, out_h) &&
		              run_scenario(*ms, *s_sw, c_sw, sc, out_s),
		      "run gguf/hf-fused/hf-switch on Metal");
		const double gh_diff = max_abs(out_g, out_h) / std::max(1.0, ref_peak(out_g));
		const double gs_diff = max_abs(out_g, out_s) / std::max(1.0, ref_peak(out_g));
		std::printf("  %-44s norm_diff=%.3e\n", "llama4 metal gguf vs hf-fused-vl",
		            gh_diff);
		std::printf("  %-44s norm_diff=%.3e\n", "llama4 metal gguf vs hf-switch", gs_diff);
		CHECK(gh_diff <= 1e-4, "Metal GGUF split matches Metal HF fused");
		CHECK(gs_diff <= 1e-4, "Metal GGUF split matches Metal HF switch_mlp");

		/* In-place Scalar -> Auto switch on BOTH split (GGUF) and fused (HF) loaded backends. */
		for (int kind = 0; kind < 2; kind++) {
			ComputeBackend *be = (kind == 0) ? mg.get() : mh.get();
			const ModelConfig &cfg = (kind == 0) ? c_gguf : c_hf;
			const std::vector<float> &ref = (kind == 0) ? out_g : out_h;
			CHECK(be->set_matmul_path(MatmulPath::Auto) == 0,
			      "switch loaded Metal backend from Scalar to Auto");
			be->reset_slot(0u);
			std::vector<float> out_sw;
			CHECK(run_loaded_scenario_body(*be, cfg, sc, out_sw),
			      "run loaded llama4 backend after Scalar->Auto switch");
			const double sw_diff = max_abs(ref, out_sw) / std::max(1.0, ref_peak(ref));
			std::printf("  %-44s norm_diff=%.3e\n",
			            kind == 0 ? "llama4 gguf Scalar->Auto switch"
			                      : "llama4 hf-fused Scalar->Auto switch",
			            sw_diff);
			CHECK(sw_diff <= 2e-3, "Metal Scalar->Auto switch matches Scalar output");
		}
	}

	/* 3. Split-K decode (seq_len = 560 >= 512) across chunked RoPE + full NoPE */
	{
		Scenario sc;
		sc.max_seq = 1024u;
		sc.prefill_chunk = 64u;
		sc.seq_len = 560u;
		sc.n_decode = 2u;
		sc.path = MatmulPath::Auto;
		expect_parity("llama4 gguf-split splitk seq560", *s_gguf, c_gguf, sc, 3e-3);
		expect_parity("llama4 hf-fused-vl splitk seq560", *s_hf, c_hf, sc, 3e-3);

		/* Larger chunk_size = 528 forces Split-K on chunked RoPE layers too, crossing chunk boundary 528. */
		ModelConfig c_chunk528 = c_gguf;
		c_chunk528.sliding_window = 528u;
		c_chunk528.layer_sliding_windows = {528u, 528u, 528u, 0u};
		expect_parity("llama4 chunk528 splitk seq560", *s_gguf, c_chunk528, sc, 3e-3);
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
		expect_parity("llama4 gguf-split batched2 decode", *s_gguf, c_gguf, sc, 3e-3);
		expect_parity("llama4 hf-fused-vl batched2 decode", *s_hf, c_hf, sc, 3e-3);
	}

	/* 5. All 7 KV cache dtypes */
	for (KvCacheType kt : kAllKvTypes) {
		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 2u;
		sc.kv_type = kt;
		sc.path = MatmulPath::Auto;
		expect_parity(
			("llama4 gguf-split kv" + std::to_string(static_cast<int>(kt))).c_str(),
			*s_gguf, c_gguf, sc, kv_tol(kt));
	}
}

void test_llama4_metal_dual_gpu_modes()
{
	TempDir td("dual_gpu");
	const SynthLlama4 w(6400u, 4u);
	const fs::path gguf_path = td.path / "llama4_split.gguf";
	const fs::path hf_fused_dir = td.path / "llama4_hf_fused_vl";
	CHECK(w.write_gguf(gguf_path), "write llama4 GGUF for DualGpuEngine");
	CHECK(w.write_hf_dir(hf_fused_dir, false, true), "write llama4 HF fused for DualGpuEngine");

	std::vector<int32_t> prompt(24u);
	for (size_t i = 0u; i < prompt.size(); i++)
		prompt[i] = static_cast<int32_t>(6u + (i * 5u + 1u) % (w.vocab - 6u));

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
			ls.split_layer = 2u;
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
			pa.split_layer = 2u;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(pa, &err) == 0 &&
			              eng.generate(prompt, 6u, st, nullptr, &err) == 0,
			      std::string(tag) + " PrefillAccel (Metal->Cpu): " + err);
			CHECK(st.generated_ids == ref.generated_ids,
			      std::string(tag) + " PrefillAccel matches SingleCpu");
		}

		/* RAM + .cpx SSD PrefixCache parity on SingleMetal (chunked RoPE + NoPE + interleaved MoE). */
		std::vector<int32_t> p2 = prompt;
		std::vector<int32_t> p3 = prompt;
		for (size_t i = 16u; i < p2.size(); i++) {
			p2[i] = static_cast<int32_t>(6u + (i * 7u + 3u) % (w.vocab - 6u));
			p3[i] = static_cast<int32_t>(6u + (i * 11u + 5u) % (w.vocab - 6u));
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

	check_modes("llama4-gguf-split", gguf_path);
	check_modes("llama4-hf-fused-vl", hf_fused_dir);
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_llama4_metal_feature_isolation_and_mistral3();
		test_llama4_metal_formats_and_attn_paths();
		test_llama4_metal_dual_gpu_modes();
	}
	std::printf("worst normalized diff: %.3e\n", g_worst);
	if (g_fails != 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_llama4_metal\n");
	return 0;
}
