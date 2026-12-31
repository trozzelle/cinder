/*
 * Cinder: tests/test_engine_ws1d_metal.mm
 *
 * Live Metal 3.1/4 vs CpuRefBackend parity tests for WS-1D:
 *   - MiniMax-M2 (ArchKind::MiniMaxM2): full-dim QK-norm, partial NeoX RoPE,
 *     noaux_tc sigmoid + e_score_correction_bias MoE routing (lazy pipeline
 *     compilation without MLA), GGUF + HF v5 mlp.experts.gate_up_proj,
 *     prefill + multi-step decode + batched decode, PrefixCache (RAM + .cpx SSD),
 *     and ExpertSplit (Metal + CPU).
 *   - Cohere Command-R / Command-R+ (ArchKind::Cohere): no-bias LayerNorm,
 *     per-head 2D-weight LayerNorm QK-norm, interleaved RoPE, parallel
 *     attention + SwiGLU FFN (no ffn_norm), logit_scale, tied embeddings,
 *     extract_last_hidden, and project_hidden_to_logits.
 *   - Cohere Command-A (cohere2): hybrid SWA + RoPE vs. full attention + NoPE
 *     across pos > sliding_window, and LayerSplit (Metal + CPU).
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
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
namespace fs = std::filesystem;

namespace
{

int g_fails = 0;

void check_impl(bool cond, const std::string &msg, const char *file, int line)
{
	if (!cond) {
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, msg.c_str());
		g_fails++;
	}
}

#define CHECK(cond, msg) check_impl((cond), (msg), __FILE__, __LINE__)

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		static uint64_t seq = 0u;
		path = fs::temp_directory_path() /
		       ("cinder_ws1d_metal_" + std::string(tag) + "_" + std::to_string(::getpid()) +
		        "_" + std::to_string(seq++));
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

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.12f)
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

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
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

bool write_text_file(const fs::path &p, const std::string &text)
{
	std::ofstream f(p, std::ios::binary);
	if (!f)
		return false;
	f.write(text.data(), static_cast<std::streamsize>(text.size()));
	return static_cast<bool>(f);
}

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
	void add_f32_tensor(const std::string &name, const std::vector<uint64_t> &dims,
	                    const std::vector<float> &vals)
	{
		Tensor t;
		t.name = name;
		t.dims = dims;
		t.ggml_type = 0u;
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

std::string make_basic_tokenizer_json(uint32_t vocab_size)
{
	JsonValue root = JsonValue::make_object();
	root["version"] = std::string("1.0");
	JsonValue model = JsonValue::make_object();
	model["type"] = std::string("BPE");
	JsonValue vocab = JsonValue::make_object();
	vocab["<bos>"] = 0;
	vocab["<eos>"] = 1;
	vocab["<unk>"] = 2;
	for (uint32_t i = 3u; i < vocab_size; i++)
		vocab["t" + std::to_string(i)] = static_cast<int64_t>(i);
	model["vocab"] = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	root["model"] = std::move(model);
	JsonValue added = JsonValue::make_array();
	for (int id = 0; id < 3; id++) {
		JsonValue tok = JsonValue::make_object();
		tok["id"] = id;
		tok["content"] = std::string(id == 0 ? "<bos>" : (id == 1 ? "<eos>" : "<unk>"));
		tok["special"] = true;
		added.push_back(std::move(tok));
	}
	root["added_tokens"] = std::move(added);
	return json_stringify(root);
}

/* -------------------------------------------------------------------------- */
/* Synthetic Model Builders                                                   */
/* -------------------------------------------------------------------------- */

struct MiniMaxLayer {
	std::vector<float> attn_norm, ffn_norm;
	std::vector<float> wq, wk, wv, wo, q_norm, k_norm;
	std::vector<float> gate_inp, exp_bias;
	std::vector<float> exp_gate, exp_up, exp_down;
};

struct MiniMaxWeights {
	uint32_t vocab = 48u, n_layers = 2u, d_model = 64u;
	uint32_t n_heads = 4u, n_kv_heads = 2u, head_dim = 16u, rotary_dim = 8u;
	uint32_t n_experts = 8u, top_k = 2u, d_ff_exp = 32u;
	float rms_eps = 1e-6f;
	float rope_theta = 5000000.0f;
	std::vector<float> tok_embd, output_norm, lm_head;
	std::vector<MiniMaxLayer> layers;
};

MiniMaxWeights make_minimax_weights(uint32_t seed)
{
	MiniMaxWeights m;
	m.tok_embd = det_weights(static_cast<size_t>(m.vocab) * m.d_model, seed + 1u, 0.2f);
	m.output_norm = det_pos_weights(m.d_model, seed + 2u);
	m.lm_head = det_weights(static_cast<size_t>(m.vocab) * m.d_model, seed + 3u, 0.15f);
	m.layers.resize(m.n_layers);

	const uint32_t q_dim = m.n_heads * m.head_dim;
	const uint32_t kv_dim = m.n_kv_heads * m.head_dim;
	for (uint32_t l = 0u; l < m.n_layers; l++) {
		auto &lw = m.layers[l];
		const uint32_t ls = seed + 100u * (l + 1u);
		lw.attn_norm = det_pos_weights(m.d_model, ls + 1u);
		lw.ffn_norm = det_pos_weights(m.d_model, ls + 2u);
		lw.wq = det_weights(static_cast<size_t>(q_dim) * m.d_model, ls + 3u, 0.10f);
		lw.wk = det_weights(static_cast<size_t>(kv_dim) * m.d_model, ls + 4u, 0.10f);
		lw.wv = det_weights(static_cast<size_t>(kv_dim) * m.d_model, ls + 5u, 0.10f);
		lw.wo = det_weights(static_cast<size_t>(m.d_model) * q_dim, ls + 6u, 0.10f);
		lw.q_norm = det_pos_weights(q_dim, ls + 7u);
		lw.k_norm = det_pos_weights(kv_dim, ls + 8u);
		lw.gate_inp =
			det_weights(static_cast<size_t>(m.n_experts) * m.d_model, ls + 9u, 0.25f);
		lw.exp_bias = det_weights(m.n_experts, ls + 10u, 0.15f);
		lw.exp_gate = det_weights(static_cast<size_t>(m.n_experts) * m.d_ff_exp * m.d_model,
		                          ls + 11u, 0.10f);
		lw.exp_up = det_weights(static_cast<size_t>(m.n_experts) * m.d_ff_exp * m.d_model,
		                        ls + 12u, 0.10f);
		lw.exp_down = det_weights(static_cast<size_t>(m.n_experts) * m.d_model * m.d_ff_exp,
		                          ls + 13u, 0.10f);
	}
	return m;
}

void write_minimax_gguf(const MiniMaxWeights &m, const fs::path &path)
{
	MiniGgufWriter g;
	g.add_string("general.architecture", "minimax-m2");
	g.add_string("general.name", "minimax-m2-metal-test");
	g.add_u32("minimax-m2.block_count", m.n_layers);
	g.add_u32("minimax-m2.embedding_length", m.d_model);
	g.add_u32("minimax-m2.feed_forward_length", m.d_ff_exp);
	g.add_u32("minimax-m2.context_length", 128u);
	g.add_u32("minimax-m2.attention.head_count", m.n_heads);
	g.add_u32("minimax-m2.attention.head_count_kv", m.n_kv_heads);
	g.add_u32("minimax-m2.attention.key_length", m.head_dim);
	g.add_u32("minimax-m2.attention.value_length", m.head_dim);
	g.add_u32("minimax-m2.rope.dimension_count", m.rotary_dim);
	g.add_f32("minimax-m2.rope.freq_base", m.rope_theta);
	g.add_f32("minimax-m2.attention.layer_norm_rms_epsilon", m.rms_eps);
	g.add_u32("minimax-m2.expert_count", m.n_experts);
	g.add_u32("minimax-m2.expert_used_count", m.top_k);
	g.add_u32("minimax-m2.expert_feed_forward_length", m.d_ff_exp);
	g.add_u32("minimax-m2.expert_gating_func", 2u);
	g.add_bool("minimax-m2.expert_weights_norm", true);
	g.add_f32("minimax-m2.expert_weights_scale", 1.0f);

	g.add_f32_tensor("token_embd.weight", {m.d_model, m.vocab}, m.tok_embd);
	g.add_f32_tensor("output_norm.weight", {m.d_model}, m.output_norm);
	g.add_f32_tensor("output.weight", {m.d_model, m.vocab}, m.lm_head);

	const uint32_t q_dim = m.n_heads * m.head_dim;
	const uint32_t kv_dim = m.n_kv_heads * m.head_dim;
	for (uint32_t l = 0u; l < m.n_layers; l++) {
		const auto &lw = m.layers[l];
		const std::string p = "blk." + std::to_string(l) + ".";
		g.add_f32_tensor(p + "attn_norm.weight", {m.d_model}, lw.attn_norm);
		g.add_f32_tensor(p + "ffn_norm.weight", {m.d_model}, lw.ffn_norm);
		g.add_f32_tensor(p + "attn_q.weight", {m.d_model, q_dim}, lw.wq);
		g.add_f32_tensor(p + "attn_k.weight", {m.d_model, kv_dim}, lw.wk);
		g.add_f32_tensor(p + "attn_v.weight", {m.d_model, kv_dim}, lw.wv);
		g.add_f32_tensor(p + "attn_output.weight", {q_dim, m.d_model}, lw.wo);
		g.add_f32_tensor(p + "attn_q_norm.weight", {q_dim}, lw.q_norm);
		g.add_f32_tensor(p + "attn_k_norm.weight", {kv_dim}, lw.k_norm);
		g.add_f32_tensor(p + "ffn_gate_inp.weight", {m.d_model, m.n_experts}, lw.gate_inp);
		g.add_f32_tensor(p + "exp_probs_b.bias", {m.n_experts}, lw.exp_bias);
		g.add_f32_tensor(p + "ffn_gate_exps.weight", {m.d_model, m.d_ff_exp, m.n_experts},
		                 lw.exp_gate);
		g.add_f32_tensor(p + "ffn_up_exps.weight", {m.d_model, m.d_ff_exp, m.n_experts},
		                 lw.exp_up);
		g.add_f32_tensor(p + "ffn_down_exps.weight", {m.d_ff_exp, m.d_model, m.n_experts},
		                 lw.exp_down);
	}
	CHECK(g.write(path), "write MiniMax-M2 GGUF");
}

void write_minimax_hf_v5(const MiniMaxWeights &m, const fs::path &dir)
{
	fs::create_directories(dir);
	MiniSafetensorsWriter sf;
	sf.add_f32("model.embed_tokens.weight", {m.vocab, m.d_model}, m.tok_embd);
	sf.add_f32("model.norm.weight", {m.d_model}, m.output_norm);
	sf.add_f32("lm_head.weight", {m.vocab, m.d_model}, m.lm_head);

	const uint32_t q_dim = m.n_heads * m.head_dim;
	const uint32_t kv_dim = m.n_kv_heads * m.head_dim;
	for (uint32_t l = 0u; l < m.n_layers; l++) {
		const auto &lw = m.layers[l];
		const std::string p = "model.layers." + std::to_string(l) + ".";
		sf.add_f32(p + "input_layernorm.weight", {m.d_model}, lw.attn_norm);
		sf.add_f32(p + "post_attention_layernorm.weight", {m.d_model}, lw.ffn_norm);
		sf.add_f32(p + "self_attn.q_proj.weight", {q_dim, m.d_model}, lw.wq);
		sf.add_f32(p + "self_attn.k_proj.weight", {kv_dim, m.d_model}, lw.wk);
		sf.add_f32(p + "self_attn.v_proj.weight", {kv_dim, m.d_model}, lw.wv);
		sf.add_f32(p + "self_attn.o_proj.weight", {m.d_model, q_dim}, lw.wo);
		sf.add_f32(p + "self_attn.q_norm.weight", {q_dim}, lw.q_norm);
		sf.add_f32(p + "self_attn.k_norm.weight", {kv_dim}, lw.k_norm);
		sf.add_f32(p + "mlp.gate.weight", {m.n_experts, m.d_model}, lw.gate_inp);
		sf.add_f32(p + "mlp.e_score_correction_bias", {m.n_experts}, lw.exp_bias);

		std::vector<float> gu(static_cast<size_t>(m.n_experts) * 2u * m.d_ff_exp *
		                      m.d_model);
		const size_t per_e = static_cast<size_t>(m.d_ff_exp) * m.d_model;
		for (uint32_t e = 0u; e < m.n_experts; e++) {
			float *dst = gu.data() + static_cast<size_t>(e) * 2u * per_e;
			std::memcpy(dst, lw.exp_gate.data() + e * per_e, per_e * sizeof(float));
			std::memcpy(dst + per_e, lw.exp_up.data() + e * per_e,
			            per_e * sizeof(float));
		}
		sf.add_f32(p + "mlp.experts.gate_up_proj",
		           {m.n_experts, 2u * m.d_ff_exp, m.d_model}, gu);
		sf.add_f32(p + "mlp.experts.down_proj", {m.n_experts, m.d_model, m.d_ff_exp},
		           lw.exp_down);
	}
	CHECK(sf.write(dir / "model.safetensors"), "write MiniMax-M2 safetensors");

	const char *cfg_json = R"({
		"model_type": "minimax_m2",
		"vocab_size": 48,
		"hidden_size": 64,
		"intermediate_size": 32,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 16,
		"rotary_dim": 8,
		"num_local_experts": 8,
		"num_experts_per_tok": 2,
		"max_position_embeddings": 128,
		"rms_norm_eps": 1e-6,
		"rope_theta": 5000000.0
	})";
	CHECK(write_text_file(dir / "config.json", cfg_json), "write MiniMax-M2 config.json");
	CHECK(write_text_file(dir / "tokenizer.json", make_basic_tokenizer_json(m.vocab)),
	      "write MiniMax-M2 tokenizer.json");
}

struct CohereLayer {
	std::vector<float> attn_norm, attn_norm_bias;
	std::vector<float> wq, wk, wv, wo, q_norm, k_norm;
	std::vector<float> ffn_gate, ffn_up, ffn_down;
};

struct CohereWeights {
	bool is_cohere2 = false;
	bool use_qk_norm = true;
	bool tied_embeddings = true;
	uint32_t vocab = 48u, n_layers = 2u, d_model = 64u, d_ff = 96u;
	uint32_t n_heads = 4u, n_kv_heads = 2u, head_dim = 16u;
	uint32_t sliding_window = 4u, swa_pattern = 4u;
	float rms_eps = 1e-5f;
	float rope_theta = 500000.0f;
	float logit_scale = 0.0625f;
	std::vector<float> tok_embd, output_norm, output_norm_bias, lm_head;
	std::vector<CohereLayer> layers;
};

CohereWeights make_cohere_weights(bool is_cohere2, uint32_t seed)
{
	CohereWeights m;
	m.is_cohere2 = is_cohere2;
	m.use_qk_norm = !is_cohere2;
	m.tied_embeddings = !is_cohere2;
	m.n_layers = is_cohere2 ? 4u : 2u;
	m.rope_theta = is_cohere2 ? 10000.0f : 500000.0f;
	m.tok_embd = det_weights(static_cast<size_t>(m.vocab) * m.d_model, seed + 1u, 0.2f);
	m.output_norm = det_pos_weights(m.d_model, seed + 2u);
	if (!m.tied_embeddings)
		m.lm_head = det_weights(static_cast<size_t>(m.vocab) * m.d_model, seed + 3u, 0.15f);
	m.layers.resize(m.n_layers);

	const uint32_t q_dim = m.n_heads * m.head_dim;
	const uint32_t kv_dim = m.n_kv_heads * m.head_dim;
	for (uint32_t l = 0u; l < m.n_layers; l++) {
		auto &lw = m.layers[l];
		const uint32_t ls = seed + 200u * (l + 1u);
		lw.attn_norm = det_pos_weights(m.d_model, ls + 1u);
		lw.wq = det_weights(static_cast<size_t>(q_dim) * m.d_model, ls + 2u, 0.09f);
		lw.wk = det_weights(static_cast<size_t>(kv_dim) * m.d_model, ls + 3u, 0.09f);
		lw.wv = det_weights(static_cast<size_t>(kv_dim) * m.d_model, ls + 4u, 0.09f);
		lw.wo = det_weights(static_cast<size_t>(m.d_model) * q_dim, ls + 5u, 0.09f);
		if (m.use_qk_norm) {
			lw.q_norm = det_pos_weights(q_dim, ls + 6u);
			lw.k_norm = det_pos_weights(kv_dim, ls + 7u);
		}
		lw.ffn_gate = det_weights(static_cast<size_t>(m.d_ff) * m.d_model, ls + 8u, 0.09f);
		lw.ffn_up = det_weights(static_cast<size_t>(m.d_ff) * m.d_model, ls + 9u, 0.09f);
		lw.ffn_down = det_weights(static_cast<size_t>(m.d_model) * m.d_ff, ls + 10u, 0.09f);
	}
	return m;
}

void write_cohere_gguf(const CohereWeights &m, const fs::path &path)
{
	MiniGgufWriter g;
	const std::string arch = m.is_cohere2 ? "cohere2" : "command-r";
	const std::string p = arch + ".";
	g.add_string("general.architecture", arch);
	g.add_string("general.name", arch + "-metal-test");
	g.add_u32(p + "block_count", m.n_layers);
	g.add_u32(p + "embedding_length", m.d_model);
	g.add_u32(p + "feed_forward_length", m.d_ff);
	g.add_u32(p + "context_length", 128u);
	g.add_u32(p + "attention.head_count", m.n_heads);
	g.add_u32(p + "attention.head_count_kv", m.n_kv_heads);
	g.add_u32(p + "attention.key_length", m.head_dim);
	g.add_u32(p + "attention.value_length", m.head_dim);
	g.add_u32(p + "rope.dimension_count", m.head_dim);
	g.add_f32(p + "rope.freq_base", m.rope_theta);
	g.add_f32(p + "attention.layer_norm_epsilon", m.rms_eps);
	g.add_f32(p + "logit_scale", m.logit_scale);
	if (m.is_cohere2) {
		g.add_u32(p + "attention.sliding_window", m.sliding_window);
		g.add_u32(p + "attention.sliding_window_pattern", m.swa_pattern);
	}

	g.add_f32_tensor("token_embd.weight", {m.d_model, m.vocab}, m.tok_embd);
	g.add_f32_tensor("output_norm.weight", {m.d_model}, m.output_norm);
	if (!m.output_norm_bias.empty())
		g.add_f32_tensor("output_norm.bias", {m.d_model}, m.output_norm_bias);
	if (!m.tied_embeddings)
		g.add_f32_tensor("output.weight", {m.d_model, m.vocab}, m.lm_head);

	const uint32_t q_dim = m.n_heads * m.head_dim;
	const uint32_t kv_dim = m.n_kv_heads * m.head_dim;
	for (uint32_t l = 0u; l < m.n_layers; l++) {
		const auto &lw = m.layers[l];
		const std::string bp = "blk." + std::to_string(l) + ".";
		g.add_f32_tensor(bp + "attn_norm.weight", {m.d_model}, lw.attn_norm);
		if (!lw.attn_norm_bias.empty())
			g.add_f32_tensor(bp + "attn_norm.bias", {m.d_model}, lw.attn_norm_bias);
		g.add_f32_tensor(bp + "attn_q.weight", {m.d_model, q_dim}, lw.wq);
		g.add_f32_tensor(bp + "attn_k.weight", {m.d_model, kv_dim}, lw.wk);
		g.add_f32_tensor(bp + "attn_v.weight", {m.d_model, kv_dim}, lw.wv);
		g.add_f32_tensor(bp + "attn_output.weight", {q_dim, m.d_model}, lw.wo);
		if (m.use_qk_norm) {
			g.add_f32_tensor(bp + "attn_q_norm.weight", {m.head_dim, m.n_heads},
			                 lw.q_norm);
			g.add_f32_tensor(bp + "attn_k_norm.weight", {m.head_dim, m.n_kv_heads},
			                 lw.k_norm);
		}
		g.add_f32_tensor(bp + "ffn_gate.weight", {m.d_model, m.d_ff}, lw.ffn_gate);
		g.add_f32_tensor(bp + "ffn_up.weight", {m.d_model, m.d_ff}, lw.ffn_up);
		g.add_f32_tensor(bp + "ffn_down.weight", {m.d_ff, m.d_model}, lw.ffn_down);
	}
	CHECK(g.write(path), "write Cohere GGUF");
}

void write_cohere_hf(const CohereWeights &m, const fs::path &dir)
{
	fs::create_directories(dir);
	MiniSafetensorsWriter sf;
	sf.add_f32("model.embed_tokens.weight", {m.vocab, m.d_model}, m.tok_embd);
	sf.add_f32("model.norm.weight", {m.d_model}, m.output_norm);
	if (!m.tied_embeddings)
		sf.add_f32("lm_head.weight", {m.vocab, m.d_model}, m.lm_head);

	const uint32_t q_dim = m.n_heads * m.head_dim;
	const uint32_t kv_dim = m.n_kv_heads * m.head_dim;
	for (uint32_t l = 0u; l < m.n_layers; l++) {
		const auto &lw = m.layers[l];
		const std::string p = "model.layers." + std::to_string(l) + ".";
		sf.add_f32(p + "input_layernorm.weight", {m.d_model}, lw.attn_norm);
		sf.add_f32(p + "self_attn.q_proj.weight", {q_dim, m.d_model}, lw.wq);
		sf.add_f32(p + "self_attn.k_proj.weight", {kv_dim, m.d_model}, lw.wk);
		sf.add_f32(p + "self_attn.v_proj.weight", {kv_dim, m.d_model}, lw.wv);
		sf.add_f32(p + "self_attn.o_proj.weight", {m.d_model, q_dim}, lw.wo);
		if (m.use_qk_norm) {
			sf.add_f32(p + "self_attn.q_norm.weight", {m.n_heads, m.head_dim},
			           lw.q_norm);
			sf.add_f32(p + "self_attn.k_norm.weight", {m.n_kv_heads, m.head_dim},
			           lw.k_norm);
		}
		sf.add_f32(p + "mlp.gate_proj.weight", {m.d_ff, m.d_model}, lw.ffn_gate);
		sf.add_f32(p + "mlp.up_proj.weight", {m.d_ff, m.d_model}, lw.ffn_up);
		sf.add_f32(p + "mlp.down_proj.weight", {m.d_model, m.d_ff}, lw.ffn_down);
	}
	CHECK(sf.write(dir / "model.safetensors"), "write Cohere safetensors");

	const std::string cfg_json = m.is_cohere2 ? R"({
		"model_type": "cohere2",
		"vocab_size": 48,
		"hidden_size": 64,
		"intermediate_size": 96,
		"num_hidden_layers": 4,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 16,
		"max_position_embeddings": 128,
		"layer_norm_eps": 1e-5,
		"rope_theta": 10000.0,
		"logit_scale": 0.0625,
		"tie_word_embeddings": false,
		"sliding_window": 4,
		"layer_types": ["sliding_attention", "sliding_attention",
		                "sliding_attention", "full_attention"]
	})"
	                                          : R"({
		"model_type": "cohere",
		"vocab_size": 48,
		"hidden_size": 64,
		"intermediate_size": 96,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 16,
		"max_position_embeddings": 128,
		"layer_norm_eps": 1e-5,
		"rope_theta": 500000.0,
		"logit_scale": 0.0625,
		"use_qk_norm": true,
		"tie_word_embeddings": true
	})";
	CHECK(write_text_file(dir / "config.json", cfg_json), "write Cohere config.json");
	CHECK(write_text_file(dir / "tokenizer.json", make_basic_tokenizer_json(m.vocab)),
	      "write Cohere tokenizer.json");
}

/* -------------------------------------------------------------------------- */
/* Parity Harness                                                             */
/* -------------------------------------------------------------------------- */

void open_store_and_cfg(const fs::path &path, std::unique_ptr<ModelStore> &store, ModelConfig &cfg)
{
	std::string err;
	CHECK(open_model_store(path.string(), store, &err) == 0 && store,
	      "open_model_store " + path.string() + ": " + err);
	if (!store)
		return;
	CHECK(store->parse_model_config(cfg, &err) == 0,
	      "parse_model_config " + path.string() + ": " + err);
}

bool run_backend_parity_step(ComputeBackend &be, const ModelStore &store, const ModelConfig &cfg,
                             MatmulPath path, const std::vector<int32_t> &prompt,
                             uint32_t prefill_chunk, uint32_t n_decode, bool batched_tail,
                             std::vector<float> &out)
{
	out.clear();
	if (be.load_model(store, cfg, 0u, cfg.n_layers, true, true) != 0)
		return false;
	if (be.kind() == BackendKind::Metal && be.set_matmul_path(path) != 0)
		return false;
	KvPoolConfig kv{};
	kv.max_seq_len = 128u;
	kv.max_slots = batched_tail ? 2u : 1u;
	kv.kv_type_k = KvCacheType::F16;
	kv.kv_type_v = KvCacheType::F16;
	kv.prefill_chunk = prefill_chunk;
	if (be.alloc_state_paged(kv) != 0)
		return false;

	const uint32_t V = cfg.vocab_size;
	std::vector<float> row(V);

	/* Slot 0 prefill (chunked) */
	uint32_t pos = 0u;
	uint32_t last_n = 1u;
	while (pos < prompt.size()) {
		const uint32_t n = std::min<uint32_t>(prefill_chunk,
		                                      static_cast<uint32_t>(prompt.size()) - pos);
		for (uint32_t t = 0u; t < n; t++) {
			BatchItem bi{0u, pos + t};
			if (be.reserve_batch_kv_blocks(&bi, 1u) != 0)
				return false;
		}
		if (be.embed_tokens(prompt.data() + pos, n) != 0 ||
		    be.run_layer_range_slot(0u, cfg.n_layers, 0u, pos, n) != 0)
			return false;
		pos += n;
		last_n = n;
	}
	if (be.final_norm_and_lm_head(last_n, true, row.data()) != 0)
		return false;
	out.insert(out.end(), row.begin(), row.end());

	/* Slot 0 multi-step decode */
	for (uint32_t s = 0u; s < n_decode; s++) {
		const int32_t tok = static_cast<int32_t>(3u + (s * 7u + 11u) % (V - 3u));
		const uint32_t cur_pos = static_cast<uint32_t>(prompt.size()) + s;
		BatchItem bi{0u, cur_pos};
		if (be.reserve_batch_kv_blocks(&bi, 1u) != 0 || be.embed_tokens(&tok, 1u) != 0 ||
		    be.run_layer_range_slot(0u, cfg.n_layers, 0u, cur_pos, 1u) != 0 ||
		    be.final_norm_and_lm_head(1u, true, row.data()) != 0)
			return false;
		out.insert(out.end(), row.begin(), row.end());
	}

	/* Optional 2-slot batched decode */
	if (batched_tail) {
		const std::vector<int32_t> p_s1 = {4, 9, 14, 19};
		uint32_t s1_pos = 0u;
		for (uint32_t t = 0u; t < p_s1.size(); t++) {
			BatchItem bi{1u, s1_pos + t};
			if (be.reserve_batch_kv_blocks(&bi, 1u) != 0)
				return false;
		}
		if (be.embed_tokens(p_s1.data(), static_cast<uint32_t>(p_s1.size())) != 0 ||
		    be.run_layer_range_slot(0u, cfg.n_layers, 1u, 0u,
		                            static_cast<uint32_t>(p_s1.size())) != 0)
			return false;

		const BatchItem items[2] = {
			BatchItem{0u, static_cast<uint32_t>(prompt.size()) + n_decode},
			BatchItem{1u, static_cast<uint32_t>(p_s1.size())},
		};
		const int32_t toks[2] = {17, 23};
		std::vector<float> bl(2u * V);
		if (be.reserve_batch_kv_blocks(items, 2u) != 0 || be.embed_tokens(toks, 2u) != 0 ||
		    be.run_layer_range_batched(0u, cfg.n_layers, items, 2u) != 0 ||
		    be.final_norm_and_lm_head(2u, false, bl.data()) != 0)
			return false;
		out.insert(out.end(), bl.begin(), bl.end());
	}

	return true;
}

void expect_cpu_vs_metal(const std::string &label, const ModelStore &store, const ModelConfig &cfg,
                         MatmulPath path, const std::vector<int32_t> &prompt,
                         uint32_t prefill_chunk, uint32_t n_decode, bool batched_tail,
                         double tol = 1e-3)
{
	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl, label + ": create backends");
	if (!cpu || !mtl)
		return;

	std::vector<float> out_cpu, out_mtl;
	CHECK(run_backend_parity_step(*cpu, store, cfg, path, prompt, prefill_chunk, n_decode,
	                              batched_tail, out_cpu),
	      label + ": run CPU");
	CHECK(run_backend_parity_step(*mtl, store, cfg, path, prompt, prefill_chunk, n_decode,
	                              batched_tail, out_mtl),
	      label + ": run Metal");
	const double diff = max_abs_diff(out_cpu, out_mtl);
	std::printf("  %-52s max_abs_err=%.3e\n", label.c_str(), diff);
	CHECK(diff < tol, label + ": max_abs_err=" + std::to_string(diff));
}

/* -------------------------------------------------------------------------- */
/* Test 1: MiniMax-M2 on Metal                                                */
/* -------------------------------------------------------------------------- */

void test_minimax_m2_metal()
{
	TempDir dir("minimax");
	const MiniMaxWeights mw = make_minimax_weights(101u);
	const fs::path gguf_path = dir.path / "minimax_m2.gguf";
	const fs::path hf_dir = dir.path / "minimax_m2_hf";
	write_minimax_gguf(mw, gguf_path);
	write_minimax_hf_v5(mw, hf_dir);

	std::unique_ptr<ModelStore> gs, hs;
	ModelConfig gcfg{}, hcfg{};
	open_store_and_cfg(gguf_path, gs, gcfg);
	open_store_and_cfg(hf_dir, hs, hcfg);
	if (!gs || !hs)
		return;

	const std::vector<int32_t> prompt = {3, 7, 11, 15, 19, 23, 27, 31};
	expect_cpu_vs_metal("MiniMax-M2 GGUF Metal Auto (prefill+decode+batch)", *gs, gcfg,
	                    MatmulPath::Auto, prompt, 4u, 3u, true);
	expect_cpu_vs_metal("MiniMax-M2 GGUF Metal Scalar (prefill+decode)", *gs, gcfg,
	                    MatmulPath::Scalar, prompt, 4u, 3u, false);
	expect_cpu_vs_metal("MiniMax-M2 HF v5 Metal Auto (prefill+decode+batch)", *hs, hcfg,
	                    MatmulPath::Auto, prompt, 4u, 3u, true);

	/* DualGpuEngine: SingleMetal, PrefixCache (RAM + .cpx SSD), ExpertSplit (Metal + Cpu) */
	std::vector<int32_t> p1(24u), p2(24u), p3(24u);
	for (size_t i = 0u; i < 24u; i++)
		p1[i] = static_cast<int32_t>(3u + (i * 5u + 1u) % (mw.vocab - 3u));
	p2 = p1;
	p3 = p1;
	for (size_t i = 16u; i < 24u; i++) {
		p2[i] = static_cast<int32_t>(3u + (i * 7u + 3u) % (mw.vocab - 3u));
		p3[i] = static_cast<int32_t>(3u + (i * 11u + 2u) % (mw.vocab - 3u));
	}

	EngineOptions base{};
	base.model_path = hf_dir.string();
	base.mode = ExecMode::SingleCpu;
	base.context_len = 128u;
	base.prefill_chunk = 16u;
	base.prefix_cache_slots = 0u;
	base.temperature = 0.0f;

	std::string err;
	RunStats ref_p1, ref_p2, ref_p3;
	{
		DualGpuEngine eng;
		CHECK(eng.init(base, &err) == 0 &&
		              eng.generate(p1, 4u, ref_p1, nullptr, &err) == 0 &&
		              eng.generate(p2, 4u, ref_p2, nullptr, &err) == 0 &&
		              eng.generate(p3, 4u, ref_p3, nullptr, &err) == 0,
		      "MiniMax-M2 SingleCpu baseline: " + err);
	}
	{
		EngineOptions sm = base;
		sm.mode = ExecMode::SingleMetal;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(sm, &err) == 0 && eng.generate(p1, 4u, st, nullptr, &err) == 0,
		      "MiniMax-M2 SingleMetal: " + err);
		CHECK(st.generated_ids == ref_p1.generated_ids,
		      "MiniMax-M2 SingleMetal matches SingleCpu");
	}
	{
		EngineOptions es = base;
		es.mode = ExecMode::ExpertSplit;
		es.first_gpu = GpuChoice::Metal;
		es.second_gpu = GpuChoice::Cpu;
		es.expert_ratio = 0.5f;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(es, &err) == 0 && eng.generate(p1, 4u, st, nullptr, &err) == 0,
		      "MiniMax-M2 ExpertSplit (Metal+Cpu): " + err);
		CHECK(st.generated_ids == ref_p1.generated_ids,
		      "MiniMax-M2 ExpertSplit (Metal+Cpu) matches SingleCpu");
	}
	{
		const fs::path cache_dir = dir.path / "cpx_metal";
		EngineOptions cached = base;
		cached.mode = ExecMode::SingleMetal;
		cached.prefix_cache_slots = 4u;
		cached.prefix_cache_disk_mb = 32u;
		cached.prefix_cache_dir = cache_dir.string();
		{
			DualGpuEngine eng1;
			CHECK(eng1.init(cached, &err) == 0,
			      "MiniMax-M2 Metal PrefixCache init: " + err);
			GenerateRequest req1{};
			req1.prompt_ids = p1;
			req1.max_tokens = 2u;
			req1.prefix_checkpoint_pos = 16u;
			RunStats st1, st_ram;
			CHECK(eng1.generate(req1, st1, nullptr, &err) == 0,
			      "MiniMax-M2 Metal cold p1");
			CHECK(eng1.generate(p2, 4u, st_ram, nullptr, &err) == 0,
			      "MiniMax-M2 Metal RAM hit p2");
			CHECK(st_ram.prefix_cache_hit && st_ram.cached_prompt_tokens == 16u,
			      "MiniMax-M2 Metal RAM prefix cache hit 16 tokens");
			CHECK(st_ram.generated_ids == ref_p2.generated_ids,
			      "MiniMax-M2 Metal RAM prefix cache matches SingleCpu");
		}
		{
			DualGpuEngine eng2;
			CHECK(eng2.init(cached, &err) == 0,
			      "MiniMax-M2 Metal SSD PrefixCache init: " + err);
			RunStats st_ssd;
			CHECK(eng2.generate(p3, 4u, st_ssd, nullptr, &err) == 0,
			      "MiniMax-M2 Metal SSD hit p3");
			CHECK(st_ssd.prefix_cache_hit && st_ssd.cached_prompt_tokens == 16u,
			      "MiniMax-M2 Metal .cpx SSD prefix cache hit 16 tokens");
			CHECK(st_ssd.generated_ids == ref_p3.generated_ids,
			      "MiniMax-M2 Metal .cpx SSD prefix cache matches SingleCpu");
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Test 2: Cohere Command-R (2D QK-LN, parallel, logit_scale, tied)           */
/* -------------------------------------------------------------------------- */

void test_cohere_command_r_metal()
{
	TempDir dir("command_r");
	const CohereWeights cw = make_cohere_weights(/*is_cohere2=*/false, 202u);
	const fs::path gguf_path = dir.path / "command_r.gguf";
	const fs::path hf_dir = dir.path / "command_r_hf";
	write_cohere_gguf(cw, gguf_path);
	write_cohere_hf(cw, hf_dir);

	std::unique_ptr<ModelStore> gs, hs;
	ModelConfig gcfg{}, hcfg{};
	open_store_and_cfg(gguf_path, gs, gcfg);
	open_store_and_cfg(hf_dir, hs, hcfg);
	if (!gs || !hs)
		return;

	const std::vector<int32_t> prompt = {4, 9, 13, 18, 22, 27};
	expect_cpu_vs_metal("Command-R GGUF Metal Auto (2D QK-LN+parallel+scale)", *gs, gcfg,
	                    MatmulPath::Auto, prompt, 3u, 3u, true);
	expect_cpu_vs_metal("Command-R GGUF Metal Scalar (2D QK-LN+parallel+scale)", *gs, gcfg,
	                    MatmulPath::Scalar, prompt, 3u, 3u, false);
	expect_cpu_vs_metal("Command-R HF Metal Auto (2D QK-LN+parallel+scale)", *hs, hcfg,
	                    MatmulPath::Auto, prompt, 3u, 3u, true);

	/* Direct extract_last_hidden() + project_hidden_to_logits() parity (use_layer_norm + logit_scale) */
	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl, "Command-R create backends for extract/project");
	if (!cpu || !mtl)
		return;
	CHECK(cpu->load_model(*hs, hcfg, 0u, hcfg.n_layers, true, true) == 0, "Command-R cpu load");
	CHECK(mtl->load_model(*hs, hcfg, 0u, hcfg.n_layers, true, true) == 0, "Command-R mtl load");

	KvPoolConfig kv{};
	kv.max_seq_len = 64u;
	kv.max_slots = 1u;
	kv.kv_type_k = KvCacheType::F16;
	kv.kv_type_v = KvCacheType::F16;
	kv.prefill_chunk = 8u;
	CHECK(cpu->alloc_state_paged(kv) == 0 && mtl->alloc_state_paged(kv) == 0,
	      "Command-R alloc_state_paged");

	const uint32_t n_tok = static_cast<uint32_t>(prompt.size());
	BatchItem bi{0u, n_tok - 1u};
	CHECK(cpu->reserve_batch_kv_blocks(&bi, 1u) == 0 &&
	              mtl->reserve_batch_kv_blocks(&bi, 1u) == 0,
	      "Command-R reserve kv");
	CHECK(cpu->embed_tokens(prompt.data(), n_tok) == 0 &&
	              mtl->embed_tokens(prompt.data(), n_tok) == 0,
	      "Command-R embed");
	CHECK(cpu->run_layer_range_slot(0u, hcfg.n_layers, 0u, 0u, n_tok) == 0 &&
	              mtl->run_layer_range_slot(0u, hcfg.n_layers, 0u, 0u, n_tok) == 0,
	      "Command-R layers");

	std::vector<float> cpu_h(static_cast<size_t>(n_tok) * hcfg.d_model);
	std::vector<float> mtl_h(static_cast<size_t>(n_tok) * hcfg.d_model);
	CHECK(cpu->extract_last_hidden(n_tok, cpu_h.data()) == 0 &&
	              mtl->extract_last_hidden(n_tok, mtl_h.data()) == 0,
	      "Command-R extract_last_hidden");
	const double h_diff = max_abs_diff(cpu_h, mtl_h);
	std::printf("  %-52s max_abs_err=%.3e\n", "Command-R extract_last_hidden (LayerNorm)",
	            h_diff);
	CHECK(h_diff < 1e-3, "Command-R extract_last_hidden parity");

	const std::vector<float> probe_h =
		det_weights(static_cast<size_t>(3u) * hcfg.d_model, 777u, 0.5f);
	std::vector<float> cpu_proj(3u * hcfg.vocab_size);
	std::vector<float> mtl_proj(3u * hcfg.vocab_size);
	auto *cpu_scope = cpu->scope_capability();
	auto *mtl_scope = mtl->scope_capability();
	CHECK(cpu_scope != nullptr && mtl_scope != nullptr &&
	              cpu_scope->project_hidden_to_logits(probe_h.data(), 3u, cpu_proj.data()) ==
	                      0 &&
	              mtl_scope->project_hidden_to_logits(probe_h.data(), 3u, mtl_proj.data()) == 0,
	      "Command-R project_hidden_to_logits");
	const double p_diff = max_abs_diff(cpu_proj, mtl_proj);
	std::printf("  %-52s max_abs_err=%.3e\n", "Command-R project_hidden_to_logits (LN+scale)",
	            p_diff);
	CHECK(p_diff < 1e-3, "Command-R project_hidden_to_logits parity");

	/* Biased causal LayerNorm decoder parity (non-zero attn_norm.bias + output_norm.bias) */
	{
		CohereWeights biased = cw;
		biased.output_norm_bias = det_weights(biased.d_model, 901u, 0.25f);
		for (uint32_t l = 0u; l < biased.n_layers; l++)
			biased.layers[l].attn_norm_bias =
				det_weights(biased.d_model, 910u + l, 0.25f);
		const fs::path biased_path = dir.path / "command_r_biased.gguf";
		write_cohere_gguf(biased, biased_path);

		std::unique_ptr<ModelStore> bs;
		ModelConfig bcfg{};
		open_store_and_cfg(biased_path, bs, bcfg);
		if (bs) {
			CHECK(bcfg.use_layer_norm && !bcfg.is_bidirectional(),
			      "Command-R biased LayerNorm causal decoder config");
			expect_cpu_vs_metal("Command-R GGUF Metal Auto (biased LayerNorm)", *bs,
			                    bcfg, MatmulPath::Auto, prompt, 3u, 3u, true);
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Test 3: Cohere Command-A (cohere2 SWA + NoPE + LayerSplit)                 */
/* -------------------------------------------------------------------------- */

void test_cohere_command_a_metal()
{
	TempDir dir("command_a");
	const CohereWeights cw = make_cohere_weights(/*is_cohere2=*/true, 303u);
	const fs::path gguf_path = dir.path / "cohere2.gguf";
	const fs::path hf_dir = dir.path / "cohere2_hf";
	write_cohere_gguf(cw, gguf_path);
	write_cohere_hf(cw, hf_dir);

	std::unique_ptr<ModelStore> gs, hs;
	ModelConfig gcfg{}, hcfg{};
	open_store_and_cfg(gguf_path, gs, gcfg);
	open_store_and_cfg(hf_dir, hs, hcfg);
	if (!gs || !hs)
		return;

	/* 6 prefill tokens + 4 decode tokens -> pos reaches 9 > sliding_window (4) */
	const std::vector<int32_t> prompt = {5, 10, 15, 20, 25, 30};
	expect_cpu_vs_metal("Command-A GGUF Metal Auto (SWA+NoPE pos>window)", *gs, gcfg,
	                    MatmulPath::Auto, prompt, 3u, 4u, true);
	expect_cpu_vs_metal("Command-A HF Metal Auto (SWA+NoPE pos>window)", *hs, hcfg,
	                    MatmulPath::Auto, prompt, 3u, 4u, true);

	/* DualGpuEngine: SingleCpu vs SingleMetal vs LayerSplit (Metal+Cpu) vs PrefillDecode */
	const std::vector<int32_t> gen_prompt = {5, 10, 15, 20, 25, 30, 35, 40, 12, 18};
	EngineOptions base{};
	base.model_path = hf_dir.string();
	base.mode = ExecMode::SingleCpu;
	base.context_len = 128u;
	base.prefill_chunk = 8u;
	base.prefix_cache_slots = 0u;
	base.temperature = 0.0f;

	std::string err;
	RunStats ref_st;
	{
		DualGpuEngine eng;
		CHECK(eng.init(base, &err) == 0 &&
		              eng.generate(gen_prompt, 4u, ref_st, nullptr, &err) == 0,
		      "Command-A SingleCpu: " + err);
	}
	{
		EngineOptions sm = base;
		sm.mode = ExecMode::SingleMetal;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(sm, &err) == 0 &&
		              eng.generate(gen_prompt, 4u, st, nullptr, &err) == 0,
		      "Command-A SingleMetal: " + err);
		CHECK(st.generated_ids == ref_st.generated_ids,
		      "Command-A SingleMetal matches SingleCpu");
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
		              eng.generate(gen_prompt, 4u, st, nullptr, &err) == 0,
		      "Command-A LayerSplit (Metal+Cpu, split=2): " + err);
		CHECK(st.generated_ids == ref_st.generated_ids,
		      "Command-A LayerSplit (Metal+Cpu) matches SingleCpu");
	}
	for (int dir_i = 0; dir_i < 2; dir_i++) {
		EngineOptions pd = base;
		pd.mode = ExecMode::PrefillDecode;
		pd.prefill_gpu = (dir_i == 0) ? GpuChoice::Metal : GpuChoice::Cpu;
		pd.decode_gpu = (dir_i == 0) ? GpuChoice::Cpu : GpuChoice::Metal;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pd, &err) == 0 &&
		              eng.generate(gen_prompt, 4u, st, nullptr, &err) == 0,
		      "Command-A PrefillDecode: " + err);
		CHECK(st.generated_ids == ref_st.generated_ids,
		      "Command-A PrefillDecode matches SingleCpu");
	}
}

} /* anonymous namespace */

int main()
{
	@autoreleasepool {
		test_minimax_m2_metal();
		test_cohere_command_r_metal();
		test_cohere_command_a_metal();
	}
	if (g_fails > 0) {
		std::fprintf(stderr, "test_engine_ws1d_metal: %d FAILURE(S)\n", g_fails);
		return 1;
	}
	std::printf("test_engine_ws1d_metal: ALL PASS\n");
	return 0;
}
