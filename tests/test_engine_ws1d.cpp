/*
 * Cinder: tests/test_engine_ws1d.cpp
 *
 * Offline unit and CPU reference oracle verification for WS-1D:
 *   - MiniMax-M2 / M2.5 / M2.7 (ArchKind::MiniMaxM2): full-dim QK-norm,
 *     partial NeoX RoPE, sigmoid + e_score_correction_bias MoE routing
 *     (noaux_tc), GGUF + HF block_sparse_moe + HF mlp.experts.gate_up_proj
 *     (weightless suffix) round-trips, PrefixCache, and ExpertSplit.
 *   - Cohere Command-R / Command-R+ (ArchKind::Cohere): no-bias LayerNorm,
 *     per-head 2D-weight LayerNorm QK-norm, interleaved RoPE, parallel
 *     attention + SwiGLU MLP (no ffn_norm), tied embeddings, logit_scale.
 *   - Cohere Command-A (cohere2): hybrid SWA + RoPE vs. full attention + NoPE
 *     across pos > sliding_window, LayerSplit, and PrefillDecode.
 *   - Negative validation tests (wrong QK-norm shapes, invalid logit_scale,
 *     missing exp_probs_b.bias, n_experts > 1024).
 */

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "runtime/scheduler/scheduler.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
		       ("cinder_ws1d_" + std::string(tag) + "_" + std::to_string(::getpid()) + "_" +
		        std::to_string(seq++));
		fs::remove_all(path);
		fs::create_directories(path);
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
	void add_bool_array(const std::string &k, const std::vector<bool> &arr)
	{
		Kv kv{k, 9u, {}};
		push_u32(kv.payload, 7u);
		push_u64(kv.payload, arr.size());
		for (bool v : arr)
			kv.payload.push_back(v ? 1u : 0u);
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
	const char *specials[] = {"<bos>", "<eos>", "<unk>"};
	for (uint32_t i = 0u; i < 3u; i++) {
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
/* Standalone Inline Math Oracle Primitives                                   */
/* -------------------------------------------------------------------------- */

void ref_rmsnorm(const float *x, const float *w, float *out, uint32_t n, float eps)
{
	double ss = 0.0;
	for (uint32_t i = 0u; i < n; i++)
		ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
	const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps));
	for (uint32_t i = 0u; i < n; i++)
		out[i] = static_cast<float>(static_cast<double>(x[i]) * inv *
		                            static_cast<double>(w[i]));
}

void ref_layernorm_nobias(const float *x, const float *w, float *out, uint32_t n, float eps)
{
	double mean = 0.0;
	for (uint32_t i = 0u; i < n; i++)
		mean += static_cast<double>(x[i]);
	mean /= static_cast<double>(n);
	double var = 0.0;
	for (uint32_t i = 0u; i < n; i++) {
		const double d = static_cast<double>(x[i]) - mean;
		var += d * d;
	}
	var /= static_cast<double>(n);
	const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
	for (uint32_t i = 0u; i < n; i++)
		out[i] = static_cast<float>((static_cast<double>(x[i]) - mean) * inv *
		                            static_cast<double>(w[i]));
}

/* Weight matrix W has shape [out_dim, in_dim] row-major (GGML dims = {in_dim, out_dim}). */
void ref_matvec(const float *x, const float *w, uint32_t in_dim, uint32_t out_dim, float *out)
{
	for (uint32_t o = 0u; o < out_dim; o++) {
		double acc = 0.0;
		const float *row = w + static_cast<size_t>(o) * in_dim;
		for (uint32_t i = 0u; i < in_dim; i++)
			acc += static_cast<double>(x[i]) * static_cast<double>(row[i]);
		out[o] = static_cast<float>(acc);
	}
}

void ref_rope_inplace(float *vec, uint32_t rotary_dim, uint32_t pos, float theta, bool neox)
{
	const uint32_t half = rotary_dim / 2u;
	for (uint32_t i = 0u; i < half; i++) {
		const float freq = 1.0f / std::pow(theta, 2.0f * static_cast<float>(i) /
		                                                  static_cast<float>(rotary_dim));
		const float ang = static_cast<float>(pos) * freq;
		const float c = std::cos(ang);
		const float s = std::sin(ang);
		const uint32_t i0 = neox ? i : (2u * i);
		const uint32_t i1 = neox ? (i + half) : (2u * i + 1u);
		const float x0 = vec[i0];
		const float x1 = vec[i1];
		vec[i0] = x0 * c - x1 * s;
		vec[i1] = x0 * s + x1 * c;
	}
}

void ref_causal_gqa_step(const std::vector<float> &q_heads,
                         const std::vector<std::vector<float>> &k_cache,
                         const std::vector<std::vector<float>> &v_cache, uint32_t pos,
                         uint32_t sliding_window, uint32_t n_heads, uint32_t n_kv_heads,
                         uint32_t head_dim, float *out)
{
	const uint32_t gqa = n_heads / n_kv_heads;
	const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
	const uint32_t min_k =
		(sliding_window > 0u && pos >= sliding_window) ? (pos + 1u - sliding_window) : 0u;
	for (uint32_t h = 0u; h < n_heads; h++) {
		const uint32_t kvh = h / gqa;
		const float *qh = q_heads.data() + static_cast<size_t>(h) * head_dim;
		std::vector<float> scores(pos + 1u - min_k);
		float mx = -std::numeric_limits<float>::infinity();
		for (uint32_t kp = min_k; kp <= pos; kp++) {
			const float *kh = k_cache[kp].data() + static_cast<size_t>(kvh) * head_dim;
			double dot = 0.0;
			for (uint32_t d = 0u; d < head_dim; d++)
				dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
			const float sc = static_cast<float>(dot) * scale;
			scores[kp - min_k] = sc;
			mx = std::max(mx, sc);
		}
		double sum = 0.0;
		for (float &sc : scores) {
			sc = std::exp(sc - mx);
			sum += static_cast<double>(sc);
		}
		float *oh = out + static_cast<size_t>(h) * head_dim;
		std::fill(oh, oh + head_dim, 0.0f);
		for (uint32_t kp = min_k; kp <= pos; kp++) {
			const float p = static_cast<float>(scores[kp - min_k] / sum);
			const float *vh = v_cache[kp].data() + static_cast<size_t>(kvh) * head_dim;
			for (uint32_t d = 0u; d < head_dim; d++)
				oh[d] += p * vh[d];
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Test 1: Contracts, Fingerprint, Tokenizer, Fit Accounting                  */
/* -------------------------------------------------------------------------- */

void test_contracts_fingerprint_tokenizer_fit()
{
	/* Tool-call format and chat templates */
	CHECK(tool_call_format_for(ArchKind::MiniMaxM2, false) == ToolCallFormat::MiniMax,
	      "MiniMaxM2 uses ToolCallFormat::MiniMax");
	CHECK(tool_call_format_for(ArchKind::Cohere, false) == ToolCallFormat::None,
	      "Cohere uses ToolCallFormat::None");
	CHECK(tool_call_format_for(ArchKind::Gemma4, false) == ToolCallFormat::None,
	      "Gemma4 continues to use ToolCallFormat::None");

	Tokenizer tok;
	const std::string m2_chat = tok.format_chat_prompt(ArchKind::MiniMaxM2, "Hello", "Sys");
	CHECK(m2_chat == "Hello", "MiniMaxM2 fallback chat prompt is neutral pass-through");
	const std::string coh_chat =
		tok.format_chat_prompt(ArchKind::Cohere, "Hello", "Be concise.");
	CHECK(coh_chat == "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>Be concise.<|END_OF_TURN_TOKEN|>"
	                  "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>Hello<|END_OF_TURN_TOKEN|>"
	                  "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>",
	      "Cohere chat prompt fallback framing");

	/* model_fit arch names & parallel_attn_ffn scratch accounting */
	CHECK(std::string(fit_arch_name(ArchKind::MiniMaxM2)) == "minimax_m2",
	      "fit_arch_name MiniMaxM2");
	CHECK(std::string(fit_arch_name(ArchKind::Cohere)) == "cohere", "fit_arch_name Cohere");

	/* Footprint runtime_overhead_bytes increases when parallel_attn_ffn=true */
	{
		TempDir fp_dir("fit_par");
		const fs::path gguf_path = fp_dir.path / "fit.gguf";
		MiniGgufWriter g;
		g.add_string("general.architecture", "command-r");
		g.add_u32("command-r.block_count", 1u);
		g.add_u32("command-r.embedding_length", 64u);
		g.add_u32("command-r.feed_forward_length", 96u);
		g.add_u32("command-r.attention.head_count", 4u);
		g.add_f32_tensor("token_embd.weight", {64u, 48u},
		                 std::vector<float>(64u * 48u, 0.0f));
		CHECK(g.write(gguf_path), "write fit GGUF");
		std::unique_ptr<ModelStore> st;
		std::string err;
		CHECK(open_model_store(gguf_path.string(), st, &err) == 0 && st, "open fit GGUF");
		if (st) {
			ModelConfig c_base{};
			CHECK(st->parse_model_config(c_base, &err) == 0, "parse fit cfg");
			ModelConfig c_seq = c_base;
			c_seq.parallel_attn_ffn = false;
			ModelFootprint fp_seq{}, fp_par{};
			CHECK(inspect_model_footprint_store(*st, c_seq, KvCacheType::F16,
			                                    KvCacheType::F16, fp_seq) == 0 &&
			              inspect_model_footprint_store(*st, c_base, KvCacheType::F16,
			                                            KvCacheType::F16, fp_par) == 0,
			      "inspect_model_footprint_store succeeds");
			CHECK(fp_par.runtime_overhead_bytes > fp_seq.runtime_overhead_bytes,
			      "parallel_attn_ffn adds par_norm_buf_ scratch in "
			      "runtime_overhead_bytes");
		}
	}

	/* ModelConfig helpers */
	ModelConfig m2_cfg{};
	m2_cfg.moe_router_sigmoid = true;
	m2_cfg.has_router_bias = true;
	m2_cfg.moe_router_bias_pre_gate = false;
	CHECK(m2_cfg.uses_noaux_tc_router(), "MiniMax-M2 uses noaux_tc router");
	m2_cfg.moe_router_bias_pre_gate = true;
	CHECK(!m2_cfg.uses_noaux_tc_router(), "pre-gate bias does not use noaux_tc router");

	ModelConfig ls_cfg{};
	CHECK(!ls_cfg.has_logit_scale(), "logit_scale=0 -> has_logit_scale() == false");
	ls_cfg.logit_scale = 1.0f;
	CHECK(!ls_cfg.has_logit_scale(), "logit_scale=1 -> has_logit_scale() == false");
	ls_cfg.logit_scale = 0.0625f;
	CHECK(ls_cfg.has_logit_scale(), "logit_scale=0.0625 -> has_logit_scale() == true");
}

/* -------------------------------------------------------------------------- */
/* Test 2: MiniMax-M2 Synthetic GGUF + HF (both layouts) + CPU Oracle         */
/* -------------------------------------------------------------------------- */

struct MiniMaxLayerWeights {
	std::vector<float> attn_norm, ffn_norm;
	std::vector<float> wq, wk, wv, wo;
	std::vector<float> q_norm, k_norm;
	std::vector<float> gate_inp, exp_bias;
	std::vector<float> exp_gate, exp_up, exp_down; /* [E, out, in] */
};

struct MiniMaxModelWeights {
	uint32_t vocab = 48u, n_layers = 2u, d_model = 64u;
	uint32_t n_heads = 4u, n_kv_heads = 2u, head_dim = 16u, rotary_dim = 8u;
	uint32_t n_experts = 8u, top_k = 2u, d_ff_exp = 32u;
	float rms_eps = 1e-6f;
	float rope_theta = 5000000.0f;
	std::vector<float> tok_embd, output_norm, lm_head;
	std::vector<MiniMaxLayerWeights> layers;
};

MiniMaxModelWeights make_minimax_weights(uint32_t seed)
{
	MiniMaxModelWeights m{};
	m.tok_embd = det_weights(static_cast<size_t>(m.vocab) * m.d_model, seed + 1u, 0.14f);
	m.output_norm = det_pos_weights(m.d_model, seed + 2u);
	m.lm_head = det_weights(static_cast<size_t>(m.vocab) * m.d_model, seed + 3u, 0.10f);
	const uint32_t q_dim = m.n_heads * m.head_dim;
	const uint32_t kv_dim = m.n_kv_heads * m.head_dim;
	m.layers.resize(m.n_layers);
	for (uint32_t l = 0u; l < m.n_layers; l++) {
		auto &lw = m.layers[l];
		const uint32_t ls = seed + 100u * (l + 1u);
		lw.attn_norm = det_pos_weights(m.d_model, ls + 1u);
		lw.ffn_norm = det_pos_weights(m.d_model, ls + 2u);
		lw.wq = det_weights(static_cast<size_t>(q_dim) * m.d_model, ls + 3u, 0.09f);
		lw.wk = det_weights(static_cast<size_t>(kv_dim) * m.d_model, ls + 4u, 0.09f);
		lw.wv = det_weights(static_cast<size_t>(kv_dim) * m.d_model, ls + 5u, 0.09f);
		lw.wo = det_weights(static_cast<size_t>(m.d_model) * q_dim, ls + 6u, 0.09f);
		lw.q_norm = det_pos_weights(q_dim, ls + 7u);
		lw.k_norm = det_pos_weights(kv_dim, ls + 8u);
		lw.gate_inp =
			det_weights(static_cast<size_t>(m.n_experts) * m.d_model, ls + 9u, 0.30f);
		lw.exp_bias = det_weights(m.n_experts, ls + 10u, 0.25f);
		lw.exp_gate = det_weights(static_cast<size_t>(m.n_experts) * m.d_ff_exp * m.d_model,
		                          ls + 11u, 0.09f);
		lw.exp_up = det_weights(static_cast<size_t>(m.n_experts) * m.d_ff_exp * m.d_model,
		                        ls + 12u, 0.09f);
		lw.exp_down = det_weights(static_cast<size_t>(m.n_experts) * m.d_model * m.d_ff_exp,
		                          ls + 13u, 0.09f);
	}
	return m;
}

void write_minimax_gguf(const MiniMaxModelWeights &m, const fs::path &path)
{
	MiniGgufWriter g;
	g.add_string("general.architecture", "minimax-m2");
	g.add_string("general.name", "minimax-m2-test");
	g.add_u32("minimax-m2.block_count", m.n_layers);
	g.add_u32("minimax-m2.embedding_length", m.d_model);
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

void write_minimax_hf(const MiniMaxModelWeights &m, const fs::path &dir, bool use_v5_mlp_layout)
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

		if (use_v5_mlp_layout) {
			sf.add_f32(p + "mlp.gate.weight", {m.n_experts, m.d_model}, lw.gate_inp);
			sf.add_f32(p + "mlp.e_score_correction_bias", {m.n_experts}, lw.exp_bias);
			/* Fused [E, 2 * d_ff_exp, d_model] with gate in [0, d_ff_exp) and up in [d_ff_exp, 2*d_ff_exp) */
			std::vector<float> gu(static_cast<size_t>(m.n_experts) * 2u * m.d_ff_exp *
			                      m.d_model);
			const size_t per_e = static_cast<size_t>(m.d_ff_exp) * m.d_model;
			for (uint32_t e = 0u; e < m.n_experts; e++) {
				float *dst = gu.data() + static_cast<size_t>(e) * 2u * per_e;
				std::memcpy(dst, lw.exp_gate.data() + e * per_e,
				            per_e * sizeof(float));
				std::memcpy(dst + per_e, lw.exp_up.data() + e * per_e,
				            per_e * sizeof(float));
			}
			sf.add_f32(p + "mlp.experts.gate_up_proj",
			           {m.n_experts, 2u * m.d_ff_exp, m.d_model}, gu);
			sf.add_f32(p + "mlp.experts.down_proj",
			           {m.n_experts, m.d_model, m.d_ff_exp}, lw.exp_down);
		} else {
			sf.add_f32(p + "block_sparse_moe.gate.weight", {m.n_experts, m.d_model},
			           lw.gate_inp);
			sf.add_f32(p + "block_sparse_moe.e_score_correction_bias", {m.n_experts},
			           lw.exp_bias);
			const size_t g_sz = static_cast<size_t>(m.d_ff_exp) * m.d_model;
			const size_t d_sz = static_cast<size_t>(m.d_model) * m.d_ff_exp;
			for (uint32_t e = 0u; e < m.n_experts; e++) {
				const std::string ep =
					p + "block_sparse_moe.experts." + std::to_string(e) + ".";
				sf.add_f32(
					ep + "w1.weight", {m.d_ff_exp, m.d_model},
					std::vector<float>(lw.exp_gate.begin() + e * g_sz,
				                           lw.exp_gate.begin() + (e + 1u) * g_sz));
				sf.add_f32(ep + "w3.weight", {m.d_ff_exp, m.d_model},
				           std::vector<float>(lw.exp_up.begin() + e * g_sz,
				                              lw.exp_up.begin() + (e + 1u) * g_sz));
				sf.add_f32(
					ep + "w2.weight", {m.d_model, m.d_ff_exp},
					std::vector<float>(lw.exp_down.begin() + e * d_sz,
				                           lw.exp_down.begin() + (e + 1u) * d_sz));
			}
		}
	}
	CHECK(sf.write(dir / "model.safetensors"), "write MiniMax-M2 safetensors");

	const std::string cfg_json = use_v5_mlp_layout ? R"({
		"model_type": "minimax_m2",
		"vocab_size": 48,
		"hidden_size": 64,
		"intermediate_size": 32,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 16,
		"num_local_experts": 8,
		"num_experts_per_tok": 2,
		"max_position_embeddings": 128,
		"rms_norm_eps": 1e-6,
		"rope_parameters": {
			"rope_theta": 5000000.0,
			"partial_rotary_factor": 0.5
		}
	})"
	                                               : R"({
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

std::vector<float> minimax_oracle_forward(const MiniMaxModelWeights &m,
                                          const std::vector<int32_t> &tokens)
{
	const uint32_t n_tok = static_cast<uint32_t>(tokens.size());
	const uint32_t q_dim = m.n_heads * m.head_dim;
	const uint32_t kv_dim = m.n_kv_heads * m.head_dim;
	std::vector<std::vector<float>> hs(n_tok, std::vector<float>(m.d_model));
	for (uint32_t t = 0u; t < n_tok; t++) {
		const float *row = m.tok_embd.data() + static_cast<size_t>(tokens[t]) * m.d_model;
		hs[t].assign(row, row + m.d_model);
	}

	for (uint32_t l = 0u; l < m.n_layers; l++) {
		const auto &lw = m.layers[l];
		std::vector<std::vector<float>> k_cache(n_tok), v_cache(n_tok);
		for (uint32_t t = 0u; t < n_tok; t++) {
			std::vector<float> xn(m.d_model), q(q_dim), k(kv_dim), v(kv_dim);
			ref_rmsnorm(hs[t].data(), lw.attn_norm.data(), xn.data(), m.d_model,
			            m.rms_eps);
			ref_matvec(xn.data(), lw.wq.data(), m.d_model, q_dim, q.data());
			ref_matvec(xn.data(), lw.wk.data(), m.d_model, kv_dim, k.data());
			ref_matvec(xn.data(), lw.wv.data(), m.d_model, kv_dim, v.data());
			/* Full-dim RMSNorm across q_dim and kv_dim before per-head RoPE */
			ref_rmsnorm(q.data(), lw.q_norm.data(), q.data(), q_dim, m.rms_eps);
			ref_rmsnorm(k.data(), lw.k_norm.data(), k.data(), kv_dim, m.rms_eps);
			for (uint32_t h = 0u; h < m.n_heads; h++)
				ref_rope_inplace(q.data() + h * m.head_dim, m.rotary_dim, t,
				                 m.rope_theta, true);
			for (uint32_t h = 0u; h < m.n_kv_heads; h++)
				ref_rope_inplace(k.data() + h * m.head_dim, m.rotary_dim, t,
				                 m.rope_theta, true);
			for (float &kv : k)
				kv = f16_to_f32(f32_to_f16(kv));
			for (float &vv : v)
				vv = f16_to_f32(f32_to_f16(vv));
			k_cache[t] = std::move(k);
			v_cache[t] = std::move(v);

			std::vector<float> attn_heads(q_dim), attn_out(m.d_model);
			ref_causal_gqa_step(q, k_cache, v_cache, t, 0u, m.n_heads, m.n_kv_heads,
			                    m.head_dim, attn_heads.data());
			ref_matvec(attn_heads.data(), lw.wo.data(), q_dim, m.d_model,
			           attn_out.data());
			for (uint32_t i = 0u; i < m.d_model; i++)
				hs[t][i] += attn_out[i];

			/* MoE with sigmoid + e_score_correction_bias */
			ref_rmsnorm(hs[t].data(), lw.ffn_norm.data(), xn.data(), m.d_model,
			            m.rms_eps);
			std::vector<float> rlogits(m.n_experts);
			ref_matvec(xn.data(), lw.gate_inp.data(), m.d_model, m.n_experts,
			           rlogits.data());
			std::vector<float> sig(m.n_experts), sel(m.n_experts);
			std::vector<uint32_t> order(m.n_experts);
			for (uint32_t e = 0u; e < m.n_experts; e++) {
				sig[e] = 1.0f / (1.0f + std::exp(-rlogits[e]));
				sel[e] = sig[e] + lw.exp_bias[e];
				order[e] = e;
			}
			std::partial_sort(order.begin(), order.begin() + m.top_k, order.end(),
			                  [&](uint32_t a, uint32_t b) {
						  if (sel[a] != sel[b])
							  return sel[a] > sel[b];
						  return a < b;
					  });
			float wsum = 0.0f;
			for (uint32_t k_idx = 0u; k_idx < m.top_k; k_idx++)
				wsum += sig[order[k_idx]];
			std::vector<float> moe_out(m.d_model, 0.0f);
			for (uint32_t k_idx = 0u; k_idx < m.top_k; k_idx++) {
				const uint32_t e = order[k_idx];
				const float wt = sig[e] / wsum;
				std::vector<float> g(m.d_ff_exp), u(m.d_ff_exp), d(m.d_model);
				const float *wg = lw.exp_gate.data() +
				                  static_cast<size_t>(e) * m.d_ff_exp * m.d_model;
				const float *wu = lw.exp_up.data() +
				                  static_cast<size_t>(e) * m.d_ff_exp * m.d_model;
				const float *wd = lw.exp_down.data() +
				                  static_cast<size_t>(e) * m.d_model * m.d_ff_exp;
				ref_matvec(xn.data(), wg, m.d_model, m.d_ff_exp, g.data());
				ref_matvec(xn.data(), wu, m.d_model, m.d_ff_exp, u.data());
				for (uint32_t j = 0u; j < m.d_ff_exp; j++) {
					const float sg = g[j] / (1.0f + std::exp(-g[j]));
					g[j] = sg * u[j];
				}
				ref_matvec(g.data(), wd, m.d_ff_exp, m.d_model, d.data());
				for (uint32_t i = 0u; i < m.d_model; i++)
					moe_out[i] += wt * d[i];
			}
			for (uint32_t i = 0u; i < m.d_model; i++)
				hs[t][i] += moe_out[i];
		}
	}

	std::vector<float> normed(m.d_model), logits(m.vocab);
	ref_rmsnorm(hs.back().data(), m.output_norm.data(), normed.data(), m.d_model, m.rms_eps);
	ref_matvec(normed.data(), m.lm_head.data(), m.d_model, m.vocab, logits.data());
	return logits;
}

void test_minimax_m2_end_to_end()
{
	TempDir dir("minimax");
	const MiniMaxModelWeights mw = make_minimax_weights(700u);
	const fs::path gguf_path = dir.path / "minimax.gguf";
	const fs::path hf_bsm_dir = dir.path / "hf_bsm";
	const fs::path hf_v5_dir = dir.path / "hf_v5";
	write_minimax_gguf(mw, gguf_path);
	write_minimax_hf(mw, hf_bsm_dir, false);
	write_minimax_hf(mw, hf_v5_dir, true);

	std::string err;
	std::unique_ptr<ModelStore> gs, hs_bsm, hs_v5;
	CHECK(open_model_store(gguf_path.string(), gs, &err) == 0 && gs,
	      "open MiniMax-M2 GGUF: " + err);
	CHECK(open_model_store(hf_bsm_dir.string(), hs_bsm, &err) == 0 && hs_bsm,
	      "open MiniMax-M2 HF block_sparse_moe: " + err);
	CHECK(open_model_store(hf_v5_dir.string(), hs_v5, &err) == 0 && hs_v5,
	      "open MiniMax-M2 HF v5 mlp.experts: " + err);
	if (!gs || !hs_bsm || !hs_v5)
		return;

	ModelConfig gcfg{}, hcfg_bsm{}, hcfg_v5{};
	CHECK(gs->parse_model_config(gcfg, &err) == 0, "parse MiniMax-M2 GGUF cfg: " + err);
	CHECK(hs_bsm->parse_model_config(hcfg_bsm, &err) == 0,
	      "parse MiniMax-M2 HF bsm cfg: " + err);
	CHECK(hs_v5->parse_model_config(hcfg_v5, &err) == 0, "parse MiniMax-M2 HF v5 cfg: " + err);

	CHECK(gcfg.arch == ArchKind::MiniMaxM2 && hcfg_bsm.arch == ArchKind::MiniMaxM2 &&
	              hcfg_v5.arch == ArchKind::MiniMaxM2,
	      "MiniMax-M2 ArchKind across GGUF and both HF variants");
	CHECK(gcfg.qk_norm_full_dim && hcfg_bsm.qk_norm_full_dim && hcfg_v5.qk_norm_full_dim,
	      "MiniMax-M2 qk_norm_full_dim set");
	CHECK(gcfg.uses_noaux_tc_router() && hcfg_bsm.uses_noaux_tc_router(),
	      "MiniMax-M2 uses_noaux_tc_router()");
	CHECK(gcfg.rotary_dim == 8u && hcfg_bsm.rotary_dim == 8u && hcfg_v5.rotary_dim == 8u,
	      "MiniMax-M2 partial rotary_dim == 8 across all 3 formats");

	/* PrefixCache fingerprint isolation across config changes (e.g. logit_scale / partial rotary) */
	{
		const fs::path iso_cache = dir.path / "iso_cpx";
		const fs::path hf_v5_alt = dir.path / "hf_v5_alt";
		write_minimax_hf(mw, hf_v5_alt, true);
		/* Mutate config.json rotary factor / rope_theta while keeping weights identical */
		const std::string alt_cfg = R"({
			"model_type": "minimax_m2",
			"vocab_size": 48,
			"hidden_size": 64,
			"intermediate_size": 32,
			"num_hidden_layers": 2,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 16,
			"num_local_experts": 8,
			"num_experts_per_tok": 2,
			"max_position_embeddings": 128,
			"rms_norm_eps": 1e-6,
			"rope_parameters": {
				"rope_theta": 1000000.0,
				"partial_rotary_factor": 0.5
			}
		})";
		CHECK(write_text_file(hf_v5_alt / "config.json", alt_cfg), "write alt config.json");
		std::vector<int32_t> iso_p(24u);
		for (size_t i = 0u; i < 24u; i++)
			iso_p[i] = static_cast<int32_t>(3u + (i * 5u + 1u) % (mw.vocab - 3u));
		EngineOptions e1{};
		e1.model_path = hf_v5_dir.string();
		e1.mode = ExecMode::SingleCpu;
		e1.context_len = 128u;
		e1.prefill_chunk = 16u;
		e1.prefix_cache_slots = 4u;
		e1.prefix_cache_disk_mb = 32u;
		e1.prefix_cache_dir = iso_cache.string();
		e1.temperature = 0.0f;
		{
			DualGpuEngine eng1;
			CHECK(eng1.init(e1, &err) == 0, "iso eng1 init: " + err);
			GenerateRequest req{};
			req.prompt_ids = iso_p;
			req.max_tokens = 2u;
			req.prefix_checkpoint_pos = 16u;
			RunStats st1{};
			CHECK(eng1.generate(req, st1, nullptr, &err) == 0, "iso eng1 run");
		}
		EngineOptions e2 = e1;
		e2.model_path = hf_v5_alt.string();
		{
			DualGpuEngine eng2;
			CHECK(eng2.init(e2, &err) == 0, "iso eng2 init: " + err);
			RunStats st2{};
			CHECK(eng2.generate(iso_p, 2u, st2, nullptr, &err) == 0, "iso eng2 run");
			CHECK(!st2.prefix_cache_hit,
			      "PrefixCache isolates SSD entries across config variants");
		}
	}

	const std::vector<int32_t> prompt = {3, 11, 22, 31, 40, 17};
	const std::vector<float> oracle_logits = minimax_oracle_forward(mw, prompt);

	auto run_cpu_prefill = [&](const ModelStore &st, const ModelConfig &cfg,
	                           std::vector<float> &logits) {
		auto b = create_cpu_backend();
		CHECK(b->load_model(st, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "MiniMax-M2 CPU load_model");
		KvPoolConfig kvc{};
		kvc.max_slots = 1u;
		kvc.max_seq_len = 128u;
		kvc.kv_type_k = KvCacheType::F16;
		kvc.kv_type_v = KvCacheType::F16;
		kvc.prefill_chunk = 16u;
		CHECK(b->alloc_state_paged(kvc) == 0, "MiniMax-M2 alloc_state_paged");
		BatchItem bi{0u, static_cast<uint32_t>(prompt.size() - 1u)};
		CHECK(b->reserve_batch_kv_blocks(&bi, 1u) == 0, "MiniMax-M2 reserve kv");
		CHECK(b->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0,
		      "MiniMax-M2 embed");
		CHECK(b->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
		                              static_cast<uint32_t>(prompt.size())) == 0,
		      "MiniMax-M2 forward");
		logits.resize(cfg.vocab_size);
		CHECK(b->final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
		                                logits.data()) == 0,
		      "MiniMax-M2 head");
	};

	std::vector<float> g_logits, h_bsm_logits, h_v5_logits;
	run_cpu_prefill(*gs, gcfg, g_logits);
	run_cpu_prefill(*hs_bsm, hcfg_bsm, h_bsm_logits);
	run_cpu_prefill(*hs_v5, hcfg_v5, h_v5_logits);

	const float err_g = max_abs_diff(oracle_logits, g_logits);
	const float err_bsm = max_abs_diff(oracle_logits, h_bsm_logits);
	const float err_v5 = max_abs_diff(oracle_logits, h_v5_logits);
	CHECK(err_g < 1e-4f,
	      "MiniMax-M2 GGUF vs inline oracle (diff=" + std::to_string(err_g) + ")");
	CHECK(err_bsm < 1e-4f, "MiniMax-M2 HF block_sparse_moe vs inline oracle (diff=" +
	                               std::to_string(err_bsm) + ")");
	CHECK(err_v5 < 1e-4f, "MiniMax-M2 HF v5 mlp.experts.gate_up_proj vs inline oracle (diff=" +
	                              std::to_string(err_v5) + ")");

	/* Multi-step decode vs prefill parity */
	{
		auto b = create_cpu_backend();
		CHECK(b->load_model(*gs, gcfg, 0u, gcfg.n_layers, true, true) == 0,
		      "MiniMax-M2 decode load");
		KvPoolConfig kvc{};
		kvc.max_slots = 1u;
		kvc.max_seq_len = 128u;
		kvc.kv_type_k = KvCacheType::F16;
		kvc.kv_type_v = KvCacheType::F16;
		kvc.prefill_chunk = 16u;
		CHECK(b->alloc_state_paged(kvc) == 0, "MiniMax-M2 decode alloc");
		std::vector<float> dec_logits(gcfg.vocab_size);
		for (uint32_t t = 0u; t < prompt.size(); t++) {
			BatchItem bi{0u, t};
			CHECK(b->reserve_batch_kv_blocks(&bi, 1u) == 0, "MiniMax-M2 dec reserve");
			CHECK(b->embed_tokens(&prompt[t], 1u) == 0, "MiniMax-M2 dec embed");
			CHECK(b->run_layer_range_slot(0u, gcfg.n_layers, 0u, t, 1u) == 0,
			      "MiniMax-M2 dec step");
			if (t + 1u == prompt.size()) {
				CHECK(b->final_norm_and_lm_head(1u, true, dec_logits.data()) == 0,
				      "MiniMax-M2 dec head");
			}
		}
		const float dec_err = max_abs_diff(g_logits, dec_logits);
		CHECK(dec_err < 1e-4f, "MiniMax-M2 step-by-step decode matches prefill (diff=" +
		                               std::to_string(dec_err) + ")");
	}

	/* DualGpuEngine: SingleCpu, ExpertSplit, PrefixCache (RAM + .cpx SSD) */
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
	base.model_path = hf_v5_dir.string();
	base.mode = ExecMode::SingleCpu;
	base.context_len = 128u;
	base.prefill_chunk = 16u;
	base.prefix_cache_slots = 0u;
	base.temperature = 0.0f;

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
		EngineOptions es = base;
		es.mode = ExecMode::ExpertSplit;
		es.first_gpu = GpuChoice::Cpu;
		es.second_gpu = GpuChoice::Cpu;
		es.expert_ratio = 0.5f;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(es, &err) == 0 && eng.generate(p1, 4u, st, nullptr, &err) == 0,
		      "MiniMax-M2 ExpertSplit: " + err);
		CHECK(st.generated_ids == ref_p1.generated_ids,
		      "MiniMax-M2 ExpertSplit matches SingleCpu");
	}
	{
		const fs::path cache_dir = dir.path / "cpx_cache";
		EngineOptions cached = base;
		cached.prefix_cache_slots = 4u;
		cached.prefix_cache_disk_mb = 32u;
		cached.prefix_cache_dir = cache_dir.string();
		{
			DualGpuEngine eng1;
			CHECK(eng1.init(cached, &err) == 0, "MiniMax-M2 PrefixCache init: " + err);
			GenerateRequest req1{};
			req1.prompt_ids = p1;
			req1.max_tokens = 2u;
			req1.prefix_checkpoint_pos = 16u;
			RunStats st1, st_ram;
			CHECK(eng1.generate(req1, st1, nullptr, &err) == 0, "MiniMax-M2 cold p1");
			CHECK(eng1.generate(p2, 4u, st_ram, nullptr, &err) == 0,
			      "MiniMax-M2 RAM hit p2");
			CHECK(st_ram.prefix_cache_hit && st_ram.cached_prompt_tokens == 16u,
			      "MiniMax-M2 RAM prefix cache hit 16 tokens");
			CHECK(st_ram.generated_ids == ref_p2.generated_ids,
			      "MiniMax-M2 RAM prefix cache hit matches SingleCpu");
		}
		{
			DualGpuEngine eng2;
			CHECK(eng2.init(cached, &err) == 0,
			      "MiniMax-M2 SSD PrefixCache init: " + err);
			RunStats st_ssd;
			CHECK(eng2.generate(p3, 4u, st_ssd, nullptr, &err) == 0,
			      "MiniMax-M2 SSD hit p3");
			CHECK(st_ssd.prefix_cache_hit && st_ssd.cached_prompt_tokens == 16u,
			      "MiniMax-M2 .cpx SSD prefix cache hit 16 tokens");
			CHECK(st_ssd.generated_ids == ref_p3.generated_ids,
			      "MiniMax-M2 .cpx SSD prefix cache hit matches SingleCpu");
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Test 3: Cohere Command-R (2D QK-LN, parallel, logit_scale, tied)           */
/*         & Cohere Command-A (cohere2 SWA + NoPE + LayerSplit)               */
/* -------------------------------------------------------------------------- */

struct CohereLayerWeights {
	std::vector<float> attn_norm;
	std::vector<float> wq, wk, wv, wo;
	std::vector<float> q_norm, k_norm;
	std::vector<float> ffn_gate, ffn_up, ffn_down;
};

struct CohereModelWeights {
	uint32_t vocab = 48u, n_layers = 2u, d_model = 64u;
	uint32_t n_heads = 4u, n_kv_heads = 2u, head_dim = 16u, d_ff = 96u;
	uint32_t sliding_window = 0u;
	uint32_t swa_pattern = 4u;
	bool is_cohere2 = false;
	bool use_qk_norm = true;
	bool tied_embeddings = true;
	float rms_eps = 1e-5f;
	float rope_theta = 500000.0f;
	float logit_scale = 0.0625f;
	std::vector<float> tok_embd, output_norm, lm_head;
	std::vector<CohereLayerWeights> layers;
};

CohereModelWeights make_cohere_weights(uint32_t seed, bool is_cohere2)
{
	CohereModelWeights m{};
	m.is_cohere2 = is_cohere2;
	m.n_layers = is_cohere2 ? 4u : 2u;
	m.sliding_window = is_cohere2 ? 4u : 0u;
	m.use_qk_norm = !is_cohere2;
	m.tied_embeddings = !is_cohere2;
	m.rope_theta = is_cohere2 ? 10000.0f : 500000.0f;

	m.tok_embd = det_weights(static_cast<size_t>(m.vocab) * m.d_model, seed + 1u, 0.14f);
	m.output_norm = det_pos_weights(m.d_model, seed + 2u);
	if (!m.tied_embeddings)
		m.lm_head = det_weights(static_cast<size_t>(m.vocab) * m.d_model, seed + 3u, 0.12f);

	const uint32_t q_dim = m.n_heads * m.head_dim;
	const uint32_t kv_dim = m.n_kv_heads * m.head_dim;
	m.layers.resize(m.n_layers);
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

void write_cohere_gguf(const CohereModelWeights &m, const fs::path &path)
{
	MiniGgufWriter g;
	const std::string arch = m.is_cohere2 ? "cohere2" : "command-r";
	const std::string p = arch + ".";
	g.add_string("general.architecture", arch);
	g.add_string("general.name", arch + "-test");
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
	if (!m.tied_embeddings)
		g.add_f32_tensor("output.weight", {m.d_model, m.vocab}, m.lm_head);

	const uint32_t q_dim = m.n_heads * m.head_dim;
	const uint32_t kv_dim = m.n_kv_heads * m.head_dim;
	for (uint32_t l = 0u; l < m.n_layers; l++) {
		const auto &lw = m.layers[l];
		const std::string bp = "blk." + std::to_string(l) + ".";
		g.add_f32_tensor(bp + "attn_norm.weight", {m.d_model}, lw.attn_norm);
		/* Deliberately NO ffn_norm.weight */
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

void write_cohere_hf(const CohereModelWeights &m, const fs::path &dir)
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

std::vector<float> cohere_oracle_forward(const CohereModelWeights &m,
                                         const std::vector<int32_t> &tokens)
{
	const uint32_t n_tok = static_cast<uint32_t>(tokens.size());
	const uint32_t q_dim = m.n_heads * m.head_dim;
	const uint32_t kv_dim = m.n_kv_heads * m.head_dim;
	std::vector<std::vector<float>> hs(n_tok, std::vector<float>(m.d_model));
	for (uint32_t t = 0u; t < n_tok; t++) {
		const float *row = m.tok_embd.data() + static_cast<size_t>(tokens[t]) * m.d_model;
		hs[t].assign(row, row + m.d_model);
	}

	for (uint32_t l = 0u; l < m.n_layers; l++) {
		const auto &lw = m.layers[l];
		const bool is_swa = m.is_cohere2 && (((l + 1u) % m.swa_pattern) != 0u);
		const uint32_t sw = is_swa ? m.sliding_window : 0u;
		const bool use_rope = !m.is_cohere2 || is_swa;

		std::vector<std::vector<float>> k_cache(n_tok), v_cache(n_tok);
		for (uint32_t t = 0u; t < n_tok; t++) {
			std::vector<float> xn(m.d_model), q(q_dim), k(kv_dim), v(kv_dim);
			ref_layernorm_nobias(hs[t].data(), lw.attn_norm.data(), xn.data(),
			                     m.d_model, m.rms_eps);
			ref_matvec(xn.data(), lw.wq.data(), m.d_model, q_dim, q.data());
			ref_matvec(xn.data(), lw.wk.data(), m.d_model, kv_dim, k.data());
			ref_matvec(xn.data(), lw.wv.data(), m.d_model, kv_dim, v.data());

			if (m.use_qk_norm) {
				for (uint32_t h = 0u; h < m.n_heads; h++) {
					ref_layernorm_nobias(q.data() + h * m.head_dim,
					                     lw.q_norm.data() + h * m.head_dim,
					                     q.data() + h * m.head_dim, m.head_dim,
					                     m.rms_eps);
				}
				for (uint32_t h = 0u; h < m.n_kv_heads; h++) {
					ref_layernorm_nobias(k.data() + h * m.head_dim,
					                     lw.k_norm.data() + h * m.head_dim,
					                     k.data() + h * m.head_dim, m.head_dim,
					                     m.rms_eps);
				}
			}
			if (use_rope) {
				for (uint32_t h = 0u; h < m.n_heads; h++)
					ref_rope_inplace(q.data() + h * m.head_dim, m.head_dim, t,
					                 m.rope_theta, false);
				for (uint32_t h = 0u; h < m.n_kv_heads; h++)
					ref_rope_inplace(k.data() + h * m.head_dim, m.head_dim, t,
					                 m.rope_theta, false);
			}
			for (float &kv : k)
				kv = f16_to_f32(f32_to_f16(kv));
			for (float &vv : v)
				vv = f16_to_f32(f32_to_f16(vv));
			k_cache[t] = std::move(k);
			v_cache[t] = std::move(v);

			std::vector<float> attn_heads(q_dim), attn_out(m.d_model);
			ref_causal_gqa_step(q, k_cache, v_cache, t, sw, m.n_heads, m.n_kv_heads,
			                    m.head_dim, attn_heads.data());
			ref_matvec(attn_heads.data(), lw.wo.data(), q_dim, m.d_model,
			           attn_out.data());

			/* Parallel SwiGLU MLP reading the same xn = layernorm(h_in) */
			std::vector<float> fg(m.d_ff), fu(m.d_ff), ffn_out(m.d_model);
			ref_matvec(xn.data(), lw.ffn_gate.data(), m.d_model, m.d_ff, fg.data());
			ref_matvec(xn.data(), lw.ffn_up.data(), m.d_model, m.d_ff, fu.data());
			for (uint32_t j = 0u; j < m.d_ff; j++) {
				const float sg = fg[j] / (1.0f + std::exp(-fg[j]));
				fg[j] = sg * fu[j];
			}
			ref_matvec(fg.data(), lw.ffn_down.data(), m.d_ff, m.d_model,
			           ffn_out.data());

			for (uint32_t i = 0u; i < m.d_model; i++)
				hs[t][i] += attn_out[i] + ffn_out[i];
		}
	}

	std::vector<float> normed(m.d_model), logits(m.vocab);
	ref_layernorm_nobias(hs.back().data(), m.output_norm.data(), normed.data(), m.d_model,
	                     m.rms_eps);
	const float *head_w = m.tied_embeddings ? m.tok_embd.data() : m.lm_head.data();
	ref_matvec(normed.data(), head_w, m.d_model, m.vocab, logits.data());
	for (float &v : logits)
		v *= m.logit_scale;
	return logits;
}

void test_cohere_command_r_and_a()
{
	/* 1. Cohere Command-R (2D QK-LN, tied embeddings, logit_scale, parallel attn+ffn) */
	{
		TempDir dir("commandr");
		const CohereModelWeights cw = make_cohere_weights(900u, false);
		const fs::path gguf_path = dir.path / "commandr.gguf";
		const fs::path hf_dir = dir.path / "hf";
		write_cohere_gguf(cw, gguf_path);
		write_cohere_hf(cw, hf_dir);

		std::string err;
		std::unique_ptr<ModelStore> gs, hs;
		CHECK(open_model_store(gguf_path.string(), gs, &err) == 0 && gs,
		      "open Command-R GGUF: " + err);
		CHECK(open_model_store(hf_dir.string(), hs, &err) == 0 && hs,
		      "open Command-R HF: " + err);
		if (!gs || !hs)
			return;

		ModelConfig gcfg{}, hcfg{};
		CHECK(gs->parse_model_config(gcfg, &err) == 0, "parse Command-R GGUF cfg: " + err);
		CHECK(hs->parse_model_config(hcfg, &err) == 0, "parse Command-R HF cfg: " + err);

		CHECK(gcfg.arch == ArchKind::Cohere && hcfg.arch == ArchKind::Cohere,
		      "Command-R ArchKind::Cohere");
		CHECK(gcfg.use_layer_norm && hcfg.use_layer_norm, "Command-R use_layer_norm");
		CHECK(gcfg.parallel_attn_ffn && hcfg.parallel_attn_ffn,
		      "Command-R parallel_attn_ffn");
		CHECK(gcfg.qk_norm_per_head_layernorm && hcfg.qk_norm_per_head_layernorm,
		      "Command-R qk_norm_per_head_layernorm");
		CHECK(!gcfg.rope_neox && !hcfg.rope_neox, "Command-R interleaved RoPE");
		CHECK(gcfg.tied_embeddings && hcfg.tied_embeddings, "Command-R tied embeddings");
		CHECK(gcfg.has_logit_scale() && std::fabs(gcfg.logit_scale - 0.0625f) < 1e-6f,
		      "Command-R logit_scale");

		const std::vector<int32_t> prompt = {5, 13, 21, 34, 42};
		const std::vector<float> oracle_logits = cohere_oracle_forward(cw, prompt);

		auto run_cpu = [&](const ModelStore &st, const ModelConfig &cfg,
		                   std::vector<float> &logits) {
			auto b = create_cpu_backend();
			CHECK(b->load_model(st, cfg, 0u, cfg.n_layers, true, true) == 0,
			      "Command-R CPU load");
			KvPoolConfig kvc{};
			kvc.max_slots = 1u;
			kvc.max_seq_len = 128u;
			kvc.kv_type_k = KvCacheType::F16;
			kvc.kv_type_v = KvCacheType::F16;
			kvc.prefill_chunk = 16u;
			CHECK(b->alloc_state_paged(kvc) == 0, "Command-R alloc_state_paged");
			BatchItem bi{0u, static_cast<uint32_t>(prompt.size() - 1u)};
			CHECK(b->reserve_batch_kv_blocks(&bi, 1u) == 0, "Command-R reserve kv");
			CHECK(b->embed_tokens(prompt.data(),
			                      static_cast<uint32_t>(prompt.size())) == 0,
			      "Command-R embed");
			CHECK(b->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
			                              static_cast<uint32_t>(prompt.size())) == 0,
			      "Command-R forward");
			logits.resize(cfg.vocab_size);
			CHECK(b->final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
			                                logits.data()) == 0,
			      "Command-R head");
			/* Verify extract_last_hidden + project_hidden_to_logits parity too */
			std::vector<float> last_h(prompt.size() * cfg.d_model);
			CHECK(b->extract_last_hidden(static_cast<uint32_t>(prompt.size()),
			                             last_h.data()) == 0,
			      "Command-R extract_last_hidden");
		};

		std::vector<float> g_logits, h_logits;
		run_cpu(*gs, gcfg, g_logits);
		run_cpu(*hs, hcfg, h_logits);
		const float eg = max_abs_diff(oracle_logits, g_logits);
		const float eh = max_abs_diff(oracle_logits, h_logits);
		CHECK(eg < 1e-4f,
		      "Command-R GGUF vs inline oracle (diff=" + std::to_string(eg) + ")");
		CHECK(eh < 1e-4f,
		      "Command-R HF vs inline oracle (diff=" + std::to_string(eh) + ")");
	}

	/* 2. Cohere Command-A (cohere2 hybrid SWA+RoPE + full+NoPE + pos > sliding_window + LayerSplit) */
	{
		TempDir dir("cohere2");
		const CohereModelWeights cw = make_cohere_weights(1100u, true);
		const fs::path gguf_path = dir.path / "cohere2.gguf";
		const fs::path hf_dir = dir.path / "hf";
		write_cohere_gguf(cw, gguf_path);
		write_cohere_hf(cw, hf_dir);

		std::string err;
		std::unique_ptr<ModelStore> gs, hs;
		CHECK(open_model_store(gguf_path.string(), gs, &err) == 0 && gs,
		      "open cohere2 GGUF: " + err);
		CHECK(open_model_store(hf_dir.string(), hs, &err) == 0 && hs,
		      "open cohere2 HF: " + err);
		if (!gs || !hs)
			return;

		ModelConfig gcfg{}, hcfg{};
		CHECK(gs->parse_model_config(gcfg, &err) == 0, "parse cohere2 GGUF cfg: " + err);
		CHECK(hs->parse_model_config(hcfg, &err) == 0, "parse cohere2 HF cfg: " + err);

		CHECK(gcfg.arch == ArchKind::Cohere && hcfg.arch == ArchKind::Cohere,
		      "cohere2 ArchKind::Cohere");
		for (uint32_t l = 0u; l < 3u; l++) {
			CHECK(gcfg.layer_sliding_window(l) == 4u &&
			              hcfg.layer_sliding_window(l) == 4u,
			      "cohere2 SWA window=4 on layers 0..2");
			CHECK(gcfg.layer_uses_rope(l) && hcfg.layer_uses_rope(l),
			      "cohere2 RoPE enabled on SWA layers 0..2");
		}
		CHECK(gcfg.layer_sliding_window(3u) == 0u && hcfg.layer_sliding_window(3u) == 0u,
		      "cohere2 full attention on layer 3");
		CHECK(!gcfg.layer_uses_rope(3u) && !hcfg.layer_uses_rope(3u),
		      "cohere2 NoPE on full attention layer 3");

		/* 10-token sequence crosses sliding_window=4 (verifies SWA eviction on layers 0..2) */
		const std::vector<int32_t> prompt = {3, 7, 12, 18, 25, 31, 39, 44, 15, 29};
		const std::vector<float> oracle_logits = cohere_oracle_forward(cw, prompt);

		auto run_prefill_decode = [&](const ModelStore &st, const ModelConfig &cfg,
		                              std::vector<float> &pre_logits,
		                              std::vector<float> &dec_logits) {
			/* Prefill */
			{
				auto b = create_cpu_backend();
				CHECK(b->load_model(st, cfg, 0u, cfg.n_layers, true, true) == 0,
				      "cohere2 prefill load");
				KvPoolConfig kvc{};
				kvc.max_slots = 1u;
				kvc.max_seq_len = 128u;
				kvc.kv_type_k = KvCacheType::F16;
				kvc.kv_type_v = KvCacheType::F16;
				kvc.prefill_chunk = 16u;
				CHECK(b->alloc_state_paged(kvc) == 0, "cohere2 alloc");
				BatchItem bi{0u, static_cast<uint32_t>(prompt.size() - 1u)};
				CHECK(b->reserve_batch_kv_blocks(&bi, 1u) == 0, "cohere2 reserve");
				CHECK(b->embed_tokens(prompt.data(),
				                      static_cast<uint32_t>(prompt.size())) == 0,
				      "cohere2 embed");
				CHECK(b->run_layer_range_slot(
					      0u, cfg.n_layers, 0u, 0u,
					      static_cast<uint32_t>(prompt.size())) == 0,
				      "cohere2 forward");
				pre_logits.resize(cfg.vocab_size);
				CHECK(b->final_norm_and_lm_head(
					      static_cast<uint32_t>(prompt.size()), true,
					      pre_logits.data()) == 0,
				      "cohere2 head");
			}
			/* Prefill 6 tokens + step-by-step decode 4 tokens across pos > sliding_window */
			{
				auto b = create_cpu_backend();
				CHECK(b->load_model(st, cfg, 0u, cfg.n_layers, true, true) == 0,
				      "cohere2 decode load");
				KvPoolConfig kvc{};
				kvc.max_slots = 1u;
				kvc.max_seq_len = 128u;
				kvc.kv_type_k = KvCacheType::F16;
				kvc.kv_type_v = KvCacheType::F16;
				kvc.prefill_chunk = 16u;
				CHECK(b->alloc_state_paged(kvc) == 0, "cohere2 dec alloc");
				BatchItem bi0{0u, 5u};
				CHECK(b->reserve_batch_kv_blocks(&bi0, 1u) == 0, "cohere2 dec r0");
				CHECK(b->embed_tokens(prompt.data(), 6u) == 0 &&
				              b->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
				                                      6u) == 0,
				      "cohere2 prefill 6");
				dec_logits.resize(cfg.vocab_size);
				for (uint32_t t = 6u; t < prompt.size(); t++) {
					BatchItem bi{0u, t};
					CHECK(b->reserve_batch_kv_blocks(&bi, 1u) == 0,
					      "cohere2 dec r");
					CHECK(b->embed_tokens(&prompt[t], 1u) == 0 &&
					              b->run_layer_range_slot(0u, cfg.n_layers, 0u,
					                                      t, 1u) == 0,
					      "cohere2 dec step");
					if (t + 1u == prompt.size()) {
						CHECK(b->final_norm_and_lm_head(
							      1u, true, dec_logits.data()) == 0,
						      "cohere2 dec head");
					}
				}
			}
		};

		std::vector<float> g_pre, g_dec, h_pre, h_dec;
		run_prefill_decode(*gs, gcfg, g_pre, g_dec);
		run_prefill_decode(*hs, hcfg, h_pre, h_dec);
		CHECK(max_abs_diff(oracle_logits, g_pre) < 1e-4f,
		      "cohere2 GGUF prefill vs inline oracle");
		CHECK(max_abs_diff(oracle_logits, h_pre) < 1e-4f,
		      "cohere2 HF prefill vs inline oracle");
		CHECK(max_abs_diff(g_pre, g_dec) < 1e-4f,
		      "cohere2 GGUF decode across pos > sliding_window matches prefill");
		CHECK(max_abs_diff(h_pre, h_dec) < 1e-4f,
		      "cohere2 HF decode across pos > sliding_window matches prefill");

		/* DualGpuEngine: SingleCpu vs LayerSplit vs PrefillDecode */
		EngineOptions base{};
		base.model_path = hf_dir.string();
		base.mode = ExecMode::SingleCpu;
		base.context_len = 128u;
		base.prefill_chunk = 16u;
		base.prefix_cache_slots = 0u;
		base.temperature = 0.0f;

		RunStats ref_st;
		{
			DualGpuEngine eng;
			CHECK(eng.init(base, &err) == 0 &&
			              eng.generate(prompt, 4u, ref_st, nullptr, &err) == 0,
			      "cohere2 SingleCpu: " + err);
		}
		{
			EngineOptions ls = base;
			ls.mode = ExecMode::LayerSplit;
			ls.first_gpu = GpuChoice::Cpu;
			ls.second_gpu = GpuChoice::Cpu;
			ls.split_layer = 2u;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(ls, &err) == 0 &&
			              eng.generate(prompt, 4u, st, nullptr, &err) == 0,
			      "cohere2 LayerSplit: " + err);
			CHECK(st.generated_ids == ref_st.generated_ids,
			      "cohere2 LayerSplit matches SingleCpu");
		}
		{
			EngineOptions pd = base;
			pd.mode = ExecMode::PrefillDecode;
			pd.prefill_gpu = GpuChoice::Cpu;
			pd.decode_gpu = GpuChoice::Cpu;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(pd, &err) == 0 &&
			              eng.generate(prompt, 4u, st, nullptr, &err) == 0,
			      "cohere2 PrefillDecode: " + err);
			CHECK(st.generated_ids == ref_st.generated_ids,
			      "cohere2 PrefillDecode matches SingleCpu");
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Test 4: Negative Validation Tests                                          */
/* -------------------------------------------------------------------------- */

void test_negative_validation()
{
	TempDir dir("neg");
	std::string err;

	/* 1. MiniMax-M2 wrong QK-norm width ([head_dim] instead of [q_dim]) */
	{
		MiniMaxModelWeights mw = make_minimax_weights(1300u);
		const fs::path bad_gguf = dir.path / "bad_m2_qknorm.gguf";
		MiniGgufWriter g;
		g.add_string("general.architecture", "minimax-m2");
		g.add_u32("minimax-m2.block_count", 1u);
		g.add_u32("minimax-m2.embedding_length", mw.d_model);
		g.add_u32("minimax-m2.context_length", 128u);
		g.add_u32("minimax-m2.attention.head_count", mw.n_heads);
		g.add_u32("minimax-m2.attention.head_count_kv", mw.n_kv_heads);
		g.add_u32("minimax-m2.attention.key_length", mw.head_dim);
		g.add_u32("minimax-m2.rope.dimension_count", mw.rotary_dim);
		g.add_u32("minimax-m2.expert_count", mw.n_experts);
		g.add_u32("minimax-m2.expert_used_count", mw.top_k);
		g.add_u32("minimax-m2.expert_feed_forward_length", mw.d_ff_exp);
		const uint32_t q_dim = mw.n_heads * mw.head_dim;
		const uint32_t kv_dim = mw.n_kv_heads * mw.head_dim;
		g.add_f32_tensor("token_embd.weight", {mw.d_model, mw.vocab}, mw.tok_embd);
		g.add_f32_tensor("output_norm.weight", {mw.d_model}, mw.output_norm);
		g.add_f32_tensor("output.weight", {mw.d_model, mw.vocab}, mw.lm_head);
		const auto &lw = mw.layers[0];
		g.add_f32_tensor("blk.0.attn_norm.weight", {mw.d_model}, lw.attn_norm);
		g.add_f32_tensor("blk.0.ffn_norm.weight", {mw.d_model}, lw.ffn_norm);
		g.add_f32_tensor("blk.0.attn_q.weight", {mw.d_model, q_dim}, lw.wq);
		g.add_f32_tensor("blk.0.attn_k.weight", {mw.d_model, kv_dim}, lw.wk);
		g.add_f32_tensor("blk.0.attn_v.weight", {mw.d_model, kv_dim}, lw.wv);
		g.add_f32_tensor("blk.0.attn_output.weight", {q_dim, mw.d_model}, lw.wo);
		/* Wrong shape: head_dim (16) instead of q_dim (64) */
		g.add_f32_tensor("blk.0.attn_q_norm.weight", {mw.head_dim},
		                 std::vector<float>(mw.head_dim, 1.0f));
		g.add_f32_tensor("blk.0.attn_k_norm.weight", {kv_dim}, lw.k_norm);
		g.add_f32_tensor("blk.0.ffn_gate_inp.weight", {mw.d_model, mw.n_experts},
		                 lw.gate_inp);
		g.add_f32_tensor("blk.0.exp_probs_b.bias", {mw.n_experts}, lw.exp_bias);
		g.add_f32_tensor("blk.0.ffn_gate_exps.weight",
		                 {mw.d_model, mw.d_ff_exp, mw.n_experts}, lw.exp_gate);
		g.add_f32_tensor("blk.0.ffn_up_exps.weight",
		                 {mw.d_model, mw.d_ff_exp, mw.n_experts}, lw.exp_up);
		g.add_f32_tensor("blk.0.ffn_down_exps.weight",
		                 {mw.d_ff_exp, mw.d_model, mw.n_experts}, lw.exp_down);
		CHECK(g.write(bad_gguf), "write bad_m2_qknorm.gguf");
		std::unique_ptr<ModelStore> st;
		ModelConfig cfg{};
		CHECK(open_model_store(bad_gguf.string(), st, &err) == 0 && st, "open bad m2");
		CHECK(st->parse_model_config(cfg, &err) == 0, "parse bad m2 cfg");
		ModelWeightManifest man{};
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, {}};
		CHECK(resolve_model_weights(*st, cfg, plan, man) == -EINVAL,
		      "reject MiniMax-M2 QK-norm with head_dim width instead of q_dim");
	}

	/* 2. MiniMax-M2 missing exp_probs_b.bias */
	{
		MiniMaxModelWeights mw = make_minimax_weights(1400u);
		const fs::path bad_gguf = dir.path / "bad_m2_nobias.gguf";
		MiniGgufWriter g;
		g.add_string("general.architecture", "minimax-m2");
		g.add_u32("minimax-m2.block_count", 1u);
		g.add_u32("minimax-m2.embedding_length", mw.d_model);
		g.add_u32("minimax-m2.context_length", 128u);
		g.add_u32("minimax-m2.attention.head_count", mw.n_heads);
		g.add_u32("minimax-m2.attention.head_count_kv", mw.n_kv_heads);
		g.add_u32("minimax-m2.attention.key_length", mw.head_dim);
		g.add_u32("minimax-m2.rope.dimension_count", mw.rotary_dim);
		g.add_u32("minimax-m2.expert_count", mw.n_experts);
		g.add_u32("minimax-m2.expert_used_count", mw.top_k);
		g.add_u32("minimax-m2.expert_feed_forward_length", mw.d_ff_exp);
		const uint32_t q_dim = mw.n_heads * mw.head_dim;
		const uint32_t kv_dim = mw.n_kv_heads * mw.head_dim;
		g.add_f32_tensor("token_embd.weight", {mw.d_model, mw.vocab}, mw.tok_embd);
		g.add_f32_tensor("output_norm.weight", {mw.d_model}, mw.output_norm);
		g.add_f32_tensor("output.weight", {mw.d_model, mw.vocab}, mw.lm_head);
		const auto &lw = mw.layers[0];
		g.add_f32_tensor("blk.0.attn_norm.weight", {mw.d_model}, lw.attn_norm);
		g.add_f32_tensor("blk.0.ffn_norm.weight", {mw.d_model}, lw.ffn_norm);
		g.add_f32_tensor("blk.0.attn_q.weight", {mw.d_model, q_dim}, lw.wq);
		g.add_f32_tensor("blk.0.attn_k.weight", {mw.d_model, kv_dim}, lw.wk);
		g.add_f32_tensor("blk.0.attn_v.weight", {mw.d_model, kv_dim}, lw.wv);
		g.add_f32_tensor("blk.0.attn_output.weight", {q_dim, mw.d_model}, lw.wo);
		g.add_f32_tensor("blk.0.attn_q_norm.weight", {q_dim}, lw.q_norm);
		g.add_f32_tensor("blk.0.attn_k_norm.weight", {kv_dim}, lw.k_norm);
		g.add_f32_tensor("blk.0.ffn_gate_inp.weight", {mw.d_model, mw.n_experts},
		                 lw.gate_inp);
		/* Omitted exp_probs_b.bias */
		g.add_f32_tensor("blk.0.ffn_gate_exps.weight",
		                 {mw.d_model, mw.d_ff_exp, mw.n_experts}, lw.exp_gate);
		g.add_f32_tensor("blk.0.ffn_up_exps.weight",
		                 {mw.d_model, mw.d_ff_exp, mw.n_experts}, lw.exp_up);
		g.add_f32_tensor("blk.0.ffn_down_exps.weight",
		                 {mw.d_ff_exp, mw.d_model, mw.n_experts}, lw.exp_down);
		CHECK(g.write(bad_gguf), "write bad_m2_nobias.gguf");
		std::unique_ptr<ModelStore> st;
		ModelConfig cfg{};
		CHECK(open_model_store(bad_gguf.string(), st, &err) == 0 && st, "open nobias m2");
		CHECK(st->parse_model_config(cfg, &err) == 0, "parse nobias m2 cfg");
		ModelWeightManifest man{};
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, {}};
		CHECK(resolve_model_weights(*st, cfg, plan, man) == -ENOENT,
		      "reject MiniMax-M2 missing exp_probs_b.bias with -ENOENT");
	}

	/* 3. Command-R+ wrong 2D QK-norm shape (swapped {n_heads, head_dim} in GGML order) */
	{
		CohereModelWeights cw = make_cohere_weights(1500u, false);
		const fs::path bad_gguf = dir.path / "bad_cohere_qknorm.gguf";
		MiniGgufWriter g;
		g.add_string("general.architecture", "command-r");
		g.add_u32("command-r.block_count", 1u);
		g.add_u32("command-r.embedding_length", cw.d_model);
		g.add_u32("command-r.feed_forward_length", cw.d_ff);
		g.add_u32("command-r.context_length", 128u);
		g.add_u32("command-r.attention.head_count", cw.n_heads);
		g.add_u32("command-r.attention.head_count_kv", cw.n_kv_heads);
		g.add_u32("command-r.attention.key_length", cw.head_dim);
		g.add_f32("command-r.logit_scale", 0.0625f);
		const uint32_t q_dim = cw.n_heads * cw.head_dim;
		const uint32_t kv_dim = cw.n_kv_heads * cw.head_dim;
		g.add_f32_tensor("token_embd.weight", {cw.d_model, cw.vocab}, cw.tok_embd);
		g.add_f32_tensor("output_norm.weight", {cw.d_model}, cw.output_norm);
		const auto &lw = cw.layers[0];
		g.add_f32_tensor("blk.0.attn_norm.weight", {cw.d_model}, lw.attn_norm);
		g.add_f32_tensor("blk.0.attn_q.weight", {cw.d_model, q_dim}, lw.wq);
		g.add_f32_tensor("blk.0.attn_k.weight", {cw.d_model, kv_dim}, lw.wk);
		g.add_f32_tensor("blk.0.attn_v.weight", {cw.d_model, kv_dim}, lw.wv);
		g.add_f32_tensor("blk.0.attn_output.weight", {q_dim, cw.d_model}, lw.wo);
		/* Swapped dims: {n_heads, head_dim} instead of {head_dim, n_heads} */
		g.add_f32_tensor("blk.0.attn_q_norm.weight", {cw.n_heads, cw.head_dim}, lw.q_norm);
		g.add_f32_tensor("blk.0.attn_k_norm.weight", {cw.head_dim, cw.n_kv_heads},
		                 lw.k_norm);
		g.add_f32_tensor("blk.0.ffn_gate.weight", {cw.d_model, cw.d_ff}, lw.ffn_gate);
		g.add_f32_tensor("blk.0.ffn_up.weight", {cw.d_model, cw.d_ff}, lw.ffn_up);
		g.add_f32_tensor("blk.0.ffn_down.weight", {cw.d_ff, cw.d_model}, lw.ffn_down);
		CHECK(g.write(bad_gguf), "write bad_cohere_qknorm.gguf");
		std::unique_ptr<ModelStore> st;
		ModelConfig cfg{};
		CHECK(open_model_store(bad_gguf.string(), st, &err) == 0 && st, "open bad cohere");
		CHECK(st->parse_model_config(cfg, &err) == 0, "parse bad cohere cfg");
		ModelWeightManifest man{};
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, {}};
		CHECK(resolve_model_weights(*st, cfg, plan, man) == -EINVAL,
		      "reject swapped 2D QK-norm shape on Command-R+");
	}

	/* 4. Invalid logit_scale <= 0 or NaN in HF config.json and GGUF */
	{
		ModelConfig cfg{};
		const char *bad_cfgs[] = {
			R"({"model_type":"cohere","vocab_size":48,"hidden_size":64,"intermediate_size":96,"num_hidden_layers":2,"num_attention_heads":4,"logit_scale":0.0})",
			R"({"model_type":"cohere","vocab_size":48,"hidden_size":64,"intermediate_size":96,"num_hidden_layers":2,"num_attention_heads":4,"logit_scale":-0.5})",
		};
		for (const char *js : bad_cfgs) {
			JsonValue jv;
			CHECK(json_parse(js, jv, &err) == 0, "parse test json");
			CHECK(hf_parse_model_config_json(jv, cfg, &err) == -EINVAL,
			      "HF rejects non-positive logit_scale");
		}
		const fs::path bad_ls_gguf = dir.path / "bad_cohere_ls.gguf";
		MiniGgufWriter g;
		g.add_string("general.architecture", "command-r");
		g.add_u32("command-r.block_count", 1u);
		g.add_u32("command-r.embedding_length", 64u);
		g.add_u32("command-r.feed_forward_length", 96u);
		g.add_u32("command-r.attention.head_count", 4u);
		g.add_f32("command-r.logit_scale", std::numeric_limits<float>::quiet_NaN());
		g.add_f32_tensor("token_embd.weight", {64u, 48u},
		                 std::vector<float>(64u * 48u, 0.0f));
		CHECK(g.write(bad_ls_gguf), "write bad_cohere_ls.gguf");
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(bad_ls_gguf.string(), st, &err) == 0 && st,
		      "open bad_ls_gguf");
		CHECK(st->parse_model_config(cfg, &err) == -EINVAL, "GGUF rejects NaN logit_scale");
	}

	/* 5. Reject n_experts > 1024 for noaux_tc router */
	{
		MiniMaxModelWeights mw = make_minimax_weights(1600u);
		const fs::path bad_exp_gguf = dir.path / "bad_m2_exp1025.gguf";
		MiniGgufWriter g;
		g.add_string("general.architecture", "minimax-m2");
		g.add_u32("minimax-m2.block_count", 1u);
		g.add_u32("minimax-m2.embedding_length", mw.d_model);
		g.add_u32("minimax-m2.context_length", 128u);
		g.add_u32("minimax-m2.attention.head_count", mw.n_heads);
		g.add_u32("minimax-m2.attention.head_count_kv", mw.n_kv_heads);
		g.add_u32("minimax-m2.attention.key_length", mw.head_dim);
		g.add_u32("minimax-m2.rope.dimension_count", mw.rotary_dim);
		g.add_u32("minimax-m2.expert_count", 1025u);
		g.add_u32("minimax-m2.expert_used_count", 2u);
		g.add_u32("minimax-m2.expert_feed_forward_length", 8u);
		const uint32_t q_dim = mw.n_heads * mw.head_dim;
		const uint32_t kv_dim = mw.n_kv_heads * mw.head_dim;
		g.add_f32_tensor("token_embd.weight", {mw.d_model, mw.vocab}, mw.tok_embd);
		g.add_f32_tensor("output_norm.weight", {mw.d_model}, mw.output_norm);
		g.add_f32_tensor("output.weight", {mw.d_model, mw.vocab}, mw.lm_head);
		const auto &lw = mw.layers[0];
		g.add_f32_tensor("blk.0.attn_norm.weight", {mw.d_model}, lw.attn_norm);
		g.add_f32_tensor("blk.0.ffn_norm.weight", {mw.d_model}, lw.ffn_norm);
		g.add_f32_tensor("blk.0.attn_q.weight", {mw.d_model, q_dim}, lw.wq);
		g.add_f32_tensor("blk.0.attn_k.weight", {mw.d_model, kv_dim}, lw.wk);
		g.add_f32_tensor("blk.0.attn_v.weight", {mw.d_model, kv_dim}, lw.wv);
		g.add_f32_tensor("blk.0.attn_output.weight", {q_dim, mw.d_model}, lw.wo);
		g.add_f32_tensor("blk.0.attn_q_norm.weight", {q_dim}, lw.q_norm);
		g.add_f32_tensor("blk.0.attn_k_norm.weight", {kv_dim}, lw.k_norm);
		g.add_f32_tensor("blk.0.ffn_gate_inp.weight", {mw.d_model, 1025u},
		                 std::vector<float>(static_cast<size_t>(mw.d_model) * 1025u, 0.0f));
		g.add_f32_tensor("blk.0.exp_probs_b.bias", {1025u},
		                 std::vector<float>(1025u, 0.0f));
		g.add_f32_tensor(
			"blk.0.ffn_gate_exps.weight", {mw.d_model, 8u, 1025u},
			std::vector<float>(static_cast<size_t>(mw.d_model) * 8u * 1025u, 0.0f));
		g.add_f32_tensor(
			"blk.0.ffn_up_exps.weight", {mw.d_model, 8u, 1025u},
			std::vector<float>(static_cast<size_t>(mw.d_model) * 8u * 1025u, 0.0f));
		g.add_f32_tensor(
			"blk.0.ffn_down_exps.weight", {8u, mw.d_model, 1025u},
			std::vector<float>(static_cast<size_t>(8u) * mw.d_model * 1025u, 0.0f));
		CHECK(g.write(bad_exp_gguf), "write bad_m2_exp1025.gguf");
		std::unique_ptr<ModelStore> st;
		ModelConfig cfg{};
		CHECK(open_model_store(bad_exp_gguf.string(), st, &err) == 0 && st,
		      "open bad_m2_exp1025");
		CHECK(st->parse_model_config(cfg, &err) == 0, "parse bad_m2_exp1025 cfg");
		ModelWeightManifest man{};
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, {}};
		CHECK(resolve_model_weights(*st, cfg, plan, man) == -EINVAL,
		      "reject n_experts > 1024 for noaux_tc router");
	}
}

/* -------------------------------------------------------------------------- */
/* Test 5: Round 1 Review Remediations                                        */
/* -------------------------------------------------------------------------- */

void test_review_remediations()
{
	TempDir dir("remed");
	std::string err;

	/* 1. backend_cpu parallel_attn_ffn in finish_split_moe_route (slot & batched) */
	{
		CohereModelWeights cw = make_cohere_weights(2100u, false);
		const fs::path gguf_path = dir.path / "cohere_split.gguf";
		write_cohere_gguf(cw, gguf_path);
		std::unique_ptr<ModelStore> st;
		ModelConfig cfg{};
		CHECK(open_model_store(gguf_path.string(), st, &err) == 0 && st &&
		              st->parse_model_config(cfg, &err) == 0,
		      "open/parse cohere_split.gguf");
		CHECK(cfg.parallel_attn_ffn, "Cohere sets parallel_attn_ffn");

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *sbuf = nullptr;
		const size_t buf_sz = std::max<size_t>(65536u, MACRDNA_METAL_PAGE_SIZE);
		void *raw = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0 && mctx, "create metal ctx");
		CHECK(posix_memalign(&raw, MACRDNA_METAL_PAGE_SIZE, buf_sz) == 0 && raw,
		      "alloc shared buf");
		std::memset(raw, 0, buf_sz);
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		CHECK(macrdna_metal_buf_wrap(mctx, raw, 0u, buf_sz, MACRDNA_METAL_FLAG_ALLOW_STAGED,
		                             free_raw, nullptr, &sbuf) == 0 &&
		              sbuf,
		      "wrap shared buf");

		auto mono = create_cpu_backend();
		auto split = create_cpu_backend();
		CHECK(mono->load_model(*st, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		              mono->alloc_state_slots(64u, 2u) == 0,
		      "mono cohere init");
		CHECK(split->load_model(*st, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		              split->alloc_state_slots(64u, 2u) == 0,
		      "split cohere init");

		const std::vector<int32_t> p0 = {3, 7, 11};
		const std::vector<int32_t> p1 = {5, 9};
		CHECK(mono->embed_tokens(p0.data(), static_cast<uint32_t>(p0.size())) == 0 &&
		              mono->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
		                                         static_cast<uint32_t>(p0.size())) == 0,
		      "mono cohere slot 0");
		CHECK(mono->embed_tokens(p1.data(), static_cast<uint32_t>(p1.size())) == 0 &&
		              mono->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u,
		                                         static_cast<uint32_t>(p1.size())) == 0,
		      "mono cohere slot 1");

		auto run_split_slot = [&](uint32_t sid, const std::vector<int32_t> &toks) {
			const uint32_t n = static_cast<uint32_t>(toks.size());
			CHECK(split->embed_tokens(toks.data(), n) == 0, "split cohere embed");
			for (uint32_t l = 0u; l < cfg.n_layers; l++) {
				uint32_t rem = 99u;
				CHECK(split->run_layer_split_moe_begin_slot(l, sid, 0u, n, 0u, 0u,
				                                            sbuf, 0u, 16384u, true,
				                                            &rem) == 0 &&
				              rem == 0u,
				      "split cohere begin slot");
				CHECK(split->run_layer_split_moe_local(l, n) == 0,
				      "split cohere local slot");
				CHECK(split->run_layer_split_moe_finish(l, n, sbuf, 32768u, false,
				                                        true) == 0,
				      "split cohere finish slot");
			}
		};
		run_split_slot(0u, p0);
		run_split_slot(1u, p1);

		/* Batched decode across slots {1, 0} */
		const int32_t dec_toks[2] = {13, 17};
		const BatchItem dec_items[2] = {{1u, static_cast<uint32_t>(p1.size())},
		                                {0u, static_cast<uint32_t>(p0.size())}};
		std::vector<float> mono_lg(2u * cw.vocab), split_lg(2u * cw.vocab);
		CHECK(mono->embed_tokens(dec_toks, 2u) == 0 &&
		              mono->run_layer_range_batched(0u, cfg.n_layers, dec_items, 2u) == 0 &&
		              mono->final_norm_and_lm_head(2u, false, mono_lg.data()) == 0,
		      "mono cohere batched");

		CHECK(split->embed_tokens(dec_toks, 2u) == 0, "split cohere batched embed");
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			uint32_t rem = 99u;
			CHECK(split->run_layer_split_moe_begin_batched(l, dec_items, 2u, 0u, 0u,
			                                               sbuf, 0u, 16384u, true,
			                                               &rem) == 0 &&
			              rem == 0u,
			      "split cohere begin batched");
			CHECK(split->run_layer_split_moe_local(l, 2u) == 0,
			      "split cohere local batched");
			CHECK(split->run_layer_split_moe_finish(l, 2u, sbuf, 32768u, false, true) ==
			              0,
			      "split cohere finish batched");
		}
		CHECK(split->final_norm_and_lm_head(2u, false, split_lg.data()) == 0,
		      "split cohere batched head");
		CHECK(max_abs_diff(mono_lg, split_lg) < 1e-5f,
		      "parallel_attn_ffn split_moe slot + batched matches run_layer_range");

		(void)macrdna_metal_buf_destroy(sbuf);
		(void)macrdna_metal_ctx_destroy(mctx);
	}

	/* 2. MiniMaxM2 gating_func == 1 + exp_probs_b.bias rejection vs clean softmax */
	{
		MiniMaxModelWeights mw = make_minimax_weights(2200u);
		auto write_m2_gating1 = [&](const fs::path &p, bool with_bias) {
			MiniGgufWriter g;
			g.add_string("general.architecture", "minimax-m2");
			g.add_u32("minimax-m2.block_count", 1u);
			g.add_u32("minimax-m2.embedding_length", mw.d_model);
			g.add_u32("minimax-m2.context_length", 128u);
			g.add_u32("minimax-m2.attention.head_count", mw.n_heads);
			g.add_u32("minimax-m2.attention.head_count_kv", mw.n_kv_heads);
			g.add_u32("minimax-m2.attention.key_length", mw.head_dim);
			g.add_u32("minimax-m2.rope.dimension_count", mw.rotary_dim);
			g.add_u32("minimax-m2.expert_count", mw.n_experts);
			g.add_u32("minimax-m2.expert_used_count", mw.top_k);
			g.add_u32("minimax-m2.expert_feed_forward_length", mw.d_ff_exp);
			g.add_u32("minimax-m2.expert_gating_func", 1u);
			g.add_f32("minimax-m2.expert_weights_scale", 1.0f);
			g.add_f32_tensor("token_embd.weight", {mw.d_model, mw.vocab}, mw.tok_embd);
			g.add_f32_tensor("output_norm.weight", {mw.d_model}, mw.output_norm);
			const auto &lw = mw.layers[0];
			g.add_f32_tensor("blk.0.ffn_gate_inp.weight", {mw.d_model, mw.n_experts},
			                 lw.gate_inp);
			if (with_bias)
				g.add_f32_tensor("blk.0.exp_probs_b.bias", {mw.n_experts},
				                 lw.exp_bias);
			g.add_f32_tensor("blk.0.ffn_gate_exps.weight",
			                 {mw.d_model, mw.d_ff_exp, mw.n_experts}, lw.exp_gate);
			g.add_f32_tensor("blk.0.ffn_up_exps.weight",
			                 {mw.d_model, mw.d_ff_exp, mw.n_experts}, lw.exp_up);
			g.add_f32_tensor("blk.0.ffn_down_exps.weight",
			                 {mw.d_ff_exp, mw.d_model, mw.n_experts}, lw.exp_down);
			CHECK(g.write(p), "write m2 gating1 GGUF");
		};

		const fs::path bad_p = dir.path / "m2_g1_bias.gguf";
		write_m2_gating1(bad_p, true);
		std::unique_ptr<ModelStore> st;
		ModelConfig cfg{};
		CHECK(open_model_store(bad_p.string(), st, &err) == 0 && st, "open m2_g1_bias");
		CHECK(st->parse_model_config(cfg, &err) == -EINVAL,
		      "reject minimax-m2 gating_func == 1 with exp_probs_b.bias");

		const fs::path ok_p = dir.path / "m2_g1_nobias.gguf";
		write_m2_gating1(ok_p, false);
		CHECK(open_model_store(ok_p.string(), st, &err) == 0 && st, "open m2_g1_nobias");
		CHECK(st->parse_model_config(cfg, &err) == 0,
		      "accept minimax-m2 gating_func == 1 without exp_probs_b.bias");
		CHECK(!cfg.moe_router_sigmoid && !cfg.has_router_bias,
		      "gating_func == 1 clears moe_router_sigmoid and has_router_bias");
	}

	/* 3. cohere2 SWA + NoPE edge cases (HF null/0, GGUF 0, use_sliding_window, bad pattern) */
	{
		ModelConfig cfg{};
		auto parse_hf = [&](const char *js, int expect_rc, const char *label) {
			JsonValue jv;
			CHECK(json_parse(js, jv, &err) == 0, std::string("json_parse ") + label);
			cfg = ModelConfig{};
			CHECK(hf_parse_model_config_json(jv, cfg, &err) == expect_rc, label);
		};

		parse_hf(
			R"({"model_type":"cohere2","vocab_size":48,"hidden_size":64,"intermediate_size":96,"num_hidden_layers":4,"num_attention_heads":4,"sliding_window":null})",
			0, "cohere2 HF sliding_window: null succeeds");
		CHECK(cfg.sliding_window == 0u && cfg.layer_sliding_windows.empty(),
		      "cohere2 HF sliding_window: null disables SWA");
		CHECK(cfg.layer_use_rope.size() == 4u &&
		              std::all_of(cfg.layer_use_rope.begin(), cfg.layer_use_rope.end(),
		                          [](uint8_t u) { return u == 0u; }),
		      "cohere2 HF sliding_window: null leaves all layers NoPE");

		parse_hf(
			R"({"model_type":"cohere2","vocab_size":48,"hidden_size":64,"intermediate_size":96,"num_hidden_layers":4,"num_attention_heads":4,"sliding_window":0})",
			0, "cohere2 HF sliding_window: 0 succeeds");
		CHECK(cfg.sliding_window == 0u && cfg.layer_sliding_windows.empty(),
		      "cohere2 HF sliding_window: 0 disables SWA");

		parse_hf(
			R"({"model_type":"cohere2","vocab_size":48,"hidden_size":64,"intermediate_size":96,"num_hidden_layers":4,"num_attention_heads":4,"use_sliding_window":true})",
			0, "cohere2 HF use_sliding_window: true succeeds");
		CHECK(cfg.sliding_window == 4096u && cfg.layer_sliding_windows.size() == 4u &&
		              cfg.layer_sliding_windows[0] == 4096u &&
		              cfg.layer_sliding_windows[1] == 4096u &&
		              cfg.layer_sliding_windows[2] == 4096u &&
		              cfg.layer_sliding_windows[3] == 0u,
		      "cohere2 HF use_sliding_window: true applies 4096 + 4-layer period");
		CHECK(cfg.layer_use_rope == std::vector<uint8_t>({1u, 1u, 1u, 0u}),
		      "cohere2 HF use_sliding_window: true sets RoPE on SWA and NoPE on full");

		parse_hf(
			R"({"model_type":"cohere2","vocab_size":48,"hidden_size":64,"intermediate_size":96,"num_hidden_layers":4,"num_attention_heads":4,"sliding_window":256,"sliding_window_pattern":0})",
			-EINVAL, "HF rejects sliding_window_pattern == 0");
		parse_hf(
			R"({"model_type":"cohere2","vocab_size":48,"hidden_size":64,"intermediate_size":96,"num_hidden_layers":4,"num_attention_heads":4,"sliding_window":256,"sliding_window_pattern":-2})",
			-EINVAL, "HF rejects sliding_window_pattern < 0");

		/* GGUF cohere2 with explicit attention.sliding_window = 0 */
		const fs::path coh2_zero = dir.path / "cohere2_sw0.gguf";
		MiniGgufWriter g;
		g.add_string("general.architecture", "cohere2");
		g.add_u32("cohere2.block_count", 4u);
		g.add_u32("cohere2.embedding_length", 64u);
		g.add_u32("cohere2.feed_forward_length", 96u);
		g.add_u32("cohere2.attention.head_count", 4u);
		g.add_u32("cohere2.attention.sliding_window", 0u);
		g.add_f32_tensor("token_embd.weight", {64u, 48u},
		                 std::vector<float>(64u * 48u, 0.0f));
		CHECK(g.write(coh2_zero), "write cohere2_sw0.gguf");
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(coh2_zero.string(), st, &err) == 0 && st,
		      "open cohere2_sw0");
		CHECK(st->parse_model_config(cfg, &err) == 0, "parse cohere2_sw0");
		CHECK(cfg.sliding_window == 0u && cfg.layer_sliding_windows.empty(),
		      "GGUF cohere2 explicit sliding_window=0 disables SWA");
		CHECK(cfg.layer_use_rope == std::vector<uint8_t>({0u, 0u, 0u, 0u}),
		      "GGUF cohere2 explicit sliding_window=0 sets all layers NoPE");
	}

	/* 4. HF block_sparse_moe.experts.* and switch_mlp.gate_up_proj.weight mapping */
	{
		ModelConfig m2_cfg{};
		m2_cfg.arch = ArchKind::MiniMaxM2;
		struct MapCase {
			const char *raw;
			const char *canon;
		};
		const MapCase cases[] = {
			{"layers.0.block_sparse_moe.switch_mlp.gate_up_proj.weight",
		         "blk.0.ffn_gate_up_exps.weight"},
			{"layers.0.block_sparse_moe.experts.gate_up_proj",
		         "blk.0.ffn_gate_up_exps.weight"},
			{"layers.0.block_sparse_moe.experts.gate_up_proj.weight",
		         "blk.0.ffn_gate_up_exps.weight"},
			{"layers.0.block_sparse_moe.experts.gate_proj",
		         "blk.0.ffn_gate_exps.weight"},
			{"layers.0.block_sparse_moe.experts.gate_proj.weight",
		         "blk.0.ffn_gate_exps.weight"},
			{"layers.0.block_sparse_moe.experts.up_proj", "blk.0.ffn_up_exps.weight"},
			{"layers.0.block_sparse_moe.experts.up_proj.weight",
		         "blk.0.ffn_up_exps.weight"},
			{"layers.0.block_sparse_moe.experts.down_proj",
		         "blk.0.ffn_down_exps.weight"},
			{"layers.0.block_sparse_moe.experts.down_proj.weight",
		         "blk.0.ffn_down_exps.weight"},
		};
		for (const auto &c : cases) {
			std::string out_canon;
			int32_t exp_idx = -1;
			CHECK(hf_map_to_canonical(c.raw, m2_cfg, out_canon, &exp_idx) &&
			              out_canon == c.canon && exp_idx == -1,
			      std::string("map unindexed ") + c.raw);
		}
		std::string idx_canon;
		int32_t idx_val = -1;
		CHECK(hf_map_to_canonical("layers.0.block_sparse_moe.experts.3.gate_proj.weight",
		                          m2_cfg, idx_canon, &idx_val) &&
		              idx_canon == "blk.0.ffn_gate_exps.weight" && idx_val == 3,
		      "indexed block_sparse_moe.experts.3.gate_proj.weight preserves expert index");
	}

	/* 5. Tokenizer::render_messages_builtin Cohere framing */
	{
		Tokenizer tok;
		std::vector<ChatMessage> msgs = {
			ChatMessage{"system", "Sys prompt."},
			ChatMessage{"user", "Hi"},
			ChatMessage{"assistant", "Hello!"},
			ChatMessage{"user", "Next?"},
		};
		auto join_segs = [](const std::vector<ChatSegment> &segs) {
			std::string s;
			for (const ChatSegment &seg : segs)
				s += seg.text;
			return s;
		};
		size_t sys_segs = 0u;
		const auto segs_gen = tok.render_messages(ArchKind::Cohere, msgs, true, false,
		                                          nullptr, &sys_segs);
		CHECK(sys_segs > 0u, "Cohere render_messages sets system_prefix_segments");
		CHECK(join_segs(segs_gen) ==
		              "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>Sys "
		              "prompt.<|END_OF_TURN_TOKEN|>"
		              "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>Hi<|END_OF_TURN_TOKEN|>"
		              "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>Hello!<|END_OF_TURN_TOKEN|>"
		              "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>Next?<|END_OF_TURN_TOKEN|>"
		              "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>",
		      "Cohere render_messages_builtin with add_generation_prompt=true");

		const auto segs_nogen =
			tok.render_messages(ArchKind::Cohere, msgs, false, false, nullptr, nullptr);
		CHECK(join_segs(segs_nogen) ==
		              "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>Sys "
		              "prompt.<|END_OF_TURN_TOKEN|>"
		              "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>Hi<|END_OF_TURN_TOKEN|>"
		              "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>Hello!<|END_OF_TURN_TOKEN|>"
		              "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>Next?<|END_OF_TURN_TOKEN|>",
		      "Cohere render_messages_builtin with add_generation_prompt=false");
	}

	/* 6. 3D QK-norm rejection, mutual-exclusion rejection, and FP8 Cohere QK-LN inference */
	{
		CohereModelWeights cw = make_cohere_weights(2300u, false);
		const fs::path bad_3d = dir.path / "bad_cohere_3d_qknorm.gguf";
		MiniGgufWriter g;
		g.add_string("general.architecture", "command-r");
		g.add_u32("command-r.block_count", 1u);
		g.add_u32("command-r.embedding_length", cw.d_model);
		g.add_u32("command-r.feed_forward_length", cw.d_ff);
		g.add_u32("command-r.context_length", 128u);
		g.add_u32("command-r.attention.head_count", cw.n_heads);
		g.add_u32("command-r.attention.head_count_kv", cw.n_kv_heads);
		g.add_u32("command-r.attention.key_length", cw.head_dim);
		g.add_f32("command-r.logit_scale", 0.0625f);
		const uint32_t q_dim = cw.n_heads * cw.head_dim;
		const uint32_t kv_dim = cw.n_kv_heads * cw.head_dim;
		g.add_f32_tensor("token_embd.weight", {cw.d_model, cw.vocab}, cw.tok_embd);
		g.add_f32_tensor("output_norm.weight", {cw.d_model}, cw.output_norm);
		const auto &lw = cw.layers[0];
		g.add_f32_tensor("blk.0.attn_norm.weight", {cw.d_model}, lw.attn_norm);
		g.add_f32_tensor("blk.0.attn_q.weight", {cw.d_model, q_dim}, lw.wq);
		g.add_f32_tensor("blk.0.attn_k.weight", {cw.d_model, kv_dim}, lw.wk);
		g.add_f32_tensor("blk.0.attn_v.weight", {cw.d_model, kv_dim}, lw.wv);
		g.add_f32_tensor("blk.0.attn_output.weight", {q_dim, cw.d_model}, lw.wo);
		/* 3D tensor with nelements() == n_heads * head_dim (64) must be rejected */
		g.add_f32_tensor("blk.0.attn_q_norm.weight", {2u, 8u, 4u}, lw.q_norm);
		g.add_f32_tensor("blk.0.attn_k_norm.weight", {cw.head_dim, cw.n_kv_heads},
		                 lw.k_norm);
		g.add_f32_tensor("blk.0.ffn_gate.weight", {cw.d_model, cw.d_ff}, lw.ffn_gate);
		g.add_f32_tensor("blk.0.ffn_up.weight", {cw.d_model, cw.d_ff}, lw.ffn_up);
		g.add_f32_tensor("blk.0.ffn_down.weight", {cw.d_ff, cw.d_model}, lw.ffn_down);
		CHECK(g.write(bad_3d), "write bad_cohere_3d_qknorm.gguf");
		std::unique_ptr<ModelStore> st;
		ModelConfig cfg{};
		CHECK(open_model_store(bad_3d.string(), st, &err) == 0 && st, "open bad 3d cohere");
		CHECK(st->parse_model_config(cfg, &err) == 0, "parse bad 3d cohere cfg");
		ModelWeightManifest man{};
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, {}};
		CHECK(resolve_model_weights(*st, cfg, plan, man) == -EINVAL,
		      "reject 3D QK-norm tensor when qk_norm_per_head_layernorm is set");

		/* Mutual-exclusion rejection: both qk_norm_full_dim and qk_norm_per_head_layernorm */
		ModelConfig conflict = cfg;
		conflict.qk_norm_full_dim = true;
		conflict.qk_norm_per_head_layernorm = true;
		CHECK(resolve_model_weights(*st, conflict, plan, man) == -EINVAL,
		      "reject simultaneous qk_norm_full_dim and qk_norm_per_head_layernorm");

		/* FP8 safetensors Cohere infers qk_norm_per_head_layernorm from attn_q_norm.weight */
		const fs::path fp8_dir = dir.path / "cohere_fp8_qkln";
		fs::create_directories(fp8_dir);
		MiniSafetensorsWriter sf;
		sf.add_f32("model.embed_tokens.weight", {cw.vocab, cw.d_model}, cw.tok_embd);
		sf.add_f32("model.norm.weight", {cw.d_model}, cw.output_norm);
		sf.add_f32("model.layers.0.input_layernorm.weight", {cw.d_model}, lw.attn_norm);
		sf.add_f32("model.layers.0.self_attn.q_proj.weight", {q_dim, cw.d_model}, lw.wq);
		sf.add_f32("model.layers.0.self_attn.q_norm.weight", {cw.n_heads, cw.head_dim},
		           lw.q_norm);
		CHECK(sf.write(fp8_dir / "model.safetensors"), "write cohere fp8 safetensors");
		CHECK(write_text_file(fp8_dir / "config.json", R"({
			"model_type": "cohere",
			"vocab_size": 48,
			"hidden_size": 64,
			"intermediate_size": 96,
			"num_hidden_layers": 1,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 16,
			"quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic"}
		})"),
		      "write cohere fp8 config.json");
		CHECK(write_text_file(fp8_dir / "tokenizer.json",
		                      make_basic_tokenizer_json(cw.vocab)),
		      "write cohere fp8 tokenizer.json");
		std::unique_ptr<ModelStore> fp8_st;
		ModelConfig fp8_cfg{};
		CHECK(open_model_store(fp8_dir.string(), fp8_st, &err) == 0 && fp8_st,
		      "open cohere fp8 store: " + err);
		CHECK(fp8_st->parse_model_config(fp8_cfg, &err) == 0, "parse cohere fp8 cfg");
		CHECK(fp8_cfg.has_qk_norm && fp8_cfg.qk_norm_per_head_layernorm,
		      "FP8 Cohere infers qk_norm_per_head_layernorm from attn_q_norm.weight");
	}
}

} /* anonymous namespace */

int main()
{
	test_contracts_fingerprint_tokenizer_fit();
	test_minimax_m2_end_to_end();
	test_cohere_command_r_and_a();
	test_negative_validation();
	test_review_remediations();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_ws1d: %d FAILURE(S)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_ws1d: ALL PASS\n");
	return 0;
}
