/*
 * Cinder: tests/test_engine_ws1f_metal.cpp
 *
 * Live Metal vs CpuRefBackend parity for Google Gemma 3n text (AltUp, Laurel,
 * MatFormer per-layer d_ff, Gaussian Top-K activation sparsity, cross-layer KV
 * sharing, stateless token PLE):
 *   1. Synthetic GGUF (F32 and Q8_0), HF text and HF multimodal checkpoints,
 *      altup_correct_scale on/off, sparse and dense layers, non-uniform d_ff,
 *      ple_dim = 8 with an out-of-ple_vocab token ID, and F16 / BF16 / Q8_0 KV
 *      caches: max_abs < 2e-4, cosine > 0.99999 on every logit row and on
 *      extract_last_hidden.
 *   2. Chunked prefill, token-by-token step and 2-slot batched decode on Metal
 *      against the CPU oracle.
 *   3. MTP-free speculative taps are rejected with -ENOTSUP.
 *   4. DualGpuEngine greedy parity: SingleMetal, SingleMetal + PrefixCache,
 *      LayerSplit Metal+CPU / Metal+Metal (valid split only; a split that
 *      separates KV-shared consumers from their producers is rejected),
 *      PrefillDecode.
 */

#include "backend/common/backend.h"
#include "formats/gguf.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_encode.h"
#include "quant/quant_format.h"
#include "runtime/scheduler/scheduler.h"
#include "core/scope_types.h"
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
#include <sstream>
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
		       ("cinder_ws1f_" + std::string(tag) + "_" + std::to_string(::getpid()) + "_" +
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

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return 0.0;
	double dot = 0.0, na = 0.0, nb = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
		na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
		nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
	}
	if (na <= 0.0 || nb <= 0.0)
		return 0.0;
	return dot / std::sqrt(na * nb);
}

bool write_text_file(const fs::path &p, const std::string &text)
{
	std::ofstream f(p, std::ios::binary);
	if (!f)
		return false;
	f.write(text.data(), static_cast<std::streamsize>(text.size()));
	return static_cast<bool>(f);
}

/* Minimal GGUF v3 writer supporting F32 and Q8_0 tensors + metadata arrays. */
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
		uint32_t ggml_type = 0u; /* 0 = F32, 8 = Q8_0 */
		std::vector<uint8_t> bytes;
	};

	static void append_u8(std::vector<uint8_t> &b, uint8_t v)
	{
		b.push_back(v);
	}
	static void append_u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++)
			b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
	}
	static void append_u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++)
			b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
	}
	static void append_f32(std::vector<uint8_t> &b, float v)
	{
		uint32_t bits = 0u;
		std::memcpy(&bits, &v, 4);
		append_u32(b, bits);
	}
	static void append_str(std::vector<uint8_t> &b, const std::string &s)
	{
		append_u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}

	void add_string(const std::string &k, const std::string &v)
	{
		Kv kv{k, 8u, {}};
		append_str(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		Kv kv{k, 4u, {}};
		append_u32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_f32(const std::string &k, float v)
	{
		Kv kv{k, 6u, {}};
		append_f32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_bool(const std::string &k, bool v)
	{
		Kv kv{k, 7u, {}};
		append_u8(kv.payload, v ? 1u : 0u);
		kvs_.push_back(std::move(kv));
	}
	void add_u32_array(const std::string &k, const std::vector<uint32_t> &vals)
	{
		Kv kv{k, 9u, {}};
		append_u32(kv.payload, 4u);
		append_u64(kv.payload, vals.size());
		for (uint32_t v : vals)
			append_u32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_bool_array(const std::string &k, const std::vector<bool> &vals)
	{
		Kv kv{k, 9u, {}};
		append_u32(kv.payload, 7u);
		append_u64(kv.payload, vals.size());
		for (bool v : vals)
			append_u8(kv.payload, v ? 1u : 0u);
		kvs_.push_back(std::move(kv));
	}
	void add_f32_array(const std::string &k, const std::vector<float> &vals)
	{
		Kv kv{k, 9u, {}};
		append_u32(kv.payload, 6u);
		append_u64(kv.payload, vals.size());
		for (float v : vals)
			append_f32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_str_array(const std::string &k, const std::vector<std::string> &vals)
	{
		Kv kv{k, 9u, {}};
		append_u32(kv.payload, 8u);
		append_u64(kv.payload, vals.size());
		for (const auto &s : vals)
			append_str(kv.payload, s);
		kvs_.push_back(std::move(kv));
	}

	void add_tensor_f32(const std::string &name, const std::vector<uint64_t> &dims,
	                    const std::vector<float> &data)
	{
		Tensor t;
		t.name = name;
		t.dims = dims;
		t.ggml_type = 0u;
		t.bytes.resize(data.size() * sizeof(float));
		std::memcpy(t.bytes.data(), data.data(), t.bytes.size());
		tensors_.push_back(std::move(t));
	}

	void add_tensor_q8_0(const std::string &name, const std::vector<uint64_t> &dims,
	                     const std::vector<float> &data)
	{
		Tensor t;
		t.name = name;
		t.dims = dims;
		t.ggml_type = 8u; /* GGML_TYPE_Q8_0 */
		const uint64_t row_w = dims[0];
		const uint64_t n_rows = data.size() / row_w;
		const size_t row_b = (row_w / 32u) * 34u;
		t.bytes.resize(n_rows * row_b);
		for (uint64_t r = 0u; r < n_rows; r++) {
			quant_encode_row_ggml(GgmlType::Q8_0, data.data() + r * row_w,
			                      static_cast<uint32_t>(row_w),
			                      t.bytes.data() + r * row_b);
		}
		tensors_.push_back(std::move(t));
	}

	bool write(const fs::path &path) const
	{
		std::vector<uint8_t> hdr;
		hdr.push_back('G');
		hdr.push_back('G');
		hdr.push_back('U');
		hdr.push_back('F');
		append_u32(hdr, 3u);
		append_u64(hdr, tensors_.size());
		append_u64(hdr, kvs_.size());
		for (const auto &kv : kvs_) {
			append_str(hdr, kv.key);
			append_u32(hdr, kv.type);
			hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
		}
		uint64_t cur_off = 0u;
		for (const auto &t : tensors_) {
			append_str(hdr, t.name);
			append_u32(hdr, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				append_u64(hdr, d);
			append_u32(hdr, t.ggml_type);
			append_u64(hdr, cur_off);
			cur_off = (cur_off + t.bytes.size() + 31ull) & ~31ull;
		}
		while ((hdr.size() & 31u) != 0u)
			hdr.push_back(0u);

		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(hdr.data()),
		        static_cast<std::streamsize>(hdr.size()));
		for (const auto &t : tensors_) {
			f.write(reinterpret_cast<const char *>(t.bytes.data()),
			        static_cast<std::streamsize>(t.bytes.size()));
			const size_t pad = ((t.bytes.size() + 31u) & ~31u) - t.bytes.size();
			for (size_t i = 0u; i < pad; i++) {
				char z = 0;
				f.write(&z, 1);
			}
		}
		return static_cast<bool>(f);
	}

private:
	std::vector<Kv> kvs_;
	std::vector<Tensor> tensors_;
};

/* Minimal Safetensors writer (F32). */
class MiniSafetensorsWriter
{
public:
	struct Entry {
		std::string name;
		std::vector<uint64_t> shape; /* HF order [rows, cols] */
		std::vector<float> data;
	};

	void add_f32(const std::string &name, const std::vector<uint64_t> &shape,
	             const std::vector<float> &data)
	{
		entries_.push_back({name, shape, data});
	}

	bool write(const fs::path &path) const
	{
		std::string json = "{";
		uint64_t off = 0u;
		for (size_t i = 0u; i < entries_.size(); i++) {
			const auto &e = entries_[i];
			const uint64_t nb = e.data.size() * sizeof(float);
			if (i > 0u)
				json += ",";
			json += "\"" + e.name + "\":{\"dtype\":\"F32\",\"shape\":[";
			for (size_t j = 0u; j < e.shape.size(); j++) {
				if (j > 0u)
					json += ",";
				json += std::to_string(e.shape[j]);
			}
			json += "],\"data_offsets\":[" + std::to_string(off) + "," +
			        std::to_string(off + nb) + "]}";
			off += nb;
		}
		json += "}";

		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		const uint64_t hlen = json.size();
		f.write(reinterpret_cast<const char *>(&hlen), 8);
		f.write(json.data(), static_cast<std::streamsize>(json.size()));
		for (const auto &e : entries_) {
			f.write(reinterpret_cast<const char *>(e.data.data()),
			        static_cast<std::streamsize>(e.data.size() * sizeof(float)));
		}
		return static_cast<bool>(f);
	}

private:
	std::vector<Entry> entries_;
};

std::string make_gemma3n_tokenizer_json(uint32_t vocab_size)
{
	std::string j = R"({"version":"1.0","model":{"type":"BPE","vocab":{)";
	for (uint32_t i = 0u; i < vocab_size; i++) {
		if (i > 0u)
			j += ",";
		std::string tok;
		if (i == 0u)
			tok = "<pad>";
		else if (i == 1u)
			tok = "<eos>";
		else if (i == 2u)
			tok = "<bos>";
		else if (i == 3u)
			tok = "<start_of_turn>";
		else if (i == 4u)
			tok = "<end_of_turn>";
		else
			tok = "t" + std::to_string(i);
		j += "\"" + tok + "\":" + std::to_string(i);
	}
	j += R"(},"merges":[]},"added_tokens":[)";
	j += R"({"id":0,"content":"<pad>","special":true},)";
	j += R"({"id":1,"content":"<eos>","special":true},)";
	j += R"({"id":2,"content":"<bos>","special":true},)";
	j += R"({"id":3,"content":"<start_of_turn>","special":true},)";
	j += R"({"id":4,"content":"<end_of_turn>","special":true}]})";
	return j;
}

struct Gemma3nSynthSpec {
	uint32_t vocab_size = 32u;
	uint32_t vocab_ple = 24u;
	uint32_t d_model = 32u;
	uint32_t ple_dim = 8u;
	uint32_t n_heads = 2u;
	uint32_t n_kv_heads = 1u;
	uint32_t head_dim = 16u;
	uint32_t sliding_window = 4u;
	uint32_t altup_num_inputs = 4u;
	uint32_t altup_active_idx = 0u;
	bool altup_correct_scale = true;
	uint32_t laurel_rank = 8u;
	uint32_t num_kv_shared_layers = 2u;
	float final_softcap = 30.0f;
	std::vector<bool> is_swa = {true, false, true, false};
	std::vector<uint32_t> d_ff = {64u, 48u, 32u, 48u};
	std::vector<float> sparsity = {0.95f, 0.90f, 0.0f, 0.0f};
	bool q8_weights = false;
	bool q8_embd =
		false; /* GGUF token_embd as Q8_0 (HeadScreen requires a block-quant lm_head) */
	bool multimodal_hf = false;
};

struct Gemma3nSynthWeights {
	std::vector<float> tok_embd;
	std::vector<float> output_norm;
	std::vector<float> ple_tok_embd;   /* [vocab_ple, n_layers * ple_dim] */
	std::vector<float> ple_model_proj; /* [n_layers * ple_dim, d_model] */
	std::vector<float> ple_proj_norm;  /* [ple_dim] */
	std::vector<std::vector<float>> altup_proj;
	std::vector<std::vector<float>> altup_unembd_proj;

	struct Layer {
		std::vector<float> attn_norm, attn_post_norm, ffn_norm, ffn_post_norm;
		std::vector<float> wq, wk, wv, wo, q_norm, k_norm;
		std::vector<float> ffn_gate, ffn_up, ffn_down;
		std::vector<float> inp_gate, proj, post_norm;
		std::vector<float> altup_correct_coef, altup_correct_scale, altup_predict_coef;
		std::vector<float> altup_router, altup_router_norm;
		std::vector<float> laurel_l, laurel_r, laurel_post_norm;
	};
	std::vector<Layer> layers;
};

Gemma3nSynthWeights make_synth_weights(const Gemma3nSynthSpec &s, uint32_t seed_base)
{
	const uint32_t L = static_cast<uint32_t>(s.is_swa.size());
	const uint32_t p = s.altup_num_inputs;
	const uint32_t first_shared = L - s.num_kv_shared_layers;

	Gemma3nSynthWeights w;
	uint32_t sd = seed_base;
	w.tok_embd = det_weights(static_cast<size_t>(s.vocab_size) * s.d_model, sd++, 0.12f);
	w.output_norm = det_pos_weights(s.d_model, sd++);
	if (s.ple_dim > 0u) {
		w.ple_tok_embd =
			det_weights(static_cast<size_t>(s.vocab_ple) * L * s.ple_dim, sd++, 0.10f);
		w.ple_model_proj =
			det_weights(static_cast<size_t>(L) * s.ple_dim * s.d_model, sd++, 0.10f);
		w.ple_proj_norm = det_pos_weights(s.ple_dim, sd++);
	}
	w.altup_proj.resize(p - 1u);
	w.altup_unembd_proj.resize(p - 1u);
	for (uint32_t k = 0u; k < p - 1u; k++) {
		w.altup_proj[k] =
			det_weights(static_cast<size_t>(s.d_model) * s.d_model, sd++, 0.12f);
		w.altup_unembd_proj[k] =
			det_weights(static_cast<size_t>(s.d_model) * s.d_model, sd++, 0.12f);
	}

	w.layers.resize(L);
	for (uint32_t l = 0u; l < L; l++) {
		auto &lw = w.layers[l];
		const uint32_t q_dim = s.n_heads * s.head_dim;
		const uint32_t kv_dim = s.n_kv_heads * s.head_dim;
		const uint32_t dff = s.d_ff[l];

		lw.attn_norm = det_pos_weights(s.d_model, sd++);
		lw.attn_post_norm = det_pos_weights(s.d_model, sd++);
		lw.ffn_norm = det_pos_weights(s.d_model, sd++);
		lw.ffn_post_norm = det_pos_weights(s.d_model, sd++);
		lw.wq = det_weights(static_cast<size_t>(q_dim) * s.d_model, sd++, 0.12f);
		lw.wo = det_weights(static_cast<size_t>(s.d_model) * q_dim, sd++, 0.12f);
		lw.q_norm = det_pos_weights(s.head_dim, sd++);
		if (l < first_shared) {
			lw.wk = det_weights(static_cast<size_t>(kv_dim) * s.d_model, sd++, 0.12f);
			lw.wv = det_weights(static_cast<size_t>(kv_dim) * s.d_model, sd++, 0.12f);
			lw.k_norm = det_pos_weights(s.head_dim, sd++);
		}
		lw.ffn_gate = det_weights(static_cast<size_t>(dff) * s.d_model, sd++, 0.12f);
		lw.ffn_up = det_weights(static_cast<size_t>(dff) * s.d_model, sd++, 0.12f);
		lw.ffn_down = det_weights(static_cast<size_t>(s.d_model) * dff, sd++, 0.12f);

		if (s.ple_dim > 0u) {
			lw.inp_gate = det_weights(static_cast<size_t>(s.ple_dim) * s.d_model, sd++,
			                          0.12f);
			lw.proj = det_weights(static_cast<size_t>(s.d_model) * s.ple_dim, sd++,
			                      0.12f);
			lw.post_norm = det_pos_weights(s.d_model, sd++);
		}
		lw.altup_correct_coef = det_weights(static_cast<size_t>(p) * p, sd++, 0.25f);
		if (s.altup_correct_scale)
			lw.altup_correct_scale = det_pos_weights(s.d_model, sd++, 0.5f, 1.5f);
		lw.altup_predict_coef = det_weights(static_cast<size_t>(p) * p * p, sd++, 0.20f);
		lw.altup_router = det_weights(static_cast<size_t>(p) * s.d_model, sd++, 0.25f);
		lw.altup_router_norm = det_pos_weights(s.d_model, sd++);

		lw.laurel_l =
			det_weights(static_cast<size_t>(s.laurel_rank) * s.d_model, sd++, 0.14f);
		lw.laurel_r =
			det_weights(static_cast<size_t>(s.d_model) * s.laurel_rank, sd++, 0.14f);
		lw.laurel_post_norm = det_pos_weights(s.d_model, sd++);
	}
	return w;
}

bool write_gemma3n_gguf(const fs::path &out_path, const Gemma3nSynthSpec &s,
                        const Gemma3nSynthWeights &w)
{
	const uint32_t L = static_cast<uint32_t>(s.is_swa.size());
	const uint32_t p = s.altup_num_inputs;
	const uint32_t first_shared = L - s.num_kv_shared_layers;

	MiniGgufWriter g;
	g.add_string("general.architecture", "gemma3n");
	g.add_u32("gemma3n.context_length", 256u);
	g.add_u32("gemma3n.embedding_length", s.d_model);
	g.add_u32("gemma3n.block_count", L);
	g.add_u32_array("gemma3n.feed_forward_length", s.d_ff);
	g.add_u32("gemma3n.attention.head_count", s.n_heads);
	g.add_u32("gemma3n.attention.head_count_kv", s.n_kv_heads);
	g.add_u32("gemma3n.attention.key_length", s.head_dim);
	g.add_u32("gemma3n.attention.value_length", s.head_dim);
	g.add_f32("gemma3n.attention.layer_norm_rms_epsilon", 1e-6f);
	g.add_f32("gemma3n.rope.freq_base", 1000000.0f);
	g.add_f32("gemma3n.rope.freq_base_swa", 10000.0f);
	g.add_u32("gemma3n.attention.sliding_window", s.sliding_window);
	g.add_bool_array("gemma3n.attention.sliding_window_pattern", s.is_swa);
	g.add_u32("gemma3n.attention.shared_kv_layers", s.num_kv_shared_layers);
	if (s.final_softcap >= 0.0f)
		g.add_f32("gemma3n.final_logit_softcapping", s.final_softcap);
	g.add_u32("gemma3n.altup.num_inputs", p);
	g.add_u32("gemma3n.altup.active_idx", s.altup_active_idx);
	if (s.ple_dim > 0u)
		g.add_u32("gemma3n.embedding_length_per_layer_input", s.ple_dim);

	std::vector<float> sp_scales(L);
	for (uint32_t l = 0u; l < L; l++)
		sp_scales[l] = (s.sparsity[l] > 0.0f) ? normal_icdf_f32(s.sparsity[l])
		                                      : -std::numeric_limits<float>::infinity();
	g.add_f32_array("gemma3n.activation_sparsity_scale", sp_scales);

	std::vector<std::string> toks(s.vocab_size);
	for (uint32_t i = 0u; i < s.vocab_size; i++) {
		if (i == 0u)
			toks[i] = "<pad>";
		else if (i == 1u)
			toks[i] = "<eos>";
		else if (i == 2u)
			toks[i] = "<bos>";
		else
			toks[i] = "t" + std::to_string(i);
	}
	g.add_string("tokenizer.ggml.model", "llama");
	g.add_str_array("tokenizer.ggml.tokens", toks);
	g.add_u32("tokenizer.ggml.bos_token_id", 2u);
	g.add_u32("tokenizer.ggml.eos_token_id", 1u);

	auto add_mat = [&](const std::string &name, uint64_t in_d, uint64_t out_d,
	                   const std::vector<float> &vals) {
		if (s.q8_weights && (in_d % 32u) == 0u)
			g.add_tensor_q8_0(name, {in_d, out_d}, vals);
		else
			g.add_tensor_f32(name, {in_d, out_d}, vals);
	};

	if (s.q8_embd)
		g.add_tensor_q8_0("token_embd.weight", {s.d_model, s.vocab_size}, w.tok_embd);
	else
		g.add_tensor_f32("token_embd.weight", {s.d_model, s.vocab_size}, w.tok_embd);
	g.add_tensor_f32("output_norm.weight", {s.d_model}, w.output_norm);

	/* Stack altup_proj / altup_unembd_proj to 3D [d_model, d_model, p - 1], matching llama.cpp. */
	std::vector<float> ap_cat, au_cat;
	for (uint32_t k = 0u; k < p - 1u; k++) {
		ap_cat.insert(ap_cat.end(), w.altup_proj[k].begin(), w.altup_proj[k].end());
		au_cat.insert(au_cat.end(), w.altup_unembd_proj[k].begin(),
		              w.altup_unembd_proj[k].end());
	}
	g.add_tensor_f32("altup_proj.weight", {s.d_model, s.d_model, p - 1u}, ap_cat);
	g.add_tensor_f32("altup_unembd_proj.weight", {s.d_model, s.d_model, p - 1u}, au_cat);

	if (s.ple_dim > 0u) {
		/* Pad per_layer_token_embd from vocab_ple to vocab_size with zeros (matching convert_hf_to_gguf.py). */
		std::vector<float> ple_padded(static_cast<size_t>(s.vocab_size) * L * s.ple_dim,
		                              0.0f);
		std::memcpy(ple_padded.data(), w.ple_tok_embd.data(),
		            w.ple_tok_embd.size() * sizeof(float));
		g.add_tensor_f32("per_layer_token_embd.weight",
		                 {static_cast<uint64_t>(L) * s.ple_dim, s.vocab_size}, ple_padded);
		g.add_tensor_f32("per_layer_model_proj.weight",
		                 {s.d_model, static_cast<uint64_t>(L) * s.ple_dim},
		                 w.ple_model_proj);
		g.add_tensor_f32("per_layer_proj_norm.weight", {s.ple_dim}, w.ple_proj_norm);
	}

	for (uint32_t l = 0u; l < L; l++) {
		const std::string pfx = "blk." + std::to_string(l) + ".";
		const auto &lw = w.layers[l];
		const uint32_t q_dim = s.n_heads * s.head_dim;
		const uint32_t kv_dim = s.n_kv_heads * s.head_dim;
		const uint32_t dff = s.d_ff[l];

		g.add_tensor_f32(pfx + "attn_norm.weight", {s.d_model}, lw.attn_norm);
		g.add_tensor_f32(pfx + "attn_post_norm.weight", {s.d_model}, lw.attn_post_norm);
		g.add_tensor_f32(pfx + "ffn_norm.weight", {s.d_model}, lw.ffn_norm);
		g.add_tensor_f32(pfx + "ffn_post_norm.weight", {s.d_model}, lw.ffn_post_norm);
		add_mat(pfx + "attn_q.weight", s.d_model, q_dim, lw.wq);
		add_mat(pfx + "attn_output.weight", q_dim, s.d_model, lw.wo);
		g.add_tensor_f32(pfx + "attn_q_norm.weight", {s.head_dim}, lw.q_norm);
		if (l < first_shared) {
			add_mat(pfx + "attn_k.weight", s.d_model, kv_dim, lw.wk);
			add_mat(pfx + "attn_v.weight", s.d_model, kv_dim, lw.wv);
			g.add_tensor_f32(pfx + "attn_k_norm.weight", {s.head_dim}, lw.k_norm);
		}
		add_mat(pfx + "ffn_gate.weight", s.d_model, dff, lw.ffn_gate);
		add_mat(pfx + "ffn_up.weight", s.d_model, dff, lw.ffn_up);
		add_mat(pfx + "ffn_down.weight", dff, s.d_model, lw.ffn_down);

		if (s.ple_dim > 0u) {
			add_mat(pfx + "inp_gate.weight", s.d_model, s.ple_dim, lw.inp_gate);
			g.add_tensor_f32(pfx + "proj.weight", {s.ple_dim, s.d_model}, lw.proj);
			g.add_tensor_f32(pfx + "post_norm.weight", {s.d_model}, lw.post_norm);
		}
		g.add_tensor_f32(pfx + "altup_correct_coef.weight", {p, p}, lw.altup_correct_coef);
		if (s.altup_correct_scale)
			g.add_tensor_f32(pfx + "altup_correct_scale.weight", {s.d_model},
			                 lw.altup_correct_scale);
		g.add_tensor_f32(pfx + "altup_predict_coef.weight", {p, p * p},
		                 lw.altup_predict_coef);
		add_mat(pfx + "altup_router.weight", s.d_model, p, lw.altup_router);
		g.add_tensor_f32(pfx + "altup_router_norm.weight", {s.d_model},
		                 lw.altup_router_norm);
		add_mat(pfx + "laurel_l.weight", s.d_model, s.laurel_rank, lw.laurel_l);
		g.add_tensor_f32(pfx + "laurel_r.weight", {s.laurel_rank, s.d_model}, lw.laurel_r);
		g.add_tensor_f32(pfx + "laurel_post_norm.weight", {s.d_model}, lw.laurel_post_norm);
	}
	return g.write(out_path);
}

bool write_gemma3n_hf_dir(const fs::path &dir, const Gemma3nSynthSpec &s,
                          const Gemma3nSynthWeights &w)
{
	const uint32_t L = static_cast<uint32_t>(s.is_swa.size());
	const uint32_t p = s.altup_num_inputs;
	const uint32_t first_shared = L - s.num_kv_shared_layers;

	std::ostringstream tc;
	tc << "{\"model_type\":\"gemma3n_text\",";
	tc << "\"vocab_size\":" << s.vocab_size << ",";
	tc << "\"vocab_size_per_layer_input\":" << s.vocab_ple << ",";
	tc << "\"hidden_size\":" << s.d_model << ",";
	tc << "\"hidden_size_per_layer_input\":" << s.ple_dim << ",";
	tc << "\"num_hidden_layers\":" << L << ",";
	tc << "\"num_attention_heads\":" << s.n_heads << ",";
	tc << "\"num_key_value_heads\":" << s.n_kv_heads << ",";
	tc << "\"head_dim\":" << s.head_dim << ",";
	tc << "\"max_position_embeddings\":256,";
	tc << "\"rms_norm_eps\":1e-6,";
	tc << "\"sliding_window\":" << s.sliding_window << ",";
	tc << "\"num_kv_shared_layers\":" << s.num_kv_shared_layers << ",";
	tc << "\"final_logit_softcapping\":" << s.final_softcap << ",";
	tc << "\"altup_num_inputs\":" << p << ",";
	tc << "\"altup_active_idx\":" << s.altup_active_idx << ",";
	tc << "\"altup_correct_scale\":" << (s.altup_correct_scale ? "true" : "false") << ",";
	tc << "\"laurel_rank\":" << s.laurel_rank << ",";
	tc << "\"tie_word_embeddings\":true,";
	tc << "\"rope_parameters\":{\"full_attention\":{\"rope_type\":\"default\","
	      "\"rope_theta\":1000000.0},\"sliding_attention\":{\"rope_type\":\"default\","
	      "\"rope_theta\":10000.0}},";
	tc << "\"intermediate_size\":[";
	for (uint32_t l = 0u; l < L; l++)
		tc << (l ? "," : "") << s.d_ff[l];
	tc << "],\"layer_types\":[";
	for (uint32_t l = 0u; l < L; l++)
		tc << (l ? "," : "")
		   << (s.is_swa[l] ? "\"sliding_attention\"" : "\"full_attention\"");
	tc << "],\"activation_sparsity_pattern\":[";
	for (uint32_t l = 0u; l < L; l++)
		tc << (l ? "," : "") << s.sparsity[l];
	tc << "]}";

	std::string cfg_json;
	if (s.multimodal_hf) {
		cfg_json =
			std::string("{\"model_type\":\"gemma3n\",\"text_config\":") + tc.str() +
			",\"vision_config\":{\"model_type\":\"gemma3n_vision\",\"hidden_size\":16}"
			",\"audio_config\":{\"model_type\":\"gemma3n_audio\",\"hidden_size\":16}}";
	} else {
		cfg_json = tc.str();
	}
	if (!write_text_file(dir / "config.json", cfg_json))
		return false;
	if (!write_text_file(dir / "tokenizer.json", make_gemma3n_tokenizer_json(s.vocab_size)))
		return false;

	const std::string mpfx = s.multimodal_hf ? "model.language_model." : "model.";
	MiniSafetensorsWriter sw;
	sw.add_f32(mpfx + "embed_tokens.weight", {s.vocab_size, s.d_model}, w.tok_embd);
	sw.add_f32(mpfx + "norm.weight", {s.d_model}, w.output_norm);
	if (s.ple_dim > 0u) {
		sw.add_f32(mpfx + "embed_tokens_per_layer.weight",
		           {s.vocab_ple, static_cast<uint64_t>(L) * s.ple_dim}, w.ple_tok_embd);
		sw.add_f32(mpfx + "per_layer_model_projection.weight",
		           {static_cast<uint64_t>(L) * s.ple_dim, s.d_model}, w.ple_model_proj);
		sw.add_f32(mpfx + "per_layer_projection_norm.weight", {s.ple_dim}, w.ple_proj_norm);
	}
	for (uint32_t k = 0u; k < p - 1u; k++) {
		sw.add_f32(mpfx + "altup_projections." + std::to_string(k) + ".weight",
		           {s.d_model, s.d_model}, w.altup_proj[k]);
		sw.add_f32(mpfx + "altup_unembed_projections." + std::to_string(k) + ".weight",
		           {s.d_model, s.d_model}, w.altup_unembd_proj[k]);
	}
	for (uint32_t l = 0u; l < L; l++) {
		const std::string lp = mpfx + "layers." + std::to_string(l) + ".";
		const auto &lw = w.layers[l];
		const uint32_t q_dim = s.n_heads * s.head_dim;
		const uint32_t kv_dim = s.n_kv_heads * s.head_dim;
		const uint32_t dff = s.d_ff[l];

		sw.add_f32(lp + "input_layernorm.weight", {s.d_model}, lw.attn_norm);
		sw.add_f32(lp + "post_attention_layernorm.weight", {s.d_model}, lw.attn_post_norm);
		sw.add_f32(lp + "pre_feedforward_layernorm.weight", {s.d_model}, lw.ffn_norm);
		sw.add_f32(lp + "post_feedforward_layernorm.weight", {s.d_model}, lw.ffn_post_norm);
		sw.add_f32(lp + "self_attn.q_proj.weight", {q_dim, s.d_model}, lw.wq);
		sw.add_f32(lp + "self_attn.o_proj.weight", {s.d_model, q_dim}, lw.wo);
		sw.add_f32(lp + "self_attn.q_norm.weight", {s.head_dim}, lw.q_norm);
		if (l < first_shared) {
			sw.add_f32(lp + "self_attn.k_proj.weight", {kv_dim, s.d_model}, lw.wk);
			sw.add_f32(lp + "self_attn.v_proj.weight", {kv_dim, s.d_model}, lw.wv);
			sw.add_f32(lp + "self_attn.k_norm.weight", {s.head_dim}, lw.k_norm);
		}
		sw.add_f32(lp + "mlp.gate_proj.weight", {dff, s.d_model}, lw.ffn_gate);
		sw.add_f32(lp + "mlp.up_proj.weight", {dff, s.d_model}, lw.ffn_up);
		sw.add_f32(lp + "mlp.down_proj.weight", {s.d_model, dff}, lw.ffn_down);
		if (s.ple_dim > 0u) {
			sw.add_f32(lp + "per_layer_input_gate.weight", {s.ple_dim, s.d_model},
			           lw.inp_gate);
			sw.add_f32(lp + "per_layer_projection.weight", {s.d_model, s.ple_dim},
			           lw.proj);
			sw.add_f32(lp + "post_per_layer_input_norm.weight", {s.d_model},
			           lw.post_norm);
		}
		sw.add_f32(lp + "altup.correction_coefs.weight", {p, p}, lw.altup_correct_coef);
		if (s.altup_correct_scale) {
			/* HF stores altup.correct_output_scale WITHOUT `.weight` suffix. */
			sw.add_f32(lp + "altup.correct_output_scale", {s.d_model},
			           lw.altup_correct_scale);
		}
		sw.add_f32(lp + "altup.prediction_coefs.weight", {p * p, p}, lw.altup_predict_coef);
		sw.add_f32(lp + "altup.modality_router.weight", {p, s.d_model}, lw.altup_router);
		sw.add_f32(lp + "altup.router_norm.weight", {s.d_model}, lw.altup_router_norm);
		sw.add_f32(lp + "laurel.linear_left.weight", {s.laurel_rank, s.d_model},
		           lw.laurel_l);
		sw.add_f32(lp + "laurel.linear_right.weight", {s.d_model, s.laurel_rank},
		           lw.laurel_r);
		sw.add_f32(lp + "laurel.post_laurel_norm.weight", {s.d_model}, lw.laurel_post_norm);
	}

	if (s.multimodal_hf) {
		/* Dummy vision/audio tensors that must be cleanly stripped during text load. */
		std::vector<float> dummy(16u, 0.5f);
		sw.add_f32("model.vision_tower.timm_model.conv_stem.weight", {4u, 4u}, dummy);
		sw.add_f32("model.audio_tower.conformer.0.ffw.weight", {4u, 4u}, dummy);
		sw.add_f32("model.embed_vision.embedding.weight", {4u, 4u}, dummy);
		sw.add_f32("model.embed_audio.embedding.weight", {4u, 4u}, dummy);
	}

	return sw.write(dir / "model.safetensors");
}

constexpr float kTolAbs = 2e-4f;
constexpr double kTolCos = 0.99999;

struct Worst {
	float max_abs = 0.0f;
	double min_cos = 1.0;
} g_worst;

/* Compares one tensor pair, prints the metrics, folds them into the global worst case. */
void expect_parity(const std::string &label, const std::vector<float> &ref,
                   const std::vector<float> &got, float tol_abs = kTolAbs, double tol_cos = kTolCos)
{
	const float ma = max_abs_diff(ref, got);
	const double cs = cosine_sim(ref, got);
	double signal = 0.0;
	for (float v : ref)
		signal = std::max(signal, static_cast<double>(std::fabs(v)));
	std::printf("  %-64s max_abs=%.3e cos=%.8f (|ref|max=%.3f)\n", label.c_str(), ma, cs,
	            signal);
	CHECK(signal > 1e-2, label + ": reference vanishes (" + std::to_string(signal) + ")");
	CHECK(ma < tol_abs, label + ": max_abs " + std::to_string(ma));
	CHECK(cs > tol_cos, label + ": cosine " + std::to_string(cs));
	g_worst.max_abs = std::max(g_worst.max_abs, ma);
	g_worst.min_cos = std::min(g_worst.min_cos, cs);
}

bool open_model(const fs::path &path, std::unique_ptr<ModelStore> &store, ModelConfig &cfg)
{
	std::string err;
	if (open_model_store(path.string(), store, &err) != 0 || !store ||
	    store->parse_model_config(cfg, &err) != 0) {
		std::fprintf(stderr, "[FAIL] open %s: %s\n", path.c_str(), err.c_str());
		g_failures++;
		return false;
	}
	return true;
}

bool load_backend(ComputeBackend &be, const ModelStore &store, const ModelConfig &cfg,
                  uint32_t slots, KvCacheType kt)
{
	if (be.load_model(store, cfg, 0u, cfg.n_layers, true, true) != 0)
		return false;
	KvPoolConfig kv{};
	kv.max_slots = slots;
	kv.max_seq_len = 64u;
	kv.kv_type_k = kt;
	kv.kv_type_v = kt;
	kv.prefill_chunk = 16u;
	return be.alloc_state_paged(kv) == 0;
}

/* Runs `toks` on `slot` starting at `pos` as one chunk (PLE rows, embed, layers). */
bool run_chunk(ComputeBackend &be, const ModelConfig &cfg, uint32_t slot, const int32_t *toks,
               uint32_t pos, uint32_t n)
{
	BatchItem bi{slot, pos + n - 1u};
	if (be.reserve_batch_kv_blocks(&bi, 1u) != 0)
		return false;
	if (cfg.needs_ple_tokens() && be.set_ple_tokens_slot(slot, toks, pos, n) != 0)
		return false;
	return be.embed_tokens(toks, n) == 0 &&
	       be.run_layer_range_slot(0u, cfg.n_layers, slot, pos, n) == 0;
}

/* Prefill on slot 0 in chunks of `chunk` tokens, then all-row logits (and the extract_last_hidden rows). */
bool run_prefill(ComputeBackend &be, const ModelConfig &cfg, const std::vector<int32_t> &toks,
                 uint32_t chunk, std::vector<float> &logits, std::vector<float> *hidden)
{
	const uint32_t n = static_cast<uint32_t>(toks.size());
	logits.assign(static_cast<size_t>(n) * cfg.vocab_size, 0.0f);
	if (hidden)
		hidden->assign(static_cast<size_t>(n) * cfg.d_model, 0.0f);
	for (uint32_t off = 0u; off < n; off += chunk) {
		const uint32_t m = std::min(chunk, n - off);
		if (!run_chunk(be, cfg, 0u, toks.data() + off, off, m))
			return false;
		if (be.final_norm_and_lm_head(
			    m, false, logits.data() + static_cast<size_t>(off) * cfg.vocab_size) !=
		    0)
			return false;
		if (hidden && be.extract_last_hidden(m, hidden->data() + static_cast<size_t>(off) *
		                                                                 cfg.d_model) != 0)
			return false;
	}
	return true;
}

/* One token per call from position 0: logits row t. */
bool run_steps(ComputeBackend &be, const ModelConfig &cfg, uint32_t slot,
               const std::vector<int32_t> &toks, std::vector<float> &logits)
{
	logits.assign(toks.size() * cfg.vocab_size, 0.0f);
	for (uint32_t t = 0u; t < toks.size(); t++) {
		if (!run_chunk(be, cfg, slot, &toks[t], t, 1u))
			return false;
		if (be.final_norm_and_lm_head(
			    1u, true, logits.data() + static_cast<size_t>(t) * cfg.vocab_size) != 0)
			return false;
	}
	return true;
}

/* CPU vs Metal on one checkpoint: whole-prompt prefill, chunked prefill, step decode, extract_last_hidden. */
void expect_model_parity(const std::string &label, const fs::path &path,
                         KvCacheType kt = KvCacheType::F16, float tol_abs = kTolAbs,
                         double tol_cos = kTolCos)
{
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
	if (!open_model(path, store, cfg))
		return;
	CHECK(cfg.is_gemma3n() && cfg.has_altup() && cfg.has_laurel(),
	      label + ": parsed as Gemma 3n AltUp/Laurel");
	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl, label + ": create backends");
	if (!cpu || !mtl)
		return;
	CHECK(mtl->kind() == BackendKind::Metal, label + ": Metal backend kind");
	CHECK(load_backend(*cpu, *store, cfg, 2u, kt), label + ": CPU load");
	CHECK(load_backend(*mtl, *store, cfg, 2u, kt), label + ": Metal load");

	/* Token 27 is >= vocab_ple (24) and < vocab (32): PLE rows must be zero on both backends. */
	const std::vector<int32_t> prompt = {2, 5, 11, 27, 7, 19, 3};
	std::vector<float> lc, lm, hc, hm;
	CHECK(run_prefill(*cpu, cfg, prompt, 16u, lc, &hc), label + ": CPU prefill");
	CHECK(run_prefill(*mtl, cfg, prompt, 16u, lm, &hm), label + ": Metal prefill");
	expect_parity(label + " prefill logits (all rows)", lc, lm, tol_abs, tol_cos);
	expect_parity(label + " extract_last_hidden", hc, hm, tol_abs, tol_cos);

	/* Chunked prefill on Metal continues across chunk boundaries (SWA ring + KV sharing). */
	std::vector<float> lm_chunk;
	auto mtl2 = create_metal_backend(nullptr);
	CHECK(mtl2 && load_backend(*mtl2, *store, cfg, 2u, kt), label + ": Metal reload");
	if (mtl2) {
		CHECK(run_prefill(*mtl2, cfg, prompt, 3u, lm_chunk, nullptr),
		      label + ": Metal chunked prefill");
		expect_parity(label + " chunked(3) prefill vs CPU", lc, lm_chunk, tol_abs, tol_cos);
		std::vector<float> steps;
		CHECK(run_steps(*mtl2, cfg, 1u, prompt, steps), label + ": Metal step decode");
		expect_parity(label + " step decode vs CPU prefill", lc, steps, tol_abs, tol_cos);
		expect_parity(label + " step decode vs Metal prefill", lm, steps, tol_abs, tol_cos);
	}
}

/* Two slots decoded in one batched call vs the same slots decoded solo, and vs CPU solo. */
void expect_batched_parity(const std::string &label, const fs::path &path)
{
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
	if (!open_model(path, store, cfg))
		return;
	const std::vector<int32_t> p0 = {2, 6, 13, 27};
	const std::vector<int32_t> p1 = {2, 9, 17, 4, 21};
	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl && load_backend(*cpu, *store, cfg, 4u, KvCacheType::F16) &&
	              load_backend(*mtl, *store, cfg, 4u, KvCacheType::F16),
	      label + ": load");
	if (!cpu || !mtl)
		return;

	auto prefix = [&](ComputeBackend &be, uint32_t slot, const std::vector<int32_t> &p) {
		const uint32_t n = static_cast<uint32_t>(p.size() - 1u);
		return run_chunk(be, cfg, slot, p.data(), 0u, n);
	};
	CHECK(prefix(*cpu, 0u, p0) && prefix(*cpu, 1u, p1), label + ": CPU prefix");
	CHECK(prefix(*mtl, 0u, p0) && prefix(*mtl, 1u, p1), label + ": Metal prefix");

	const int32_t last[2] = {p0.back(), p1.back()};
	const uint32_t pos0 = static_cast<uint32_t>(p0.size() - 1u);
	const uint32_t pos1 = static_cast<uint32_t>(p1.size() - 1u);
	const BatchItem items[2] = {{0u, pos0}, {1u, pos1}};

	/* CPU solo reference */
	std::vector<float> cpu0(cfg.vocab_size), cpu1(cfg.vocab_size);
	CHECK(run_chunk(*cpu, cfg, 0u, &last[0], pos0, 1u) &&
	              cpu->final_norm_and_lm_head(1u, true, cpu0.data()) == 0 &&
	              run_chunk(*cpu, cfg, 1u, &last[1], pos1, 1u) &&
	              cpu->final_norm_and_lm_head(1u, true, cpu1.data()) == 0,
	      label + ": CPU solo decode");

	/* Metal batched decode: slots 0 and 1 in one call */
	std::vector<float> bl(2u * cfg.vocab_size);
	CHECK(mtl->reserve_batch_kv_blocks(items, 2u) == 0 &&
	              mtl->set_ple_tokens_batched(items, last, 2u) == 0 &&
	              mtl->embed_tokens(last, 2u) == 0 &&
	              mtl->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0 &&
	              mtl->final_norm_and_lm_head(2u, false, bl.data()) == 0,
	      label + ": Metal batched decode");
	const std::vector<float> b0(bl.begin(), bl.begin() + cfg.vocab_size),
		b1(bl.begin() + cfg.vocab_size, bl.end());
	expect_parity(label + " batched slot0 vs CPU solo", cpu0, b0);
	expect_parity(label + " batched slot1 vs CPU solo", cpu1, b1);

	/* Metal solo decode on duplicated slots 2/3 restored from the same prefixes */
	CHECK(prefix(*mtl, 2u, p0) && prefix(*mtl, 3u, p1), label + ": Metal prefix (dup slots)");
	std::vector<float> m0(cfg.vocab_size), m1(cfg.vocab_size);
	CHECK(run_chunk(*mtl, cfg, 2u, &last[0], pos0, 1u) &&
	              mtl->final_norm_and_lm_head(1u, true, m0.data()) == 0 &&
	              run_chunk(*mtl, cfg, 3u, &last[1], pos1, 1u) &&
	              mtl->final_norm_and_lm_head(1u, true, m1.data()) == 0,
	      label + ": Metal solo decode");
	expect_parity(label + " batched slot0 vs Metal solo", m0, b0);
	expect_parity(label + " batched slot1 vs Metal solo", m1, b1);
}

void test_metal_parity_matrix()
{
	TempDir td("metal_parity");
	Gemma3nSynthSpec spec{};
	const Gemma3nSynthWeights weights = make_synth_weights(spec, 1337u);

	const fs::path gguf = td.path / "g3n.gguf", q8 = td.path / "g3n_q8.gguf";
	const fs::path hf = td.path / "hf_text", mm = td.path / "hf_mm";
	fs::create_directories(hf);
	fs::create_directories(mm);
	CHECK(write_gemma3n_gguf(gguf, spec, weights), "write GGUF");
	Gemma3nSynthSpec qspec = spec;
	qspec.q8_weights = true;
	CHECK(write_gemma3n_gguf(q8, qspec, weights), "write Q8_0 GGUF");
	CHECK(write_gemma3n_hf_dir(hf, spec, weights), "write HF text");
	Gemma3nSynthSpec mspec = spec;
	mspec.multimodal_hf = true;
	CHECK(write_gemma3n_hf_dir(mm, mspec, weights), "write HF multimodal");

	std::printf("--- Gemma 3n Metal vs CPU: checkpoint formats ---\n");
	expect_model_parity("GGUF F32", gguf);
	expect_model_parity("GGUF Q8_0", q8);
	expect_model_parity("HF text", hf);
	expect_model_parity("HF multimodal", mm);

	std::printf("--- Gemma 3n Metal vs CPU: KV cache dtypes ---\n");
	expect_model_parity("HF text KV bf16", hf, KvCacheType::BF16);
	{
		/* Q8_0 KV groups span 32 elements, so this variant uses head_dim = 32. */
		Gemma3nSynthSpec ks = spec;
		ks.head_dim = 32u;
		const Gemma3nSynthWeights kw = make_synth_weights(ks, 2468u);
		const fs::path kh = td.path / "hf_kv_q8";
		fs::create_directories(kh);
		CHECK(write_gemma3n_hf_dir(kh, ks, kw), "write head_dim=32 HF text");
		expect_model_parity("HF text head_dim=32 KV q8_0", kh, KvCacheType::Q8_0);
	}

	std::printf("--- Gemma 3n Metal vs CPU: altup_correct_scale=false ---\n");
	{
		Gemma3nSynthSpec ns = spec;
		ns.altup_correct_scale = false;
		const Gemma3nSynthWeights nw = make_synth_weights(ns, 5151u);
		const fs::path ng = td.path / "noscale.gguf", nh = td.path / "noscale_hf";
		fs::create_directories(nh);
		CHECK(write_gemma3n_gguf(ng, ns, nw) && write_gemma3n_hf_dir(nh, ns, nw),
		      "write noscale checkpoints");
		expect_model_parity("GGUF F32 no correct_scale", ng);
		expect_model_parity("HF text no correct_scale", nh);
	}

	std::printf("--- Gemma 3n Metal vs CPU: all-dense / no-PLE / p=2 corner ---\n");
	{
		Gemma3nSynthSpec ds = spec;
		ds.sparsity = {0.0f, 0.0f, 0.0f, 0.0f};
		ds.ple_dim = 0u;
		ds.altup_num_inputs = 2u;
		ds.altup_active_idx = 1u;
		const Gemma3nSynthWeights dw = make_synth_weights(ds, 777u);
		const fs::path dh = td.path / "dense_hf";
		fs::create_directories(dh);
		CHECK(write_gemma3n_hf_dir(dh, ds, dw), "write dense/no-PLE/p=2 HF");
		expect_model_parity("HF text dense, ple_dim=0, p=2, active_idx=1", dh);
	}

	std::printf("--- Gemma 3n Metal: batched vs solo (2 slots) ---\n");
	expect_batched_parity("HF text", hf);
	expect_batched_parity("GGUF F32", gguf);

	std::printf("--- Gemma 3n Metal: speculative taps rejected ---\n");
	{
		std::unique_ptr<ModelStore> store;
		ModelConfig cfg{};
		if (open_model(hf, store, cfg)) {
			auto mtl = create_metal_backend(nullptr);
			CHECK(mtl && load_backend(*mtl, *store, cfg, 1u, KvCacheType::F16),
			      "load for tap check");
			if (mtl)
				CHECK(mtl->set_hidden_tap_layers({0u}) == -ENOTSUP,
				      "AltUp trunk rejects hidden taps with -ENOTSUP on Metal");
		}
	}
}

/* ========================================================================== */
/* Larger dimensions, multimodal seams, wide verify batches, Scope steering    */
/* ========================================================================== */

/* d_model = 256 / head_dim = 64 / d_ff 384..512 exercise the 256-thread, multi-pass kernel loops. */
void test_large_dim_parity()
{
	TempDir td("metal_large");
	Gemma3nSynthSpec spec{};
	spec.d_model = 256u;
	spec.ple_dim = 32u;
	spec.n_heads = 4u;
	spec.n_kv_heads = 2u;
	spec.head_dim = 64u;
	spec.laurel_rank = 16u;
	spec.d_ff = {384u, 512u, 384u, 512u};
	const Gemma3nSynthWeights weights = make_synth_weights(spec, 4242u);
	const fs::path hf = td.path / "hf_large", gguf = td.path / "large.gguf";
	fs::create_directories(hf);
	CHECK(write_gemma3n_hf_dir(hf, spec, weights) && write_gemma3n_gguf(gguf, spec, weights),
	      "write large-dim checkpoints");
	std::printf("--- Gemma 3n Metal vs CPU: d_model=256 head_dim=64 d_ff=384/512 ---\n");
	expect_model_parity("large HF text", hf);
	expect_model_parity("large GGUF F32", gguf);
}

bool run_chunk_inject(ComputeBackend &be, const ModelConfig &cfg, const int32_t *toks, uint32_t n,
                      const uint32_t *rows, const float *emb, uint32_t n_rows)
{
	BatchItem bi{0u, n - 1u};
	if (be.reserve_batch_kv_blocks(&bi, 1u) != 0)
		return false;
	if (cfg.needs_ple_tokens() && be.set_ple_tokens_slot(0u, toks, 0u, n) != 0)
		return false;
	return be.embed_tokens(toks, n) == 0 &&
	       be.inject_token_embeddings(n, rows, emb, n_rows) == 0 &&
	       be.run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n) == 0;
}

void test_multimodal_and_head_seams()
{
	TempDir td("metal_seams");
	Gemma3nSynthSpec spec{};
	spec.q8_embd = true;
	/* HeadScreen needs d_model % 128 == 0. */
	spec.d_model = 128u;
	spec.ple_dim = 16u;
	spec.n_heads = 4u;
	spec.n_kv_heads = 2u;
	spec.head_dim = 32u;
	spec.d_ff = {128u, 96u, 64u, 96u};
	const Gemma3nSynthWeights weights = make_synth_weights(spec, 6161u);
	const fs::path gguf = td.path / "seams.gguf";
	CHECK(write_gemma3n_gguf(gguf, spec, weights), "write seams GGUF");
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
	if (!open_model(gguf, store, cfg))
		return;
	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl, "seams: create backends");
	if (!cpu || !mtl)
		return;
	mtl->set_head_screen_mode(HeadScreenMode::On);
	CHECK(load_backend(*cpu, *store, cfg, 2u, KvCacheType::F16), "seams: CPU load");
	CHECK(load_backend(*mtl, *store, cfg, 2u, KvCacheType::F16), "seams: Metal load");
	mtl->prepare_head_screen(0u);

	std::printf("--- Gemma 3n Metal vs CPU: inject_token_embeddings ---\n");
	const std::vector<int32_t> toks = {2, 5, 11, 7, 19};
	const uint32_t n = static_cast<uint32_t>(toks.size());
	const uint32_t rows[2] = {1u, 3u};
	const std::vector<float> emb = det_weights(2u * cfg.d_model, 31337u, 0.5f);
	{
		std::vector<float> hc(static_cast<size_t>(n) * cfg.d_model), hm = hc;
		CHECK(cpu->embed_tokens(toks.data(), n) == 0 &&
		              cpu->inject_token_embeddings(n, rows, emb.data(), 2u) == 0 &&
		              cpu->extract_last_hidden(n, hc.data()) == 0,
		      "inject: CPU embed+inject+extract");
		CHECK(mtl->embed_tokens(toks.data(), n) == 0 &&
		              mtl->inject_token_embeddings(n, rows, emb.data(), 2u) == 0 &&
		              mtl->extract_last_hidden(n, hm.data()) == 0,
		      "inject: Metal embed+inject+extract");
		expect_parity("inject_token_embeddings -> extract_last_hidden", hc, hm);
		std::vector<float> lc(static_cast<size_t>(n) * cfg.vocab_size), lm = lc;
		CHECK(run_chunk_inject(*cpu, cfg, toks.data(), n, rows, emb.data(), 2u) &&
		              cpu->final_norm_and_lm_head(n, false, lc.data()) == 0,
		      "inject: CPU layers+head");
		CHECK(run_chunk_inject(*mtl, cfg, toks.data(), n, rows, emb.data(), 2u) &&
		              mtl->final_norm_and_lm_head(n, false, lm.data()) == 0,
		      "inject: Metal layers+head");
		expect_parity("inject_token_embeddings -> layers -> logits", lc, lm);
	}

	std::printf("--- Gemma 3n Metal vs CPU: collapse_hc_hidden ---\n");
	{
		const uint32_t nr = 5u;
		const std::vector<float> res =
			det_weights(static_cast<size_t>(nr) * cfg.residual_dim(), 8080u, 0.6f);
		std::vector<float> oc(static_cast<size_t>(nr) * cfg.d_model), om = oc;
		auto *cpu_scope = cpu->scope_capability();
		auto *mtl_scope = mtl->scope_capability();
		CHECK(cpu_scope != nullptr && mtl_scope != nullptr, "ScopeCapability");
		CHECK(cpu_scope->collapse_hc_hidden(res.data(), nr, oc.data()) == 0,
		      "collapse: CPU");
		CHECK(mtl_scope->collapse_hc_hidden(res.data(), nr, om.data()) == 0,
		      "collapse: Metal");
		expect_parity("collapse_hc_hidden (AltUp unembed)", oc, om);
	}

	std::printf("--- Gemma 3n Metal vs CPU: final_norm_and_lm_head_topk ---\n");
	{
		const std::vector<int32_t> pr = {2, 9, 4, 13};
		const uint32_t pn = static_cast<uint32_t>(pr.size());
		CHECK(run_chunk(*cpu, cfg, 1u, pr.data(), 0u, pn) &&
		              run_chunk(*mtl, cfg, 1u, pr.data(), 0u, pn),
		      "topk: prefill both");
		std::vector<float> full(cfg.vocab_size);
		CHECK(cpu->final_norm_and_lm_head(pn, true, full.data()) == 0, "topk: CPU logits");
		const uint32_t k = 8u;
		CompactLogitRow row{};
		const int rc = mtl->final_norm_and_lm_head_topk(pn, true, k, &row);
		CHECK(rc == 0, "topk: Metal returned " + std::to_string(rc));
		if (rc == 0) {
			std::vector<uint32_t> order(cfg.vocab_size);
			for (uint32_t i = 0u; i < cfg.vocab_size; i++)
				order[i] = i;
			std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
				return full[a] != full[b] ? full[a] > full[b] : a < b;
			});
			CHECK(row.count == k, "topk: count");
			std::vector<float> ref_l(k), got_l(k);
			bool ids_ok = row.count == k;
			for (uint32_t i = 0u; i < k && ids_ok; i++) {
				ref_l[i] = full[order[i]];
				got_l[i] = row.logits[i];
				ids_ok = ids_ok && row.ids[i] == static_cast<int32_t>(order[i]);
			}
			CHECK(ids_ok, "topk: ids match CPU full-logit ordering");
			expect_parity("final_norm_and_lm_head_topk logits", ref_l, got_l);
		}
	}
}

/* n = 24 items (4 slots x 6 consecutive positions) in one verify batch (> kMaxBatchSlots) with PLE. */
void test_wide_verify_batch()
{
	TempDir td("metal_wide");
	Gemma3nSynthSpec spec{};
	const Gemma3nSynthWeights weights = make_synth_weights(spec, 9191u);
	const fs::path hf = td.path / "hf_wide";
	fs::create_directories(hf);
	CHECK(write_gemma3n_hf_dir(hf, spec, weights), "write wide HF");
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
	if (!open_model(hf, store, cfg))
		return;
	constexpr uint32_t kSlots = 4u, kPerSlot = 6u, N = kSlots * kPerSlot;
	static_assert(N > kMaxBatchSlots, "regression needs more items than kMaxBatchSlots");
	CHECK(cfg.needs_ple_tokens() && model_supports_verify_batched(cfg),
	      "wide: PLE model supports multi-token verify");
	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl && load_backend(*cpu, *store, cfg, kSlots, KvCacheType::F16) &&
	              load_backend(*mtl, *store, cfg, kSlots, KvCacheType::F16),
	      "wide: load");
	if (!cpu || !mtl)
		return;
	std::vector<BatchItem> items(N);
	std::vector<int32_t> toks(N);
	for (uint32_t s = 0u; s < kSlots; s++) {
		const uint32_t plen = 1u + s;
		std::vector<int32_t> pre(plen);
		for (uint32_t j = 0u; j < plen; j++)
			pre[j] = static_cast<int32_t>(2u + ((s * 5u + j * 7u) % 28u));
		CHECK(run_chunk(*cpu, cfg, s, pre.data(), 0u, plen) &&
		              run_chunk(*mtl, cfg, s, pre.data(), 0u, plen),
		      "wide: prefix slot " + std::to_string(s));
		for (uint32_t j = 0u; j < kPerSlot; j++) {
			const uint32_t i = s * kPerSlot + j;
			items[i] = {s, plen + j};
			toks[i] = static_cast<int32_t>(3u + ((i * 11u + 1u) % 27u));
		}
	}
	auto verify = [&](ComputeBackend &be, std::vector<float> &out) {
		out.assign(static_cast<size_t>(N) * cfg.vocab_size, 0.0f);
		return be.reserve_batch_kv_blocks(items.data(), N) == 0 &&
		       be.set_ple_tokens_batched(items.data(), toks.data(), N) == 0 &&
		       be.embed_tokens(toks.data(), N) == 0 &&
		       be.run_layer_range_verify_batched(0u, cfg.n_layers, items.data(), N) == 0 &&
		       be.final_norm_and_lm_head(N, false, out.data()) == 0;
	};
	std::printf("--- Gemma 3n Metal vs CPU: 24-item verify batch with PLE ---\n");
	std::vector<float> lc, lm;
	CHECK(verify(*cpu, lc), "wide: CPU verify");
	CHECK(verify(*mtl, lm), "wide: Metal verify (n > kMaxBatchSlots)");
	expect_parity("24-item batched verify logits", lc, lm);
	const std::vector<float> lc_plain = lc;

	/* Masked path: a few items disable the PLE lookup. */
	scope::ScopePlan off{};
	off.disable_lookup = true;
	off.steer_signature = 1u;
	std::vector<const scope::ScopePlan *> plans(N, nullptr);
	for (uint32_t i : {3u, 17u, 23u})
		plans[i] = &off;
	auto *cpu_scope = cpu->scope_capability();
	auto *mtl_scope = mtl->scope_capability();
	CHECK(cpu_scope != nullptr && mtl_scope != nullptr, "ScopeCapability");
	cpu_scope->set_scope_context_batched(plans.data(), nullptr, N);
	mtl_scope->set_scope_context_batched(plans.data(), nullptr, N);
	CHECK(verify(*cpu, lc), "wide: CPU masked verify");
	CHECK(verify(*mtl, lm), "wide: Metal masked verify");
	expect_parity("24-item batched verify logits (3 PLE lookups disabled)", lc, lm);
	CHECK(max_abs_diff(lc_plain, lc) > 1e-3f,
	      "wide: disable_lookup visibly changes CPU logits");
	cpu_scope->set_scope_context_batched(nullptr, nullptr, 0u);
	mtl_scope->set_scope_context_batched(nullptr, nullptr, 0u);
}

scope::SteerOp make_steer_op(uint32_t layer, uint32_t d, uint32_t unit_a, uint32_t unit_b,
                             uint32_t seed, int64_t only_at_pos)
{
	scope::SteerOp op;
	op.layer = layer;
	op.only_at_pos = only_at_pos;
	op.remove_basis.assign(2u, std::vector<float>(d, 0.0f));
	op.remove_basis[0][unit_a] = 1.0f;
	op.remove_basis[1][unit_b] = 1.0f;
	op.add_vec = det_weights(d, seed, 1.5f);
	return op;
}

/* Multi-token Scope steering on an AltUp trunk: per-row stride must be p * d_model. */
void test_scope_steering_multi_token()
{
	TempDir td("metal_steer");
	Gemma3nSynthSpec spec{};
	const Gemma3nSynthWeights weights = make_synth_weights(spec, 7373u);
	const fs::path hf = td.path / "hf_steer";
	fs::create_directories(hf);
	CHECK(write_gemma3n_hf_dir(hf, spec, weights), "write steer HF");
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
	if (!open_model(hf, store, cfg))
		return;
	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl && load_backend(*cpu, *store, cfg, 4u, KvCacheType::F16) &&
	              load_backend(*mtl, *store, cfg, 4u, KvCacheType::F16),
	      "steer: load");
	if (!cpu || !mtl)
		return;
	const uint32_t d = cfg.d_model;

	scope::ScopePlan plan{};
	plan.steer_signature = 7u;
	plan.steer_ops.push_back(make_steer_op(1u, d, 3u, 9u, 55u, -1));
	plan.steer_ops.push_back(make_steer_op(2u, d, 0u, 20u, 56u, -1));

	std::printf("--- Gemma 3n Metal vs CPU: multi-token Scope steering (AltUp) ---\n");
	const std::vector<int32_t> toks = {2, 5, 11, 7};
	const uint32_t n = static_cast<uint32_t>(toks.size());
	std::vector<float> lc, lm, lu;
	auto *cpu_scope = cpu->scope_capability();
	auto *mtl_scope = mtl->scope_capability();
	CHECK(cpu_scope != nullptr && mtl_scope != nullptr, "ScopeCapability");
	CHECK(run_prefill(*cpu, cfg, toks, 16u, lu, nullptr), "steer: CPU unsteered");
	cpu_scope->set_scope_context(&plan, nullptr);
	mtl_scope->set_scope_context(&plan, nullptr);
	CHECK(run_prefill(*cpu, cfg, toks, 16u, lc, nullptr), "steer: CPU steered prefill");
	CHECK(run_prefill(*mtl, cfg, toks, 16u, lm, nullptr), "steer: Metal steered prefill");
	CHECK(max_abs_diff(lu, lc) > 1e-2f, "steer: steering visibly changes CPU logits");
	expect_parity("steered prefill logits (n_tokens=4)", lc, lm);
	cpu_scope->set_scope_context(nullptr, nullptr);
	mtl_scope->set_scope_context(nullptr, nullptr);

	/* Batched decode: 4 slots, distinct per-slot plans (one only_at_pos-gated, one unsteered). */
	scope::ScopePlan plan_b{};
	plan_b.steer_signature = 8u;
	plan_b.steer_ops.push_back(make_steer_op(0u, d, 1u, 5u, 77u, -1));
	plan_b.steer_ops.push_back(make_steer_op(3u, d, 2u, 6u, 78u, 3));
	const scope::ScopePlan *plans[4] = {&plan, nullptr, &plan, &plan_b};
	const std::vector<int32_t> prefix = {2, 8, 14};
	for (uint32_t s = 0u; s < 4u; s++) {
		CHECK(run_chunk(*cpu, cfg, s, prefix.data(), 0u, 3u) &&
		              run_chunk(*mtl, cfg, s, prefix.data(), 0u, 3u),
		      "steer: batched prefix");
	}
	const BatchItem items[4] = {{0u, 3u}, {1u, 3u}, {2u, 3u}, {3u, 3u}};
	const int32_t last[4] = {6, 10, 17, 22};
	auto decode = [&](ComputeBackend &be, std::vector<float> &out) {
		out.assign(4u * cfg.vocab_size, 0.0f);
		auto *sc = be.scope_capability();
		if (!sc)
			return false;
		sc->set_scope_context_batched(plans, nullptr, 4u);
		const bool ok = be.reserve_batch_kv_blocks(items, 4u) == 0 &&
		                be.set_ple_tokens_batched(items, last, 4u) == 0 &&
		                be.embed_tokens(last, 4u) == 0 &&
		                be.run_layer_range_batched(0u, cfg.n_layers, items, 4u) == 0 &&
		                be.final_norm_and_lm_head(4u, false, out.data()) == 0;
		sc->set_scope_context_batched(nullptr, nullptr, 0u);
		return ok;
	};
	CHECK(decode(*cpu, lc), "steer: CPU batched decode");
	CHECK(decode(*mtl, lm), "steer: Metal batched decode");
	expect_parity("steered batched decode logits (4 slots)", lc, lm);
	(void)n;
}

/* ========================================================================== */
/* DualGpuEngine                                                               */
/* ========================================================================== */

bool engine_run(const fs::path &model, ExecMode mode, GpuChoice first, GpuChoice second,
                bool prefix_cache, uint32_t split_layer, std::vector<int32_t> &out,
                const std::vector<int32_t> &prompt, const std::string &label)
{
	DualGpuEngine eng;
	EngineOptions opts{};
	opts.model_path = model.string();
	opts.mode = mode;
	opts.first_gpu = first;
	opts.second_gpu = second;
	opts.prefill_gpu = first;
	opts.decode_gpu = second;
	opts.context_len = 64u;
	opts.prefill_chunk = 8u;
	opts.max_batch_size = 2u;
	opts.prefix_cache_slots = prefix_cache ? 4u : 0u;
	opts.temperature = 0.0f;
	if (mode == ExecMode::LayerSplit)
		opts.split_layer = split_layer;
	std::string err;
	int rc = eng.init(opts, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[%s] init failed: %d (%s)\n", label.c_str(), rc, err.c_str());
		return false;
	}
	RunStats st{};
	if (prefix_cache) {
		GenerateRequest req{};
		req.prompt_ids = prompt;
		req.max_tokens = 4u;
		req.prefix_checkpoint_pos = 16u;
		rc = eng.generate(req, st, nullptr, &err);
	} else {
		rc = eng.generate(prompt, 4u, st, nullptr, &err);
	}
	if (rc != 0 || st.generated_ids.size() != 4u) {
		std::fprintf(stderr, "[%s] generate failed: %d (%s)\n", label.c_str(), rc,
		             err.c_str());
		return false;
	}
	out = st.generated_ids;
	if (prefix_cache) {
		RunStats st2{};
		rc = eng.generate(prompt, 4u, st2, nullptr, &err);
		if (rc != 0 || st2.generated_ids != out || !st2.prefix_cache_hit ||
		    st2.cached_prompt_tokens != 16u) {
			std::fprintf(stderr,
			             "[%s] prefix-cache re-run mismatch (rc=%d hit=%d cached=%u)\n",
			             label.c_str(), rc, st2.prefix_cache_hit,
			             st2.cached_prompt_tokens);
			return false;
		}
	}
	return true;
}

void test_engine_modes()
{
	TempDir td("metal_engine");
	/* 6 layers: 0..3 own KV (SWA, Full, SWA, Full), 4..5 share from 2 and 3. A split at layer 2 keeps
	 * producers 2/3 with consumers 4/5; a split at layer 4 separates them. */
	Gemma3nSynthSpec spec{};
	spec.is_swa = {true, false, true, false, true, false};
	spec.d_ff = {64u, 48u, 64u, 48u, 32u, 32u};
	spec.sparsity = {0.95f, 0.95f, 0.0f, 0.0f, 0.0f, 0.0f};
	spec.num_kv_shared_layers = 2u;
	const Gemma3nSynthWeights weights = make_synth_weights(spec, 9001u);
	const fs::path hf = td.path / "hf_6l";
	fs::create_directories(hf);
	CHECK(write_gemma3n_hf_dir(hf, spec, weights), "write 6-layer HF dir");

	const std::vector<int32_t> prompt = {2,  5, 11, 27, 7,  19, 3,  12, 8,
	                                     15, 6, 9,  14, 10, 4,  16, 20, 21};
	std::printf("--- Gemma 3n DualGpuEngine greedy parity (6 layers) ---\n");
	std::vector<int32_t> ref, got;
	CHECK(engine_run(hf, ExecMode::SingleCpu, GpuChoice::Cpu, GpuChoice::Cpu, false, 0u, ref,
	                 prompt, "SingleCpu"),
	      "SingleCpu baseline");
	if (ref.size() != 4u)
		return;

	auto expect = [&](const std::string &label, ExecMode mode, GpuChoice a, GpuChoice b,
	                  bool pc, uint32_t split) {
		got.clear();
		const bool ok = engine_run(hf, mode, a, b, pc, split, got, prompt, label);
		CHECK(ok, label + ": run");
		CHECK(ok && got == ref, label + ": greedy tokens == SingleCpu");
		std::printf("  %-58s %s (tokens %d %d %d %d)\n", label.c_str(),
		            (ok && got == ref) ? "ok" : "MISMATCH", ok ? got[0] : -1,
		            ok ? got[1] : -1, ok ? got[2] : -1, ok ? got[3] : -1);
	};
	expect("SingleMetal", ExecMode::SingleMetal, GpuChoice::Metal, GpuChoice::Metal, false, 0u);
	expect("SingleMetal + PrefixCache", ExecMode::SingleMetal, GpuChoice::Metal,
	       GpuChoice::Metal, true, 0u);
	expect("LayerSplit Metal+CPU (split 2)", ExecMode::LayerSplit, GpuChoice::Metal,
	       GpuChoice::Cpu, false, 2u);
	expect("LayerSplit Metal+Metal (split 2)", ExecMode::LayerSplit, GpuChoice::Metal,
	       GpuChoice::Metal, false, 2u);
	expect("PrefillDecode Metal prefill + CPU decode", ExecMode::PrefillDecode,
	       GpuChoice::Metal, GpuChoice::Cpu, false, 0u);
	expect("PrefillDecode Metal prefill + Metal decode", ExecMode::PrefillDecode,
	       GpuChoice::Metal, GpuChoice::Metal, false, 0u);

	/* Invalid split: Metal backend refuses a partition whose KV-shared consumers lack their producers. */
	{
		std::unique_ptr<ModelStore> store;
		ModelConfig cfg{};
		if (open_model(hf, store, cfg)) {
			auto mtl = create_metal_backend(nullptr);
			CHECK(mtl && mtl->load_model(*store, cfg, 4u, 6u, false, true) == -EINVAL,
			      "Metal partition separating KV-shared consumers returns -EINVAL");
		}
		DualGpuEngine eng;
		EngineOptions bad{};
		bad.model_path = hf.string();
		bad.mode = ExecMode::LayerSplit;
		bad.first_gpu = GpuChoice::Metal;
		bad.second_gpu = GpuChoice::Metal;
		bad.split_layer = 3u;
		bad.context_len = 64u;
		bad.prefill_chunk = 8u;
		std::string err;
		CHECK(eng.init(bad, &err) == -EINVAL,
		      "DualGpuEngine LayerSplit Metal+Metal split_layer=3 rejected with -EINVAL");
	}
}

} /* namespace */

int main()
{
	std::printf("=== WS-1F Gemma 3n Metal vs CpuRefBackend parity ===\n");
	test_metal_parity_matrix();
	test_large_dim_parity();
	test_multimodal_and_head_seams();
	test_wide_verify_batch();
	test_scope_steering_multi_token();
	test_engine_modes();

	std::printf("worst case over all comparisons: max_abs=%.3e min_cos=%.8f\n", g_worst.max_abs,
	            g_worst.min_cos);
	if (g_failures != 0) {
		std::fprintf(stderr, "test_engine_ws1f_metal: %d FAILURE(S)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_ws1f_metal: ALL PASS\n");
	return 0;
}
