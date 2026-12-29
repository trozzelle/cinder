/*
 * Cinder: tests/test_engine_ws1f.cpp
 *
 * Offline unit and CPU reference oracle verification for Google Gemma 3n text
 * (ArchKind::Gemma3n):
 *   1. normal_icdf_f32 quantile accuracy & ModelConfig AltUp/Laurel/sparsity/
 *      residual_streams() helpers.
 *   2. HF & GGUF config parsing (gemma3n_text, multimodal gemma3n with ignored
 *      vision_config/audio_config, MatFormer per-layer intermediate_size array,
 *      activation_sparsity_pattern, num_kv_shared_layers, negative validation,
 *      tokenizer chat fallback & ToolCallFormat::Gemma).
 *   3. End-to-end CpuRefBackend parity across GGUF (3D altup_proj/unembd_proj,
 *      -inf dense sparsity scale, zero-padded PLE vocab) vs. HF text safetensors
 *      vs. HF multimodal safetensors (model.language_model.* + stripped vision/
 *      audio keys), including out-of-ple_vocab token IDs, prefill vs. step,
 *      batched vs. solo, extract_last_hidden, altup_correct_scale=false, and
 *      GGUF Q8_0 / ISQ quantized weights.
 *   4. DualGpuEngine SingleCpu + RAM/.cpx PrefixCache, valid & invalid LayerSplit
 *      (testing both multi-stream residual_dim() handoff and KV-sharing guard),
 *      and PrefillDecode parity.
 *   5. Optional `--eval-hf-dir <dir> <t0,t1,...>` mode for direct numerical
 *      verification against upstream transformers Gemma3nForCausalLM.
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

int run_cpu_prefill_logits(ModelStore &store, const ModelConfig &cfg,
                           const std::vector<int32_t> &toks, std::vector<float> &out_logits,
                           std::vector<float> *out_hidden = nullptr)
{
	auto cpu = create_cpu_backend();
	if (!cpu)
		return -ENOMEM;
	int rc = cpu->load_model(store, cfg, 0u, cfg.n_layers, true, true);
	if (rc != 0)
		return rc;
	KvPoolConfig kvc{};
	kvc.max_slots = 2u;
	kvc.max_seq_len = 64u;
	kvc.kv_type_k = KvCacheType::F16;
	kvc.kv_type_v = KvCacheType::F16;
	kvc.prefill_chunk = 32u;
	rc = cpu->alloc_state_paged(kvc);
	if (rc != 0)
		return rc;
	const uint32_t n = static_cast<uint32_t>(toks.size());
	BatchItem bi{0u, n - 1u};
	rc = cpu->reserve_batch_kv_blocks(&bi, 1u);
	if (rc != 0)
		return rc;
	if (cfg.needs_ple_tokens()) {
		rc = cpu->set_ple_tokens_slot(0u, toks.data(), 0u, n);
		if (rc != 0)
			return rc;
	}
	rc = cpu->embed_tokens(toks.data(), n);
	if (rc != 0)
		return rc;
	rc = cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n);
	if (rc != 0)
		return rc;
	if (out_hidden) {
		out_hidden->resize(static_cast<size_t>(n) * cfg.d_model);
		rc = cpu->extract_last_hidden(n, out_hidden->data());
		if (rc != 0)
			return rc;
	}
	out_logits.resize(static_cast<size_t>(n) * cfg.vocab_size);
	return cpu->final_norm_and_lm_head(n, false, out_logits.data());
}

void test_icdf_and_config_helpers()
{
	CHECK(std::fabs(normal_icdf_f32(0.5f)) < 1e-6f, "normal_icdf(0.5) == 0");
	CHECK(std::fabs(normal_icdf_f32(0.95f) - 1.6448536f) < 1e-5f,
	      "normal_icdf(0.95) ~= 1.6448536");
	CHECK(std::fabs(normal_icdf_f32(0.90f) - 1.2815516f) < 1e-5f,
	      "normal_icdf(0.90) ~= 1.2815516");
	CHECK(std::fabs(normal_icdf_f32(0.05f) + 1.6448536f) < 1e-5f,
	      "normal_icdf(0.05) ~= -1.6448536");
	CHECK(std::isinf(normal_icdf_f32(0.0f)) && normal_icdf_f32(0.0f) < 0.0f,
	      "normal_icdf(0.0) == -inf");
	CHECK(std::isinf(normal_icdf_f32(1.0f)) && normal_icdf_f32(1.0f) > 0.0f,
	      "normal_icdf(1.0) == +inf");
	CHECK(std::isnan(normal_icdf_f32(std::numeric_limits<float>::quiet_NaN())),
	      "normal_icdf(NaN) == NaN");

	ModelConfig cfg{};
	cfg.arch = ArchKind::Gemma3n;
	cfg.d_model = 64u;
	cfg.hc_mult = 1u;
	cfg.altup_num_inputs = 4u;
	cfg.laurel_rank = 16u;
	cfg.layer_activation_sparsity_std_mul = {
		normal_icdf_f32(0.95f),
		-std::numeric_limits<float>::infinity(),
	};
	CHECK(cfg.is_gemma3n(), "is_gemma3n()");
	CHECK(cfg.has_altup() && !cfg.has_mhc(), "has_altup() independent of has_mhc()");
	CHECK(cfg.has_laurel(), "has_laurel()");
	CHECK(cfg.residual_streams() == 4u && cfg.residual_dim() == 256u,
	      "residual_streams()==4 and residual_dim()==256");
	CHECK(cfg.layer_has_activation_sparsity(0u) && !cfg.layer_has_activation_sparsity(1u),
	      "per-layer activation sparsity predicate");
}

void test_config_parsing_and_validation()
{
	auto parse_json = [](const std::string &s, ModelConfig &out, std::string *err) {
		JsonValue j;
		if (json_parse(s, j, err) != 0)
			return -EINVAL;
		return hf_parse_model_config_json(j, out, err);
	};

	/* 1. Default official E4B-style nested multimodal config */
	{
		ModelConfig cfg{};
		std::string err;
		const std::string js = R"({
			"model_type": "gemma3n",
			"text_config": {
				"model_type": "gemma3n_text",
				"vocab_size": 262400,
				"vocab_size_per_layer_input": 262144,
				"hidden_size": 2048,
				"hidden_size_per_layer_input": 256,
				"num_hidden_layers": 35,
				"num_attention_heads": 8,
				"num_key_value_heads": 2,
				"head_dim": 256,
				"intermediate_size": 16384,
				"sliding_window": 512,
				"num_kv_shared_layers": 15,
				"altup_num_inputs": 4,
				"altup_active_idx": 0,
				"laurel_rank": 64
			},
			"vision_config": {"model_type": "gemma3n_vision", "hidden_size": 2048},
			"audio_config": {"model_type": "gemma3n_audio", "hidden_size": 1536}
		})";
		CHECK(parse_json(js, cfg, &err) == 0, "parse E4B multimodal gemma3n: " + err);
		CHECK(cfg.arch == ArchKind::Gemma3n, "arch == Gemma3n");
		CHECK(cfg.has_altup() && cfg.altup_num_inputs == 4u && cfg.laurel_rank == 64u,
		      "E4B AltUp/Laurel geometry");
		CHECK(cfg.gemma4_ple_dim == 256u && cfg.gemma4_ple_vocab_size == 262144u,
		      "E4B PLE geometry");
		CHECK(cfg.has_v_norm_weightless && cfg.has_qk_norm && cfg.has_post_norms &&
		              !cfg.has_layer_scalar,
		      "E4B norm/scalar flags");
		CHECK(cfg.attn_scale_override == 1.0f && cfg.final_logit_softcap == 30.0f,
		      "E4B attn_scale=1 and final_softcap=30");
		CHECK(!cfg.is_swa_layer(4u) && cfg.is_swa_layer(3u) && !cfg.is_swa_layer(19u),
		      "E4B default 4:1 SWA:full pattern");
		CHECK(cfg.kv_source_layer(20u) == 18 && cfg.kv_source_layer(24u) == 19,
		      "E4B KV sharing producer indices (last SWA=18, last full=19)");
		CHECK(cfg.layer_has_activation_sparsity(0u) &&
		              cfg.layer_has_activation_sparsity(9u) &&
		              !cfg.layer_has_activation_sparsity(10u),
		      "E4B default first-10-layers 0.95 activation sparsity");
		CHECK(!hf_is_zero_centered_norm(ArchKind::Gemma3n, "output_norm.weight"),
		      "Gemma3n uses standard RMSNorm (norm_shift = 0)");
		CHECK(tool_call_format_for(ArchKind::Gemma3n, false) == ToolCallFormat::Gemma,
		      "Gemma3n ToolCallFormat::Gemma");
	}

	/* 2. Negative validations */
	{
		ModelConfig cfg{};
		CHECK(parse_json(
			      R"({"model_type":"gemma3n_text","num_hidden_layers":2,"hidden_size":16,"num_attention_heads":2,"altup_num_inputs":1})",
			      cfg, nullptr) == -EINVAL,
		      "altup_num_inputs < 2 rejected");
		CHECK(parse_json(
			      R"({"model_type":"gemma3n_text","num_hidden_layers":2,"hidden_size":16,"num_attention_heads":2,"altup_num_inputs":4,"altup_active_idx":4})",
			      cfg, nullptr) == -EINVAL,
		      "altup_active_idx >= altup_num_inputs rejected");
		CHECK(parse_json(
			      R"({"model_type":"gemma3n_text","num_hidden_layers":2,"hidden_size":16,"num_attention_heads":2,"laurel_rank":0})",
			      cfg, nullptr) == -EINVAL,
		      "laurel_rank == 0 rejected");
		CHECK(parse_json(
			      R"({"model_type":"gemma3n_text","num_hidden_layers":2,"hidden_size":16,"num_attention_heads":2,"intermediate_size":[32]})",
			      cfg, nullptr) == -EINVAL,
		      "mismatched intermediate_size array length rejected");
		CHECK(parse_json(
			      R"({"model_type":"gemma3n_text","num_hidden_layers":2,"hidden_size":16,"num_attention_heads":2,"activation_sparsity_pattern":[0.95,1.0]})",
			      cfg, nullptr) == -EINVAL,
		      "activation_sparsity_pattern >= 1.0 rejected");
		CHECK(parse_json(
			      R"({"model_type":"gemma3n_text","num_hidden_layers":2,"hidden_size":16,"num_attention_heads":2,"num_kv_shared_layers":2})",
			      cfg, nullptr) == -EINVAL,
		      "num_kv_shared_layers >= n_layers rejected");
		/* Explicit null final_logit_softcapping disables softcap (0.0f). */
		ModelConfig null_sc{};
		CHECK(parse_json(
			      R"({"model_type":"gemma3n_text","num_hidden_layers":2,"hidden_size":16,"num_attention_heads":2,"final_logit_softcapping":null})",
			      null_sc, nullptr) == 0 &&
		              null_sc.final_logit_softcap == 0.0f,
		      "null final_logit_softcapping disables softcap");
	}

	/* 3. Tokenizer chat fallback */
	{
		TempDir td("tok");
		CHECK(write_text_file(td.path / "tokenizer.json", make_gemma3n_tokenizer_json(16u)),
		      "write tokenizer.json");
		Tokenizer tok;
		std::string err;
		CHECK(tok.load_from_hf_json(td.path.string(), &err) == 0, "load tokenizer: " + err);
		const std::string p =
			tok.format_chat_prompt(ArchKind::Gemma3n, "Hello", "Be brief.");
		CHECK(p.find("<start_of_turn>user\nBe "
		             "brief.\n\nHello<end_of_turn>\n<start_of_turn>model\n") !=
		              std::string::npos,
		      "Gemma3n chat prompt uses <start_of_turn>/<end_of_turn>");
	}
}

void test_gguf_vs_hf_and_execution_modes()
{
	TempDir td("parity");
	Gemma3nSynthSpec spec{};
	const Gemma3nSynthWeights weights = make_synth_weights(spec, 1337u);

	const fs::path gguf_path = td.path / "gemma3n.gguf";
	const fs::path hf_dir = td.path / "hf_text";
	const fs::path mm_dir = td.path / "hf_mm";
	fs::create_directories(hf_dir);
	fs::create_directories(mm_dir);

	CHECK(write_gemma3n_gguf(gguf_path, spec, weights), "write synthetic gemma3n GGUF");
	CHECK(write_gemma3n_hf_dir(hf_dir, spec, weights), "write synthetic gemma3n HF text");
	Gemma3nSynthSpec mm_spec = spec;
	mm_spec.multimodal_hf = true;
	CHECK(write_gemma3n_hf_dir(mm_dir, mm_spec, weights),
	      "write synthetic gemma3n HF multimodal");

	std::string err;
	std::unique_ptr<ModelStore> gguf_store, hf_store, mm_store;
	CHECK(open_model_store(gguf_path.string(), gguf_store, &err) == 0 && gguf_store,
	      "open GGUF store: " + err);
	CHECK(open_model_store(hf_dir.string(), hf_store, &err) == 0 && hf_store,
	      "open HF text store: " + err);
	CHECK(open_model_store(mm_dir.string(), mm_store, &err) == 0 && mm_store,
	      "open HF multimodal store: " + err);
	if (!gguf_store || !hf_store || !mm_store)
		return;

	ModelConfig gcfg{}, hcfg{}, mcfg{};
	CHECK(gguf_store->parse_model_config(gcfg, &err) == 0, "parse GGUF config: " + err);
	CHECK(hf_store->parse_model_config(hcfg, &err) == 0, "parse HF text config: " + err);
	CHECK(mm_store->parse_model_config(mcfg, &err) == 0, "parse HF mm config: " + err);

	/* Include token 27 (>= vocab_ple=24, < vocab=32) to verify zero-padded PLE bounds parity! */
	const std::vector<int32_t> prompt = {2, 5, 11, 27, 7, 19, 3};
	std::vector<float> logits_g, logits_h, logits_m;
	std::vector<float> hid_g, hid_h;
	CHECK(run_cpu_prefill_logits(*gguf_store, gcfg, prompt, logits_g, &hid_g) == 0,
	      "CPU prefill GGUF");
	CHECK(run_cpu_prefill_logits(*hf_store, hcfg, prompt, logits_h, &hid_h) == 0,
	      "CPU prefill HF text");
	CHECK(run_cpu_prefill_logits(*mm_store, mcfg, prompt, logits_m) == 0,
	      "CPU prefill HF multimodal");

	CHECK(max_abs_diff(logits_g, logits_h) < 1e-5f && cosine_sim(logits_g, logits_h) > 0.999999,
	      "GGUF vs HF text logits parity (max_abs=" +
	              std::to_string(max_abs_diff(logits_g, logits_h)) + ")");
	CHECK(max_abs_diff(logits_h, logits_m) < 1e-5f && cosine_sim(logits_h, logits_m) > 0.999999,
	      "HF text vs HF multimodal logits parity");
	CHECK(max_abs_diff(hid_g, hid_h) < 1e-5f, "extract_last_hidden GGUF vs HF parity");

	/* Token-by-token step decode vs. prefill parity */
	{
		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*hf_store, hcfg, 0u, hcfg.n_layers, true, true) == 0,
		      "load step CPU");
		KvPoolConfig kvc{};
		kvc.max_slots = 1u;
		kvc.max_seq_len = 64u;
		kvc.kv_type_k = KvCacheType::F16;
		kvc.kv_type_v = KvCacheType::F16;
		kvc.prefill_chunk = 16u;
		CHECK(cpu->alloc_state_paged(kvc) == 0, "init step KV");
		std::vector<float> step_all(prompt.size() * hcfg.vocab_size);
		for (uint32_t t = 0u; t < prompt.size(); t++) {
			BatchItem bi{0u, t};
			CHECK(cpu->reserve_batch_kv_blocks(&bi, 1u) == 0, "step reserve");
			CHECK(cpu->set_ple_tokens_slot(0u, &prompt[t], t, 1u) == 0, "step ple");
			CHECK(cpu->embed_tokens(&prompt[t], 1u) == 0, "step embed");
			CHECK(cpu->run_layer_range_slot(0u, hcfg.n_layers, 0u, t, 1u) == 0,
			      "step layers");
			CHECK(cpu->final_norm_and_lm_head(
				      1u, true,
				      step_all.data() + static_cast<size_t>(t) * hcfg.vocab_size) ==
			              0,
			      "step lm_head");
		}
		CHECK(max_abs_diff(logits_h, step_all) < 1e-5f,
		      "prefill vs step decode parity (max_abs=" +
		              std::to_string(max_abs_diff(logits_h, step_all)) + ")");
	}

	/* Batched decode vs. solo decode parity across 2 slots */
	{
		const std::vector<int32_t> p0 = {2, 6, 13, 27};
		const std::vector<int32_t> p1 = {2, 9, 17, 4, 21};
		std::vector<float> ref0, ref1;
		CHECK(run_cpu_prefill_logits(*hf_store, hcfg, p0, ref0) == 0, "solo slot0");
		CHECK(run_cpu_prefill_logits(*hf_store, hcfg, p1, ref1) == 0, "solo slot1");

		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*hf_store, hcfg, 0u, hcfg.n_layers, true, true) == 0,
		      "load batched CPU");
		KvPoolConfig kvc{};
		kvc.max_slots = 2u;
		kvc.max_seq_len = 64u;
		kvc.kv_type_k = KvCacheType::F16;
		kvc.kv_type_v = KvCacheType::F16;
		kvc.prefill_chunk = 16u;
		CHECK(cpu->alloc_state_paged(kvc) == 0, "init 2-slot pool");
		auto prefill_prefix = [&](uint32_t sid, const std::vector<int32_t> &p) {
			const uint32_t n = static_cast<uint32_t>(p.size() - 1u);
			BatchItem bi{sid, n - 1u};
			CHECK(cpu->reserve_batch_kv_blocks(&bi, 1u) == 0, "pref reserve");
			CHECK(cpu->set_ple_tokens_slot(sid, p.data(), 0u, n) == 0, "pref ple");
			CHECK(cpu->embed_tokens(p.data(), n) == 0, "pref embed");
			CHECK(cpu->run_layer_range_slot(0u, hcfg.n_layers, sid, 0u, n) == 0,
			      "pref layers");
		};
		prefill_prefix(0u, p0);
		prefill_prefix(1u, p1);

		const BatchItem items[2] = {
			{0u, static_cast<uint32_t>(p0.size() - 1u)},
			{1u, static_cast<uint32_t>(p1.size() - 1u)},
		};
		CHECK(cpu->reserve_batch_kv_blocks(items, 2u) == 0, "batched reserve");
		const int32_t last_ids[2] = {p0.back(), p1.back()};
		CHECK(cpu->set_ple_tokens_batched(items, last_ids, 2u) == 0, "batched ple");
		CHECK(cpu->embed_tokens(last_ids, 2u) == 0, "batched embed");
		CHECK(cpu->run_layer_range_batched(0u, hcfg.n_layers, items, 2u) == 0,
		      "batched layers");
		std::vector<float> batch_logits(2u * hcfg.vocab_size);
		CHECK(cpu->final_norm_and_lm_head(2u, false, batch_logits.data()) == 0,
		      "batched lm_head");

		std::vector<float> b0(batch_logits.begin(), batch_logits.begin() + hcfg.vocab_size);
		std::vector<float> b1(batch_logits.begin() + hcfg.vocab_size, batch_logits.end());
		std::vector<float> r0(ref0.end() - hcfg.vocab_size, ref0.end());
		std::vector<float> r1(ref1.end() - hcfg.vocab_size, ref1.end());
		CHECK(max_abs_diff(b0, r0) < 1e-5f && max_abs_diff(b1, r1) < 1e-5f,
		      "batched decode vs solo parity across 2 slots");
	}

	/* altup_correct_scale = false variant */
	{
		Gemma3nSynthSpec ns = spec;
		ns.altup_correct_scale = false;
		const Gemma3nSynthWeights nw = make_synth_weights(ns, 4242u);
		const fs::path ns_gguf = td.path / "gemma3n_noscale.gguf";
		const fs::path ns_hf = td.path / "hf_noscale";
		fs::create_directories(ns_hf);
		CHECK(write_gemma3n_gguf(ns_gguf, ns, nw), "write noscale GGUF");
		CHECK(write_gemma3n_hf_dir(ns_hf, ns, nw), "write noscale HF");
		std::unique_ptr<ModelStore> gs, hs;
		CHECK(open_model_store(ns_gguf.string(), gs, &err) == 0 && gs &&
		              open_model_store(ns_hf.string(), hs, &err) == 0 && hs,
		      "open noscale stores");
		if (gs && hs) {
			ModelConfig gc{}, hc{};
			CHECK(gs->parse_model_config(gc, &err) == 0 && !gc.altup_correct_scale,
			      "noscale GGUF parsed");
			CHECK(hs->parse_model_config(hc, &err) == 0 && !hc.altup_correct_scale,
			      "noscale HF parsed");
			std::vector<float> lg, lh;
			CHECK(run_cpu_prefill_logits(*gs, gc, prompt, lg) == 0 &&
			              run_cpu_prefill_logits(*hs, hc, prompt, lh) == 0,
			      "noscale forward");
			CHECK(max_abs_diff(lg, lh) < 1e-5f, "noscale GGUF vs HF parity");
		}
	}

	/* GGUF without final_logit_softcapping key defaults to 30.0f; CPU taps return -ENOTSUP */
	{
		Gemma3nSynthSpec def_sc = spec;
		def_sc.final_softcap = -1.0f; /* omit GGUF softcap key */
		const fs::path ds_gguf = td.path / "gemma3n_def_softcap.gguf";
		CHECK(write_gemma3n_gguf(ds_gguf, def_sc, weights), "write omitted-softcap GGUF");
		std::unique_ptr<ModelStore> ds_store;
		CHECK(open_model_store(ds_gguf.string(), ds_store, &err) == 0 && ds_store,
		      "open omitted-softcap GGUF: " + err);
		if (ds_store) {
			ModelConfig dcfg{};
			CHECK(ds_store->parse_model_config(dcfg, &err) == 0 &&
			              dcfg.final_logit_softcap == 30.0f,
			      "GGUF missing final_logit_softcapping defaults to 30.0f");
			auto cpu = create_cpu_backend();
			CHECK(cpu->load_model(*ds_store, dcfg, 0u, dcfg.n_layers, true, true) == 0,
			      "load CPU for tap check");
			CHECK(cpu->set_hidden_tap_layers({0u}) == -ENOTSUP,
			      "AltUp trunk rejects speculative hidden taps with -ENOTSUP");
		}
	}

	/* Quantized GGUF Q8_0 load & forward sanity */
	{
		Gemma3nSynthSpec qs = spec;
		qs.q8_weights = true;
		const fs::path q_gguf = td.path / "gemma3n_q8.gguf";
		CHECK(write_gemma3n_gguf(q_gguf, qs, weights), "write Q8_0 GGUF");
		std::unique_ptr<ModelStore> q_store;
		CHECK(open_model_store(q_gguf.string(), q_store, &err) == 0 && q_store,
		      "open Q8_0 GGUF: " + err);
		if (q_store) {
			ModelConfig qcfg{};
			CHECK(q_store->parse_model_config(qcfg, &err) == 0, "parse Q8_0 config");
			std::vector<float> lq;
			CHECK(run_cpu_prefill_logits(*q_store, qcfg, prompt, lq) == 0,
			      "CPU forward Q8_0 GGUF");
			CHECK(cosine_sim(logits_g, lq) > 0.999,
			      "Q8_0 vs F32 cosine > 0.999 (cos=" +
			              std::to_string(cosine_sim(logits_g, lq)) + ")");
		}
	}
}

void test_dual_gpu_engine_modes_and_layer_split()
{
	TempDir td("engine");
	/* 6-layer Gemma 3n: layers 0..3 own KV (SWA, Full, SWA, Full), layers 4..5 share from 2 & 3.
	 * Split at layer 2 is VALID (producers 2,3 and consumers 4,5 live together on partition 1);
	 * split at layer 4 is INVALID (consumers 4,5 separated from producers 2,3 -> -EINVAL). */
	Gemma3nSynthSpec spec{};
	spec.is_swa = {true, false, true, false, true, false};
	spec.d_ff = {64u, 48u, 64u, 48u, 32u, 32u};
	spec.sparsity = {0.95f, 0.95f, 0.0f, 0.0f, 0.0f, 0.0f};
	spec.num_kv_shared_layers = 2u;
	const Gemma3nSynthWeights weights = make_synth_weights(spec, 9001u);

	const fs::path hf_dir = td.path / "hf_6l";
	fs::create_directories(hf_dir);
	CHECK(write_gemma3n_hf_dir(hf_dir, spec, weights), "write 6-layer HF dir");

	std::string err;
	/* Invalid LayerSplit separation (split at layer 4 separates shared consumers 4..5 from producers 2..3) */
	{
		std::unique_ptr<ModelStore> store;
		ModelConfig cfg{};
		CHECK(open_model_store(hf_dir.string(), store, &err) == 0 && store &&
		              store->parse_model_config(cfg, &err) == 0,
		      "open 6L store");
		auto sec = create_cpu_backend();
		CHECK(sec->load_model(*store, cfg, 4u, 6u, false, true) == -EINVAL,
		      "invalid LayerSplit separating shared KV consumers returns -EINVAL");
	}

	const std::vector<int32_t> prompt = {2,  5, 11, 27, 7,  19, 3,  12, 8,
	                                     15, 6, 9,  14, 10, 4,  16, 20, 21};

	EngineOptions base{};
	base.model_path = hf_dir.string();
	base.mode = ExecMode::SingleCpu;
	base.context_len = 64u;
	base.prefill_chunk = 16u;
	base.prefix_cache_slots = 0u;
	base.temperature = 0.0f;

	RunStats ref_st{};
	{
		DualGpuEngine eng;
		CHECK(eng.init(base, &err) == 0 &&
		              eng.generate(prompt, 4u, ref_st, nullptr, &err) == 0,
		      "SingleCpu baseline: " + err);
		CHECK(ref_st.generated_ids.size() == 4u, "SingleCpu generated 4 tokens");
	}

	/* SingleCpu + RAM/.cpx PrefixCache */
	{
		EngineOptions pc = base;
		pc.prefix_cache_slots = 4u;
		pc.prefix_cache_dir = (td.path / "cpx").string();
		pc.prefix_cache_disk_mb = 32u;
		DualGpuEngine eng;
		RunStats st1{}, st2{};
		CHECK(eng.init(pc, &err) == 0 &&
		              eng.generate(prompt, 4u, st1, nullptr, &err) == 0 &&
		              eng.generate(prompt, 4u, st2, nullptr, &err) == 0,
		      "SingleCpu + PrefixCache(.cpx): " + err);
		CHECK(st1.generated_ids == ref_st.generated_ids &&
		              st2.generated_ids == ref_st.generated_ids,
		      "PrefixCache miss & hit match SingleCpu");
	}

	/* Invalid LayerSplit via DualGpuEngine (split_layer=3 separates consumer 4/5 from producer 2) */
	{
		EngineOptions bad_ls = base;
		bad_ls.mode = ExecMode::LayerSplit;
		bad_ls.first_gpu = GpuChoice::Cpu;
		bad_ls.second_gpu = GpuChoice::Cpu;
		bad_ls.split_layer = 3u;
		DualGpuEngine eng;
		CHECK(eng.init(bad_ls, &err) == -EINVAL,
		      "DualGpuEngine LayerSplit split_layer=3 rejected with -EINVAL");
	}

	/* Valid LayerSplit (split_layer=2 transfers [T, altup_num_inputs * d_model] handoff!) */
	{
		EngineOptions ls = base;
		ls.mode = ExecMode::LayerSplit;
		ls.first_gpu = GpuChoice::Cpu;
		ls.second_gpu = GpuChoice::Cpu;
		ls.split_layer = 2u;
		DualGpuEngine eng;
		RunStats st{};
		CHECK(eng.init(ls, &err) == 0 && eng.generate(prompt, 4u, st, nullptr, &err) == 0,
		      "valid LayerSplit split_layer=2: " + err);
		CHECK(st.generated_ids == ref_st.generated_ids,
		      "valid LayerSplit matches SingleCpu (multi-stream residual_dim() handoff)");
	}

	/* PrefillDecode parity */
	{
		EngineOptions pd = base;
		pd.mode = ExecMode::PrefillDecode;
		pd.prefill_gpu = GpuChoice::Cpu;
		pd.decode_gpu = GpuChoice::Cpu;
		DualGpuEngine eng;
		RunStats st{};
		CHECK(eng.init(pd, &err) == 0 && eng.generate(prompt, 4u, st, nullptr, &err) == 0,
		      "PrefillDecode: " + err);
		CHECK(st.generated_ids == ref_st.generated_ids, "PrefillDecode matches SingleCpu");
	}
}

int run_eval_hf_dir(const std::string &dir, const std::string &toks_csv, const std::string &out_bin)
{
	std::vector<int32_t> toks;
	std::stringstream ss(toks_csv);
	std::string item;
	while (std::getline(ss, item, ',')) {
		if (!item.empty())
			toks.push_back(std::stoi(item));
	}
	if (toks.empty())
		return 2;
	std::string err;
	std::unique_ptr<ModelStore> store;
	if (open_model_store(dir, store, &err) != 0 || !store) {
		std::fprintf(stderr, "open_model_store failed: %s\n", err.c_str());
		return 3;
	}
	ModelConfig cfg{};
	if (store->parse_model_config(cfg, &err) != 0) {
		std::fprintf(stderr, "parse_model_config failed: %s\n", err.c_str());
		return 4;
	}
	std::vector<float> logits;
	int rc = run_cpu_prefill_logits(*store, cfg, toks, logits);
	if (rc != 0) {
		std::fprintf(stderr, "run_cpu_prefill_logits failed: %d\n", rc);
		return 5;
	}
	std::ofstream f(out_bin, std::ios::binary);
	if (!f)
		return 6;
	f.write(reinterpret_cast<const char *>(logits.data()),
	        static_cast<std::streamsize>(logits.size() * sizeof(float)));
	return f ? 0 : 7;
}

} /* namespace */

int main(int argc, char **argv)
{
	if (argc == 5 && std::strcmp(argv[1], "--eval-hf-dir") == 0)
		return run_eval_hf_dir(argv[2], argv[3], argv[4]);

	test_icdf_and_config_helpers();
	test_config_parsing_and_validation();
	test_gguf_vs_hf_and_execution_modes();
	test_dual_gpu_engine_modes_and_layer_split();

	if (g_failures != 0) {
		std::fprintf(stderr, "test_engine_ws1f: %d FAILURES\n", g_failures);
		return 1;
	}
	std::printf(
		"[PASS] test_engine_ws1f: Gemma 3n contracts, GGUF/HF/multimodal/Q8_0, "
		"AltUp/Laurel/GaussianTopK/PLE/KV-sharing, LayerSplit/PrefillDecode/PrefixCache\n");
	return 0;
}
