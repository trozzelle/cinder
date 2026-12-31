/*
 * Cinder: tests/test_engine_ws1f_hip.cpp
 *
 * WS-1F PR 2b: Google Gemma 3n text (AltUp, Laurel, MatFormer per-layer d_ff, Gaussian Top-K activation sparsity,
 * cross-layer KV sharing, stateless token PLE) on the R9700 HIP 7 / CUDA backend.
 *
 * 1. HSACO symbol presence: every Gemma 3n kernel is in the code object named by CINDER_HSACO.
 * 2. Mock-HIP (argv[1] = tests/mock_hip.c dylib): GGUF (F32 / Q8_0), HF text and HF multimodal stores, MatFormer
 *    non-uniform d_ff, sparse and dense layers, altup_correct_scale on / off. Kernel dispatch and argument contract of
 *    embed / inject / prefill / decode / batched decode / head / extract_last_hidden / collapse_hc_hidden, hidden-tap
 *    rejection, HIP Graph decode capture, lazy kernel resolution, valid and invalid LayerSplit, PrefillDecode state
 *    layout, and the DualGpuEngine SingleHip / LayerSplit / PrefillDecode topologies. The mock never computes.
 * 3. Live R9700 parity against the FP32 CPU oracle (CINDER_HIP_LIB / CINDER_HSACO): prefill, step decode, batched
 *    decode and extract_last_hidden. Reported as SKIPPED (exit 0) when no live HIP device is attached, unless
 *    CINDER_REQUIRE_HIP=1; a skip is never a hardware pass.
 */

#include "backend/common/backend.h"
#include "backend/hip/backend_hip.h"
#include "formats/gguf.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "harness/mock_hip.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_encode.h"
#include "quant/quant_exl3.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
#include "core/scope_types.h"
#include "runtime/scheduler/scheduler.h"

#include <macrdna/metal.h>
#include <macrdna/metal_hip.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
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
int g_checks = 0;

void check_impl(bool cond, const std::string &msg, const char *file, int line)
{
	g_checks++;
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
	for (uint32_t l = 0u; l < L; l++) {
		const char *kind = s.is_swa[l] ? "\"sliding_attention\"" : "\"full_attention\"";
		tc << (l ? "," : "") << kind;
	}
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

int g_skips = 0;

/* -------------------------------------------------------------------------- */
/* 1. HSACO symbols                                                           */
/* -------------------------------------------------------------------------- */

const char *const kGemma3nKernels[] = {
	"altup_extract_stream_f32",     "altup_mag_norm_store_f32",   "altup_predict_mix_f32",
	"altup_correct_mix_f32",        "altup_ple_add_inactive_f32", "laurel_combine_f32",
	"gaussian_topk_geglu_tanh_f32",
};

void test_hsaco_symbols(const std::string &hsaco)
{
	std::ifstream f(hsaco, std::ios::binary);
	if (!f) {
		std::fprintf(stderr, "[SKIP] HSACO %s not found; symbol presence not checked\n",
		             hsaco.c_str());
		g_skips++;
		return;
	}
	const std::string blob((std::istreambuf_iterator<char>(f)),
	                       std::istreambuf_iterator<char>());
	for (const char *k : kGemma3nKernels)
		CHECK(blob.find(k) != std::string::npos, std::string("HSACO has kernel ") + k);
}

/* -------------------------------------------------------------------------- */
/* Shared helpers                                                             */
/* -------------------------------------------------------------------------- */

struct Opened {
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg = {};
};

bool open_variant(const fs::path &p, Opened &o)
{
	std::string err;
	return open_model_store(p.string(), o.store, &err) == 0 && o.store &&
	       o.store->parse_model_config(o.cfg, &err) == 0;
}

KvPoolConfig pool_cfg()
{
	KvPoolConfig kv = {};
	kv.max_seq_len = 64u;
	kv.max_slots = 4u;
	kv.kv_type_k = KvCacheType::F16;
	kv.kv_type_v = KvCacheType::F16;
	kv.prefill_chunk = 16u;
	return kv;
}

/* Reserve, PLE, embed and run every layer of `toks` on `slot` from position 0. */
int prefill_slot(ComputeBackend &b, const ModelConfig &cfg, uint32_t slot,
                 const std::vector<int32_t> &toks)
{
	const uint32_t n = static_cast<uint32_t>(toks.size());
	BatchItem bi{slot, n - 1u};
	int rc = b.reserve_batch_kv_blocks(&bi, 1u);
	if (rc == 0 && cfg.needs_ple_tokens())
		rc = b.set_ple_tokens_slot(slot, toks.data(), 0u, n);
	if (rc == 0)
		rc = b.embed_tokens(toks.data(), n);
	if (rc == 0)
		rc = b.run_layer_range_slot(0u, cfg.n_layers, slot, 0u, n);
	return rc;
}

/* One decode token of `slot` at `pos` over every layer. */
int decode_slot(ComputeBackend &b, const ModelConfig &cfg, uint32_t slot, int32_t tok, uint32_t pos)
{
	BatchItem bi{slot, pos};
	int rc = b.reserve_batch_kv_blocks(&bi, 1u);
	if (rc == 0 && cfg.needs_ple_tokens())
		rc = b.set_ple_tokens_slot(slot, &tok, pos, 1u);
	if (rc == 0)
		rc = b.embed_tokens(&tok, 1u);
	if (rc == 0)
		rc = b.run_layer_range_slot(0u, cfg.n_layers, slot, pos, 1u);
	return rc;
}

struct MockCtx {
	std::string lib;
	std::string hsaco;
	mock_hip_state *(*get_state)() = nullptr;
	void (*reset_state)() = nullptr;
	const char *(*function_name)(int) = nullptr;
};

float arg_f32(unsigned long long bits)
{
	const uint32_t b = static_cast<uint32_t>(bits);
	float f = 0.0f;
	std::memcpy(&f, &b, sizeof(f));
	return f;
}

std::vector<const mock_hip_launch_record *> launches_of(const mock_hip_state *st, const char *name)
{
	std::vector<const mock_hip_launch_record *> out;
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			out.push_back(&st->launch_log[i]);
	}
	return out;
}

int count_launches(const mock_hip_state *st, const char *name)
{
	return static_cast<int>(launches_of(st, name).size());
}

int count_prefix(const mock_hip_state *st, const char *prefix)
{
	int n = 0;
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strncmp(st->launch_log[i].name, prefix, std::strlen(prefix)) == 0)
			n++;
	}
	return n;
}

int count_nodes(const mock_hip_state *st, const char *name)
{
	int n = 0;
	for (int i = 0; i < st->graph_node_log_count; i++) {
		if (std::strcmp(st->graph_node_log[i].name, name) == 0)
			n++;
	}
	return n;
}

bool register_signatures(void *mock)
{
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_sig != nullptr && set_sig("altup_extract_stream_f32", "ppppuuuuuu") == 0 &&
	       set_sig("altup_mag_norm_store_f32", "ppppuuuuuuf") == 0 &&
	       set_sig("altup_predict_mix_f32", "ppppuuu") == 0 &&
	       set_sig("altup_correct_mix_f32", "pppppuuuu") == 0 &&
	       set_sig("altup_ple_add_inactive_f32", "ppuuu") == 0 &&
	       set_sig("laurel_combine_f32", "ppppppuuf") == 0 &&
	       set_sig("scope_steer_apply_row", "pppuuuuu") == 0 &&
	       set_sig("gaussian_topk_geglu_tanh_f32", "pppuuf") == 0;
}

/* Sets CINDER_NO_HIP_GRAPH for one scope (nullptr unsets it); the previous value is restored. */
struct ScopedGraphEnv {
	std::string saved;
	bool had = false;

	explicit ScopedGraphEnv(const char *value)
	{
		if (const char *old = std::getenv("CINDER_NO_HIP_GRAPH")) {
			had = true;
			saved = old;
		}
		set(value);
	}
	~ScopedGraphEnv()
	{
		set(had ? saved.c_str() : nullptr);
	}
	ScopedGraphEnv(const ScopedGraphEnv &) = delete;
	ScopedGraphEnv &operator=(const ScopedGraphEnv &) = delete;

private:
	static void set(const char *value)
	{
		if (value)
			::setenv("CINDER_NO_HIP_GRAPH", value, 1);
		else
			::unsetenv("CINDER_NO_HIP_GRAPH");
	}
};

struct Variant {
	const char *name;
	fs::path path;
	Gemma3nSynthSpec spec;
};

/* The AltUp expansion launches: p - 1 magnitude-matched stores (accumulate = 0) after one stream-0 copy. */
void check_expand_launches(const mock_hip_state *st, const ModelConfig &cfg, const std::string &tag,
                           bool injected)
{
	const uint32_t d = cfg.d_model;
	const uint32_t p = cfg.altup_num_inputs;
	const auto mag = launches_of(st, "altup_mag_norm_store_f32");
	CHECK(mag.size() == p - 1u,
	      tag + "AltUp expansion runs one magnitude store per extra stream");
	for (size_t i = 0u; i < mag.size(); i++) {
		const auto *r = mag[i];
		CHECK(r->args[9] == 0u, tag + "expansion stores (accumulate == 0)");
		CHECK(r->args[8] == (i + 1u) * d, tag + "expansion stream offset == s * d_model");
		CHECK(r->args[7] == static_cast<unsigned long long>(p) * d,
		      tag + "expansion dst stride is the residual row");
		CHECK((r->args[3] != 0u) == injected,
		      tag + "row indirection only for injected multimodal rows");
	}
	const auto ext = launches_of(st, "altup_extract_stream_f32");
	CHECK(ext.size() == 1u, tag + "expansion copies the embedding into stream 0");
	if (!ext.empty())
		CHECK((ext[0]->args[2] != 0u) == injected, tag + "stream-0 row indirection");
}

/* The AltUp head: p - 1 accumulating magnitude-matched unembed stores, the last one scaled by 1 / p. */
void check_unembed_launches(const mock_hip_state *st, const ModelConfig &cfg,
                            const std::string &tag)
{
	const uint32_t d = cfg.d_model;
	const uint32_t p = cfg.altup_num_inputs;
	const auto mag = launches_of(st, "altup_mag_norm_store_f32");
	CHECK(mag.size() == p - 1u, tag + "unembed runs one accumulate per extra stream");
	for (size_t i = 0u; i < mag.size(); i++) {
		const auto *r = mag[i];
		CHECK(r->args[9] == 1u, tag + "unembed accumulates");
		CHECK(r->args[6] == static_cast<unsigned long long>(p) * d,
		      tag + "unembed reads stream-0 magnitude from the residual row");
		CHECK(r->args[7] == d && r->args[8] == 0u, tag + "unembed writes a contiguous row");
		const float want = (i + 1u == mag.size()) ? 1.0f / static_cast<float>(p) : 1.0f;
		CHECK(std::fabs(arg_f32(r->args[10]) - want) < 1e-7f,
		      tag + "1 / p applied by the last accumulate only");
	}
}

/* Per-layer dispatch of one layer range pass of n tokens. */
void check_layer_pass(const mock_hip_state *st, const ModelConfig &cfg,
                      const Gemma3nSynthSpec &spec, uint32_t first, uint32_t last,
                      uint32_t n_tokens, const std::string &tag)
{
	const uint32_t d = cfg.d_model;
	const uint32_t p = cfg.altup_num_inputs;
	const uint32_t n_layers = last - first;
	uint32_t n_sparse = 0u;
	for (uint32_t l = first; l < last; l++)
		n_sparse += cfg.layer_has_activation_sparsity(l) ? 1u : 0u;

	CHECK(count_launches(st, "altup_predict_mix_f32") == static_cast<int>(n_layers),
	      tag + "one AltUp predict per layer");
	CHECK(count_launches(st, "altup_correct_mix_f32") == static_cast<int>(n_layers),
	      tag + "one AltUp correct per layer");
	CHECK(count_launches(st, "laurel_combine_f32") == static_cast<int>(n_layers),
	      tag + "one Laurel combine per layer");
	CHECK(count_launches(st, "altup_ple_add_inactive_f32") == static_cast<int>(n_layers),
	      tag + "token PLE lands in the inactive streams of every layer");
	CHECK(count_launches(st, "gelu_tanh_mul") == static_cast<int>(n_layers),
	      tag + "PLE gelu gate per layer");
	CHECK(count_launches(st, "gaussian_topk_geglu_tanh_f32") == static_cast<int>(n_sparse),
	      tag + "Gaussian Top-K only on sparse layers");
	CHECK(count_launches(st, "geglu_mul") == static_cast<int>(n_layers - n_sparse),
	      tag + "dense layers keep the plain GeGLU");
	CHECK(count_launches(st, "add_residual_rmsnorm") == 0,
	      tag + "no fused residual + norm (AltUp owns the residual)");

	/* KV sharing: only layers that own their cache write one */
	uint32_t own_kv = 0u;
	for (uint32_t l = first; l < last; l++)
		own_kv += (cfg.kv_source_layer(l) < 0) ? 1u : 0u;
	CHECK(count_prefix(st, "kv_cache_write") == static_cast<int>(own_kv),
	      tag + "KV-shared consumers write no cache rows");

	for (const auto *r : launches_of(st, "altup_predict_mix_f32")) {
		CHECK(r->args[4] == n_tokens && r->args[5] == d && r->args[6] == p,
		      tag + "predict (n, d, p) arguments");
	}
	for (const auto *r : launches_of(st, "altup_correct_mix_f32")) {
		CHECK(r->args[5] == n_tokens && r->args[6] == d && r->args[7] == p &&
		              r->args[8] == cfg.altup_active_idx,
		      tag + "correct (n, d, p, active_idx) arguments");
	}
	/* MatFormer: each sparse layer launches with its own d_ff and its own icdf cutoff */
	uint32_t li = first;
	for (const auto *r : launches_of(st, "gaussian_topk_geglu_tanh_f32")) {
		while (li < last && !cfg.layer_has_activation_sparsity(li))
			li++;
		if (li >= last)
			break;
		CHECK(r->args[3] == n_tokens, tag + "top-k rows == tokens");
		CHECK(r->args[4] == spec.d_ff[li],
		      tag + "top-k d_ff is the layer's MatFormer width");
		CHECK(std::fabs(arg_f32(r->args[5]) - cfg.layer_activation_sparsity_mul(li)) <
		              1e-6f,
		      tag + "top-k std_mul is the layer's icdf cutoff");
		li++;
	}
	/* altup_correct_scale scales the PLE input column-wise; without it the stream is copied unscaled */
	int scaled = 0;
	for (const auto *r : launches_of(st, "altup_extract_stream_f32")) {
		if (r->args[3] != 0u)
			scaled++;
	}
	CHECK(scaled == (spec.altup_correct_scale ? static_cast<int>(n_layers) : 0),
	      tag + "altup_correct_scale vector reaches the PLE input extract");
}

/* -------------------------------------------------------------------------- */
/* 2. Mock-HIP                                                                */
/* -------------------------------------------------------------------------- */

void mock_variant(MockCtx &mc, const Variant &v)
{
	const std::string tag = std::string(v.name) + ": ";
	mc.reset_state();
	mock_hip_state *st = mc.get_state();
	{
		auto hip = create_hip_backend(mc.lib, mc.hsaco);
		CHECK(hip != nullptr, tag + "create_hip_backend");
		Opened o;
		CHECK(open_variant(v.path, o), tag + "open + parse");
		if (!hip || !o.store)
			return;
		const ModelConfig &cfg = o.cfg;
		const uint32_t L = cfg.n_layers;
		const uint32_t d = cfg.d_model;
		const uint32_t p = cfg.altup_num_inputs;
		CHECK(cfg.is_gemma3n() && cfg.has_altup() && cfg.has_laurel(),
		      tag + "Gemma 3n config");
		CHECK(hip->load_model(*o.store, cfg, 0u, L, true, true) == 0,
		      tag + "load_model uploads every AltUp / Laurel weight");
		CHECK(hip->alloc_state_paged(pool_cfg()) == 0, tag + "alloc_state_paged");
		CHECK(hip->set_hidden_tap_layers({0u}) == -ENOTSUP,
		      tag + "hidden taps are not defined for AltUp trunks");

		const std::vector<int32_t> toks = {2, 5, 11, 27, 7, 19, 3};
		const uint32_t n = static_cast<uint32_t>(toks.size());

		/* prefill, split into its three phases so each launch contract is read in isolation */
		BatchItem bi{0u, n - 1u};
		CHECK(hip->reserve_batch_kv_blocks(&bi, 1u) == 0 &&
		              hip->set_ple_tokens_slot(0u, toks.data(), 0u, n) == 0,
		      tag + "reserve + PLE");
		st->launch_log_count = 0;
		CHECK(hip->embed_tokens(toks.data(), n) == 0, tag + "embed");
		check_expand_launches(st, cfg, tag + "embed: ", false);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, L, 0u, 0u, n) == 0, tag + "prefill layers");
		check_layer_pass(st, cfg, v.spec, 0u, L, n, tag + "prefill: ");
		std::vector<float> logits(static_cast<size_t>(n) * cfg.vocab_size, 0.0f);
		st->launch_log_count = 0;
		CHECK(hip->final_norm_and_lm_head(n, true, logits.data()) == 0, tag + "lm head");
		check_unembed_launches(st, cfg, tag + "head: ");
		CHECK(count_launches(st, "logit_softcap") == 1, tag + "final logit soft-cap");
		std::vector<float> hidden(static_cast<size_t>(n) * d, 0.0f);
		st->launch_log_count = 0;
		CHECK(hip->extract_last_hidden(n, hidden.data()) == 0, tag + "extract_last_hidden");
		check_unembed_launches(st, cfg, tag + "extract: ");
		CHECK(hip->final_norm_and_lm_head(n, false, logits.data()) == 0,
		      tag + "lm head on every row");

		/* single-token decode */
		st->launch_log_count = 0;
		CHECK(decode_slot(*hip, cfg, 0u, 9, n) == 0, tag + "decode");
		check_layer_pass(st, cfg, v.spec, 0u, L, 1u, tag + "decode: ");
		CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == 0,
		      tag + "decode head");

		/* two-slot batched decode */
		CHECK(prefill_slot(*hip, cfg, 1u, toks) == 0, tag + "prefill slot 1");
		const BatchItem items[2] = {{0u, n + 1u}, {1u, n}};
		const int32_t btoks[2] = {7, 8};
		st->launch_log_count = 0;
		CHECK(hip->reserve_batch_kv_blocks(items, 2u) == 0 &&
		              hip->set_ple_tokens_batched(items, btoks, 2u) == 0 &&
		              hip->embed_tokens(btoks, 2u) == 0 &&
		              hip->run_layer_range_batched(0u, L, items, 2u) == 0,
		      tag + "batched decode");
		check_layer_pass(st, cfg, v.spec, 0u, L, 2u, tag + "batched: ");
		CHECK(hip->final_norm_and_lm_head(2u, false, logits.data()) == 0,
		      tag + "batched head");
		CHECK(hip->extract_last_hidden(2u, hidden.data()) == 0, tag + "batched extract");

		/* multimodal injection: embeddings land at row 1 and expand through the same magnitude stores */
		const int32_t t3[3] = {2, 5, 11};
		CHECK(hip->set_ple_tokens_slot(2u, t3, 0u, 3u) == 0 &&
		              hip->embed_tokens(t3, 3u) == 0,
		      tag + "embed 3 tokens");
		const uint32_t rows[1] = {1u};
		const std::vector<float> emb = det_weights(d, 777u, 0.5f);
		st->launch_log_count = 0;
		CHECK(hip->inject_token_embeddings(3u, rows, emb.data(), 1u) == 0,
		      tag + "inject_token_embeddings");
		check_expand_launches(st, cfg, tag + "inject: ", true);
		CHECK(count_launches(st, "inject_hidden_rows") == 0,
		      tag + "AltUp injection never takes the hc_mult broadcast kernel");

		/* LayerSplit hand-off: collapse residual rows (p * d_model wide) to d_model on the device */
		const std::vector<float> res =
			det_weights(static_cast<size_t>(2u) * p * d, 31u, 0.5f);
		std::vector<float> collapsed(static_cast<size_t>(2u) * d, 0.0f);
		st->launch_log_count = 0;
		CHECK(hip->scope_capability() != nullptr &&
		              hip->scope_capability()->collapse_hc_hidden(res.data(), 2u,
		                                                          collapsed.data()) == 0,
		      tag + "collapse_hc_hidden");
		check_unembed_launches(st, cfg, tag + "collapse: ");
		CHECK(count_launches(st, "rmsnorm") == 0,
		      tag + "collapse stops before the output norm");

		CHECK(hip->sync() == 0, tag + "sync");
	}
	CHECK(st->active_allocs == 0,
	      tag + "teardown frees every allocation (AltUp / Laurel scratch)");
	CHECK(st->free_while_async_pending == 0, tag + "no free while async work is pending");
}

/* Layer state of the HIP backend matches the CPU oracle for every layer of a non-default active stream. */
void mock_state_parity(MockCtx &mc, const Variant &v)
{
	const std::string tag = std::string(v.name) + " state parity: ";
	mc.reset_state();
	mock_hip_state *st = mc.get_state();
	{
		auto hip = create_hip_backend(mc.lib, mc.hsaco);
		auto cpu = create_cpu_backend();
		Opened o;
		CHECK(hip != nullptr && cpu != nullptr && open_variant(v.path, o), tag + "setup");
		if (!hip || !cpu || !o.store)
			return;
		const ModelConfig &cfg = o.cfg;
		CHECK(cfg.altup_active_idx == v.spec.altup_active_idx &&
		              cfg.altup_num_inputs == v.spec.altup_num_inputs,
		      tag + "AltUp geometry parsed");
		const KvPoolConfig kv = pool_cfg();
		CHECK(hip->load_model(*o.store, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		              cpu->load_model(*o.store, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		              hip->alloc_state_paged(kv) == 0 && cpu->alloc_state_paged(kv) == 0,
		      tag + "load + alloc");
		const std::vector<int32_t> toks = {2, 5, 11, 27, 7};
		const uint32_t n = static_cast<uint32_t>(toks.size());
		CHECK(prefill_slot(*hip, cfg, 0u, toks) == 0 &&
		              prefill_slot(*cpu, cfg, 0u, toks) == 0,
		      tag + "prefill");
		for (uint32_t l = 0u; l < cfg.n_layers; l++)
			CHECK(hip->layer_state_bytes(l, n) == cpu->layer_state_bytes(l, n),
			      tag + "layer " + std::to_string(l) + " state bytes");
		CHECK(hip->sync() == 0, tag + "sync");
	}
	CHECK(st->active_allocs == 0, tag + "teardown");
}

/* AltUp Scope steering: every token row owns p streams, so the kernel row offset is token_row * p. */
void check_steer_rows(const mock_hip_state *st, uint32_t p, uint32_t n_rows, const std::string &tag)
{
	const auto steer = launches_of(st, "scope_steer_apply_row");
	CHECK(steer.size() == n_rows, tag + "one steer launch per token row");
	if (steer.size() != n_rows)
		return;
	for (uint32_t r = 0u; r < n_rows; r++) {
		CHECK(steer[r]->args[7] == static_cast<unsigned long long>(r) * p,
		      tag + "row " + std::to_string(r) + " offset is token_row * residual_streams");
		CHECK(steer[r]->args[4] == 1u, tag + "AltUp steers a single stream per row");
	}
}

void mock_altup_steering(MockCtx &mc, const Variant &v)
{
	const std::string tag = std::string(v.name) + " steering: ";
	mc.reset_state();
	mock_hip_state *st = mc.get_state();
	{
		auto hip = create_hip_backend(mc.lib, mc.hsaco);
		Opened o;
		CHECK(hip != nullptr && open_variant(v.path, o), tag + "setup");
		if (!hip || !o.store)
			return;
		const ModelConfig &cfg = o.cfg;
		const uint32_t p = cfg.altup_num_inputs;
		CHECK(p == 4u, tag + "p = 4");
		CHECK(hip->load_model(*o.store, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		              hip->alloc_state_paged(pool_cfg()) == 0,
		      tag + "load + alloc");

		scope::ScopePlan plan;
		scope::SteerOp op;
		op.layer = 1u;
		op.add_vec = std::vector<float>(cfg.d_model, 0.25f);
		plan.steer_ops.push_back(op);

		const std::vector<int32_t> toks = {2, 5, 11};
		const uint32_t n = static_cast<uint32_t>(toks.size());
		BatchItem bi{0u, n - 1u};
		CHECK(hip->reserve_batch_kv_blocks(&bi, 1u) == 0 &&
		              hip->set_ple_tokens_slot(0u, toks.data(), 0u, n) == 0 &&
		              hip->embed_tokens(toks.data(), n) == 0,
		      tag + "prefill setup");
		auto *hip_scope = hip->scope_capability();
		CHECK(hip_scope != nullptr, tag + "ScopeCapability");
		st->launch_log_count = 0;
		hip_scope->set_scope_context(&plan, nullptr);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n) == 0, tag + "prefill");
		hip_scope->set_scope_context(nullptr, nullptr);
		check_steer_rows(st, p, n, tag + "prefill: ");

		/* three single-token slots in one batched decode: rows 0, 1, 2 */
		for (uint32_t slot = 1u; slot < 3u; slot++)
			CHECK(prefill_slot(*hip, cfg, slot, toks) == 0, tag + "prefill slot");
		const BatchItem items[3] = {{0u, n}, {1u, n}, {2u, n}};
		const int32_t btoks[3] = {7, 8, 9};
		const scope::ScopePlan *plans[3] = {&plan, &plan, &plan};
		CHECK(hip->reserve_batch_kv_blocks(items, 3u) == 0 &&
		              hip->set_ple_tokens_batched(items, btoks, 3u) == 0 &&
		              hip->embed_tokens(btoks, 3u) == 0,
		      tag + "batched setup");
		st->launch_log_count = 0;
		hip_scope->set_scope_context_batched(plans, nullptr, 3u);
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, items, 3u) == 0,
		      tag + "batched decode");
		hip_scope->set_scope_context(nullptr, nullptr);
		check_steer_rows(st, p, 3u, tag + "batched: ");
		CHECK(hip->sync() == 0, tag + "sync");
	}
	CHECK(st->active_allocs == 0, tag + "teardown");
}

/* HIP Graph decode capture: the AltUp layer body is one static launch sequence that replays at every position. */
void mock_graph_decode(MockCtx &mc, const Variant &v)
{
	const std::string tag = std::string(v.name) + " graph: ";
	ScopedGraphEnv on(nullptr);
	mc.reset_state();
	mock_hip_state *st = mc.get_state();
	{
		auto hip = create_hip_backend(mc.lib, mc.hsaco);
		Opened o;
		CHECK(hip != nullptr && open_variant(v.path, o), tag + "create + open");
		if (!hip || !o.store)
			return;
		const ModelConfig &cfg = o.cfg;
		const uint32_t L = cfg.n_layers;
		uint32_t n_sparse = 0u;
		for (uint32_t l = 0u; l < L; l++)
			n_sparse += cfg.layer_has_activation_sparsity(l) ? 1u : 0u;
		CHECK(hip->load_model(*o.store, cfg, 0u, L, true, true) == 0 &&
		              hip->alloc_state_paged(pool_cfg()) == 0,
		      tag + "load + state");
		const std::vector<int32_t> toks = {2, 5, 11, 27, 7, 19, 3};
		const uint32_t n = static_cast<uint32_t>(toks.size());
		CHECK(prefill_slot(*hip, cfg, 0u, toks) == 0, tag + "prefill stays eager");
		CHECK(st->captures == 0, tag + "a prefill chunk never captures");

		std::vector<float> logits(cfg.vocab_size, 0.0f);
		st->graph_node_log_count = 0;
		CHECK(decode_slot(*hip, cfg, 0u, 9, n) == 0 &&
		              hip->final_norm_and_lm_head(1u, true, logits.data()) == 0,
		      tag + "first decode captures");
		CHECK(st->captures == 1 && st->graph_launches == 1,
		      tag + "one capture, one launch");
		CHECK(st->illegal_capture_ops == 0 && st->capture_active == 0,
		      tag + "the captured body issues no host copy, sync or allocation");
		CHECK(count_nodes(st, "altup_predict_mix_f32") == static_cast<int>(L) &&
		              count_nodes(st, "altup_correct_mix_f32") == static_cast<int>(L) &&
		              count_nodes(st, "laurel_combine_f32") == static_cast<int>(L) &&
		              count_nodes(st, "altup_ple_add_inactive_f32") ==
		                      static_cast<int>(L) &&
		              count_nodes(st, "gaussian_topk_geglu_tanh_f32") ==
		                      static_cast<int>(n_sparse),
		      tag + "AltUp / Laurel / top-k kernels are graph nodes");
		CHECK(count_nodes(st, "altup_mag_norm_store_f32") == 0,
		      tag + "embedding expansion and unembed stay outside the captured layer "
		            "range");
		CHECK(count_nodes(st, "gqa_attention_paged_ind") +
		                      count_nodes(st, "gqa_attention_paged_splitk_ind") +
		                      count_nodes(st, "gqa_attention_paged_splitk_gqa_ind") ==
		              static_cast<int>(L),
		      tag + "every layer's attention (own or shared KV) reads DecodeStepArgs");

		for (uint32_t pos = n + 1u; pos < n + 4u; pos++) {
			CHECK(decode_slot(*hip, cfg, 0u, 4, pos) == 0, tag + "replayed decode");
			CHECK(st->captures == 1,
			      tag + "no recapture at pos " + std::to_string(pos));
		}
		CHECK(st->graph_launches == 4, tag + "every later token replays the graph");

		/* a batch of one is a single-token decode too */
		const BatchItem one[1] = {{0u, n + 4u}};
		const int32_t tok = 6;
		CHECK(hip->reserve_batch_kv_blocks(one, 1u) == 0 &&
		              hip->set_ple_tokens_batched(one, &tok, 1u) == 0 &&
		              hip->embed_tokens(&tok, 1u) == 0 &&
		              hip->run_layer_range_batched(0u, L, one, 1u) == 0,
		      tag + "batch of one");
		CHECK(st->captures == 1 && st->graph_launches == 5 && st->illegal_capture_ops == 0,
		      tag + "batch of one replays the same graph");
		CHECK(hip->sync() == 0, tag + "sync");
		hip.reset();
		CHECK(st->live_graph_execs == 0 && st->live_graphs == 0 &&
		              st->graph_bad_destroys == 0,
		      tag + "graph handles are destroyed with the backend");
	}
	CHECK(st->active_allocs == 0, tag + "teardown");
}

/*
 * The Gemma 3n kernels resolve when a Gemma 3n model loads, not at creation: an HSACO built without them still serves
 * every other family. A model that needs one fails to load when any of the seven is missing, leaking nothing.
 */
void mock_lazy_kernels(MockCtx &mc, const Variant &v)
{
	const std::string tag = "lazy kernels: ";
	Opened o;
	CHECK(open_variant(v.path, o), tag + "open");
	if (!o.store)
		return;
	mc.reset_state();
	int base = 0;
	std::vector<std::string> names;
	{
		auto hip = create_hip_backend(mc.lib, mc.hsaco);
		CHECK(hip != nullptr, tag + "create");
		if (!hip)
			return;
		base = mc.get_state()->get_fn_calls;
		for (int i = 0; i < base; i++) {
			const std::string nm = mc.function_name(i);
			for (const char *k : kGemma3nKernels)
				CHECK(nm != k, tag + "creation does not resolve " + k);
		}
		CHECK(hip->load_model(*o.store, o.cfg, 0u, o.cfg.n_layers, true, true) == 0,
		      tag + "load resolves the kernels");
		for (int i = base; i < mc.get_state()->get_fn_calls; i++)
			names.emplace_back(mc.function_name(i));
	}
	CHECK(names.size() == sizeof(kGemma3nKernels) / sizeof(kGemma3nKernels[0]),
	      tag + "exactly the seven Gemma 3n kernels are resolved at load");
	for (size_t k = 0u; k < names.size(); k++) {
		mc.reset_state();
		mc.get_state()->fail_get_fn_index = base + static_cast<int>(k);
		{
			auto hip = create_hip_backend(mc.lib, mc.hsaco);
			CHECK(hip != nullptr, tag + "creation survives a missing Gemma 3n kernel");
			if (!hip)
				continue;
			CHECK(hip->load_model(*o.store, o.cfg, 0u, o.cfg.n_layers, true, true) != 0,
			      tag + "missing " + names[k] + " fails the Gemma 3n load");
		}
		CHECK(mc.get_state()->active_allocs == 0,
		      tag + "missing " + names[k] + " leaks nothing");
	}
}

/*
 * LayerSplit: two backends own disjoint layer ranges and hand the p-stream residual (residual_dim() floats per row)
 * through a shared slot. A split that separates a KV-shared consumer from its producer is rejected at load. A third full
 * backend exports every layer's state for a PrefillDecode-style import; sizes match the CPU oracle.
 */
void mock_layer_split(MockCtx &mc, const Variant &v)
{
	const std::string tag = std::string(v.name) + " LayerSplit: ";
	mc.reset_state();
	mock_hip_state *st = mc.get_state();
	macrdna_metal_ctx_t *mctx = nullptr;
	macrdna_metal_buf_t *shared = nullptr;
	{
		Opened o;
		CHECK(open_variant(v.path, o), tag + "open");
		if (!o.store)
			return;
		const ModelConfig &cfg = o.cfg;
		CHECK(cfg.n_layers == 6u,
		      tag + "6-layer model: layers 4, 5 share the KV of layers 2, 3");
		for (uint32_t bad : {3u, 4u}) {
			auto sec = create_hip_backend(mc.lib, mc.hsaco);
			CHECK(sec != nullptr, tag + "create secondary");
			if (sec)
				CHECK(sec->load_model(*o.store, cfg, bad, cfg.n_layers, false,
				                      true) == -EINVAL,
				      tag + "split at " + std::to_string(bad) +
				              " separates shared-KV consumers from their producers "
				              "(-EINVAL)");
		}

		auto a = create_hip_backend(mc.lib, mc.hsaco);
		auto b = create_hip_backend(mc.lib, mc.hsaco);
		auto c = create_hip_backend(mc.lib, mc.hsaco);
		auto cpu = create_cpu_backend();
		CHECK(a && b && c && cpu, tag + "create");
		if (!a || !b || !c || !cpu)
			return;
		const uint32_t sp = 2u;
		CHECK(a->load_model(*o.store, cfg, 0u, sp, true, false) == 0,
		      tag + "load first half");
		CHECK(b->load_model(*o.store, cfg, sp, cfg.n_layers, false, true) == 0,
		      tag + "load second half");
		CHECK(c->load_model(*o.store, cfg, 0u, cfg.n_layers, true, true) == 0,
		      tag + "load full model");
		CHECK(cpu->load_model(*o.store, cfg, 0u, cfg.n_layers, true, true) == 0,
		      tag + "load CPU oracle");
		const KvPoolConfig kv = pool_cfg();
		CHECK(a->alloc_state_paged(kv) == 0 && b->alloc_state_paged(kv) == 0 &&
		              c->alloc_state_paged(kv) == 0 && cpu->alloc_state_paged(kv) == 0,
		      tag + "alloc");
		CHECK(macrdna_metal_ctx_create(&mctx) == 0, tag + "metal ctx");
		CHECK(macrdna_metal_hip_alloc(mctx, a->hip_alloc_fns(), 1u << 20,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0,
		      tag + "shared buffer");

		const std::vector<int32_t> toks = {2, 5, 11, 27, 7, 19, 3};
		const uint32_t n = static_cast<uint32_t>(toks.size());
		BatchItem bi{0u, n - 1u};
		CHECK(a->reserve_batch_kv_blocks(&bi, 1u) == 0 &&
		              b->reserve_batch_kv_blocks(&bi, 1u) == 0,
		      tag + "reserve");
		CHECK(a->set_ple_tokens_slot(0u, toks.data(), 0u, n) == 0 &&
		              b->set_ple_tokens_slot(0u, toks.data(), 0u, n) == 0,
		      tag + "PLE on both halves");
		st->launch_log_count = 0;
		CHECK(a->embed_tokens(toks.data(), n) == 0 &&
		              a->run_layer_range_slot(0u, sp, 0u, 0u, n) == 0,
		      tag + "first half");
		const int first_predict = count_launches(st, "altup_predict_mix_f32");
		const int first_expand = count_launches(st, "altup_mag_norm_store_f32");
		CHECK(first_predict == static_cast<int>(sp), tag + "first half runs its layers");
		CHECK(first_expand == static_cast<int>(cfg.altup_num_inputs - 1u),
		      tag + "only the embedding shard expands the streams");
		CHECK(a->write_hidden_to_shared(shared, 0u, n, true) == 0 &&
		              b->read_hidden_from_shared(shared, 0u, n, true) == 0,
		      tag + "hidden hand-off moves residual_dim() floats per row");
		st->launch_log_count = 0;
		CHECK(b->run_layer_range_slot(sp, cfg.n_layers, 0u, 0u, n) == 0,
		      tag + "second half");
		CHECK(count_launches(st, "altup_predict_mix_f32") ==
		              static_cast<int>(cfg.n_layers - sp),
		      tag + "second half runs the remaining layers");
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		st->launch_log_count = 0;
		CHECK(b->final_norm_and_lm_head(n, true, logits.data()) == 0,
		      tag + "lm head on the second half");
		check_unembed_launches(st, cfg, tag + "second half head: ");

		/* PrefillDecode: layer state of the full backend, exported then imported, matches the oracle's layout */
		CHECK(prefill_slot(*c, cfg, 0u, toks) == 0 &&
		              prefill_slot(*cpu, cfg, 0u, toks) == 0,
		      tag + "prefill full models");
		BatchItem dst{1u, n - 1u};
		CHECK(c->reserve_batch_kv_blocks(&dst, 1u) == 0, tag + "reserve import slot");
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			const size_t bytes = c->layer_state_bytes(l, n);
			CHECK(bytes == cpu->layer_state_bytes(l, n),
			      tag + "layer " + std::to_string(l) +
			              " state bytes match the CPU oracle");
			if (cfg.kv_source_layer(l) >= 0)
				CHECK(bytes == 0u, tag + "KV-shared consumer " + std::to_string(l) +
				                           " owns no state");
			if (bytes == 0u)
				continue;
			CHECK(c->export_layer_state_slot(0u, l, 0u, n, shared, 0u) == 0 &&
			              c->import_layer_state_slot(1u, l, 0u, n, shared, 0u) == 0,
			      tag + "layer " + std::to_string(l) + " state export / import");
		}
		CHECK(a->sync() == 0 && b->sync() == 0 && c->sync() == 0, tag + "sync");
	}
	if (shared)
		(void)macrdna_metal_buf_destroy(shared);
	if (mctx)
		macrdna_metal_ctx_destroy(mctx);
	CHECK(st->active_allocs == 0, tag + "teardown");
}

/* DualGpuEngine on the mock device: SingleHip, valid / invalid LayerSplit and PrefillDecode all serve Gemma 3n. */
void mock_engine_modes(MockCtx &mc, const fs::path &hf_dir)
{
	const std::string tag = "engine: ";
	const std::vector<int32_t> prompt = {2,  5, 11, 27, 7,  19, 3,  12, 8,
	                                     15, 6, 9,  14, 10, 4,  16, 20, 21};
	EngineOptions base = {};
	base.model_path = hf_dir.string();
	base.hip_lib_path = mc.lib;
	base.hsaco_path = mc.hsaco;
	base.context_len = 64u;
	base.prefill_chunk = 16u;
	base.prefix_cache_slots = 0u;
	base.wire_f32 = true;
	base.temperature = 0.0f;
	base.matmul_path = MatmulPath::Scalar;
	std::string err;

	int single_get_fn = 0;
	mc.reset_state();
	{
		EngineOptions so = base;
		so.mode = ExecMode::SingleHip;
		DualGpuEngine eng;
		RunStats rs = {};
		CHECK(eng.init(so, &err) == 0 && eng.generate(prompt, 4u, rs, nullptr, &err) == 0,
		      tag + "SingleHip: " + err);
		CHECK(rs.generated_tokens == 4u, tag + "SingleHip generated 4 tokens");
		CHECK(count_launches(mc.get_state(), "altup_predict_mix_f32") > 0,
		      tag + "SingleHip ran AltUp on the device");
		single_get_fn = mc.get_state()->get_fn_calls;
	}
	CHECK(mc.get_state()->active_allocs == 0, tag + "SingleHip teardown");

	mc.reset_state();
	{
		EngineOptions bad = base;
		bad.mode = ExecMode::LayerSplit;
		bad.first_gpu = GpuChoice::Hip;
		bad.second_gpu = GpuChoice::Hip;
		bad.split_layer = 3u;
		DualGpuEngine eng;
		CHECK(eng.init(bad, &err) == -EINVAL,
		      tag + "LayerSplit split_layer=3 separates shared-KV consumers (-EINVAL)");
	}
	CHECK(mc.get_state()->active_allocs == 0, tag + "rejected LayerSplit leaks nothing");

	mc.reset_state();
	{
		EngineOptions ls = base;
		ls.mode = ExecMode::LayerSplit;
		ls.first_gpu = GpuChoice::Hip;
		ls.second_gpu = GpuChoice::Hip;
		ls.split_layer = 2u;
		DualGpuEngine eng;
		RunStats rs = {};
		CHECK(eng.init(ls, &err) == 0 && eng.generate(prompt, 4u, rs, nullptr, &err) == 0,
		      tag + "LayerSplit split_layer=2: " + err);
		CHECK(rs.generated_tokens == 4u, tag + "LayerSplit generated 4 tokens");
		CHECK(mc.get_state()->module_load_count == 1,
		      tag + "two backends shared the cached HSACO module");
		CHECK(mc.get_state()->get_fn_calls > single_get_fn,
		      tag + "two backends served the split");
	}
	CHECK(mc.get_state()->active_allocs == 0, tag + "LayerSplit teardown");
	CHECK(mc.get_state()->module_unload_count == 1,
	      tag + "LayerSplit unloaded cached module once on teardown");

	mc.reset_state();
	{
		EngineOptions pd = base;
		pd.mode = ExecMode::PrefillDecode;
		pd.prefill_gpu = GpuChoice::Hip;
		pd.decode_gpu = GpuChoice::Hip;
		DualGpuEngine eng;
		RunStats rs = {};
		CHECK(eng.init(pd, &err) == 0 && eng.generate(prompt, 4u, rs, nullptr, &err) == 0,
		      tag + "PrefillDecode: " + err);
		CHECK(rs.generated_tokens == 4u, tag + "PrefillDecode generated 4 tokens");
	}
	CHECK(mc.get_state()->active_allocs == 0, tag + "PrefillDecode teardown");
}

std::vector<Variant> make_variants(const fs::path &root)
{
	std::vector<Variant> vs;
	auto add_gguf = [&](const char *name, Gemma3nSynthSpec spec, uint32_t seed) {
		Variant v{name, root / (std::string(name) + ".gguf"), spec};
		CHECK(write_gemma3n_gguf(v.path, spec, make_synth_weights(spec, seed)),
		      std::string("write ") + name);
		vs.push_back(std::move(v));
	};
	auto add_hf = [&](const char *name, Gemma3nSynthSpec spec, uint32_t seed) {
		Variant v{name, root / name, spec};
		fs::create_directories(v.path);
		CHECK(write_gemma3n_hf_dir(v.path, spec, make_synth_weights(spec, seed)),
		      std::string("write ") + name);
		vs.push_back(std::move(v));
	};
	Gemma3nSynthSpec base = {};
	add_gguf("gguf-f32", base, 1337u);
	Gemma3nSynthSpec q8 = base;
	q8.q8_weights = true;
	add_gguf("gguf-q8_0", q8, 1337u);
	add_hf("hf-text", base, 1337u);
	Gemma3nSynthSpec mm = base;
	mm.multimodal_hf = true;
	add_hf("hf-multimodal", mm, 1337u);
	Gemma3nSynthSpec noscale = base;
	noscale.altup_correct_scale = false;
	add_gguf("gguf-noscale", noscale, 4242u);
	/* wider MatFormer spread, every layer sparse except the last two (dense) */
	Gemma3nSynthSpec wide = base;
	wide.d_ff = {96u, 32u, 64u, 48u};
	wide.sparsity = {0.95f, 0.90f, 0.80f, 0.0f};
	add_hf("hf-matformer", wide, 2024u);
	/* two residual streams, non-zero active stream */
	Gemma3nSynthSpec p2 = base;
	p2.altup_num_inputs = 2u;
	p2.altup_active_idx = 1u;
	add_gguf("gguf-p2-active1", p2, 3131u);
	return vs;
}

void run_mock(const std::string &lib, const std::string &hsaco_in)
{
	(void)hsaco_in;
	::setenv("CINDER_NO_HIP_GRAPH", "1", 1);
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr, "dlopen mock HIP");
	if (!mock)
		return;
	MockCtx mc;
	mc.lib = lib;
	mc.get_state = reinterpret_cast<mock_hip_state *(*)()>(dlsym(mock, "mock_hip_get_state"));
	mc.reset_state = reinterpret_cast<void (*)()>(dlsym(mock, "mock_hip_reset_state"));
	mc.function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(mc.get_state && mc.reset_state && mc.function_name, "mock state accessors");
	CHECK(register_signatures(mock), "register kernel signatures");
	if (!mc.get_state || !mc.reset_state || !mc.function_name)
		return;

	/* a valid ELF stub: the mock module loader never runs a kernel */
	TempDir stub("stub");
	mc.hsaco = (stub.path / "stub.hsaco").string();
	{
		std::vector<uint8_t> elf(128u, 0u);
		elf[0] = 0x7Fu;
		elf[1] = 'E';
		elf[2] = 'L';
		elf[3] = 'F';
		std::ofstream o(mc.hsaco, std::ios::binary);
		o.write(reinterpret_cast<const char *>(elf.data()),
		        static_cast<std::streamsize>(elf.size()));
	}

	TempDir models("models");
	const std::vector<Variant> variants = make_variants(models.path);
	for (const Variant &v : variants) {
		std::printf("--- mock %s ---\n", v.name);
		mock_variant(mc, v);
	}
	/* graph capture, lazy resolution on the default dense/sparse mix and a quantized store */
	mock_graph_decode(mc, variants[2]);
	mock_graph_decode(mc, variants[1]);
	mock_lazy_kernels(mc, variants[0]);
	mock_state_parity(mc, variants.back());
	mock_altup_steering(mc, variants[0]);

	/* LayerSplit / PrefillDecode / engine topologies need layers 4, 5 to share the KV of 2, 3 (6-layer model) */
	Gemma3nSynthSpec six = {};
	six.is_swa = {true, false, true, false, true, false};
	six.d_ff = {64u, 48u, 64u, 48u, 32u, 32u};
	six.sparsity = {0.95f, 0.95f, 0.0f, 0.0f, 0.0f, 0.0f};
	six.num_kv_shared_layers = 2u;
	Variant v6{"hf-6layer", models.path / "hf_6l", six};
	fs::create_directories(v6.path);
	CHECK(write_gemma3n_hf_dir(v6.path, six, make_synth_weights(six, 9001u)),
	      "write 6-layer HF dir");
	std::printf("--- mock %s ---\n", v6.name);
	mock_layer_split(mc, v6);
	mock_engine_modes(mc, v6.path);

	/* Empty & reversed ExpertSlice regression checks for upload_expert_slice */
	{
		class SynthMoeStore final : public ModelStore
		{
		public:
			ModelConfig cfg;
			std::vector<std::pair<std::string, TensorView>> tensors;
			std::vector<uint8_t> router_bytes;
			std::vector<uint8_t> exp_gate_bytes;
			std::vector<uint8_t> exp_up_bytes;
			std::vector<uint8_t> exp_down_bytes;
			std::vector<uint8_t> fp8_gu_scales;
			std::vector<uint8_t> fp8_dn_scales;

			void rebuild_ggml(uint32_t d, uint32_t d_ff, uint32_t n_exp)
			{
				cfg = ModelConfig{};
				cfg.arch = ArchKind::Mistral;
				cfg.n_layers = 1u;
				cfg.d_model = d;
				cfg.n_heads = 2u;
				cfg.n_kv_heads = 2u;
				cfg.head_dim = d / 2u;
				cfg.d_ff = d_ff;
				cfg.d_ff_expert = d_ff;
				cfg.n_experts = n_exp;
				cfg.n_experts_used = 2u;
				cfg.vocab_size = 32u;
				cfg.max_seq_len = 64u;
				cfg.rms_eps = 1e-6f;
				cfg.rope_theta = 10000.0f;

				router_bytes.assign(
					static_cast<size_t>(n_exp) * d * sizeof(uint16_t), 0u);
				const size_t gu_rb = static_cast<size_t>(d) * sizeof(uint16_t);
				const size_t dn_rb = static_cast<size_t>(d_ff) * sizeof(uint16_t);
				exp_gate_bytes.assign(static_cast<size_t>(n_exp) * d_ff * gu_rb,
				                      0u);
				exp_up_bytes.assign(static_cast<size_t>(n_exp) * d_ff * gu_rb, 0u);
				exp_down_bytes.assign(static_cast<size_t>(n_exp) * d * dn_rb, 0u);

				tensors.clear();
				auto add = [&](const std::string &name,
				               std::initializer_list<uint64_t> dims,
				               const std::vector<uint8_t> &buf) {
					TensorView tv{};
					tv.name = name;
					tv.type = GgmlType::F16;
					tv.format = WeightFormat::GgmlBlock;
					tv.ndims = static_cast<uint32_t>(dims.size());
					uint32_t idx = 0u;
					for (uint64_t v : dims)
						tv.dims[idx++] = v;
					tv.data = buf.data();
					tv.nbytes = buf.size();
					tensors.emplace_back(name, tv);
				};
				add("blk.0.ffn_gate_inp.weight", {d, n_exp}, router_bytes);
				add("blk.0.ffn_gate_exps.weight", {d, d_ff, n_exp}, exp_gate_bytes);
				add("blk.0.ffn_up_exps.weight", {d, d_ff, n_exp}, exp_up_bytes);
				add("blk.0.ffn_down_exps.weight", {d_ff, d, n_exp}, exp_down_bytes);
			}

			void rebuild_fp8_unstrided(uint32_t d, uint32_t d_ff, uint32_t n_exp)
			{
				rebuild_ggml(d, d_ff, n_exp);
				exp_gate_bytes.assign(static_cast<size_t>(n_exp) * d_ff * d, 0u);
				exp_up_bytes.assign(static_cast<size_t>(n_exp) * d_ff * d, 0u);
				exp_down_bytes.assign(static_cast<size_t>(n_exp) * d * d_ff, 0u);
				/* 128x128 block scales (1x1 per expert for d=128, d_ff=128). */
				const size_t sr_gu = (d_ff + 127u) / 128u;
				const size_t sk_gu = (d + 127u) / 128u;
				const size_t sr_dn = (d + 127u) / 128u;
				const size_t sk_dn = (d_ff + 127u) / 128u;
				fp8_gu_scales.assign(static_cast<size_t>(n_exp) * sr_gu * sk_gu *
				                             sizeof(float),
				                     0u);
				fp8_dn_scales.assign(static_cast<size_t>(n_exp) * sr_dn * sk_dn *
				                             sizeof(float),
				                     0u);

				tensors.erase(tensors.begin() + 1, tensors.end());
				auto add_fp8 = [&](const std::string &name, uint64_t K, uint64_t R,
				                   const std::vector<uint8_t> &wbuf,
				                   const std::vector<uint8_t> &sbuf, size_t sk) {
					TensorView tv{};
					tv.name = name;
					tv.type = GgmlType::Unknown;
					tv.format = WeightFormat::Fp8Block2D;
					tv.ndims = 3u;
					tv.dims[0] = K;
					tv.dims[1] = R;
					tv.dims[2] = n_exp;
					tv.data = wbuf.data();
					tv.nbytes = wbuf.size();
					tv.bundle.format = WeightFormat::Fp8Block2D;
					tv.bundle.ggml_type = GgmlType::Unknown;
					tv.bundle.bits = 8u;
					tv.bundle.materialized = true;
					tv.bundle.n_planes = 2u;
					tv.bundle.planes[0].data = wbuf.data();
					tv.bundle.planes[0].nbytes = wbuf.size();
					tv.bundle.planes[0].dtype = PlaneDtype::F8E4M3;
					tv.bundle.planes[0].layout = PlaneLayout::RowMajor;
					tv.bundle.planes[0].row_bytes = static_cast<uint32_t>(K);
					tv.bundle.planes[0].expert_stride =
						0u; /* derived by upload_expert_slice */
					tv.bundle.planes[1].data = sbuf.data();
					tv.bundle.planes[1].nbytes = sbuf.size();
					tv.bundle.planes[1].dtype = PlaneDtype::F32;
					tv.bundle.planes[1].layout = PlaneLayout::Tiled2D;
					tv.bundle.planes[1].row_bytes =
						static_cast<uint32_t>(sk * sizeof(float));
					tv.bundle.planes[1].tile_r = 128u;
					tv.bundle.planes[1].tile_k = 128u;
					tv.bundle.planes[1].expert_stride =
						0u; /* derived by upload_expert_slice */
					tensors.emplace_back(name, tv);
				};
				add_fp8("blk.0.ffn_gate_exps.weight", d, d_ff, exp_gate_bytes,
				        fp8_gu_scales, sk_gu);
				add_fp8("blk.0.ffn_up_exps.weight", d, d_ff, exp_up_bytes,
				        fp8_gu_scales, sk_gu);
				add_fp8("blk.0.ffn_down_exps.weight", d_ff, d, exp_down_bytes,
				        fp8_dn_scales, sk_dn);
			}

			bool is_open() const override
			{
				return true;
			}
			size_t file_size() const override
			{
				return 4096u;
			}
			size_t shard_count() const override
			{
				return 1u;
			}
			const TensorView *find_tensor(const std::string &name) const override
			{
				for (const auto &kv : tensors) {
					if (kv.first == name)
						return &kv.second;
				}
				return nullptr;
			}
			void for_each_tensor(
				const std::function<void(const std::string &, const TensorView &)>
					&fn) const override
			{
				for (const auto &kv : tensors)
					fn(kv.first, kv.second);
			}
			int parse_model_config(ModelConfig &out, std::string *) const override
			{
				out = cfg;
				return 0;
			}
			int resolve_tokenizer_source(TokenizerSource &,
			                             std::string *) const override
			{
				return 0;
			}
			int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &,
			                       const uint8_t **out_ptr, size_t *out_nbytes,
			                       std::string *) const override
			{
				*out_ptr = tv.data;
				*out_nbytes = tv.nbytes;
				return 0;
			}
		};

		mc.reset_state();
		SynthMoeStore moe_store;
		moe_store.rebuild_ggml(/*d=*/16u, /*d_ff=*/32u, /*n_exp=*/4u);
		auto hip = create_hip_backend(mc.lib, mc.hsaco);
		CHECK(hip != nullptr, "empty-slice regression: create_hip_backend");
		if (hip) {
			/* Valid empty slice exp_start == exp_end == 4 on GGML: succeeds with zero allocations or H2D copies. */
			ExpertSlice empty_es{};
			empty_es.exp_start = 4u;
			empty_es.exp_end = 4u;
			empty_es.experts_only = true;
			const mock_hip_state *mst = mc.get_state();
			const int base_allocs = mst->active_allocs;
			const int base_mallocs = mst->malloc_count;
			const int base_h2d_cnt = mst->h2d_memcpy_count;
			const size_t base_h2d_bytes = mst->h2d_memcpy_bytes;
			CHECK(hip->load_model(moe_store, moe_store.cfg, 0u, 1u, false, false,
			                      empty_es) == 0,
			      "empty-slice exp_start=4,exp_end=4 succeeds on GGML");
			CHECK(mst->active_allocs == base_allocs &&
			              mst->malloc_count == base_mallocs &&
			              mst->h2d_memcpy_count == base_h2d_cnt &&
			              mst->h2d_memcpy_bytes == base_h2d_bytes,
			      "empty-slice performs zero device allocations or H2D copies on GGML");

			/* Reversed intervals [3, 1) and out-of-range [5, 4) -> -EINVAL (manifest & backend). */
			ExpertSlice rev_es{};
			rev_es.exp_start = 3u;
			rev_es.exp_end = 1u;
			rev_es.experts_only = true;
			CHECK(hip->load_model(moe_store, moe_store.cfg, 0u, 1u, false, false,
			                      rev_es) == -EINVAL,
			      "reversed expert interval [3, 1) returns -EINVAL");

			ExpertSlice rev_oob_es{};
			rev_oob_es.exp_start = 5u;
			rev_oob_es.exp_end = 4u;
			rev_oob_es.experts_only = true;
			ModelWeightManifest rev_mf{};
			CHECK(resolve_model_weights(
				      moe_store, moe_store.cfg,
				      WeightLoadPlan{0u, 1u, false, false, rev_oob_es},
				      rev_mf) == -EINVAL,
			      "out-of-range reversed expert interval [5, 4) fails before clamping");
			CHECK(hip->load_model(moe_store, moe_store.cfg, 0u, 1u, false, false,
			                      rev_oob_es) == -EINVAL,
			      "out-of-range reversed expert interval [5, 4) returns -EINVAL");

			/* Valid empty slice exp_start == exp_end == 2 on 2-plane FP8 with unstrided planes (expert_stride==0). */
			moe_store.rebuild_fp8_unstrided(/*d=*/128u, /*d_ff=*/128u, /*n_exp=*/4u);
			ExpertSlice mid_empty{};
			mid_empty.exp_start = 2u;
			mid_empty.exp_end = 2u;
			mid_empty.experts_only = true;
			const int fp8_base_allocs = mst->active_allocs;
			const int fp8_base_mallocs = mst->malloc_count;
			const int fp8_base_h2d_cnt = mst->h2d_memcpy_count;
			const size_t fp8_base_h2d_bytes = mst->h2d_memcpy_bytes;
			CHECK(hip->load_model(moe_store, moe_store.cfg, 0u, 1u, false, false,
			                      mid_empty) == 0,
			      "empty-slice exp_start=2,exp_end=2 succeeds on unstrided FP8");
			CHECK(mst->active_allocs == fp8_base_allocs &&
			              mst->malloc_count == fp8_base_mallocs &&
			              mst->h2d_memcpy_count == fp8_base_h2d_cnt &&
			              mst->h2d_memcpy_bytes == fp8_base_h2d_bytes,
			      "empty-slice performs zero device allocations or H2D copies on FP8");

			/* Direct HIP-layer empty-slice metadata derivation & interval checks (backend_hip.h). */
			const TensorView *fp8_gate =
				moe_store.find_tensor("blk.0.ffn_gate_exps.weight");
			CHECK(fp8_gate != nullptr, "FP8 gate_exps fixture present");
			if (fp8_gate) {
				HipExpertWeight ew{};
				CHECK(derive_hip_empty_expert_slice(*fp8_gate, 2u, 2u, ew) == 0,
				      "derive_hip_empty_expert_slice succeeds for FP8 [2, 2)");
				CHECK(ew.n_local == 0u && ew.n_planes == 2u &&
				              ew.bufs[0] == nullptr && ew.bufs[1] == nullptr &&
				              ew.expert_stride[0] == 16384u &&
				              ew.expert_stride[1] == 4u,
				      "FP8 empty slice derives expert_stride = {16384, 4}");

				CHECK(derive_hip_empty_expert_slice(*fp8_gate, 3u, 1u, ew) ==
				              -EINVAL,
				      "HIP layer rejects reversed [3, 1) with -EINVAL");
				CHECK(derive_hip_empty_expert_slice(*fp8_gate, 5u, 4u, ew) ==
				              -EINVAL,
				      "HIP layer rejects out-of-range reversed [5, 4) with "
				      "-EINVAL");
				CHECK(derive_hip_empty_expert_slice(*fp8_gate, 5u, 5u, ew) ==
				              -EINVAL,
				      "HIP layer rejects out-of-range empty [5, 5) with -EINVAL");
				CHECK(derive_hip_empty_expert_slice(*fp8_gate, 1u, 2u, ew) ==
				              -EINVAL,
				      "HIP layer empty helper rejects non-empty [1, 2) with "
				      "-EINVAL");
			}

			auto make_plane = [](const uint8_t *data, size_t nbytes, uint32_t row_bytes,
			                     PlaneDtype dtype, PlaneLayout layout,
			                     uint16_t tile_r = 1u, uint16_t tile_k = 1u,
			                     uint64_t expert_stride = 0u) {
				WeightPlane wp{};
				wp.data = data;
				wp.nbytes = nbytes;
				wp.row_bytes = row_bytes;
				wp.expert_stride = expert_stride;
				wp.dtype = dtype;
				wp.layout = layout;
				wp.tile_r = tile_r;
				wp.tile_k = tile_k;
				wp.tile_row_phase = 0u;
				return wp;
			};

			/* FP8 with shared InputVec scale (expert_stride == 0 stays 0) & OutputVec scale. */
			{
				const uint32_t d = 128u, r = 128u, n_exp = 4u;
				std::vector<uint8_t> wbuf(static_cast<size_t>(n_exp) * r * d, 0u);
				std::vector<uint8_t> s_in(sizeof(float), 0u);
				TensorView tv_in{};
				tv_in.name = "fp8.inputvec";
				tv_in.type = GgmlType::Unknown;
				tv_in.format = WeightFormat::Fp8Block2D;
				tv_in.ndims = 3u;
				tv_in.dims[0] = d;
				tv_in.dims[1] = r;
				tv_in.dims[2] = n_exp;
				tv_in.data = wbuf.data();
				tv_in.nbytes = wbuf.size();
				tv_in.bundle.format = WeightFormat::Fp8Block2D;
				tv_in.bundle.ggml_type = GgmlType::Unknown;
				tv_in.bundle.bits = 8u;
				tv_in.bundle.materialized = true;
				tv_in.bundle.n_planes = 2u;
				tv_in.bundle.planes[0] =
					make_plane(wbuf.data(), wbuf.size(), d, PlaneDtype::F8E4M3,
				                   PlaneLayout::RowMajor);
				tv_in.bundle.planes[1] =
					make_plane(s_in.data(), s_in.size(), 0u, PlaneDtype::F32,
				                   PlaneLayout::InputVec);
				HipExpertWeight ew_in{};
				CHECK(derive_hip_empty_expert_slice(tv_in, 4u, 4u, ew_in) == 0,
				      "FP8 InputVec empty slice succeeds");
				CHECK(ew_in.expert_stride[0] == 16384u &&
				              ew_in.expert_stride[1] == 0u,
				      "FP8 shared InputVec auxiliary stride remains 0");

				std::vector<uint8_t> s_out(
					static_cast<size_t>(n_exp) * r * sizeof(float), 0u);
				TensorView tv_out = tv_in;
				tv_out.bundle.planes[1] =
					make_plane(s_out.data(), s_out.size(), sizeof(float),
				                   PlaneDtype::F32, PlaneLayout::OutputVec);
				HipExpertWeight ew_out{};
				CHECK(derive_hip_empty_expert_slice(tv_out, 2u, 2u, ew_out) == 0,
				      "FP8 OutputVec empty slice succeeds");
				CHECK(ew_out.expert_stride[0] == 16384u &&
				              ew_out.expert_stride[1] == 512u,
				      "FP8 per-expert OutputVec derives stride 512");
			}

			/* GGUF Q4_0 (1-plane and 2-plane with shared InputVec global scale). */
			{
				const uint32_t d = 128u, r = 128u, n_exp = 4u;
				const size_t rb = ggml_row_nbytes(GgmlType::Q4_0, d); /* 72 */
				std::vector<uint8_t> qbuf(static_cast<size_t>(n_exp) * r * rb, 0u);
				TensorView tv_q4{};
				tv_q4.name = "ggml.q4_0";
				tv_q4.type = GgmlType::Q4_0;
				tv_q4.format = WeightFormat::GgmlBlock;
				tv_q4.ndims = 3u;
				tv_q4.dims[0] = d;
				tv_q4.dims[1] = r;
				tv_q4.dims[2] = n_exp;
				tv_q4.data = qbuf.data();
				tv_q4.nbytes = qbuf.size();
				HipExpertWeight ew_q4{};
				CHECK(derive_hip_empty_expert_slice(tv_q4, 1u, 1u, ew_q4) == 0,
				      "GGUF Q4_0 empty slice succeeds");
				CHECK(ew_q4.type == GgmlType::Q4_0 && ew_q4.n_planes == 1u &&
				              ew_q4.expert_stride[0] == 9216u,
				      "GGUF Q4_0 empty slice derives expert_stride = 9216");

				float gs = 1.0f;
				TensorView tv_q4_gs = tv_q4;
				tv_q4_gs.bundle.format = WeightFormat::GgmlBlock;
				tv_q4_gs.bundle.ggml_type = GgmlType::Q4_0;
				tv_q4_gs.bundle.format_flags = kGgmlFlagHasGlobalScale;
				tv_q4_gs.bundle.materialized = true;
				tv_q4_gs.bundle.n_planes = 2u;
				tv_q4_gs.bundle.planes[0] = make_plane(
					qbuf.data(), qbuf.size(), static_cast<uint32_t>(rb),
					PlaneDtype::U8, PlaneLayout::RowMajor);
				tv_q4_gs.bundle.planes[1] = make_plane(
					reinterpret_cast<const uint8_t *>(&gs), sizeof(gs), 0u,
					PlaneDtype::F32, PlaneLayout::InputVec);
				HipExpertWeight ew_q4_gs{};
				CHECK(derive_hip_empty_expert_slice(tv_q4_gs, 4u, 4u, ew_q4_gs) ==
				              0,
				      "GGUF Q4_0 + shared global scale empty slice succeeds");
				CHECK(ew_q4_gs.expert_stride[0] == 9216u &&
				              ew_q4_gs.expert_stride[1] == 0u,
				      "GGUF Q4_0 shared InputVec scale stride remains 0");
			}

			/* MLX Affine (4-bit, group_size=64, 3-plane unstrided). */
			{
				const uint32_t d = 128u, r = 128u, n_exp = 4u, bits = 4u, gs = 64u;
				const uint32_t w_rb = (d / 32u) * bits * 4u; /* 64 */
				const uint32_t s_rb = (d / gs) * 2u;         /* 4 */
				const uint32_t b_rb = (d / gs) * 2u;         /* 4 */
				std::vector<uint8_t> wbuf(static_cast<size_t>(n_exp) * r * w_rb,
				                          0u);
				std::vector<uint8_t> sbuf(static_cast<size_t>(n_exp) * r * s_rb,
				                          0u);
				std::vector<uint8_t> bbuf(static_cast<size_t>(n_exp) * r * b_rb,
				                          0u);
				TensorView tv_mlx{};
				tv_mlx.name = "mlx.q4";
				tv_mlx.type = GgmlType::Unknown;
				tv_mlx.format = WeightFormat::MlxAffine;
				tv_mlx.ndims = 3u;
				tv_mlx.dims[0] = d;
				tv_mlx.dims[1] = r;
				tv_mlx.dims[2] = n_exp;
				tv_mlx.data = wbuf.data();
				tv_mlx.nbytes = wbuf.size();
				tv_mlx.bundle.format = WeightFormat::MlxAffine;
				tv_mlx.bundle.ggml_type = GgmlType::Unknown;
				tv_mlx.bundle.bits = bits;
				tv_mlx.bundle.group_size = gs;
				tv_mlx.bundle.materialized = true;
				tv_mlx.bundle.n_planes = 3u;
				tv_mlx.bundle.planes[0] =
					make_plane(wbuf.data(), wbuf.size(), w_rb, PlaneDtype::U32,
				                   PlaneLayout::RowMajor);
				tv_mlx.bundle.planes[1] =
					make_plane(sbuf.data(), sbuf.size(), s_rb, PlaneDtype::F16,
				                   PlaneLayout::RowMajor);
				tv_mlx.bundle.planes[2] =
					make_plane(bbuf.data(), bbuf.size(), b_rb, PlaneDtype::F16,
				                   PlaneLayout::RowMajor);
				HipExpertWeight ew_mlx{};
				CHECK(derive_hip_empty_expert_slice(tv_mlx, 0u, 0u, ew_mlx) == 0,
				      "MlxAffine empty slice succeeds");
				CHECK(ew_mlx.expert_stride[0] == 8192u &&
				              ew_mlx.expert_stride[1] == 512u &&
				              ew_mlx.expert_stride[2] == 512u,
				      "MlxAffine empty slice derives strides {8192, 512, 512}");
			}

			/* NVFP4 with shared InputVec global_scale and shared OpaqueBlob input_scale. */
			{
				const uint32_t d = 128u, r = 128u, n_exp = 4u;
				const uint32_t w_rb = d / 2u;                           /* 64 */
				const uint32_t s_rb = d / 16u;                          /* 8 */
				const uint64_t w_str = static_cast<uint64_t>(r) * w_rb; /* 8192 */
				const uint64_t s_str = static_cast<uint64_t>(r) * s_rb; /* 1024 */
				std::vector<uint8_t> wbuf(static_cast<size_t>(n_exp) * w_str, 0u);
				std::vector<uint8_t> sbuf(static_cast<size_t>(n_exp) * s_str, 0u);
				float gs = 1.0f;
				float is = 1.0f;
				TensorView tv_fp4{};
				tv_fp4.name = "fp4.nvfp4";
				tv_fp4.type = GgmlType::Unknown;
				tv_fp4.format = WeightFormat::Fp4;
				tv_fp4.ndims = 3u;
				tv_fp4.dims[0] = d;
				tv_fp4.dims[1] = r;
				tv_fp4.dims[2] = n_exp;
				tv_fp4.data = wbuf.data();
				tv_fp4.nbytes = wbuf.size();
				tv_fp4.bundle.format = WeightFormat::Fp4;
				tv_fp4.bundle.ggml_type = GgmlType::Unknown;
				tv_fp4.bundle.bits = 4u;
				tv_fp4.bundle.group_size = 16u;
				tv_fp4.bundle.format_flags =
					kFp4FlagHasGlobalScale | kFp4FlagHasInputScale;
				tv_fp4.bundle.materialized = true;
				tv_fp4.bundle.n_planes = 4u;
				tv_fp4.bundle.planes[0] =
					make_plane(wbuf.data(), wbuf.size(), w_rb, PlaneDtype::U8,
				                   PlaneLayout::RowMajor, 1u, 1u, w_str);
				tv_fp4.bundle.planes[1] = make_plane(
					sbuf.data(), sbuf.size(), s_rb, PlaneDtype::F8E4M3,
					PlaneLayout::Tiled2D, 1u, 16u, s_str);
				tv_fp4.bundle.planes[2] = make_plane(
					reinterpret_cast<const uint8_t *>(&gs), sizeof(gs), 0u,
					PlaneDtype::F32, PlaneLayout::InputVec);
				tv_fp4.bundle.planes[3] = make_plane(
					reinterpret_cast<const uint8_t *>(&is), sizeof(is), 0u,
					PlaneDtype::F32, PlaneLayout::OpaqueBlob);
				HipExpertWeight ew_fp4{};
				CHECK(derive_hip_empty_expert_slice(tv_fp4, 2u, 2u, ew_fp4) == 0,
				      "FP4 empty slice with shared auxiliary planes succeeds");
				CHECK(ew_fp4.expert_stride[0] == 8192u &&
				              ew_fp4.expert_stride[1] == 1024u &&
				              ew_fp4.expert_stride[2] == 0u &&
				              ew_fp4.expert_stride[3] == 0u,
				      "FP4 shared InputVec and OpaqueBlob strides remain 0");
			}

			/* EXL3 with shared InputVec suh (expert_stride == 0) and OutputVec svh. */
			{
				const uint32_t d = 128u, r = 128u, n_exp = 4u, halves = 8u;
				const uint64_t tb = exl3_trellis_nbytes(d, r, halves);
				const uint64_t svh_str = static_cast<uint64_t>(r) * sizeof(float);
				std::vector<uint8_t> tbuf(static_cast<size_t>(n_exp) * tb, 0u);
				std::vector<uint8_t> suh(static_cast<size_t>(d) * sizeof(float),
				                         0u);
				std::vector<uint8_t> svh(static_cast<size_t>(n_exp) * svh_str, 0u);
				TensorView tv_exl3{};
				tv_exl3.name = "exl3.h8";
				tv_exl3.type = GgmlType::Unknown;
				tv_exl3.format = WeightFormat::Exl3;
				tv_exl3.ndims = 3u;
				tv_exl3.dims[0] = d;
				tv_exl3.dims[1] = r;
				tv_exl3.dims[2] = n_exp;
				tv_exl3.data = tbuf.data();
				tv_exl3.nbytes = tbuf.size();
				tv_exl3.bundle.format = WeightFormat::Exl3;
				tv_exl3.bundle.ggml_type = GgmlType::Unknown;
				tv_exl3.bundle.bits = halves / 2u;
				tv_exl3.bundle.group_size = kExl3HadamardDim;
				tv_exl3.bundle.format_flags =
					static_cast<uint32_t>(Exl3Codebook::Mcg);
				tv_exl3.bundle.format_meta[0] = halves;
				tv_exl3.bundle.format_meta[1] = r;
				tv_exl3.bundle.materialized = true;
				tv_exl3.bundle.n_planes = 3u;
				tv_exl3.bundle.planes[0] = make_plane(
					tbuf.data(), tbuf.size(), 0u, PlaneDtype::I16,
					PlaneLayout::OpaqueBlob, kExl3TileDim, kExl3TileDim, tb);
				tv_exl3.bundle.planes[1] =
					make_plane(suh.data(), suh.size(), 0u, PlaneDtype::F32,
				                   PlaneLayout::InputVec);
				tv_exl3.bundle.planes[2] = make_plane(
					svh.data(), svh.size(), sizeof(float), PlaneDtype::F32,
					PlaneLayout::OutputVec, 1u, 1u, svh_str);
				HipExpertWeight ew_exl3{};
				CHECK(derive_hip_empty_expert_slice(tv_exl3, 3u, 3u, ew_exl3) == 0,
				      "EXL3 empty slice succeeds");
				CHECK(ew_exl3.expert_stride[0] == tb &&
				              ew_exl3.expert_stride[1] == 0u &&
				              ew_exl3.expert_stride[2] == svh_str,
				      "EXL3 derives trellis/svh strides and keeps shared suh "
				      "stride 0");
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 3. Live R9700 parity vs the FP32 CPU oracle                                */
/* -------------------------------------------------------------------------- */

std::unique_ptr<ComputeBackend> make_live_hip(const std::string &hsaco)
{
	const char *lib = std::getenv("CINDER_HIP_LIB");
	return create_hip_backend(lib ? lib : "", hsaco);
}

struct Paths {
	std::vector<float> prefill, decode, batched, hidden;
};

/* Prefill, token-by-token decode on slot 1, two-slot batched decode and extract_last_hidden. */
bool eval_paths(ComputeBackend &b, Opened &o, Paths &out)
{
	const ModelConfig &cfg = o.cfg;
	if (b.load_model(*o.store, cfg, 0u, cfg.n_layers, true, true) != 0 ||
	    b.alloc_state_paged(pool_cfg()) != 0)
		return false;
	const std::vector<int32_t> toks = {2, 5, 11, 27, 7, 19, 3};
	const uint32_t n = static_cast<uint32_t>(toks.size());
	out.prefill.assign(cfg.vocab_size, 0.0f);
	if (prefill_slot(b, cfg, 0u, toks) != 0 ||
	    b.final_norm_and_lm_head(n, true, out.prefill.data()) != 0)
		return false;
	out.hidden.assign(static_cast<size_t>(n) * cfg.d_model, 0.0f);
	if (b.extract_last_hidden(n, out.hidden.data()) != 0)
		return false;
	out.decode.assign(cfg.vocab_size, 0.0f);
	for (uint32_t i = 0u; i < n; i++) {
		if (decode_slot(b, cfg, 1u, toks[i], i) != 0)
			return false;
		if (i + 1u == n && b.final_norm_and_lm_head(1u, true, out.decode.data()) != 0)
			return false;
	}
	const int32_t nt[2] = {9, 4};
	const BatchItem items[2] = {{0u, n}, {1u, n}};
	out.batched.assign(2u * cfg.vocab_size, 0.0f);
	if (b.reserve_batch_kv_blocks(items, 2u) != 0 ||
	    b.set_ple_tokens_batched(items, nt, 2u) != 0 || b.embed_tokens(nt, 2u) != 0 ||
	    b.run_layer_range_batched(0u, cfg.n_layers, items, 2u) != 0 ||
	    b.final_norm_and_lm_head(2u, false, out.batched.data()) != 0)
		return false;
	return b.sync() == 0;
}

void live_variant(const std::string &hsaco, const Variant &v)
{
	const std::string t = std::string("live ") + v.name + ": ";
	Opened o;
	if (!open_variant(v.path, o)) {
		CHECK(false, t + "open + parse");
		return;
	}
	auto cpu = create_cpu_backend();
	auto hip = make_live_hip(hsaco);
	if (!cpu || !hip) {
		CHECK(false, t + "backends");
		return;
	}
	Paths c, h;
	CHECK(eval_paths(*cpu, o, c), t + "CPU oracle paths");
	CHECK(eval_paths(*hip, o, h), t + "HIP paths");
	/* the live matmul path rounds weights through FP16 on matrix cores; the oracle is FP32 */
	const float tol = v.spec.q8_weights ? 8e-2f : 5e-2f;
	auto close = [&](const std::vector<float> &x, const std::vector<float> &y,
	                 const char *what) {
		CHECK(max_abs_diff(x, y) < tol && cosine_sim(x, y) > 0.9995,
		      t + what + " (max_abs=" + std::to_string(max_abs_diff(x, y)) + ")");
	};
	close(c.prefill, h.prefill, "prefill logits match the oracle");
	close(c.decode, h.decode, "step-decode logits match the oracle");
	close(c.batched, h.batched, "batched decode logits match the oracle");
	close(c.hidden, h.hidden, "extract_last_hidden matches the oracle");
	close(h.prefill, h.decode, "HIP prefill == HIP token-by-token decode");
}

void run_live(const std::string &hsaco)
{
	auto probe = make_live_hip(hsaco);
	if (!probe) {
		if (const char *req = std::getenv("CINDER_REQUIRE_HIP"); req && req[0] == '1') {
			CHECK(false, "live R9700 HIP device required (CINDER_REQUIRE_HIP=1) but "
			             "none is attached");
			return;
		}
		std::printf("[SKIP] live R9700 parity: no HIP device / daemon attached (not a "
		            "hardware pass)\n");
		g_skips++;
		return;
	}
	probe.reset();
	TempDir models("live");
	for (const Variant &v : make_variants(models.path))
		live_variant(hsaco, v);
}

} /* namespace */

int main(int argc, char **argv)
{
	const char *env_hsaco = std::getenv("CINDER_HSACO");
	const std::string hsaco = env_hsaco ? env_hsaco : "build/engine/r9700_ops.hsaco";

	test_hsaco_symbols(hsaco);
	if (argc > 1)
		run_mock(argv[1], hsaco);
	else
		run_live(hsaco);

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_ws1f_hip: %d FAILED\n", g_failures);
		return 1;
	}
	std::printf("test_engine_ws1f_hip: ok (%d checks, %d skipped section%s)\n", g_checks,
	            g_skips, g_skips == 1 ? "" : "s");
	return 0;
}
