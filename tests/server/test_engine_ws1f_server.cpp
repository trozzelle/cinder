/*
 * Cinder: tests/test_engine_ws1f_server.cpp
 *
 * Offline CPU + ASan/UBSan HTTP integration tests for Google Gemma 3n text (ArchKind::Gemma3n) served
 * through the real CinderServer on an ephemeral loopback port:
 *   - synthetic GGUF, HF text and HF multimodal (vision/audio stripped) checkpoints with MatFormer
 *     per-layer d_ff, Gaussian Top-K sparsity, cross-layer KV sharing, AltUp p=4, Laurel and
 *     stateless token PLE
 *   - /v1/chat/completions + /v1/completions + SSE exact-text parity with a PrefixCache-free reference
 *   - PrefixCache RAM hits and .cpx disk persistence across a server restart
 *   - concurrent multi-slot decode
 *   - valid / invalid LayerSplit and PrefillDecode parity with SingleCpu
 *   - the AltUp / Laurel / token-PLE scratch VRAM estimate
 *
 * Run with `--metal` to additionally compare SingleMetal (with the PrefixCache) against SingleCpu.
 */

#include "formats/gguf.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "quant/quant_encode.h"
#include "quant/quant_format.h"
#include "runtime/scheduler/scheduler.h"
#include "server/server.h"

#include <arpa/inet.h>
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
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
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
		       ("cinder_ws1f_srv_" + std::string(tag) + "_" + std::to_string(::getpid()) +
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
	void add_i32_array(const std::string &k, const std::vector<int32_t> &vals)
	{
		Kv kv{k, 9u, {}};
		append_u32(kv.payload, 5u);
		append_u64(kv.payload, vals.size());
		for (int32_t v : vals)
			append_u32(kv.payload, static_cast<uint32_t>(v));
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

/* Byte-level ASCII vocabulary: 0..4 specials, 5..98 printable ASCII, 99 space, 100 newline, rest filler. */
std::vector<std::string> synth_tokens(uint32_t vocab_size)
{
	std::vector<std::string> toks(vocab_size);
	for (uint32_t i = 0u; i < vocab_size; i++) {
		if (i == 0u)
			toks[i] = "<pad>";
		else if (i == 1u)
			toks[i] = "<eos>";
		else if (i == 2u)
			toks[i] = "<bos>";
		else if (i == 3u)
			toks[i] = "<start_of_turn>";
		else if (i == 4u)
			toks[i] = "<end_of_turn>";
		else if (i <= 98u)
			toks[i] = std::string(1, static_cast<char>(33u + (i - 5u)));
		else if (i == 99u)
			toks[i] = "\xC4\xA0";
		else if (i == 100u)
			toks[i] = "\xC4\x8A";
		else
			toks[i] = "t" + std::to_string(i);
	}
	return toks;
}

std::string make_gemma3n_tokenizer_json(uint32_t vocab_size)
{
	const std::vector<std::string> toks = synth_tokens(vocab_size);
	std::string j =
		R"({"version":"1.0","pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},)"
		R"("model":{"type":"BPE","vocab":{)";
	for (uint32_t i = 0u; i < vocab_size; i++) {
		if (i > 0u)
			j += ",";
		std::string esc;
		for (char c : toks[i]) {
			if (c == '"' || c == '\\')
				esc += '\\';
			esc += c;
		}
		j += "\"" + esc + "\":" + std::to_string(i);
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
	uint32_t vocab_size = 128u;
	uint32_t vocab_ple = 64u;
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

	const std::vector<std::string> toks = synth_tokens(s.vocab_size);
	std::vector<int32_t> tok_types(s.vocab_size, 1);
	for (uint32_t i = 0u; i < std::min<uint32_t>(5u, s.vocab_size); i++)
		tok_types[i] = 3; /* GGUF control / special token */
	g.add_string("tokenizer.ggml.model", "gpt2");
	g.add_str_array("tokenizer.ggml.tokens", toks);
	g.add_i32_array("tokenizer.ggml.token_type", tok_types);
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
/* ---- HTTP helpers ---- */
std::string http_request(uint16_t port, const std::string &method, const std::string &path,
                         const std::string &body = "")
{
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return "";
	sockaddr_in sa = {};
	sa.sin_family = AF_INET;
	sa.sin_port = htons(port);
	::inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return "";
	}
	std::string req =
		method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
	if (!body.empty())
		req += "Content-Type: application/json\r\nContent-Length: " +
		       std::to_string(body.size()) + "\r\n";
	req += "\r\n" + body;
	size_t sent = 0u;
	while (sent < req.size()) {
		const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
		if (n <= 0)
			break;
		sent += static_cast<size_t>(n);
	}
	std::string resp;
	char buf[4096];
	for (;;) {
		const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		resp.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return resp;
}

bool is_ok(const std::string &resp)
{
	return resp.rfind("HTTP/1.1 200", 0) == 0u;
}

std::string http_body(const std::string &resp)
{
	const size_t pos = resp.find("\r\n\r\n");
	return pos == std::string::npos ? std::string() : resp.substr(pos + 4u);
}

struct Reply {
	bool ok = false;
	std::string text;
	std::string object;
	int64_t cached = -1;
	int64_t completion_tokens = -1;
};

int64_t usage_int(const JsonValue &root, bool details, const char *key)
{
	const JsonValue *u = root.find("usage");
	if (!u || !u->is_object())
		return -1;
	if (!details) {
		const JsonValue *v = u->find(key);
		return v ? v->as_int(-1) : -1;
	}
	const JsonValue *d = u->find("prompt_tokens_details");
	if (!d || !d->is_object())
		return 0; /* the server omits prompt_tokens_details when nothing was cached */
	const JsonValue *v = d->find(key);
	return v ? v->as_int(-1) : -1;
}

std::string json_escape(const std::string &s)
{
	JsonValue v = s;
	return json_stringify(v);
}

/* Every chat carries the same system prompt so PrefixCache checkpoints (and hits) at its boundary. */
std::string chat_body(const std::string &user, bool stream, uint32_t max_tokens = 8u)
{
	return "{\"model\":\"m\",\"max_tokens\":" + std::to_string(max_tokens) +
	       ",\"temperature\":0,\"messages\":[{\"role\":\"system\",\"content\":\"You are a "
	       "concise assistant.\"},"
	       "{\"role\":\"user\",\"content\":" +
	       json_escape(user) + "}]" +
	       (stream ? ",\"stream\":true,\"stream_options\":{\"include_usage\":true}" : "") + "}";
}

std::string completion_body(const std::string &prompt, bool stream)
{
	return "{\"model\":\"m\",\"max_tokens\":6,\"temperature\":0,\"prompt\":" +
	       json_escape(prompt) +
	       (stream ? ",\"stream\":true,\"stream_options\":{\"include_usage\":true}" : "") + "}";
}

Reply parse_reply(const std::string &resp, bool stream, bool chat)
{
	Reply r;
	r.ok = is_ok(resp);
	if (!r.ok)
		return r;
	const std::string body = http_body(resp);
	std::string err;
	if (!stream) {
		JsonValue j;
		if (json_parse(body, j, &err) != 0 || !j.is_object()) {
			r.ok = false;
			return r;
		}
		const JsonValue *obj = j.find("object");
		if (obj && obj->is_string())
			r.object = obj->as_string();
		const JsonValue *ch = j.find("choices");
		if (ch && ch->is_array() && !ch->as_array().empty()) {
			const JsonValue &c0 = ch->as_array()[0];
			const JsonValue *t =
				chat ? (c0.find("message") ? c0.find("message")->find("content")
			                                   : nullptr)
				     : c0.find("text");
			if (t && t->is_string())
				r.text = t->as_string();
		}
		r.cached = usage_int(j, true, "cached_tokens");
		r.completion_tokens = usage_int(j, false, "completion_tokens");
		return r;
	}
	size_t pos = 0u;
	bool done = false;
	while ((pos = body.find("data: ", pos)) != std::string::npos) {
		pos += 6u;
		const size_t nl = body.find('\n', pos);
		std::string payload =
			nl == std::string::npos ? body.substr(pos) : body.substr(pos, nl - pos);
		if (!payload.empty() && payload.back() == '\r')
			payload.pop_back();
		if (payload == "[DONE]") {
			done = true;
			break;
		}
		JsonValue j;
		if (json_parse(payload, j, &err) != 0 || !j.is_object())
			continue;
		const JsonValue *ch = j.find("choices");
		if (ch && ch->is_array() && !ch->as_array().empty()) {
			const JsonValue &c0 = ch->as_array()[0];
			const JsonValue *t =
				chat ? (c0.find("delta") ? c0.find("delta")->find("content")
			                                 : nullptr)
				     : c0.find("text");
			if (t && t->is_string())
				r.text += t->as_string();
		}
		if (j.find("usage")) {
			r.cached = usage_int(j, true, "cached_tokens");
			r.completion_tokens = usage_int(j, false, "completion_tokens");
		}
	}
	r.ok = done;
	return r;
}

Reply post(uint16_t port, const char *path, const std::string &body, bool stream, bool chat)
{
	return parse_reply(http_request(port, "POST", path, body), stream, chat);
}

/* ---- Server harness ---- */
ServerOptions make_server_options(const fs::path &model, ExecMode mode)
{
	ServerOptions s;
	s.host = "127.0.0.1";
	s.port = 0u;
	s.model_alias = "m";
	s.engine.model_path = model.string();
	s.engine.mode = mode;
	s.engine.first_gpu = GpuChoice::Cpu;
	s.engine.second_gpu = GpuChoice::Cpu;
	s.engine.prefill_gpu = GpuChoice::Cpu;
	s.engine.decode_gpu = GpuChoice::Cpu;
	s.engine.context_len = 256u;
	s.engine.prefill_chunk = 16u;
	s.engine.prefill_chunk_explicit = true;
	s.engine.max_batch_size = 2u;
	s.engine.max_tokens = 8u;
	s.engine.temperature = 0.0f;
	s.engine.prefix_cache_slots = 4u;
	if (mode == ExecMode::LayerSplit)
		s.engine.split_layer = 2u;
	if (mode == ExecMode::PrefillDecode) {
		s.engine.pd_min_prompt_tokens = 1u;
		s.engine.wire_f32 = true;
	}
	if (mode == ExecMode::SingleMetal)
		s.engine.first_gpu = GpuChoice::Metal;
	return s;
}

bool start_server(CinderServer &srv, const ServerOptions &so, const std::string &what)
{
	std::string err;
	const bool ok = srv.start(so, &err) == 0 && srv.wait_ready(30000u, &err) == 0;
	CHECK(ok, what + ": start server " + err);
	return ok;
}

const char *kPromptA = "hello world, how are you today?";
const char *kPromptB = "the quick brown fox jumps over";
const char *kPromptC = "altup and laurel sparsity";

/* PrefixCache-free SingleCpu reference text for kPromptA/B/C (chat). */
bool reference_texts(const fs::path &model, const std::string &name, std::string ref[3])
{
	const char *prompts[3] = {kPromptA, kPromptB, kPromptC};
	ServerOptions so = make_server_options(model, ExecMode::SingleCpu);
	so.engine.prefix_cache_slots = 0u;
	CinderServer srv;
	if (!start_server(srv, so, name + " reference"))
		return false;
	for (int i = 0; i < 3; i++) {
		const Reply r = post(srv.bound_port(), "/v1/chat/completions",
		                     chat_body(prompts[i], false), false, true);
		CHECK(r.ok && r.object == "chat.completion" && r.completion_tokens >= 1 &&
		              r.cached == 0 && !r.text.empty(),
		      name + ": reference chat ok");
		ref[i] = r.text;
	}
	srv.stop();
	return true;
}

void test_checkpoint(const std::string &name, const fs::path &model)
{
	std::printf("--- %s ---\n", name.c_str());
	const char *prompts[3] = {kPromptA, kPromptB, kPromptC};
	std::string ref[3];
	if (!reference_texts(model, name, ref))
		return;

	ServerOptions so = make_server_options(model, ExecMode::SingleCpu);
	CinderServer srv;
	if (!start_server(srv, so, name))
		return;
	const uint16_t port = srv.bound_port();

	/* Cold chat, then a second user turn behind the same system prompt hits the in-RAM PrefixCache */
	const Reply cold =
		post(port, "/v1/chat/completions", chat_body(kPromptA, false), false, true);
	CHECK(cold.ok && cold.cached == 0 && cold.text == ref[0],
	      name + ": cold chat == reference");
	const Reply warm =
		post(port, "/v1/chat/completions", chat_body(kPromptB, false), false, true);
	CHECK(warm.ok && warm.cached > 0, name + ": same-system request hits PrefixCache (cached=" +
	                                          std::to_string(warm.cached) + ")");
	CHECK(warm.text == ref[1],
	      name + ": PrefixCache hit '" + warm.text + "' == reference '" + ref[1] + "'");

	/* SSE chat: exact text parity with the non-stream reference */
	const Reply sse = post(port, "/v1/chat/completions", chat_body(kPromptC, true), true, true);
	CHECK(sse.ok, name + ": chat SSE ends with [DONE]");
	CHECK(sse.text == ref[2], name + ": chat SSE '" + sse.text + "' == '" + ref[2] + "'");

	/* /v1/completions non-stream + SSE parity */
	const Reply c1 =
		post(port, "/v1/completions", completion_body(kPromptB, false), false, false);
	const Reply c2 =
		post(port, "/v1/completions", completion_body(kPromptB, true), true, false);
	CHECK(c1.ok && c2.ok && c1.object == "text_completion" && c1.completion_tokens >= 1,
	      name + ": completions ok");
	CHECK(c1.text == c2.text, name + ": completions SSE == non-stream");

	/* Multi-slot: two concurrent clients, each must equal its solo greedy output */
	std::string got[2];
	std::vector<std::thread> ths;
	for (int i = 0; i < 2; i++) {
		ths.emplace_back([&, i]() {
			got[i] = post(port, "/v1/chat/completions", chat_body(prompts[i], false),
			              false, true)
			                 .text;
		});
	}
	for (auto &t : ths)
		t.join();
	CHECK(got[0] == ref[0] && got[1] == ref[1],
	      name + ": concurrent multi-slot output == solo output");
	srv.stop();
}

/* Greedy chat text of one server instance for kPromptA (non-stream and SSE). */
void check_mode_parity(const fs::path &model, const char *label, ExecMode mode,
                       const std::string &ref)
{
	ServerOptions so = make_server_options(model, mode);
	CinderServer srv;
	if (!start_server(srv, so, label))
		return;
	const uint16_t port = srv.bound_port();
	const Reply a = post(port, "/v1/chat/completions", chat_body(kPromptA, false), false, true);
	const Reply s = post(port, "/v1/chat/completions", chat_body(kPromptA, true), true, true);
	CHECK(a.ok && a.text == ref,
	      std::string(label) + ": text '" + a.text + "' == SingleCpu '" + ref + "'");
	CHECK(s.ok && s.text == ref, std::string(label) + ": SSE text == SingleCpu");
	srv.stop();
}

void test_placement(const fs::path &model)
{
	std::printf("--- placement ---\n");
	std::string ref[3];
	if (!reference_texts(model, "placement", ref))
		return;

	/* 6 layers, 2 KV-shared: producers 2,3 feed consumers 4,5. split_layer=2 keeps them together. */
	check_mode_parity(model, "LayerSplit(2)", ExecMode::LayerSplit, ref[0]);
	check_mode_parity(model, "PrefillDecode", ExecMode::PrefillDecode, ref[0]);

	/* split_layer=3 separates consumers 4,5 from producer 2 */
	ServerOptions bad = make_server_options(model, ExecMode::LayerSplit);
	bad.engine.split_layer = 3u;
	CinderServer srv;
	std::string err;
	const bool started = srv.start(bad, &err) == 0 && srv.wait_ready(30000u, &err) == 0;
	CHECK(!started, "invalid LayerSplit separating shared KV consumers is rejected");
	srv.stop();
}

/* ---- PrefixCache .cpx persistence ---- */
bool has_cpx_file(const fs::path &dir)
{
	std::error_code ec;
	if (!fs::exists(dir, ec))
		return false;
	for (const auto &e : fs::recursive_directory_iterator(dir, ec)) {
		if (e.is_regular_file() && e.path().extension() == ".cpx")
			return true;
	}
	return false;
}

void test_disk_persistence(const fs::path &model, const fs::path &cache_dir)
{
	std::printf("--- .cpx persistence ---\n");
	std::string ref[3];
	if (!reference_texts(model, "cpx", ref))
		return;
	ServerOptions so = make_server_options(model, ExecMode::SingleCpu);
	so.engine.prefix_cache_dir = cache_dir.string();
	so.engine.prefix_cache_disk_mb = 32u;

	Reply cold;
	{
		CinderServer srv;
		if (!start_server(srv, so, "cpx cold"))
			return;
		cold = post(srv.bound_port(), "/v1/chat/completions", chat_body(kPromptA, false),
		            false, true);
		CHECK(cold.ok && cold.cached == 0 && cold.text == ref[0], "cpx: cold == reference");
		srv.stop();
	}
	CHECK(has_cpx_file(cache_dir), "cpx: a .cpx checkpoint was persisted to disk");
	{
		CinderServer srv;
		if (!start_server(srv, so, "cpx warm"))
			return;
		const Reply warm = post(srv.bound_port(), "/v1/chat/completions",
		                        chat_body(kPromptA, false), false, true);
		CHECK(warm.ok && warm.cached > 0,
		      "cpx: restarted server hits the disk cache (cached=" +
		              std::to_string(warm.cached) + ")");
		CHECK(warm.text == cold.text && warm.completion_tokens == cold.completion_tokens,
		      "cpx: warm disk hit == cold completion");
		srv.stop();
	}
}

/* ---- Scratch VRAM estimate ---- */
void test_scratch_estimate(const fs::path &model)
{
	std::printf("--- scratch estimate ---\n");
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
	std::string err;
	const bool ok = open_model_store(model.string(), store, &err) == 0 && store &&
	                store->parse_model_config(cfg, &err) == 0;
	CHECK(ok, "scratch: parse config " + err);
	if (!ok)
		return;
	CHECK(cfg.has_altup() && cfg.has_laurel() && cfg.has_gemma4_ple(),
	      "scratch: Gemma 3n config exposes AltUp / Laurel / token PLE");

	EngineOptions opts{};
	opts.prefill_chunk = 128u;
	const uint64_t cap = 128u;
	const uint32_t ctx = 256u;
	auto est = [&](const ModelConfig &c, bool experts_only) {
		return estimate_scratch_vram_bytes(c, opts, experts_only, false, ctx);
	};
	const uint64_t d = cfg.d_model;
	const uint64_t ple_bytes =
		cap * (d + (std::max<uint64_t>(1ull, cfg.n_layers) + 1ull) * cfg.gemma4_ple_dim) *
		sizeof(float);
	const uint64_t altup_bytes = cap *
	                             (cfg.residual_dim() + 4ull * d + cfg.altup_num_inputs +
	                              std::max<uint64_t>(1ull, cfg.laurel_rank)) *
	                             sizeof(float);

	ModelConfig dense = cfg;
	dense.altup_num_inputs = 0u;
	dense.laurel_rank = 0u;
	dense.gemma4_ple_dim = 0u;
	CHECK(est(cfg, false) - est(dense, false) >= ple_bytes + altup_bytes,
	      "scratch: AltUp + Laurel + token PLE add at least the expected bytes over a dense "
	      "baseline");

	ModelConfig no_ple = cfg;
	no_ple.gemma4_ple_dim = 0u;
	CHECK(est(cfg, false) - est(no_ple, false) >= ple_bytes, "scratch: token PLE budgeted");
	ModelConfig no_altup = cfg;
	no_altup.altup_num_inputs = 0u;
	no_altup.laurel_rank = 0u;
	CHECK(est(cfg, false) - est(no_altup, false) >= altup_bytes,
	      "scratch: AltUp / Laurel budgeted");
	CHECK(est(cfg, true) == est(dense, true),
	      "scratch: experts-only secondary carries no Gemma 3n scratch");

	EngineOptions big = opts;
	big.prefill_chunk = 256u;
	CHECK(estimate_scratch_vram_bytes(cfg, big, false, false, ctx) > est(cfg, false),
	      "scratch: grows with prefill_chunk");
}

void test_builtin_chat_renderer(const fs::path &gguf_path, const fs::path &hf_dir)
{
	std::printf("--- builtin chat renderer ---\n");
	auto verify_tok = [](const Tokenizer &tok, const char *label) {
		std::vector<ChatMessage> msgs;
		ChatMessage u;
		u.role = "user";
		u.content = "hi";
		msgs.push_back(u);
		ChatMessage a;
		a.role = "assistant";
		a.content = "ok";
		msgs.push_back(a);
		ChatMessage u2;
		u2.role = "user";
		u2.content = "go";
		msgs.push_back(u2);

		const std::vector<ChatSegment> segs =
			tok.render_messages(ArchKind::Gemma3n, msgs, /*add_generation_prompt=*/true,
		                            /*enable_thinking=*/false);
		std::string rendered;
		for (const ChatSegment &s : segs)
			rendered += s.text;
		const std::string want = "<start_of_turn>user\nhi<end_of_turn>\n"
					 "<start_of_turn>model\nok<end_of_turn>\n"
					 "<start_of_turn>user\ngo<end_of_turn>\n"
					 "<start_of_turn>model\n";
		CHECK(rendered == want,
		      std::string(label) + ": builtin <start_of_turn>/<end_of_turn> render");

		std::vector<int32_t> ids;
		std::string err;
		CHECK(tok.format_messages(ArchKind::Gemma3n, msgs, true, false, ids, nullptr,
		                          nullptr, nullptr, &err) == 0,
		      std::string(label) + ": format_messages ok");
		int start_count = 0;
		int end_count = 0;
		for (int32_t id : ids) {
			if (id == 3)
				start_count++;
			else if (id == 4)
				end_count++;
		}
		CHECK(start_count == 4 && end_count == 3,
		      std::string(label) + ": emitted 4 <start_of_turn> and 3 <end_of_turn> ids");

		/* Leading system messages fold into the first user turn separated by "\n\n". */
		std::vector<ChatMessage> sys_msgs;
		ChatMessage sys;
		sys.role = "system";
		sys.content = "be brief";
		sys_msgs.push_back(sys);
		sys_msgs.push_back(u);
		sys_msgs.push_back(a);
		sys_msgs.push_back(u2);

		size_t sys_segs = 0u;
		const std::vector<ChatSegment> sys_rendered_segs =
			tok.render_messages(ArchKind::Gemma3n, sys_msgs,
		                            /*add_generation_prompt=*/true,
		                            /*enable_thinking=*/false, nullptr, &sys_segs);
		std::string sys_rendered;
		for (const ChatSegment &s : sys_rendered_segs)
			sys_rendered += s.text;
		const std::string want_sys = "<start_of_turn>user\nbe brief\n\nhi<end_of_turn>\n"
					     "<start_of_turn>model\nok<end_of_turn>\n"
					     "<start_of_turn>user\ngo<end_of_turn>\n"
					     "<start_of_turn>model\n";
		CHECK(sys_rendered == want_sys,
		      std::string(label) + ": leading system prompt folds into first user turn");
		CHECK(sys_segs > 0u && sys_segs < sys_rendered_segs.size(),
		      std::string(label) + ": system prefix segment boundary recorded");

		std::vector<int32_t> sys_ids;
		uint32_t sys_prefix_len = 0u;
		CHECK(tok.format_messages(ArchKind::Gemma3n, sys_msgs, true, false, sys_ids,
		                          &sys_prefix_len, nullptr, nullptr, &err) == 0,
		      std::string(label) + ": format_messages with system ok");
		CHECK(sys_prefix_len > 0u && sys_prefix_len < sys_ids.size(),
		      std::string(label) + ": system prefix token count recorded");
	};

	GgufFile gf;
	std::string err;
	CHECK(gf.open(gguf_path.string(), &err) == 0, "open gguf for renderer test");
	Tokenizer gtok;
	CHECK(gtok.load_from_gguf(gf, &err) == 0, "load gguf tokenizer");
	verify_tok(gtok, "gguf");

	Tokenizer htok;
	CHECK(htok.load_from_hf_json(hf_dir.string(), &err) == 0, "load hf tokenizer");
	verify_tok(htok, "hf");
}

} /* namespace */

int main(int argc, char **argv)
{
	bool metal = false;
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--metal") == 0)
			metal = true;
	}
	TempDir tmp("main");
	const Gemma3nSynthSpec spec{};
	const Gemma3nSynthWeights weights = make_synth_weights(spec, 4242u);

	const fs::path gguf = tmp.path / "gemma3n.gguf";
	const fs::path hf_text = tmp.path / "hf_text";
	const fs::path hf_mm = tmp.path / "hf_mm";
	fs::create_directories(hf_text);
	fs::create_directories(hf_mm);
	Gemma3nSynthSpec mm_spec = spec;
	mm_spec.multimodal_hf = true;
	CHECK(write_gemma3n_gguf(gguf, spec, weights), "write GGUF");
	CHECK(write_gemma3n_hf_dir(hf_text, spec, weights), "write HF text dir");
	CHECK(write_gemma3n_hf_dir(hf_mm, mm_spec, weights), "write HF multimodal dir");

	test_checkpoint("gemma3n_gguf", gguf);
	test_checkpoint("gemma3n_hf_text", hf_text);
	test_checkpoint("gemma3n_hf_multimodal", hf_mm);

	/* Multimodal and text checkpoints share weights and tokenizer: text-only load must agree. */
	{
		std::string a[3], b[3];
		if (reference_texts(hf_text, "hf_text", a) && reference_texts(hf_mm, "hf_mm", b))
			CHECK(a[0] == b[0] && a[1] == b[1] && a[2] == b[2],
			      "multimodal text-only load == text checkpoint");
	}

	Gemma3nSynthSpec spec6{};
	spec6.is_swa = {true, false, true, false, true, false};
	spec6.d_ff = {64u, 48u, 64u, 48u, 32u, 32u};
	spec6.sparsity = {0.95f, 0.95f, 0.0f, 0.0f, 0.0f, 0.0f};
	const fs::path gguf6 = tmp.path / "gemma3n_6l.gguf";
	CHECK(write_gemma3n_gguf(gguf6, spec6, make_synth_weights(spec6, 9001u)),
	      "write 6-layer GGUF");
	test_placement(gguf6);
	test_disk_persistence(gguf, tmp.path / "cpx");
	test_scratch_estimate(gguf);
	test_builtin_chat_renderer(gguf, hf_text);

	if (metal) {
		std::printf("--- metal ---\n");
		const fs::path models[2] = {gguf, hf_text};
		for (const fs::path &m : models) {
			std::string ref[3];
			if (!reference_texts(m, "metal", ref))
				continue;
			ServerOptions so = make_server_options(m, ExecMode::SingleMetal);
			CinderServer srv;
			if (!start_server(srv, so, "SingleMetal"))
				continue;
			const uint16_t port = srv.bound_port();
			const Reply cold = post(port, "/v1/chat/completions",
			                        chat_body(kPromptA, false), false, true);
			const Reply warm = post(port, "/v1/chat/completions",
			                        chat_body(kPromptB, false), false, true);
			const Reply sse = post(port, "/v1/chat/completions",
			                       chat_body(kPromptA, true), true, true);
			const Reply c = post(port, "/v1/completions",
			                     completion_body(kPromptB, false), false, false);
			CHECK(cold.ok && cold.text == ref[0],
			      "SingleMetal: '" + cold.text + "' == SingleCpu '" + ref[0] + "'");
			CHECK(warm.ok && warm.cached > 0 && warm.text == ref[1],
			      "SingleMetal: PrefixCache hit == SingleCpu");
			CHECK(sse.ok && sse.text == ref[0], "SingleMetal: SSE == SingleCpu");
			CHECK(c.ok && !c.text.empty(), "SingleMetal: /v1/completions ok");
			srv.stop();
		}
	}

	if (g_failures > 0) {
		std::fprintf(stderr, "[FAIL] test_engine_ws1f_server: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_ws1f_server: Gemma 3n GGUF / HF text / HF multimodal HTTP, "
	            "SSE, "
	            "PrefixCache RAM + .cpx, multi-slot, placement and scratch checks passed\n");
	return 0;
}
