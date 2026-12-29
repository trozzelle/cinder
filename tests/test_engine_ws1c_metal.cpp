/*
 * Cinder: tests/test_engine_ws1c_metal.cpp
 *
 * Live Metal 3.1/4 vs CpuRefBackend parity tests for WS-1C (Mamba-2 and ShortConv hybrids):
 *   - Nemotron-H / Nemotron-3: single-sublayer Mamba-2, NoPE FullAttention, non-gated ReLU^2 MLP, latent ReLU^2
 *     MoE (noaux_tc, shared ReLU^2 expert, optional latent / expert / mixer biases).
 *   - Liquid LFM2 / LFM2.5 dense and LFM2-MoE: gated ShortConv (conv-only state) + QK-norm RoPE GQA, sigmoid MoE
 *     with expert_bias.
 *   - IBM Granite 4.0 Hybrid dense (RoPE) and MoE (NoPE): Mamba-2 + all four multipliers (embedding, attention,
 *     residual, logits divisor), shared_mlp.
 *   - IBM Bamba: Mamba-2 + partial NeoX RoPE GQA + SwiGLU.
 *   Every fixture is compared against CpuRefBackend (max_abs < 2e-3, cosine > 0.9999) for chunked prefill, token by
 *   token decode and 2-slot batched decode; further checks cover multi-chunk SSD prefill, BF16 live state,
 *   dt clamps, prefill vs step decode, batched vs solo decode, StateSnapshot (Fp32 / Bf16 / Q8_0), recurrent history
 *   rollback, and DualGpuEngine SingleMetal / PrefixCache / LayerSplit / ExpertSplit / PrefillDecode.
 */
#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"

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
		       ("cinder_ws1c_metal_" + std::string(tag) + "_" + std::to_string(::getpid()) +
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
	uint64_t st = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ULL);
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

[[maybe_unused]] float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9f;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

[[maybe_unused]] bool write_text_file(const fs::path &p, const std::string &text)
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
	void add_u32_array(const std::string &k, const std::vector<uint32_t> &arr)
	{
		Kv kv{k, 9u, {}};
		push_u32(kv.payload, 4u);
		push_u64(kv.payload, arr.size());
		for (uint32_t v : arr)
			push_u32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_string_array(const std::string &k, const std::vector<std::string> &arr)
	{
		Kv kv{k, 9u, {}};
		push_u32(kv.payload, 8u);
		push_u64(kv.payload, arr.size());
		for (const std::string &v : arr)
			push_str(kv.payload, v);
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

void add_minimal_gguf_tokenizer(MiniGgufWriter &w, uint32_t vocab_size)
{
	w.add_string("tokenizer.ggml.model", "gpt2");
	std::vector<std::string> toks;
	toks.reserve(vocab_size);
	for (uint32_t i = 0u; i < vocab_size; i++)
		toks.push_back("t" + std::to_string(i));
	w.add_string_array("tokenizer.ggml.tokens", toks);
	w.add_u32("tokenizer.ggml.bos_token_id", 0u);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);
}

/* ========================================================================== */
/* Fixture builders (GGUF)                                                     */
/* ========================================================================== */

constexpr uint32_t kV = 32u;
constexpr uint32_t kD = 16u;
constexpr uint32_t kH = 2u;
constexpr uint32_t kKV = 1u;
constexpr uint32_t kHD = 8u;

struct MambaDims {
	uint32_t heads = 4u;
	uint32_t hd = 8u;
	uint32_t groups = 2u;
	uint32_t dstate = 4u;
	uint32_t conv_k = 4u;
	uint32_t inner() const
	{
		return heads * hd;
	}
	uint32_t conv_dim() const
	{
		return inner() + 2u * groups * dstate;
	}
	uint32_t in_dim() const
	{
		return inner() + conv_dim() + heads;
	}
};

struct MambaW {
	std::vector<float> in, cw, cb, dtb, aneg, d, sn, out, in_bias, out_bias;
};

MambaW make_mamba(const MambaDims &m, uint32_t seed, bool with_bias)
{
	MambaW w;
	w.in = det_weights(static_cast<size_t>(m.in_dim()) * kD, seed + 1u);
	w.cw = det_weights(static_cast<size_t>(m.conv_dim()) * m.conv_k, seed + 2u);
	w.cb = det_weights(m.conv_dim(), seed + 3u, 0.05f);
	w.dtb = det_weights(m.heads, seed + 4u, 0.3f);
	const auto alog = det_weights(m.heads, seed + 5u, 0.4f);
	w.aneg.resize(m.heads);
	for (uint32_t i = 0u; i < m.heads; i++)
		w.aneg[i] = -std::exp(alog[i]);
	w.d = det_pos_weights(m.heads, seed + 6u, 0.5f, 1.5f);
	w.sn = det_pos_weights(m.inner(), seed + 7u);
	w.out = det_weights(static_cast<size_t>(kD) * m.inner(), seed + 8u);
	if (with_bias) {
		w.in_bias = det_weights(m.in_dim(), seed + 9u, 0.1f);
		w.out_bias = det_weights(kD, seed + 10u, 0.1f);
	}
	return w;
}

void add_mamba(MiniGgufWriter &w, const std::string &p, const MambaW &mw, const MambaDims &m)
{
	w.add_f32_tensor(p + "ssm_in.weight", {kD, m.in_dim()}, mw.in);
	w.add_f32_tensor(p + "ssm_conv1d.weight", {m.conv_k, m.conv_dim()}, mw.cw);
	w.add_f32_tensor(p + "ssm_conv1d.bias", {m.conv_dim()}, mw.cb);
	w.add_f32_tensor(p + "ssm_dt.bias", {m.heads}, mw.dtb);
	w.add_f32_tensor(p + "ssm_a", {1u, m.heads}, mw.aneg);
	w.add_f32_tensor(p + "ssm_d", {1u, m.heads}, mw.d);
	w.add_f32_tensor(p + "ssm_norm.weight", {m.inner() / m.groups, m.groups}, mw.sn);
	w.add_f32_tensor(p + "ssm_out.weight", {m.inner(), kD}, mw.out);
	if (!mw.in_bias.empty())
		w.add_f32_tensor(p + "ssm_in.bias", {m.in_dim()}, mw.in_bias);
	if (!mw.out_bias.empty())
		w.add_f32_tensor(p + "ssm_out.bias", {kD}, mw.out_bias);
}

/* Nemotron-H: M * - E (dense 3-layer M * - when !with_moe); with_bias adds mixer / MLP / latent / expert biases. */
fs::path build_nemotron(const fs::path &dir, bool with_moe, bool with_bias,
                        const MambaDims &m = MambaDims{}, const char *tag = "")
{
	const uint32_t d_ff = 24u, d_lat = 12u, d_ff_exp = 16u, d_ff_sh = 20u, n_exp = 4u,
		       top_k = 2u;
	const uint32_t n_layers = with_moe ? 4u : 3u;
	const std::string a = "nemotron_h_moe.";
	MiniGgufWriter w;
	w.add_string("general.architecture", "nemotron_h_moe");
	w.add_u32(a + "block_count", n_layers);
	w.add_u32(a + "embedding_length", kD);
	w.add_u32(a + "context_length", 128u);
	std::vector<uint32_t> hc = {0u, kH, 0u, 0u}, kvc = {0u, kKV, 0u, 0u},
			      ffn = {0u, 0u, d_ff, 0u};
	hc.resize(n_layers);
	kvc.resize(n_layers);
	ffn.resize(n_layers);
	w.add_u32_array(a + "attention.head_count", hc);
	w.add_u32_array(a + "attention.head_count_kv", kvc);
	w.add_u32(a + "attention.key_length", kHD);
	w.add_u32(a + "attention.value_length", kHD);
	w.add_f32(a + "attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_u32_array(a + "feed_forward_length", ffn);
	w.add_u32(a + "ssm.conv_kernel", m.conv_k);
	w.add_u32(a + "ssm.state_size", m.dstate);
	w.add_u32(a + "ssm.group_count", m.groups);
	w.add_u32(a + "ssm.inner_size", m.inner());
	w.add_u32(a + "ssm.time_step_rank", m.heads);
	if (with_moe) {
		w.add_u32(a + "expert_count", n_exp);
		w.add_u32(a + "expert_used_count", top_k);
		w.add_u32(a + "expert_feed_forward_length", d_ff_exp);
		w.add_u32(a + "expert_shared_feed_forward_length", d_ff_sh);
		w.add_u32(a + "moe_latent_size", d_lat);
		w.add_bool(a + "expert_weights_norm", true);
		w.add_f32(a + "expert_weights_scale", 2.5f);
	}
	add_minimal_gguf_tokenizer(w, kV);

	w.add_f32_tensor("token_embd.weight", {kD, kV}, det_weights(kV * kD, 100u));
	w.add_f32_tensor("output_norm.weight", {kD}, det_pos_weights(kD, 101u));
	w.add_f32_tensor("output.weight", {kD, kV}, det_weights(kV * kD, 102u));

	w.add_f32_tensor("blk.0.attn_norm.weight", {kD}, det_pos_weights(kD, 110u));
	add_mamba(w, "blk.0.", make_mamba(m, 110u, with_bias), m);

	w.add_f32_tensor("blk.1.attn_norm.weight", {kD}, det_pos_weights(kD, 120u));
	w.add_f32_tensor("blk.1.attn_q.weight", {kD, kH * kHD}, det_weights(kH * kHD * kD, 121u));
	w.add_f32_tensor("blk.1.attn_k.weight", {kD, kKV * kHD}, det_weights(kKV * kHD * kD, 122u));
	w.add_f32_tensor("blk.1.attn_v.weight", {kD, kKV * kHD}, det_weights(kKV * kHD * kD, 123u));
	w.add_f32_tensor("blk.1.attn_output.weight", {kH * kHD, kD},
	                 det_weights(kD * kH * kHD, 124u));

	w.add_f32_tensor("blk.2.attn_norm.weight", {kD}, det_pos_weights(kD, 130u));
	w.add_f32_tensor("blk.2.ffn_up.weight", {kD, d_ff}, det_weights(d_ff * kD, 131u));
	w.add_f32_tensor("blk.2.ffn_down.weight", {d_ff, kD}, det_weights(kD * d_ff, 132u));
	if (with_bias)
		w.add_f32_tensor("blk.2.ffn_up.bias", {d_ff}, det_weights(d_ff, 133u, 0.1f));

	if (with_moe) {
		w.add_f32_tensor("blk.3.attn_norm.weight", {kD}, det_pos_weights(kD, 140u));
		w.add_f32_tensor("blk.3.ffn_gate_inp.weight", {kD, n_exp},
		                 det_weights(n_exp * kD, 141u));
		w.add_f32_tensor("blk.3.exp_probs_b.bias", {n_exp}, det_weights(n_exp, 142u, 0.2f));
		w.add_f32_tensor("blk.3.ffn_latent_down.weight", {kD, d_lat},
		                 det_weights(d_lat * kD, 143u));
		w.add_f32_tensor("blk.3.ffn_latent_up.weight", {d_lat, kD},
		                 det_weights(kD * d_lat, 144u));
		w.add_f32_tensor("blk.3.ffn_up_exps.weight", {d_lat, d_ff_exp, n_exp},
		                 det_weights(n_exp * d_ff_exp * d_lat, 145u));
		w.add_f32_tensor("blk.3.ffn_down_exps.weight", {d_ff_exp, d_lat, n_exp},
		                 det_weights(n_exp * d_lat * d_ff_exp, 146u));
		w.add_f32_tensor("blk.3.ffn_up_shexp.weight", {kD, d_ff_sh},
		                 det_weights(d_ff_sh * kD, 147u));
		w.add_f32_tensor("blk.3.ffn_down_shexp.weight", {d_ff_sh, kD},
		                 det_weights(kD * d_ff_sh, 148u));
		if (with_bias) {
			w.add_f32_tensor("blk.3.ffn_latent_down.bias", {d_lat},
			                 det_weights(d_lat, 150u, 0.1f));
			w.add_f32_tensor("blk.3.ffn_latent_up.bias", {kD},
			                 det_weights(kD, 151u, 0.1f));
			w.add_f32_tensor("blk.3.ffn_up_exps.bias", {d_ff_exp, n_exp},
			                 det_weights(n_exp * d_ff_exp, 152u, 0.1f));
			w.add_f32_tensor("blk.3.ffn_down_exps.bias", {d_lat, n_exp},
			                 det_weights(n_exp * d_lat, 153u, 0.1f));
		}
	}
	const fs::path path = dir / (std::string("nemotron_") + (with_moe ? "moe" : "dense") +
	                             (with_bias ? "_bias" : "") + tag + ".gguf");
	CHECK(w.write(path), "write " + path.string());
	return path;
}

/* LFM2 / LFM2.5 (dense) and LFM2-MoE (layers >= 2 sparse): ShortConv on even layers, QK-norm GQA on odd layers. */
fs::path build_lfm2(const fs::path &dir, bool moe, bool with_bias)
{
	const uint32_t d_ff = 24u, d_ff_exp = 16u, n_exp = 4u, top_k = 2u, l_cache = 3u;
	const std::string a = moe ? "lfm2moe." : "lfm2.";
	MiniGgufWriter w;
	w.add_string("general.architecture", moe ? "lfm2moe" : "lfm2");
	w.add_u32(a + "block_count", 4u);
	w.add_u32(a + "embedding_length", kD);
	w.add_u32(a + "context_length", 128u);
	w.add_u32_array(a + "attention.head_count", {0u, kH, 0u, kH});
	w.add_u32_array(a + "attention.head_count_kv", {0u, kKV, 0u, kKV});
	w.add_u32(a + "attention.key_length", kHD);
	w.add_u32(a + "attention.value_length", kHD);
	w.add_f32(a + "attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32(a + "rope.freq_base", 1000000.0f);
	w.add_u32(a + "shortconv.l_cache", l_cache);
	w.add_u32(a + "feed_forward_length", d_ff);
	if (moe) {
		w.add_u32(a + "leading_dense_block_count", 2u);
		w.add_u32(a + "expert_count", n_exp);
		w.add_u32(a + "expert_used_count", top_k);
		w.add_u32(a + "expert_feed_forward_length", d_ff_exp);
		w.add_bool(a + "expert_weights_norm", true);
		w.add_f32(a + "expert_weights_scale", 1.0f);
	}
	add_minimal_gguf_tokenizer(w, kV);
	w.add_f32_tensor("token_embd.weight", {kD, kV}, det_weights(kV * kD, 200u));
	w.add_f32_tensor("token_embd_norm.weight", {kD}, det_pos_weights(kD, 201u));
	for (uint32_t l = 0u; l < 4u; l++) {
		const uint32_t s = 210u + l * 20u;
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {kD}, det_pos_weights(kD, s));
		w.add_f32_tensor(p + "ffn_norm.weight", {kD}, det_pos_weights(kD, s + 1u));
		if ((l & 1u) == 0u) {
			w.add_f32_tensor(p + "shortconv.in_proj.weight", {kD, 3u * kD},
			                 det_weights(3u * kD * kD, s + 2u));
			w.add_f32_tensor(p + "shortconv.conv.weight", {l_cache, kD},
			                 det_weights(kD * l_cache, s + 3u));
			w.add_f32_tensor(p + "shortconv.out_proj.weight", {kD, kD},
			                 det_weights(kD * kD, s + 4u));
			if (with_bias) {
				w.add_f32_tensor(p + "shortconv.in_proj.bias", {3u * kD},
				                 det_weights(3u * kD, s + 15u, 0.1f));
				w.add_f32_tensor(p + "shortconv.conv.bias", {kD},
				                 det_weights(kD, s + 16u, 0.1f));
				w.add_f32_tensor(p + "shortconv.out_proj.bias", {kD},
				                 det_weights(kD, s + 17u, 0.1f));
			}
		} else {
			w.add_f32_tensor(p + "attn_q.weight", {kD, kH * kHD},
			                 det_weights(kH * kHD * kD, s + 2u));
			w.add_f32_tensor(p + "attn_k.weight", {kD, kKV * kHD},
			                 det_weights(kKV * kHD * kD, s + 3u));
			w.add_f32_tensor(p + "attn_v.weight", {kD, kKV * kHD},
			                 det_weights(kKV * kHD * kD, s + 4u));
			w.add_f32_tensor(p + "attn_output.weight", {kH * kHD, kD},
			                 det_weights(kD * kH * kHD, s + 5u));
			w.add_f32_tensor(p + "attn_q_norm.weight", {kHD},
			                 det_pos_weights(kHD, s + 6u));
			w.add_f32_tensor(p + "attn_k_norm.weight", {kHD},
			                 det_pos_weights(kHD, s + 7u));
		}
		if (!moe || l < 2u) {
			w.add_f32_tensor(p + "ffn_gate.weight", {kD, d_ff},
			                 det_weights(d_ff * kD, s + 10u));
			w.add_f32_tensor(p + "ffn_up.weight", {kD, d_ff},
			                 det_weights(d_ff * kD, s + 11u));
			w.add_f32_tensor(p + "ffn_down.weight", {d_ff, kD},
			                 det_weights(kD * d_ff, s + 12u));
		} else {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {kD, n_exp},
			                 det_weights(n_exp * kD, s + 10u));
			w.add_f32_tensor(p + "exp_probs_b.bias", {n_exp},
			                 det_weights(n_exp, s + 11u, 0.25f));
			w.add_f32_tensor(p + "ffn_gate_exps.weight", {kD, d_ff_exp, n_exp},
			                 det_weights(n_exp * d_ff_exp * kD, s + 12u));
			w.add_f32_tensor(p + "ffn_up_exps.weight", {kD, d_ff_exp, n_exp},
			                 det_weights(n_exp * d_ff_exp * kD, s + 13u));
			w.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, kD, n_exp},
			                 det_weights(n_exp * kD * d_ff_exp, s + 14u));
		}
	}
	const fs::path path = dir / (std::string(moe ? "lfm2moe" : "lfm2") +
	                             (with_bias ? "_bias" : "") + ".gguf");
	CHECK(w.write(path), "write " + path.string());
	return path;
}

/* Granite 4.0 Hybrid: M (Mamba-2) + * (attention) layers, every one followed by a SwiGLU / MoE+shared_mlp FFN. */
fs::path build_granite(const fs::path &dir, bool moe, bool rope)
{
	const MambaDims m;
	const uint32_t d_ff = 24u, d_sh = 20u, d_exp = 12u, n_exp = 4u, top_k = 2u;
	const std::string a = "granitehybrid.";
	MiniGgufWriter w;
	w.add_string("general.architecture", "granitehybrid");
	w.add_u32(a + "block_count", 2u);
	w.add_u32(a + "embedding_length", kD);
	w.add_u32(a + "context_length", 128u);
	w.add_u32_array(a + "attention.head_count", {0u, kH});
	w.add_u32_array(a + "attention.head_count_kv", {0u, kKV});
	w.add_u32(a + "attention.key_length", kHD);
	w.add_u32(a + "attention.value_length", kHD);
	w.add_f32(a + "attention.layer_norm_rms_epsilon", 1e-5f);
	if (rope)
		w.add_f32(a + "rope.freq_base", 10000.0f);
	else
		w.add_bool(a + "rope.scaling.finetuned", false); /* NoPE */
	w.add_f32(a + "embedding_scale", 1.5f);
	w.add_f32(a + "attention.scale", 0.25f);
	w.add_f32(a + "residual_scale", 0.22f);
	w.add_f32(a + "logit_scale", 8.0f); /* divisor */
	w.add_u32(a + "ssm.conv_kernel", m.conv_k);
	w.add_u32(a + "ssm.state_size", m.dstate);
	w.add_u32(a + "ssm.group_count", m.groups);
	w.add_u32(a + "ssm.inner_size", m.inner());
	w.add_u32(a + "ssm.time_step_rank", m.heads);
	if (moe) {
		w.add_u32(a + "expert_count", n_exp);
		w.add_u32(a + "expert_used_count", top_k);
		w.add_u32(a + "expert_feed_forward_length", d_exp);
		w.add_u32(a + "expert_shared_feed_forward_length", d_sh);
	} else {
		w.add_u32(a + "feed_forward_length", d_ff);
	}
	add_minimal_gguf_tokenizer(w, kV);
	w.add_f32_tensor("token_embd.weight", {kD, kV}, det_weights(kV * kD, 300u));
	w.add_f32_tensor("output_norm.weight", {kD}, det_pos_weights(kD, 301u));
	for (uint32_t l = 0u; l < 2u; l++) {
		const uint32_t s = 310u + 10u * l;
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {kD}, det_pos_weights(kD, s));
		w.add_f32_tensor(p + "ffn_norm.weight", {kD}, det_pos_weights(kD, s + 1u));
		if (l == 0u) {
			add_mamba(w, p, make_mamba(m, s + 2u, false), m);
		} else {
			w.add_f32_tensor(p + "attn_q.weight", {kD, kH * kHD},
			                 det_weights(kH * kHD * kD, s + 2u));
			w.add_f32_tensor(p + "attn_k.weight", {kD, kKV * kHD},
			                 det_weights(kKV * kHD * kD, s + 3u));
			w.add_f32_tensor(p + "attn_v.weight", {kD, kKV * kHD},
			                 det_weights(kKV * kHD * kD, s + 4u));
			w.add_f32_tensor(p + "attn_output.weight", {kH * kHD, kD},
			                 det_weights(kD * kH * kHD, s + 5u));
		}
		if (moe) {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {kD, n_exp},
			                 det_weights(n_exp * kD, s + 6u));
			w.add_f32_tensor(p + "ffn_gate_up_exps.weight", {kD, 2u * d_exp, n_exp},
			                 det_weights(n_exp * 2u * d_exp * kD, s + 7u));
			w.add_f32_tensor(p + "ffn_down_exps.weight", {d_exp, kD, n_exp},
			                 det_weights(n_exp * kD * d_exp, s + 8u));
			w.add_f32_tensor(p + "ffn_gate_up_shexp.weight", {kD, 2u * d_sh},
			                 det_weights(2u * d_sh * kD, s + 9u));
			w.add_f32_tensor(p + "ffn_down_shexp.weight", {d_sh, kD},
			                 det_weights(kD * d_sh, s + 10u));
		} else {
			w.add_f32_tensor(p + "ffn_gate.weight", {kD, d_ff},
			                 det_weights(d_ff * kD, s + 6u));
			w.add_f32_tensor(p + "ffn_up.weight", {kD, d_ff},
			                 det_weights(d_ff * kD, s + 7u));
			w.add_f32_tensor(p + "ffn_down.weight", {d_ff, kD},
			                 det_weights(kD * d_ff, s + 8u));
		}
	}
	const fs::path path = dir / (std::string("granite_") + (moe ? "moe" : "dense") +
	                             (rope ? "_rope" : "_nope") + ".gguf");
	CHECK(w.write(path), "write " + path.string());
	return path;
}

/* Bamba: Mamba-2 + partial (0.5) NeoX RoPE GQA + SwiGLU. */
fs::path build_bamba(const fs::path &dir)
{
	const MambaDims m;
	const uint32_t d_ff = 24u;
	const std::string a = "bamba.";
	MiniGgufWriter w;
	w.add_string("general.architecture", "bamba");
	w.add_u32(a + "block_count", 2u);
	w.add_u32(a + "embedding_length", kD);
	w.add_u32(a + "context_length", 128u);
	w.add_u32_array(a + "attention.head_count", {0u, kH});
	w.add_u32_array(a + "attention.head_count_kv", {0u, kKV});
	w.add_u32(a + "attention.key_length", kHD);
	w.add_u32(a + "attention.value_length", kHD);
	w.add_u32(a + "rope.dimension_count", kHD / 2u);
	w.add_f32(a + "rope.freq_base", 10000.0f);
	w.add_f32(a + "attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_u32(a + "feed_forward_length", d_ff);
	w.add_u32(a + "ssm.conv_kernel", m.conv_k);
	w.add_u32(a + "ssm.state_size", m.dstate);
	w.add_u32(a + "ssm.group_count", m.groups);
	w.add_u32(a + "ssm.inner_size", m.inner());
	w.add_u32(a + "ssm.time_step_rank", m.heads);
	add_minimal_gguf_tokenizer(w, kV);
	w.add_f32_tensor("token_embd.weight", {kD, kV}, det_weights(kV * kD, 400u));
	w.add_f32_tensor("output_norm.weight", {kD}, det_pos_weights(kD, 401u));
	w.add_f32_tensor("output.weight", {kD, kV}, det_weights(kV * kD, 402u));
	for (uint32_t l = 0u; l < 2u; l++) {
		const uint32_t s = 410u + 20u * l;
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {kD}, det_pos_weights(kD, s));
		w.add_f32_tensor(p + "ffn_norm.weight", {kD}, det_pos_weights(kD, s + 1u));
		if (l == 0u) {
			add_mamba(w, p, make_mamba(m, s + 2u, false), m);
		} else {
			/* GGUF stores partial-RoPE Q/K rows interleaved; fixture weights are arbitrary so no permutation is needed. */
			w.add_f32_tensor(p + "attn_q.weight", {kD, kH * kHD},
			                 det_weights(kH * kHD * kD, s + 2u));
			w.add_f32_tensor(p + "attn_k.weight", {kD, kKV * kHD},
			                 det_weights(kKV * kHD * kD, s + 3u));
			w.add_f32_tensor(p + "attn_v.weight", {kD, kKV * kHD},
			                 det_weights(kKV * kHD * kD, s + 4u));
			w.add_f32_tensor(p + "attn_output.weight", {kH * kHD, kD},
			                 det_weights(kD * kH * kHD, s + 5u));
		}
		w.add_f32_tensor(p + "ffn_gate.weight", {kD, d_ff}, det_weights(d_ff * kD, s + 6u));
		w.add_f32_tensor(p + "ffn_up.weight", {kD, d_ff}, det_weights(d_ff * kD, s + 7u));
		w.add_f32_tensor(p + "ffn_down.weight", {d_ff, kD}, det_weights(kD * d_ff, s + 8u));
	}
	const fs::path path = dir / "bamba.gguf";
	CHECK(w.write(path), "write " + path.string());
	return path;
}

/* ========================================================================== */
/* Parity machinery                                                            */
/* ========================================================================== */

struct Parity {
	double max_abs = 0.0;
	double cosine = 1.0;
	double signal =
		0.0; /* max |a|: guards against comparing two all-zero / vanishing outputs */
};

Parity compare(const std::vector<float> &a, const std::vector<float> &b)
{
	Parity p;
	if (a.size() != b.size() || a.empty()) {
		p.max_abs = 1e9;
		p.cosine = 0.0;
		return p;
	}
	double dot = 0.0, na = 0.0, nb = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		p.max_abs = std::max(p.max_abs, static_cast<double>(std::fabs(a[i] - b[i])));
		p.signal = std::max(p.signal, static_cast<double>(std::fabs(a[i])));
		dot += static_cast<double>(a[i]) * b[i];
		na += static_cast<double>(a[i]) * a[i];
		nb += static_cast<double>(b[i]) * b[i];
	}
	p.cosine = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
	return p;
}

struct Opts {
	MatmulPath path = MatmulPath::Auto;
	uint32_t prefill_chunk = 4u;
	uint32_t n_decode = 3u;
	bool batched_tail = true;
	RecurrentStateFormat live_fmt = RecurrentStateFormat::Fp32;
	float dt_min = 0.0f;
	float dt_max = 0.0f;
};

bool run_backend(ComputeBackend &be, const ModelStore &store, ModelConfig cfg,
                 const std::vector<int32_t> &prompt, const Opts &o, std::vector<float> &out)
{
	out.clear();
	if (cfg.ssm_conv_kernel > 0u) {
		cfg.ssm_dt_min = o.dt_min;
		cfg.ssm_dt_max = o.dt_max;
	}
	if (be.load_model(store, cfg, 0u, cfg.n_layers, true, true) != 0)
		return false;
	if (be.kind() == BackendKind::Metal && be.set_matmul_path(o.path) != 0)
		return false;
	KvPoolConfig kv{};
	kv.max_seq_len = 192u;
	kv.max_slots = o.batched_tail ? 2u : 1u;
	kv.kv_type_k = KvCacheType::F16;
	kv.kv_type_v = KvCacheType::F16;
	kv.prefill_chunk = std::max<uint32_t>(o.prefill_chunk, 1u);
	kv.live_state_format = o.live_fmt;
	if (be.alloc_state_paged(kv) != 0)
		return false;
	const uint32_t V = cfg.vocab_size;
	std::vector<float> row(V);

	uint32_t pos = 0u, last_n = 1u;
	while (pos < prompt.size()) {
		const uint32_t n = std::min<uint32_t>(o.prefill_chunk,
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

	for (uint32_t s = 0u; s < o.n_decode; s++) {
		const int32_t tok = static_cast<int32_t>(3u + (s * 7u + 11u) % (V - 3u));
		const uint32_t cur = static_cast<uint32_t>(prompt.size()) + s;
		BatchItem bi{0u, cur};
		if (be.reserve_batch_kv_blocks(&bi, 1u) != 0 || be.embed_tokens(&tok, 1u) != 0 ||
		    be.run_layer_range_slot(0u, cfg.n_layers, 0u, cur, 1u) != 0 ||
		    be.final_norm_and_lm_head(1u, true, row.data()) != 0)
			return false;
		out.insert(out.end(), row.begin(), row.end());
	}

	if (o.batched_tail) {
		const std::vector<int32_t> p1 = {4, 9, 14, 19};
		for (uint32_t t = 0u; t < p1.size(); t++) {
			BatchItem bi{1u, t};
			if (be.reserve_batch_kv_blocks(&bi, 1u) != 0)
				return false;
		}
		if (be.embed_tokens(p1.data(), static_cast<uint32_t>(p1.size())) != 0 ||
		    be.run_layer_range_slot(0u, cfg.n_layers, 1u, 0u,
		                            static_cast<uint32_t>(p1.size())) != 0)
			return false;
		const BatchItem items[2] = {
			BatchItem{0u, static_cast<uint32_t>(prompt.size()) + o.n_decode},
			BatchItem{1u, static_cast<uint32_t>(p1.size())}};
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

std::vector<int32_t> make_prompt(uint32_t n)
{
	std::vector<int32_t> p(n);
	for (uint32_t i = 0u; i < n; i++)
		p[i] = static_cast<int32_t>(2u + (i * 5u + 3u) % (kV - 2u));
	return p;
}

bool open_model(const fs::path &path, std::unique_ptr<ModelStore> &store, ModelConfig &cfg)
{
	std::string err;
	if (open_model_store(path.string(), store, &err) != 0 ||
	    store->parse_model_config(cfg, &err) != 0) {
		std::fprintf(stderr, "open %s: %s\n", path.c_str(), err.c_str());
		return false;
	}
	return true;
}

constexpr double kTolAbs = 2e-3;
constexpr double kTolCos = 0.9999;

void expect_parity(const std::string &label, const ModelStore &store, const ModelConfig &cfg,
                   const std::vector<int32_t> &prompt, const Opts &o)
{
	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl, label + ": create backends");
	if (!cpu || !mtl)
		return;
	CHECK(mtl->kind() == BackendKind::Metal && cpu->kind() == BackendKind::Cpu,
	      label + ": backend kinds");
	std::vector<float> oc, om;
	CHECK(run_backend(*cpu, store, cfg, prompt, o, oc), label + ": run CPU");
	CHECK(run_backend(*mtl, store, cfg, prompt, o, om), label + ": run Metal");
	const Parity p = compare(oc, om);
	std::printf("  %-58s max_abs=%.3e cos=%.7f (|logit|max=%.3f)\n", label.c_str(), p.max_abs,
	            p.cosine, p.signal);
	CHECK(p.signal > 1e-2,
	      label + ": reference logits vanish (" + std::to_string(p.signal) + ")");
	CHECK(p.max_abs < kTolAbs, label + ": max_abs " + std::to_string(p.max_abs));
	CHECK(p.cosine > kTolCos, label + ": cosine " + std::to_string(p.cosine));
}

/* Standard battery: Auto + Scalar path, chunked prefill + decode + batched tail. */
void expect_family(const std::string &label, const fs::path &path)
{
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
	if (!open_model(path, store, cfg))
		return;
	const std::vector<int32_t> prompt = {2, 5, 9, 3, 12, 7, 20};
	Opts o;
	expect_parity(label + " Metal Auto", *store, cfg, prompt, o);
	o.path = MatmulPath::Scalar;
	o.batched_tail = false;
	expect_parity(label + " Metal Scalar", *store, cfg, prompt, o);
}

/* ========================================================================== */
/* Self-consistency on Metal                                                   */
/* ========================================================================== */

bool metal_load(ComputeBackend &be, const ModelStore &store, const ModelConfig &cfg, uint32_t slots,
                RecurrentStateFormat live = RecurrentStateFormat::Fp32,
                RecurrentStateFormat cached = RecurrentStateFormat::Fp32)
{
	if (be.load_model(store, cfg, 0u, cfg.n_layers, true, true) != 0)
		return false;
	KvPoolConfig kv{};
	kv.max_seq_len = 128u;
	kv.max_slots = slots;
	kv.prefill_chunk = 16u;
	kv.live_state_format = live;
	kv.cached_state_format = cached;
	return be.alloc_state_paged(kv) == 0;
}

bool prefill_slot(ComputeBackend &be, uint32_t layers, uint32_t slot,
                  const std::vector<int32_t> &toks)
{
	const uint32_t n = static_cast<uint32_t>(toks.size());
	BatchItem bi{slot, n - 1u};
	return be.reserve_batch_kv_blocks(&bi, 1u) == 0 && be.embed_tokens(toks.data(), n) == 0 &&
	       be.run_layer_range_slot(0u, layers, slot, 0u, n) == 0;
}

bool decode_slot(ComputeBackend &be, const ModelConfig &cfg, uint32_t slot, int32_t tok,
                 uint32_t pos, std::vector<float> &out)
{
	BatchItem bi{slot, pos};
	out.assign(cfg.vocab_size, 0.0f);
	return be.reserve_batch_kv_blocks(&bi, 1u) == 0 && be.embed_tokens(&tok, 1u) == 0 &&
	       be.run_layer_range_slot(0u, cfg.n_layers, slot, pos, 1u) == 0 &&
	       be.final_norm_and_lm_head(1u, true, out.data()) == 0;
}

/* Prefill of the whole prompt on slot 0 must match the same prompt decoded token by token on slot 1. */
void expect_prefill_vs_step(const std::string &label, const ModelStore &store,
                            const ModelConfig &cfg, const std::vector<int32_t> &prompt,
                            RecurrentStateFormat live)
{
	auto mtl = create_metal_backend(nullptr);
	CHECK(mtl && metal_load(*mtl, store, cfg, 2u, live), label + ": metal load");
	if (!mtl)
		return;
	const uint32_t n = static_cast<uint32_t>(prompt.size());
	std::vector<float> pre(cfg.vocab_size), step(cfg.vocab_size);
	CHECK(prefill_slot(*mtl, cfg.n_layers, 0u, prompt) &&
	              mtl->final_norm_and_lm_head(n, true, pre.data()) == 0,
	      label + ": prefill");
	bool ok = true;
	for (uint32_t i = 0u; i < n && ok; i++)
		ok = decode_slot(*mtl, cfg, 1u, prompt[i], i, step);
	CHECK(ok, label + ": step decode");
	const Parity p = compare(pre, step);
	std::printf("  %-58s max_abs=%.3e cos=%.7f\n", (label + " prefill vs step").c_str(),
	            p.max_abs, p.cosine);
	CHECK(p.max_abs < 1e-3 && p.cosine > kTolCos, label + ": prefill != step decode");
}

/* Multi-slot batched decode vs solo decode, StateSnapshot round trips and recurrent history rollback. */
void expect_batch_snapshot_history(const std::string &label, const ModelStore &store,
                                   const ModelConfig &cfg, RecurrentStateFormat live,
                                   RecurrentStateFormat cached, double snap_tol)
{
	const std::vector<int32_t> pa = {2, 5, 9, 3, 12}, pb = {4, 7, 11};
	const int32_t na = 11, nb = 13;
	const uint32_t la = static_cast<uint32_t>(pa.size()), lb = static_cast<uint32_t>(pb.size());
	const std::string tag = label + " [" + recurrent_state_format_name(live) + "/" +
	                        recurrent_state_format_name(cached) + "]";
	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu && mtl && metal_load(*mtl, store, cfg, 4u, live, cached) &&
	              metal_load(*cpu, store, cfg, 4u, live, cached),
	      tag + ": load");
	if (!cpu || !mtl)
		return;

	for (ComputeBackend *be : {mtl.get(), cpu.get()})
		CHECK(prefill_slot(*be, cfg.n_layers, 0u, pa) &&
		              prefill_slot(*be, cfg.n_layers, 1u, pb),
		      tag + ": prefill");
	StateSnapshot sa{}, sb{};
	CHECK(mtl->capture_state_snapshot_slot(0u, la, 0u, sa) == 0 &&
	              mtl->capture_state_snapshot_slot(1u, lb, 0u, sb) == 0,
	      tag + ": capture");
	CHECK(mtl->restore_state_snapshot_slot(2u, sa, la) == 0 &&
	              mtl->restore_state_snapshot_slot(3u, sb, lb) == 0,
	      tag + ": restore");
	StateSnapshot ca{}, cb{};
	CHECK(cpu->capture_state_snapshot_slot(0u, la, 0u, ca) == 0 &&
	              cpu->capture_state_snapshot_slot(1u, lb, 0u, cb) == 0 &&
	              cpu->restore_state_snapshot_slot(2u, ca, la) == 0 &&
	              cpu->restore_state_snapshot_slot(3u, cb, lb) == 0,
	      tag + ": cpu snapshot round trip");

	/* Solo decode on the source slots, then the restored copies through the batched path. */
	std::vector<float> solo_a, solo_b, cpu_a, cpu_b;
	CHECK(decode_slot(*mtl, cfg, 0u, na, la, solo_a) &&
	              decode_slot(*mtl, cfg, 1u, nb, lb, solo_b),
	      tag + ": solo decode");
	CHECK(decode_slot(*cpu, cfg, 2u, na, la, cpu_a) &&
	              decode_slot(*cpu, cfg, 3u, nb, lb, cpu_b),
	      tag + ": cpu restored decode");
	const int32_t bt[2] = {na, nb};
	const BatchItem items[2] = {{2u, la}, {3u, lb}};
	std::vector<float> bl(2u * cfg.vocab_size);
	CHECK(mtl->reserve_batch_kv_blocks(items, 2u) == 0 && mtl->embed_tokens(bt, 2u) == 0 &&
	              mtl->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0 &&
	              mtl->final_norm_and_lm_head(2u, false, bl.data()) == 0,
	      tag + ": batched decode");
	const std::vector<float> ba(bl.begin(), bl.begin() + cfg.vocab_size),
		bb(bl.begin() + cfg.vocab_size, bl.end());
	const Parity pa_s = compare(solo_a, ba), pb_s = compare(solo_b, bb);
	std::printf("  %-58s max_abs=%.3e / %.3e\n", (tag + " batched vs solo").c_str(),
	            pa_s.max_abs, pb_s.max_abs);
	CHECK(pa_s.max_abs < snap_tol && pb_s.max_abs < snap_tol, tag + ": batched != solo");
	const Parity pc = compare(cpu_a, ba);
	std::printf("  %-58s max_abs=%.3e cos=%.7f\n", (tag + " metal batched vs cpu").c_str(),
	            pc.max_abs, pc.cosine);
	CHECK(pc.max_abs < std::max(kTolAbs, snap_tol) && pc.cosine > kTolCos,
	      tag + ": batched vs cpu");

	/* Speculative history: draft 2 tokens with history on, commit after the first, compare with a plain step. */
	CHECK(mtl->restore_state_snapshot_slot(0u, sa, la) == 0, tag + ": restore for history");
	CHECK(mtl->snapshot_recurrent_state() == 0 &&
	              mtl->set_recurrent_history_mode(true, 4u) == 0,
	      tag + ": history on");
	const int32_t draft[2] = {na, nb};
	BatchItem rd{0u, la + 1u};
	std::vector<float> dl(2u * cfg.vocab_size);
	CHECK(mtl->reserve_batch_kv_blocks(&rd, 1u) == 0 && mtl->embed_tokens(draft, 2u) == 0 &&
	              mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, la, 2u) == 0 &&
	              mtl->final_norm_and_lm_head(2u, false, dl.data()) == 0,
	      tag + ": draft");
	CHECK(mtl->commit_recurrent_slot(0u) == 0 &&
	              mtl->set_recurrent_history_mode(false, 0u) == 0,
	      tag + ": commit");
	std::vector<float> post;
	CHECK(decode_slot(*mtl, cfg, 0u, nb, la + 1u, post), tag + ": post-commit decode");
	const std::vector<float> d1(dl.begin() + cfg.vocab_size, dl.end());
	const Parity ph = compare(post, d1);
	std::printf("  %-58s max_abs=%.3e\n", (tag + " history commit").c_str(), ph.max_abs);
	CHECK(ph.max_abs < 1e-4, tag + ": post-commit != 2nd draft token");
}

/* ========================================================================== */
/* DualGpuEngine                                                               */
/* ========================================================================== */

bool engine_run(const fs::path &model, ExecMode mode, GpuChoice first, GpuChoice second,
                bool prefix_cache, std::vector<int32_t> &out, const std::vector<int32_t> &prompt,
                const char *label)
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
		opts.split_layer = 1u;
	if (mode == ExecMode::ExpertSplit)
		opts.expert_ratio = 0.5f;
	std::string err;
	int rc = eng.init(opts, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[%s] init(mode=%d) failed: %d (%s)\n", label,
		             static_cast<int>(mode), rc, err.c_str());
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
		std::fprintf(stderr, "[%s] generate(mode=%d) failed: %d (%s)\n", label,
		             static_cast<int>(mode), rc, err.c_str());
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
			             label, rc, st2.prefix_cache_hit, st2.cached_prompt_tokens);
			return false;
		}
	}
	return true;
}

void expect_engine_modes(const std::string &label, const fs::path &model, bool moe)
{
	const std::vector<int32_t> prompt = make_prompt(18u);
	std::vector<int32_t> ref, sm, ls, es, esm, pd;
	CHECK(engine_run(model, ExecMode::SingleCpu, GpuChoice::Cpu, GpuChoice::Cpu, false, ref,
	                 prompt, label.c_str()),
	      label + ": SingleCpu");
	CHECK(engine_run(model, ExecMode::SingleMetal, GpuChoice::Metal, GpuChoice::Metal, true, sm,
	                 prompt, label.c_str()),
	      label + ": SingleMetal + PrefixCache");
	CHECK(sm == ref, label + ": SingleMetal == SingleCpu");
	CHECK(engine_run(model, ExecMode::LayerSplit, GpuChoice::Metal, GpuChoice::Cpu, false, ls,
	                 prompt, label.c_str()),
	      label + ": LayerSplit Metal+Cpu");
	CHECK(ls == ref, label + ": LayerSplit == SingleCpu");
	CHECK(engine_run(model, ExecMode::PrefillDecode, GpuChoice::Metal, GpuChoice::Cpu, false,
	                 pd, prompt, label.c_str()),
	      label + ": PrefillDecode Metal->Cpu");
	CHECK(pd == ref, label + ": PrefillDecode == SingleCpu");
	if (moe) {
		CHECK(engine_run(model, ExecMode::ExpertSplit, GpuChoice::Metal, GpuChoice::Cpu,
		                 false, es, prompt, label.c_str()),
		      label + ": ExpertSplit Metal+Cpu");
		CHECK(es == ref, label + ": ExpertSplit Metal+Cpu == SingleCpu");
		CHECK(engine_run(model, ExecMode::ExpertSplit, GpuChoice::Metal, GpuChoice::Metal,
		                 false, esm, prompt, label.c_str()),
		      label + ": ExpertSplit Metal+Metal");
		CHECK(esm == ref, label + ": ExpertSplit Metal+Metal == SingleCpu");
	}
	std::printf("  %-58s ok (tokens %d %d %d %d)\n", (label + " DualGpuEngine modes").c_str(),
	            ref[0], ref[1], ref[2], ref[3]);
}

} /* namespace */

int main()
{
	TempDir dir("all");
	std::printf("=== WS-1C Metal vs CpuRefBackend parity ===\n");

	std::printf("--- Nemotron-H ---\n");
	const fs::path nem_dense = build_nemotron(dir.path, false, false);
	const fs::path nem_dense_b = build_nemotron(dir.path, false, true);
	const fs::path nem_moe = build_nemotron(dir.path, true, false);
	const fs::path nem_moe_b = build_nemotron(dir.path, true, true);
	expect_family("Nemotron-H dense M*-", nem_dense);
	expect_family("Nemotron-H dense M*- +bias", nem_dense_b);
	expect_family("Nemotron-H latent MoE M*-E", nem_moe);
	expect_family("Nemotron-H latent MoE M*-E +bias", nem_moe_b);

	std::printf("--- LFM2 ---\n");
	const fs::path lfm_dense = build_lfm2(dir.path, false, false);
	const fs::path lfm_dense_b = build_lfm2(dir.path, false, true);
	const fs::path lfm_moe = build_lfm2(dir.path, true, false);
	expect_family("LFM2 dense", lfm_dense);
	expect_family("LFM2 dense +bias", lfm_dense_b);
	expect_family("LFM2-MoE", lfm_moe);

	std::printf("--- Granite 4.0 Hybrid ---\n");
	const fs::path gr_dense = build_granite(dir.path, false, true);
	const fs::path gr_moe = build_granite(dir.path, true, false);
	expect_family("Granite dense (RoPE)", gr_dense);
	expect_family("Granite MoE (NoPE)", gr_moe);

	std::printf("--- Bamba ---\n");
	const fs::path bamba = build_bamba(dir.path);
	expect_family("Bamba", bamba);

	std::printf("--- Wide d_state=128 & odd head_dim=11 ---\n");
	MambaDims wide_m{};
	wide_m.heads = 4u;
	wide_m.hd = 11u; /* non-multiple of 8 exercises inactive threadgroup rows */
	wide_m.groups = 2u;
	wide_m.dstate = 128u; /* > 32 exercises multi-stride lane loops (4x32) */
	wide_m.conv_k = 4u;
	const fs::path nem_wide = build_nemotron(dir.path, false, false, wide_m, "_wide128_hd11");
	expect_family("Nemotron-H wide d_state=128 hd=11", nem_wide);

	std::printf("--- SSD chunking, BF16 state, dt clamps ---\n");
	for (const auto &[label, path] :
	     {std::pair<const char *, fs::path>{"Nemotron-H", nem_moe},
	      std::pair<const char *, fs::path>{"Nemotron-H wide128", nem_wide},
	      std::pair<const char *, fs::path>{"Bamba", bamba},
	      std::pair<const char *, fs::path>{"Granite MoE", gr_moe}}) {
		std::unique_ptr<ModelStore> store;
		ModelConfig cfg{};
		if (!open_model(path, store, cfg))
			continue;
		const std::vector<int32_t> long_prompt =
			make_prompt(77u); /* 3 SSD chunks of 32 (last partial) */
		Opts o;
		o.prefill_chunk = 77u;
		o.n_decode = 2u;
		expect_parity(std::string(label) + " 77-token single-chunk prefill", *store, cfg,
		              long_prompt, o);
		o.prefill_chunk = 33u;
		expect_parity(std::string(label) + " 77-token 33-token chunks", *store, cfg,
		              long_prompt, o);
		o = Opts{};
		o.live_fmt = RecurrentStateFormat::Bf16;
		expect_parity(std::string(label) + " BF16 live state", *store, cfg, make_prompt(9u),
		              o);
		o = Opts{};
		o.dt_min = 0.01f;
		o.dt_max = 0.3f;
		expect_parity(std::string(label) + " dt_min/dt_max clamp", *store, cfg,
		              make_prompt(9u), o);
	}

	std::printf("--- prefill vs step, batched vs solo, snapshots, history ---\n");
	for (const auto &[label, path] : {std::pair<const char *, fs::path>{"Nemotron-H", nem_moe},
	                                  std::pair<const char *, fs::path>{"LFM2-MoE", lfm_moe},
	                                  std::pair<const char *, fs::path>{"Granite MoE", gr_moe},
	                                  std::pair<const char *, fs::path>{"Bamba", bamba}}) {
		std::unique_ptr<ModelStore> store;
		ModelConfig cfg{};
		if (!open_model(path, store, cfg))
			continue;
		expect_prefill_vs_step(label, *store, cfg, make_prompt(11u),
		                       RecurrentStateFormat::Fp32);
		expect_prefill_vs_step(std::string(label) + " BF16", *store, cfg, make_prompt(11u),
		                       RecurrentStateFormat::Bf16);
		expect_batch_snapshot_history(label, *store, cfg, RecurrentStateFormat::Fp32,
		                              RecurrentStateFormat::Fp32, 1e-4);
		expect_batch_snapshot_history(label, *store, cfg, RecurrentStateFormat::Bf16,
		                              RecurrentStateFormat::Bf16, 1e-3);
		expect_batch_snapshot_history(label, *store, cfg, RecurrentStateFormat::Fp32,
		                              RecurrentStateFormat::Q8_0, 5e-2);
	}

	std::printf("--- DualGpuEngine (SingleMetal / PrefixCache / LayerSplit / ExpertSplit / "
	            "PrefillDecode) ---\n");
	expect_engine_modes("Nemotron-H", nem_moe, true);
	expect_engine_modes("LFM2-MoE", lfm_moe, true);
	expect_engine_modes("Granite MoE", gr_moe, true);
	expect_engine_modes("Bamba", bamba, false);
	expect_engine_modes("LFM2 dense", lfm_dense, false);

	if (g_failures != 0) {
		std::fprintf(stderr, "test_engine_ws1c_metal: %d FAILURE(S)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_ws1c_metal: ALL PASS\n");
	return 0;
}
