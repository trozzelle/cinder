/*
 * Cinder: tests/test_engine_ws1c_hip.cpp
 *
 * WS-1C PR 2b: Mamba-2 / ShortConv hybrids on the R9700 HIP 7 / CUDA backend.
 *   Nemotron-H / Nemotron-3 (single-sublayer Mamba-2 + NoPE attention + ReLU^2 MLP + latent ReLU^2 MoE),
 *   LFM2 / LFM2-MoE (ShortConv), Granite 4.0 Hybrid (Mamba-2, residual multiplier, dense + MoE), Bamba.
 *
 * 1. HSACO symbol presence: every WS-1C kernel is in the code object named by CINDER_HSACO.
 * 2. Mock-HIP (argv[1] = tests/mock_hip.c dylib): module load, weight upload, eager launch dispatch (prefill /
 *    decode / multi-slot batched / BF16 live state / history rollback), state snapshot + restore, LayerSplit
 *    layer ranges, ExpertSplit experts_only worker with latent ReLU^2 experts, and kernel-symbol rollback.
 * 3. Live R9700 parity against the FP32 CPU oracle (CINDER_HIP_LIB / CINDER_HSACO): prefill, decode, batched
 *    decode and snapshot restore. Reported as SKIPPED (exit 0) when no live HIP device is attached, unless
 *    CINDER_REQUIRE_HIP=1; a skip is never a hardware pass.
 */

#include "backend/common/backend.h"
#include "formats/gguf.h"
#include "harness/mock_hip.h"
#include "core/model_config.h"
#include "formats/model_store.h"

#include <macrdna/metal.h>
#include <macrdna/metal_hip.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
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

int g_failures = 0;
int g_skips = 0;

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
		       ("cinder_ws1c_hip_" + std::string(tag) + "_" + std::to_string(::getpid()) +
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

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9f;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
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

/* -------------------------------------------------------------------------- */
/* Synthetic hybrid model GGUFs (tiny dims; F32 weights; same tensor names as the CPU oracle suite)       */
/* -------------------------------------------------------------------------- */

constexpr uint32_t V = 32u, D = 16u, H = 2u, KV = 1u, HD = 8u;
constexpr uint32_t M_HEADS = 4u, M_HD = 8u, M_INNER = M_HEADS * M_HD, M_GROUPS = 2u, M_DSTATE = 4u,
		   M_CONV_K = 4u;
constexpr uint32_t M_CONV_DIM = M_INNER + 2u * M_GROUPS * M_DSTATE;
constexpr uint32_t M_IN_DIM = M_INNER + M_CONV_DIM + M_HEADS;

void add_mamba(MiniGgufWriter &w, const std::string &p, uint32_t seed)
{
	const auto alog = det_weights(M_HEADS, seed + 5u, 0.35f);
	std::vector<float> aneg(M_HEADS);
	for (uint32_t i = 0u; i < M_HEADS; i++)
		aneg[i] = -std::exp(alog[i]);
	w.add_f32_tensor(p + "ssm_in.weight", {D, M_IN_DIM}, det_weights(M_IN_DIM * D, seed + 1u));
	w.add_f32_tensor(p + "ssm_conv1d.weight", {M_CONV_K, M_CONV_DIM},
	                 det_weights(M_CONV_DIM * M_CONV_K, seed + 2u));
	w.add_f32_tensor(p + "ssm_conv1d.bias", {M_CONV_DIM},
	                 det_weights(M_CONV_DIM, seed + 3u, 0.05f));
	w.add_f32_tensor(p + "ssm_dt.bias", {M_HEADS}, det_weights(M_HEADS, seed + 4u, 0.3f));
	w.add_f32_tensor(p + "ssm_a", {M_HEADS}, aneg);
	w.add_f32_tensor(p + "ssm_d", {M_HEADS}, det_pos_weights(M_HEADS, seed + 6u, 0.5f, 1.5f));
	w.add_f32_tensor(p + "ssm_norm.weight", {M_INNER}, det_pos_weights(M_INNER, seed + 7u));
	w.add_f32_tensor(p + "ssm_out.weight", {M_INNER, D}, det_weights(D * M_INNER, seed + 8u));
}

void add_attn(MiniGgufWriter &w, const std::string &p, uint32_t seed, bool qk_norm)
{
	w.add_f32_tensor(p + "attn_q.weight", {D, H * HD}, det_weights(H * HD * D, seed + 1u));
	w.add_f32_tensor(p + "attn_k.weight", {D, KV * HD}, det_weights(KV * HD * D, seed + 2u));
	w.add_f32_tensor(p + "attn_v.weight", {D, KV * HD}, det_weights(KV * HD * D, seed + 3u));
	w.add_f32_tensor(p + "attn_output.weight", {H * HD, D}, det_weights(D * H * HD, seed + 4u));
	if (qk_norm) {
		w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, det_pos_weights(HD, seed + 5u));
		w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, det_pos_weights(HD, seed + 6u));
	}
}

void add_swiglu(MiniGgufWriter &w, const std::string &p, uint32_t seed, uint32_t d_ff)
{
	w.add_f32_tensor(p + "ffn_gate.weight", {D, d_ff}, det_weights(d_ff * D, seed + 1u));
	w.add_f32_tensor(p + "ffn_up.weight", {D, d_ff}, det_weights(d_ff * D, seed + 2u));
	w.add_f32_tensor(p + "ffn_down.weight", {d_ff, D}, det_weights(D * d_ff, seed + 3u));
}

void add_norms(MiniGgufWriter &w, const std::string &p, uint32_t seed, bool ffn_norm)
{
	w.add_f32_tensor(p + "attn_norm.weight", {D}, det_pos_weights(D, seed));
	if (ffn_norm)
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, det_pos_weights(D, seed + 90u));
}

void add_mamba_keys(MiniGgufWriter &w, const std::string &a)
{
	w.add_u32(a + ".ssm.conv_kernel", M_CONV_K);
	w.add_u32(a + ".ssm.state_size", M_DSTATE);
	w.add_u32(a + ".ssm.group_count", M_GROUPS);
	w.add_u32(a + ".ssm.inner_size", M_INNER);
	w.add_u32(a + ".ssm.time_step_rank", M_HEADS);
}

/* Nemotron-H: M (Mamba-2) / * (NoPE attention) / - (ReLU^2 MLP) / E (latent ReLU^2 MoE + shared ReLU^2 expert) */
bool write_nemotron(const fs::path &path)
{
	constexpr uint32_t D_FF = 24u, D_LAT = 12u, D_FF_EXP = 16u, D_FF_SH = 20u, N_EXP = 4u,
			   TOP_K = 2u;
	MiniGgufWriter w;
	const std::string a = "nemotron_h_moe";
	w.add_string("general.architecture", a);
	w.add_u32(a + ".block_count", 4u);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".context_length", 128u);
	w.add_u32_array(a + ".attention.head_count", {0u, H, 0u, 0u});
	w.add_u32_array(a + ".attention.head_count_kv", {0u, KV, 0u, 0u});
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".attention.value_length", HD);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_u32_array(a + ".feed_forward_length", {0u, 0u, D_FF, 0u});
	add_mamba_keys(w, a);
	w.add_u32(a + ".expert_count", N_EXP);
	w.add_u32(a + ".expert_used_count", TOP_K);
	w.add_u32(a + ".expert_feed_forward_length", D_FF_EXP);
	w.add_u32(a + ".expert_shared_feed_forward_length", D_FF_SH);
	w.add_u32(a + ".moe_latent_size", D_LAT);
	w.add_bool(a + ".expert_weights_norm", true);
	w.add_f32(a + ".expert_weights_scale", 2.5f);
	add_minimal_gguf_tokenizer(w, V);
	w.add_f32_tensor("token_embd.weight", {D, V}, det_weights(V * D, 100u));
	w.add_f32_tensor("output_norm.weight", {D}, det_pos_weights(D, 101u));
	w.add_f32_tensor("output.weight", {D, V}, det_weights(V * D, 102u));

	add_norms(w, "blk.0.", 110u, false);
	add_mamba(w, "blk.0.", 111u);
	add_norms(w, "blk.1.", 120u, false);
	add_attn(w, "blk.1.", 121u, false);
	add_norms(w, "blk.2.", 130u, false);
	w.add_f32_tensor("blk.2.ffn_up.weight", {D, D_FF}, det_weights(D_FF * D, 131u));
	w.add_f32_tensor("blk.2.ffn_down.weight", {D_FF, D}, det_weights(D * D_FF, 132u));
	add_norms(w, "blk.3.", 140u, false);
	w.add_f32_tensor("blk.3.ffn_gate_inp.weight", {D, N_EXP}, det_weights(N_EXP * D, 141u));
	w.add_f32_tensor("blk.3.exp_probs_b.bias", {N_EXP}, det_weights(N_EXP, 142u, 0.2f));
	w.add_f32_tensor("blk.3.ffn_latent_down.weight", {D, D_LAT}, det_weights(D_LAT * D, 143u));
	w.add_f32_tensor("blk.3.ffn_latent_up.weight", {D_LAT, D}, det_weights(D * D_LAT, 144u));
	w.add_f32_tensor("blk.3.ffn_up_exps.weight", {D_LAT, D_FF_EXP, N_EXP},
	                 det_weights(N_EXP * D_FF_EXP * D_LAT, 145u));
	w.add_f32_tensor("blk.3.ffn_down_exps.weight", {D_FF_EXP, D_LAT, N_EXP},
	                 det_weights(N_EXP * D_LAT * D_FF_EXP, 146u));
	w.add_f32_tensor("blk.3.ffn_up_shexp.weight", {D, D_FF_SH}, det_weights(D_FF_SH * D, 147u));
	w.add_f32_tensor("blk.3.ffn_down_shexp.weight", {D_FF_SH, D},
	                 det_weights(D * D_FF_SH, 148u));
	return w.write(path);
}

/* LFM2: layers 0, 2 ShortConv; 1, 3 QK-norm GQA; moe: layers 2, 3 sigmoid MoE, else dense SwiGLU everywhere */
bool write_lfm2(const fs::path &path, bool moe)
{
	constexpr uint32_t D_FF = 24u, D_FF_EXP = 16u, N_EXP = 4u, TOP_K = 2u, L_CACHE = 3u;
	MiniGgufWriter w;
	const std::string a = moe ? "lfm2moe" : "lfm2";
	w.add_string("general.architecture", a);
	w.add_u32(a + ".block_count", 4u);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".context_length", 128u);
	w.add_u32_array(a + ".attention.head_count", {0u, H, 0u, H});
	w.add_u32_array(a + ".attention.head_count_kv", {0u, KV, 0u, KV});
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".attention.value_length", HD);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32(a + ".rope.freq_base", 1000000.0f);
	w.add_u32(a + ".shortconv.l_cache", L_CACHE);
	w.add_u32(a + ".feed_forward_length", D_FF);
	if (moe) {
		w.add_u32(a + ".leading_dense_block_count", 2u);
		w.add_u32(a + ".expert_count", N_EXP);
		w.add_u32(a + ".expert_used_count", TOP_K);
		w.add_u32(a + ".expert_feed_forward_length", D_FF_EXP);
		w.add_bool(a + ".expert_weights_norm", true);
		w.add_f32(a + ".expert_weights_scale", 1.0f);
	}
	add_minimal_gguf_tokenizer(w, V);
	w.add_f32_tensor("token_embd.weight", {D, V}, det_weights(V * D, 200u));
	w.add_f32_tensor("token_embd_norm.weight", {D}, det_pos_weights(D, 201u));
	for (uint32_t l = 0u; l < 4u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const uint32_t s = 210u + l * 20u;
		add_norms(w, p, s, true);
		if ((l & 1u) == 0u) {
			w.add_f32_tensor(p + "shortconv.in_proj.weight", {D, 3u * D},
			                 det_weights(3u * D * D, s + 2u));
			w.add_f32_tensor(p + "shortconv.conv.weight", {L_CACHE, D},
			                 det_weights(D * L_CACHE, s + 3u));
			w.add_f32_tensor(p + "shortconv.out_proj.weight", {D, D},
			                 det_weights(D * D, s + 4u));
		} else {
			add_attn(w, p, s, true);
		}
		if (!moe || l < 2u) {
			add_swiglu(w, p, s + 10u, D_FF);
		} else {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, N_EXP},
			                 det_weights(N_EXP * D, s + 10u));
			w.add_f32_tensor(p + "exp_probs_b.bias", {N_EXP},
			                 det_weights(N_EXP, s + 11u, 0.25f));
			w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, D_FF_EXP, N_EXP},
			                 det_weights(N_EXP * D_FF_EXP * D, s + 12u));
			w.add_f32_tensor(p + "ffn_up_exps.weight", {D, D_FF_EXP, N_EXP},
			                 det_weights(N_EXP * D_FF_EXP * D, s + 13u));
			w.add_f32_tensor(p + "ffn_down_exps.weight", {D_FF_EXP, D, N_EXP},
			                 det_weights(N_EXP * D * D_FF_EXP, s + 14u));
		}
	}
	return w.write(path);
}

/* Granite 4.0 Hybrid (Mamba-2 + NoPE attention, embedding / attention / residual multipliers, logit divisor) */
bool write_granite(const fs::path &path, bool moe)
{
	constexpr uint32_t D_FF = 24u, D_SH = 20u, D_EXP = 12u, N_EXP = 4u, TOP_K = 2u;
	MiniGgufWriter w;
	const std::string a = "granitehybrid";
	w.add_string("general.architecture", a);
	w.add_u32(a + ".block_count", 2u);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".context_length", 128u);
	w.add_u32_array(a + ".attention.head_count", {0u, H});
	w.add_u32_array(a + ".attention.head_count_kv", {0u, KV});
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".attention.value_length", HD);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_bool(a + ".rope.scaling.finetuned", false);
	w.add_f32(a + ".embedding_scale", 1.5f);
	w.add_f32(a + ".attention.scale", 0.25f);
	w.add_f32(a + ".residual_scale", 0.22f);
	w.add_f32(a + ".logit_scale", 8.0f);
	add_mamba_keys(w, a);
	if (moe) {
		w.add_u32(a + ".expert_count", N_EXP);
		w.add_u32(a + ".expert_used_count", TOP_K);
		w.add_u32(a + ".expert_feed_forward_length", D_EXP);
		w.add_u32(a + ".expert_shared_feed_forward_length", D_SH);
	} else {
		w.add_u32(a + ".feed_forward_length", D_FF);
	}
	add_minimal_gguf_tokenizer(w, V);
	w.add_f32_tensor("token_embd.weight", {D, V}, det_weights(V * D, 300u));
	w.add_f32_tensor("output_norm.weight", {D}, det_pos_weights(D, 301u));
	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const uint32_t s = 310u + l * 20u;
		add_norms(w, p, s, true);
		if (l == 0u)
			add_mamba(w, p, s + 1u);
		else
			add_attn(w, p, s + 1u, false);
		if (!moe) {
			add_swiglu(w, p, s + 12u, D_FF);
		} else {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, N_EXP},
			                 det_weights(N_EXP * D, s + 13u));
			w.add_f32_tensor(p + "ffn_gate_up_exps.weight", {D, 2u * D_EXP, N_EXP},
			                 det_weights(N_EXP * 2u * D_EXP * D, s + 14u));
			w.add_f32_tensor(p + "ffn_down_exps.weight", {D_EXP, D, N_EXP},
			                 det_weights(N_EXP * D * D_EXP, s + 15u));
			w.add_f32_tensor(p + "ffn_gate_up_shexp.weight", {D, 2u * D_SH},
			                 det_weights(2u * D_SH * D, s + 16u));
			w.add_f32_tensor(p + "ffn_down_shexp.weight", {D_SH, D},
			                 det_weights(D * D_SH, s + 17u));
		}
	}
	return w.write(path);
}

/* Bamba: Mamba-2 + partial-RoPE GQA + SwiGLU */
bool write_bamba(const fs::path &path)
{
	constexpr uint32_t D_FF = 24u;
	MiniGgufWriter w;
	const std::string a = "bamba";
	w.add_string("general.architecture", a);
	w.add_u32(a + ".block_count", 2u);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".context_length", 128u);
	w.add_u32_array(a + ".attention.head_count", {0u, H});
	w.add_u32_array(a + ".attention.head_count_kv", {0u, KV});
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".attention.value_length", HD);
	w.add_u32(a + ".rope.dimension_count", HD / 2u);
	w.add_f32(a + ".rope.freq_base", 10000.0f);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_u32(a + ".feed_forward_length", D_FF);
	add_mamba_keys(w, a);
	add_minimal_gguf_tokenizer(w, V);
	w.add_f32_tensor("token_embd.weight", {D, V}, det_weights(V * D, 400u));
	w.add_f32_tensor("output_norm.weight", {D}, det_pos_weights(D, 401u));
	w.add_f32_tensor("output.weight", {D, V}, det_weights(V * D, 402u));
	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const uint32_t s = 410u + l * 20u;
		add_norms(w, p, s, true);
		if (l == 0u)
			add_mamba(w, p, s + 1u);
		else
			add_attn(w, p, s + 1u, false);
		add_swiglu(w, p, s + 12u, D_FF);
	}
	return w.write(path);
}

/* What one family must dispatch. */
struct Family {
	const char *name;
	fs::path path;
	uint32_t n_mamba = 0u;
	uint32_t n_shortconv = 0u;
	bool relu2 = false; /* non-gated ReLU^2 FFN / MoE / shared expert launches */
	bool residual_scale =
		false; /* Granite multiplier: scaled residual adds, no fused add + norm */
	bool latent_moe = false;
	uint32_t split_layer = 2u; /* LayerSplit boundary */
};

/* -------------------------------------------------------------------------- */
/* 1. HSACO symbols                                                           */
/* -------------------------------------------------------------------------- */

const char *const kWs1cKernels[] = {
	"mamba2_conv1d_silu_f32",        "mamba2_decode_ssm_f32",
	"mamba2_decode_ssm_bf16",        "mamba2_prefill_ssd_chunk_f32",
	"mamba2_prefill_ssd_chunk_bf16", "mamba2_gated_rmsnorm_f32",
	"shortconv_fused_f32",           "relu2_f32",
	"residual_add_scaled_f32",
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
	for (const char *k : kWs1cKernels)
		CHECK(blob.find(k) != std::string::npos, std::string("HSACO has kernel ") + k);
}

/* -------------------------------------------------------------------------- */
/* 2. Mock-HIP                                                                */
/* -------------------------------------------------------------------------- */

struct MockCtx {
	std::string lib;
	std::string hsaco;
	mock_hip_state *(*get_state)() = nullptr;
	void (*reset_state)() = nullptr;
};

int count_launches(const mock_hip_state *st, const char *name)
{
	int n = 0;
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			n++;
	}
	return n;
}

bool open_family(const Family &f, GgufFile &gguf, ModelConfig &cfg)
{
	return gguf.open(f.path.string()) == 0 && gguf.parse_model_config(cfg) == 0;
}

KvPoolConfig pool_cfg(RecurrentStateFormat live)
{
	KvPoolConfig kv{};
	kv.max_seq_len = 64u;
	kv.max_slots = 4u;
	kv.prefill_chunk = 16u;
	kv.live_state_format = live;
	return kv;
}

/* Prefill `n` tokens on `slot` over [0, n_layers). */
int prefill_slot(ComputeBackend &b, const ModelConfig &cfg, uint32_t slot,
                 const std::vector<int32_t> &toks)
{
	const uint32_t n = static_cast<uint32_t>(toks.size());
	BatchItem bi{slot, n - 1u};
	int rc = b.reserve_batch_kv_blocks(&bi, 1u);
	if (rc == 0)
		rc = b.embed_tokens(toks.data(), n);
	if (rc == 0)
		rc = b.run_layer_range_slot(0u, cfg.n_layers, slot, 0u, n);
	return rc;
}

void mock_family(MockCtx &mc, const Family &f)
{
	const std::string tag = std::string(f.name) + ": ";
	mc.reset_state();
	mock_hip_state *st = mc.get_state();
	{
		auto hip = create_hip_backend(mc.lib, mc.hsaco);
		CHECK(hip != nullptr, tag + "create_hip_backend");
		if (!hip)
			return;
		GgufFile gguf;
		ModelConfig cfg;
		CHECK(open_family(f, gguf, cfg), tag + "open + parse");
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
		      tag + "load_model (upload every hybrid weight)");
		CHECK(hip->alloc_state_paged(pool_cfg(RecurrentStateFormat::Fp32)) == 0,
		      tag + "alloc_state_paged");
		const std::vector<int32_t> toks = {2, 5, 9, 3, 12};
		const int nm = static_cast<int>(f.n_mamba);

		/* prefill: exact chunked SSD for Mamba-2, fused short conv for LFM2, ReLU^2 where non-gated */
		st->launch_log_count = 0;
		CHECK(prefill_slot(*hip, cfg, 0u, toks) == 0, tag + "prefill");
		CHECK(count_launches(st, "mamba2_conv1d_silu_f32") == nm,
		      tag + "prefill conv launches");
		CHECK(count_launches(st, "mamba2_prefill_ssd_chunk_f32") == nm,
		      tag + "prefill uses chunked SSD");
		CHECK(count_launches(st, "mamba2_decode_ssm_f32") == 0,
		      tag + "prefill avoids the sequential kernel");
		CHECK(count_launches(st, "mamba2_gated_rmsnorm_f32") == nm,
		      tag + "prefill gated RMSNorm");
		CHECK(count_launches(st, "shortconv_fused_f32") == static_cast<int>(f.n_shortconv),
		      tag + "prefill shortconv");
		CHECK((count_launches(st, "relu2_f32") > 0) == f.relu2,
		      tag + "relu2 launches iff non-gated ReLU^2");
		CHECK((count_launches(st, "residual_add_scaled_f32") > 0) == f.residual_scale,
		      tag + "scaled residual iff residual_scale");
		if (f.residual_scale || cfg.single_sublayer_blocks)
			CHECK(count_launches(st, "add_residual_rmsnorm") == 0,
			      tag + "no fused add + norm when single-sublayer / scaled");
		if (f.residual_scale)
			CHECK(count_launches(st, "residual_add_scaled_f32") ==
			              static_cast<int>(2u * cfg.n_layers),
			      tag + "every block residual is scaled");

		/* single-token decode: sequential SSM kernel */
		st->launch_log_count = 0;
		const int32_t next = 7;
		BatchItem d0{0u, static_cast<uint32_t>(toks.size())};
		CHECK(hip->reserve_batch_kv_blocks(&d0, 1u) == 0 &&
		              hip->embed_tokens(&next, 1u) == 0 &&
		              hip->run_layer_range_slot(0u, cfg.n_layers, 0u, d0.pos, 1u) == 0,
		      tag + "decode");
		CHECK(count_launches(st, "mamba2_decode_ssm_f32") == nm,
		      tag + "decode uses the sequential SSM kernel");
		CHECK(count_launches(st, "mamba2_prefill_ssd_chunk_f32") == 0,
		      tag + "decode avoids chunked SSD");
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == 0, tag + "lm head");

		/* multi-slot batched decode: slots 1 and 2 */
		CHECK(prefill_slot(*hip, cfg, 1u, toks) == 0 &&
		              prefill_slot(*hip, cfg, 2u, toks) == 0,
		      tag + "prefill slots 1, 2");
		BatchItem items[2] = {{1u, 5u}, {2u, 5u}};
		int32_t btoks[2] = {7, 8};
		st->launch_log_count = 0;
		CHECK(hip->reserve_batch_kv_blocks(items, 2u) == 0 &&
		              hip->embed_tokens(btoks, 2u) == 0 &&
		              hip->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0,
		      tag + "batched decode");
		CHECK(count_launches(st, "mamba2_decode_ssm_f32") == nm,
		      tag + "batched decode SSM launches");
		for (int i = 0; i < st->launch_log_count; i++) {
			if (std::strcmp(st->launch_log[i].name, "mamba2_decode_ssm_f32") == 0)
				CHECK(st->launch_log[i].gz == 2u,
				      tag + "batched SSM grid z = items");
			if (std::strcmp(st->launch_log[i].name, "mamba2_conv1d_silu_f32") == 0 ||
			    std::strcmp(st->launch_log[i].name, "shortconv_fused_f32") == 0)
				CHECK(st->launch_log[i].gy == 2u,
				      tag + "batched conv grid y = items");
		}
		CHECK(count_launches(st, "shortconv_fused_f32") == static_cast<int>(f.n_shortconv),
		      tag + "batched shortconv");

		/* state snapshot / restore of the recurrent slots (conv + SSM, conv-only for ShortConv) */
		StateSnapshot snap{};
		CHECK(hip->capture_state_snapshot_slot(0u, 6u, 0u, snap) == 0 && !snap.empty(),
		      tag + "capture snapshot");
		CHECK(hip->restore_state_snapshot_slot(3u, snap, 6u) == 0,
		      tag + "restore snapshot");

		/* speculative history: per-token states force the sequential kernel; commit restores one */
		CHECK(hip->snapshot_recurrent_state() == 0, tag + "snapshot_recurrent_state");
		CHECK(hip->set_recurrent_history_mode(true, 4u) == 0, tag + "history mode");
		int32_t draft[2] = {4, 6};
		BatchItem rd{0u, 6u};
		st->launch_log_count = 0;
		CHECK(hip->reserve_batch_kv_blocks(&rd, 1u) == 0 &&
		              hip->embed_tokens(draft, 2u) == 0 &&
		              hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 6u, 2u) == 0,
		      tag + "draft 2 tokens");
		CHECK(count_launches(st, "mamba2_prefill_ssd_chunk_f32") == 0 &&
		              count_launches(st, "mamba2_decode_ssm_f32") == nm,
		      tag + "history recording runs the sequential SSM kernel");
		CHECK(hip->commit_recurrent_slot(0u) == 0, tag + "commit_recurrent_slot");
		CHECK(hip->set_recurrent_history_mode(false, 0u) == 0, tag + "history off");
		CHECK(hip->rollback_recurrent_state() == 0, tag + "rollback_recurrent_state");
		CHECK(hip->sync() == 0, tag + "sync");
	}
	CHECK(st->active_allocs == 0, tag + "teardown frees every allocation");
}

/* BF16 live state selects the BF16 kernels (prefill chunk and sequential). */
void mock_bf16(MockCtx &mc, const Family &f)
{
	const std::string tag = std::string(f.name) + " bf16: ";
	mc.reset_state();
	mock_hip_state *st = mc.get_state();
	{
		auto hip = create_hip_backend(mc.lib, mc.hsaco);
		CHECK(hip != nullptr, tag + "create");
		if (!hip)
			return;
		GgufFile gguf;
		ModelConfig cfg;
		CHECK(open_family(f, gguf, cfg) &&
		              hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
		      tag + "load");
		CHECK(hip->alloc_state_paged(pool_cfg(RecurrentStateFormat::Bf16)) == 0,
		      tag + "alloc");
		const std::vector<int32_t> toks = {2, 5, 9, 3, 12};
		st->launch_log_count = 0;
		CHECK(prefill_slot(*hip, cfg, 0u, toks) == 0, tag + "prefill");
		CHECK(count_launches(st, "mamba2_prefill_ssd_chunk_bf16") ==
		                      static_cast<int>(f.n_mamba) &&
		              count_launches(st, "mamba2_prefill_ssd_chunk_f32") == 0,
		      tag + "BF16 chunked SSD");
		const int32_t next = 7;
		BatchItem d0{0u, 5u};
		st->launch_log_count = 0;
		CHECK(hip->reserve_batch_kv_blocks(&d0, 1u) == 0 &&
		              hip->embed_tokens(&next, 1u) == 0 &&
		              hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 5u, 1u) == 0,
		      tag + "decode");
		CHECK(count_launches(st, "mamba2_decode_ssm_bf16") == static_cast<int>(f.n_mamba) &&
		              count_launches(st, "mamba2_decode_ssm_f32") == 0,
		      tag + "BF16 sequential SSM");
	}
	CHECK(st->active_allocs == 0, tag + "teardown");
}

/*
 * LayerSplit + PrefillDecode state transfer: two backends own disjoint layer ranges and exchange the residual through a
 * shared slot; a third full backend imports every layer's recurrent / KV state the first one exported. Layer state sizes
 * match the CPU oracle's (MlpOnly / MoeOnly blocks are stateless, ShortConv is conv-only).
 */
void mock_layer_split(MockCtx &mc, const Family &f)
{
	const std::string tag = std::string(f.name) + " LayerSplit: ";
	mc.reset_state();
	mock_hip_state *st = mc.get_state();
	macrdna_metal_ctx_t *mctx = nullptr;
	macrdna_metal_buf_t *shared = nullptr;
	{
		GgufFile gguf;
		ModelConfig cfg;
		CHECK(open_family(f, gguf, cfg), tag + "open");
		auto a = create_hip_backend(mc.lib, mc.hsaco);
		auto b = create_hip_backend(mc.lib, mc.hsaco);
		auto c = create_hip_backend(mc.lib, mc.hsaco);
		auto cpu = create_cpu_backend();
		CHECK(a && b && c && cpu, tag + "create");
		if (!a || !b || !c || !cpu)
			return;
		const uint32_t sp = f.split_layer;
		CHECK(a->load_model(gguf, cfg, 0u, sp, true, false) == 0, tag + "load first half");
		CHECK(b->load_model(gguf, cfg, sp, cfg.n_layers, false, true) == 0,
		      tag + "load second half");
		CHECK(c->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
		      tag + "load full model");
		CHECK(cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
		      tag + "load CPU oracle");
		const KvPoolConfig kv = pool_cfg(RecurrentStateFormat::Fp32);
		CHECK(a->alloc_state_paged(kv) == 0 && b->alloc_state_paged(kv) == 0 &&
		              c->alloc_state_paged(kv) == 0 && cpu->alloc_state_paged(kv) == 0,
		      tag + "alloc");

		CHECK(macrdna_metal_ctx_create(&mctx) == 0, tag + "metal ctx");
		CHECK(macrdna_metal_hip_alloc(mctx, a->hip_alloc_fns(), 1u << 20,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0,
		      tag + "shared buffer");

		const std::vector<int32_t> toks = {2, 5, 9, 3, 12};
		const uint32_t n = static_cast<uint32_t>(toks.size());
		BatchItem bi{0u, n - 1u};
		CHECK(a->reserve_batch_kv_blocks(&bi, 1u) == 0 &&
		              b->reserve_batch_kv_blocks(&bi, 1u) == 0,
		      tag + "reserve");
		st->launch_log_count = 0;
		CHECK(a->embed_tokens(toks.data(), n) == 0 &&
		              a->run_layer_range_slot(0u, sp, 0u, 0u, n) == 0,
		      tag + "first half");
		const int first_conv = count_launches(st, "mamba2_conv1d_silu_f32") +
		                       count_launches(st, "shortconv_fused_f32");
		CHECK(a->write_hidden_to_shared(shared, 0u, n, true) == 0 &&
		              b->read_hidden_from_shared(shared, 0u, n, true) == 0,
		      tag + "hidden transfer");
		st->launch_log_count = 0;
		CHECK(b->run_layer_range_slot(sp, cfg.n_layers, 0u, 0u, n) == 0,
		      tag + "second half");
		const int second_conv = count_launches(st, "mamba2_conv1d_silu_f32") +
		                        count_launches(st, "shortconv_fused_f32");
		CHECK(first_conv + second_conv == static_cast<int>(f.n_mamba + f.n_shortconv),
		      tag + "each recurrent layer runs on exactly one half");
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		CHECK(b->final_norm_and_lm_head(n, true, logits.data()) == 0,
		      tag + "lm head on the second half");

		/* PrefillDecode: layer states of the first backend (full-model view) into backend c */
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
			if (layer_kind_is_ffn_only(cfg.layer_kind(l)))
				CHECK(bytes == 0u, tag + "FFN-only block is stateless");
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

void write_route(void *cpu_base, size_t off, uint32_t n_tokens, uint32_t top_k, uint32_t n_exp)
{
	uint8_t *p = static_cast<uint8_t *>(cpu_base) + off;
	MoeRouteHeader hdr{};
	hdr.n_tokens = n_tokens;
	hdr.top_k = top_k;
	hdr.n_active_remote = n_tokens * top_k;
	std::memcpy(p, &hdr, sizeof(hdr));
	p += sizeof(hdr);
	std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * top_k);
	std::vector<float> wts(ids.size(), 1.0f / static_cast<float>(top_k));
	for (uint32_t t = 0u; t < n_tokens; t++)
		for (uint32_t k = 0u; k < top_k; k++)
			ids[static_cast<size_t>(t) * top_k + k] =
				static_cast<int32_t>((t + 3u * k) % n_exp);
	std::memcpy(p, ids.data(), ids.size() * sizeof(int32_t));
	p += ids.size() * sizeof(int32_t);
	std::memcpy(p, wts.data(), wts.size() * sizeof(float));
}

/*
 * ExpertSplit on Nemotron-H: an experts_only worker serves the latent ReLU^2 experts of its slice (down-project,
 * experts, up-project; the shared expert and up bias stay on the primary); the primary's single-sublayer mixer blocks
 * add no residual in begin/finish, and its MoeOnly block reads the attn_norm output.
 */
void mock_expert_split(MockCtx &mc, const Family &f)
{
	const std::string tag = std::string(f.name) + " ExpertSplit: ";
	mc.reset_state();
	mock_hip_state *st = mc.get_state();
	macrdna_metal_ctx_t *mctx = nullptr;
	macrdna_metal_buf_t *shared = nullptr;
	{
		GgufFile gguf;
		ModelConfig cfg;
		CHECK(open_family(f, gguf, cfg), tag + "open");
		auto primary = create_hip_backend(mc.lib, mc.hsaco);
		auto worker = create_hip_backend(mc.lib, mc.hsaco);
		CHECK(primary != nullptr && worker != nullptr, tag + "create");
		if (!primary || !worker)
			return;
		ExpertSlice ps{};
		ps.exp_start = 0u;
		ps.exp_end = 2u;
		ExpertSlice ws{};
		ws.exp_start = 2u;
		ws.exp_end = 4u;
		ws.experts_only = true;
		CHECK(primary->load_model(gguf, cfg, 0u, cfg.n_layers, true, true, ps) == 0,
		      tag + "load primary slice [0, 2)");
		CHECK(worker->load_model(gguf, cfg, 0u, cfg.n_layers, false, false, ws) == 0,
		      tag + "load experts_only worker [2, 4)");
		CHECK(primary->alloc_state_paged(pool_cfg(RecurrentStateFormat::Fp32)) == 0 &&
		              worker->alloc_state(32u) == 0,
		      tag + "alloc");

		CHECK(macrdna_metal_ctx_create(&mctx) == 0, tag + "metal ctx");
		CHECK(macrdna_metal_hip_alloc(mctx, worker->hip_alloc_fns(), 65536u,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0,
		      tag + "shared buffer");
		macrdna_metal_buf_info bi = {};
		CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0, tag + "buffer info");

		/* worker: latent ReLU^2 experts of layer 3 only */
		write_route(bi.cpu_ptr, 4096u, 2u, cfg.n_experts_used, cfg.n_experts);
		st->launch_log_count = 0;
		CHECK(worker->run_moe_experts_from_shared(3u, 2u, shared, 0u, 4096u, 8192u, true) ==
		              0,
		      tag + "worker experts");
		CHECK(count_launches(st, "relu2_f32") > 0, tag + "worker runs ReLU^2 experts");
		CHECK(count_launches(st, "mamba2_conv1d_silu_f32") == 0 &&
		              count_launches(st, "shortconv_fused_f32") == 0,
		      tag + "worker holds no mixer");

		/* primary: mixer-only block 0 contributes no residual in begin / local / finish */
		const std::vector<int32_t> toks = {2, 5, 9, 3, 12};
		BatchItem pi{0u, 4u};
		CHECK(primary->reserve_batch_kv_blocks(&pi, 1u) == 0 &&
		              primary->embed_tokens(toks.data(), 5u) == 0,
		      tag + "embed");
		uint32_t remote = 99u;
		st->launch_log_count = 0;
		CHECK(primary->run_layer_split_moe_begin_slot(0u, 0u, 0u, 5u, 2u, 4u, shared, 0u,
		                                              4096u, true, &remote) == 0,
		      tag + "begin block 0");
		CHECK(remote == 0u, tag + "mixer block routes nothing remote");
		CHECK(primary->run_layer_split_moe_local(0u, 5u) == 0, tag + "local block 0");
		const int res_before = count_launches(st, "add_residual") +
		                       count_launches(st, "residual_add_scaled_f32");
		CHECK(primary->run_layer_split_moe_finish(0u, 5u, shared, 8192u, false, true) == 0,
		      tag + "finish block 0");
		CHECK(count_launches(st, "add_residual") +
		                      count_launches(st, "residual_add_scaled_f32") ==
		              res_before,
		      tag + "finish adds no second residual to a mixer-only block");
		CHECK(count_launches(st, "mamba2_conv1d_silu_f32") == 1,
		      tag + "begin ran the Mamba-2 mixer");

		/* primary: MoeOnly block 3 (norm only, router on it, local slice + shared ReLU^2 expert) */
		for (uint32_t l = 1u; l < 3u; l++)
			CHECK(primary->run_layer_range_slot(l, l + 1u, 0u, 0u, 5u) == 0,
			      tag + "intermediate block");
		write_route(bi.cpu_ptr, 4096u, 5u, cfg.n_experts_used, cfg.n_experts);
		st->launch_log_count = 0;
		CHECK(primary->run_layer_split_moe_begin_slot(3u, 0u, 0u, 5u, 2u, 4u, shared, 0u,
		                                              4096u, true, &remote) == 0,
		      tag + "begin MoeOnly block");
		CHECK(primary->run_layer_split_moe_local(3u, 5u) == 0, tag + "local MoeOnly block");
		CHECK(count_launches(st, "relu2_f32") > 0,
		      tag + "primary local experts + shared expert use ReLU^2");
		CHECK(primary->run_layer_split_moe_finish(3u, 5u, shared, 8192u, false, true) == 0,
		      tag + "finish MoeOnly block");
		CHECK(primary->sync() == 0 && worker->sync() == 0, tag + "sync");
		CHECK(macrdna_metal_buf_destroy(shared) == 0, tag + "destroy shared");
		shared = nullptr;
		macrdna_metal_ctx_destroy(mctx);
		mctx = nullptr;
	}
	if (shared)
		(void)macrdna_metal_buf_destroy(shared);
	if (mctx)
		macrdna_metal_ctx_destroy(mctx);
	CHECK(st->active_allocs == 0, tag + "teardown");
}

/* Every WS-1C symbol is a required kernel: a missing one fails creation and unloads the module with nothing leaked. */
void mock_symbol_rollback(MockCtx &mc, void *mock)
{
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(function_name != nullptr, "mock_hip_function_name");
	if (!function_name)
		return;
	mc.reset_state();
	std::vector<std::string>
		names; /* read while the module is loaded: unloading forgets the lookups */
	{
		auto hip = create_hip_backend(mc.lib, mc.hsaco);
		CHECK(hip != nullptr, "baseline create");
		for (int i = 0; i < mc.get_state()->get_fn_calls; i++)
			names.emplace_back(function_name(i));
	}
	const int n_symbols = static_cast<int>(names.size());
	for (const char *k : kWs1cKernels) {
		int slot = -1;
		for (int i = 0; i < n_symbols; i++)
			if (names[static_cast<size_t>(i)] == k)
				slot = i;
		CHECK(slot >= 0, std::string("backend resolves ") + k);
		if (slot < 0)
			continue;
		mc.reset_state();
		mc.get_state()->fail_get_fn_index = slot;
		CHECK(create_hip_backend(mc.lib, mc.hsaco) == nullptr,
		      std::string("missing ") + k + " fails creation");
		CHECK(mc.get_state()->module_unload_count == 1 &&
		              mc.get_state()->active_allocs == 0,
		      std::string("missing ") + k + " unloads the module and leaks nothing");
	}
}

void run_mock(const std::string &lib, const std::vector<Family> &fams)
{
	::setenv("CINDER_NO_HIP_GRAPH", "1", 1);
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr, "dlopen mock HIP");
	if (!mock)
		return;
	MockCtx mc;
	mc.lib = lib;
	mc.get_state = reinterpret_cast<mock_hip_state *(*)()>(dlsym(mock, "mock_hip_get_state"));
	mc.reset_state = reinterpret_cast<void (*)()>(dlsym(mock, "mock_hip_reset_state"));
	CHECK(mc.get_state && mc.reset_state, "mock state accessors");
	if (!mc.get_state || !mc.reset_state)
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
	for (const Family &f : fams) {
		std::printf("--- mock %s ---\n", f.name);
		mock_family(mc, f);
		if (f.n_mamba > 0u)
			mock_bf16(mc, f);
		mock_layer_split(mc, f);
		if (f.latent_moe)
			mock_expert_split(mc, f);
	}
	mock_symbol_rollback(mc, mock);
}

/* -------------------------------------------------------------------------- */
/* 3. Live R9700 parity vs the FP32 CPU oracle                                */
/* -------------------------------------------------------------------------- */

std::unique_ptr<ComputeBackend> make_live_hip(const std::string &hsaco)
{
	const char *lib = std::getenv("CINDER_HIP_LIB");
	return create_hip_backend(lib ? lib : "", hsaco);
}

/* Prefill + token-by-token decode + 2-slot batched decode + snapshot restore; returns final logits of each path. */
bool eval_paths(ComputeBackend &b, const ModelConfig &cfg, const Family &f,
                RecurrentStateFormat live, std::vector<float> &prefill, std::vector<float> &decode,
                std::vector<float> &batched, std::vector<float> &restored)
{
	(void)f;
	GgufFile gguf;
	if (gguf.open(f.path.string()) != 0)
		return false;
	if (b.load_model(gguf, cfg, 0u, cfg.n_layers, true, true) != 0 ||
	    b.alloc_state_paged(pool_cfg(live)) != 0)
		return false;
	const std::vector<int32_t> toks = {2, 5, 9, 3, 12};
	const uint32_t n = static_cast<uint32_t>(toks.size());
	prefill.assign(cfg.vocab_size, 0.0f);
	BatchItem bi{0u, n - 1u};
	if (b.reserve_batch_kv_blocks(&bi, 1u) != 0 || b.embed_tokens(toks.data(), n) != 0 ||
	    b.run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n) != 0 ||
	    b.final_norm_and_lm_head(n, true, prefill.data()) != 0)
		return false;
	decode.assign(cfg.vocab_size, 0.0f);
	for (uint32_t i = 0u; i < n; i++) {
		BatchItem di{1u, i};
		if (b.reserve_batch_kv_blocks(&di, 1u) != 0 || b.embed_tokens(&toks[i], 1u) != 0 ||
		    b.run_layer_range_slot(0u, cfg.n_layers, 1u, i, 1u) != 0)
			return false;
		if (i + 1u == n && b.final_norm_and_lm_head(1u, true, decode.data()) != 0)
			return false;
	}
	/* batched decode: slot 0 and slot 1 each take one more token */
	int32_t nt[2] = {7, 7};
	BatchItem items[2] = {{0u, n}, {1u, n}};
	batched.assign(2u * cfg.vocab_size, 0.0f);
	if (b.reserve_batch_kv_blocks(items, 2u) != 0 || b.embed_tokens(nt, 2u) != 0 ||
	    b.run_layer_range_batched(0u, cfg.n_layers, items, 2u) != 0 ||
	    b.final_norm_and_lm_head(2u, false, batched.data()) != 0)
		return false;
	/* snapshot slot 0 (n + 1 tokens), restore into slot 2, decode the same next token there */
	StateSnapshot snap{};
	if (b.capture_state_snapshot_slot(0u, n + 1u, 0u, snap) != 0 ||
	    b.restore_state_snapshot_slot(2u, snap, n + 1u) != 0)
		return false;
	restored.assign(cfg.vocab_size, 0.0f);
	int32_t t2 = 9;
	BatchItem r2{2u, n + 1u};
	if (b.reserve_batch_kv_blocks(&r2, 1u) != 0 || b.embed_tokens(&t2, 1u) != 0 ||
	    b.run_layer_range_slot(0u, cfg.n_layers, 2u, n + 1u, 1u) != 0 ||
	    b.final_norm_and_lm_head(1u, true, restored.data()) != 0)
		return false;
	return b.sync() == 0;
}

void live_family(const std::string &hsaco, const Family &f)
{
	const std::string tag = std::string("live ") + f.name + ": ";
	GgufFile gguf;
	ModelConfig cfg;
	if (!open_family(f, gguf, cfg)) {
		CHECK(false, tag + "open + parse");
		return;
	}
	for (RecurrentStateFormat live : {RecurrentStateFormat::Fp32, RecurrentStateFormat::Bf16}) {
		const bool bf16 = (live == RecurrentStateFormat::Bf16);
		/* FP32 live state follows the oracle (chunked SSD is exact); BF16 live state rounds per chunk, not per token */
		const float tol = bf16 ? 5e-2f : 1e-2f;
		const std::string t = tag + (bf16 ? "bf16 " : "fp32 ");
		auto cpu = create_cpu_backend();
		auto hip = make_live_hip(hsaco);
		if (!cpu || !hip) {
			CHECK(false, t + "backends");
			return;
		}
		std::vector<float> cp, cd, cb, cr, hp, hd, hb, hr;
		CHECK(eval_paths(*cpu, cfg, f, live, cp, cd, cb, cr), t + "CPU oracle paths");
		CHECK(eval_paths(*hip, cfg, f, live, hp, hd, hb, hr), t + "HIP paths");
		CHECK(max_abs_diff(cp, hp) < tol, t + "prefill logits match the oracle");
		CHECK(max_abs_diff(cd, hd) < tol, t + "decode logits match the oracle");
		CHECK(max_abs_diff(cb, hb) < tol, t + "batched decode logits match the oracle");
		CHECK(max_abs_diff(cr, hr) < tol,
		      t + "snapshot-restored decode logits match the oracle");
		CHECK(max_abs_diff(hp, hd) < tol, t + "HIP prefill == HIP token-by-token decode");
	}
}

void run_live(const std::string &hsaco, const std::vector<Family> &fams)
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
	for (const Family &f : fams)
		live_family(hsaco, f);
}

} /* namespace */

int main(int argc, char **argv)
{
	const char *env_hsaco = std::getenv("CINDER_HSACO");
	const std::string hsaco = env_hsaco ? env_hsaco : "build/engine/r9700_ops.hsaco";

	TempDir tmp("models");
	std::vector<Family> fams;
	auto add = [&](const char *name, const char *file, uint32_t n_mamba, uint32_t n_sc,
	               bool relu2, bool scale, bool latent, uint32_t split,
	               bool (*write)(const fs::path &)) {
		Family f;
		f.name = name;
		f.path = tmp.path / file;
		f.n_mamba = n_mamba;
		f.n_shortconv = n_sc;
		f.relu2 = relu2;
		f.residual_scale = scale;
		f.latent_moe = latent;
		f.split_layer = split;
		CHECK(write(f.path), std::string("write ") + file);
		fams.push_back(std::move(f));
	};
	add("Nemotron-H", "nemotron_h.gguf", 1u, 0u, true, false, true, 2u,
	    [](const fs::path &p) { return write_nemotron(p); });
	add("LFM2", "lfm2.gguf", 0u, 2u, false, false, false, 2u,
	    [](const fs::path &p) { return write_lfm2(p, false); });
	add("LFM2-MoE", "lfm2moe.gguf", 0u, 2u, false, false, false, 2u,
	    [](const fs::path &p) { return write_lfm2(p, true); });
	add("Granite-Dense", "granite_dense.gguf", 1u, 0u, false, true, false, 1u,
	    [](const fs::path &p) { return write_granite(p, false); });
	add("Granite-MoE", "granite_moe.gguf", 1u, 0u, false, true, false, 1u,
	    [](const fs::path &p) { return write_granite(p, true); });
	add("Bamba", "bamba.gguf", 1u, 0u, false, false, false, 1u,
	    [](const fs::path &p) { return write_bamba(p); });

	test_hsaco_symbols(hsaco);
	if (argc > 1)
		run_mock(argv[1], fams);
	else
		run_live(hsaco, fams);

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_ws1c_hip: %d FAILED\n", g_failures);
		return 1;
	}
	std::printf("test_engine_ws1c_hip: ok (%d skipped section%s)\n", g_skips,
	            g_skips == 1 ? "" : "s");
	return 0;
}
