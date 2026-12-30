/*
 * Cinder: tests/test_engine_ws1c_server.cpp
 *
 * Offline CPU + ASan/UBSan HTTP integration tests for the Mamba-2 / ShortConv hybrid families:
 *   - Nemotron-H (M / * / E single-sublayer blocks, ReLU^2, noaux_tc, latent MoE)
 *   - LFM2-MoE (ShortConv + QK-norm GQA + sigmoid MoE with expert_bias)
 *   - Granite 4.0 Hybrid MoE (Mamba-2 + NoPE/RoPE + 4 multipliers + shared_mlp)
 *   - Bamba (Mamba-2 + partial-RoPE GQA)
 * Each family is served through the real CinderServer on an ephemeral loopback port and checked for
 * /v1/chat/completions + /v1/completions + SSE exact-text parity, PrefixCache hits, concurrent multi-slot
 * decode, recurrent state formats, and LayerSplit / ExpertSplit / PrefillDecode parity with SingleCpu.
 * It also checks the per-backend scratch VRAM estimate for Mamba-2, ShortConv and latent MoE.
 *
 * Run with `--metal` to additionally compare SingleMetal against SingleCpu through the server.
 */
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"
#include "server/server.h"

#include <arpa/inet.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace
{

int g_fails = 0;
bool g_metal = false;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s -- %s\n", __FILE__, __LINE__,       \
			             #cond, std::string(msg).c_str());                             \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

struct TempDir {
	fs::path path;
	TempDir()
	{
		path = fs::temp_directory_path() /
		       ("cinder_ws1c_srv_" + std::to_string(::getpid()));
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

/* ---- Tokenizer: byte-level GPT-2 vocab with every printable ASCII character as its own token ---- */
constexpr uint32_t kVocab = 128u;

void add_ascii_gguf_tokenizer(MiniGgufWriter &w)
{
	w.add_string("tokenizer.ggml.model", "gpt2");
	std::vector<std::string> toks;
	toks.push_back("<s>");
	toks.push_back("</s>");
	for (int c = 33; c <= 126; c++)
		toks.push_back(std::string(1, static_cast<char>(c)));
	toks.push_back("\xC4\xA0"); /* space */
	toks.push_back("\xC4\x8A"); /* newline */
	while (toks.size() < kVocab)
		toks.push_back("t" + std::to_string(toks.size()));
	w.add_string_array("tokenizer.ggml.tokens", toks);
	w.add_u32("tokenizer.ggml.bos_token_id", 0u);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);
}

/* Mamba-2 geometry shared by Nemotron-H / Granite / Bamba */
constexpr uint32_t M_HEADS = 4u;
constexpr uint32_t M_HD = 8u;
constexpr uint32_t M_INNER = M_HEADS * M_HD;
constexpr uint32_t M_GROUPS = 2u;
constexpr uint32_t M_DSTATE = 4u;
constexpr uint32_t M_CONV_K = 4u;
constexpr uint32_t M_CONV_DIM = M_INNER + 2u * M_GROUPS * M_DSTATE;
constexpr uint32_t M_IN_DIM = M_INNER + M_CONV_DIM + M_HEADS;
constexpr uint32_t D = 16u;
constexpr uint32_t H = 2u;
constexpr uint32_t KV = 1u;
constexpr uint32_t HD = 8u;
constexpr uint32_t D_LAT = 12u;

struct Mamba2W {
	std::vector<float> in, cw, cb, dtb, aneg, d, sn, out;
};

Mamba2W make_mamba2(uint32_t seed)
{
	Mamba2W m;
	m.in = det_weights(static_cast<size_t>(M_IN_DIM) * D, seed + 1u);
	m.cw = det_weights(static_cast<size_t>(M_CONV_DIM) * M_CONV_K, seed + 2u);
	m.cb = det_weights(M_CONV_DIM, seed + 3u, 0.05f);
	m.dtb = det_weights(M_HEADS, seed + 4u, 0.3f);
	const auto alog = det_weights(M_HEADS, seed + 5u, 0.4f);
	m.aneg.resize(M_HEADS);
	for (uint32_t i = 0u; i < M_HEADS; i++)
		m.aneg[i] = -std::exp(alog[i]);
	m.d = det_pos_weights(M_HEADS, seed + 6u, 0.5f, 1.5f);
	m.sn = det_pos_weights(M_INNER, seed + 7u);
	m.out = det_weights(static_cast<size_t>(D) * M_INNER, seed + 8u);
	return m;
}

void add_mamba2_tensors(MiniGgufWriter &w, const std::string &p, const Mamba2W &m)
{
	w.add_f32_tensor(p + "ssm_in.weight", {D, M_IN_DIM}, m.in);
	w.add_f32_tensor(p + "ssm_conv1d.weight", {M_CONV_K, M_CONV_DIM}, m.cw);
	w.add_f32_tensor(p + "ssm_conv1d.bias", {M_CONV_DIM}, m.cb);
	w.add_f32_tensor(p + "ssm_dt.bias", {M_HEADS}, m.dtb);
	w.add_f32_tensor(p + "ssm_a", {M_HEADS}, m.aneg);
	w.add_f32_tensor(p + "ssm_d", {M_HEADS}, m.d);
	w.add_f32_tensor(p + "ssm_norm.weight", {M_INNER}, m.sn);
	w.add_f32_tensor(p + "ssm_out.weight", {M_INNER, D}, m.out);
}

void add_gqa_tensors(MiniGgufWriter &w, const std::string &p, uint32_t seed, bool qk_norm)
{
	w.add_f32_tensor(p + "attn_q.weight", {D, H * HD},
	                 det_weights(static_cast<size_t>(H) * HD * D, seed + 1u));
	w.add_f32_tensor(p + "attn_k.weight", {D, KV * HD},
	                 det_weights(static_cast<size_t>(KV) * HD * D, seed + 2u));
	w.add_f32_tensor(p + "attn_v.weight", {D, KV * HD},
	                 det_weights(static_cast<size_t>(KV) * HD * D, seed + 3u));
	w.add_f32_tensor(p + "attn_output.weight", {H * HD, D},
	                 det_weights(static_cast<size_t>(D) * H * HD, seed + 4u));
	if (qk_norm) {
		w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, det_pos_weights(HD, seed + 5u));
		w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, det_pos_weights(HD, seed + 6u));
	}
}

/* Nemotron-H: M * - E with a latent ReLU^2 MoE (noaux_tc) and a shared ReLU^2 expert */
bool write_nemotron_h(const fs::path &path)
{
	const uint32_t D_FF = 24u, D_FF_EXP = 16u, D_FF_SH = 20u, N_EXP = 4u, TOP_K = 2u;
	const std::string a = "nemotron_h_moe";
	MiniGgufWriter w;
	w.add_string("general.architecture", a);
	w.add_u32(a + ".block_count", 4u);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".context_length", 512u);
	w.add_u32_array(a + ".attention.head_count", {0u, H, 0u, 0u});
	w.add_u32_array(a + ".attention.head_count_kv", {0u, KV, 0u, 0u});
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".attention.value_length", HD);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_u32_array(a + ".feed_forward_length", {0u, 0u, D_FF, 0u});
	w.add_u32(a + ".ssm.conv_kernel", M_CONV_K);
	w.add_u32(a + ".ssm.state_size", M_DSTATE);
	w.add_u32(a + ".ssm.group_count", M_GROUPS);
	w.add_u32(a + ".ssm.inner_size", M_INNER);
	w.add_u32(a + ".ssm.time_step_rank", M_HEADS);
	w.add_u32(a + ".expert_count", N_EXP);
	w.add_u32(a + ".expert_used_count", TOP_K);
	w.add_u32(a + ".expert_feed_forward_length", D_FF_EXP);
	w.add_u32(a + ".expert_shared_feed_forward_length", D_FF_SH);
	w.add_u32(a + ".moe_latent_size", D_LAT);
	w.add_bool(a + ".expert_weights_norm", true);
	w.add_f32(a + ".expert_weights_scale", 2.5f);
	add_ascii_gguf_tokenizer(w);

	w.add_f32_tensor("token_embd.weight", {D, kVocab},
	                 det_weights(static_cast<size_t>(kVocab) * D, 100u, 0.5f));
	w.add_f32_tensor("output_norm.weight", {D}, det_pos_weights(D, 101u));
	w.add_f32_tensor("output.weight", {D, kVocab},
	                 det_weights(static_cast<size_t>(kVocab) * D, 102u, 0.5f));

	w.add_f32_tensor("blk.0.attn_norm.weight", {D}, det_pos_weights(D, 110u));
	add_mamba2_tensors(w, "blk.0.", make_mamba2(110u));
	w.add_f32_tensor("blk.1.attn_norm.weight", {D}, det_pos_weights(D, 120u));
	add_gqa_tensors(w, "blk.1.", 120u, false);
	w.add_f32_tensor("blk.2.attn_norm.weight", {D}, det_pos_weights(D, 130u));
	w.add_f32_tensor("blk.2.ffn_up.weight", {D, D_FF},
	                 det_weights(static_cast<size_t>(D_FF) * D, 131u));
	w.add_f32_tensor("blk.2.ffn_down.weight", {D_FF, D},
	                 det_weights(static_cast<size_t>(D) * D_FF, 132u));
	w.add_f32_tensor("blk.3.attn_norm.weight", {D}, det_pos_weights(D, 140u));
	w.add_f32_tensor("blk.3.ffn_gate_inp.weight", {D, N_EXP},
	                 det_weights(static_cast<size_t>(N_EXP) * D, 141u));
	w.add_f32_tensor("blk.3.exp_probs_b.bias", {N_EXP}, det_weights(N_EXP, 142u, 0.2f));
	w.add_f32_tensor("blk.3.ffn_latent_down.weight", {D, D_LAT},
	                 det_weights(static_cast<size_t>(D_LAT) * D, 143u));
	w.add_f32_tensor("blk.3.ffn_latent_up.weight", {D_LAT, D},
	                 det_weights(static_cast<size_t>(D) * D_LAT, 144u));
	w.add_f32_tensor("blk.3.ffn_up_exps.weight", {D_LAT, D_FF_EXP, N_EXP},
	                 det_weights(static_cast<size_t>(N_EXP) * D_FF_EXP * D_LAT, 145u));
	w.add_f32_tensor("blk.3.ffn_down_exps.weight", {D_FF_EXP, D_LAT, N_EXP},
	                 det_weights(static_cast<size_t>(N_EXP) * D_LAT * D_FF_EXP, 146u));
	w.add_f32_tensor("blk.3.ffn_up_shexp.weight", {D, D_FF_SH},
	                 det_weights(static_cast<size_t>(D_FF_SH) * D, 147u));
	w.add_f32_tensor("blk.3.ffn_down_shexp.weight", {D_FF_SH, D},
	                 det_weights(static_cast<size_t>(D) * D_FF_SH, 148u));
	return w.write(path);
}

/* LFM2-MoE: ShortConv / QK-norm GQA alternating, 2 leading dense blocks then sigmoid MoE with expert_bias */
bool write_lfm2_moe(const fs::path &path)
{
	const uint32_t D_FF = 24u, D_FF_EXP = 16u, N_EXP = 4u, TOP_K = 2u, L_CACHE = 3u;
	const std::string a = "lfm2moe";
	MiniGgufWriter w;
	w.add_string("general.architecture", a);
	w.add_u32(a + ".block_count", 4u);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".context_length", 512u);
	w.add_u32_array(a + ".attention.head_count", {0u, H, 0u, H});
	w.add_u32_array(a + ".attention.head_count_kv", {0u, KV, 0u, KV});
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".attention.value_length", HD);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32(a + ".rope.freq_base", 1000000.0f);
	w.add_u32(a + ".shortconv.l_cache", L_CACHE);
	w.add_u32(a + ".feed_forward_length", D_FF);
	w.add_u32(a + ".leading_dense_block_count", 2u);
	w.add_u32(a + ".expert_count", N_EXP);
	w.add_u32(a + ".expert_used_count", TOP_K);
	w.add_u32(a + ".expert_feed_forward_length", D_FF_EXP);
	w.add_bool(a + ".expert_weights_norm", true);
	w.add_f32(a + ".expert_weights_scale", 1.0f);
	add_ascii_gguf_tokenizer(w);

	w.add_f32_tensor("token_embd.weight", {D, kVocab},
	                 det_weights(static_cast<size_t>(kVocab) * D, 200u, 0.5f));
	w.add_f32_tensor("token_embd_norm.weight", {D}, det_pos_weights(D, 201u));
	for (uint32_t l = 0u; l < 4u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const uint32_t s = 210u + l * 20u;
		w.add_f32_tensor(p + "attn_norm.weight", {D}, det_pos_weights(D, s));
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, det_pos_weights(D, s + 1u));
		if ((l & 1u) == 0u) {
			w.add_f32_tensor(p + "shortconv.in_proj.weight", {D, 3u * D},
			                 det_weights(3u * D * D, s + 2u));
			w.add_f32_tensor(p + "shortconv.conv.weight", {L_CACHE, D},
			                 det_weights(D * L_CACHE, s + 3u));
			w.add_f32_tensor(p + "shortconv.out_proj.weight", {D, D},
			                 det_weights(D * D, s + 4u));
		} else {
			add_gqa_tensors(w, p, s + 2u, true);
		}
		if (l < 2u) {
			w.add_f32_tensor(p + "ffn_gate.weight", {D, D_FF},
			                 det_weights(static_cast<size_t>(D_FF) * D, s + 10u));
			w.add_f32_tensor(p + "ffn_up.weight", {D, D_FF},
			                 det_weights(static_cast<size_t>(D_FF) * D, s + 11u));
			w.add_f32_tensor(p + "ffn_down.weight", {D_FF, D},
			                 det_weights(static_cast<size_t>(D) * D_FF, s + 12u));
		} else {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, N_EXP},
			                 det_weights(static_cast<size_t>(N_EXP) * D, s + 10u));
			w.add_f32_tensor(p + "exp_probs_b.bias", {N_EXP},
			                 det_weights(N_EXP, s + 11u, 0.25f));
			w.add_f32_tensor(
				p + "ffn_gate_exps.weight", {D, D_FF_EXP, N_EXP},
				det_weights(static_cast<size_t>(N_EXP) * D_FF_EXP * D, s + 12u));
			w.add_f32_tensor(
				p + "ffn_up_exps.weight", {D, D_FF_EXP, N_EXP},
				det_weights(static_cast<size_t>(N_EXP) * D_FF_EXP * D, s + 13u));
			w.add_f32_tensor(
				p + "ffn_down_exps.weight", {D_FF_EXP, D, N_EXP},
				det_weights(static_cast<size_t>(N_EXP) * D * D_FF_EXP, s + 14u));
		}
	}
	return w.write(path);
}

/* Granite 4.0 Hybrid MoE: Mamba-2 + NoPE attention, 4 multipliers (logit_scale is a divisor), shared_mlp */
bool write_granite_hybrid(const fs::path &path)
{
	const uint32_t D_SH = 20u, D_EXP = 12u, N_EXP = 4u, TOP_K = 2u;
	const std::string a = "granitehybrid";
	MiniGgufWriter w;
	w.add_string("general.architecture", a);
	w.add_u32(a + ".block_count", 2u);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".context_length", 512u);
	w.add_u32_array(a + ".attention.head_count", {0u, H});
	w.add_u32_array(a + ".attention.head_count_kv", {0u, KV});
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".attention.value_length", HD);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_bool(a + ".rope.scaling.finetuned", false); /* NoPE */
	w.add_f32(a + ".embedding_scale", 1.5f);
	w.add_f32(a + ".attention.scale", 0.25f);
	w.add_f32(a + ".residual_scale", 0.22f);
	w.add_f32(a + ".logit_scale", 8.0f);
	w.add_u32(a + ".ssm.conv_kernel", M_CONV_K);
	w.add_u32(a + ".ssm.state_size", M_DSTATE);
	w.add_u32(a + ".ssm.group_count", M_GROUPS);
	w.add_u32(a + ".ssm.inner_size", M_INNER);
	w.add_u32(a + ".ssm.time_step_rank", M_HEADS);
	w.add_u32(a + ".expert_count", N_EXP);
	w.add_u32(a + ".expert_used_count", TOP_K);
	w.add_u32(a + ".expert_feed_forward_length", D_EXP);
	w.add_u32(a + ".expert_shared_feed_forward_length", D_SH);
	add_ascii_gguf_tokenizer(w);

	w.add_f32_tensor("token_embd.weight", {D, kVocab},
	                 det_weights(static_cast<size_t>(kVocab) * D, 300u, 0.5f));
	w.add_f32_tensor("output_norm.weight", {D}, det_pos_weights(D, 301u));
	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const uint32_t s = 310u + l * 20u;
		w.add_f32_tensor(p + "attn_norm.weight", {D}, det_pos_weights(D, s));
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, det_pos_weights(D, s + 1u));
		if (l == 0u)
			add_mamba2_tensors(w, p, make_mamba2(s + 2u));
		else
			add_gqa_tensors(w, p, s + 2u, false);
		w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, N_EXP},
		                 det_weights(static_cast<size_t>(N_EXP) * D, s + 12u));
		w.add_f32_tensor(p + "ffn_gate_up_exps.weight", {D, 2u * D_EXP, N_EXP},
		                 det_weights(static_cast<size_t>(N_EXP) * 2u * D_EXP * D, s + 13u));
		w.add_f32_tensor(p + "ffn_down_exps.weight", {D_EXP, D, N_EXP},
		                 det_weights(static_cast<size_t>(N_EXP) * D * D_EXP, s + 14u));
		w.add_f32_tensor(p + "ffn_gate_up_shexp.weight", {D, 2u * D_SH},
		                 det_weights(static_cast<size_t>(2u) * D_SH * D, s + 15u));
		w.add_f32_tensor(p + "ffn_down_shexp.weight", {D_SH, D},
		                 det_weights(static_cast<size_t>(D) * D_SH, s + 16u));
	}
	return w.write(path);
}

/* Bamba: Mamba-2 + partial-RoPE (0.5) GQA + SwiGLU */
bool write_bamba(const fs::path &path)
{
	const uint32_t D_FF = 24u;
	const std::string a = "bamba";
	MiniGgufWriter w;
	w.add_string("general.architecture", a);
	w.add_u32(a + ".block_count", 2u);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".context_length", 512u);
	w.add_u32_array(a + ".attention.head_count", {0u, H});
	w.add_u32_array(a + ".attention.head_count_kv", {0u, KV});
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".attention.value_length", HD);
	w.add_u32(a + ".rope.dimension_count", HD / 2u);
	w.add_f32(a + ".rope.freq_base", 10000.0f);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_u32(a + ".feed_forward_length", D_FF);
	w.add_u32(a + ".ssm.conv_kernel", M_CONV_K);
	w.add_u32(a + ".ssm.state_size", M_DSTATE);
	w.add_u32(a + ".ssm.group_count", M_GROUPS);
	w.add_u32(a + ".ssm.inner_size", M_INNER);
	w.add_u32(a + ".ssm.time_step_rank", M_HEADS);
	add_ascii_gguf_tokenizer(w);

	w.add_f32_tensor("token_embd.weight", {D, kVocab},
	                 det_weights(static_cast<size_t>(kVocab) * D, 400u, 0.5f));
	w.add_f32_tensor("output_norm.weight", {D}, det_pos_weights(D, 401u));
	w.add_f32_tensor("output.weight", {D, kVocab},
	                 det_weights(static_cast<size_t>(kVocab) * D, 402u, 0.5f));
	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const uint32_t s = 410u + l * 20u;
		w.add_f32_tensor(p + "attn_norm.weight", {D}, det_pos_weights(D, s));
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, det_pos_weights(D, s + 1u));
		if (l == 0u)
			add_mamba2_tensors(w, p, make_mamba2(s + 2u));
		else
			add_gqa_tensors(w, p, s + 2u, false);
		w.add_f32_tensor(p + "ffn_gate.weight", {D, D_FF},
		                 det_weights(static_cast<size_t>(D_FF) * D, s + 12u));
		w.add_f32_tensor(p + "ffn_up.weight", {D, D_FF},
		                 det_weights(static_cast<size_t>(D_FF) * D, s + 13u));
		w.add_f32_tensor(p + "ffn_down.weight", {D_FF, D},
		                 det_weights(static_cast<size_t>(D) * D_FF, s + 14u));
	}
	return w.write(path);
}

/* ---- HTTP helpers ---- */
std::string http_request(uint16_t port, const std::string &method, const std::string &path,
                         const std::string &body = "")
{
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return "";
	sockaddr_in sa{};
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
		if (json_parse(body, j, &err) != 0 || !j.is_object())
			return r;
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
struct Variant {
	const char *name;
	ExecMode mode;
	bool moe_only; /* ExpertSplit requires an MoE model */
};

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
		s.engine.split_layer = 1u;
	if (mode == ExecMode::ExpertSplit)
		s.engine.expert_ratio = 0.5f;
	if (mode == ExecMode::PrefillDecode) {
		s.engine.pd_min_prompt_tokens = 1u;
		s.engine.wire_f32 = true;
	}
	if (mode == ExecMode::SingleMetal) {
		s.engine.first_gpu = GpuChoice::Metal;
	}
	return s;
}

const char *kPromptA = "hello world, how are you today?";
const char *kPromptB = "the quick brown fox jumps over";
const char *kPromptC = "mamba and short convolution";

struct Family {
	const char *name;
	bool (*write)(const fs::path &);
	bool is_moe;
	bool state_formats; /* exercise bf16 live / q8_0 cached */
};

void test_family(const Family &fam, const fs::path &dir)
{
	std::printf("--- %s ---\n", fam.name);
	const fs::path model = dir / (std::string(fam.name) + ".gguf");
	CHECK(fam.write(model), std::string(fam.name) + ": write model");

	auto recurrent_formats = [&](ServerOptions &so) {
		if (fam.state_formats) {
			so.engine.state_format = RecurrentStateFormat::Bf16;
			so.engine.cached_state_format_auto = false;
			so.engine.cached_state_format = RecurrentStateFormat::Q8_0;
		}
	};
	const char *prompts[3] = {kPromptA, kPromptB, kPromptC};
	std::string ref[3];

	/* Reference: SingleCpu with the PrefixCache disabled (every request prefills from scratch) */
	{
		ServerOptions so = make_server_options(model, ExecMode::SingleCpu);
		so.engine.prefix_cache_slots = 0u;
		recurrent_formats(so);
		CinderServer srv;
		std::string err;
		CHECK(srv.start(so, &err) == 0 && srv.wait_ready(30000u, &err) == 0,
		      std::string(fam.name) + ": start reference " + err);
		for (int i = 0; i < 3; i++) {
			const Reply r = post(srv.bound_port(), "/v1/chat/completions",
			                     chat_body(prompts[i], false), false, true);
			CHECK(r.ok && r.completion_tokens >= 1 && r.cached == 0 && !r.text.empty(),
			      std::string(fam.name) + ": reference chat ok");
			ref[i] = r.text;
		}
		srv.stop();
	}

	{
		ServerOptions so = make_server_options(model, ExecMode::SingleCpu);
		recurrent_formats(so);
		CinderServer srv;
		std::string err;
		CHECK(srv.start(so, &err) == 0 && srv.wait_ready(30000u, &err) == 0,
		      std::string(fam.name) + ": start " + err);
		const uint16_t port = srv.bound_port();

		if (fam.state_formats) {
			const std::string st = http_body(http_request(port, "GET", "/v1/status"));
			CHECK(st.find("\"state_format\":\"bf16\"") != std::string::npos &&
			              st.find("\"cached_state_format\":\"q8_0\"") !=
			                      std::string::npos,
			      std::string(fam.name) +
			              ": status reports bf16 live / q8_0 cached: " + st);
		}

		/* Cold chat, then a second user turn behind the same system prompt hits the PrefixCache */
		const Reply cold =
			post(port, "/v1/chat/completions", chat_body(kPromptA, false), false, true);
		CHECK(cold.ok && cold.cached == 0 && cold.text == ref[0],
		      std::string(fam.name) + ": cold chat == reference");
		const Reply warm =
			post(port, "/v1/chat/completions", chat_body(kPromptB, false), false, true);
		CHECK(warm.ok && warm.cached > 0,
		      std::string(fam.name) + ": same-system request hits PrefixCache (cached=" +
		              std::to_string(warm.cached) + ")");
		CHECK(warm.text == ref[1], std::string(fam.name) + ": PrefixCache hit output '" +
		                                   warm.text + "' == cold reference '" + ref[1] +
		                                   "'");

		/* SSE chat: exact text parity with the non-stream reference, also served from the PrefixCache */
		const Reply sse =
			post(port, "/v1/chat/completions", chat_body(kPromptC, true), true, true);
		CHECK(sse.ok, std::string(fam.name) + ": chat SSE ends with [DONE]");
		CHECK(sse.text == ref[2], std::string(fam.name) + ": chat SSE text '" + sse.text +
		                                  "' == non-stream '" + ref[2] + "'");
		CHECK(sse.cached > 0, std::string(fam.name) + ": SSE usage reports cached_tokens");

		/* /v1/completions non-stream + SSE parity */
		const Reply c1 = post(port, "/v1/completions", completion_body(kPromptB, false),
		                      false, false);
		const Reply c2 =
			post(port, "/v1/completions", completion_body(kPromptB, true), true, false);
		CHECK(c1.ok && c2.ok && c1.completion_tokens >= 1,
		      std::string(fam.name) + ": completions ok");
		CHECK(c1.text == c2.text,
		      std::string(fam.name) + ": completions SSE text == non-stream");

		/* Multi-slot: 3 clients over 2 slots, each must equal its solo greedy output */
		std::string got[3];
		std::vector<std::thread> ths;
		for (int i = 0; i < 3; i++) {
			ths.emplace_back([&, i]() {
				got[i] = post(port, "/v1/chat/completions",
				              chat_body(prompts[i], false), false, true)
				                 .text;
			});
		}
		for (auto &t : ths)
			t.join();
		CHECK(got[0] == ref[0] && got[1] == ref[1] && got[2] == ref[2],
		      std::string(fam.name) + ": concurrent multi-slot output == solo output");

		srv.stop();
	}

	/* Placement parity with SingleCpu through the server */
	std::vector<Variant> variants = {{"LayerSplit", ExecMode::LayerSplit, false},
	                                 {"ExpertSplit", ExecMode::ExpertSplit, true},
	                                 {"PrefillDecode", ExecMode::PrefillDecode, false}};
	if (g_metal)
		variants.push_back({"SingleMetal", ExecMode::SingleMetal, false});
	for (const Variant &v : variants) {
		if (v.moe_only && !fam.is_moe)
			continue;
		ServerOptions so = make_server_options(model, v.mode);
		CinderServer srv;
		std::string err;
		CHECK(srv.start(so, &err) == 0 && srv.wait_ready(30000u, &err) == 0,
		      std::string(fam.name) + " " + v.name + ": start " + err);
		const uint16_t port = srv.bound_port();
		const Reply a =
			post(port, "/v1/chat/completions", chat_body(kPromptA, false), false, true);
		const Reply s =
			post(port, "/v1/chat/completions", chat_body(kPromptA, true), true, true);
		CHECK(a.ok && a.text == ref[0], std::string(fam.name) + " " + v.name + ": text '" +
		                                        a.text + "' == SingleCpu '" + ref[0] + "'");
		CHECK(s.ok && s.text == ref[0],
		      std::string(fam.name) + " " + v.name + ": SSE text == SingleCpu");
		srv.stop();
	}
}

/* ---- Scratch VRAM estimate ---- */
void test_scratch_estimate(const fs::path &dir)
{
	std::printf("--- scratch estimate ---\n");
	auto load = [&](bool (*w)(const fs::path &), const char *n, ModelConfig &cfg) {
		const fs::path p = dir / (std::string(n) + "_scratch.gguf");
		std::unique_ptr<ModelStore> store;
		std::string err;
		const bool ok = w(p) && open_model_store(p.string(), store, &err) == 0 &&
		                store->parse_model_config(cfg, &err) == 0;
		CHECK(ok, std::string(n) + ": parse config " + err);
		return ok;
	};
	EngineOptions opts{};
	opts.prefill_chunk = 128u;
	const uint64_t cap = 128u;
	const uint32_t ctx = 256u;
	auto est = [&](const ModelConfig &c, bool experts_only, bool head = false,
	               uint32_t chunk = 128u) {
		EngineOptions o = opts;
		o.prefill_chunk = chunk;
		return estimate_scratch_vram_bytes(c, o, experts_only, head, ctx);
	};

	/* Latent MoE: exact bytes for both the primary and the experts-only secondary */
	ModelConfig nem;
	if (load(write_nemotron_h, "nemotron", nem)) {
		CHECK(nem.moe_latent_size == D_LAT, "nemotron: moe_latent_size parsed");
		ModelConfig flat = nem;
		flat.moe_latent_size = 0u;
		const uint64_t lat = 2ull * cap * D_LAT * sizeof(float);
		CHECK(est(nem, false) - est(flat, false) == lat, "latent scratch on primary");
		CHECK(est(nem, true) - est(flat, true) == lat,
		      "latent scratch on experts_only secondary");

		/* Mamba-2 hybrid scratch: primary only, exact in ssm_inner_dim (in_w and y_w each grow by 8) */
		ModelConfig wide = nem;
		wide.ssm_inner_dim += 8u;
		CHECK(est(wide, false) - est(nem, false) == cap * (8ull + 8ull) * sizeof(float),
		      "Mamba-2 hy_proj/hy_y scratch tracks ssm_inner_dim");
		CHECK(est(wide, true) == est(nem, true),
		      "experts_only secondary carries no Mamba-2 scratch");
		const uint64_t in_w = static_cast<uint64_t>(nem.ssm_inner_dim) + nem.ssm_qkv_dim +
		                      nem.ssm_val_heads;
		const uint64_t hy =
			cap * (in_w + nem.ssm_qkv_dim + nem.ssm_inner_dim) * sizeof(float);
		CHECK(est(nem, false) - est(nem, true) >= hy,
		      "primary scratch includes full Mamba-2 hy_* buffers");
		CHECK(est(nem, false, false, 256u) > est(nem, false),
		      "scratch grows with prefill_chunk");

		/* Non-gated ReLU^2 / latent MoE scratch is budgeted on Scalar matmul_path too */
		EngineOptions scalar_opts = opts;
		scalar_opts.matmul_path = MatmulPath::Scalar;
		ModelConfig gated_same = nem;
		gated_same.moe_latent_size = 0u;
		gated_same.moe_ffn_act = FfnActivation::SwiGlu;
		CHECK(estimate_scratch_vram_bytes(nem, scalar_opts, true, false, ctx) >
		              estimate_scratch_vram_bytes(gated_same, scalar_opts, true, false,
		                                          ctx) +
		                      lat,
		      "ReLU^2 / latent MoE per-expert scratch is budgeted on Scalar path");
	}

	/* ShortConv: in_w = 3d, conv_w = d, y_w = d; Mamba-2 dims must not leak in */
	ModelConfig lfm;
	if (load(write_lfm2_moe, "lfm2", lfm)) {
		CHECK(lfm.has_any_shortconv() && !lfm.has_any_mamba2(), "lfm2 is ShortConv-only");
		const uint64_t hy = cap * 5ull * lfm.d_model * sizeof(float);
		CHECK(est(lfm, false) - est(lfm, true) >= hy,
		      "primary scratch includes ShortConv hy_* buffers");
		ModelConfig m2 = lfm;
		m2.ssm_inner_dim += 8u;
		CHECK(est(m2, false) == est(lfm, false),
		      "ShortConv-only scratch is independent of Mamba-2 dims");
		CHECK(lfm.moe_latent_size == 0u, "lfm2: no latent MoE");
	}

	ModelConfig gr, ba;
	if (load(write_granite_hybrid, "granite", gr) && load(write_bamba, "bamba", ba)) {
		for (const ModelConfig *c : {&gr, &ba}) {
			ModelConfig wide = *c;
			wide.ssm_inner_dim += 8u;
			CHECK(est(wide, false) - est(*c, false) == cap * 16ull * sizeof(float),
			      "Granite/Bamba Mamba-2 scratch tracks ssm_inner_dim");
			CHECK(est(wide, true) == est(*c, true),
			      "Granite/Bamba experts_only carries no Mamba-2 scratch");
		}
	}
}

} /* namespace */

int main(int argc, char **argv)
{
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--metal") == 0)
			g_metal = true;
	}
	TempDir tmp;
	const Family families[] = {
		{"nemotron_h", write_nemotron_h, true, false},
		{"lfm2_moe", write_lfm2_moe, true, true},
		{"granite_hybrid", write_granite_hybrid, true, false},
		{"bamba", write_bamba, false, true},
	};
	for (const Family &f : families)
		test_family(f, tmp.path);
	test_scratch_estimate(tmp.path);

	if (g_fails > 0) {
		std::fprintf(stderr, "[FAIL] test_engine_ws1c_server: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_ws1c_server: Nemotron-H, LFM2-MoE, Granite 4.0 Hybrid and "
	            "Bamba "
	            "HTTP, SSE, PrefixCache, multi-slot, placement and scratch checks passed\n");
	return 0;
}
