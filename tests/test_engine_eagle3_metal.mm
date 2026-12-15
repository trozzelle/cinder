/*
 * Cinder: tests/test_engine_eagle3_metal.mm
 *
 * Metal 3.1 EAGLE-3 speculative drafter parity and robustness tests:
 *   - CPU <-> Metal exact token ID + < 5e-3 logit parity for:
 *       * Compressed d2t vocab (draft_vocab_size < vocab_size)
 *       * Uncompressed vocab (draft_vocab_size == vocab_size)
 *       * Own vs shared embed_tokens and lm_head (sidecar)
 *       * rope_neox = true and rope_neox = false
 *       * Single-layer (2*H input) and multi-layer (num_hidden_layers > 1) + attn_in_dim == H
 *       * Optional fc.bias, q/k/v/o biases, and q_norm/k_norm
 *       * Single-token & multi-token commit_eagle3_taps (including chunked >128)
 *       * K = 1, 4, 8 autoregressive chain steps & deterministic repeat
 *   - State lifecycle & error handling:
 *       * rollback_eagle3_kv (valid rewind, -ERANGE forward, rewind to 0 clearing seed)
 *       * reset_eagle3_state, set_hidden_tap_layers validation
 *       * Plain trunk & MhcVariant::Qwen4Exp trunk tap capture (-ENOTSUP for final mHC layer)
 *       * Non-finite logit rejection (-ERANGE) preserving committed KV & seed state
 *       * Strong error safety on failed drafter reload & clear_weights() cleanup
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend.h"
#include "eagle3_model.h"
#include "ggml_dequant.h"
#include "mini_gguf.h"
#include "model_store.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

struct TempDir {
	std::string path;
	explicit TempDir(const char *tag)
	{
		path = "/tmp/cinder_test_eagle3_metal_" + std::string(tag) + "_" +
		       std::to_string(static_cast<long>(getpid()));
		std::filesystem::remove_all(path);
		std::filesystem::create_directories(path);
	}
	~TempDir()
	{
		std::error_code ec;
		std::filesystem::remove_all(path, ec);
	}
};

struct TempFile {
	std::string path;
	explicit TempFile(std::string p) : path(std::move(p)) {}
	~TempFile()
	{
		if (!path.empty()) {
			std::error_code ec;
			std::filesystem::remove(path, ec);
		}
	}
};

void write_text_file(const std::string &path, const std::string &body)
{
	std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
	ofs.write(body.data(), static_cast<std::streamsize>(body.size()));
}

struct TensorSpec {
	std::string name;
	std::string dtype; /* "F32", "BF16", "I64", "BOOL" */
	std::vector<uint64_t> shape;
	std::vector<float> fvals;
	std::vector<int64_t> ivals;
	std::vector<uint8_t> bvals;
};

void write_safetensors_file(const std::string &path, const std::vector<TensorSpec> &tensors)
{
	std::vector<uint8_t> payload;
	JsonValue hdr = JsonValue::make_object();

	for (const TensorSpec &t : tensors) {
		const size_t offset_start = payload.size();
		if (t.dtype == "F32") {
			const size_t nb = t.fvals.size() * 4u;
			payload.resize(offset_start + nb);
			if (nb > 0u)
				std::memcpy(payload.data() + offset_start, t.fvals.data(), nb);
		} else if (t.dtype == "BF16") {
			const size_t nb = t.fvals.size() * 2u;
			payload.resize(offset_start + nb);
			for (size_t i = 0u; i < t.fvals.size(); i++)
				write_u16_le(payload.data() + offset_start + i * 2u,
				             f32_to_bf16(t.fvals[i]));
		} else if (t.dtype == "I64") {
			const size_t nb = t.ivals.size() * sizeof(int64_t);
			payload.resize(offset_start + nb);
			if (nb > 0u)
				std::memcpy(payload.data() + offset_start, t.ivals.data(), nb);
		} else if (t.dtype == "BOOL") {
			const size_t nb = t.bvals.size();
			payload.resize(offset_start + nb);
			if (nb > 0u)
				std::memcpy(payload.data() + offset_start, t.bvals.data(), nb);
		}
		const size_t offset_end = payload.size();

		JsonValue entry = JsonValue::make_object();
		entry["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		entry["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(offset_start));
		offs.push_back(static_cast<int64_t>(offset_end));
		entry["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(entry);
	}

	std::string hdr_str = json_stringify(hdr);
	while ((hdr_str.size() % 8u) != 0u)
		hdr_str.push_back(' ');

	const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
	std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
	ofs.write(reinterpret_cast<const char *>(&hdr_len), sizeof(hdr_len));
	ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	if (!payload.empty())
		ofs.write(reinterpret_cast<const char *>(payload.data()),
		          static_cast<std::streamsize>(payload.size()));
}

/* Quantize synthetic checkpoint weights to F16-representable values so CPU (F32) and
 * Metal (F16 weight storage) compare kernel/dataflow parity without F32->F16 weight drift. */
std::vector<float> make_det_weights(size_t n, uint32_t seed, float scale)
{
	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> out(n);
	for (size_t i = 0u; i < n; i++)
		out[i] = f16_to_f32(f32_to_f16(dist(rng)));
	return out;
}

struct SyntheticE3Config {
	uint32_t hidden = 32u;
	uint32_t intermediate = 64u;
	uint32_t n_layers = 1u;
	uint32_t n_heads = 2u;
	uint32_t n_kv_heads = 1u;
	uint32_t head_dim = 16u;
	uint32_t vocab = 48u;
	uint32_t draft_vocab = 16u;
	uint32_t target_hidden = 32u;
	uint32_t max_pos = 512u;
	std::string layer_ids = "[0, 1]";
	uint32_t n_taps = 2u;
	bool rope_neox = true;
	bool include_embed = true;
	bool include_head = true;
	bool attn_in_1h = false; /* layer 0 takes H instead of 2*H when true */
	bool with_fc_bias = false;
	bool with_qkv_bias = false;
	bool with_qk_norm = false;
	bool omit_hidden_norm = false;
	std::function<void(std::vector<TensorSpec> &)> mutate;
};

void build_synthetic_eagle3_dir(const std::string &dir, const SyntheticE3Config &c)
{
	const uint32_t H = c.hidden;
	const uint32_t I = c.intermediate;
	const uint32_t V = c.vocab;
	const uint32_t DV = c.draft_vocab;
	const uint32_t L = c.n_layers;
	const uint32_t q_dim = c.n_heads * c.head_dim;
	const uint32_t kv_dim = c.n_kv_heads * c.head_dim;

	std::string cfg = "{\n"
	                  "  \"architectures\": [\"LlamaForCausalLMEagle3\"],\n"
	                  "  \"hidden_size\": " +
	                  std::to_string(H) +
	                  ",\n"
	                  "  \"intermediate_size\": " +
	                  std::to_string(I) +
	                  ",\n"
	                  "  \"num_hidden_layers\": " +
	                  std::to_string(L) +
	                  ",\n"
	                  "  \"num_attention_heads\": " +
	                  std::to_string(c.n_heads) +
	                  ",\n"
	                  "  \"num_key_value_heads\": " +
	                  std::to_string(c.n_kv_heads) +
	                  ",\n"
	                  "  \"head_dim\": " +
	                  std::to_string(c.head_dim) +
	                  ",\n"
	                  "  \"max_position_embeddings\": " +
	                  std::to_string(c.max_pos) +
	                  ",\n"
	                  "  \"rms_norm_eps\": 1e-6,\n"
	                  "  \"rope_theta\": 10000.0,\n"
	                  "  \"rope_neox\": " +
	                  std::string(c.rope_neox ? "true" : "false") +
	                  ",\n"
	                  "  \"vocab_size\": " +
	                  std::to_string(V) +
	                  ",\n"
	                  "  \"draft_vocab_size\": " +
	                  std::to_string(DV) +
	                  ",\n"
	                  "  \"eagle_config\": {\n"
	                  "    \"aux_hidden_state_layer_ids\": " +
	                  c.layer_ids +
	                  ",\n"
	                  "    \"target_hidden_size\": " +
	                  std::to_string(c.target_hidden) +
	                  "\n"
	                  "  }\n"
	                  "}\n";
	write_text_file(dir + "/config.json", cfg);

	std::vector<TensorSpec> ts;
	ts.push_back(
		{"fc.weight",
	         "F32",
	         {H, c.n_taps * c.target_hidden},
	         make_det_weights(static_cast<size_t>(H) * c.n_taps * c.target_hidden, 11u, 0.15f),
	         {},
	         {}});
	if (c.with_fc_bias)
		ts.push_back({"fc.bias", "F32", {H}, make_det_weights(H, 14u, 0.05f), {}, {}});
	ts.push_back({"norm.weight", "F32", {H}, std::vector<float>(H, 1.0f), {}, {}});

	if (c.include_embed) {
		ts.push_back({"embed_tokens.weight",
		              "F32",
		              {V, H},
		              make_det_weights(static_cast<size_t>(V) * H, 12u, 0.25f),
		              {},
		              {}});
	}
	if (c.include_head) {
		ts.push_back({"lm_head.weight",
		              "F32",
		              {DV, H},
		              make_det_weights(static_cast<size_t>(DV) * H, 13u, 0.25f),
		              {},
		              {}});
	}
	if (DV < V) {
		std::vector<int64_t> d2t(DV);
		std::vector<uint8_t> t2d(V, 0u);
		for (uint32_t i = 0u; i < DV; i++) {
			const uint32_t tid = (2u * i + 1u) % V;
			d2t[i] = static_cast<int64_t>(tid) - static_cast<int64_t>(i);
			t2d[tid] = 1u;
		}
		ts.push_back({"d2t", "I64", {DV}, {}, std::move(d2t), {}});
		ts.push_back({"t2d", "BOOL", {V}, {}, {}, std::move(t2d)});
	}

	for (uint32_t l = 0u; l < L; l++) {
		const std::string pfx =
			(L == 1u) ? "midlayer." : ("layers." + std::to_string(l) + ".");
		const uint32_t sd = 100u * (l + 1u);
		const uint32_t in_dim = (l == 0u && !c.attn_in_1h) ? (2u * H) : H;
		ts.push_back({pfx + "input_layernorm.weight",
		              "F32",
		              {H},
		              std::vector<float>(H, 1.0f),
		              {},
		              {}});
		if (l == 0u && !c.omit_hidden_norm)
			ts.push_back({pfx + "hidden_norm.weight",
			              "F32",
			              {H},
			              std::vector<float>(H, 1.0f),
			              {},
			              {}});
		ts.push_back({pfx + "post_attention_layernorm.weight",
		              "F32",
		              {H},
		              std::vector<float>(H, 1.0f),
		              {},
		              {}});
		ts.push_back({pfx + "self_attn.q_proj.weight",
		              "F32",
		              {q_dim, in_dim},
		              make_det_weights(static_cast<size_t>(q_dim) * in_dim, sd + 1u, 0.15f),
		              {},
		              {}});
		ts.push_back(
			{pfx + "self_attn.k_proj.weight",
		         "F32",
		         {kv_dim, in_dim},
		         make_det_weights(static_cast<size_t>(kv_dim) * in_dim, sd + 2u, 0.15f),
		         {},
		         {}});
		ts.push_back(
			{pfx + "self_attn.v_proj.weight",
		         "F32",
		         {kv_dim, in_dim},
		         make_det_weights(static_cast<size_t>(kv_dim) * in_dim, sd + 3u, 0.15f),
		         {},
		         {}});
		ts.push_back({pfx + "self_attn.o_proj.weight",
		              "F32",
		              {H, q_dim},
		              make_det_weights(static_cast<size_t>(H) * q_dim, sd + 4u, 0.15f),
		              {},
		              {}});
		if (c.with_qkv_bias) {
			ts.push_back({pfx + "self_attn.q_proj.bias",
			              "F32",
			              {q_dim},
			              make_det_weights(q_dim, sd + 20u, 0.05f),
			              {},
			              {}});
			ts.push_back({pfx + "self_attn.k_proj.bias",
			              "F32",
			              {kv_dim},
			              make_det_weights(kv_dim, sd + 21u, 0.05f),
			              {},
			              {}});
			ts.push_back({pfx + "self_attn.v_proj.bias",
			              "F32",
			              {kv_dim},
			              make_det_weights(kv_dim, sd + 22u, 0.05f),
			              {},
			              {}});
			ts.push_back({pfx + "self_attn.o_proj.bias",
			              "F32",
			              {H},
			              make_det_weights(H, sd + 23u, 0.05f),
			              {},
			              {}});
		}
		if (c.with_qk_norm) {
			ts.push_back({pfx + "self_attn.q_norm.weight",
			              "F32",
			              {c.head_dim},
			              make_det_weights(c.head_dim, sd + 24u, 0.5f),
			              {},
			              {}});
			ts.push_back({pfx + "self_attn.k_norm.weight",
			              "F32",
			              {c.head_dim},
			              make_det_weights(c.head_dim, sd + 25u, 0.5f),
			              {},
			              {}});
		}
		ts.push_back({pfx + "mlp.gate_proj.weight",
		              "F32",
		              {I, H},
		              make_det_weights(static_cast<size_t>(I) * H, sd + 6u, 0.15f),
		              {},
		              {}});
		ts.push_back({pfx + "mlp.up_proj.weight",
		              "F32",
		              {I, H},
		              make_det_weights(static_cast<size_t>(I) * H, sd + 7u, 0.15f),
		              {},
		              {}});
		ts.push_back({pfx + "mlp.down_proj.weight",
		              "F32",
		              {H, I},
		              make_det_weights(static_cast<size_t>(H) * I, sd + 8u, 0.15f),
		              {},
		              {}});
	}

	if (c.mutate)
		c.mutate(ts);
	write_safetensors_file(dir + "/model.safetensors", ts);
}

std::string write_qwen3_target(uint32_t seed, uint32_t V, uint32_t D, uint32_t ctx_len,
                               const char *tag)
{
	using cinder::test_synth::MiniGgufWriter;
	using cinder::test_synth::nvec;
	using cinder::test_synth::rvec;
	std::mt19937 rng(seed);
	constexpr uint32_t NH = 2u, NKV = 1u, n_layers = 2u;
	const uint32_t HD = D / NH;
	const uint32_t I = D * 2u;

	MiniGgufWriter w;
	w.add_str("general.architecture", "qwen3");
	w.add_str("tokenizer.ggml.model", "gpt2");
	std::vector<std::string> vocab(V);
	for (uint32_t i = 0u; i < V; i++)
		vocab[i] = "t" + std::to_string(i);
	vocab[1] = "<|im_end|>";
	w.add_str_arr("tokenizer.ggml.tokens", vocab);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);
	w.add_u32("qwen3.vocab_size", V);
	w.add_u32("qwen3.context_length", ctx_len);
	w.add_u32("qwen3.embedding_length", D);
	w.add_u32("qwen3.block_count", n_layers);
	w.add_u32("qwen3.feed_forward_length", I);
	w.add_u32("qwen3.attention.head_count", NH);
	w.add_u32("qwen3.attention.head_count_kv", NKV);
	w.add_u32("qwen3.attention.key_length", HD);
	w.add_u32("qwen3.attention.value_length", HD);
	w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen3.rope.freq_base", 10000.0f);
	w.add_u32("qwen3.rope.dimension_count", HD);

	w.add_f32_tensor("token_embd.weight", {D, V}, rvec(rng, V * D, 0.25f));
	w.add_f32_tensor("output_norm.weight", {D}, nvec(rng, D));
	w.add_f32_tensor("output.weight", {D, V}, rvec(rng, V * D, 0.2f));
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, nvec(rng, D));
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, nvec(rng, D));
		w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, nvec(rng, HD));
		w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, nvec(rng, HD));
		w.add_f32_tensor(p + "attn_q.weight", {D, NH * HD}, rvec(rng, D * NH * HD, 0.05f));
		w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD},
		                 rvec(rng, D * NKV * HD, 0.05f));
		w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD},
		                 rvec(rng, D * NKV * HD, 0.05f));
		w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D},
		                 rvec(rng, NH * HD * D, 0.05f));
		w.add_f32_tensor(p + "ffn_gate.weight", {D, I}, rvec(rng, D * I, 0.05f));
		w.add_f32_tensor(p + "ffn_up.weight", {D, I}, rvec(rng, D * I, 0.05f));
		w.add_f32_tensor(p + "ffn_down.weight", {I, D}, rvec(rng, I * D, 0.05f));
	}

	const std::string path = std::string("/tmp/cinder_") + tag + "_" + std::to_string(seed) +
	                         "_" + std::to_string(getpid()) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

std::string write_cycle_mhc_model(uint32_t seed, uint32_t cycle_len, uint32_t hc, float layer_scale,
                                  const char *tag)
{
	using cinder::test_synth::MiniGgufWriter;
	using cinder::test_synth::nvec;
	using cinder::test_synth::rvec;
	std::mt19937 rng(seed);
	constexpr uint32_t V = 48u, D = 32u, NH = 2u, NKV = 1u, HD = 16u, NE = 4u, TOPK = 2u,
			   DFF_E = 16u, DFF_S = 16u;
	constexpr uint32_t LR = 16u, n_layers = 3u;
	const uint32_t hc_dim = D * hc;
	const float shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
	if (cycle_len < 2u || cycle_len > D)
		std::abort();
	auto lw = [&](size_t n, float rel = 1.0f) {
		return layer_scale > 0.0f ? rvec(rng, n, layer_scale * rel)
		                          : std::vector<float>(n, 0.0f);
	};

	MiniGgufWriter w;
	w.add_str("general.architecture", "qwen4exp");
	w.add_str("tokenizer.ggml.model", "gpt2");
	std::vector<std::string> vocab(V);
	for (uint32_t i = 0u; i < V; i++)
		vocab[i] = "t" + std::to_string(i);
	vocab[1] = "<|im_end|>";
	w.add_str_arr("tokenizer.ggml.tokens", vocab);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);
	w.add_u32("qwen4exp.context_length", 64u);
	w.add_u32("qwen4exp.embedding_length", D);
	w.add_u32("qwen4exp.block_count", n_layers);
	w.add_u32("qwen4exp.attention.head_count", NH);
	w.add_u32("qwen4exp.attention.head_count_kv", NKV);
	w.add_u32("qwen4exp.attention.key_length", HD);
	w.add_u32("qwen4exp.rope.dimension_count", HD / 2u);
	w.add_u32("qwen4exp.full_attention_interval", 1u);
	w.add_u32("qwen4exp.hyper_connection.count", hc);
	w.add_u32("qwen4exp.hyper_connection.low_rank", LR);
	w.add_u32("qwen4exp.expert_count", NE);
	w.add_u32("qwen4exp.expert_used_count", TOPK);
	w.add_u32("qwen4exp.expert_feed_forward_length", DFF_E);
	w.add_u32("qwen4exp.expert_shared_feed_forward_length", DFF_S);
	w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen4exp.rope.freq_base", 10000.0f);

	std::vector<float> emb = rvec(rng, V * D, 0.05f);
	std::vector<float> out = rvec(rng, V * D, 0.05f);
	for (uint32_t t = 0u; t < V; t++) {
		const uint32_t c = (t >= 5u && t < 5u + cycle_len) ? (t - 5u) : 0u;
		emb[t * D + c] = 2.0f;
	}
	for (uint32_t k = 0u; k < cycle_len; k++)
		out[(5u + (k + 1u) % cycle_len) * D + k] = 6.0f;

	w.add_f32_tensor("token_embd.weight", {D, V}, emb);
	w.add_f32_tensor("output_hc_norm.weight", {hc_dim}, nvec(rng, hc_dim));
	w.add_f32_tensor("output_hc_down.weight", {hc_dim, LR}, rvec(rng, hc_dim * LR, shc));
	w.add_f32_tensor("output_hc_up.weight", {LR, hc_dim}, rvec(rng, LR * hc_dim, 0.15f));
	w.add_f32_tensor("output.weight", {D, V}, out);
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		for (const char *site : {"hc_attn", "hc_ffn"}) {
			const std::string h = p + site;
			w.add_f32_tensor(h + "_norm.weight", {hc_dim}, nvec(rng, hc_dim));
			w.add_f32_tensor(h + "_down.weight", {hc_dim, LR},
			                 rvec(rng, hc_dim * LR, shc));
			w.add_f32_tensor(h + "_up.weight", {LR, hc_dim},
			                 rvec(rng, LR * hc_dim, 0.15f));
			w.add_f32_tensor(h + "_inject.weight", {hc_dim, hc},
			                 rvec(rng, hc_dim * hc, shc));
		}
		w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, nvec(rng, HD));
		w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, nvec(rng, HD));
		w.add_f32_tensor(p + "attn_q.weight", {D, 2u * NH * HD}, lw(D * 2u * NH * HD));
		w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, lw(D * NKV * HD));
		w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, lw(D * NKV * HD));
		w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D}, lw(NH * HD * D));
		w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, NE}, rvec(rng, D * NE, 0.25f));
		w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, lw(D * DFF_E * NE));
		w.add_f32_tensor(p + "ffn_up_exps.weight", {D, DFF_E, NE}, lw(D * DFF_E * NE));
		w.add_f32_tensor(p + "ffn_down_exps.weight", {DFF_E, D, NE}, lw(DFF_E * D * NE));
		w.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {D}, rvec(rng, D, 0.2f));
		w.add_f32_tensor(p + "ffn_gate_shexp.weight", {D, DFF_S}, lw(D * DFF_S));
		w.add_f32_tensor(p + "ffn_up_shexp.weight", {D, DFF_S}, lw(D * DFF_S));
		w.add_f32_tensor(p + "ffn_down_shexp.weight", {DFF_S, D}, lw(DFF_S * D));
	}

	const std::string path = std::string("/tmp/cinder_") + tag + "_" + std::to_string(seed) +
	                         "_" + std::to_string(getpid()) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

struct BackendBundle {
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::unique_ptr<ComputeBackend> be;
};

bool open_target(const std::string &gguf_path, bool use_metal, uint32_t ctx_len, BackendBundle &out,
                 std::string &err)
{
	if (open_model_store(gguf_path, out.store, &err) != 0 || !out.store)
		return false;
	if (out.store->parse_model_config(out.cfg, &err) != 0)
		return false;
	out.be = use_metal ? create_metal_backend(nullptr) : create_cpu_backend();
	if (!out.be) {
		err = "create backend failed";
		return false;
	}
	if (out.be->load_model(*out.store, out.cfg, 0u, out.cfg.n_layers, true, true) != 0) {
		err = "load_model failed";
		return false;
	}
	if (out.be->alloc_state(ctx_len) != 0) {
		err = "alloc_state failed";
		return false;
	}
	return true;
}

float max_abs_diff_finite(const std::vector<float> &a, const std::vector<float> &b,
                          bool &mask_match)
{
	mask_match = false;
	if (a.size() != b.size())
		return std::numeric_limits<float>::infinity();
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++) {
		const bool fa = std::isfinite(a[i]);
		const bool fb = std::isfinite(b[i]);
		if (fa != fb)
			return std::numeric_limits<float>::infinity();
		if (fa) {
			m = std::max(m, std::fabs(a[i] - b[i]));
		} else {
			if (std::signbit(a[i]) != std::signbit(b[i]) || !std::isinf(a[i]) ||
			    !std::isinf(b[i]))
				return std::numeric_limits<float>::infinity();
		}
	}
	mask_match = true;
	return m;
}

int fwd_target(BackendBundle &b, uint32_t pos, const std::vector<int32_t> &toks)
{
	int rc = b.be->embed_tokens(toks.data(), static_cast<uint32_t>(toks.size()));
	if (rc == 0) {
		rc = b.be->run_layer_range_slot(0u, b.cfg.n_layers, 0u, pos,
		                                static_cast<uint32_t>(toks.size()));
	}
	if (rc == 0)
		rc = b.be->sync();
	return rc;
}

void test_cpu_metal_parity_variants()
{
	TempFile gguf(write_qwen3_target(901u, 48u, 32u, 256u, "e3_metal_plain"));

	struct Case {
		const char *name;
		uint32_t draft_vocab;
		bool include_embed;
		bool include_head;
		bool rope_neox;
		uint32_t n_layers;
		bool attn_in_1h;
		bool with_extras;
	};
	const Case cases[] = {
		{"compressed_own_neox", 16u, true, true, true, 1u, false, false},
		{"uncompressed_own_neox", 48u, true, true, true, 1u, false, false},
		{"sidecar_shared_tables", 48u, false, false, true, 1u, false, false},
		{"classic_interleaved_rope", 16u, true, true, false, 1u, false, false},
		{"multilayer_1h_extras", 16u, true, true, true, 2u, true, true},
	};

	for (const Case &tc : cases) {
		TempDir ckpt(tc.name);
		SyntheticE3Config sc;
		sc.draft_vocab = tc.draft_vocab;
		sc.include_embed = tc.include_embed;
		sc.include_head = tc.include_head;
		sc.rope_neox = tc.rope_neox;
		sc.n_layers = tc.n_layers;
		sc.attn_in_1h = tc.attn_in_1h;
		sc.with_fc_bias = tc.with_extras;
		sc.with_qkv_bias = tc.with_extras;
		sc.with_qk_norm = tc.with_extras;
		sc.omit_hidden_norm = tc.with_extras;
		build_synthetic_eagle3_dir(ckpt.path, sc);

		BackendBundle cpu, mtl;
		std::string err;
		CHECK(open_target(gguf.path, false, 256u, cpu, err),
		      (std::string(tc.name) + " cpu target: " + err).c_str());
		CHECK(open_target(gguf.path, true, 256u, mtl, err),
		      (std::string(tc.name) + " metal target: " + err).c_str());
		CHECK(!mtl.be->has_eagle3_drafter(), "has_eagle3_drafter false before load");
		CHECK(cpu.be->load_eagle3_drafter(ckpt.path, &err) == 0,
		      (std::string(tc.name) + " cpu load e3: " + err).c_str());
		CHECK(mtl.be->load_eagle3_drafter(ckpt.path, &err) == 0,
		      (std::string(tc.name) + " metal load e3: " + err).c_str());
		CHECK(mtl.be->has_eagle3_drafter(), "has_eagle3_drafter true after load");

		/* Single-token commit at pos 0, then multi-token commit, then incremental single-token commit */
		const std::vector<int32_t> p0 = {5};
		const std::vector<int32_t> p1 = {6, 7, 8, 9};
		const std::vector<int32_t> p2 = {10};
		CHECK(fwd_target(cpu, 0u, p0) == 0 &&
		              cpu.be->commit_eagle3_taps(p0.data(), 1u) == 0,
		      "cpu single-token commit at pos 0");
		CHECK(fwd_target(mtl, 0u, p0) == 0 &&
		              mtl.be->commit_eagle3_taps(p0.data(), 1u) == 0,
		      "metal single-token commit at pos 0");

		CHECK(fwd_target(cpu, 1u, p1) == 0 &&
		              cpu.be->commit_eagle3_taps(p1.data(), 3u) == 0,
		      "cpu partial multi-token commit");
		CHECK(fwd_target(mtl, 1u, p1) == 0 &&
		              mtl.be->commit_eagle3_taps(p1.data(), 3u) == 0,
		      "metal partial multi-token commit");

		CHECK(fwd_target(cpu, 4u, p2) == 0 &&
		              cpu.be->commit_eagle3_taps(p2.data(), 1u) == 0,
		      "cpu incremental 1-token commit");
		CHECK(fwd_target(mtl, 4u, p2) == 0 &&
		              mtl.be->commit_eagle3_taps(p2.data(), 1u) == 0,
		      "metal incremental 1-token commit");

		/* Draft chains of K = 1, 4, 8 */
		for (uint32_t K : {1u, 4u, 8u}) {
			std::vector<int32_t> c_tok, m_tok, m_tok2;
			std::vector<float> c_lg, m_lg;
			CHECK(cpu.be->run_eagle3_draft_chain(14, 5u, K, c_tok, &c_lg, &err) == 0,
			      (std::string(tc.name) + " cpu draft: " + err).c_str());
			CHECK(mtl.be->run_eagle3_draft_chain(14, 5u, K, m_tok, &m_lg, &err) == 0,
			      (std::string(tc.name) + " metal draft: " + err).c_str());
			CHECK(m_tok == c_tok,
			      (std::string(tc.name) + ": tokens match CPU").c_str());
			bool mask_ok = false;
			const float diff = max_abs_diff_finite(m_lg, c_lg, mask_ok);
			CHECK(mask_ok && diff < 5e-3f,
			      (std::string(tc.name) + ": logit max diff < 5e-3").c_str());

			/* Repeat without logits to confirm temporary draft KV rewind & determinism */
			CHECK(mtl.be->run_eagle3_draft_chain(14, 5u, K, m_tok2, nullptr, &err) == 0,
			      "metal draft repeat");
			CHECK(m_tok2 == m_tok, "metal draft deterministic on repeat");
		}
	}
}

void test_chunked_commit_and_state_lifecycle()
{
	TempFile gguf(write_qwen3_target(902u, 48u, 32u, 256u, "e3_metal_chunk"));
	TempDir ckpt("chunk_lifecycle");
	SyntheticE3Config sc;
	sc.draft_vocab = 16u;
	build_synthetic_eagle3_dir(ckpt.path, sc);

	BackendBundle cpu, mtl;
	std::string err;
	CHECK(open_target(gguf.path, false, 256u, cpu, err), ("cpu: " + err).c_str());
	CHECK(open_target(gguf.path, true, 256u, mtl, err), ("metal: " + err).c_str());
	CHECK(cpu.be->load_eagle3_drafter(ckpt.path, &err) == 0, "cpu load");
	CHECK(mtl.be->load_eagle3_drafter(ckpt.path, &err) == 0, "metal load");

	/* Commit > 128 tokens (135 tokens) in one chunked call */
	std::vector<int32_t> long_prompt(135u);
	for (uint32_t i = 0u; i < 135u; i++)
		long_prompt[i] = static_cast<int32_t>(5u + (i % 20u));
	CHECK(fwd_target(cpu, 0u, long_prompt) == 0 &&
	              cpu.be->commit_eagle3_taps(long_prompt.data(), 135u) == 0,
	      "cpu chunked commit 135");
	CHECK(fwd_target(mtl, 0u, long_prompt) == 0 &&
	              mtl.be->commit_eagle3_taps(long_prompt.data(), 135u) == 0,
	      "metal chunked commit 135");

	/* Append 3 more tokens across chunk boundary */
	const std::vector<int32_t> tail = {11, 12, 13};
	CHECK(fwd_target(cpu, 135u, tail) == 0 && cpu.be->commit_eagle3_taps(tail.data(), 3u) == 0,
	      "cpu post-chunk commit");
	CHECK(fwd_target(mtl, 135u, tail) == 0 && mtl.be->commit_eagle3_taps(tail.data(), 3u) == 0,
	      "metal post-chunk commit");

	std::vector<int32_t> c_tok, m_tok;
	std::vector<float> c_lg, m_lg;
	CHECK(cpu.be->run_eagle3_draft_chain(14, 138u, 4u, c_tok, &c_lg, &err) == 0,
	      "cpu draft after chunk");
	CHECK(mtl.be->run_eagle3_draft_chain(14, 138u, 4u, m_tok, &m_lg, &err) == 0,
	      "metal draft after chunk");
	CHECK(m_tok == c_tok, "chunked commit: tokens match CPU");
	bool mask_ok = false;
	const float diff = max_abs_diff_finite(m_lg, c_lg, mask_ok);
	CHECK(mask_ok && diff < 5e-3f, "chunked commit: logit parity < 5e-3");

	/* Rollback checks: committed KV is 138 - 1 = 137 */
	CHECK(mtl.be->rollback_eagle3_kv(200u, &err) == -ERANGE, "forward rollback -> -ERANGE");
	CHECK(mtl.be->rollback_eagle3_kv(137u, &err) == 0,
	      "no-op rollback at exact kv_len succeeds");
	CHECK(cpu.be->rollback_eagle3_kv(100u, &err) == 0, "cpu partial rollback to 100 succeeds");
	CHECK(mtl.be->rollback_eagle3_kv(100u, &err) == 0,
	      "metal partial rollback to 100 succeeds");
	/*
	 * Partial rollback invalidates seed_hidden, so unseeded drafting (at either stale pos 138 or
	 * rewound pos 100) must fail with -EINVAL WITHOUT wiping the retained 100 KV entries.
	 */
	std::vector<int32_t> bad_tok;
	CHECK(mtl.be->run_eagle3_draft_chain(14, 138u, 2u, bad_tok, nullptr, &err) == -EINVAL,
	      "partial rollback invalidates seed_hidden (stale pos)");
	CHECK(mtl.be->run_eagle3_draft_chain(14, 100u, 2u, bad_tok, nullptr, &err) == -EINVAL,
	      "partial rollback invalidates seed_hidden (rewound pos)");
	CHECK(mtl.be->rollback_eagle3_kv(101u, &err) == -ERANGE &&
	              mtl.be->rollback_eagle3_kv(100u, &err) == 0,
	      "unseeded draft calls preserve retained kv_len == 100");

	/* Resumed commit at rewound pos 100 retains KV[0..99] and matches CPU + uninterrupted parity */
	std::vector<int32_t> resume_tail(long_prompt.begin() + 100, long_prompt.end());
	resume_tail.insert(resume_tail.end(), tail.begin(), tail.end());
	CHECK(fwd_target(cpu, 100u, resume_tail) == 0 &&
	              cpu.be->commit_eagle3_taps(resume_tail.data(),
	                                         static_cast<uint32_t>(resume_tail.size())) == 0,
	      "cpu resumed commit after partial rollback");
	CHECK(fwd_target(mtl, 100u, resume_tail) == 0 &&
	              mtl.be->commit_eagle3_taps(resume_tail.data(),
	                                         static_cast<uint32_t>(resume_tail.size())) == 0,
	      "metal resumed commit after partial rollback");
	std::vector<int32_t> c_tok_resumed, m_tok_resumed;
	std::vector<float> c_lg_resumed, m_lg_resumed;
	CHECK(cpu.be->run_eagle3_draft_chain(14, 138u, 4u, c_tok_resumed, &c_lg_resumed, &err) == 0,
	      "cpu draft after partial rollback continuation");
	CHECK(mtl.be->run_eagle3_draft_chain(14, 138u, 4u, m_tok_resumed, &m_lg_resumed, &err) == 0,
	      "metal draft after partial rollback continuation");
	CHECK(m_tok_resumed == c_tok_resumed && m_tok_resumed == m_tok,
	      "partial rollback continuation: tokens match CPU and uninterrupted run");
	CHECK(max_abs_diff_finite(m_lg_resumed, c_lg_resumed, mask_ok) < 5e-3f && mask_ok,
	      "partial rollback continuation: CPU<->Metal logit parity < 5e-3");
	CHECK(max_abs_diff_finite(m_lg_resumed, m_lg, mask_ok) < 5e-3f && mask_ok,
	      "partial rollback continuation: uninterrupted logit parity < 5e-3");

	CHECK(mtl.be->rollback_eagle3_kv(0u, &err) == 0, "rollback to 0 succeeds");

	/* Re-populate after rollback to 0 */
	const std::vector<int32_t> p_new = {5, 6, 7, 8};
	CHECK(cpu.be->rollback_eagle3_kv(0u, &err) == 0, "cpu rollback to 0");
	CHECK(fwd_target(cpu, 0u, p_new) == 0 && cpu.be->commit_eagle3_taps(p_new.data(), 4u) == 0,
	      "cpu commit after rollback 0");
	CHECK(fwd_target(mtl, 0u, p_new) == 0 && mtl.be->commit_eagle3_taps(p_new.data(), 4u) == 0,
	      "metal commit after rollback 0");
	CHECK(cpu.be->run_eagle3_draft_chain(9, 4u, 4u, c_tok, &c_lg, &err) == 0 &&
	              mtl.be->run_eagle3_draft_chain(9, 4u, 4u, m_tok, &m_lg, &err) == 0,
	      "draft after rollback 0");
	CHECK(m_tok == c_tok && max_abs_diff_finite(m_lg, c_lg, mask_ok) < 5e-3f && mask_ok,
	      "post-rollback-0 parity");

	/* set_hidden_tap_layers validation */
	CHECK(mtl.be->set_hidden_tap_layers({0u, 1u}) == 0, "matching tap layers accepted");
	CHECK(mtl.be->set_hidden_tap_layers({0u}) == -EINVAL,
	      "mismatching tap layers while loaded rejected");
	CHECK(mtl.be->set_hidden_tap_layers({0u, 99u}) == -EINVAL,
	      "out-of-range tap layer rejected");
	CHECK(mtl.be->set_hidden_tap_layers({0u, 0u}) == -EINVAL, "duplicate tap layer rejected");

	/* reset_eagle3_state keeps drafter loaded */
	CHECK(mtl.be->reset_eagle3_state() == 0 && mtl.be->has_eagle3_drafter(),
	      "reset_eagle3_state keeps drafter loaded");
	CHECK(mtl.be->run_eagle3_draft_chain(9, 4u, 2u, bad_tok, nullptr, &err) == -EINVAL,
	      "draft after reset_eagle3_state fails with -EINVAL");
	CHECK(mtl.be->run_eagle3_draft_chain(9, 0u, 2u, bad_tok, nullptr, &err) == -EINVAL,
	      "pos == 0 rejected with -EINVAL");
}

void test_cpu_metal_parity_mhc_trunk()
{
	TempFile gguf(write_cycle_mhc_model(972u, 16u, 4u, 0.02f, "e3_metal_mhc"));
	TempDir ckpt("mhc_parity");
	SyntheticE3Config sc;
	sc.layer_ids = "[0, 1]";
	sc.n_taps = 2u;
	sc.draft_vocab = 16u;
	build_synthetic_eagle3_dir(ckpt.path, sc);

	BackendBundle cpu, mtl;
	std::string err;
	CHECK(open_target(gguf.path, false, 64u, cpu, err), ("cpu mhc: " + err).c_str());
	CHECK(open_target(gguf.path, true, 64u, mtl, err), ("metal mhc: " + err).c_str());
	CHECK(cpu.be->load_eagle3_drafter(ckpt.path, &err) == 0,
	      ("cpu load mhc e3: " + err).c_str());
	CHECK(mtl.be->load_eagle3_drafter(ckpt.path, &err) == 0,
	      ("metal load mhc e3: " + err).c_str());

	const std::vector<int32_t> p0 = {5, 6, 7, 8, 9, 10, 11};
	CHECK(fwd_target(cpu, 0u, p0) == 0 && cpu.be->commit_eagle3_taps(p0.data(), 7u) == 0,
	      "cpu mhc forward + commit");
	CHECK(fwd_target(mtl, 0u, p0) == 0 && mtl.be->commit_eagle3_taps(p0.data(), 7u) == 0,
	      "metal mhc forward + commit");

	std::vector<int32_t> c_tok, m_tok;
	std::vector<float> c_lg, m_lg;
	CHECK(cpu.be->run_eagle3_draft_chain(12, 7u, 4u, c_tok, &c_lg, &err) == 0, "cpu mhc draft");
	CHECK(mtl.be->run_eagle3_draft_chain(12, 7u, 4u, m_tok, &m_lg, &err) == 0,
	      "metal mhc draft");
	CHECK(m_tok == c_tok, "mHC trunk: Metal drafted tokens match CPU");
	bool mask_ok = false;
	const float diff = max_abs_diff_finite(m_lg, c_lg, mask_ok);
	CHECK(mask_ok && diff < 5e-3f, "mHC trunk: Metal logit parity < 5e-3");

	/* Tapping the last mHC layer (no successor hc_attn) must fail with -ENOTSUP. */
	TempDir bad_mhc("mhc_last_layer");
	SyntheticE3Config bad_sc = sc;
	bad_sc.layer_ids = "[2]";
	bad_sc.n_taps = 1u;
	build_synthetic_eagle3_dir(bad_mhc.path, bad_sc);
	CHECK(mtl.be->load_eagle3_drafter(bad_mhc.path, &err) == -ENOTSUP,
	      "tapping final mHC layer refused with -ENOTSUP");
	/* Strong error safety: failed reload leaves previous valid drafter intact! */
	std::vector<int32_t> m_tok_after;
	CHECK(mtl.be->has_eagle3_drafter(), "failed reload preserves existing drafter");
	CHECK(mtl.be->run_eagle3_draft_chain(12, 7u, 4u, m_tok_after, nullptr, &err) == 0 &&
	              m_tok_after == m_tok,
	      "existing drafter still drafts identically after failed reload");
}

void test_nonfinite_rejection_and_error_safety()
{
	TempFile gguf(write_qwen3_target(903u, 48u, 32u, 64u, "e3_metal_nan"));
	TempDir ckpt_good("good_reload");
	TempDir ckpt_bad_dim("bad_dim");
	TempDir ckpt_nan("nan_logits");

	SyntheticE3Config sc;
	sc.draft_vocab = 16u;
	build_synthetic_eagle3_dir(ckpt_good.path, sc);

	SyntheticE3Config sc_bad = sc;
	sc_bad.target_hidden = 64u;
	build_synthetic_eagle3_dir(ckpt_bad_dim.path, sc_bad);

	SyntheticE3Config sc_nan = sc;
	sc_nan.mutate = [](std::vector<TensorSpec> &ts) {
		for (TensorSpec &t : ts) {
			if (t.name == "lm_head.weight")
				std::fill(t.fvals.begin(), t.fvals.end(),
				          std::numeric_limits<float>::quiet_NaN());
		}
	};
	build_synthetic_eagle3_dir(ckpt_nan.path, sc_nan);

	BackendBundle mtl;
	std::string err;
	CHECK(open_target(gguf.path, true, 64u, mtl, err), ("metal target: " + err).c_str());

	/* 1. Strong error safety on failed reload */
	CHECK(mtl.be->load_eagle3_drafter(ckpt_good.path, &err) == 0, "load good drafter");
	const std::vector<int32_t> p0 = {5, 6, 7, 8};
	CHECK(fwd_target(mtl, 0u, p0) == 0 && mtl.be->commit_eagle3_taps(p0.data(), 4u) == 0,
	      "commit good taps");
	std::vector<int32_t> ref_toks;
	CHECK(mtl.be->run_eagle3_draft_chain(9, 4u, 4u, ref_toks, nullptr, &err) == 0,
	      "good draft");

	CHECK(mtl.be->load_eagle3_drafter(ckpt_bad_dim.path, &err) == -EINVAL,
	      "bad target_hidden_size rejected with -EINVAL");
	CHECK(mtl.be->load_eagle3_drafter("/tmp/nonexistent_eagle3_dir_xyz", &err) != 0,
	      "missing dir rejected");
	CHECK(mtl.be->has_eagle3_drafter(), "failed reload preserves valid drafter");
	std::vector<int32_t> after_toks;
	CHECK(mtl.be->run_eagle3_draft_chain(9, 4u, 4u, after_toks, nullptr, &err) == 0 &&
	              after_toks == ref_toks,
	      "valid drafter state & output intact after failed reload");

	/* 2. Non-finite logit rejection (-ERANGE) preserves committed KV and seed state */
	CHECK(mtl.be->load_eagle3_drafter(ckpt_nan.path, &err) == 0, "load NaN-head drafter");
	CHECK(fwd_target(mtl, 0u, p0) == 0 && mtl.be->commit_eagle3_taps(p0.data(), 4u) == 0,
	      "commit taps on NaN-head drafter (kv_len == 3)");

	std::vector<int32_t> nan_toks = {1, 2, 3};
	std::vector<float> nan_lg = {1.0f};
	CHECK(mtl.be->run_eagle3_draft_chain(9, 4u, 4u, nan_toks, &nan_lg, &err) == -ERANGE,
	      "non-finite logits rejected with -ERANGE");
	CHECK(nan_toks.empty() && nan_lg.empty(), "out_tokens and out_logits cleared on -ERANGE");
	/* Committed kv_len == 3 must remain intact (forward rollback 4 fails, 3 succeeds) */
	CHECK(mtl.be->rollback_eagle3_kv(4u, &err) == -ERANGE, "kv_len remained 3 after -ERANGE");
	CHECK(mtl.be->rollback_eagle3_kv(3u, &err) == 0, "kv_len == 3 preserved after -ERANGE");
	/* Seed state also remained intact, so continuing commit at pos 4 uses prior seed (advances kv by 1) */
	const std::vector<int32_t> p1 = {10};
	CHECK(fwd_target(mtl, 4u, p1) == 0 && mtl.be->commit_eagle3_taps(p1.data(), 1u) == 0,
	      "incremental commit after -ERANGE preserves seed & advances kv to 4");
	CHECK(mtl.be->rollback_eagle3_kv(5u, &err) == -ERANGE &&
	              mtl.be->rollback_eagle3_kv(4u, &err) == 0,
	      "kv_len == 4 verified after incremental commit");

	/* 3. Strong error safety on failed discontinuous commit (-ERANGE max_position_embeddings & -EINVAL token) */
	TempDir ckpt_small_pos("small_maxpos");
	SyntheticE3Config sc_small = sc;
	sc_small.max_pos = 6u;
	build_synthetic_eagle3_dir(ckpt_small_pos.path, sc_small);
	CHECK(mtl.be->load_eagle3_drafter(ckpt_small_pos.path, &err) == 0,
	      "load small max_pos drafter");
	CHECK(fwd_target(mtl, 0u, p0) == 0 && mtl.be->commit_eagle3_taps(p0.data(), 4u) == 0,
	      "commit p0 on small max_pos drafter (kv_len == 3)");
	std::vector<int32_t> small_ref;
	CHECK(mtl.be->run_eagle3_draft_chain(9, 4u, 2u, small_ref, nullptr, &err) == 0,
	      "draft baseline on small max_pos drafter");

	const std::vector<int32_t> p_too_long = {10, 11, 12, 13, 14, 15, 16, 17};
	CHECK(fwd_target(mtl, 20u, p_too_long) == 0 &&
	              mtl.be->commit_eagle3_taps(p_too_long.data(),
	                                         static_cast<uint32_t>(p_too_long.size())) ==
	                      -ERANGE,
	      "discontinuous commit exceeding max_position_embeddings returns -ERANGE");
	CHECK(mtl.be->rollback_eagle3_kv(4u, &err) == -ERANGE &&
	              mtl.be->rollback_eagle3_kv(3u, &err) == 0,
	      "prior kv_len == 3 preserved after discontinuous -ERANGE commit");
	std::vector<int32_t> small_after;
	CHECK(mtl.be->run_eagle3_draft_chain(9, 4u, 2u, small_after, nullptr, &err) == 0 &&
	              small_after == small_ref,
	      "prior next_pos & seed_hidden intact after discontinuous -ERANGE commit");
	CHECK(fwd_target(mtl, 4u, p1) == 0 && mtl.be->commit_eagle3_taps(p1.data(), 1u) == 0,
	      "incremental commit at pos 4 after -ERANGE still uses prior seed");
	CHECK(mtl.be->rollback_eagle3_kv(5u, &err) == -ERANGE &&
	              mtl.be->rollback_eagle3_kv(4u, &err) == 0,
	      "kv_len == 4 verified after incremental commit following -ERANGE");

	const std::vector<int32_t> p_bad_tok = {10, -1};
	CHECK(fwd_target(mtl, 20u, {10, 11}) == 0 &&
	              mtl.be->commit_eagle3_taps(p_bad_tok.data(), 2u) == -EINVAL,
	      "discontinuous commit with out-of-range token returns -EINVAL");
	CHECK(mtl.be->rollback_eagle3_kv(5u, &err) == -ERANGE &&
	              mtl.be->rollback_eagle3_kv(4u, &err) == 0,
	      "prior kv_len == 4 preserved after discontinuous -EINVAL commit");
	std::vector<int32_t> small_after2;
	CHECK(mtl.be->run_eagle3_draft_chain(10, 5u, 2u, small_after2, nullptr, &err) == 0 &&
	              small_after2.size() == 2u,
	      "prior next_pos == 5 & seed_hidden intact after discontinuous -EINVAL commit");

	/* 4. Target model reload clears EAGLE-3 cleanly */
	CHECK(mtl.be->load_model(*mtl.store, mtl.cfg, 0u, mtl.cfg.n_layers, true, true) == 0,
	      "reload target model");
	CHECK(!mtl.be->has_eagle3_drafter(), "has_eagle3_drafter false after clear_weights/reload");
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_cpu_metal_parity_variants();
		test_chunked_commit_and_state_lifecycle();
		test_cpu_metal_parity_mhc_trunk();
		test_nonfinite_rejection_and_error_safety();
	}

	if (g_fails == 0) {
		std::printf("[PASS] test_engine_eagle3_metal\n");
		return 0;
	}
	std::fprintf(stderr, "[FAIL] test_engine_eagle3_metal: %d failure(s)\n", g_fails);
	return 1;
}
