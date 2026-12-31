/*
 * Cinder: tests/test_engine_dflash2_metal.mm
 *
 * Metal 3.1 / Metal 4 DFlash2 block-diffusion drafter parity and end-to-end
 * tests:
 *   - CPU <-> Metal parity on plain and Qwen4Exp mHC trunks
 *   - Bidirectional and causal block attention masks
 *   - DFlashGroupedConv and CandidateSelector parity
 *   - HeadScreenMode::Off (dense F16 exact logit parity < 5e-3) and
 *     HeadScreenMode::On (2-bit draft head head_screen_draft_2b)
 *   - Sidecar (shared target embed_tokens / lm_head)
 *   - rollback_dflash2_kv, reset_dflash2_state, position-gap restart, backlog trim
 *   - Strong error safety on failed drafter reload & Metal working-set preflight
 *   - End-to-end DualGpuEngine (--mode speculative --draft-mode dflash2
 *     --draft-gpu metal --target-gpu metal) token-exact greedy parity vs
 *     SingleMetal and SingleCpu, plus NaN draft fallback
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "formats/dflash2_model.h"
#include "quant/ggml_dequant.h"
#include "harness/mini_gguf.h"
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
		path = "/tmp/cinder_test_dflash2_metal_" + std::string(tag) + "_" +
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
	std::string dtype; /* "F32" or "BF16" */
	std::vector<uint64_t> shape;
	std::vector<float> values;
};

void write_safetensors_file(const std::string &path, const std::vector<TensorSpec> &tensors)
{
	std::vector<uint8_t> payload;
	JsonValue hdr = JsonValue::make_object();

	for (const TensorSpec &t : tensors) {
		const size_t offset_start = payload.size();
		if (t.dtype == "F32") {
			const size_t nb = t.values.size() * 4u;
			payload.resize(offset_start + nb);
			if (nb > 0u)
				std::memcpy(payload.data() + offset_start, t.values.data(), nb);
		} else {
			const size_t nb = t.values.size() * 2u;
			payload.resize(offset_start + nb);
			for (size_t i = 0u; i < t.values.size(); i++)
				write_u16_le(payload.data() + offset_start + i * 2u,
				             f32_to_bf16(t.values[i]));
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
	std::vector<float> out(n);
	uint64_t s = 0x9E3779B97F4A7C15ull ^ seed;
	for (size_t i = 0u; i < n; i++) {
		s = s * 6364136223846793005ull + 1442695040888963407ull;
		const int32_t v = static_cast<int32_t>((s >> 40) & 0xFFu) - 128;
		out[i] = f16_to_f32(f32_to_f16(static_cast<float>(v) * (scale / 128.0f)));
	}
	return out;
}

std::vector<float> identity_conv_base(uint32_t taps, uint32_t hidden)
{
	std::vector<float> b(2u * static_cast<size_t>(taps) * hidden, 0.0f);
	for (uint32_t s = 0u; s < 2u; s++) {
		for (uint32_t c = 0u; c < hidden; c++)
			b[(static_cast<size_t>(s) * taps) * hidden + c] = 1.0f;
	}
	return b;
}

struct SyntheticD2Config {
	uint32_t vocab = 48u;
	uint32_t hidden = 32u;
	uint32_t intermediate = 64u;
	uint32_t n_layers = 2u;
	uint32_t n_heads = 4u;
	uint32_t n_kv_heads = 2u;
	uint32_t head_dim = 8u;
	uint32_t target_hidden = 32u;
	std::string layer_ids = "[0, 1]";
	uint32_t n_taps = 2u;
	uint32_t sliding_win = 8u;
	uint32_t block_size = 8u;
	int32_t mask_id = 47;
	bool is_causal = false;
	bool with_conv = true;
	bool with_selector = true;
	uint32_t selector_rank = 8u;
	uint32_t selector_topk = 6u;
	bool sidecar = false;
	std::string name_prefix = "model.";
	std::function<void(std::vector<TensorSpec> &)> mutate;
};

void build_synthetic_dflash2_dir(const std::string &dir, const SyntheticD2Config &c)
{
	const uint32_t H = c.hidden;
	const uint32_t I = c.intermediate;
	const uint32_t V = c.vocab;
	const uint32_t L = c.n_layers;
	const uint32_t q_dim = c.n_heads * c.head_dim;
	const uint32_t kv_dim = c.n_kv_heads * c.head_dim;
	const uint32_t conv_k = 2u;
	const uint32_t conv_g = 8u;
	const uint32_t cg = H / conv_g;
	const uint32_t conv_r = 2u * conv_k * cg;

	std::string cfg =
		"{\n"
		"  \"architectures\": [\"DFlash2DraftModel\"],\n"
		"  \"model_type\": \"dflash2\",\n"
		"  \"is_causal\": " +
		std::string(c.is_causal ? "true" : "false") +
		",\n"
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
		"  \"sliding_window\": " +
		std::to_string(c.sliding_win) +
		",\n"
		"  \"block_size\": " +
		std::to_string(c.block_size) +
		",\n"
		"  \"rms_norm_eps\": 1e-6,\n"
		"  \"rope_theta\": 10000.0,\n" +
		(c.sidecar ? std::string() : ("  \"vocab_size\": " + std::to_string(V) + ",\n")) +
		"  \"dflash_config\": {\n"
		"    \"target_layer_ids\": " +
		c.layer_ids +
		",\n"
		"    \"target_hidden_size\": " +
		std::to_string(c.target_hidden) +
		",\n"
		"    \"mask_token_id\": " +
		std::to_string(c.mask_id) +
		",\n"
		"    \"conv_kernel_size\": " +
		std::to_string(conv_k) +
		",\n"
		"    \"conv_group_size\": " +
		std::to_string(conv_g) +
		",\n"
		"    \"selector_rank\": " +
		std::to_string(c.selector_rank) +
		",\n"
		"    \"selector_top_k\": " +
		std::to_string(c.selector_topk) +
		"\n"
		"  }\n"
		"}\n";
	write_text_file(dir + "/config.json", cfg);

	auto nm = [&](const std::string &stem) { return c.name_prefix + stem; };
	std::vector<TensorSpec> ts;
	ts.push_back({nm("fc.weight"),
	              "F32",
	              {H, c.n_taps * c.target_hidden},
	              make_det_weights(static_cast<size_t>(H) * c.n_taps * c.target_hidden, 11u,
	                               0.15f)});
	ts.push_back({nm("hidden_norm.weight"), "F32", {H}, std::vector<float>(H, 1.0f)});
	ts.push_back({nm("norm.weight"), "F32", {H}, std::vector<float>(H, 1.0f)});
	if (!c.sidecar) {
		ts.push_back({nm("embed_tokens.weight"),
		              "F32",
		              {V, H},
		              make_det_weights(static_cast<size_t>(V) * H, 12u, 0.35f)});
		ts.push_back({"lm_head.weight",
		              "F32",
		              {V, H},
		              make_det_weights(static_cast<size_t>(V) * H, 13u, 0.3f)});
	}

	auto conv_base = [&](uint32_t seed) {
		std::vector<float> b = make_det_weights(2u * conv_k * H, seed, 0.15f);
		for (uint32_t s = 0u; s < 2u; s++) {
			for (uint32_t ch = 0u; ch < H; ch++)
				b[(s * conv_k) * H + ch] =
					f16_to_f32(f32_to_f16(b[(s * conv_k) * H + ch] + 1.0f));
		}
		return b;
	};
	for (uint32_t l = 0u; l < L; l++) {
		const std::string pfx = nm("layers." + std::to_string(l) + ".");
		const uint32_t sd = 100u * (l + 1u);
		ts.push_back(
			{pfx + "input_layernorm.weight", "F32", {H}, std::vector<float>(H, 1.0f)});
		ts.push_back({pfx + "post_attention_layernorm.weight",
		              "F32",
		              {H},
		              std::vector<float>(H, 1.0f)});
		ts.push_back({pfx + "self_attn.q_proj.weight",
		              "F32",
		              {q_dim, H},
		              make_det_weights(static_cast<size_t>(q_dim) * H, sd + 1u, 0.2f)});
		ts.push_back({pfx + "self_attn.k_proj.weight",
		              "F32",
		              {kv_dim, H},
		              make_det_weights(static_cast<size_t>(kv_dim) * H, sd + 2u, 0.2f)});
		ts.push_back({pfx + "self_attn.v_proj.weight",
		              "F32",
		              {kv_dim, H},
		              make_det_weights(static_cast<size_t>(kv_dim) * H, sd + 3u, 0.2f)});
		ts.push_back({pfx + "self_attn.o_proj.weight",
		              "F32",
		              {H, q_dim},
		              make_det_weights(static_cast<size_t>(H) * q_dim, sd + 4u, 0.2f)});
		ts.push_back({pfx + "self_attn.q_norm.weight",
		              "F32",
		              {c.head_dim},
		              std::vector<float>(c.head_dim, 1.0f)});
		ts.push_back({pfx + "self_attn.k_norm.weight",
		              "F32",
		              {c.head_dim},
		              std::vector<float>(c.head_dim, 1.0f)});
		if (c.with_conv) {
			ts.push_back({pfx + "attention_conv.base_kernel",
			              "F32",
			              {2u, conv_k, H},
			              conv_base(sd + 10u)});
			ts.push_back(
				{pfx + "attention_conv.kernel_projection.weight",
			         "F32",
			         {conv_r, H},
			         make_det_weights(static_cast<size_t>(conv_r) * H, sd + 5u, 0.2f)});
			ts.push_back({pfx + "mlp_conv.base_kernel",
			              "F32",
			              {2u, conv_k, H},
			              conv_base(sd + 11u)});
			ts.push_back(
				{pfx + "mlp_conv.kernel_projection.weight",
			         "F32",
			         {conv_r, H},
			         make_det_weights(static_cast<size_t>(conv_r) * H, sd + 9u, 0.2f)});
		}
		ts.push_back({pfx + "mlp.gate_proj.weight",
		              "F32",
		              {I, H},
		              make_det_weights(static_cast<size_t>(I) * H, sd + 6u, 0.2f)});
		ts.push_back({pfx + "mlp.up_proj.weight",
		              "F32",
		              {I, H},
		              make_det_weights(static_cast<size_t>(I) * H, sd + 7u, 0.2f)});
		ts.push_back({pfx + "mlp.down_proj.weight",
		              "F32",
		              {H, I},
		              make_det_weights(static_cast<size_t>(H) * I, sd + 8u, 0.2f)});
	}

	if (c.with_selector && !c.sidecar) {
		ts.push_back(
			{"candidate_selector.hidden_projection.weight",
		         "F32",
		         {c.selector_rank, H},
		         make_det_weights(static_cast<size_t>(c.selector_rank) * H, 501u, 0.2f)});
		ts.push_back(
			{"candidate_selector.predecessor_codebook",
		         "F32",
		         {V, c.selector_rank},
		         make_det_weights(static_cast<size_t>(V) * c.selector_rank, 502u, 0.25f)});
		ts.push_back(
			{"candidate_selector.successor_codebook",
		         "F32",
		         {V, c.selector_rank},
		         make_det_weights(static_cast<size_t>(V) * c.selector_rank, 503u, 0.25f)});
	}

	if (c.mutate)
		c.mutate(ts);
	write_safetensors_file(dir + "/model.safetensors", ts);
}

void build_oracle_dflash2_dir(const std::string &dir, uint32_t cycle_len,
                              const std::vector<uint32_t> &broken,
                              const std::string &layer_ids = "[0, 1]", uint32_t n_taps = 2u)
{
	constexpr uint32_t V = 48u, H = 32u, I = 16u, n_heads = 2u, n_kv = 1u, hd = 8u, taps = 2u,
			   conv_g = 8u;
	const uint32_t R = cycle_len;
	const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
	const uint32_t conv_rows = 2u * taps * (H / conv_g);
	constexpr float kGain = 100.0f;

	write_text_file(dir + "/config.json", "{\n"
	                                      "  \"architectures\": [\"DFlash2DraftModel\"],\n"
	                                      "  \"is_causal\": true,\n"
	                                      "  \"vocab_size\": " +
	                                              std::to_string(V) +
	                                              ",\n"
	                                              "  \"hidden_size\": " +
	                                              std::to_string(H) +
	                                              ",\n"
	                                              "  \"intermediate_size\": " +
	                                              std::to_string(I) +
	                                              ",\n"
	                                              "  \"num_hidden_layers\": 1,\n"
	                                              "  \"num_attention_heads\": " +
	                                              std::to_string(n_heads) +
	                                              ",\n"
	                                              "  \"num_key_value_heads\": " +
	                                              std::to_string(n_kv) +
	                                              ",\n"
	                                              "  \"head_dim\": " +
	                                              std::to_string(hd) +
	                                              ",\n"
	                                              "  \"sliding_window\": 8,\n"
	                                              "  \"block_size\": 8,\n"
	                                              "  \"rms_norm_eps\": 1e-6,\n"
	                                              "  \"rope_theta\": 10000.0,\n"
	                                              "  \"dflash_config\": {\n"
	                                              "    \"target_layer_ids\": " +
	                                              layer_ids +
	                                              ",\n"
	                                              "    \"target_hidden_size\": " +
	                                              std::to_string(H) +
	                                              ",\n"
	                                              "    \"mask_token_id\": " +
	                                              std::to_string(V - 1u) +
	                                              ",\n"
	                                              "    \"conv_kernel_size\": " +
	                                              std::to_string(taps) +
	                                              ",\n"
	                                              "    \"conv_group_size\": " +
	                                              std::to_string(conv_g) +
	                                              ",\n"
	                                              "    \"selector_rank\": " +
	                                              std::to_string(R) +
	                                              ",\n"
	                                              "    \"selector_top_k\": " +
	                                              std::to_string(std::min<uint32_t>(32u, V)) +
	                                              "\n"
	                                              "  }\n"
	                                              "}\n");

	auto zeros = [](size_t n) { return std::vector<float>(n, 0.0f); };
	auto ones = [](size_t n) { return std::vector<float>(n, 1.0f); };
	std::vector<float> embed(static_cast<size_t>(V) * H, 0.5f);
	std::vector<float> head(static_cast<size_t>(V) * H, 0.0f);
	for (uint32_t t = 0u; t < std::min<uint32_t>(32u, V); t++)
		head[static_cast<size_t>(t) * H] = 1.0f - 1e-3f * static_cast<float>(t);

	std::vector<TensorSpec> ts;
	ts.push_back(
		{"fc.weight", "F32", {H, n_taps * H}, zeros(static_cast<size_t>(H) * n_taps * H)});
	ts.push_back({"hidden_norm.weight", "F32", {H}, ones(H)});
	ts.push_back({"norm.weight", "F32", {H}, ones(H)});
	ts.push_back({"embed_tokens.weight", "F32", {V, H}, std::move(embed)});
	ts.push_back({"lm_head.weight", "F32", {V, H}, std::move(head)});
	ts.push_back({"layers.0.input_layernorm.weight", "F32", {H}, ones(H)});
	ts.push_back({"layers.0.post_attention_layernorm.weight", "F32", {H}, ones(H)});
	ts.push_back({"layers.0.self_attn.q_proj.weight",
	              "F32",
	              {q_dim, H},
	              zeros(static_cast<size_t>(q_dim) * H)});
	ts.push_back({"layers.0.self_attn.k_proj.weight",
	              "F32",
	              {kv_dim, H},
	              zeros(static_cast<size_t>(kv_dim) * H)});
	ts.push_back({"layers.0.self_attn.v_proj.weight",
	              "F32",
	              {kv_dim, H},
	              zeros(static_cast<size_t>(kv_dim) * H)});
	ts.push_back({"layers.0.self_attn.o_proj.weight",
	              "F32",
	              {H, q_dim},
	              zeros(static_cast<size_t>(H) * q_dim)});
	ts.push_back({"layers.0.self_attn.q_norm.weight", "F32", {hd}, ones(hd)});
	ts.push_back({"layers.0.self_attn.k_norm.weight", "F32", {hd}, ones(hd)});
	for (const char *conv : {"attention_conv", "mlp_conv"}) {
		ts.push_back({std::string("layers.0.") + conv + ".base_kernel",
		              "F32",
		              {2u, taps, H},
		              identity_conv_base(taps, H)});
		ts.push_back({std::string("layers.0.") + conv + ".kernel_projection.weight",
		              "F32",
		              {conv_rows, H},
		              zeros(static_cast<size_t>(conv_rows) * H)});
	}
	ts.push_back({"layers.0.mlp.gate_proj.weight",
	              "F32",
	              {I, H},
	              zeros(static_cast<size_t>(I) * H)});
	ts.push_back(
		{"layers.0.mlp.up_proj.weight", "F32", {I, H}, zeros(static_cast<size_t>(I) * H)});
	ts.push_back({"layers.0.mlp.down_proj.weight",
	              "F32",
	              {H, I},
	              zeros(static_cast<size_t>(H) * I)});

	std::vector<float> pred(static_cast<size_t>(V) * R, 0.0f),
		succ(static_cast<size_t>(V) * R, 0.0f);
	for (uint32_t t = 5u; t < 5u + cycle_len; t++) {
		if (std::find(broken.begin(), broken.end(), t) != broken.end())
			continue;
		const uint32_t next = 5u + ((t - 5u + 1u) % cycle_len);
		pred[static_cast<size_t>(t) * R + (t - 5u)] = 1.0f;
		succ[static_cast<size_t>(next) * R + (t - 5u)] = kGain;
	}
	ts.push_back(
		{"candidate_selector.hidden_projection.weight",
	         "F32",
	         {R, H},
	         std::vector<float>(static_cast<size_t>(R) * H, 1.0f / static_cast<float>(H))});
	ts.push_back({"candidate_selector.predecessor_codebook", "F32", {V, R}, std::move(pred)});
	ts.push_back({"candidate_selector.successor_codebook", "F32", {V, R}, std::move(succ)});
	write_safetensors_file(dir + "/model.safetensors", ts);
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

std::string write_wide_qwen3_model(uint32_t seed, uint32_t V, uint32_t D, const char *tag)
{
	using cinder::test_synth::MiniGgufWriter;
	using cinder::test_synth::nvec;
	using cinder::test_synth::rvec;
	std::mt19937 rng(seed);
	constexpr uint32_t NH = 4u, NKV = 2u, n_layers = 2u;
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
	w.add_u32("qwen3.context_length", 64u);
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

struct BackendBundle {
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::unique_ptr<ComputeBackend> be;
};

bool open_target(const std::string &gguf_path, bool use_metal, HeadScreenMode hs_mode,
                 BackendBundle &out, std::string &err)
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
	out.be->set_head_screen_mode(hs_mode);
	if (out.be->load_model(*out.store, out.cfg, 0u, out.cfg.n_layers, true, true) != 0) {
		err = "load_model failed";
		return false;
	}
	if (out.be->alloc_state(64u) != 0) {
		err = "alloc_state failed";
		return false;
	}
	return true;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return std::numeric_limits<float>::infinity();
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

void test_cpu_metal_parity_plain_trunk()
{
	TempFile gguf(cinder::test_synth::write_cycle_model(901u, 16u, /*with_mtp=*/false,
	                                                    "d2_metal_plain"));

	struct Case {
		const char *name;
		bool is_causal;
		bool with_conv;
		bool with_selector;
		bool sidecar;
	};
	const Case cases[] = {
		{"bidir_plain", false, false, false, false},
		{"causal_conv_selector", true, true, true, false},
		{"bidir_conv_selector_sidecar", false, true, true, true},
	};

	for (const Case &tc : cases) {
		TempDir ckpt(tc.name);
		SyntheticD2Config sc;
		sc.is_causal = tc.is_causal;
		sc.with_conv = tc.with_conv;
		sc.with_selector = tc.with_selector;
		sc.sidecar = tc.sidecar;
		build_synthetic_dflash2_dir(ckpt.path, sc);

		BackendBundle cpu, mtl;
		std::string err;
		CHECK(open_target(gguf.path, false, HeadScreenMode::Off, cpu, err),
		      (std::string(tc.name) + " cpu target: " + err).c_str());
		CHECK(open_target(gguf.path, true, HeadScreenMode::Off, mtl, err),
		      (std::string(tc.name) + " metal target: " + err).c_str());
		SidecarDrafterHost *c_host = cpu.be->sidecar_drafter_host();
		SidecarDrafterHost *m_host = mtl.be->sidecar_drafter_host();
		CHECK(c_host != nullptr && m_host != nullptr, "hosts present");
		CHECK(c_host->load(SidecarDrafterKind::DFlash2, ckpt.path, &err) == 0,
		      (std::string(tc.name) + " cpu load d2: " + err).c_str());
		CHECK(m_host->load(SidecarDrafterKind::DFlash2, ckpt.path, &err) == 0,
		      (std::string(tc.name) + " metal load d2: " + err).c_str());
		CHECK(m_host->block_size() == sc.block_size, "block_size matches");

		auto fwd = [](BackendBundle &b, uint32_t pos, const std::vector<int32_t> &toks) {
			int rc =
				b.be->embed_tokens(toks.data(), static_cast<uint32_t>(toks.size()));
			if (rc == 0)
				rc = b.be->run_layer_range_slot(0u, b.cfg.n_layers, 0u, pos,
				                                static_cast<uint32_t>(toks.size()));
			if (rc == 0)
				rc = b.be->sync();
			return rc;
		};

		const std::vector<int32_t> p0 = {5, 6, 7, 8, 9, 10};
		const std::vector<int32_t> v1 = {11, 12, 13, 14, 15};
		CHECK(fwd(cpu, 0u, p0) == 0 && c_host->commit_taps(nullptr, 6u) == 0,
		      "cpu commit 6");
		CHECK(fwd(mtl, 0u, p0) == 0 && m_host->commit_taps(nullptr, 6u) == 0,
		      "metal commit 6");
		CHECK(fwd(cpu, 6u, v1) == 0 && c_host->commit_taps(nullptr, 3u) == 0,
		      "cpu partial commit 3");
		CHECK(fwd(mtl, 6u, v1) == 0 && m_host->commit_taps(nullptr, 3u) == 0,
		      "metal partial commit 3");

		SidecarDraftResult c_res, m_res;
		CHECK(c_host->propose(14, 9u, 7u, c_res, true, &err) == 0,
		      (std::string(tc.name) + " cpu draft: " + err).c_str());
		CHECK(m_host->propose(14, 9u, 7u, m_res, true, &err) == 0,
		      (std::string(tc.name) + " metal draft: " + err).c_str());
		CHECK(m_res.tokens == c_res.tokens,
		      (std::string(tc.name) + ": tokens match CPU").c_str());
		const float diff = max_abs_diff(m_res.logits, c_res.logits);
		CHECK(diff < 5e-3f, (std::string(tc.name) + ": logit max diff < 5e-3").c_str());

		/* Rollback + forward rollback refusal + reset + gap restart + backlog trim */
		CHECK(m_host->rollback_kv(12u, &err) == -ERANGE, "forward rollback -> -ERANGE");
		CHECK(c_host->rollback_kv(6u, &err) == 0 && m_host->rollback_kv(6u, &err) == 0,
		      "rollback to 6");
		SidecarDraftResult c_rb, m_rb;
		CHECK(c_host->propose(11, 6u, 7u, c_rb, true, &err) == 0 &&
		              m_host->propose(11, 6u, 7u, m_rb, true, &err) == 0,
		      "draft after rollback");
		CHECK(m_rb.tokens == c_rb.tokens && max_abs_diff(m_rb.logits, c_rb.logits) < 5e-3f,
		      (std::string(tc.name) + ": post-rollback parity").c_str());

		CHECK(c_host->propose(11, 20u, 7u, c_rb, true, &err) == 0 &&
		              m_host->propose(11, 20u, 7u, m_rb, true, &err) == 0,
		      "draft after position-gap restart");
		CHECK(m_rb.tokens == c_rb.tokens && max_abs_diff(m_rb.logits, c_rb.logits) < 5e-3f,
		      (std::string(tc.name) + ": position-gap restart parity").c_str());

		cpu.be->reset_slot(0u);
		mtl.be->reset_slot(0u);
		CHECK(c_host->reset_state() == 0 && m_host->reset_state() == 0, "reset state");
		const std::vector<int32_t> chunk8 = {5, 6, 7, 8, 9, 10, 11, 12};
		for (uint32_t k = 0u; k < 3u; k++) {
			CHECK(fwd(cpu, k * 8u, chunk8) == 0 &&
			              c_host->commit_taps(nullptr, 8u) == 0,
			      "cpu backlog");
			CHECK(fwd(mtl, k * 8u, chunk8) == 0 &&
			              m_host->commit_taps(nullptr, 8u) == 0,
			      "metal backlog");
		}
		CHECK(c_host->propose(13, 24u, 7u, c_rb, true, &err) == 0 &&
		              m_host->propose(13, 24u, 7u, m_rb, true, &err) == 0,
		      "draft after backlog trim");
		CHECK(m_rb.tokens == c_rb.tokens && max_abs_diff(m_rb.logits, c_rb.logits) < 5e-3f,
		      (std::string(tc.name) + ": backlog trim parity").c_str());
	}
}

void test_cpu_metal_parity_mhc_trunk()
{
	TempFile gguf(write_cycle_mhc_model(972u, 16u, 4u, 0.02f, "d2_metal_mhc"));
	TempDir ckpt("mhc_parity");
	SyntheticD2Config sc;
	sc.layer_ids = "[0, 1]";
	sc.n_taps = 2u;
	sc.is_causal = true;
	sc.with_conv = true;
	sc.with_selector = true;
	build_synthetic_dflash2_dir(ckpt.path, sc);

	BackendBundle cpu, mtl;
	std::string err;
	CHECK(open_target(gguf.path, false, HeadScreenMode::Off, cpu, err),
	      ("cpu mhc: " + err).c_str());
	CHECK(open_target(gguf.path, true, HeadScreenMode::Off, mtl, err),
	      ("metal mhc: " + err).c_str());
	SidecarDrafterHost *c_host = cpu.be->sidecar_drafter_host();
	SidecarDrafterHost *m_host = mtl.be->sidecar_drafter_host();
	CHECK(c_host != nullptr && m_host != nullptr, "mhc hosts present");
	CHECK(c_host->load(SidecarDrafterKind::DFlash2, ckpt.path, &err) == 0,
	      ("cpu load mhc d2: " + err).c_str());
	CHECK(m_host->load(SidecarDrafterKind::DFlash2, ckpt.path, &err) == 0,
	      ("metal load mhc d2: " + err).c_str());

	const std::vector<int32_t> p0 = {5, 6, 7, 8, 9, 10, 11};
	CHECK(cpu.be->embed_tokens(p0.data(), 7u) == 0 &&
	              cpu.be->run_layer_range_slot(0u, cpu.cfg.n_layers, 0u, 0u, 7u) == 0 &&
	              cpu.be->sync() == 0 && c_host->commit_taps(nullptr, 7u) == 0,
	      "cpu mhc forward + commit");
	CHECK(mtl.be->embed_tokens(p0.data(), 7u) == 0 &&
	              mtl.be->run_layer_range_slot(0u, mtl.cfg.n_layers, 0u, 0u, 7u) == 0 &&
	              mtl.be->sync() == 0 && m_host->commit_taps(nullptr, 7u) == 0,
	      "metal mhc forward + commit");

	SidecarDraftResult c_res, m_res;
	CHECK(c_host->propose(12, 7u, 7u, c_res, true, &err) == 0, "cpu mhc draft");
	CHECK(m_host->propose(12, 7u, 7u, m_res, true, &err) == 0, "metal mhc draft");
	CHECK(m_res.tokens == c_res.tokens, "mHC trunk: Metal drafted tokens match CPU");
	CHECK(max_abs_diff(m_res.logits, c_res.logits) < 5e-3f,
	      "mHC trunk: Metal logit parity < 5e-3");

	/* Tapping the last mHC layer (no successor hc_attn) must fail with -ENOTSUP. */
	TempDir bad_mhc("mhc_last_layer");
	SyntheticD2Config bad_sc = sc;
	bad_sc.layer_ids = "[2]";
	bad_sc.n_taps = 1u;
	build_synthetic_dflash2_dir(bad_mhc.path, bad_sc);
	CHECK(m_host->load(SidecarDrafterKind::DFlash2, bad_mhc.path, &err) == -ENOTSUP,
	      "tapping final mHC layer refused with -ENOTSUP");
}

void test_head_screen_draft_2b_on()
{
	constexpr uint32_t V = 256u, H = 128u;
	TempFile gguf(write_wide_qwen3_model(911u, V, H, "d2_metal_hs2b"));
	TempDir ckpt("hs2b");
	SyntheticD2Config sc;
	sc.vocab = V;
	sc.hidden = H;
	sc.intermediate = 256u;
	sc.n_layers = 2u;
	sc.n_heads = 4u;
	sc.n_kv_heads = 2u;
	sc.head_dim = 32u;
	sc.target_hidden = H;
	sc.mask_id = static_cast<int32_t>(V - 1u);
	sc.is_causal = true;
	sc.with_conv = true;
	sc.with_selector = true;
	sc.selector_rank = 16u;
	sc.selector_topk = 16u;
	build_synthetic_dflash2_dir(ckpt.path, sc);

	BackendBundle mtl;
	std::string err;
	CHECK(open_target(gguf.path, true, HeadScreenMode::On, mtl, err),
	      ("metal hs2b target: " + err).c_str());
	SidecarDrafterHost *m_host = mtl.be->sidecar_drafter_host();
	CHECK(m_host != nullptr && m_host->load(SidecarDrafterKind::DFlash2, ckpt.path, &err) == 0,
	      ("metal hs2b load: " + err).c_str());

	const std::vector<int32_t> p0 = {3, 4, 5, 6};
	CHECK(mtl.be->embed_tokens(p0.data(), 4u) == 0 &&
	              mtl.be->run_layer_range_slot(0u, mtl.cfg.n_layers, 0u, 0u, 4u) == 0 &&
	              mtl.be->sync() == 0 && m_host->commit_taps(nullptr, 4u) == 0,
	      "metal hs2b forward + commit");
	SidecarDraftResult res;
	CHECK(m_host->propose(7, 4u, 7u, res, true, &err) == 0,
	      ("metal hs2b draft: " + err).c_str());
	CHECK(res.tokens.size() == 7u && res.logits.size() == 7u * V, "hs2b draft output sizes");
	for (int32_t t : res.tokens)
		CHECK(t >= 0 && t < static_cast<int32_t>(V), "hs2b token in vocab");
	for (float v : res.logits)
		CHECK(std::isfinite(v), "hs2b logit finite");
}

void test_e2e_head_screen_draft_2b_on_engine()
{
	constexpr uint32_t V = 256u, H = 128u;
	TempFile gguf(write_wide_qwen3_model(912u, V, H, "d2_metal_hs2b_e2e"));
	TempDir ckpt("hs2b_e2e");
	SyntheticD2Config sc;
	sc.vocab = V;
	sc.hidden = H;
	sc.intermediate = 256u;
	sc.n_layers = 2u;
	sc.n_heads = 4u;
	sc.n_kv_heads = 2u;
	sc.head_dim = 32u;
	sc.target_hidden = H;
	sc.mask_id = static_cast<int32_t>(V - 1u);
	sc.is_causal = true;
	sc.with_conv = true;
	sc.with_selector = true;
	sc.selector_rank = 16u;
	sc.selector_topk = 16u;
	build_synthetic_dflash2_dir(ckpt.path, sc);

	const std::vector<int32_t> prompt = {3, 4, 5, 6, 7, 8, 9, 10};
	constexpr uint32_t kMaxTokens = 6u;

	EngineOptions ro{};
	ro.mode = ExecMode::SingleMetal;
	ro.model_path = gguf.path;
	ro.target_gpu = GpuChoice::Metal;
	ro.context_len = 64u;
	ro.prefill_chunk = 8u;
	ro.temperature = 0.0f;
	ro.max_batch_size = 1u;
	ro.head_screen = HeadScreenMode::Off;
	DualGpuEngine ref_eng;
	std::string err;
	RunStats ref{};
	CHECK(ref_eng.init(ro, &err) == 0 &&
	              ref_eng.generate(prompt, kMaxTokens, ref, nullptr, &err) == 0,
	      ("hs2b e2e ref: " + err).c_str());

	EngineOptions o = ro;
	o.mode = ExecMode::Speculative;
	o.draft_mode = DraftMode::DFlash2;
	o.dflash2_model_path = ckpt.path;
	o.draft_gpu = GpuChoice::Metal;
	o.head_screen = HeadScreenMode::On;
	o.hybrid_draft.enable_prompt_copy = false;
	DualGpuEngine eng;
	CHECK(eng.init(o, &err) == 0, ("hs2b e2e init: " + err).c_str());
	RunStats st{};
	CHECK(eng.generate(prompt, kMaxTokens, st, nullptr, &err) == 0,
	      ("hs2b e2e generate: " + err).c_str());
	CHECK(st.generated_ids == ref.generated_ids, "hs2b e2e: matches SingleMetal greedy tokens");
	CHECK(st.spec_rounds > 0u && st.spec_drafted > 0u, "hs2b e2e: drafter ran");
}

void test_strong_error_safety_and_preflight()
{
	TempFile gguf(cinder::test_synth::write_cycle_model(921u, 16u, false, "d2_metal_err"));
	TempDir good("err_good"), bad_width("err_wide");
	SyntheticD2Config sc_good;
	build_synthetic_dflash2_dir(good.path, sc_good);
	SyntheticD2Config sc_wide;
	sc_wide.target_hidden = 16u;
	build_synthetic_dflash2_dir(bad_width.path, sc_wide);

	BackendBundle mtl;
	std::string err;
	CHECK(open_target(gguf.path, true, HeadScreenMode::Off, mtl, err),
	      ("target: " + err).c_str());
	SidecarDrafterHost *m_host = mtl.be->sidecar_drafter_host();
	CHECK(m_host != nullptr && m_host->load(SidecarDrafterKind::DFlash2, good.path, &err) == 0,
	      ("load good: " + err).c_str());

	const std::vector<int32_t> p0 = {5, 6, 7, 8};
	CHECK(mtl.be->embed_tokens(p0.data(), 4u) == 0 &&
	              mtl.be->run_layer_range_slot(0u, mtl.cfg.n_layers, 0u, 0u, 4u) == 0 &&
	              mtl.be->sync() == 0 && m_host->commit_taps(nullptr, 4u) == 0,
	      "good commit");
	SidecarDraftResult res_before, res_after;
	CHECK(m_host->propose(9, 4u, 7u, res_before, true, &err) == 0, "draft before");

	/* Failed reloads must leave the previously loaded drafter intact. */
	CHECK(m_host->load(SidecarDrafterKind::DFlash2, "/nonexistent/dflash2_ckpt", &err) != 0,
	      "missing path fails");
	CHECK(m_host->load(SidecarDrafterKind::DFlash2, bad_width.path, &err) == -EINVAL,
	      "wrong target_hidden_size fails");
	CHECK(m_host->rollback_kv(4u, &err) == 0, "state intact after failed reload");
	CHECK(m_host->propose(9, 4u, 7u, res_after, true, &err) == 0, "draft after");
	CHECK(res_after.tokens == res_before.tokens && res_after.logits == res_before.logits,
	      "failed reload leaves drafter bit-identical");

	/* Metal working-set preflight rejects tiny budget before loading target weights. */
	EngineOptions o{};
	o.mode = ExecMode::Speculative;
	o.draft_mode = DraftMode::DFlash2;
	o.model_path = gguf.path;
	o.dflash2_model_path = good.path;
	o.target_gpu = GpuChoice::Metal;
	o.draft_gpu = GpuChoice::Metal;
	o.context_len = 64u;
	o.max_batch_size = 1u;
	o.metal_vram_budget_gb = 0.00001f;
	DualGpuEngine eng;
	CHECK(eng.init(o, &err) == -ENOMEM && err.find("Metal side needs") != std::string::npos,
	      ("tiny Metal budget rejected by preflight: " + err).c_str());
}

int run_request(DualGpuEngine &eng, const std::vector<int32_t> &prompt, uint32_t max_tokens,
                RunStats &st)
{
	bool done = false;
	int rc_out = -EIO;
	BatchSubmitItem item{};
	item.req.prompt_ids = prompt;
	item.req.max_tokens = max_tokens;
	item.on_done = [&](int rc, const RunStats &s, const std::string &) {
		rc_out = rc;
		st = s;
		done = true;
	};
	const int src = eng.submit_batch_request(std::move(item));
	if (src != 0)
		return src;
	std::string err;
	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 512u) {}
	return done ? rc_out : -EIO;
}

std::vector<int32_t> cycle_prompt()
{
	std::vector<int32_t> p;
	for (int32_t t = 5; t < 37; t++)
		p.push_back(t);
	for (int32_t t = 5; t < 14; t++)
		p.push_back(t);
	return p;
}

RunStats single_reference(const std::string &model, GpuChoice gpu,
                          const std::vector<int32_t> &prompt, uint32_t max_tokens)
{
	EngineOptions ro{};
	ro.mode = (gpu == GpuChoice::Metal) ? ExecMode::SingleMetal : ExecMode::SingleCpu;
	ro.model_path = model;
	ro.target_gpu = gpu;
	ro.context_len = 64u;
	ro.prefill_chunk = 8u;
	ro.temperature = 0.0f;
	ro.max_batch_size = 1u;
	DualGpuEngine eng;
	std::string err;
	RunStats ref{};
	if (eng.init(ro, &err) != 0 || eng.generate(prompt, max_tokens, ref, nullptr, &err) != 0) {
		std::fprintf(stderr, "[FAIL] single reference failed: %s\n", err.c_str());
		g_fails++;
	}
	return ref;
}

void test_e2e_dual_gpu_engine_plain_and_mhc()
{
	const std::vector<int32_t> prompt = cycle_prompt();
	constexpr uint32_t kMaxTokens = 20u;

	/* 1. Plain trunk with oracle drafter (neural drafts accepted) and prompt copy off/on */
	{
		TempFile gguf(cinder::test_synth::write_cycle_model(962u, 32u, false,
		                                                    "d2_metal_e2e_plain"));
		TempDir ckpt("e2e_plain");
		build_oracle_dflash2_dir(ckpt.path, 32u, {20u, 27u}, "[0, 1]", 2u);

		const RunStats ref_cpu =
			single_reference(gguf.path, GpuChoice::Cpu, prompt, kMaxTokens);
		const RunStats ref_metal =
			single_reference(gguf.path, GpuChoice::Metal, prompt, kMaxTokens);
		CHECK(ref_cpu.generated_ids == ref_metal.generated_ids,
		      "plain: SingleMetal matches SingleCpu");

		for (HeadScreenMode hsm : {HeadScreenMode::Off, HeadScreenMode::On}) {
			EngineOptions o{};
			o.mode = ExecMode::Speculative;
			o.draft_mode = DraftMode::DFlash2;
			o.model_path = gguf.path;
			o.dflash2_model_path = ckpt.path;
			o.target_gpu = GpuChoice::Metal;
			o.draft_gpu = GpuChoice::Metal;
			o.context_len = 64u;
			o.prefill_chunk = 8u;
			o.temperature = 0.0f;
			o.max_batch_size = 1u;
			o.prefix_cache_slots = 0u;
			o.head_screen = hsm;
			o.hybrid_draft.enable_prompt_copy = false;

			DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(o, &err) == 0, ("plain e2e init: " + err).c_str());
			RunStats st{};
			CHECK(run_request(eng, prompt, kMaxTokens, st) == 0, "plain e2e request");
			CHECK(st.generated_ids == ref_metal.generated_ids,
			      "plain e2e: Metal DFlash2 matches SingleMetal");
			CHECK(st.generated_ids == ref_cpu.generated_ids,
			      "plain e2e: Metal DFlash2 matches SingleCpu");
			CHECK(st.spec_rounds >= 3u && st.spec_accepted > 0u &&
			              st.spec_accepted < st.spec_drafted,
			      "plain e2e: neural drafts partially accepted over multiple rounds");
		}
	}

	/* 2. Qwen4Exp mHC trunk with oracle drafter */
	{
		TempFile gguf(write_cycle_mhc_model(974u, 32u, 4u, 0.02f, "d2_metal_e2e_mhc"));
		TempDir ckpt("e2e_mhc");
		build_oracle_dflash2_dir(ckpt.path, 32u, {20u, 27u}, "[0, 1]", 2u);

		const RunStats ref_cpu =
			single_reference(gguf.path, GpuChoice::Cpu, prompt, kMaxTokens);
		const RunStats ref_metal =
			single_reference(gguf.path, GpuChoice::Metal, prompt, kMaxTokens);
		CHECK(ref_cpu.generated_ids == ref_metal.generated_ids,
		      "mHC: SingleMetal matches SingleCpu");

		EngineOptions o{};
		o.mode = ExecMode::Speculative;
		o.draft_mode = DraftMode::DFlash2;
		o.model_path = gguf.path;
		o.dflash2_model_path = ckpt.path;
		o.target_gpu = GpuChoice::Metal;
		o.draft_gpu = GpuChoice::Metal;
		o.context_len = 64u;
		o.prefill_chunk = 8u;
		o.temperature = 0.0f;
		o.max_batch_size = 1u;
		o.prefix_cache_slots = 0u;
		o.hybrid_draft.enable_prompt_copy = false;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, ("mHC e2e init: " + err).c_str());
		RunStats st{};
		CHECK(run_request(eng, prompt, kMaxTokens, st) == 0, "mHC e2e request");
		CHECK(st.generated_ids == ref_metal.generated_ids,
		      "mHC e2e: Metal DFlash2 matches SingleMetal");
		CHECK(st.generated_ids == ref_cpu.generated_ids,
		      "mHC e2e: Metal DFlash2 matches SingleCpu");
		CHECK(st.spec_rounds >= 3u && st.spec_accepted > 0u &&
		              st.spec_accepted < st.spec_drafted,
		      "mHC e2e: neural drafts partially accepted over multiple rounds");
	}

	/* 3. NaN draft logits fall back to plain Metal decode without aborting the request */
	{
		TempFile gguf(cinder::test_synth::write_cycle_model(968u, 32u, false,
		                                                    "d2_metal_fallback"));
		TempDir ckpt("e2e_fallback");
		SyntheticD2Config sc;
		sc.mutate = [](std::vector<TensorSpec> &ts) {
			for (TensorSpec &t : ts) {
				if (t.name == "lm_head.weight")
					std::fill(t.values.begin(), t.values.end(),
					          std::numeric_limits<float>::quiet_NaN());
			}
		};
		build_synthetic_dflash2_dir(ckpt.path, sc);

		const RunStats ref_metal =
			single_reference(gguf.path, GpuChoice::Metal, prompt, 12u);

		EngineOptions o{};
		o.mode = ExecMode::Speculative;
		o.draft_mode = DraftMode::DFlash2;
		o.model_path = gguf.path;
		o.dflash2_model_path = ckpt.path;
		o.target_gpu = GpuChoice::Metal;
		o.draft_gpu = GpuChoice::Metal;
		o.context_len = 64u;
		o.prefill_chunk = 8u;
		o.temperature = 0.0f;
		o.max_batch_size = 1u;
		o.prefix_cache_slots = 0u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, ("fallback init: " + err).c_str());
		RunStats st{};
		CHECK(run_request(eng, prompt, 12u, st) == 0, "fallback request succeeds");
		CHECK(st.generated_ids == ref_metal.generated_ids, "fallback matches SingleMetal");
		CHECK(st.spec_rounds == 0u, "no speculative round completed on NaN draft");
	}
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_cpu_metal_parity_plain_trunk();
		test_cpu_metal_parity_mhc_trunk();
		test_head_screen_draft_2b_on();
		test_e2e_head_screen_draft_2b_on_engine();
		test_strong_error_safety_and_preflight();
		test_e2e_dual_gpu_engine_plain_and_mhc();
	}

	if (g_fails == 0) {
		std::printf("[PASS] test_engine_dflash2_metal\n");
		return 0;
	}
	std::fprintf(stderr, "[FAIL] test_engine_dflash2_metal: %d failure(s)\n", g_fails);
	return 1;
}
