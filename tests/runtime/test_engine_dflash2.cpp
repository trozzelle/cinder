/*
 * Cinder: tests/test_engine_dflash2.cpp
 *
 * Unit tests for DFlash2DraftModel config parsing (is_causal, the published config), the SafetensorsHfArchive-backed
 * DFlash2ModelStore (published tensor names, refusal of partial or misnamed conv / selector tensors), the linear
 * two-sided DFlashGroupedConv, the sliding-window GQA layers (bidirectional and causal block mask) and the
 * anchor-seeded greedy CandidateSelector walk against textbook references, KV rollback; the CPU backend's target
 * tap capture (plain and mHC residuals); and solo speculative decoding with the DFlash2 drafter through
 * DualGpuEngine on plain and mHC targets (exact against single-backend greedy decode, neural drafts accepted).
 */

#include "backend/common/backend.h"
#include "fit/cli_options.h"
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
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

struct TempDir {
	std::string path;
	explicit TempDir(const char *tag)
	{
		path = "/tmp/cinder_test_dflash2_" + std::string(tag) + "_" +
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

void write_text_file(const std::string &path, const std::string &body)
{
	std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
	ofs.write(body.data(), static_cast<std::streamsize>(body.size()));
}

struct TensorSpec {
	std::string           name;
	std::string           dtype; /* "F32" or "BF16" */
	std::vector<uint64_t> shape;
	std::vector<float>    values;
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
			/* BF16 */
			const size_t nb = t.values.size() * 2u;
			payload.resize(offset_start + nb);
			for (size_t i = 0u; i < t.values.size(); i++)
				write_u16_le(payload.data() + offset_start + i * 2u, f32_to_bf16(t.values[i]));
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
		ofs.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

std::vector<float> make_det_weights(size_t n, uint32_t seed, float scale)
{
	std::vector<float> out(n);
	uint64_t s = 0x9E3779B97F4A7C15ull ^ seed;
	for (size_t i = 0u; i < n; i++) {
		s = s * 6364136223846793005ull + 1442695040888963407ull;
		const int32_t v = static_cast<int32_t>((s >> 40) & 0xFFu) - 128;
		out[i] = static_cast<float>(v) * (scale / 128.0f);
	}
	return out;
}

void test_config_parsing()
{
	TempDir tmp("cfg");
	const std::string valid_json = R"({
  "architectures": ["DFlash2DraftModel"],
  "model_type": "dflash2",
  "hidden_size": 2048,
  "intermediate_size": 6144,
  "num_hidden_layers": 5,
  "num_attention_heads": 16,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "sliding_window": 2048,
  "block_size": 8,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000000.0,
  "dflash_config": {
    "target_layer_ids": [19, 23, 27, 31, 35],
    "mask_token_id": 248077,
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16
  }
})";
	write_text_file(tmp.path + "/config.json", valid_json);

	DFlash2Config cfg;
	std::string err;
	int rc = parse_dflash2_config(tmp.path, cfg, &err);
	CHECK(rc == 0, ("valid Qwen4 DFlash2 config parsed: " + err).c_str());
	CHECK(cfg.hidden_size == 2048u, "hidden_size");
	CHECK(cfg.intermediate_size == 6144u, "intermediate_size");
	CHECK(cfg.num_hidden_layers == 5u, "num_hidden_layers");
	CHECK(cfg.num_attn_heads == 16u, "num_attn_heads");
	CHECK(cfg.num_kv_heads == 2u, "num_kv_heads");
	CHECK(cfg.head_dim == 128u, "head_dim");
	CHECK(cfg.sliding_window == 2048u, "sliding_window");
	CHECK(cfg.block_size == 8u, "block_size");
	CHECK(cfg.mask_token_id == 248077, "mask_token_id");
	CHECK(cfg.conv_kernel_size == 2u, "conv_kernel_size");
	CHECK(cfg.conv_group_size == 16u, "conv_group_size");
	CHECK(cfg.selector_rank == 256u, "selector_rank");
	CHECK(cfg.selector_top_k == 16u, "selector_top_k");
	CHECK(std::fabs(cfg.rms_eps - 1e-6f) < 1e-9f, "rms_eps");
	CHECK(std::fabs(cfg.rope_theta - 10000000.0f) < 1.0f, "rope_theta");
	CHECK(cfg.target_layer_ids.size() == 5u &&
	      cfg.target_layer_ids[0] == 19u && cfg.target_layer_ids[4] == 35u,
	      "target_layer_ids");

	/* Malformed configs must be cleanly rejected */
	const char *bad_configs[] = {
		"{not json",
		R"({"architectures":["LlamaForCausalLM"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"dflash_config":{"target_layer_ids":[1,3],"mask_token_id":10}})",
		R"({"architectures":["DFlash2DraftModel"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"dflash_config":{"target_layer_ids":[],"mask_token_id":10}})",
		R"({"architectures":["DFlash2DraftModel"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"dflash_config":{"target_layer_ids":[1,1],"mask_token_id":10}})",
		R"({"architectures":["DFlash2DraftModel"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"dflash_config":{"target_layer_ids":[1,3],"mask_token_id":-1}})",
		R"({"architectures":["DFlash2DraftModel"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":3,"dflash_config":{"target_layer_ids":[1,3],"mask_token_id":10}})",
		R"({"architectures":["DFlash2DraftModel"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"block_size":1,"dflash_config":{"target_layer_ids":[1,3],"mask_token_id":10}})",
		R"({"architectures":["DFlash2DraftModel"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"dflash_config":{"target_layer_ids":[1,3],"mask_token_id":10,"conv_group_size":15}})",
		R"({"architectures":["DFlash2DraftModel"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"rms_norm_eps":0.0,"dflash_config":{"target_layer_ids":[1,3],"mask_token_id":10}})",
	};

	for (size_t i = 0u; i < sizeof(bad_configs) / sizeof(bad_configs[0]); i++) {
		JsonValue bad_j;
		DFlash2Config bad_cfg;
		std::string bad_err;
		int prc = json_parse(bad_configs[i], bad_j, &bad_err);
		if (prc == 0)
			prc = parse_dflash2_config_json(bad_j, bad_cfg, &bad_err);
		CHECK(prc != 0, "malformed DFlash2 config rejected");
	}
}

/* The target a synthetic checkpoint is cut for: its vocabulary, residual width and the layers whose outputs it taps. */
struct SyntheticTarget {
	uint32_t    vocab     = 16u;
	uint32_t    hidden    = 24u;
	std::string layer_ids = "[3, 7]";
	uint32_t    n_taps    = 2u; /* number of entries of layer_ids */
	int32_t     mask_id   = 15;
};

/* Variations of a synthetic checkpoint beyond the target it is cut for. */
struct SyntheticOptions {
	std::string name_prefix = "model."; /* prefix of the model tensors; "" = the bare names of the published checkpoints */
	std::string conv_dtype  = "F32";    /* dtype of the conv and selector tensors; the published ones are "BF16" */
	bool        is_causal   = false;    /* top-level "is_causal" of config.json */
	std::function<void(std::vector<TensorSpec> &)> mutate; /* edits the tensor list before it is written */
};

std::vector<TensorSpec>::iterator find_spec(std::vector<TensorSpec> &ts, const std::string &name)
{
	return std::find_if(ts.begin(), ts.end(), [&](const TensorSpec &t) { return t.name == name; });
}

/* Removes one tensor; a name the checkpoint lacks is a bug of the test. */
void erase_spec(std::vector<TensorSpec> &ts, const std::string &name)
{
	auto it = find_spec(ts, name);
	if (it == ts.end()) {
		std::fprintf(stderr, "[FAIL] synthetic checkpoint has no tensor '%s'\n", name.c_str());
		g_fails++;
		return;
	}
	ts.erase(it);
}

void build_synthetic_dflash2_dir(const std::string &dir,
				 uint32_t sliding_window,
				 uint32_t block_size,
				 bool force_selector_override,
				 bool sidecar = false,
				 const SyntheticTarget &tgt = SyntheticTarget{},
				 const SyntheticOptions &opt = SyntheticOptions{})
{
	const uint32_t H = 32u;
	const uint32_t I = 64u;
	const uint32_t L = 2u;
	const uint32_t n_heads = 4u;
	const uint32_t n_kv    = 2u;
	const uint32_t hd      = 8u;
	const uint32_t thid    = tgt.hidden;
	const uint32_t n_taps  = tgt.n_taps;
	const uint32_t conv_k  = 2u;
	const uint32_t conv_g  = 8u;
	const uint32_t sel_r   = 16u;
	const uint32_t sel_k   = 4u;
	const uint32_t V       = tgt.vocab;
	const int32_t  mask_id = tgt.mask_id;

	/* A pure sidecar checkpoint carries no vocab_size, embed_tokens, lm_head or selector. */
	const std::string vocab_line = sidecar ? std::string()
					       : "  \"vocab_size\": " + std::to_string(V) + ",\n";
	const std::string causal_line = opt.is_causal ? "  \"is_causal\": true,\n" : std::string();
	std::string cfg_str =
		"{\n"
		"  \"architectures\": [\"DFlash2DraftModel\"],\n"
		"  \"model_type\": \"dflash2\",\n"
		+ causal_line + vocab_line +
		"  \"hidden_size\": " + std::to_string(H) + ",\n"
		"  \"intermediate_size\": " + std::to_string(I) + ",\n"
		"  \"num_hidden_layers\": " + std::to_string(L) + ",\n"
		"  \"num_attention_heads\": " + std::to_string(n_heads) + ",\n"
		"  \"num_key_value_heads\": " + std::to_string(n_kv) + ",\n"
		"  \"head_dim\": " + std::to_string(hd) + ",\n"
		"  \"sliding_window\": " + std::to_string(sliding_window) + ",\n"
		"  \"block_size\": " + std::to_string(block_size) + ",\n"
		"  \"rms_norm_eps\": 1e-6,\n"
		"  \"rope_theta\": 10000.0,\n"
		"  \"dflash_config\": {\n"
		"    \"target_layer_ids\": " + tgt.layer_ids + ",\n"
		"    \"target_hidden_size\": " + std::to_string(thid) + ",\n"
		"    \"mask_token_id\": " + std::to_string(mask_id) + ",\n"
		"    \"conv_kernel_size\": " + std::to_string(conv_k) + ",\n"
		"    \"conv_group_size\": " + std::to_string(conv_g) + ",\n"
		"    \"selector_rank\": " + std::to_string(sel_r) + ",\n"
		"    \"selector_top_k\": " + std::to_string(sel_k) + "\n"
		"  }\n"
		"}\n";
	write_text_file(dir + "/config.json", cfg_str);

	auto nm = [&](const std::string &stem) { return opt.name_prefix + stem; };
	std::vector<TensorSpec> ts;
	ts.push_back({nm("fc.weight"), "BF16", {H, n_taps * thid}, make_det_weights(H * n_taps * thid, 1u, 0.2f)});
	ts.push_back({nm("hidden_norm.weight"), "F32", {H}, std::vector<float>(H, 1.0f)});
	ts.push_back({nm("norm.weight"), "F32", {H}, std::vector<float>(H, 1.0f)});
	if (!sidecar)
		ts.push_back({nm("embed_tokens.weight"), "F32", {V, H}, make_det_weights(V * H, 2u, 0.4f)});

	std::vector<float> lm_head = make_det_weights(V * H, 3u, 0.3f);
	if (force_selector_override) {
		/* Make all lm_head rows nearly flat so the selector bilinear score dictates path choice. */
		lm_head = make_det_weights(V * H, 3u, 0.01f);
	}
	if (!sidecar)
		ts.push_back({"lm_head.weight", "F32", {V, H}, std::move(lm_head)});

	const uint32_t q_dim     = n_heads * hd;
	const uint32_t kv_dim    = n_kv * hd;
	const uint32_t cg        = H / conv_g;
	const uint32_t conv_rows = 2u * conv_k * cg;

	/* base_kernel [2, taps, H]: the identity (tap 0 of both sides = 1) plus a small deterministic perturbation. */
	const float w_scale = force_selector_override ? 0.01f : 0.2f;
	auto conv_base = [&](uint32_t seed) {
		std::vector<float> b = make_det_weights(2u * conv_k * H, seed, w_scale);
		for (uint32_t s = 0u; s < 2u; s++) {
			for (uint32_t c = 0u; c < H; c++)
				b[(s * conv_k) * H + c] += 1.0f;
		}
		return b;
	};
	for (uint32_t l = 0u; l < L; l++) {
		const std::string pfx = nm("layers." + std::to_string(l) + ".");
		const uint32_t base = 100u * (l + 1u);
		ts.push_back({pfx + "input_layernorm.weight", "F32", {H}, std::vector<float>(H, 1.0f)});
		ts.push_back({pfx + "post_attention_layernorm.weight", "F32", {H}, std::vector<float>(H, 1.0f)});
		ts.push_back({pfx + "self_attn.q_proj.weight", "F32", {q_dim, H}, make_det_weights(q_dim * H, base + 1u, w_scale)});
		ts.push_back({pfx + "self_attn.k_proj.weight", "F32", {kv_dim, H}, make_det_weights(kv_dim * H, base + 2u, w_scale)});
		ts.push_back({pfx + "self_attn.v_proj.weight", "F32", {kv_dim, H}, make_det_weights(kv_dim * H, base + 3u, w_scale)});
		ts.push_back({pfx + "self_attn.o_proj.weight", "F32", {H, q_dim}, make_det_weights(H * q_dim, base + 4u, w_scale)});
		ts.push_back({pfx + "self_attn.q_norm.weight", "F32", {hd}, std::vector<float>(hd, 1.0f)});
		ts.push_back({pfx + "self_attn.k_norm.weight", "F32", {hd}, std::vector<float>(hd, 1.0f)});
		ts.push_back({pfx + "attention_conv.base_kernel", opt.conv_dtype, {2u, conv_k, H}, conv_base(base + 10u)});
		ts.push_back({pfx + "attention_conv.kernel_projection.weight", opt.conv_dtype, {conv_rows, H},
			      make_det_weights(conv_rows * H, base + 5u, w_scale)});
		ts.push_back({pfx + "mlp.gate_proj.weight", "F32", {I, H}, make_det_weights(I * H, base + 6u, w_scale)});
		ts.push_back({pfx + "mlp.up_proj.weight", "F32", {I, H}, make_det_weights(I * H, base + 7u, w_scale)});
		ts.push_back({pfx + "mlp.down_proj.weight", "F32", {H, I}, make_det_weights(H * I, base + 8u, w_scale)});
		ts.push_back({pfx + "mlp_conv.base_kernel", opt.conv_dtype, {2u, conv_k, H}, conv_base(base + 11u)});
		ts.push_back({pfx + "mlp_conv.kernel_projection.weight", opt.conv_dtype, {conv_rows, H},
			      make_det_weights(conv_rows * H, base + 9u, w_scale)});
	}

	std::vector<float> hp(sel_r * H, 0.0f);
	std::vector<float> pr(V * sel_r, 0.0f);
	std::vector<float> su(V * sel_r, 0.0f);
	if (force_selector_override) {
		/* Force transition chain 2 -> 5 -> 9 -> 11 using distinct codebook ranks (0, 1, 2). */
		for (uint32_t r = 0u; r < 3u; r++) {
			for (uint32_t c = 0u; c < H; c++)
				hp[r * H + c] = 1.0f;
		}
		pr[2u * sel_r + 0u] = 8.0f; su[5u * sel_r + 0u]  = 8.0f;
		pr[5u * sel_r + 1u] = 8.0f; su[9u * sel_r + 1u]  = 8.0f;
		pr[9u * sel_r + 2u] = 8.0f; su[11u * sel_r + 2u] = 8.0f;
	} else {
		hp = make_det_weights(sel_r * H, 501u, 0.2f);
		pr = make_det_weights(V * sel_r, 502u, 0.3f);
		su = make_det_weights(V * sel_r, 503u, 0.3f);
	}
	if (!sidecar) {
		ts.push_back({"candidate_selector.hidden_projection.weight", opt.conv_dtype, {sel_r, H}, std::move(hp)});
		ts.push_back({"candidate_selector.predecessor_codebook", opt.conv_dtype, {V, sel_r}, std::move(pr)});
		ts.push_back({"candidate_selector.successor_codebook", opt.conv_dtype, {V, sel_r}, std::move(su)});
	}

	if (opt.mutate)
		opt.mutate(ts);
	write_safetensors_file(dir + "/model.safetensors", ts);
}

void test_store_runner_determinism_and_rollback()
{
	TempDir tmp("run");
	build_synthetic_dflash2_dir(tmp.path, /*sliding_window=*/6u, /*block_size=*/4u, false);

	DFlash2ModelStore store;
	std::string err;
	int rc = store.open(tmp.path, &err);
	CHECK(rc == 0, ("DFlash2ModelStore::open succeeded: " + err).c_str());
	CHECK(store.is_open(), "store is open");
	CHECK(store.config().target_hidden_size == 24u, "inferred target_hidden_size from fc.weight");
	CHECK(store.config().vocab_size == 16u, "inferred vocab_size");
	CHECK(store.weights().has_selector, "selector weights loaded");

	DFlash2CpuRunner runner;
	rc = runner.init(store, &err);
	CHECK(rc == 0, ("DFlash2CpuRunner::init succeeded: " + err).c_str());
	CHECK(runner.kv_len() == 0u, "initial kv_len is 0");

	const size_t tap_dim = store.config().target_layer_ids.size() * store.config().target_hidden_size;
	const std::vector<float> taps0 = make_det_weights(tap_dim, 900u, 0.5f);
	const std::vector<float> taps1 = make_det_weights(tap_dim, 901u, 0.5f);
	const std::vector<float> taps_step = make_det_weights(2u * tap_dim, 902u, 0.5f);

	/* 1. Determinism check across reset() */
	std::vector<int32_t> tok_a, tok_b;
	std::vector<float>   log_a, log_b;
	rc = runner.draft_block(3, taps0.data(), 1u, 0u, nullptr, nullptr, tok_a, &log_a, &err);
	CHECK(rc == 0, ("first draft_block succeeded: " + err).c_str());
	CHECK(tok_a.size() == 3u, "drafted block_size - 1 = 3 tokens");
	CHECK(runner.kv_len() == 1u, "kv_len advanced by 1 tap token");
	for (float v : log_a)
		CHECK(std::isfinite(v), "logit finite");
	for (int32_t tid : tok_a)
		CHECK(tid >= 0 && tid < 16, "drafted token in vocab range");

	runner.reset();
	CHECK(runner.kv_len() == 0u, "reset zeroes kv_len");
	rc = runner.draft_block(3, taps0.data(), 1u, 0u, nullptr, nullptr, tok_b, &log_b, &err);
	CHECK(rc == 0, "second draft_block after reset succeeded");
	CHECK(tok_a == tok_b, "drafted tokens bit-identical across reset");
	CHECK(log_a == log_b, "drafted logits bit-identical across reset");

	/* 2. Advance past sliding_window (6) -> kv_len reaches 8, then test KV rollback! */
	for (uint32_t step = 1u; step < 8u; step++) {
		std::vector<int32_t> tmp_tok;
		rc = runner.draft_block(static_cast<int32_t>(step % 15u), taps1.data(), 1u, step,
					nullptr, nullptr, tmp_tok, nullptr, &err);
		CHECK(rc == 0, "advance past sliding window succeeded");
	}
	CHECK(runner.kv_len() == 8u, "kv_len == 8 (> sliding_window 6)");

	const size_t saved_kv = runner.kv_len();
	std::vector<int32_t> tok_pre, tok_post;
	std::vector<float>   log_pre, log_post;
	rc = runner.draft_block(4, taps_step.data(), 2u, 8u, nullptr, nullptr, tok_pre, &log_pre, &err);
	CHECK(rc == 0, "speculative draft_block past sliding window succeeded");
	CHECK(runner.kv_len() == 10u, "kv_len advanced to 10");

	rc = runner.rollback_kv(saved_kv, &err);
	CHECK(rc == 0, ("rollback_kv to 8 succeeded: " + err).c_str());
	CHECK(runner.kv_len() == saved_kv, "kv_len restored to 8");

	rc = runner.draft_block(4, taps_step.data(), 2u, 8u, nullptr, nullptr, tok_post, &log_post, &err);
	CHECK(rc == 0, "re-run draft_block after rollback succeeded");
	CHECK(tok_pre == tok_post, "post-rollback drafted tokens bit-identical");
	CHECK(log_pre == log_post, "post-rollback logits bit-identical");

	/* Invalid rollback forward must fail */
	CHECK(runner.rollback_kv(runner.kv_len() + 1u, &err) != 0,
	      "forward rollback rejected");
}

void test_selector_path_choice()
{
	TempDir tmp("sel");
	build_synthetic_dflash2_dir(tmp.path, /*sliding_window=*/16u, /*block_size=*/4u, true);

	DFlash2ModelStore store;
	std::string err;
	CHECK(store.open(tmp.path, &err) == 0, ("open selector test dir: " + err).c_str());

	DFlash2CpuRunner runner;
	CHECK(runner.init(store, &err) == 0, ("init selector runner: " + err).c_str());

	const size_t tap_dim = store.config().target_layer_ids.size() * store.config().target_hidden_size;
	const std::vector<float> taps(tap_dim, 0.25f);

	/* Embed/head callbacks keep out_hidden[1..3] strongly positive across all dims so
	 * hidden_projection(h) > 0, activating the planted 2 -> 5 -> 9 -> 11 chain! */
	auto embed_pos = [&](const int32_t * /*toks*/, size_t count, float *out_h) {
		std::fill(out_h, out_h + count * store.config().hidden_size, 1.0f);
	};
	auto head_flat = [&](const float * /*h*/, size_t n_rows, float *out_logits) {
		/* Put {5, 9, 11, 0} in top_k = 4 with tiny unary spread so selector wins cleanly. */
		const uint32_t V = store.config().vocab_size;
		std::fill(out_logits, out_logits + n_rows * V, -10.0f);
		for (size_t r = 0u; r < n_rows; r++) {
			float *row = out_logits + r * V;
			row[0]  = 0.1f;
			row[5]  = 0.05f;
			row[9]  = 0.04f;
			row[11] = 0.03f;
		}
	};

	std::vector<int32_t> drafted;
	int rc = runner.draft_block(/*anchor_token=*/2, taps.data(), 1u, 0u,
				    embed_pos, head_flat, drafted, nullptr, &err);
	CHECK(rc == 0, ("selector draft_block succeeded: " + err).c_str());
	CHECK(drafted.size() == 3u && drafted[0] == 5 && drafted[1] == 9 && drafted[2] == 11,
	      "anchor-seeded selector walk followed the planted 2 -> 5 -> 9 -> 11 chain over the unary argmax [0,0,0]");
}

std::string read_text_file(const std::string &path)
{
	std::ifstream ifs(path, std::ios::binary);
	return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

bool replace_in_config(const std::string &dir, const std::string &from, const std::string &to)
{
	const std::string path = dir + "/config.json";
	std::string body = read_text_file(path);
	const size_t at  = body.find(from);
	if (at == std::string::npos)
		return false;
	body.replace(at, from.size(), to);
	write_text_file(path, body);
	return true;
}

/* Finding 1: ring-buffer overwrite watermark survives multi-step rollback. */
void test_rollback_watermark_after_wraparound()
{
	TempDir tmp("wrap");
	build_synthetic_dflash2_dir(tmp.path, /*sliding_window=*/6u, /*block_size=*/4u, false);
	DFlash2ModelStore store;
	std::string err;
	CHECK(store.open(tmp.path, &err) == 0, ("open: " + err).c_str());
	DFlash2CpuRunner runner;
	CHECK(runner.init(store, &err) == 0, ("init: " + err).c_str());
	CHECK(runner.kv_capacity() == 38u, "kv_cap = sliding_window + max(block_size, 32)");

	const size_t tap_dim = store.config().target_layer_ids.size() * store.config().target_hidden_size;
	std::vector<int32_t> tok;
	for (uint32_t step = 0u; step < 45u; step++) {
		const std::vector<float> taps = make_det_weights(tap_dim, 1000u + step, 0.5f);
		const int rc = runner.draft_block(static_cast<int32_t>(step % 15u), taps.data(), 1u, step,
						  nullptr, nullptr, tok, nullptr, &err);
		CHECK(rc == 0, ("wraparound draft_block: " + err).c_str());
	}
	CHECK(runner.kv_len() == 45u, "kv_len == 45 after wraparound (cap 38)");

	/* Positions 0..6 were overwritten (45 - 38 = 7): window [7, 13) is the oldest intact one. */
	CHECK(runner.rollback_kv(13u, &err) == 0, ("first rollback to 13: " + err).c_str());
	CHECK(runner.kv_len() == 13u, "kv_len == 13 after first rollback");
	CHECK(runner.rollback_kv(12u, &err) == -ERANGE,
	      "second rollback into overwritten ring slots rejected with -ERANGE");
	CHECK(runner.kv_len() == 13u, "rejected rollback leaves kv_len unchanged");
	CHECK(runner.rollback_kv(14u, &err) == -ERANGE, "forward rollback rejected with -ERANGE");

	CHECK(runner.rollback_kv(0u, &err) == 0, "rollback_kv(0) always succeeds");
	CHECK(runner.kv_len() == 0u, "rollback_kv(0) empties the cache");
	for (uint32_t step = 0u; step < 8u; step++) {
		const std::vector<float> taps = make_det_weights(tap_dim, 2000u + step, 0.5f);
		CHECK(runner.draft_block(static_cast<int32_t>(step), taps.data(), 1u, step,
					 nullptr, nullptr, tok, nullptr, &err) == 0,
		      "draft_block after rollback_kv(0)");
	}
	CHECK(runner.rollback_kv(1u, &err) == 0,
	      "rollback_kv(0) reset the overwrite watermark so a deep rollback is valid again");

	/* reset() also clears the watermark. */
	for (uint32_t step = 1u; step < 45u; step++) {
		const std::vector<float> taps = make_det_weights(tap_dim, 3000u + step, 0.5f);
		CHECK(runner.draft_block(static_cast<int32_t>(step % 15u), taps.data(), 1u, step,
					 nullptr, nullptr, tok, nullptr, &err) == 0,
		      "re-wrap draft_block");
	}
	runner.reset();
	{
		const std::vector<float> taps = make_det_weights(tap_dim, 4000u, 0.5f);
		CHECK(runner.draft_block(1, taps.data(), 1u, 0u, nullptr, nullptr, tok, nullptr, &err) == 0,
		      "draft_block after reset");
	}
	CHECK(runner.rollback_kv(1u, &err) == 0, "reset() cleared the overwrite watermark");
}

/* Finding 2: a failed draft_block leaves kv_len, KV rings and later outputs untouched. */
void test_failed_draft_block_is_atomic()
{
	TempDir tmp("atomic");
	build_synthetic_dflash2_dir(tmp.path, /*sliding_window=*/6u, /*block_size=*/4u, false);
	DFlash2ModelStore store;
	std::string err;
	CHECK(store.open(tmp.path, &err) == 0, ("open: " + err).c_str());

	const DFlash2Config &cfg = store.config();
	const size_t tap_dim = cfg.target_layer_ids.size() * cfg.target_hidden_size;
	const uint32_t H = cfg.hidden_size;
	const uint32_t V = cfg.vocab_size;

	DFlash2CpuRunner a, b;
	CHECK(a.init(store, &err) == 0 && b.init(store, &err) == 0, ("init: " + err).c_str());
	std::vector<int32_t> tok;
	for (uint32_t step = 0u; step < 3u; step++) {
		const std::vector<float> taps = make_det_weights(tap_dim, 10u + step, 0.5f);
		CHECK(a.draft_block(static_cast<int32_t>(step), taps.data(), 1u, step,
				    nullptr, nullptr, tok, nullptr, &err) == 0, "warm a");
		CHECK(b.draft_block(static_cast<int32_t>(step), taps.data(), 1u, step,
				    nullptr, nullptr, tok, nullptr, &err) == 0, "warm b");
	}
	CHECK(a.kv_len() == 3u, "warmed kv_len == 3");

	const std::vector<float> taps_n = make_det_weights(2u * tap_dim, 77u, 0.5f);
	std::vector<int32_t> fail_tok;
	std::vector<float>   fail_log;

	CHECK(a.draft_block(-1, taps_n.data(), 2u, 3u, nullptr, nullptr, fail_tok, &fail_log, &err) != 0,
	      "negative anchor_token rejected");
	CHECK(a.kv_len() == 3u, "negative anchor leaves kv_len unchanged");
	CHECK(a.draft_block(static_cast<int32_t>(V), taps_n.data(), 2u, 3u, nullptr, nullptr,
			    fail_tok, &fail_log, &err) != 0,
	      "anchor_token >= vocab_size rejected (never clamped)");
	CHECK(a.kv_len() == 3u, "OOB anchor leaves kv_len unchanged");

	auto nan_head = [&](const float * /*h*/, size_t n_rows, float *out) {
		std::fill(out, out + n_rows * V, std::numeric_limits<float>::quiet_NaN());
	};
	CHECK(a.draft_block(4, taps_n.data(), 2u, 3u, nullptr, nan_head, fail_tok, &fail_log, &err) == -ERANGE,
	      "non-finite logits rejected");
	CHECK(a.kv_len() == 3u, "non-finite logits leave kv_len unchanged");

	CHECK(a.draft_block(4, taps_n.data(), 2u, 0xFFFFFFFFu, nullptr, nullptr, fail_tok, &fail_log, &err) != 0,
	      "pos + block_size beyond 32-bit range rejected");
	if (sizeof(size_t) > 4u) {
		CHECK(a.draft_block(4, taps_n.data(), static_cast<size_t>(1u) << 33, 3u, nullptr, nullptr,
				    fail_tok, &fail_log, &err) != 0,
		      "n_tap_tokens beyond 32-bit range rejected");
	}
	CHECK(a.kv_len() == 3u, "range rejections leave kv_len unchanged");

	std::vector<int32_t> tok_a, tok_b;
	std::vector<float>   log_a, log_b;
	CHECK(a.draft_block(4, taps_n.data(), 2u, 3u, nullptr, nullptr, tok_a, &log_a, &err) == 0,
	      ("a draft after failures: " + err).c_str());
	CHECK(b.draft_block(4, taps_n.data(), 2u, 3u, nullptr, nullptr, tok_b, &log_b, &err) == 0,
	      "b draft");
	CHECK(tok_a == tok_b && log_a == log_b, "drafts after failed calls match a never-failed runner");
	CHECK(a.kv_len() == 5u && b.kv_len() == 5u, "kv_len advanced identically");

	/* Missing embed / head sources are rejected up front, again without any mutation. */
	DFlash2Weights w = store.weights();
	const std::vector<float> emb = w.embed_tokens_w;
	const std::vector<float> lmh = w.lm_head_w;
	w.embed_tokens_w.clear();
	w.lm_head_w.clear();
	auto embed_cb = [&](const int32_t *toks, size_t count, float *out) {
		for (size_t i = 0u; i < count; i++)
			std::memcpy(out + i * H, emb.data() + static_cast<size_t>(toks[i]) * H, H * sizeof(float));
	};
	auto head_cb = [&](const float *hid, size_t n_rows, float *out) {
		for (size_t r = 0u; r < n_rows; r++) {
			for (uint32_t v = 0u; v < V; v++) {
				double acc = 0.0;
				for (uint32_t h = 0u; h < H; h++)
					acc += static_cast<double>(hid[r * H + h]) *
					       static_cast<double>(lmh[static_cast<size_t>(v) * H + h]);
				out[r * V + v] = static_cast<float>(acc);
			}
		}
	};
	DFlash2CpuRunner c, d;
	CHECK(c.init(cfg, w, &err) == 0 && d.init(cfg, w, &err) == 0, ("sidecar init: " + err).c_str());
	for (uint32_t step = 0u; step < 3u; step++) {
		const std::vector<float> taps = make_det_weights(tap_dim, 10u + step, 0.5f);
		CHECK(c.draft_block(static_cast<int32_t>(step), taps.data(), 1u, step,
				    embed_cb, head_cb, tok, nullptr, &err) == 0, "warm c");
		CHECK(d.draft_block(static_cast<int32_t>(step), taps.data(), 1u, step,
				    embed_cb, head_cb, tok, nullptr, &err) == 0, "warm d");
	}
	CHECK(c.draft_block(4, taps_n.data(), 2u, 3u, nullptr, head_cb, fail_tok, nullptr, &err) != 0,
	      "missing embed source rejected");
	CHECK(c.draft_block(4, taps_n.data(), 2u, 3u, embed_cb, nullptr, fail_tok, nullptr, &err) != 0,
	      "missing head source rejected");
	CHECK(c.kv_len() == 3u, "missing embed/head leave kv_len unchanged");
	CHECK(c.draft_block(4, taps_n.data(), 2u, 3u, embed_cb, head_cb, tok_a, &log_a, &err) == 0 &&
	      d.draft_block(4, taps_n.data(), 2u, 3u, embed_cb, head_cb, tok_b, &log_b, &err) == 0,
	      "callback drafts after failures");
	CHECK(tok_a == tok_b && log_a == log_b, "callback drafts match a never-failed runner");
}

/* Finding 3: init() rejects invalid hyperparameters and mis-sized optional tensors. */
void test_init_validation()
{
	TempDir tmp("initval");
	build_synthetic_dflash2_dir(tmp.path, /*sliding_window=*/6u, /*block_size=*/4u, false);
	DFlash2ModelStore store;
	std::string err;
	CHECK(store.open(tmp.path, &err) == 0, ("open: " + err).c_str());

	struct Case {
		const char *name;
		std::function<void(DFlash2Config &, DFlash2Weights &)> mutate;
	};
	const float nan_f = std::numeric_limits<float>::quiet_NaN();
	const float inf_f = std::numeric_limits<float>::infinity();
	const std::vector<Case> cases = {
		{"fc_b size", [](DFlash2Config &, DFlash2Weights &w) { w.fc_b.assign(31u, 0.0f); }},
		{"q_norm_w size", [](DFlash2Config &, DFlash2Weights &w) { w.layers[0].q_norm_w.assign(7u, 1.0f); }},
		{"k_norm_w size", [](DFlash2Config &, DFlash2Weights &w) { w.layers[1].k_norm_w.pop_back(); }},
		{"q_bias size", [](DFlash2Config &, DFlash2Weights &w) { w.layers[0].q_bias.assign(31u, 0.0f); }},
		{"k_bias size", [](DFlash2Config &, DFlash2Weights &w) { w.layers[0].k_bias.assign(17u, 0.0f); }},
		{"v_bias size", [](DFlash2Config &, DFlash2Weights &w) { w.layers[1].v_bias.assign(15u, 0.0f); }},
		{"o_bias size", [](DFlash2Config &, DFlash2Weights &w) { w.layers[0].o_bias.assign(33u, 0.0f); }},
		{"attn conv projection size", [](DFlash2Config &, DFlash2Weights &w) { w.layers[0].attn_conv_kernel_proj_w.pop_back(); }},
		{"attn conv base size", [](DFlash2Config &, DFlash2Weights &w) { w.layers[0].attn_conv_base_kernel.pop_back(); }},
		{"attn conv base without projection", [](DFlash2Config &, DFlash2Weights &w) { w.layers[1].attn_conv_kernel_proj_w.clear(); }},
		{"mlp conv projection size", [](DFlash2Config &, DFlash2Weights &w) { w.layers[1].mlp_conv_kernel_proj_w.pop_back(); }},
		{"mlp conv base size", [](DFlash2Config &, DFlash2Weights &w) { w.layers[1].mlp_conv_base_kernel.assign(3u, 1.0f); }},
		{"mlp conv projection without base", [](DFlash2Config &, DFlash2Weights &w) { w.layers[0].mlp_conv_base_kernel.clear(); }},
		{"conv_kernel_size above block_size", [](DFlash2Config &c, DFlash2Weights &) { c.conv_kernel_size = 5u; }},
		{"zero conv_group_size", [](DFlash2Config &c, DFlash2Weights &) { c.conv_group_size = 0u; }},
		{"embed_tokens size", [](DFlash2Config &, DFlash2Weights &w) { w.embed_tokens_w.pop_back(); }},
		{"lm_head size", [](DFlash2Config &, DFlash2Weights &w) { w.lm_head_w.pop_back(); }},
		{"negative mask_token_id", [](DFlash2Config &c, DFlash2Weights &) { c.mask_token_id = -1; }},
		{"mask_token_id == vocab_size", [](DFlash2Config &c, DFlash2Weights &) { c.mask_token_id = 16; }},
		{"zero rms_eps", [](DFlash2Config &c, DFlash2Weights &) { c.rms_eps = 0.0f; }},
		{"negative rms_eps", [](DFlash2Config &c, DFlash2Weights &) { c.rms_eps = -1e-6f; }},
		{"NaN rms_eps", [=](DFlash2Config &c, DFlash2Weights &) { c.rms_eps = nan_f; }},
		{"zero rope_theta", [](DFlash2Config &c, DFlash2Weights &) { c.rope_theta = 0.0f; }},
		{"infinite rope_theta", [=](DFlash2Config &c, DFlash2Weights &) { c.rope_theta = inf_f; }},
		{"vocab_size > INT32_MAX", [](DFlash2Config &c, DFlash2Weights &w) {
			 w.embed_tokens_w.clear();
			 w.lm_head_w.clear();
			 w.has_selector = false;
			 c.vocab_size   = 0x80000000u;
		 }},
	};
	for (const Case &tc : cases) {
		DFlash2Config cfg = store.config();
		DFlash2Weights w  = store.weights();
		tc.mutate(cfg, w);
		DFlash2CpuRunner r;
		const int rc = r.init(cfg, w, &err);
		CHECK(rc == -EINVAL, (std::string("init rejects: ") + tc.name).c_str());
		CHECK(!r.is_initialized(), (std::string("runner stays uninitialized: ") + tc.name).c_str());
	}

	/* Correctly sized optional vectors are accepted and drive finite drafts. */
	DFlash2Config cfg = store.config();
	DFlash2Weights w  = store.weights();
	w.fc_b.assign(32u, 0.01f);
	for (DFlash2LayerWeights &lw : w.layers) {
		lw.q_bias.assign(32u, 0.01f);
		lw.k_bias.assign(16u, 0.01f);
		lw.v_bias.assign(16u, 0.01f);
		lw.o_bias.assign(32u, 0.01f);
	}
	DFlash2CpuRunner ok;
	CHECK(ok.init(cfg, w, &err) == 0, ("valid optional tensors accepted: " + err).c_str());
	const size_t tap_dim = cfg.target_layer_ids.size() * cfg.target_hidden_size;
	const std::vector<float> taps = make_det_weights(tap_dim, 5u, 0.5f);
	std::vector<int32_t> tok;
	std::vector<float>   logits;
	CHECK(ok.draft_block(3, taps.data(), 1u, 0u, nullptr, nullptr, tok, &logits, &err) == 0,
	      ("draft with optional tensors: " + err).c_str());
	for (float v : logits)
		CHECK(std::isfinite(v), "logit finite with optional tensors");
}

/* Findings 3 and 4: config.json / store loader hardening. */
void test_config_hardening()
{
	auto parse = [](const std::string &json, DFlash2Config &cfg) {
		JsonValue j;
		std::string e;
		int rc = json_parse(json, j, &e);
		if (rc == 0)
			rc = parse_dflash2_config_json(j, cfg, &e);
		return rc;
	};
	const std::string base_head =
		R"({"architectures":["DFlash2DraftModel"],"hidden_size":64,"intermediate_size":128,)"
		R"("num_hidden_layers":2,"num_attention_heads":4,)";
	const std::string base_tail =
		R"("dflash_config":{"target_layer_ids":[1,3],"mask_token_id":10}})";
	DFlash2Config cfg;

	CHECK(parse(base_head + R"("vocab_size":11,)" + base_tail, cfg) == 0 && cfg.vocab_size == 11u,
	      "mask_token_id < vocab_size accepted");

	const char *bad_extras[] = {
		R"("vocab_size":0,)",
		R"("vocab_size":2147483648,)",
		R"("vocab_size":10,)",
		R"("target_hidden_size":0,)",
		R"("rope_parameters":5,)",
		R"("rope_parameters":[1],)",
		R"("rope_theta":-1.0,)",
		R"("rms_norm_eps":-1e-6,)",
	};
	for (const char *extra : bad_extras) {
		CHECK(parse(base_head + extra + base_tail, cfg) != 0,
		      (std::string("rejected config extra: ") + extra).c_str());
	}

	/* rope_parameters: text_config first, then top-level fallback; non-objects rejected. */
	const std::string dflash_tail = R"("dflash_config":{"target_layer_ids":[1,3],"mask_token_id":10}})";
	const std::string tc_head =
		R"({"architectures":["DFlash2DraftModel"],"text_config":{"hidden_size":64,)"
		R"("intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4)";
	CHECK(parse(tc_head + R"(},"rope_parameters":{"rope_theta":12345.0},)" + dflash_tail, cfg) == 0,
	      "text_config config with top-level rope_parameters parses");
	CHECK(std::fabs(cfg.rope_theta - 12345.0f) < 0.5f,
	      "top-level rope_parameters.rope_theta used when text_config has none");
	CHECK(parse(tc_head + R"(,"rope_parameters":{"rope_theta":777.0}},"rope_parameters":{"rope_theta":12345.0},)" +
			    dflash_tail, cfg) == 0 &&
		      std::fabs(cfg.rope_theta - 777.0f) < 0.5f,
	      "text_config rope_parameters takes precedence over top-level");
	CHECK(parse(tc_head + R"(},"rope_parameters":"yarn",)" + dflash_tail, cfg) != 0,
	      "non-object top-level rope_parameters rejected when text_config exists");
	CHECK(parse(tc_head + R"(,"rope_parameters":7},)" + dflash_tail, cfg) != 0,
	      "non-object text_config rope_parameters rejected");

	/* DFlash2ModelStore::open() applies the same vocab / mask checks. */
	struct StoreCase {
		const char *name;
		const char *from;
		const char *to;
	};
	const StoreCase store_cases[] = {
		{"explicit vocab_size 0", "\"vocab_size\": 16,", "\"vocab_size\": 0,"},
		{"vocab_size > INT32_MAX", "\"vocab_size\": 16,", "\"vocab_size\": 2147483648,"},
		{"mask_token_id >= configured vocab", "\"mask_token_id\": 15,", "\"mask_token_id\": 16,"},
		{"mask_token_id >= tensor-inferred vocab", "\"vocab_size\": 16,\n", ""},
		{"explicit target_hidden_size 0", "\"target_hidden_size\": 24,", "\"target_hidden_size\": 0,"},
	};
	for (const StoreCase &sc : store_cases) {
		TempDir tmp("storecfg");
		build_synthetic_dflash2_dir(tmp.path, 6u, 4u, false);
		std::string err;
		if (std::string(sc.name).find("tensor-inferred") != std::string::npos) {
			CHECK(replace_in_config(tmp.path, sc.from, sc.to), "strip vocab_size");
			CHECK(replace_in_config(tmp.path, "\"mask_token_id\": 15,", "\"mask_token_id\": 16,"),
			      "bump mask_token_id");
		} else {
			CHECK(replace_in_config(tmp.path, sc.from, sc.to), "mutate config.json");
		}
		DFlash2ModelStore store;
		CHECK(store.open(tmp.path, &err) != 0, (std::string("store.open rejects: ") + sc.name).c_str());
	}
}

/* Finding 5: pure sidecar checkpoints need an explicit target_vocab_size. */
void test_sidecar_requires_target_vocab_size()
{
	TempDir tmp("sidecar");
	build_synthetic_dflash2_dir(tmp.path, /*sliding_window=*/6u, /*block_size=*/4u, false,
				    /*sidecar=*/true);
	DFlash2ModelStore store;
	std::string err;
	CHECK(store.open(tmp.path, &err) == 0, ("sidecar open: " + err).c_str());
	CHECK(store.config().vocab_size == 0u, "sidecar store has no vocab_size");
	CHECK(!store.weights().has_selector && store.weights().embed_tokens_w.empty() &&
	      store.weights().lm_head_w.empty(), "sidecar store has no embed/head/selector");

	DFlash2CpuRunner runner;
	CHECK(runner.init(store, &err) == -EINVAL, "init(store) without any vocab source fails fast");
	CHECK(!runner.is_initialized(), "runner stays uninitialized");
	CHECK(runner.init(store, &err, /*target_vocab_size=*/15u) == -EINVAL,
	      "target_vocab_size <= mask_token_id rejected");
	CHECK(runner.init(store.config(), store.weights(), &err) == -EINVAL,
	      "init(cfg, weights) without any vocab source fails fast");

	CHECK(runner.init(store, &err, /*target_vocab_size=*/16u) == 0,
	      ("init(store, target_vocab_size=16): " + err).c_str());
	CHECK(runner.config().vocab_size == 16u, "vocab_size taken from target_vocab_size");

	const uint32_t H = store.config().hidden_size;
	const size_t tap_dim = store.config().target_layer_ids.size() * store.config().target_hidden_size;
	const std::vector<float> taps = make_det_weights(tap_dim, 9u, 0.5f);
	auto embed_cb = [&](const int32_t *, size_t count, float *out) {
		std::fill(out, out + count * H, 0.25f);
	};
	auto head_cb = [&](const float *, size_t n_rows, float *out) {
		std::fill(out, out + n_rows * 16u, 0.0f);
		for (size_t r = 0u; r < n_rows; r++)
			out[r * 16u + 7u + r] = 1.0f;
	};
	std::vector<int32_t> tok;
	CHECK(runner.draft_block(3, taps.data(), 1u, 0u, embed_cb, head_cb, tok, nullptr, &err) == 0,
	      ("sidecar draft_block with callbacks: " + err).c_str());
	CHECK(tok.size() == 3u && tok[0] == 7 && tok[1] == 8 && tok[2] == 9,
	      "sidecar drafts argmax over the target head callback logits");
	CHECK(runner.draft_block(16, taps.data(), 1u, 1u, embed_cb, head_cb, tok, nullptr, &err) != 0,
	      "anchor_token >= target_vocab_size rejected");
}

class TempFile {
public:
	explicit TempFile(std::string p) : path_(std::move(p)) {}
	~TempFile()
	{
		if (!path_.empty())
			unlink(path_.c_str());
	}
	TempFile(const TempFile &) = delete;
	TempFile &operator=(const TempFile &) = delete;
	const std::string &path() const { return path_; }

private:
	std::string path_;
};

/* Checkpoint geometry cut for the 2-layer, d_model 32, 48-token cycle model of tests/mini_gguf.h */
SyntheticTarget cycle_target(const char *layer_ids, uint32_t n_taps)
{
	SyntheticTarget t;
	t.vocab     = 48u;
	t.hidden    = 32u;
	t.layer_ids = layer_ids;
	t.n_taps    = n_taps;
	t.mask_id   = 47;
	return t;
}

struct CpuTarget {
	std::unique_ptr<ModelStore>     store;
	ModelConfig                     cfg;
	std::unique_ptr<ComputeBackend> be;
};

/* A CPU backend that holds the whole cycle model on `slots` slots. */
bool make_cpu_target(const std::string &gguf, uint32_t slots, CpuTarget &t, std::string &err)
{
	if (open_model_store(gguf, t.store, &err) != 0 || !t.store ||
	    t.store->parse_model_config(t.cfg, &err) != 0)
		return false;
	t.be = create_cpu_backend();
	if (!t.be || t.be->load_model(*t.store, t.cfg, 0u, t.cfg.n_layers, true, true) != 0) {
		err = "target load_model failed";
		return false;
	}
	if (t.be->alloc_state_slots(64u, slots) != 0) {
		err = "target alloc_state_slots failed";
		return false;
	}
	return true;
}

/*
 * The backend half of the drafter: tap layers are validated, only a slot-0 forward that spans every tap layer stages
 * rows, commit_dflash2_taps() promotes exactly the staged rows, and the rows are the outputs of the tapped layers (a
 * partial-range forward ending right after layer 0 feeds the drafter the same context as a full forward; tapping layer 1
 * instead gives a different one).
 */
void test_cpu_backend_tap_capture_and_draft()
{
	TempFile gguf(cinder::test_synth::write_cycle_model(961u, 32u, /*with_mtp=*/false, "dflash2_taps"));
	TempDir  both("taps01"), l0("taps0"), l1("taps1");
	build_synthetic_dflash2_dir(both.path, 8u, 8u, false, false, cycle_target("[0, 1]", 2u));
	build_synthetic_dflash2_dir(l0.path, 8u, 8u, false, false, cycle_target("[0]", 1u));
	build_synthetic_dflash2_dir(l1.path, 8u, 8u, false, false, cycle_target("[1]", 1u));

	std::string err;
	CpuTarget   t;
	CHECK(make_cpu_target(gguf.path(), 2u, t, err), ("cycle target: " + err).c_str());
	ComputeBackend &be = *t.be;
	CHECK(t.cfg.n_layers == 2u, "the cycle model has two trunk layers");

	auto forward = [&](uint32_t slot, uint32_t pos, const int32_t *toks, uint32_t n) {
		int rc = be.embed_tokens(toks, n);
		if (rc == 0)
			rc = be.run_layer_range_slot(0u, t.cfg.n_layers, slot, pos, n);
		if (rc == 0)
			rc = be.sync();
		return rc;
	};

	SidecarDrafterHost *host = be.sidecar_drafter_host();
	CHECK(host != nullptr, "CPU backend exposes SidecarDrafterHost");
	SidecarDraftResult res;
	CHECK(host->block_size() == 0u, "no drafter before load");
	CHECK(host->propose(5, 0u, 3u, res, false, &err) == -ENOTSUP && res.tokens.empty(),
	      "drafting without a drafter is -ENOTSUP");
	CHECK(host->load(SidecarDrafterKind::DFlash2, both.path, &err) == 0,
	      ("load drafter: " + err).c_str());
	CHECK(host->block_size() == 8u, "block size of the loaded drafter");

	CHECK(be.set_hidden_tap_layers({0u, 7u}) == -EINVAL, "a layer the backend does not own cannot be tapped");
	CHECK(be.set_hidden_tap_layers({1u, 1u}) == -EINVAL, "duplicate tap layers are refused");
	CHECK(be.set_hidden_tap_layers({0u}) == -EINVAL, "tap layers must equal the drafter's target_layer_ids");
	CHECK(be.set_hidden_tap_layers({0u, 1u}) == 0, "the drafter's own layers are accepted");

	const std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 10};
	CHECK(forward(1u, 0u, prompt.data(), 6u) == 0, "slot-1 forward");
	CHECK(host->commit_taps(nullptr, 1u) == -EINVAL, "a slot > 0 forward stages no taps");
	be.reset_slot(1u);

	CHECK(forward(0u, 0u, prompt.data(), 6u) == 0, "slot-0 forward");
	CHECK(host->commit_taps(nullptr, 7u) == -EINVAL,
	      "cannot commit more rows than the forward staged");
	CHECK(host->commit_taps(nullptr, 6u) == 0, "commit the six staged rows");
	CHECK(host->commit_taps(nullptr, 1u) == -EINVAL, "a commit consumes the staging area");

	CHECK(host->propose(11, 6u, 5u, res, true, &err) == 0, ("draft: " + err).c_str());
	std::vector<int32_t> out = std::move(res.tokens);
	std::vector<float> logits = std::move(res.logits);
	CHECK(out.size() == 5u && logits.size() == 5u * 48u, "drafts and logits are clamped to max_drafts");
	for (int32_t d : out)
		CHECK(d >= 0 && d < 48, "drafted token id inside the vocabulary");
	for (float v : logits)
		CHECK(std::isfinite(v), "draft logits are finite");

	CHECK(be.set_hidden_tap_layers({}) == 0, "switching capture off is always allowed");
	const int32_t next_tok = 11;
	CHECK(forward(0u, 6u, &next_tok, 1u) == 0, "slot-0 forward with capture off");
	CHECK(host->commit_taps(nullptr, 1u) == -EINVAL, "no rows are staged while capture is off");
	CHECK(host->block_size() == 8u, "capture off keeps the drafter loaded");

	/* Rows are the outputs of the tapped layers, wherever the forward ends. */
	auto draft_after = [&](const std::string &ckpt, uint32_t layer_end, std::vector<int32_t> &toks,
			       std::vector<float> &lg) -> bool {
		CpuTarget tt;
		std::string e;
		if (!make_cpu_target(gguf.path(), 1u, tt, e) || !tt.be->sidecar_drafter_host() ||
		    tt.be->sidecar_drafter_host()->load(SidecarDrafterKind::DFlash2, ckpt, &e) != 0)
			return false;
		SidecarDrafterHost *thost = tt.be->sidecar_drafter_host();
		int rc = tt.be->embed_tokens(prompt.data(), 6u);
		if (rc == 0)
			rc = tt.be->run_layer_range_slot(0u, layer_end, 0u, 0u, 6u);
		if (rc == 0)
			rc = tt.be->sync();
		if (rc != 0 || thost->commit_taps(nullptr, 6u) != 0)
			return false;
		SidecarDraftResult r;
		if (thost->propose(11, 6u, 7u, r, true, &e) != 0)
			return false;
		toks = std::move(r.tokens);
		lg = std::move(r.logits);
		return true;
	};
	std::vector<int32_t> tok_full, tok_part, tok_l1;
	std::vector<float>   lg_full, lg_part, lg_l1;
	CHECK(draft_after(l0.path, 2u, tok_full, lg_full), "layer-0 tap over a full forward");
	CHECK(draft_after(l0.path, 1u, tok_part, lg_part), "layer-0 tap over a forward that ends after layer 0");
	CHECK(draft_after(l1.path, 2u, tok_l1, lg_l1), "layer-1 tap over a full forward");
	CHECK(tok_full == tok_part && lg_full == lg_part,
	      "a tap holds the output of its layer whatever follows it in the forward");
	CHECK(lg_full != lg_l1, "tapping layer 1 instead of layer 0 changes the drafter's context");
}

/*
 * CPU backend tap-state lifecycle: partial commits (n < staged), successive commits past staging capacity (backlog
 * trim), position-gap restart, rollback_dflash2_kv, and bit-exact draft logit parity against a fresh DFlash2CpuRunner.
 */
void test_cpu_backend_tap_commit_trim_restart_and_rollback()
{
	TempFile gguf(cinder::test_synth::write_cycle_model(963u, 32u, /*with_mtp=*/false, "dflash2_cpu_state"));
	TempDir  ckpt("cpu_state_d2");
	build_synthetic_dflash2_dir(ckpt.path, 8u, 8u, false, false, cycle_target("[0, 1]", 2u));

	std::string err;
	CpuTarget   t;
	CHECK(make_cpu_target(gguf.path(), 1u, t, err), ("cycle target: " + err).c_str());
	ComputeBackend &be = *t.be;
	SidecarDrafterHost *host = be.sidecar_drafter_host();
	CHECK(host != nullptr, "CPU backend exposes SidecarDrafterHost");
	CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path, &err) == 0,
	      ("load drafter: " + err).c_str());
	CHECK(be.set_hidden_tap_layers({0u, 1u}) == 0, "arm taps");

	auto fwd = [&](uint32_t pos, const std::vector<int32_t> &toks) {
		int rc = be.embed_tokens(toks.data(), static_cast<uint32_t>(toks.size()));
		if (rc == 0)
			rc = be.run_layer_range_slot(0u, t.cfg.n_layers, 0u, pos, static_cast<uint32_t>(toks.size()));
		if (rc == 0)
			rc = be.sync();
		return rc;
	};

	/* Prefill 6 tokens, commit all 6; then stage 5 verify tokens and commit only 3 (partial commit). */
	const std::vector<int32_t> p0 = {5, 6, 7, 8, 9, 10};
	const std::vector<int32_t> v1 = {11, 12, 13, 14, 15};
	CHECK(fwd(0u, p0) == 0 && host->commit_taps(nullptr, 6u) == 0, "commit initial 6 rows");
	CHECK(fwd(6u, v1) == 0 && host->commit_taps(nullptr, 3u) == 0,
	      "partial commit 3 of 5 staged rows");

	SidecarDraftResult res_part;
	CHECK(host->propose(14, 9u, 4u, res_part, true, &err) == 0,
	      ("draft after partial commit: " + err).c_str());
	std::vector<int32_t> d_part = std::move(res_part.tokens);
	std::vector<float> lg_part = std::move(res_part.logits);

	/* A fresh backend that ran exactly the 9 committed tokens [5..13] must produce bit-identical logits. */
	CpuTarget t_ref;
	CHECK(make_cpu_target(gguf.path(), 1u, t_ref, err), ("ref target: " + err).c_str());
	SidecarDrafterHost *ref_host = t_ref.be->sidecar_drafter_host();
	CHECK(ref_host != nullptr &&
	              ref_host->load(SidecarDrafterKind::DFlash2, ckpt.path, &err) == 0,
	      "ref load drafter");
	CHECK(t_ref.be->set_hidden_tap_layers({0u, 1u}) == 0, "ref arm taps");
	const std::vector<int32_t> exact9 = {5, 6, 7, 8, 9, 10, 11, 12, 13};
	CHECK(t_ref.be->embed_tokens(exact9.data(), 9u) == 0 &&
	              t_ref.be->run_layer_range_slot(0u, t_ref.cfg.n_layers, 0u, 0u, 9u) == 0 &&
	              t_ref.be->sync() == 0 && ref_host->commit_taps(nullptr, 9u) == 0,
	      "ref forward + commit exact 9 rows");
	SidecarDraftResult res_ref;
	CHECK(ref_host->propose(14, 9u, 4u, res_ref, true, &err) == 0, "ref draft");
	CHECK(d_part == res_ref.tokens && lg_part == res_ref.logits,
	      "partial commit (3 of 5 staged) produces bit-identical draft logits to a fresh "
	      "9-token run");

	/* Rollback back to 6 must reproduce a 6-token draft; rolling forward past 6 is -ERANGE. */
	CHECK(host->rollback_kv(12u, &err) == -ERANGE,
	      "rollback past committed end returns -ERANGE");
	CHECK(host->rollback_kv(6u, &err) == 0, "rollback to 6 succeeds");
	SidecarDraftResult res_rb, res_rb_ref;
	CHECK(host->propose(11, 6u, 4u, res_rb, true, &err) == 0, "draft after rollback to 6");
	CHECK(ref_host->rollback_kv(6u, &err) == 0 &&
	              ref_host->propose(11, 6u, 4u, res_rb_ref, true, &err) == 0,
	      "ref rollback to 6 and draft");
	CHECK(res_rb.tokens == res_rb_ref.tokens && res_rb.logits == res_rb_ref.logits,
	      "rollback_kv matches bit-for-bit across backends");

	/* Position-gap restart (draft at pos=20 after committed pos=6) restarts context cleanly. */
	SidecarDraftResult res_gap;
	CHECK(host->propose(11, 20u, 4u, res_gap, true, &err) == 0,
	      "draft after position-gap restart");
	CHECK(res_gap.tokens.size() == 4u && res_gap.logits != res_rb.logits,
	      "position-gap restart drops stale context");

	/* Push past staging capacity (sliding_window=8, block_size=8 => cap=16) without drafting to hit backlog trim. */
	be.reset_slot(0u);
	CHECK(host->reset_state() == 0, "reset drafter state");
	const std::vector<int32_t> chunk8 = {5, 6, 7, 8, 9, 10, 11, 12};
	for (uint32_t c = 0u; c < 3u; c++) {
		CHECK(fwd(c * 8u, chunk8) == 0 && host->commit_taps(nullptr, 8u) == 0,
		      "commit 8-row chunk past capacity");
	}
	SidecarDraftResult res_trim;
	CHECK(host->propose(13, 24u, 4u, res_trim, true, &err) == 0, "draft after backlog trim");
	CHECK(res_trim.tokens.size() == 4u && res_trim.logits.size() == 4u * 48u,
	      "backlog trim produces valid draft");
}

EngineOptions d2_engine_opts(const std::string &model, const std::string &ckpt)
{
	EngineOptions o{};
	o.mode               = ExecMode::Speculative;
	o.draft_mode         = DraftMode::DFlash2;
	o.model_path         = model;
	o.dflash2_model_path = ckpt;
	o.target_gpu         = GpuChoice::Cpu;
	o.draft_gpu          = GpuChoice::Cpu;
	o.draft_tokens       = 4u;
	o.draft_tokens_explicit = true;
	o.context_len        = 64u;
	o.prefill_chunk      = 8u;
	o.temperature        = 0.0f;
	o.max_batch_size     = 1u;
	o.prefix_cache_slots = 0u;
	return o;
}

/* Submit one request and step the engine until it finishes; returns its completion code (-EIO if it never did). */
int run_request(DualGpuEngine &eng, const std::vector<int32_t> &prompt, uint32_t max_tokens, uint32_t ckpt_pos,
		RunStats &st)
{
	bool done   = false;
	int  rc_out = -EIO;
	BatchSubmitItem item{};
	item.req.prompt_ids            = prompt;
	item.req.max_tokens            = max_tokens;
	item.req.prefix_checkpoint_pos = ckpt_pos;
	item.on_done = [&](int rc, const RunStats &s, const std::string &) {
		rc_out = rc;
		st     = s;
		done   = true;
	};
	const int src = eng.submit_batch_request(std::move(item));
	if (src != 0)
		return src;
	std::string err;
	uint32_t    guard = 0u;
	while (eng.step_batch(&err) && guard++ < 512u) {}
	return done ? rc_out : -EIO;
}

/* One full turn of the 32-token cycle plus the start of the next one: the target continues with token 14. */
std::vector<int32_t> cycle_prompt()
{
	std::vector<int32_t> p;
	for (int32_t t = 5; t < 37; t++)
		p.push_back(t);
	for (int32_t t = 5; t < 14; t++)
		p.push_back(t);
	return p;
}

RunStats single_cpu_reference(const std::string &model, const std::vector<int32_t> &prompt, uint32_t max_tokens)
{
	EngineOptions ro = d2_engine_opts(model, "");
	ro.mode          = ExecMode::SingleCpu;
	ro.draft_mode    = DraftMode::External;
	DualGpuEngine eng;
	std::string   err;
	RunStats      ref{};
	if (eng.init(ro, &err) != 0 || eng.generate(prompt, max_tokens, ref, nullptr, &err) != 0) {
		std::fprintf(stderr, "[FAIL] single-cpu reference failed: %s\n", err.c_str());
		g_fails++;
	}
	return ref;
}

/*
 * DualGpuEngine solo speculative decoding with the DFlash2 drafter on the target's own (CPU) backend must reproduce the
 * single-backend greedy decode token for token: the drafter only proposes, the target verifies. Three drafting setups:
 * the drafter alone (every random draft is rejected), the prompt-copy lookup that only extends agreeing drafts, and the
 * lookup that replaces the drafts whenever it is longer (its 16-token window is accepted in one verify pass).
 */
void test_engine_matches_single_cpu_with_and_without_prompt_copy()
{
	TempFile gguf(cinder::test_synth::write_cycle_model(962u, 32u, /*with_mtp=*/false, "dflash2_e2e"));
	TempDir  ckpt("e2e");
	build_synthetic_dflash2_dir(ckpt.path, 8u, 8u, false, false, cycle_target("[0, 1]", 2u));

	const std::vector<int32_t> prompt = cycle_prompt();
	constexpr uint32_t kMaxTokens = 20u;
	const RunStats ref = single_cpu_reference(gguf.path(), prompt, kMaxTokens);
	CHECK(ref.generated_ids.size() == kMaxTokens && ref.generated_ids[0] == 14 && ref.generated_ids[1] == 15,
	      "the cycle model must keep walking the cycle from the prompt's last token");

	struct Case {
		const char *name;
		bool        copy;
		uint32_t    agree;
	};
	const Case cases[] = {{"drafter only", false, 1u}, {"copy extends agreeing drafts", true, 1u},
			      {"copy replaces drafts", true, 0u}};
	for (const Case &c : cases) {
		EngineOptions o = d2_engine_opts(gguf.path(), ckpt.path);
		o.hybrid_draft.enable_prompt_copy = c.copy;
		o.hybrid_draft.copy_agree_tokens  = c.agree;
		DualGpuEngine eng;
		std::string   err;
		CHECK(eng.init(o, &err) == 0, (std::string(c.name) + ": init: " + err).c_str());
		RunStats st{};
		CHECK(run_request(eng, prompt, kMaxTokens, 0u, st) == 0, (std::string(c.name) + ": request").c_str());
		CHECK(st.generated_ids == ref.generated_ids,
		      (std::string(c.name) + ": tokens must match the single-backend greedy decode").c_str());
		CHECK(st.spec_rounds > 0u && st.spec_drafted > 0u,
		      (std::string(c.name) + ": the drafter must have run").c_str());
		if (!c.copy) {
			CHECK(st.spec_drafted <= o.draft_tokens * st.spec_rounds,
			      "without prompt copy no verify pass is wider than draft_tokens");
		}
		if (c.copy && c.agree == 0u) {
			CHECK(st.spec_drafted > o.draft_tokens * st.spec_rounds &&
			      st.spec_accepted > o.draft_tokens * st.spec_rounds,
			      "the prompt-copy window must widen a round beyond draft_tokens and be accepted");
		}
	}
}

/*
 * A request whose prefix is restored from the PrefixCache has no drafter taps for the restored tokens: the drafter
 * restarts its context at the first computed position, the prompt-copy lookup still sees the restored tokens, and the
 * output stays exact.
 */
void test_engine_prefix_restore_keeps_drafting_exact()
{
	TempFile gguf(cinder::test_synth::write_cycle_model(963u, 32u, /*with_mtp=*/false, "dflash2_restore"));
	TempDir  ckpt("restore");
	build_synthetic_dflash2_dir(ckpt.path, 8u, 8u, false, false, cycle_target("[0, 1]", 2u));

	const std::vector<int32_t> prompt = cycle_prompt();
	constexpr uint32_t kMaxTokens = 20u;
	const RunStats ref = single_cpu_reference(gguf.path(), prompt, kMaxTokens);

	EngineOptions o = d2_engine_opts(gguf.path(), ckpt.path);
	o.hybrid_draft.copy_agree_tokens = 0u;
	o.prefix_cache_slots             = 4u;
	o.prefix_cache_mb                = 16u;
	DualGpuEngine eng;
	std::string   err;
	CHECK(eng.init(o, &err) == 0, ("init: " + err).c_str());

	RunStats cold{}, hit{};
	CHECK(run_request(eng, prompt, kMaxTokens, 36u, cold) == 0, "cold request");
	CHECK(!cold.prefix_cache_hit && cold.generated_ids == ref.generated_ids, "cold request matches single-cpu");
	CHECK(run_request(eng, prompt, kMaxTokens, 0u, hit) == 0, "restored request");
	CHECK(hit.prefix_cache_hit && hit.cached_prompt_tokens == 36u, "the 36-token checkpoint is restored");
	CHECK(hit.generated_ids == ref.generated_ids, "restored request matches single-cpu");
	CHECK(hit.spec_rounds > 0u && hit.spec_drafted > o.draft_tokens * hit.spec_rounds,
	      "the prompt-copy lookup still sees the restored tokens");
}

/*
 * A second request arriving while the first one decodes in solo speculative mode switches slot 0 to batched decode
 * (the drafter's taps are switched off). Both requests stay exact, and once the engine is solo again the next request
 * arms the drafter afresh.
 */
void test_engine_option2_switch_keeps_requests_exact()
{
	TempFile gguf(cinder::test_synth::write_cycle_model(964u, 32u, /*with_mtp=*/false, "dflash2_switch"));
	TempDir  ckpt("switch");
	build_synthetic_dflash2_dir(ckpt.path, 8u, 8u, false, false, cycle_target("[0, 1]", 2u));

	const std::vector<int32_t> prompt_a = cycle_prompt();
	std::vector<int32_t>       prompt_b;
	for (int32_t t = 12; t < 26; t++)
		prompt_b.push_back(t);
	constexpr uint32_t kMaxTokens = 20u;
	const RunStats ref_a = single_cpu_reference(gguf.path(), prompt_a, kMaxTokens);
	const RunStats ref_b = single_cpu_reference(gguf.path(), prompt_b, kMaxTokens);

	EngineOptions o = d2_engine_opts(gguf.path(), ckpt.path);
	o.max_batch_size                 = 2u;
	o.hybrid_draft.copy_agree_tokens = 0u;
	DualGpuEngine eng;
	std::string   err;
	CHECK(eng.init(o, &err) == 0, ("init: " + err).c_str());

	RunStats st_a{}, st_b{};
	bool     done_a = false, done_b = false;
	uint32_t a_tokens = 0u;
	BatchSubmitItem ia{}, ib{};
	ia.req.prompt_ids = prompt_a;
	ia.req.max_tokens = kMaxTokens;
	ia.on_token       = [&](int32_t, const std::string &) { a_tokens++; };
	ia.on_done        = [&](int rc, const RunStats &s, const std::string &) {
		CHECK(rc == 0, "request A rc");
		st_a   = s;
		done_a = true;
	};
	ib.req.prompt_ids = prompt_b;
	ib.req.max_tokens = kMaxTokens;
	ib.on_done        = [&](int rc, const RunStats &s, const std::string &) {
		CHECK(rc == 0, "request B rc");
		st_b   = s;
		done_b = true;
	};
	CHECK(eng.submit_batch_request(std::move(ia)) == 0, "submit A");
	uint32_t guard = 0u;
	while (a_tokens < 3u && !done_a && eng.step_batch(&err) && guard++ < 64u) {}
	CHECK(a_tokens >= 3u && !done_a, "A is decoding in solo speculative mode when B arrives");
	CHECK(eng.batch_status().spec_mode_active, "A runs speculative rounds before B arrives");
	CHECK(eng.submit_batch_request(std::move(ib)) == 0, "submit B");
	while (eng.step_batch(&err) && guard++ < 512u) {}
	CHECK(done_a && done_b, "both requests finish");
	CHECK(st_a.generated_ids == ref_a.generated_ids, "A matches single-cpu across the speculative -> batched switch");
	CHECK(st_b.generated_ids == ref_b.generated_ids, "B matches single-cpu");
	CHECK(st_a.spec_rounds > 0u && st_b.spec_drafted == 0u, "A drafted before the switch, B never did");

	RunStats st_c{};
	CHECK(run_request(eng, prompt_a, kMaxTokens, 0u, st_c) == 0, "request C");
	CHECK(st_c.generated_ids == ref_a.generated_ids, "C matches single-cpu");
	CHECK(st_c.spec_rounds > 0u, "a solo request after the switch drafts again");
}

/*
 * Temperature sampling stays exact in distribution because a DFlash2 draft is a point mass; here it must run to
 * completion and be reproducible for a fixed seed.
 */
void test_engine_stochastic_sampling_is_reproducible()
{
	TempFile gguf(cinder::test_synth::write_cycle_model(965u, 32u, /*with_mtp=*/false, "dflash2_sample"));
	TempDir  ckpt("sample");
	build_synthetic_dflash2_dir(ckpt.path, 8u, 8u, false, false, cycle_target("[0, 1]", 2u));

	EngineOptions o = d2_engine_opts(gguf.path(), ckpt.path);
	o.temperature = 1.0f;
	o.top_k       = 8u;
	o.seed        = 1234u;
	RunStats runs[2]{};
	for (RunStats &st : runs) {
		DualGpuEngine eng;
		std::string   err;
		CHECK(eng.init(o, &err) == 0, ("init: " + err).c_str());
		CHECK(run_request(eng, cycle_prompt(), 20u, 0u, st) == 0, "sampled request");
	}
	CHECK(runs[0].spec_rounds > 0u && runs[0].generated_ids.size() == 20u, "sampled request drafted and finished");
	CHECK(runs[0].generated_ids == runs[1].generated_ids, "a fixed seed reproduces the sampled tokens");
	for (int32_t id : runs[0].generated_ids)
		CHECK(id >= 0 && id < 48, "sampled token id inside the vocabulary");
}

/* A drafter that cannot be used is refused at init(), and the engine object stays reusable. */
void test_engine_init_validation()
{
	TempFile gguf(cinder::test_synth::write_cycle_model(966u, 32u, /*with_mtp=*/false, "dflash2_init"));
	TempDir  good("init_good"), wide("init_wide"), badlayer("init_layer");
	build_synthetic_dflash2_dir(good.path, 8u, 8u, false, false, cycle_target("[0, 1]", 2u));
	SyntheticTarget wrong_width = cycle_target("[0, 1]", 2u);
	wrong_width.hidden          = 24u;
	build_synthetic_dflash2_dir(wide.path, 8u, 8u, false, false, wrong_width);
	build_synthetic_dflash2_dir(badlayer.path, 8u, 8u, false, false, cycle_target("[0, 5]", 2u));

	DualGpuEngine eng;
	std::string   err;

	EngineOptions o = d2_engine_opts(gguf.path(), good.path);
	o.dflash2_model_path.clear();
	CHECK(eng.init(o, &err) == -EINVAL && err.find("--dflash2-model") != std::string::npos,
	      "dflash2 mode needs a checkpoint directory");

	o = d2_engine_opts(gguf.path(), good.path);
	o.draft_gpu = GpuChoice::Hip;
	CHECK(eng.init(o, &err) == -ENOTSUP && err.find("--draft-gpu") != std::string::npos,
	      "the drafter must run on the target GPU");

	o = d2_engine_opts(gguf.path(), "/nonexistent/dflash2");
	CHECK(eng.init(o, &err) != 0 && !err.empty(), "a missing checkpoint directory is refused");

	o = d2_engine_opts(gguf.path(), wide.path);
	CHECK(eng.init(o, &err) == -EINVAL && err.find("target_hidden_size") != std::string::npos,
	      "a checkpoint cut for another residual width is refused");

	o = d2_engine_opts(gguf.path(), badlayer.path);
	CHECK(eng.init(o, &err) == -EINVAL && err.find("layer") != std::string::npos,
	      "a checkpoint tapping a layer the target lacks is refused");

	o = d2_engine_opts(gguf.path(), good.path);
	CHECK(eng.init(o, &err) == 0, ("a valid checkpoint still initialises after the refusals: " + err).c_str());
	RunStats st{};
	CHECK(run_request(eng, cycle_prompt(), 4u, 0u, st) == 0 && st.generated_ids.size() == 4u,
	      "the re-initialised engine serves a request");
}

/* ---- DFlashGroupedConv ------------------------------------------------------------------------------------------ */

bool close_to(double got, double want, double tol)
{
	return std::fabs(got - want) <= tol * (1.0 + std::fabs(want));
}

/*
 * The linear two-sided DFlashGroupedConv written out from modeling_dflash2.py: kernel_projection(x_in) reshaped to
 * [rows, 2, taps, groups], and per side out[t, c] = sum_{tap <= t} (base[side, tap, c] + delta[t, tap, c / group_size])
 * * x[t - tap, c].
 */
void test_conv_matches_textbook_formula()
{
	struct Geometry {
		uint32_t rows, hidden, group_size, taps;
	};
	const Geometry geos[] = {{5u, 12u, 4u, 3u}, {4u, 10u, 4u, 2u} /* ragged last group */, {3u, 8u, 8u, 1u},
				 {6u, 6u, 2u, 6u}};
	uint32_t seed = 40u;
	for (const Geometry &g : geos) {
		const size_t   H      = g.hidden;
		const uint32_t groups = (g.hidden + g.group_size - 1u) / g.group_size;
		const std::vector<float> x_in  = make_det_weights(g.rows * H, seed++, 1.0f);
		const std::vector<float> x_out = make_det_weights(g.rows * H, seed++, 1.0f);
		const std::vector<float> base  = make_det_weights(2u * g.taps * H, seed++, 1.0f);
		const std::vector<float> proj  = make_det_weights(2u * g.taps * groups * H, seed++, 0.5f);

		std::vector<float> coeffs(static_cast<size_t>(g.rows) * 2u * g.taps * groups, 0.0f);
		dflash2_conv_coefficients(x_in.data(), g.rows, g.hidden, g.taps, groups, proj.data(), coeffs.data());
		for (uint32_t r = 0u; r < g.rows; r++) {
			for (uint32_t s = 0u; s < 2u; s++) {
				for (uint32_t k = 0u; k < g.taps; k++) {
					for (uint32_t gi = 0u; gi < groups; gi++) {
						const size_t row = (static_cast<size_t>(s) * g.taps + k) * groups + gi;
						double want = 0.0;
						for (size_t h = 0u; h < H; h++)
							want += static_cast<double>(proj[row * H + h]) * static_cast<double>(x_in[r * H + h]);
						const size_t at = ((static_cast<size_t>(r) * 2u + s) * g.taps + k) * groups + gi;
						CHECK(close_to(coeffs[at], want, 1e-5),
						      "kernel_projection output is laid out [row][side][tap][group]");
					}
				}
			}
		}

		for (uint32_t side = 0u; side < 2u; side++) {
			std::vector<float> out(static_cast<size_t>(g.rows) * H, 0.0f);
			dflash2_conv_apply(x_out.data(), g.rows, g.hidden, g.group_size, g.taps, base.data(), coeffs.data(),
					   side, out.data());
			for (uint32_t t = 0u; t < g.rows; t++) {
				for (uint32_t c = 0u; c < g.hidden; c++) {
					double want = 0.0;
					for (uint32_t tap = 0u; tap < g.taps && tap <= t; tap++) {
						const double kernel =
							static_cast<double>(base[(static_cast<size_t>(side) * g.taps + tap) * H + c]) +
							static_cast<double>(
								coeffs[((static_cast<size_t>(t) * 2u + side) * g.taps + tap) * groups +
								       c / g.group_size]);
						want += kernel * static_cast<double>(x_out[(t - tap) * H + c]);
					}
					CHECK(close_to(out[t * H + c], want, 1e-5),
					      "conv output is sum_tap (base + delta) * x[t - tap] per group-shared delta");
				}
			}
		}
	}
}

void test_conv_clips_at_the_block_start_and_identity_is_a_no_op()
{
	constexpr uint32_t kRows = 3u, kHidden = 4u, kGroup = 2u, kTaps = 3u, kGroups = 2u;
	const std::vector<float> x = make_det_weights(kRows * kHidden, 61u, 1.0f);

	/* Tap 0 weighs 0.5, taps 1 and 2 weigh 1000 and 2000, every delta is 0: nothing may be read ahead of row 0. */
	std::vector<float> base(2u * kTaps * kHidden, 0.0f);
	for (uint32_t s = 0u; s < 2u; s++) {
		for (uint32_t k = 0u; k < kTaps; k++) {
			for (uint32_t c = 0u; c < kHidden; c++)
				base[(s * kTaps + k) * kHidden + c] = (k == 0u) ? 0.5f : 1000.0f * static_cast<float>(k);
		}
	}
	const std::vector<float> no_delta(kRows * 2u * kTaps * kGroups, 0.0f);
	for (uint32_t side = 0u; side < 2u; side++) {
		std::vector<float> out(kRows * kHidden, 0.0f);
		dflash2_conv_apply(x.data(), kRows, kHidden, kGroup, kTaps, base.data(), no_delta.data(), side, out.data());
		for (uint32_t c = 0u; c < kHidden; c++) {
			const double x0 = x[0u * kHidden + c], x1 = x[1u * kHidden + c], x2 = x[2u * kHidden + c];
			CHECK(close_to(out[0u * kHidden + c], 0.5 * x0, 1e-6),
			      "row 0 sees tap 0 only: taps do not cross the block start");
			CHECK(close_to(out[1u * kHidden + c], 0.5 * x1 + 1000.0 * x0, 1e-6), "row 1 sees taps 0 and 1");
			CHECK(close_to(out[2u * kHidden + c], 0.5 * x2 + 1000.0 * x1 + 2000.0 * x0, 1e-6),
			      "row 2 sees all three taps");
		}
	}

	/* Identity initialisation: tap 0 of both sides is 1, every other tap and the projection are 0. */
	std::vector<float> ident(2u * kTaps * kHidden, 0.0f);
	for (uint32_t s = 0u; s < 2u; s++) {
		for (uint32_t c = 0u; c < kHidden; c++)
			ident[(s * kTaps) * kHidden + c] = 1.0f;
	}
	std::vector<float> zero_proj(2u * kTaps * kGroups * kHidden, 0.0f);
	std::vector<float> coeffs(kRows * 2u * kTaps * kGroups, 1.0f);
	dflash2_conv_coefficients(x.data(), kRows, kHidden, kTaps, kGroups, zero_proj.data(), coeffs.data());
	for (float v : coeffs)
		CHECK(v == 0.0f, "a zero kernel_projection yields no deltas");
	for (uint32_t side = 0u; side < 2u; side++) {
		std::vector<float> out(kRows * kHidden, -1.0f);
		dflash2_conv_apply(x.data(), kRows, kHidden, kGroup, kTaps, ident.data(), coeffs.data(), side, out.data());
		CHECK(out == x, "the identity-initialised conv hands both sides their input back");
	}

	/* Deltas of side 1 never reach side 0: only the side-1 rows of the projection are non-zero here. */
	for (uint32_t row = kTaps * kGroups; row < 2u * kTaps * kGroups; row++) {
		for (uint32_t h = 0u; h < kHidden; h++)
			zero_proj[static_cast<size_t>(row) * kHidden + h] = 0.7f;
	}
	dflash2_conv_coefficients(x.data(), kRows, kHidden, kTaps, kGroups, zero_proj.data(), coeffs.data());
	std::vector<float> side0(kRows * kHidden, 0.0f), side1(kRows * kHidden, 0.0f);
	dflash2_conv_apply(x.data(), kRows, kHidden, kGroup, kTaps, ident.data(), coeffs.data(), 0u, side0.data());
	dflash2_conv_apply(x.data(), kRows, kHidden, kGroup, kTaps, ident.data(), coeffs.data(), 1u, side1.data());
	CHECK(side0 == x, "side 0 ignores the side-1 deltas");
	CHECK(side1 != x, "side 1 applies its own deltas");
}

/* ---- Textbook DFlash2 layer ------------------------------------------------------------------------------------- */

using Dbl = std::vector<double>;

Dbl matmul_t(const Dbl &x, size_t rows, size_t in, const std::vector<float> &w, size_t out)
{
	Dbl y(rows * out, 0.0);
	for (size_t r = 0u; r < rows; r++) {
		for (size_t o = 0u; o < out; o++) {
			double acc = 0.0;
			for (size_t i = 0u; i < in; i++)
				acc += x[r * in + i] * static_cast<double>(w[o * in + i]);
			y[r * out + o] = acc;
		}
	}
	return y;
}

Dbl rmsnorm_d(const Dbl &x, size_t rows, size_t d, const std::vector<float> &w, double eps)
{
	Dbl y(x.size(), 0.0);
	for (size_t r = 0u; r < rows; r++) {
		double ss = 0.0;
		for (size_t i = 0u; i < d; i++)
			ss += x[r * d + i] * x[r * d + i];
		const double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) + eps);
		for (size_t i = 0u; i < d; i++)
			y[r * d + i] = x[r * d + i] * inv * static_cast<double>(w[i]);
	}
	return y;
}

void rope_d(double *v, size_t hd, size_t pos, double theta)
{
	for (size_t i = 0u; i < hd / 2u; i++) {
		const double freq = std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(hd));
		const double ang  = static_cast<double>(pos) * freq;
		const double c = std::cos(ang), s = std::sin(ang);
		const double x0 = v[i], x1 = v[i + hd / 2u];
		v[i]            = x0 * c - x1 * s;
		v[i + hd / 2u]  = x0 * s + x1 * c;
	}
}

/* DFlashGroupedConv._convolve of one block: coeff is [rows][2][taps][groups], taps clipped at the block start. */
Dbl conv_d(const Dbl &x, size_t rows, size_t H, size_t group_size, size_t taps, const std::vector<float> &base,
	   const Dbl &coeff, size_t side)
{
	const size_t groups = H / group_size;
	Dbl out(rows * H, 0.0);
	for (size_t t = 0u; t < rows; t++) {
		for (size_t c = 0u; c < H; c++) {
			for (size_t tap = 0u; tap < taps; tap++) {
				if (tap > t)
					break;
				out[t * H + c] += (static_cast<double>(base[(side * taps + tap) * H + c]) +
						   coeff[((t * 2u + side) * taps + tap) * groups + c / group_size]) *
						  x[(t - tap) * H + c];
			}
		}
	}
	return out;
}

/*
 * One DFlash2 draft pass in double precision, written from modeling_dflash2.py rather than from the runner: fused and
 * normalized context taps, then per layer norm -> conv.prepare -> attention (context + block, bidirectional or
 * causal within the block) -> conv.finish -> residual, norm -> conv.prepare -> SwiGLU -> conv.finish -> residual, the
 * final norm and the head over block rows 1 .. B - 1. The context fits the window and the runner is fresh, so tap row p
 * sits at position p and the block starts at `pos`.
 */
Dbl oracle_draft_logits(const DFlash2Config &cfg,
			const DFlash2Weights &w,
			const std::vector<float> &lm_head,
			const Dbl &block_emb,
			const std::vector<float> &taps,
			size_t n_ctx,
			size_t pos)
{
	const size_t B = cfg.block_size, H = cfg.hidden_size, I = cfg.intermediate_size;
	const size_t n_head = cfg.num_attn_heads, n_kv = cfg.num_kv_heads, hd = cfg.head_dim;
	const size_t gqa = n_head / n_kv, q_dim = n_head * hd, kv_dim = n_kv * hd, V = cfg.vocab_size;
	const size_t conv_taps = cfg.conv_kernel_size, conv_groups = H / cfg.conv_group_size;
	const size_t fc_in = cfg.target_layer_ids.size() * w.target_hidden_size;
	const double eps = cfg.rms_eps, theta = cfg.rope_theta;

	Dbl ctx = matmul_t(Dbl(taps.begin(), taps.end()), n_ctx, fc_in, w.fc_w, H);
	ctx     = rmsnorm_d(ctx, n_ctx, H, w.hidden_norm_w, eps);

	Dbl x = block_emb;
	for (const DFlash2LayerWeights &lw : w.layers) {
		Dbl k_ctx = matmul_t(ctx, n_ctx, H, lw.k_proj_w, kv_dim);
		Dbl v_ctx = matmul_t(ctx, n_ctx, H, lw.v_proj_w, kv_dim);
		for (size_t p = 0u; p < n_ctx; p++) {
			for (size_t kh = 0u; kh < n_kv; kh++) {
				double *kp = &k_ctx[p * kv_dim + kh * hd];
				if (!lw.k_norm_w.empty()) {
					Dbl tmp(kp, kp + hd);
					tmp = rmsnorm_d(tmp, 1u, hd, lw.k_norm_w, eps);
					std::copy(tmp.begin(), tmp.end(), kp);
				}
				rope_d(kp, hd, p, theta);
			}
		}

		Dbl h = rmsnorm_d(x, B, H, lw.input_layernorm_w, eps);
		const bool attn_conv = !lw.attn_conv_kernel_proj_w.empty();
		Dbl coeff;
		if (attn_conv) {
			coeff = matmul_t(h, B, H, lw.attn_conv_kernel_proj_w, 2u * conv_taps * conv_groups);
			h     = conv_d(h, B, H, cfg.conv_group_size, conv_taps, lw.attn_conv_base_kernel, coeff, 0u);
		}
		Dbl q = matmul_t(h, B, H, lw.q_proj_w, q_dim);
		Dbl k = matmul_t(h, B, H, lw.k_proj_w, kv_dim);
		Dbl v = matmul_t(h, B, H, lw.v_proj_w, kv_dim);
		for (size_t b = 0u; b < B; b++) {
			for (size_t qh = 0u; qh < n_head; qh++) {
				double *qp = &q[b * q_dim + qh * hd];
				if (!lw.q_norm_w.empty()) {
					Dbl tmp(qp, qp + hd);
					tmp = rmsnorm_d(tmp, 1u, hd, lw.q_norm_w, eps);
					std::copy(tmp.begin(), tmp.end(), qp);
				}
				rope_d(qp, hd, pos + b, theta);
			}
			for (size_t kh = 0u; kh < n_kv; kh++) {
				double *kp = &k[b * kv_dim + kh * hd];
				if (!lw.k_norm_w.empty()) {
					Dbl tmp(kp, kp + hd);
					tmp = rmsnorm_d(tmp, 1u, hd, lw.k_norm_w, eps);
					std::copy(tmp.begin(), tmp.end(), kp);
				}
				rope_d(kp, hd, pos + b, theta);
			}
		}

		Dbl attn(B * q_dim, 0.0);
		for (size_t b = 0u; b < B; b++) {
			const size_t sw = cfg.sliding_window;
			const size_t ctx_start = (sw > 0u && n_ctx + b + 1u > sw)
							 ? std::min(n_ctx, n_ctx + b + 1u - sw)
							 : 0u;
			const size_t row_ctx  = n_ctx - ctx_start;
			const size_t blk_keys = cfg.is_causal ? b + 1u : B;
			for (size_t qh = 0u; qh < n_head; qh++) {
				const size_t kh = qh / gqa;
				Dbl score(row_ctx + blk_keys, 0.0);
				double mx = -1e300;
				for (size_t j = 0u; j < row_ctx + blk_keys; j++) {
					const double *kp = (j < row_ctx) ? &k_ctx[(ctx_start + j) * kv_dim + kh * hd]
									 : &k[(j - row_ctx) * kv_dim + kh * hd];
					double dot = 0.0;
					for (size_t d = 0u; d < hd; d++)
						dot += q[b * q_dim + qh * hd + d] * kp[d];
					score[j] = dot / std::sqrt(static_cast<double>(hd));
					mx       = std::max(mx, score[j]);
				}
				double sum = 0.0;
				for (double &s : score) {
					s = std::exp(s - mx);
					sum += s;
				}
				for (size_t j = 0u; j < row_ctx + blk_keys; j++) {
					const double *vp = (j < row_ctx) ? &v_ctx[(ctx_start + j) * kv_dim + kh * hd]
									 : &v[(j - row_ctx) * kv_dim + kh * hd];
					for (size_t d = 0u; d < hd; d++)
						attn[b * q_dim + qh * hd + d] += score[j] / sum * vp[d];
				}
			}
		}
		Dbl o = matmul_t(attn, B, q_dim, lw.o_proj_w, H);
		if (attn_conv)
			o = conv_d(o, B, H, cfg.conv_group_size, conv_taps, lw.attn_conv_base_kernel, coeff, 1u);
		for (size_t i = 0u; i < x.size(); i++)
			x[i] += o[i];

		h = rmsnorm_d(x, B, H, lw.post_attention_layernorm_w, eps);
		const bool mlp_conv = !lw.mlp_conv_kernel_proj_w.empty();
		if (mlp_conv) {
			coeff = matmul_t(h, B, H, lw.mlp_conv_kernel_proj_w, 2u * conv_taps * conv_groups);
			h     = conv_d(h, B, H, cfg.conv_group_size, conv_taps, lw.mlp_conv_base_kernel, coeff, 0u);
		}
		Dbl gate = matmul_t(h, B, H, lw.gate_proj_w, I);
		Dbl up   = matmul_t(h, B, H, lw.up_proj_w, I);
		for (size_t i = 0u; i < gate.size(); i++)
			gate[i] = gate[i] / (1.0 + std::exp(-gate[i])) * up[i];
		Dbl down = matmul_t(gate, B, I, lw.down_proj_w, H);
		if (mlp_conv)
			down = conv_d(down, B, H, cfg.conv_group_size, conv_taps, lw.mlp_conv_base_kernel, coeff, 1u);
		for (size_t i = 0u; i < x.size(); i++)
			x[i] += down[i];
	}

	const Dbl out = rmsnorm_d(x, B, H, w.norm_w, eps);
	Dbl logits((B - 1u) * V, 0.0);
	for (size_t p = 0u; p < B - 1u; p++) {
		for (size_t v = 0u; v < V; v++) {
			for (size_t h = 0u; h < H; h++)
				logits[p * V + v] += out[(p + 1u) * H + h] * static_cast<double>(lm_head[v * H + h]);
		}
	}
	return logits;
}

struct OracleSetup {
	DFlash2Config      cfg;
	DFlash2Weights     w;
	std::vector<float> lm_head;   /* [V, H] */
	Dbl                block_emb; /* [B, H]: the embedding of the draft block rows */
	std::vector<float> taps;      /* [n_ctx, n_tap_layers * target_hidden_size] */
	size_t             n_ctx = 0u;
};

std::vector<float> near_ones(size_t n, uint32_t seed)
{
	std::vector<float> v = make_det_weights(n, seed, 0.1f);
	for (float &e : v)
		e += 1.0f;
	return v;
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

/* A 2-layer, hidden 16, block 5, conv_kernel_size 3 drafter with strong deterministic weights (optional convs). */
OracleSetup make_oracle_setup(bool conv, bool causal)
{
	OracleSetup s;
	DFlash2Config &c = s.cfg;
	c.hidden_size = 16u;
	c.intermediate_size = 24u;
	c.num_hidden_layers = 2u;
	c.num_attn_heads = 4u;
	c.num_kv_heads = 2u;
	c.head_dim = 4u;
	c.sliding_window = 16u;
	c.block_size = 5u;
	c.mask_token_id = 11;
	c.conv_kernel_size = 3u;
	c.conv_group_size = 4u;
	c.selector_rank = 4u;
	c.selector_top_k = 2u;
	c.rope_theta = 10000.0f;
	c.vocab_size = 12u;
	c.target_hidden_size = 6u;
	c.target_layer_ids = {0u, 1u};
	c.is_causal = causal;

	const uint32_t H = c.hidden_size, I = c.intermediate_size, V = c.vocab_size, B = c.block_size;
	const uint32_t q_dim = c.num_attn_heads * c.head_dim, kv_dim = c.num_kv_heads * c.head_dim;
	const uint32_t groups = c.conv_groups();
	DFlash2Weights &w = s.w;
	w.target_hidden_size = c.target_hidden_size;
	w.fc_w           = make_det_weights(static_cast<size_t>(H) * c.target_layer_ids.size() * c.target_hidden_size, 301u, 0.5f);
	w.hidden_norm_w  = near_ones(H, 302u);
	w.norm_w         = near_ones(H, 303u);
	w.layers.resize(c.num_hidden_layers);
	for (uint32_t l = 0u; l < c.num_hidden_layers; l++) {
		DFlash2LayerWeights &lw = w.layers[l];
		const uint32_t sd = 400u + 20u * l;
		lw.input_layernorm_w          = near_ones(H, sd + 1u);
		lw.post_attention_layernorm_w = near_ones(H, sd + 2u);
		lw.q_proj_w    = make_det_weights(static_cast<size_t>(q_dim) * H, sd + 3u, 0.7f);
		lw.k_proj_w    = make_det_weights(static_cast<size_t>(kv_dim) * H, sd + 4u, 0.7f);
		lw.v_proj_w    = make_det_weights(static_cast<size_t>(kv_dim) * H, sd + 5u, 0.7f);
		lw.o_proj_w    = make_det_weights(static_cast<size_t>(H) * q_dim, sd + 6u, 0.7f);
		lw.gate_proj_w = make_det_weights(static_cast<size_t>(I) * H, sd + 7u, 0.7f);
		lw.up_proj_w   = make_det_weights(static_cast<size_t>(I) * H, sd + 8u, 0.7f);
		lw.down_proj_w = make_det_weights(static_cast<size_t>(H) * I, sd + 9u, 0.7f);
		if (conv) {
			const size_t proj_n = static_cast<size_t>(2u) * c.conv_kernel_size * groups * H;
			lw.attn_conv_base_kernel = make_det_weights(2u * c.conv_kernel_size * H, sd + 10u, 0.5f);
			lw.mlp_conv_base_kernel  = make_det_weights(2u * c.conv_kernel_size * H, sd + 11u, 0.5f);
			for (uint32_t side = 0u; side < 2u; side++) {
				for (uint32_t ch = 0u; ch < H; ch++) {
					lw.attn_conv_base_kernel[(side * c.conv_kernel_size) * H + ch] += 1.0f;
					lw.mlp_conv_base_kernel[(side * c.conv_kernel_size) * H + ch]  += 1.0f;
				}
			}
			lw.attn_conv_kernel_proj_w = make_det_weights(proj_n, sd + 12u, 0.6f);
			lw.mlp_conv_kernel_proj_w  = make_det_weights(proj_n, sd + 13u, 0.6f);
		}
	}
	s.lm_head = make_det_weights(static_cast<size_t>(V) * H, 390u, 0.8f);
	const std::vector<float> emb = make_det_weights(static_cast<size_t>(B) * H, 391u, 1.0f);
	s.block_emb.assign(emb.begin(), emb.end());
	s.n_ctx = 3u;
	s.taps  = make_det_weights(s.n_ctx * c.target_layer_ids.size() * c.target_hidden_size, 392u, 1.0f);
	return s;
}

/* One draft pass of the setup through DFlash2CpuRunner with the given block embeddings and the setup's head. */
bool run_oracle_setup(const OracleSetup &s, const Dbl &block_emb, std::vector<float> &logits, std::string &err)
{
	DFlash2CpuRunner runner;
	if (runner.init(s.cfg, s.w, &err) != 0)
		return false;
	const uint32_t H = s.cfg.hidden_size, V = s.cfg.vocab_size;
	const DFlash2CpuRunner::EmbedFn embed = [&](const int32_t *, size_t count, float *out) {
		for (size_t i = 0u; i < count * H; i++)
			out[i] = static_cast<float>(block_emb[i]);
	};
	const DFlash2CpuRunner::HeadFn head = [&](const float *rows, size_t n_rows, float *out) {
		for (size_t r = 0u; r < n_rows; r++) {
			for (size_t v = 0u; v < V; v++) {
				double acc = 0.0;
				for (size_t h = 0u; h < H; h++)
					acc += static_cast<double>(rows[r * H + h]) * static_cast<double>(s.lm_head[v * H + h]);
				out[r * V + v] = static_cast<float>(acc);
			}
		}
	};
	std::vector<int32_t> toks;
	return runner.draft_block(3, s.taps.data(), s.n_ctx, static_cast<uint32_t>(s.n_ctx), embed, head, toks, &logits,
				  &err) == 0;
}

void test_layer_matches_textbook_oracle()
{
	for (int variant = 0; variant < 4; variant++) {
		const bool conv   = (variant & 1) != 0;
		const bool causal = (variant & 2) != 0;
		const std::string tag = std::string("conv=") + (conv ? "1" : "0") + " causal=" + (causal ? "1" : "0");
		const OracleSetup s = make_oracle_setup(conv, causal);
		std::vector<float> got;
		std::string        err;
		CHECK(run_oracle_setup(s, s.block_emb, got, err), (tag + ": draft pass: " + err).c_str());
		const Dbl want = oracle_draft_logits(s.cfg, s.w, s.lm_head, s.block_emb, s.taps, s.n_ctx, s.n_ctx);
		CHECK(got.size() == want.size() && got.size() == 4u * 12u, (tag + ": logit count").c_str());
		for (size_t i = 0u; i < got.size(); i++)
			CHECK(close_to(got[i], want[i], 2e-4), (tag + ": runner logits match the textbook layer").c_str());
	}

	/* Exercise QK-norm-before-RoPE and per-row sliding-window clipping (n_ctx = 10 > sliding_window = 6). */
	for (bool causal : {false, true}) {
		OracleSetup s = make_oracle_setup(true, causal);
		s.cfg.sliding_window = 6u;
		s.n_ctx              = 10u;
		s.taps               = make_det_weights(s.n_ctx * s.cfg.target_layer_ids.size() * s.cfg.target_hidden_size, 511u, 1.0f);
		for (uint32_t l = 0u; l < s.cfg.num_hidden_layers; l++) {
			s.w.layers[l].q_norm_w = near_ones(s.cfg.head_dim, 600u + 4u * l);
			s.w.layers[l].k_norm_w = near_ones(s.cfg.head_dim, 601u + 4u * l);
		}
		std::vector<float> got;
		std::string        err;
		const std::string  tag = std::string("qknorm+window causal=") + (causal ? "1" : "0");
		CHECK(run_oracle_setup(s, s.block_emb, got, err), (tag + ": draft pass: " + err).c_str());
		const Dbl want = oracle_draft_logits(s.cfg, s.w, s.lm_head, s.block_emb, s.taps, s.n_ctx, s.n_ctx);
		CHECK(got.size() == want.size() && got.size() == 4u * 12u, (tag + ": logit count").c_str());
		for (size_t i = 0u; i < got.size(); i++)
			CHECK(close_to(got[i], want[i], 3e-4), (tag + ": matches textbook oracle").c_str());
	}
}

/* Identity-initialised convs are a no-op; a trained one changes the drafts. */
void test_identity_conv_equals_no_conv_and_trained_conv_changes_drafts()
{
	const OracleSetup none = make_oracle_setup(false, false);
	OracleSetup       ident = make_oracle_setup(false, false);
	const uint32_t    H = ident.cfg.hidden_size, taps = ident.cfg.conv_kernel_size, groups = ident.cfg.conv_groups();
	for (DFlash2LayerWeights &lw : ident.w.layers) {
		lw.attn_conv_base_kernel   = identity_conv_base(taps, H);
		lw.mlp_conv_base_kernel    = identity_conv_base(taps, H);
		lw.attn_conv_kernel_proj_w.assign(static_cast<size_t>(2u) * taps * groups * H, 0.0f);
		lw.mlp_conv_kernel_proj_w.assign(static_cast<size_t>(2u) * taps * groups * H, 0.0f);
	}
	const OracleSetup trained = make_oracle_setup(true, false);

	std::vector<float> a, b, c;
	std::string        err;
	CHECK(run_oracle_setup(none, none.block_emb, a, err), ("no conv: " + err).c_str());
	CHECK(run_oracle_setup(ident, ident.block_emb, b, err), ("identity conv: " + err).c_str());
	CHECK(run_oracle_setup(trained, trained.block_emb, c, err), ("trained conv: " + err).c_str());
	CHECK(a == b, "identity-initialised convs reproduce the conv-free drafter bit for bit");
	CHECK(a != c, "a trained conv changes the draft logits");
}

void test_is_causal_masks_future_block_rows()
{
	const OracleSetup bi = make_oracle_setup(true, false);
	const OracleSetup ca = make_oracle_setup(true, true);
	const uint32_t    H = bi.cfg.hidden_size, V = bi.cfg.vocab_size;
	std::vector<float> lg_bi, lg_ca, lg_bi2, lg_ca2;
	std::string        err;
	CHECK(run_oracle_setup(bi, bi.block_emb, lg_bi, err) && run_oracle_setup(ca, ca.block_emb, lg_ca, err),
	      ("draft passes: " + err).c_str());
	CHECK(lg_bi != lg_ca, "is_causal changes the draft logits");

	/* Perturb the embedding of block row 3. Draft logit row p belongs to block row p + 1. */
	Dbl emb2 = bi.block_emb;
	for (uint32_t h = 0u; h < H; h++)
		emb2[3u * H + h] += 0.7;
	CHECK(run_oracle_setup(bi, emb2, lg_bi2, err) && run_oracle_setup(ca, emb2, lg_ca2, err),
	      ("perturbed draft passes: " + err).c_str());
	for (uint32_t p = 0u; p < 2u; p++) {
		for (uint32_t v = 0u; v < V; v++)
			CHECK(lg_ca2[p * V + v] == lg_ca[p * V + v],
			      "causal: block rows before the perturbed one never see it (bit-exact)");
	}
	bool causal_later_changes = false, bidir_earlier_changes = false;
	for (uint32_t p = 2u; p < 4u; p++) {
		for (uint32_t v = 0u; v < V; v++)
			causal_later_changes = causal_later_changes || lg_ca2[p * V + v] != lg_ca[p * V + v];
	}
	for (uint32_t p = 0u; p < 2u; p++) {
		for (uint32_t v = 0u; v < V; v++)
			bidir_earlier_changes = bidir_earlier_changes || lg_bi2[p * V + v] != lg_bi[p * V + v];
	}
	CHECK(causal_later_changes, "causal: the perturbed row and the rows after it do change");
	CHECK(bidir_earlier_changes, "bidirectional: earlier block rows attend to the perturbed row");
}

/* ---- CandidateSelector.greedy_path ------------------------------------------------------------------------------- */

void test_selector_walks_greedily_from_the_anchor()
{
	TempDir tmp("greedy");
	build_synthetic_dflash2_dir(tmp.path, 16u, 4u, false);
	DFlash2ModelStore store;
	std::string       err;
	CHECK(store.open(tmp.path, &err) == 0, ("open: " + err).c_str());
	const uint32_t H = store.config().hidden_size, V = store.config().vocab_size, R = store.config().selector_rank;
	const size_t   tap_dim = store.config().target_layer_ids.size() * store.config().target_hidden_size;
	const std::vector<float> taps(tap_dim, 0.25f);

	struct Edge {
		uint32_t pred, succ, rank; /* transition pred -> succ planted in codebook rank dimension `rank` */
	};
	using Row = std::vector<std::pair<uint32_t, float>>; /* (token, logit) of one draft position, others -10 */
	auto walk = [&](int32_t anchor, uint32_t top_k, const std::vector<Edge> &edges, const std::vector<Row> &rows,
			std::vector<int32_t> &out) {
		DFlash2Config  cfg = store.config();
		DFlash2Weights w   = store.weights();
		cfg.selector_top_k = top_k;
		std::fill(w.selector.hidden_projection_w.begin(), w.selector.hidden_projection_w.end(), 0.0f);
		std::fill(w.selector.predecessor_codebook.begin(), w.selector.predecessor_codebook.end(), 0.0f);
		std::fill(w.selector.successor_codebook.begin(), w.selector.successor_codebook.end(), 0.0f);
		for (const Edge &e : edges) {
			/* The rank dimension sums the (positive) draft hidden, so the transition scores about 8 * sum(hidden). */
			for (uint32_t c = 0u; c < H; c++)
				w.selector.hidden_projection_w[static_cast<size_t>(e.rank) * H + c] = 1.0f;
			w.selector.predecessor_codebook[static_cast<size_t>(e.pred) * R + e.rank] = 1.0f;
			w.selector.successor_codebook[static_cast<size_t>(e.succ) * R + e.rank]   = 8.0f;
		}
		DFlash2CpuRunner runner;
		if (runner.init(cfg, w, &err) != 0)
			return false;
		const DFlash2CpuRunner::EmbedFn embed = [&](const int32_t *, size_t count, float *o) {
			std::fill(o, o + count * H, 1.0f);
		};
		const DFlash2CpuRunner::HeadFn head = [&](const float *, size_t n_rows, float *o) {
			std::fill(o, o + n_rows * V, -10.0f);
			for (size_t r = 0u; r < n_rows && r < rows.size(); r++) {
				for (const auto &tv : rows[r])
					o[r * V + tv.first] = tv.second;
			}
		};
		return runner.draft_block(anchor, taps.data(), 1u, 0u, embed, head, out, nullptr, &err) == 0;
	};

	const std::vector<Row> lattice = {{{5u, 3.0f}, {6u, 2.9f}, {7u, 0.0f}},
					  {{9u, 1.0f}, {10u, 0.9f}, {8u, 0.0f}},
					  {{11u, 0.5f}, {12u, 0.4f}, {13u, 0.0f}}};
	std::vector<int32_t> out;

	/*
	 * The transition 6 -> 10 makes 6, 10 the best path of the whole lattice (a dynamic program would take it); the
	 * greedy walk commits to the best candidate of position 0 first and so never reaches it.
	 */
	CHECK(walk(2, 3u, {{6u, 10u, 0u}}, lattice, out), ("walk: " + err).c_str());
	CHECK(out == std::vector<int32_t>({5, 9, 11}),
	      "greedy walk keeps 5 over the lattice-optimal 6 and continues unary-best");

	/* A planted transition out of a pick steers the next position: 5 -> 10 beats the unary best 9. */
	CHECK(walk(2, 3u, {{6u, 10u, 0u}, {5u, 10u, 1u}}, lattice, out), ("walk: " + err).c_str());
	CHECK(out == std::vector<int32_t>({5, 10, 11}), "the previous pick is the predecessor of the next position");

	/* The walk is seeded with the anchor token: 2 -> 5 lifts 5 over the unary best 6 for anchor 2 only. */
	const std::vector<Row> seeded = {{{5u, 1.0f}, {6u, 1.05f}, {7u, 0.0f}},
					 {{9u, 0.5f}, {8u, 0.0f}, {10u, 0.0f}},
					 {{11u, 0.5f}, {12u, 0.0f}, {13u, 0.0f}}};
	CHECK(walk(2, 3u, {{2u, 5u, 2u}}, seeded, out), ("walk: " + err).c_str());
	CHECK(out[0] == 5, "anchor 2 -> 5 is planted: the seeded walk takes 5");
	CHECK(walk(3, 3u, {{2u, 5u, 2u}}, seeded, out), ("walk: " + err).c_str());
	CHECK(out[0] == 6, "anchor 3 has no planted transition: the unary best 6 wins");

	/* Ties: equal logits rank the lower token id first, equal scores keep the lower-ranked candidate. */
	Row flat;
	for (uint32_t t = 0u; t < V; t++)
		flat.push_back({t, 1.0f});
	CHECK(walk(2, 3u, {}, {flat, flat, flat}, out), ("walk: " + err).c_str());
	CHECK(out == std::vector<int32_t>({0, 0, 0}), "flat logits draft the lowest token id");
	const Row boundary = {{4u, 1.0f}, {5u, 1.0f}, {6u, 1.0f}, {7u, 1.0f}};
	CHECK(walk(2, 3u, {}, {boundary, boundary, boundary}, out), ("walk: " + err).c_str());
	CHECK(out == std::vector<int32_t>({4, 4, 4}), "a tie at the top-K boundary keeps the lower token ids");
}

/* ---- config.json and tensor names of the published checkpoint ---------------------------------------------------- */

void test_published_config_parses()
{
	/* config.json of RadixArk/Qwen4-35B-A3B-Dflash2 */
	const std::string published = R"({
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "initializer_range": 0.02,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "is_causal": true,
  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "max_window_layers": 5,
  "rope_theta": 10000000,
  "partial_rotary_factor": 1.0,
  "rope_scaling": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
  "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
  "rope_is_neox_style": true,
  "is_neox_style": true,
  "attention_sink_bias": false,
  "pad_token_id": null,
  "bos_token_id": null,
  "eos_token_id": null,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [19, 23, 27, 31, 35],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": ["DFlash2DraftModel"],
  "torch_dtype": "bfloat16",
  "dtype": "bfloat16"
})";
	JsonValue   j;
	std::string err;
	CHECK(json_parse(published, j, &err) == 0, ("published config is JSON: " + err).c_str());
	DFlash2Config cfg;
	CHECK(parse_dflash2_config_json(j, cfg, &err) == 0, ("published config parses: " + err).c_str());
	CHECK(cfg.hidden_size == 2048u && cfg.intermediate_size == 6144u && cfg.num_hidden_layers == 5u &&
		      cfg.num_attn_heads == 16u && cfg.num_kv_heads == 2u && cfg.head_dim == 128u,
	      "published backbone geometry");
	CHECK(cfg.sliding_window == 2048u && cfg.block_size == 8u && cfg.vocab_size == 248320u &&
		      cfg.mask_token_id == 248077 && std::fabs(cfg.rope_theta - 1e7f) < 1.0f,
	      "published window, block, vocabulary and rope");
	CHECK(cfg.conv_kernel_size == 2u && cfg.conv_group_size == 16u && cfg.conv_groups() == 128u &&
		      cfg.selector_rank == 256u && cfg.selector_top_k == 16u,
	      "published conv and selector geometry");
	CHECK(cfg.target_layer_ids == std::vector<uint32_t>({19u, 23u, 27u, 31u, 35u}), "published tap layers");
	CHECK(cfg.is_causal, "the published top-level is_causal selects the causal block mask");
}

void test_config_is_causal_and_conv_limits()
{
	auto parse = [](const std::string &json, DFlash2Config &cfg) {
		JsonValue   j;
		std::string e;
		int         rc = json_parse(json, j, &e);
		if (rc == 0)
			rc = parse_dflash2_config_json(j, cfg, &e);
		return rc;
	};
	const std::string head = R"({"architectures":["DFlash2DraftModel"],"hidden_size":64,"intermediate_size":128,)"
				 R"("num_hidden_layers":2,"num_attention_heads":4,)";
	auto dflash = [](const std::string &extra) {
		return R"("dflash_config":{)" + extra + R"("target_layer_ids":[1,3],"mask_token_id":10}})";
	};
	DFlash2Config cfg;

	CHECK(parse(head + dflash(""), cfg) == 0 && !cfg.is_causal, "without layer_types or is_causal, mask is bidirectional");
	CHECK(parse(head + R"("layer_types":["sliding_attention","sliding_attention"],)" + dflash(""), cfg) == 0 && cfg.is_causal,
	      "sliding_attention layer_types defaults to causal when is_causal is omitted");
	CHECK(parse(head + R"("is_causal":false,"layer_types":["sliding_attention","sliding_attention"],)" + dflash(""), cfg) == 0 &&
		      !cfg.is_causal,
	      "explicit is_causal:false overrides the sliding_attention causal default");
	CHECK(parse(head + R"("is_causal":true,)" + dflash(""), cfg) == 0 && cfg.is_causal,
	      "top-level is_causal selects the causal mask");
	CHECK(parse(head + dflash(R"("causal":true,)"), cfg) == 0 && cfg.is_causal, "dflash_config.causal selects it too");
	CHECK(parse(head + R"("is_causal":true,)" + dflash(R"("causal":false,)"), cfg) == 0 && !cfg.is_causal,
	      "dflash_config.causal wins over the top-level is_causal");
	CHECK(parse(head + R"("is_causal":false,)" + dflash(R"("causal":true,)"), cfg) == 0 && cfg.is_causal,
	      "dflash_config.causal wins in the other direction too");
	CHECK(parse(head + R"("is_causal":true,)" + dflash(R"("causal":null,)"), cfg) == 0 && cfg.is_causal,
	      "a null dflash_config.causal falls through to the top level");
	CHECK(parse(R"({"architectures":["DFlash2DraftModel"],"text_config":{"hidden_size":64,"intermediate_size":128,)"
		    R"("num_hidden_layers":2,"num_attention_heads":4,"is_causal":true},)" +
			    dflash(""),
		    cfg) == 0 &&
		      cfg.is_causal,
	      "text_config.is_causal is honoured");
	CHECK(parse(head + R"("is_causal":1,)" + dflash(""), cfg) != 0, "a numeric is_causal is refused");
	CHECK(parse(head + R"("is_causal":"yes",)" + dflash(""), cfg) != 0, "a string is_causal is refused");
	CHECK(parse(head + dflash(R"("causal":"true",)"), cfg) != 0, "a string causal is refused");

	CHECK(parse(head + R"("block_size":4,)" + dflash(R"("conv_kernel_size":4,)"), cfg) == 0,
	      "conv_kernel_size equal to block_size is accepted");
	CHECK(parse(head + R"("block_size":4,)" + dflash(R"("conv_kernel_size":5,)"), cfg) != 0,
	      "conv_kernel_size above block_size is refused (modeling_dflash2.py rejects it too)");
}

void test_published_tensor_names_load_and_partial_conv_selector_tensors_are_refused()
{
	/* The published layout: bare tensor names, BF16 conv / selector tensors, embedding and head left to the target. */
	SyntheticOptions pub;
	pub.name_prefix = "";
	pub.conv_dtype  = "BF16";
	pub.is_causal   = true;
	pub.mutate      = [](std::vector<TensorSpec> &ts) {
		erase_spec(ts, "embed_tokens.weight");
		erase_spec(ts, "lm_head.weight");
	};
	std::string err;
	{
		TempDir dir("pubnames");
		build_synthetic_dflash2_dir(dir.path, 6u, 4u, false, false, SyntheticTarget{}, pub);
		DFlash2ModelStore store;
		CHECK(store.open(dir.path, &err) == 0, ("published tensor names load: " + err).c_str());
		const DFlash2Config  &cfg = store.config();
		const DFlash2Weights &w   = store.weights();
		CHECK(cfg.is_causal && cfg.vocab_size == 16u, "published top-level is_causal and vocab_size");
		CHECK(w.embed_tokens_w.empty() && w.lm_head_w.empty(), "no embed_tokens / lm_head: the target's are used");
		CHECK(w.layers.size() == 2u, "two layers");
		for (const DFlash2LayerWeights &lw : w.layers) {
			CHECK(lw.attn_conv_base_kernel.size() == 2u * 2u * 32u && lw.mlp_conv_base_kernel.size() == 2u * 2u * 32u,
			      "base_kernel is [2, taps, hidden]");
			CHECK(lw.attn_conv_kernel_proj_w.size() == 16u * 32u && lw.mlp_conv_kernel_proj_w.size() == 16u * 32u,
			      "kernel_projection is [2 * taps * groups, hidden]");
			/* tap 0 of both sides sits near 1 (identity + a small perturbation), the other taps near 0 */
			CHECK(std::fabs(lw.attn_conv_base_kernel[0u * 32u] - 1.0f) < 0.3f &&
				      std::fabs(lw.attn_conv_base_kernel[(1u * 2u + 0u) * 32u] - 1.0f) < 0.3f &&
				      std::fabs(lw.attn_conv_base_kernel[(0u * 2u + 1u) * 32u]) < 0.3f,
			      "base_kernel is indexed [side][tap][channel]");
		}
		CHECK(w.has_selector && w.selector.hidden_projection_w.size() == 16u * 32u &&
			      w.selector.predecessor_codebook.size() == 16u * 16u &&
			      w.selector.successor_codebook.size() == 16u * 16u,
		      "candidate_selector tensors load");
	}
	{
		/* The default builder prefixes the model tensors with "model.": that alias loads too. */
		TempDir dir("modelpfx");
		build_synthetic_dflash2_dir(dir.path, 6u, 4u, false);
		DFlash2ModelStore store;
		CHECK(store.open(dir.path, &err) == 0 && store.weights().has_selector, ("model.-prefixed names load: " + err).c_str());
	}

	struct BadCase {
		const char *name;
		std::function<void(std::vector<TensorSpec> &)> mutate;
	};
	const std::vector<BadCase> bad = {
		{"kernel_projection without base_kernel",
		 [](std::vector<TensorSpec> &ts) { erase_spec(ts, "model.layers.0.attention_conv.base_kernel"); }},
		{"base_kernel without kernel_projection",
		 [](std::vector<TensorSpec> &ts) { erase_spec(ts, "model.layers.1.mlp_conv.kernel_projection.weight"); }},
		{"base_kernel with the wrong tap count",
		 [](std::vector<TensorSpec> &ts) {
			 auto it = find_spec(ts, "model.layers.0.mlp_conv.base_kernel");
			 it->shape = {2u, 3u, 32u};
			 it->values.assign(2u * 3u * 32u, 0.0f);
		 }},
		{"base_kernel without its side axis",
		 [](std::vector<TensorSpec> &ts) {
			 auto it = find_spec(ts, "model.layers.1.attention_conv.base_kernel");
			 it->shape = {4u, 32u};
		 }},
		{"kernel_projection with a missing row",
		 [](std::vector<TensorSpec> &ts) {
			 auto it = find_spec(ts, "model.layers.0.attention_conv.kernel_projection.weight");
			 it->shape = {15u, 32u};
			 it->values.resize(15u * 32u);
		 }},
		{"legacy dynamic_conv tensor next to the pair",
		 [](std::vector<TensorSpec> &ts) {
			 ts.push_back({"model.layers.0.self_attn.dynamic_conv.kernel_proj.weight", "F32", {16u, 32u},
				       std::vector<float>(16u * 32u, 0.0f)});
		 }},
		{"legacy dynamic_conv tensor instead of the pair",
		 [](std::vector<TensorSpec> &ts) {
			 erase_spec(ts, "model.layers.0.attention_conv.base_kernel");
			 erase_spec(ts, "model.layers.0.attention_conv.kernel_projection.weight");
			 ts.push_back({"model.layers.0.self_attn.dynamic_conv.kernel_proj.weight", "F32", {16u, 32u},
				       std::vector<float>(16u * 32u, 0.0f)});
		 }},
		{"unknown conv tensor",
		 [](std::vector<TensorSpec> &ts) {
			 ts.push_back({"model.layers.0.attention_conv.bias", "F32", {16u}, std::vector<float>(16u, 0.0f)});
		 }},
		{"conv tensor of a layer the config does not have",
		 [](std::vector<TensorSpec> &ts) {
			 ts.push_back({"model.layers.2.mlp_conv.base_kernel", "F32", {2u, 2u, 32u},
				       std::vector<float>(2u * 2u * 32u, 0.0f)});
		 }},
		{"conv tensor under two prefixes",
		 [](std::vector<TensorSpec> &ts) {
			 TensorSpec dup = *find_spec(ts, "model.layers.0.attention_conv.base_kernel");
			 dup.name       = "layers.0.attention_conv.base_kernel";
			 ts.push_back(dup);
		 }},
		{"selector without its codebooks",
		 [](std::vector<TensorSpec> &ts) {
			 erase_spec(ts, "candidate_selector.predecessor_codebook");
			 erase_spec(ts, "candidate_selector.successor_codebook");
		 }},
		{"selector projection with the wrong rank",
		 [](std::vector<TensorSpec> &ts) {
			 auto it = find_spec(ts, "candidate_selector.hidden_projection.weight");
			 it->shape = {15u, 32u};
			 it->values.resize(15u * 32u);
		 }},
		{"legacy selector tensor names",
		 [](std::vector<TensorSpec> &ts) {
			 for (TensorSpec &t : ts) {
				 if (t.name.rfind("candidate_selector.", 0u) == 0u)
					 t.name = "selector." + t.name.substr(std::strlen("candidate_selector."));
			 }
		 }},
	};
	for (const BadCase &bc : bad) {
		TempDir dir("badconv");
		SyntheticOptions opt;
		opt.mutate = bc.mutate;
		build_synthetic_dflash2_dir(dir.path, 6u, 4u, false, false, SyntheticTarget{}, opt);
		DFlash2ModelStore store;
		std::string       e;
		CHECK(store.open(dir.path, &e) == -EINVAL, (std::string("refused with -EINVAL: ") + bc.name).c_str());
		CHECK(!store.is_open() && !e.empty(), (std::string("refusal names the problem: ") + bc.name).c_str());
	}
}

/* ---- Upstream config knobs this runtime does not implement ---------------------------------------------------- */

/*
 * output_multiplier, final_logit_softcapping, attention_sink_bias, attention_value_scale, use_gemma_norm and layer_types
 * change the drafter's math upstream. They are accepted at their neutral value (the published checkpoint ships exactly those
 * in test_published_config_parses) in dflash_config, text_config and the top level, and refused with -ENOTSUP otherwise.
 */
void test_unsupported_config_knobs_are_refused()
{
	auto parse = [](const std::string &json, DFlash2Config &cfg) {
		JsonValue   j;
		std::string e;
		int         rc = json_parse(json, j, &e);
		if (rc == 0)
			rc = parse_dflash2_config_json(j, cfg, &e);
		return rc;
	};
	const std::string head = R"({"architectures":["DFlash2DraftModel"],"hidden_size":64,"intermediate_size":128,)"
				 R"("num_hidden_layers":2,"num_attention_heads":4,)";
	auto dflash = [](const std::string &extra) {
		return R"("dflash_config":{)" + extra + R"("target_layer_ids":[1,3],"mask_token_id":10}})";
	};
	/* The knob as one `"key":value` member, placed in each of the three places the parser reads. */
	auto scopes = [&](const std::string &member) {
		return std::vector<std::pair<const char *, std::string>>{
			{"dflash_config", head + dflash(member + ",")},
			{"text_config", head + R"("text_config":{)" + member + "}," + dflash("")},
			{"top level", head + member + "," + dflash("")},
		};
	};
	DFlash2Config cfg;
	CHECK(parse(head + dflash(""), cfg) == 0, "a config without any of the knobs parses");

	const char *const neutral[] = {
		R"("output_multiplier":1.0)",           R"("output_multiplier":null)",
		R"("output_multiplier":1.0000001)",     R"("final_logit_softcapping":null)",
		R"("final_logit_softcapping":0)",       R"("final_logit_softcapping":0.0)",
		R"("attention_sink_bias":false)",       R"("attention_sink_bias":null)",
		R"("attention_value_scale":null)",      R"("attention_value_scale":1.0)",
		R"("use_gemma_norm":false)",            R"("use_gemma_norm":null)",
		R"("rope_is_neox_style":true)",         R"("rope_is_neox_style":null)",
		R"("is_neox_style":true)",              R"("is_neox_style":null)",
		R"("partial_rotary_factor":1.0)",       R"("partial_rotary_factor":null)",
		R"("projector_type":null)",             R"("projector_type":"linear")",
		R"("rope_scaling":null)",
		R"("rope_scaling":{"partial_rotary_factor":1.0,"rope_type":"default","use_fope":false,"rope_dim":16})",
		R"("rope_parameters":{"partial_rotary_factor":1.0,"rope_type":"default","use_fope":false,"rope_dim":16})",
		R"("layer_types":null)",
		R"("layer_types":["sliding_attention","sliding_attention"])",
	};
	for (const char *member : neutral) {
		for (const auto &sc : scopes(member)) {
			CHECK(parse(sc.second, cfg) == 0,
			      (std::string("neutral ") + member + " in " + sc.first + " is accepted").c_str());
		}
	}

	const char *const non_neutral[] = {
		R"("output_multiplier":2.0)",           R"("output_multiplier":0.5)",
		R"("output_multiplier":"1.0")",         R"("final_logit_softcapping":30.0)",
		R"("final_logit_softcapping":true)",    R"("attention_sink_bias":true)",
		R"("attention_sink_bias":1)",           R"("attention_value_scale":0.5)",
		R"("attention_value_scale":2)",         R"("use_gemma_norm":true)",
		R"("rope_is_neox_style":false)",        R"("is_neox_style":false)",
		R"("partial_rotary_factor":0.5)",       R"("projector_type":"mlp")",
		R"("rope_scaling":{"partial_rotary_factor":0.5})",
		R"("rope_scaling":{"rope_type":"yarn"})",
		R"("rope_scaling":{"type":"linear"})",
		R"("rope_scaling":{"use_fope":true})",
		R"("rope_scaling":{"rope_dim":8})",
		R"("rope_parameters":{"rope_type":"llama3"})",
		R"("layer_types":[])",
		R"("layer_types":["sliding_attention"])",
		R"("layer_types":["full_attention","full_attention"])",
		R"("layer_types":["sliding_attention","full_attention"])",
		R"("layer_types":["sliding_attention",3])",
	};
	for (const char *member : non_neutral) {
		for (const auto &sc : scopes(member)) {
			const std::string what = std::string("non-neutral ") + member + " in " + sc.first;
			CHECK(parse(sc.second, cfg) == -ENOTSUP, (what + " is refused with -ENOTSUP").c_str());
		}
	}
	CHECK(parse(head + R"("layer_types":"sliding_attention",)" + dflash(""), cfg) == -EINVAL,
	      "a layer_types that is not an array is malformed");

	/* The refusal names the knob. */
	JsonValue   j;
	std::string err;
	CHECK(json_parse(head + R"("attention_sink_bias":true,)" + dflash(""), j, &err) == 0 &&
		      parse_dflash2_config_json(j, cfg, &err) == -ENOTSUP && err.find("attention_sink_bias") != std::string::npos,
	      "the error message names the unsupported knob");
}

/* ---- Engine: accepted neural drafts, mHC targets, draft failures ------------------------------------------------- */

/*
 * A hand-built drafter whose drafts are the target's own cycle continuation, so neural drafts get accepted in the
 * engine tests: every layer is the zero map (identity convs), the backbone scores token 0 alone, and the
 * CandidateSelector encodes the transition t -> next(t) of the cycle for every cycle token except the `broken` ones.
 * The anchor-seeded greedy walk therefore follows the cycle from the anchor and falls back to token 0 (drafts the
 * target rejects) as soon as it reaches a broken token. top_k covers the whole vocabulary.
 */
void build_oracle_dflash2_dir(const std::string &dir, uint32_t cycle_len, const std::vector<uint32_t> &broken)
{
	constexpr uint32_t V = 48u, H = 32u, I = 16u, n_heads = 2u, n_kv = 1u, hd = 8u, taps = 2u, conv_g = 8u;
	constexpr uint32_t n_tap_layers = 2u;
	const uint32_t     R         = cycle_len; /* rank dimension t - 5 of a cycle token t */
	const uint32_t     q_dim     = n_heads * hd, kv_dim = n_kv * hd;
	const uint32_t     conv_rows = 2u * taps * (H / conv_g);
	constexpr float    kGain     = 100.0f;

	write_text_file(dir + "/config.json",
			"{\n"
			"  \"architectures\": [\"DFlash2DraftModel\"],\n"
			"  \"is_causal\": true,\n"
			"  \"vocab_size\": " + std::to_string(V) + ",\n"
			"  \"hidden_size\": " + std::to_string(H) + ",\n"
			"  \"intermediate_size\": " + std::to_string(I) + ",\n"
			"  \"num_hidden_layers\": 1,\n"
			"  \"num_attention_heads\": " + std::to_string(n_heads) + ",\n"
			"  \"num_key_value_heads\": " + std::to_string(n_kv) + ",\n"
			"  \"head_dim\": " + std::to_string(hd) + ",\n"
			"  \"sliding_window\": 8,\n"
			"  \"block_size\": 8,\n"
			"  \"rms_norm_eps\": 1e-6,\n"
			"  \"rope_theta\": 10000.0,\n"
			"  \"dflash_config\": {\n"
			"    \"target_layer_ids\": [0, 1],\n"
			"    \"target_hidden_size\": " + std::to_string(H) + ",\n"
			"    \"mask_token_id\": " + std::to_string(V - 1u) + ",\n"
			"    \"conv_kernel_size\": " + std::to_string(taps) + ",\n"
			"    \"conv_group_size\": " + std::to_string(conv_g) + ",\n"
			"    \"selector_rank\": " + std::to_string(R) + ",\n"
			"    \"selector_top_k\": " + std::to_string(V) + "\n"
			"  }\n"
			"}\n");

	auto zeros = [](size_t n) { return std::vector<float>(n, 0.0f); };
	auto ones  = [](size_t n) { return std::vector<float>(n, 1.0f); };
	std::vector<float> embed(static_cast<size_t>(V) * H, 0.5f); /* positive rows: the backbone's final hidden is all ones */
	std::vector<float> head(static_cast<size_t>(V) * H, 0.0f);
	for (uint32_t h = 0u; h < H; h++)
		head[h] = 1.0f; /* token 0 alone has a non-zero head row */

	std::vector<TensorSpec> ts;
	ts.push_back({"fc.weight", "F32", {H, n_tap_layers * H}, zeros(static_cast<size_t>(H) * n_tap_layers * H)});
	ts.push_back({"hidden_norm.weight", "F32", {H}, ones(H)});
	ts.push_back({"norm.weight", "F32", {H}, ones(H)});
	ts.push_back({"embed_tokens.weight", "F32", {V, H}, std::move(embed)});
	ts.push_back({"lm_head.weight", "F32", {V, H}, std::move(head)});
	ts.push_back({"layers.0.input_layernorm.weight", "F32", {H}, ones(H)});
	ts.push_back({"layers.0.post_attention_layernorm.weight", "F32", {H}, ones(H)});
	ts.push_back({"layers.0.self_attn.q_proj.weight", "F32", {q_dim, H}, zeros(static_cast<size_t>(q_dim) * H)});
	ts.push_back({"layers.0.self_attn.k_proj.weight", "F32", {kv_dim, H}, zeros(static_cast<size_t>(kv_dim) * H)});
	ts.push_back({"layers.0.self_attn.v_proj.weight", "F32", {kv_dim, H}, zeros(static_cast<size_t>(kv_dim) * H)});
	ts.push_back({"layers.0.self_attn.o_proj.weight", "F32", {H, q_dim}, zeros(static_cast<size_t>(H) * q_dim)});
	ts.push_back({"layers.0.self_attn.q_norm.weight", "F32", {hd}, ones(hd)});
	ts.push_back({"layers.0.self_attn.k_norm.weight", "F32", {hd}, ones(hd)});
	for (const char *conv : {"attention_conv", "mlp_conv"}) {
		ts.push_back({std::string("layers.0.") + conv + ".base_kernel", "F32", {2u, taps, H}, identity_conv_base(taps, H)});
		ts.push_back({std::string("layers.0.") + conv + ".kernel_projection.weight", "F32", {conv_rows, H},
			      zeros(static_cast<size_t>(conv_rows) * H)});
	}
	ts.push_back({"layers.0.mlp.gate_proj.weight", "F32", {I, H}, zeros(static_cast<size_t>(I) * H)});
	ts.push_back({"layers.0.mlp.up_proj.weight", "F32", {I, H}, zeros(static_cast<size_t>(I) * H)});
	ts.push_back({"layers.0.mlp.down_proj.weight", "F32", {H, I}, zeros(static_cast<size_t>(H) * I)});

	std::vector<float> pred(static_cast<size_t>(V) * R, 0.0f), succ(static_cast<size_t>(V) * R, 0.0f);
	for (uint32_t t = 5u; t < 5u + cycle_len; t++) {
		if (std::find(broken.begin(), broken.end(), t) != broken.end())
			continue;
		const uint32_t next = 5u + ((t - 5u + 1u) % cycle_len);
		pred[static_cast<size_t>(t) * R + (t - 5u)]    = 1.0f;
		succ[static_cast<size_t>(next) * R + (t - 5u)] = kGain;
	}
	ts.push_back({"candidate_selector.hidden_projection.weight", "F32", {R, H},
		      std::vector<float>(static_cast<size_t>(R) * H, 1.0f / static_cast<float>(H))});
	ts.push_back({"candidate_selector.predecessor_codebook", "F32", {V, R}, std::move(pred)});
	ts.push_back({"candidate_selector.successor_codebook", "F32", {V, R}, std::move(succ)});
	write_safetensors_file(dir + "/model.safetensors", ts);
}

/* The hc_attn mix weights of one layer of write_cycle_mhc_model: norm [hc * d], down [low_rank, hc * d], up [hc * d, low_rank]. */
struct CycleHcAttn {
	std::vector<float> norm, down, up;
};

/*
 * Tiny qwen4exp (mHC) GGUF with `hc` residual streams: three full-attention trunk layers with a routed + shared MoE FFN and
 * hyper-connection read / write mixes. layer_scale scales every layer weight (0: every block outputs exactly zero, so
 * the layers leave all streams equal to the token embedding). Greedy decode walks the token cycle 5 -> 6 -> ... of
 * write_cycle_model. emb_out receives the embedding table, hc_attn_out the hc_attn mix weights of every layer.
 */
std::string write_cycle_mhc_model(uint32_t seed,
				  uint32_t cycle_len,
				  uint32_t hc,
				  float layer_scale,
				  const char *tag,
				  std::vector<float> *emb_out = nullptr,
				  std::vector<CycleHcAttn> *hc_attn_out = nullptr)
{
	using cinder::test_synth::MiniGgufWriter;
	using cinder::test_synth::nvec;
	using cinder::test_synth::rvec;
	std::mt19937       rng(seed);
	constexpr uint32_t V = 48u, D = 32u, NH = 2u, NKV = 1u, HD = 16u, NE = 4u, TOPK = 2u, DFF_E = 16u, DFF_S = 16u;
	constexpr uint32_t LR = 16u, n_layers = 3u;
	const uint32_t     hc_dim = D * hc;
	const float        shc    = 1.0f / std::sqrt(static_cast<float>(hc_dim));
	if (cycle_len < 2u || cycle_len > D)
		std::abort();
	auto lw = [&](size_t n, float rel = 1.0f) {
		return layer_scale > 0.0f ? rvec(rng, n, layer_scale * rel) : std::vector<float>(n, 0.0f);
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

	/* Strong cycle in dims 0 .. cycle_len - 1 plus a small non-zero residual perturbation. */
	std::vector<float> emb = rvec(rng, V * D, 0.05f);
	std::vector<float> out = rvec(rng, V * D, 0.05f);
	for (uint32_t t = 0u; t < V; t++) {
		const uint32_t c = (t >= 5u && t < 5u + cycle_len) ? (t - 5u) : 0u;
		emb[t * D + c]   = 2.0f;
	}
	for (uint32_t k = 0u; k < cycle_len; k++)
		out[(5u + (k + 1u) % cycle_len) * D + k] = 6.0f;
	if (emb_out)
		*emb_out = emb;

	w.add_f32_tensor("token_embd.weight", {D, V}, emb);
	w.add_f32_tensor("output_hc_norm.weight", {hc_dim}, nvec(rng, hc_dim));
	w.add_f32_tensor("output_hc_down.weight", {hc_dim, LR}, rvec(rng, hc_dim * LR, shc));
	w.add_f32_tensor("output_hc_up.weight", {LR, hc_dim}, rvec(rng, LR * hc_dim, 0.15f));
	w.add_f32_tensor("output.weight", {D, V}, out);
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		for (const char *site : {"hc_attn", "hc_ffn"}) {
			const std::string h = p + site;
			std::vector<float> norm_w = nvec(rng, hc_dim);
			std::vector<float> down_w = rvec(rng, hc_dim * LR, shc);
			std::vector<float> up_w   = rvec(rng, LR * hc_dim, 0.15f);
			w.add_f32_tensor(h + "_norm.weight", {hc_dim}, norm_w);
			w.add_f32_tensor(h + "_down.weight", {hc_dim, LR}, down_w);
			w.add_f32_tensor(h + "_up.weight", {LR, hc_dim}, up_w);
			if (hc_attn_out && std::strcmp(site, "hc_attn") == 0)
				hc_attn_out->push_back({std::move(norm_w), std::move(down_w), std::move(up_w)});
			w.add_f32_tensor(h + "_inject.weight", {hc_dim, hc}, rvec(rng, hc_dim * hc, shc));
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

	const std::string path = std::string("/tmp/cinder_") + tag + "_" + std::to_string(seed) + "_" +
				 std::to_string(getpid()) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

/*
 * An mHC (Qwen4Exp) target is tapped like upstream SGLang does: tap L is the hc_attn readout (`mixed_out` of run_hc_mix)
 * at the entry of layer L + 1, not the post-layer residual. With block outputs of exactly zero every stream of every row
 * stays equal to the token embedding, so the readouts are computable from the checkpoint's hc_attn weights alone and the
 * drafts of the CPU backend must match a standalone runner fed those readouts (up to float summation order), while a runner
 * fed the raw stream mean (the embedding itself) must not. The last layer, which has no successor, cannot be tapped.
 */
void test_cpu_backend_mhc_taps_are_hc_attn_readouts()
{
	constexpr uint32_t kHc = 4u, kD = 32u, kLr = 16u, kRows = 6u;
	constexpr float    kEps = 1e-6f;
	std::vector<float>       emb;
	std::vector<CycleHcAttn> hc_attn;
	TempFile gguf(write_cycle_mhc_model(972u, 32u, kHc, /*layer_scale=*/0.0f, "dflash2_mhc_taps", &emb, &hc_attn));
	TempDir  ckpt("mhc_taps"), last_ckpt("mhc_taps_last");
	build_synthetic_dflash2_dir(ckpt.path, 8u, 8u, false, false, cycle_target("[0, 1]", 2u));
	build_synthetic_dflash2_dir(last_ckpt.path, 8u, 8u, false, false, cycle_target("[0, 2]", 2u));
	CHECK(hc_attn.size() == 3u, "the test model has three layers");

	std::string err;
	CpuTarget   t;
	CHECK(make_cpu_target(gguf.path(), 1u, t, err), ("mHC cycle target: " + err).c_str());
	CHECK(t.cfg.has_mhc() && t.cfg.hc_mult == kHc && t.cfg.d_model == kD && t.cfg.n_layers == 3u,
	      "the target keeps four residual streams over three layers");
	ComputeBackend &be = *t.be;
	SidecarDrafterHost *host = be.sidecar_drafter_host();
	CHECK(host != nullptr, "CPU backend exposes SidecarDrafterHost");
	CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path, &err) == 0,
	      ("an mHC target loads a drafter: " + err).c_str());
	CHECK(be.set_hidden_tap_layers({0u, 1u}) == 0, "layers with a successor can be tapped");
	CHECK(be.set_hidden_tap_layers({0u, 2u}) == -ENOTSUP, "the last layer has no layer L + 1 readout");
	CHECK(be.set_hidden_tap_layers({2u}) == -ENOTSUP, "the last layer alone is refused too");
	CHECK(be.set_hidden_tap_layers({0u, 1u}) == 0, "a refused list leaves the tap selection usable");
	CHECK(host->load(SidecarDrafterKind::DFlash2, last_ckpt.path, &err) == -ENOTSUP &&
	              err.find("L + 1") != std::string::npos,
	      "a checkpoint tapping the last layer of an mHC target is refused");

	const std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 10};
	CHECK(be.embed_tokens(prompt.data(), kRows) == 0 && be.run_layer_range_slot(0u, 2u, 0u, 0u, kRows) == 0 &&
		      be.sync() == 0,
	      "a forward that stops before layer L + 1 of the last tap");
	CHECK(host->commit_taps(nullptr, kRows) == -EINVAL,
	      "...stages no rows: tap 1 needs layer 2's readout");
	CHECK(be.embed_tokens(prompt.data(), kRows) == 0 && be.run_layer_range_slot(0u, 3u, 0u, 0u, kRows) == 0 &&
		      be.sync() == 0,
	      "slot-0 forward over the whole mHC target");
	CHECK(host->commit_taps(nullptr, kRows) == 0, "the six staged rows commit");
	SidecarDraftResult mhc_res;
	CHECK(host->propose(11, kRows, 7u, mhc_res, true, &err) == 0, ("draft: " + err).c_str());
	std::vector<int32_t> toks = std::move(mhc_res.tokens);
	std::vector<float> logits = std::move(mhc_res.logits);

	/* mixed_out of run_hc_mix for a row whose four streams all equal e, in double precision. */
	auto readout = [&](const CycleHcAttn &w, const float *e) {
		double ss = 0.0;
		for (uint32_t i = 0u; i < kD; i++)
			ss += static_cast<double>(e[i]) * e[i];
		const double        inv = 1.0 / std::sqrt(ss / kD + static_cast<double>(kEps));
		std::vector<double> xn(static_cast<size_t>(kHc) * kD), lo(kLr), gate(static_cast<size_t>(kHc) * kD);
		for (uint32_t c = 0u; c < kHc; c++)
			for (uint32_t i = 0u; i < kD; i++)
				xn[c * kD + i] = static_cast<double>(e[i]) * inv * w.norm[c * kD + i];
		for (uint32_t r = 0u; r < kLr; r++) {
			double acc = 0.0;
			for (uint32_t j = 0u; j < kHc * kD; j++)
				acc += xn[j] * w.down[static_cast<size_t>(r) * kHc * kD + j];
			acc /= kHc;
			lo[r] = acc / (1.0 + std::exp(-acc));
		}
		for (uint32_t j = 0u; j < kHc * kD; j++) {
			double acc = 0.0;
			for (uint32_t r = 0u; r < kLr; r++)
				acc += lo[r] * w.up[static_cast<size_t>(j) * kLr + r];
			gate[j] = acc;
		}
		std::vector<float> out(kD);
		for (uint32_t i = 0u; i < kD; i++) {
			double acc = 0.0;
			for (uint32_t c = 0u; c < kHc; c++)
				acc += xn[c * kD + i] / (1.0 + std::exp(-gate[c * kD + i]));
			out[i] = static_cast<float>(acc / kHc);
		}
		return out;
	};

	DFlash2ModelStore store;
	CHECK(store.open(ckpt.path, &err) == 0, ("open: " + err).c_str());
	auto draft_from = [&](bool readouts, std::vector<float> &ref_logits) {
		DFlash2CpuRunner ref;
		CHECK(ref.init(store, &err) == 0, ("init: " + err).c_str());
		std::vector<float> taps(static_cast<size_t>(kRows) * 2u * kD, 0.0f);
		for (uint32_t row = 0u; row < kRows; row++) {
			const float *e = emb.data() + static_cast<size_t>(prompt[row]) * kD;
			for (uint32_t k = 0u; k < 2u; k++) {
				const std::vector<float> v = readouts ? readout(hc_attn[k + 1u], e) : std::vector<float>(e, e + kD);
				std::copy(v.begin(), v.end(), taps.begin() + (static_cast<size_t>(row) * 2u + k) * kD);
			}
		}
		std::vector<int32_t> ref_toks;
		CHECK(ref.draft_block(11, taps.data(), kRows, kRows, nullptr, nullptr, ref_toks, &ref_logits, &err) == 0,
		      ("reference draft: " + err).c_str());
	};
	std::vector<float> readout_logits, mean_logits;
	draft_from(true, readout_logits);
	draft_from(false, mean_logits);
	CHECK(logits.size() == readout_logits.size() && logits.size() == mean_logits.size(), "same logits shape");
	double scale = 0.0, d_readout = 0.0, d_mean = 0.0;
	for (size_t i = 0u; i < logits.size(); i++) {
		scale     = std::max(scale, std::fabs(static_cast<double>(readout_logits[i])));
		d_readout = std::max(d_readout, std::fabs(static_cast<double>(logits[i]) - readout_logits[i]));
		d_mean    = std::max(d_mean, std::fabs(static_cast<double>(logits[i]) - mean_logits[i]));
	}
	CHECK(d_readout <= 1e-4 * (scale + 1.0), "the backend's taps of an mHC target are the layer L + 1 hc_attn readouts");
	CHECK(d_mean > 100.0 * d_readout && d_mean > 1e-3 * (scale + 1.0),
	      "...and differ from the raw stream mean");
}

/*
 * Neural drafts must actually be accepted, in several rounds and partially (the oracle drafter breaks at token 20),
 * with and without an explicit --draft-tokens: the default draws on the whole block, an explicit value caps it.
 */
void test_engine_accepts_neural_drafts_with_default_and_explicit_draft_tokens()
{
	TempFile gguf(cinder::test_synth::write_cycle_model(967u, 32u, /*with_mtp=*/false, "dflash2_accept"));
	TempDir  ckpt("accept");
	build_oracle_dflash2_dir(ckpt.path, 32u, {20u});

	const std::vector<int32_t> prompt = cycle_prompt();
	constexpr uint32_t kMaxTokens = 20u;
	const RunStats ref = single_cpu_reference(gguf.path(), prompt, kMaxTokens);
	CHECK(ref.generated_ids.size() == kMaxTokens && ref.generated_ids[0] == 14 && ref.generated_ids[1] == 15,
	      "the cycle model must keep walking the cycle from the prompt's last token");

	for (const bool explicit_k : {false, true}) {
		const std::string tag = explicit_k ? "explicit --draft-tokens 4: " : "default draft tokens: ";
		EngineOptions o = d2_engine_opts(gguf.path(), ckpt.path);
		o.hybrid_draft.enable_prompt_copy = false; /* every accepted draft is a neural one */
		o.draft_tokens                    = 4u;
		o.draft_tokens_explicit           = explicit_k;
		DualGpuEngine eng;
		std::string   err;
		CHECK(eng.init(o, &err) == 0, (tag + "init: " + err).c_str());
		RunStats st{};
		CHECK(run_request(eng, prompt, kMaxTokens, 0u, st) == 0, (tag + "request").c_str());
		CHECK(st.generated_ids == ref.generated_ids, (tag + "tokens match the single-backend greedy decode").c_str());
		CHECK(st.spec_rounds >= 3u, (tag + "several speculative rounds ran").c_str());
		CHECK(st.spec_accepted > 0u && st.spec_accepted < st.spec_drafted,
		      (tag + "neural drafts were accepted, but not all of them").c_str());
		CHECK(st.spec_accepted > st.spec_rounds, (tag + "rounds accept more than one draft on average").c_str());
		if (explicit_k) {
			CHECK(st.spec_drafted <= 4u * st.spec_rounds, "an explicit --draft-tokens 4 caps every round at 4 drafts");
		} else {
			CHECK(st.spec_drafted > 4u * st.spec_rounds && st.spec_drafted <= 7u * st.spec_rounds,
			      "without --draft-tokens a round verifies the drafter's whole block (7 drafts)");
		}
	}
}

/* The same on an mHC target: drafting, verification and the hc_attn-readout taps leave greedy output exact. */
void test_engine_mhc_target_matches_single_cpu()
{
	TempFile gguf(write_cycle_mhc_model(973u, 32u, 4u, /*layer_scale=*/0.03f, "dflash2_mhc_e2e"));
	TempDir  ckpt("mhc_e2e");
	build_oracle_dflash2_dir(ckpt.path, 32u, {20u});

	const std::vector<int32_t> prompt = cycle_prompt();
	constexpr uint32_t kMaxTokens = 20u;
	const RunStats ref = single_cpu_reference(gguf.path(), prompt, kMaxTokens);
	CHECK(ref.generated_ids.size() == kMaxTokens && ref.generated_ids[0] == 14 && ref.generated_ids[1] == 15,
	      "the mHC cycle model must walk the cycle from the prompt's last token");

	EngineOptions o = d2_engine_opts(gguf.path(), ckpt.path);
	o.hybrid_draft.enable_prompt_copy = false;
	DualGpuEngine eng;
	std::string   err;
	CHECK(eng.init(o, &err) == 0, ("init on an mHC target: " + err).c_str());
	RunStats st{};
	CHECK(run_request(eng, prompt, kMaxTokens, 0u, st) == 0, "request on an mHC target");
	CHECK(st.generated_ids == ref.generated_ids, "mHC target: tokens match the single-backend greedy decode");
	CHECK(st.spec_rounds >= 3u && st.spec_accepted > 0u && st.spec_accepted < st.spec_drafted,
	      "mHC target: neural drafts were accepted over several rounds, partially");
}

/* A draft pass that fails must not abort the request: it continues with plain decoding and stays exact. */
void test_engine_failed_draft_falls_back_to_plain_decode()
{
	TempFile gguf(cinder::test_synth::write_cycle_model(968u, 32u, /*with_mtp=*/false, "dflash2_fallback"));
	TempDir  ckpt("fallback");
	SyntheticOptions poison;
	poison.mutate = [](std::vector<TensorSpec> &ts) {
		auto it = find_spec(ts, "lm_head.weight");
		if (it == ts.end()) {
			std::fprintf(stderr, "[FAIL] the synthetic checkpoint has no lm_head.weight\n");
			g_fails++;
			return;
		}
		std::fill(it->values.begin(), it->values.end(), std::numeric_limits<float>::quiet_NaN());
	};
	build_synthetic_dflash2_dir(ckpt.path, 8u, 8u, false, false, cycle_target("[0, 1]", 2u), poison);

	const std::vector<int32_t> prompt = cycle_prompt();
	constexpr uint32_t kMaxTokens = 12u;
	const RunStats ref = single_cpu_reference(gguf.path(), prompt, kMaxTokens);

	EngineOptions o = d2_engine_opts(gguf.path(), ckpt.path);
	DualGpuEngine eng;
	std::string   err;
	CHECK(eng.init(o, &err) == 0, ("init: " + err).c_str());
	RunStats st{};
	CHECK(run_request(eng, prompt, kMaxTokens, 0u, st) == 0,
	      "a failing draft pass (non-finite draft logits) must not fail the request");
	CHECK(st.generated_ids == ref.generated_ids, "the request finishes with exactly the plain greedy decode");
	CHECK(st.spec_rounds == 0u, "no speculative round completed");
}

void test_cli_marks_draft_tokens_explicit()
{
	auto parse = [](std::vector<std::string> args, EngineOptions &opts) -> int {
		std::vector<char *> argv;
		for (std::string &a : args)
			argv.push_back(a.data());
		cli::EngineCliState st;
		const int           argc = static_cast<int>(argv.size());
		for (int i = 0; i < argc; i++) {
			const int rc = cli::try_parse_engine_flag(argc, argv.data(), i, opts, st);
			if (rc != 1)
				return rc;
		}
		return 1;
	};
	EngineOptions def{};
	CHECK(!def.draft_tokens_explicit && def.draft_tokens == 4u, "draft tokens default to 4 and are not explicit");
	EngineOptions three{};
	CHECK(parse({"--draft-tokens", "3"}, three) == 1 && three.draft_tokens == 3u && three.draft_tokens_explicit,
	      "--draft-tokens 3 is explicit");
	EngineOptions four{};
	CHECK(parse({"--draft-tokens", "4"}, four) == 1 && four.draft_tokens == 4u && four.draft_tokens_explicit,
	      "an explicit --draft-tokens 4 is still explicit");
	EngineOptions bad{};
	CHECK(parse({"--draft-tokens", "0"}, bad) == -1 && !bad.draft_tokens_explicit,
	      "a refused --draft-tokens does not count as chosen");
}

} /* namespace */

int main()
{
	test_config_parsing();
	test_store_runner_determinism_and_rollback();
	test_selector_path_choice();
	test_rollback_watermark_after_wraparound();
	test_failed_draft_block_is_atomic();
	test_init_validation();
	test_config_hardening();
	test_sidecar_requires_target_vocab_size();
	test_cpu_backend_tap_capture_and_draft();
	test_cpu_backend_tap_commit_trim_restart_and_rollback();
	test_engine_matches_single_cpu_with_and_without_prompt_copy();
	test_engine_prefix_restore_keeps_drafting_exact();
	test_engine_option2_switch_keeps_requests_exact();
	test_engine_stochastic_sampling_is_reproducible();
	test_engine_init_validation();
	test_conv_matches_textbook_formula();
	test_conv_clips_at_the_block_start_and_identity_is_a_no_op();
	test_layer_matches_textbook_oracle();
	test_identity_conv_equals_no_conv_and_trained_conv_changes_drafts();
	test_is_causal_masks_future_block_rows();
	test_selector_walks_greedily_from_the_anchor();
	test_published_config_parses();
	test_config_is_causal_and_conv_limits();
	test_unsupported_config_knobs_are_refused();
	test_published_tensor_names_load_and_partial_conv_selector_tensors_are_refused();
	test_cpu_backend_mhc_taps_are_hc_attn_readouts();
	test_engine_accepts_neural_drafts_with_default_and_explicit_draft_tokens();
	test_engine_mhc_target_matches_single_cpu();
	test_engine_failed_draft_falls_back_to_plain_decode();
	test_cli_marks_draft_tokens_explicit();

	if (g_fails == 0) {
		std::printf("[PASS] test_engine_dflash2\n");
		return 0;
	}
	std::fprintf(stderr, "[FAIL] test_engine_dflash2: %d failure(s)\n", g_fails);
	return 1;
}
