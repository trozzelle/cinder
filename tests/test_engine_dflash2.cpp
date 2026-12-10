/*
 * Cinder: tests/test_engine_dflash2.cpp
 *
 * Unit tests for DFlash2DraftModel config parsing, SafetensorsHfArchive-backed
 * DFlash2ModelStore loading, and synthetic 2-layer DFlash2CpuRunner determinism,
 * numerical sanity, candidate path selector, and sliding-window KV rollback.
 */

#include "dflash2_model.h"
#include "ggml_dequant.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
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

void build_synthetic_dflash2_dir(const std::string &dir,
				 uint32_t sliding_window,
				 uint32_t block_size,
				 bool force_selector_override)
{
	const uint32_t H = 32u;
	const uint32_t I = 64u;
	const uint32_t L = 2u;
	const uint32_t n_heads = 4u;
	const uint32_t n_kv    = 2u;
	const uint32_t hd      = 8u;
	const uint32_t thid    = 24u;
	const uint32_t n_taps  = 2u;
	const uint32_t conv_k  = 2u;
	const uint32_t conv_g  = 8u;
	const uint32_t sel_r   = 16u;
	const uint32_t sel_k   = 4u;
	const uint32_t V       = 16u;
	const int32_t  mask_id = 15;

	std::string cfg_str =
		"{\n"
		"  \"architectures\": [\"DFlash2DraftModel\"],\n"
		"  \"model_type\": \"dflash2\",\n"
		"  \"vocab_size\": " + std::to_string(V) + ",\n"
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
		"    \"target_layer_ids\": [3, 7],\n"
		"    \"target_hidden_size\": " + std::to_string(thid) + ",\n"
		"    \"mask_token_id\": " + std::to_string(mask_id) + ",\n"
		"    \"conv_kernel_size\": " + std::to_string(conv_k) + ",\n"
		"    \"conv_group_size\": " + std::to_string(conv_g) + ",\n"
		"    \"selector_rank\": " + std::to_string(sel_r) + ",\n"
		"    \"selector_top_k\": " + std::to_string(sel_k) + "\n"
		"  }\n"
		"}\n";
	write_text_file(dir + "/config.json", cfg_str);

	std::vector<TensorSpec> ts;
	ts.push_back({"model.fc.weight", "BF16", {H, n_taps * thid}, make_det_weights(H * n_taps * thid, 1u, 0.2f)});
	ts.push_back({"model.hidden_norm.weight", "F32", {H}, std::vector<float>(H, 1.0f)});
	ts.push_back({"model.norm.weight", "F32", {H}, std::vector<float>(H, 1.0f)});
	ts.push_back({"model.embed_tokens.weight", "F32", {V, H}, make_det_weights(V * H, 2u, 0.4f)});

	std::vector<float> lm_head = make_det_weights(V * H, 3u, 0.3f);
	if (force_selector_override) {
		/* Make all lm_head rows nearly flat so the selector bilinear score dictates path choice. */
		lm_head = make_det_weights(V * H, 3u, 0.01f);
	}
	ts.push_back({"lm_head.weight", "F32", {V, H}, std::move(lm_head)});

	const uint32_t q_dim  = n_heads * hd;
	const uint32_t kv_dim = n_kv * hd;
	const uint32_t cg     = H / conv_g;

	const float w_scale = force_selector_override ? 0.01f : 0.2f;
	for (uint32_t l = 0u; l < L; l++) {
		const std::string pfx = "model.layers." + std::to_string(l) + ".";
		const uint32_t base = 100u * (l + 1u);
		ts.push_back({pfx + "input_layernorm.weight", "F32", {H}, std::vector<float>(H, 1.0f)});
		ts.push_back({pfx + "post_attention_layernorm.weight", "F32", {H}, std::vector<float>(H, 1.0f)});
		ts.push_back({pfx + "self_attn.q_proj.weight", "F32", {q_dim, H}, make_det_weights(q_dim * H, base + 1u, w_scale)});
		ts.push_back({pfx + "self_attn.k_proj.weight", "F32", {kv_dim, H}, make_det_weights(kv_dim * H, base + 2u, w_scale)});
		ts.push_back({pfx + "self_attn.v_proj.weight", "F32", {kv_dim, H}, make_det_weights(kv_dim * H, base + 3u, w_scale)});
		ts.push_back({pfx + "self_attn.o_proj.weight", "F32", {H, q_dim}, make_det_weights(H * q_dim, base + 4u, w_scale)});
		ts.push_back({pfx + "self_attn.q_norm.weight", "F32", {hd}, std::vector<float>(hd, 1.0f)});
		ts.push_back({pfx + "self_attn.k_norm.weight", "F32", {hd}, std::vector<float>(hd, 1.0f)});
		ts.push_back({pfx + "self_attn.dynamic_conv.kernel_proj.weight", "F32", {cg * conv_k, H},
			      make_det_weights(cg * conv_k * H, base + 5u, w_scale)});
		ts.push_back({pfx + "mlp.gate_proj.weight", "F32", {I, H}, make_det_weights(I * H, base + 6u, w_scale)});
		ts.push_back({pfx + "mlp.up_proj.weight", "F32", {I, H}, make_det_weights(I * H, base + 7u, w_scale)});
		ts.push_back({pfx + "mlp.down_proj.weight", "F32", {H, I}, make_det_weights(H * I, base + 8u, w_scale)});
		ts.push_back({pfx + "mlp.dynamic_conv.kernel_proj.weight", "F32", {cg * conv_k, H},
			      make_det_weights(cg * conv_k * H, base + 9u, w_scale)});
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
	ts.push_back({"selector.hidden_projection.weight", "F32", {sel_r, H}, std::move(hp)});
	ts.push_back({"selector.predecessor_codebook", "F32", {V, sel_r}, std::move(pr)});
	ts.push_back({"selector.successor_codebook", "F32", {V, sel_r}, std::move(su)});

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
	      "rank-R top-k bilinear selector chose planted 2 -> 5 -> 9 -> 11 path over greedy [0,0,0]");
}

} /* namespace */

int main()
{
	test_config_parsing();
	test_store_runner_determinism_and_rollback();
	test_selector_path_choice();

	if (g_fails == 0) {
		std::printf("[PASS] test_engine_dflash2\n");
		return 0;
	}
	std::fprintf(stderr, "[FAIL] test_engine_dflash2: %d failure(s)\n", g_fails);
	return 1;
}
