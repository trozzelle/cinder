/*
 * Cinder: tests/test_engine_eagle3.cpp
 *
 * Offline CPU + ASan tests for WS-3E PR 1:
 *   1. Eagle3Config JSON parsing & resolve_eagle3_tap_layers().
 *   2. Eagle3ModelStore safetensors loading (I64 d2t delta map, BOOL t2d mask,
 *      2*H concatenated [embed; hidden] midlayer weights, shared vs own tables).
 *   3. Eagle3CpuRunner commit_target_taps, draft_chain (with temporary KV rewind
 *      and compressed draft_vocab_size d2t mapping), rollback_kv, reset, and
 *      strong error safety.
 *   4. CpuRefBackend EAGLE-3 integration (load_eagle3_drafter, tap capture during
 *      run_layer_range_slot, commit_eagle3_taps, run_eagle3_draft_chain matching
 *      standalone Eagle3CpuRunner, and rollback/reset).
 */

#include "backend/common/backend.h"
#include "formats/eagle3_model.h"
#include "harness/mini_gguf.h"
#include "formats/model_store.h"
#include "runtime/spec/spec_drafter.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
	do {                                                                               \
		if (!(cond)) {                                                             \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
				     (msg));                                               \
			g_failures++;                                                      \
		}                                                                          \
	} while (0)

struct RawStTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

bool write_safetensors_file(const std::string &path, const std::vector<RawStTensor> &tensors)
{
	std::string hdr = "{";
	uint64_t    off = 0u;
	for (size_t i = 0u; i < tensors.size(); i++) {
		const auto &t = tensors[i];
		if (i > 0u)
			hdr += ",";
		hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
		for (size_t s = 0u; s < t.shape.size(); s++) {
			if (s > 0u)
				hdr += ",";
			hdr += std::to_string(t.shape[s]);
		}
		const uint64_t end = off + t.bytes.size();
		hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
		off = end;
	}
	hdr += "}";

	std::ofstream ofs(path, std::ios::out | std::ios::binary | std::ios::trunc);
	if (!ofs)
		return false;
	const uint64_t hdr_len = hdr.size();
	ofs.write(reinterpret_cast<const char *>(&hdr_len), 8);
	ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
	for (const auto &t : tensors) {
		if (!t.bytes.empty())
			ofs.write(reinterpret_cast<const char *>(t.bytes.data()),
				  static_cast<std::streamsize>(t.bytes.size()));
	}
	return static_cast<bool>(ofs);
}

RawStTensor make_f32_st(const std::string &name,
			const std::vector<uint64_t> &shape,
			const std::vector<float> &vals)
{
	RawStTensor t;
	t.name  = name;
	t.dtype = "F32";
	t.shape = shape;
	t.bytes.resize(vals.size() * sizeof(float));
	if (!vals.empty())
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	return t;
}

RawStTensor make_i64_st(const std::string &name, const std::vector<int64_t> &vals)
{
	RawStTensor t;
	t.name  = name;
	t.dtype = "I64";
	t.shape = {vals.size()};
	t.bytes.resize(vals.size() * sizeof(int64_t));
	if (!vals.empty())
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	return t;
}

RawStTensor make_bool_st(const std::string &name, const std::vector<uint8_t> &vals)
{
	RawStTensor t;
	t.name  = name;
	t.dtype = "BOOL";
	t.shape = {vals.size()};
	t.bytes = vals;
	return t;
}

std::vector<float> rand_vec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> out(n);
	for (size_t i = 0u; i < n; i++)
		out[i] = dist(rng);
	return out;
}

std::string write_synthetic_eagle3_dir(const std::string &tag,
				       uint32_t H,
				       uint32_t I,
				       uint32_t NH,
				       uint32_t NKV,
				       uint32_t V,
				       uint32_t DV,
				       const std::vector<uint32_t> &tap_ids,
				       bool include_embed,
				       bool include_head)
{
	const std::string dir =
		"/tmp/cinder_eagle3_" + tag + "_" + std::to_string(getpid());
	(void)mkdir(dir.c_str(), 0755);

	std::string taps_json = "[";
	for (size_t i = 0u; i < tap_ids.size(); i++) {
		if (i > 0u)
			taps_json += ",";
		taps_json += std::to_string(tap_ids[i]);
	}
	taps_json += "]";

	const std::string cfg_json =
		"{\n"
		"  \"hidden_size\": " + std::to_string(H) + ",\n"
		"  \"intermediate_size\": " + std::to_string(I) + ",\n"
		"  \"num_hidden_layers\": 1,\n"
		"  \"num_attention_heads\": " + std::to_string(NH) + ",\n"
		"  \"num_key_value_heads\": " + std::to_string(NKV) + ",\n"
		"  \"vocab_size\": " + std::to_string(V) + ",\n"
		"  \"draft_vocab_size\": " + std::to_string(DV) + ",\n"
		"  \"rms_norm_eps\": 1e-6,\n"
		"  \"rope_theta\": 10000.0,\n"
		"  \"eagle_config\": {\n"
		"    \"aux_hidden_state_layer_ids\": " + taps_json + "\n"
		"  }\n"
		"}\n";
	{
		std::ofstream ofs(dir + "/config.json", std::ios::out | std::ios::trunc);
		ofs << cfg_json;
	}

	std::mt19937 rng(777u);
	const uint32_t HD    = H / NH;
	const uint32_t ntaps = static_cast<uint32_t>(tap_ids.size());
	std::vector<RawStTensor> st;
	st.push_back(make_f32_st("fc.weight", {H, ntaps * H}, rand_vec(rng, static_cast<size_t>(H) * ntaps * H, 0.1f)));
	st.push_back(make_f32_st("norm.weight", {H}, std::vector<float>(H, 1.0f)));
	st.push_back(make_f32_st("midlayer.input_layernorm.weight", {H}, std::vector<float>(H, 1.0f)));
	st.push_back(make_f32_st("midlayer.hidden_norm.weight", {H}, std::vector<float>(H, 1.0f)));
	st.push_back(make_f32_st("midlayer.post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f)));
	st.push_back(make_f32_st("midlayer.self_attn.q_proj.weight", {NH * HD, 2u * H},
				 rand_vec(rng, static_cast<size_t>(NH) * HD * 2u * H, 0.1f)));
	st.push_back(make_f32_st("midlayer.self_attn.k_proj.weight", {NKV * HD, 2u * H},
				 rand_vec(rng, static_cast<size_t>(NKV) * HD * 2u * H, 0.1f)));
	st.push_back(make_f32_st("midlayer.self_attn.v_proj.weight", {NKV * HD, 2u * H},
				 rand_vec(rng, static_cast<size_t>(NKV) * HD * 2u * H, 0.1f)));
	st.push_back(make_f32_st("midlayer.self_attn.o_proj.weight", {H, NH * HD},
				 rand_vec(rng, static_cast<size_t>(H) * NH * HD, 0.1f)));
	st.push_back(make_f32_st("midlayer.mlp.gate_proj.weight", {I, H},
				 rand_vec(rng, static_cast<size_t>(I) * H, 0.1f)));
	st.push_back(make_f32_st("midlayer.mlp.up_proj.weight", {I, H},
				 rand_vec(rng, static_cast<size_t>(I) * H, 0.1f)));
	st.push_back(make_f32_st("midlayer.mlp.down_proj.weight", {H, I},
				 rand_vec(rng, static_cast<size_t>(H) * I, 0.1f)));
	if (include_embed)
		st.push_back(make_f32_st("embed_tokens.weight", {V, H}, rand_vec(rng, static_cast<size_t>(V) * H, 0.2f)));
	if (include_head)
		st.push_back(make_f32_st("lm_head.weight", {DV, H}, rand_vec(rng, static_cast<size_t>(DV) * H, 0.2f)));
	if (DV < V) {
		/* Map draft_id i -> target_id (2 * i + 1), stored as delta d2t[i] = target_id - i = i + 1 */
		std::vector<int64_t> d2t(DV);
		std::vector<uint8_t> t2d(V, 0u);
		for (uint32_t i = 0u; i < DV; i++) {
			const uint32_t tid = (2u * i + 1u) % V;
			d2t[i]   = static_cast<int64_t>(tid) - static_cast<int64_t>(i);
			t2d[tid] = 1u;
		}
		st.push_back(make_i64_st("d2t", d2t));
		st.push_back(make_bool_st("t2d", t2d));
	}

	if (!write_safetensors_file(dir + "/model.safetensors", st))
		std::abort();
	return dir;
}

void cleanup_dir(const std::string &dir)
{
	(void)unlink((dir + "/config.json").c_str());
	(void)unlink((dir + "/model.safetensors").c_str());
	(void)rmdir(dir.c_str());
}

void test_config_and_tap_resolution()
{
	cinder::Eagle3Config cfg;
	CHECK(cinder::resolve_eagle3_tap_layers(cfg, 32u) == std::vector<uint32_t>({1u, 15u, 28u}),
	      "default 3-layer post-layer triplet for L=32 is [1, 15, 28]");
	CHECK(cinder::resolve_eagle3_tap_layers(cfg, 7u) == std::vector<uint32_t>({1u, 2u, 3u}),
	      "default 3-layer post-layer triplet for L=7 is [1, 2, 3]");
	CHECK(cinder::resolve_eagle3_tap_layers(cfg, 6u) == std::vector<uint32_t>({0u, 3u, 5u}),
	      "small-model tap fallback for L=6 avoids duplicate [1, 2, 2]");
	CHECK(cinder::resolve_eagle3_tap_layers(cfg, 4u) == std::vector<uint32_t>({0u, 2u, 3u}),
	      "small-model tap fallback for L=4");

	cinder::JsonValue root;
	std::string err;
	const std::string j = R"({
		"hidden_size": 64,
		"intermediate_size": 128,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"vocab_size": 48,
		"draft_vocab_size": 16,
		"eagle_config": { "aux_hidden_state_layer_ids": [0, 1] }
	})";
	CHECK(cinder::json_parse(j, root, &err) == 0, "json_parse valid eagle3 config");
	CHECK(cinder::parse_eagle3_config_json(root, cfg, &err) == 0, "parse_eagle3_config_json succeeds");
	CHECK(cfg.head_dim == 16u && cfg.draft_vocab_size == 16u && cfg.target_layer_ids.size() == 2u,
	      "parsed Eagle3Config fields match");

	/* Standard HF eagle_aux_hidden_state_layer_ids (root) and eagle_config.layer_ids */
	cinder::JsonValue hf_root;
	const std::string j_hf_root = R"({
		"hidden_size": 64,
		"intermediate_size": 128,
		"num_attention_heads": 4,
		"vocab_size": 48,
		"eagle_aux_hidden_state_layer_ids": [1, 15, 28]
	})";
	CHECK(cinder::json_parse(j_hf_root, hf_root, &err) == 0, "json_parse root eagle_aux_hidden_state_layer_ids");
	CHECK(cinder::parse_eagle3_config_json(hf_root, cfg, &err) == 0 &&
		      cfg.target_layer_ids == std::vector<uint32_t>({1u, 15u, 28u}),
	      "root eagle_aux_hidden_state_layer_ids parsed");

	cinder::JsonValue ec_layer_ids;
	const std::string j_ec_lids = R"({
		"hidden_size": 64,
		"intermediate_size": 128,
		"num_attention_heads": 4,
		"vocab_size": 48,
		"eagle_config": { "layer_ids": [2, 10, 20] }
	})";
	CHECK(cinder::json_parse(j_ec_lids, ec_layer_ids, &err) == 0, "json_parse eagle_config.layer_ids");
	CHECK(cinder::parse_eagle3_config_json(ec_layer_ids, cfg, &err) == 0 &&
		      cfg.target_layer_ids == std::vector<uint32_t>({2u, 10u, 20u}),
	      "eagle_config.layer_ids parsed");

	/* Invalid draft_vocab_size > vocab_size rejected */
	cinder::JsonValue bad;
	CHECK(cinder::json_parse(
		      R"({"hidden_size":32,"intermediate_size":64,"num_attention_heads":2,"vocab_size":16,"draft_vocab_size":32})",
		      bad, &err) == 0,
	      "parse bad json");
	CHECK(cinder::parse_eagle3_config_json(bad, cfg, &err) == -EINVAL,
	      "draft_vocab_size > vocab_size rejected with -EINVAL");
}

void test_store_and_cpu_runner_compressed_vocab()
{
	constexpr uint32_t H = 32u, I = 64u, NH = 2u, NKV = 1u, V = 48u, DV = 16u;
	const std::string dir =
		write_synthetic_eagle3_dir("runner", H, I, NH, NKV, V, DV, {0u, 1u}, true, true);

	cinder::Eagle3ModelStore store;
	std::string err;
	CHECK(store.open(dir, 2u, &err) == 0, ("Eagle3ModelStore::open failed: " + err).c_str());
	CHECK(store.weights().d2t_target_ids.size() == DV, "d2t table decoded with DV entries");
	CHECK(store.weights().t2d_mask.size() == V, "t2d mask loaded with V entries");
	for (uint32_t i = 0u; i < DV; i++) {
		CHECK(store.weights().d2t_target_ids[i] == static_cast<int32_t>(2u * i + 1u),
		      "d2t delta decoding target_id = draft_id + d2t[draft_id]");
	}

	cinder::Eagle3CpuRunner runner;
	CHECK(runner.init(store, &err, V) == 0, ("Eagle3CpuRunner::init failed: " + err).c_str());

	std::mt19937 rng(99u);
	const std::vector<int32_t> prompt = {5, 6, 7, 8};
	const std::vector<float>   taps   = rand_vec(rng, prompt.size() * 2u * H, 0.3f);
	CHECK(runner.commit_target_taps(prompt.data(), taps.data(),
					static_cast<uint32_t>(prompt.size()), 0u, nullptr, &err) == 0,
	      ("commit_target_taps failed: " + err).c_str());
	CHECK(runner.kv_len() == 3u, "4 prompt tokens advance EAGLE-3 KV by 3 (last seeds anchor)");
	CHECK(runner.has_seed_hidden(), "seed_hidden ready after commit_target_taps");

	std::vector<int32_t> toks1, toks2;
	std::vector<float>   logits1;
	CHECK(runner.draft_chain(9, 4u, 4u, nullptr, nullptr, toks1, &logits1, &err) == 0,
	      ("draft_chain #1 failed: " + err).c_str());
	CHECK(toks1.size() == 4u, "draft_chain returned 4 tokens");
	CHECK(logits1.size() == 4u * V, "out_logits expanded to [4, V]");
	CHECK(runner.kv_len() == 3u, "draft_chain rolled back temporary KV rows");
	for (int32_t t : toks1) {
		CHECK(t >= 0 && static_cast<uint32_t>(t) < V && (t % 2) == 1,
		      "drafted token mapped through compressed d2t table");
	}

	/* Re-running the same draft_chain must be 100% deterministic (proves clean temporary KV rewind) */
	CHECK(runner.draft_chain(9, 4u, 4u, nullptr, nullptr, toks2, nullptr, &err) == 0,
	      "draft_chain #2 succeeded");
	CHECK(toks1 == toks2, "draft_chain deterministic after temporary KV rewind");

	/* Error safety: out-of-range anchor leaves runner unchanged */
	std::vector<int32_t> bad_toks;
	CHECK(runner.draft_chain(static_cast<int32_t>(V) + 5, 4u, 2u, nullptr, nullptr, bad_toks, nullptr, &err) ==
		      -EINVAL,
	      "out-of-range anchor rejected with -EINVAL");
	CHECK(runner.kv_len() == 3u, "failed draft_chain preserves kv_len");

	/* Out-of-range tokens in commit_target_taps rejected upfront with zero state mutation */
	const int32_t bad_first[2] = {-1, 5};
	CHECK(runner.commit_target_taps(bad_first, taps.data(), 2u, 0u,
					[&](const int32_t *, size_t, float *) {
						CHECK(false, "embed_fn must not run on invalid tokens");
					},
					&err) == -EINVAL,
	      "commit_target_taps rejects invalid tokens[0] even when !use_prev");
	CHECK(runner.kv_len() == 3u && runner.has_seed_hidden(),
	      "failed commit_target_taps preserves kv_len and seed_hidden");

	const int32_t bad_tail[2] = {5, static_cast<int32_t>(V) + 3};
	CHECK(runner.commit_target_taps(bad_tail, taps.data(), 2u, 4u,
					[&](const int32_t *, size_t, float *) {
						CHECK(false, "embed_fn must not run on out-of-range tail token");
					},
					&err) == -EINVAL,
	      "commit_target_taps rejects out-of-range token under embed_fn");
	CHECK(runner.kv_len() == 3u && runner.has_seed_hidden(),
	      "failed commit_target_taps with embed_fn preserves runner state");

	/* Rollback beyond kv_len fails with -ERANGE; partial rollback invalidates stale seed_hidden */
	CHECK(runner.rollback_kv(10u, &err) == -ERANGE, "rollback past kv_len returns -ERANGE");
	CHECK(runner.rollback_kv(2u, &err) == 0 && runner.kv_len() == 2u, "valid rollback updates kv_len");
	CHECK(!runner.has_seed_hidden(), "partial rollback invalidates stale tail seed_hidden");
	CHECK(runner.draft_chain(9, 0u, 2u, nullptr, nullptr, bad_toks, nullptr, &err) == -EINVAL,
	      "pos == 0 rejected with -EINVAL");
	runner.reset();
	CHECK(runner.kv_len() == 0u && !runner.has_seed_hidden(), "reset clears KV and seed_hidden");

	/* Uncompressed draft_vocab_size == vocab_size still validates non-empty d2t length and bounds */
	cinder::Eagle3Config  full_cfg = store.config();
	cinder::Eagle3Weights full_w   = store.weights();
	full_cfg.draft_vocab_size      = V;
	full_w.lm_head_w.clear();
	full_w.d2t_target_ids = {0, 1}; /* non-empty but length != V */
	CHECK(runner.init(full_cfg, full_w, &err, V) == -EINVAL,
	      "init rejects non-empty d2t with length != draft_vocab_size when DV == V");
	full_w.d2t_target_ids.assign(V, 0);
	full_w.d2t_target_ids[V - 1u] = static_cast<int32_t>(V);
	CHECK(runner.init(full_cfg, full_w, &err, V) == -EINVAL,
	      "init rejects out-of-range d2t entry when DV == V");

	cleanup_dir(dir);
}

void test_cpu_backend_eagle3_integration()
{
	/* Write a 2-layer synthetic target GGUF (V=48, D=32) and a matching shared-embed EAGLE-3 sidecar. */
	const std::string gguf_path =
		cinder::test_synth::write_cycle_model(1337u, 6u, /*with_mtp=*/false, "eagle3_tgt");
	const std::string e3_dir =
		write_synthetic_eagle3_dir("backend", 32u, 64u, 2u, 1u, 48u, 16u, {0u, 1u},
					   /*include_embed=*/false, /*include_head=*/true);

	std::unique_ptr<cinder::ModelStore> store;
	cinder::ModelConfig cfg;
	std::string err;
	CHECK(cinder::open_model_store(gguf_path, store, &err) == 0 && store, "open target GGUF");
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse target config");

	auto cpu = cinder::create_cpu_backend();
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load_model");
	cinder::KvPoolConfig kvc{};
	kvc.max_seq_len = 64u;
	kvc.max_slots   = 1u;
	CHECK(cpu->alloc_state_paged(kvc) == 0, "cpu alloc_state_paged");
	cinder::SidecarDrafterHost *host = cpu->sidecar_drafter_host();
	CHECK(host != nullptr, "CPU backend exposes SidecarDrafterHost");
	CHECK(!host->has_loaded(cinder::SidecarDrafterKind::Eagle3),
	      "has_loaded(Eagle3) false before load");
	CHECK(host->load(cinder::SidecarDrafterKind::Eagle3, e3_dir, &err) == 0,
	      ("CpuRefBackend sidecar load(Eagle3) failed: " + err).c_str());
	CHECK(host->has_loaded(cinder::SidecarDrafterKind::Eagle3),
	      "has_loaded(Eagle3) true after load");

	/* Capture target state at pos=1 (after token 5) for clean DeltaNet+KV rollback parity test */
	const std::vector<int32_t> prompt = {5, 6, 7, 8};
	cinder::StateSnapshot      snap_pos1;
	CHECK(cpu->embed_tokens(prompt.data(), 1u) == 0, "cpu embed_tokens[0]");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0, "cpu target pos=0");
	CHECK(cpu->capture_state_snapshot(1u, 0u, snap_pos1) == 0, "capture target snapshot at pos=1");
	cpu->reset_state();

	/* Run target prefill on 4 tokens, commit taps, and draft a 3-token chain */
	CHECK(cpu->embed_tokens(prompt.data(), 4u) == 0, "cpu embed_tokens");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0, "cpu run_layer_range_slot");
	CHECK(host->commit_taps(prompt.data(), 4u) == 0, "cpu commit_taps");

	cinder::SidecarDraftResult res1, res2;
	CHECK(host->propose(9, 4u, 3u, res1, false, &err) == 0,
	      ("cpu propose failed: " + err).c_str());
	CHECK(res1.tokens.size() == 3u, "cpu EAGLE-3 drafted 3 tokens");
	CHECK(host->propose(9, 4u, 3u, res2, false, &err) == 0, "cpu propose repeat");
	CHECK(res1.tokens == res2.tokens, "cpu EAGLE-3 deterministic on repeat");

	CHECK(host->propose(9, 4u, 3u, res2, true, &err) == 0, "cpu propose with logits");
	CHECK(res1.tokens == res2.tokens, "cpu EAGLE-3 deterministic with logits");
	std::vector<float> ref_logits = std::move(res2.logits);

	/*
	 * Out-of-range accepted_tokens in commit_taps must fail with -EINVAL
	 * before resetting or mutating previously committed drafter state.
	 */
	const std::vector<int32_t> bad_prompt = {static_cast<int32_t>(cfg.vocab_size) + 1, 6};
	CHECK(cpu->embed_tokens(prompt.data(), 2u) == 0, "cpu embed_tokens for invalid commit check");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 10u, 2u) == 0,
	      "cpu run_layer_range_slot at pos 10");
	CHECK(host->commit_taps(bad_prompt.data(), 2u) == -EINVAL,
	      "commit_taps rejects out-of-range token under target embed_fn");
	cinder::SidecarDraftResult res_after_bad;
	CHECK(host->propose(9, 4u, 3u, res_after_bad, false, &err) == 0 &&
	              res_after_bad.tokens == res1.tokens,
	      "failed commit_taps preserves prior committed drafter state");

	/*
	 * Partial rollback_kv(1) must rewind eagle3_next_pos_ to 1 (not leave it at 4)
	 * so resuming commit_taps at pos=1 retains KV slot 0 and matches uninterrupted parity.
	 */
	CHECK(cpu->restore_state_snapshot(snap_pos1) == 0, "restore target state to pos=1");
	CHECK(host->rollback_kv(1u, &err) == 0, "partial rollback_kv(1) succeeds");
	const std::vector<int32_t> tail_tokens = {6, 7, 8};
	CHECK(cpu->embed_tokens(tail_tokens.data(), 3u) == 0, "cpu embed_tokens for resumed tail");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 1u, 3u) == 0,
	      "cpu run_layer_range_slot at rewound pos=1");
	CHECK(host->commit_taps(tail_tokens.data(), 3u) == 0,
	      "resumed commit_taps at pos=1 succeeds without wiping retained KV");
	cinder::SidecarDraftResult resumed_res;
	CHECK(host->propose(9, 4u, 3u, resumed_res, true, &err) == 0,
	      ("resumed propose failed: " + err).c_str());
	CHECK(resumed_res.tokens == res1.tokens && resumed_res.logits == ref_logits,
	      "partial rollback + resumed commit matches uninterrupted draft parity");

	/* Position mismatch in propose resets and rejects cleanly */
	cinder::SidecarDraftResult bad_res;
	CHECK(host->propose(9, 99u, 2u, bad_res, false, &err) == -EINVAL,
	      "mismatched draft pos returns -EINVAL");

	/* Reset clears state without unloading weights */
	CHECK(host->reset_state() == 0 && host->has_loaded(cinder::SidecarDrafterKind::Eagle3),
	      "reset_state keeps drafter loaded");

	/* Compressed draft_vocab_size < vocab_size without lm_head.weight must fail at load time */
	const std::string e3_no_head =
		write_synthetic_eagle3_dir("backend_nohead", 32u, 64u, 2u, 1u, 48u, 16u, {0u, 1u},
					   /*include_embed=*/false, /*include_head=*/false);
	CHECK(host->load(cinder::SidecarDrafterKind::Eagle3, e3_no_head, &err) == -EINVAL,
	      "load(Eagle3) rejects compressed draft_vocab_size missing lm_head.weight");
	cleanup_dir(e3_no_head);

	/* Reloading target model clears EAGLE-3 state cleanly */
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu reload clears eagle3");
	CHECK(!host->has_loaded(cinder::SidecarDrafterKind::Eagle3),
	      "has_loaded(Eagle3) false after clear_weights/reload");

	cleanup_dir(e3_dir);
	(void)unlink(gguf_path.c_str());
}

} /* namespace */

int main()
{
	test_config_and_tap_resolution();
	test_store_and_cpu_runner_compressed_vocab();
	test_cpu_backend_eagle3_integration();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_eagle3: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_eagle3: PASS\n");
	return 0;
}
