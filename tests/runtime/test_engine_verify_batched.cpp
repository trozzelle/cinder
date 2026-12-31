/*
 * Cinder: tests/test_engine_verify_batched.cpp
 *
 * Parity & contract tests for WS-3D PR 2 (validate_verify_batch_items and
 * ComputeBackend::run_layer_range_verify_batched across CPU and Metal):
 *   1. validate_verify_batch_items accepts contiguous ascending per-slot runs
 *      and rejects interleaved, non-consecutive, duplicate, or oversized batches.
 *   2. run_layer_range_batched retains strict unique-slot -EINVAL contract.
 *   3. Multi-slot verify parity on a pure-attention Llama model (slot 0: 3 tokens,
 *      slot 1: 2 tokens, slot 2: 1 token) matches independent single-slot
 *      run_layer_range_slot() logits within < 1e-4 (CPU) and < 5e-3 (Metal).
 *   4. Hybrid recurrent models (DeltaNet) return -ENOTSUP on repeated-slot
 *      run_layer_range_verify_batched so callers fall back safely.
 */

#include "backend/common/backend.h"
#include "harness/mini_gguf.h"
#include "formats/model_store.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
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

std::vector<float> rvec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> out(n);
	for (size_t i = 0u; i < n; i++)
		out[i] = dist(rng);
	return out;
}

std::string write_tiny_llama_gguf(uint32_t seed)
{
	std::mt19937 rng(seed);
	constexpr uint32_t V = 48u, D = 32u, NH = 2u, NKV = 1u, HD = 16u, DFF = 64u, NL = 2u;
	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "llama");
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_u32("llama.vocab_size", V);
	w.add_u32("llama.context_length", 64u);
	w.add_u32("llama.embedding_length", D);
	w.add_u32("llama.block_count", NL);
	w.add_u32("llama.feed_forward_length", DFF);
	w.add_u32("llama.attention.head_count", NH);
	w.add_u32("llama.attention.head_count_kv", NKV);
	w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("llama.rope.freq_base", 10000.0f);
	w.add_u32("llama.rope.dimension_count", HD);

	std::vector<std::string> vocab(V);
	for (uint32_t i = 0u; i < V; i++)
		vocab[i] = "t" + std::to_string(i);
	vocab[1] = "</s>";
	w.add_str_arr("tokenizer.ggml.tokens", vocab);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	w.add_f32_tensor("token_embd.weight", {D, V}, rvec(rng, D * V, 0.3f));
	w.add_f32_tensor("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
	w.add_f32_tensor("output.weight", {D, V}, rvec(rng, D * V, 0.3f));
	for (uint32_t l = 0u; l < NL; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor(p + "attn_q.weight", {D, NH * HD}, rvec(rng, D * NH * HD, 0.15f));
		w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, 0.15f));
		w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, 0.15f));
		w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D}, rvec(rng, NH * HD * D, 0.15f));
		w.add_f32_tensor(p + "ffn_gate.weight", {D, DFF}, rvec(rng, D * DFF, 0.15f));
		w.add_f32_tensor(p + "ffn_up.weight", {D, DFF}, rvec(rng, D * DFF, 0.15f));
		w.add_f32_tensor(p + "ffn_down.weight", {DFF, D}, rvec(rng, DFF * D, 0.15f));
	}
	const std::string path =
		"/tmp/cinder_vbatch_llama_" + std::to_string(seed) + "_" + std::to_string(getpid()) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

void test_validator()
{
	using cinder::BatchItem;
	using cinder::validate_verify_batch_items;

	bool rep = false;
	const BatchItem ok[] = {{0u, 5u}, {0u, 6u}, {0u, 7u}, {2u, 3u}, {2u, 4u}, {1u, 9u}};
	CHECK(validate_verify_batch_items(ok, 6u, 4u, 64u, &rep) == 0 && rep,
	      "accepts contiguous ascending runs per slot and detects repetition");

	const BatchItem uniq[] = {{0u, 5u}, {1u, 3u}, {2u, 9u}};
	CHECK(validate_verify_batch_items(uniq, 3u, 4u, 64u, &rep) == 0 && !rep,
	      "accepts unique slots with rep=false");

	const BatchItem interleaved[] = {{0u, 5u}, {1u, 3u}, {0u, 6u}};
	CHECK(validate_verify_batch_items(interleaved, 3u, 4u, 64u) == -EINVAL,
	      "rejects interleaved slot runs");

	const BatchItem gap[] = {{0u, 5u}, {0u, 7u}};
	CHECK(validate_verify_batch_items(gap, 2u, 4u, 64u) == -EINVAL,
	      "rejects non-consecutive positions within a slot");

	const BatchItem dup_pos[] = {{0u, 5u}, {0u, 5u}};
	CHECK(validate_verify_batch_items(dup_pos, 2u, 4u, 64u) == -EINVAL,
	      "rejects duplicate position within a slot");

	CHECK(validate_verify_batch_items(nullptr, 1u, 4u, 64u) == -EINVAL, "rejects null items");
	CHECK(validate_verify_batch_items(ok, 0u, 4u, 64u) == 0, "empty batch is no-op");

	CHECK(cinder::verify_batch_max_slot_run(ok, 6u) == 3u, "max_slot_run detects run of 3");
	CHECK(cinder::verify_batch_max_slot_run(uniq, 3u) == 1u, "max_slot_run is 1 for unique slots");
	CHECK(cinder::verify_batch_max_slot_run(nullptr, 1u) == 0u, "max_slot_run null returns 0");
	CHECK(cinder::verify_batch_max_slot_run(ok, 0u) == 0u, "max_slot_run empty returns 0");
}

void run_backend_verify_parity(const std::string &llama_path,
			       cinder::ComputeBackend &ref_cpu,
			       cinder::ComputeBackend &dut,
			       float tol,
			       const char *label)
{
	std::unique_ptr<cinder::ModelStore> store;
	cinder::ModelConfig cfg;
	std::string err;
	CHECK(cinder::open_model_store(llama_path, store, &err) == 0 && store, "open llama store");
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse llama config");

	cinder::KvPoolConfig kvc{};
	kvc.max_seq_len = 64u;
	kvc.max_slots   = 4u;

	CHECK(ref_cpu.load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "ref load");
	CHECK(ref_cpu.alloc_state_paged(kvc) == 0, "ref alloc");
	CHECK(dut.load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "dut load");
	CHECK(dut.alloc_state_paged(kvc) == 0, "dut alloc");

	/* Prefill 3 slots with distinct histories */
	const std::vector<int32_t> p0 = {3, 4, 5, 6, 7};
	const std::vector<int32_t> p1 = {10, 11, 12};
	const std::vector<int32_t> p2 = {20, 21, 22, 23};

	auto prefill_both = [&](uint32_t sid, const std::vector<int32_t> &toks) {
		const uint32_t n = static_cast<uint32_t>(toks.size());
		CHECK(ref_cpu.embed_tokens(toks.data(), n) == 0, "ref prefill embed");
		CHECK(ref_cpu.run_layer_range_slot(0u, cfg.n_layers, sid, 0u, n) == 0, "ref prefill layers");
		CHECK(dut.embed_tokens(toks.data(), n) == 0, "dut prefill embed");
		CHECK(dut.run_layer_range_slot(0u, cfg.n_layers, sid, 0u, n) == 0, "dut prefill layers");
		CHECK(dut.sync() == 0, "dut prefill sync");
	};
	prefill_both(0u, p0);
	prefill_both(1u, p1);
	prefill_both(2u, p2);

	/* Verify tokens: slot 0 gets 3 tokens [pos 5,6,7], slot 1 gets 2 [pos 3,4], slot 2 gets 1 [pos 4] */
	const std::vector<int32_t> v0 = {8, 9, 10};
	const std::vector<int32_t> v1 = {13, 14};
	const std::vector<int32_t> v2 = {24};
	const uint32_t V = cfg.vocab_size;

	std::vector<float> ref_logits(6u * V);
	CHECK(ref_cpu.embed_tokens(v0.data(), 3u) == 0, "ref v0 embed");
	CHECK(ref_cpu.run_layer_range_slot(0u, cfg.n_layers, 0u, 5u, 3u) == 0, "ref v0 run");
	CHECK(ref_cpu.final_norm_and_lm_head(3u, false, ref_logits.data()) == 0, "ref v0 head");

	CHECK(ref_cpu.embed_tokens(v1.data(), 2u) == 0, "ref v1 embed");
	CHECK(ref_cpu.run_layer_range_slot(0u, cfg.n_layers, 1u, 3u, 2u) == 0, "ref v1 run");
	CHECK(ref_cpu.final_norm_and_lm_head(2u, false, ref_logits.data() + 3u * V) == 0, "ref v1 head");

	CHECK(ref_cpu.embed_tokens(v2.data(), 1u) == 0, "ref v2 embed");
	CHECK(ref_cpu.run_layer_range_slot(0u, cfg.n_layers, 2u, 4u, 1u) == 0, "ref v2 run");
	CHECK(ref_cpu.final_norm_and_lm_head(1u, false, ref_logits.data() + 5u * V) == 0, "ref v2 head");

	/* Now run ONE single batched verify forward pass on dut! */
	const std::vector<int32_t> all_toks = {8, 9, 10, 13, 14, 24};
	const cinder::BatchItem    items[6] = {
		{0u, 5u}, {0u, 6u}, {0u, 7u}, {1u, 3u}, {1u, 4u}, {2u, 4u}};

	/* Existing run_layer_range_batched MUST still reject duplicate slot_ids with -EINVAL */
	CHECK(dut.embed_tokens(all_toks.data(), 6u) == 0, "dut embed");
	CHECK(dut.run_layer_range_batched(0u, cfg.n_layers, items, 6u) == -EINVAL,
	      "run_layer_range_batched still rejects repeated slots with -EINVAL");

	std::vector<float> dut_logits(6u * V);
	CHECK(dut.embed_tokens(all_toks.data(), 6u) == 0, "dut verify embed");
	CHECK(dut.run_layer_range_verify_batched(0u, cfg.n_layers, items, 6u) == 0,
	      (std::string(label) + ": run_layer_range_verify_batched succeeded").c_str());
	CHECK(dut.final_norm_and_lm_head(6u, false, dut_logits.data()) == 0, "dut verify head");
	CHECK(dut.sync() == 0, "dut verify sync");

	float max_diff = 0.0f;
	for (size_t i = 0u; i < ref_logits.size(); i++)
		max_diff = std::max(max_diff, std::fabs(ref_logits[i] - dut_logits[i]));
	CHECK(max_diff <= tol,
	      (std::string(label) + ": verify_batched logits match per-slot reference (max_diff=" +
	       std::to_string(max_diff) + ")")
		      .c_str());
}

void test_recurrent_model_returns_enotsup()
{
	const std::string rec_path =
		cinder::test_synth::write_cycle_model(2026u, 4u, /*with_mtp=*/false, "vbatch_rec");
	std::unique_ptr<cinder::ModelStore> store;
	cinder::ModelConfig cfg;
	std::string err;
	CHECK(cinder::open_model_store(rec_path, store, &err) == 0 && store, "open rec store");
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse rec config");

	auto cpu = cinder::create_cpu_backend();
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "rec load");
	cinder::KvPoolConfig kvc{};
	kvc.max_seq_len = 64u;
	kvc.max_slots   = 2u;
	CHECK(cpu->alloc_state_paged(kvc) == 0, "rec alloc");

	const int32_t           toks[2]  = {5, 6};
	const cinder::BatchItem items[2] = {{0u, 0u}, {0u, 1u}};
	CHECK(cpu->embed_tokens(toks, 2u) == 0, "rec embed");
	CHECK(cpu->run_layer_range_verify_batched(0u, cfg.n_layers, items, 2u) == -ENOTSUP,
	      "recurrent model returns -ENOTSUP on repeated-slot verify_batched");
	(void)unlink(rec_path.c_str());
}

void test_swa_ring_overflow(const std::string &llama_path,
			    cinder::ComputeBackend &dut,
			    const char *label)
{
	std::unique_ptr<cinder::ModelStore> store;
	cinder::ModelConfig cfg;
	std::string err;
	CHECK(cinder::open_model_store(llama_path, store, &err) == 0 && store, "open swa store");
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse swa config");
	cfg.sliding_window        = 16u;
	cfg.layer_sliding_windows = {16u, 0u};

	cinder::KvPoolConfig kvc{};
	kvc.max_seq_len   = 128u;
	kvc.max_slots     = 6u;
	kvc.prefill_chunk = 4u; /* ring_blocks = 3 (< max_blocks = 8) */
	CHECK(dut.load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "swa load");
	CHECK(dut.alloc_state_paged(kvc) == 0, "swa alloc");

	/* 20 tokens split across 5 slots (max_slot_run = 4 <= prefill_chunk 4): MUST succeed. */
	std::vector<int32_t> toks_ok(20u, 3);
	std::vector<cinder::BatchItem> items_ok;
	for (uint32_t s = 0u; s < 5u; s++) {
		for (uint32_t p = 0u; p < 4u; p++)
			items_ok.push_back({s, p});
	}
	CHECK(dut.embed_tokens(toks_ok.data(), 20u) == 0, "swa ok embed");
	CHECK(dut.run_layer_range_verify_batched(0u, cfg.n_layers, items_ok.data(), 20u) == 0,
	      (std::string(label) + ": SWA verify_batched within ring chunk succeeds").c_str());
	CHECK(dut.sync() == 0, "swa ok sync");

	/* Single-slot run of 18 tokens (swa_ring_blocks_for(16, 128, 18) = 4 > 3): MUST fail -EINVAL. */
	std::vector<int32_t> toks_18(18u, 4);
	std::vector<cinder::BatchItem> items_18;
	for (uint32_t p = 0u; p < 18u; p++)
		items_18.push_back({5u, p});
	CHECK(dut.embed_tokens(toks_18.data(), 18u) == 0, "swa 18 embed");
	CHECK(dut.run_layer_range_verify_batched(0u, cfg.n_layers, items_18.data(), 18u) == -EINVAL,
	      (std::string(label) + ": single-slot verify run exceeding SWA ring returns -EINVAL").c_str());

	/* Mixed batch (slot 0: 2 tokens, slot 5: 18 tokens; max_slot_run = 18): MUST also fail -EINVAL. */
	std::vector<int32_t> toks_mix(20u, 5);
	std::vector<cinder::BatchItem> items_mix = {{0u, 4u}, {0u, 5u}};
	for (uint32_t p = 0u; p < 18u; p++)
		items_mix.push_back({5u, p});
	CHECK(dut.embed_tokens(toks_mix.data(), 20u) == 0, "swa mix embed");
	CHECK(dut.run_layer_range_verify_batched(0u, cfg.n_layers, items_mix.data(), 20u) == -EINVAL,
	      (std::string(label) + ": mixed verify batch with one oversized slot run returns -EINVAL")
		      .c_str());
}

void test_metal_scratch_under_sized_fails_without_wiping(const std::string &llama_path)
{
	std::unique_ptr<cinder::ModelStore> store;
	cinder::ModelConfig cfg;
	std::string err;
	CHECK(cinder::open_model_store(llama_path, store, &err) == 0 && store, "open scratch store");
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse scratch config");

	cinder::KvPoolConfig kvc{};
	kvc.max_seq_len = 256u;
	kvc.max_slots   = 2u;

	auto cpu = cinder::create_cpu_backend();
	auto mtl = cinder::create_metal_backend(nullptr);
	CHECK(mtl != nullptr, "create metal for scratch test");
	if (!mtl)
		return;

	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu scratch load");
	CHECK(cpu->alloc_state_paged(kvc) == 0, "cpu scratch alloc");
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "mtl scratch load");
	CHECK(mtl->alloc_state_paged(kvc) == 0, "mtl scratch alloc");

	const int32_t           toks2[2]  = {3, 4};
	const cinder::BatchItem items2[2] = {{0u, 0u}, {0u, 1u}};
	/* Before embed_tokens(), scratch_tokens_ == 0 and hidden_buf_ == nil -> must fail -EINVAL. */
	CHECK(mtl->run_layer_range_verify_batched(0u, cfg.n_layers, items2, 2u) == -EINVAL,
	      "Metal verify_batched before embed_tokens returns -EINVAL");

	const uint32_t V = cfg.vocab_size;
	std::vector<float> ref_logits(2u * V);
	CHECK(cpu->embed_tokens(toks2, 2u) == 0, "cpu ref embed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 2u) == 0, "cpu ref run");
	CHECK(cpu->final_norm_and_lm_head(2u, false, ref_logits.data()) == 0, "cpu ref head");

	/* embed_tokens(2) sizes Metal scratch_tokens_ = 128 and populates hidden_buf_. */
	CHECK(mtl->embed_tokens(toks2, 2u) == 0, "mtl embed 2");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 2u) == 0, "mtl run 2");
	CHECK(mtl->sync() == 0, "mtl sync 2");

	/* Oversized verify batch (129 > scratch_tokens_ 128) must return -EINVAL without wiping hidden_buf_. */
	std::vector<cinder::BatchItem> items129;
	for (uint32_t p = 0u; p < 129u; p++)
		items129.push_back({1u, p});
	CHECK(mtl->run_layer_range_verify_batched(0u, cfg.n_layers, items129.data(), 129u) == -EINVAL,
	      "Metal verify_batched with scratch_tokens_ < n_items returns -EINVAL");

	std::vector<float> actual_logits(2u * V);
	CHECK(mtl->final_norm_and_lm_head(2u, false, actual_logits.data()) == 0, "mtl head after rejected verify");
	CHECK(mtl->sync() == 0, "mtl head sync");
	float max_diff = 0.0f;
	for (size_t i = 0u; i < ref_logits.size(); i++)
		max_diff = std::max(max_diff, std::fabs(ref_logits[i] - actual_logits[i]));
	CHECK(max_diff <= 5e-3f,
	      ("Metal hidden_buf_ preserved after -EINVAL verify_batched (max_diff=" +
	       std::to_string(max_diff) + ")")
		      .c_str());
}

} /* namespace */

int main(int argc, char **argv)
{
	bool cpu_only = false;
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--cpu-only") == 0)
			cpu_only = true;
	}

	test_validator();
	test_recurrent_model_returns_enotsup();

	const std::string llama_path = write_tiny_llama_gguf(9001u);
	{
		auto ref = cinder::create_cpu_backend();
		auto dut = cinder::create_cpu_backend();
		run_backend_verify_parity(llama_path, *ref, *dut, 1e-4f, "CPU");
	}
	{
		auto cpu_swa = cinder::create_cpu_backend();
		test_swa_ring_overflow(llama_path, *cpu_swa, "CPU");
	}
	if (!cpu_only) {
		auto ref = cinder::create_cpu_backend();
		auto mtl = cinder::create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "create_metal_backend");
		if (mtl)
			run_backend_verify_parity(llama_path, *ref, *mtl, 5e-3f, "Metal");
		auto mtl_swa = cinder::create_metal_backend(nullptr);
		CHECK(mtl_swa != nullptr, "create_metal_backend for SWA");
		if (mtl_swa)
			test_swa_ring_overflow(llama_path, *mtl_swa, "Metal");
		test_metal_scratch_under_sized_fails_without_wiping(llama_path);
	}
	(void)unlink(llama_path.c_str());

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_verify_batched: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_verify_batched (%s): PASS\n", cpu_only ? "cpu-only" : "cpu+metal");
	return 0;
}
