/*
 * Cinder: tests/test_engine_ws6a.cpp
 *
 * End-to-end engine tests for WS-6A (PR 6A-2):
 *   1. prompt_cache_key isolation across RAM PrefixCache (same key hits,
 *      different key / unkeyed misses, multi-turn generated-token hashing).
 *   2. OpenAI Predicted Outputs (prediction_ids) target verification on
 *      SingleCpu and SingleMetal: exact prediction, localized edit resync,
 *      concurrent batching with a normal slot, and transparent fallback
 *      when ineligible (include_logprobs = true).
 *   3. Snapshot-backed /slots API (list_slot_statuses, get_slot_snapshot,
 *      write_cpx_file / read_cpx_file, erase_slot_snapshot,
 *      install_slot_snapshot) and preferred_slot soft affinity.
 */

#include "harness/mini_gguf.h"
#include "runtime/cache/prefix_cache.h"
#include "runtime/cache/prefix_disk_store.h"
#include "runtime/scheduler/scheduler.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

std::vector<float> rvec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> out(n);
	for (size_t i = 0u; i < n; i++)
		out[i] = dist(rng);
	return out;
}

std::string write_cyclic_llama_gguf(uint32_t seed, uint32_t cycle_len)
{
	std::mt19937 rng(seed);
	constexpr uint32_t V = 48u, D = 32u, NH = 2u, NKV = 1u, HD = 16u, DFF = 64u, NL = 2u;
	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "llama");
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_u32("llama.vocab_size", V);
	w.add_u32("llama.context_length", 128u);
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

	std::vector<float> emb = rvec(rng, V * D, 0.04f);
	std::vector<float> out = rvec(rng, V * D, 0.04f);
	for (uint32_t t = 0u; t < V; t++) {
		const uint32_t c = (t >= 5u && t < 5u + cycle_len) ? (t - 5u) : 0u;
		emb[t * D + c] = 2.0f;
	}
	for (uint32_t k = 0u; k < cycle_len; k++)
		out[(5u + (k + 1u) % cycle_len) * D + k] = 6.0f;

	w.add_f32_tensor("token_embd.weight", {D, V}, emb);
	w.add_f32_tensor("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
	w.add_f32_tensor("output.weight", {D, V}, out);
	const float s = 0.02f;
	for (uint32_t l = 0u; l < NL; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor(p + "attn_q.weight", {D, NH * HD}, rvec(rng, D * NH * HD, s));
		w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
		w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
		w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D}, rvec(rng, NH * HD * D, s));
		w.add_f32_tensor(p + "ffn_gate.weight", {D, DFF}, rvec(rng, D * DFF, s));
		w.add_f32_tensor(p + "ffn_up.weight", {D, DFF}, rvec(rng, D * DFF, s));
		w.add_f32_tensor(p + "ffn_down.weight", {DFF, D}, rvec(rng, DFF * D, s));
	}

	char tmpl[] = "/tmp/cinder_ws6a_XXXXXX";
	int fd = ::mkstemp(tmpl);
	CHECK(fd >= 0, "mkstemp failed");
	::close(fd);
	std::string path = std::string(tmpl) + ".gguf";
	::unlink(tmpl);
	CHECK(w.write(path), "MiniGgufWriter failed");
	return path;
}

cinder::RunStats run_one(cinder::DualGpuEngine &eng, const cinder::GenerateRequest &req, int &out_rc)
{
	cinder::RunStats st{};
	bool done = false;
	cinder::BatchSubmitItem item;
	item.req = req;
	item.on_done = [&](int rc, const cinder::RunStats &s, const std::string &) {
		out_rc = rc;
		st     = s;
		done   = true;
	};
	int src = eng.submit_batch_request(std::move(item));
	CHECK(src == 0, "submit_batch_request failed");
	while (!done) {
		std::string serr;
		eng.step_batch(&serr);
	}
	return st;
}

void test_prompt_cache_key_isolation(const std::string &model_path, cinder::ExecMode mode)
{
	cinder::EngineOptions opts;
	opts.model_path         = model_path;
	opts.mode               = mode;
	opts.context_len        = 128u;
	opts.max_batch_size     = 2u;
	opts.temperature        = 0.0f;
	opts.prefix_cache_slots = 8u;
	opts.prefix_cache_mb    = 64u;

	cinder::DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, ("init failed: " + err).c_str());

	std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 10, 11, 12, 5, 6, 7, 8};

	int rc = -1;
	cinder::GenerateRequest r1;
	r1.prompt_ids       = prompt;
	r1.max_tokens       = 6u;
	r1.prompt_cache_key = "tenant-alpha";
	auto s1 = run_one(eng, r1, rc);
	CHECK(rc == 0, "turn 1 rc");
	CHECK(!s1.prefix_cache_hit, "turn 1 cold miss");

	/* Same key -> cache hit */
	cinder::GenerateRequest r2 = r1;
	r2.prompt_ids.push_back(9);
	auto s2 = run_one(eng, r2, rc);
	CHECK(rc == 0, "turn 2 rc");
	CHECK(s2.prefix_cache_hit && s2.cached_prompt_tokens >= prompt.size(),
	      "same prompt_cache_key must hit PrefixCache");

	/* Multi-turn continuation including generated tokens from turn 1 */
	cinder::GenerateRequest r_cont = r1;
	r_cont.prompt_ids.insert(r_cont.prompt_ids.end(), s1.generated_ids.begin(),
	                         s1.generated_ids.end());
	r_cont.prompt_ids.push_back(5);
	auto s_cont = run_one(eng, r_cont, rc);
	CHECK(rc == 0, "continuation rc");
	CHECK(s_cont.prefix_cache_hit && s_cont.cached_prompt_tokens >= 16u &&
	              s_cont.cached_prompt_tokens > prompt.size(),
	      "continuation with same prompt_cache_key must match saved generated tokens");

	/* Different key -> strict miss */
	cinder::GenerateRequest r3 = r2;
	r3.prompt_cache_key = "tenant-beta";
	auto s3 = run_one(eng, r3, rc);
	CHECK(rc == 0, "turn 3 rc");
	CHECK(!s3.prefix_cache_hit, "different prompt_cache_key must not cross-hit");

	/* Unkeyed -> strict miss */
	cinder::GenerateRequest r4 = r2;
	r4.prompt_cache_key.clear();
	auto s4 = run_one(eng, r4, rc);
	CHECK(rc == 0, "turn 4 rc");
	CHECK(!s4.prefix_cache_hit, "unkeyed request must not cross-hit keyed entries");

	eng.shutdown();
}

void test_prediction_verify_and_fallback(const std::string &model_path, cinder::ExecMode mode)
{
	cinder::EngineOptions opts;
	opts.model_path         = model_path;
	opts.mode               = mode;
	opts.context_len        = 128u;
	opts.max_batch_size     = 4u;
	opts.temperature        = 0.0f;
	opts.prefix_cache_slots = 4u;
	opts.prefix_cache_mb    = 64u;

	cinder::DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, ("init failed: " + err).c_str());

	std::vector<int32_t> prompt_a = {5, 6, 7, 8, 9, 10};
	std::vector<int32_t> prompt_b = {8, 9, 10, 5, 6, 7};

	int rc = -1;
	cinder::GenerateRequest base_a;
	base_a.prompt_ids = prompt_a;
	base_a.max_tokens = 20u;
	auto sb_a = run_one(eng, base_a, rc);
	CHECK(rc == 0 && sb_a.generated_ids.size() == 20u, "baseline A");

	cinder::GenerateRequest base_b;
	base_b.prompt_ids = prompt_b;
	base_b.max_tokens = 20u;
	auto sb_b = run_one(eng, base_b, rc);
	CHECK(rc == 0 && sb_b.generated_ids.size() == 20u, "baseline B");

	eng.clear_prefix_cache();

	/* 1. Exact prediction */
	cinder::GenerateRequest pred_exact = base_a;
	pred_exact.prediction_ids = sb_a.generated_ids;
	auto sp_exact = run_one(eng, pred_exact, rc);
	CHECK(rc == 0, "exact prediction rc");
	CHECK(sp_exact.generated_ids == sb_a.generated_ids,
	      "exact prediction must match baseline tokens bit-for-bit");
	CHECK(sp_exact.spec_rounds > 0u, "exact prediction must run verify rounds");
	CHECK(sp_exact.accepted_prediction_tokens > 0u, "exact prediction accepted_tokens > 0");
	CHECK(sp_exact.rejected_prediction_tokens == 0u, "exact prediction rejected_tokens == 0");

	/* 2. Edited prediction (localized mismatch + resync) */
	cinder::GenerateRequest pred_edit = base_a;
	pred_edit.prediction_ids = sb_a.generated_ids;
	pred_edit.prediction_ids[4] = 30;
	pred_edit.prediction_ids[5] = 31;
	auto sp_edit = run_one(eng, pred_edit, rc);
	CHECK(rc == 0, "edited prediction rc");
	CHECK(sp_edit.generated_ids == sb_a.generated_ids,
	      "edited prediction must match baseline tokens bit-for-bit");
	CHECK(sp_edit.accepted_prediction_tokens > 0u, "edited prediction accepted > 0");
	CHECK(sp_edit.rejected_prediction_tokens > 0u, "edited prediction rejected > 0");

	/* 3. Concurrent batching: 1 prediction slot + 1 normal slot */
	cinder::RunStats conc_a{}, conc_b{};
	int rc_a = -1, rc_b = -1;
	bool done_a = false, done_b = false;
	{
		cinder::BatchSubmitItem ia;
		ia.req = pred_exact;
		ia.on_done = [&](int r, const cinder::RunStats &s, const std::string &) {
			rc_a = r;
			conc_a = s;
			done_a = true;
		};
		cinder::BatchSubmitItem ib;
		ib.req = base_b;
		ib.on_done = [&](int r, const cinder::RunStats &s, const std::string &) {
			rc_b = r;
			conc_b = s;
			done_b = true;
		};
		CHECK(eng.submit_batch_request(std::move(ia)) == 0, "submit conc A");
		CHECK(eng.submit_batch_request(std::move(ib)) == 0, "submit conc B");
		while (!done_a || !done_b) {
			std::string serr;
			eng.step_batch(&serr);
		}
	}
	CHECK(rc_a == 0 && conc_a.generated_ids == sb_a.generated_ids, "concurrent pred slot exact");
	CHECK(rc_b == 0 && conc_b.generated_ids == sb_b.generated_ids, "concurrent normal slot exact");
	CHECK(conc_a.accepted_prediction_tokens > 0u, "concurrent pred slot accelerated");

	/* 4. Transparent fallback when ineligible (include_logprobs = true) */
	cinder::GenerateRequest pred_fb = pred_exact;
	pred_fb.include_logprobs = true;
	pred_fb.top_logprobs     = 2u;
	auto sp_fb = run_one(eng, pred_fb, rc);
	CHECK(rc == 0, "fallback prediction rc");
	CHECK(sp_fb.generated_ids == sb_a.generated_ids,
	      "fallback prediction must match baseline tokens bit-for-bit");
	CHECK(sp_fb.accepted_prediction_tokens == 0u,
	      "ineligible prediction falls back to standard decode");

	/* 5. Out-of-vocab prediction_ids and think_close_id are filtered safely */
	cinder::GenerateRequest pred_oov = base_a;
	pred_oov.prediction_ids = {-5, 99999, 48};
	pred_oov.prediction_ids.insert(pred_oov.prediction_ids.end(),
	                               sb_a.generated_ids.begin(),
	                               sb_a.generated_ids.end());
	pred_oov.prediction_think_close_id = 99999;
	auto sp_oov = run_one(eng, pred_oov, rc);
	CHECK(rc == 0, "OOV prediction rc");
	CHECK(sp_oov.generated_ids == sb_a.generated_ids,
	      "OOV prediction must match baseline tokens bit-for-bit");
	CHECK(sp_oov.accepted_prediction_tokens > 0u,
	      "valid tokens after OOV filter still accelerate");

	/* 6. Mid-draft max_tokens stop must not inflate accepted/rejected prediction counts */
	cinder::GenerateRequest pred_short = base_a;
	pred_short.max_tokens     = 3u;
	pred_short.prediction_ids = sb_a.generated_ids;
	auto sp_short = run_one(eng, pred_short, rc);
	CHECK(rc == 0 && sp_short.generated_ids.size() == 3u, "mid-draft max_tokens stop rc");
	CHECK(sp_short.accepted_prediction_tokens <= 2u &&
	              sp_short.rejected_prediction_tokens == 0u,
	      "mid-draft stop does not count unemitted drafts");

	eng.shutdown();
}

void test_slots_snapshot_and_affinity(const std::string &model_path, cinder::ExecMode mode)
{
	cinder::EngineOptions opts;
	opts.model_path         = model_path;
	opts.mode               = mode;
	opts.context_len        = 128u;
	opts.max_batch_size     = 3u;
	opts.temperature        = 0.0f;
	opts.prefix_cache_slots = 4u;
	opts.prefix_cache_mb    = 64u;

	cinder::DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, ("init failed: " + err).c_str());

	auto initial = eng.list_slot_statuses();
	CHECK(initial.size() == eng.max_batch_slots() && initial.size() == 3u, "3 slots reported");
	for (const auto &st : initial) {
		CHECK(!st.is_processing && !st.has_snapshot && st.snapshot_tokens == 0u,
		      "initial slot empty");
	}

	/* Invalid slot & empty slot errors */
	std::shared_ptr<const cinder::PrefixCacheEntry> snap;
	CHECK(eng.get_slot_snapshot(99u, snap) == -EINVAL, "out of range slot -> -EINVAL");
	CHECK(eng.get_slot_snapshot(1u, snap) == -ENOENT, "empty slot -> -ENOENT");

	/* Run on preferred_slot = 1 */
	std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 10, 11, 12, 5, 6, 7, 8, 9, 10, 11, 12};
	cinder::GenerateRequest r1;
	r1.prompt_ids     = prompt;
	r1.max_tokens     = 8u;
	r1.preferred_slot = 1;
	int rc = -1;
	auto s1 = run_one(eng, r1, rc);
	CHECK(rc == 0, "preferred_slot=1 run rc");

	auto after_run = eng.list_slot_statuses();
	CHECK(!after_run[1].is_processing && after_run[1].has_snapshot &&
	              after_run[1].snapshot_tokens >= prompt.size(),
	      "slot 1 retained snapshot");
	CHECK(!after_run[0].has_snapshot, "slot 0 untouched when preferred_slot=1 was idle");

	/* Save slot 1 snapshot to temp .cpx file */
	CHECK(eng.get_slot_snapshot(1u, snap) == 0 && snap != nullptr, "get_slot_snapshot(1)");
	char dir_tmpl[] = "/tmp/cinder_slots_XXXXXX";
	char *dir = ::mkdtemp(dir_tmpl);
	CHECK(dir != nullptr, "mkdtemp failed");
	const std::string cpx_path = std::string(dir) + "/slot1.cpx";
	uint64_t written = 0u;
	std::string io_err;
	CHECK(cinder::write_cpx_file(cpx_path, eng.prefix_namespace_hash(),
	                             eng.prefix_portable_pure_kv(), snap->tokens,
	                             snap->primary_snap, snap->secondary_snap, &written,
	                             &io_err) == 0 &&
	              written > 0u,
	      ("write_cpx_file failed: " + io_err).c_str());

	/* Clear RAM prefix cache & erase slot 1 */
	eng.clear_prefix_cache();
	uint32_t erased = 0u;
	CHECK(eng.erase_slot_snapshot(1u, erased) == 0 && erased >= prompt.size(),
	      "erase_slot_snapshot(1)");
	CHECK(!eng.list_slot_statuses()[1].has_snapshot, "slot 1 erased");

	/* Restore from disk into slot 2 */
	std::vector<int32_t> restored_tokens;
	cinder::StateSnapshot pri, sec;
	uint64_t read_bytes = 0u;
	CHECK(cinder::read_cpx_file(cpx_path, eng.prefix_namespace_hash(), restored_tokens, pri,
	                            sec, &read_bytes, &io_err) == 0 &&
	              read_bytes == written,
	      ("read_cpx_file failed: " + io_err).c_str());
	uint32_t n_restored = 0u;
	CHECK(eng.install_slot_snapshot(2u, std::move(restored_tokens), std::move(pri),
	                                std::move(sec), n_restored) == 0 &&
	              n_restored >= prompt.size(),
	      "install_slot_snapshot(2)");
	CHECK(eng.list_slot_statuses()[2].has_snapshot, "slot 2 has restored snapshot");

	/* Follow-up request targeting slot 2 hits cached prefix and matches exact output */
	cinder::GenerateRequest r2 = r1;
	r2.preferred_slot = 2;
	r2.prompt_ids.push_back(5);
	auto s2 = run_one(eng, r2, rc);
	CHECK(rc == 0, "post-restore run rc");
	CHECK(s2.prefix_cache_hit && s2.cached_prompt_tokens >= prompt.size(),
	      "post-restore request must hit restored snapshot");

	/* Verify exact output matches a cold run of the same prompt */
	eng.clear_prefix_cache();
	CHECK(eng.erase_slot_snapshot(2u, erased) == 0, "erase slot 2");
	auto s2_cold = run_one(eng, r2, rc);
	CHECK(rc == 0 && s2.generated_ids == s2_cold.generated_ids,
	      "restored snapshot output must match cold run bit-for-bit");

	/* Retained snapshot upgrades over a shorter warm 16-token CoW prefix even with PrefixCache off */
	{
		std::vector<int32_t> long_prompt;
		for (int i = 0; i < 36; i++)
			long_prompt.push_back(5 + (i % 8));

		cinder::GenerateRequest rl;
		rl.prompt_ids     = long_prompt;
		rl.max_tokens     = 4u;
		rl.preferred_slot = 0;
		auto sl = run_one(eng, rl, rc);
		CHECK(rc == 0, "long prompt run rc");
		std::shared_ptr<const cinder::PrefixCacheEntry> long_snap;
		CHECK(eng.get_slot_snapshot(0u, long_snap) == 0 && long_snap != nullptr &&
		              long_snap->tokens.size() >= 36u,
		      "capture 36+ token snapshot");

		const std::string cpx_long = std::string(dir) + "/slot_long.cpx";
		uint64_t lw = 0u;
		CHECK(cinder::write_cpx_file(cpx_long, eng.prefix_namespace_hash(),
		                             eng.prefix_portable_pure_kv(), long_snap->tokens,
		                             long_snap->primary_snap, long_snap->secondary_snap,
		                             &lw, &io_err) == 0,
		      "write long cpx");

		cinder::EngineOptions opts_nocache = opts;
		opts_nocache.prefix_cache_slots = 0u;
		opts_nocache.prefix_cache_mb    = 0u;
		cinder::DualGpuEngine eng_nc;
		CHECK(eng_nc.init(opts_nocache, &err) == 0, "init no-cache engine");

		/* Warm 16-token CoW block via a 17-token prefix run on slot 0 */
		cinder::GenerateRequest rw;
		rw.prompt_ids.assign(long_prompt.begin(), long_prompt.begin() + 17);
		rw.max_tokens     = 2u;
		rw.preferred_slot = 0;
		(void)run_one(eng_nc, rw, rc);
		CHECK(rc == 0, "warm 16-tok CoW run rc");

		/* Install 36+ token snapshot into slot 1 with PrefixCache disabled */
		std::vector<int32_t> lt;
		cinder::StateSnapshot lpri, lsec;
		uint64_t lr = 0u;
		CHECK(cinder::read_cpx_file(cpx_long, eng_nc.prefix_namespace_hash(), lt, lpri,
		                            lsec, &lr, &io_err) == 0,
		      "read long cpx");
		uint32_t lrest = 0u;
		CHECK(eng_nc.install_slot_snapshot(1u, std::move(lt), std::move(lpri),
		                                   std::move(lsec), lrest) == 0 &&
		              lrest >= 36u,
		      "install long snapshot into slot 1");

		/* Querying a 37-token extension targeting slot 1 must upgrade beyond the 16-tok CoW hit */
		cinder::GenerateRequest rq = rl;
		rq.prompt_ids.push_back(5);
		rq.preferred_slot = 1;
		auto sq = run_one(eng_nc, rq, rc);
		CHECK(rc == 0 && sq.prefix_cache_hit && sq.cached_prompt_tokens >= 36u,
		      "retained snapshot upgrades over partial 16-tok CoW hit when PrefixCache disabled");

		eng_nc.shutdown();
		::unlink(cpx_long.c_str());
	}

	::unlink(cpx_path.c_str());
	::rmdir(dir);
	eng.shutdown();
}

} /* namespace */

int main(int argc, char **argv)
{
	bool cpu_only = false;
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--cpu-only") == 0)
			cpu_only = true;
	}

	const std::string gguf = write_cyclic_llama_gguf(/*seed=*/1337u, /*cycle_len=*/8u);

	test_prompt_cache_key_isolation(gguf, cinder::ExecMode::SingleCpu);
	test_prediction_verify_and_fallback(gguf, cinder::ExecMode::SingleCpu);
	test_slots_snapshot_and_affinity(gguf, cinder::ExecMode::SingleCpu);

	if (!cpu_only) {
		test_prompt_cache_key_isolation(gguf, cinder::ExecMode::SingleMetal);
		test_prediction_verify_and_fallback(gguf, cinder::ExecMode::SingleMetal);
		test_slots_snapshot_and_affinity(gguf, cinder::ExecMode::SingleMetal);
	}

	::unlink(gguf.c_str());
	if (g_failures != 0) {
		std::fprintf(stderr, "FAIL: test_engine_ws6a (%d failures)\n", g_failures);
		return 1;
	}
	std::printf("PASS: test_engine_ws6a (%s)\n", cpu_only ? "CPU" : "CPU + Metal");
	return 0;
}
