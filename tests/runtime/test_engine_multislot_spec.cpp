/*
 * Cinder: tests/test_engine_multislot_spec.cpp
 *
 * End-to-end concurrent multi-slot speculative decoding tests (WS-3D PR 3):
 *   1. 3 concurrent requests under --mode speculative --draft-mode ngram
 *      (--max-batch-size 4, pure-attention cyclic Llama GGUF) produce 100%
 *      token-exact greedy parity vs independent SingleCpu reference runs, with
 *      spec_rounds > 0 and spec_accepted > 0 across all 3 concurrent slots.
 *   2. 4 concurrent requests hitting max_spec_concurrency == 4 cleanly fall back
 *      to plain batched decode with 100% exact greedy parity.
 *   3. Recurrent/hybrid model (DeltaNet) with 2 concurrent slots cleanly falls
 *      back to plain batched decode without error or state corruption.
 *   4. Live Metal multi-slot n-gram parity (when invoked without --cpu-only).
 */

#include "harness/mini_gguf.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/spec/spec_adaptive.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{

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

/* Pure-attention Llama model whose greedy decode walks cycle 5 -> 6 -> ... -> 5 + cycle_len - 1 -> 5. */
std::string write_cyclic_llama_gguf(uint32_t seed, uint32_t cycle_len)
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
	const std::string path = "/tmp/cinder_mspec_llama_" + std::to_string(seed) + "_" +
	                         std::to_string(getpid()) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

void run_multislot_suite(const std::string &model_path, cinder::GpuChoice target_gpu,
                         const char *label)
{
	const std::vector<std::vector<int32_t>> prompts = {
		{5, 6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10},
		{6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10, 5},
		{7, 8, 9, 10, 5, 6, 7, 8, 9, 10, 5, 6},
	};
	constexpr uint32_t kGen = 20u;

	/* Reference SingleCpu greedy outputs */
	std::vector<std::vector<int32_t>> ref_ids(prompts.size());
	{
		cinder::EngineOptions ropts;
		ropts.mode = cinder::ExecMode::SingleCpu;
		ropts.model_path = model_path;
		ropts.context_len = 64u;
		ropts.max_tokens = kGen;
		ropts.temperature = 0.0f;
		ropts.prefix_cache_slots = 0u;
		cinder::DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ropts, &err) == 0, ("ref init failed: " + err).c_str());
		for (size_t i = 0u; i < prompts.size(); i++) {
			cinder::GenerateRequest req;
			req.prompt_ids = prompts[i];
			req.max_tokens = kGen;
			cinder::RunStats st;
			CHECK(reng.generate(req, st, nullptr, &err) == 0, "ref generate");
			ref_ids[i] = st.generated_ids;
		}
	}

	/* Concurrent 3-slot multi-slot n-gram speculative execution */
	cinder::EngineOptions sopts;
	sopts.mode = cinder::ExecMode::Speculative;
	sopts.draft_mode = cinder::DraftMode::Ngram;
	sopts.target_gpu = target_gpu;
	sopts.draft_gpu = target_gpu;
	sopts.model_path = model_path;
	sopts.context_len = 64u;
	sopts.max_batch_size = 4u;
	sopts.max_tokens = kGen;
	sopts.temperature = 0.0f;
	sopts.draft_tokens = 4u;
	sopts.draft_tokens_explicit = true;
	sopts.ngram_min_match = 4u;
	sopts.hybrid_draft.max_spec_concurrency = 4u;
	sopts.prefix_cache_slots = 0u;

	cinder::DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(sopts, &err) == 0, (std::string(label) + " init failed: " + err).c_str());

	std::vector<cinder::RunStats> stats(prompts.size());
	std::vector<int> rcs(prompts.size(), -1);
	std::vector<bool> done(prompts.size(), false);
	for (size_t i = 0u; i < prompts.size(); i++) {
		cinder::BatchSubmitItem item{};
		item.req.prompt_ids = prompts[i];
		item.req.max_tokens = kGen;
		item.on_done = [&, i](int rc, const cinder::RunStats &st, const std::string &) {
			rcs[i] = rc;
			stats[i] = st;
			done[i] = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0,
		      (std::string(label) + ": submit batch item").c_str());
	}
	uint32_t guard = 0u;
	bool saw_multislot_spec_active = false;
	while (eng.step_batch(&err) && guard++ < 512u) {
		const auto bs = eng.batch_status();
		if (bs.active_slots >= 2u && bs.decoding_slots >= 1u && bs.spec_mode_active)
			saw_multislot_spec_active = true;
	}
	CHECK(guard < 512u, (std::string(label) + ": 3-slot batch loop terminated").c_str());
	CHECK(saw_multislot_spec_active,
	      (std::string(label) +
	       ": status gauge reports spec_mode_active during multi-slot speculation")
	              .c_str());
	CHECK(!eng.batch_status().spec_mode_active,
	      (std::string(label) + ": status gauge clears spec_mode_active when idle").c_str());

	uint32_t slots_with_spec = 0u;
	for (size_t i = 0u; i < prompts.size(); i++) {
		CHECK(done[i] && rcs[i] == 0,
		      (std::string(label) + ": concurrent request succeeded").c_str());
		CHECK(stats[i].generated_ids == ref_ids[i],
		      (std::string(label) +
		       ": multi-slot ngram output matches SingleCpu token-for-token")
		              .c_str());
		if (stats[i].spec_rounds > 0u && stats[i].spec_accepted > 0u)
			slots_with_spec++;
	}
	CHECK(slots_with_spec == prompts.size(),
	      (std::string(label) + ": all 3 concurrent slots speculated and accepted drafts")
	              .c_str());

	/* Concurrency cutoff: submit 4 concurrent requests == max_spec_concurrency -> exact parity */
	std::vector<cinder::RunStats> cut_stats(4u);
	std::vector<int> cut_rcs(4u, -1);
	std::vector<bool> cut_done(4u, false);
	for (size_t i = 0u; i < 4u; i++) {
		cinder::BatchSubmitItem item{};
		item.req.prompt_ids = prompts[i % prompts.size()];
		item.req.max_tokens = 12u;
		item.on_done = [&, i](int rc, const cinder::RunStats &st, const std::string &) {
			cut_rcs[i] = rc;
			cut_stats[i] = st;
			cut_done[i] = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0,
		      (std::string(label) + ": submit cutoff batch item").c_str());
	}
	guard = 0u;
	bool saw_cutoff_inactive = false;
	while (eng.step_batch(&err) && guard++ < 512u) {
		const auto bs = eng.batch_status();
		if (bs.active_slots == 4u) {
			CHECK(!bs.spec_mode_active,
			      (std::string(label) +
			       ": spec_mode_active must be false at concurrency cutoff")
			              .c_str());
			saw_cutoff_inactive = true;
		}
	}
	CHECK(guard < 512u, (std::string(label) + ": 4-slot cutoff batch loop terminated").c_str());
	CHECK(saw_cutoff_inactive,
	      (std::string(label) + ": observed 4 active slots during cutoff run").c_str());
	for (size_t i = 0u; i < 4u; i++) {
		CHECK(cut_done[i] && cut_rcs[i] == 0,
		      (std::string(label) + ": concurrency-cutoff request succeeded").c_str());
		std::vector<int32_t> exp12(ref_ids[i % prompts.size()].begin(),
		                           ref_ids[i % prompts.size()].begin() + 12);
		CHECK(cut_stats[i].generated_ids == exp12,
		      (std::string(label) + ": concurrency-cutoff output exact").c_str());
	}
}

void test_recurrent_multislot_fallback()
{
	const std::string rec_path =
		cinder::test_synth::write_cycle_model(31337u, 6u, /*with_mtp=*/false, "mspec_rec");
	const std::vector<int32_t> p = {5, 6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10};

	cinder::EngineOptions sopts;
	sopts.mode = cinder::ExecMode::Speculative;
	sopts.draft_mode = cinder::DraftMode::Ngram;
	sopts.target_gpu = cinder::GpuChoice::Cpu;
	sopts.draft_gpu = cinder::GpuChoice::Cpu;
	sopts.model_path = rec_path;
	sopts.context_len = 64u;
	sopts.max_batch_size = 2u;
	sopts.max_tokens = 12u;
	sopts.temperature = 0.0f;
	sopts.prefix_cache_slots = 0u;

	cinder::DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(sopts, &err) == 0, ("rec init failed: " + err).c_str());

	cinder::RunStats s[2];
	int rc[2] = {-1, -1};
	bool done[2] = {false, false};
	for (size_t i = 0u; i < 2u; i++) {
		cinder::BatchSubmitItem item{};
		item.req.prompt_ids = p;
		item.req.max_tokens = 12u;
		item.on_done = [&, i](int r, const cinder::RunStats &st, const std::string &) {
			rc[i] = r;
			s[i] = st;
			done[i] = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit recurrent item");
	}
	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 512u) {}
	CHECK(guard < 512u, "recurrent 2-slot batch loop terminated");
	CHECK(done[0] && done[1] && rc[0] == 0 && rc[1] == 0,
	      "recurrent 2-slot fallback succeeded cleanly");
	CHECK(s[0].generated_ids == s[1].generated_ids && s[0].generated_ids.size() == 12u,
	      "recurrent 2-slot fallback produced identical valid sequences");
	(void)unlink(rec_path.c_str());
}

void test_xtc_excluded_from_multislot_spec(const std::string &model_path)
{
	const std::vector<int32_t> p_xtc = {5, 6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10};
	const std::vector<int32_t> p_reg = {6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10, 5};
	constexpr uint32_t kGen = 12u;

	/* SingleCpu reference with active XTC filtering */
	cinder::RunStats ref_xtc;
	{
		cinder::EngineOptions ropts;
		ropts.mode = cinder::ExecMode::SingleCpu;
		ropts.model_path = model_path;
		ropts.context_len = 64u;
		ropts.max_tokens = kGen;
		ropts.prefix_cache_slots = 0u;
		cinder::DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ropts, &err) == 0, ("xtc ref init failed: " + err).c_str());
		cinder::GenerateRequest req;
		req.prompt_ids = p_xtc;
		req.max_tokens = kGen;
		req.temperature = 2.0f;
		req.xtc_probability = 1.0f;
		req.xtc_threshold = 0.001f;
		req.seed = 42u;
		req.has_seed = true;
		CHECK(reng.generate(req, ref_xtc, nullptr, &err) == 0, "xtc ref generate");
	}

	cinder::EngineOptions sopts;
	sopts.mode = cinder::ExecMode::Speculative;
	sopts.draft_mode = cinder::DraftMode::Ngram;
	sopts.target_gpu = cinder::GpuChoice::Cpu;
	sopts.draft_gpu = cinder::GpuChoice::Cpu;
	sopts.model_path = model_path;
	sopts.context_len = 64u;
	sopts.max_batch_size = 4u;
	sopts.max_tokens = kGen;
	sopts.draft_tokens = 4u;
	sopts.draft_tokens_explicit = true;
	sopts.ngram_min_match = 4u;
	sopts.hybrid_draft.max_spec_concurrency = 4u;
	sopts.prefix_cache_slots = 0u;

	cinder::DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(sopts, &err) == 0, ("xtc spec init failed: " + err).c_str());

	auto make_xtc_req = [&](cinder::RunStats &out, int &rc_out, bool &done_out) {
		cinder::BatchSubmitItem item{};
		item.req.prompt_ids = p_xtc;
		item.req.max_tokens = kGen;
		item.req.temperature = 2.0f;
		item.req.xtc_probability = 1.0f;
		item.req.xtc_threshold = 0.001f;
		item.req.seed = 42u;
		item.req.has_seed = true;
		item.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
			rc_out = rc;
			out = st;
			done_out = true;
		};
		return item;
	};

	/* 1. Solo XTC slot (falls through is_solo_spec_ready -> run_decode_batches_grouped) */
	{
		cinder::RunStats st;
		int rc = -1;
		bool done = false;
		CHECK(eng.submit_batch_request(make_xtc_req(st, rc, done)) == 0, "submit solo xtc");
		uint32_t guard = 0u;
		while (eng.step_batch(&err) && guard++ < 256u) {
			CHECK(!eng.batch_status().spec_mode_active,
			      "solo XTC slot must not report spec_mode_active");
		}
		CHECK(done && rc == 0, "solo XTC request succeeded");
		CHECK(st.spec_rounds == 0u && st.spec_drafted == 0u,
		      "solo XTC request excluded from batched speculative verify");
		CHECK(st.generated_ids == ref_xtc.generated_ids,
		      "solo XTC request preserves exact XTC-filtered output");
	}

	/* 2. Concurrent XTC + non-XTC group excluded cleanly */
	{
		cinder::RunStats st_xtc, st_reg;
		int rc_xtc = -1, rc_reg = -1;
		bool done_xtc = false, done_reg = false;
		CHECK(eng.submit_batch_request(make_xtc_req(st_xtc, rc_xtc, done_xtc)) == 0,
		      "submit concurrent xtc");
		cinder::BatchSubmitItem reg{};
		reg.req.prompt_ids = p_reg;
		reg.req.max_tokens = kGen;
		reg.req.temperature = 0.0f;
		reg.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
			rc_reg = rc;
			st_reg = st;
			done_reg = true;
		};
		CHECK(eng.submit_batch_request(std::move(reg)) == 0, "submit concurrent non-xtc");
		uint32_t guard = 0u;
		bool saw_both_decoding_no_spec = false;
		while (eng.step_batch(&err) && guard++ < 256u) {
			const auto bs = eng.batch_status();
			if (!done_xtc && !done_reg && bs.decoding_slots == 2u) {
				CHECK(!bs.spec_mode_active,
				      "group containing XTC slot must not report spec_mode_active");
				saw_both_decoding_no_spec = true;
			}
		}
		CHECK(saw_both_decoding_no_spec,
		      "observed concurrent XTC + non-XTC decoding group");
		CHECK(done_xtc && rc_xtc == 0 && done_reg && rc_reg == 0,
		      "concurrent XTC + non-XTC requests succeeded");
		CHECK(st_xtc.spec_rounds == 0u && st_xtc.spec_drafted == 0u,
		      "concurrent XTC slot excluded from multi-slot speculative verify");
		CHECK(st_xtc.generated_ids == ref_xtc.generated_ids,
		      "concurrent XTC slot preserves exact XTC-filtered output");
	}
}

void test_preemption_preserves_copy_and_adaptive(const std::string &model_path)
{
	/* p0 uses 2 blocks (30 tokens) + grows to 4 blocks (54 tokens); p1 uses 1 block (16 tokens)
	 * + grows to 3 blocks (42 tokens). Under a 5-block (80-token) pool, both fit at admission
	 * (2 + 1 + 2 headroom = 5), then concurrent growth past 5 blocks forces req1 preemption. */
	const std::vector<int32_t> p0 = {5, 6, 7,  8, 9, 10, 5, 6, 7,  8, 9, 10, 5, 6, 7,
	                                 8, 9, 10, 5, 6, 7,  8, 9, 10, 5, 6, 7,  8, 9, 10};
	const std::vector<int32_t> p1 = {6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10, 5, 6, 7, 8, 9};
	constexpr uint32_t kGen0 = 24u;
	constexpr uint32_t kGen1 = 26u;

	std::vector<int32_t> ref0, ref1;
	{
		cinder::EngineOptions ropts;
		ropts.mode = cinder::ExecMode::SingleCpu;
		ropts.model_path = model_path;
		ropts.context_len = 64u;
		ropts.prefill_chunk = 32u;
		ropts.temperature = 0.0f;
		ropts.prefix_cache_slots = 0u;
		cinder::DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ropts, &err) == 0, ("preempt ref init failed: " + err).c_str());
		cinder::RunStats rs0, rs1;
		CHECK(reng.generate(p0, kGen0, rs0, nullptr, &err) == 0, "preempt ref0");
		CHECK(reng.generate(p1, kGen1, rs1, nullptr, &err) == 0, "preempt ref1");
		ref0 = std::move(rs0.generated_ids);
		ref1 = std::move(rs1.generated_ids);
	}

	cinder::EngineOptions sopts;
	sopts.mode = cinder::ExecMode::Speculative;
	sopts.draft_mode = cinder::DraftMode::Ngram;
	sopts.target_gpu = cinder::GpuChoice::Cpu;
	sopts.draft_gpu = cinder::GpuChoice::Cpu;
	sopts.model_path = model_path;
	sopts.context_len = 64u;
	sopts.prefill_chunk = 32u;
	sopts.max_batch_size = 2u;
	sopts.kv_pool_tokens = 80u; /* 5 blocks total */
	sopts.temperature = 0.0f;
	sopts.draft_tokens = 4u;
	sopts.draft_tokens_explicit = true;
	sopts.ngram_min_match = 6u;
	sopts.adaptive_draft.enabled = true;
	sopts.adaptive_draft.probe_interval = 16u;
	sopts.hybrid_draft.max_spec_concurrency = 4u;
	sopts.prefix_cache_slots = 0u;

	cinder::DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(sopts, &err) == 0, ("preempt spec init failed: " + err).c_str());
	CHECK(eng.kv_pool_stats().pool.total_blocks == 5u, "expected 5 KV blocks for 80 tokens");

	cinder::RunStats st0, st1;
	int rc0 = -1, rc1 = -1;
	bool done0 = false, done1 = false;
	uint32_t step_toks_p1 = 0u;
	uint32_t max_step_toks_p1_after_preempt = 0u;
	{
		cinder::BatchSubmitItem item0{};
		item0.req.prompt_ids = p0;
		item0.req.max_tokens = kGen0;
		item0.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
			rc0 = rc;
			st0 = st;
			done0 = true;
		};
		CHECK(eng.submit_batch_request(std::move(item0)) == 0, "submit preempt req0");
	}
	{
		cinder::BatchSubmitItem item1{};
		item1.req.prompt_ids = p1;
		item1.req.max_tokens = kGen1;
		item1.on_token = [&](int32_t, const std::string &) { step_toks_p1++; };
		item1.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
			rc1 = rc;
			st1 = st;
			done1 = true;
		};
		CHECK(eng.submit_batch_request(std::move(item1)) == 0, "submit preempt req1");
	}

	uint32_t guard = 0u;
	uint32_t resumed_k = 0u;
	bool saw_resumed_k = false;
	while (guard++ < 512u) {
		step_toks_p1 = 0u;
		const bool more = eng.step_batch(&err);
		const auto kvs_now = eng.kv_pool_stats();
		if (kvs_now.preemptions >= 1u) {
			if (step_toks_p1 > max_step_toks_p1_after_preempt)
				max_step_toks_p1_after_preempt = step_toks_p1;
			if (done0 && !done1) {
				cinder::SpecHoldCostCurve rc{};
				uint32_t cur_k = 0u;
				if (eng.debug_slot_hold_curve(0u, rc, &cur_k) ||
				    eng.debug_slot_hold_curve(1u, rc, &cur_k)) {
					resumed_k = cur_k;
					saw_resumed_k = true;
				}
			}
		}
		if (!more)
			break;
	}
	CHECK(guard < 512u, "preemption spec batch loop terminated");

	const auto kvs = eng.kv_pool_stats();
	CHECK(kvs.preemptions >= 1u, "expected >= 1 KV preemption under 80-token pool");
	CHECK(kvs.pool.used_blocks == 0u, "used_blocks returns to 0 after preempt/resume");
	CHECK(done0 && rc0 == 0 && done1 && rc1 == 0, "preempted and resumed slots succeeded");
	CHECK(st0.generated_ids == ref0 && st1.generated_ids == ref1,
	      "preempted and resumed slots match SingleCpu token-for-token");
	CHECK(saw_resumed_k && resumed_k > 0u,
	      "resumed slot retained active adaptive_ctrl depth (not stuck at K=0)");
	CHECK(max_step_toks_p1_after_preempt >= 2u,
	      "resumed slot speculated and accepted drafts in a single step after preemption");
}

void test_multislot_verify_timing_no_pollute_v1(const std::string &model_path)
{
	/* 1. Direct controller invariant: skipping multi-slot verify_ms keeps verify_ms[1] clean
	 *    so K=0 backoff still triggers at 0% acceptance. */
	{
		cinder::SpecHoldCostCurve clean_curve;
		clean_curve.record_verify_ms(9u, 2.0);
		cinder::AdaptiveDraftConfig cfg;
		cfg.enabled = true;
		cfg.min_k = 0u;
		cfg.max_k = 8u;
		cfg.ema_beta = 1.0;
		cfg.hysteresis_rounds = 1u;
		cinder::AdaptiveDraftController ctrl(cfg);
		ctrl.set_cost_curve(clean_curve);
		ctrl.reset(8u);
		/* Simulated multi-slot ngram_miss round passes 0.0 -> verify_ms[1] remains unpolluted */
		ctrl.observe_round(0u, 0u, 0.0, 0.0);
		CHECK(ctrl.curve().verify_ms[1] == 0.0,
		      "multi-slot ngram_miss does not populate verify_ms[1]");
		ctrl.observe_round(8u, 0u, 0.0, 0.0);
		CHECK(ctrl.current_k(2u, 4u) == 0u,
		      "0% acceptance backs off to K=0 when verify_ms[1] is unpolluted");
	}

	/* 2. End-to-end multi-slot batch: slot 1 has ngram_miss while slot 0 drafts K=4 ->
	 *    slot 1's verify_ms[1] and slot 0's verify_ms[5] remain 0.0 (unpolluted by batch time). */
	const std::vector<int32_t> p_match = {5, 6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10};
	const std::vector<int32_t> p_miss = {20, 21, 22, 23, 24, 25};

	cinder::EngineOptions sopts;
	sopts.mode = cinder::ExecMode::Speculative;
	sopts.draft_mode = cinder::DraftMode::Ngram;
	sopts.target_gpu = cinder::GpuChoice::Cpu;
	sopts.draft_gpu = cinder::GpuChoice::Cpu;
	sopts.model_path = model_path;
	sopts.context_len = 64u;
	sopts.prefill_chunk = 32u;
	sopts.max_batch_size = 2u;
	sopts.temperature = 0.0f;
	sopts.draft_tokens = 4u;
	sopts.draft_tokens_explicit = true;
	sopts.ngram_min_match = 6u;
	sopts.adaptive_draft.enabled = true;
	sopts.adaptive_draft.hysteresis_rounds = 1u;
	sopts.adaptive_draft.ema_beta = 1.0;
	sopts.hybrid_draft.max_spec_concurrency = 4u;
	sopts.prefix_cache_slots = 0u;

	cinder::DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(sopts, &err) == 0, ("timing spec init failed: " + err).c_str());

	cinder::RunStats st0, st1;
	int rc0 = -1, rc1 = -1;
	bool done0 = false, done1 = false;
	cinder::BatchSubmitItem item0{}, item1{};
	item0.req.prompt_ids = p_match;
	item0.req.max_tokens = 12u;
	item0.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
		rc0 = rc;
		st0 = st;
		done0 = true;
	};
	item1.req.prompt_ids = p_miss;
	item1.req.max_tokens = 8u;
	item1.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
		rc1 = rc;
		st1 = st;
		done1 = true;
	};
	CHECK(eng.submit_batch_request(std::move(item0)) == 0, "submit timing slot 0");
	CHECK(eng.submit_batch_request(std::move(item1)) == 0, "submit timing slot 1");

	/* Step 1 prefills slot 0, Step 2 prefills slot 1 and runs the first multi-slot verify round
	 * (slot 0 K=4, slot 1 ngram_miss -> verify_ms[1] must stay 0.0). */
	bool checked_curves = false;
	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 256u) {
		const auto bs = eng.batch_status();
		if (!checked_curves && bs.decoding_slots == 2u && !done0 && !done1) {
			cinder::SpecHoldCostCurve c0{}, c1{};
			CHECK(eng.debug_slot_hold_curve(0u, c0), "read slot 0 hold curve");
			CHECK(eng.debug_slot_hold_curve(1u, c1), "read slot 1 hold curve");
			CHECK(c1.verify_ms[1] == 0.0,
			      "multi-slot batch verify_ms did not pollute slot 1 verify_ms[1]");
			CHECK(c0.verify_ms[5] > 0.0,
			      "prior single-slot round (B=1) recorded slot 0 verify_ms[5]");
			const double prev_v5 = c0.verify_ms[5];
			/* Run one more multi-slot (B=2) round and verify c0.verify_ms[5] is unchanged */
			if (eng.step_batch(&err) && !done0 && !done1) {
				cinder::SpecHoldCostCurve c0_after{}, c1_after{};
				CHECK(eng.debug_slot_hold_curve(0u, c0_after),
				      "read slot 0 hold curve after B=2");
				CHECK(eng.debug_slot_hold_curve(1u, c1_after),
				      "read slot 1 hold curve after B=2");
				CHECK(c0_after.verify_ms[5] == prev_v5,
				      "multi-slot batch (B=2) did not update single-slot "
				      "verify_ms[5]");
				CHECK(c1_after.verify_ms[1] == 0.0,
				      "multi-slot batch (B=2) kept slot 1 verify_ms[1] at 0.0");
			}
			checked_curves = true;
		}
	}
	CHECK(checked_curves, "observed multi-slot hold curves mid-run");
	CHECK(done0 && rc0 == 0 && done1 && rc1 == 0, "timing batch requests succeeded");
	CHECK(st0.spec_rounds > 0u && st1.spec_rounds == 0u,
	      "slot 0 speculated while slot 1 missed ngrams");

	/* 3. False-ngram slot alongside matching slot backs off to K=0 cleanly.
	 *    Prompt ends with {15,16,17,18,19} and first generated token is 6, matching the
	 *    6-token prefix {15,16,17,18,19,6} earlier -> drafts {21,22} while model outputs 7 ->
	 *    acc=0 -> K=0 backoff. */
	const std::vector<int32_t> p_false = {15, 16, 17, 18, 19, 6,  21, 22,
	                                      23, 24, 15, 16, 17, 18, 19};
	cinder::RunStats st_m, st_f;
	int rc_m = -1, rc_f = -1;
	bool done_m = false, done_f = false;
	cinder::BatchSubmitItem im{}, ifalse{};
	im.req.prompt_ids = p_match;
	im.req.max_tokens = 20u;
	im.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
		rc_m = rc;
		st_m = st;
		done_m = true;
	};
	ifalse.req.prompt_ids = p_false;
	ifalse.req.max_tokens = 12u;
	ifalse.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
		rc_f = rc;
		st_f = st;
		done_f = true;
	};
	CHECK(eng.submit_batch_request(std::move(im)) == 0, "submit match slot");
	CHECK(eng.submit_batch_request(std::move(ifalse)) == 0, "submit false-ngram slot");

	bool saw_backoff_k0 = false;
	guard = 0u;
	while (eng.step_batch(&err) && guard++ < 256u) {
		cinder::SpecHoldCostCurve cf{};
		uint32_t cur_k = 99u;
		if (!done_f && eng.debug_slot_hold_curve(1u, cf, &cur_k)) {
			CHECK(cf.verify_ms[1] == 0.0, "false-ngram slot verify_ms[1] stayed 0.0");
			if (cur_k == 0u)
				saw_backoff_k0 = true;
		}
	}
	CHECK(done_m && rc_m == 0 && done_f && rc_f == 0, "false-ngram multi-slot batch succeeded");
	CHECK(saw_backoff_k0, "false-ngram slot backed off to K=0 in multi-slot batch");
}

void test_enotsup_fallback_releases_draft_blocks(const std::string &model_path)
{
	const std::vector<int32_t> p0 = {5, 6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10, 5};
	const std::vector<int32_t> p1 = {6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10, 5, 6, 7};
	constexpr uint32_t kGen = 10u;

	std::vector<int32_t> ref0, ref1;
	{
		cinder::EngineOptions ropts;
		ropts.mode = cinder::ExecMode::SingleCpu;
		ropts.model_path = model_path;
		ropts.context_len = 64u;
		ropts.prefill_chunk = 32u;
		ropts.temperature = 0.0f;
		ropts.prefix_cache_slots = 0u;
		cinder::DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ropts, &err) == 0, ("enotsup ref init failed: " + err).c_str());
		cinder::RunStats rs0, rs1;
		CHECK(reng.generate(p0, kGen, rs0, nullptr, &err) == 0, "enotsup ref0");
		CHECK(reng.generate(p1, kGen, rs1, nullptr, &err) == 0, "enotsup ref1");
		ref0 = std::move(rs0.generated_ids);
		ref1 = std::move(rs1.generated_ids);
	}

	cinder::EngineOptions sopts;
	sopts.mode = cinder::ExecMode::Speculative;
	sopts.draft_mode = cinder::DraftMode::Ngram;
	sopts.target_gpu = cinder::GpuChoice::Cpu;
	sopts.draft_gpu = cinder::GpuChoice::Cpu;
	sopts.model_path = model_path;
	sopts.context_len = 64u;
	sopts.prefill_chunk = 32u;
	sopts.max_batch_size = 2u;
	sopts.kv_pool_tokens = 64u; /* 4 blocks total */
	sopts.temperature = 0.0f;
	sopts.draft_tokens = 4u;
	sopts.draft_tokens_explicit = true;
	sopts.ngram_min_match = 4u;
	sopts.hybrid_draft.max_spec_concurrency = 4u;
	sopts.prefix_cache_slots = 0u;

	cinder::DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(sopts, &err) == 0, ("enotsup spec init failed: " + err).c_str());
	eng.debug_set_force_verify_batched_enotsup(true);

	cinder::RunStats st0, st1;
	int rc0 = -1, rc1 = -1;
	bool done0 = false, done1 = false;
	cinder::BatchSubmitItem item0{}, item1{};
	item0.req.prompt_ids = p0;
	item0.req.max_tokens = kGen;
	item0.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
		rc0 = rc;
		st0 = st;
		done0 = true;
	};
	item1.req.prompt_ids = p1;
	item1.req.max_tokens = kGen;
	item1.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
		rc1 = rc;
		st1 = st;
		done1 = true;
	};
	CHECK(eng.submit_batch_request(std::move(item0)) == 0, "submit enotsup req0");
	CHECK(eng.submit_batch_request(std::move(item1)) == 0, "submit enotsup req1");

	/* Step 1: prefill slot 0 (13 tokens) + decode 1 (pos=14 -> 1 block). */
	CHECK(eng.step_batch(&err), "enotsup step 1");
	CHECK(eng.kv_pool_stats().pool.used_blocks == 1u,
	      "slot 0 occupies 1 KV block before slot 1 runs");

	/* Step 2: prefill slot 1 (14 tokens -> 1 block), then run_speculative_round_batched({0,1})
	 * reserves draft blocks [14..18] (4 blocks total), hits -ENOTSUP, must truncate back to
	 * 1 block/slot before run_decode_batch advances both to pos=15 -> used_blocks stays 2u! */
	CHECK(eng.step_batch(&err), "enotsup fallback step 2");
	CHECK(eng.kv_pool_stats().pool.used_blocks == 2u,
	      "-ENOTSUP fallback released unhashed draft KV blocks before run_decode_batch");
	CHECK(!eng.batch_status().spec_mode_active, "-ENOTSUP fallback clears spec_mode_active");

	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 256u) {}
	CHECK(guard < 256u, "enotsup fallback batch loop terminated");
	CHECK(done0 && rc0 == 0 && done1 && rc1 == 0, "enotsup fallback requests succeeded");
	CHECK(st0.spec_rounds == 0u && st1.spec_rounds == 0u,
	      "enotsup fallback did not record speculative rounds");
	CHECK(st0.generated_ids == ref0 && st1.generated_ids == ref1,
	      "enotsup fallback matches SingleCpu token-for-token");
	CHECK(eng.kv_pool_stats().pool.used_blocks == 0u,
	      "used_blocks returns to 0 after enotsup fallback");
}

void test_solo_vs_batched_spec_round_acceptance_parity(const std::string &model_path)
{
	/* Prompt 0: cyclic 17-token prompt so greedy next tokens are 10, 5, 6, 7, 8, 9, 10...
	 * Stop string "t5t6t7t8t9t10t5t6t7" triggers in round 2 inside accepted drafts when K=6,
	 * overlapping with slot 1 in batched mode. */
	const std::vector<int32_t> p_stop = {5, 6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10, 5, 6, 7, 8, 9};
	const std::string kMidRoundStop = "t5t6t7t8t9t10t5t6t7";
	/* Prompt 1: 28-token prompt ending in "5, 6, 7, 8" so prefill samples 9 (pos=28) and
	 * round 1 matches prefix [0..4]="5,6,7,8,9" -> drafts [5..10]="10,5,6,20,21,22" across
	 * the 32-token KV block boundary (positions 29..34): accepts 3, rejects 3 in block 2,
	 * truncates block 2, and seals block 1 ([16..31]) in the same round. */
	const std::vector<int32_t> p_reject = {
		5,  6,  7,  8,  9,  10, 5,  6,  20, 21, 22, 23, 15, 16,
		17, 18, 19, 24, 25, 26, 27, 28, 29, 30, 5,  6,  7,  8,
	};
	constexpr size_t kCancelAfterTokens = 10u; /* 2nd accepted draft token in spec round 2 */

	cinder::RunStats ref_stop{}, ref_reject{}, ref_cancel{};
	{
		cinder::EngineOptions ropts;
		ropts.mode = cinder::ExecMode::SingleCpu;
		ropts.model_path = model_path;
		ropts.context_len = 64u;
		ropts.prefill_chunk = 32u;
		ropts.temperature = 0.0f;
		ropts.prefix_cache_slots = 0u;
		cinder::DualGpuEngine reng;
		std::string err;
		CHECK(reng.init(ropts, &err) == 0, ("accept parity ref init: " + err).c_str());

		cinder::GenerateRequest r0;
		r0.prompt_ids = p_stop;
		r0.max_tokens = 20u;
		r0.stop_strings = {kMidRoundStop};
		CHECK(reng.generate(r0, ref_stop, nullptr, &err) == 0, "accept parity ref stop");
		CHECK(ref_stop.stopped_by_sequence, "ref hit mid-round stop string");

		cinder::GenerateRequest r1;
		r1.prompt_ids = p_reject;
		r1.max_tokens = 20u;
		CHECK(reng.generate(r1, ref_reject, nullptr, &err) == 0,
		      "accept parity ref reject");
		CHECK(ref_reject.generated_ids.size() == 20u, "ref reject generated 20 tokens");

		cinder::GenerateRequest r2;
		r2.prompt_ids = p_stop;
		r2.max_tokens = 20u;
		CHECK(reng.generate(r2, ref_cancel, nullptr, &err) == 0,
		      "accept parity ref cancel");
		CHECK(ref_cancel.generated_ids.size() == 20u, "ref cancel generated 20 tokens");
	}
	if (!ref_stop.stopped_by_sequence || ref_reject.generated_ids.size() < 20u ||
	    ref_cancel.generated_ids.size() < kCancelAfterTokens) {
		return;
	}

	std::vector<int32_t> follow_prompt = p_reject;
	follow_prompt.insert(follow_prompt.end(), ref_reject.generated_ids.begin(),
	                     ref_reject.generated_ids.begin() + 16);
	const std::vector<int32_t> expected_tail(ref_reject.generated_ids.begin() + 16,
	                                         ref_reject.generated_ids.begin() + 20);
	const std::vector<int32_t> expected_cancel_prefix(ref_cancel.generated_ids.begin(),
	                                                  ref_cancel.generated_ids.begin() +
	                                                          kCancelAfterTokens);

	auto make_spec_opts = [&](uint32_t max_batch) {
		cinder::EngineOptions o;
		o.mode = cinder::ExecMode::Speculative;
		o.draft_mode = cinder::DraftMode::Ngram;
		o.target_gpu = cinder::GpuChoice::Cpu;
		o.draft_gpu = cinder::GpuChoice::Cpu;
		o.model_path = model_path;
		o.context_len = 64u;
		o.prefill_chunk = 32u;
		o.max_batch_size = max_batch;
		o.temperature = 0.0f;
		o.draft_tokens = 6u;
		o.draft_tokens_explicit = true;
		o.ngram_min_match = 3u;
		o.hybrid_draft.max_spec_concurrency = 4u;
		o.prefix_cache_slots = 0u; /* Isolate in-VRAM KV block sealing from RAM snapshots */
		return o;
	};

	/* 1. Solo speculative (max_batch_size = 1) */
	cinder::RunStats solo_stop{}, solo_reject{}, solo_cache_hit{};
	{
		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(make_spec_opts(1u), &err) == 0,
		      ("solo accept parity init: " + err).c_str());

		cinder::GenerateRequest r0;
		r0.prompt_ids = p_stop;
		r0.max_tokens = 20u;
		r0.stop_strings = {kMidRoundStop};
		CHECK(eng.generate(r0, solo_stop, nullptr, &err) == 0, "solo stop generate");
		CHECK(solo_stop.stopped_by_sequence == ref_stop.stopped_by_sequence,
		      "solo stop flag matches SingleCpu");
		CHECK(solo_stop.matched_stop == ref_stop.matched_stop,
		      "solo matched_stop matches SingleCpu");
		CHECK(solo_stop.generated_ids == ref_stop.generated_ids,
		      "solo mid-round stop tokens match SingleCpu");
		CHECK(solo_stop.spec_rounds > 0u && solo_stop.spec_accepted > 0u,
		      "solo stop exercised speculative drafting");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u, "solo stop freed all KV blocks");

		cinder::GenerateRequest r1;
		r1.prompt_ids = p_reject;
		r1.max_tokens = 20u;
		CHECK(eng.generate(r1, solo_reject, nullptr, &err) == 0, "solo reject generate");
		CHECK(solo_reject.generated_ids == ref_reject.generated_ids,
		      "solo partial-reject tokens match SingleCpu");
		CHECK(solo_reject.spec_rounds > 0u && 0u < solo_reject.spec_accepted &&
		              solo_reject.spec_accepted < solo_reject.spec_drafted,
		      "solo reject triggered partial draft rejection");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u,
		      "solo reject freed all KV blocks");

		/* Follow-up must hit sealed 16-token KV blocks in VRAM with RAM cache disabled. */
		const uint64_t hits_before = eng.kv_pool_stats().pool.shared_block_hits;
		CHECK(eng.kv_pool_stats().pool.warm_blocks >= 2u,
		      "solo reject left >= 2 warm sealed KV blocks");
		cinder::GenerateRequest r2;
		r2.prompt_ids = follow_prompt;
		r2.max_tokens = 4u;
		CHECK(eng.generate(r2, solo_cache_hit, nullptr, &err) == 0,
		      "solo sealed-cache followup");
		CHECK(eng.prefix_cache_stats().hits == 0u,
		      "solo followup bypassed disabled RAM prefix cache");
		CHECK(solo_cache_hit.prefix_cache_hit && solo_cache_hit.cached_prompt_tokens >= 32u,
		      "solo sealed full 16-token KV blocks cleanly for follow-up cache hit");
		CHECK(eng.kv_pool_stats().pool.shared_block_hits >= hits_before + 2u,
		      "solo followup incremented KV pool shared_block_hits");
		CHECK(solo_cache_hit.generated_ids == expected_tail,
		      "solo sealed-cache followup tokens match SingleCpu");
	}

	/* 2. Batched multi-slot speculative (max_batch_size = 2, concurrent slots) */
	cinder::RunStats batch_stop{}, batch_reject{}, batch_cache_hit{};
	{
		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(make_spec_opts(2u), &err) == 0,
		      ("batched accept parity init: " + err).c_str());

		int rc0 = -1, rc1 = -1;
		bool done0 = false, done1 = false;
		cinder::BatchSubmitItem i0{}, i1{};
		i0.req.prompt_ids = p_stop;
		i0.req.max_tokens = 20u;
		i0.req.stop_strings = {kMidRoundStop};
		i0.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
			rc0 = rc;
			batch_stop = st;
			done0 = true;
		};
		i1.req.prompt_ids = p_reject;
		i1.req.max_tokens = 20u;
		i1.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
			rc1 = rc;
			batch_reject = st;
			done1 = true;
		};
		CHECK(eng.submit_batch_request(std::move(i0)) == 0, "submit batch parity stop");
		CHECK(eng.submit_batch_request(std::move(i1)) == 0, "submit batch parity reject");

		uint32_t guard = 0u;
		bool saw_concurrent_spec = false;
		while (eng.step_batch(&err) && guard++ < 256u) {
			const auto bs = eng.batch_status();
			if (bs.active_slots >= 2u && bs.decoding_slots >= 1u && bs.spec_mode_active)
				saw_concurrent_spec = true;
		}
		CHECK(guard < 256u, "batched parity loop terminated");
		CHECK(saw_concurrent_spec,
		      "batched parity exercised concurrent multi-slot speculation");
		CHECK(done0 && rc0 == 0 && done1 && rc1 == 0, "batched parity requests succeeded");
		CHECK(batch_stop.stopped_by_sequence == ref_stop.stopped_by_sequence,
		      "batched stop flag matches SingleCpu");
		CHECK(batch_stop.matched_stop == ref_stop.matched_stop,
		      "batched matched_stop matches SingleCpu");
		CHECK(batch_stop.generated_ids == ref_stop.generated_ids,
		      "batched mid-round stop tokens match solo & SingleCpu");
		CHECK(batch_reject.generated_ids == ref_reject.generated_ids,
		      "batched partial-reject tokens match solo & SingleCpu");
		CHECK(batch_stop.spec_rounds > 0u && batch_reject.spec_rounds > 0u,
		      "batched parity exercised multi-slot speculative rounds");
		CHECK(0u < batch_reject.spec_accepted &&
		              batch_reject.spec_accepted < batch_reject.spec_drafted,
		      "batched reject triggered partial draft rejection");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u,
		      "batched parity freed all KV blocks");

		/* Follow-up must hit sealed 16-token KV blocks in VRAM with RAM cache disabled. */
		const uint64_t hits_before = eng.kv_pool_stats().pool.shared_block_hits;
		CHECK(eng.kv_pool_stats().pool.warm_blocks >= 2u,
		      "batched reject left >= 2 warm sealed KV blocks");
		cinder::GenerateRequest r2;
		r2.prompt_ids = follow_prompt;
		r2.max_tokens = 4u;
		CHECK(eng.generate(r2, batch_cache_hit, nullptr, &err) == 0,
		      "batched sealed-cache followup");
		CHECK(eng.prefix_cache_stats().hits == 0u,
		      "batched followup bypassed disabled RAM prefix cache");
		CHECK(batch_cache_hit.prefix_cache_hit &&
		              batch_cache_hit.cached_prompt_tokens >= 32u,
		      "batched sealed full 16-token KV blocks cleanly for follow-up cache hit");
		CHECK(eng.kv_pool_stats().pool.shared_block_hits >= hits_before + 2u,
		      "batched followup incremented KV pool shared_block_hits");
		CHECK(batch_cache_hit.generated_ids == expected_tail,
		      "batched sealed-cache followup tokens match SingleCpu");
	}

	/* 3. Mid-round cancel parity (solo vs batched) */
	for (uint32_t max_batch : {1u, 2u}) {
		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(make_spec_opts(max_batch), &err) == 0, "cancel parity init");

		std::atomic<bool> cancel0{false};
		std::vector<int32_t> streamed0;
		cinder::RunStats st0{}, st1{};
		int rc0 = -1, rc1 = -1;
		bool done0 = false, done1 = false;

		cinder::BatchSubmitItem i0{};
		i0.req.prompt_ids = p_stop;
		i0.req.max_tokens = 20u;
		i0.req.cancel_flag = &cancel0;
		i0.on_token = [&](int32_t tok, const std::string &) {
			streamed0.push_back(tok);
			if (streamed0.size() == kCancelAfterTokens)
				cancel0.store(true);
		};
		i0.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
			rc0 = rc;
			st0 = st;
			done0 = true;
		};
		CHECK(eng.submit_batch_request(std::move(i0)) == 0, "submit cancel req0");

		if (max_batch > 1u) {
			cinder::BatchSubmitItem i1{};
			i1.req.prompt_ids = p_reject;
			i1.req.max_tokens = 20u;
			i1.on_done = [&](int rc, const cinder::RunStats &st, const std::string &) {
				rc1 = rc;
				st1 = st;
				done1 = true;
			};
			CHECK(eng.submit_batch_request(std::move(i1)) == 0, "submit cancel req1");
		} else {
			done1 = true;
			rc1 = 0;
		}

		uint32_t guard = 0u;
		bool saw_concurrent_spec = false;
		while (eng.step_batch(&err) && guard++ < 256u) {
			if (max_batch > 1u) {
				const auto bs = eng.batch_status();
				if (bs.active_slots >= 2u && bs.decoding_slots >= 1u &&
				    bs.spec_mode_active)
					saw_concurrent_spec = true;
			}
		}
		CHECK(guard < 256u, "cancel parity loop terminated");
		CHECK(done0 && rc0 == 0 && st0.cancelled, "mid-round cancel marked cancelled");
		CHECK(st0.spec_rounds > 0u && st0.spec_accepted > 0u,
		      "mid-round cancel occurred inside a speculative round");
		CHECK(st0.generated_ids == expected_cancel_prefix,
		      "mid-round cancel emitted exact prefix");
		CHECK(streamed0 == expected_cancel_prefix,
		      "mid-round cancel streamed exact prefix");
		if (max_batch > 1u) {
			CHECK(saw_concurrent_spec,
			      "batched cancel exercised concurrent multi-slot speculation");
			CHECK(done1 && rc1 == 0 && !st1.cancelled,
			      "sibling slot finished cleanly on mid-round cancel");
			CHECK(st1.spec_rounds > 0u && st1.generated_ids == ref_reject.generated_ids,
			      "sibling slot matched SingleCpu after mid-round cancel");
		}
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u,
		      "mid-round cancel freed all KV blocks");
	}
}

} /* namespace */

int main(int argc, char **argv)
{
	bool cpu_only = false;
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--cpu-only") == 0)
			cpu_only = true;
	}

	const std::string llama_path = write_cyclic_llama_gguf(5555u, 6u);
	run_multislot_suite(llama_path, cinder::GpuChoice::Cpu, "CPU");
	test_recurrent_multislot_fallback();
	test_xtc_excluded_from_multislot_spec(llama_path);
	test_preemption_preserves_copy_and_adaptive(llama_path);
	test_multislot_verify_timing_no_pollute_v1(llama_path);
	test_enotsup_fallback_releases_draft_blocks(llama_path);
	test_solo_vs_batched_spec_round_acceptance_parity(llama_path);
	if (!cpu_only)
		run_multislot_suite(llama_path, cinder::GpuChoice::Metal, "Metal");
	(void)unlink(llama_path.c_str());

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_multislot_spec: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_multislot_spec (%s): PASS\n", cpu_only ? "cpu-only" : "cpu+metal");
	return 0;
}
