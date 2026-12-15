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

#include "mini_gguf.h"
#include "scheduler.h"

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
	const std::string path =
		"/tmp/cinder_mspec_llama_" + std::to_string(seed) + "_" + std::to_string(getpid()) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

void run_multislot_suite(const std::string &model_path,
			 cinder::GpuChoice target_gpu,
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
		ropts.mode               = cinder::ExecMode::SingleCpu;
		ropts.model_path         = model_path;
		ropts.context_len        = 64u;
		ropts.max_tokens         = kGen;
		ropts.temperature        = 0.0f;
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
	sopts.mode                              = cinder::ExecMode::Speculative;
	sopts.draft_mode                        = cinder::DraftMode::Ngram;
	sopts.target_gpu                        = target_gpu;
	sopts.draft_gpu                         = target_gpu;
	sopts.model_path                        = model_path;
	sopts.context_len                       = 64u;
	sopts.max_batch_size                    = 4u;
	sopts.max_tokens                        = kGen;
	sopts.temperature                       = 0.0f;
	sopts.draft_tokens                      = 4u;
	sopts.draft_tokens_explicit             = true;
	sopts.ngram_min_match                   = 4u;
	sopts.hybrid_draft.max_spec_concurrency = 4u;
	sopts.prefix_cache_slots                = 0u;

	cinder::DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(sopts, &err) == 0, (std::string(label) + " init failed: " + err).c_str());

	std::vector<cinder::RunStats> stats(prompts.size());
	std::vector<int>              rcs(prompts.size(), -1);
	std::vector<bool>             done(prompts.size(), false);
	for (size_t i = 0u; i < prompts.size(); i++) {
		cinder::BatchSubmitItem item{};
		item.req.prompt_ids = prompts[i];
		item.req.max_tokens = kGen;
		item.on_done = [&, i](int rc, const cinder::RunStats &st, const std::string &) {
			rcs[i]   = rc;
			stats[i] = st;
			done[i]  = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0,
		      (std::string(label) + ": submit batch item").c_str());
	}
	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 512u) {}
	CHECK(guard < 512u, (std::string(label) + ": 3-slot batch loop terminated").c_str());

	uint32_t slots_with_spec = 0u;
	for (size_t i = 0u; i < prompts.size(); i++) {
		CHECK(done[i] && rcs[i] == 0, (std::string(label) + ": concurrent request succeeded").c_str());
		CHECK(stats[i].generated_ids == ref_ids[i],
		      (std::string(label) + ": multi-slot ngram output matches SingleCpu token-for-token").c_str());
		if (stats[i].spec_rounds > 0u && stats[i].spec_accepted > 0u)
			slots_with_spec++;
	}
	CHECK(slots_with_spec == prompts.size(),
	      (std::string(label) + ": all 3 concurrent slots speculated and accepted drafts").c_str());

	/* Concurrency cutoff: submit 4 concurrent requests == max_spec_concurrency -> exact parity */
	std::vector<cinder::RunStats> cut_stats(4u);
	std::vector<int>              cut_rcs(4u, -1);
	std::vector<bool>             cut_done(4u, false);
	for (size_t i = 0u; i < 4u; i++) {
		cinder::BatchSubmitItem item{};
		item.req.prompt_ids = prompts[i % prompts.size()];
		item.req.max_tokens = 12u;
		item.on_done = [&, i](int rc, const cinder::RunStats &st, const std::string &) {
			cut_rcs[i]   = rc;
			cut_stats[i] = st;
			cut_done[i]  = true;
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0,
		      (std::string(label) + ": submit cutoff batch item").c_str());
	}
	guard = 0u;
	while (eng.step_batch(&err) && guard++ < 512u) {}
	CHECK(guard < 512u, (std::string(label) + ": 4-slot cutoff batch loop terminated").c_str());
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
	sopts.mode               = cinder::ExecMode::Speculative;
	sopts.draft_mode         = cinder::DraftMode::Ngram;
	sopts.target_gpu         = cinder::GpuChoice::Cpu;
	sopts.draft_gpu          = cinder::GpuChoice::Cpu;
	sopts.model_path         = rec_path;
	sopts.context_len        = 64u;
	sopts.max_batch_size     = 2u;
	sopts.max_tokens         = 12u;
	sopts.temperature        = 0.0f;
	sopts.prefix_cache_slots = 0u;

	cinder::DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(sopts, &err) == 0, ("rec init failed: " + err).c_str());

	cinder::RunStats s[2];
	int              rc[2]   = {-1, -1};
	bool             done[2] = {false, false};
	for (size_t i = 0u; i < 2u; i++) {
		cinder::BatchSubmitItem item{};
		item.req.prompt_ids = p;
		item.req.max_tokens = 12u;
		item.on_done = [&, i](int r, const cinder::RunStats &st, const std::string &) {
			rc[i]   = r;
			s[i]    = st;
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
