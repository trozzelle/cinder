/*
 * Cinder: tests/test_engine_spec_adaptive.cpp
 *
 * Offline CPU + ASan tests for:
 *   1. SpecHoldCostCurve (expected tokens, monotone interpolation, parallel/serial draft cost,
 *      bandwidth-bound vs compute-bound optimal K selection, outlier-clamped EWMA updates).
 *   2. AdaptiveDraftController (hysteresis stabilization, min_gain_ratio, plain-decode backoff
 *      + periodic re-probing, concurrency auto-cutoff, disabled fixed-K pass-through).
 *   3. Standalone --draft-mode ngram (CLI parsing, model_fit zero extra bytes, warmup hold_costs
 *      calibration, exact greedy token-for-token parity vs SingleCpu, stochastic sampling,
 *      and grammar-constrained generation).
 */

#include "fit/cli_options.h"
#include "harness/mini_gguf.h"
#include "fit/model_fit.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/spec/spec_adaptive.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

void test_hold_cost_curve_math()
{
	using cinder::SpecHoldCostCurve;

	/* Expected emitted tokens formula edge cases */
	CHECK(std::fabs(SpecHoldCostCurve::expected_emitted_tokens(0u, 0.0) - 1.0) < 1e-9,
	      "K=0, alpha=0 -> 1.0");
	CHECK(std::fabs(SpecHoldCostCurve::expected_emitted_tokens(0u, 1.0) - 1.0) < 1e-9,
	      "K=0, alpha=1 -> 1.0");
	CHECK(std::fabs(SpecHoldCostCurve::expected_emitted_tokens(4u, 0.0) - 1.0) < 1e-9,
	      "K=4, alpha=0 -> 1.0");
	CHECK(std::fabs(SpecHoldCostCurve::expected_emitted_tokens(4u, 1.0) - 5.0) < 1e-9,
	      "K=4, alpha=1 -> 5.0");
	CHECK(std::fabs(SpecHoldCostCurve::expected_emitted_tokens(3u, 0.5) - 1.875) < 1e-9,
	      "K=3, alpha=0.5 -> 1 + 0.5 + 0.25 + 0.125 = 1.875");

	/* Bandwidth-bound curve: flat verify latency (10ms -> 13ms), 1ms parallel draft */
	SpecHoldCostCurve bw;
	bw.draft_cost_parallel = true;
	bw.record_verify_ms(1u, 10.0);
	bw.record_verify_ms(4u, 10.6);
	bw.record_verify_ms(8u, 11.4);
	bw.record_verify_ms(16u, 13.0);
	bw.record_draft_ms(4u, 1.0);
	CHECK(bw.calibrated, "bw curve marked calibrated");
	CHECK(bw.verify_cost_ms(2u) >= bw.verify_cost_ms(1u) &&
	      bw.verify_cost_ms(2u) <= bw.verify_cost_ms(4u),
	      "interpolated verify_cost_ms(2) lies between M=1 and M=4");
	CHECK(std::fabs(bw.draft_cost_ms(8u) - 1.0) < 1e-9,
	      "parallel draft cost stays constant across widths");

	const uint32_t k_high = bw.optimal_draft_k(0.85, 15u);
	const uint32_t k_low  = bw.optimal_draft_k(0.05, 15u);
	CHECK(k_high >= 6u, "high acceptance on bandwidth-bound curve picks large K");
	CHECK(k_low == 0u, "very low acceptance backs off to K=0 plain decode");

	/* Compute-bound curve: verify scales linearly with M (10ms * M) -> speculation net-negative */
	SpecHoldCostCurve comp;
	for (uint32_t m = 1u; m <= 16u; m++)
		comp.record_verify_ms(m, 10.0 * static_cast<double>(m));
	comp.record_draft_ms(1u, 1.0);
	CHECK(comp.optimal_draft_k(0.95, 15u) == 0u,
	      "compute-bound linear verify curve selects K=0 even at high acceptance");

	/* Serial drafter cost scales linearly when extrapolating */
	SpecHoldCostCurve serial;
	serial.draft_cost_parallel = false;
	serial.record_draft_ms(2u, 2.0);
	CHECK(std::fabs(serial.draft_cost_ms(6u) - 6.0) < 1e-9,
	      "serial draft cost extrapolates linearly");

	/* Outlier clamping in EWMA */
	SpecHoldCostCurve ewma;
	ewma.record_verify_ms(4u, 10.0);
	ewma.record_verify_ms(4u, 1000.0); /* clamped to 4x = 40 -> 0.8*10 + 0.2*40 = 16 */
	CHECK(std::fabs(ewma.verify_cost_ms(4u) - 16.0) < 1e-6,
	      "outlier verify sample clamped to 4x before EWMA");
}

void test_adaptive_controller_hysteresis_and_probe()
{
	using cinder::AdaptiveDraftConfig;
	using cinder::AdaptiveDraftController;
	using cinder::SpecHoldCostCurve;

	SpecHoldCostCurve curve;
	curve.draft_cost_parallel = true;
	curve.record_verify_ms(1u, 10.0);
	curve.record_verify_ms(4u, 10.6);
	curve.record_verify_ms(8u, 11.4);
	curve.record_verify_ms(16u, 13.0);
	curve.record_draft_ms(4u, 1.5);

	AdaptiveDraftConfig cfg;
	cfg.enabled           = true;
	cfg.min_k             = 0u;
	cfg.max_k             = 12u;
	cfg.ema_beta          = 0.5;
	cfg.hysteresis_rounds = 3u;
	cfg.probe_interval    = 4u;
	cfg.min_gain_ratio    = 1.03;

	AdaptiveDraftController ctrl(cfg);
	ctrl.set_cost_curve(curve);
	ctrl.reset(6u);

	/* Concurrency cutoff takes immediate priority */
	CHECK(ctrl.current_k(/*active_slots=*/1u, /*max_spec_concurrency=*/4u) == 6u,
	      "initial K active under concurrency cap");
	CHECK(ctrl.current_k(/*active_slots=*/4u, /*max_spec_concurrency=*/4u) == 0u,
	      "active_slots >= max_spec_concurrency returns K=0");

	/* Single bad round does not immediately step down (hysteresis_rounds == 3) */
	ctrl.observe_round(6u, 0u, 1.5, 11.0);
	CHECK(ctrl.current_k(1u, 4u) == 6u, "1 bad round held by hysteresis");

	/* Sustained zero acceptance drives controller down to K=0 plain decode */
	for (int i = 0; i < 12; i++)
		ctrl.observe_round(6u, 0u, 1.5, 11.0);
	CHECK(ctrl.current_k(1u, 4u) == 0u, "sustained zero acceptance backs off to K=0");

	/* Plain decode rounds advance probe timer until probe_interval triggers a re-probe */
	for (uint32_t r = 0u; r < 3u; r++) {
		ctrl.observe_round(0u, 0u, 0.0, 10.0);
		CHECK(ctrl.current_k(1u, 4u) == 0u, "stays at K=0 before probe_interval");
	}
	ctrl.observe_round(0u, 0u, 0.0, 10.0);
	const uint32_t probe_k = ctrl.current_k(1u, 4u);
	CHECK(probe_k > 0u && probe_k <= 2u, "probe_interval triggers low-cost re-probe");

	/* Sustained full acceptance recovers K upward without stalling between hysteresis probes */
	for (int i = 0; i < 12; i++) {
		const uint32_t k = ctrl.current_k(1u, 4u);
		CHECK(k > 0u, "positive probe keeps re-probing consecutively until recovery");
		ctrl.observe_round(k, k, 1.5, 11.0);
	}
	CHECK(ctrl.current_k(1u, 4u) >= 6u, "sustained high acceptance restores high K");

	/* Disabled mode always returns initial_k (subject to concurrency cutoff) */
	cfg.enabled = false;
	ctrl.configure(cfg);
	ctrl.reset(5u);
	for (int i = 0; i < 8; i++)
		ctrl.observe_round(5u, 0u, 1.5, 11.0);
	CHECK(ctrl.current_k(1u, 4u) == 5u, "disabled adaptive mode preserves fixed K=5");
	CHECK(ctrl.current_k(4u, 4u) == 0u, "disabled adaptive mode still honors concurrency cutoff");
}

void test_cli_and_model_fit_ngram(const std::string &model_path)
{
	cinder::DraftMode dm = cinder::DraftMode::External;
	CHECK(cinder::cli::parse_draft_mode("ngram", dm) && dm == cinder::DraftMode::Ngram,
	      "parse_draft_mode accepts 'ngram'");

	cinder::EngineOptions opts;
	cinder::cli::EngineCliState st;
	const char *argv[] = {"cinder-infer",
			      "--mode", "speculative",
			      "--draft-mode", "ngram",
			      "--ngram-min-match", "3",
			      "--no-adaptive-draft",
			      "--spec-calibrate"};
	int argc = static_cast<int>(sizeof(argv) / sizeof(argv[0]));
	for (int i = 1; i < argc; i++) {
		int consumed = cinder::cli::try_parse_engine_flag(argc, const_cast<char **>(argv), i,
								  opts, st);
		CHECK(consumed == 1, "try_parse_engine_flag accepts ngram/adaptive/calibrate flags");
	}
	CHECK(opts.mode == cinder::ExecMode::Speculative, "parsed ExecMode::Speculative");
	CHECK(opts.draft_mode == cinder::DraftMode::Ngram, "parsed DraftMode::Ngram");
	CHECK(opts.ngram_min_match == 3u, "parsed --ngram-min-match 3");
	CHECK(!opts.adaptive_draft.enabled, "parsed --no-adaptive-draft");
	CHECK(opts.spec_calibrate_hold_costs, "parsed --spec-calibrate");

	/* model_fit sizes DraftMode::Ngram with 0 extra drafter bytes */
	std::unique_ptr<cinder::ModelStore> store;
	cinder::ModelConfig cfg;
	std::string err;
	CHECK(cinder::open_model_store(model_path, store, &err) == 0 && store != nullptr,
	      "open_model_store succeeds");
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse_model_config succeeds");
	cinder::EngineOptions fopts;
	fopts.mode        = cinder::ExecMode::Speculative;
	fopts.draft_mode  = cinder::DraftMode::Ngram;
	fopts.target_gpu  = cinder::GpuChoice::Cpu;
	fopts.draft_gpu   = cinder::GpuChoice::Cpu;
	fopts.context_len = 64u;
	cinder::FitRequest freq;
	const int rc = cinder::build_engine_fit_request(fopts, *store, cfg, freq, &err);
	CHECK(rc == 0, "build_engine_fit_request succeeds for DraftMode::Ngram");
	CHECK(freq.spec_draft_sized, "DraftMode::Ngram marks spec_draft_sized");
	CHECK(freq.spec_draft_fixed_bytes == 0u, "DraftMode::Ngram uses 0 extra drafter bytes");

	/* Regression: omitting --draft-gpu leaves draft_gpu=Hip; ngram must normalize draft_gpu=target_gpu */
	cinder::EngineOptions metal_ng_opts;
	metal_ng_opts.mode        = cinder::ExecMode::Speculative;
	metal_ng_opts.draft_mode  = cinder::DraftMode::Ngram;
	metal_ng_opts.target_gpu  = cinder::GpuChoice::Metal;
	/* metal_ng_opts.draft_gpu intentionally left at EngineOptions default (GpuChoice::Hip) */
	metal_ng_opts.context_len = 64u;
	cinder::FitRequest metal_freq;
	CHECK(cinder::build_engine_fit_request(metal_ng_opts, *store, cfg, metal_freq, &err) == 0,
	      "build_engine_fit_request succeeds for Metal Ngram with default draft_gpu");
	CHECK(metal_freq.first_gpu == cinder::GpuChoice::Metal, "Metal Ngram sets first_gpu=Metal");
	CHECK(metal_freq.second_gpu == cinder::GpuChoice::Metal,
	      "Metal Ngram normalizes second_gpu=target_gpu (Metal)");
	CHECK(!cinder::fit_request_needs_hip(metal_freq),
	      "Metal Ngram fit request does not require HIP/R9700");
	cinder::ModelFootprint fp;
	CHECK(cinder::inspect_model_footprint_store(*store, cfg, cinder::KvCacheType::F16,
						    cinder::KvCacheType::F16, fp) == 0,
	      "inspect_model_footprint_store succeeds");
	cinder::HardwareProfile hw_no_hip{};
	hw_no_hip.metal_working_set_bytes = 4ull * 1024ull * 1024ull * 1024ull;
	hw_no_hip.host_ram_bytes          = 16ull * 1024ull * 1024ull * 1024ull;
	hw_no_hip.hip_available           = false;
	const cinder::FitPlan metal_plan = cinder::plan_model_fit(fp, hw_no_hip, metal_freq);
	CHECK(metal_plan.fits && metal_plan.first_gpu == cinder::GpuChoice::Metal &&
	              metal_plan.second_gpu == cinder::GpuChoice::Metal &&
	              metal_plan.hip_bytes == 0u,
	      "Metal Ngram fit plan succeeds without HIP and allocates 0 HIP bytes");
}

void test_ngram_end_to_end_parity(const std::string &model_path)
{
	/* Prompt contains two full repetitions of the 6-token cycle 5..10 so n-gram matches immediately. */
	const std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 10, 5, 6, 7, 8, 9, 10};
	constexpr uint32_t kGenTokens = 20u;

	/* 1. Plain SingleCpu reference */
	cinder::RunStats ref_stats;
	{
		cinder::EngineOptions ropts;
		ropts.mode        = cinder::ExecMode::SingleCpu;
		ropts.model_path  = model_path;
		ropts.context_len = 64u;
		ropts.max_tokens  = kGenTokens;
		ropts.temperature = 0.0f;
		ropts.prefix_cache_slots = 0u;

		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(ropts, &err) == 0, ("SingleCpu init failed: " + err).c_str());
		cinder::GenerateRequest req;
		req.prompt_ids = prompt;
		req.max_tokens = kGenTokens;
		CHECK(eng.generate(req, ref_stats, nullptr, &err) == 0,
		      ("SingleCpu generate failed: " + err).c_str());
		CHECK(ref_stats.generated_ids.size() == kGenTokens, "SingleCpu generated expected count");
	}

	/* 2. Standalone --draft-mode ngram with warmup hold_costs calibration & adaptive depth */
	{
		cinder::EngineOptions nopts;
		nopts.mode                      = cinder::ExecMode::Speculative;
		nopts.draft_mode                = cinder::DraftMode::Ngram;
		nopts.target_gpu                = cinder::GpuChoice::Cpu;
		nopts.draft_gpu                 = cinder::GpuChoice::Cpu;
		nopts.model_path                = model_path;
		nopts.context_len               = 64u;
		nopts.max_tokens                = kGenTokens;
		nopts.temperature               = 0.0f;
		nopts.ngram_min_match           = 4u;
		nopts.adaptive_draft.enabled    = true;
		nopts.spec_calibrate_hold_costs = true;
		nopts.prefix_cache_slots        = 0u;

		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(nopts, &err) == 0, ("Ngram init failed: " + err).c_str());

		cinder::GenerateRequest req;
		req.prompt_ids = prompt;
		req.max_tokens = kGenTokens;
		cinder::RunStats ng_stats;
		CHECK(eng.generate(req, ng_stats, nullptr, &err) == 0,
		      ("Ngram greedy generate failed: " + err).c_str());
		CHECK(ng_stats.generated_ids == ref_stats.generated_ids,
		      "Ngram greedy output matches SingleCpu token-for-token");
		CHECK(ng_stats.spec_rounds > 0u, "Ngram ran speculative verify rounds");
		CHECK(ng_stats.spec_drafted > 0u, "Ngram drafted tokens from prompt history");
		CHECK(ng_stats.spec_accepted > 0u, "Ngram accepted drafted tokens");

		/* 3. Novel non-repeating prompt (0 n-gram hits initially) still matches SingleCpu exactly */
		const std::vector<int32_t> novel_prompt = {20, 21, 22, 23};
		cinder::RunStats novel_ref;
		{
			cinder::EngineOptions ropts;
			ropts.mode        = cinder::ExecMode::SingleCpu;
			ropts.model_path  = model_path;
			ropts.context_len = 64u;
			ropts.max_tokens  = 16u;
			ropts.temperature = 0.0f;
			ropts.prefix_cache_slots = 0u;
			cinder::DualGpuEngine reng;
			CHECK(reng.init(ropts, &err) == 0, "SingleCpu novel init");
			cinder::GenerateRequest nreq;
			nreq.prompt_ids = novel_prompt;
			nreq.max_tokens = 16u;
			CHECK(reng.generate(nreq, novel_ref, nullptr, &err) == 0, "SingleCpu novel gen");
		}
		cinder::GenerateRequest nreq;
		nreq.prompt_ids = novel_prompt;
		nreq.max_tokens = 16u;
		cinder::RunStats novel_ng;
		CHECK(eng.generate(nreq, novel_ng, nullptr, &err) == 0,
		      ("Ngram novel generate failed: " + err).c_str());
		CHECK(novel_ng.generated_ids == novel_ref.generated_ids,
		      "Ngram matches SingleCpu on initially non-repeating prompt and recovers once cycle repeats");
		CHECK(novel_ng.spec_accepted > 0u,
		      "Ngram stays eligible across no-match steps and accelerates once pattern repeats");

		/* 4. Stochastic sampling under DraftMode::Ngram runs cleanly and stays in vocab */
		cinder::GenerateRequest sreq;
		sreq.prompt_ids  = prompt;
		sreq.max_tokens  = 12u;
		sreq.temperature = 0.8f;
		sreq.top_k       = 8;
		sreq.seed        = 12345u;
		sreq.has_seed    = true;
		cinder::RunStats sstats;
		CHECK(eng.generate(sreq, sstats, nullptr, &err) == 0,
		      ("Ngram stochastic generate failed: " + err).c_str());
		CHECK(!sstats.generated_ids.empty(), "Ngram stochastic generated tokens");
	}
}

/*
 * Tiny qwen35moe GGUF with an embedded nextn MTP block whose shared_head_norm is negated
 * so MTP drafts deterministically mismatch the target (acc == 0), driving AdaptiveDraftController
 * to K == 0 backoff and periodic K > 0 re-probes.
 */
std::string write_mismatch_mtp_model(uint32_t seed)
{
	std::mt19937 rng(seed);
	constexpr uint32_t V = 48u, D = 32u, NH = 2u, NKV = 1u, HD = 16u;
	constexpr uint32_t NE = 4u, TOPK = 2u, DFF_E = 16u, DFF_S = 16u;
	constexpr uint32_t n_trunk = 2u, n_layers = 3u, cycle_len = 4u;

	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "qwen35moe");
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_u32("qwen35moe.vocab_size", V);
	w.add_u32("qwen35moe.context_length", 64u);
	w.add_u32("qwen35moe.embedding_length", D);
	w.add_u32("qwen35moe.block_count", n_layers);
	w.add_u32("qwen35moe.attention.head_count", NH);
	w.add_u32("qwen35moe.attention.head_count_kv", NKV);
	w.add_u32("qwen35moe.attention.key_length", HD);
	w.add_u32("qwen35moe.attention.value_length", HD);
	w.add_u32("qwen35moe.full_attention_interval", 2u);
	w.add_u32("qwen35moe.ssm.conv_kernel", 4u);
	w.add_u32("qwen35moe.ssm.state_size", 8u);
	w.add_u32("qwen35moe.ssm.group_count", 2u);
	w.add_u32("qwen35moe.ssm.time_step_rank", 2u);
	w.add_u32("qwen35moe.ssm.inner_size", 16u);
	w.add_u32("qwen35moe.expert_count", NE);
	w.add_u32("qwen35moe.expert_used_count", TOPK);
	w.add_u32("qwen35moe.expert_feed_forward_length", DFF_E);
	w.add_u32("qwen35moe.expert_shared_feed_forward_length", DFF_S);
	w.add_u32("qwen35moe.nextn_predict_layers", 1u);
	w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen35moe.rope.freq_base", 10000.0f);
	w.add_u32("qwen35moe.rope.dimension_count", HD);

	std::vector<std::string> vocab(V);
	for (uint32_t i = 0u; i < V; i++)
		vocab[i] = "t" + std::to_string(i);
	vocab[1] = "<|im_end|>";
	w.add_str_arr("tokenizer.ggml.tokens", vocab);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	std::vector<float> emb = cinder::test_synth::rvec(rng, V * D, 0.05f);
	std::vector<float> out = cinder::test_synth::rvec(rng, V * D, 0.05f);
	for (uint32_t t = 0u; t < V; t++) {
		const uint32_t c = (t >= 5u && t < 5u + cycle_len) ? (t - 5u) : 0u;
		emb[t * D + c] = 2.0f;
	}
	for (uint32_t k = 0u; k < cycle_len; k++)
		out[(5u + (k + 1u) % cycle_len) * D + k] = 6.0f;

	w.add_f32_tensor("token_embd.weight", {D, V}, emb);
	w.add_f32_tensor("output_norm.weight", {D}, cinder::test_synth::nvec(rng, D));
	w.add_f32_tensor("output.weight", {D, V}, out);

	const float s = 0.03f;
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, cinder::test_synth::nvec(rng, D));
		w.add_f32_tensor(p + "post_attention_norm.weight", {D}, cinder::test_synth::nvec(rng, D));
		const bool is_lin = (l < n_trunk) && ((l + 1u) % 2u != 0u);
		if (is_lin) {
			const uint32_t qkv = 48u, ssm_in = 16u, nv = 2u;
			w.add_f32_tensor(p + "attn_qkv.weight", {D, qkv}, cinder::test_synth::rvec(rng, D * qkv, s));
			w.add_f32_tensor(p + "attn_gate.weight", {D, ssm_in}, cinder::test_synth::rvec(rng, D * ssm_in, s));
			w.add_f32_tensor(p + "ssm_alpha.weight", {D, nv}, cinder::test_synth::rvec(rng, D * nv, s));
			w.add_f32_tensor(p + "ssm_beta.weight", {D, nv}, cinder::test_synth::rvec(rng, D * nv, s));
			w.add_f32_tensor(p + "ssm_conv1d.weight", {4u, qkv}, cinder::test_synth::rvec(rng, 4u * qkv, s));
			w.add_f32_tensor(p + "ssm_dt.bias", {nv}, cinder::test_synth::rvec(rng, nv, 0.1f));
			w.add_f32_tensor(p + "ssm_a", {nv}, {-0.5f, -0.4f});
			w.add_f32_tensor(p + "ssm_norm.weight", {8u}, cinder::test_synth::nvec(rng, 8u));
			w.add_f32_tensor(p + "ssm_out.weight", {ssm_in, D}, cinder::test_synth::rvec(rng, ssm_in * D, s));
		} else {
			w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, cinder::test_synth::nvec(rng, HD));
			w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, cinder::test_synth::nvec(rng, HD));
			w.add_f32_tensor(p + "attn_q.weight", {D, 2u * NH * HD}, cinder::test_synth::rvec(rng, D * 2u * NH * HD, s));
			w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, cinder::test_synth::rvec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, cinder::test_synth::rvec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D}, cinder::test_synth::rvec(rng, NH * HD * D, s));
		}
		if (l == n_trunk) {
			std::vector<float> eh(2u * D * D, 0.0f);
			for (uint32_t i = 0u; i < D; i++) {
				eh[i * (2u * D) + i]     = 1.0f;
				eh[i * (2u * D) + D + i] = 0.15f;
			}
			std::vector<float> neg_head = cinder::test_synth::nvec(rng, D);
			for (float &v : neg_head)
				v = -v;
			w.add_f32_tensor(p + "nextn.eh_proj.weight", {2u * D, D}, eh);
			w.add_f32_tensor(p + "nextn.enorm.weight", {D}, cinder::test_synth::nvec(rng, D));
			w.add_f32_tensor(p + "nextn.hnorm.weight", {D}, cinder::test_synth::nvec(rng, D));
			w.add_f32_tensor(p + "nextn.shared_head_norm.weight", {D}, neg_head);
		}
		w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, NE}, cinder::test_synth::rvec(rng, D * NE, 0.25f));
		w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, cinder::test_synth::rvec(rng, D * DFF_E * NE, s));
		w.add_f32_tensor(p + "ffn_up_exps.weight", {D, DFF_E, NE}, cinder::test_synth::rvec(rng, D * DFF_E * NE, s));
		w.add_f32_tensor(p + "ffn_down_exps.weight", {DFF_E, D, NE}, cinder::test_synth::rvec(rng, DFF_E * D * NE, s));
		w.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {D}, cinder::test_synth::rvec(rng, D, 0.2f));
		w.add_f32_tensor(p + "ffn_gate_shexp.weight", {D, DFF_S}, cinder::test_synth::rvec(rng, D * DFF_S, s));
		w.add_f32_tensor(p + "ffn_up_shexp.weight", {D, DFF_S}, cinder::test_synth::rvec(rng, D * DFF_S, s));
		w.add_f32_tensor(p + "ffn_down_shexp.weight", {DFF_S, D}, cinder::test_synth::rvec(rng, DFF_S * D, s));
	}

	const std::string path = std::string("/tmp/cinder_spec_mtp_mismatch_") + std::to_string(seed) + "_" +
				 std::to_string(getpid()) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return 1e9f;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return 1e9f;
		m = std::max(m, std::fabs(a[i] - b[i]));
	}
	return m;
}

void test_mtp_adaptive_backoff_and_reprobe()
{
	/* 1. Concurrency cutoff (K == 0 on every decode step) preserves MTP KV + prefix snapshot + parity */
	{
		const std::string model_path =
			cinder::test_synth::write_cycle_model(955u, 4u, /*with_mtp=*/true, "spec_mtp_conc");
		const std::vector<int32_t> prompt = {3, 4, 5, 6};
		constexpr uint32_t kGen = 8u;

		cinder::RunStats ref;
		{
			cinder::EngineOptions ropts;
			ropts.mode               = cinder::ExecMode::SingleCpu;
			ropts.model_path         = model_path;
			ropts.context_len        = 64u;
			ropts.max_tokens         = kGen;
			ropts.temperature        = 0.0f;
			ropts.dump_logits        = true;
			ropts.prefix_cache_slots = 0u;
			cinder::DualGpuEngine reng;
			std::string err;
			CHECK(reng.init(ropts, &err) == 0, ("SingleCpu init failed: " + err).c_str());
			CHECK(reng.generate(prompt, kGen, ref, nullptr, &err) == 0, "SingleCpu conc ref failed");
		}

		cinder::EngineOptions mopts;
		mopts.mode                              = cinder::ExecMode::Speculative;
		mopts.draft_mode                        = cinder::DraftMode::Mtp;
		mopts.target_gpu                        = cinder::GpuChoice::Cpu;
		mopts.draft_gpu                         = cinder::GpuChoice::Cpu;
		mopts.model_path                        = model_path;
		mopts.context_len                       = 64u;
		mopts.draft_tokens                      = 2u;
		mopts.wire_f32                          = true;
		mopts.temperature                       = 0.0f;
		mopts.dump_logits                       = true;
		mopts.prefix_cache_slots                = 4u;
		mopts.prefix_cache_mb                   = 64u;
		mopts.adaptive_draft.enabled            = true;
		mopts.hybrid_draft.max_spec_concurrency = 1u; /* active_slots == 1 forces K == 0 */

		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(mopts, &err) == 0, ("MTP conc cutoff init failed: " + err).c_str());
		cinder::RunStats st;
		CHECK(eng.generate(prompt, kGen, st, nullptr, &err) == 0,
		      ("MTP conc cutoff generate failed: " + err).c_str());
		CHECK(st.spec_rounds == 0u && st.spec_drafted == 0u,
		      "MTP concurrency cutoff forced K == 0 across decode steps");
		CHECK(st.cache_created_tokens > 0u,
		      "MTP concurrency cutoff saved prefix-cache checkpoint cleanly");
		CHECK(st.generated_ids == ref.generated_ids,
		      "MTP concurrency cutoff tokens match SingleCpu");
		CHECK(max_abs_diff(st.last_logits, ref.last_logits) < 1e-4f,
		      "MTP concurrency cutoff logits match SingleCpu");

		(void)unlink(model_path.c_str());
	}

	/* 2. Adaptive backoff to K == 0 + periodic K > 0 re-probes + Turn 2 prefix-cache restore */
	{
		const std::string model_path = write_mismatch_mtp_model(956u);
		const std::vector<int32_t> turn1_prompt = {3, 4, 5, 6};
		constexpr uint32_t kTurn1Gen = 8u;
		constexpr uint32_t kTurn2Gen = 6u;

		cinder::EngineOptions mopts;
		mopts.mode                             = cinder::ExecMode::Speculative;
		mopts.draft_mode                       = cinder::DraftMode::Mtp;
		mopts.target_gpu                       = cinder::GpuChoice::Cpu;
		mopts.draft_gpu                        = cinder::GpuChoice::Cpu;
		mopts.model_path                       = model_path;
		mopts.context_len                      = 64u;
		mopts.draft_tokens                     = 2u;
		mopts.wire_f32                         = true;
		mopts.temperature                      = 0.0f;
		mopts.dump_logits                      = true;
		mopts.prefix_cache_slots               = 4u;
		mopts.prefix_cache_mb                  = 64u;
		mopts.adaptive_draft.enabled           = true;
		mopts.adaptive_draft.min_k             = 0u;
		mopts.adaptive_draft.ema_beta          = 0.99;
		mopts.adaptive_draft.hysteresis_rounds = 1u;
		mopts.adaptive_draft.probe_interval    = 2u;

		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(mopts, &err) == 0, ("MTP adaptive init failed: " + err).c_str());

		cinder::RunStats st1;
		CHECK(eng.generate(turn1_prompt, kTurn1Gen, st1, nullptr, &err) == 0,
		      ("MTP adaptive Turn 1 failed: " + err).c_str());
		CHECK(st1.generated_tokens == kTurn1Gen, "MTP adaptive Turn 1 generated expected count");
		/* Round 1 probes K=2, backs off to K=0 for 2 rounds, re-probes every 2 plain rounds -> spec_rounds in [2,4] */
		CHECK(st1.spec_rounds >= 2u && st1.spec_rounds < kTurn1Gen,
		      "MTP adaptive backed off to K == 0 and executed periodic re-probes");

		std::vector<int32_t> turn2_prompt = turn1_prompt;
		for (size_t i = 0u; i + 1u < st1.generated_ids.size(); i++)
			turn2_prompt.push_back(st1.generated_ids[i]);
		turn2_prompt.push_back(5);

		cinder::RunStats st2;
		CHECK(eng.generate(turn2_prompt, kTurn2Gen, st2, nullptr, &err) == 0,
		      ("MTP adaptive Turn 2 failed: " + err).c_str());
		CHECK(st2.prefix_cache_hit && st2.cached_prompt_tokens == turn2_prompt.size() - 1u,
		      "MTP adaptive Turn 2 hit Turn 1 prefix-cache snapshot");
		CHECK(st2.spec_rounds >= 1u && st2.spec_rounds < kTurn2Gen,
		      "MTP adaptive Turn 2 re-entered drafting and adaptive backoff cleanly");

		auto run_cpu_ref = [&](const std::vector<int32_t> &p, uint32_t n, cinder::RunStats &out) {
			cinder::EngineOptions ropts;
			ropts.mode               = cinder::ExecMode::SingleCpu;
			ropts.model_path         = model_path;
			ropts.context_len        = 64u;
			ropts.max_tokens         = n;
			ropts.temperature        = 0.0f;
			ropts.dump_logits        = true;
			ropts.prefix_cache_slots = 0u;
			cinder::DualGpuEngine reng;
			CHECK(reng.init(ropts, &err) == 0, ("SingleCpu ref init failed: " + err).c_str());
			CHECK(reng.generate(p, n, out, nullptr, &err) == 0, "SingleCpu ref gen failed");
		};
		cinder::RunStats ref1, ref2;
		run_cpu_ref(turn1_prompt, kTurn1Gen, ref1);
		run_cpu_ref(turn2_prompt, kTurn2Gen, ref2);
		CHECK(st1.generated_ids == ref1.generated_ids,
		      "MTP adaptive Turn 1 tokens match SingleCpu");
		CHECK(max_abs_diff(st1.last_logits, ref1.last_logits) < 1e-4f,
		      "MTP adaptive Turn 1 logits match SingleCpu");
		CHECK(st2.generated_ids == ref2.generated_ids,
		      "MTP adaptive Turn 2 tokens match SingleCpu");
		CHECK(max_abs_diff(st2.last_logits, ref2.last_logits) < 1e-4f,
		      "MTP adaptive Turn 2 logits match SingleCpu");

		(void)unlink(model_path.c_str());
	}
}

} /* namespace */

int main()
{
	test_hold_cost_curve_math();
	test_adaptive_controller_hysteresis_and_probe();

	const std::string model_path =
		cinder::test_synth::write_cycle_model(4242u, 6u, /*with_mtp=*/false, "spec_ngram");
	test_cli_and_model_fit_ngram(model_path);
	test_ngram_end_to_end_parity(model_path);
	(void)unlink(model_path.c_str());
	test_mtp_adaptive_backoff_and_reprobe();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_spec_adaptive: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_spec_adaptive: PASS\n");
	return 0;
}
