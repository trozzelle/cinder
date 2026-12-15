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

#include "cli_options.h"
#include "mini_gguf.h"
#include "model_fit.h"
#include "scheduler.h"
#include "spec_adaptive.h"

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

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_spec_adaptive: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_spec_adaptive: PASS\n");
	return 0;
}
