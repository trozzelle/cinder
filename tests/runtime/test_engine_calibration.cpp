/*
 * Cinder: tests/test_engine_calibration.cpp
 *
 * Offline unit and integration tests for engine/calibration.{h,cpp},
 * cli_options.h calibration flags, model_fit calibrated split ratios,
 * and scheduler calibration override resolution.
 */

#include "fit/calibration.h"
#include "fit/cli_options.h"
#include "fit/model_fit.h"
#include "runtime/scheduler/scheduler.h"

#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			++g_failures;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#define CHECK_NEAR(a, b, tol)                                                                      \
	do {                                                                                       \
		const double _a = static_cast<double>(a);                                          \
		const double _b = static_cast<double>(b);                                          \
		if (!std::isfinite(_a) || std::fabs(_a - _b) > (tol)) {                            \
			std::fprintf(stderr, "FAIL %s:%d: %s (%.6f) != %s (%.6f) +/- %.6f\n",      \
			             __FILE__, __LINE__, #a, _a, #b, _b,                           \
			             static_cast<double>(tol));                                    \
			++g_failures;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

std::string make_temp_dir()
{
	char tmpl[] = "/tmp/cinder_cal_test_XXXXXX";
	char *d = ::mkdtemp(tmpl);
	assert(d != nullptr);
	return std::string(d);
}

void rm_rf_simple(const std::string &path)
{
	(void)::unlink(path.c_str());
	(void)::rmdir(path.c_str());
}

void test_json_roundtrip_and_atomic_save()
{
	const std::string dir = make_temp_dir();
	const std::string sub = dir + "/nested";
	const std::string file = sub + "/calibration.json";

	CalibrationProfile p;
	p.calibrated_at = "2026-12-15T12:00:00Z";
	p.cinder_version = "0.1.0-test";
	p.host.apple_chip = "Apple M5 Max";
	p.host.metal_device = "Apple M5 Max";
	p.host.host_ram_bytes = 128ull * 1024ull * 1024ull * 1024ull;
	p.host.metal_ws_bytes = 96ull * 1024ull * 1024ull * 1024ull;
	p.host.metal_probed = true;
	p.host.supports_metal4 = true;
	p.host.macos_version = "26.0";
	p.host.hip_present = true;
	p.host.hip_device_name = "AMD Radeon AI PRO R9700";
	p.host.hip_vram_total_bytes = 32ull * 1024ull * 1024ull * 1024ull;
	p.host.hip_dart_pool_bytes = 2047ull * 1024ull * 1024ull;
	p.host.macrdna_version = "0.2.0";

	p.measurements.metal.mem_bw_gbps = 520.5;
	p.measurements.metal.wmma_gflops = {{128u, 18000.0}, {512u, 22000.0}};
	p.measurements.metal.mpp_gflops = {{128u, 31000.0}, {512u, 36500.0}};
	p.measurements.has_hip = true;
	p.measurements.hip.vram_bw_gbps = 618.0;
	p.measurements.hip.gemm_gflops = {{128u, 48000.0}, {512u, 67000.0}};
	p.measurements.tb5.measured = true;
	p.measurements.tb5.zero_copy_supported = true;
	p.measurements.tb5.zero_copy_h2d_gbps = 5.8;
	p.measurements.tb5.zero_copy_d2h_gbps = 5.2;
	p.measurements.tb5.zero_copy_rtt_us = 62.0;
	p.measurements.tb5.staged_h2d_gbps = 4.9;
	p.measurements.tb5.staged_d2h_gbps = 4.4;
	p.measurements.tb5.staged_rtt_us = 95.0;

	p.defaults = derive_host_calibration(p.measurements, p.host);

	CalibrationModelEntry me;
	me.calibrated_at = "2026-12-15T12:05:00Z";
	me.display_name = "Qwen3-32B-Q4_K_M.gguf";
	me.device = "metal";
	me.prefill_chunk_metal = 512u;
	me.prefill_chunk_hip = 1024u;
	me.matmul_path = "mpp";
	me.pd_min_prompt_tokens = 192u;
	me.max_spec_concurrency = 5u;
	for (uint32_t i = 0u; i < kCalHoldCostsLen; ++i)
		me.hold_costs_ms[i] = 3.5f + 0.4f * static_cast<float>(i);

	const std::string key =
		make_calibration_model_key(ArchKind::Qwen3, "ggml_block", 64u, 5120u,
	                                   18000000000ull, "/models/Qwen3-32B-Q4_K_M.gguf/");
	CHECK(key == "qwen3|ggml_block|64|5120|18000000000|Qwen3-32B-Q4_K_M.gguf");
	p.models[key] = me;

	std::string err;
	CHECK(save_calibration_profile(file, p, &err) == 0);

	struct stat dst = {};
	CHECK(::stat(sub.c_str(), &dst) == 0);
	CHECK((dst.st_mode & 0777) == 0700);
	struct stat fst = {};
	CHECK(::stat(file.c_str(), &fst) == 0);
	CHECK((fst.st_mode & 0777) == 0600);

	CalibrationProfile loaded;
	CHECK(load_calibration_profile(file, loaded, &err) == 0);
	CHECK(loaded.schema_version == kCalibrationSchemaVersion);
	CHECK(loaded.host.apple_chip == "Apple M5 Max");
	CHECK(loaded.host.supports_metal4);
	CHECK(loaded.host.hip_present);
	CHECK(loaded.host.hip_vram_total_bytes == p.host.hip_vram_total_bytes);
	CHECK(loaded.defaults.metal_matmul_path == "mpp");
	CHECK_NEAR(loaded.defaults.hip_split_ratio, p.defaults.hip_split_ratio, 1e-4);
	CHECK(loaded.models.count(key) == 1u);
	const auto &lme = loaded.models.at(key);
	CHECK(lme.prefill_chunk_metal == 512u);
	CHECK(lme.prefill_chunk_hip == 1024u);
	CHECK(lme.matmul_path == "mpp");
	CHECK(lme.pd_min_prompt_tokens == 192u);
	CHECK(lme.max_spec_concurrency == 5u);
	CHECK_NEAR(lme.hold_costs_ms[0], 3.5f, 1e-4);
	CHECK_NEAR(lme.hold_costs_ms[15], 9.5f, 1e-4);

	rm_rf_simple(file);
	rm_rf_simple(sub);
	rm_rf_simple(dir);
}

void test_corrupt_and_future_schema_rejected()
{
	const std::string dir = make_temp_dir();
	const std::string file = dir + "/bad.json";

	{
		std::ofstream ofs(file);
		ofs << "{not valid json";
	}
	CalibrationProfile p;
	std::string err;
	CHECK(load_calibration_profile(file, p, &err) == -EINVAL);
	CHECK(!err.empty());

	{
		std::ofstream ofs(file);
		ofs << R"({"schema_version": 99, "host": {"apple_chip": "Apple M9"}})";
	}
	CHECK(load_calibration_profile(file, p, &err) == -ENOTSUP);

	/* Missing file returns -ENOENT */
	CHECK(load_calibration_profile(dir + "/missing.json", p, &err) == -ENOENT);

	/* Out-of-range values are clamped on load */
	{
		std::ofstream ofs(file);
		ofs << R"({
			"schema_version": 1,
			"host": {"apple_chip": "Apple M5 Max", "host_ram_bytes": 68719476736},
			"defaults": {
				"metal_prefill_chunk_dense": 64,
				"metal_prefill_chunk_moe": 8192,
				"hip_split_ratio": 0.99,
				"pd_min_prompt_tokens": 99999,
				"metal_matmul_path": "bogus"
			}
		})";
	}
	CHECK(load_calibration_profile(file, p, &err) == 0);
	CHECK(p.defaults.metal_prefill_chunk_dense == kCalMinPrefillChunk);
	CHECK(p.defaults.metal_prefill_chunk_moe == kCalMaxMetalMoeChunk);
	CHECK_NEAR(p.defaults.hip_split_ratio, kCalMaxSplitRatio, 1e-5);
	CHECK(p.defaults.pd_min_prompt_tokens == kCalMaxPdPromptTokens);
	CHECK(p.defaults.metal_matmul_path.empty());

	rm_rf_simple(file);
	rm_rf_simple(dir);
}

void test_hardware_fingerprint_partial_match()
{
	CalibrationHostFingerprint saved;
	saved.apple_chip = "Apple M5 Max";
	saved.metal_device = "Apple M5 Max";
	saved.host_ram_bytes = 128ull << 30;
	saved.metal_probed = true;
	saved.supports_metal4 = true;
	saved.hip_present = true;
	saved.hip_device_name = "AMD Radeon AI PRO R9700";
	saved.hip_vram_total_bytes = 32ull << 30;

	/* 1. Exact Metal + HIP match */
	CalibrationHostFingerprint live = saved;
	CalibrationMatchResult m = match_calibration_hardware(saved, live);
	CHECK(m.metal_matches);
	CHECK(m.hip_matches);

	/* 2. Zero-GPU live check (metal_probed = false) still matches Metal & HIP */
	live.metal_probed = false;
	live.metal_device.clear();
	live.supports_metal4 = false;
	m = match_calibration_hardware(saved, live);
	CHECK(m.metal_matches);
	CHECK(m.hip_matches);

	/* 3. Unplugged eGPU -> partial match (Metal active, HIP inactive) */
	live.hip_present = false;
	live.hip_vram_total_bytes = 0u;
	m = match_calibration_hardware(saved, live);
	CHECK(m.metal_matches);
	CHECK(!m.hip_matches);

	/* 4. Different Apple Silicon chip -> total mismatch */
	live = saved;
	live.apple_chip = "Apple M4 Pro";
	m = match_calibration_hardware(saved, live);
	CHECK(!m.metal_matches);
	CHECK(!m.hip_matches);

	/* 5. Different RAM -> total mismatch */
	live = saved;
	live.host_ram_bytes = 64ull << 30;
	m = match_calibration_hardware(saved, live);
	CHECK(!m.metal_matches);
	CHECK(!m.hip_matches);
}

void test_derive_host_calibration_profiles()
{
	/* Case A: M4 Pro (~270 GB/s) + R9700 (~620 GB/s) over healthy TB5 */
	{
		CalibrationHostFingerprint host;
		host.apple_chip = "Apple M4 Pro";
		host.supports_metal4 = false;
		host.hip_present = true;

		CalibrationHostMeasurements m;
		m.metal.mem_bw_gbps = 270.0;
		m.metal.wmma_gflops = {
			{128u, 11000.0}, {256u, 12800.0}, {512u, 13000.0}, {1024u, 13050.0}};
		m.has_hip = true;
		m.hip.vram_bw_gbps = 620.0;
		m.hip.gemm_gflops = {
			{128u, 44000.0}, {256u, 58000.0}, {512u, 68000.0}, {1024u, 69000.0}};
		m.tb5.measured = true;
		m.tb5.zero_copy_supported = true;
		m.tb5.zero_copy_h2d_gbps = 5.6;
		m.tb5.zero_copy_d2h_gbps = 5.2;
		m.tb5.zero_copy_rtt_us = 65.0;
		m.tb5.staged_h2d_gbps = 4.8;
		m.tb5.staged_d2h_gbps = 4.5;
		m.tb5.staged_rtt_us = 95.0;

		const CalibrationHostDefaults d = derive_host_calibration(m, host);
		/* 620 * 0.90 = 558; 558 / (558 + 270) = 0.6739 -> snapped 0.65 */
		CHECK_NEAR(d.hip_split_ratio, 0.65f, 1e-4);
		/* 12800 >= 0.97 * 13050 (12658.5) -> smallest chunk within 3% is 256 */
		CHECK(d.metal_prefill_chunk_dense == 256u);
		CHECK(d.metal_prefill_chunk_moe == 512u);
		/* 68000 >= 0.97 * 69000 (66930) -> 512 dense, 1024 moe */
		CHECK(d.hip_prefill_chunk_dense == 512u);
		CHECK(d.hip_prefill_chunk_moe == 1024u);
		CHECK(!d.prefer_staged_tb5);
		CHECK(d.pd_min_prompt_tokens >= kCalMinPdPromptTokens &&
		      d.pd_min_prompt_tokens <= 512u);
	}

	/* Case B: M5 Max (~520 GB/s, MPP 1.6x WMMA) + R9700 (~620 GB/s) */
	{
		CalibrationHostFingerprint host;
		host.apple_chip = "Apple M5 Max";
		host.supports_metal4 = true;
		host.hip_present = true;

		CalibrationHostMeasurements m;
		m.metal.mem_bw_gbps = 520.0;
		m.metal.wmma_gflops = {{128u, 18000.0}, {256u, 20000.0}, {512u, 21000.0}};
		m.metal.mpp_gflops = {{128u, 29000.0}, {256u, 33000.0}, {512u, 36000.0}};
		m.has_hip = true;
		m.hip.vram_bw_gbps = 620.0;
		m.hip.gemm_gflops = {{128u, 45000.0}, {512u, 68000.0}};
		m.tb5.measured = true;
		m.tb5.zero_copy_supported = true;
		m.tb5.zero_copy_h2d_gbps = 5.8;
		m.tb5.zero_copy_d2h_gbps = 5.2;
		m.tb5.zero_copy_rtt_us = 60.0;

		const CalibrationHostDefaults d = derive_host_calibration(m, host);
		CHECK(d.metal_matmul_path == "mpp");
		/* 558 / (558 + 520) = 0.5176 -> snapped 0.50 */
		CHECK_NEAR(d.hip_split_ratio, 0.50f, 1e-4);
		CHECK(d.metal_prefill_chunk_dense == 512u);
		CHECK(d.metal_prefill_chunk_moe == 1024u);
	}

	/* Case C: M5 Ultra (~800 GB/s) + R9700 (~620 GB/s) + staged faster than zero-copy */
	{
		CalibrationHostFingerprint host;
		host.apple_chip = "Apple M5 Ultra";
		host.supports_metal4 = true;
		host.hip_present = true;

		CalibrationHostMeasurements m;
		m.metal.mem_bw_gbps = 800.0;
		m.has_hip = true;
		m.hip.vram_bw_gbps = 620.0;
		m.tb5.measured = true;
		m.tb5.zero_copy_supported = true;
		m.tb5.zero_copy_h2d_gbps = 2.0;
		m.tb5.zero_copy_d2h_gbps = 2.0;
		m.tb5.zero_copy_rtt_us = 80.0;
		m.tb5.staged_h2d_gbps = 4.0;
		m.tb5.staged_d2h_gbps = 3.8;
		m.tb5.staged_rtt_us = 90.0;

		const CalibrationHostDefaults d = derive_host_calibration(m, host);
		/* 558 / (558 + 800) = 0.4109 -> snapped 0.40 */
		CHECK_NEAR(d.hip_split_ratio, 0.40f, 1e-4);
		CHECK(d.prefer_staged_tb5);
	}
}

void test_derive_model_calibration_hold_costs_and_concurrency()
{
	/* Sparse monotone points -> piecewise linear interpolation + concurrency cutoff */
	CalibrationModelProbeRaw raw;
	raw.display_name = "test-model";
	raw.device = "metal";
	raw.metal_chunk_samples = {{128u, 1100.0}, {256u, 1480.0}, {512u, 1500.0}, {1024u, 1495.0}};
	raw.metal_wmma_tps = 1200.0;
	raw.metal_mpp_tps = 1500.0;
	raw.hold_samples = {{1u, 4.0}, {4u, 6.0}, {8u, 8.0}, {16u, 14.0}};
	raw.pd_samples = {{128u, 12.0, 14.0}, {256u, 24.0, 21.0}, {512u, 48.0, 32.0}};

	const CalibrationModelEntry me = derive_model_calibration(raw, nullptr);
	/* 1480 >= 0.97 * 1500 (1455) -> 256 wins */
	CHECK(me.prefill_chunk_metal == 256u);
	CHECK(me.matmul_path == "mpp");
	CHECK(me.pd_min_prompt_tokens == 256u);
	CHECK_NEAR(me.hold_costs_ms[0], 4.0f, 1e-4); /* M=1 */
	CHECK_NEAR(me.hold_costs_ms[3], 6.0f, 1e-4); /* M=4 */
	CHECK_NEAR(me.hold_costs_ms[5], 7.0f, 1e-4); /* M=6 */
	CHECK_NEAR(me.hold_costs_ms[6], 7.5f, 1e-4); /* M=7 >= 1.85 * 4.0 = 7.4 */
	CHECK_NEAR(me.hold_costs_ms[7], 8.0f, 1e-4); /* M=8 */
	CHECK_NEAR(me.hold_costs_ms[15], 14.0f, 1e-4);
	CHECK(me.max_spec_concurrency == 7u);

	/* Noisy non-monotone sample gets clamped monotone */
	CalibrationModelProbeRaw noisy;
	noisy.hold_samples = {{1u, 4.0}, {2u, 3.8}, {4u, 8.0}};
	const CalibrationModelEntry me2 = derive_model_calibration(noisy, nullptr);
	CHECK_NEAR(me2.hold_costs_ms[0], 4.0f, 1e-4);
	CHECK_NEAR(me2.hold_costs_ms[1], 4.0f, 1e-4);
	CHECK_NEAR(me2.hold_costs_ms[3], 8.0f, 1e-4);
	CHECK(me2.max_spec_concurrency == 4u);
}

void test_cli_flags_precedence_and_scheduler_integration()
{
	EngineOptions opts;
	cli::EngineCliState state;

	/* Parse explicit CLI flags including --calibration and --matmul-path */
	const char *argv[] = {
		"cinder-infer",  "--calibration", "/tmp/custom-cal.json",
		"--matmul-path", "wmma",          "--pd-min-prompt-tokens",
		"512",           "--split-layer", "12",
	};
	int argc = static_cast<int>(sizeof(argv) / sizeof(argv[0]));
	for (int i = 1; i < argc; ++i) {
		const int r =
			cli::try_parse_engine_flag(argc, const_cast<char **>(argv), i, opts, state);
		CHECK(r == 1);
	}
	cli::finalize_engine_options(opts, state);
	CHECK(opts.calibration_path == "/tmp/custom-cal.json");
	CHECK(!opts.no_calibration);
	CHECK(opts.explicit_flags.matmul_path_set);
	CHECK(opts.explicit_flags.pd_min_prompt_tokens_set);
	CHECK(opts.explicit_flags.split_layer_set);
	CHECK(!opts.explicit_flags.force_staged_set);
	CHECK(!opts.explicit_flags.prefill_chunk_set);

	/* Apply calibration where host/model disagree with explicit flags */
	CalibrationProfile prof;
	prof.defaults.metal_prefill_chunk_dense = 256u;
	prof.defaults.metal_prefill_chunk_moe = 1024u;
	prof.defaults.hip_prefill_chunk_dense = 1024u;
	prof.defaults.hip_prefill_chunk_moe = 2048u;
	prof.defaults.metal_matmul_path = "mpp";
	prof.defaults.hip_split_ratio = 0.65f;
	prof.defaults.pd_min_prompt_tokens = 128u;
	prof.defaults.prefer_staged_tb5 = true;

	CalibrationModelEntry me;
	me.device = "metal";
	me.prefill_chunk_metal = 512u;
	me.max_spec_concurrency = 6u;
	me.hold_costs_ms[0] = 4.0f;
	prof.models["mkey"] = me;

	CalibrationMatchResult match;
	match.metal_matches = true;
	match.hip_matches = true;

	const CalibratedEngineOverrides ov =
		resolve_calibrated_overrides(prof, match, "mkey", opts.explicit_flags);
	apply_calibration_overrides_to_options(ov, opts.explicit_flags, opts);

	/* Explicit flags MUST win */
	CHECK(opts.matmul_path == MatmulPath::Wmma);
	CHECK(opts.pd_min_prompt_tokens == 512u);
	CHECK_NEAR(opts.calibrated.hip_split_ratio, 0.0f, 1e-6); /* suppressed by --split-layer */

	/* Non-explicit flags take calibrated values (model overrides host) */
	CHECK(opts.force_staged == true);
	CHECK(opts.hybrid_draft.max_spec_concurrency == 6u);

	ModelConfig dense_cfg;
	dense_cfg.n_experts = 0u;
	CHECK(auto_prefill_chunk_ceiling(AutoChunkDevice::Metal, dense_cfg, opts.calibrated) ==
	      512u);
	CHECK(auto_prefill_chunk_ceiling(AutoChunkDevice::Metal, dense_cfg) ==
	      kDefaultPrefillChunk);

	/* Partial match (HIP unplugged): HIP overrides stay inactive, Metal remains active */
	match.hip_matches = false;
	EngineOptions opts2;
	CalibrationExplicitFlags no_explicit;
	const CalibratedEngineOverrides ov_partial =
		resolve_calibrated_overrides(prof, match, "mkey", no_explicit);
	apply_calibration_overrides_to_options(ov_partial, no_explicit, opts2);
	/* Calibrated Metal matmul_path stays scoped to opts2.calibrated so HIP/CPU backends stay Auto */
	CHECK(opts2.matmul_path == MatmulPath::Auto);
	CHECK(opts2.calibrated.has_matmul_path && opts2.calibrated.matmul_path == "mpp");
	CHECK(opts2.force_staged == false);
	CHECK_NEAR(opts2.calibrated.hip_split_ratio, 0.0f, 1e-6);
	CHECK(auto_prefill_chunk_ceiling(AutoChunkDevice::Hip, dense_cfg, opts2.calibrated) ==
	      512u);
}

void test_model_fit_calibrated_split_tiebreak()
{
	/* 40-layer 20 GiB dense model on 96 GiB Metal + 32 GiB HIP: both sides fit easily,
	 * so layer-split tie-breaker honors calibrated_hip_split_ratio instead of cramming first GPU. */
	ModelFootprint fp;
	fp.arch = ArchKind::Llama;
	fp.n_layers = 40u;
	fp.d_model = 4096u;
	fp.max_model_context = 8192u;
	fp.total_weight_bytes = 20ull << 30;
	fp.shared_trunk_bytes = 20ull << 30;
	fp.per_layer_bytes.assign(40u, 480ull << 20); /* 40 * 480 MiB = 19.2 GiB */
	fp.kv_bytes_per_token = 256ull * 1024ull;
	fp.runtime_overhead_bytes = 512ull << 20;

	HardwareProfile hw;
	hw.host_ram_bytes = 128ull << 30;
	hw.metal_working_set_bytes = 96ull << 30;
	hw.hip_available = true;
	hw.hip_vram_total_bytes = 32ull << 30;
	hw.hip_vram_free_bytes = 31ull << 30;

	FitRequest req;
	req.mode_explicit = true;
	req.explicit_mode = FitExecMode::LayerSplit;
	req.has_first_gpu = true;
	req.first_gpu = GpuChoice::Hip;
	req.has_second_gpu = true;
	req.second_gpu = GpuChoice::Metal;
	req.requested_context_len = 4096u;
	req.max_batch_size = 1u;

	/* Uncalibrated explicit LayerSplit: defaults to 35% HIP bandwidth share (0.35 * 40 = 14) */
	const FitPlan uncal = plan_model_fit(fp, hw, req);
	CHECK(uncal.fits);
	CHECK(uncal.split_layer == 14u);

	/* Calibrated hip_split_ratio = 0.40 -> prefers ~16 layers on HIP (0.40 * 40 = 16) */
	req.calibrated_hip_split_ratio = 0.40f;
	const FitPlan cal40 = plan_model_fit(fp, hw, req);
	CHECK(cal40.fits);
	CHECK(cal40.split_layer == 16u);

	/* Calibrated hip_split_ratio = 0.65 -> prefers ~26 layers on HIP (0.65 * 40 = 26) */
	req.calibrated_hip_split_ratio = 0.65f;
	const FitPlan cal65 = plan_model_fit(fp, hw, req);
	CHECK(cal65.fits);
	CHECK(cal65.split_layer == 26u);
}

void test_round1_hardening_and_edge_cases()
{
	/* 1. Pre-existing parent dir permissions are never mutated, and symlinks are rejected on load/save */
	const std::string dir = make_temp_dir();
	CHECK(::chmod(dir.c_str(), 0755) == 0);
	const std::string file = dir + "/calibration.json";
	const std::string link = dir + "/sym.json";

	CalibrationProfile p;
	p.host.apple_chip = "Apple M5 Max";
	p.host.host_ram_bytes = 64ull << 30;
	CHECK(save_calibration_profile(file, p) == 0);

	struct stat dir_st = {};
	CHECK(::stat(dir.c_str(), &dir_st) == 0);
	CHECK((dir_st.st_mode & 0777) == 0755); /* pre-existing dir mode untouched */

	CHECK(::symlink(file.c_str(), link.c_str()) == 0);
	CalibrationProfile tmp;
	CHECK(load_calibration_profile(link, tmp) == -ELOOP);
	CHECK(save_calibration_profile(link, p) == -ELOOP);

	/* 2. Huge (> FLT_MAX / > UINT32_MAX) and non-monotone JSON inputs clamp cleanly without UBSan overflow */
	const std::string huge = dir + "/huge.json";
	{
		std::ofstream ofs(huge);
		ofs << R"({
			"schema_version": 1,
			"host": {"apple_chip": "Apple M5 Max", "host_ram_bytes": 68719476736},
			"defaults": {
				"metal_prefill_chunk_dense": 999999999999,
				"hip_split_ratio": 1e100,
				"pd_min_prompt_tokens": 999999999999
			},
			"models": {
				"m1": {
					"device": "metal",
					"hold_costs_ms": [1e100, 5.0, 4.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0]
				}
			}
		})";
	}
	CalibrationProfile loaded_huge;
	CHECK(load_calibration_profile(huge, loaded_huge) == 0);
	CHECK(loaded_huge.defaults.metal_prefill_chunk_dense == kCalMaxMetalDenseChunk);
	CHECK_NEAR(loaded_huge.defaults.hip_split_ratio, kCalMaxSplitRatio, 1e-5);
	CHECK(loaded_huge.defaults.pd_min_prompt_tokens == kCalMaxPdPromptTokens);
	CHECK(loaded_huge.models.count("m1") == 1u);
	const auto &hc = loaded_huge.models.at("m1").hold_costs_ms;
	CHECK(std::isfinite(hc[0]) && hc[0] > 0.0f);
	for (uint32_t i = 1u; i < kCalHoldCostsLen; ++i)
		CHECK(hc[i] >= hc[i - 1u]);

	/* 3. --split-layer 0 and --expert-ratio 0 keep calibrated split active (0 = auto) */
	EngineOptions opts;
	cli::EngineCliState st;
	const char *argv[] = {"cinder-infer", "--split-layer", "0", "--expert-ratio", "0"};
	int argc = 5;
	for (int i = 1; i < argc; ++i)
		CHECK(cli::try_parse_engine_flag(argc, const_cast<char **>(argv), i, opts, st) ==
		      1);
	cli::finalize_engine_options(opts, st);
	CHECK(opts.explicit_flags.cli_parsed);
	CHECK(!opts.explicit_flags.split_layer_set);
	CHECK(!opts.explicit_flags.expert_ratio_set);

	/* 4. try_expert_split calibrated clamping never fails a constrained first_gpu that fits uncalibrated */
	ModelFootprint moe;
	moe.arch = ArchKind::Qwen35Moe;
	moe.is_moe = true;
	moe.n_layers = 32u;
	moe.d_model = 2048u;
	moe.n_experts = 64u;
	moe.max_model_context = 8192u;
	moe.shared_trunk_bytes = 8ull << 30;
	moe.routed_expert_bytes = 40ull << 30;
	moe.total_weight_bytes = 48ull << 30;
	moe.kv_bytes_per_token = 128ull * 1024ull;
	moe.runtime_overhead_bytes = 512ull << 20;

	HardwareProfile hw;
	hw.host_ram_bytes = 64ull << 30;
	hw.metal_working_set_bytes =
		36ull
		<< 30; /* 90% = 32.4 GiB: trunk+overhead+KV ~9 GiB, max ~23 GiB experts on Metal -> needs >= 43% offload to HIP */
	hw.hip_available = true;
	hw.hip_vram_total_bytes = 32ull << 30;
	hw.hip_vram_free_bytes = 31ull << 30;

	FitRequest mreq;
	mreq.mode_explicit = true;
	mreq.explicit_mode = FitExecMode::ExpertSplit;
	mreq.has_first_gpu = true;
	mreq.first_gpu = GpuChoice::Metal;
	mreq.has_second_gpu = true;
	mreq.second_gpu = GpuChoice::Hip;
	mreq.requested_context_len = 4096u;
	mreq.max_batch_size = 1u;

	const FitPlan uncal_moe = plan_model_fit(moe, hw, mreq);
	CHECK(uncal_moe.fits);
	mreq.calibrated_hip_split_ratio =
		0.25f; /* lower than needed 43% offload -> must still fit! */
	const FitPlan cal_moe = plan_model_fit(moe, hw, mreq);
	CHECK(cal_moe.fits);
	CHECK(cal_moe.resolved_context_len == uncal_moe.resolved_context_len);

	rm_rf_simple(huge);
	rm_rf_simple(link);
	rm_rf_simple(file);
	rm_rf_simple(dir);
}

void test_build_fit_calibration_hint()
{
	CalibrationProfile prof;
	prof.measurements.metal.mem_bw_gbps = 400.0;
	prof.measurements.metal.wmma_gflops = {{128u, 12000.0}, {512u, 15000.0}};
	prof.measurements.metal.mpp_gflops = {{512u, 22000.0}};
	prof.measurements.has_hip = true;
	prof.measurements.hip.vram_bw_gbps = 620.0;
	prof.measurements.hip.gemm_gflops = {{256u, 38000.0}, {1024u, 45000.0}};
	prof.measurements.tb5.measured = true;
	prof.measurements.tb5.zero_copy_supported = true;
	prof.measurements.tb5.zero_copy_rtt_us = 35.0;
	prof.measurements.tb5.staged_rtt_us = 110.0;
	prof.defaults.pd_min_prompt_tokens = 512u;
	CalibrationModelEntry me;
	me.pd_min_prompt_tokens = 256u;
	prof.models["model-a"] = me;

	CalibrationMatchResult both_ok{true, true, ""};
	const FitCalibrationHint h_host = build_fit_calibration_hint(prof, both_ok);
	CHECK(h_host.valid);
	CHECK(std::fabs(h_host.metal_peak_gflops - 22000.0) < 1e-6);
	CHECK(std::fabs(h_host.hip_peak_gflops - 45000.0) < 1e-6);
	CHECK(std::fabs(h_host.metal_mem_bw_gbps - 400.0) < 1e-6);
	CHECK(std::fabs(h_host.hip_vram_bw_gbps - 620.0) < 1e-6);
	CHECK(std::fabs(h_host.tb5_rtt_us - 35.0) < 1e-6);
	CHECK(h_host.pd_min_prompt_tokens == 512u);

	const FitCalibrationHint h_model = build_fit_calibration_hint(prof, both_ok, "model-a");
	CHECK(h_model.valid);
	CHECK(h_model.pd_min_prompt_tokens == 256u);

	/* resolve_calibrated_overrides embeds fit_hint consistently. */
	CalibrationExplicitFlags no_explicit;
	const CalibratedEngineOverrides ov =
		resolve_calibrated_overrides(prof, both_ok, "model-a", no_explicit);
	CHECK(ov.fit_hint.valid);
	CHECK(ov.fit_hint.pd_min_prompt_tokens == 256u);
	CHECK(std::fabs(ov.fit_hint.hip_peak_gflops - 45000.0) < 1e-6);

	prof.defaults.prefer_staged_tb5 = true;
	const FitCalibrationHint h_staged = build_fit_calibration_hint(prof, both_ok);
	CHECK(std::fabs(h_staged.tb5_rtt_us - 110.0) < 1e-6);

	CalibrationMatchResult hip_mismatch{true, false, "hip mismatch"};
	const FitCalibrationHint h_bad = build_fit_calibration_hint(prof, hip_mismatch);
	CHECK(!h_bad.valid);

	/* +Inf zero-copy RTT must fall back to finite staged RTT instead of propagating +Inf. */
	prof.defaults.prefer_staged_tb5 = false;
	prof.measurements.tb5.zero_copy_rtt_us = std::numeric_limits<double>::infinity();
	const FitCalibrationHint h_inf = build_fit_calibration_hint(prof, both_ok);
	CHECK(h_inf.valid);
	CHECK(std::isfinite(h_inf.tb5_rtt_us) && std::fabs(h_inf.tb5_rtt_us - 110.0) < 1e-6);

	/* pd_min_prompt_tokens clamps to [64, 4096]. */
	prof.defaults.pd_min_prompt_tokens = 12u;
	CHECK(build_fit_calibration_hint(prof, both_ok).pd_min_prompt_tokens == 64u);
	prof.defaults.pd_min_prompt_tokens = 16384u;
	CHECK(build_fit_calibration_hint(prof, both_ok).pd_min_prompt_tokens == 4096u);

	/* Missing HIP or missing GEMM measurements invalidate the calibration hint. */
	CalibrationProfile no_hip = prof;
	no_hip.measurements.has_hip = false;
	CHECK(!build_fit_calibration_hint(no_hip, both_ok).valid);

	CalibrationProfile zero_gemm = prof;
	zero_gemm.measurements.hip.gemm_gflops.clear();
	CHECK(!build_fit_calibration_hint(zero_gemm, both_ok).valid);
}

} /* namespace */

int main()
{
	test_json_roundtrip_and_atomic_save();
	test_corrupt_and_future_schema_rejected();
	test_hardware_fingerprint_partial_match();
	test_derive_host_calibration_profiles();
	test_derive_model_calibration_hold_costs_and_concurrency();
	test_cli_flags_precedence_and_scheduler_integration();
	test_model_fit_calibrated_split_tiebreak();
	test_round1_hardening_and_edge_cases();
	test_build_fit_calibration_hint();

	if (g_failures != 0) {
		std::fprintf(stderr, "test_engine_calibration: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_calibration: ALL PASS\n");
	return 0;
}
