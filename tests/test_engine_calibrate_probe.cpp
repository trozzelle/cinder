/*
 * Cinder: tests/test_engine_calibrate_probe.cpp
 *
 * Offline unit tests for engine/calibrate_probe.{h,cpp} and DualGpuEngine's
 * benchmark_prefill_chunk / benchmark_verify_window methods.
 */

#include "calibrate_probe.h"
#include "mini_gguf.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <string>
#include <unistd.h>

using namespace cinder;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			++g_failures;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

void test_device_target_parsing()
{
	CalibrateDeviceTarget d{};
	CHECK(parse_calibrate_device_target("auto", d) && d == CalibrateDeviceTarget::Auto);
	CHECK(parse_calibrate_device_target("metal", d) && d == CalibrateDeviceTarget::Metal);
	CHECK(parse_calibrate_device_target("hip", d) && d == CalibrateDeviceTarget::Hip);
	CHECK(parse_calibrate_device_target("r9700", d) && d == CalibrateDeviceTarget::Hip);
	CHECK(parse_calibrate_device_target("both", d) && d == CalibrateDeviceTarget::Both);
	CHECK(parse_calibrate_device_target("all", d) && d == CalibrateDeviceTarget::Both);
	CHECK(!parse_calibrate_device_target("cuda", d));
	CHECK(!parse_calibrate_device_target("", d));
}

void test_probe_json_roundtrip()
{
	CalibrateProbeOutput orig;
	orig.has_host                    = true;
	orig.host.apple_chip             = "Apple M5 Max";
	orig.host.metal_device           = "Apple M5 Max";
	orig.host.host_ram_bytes         = 128ull << 30;
	orig.host.metal_ws_bytes         = 96ull << 30;
	orig.host.metal_probed           = true;
	orig.host.supports_metal4        = true;
	orig.host.hip_present            = true;
	orig.host.hip_device_name        = "AMD Radeon AI PRO R9700";
	orig.host.hip_vram_total_bytes   = 32ull << 30;
	orig.measurements.metal.mem_bw_gbps = 515.0;
	orig.measurements.metal.wmma_gflops = {{128u, 18000.0}, {512u, 22000.0}};
	orig.measurements.metal.mpp_gflops  = {{128u, 30000.0}, {512u, 36000.0}};
	orig.measurements.has_hip           = true;
	orig.measurements.hip.vram_bw_gbps  = 618.0;
	orig.measurements.hip.gemm_gflops   = {{128u, 45000.0}, {512u, 67000.0}};
	orig.measurements.tb5.measured            = true;
	orig.measurements.tb5.zero_copy_supported = true;
	orig.measurements.tb5.zero_copy_h2d_gbps  = 5.7;
	orig.measurements.tb5.zero_copy_d2h_gbps  = 5.1;
	orig.measurements.tb5.zero_copy_rtt_us    = 61.0;

	orig.has_model                = true;
	orig.model.model_key          = "qwen35moe|ggml_block|2|32|12345|tiny.gguf";
	orig.model.display_name       = "tiny.gguf";
	orig.model.device             = "metal";
	orig.model.kv_bytes_per_token = 4096u;
	orig.model.metal_chunk_samples = {{128u, 1200.0}, {256u, 1500.0}};
	orig.model.metal_wmma_tps     = 1100.0;
	orig.model.metal_mpp_tps      = 1500.0;
	orig.model.hold_samples       = {{1u, 3.0}, {4u, 4.5}, {8u, 6.5}, {16u, 11.0}};
	orig.model.pd_samples         = {{128u, 10.0, 12.0}, {256u, 20.0, 16.0}};

	const JsonValue j = calibrate_probe_output_to_json(orig);
	CalibrateProbeOutput parsed;
	std::string err;
	CHECK(calibrate_probe_output_from_json(j, parsed, &err) == 0);
	CHECK(parsed.has_host && parsed.has_model);
	CHECK(parsed.host.apple_chip == "Apple M5 Max");
	CHECK(parsed.host.hip_present);
	CHECK(parsed.measurements.has_hip);
	CHECK(parsed.measurements.tb5.measured);
	CHECK(parsed.model.model_key == orig.model.model_key);
	CHECK(parsed.model.metal_chunk_samples.size() == 2u);
	CHECK(parsed.model.hold_samples.size() == 4u);
	CHECK(parsed.model.pd_samples.size() == 2u);
}

void test_cpu_synthetic_model_probe_and_solver()
{
	const std::string gguf_path = test_synth::write_cycle_model(77u, 8u, false, "cal_probe");

	CalibrateProbeOptions popts;
	popts.skip_host               = true;
	popts.mode_explicit           = true;
	popts.quick                   = true;
	popts.engine_opts.model_path  = gguf_path;
	popts.engine_opts.auto_mode   = false;
	popts.engine_opts.mode        = ExecMode::SingleCpu;
	popts.engine_opts.context_len = 64u;

	CalibrateProbeOutput pout;
	std::string err;
	const int rc = run_calibrate_probe(popts, pout, &err);
	(void)::unlink(gguf_path.c_str());

	if (rc != 0)
		std::fprintf(stderr, "model probe err: %s\n", err.c_str());
	CHECK(rc == 0);
	CHECK(!pout.has_host);
	CHECK(pout.has_model);
	CHECK(pout.model.device == "cpu");
	CHECK(!pout.model.model_key.empty());
	CHECK(!pout.model.metal_chunk_samples.empty());
	CHECK(pout.model.hold_samples.size() >= 3u);

	const CalibrationModelEntry me = derive_model_calibration(pout.model, nullptr);
	CHECK(me.hold_costs_ms[0] > 0.0f);
	for (uint32_t i = 1u; i < kCalHoldCostsLen; ++i)
		CHECK(me.hold_costs_ms[i] >= me.hold_costs_ms[i - 1u]);
	CHECK(me.max_spec_concurrency >= kCalMinSpecConcurrency &&
	      me.max_spec_concurrency <= kCalMaxSpecConcurrency);
}

void test_hip_probe_missing_lib_returns_enodev()
{
	CalibrationHostFingerprint host;
	CalibrationHipMeasurements hip_m;
	CalibrationTb5Measurements tb5_m;
	std::string err;
	const int rc = run_hip_and_tb5_host_probe("/nonexistent/libamdhip64.dylib",
	                                          "/nonexistent/r9700_ops.hsaco",
	                                          /*quick=*/true, /*probe_tb5=*/false,
	                                          host, hip_m, tb5_m, &err);
	CHECK(rc == -ENODEV);
	CHECK(!host.hip_present);
	CHECK(!err.empty());
}

void test_round1_validation_and_benchmark_edges()
{
	/* 1. --skip-host-probe without --model returns -EINVAL */
	{
		CalibrateProbeOptions popts;
		popts.skip_host = true;
		CalibrateProbeOutput pout;
		std::string err;
		CHECK(run_calibrate_probe(popts, pout, &err) == -EINVAL);
		CHECK(!err.empty());
	}

	/* 2. --calibrate-device both with missing HIP library fails with -ENODEV even with skip_host */
	{
		const std::string gguf_path = test_synth::write_cycle_model(79u, 8u, false, "cal_both");
		CalibrateProbeOptions popts;
		popts.skip_host                = true;
		popts.mode_explicit            = false;
		popts.device                   = CalibrateDeviceTarget::Both;
		popts.engine_opts.model_path   = gguf_path;
		popts.engine_opts.hip_lib_path = "/nonexistent/libamdhip64.dylib";
		CalibrateProbeOutput pout;
		std::string err;
		const int rc = run_calibrate_probe(popts, pout, &err);
		(void)::unlink(gguf_path.c_str());
		CHECK(rc == -ENODEV);
	}

	/* 3. DualGpuEngine benchmark validation and MatmulPath RAII restore on -ENOTSUP */
	{
		const std::string gguf_path = test_synth::write_cycle_model(81u, 8u, false, "cal_bench");
		EngineOptions eopts;
		eopts.model_path             = gguf_path;
		eopts.mode                   = ExecMode::SingleCpu;
		eopts.context_len            = 64u;
		eopts.prefill_chunk          = 16u;
		eopts.prefill_chunk_explicit = true;
		eopts.no_calibration         = true;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(eopts, &err) == 0);
		double ms = 0.0;
		/* Invalid params */
		CHECK(eng.benchmark_prefill_chunk({}, 16u, MatmulPath::Auto, 0u, 1u, ms, &err) == -EINVAL);
		CHECK(eng.benchmark_prefill_chunk({1, 2}, 32u, MatmulPath::Auto, 0u, 1u, ms, &err) == -EINVAL);
		CHECK(eng.benchmark_verify_window({1, 2}, 0u, 0u, 1u, ms, &err) == -EINVAL);
		/* Unsupported MatmulPath::Mpp on CPU returns -ENOTSUP and restores Auto so subsequent call succeeds */
		CHECK(eng.benchmark_prefill_chunk({1, 2, 3, 4}, 4u, MatmulPath::Mpp, 0u, 1u, ms, &err) == -ENOTSUP);
		CHECK(eng.benchmark_prefill_chunk({1, 2, 3, 4}, 4u, MatmulPath::Auto, 0u, 1u, ms, &err) == 0);
		CHECK(ms > 0.0);
		eng.shutdown();
		(void)::unlink(gguf_path.c_str());
	}
}

} /* namespace */

int main()
{
	test_device_target_parsing();
	test_probe_json_roundtrip();
	test_cpu_synthetic_model_probe_and_solver();
	test_hip_probe_missing_lib_returns_enodev();
	test_round1_validation_and_benchmark_edges();

	if (g_failures != 0) {
		std::fprintf(stderr, "test_engine_calibrate_probe: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_calibrate_probe: ALL PASS\n");
	return 0;
}
