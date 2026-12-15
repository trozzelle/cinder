/*
 * Cinder: tests/test_cinder_calibrate.cpp
 *
 * Offline unit tests for `cinder calibrate` CLI (`cinder_calibrate.{h,cpp}`),
 * `cinder serve --router` calibration flag parsing/forwarding, and child argv
 * generation.
 */

#include "calibration.h"
#include "cli/cinder_calibrate.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_router.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace cinder::cli;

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

std::string make_temp_dir()
{
	char tmpl[] = "/tmp/cinder_cal_cli_XXXXXX";
	char *d = ::mkdtemp(tmpl);
	assert(d != nullptr);
	return std::string(d);
}

bool file_exists(const std::string &p)
{
	struct stat st{};
	return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string make_host_probe_json(const CalibrationHostFingerprint &live,
                                 bool include_hip,
                                 bool include_model,
                                 const std::string &model_key = "",
                                 const std::string &display_name = "")
{
	JsonValue root = JsonValue::make_object();
	root["has_host"]  = true;
	root["has_model"] = include_model;

	JsonValue host = JsonValue::make_object();
	host["apple_chip"]      = live.apple_chip.empty() ? "Apple M5 Max" : live.apple_chip;
	host["metal_device"]    = live.apple_chip.empty() ? "Apple M5 Max" : live.apple_chip;
	host["host_ram_bytes"]  = static_cast<int64_t>(live.host_ram_bytes ? live.host_ram_bytes : (128ull << 30));
	host["metal_ws_bytes"]  = static_cast<int64_t>(96ull << 30);
	host["supports_metal4"] = true;
	host["macos_version"]   = live.macos_version.empty() ? "26.0" : live.macos_version;

	JsonValue hip_h = JsonValue::make_object();
	hip_h["present"]          = include_hip;
	hip_h["device_name"]      = include_hip ? "AMD Radeon AI PRO R9700" : "";
	hip_h["vram_total_bytes"] = static_cast<int64_t>(include_hip ? (32ull << 30) : 0ull);
	hip_h["dart_pool_bytes"]  = static_cast<int64_t>(include_hip ? (2047ull << 20) : 0ull);
	hip_h["macrdna_version"]  = include_hip ? "0.2.0" : "";
	host["hip"]               = std::move(hip_h);
	root["host"]              = std::move(host);

	JsonValue meas = JsonValue::make_object();
	JsonValue m_metal = JsonValue::make_object();
	m_metal["mem_bw_gbps"] = 510.0;
	JsonValue wmma = JsonValue::make_array();
	{
		JsonValue p1 = JsonValue::make_object(); p1["m"] = 128u; p1["gflops"] = 18000.0; wmma.push_back(std::move(p1));
		JsonValue p2 = JsonValue::make_object(); p2["m"] = 512u; p2["gflops"] = 22000.0; wmma.push_back(std::move(p2));
	}
	JsonValue mpp = JsonValue::make_array();
	{
		JsonValue p1 = JsonValue::make_object(); p1["m"] = 128u; p1["gflops"] = 30000.0; mpp.push_back(std::move(p1));
		JsonValue p2 = JsonValue::make_object(); p2["m"] = 512u; p2["gflops"] = 36000.0; mpp.push_back(std::move(p2));
	}
	m_metal["wmma_gflops"] = std::move(wmma);
	m_metal["mpp_gflops"]  = std::move(mpp);
	meas["metal"]          = std::move(m_metal);

	if (include_hip) {
		JsonValue m_hip = JsonValue::make_object();
		m_hip["vram_bw_gbps"] = 620.0;
		JsonValue hg = JsonValue::make_array();
		{
			JsonValue p1 = JsonValue::make_object(); p1["m"] = 128u; p1["gflops"] = 45000.0; hg.push_back(std::move(p1));
			JsonValue p2 = JsonValue::make_object(); p2["m"] = 512u; p2["gflops"] = 68000.0; hg.push_back(std::move(p2));
		}
		m_hip["gemm_gflops"] = std::move(hg);
		meas["hip"]          = std::move(m_hip);

		JsonValue tb5 = JsonValue::make_object();
		tb5["zero_copy_supported"] = true;
		tb5["zero_copy_h2d_gbps"]  = 5.8;
		tb5["zero_copy_d2h_gbps"]  = 5.2;
		tb5["zero_copy_rtt_us"]    = 62.0;
		tb5["staged_h2d_gbps"]     = 4.8;
		tb5["staged_d2h_gbps"]     = 4.4;
		tb5["staged_rtt_us"]       = 95.0;
		meas["tb5"]                = std::move(tb5);
	}
	root["measurements"] = std::move(meas);

	if (include_model) {
		JsonValue mj = JsonValue::make_object();
		mj["model_key"]          = model_key;
		mj["display_name"]       = display_name;
		mj["device"]             = "metal";
		mj["kv_bytes_per_token"] = static_cast<int64_t>(65536);
		mj["metal_wmma_tps"]     = 1100.0;
		mj["metal_mpp_tps"]      = 1550.0;
		JsonValue cs = JsonValue::make_array();
		{
			JsonValue c1 = JsonValue::make_object(); c1["chunk_size"] = 128u; c1["prefill_tps"] = 1100.0; cs.push_back(std::move(c1));
			JsonValue c2 = JsonValue::make_object(); c2["chunk_size"] = 256u; c2["prefill_tps"] = 1520.0; cs.push_back(std::move(c2));
			JsonValue c3 = JsonValue::make_object(); c3["chunk_size"] = 512u; c3["prefill_tps"] = 1550.0; cs.push_back(std::move(c3));
		}
		mj["metal_chunk_samples"] = std::move(cs);
		mj["hip_chunk_samples"]   = JsonValue::make_array();
		JsonValue hs = JsonValue::make_array();
		{
			JsonValue h1 = JsonValue::make_object(); h1["m_rows"] = 1u;  h1["median_ms"] = 4.0; hs.push_back(std::move(h1));
			JsonValue h2 = JsonValue::make_object(); h2["m_rows"] = 4u;  h2["median_ms"] = 6.0; hs.push_back(std::move(h2));
			JsonValue h3 = JsonValue::make_object(); h3["m_rows"] = 8u;  h3["median_ms"] = 8.0; hs.push_back(std::move(h3));
			JsonValue h4 = JsonValue::make_object(); h4["m_rows"] = 16u; h4["median_ms"] = 14.0; hs.push_back(std::move(h4));
		}
		mj["hold_samples"] = std::move(hs);
		mj["pd_samples"]   = JsonValue::make_array();
		root["model"]      = std::move(mj);
	}
	return json_stringify(root);
}

void test_host_dry_run_save_merge_show_and_reset()
{
	const std::string dir      = make_temp_dir();
	const std::string cal_file = dir + "/calibration.json";
	const std::string dummy_m  = dir + "/qwen3-4b.gguf";
	{
		std::ofstream ofs(dummy_m);
		ofs << "stub";
	}

	InstallPaths paths;
	paths.libexec_dir = "/tmp";
	const CalibrationHostFingerprint live = detect_local_host_fingerprint(false, "", 0u, 0u);

	int probe_calls = 0;
	std::vector<std::string> last_argv;

	auto host_runner = [&](const std::vector<std::string> &argv,
	                       std::string &stdout_out,
	                       std::string &stderr_out) -> int {
		++probe_calls;
		last_argv  = argv;
		stderr_out = "";
		stdout_out = make_host_probe_json(live, /*include_hip=*/true, /*include_model=*/false);
		return 0;
	};
	auto hip_attached = [](std::string &name, uint64_t &vram) -> bool {
		name = "AMD Radeon AI PRO R9700";
		vram = 32ull << 30;
		return true;
	};
	auto hip_unplugged = [](std::string &name, uint64_t &vram) -> bool {
		name.clear();
		vram = 0u;
		return false;
	};

	/* 1. --help returns 0 without invoking probe */
	CHECK(run_calibrate_command(paths, {"--help"}, host_runner, hip_attached) == 0);
	CHECK(probe_calls == 0);

	/* 2. show on missing file returns 1 */
	CHECK(run_calibrate_command(paths, {"show", "--calibration", cal_file}, host_runner, hip_attached) == 1);

	/* 3. --dry-run does not create file */
	CHECK(run_calibrate_command(paths, {"--device", "auto", "--quick", "--dry-run", "--output", cal_file},
	                            host_runner, hip_attached) == 0);
	CHECK(probe_calls == 1);
	CHECK(!file_exists(cal_file));

	/* 4. Host-only save creates 0600 calibration.json */
	CHECK(run_calibrate_command(paths, {"--device", "auto", "--output", cal_file, "--json"},
	                            host_runner, hip_attached) == 0);
	CHECK(file_exists(cal_file));
	CalibrationProfile saved;
	CHECK(load_calibration_profile(cal_file, saved) == 0);
	CHECK(saved.defaults.metal_matmul_path == "mpp");
	CHECK(saved.defaults.hip_split_ratio >= 0.45f && saved.defaults.hip_split_ratio <= 0.55f);

	/* 5. show reports ACTIVE (with HIP) and PARTIAL (without HIP) cleanly */
	CHECK(run_calibrate_command(paths, {"show", "--calibration", cal_file, "--json"},
	                            host_runner, hip_attached) == 0);
	CHECK(run_calibrate_command(paths, {"show", "--calibration", cal_file},
	                            host_runner, hip_unplugged) == 0);

	/* 6. Model-targeted calibration skips host probe because existing host matches! */
	bool saw_skip_host = false;
	auto model_runner = [&](const std::vector<std::string> &argv,
	                        std::string &stdout_out,
	                        std::string &stderr_out) -> int {
		++probe_calls;
		saw_skip_host = std::find(argv.begin(), argv.end(), "--skip-host-probe") != argv.end();
		stderr_out    = "";
		JsonValue root;
		if (json_parse(make_host_probe_json(live, true, true,
		                                    "qwen3|ggml_block|32|2560|2500000000|qwen3-4b.gguf",
		                                    "qwen3-4b.gguf"),
		               root) != 0) {
			return -EINVAL;
		}
		if (saw_skip_host)
			root["has_host"] = false;
		stdout_out = json_stringify(root);
		return 0;
	};
	CHECK(run_calibrate_command(paths, {dummy_m, "--output", cal_file, "--quick", "--no-pull"},
	                            model_runner, hip_attached) == 0);
	CHECK(saw_skip_host);
	CHECK(load_calibration_profile(cal_file, saved) == 0);
	CHECK(saved.models.size() == 1u);
	CHECK(saved.defaults.metal_matmul_path == "mpp"); /* host defaults preserved */

	/* 7. Re-running host-only on SAME hardware preserves models map */
	CHECK(run_calibrate_command(paths, {"--output", cal_file}, host_runner, hip_attached) == 0);
	CHECK(load_calibration_profile(cal_file, saved) == 0);
	CHECK(saved.models.size() == 1u);

	/* 8. Reset single model removes only that model, keeps host profile */
	CHECK(run_calibrate_command(paths, {"reset", "--model", "qwen3-4b.gguf", "--calibration", cal_file},
	                            host_runner, hip_attached) == 0);
	CHECK(load_calibration_profile(cal_file, saved) == 0);
	CHECK(saved.models.empty());

	/* 9. Full reset removes file and is idempotent */
	CHECK(run_calibrate_command(paths, {"reset", "--calibration", cal_file}, host_runner, hip_attached) == 0);
	CHECK(!file_exists(cal_file));
	CHECK(run_calibrate_command(paths, {"reset", "--calibration", cal_file}, host_runner, hip_attached) == 0);

	/* 10. Invalid arguments return 2 */
	CHECK(run_calibrate_command(paths, {"--device", "bogus"}, host_runner, hip_attached) == 2);
	CHECK(run_calibrate_command(paths, {"--unknown-flag"}, host_runner, hip_attached) == 2);

	(void)::unlink(dummy_m.c_str());
	(void)::rmdir(dir.c_str());
}

void test_router_calibration_flags_and_child_forwarding()
{
	RouterCliOverrides ov;
	std::string err;
	CHECK(parse_router_cli_args({"--router", "--calibration", "/tmp/my-cal.json"}, ov, err) == 0);
	CHECK(ov.calibration_path.has_value() && *ov.calibration_path == "/tmp/my-cal.json");
	CHECK(!ov.no_calibration);

	RouterCliOverrides ov2;
	CHECK(parse_router_cli_args({"--router", "--no-calibration"}, ov2, err) == 0);
	CHECK(ov2.no_calibration);
	CHECK(!ov2.calibration_path.has_value());

	RouterModelConfig m;
	m.id         = "m1";
	m.model_path = "/tmp/m1.gguf";
	FitPlan plan;
	plan.fits                 = true;
	plan.chosen_mode          = FitExecMode::SingleMetal;
	plan.resolved_context_len = 4096u;

	const auto args_cal = build_child_serve_args(m, plan, "/tmp/m1.port", "/tmp/my-cal.json", false);
	bool found_cal = false;
	for (size_t i = 0u; i + 1u < args_cal.size(); ++i) {
		if (args_cal[i] == "--calibration" && args_cal[i + 1u] == "/tmp/my-cal.json")
			found_cal = true;
	}
	CHECK(found_cal);

	const auto args_nocal = build_child_serve_args(m, plan, "/tmp/m1.port", "/tmp/my-cal.json", true);
	CHECK(std::find(args_nocal.begin(), args_nocal.end(), "--no-calibration") != args_nocal.end());
	CHECK(std::find(args_nocal.begin(), args_nocal.end(), "--calibration") == args_nocal.end());
}

} /* namespace */

int main()
{
	test_host_dry_run_save_merge_show_and_reset();
	test_router_calibration_flags_and_child_forwarding();

	if (g_failures != 0) {
		std::fprintf(stderr, "test_cinder_calibrate: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_cinder_calibrate: ALL PASS\n");
	return 0;
}
