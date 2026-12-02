/*
 * Cinder CLI unit tests: tests/test_cinder_cli.cpp
 *
 * Offline, zero-GPU verification of prefix resolution, install.json manifest
 * persistence, safe relative path validation, mode-aware fail-fast cinderd
 * checks, cinder doctor diagnostics, and cinder hipcc argument rewriting.
 */

#include "cli/cinder_daemon_check.h"
#include "cli/cinder_doctor.h"
#include "cli/cinder_hipcc.h"
#include "cli/cinder_paths.h"
#include "json.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace cinder::cli;

namespace {

std::string make_temp_dir(const char *tag)
{
	std::string tmpl = std::string("/tmp/cinder_cli_test_") + tag + "_XXXXXX";
	std::vector<char> buf(tmpl.begin(), tmpl.end());
	buf.push_back('\0');
	char *res = ::mkdtemp(buf.data());
	assert(res != nullptr);
	return std::string(res);
}

void rm_rf(const std::string &path)
{
	if (path.empty() || path == "/" || path.rfind("/tmp/cinder_cli_test_", 0u) != 0u)
		return;
	std::string cmd = "rm -rf '" + path + "'";
	int rc = std::system(cmd.c_str());
	(void)rc;
}

void touch_file(const std::string &path, const std::string &content = "")
{
	std::ofstream ofs(path, std::ios::out | std::ios::trunc);
	assert(ofs.is_open());
	ofs << content;
}

void test_prefix_resolution_and_manifest()
{
	const std::string tmp = make_temp_dir("prefix");
	assert(::mkdir((tmp + "/bin").c_str(), 0755) == 0);
	assert(::mkdir((tmp + "/libexec").c_str(), 0755) == 0);
	assert(::mkdir((tmp + "/libexec/cinder").c_str(), 0755) == 0);
	assert(::mkdir((tmp + "/lib").c_str(), 0755) == 0);
	assert(::mkdir((tmp + "/share").c_str(), 0755) == 0);
	assert(::mkdir((tmp + "/share/cinder").c_str(), 0755) == 0);

	/* 1. Installed prefix layout */
	InstallPaths inst = resolve_install_paths_from_exe(tmp + "/bin/cinder");
	assert(inst.mode == LayoutMode::Installed);
	assert(inst.root == tmp);
	assert(inst.libexec_dir == tmp + "/libexec/cinder");
	assert(inst.lib_dir == tmp + "/lib");
	assert(inst.share_dir == tmp + "/share/cinder");
	assert(inst.vulkan_icd == tmp + "/share/vulkan/icd.d/radeon_icd.json");
	assert(inst.rocm_sysroot == tmp + "/share/cinder/rocm-sysroot/opt/rocm-7.0.0");

	touch_file(tmp + "/share/cinder/VERSION", "0.2.0\n");
	assert(read_cinder_version(inst) == "0.2.0");

	/* 2. In-tree build layout */
	InstallPaths tree = resolve_install_paths_from_exe("/opt/repo/cinder/build/cinder");
	assert(tree.mode == LayoutMode::InTree);
	assert(tree.root == "/opt/repo/cinder");
	assert(tree.bin_dir == "/opt/repo/cinder/build");
	assert(tree.libexec_dir == "/opt/repo/cinder/build");

	/* 3. Manifest save/load round-trip */
	InstallManifest m;
	m.version      = "0.2.0";
	m.installed_at = "2026-12-01T00:00:00Z";
	m.source_root  = "/opt/repo/cinder";
	m.runtimes.push_back(RuntimeRecord{"core", "0.2.0", {"bin/cinder", "libexec/cinder/cinderd"}});
	m.runtimes.push_back(RuntimeRecord{"radv", "26.2.4", {"lib/libvulkan_radeon.dylib", "share/vulkan/icd.d/radeon_icd.json"}});

	std::string err;
	assert(save_install_manifest(inst.manifest_path, m, &err) == 0);

	InstallManifest loaded;
	assert(load_install_manifest(inst.manifest_path, loaded, &err) == 0);
	assert(loaded.version == "0.2.0");
	assert(loaded.source_root == "/opt/repo/cinder");
	assert(loaded.runtimes.size() == 2u);
	assert(loaded.runtimes[0].name == "core");
	assert(loaded.runtimes[1].name == "radv");
	assert(loaded.runtimes[1].files.size() == 2u);

	/* 4. Safe relative path guard */
	assert(is_safe_relative_path("lib/libvulkan_radeon.dylib"));
	assert(is_safe_relative_path("share/vulkan/icd.d/radeon_icd.json"));
	assert(!is_safe_relative_path(""));
	assert(!is_safe_relative_path("/etc/passwd"));
	assert(!is_safe_relative_path("../escape"));
	assert(!is_safe_relative_path("lib/../etc/passwd"));
	assert(!is_safe_relative_path("./lib/foo"));
	assert(!is_safe_relative_path("lib\\foo"));

	rm_rf(tmp);
	std::printf("  [PASS] prefix resolution, manifest round-trip & path safety\n");
}

void test_daemon_check_modes()
{
	/* Default mode is single-metal -> no HIP required */
	assert(!engine_args_require_hip({"--model", "m.gguf"}));
	assert(!engine_args_require_hip({"--mode", "single-metal", "--model", "m.gguf"}));
	assert(!engine_args_require_hip({"--mode=metal"}));
	assert(!engine_args_require_hip({"--mode", "single-cpu"}));
	assert(!engine_args_require_hip({"--mode=cpu"}));

	/* Single-HIP requires daemon */
	assert(engine_args_require_hip({"--mode", "single-hip"}));
	assert(engine_args_require_hip({"--mode=hip"}));

	/* 2-device default modes include HIP */
	assert(engine_args_require_hip({"--mode", "layer-split"}));
	assert(engine_args_require_hip({"--mode", "expert-split"}));
	assert(engine_args_require_hip({"--mode", "prefill-decode"}));
	assert(engine_args_require_hip({"--mode", "speculative"}));

	/* Explicit CPU+Metal overrides -> no HIP required */
	assert(!engine_args_require_hip({"--mode", "layer-split", "--first-gpu", "metal", "--second-gpu", "cpu"}));
	assert(!engine_args_require_hip({"--mode", "expert-split", "--first-gpu", "metal", "--second-gpu", "cpu"}));
	assert(!engine_args_require_hip({"--mode", "prefill-decode", "--prefill-gpu", "metal", "--decode-gpu", "cpu"}));
	assert(!engine_args_require_hip({"--mode", "speculative", "--draft-gpu", "metal", "--target-gpu", "cpu"}));

	/* r9700 alias triggers HIP */
	assert(engine_args_require_hip({"--mode", "speculative", "--draft-gpu", "r9700", "--target-gpu", "metal"}));

	/* Fail-fast error message contains actionable commands */
	std::string msg = format_daemon_unavailable_error("/tmp/cinderd.sock", -ENOENT);
	assert(msg.find("cinder daemon") != std::string::npos);
	assert(msg.find("cinder service install") != std::string::npos);
	assert(msg.find("/tmp/cinderd.sock") != std::string::npos);

	/* Probing nonexistent socket returns negative errno cleanly */
	assert(probe_cinderd("/tmp/cinder_nonexistent_test_socket_99999.sock", nullptr, 200) < 0);

	std::printf("  [PASS] mode-aware fail-fast cinderd checks\n");
}

void test_doctor_all_pass_and_failures()
{
	InstallPaths paths;
	paths.mode        = LayoutMode::Installed;
	paths.root        = "/opt/cinder";
	paths.bin_dir     = "/opt/cinder/bin";
	paths.libexec_dir = "/opt/cinder/libexec/cinder";
	paths.lib_dir     = "/opt/cinder/lib";
	paths.share_dir   = "/opt/cinder/share/cinder";

	/* Case 1: everything healthy */
	DoctorProbes ok_probes;
	ok_probes.is_arm64    = []() { return true; };
	ok_probes.file_exists = [](const std::string &) { return true; };
	ok_probes.run_cmd     = [](const std::vector<std::string> &argv, std::string &out) {
		if (argv[0] == "/usr/bin/csrutil") {
			out = "System Integrity Protection status: enabled.\n";
			return 0;
		}
		if (argv[0] == "/usr/bin/codesign") {
			out = "TeamIdentifier=9YG3G8543N\n";
			return 0;
		}
		if (argv[0] == "/usr/bin/systemextensionsctl") {
			out = "9YG3G8543N org.tinygrad.tinygpu.driver2 (1.0/1) [activated enabled]\n";
			return 0;
		}
		if (argv[0] == "/usr/sbin/ioreg") {
			out = "\"compatible\" = <\"pci1002,7551\">\n";
			return 0;
		}
		return 1;
	};
	ok_probes.query_daemon = [](const std::string &, struct cinder_telemetry_resp *resp) {
		if (resp) {
			std::memset(resp, 0, sizeof(*resp));
			std::snprintf(resp->product_name, sizeof(resp->product_name), "Radeon AI PRO R9700");
			resp->sensor_valid_mask = CINDER_SENSOR_TEMP_VALID | CINDER_SENSOR_MEM_VALID;
			resp->gpu_temp_mc       = 42500;
			resp->vram_used_bytes   = 512ull * 1024ull * 1024ull;
			resp->vram_total_bytes  = 32768ull * 1024ull * 1024ull;
			resp->dart_pool_bytes   = 512ull * 1024ull * 1024ull;
			resp->dart_used_bytes   = 16ull * 1024ull * 1024ull;
			resp->active_clients    = 1;
		}
		return 0;
	};

	auto checks = run_doctor_checks(paths, "/tmp/cinderd.sock", ok_probes);
	assert(checks.size() == 5u);
	for (const auto &c : checks)
		assert(c.status == CheckStatus::Pass);

	std::string json_str = format_doctor_json(checks);
	cinder::JsonValue parsed;
	assert(cinder::json_parse(json_str, parsed) == 0);
	assert(parsed.find("ok") != nullptr && parsed.find("ok")->as_bool() == true);
	assert(parsed.find("checks") != nullptr && parsed.find("checks")->as_array().size() == 5u);

	/* Case 2: missing TinyGPU, ANX7415 boot-latch detected, cinderd down, missing HIP */
	DoctorProbes warn_probes;
	warn_probes.is_arm64    = []() { return true; };
	warn_probes.file_exists = [](const std::string &p) {
		if (p.find("TinyGPU") != std::string::npos)
			return false;
		if (p.find("libamdhip64") != std::string::npos || p.find("r9700_ops.hsaco") != std::string::npos)
			return false;
		return true;
	};
	warn_probes.run_cmd = [](const std::vector<std::string> &argv, std::string &out) {
		if (argv[0] == "/usr/bin/csrutil") {
			out = "System Integrity Protection status: enabled.\n";
			return 0;
		}
		if (argv[0] == "/usr/sbin/ioreg" && argv.size() >= 3u && argv[2] == "IOUSB") {
			out = "idVendor = 0x1f29, idProduct = 0x7406\n";
			return 0;
		}
		out.clear();
		return 0;
	};
	warn_probes.query_daemon = [](const std::string &, struct cinder_telemetry_resp *) {
		return -ENOENT;
	};

	auto bad = run_doctor_checks(paths, "/tmp/cinderd.sock", warn_probes);
	assert(bad[1].name == "tinygpu_app" && bad[1].status == CheckStatus::Fail);
	assert(bad[2].name == "egpu_hardware" && bad[2].status == CheckStatus::Warn);
	assert(bad[2].detail.find("ANX7415") != std::string::npos);
	assert(bad[3].name == "cinderd" && bad[3].status == CheckStatus::Warn);
	assert(bad[4].name == "prefix" && bad[4].status == CheckStatus::Warn);

	std::string bad_json = format_doctor_json(bad);
	cinder::JsonValue parsed_bad;
	assert(cinder::json_parse(bad_json, parsed_bad) == 0);
	assert(parsed_bad.find("ok")->as_bool() == false);

	/* Case 3: another dext is activated enabled while TinyGPU dext is pending approval (no false positive) */
	DoctorProbes multiline_probes = ok_probes;
	multiline_probes.run_cmd = [](const std::vector<std::string> &argv, std::string &out) {
		if (argv[0] == "/usr/bin/csrutil") {
			out = "System Integrity Protection status: enabled.\n";
			return 0;
		}
		if (argv[0] == "/usr/bin/codesign") {
			out = "TeamIdentifier=9YG3G8543N\n";
			return 0;
		}
		if (argv[0] == "/usr/bin/systemextensionsctl") {
			out = "ABCDE12345 com.example.other.driver (1.0/1) [activated enabled]\n"
			      "9YG3G8543N org.tinygrad.tinygpu.driver2 (1.0/1) [activated waiting for user]\n";
			return 0;
		}
		if (argv[0] == "/usr/sbin/ioreg") {
			out = "\"compatible\" = <\"pci1002,7551\">\n";
			return 0;
		}
		return 1;
	};
	auto ml_checks = run_doctor_checks(paths, "/tmp/cinderd.sock", multiline_probes);
	assert(ml_checks[1].name == "tinygpu_app" && ml_checks[1].status == CheckStatus::Warn);
	assert(ml_checks[1].detail.find("not activated") != std::string::npos);

	/* Case 4: codesign --verify fails even if -dv reports TeamIdentifier */
	DoctorProbes verify_fail_probes = ok_probes;
	verify_fail_probes.run_cmd = [](const std::vector<std::string> &argv, std::string &out) {
		if (argv[0] == "/usr/bin/csrutil") {
			out = "System Integrity Protection status: enabled.\n";
			return 0;
		}
		if (argv[0] == "/usr/bin/codesign") {
			if (argv.size() >= 2u && argv[1] == "--verify") {
				out = "a sealed resource is missing or invalid\n";
				return 1;
			}
			out = "TeamIdentifier=9YG3G8543N\n";
			return 0;
		}
		if (argv[0] == "/usr/bin/systemextensionsctl") {
			out = "9YG3G8543N org.tinygrad.tinygpu.driver2 (1.0/1) [activated enabled]\n";
			return 0;
		}
		if (argv[0] == "/usr/sbin/ioreg") {
			out = "\"compatible\" = <\"pci1002,7551\">\n";
			return 0;
		}
		return 1;
	};
	auto vf_checks = run_doctor_checks(paths, "/tmp/cinderd.sock", verify_fail_probes);
	assert(vf_checks[1].name == "tinygpu_app" && vf_checks[1].status == CheckStatus::Warn);

	std::printf("  [PASS] cinder doctor diagnostics & JSON output\n");
}

void test_hipcc_plan()
{
	InstallPaths paths;
	paths.mode         = LayoutMode::Installed;
	paths.rocm_sysroot = "/opt/cinder/share/cinder/rocm-sysroot/opt/rocm-7.0.0";

	auto mock_exec = [](const std::string &p) {
		return p == "/opt/homebrew/opt/llvm@22/bin/clang++" ||
		       p == "/opt/homebrew/opt/lld@22/bin/ld.lld";
	};
	auto mock_file = [](const std::string &p) {
		return p == "/opt/cinder/share/cinder/rocm-sysroot/opt/rocm-7.0.0/amdgcn/bitcode/ocml.bc";
	};

	::unsetenv("CINDER_CLANG");
	::unsetenv("CINDER_LLD_BIN");
	::unsetenv("CINDER_ROCM_PATH");
	::unsetenv("CINDER_DEVICE_LIB");

	HipccPlan plan;
	std::string err;
	assert(build_hipcc_plan(paths, {"--genco", "--offload-arch=gfx1201", "-o", "out.hsaco", "in.hip"},
				plan, err, mock_exec, mock_file) == 0);
	assert(plan.clang_path == "/opt/homebrew/opt/llvm@22/bin/clang++");
	assert(plan.lld_bin_dir == "/opt/homebrew/opt/lld@22/bin");

	bool has_x_hip = false, has_device_only = false, has_o3 = false, has_rocm = false, has_devlib = false;
	for (size_t i = 0u; i < plan.clang_argv.size(); ++i) {
		const auto &a = plan.clang_argv[i];
		if (a == "-x" && i + 1u < plan.clang_argv.size() && plan.clang_argv[i + 1u] == "hip")
			has_x_hip = true;
		if (a == "--cuda-device-only") has_device_only = true;
		if (a == "-O3") has_o3 = true;
		if (a == "--rocm-path=/opt/cinder/share/cinder/rocm-sysroot/opt/rocm-7.0.0") has_rocm = true;
		if (a == "--rocm-device-lib-path=/opt/cinder/share/cinder/rocm-sysroot/opt/rocm-7.0.0/amdgcn/bitcode") has_devlib = true;
	}
	assert(has_x_hip && has_device_only && has_o3 && has_rocm && has_devlib);

	/* Explicit -O1 should suppress default -O3 */
	HipccPlan plan_o1;
	assert(build_hipcc_plan(paths, {"--genco", "-O1", "in.hip"}, plan_o1, err, mock_exec, mock_file) == 0);
	bool saw_o1 = false, saw_o3 = false;
	for (const auto &a : plan_o1.clang_argv) {
		if (a == "-O1") saw_o1 = true;
		if (a == "-O3") saw_o3 = true;
	}
	assert(saw_o1 && !saw_o3);

	/* Missing clang returns -ENOENT */
	HipccPlan missing;
	assert(build_hipcc_plan(paths, {"--genco"}, missing, err,
				[](const std::string &) { return false; }, mock_file) == -ENOENT);

	/* Directory path in CINDER_CLANG must not pass default_is_exec */
	::setenv("CINDER_CLANG", "/tmp", 1);
	HipccPlan dir_clang;
	assert(build_hipcc_plan(paths, {"--genco"}, dir_clang, err, nullptr, mock_file) == -ENOENT);
	::unsetenv("CINDER_CLANG");

	std::printf("  [PASS] cinder hipcc plan & flag translation\n");
}

} /* namespace */

int main()
{
	std::printf("=== test_cinder_cli ===\n");
	test_prefix_resolution_and_manifest();
	test_daemon_check_modes();
	test_doctor_all_pass_and_failures();
	test_hipcc_plan();
	std::printf("=== ALL test_cinder_cli PASSED ===\n");
	return 0;
}
