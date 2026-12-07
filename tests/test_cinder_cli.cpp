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
	::unsetenv("CINDER_TINYGPU_APP");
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

void test_doctor_portability_and_layout_hints()
{
	::unsetenv("CINDER_TINYGPU_APP");

	InstallPaths installed;
	installed.mode          = LayoutMode::Installed;
	installed.root          = "/opt/cinder";
	installed.bin_dir       = "/opt/cinder/bin";
	installed.libexec_dir   = "/opt/cinder/libexec/cinder";
	installed.lib_dir       = "/opt/cinder/lib";
	installed.share_dir     = "/opt/cinder/share/cinder";
	installed.manifest_path = "/tmp/cinder_cli_test_nonexistent_manifest/install.json";

	InstallPaths intree = installed;
	intree.mode = LayoutMode::InTree;

	auto base_run = [](const std::string &ioreg_pci) {
		return [ioreg_pci](const std::vector<std::string> &argv, std::string &out) {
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
			if (argv[0] == "/usr/sbin/ioreg" && argv.size() >= 4u && argv[3] == "IOPCIDevice") {
				out = ioreg_pci;
				return 0;
			}
			out.clear();
			return 0;
		};
	};

	/* 1. CINDER_TINYGPU_APP drives the file probe and both codesign invocations. */
	{
		::setenv("CINDER_TINYGPU_APP", "/Volumes/Tools/Custom TinyGPU.app/", 1);
		std::vector<std::string> probed, codesigned;
		DoctorProbes probes;
		probes.is_arm64    = []() { return true; };
		probes.file_exists = [&probed](const std::string &p) {
			probed.push_back(p);
			return true;
		};
		auto inner = base_run("\"compatible\" = <\"pci1002,7551\">\n");
		probes.run_cmd = [&codesigned, inner](const std::vector<std::string> &argv, std::string &out) {
			if (argv[0] == "/usr/bin/codesign")
				codesigned.push_back(argv.back());
			return inner(argv, out);
		};
		probes.query_daemon = [](const std::string &, struct cinder_telemetry_resp *) { return -ENOENT; };
		auto checks = run_doctor_checks(installed, "/tmp/cinderd.sock", probes);
		assert(checks[1].name == "tinygpu_app" && checks[1].status == CheckStatus::Pass);
		bool saw_bin = false;
		for (const auto &p : probed)
			if (p == "/Volumes/Tools/Custom TinyGPU.app/Contents/MacOS/TinyGPU")
				saw_bin = true;
		assert(saw_bin);
		assert(codesigned.size() == 2u);
		for (const auto &c : codesigned)
			assert(c == "/Volumes/Tools/Custom TinyGPU.app");

		/* Executable path form is accepted too and normalized to the bundle. */
		::setenv("CINDER_TINYGPU_APP", "/Volumes/Tools/Custom TinyGPU.app/Contents/MacOS/TinyGPU", 1);
		codesigned.clear();
		auto checks2 = run_doctor_checks(installed, "/tmp/cinderd.sock", probes);
		assert(checks2[1].status == CheckStatus::Pass);
		assert(codesigned.size() == 2u && codesigned[0] == "/Volumes/Tools/Custom TinyGPU.app");

		/* Missing custom app: detail names the custom location. */
		probes.file_exists = [](const std::string &) { return false; };
		auto checks3 = run_doctor_checks(installed, "/tmp/cinderd.sock", probes);
		assert(checks3[1].status == CheckStatus::Fail);
		assert(checks3[1].detail.find("/Volumes/Tools/Custom TinyGPU.app") != std::string::npos);
		::unsetenv("CINDER_TINYGPU_APP");
	}

	/* 2. Generic AMD GPU detection on PCIe. */
	{
		struct Case { const char *ioreg; const char *expect; };
		const Case cases[] = {
			{"\"compatible\" = <\"pci1002,7551\">", "R9700"},
			{"\"compatible\" = <\"pci1002,7550\">", "RX 9070"},
			{"\"compatible\" = <\"pci1002,744c\",\"pciclass,030000\">", "1002:744c"},
		};
		for (const auto &cs : cases) {
			DoctorProbes probes;
			probes.is_arm64     = []() { return true; };
			probes.file_exists  = [](const std::string &) { return true; };
			probes.run_cmd      = base_run(cs.ioreg);
			probes.query_daemon = [](const std::string &, struct cinder_telemetry_resp *) { return -ENOENT; };
			auto checks = run_doctor_checks(installed, "/tmp/cinderd.sock", probes);
			assert(checks[2].name == "egpu_hardware" && checks[2].status == CheckStatus::Pass);
			assert(checks[2].detail.find(cs.expect) != std::string::npos);
		}
		/* No supported GPU device (unsupported vendor) stays a warning. */
		DoctorProbes none;
		none.is_arm64     = []() { return true; };
		none.file_exists  = [](const std::string &) { return true; };
		none.run_cmd      = base_run("\"compatible\" = <\"pci8086,56a0\">");
		none.query_daemon = [](const std::string &, struct cinder_telemetry_resp *) { return -ENOENT; };
		auto checks = run_doctor_checks(installed, "/tmp/cinderd.sock", none);
		assert(checks[2].status == CheckStatus::Warn);

		/* NVIDIA RTX 3090 (10de:2204) is recognized and prefix respects probes.file_exists. */
		DoctorProbes nv;
		nv.is_arm64     = []() { return true; };
		nv.file_exists  = [](const std::string &) { return true; };
		nv.run_cmd      = base_run("\"compatible\" = <\"pci10de,2204\",\"pciclass,030000\">");
		nv.query_daemon = [](const std::string &, struct cinder_telemetry_resp *) { return -ENOENT; };
		auto nv_checks = run_doctor_checks(installed, "/tmp/cinderd.sock", nv);
		assert(nv_checks[2].name == "egpu_hardware" && nv_checks[2].status == CheckStatus::Pass);
		assert(nv_checks[2].detail.find("RTX 3090") != std::string::npos);
		assert(nv_checks[4].name == "prefix" && nv_checks[4].status == CheckStatus::Pass);

		/* Missing CUDA assets under NVIDIA layout trigger a prefix warning with accurate hints. */
		DoctorProbes nv_miss = nv;
		nv_miss.file_exists = [](const std::string &p) {
			return p.find("firmware") == std::string::npos &&
			       p.find("libcinder_cuda.dylib") == std::string::npos &&
			       p.find(".cubin") == std::string::npos;
		};
		auto nv_miss_inst = run_doctor_checks(installed, "/tmp/cinderd.sock", nv_miss);
		assert(nv_miss_inst[4].name == "prefix" && nv_miss_inst[4].status == CheckStatus::Warn);
		assert(nv_miss_inst[4].detail.find("NVIDIA GSP firmware") != std::string::npos);
		assert(nv_miss_inst[4].detail.find("libcinder_cuda.dylib") != std::string::npos);
		assert(nv_miss_inst[4].detail.find("cuda_sm*_ops.cubin") != std::string::npos);
		auto nv_miss_tree = run_doctor_checks(intree, "/tmp/cinderd.sock", nv_miss);
		assert(nv_miss_tree[4].name == "prefix" && nv_miss_tree[4].status == CheckStatus::Warn);
		assert(nv_miss_tree[4].fix.find("make cinderd-cuda cuda-client") != std::string::npos);

		/* (a) Bridge ports / HDMI audio are skipped; the last pci1002 token (primary id) wins
		 * over the subsystem id that precedes it. */
		const std::string mixed =
			"    | |   \"compatible\" = <\"pci1002,1478\",\"pciclass,060400\",\"pciclass,0604\">\n"
			"    | |   \"compatible\" = <\"pci1002,ab40\",\"pciclass,040300\",\"pciclass,0403\">\n"
			"    | |   \"compatible\" = <\"pci1002,1234\",\"pci1002,7551\",\"pciclass,030000\",\"pciclass,0300\">\n";
		DoctorProbes amd;
		amd.is_arm64     = []() { return true; };
		amd.file_exists  = [](const std::string &) { return true; };
		amd.run_cmd      = base_run(mixed);
		amd.query_daemon = [](const std::string &, struct cinder_telemetry_resp *) { return -ENOENT; };
		auto amd_checks = run_doctor_checks(installed, "/tmp/cinderd.sock", amd);
		assert(amd_checks[2].status == CheckStatus::Pass);
		assert(amd_checks[2].detail.find("R9700") != std::string::npos);

		/* (b) Only non-display AMD functions and an IOReportLegend blob: no false match. */
		const std::string noise =
			"    | |   \"compatible\" = <\"pci1002,ab40\",\"pciclass,040300\">\n"
			"    | |   \"compatible\" = <\"pci1002,1478\",\"pciclass,060400\">\n"
			"    | |   \"IOReportLegend\" = ({\"IOReportChannels\"=((52912946451820051002,4295098369))})\n";
		DoctorProbes nomatch = amd;
		nomatch.run_cmd = base_run(noise);
		auto nomatch_checks = run_doctor_checks(installed, "/tmp/cinderd.sock", nomatch);
		assert(nomatch_checks[2].status == CheckStatus::Warn);

		/* A known RDNA 4 id is preferred over an earlier unknown AMD display device. */
		DoctorProbes pref = amd;
		pref.run_cmd = base_run(
			"\"compatible\" = <\"pci1002,744c\",\"pciclass,030000\">\n"
			"\"compatible\" = <\"pci1002,7550\",\"pciclass,030000\">\n");
		auto pref_checks = run_doctor_checks(installed, "/tmp/cinderd.sock", pref);
		assert(pref_checks[2].detail.find("RX 9070") != std::string::npos);
	}

	/* 2b. Invalid CINDER_TINYGPU_APP values fail the check instead of probing a bogus path. */
	{
		for (const char *bad : {"/", "//", "/Contents/MacOS/TinyGPU", "/Contents/MacOS/TinyGPU/"}) {
			::setenv("CINDER_TINYGPU_APP", bad, 1);
			DoctorProbes probes;
			probes.is_arm64     = []() { return true; };
			probes.file_exists  = [](const std::string &) { return true; };
			probes.run_cmd      = base_run("\"compatible\" = <\"pci1002,7551\">\n");
			probes.query_daemon = [](const std::string &, struct cinder_telemetry_resp *) { return -ENOENT; };
			auto checks = run_doctor_checks(installed, "/tmp/cinderd.sock", probes);
			assert(checks[1].name == "tinygpu_app" && checks[1].status == CheckStatus::Fail);
			assert(checks[1].detail.find("CINDER_TINYGPU_APP") != std::string::npos);
		}
		::unsetenv("CINDER_TINYGPU_APP");
	}

	/* 3. Layout-aware fix hints. */
	{
		DoctorProbes probes;
		probes.is_arm64     = []() { return true; };
		probes.run_cmd      = base_run("\"compatible\" = <\"pci1002,7551\">");
		probes.query_daemon = [](const std::string &, struct cinder_telemetry_resp *) { return -ENOENT; };

		/* Missing TinyGPU and missing core artifacts. */
		probes.file_exists = [](const std::string &p) {
			return p.find("TinyGPU") == std::string::npos && p.find("/cinderd") == std::string::npos;
		};
		auto inst = run_doctor_checks(installed, "/tmp/cinderd.sock", probes);
		auto tree = run_doctor_checks(intree, "/tmp/cinderd.sock", probes);
		assert(inst[1].status == CheckStatus::Fail && tree[1].status == CheckStatus::Fail);
		assert(inst[1].fix.find("github.com/tinygrad/tinygpu_releases") != std::string::npos);
		assert(inst[1].fix.find("install.sh") == std::string::npos);
		assert(tree[1].fix.find("./install.sh") != std::string::npos);
		assert(inst[4].name == "prefix" && inst[4].status == CheckStatus::Fail);
		assert(inst[4].fix.find("install.sh") == std::string::npos);
		assert(inst[4].fix.find("make all") == std::string::npos);
		assert(inst[4].fix.find("Reinstall Cinder") != std::string::npos);
		assert(tree[4].fix.find("./install.sh") != std::string::npos);
		assert(tree[4].fix.find("make all") != std::string::npos);

		/* TinyGPU unverifiable (codesign fails). */
		DoctorProbes unsigned_probes = probes;
		unsigned_probes.file_exists = [](const std::string &) { return true; };
		auto inner = base_run("\"compatible\" = <\"pci1002,7551\">");
		unsigned_probes.run_cmd = [inner](const std::vector<std::string> &argv, std::string &out) {
			if (argv[0] == "/usr/bin/codesign") {
				out = "invalid signature\n";
				return 1;
			}
			return inner(argv, out);
		};
		auto u_inst = run_doctor_checks(installed, "/tmp/cinderd.sock", unsigned_probes);
		auto u_tree = run_doctor_checks(intree, "/tmp/cinderd.sock", unsigned_probes);
		assert(u_inst[1].status == CheckStatus::Warn);
		assert(u_inst[1].fix.find("install.sh") == std::string::npos);
		assert(u_inst[1].fix.find("tinygpu_releases") != std::string::npos);
		assert(u_tree[1].fix.find("./install.sh") != std::string::npos);

		/* Missing HIP: install.json without source_root vs with source_root. */
		const std::string tmp = make_temp_dir("doctor");
		DoctorProbes hip_probes = probes;
		hip_probes.file_exists = [](const std::string &p) {
			return p.find("libamdhip64") == std::string::npos && p.find("r9700_ops.hsaco") == std::string::npos;
		};
		InstallPaths hip_paths = installed;
		hip_paths.manifest_path = tmp + "/install.json";

		auto no_manifest = run_doctor_checks(hip_paths, "/tmp/cinderd.sock", hip_probes);
		assert(no_manifest[4].status == CheckStatus::Warn);
		assert(no_manifest[4].fix.find("--source /path/to/cinder") != std::string::npos);
		assert(no_manifest[4].fix.find("HIP-enabled") != std::string::npos);
		assert(no_manifest[4].fix.find("make hip") == std::string::npos);

		InstallManifest m;
		m.version = "0.2.0";
		std::string err;
		assert(save_install_manifest(hip_paths.manifest_path, m, &err) == 0);
		auto empty_src = run_doctor_checks(hip_paths, "/tmp/cinderd.sock", hip_probes);
		assert(empty_src[4].fix.find("--source /path/to/cinder") != std::string::npos);

		m.source_root = "/opt/repo/cinder";
		assert(save_install_manifest(hip_paths.manifest_path, m, &err) == 0);
		auto with_src = run_doctor_checks(hip_paths, "/tmp/cinderd.sock", hip_probes);
		assert(with_src[4].fix.find("cinder runtime install hip") != std::string::npos);
		assert(with_src[4].fix.find("--source") == std::string::npos);
		assert(with_src[4].fix.find("make hip") == std::string::npos);

		auto tree_hip = run_doctor_checks(intree, "/tmp/cinderd.sock", hip_probes);
		assert(tree_hip[4].fix.find("make hip engine-hsaco") != std::string::npos);
		rm_rf(tmp);
	}

	std::printf("  [PASS] doctor TINYGPU override, generic AMD PCIe & layout-aware hints\n");
}

void test_stable_service_paths()
{
	const std::string tmp = make_temp_dir("stable");
	for (const char *d : {"/Cellar", "/Cellar/cinder", "/Cellar/cinder/0.5.0", "/Cellar/cinder/0.5.0/bin",
			      "/Cellar/cinder/0.5.0/libexec", "/Cellar/cinder/0.5.0/libexec/cinder",
			      "/Cellar/cinder/0.5.0/share", "/Cellar/cinder/0.5.0/share/cinder", "/opt"})
		assert(::mkdir((tmp + d).c_str(), 0755) == 0);
	assert(::symlink("../Cellar/cinder/0.5.0", (tmp + "/opt/cinder").c_str()) == 0);

	InstallPaths inst = resolve_install_paths_from_exe(tmp + "/Cellar/cinder/0.5.0/bin/cinder");
	assert(inst.mode == LayoutMode::Installed);
	assert(inst.root == tmp + "/Cellar/cinder/0.5.0");

	InstallPaths stable = resolve_stable_service_paths(inst);
	assert(stable.mode == LayoutMode::Installed);
	assert(stable.root == tmp + "/opt/cinder");
	assert(stable.exe_path == tmp + "/opt/cinder/bin/cinder");
	assert(stable.bin_dir == tmp + "/opt/cinder/bin");
	assert(stable.libexec_dir == tmp + "/opt/cinder/libexec/cinder");
	assert(stable.lib_dir == tmp + "/opt/cinder/lib");
	assert(stable.share_dir == tmp + "/opt/cinder/share/cinder");
	assert(stable.manifest_path == tmp + "/opt/cinder/share/cinder/install.json");
	assert(stable.vulkan_icd == tmp + "/opt/cinder/share/vulkan/icd.d/radeon_icd.json");

	/* In-tree and non-Cellar layouts are returned unchanged. */
	InstallPaths tree = resolve_install_paths_from_exe("/opt/repo/cinder/build/cinder");
	assert(resolve_stable_service_paths(tree).root == tree.root);
	InstallPaths plain = resolve_install_paths_from_exe(tmp + "/bin/cinder");
	assert(resolve_stable_service_paths(plain).root == plain.root);

	rm_rf(tmp);
	std::printf("  [PASS] stable Homebrew opt/ service path resolution\n");
}

void test_hipcc_homebrew_prefix_and_path_lookup()
{
	InstallPaths paths;
	paths.mode         = LayoutMode::Installed;
	paths.rocm_sysroot = "/opt/cinder/share/cinder/rocm-sysroot/opt/rocm-7.0.0";
	auto no_file = [](const std::string &) { return false; };

	::unsetenv("CINDER_CLANG");
	::unsetenv("CINDER_LLD_BIN");
	::unsetenv("CINDER_ROCM_PATH");
	::unsetenv("CINDER_DEVICE_LIB");

	const char *old_brew = std::getenv("HOMEBREW_PREFIX");
	const std::string saved_brew = old_brew ? old_brew : "";
	const char *old_path = std::getenv("PATH");
	const std::string saved_path = old_path ? old_path : "";

	std::string err;

	/* HOMEBREW_PREFIX wins over hardcoded prefixes and PATH. */
	::setenv("HOMEBREW_PREFIX", "/custom/brew", 1);
	::setenv("PATH", "/some/bin:/usr/bin", 1);
	{
		auto exec = [](const std::string &p) {
			return p == "/custom/brew/opt/llvm@22/bin/clang++" ||
			       p == "/custom/brew/opt/lld@22/bin/ld.lld" ||
			       p == "/opt/homebrew/opt/llvm@22/bin/clang++" ||
			       p == "/opt/homebrew/opt/lld@22/bin/ld.lld" ||
			       p == "/some/bin/clang++" || p == "/some/bin/ld.lld";
		};
		HipccPlan plan;
		assert(build_hipcc_plan(paths, {"--genco"}, plan, err, exec, no_file) == 0);
		assert(plan.clang_path == "/custom/brew/opt/llvm@22/bin/clang++");
		assert(plan.lld_bin_dir == "/custom/brew/opt/lld@22/bin");
	}
	/* Unversioned HOMEBREW_PREFIX llvm / lld formulae are found too. */
	{
		auto exec = [](const std::string &p) {
			return p == "/custom/brew/opt/llvm/bin/clang++" || p == "/custom/brew/opt/lld/bin/ld.lld";
		};
		HipccPlan plan;
		assert(build_hipcc_plan(paths, {"--genco"}, plan, err, exec, no_file) == 0);
		assert(plan.clang_path == "/custom/brew/opt/llvm/bin/clang++");
		assert(plan.lld_bin_dir == "/custom/brew/opt/lld/bin");
	}

	/* PATH fallback; Apple's /usr/bin/clang++ is skipped, lld found on PATH. */
	::unsetenv("HOMEBREW_PREFIX");
	::setenv("PATH", "/usr/bin:/CommandLineTools/usr/bin:relative/bin::/toolchain/bin", 1);
	{
		auto exec = [](const std::string &p) {
			return p == "/usr/bin/clang++" || p == "/toolchain/bin/clang++" || p == "/toolchain/bin/ld.lld";
		};
		HipccPlan plan;
		assert(build_hipcc_plan(paths, {"--genco"}, plan, err, exec, no_file) == 0);
		assert(plan.clang_path == "/toolchain/bin/clang++");
		assert(plan.lld_bin_dir == "/toolchain/bin");
	}
	/* Only Apple's clang++ available: not usable. */
	{
		auto exec = [](const std::string &p) { return p == "/usr/bin/clang++"; };
		HipccPlan plan;
		assert(build_hipcc_plan(paths, {"--genco"}, plan, err, exec, no_file) == -ENOENT);
		assert(err.find("PATH") != std::string::npos);
	}
	/* Clang found but no lld anywhere: plan still succeeds with empty lld dir. */
	{
		auto exec = [](const std::string &p) { return p == "/toolchain/bin/clang++"; };
		HipccPlan plan;
		assert(build_hipcc_plan(paths, {"--genco"}, plan, err, exec, no_file) == 0);
		assert(plan.lld_bin_dir.empty());
	}

	/* (c) Trailing slash on a PATH entry cannot bypass the Apple clang++ filter. */
	::setenv("PATH", "/usr/bin/:/custom/bin", 1);
	{
		auto exec = [](const std::string &p) {
			return p == "/usr/bin/clang++" || p == "/custom/bin/clang++" || p == "/custom/bin/ld.lld";
		};
		HipccPlan plan;
		assert(build_hipcc_plan(paths, {"--genco"}, plan, err, exec, no_file) == 0);
		assert(plan.clang_path == "/custom/bin/clang++");
		assert(plan.lld_bin_dir == "/custom/bin");
	}
	/* Trailing-slash PATH entries are joined without a doubled separator. */
	::setenv("PATH", "/custom/bin//", 1);
	{
		auto exec = [](const std::string &p) { return p == "/custom/bin/clang++" || p == "/custom/bin/ld.lld"; };
		HipccPlan plan;
		assert(build_hipcc_plan(paths, {"--genco"}, plan, err, exec, no_file) == 0);
		assert(plan.clang_path == "/custom/bin/clang++");
		assert(plan.lld_bin_dir == "/custom/bin");
	}

	/* (d) HOMEBREW_PREFIX with trailing slash is normalized. */
	::setenv("HOMEBREW_PREFIX", "/opt/custom/", 1);
	::setenv("PATH", "/nowhere", 1);
	{
		auto exec = [](const std::string &p) {
			return p == "/opt/custom/opt/llvm@22/bin/clang++" || p == "/opt/custom/opt/lld@22/bin/ld.lld";
		};
		HipccPlan plan;
		assert(build_hipcc_plan(paths, {"--genco"}, plan, err, exec, no_file) == 0);
		assert(plan.clang_path == "/opt/custom/opt/llvm@22/bin/clang++");
		assert(plan.lld_bin_dir == "/opt/custom/opt/lld@22/bin");
	}

	if (old_brew)
		::setenv("HOMEBREW_PREFIX", saved_brew.c_str(), 1);
	else
		::unsetenv("HOMEBREW_PREFIX");
	if (old_path)
		::setenv("PATH", saved_path.c_str(), 1);
	else
		::unsetenv("PATH");
	std::printf("  [PASS] cinder hipcc HOMEBREW_PREFIX & PATH toolchain lookup\n");
}

/* RAII env override for one test scope: restores the prior value (or unsets) on exit. */
struct EnvGuard {
	std::string name;
	bool        had = false;
	std::string saved;

	EnvGuard(const char *n, const char *value) : name(n)
	{
		if (const char *old = std::getenv(n)) {
			had   = true;
			saved = old;
		}
		if (value)
			::setenv(n, value, 1);
		else
			::unsetenv(n);
	}
	~EnvGuard()
	{
		if (had)
			::setenv(name.c_str(), saved.c_str(), 1);
		else
			::unsetenv(name.c_str());
	}
};

void test_hipcc_clang_env_probes_sibling_lld()
{
	InstallPaths paths;
	paths.mode = LayoutMode::Installed;
	auto no_file = [](const std::string &) { return false; };
	auto exec    = [](const std::string &p) {
		return p == "/custom/llvm/bin/clang++" || p == "/custom/llvm/bin/ld.lld" ||
		       p == "/opt/homebrew/opt/lld@22/bin/ld.lld";
	};
	std::string err;

	EnvGuard clang("CINDER_CLANG", "/custom/llvm/bin/clang++");
	EnvGuard lld("CINDER_LLD_BIN", nullptr);
	EnvGuard brew("HOMEBREW_PREFIX", nullptr);
	EnvGuard rocm("CINDER_ROCM_PATH", nullptr);
	EnvGuard devlib("CINDER_DEVICE_LIB", nullptr);

	/* An explicit CINDER_CLANG toolchain's own ld.lld wins over the Homebrew lld@22 keg. */
	HipccPlan plan;
	assert(build_hipcc_plan(paths, {"--genco"}, plan, err, exec, no_file) == 0);
	assert(plan.clang_path == "/custom/llvm/bin/clang++");
	assert(plan.lld_bin_dir == "/custom/llvm/bin");

	/* Without a sibling ld.lld the Homebrew keg is still found. */
	auto exec_no_sibling = [](const std::string &p) {
		return p == "/custom/llvm/bin/clang++" || p == "/opt/homebrew/opt/lld@22/bin/ld.lld";
	};
	HipccPlan plan2;
	assert(build_hipcc_plan(paths, {"--genco"}, plan2, err, exec_no_sibling, no_file) == 0);
	assert(plan2.lld_bin_dir == "/opt/homebrew/opt/lld@22/bin");
	std::printf("  [PASS] cinder hipcc CINDER_CLANG sibling ld.lld probe\n");
}

void test_doctor_prefix_honors_hip_overrides()
{
	InstallPaths paths;
	paths.mode        = LayoutMode::InTree;
	paths.root        = "/repo";
	paths.bin_dir     = "/repo/build";
	paths.libexec_dir = "/repo/build";
	paths.lib_dir     = "/repo/build";
	paths.share_dir   = "/repo/build";

	DoctorProbes probes;
	probes.is_arm64    = []() { return true; };
	probes.file_exists = [](const std::string &p) {
		if (p == "/custom/libamdhip64.dylib" || p == "/custom/ops.hsaco")
			return true;
		/* Default in-tree HIP artifacts are absent. */
		return p.find("libamdhip64") == std::string::npos && p.find("r9700_ops.hsaco") == std::string::npos;
	};
	probes.run_cmd = [](const std::vector<std::string> &, std::string &out) {
		out.clear();
		return 1;
	};
	probes.query_daemon = [](const std::string &, struct cinder_telemetry_resp *) { return -1; };

	auto prefix_status = [&](void) {
		for (const auto &c : run_doctor_checks(paths, "/tmp/cinderd.sock", probes)) {
			if (c.name == "prefix")
				return c.status;
		}
		assert(!"prefix check missing");
		return CheckStatus::Fail;
	};

	{
		EnvGuard hip("CINDER_HIP_LIB", nullptr);
		EnvGuard hsaco("CINDER_HSACO", nullptr);
		assert(prefix_status() == CheckStatus::Warn);
	}
	{
		EnvGuard hip("CINDER_HIP_LIB", "/custom/libamdhip64.dylib");
		EnvGuard hsaco("CINDER_HSACO", "/custom/ops.hsaco");
		assert(prefix_status() == CheckStatus::Pass);
	}
	{
		/* An override that does not exist is reported, not silently replaced by the layout default. */
		EnvGuard hip("CINDER_HIP_LIB", "/custom/missing/libamdhip64.dylib");
		EnvGuard hsaco("CINDER_HSACO", "/custom/ops.hsaco");
		assert(prefix_status() == CheckStatus::Warn);
	}
	std::printf("  [PASS] cinder doctor prefix honors CINDER_HIP_LIB / CINDER_HSACO\n");
}

void test_in_tree_llama_vulkan_binary_lookup()
{
	const std::string root = make_temp_dir("llama");
	const std::string bin  = root + "/build";
	assert(::mkdir(bin.c_str(), 0755) == 0);
	assert(::mkdir((bin + "/llama-vulkan").c_str(), 0755) == 0);
	assert(::mkdir((bin + "/llama-vulkan/bin").c_str(), 0755) == 0);
	for (const char *name : {"llama-completion", "llama-bench", "test-backend-ops", "test-backend-sched-inputs"}) {
		const std::string f = bin + "/llama-vulkan/bin/" + name;
		touch_file(f, "#!/bin/sh\n");
		assert(::chmod(f.c_str(), 0755) == 0);
	}

	InstallPaths paths;
	paths.mode        = LayoutMode::InTree;
	paths.root        = root;
	paths.bin_dir     = bin;
	paths.libexec_dir = bin;

	for (const char *name : {"llama-completion", "llama-bench", "test-backend-ops", "test-backend-sched-inputs"})
		assert(find_libexec_binary(paths, name) == bin + "/llama-vulkan/bin/" + name);
	/* Binaries the llama-vulkan build does not produce are not mapped into that directory. */
	assert(find_libexec_binary(paths, "llama-server") == bin + "/llama-server");

	rm_rf(root);
	std::printf("  [PASS] in-tree llama-vulkan binary lookup\n");
}

} /* namespace */

int main()
{
	std::printf("=== test_cinder_cli ===\n");
	test_prefix_resolution_and_manifest();
	test_daemon_check_modes();
	test_doctor_all_pass_and_failures();
	test_hipcc_plan();
	test_doctor_portability_and_layout_hints();
	test_stable_service_paths();
	test_hipcc_homebrew_prefix_and_path_lookup();
	test_hipcc_clang_env_probes_sibling_lld();
	test_doctor_prefix_honors_hip_overrides();
	test_in_tree_llama_vulkan_binary_lookup();
	std::printf("=== ALL test_cinder_cli PASSED ===\n");
	return 0;
}
