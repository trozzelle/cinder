/*
 * Cinder CLI unit tests: tests/test_cinder_cli.cpp
 *
 * Offline, zero-GPU verification of prefix resolution, install.json manifest
 * persistence, safe relative path validation, external macrdna SDK discovery,
 * zero-wire macrdnad JSON probing, and cinder doctor diagnostics.
 */

#include "cli/cinder_daemon_check.h"
#include "cli/cinder_doctor.h"
#include "cli/cinder_paths.h"
#include "base/json.h"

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

void write_exec_script(const std::string &path, const std::string &body)
{
	touch_file(path, "#!/bin/sh\n" + body + "\n");
	assert(::chmod(path.c_str(), 0755) == 0);
}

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
	m.runtimes.push_back(RuntimeRecord{"core", "0.2.0", {"bin/cinder", "libexec/cinder/cinder-infer"}});

	std::string err;
	assert(save_install_manifest(inst.manifest_path, m, &err) == 0);

	InstallManifest loaded;
	assert(load_install_manifest(inst.manifest_path, loaded, &err) == 0);
	assert(loaded.version == "0.2.0");
	assert(loaded.source_root == "/opt/repo/cinder");
	assert(loaded.runtimes.size() == 1u);
	assert(loaded.runtimes[0].name == "core");

	/* 4. Safe relative path guard */
	assert(is_safe_relative_path("libexec/cinder/cinder-infer"));
	assert(is_safe_relative_path("share/cinder/r9700_ops.hsaco"));
	assert(!is_safe_relative_path(""));
	assert(!is_safe_relative_path("/etc/passwd"));
	assert(!is_safe_relative_path("../escape"));
	assert(!is_safe_relative_path("lib/../etc/passwd"));
	assert(!is_safe_relative_path("./lib/foo"));
	assert(!is_safe_relative_path("lib\\foo"));

	/* 5. Socket resolution precedence: MACRDNA_SOCKET > CINDER_SOCKET > /tmp/macrdnad.sock */
	{
		EnvGuard ms("MACRDNA_SOCKET", nullptr);
		EnvGuard cs("CINDER_SOCKET", nullptr);
		assert(default_socket_path() == "/tmp/macrdnad.sock");
	}
	{
		EnvGuard ms("MACRDNA_SOCKET", nullptr);
		EnvGuard cs("CINDER_SOCKET", "/tmp/legacy.sock");
		assert(default_socket_path() == "/tmp/legacy.sock");
	}
	{
		EnvGuard ms("MACRDNA_SOCKET", "/tmp/custom-macrdnad.sock");
		EnvGuard cs("CINDER_SOCKET", "/tmp/legacy.sock");
		assert(default_socket_path() == "/tmp/custom-macrdnad.sock");
	}

	/* 6. External macrdna SDK prefix and HIP library lookup */
	{
		const std::string fake_sdk = tmp + "/macrdna-sdk";
		assert(::mkdir(fake_sdk.c_str(), 0755) == 0);
		assert(::mkdir((fake_sdk + "/lib").c_str(), 0755) == 0);
		assert(::mkdir((fake_sdk + "/bin").c_str(), 0755) == 0);
		touch_file(fake_sdk + "/lib/libmacrdna_metal.dylib", "stub");
		touch_file(fake_sdk + "/lib/libamdhip64.dylib", "stub");
		write_exec_script(fake_sdk + "/bin/macrdna-stat", "exit 0");

		EnvGuard mh("MACRDNA_HOME", fake_sdk.c_str());
		EnvGuard ch("CINDER_HIP_LIB", nullptr);
		EnvGuard mhip("MACRDNA_HIP_LIB", nullptr);
		EnvGuard st("CINDER_MACRDNA_STAT_BIN", nullptr);
		assert(find_macrdna_prefix() == fake_sdk);
		assert(find_macrdna_stat() == fake_sdk + "/bin/macrdna-stat");
		assert(find_hip_library(inst) == fake_sdk + "/lib/libamdhip64.dylib");
	}

	/* 7. Compiled-in build ID is non-empty and whitespace-free */
	{
		const std::string bid = cinder_build_id();
		assert(!bid.empty());
		assert(bid.find_first_of(" \t\r\n") == std::string::npos);
	}

	rm_rf(tmp);
	std::printf("  [PASS] prefix resolution, manifest round-trip, socket & macrdna SDK discovery\n");
}

void test_daemon_check_modes_and_json_probe()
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

	/* Layer-split defaults to Hip + Metal */
	assert(engine_args_require_hip({"--mode", "layer-split"}));
	assert(!engine_args_require_hip({"--mode", "layer-split", "--first-gpu", "metal", "--second-gpu", "cpu"}));

	/* Expert-split defaults to Metal + Hip */
	assert(engine_args_require_hip({"--mode", "expert-split"}));
	assert(!engine_args_require_hip({"--mode", "expert-split", "--first-gpu=metal", "--second-gpu=cpu"}));

	/* Prefill-decode and speculative */
	assert(engine_args_require_hip({"--mode", "prefill-decode"}));
	assert(!engine_args_require_hip({"--mode", "prefill-decode", "--prefill-gpu", "metal", "--decode-gpu", "cpu"}));
	assert(engine_args_require_hip({"--mode", "prefill-accel"}));
	assert(!engine_args_require_hip(
		{"--mode", "prefill-accel", "--prefill-gpu", "metal", "--decode-gpu", "cpu"}));
	assert(engine_args_require_hip({"--mode", "speculative"}));
	assert(!engine_args_require_hip({"--mode", "speculative", "--draft-gpu", "cpu", "--target-gpu", "metal"}));

	/* Fail-fast error message references macrdna */
	std::string msg = format_daemon_unavailable_error("/tmp/macrdnad.sock", -ENOENT);
	assert(msg.find("/tmp/macrdnad.sock") != std::string::npos);
	assert(msg.find("macrdna setup") != std::string::npos);
	assert(msg.find("macrdna daemon") != std::string::npos);

	/* JSON parser: valid payload */
	{
		DaemonTelemetry t{};
		const std::string j =
			"{\"ok\":true,\"product_name\":\"AMD Radeon AI PRO R9700\",\"pci_id\":\"1002:7551\","
			"\"gfx_target\":\"gfx1201\",\"gpu_temp_c\":42.5,"
			"\"vram_used_bytes\":1073741824,\"vram_total_bytes\":34359738368,"
			"\"dart_used_bytes\":67108864,\"dart_pool_bytes\":536870912,\"active_clients\":2}";
		assert(parse_macrdna_stat_json(j, t) == 0);
		assert(t.product_name == "AMD Radeon AI PRO R9700");
		assert(t.pci_id == "1002:7551");
		assert(t.gfx_target == "gfx1201");
		assert(t.has_temp && std::fabs(t.gpu_temp_c - 42.5) < 1e-6);
		assert(t.has_mem);
		assert(t.vram_used_bytes == 1073741824ull);
		assert(t.vram_total_bytes == 34359738368ull);
		assert(t.dart_used_bytes == 67108864ull);
		assert(t.dart_pool_bytes == 536870912ull);
		assert(t.active_clients == 2u);
	}
	/* JSON parser: null optional sensors still pass; ok:false and garbage fail */
	{
		DaemonTelemetry t{};
		assert(parse_macrdna_stat_json("{\"ok\":true,\"gpu_temp_c\":null,\"vram_total_bytes\":null}", t) == 0);
		assert(!t.has_temp && !t.has_mem);
		assert(parse_macrdna_stat_json("{\"ok\":false}", t) == -EIO);
		assert(parse_macrdna_stat_json("not-json", t) == -EIO);
	}

	/* Subprocess probe_macrdnad() via mock macrdna-stat scripts */
	const std::string tmp = make_temp_dir("probe");
	const std::string ok_script   = tmp + "/stat_ok.sh";
	const std::string fail_script = tmp + "/stat_fail.sh";
	const std::string slow_script = tmp + "/stat_slow.sh";
	write_exec_script(ok_script,
		"printf '{\"ok\":true,\"product_name\":\"R9700\",\"gpu_temp_c\":39.0,"
		"\"vram_used_bytes\":1048576,\"vram_total_bytes\":2097152,"
		"\"dart_used_bytes\":0,\"dart_pool_bytes\":536870912,\"active_clients\":1}\\n'");
	write_exec_script(fail_script, "exit 1");
	write_exec_script(slow_script, "sleep 5");

	{
		EnvGuard sb("CINDER_MACRDNA_STAT_BIN", ok_script.c_str());
		DaemonTelemetry t{};
		assert(probe_macrdnad("/tmp/any.sock", &t, 1500) == 0);
		assert(t.product_name == "R9700" && t.active_clients == 1u);
	}
	{
		EnvGuard sb("CINDER_MACRDNA_STAT_BIN", fail_script.c_str());
		assert(probe_macrdnad(tmp + "/missing.sock", nullptr, 1500) == -ENOENT);
		const std::string stale_sock = tmp + "/stale.sock";
		touch_file(stale_sock, "");
		assert(probe_macrdnad(stale_sock, nullptr, 1500) == -ECONNREFUSED);
	}
	{
		EnvGuard sb("CINDER_MACRDNA_STAT_BIN", slow_script.c_str());
		assert(probe_macrdnad("/tmp/any.sock", nullptr, 150) == -ETIMEDOUT);
	}
	{
		EnvGuard sb("CINDER_MACRDNA_STAT_BIN", (tmp + "/does-not-exist").c_str());
		assert(probe_macrdnad("/tmp/any.sock", nullptr, 500) == -ENOENT);
	}

	rm_rf(tmp);
	std::printf("  [PASS] mode-aware fail-fast checks & zero-wire macrdna-stat JSON probe\n");
}

void test_doctor_checks()
{
	InstallPaths paths;
	paths.mode        = LayoutMode::Installed;
	paths.root        = "/opt/cinder";
	paths.bin_dir     = "/opt/cinder/bin";
	paths.libexec_dir = "/opt/cinder/libexec/cinder";
	paths.lib_dir     = "/opt/cinder/lib";
	paths.share_dir   = "/opt/cinder/share/cinder";

	/* Case 1: All 4 checks pass */
	DoctorProbes ok_probes;
	ok_probes.is_arm64       = []() { return true; };
	ok_probes.macrdna_prefix = []() { return std::string("/opt/macrdna"); };
	ok_probes.file_exists    = [](const std::string &) { return true; };
	ok_probes.run_cmd        = [](const std::vector<std::string> &argv, std::string &out) {
		if (argv[0] == "/usr/bin/csrutil") {
			out = "System Integrity Protection status: enabled.\n";
			return 0;
		}
		return 1;
	};
	ok_probes.query_daemon = [](const std::string &, DaemonTelemetry *resp) {
		if (resp) {
			resp->product_name     = "Radeon AI PRO R9700";
			resp->has_temp         = true;
			resp->gpu_temp_c       = 42.5;
			resp->has_mem          = true;
			resp->vram_used_bytes  = 512ull * 1024ull * 1024ull;
			resp->vram_total_bytes = 32768ull * 1024ull * 1024ull;
			resp->dart_pool_bytes  = 512ull * 1024ull * 1024ull;
			resp->dart_used_bytes  = 16ull * 1024ull * 1024ull;
			resp->active_clients   = 1u;
		}
		return 0;
	};

	{
		EnvGuard ch("CINDER_HIP_LIB", nullptr);
		EnvGuard mh("MACRDNA_HIP_LIB", nullptr);
		EnvGuard hs("CINDER_HSACO", nullptr);
		auto checks = run_doctor_checks(paths, "/tmp/macrdnad.sock", ok_probes);
		assert(checks.size() == 4u);
		assert(checks[0].name == "host" && checks[0].status == CheckStatus::Pass);
		assert(checks[1].name == "prefix" && checks[1].status == CheckStatus::Pass);
		assert(checks[2].name == "macrdna_sdk" && checks[2].status == CheckStatus::Pass);
		assert(checks[3].name == "macrdnad" && checks[3].status == CheckStatus::Pass);

		std::string json_str = format_doctor_json(checks);
		cinder::JsonValue parsed;
		assert(cinder::json_parse(json_str, parsed) == 0);
		assert(parsed.find("ok") != nullptr && parsed.find("ok")->as_bool() == true);
		assert(parsed.find("checks") != nullptr && parsed.find("checks")->as_array().size() == 4u);
	}

	/* Case 2: Missing macrdna SDK -> Fail; macrdnad offline -> Warn; missing hsaco -> Warn */
	{
		EnvGuard ch("CINDER_HIP_LIB", nullptr);
		EnvGuard mh("MACRDNA_HIP_LIB", nullptr);
		EnvGuard hs("CINDER_HSACO", nullptr);
		DoctorProbes bad_probes = ok_probes;
		bad_probes.macrdna_prefix = []() { return std::string(); };
		bad_probes.file_exists    = [](const std::string &p) {
			return p.find("r9700_ops.hsaco") == std::string::npos;
		};
		bad_probes.query_daemon = [](const std::string &, DaemonTelemetry *) { return -ENOENT; };

		auto checks = run_doctor_checks(paths, "/tmp/macrdnad.sock", bad_probes);
		assert(checks[1].name == "prefix" && checks[1].status == CheckStatus::Warn);
		assert(checks[2].name == "macrdna_sdk" && checks[2].status == CheckStatus::Fail);
		assert(checks[2].fix.find("brew install trozzelle/tap/macrdna") != std::string::npos);
		assert(checks[3].name == "macrdnad" && checks[3].status == CheckStatus::Warn);

		std::string json_str = format_doctor_json(checks);
		cinder::JsonValue parsed;
		assert(cinder::json_parse(json_str, parsed) == 0);
		assert(parsed.find("ok")->as_bool() == false);
	}

	/* Case 3: macrdna prefix present with libmacrdna_metal, missing libamdhip64 -> Warn */
	{
		EnvGuard ch("CINDER_HIP_LIB", nullptr);
		EnvGuard mh("MACRDNA_HIP_LIB", nullptr);
		DoctorProbes partial = ok_probes;
		partial.file_exists = [](const std::string &p) {
			return p.find("libamdhip64") == std::string::npos;
		};
		auto checks = run_doctor_checks(paths, "/tmp/macrdnad.sock", partial);
		assert(checks[2].name == "macrdna_sdk" && checks[2].status == CheckStatus::Warn);
		assert(checks[2].detail.find("libamdhip64") != std::string::npos);
	}

	std::printf("  [PASS] cinder doctor host, prefix, macrdna_sdk & macrdnad checks\n");
}

void test_stable_service_paths()
{
	const std::string tmp = make_temp_dir("brew");
	const std::string cellar = tmp + "/Cellar/cinder/0.2.0/libexec";
	assert(::mkdir((tmp + "/Cellar").c_str(), 0755) == 0);
	assert(::mkdir((tmp + "/Cellar/cinder").c_str(), 0755) == 0);
	assert(::mkdir((tmp + "/Cellar/cinder/0.2.0").c_str(), 0755) == 0);
	assert(::mkdir(cellar.c_str(), 0755) == 0);
	assert(::mkdir((cellar + "/bin").c_str(), 0755) == 0);
	assert(::mkdir((cellar + "/libexec").c_str(), 0755) == 0);
	assert(::mkdir((cellar + "/libexec/cinder").c_str(), 0755) == 0);
	assert(::mkdir((tmp + "/opt").c_str(), 0755) == 0);
	assert(::symlink((tmp + "/Cellar/cinder/0.2.0").c_str(), (tmp + "/opt/cinder").c_str()) == 0);

	InstallPaths p = resolve_install_paths_from_exe(cellar + "/bin/cinder");
	assert(p.mode == LayoutMode::Installed);
	InstallPaths stable = resolve_stable_service_paths(p);
	assert(stable.root == tmp + "/opt/cinder/libexec");
	assert(stable.libexec_dir == tmp + "/opt/cinder/libexec/libexec/cinder");

	rm_rf(tmp);
	std::printf("  [PASS] Homebrew Cellar -> opt/ stable service path rewrite\n");
}

void test_top_libexec_resolution()
{
	const std::string tmp = make_temp_dir("top");
	assert(::mkdir((tmp + "/bin").c_str(), 0755) == 0);
	assert(::mkdir((tmp + "/libexec").c_str(), 0755) == 0);
	assert(::mkdir((tmp + "/libexec/cinder").c_str(), 0755) == 0);

	InstallPaths installed = resolve_install_paths_from_exe(tmp + "/bin/cinder");
	assert(installed.mode == LayoutMode::Installed);
	assert(find_libexec_binary(installed, "cinder-tui") == tmp + "/libexec/cinder/cinder-tui");

	const std::string repo = make_temp_dir("top-repo");
	assert(::mkdir((repo + "/build").c_str(), 0755) == 0);
	InstallPaths repo_paths = resolve_install_paths_from_exe(repo + "/build/cinder");
	assert(repo_paths.mode == LayoutMode::InTree);
	assert(find_libexec_binary(repo_paths, "cinder-tui") == repo + "/build/cinder-tui");

	rm_rf(tmp);
	rm_rf(repo);
	std::printf("  [PASS] cinder top libexec/build binary resolution\n");
}

} /* namespace */

int main()
{
	std::printf("=== test_cinder_cli ===\n");
	test_prefix_resolution_and_manifest();
	test_daemon_check_modes_and_json_probe();
	test_doctor_checks();
	test_stable_service_paths();
	test_top_libexec_resolution();
	std::printf("=== ALL test_cinder_cli PASSED ===\n");
	return 0;
}
