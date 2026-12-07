/*
 * Cinder CLI unit tests: tests/test_cinder_service_runtime.cpp
 *
 * Offline, zero-GPU verification of native launchd plist rendering,
 * XML escaping, /Volumes/ warning detection, service install argument parsing,
 * runtime catalog/list formatting, and safe manifest-driven runtime removal.
 */

#include "cli/cinder_paths.h"
#include "cli/cinder_runtime.h"
#include "cli/cinder_service.h"
#include "json.h"

#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace cinder::cli;

namespace {

std::string make_temp_dir(const char *tag)
{
	std::string tmpl = std::string("/tmp/cinder_svcrt_test_") + tag + "_XXXXXX";
	std::vector<char> buf(tmpl.begin(), tmpl.end());
	buf.push_back('\0');
	char *res = ::mkdtemp(buf.data());
	assert(res != nullptr);
	return std::string(res);
}

void rm_rf(const std::string &path)
{
	if (path.empty() || path == "/" || path.rfind("/tmp/cinder_svcrt_test_", 0u) != 0u)
		return;
	std::string cmd = "rm -rf '" + path + "'";
	int rc = std::system(cmd.c_str());
	(void)rc;
}

void touch_file(const std::string &path, const std::string &content = "test\n")
{
	std::ofstream ofs(path, std::ios::out | std::ios::trunc);
	assert(ofs.is_open());
	ofs << content;
}

bool exists_path(const std::string &path)
{
	struct stat st{};
	return ::lstat(path.c_str(), &st) == 0;
}

InstallPaths make_fake_installed_paths(const std::string &prefix)
{
	InstallPaths p;
	p.mode          = LayoutMode::Installed;
	p.exe_path      = prefix + "/bin/cinder";
	p.root          = prefix;
	p.bin_dir       = prefix + "/bin";
	p.libexec_dir   = prefix + "/libexec/cinder";
	p.lib_dir       = prefix + "/lib";
	p.share_dir     = prefix + "/share/cinder";
	p.vulkan_icd    = prefix + "/share/vulkan/icd.d/radeon_icd.json";
	p.rocm_sysroot  = prefix + "/share/cinder/rocm-sysroot/opt/rocm-7.0.0";
	p.manifest_path = prefix + "/share/cinder/install.json";
	return p;
}

void test_xml_escape()
{
	assert(xml_escape("").empty());
	assert(xml_escape("plain/path_123").compare("plain/path_123") == 0);
	assert(xml_escape("a&b<c>d\"e'f") == "a&amp;b&lt;c&gt;d&quot;e&apos;f");
	std::printf("  [PASS] xml_escape\n");
}

void test_volumes_warning_detection()
{
	assert(path_is_external_volume("/Volumes/Models/qwen.gguf"));
	assert(path_is_external_volume("/Volumes/SSD"));
	assert(path_is_external_volume("/Volumes"));
	assert(!path_is_external_volume("/Users/alice/models/qwen.gguf"));
	assert(!path_is_external_volume("/VolumesExtra/qwen.gguf"));
	assert(!path_is_external_volume(""));
	std::printf("  [PASS] /Volumes/ external volume detection\n");
}

void test_plist_renderers()
{
	const InstallPaths paths = make_fake_installed_paths("/opt/cinder");
	const std::string logs_dir = "/tmp/CinderLogs";

	ServiceInstallConfig cfg;
	cfg.socket_path        = "/tmp/cinderd.sock";
	cfg.slabs              = 8u;
	cfg.max_slabs          = 16u;
	cfg.slab_mib           = 64u;
	cfg.server_kind        = ServiceServerKind::CinderServe;
	cfg.model_path         = "/Volumes/Fast&Big/Model<1>.gguf";
	cfg.serve_mode         = "layer-split";
	cfg.listen_host        = "127.0.0.1";
	cfg.listen_port        = 18080u;
	cfg.loom_preset        = "chat-r9700";
	cfg.extra_server_args  = {"--context-len", "8192", "--kv-type", "q8_0"};
	cfg.dock_host          = "http://negent-dockr.local";
	cfg.dock_fallback_host = "http://192.168.1.50";
	cfg.dock_volume        = "/Volumes/Models";
	cfg.dock_interval      = 3u;

	/* 1. com.cinder.cinderd */
	const std::string p_cinderd = render_cinderd_plist(paths, cfg, logs_dir);
	assert(p_cinderd.find("<string>com.cinder.cinderd</string>") != std::string::npos);
	assert(p_cinderd.find("<string>/opt/cinder/libexec/cinder/cinderd</string>") != std::string::npos);
	assert(p_cinderd.find("<string>--socket</string>") != std::string::npos);
	assert(p_cinderd.find("<string>/tmp/cinderd.sock</string>") != std::string::npos);
	assert(p_cinderd.find("<string>--max-slabs</string>") != std::string::npos);
	assert(p_cinderd.find("<string>16</string>") != std::string::npos);
	assert(p_cinderd.find("<string>/tmp/CinderLogs/cinderd.log</string>") != std::string::npos);

	assert(p_cinderd.find("--power-limit") == std::string::npos);
	assert(p_cinderd.find("--no-overdrive") == std::string::npos);
	{
		ServiceInstallConfig pcfg = cfg;
		pcfg.power_limit_w = 230u;
		pcfg.no_overdrive  = true;
		const std::string pp = render_cinderd_plist(paths, pcfg, logs_dir);
		assert(pp.find("<string>--power-limit</string>") != std::string::npos);
		assert(pp.find("<string>230</string>") != std::string::npos);
		assert(pp.find("<string>--no-overdrive</string>") != std::string::npos);
	}

	/* CINDER_TINYGPU_APP is forwarded to the daemon so it spawns the same TinyGPU.app as the CLI. */
	{
		const char *old_tg = std::getenv("CINDER_TINYGPU_APP");
		const std::string saved_tg = old_tg ? old_tg : "";
		::unsetenv("CINDER_TINYGPU_APP");
		assert(render_cinderd_plist(paths, cfg, logs_dir).find("CINDER_TINYGPU_APP") == std::string::npos);
		::setenv("CINDER_TINYGPU_APP", "/Volumes/Tools/Custom TinyGPU.app", 1);
		const std::string pt = render_cinderd_plist(paths, cfg, logs_dir);
		assert(pt.find("<key>CINDER_TINYGPU_APP</key>") != std::string::npos);
		assert(pt.find("<string>/Volumes/Tools/Custom TinyGPU.app</string>") != std::string::npos);
		if (old_tg)
			::setenv("CINDER_TINYGPU_APP", saved_tg.c_str(), 1);
		else
			::unsetenv("CINDER_TINYGPU_APP");
	}

	/* CINDER_FIRMWARE_DIR is forwarded to the daemon so it uses the same external firmware directory. */
	{
		const char *old_fw = std::getenv("CINDER_FIRMWARE_DIR");
		const std::string saved_fw = old_fw ? old_fw : "";
		::unsetenv("CINDER_FIRMWARE_DIR");
		assert(render_cinderd_plist(paths, cfg, logs_dir).find("CINDER_FIRMWARE_DIR") == std::string::npos);
		::setenv("CINDER_FIRMWARE_DIR", "/opt/cinder/share/cinder/firmware/amdgpu", 1);
		const std::string pf = render_cinderd_plist(paths, cfg, logs_dir);
		assert(pf.find("<key>CINDER_FIRMWARE_DIR</key>") != std::string::npos);
		assert(pf.find("<string>/opt/cinder/share/cinder/firmware/amdgpu</string>") != std::string::npos);
		if (old_fw)
			::setenv("CINDER_FIRMWARE_DIR", saved_fw.c_str(), 1);
		else
			::unsetenv("CINDER_FIRMWARE_DIR");
	}
	/* 2. com.cinder.serve */
	const std::string p_serve = render_cinder_serve_plist(paths, cfg, logs_dir);
	assert(p_serve.find("<string>com.cinder.serve</string>") != std::string::npos);
	assert(p_serve.find("status --socket") != std::string::npos);
	assert(p_serve.find("<string>/opt/cinder/bin/cinder</string>") != std::string::npos);
	assert(p_serve.find("<string>/opt/cinder/libexec/cinder/cinder-serve</string>") != std::string::npos);
	assert(p_serve.find("<string>/Volumes/Fast&amp;Big/Model&lt;1&gt;.gguf</string>") != std::string::npos);
	assert(p_serve.find("<string>--mode</string>") != std::string::npos);
	assert(p_serve.find("<string>layer-split</string>") != std::string::npos);
	assert(p_serve.find("<string>--host</string>") != std::string::npos);
	assert(p_serve.find("<string>127.0.0.1</string>") != std::string::npos);
	assert(p_serve.find("<string>--port</string>") != std::string::npos);
	assert(p_serve.find("<string>18080</string>") != std::string::npos);
	assert(p_serve.find("<string>--context-len</string>") != std::string::npos);
	assert(p_serve.find("<string>8192</string>") != std::string::npos);
	assert(p_serve.find("<key>CINDER_SOCKET</key>") != std::string::npos);
	assert(p_serve.find("<string>/tmp/CinderLogs/cinder-serve.log</string>") != std::string::npos);

	/* 2b. com.cinder.serve in Metal-only mode invokes cinder-serve directly without waiting on cinderd */
	ServiceInstallConfig metal_cfg = cfg;
	metal_cfg.serve_mode = "single-metal";
	const std::string p_serve_metal = render_cinder_serve_plist(paths, metal_cfg, logs_dir);
	assert(p_serve_metal.find("status --socket") == std::string::npos);
	assert(p_serve_metal.find("<string>/opt/cinder/libexec/cinder/cinder-serve</string>") != std::string::npos);

	/* 3. com.cinder.loom-serve */
	const std::string p_loom = render_loom_serve_plist(paths, cfg, logs_dir);
	assert(p_loom.find("<string>com.cinder.loom-serve</string>") != std::string::npos);
	assert(p_loom.find("status --socket") != std::string::npos);
	assert(p_loom.find("<string>/opt/cinder/libexec/cinder/loom-serve</string>") != std::string::npos);
	assert(p_loom.find("<string>--model=/Volumes/Fast&amp;Big/Model&lt;1&gt;.gguf</string>") != std::string::npos);
	assert(p_loom.find("<string>--preset=chat-r9700</string>") != std::string::npos);
	assert(p_loom.find("<string>--listen=127.0.0.1:18080</string>") != std::string::npos);
	assert(p_loom.find("<string>--pool_backing=fixed</string>") != std::string::npos);
	assert(p_loom.find("<string>/tmp/CinderLogs/loom-serve.log</string>") != std::string::npos);

	/* 4. com.cinder.dock-agent */
	const std::string p_dock = render_dock_agent_plist(paths, cfg, logs_dir);
	assert(p_dock.find("<string>com.cinder.dock-agent</string>") != std::string::npos);
	assert(p_dock.find("<string>/opt/cinder/libexec/cinder/cinder_dock_agent.py</string>") != std::string::npos);
	assert(p_dock.find("<string>http://negent-dockr.local</string>") != std::string::npos);
	assert(p_dock.find("<string>--fallback-host</string>") != std::string::npos);
	assert(p_dock.find("<string>http://192.168.1.50</string>") != std::string::npos);
	assert(p_dock.find("<string>--volume</string>") != std::string::npos);
	assert(p_dock.find("<string>/Volumes/Models</string>") != std::string::npos);
	assert(p_dock.find("<string>/opt/cinder/libexec/cinder/cinder-stat</string>") != std::string::npos);
	assert(p_dock.find("<string>http://127.0.0.1:18080</string>") != std::string::npos);
	assert(p_dock.find("<string>Background</string>") != std::string::npos);
	assert(p_dock.find("<key>PYTHONUNBUFFERED</key>") != std::string::npos);
	assert(p_dock.find("<string>/tmp/CinderLogs/dock-agent.log</string>") != std::string::npos);

	std::printf("  [PASS] all 4 launchd plist renderers\n");
}

void test_service_install_arg_parsing()
{
	std::string err;

	/* Default: cinderd only */
	{
		ServiceInstallConfig cfg;
		assert(parse_service_install_args({}, cfg, err) == 0);
		assert(cfg.server_kind == ServiceServerKind::None);
		assert(cfg.slabs == 8u && cfg.max_slabs == 16u && cfg.slab_mib == 64u);
	}

	/* cinder-serve with --mode, --host, --port, and -- extra args */
	{
		ServiceInstallConfig cfg;
		int rc = parse_service_install_args(
			{"--server", "cinder-serve", "--model", "/tmp/m.gguf",
			 "--mode", "layer-split", "--host", "0.0.0.0", "--port", "19090",
			 "--", "--context-len", "16384"},
			cfg, err);
		assert(rc == 0);
		assert(cfg.server_kind == ServiceServerKind::CinderServe);
		assert(cfg.model_path == "/tmp/m.gguf");
		assert(cfg.serve_mode == "layer-split");
		assert(cfg.listen_host == "0.0.0.0");
		assert(cfg.listen_port == 19090u);
		assert(cfg.extra_server_args.size() == 2u);
		assert(cfg.extra_server_args[0] == "--context-len");
		assert(cfg.extra_server_args[1] == "16384");
	}

	/* loom-serve with --preset and --listen */
	{
		ServiceInstallConfig cfg;
		int rc = parse_service_install_args(
			{"--server", "loom-serve", "--model", "/tmp/card",
			 "--preset", "fast-r9700", "--listen", "127.0.0.1:18085"},
			cfg, err);
		assert(rc == 0);
		assert(cfg.server_kind == ServiceServerKind::LoomServe);
		assert(cfg.loom_preset == "fast-r9700");
		assert(cfg.listen_host == "127.0.0.1");
		assert(cfg.listen_port == 18085u);
	}

	/* --no-server overrides */
	{
		ServiceInstallConfig cfg;
		assert(parse_service_install_args({"--no-server"}, cfg, err) == 0);
		assert(cfg.server_kind == ServiceServerKind::None);
	}

	/* Missing --model when server enabled fails */
	{
		ServiceInstallConfig cfg;
		assert(parse_service_install_args({"--server", "cinder-serve"}, cfg, err) == -EINVAL);
		assert(err.find("--model") != std::string::npos);
	}

	/* Invalid slabs range fails */
	{
		ServiceInstallConfig cfg;
		assert(parse_service_install_args({"--slabs", "16", "--max-slabs", "8"}, cfg, err) == -EINVAL);
	}

	/* Unknown option fails */
	{
		ServiceInstallConfig cfg;
		assert(parse_service_install_args({"--bogus-flag"}, cfg, err) == -EINVAL);
	}

	/* --power-limit / --no-overdrive */
	{
		ServiceInstallConfig cfg;
		assert(parse_service_install_args({"--power-limit", "230", "--no-overdrive"}, cfg, err) == 0);
		assert(cfg.power_limit_w == 230u && cfg.no_overdrive);
		ServiceInstallConfig c0, c1, c2;
		assert(parse_service_install_args({"--power-limit", "0"}, c0, err) == -EINVAL);
		assert(parse_service_install_args({"--power-limit", "2001"}, c1, err) == -EINVAL);
		assert(parse_service_install_args({"--power-limit"}, c2, err) == -EINVAL);
	}

	std::printf("  [PASS] service install CLI argument parsing\n");
}

void test_runtime_catalog_and_list()
{
	const auto &cat = known_optional_runtimes();
	assert(cat.size() == 7u);
	assert(is_known_runtime("hip"));
	assert(is_known_runtime("hsa"));
	assert(is_known_runtime("radv"));
	assert(is_known_runtime("llama-vulkan"));
	assert(is_known_runtime("loom-serve"));
	assert(is_known_runtime("dock-agent"));
	assert(is_known_runtime("tinygpu"));
	assert(!is_known_runtime("core"));
	assert(!is_known_runtime("unknown-stack"));

	InstallPaths paths = make_fake_installed_paths("/opt/cinder");
	InstallManifest m;
	m.version      = "0.2.0";
	m.installed_at = "2026-12-01T00:00:00Z";
	m.source_root  = "/src/cinder";
	m.runtimes.push_back(RuntimeRecord{"core", "0.2.0", {"bin/cinder"}});
	m.runtimes.push_back(RuntimeRecord{"radv", "0.2.0", {"lib/libvulkan_radeon.dylib"}});

	const std::string json_str = format_runtime_list_json(paths, &m);
	cinder::JsonValue parsed;
	assert(cinder::json_parse(json_str, parsed) == 0);
	assert(parsed.find("prefix")->as_string() == "/opt/cinder");
	assert(parsed.find("manifest_present")->as_bool() == true);
	const auto &rts = parsed.find("runtimes")->as_array();
	assert(rts.size() == 8u); /* core + 7 optional */

	bool saw_radv_installed = false;
	bool saw_hsa_uninstalled = false;
	for (const auto &item : rts) {
		const std::string name = item.find("name")->as_string();
		if (name == "radv" && item.find("installed")->as_bool())
			saw_radv_installed = true;
		if (name == "hsa" && !item.find("installed")->as_bool())
			saw_hsa_uninstalled = true;
	}
	assert(saw_radv_installed && saw_hsa_uninstalled);

	const std::string txt = format_runtime_list_text(paths, &m);
	assert(txt.find("radv") != std::string::npos);
	assert(txt.find("installed (0.2.0)") != std::string::npos);
	assert(txt.find("not installed") != std::string::npos);

	std::printf("  [PASS] runtime catalog & list JSON/text formatting\n");
}

void test_runtime_remove_and_path_traversal()
{
	const std::string tmp = make_temp_dir("rt");
	const std::string prefix = tmp + "/prefix";
	assert(::mkdir(prefix.c_str(), 0755) == 0);
	assert(::mkdir((prefix + "/lib").c_str(), 0755) == 0);
	assert(::mkdir((prefix + "/share").c_str(), 0755) == 0);
	assert(::mkdir((prefix + "/share/cinder").c_str(), 0755) == 0);
	assert(::mkdir((prefix + "/share/vulkan").c_str(), 0755) == 0);
	assert(::mkdir((prefix + "/share/vulkan/icd.d").c_str(), 0755) == 0);

	/* Outside sentinel file that MUST NOT be deleted by path traversal attempts */
	const std::string outside_victim = tmp + "/victim.txt";
	touch_file(outside_victim, "do-not-delete\n");

	/* Stage files for hip + radv with a shared dylib */
	touch_file(prefix + "/lib/libvulkan_radeon.dylib");
	touch_file(prefix + "/lib/libmlg_drm.dylib");
	touch_file(prefix + "/lib/libamdhip64.dylib");
	touch_file(prefix + "/share/vulkan/icd.d/radeon_icd.json");

	const std::string manifest_path = prefix + "/share/cinder/install.json";
	InstallManifest m;
	m.version      = "0.2.0";
	m.installed_at = "2026-12-01T00:00:00Z";
	m.runtimes.push_back(RuntimeRecord{"core", "0.2.0", {"bin/cinder"}});
	m.runtimes.push_back(RuntimeRecord{"hip",  "0.2.0", {"lib/libamdhip64.dylib", "lib/libmlg_drm.dylib"}});
	m.runtimes.push_back(RuntimeRecord{"radv", "0.2.0", {
		"lib/libvulkan_radeon.dylib",
		"lib/libmlg_drm.dylib",
		"share/vulkan/icd.d/radeon_icd.json",
	}});
	std::string err;
	assert(save_install_manifest(manifest_path, m, &err) == 0);

	/* 1. Removing core or unknown runtime is rejected */
	assert(remove_runtime_from_prefix(prefix, manifest_path, "core", &err) == -EINVAL);
	assert(remove_runtime_from_prefix(prefix, manifest_path, "bogus", &err) == -EINVAL);

	/* 2. Clean removal of radv deletes radv-only files, prunes empty icd.d, preserves shared libmlg_drm.dylib */
	assert(remove_runtime_from_prefix(prefix, manifest_path, "radv", &err) == 0);
	assert(!exists_path(prefix + "/lib/libvulkan_radeon.dylib"));
	assert(!exists_path(prefix + "/share/vulkan/icd.d/radeon_icd.json"));
	assert(!exists_path(prefix + "/share/vulkan/icd.d"));
	assert(exists_path(prefix + "/lib/libmlg_drm.dylib"));
	assert(exists_path(prefix + "/lib/libamdhip64.dylib"));

	InstallManifest after_radv;
	assert(load_install_manifest(manifest_path, after_radv, &err) == 0);
	assert(after_radv.runtimes.size() == 2u); /* core + hip */

	/* 3. Removing already-removed radv returns -ENOENT */
	assert(remove_runtime_from_prefix(prefix, manifest_path, "radv", &err) == -ENOENT);

	/* 4. Path traversal in manifest (../victim.txt) rejects BEFORE deleting anything */
	touch_file(prefix + "/lib/libhsa_legit.dylib");
	after_radv.runtimes.push_back(RuntimeRecord{"hsa", "0.2.0", {
		"lib/libhsa_legit.dylib",
		"../victim.txt",
	}});
	assert(save_install_manifest(manifest_path, after_radv, &err) == 0);
	assert(remove_runtime_from_prefix(prefix, manifest_path, "hsa", &err) == -EINVAL);
	assert(exists_path(outside_victim));
	assert(exists_path(prefix + "/lib/libhsa_legit.dylib"));

	/* 5. Absolute path in manifest (/tmp/...) rejects BEFORE deleting anything */
	after_radv.runtimes.back().files = {"lib/libhsa_legit.dylib", outside_victim};
	assert(save_install_manifest(manifest_path, after_radv, &err) == 0);
	assert(remove_runtime_from_prefix(prefix, manifest_path, "hsa", &err) == -EINVAL);
	assert(exists_path(outside_victim));
	assert(exists_path(prefix + "/lib/libhsa_legit.dylib"));

	/* 6. Reject intermediate symlink directory escaping prefix */
	{
		const std::string outside_dir = tmp + "/outside_target";
		assert(::mkdir(outside_dir.c_str(), 0755) == 0);
		const std::string outside_file = outside_dir + "/keep.txt";
		touch_file(outside_file, "preserve-me");
		assert(::symlink(outside_dir.c_str(), (prefix + "/escape_link").c_str()) == 0);

		InstallManifest sym_m;
		sym_m.version = "0.1.0-test";
		sym_m.runtimes.push_back(RuntimeRecord{"hsa", "0.1.0-test", {"escape_link/keep.txt"}});
		const std::string sym_manifest = prefix + "/share/cinder/sym_install.json";
		assert(save_install_manifest(sym_manifest, sym_m, &err) == 0);

		assert(remove_runtime_from_prefix(prefix, sym_manifest, "hsa", &err) == -EPERM);
		assert(exists_path(outside_file));
	}

	rm_rf(tmp);
	std::printf("  [PASS] runtime removal, shared-file preservation & path-traversal rejection\n");
}

/* Restores an environment variable (or its absence) when the scope ends. */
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

/* Runs fn() while capturing everything it writes to stdout. */
template <typename Fn>
std::string capture_stdout(Fn &&fn)
{
	char tmpl[] = "/tmp/cinder_svcrt_test_out_XXXXXX";
	const int fd = ::mkstemp(tmpl);
	assert(fd >= 0);
	std::fflush(stdout);
	const int saved = ::dup(STDOUT_FILENO);
	assert(saved >= 0);
	assert(::dup2(fd, STDOUT_FILENO) >= 0);
	fn();
	std::fflush(stdout);
	assert(::dup2(saved, STDOUT_FILENO) >= 0);
	::close(saved);
	::close(fd);
	std::ifstream ifs(tmpl);
	std::stringstream ss;
	ss << ifs.rdbuf();
	::unlink(tmpl);
	return ss.str();
}

void write_exec_script(const std::string &path, const char *body)
{
	touch_file(path, std::string("#!/bin/sh\n") + body + "\n");
	assert(::chmod(path.c_str(), 0755) == 0);
}

void test_service_plist_environment_and_path()
{
	const InstallPaths paths = make_fake_installed_paths("/opt/cinder");
	const std::string logs_dir = "/tmp/CinderLogs";
	ServiceInstallConfig cfg;
	cfg.socket_path = "/tmp/cinderd.sock";
	cfg.server_kind = ServiceServerKind::CinderServe;
	cfg.model_path  = "/models/m.gguf";

	/* LaunchAgent PATH: custom Homebrew prefix and the Cinder bin dir are searched. */
	{
		EnvGuard brew("HOMEBREW_PREFIX", "/custom/brew/");
		const std::string pd = render_cinderd_plist(paths, cfg, logs_dir);
		assert(pd.find("/custom/brew/bin:/opt/homebrew/bin:/usr/local/bin:/opt/cinder/bin:/usr/bin") != std::string::npos);
	}
	{
		EnvGuard brew("HOMEBREW_PREFIX", nullptr);
		const std::string pd = render_cinderd_plist(paths, cfg, logs_dir);
		assert(pd.find("<string>/opt/homebrew/bin:/usr/local/bin:/opt/cinder/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>") !=
		       std::string::npos);
	}

	/* Config-location overrides reach the daemon, which reads power.json itself. */
	{
		EnvGuard pc("CINDER_POWER_CONFIG", "/etc/cinder/power.json");
		EnvGuard xdg("XDG_CONFIG_HOME", "/srv/test/.xdg");
		const std::string pd = render_cinderd_plist(paths, cfg, logs_dir);
		assert(pd.find("<key>CINDER_POWER_CONFIG</key>") != std::string::npos);
		assert(pd.find("<string>/etc/cinder/power.json</string>") != std::string::npos);
		assert(pd.find("<key>XDG_CONFIG_HOME</key>") != std::string::npos);
		assert(pd.find("<string>/srv/test/.xdg</string>") != std::string::npos);
	}
	{
		EnvGuard pc("CINDER_POWER_CONFIG", "");
		EnvGuard xdg("XDG_CONFIG_HOME", nullptr);
		const std::string pd = render_cinderd_plist(paths, cfg, logs_dir);
		assert(pd.find("CINDER_POWER_CONFIG") == std::string::npos);
		assert(pd.find("XDG_CONFIG_HOME") == std::string::npos);
	}

	/* Metalscope state dir follows the managed server. */
	{
		EnvGuard sd("CINDER_SCOPE_DIR", "/srv/test/scope-state");
		const std::string ps = render_cinder_serve_plist(paths, cfg, logs_dir);
		assert(ps.find("<key>CINDER_SCOPE_DIR</key>") != std::string::npos);
		assert(ps.find("<string>/srv/test/scope-state</string>") != std::string::npos);
	}
	{
		EnvGuard sd("CINDER_SCOPE_DIR", nullptr);
		assert(render_cinder_serve_plist(paths, cfg, logs_dir).find("CINDER_SCOPE_DIR") == std::string::npos);
	}
	std::printf("  [PASS] LaunchAgent PATH and config environment forwarding\n");
}

void test_dock_agent_python_selection()
{
	const std::string tmp = make_temp_dir("py");
	assert(::mkdir((tmp + "/brew").c_str(), 0755) == 0);
	assert(::mkdir((tmp + "/brew/bin").c_str(), 0755) == 0);
	write_exec_script(tmp + "/brew/bin/python3", "exit 0");
	write_exec_script(tmp + "/broken-python", "exit 1");
	write_exec_script(tmp + "/good-python", "exit 0");

	const InstallPaths paths = make_fake_installed_paths("/opt/cinder");
	ServiceInstallConfig cfg;
	cfg.dock_host = "http://dock.local";

	{
		/* CINDER_PYTHON wins when it runs. */
		EnvGuard py("CINDER_PYTHON", (tmp + "/good-python").c_str());
		EnvGuard brew("HOMEBREW_PREFIX", (tmp + "/brew").c_str());
		const std::string p = render_dock_agent_plist(paths, cfg, "/tmp/CinderLogs");
		assert(p.find("<string>" + tmp + "/good-python</string>") != std::string::npos);
	}
	{
		/* A candidate that exists but does not run is skipped for the next working one. */
		EnvGuard py("CINDER_PYTHON", (tmp + "/broken-python").c_str());
		EnvGuard brew("HOMEBREW_PREFIX", (tmp + "/brew").c_str());
		const std::string p = render_dock_agent_plist(paths, cfg, "/tmp/CinderLogs");
		assert(p.find("<string>" + tmp + "/brew/bin/python3</string>") != std::string::npos);
		assert(p.find(tmp + "/broken-python") == std::string::npos);
	}
	rm_rf(tmp);
	std::printf("  [PASS] dock-agent python3 selection skips non-running candidates\n");
}

void test_in_tree_runtime_manages_install_prefix()
{
	const std::string tmp    = make_temp_dir("intree");
	const std::string prefix = tmp + "/home-prefix";
	assert(::mkdir(prefix.c_str(), 0755) == 0);
	assert(::mkdir((prefix + "/lib").c_str(), 0755) == 0);
	assert(::mkdir((prefix + "/share").c_str(), 0755) == 0);
	assert(::mkdir((prefix + "/share/cinder").c_str(), 0755) == 0);
	touch_file(prefix + "/lib/libhsa-runtime64.dylib");

	InstallManifest m;
	m.version = "0.2.0";
	m.runtimes.push_back(RuntimeRecord{"core", "0.2.0", {"bin/cinder"}});
	m.runtimes.push_back(RuntimeRecord{"hsa", "0.2.0", {"lib/libhsa-runtime64.dylib"}});
	std::string err;
	assert(save_install_manifest(prefix + "/share/cinder/install.json", m, &err) == 0);

	/* In-tree layout: <repo>/build has no manifest of its own. */
	InstallPaths paths;
	paths.mode          = LayoutMode::InTree;
	paths.root          = tmp + "/repo";
	paths.bin_dir       = tmp + "/repo/build";
	paths.libexec_dir   = tmp + "/repo/build";
	paths.lib_dir       = tmp + "/repo/build";
	paths.share_dir     = tmp + "/repo/build";
	paths.manifest_path = tmp + "/repo/build/install.json";

	EnvGuard home("CINDER_HOME", prefix.c_str());

	const std::string listed = capture_stdout([&] { assert(cmd_runtime(paths, {"list", "--json"}) == 0); });
	cinder::JsonValue parsed;
	assert(cinder::json_parse(listed, parsed) == 0);
	assert(parsed.find("prefix")->as_string() == prefix);
	assert(parsed.find("manifest_present")->as_bool(false));
	bool hsa_installed = false;
	for (const auto &r : parsed.find("runtimes")->as_array()) {
		if (r.find("name")->as_string() == "hsa")
			hsa_installed = r.find("installed")->as_bool(false);
	}
	assert(hsa_installed);

	const std::string removed = capture_stdout([&] { assert(cmd_runtime(paths, {"remove", "hsa"}) == 0); });
	assert(removed.find(prefix) != std::string::npos);
	assert(!exists_path(prefix + "/lib/libhsa-runtime64.dylib"));
	InstallManifest after;
	assert(load_install_manifest(prefix + "/share/cinder/install.json", after, &err) == 0);
	assert(after.runtimes.size() == 1u);

	rm_rf(tmp);
	std::printf("  [PASS] in-tree `runtime list|remove` target the CINDER_HOME install prefix\n");
}

void test_stable_homebrew_opt_paths_in_plists()
{
	const std::string tmp = make_temp_dir("brew");
	const std::string cellar = tmp + "/Cellar/cinder/1.2.3";
	for (const char *d : {"/Cellar", "/Cellar/cinder", "/Cellar/cinder/1.2.3", "/Cellar/cinder/1.2.3/bin",
			      "/Cellar/cinder/1.2.3/libexec", "/Cellar/cinder/1.2.3/libexec/cinder",
			      "/Cellar/cinder/1.2.3/share", "/Cellar/cinder/1.2.3/share/cinder", "/opt"})
		assert(::mkdir((tmp + d).c_str(), 0755) == 0);
	assert(::symlink("../Cellar/cinder/1.2.3", (tmp + "/opt/cinder").c_str()) == 0);

	ServiceInstallConfig cfg;
	cfg.socket_path = "/tmp/cinderd.sock";
	const std::string logs_dir = "/tmp/CinderLogs";
	const std::string stable = tmp + "/opt/cinder";

	/* Cellar-rooted layout is rewritten onto opt/ in every rendered plist. */
	const InstallPaths cellar_paths = make_fake_installed_paths(cellar);
	const InstallPaths resolved = resolve_stable_service_paths(cellar_paths);
	assert(resolved.root == stable);
	assert(resolved.bin_dir == stable + "/bin");
	assert(resolved.libexec_dir == stable + "/libexec/cinder");
	assert(resolved.exe_path == stable + "/bin/cinder");
	assert(resolved.manifest_path == stable + "/share/cinder/install.json");
	assert(resolved.rocm_sysroot == stable + "/share/cinder/rocm-sysroot/opt/rocm-7.0.0");

	const std::string p_cinderd = render_cinderd_plist(cellar_paths, cfg, logs_dir);
	assert(p_cinderd.find("<string>" + stable + "/libexec/cinder/cinderd</string>") != std::string::npos);
	assert(p_cinderd.find("<string>" + stable + "</string>") != std::string::npos);
	assert(p_cinderd.find("/Cellar/") == std::string::npos);

	ServiceInstallConfig scfg = cfg;
	scfg.model_path   = "/models/m.gguf";
	scfg.serve_mode   = "single-hip";
	scfg.server_kind  = ServiceServerKind::CinderServe;
	scfg.listen_host  = "127.0.0.1";
	scfg.listen_port  = 8080;
	scfg.dock_host    = "http://dock.example";
	const std::string p_serve = render_cinder_serve_plist(cellar_paths, scfg, logs_dir);
	assert(p_serve.find("<string>" + stable + "/bin/cinder</string>") != std::string::npos);
	assert(p_serve.find("/Cellar/") == std::string::npos);
	const std::string p_loom = render_loom_serve_plist(cellar_paths, scfg, logs_dir);
	assert(p_loom.find("<string>" + stable + "/libexec/cinder/loom-serve</string>") != std::string::npos);
	assert(p_loom.find("/Cellar/") == std::string::npos);
	const std::string p_dock = render_dock_agent_plist(cellar_paths, scfg, logs_dir);
	assert(p_dock.find("<string>" + stable + "/libexec/cinder/cinder_dock_agent.py</string>") != std::string::npos);
	assert(p_dock.find("/Cellar/") == std::string::npos);

	/* opt/ pointing at a different version (upgrade in flight) must not be used. */
	assert(::mkdir((tmp + "/Cellar/cinder/1.2.4").c_str(), 0755) == 0);
	assert(::unlink((tmp + "/opt/cinder").c_str()) == 0);
	assert(::symlink("../Cellar/cinder/1.2.4", (tmp + "/opt/cinder").c_str()) == 0);
	assert(resolve_stable_service_paths(cellar_paths).root == cellar);
	assert(render_cinderd_plist(cellar_paths, cfg, logs_dir).find(cellar + "/libexec/cinder/cinderd") != std::string::npos);

	/* Missing opt/ entry leaves paths untouched. */
	assert(::unlink((tmp + "/opt/cinder").c_str()) == 0);
	assert(resolve_stable_service_paths(cellar_paths).root == cellar);

	/* <prefix>/Cellar/<formula>/<ver>/libexec root maps to opt/<formula>/libexec. */
	assert(::mkdir((tmp + "/Cellar/cinder/1.2.4/libexec").c_str(), 0755) == 0);
	assert(::symlink("../Cellar/cinder/1.2.4", (tmp + "/opt/cinder").c_str()) == 0);
	InstallPaths libexec_paths = make_fake_installed_paths(tmp + "/Cellar/cinder/1.2.4/libexec");
	const InstallPaths libexec_resolved = resolve_stable_service_paths(libexec_paths);
	assert(libexec_resolved.root == tmp + "/opt/cinder/libexec");
	assert(libexec_resolved.libexec_dir == tmp + "/opt/cinder/libexec/libexec/cinder");

	/* Non-Cellar installed prefixes and in-tree layouts are never rewritten. */
	const InstallPaths plain = make_fake_installed_paths("/opt/cinder");
	assert(resolve_stable_service_paths(plain).root == "/opt/cinder");
	InstallPaths tree = cellar_paths;
	tree.mode = LayoutMode::InTree;
	assert(resolve_stable_service_paths(tree).root == cellar);

	rm_rf(tmp);
	std::printf("  [PASS] stable Homebrew opt/ paths in LaunchAgent plists\n");
}

/* Runs fn() while capturing everything it writes to stderr. */
template <typename Fn>
std::string capture_stderr(Fn &&fn)
{
	char tmpl[] = "/tmp/cinder_svcrt_test_err_XXXXXX";
	const int fd = ::mkstemp(tmpl);
	assert(fd >= 0);
	std::fflush(stderr);
	const int saved = ::dup(STDERR_FILENO);
	assert(saved >= 0);
	assert(::dup2(fd, STDERR_FILENO) >= 0);
	fn();
	std::fflush(stderr);
	assert(::dup2(saved, STDERR_FILENO) >= 0);
	::close(saved);
	::close(fd);
	std::ifstream ifs(tmpl);
	std::stringstream ss;
	ss << ifs.rdbuf();
	::unlink(tmpl);
	return ss.str();
}

size_t dir_entry_count(const std::string &dir)
{
	size_t n = 0u;
	DIR *dp = ::opendir(dir.c_str());
	assert(dp != nullptr);
	while (struct dirent *ent = ::readdir(dp)) {
		if (std::string(ent->d_name) != "." && std::string(ent->d_name) != "..")
			++n;
	}
	::closedir(dp);
	return n;
}

/* Creates <app>/Contents/MacOS/TinyGPU as a script that records any invocation in `marker`. */
void make_fake_tinygpu_app(const std::string &app, const std::string &marker)
{
	assert(::mkdir(app.substr(0u, app.rfind('/')).c_str(), 0755) == 0 || errno == EEXIST);
	for (const char *d : {"", "/Contents", "/Contents/MacOS"})
		assert(::mkdir((app + d).c_str(), 0755) == 0 || errno == EEXIST);
	write_exec_script(app + "/Contents/MacOS/TinyGPU", ("echo \"$@\" >> '" + marker + "'\nexit 0").c_str());
}

bool runtime_row_installed(const std::string &json_str, const char *name)
{
	cinder::JsonValue parsed;
	assert(cinder::json_parse(json_str, parsed) == 0);
	for (const auto &r : parsed.find("runtimes")->as_array()) {
		if (r.find("name")->as_string() == name)
			return r.find("installed")->as_bool(false);
	}
	assert(!"runtime row missing");
	return false;
}

void test_tinygpu_runtime_list_and_idempotent_install()
{
	const std::string tmp    = make_temp_dir("tgpu");
	const std::string prefix = tmp + "/prefix"; /* installed layout with no manifest and no source tree */
	assert(::mkdir(prefix.c_str(), 0755) == 0);
	const InstallPaths paths = make_fake_installed_paths(prefix);
	const std::string app    = tmp + "/apps/TinyGPU.app";
	const std::string marker = tmp + "/tinygpu-invoked";

	EnvGuard url("CINDER_TINYGPU_ZIP_URL", "file:///nonexistent/TinyGPU.zip"); /* any download would fail */
	EnvGuard tdir("TMPDIR", tmp.c_str());

	/* Not installed: reported absent from list without install.json. */
	{
		EnvGuard env("CINDER_TINYGPU_APP", app.c_str());
		assert(!runtime_row_installed(format_runtime_list_json(paths, nullptr), "tinygpu"));
		assert(format_runtime_list_text(paths, nullptr).find("tinygpu       not installed") != std::string::npos);
	}

	make_fake_tinygpu_app(app, marker);

	/* Installed: detected from the app executable, via bundle path or executable path. */
	for (const std::string &env_val : {app, app + "/", app + "/Contents/MacOS/TinyGPU"}) {
		EnvGuard env("CINDER_TINYGPU_APP", env_val.c_str());
		assert(runtime_row_installed(format_runtime_list_json(paths, nullptr), "tinygpu"));
		assert(format_runtime_list_text(paths, nullptr).find("tinygpu       installed") != std::string::npos);
	}

	/* Invalid CINDER_TINYGPU_APP never reports installed and install refuses it. */
	{
		EnvGuard env("CINDER_TINYGPU_APP", "/Contents/MacOS/TinyGPU");
		assert(!runtime_row_installed(format_runtime_list_json(paths, nullptr), "tinygpu"));
		std::string rc_err = capture_stderr([&] { assert(cmd_runtime(paths, {"install", "tinygpu"}) == 1); });
		assert(rc_err.find("CINDER_TINYGPU_APP") != std::string::npos);
	}

	/* Already installed: succeeds without a source tree, download, or running the app. */
	{
		EnvGuard env("CINDER_TINYGPU_APP", app.c_str());
		const std::string out = capture_stdout([&] { assert(cmd_runtime(paths, {"install", "tinygpu"}) == 0); });
		assert(out.find("already present") != std::string::npos);
		assert(!exists_path(marker));

		/* tinygpu is installed first; the remaining runtime then needs the (absent) source tree. */
		std::string err = capture_stderr([&] {
			capture_stdout([&] { assert(cmd_runtime(paths, {"install", "tinygpu", "hsa"}) == 1); });
		});
		assert(err.find("source tree not found") != std::string::npos);
		assert(!exists_path(marker));

		/* A duplicated name installs (here: detects) TinyGPU exactly once. */
		const std::string dup_out = capture_stdout([&] {
			assert(cmd_runtime(paths, {"install", "tinygpu", "tinygpu"}) == 0);
		});
		const size_t first = dup_out.find("already present");
		assert(first != std::string::npos);
		assert(dup_out.find("already present", first + 1u) == std::string::npos);
		assert(!exists_path(marker));
	}

	rm_rf(tmp);
	std::printf("  [PASS] tinygpu in runtime list; install is idempotent and needs no source tree\n");
}

/* Relative and dash-prefixed CINDER_TINYGPU_APP values would be parsed as options by ditto/codesign. */
void test_tinygpu_rejects_relative_and_dash_app_paths()
{
	const std::string tmp    = make_temp_dir("tgrel");
	const std::string marker = tmp + "/tinygpu-invoked";
	const std::string prefix = tmp + "/prefix";
	assert(::mkdir(prefix.c_str(), 0755) == 0);
	const InstallPaths paths = make_fake_installed_paths(prefix);
	EnvGuard url("CINDER_TINYGPU_ZIP_URL", "file:///nonexistent/TinyGPU.zip");
	EnvGuard tdir("TMPDIR", tmp.c_str());

	/* A relative bundle that really exists under cwd must still not count as installed. */
	char cwd[PATH_MAX];
	assert(::getcwd(cwd, sizeof(cwd)) != nullptr);
	assert(::chdir(tmp.c_str()) == 0);
	make_fake_tinygpu_app(tmp + "/rel/TinyGPU.app", marker);
	make_fake_tinygpu_app(tmp + "/-dash/TinyGPU.app", marker);

	for (const char *bad : {"rel/TinyGPU.app", "./rel/TinyGPU.app", "-dash/TinyGPU.app", "-xk", "--", "TinyGPU.app"}) {
		EnvGuard env("CINDER_TINYGPU_APP", bad);
		assert(!runtime_row_installed(format_runtime_list_json(paths, nullptr), "tinygpu"));
		std::string err = capture_stderr([&] {
			capture_stdout([&] { assert(cmd_runtime(paths, {"install", "tinygpu"}) == 1); });
		});
		assert(err.find("CINDER_TINYGPU_APP") != std::string::npos);
	}
	assert(!exists_path(marker));

	assert(::chdir(cwd) == 0);
	rm_rf(tmp);
	std::printf("  [PASS] relative and dash-prefixed CINDER_TINYGPU_APP are rejected\n");
}

void test_tinygpu_install_rejects_tampered_zip()
{
	const std::string tmp    = make_temp_dir("tgzip");
	const std::string work   = tmp + "/work";
	const std::string tdir   = tmp + "/tmpdir";
	const std::string app    = tmp + "/apps/TinyGPU.app";
	const std::string marker = tmp + "/tinygpu-invoked";
	assert(::mkdir(work.c_str(), 0755) == 0);
	assert(::mkdir(tdir.c_str(), 0755) == 0);

	/* A well-formed TinyGPU.app zip whose digest is not the pinned one. */
	make_fake_tinygpu_app(work + "/TinyGPU.app", marker);
	const std::string zip = tmp + "/TinyGPU.zip";
	const std::string cmd = "/usr/bin/ditto -ck --keepParent '" + work + "/TinyGPU.app' '" + zip + "'";
	assert(std::system(cmd.c_str()) == 0);
	assert(exists_path(zip));

	const InstallPaths paths = make_fake_installed_paths(tmp + "/prefix");
	const std::string file_url = "file://" + zip;
	EnvGuard url("CINDER_TINYGPU_ZIP_URL", file_url.c_str());
	EnvGuard env("CINDER_TINYGPU_APP", app.c_str());
	EnvGuard td("TMPDIR", tdir.c_str());

	std::string err = capture_stderr([&] {
		capture_stdout([&] { assert(cmd_runtime(paths, {"install", "tinygpu"}) == 1); });
	});
	assert(err.find("SHA-256 mismatch") != std::string::npos);
	assert(err.find("0c47285e2232643210555cf30ce08289b9e55da261c300e0c82e8448a359a21f") != std::string::npos);
	assert(!exists_path(app));
	assert(!exists_path(marker));
	assert(dir_entry_count(tdir) == 0u); /* private temp dir removed on the failure path */

	/* A download failure also leaves nothing behind. */
	{
		EnvGuard bad("CINDER_TINYGPU_ZIP_URL", ("file://" + tmp + "/missing.zip").c_str());
		std::string derr = capture_stderr([&] {
			capture_stdout([&] { assert(cmd_runtime(paths, {"install", "tinygpu"}) == 1); });
		});
		assert(derr.find("download") != std::string::npos);
		assert(!exists_path(app));
		assert(dir_entry_count(tdir) == 0u);
	}

	rm_rf(tmp);
	std::printf("  [PASS] tinygpu install rejects tampered zip (SHA-256) and leaks no temp dirs\n");
}

void test_tinygpu_remove_is_manual_only()
{
	const std::string tmp    = make_temp_dir("tgrm");
	const std::string app    = tmp + "/apps/TinyGPU.app";
	const std::string marker = tmp + "/tinygpu-invoked";
	const std::string prefix = tmp + "/prefix";
	assert(::mkdir(prefix.c_str(), 0755) == 0);
	make_fake_tinygpu_app(app, marker);
	EnvGuard env("CINDER_TINYGPU_APP", app.c_str());
	const InstallPaths paths = make_fake_installed_paths(prefix);

	std::string err = capture_stderr([&] { assert(cmd_runtime(paths, {"remove", "tinygpu"}) == 1); });
	assert(err.find("System Settings") != std::string::npos);
	assert(err.find(app) != std::string::npos);
	assert(exists_path(app + "/Contents/MacOS/TinyGPU")); /* bundle untouched */
	assert(!exists_path(marker));                         /* nothing was executed */

	std::string rerr;
	assert(remove_runtime_from_prefix(prefix, paths.manifest_path, "tinygpu", &rerr) == -EPERM);
	assert(exists_path(app + "/Contents/MacOS/TinyGPU"));

	rm_rf(tmp);
	std::printf("  [PASS] `runtime remove tinygpu` prints manual instructions and removes nothing\n");
}

void test_runtime_remove_validates_all_names_first()
{
	const std::string tmp    = make_temp_dir("rmmix");
	const std::string prefix = tmp + "/prefix";
	assert(::mkdir(prefix.c_str(), 0755) == 0);
	assert(::mkdir((prefix + "/lib").c_str(), 0755) == 0);
	assert(::mkdir((prefix + "/share").c_str(), 0755) == 0);
	assert(::mkdir((prefix + "/share/cinder").c_str(), 0755) == 0);
	touch_file(prefix + "/lib/libhsa-runtime64.dylib");

	InstallManifest m;
	m.version = "0.2.0";
	m.runtimes.push_back(RuntimeRecord{"core", "0.2.0", {"bin/cinder"}});
	m.runtimes.push_back(RuntimeRecord{"hsa", "0.2.0", {"lib/libhsa-runtime64.dylib"}});
	std::string err;
	const std::string manifest_path = prefix + "/share/cinder/install.json";
	assert(save_install_manifest(manifest_path, m, &err) == 0);

	InstallPaths paths = make_fake_installed_paths(prefix);
	paths.manifest_path = manifest_path;

	for (const std::vector<std::string> &bad : {std::vector<std::string>{"remove", "hsa", "tinygpu"},
						    std::vector<std::string>{"remove", "hsa", "core"},
						    std::vector<std::string>{"remove", "hsa", "bogus"}}) {
		std::string e = capture_stderr([&] { assert(cmd_runtime(paths, bad) == 1); });
		assert(e.find("cinder runtime remove:") != std::string::npos);
		assert(exists_path(prefix + "/lib/libhsa-runtime64.dylib"));
		InstallManifest after;
		assert(load_install_manifest(manifest_path, after, &err) == 0);
		assert(after.runtimes.size() == 2u);
	}

	rm_rf(tmp);
	std::printf("  [PASS] `runtime remove` rejects the whole invocation before removing anything\n");
}

} /* namespace */

int main()
{
	std::printf("=== test_cinder_service_runtime ===\n");
	test_xml_escape();
	test_volumes_warning_detection();
	test_plist_renderers();
	test_service_install_arg_parsing();
	test_runtime_catalog_and_list();
	test_runtime_remove_and_path_traversal();
	test_stable_homebrew_opt_paths_in_plists();
	test_service_plist_environment_and_path();
	test_dock_agent_python_selection();
	test_in_tree_runtime_manages_install_prefix();
	test_tinygpu_runtime_list_and_idempotent_install();
	test_tinygpu_rejects_relative_and_dash_app_paths();
	test_tinygpu_install_rejects_tampered_zip();
	test_tinygpu_remove_is_manual_only();
	test_runtime_remove_validates_all_names_first();
	std::printf("=== ALL test_cinder_service_runtime PASSED ===\n");
	return 0;
}
