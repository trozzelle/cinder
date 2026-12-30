/*
 * Cinder CLI unit tests: tests/test_cinder_service_runtime.cpp
 *
 * Offline, zero-GPU verification of native launchd plist rendering,
 * XML escaping, /Volumes/ warning detection, service install argument parsing,
 * Homebrew opt/ stable path rewriting, and dock-agent python3 selection.
 */

#include "cli/cinder_paths.h"
#include "cli/cinder_service.h"
#include "base/log.h"

#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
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

void write_exec_script(const std::string &path, const char *body)
{
	touch_file(path, std::string("#!/bin/sh\n") + body + "\n");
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
	cfg.socket_path        = "/tmp/macrdnad.sock";
	cfg.server_kind        = ServiceServerKind::CinderServe;
	cfg.model_path         = "/Volumes/Fast&Big/Model<1>.gguf";
	cfg.serve_mode         = "layer-split";
	cfg.listen_host        = "127.0.0.1";
	cfg.listen_port        = 18080u;
	cfg.extra_server_args  = {"--context-len", "8192", "--kv-type", "q8_0"};
	cfg.dock_host          = "http://negent-dockr.local";
	cfg.dock_fallback_host = "http://192.168.1.50";
	cfg.dock_volume        = "/Volumes/Models";
	cfg.dock_interval      = 3u;

	EnvGuard st("CINDER_MACRDNA_STAT_BIN", "/opt/macrdna/bin/macrdna-stat");

	/* 1. com.cinder.serve (HIP mode waits on macrdnad via macrdna-stat) */
	const std::string p_serve = render_cinder_serve_plist(paths, cfg, logs_dir);
	assert(p_serve.find("<string>com.cinder.serve</string>") != std::string::npos);
	assert(p_serve.find("--socket &quot;$sock&quot; --json") != std::string::npos);
	assert(p_serve.find("<string>/opt/macrdna/bin/macrdna-stat</string>") != std::string::npos);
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
	assert(p_serve.find("<key>MACRDNA_SOCKET</key>") != std::string::npos);
	assert(p_serve.find("<string>/tmp/macrdnad.sock</string>") != std::string::npos);
	assert(p_serve.find("<string>/tmp/CinderLogs/cinder-serve.log</string>") != std::string::npos);
	/* launchd restarts the server when its GPU watchdog trips and exits. */
	assert(p_serve.find("<string>--gpu-watchdog-exit</string>") != std::string::npos);

	/* The caller's own watchdog choice is never overridden. */
	for (const std::vector<std::string> &extra :
	     {std::vector<std::string>{"--no-gpu-watchdog-exit"},
	      std::vector<std::string>{"--gpu-watchdog-exit"},
	      std::vector<std::string>{"--gpu-watchdog-sec", "0"}}) {
		ServiceInstallConfig wd_cfg = cfg;
		wd_cfg.extra_server_args = extra;
		const std::string p_wd = render_cinder_serve_plist(paths, wd_cfg, logs_dir);
		size_t exits = 0u;
		for (size_t pos = p_wd.find("<string>--gpu-watchdog-exit</string>");
		     pos != std::string::npos;
		     pos = p_wd.find("<string>--gpu-watchdog-exit</string>", pos + 1u))
			++exits;
		assert(exits == (extra[0] == "--gpu-watchdog-exit" ? 1u : 0u));
	}
	{
		ServiceInstallConfig wd_cfg = cfg;
		wd_cfg.extra_server_args = {"--gpu-watchdog-sec", "30"};
		assert(render_cinder_serve_plist(paths, wd_cfg, logs_dir)
		               .find("<string>--gpu-watchdog-exit</string>") != std::string::npos);
	}

	/* 1b. com.cinder.serve in Metal-only mode invokes cinder-serve directly without waiting on macrdnad */
	ServiceInstallConfig metal_cfg = cfg;
	metal_cfg.serve_mode = "single-metal";
	const std::string p_serve_metal = render_cinder_serve_plist(paths, metal_cfg, logs_dir);
	assert(p_serve_metal.find("--socket &quot;$sock&quot; --json") == std::string::npos);
	assert(p_serve_metal.find("<string>/opt/cinder/libexec/cinder/cinder-serve</string>") != std::string::npos);

	/* 2. com.cinder.dock-agent */
	const std::string p_dock = render_dock_agent_plist(paths, cfg, logs_dir);
	assert(p_dock.find("<string>com.cinder.dock-agent</string>") != std::string::npos);
	assert(p_dock.find("<string>/opt/cinder/libexec/cinder/cinder_dock_agent.py</string>") != std::string::npos);
	assert(p_dock.find("<string>http://negent-dockr.local</string>") != std::string::npos);
	assert(p_dock.find("<string>--fallback-host</string>") != std::string::npos);
	assert(p_dock.find("<string>http://192.168.1.50</string>") != std::string::npos);
	assert(p_dock.find("<string>--volume</string>") != std::string::npos);
	assert(p_dock.find("<string>/Volumes/Models</string>") != std::string::npos);
	assert(p_dock.find("<string>--macrdna-stat</string>") != std::string::npos);
	assert(p_dock.find("<string>/opt/macrdna/bin/macrdna-stat</string>") != std::string::npos);
	assert(p_dock.find("<string>http://127.0.0.1:18080</string>") != std::string::npos);
	assert(p_dock.find("<string>Background</string>") != std::string::npos);
	assert(p_dock.find("<key>PYTHONUNBUFFERED</key>") != std::string::npos);
	assert(p_dock.find("<key>MACRDNA_SOCKET</key>") != std::string::npos);
	assert(p_dock.find("<string>/tmp/CinderLogs/dock-agent.log</string>") != std::string::npos);

	std::printf("  [PASS] com.cinder.serve and com.cinder.dock-agent launchd plist renderers\n");
}

void test_service_install_arg_parsing()
{
	std::string err;

	/* Empty args require --model (or --no-server + --dock-host) */
	{
		ServiceInstallConfig cfg;
		assert(parse_service_install_args({}, cfg, err) == -EINVAL);
		assert(err.find("--model") != std::string::npos);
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

	/* --no-server with --dock-host succeeds */
	{
		ServiceInstallConfig cfg;
		assert(parse_service_install_args({"--no-server", "--dock-host", "http://dock.local"}, cfg, err) == 0);
		assert(cfg.server_kind == ServiceServerKind::None);
		assert(cfg.dock_host == "http://dock.local");
	}

	/* --no-server without --dock-host fails */
	{
		ServiceInstallConfig cfg;
		assert(parse_service_install_args({"--no-server"}, cfg, err) == -EINVAL);
	}

	/* --socket=PATH accepted; empty --socket rejected */
	{
		ServiceInstallConfig cfg;
		assert(parse_service_install_args({"--socket=/tmp/custom.sock", "--model", "/tmp/m.gguf"}, cfg, err) == 0);
		assert(cfg.socket_path == "/tmp/custom.sock");
		assert(parse_service_install_args({"--socket=", "--model", "/tmp/m.gguf"}, cfg, err) == -EINVAL);
		assert(parse_service_install_args({"--socket", "", "--model", "/tmp/m.gguf"}, cfg, err) == -EINVAL);
	}

	/* Removed daemon/loom flags fail cleanly */
	{
		ServiceInstallConfig cfg;
		assert(parse_service_install_args({"--server", "loom-serve", "--model", "/tmp/m"}, cfg, err) == -EINVAL);
		assert(parse_service_install_args({"--slabs", "8", "--model", "/tmp/m"}, cfg, err) == -EINVAL);
		assert(parse_service_install_args({"--bogus-flag"}, cfg, err) == -EINVAL);
	}

	std::printf("  [PASS] service install argument parsing\n");
}

void test_service_plist_environment_and_path()
{
	const InstallPaths paths = make_fake_installed_paths("/opt/cinder");
	const std::string logs_dir = "/tmp/CinderLogs";
	ServiceInstallConfig cfg;
	cfg.socket_path = "/tmp/macrdnad.sock";
	cfg.server_kind = ServiceServerKind::CinderServe;
	cfg.model_path  = "/models/m.gguf";

	{
		EnvGuard brew("HOMEBREW_PREFIX", "/custom/brew/");
		const std::string ps = render_cinder_serve_plist(paths, cfg, logs_dir);
		assert(ps.find("/custom/brew/bin:/opt/homebrew/bin:/usr/local/bin:/opt/cinder/bin:") != std::string::npos);
	}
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
	{
		EnvGuard mh("MACRDNA_HOME", "/custom/macrdna-sdk");
		const std::string ps = render_cinder_serve_plist(paths, cfg, logs_dir);
		const std::string pd = render_dock_agent_plist(paths, cfg, logs_dir);
		assert(ps.find("<key>MACRDNA_HOME</key>") != std::string::npos);
		assert(ps.find("<string>/custom/macrdna-sdk</string>") != std::string::npos);
		assert(pd.find("<key>MACRDNA_HOME</key>") != std::string::npos);
		assert(pd.find("<string>/custom/macrdna-sdk</string>") != std::string::npos);
	}
	{
		EnvGuard mh("MACRDNA_HOME", nullptr);
		assert(render_cinder_serve_plist(paths, cfg, logs_dir).find("MACRDNA_HOME") == std::string::npos);
		assert(render_dock_agent_plist(paths, cfg, logs_dir).find("MACRDNA_HOME") == std::string::npos);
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
		EnvGuard py("CINDER_PYTHON", (tmp + "/good-python").c_str());
		EnvGuard brew("HOMEBREW_PREFIX", (tmp + "/brew").c_str());
		const std::string p = render_dock_agent_plist(paths, cfg, "/tmp/CinderLogs");
		assert(p.find("<string>" + tmp + "/good-python</string>") != std::string::npos);
	}
	{
		EnvGuard py("CINDER_PYTHON", (tmp + "/broken-python").c_str());
		EnvGuard brew("HOMEBREW_PREFIX", (tmp + "/brew").c_str());
		const std::string p = render_dock_agent_plist(paths, cfg, "/tmp/CinderLogs");
		assert(p.find("<string>" + tmp + "/brew/bin/python3</string>") != std::string::npos);
		assert(p.find(tmp + "/broken-python") == std::string::npos);
	}
	rm_rf(tmp);
	std::printf("  [PASS] dock-agent python3 selection skips non-running candidates\n");
}

void test_stable_homebrew_opt_paths_in_plists()
{
	const std::string tmp    = make_temp_dir("brew_plist");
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

	InstallPaths paths = resolve_install_paths_from_exe(cellar + "/bin/cinder");
	ServiceInstallConfig cfg;
	cfg.server_kind = ServiceServerKind::CinderServe;
	cfg.model_path  = "/models/m.gguf";
	cfg.serve_mode  = "single-metal";
	cfg.dock_host   = "http://dock.local";

	const std::string ps = render_cinder_serve_plist(paths, cfg, "/tmp/CinderLogs");
	const std::string pd = render_dock_agent_plist(paths, cfg, "/tmp/CinderLogs");
	const std::string stable_libexec = tmp + "/opt/cinder/libexec/libexec/cinder";
	assert(ps.find(stable_libexec + "/cinder-serve") != std::string::npos);
	assert(ps.find("Cellar/cinder/0.2.0") == std::string::npos);
	assert(pd.find(stable_libexec + "/cinder_dock_agent.py") != std::string::npos);
	assert(pd.find("Cellar/cinder/0.2.0") == std::string::npos);

	rm_rf(tmp);
	std::printf("  [PASS] Homebrew Cellar paths rewrite to opt/cinder in rendered plists\n");
}

} /* namespace */

int main()
{
	std::printf("=== test_cinder_service_runtime ===\n");
	test_xml_escape();
	test_volumes_warning_detection();
	test_plist_renderers();
	test_service_install_arg_parsing();
	test_service_plist_environment_and_path();
	test_dock_agent_python_selection();
	test_stable_homebrew_opt_paths_in_plists();

	/* cinder logs --server snapshot, JSON, and SSE follow mode */
	{
		InstallPaths empty_paths;
		assert(cmd_logs(empty_paths, {"--level", "info"}) == 2);
		assert(cmd_logs(empty_paths,
		                {"--server", "http://127.0.0.1:18080", "--level", "bogus"}) == 2);

		int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(lfd >= 0);
		int one = 1;
		(void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		sockaddr_in addr{};
		addr.sin_family = AF_INET;
		addr.sin_port = 0;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		assert(::bind(lfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
		assert(::listen(lfd, 8) == 0);
		socklen_t alen = sizeof(addr);
		assert(::getsockname(lfd, reinterpret_cast<sockaddr *>(&addr), &alen) == 0);
		const uint16_t port = ntohs(addr.sin_port);

		std::atomic<bool> stop_srv{false};
		std::string captured_target;
		std::string captured_auth;
		std::thread srv_thr([&]() {
			while (!stop_srv.load()) {
				int cfd = ::accept(lfd, nullptr, nullptr);
				if (cfd < 0)
					break;
				char buf[2048];
				ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
				if (n > 0) {
					std::string req(buf, static_cast<size_t>(n));
					const size_t sp1 = req.find(' ');
					const size_t sp2 = req.find(' ', sp1 + 1u);
					if (sp1 != std::string::npos && sp2 != std::string::npos)
						captured_target =
							req.substr(sp1 + 1u, sp2 - sp1 - 1u);
					const size_t auth_p = req.find("Authorization: ");
					if (auth_p != std::string::npos) {
						const size_t eol = req.find("\r\n", auth_p);
						captured_auth = req.substr(auth_p + 15u,
						                           eol - (auth_p + 15u));
					}
					cinder::log::LogRecord rec;
					rec.seq = 7u;
					rec.ts_ms = 1700000000000LL;
					rec.level = cinder::log::LogLevel::Info;
					rec.component = "server";
					rec.message = "cli_logs_probe";
					rec.model = "qwen";
					const std::string rj = cinder::log::format_record_json(rec);

					if (captured_target.rfind("/v1/logs/stream", 0u) == 0u) {
						const std::string frame =
							"id: 7\nevent: log\ndata: " + rj + "\n\n";
						char ch[32];
						std::snprintf(ch, sizeof(ch), "%zx\r\n",
						              frame.size());
						const std::string resp =
							"HTTP/1.1 200 OK\r\nContent-Type: "
							"text/event-stream\r\n"
							"Transfer-Encoding: chunked\r\nConnection: "
							"close\r\n\r\n" +
							std::string(ch) + frame + "\r\n0\r\n\r\n";
						(void)::send(cfd, resp.data(), resp.size(), 0);
					} else {
						const std::string body =
							"{\"records\":[" + rj +
							"],\"next_seq\":7,\"config\":{}}";
						const std::string resp =
							"HTTP/1.1 200 OK\r\nContent-Type: "
							"application/json\r\nContent-Length: " +
							std::to_string(body.size()) +
							"\r\nConnection: close\r\n\r\n" + body;
						(void)::send(cfd, resp.data(), resp.size(), 0);
					}
				}
				::close(cfd);
			}
		});

		const std::string url = "http://127.0.0.1:" + std::to_string(port);
		auto read_tmp = [](FILE *fp) {
			std::rewind(fp);
			std::string s;
			char buf[512];
			while (size_t k = std::fread(buf, 1u, sizeof(buf), fp))
				s.append(buf, k);
			return s;
		};

		/* Snapshot text mode + $CINDER_API_KEY fallback */
		{
			EnvGuard key_env("CINDER_API_KEY", "env-cli-key");
			FILE *fp = std::tmpfile();
			assert(fp != nullptr);
			assert(run_logs_server(url, "", "qwen", "info", "server", false, 50u, false,
			                       fp) == 0);
			const std::string out = read_tmp(fp);
			std::fclose(fp);
			assert(out.find("cli_logs_probe") != std::string::npos);
			assert(out.find("[server]") != std::string::npos);
			assert(captured_auth == "Bearer env-cli-key");
			assert(captured_target.find("limit=50") != std::string::npos);
			assert(captured_target.find("model=qwen") != std::string::npos);
			assert(captured_target.find("level=info") != std::string::npos);
			assert(captured_target.find("component=server") != std::string::npos);
		}

		/* Follow JSON mode */
		{
			FILE *fp = std::tmpfile();
			assert(fp != nullptr);
			assert(run_logs_server(url, "explicit-key", "", "", "", true, 200u, true,
			                       fp) == 0);
			const std::string out = read_tmp(fp);
			std::fclose(fp);
			assert(out.find("\"cli_logs_probe\"") != std::string::npos);
			assert(captured_auth == "Bearer explicit-key");
		}

		stop_srv.store(true);
		::shutdown(lfd, SHUT_RDWR);
		::close(lfd);
		srv_thr.join();
		std::printf("  [PASS] cinder logs --server snapshot, JSON, and SSE follow\n");
	}

	std::printf("=== ALL test_cinder_service_runtime PASSED ===\n");
	return 0;
}
