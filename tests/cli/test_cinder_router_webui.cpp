/*
 * Cinder: tests/cli/test_cinder_router_webui.cpp
 *
 * ASan/UBSan integration tests for embedded Web UI serving, CLI/TOML precedence,
 * atomic reload, and host UMA telemetry in CinderRouterServer.
 */

#include "base/json.h"
#include "base/webui_static.h"
#include "cli/cinder_router.h"
#include "cli/cinder_router_config.h"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{

using namespace cinder;
using namespace cinder::cli;

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

struct HttpResp {
	int status = 0;
	std::unordered_map<std::string, std::string> headers;
	std::string body;
};

HttpResp http_request(uint16_t port, const std::string &method, const std::string &path,
                      const std::string &body,
                      const std::vector<std::pair<std::string, std::string>> &extra_headers = {})
{
	HttpResp out;
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return out;

	struct timeval tv{};
	tv.tv_sec = 5;
	(void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(port);
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return out;
	}

	std::string req = method + " " + path +
	                  " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
	                  "\r\nConnection: close\r\n";
	for (const auto &kv : extra_headers)
		req += kv.first + ": " + kv.second + "\r\n";
	if (!body.empty())
		req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
	req += "\r\n" + body;

	size_t off = 0u;
	while (off < req.size()) {
		const ssize_t n = ::send(fd, req.data() + off, req.size() - off, 0);
		if (n <= 0)
			break;
		off += static_cast<size_t>(n);
	}

	std::string raw;
	char buf[4096];
	for (;;) {
		const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		raw.append(buf, static_cast<size_t>(n));
	}
	::close(fd);

	const size_t sep = raw.find("\r\n\r\n");
	if (sep == std::string::npos)
		return out;
	const std::string head = raw.substr(0u, sep);
	out.body = raw.substr(sep + 4u);

	size_t line_end = head.find("\r\n");
	const std::string status_line =
		(line_end == std::string::npos) ? head : head.substr(0u, line_end);
	const size_t sp1 = status_line.find(' ');
	if (sp1 != std::string::npos)
		out.status = std::atoi(status_line.c_str() + sp1 + 1u);

	size_t pos = (line_end == std::string::npos) ? head.size() : line_end + 2u;
	while (pos < head.size()) {
		size_t nl = head.find("\r\n", pos);
		if (nl == std::string::npos)
			nl = head.size();
		const std::string line = head.substr(pos, nl - pos);
		pos = nl + 2u;
		const size_t colon = line.find(':');
		if (colon == std::string::npos)
			continue;
		std::string k = line.substr(0u, colon);
		for (char &ch : k)
			ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
		size_t vstart = colon + 1u;
		while (vstart < line.size() && (line[vstart] == ' ' || line[vstart] == '\t'))
			vstart++;
		out.headers[k] = line.substr(vstart);
	}
	return out;
}

ChildProcessOps make_stub_ops()
{
	ChildProcessOps ops;
	ops.spawn_and_wait_ready = [](const RouterModelConfig &, const FitPlan &,
	                              const std::string &, uint16_t &, pid_t &,
	                              std::string &err) -> int {
		err = "stub ops do not spawn children";
		return -ENOTSUP;
	};
	ops.stop_and_reap = [](pid_t) {};
	ops.is_alive = [](pid_t) -> bool { return false; };
	ops.probe_hardware = []() -> HardwareProfile {
		HardwareProfile hw;
		hw.host_ram_bytes = 64ull * 1024ull * 1024ull * 1024ull;
		hw.metal_working_set_bytes = 48ull * 1024ull * 1024ull * 1024ull;
		return hw;
	};
	ops.inspect_model = [](const std::string &, KvCacheType, KvCacheType, ModelFootprint &,
	                       std::string *err) -> int {
		if (err)
			*err = "stub ops do not inspect models";
		return -ENOTSUP;
	};
	return ops;
}

bool test_webui_static_toml_cli_auth_reload_and_uma()
{
	/* 1. CLI flag parsing for --ui-dir and --no-ui */
	{
		RouterCliOverrides ov;
		std::string err;
		const int rc = parse_router_cli_args({"--router", "--ui-dir", "/tmp/ui", "--no-ui"},
		                                     ov, err);
		CHECK(rc == 0, ("parse_router_cli_args failed: " + err).c_str());
		CHECK(ov.ui_dir.has_value() && *ov.ui_dir == "/tmp/ui", "ov.ui_dir mismatch");
		CHECK(ov.no_ui.has_value() && *ov.no_ui, "ov.no_ui must be true");
	}

	/* Temp workspace for router.toml and two UI directories */
	char tmp_tmpl[] = "/tmp/cinder_router_webui_XXXXXX";
	char *tmp_made = ::mkdtemp(tmp_tmpl);
	CHECK(tmp_made != nullptr, "mkdtemp failed");
	char *tmp_real = ::realpath(tmp_made, nullptr);
	const std::string tmp_root = tmp_real ? std::string(tmp_real) : std::string(tmp_made);
	std::free(tmp_real);

	auto write_text = [](const std::string &p, const std::string &body) {
		std::ofstream ofs(p, std::ios::out | std::ios::trunc | std::ios::binary);
		if (!ofs.is_open()) {
			std::fprintf(stderr, "FAIL: unable to write %s\n", p.c_str());
			std::abort();
		}
		ofs << body;
	};

	const std::string ui1 = tmp_root + "/ui1";
	const std::string ui2 = tmp_root + "/ui2";
	(void)::mkdir(ui1.c_str(), 0755);
	(void)::mkdir(ui2.c_str(), 0755);
	write_text(ui1 + "/index.html", "<html>ui-one</html>");
	write_text(ui2 + "/index.html", "<html>ui-two</html>");

	const std::string mock_model = tmp_root + "/m1.gguf";
	write_text(mock_model, "GGUF");
	const std::string models_dir = tmp_root + "/models";
	(void)::mkdir(models_dir.c_str(), 0755);

	/* 2. TOML parses [router] ui_dir / no_ui, rejects unknown keys and --ui-dir / --no-ui in extra_args */
	{
		const std::string toml_ok = tmp_root + "/ok.toml";
		write_text(toml_ok, "[router]\n"
		                    "discover_cache = false\n"
		                    "ui_dir = \"" +
		                            ui1 +
		                            "\"\n"
		                            "no_ui = true\n");
		RouterConfig parsed;
		std::string err;
		CHECK(load_router_config(toml_ok, models_dir, false, parsed, &err) == 0,
		      ("load_router_config failed: " + err).c_str());
		CHECK(parsed.ui_dir == ui1, "TOML ui_dir mismatch");
		CHECK(parsed.no_ui.has_value() && *parsed.no_ui, "TOML no_ui must be true");

		const std::string toml_bad_key = tmp_root + "/bad_key.toml";
		write_text(toml_bad_key, "[router]\nui_unknown = true\n");
		RouterConfig unused;
		CHECK(load_router_config(toml_bad_key, models_dir, false, unused, &err) != 0,
		      "unknown [router] key must still fail");

		const std::string toml_bad_extra = tmp_root + "/bad_extra.toml";
		write_text(toml_bad_extra, "[[models]]\n"
		                           "id = \"m1\"\n"
		                           "model = \"" +
		                                   mock_model +
		                                   "\"\n"
		                                   "extra_args = [\"--ui-dir\", \"" +
		                                   ui1 + "\"]\n");
		CHECK(load_router_config(toml_bad_extra, models_dir, false, unused, &err) != 0,
		      "--ui-dir in extra_args must be rejected");

		const std::string toml_bad_extra2 = tmp_root + "/bad_extra2.toml";
		write_text(toml_bad_extra2, "[[models]]\n"
		                            "id = \"m1\"\n"
		                            "model = \"" +
		                                    mock_model +
		                                    "\"\n"
		                                    "extra_args = [\"--no-ui\"]\n");
		CHECK(load_router_config(toml_bad_extra2, models_dir, false, unused, &err) != 0,
		      "--no-ui in extra_args must be rejected");
	}

	/* 3. Router HTTP serving: unauthenticated UI, 401-gated /v1/status, UMA fields, atomic reload */
	const std::string live_toml = tmp_root + "/live.toml";
	write_text(live_toml, "[router]\n"
	                      "host = \"127.0.0.1\"\n"
	                      "port = 0\n"
	                      "discover_cache = false\n"
	                      "ui_dir = \"" +
	                              ui1 +
	                              "\"\n"
	                              "no_ui = false\n");

	RouterServerOptions opts;
	std::string err;
	CHECK(load_router_config(live_toml, models_dir, false, opts.config, &err) == 0,
	      ("load live_toml failed: " + err).c_str());
	opts.api_key = "router-secret";
	opts.enable_daemon_telemetry = false;

	CinderRouterServer srv(InstallPaths{}, opts, make_stub_ops());
	CHECK(srv.start(&err) == 0, ("srv.start failed: " + err).c_str());
	const uint16_t port = srv.bound_port();
	const std::vector<std::pair<std::string, std::string>> auth = {
		{"Authorization", "Bearer router-secret"}};

	{
		const auto r_root = http_request(port, "GET", "/", "");
		CHECK(r_root.status == 200, "GET / without auth must return 200");
		CHECK(r_root.body == "<html>ui-one</html>", "GET / must serve ui1 index.html");
		CHECK(r_root.headers.count("content-security-policy") != 0u,
		      "GET / must emit CSP header");

		const auto r_spa = http_request(port, "GET", "/models", "");
		CHECK(r_spa.status == 200 && r_spa.body == "<html>ui-one</html>",
		      "GET /models without auth must fall back to index.html");

		const auto r_unauth = http_request(port, "GET", "/v1/status", "");
		CHECK(r_unauth.status == 401, "GET /v1/status without auth must return 401");

		const auto r_status = http_request(port, "GET", "/v1/status", "", auth);
		CHECK(r_status.status == 200, "GET /v1/status with auth must return 200");
		JsonValue sj;
		CHECK(json_parse(r_status.body, sj) == 0 && sj.is_object(),
		      "router /v1/status must parse");
		JsonValue &hw = sj["hardware"];
		CHECK(hw.is_object() && hw["host_ram_bytes"].as_int() > 0 &&
		              hw["uma_total_bytes"].as_int() > 0 &&
		              hw["uma_used_bytes"].as_int() > 0 &&
		              hw["uma_wired_bytes"].as_int() > 0 &&
		              hw["uma_active_bytes"].as_int() > 0 &&
		              hw["uma_free_bytes"].as_int() >= 0 &&
		              hw["metal_wired_limit_bytes"].as_int() > 0,
		      "router /v1/status hardware must include UMA telemetry alongside "
		      "host_ram_bytes");
	}

	/* 4. reload_config() updates webui_cfg_ atomically on ui_dir change */
	write_text(live_toml, "[router]\n"
	                      "host = \"127.0.0.1\"\n"
	                      "port = 0\n"
	                      "discover_cache = false\n"
	                      "ui_dir = \"" +
	                              ui2 +
	                              "\"\n"
	                              "no_ui = false\n");
	CHECK(srv.reload_config(&err) == 0, ("reload_config to ui2 failed: " + err).c_str());
	{
		const auto r_root = http_request(port, "GET", "/", "");
		CHECK(r_root.status == 200 && r_root.body == "<html>ui-two</html>",
		      "GET / after reload must serve ui2 index.html");
	}

	/* 5. reload_config() to no_ui = true disables static UI serving (returns 404 when authed) */
	write_text(live_toml, "[router]\n"
	                      "host = \"127.0.0.1\"\n"
	                      "port = 0\n"
	                      "discover_cache = false\n"
	                      "ui_dir = \"" +
	                              ui2 +
	                              "\"\n"
	                              "no_ui = true\n");
	CHECK(srv.reload_config(&err) == 0, ("reload_config to no_ui failed: " + err).c_str());
	{
		const auto r_root_unauth = http_request(port, "GET", "/", "");
		CHECK(r_root_unauth.status == 401,
		      "GET / with no_ui=true and no auth falls through to 401");
		const auto r_root_auth = http_request(port, "GET", "/", "", auth);
		CHECK(r_root_auth.status == 404, "GET / with no_ui=true and auth must return 404");
	}

	srv.stop();

	/* Also verify starting directly with config.no_ui = true and no api_key returns 404 on GET / */
	{
		RouterServerOptions no_ui_opts;
		no_ui_opts.config.host = "127.0.0.1";
		no_ui_opts.config.port = 0u;
		no_ui_opts.config.discover_cache = false;
		no_ui_opts.config.ui_dir = ui1;
		no_ui_opts.config.no_ui = true;
		no_ui_opts.enable_daemon_telemetry = false;

		CinderRouterServer srv2(InstallPaths{}, no_ui_opts, make_stub_ops());
		CHECK(srv2.start(&err) == 0, ("srv2.start failed: " + err).c_str());
		const auto r = http_request(srv2.bound_port(), "GET", "/", "");
		CHECK(r.status == 404, "GET / with no_ui=true must return 404");
		srv2.stop();
	}

	/* 6. CLI > TOML > $CINDER_NO_UI precedence in router config + CLI overrides */
	{
		::setenv("CINDER_NO_UI", "1", 1);

		const std::string toml_false = tmp_root + "/no_ui_false.toml";
		write_text(toml_false, "[router]\n"
		                       "host = \"127.0.0.1\"\n"
		                       "port = 0\n"
		                       "discover_cache = false\n"
		                       "ui_dir = \"" +
		                               ui1 +
		                               "\"\n"
		                               "no_ui = false\n");

		RouterConfig cfg_toml;
		CHECK(load_router_config(toml_false, models_dir, false, cfg_toml, &err) == 0,
		      ("load no_ui_false failed: " + err).c_str());
		CHECK(cfg_toml.no_ui.has_value() && !(*cfg_toml.no_ui),
		      "TOML no_ui = false must stay explicitly set");

		RouterServerOptions env_override_opts;
		env_override_opts.config = cfg_toml;
		env_override_opts.enable_daemon_telemetry = false;
		CinderRouterServer srv_toml(InstallPaths{}, env_override_opts, make_stub_ops());
		CHECK(srv_toml.start(&err) == 0, ("srv_toml.start failed: " + err).c_str());
		const auto r_toml = http_request(srv_toml.bound_port(), "GET", "/", "");
		CHECK(r_toml.status == 200 && r_toml.body == "<html>ui-one</html>",
		      "[router] no_ui = false must override ambient CINDER_NO_UI=1");
		srv_toml.stop();

		/* CLI --no-ui overrides [router] no_ui = false */
		RouterCliOverrides ov_no_ui;
		CHECK(parse_router_cli_args({"--router", "--no-ui"}, ov_no_ui, err) == 0,
		      ("parse --no-ui failed: " + err).c_str());
		RouterConfig cfg_cli_off = cfg_toml;
		apply_cli_overrides_to_config(cfg_cli_off, ov_no_ui);
		CHECK(cfg_cli_off.no_ui.has_value() && *cfg_cli_off.no_ui,
		      "CLI --no-ui must override [router] no_ui = false");
		const auto wcfg_off =
			webui::resolve_webui_config(cfg_cli_off.ui_dir, cfg_cli_off.no_ui);
		CHECK(!wcfg_off.enabled, "CLI --no-ui must disable Web UI over TOML no_ui=false");

		/* CLI --ui-dir without --no-ui overrides ambient CINDER_NO_UI=1 */
		RouterCliOverrides ov_dir;
		CHECK(parse_router_cli_args({"--router", "--ui-dir", ui2}, ov_dir, err) == 0,
		      ("parse --ui-dir failed: " + err).c_str());
		RouterConfig cfg_cli_dir;
		cfg_cli_dir.discover_cache = false;
		apply_cli_overrides_to_config(cfg_cli_dir, ov_dir);
		const auto wcfg_dir =
			webui::resolve_webui_config(cfg_cli_dir.ui_dir, cfg_cli_dir.no_ui);
		CHECK(wcfg_dir.enabled && wcfg_dir.root_dir == ui2,
		      "CLI --ui-dir must override ambient CINDER_NO_UI=1");

		::unsetenv("CINDER_NO_UI");
	}

	const std::string rm_cmd = "rm -rf '" + tmp_root + "'";
	const int rm_rc = std::system(rm_cmd.c_str());
	(void)rm_rc;

	std::printf("[PASS] test_webui_static_toml_cli_auth_reload_and_uma\n");
	return true;
}

} /* namespace */

int main()
{
	(void)test_webui_static_toml_cli_auth_reload_and_uma();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_cinder_router_webui: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_cinder_router_webui: all checks passed\n");
	return 0;
}
