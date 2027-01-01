/*
 * Cinder: tests/unit/base/test_webui_static.cpp
 *
 * Offline zero-GPU unit tests for src/base/webui_static.{h,cpp} and
 * cinder::engine::webui_dir_candidates() in src/base/artifact_paths.h.
 */

#include "base/artifact_paths.h"
#include "base/webui_static.h"

#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

struct TempDir {
	std::string path;

	TempDir()
	{
		char tmpl[] = "/tmp/cinder_webui_test_XXXXXX";
		char *made = ::mkdtemp(tmpl);
		assert(made != nullptr);
		char *real = ::realpath(made, nullptr);
		assert(real != nullptr);
		path = real;
		std::free(real);
	}

	~TempDir()
	{
		if (path.rfind("/tmp/cinder_webui_test_", 0u) == 0u ||
		    path.rfind("/private/tmp/cinder_webui_test_", 0u) == 0u) {
			const std::string cmd = "rm -rf '" + path + "'";
			const int rc = std::system(cmd.c_str());
			(void)rc;
		}
	}

	std::string at(const std::string &rel) const
	{
		return path + "/" + rel;
	}
};

void mkdir_p(const std::string &dir)
{
	std::string cur;
	for (size_t i = 0u; i < dir.size(); ++i) {
		cur.push_back(dir[i]);
		if (dir[i] == '/' || i + 1u == dir.size()) {
			if (cur != "/")
				(void)::mkdir(cur.c_str(), 0755);
		}
	}
}

void write_file(const std::string &path, const std::string &bytes)
{
	const size_t slash = path.find_last_of('/');
	if (slash != std::string::npos)
		mkdir_p(path.substr(0u, slash));
	const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	assert(fd >= 0);
	size_t off = 0u;
	while (off < bytes.size()) {
		const ssize_t n = ::write(fd, bytes.data() + off, bytes.size() - off);
		assert(n > 0);
		off += static_cast<size_t>(n);
	}
	::close(fd);
}

std::string capture_wire_response(const cinder::webui::StaticServeResult &res,
                                  const cinder::http::HttpReplyContext &ctx = {})
{
	int fds[2] = {-1, -1};
	assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
	const bool ok = cinder::webui::send_static_response(fds[0], res, ctx);
	assert(ok);
	::shutdown(fds[0], SHUT_WR);
	::close(fds[0]);

	std::string out;
	char buf[4096];
	for (;;) {
		const ssize_t n = ::read(fds[1], buf, sizeof(buf));
		if (n > 0)
			out.append(buf, static_cast<size_t>(n));
		else if (n == 0)
			break;
		else if (errno != EINTR)
			break;
	}
	::close(fds[1]);
	return out;
}

void test_is_api_path()
{
	using cinder::webui::is_api_path;
	CHECK(is_api_path("/v1/models"), "/v1/models must be API path");
	CHECK(is_api_path("/v1"), "/v1 must be API path");
	CHECK(is_api_path("/api/tags"), "/api/tags must be API path");
	CHECK(is_api_path("/scope/api/status"), "/scope/api/status must be API path");
	CHECK(is_api_path("/slots"), "/slots must be API path");
	CHECK(is_api_path("/slots/0"), "/slots/0 must be API path");
	CHECK(is_api_path("/metrics"), "/metrics must be API path");
	CHECK(is_api_path("/health"), "/health must be API path");
	CHECK(is_api_path("/tokenize"), "/tokenize must be API path");
	CHECK(is_api_path("/detokenize"), "/detokenize must be API path");
	CHECK(is_api_path("/rerank"), "/rerank must be API path");

	CHECK(!is_api_path("/"), "/ must not be API path");
	CHECK(!is_api_path("/monitor"), "/monitor must not be API path");
	CHECK(!is_api_path("/models"), "/models must not be API path");
	CHECK(!is_api_path("/chat/abc"), "/chat/abc must not be API path");
	CHECK(!is_api_path("/assets/app-123.js"), "/assets/app-123.js must not be API path");
	CHECK(!is_api_path("/favicon.svg"), "/favicon.svg must not be API path");
	CHECK(!is_api_path("/v10/custom"), "/v10/custom must not match /v1 prefix");
	CHECK(!is_api_path("/slots-ui"), "/slots-ui must not match /slots prefix");
}

void test_serving_gzip_etag_head_spa_and_wire()
{
	TempDir tmp;
	const std::string ui_dir = tmp.at("ui");
	const std::string html = "<!doctype html><html><body>Cinder UI</body></html>";
	const std::string js_raw = "console.log('cinder');";
	/* Fake distinct gz payload bytes to verify exact representation & ETag distinction. */
	const std::string js_gz = "\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff"
				  "gzip-js";

	write_file(ui_dir + "/index.html", html);
	write_file(ui_dir + "/assets/app-abc.js", js_raw);
	write_file(ui_dir + "/assets/app-abc.js.gz", js_gz);
	write_file(ui_dir + "/favicon.svg", "<svg></svg>");

	const cinder::webui::StaticServeConfig cfg =
		cinder::webui::resolve_webui_config(ui_dir, false);
	CHECK(cfg.enabled, "cfg.enabled must be true");
	CHECK(cfg.root_dir == ui_dir, "cfg.root_dir must match canonical ui_dir");

	const std::unordered_map<std::string, std::string> no_hdrs;

	/* 2. Serving / */
	{
		const auto r = cinder::webui::try_serve_static(cfg, "GET", "/", no_hdrs);
		CHECK(r.handled && r.status == 200, "GET / must return 200");
		CHECK(r.content_type == "text/html; charset=utf-8", "GET / content-type");
		CHECK(r.cache_control == "no-cache", "GET / cache-control must be no-cache");
		CHECK(r.csp == std::string(cinder::webui::kWebUiCsp), "GET / must set strict CSP");
		CHECK(r.etag.size() > 5u && r.etag.rfind("-raw\"") == r.etag.size() - 5u,
		      "GET / without gzip must have -raw ETag");
		CHECK(r.body == html, "GET / body must match index.html");

		const std::string wire = capture_wire_response(r);
		CHECK(wire.find("HTTP/1.1 200 OK\r\n") == 0u, "wire status line");
		CHECK(wire.find("X-Content-Type-Options: nosniff\r\n") != std::string::npos,
		      "wire nosniff header");
		CHECK(wire.find("Content-Security-Policy: ") != std::string::npos,
		      "wire CSP header");
	}

	/* 3. Serving /assets/app-abc.js with Accept-Encoding: br, gzip */
	std::string gz_etag;
	{
		std::unordered_map<std::string, std::string> hdrs;
		hdrs["accept-encoding"] = "br, gzip";
		const auto r =
			cinder::webui::try_serve_static(cfg, "GET", "/assets/app-abc.js", hdrs);
		CHECK(r.handled && r.status == 200, "GET /assets/app-abc.js gzip must return 200");
		CHECK(r.content_type == "application/javascript; charset=utf-8", "JS content-type");
		CHECK(r.content_encoding == "gzip", "Content-Encoding must be gzip");
		CHECK(r.vary_accept_encoding, "Vary: Accept-Encoding must be set");
		CHECK(r.cache_control == "public, max-age=31536000, immutable",
		      "/assets/* must have immutable cache-control");
		CHECK(r.etag.size() > 4u && r.etag.rfind("-gz\"") == r.etag.size() - 4u,
		      "gzip response must have -gz ETag");
		CHECK(r.body == js_gz, "gzip response must serve .gz sibling bytes");
		gz_etag = r.etag;
	}

	/* 4. accept-encoding: gzip;q=0 serves uncompressed bytes and -raw ETag */
	std::string raw_etag;
	{
		std::unordered_map<std::string, std::string> hdrs;
		hdrs["accept-encoding"] = "gzip;q=0, identity";
		const auto r =
			cinder::webui::try_serve_static(cfg, "GET", "/assets/app-abc.js", hdrs);
		CHECK(r.handled && r.status == 200, "gzip;q=0 must return 200");
		CHECK(r.content_encoding.empty(), "gzip;q=0 must not set Content-Encoding");
		CHECK(r.etag.size() > 5u && r.etag.rfind("-raw\"") == r.etag.size() - 5u,
		      "gzip;q=0 must emit -raw ETag");
		CHECK(r.etag != gz_etag, "raw and gz ETags must be distinct");
		CHECK(r.body == js_raw, "gzip;q=0 must serve raw bytes");
		raw_etag = r.etag;
	}

	/* 5. If-None-Match matching exact ETag returns 304; mismatched -raw vs -gz returns 200 */
	{
		std::unordered_map<std::string, std::string> hdrs;
		hdrs["accept-encoding"] = "gzip";
		hdrs["if-none-match"] = gz_etag;
		const auto r =
			cinder::webui::try_serve_static(cfg, "GET", "/assets/app-abc.js", hdrs);
		CHECK(r.handled && r.status == 304, "matching If-None-Match must return 304");
		CHECK(r.body.empty(), "304 response must have empty body");

		const std::string wire = capture_wire_response(r);
		CHECK(wire.find("HTTP/1.1 304 Not Modified\r\n") == 0u,
		      "304 wire response must say Not Modified");
		CHECK(wire.rfind("\r\n\r\n") == wire.size() - 4u,
		      "304 wire response has empty body");
	}
	{
		std::unordered_map<std::string, std::string> hdrs;
		hdrs["accept-encoding"] = "gzip";
		hdrs["if-none-match"] = raw_etag;
		const auto r =
			cinder::webui::try_serve_static(cfg, "GET", "/assets/app-abc.js", hdrs);
		CHECK(r.handled && r.status == 200,
		      "mismatched -raw ETag under gzip must return 200");
		CHECK(r.body == js_gz, "mismatched ETag must return full gz body");
	}
	{
		std::unordered_map<std::string, std::string> hdrs;
		hdrs["if-none-match"] = "\"other\", " + raw_etag;
		const auto r =
			cinder::webui::try_serve_static(cfg, "GET", "/assets/app-abc.js", hdrs);
		CHECK(r.handled && r.status == 304, "comma-list If-None-Match must return 304");
	}
	{
		std::unordered_map<std::string, std::string> hdrs;
		hdrs["accept-encoding"] = "gzip";
		hdrs["if-none-match"] = "W/" + gz_etag;
		const auto r =
			cinder::webui::try_serve_static(cfg, "GET", "/assets/app-abc.js", hdrs);
		CHECK(r.handled && r.status == 304,
		      "weak W/ If-None-Match matching gz ETag must return 304");
		CHECK(r.body.empty(), "weak ETag 304 response must have empty body");
	}
	{
		std::unordered_map<std::string, std::string> hdrs;
		hdrs["accept-encoding"] = "gzip";
		hdrs["if-none-match"] = "W/\"mismatch-tag\"";
		const auto r =
			cinder::webui::try_serve_static(cfg, "GET", "/assets/app-abc.js", hdrs);
		CHECK(r.handled && r.status == 200,
		      "mismatched weak W/ If-None-Match must return 200");
		CHECK(r.body == js_gz, "mismatched weak ETag must return full gz body");
	}
	{
		std::unordered_map<std::string, std::string> hdrs;
		hdrs["accept-encoding"] = "gzip";
		hdrs["if-none-match"] = "w/" + gz_etag;
		const auto r =
			cinder::webui::try_serve_static(cfg, "GET", "/assets/app-abc.js", hdrs);
		CHECK(r.handled && r.status == 200,
		      "lowercase w/ prefix must not match per RFC 9110 §8.8.3");
	}

	/* 6. HEAD /assets/app-abc.js returns 200 with headers and empty body */
	{
		const auto r =
			cinder::webui::try_serve_static(cfg, "HEAD", "/assets/app-abc.js", no_hdrs);
		CHECK(r.handled && r.status == 200, "HEAD /assets/app-abc.js must return 200");
		CHECK(r.body.empty(), "HEAD StaticServeResult body must be empty");
		CHECK(r.content_length == js_raw.size(),
		      "HEAD content_length must match file size");
		CHECK(r.etag == raw_etag, "HEAD ETag must match");

		const std::string wire = capture_wire_response(r);
		const std::string expected_cl =
			"Content-Length: " + std::to_string(js_raw.size()) + "\r\n";
		CHECK(wire.find(expected_cl) != std::string::npos,
		      "HEAD wire response must report accurate Content-Length");
		CHECK(wire.rfind("\r\n\r\n") == wire.size() - 4u,
		      "HEAD wire response has empty body");
	}

	/* 7. SPA fallback vs missing hashed asset */
	{
		const auto r1 = cinder::webui::try_serve_static(cfg, "GET", "/monitor", no_hdrs);
		CHECK(r1.handled && r1.status == 200, "GET /monitor must fall back to index.html");
		CHECK(r1.cache_control == "no-cache", "SPA fallback must use no-cache");
		CHECK(r1.csp == std::string(cinder::webui::kWebUiCsp), "SPA fallback must set CSP");
		CHECK(r1.body == html, "SPA fallback body must be index.html");

		const auto r2 =
			cinder::webui::try_serve_static(cfg, "GET", "/models/qwen", no_hdrs);
		CHECK(r2.handled && r2.status == 200 && r2.body == html,
		      "GET /models/qwen must fall back to index.html");

		const auto r3 =
			cinder::webui::try_serve_static(cfg, "GET", "/assets/missing.js", no_hdrs);
		CHECK(r3.handled && r3.status == 404, "missing /assets/* must return 404");
		CHECK(r3.content_type.find("application/json") != std::string::npos,
		      "missing /assets/* must return JSON error");
		CHECK(r3.body.find("<!doctype") == std::string::npos,
		      "missing /assets/* must NOT fall back to index.html");
	}
}

void test_security_traversal_and_symlinks()
{
	TempDir tmp;
	const std::string ui_dir = tmp.at("ui");
	const std::string outside_secret = tmp.at("secret.txt");
	write_file(ui_dir + "/index.html", "<html>ui</html>");
	mkdir_p(ui_dir + "/assets");
	write_file(outside_secret, "TOP_SECRET_VALUE");

	/* Symlink inside root_dir pointing outside root_dir. */
	assert(::symlink(outside_secret.c_str(), (ui_dir + "/assets/evil.js").c_str()) == 0);
	assert(::symlink((tmp.path).c_str(), (ui_dir + "/assets/escape_dir").c_str()) == 0);

	const cinder::webui::StaticServeConfig cfg =
		cinder::webui::resolve_webui_config(ui_dir, false);
	const std::unordered_map<std::string, std::string> no_hdrs;

	/* 8. Path traversal & invalid sequences */
	const std::string bad_paths[] = {
		"/../secret.txt",
		"/assets/../../secret.txt",
		"/%2e%2e/secret.txt",
		"/assets/%2E%2E/secret.txt",
		"/foo\\bar",
		"/assets/./app.js",
		std::string("/foo\0bar", 8u),
		"relative/index.html",
	};
	for (const auto &p : bad_paths) {
		const auto r = cinder::webui::try_serve_static(cfg, "GET", p, no_hdrs);
		CHECK(r.handled && (r.status == 400 || r.status == 404),
		      "traversal/invalid path must be rejected");
		CHECK(r.body.find("TOP_SECRET_VALUE") == std::string::npos,
		      "traversal must never leak outside content");
	}

	/* 9. Symlink inside root_dir pointing outside is rejected */
	{
		const auto r =
			cinder::webui::try_serve_static(cfg, "GET", "/assets/evil.js", no_hdrs);
		CHECK(r.handled && (r.status == 403 || r.status == 404),
		      "symlink file outside root_dir must be rejected");
		CHECK(r.body.find("TOP_SECRET_VALUE") == std::string::npos,
		      "symlink must never leak external content");
	}
	{
		const auto r = cinder::webui::try_serve_static(
			cfg, "GET", "/assets/escape_dir/secret.txt", no_hdrs);
		CHECK(r.handled && (r.status == 403 || r.status == 404),
		      "symlinked parent dir escaping root_dir must be rejected");
		CHECK(r.body.find("TOP_SECRET_VALUE") == std::string::npos,
		      "escaped dir must never leak external content");
	}

	/* 10. API paths & non-GET/HEAD return handled == false */
	{
		const auto r1 = cinder::webui::try_serve_static(cfg, "GET", "/v1/models", no_hdrs);
		CHECK(!r1.handled, "API path /v1/models must return handled=false");
		const auto r2 = cinder::webui::try_serve_static(cfg, "POST", "/", no_hdrs);
		CHECK(!r2.handled, "POST / must return handled=false");
	}

	/* 11. Disabled vs empty root_dir */
	{
		cinder::webui::StaticServeConfig disabled = cfg;
		disabled.enabled = false;
		const auto r1 = cinder::webui::try_serve_static(disabled, "GET", "/", no_hdrs);
		CHECK(!r1.handled, "disabled config must return handled=false");

		cinder::webui::StaticServeConfig empty_root;
		empty_root.enabled = true;
		empty_root.root_dir.clear();
		const auto r2 = cinder::webui::try_serve_static(empty_root, "GET", "/", no_hdrs);
		CHECK(r2.handled && r2.status == 404,
		      "enabled + empty root_dir on / must return 404");
		CHECK(r2.body.find("make webui") != std::string::npos,
		      "missing UI 404 message must instruct user to run make webui");
	}
}

void test_resolve_layouts_and_candidates()
{
	/* 12. Layout candidate probing */
	{
		const auto c_inst =
			cinder::engine::webui_dir_candidates("/opt/cinder/libexec/cinder");
		CHECK(c_inst.size() == 1u &&
		              c_inst[0] == "/opt/cinder/libexec/cinder/../../share/cinder/ui",
		      "Installed layout candidate mismatch");

		const auto c_build = cinder::engine::webui_dir_candidates("/repo/build");
		CHECK(c_build.size() == 1u && c_build[0] == "/repo/build/share/cinder/ui",
		      "InTreeBuild layout candidate mismatch");

		const auto c_sub = cinder::engine::webui_dir_candidates("/repo/build/asan");
		CHECK(c_sub.size() == 1u && c_sub[0] == "/repo/build/asan/../share/cinder/ui",
		      "InTreeBuildSubdir layout candidate mismatch");

		const auto c_other = cinder::engine::webui_dir_candidates("/opt/cinder/bin");
		CHECK(c_other.size() == 2u && c_other[0] == "/opt/cinder/bin/../share/cinder/ui" &&
		              c_other[1] == "/opt/cinder/bin/share/cinder/ui",
		      "Other layout candidate mismatch");
	}

	TempDir tmp;
	/* Installed layout: <prefix>/libexec/cinder -> <prefix>/share/cinder/ui */
	const std::string inst_exe = tmp.at("inst/libexec/cinder");
	const std::string inst_ui = tmp.at("inst/share/cinder/ui");
	mkdir_p(inst_exe);
	write_file(inst_ui + "/index.html", "<html>installed</html>");
	{
		const auto cfg = cinder::webui::resolve_webui_config("", false, inst_exe);
		CHECK(cfg.enabled && cfg.root_dir == inst_ui, "Installed resolve mismatch");
	}

	/* Bin layout: <prefix>/bin -> <prefix>/share/cinder/ui */
	const std::string bin_exe = tmp.at("binpfx/bin");
	const std::string bin_ui = tmp.at("binpfx/share/cinder/ui");
	mkdir_p(bin_exe);
	write_file(bin_ui + "/index.html", "<html>bin</html>");
	{
		const auto cfg = cinder::webui::resolve_webui_config("", false, bin_exe);
		CHECK(cfg.enabled && cfg.root_dir == bin_ui, "Bin resolve mismatch");
	}

	/* InTreeBuild + InTreeBuildSubdir: <repo>/build and <repo>/build/asan -> <repo>/build/share/cinder/ui */
	const std::string repo_build = tmp.at("repo/build");
	const std::string repo_asan = tmp.at("repo/build/asan");
	const std::string repo_ui = tmp.at("repo/build/share/cinder/ui");
	mkdir_p(repo_asan);
	write_file(repo_ui + "/index.html", "<html>build</html>");
	{
		const auto cfg1 = cinder::webui::resolve_webui_config("", false, repo_build);
		CHECK(cfg1.enabled && cfg1.root_dir == repo_ui, "InTreeBuild resolve mismatch");
		const auto cfg2 = cinder::webui::resolve_webui_config("", false, repo_asan);
		CHECK(cfg2.enabled && cfg2.root_dir == repo_ui,
		      "InTreeBuildSubdir resolve mismatch");
	}

	/* explicit_no_ui and explicit ui_dir vs $CINDER_NO_UI precedence */
	{
		const auto cfg = cinder::webui::resolve_webui_config(inst_ui, true, inst_exe);
		CHECK(!cfg.enabled && cfg.root_dir.empty(), "cli_no_ui must disable Web UI");
	}
	{
		::setenv("CINDER_NO_UI", "1", 1);
		const auto cfg_env =
			cinder::webui::resolve_webui_config("", std::nullopt, inst_exe);
		CHECK(!cfg_env.enabled && cfg_env.root_dir.empty(),
		      "CINDER_NO_UI=1 must disable Web UI when unset");

		const auto cfg_dir =
			cinder::webui::resolve_webui_config(inst_ui, std::nullopt, inst_exe);
		CHECK(cfg_dir.enabled && cfg_dir.root_dir == inst_ui,
		      "explicit ui_dir must override ambient CINDER_NO_UI=1");

		const auto cfg_false = cinder::webui::resolve_webui_config("", false, inst_exe);
		CHECK(cfg_false.enabled && cfg_false.root_dir == inst_ui,
		      "explicit no_ui=false must override ambient CINDER_NO_UI=1");

		const auto cfg_true = cinder::webui::resolve_webui_config(inst_ui, true, inst_exe);
		CHECK(!cfg_true.enabled && cfg_true.root_dir.empty(),
		      "explicit no_ui=true must override explicit ui_dir");
		::unsetenv("CINDER_NO_UI");
	}
}

} /* namespace */

int main()
{
	/* Ensure ambient developer env does not alter resolve_webui_config unit tests. */
	::unsetenv("CINDER_UI_DIR");
	::unsetenv("CINDER_NO_UI");

	test_is_api_path();
	test_serving_gzip_etag_head_spa_and_wire();
	test_security_traversal_and_symlinks();
	test_resolve_layouts_and_candidates();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_webui_static: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_webui_static: static serving, gzip, ETag/304, HEAD, SPA fallback, "
	            "traversal/symlink confinement, and layout resolution\n");
	return 0;
}
