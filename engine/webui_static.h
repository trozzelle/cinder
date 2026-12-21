/*
 * Cinder: engine/webui_static.h
 *
 * Zero-GPU static asset server for the embedded Web UI (share/cinder/ui/).
 * Shared by cinder-serve and cinder serve --router via ENGINE_STORE_NAMES.
 */
#ifndef CINDER_ENGINE_WEBUI_STATIC_H
#define CINDER_ENGINE_WEBUI_STATIC_H

#include "http_transport.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace cinder::webui
{

inline constexpr size_t kMaxStaticFileBytes = 16u * 1024u * 1024u;

inline constexpr std::string_view kWebUiCsp =
	"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
	"img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; "
	"object-src 'none'; frame-ancestors 'none'; base-uri 'self'";

struct StaticServeConfig {
	std::string
		root_dir; /* canonicalized directory containing index.html; empty if unavailable */
	bool enabled = true;
};

struct StaticServeResult {
	bool handled = false;
	int status = 200;
	std::string content_type;
	std::string content_encoding; /* "" or "gzip" */
	std::string cache_control;
	std::string etag;
	std::string csp;
	bool vary_accept_encoding = false;
	size_t content_length = 0u;
	bool is_head = false;
	std::string body; /* empty for HEAD or 304 */
};

/*
 * Resolve UI static root directory without consulting cwd:
 *   explicit_no_ui = true  -> enabled = false
 *   explicit_no_ui = false -> enabled = true (overrides $CINDER_NO_UI)
 *   explicit_no_ui unset   -> enabled = !cli_ui_dir.empty() || !env_flag_truthy("CINDER_NO_UI")
 *   cli_ui_dir -> $CINDER_UI_DIR -> executable-relative share/cinder/ui candidates
 * If no directory containing index.html exists, enabled stays true and root_dir is empty.
 */
StaticServeConfig resolve_webui_config(const std::string &cli_ui_dir,
                                       std::optional<bool> explicit_no_ui,
                                       const std::string &exe_dir = {});

/* True for all API/telemetry namespaces that MUST never fall back to SPA index.html. */
bool is_api_path(std::string_view path);

/*
 * Serve a static asset or SPA fallback for GET/HEAD non-API paths.
 * Returns handled = false for API paths, non-GET/HEAD methods, or when !cfg.enabled.
 */
StaticServeResult try_serve_static(const StaticServeConfig &cfg, std::string_view method,
                                   std::string_view path,
                                   const std::unordered_map<std::string, std::string> &headers);

/* Write a handled StaticServeResult over fd using http_transport primitives. */
bool send_static_response(int fd, const StaticServeResult &res,
                          const cinder::http::HttpReplyContext &reply_ctx = {});

} /* namespace cinder::webui */

#endif /* CINDER_ENGINE_WEBUI_STATIC_H */
