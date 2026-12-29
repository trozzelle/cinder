/*
 * Cinder CLI: src/cli/cinder_mcp.h
 *
 * `cinder mcp`: native Model Context Protocol stdio server exposing the Cinder
 * model catalog, hardware/fit diagnostics, LLM / embedding / rerank / audio / TTS
 * inference against a running `cinder-serve` or router, and model lifecycle
 * management. Connect-only (never spawns GPU work) and strictly zero-GPU.
 */
#ifndef CINDER_CLI_MCP_H
#define CINDER_CLI_MCP_H

#include "cli/cinder_daemon_check.h"
#include "cli/cinder_doctor.h"
#include "cli/cinder_http_client.h"
#include "cli/cinder_mcp_protocol.h"
#include "cli/cinder_models.h"
#include "cli/cinder_paths.h"
#include "fit/model_fit.h"

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace cinder::cli
{

/* Largest synthesized-audio response returned inline (base64) by cinder_speak. */
inline constexpr size_t kMcpMaxInlineAudioBytes = 10u * 1024u * 1024u;

struct McpCliOptions {
	std::string url;        /* normalized base URL (http://, http+unix://) */
	std::string api_key;    /* Bearer token; never echoed in any output */
	std::string models_dir; /* local model cache directory */
	bool read_only = false;
	int timeout_ms = 300000; /* HTTP timeout for inference / media requests */
	bool show_help = false;
};

/*
 * Injectable backend seam: every network, daemon, model-cache, hardware, and
 * Hugging Face dependency of the MCP tools goes through one of these callables
 * so tools and resources are fully unit-testable offline.
 */
struct McpBackendOps {
	std::function<int(const std::string &url, const HttpRequestOptions &opts, HttpResponse &out,
	                  std::string *err)>
		http_get;
	std::function<int(const std::string &url, const std::string &json_body,
	                  const HttpRequestOptions &opts, HttpResponse &out, std::string *err)>
		http_post_json;
	std::function<int(const std::string &url, const std::string &content_type,
	                  const std::string &raw_body, const HttpRequestOptions &opts,
	                  HttpResponse &out, std::string *err)>
		http_post_raw;
	std::function<int(const std::string &sock, DaemonTelemetry *out, int timeout_ms)>
		probe_daemon;
	std::function<DoctorProbes()> make_doctor_probes;
	std::function<std::vector<CachedModel>(const std::string &models_dir)> list_models;
	std::function<std::string(const std::string &arg, const std::string &models_dir)>
		resolve_model;
	std::function<int(const PullModelOptions &opts, const PullProgressCallback &on_progress,
	                  CachedModel *out_model, std::vector<std::string> *out_choices,
	                  std::string *err)>
		pull_model;
	std::function<HardwareProfile(bool skip_hip)> probe_hardware;
};

/*
 * Parse `cinder mcp` arguments. --url falls back to $CINDER_URL then
 * http://127.0.0.1:18080 (validated and normalized); --api-key to
 * $CINDER_API_KEY; --models-dir to $CINDER_MODELS_DIR then default_models_dir().
 * Returns 0, or -EINVAL with a human-readable reason in err. With -h/--help,
 * show_help is set and 0 is returned before any environment is consulted.
 */
int parse_mcp_cli_args(const std::vector<std::string> &args, McpCliOptions &out, std::string &err);

/* Backend wired to the real HTTP client, macrdnad probe, doctor probes, model cache and HF hub. */
McpBackendOps make_default_mcp_backend_ops();

/*
 * Register the 12 tools and 2 resources on `server`. Mutating tools (load, unload, pull) are
 * flagged `mutating` so a read-only McpServer omits and rejects them; cinder_speak additionally
 * refuses `output_path` when either `opts.read_only` or `server.read_only()` is set.
 */
void register_cinder_mcp_server(McpServer &server, const InstallPaths &paths,
                                const McpCliOptions &opts, const McpBackendOps &ops);

int cmd_mcp(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_MCP_H */
