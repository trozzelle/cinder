/*
 * Cinder CLI: src/cli/cinder_launch.h
 *
 * One-command coding-agent launcher (`cinder launch <agent> [MODEL] ...`) with
 * smart attach-first server discovery, ephemeral managed `cinder-serve`
 * fallback, non-destructive per-process agent configuration, `--print-env`,
 * and `--dry-run`.
 */
#ifndef CINDER_CLI_LAUNCH_H
#define CINDER_CLI_LAUNCH_H

#include "cli/cinder_paths.h"

#include <csignal>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::cli {

enum class LaunchTarget : uint8_t {
	Claude   = 0,
	Codex    = 1,
	OpenCode = 2,
	Pi       = 3,
	Omp      = 4,
	Env      = 5,
	Exec     = 6,
};

struct LaunchOptions {
	LaunchTarget             target              = LaunchTarget::Claude;
	std::string              model;
	std::string              url;
	std::string              api_key;
	bool                     managed             = false;
	std::string              mode;
	std::string              kv_type;
	bool                     context_len_explicit = false;
	uint32_t                 context_len         = 0u;
	std::vector<std::string> serve_args;
	uint32_t                 startup_timeout_sec = 120u;
	bool                     print_env           = false;
	bool                     dry_run             = false;
	bool                     no_pull             = false;
	bool                     help                = false;
	std::vector<std::string> extra_args; /* args after `--` (for exec: command + args) */
};

struct DiscoveredModel {
	std::string id;
	uint32_t    context_length = 0u; /* 0 = unknown */
};

struct LaunchEndpoint {
	std::string                  base_url;       /* normalized without trailing `/` or `/v1` */
	std::string                  model_id;
	std::vector<DiscoveredModel> available_models;
	bool                         uses_managed    = false;
	std::string                  warning;        /* optional non-fatal advisory */
	std::string                  info;           /* optional informational note (e.g. fallback reason) */
};

struct LaunchPlan {
	LaunchTarget                                    target               = LaunchTarget::Claude;
	std::string                                     base_url;
	std::string                                     model_id;
	std::string                                     binary;
	std::vector<std::string>                        argv;                /* includes binary at argv[0] */
	std::vector<std::pair<std::string, std::string>> env_vars;           /* ordered KEY=VAL overrides */
	std::vector<std::string>                        env_unsets;          /* inherited env vars to scrub */
	std::map<std::string, std::string>              temp_files;          /* relative filename -> contents */
	std::string                                     temp_dir_placeholder = "<temp-dir>";
	bool                                            needs_temp_dir       = false;
	bool                                            uses_managed         = false;
};

/* Parse CLI flags for `cinder launch`. Returns 0 on success or -EINVAL on error. */
int parse_launch_args(const std::vector<std::string> &args, LaunchOptions &out, std::string &err);

/* Normalize base URL (strips trailing `/` and `/v1` from the path component only). */
std::string normalize_launch_base_url(std::string url);

/* Probe GET <base_url>/v1/models and parse model IDs (and optional context_length).
 * Returns 0 on HTTP 2xx, -EACCES on HTTP 401/403, -ECONNREFUSED/-ETIMEDOUT on transport
 * failure, or -EIO on other HTTP/JSON errors. */
int probe_launch_models(const std::string &base_url,
			const std::string &api_key,
			int timeout_ms,
			std::vector<DiscoveredModel> &out_models,
			std::string *err = nullptr,
			int *out_http_status = nullptr,
			const volatile sig_atomic_t *cancel_flag = nullptr);

/* Returns true if `model` exactly matches an entry in `models`. */
bool model_matches_discovered(std::string_view model, const std::vector<DiscoveredModel> &models);

/* Returns the matched server model ID from `models` for `model` (checking exact match first,
 * then non-pulling local/cache resolution via `resolve_model_arg()` + `derive_default_model_alias()`).
 * Returns an empty string if no entry matches. */
std::string match_discovered_model_id(std::string_view model,
				      const std::vector<DiscoveredModel> &models,
				      const std::string &models_dir = "");

/* Smart attach-first endpoint resolution (does not spawn managed server; sets
 * out.uses_managed = true when caller should start ManagedServeProcess).
 * Pass `models_dir_override` in tests to isolate cache lookups from the host cache. */
int resolve_launch_endpoint(const LaunchOptions &opts,
			    const std::string &default_probe_url,
			    LaunchEndpoint &out,
			    std::string *err = nullptr,
			    const std::string &models_dir_override = "");

/* Build a complete non-destructive LaunchPlan for the target agent and resolved endpoint.
 * `temp_dir_placeholder` is embedded in temp-file arguments when needs_temp_dir is true
 * (and replaced with the real mkdtemp path before execution). */
LaunchPlan build_launch_plan(const LaunchOptions &opts,
			     const LaunchEndpoint &endpoint,
			     const std::string &temp_dir_placeholder = "<temp-dir>");
/* Build the argument list forwarded to a managed `cinder-serve` instance (defaults to
 * `--context-len auto` unless `--context-len` or a `--serve-arg` context flag was given). */
std::vector<std::string> build_managed_serve_args(const LaunchOptions &opts);


/* POSIX-safe single-quoted shell escaping. */
std::string shell_quote_posix(std::string_view value);

/* Format `export KEY='VAL'` / `unset KEY` lines for eval. */
std::string format_launch_env_shell(const LaunchPlan &plan);

/* Format human-readable dry-run preview of resolved endpoint, env, temp files, and argv.
 * Non-placeholder secret values are redacted. */
std::string format_launch_dry_run(const LaunchPlan &plan);

/* Locate an executable binary on PATH (or validate explicit path containing `/`). */
std::string find_executable_in_path(const std::string &name, const char *path_override = nullptr);

/* Execute a LaunchPlan using a supervised child process (writes temp_files under mkdtemp
 * when plan.needs_temp_dir is true, runs child, cleans up temp dir, and returns exit code).
 * Used both for managed/temp-dir launches and unit testing. */
int execute_launch_plan_supervised(const LaunchPlan &plan,
				   const std::string &resolved_binary,
				   std::string *err = nullptr);

/* CLI handler: `cinder launch ...` */
int cmd_launch(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_LAUNCH_H */
