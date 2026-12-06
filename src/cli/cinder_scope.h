/*
 * Cinder CLI: src/cli/cinder_scope.h
 *
 * `cinder scope` subcommands (`status`, `switch`) for inspecting and
 * managing the local Cinder server for omp-metalscope.
 */
#ifndef CINDER_CLI_SCOPE_H
#define CINDER_CLI_SCOPE_H

#include "cli/cinder_models.h"
#include "cli/cinder_paths.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder::cli {

enum class ScopeSubcommand : uint8_t {
	None    = 0,
	Status  = 1,
	Switch  = 2,
	Help    = 3,
	Traces  = 4,
	Experts = 5,
	Import  = 6,
};

struct ScopeStatusArgs {
	std::string url;
	bool        json = false;
	bool        help = false;
};

struct ScopeSwitchArgs {
	std::string model;
	std::string url;
	std::string mode;
	int         ctx          = 0;
	int         timeout_secs = 120;
	bool        help         = false;
};

enum class ScopeTracesAction : uint8_t {
	List = 0,
	Show = 1,
	Rm   = 2,
};

struct ScopeTracesArgs {
	ScopeTracesAction action = ScopeTracesAction::List;
	std::string       trace_id;
	std::string       model;
	uint32_t          limit  = 50u;
	bool              json   = false;
	bool              help   = false;
};

enum class ScopeExpertsAction : uint8_t {
	Specialists = 0,
	Expert      = 1,
	Grid        = 2,
};

struct ScopeExpertsArgs {
	ScopeExpertsAction action     = ScopeExpertsAction::Specialists;
	uint32_t           layer      = 0u;
	bool               has_layer  = false;
	uint32_t           expert_id  = 0u;
	bool               has_expert = false;
	std::string        model;
	std::string        client;
	std::string        url;
	bool               json       = false;
	bool               help       = false;
};

struct ScopeImportArgs {
	std::string metalscope_dir;
	std::string model;
	uint32_t    n_layers = 0u;
	uint32_t    d_model  = 0u;
	bool        json     = false;
	bool        help     = false;
};

struct ScopeCliArgs {
	ScopeSubcommand subcommand = ScopeSubcommand::None;
	ScopeStatusArgs status;
	ScopeSwitchArgs sw;
	ScopeTracesArgs  traces;
	ScopeExpertsArgs experts;
	ScopeImportArgs  import_args;
};

struct ParsedLoopbackUrl {
	std::string base_url;
	std::string host;
	uint16_t    port = 18080u;
};

/* Parse `cinder scope <status|switch> [flags...]` arguments. Returns 0 on success or -EINVAL. */
int parse_scope_cli_args(const std::vector<std::string> &args,
			 ScopeCliArgs &out,
			 std::string &err);

/* Parse and validate a loopback HTTP URL (defaults to $CINDER_URL or http://127.0.0.1:18080). */
int parse_base_url(const std::string &raw_url,
		   ParsedLoopbackUrl &out,
		   std::string &err);

/* Perform a loopback HTTP/1.1 GET request with timeout_ms. Returns 0 on HTTP response or -errno. */
int http_get_loopback(const std::string &host,
		      uint16_t port,
		      const std::string &path,
		      int timeout_ms,
		      int &out_status,
		      std::string &out_body,
		      std::string *err = nullptr);

/* Build the shared `cinder scope status --json` contract payload. */
std::string build_scope_status_json(const std::vector<CachedModel> &cached_models,
				    const std::string &live_status_json,
				    const std::string &live_models_json,
				    const std::string &base_url,
				    bool running);

/* CLI handlers */
int cmd_scope_status(const InstallPaths &paths, const ScopeStatusArgs &args);
int cmd_scope_switch(const InstallPaths &paths, const ScopeSwitchArgs &args);
int cmd_scope_traces(const ScopeTracesArgs &args);
int cmd_scope_experts(const ScopeExpertsArgs &args);
int cmd_scope_import(const ScopeImportArgs &args);
int cmd_scope(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_SCOPE_H */
