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
	Concept = 7,
	Jlens   = 8,
	Jobs    = 9,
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
enum class ScopeConceptAction : uint8_t {
	List      = 0,
	Learn     = 1,
	Calibrate = 2,
	Delete    = 3,
};

struct ScopeConceptArgs {
	ScopeConceptAction action     = ScopeConceptAction::List;
	std::string        name;
	std::string        description;
	std::string        corpus_path;
	std::string        model;
	std::string        url;
	std::string        mode;
	int                ctx        = 0;
	bool               wait       = false;
	bool               standalone = false;
	bool               json       = false;
	bool               help       = false;
};

enum class ScopeJlensAction : uint8_t {
	Status = 0,
	Use    = 1,
	Learn  = 2,
};

struct ScopeJlensArgs {
	ScopeJlensAction action        = ScopeJlensAction::Status;
	std::string      name;
	std::string      source_path;
	std::string      until;
	uint32_t         windows       = 0u;
	uint32_t         window_tokens = 0u;
	uint32_t         stride        = 0u;
	bool             fresh         = false;
	std::string      model;
	std::string      url;
	std::string      mode;
	int              ctx           = 0;
	bool             wait          = false;
	bool             standalone    = false;
	bool             json          = false;
	bool             help          = false;
};

enum class ScopeJobsAction : uint8_t {
	List   = 0,
	Cancel = 1,
};

struct ScopeJobsArgs {
	ScopeJobsAction action = ScopeJobsAction::List;
	std::string     job_id;
	std::string     url;
	bool            json   = false;
	bool            help   = false;
};

struct ScopeCliArgs {
	ScopeSubcommand  subcommand = ScopeSubcommand::None;
	ScopeStatusArgs  status;
	ScopeSwitchArgs  sw;
	ScopeTracesArgs  traces;
	ScopeExpertsArgs experts;
	ScopeImportArgs  import_args;
	ScopeConceptArgs concept_args;
	ScopeJlensArgs   jlens;
	ScopeJobsArgs    jobs;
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

/* Perform a loopback HTTP/1.1 POST request with JSON body and timeout_ms. Returns 0 on HTTP response or -errno. */
int http_post_loopback(const std::string &host,
		       uint16_t port,
		       const std::string &path,
		       const std::string &json_body,
		       int timeout_ms,
		       int &status_out,
		       std::string &body_out,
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
int cmd_scope_concept(const InstallPaths &paths, const ScopeConceptArgs &args);
int cmd_scope_jlens(const InstallPaths &paths, const ScopeJlensArgs &args);
int cmd_scope_jobs(const ScopeJobsArgs &args);
int cmd_scope(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_SCOPE_H */
