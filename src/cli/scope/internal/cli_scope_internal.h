/*
 * Cinder CLI: cli/scope/internal/cli_scope_internal.h
 *
 * Private shared helpers and internal decomposition declarations for
 * src/cli/scope/. Never include outside src/cli/.
 */
#ifndef CINDER_CLI_SCOPE_INTERNAL_H
#define CINDER_CLI_SCOPE_INTERNAL_H

#include "cli/cinder_scope.h"
#include "base/json.h"

#include <csignal>
#include <cstddef>
#include <cstdint>
#include <string>
#include <sys/types.h>
#include <vector>

namespace cinder::cli::scope_detail
{

inline constexpr const char *kUnixHostPrefix = "unix:";

/* Defined once in cli_scope_http.cpp; guarded by ScopeSignalGuard. */
extern volatile sig_atomic_t g_scope_signal;

class ScopeSignalGuard
{
public:
	ScopeSignalGuard();
	~ScopeSignalGuard();

	ScopeSignalGuard(const ScopeSignalGuard &) = delete;
	ScopeSignalGuard &operator=(const ScopeSignalGuard &) = delete;

private:
	struct sigaction old_int_{};
	struct sigaction old_term_{};
	bool has_int_ = false;
	bool has_term_ = false;
};

class StandaloneServeGuard
{
public:
	StandaloneServeGuard() = default;
	~StandaloneServeGuard();

	StandaloneServeGuard(const StandaloneServeGuard &) = delete;
	StandaloneServeGuard &operator=(const StandaloneServeGuard &) = delete;

	void reset(pid_t pid, std::string log_path = {});
	pid_t pid() const
	{
		return pid_;
	}
	void stop();

private:
	pid_t pid_ = -1;
	std::string log_path_;
};

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool is_loopback_host(const std::string &host);
bool is_unix_host(const std::string &host);
bool is_unix_base_url(const std::string &url);
bool parse_port_str(const std::string &s, uint16_t &out_port);
bool parse_u32(const std::string &s, uint32_t &out_val);
std::string url_encode(const std::string &s);

int take_flag_value(const std::vector<std::string> &args, size_t &i, const std::string &flag,
                    std::string &val_out, std::string &err);
int parse_positive_u32(const std::string &s, const std::string &flag, uint32_t &out_val,
                       std::string &err);
int parse_positive_int(const std::string &s, const std::string &flag, int &out_val,
                       std::string &err);
bool is_valid_hhmm(const std::string &hhmm);
int validate_url_flag(const std::string &url, std::string &err);

int parse_scope_concept_args(const std::vector<std::string> &args, ScopeConceptArgs &out,
                             std::string &err);
int parse_scope_jlens_args(const std::vector<std::string> &args, ScopeJlensArgs &out,
                           std::string &err);
int parse_scope_jobs_args(const std::vector<std::string> &args, ScopeJobsArgs &out,
                          std::string &err);

void print_scope_usage();
void print_concept_usage();
void print_jlens_usage();
void print_jobs_usage();

std::string scope_state_dir();
std::string serving_json_path();
int mkdir_p(const std::string &dir);
int write_file_atomic(const std::string &path, const std::string &content);
bool read_file_str(const std::string &path, std::string &out);
void interruptible_sleep_ms(int ms);
std::string extract_error_detail(const std::string &body, int http_status);

int http_request_loopback(const std::string &method, const std::string &host, uint16_t port,
                          const std::string &path, const std::string &content_type,
                          const std::string &req_body, int timeout_ms, int &out_status,
                          std::string &out_body, std::string *err = nullptr,
                          bool respect_signal = true);

int submit_scope_job_and_wait(const InstallPaths &paths, const std::string &url, bool standalone,
                              bool wait, bool json_out, const std::string &model,
                              const std::string &mode, int ctx, const std::string &api_path,
                              const cinder::JsonValue &req_obj, const char *cmd_label,
                              const std::string &start_label);

int render_concepts_output(const std::string &raw_json, bool json_out, const char *cmd_label);
int render_lens_status(const std::string &raw_json, bool json_out);
int render_jobs_output(const std::string &raw_json, bool json_out);

} /* namespace cinder::cli::scope_detail */

#endif /* CINDER_CLI_SCOPE_INTERNAL_H */
