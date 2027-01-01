/*
 * Cinder CLI: src/cli/router/internal/router_internal.h
 *
 * Private implementation declarations shared across CinderRouterServer compilation
 * units under src/cli/router/. Never include outside src/cli/.
 */
#ifndef CINDER_CLI_ROUTER_INTERNAL_ROUTER_INTERNAL_H
#define CINDER_CLI_ROUTER_INTERNAL_ROUTER_INTERNAL_H

#include "base/http_transport.h"
#include "base/json.h"
#include "base/keep_awake.h"
#include "base/log.h"
#include "base/ollama_protocol.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_ollama_store.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_router.h"
#include "cli/cinder_router_config.h"
#include "fit/model_fit.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <unordered_map>
#include <vector>

namespace cinder::cli::router_internal
{

inline constexpr size_t kMinRouterRequestBodyBytes =
	128u * 1024u * 1024u; /* floor for base64 images, PDFs, and videos */

struct RouterRequestLogContext {
	std::string method;
	std::string path;
	std::string request_id;
	std::string model;
	bool has_stream = false;
	bool stream = false;
	std::string error;
	int status = 0;
	bool quiet_poll = false;
	std::chrono::steady_clock::time_point t_start;
};

extern std::mutex g_router_req_log_mu;
extern std::unordered_map<int, RouterRequestLogContext *> g_router_req_log_by_fd;

void record_router_req_status(int fd, int status, std::string_view model = {},
                              std::optional<bool> stream_opt = std::nullopt);
void record_router_req_error(int fd, std::string_view msg);

struct RouterRequestLogScope {
	int fd = -1;
	RouterRequestLogContext ctx;

	RouterRequestLogScope(int client_fd, std::string method, std::string path,
	                      std::string request_id, bool quiet_poll);
	~RouterRequestLogScope();

	RouterRequestLogScope(const RouterRequestLogScope &) = delete;
	RouterRequestLogScope &operator=(const RouterRequestLogScope &) = delete;
};

enum class ErrorEnvelope : uint8_t {
	OpenAi,
	Anthropic,
	Ollama,
};

size_t compute_router_max_request_body_bytes(const RouterConfig &cfg);
uint32_t saturate_sec_to_ms(uint32_t sec);
void set_err(std::string *err, const std::string &msg);
std::string trim_ws(std::string_view s);
std::string lower_ascii(std::string_view s);
void set_nosigpipe(int fd);
bool set_cloexec(int fd);
bool set_nonblock(int fd);
void configure_client_socket(int fd);

bool is_router_quiet_poll(std::string_view method, std::string_view path);
bool parse_strict_u64(std::string_view s, uint64_t &out);
bool parse_u32_range(std::string_view s, uint32_t lo, uint32_t hi, uint32_t &out);
JsonValue make_router_logging_config_json(const log::LogRuntimeState &st);
bool has_any_log_override(const log::LogConfigOverrides &ov);

void append_cors_headers(std::ostringstream &oss, const http::HttpReplyContext &cors);
void send_http_response(int fd, int status, const char *content_type, std::string_view body,
                        const http::HttpReplyContext &cors, const std::string &extra_headers = "");
bool is_anthropic_path(std::string_view path);
bool is_ollama_path(std::string_view path);
ErrorEnvelope error_envelope_for_path(std::string_view path);
void send_error_envelope(int fd, int status, ErrorEnvelope env, const char *openai_type,
                         const char *openai_code, const char *anthropic_type,
                         const std::string &message, const http::HttpReplyContext &cors);
void send_error_json(int fd, int status, bool is_anthropic, const char *openai_type,
                     const char *openai_code, const char *anthropic_type,
                     const std::string &message, const http::HttpReplyContext &cors);
void send_response_not_found(int client_fd, const http::HttpReplyContext &cors);

int connect_loopback_with_timeout(uint16_t port, int timeout_ms);
bool client_disconnected(int client_fd, short revents);
std::string_view skip_json_ws(std::string_view sv);
std::string rewrite_sse_event_model(const http::SseEvent &ev, const std::string &requested_model);
bool try_extract_sse_response_id_payload(std::string_view payload, std::string &out_id);
std::string rewrite_ndjson_line_model(std::string_view line, const std::string &requested_model);

std::string format_rfc3339_utc(std::time_t t);
int64_t router_keep_alive_pool_sec(const OllamaKeepAlive &ka);
bool ends_with_ci(std::string_view s, std::string_view suffix);
void inspect_model_disk_meta(const std::string &path, int64_t &out_size,
                             std::string &out_modified_at, std::string &out_format);
JsonValue make_ollama_details(const std::string &format);
void remove_dir_files_and_rmdir(const std::string &dir);

bool is_audio_multipart_path(std::string_view path);
bool is_tts_path(std::string_view path);
bool is_tts_voices_collection_path(std::string_view path);
bool is_tts_voices_item_path(std::string_view path);
std::optional<std::string> find_query_param(std::string_view target, std::string_view key);
std::string query_param(std::string_view target, std::string_view key);
bool is_forwarded_inference_path(std::string_view path);
bool is_profile_overlay_path(std::string_view path);
bool parse_responses_item_path(std::string_view path, std::string &out_id,
                               bool &out_is_input_items);

JsonValue fit_plan_to_json(const FitPlan &plan);
void apply_cli_overrides_to_config(RouterConfig &cfg, const RouterCliOverrides &ov);

void send_ollama_custom_show_response(int client_fd, const http::HttpReplyContext &cors,
                                      const CustomOllamaModel &cm, const RouterModelConfig &base);

void handle_v1_models_route(int client_fd, const http::HttpReplyContext &cors,
                            const http::HttpRequest &req, const RouterConfig &cfg,
                            const PoolStatusSnapshot &snap, const OllamaModelStore *ollama_store);

void handle_ollama_tags_route(int client_fd, const http::HttpReplyContext &cors,
                              const http::HttpRequest &req, const RouterConfig &cfg,
                              const PoolStatusSnapshot &snap, const OllamaModelStore *ollama_store);

void handle_ollama_ps_route(int client_fd, const http::HttpReplyContext &cors,
                            const http::HttpRequest &req, const RouterConfig &cfg,
                            const PoolStatusSnapshot &snap);

void handle_v1_status_route(int client_fd, const http::HttpReplyContext &cors,
                            const RouterConfig &cfg, const PoolStatusSnapshot &snap,
                            bool enable_daemon_telemetry, const std::string &socket_path,
                            bool keep_awake_active);

void handle_metrics_route(int client_fd, const http::HttpReplyContext &cors,
                          const PoolStatusSnapshot &snap, bool keep_awake_active);

void handle_models_load_route(int client_fd, const http::HttpReplyContext &cors,
                              const http::HttpRequest &req, const RouterConfig &cfg,
                              DevicePoolManager &pool, ActiveKeepAwake::Lease keep_awake_load);

void handle_models_unload_route(int client_fd, const http::HttpReplyContext &cors,
                                const http::HttpRequest &req, const RouterConfig &cfg,
                                DevicePoolManager &pool);

void handle_memory_release_route(int client_fd, const http::HttpReplyContext &cors,
                                 const http::HttpRequest &req, DevicePoolManager &pool);

void handle_router_reload_route(int client_fd, const http::HttpReplyContext &cors,
                                const http::HttpRequest &req, CinderRouterServer &server);

struct RouterInferenceEnv {
	CinderRouterServer &server;
	DevicePoolManager &pool;
	const OllamaModelStore *ollama_store = nullptr;
	ActiveKeepAwake *keep_awake = nullptr;
	const InstallPaths &paths;
	bool allow_auto_pull = false;
	std::mutex &pull_mu;
	std::condition_variable &pull_cv;
	std::set<std::string> &pulling_models;
	std::mutex &reload_mu;
	std::mutex &cfg_mu;
	RouterConfig &cfg_ref;

	std::function<bool(const RouterConfig &, std::string_view, const RouterModelConfig *&,
	                   std::optional<RouterProfile> &, std::vector<std::string> &,
	                   std::optional<CustomOllamaModel> *)>
		resolve_model;
	std::function<bool(const std::string &, std::string &, pid_t &)> lookup_response_route;
	std::function<bool(const std::string &, pid_t)> is_slot_ready_with_pid;
	std::function<void(const std::string &, std::optional<pid_t>)> prune_response_route;
	std::function<int(const std::string &, AcquireResult &, std::string_view, std::string_view,
	                  const std::string &, bool, const std::string &, bool,
	                  const std::string &)>
		forward_to_child;
};

struct ParsedInferenceRequest {
	bool voices_bodyless = false;
	bool is_audio_multipart = false;
	bool is_responses_post = false;
	bool record_responses_route = false;
	bool injected_responses_model = false;
	std::string prev_resp_id;
	std::optional<pid_t> required_owner_pid;
	JsonValue req_json;
	std::string requested_model;
	std::string model_field_key = "model";
	std::string outbound_content_type = "application/json";
};

bool parse_inference_request(int client_fd, const http::HttpReplyContext &cors,
                             const http::HttpRequest &req, ErrorEnvelope err_env,
                             const RouterConfig &cfg, RouterInferenceEnv &env,
                             ParsedInferenceRequest &out);

bool handle_ollama_keep_alive_unload(int client_fd, const http::HttpReplyContext &cors,
                                     const http::HttpRequest &req, ErrorEnvelope err_env,
                                     const std::string &canonical_id,
                                     const std::string &requested_model, JsonValue &req_json,
                                     DevicePoolManager &pool, OllamaKeepAlive &keep_alive,
                                     bool &body_mutated, bool &ollama_lifecycle_only);

bool perform_pending_auto_pull(int client_fd, const http::HttpReplyContext &cors,
                               ErrorEnvelope err_env, const RouterConfig &cfg,
                               const RouterModelConfig &model, RouterInferenceEnv &env);

void handle_forwarded_inference_route(int client_fd, const http::HttpReplyContext &cors,
                                      const http::HttpRequest &req, ErrorEnvelope err_env,
                                      RouterInferenceEnv &env);

} /* namespace cinder::cli::router_internal */

#endif /* CINDER_CLI_ROUTER_INTERNAL_ROUTER_INTERNAL_H */
