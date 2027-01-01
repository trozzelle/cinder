/*
 * Cinder CLI: src/cli/cinder_router.h
 *
 * Device-aware multi-model HTTP/1.1 + SSE reverse proxy (`cinder serve --router`).
 *
 * Exposes a single OpenAI- and Anthropic-compatible endpoint backed by isolated
 * `cinder-serve` child processes managed by DevicePoolManager:
 *   - router-owned routes: /health, /v1/health, /v1/models, /v1/status,
 *     /v1/models/load, /v1/models/unload, /v1/memory/release, /v1/router/reload, /metrics
 *   - forwarded inference routes: /v1/chat/completions, /v1/completions,
 *     /v1/embeddings, /v1/messages, /v1/responses
 *   - zero-reload <model>:<profile> request overlays and response model-name
 *     restoration (both JSON and streaming SSE)
 *   - bidirectional poll() SSE streaming with immediate upstream cancellation
 *     on client disconnect
 *   - SIGHUP atomic config reload and SIGINT/SIGTERM clean drain + child reaping
 */
#ifndef CINDER_CLI_ROUTER_H
#define CINDER_CLI_ROUTER_H

#include "cli/cinder_device_pool.h"
#include "cli/cinder_models.h"
#include "cli/cinder_ollama_store.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_router_config.h"
#include "base/http_transport.h"
#include "base/keep_awake.h"
#include "base/log.h"
#include "base/net_socket.h"
#include "base/webui_static.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cinder::cli {

struct RouterCliOverrides {
	std::string                 config_path;
	bool                        no_default_config = false;
	bool                        show_help         = false;
	std::optional<std::string>  host;
	std::optional<uint16_t>     port;
	std::optional<AutoPolicy>   auto_policy;
	std::optional<bool> auto_disagg; /* --auto-disagg / --no-auto-disagg */
	std::optional<uint32_t>     max_loaded;
	std::optional<uint32_t>     idle_ttl_sec;
	std::optional<uint32_t>     load_wait_timeout_sec;
	std::optional<uint32_t>     shutdown_timeout_sec;
	std::optional<uint32_t>     max_connections;
	std::optional<std::string>  api_key;
	std::optional<std::string>  cors_origin;
	std::optional<std::string>  models_dir;
	std::optional<std::string>  socket_path;
	std::optional<std::string> calibration_path;
	bool no_calibration = false;
	bool                        no_discover_cache = false;
	std::optional<bool> keep_awake; /* --keep-awake / --no-keep-awake */
	bool                        allow_auto_pull   = false;
	log::LogConfigOverrides log;
	std::optional<std::string> ui_dir;
	std::optional<bool> no_ui;
};
using PullModelFn = std::function<int(const PullModelOptions &,
                                      const PullProgressCallback &,
                                      CachedModel *,
                                      std::vector<std::string> *,
                                      std::string *)>;

struct RouterServerOptions {
	RouterConfig config;
	std::string  api_key;
	std::string  cors_origin;
	std::string  socket_path;
	std::string  runtime_dir;
	uint32_t     max_connections          = 64u;
	uint32_t     idle_reaper_interval_ms  = 5000u;
	bool         allow_auto_pull          = false;
	bool         enable_daemon_telemetry  = true;
	bool logger_initialized = false;
	std::optional<RouterCliOverrides> cli_overrides;
	PullModelFn  pull_model_fn; /* optional test override; defaults to pull_hf_model() */
	uint32_t keep_awake_grace_ms =
		5000u; /* hold the power assertion this long after the last active request */
	std::optional<KeepAwakeOps>
		keep_awake_ops; /* test seam: replaces the IOPMAssertion backend and clock */
};


/* Parse CLI flags for `cinder serve --router [...]`. Returns 0 or -EINVAL. */
int parse_router_cli_args(const std::vector<std::string> &args,
			  RouterCliOverrides &out,
			  std::string &err);

class CinderRouterServer {
public:
	CinderRouterServer(const InstallPaths &paths,
			   RouterServerOptions opts,
			   std::optional<ChildProcessOps> child_ops = std::nullopt);
	~CinderRouterServer();

	CinderRouterServer(const CinderRouterServer &)            = delete;
	CinderRouterServer &operator=(const CinderRouterServer &) = delete;

	/* Initialize pool, bind TCP listener, and start accept + idle reaper threads. */
	int start(std::string *err = nullptr);

	/* Stop accepting, drain active requests up to shutdown_timeout_sec, stop all children. Idempotent. */
	void stop();

	/* Reload config_path from disk (if configured) and apply atomically; old config stays on error. */
	int reload_config(std::string *err = nullptr);

	/* Apply a pre-loaded RouterConfig atomically; old config stays on error. */
	int reload_config(const RouterConfig &new_cfg, std::string *err = nullptr);

	uint16_t           bound_port() const;
	/* Filesystem path of the bound AF_UNIX listener ("" when listening on TCP). */
	std::string bound_unix_path() const
	{
		return listen_sock_.unix_path;
	}
	size_t max_request_body_bytes() const;
	PoolStatusSnapshot pool_snapshot() const;
	RouterConfig copy_config() const;
	int refresh_discovered_catalog(std::string *err = nullptr);

private:
	struct ResponseRouteEntry {
		std::string resp_id;
		std::string model_id;
		pid_t       child_pid = 0;
	};
	static constexpr size_t kMaxResponseRoutes = 4096u;

	void accept_loop();
	void handle_connection(int client_fd);
	void register_conn_fd(int fd);
	void unregister_conn_fd(int fd);
	void register_upstream_fd(int fd);
	void unregister_upstream_fd(int fd);

	void record_response_route(const std::string &resp_id,
				   const std::string &model_id,
				   pid_t child_pid);
	bool lookup_response_route(const std::string &resp_id,
				   std::string &out_model_id,
				   pid_t &out_child_pid);
	void prune_response_route(const std::string &resp_id,
				  std::optional<pid_t> expected_pid = std::nullopt);
	bool is_slot_ready_with_pid(const std::string &model_id, pid_t expected_pid) const;
	/* One active-request lease (inert when keep-awake is disabled or the router is not started). */
	ActiveKeepAwake::Lease keep_awake_lease();
	void handle_observer_child_get(int client_fd, const http::HttpReplyContext &cors,
	                               std::string_view req_target, std::string_view child_path);
	bool require_logs_loopback(int client_fd,
	                           const std::unordered_map<std::string, std::string> &headers,
	                           const http::HttpReplyContext &cors, const char *endpoint_label);
	void handle_logs_list(int client_fd, const http::HttpReplyContext &cors,
	                      std::string_view req_target,
	                      const std::unordered_map<std::string, std::string> &headers);
	void handle_logs_stream(int client_fd, const http::HttpReplyContext &cors,
	                        std::string_view req_target,
	                        const std::unordered_map<std::string, std::string> &headers);
	void handle_logs_config(int client_fd, const http::HttpReplyContext &cors,
	                        const std::string &body,
	                        const std::unordered_map<std::string, std::string> &headers);

	/* Returns upstream HTTP status code, or 0 on transport / 502 / aborted forward. */
	int forward_http_to_child(int client_fd, const http::HttpReplyContext &cors,
	                          const std::string &canonical_id, AcquireResult &acq,
	                          std::string_view req_path, std::string_view method,
	                          std::string_view target,
	                          const std::unordered_map<std::string, std::string> &req_headers,
	                          std::string_view outbound_content_type,
	                          std::string_view outbound_body, bool need_model_rewrite,
	                          const std::string &requested_model, bool record_responses_route,
	                          const std::string &prune_resp_id);

	int
	refresh_discovered_catalog_locked(std::string *err = nullptr); /* caller holds reload_mu_ */
	bool name_collides_with_base_catalog(const RouterConfig &cfg, std::string_view name) const;
	bool resolve_custom_or_router_model(const RouterConfig &cfg,
	                                    std::string_view requested,
	                                    const RouterModelConfig *&out_model,
	                                    std::optional<RouterProfile> &out_profile,
	                                    std::vector<std::string> &out_adapters,
	                                    std::optional<CustomOllamaModel> *out_custom = nullptr) const;
	void handle_ollama_pull(int client_fd, const http::HttpReplyContext &cors,
	                        const std::string &body);
	void handle_ollama_delete(int client_fd, const http::HttpReplyContext &cors,
	                          const std::string &body);
	void handle_ollama_copy(int client_fd, const http::HttpReplyContext &cors,
	                        const std::string &body);
	void handle_ollama_create(int client_fd, const http::HttpReplyContext &cors,
	                          const std::string &body);
	void handle_ollama_custom_show(int client_fd, const http::HttpReplyContext &cors,
	                               const CustomOllamaModel &cm, const RouterModelConfig &base);

	InstallPaths                   paths_;
	RouterServerOptions            opts_;
	std::optional<ChildProcessOps> injected_child_ops_;
	bool                           owns_runtime_dir_ = false;
	std::string                    runtime_dir_;

	http::CorsOriginConfig cors_cfg_;
	bool bound_loopback_ = true;

	mutable std::mutex cfg_mu_;
	mutable std::mutex reload_mu_;
	mutable std::mutex      pull_mu_;
	std::condition_variable pull_cv_;
	std::set<std::string>   pulling_models_;
	RouterConfig       cfg_;
	webui::StaticServeConfig webui_cfg_;

	std::unique_ptr<DevicePoolManager> pool_;
	std::unique_ptr<OllamaModelStore>  ollama_store_;
	std::unique_ptr<ActiveKeepAwake> keep_awake_; /* created in start(), shut down in stop() */
	std::mutex                         lifecycle_mu_;
	std::mutex                         api_pull_mu_;
	std::set<std::string>              active_api_pulls_;
	std::set<std::string>              active_api_deletes_;

	BoundListenSocket listen_sock_;
	int               wake_pipe_[2] = {-1, -1};
	std::atomic<uint16_t> bound_port_{0u};
	std::atomic<size_t> max_request_body_bytes_{128u * 1024u * 1024u};
	std::atomic<bool> stop_requested_{false};
	bool              started_ = false;
	std::atomic<int> active_log_streams_{0};

	std::thread accept_thread_;

	mutable std::mutex      conn_mu_;
	std::condition_variable conn_cv_;
	uint32_t                active_conns_ = 0u;
	std::set<int>           active_client_fds_;
	std::set<int>           active_upstream_fds_;

	mutable std::mutex                                                       resp_mu_;
	std::list<ResponseRouteEntry>                                            resp_lru_;
	std::unordered_map<std::string, std::list<ResponseRouteEntry>::iterator> resp_map_;
};

/* Apply parsed CLI overrides onto a loaded RouterConfig (CLI > TOML > env). */
void apply_cli_overrides_to_config(RouterConfig &cfg, const RouterCliOverrides &ov);

/* CLI entrypoint for `cinder serve --router [...]`. */
int cmd_serve_router(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_ROUTER_H */
