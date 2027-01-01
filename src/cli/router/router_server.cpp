/*
 * Cinder CLI: src/cli/router/router_server.cpp
 *
 * CinderRouterServer lifecycle (start/stop/reload/accept_loop), catalog & response routing.
 */
#include "cli/cinder_router.h"
#include "cli/router/internal/router_internal.h"
#include "base/http_transport.h"
#include "base/keep_awake.h"
#include "base/log.h"
#include "base/net_socket.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_models.h"
#include "cli/cinder_ollama_store.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_router_config.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cinder::cli
{

using namespace router_internal;

CinderRouterServer::CinderRouterServer(const InstallPaths &paths, RouterServerOptions opts,
                                       std::optional<ChildProcessOps> child_ops)
    : paths_(paths), opts_(std::move(opts)), injected_child_ops_(std::move(child_ops)),
      cfg_(opts_.config)
{
}

CinderRouterServer::~CinderRouterServer()
{
	stop();
}

RouterConfig CinderRouterServer::copy_config() const
{
	std::lock_guard<std::mutex> lk(cfg_mu_);
	return cfg_;
}

uint16_t CinderRouterServer::bound_port() const
{
	return bound_port_.load(std::memory_order_acquire);
}

PoolStatusSnapshot CinderRouterServer::pool_snapshot() const
{
	if (!pool_)
		return PoolStatusSnapshot{};
	return pool_->snapshot();
}

size_t CinderRouterServer::max_request_body_bytes() const
{
	return max_request_body_bytes_.load(std::memory_order_acquire);
}

ActiveKeepAwake::Lease CinderRouterServer::keep_awake_lease()
{
	return keep_awake_ ? keep_awake_->acquire_lease() : ActiveKeepAwake::Lease{};
}

int CinderRouterServer::refresh_discovered_catalog_locked(std::string *err)
{
	RouterConfig next = copy_config();
	refresh_discovered_models_in_config(next);
	std::string rerr;
	const int rc = pool_->reload_config(next, &rerr);
	if (rc != 0) {
		if (err)
			*err = rerr;
		return rc;
	}
	{
		std::lock_guard<std::mutex> clk(cfg_mu_);
		cfg_ = std::move(next);
	}
	return 0;
}

int CinderRouterServer::refresh_discovered_catalog(std::string *err)
{
	std::lock_guard<std::mutex> rlk(reload_mu_);
	return refresh_discovered_catalog_locked(err);
}

bool CinderRouterServer::name_collides_with_base_catalog(const RouterConfig &cfg,
                                                         std::string_view name) const
{
	const RouterModelConfig *m = nullptr;
	const RouterProfile *p = nullptr;
	std::string lora;
	if (resolve_router_model_name(cfg, name, m, p, &lora))
		return true;
	if (!cfg.models_dir.empty()) {
		for (const CachedModel &cm : list_cached_models(cfg.models_dir)) {
			if (cm.id == name)
				return true;
		}
	}
	return false;
}

bool CinderRouterServer::resolve_custom_or_router_model(
	const RouterConfig &cfg, std::string_view requested, const RouterModelConfig *&out_model,
	std::optional<RouterProfile> &out_profile, std::vector<std::string> &out_adapters,
	std::optional<CustomOllamaModel> *out_custom) const
{
	out_model = nullptr;
	out_profile.reset();
	out_adapters.clear();
	if (out_custom)
		out_custom->reset();

	if (ollama_store_) {
		if (auto cm = ollama_store_->find(requested); cm.has_value()) {
			const RouterModelConfig *base = nullptr;
			for (const auto &m : cfg.models) {
				if (m.id == cm->from) {
					base = &m;
					break;
				}
			}
			if (!base) {
				const RouterProfile *bp = nullptr;
				std::string bl;
				if (resolve_router_model_name(cfg, cm->from, base, bp, &bl)) {
					/* Resolved via alias */
				}
			}
			if (base) {
				out_model = base;
				out_profile = cm->profile;
				out_adapters = cm->adapters;
				if (out_custom)
					*out_custom = std::move(*cm);
				return true;
			}
			return false;
		}
	}

	const RouterProfile *prof_ptr = nullptr;
	std::string lora;
	if (!resolve_router_model_name(cfg, requested, out_model, prof_ptr, &lora))
		return false;
	if (prof_ptr)
		out_profile = *prof_ptr;
	if (!lora.empty())
		out_adapters.push_back(std::move(lora));
	return true;
}

int CinderRouterServer::start(std::string *err)
{
	if (started_) {
		set_err(err, "router server already started");
		return -EALREADY;
	}
	if (!http::is_valid_api_key(opts_.api_key)) {
		set_err(err, "invalid --api-key (must be printable non-whitespace ASCII)");
		return -EINVAL;
	}
	if (int crc = http::parse_cors_origin_config(opts_.cors_origin, cors_cfg_, err); crc != 0)
		return crc;
	if (opts_.max_connections == 0u)
		opts_.max_connections = 64u;
	if (opts_.socket_path.empty())
		opts_.socket_path = default_socket_path();

	if (!opts_.logger_initialized &&
	    (has_any_log_override(cfg_.log) ||
	     (opts_.cli_overrides && has_any_log_override(opts_.cli_overrides->log)))) {
		const log::LogConfigOverrides cli_ov =
			opts_.cli_overrides ? opts_.cli_overrides->log : log::LogConfigOverrides{};
		if (int lrc = log::init(log::resolve_log_config(cli_ov, cfg_.log), err); lrc != 0)
			return lrc;
	}
	const log::LogRuntimeState rlog = log::runtime_state();
	if (!cfg_.log.level.has_value())
		cfg_.log.level = rlog.configured_level;
	if (!cfg_.log.log_prompts.has_value())
		cfg_.log.log_prompts = rlog.log_prompts;
	if (!cfg_.log.full_logging.has_value())
		cfg_.log.full_logging = rlog.full_logging;

	ChildProcessOps ops;
	if (injected_child_ops_.has_value()) {
		ops = *injected_child_ops_;
		runtime_dir_ = opts_.runtime_dir;
	} else {
		if (!opts_.runtime_dir.empty()) {
			runtime_dir_ = opts_.runtime_dir;
			owns_runtime_dir_ = false;
			(void)::mkdir(runtime_dir_.c_str(), 0700);
		} else {
			std::string tmpl = "/tmp/cinder-router-XXXXXX";
			std::vector<char> buf(tmpl.begin(), tmpl.end());
			buf.push_back('\0');
			char *created = ::mkdtemp(buf.data());
			if (!created) {
				set_err(err, "failed to create router runtime dir: " +
				                     std::string(std::strerror(errno)));
				return -errno;
			}
			(void)::chmod(created, 0700);
			runtime_dir_ = created;
			owns_runtime_dir_ = true;
		}
		PosixChildOptions popts;
		popts.stop_grace_ms =
			std::max<uint32_t>(1000u, saturate_sec_to_ms(cfg_.shutdown_timeout_sec));
		popts.calibration_path = cfg_.calibration_path;
		popts.no_calibration = cfg_.no_calibration;
		popts.log = cfg_.log;
		popts.log.format = log::LogFormat::Json;
		ops = make_posix_child_ops(paths_, runtime_dir_, popts);
	}
	{
		const std::string store_dir =
			!cfg_.models_dir.empty() ? cfg_.models_dir : runtime_dir_;
		if (!store_dir.empty()) {
			ollama_store_ = std::make_unique<OllamaModelStore>(store_dir);
			std::string serr;
			if (const int lrc = ollama_store_->load(&serr); lrc != 0) {
				set_err(err, serr.empty()
				                     ? "failed to load custom Ollama model store"
				                     : serr);
				ollama_store_.reset();
				if (owns_runtime_dir_) {
					remove_dir_files_and_rmdir(runtime_dir_);
					owns_runtime_dir_ = false;
				}
				return lrc;
			}
		}
	}
	{
		const webui::StaticServeConfig init_wcfg =
			webui::resolve_webui_config(cfg_.ui_dir, cfg_.no_ui);
		std::lock_guard<std::mutex> lk(cfg_mu_);
		webui_cfg_ = init_wcfg;
	}
	max_request_body_bytes_.store(compute_router_max_request_body_bytes(cfg_),
	                              std::memory_order_release);
	pool_ = std::make_unique<DevicePoolManager>(std::move(ops));
	if (int rc = pool_->init(cfg_, err); rc != 0) {
		pool_.reset();
		if (owns_runtime_dir_) {
			remove_dir_files_and_rmdir(runtime_dir_);
			owns_runtime_dir_ = false;
		}
		return rc;
	}

	ListenEndpoint listen_ep;
	int brc = parse_listen_endpoint(cfg_.host, cfg_.port, listen_ep, err);
	if (brc == 0)
		brc = bind_listen_socket(listen_ep, 128, listen_sock_, err);
	if (brc != 0) {
		pool_->shutdown_all();
		pool_.reset();
		if (owns_runtime_dir_) {
			remove_dir_files_and_rmdir(runtime_dir_);
			owns_runtime_dir_ = false;
		}
		return brc;
	}
	bound_loopback_ = listen_sock_.is_loopback;
	bound_port_.store(listen_sock_.bound_port, std::memory_order_release);
	set_nosigpipe(listen_sock_.fd);
	set_nonblock(listen_sock_.fd);

	if (::pipe(wake_pipe_) != 0) {
		int e = errno;
		cleanup_listen_socket(listen_sock_);
		bound_port_.store(0u, std::memory_order_release);
		pool_->shutdown_all();
		pool_.reset();
		if (owns_runtime_dir_) {
			remove_dir_files_and_rmdir(runtime_dir_);
			owns_runtime_dir_ = false;
		}
		set_err(err, "pipe() failed: " + std::string(std::strerror(e)));
		return -e;
	}
	set_nonblock(wake_pipe_[0]);
	set_nonblock(wake_pipe_[1]);
	set_cloexec(wake_pipe_[0]);
	set_cloexec(wake_pipe_[1]);

	{
		KeepAwakeOptions kopts;
		kopts.enabled = opts_.config.keep_awake;
		kopts.grace_ms = opts_.keep_awake_grace_ms;
		kopts.reason = "Cinder router active request";
		keep_awake_ =
			std::make_unique<ActiveKeepAwake>(std::move(kopts), opts_.keep_awake_ops);
	}

	stop_requested_.store(false, std::memory_order_release);
	started_ = true;
	pool_->start_idle_reaper(opts_.idle_reaper_interval_ms);
	accept_thread_ = std::thread([this]() { accept_loop(); });
	return 0;
}

void CinderRouterServer::stop()
{
	if (!started_)
		return;
	started_ = false;
	stop_requested_.store(true, std::memory_order_release);
	log::notify_ring_shutdown();

	if (wake_pipe_[1] >= 0) {
		char b = 1;
		(void)::write(wake_pipe_[1], &b, 1u);
	}
	if (accept_thread_.joinable())
		accept_thread_.join();

	const uint32_t drain_sec = copy_config().shutdown_timeout_sec;
	bool need_force_stop = false;
	{
		std::unique_lock<std::mutex> lk(conn_mu_);
		if (active_conns_ > 0u && drain_sec > 0u) {
			conn_cv_.wait_for(lk, std::chrono::seconds(drain_sec),
			                  [&]() { return active_conns_ == 0u; });
		}
		if (active_conns_ > 0u) {
			for (int fd : active_client_fds_)
				(void)::shutdown(fd, SHUT_RDWR);
			for (int fd : active_upstream_fds_)
				(void)::shutdown(fd, SHUT_RDWR);
			need_force_stop = true;
		}
	}

	/* Cancel in-flight cold loads/acquire waiters BEFORE waiting for active handlers to exit. */
	if (need_force_stop && pool_)
		pool_->shutdown_all();

	if (need_force_stop) {
		std::unique_lock<std::mutex> lk(conn_mu_);
		conn_cv_.wait(lk, [&]() { return active_conns_ == 0u; });
	}

	if (pool_) {
		pool_->shutdown_all();
		pool_.reset();
	}
	if (keep_awake_)
		keep_awake_->shutdown();
	cleanup_listen_socket(listen_sock_);
	for (int i = 0; i < 2; ++i) {
		if (wake_pipe_[i] >= 0) {
			::close(wake_pipe_[i]);
			wake_pipe_[i] = -1;
		}
	}
	bound_port_.store(0u, std::memory_order_release);

	{
		std::lock_guard<std::mutex> lk(resp_mu_);
		resp_map_.clear();
		resp_lru_.clear();
	}

	if (owns_runtime_dir_) {
		remove_dir_files_and_rmdir(runtime_dir_);
		owns_runtime_dir_ = false;
	}
}

void CinderRouterServer::record_response_route(const std::string &resp_id,
                                               const std::string &model_id, pid_t child_pid)
{
	if (resp_id.empty() || model_id.empty() || child_pid <= 0)
		return;
	std::lock_guard<std::mutex> lk(resp_mu_);
	if (auto it = resp_map_.find(resp_id); it != resp_map_.end()) {
		it->second->model_id = model_id;
		it->second->child_pid = child_pid;
		resp_lru_.splice(resp_lru_.begin(), resp_lru_, it->second);
		return;
	}
	while (resp_lru_.size() >= kMaxResponseRoutes) {
		resp_map_.erase(resp_lru_.back().resp_id);
		resp_lru_.pop_back();
	}
	resp_lru_.push_front(ResponseRouteEntry{resp_id, model_id, child_pid});
	resp_map_[resp_id] = resp_lru_.begin();
}

bool CinderRouterServer::lookup_response_route(const std::string &resp_id,
                                               std::string &out_model_id, pid_t &out_child_pid)
{
	if (resp_id.empty())
		return false;
	std::lock_guard<std::mutex> lk(resp_mu_);
	auto it = resp_map_.find(resp_id);
	if (it == resp_map_.end())
		return false;
	resp_lru_.splice(resp_lru_.begin(), resp_lru_, it->second);
	out_model_id = it->second->model_id;
	out_child_pid = it->second->child_pid;
	return true;
}

void CinderRouterServer::prune_response_route(const std::string &resp_id,
                                              std::optional<pid_t> expected_pid)
{
	if (resp_id.empty())
		return;
	std::lock_guard<std::mutex> lk(resp_mu_);
	auto it = resp_map_.find(resp_id);
	if (it == resp_map_.end())
		return;
	if (expected_pid.has_value() && it->second->child_pid != *expected_pid)
		return;
	resp_lru_.erase(it->second);
	resp_map_.erase(it);
}

bool CinderRouterServer::is_slot_ready_with_pid(const std::string &model_id,
                                                pid_t expected_pid) const
{
	if (!pool_ || model_id.empty() || expected_pid <= 0)
		return false;
	const PoolStatusSnapshot snap = pool_->snapshot();
	for (const auto &sl : snap.slots) {
		if (sl.id == model_id)
			return sl.state == SlotState::Ready && sl.pid == expected_pid;
	}
	return false;
}

int CinderRouterServer::reload_config(std::string *err)
{
	std::lock_guard<std::mutex> rlk(reload_mu_);
	RouterConfig cur = copy_config();
	RouterConfig next;
	const std::string models_dir =
		cur.models_dir.empty() ? default_models_dir() : cur.models_dir;
	int rc = load_router_config(cur.config_path, models_dir, opts_.allow_auto_pull, next, err);
	if (rc != 0)
		return rc;
	if (opts_.cli_overrides.has_value()) {
		apply_cli_overrides_to_config(next, *opts_.cli_overrides);
	} else {
		next.calibration_path = cur.calibration_path;
		next.no_calibration = cur.no_calibration;
	}
	next.host = cur.host;
	next.port = cur.port;
	next.keep_awake = cur.keep_awake; /* the assertion owner is built once, in start() */
	if (!pool_) {
		set_err(err, "router server is not running");
		return -EINVAL;
	}
	rc = pool_->reload_config(next, err);
	if (rc != 0)
		return rc;
	const webui::StaticServeConfig next_webui =
		webui::resolve_webui_config(next.ui_dir, next.no_ui);
	{
		std::lock_guard<std::mutex> lk(cfg_mu_);
		cfg_ = next;
		webui_cfg_ = next_webui;
	}
	max_request_body_bytes_.store(compute_router_max_request_body_bytes(next),
	                              std::memory_order_release);
	return 0;
}

int CinderRouterServer::reload_config(const RouterConfig &new_cfg, std::string *err)
{
	std::lock_guard<std::mutex> rlk(reload_mu_);
	if (!pool_) {
		set_err(err, "router server is not running");
		return -EINVAL;
	}
	int rc = pool_->reload_config(new_cfg, err);
	if (rc != 0)
		return rc;
	const webui::StaticServeConfig next_webui =
		webui::resolve_webui_config(new_cfg.ui_dir, new_cfg.no_ui);
	{
		std::lock_guard<std::mutex> lk(cfg_mu_);
		cfg_ = new_cfg;
		webui_cfg_ = next_webui;
	}
	max_request_body_bytes_.store(compute_router_max_request_body_bytes(new_cfg),
	                              std::memory_order_release);
	return 0;
}

void CinderRouterServer::register_conn_fd(int fd)
{
	std::lock_guard<std::mutex> lk(conn_mu_);
	active_client_fds_.insert(fd);
}

void CinderRouterServer::unregister_conn_fd(int fd)
{
	std::lock_guard<std::mutex> lk(conn_mu_);
	active_client_fds_.erase(fd);
}

void CinderRouterServer::register_upstream_fd(int fd)
{
	std::lock_guard<std::mutex> lk(conn_mu_);
	active_upstream_fds_.insert(fd);
}

void CinderRouterServer::unregister_upstream_fd(int fd)
{
	std::lock_guard<std::mutex> lk(conn_mu_);
	active_upstream_fds_.erase(fd);
}

void CinderRouterServer::accept_loop()
{
	while (!stop_requested_.load(std::memory_order_acquire)) {
		pollfd pfds[2]{};
		pfds[0].fd = listen_sock_.fd;
		pfds[0].events = POLLIN;
		pfds[1].fd = wake_pipe_[0];
		pfds[1].events = POLLIN;

		int rc = ::poll(pfds, 2, 250);
		if (rc < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (rc == 0)
			continue;
		if (pfds[1].revents & POLLIN) {
			char drain[64];
			while (::read(wake_pipe_[0], drain, sizeof(drain)) > 0) {}
			if (stop_requested_.load(std::memory_order_acquire))
				break;
		}
		if (!(pfds[0].revents & POLLIN))
			continue;

		for (;;) {
			int cfd = ::accept(listen_sock_.fd, nullptr, nullptr);
			if (cfd < 0) {
				if (errno == EAGAIN || EWOULDBLOCK == errno || errno == EINTR)
					break;
				break;
			}
			configure_client_socket(cfd);
			set_nosigpipe(cfd);
			set_cloexec(cfd);

			bool accepted = false;
			{
				std::lock_guard<std::mutex> lk(conn_mu_);
				if (!stop_requested_.load(std::memory_order_acquire) &&
				    active_conns_ < opts_.max_connections) {
					++active_conns_;
					active_client_fds_.insert(cfd);
					accepted = true;
				}
			}
			if (!accepted) {
				send_error_json(cfd, 503, false, "server_error",
				                "too_many_connections", "overloaded_error",
				                "router connection limit reached",
				                http::HttpReplyContext{});
				::close(cfd);
				continue;
			}

			try {
				std::thread([this, cfd]() {
					try {
						handle_connection(cfd);
					} catch (const std::exception &ex) {
						std::fprintf(
							stderr,
							"[cinder-router] connection error: %s\n",
							ex.what());
					} catch (...) {
						std::fprintf(stderr, "[cinder-router] unknown "
						                     "connection error\n");
					}
					{
						std::lock_guard<std::mutex> lk(conn_mu_);
						active_client_fds_.erase(cfd);
						::close(cfd);
						if (--active_conns_ == 0u)
							conn_cv_.notify_all();
					}
				}).detach();
			} catch (...) {
				std::lock_guard<std::mutex> lk(conn_mu_);
				active_client_fds_.erase(cfd);
				::close(cfd);
				if (--active_conns_ == 0u)
					conn_cv_.notify_all();
			}
		}
	}
}

} /* namespace cinder::cli */
