/*
 * Cinder server: lifecycle (start/stop/wait_ready), phase/watchdog handling, and port-file setup.
 */
#include "server/internal/server_impl.h"
#include "base/keep_awake.h"
#include "base/log.h"
#include "base/model_alias.h"
#include "runtime/session/model_session_bootstrap.h"
#include "server/routes/server_openai.h"
#include "text/tool_call.h"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder {
using namespace server_internal;

size_t compute_max_http_body_bytes(const EngineOptions &e, bool has_vision, bool has_audio)
{
	return http::compute_max_media_http_body_bytes(http::kMinHttpBodyBytes, e.max_video_bytes,
	                                               e.max_audio_bytes, has_vision, has_audio);
}

namespace
{
std::string lower_ascii(std::string_view s)
{
	std::string out(s);
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

int write_port_file_atomic(const std::string &path, uint16_t port, dev_t &dev_out, ino_t &ino_out, std::string *err)
{
	const std::string tmp  = path + ".tmp";
	const std::string text = std::to_string(port) + "\n";
	(void)::unlink(tmp.c_str()); /* a stale temp file would keep its old mode and owner */
	const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
	if (fd < 0) {
		const int e = errno;
		set_err(err, "cannot create port file " + tmp + ": " + std::strerror(e));
		return -e;
	}
	int    rc  = 0;
	size_t off = 0u;
	while (off < text.size()) {
		const ssize_t n = ::write(fd, text.data() + off, text.size() - off);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			rc = -errno;
			break;
		}
		off += static_cast<size_t>(n);
	}
	struct stat st{};
	if (rc == 0 && ::fsync(fd) != 0)
		rc = -errno;
	if (rc == 0 && ::fstat(fd, &st) != 0)
		rc = -errno;
	if (::close(fd) != 0 && rc == 0)
		rc = -errno;
	if (rc == 0 && ::rename(tmp.c_str(), path.c_str()) != 0)
		rc = -errno;
	if (rc != 0) {
		(void)::unlink(tmp.c_str());
		set_err(err, "cannot write port file " + path + ": " + std::strerror(-rc));
		return rc;
	}
	dev_out = st.st_dev;
	ino_out = st.st_ino;
	return rc;
}

bool has_any_log_override(const log::LogConfigOverrides &ov)
{
	return ov.level.has_value() || ov.format.has_value() || ov.file_path.has_value() ||
	       ov.max_file_mb.has_value() || ov.max_backups.has_value() || ov.os_log.has_value() ||
	       ov.log_prompts.has_value() || ov.full_logging.has_value();
}
} /* namespace */

bool parse_idle_release_duration(std::string_view text, uint32_t &seconds_out)
{
	std::string s = lower_ascii(trim_ws(text));
	if (s == "off") {
		seconds_out = 0u;
		return true;
	}
	double unit = 1.0;
	if (!s.empty() && (s.back() == 's' || s.back() == 'm' || s.back() == 'h')) {
		unit = (s.back() == 'h') ? 3600.0 : (s.back() == 'm') ? 60.0 : 1.0;
		s.pop_back();
	}
	/* Digits with at most one '.', and digits on both sides of it: no sign, exponent, hex, inf or nan. */
	const size_t           dot   = s.find('.');
	const std::string_view whole = std::string_view(s).substr(0u, dot);
	const std::string_view frac  = (dot == std::string::npos) ? std::string_view() : std::string_view(s).substr(dot + 1u);
	auto all_digits = [](std::string_view v) {
		return !v.empty() && std::all_of(v.begin(), v.end(), [](char c) { return c >= '0' && c <= '9'; });
	};
	if (!all_digits(whole) || (dot != std::string::npos && !all_digits(frac)))
		return false;
	const double secs = std::strtod(s.c_str(), nullptr) * unit;
	if (!(secs < 4294967295.5))
		return false;
	const double rounded = std::floor(secs + 0.5);
	if (secs > 0.0 && rounded < 1.0)
		return false;
	seconds_out = static_cast<uint32_t>(rounded);
	return true;
}

CinderServer::CinderServer() : scope_server_(std::make_unique<scope::ScopeServer>()) {}

CinderServer::~CinderServer()
{
	stop();
}

int CinderServer::start(const ServerOptions &opts, std::string *err)
{
	stop();

	opts_ = opts;
	ListenEndpoint listen_ep;
	if (int lrc = parse_listen_endpoint(opts_.host, opts_.port, listen_ep, err); lrc != 0)
		return lrc;
	if (listen_ep.is_unix && !opts_.port_file.empty()) {
		set_err(err, "--port-file cannot be combined with a unix: listen address");
		return -EINVAL;
	}
	if (has_any_log_override(opts_.log)) {
		if (int lrc = log::init(log::resolve_log_config(opts_.log, {}), err); lrc != 0)
			return lrc;
	}
	if (int crc = http::parse_cors_origin_config(opts_.cors_origin, cors_cfg_, err); crc != 0)
		return crc;
	if (!http::is_valid_api_key(opts_.api_key)) {
		set_err(err, "invalid --api-key / $CINDER_API_KEY (must contain printable non-whitespace ASCII characters)");
		return -EINVAL;
	}
	if (!opts_.tool_call_parser.empty() && opts_.tool_call_parser != "auto") {
		ToolCallFormat parsed_fmt = ToolCallFormat::None;
		if (!parse_tool_call_format_name(opts_.tool_call_parser, parsed_fmt)) {
			set_err(err, "invalid --tool-call-parser '" + opts_.tool_call_parser + "'");
			return -EINVAL;
		}
	}
	if (!opts_.slot_save_path.empty()) {
		opts_.slot_save_path = strip_slot_dir_slashes(opts_.slot_save_path);
		if (int drc = ensure_slot_save_directory(opts_.slot_save_path, /*allow_create=*/true, err); drc != 0)
			return drc;
	}
	{
		ResponsesStoreConfig rcfg;
		rcfg.max_entries = opts_.responses_store_max;
		rcfg.max_bytes   = opts_.responses_store_mb * 1024ull * 1024ull;
		rcfg.ttl_sec     = opts_.responses_store_ttl_sec;
		responses_store_ = std::make_unique<ResponsesStore>(rcfg);
	}
	model_alias_ = opts_.model_alias.empty()
		       ? engine::derive_default_model_alias(opts_.engine.model_path)
		       : opts_.model_alias;
	if (opts_.max_queue == 0u)
		opts_.max_queue = 16u;
	max_conns_ = std::max<uint32_t>(64u, opts_.max_queue * 4u + 16u);
	if (::pipe(wake_pipe_) != 0) {
		set_err(err, "pipe() failed");
		return -errno;
	}
	for (int i = 0; i < 2; i++) {
		int fl = fcntl(wake_pipe_[i], F_GETFL, 0);
		if (fl >= 0)
			(void)fcntl(wake_pipe_[i], F_SETFL, fl | O_NONBLOCK);
		(void)fcntl(wake_pipe_[i], F_SETFD, FD_CLOEXEC);
	}

	if (int brc = bind_listen_socket(listen_ep, 64, listen_sock_, err); brc != 0) {
		stop();
		return brc;
	}
	bound_loopback_ = listen_sock_.is_loopback;
	bound_port_ = listen_sock_.bound_port;
	/* Advertise the port before the model loads: a supervisor polls this file, then /health. */
	if (!opts_.port_file.empty()) {
		const int prc = write_port_file_atomic(opts_.port_file, bound_port_, port_file_dev_, port_file_ino_, err);
		if (prc != 0) {
			stop();
			return prc;
		}
		port_file_written_ = true;
	}
	if (!bound_loopback_ && opts_.api_key.empty()) {
		CINDER_LOG_WARN(
			"server",
			"listening on non-loopback address '%s' without "
			"--api-key / $CINDER_API_KEY; inference endpoints are unauthenticated",
			opts_.host.c_str());
	}

	stop_requested_.store(false, std::memory_order_release);
	phase_.store(Phase::Loading, std::memory_order_release);
	resolved_mode_.store(opts_.engine.mode, std::memory_order_release);
	resolved_fit_reason_.clear();
	resolved_chat_template_source_.clear();
	resolved_tool_call_parser_.clear();
	init_error_.clear();
	degraded_error_.clear();
	reloading_.store(false, std::memory_order_release);
	zero_copy_.store(false, std::memory_order_release);
	vision_capable_.store(false, std::memory_order_release);
	audio_vlm_capable_.store(false, std::memory_order_release);
	audio_capable_.store(false, std::memory_order_release);
	tts_capable_.store(false, std::memory_order_release);
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		engine_leases_     = 0u;
		wake_requested_    = false;
		release_requested_ = false;
		release_declined_  = 0u;
		unloads_completed_ = 0u;
	}
	touch_activity();
	scope_server_ = std::make_unique<scope::ScopeServer>();
	{
		KeepAwakeOptions kopts;
		kopts.enabled = opts_.keep_awake;
		kopts.grace_ms = opts_.keep_awake_grace_ms;
		kopts.reason = "Cinder inference server (" + model_alias_ + ")";
		keep_awake_ =
			std::make_unique<ActiveKeepAwake>(std::move(kopts), opts_.keep_awake_ops);
	}

	/* Armed per dispatch by the worker (never during a model load or while idle), so it must run before the worker. */
	GpuWatchdogConfig wd_cfg;
	wd_cfg.timeout_sec = opts_.gpu_watchdog_sec;
	wd_cfg.poll_interval_ms = opts_.gpu_watchdog_poll_ms;
	gpu_watchdog_.start(std::move(wd_cfg), [this](const GpuWatchdogTripInfo &info) {
		on_gpu_watchdog_trip(info);
	});

	worker_thread_ = std::thread(&CinderServer::worker_loop, this);
	accept_thread_ = std::thread(&CinderServer::accept_loop, this);
	return 0;
}

int CinderServer::wait_ready(uint32_t timeout_ms, std::string *err)
{
	std::unique_lock<std::mutex> lk(phase_mu_);
	auto pred = [&]() {
		Phase p = phase_.load(std::memory_order_acquire);
		return p != Phase::Loading;
	};
	if (timeout_ms == 0u) {
		phase_cv_.wait(lk, pred);
	} else {
		if (!phase_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), pred)) {
			set_err(err, "timed out waiting for cinder-serve model load");
			return -ETIMEDOUT;
		}
	}
	Phase p = phase_.load(std::memory_order_acquire);
	if (p == Phase::Ready || p == Phase::Dormant || p == Phase::Unloading)
		return 0;
	set_err(err, init_error_.empty() ? "server failed to initialize" : init_error_);
	return -EIO;
}


void CinderServer::stop()
{
	bool was_ready = false;
	{
		std::lock_guard<std::mutex> qlk(queue_mu_);
		std::lock_guard<std::mutex> plk(phase_mu_);
		was_ready = (phase_.load(std::memory_order_acquire) == Phase::Ready);
		stop_requested_.store(true, std::memory_order_release);
		phase_.store(Phase::Stopping, std::memory_order_release);
		++phase_epoch_;
	}
	phase_cv_.notify_all();
	life_cv_.notify_all();
	log::notify_ring_shutdown();

	/* Stop advertising the port before anything else goes away. Only the file this server published is removed: a
	 * successor that was handed the same --port-file may have swapped in its own since. */
	if (port_file_written_) {
		struct stat st{};
		if (::lstat(opts_.port_file.c_str(), &st) == 0 && st.st_dev == port_file_dev_ && st.st_ino == port_file_ino_)
			(void)::unlink(opts_.port_file.c_str());
		port_file_written_ = false;
	}

	/* Cancel active job(s) & fail queued jobs before shutting down ScopeServer jobs. */
	if (was_ready)
		engine_.cancel_all_batch_requests();
	std::deque<std::shared_ptr<PendingJob>>    drained_queue;
	std::deque<std::shared_ptr<EmbedJob>>      drained_embeds;
	std::deque<std::shared_ptr<RerankJob>> drained_reranks;
	std::deque<std::shared_ptr<AudioJob>> drained_audio;
	std::deque<std::shared_ptr<TtsJob>> drained_tts;
	std::deque<std::shared_ptr<ExclusiveTask>> drained_exclusive;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		drained_queue = queue_.drain_all_locked();
		drained_embeds = embed_queue_.drain_all_locked();
		drained_reranks = rerank_queue_.drain_all_locked();
		drained_audio = audio_queue_.drain_all_locked();
		drained_tts = tts_queue_.drain_all_locked();
		drained_exclusive = exclusive_queue_.drain_all_locked();
		if (exclusive_lease_task_)
			drained_exclusive.push_back(std::move(exclusive_lease_task_));
	}
	ServeJobQueue<PendingJob>::fail_drained(drained_queue, "server shutting down");
	ServeJobQueue<EmbedJob>::fail_drained(drained_embeds, "server shutting down");
	ServeJobQueue<RerankJob>::fail_drained(drained_reranks, "server shutting down");
	ServeJobQueue<AudioJob>::fail_drained(drained_audio, "server shutting down");
	ServeJobQueue<TtsJob>::fail_drained(drained_tts, "server shutting down");
	ServeJobQueue<ExclusiveTask>::fail_drained(drained_exclusive, "server shutting down");
	queue_cv_.notify_all();

	if (scope_server_)
		scope_server_->shutdown();

	/* Wake accept_loop */
	if (wake_pipe_[1] >= 0) {
		char b = 1;
		(void)::write(wake_pipe_[1], &b, 1);
	}

	if (accept_thread_.joinable())
		accept_thread_.join();

	/* Interrupt any idle/trickling client sockets and wait for active HTTP threads */
	{
		std::unique_lock<std::mutex> lk(conn_mu_);
		for (int cfd : active_fds_)
			(void)::shutdown(cfd, SHUT_RDWR);
		conn_cv_.wait(lk, [&]() { return active_conns_ == 0u; });
	}

	/* The trip callback takes queue_mu_ and phase_mu_, so the checker is joined with neither held. */
	gpu_watchdog_.stop();
	if (worker_thread_.joinable())
		worker_thread_.join();
	if (scope_server_)
		scope_server_->unbind_and_flush();
	if (keep_awake_)
		keep_awake_->shutdown();

	/* All HTTP and worker threads are stopped: safe to shut down engine now. */
	stt_engine_.reset();
	tts_engine_.reset();
	engine_.shutdown();
	speech_rt_owner_.reset();
	{
		/* The trie and thinking IDs belong to this model's tokenizer; a restart may load another model. */
		std::lock_guard<std::mutex> lk(trie_mu_);
		token_trie_.reset();
		thinking_ids_.reset();
	}
	{
		std::lock_guard<std::mutex> lk(phase_mu_);
		cached_ollama_show_.reset();
	}

	cleanup_listen_socket(listen_sock_);
	for (int i = 0; i < 2; i++) {
		if (wake_pipe_[i] >= 0) {
			::close(wake_pipe_[i]);
			wake_pipe_[i] = -1;
		}
	}
	bound_port_ = 0u;
}

const char *CinderServer::phase_name(Phase p)
{
	switch (p) {
	case Phase::Loading:
		return "loading";
	case Phase::Ready:
		return "ready";
	case Phase::Failed:
		return "failed";
	case Phase::Stopping:
		return "stopping";
	case Phase::Dormant:
		return "dormant";
	case Phase::Unloading:
		return "unloading";
	case Phase::Degraded:
		return "degraded";
	}
	return "unknown";
}

/*
 * queue_mu_ held. Publishes a phase change and wakes everything waiting on one; a requested stop always wins, and a
 * degraded server (GPU watchdog tripped) stays degraded until the process restarts.
 */
void CinderServer::set_phase_locked(Phase next)
{
	{
		std::lock_guard<std::mutex> lk(phase_mu_);
		if (stop_requested_.load(std::memory_order_acquire))
			next = Phase::Stopping;
		else if (phase_.load(std::memory_order_acquire) == Phase::Degraded)
			next = Phase::Degraded;
		phase_.store(next, std::memory_order_release);
		++phase_epoch_;
	}
	phase_cv_.notify_all();
	life_cv_.notify_all();
}

/* Checker thread: the hung-GPU watchdog saw a dispatch go silent. */
void CinderServer::on_gpu_watchdog_trip(const GpuWatchdogTripInfo &info)
{
	const std::string msg = "gpu watchdog tripped after " + std::to_string(info.stall_ms) +
	                        "ms in " + info.op_label;
	{
		std::lock_guard<std::mutex> qlk(queue_mu_);
		{
			std::lock_guard<std::mutex> plk(phase_mu_);
			degraded_error_ = msg;
		}
		set_phase_locked(Phase::Degraded);
	}
	if (opts_.gpu_watchdog_exit) {
		CINDER_LOG_ERROR("server", "%s (model=%s); exiting with status 75", msg.c_str(),
		                 model_alias_.c_str());
		std::fflush(stderr);
		if (opts_.gpu_watchdog_exit_fn)
			opts_.gpu_watchdog_exit_fn(75);
		else
			std::_Exit(75);
		return;
	}
	CINDER_LOG_ERROR("server", "%s (model=%s)", msg.c_str(), model_alias_.c_str());
}

std::string CinderServer::lease_failure_reason() const
{
	const Phase p = phase_.load(std::memory_order_acquire);
	if (p == Phase::Degraded) {
		std::lock_guard<std::mutex> lk(phase_mu_);
		return "server degraded: " + degraded_error_;
	}
	std::string why = "server not ready";
	if (p == Phase::Failed) {
		std::lock_guard<std::mutex> lk(phase_mu_);
		if (!init_error_.empty())
			why += ": " + init_error_;
	}
	return why;
}

int CinderServer::run_engine_task(std::function<int(DualGpuEngine &, std::string *)> fn,
                                  std::string *err)
{
	return run_exclusive_engine_task(std::move(fn), nullptr, err);
}

void CinderServer::touch_activity()
{
	last_activity_ns_.store(steady_now_ns(), std::memory_order_relaxed);
}

/*
 * Takes a lease on a resident engine: until it drops, the idle release leaves the engine loaded. With wake set (an
 * inference request) an engine that is dormant, unloading or reloading is waited for, and a dormant one is woken, so
 * the caller returns once the engine is Ready; the request also counts as activity for the idle clock. Without wake
 * (a status poll) the lease fails unless the engine is resident, and does not count as activity. Fails as well when
 * the engine will not become ready: the first load, a failed load, or a stopping server.
 */

ActiveKeepAwake::Lease CinderServer::keep_awake_lease()
{
	return keep_awake_ ? keep_awake_->acquire_lease() : ActiveKeepAwake::Lease{};
}


} /* namespace cinder */
