/*
 * Cinder CLI: src/cli/device_pool/device_pool_posix.cpp
 *
 * Production POSIX child-process lifecycle, readiness probing, and hardware/ISQ inspection ops.
 */
#include "cli/cinder_device_pool.h"
#include "cli/device_pool/internal/device_pool_internal.h"
#include "base/http_transport.h"
#include "base/log.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_router_config.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "fit/quant_isq.h"
#include "formats/model_store.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <crt_externs.h>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>
#include "core/kv_types.h"

namespace cinder::cli
{

using namespace device_pool_internal;

namespace
{

struct PosixState {
	InstallPaths paths;
	std::string runtime_dir;
	PosixChildOptions opts;
	std::mutex mu;
	std::map<pid_t, std::string> port_files; /* running child -> port file to remove on stop */
	std::atomic<bool> cancelled{false};
};

int mkdir_p(const std::string &dir, mode_t mode)
{
	if (dir.empty())
		return -EINVAL;
	for (size_t pos = 1u; pos <= dir.size(); ++pos) {
		if (pos == dir.size() || dir[pos] == '/') {
			const std::string part = dir.substr(0u, pos);
			if (::mkdir(part.c_str(), mode) != 0 && errno != EEXIST)
				return -errno;
		}
	}
	struct stat st{};
	return (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) ? 0 : -ENOTDIR;
}

void sleep_ms(int ms)
{
	std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

uint16_t read_port_file(const std::string &path)
{
	const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return 0u;
	char buf[32];
	const ssize_t n = ::read(fd, buf, sizeof(buf) - 1u);
	::close(fd);
	if (n <= 0)
		return 0u;
	buf[n] = '\0';
	char *end = nullptr;
	const long v = std::strtol(buf, &end, 10);
	return (end == buf || v < 1 || v > 65535) ? 0u : static_cast<uint16_t>(v);
}

/* GET `path` on the loopback child, with its bearer token unless `token` is empty: the HTTP
 * status, or a negated errno. */
int http_get_status(uint16_t port, const char *path, const std::string &token, int timeout_ms)
{
	const auto deadline =
		std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	auto remaining = [&]() {
		return static_cast<int>(
			std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::milliseconds>(
						     deadline - std::chrono::steady_clock::now())
		                                     .count()));
	};
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return -errno;
	int one = 1;
	::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
	::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = htons(port);
	auto done = [&](int rc) {
		::close(fd);
		return rc;
	};
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		if (errno != EINPROGRESS)
			return done(-errno);
		pollfd pfd{fd, POLLOUT, 0};
		if (::poll(&pfd, 1, remaining()) <= 0)
			return done(-ETIMEDOUT);
		int soerr = 0;
		socklen_t len = sizeof(soerr);
		::getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &len);
		if (soerr != 0)
			return done(-soerr);
	}
	std::string req = std::string("GET ") + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
	if (!token.empty())
		req += "Authorization: Bearer " + token + "\r\n";
	req += "Connection: close\r\n\r\n";
	if (!http::send_all_fd(fd, req.data(), req.size(), remaining()))
		return done(remaining() <= 0 ? -ETIMEDOUT : -EPIPE);
	std::string io_buf;
	http::HttpResponseHead head;
	const int rc = http::read_http_response_head(fd, io_buf, head, remaining(), nullptr);
	return done(rc == 0 ? head.status_code : rc);
}

/*
 * Readiness of the child on `port`: the public GET /health answers 200 once the model is loaded,
 * then one GET /v1/models with the child's bearer token must answer 200 too - proof that the
 * listener is the child holding `token`. Returns 1 when ready, 0 when not ready yet, or -EACCES
 * when the listener rejects the token (it will never become ready for us).
 */
int probe_child_health(uint16_t port, const std::string &token, int timeout_ms)
{
	if (http_get_status(port, "/health", std::string(), timeout_ms) != 200)
		return 0;
	const int status = http_get_status(port, "/v1/models", token, timeout_ms);
	if (status == 200)
		return 1;
	return (status == 401 || status == 403) ? -EACCES : 0;
}

/* SIGTERM to the child's process group, SIGKILL after the grace period, then waitpid(). */
void stop_child(pid_t pid, uint32_t grace_ms)
{
	int st = 0;
	if (::waitpid(pid, &st, WNOHANG) == pid)
		return; /* already exited; now reaped */
	::kill(-pid, SIGTERM);
	const auto deadline =
		std::chrono::steady_clock::now() + std::chrono::milliseconds(grace_ms);
	while (std::chrono::steady_clock::now() < deadline) {
		const pid_t w = ::waitpid(pid, &st, WNOHANG);
		if (w == pid || (w < 0 && errno != EINTR))
			return;
		sleep_ms(10);
	}
	::kill(-pid, SIGKILL);
	while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
}

std::string describe_exit(int status)
{
	if (WIFEXITED(status))
		return "exited with code " + std::to_string(WEXITSTATUS(status));
	if (WIFSIGNALED(status))
		return "was killed by signal " + std::to_string(WTERMSIG(status));
	return "exited";
}

std::vector<std::string> build_child_env(const InstallPaths &paths, const std::string &token)
{
	std::vector<std::string> env;
	for (char **e = *_NSGetEnviron(); e && *e; ++e) {
		/* The router's own key and CORS policy are not the child's: only the router talks to it. */
		if (std::strncmp(*e, "CINDER_API_KEY=", 15u) != 0 &&
		    std::strncmp(*e, "CINDER_CORS_ORIGIN=", 19u) != 0) {
			env.emplace_back(*e);
		}
	}
	auto missing = [&](const char *name) {
		const std::string prefix = std::string(name) + "=";
		for (const auto &kv : env) {
			if (kv.rfind(prefix, 0u) == 0u && kv.size() > prefix.size())
				return false;
		}
		return true;
	};
	if (missing("CINDER_HIP_LIB")) {
		if (const std::string v = find_hip_library(paths); !v.empty())
			env.push_back("CINDER_HIP_LIB=" + v);
	}
	if (missing("CINDER_HSACO")) {
		if (const std::string v = find_hsaco_file(paths); !v.empty())
			env.push_back("CINDER_HSACO=" + v);
	}
	if (missing("MACRDNA_SOCKET"))
		env.push_back("MACRDNA_SOCKET=" + default_socket_path());
	env.push_back("CINDER_API_KEY=" + token);
	return env;
}

int posix_spawn_child(PosixState &st, const RouterModelConfig &m, const FitPlan &plan,
                      const std::string &token, uint16_t &out_port, pid_t &out_pid,
                      std::string &err)
{
	out_port = 0u;
	out_pid = 0;
	if (st.cancelled.load()) {
		err = "router is shutting down";
		return -ECANCELED;
	}
	const std::string bin = find_libexec_binary(st.paths, "cinder-serve");
	if (::access(bin.c_str(), X_OK) != 0) {
		err = "cinder-serve executable not found at " + bin;
		return -ENOENT;
	}
	if (const int rc = mkdir_p(st.runtime_dir, 0700); rc != 0) {
		err = "cannot create runtime directory " + st.runtime_dir + ": " +
		      std::strerror(-rc);
		return rc;
	}
	const std::string stem = child_runtime_stem(m.id);
	const std::string port_file = st.runtime_dir + "/" + stem + ".port";
	const std::string log_path = st.runtime_dir + "/" + stem + ".log";
	::unlink(port_file.c_str()); /* never mistake a previous run's port for this child's */
	struct stat log_st{};
	if (::lstat(log_path.c_str(), &log_st) == 0 && S_ISREG(log_st.st_mode))
		::unlink(log_path.c_str()); /* fresh inode so SSE tailing detects respawn cleanly */
	const int log_fd = ::open(log_path.c_str(),
	                          O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
	if (log_fd < 0) {
		const int e = errno;
		err = "cannot open " + log_path + ": " + std::strerror(e);
		return -e;
	}

	/* Everything the child needs is built before fork(): only async-signal-safe calls follow it. */
	std::string cal_path;
	bool no_cal = false;
	log::LogConfigOverrides log_ov;
	{
		std::lock_guard<std::mutex> lk(st.mu);
		cal_path = st.opts.calibration_path;
		no_cal = st.opts.no_calibration;
		log_ov = st.opts.log;
	}
	log_ov.format = log::LogFormat::Json;
	std::vector<std::string> argv_s{bin};
	for (auto &a : build_child_serve_args(m, plan, port_file, cal_path, no_cal, &log_ov))
		argv_s.push_back(std::move(a));
	std::vector<char *> argv;
	for (auto &s : argv_s)
		argv.push_back(s.data());
	argv.push_back(nullptr);
	std::vector<std::string> env_s = build_child_env(st.paths, token);
	std::vector<char *> envp;
	for (auto &s : env_s)
		envp.push_back(s.data());
	envp.push_back(nullptr);
	const int max_fd = std::min(65536, std::max(256, ::getdtablesize()));

	const pid_t pid = ::fork();
	if (pid < 0) {
		const int e = errno;
		::close(log_fd);
		err = std::string("fork() failed: ") + std::strerror(e);
		return -e;
	}
	if (pid == 0) {
		::setpgid(0,
		          0); /* own process group: SIGTERM / SIGKILL reach the whole child tree */
		sigset_t none;
		sigemptyset(&none);
		::pthread_sigmask(SIG_SETMASK, &none, nullptr);
		const int devnull = ::open("/dev/null", O_RDONLY);
		if (devnull >= 0)
			::dup2(devnull, STDIN_FILENO);
		::dup2(log_fd, STDOUT_FILENO);
		::dup2(log_fd, STDERR_FILENO);
		for (int fd = 3; fd < max_fd;
		     ++fd) /* the child must not inherit the router's sockets */
			::close(fd);
		::execve(bin.c_str(), argv.data(), envp.data());
		::_exit(127);
	}
	::close(log_fd);
	(void)::setpgid(
		pid, pid); /* also set from the parent so the group exists before any kill(-pid) */

	const uint64_t weight_gb = (plan.metal_bytes + plan.hip_bytes + kGiB - 1u) / kGiB;
	const int64_t timeout_ms =
		st.opts.startup_timeout_ms > 0u
			? static_cast<int64_t>(st.opts.startup_timeout_ms)
			: std::clamp<int64_t>(static_cast<int64_t>(30u + 6u * weight_gb) * 1000,
	                                      120000, 900000);
	const auto start = std::chrono::steady_clock::now();
	auto finish_failure = [&](int rc, const std::string &what) {
		stop_child(pid, st.opts.stop_grace_ms);
		::unlink(port_file.c_str());
		const std::string tail = read_child_log_tail(st.runtime_dir, m.id);
		err = what + (tail.empty() ? std::string() : ":\n" + tail);
		return rc;
	};

	uint16_t port = 0u;
	for (;;) {
		if (st.cancelled.load())
			return finish_failure(-ECANCELED,
			                      "cancelled while waiting for cinder-serve to start");
		int wst = 0;
		const pid_t w = ::waitpid(pid, &wst, WNOHANG);
		if (w == pid || (w < 0 && errno != EINTR)) {
			::unlink(port_file.c_str());
			const std::string tail = read_child_log_tail(st.runtime_dir, m.id);
			err = "cinder-serve " +
			      (w == pid ? describe_exit(wst) : std::string("is gone")) +
			      " during startup" + (tail.empty() ? std::string() : ":\n" + tail);
			return -EIO;
		}
		if (port == 0u)
			port = read_port_file(port_file);
		if (port != 0u) {
			const int ready = probe_child_health(port, token, 1000);
			if (ready > 0)
				break;
			if (ready < 0) {
				return finish_failure(
					ready, "cinder-serve on port " + std::to_string(port) +
						       " rejected the router's API key");
			}
		}
		const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
			std::chrono::steady_clock::now() - start);
		if (elapsed.count() >= timeout_ms) {
			return finish_failure(
				-ETIMEDOUT,
				"timed out after " +
					fmt_double(static_cast<double>(timeout_ms) / 1000.0,
			                           "%.1f") +
					"s waiting for cinder-serve to become ready");
		}
		sleep_ms(port == 0u ? 20 : 50);
	}

	{
		std::lock_guard<std::mutex> lk(st.mu);
		st.port_files[pid] = port_file;
	}
	out_port = port;
	out_pid = pid;
	return 0;
}

void posix_stop_child(PosixState &st, pid_t pid)
{
	stop_child(pid, st.opts.stop_grace_ms);
	std::string port_file;
	{
		std::lock_guard<std::mutex> lk(st.mu);
		auto it = st.port_files.find(pid);
		if (it != st.port_files.end()) {
			port_file = std::move(it->second);
			st.port_files.erase(it);
		}
	}
	if (!port_file.empty())
		::unlink(port_file.c_str());
}

/* An exited child stays a zombie until stop_and_reap(), so the pid cannot be recycled meanwhile. */
bool posix_is_alive(pid_t pid)
{
	siginfo_t si{};
	if (::waitid(P_PID, static_cast<id_t>(pid), &si, WEXITED | WNOHANG | WNOWAIT) != 0)
		return false;
	return si.si_pid == 0;
}

HardwareProfile probe_host_hardware()
{
	bool hip_available = false;
	uint64_t hip_total = 0u;
	uint64_t hip_free = 0u;
	uint64_t hip_dart = 0u;
	DaemonTelemetry tel;
	if (probe_macrdnad(default_socket_path(), &tel, 1000) == 0) {
		hip_available = true;
		if (tel.has_mem && tel.vram_total_bytes > 0u) {
			hip_total = tel.vram_total_bytes;
			hip_free = sat_sub(tel.vram_total_bytes, tel.vram_used_bytes);
		} else {
			hip_total = 32ull * kGiB;
			hip_free = hip_total;
		}
		hip_dart = tel.dart_pool_bytes;
	}
	return detect_host_hardware_profile(hip_available, hip_total, hip_free, hip_dart);
}

} /* namespace */

ChildProcessOps make_posix_child_ops(const InstallPaths &paths, const std::string &runtime_dir,
                                     const PosixChildOptions &opts)
{
	auto st = std::make_shared<PosixState>();
	st->paths = paths;
	st->runtime_dir = runtime_dir;
	st->opts = opts;

	ChildProcessOps ops;
	ops.spawn_and_wait_ready = [st](const RouterModelConfig &m, const FitPlan &plan,
	                                const std::string &token, uint16_t &out_port,
	                                pid_t &out_pid, std::string &err) {
		return posix_spawn_child(*st, m, plan, token, out_port, out_pid, err);
	};
	ops.stop_and_reap = [st](pid_t pid) { posix_stop_child(*st, pid); };
	ops.is_alive = posix_is_alive;
	ops.probe_hardware = probe_host_hardware;
	ops.inspect_model = [](const std::string &path, KvCacheType k, KvCacheType v,
	                       ModelFootprint &out, std::string *err) {
		return inspect_model_footprint(path, k, v, out, err);
	};
	ops.inspect_model_isq = [](const RouterModelConfig &m, const HardwareProfile &hw,
	                           AutoPolicy policy, uint64_t locked_metal, uint64_t locked_hip,
	                           ModelFootprint &out, std::string &out_resolved_weights,
	                           std::string *err) -> int {
		IsqOptions isq{};
		if (!parse_isq_option(m.weights, isq)) {
			if (err)
				*err = "invalid weights option: " + m.weights;
			return -EINVAL;
		}
		const KvCacheType kv_k = m.kv_type_k.value_or(KvCacheType::F16);
		const KvCacheType kv_v = m.kv_type_v.value_or(KvCacheType::F16);
		const RecurrentStateFormat state_fmt =
			resolve_router_extra_overrides(m).state_format;
		if (!isq.is_auto) {
			out_resolved_weights = isq_scheme_name(isq.scheme);
			return inspect_model_footprint(m.model_path, kv_k, kv_v, out, err,
			                               state_fmt, isq);
		}
		std::unique_ptr<ModelStore> store;
		int rc = open_model_store(m.model_path, store, err, ModelStoreOpenMode::Metadata);
		if (rc != 0 || !store)
			return rc != 0 ? rc : -EIO;
		ModelConfig cfg;
		rc = store->parse_model_config(cfg, err);
		if (rc != 0)
			return rc;
		uint64_t extra_vision_bytes = 0u;
		if (m.vision_gpu != "disabled" && !m.mmproj_path.empty()) {
			rc = inspect_mmproj_vision_bytes(m.mmproj_path, extra_vision_bytes, err);
			if (rc != 0)
				return rc;
		}
		bool d2_sized = false;
		bool d2_kv_paged = false;
		uint64_t d2_bytes = 0u;
		uint64_t d2_kv_bytes = 0u;
		uint32_t d2_verify_rows = 0u;
		rc = inspect_router_drafter(m, kv_k, kv_v, /*require_on_disk=*/true, d2_sized,
		                            d2_bytes, d2_kv_bytes, d2_kv_paged, err,
		                            &d2_verify_rows);
		if (rc != 0)
			return rc;

		ModelFootprint lora_delta;
		if (!m.loras.empty()) {
			lora_delta.per_layer_bytes.assign(cfg.n_layers, 0u);
			rc = apply_loras_footprint(m.loras, lora_delta, err);
			if (rc != 0)
				return rc;
		}

		FitRequest base_req =
			make_fit_request(m, ModelFootprint{}, policy, locked_metal, locked_hip,
		                         d2_sized, d2_bytes, d2_kv_bytes, 0.0f,
		                         FitCalibrationHint{}, false, d2_verify_rows, d2_kv_paged);
		AutoIsqExtraFootprint extras{};
		extras.external_mmproj_bytes = extra_vision_bytes;
		extras.lora_delta = m.loras.empty() ? nullptr : &lora_delta;
		extras.build_request = [&](const ModelFootprint &fp) {
			return make_fit_request(m, fp, policy, locked_metal, locked_hip, d2_sized,
			                        d2_bytes, d2_kv_bytes, 0.0f, FitCalibrationHint{},
			                        false, d2_verify_rows, d2_kv_paged);
		};

		IsqScheme chosen_scheme = IsqScheme::None;
		rc = resolve_auto_isq_scheme(*store, cfg, hw, base_req, isq, chosen_scheme, nullptr,
		                             state_fmt, 0u, &extras, &out);
		if (rc != 0)
			return rc;
		out_resolved_weights = isq_scheme_name(chosen_scheme);
		return 0;
	};
	ops.now_ms = steady_now_ms;
	ops.cancel_spawns = [st]() { st->cancelled.store(true); };
	ops.update_calibration_options = [st](const std::string &cal_path, bool no_cal) {
		std::lock_guard<std::mutex> lk(st->mu);
		st->opts.calibration_path = cal_path;
		st->opts.no_calibration = no_cal;
	};
	ops.update_log_options = [st](const log::LogConfigOverrides &log_ov) {
		std::lock_guard<std::mutex> lk(st->mu);
		st->opts.log = log_ov;
	};
	return ops;
}

} /* namespace cinder::cli */
