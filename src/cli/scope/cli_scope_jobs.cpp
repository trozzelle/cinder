/*
 * Cinder CLI: cli/scope/cli_scope_jobs.cpp
 *
 * Standalone ephemeral `cinder-serve` launcher, Scope job polling loop,
 * and SIGINT/SIGTERM job cancellation orchestration.
 */
#include "cli/cinder_scope.h"
#include "cli/scope/internal/cli_scope_internal.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_models.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_service.h"
#include "base/json.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cinder::cli::scope_detail
{

StandaloneServeGuard::~StandaloneServeGuard()
{
	stop();
}

void StandaloneServeGuard::reset(pid_t pid, std::string log_path)
{
	stop();
	pid_ = pid;
	if (pid_ > 0)
		log_path_ = std::move(log_path);
	else
		log_path_.clear();
}

void StandaloneServeGuard::stop()
{
	if (pid_ > 0) {
		int ws = 0;
		pid_t w0 = ::waitpid(pid_, &ws, WNOHANG);
		if (w0 == pid_ || (w0 < 0 && errno != EINTR)) {
			pid_ = -1;
		} else {
			if (::kill(-pid_, SIGTERM) != 0 && errno == ESRCH)
				::kill(pid_, SIGTERM);
			bool reaped = false;
			for (int i = 0; i < 30; ++i) {
				pid_t w = ::waitpid(pid_, &ws, WNOHANG);
				if (w == pid_ || (w < 0 && errno != EINTR)) {
					reaped = true;
					break;
				}
				if (w < 0 && errno == EINTR) {
					--i;
					continue;
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(100));
			}
			if (!reaped) {
				if (::kill(-pid_, SIGKILL) != 0 && errno == ESRCH)
					::kill(pid_, SIGKILL);
				for (;;) {
					pid_t w = ::waitpid(pid_, &ws, 0);
					if (w == pid_ || (w < 0 && errno != EINTR))
						break;
				}
			}
			pid_ = -1;
		}
	}
	if (!log_path_.empty()) {
		::unlink(log_path_.c_str());
		log_path_.clear();
	}
}

namespace
{

int pick_free_loopback_port(uint16_t &port_out, std::string &err)
{
	port_out = 0u;
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0) {
		err = std::string("socket failed: ") + std::strerror(errno);
		return -errno;
	}
	int one = 1;
	::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	struct sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = 0;
	if (::bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
		int e = errno;
		::close(fd);
		err = std::string("bind(port 0) failed: ") + std::strerror(e);
		return -e;
	}
	socklen_t alen = sizeof(addr);
	if (::getsockname(fd, reinterpret_cast<struct sockaddr *>(&addr), &alen) != 0) {
		int e = errno;
		::close(fd);
		err = std::string("getsockname failed: ") + std::strerror(e);
		return -e;
	}
	port_out = ntohs(addr.sin_port);
	::close(fd);
	return 0;
}

int launch_standalone_serve(const InstallPaths &paths, const std::string &model,
                            const std::string &mode, int ctx, ParsedLoopbackUrl &pu_out,
                            StandaloneServeGuard &guard_out, const char *cmd_label)
{
	std::string model_path = resolve_model_arg(model, default_models_dir());
	if (model_path.empty()) {
		std::fprintf(stderr, "%s: model not found: %s\n", cmd_label, model.c_str());
		return 1;
	}

	std::string serve_bin = find_libexec_binary(paths, "cinder-serve");
	if (serve_bin.empty() || ::access(serve_bin.c_str(), X_OK) != 0) {
		std::fprintf(stderr, "%s: cinder-serve binary not found\n", cmd_label);
		return 1;
	}

	uint16_t port = 0u;
	std::string perr;
	if (pick_free_loopback_port(port, perr) != 0) {
		std::fprintf(stderr, "%s: %s\n", cmd_label, perr.c_str());
		return 1;
	}

	pu_out.host = "127.0.0.1";
	pu_out.port = port;
	pu_out.base_url = "http://127.0.0.1:" + std::to_string(port);

	std::vector<std::string> argv_str = {
		serve_bin, "--model",   model_path, "--model-alias",      model,
		"--host",  pu_out.host, "--port",   std::to_string(port),
	};
	if (!mode.empty()) {
		argv_str.push_back("--mode");
		argv_str.push_back(mode);
	}
	if (ctx > 0) {
		argv_str.push_back("--context-len");
		argv_str.push_back(std::to_string(ctx));
	}

	if (engine_args_require_hip(argv_str)) {
		std::string sock = default_socket_path();
		int drc = probe_macrdnad(sock);
		if (drc != 0) {
			std::fprintf(stderr, "%s: %s\n", cmd_label,
			             format_daemon_unavailable_error(sock, drc).c_str());
			return 1;
		}
	}

	std::string state_dir = scope_state_dir();
	(void)mkdir_p(state_dir);
	std::string log_path = state_dir + "/cinder-serve-standalone-" +
	                       std::to_string(static_cast<long>(::getpid())) + ".log";

	pid_t pid = ::fork();
	if (pid < 0) {
		std::fprintf(stderr, "%s: fork failed: %s\n", cmd_label, std::strerror(errno));
		return 1;
	}
	if (pid == 0) {
		::setpgid(0, 0);
		int devnull = ::open("/dev/null", O_RDONLY);
		if (devnull >= 0) {
			::dup2(devnull, STDIN_FILENO);
			if (devnull > STDERR_FILENO)
				::close(devnull);
		}
		int logfd =
			::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
		if (logfd < 0)
			logfd = ::open("/dev/null", O_WRONLY);
		if (logfd >= 0) {
			::dup2(logfd, STDOUT_FILENO);
			::dup2(logfd, STDERR_FILENO);
			if (logfd > STDERR_FILENO)
				::close(logfd);
		}
		::setenv("CINDER_SCOPE_DIR", state_dir.c_str(), 1);
		if (const char *e = std::getenv("CINDER_HIP_LIB"); !e || e[0] == '\0') {
			std::string hip = find_hip_library(paths);
			if (!hip.empty())
				::setenv("CINDER_HIP_LIB", hip.c_str(), 1);
		}
		if (const char *e = std::getenv("CINDER_HSACO"); !e || e[0] == '\0') {
			std::string hsaco = find_hsaco_file(paths);
			if (!hsaco.empty())
				::setenv("CINDER_HSACO", hsaco.c_str(), 1);
		}
		if (const char *e = std::getenv("MACRDNA_SOCKET"); !e || e[0] == '\0') {
			std::string sock = default_socket_path();
			if (!sock.empty())
				::setenv("MACRDNA_SOCKET", sock.c_str(), 1);
		}
		std::vector<char *> cargv;
		cargv.reserve(argv_str.size() + 1u);
		for (auto &s : argv_str)
			cargv.push_back(const_cast<char *>(s.c_str()));
		cargv.push_back(nullptr);
		::execv(serve_bin.c_str(), cargv.data());
		::_exit(127);
	}
	::setpgid(pid, pid);
	guard_out.reset(pid, log_path);
	auto print_log_tail = [&]() {
		std::string log_data;
		if (read_file_str(log_path, log_data) && !log_data.empty()) {
			static constexpr size_t kTailBytes = 2048u;
			size_t start = (log_data.size() > kTailBytes)
			                       ? (log_data.size() - kTailBytes)
			                       : 0u;
			std::fprintf(stderr, "--- cinder-serve.log tail ---\n%s\n",
			             log_data.c_str() + start);
		}
	};

	auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
	while (std::chrono::steady_clock::now() < deadline) {
		if (g_scope_signal != 0) {
			int sig = static_cast<int>(g_scope_signal);
			std::fprintf(stderr, "%s: interrupted by signal %d\n", cmd_label, sig);
			return (sig > 0) ? (128 + sig) : 130;
		}
		int wstatus = 0;
		pid_t wp = ::waitpid(pid, &wstatus, WNOHANG);
		if (wp == pid || (wp < 0 && errno != EINTR)) {
			std::fprintf(stderr, "%s: standalone cinder-serve exited prematurely\n",
			             cmd_label);
			print_log_tail();
			guard_out.reset(-1);
			return 1;
		}
		int status = 0;
		std::string body;
		if (http_get_loopback(pu_out.host, pu_out.port, "/health", 1000, status, body) ==
		    0) {
			if (status == 500) {
				std::string err_msg = extract_error_detail(body, status);
				std::fprintf(
					stderr,
					"%s: standalone cinder-serve /health returned 500: %s\n",
					cmd_label, err_msg.c_str());
				print_log_tail();
				return 1;
			}
			if (status == 200)
				return 0;
		}
		if (g_scope_signal != 0) {
			int sig = static_cast<int>(g_scope_signal);
			std::fprintf(stderr, "%s: interrupted by signal %d\n", cmd_label, sig);
			return (sig > 0) ? (128 + sig) : 130;
		}
		interruptible_sleep_ms(250);
	}
	std::fprintf(stderr, "%s: timed out waiting for standalone cinder-serve /health\n",
	             cmd_label);
	print_log_tail();
	return 1;
}

std::string format_job_progress_line(const cinder::JsonValue &job_obj)
{
	std::string phase = "running";
	if (const cinder::JsonValue *pv = job_obj.find("phase");
	    pv && pv->is_string() && !pv->as_string().empty())
		phase = pv->as_string();
	double prog = 0.0;
	if (const cinder::JsonValue *pr = job_obj.find("progress"); pr && pr->is_number())
		prog = std::clamp(pr->as_double(0.0), 0.0, 1.0);
	const int pct = static_cast<int>(std::llround(prog * 100.0));

	std::string step_info;
	if (const cinder::JsonValue *sv = job_obj.find("steps"); sv && sv->is_array()) {
		const auto &steps = sv->as_array();
		for (const auto &st : steps) {
			if (!st.is_object())
				continue;
			const cinder::JsonValue *st_status = st.find("status");
			std::string sst =
				(st_status && st_status->is_string()) ? st_status->as_string() : "";
			if (sst == "running") {
				const cinder::JsonValue *lbl = st.find("label");
				const cinder::JsonValue *det = st.find("detail");
				const cinder::JsonValue *nv = st.find("n");
				const cinder::JsonValue *tv = st.find("total");
				step_info = (lbl && lbl->is_string()) ? lbl->as_string() : phase;
				if (nv && nv->is_number() && tv && tv->is_number() &&
				    tv->as_int() > 0) {
					step_info += " " + std::to_string(nv->as_int()) + "/" +
					             std::to_string(tv->as_int());
				}
				if (det && det->is_string() && !det->as_string().empty())
					step_info += " (" + det->as_string() + ")";
				break;
			}
		}
	}

	char buf[32];
	std::snprintf(buf, sizeof(buf), "[%3d%%] ", pct);
	if (step_info.empty())
		return std::string(buf) + phase;
	return std::string(buf) + phase + ": " + step_info;
}

int wait_for_scope_job(const ParsedLoopbackUrl &pu, const std::string &job_id, bool json_out,
                       StandaloneServeGuard &guard, const char *cmd_label)
{
	static constexpr int kPollRampMs[] = {0, 50, 100, 250, 500};
	size_t iter = 0u;
	int consecutive_errors = 0;
	int consecutive_misses = 0;
	std::string last_line;

	auto handle_interrupt = [&]() -> int {
		const int sig = static_cast<int>(g_scope_signal);
		std::fprintf(stderr, "%s: interrupted by signal %d", cmd_label, sig);
		if (guard.pid() <= 0) {
			std::fprintf(stderr, "; cancelling job %s...\n", job_id.c_str());
			int cstatus = 0;
			std::string cbody;
			const std::string cancel_path =
				"/scope/api/jobs/" + url_encode(job_id) + "/cancel";
			(void)http_request_loopback("POST", pu.host, pu.port, cancel_path,
			                            "application/json", "{}", 2000, cstatus, cbody,
			                            nullptr, /*respect_signal=*/false);
		} else {
			std::fprintf(stderr, "; stopping standalone cinder-serve...\n");
		}
		return (sig > 0) ? (128 + sig) : 130;
	};

	for (;;) {
		if (g_scope_signal != 0)
			return handle_interrupt();

		const int delay_ms = kPollRampMs[std::min(
			iter, sizeof(kPollRampMs) / sizeof(kPollRampMs[0]) - 1u)];
		if (delay_ms > 0) {
			interruptible_sleep_ms(delay_ms);
			if (g_scope_signal != 0)
				return handle_interrupt();
		}
		++iter;

		if (guard.pid() > 0) {
			int ws = 0;
			pid_t wp = ::waitpid(guard.pid(), &ws, WNOHANG);
			if (wp == guard.pid() || (wp < 0 && errno != EINTR)) {
				guard.reset(-1);
				std::fprintf(stderr,
				             "%s: standalone cinder-serve exited while waiting for "
				             "job %s\n",
				             cmd_label, job_id.c_str());
				return 1;
			}
		}

		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_get_loopback(pu.host, pu.port, "/scope/api/jobs", 5000, status, body,
		                           &herr);
		if (g_scope_signal != 0)
			return handle_interrupt();
		if (rc != 0 || status != 200) {
			++consecutive_errors;
			if (consecutive_errors >= 10) {
				std::fprintf(stderr, "%s: failed polling /scope/api/jobs: %s\n",
				             cmd_label,
				             rc != 0 ? herr.c_str()
				                     : extract_error_detail(body, status).c_str());
				return 1;
			}
			continue;
		}

		cinder::JsonValue root;
		if (cinder::json_parse(body, root) != 0 || !root.is_object()) {
			++consecutive_errors;
			if (consecutive_errors >= 10) {
				std::fprintf(stderr,
				             "%s: malformed /scope/api/jobs JSON response\n",
				             cmd_label);
				return 1;
			}
			continue;
		}
		consecutive_errors = 0;

		bool found = false;
		if (const cinder::JsonValue *latest = root.find("latest");
		    latest && latest->is_object()) {
			const cinder::JsonValue *jv = latest->find("job");
			if (jv && jv->is_string() && jv->as_string() == job_id) {
				found = true;
				consecutive_misses = 0;
				const cinder::JsonValue *ov = latest->find("outcome");
				std::string outcome =
					(ov && ov->is_string()) ? ov->as_string() : "";
				if (!json_out) {
					std::string line = format_job_progress_line(*latest);
					if (line != last_line) {
						std::printf("%s\n", line.c_str());
						std::fflush(stdout);
						last_line = line;
					}
				}
				if (!outcome.empty()) {
					if (json_out) {
						std::printf(
							"%s\n",
							cinder::json_stringify(*latest).c_str());
					} else if (outcome == "done") {
						std::printf("Job %s finished: done\n",
						            job_id.c_str());
					} else {
						const cinder::JsonValue *ev = latest->find("error");
						std::string err_str = (ev && ev->is_string())
						                              ? ev->as_string()
						                              : "";
						std::fprintf(stderr, "%s: job %s %s%s%s\n",
						             cmd_label, job_id.c_str(),
						             outcome.c_str(),
						             err_str.empty() ? "" : ": ",
						             err_str.c_str());
					}
					return (outcome == "done") ? 0 : 1;
				}
				continue;
			}
		}

		if (const cinder::JsonValue *jobs = root.find("jobs"); jobs && jobs->is_array()) {
			for (const auto &entry : jobs->as_array()) {
				if (!entry.is_object())
					continue;
				const cinder::JsonValue *jv = entry.find("job");
				if (!jv || !jv->is_string() || jv->as_string() != job_id)
					continue;
				found = true;
				consecutive_misses = 0;
				const cinder::JsonValue *ov = entry.find("outcome");
				std::string outcome =
					(ov && ov->is_string()) ? ov->as_string() : "";
				if (!outcome.empty()) {
					if (json_out) {
						std::printf("%s\n",
						            cinder::json_stringify(entry).c_str());
					} else if (outcome == "done") {
						std::printf("Job %s finished: done\n",
						            job_id.c_str());
					} else {
						std::fprintf(stderr, "%s: job %s %s\n", cmd_label,
						             job_id.c_str(), outcome.c_str());
					}
					return (outcome == "done") ? 0 : 1;
				}
				break;
			}
		}

		if (!found) {
			++consecutive_misses;
			if (consecutive_misses >= 3) {
				std::fprintf(stderr, "%s: job %s no longer present on server\n",
				             cmd_label, job_id.c_str());
				return 1;
			}
		}
	}
}

} /* namespace */

int submit_scope_job_and_wait(const InstallPaths &paths, const std::string &url, bool standalone,
                              bool wait, bool json_out, const std::string &model,
                              const std::string &mode, int ctx, const std::string &api_path,
                              const cinder::JsonValue &req_obj, const char *cmd_label,
                              const std::string &start_label)
{
	ScopeSignalGuard sig_guard;
	ParsedLoopbackUrl pu;
	StandaloneServeGuard guard;
	if (standalone) {
		int lrc = launch_standalone_serve(paths, model, mode, ctx, pu, guard, cmd_label);
		if (lrc != 0)
			return lrc;
	} else {
		std::string err;
		if (parse_base_url(url, pu, err) != 0) {
			std::fprintf(stderr, "%s: %s\n", cmd_label, err.c_str());
			return 1;
		}
	}

	int status = 0;
	std::string body;
	std::string herr;
	int rc = http_post_loopback(pu.host, pu.port, api_path, cinder::json_stringify(req_obj),
	                            10000, status, body, &herr);
	if (rc != 0) {
		if (g_scope_signal != 0) {
			int sig = static_cast<int>(g_scope_signal);
			std::fprintf(stderr, "%s: interrupted by signal %d\n", cmd_label, sig);
			return (sig > 0) ? (128 + sig) : 130;
		}
		std::fprintf(stderr, "%s: failed to reach %s: %s\n", cmd_label, pu.base_url.c_str(),
		             herr.c_str());
		return 1;
	}
	if (status == 202) {
		cinder::JsonValue resp;
		std::string job_id;
		if (cinder::json_parse(body, resp) == 0 && resp.is_object()) {
			if (const cinder::JsonValue *jv = resp.find("job"); jv && jv->is_string())
				job_id = jv->as_string();
		}
		if (job_id.empty()) {
			std::fprintf(stderr, "%s: server returned 202 without job id\n", cmd_label);
			return 1;
		}
		if (wait || standalone) {
			if (!json_out) {
				std::printf("Started %s (job %s)\n", start_label.c_str(),
				            job_id.c_str());
				std::fflush(stdout);
			}
			return wait_for_scope_job(pu, job_id, json_out, guard, cmd_label);
		}
		if (json_out) {
			std::printf("%s\n", body.c_str());
		} else {
			std::printf("Started %s (job %s)\n", start_label.c_str(), job_id.c_str());
		}
		return 0;
	}

	std::string detail = extract_error_detail(body, status);
	if (status == 409) {
		std::fprintf(stderr, "%s: conflict: %s\n", cmd_label, detail.c_str());
		return 1;
	}
	std::fprintf(stderr, "%s: %s\n", cmd_label, detail.c_str());
	return 1;
}

} /* namespace cinder::cli::scope_detail */
