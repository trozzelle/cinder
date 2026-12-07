/*
 * Cinder CLI: src/cli/cinder_gpu.cpp
 *
 * Zero-daemon multi-device GPU scheduler runtime & CLI (`cinder gpu`).
 * Coordinates exclusive Apple Silicon Metal and AMD R9700 GPU access
 * across concurrent processes using flock(2), atomic JSON state persistence,
 * strict FIFO dual-GPU reservation, process-group signal cleanup, detached
 * async workers, and reference-counted LaunchAgent auto-yield/restore.
 */

#include "cli/cinder_gpu.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_gpu_state.h"
#include "cli/cinder_service.h"
#include "json.h"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <limits.h>
#include <string>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace cinder::cli {
namespace {

constexpr uint32_t kPollIntervalMs         = 40u;
constexpr uint32_t kCancelGraceSteps       = 60u;  /* 60 * 50ms = 3.0s */
constexpr uint32_t kYieldClientWaitSteps   = 50u;  /* 50 * 200ms = 10.0s */
constexpr uint32_t kYieldTransitionRetries = 600u; /* 600 * 50ms = 30.0s */

volatile sig_atomic_t g_gpu_sig = 0;

void gpu_signal_handler(int sig)
{
	if (g_gpu_sig == 0)
		g_gpu_sig = sig;
}

class SignalGuard {
public:
	SignalGuard()
	{
		g_gpu_sig = 0;
		struct sigaction sa {};
		sa.sa_handler = gpu_signal_handler;
		sigemptyset(&sa.sa_mask);
		sa.sa_flags = 0; /* Do NOT set SA_RESTART so blocking syscalls wake cleanly. */
		if (::sigaction(SIGINT, &sa, &old_int_) == 0)
			installed_int_ = true;
		if (::sigaction(SIGTERM, &sa, &old_term_) == 0)
			installed_term_ = true;
		if (::sigaction(SIGHUP, &sa, &old_hup_) == 0)
			installed_hup_ = true;
		if (::sigaction(SIGQUIT, &sa, &old_quit_) == 0)
			installed_quit_ = true;
	}

	~SignalGuard()
	{
		restore();
	}

	void restore()
	{
		if (installed_int_) {
			::sigaction(SIGINT, &old_int_, nullptr);
			installed_int_ = false;
		}
		if (installed_term_) {
			::sigaction(SIGTERM, &old_term_, nullptr);
			installed_term_ = false;
		}
		if (installed_hup_) {
			::sigaction(SIGHUP, &old_hup_, nullptr);
			installed_hup_ = false;
		}
		if (installed_quit_) {
			::sigaction(SIGQUIT, &old_quit_, nullptr);
			installed_quit_ = false;
		}
	}

	SignalGuard(const SignalGuard &) = delete;
	SignalGuard &operator=(const SignalGuard &) = delete;

private:
	struct sigaction old_int_ {};
	struct sigaction old_term_ {};
	struct sigaction old_hup_ {};
	struct sigaction old_quit_ {};
	bool installed_int_  = false;
	bool installed_term_ = false;
	bool installed_hup_  = false;
	bool installed_quit_ = false;
};

void reraise_signal_default(int sig)
{
	if (sig <= 0)
		return;
	struct sigaction sa {};
	sa.sa_handler = SIG_DFL;
	sigemptyset(&sa.sa_mask);
	sa.sa_flags = 0;
	::sigaction(sig, &sa, nullptr);
	::raise(sig);
}

/* Safely transfer controlling TTY foreground process group while blocking SIGTTOU. */
void set_tty_fg_pgrp_safe(int fd, pid_t pgrp)
{
	sigset_t block, prev;
	sigemptyset(&block);
	sigaddset(&block, SIGTTOU);
	sigaddset(&block, SIGTTIN);
	if (::sigprocmask(SIG_BLOCK, &block, &prev) == 0) {
		(void)::tcsetpgrp(fd, pgrp);
		(void)::sigprocmask(SIG_SETMASK, &prev, nullptr);
	}
}

std::string state_file_path(const std::string &state_dir)
{
	return state_dir + "/state.json";
}

std::string lock_file_path(const std::string &state_dir)
{
	return state_dir + "/coord.lock";
}

std::string job_log_path(const std::string &state_dir, std::string_view job_id)
{
	return state_dir + "/jobs/" + std::string(job_id) + ".log";
}

void cleanup_pruned_logs(const std::string &state_dir, const std::vector<std::string> &pruned_ids)
{
	for (const auto &id : pruned_ids) {
		if (!is_valid_gpu_job_id(id))
			continue;
		const std::string lp = job_log_path(state_dir, id);
		::unlink(lp.c_str());
	}
}

std::string current_cwd()
{
	char buf[PATH_MAX];
	if (::getcwd(buf, sizeof(buf)) != nullptr)
		return std::string(buf);
	return "/";
}

std::string basename_of(std::string_view p)
{
	size_t slash = p.rfind('/');
	if (slash == std::string_view::npos)
		return std::string(p);
	return std::string(p.substr(slash + 1u));
}

bool parse_u32_strict(const std::string &s, uint32_t &out)
{
	if (s.empty() || s[0] == '-' || s[0] == '+')
		return false;
	for (char c : s) {
		if (c < '0' || c > '9')
			return false;
	}
	char *end = nullptr;
	errno = 0;
	unsigned long v = std::strtoul(s.c_str(), &end, 10);
	if (errno != 0 || end == nullptr || *end != '\0' || v > 0xffffffffUL)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

std::string bounded_cstr(const char *s, size_t max_len)
{
	size_t n = 0u;
	while (n < max_len && s[n] != '\0')
		++n;
	return std::string(s, n);
}

/* Scoped flock(2) guard over <state_dir>/coord.lock (never unlinks lockfile). */
class StateLock {
public:
	StateLock() = default;
	~StateLock() { unlock(); }

	StateLock(const StateLock &) = delete;
	StateLock &operator=(const StateLock &) = delete;

	int lock(const std::string &state_dir, std::string &err, bool abort_on_sig = false)
	{
		err.clear();
		if (int rc = ensure_safe_gpu_state_dir(state_dir, err); rc != 0)
			return rc;

		const std::string lp = lock_file_path(state_dir);
		int fd = ::open(lp.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
		if (fd < 0) {
			err = "open coord.lock failed: " + std::string(std::strerror(errno));
			return -errno;
		}

		struct stat st {};
		if (::fstat(fd, &st) != 0) {
			int e = errno;
			::close(fd);
			err = "fstat coord.lock failed: " + std::string(std::strerror(e));
			return -e;
		}
		if (!S_ISREG(st.st_mode)) {
			::close(fd);
			err = "coord.lock is not a regular file";
			return -EINVAL;
		}
		if (st.st_uid != ::geteuid()) {
			::close(fd);
			err = "coord.lock is not owned by current user";
			return -EACCES;
		}
		if ((st.st_mode & 0077) != 0)
			(void)::fchmod(fd, 0600);

		while (::flock(fd, LOCK_EX) != 0) {
			if (errno == EINTR) {
				if (abort_on_sig && g_gpu_sig != 0) {
					::close(fd);
					err = "interrupted by signal";
					return -EINTR;
				}
				continue;
			}
			int e = errno;
			::close(fd);
			err = "flock coord.lock failed: " + std::string(std::strerror(e));
			return -e;
		}

		fd_ = fd;
		return 0;
	}

	void unlock()
	{
		if (fd_ >= 0) {
			(void)::flock(fd_, LOCK_UN);
			::close(fd_);
			fd_ = -1;
		}
	}

private:
	int fd_ = -1;
};

/* Load state under coord.lock, reap dead PIDs, invoke fn(state, dirty), and persist if dirty. */
template <typename Fn>
int with_locked_state(const std::string &state_dir,
		      const GpuPlatformOps &ops,
		      Fn &&fn,
		      std::string &err,
		      bool abort_on_sig = false)
{
	StateLock lk;
	if (int rc = lk.lock(state_dir, err, abort_on_sig); rc != 0)
		return rc;

	GpuSchedState st;
	const std::string sp = state_file_path(state_dir);
	if (int rc = load_gpu_sched_state_file(sp, st, err); rc != 0)
		return rc;

	std::vector<std::string> pruned;
	bool dirty = reap_dead_gpu_entries(st, ops.is_pid_alive, ops.now_sec(), &pruned);

	int cb_rc = fn(st, dirty, pruned);
	if (dirty) {
		std::string save_err;
		int save_rc = save_gpu_sched_state_file_atomic(sp, st, save_err);
		if (save_rc != 0) {
			if (err.empty())
				err = save_err;
			return save_rc;
		}
		cleanup_pruned_logs(state_dir, pruned);
	}
	return cb_rc;
}

/* Lock-free LaunchAgent auto-yield for R9700 using transition_pid serialization. */
void ensure_r9700_yielded(const std::string &state_dir,
			  const std::string &sock_path,
			  const GpuPlatformOps &ops)
{
	const int64_t my_pid = static_cast<int64_t>(::getpid());
	bool claimed = false;
	bool timed_out_waiting = false;

	for (uint32_t attempt = 0u; attempt < kYieldTransitionRetries; ++attempt) {
		bool need_yield = false;
		bool busy = false;
		std::string err;
		int rc = with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
				if (!should_yield_r9700_services(st)) {
					need_yield = false;
					return 0;
				}
				need_yield = true;
				if (st.yield_state.transition_pid != 0 &&
				    st.yield_state.transition_pid != my_pid) {
					busy = true;
					return 0;
				}
				st.yield_state.transition_pid = my_pid;
				dirty = true;
				claimed = true;
				return 0;
			},
			err, /*abort_on_sig=*/true);
		if (rc != 0 || !need_yield || claimed)
			break;
		if (busy) {
			if (attempt + 1u == kYieldTransitionRetries)
				timed_out_waiting = true;
			ops.sleep_ms(50u);
			if (g_gpu_sig != 0)
				break;
		}
	}

	if (!claimed) {
		if (timed_out_waiting) {
			std::fprintf(stderr,
				     "cinder gpu: warning: timed out waiting for R9700 service yield transition\n");
		}
		return;
	}

	bool stopped_any = false;
	const std::vector<std::string> running = ops.list_running_servers();
	for (const auto &lbl : running) {
		/* Persist label BEFORE stopping service so a crash during bootout cannot
		 * permanently lose track of a stopped LaunchAgent. */
		std::string rec_err;
		(void)with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
				if (record_yielded_service_label(st, lbl))
					dirty = true;
				return 0;
			},
			rec_err);

		int stop_rc = ops.stop_service(lbl);
		if (stop_rc != 0) {
			std::fprintf(stderr, "cinder gpu: warning: failed to yield service %s (rc=%d)\n",
				     lbl.c_str(), stop_rc);
		}
		stopped_any = true;
	}

	/* If we stopped a managed server, wait briefly for cinderd active_clients to drain. */
	if (stopped_any && !sock_path.empty()) {
		for (uint32_t i = 0u; i < kYieldClientWaitSteps; ++i) {
			struct cinder_telemetry_resp resp {};
			if (ops.probe_daemon(sock_path, &resp) != 0)
				break;
			if (resp.active_clients == 0u)
				break;
			if (g_gpu_sig != 0)
				break;
			ops.sleep_ms(200u);
		}
	}

	std::string err;
	(void)with_locked_state(
		state_dir, ops,
		[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
			if (st.yield_state.transition_pid == my_pid) {
				st.yield_state.transition_pid = 0;
				dirty = true;
			}
			return 0;
		},
		err);
}

/* Lock-free drain-restore for previously yielded R9700 LaunchAgents. */
void maybe_restore_r9700_services(const std::string &state_dir, const GpuPlatformOps &ops)
{
	const int64_t my_pid = static_cast<int64_t>(::getpid());
	bool claimed = false;
	std::vector<std::string> labels_to_restore;

	for (uint32_t attempt = 0u; attempt < kYieldTransitionRetries; ++attempt) {
		bool need_restore = false;
		bool busy = false;
		std::string err;
		int rc = with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
				if (!should_restore_r9700_services(st)) {
					need_restore = false;
					return 0;
				}
				need_restore = true;
				if (st.yield_state.transition_pid != 0 &&
				    st.yield_state.transition_pid != my_pid) {
					busy = true;
					return 0;
				}
				st.yield_state.transition_pid = my_pid;
				labels_to_restore = st.yield_state.yielded_labels;
				dirty = true;
				claimed = true;
				return 0;
			},
			err);
		if (rc != 0 || !need_restore || claimed)
			break;
		if (busy)
			ops.sleep_ms(50u);
	}

	if (!claimed)
		return;

	for (const auto &lbl : labels_to_restore) {
		/* Re-verify no new R9700 job arrived while restoring earlier services. */
		bool still_should_restore = false;
		std::string err;
		(void)with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &, std::vector<std::string> &) -> int {
				still_should_restore = should_restore_r9700_services(st);
				return 0;
			},
			err);
		if (!still_should_restore)
			break;

		int start_rc = ops.start_service(lbl);
		if (start_rc != 0 && start_rc != -ENOENT) {
			std::fprintf(stderr, "cinder gpu: warning: failed to restore service %s (rc=%d); skipping further retries\n",
				     lbl.c_str(), start_rc);
		}
		/* Always clear label after attempting restore (success, missing plist, or failure)
		 * so a disabled service is not retried on every status/wait poll. */
		(void)with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
				auto &v = st.yield_state.yielded_labels;
				auto it = std::find(v.begin(), v.end(), lbl);
				if (it != v.end()) {
					v.erase(it);
					dirty = true;
				}
				return 0;
			},
			err);
	}

	std::string err;
	(void)with_locked_state(
		state_dir, ops,
		[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
			if (st.yield_state.transition_pid == my_pid) {
				st.yield_state.transition_pid = 0;
				dirty = true;
			}
			return 0;
		},
		err);
}

struct ChildExecOutcome {
	int          exit_code = -1;
	GpuJobStatus status    = GpuJobStatus::Failed;
	int          caught_sig = 0;
	std::string  error;
};

/* Spawn argv in its own process group, wait while monitoring signals & cancel_requested,
 * and escalate SIGTERM -> SIGKILL to the entire process group on abort. */
ChildExecOutcome run_child_in_pgroup(const std::string &state_dir,
				     const std::string &sock_path,
				     const GpuJobRecord &job,
				     const GpuPlatformOps &ops,
				     bool detached_stdio)
{
	ChildExecOutcome out;
	if (job.argv.empty()) {
		out.exit_code = 2;
		out.status    = GpuJobStatus::Failed;
		out.error     = "empty command argv";
		return out;
	}

	const std::string dev_env = format_gpu_device_mask(job.devices);
	const pid_t parent_pgrp   = ::getpgrp();
	const bool handoff_tty    = !detached_stdio &&
				    ::isatty(STDIN_FILENO) != 0 &&
				    ::tcgetpgrp(STDIN_FILENO) == parent_pgrp;

	std::fflush(stdout);
	std::fflush(stderr);
	pid_t child = ::fork();
	if (child < 0) {
		out.exit_code = 126;
		out.status    = GpuJobStatus::Failed;
		out.error     = std::string("fork failed: ") + std::strerror(errno);
		return out;
	}

	if (child == 0) {
		(void)::setpgid(0, 0);
		if (handoff_tty)
			set_tty_fg_pgrp_safe(STDIN_FILENO, ::getpid());

		struct sigaction dfl {};
		dfl.sa_handler = SIG_DFL;
		sigemptyset(&dfl.sa_mask);
		::sigaction(SIGINT, &dfl, nullptr);
		::sigaction(SIGTERM, &dfl, nullptr);
		::sigaction(SIGHUP, &dfl, nullptr);
		::sigaction(SIGQUIT, &dfl, nullptr);

		if (detached_stdio) {
			if (!job.cwd.empty())
				(void)::chdir(job.cwd.c_str());

			int devnull = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
			if (devnull >= 0) {
				(void)::dup2(devnull, STDIN_FILENO);
				::close(devnull);
			}
			int logfd = ::open(job.log_path.c_str(),
					   O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_CLOEXEC,
					   0600);
			if (logfd >= 0) {
				(void)::dup2(logfd, STDOUT_FILENO);
				(void)::dup2(logfd, STDERR_FILENO);
				::close(logfd);
			}
		}

		::setenv("CINDER_GPU_DEVICES", dev_env.c_str(), 1);
		::setenv("CINDER_GPU_JOB_ID", job.id.c_str(), 1);
		if (!sock_path.empty())
			::setenv("CINDER_SOCKET", sock_path.c_str(), 1);

		std::vector<char *> cargv;
		cargv.reserve(job.argv.size() + 1u);
		for (const auto &a : job.argv)
			cargv.push_back(const_cast<char *>(a.c_str()));
		cargv.push_back(nullptr);

		::execvp(cargv[0], cargv.data());
		int e = errno;
		std::fprintf(stderr, "cinder gpu: failed to exec '%s': %s\n",
			     cargv[0], std::strerror(e));
		_exit(e == ENOENT ? 127 : 126);
	}

	/* Establish child's own process group (and TTY handoff if interactive) from parent side too. */
	(void)::setpgid(child, child);
	if (handoff_tty)
		set_tty_fg_pgrp_safe(STDIN_FILENO, child);

	{
		std::string err;
		(void)with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
				if (GpuJobRecord *rec = find_gpu_job(st, job.id)) {
					rec->child_pgid = static_cast<int64_t>(child);
					dirty = true;
				}
				return 0;
			},
			err);
	}

	bool terminating = false;
	bool cancelled   = false;
	uint32_t grace_ticks = 0u;
	uint32_t poll_count  = 0u;
	int wstatus = 0;
	bool reaped = false;

	while (!reaped) {
		const int wait_opts = WNOHANG | (handoff_tty ? WUNTRACED : 0);
		pid_t wr = ::waitpid(child, &wstatus, wait_opts);
		if (wr == child) {
			if (handoff_tty && WIFSTOPPED(wstatus)) {
				/* Propagate interactive job-control stop cleanly and hand TTY back
				 * only if resumed in the foreground (fg), never on bg. */
				set_tty_fg_pgrp_safe(STDIN_FILENO, parent_pgrp);
				(void)::raise(SIGSTOP);
				if (::tcgetpgrp(STDIN_FILENO) == parent_pgrp)
					set_tty_fg_pgrp_safe(STDIN_FILENO, child);
				(void)::kill(-child, SIGCONT);
				continue;
			}
			reaped = true;
			break;
		}
		if (wr < 0) {
			if (errno == EINTR)
				continue;
			if (handoff_tty)
				set_tty_fg_pgrp_safe(STDIN_FILENO, parent_pgrp);
			out.exit_code = -1;
			out.status    = GpuJobStatus::Failed;
			out.error     = std::string("waitpid failed: ") + std::strerror(errno);
			return out;
		}

		if (!terminating) {
			int sig = static_cast<int>(g_gpu_sig);
			bool cancel_flag = false;
			if (sig == 0 && (++poll_count % 3u) == 0u) {
				GpuSchedState snap;
				std::string ignore_err;
				if (load_gpu_sched_state_file(state_file_path(state_dir), snap, ignore_err) == 0) {
					if (const GpuJobRecord *rec = find_gpu_job(snap, job.id))
						cancel_flag = rec->cancel_requested;
				}
			}

			if (sig != 0 || cancel_flag) {
				terminating = true;
				cancelled   = true;
				out.caught_sig = sig;
				int fwd_sig = (sig == SIGINT || sig == SIGHUP || sig == SIGQUIT) ? sig : SIGTERM;
				(void)::kill(-child, fwd_sig);
			}
		} else {
			++grace_ticks;
			if (grace_ticks == kCancelGraceSteps)
				(void)::kill(-child, SIGKILL);
		}

		ops.sleep_ms(50u);
	}

	if (handoff_tty)
		set_tty_fg_pgrp_safe(STDIN_FILENO, parent_pgrp);

	/* When the child owned the foreground TTY, Ctrl-C/Ctrl-\/SIGHUP may hit the child
	 * directly without signalling cinder; treat those as an interrupted cancellation. */
	if (handoff_tty && !cancelled && WIFSIGNALED(wstatus)) {
		int tsig = WTERMSIG(wstatus);
		if (tsig == SIGINT || tsig == SIGTERM || tsig == SIGHUP || tsig == SIGQUIT) {
			cancelled      = true;
			out.caught_sig = tsig;
		}
	}

	/* On signal/cancel, sweep any surviving members in the child's process group
	 * (e.g. backgrounded grandchildren launched by non-interactive /bin/sh that
	 * inherit SIG_IGN for SIGINT). While any member remains, PGID `child` stays
	 * pinned by the kernel and cannot be reused. */
	if (cancelled && ::kill(-child, 0) == 0) {
		(void)::kill(-child, SIGTERM);
		for (uint32_t t = 0u; t < 20u; ++t) {
			if (::kill(-child, 0) != 0 && errno == ESRCH)
				break;
			ops.sleep_ms(50u);
		}
		if (::kill(-child, 0) == 0)
			(void)::kill(-child, SIGKILL);
	}

	if (WIFEXITED(wstatus)) {
		out.exit_code = WEXITSTATUS(wstatus);
	} else if (WIFSIGNALED(wstatus)) {
		out.exit_code = 128 + WTERMSIG(wstatus);
	} else {
		out.exit_code = 1;
	}

	if (cancelled) {
		out.status = GpuJobStatus::Cancelled;
		if (out.caught_sig != 0)
			out.exit_code = 128 + out.caught_sig;
		out.error = (out.caught_sig != 0) ? "interrupted by signal" : "cancelled";
	} else if (out.exit_code == 0) {
		out.status = GpuJobStatus::Succeeded;
	} else {
		out.status = GpuJobStatus::Failed;
	}
	return out;
}

/* Detached async worker loop (`cinder gpu __worker ...` or in-process double-fork mock). */
int run_gpu_worker_loop(const std::string &state_dir,
			const std::string &sock_path,
			const std::string &job_id,
			const GpuPlatformOps &ops)
{
	SignalGuard sig_guard;

	GpuJobRecord acquired_job;
	bool acquired = false;

	while (true) {
		bool done = false;
		std::string err;
		int rc = with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &pruned) -> int {
				const GpuJobRecord *existing = find_gpu_job(st, job_id);
				if (!existing || gpu_job_status_is_terminal(existing->status)) {
					done = true;
					return 0;
				}
				if (existing->cancel_requested || g_gpu_sig != 0) {
					if (cancel_queued_gpu_job(st, job_id, ops.now_sec(), &pruned))
						dirty = true;
					done = true;
					return 0;
				}
				if (try_acquire_gpu_job(st, job_id, ops.now_sec())) {
					if (const GpuJobRecord *act = find_gpu_job(st, job_id))
						acquired_job = *act;
					dirty = true;
					acquired = true;
					done = true;
				}
				return 0;
			},
			err);
		if (rc != 0)
			return 1;
		if (done)
			break;
		ops.sleep_ms(kPollIntervalMs);
	}

	if (!acquired) {
		maybe_restore_r9700_services(state_dir, ops);
		return 0;
	}

	if ((acquired_job.devices & kGpuDevExternal) != 0u && acquired_job.yield_services)
		ensure_r9700_yielded(state_dir, sock_path, ops);

	/* Re-check cancellation before spawning child command. */
	bool cancelled_before_exec = (g_gpu_sig != 0);
	if (!cancelled_before_exec) {
		std::string err;
		(void)with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &, std::vector<std::string> &) -> int {
				if (const GpuJobRecord *act = find_gpu_job(st, job_id))
					cancelled_before_exec = act->cancel_requested;
				return 0;
			},
			err);
	}

	if (cancelled_before_exec) {
		std::string err;
		(void)with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &pruned) -> int {
				if (complete_gpu_job(st, job_id, GpuJobStatus::Cancelled, 130,
						     "cancelled before start", ops.now_sec(), &pruned)) {
					dirty = true;
				}
				return 0;
			},
			err);
		maybe_restore_r9700_services(state_dir, ops);
		return 0;
	}

	ChildExecOutcome outcome = run_child_in_pgroup(state_dir, sock_path, acquired_job, ops, /*detached_stdio=*/true);

	{
		std::string err;
		(void)with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &pruned) -> int {
				if (complete_gpu_job(st, job_id, outcome.status, outcome.exit_code,
						     outcome.error, ops.now_sec(), &pruned)) {
					dirty = true;
				}
				return 0;
			},
			err);
	}

	maybe_restore_r9700_services(state_dir, ops);
	return 0;
}

void print_gpu_usage()
{
	std::printf(
		"Usage: cinder gpu <subcommand> [options]\n"
		"\n"
		"Multi-device GPU scheduler (Apple Silicon Metal + AMD R9700):\n"
		"  status  [--json] [--socket PATH] [--state-dir DIR]\n"
		"          Show Metal, R9700 & CUDA leases, FIFO reservations, queue, history, and live telemetry\n"
		"  run     --device <metal|r9700|cuda|both|all> [--timeout SECS] [--no-wait] [--label NAME]\n"
		"          [--no-yield] [--socket PATH] [--state-dir DIR] -- <cmd...>\n"
		"          Acquire GPU(s) in strict FIFO order and run command synchronously\n"
		"  submit  --device <metal|r9700|cuda|both|all> [--label NAME] [--no-yield] [--json]\n"
		"          [--socket PATH] [--state-dir DIR] -- <cmd...>\n"
		"          Enqueue a detached async GPU job and print its job ID\n"
		"  wait    <job_id> [--timeout SECS] [--json] [--socket PATH] [--state-dir DIR]\n"
		"          Wait for an async job to finish and return its exit code\n"
		"  logs    <job_id> [-n LINES] [-f|--follow] [--state-dir DIR]\n"
		"          Print or follow an async job's log output\n"
		"  cancel  <job_id> [--force] [--json] [--socket PATH] [--state-dir DIR]\n"
		"          Cancel a queued job or terminate a running job's process group\n"
		"  pause   <metal|r9700|cuda|both|all> [--reason TEXT] [--stop-services] [--json]\n"
		"          Pause scheduling on selected GPU(s)\n"
		"  resume  <metal|r9700|cuda|both|all> [--json]\n"
		"          Resume scheduling on selected GPU(s) (and restore yielded services if idle)\n");
}

std::string device_state_label(uint32_t dev_bit, const GpuReservationSnapshot &snap)
{
	if ((snap.paused_mask & dev_bit) != 0u)
		return "paused";
	if ((snap.leased_mask & dev_bit) != 0u)
		return "busy";
	if ((snap.reserved_mask & dev_bit) != 0u)
		return "reserved";
	return "idle";
}

int cmd_gpu_status(const std::vector<std::string> &args, const GpuPlatformOps &ops)
{
	bool json_out = false;
	std::string sock_path = default_socket_path();
	std::string state_dir = default_gpu_state_dir();

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			std::printf("Usage: cinder gpu status [--json] [--socket PATH] [--state-dir DIR]\n");
			return 0;
		} else if (a == "--json") {
			json_out = true;
		} else if (a == "--socket" && i + 1u < args.size()) {
			sock_path = args[++i];
		} else if (a == "--state-dir" && i + 1u < args.size()) {
			state_dir = args[++i];
		} else {
			std::fprintf(stderr, "cinder gpu status: unknown option '%s'\n", a.c_str());
			return 2;
		}
	}

	GpuSchedState st;
	bool should_restore_after = false;
	std::string err;
	int rc = with_locked_state(
		state_dir, ops,
		[&](GpuSchedState &cur, bool &, std::vector<std::string> &) -> int {
			st = cur;
			should_restore_after = should_restore_r9700_services(cur);
			return 0;
		},
		err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder gpu status: %s\n", err.c_str());
		return 1;
	}

	if (should_restore_after) {
		maybe_restore_r9700_services(state_dir, ops);
		(void)with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &cur, bool &, std::vector<std::string> &) -> int {
				st = cur;
				return 0;
			},
			err);
	}

	const GpuReservationSnapshot snap = compute_gpu_reservations(st);
	struct cinder_telemetry_resp telem {};
	const int telem_rc = ops.probe_daemon(sock_path, &telem);
	const bool cinderd_online = (telem_rc == 0);

	if (json_out) {
		JsonValue root = JsonValue::make_object();
		root["state_dir"] = state_dir;
		root["socket"]    = sock_path;

		JsonValue devices = JsonValue::make_object();
		{
			JsonValue m = JsonValue::make_object();
			m["state"]        = device_state_label(kGpuDevMetal, snap);
			m["paused"]       = st.metal_pause.paused;
			m["pause_reason"] = st.metal_pause.reason;
			m["active_job"]   = snap.metal_active_id;
			m["reserved_by"]  = snap.metal_reserved_by;
			devices["metal"]  = std::move(m);
		}
		{
			JsonValue r = JsonValue::make_object();
			r["state"]          = device_state_label(kGpuDevR9700, snap);
			r["paused"]         = st.r9700_pause.paused;
			r["pause_reason"]   = st.r9700_pause.reason;
			r["active_job"]     = snap.r9700_active_id;
			r["reserved_by"]    = snap.r9700_reserved_by;
			r["cinderd_online"] = cinderd_online;
			if (cinderd_online) {
				r["product_name"]     = bounded_cstr(telem.product_name, sizeof(telem.product_name));
				r["vram_used_bytes"]  = static_cast<int64_t>(telem.vram_used_bytes);
				r["vram_total_bytes"] = static_cast<int64_t>(telem.vram_total_bytes);
				r["gpu_temp_c"]       = static_cast<double>(telem.gpu_temp_mc) / 1000.0;
				r["gpu_load_pct"]     = static_cast<uint32_t>(telem.gpu_load_pct);
				r["gpu_power_w"]      = static_cast<uint32_t>(telem.gpu_power_w);
				r["active_clients"]   = static_cast<uint32_t>(telem.active_clients);
				r["client_names"]     = bounded_cstr(telem.client_names, sizeof(telem.client_names));
			}
			devices["r9700"] = std::move(r);
		}
		{
			JsonValue c = JsonValue::make_object();
			c["state"]        = device_state_label(kGpuDevCuda, snap);
			c["paused"]       = st.cuda_pause.paused;
			c["pause_reason"] = st.cuda_pause.reason;
			c["active_job"]   = snap.cuda_active_id;
			c["reserved_by"]  = snap.cuda_reserved_by;
			devices["cuda"]   = std::move(c);
		}
		root["devices"] = std::move(devices);

		JsonValue st_json = gpu_sched_state_to_json(st);
		root["active"]      = st_json["active"];
		root["queue"]       = st_json["queue"];
		root["history"]     = st_json["history"];
		root["yield_state"] = st_json["yield_state"];

		std::string s = json_stringify(root) + "\n";
		std::fwrite(s.data(), 1u, s.size(), stdout);
		return 0;
	}

	std::printf("=== GPU Scheduler (%s) ===\n", state_dir.c_str());
	std::printf("  metal  %-9s", device_state_label(kGpuDevMetal, snap).c_str());
	if (!snap.metal_active_id.empty()) {
		const GpuJobRecord *j = find_gpu_job(st, snap.metal_active_id);
		std::printf(" job=%s pid=%lld label=%s",
			    snap.metal_active_id.c_str(),
			    j ? static_cast<long long>(j->worker_pid) : 0LL,
			    (j && !j->label.empty()) ? j->label.c_str() : "-");
	} else if (!snap.metal_reserved_by.empty()) {
		std::printf(" reserved_by=%s", snap.metal_reserved_by.c_str());
	}
	if (st.metal_pause.paused && !st.metal_pause.reason.empty())
		std::printf(" reason=\"%s\"", st.metal_pause.reason.c_str());
	std::printf("\n");

	std::printf("  r9700  %-9s", device_state_label(kGpuDevR9700, snap).c_str());
	if (!snap.r9700_active_id.empty()) {
		const GpuJobRecord *j = find_gpu_job(st, snap.r9700_active_id);
		std::printf(" job=%s pid=%lld label=%s",
			    snap.r9700_active_id.c_str(),
			    j ? static_cast<long long>(j->worker_pid) : 0LL,
			    (j && !j->label.empty()) ? j->label.c_str() : "-");
	} else if (!snap.r9700_reserved_by.empty()) {
		std::printf(" reserved_by=%s", snap.r9700_reserved_by.c_str());
	}
	if (st.r9700_pause.paused && !st.r9700_pause.reason.empty())
		std::printf(" reason=\"%s\"", st.r9700_pause.reason.c_str());
	std::printf("\n");

	std::printf("  cuda   %-9s", device_state_label(kGpuDevCuda, snap).c_str());
	if (!snap.cuda_active_id.empty()) {
		const GpuJobRecord *j = find_gpu_job(st, snap.cuda_active_id);
		std::printf(" job=%s pid=%lld label=%s",
			    snap.cuda_active_id.c_str(),
			    j ? static_cast<long long>(j->worker_pid) : 0LL,
			    (j && !j->label.empty()) ? j->label.c_str() : "-");
	} else if (!snap.cuda_reserved_by.empty()) {
		std::printf(" reserved_by=%s", snap.cuda_reserved_by.c_str());
	}
	if (st.cuda_pause.paused && !st.cuda_pause.reason.empty())
		std::printf(" reason=\"%s\"", st.cuda_pause.reason.c_str());
	std::printf("\n");

	if (cinderd_online) {
		double used_gib  = static_cast<double>(telem.vram_used_bytes) / (1024.0 * 1024.0 * 1024.0);
		double total_gib = static_cast<double>(telem.vram_total_bytes) / (1024.0 * 1024.0 * 1024.0);
		std::string clients = bounded_cstr(telem.client_names, sizeof(telem.client_names));
		std::printf("  cinderd online   VRAM=%.2f/%.2f GiB  temp=%.1f C  load=%u%%  power=%u W  clients=%u%s%s\n",
			    used_gib, total_gib,
			    static_cast<double>(telem.gpu_temp_mc) / 1000.0,
			    telem.gpu_load_pct, telem.gpu_power_w, telem.active_clients,
			    clients.empty() ? "" : " (",
			    clients.empty() ? "" : (clients + ")").c_str());
	} else {
		std::printf("  cinderd offline  (%s)\n", std::strerror(-telem_rc));
	}

	if (!st.yield_state.yielded_labels.empty() || st.yield_state.paused_hold) {
		std::printf("  yielded services:");
		for (const auto &l : st.yield_state.yielded_labels)
			std::printf(" %s", l.c_str());
		if (st.yield_state.paused_hold)
			std::printf(" [paused-hold]");
		std::printf("\n");
	}

	if (!st.queue.empty()) {
		std::printf("Queue (%zu):\n", st.queue.size());
		for (const auto &j : st.queue) {
			std::printf("  %-10s %-11s %-5s pid=%-7lld label=%s\n",
				    j.id.c_str(),
				    format_gpu_device_mask(j.devices).c_str(),
				    gpu_job_mode_name(j.mode),
				    static_cast<long long>(j.worker_pid),
				    j.label.empty() ? "-" : j.label.c_str());
		}
	}

	if (!st.history.empty()) {
		const size_t start = (st.history.size() > 10u) ? (st.history.size() - 10u) : 0u;
		std::printf("Recent History (%zu of %zu):\n", st.history.size() - start, st.history.size());
		for (size_t i = start; i < st.history.size(); ++i) {
			const auto &j = st.history[i];
			std::printf("  %-10s %-11s %-9s exit=%-4d label=%s\n",
				    j.id.c_str(),
				    format_gpu_device_mask(j.devices).c_str(),
				    gpu_job_status_name(j.status),
				    j.exit_code,
				    j.label.empty() ? "-" : j.label.c_str());
		}
	}
	return 0;
}

int cmd_gpu_run(const std::vector<std::string> &args, const GpuPlatformOps &ops)
{
	std::string device_spec;
	std::string label;
	std::string sock_path = default_socket_path();
	std::string state_dir = default_gpu_state_dir();
	uint32_t timeout_sec  = 0u;
	bool no_wait          = false;
	bool yield_services   = true;
	std::vector<std::string> cmd_argv;

	size_t i = 0u;
	while (i < args.size()) {
		const std::string &a = args[i];
		if (a == "--") {
			for (size_t k = i + 1u; k < args.size(); ++k)
				cmd_argv.push_back(args[k]);
			break;
		} else if (a == "-h" || a == "--help") {
			std::printf("Usage: cinder gpu run --device <metal|r9700|cuda|both|all> [--timeout SECS] [--no-wait] [--label NAME] [--no-yield] [--socket PATH] [--state-dir DIR] -- <cmd...>\n");
			return 0;
		} else if ((a == "--device" || a == "-d") && i + 1u < args.size()) {
			device_spec = args[++i];
		} else if (a.rfind("--device=", 0u) == 0u) {
			device_spec = a.substr(9u);
		} else if (a == "--timeout" && i + 1u < args.size()) {
			if (!parse_u32_strict(args[++i], timeout_sec)) {
				std::fprintf(stderr, "cinder gpu run: invalid --timeout value '%s'\n", args[i].c_str());
				return 2;
			}
		} else if (a.rfind("--timeout=", 0u) == 0u) {
			if (!parse_u32_strict(a.substr(10u), timeout_sec)) {
				std::fprintf(stderr, "cinder gpu run: invalid --timeout value '%s'\n", a.substr(10u).c_str());
				return 2;
			}
		} else if (a == "--no-wait") {
			no_wait = true;
		} else if (a == "--label" && i + 1u < args.size()) {
			label = args[++i];
		} else if (a == "--no-yield") {
			yield_services = false;
		} else if (a == "--socket" && i + 1u < args.size()) {
			sock_path = args[++i];
		} else if (a == "--state-dir" && i + 1u < args.size()) {
			state_dir = args[++i];
		} else if (!a.empty() && a[0] != '-') {
			for (size_t k = i; k < args.size(); ++k)
				cmd_argv.push_back(args[k]);
			break;
		} else {
			std::fprintf(stderr, "cinder gpu run: unknown option '%s'\n", a.c_str());
			return 2;
		}
		++i;
	}

	if (device_spec.empty()) {
		std::fprintf(stderr, "cinder gpu run: --device <metal|r9700|cuda|both|all> is required\n");
		return 2;
	}
	uint32_t dev_mask = 0u;
	std::string err;
	if (parse_gpu_device_spec(device_spec, dev_mask, err) != 0) {
		std::fprintf(stderr, "cinder gpu run: %s\n", err.c_str());
		return 2;
	}
	if (cmd_argv.empty()) {
		std::fprintf(stderr, "cinder gpu run: missing command after '--'\n");
		return 2;
	}
	if (label.empty())
		label = basename_of(cmd_argv[0]);

	SignalGuard sig_guard;

	GpuJobRecord job;
	bool acquired = false;
	const int64_t start_ts = ops.now_sec();
	const int64_t my_pid   = static_cast<int64_t>(::getpid());

	int rc = with_locked_state(
		state_dir, ops,
		[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &pruned) -> int {
			job.id             = allocate_next_gpu_job_id(st);
			if (job.id.empty()) {
				err = "exhausted GPU job ID space";
				return -ERANGE;
			}
			job.devices        = dev_mask;
			job.mode           = GpuJobMode::Sync;
			job.status         = GpuJobStatus::Queued;
			job.label          = label;
			job.cwd            = current_cwd();
			job.argv           = cmd_argv;
			job.worker_pid     = my_pid;
			job.yield_services = yield_services;
			job.enqueued_at    = start_ts;
			st.queue.push_back(job);
			dirty = true;

			if (try_acquire_gpu_job(st, job.id, start_ts)) {
				acquired = true;
				if (const GpuJobRecord *act = find_gpu_job(st, job.id))
					job = *act;
			} else if (no_wait) {
				(void)cancel_queued_gpu_job(st, job.id, start_ts, &pruned);
			}
			return 0;
		},
		err, /*abort_on_sig=*/true);
	if (rc != 0) {
		if (rc == -EINTR && g_gpu_sig != 0) {
			int sig = static_cast<int>(g_gpu_sig);
			sig_guard.restore();
			if (ops.reraise_on_signal)
				reraise_signal_default(sig);
			return 128 + sig;
		}
		std::fprintf(stderr, "cinder gpu run: %s\n", err.c_str());
		return 1;
	}

	if (!acquired && no_wait) {
		std::fprintf(stderr, "cinder gpu run: %s busy or paused (--no-wait)\n",
			     format_gpu_device_mask(dev_mask).c_str());
		return 124;
	}

	bool announced_wait = false;
	while (!acquired) {
		if (!announced_wait) {
			std::fprintf(stderr, "cinder gpu: queued %s (%s) waiting for GPU\n",
				     job.id.c_str(), format_gpu_device_mask(dev_mask).c_str());
			announced_wait = true;
		}

		if (g_gpu_sig != 0) {
			int sig = static_cast<int>(g_gpu_sig);
			std::string ignore_err;
			(void)with_locked_state(
				state_dir, ops,
				[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &pruned) -> int {
					if (cancel_queued_gpu_job(st, job.id, ops.now_sec(), &pruned))
						dirty = true;
					return 0;
				},
				ignore_err);
			maybe_restore_r9700_services(state_dir, ops);
			sig_guard.restore();
			if (ops.reraise_on_signal)
				reraise_signal_default(sig);
			return 128 + sig;
		}

		if (timeout_sec > 0u && (ops.now_sec() - start_ts) >= static_cast<int64_t>(timeout_sec)) {
			std::string ignore_err;
			(void)with_locked_state(
				state_dir, ops,
				[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &pruned) -> int {
					if (cancel_queued_gpu_job(st, job.id, ops.now_sec(), &pruned))
						dirty = true;
					return 0;
				},
				ignore_err);
			maybe_restore_r9700_services(state_dir, ops);
			std::fprintf(stderr, "cinder gpu run: timed out after %us waiting for %s\n",
				     timeout_sec, format_gpu_device_mask(dev_mask).c_str());
			return 124;
		}

		ops.sleep_ms(kPollIntervalMs);

		bool cancelled_externally = false;
		rc = with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
				const GpuJobRecord *existing = find_gpu_job(st, job.id);
				if (!existing || gpu_job_status_is_terminal(existing->status) ||
				    existing->cancel_requested) {
					cancelled_externally = true;
					return 0;
				}
				if (try_acquire_gpu_job(st, job.id, ops.now_sec())) {
					acquired = true;
					dirty = true;
					if (const GpuJobRecord *act = find_gpu_job(st, job.id))
						job = *act;
				}
				return 0;
			},
			err, /*abort_on_sig=*/true);
		if (rc == -EINTR)
			continue;
		if (rc != 0) {
			std::fprintf(stderr, "cinder gpu run: %s\n", err.c_str());
			return 1;
		}
		if (cancelled_externally) {
			std::fprintf(stderr, "cinder gpu run: %s was cancelled while queued\n", job.id.c_str());
			maybe_restore_r9700_services(state_dir, ops);
			return 130;
		}
	}

	if ((job.devices & kGpuDevExternal) != 0u && job.yield_services)
		ensure_r9700_yielded(state_dir, sock_path, ops);

	if (g_gpu_sig != 0) {
		int sig = static_cast<int>(g_gpu_sig);
		std::string ignore_err;
		(void)with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &pruned) -> int {
				if (complete_gpu_job(st, job.id, GpuJobStatus::Cancelled, 128 + sig,
						     "interrupted by signal", ops.now_sec(), &pruned)) {
					dirty = true;
				}
				return 0;
			},
			ignore_err);
		maybe_restore_r9700_services(state_dir, ops);
		sig_guard.restore();
		if (ops.reraise_on_signal)
			reraise_signal_default(sig);
		return 128 + sig;
	}

	ChildExecOutcome outcome = run_child_in_pgroup(state_dir, sock_path, job, ops, /*detached_stdio=*/false);

	{
		std::string ignore_err;
		(void)with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &pruned) -> int {
				if (complete_gpu_job(st, job.id, outcome.status, outcome.exit_code,
						     outcome.error, ops.now_sec(), &pruned)) {
					dirty = true;
				}
				return 0;
			},
			ignore_err);
	}

	maybe_restore_r9700_services(state_dir, ops);

	if (outcome.caught_sig != 0) {
		sig_guard.restore();
		if (ops.reraise_on_signal)
			reraise_signal_default(outcome.caught_sig);
		return 128 + outcome.caught_sig;
	}
	return outcome.exit_code;
}

int cmd_gpu_submit(const InstallPaths &paths,
		   const std::vector<std::string> &args,
		   const GpuPlatformOps &ops)
{
	std::string device_spec;
	std::string label;
	std::string sock_path = default_socket_path();
	std::string state_dir = default_gpu_state_dir();
	bool yield_services   = true;
	bool json_out         = false;
	std::vector<std::string> cmd_argv;

	size_t i = 0u;
	while (i < args.size()) {
		const std::string &a = args[i];
		if (a == "--") {
			for (size_t k = i + 1u; k < args.size(); ++k)
				cmd_argv.push_back(args[k]);
			break;
		} else if (a == "-h" || a == "--help") {
			std::printf("Usage: cinder gpu submit --device <metal|r9700|cuda|both|all> [--label NAME] [--no-yield] [--json] [--socket PATH] [--state-dir DIR] -- <cmd...>\n");
			return 0;
		} else if ((a == "--device" || a == "-d") && i + 1u < args.size()) {
			device_spec = args[++i];
		} else if (a.rfind("--device=", 0u) == 0u) {
			device_spec = a.substr(9u);
		} else if (a == "--label" && i + 1u < args.size()) {
			label = args[++i];
		} else if (a == "--no-yield") {
			yield_services = false;
		} else if (a == "--json") {
			json_out = true;
		} else if (a == "--socket" && i + 1u < args.size()) {
			sock_path = args[++i];
		} else if (a == "--state-dir" && i + 1u < args.size()) {
			state_dir = args[++i];
		} else if (!a.empty() && a[0] != '-') {
			for (size_t k = i; k < args.size(); ++k)
				cmd_argv.push_back(args[k]);
			break;
		} else {
			std::fprintf(stderr, "cinder gpu submit: unknown option '%s'\n", a.c_str());
			return 2;
		}
		++i;
	}

	if (device_spec.empty()) {
		std::fprintf(stderr, "cinder gpu submit: --device <metal|r9700|cuda|both|all> is required\n");
		return 2;
	}
	uint32_t dev_mask = 0u;
	std::string err;
	if (parse_gpu_device_spec(device_spec, dev_mask, err) != 0) {
		std::fprintf(stderr, "cinder gpu submit: %s\n", err.c_str());
		return 2;
	}
	if (cmd_argv.empty()) {
		std::fprintf(stderr, "cinder gpu submit: missing command after '--'\n");
		return 2;
	}
	if (label.empty())
		label = basename_of(cmd_argv[0]);

	if (!ops.use_in_process_worker_fork &&
	    (paths.exe_path.empty() || ::access(paths.exe_path.c_str(), X_OK) != 0)) {
		std::fprintf(stderr, "cinder gpu submit: unable to locate cinder executable '%s'\n",
			     paths.exe_path.c_str());
		return 1;
	}

	/* Step 1: reserve monotonic job_id and ensure safe state_dir/jobs. */
	std::string job_id;
	int rc = with_locked_state(
		state_dir, ops,
		[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
			job_id = allocate_next_gpu_job_id(st);
			if (job_id.empty()) {
				err = "exhausted GPU job ID space";
				return -ERANGE;
			}
			dirty = true;
			return 0;
		},
		err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder gpu submit: %s\n", err.c_str());
		return 1;
	}

	const std::string lp = job_log_path(state_dir, job_id);
	int logfd = ::open(lp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
	if (logfd < 0) {
		std::fprintf(stderr, "cinder gpu submit: failed to create log '%s': %s\n",
			     lp.c_str(), std::strerror(errno));
		return 1;
	}
	::close(logfd);

	/* Step 2: double-fork detached worker synchronized by pid_pipe and go_pipe. */
	int pid_pipe[2] = {-1, -1};
	int go_pipe[2]  = {-1, -1};
	if (::pipe(pid_pipe) != 0 || ::pipe(go_pipe) != 0) {
		std::fprintf(stderr, "cinder gpu submit: pipe failed: %s\n", std::strerror(errno));
		if (pid_pipe[0] >= 0) { ::close(pid_pipe[0]); ::close(pid_pipe[1]); }
		if (go_pipe[0] >= 0)  { ::close(go_pipe[0]);  ::close(go_pipe[1]); }
		return 1;
	}
	(void)::fcntl(pid_pipe[0], F_SETFD, FD_CLOEXEC);
	(void)::fcntl(go_pipe[1], F_SETFD, FD_CLOEXEC);

	std::fflush(stdout);
	std::fflush(stderr);
	pid_t mid = ::fork();
	if (mid < 0) {
		std::fprintf(stderr, "cinder gpu submit: fork failed: %s\n", std::strerror(errno));
		::close(pid_pipe[0]); ::close(pid_pipe[1]);
		::close(go_pipe[0]);  ::close(go_pipe[1]);
		return 1;
	}

	if (mid == 0) {
		::close(pid_pipe[0]);
		::close(go_pipe[1]);
		(void)::setsid();

		pid_t grand = ::fork();
		if (grand < 0) {
			int64_t fail_pid = -1;
			(void)::write(pid_pipe[1], &fail_pid, sizeof(fail_pid));
			_exit(1);
		}
		if (grand > 0) {
			int64_t gpid = static_cast<int64_t>(grand);
			(void)::write(pid_pipe[1], &gpid, sizeof(gpid));
			::close(pid_pipe[1]);
			::close(go_pipe[0]);
			_exit(0);
		}

		/* Grandchild (detached worker adopted by PID 1). */
		::close(pid_pipe[1]);
		char go_byte = 0;
		ssize_t rn = 0;
		do {
			rn = ::read(go_pipe[0], &go_byte, 1u);
		} while (rn < 0 && errno == EINTR);
		::close(go_pipe[0]);
		if (rn != 1 || go_byte != 'G')
			_exit(1);

		int devnull = ::open("/dev/null", O_RDWR | O_CLOEXEC);
		if (devnull >= 0) {
			(void)::dup2(devnull, STDIN_FILENO);
			(void)::dup2(devnull, STDOUT_FILENO);
			(void)::dup2(devnull, STDERR_FILENO);
			::close(devnull);
		}

		if (ops.use_in_process_worker_fork) {
			int wrc = run_gpu_worker_loop(state_dir, sock_path, job_id, ops);
			_exit(wrc);
		}

		std::vector<std::string> wargs = {
			paths.exe_path,
			"gpu",
			"__worker",
			"--state-dir", state_dir,
			"--socket",    sock_path,
			"--job-id",    job_id,
		};
		std::vector<char *> cargv;
		cargv.reserve(wargs.size() + 1u);
		for (const auto &a : wargs)
			cargv.push_back(const_cast<char *>(a.c_str()));
		cargv.push_back(nullptr);
		::execv(paths.exe_path.c_str(), cargv.data());
		_exit(127);
	}

	::close(pid_pipe[1]);
	::close(go_pipe[0]);

	int64_t worker_pid = -1;
	size_t got = 0u;
	char *pbuf = reinterpret_cast<char *>(&worker_pid);
	while (got < sizeof(worker_pid)) {
		ssize_t n = ::read(pid_pipe[0], pbuf + got, sizeof(worker_pid) - got);
		if (n > 0) {
			got += static_cast<size_t>(n);
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else {
			break;
		}
	}
	::close(pid_pipe[0]);

	int mid_status = 0;
	while (::waitpid(mid, &mid_status, 0) < 0 && errno == EINTR) {}

	if (got != sizeof(worker_pid) || worker_pid <= 0) {
		::close(go_pipe[1]);
		std::fprintf(stderr, "cinder gpu submit: failed to spawn detached worker\n");
		return 1;
	}

	/* Step 3: record job in state.json BEFORE releasing worker via go_pipe. */
	GpuJobRecord job;
	job.id             = job_id;
	job.devices        = dev_mask;
	job.mode           = GpuJobMode::Async;
	job.status         = GpuJobStatus::Queued;
	job.label          = label;
	job.cwd            = current_cwd();
	job.argv           = cmd_argv;
	job.worker_pid     = worker_pid;
	job.yield_services = yield_services;
	job.enqueued_at    = ops.now_sec();
	job.log_path       = lp;

	rc = with_locked_state(
		state_dir, ops,
		[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
			st.queue.push_back(job);
			dirty = true;
			return 0;
		},
		err);
	if (rc != 0) {
		::close(go_pipe[1]); /* Signals grandchild to exit immediately. */
		std::fprintf(stderr, "cinder gpu submit: %s\n", err.c_str());
		return 1;
	}

	char go = 'G';
	while (::write(go_pipe[1], &go, 1u) < 0 && errno == EINTR) {}
	::close(go_pipe[1]);

	if (json_out) {
		std::string s = json_stringify(gpu_job_to_json(job)) + "\n";
		std::fwrite(s.data(), 1u, s.size(), stdout);
	} else {
		std::printf("%s\n", job.id.c_str());
	}
	return 0;
}

int cmd_gpu_wait(const std::vector<std::string> &args, const GpuPlatformOps &ops)
{
	std::string job_id;
	std::string state_dir = default_gpu_state_dir();
	uint32_t timeout_sec  = 0u;
	bool json_out         = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			std::printf("Usage: cinder gpu wait <job_id> [--timeout SECS] [--json] [--state-dir DIR]\n");
			return 0;
		} else if (a == "--json") {
			json_out = true;
		} else if (a == "--timeout" && i + 1u < args.size()) {
			if (!parse_u32_strict(args[++i], timeout_sec)) {
				std::fprintf(stderr, "cinder gpu wait: invalid --timeout value '%s'\n", args[i].c_str());
				return 2;
			}
		} else if (a.rfind("--timeout=", 0u) == 0u) {
			if (!parse_u32_strict(a.substr(10u), timeout_sec)) {
				std::fprintf(stderr, "cinder gpu wait: invalid --timeout value '%s'\n", a.substr(10u).c_str());
				return 2;
			}
		} else if (a == "--state-dir" && i + 1u < args.size()) {
			state_dir = args[++i];
		} else if (a == "--socket" && i + 1u < args.size()) {
			++i;
		} else if (job_id.empty() && !a.empty() && a[0] != '-') {
			job_id = a;
		} else {
			std::fprintf(stderr, "cinder gpu wait: unknown argument '%s'\n", a.c_str());
			return 2;
		}
	}

	if (!is_valid_gpu_job_id(job_id)) {
		std::fprintf(stderr, "cinder gpu wait: invalid or missing job_id '%s'\n", job_id.c_str());
		return 2;
	}

	SignalGuard sig_guard;
	const int64_t start_ts = ops.now_sec();

	while (true) {
		bool found = false;
		bool terminal = false;
		bool need_restore = false;
		GpuJobRecord snap;
		std::string err;

		int rc = with_locked_state(
			state_dir, ops,
			[&](GpuSchedState &st, bool &, std::vector<std::string> &) -> int {
				need_restore = should_restore_r9700_services(st);
				if (const GpuJobRecord *j = find_gpu_job(st, job_id)) {
					found = true;
					snap  = *j;
					terminal = gpu_job_status_is_terminal(j->status);
				}
				return 0;
			},
			err, /*abort_on_sig=*/true);

		if (rc == -EINTR && g_gpu_sig != 0)
			return 128 + static_cast<int>(g_gpu_sig);
		if (rc != 0) {
			std::fprintf(stderr, "cinder gpu wait: %s\n", err.c_str());
			return 1;
		}
		if (need_restore)
			maybe_restore_r9700_services(state_dir, ops);

		if (!found) {
			std::fprintf(stderr, "cinder gpu wait: job '%s' not found\n", job_id.c_str());
			return 1;
		}
		if (terminal) {
			if (json_out) {
				std::string s = json_stringify(gpu_job_to_json(snap)) + "\n";
				std::fwrite(s.data(), 1u, s.size(), stdout);
			}
			if (snap.status == GpuJobStatus::Succeeded)
				return 0;
			return (snap.exit_code != 0) ? snap.exit_code : 1;
		}

		if (g_gpu_sig != 0)
			return 128 + static_cast<int>(g_gpu_sig);
		if (timeout_sec > 0u && (ops.now_sec() - start_ts) >= static_cast<int64_t>(timeout_sec)) {
			std::fprintf(stderr, "cinder gpu wait: timed out waiting for %s\n", job_id.c_str());
			return 124;
		}
		ops.sleep_ms(kPollIntervalMs);
	}
}

int cmd_gpu_logs(const std::vector<std::string> &args, const GpuPlatformOps &ops)
{
	std::string job_id;
	std::string state_dir = default_gpu_state_dir();
	uint32_t tail_lines   = 0u;
	bool has_tail         = false;
	bool follow           = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			std::printf("Usage: cinder gpu logs <job_id> [-n LINES] [-f|--follow] [--state-dir DIR]\n");
			return 0;
		} else if (a == "-f" || a == "--follow") {
			follow = true;
		} else if ((a == "-n" || a == "--lines") && i + 1u < args.size()) {
			if (!parse_u32_strict(args[++i], tail_lines)) {
				std::fprintf(stderr, "cinder gpu logs: invalid -n value '%s'\n", args[i].c_str());
				return 2;
			}
			has_tail = true;
		} else if (a == "--state-dir" && i + 1u < args.size()) {
			state_dir = args[++i];
		} else if (job_id.empty() && !a.empty() && a[0] != '-') {
			job_id = a;
		} else {
			std::fprintf(stderr, "cinder gpu logs: unknown argument '%s'\n", a.c_str());
			return 2;
		}
	}

	if (!is_valid_gpu_job_id(job_id)) {
		std::fprintf(stderr, "cinder gpu logs: invalid or missing job_id '%s'\n", job_id.c_str());
		return 2;
	}

	std::string err;
	if (ensure_safe_gpu_state_dir(state_dir, err) != 0) {
		std::fprintf(stderr, "cinder gpu logs: %s\n", err.c_str());
		return 1;
	}

	const std::string lp = job_log_path(state_dir, job_id);
	int fd = ::open(lp.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0) {
		std::fprintf(stderr, "cinder gpu logs: cannot open log for %s (%s): %s\n",
			     job_id.c_str(), lp.c_str(), std::strerror(errno));
		return 1;
	}

	/* Read existing content first. */
	std::string content;
	char buf[4096];
	while (true) {
		ssize_t n = ::read(fd, buf, sizeof(buf));
		if (n > 0) {
			content.append(buf, static_cast<size_t>(n));
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else {
			break;
		}
	}

	if (!has_tail) {
		if (!content.empty())
			std::fwrite(content.data(), 1u, content.size(), stdout);
	} else if (tail_lines > 0u && !content.empty()) {
		size_t lines_found = 0u;
		size_t pos = content.size();
		if (pos > 0u && content[pos - 1u] == '\n')
			--pos;
		while (pos > 0u) {
			--pos;
			if (content[pos] == '\n') {
				++lines_found;
				if (lines_found == tail_lines) {
					++pos;
					break;
				}
			}
		}
		std::fwrite(content.data() + pos, 1u, content.size() - pos, stdout);
	}
	std::fflush(stdout);

	if (!follow) {
		::close(fd);
		return 0;
	}

	SignalGuard sig_guard;
	while (g_gpu_sig == 0) {
		/* Check terminal status BEFORE draining so bytes written right before
		 * transition to terminal state are always flushed before exiting. */
		bool terminal = true;
		GpuSchedState st;
		std::string ignore_err;
		if (load_gpu_sched_state_file(state_file_path(state_dir), st, ignore_err) == 0) {
			if (const GpuJobRecord *j = find_gpu_job(st, job_id))
				terminal = gpu_job_status_is_terminal(j->status);
		}

		bool saw_data = false;
		while (true) {
			ssize_t n = ::read(fd, buf, sizeof(buf));
			if (n > 0) {
				std::fwrite(buf, 1u, static_cast<size_t>(n), stdout);
				saw_data = true;
			} else if (n < 0 && errno == EINTR) {
				break;
			} else {
				break;
			}
		}
		if (saw_data)
			std::fflush(stdout);

		if (terminal)
			break;
		ops.sleep_ms(kPollIntervalMs);
	}

	::close(fd);
	return 0;
}

int cmd_gpu_cancel(const std::vector<std::string> &args, const GpuPlatformOps &ops)
{
	std::string job_id;
	std::string state_dir = default_gpu_state_dir();
	bool force            = false;
	bool json_out         = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			std::printf("Usage: cinder gpu cancel <job_id> [--force] [--json] [--state-dir DIR]\n");
			return 0;
		} else if (a == "--force" || a == "-f") {
			force = true;
		} else if (a == "--json") {
			json_out = true;
		} else if (a == "--state-dir" && i + 1u < args.size()) {
			state_dir = args[++i];
		} else if (a == "--socket" && i + 1u < args.size()) {
			++i;
		} else if (job_id.empty() && !a.empty() && a[0] != '-') {
			job_id = a;
		} else {
			std::fprintf(stderr, "cinder gpu cancel: unknown argument '%s'\n", a.c_str());
			return 2;
		}
	}

	if (!is_valid_gpu_job_id(job_id)) {
		std::fprintf(stderr, "cinder gpu cancel: invalid or missing job_id '%s'\n", job_id.c_str());
		return 2;
	}

	bool found          = false;
	bool was_queued     = false;
	bool was_running    = false;
	int64_t worker_pid  = 0;
	int64_t child_pgid  = 0;
	GpuJobRecord result;
	std::string err;

	int rc = with_locked_state(
		state_dir, ops,
		[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &pruned) -> int {
			for (const auto &j : st.queue) {
				if (j.id == job_id) {
					found      = true;
					was_queued = true;
					worker_pid = j.worker_pid;
					break;
				}
			}
			if (was_queued) {
				if (cancel_queued_gpu_job(st, job_id, ops.now_sec(), &pruned))
					dirty = true;
				if (const GpuJobRecord *h = find_gpu_job(st, job_id))
					result = *h;
				return 0;
			}
			for (auto &j : st.active) {
				if (j.id == job_id) {
					found              = true;
					was_running        = true;
					j.cancel_requested = true;
					worker_pid         = j.worker_pid;
					child_pgid         = j.child_pgid;
					result             = j;
					dirty              = true;
					return 0;
				}
			}
			if (const GpuJobRecord *h = find_gpu_job(st, job_id)) {
				found  = true;
				result = *h;
			}
			return 0;
		},
		err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder gpu cancel: %s\n", err.c_str());
		return 1;
	}
	if (!found) {
		std::fprintf(stderr, "cinder gpu cancel: job '%s' not found\n", job_id.c_str());
		return 1;
	}

	if (was_queued) {
		if (worker_pid > 0 && worker_pid != static_cast<int64_t>(::getpid()))
			(void)::kill(static_cast<pid_t>(worker_pid), SIGTERM);
		maybe_restore_r9700_services(state_dir, ops);
	} else if (was_running) {
		const int sig = force ? SIGKILL : SIGTERM;
		if (child_pgid > 0)
			(void)::kill(-static_cast<pid_t>(child_pgid), sig);
		if (worker_pid > 0 && worker_pid != static_cast<int64_t>(::getpid()))
			(void)::kill(static_cast<pid_t>(worker_pid), SIGTERM);
	}

	if (json_out) {
		std::string s = json_stringify(gpu_job_to_json(result)) + "\n";
		std::fwrite(s.data(), 1u, s.size(), stdout);
	} else if (was_queued) {
		std::printf("cancelled queued job %s\n", job_id.c_str());
	} else if (was_running) {
		std::printf("signalled running job %s (%s)\n", job_id.c_str(), force ? "SIGKILL" : "SIGTERM");
	} else {
		std::printf("job %s already terminal (%s)\n", job_id.c_str(), gpu_job_status_name(result.status));
	}
	return 0;
}

int cmd_gpu_pause(const std::vector<std::string> &args, const GpuPlatformOps &ops)
{
	std::string device_spec;
	std::string reason;
	std::string sock_path = default_socket_path();
	std::string state_dir = default_gpu_state_dir();
	bool stop_services    = false;
	bool json_out         = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			std::printf("Usage: cinder gpu pause <metal|r9700|cuda|both|all> [--reason TEXT] [--stop-services] [--json] [--socket PATH] [--state-dir DIR]\n");
			return 0;
		} else if (a == "--reason" && i + 1u < args.size()) {
			reason = args[++i];
		} else if (a == "--stop-services") {
			stop_services = true;
		} else if (a == "--json") {
			json_out = true;
		} else if (a == "--socket" && i + 1u < args.size()) {
			sock_path = args[++i];
		} else if (a == "--state-dir" && i + 1u < args.size()) {
			state_dir = args[++i];
		} else if (device_spec.empty() && !a.empty() && a[0] != '-') {
			device_spec = a;
		} else {
			std::fprintf(stderr, "cinder gpu pause: unknown argument '%s'\n", a.c_str());
			return 2;
		}
	}

	uint32_t mask = 0u;
	std::string err;
	if (parse_gpu_device_spec(device_spec, mask, err) != 0) {
		std::fprintf(stderr, "cinder gpu pause: %s\n", err.c_str());
		return 2;
	}

	const int64_t now = ops.now_sec();
	int rc = with_locked_state(
		state_dir, ops,
		[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
			if ((mask & kGpuDevMetal) != 0u) {
				st.metal_pause.paused    = true;
				st.metal_pause.reason    = reason;
				st.metal_pause.paused_at = now;
			}
			if ((mask & kGpuDevR9700) != 0u) {
				st.r9700_pause.paused    = true;
				st.r9700_pause.reason    = reason;
				st.r9700_pause.paused_at = now;
			}
			if ((mask & kGpuDevCuda) != 0u) {
				st.cuda_pause.paused    = true;
				st.cuda_pause.reason    = reason;
				st.cuda_pause.paused_at = now;
			}
			if (stop_services && (mask & kGpuDevExternal) != 0u)
				st.yield_state.paused_hold = true;
			dirty = true;
			return 0;
		},
		err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder gpu pause: %s\n", err.c_str());
		return 1;
	}

	if (stop_services && (mask & kGpuDevExternal) != 0u)
		ensure_r9700_yielded(state_dir, sock_path, ops);

	if (json_out) {
		JsonValue o = JsonValue::make_object();
		o["paused"]        = format_gpu_device_mask(mask);
		o["reason"]        = reason;
		o["stop_services"] = stop_services && ((mask & kGpuDevExternal) != 0u);
		std::string s = json_stringify(o) + "\n";
		std::fwrite(s.data(), 1u, s.size(), stdout);
	} else {
		std::printf("paused %s%s%s\n",
			    format_gpu_device_mask(mask).c_str(),
			    reason.empty() ? "" : ": ",
			    reason.c_str());
	}
	return 0;
}

int cmd_gpu_resume(const std::vector<std::string> &args, const GpuPlatformOps &ops)
{
	std::string device_spec;
	std::string state_dir = default_gpu_state_dir();
	bool json_out         = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			std::printf("Usage: cinder gpu resume <metal|r9700|cuda|both|all> [--json] [--state-dir DIR]\n");
			return 0;
		} else if (a == "--json") {
			json_out = true;
		} else if (a == "--state-dir" && i + 1u < args.size()) {
			state_dir = args[++i];
		} else if (a == "--socket" && i + 1u < args.size()) {
			++i;
		} else if (device_spec.empty() && !a.empty() && a[0] != '-') {
			device_spec = a;
		} else {
			std::fprintf(stderr, "cinder gpu resume: unknown argument '%s'\n", a.c_str());
			return 2;
		}
	}

	uint32_t mask = 0u;
	std::string err;
	if (parse_gpu_device_spec(device_spec, mask, err) != 0) {
		std::fprintf(stderr, "cinder gpu resume: %s\n", err.c_str());
		return 2;
	}

	int rc = with_locked_state(
		state_dir, ops,
		[&](GpuSchedState &st, bool &dirty, std::vector<std::string> &) -> int {
			if ((mask & kGpuDevMetal) != 0u)
				st.metal_pause = GpuDevicePause{};
			if ((mask & kGpuDevR9700) != 0u)
				st.r9700_pause = GpuDevicePause{};
			if ((mask & kGpuDevCuda) != 0u)
				st.cuda_pause = GpuDevicePause{};
			if ((mask & kGpuDevExternal) != 0u &&
			    !st.r9700_pause.paused && !st.cuda_pause.paused) {
				st.yield_state.paused_hold = false;
			}
			dirty = true;
			return 0;
		},
		err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder gpu resume: %s\n", err.c_str());
		return 1;
	}

	if ((mask & kGpuDevExternal) != 0u)
		maybe_restore_r9700_services(state_dir, ops);

	if (json_out) {
		JsonValue o = JsonValue::make_object();
		o["resumed"] = format_gpu_device_mask(mask);
		std::string s = json_stringify(o) + "\n";
		std::fwrite(s.data(), 1u, s.size(), stdout);
	} else {
		std::printf("resumed %s\n", format_gpu_device_mask(mask).c_str());
	}
	return 0;
}

int cmd_gpu_worker(const std::vector<std::string> &args, const GpuPlatformOps &ops)
{
	std::string state_dir = default_gpu_state_dir();
	std::string sock_path = default_socket_path();
	std::string job_id;

	for (size_t i = 0u; i < args.size(); ++i) {
		if (args[i] == "--state-dir" && i + 1u < args.size()) {
			state_dir = args[++i];
		} else if (args[i] == "--socket" && i + 1u < args.size()) {
			sock_path = args[++i];
		} else if (args[i] == "--job-id" && i + 1u < args.size()) {
			job_id = args[++i];
		}
	}
	if (!is_valid_gpu_job_id(job_id))
		return 2;
	return run_gpu_worker_loop(state_dir, sock_path, job_id, ops);
}

} /* namespace */

GpuPlatformOps default_gpu_platform_ops()
{
	GpuPlatformOps ops;
	ops.is_pid_alive = [](int64_t pid) -> bool {
		/* Positive pid checks a single process; negative -pgid (< -1) checks a process group. */
		if (pid == 0 || pid == -1)
			return false;
		if (::kill(static_cast<pid_t>(pid), 0) == 0)
			return true;
		return errno == EPERM;
	};
	ops.probe_daemon = [](const std::string &sock_path, struct cinder_telemetry_resp *out) -> int {
		return probe_cinderd(sock_path, out, 1500);
	};
	ops.list_running_servers = []() -> std::vector<std::string> {
		return list_running_managed_servers();
	};
	ops.stop_service = [](const std::string &label) -> int {
		return stop_managed_service(label);
	};
	ops.start_service = [](const std::string &label) -> int {
		return start_managed_service(label);
	};
	ops.now_sec = []() -> int64_t {
		return static_cast<int64_t>(std::time(nullptr));
	};
	ops.sleep_ms = [](uint32_t ms) {
		struct timespec ts {};
		ts.tv_sec  = static_cast<time_t>(ms / 1000u);
		ts.tv_nsec = static_cast<long>((ms % 1000u) * 1000000u);
		(void)::nanosleep(&ts, nullptr);
	};
	ops.use_in_process_worker_fork = false;
	ops.reraise_on_signal          = true;
	return ops;
}

std::string default_gpu_state_dir()
{
	if (const char *env = std::getenv("CINDER_GPU_STATE_DIR"); env && env[0] != '\0')
		return std::string(env);
	if (const char *home = std::getenv("HOME"); home && home[0] != '\0')
		return std::string(home) + "/.cache/cinder/gpu";
	return "/tmp/cinder-gpu-" + std::to_string(static_cast<unsigned long>(::geteuid()));
}

int cmd_gpu_with_ops(const InstallPaths &paths,
		     const std::vector<std::string> &args,
		     const GpuPlatformOps &ops)
{
	if (args.empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help") {
		print_gpu_usage();
		return 0;
	}

	const std::string sub = args[0];
	std::vector<std::string> rest(args.begin() + 1, args.end());

	if (sub == "status")
		return cmd_gpu_status(rest, ops);
	if (sub == "run")
		return cmd_gpu_run(rest, ops);
	if (sub == "submit")
		return cmd_gpu_submit(paths, rest, ops);
	if (sub == "wait")
		return cmd_gpu_wait(rest, ops);
	if (sub == "logs")
		return cmd_gpu_logs(rest, ops);
	if (sub == "cancel")
		return cmd_gpu_cancel(rest, ops);
	if (sub == "pause")
		return cmd_gpu_pause(rest, ops);
	if (sub == "resume")
		return cmd_gpu_resume(rest, ops);
	if (sub == "__worker")
		return cmd_gpu_worker(rest, ops);

	std::fprintf(stderr, "cinder gpu: unknown subcommand '%s'\nRun 'cinder gpu --help' for usage.\n",
		     sub.c_str());
	return 2;
}

int cmd_gpu(const InstallPaths &paths, const std::vector<std::string> &args)
{
	return cmd_gpu_with_ops(paths, args, default_gpu_platform_ops());
}

} /* namespace cinder::cli */
