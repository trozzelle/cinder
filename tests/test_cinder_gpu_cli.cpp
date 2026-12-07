/*
 * Cinder CLI multi-process integration tests: tests/test_cinder_gpu_cli.cpp
 *
 * Zero-GPU multi-process verification of `cinder gpu` runtime behavior:
 * concurrent Metal + R9700 overlap, strict FIFO dual-GPU reservation,
 * sync `run` stdin/env/exit-code/--no-wait/--timeout, SIGINT process-group
 * cleanup & re-raise, async `submit`/`wait`/`logs`/`cancel`, `pause`/`resume`
 * isolation, fake cinderd telemetry, LaunchAgent auto-yield across bursts,
 * crashed-worker yield recovery, and symlink state-dir rejection.
 */

#include "cli/cinder_gpu.h"
#include "cli/cinder_gpu_state.h"
#include "cli/cinder_paths.h"
#include "json.h"

#include <cassert>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <util.h>
#include <vector>

using namespace cinder;
using namespace cinder::cli;

namespace {

std::string make_temp_dir(const char *tag)
{
	std::string tmpl = std::string("/tmp/cinder_gpucli_test_") + tag + "_XXXXXX";
	std::vector<char> buf(tmpl.begin(), tmpl.end());
	buf.push_back('\0');
	char *res = ::mkdtemp(buf.data());
	assert(res != nullptr);
	return std::string(res);
}

void rm_rf(const std::string &path)
{
	if (path.empty() || path == "/" ||
	    path.rfind("/tmp/cinder_gpucli_test_", 0u) != 0u) {
		return;
	}
	std::string cmd = "rm -rf '" + path + "'";
	int rc = std::system(cmd.c_str());
	(void)rc;
}

bool file_exists(const std::string &path)
{
	struct stat st {};
	return ::stat(path.c_str(), &st) == 0;
}

std::string read_file_text(const std::string &path)
{
	std::ifstream ifs(path);
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return oss.str();
}

void write_file_text(const std::string &path, const std::string &content)
{
	std::ofstream ofs(path, std::ios::out | std::ios::trunc);
	assert(ofs.is_open());
	ofs << content;
}

bool wait_for_file(const std::string &path, int max_ms = 5000)
{
	for (int elapsed = 0; elapsed < max_ms; elapsed += 20) {
		if (file_exists(path))
			return true;
		::usleep(20000);
	}
	return file_exists(path);
}

bool wait_for_pid_dead(pid_t pid, int max_ms = 5000)
{
	for (int elapsed = 0; elapsed < max_ms; elapsed += 20) {
		if (::kill(pid, 0) != 0 && errno == ESRCH)
			return true;
		::usleep(20000);
	}
	return ::kill(pid, 0) != 0 && errno == ESRCH;
}

std::string trim_newlines(std::string s)
{
	while (!s.empty() && (s.back() == '\n' || s.back() == '\r'))
		s.pop_back();
	return s;
}

/* File-backed fake LaunchAgent & cinderd fixture shared across forked processes. */
struct FakeServiceFixture {
	std::string dir;
	std::string running_file;
	std::string events_file;
	std::string lock_file;

	explicit FakeServiceFixture(const std::string &root)
		: dir(root + "/fake_svc"),
		  running_file(dir + "/running.txt"),
		  events_file(dir + "/events.log"),
		  lock_file(dir + "/svc.lock")
	{
		assert(::mkdir(dir.c_str(), 0700) == 0);
		write_file_text(running_file, "");
		write_file_text(events_file, "");
	}

	void set_running(const std::vector<std::string> &labels)
	{
		std::ostringstream oss;
		for (const auto &l : labels)
			oss << l << "\n";
		write_file_text(running_file, oss.str());
	}

	std::vector<std::string> read_events() const
	{
		std::vector<std::string> lines;
		std::ifstream ifs(events_file);
		std::string line;
		while (std::getline(ifs, line)) {
			if (!line.empty())
				lines.push_back(line);
		}
		return lines;
	}

	GpuPlatformOps make_ops() const
	{
		GpuPlatformOps ops = default_gpu_platform_ops();
		ops.use_in_process_worker_fork = true;
		ops.reraise_on_signal          = true;

		const std::string rf = running_file;
		const std::string ef = events_file;
		const std::string lf = lock_file;

		auto read_running_locked = [](const std::string &path) -> std::vector<std::string> {
			std::vector<std::string> out;
			std::ifstream ifs(path);
			std::string line;
			while (std::getline(ifs, line)) {
				if (!line.empty())
					out.push_back(line);
			}
			return out;
		};

		auto write_running_locked = [](const std::string &path, const std::vector<std::string> &v) {
			std::ofstream ofs(path, std::ios::out | std::ios::trunc);
			for (const auto &s : v)
				ofs << s << "\n";
		};

		auto with_svc_lock = [lf](auto &&fn) {
			int fd = ::open(lf.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
			assert(fd >= 0);
			while (::flock(fd, LOCK_EX) != 0 && errno == EINTR) {}
			fn();
			(void)::flock(fd, LOCK_UN);
			::close(fd);
		};

		ops.list_running_servers = [rf, read_running_locked, with_svc_lock]() -> std::vector<std::string> {
			std::vector<std::string> out;
			with_svc_lock([&]() { out = read_running_locked(rf); });
			return out;
		};

		ops.stop_service = [rf, ef, read_running_locked, write_running_locked, with_svc_lock](
					   const std::string &label) -> int {
			with_svc_lock([&]() {
				auto cur = read_running_locked(rf);
				std::vector<std::string> next;
				for (const auto &s : cur) {
					if (s != label)
						next.push_back(s);
				}
				write_running_locked(rf, next);
				std::ofstream ofs(ef, std::ios::out | std::ios::app);
				ofs << "STOP " << label << "\n";
			});
			return 0;
		};

		ops.start_service = [rf, ef, read_running_locked, write_running_locked, with_svc_lock](
					    const std::string &label) -> int {
			with_svc_lock([&]() {
				auto cur = read_running_locked(rf);
				bool present = false;
				for (const auto &s : cur) {
					if (s == label)
						present = true;
				}
				if (!present)
					cur.push_back(label);
				write_running_locked(rf, cur);
				std::ofstream ofs(ef, std::ios::out | std::ios::app);
				ofs << "START " << label << "\n";
			});
			return 0;
		};

		ops.probe_daemon = [rf, read_running_locked, with_svc_lock](
					   const std::string &,
					   struct cinder_telemetry_resp *out) -> int {
			if (out) {
				std::memset(out, 0, sizeof(*out));
				std::snprintf(out->product_name, sizeof(out->product_name),
					      "Radeon AI PRO R9700");
				out->vram_total_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
				out->vram_used_bytes  = 4ULL * 1024ULL * 1024ULL * 1024ULL;
				out->gpu_temp_mc      = 41500;
				out->gpu_load_pct     = 12u;
				out->gpu_power_w      = 55u;
				std::vector<std::string> cur;
				with_svc_lock([&]() { cur = read_running_locked(rf); });
				out->active_clients = static_cast<uint32_t>(cur.size());
				if (!cur.empty()) {
					std::snprintf(out->client_names, sizeof(out->client_names),
						      "%s", cur[0].c_str());
				}
			}
			return 0;
		};

		return ops;
	}
};

/* Fork a child process running cmd_gpu_with_ops, capturing stdout and optional stdin. */
struct CapturedCmd {
	int         exit_code = -1;
	int         term_sig  = 0;
	std::string stdout_str;
};

CapturedCmd run_gpu_captured(const std::vector<std::string> &args,
			     const GpuPlatformOps &ops,
			     const std::string &stdin_data = "")
{
	int out_pipe[2] = {-1, -1};
	int in_pipe[2]  = {-1, -1};
	assert(::pipe(out_pipe) == 0);
	assert(::pipe(in_pipe) == 0);

	std::fflush(stdout);
	std::fflush(stderr);
	pid_t pid = ::fork();
	assert(pid >= 0);

	if (pid == 0) {
		::close(out_pipe[0]);
		::close(in_pipe[1]);
		::dup2(out_pipe[1], STDOUT_FILENO);
		::dup2(in_pipe[0], STDIN_FILENO);
		::close(out_pipe[1]);
		::close(in_pipe[0]);

		InstallPaths paths;
		int rc = cmd_gpu_with_ops(paths, args, ops);
		std::fflush(stdout);
		std::fflush(stderr);
		_exit(rc);
	}

	::close(out_pipe[1]);
	::close(in_pipe[0]);
	if (!stdin_data.empty()) {
		size_t off = 0u;
		while (off < stdin_data.size()) {
			ssize_t n = ::write(in_pipe[1], stdin_data.data() + off, stdin_data.size() - off);
			if (n > 0)
				off += static_cast<size_t>(n);
			else if (n < 0 && errno == EINTR)
				continue;
			else
				break;
		}
	}
	::close(in_pipe[1]);

	CapturedCmd res;
	char buf[4096];
	while (true) {
		ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
		if (n > 0)
			res.stdout_str.append(buf, static_cast<size_t>(n));
		else if (n < 0 && errno == EINTR)
			continue;
		else
			break;
	}
	::close(out_pipe[0]);

	int ws = 0;
	while (::waitpid(pid, &ws, 0) < 0 && errno == EINTR) {}
	if (WIFEXITED(ws))
		res.exit_code = WEXITSTATUS(ws);
	else if (WIFSIGNALED(ws))
		res.term_sig = WTERMSIG(ws);
	return res;
}

JsonValue parse_json_or_die(const std::string &text)
{
	JsonValue v;
	std::string err;
	int rc = json_parse(text, v, &err);
	if (rc != 0) {
		std::fprintf(stderr, "JSON parse failed (%s): %s\n", err.c_str(), text.c_str());
		assert(false);
	}
	return v;
}

void test_concurrent_metal_and_r9700_overlap()
{
	const std::string root = make_temp_dir("overlap");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	GpuPlatformOps ops = svc.make_ops();

	const std::string m_flag = root + "/metal.started";
	const std::string r_flag = root + "/r9700.started";

	/* Each job writes its own started flag and waits up to 3s for the other's flag.
	 * Both exit 0 if and only if they run concurrently! */
	const std::string m_cmd =
		"touch '" + m_flag + "'; i=0; "
		"while [ ! -f '" + r_flag + "' ] && [ $i -lt 150 ]; do sleep 0.02; i=$((i+1)); done; "
		"test -f '" + r_flag + "'";
	const std::string r_cmd =
		"touch '" + r_flag + "'; i=0; "
		"while [ ! -f '" + m_flag + "' ] && [ $i -lt 150 ]; do sleep 0.02; i=$((i+1)); done; "
		"test -f '" + m_flag + "'";

	auto s1 = run_gpu_captured({"submit", "--device", "metal", "--state-dir", state_dir,
				    "--", "/bin/sh", "-c", m_cmd}, ops);
	auto s2 = run_gpu_captured({"submit", "--device", "r9700", "--state-dir", state_dir,
				    "--", "/bin/sh", "-c", r_cmd}, ops);
	assert(s1.exit_code == 0 && s2.exit_code == 0);

	const std::string id1 = trim_newlines(s1.stdout_str);
	const std::string id2 = trim_newlines(s2.stdout_str);
	assert(is_valid_gpu_job_id(id1) && is_valid_gpu_job_id(id2));

	auto w1 = run_gpu_captured({"wait", id1, "--timeout", "10", "--state-dir", state_dir}, ops);
	auto w2 = run_gpu_captured({"wait", id2, "--timeout", "10", "--state-dir", state_dir}, ops);
	assert(w1.exit_code == 0);
	assert(w2.exit_code == 0);

	rm_rf(root);
	std::printf("  [PASS] concurrent_metal_and_r9700_overlap\n");
}

void test_strict_fifo_both_reservation()
{
	const std::string root = make_temp_dir("fifo_both");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	GpuPlatformOps ops = svc.make_ops();

	const std::string j1_started = root + "/j1.started";
	const std::string j1_release = root + "/j1.release";
	const std::string order_log  = root + "/order.log";

	const std::string cmd1 =
		"echo j1_start >> '" + order_log + "'; touch '" + j1_started + "'; "
		"while [ ! -f '" + j1_release + "' ]; do sleep 0.02; done; "
		"echo j1_end >> '" + order_log + "'";
	const std::string cmd2 =
		"echo j2_start >> '" + order_log + "'; sleep 0.05; echo j2_end >> '" + order_log + "'";
	const std::string cmd3 =
		"echo j3_start >> '" + order_log + "'; echo j3_end >> '" + order_log + "'";

	auto s1 = run_gpu_captured({"submit", "--device", "r9700", "--label", "j1",
				    "--state-dir", state_dir, "--", "/bin/sh", "-c", cmd1}, ops);
	assert(s1.exit_code == 0);
	const std::string id1 = trim_newlines(s1.stdout_str);
	assert(wait_for_file(j1_started));

	/* Enqueue both (j2) then metal (j3) while j1 holds R9700. */
	auto s2 = run_gpu_captured({"submit", "--device", "both", "--label", "j2",
				    "--state-dir", state_dir, "--", "/bin/sh", "-c", cmd2}, ops);
	assert(s2.exit_code == 0);
	const std::string id2 = trim_newlines(s2.stdout_str);

	auto s3 = run_gpu_captured({"submit", "--device", "metal", "--label", "j3",
				    "--state-dir", state_dir, "--", "/bin/sh", "-c", cmd3}, ops);
	assert(s3.exit_code == 0);
	const std::string id3 = trim_newlines(s3.stdout_str);

	/* Give workers a moment to poll, then verify metal is reserved by j2 and j3 stays queued. */
	::usleep(120000);
	auto st_res = run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	assert(st_res.exit_code == 0);
	JsonValue st_json = parse_json_or_die(st_res.stdout_str);
	assert(st_json["devices"]["r9700"]["state"].as_string() == "busy");
	assert(st_json["devices"]["r9700"]["active_job"].as_string() == id1);
	assert(st_json["devices"]["metal"]["state"].as_string() == "reserved");
	assert(st_json["devices"]["metal"]["reserved_by"].as_string() == id2);

	/* Release j1 and wait for all jobs. */
	write_file_text(j1_release, "go\n");
	assert(run_gpu_captured({"wait", id1, "--timeout", "10", "--state-dir", state_dir}, ops).exit_code == 0);
	assert(run_gpu_captured({"wait", id2, "--timeout", "10", "--state-dir", state_dir}, ops).exit_code == 0);
	assert(run_gpu_captured({"wait", id3, "--timeout", "10", "--state-dir", state_dir}, ops).exit_code == 0);

	const std::string ord = read_file_text(order_log);
	assert(ord == "j1_start\nj1_end\nj2_start\nj2_end\nj3_start\nj3_end\n");

	rm_rf(root);
	std::printf("  [PASS] strict_fifo_both_reservation\n");
}

void test_run_exports_selected_socket_to_child()
{
	const std::string root = make_temp_dir("run_sock");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	GpuPlatformOps ops = svc.make_ops();

	/* The child sees the socket this scheduler was pointed at, not an ambient default. */
	::setenv("CINDER_SOCKET", "/tmp/ambient.sock", 1);
	auto res = run_gpu_captured(
		{"run", "--device", "metal", "--socket", "/tmp/selected.sock", "--state-dir", state_dir, "--",
		 "/bin/sh", "-c", "printf 'SOCK=%s\\n' \"$CINDER_SOCKET\""},
		ops);
	::unsetenv("CINDER_SOCKET");
	assert(res.exit_code == 0);
	assert(res.stdout_str.find("SOCK=/tmp/selected.sock\n") != std::string::npos);

	rm_rf(root);
	std::printf("  [PASS] run_exports_selected_socket_to_child\n");
}

void test_sync_run_stdin_exit_env_timeout_nowait()
{
	const std::string root = make_temp_dir("sync_run");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	GpuPlatformOps ops = svc.make_ops();

	auto res = run_gpu_captured(
		{"run", "--device", "metal", "--state-dir", state_dir, "--",
		 "/bin/sh", "-c", "cat; printf 'DEV=%s ID=%s\\n' \"$CINDER_GPU_DEVICES\" \"$CINDER_GPU_JOB_ID\"; exit 7"},
		ops, "hello_stdin\n");
	assert(res.exit_code == 7);
	assert(res.stdout_str.find("hello_stdin\n") != std::string::npos);
	assert(res.stdout_str.find("DEV=metal ID=job_0001\n") != std::string::npos);

	/* Hold metal with an async job; test --no-wait and --timeout. */
	const std::string hold_started = root + "/hold.started";
	const std::string hold_release = root + "/hold.release";
	auto sh = run_gpu_captured(
		{"submit", "--device", "metal", "--state-dir", state_dir, "--",
		 "/bin/sh", "-c", "touch '" + hold_started + "'; while [ ! -f '" + hold_release + "' ]; do sleep 0.02; done"},
		ops);
	assert(sh.exit_code == 0);
	const std::string hold_id = trim_newlines(sh.stdout_str);
	assert(wait_for_file(hold_started));

	auto nw = run_gpu_captured(
		{"run", "--device", "metal", "--no-wait", "--state-dir", state_dir, "--", "/bin/echo", "nope"},
		ops);
	assert(nw.exit_code == 124);

	auto to = run_gpu_captured(
		{"run", "--device", "metal", "--timeout", "1", "--state-dir", state_dir, "--", "/bin/echo", "nope"},
		ops);
	assert(to.exit_code == 124);

	write_file_text(hold_release, "done\n");
	assert(run_gpu_captured({"wait", hold_id, "--timeout", "10", "--state-dir", state_dir}, ops).exit_code == 0);

	rm_rf(root);
	std::printf("  [PASS] sync_run_stdin_exit_env_timeout_nowait\n");
}

void test_sigint_process_group_cleanup_and_reraise()
{
	const std::string root = make_temp_dir("sigint");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	GpuPlatformOps ops = svc.make_ops();

	const std::string gpid_file  = root + "/grandchild.pid";
	const std::string ready_file = root + "/ready";

	std::fflush(stdout);
	std::fflush(stderr);
	pid_t child = ::fork();
	assert(child >= 0);
	if (child == 0) {
		InstallPaths paths;
		int rc = cmd_gpu_with_ops(
			paths,
			{"run", "--device", "metal", "--state-dir", state_dir, "--",
			 "/bin/sh", "-c",
			 "sleep 30 & echo $! > '" + gpid_file + "'; touch '" + ready_file + "'; wait"},
			ops);
		_exit(rc);
	}

	assert(wait_for_file(ready_file));
	pid_t gpid = static_cast<pid_t>(std::strtol(trim_newlines(read_file_text(gpid_file)).c_str(), nullptr, 10));
	assert(gpid > 0);
	assert(::kill(gpid, 0) == 0);

	/* Send SIGINT to the `cinder gpu run` process. */
	assert(::kill(child, SIGINT) == 0);

	int ws = 0;
	while (::waitpid(child, &ws, 0) < 0 && errno == EINTR) {}
	assert(WIFSIGNALED(ws) && WTERMSIG(ws) == SIGINT);

	/* Grandchild in process group must also be dead. */
	assert(wait_for_pid_dead(gpid, 5000));

	/* State must show metal idle and job cancelled in history. */
	auto st_res = run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	assert(st_res.exit_code == 0);
	JsonValue st_json = parse_json_or_die(st_res.stdout_str);
	assert(st_json["devices"]["metal"]["state"].as_string() == "idle");
	assert(st_json["active"].as_array().empty());
	assert(st_json["history"].as_array().size() == 1u);
	assert(st_json["history"].as_array()[0]["status"].as_string() == "cancelled");

	rm_rf(root);
	std::printf("  [PASS] sigint_process_group_cleanup_and_reraise\n");
}

void test_async_submit_wait_logs_and_cancel()
{
	const std::string root = make_temp_dir("async_ops");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	GpuPlatformOps ops = svc.make_ops();

	const std::string j1_started = root + "/j1.started";
	const std::string j1_release = root + "/j1.release";

	auto s1 = run_gpu_captured(
		{"submit", "--device", "metal", "--label", "logger", "--state-dir", state_dir, "--",
		 "/bin/sh", "-c",
		 "echo line1; echo line2; echo line3; touch '" + j1_started + "'; "
		 "while [ ! -f '" + j1_release + "' ]; do sleep 0.02; done; exit 5"},
		ops);
	assert(s1.exit_code == 0);
	const std::string id1 = trim_newlines(s1.stdout_str);
	assert(wait_for_file(j1_started));

	/* Submit queued job j2 behind j1, then cancel it while queued. */
	auto s2 = run_gpu_captured(
		{"submit", "--device", "metal", "--state-dir", state_dir, "--", "/bin/echo", "never"},
		ops);
	assert(s2.exit_code == 0);
	const std::string id2 = trim_newlines(s2.stdout_str);

	auto c2 = run_gpu_captured({"cancel", id2, "--state-dir", state_dir}, ops);
	assert(c2.exit_code == 0);
	auto w2 = run_gpu_captured({"wait", id2, "--json", "--state-dir", state_dir}, ops);
	assert(w2.exit_code != 0);
	JsonValue w2_json = parse_json_or_die(w2.stdout_str);
	assert(w2_json["status"].as_string() == "cancelled");

	/* Release j1 and inspect wait + logs (full and -n 1). */
	write_file_text(j1_release, "go\n");
	auto w1 = run_gpu_captured({"wait", id1, "--json", "--timeout", "10", "--state-dir", state_dir}, ops);
	assert(w1.exit_code == 5);
	JsonValue w1_json = parse_json_or_die(w1.stdout_str);
	assert(w1_json["status"].as_string() == "failed");
	assert(w1_json["exit_code"].as_int() == 5);

	auto log_all = run_gpu_captured({"logs", id1, "--state-dir", state_dir}, ops);
	assert(log_all.exit_code == 0);
	assert(log_all.stdout_str == "line1\nline2\nline3\n");

	auto log_tail = run_gpu_captured({"logs", id1, "-n", "1", "--state-dir", state_dir}, ops);
	assert(log_tail.exit_code == 0);
	assert(log_tail.stdout_str == "line3\n");

	/* Submit running job j3, cancel it while running, verify grandchild & job terminate cleanly. */
	const std::string j3_started = root + "/j3.started";
	const std::string j3_gpid    = root + "/j3.gpid";
	auto s3 = run_gpu_captured(
		{"submit", "--device", "metal", "--state-dir", state_dir, "--",
		 "/bin/sh", "-c", "sleep 30 & echo $! > '" + j3_gpid + "'; touch '" + j3_started + "'; wait"},
		ops);
	assert(s3.exit_code == 0);
	const std::string id3 = trim_newlines(s3.stdout_str);
	assert(wait_for_file(j3_started));
	pid_t gpid3 = static_cast<pid_t>(std::strtol(trim_newlines(read_file_text(j3_gpid)).c_str(), nullptr, 10));
	assert(gpid3 > 0);

	auto c3 = run_gpu_captured({"cancel", id3, "--state-dir", state_dir}, ops);
	assert(c3.exit_code == 0);
	auto w3 = run_gpu_captured({"wait", id3, "--json", "--timeout", "10", "--state-dir", state_dir}, ops);
	assert(w3.exit_code != 0);
	JsonValue w3_json = parse_json_or_die(w3.stdout_str);
	assert(w3_json["status"].as_string() == "cancelled");
	assert(wait_for_pid_dead(gpid3, 5000));

	rm_rf(root);
	std::printf("  [PASS] async_submit_wait_logs_and_cancel\n");
}

void test_pause_resume_isolation_and_stop_services()
{
	const std::string root = make_temp_dir("pause_resume");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	svc.set_running({"com.cinder.loom-serve"});
	GpuPlatformOps ops = svc.make_ops();

	/* Pause R9700 with --stop-services -> yields loom-serve and holds paused_hold. */
	auto pr = run_gpu_captured(
		{"pause", "r9700", "--reason", "maint", "--stop-services", "--state-dir", state_dir}, ops);
	assert(pr.exit_code == 0);
	auto evs = svc.read_events();
	assert(evs.size() == 1u && evs[0] == "STOP com.cinder.loom-serve");

	/* Submit a `both` job (blocked because R9700 is paused). */
	auto sb = run_gpu_captured(
		{"submit", "--device", "both", "--state-dir", state_dir, "--", "/bin/echo", "both_ran"}, ops);
	assert(sb.exit_code == 0);
	const std::string id_both = trim_newlines(sb.stdout_str);

	/* Metal-only job MUST still run immediately despite queued `both` job! */
	auto rm = run_gpu_captured(
		{"run", "--device", "metal", "--no-wait", "--state-dir", state_dir, "--", "/bin/echo", "metal_ok"}, ops);
	assert(rm.exit_code == 0);
	assert(rm.stdout_str == "metal_ok\n");

	/* Service still yielded while paused_hold is active. */
	assert(svc.read_events().size() == 1u);

	/* Resume R9700 -> `both` runs and finishes -> loom-serve restored once drained. */
	auto res = run_gpu_captured({"resume", "r9700", "--state-dir", state_dir}, ops);
	assert(res.exit_code == 0);
	assert(run_gpu_captured({"wait", id_both, "--timeout", "10", "--state-dir", state_dir}, ops).exit_code == 0);

	evs = svc.read_events();
	assert(evs.size() == 2u);
	assert(evs[0] == "STOP com.cinder.loom-serve");
	assert(evs[1] == "START com.cinder.loom-serve");

	rm_rf(root);
	std::printf("  [PASS] pause_resume_isolation_and_stop_services\n");
}

void test_auto_yield_burst_no_yield_telemetry_and_crash_recovery()
{
	const std::string root = make_temp_dir("yield_burst");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	svc.set_running({"com.cinder.loom-serve"});
	GpuPlatformOps ops = svc.make_ops();

	/* Live telemetry check via status --json. */
	auto st0 = run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	assert(st0.exit_code == 0);
	JsonValue st0_json = parse_json_or_die(st0.stdout_str);
	assert(st0_json["devices"]["r9700"]["cinderd_online"].as_bool() == true);
	assert(st0_json["devices"]["r9700"]["product_name"].as_string() == "Radeon AI PRO R9700");
	assert(st0_json["devices"]["r9700"]["active_clients"].as_int() == 1);

	/* --no-yield R9700 job does NOT touch managed services. */
	auto ny = run_gpu_captured(
		{"run", "--device", "r9700", "--no-yield", "--state-dir", state_dir, "--", "/usr/bin/true"}, ops);
	assert(ny.exit_code == 0);
	assert(svc.read_events().empty());

	/* Burst of two R9700 yielding jobs: single STOP before job 1, single START after job 2. */
	const std::string b1_started = root + "/b1.started";
	const std::string b1_release = root + "/b1.release";
	auto sb1 = run_gpu_captured(
		{"submit", "--device", "r9700", "--state-dir", state_dir, "--",
		 "/bin/sh", "-c", "touch '" + b1_started + "'; while [ ! -f '" + b1_release + "' ]; do sleep 0.02; done"},
		ops);
	assert(sb1.exit_code == 0);
	const std::string id_b1 = trim_newlines(sb1.stdout_str);
	assert(wait_for_file(b1_started));

	auto sb2 = run_gpu_captured(
		{"submit", "--device", "r9700", "--state-dir", state_dir, "--", "/bin/echo", "b2"}, ops);
	assert(sb2.exit_code == 0);
	const std::string id_b2 = trim_newlines(sb2.stdout_str);

	write_file_text(b1_release, "go\n");
	assert(run_gpu_captured({"wait", id_b1, "--timeout", "10", "--state-dir", state_dir}, ops).exit_code == 0);
	assert(run_gpu_captured({"wait", id_b2, "--timeout", "10", "--state-dir", state_dir}, ops).exit_code == 0);

	auto evs = svc.read_events();
	assert(evs.size() == 2u);
	assert(evs[0] == "STOP com.cinder.loom-serve");
	assert(evs[1] == "START com.cinder.loom-serve");

	/* Crash recovery: SIGKILL an active R9700 worker; next `status` reaps and restores service. */
	const std::string cr_started = root + "/cr.started";
	auto scr = run_gpu_captured(
		{"submit", "--device", "r9700", "--state-dir", state_dir, "--",
		 "/bin/sh", "-c", "touch '" + cr_started + "'; sleep 30"},
		ops);
	assert(scr.exit_code == 0);
	const std::string id_cr = trim_newlines(scr.stdout_str);
	assert(wait_for_file(cr_started));

	/* Read active worker_pid and child_pgid from state.json, then SIGKILL both. */
	GpuSchedState cur;
	std::string err;
	for (int i = 0; i < 50; ++i) {
		assert(load_gpu_sched_state_file(state_dir + "/state.json", cur, err) == 0);
		if (!cur.active.empty() && cur.active[0].child_pgid > 0)
			break;
		::usleep(20000);
	}
	assert(cur.active.size() == 1u && cur.active[0].id == id_cr);
	const pid_t wpid = static_cast<pid_t>(cur.active[0].worker_pid);
	const pid_t pgid = static_cast<pid_t>(cur.active[0].child_pgid);
	assert(wpid > 0 && pgid > 0);

	(void)::kill(-pgid, SIGKILL);
	(void)::kill(wpid, SIGKILL);
	assert(wait_for_pid_dead(wpid, 5000));

	/* Next status call reaps dead worker AND restores yielded loom-serve automatically! */
	auto st_after = run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	assert(st_after.exit_code == 0);
	JsonValue st_after_json = parse_json_or_die(st_after.stdout_str);
	assert(st_after_json["devices"]["r9700"]["state"].as_string() == "idle");
	assert(st_after_json["active"].as_array().empty());
	assert(st_after_json["yield_state"]["yielded_labels"].as_array().empty());

	evs = svc.read_events();
	assert(evs.size() == 4u);
	assert(evs[2] == "STOP com.cinder.loom-serve");
	assert(evs[3] == "START com.cinder.loom-serve");

	rm_rf(root);
	std::printf("  [PASS] auto_yield_burst_no_yield_telemetry_and_crash_recovery\n");
}

void test_symlink_state_dir_rejected()
{
	const std::string root = make_temp_dir("symlink");
	const std::string target = root + "/real_dir";
	const std::string link   = root + "/sym_state";
	assert(::mkdir(target.c_str(), 0700) == 0);
	assert(::symlink(target.c_str(), link.c_str()) == 0);

	FakeServiceFixture svc(root);
	GpuPlatformOps ops = svc.make_ops();

	assert(run_gpu_captured({"status", "--state-dir", link}, ops).exit_code != 0);
	assert(run_gpu_captured({"pause", "metal", "--state-dir", link}, ops).exit_code != 0);
	assert(run_gpu_captured({"run", "--device", "metal", "--state-dir", link, "--", "/usr/bin/true"}, ops).exit_code != 0);

	rm_rf(root);
	std::printf("  [PASS] symlink_state_dir_rejected\n");
}

void test_sighup_process_group_cleanup()
{
	const std::string root = make_temp_dir("sighup");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	GpuPlatformOps ops = svc.make_ops();

	const std::string gpid_file  = root + "/grandchild.pid";
	const std::string ready_file = root + "/ready";

	std::fflush(stdout);
	std::fflush(stderr);
	pid_t child = ::fork();
	assert(child >= 0);
	if (child == 0) {
		InstallPaths paths;
		int rc = cmd_gpu_with_ops(
			paths,
			{"run", "--device", "metal", "--state-dir", state_dir, "--",
			 "/bin/sh", "-c",
			 "sleep 30 & echo $! > '" + gpid_file + "'; touch '" + ready_file + "'; wait"},
			ops);
		_exit(rc);
	}

	assert(wait_for_file(ready_file));
	pid_t gpid = static_cast<pid_t>(std::strtol(trim_newlines(read_file_text(gpid_file)).c_str(), nullptr, 10));
	assert(gpid > 0 && ::kill(gpid, 0) == 0);

	assert(::kill(child, SIGHUP) == 0);
	int ws = 0;
	while (::waitpid(child, &ws, 0) < 0 && errno == EINTR) {}
	assert(WIFSIGNALED(ws) && WTERMSIG(ws) == SIGHUP);
	assert(wait_for_pid_dead(gpid, 5000));

	auto st_res = run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	assert(st_res.exit_code == 0);
	JsonValue st_json = parse_json_or_die(st_res.stdout_str);
	assert(st_json["devices"]["metal"]["state"].as_string() == "idle");
	assert(st_json["history"].as_array().size() == 1u);
	assert(st_json["history"].as_array()[0]["status"].as_string() == "cancelled");

	rm_rf(root);
	std::printf("  [PASS] sighup_process_group_cleanup\n");
}

void test_logs_follow_and_log_truncation()
{
	const std::string root = make_temp_dir("logs_follow");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	GpuPlatformOps ops = svc.make_ops();

	/* Pre-populate a stale job_0001.log before state.json exists; submit must truncate it. */
	std::string err;
	assert(ensure_safe_gpu_state_dir(state_dir, err) == 0);
	write_file_text(state_dir + "/jobs/job_0001.log", "STALE_OLD_LINE\n");

	const std::string gate = root + "/gate";
	auto s1 = run_gpu_captured(
		{"submit", "--device", "metal", "--state-dir", state_dir, "--",
		 "/bin/sh", "-c",
		 "echo first_line; while [ ! -f '" + gate + "' ]; do sleep 0.02; done; echo final_line"},
		ops);
	assert(s1.exit_code == 0);
	const std::string id1 = trim_newlines(s1.stdout_str);
	assert(id1 == "job_0001");

	/* Start `logs -f` in a child while job is still running, then release gate. */
	int pipefd[2] = {-1, -1};
	assert(::pipe(pipefd) == 0);
	std::fflush(stdout);
	std::fflush(stderr);
	pid_t lpid = ::fork();
	assert(lpid >= 0);
	if (lpid == 0) {
		::close(pipefd[0]);
		::dup2(pipefd[1], STDOUT_FILENO);
		::close(pipefd[1]);
		InstallPaths paths;
		int rc = cmd_gpu_with_ops(paths, {"logs", id1, "-f", "--state-dir", state_dir}, ops);
		std::fflush(stdout);
		_exit(rc);
	}
	::close(pipefd[1]);

	::usleep(120000);
	write_file_text(gate, "go\n");

	std::string followed;
	char buf[1024];
	while (true) {
		ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
		if (n > 0)
			followed.append(buf, static_cast<size_t>(n));
		else if (n < 0 && errno == EINTR)
			continue;
		else
			break;
	}
	::close(pipefd[0]);
	int ws = 0;
	while (::waitpid(lpid, &ws, 0) < 0 && errno == EINTR) {}
	assert(WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
	assert(followed == "first_line\nfinal_line\n");

	rm_rf(root);
	std::printf("  [PASS] logs_follow_and_log_truncation\n");
}

void test_cancel_force_and_restore_failure_single_attempt()
{
	const std::string root = make_temp_dir("force_restore");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	svc.set_running({"com.cinder.loom-serve"});
	GpuPlatformOps ops = svc.make_ops();

	/* Simulate permanently disabled LaunchAgent (start_service always returns -EPERM). */
	const std::string start_attempts_file = root + "/start_attempts.log";
	ops.start_service = [start_attempts_file](const std::string &lbl) -> int {
		std::ofstream ofs(start_attempts_file, std::ios::out | std::ios::app);
		ofs << lbl << "\n";
		return -EPERM;
	};

	auto r1 = run_gpu_captured({"run", "--device", "r9700", "--state-dir", state_dir, "--", "/usr/bin/true"}, ops);
	assert(r1.exit_code == 0);
	/* Repeated status calls MUST NOT retry the permanently failing start_service. */
	assert(run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops).exit_code == 0);
	assert(run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops).exit_code == 0);
	assert(read_file_text(start_attempts_file) == "com.cinder.loom-serve\n");

	/* cancel --force kills a child that ignores SIGTERM. */
	const std::string ready = root + "/trap.ready";
	auto sf = run_gpu_captured(
		{"submit", "--device", "metal", "--state-dir", state_dir, "--",
		 "/bin/sh", "-c", "trap '' TERM; touch '" + ready + "'; sleep 30"},
		ops);
	assert(sf.exit_code == 0);
	const std::string idf = trim_newlines(sf.stdout_str);
	assert(wait_for_file(ready));

	assert(run_gpu_captured({"cancel", idf, "--force", "--state-dir", state_dir}, ops).exit_code == 0);
	auto wf = run_gpu_captured({"wait", idf, "--json", "--timeout", "10", "--state-dir", state_dir}, ops);
	assert(wf.exit_code != 0);
	JsonValue wf_json = parse_json_or_die(wf.stdout_str);
	assert(wf_json["status"].as_string() == "cancelled");

	rm_rf(root);
	std::printf("  [PASS] cancel_force_and_restore_failure_single_attempt\n");
}

void test_worker_killed_retains_lease_while_child_pgid_alive()
{
	const std::string root = make_temp_dir("orphan_pgid");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	svc.set_running({"com.cinder.loom-serve"});
	GpuPlatformOps ops = svc.make_ops();

	const std::string ready = root + "/orph.ready";
	auto s1 = run_gpu_captured(
		{"submit", "--device", "r9700", "--state-dir", state_dir, "--",
		 "/bin/sh", "-c", "touch '" + ready + "'; sleep 30"},
		ops);
	assert(s1.exit_code == 0);
	const std::string id1 = trim_newlines(s1.stdout_str);
	assert(wait_for_file(ready));

	GpuSchedState cur;
	std::string err;
	for (int i = 0; i < 50; ++i) {
		assert(load_gpu_sched_state_file(state_dir + "/state.json", cur, err) == 0);
		if (!cur.active.empty() && cur.active[0].child_pgid > 0)
			break;
		::usleep(20000);
	}
	assert(cur.active.size() == 1u && cur.active[0].id == id1);
	const pid_t wpid = static_cast<pid_t>(cur.active[0].worker_pid);
	const pid_t pgid = static_cast<pid_t>(cur.active[0].child_pgid);

	/* Kill ONLY worker_pid while leaving child_pgid alive -> lease MUST stay held! */
	(void)::kill(wpid, SIGKILL);
	assert(wait_for_pid_dead(wpid, 5000));

	auto st_mid = run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	assert(st_mid.exit_code == 0);
	JsonValue mid_json = parse_json_or_die(st_mid.stdout_str);
	assert(mid_json["devices"]["r9700"]["state"].as_string() == "busy");
	assert(mid_json["active"].as_array().size() == 1u);
	assert(svc.read_events().size() == 1u); /* STOP only, NOT restored while child still runs! */

	/* Now kill the orphaned child_pgid -> status reaps job and restores loom-serve! */
	(void)::kill(-pgid, SIGKILL);
	assert(wait_for_pid_dead(pgid, 5000));

	auto st_end = run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	assert(st_end.exit_code == 0);
	JsonValue end_json = parse_json_or_die(st_end.stdout_str);
	assert(end_json["devices"]["r9700"]["state"].as_string() == "idle");
	assert(end_json["active"].as_array().empty());
	auto evs = svc.read_events();
	assert(evs.size() == 2u && evs[1] == "START com.cinder.loom-serve");

	rm_rf(root);
	std::printf("  [PASS] worker_killed_retains_lease_while_child_pgid_alive\n");
}

void test_detached_worker_external_sigstop_and_interactive_pty()
{
	const std::string root = make_temp_dir("stop_pty");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	GpuPlatformOps ops = svc.make_ops();

	/* 1. External SIGSTOP + SIGCONT on a detached async child must NOT stop the worker. */
	const std::string ready = root + "/stop.ready";
	const std::string go    = root + "/stop.go";
	auto s1 = run_gpu_captured(
		{"submit", "--device", "metal", "--state-dir", state_dir, "--",
		 "/bin/sh", "-c",
		 "touch '" + ready + "'; while [ ! -f '" + go + "' ]; do sleep 0.02; done; echo resumed_ok"},
		ops);
	assert(s1.exit_code == 0);
	const std::string id1 = trim_newlines(s1.stdout_str);
	assert(wait_for_file(ready));

	GpuSchedState cur;
	std::string err;
	for (int i = 0; i < 50; ++i) {
		assert(load_gpu_sched_state_file(state_dir + "/state.json", cur, err) == 0);
		if (!cur.active.empty() && cur.active[0].child_pgid > 0)
			break;
		::usleep(20000);
	}
	assert(cur.active.size() == 1u);
	const pid_t pgid = static_cast<pid_t>(cur.active[0].child_pgid);
	assert(::kill(-pgid, SIGSTOP) == 0);
	::usleep(120000); /* Give worker multiple poll ticks while child is stopped. */
	write_file_text(go, "1\n");
	assert(::kill(-pgid, SIGCONT) == 0);

	auto w1 = run_gpu_captured({"wait", id1, "--timeout", "10", "--state-dir", state_dir}, ops);
	assert(w1.exit_code == 0);
	auto l1 = run_gpu_captured({"logs", id1, "--state-dir", state_dir}, ops);
	assert(l1.exit_code == 0 && l1.stdout_str == "resumed_ok\n");

	/* 2. Interactive PTY `run` hands off foreground TTY without hanging on SIGTTIN/SIGTTOU. */
	int master_fd = -1;
	int slave_fd  = -1;
	assert(::openpty(&master_fd, &slave_fd, nullptr, nullptr, nullptr) == 0);

	std::fflush(stdout);
	std::fflush(stderr);
	pid_t pty_pid = ::fork();
	assert(pty_pid >= 0);
	if (pty_pid == 0) {
		::close(master_fd);
		assert(::setsid() >= 0);
		(void)::ioctl(slave_fd, TIOCSCTTY, 0);
		::dup2(slave_fd, STDIN_FILENO);
		::dup2(slave_fd, STDOUT_FILENO);
		::dup2(slave_fd, STDERR_FILENO);
		if (slave_fd > STDERR_FILENO)
			::close(slave_fd);
		InstallPaths paths;
		int rc = cmd_gpu_with_ops(
			paths,
			{"run", "--device", "metal", "--state-dir", state_dir, "--",
			 "/bin/sh", "-c", "read line; echo TTY_GOT:$line"},
			ops);
		std::fflush(stdout);
		_exit(rc);
	}
	::close(slave_fd);
	::usleep(120000);
	const char *msg = "hello_pty\n";
	assert(::write(master_fd, msg, std::strlen(msg)) == static_cast<ssize_t>(std::strlen(msg)));

	std::string pty_out;
	char buf[1024];
	int ws = 0;
	int flags = ::fcntl(master_fd, F_GETFL, 0);
	(void)::fcntl(master_fd, F_SETFL, flags | O_NONBLOCK);
	bool exited = false;
	for (int t = 0; t < 250; ++t) {
		ssize_t n = ::read(master_fd, buf, sizeof(buf));
		if (n > 0)
			pty_out.append(buf, static_cast<size_t>(n));
		if (!exited && ::waitpid(pty_pid, &ws, WNOHANG) == pty_pid)
			exited = true;
		if (exited && n <= 0)
			break;
		::usleep(20000);
	}
	::close(master_fd);
	if (!exited)
		while (::waitpid(pty_pid, &ws, 0) < 0 && errno == EINTR) {}
	assert(WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
	assert(pty_out.find("TTY_GOT:hello_pty") != std::string::npos);

	rm_rf(root);
	std::printf("  [PASS] detached_worker_external_sigstop_and_interactive_pty\n");
}

void test_cuda_pause_resume_status_and_yield()
{
	const std::string root = make_temp_dir("cuda_cli");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	svc.set_running({"com.cinder.serve"});
	GpuPlatformOps ops = svc.make_ops();

	/* Pause cuda with --stop-services and verify status --json reflects paused cuda + yielded service. */
	auto p = run_gpu_captured({"pause", "cuda", "--reason", "nv-test", "--stop-services", "--json",
				   "--state-dir", state_dir}, ops);
	assert(p.exit_code == 0);
	JsonValue pj = parse_json_or_die(p.stdout_str);
	assert(pj["paused"].as_string() == "cuda");
	assert(pj["stop_services"].as_bool());
	auto evs = svc.read_events();
	assert(evs.size() == 1u && evs[0] == "STOP com.cinder.serve");

	auto st_paused = run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	assert(st_paused.exit_code == 0);
	JsonValue sj = parse_json_or_die(st_paused.stdout_str);
	const JsonValue *devs = sj.find("devices");
	assert(devs && devs->is_object());
	const JsonValue *cdev = devs->find("cuda");
	assert(cdev && cdev->is_object());
	assert(cdev->find("paused") && cdev->find("paused")->as_bool());
	assert(cdev->find("pause_reason") && cdev->find("pause_reason")->as_string() == "nv-test");

	/* --no-wait on paused cuda fails fast, while metal still runs. */
	auto blocked = run_gpu_captured({"run", "--device", "cuda", "--no-wait",
					 "--state-dir", state_dir, "--", "/bin/echo", "nope"}, ops);
	assert(blocked.exit_code != 0);
	auto metal_ok = run_gpu_captured({"run", "--device", "metal", "--no-wait",
					  "--state-dir", state_dir, "--", "/bin/echo", "metal_ok"}, ops);
	assert(metal_ok.exit_code == 0 && metal_ok.stdout_str == "metal_ok\n");

	/* Resume cuda restores service and allows cuda run with auto-yield + restore. */
	auto res = run_gpu_captured({"resume", "cuda", "--state-dir", state_dir}, ops);
	assert(res.exit_code == 0);
	evs = svc.read_events();
	assert(evs.size() == 2u && evs[1] == "START com.cinder.serve");

	auto cuda_ok = run_gpu_captured({"run", "--device", "cuda",
					 "--state-dir", state_dir, "--", "/bin/echo", "cuda_ok"}, ops);
	assert(cuda_ok.exit_code == 0 && cuda_ok.stdout_str == "cuda_ok\n");
	evs = svc.read_events();
	assert(evs.size() == 4u && evs[2] == "STOP com.cinder.serve" && evs[3] == "START com.cinder.serve");

	rm_rf(root);
	std::printf("  [PASS] cuda_pause_resume_status_and_yield\n");
}

} /* namespace */

int main()
{
	std::printf("Running Cinder GPU scheduler CLI integration tests...\n");
	test_concurrent_metal_and_r9700_overlap();
	test_strict_fifo_both_reservation();
	test_sync_run_stdin_exit_env_timeout_nowait();
	test_run_exports_selected_socket_to_child();
	test_sigint_process_group_cleanup_and_reraise();
	test_async_submit_wait_logs_and_cancel();
	test_pause_resume_isolation_and_stop_services();
	test_auto_yield_burst_no_yield_telemetry_and_crash_recovery();
	test_symlink_state_dir_rejected();
	test_sighup_process_group_cleanup();
	test_logs_follow_and_log_truncation();
	test_cancel_force_and_restore_failure_single_attempt();
	test_worker_killed_retains_lease_while_child_pgid_alive();
	test_detached_worker_external_sigstop_and_interactive_pty();
	test_cuda_pause_resume_status_and_yield();
	std::printf("All Cinder GPU scheduler CLI integration tests passed.\n");
	return 0;
}
