/*
 * Cinder CLI: src/cli/cinder_daemon_check.cpp
 */

#include "cli/cinder_daemon_check.h"
#include "cli/cinder_paths.h"
#include "json.h"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>

namespace cinder::cli {
namespace {

enum class ParsedGpu : uint8_t { Cpu = 0, Metal = 1, Hip = 2, Cuda = 3 };

bool parse_gpu_val(const std::string &s, ParsedGpu &out)
{
	if (s == "cpu") {
		out = ParsedGpu::Cpu;
		return true;
	}
	if (s == "metal") {
		out = ParsedGpu::Metal;
		return true;
	}
	if (s == "hip" || s == "r9700" || s == "amd") {
		out = ParsedGpu::Hip;
		return true;
	}
	if (s == "cuda" || s == "nvidia") {
		out = ParsedGpu::Cuda;
		return true;
	}
	return false;
}

bool match_flag_value(const std::vector<std::string> &args, size_t &i,
		      const char *flag, std::string &val)
{
	const std::string &a = args[i];
	const size_t flen = std::strlen(flag);
	if (a == flag) {
		if (i + 1u < args.size()) {
			val = args[++i];
			return true;
		}
		return false;
	}
	if (a.size() > flen + 1u && a.compare(0u, flen, flag) == 0 && a[flen] == '=') {
		val = a.substr(flen + 1u);
		return true;
	}
	return false;
}

uint64_t json_u64(const cinder::JsonValue &obj, const char *key, bool *present = nullptr)
{
	const cinder::JsonValue *v = obj.find(key);
	if (!v || !v->is_number()) {
		if (present)
			*present = false;
		return 0u;
	}
	const int64_t n = v->as_int(-1);
	if (n < 0) {
		if (present)
			*present = false;
		return 0u;
	}
	if (present)
		*present = true;
	return static_cast<uint64_t>(n);
}

} /* namespace */

bool engine_args_require_hip(const std::vector<std::string> &args)
{
	/* Match EngineOptions defaults in engine/scheduler.h & finalize_engine_options() */
	std::string mode = "single-metal";
	ParsedGpu first_gpu   = ParsedGpu::Hip;
	ParsedGpu second_gpu  = ParsedGpu::Metal;
	ParsedGpu prefill_gpu = ParsedGpu::Hip;
	ParsedGpu decode_gpu  = ParsedGpu::Metal;
	ParsedGpu draft_gpu   = ParsedGpu::Hip;
	ParsedGpu target_gpu  = ParsedGpu::Metal;
	bool first_set  = false;
	bool second_set = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		std::string val;
		if (match_flag_value(args, i, "--mode", val)) {
			mode = val;
			continue;
		}
		if (match_flag_value(args, i, "--first-gpu", val)) {
			if (parse_gpu_val(val, first_gpu))
				first_set = true;
			continue;
		}
		if (match_flag_value(args, i, "--second-gpu", val)) {
			if (parse_gpu_val(val, second_gpu))
				second_set = true;
			continue;
		}
		if (match_flag_value(args, i, "--prefill-gpu", val)) {
			(void)parse_gpu_val(val, prefill_gpu);
			continue;
		}
		if (match_flag_value(args, i, "--decode-gpu", val)) {
			(void)parse_gpu_val(val, decode_gpu);
			continue;
		}
		if (match_flag_value(args, i, "--draft-gpu", val)) {
			(void)parse_gpu_val(val, draft_gpu);
			continue;
		}
		if (match_flag_value(args, i, "--target-gpu", val)) {
			(void)parse_gpu_val(val, target_gpu);
			continue;
		}
	}

	if (mode == "single-cpu" || mode == "cpu" ||
	    mode == "single-metal" || mode == "metal" ||
	    mode == "auto") {
		return false;
	}
	if (mode == "single-hip" || mode == "hip") {
		return true;
	}
	if (mode == "expert-split") {
		if (!first_set)
			first_gpu = ParsedGpu::Metal;
		if (!second_set)
			second_gpu = ParsedGpu::Hip;
		return first_gpu == ParsedGpu::Hip || second_gpu == ParsedGpu::Hip;
	}
	if (mode == "layer-split") {
		return first_gpu == ParsedGpu::Hip || second_gpu == ParsedGpu::Hip;
	}
	if (mode == "prefill-decode" || mode == "prefill-accel") {
		return prefill_gpu == ParsedGpu::Hip || decode_gpu == ParsedGpu::Hip;
	}
	if (mode == "speculative") {
		return draft_gpu == ParsedGpu::Hip || target_gpu == ParsedGpu::Hip;
	}
	return false;
}

int parse_macrdna_stat_json(const std::string &json_text, DaemonTelemetry &out)
{
	out = DaemonTelemetry{};
	cinder::JsonValue root;
	if (cinder::json_parse(json_text, root) != 0 || !root.is_object())
		return -EIO;
	const cinder::JsonValue *ok = root.find("ok");
	if (!ok || !ok->is_bool() || !ok->as_bool())
		return -EIO;

	if (const cinder::JsonValue *v = root.find("product_name"); v && v->is_string())
		out.product_name = v->as_string();
	if (const cinder::JsonValue *v = root.find("pci_id"); v && v->is_string())
		out.pci_id = v->as_string();
	if (const cinder::JsonValue *v = root.find("gfx_target"); v && v->is_string())
		out.gfx_target = v->as_string();
	if (const cinder::JsonValue *v = root.find("gpu_temp_c"); v && v->is_number()) {
		out.has_temp   = true;
		out.gpu_temp_c = v->as_double();
	}
	bool has_vram_used = false;
	bool has_vram_total = false;
	out.vram_used_bytes  = json_u64(root, "vram_used_bytes", &has_vram_used);
	out.vram_total_bytes = json_u64(root, "vram_total_bytes", &has_vram_total);
	out.has_mem          = has_vram_used && has_vram_total && out.vram_total_bytes > 0u;
	out.dart_used_bytes  = json_u64(root, "dart_used_bytes");
	out.dart_pool_bytes  = json_u64(root, "dart_pool_bytes");
	out.active_clients   = static_cast<uint32_t>(json_u64(root, "active_clients"));
	return 0;
}

int probe_macrdnad(const std::string &sock_path,
		   DaemonTelemetry *out_resp,
		   int timeout_ms)
{
	const std::string stat_bin = find_macrdna_stat();
	if (stat_bin.empty() || ::access(stat_bin.c_str(), X_OK) != 0)
		return -ENOENT;

	int pipefd[2] = {-1, -1};
	if (::pipe(pipefd) != 0)
		return -errno;
	(void)::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
	(void)::fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);
	(void)::fcntl(pipefd[0], F_SETFL, O_NONBLOCK);

	pid_t pid = ::fork();
	if (pid < 0) {
		int e = errno;
		::close(pipefd[0]);
		::close(pipefd[1]);
		return -e;
	}
	if (pid == 0) {
		int devnull = ::open("/dev/null", O_RDWR);
		if (devnull >= 0) {
			::dup2(devnull, STDIN_FILENO);
			::dup2(devnull, STDERR_FILENO);
			if (devnull > STDERR_FILENO)
				::close(devnull);
		}
		::dup2(pipefd[1], STDOUT_FILENO);
		::close(pipefd[0]);
		::close(pipefd[1]);
		char *argv[5];
		argv[0] = const_cast<char *>(stat_bin.c_str());
		argv[1] = const_cast<char *>("--socket");
		argv[2] = const_cast<char *>(sock_path.c_str());
		argv[3] = const_cast<char *>("--json");
		argv[4] = nullptr;
		::execv(stat_bin.c_str(), argv);
		::_exit(127);
	}

	::close(pipefd[1]);
	const int effective_timeout = (timeout_ms > 0) ? timeout_ms : 2000;
	const auto deadline = std::chrono::steady_clock::now() +
			      std::chrono::milliseconds(effective_timeout);

	std::string stdout_buf;
	static constexpr size_t kMaxStdoutBytes = 64u * 1024u;
	bool timed_out = false;
	bool eof = false;
	while (!eof) {
		const auto now = std::chrono::steady_clock::now();
		if (now >= deadline) {
			timed_out = true;
			break;
		}
		const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
		struct pollfd pfd{};
		pfd.fd     = pipefd[0];
		pfd.events = POLLIN;
		int prc = ::poll(&pfd, 1, static_cast<int>(rem_ms > 0 ? rem_ms : 1));
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (prc == 0) {
			timed_out = true;
			break;
		}
		if ((pfd.revents & (POLLERR | POLLNVAL)) && !(pfd.revents & POLLIN))
			break;
		char chunk[1024];
		for (;;) {
			ssize_t n = ::read(pipefd[0], chunk, sizeof(chunk));
			if (n > 0) {
				size_t avail = (stdout_buf.size() < kMaxStdoutBytes)
						       ? (kMaxStdoutBytes - stdout_buf.size())
						       : 0u;
				if (avail > 0u) {
					size_t take = static_cast<size_t>(n) < avail ? static_cast<size_t>(n) : avail;
					stdout_buf.append(chunk, take);
				}
				continue;
			}
			if (n == 0) {
				eof = true;
				break;
			}
			if (errno == EINTR)
				continue;
			if (errno == EAGAIN || errno == EWOULDBLOCK)
				break;
			eof = true;
			break;
		}
	}
	::close(pipefd[0]);

	int status = 0;
	if (timed_out) {
		(void)::kill(pid, SIGKILL);
		while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
		return -ETIMEDOUT;
	}
	while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
	if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
		return (::access(sock_path.c_str(), F_OK) == 0) ? -ECONNREFUSED : -ENOENT;

	DaemonTelemetry parsed;
	int prc = parse_macrdna_stat_json(stdout_buf, parsed);
	if (prc != 0)
		return prc;
	if (out_resp)
		*out_resp = std::move(parsed);
	return 0;
}

std::string format_daemon_unavailable_error(const std::string &sock_path, int rc)
{
	std::ostringstream oss;
	if (find_macrdna_stat().empty()) {
		oss << "cinder: macrdna-stat not found while probing " << sock_path
		    << " (macrdna SDK is not installed or not in PATH).\n"
		    << "Install and set up macrdna with:\n"
		    << "  brew install trozzelle/tap/macrdna\n"
		    << "  macrdna setup\n";
		return oss.str();
	}
	oss << "cinder: macrdnad is not running or unreachable on " << sock_path;
	if (rc != 0)
		oss << " (" << std::strerror(rc < 0 ? -rc : rc) << ")";
	oss << ".\n"
	    << "Set up and start macrdna with:\n"
	    << "  macrdna setup\n"
	    << "Or run the daemon directly:\n"
	    << "  macrdna daemon\n"
	    << "Or install it as a background service:\n"
	    << "  macrdna service install\n";
	return oss.str();
}

} /* namespace cinder::cli */
