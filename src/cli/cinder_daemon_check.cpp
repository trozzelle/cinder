/*
 * Cinder CLI: src/cli/cinder_daemon_check.cpp
 */

#include "cli/cinder_daemon_check.h"
#include "cli/cinder_paths.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "base/json.h"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sstream>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>

namespace cinder::cli {
namespace {

bool match_flag_value(const std::vector<std::string> &args, size_t &i, const char *flag,
                      std::string &val, bool *missing_value = nullptr)
{
	if (missing_value)
		*missing_value = false;
	const std::string &a = args[i];
	const size_t flen = std::strlen(flag);
	if (a == flag) {
		if (i + 1u < args.size()) {
			val = args[++i];
			return true;
		}
		if (missing_value)
			*missing_value = true;
		return false;
	}
	if (a.size() >= flen + 1u && a.compare(0u, flen, flag) == 0 && a[flen] == '=') {
		val = a.substr(flen + 1u);
		return true;
	}
	return false;
}

bool option_takes_value(std::string_view flag)
{
	if (const cinder::EngineOptionSpec *spec = cinder::find_engine_option_spec(flag))
		return spec->value_kind != cinder::OptionValueKind::Flag;

	/*
	 * Non-schema engine frontend and CLI options (engine/main.cpp, engine/serve_main.cpp,
	 * engine/cli_options.h, and src/cli/ subcommands) that consume a separate following
	 * argument.
	 */
	static constexpr std::string_view kExtraValueFlags[] = {
		"-m",
		"-p",
		"-c",
		"--config",
		"--prompt",
		"--system",
		"--image",
		"--video",
		"--audio-input",
		"--audio",
		"--language",
		"--audio-format",
		"--output",
		"--tts",
		"--tts-file",
		"--voice",
		"--instructions",
		"--ref-audio",
		"--ref-text",
		"--tts-format",
		"--speed",
		"--temp",
		"--top-k",
		"--top-p",
		"--seed",
		"--steer",
		"--scope-dir",
		"--scope-model",
		"--calibrate-device",
		"--max-queue",
		"--slot-save-path",
		"--responses-store-max",
		"--responses-store-mb",
		"--responses-store-ttl",
		"--thinking-token-budget",
		"--tool-call-parser",
		"--router-config",
	};
	for (const std::string_view f : kExtraValueFlags) {
		if (flag == f)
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
	/* Match EngineOptions defaults in engine/engine_config.h & finalize_engine_options() */
	std::string mode = "single-metal";
	GpuChoice first_gpu = GpuChoice::Hip;
	GpuChoice second_gpu = GpuChoice::Metal;
	GpuChoice prefill_gpu = GpuChoice::Hip;
	GpuChoice decode_gpu = GpuChoice::Metal;
	GpuChoice draft_gpu = GpuChoice::Hip;
	GpuChoice target_gpu = GpuChoice::Metal;
	bool first_set  = false;
	bool second_set = false;

	struct GpuFlagTarget {
		const char *flag;
		GpuChoice *choice;
		bool *was_set;
	};
	const GpuFlagTarget gpu_flags[] = {
		{"--first-gpu", &first_gpu, &first_set},
		{"--second-gpu", &second_gpu, &second_set},
		{"--prefill-gpu", &prefill_gpu, nullptr},
		{"--decode-gpu", &decode_gpu, nullptr},
		{"--draft-gpu", &draft_gpu, nullptr},
		{"--target-gpu", &target_gpu, nullptr},
	};

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "--")
			break;

		std::string val;
		bool missing_val = false;
		if (match_flag_value(args, i, "--mode", val, &missing_val)) {
			mode = val;
			continue;
		}
		if (missing_val)
			return false;

		bool matched_gpu = false;
		for (const auto &gf : gpu_flags) {
			if (match_flag_value(args, i, gf.flag, val, &missing_val)) {
				if (!parse_backend_kind(val, *gf.choice))
					return false;
				if (gf.was_set)
					*gf.was_set = true;
				matched_gpu = true;
				break;
			}
			if (missing_val)
				return false;
		}
		if (matched_gpu)
			continue;

		if (!a.empty() && a[0] == '-' && a.find('=') == std::string::npos &&
		    option_takes_value(a)) {
			if (i + 1u < args.size())
				++i;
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
			first_gpu = GpuChoice::Metal;
		if (!second_set)
			second_gpu = GpuChoice::Hip;
		return first_gpu == GpuChoice::Hip || second_gpu == GpuChoice::Hip;
	}
	if (mode == "layer-split") {
		return first_gpu == GpuChoice::Hip || second_gpu == GpuChoice::Hip;
	}
	if (mode == "prefill-decode" || mode == "prefill-accel") {
		return prefill_gpu == GpuChoice::Hip || decode_gpu == GpuChoice::Hip;
	}
	if (mode == "speculative") {
		return draft_gpu == GpuChoice::Hip || target_gpu == GpuChoice::Hip;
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
