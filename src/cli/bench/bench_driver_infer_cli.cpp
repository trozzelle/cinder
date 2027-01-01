/*
 * Cinder CLI: src/cli/bench/bench_driver_infer_cli.cpp
 *
 * `cinder-infer` benchmark driver (`InferBenchDriver`), signal guard, host info,
 * and `cinder bench` CLI entrypoint (`cmd_bench`).
 */

#include "cli/cinder_bench.h"
#include "cli/bench/internal/bench_internal.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_models.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_power.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <poll.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
extern char **environ;

namespace cinder::cli
{
namespace
{

using bench_detail::is_local_http_url;
using bench_detail::set_err;
using bench_detail::trim_ws;
using BenchClock = std::chrono::steady_clock;

std::vector<std::string> build_engine_child_env(const InstallPaths &paths)
{
	std::vector<std::string> env_strs;
	bool has_hip_lib = false;
	bool has_hsaco = false;
	bool has_sock = false;
	if (environ != nullptr) {
		for (char **ep = environ; *ep != nullptr; ++ep) {
			const std::string_view kv(*ep);
			if (kv.rfind("CINDER_HIP_LIB=", 0u) == 0u) {
				if (kv.size() == 15u)
					continue;
				has_hip_lib = true;
			} else if (kv.rfind("CINDER_HSACO=", 0u) == 0u) {
				if (kv.size() == 13u)
					continue;
				has_hsaco = true;
			} else if (kv.rfind("MACRDNA_SOCKET=", 0u) == 0u) {
				if (kv.size() == 15u)
					continue;
				has_sock = true;
			}
			env_strs.emplace_back(kv);
		}
	}
	if (!has_hip_lib) {
		const std::string hip = find_hip_library(paths);
		if (!hip.empty())
			env_strs.push_back("CINDER_HIP_LIB=" + hip);
	}
	if (!has_hsaco) {
		const std::string hsaco = find_hsaco_file(paths);
		if (!hsaco.empty())
			env_strs.push_back("CINDER_HSACO=" + hsaco);
	}
	if (!has_sock) {
		const std::string sock = default_socket_path();
		if (!sock.empty())
			env_strs.push_back("MACRDNA_SOCKET=" + sock);
	}
	return env_strs;
}

class InferBenchDriver final : public BenchDriver
{
public:
	InferBenchDriver(const InstallPaths &paths, const BenchOptions &opts,
	                 const std::string &resolved_model_path,
	                 const volatile sig_atomic_t *cancel_flag,
	                 const std::string &infer_bin_override)
	    : paths_(paths), opts_(opts), resolved_model_path_(resolved_model_path),
	      cancel_flag_(cancel_flag), infer_bin_override_(infer_bin_override)
	{
	}

	int prepare_cell(const std::string &mode, const std::string &kv_type,
	                 uint32_t /*max_concurrency*/, uint32_t context_len, BenchCellContext &ctx,
	                 std::string *err) override
	{
		ctx = BenchCellContext{};
		context_len_ = context_len;
		const std::string bin = infer_bin_override_.empty()
		                                ? find_libexec_binary(paths_, "cinder-infer")
		                                : infer_bin_override_;
		if (::access(bin.c_str(), X_OK) != 0) {
			set_err(err, "cinder-infer executable not found or not executable: " + bin);
			return -ENOENT;
		}

		std::vector<std::string> probe_args = {"--mode", mode, "--kv-type", kv_type};
		for (const auto &a : opts_.extra_args)
			probe_args.push_back(a);
		if (infer_bin_override_.empty() && engine_args_require_hip(probe_args)) {
			const std::string sock = default_socket_path();
			const int drc = probe_macrdnad(sock);
			if (drc != 0) {
				set_err(err, trim_ws(format_daemon_unavailable_error(sock, drc)));
				return drc;
			}
		}
		DaemonTelemetry dt;
		if (probe_macrdnad(default_socket_path(), &dt, 1000) == 0) {
			ctx.has_gpu_telemetry = true;
			ctx.gpu_telemetry = dt;
		}
		return 0;
	}

	int run_iteration(const BenchRequest &req, BenchIterationResult &out,
	                  std::string *err) override
	{
		out = BenchIterationResult{};
		const std::string bin = infer_bin_override_.empty()
		                                ? find_libexec_binary(paths_, "cinder-infer")
		                                : infer_bin_override_;
		const std::string prompt =
			req.prompts.empty() ? std::string("Hello") : req.prompts[0];
		if (prompt.size() > 256u * 1024u) {
			set_err(err, "prompt exceeds --driver infer argv size limit (256 KiB); use "
			             "--driver serve for long prompts");
			return -E2BIG;
		}

		std::vector<std::string> argv_strs = {
			bin,
			"--model",
			resolved_model_path_,
			"--mode",
			req.mode,
			"--kv-type",
			req.kv_type,
			"--context-len",
			std::to_string(context_len_),
			"--max-tokens",
			std::to_string(req.target_gen_tokens),
			"--temp",
			"0",
			"--seed",
			std::to_string(req.seed),
			"--no-chat",
			"--prompt",
			prompt,
		};
		for (const auto &a : opts_.extra_args)
			argv_strs.push_back(a);

		/* Prepare argv and envp in the parent so the child performs only async-signal-safe calls. */
		std::vector<char *> cargv;
		cargv.reserve(argv_strs.size() + 1u);
		for (auto &s : argv_strs)
			cargv.push_back(s.data());
		cargv.push_back(nullptr);

		std::vector<std::string> env_strs = build_engine_child_env(paths_);
		std::vector<char *> cenvp;
		cenvp.reserve(env_strs.size() + 1u);
		for (auto &s : env_strs)
			cenvp.push_back(s.data());
		cenvp.push_back(nullptr);

		int pipefd[2] = {-1, -1};
		if (::pipe(pipefd) != 0) {
			set_err(err, std::string("pipe() failed: ") + std::strerror(errno));
			return -errno;
		}

		const auto t0 = BenchClock::now();
		const pid_t child = ::fork();
		if (child < 0) {
			const int e = errno;
			::close(pipefd[0]);
			::close(pipefd[1]);
			set_err(err, std::string("fork() failed: ") + std::strerror(e));
			return -e;
		}

		if (child == 0) {
			::close(pipefd[0]);
			const int devnull = ::open("/dev/null", O_RDWR);
			if (devnull >= 0) {
				(void)::dup2(devnull, STDIN_FILENO);
				(void)::dup2(devnull, STDOUT_FILENO);
				if (devnull > STDERR_FILENO)
					::close(devnull);
			}
			(void)::dup2(pipefd[1], STDERR_FILENO);
			if (pipefd[1] > STDERR_FILENO)
				::close(pipefd[1]);

			::execve(bin.c_str(), cargv.data(), cenvp.data());
			static constexpr char kFail[] = "cinder-infer: execve failed\n";
			(void)::write(STDERR_FILENO, kFail, sizeof(kFail) - 1u);
			::_exit(127);
		}

		::close(pipefd[1]);
		const int fl = ::fcntl(pipefd[0], F_GETFL, 0);
		if (fl >= 0)
			(void)::fcntl(pipefd[0], F_SETFL, fl | O_NONBLOCK);

		auto kill_and_reap = [&]() {
			::kill(child, SIGTERM);
			for (int i = 0; i < 20; ++i) {
				int st = 0;
				if (::waitpid(child, &st, WNOHANG) == child)
					return;
				::usleep(50000);
			}
			::kill(child, SIGKILL);
			int st = 0;
			while (::waitpid(child, &st, 0) < 0 && errno == EINTR) {}
		};

		const auto deadline =
			BenchClock::now() + std::chrono::seconds(opts_.request_timeout_sec);
		std::string captured;
		char buf[4096];
		bool eof = false;

		while (!eof) {
			if (cancel_flag_ && *cancel_flag_) {
				::close(pipefd[0]);
				kill_and_reap();
				set_err(err, "cancelled during cinder-infer");
				return -ECANCELED;
			}
			if (BenchClock::now() >= deadline) {
				::close(pipefd[0]);
				kill_and_reap();
				set_err(err, "cinder-infer timed out after " +
				                     std::to_string(opts_.request_timeout_sec) +
				                     "s");
				return -ETIMEDOUT;
			}
			struct pollfd pfd{};
			pfd.fd = pipefd[0];
			pfd.events = POLLIN;
			const int pr = ::poll(&pfd, 1, 50);
			if (pr < 0) {
				if (errno == EINTR)
					continue;
				break;
			}
			if (pr == 0)
				continue;
			const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
			if (n > 0) {
				captured.append(buf, static_cast<size_t>(n));
				if (captured.size() > 512u * 1024u)
					captured.erase(0u, captured.size() - 256u * 1024u);
			} else if (n == 0) {
				eof = true;
			} else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
				break;
			}
		}
		::close(pipefd[0]);

		int status = 0;
		while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {}
		const auto t1 = BenchClock::now();

		if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
			std::string msg = "cinder-infer failed";
			if (WIFEXITED(status))
				msg += " (exit code " + std::to_string(WEXITSTATUS(status)) + ")";
			else if (WIFSIGNALED(status))
				msg += " (signal " + std::to_string(WTERMSIG(status)) + ")";
			const std::string tail = trim_ws(captured);
			if (!tail.empty())
				msg += ": " +
				       tail.substr(tail.size() > 512u ? tail.size() - 512u : 0u);
			set_err(err, msg);
			return -EIO;
		}

		ParsedInferStats pst;
		if (parse_cinder_infer_stats_line(captured, pst) != 0) {
			set_err(err, "failed to parse [cinder-infer] stats line from stderr");
			return -EIO;
		}

		BenchSingleSample s;
		s.prompt_tokens = pst.prompt_tokens;
		s.gen_tokens = pst.generated_tokens;
		s.prefill_tok_s = pst.prefill_tok_s;
		s.decode_tok_s = pst.decode_tok_s;
		s.ttft_ms = (pst.prefill_tok_s > 0.0 && pst.prompt_tokens > 0u)
		                    ? (static_cast<double>(pst.prompt_tokens) / pst.prefill_tok_s *
		                       1000.0)
		                    : 0.0;
		s.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
		s.has_infer_metrics = true;
		s.infer_mode = pst.mode;
		s.handoff_us = pst.handoff_us;
		s.state_transfer_ms = pst.state_transfer_ms;
		s.spec_accept_rate = pst.spec_accept_rate;
		s.zero_copy = pst.zero_copy;

		out.requests.push_back(s);
		out.wall_ms = s.total_ms;
		out.agg_decode_tok_s = s.decode_tok_s;
		return 0;
	}

	void finish_cell() override {}

private:
	InstallPaths paths_;
	BenchOptions opts_;
	std::string resolved_model_path_;
	const volatile sig_atomic_t *cancel_flag_ = nullptr;
	std::string infer_bin_override_;
	uint32_t context_len_ = 2048u;
};

volatile sig_atomic_t g_bench_cancel = 0;

void on_bench_signal(int /*sig*/)
{
	g_bench_cancel = 1;
}

struct BenchSignalGuard {
	struct sigaction old_int{};
	struct sigaction old_term{};
	struct sigaction old_hup{};
	struct sigaction old_quit{};
	struct sigaction old_pipe{};
	bool has_int = false;
	bool has_term = false;
	bool has_hup = false;
	bool has_quit = false;
	bool has_pipe = false;

	BenchSignalGuard()
	{
		g_bench_cancel = 0;
		struct sigaction sa{};
		sa.sa_handler = on_bench_signal;
		sigemptyset(&sa.sa_mask);
		sa.sa_flags = 0;
		has_int = (::sigaction(SIGINT, &sa, &old_int) == 0);
		has_term = (::sigaction(SIGTERM, &sa, &old_term) == 0);
		has_hup = (::sigaction(SIGHUP, &sa, &old_hup) == 0);
		has_quit = (::sigaction(SIGQUIT, &sa, &old_quit) == 0);
		struct sigaction ign{};
		ign.sa_handler = SIG_IGN;
		sigemptyset(&ign.sa_mask);
		ign.sa_flags = 0;
		has_pipe = (::sigaction(SIGPIPE, &ign, &old_pipe) == 0);
	}

	~BenchSignalGuard()
	{
		if (has_int)
			(void)::sigaction(SIGINT, &old_int, nullptr);
		if (has_term)
			(void)::sigaction(SIGTERM, &old_term, nullptr);
		if (has_hup)
			(void)::sigaction(SIGHUP, &old_hup, nullptr);
		if (has_quit)
			(void)::sigaction(SIGQUIT, &old_quit, nullptr);
		if (has_pipe)
			(void)::sigaction(SIGPIPE, &old_pipe, nullptr);
	}
};

BenchHostInfo probe_host_info()
{
	BenchHostInfo info;
#ifdef __APPLE__
	char cpu_buf[256] = {};
	size_t cpu_len = sizeof(cpu_buf) - 1u;
	if (::sysctlbyname("machdep.cpu.brand_string", cpu_buf, &cpu_len, nullptr, 0) == 0 &&
	    cpu_len > 0u) {
		cpu_buf[std::min(cpu_len, sizeof(cpu_buf) - 1u)] = '\0';
		info.cpu = trim_ws(cpu_buf);
	}
	uint64_t mem = 0u;
	size_t mem_len = sizeof(mem);
	if (::sysctlbyname("hw.memsize", &mem, &mem_len, nullptr, 0) == 0)
		info.ram_bytes = mem;
#endif
	return info;
}

std::string format_utc_now()
{
	const std::time_t now = std::time(nullptr);
	struct tm utc{};
	::gmtime_r(&now, &utc);
	char buf[32] = {};
	std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc);
	return std::string(buf);
}

void print_bench_usage()
{
	const std::string mode_list =
		join_canonical_names(canonical_exec_mode_names_with_auto(), ", ");
	const std::string kv_list = join_canonical_names(canonical_kv_type_names(), ", ");
	std::printf(
		"Usage:\n"
		"  cinder bench <MODEL> [options] [-- <extra cinder-serve / cinder-infer flags>]\n"
		"  cinder bench --url <http://host:port|unix:/path> [--model <id>] [options]\n"
		"\n"
		"Target & Driver:\n"
		"  -m, --model <MODEL>          Local checkpoint path, cached model ID, or HF repo "
		"ref\n"
		"  --url <http://host:port|unix:/path>\n"
		"                               Attach to a running Cinder or OpenAI-compatible "
		"server\n"
		"  --api-key <key>              Bearer token (default: $CINDER_API_KEY)\n"
		"  --driver <serve|infer>       Execution driver (default: serve)\n"
		"  --no-pull                    Never auto-pull an uncached HF model reference\n"
		"\n"
		"Sweep Matrix (comma-separated lists):\n"
		"  --mode <list>                Engine modes: %s (default: auto; managed mode "
		"only)\n"
		"  --kv-type <list>             KV cache formats: %s (default: f16)\n"
		"  -p, --prompt-tokens <list>   Prompt token lengths (default: 512)\n"
		"  -n, --gen-tokens <list>      Generated token lengths (default: 128)\n"
		"  -c, --concurrency <list>     Parallel request counts 1..64 (default: 1; serve "
		"driver)\n"
		"\n"
		"Execution & Reporting:\n"
		"  --warmup <N>                 Warmup iterations per cell (default: 1)\n"
		"  -r, --repeats <N>            Measured repeats per cell (default: 3)\n"
		"  --context-len <N>            Explicit context length (default: auto)\n"
		"  --seed <N>                   RNG seed (default: 42)\n"
		"  --warm-prefix                Reuse identical prefix across repeats to benchmark "
		"prefix cache\n"
		"  --startup-timeout <sec>      Managed server startup timeout (default: 120)\n"
		"  --request-timeout <sec>      Per-request timeout (default: 300)\n"
		"  --keep-awake / --no-keep-awake  Prevent macOS idle sleep during sweeps "
		"(default: on)\n"
		"  --format <md|json|csv>       Output format (default: md)\n"
		"  -o, --output <path>          Write formatted report to file in addition to "
		"stdout\n"
		"  --baseline <prev.json>       Compare against a prior cinder.bench/v1 JSON file\n"
		"  -q, --quiet                  Suppress progress output on stderr\n"
		"  -h, --help                   Show this help message\n",
		mode_list.c_str(), kv_list.c_str());
}

} /* namespace */

std::unique_ptr<BenchDriver> create_infer_bench_driver(const InstallPaths &paths,
                                                       const BenchOptions &opts,
                                                       const std::string &resolved_model_path,
                                                       const volatile sig_atomic_t *cancel_flag,
                                                       const std::string &infer_bin_override)
{
	return std::make_unique<InferBenchDriver>(paths, opts, resolved_model_path, cancel_flag,
	                                          infer_bin_override);
}

int cmd_bench(const InstallPaths &paths, const std::vector<std::string> &args)
{
	BenchOptions opts;
	std::string perr;
	if (parse_bench_args(args, opts, perr) != 0) {
		std::fprintf(stderr, "cinder bench: %s\nRun 'cinder bench --help' for usage.\n",
		             perr.c_str());
		return 2;
	}
	if (opts.help) {
		print_bench_usage();
		return 0;
	}

	/* Pre-validate --baseline before loading any model weights. */
	std::vector<BaselineEntry> baseline;
	if (!opts.baseline_path.empty()) {
		std::ifstream bfs(opts.baseline_path);
		if (!bfs.is_open()) {
			std::fprintf(stderr, "cinder bench: cannot read baseline file '%s'\n",
			             opts.baseline_path.c_str());
			return 2;
		}
		std::ostringstream bss;
		bss << bfs.rdbuf();
		std::string berr;
		if (load_bench_baseline_json(bss.str(), baseline, &berr) != 0) {
			std::fprintf(stderr, "cinder bench: %s\n", berr.c_str());
			return 2;
		}
	}

	BenchReport report;
	report.timestamp_utc = format_utc_now();
	report.cinder_version = read_cinder_version(paths);
	const bool local_target = opts.url.empty() || is_local_http_url(opts.url);
	if (local_target)
		report.host = probe_host_info();
	report.model.id = opts.model;
	std::string resolved_model_path;
	std::unique_ptr<cinder::Tokenizer> local_tok;

	if (opts.url.empty()) {
		bool pull_attempted = false;
		std::string rerr;
		resolved_model_path =
			resolve_or_pull_model_arg(paths, opts.model, default_models_dir(),
		                                  !opts.no_pull, &pull_attempted, &rerr);
		if (resolved_model_path.empty()) {
			if (pull_attempted && !rerr.empty()) {
				std::fprintf(stderr, "cinder bench: %s\n", rerr.c_str());
			} else {
				std::fprintf(stderr, "cinder bench: model not found: %s\n",
				             opts.model.c_str());
			}
			return 1;
		}
		report.model.path = resolved_model_path;

		/* Metadata-only store probe for architecture, size, and exact-token prompt calibration. */
		std::unique_ptr<cinder::ModelStore> store;
		std::string serr;
		if (cinder::open_model_store(resolved_model_path, store, &serr,
		                             cinder::ModelStoreOpenMode::Metadata) == 0 &&
		    store) {
			report.model.file_size_bytes = store->file_size();
			cinder::ModelConfig cfg;
			if (store->parse_model_config(cfg) == 0 && !cfg.arch_name.empty())
				report.model.arch = cfg.arch_name;
			auto tok = std::make_unique<cinder::Tokenizer>();
			if (tok->load_from_store(*store) == 0)
				local_tok = std::move(tok);
		}
	}

	BenchSignalGuard sig_guard;
	KeepAwakeGuard keep_awake;
	if (opts.keep_awake) {
		std::string kerr;
		if (!keep_awake.acquire("cinder bench sweep", &kerr) && !opts.quiet) {
			std::fprintf(stderr,
			             "[cinder bench] warning: keep-awake unavailable (%s)\n",
			             kerr.c_str());
		}
	}

	std::unique_ptr<BenchDriver> driver =
		(opts.driver == BenchDriverKind::Infer)
			? create_infer_bench_driver(paths, opts, resolved_model_path,
	                                            &g_bench_cancel)
			: create_serve_bench_driver(paths, opts, resolved_model_path,
	                                            &g_bench_cancel);

	auto progress = [&](std::string_view msg) {
		const bool is_err = msg.rfind("ERROR ", 0u) == 0u;
		if (!opts.quiet || is_err)
			std::fprintf(stderr, "[cinder bench] %.*s\n", static_cast<int>(msg.size()),
			             msg.data());
	};

	int rc = 1;
	try {
		rc = run_benchmark_suite(opts, *driver, local_tok.get(), &g_bench_cancel, progress,
		                         report);
	} catch (const std::exception &e) {
		driver->finish_cell();
		std::fprintf(stderr, "cinder bench: unexpected error: %s\n", e.what());
		return 1;
	}
	if (!opts.baseline_path.empty())
		apply_bench_baseline(report, baseline);

	std::string formatted;
	switch (opts.format) {
	case BenchOutputFormat::Markdown:
		formatted = format_bench_markdown(report);
		break;
	case BenchOutputFormat::Json:
		formatted = format_bench_json(report);
		break;
	case BenchOutputFormat::Csv:
		formatted = format_bench_csv(report);
		break;
	}

	if (!report.results.empty()) {
		std::fwrite(formatted.data(), 1u, formatted.size(), stdout);
		std::fflush(stdout);
	}
	if (rc == 130)
		std::fprintf(stderr, "[cinder bench] cancelled\n");
	if (!opts.output_path.empty() && rc != 130) {
		std::ofstream ofs(opts.output_path, std::ios::out | std::ios::trunc);
		if (!ofs.is_open() || !(ofs << formatted) || !ofs.flush()) {
			std::fprintf(stderr, "cinder bench: failed to write report to '%s'\n",
			             opts.output_path.c_str());
			return 1;
		}
	}

	return rc;
}

} /* namespace cinder::cli */
