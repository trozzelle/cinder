/*
 * Cinder Stage 2b.3a: engine/serve_main.cpp
 *
 * OpenAI-compatible HTTP/SSE server binary (`cinder-serve`) with clean
 * SIGINT/SIGTERM self-pipe shutdown for llama-swap and launchd.
 */
#include "cli_options.h"
#include "log.h"
#include "server.h"
#include "model_fit.h"
#include "model_session_bootstrap.h"
#include "backend.h"
#include "tool_call.h"

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <unistd.h>

namespace {

using namespace cinder;

int g_sig_pipe[2] = {-1, -1};

void on_signal(int /*sig*/)
{
	if (g_sig_pipe[1] >= 0) {
		char b = 1;
		ssize_t ignored = ::write(g_sig_pipe[1], &b, 1);
		(void)ignored;
	}
}

bool signal_received()
{
	if (g_sig_pipe[0] < 0)
		return false;
	struct pollfd pfd{};
	pfd.fd     = g_sig_pipe[0];
	pfd.events = POLLIN;
	return ::poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN) != 0;
}

void print_usage(const char *prog)
{
	std::fprintf(
		stderr,
		"Usage: %s --model <path> [options]\n\n"
		"Server Options:\n"
		"  --host <addr>               Listen address (default: 127.0.0.1), or "
		"unix:/path/to/cinder.sock\n"
		"                              for an owner-only (0600) Unix domain socket "
		"(--port is ignored)\n"
		"  --port <port>               Listen port (default: 18080)\n"
		"  --model-alias <name>        Model ID advertised in /v1/models and /v1/status\n"
		"                              (default: model filename; HF cache snapshots use "
		"org/repo)\n"
		"  --scope-dir <path>          Cinder Scope store directory (default: "
		"$CINDER_SCOPE_DIR or ~/.cache/cinder/scope)\n"
		"  --cors-origin <origins>     Allowed CORS origin(s) for /v1/*: '*' or "
		"comma-separated http(s) origins\n"
		"                              (default: $CINDER_CORS_ORIGIN or loopback browser "
		"origins only)\n"
		"  --api-key <secret>          Require API key via Authorization: Bearer or "
		"X-Api-Key\n"
		"                              (prefer $CINDER_API_KEY env var so secrets stay out "
		"of ps)\n"
		"  --ui-dir <path>           Serve embedded Web UI assets from this directory\n"
		"                              (default: $CINDER_UI_DIR or share/cinder/ui)\n"
		"  --no-ui                   Disable the embedded Web UI (or $CINDER_NO_UI=1)\n"
		"  --idle-release <dur>        Release the model's memory after this much idle "
		"time: off | <seconds> | 90s | 10m | 1.5h\n"
		"                              (default: off). The next request reloads it; POST "
		"/v1/memory/release releases on demand\n"
		"  --keep-awake / --no-keep-awake  Hold (default) or skip a macOS power assertion "
		"that "
		"prevents idle system sleep while a request is active\n"
		"  --gpu-watchdog-sec <N>      Trip the hung-GPU watchdog when a dispatch is "
		"silent for N seconds: "
		"/health turns 503 'degraded' and inference is refused; 0 disables (default: 120)\n"
		"  --gpu-watchdog-exit         Exit with status 75 on a watchdog trip so a "
		"supervisor restarts "
		"the server\n"
		"  --no-gpu-watchdog-exit      Stay up in the degraded state on a trip (default)\n"
		"  --port-file <path>          Write the bound listen port to this file once "
		"listening (removed on exit)\n"
		"  --slot-save-path <dir>      Directory (0700) enabling POST "
		"/slots/{id}?action=save|restore\n"
		"  --responses-store-max <N>   Max in-memory /v1/responses entries; 0 disables "
		"(default: 1000)\n"
		"  --responses-store-mb <MiB>  Max in-memory /v1/responses memory cap in MiB "
		"(default: 64)\n"
		"  --responses-store-ttl <dur> In-memory /v1/responses TTL: off | <s> | 10m | 24h "
		"(default: 24h)\n"
		"  --max-queue <N>             Max queued HTTP requests before 503 (default: 16)\n"
		"  --max-batch-size <N>        Concurrent batch slots 1..16 (default: 4)\n"
		"  --reasoning-format <fmt>    auto | deepseek | none (default: auto)\n"
		"  --default-enable-thinking <bool>  true | false (default: true)\n"
		"  --tool-call-parser <fmt>    auto | none | hermes | qwen_xml | llama3 | inkling2 "
		"|\n"
		"                              glm_xml | kimi_k2 | mistral | deepseek | gemma | "
		"minimax (default: auto)\n"
		"  --thinking-token-budget <N> Default max tokens inside <think>...</think> (-1 = "
		"unlimited, default: -1)\n"
		"  --strict-thinking           Forbid unsolicited <think> blocks when thinking is "
		"disabled\n"
		"  --log-level <lvl>           Log level: error|warn|info|debug (default: info)\n"
		"  --log-format <fmt>          Log format: text|json (default: text)\n"
		"  --log-file <path>           Optional rotating log file path (0600)\n"
		"  --log-max-mb <MB>           Max size per log file before rotation in MiB "
		"(1..1024, default: 50)\n"
		"  --log-backups <N>           Max rotated log backup files to retain "
		"(0..20, default: 3)\n"
		"  --os-log / --no-os-log      Emit or disable macOS unified log "
		"(dev.cinder.engine)\n"
		"  --log-prompts               Record full prompt inputs in logs "
		"(emits startup warning)\n"
		"  --full-logging              Enable debug level + untruncated input/output "
		"payload logging\n"
		"  --estimate-only             Print preflight memory/placement plan and exit (0 "
		"fits, 3 no fit)\n"
		"  --json                      Format --estimate-only output as JSON\n"
		"  --help / -h                 Show this help\n\n%s",
		prog ? prog : "cinder-serve",
		format_engine_options_usage(EngineUsageTarget::Serve).c_str());
}

} /* namespace */

int main(int argc, char **argv)
{
	ServerOptions sopts;
	sopts.engine.context_len    = 4096u;
	sopts.engine.max_tokens     = 512u;
	sopts.engine.max_batch_size = 0u; /* 0 = auto default (4) */
	cli::apply_engine_env_defaults(sopts.engine);
	if (const char *env_cors = std::getenv("CINDER_CORS_ORIGIN"); env_cors && env_cors[0] != '\0')
		sopts.cors_origin = env_cors;
	if (const char *env_key = std::getenv("CINDER_API_KEY"); env_key && env_key[0] != '\0')
		sopts.api_key = env_key;
	if (const char *env_ui = std::getenv("CINDER_UI_DIR"); env_ui && env_ui[0] != '\0')
		sopts.ui_dir = env_ui;
	if (const char *env_noui = std::getenv("CINDER_NO_UI");
	    env_noui && (std::strcmp(env_noui, "1") == 0 || std::strcmp(env_noui, "true") == 0 ||
	                 std::strcmp(env_noui, "yes") == 0)) {
		sopts.no_ui = true;
	}
	cli::EngineCliState cli_state;
	log::LogConfigOverrides log_ov;
	bool estimate_only = false;
	bool json_output   = false;

	auto req_arg = [&](int &i, const char *flag) -> const char * {
		if (i + 1 >= argc) {
			std::fprintf(stderr, "Error: %s requires an argument\n", flag);
			return nullptr;
		}
		return argv[++i];
	};

	for (int i = 1; i < argc; i++) {
		std::string a(argv[i]);
		if (a == "--help" || a == "-h") {
			print_usage(argv[0]);
			return 0;
		}
		int shared = cli::try_parse_engine_flag(argc, argv, i, sopts.engine, cli_state);
		if (shared < 0)
			return 2;
		if (shared > 0)
			continue;

		if (a == "--host") {
			const char *v = req_arg(i, "--host");
			if (!v) return 2;
			sopts.host = v;
		} else if (a == "--port") {
			uint32_t p = 0u;
			const char *v = req_arg(i, "--port");
			if (!v || !cli::parse_u32(v, p) || p > 65535u) {
				std::fprintf(stderr, "Error: invalid --port\n");
				return 2;
			}
			sopts.port = static_cast<uint16_t>(p);
		} else if (a == "--model-alias") {
			const char *v = req_arg(i, "--model-alias");
			if (!v) return 2;
			sopts.model_alias = v;
		} else if (a == "--scope-dir") {
			const char *v = req_arg(i, "--scope-dir");
			if (!v) return 2;
			sopts.scope_dir = v;
		} else if (a == "--cors-origin") {
			const char *v = req_arg(i, "--cors-origin");
			if (!v) return 2;
			sopts.cors_origin = v;
		} else if (a == "--api-key") {
			const char *v = req_arg(i, "--api-key");
			if (!v) return 2;
			if (v[0] == '\0') {
				std::fprintf(stderr, "Error: --api-key must not be empty\n");
				return 2;
			}
			sopts.api_key = v;
		} else if (a == "--ui-dir") {
			const char *v = req_arg(i, "--ui-dir");
			if (!v)
				return 2;
			if (v[0] == '\0') {
				std::fprintf(stderr, "Error: --ui-dir must not be empty\n");
				return 2;
			}
			sopts.ui_dir = v;
		} else if (a == "--no-ui") {
			sopts.no_ui = true;
		} else if (a == "--max-queue") {
			const char *v = req_arg(i, "--max-queue");
			if (!v || !cli::parse_u32(v, sopts.max_queue) || sopts.max_queue == 0u) {
				std::fprintf(stderr, "Error: invalid --max-queue\n");
				return 2;
			}
		} else if (a == "--idle-release") {
			const char *v = req_arg(i, "--idle-release");
			if (!v) return 2;
			if (!parse_idle_release_duration(v, sopts.idle_release_sec)) {
				std::fprintf(stderr,
					     "Error: invalid --idle-release '%s' (expected off, seconds, or a number with an s, m or h suffix)\n",
					     v);
				return 2;
			}
		} else if (a == "--gpu-watchdog-sec") {
			const char *v = req_arg(i, "--gpu-watchdog-sec");
			if (!v || !cli::parse_u32(v, sopts.gpu_watchdog_sec)) {
				std::fprintf(stderr, "Error: invalid --gpu-watchdog-sec (expected "
				                     "whole seconds; 0 disables)\n");
				return 2;
			}
		} else if (a == "--gpu-watchdog-exit") {
			sopts.gpu_watchdog_exit = true;
		} else if (a == "--no-gpu-watchdog-exit") {
			sopts.gpu_watchdog_exit = false;
		} else if (a == "--port-file") {
			const char *v = req_arg(i, "--port-file");
			if (!v) return 2;
			if (v[0] == '\0') {
				std::fprintf(stderr, "Error: --port-file must not be empty\n");
				return 2;
			}
			sopts.port_file = v;
		} else if (a == "--slot-save-path") {
			const char *v = req_arg(i, "--slot-save-path");
			if (!v) return 2;
			if (v[0] == '\0') {
				std::fprintf(stderr, "Error: --slot-save-path must not be empty\n");
				return 2;
			}
			sopts.slot_save_path = v;
		} else if (a == "--responses-store-max") {
			uint32_t m = 0u;
			const char *v = req_arg(i, "--responses-store-max");
			if (!v || !cli::parse_u32(v, m)) {
				std::fprintf(stderr, "Error: invalid --responses-store-max\n");
				return 2;
			}
			sopts.responses_store_max = m;
		} else if (a == "--responses-store-mb") {
			uint32_t mb = 0u;
			const char *v = req_arg(i, "--responses-store-mb");
			if (!v || !cli::parse_u32(v, mb)) {
				std::fprintf(stderr, "Error: invalid --responses-store-mb\n");
				return 2;
			}
			sopts.responses_store_mb = mb;
		} else if (a == "--responses-store-ttl") {
			const char *v = req_arg(i, "--responses-store-ttl");
			if (!v) return 2;
			if (!parse_idle_release_duration(v, sopts.responses_store_ttl_sec)) {
				std::fprintf(stderr,
					     "Error: invalid --responses-store-ttl '%s' (expected off, seconds, or a number with an s, m or h suffix)\n",
					     v);
				return 2;
			}
		} else if (a == "--max-batch-size") {
			const char *v = req_arg(i, "--max-batch-size");
			if (!v || !cli::parse_u32(v, sopts.engine.max_batch_size) ||
			    sopts.engine.max_batch_size == 0u || sopts.engine.max_batch_size > kMaxBatchSlots) {
				std::fprintf(stderr, "Error: --max-batch-size must be in 1..%u\n", kMaxBatchSlots);
				return 2;
			}
		} else if (a == "--reasoning-format") {
			const char *v = req_arg(i, "--reasoning-format");
			if (!v) return 2;
			std::string s(v);
			if (s == "auto")          sopts.reasoning_format = ReasoningFormat::Auto;
			else if (s == "deepseek") sopts.reasoning_format = ReasoningFormat::DeepSeek;
			else if (s == "none")     sopts.reasoning_format = ReasoningFormat::None;
			else { std::fprintf(stderr, "Error: invalid --reasoning-format\n"); return 2; }
		} else if (a == "--default-enable-thinking") {
			const char *v = req_arg(i, "--default-enable-thinking");
			if (!v) return 2;
			if (std::strcmp(v, "true") == 0 || std::strcmp(v, "1") == 0) {
				sopts.default_enable_thinking = true;
			} else if (std::strcmp(v, "false") == 0 || std::strcmp(v, "0") == 0) {
				sopts.default_enable_thinking = false;
			} else {
				std::fprintf(stderr, "Error: invalid --default-enable-thinking\n");
				return 2;
			}
		} else if (a == "--thinking-token-budget") {
			const char *v = req_arg(i, "--thinking-token-budget");
			int32_t budget = -1;
			if (!v || !cli::parse_i32(v, budget) || budget < -1) {
				std::fprintf(
					stderr,
					"Error: invalid --thinking-token-budget (must be >= -1)\n");
				return 2;
			}
			sopts.thinking_token_budget = budget;
		} else if (a == "--keep-awake") {
			sopts.keep_awake = true;
		} else if (a == "--no-keep-awake") {
			sopts.keep_awake = false;
		} else if (a == "--strict-thinking") {
			sopts.strict_thinking = true;
		} else if (a == "--tool-call-parser") {
			const char *v = req_arg(i, "--tool-call-parser");
			if (!v) return 2;
			ToolCallFormat parsed = ToolCallFormat::None;
			if (!parse_tool_call_format_name(v, parsed)) {
				std::fprintf(stderr, "Error: invalid --tool-call-parser '%s'\n", v);
				return 2;
			}
			sopts.tool_call_parser = v;
		} else if (a == "--log-level") {
			const char *v = req_arg(i, "--log-level");
			log::LogLevel lvl = log::LogLevel::Info;
			if (!v || !log::parse_log_level(v, lvl)) {
				std::fprintf(stderr, "Error: invalid --log-level (expected "
				                     "error|warn|info|debug)\n");
				return 2;
			}
			log_ov.level = lvl;
		} else if (a == "--log-format") {
			const char *v = req_arg(i, "--log-format");
			log::LogFormat fmt = log::LogFormat::Text;
			if (!v || !log::parse_log_format(v, fmt)) {
				std::fprintf(stderr,
				             "Error: invalid --log-format (expected text|json)\n");
				return 2;
			}
			log_ov.format = fmt;
		} else if (a == "--log-file") {
			const char *v = req_arg(i, "--log-file");
			if (!v || v[0] == '\0') {
				std::fprintf(stderr, "Error: --log-file must not be empty\n");
				return 2;
			}
			log_ov.file_path = v;
		} else if (a == "--log-max-mb") {
			uint32_t mb = 0u;
			const char *v = req_arg(i, "--log-max-mb");
			if (!v || !cli::parse_u32(v, mb) || mb < 1u || mb > 1024u) {
				std::fprintf(stderr, "Error: --log-max-mb must be in 1..1024\n");
				return 2;
			}
			log_ov.max_file_mb = mb;
		} else if (a == "--log-backups") {
			uint32_t nb = 0u;
			const char *v = req_arg(i, "--log-backups");
			if (!v || !cli::parse_u32(v, nb) || nb > 20u) {
				std::fprintf(stderr, "Error: --log-backups must be in 0..20\n");
				return 2;
			}
			log_ov.max_backups = nb;
		} else if (a == "--os-log") {
			log_ov.os_log = true;
		} else if (a == "--no-os-log") {
			log_ov.os_log = false;
		} else if (a == "--log-prompts") {
			log_ov.log_prompts = true;
		} else if (a == "--full-logging") {
			log_ov.full_logging = true;
		} else if (a == "--estimate-only") {
			estimate_only = true;
		} else if (a == "--json") {
			json_output = true;
		} else {
			std::fprintf(stderr, "Error: unknown argument '%s'\n", a.c_str());
			return 2;
		}
	}

	cli::finalize_engine_options(sopts.engine, cli_state);

	if (json_output && !estimate_only) {
		std::fprintf(stderr, "Error: --json is only supported with --estimate-only\n");
		return 2;
	}
	if (sopts.engine.model_path.empty()) {
		std::fprintf(stderr, "Error: --model is required\n");
		print_usage(argv[0]);
		return 2;
	}
	if (!sopts.port_file.empty() && sopts.host.rfind("unix:", 0) == 0) {
		std::fprintf(stderr, "Error: --port-file cannot be combined with a unix: --host\n");
		return 2;
	}
	if (cli_state.prefix_cache_dir_set && sopts.engine.prefix_cache_disk_mb == 0u) {
		std::fprintf(stderr,
			     "[cinder-serve] warning: --prefix-cache-dir has no effect without --prefix-cache-disk-mb > 0\n");
	}
	if (sopts.engine.prefix_cache_disk_mb > 0u) {
		if (sopts.engine.prefix_cache_slots == 0u || sopts.engine.prefix_cache_mb == 0u) {
			std::fprintf(stderr, "[cinder-serve] warning: --prefix-cache-disk-mb has "
			                     "no effect when host-RAM prefix caching is disabled "
			                     "(--prefix-cache-slots 0 or --prefix-cache-mb 0)\n");
		}
	}
	if (sopts.engine.max_batch_size == 0u)
		sopts.engine.max_batch_size = 4u;
	if (estimate_only) {
		ProbedModelSession probed;
		HardwareProfile hw{};
		ModelFootprint fp{};
		FitPlan plan{};
		std::string ferr;
		int frc = probe_model_session(sopts.engine, probed, &ferr);
		if (frc == 0)
			frc = evaluate_model_fit_plan(sopts.engine, probed, hw, fp, plan, &ferr);
		if (frc != 0) {
			std::fprintf(stderr, "Error: %s\n",
			             ferr.empty() ? std::strerror(-frc) : ferr.c_str());
			return 1;
		}
		const std::string out = json_output
						? (format_fit_plan_json(fp, hw, plan) + "\n")
						: format_fit_plan_text(sopts.engine.model_path, fp, hw, plan);
		std::fwrite(out.data(), 1u, out.size(), stdout);
		return plan.fits ? 0 : 3;
	}

	{
		const char *xpc = std::getenv("XPC_SERVICE_NAME");
		const bool under_launchd =
			(::getppid() == 1) || (xpc && std::strncmp(xpc, "com.cinder.", 11) == 0);
		std::string lerr;
		if (log::init(log::resolve_log_config(log_ov, {}, under_launchd), &lerr) != 0) {
			std::fprintf(stderr, "Error initializing logger: %s\n", lerr.c_str());
			return 1;
		}
	}

	if (::pipe(g_sig_pipe) != 0) {
		std::fprintf(stderr, "Error: pipe() failed\n");
		return 1;
	}
	for (int i = 0; i < 2; i++) {
		int fl = fcntl(g_sig_pipe[i], F_GETFL, 0);
		if (fl >= 0)
			(void)fcntl(g_sig_pipe[i], F_SETFL, fl | O_NONBLOCK);
		(void)fcntl(g_sig_pipe[i], F_SETFD, FD_CLOEXEC);
	}
	std::signal(SIGPIPE, SIG_IGN);
	std::signal(SIGINT, on_signal);
	std::signal(SIGTERM, on_signal);

	CinderServer server;
	std::string err;
	int rc = server.start(sopts, &err);
	if (rc != 0) {
		std::fprintf(stderr, "Error starting cinder-serve: %s\n", err.c_str());
		::close(g_sig_pipe[0]);
		::close(g_sig_pipe[1]);
		return 1;
	}

	if (!server.bound_unix_path().empty()) {
		std::fprintf(stderr, "[cinder-serve] listening on unix:%s (loading %s...)\n",
		             server.bound_unix_path().c_str(), server.model_alias().c_str());
	} else {
		std::fprintf(stderr, "[cinder-serve] listening on http://%s:%u (loading %s...)\n",
		             sopts.host.c_str(), static_cast<unsigned>(server.bound_port()),
		             server.model_alias().c_str());
	}

	bool interrupted = false;
	for (;;) {
		if (signal_received()) {
			interrupted = true;
			break;
		}
		rc = server.wait_ready(50u, &err);
		if (rc == -ETIMEDOUT)
			continue;
		break;
	}

	if (interrupted) {
		std::fprintf(stderr, "[cinder-serve] signal received during startup, shutting down...\n");
		server.stop();
		::close(g_sig_pipe[0]);
		::close(g_sig_pipe[1]);
		return 0;
	}

	if (rc != 0) {
		std::fprintf(stderr, "[cinder-serve] model load failed: %s\n", err.c_str());
		server.stop();
		::close(g_sig_pipe[0]);
		::close(g_sig_pipe[1]);
		return 1;
	}
	std::fprintf(stderr, "[cinder-serve] ready: model=%s\n", server.model_alias().c_str());
	if (!sopts.engine.mmproj_path.empty() && sopts.engine.vision_gpu != VisionGpuChoice::Disabled)
		std::fprintf(
			stderr,
			"[cinder-serve] vision: mmproj=%s gpu=%s image-urls=%s max-pdf-pages=%u "
			"pdf-dpi=%u "
			"video-fps=%.1f max-video-frames=%u max-video-bytes=%zu cache=%zuMiB\n",
			sopts.engine.mmproj_path.c_str(), vision_gpu_name(sopts.engine.vision_gpu),
			sopts.engine.allow_image_urls ? "on" : "off", sopts.engine.max_pdf_pages,
			sopts.engine.pdf_dpi, sopts.engine.video_fps, sopts.engine.max_video_frames,
			sopts.engine.max_video_bytes, sopts.engine.vision_cache_mb);

	struct pollfd pfd{};
	pfd.fd     = g_sig_pipe[0];
	pfd.events = POLLIN;
	int exit_code = 0;
	for (;;) {
		int prc = ::poll(&pfd, 1, 1000);
		if (prc < 0 && errno == EINTR)
			continue;
		if (prc == 0) {
			/* Waking from an idle release can fail (the memory may have been taken meanwhile). A server stuck in
			 * that state would refuse every request: exit non-zero so the supervisor restarts it. */
			if (server.wait_ready(1u, &err) == -EIO) {
				std::fprintf(stderr, "[cinder-serve] exiting: the model could not be reloaded\n");
				exit_code = 1;
				break;
			}
			continue;
		}
		break;
	}

	std::fprintf(stderr, "[cinder-serve] shutting down...\n");
	server.stop();
	::close(g_sig_pipe[0]);
	::close(g_sig_pipe[1]);
	return exit_code;
}
