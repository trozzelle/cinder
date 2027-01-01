/*
 * Cinder CLI: src/cli/router/router_cli.cpp
 *
 * CLI argument parsing, signal handling, and `cinder serve --router` process entrypoint.
 */
#include "cli/cinder_router.h"
#include "cli/router/internal/router_internal.h"
#include "base/log.h"
#include "base/net_socket.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_models.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_router_config.h"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "core/engine_options.h"
#include "fit/model_fit.h"

namespace cinder::cli
{

namespace
{

std::string default_router_config_path()
{
	if (const char *env = std::getenv("CINDER_ROUTER_CONFIG"); env && env[0] != '\0')
		return std::string(env);
	if (const char *home = std::getenv("HOME"); home && home[0] != '\0') {
		std::string p = std::string(home) + "/.config/cinder/router.toml";
		struct stat st{};
		if (::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode))
			return p;
	}
	return {};
}

void print_router_usage()
{
	std::printf(
		"Usage: cinder serve --router [options]\n"
		"\n"
		"Device-aware multi-model HTTP/SSE router spawning isolated cinder-serve "
		"children.\n"
		"\n"
		"Options:\n"
		"  --router                     Enable multi-model router mode\n"
		"  --router-config PATH         TOML configuration file (default: "
		"$CINDER_ROUTER_CONFIG or ~/.config/cinder/router.toml)\n"
		"  --no-default-config          Ignore ~/.config/cinder/router.toml when "
		"--router-config is omitted\n"
		"  --host ADDR                  Bind address (default: 127.0.0.1)\n"
		"  --port PORT                  Listen port (default: 18080)\n"
		"  --auto-policy POLICY         Placement policy: hip-first | metal-first | "
		"unified-first | metal-only | prefill-first\n"
		"  --auto-disagg / --no-auto-disagg\n"
		"                               enable or disable calibration-gated auto "
		"PrefillDecode / PrefillAccel\n"
		"  --max-loaded N               Max concurrently loaded models (0 = unlimited, "
		"default: 4)\n"
		"  --idle-ttl DUR               Default per-model idle unload TTL (e.g. 10m, 300s, "
		"off; default: 10m)\n"
		"  --load-wait-timeout DUR      Max wait for cold load or busy capacity (default: "
		"60s)\n"
		"  --shutdown-timeout DUR       Drain timeout on SIGINT/SIGTERM (default: 10s)\n"
		"  --max-connections N          Max concurrent HTTP connections (default: 64)\n"
		"  --api-key KEY                Require Bearer/X-Api-Key auth on non-health routes "
		"(or $CINDER_API_KEY)\n"
		"  --cors-origin ORIGINS        Allowed CORS origins ('*' or comma-separated "
		"http(s)://host[:port])\n"
		"  --models-dir PATH            Model cache directory (default: $CINDER_MODELS_DIR "
		"or ~/.cache/cinder/models)\n"
		"  --no-discover-cache          Serve only explicit [[models]] entries from "
		"router.toml\n"
		"  --keep-awake, --no-keep-awake  Hold (default) or skip a macOS power assertion "
		"that "
		"prevents idle system sleep while a request is active\n"
		"  --auto-pull                  Allow uncached Hugging Face model references to be "
		"pulled on demand\n"
		"  --calibration PATH           Load host/model calibration profile and forward to "
		"children\n"
		"  --no-calibration             Disable calibration auto-loading for router and "
		"children\n"
		"  --socket PATH                macrdnad Unix socket for telemetry (default: "
		"$MACRDNA_SOCKET)\n"
		"  --log-level LVL              Log level: error|warn|info|debug (default: info)\n"
		"  --log-format FMT             Log format: text|json (default: text)\n"
		"  --log-file PATH              Optional rotating log file path (0600)\n"
		"  --log-max-mb N               Max size per log file in MiB (1..1024, default: "
		"50)\n"
		"  --log-backups N              Max rotated log backups (0..20, default: 3)\n"
		"  --os-log / --no-os-log       Emit or disable macOS unified log "
		"(dev.cinder.engine)\n"
		"  --log-prompts                Record full prompt inputs in logs (emits warning)\n"
		"  --full-logging               Enable debug level + untruncated payload logging\n"
		"  --ui-dir PATH                Embedded Web UI static asset directory (default: "
		"$CINDER_UI_DIR or share/cinder/ui)\n"
		"  --no-ui                      Disable the embedded Web UI (or $CINDER_NO_UI=1)\n"
		"  -h, --help                   Show this help text\n");
}

int g_router_sig_pipe[2] = {-1, -1};

void on_router_signal(int sig)
{
	if (g_router_sig_pipe[1] >= 0) {
		unsigned char b = (sig == SIGHUP) ? 'H' : 'Q';
		(void)::write(g_router_sig_pipe[1], &b, 1u);
	}
}

} /* namespace */

void apply_cli_overrides_to_config(RouterConfig &cfg, const RouterCliOverrides &ov)
{
	if (ov.host.has_value())
		cfg.host = *ov.host;
	if (ov.port.has_value())
		cfg.port = *ov.port;
	if (ov.auto_policy.has_value())
		cfg.auto_policy = *ov.auto_policy;
	if (ov.auto_disagg.has_value())
		cfg.auto_disagg = *ov.auto_disagg;
	if (ov.max_loaded.has_value())
		cfg.max_loaded = *ov.max_loaded;
	if (ov.idle_ttl_sec.has_value())
		cfg.idle_ttl_sec = *ov.idle_ttl_sec;
	if (ov.load_wait_timeout_sec.has_value())
		cfg.load_wait_timeout_sec = *ov.load_wait_timeout_sec;
	if (ov.shutdown_timeout_sec.has_value())
		cfg.shutdown_timeout_sec = *ov.shutdown_timeout_sec;
	if (ov.no_discover_cache) {
		cfg.discover_cache = false;
		cfg.models.erase(
			std::remove_if(cfg.models.begin(), cfg.models.end(),
		                       [](const RouterModelConfig &m) { return m.discovered; }),
			cfg.models.end());
	}
	if (ov.keep_awake.has_value())
		cfg.keep_awake = *ov.keep_awake;
	if (ov.log.level.has_value())
		cfg.log.level = ov.log.level;
	if (ov.log.format.has_value())
		cfg.log.format = ov.log.format;
	if (ov.log.file_path.has_value())
		cfg.log.file_path = ov.log.file_path;
	if (ov.log.max_file_mb.has_value())
		cfg.log.max_file_mb = ov.log.max_file_mb;
	if (ov.log.max_backups.has_value())
		cfg.log.max_backups = ov.log.max_backups;
	if (ov.log.os_log.has_value())
		cfg.log.os_log = ov.log.os_log;
	if (ov.log.log_prompts.has_value())
		cfg.log.log_prompts = ov.log.log_prompts;
	if (ov.log.full_logging.has_value())
		cfg.log.full_logging = ov.log.full_logging;
	if (ov.no_calibration) {
		cfg.no_calibration = true;
		cfg.calibration_path.clear();
	} else if (ov.calibration_path.has_value()) {
		cfg.no_calibration = false;
		cfg.calibration_path = *ov.calibration_path;
	} else {
		if (const char *env_nc = std::getenv("CINDER_NO_CALIBRATION");
		    env_nc && (std::strcmp(env_nc, "1") == 0 || std::strcmp(env_nc, "true") == 0)) {
			cfg.no_calibration = true;
		} else if (const char *env_cp = std::getenv("CINDER_CALIBRATION_PATH");
		           env_cp && env_cp[0] != '\0') {
			cfg.calibration_path = env_cp;
		}
	}
	if (ov.ui_dir.has_value())
		cfg.ui_dir = *ov.ui_dir;
	if (ov.no_ui.has_value())
		cfg.no_ui = *ov.no_ui;
}

int parse_router_cli_args(const std::vector<std::string> &args, RouterCliOverrides &out,
                          std::string &err)
{
	err.clear();
	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		bool from_eq = false;
		auto split_eq = [&](std::string_view prefix, std::string &val) -> bool {
			if (a.size() > prefix.size() && a.compare(0u, prefix.size(), prefix) == 0 &&
			    a[prefix.size()] == '=') {
				val = a.substr(prefix.size() + 1u);
				from_eq = true;
				return true;
			}
			return false;
		};
		auto need_val = [&](const char *flag, std::string &dst) -> bool {
			if (from_eq) {
				if (dst.empty()) {
					err = std::string(flag) + " requires a non-empty value";
					return false;
				}
				return true;
			}
			if (i + 1u >= args.size()) {
				err = std::string(flag) + " requires a value";
				return false;
			}
			dst = args[++i];
			return true;
		};

		std::string v;
		if (a == "-h" || a == "--help") {
			out.show_help = true;
			return 0;
		} else if (a == "--router") {
			/* accepted marker flag */
		} else if (a == "--no-default-config") {
			out.no_default_config = true;
		} else if (a == "--no-discover-cache") {
			out.no_discover_cache = true;
		} else if (a == "--keep-awake") {
			out.keep_awake = true;
		} else if (a == "--no-keep-awake") {
			out.keep_awake = false;
		} else if (a == "--auto-pull") {
			out.allow_auto_pull = true;
		} else if (a == "--no-pull") {
			out.allow_auto_pull = false;
		} else if (a == "--router-config" || split_eq("--router-config", v)) {
			if (!need_val("--router-config", v))
				return -EINVAL;
			out.config_path = v;
		} else if (a == "--host" || split_eq("--host", v)) {
			if (!need_val("--host", v))
				return -EINVAL;
			out.host = v;
		} else if (a == "--port" || split_eq("--port", v)) {
			if (!need_val("--port", v))
				return -EINVAL;
			uint32_t port = 0u;
			if (!router_internal::parse_u32_range(v, 0u, 65535u, port)) {
				err = "invalid --port value: " + v;
				return -EINVAL;
			}
			out.port = static_cast<uint16_t>(port);
		} else if (a == "--auto-policy" || split_eq("--auto-policy", v)) {
			if (!need_val("--auto-policy", v))
				return -EINVAL;
			AutoPolicy p = AutoPolicy::HipFirst;
			if (!parse_auto_policy(v, p)) {
				err = "invalid --auto-policy value '" + v +
				      "' (expected hip-first, metal-first, unified-first, "
				      "metal-only, or prefill-first)";
				return -EINVAL;
			}
			out.auto_policy = p;
		} else if (a == "--auto-disagg") {
			out.auto_disagg = true;
		} else if (a == "--no-auto-disagg") {
			out.auto_disagg = false;
		} else if (a == "--max-loaded" || split_eq("--max-loaded", v)) {
			if (!need_val("--max-loaded", v))
				return -EINVAL;
			uint32_t n = 0u;
			if (!router_internal::parse_u32_range(v, 1u, 1024u, n)) {
				err = "invalid --max-loaded value: " + v;
				return -EINVAL;
			}
			out.max_loaded = n;
		} else if (a == "--idle-ttl" || split_eq("--idle-ttl", v)) {
			if (!need_val("--idle-ttl", v))
				return -EINVAL;
			uint32_t sec = 0u;
			if (!parse_duration_sec(v, sec)) {
				err = "invalid --idle-ttl duration: " + v;
				return -EINVAL;
			}
			out.idle_ttl_sec = sec;
		} else if (a == "--load-wait-timeout" || split_eq("--load-wait-timeout", v)) {
			if (!need_val("--load-wait-timeout", v))
				return -EINVAL;
			uint32_t sec = 0u;
			if (!parse_duration_sec(v, sec) || sec == 0u) {
				err = "invalid --load-wait-timeout duration: " + v;
				return -EINVAL;
			}
			out.load_wait_timeout_sec = sec;
		} else if (a == "--shutdown-timeout" || split_eq("--shutdown-timeout", v)) {
			if (!need_val("--shutdown-timeout", v))
				return -EINVAL;
			uint32_t sec = 0u;
			if (!parse_duration_sec(v, sec)) {
				err = "invalid --shutdown-timeout duration: " + v;
				return -EINVAL;
			}
			out.shutdown_timeout_sec = sec;
		} else if (a == "--max-connections" || split_eq("--max-connections", v)) {
			if (!need_val("--max-connections", v))
				return -EINVAL;
			uint32_t n = 0u;
			if (!router_internal::parse_u32_range(v, 1u, 4096u, n)) {
				err = "invalid --max-connections value: " + v;
				return -EINVAL;
			}
			out.max_connections = n;
		} else if (a == "--api-key" || split_eq("--api-key", v)) {
			if (!need_val("--api-key", v))
				return -EINVAL;
			out.api_key = v;
		} else if (a == "--cors-origin" || split_eq("--cors-origin", v)) {
			if (!need_val("--cors-origin", v))
				return -EINVAL;
			out.cors_origin = v;
		} else if (a == "--models-dir" || split_eq("--models-dir", v)) {
			if (!need_val("--models-dir", v))
				return -EINVAL;
			out.models_dir = v;
		} else if (a == "--calibration" || split_eq("--calibration", v)) {
			if (!need_val("--calibration", v))
				return -EINVAL;
			if (v.empty()) {
				err = "--calibration requires a non-empty value";
				return -EINVAL;
			}
			out.calibration_path = v;
			out.no_calibration = false;
		} else if (a == "--no-calibration") {
			out.no_calibration = true;
			out.calibration_path.reset();
		} else if (a == "--socket" || split_eq("--socket", v)) {
			if (!need_val("--socket", v))
				return -EINVAL;
			out.socket_path = v;
		} else if (a == "--log-level" || split_eq("--log-level", v)) {
			if (!need_val("--log-level", v))
				return -EINVAL;
			log::LogLevel lvl = log::LogLevel::Info;
			if (!log::parse_log_level(v, lvl)) {
				err = "invalid --log-level '" + v +
				      "' (expected error|warn|info|debug)";
				return -EINVAL;
			}
			out.log.level = lvl;
		} else if (a == "--log-format" || split_eq("--log-format", v)) {
			if (!need_val("--log-format", v))
				return -EINVAL;
			log::LogFormat fmt = log::LogFormat::Text;
			if (!log::parse_log_format(v, fmt)) {
				err = "invalid --log-format '" + v + "' (expected text|json)";
				return -EINVAL;
			}
			out.log.format = fmt;
		} else if (a == "--log-file" || split_eq("--log-file", v)) {
			if (!need_val("--log-file", v))
				return -EINVAL;
			if (v.empty()) {
				err = "--log-file must not be empty";
				return -EINVAL;
			}
			out.log.file_path = v;
		} else if (a == "--log-max-mb" || split_eq("--log-max-mb", v)) {
			if (!need_val("--log-max-mb", v))
				return -EINVAL;
			uint32_t mb = 0u;
			if (!router_internal::parse_u32_range(v, 1u, 1024u, mb)) {
				err = "invalid --log-max-mb '" + v + "' (expected 1..1024)";
				return -EINVAL;
			}
			out.log.max_file_mb = mb;
		} else if (a == "--log-backups" || split_eq("--log-backups", v)) {
			if (!need_val("--log-backups", v))
				return -EINVAL;
			uint32_t nb = 0u;
			if (!router_internal::parse_u32_range(v, 0u, 20u, nb)) {
				err = "invalid --log-backups '" + v + "' (expected 0..20)";
				return -EINVAL;
			}
			out.log.max_backups = nb;
		} else if (a == "--os-log") {
			out.log.os_log = true;
		} else if (a == "--no-os-log") {
			out.log.os_log = false;
		} else if (a == "--log-prompts") {
			out.log.log_prompts = true;
		} else if (a == "--full-logging") {
			out.log.full_logging = true;
		} else if (a == "--ui-dir" || split_eq("--ui-dir", v)) {
			if (!need_val("--ui-dir", v))
				return -EINVAL;
			if (v.empty()) {
				err = "--ui-dir requires a non-empty value";
				return -EINVAL;
			}
			out.ui_dir = v;
		} else if (a == "--no-ui") {
			out.no_ui = true;
		} else {
			err = "unknown router option: " + a;
			return -EINVAL;
		}
	}
	return 0;
}

int cmd_serve_router(const InstallPaths &paths, const std::vector<std::string> &args)
{
	RouterCliOverrides ov;
	std::string err;
	if (parse_router_cli_args(args, ov, err) != 0) {
		std::fprintf(stderr, "cinder serve --router: %s\n", err.c_str());
		return 2;
	}
	if (ov.show_help) {
		print_router_usage();
		return 0;
	}

	std::string config_path = ov.config_path;
	if (config_path.empty() && !ov.no_default_config)
		config_path = default_router_config_path();

	const std::string models_dir =
		ov.models_dir.has_value() ? *ov.models_dir : default_models_dir();

	RouterConfig cfg;
	if (int rc = load_router_config(config_path, models_dir, ov.allow_auto_pull, cfg, &err);
	    rc != 0) {
		std::fprintf(stderr, "cinder serve --router: %s\n", err.c_str());
		return 1;
	}

	apply_cli_overrides_to_config(cfg, ov);

	{
		const char *xpc = std::getenv("XPC_SERVICE_NAME");
		const bool under_launchd =
			(::getppid() == 1) || (xpc && std::strncmp(xpc, "com.cinder.", 11) == 0);
		std::string lerr;
		if (log::init(log::resolve_log_config(ov.log, cfg.log, under_launchd), &lerr) !=
		    0) {
			std::fprintf(stderr, "cinder serve --router: logger init failed: %s\n",
			             lerr.c_str());
			return 1;
		}
	}

	RouterServerOptions opts;
	opts.config = cfg;
	opts.logger_initialized = true;
	opts.cli_overrides = ov;
	opts.allow_auto_pull = ov.allow_auto_pull;
	opts.max_connections = ov.max_connections.value_or(64u);
	opts.socket_path = ov.socket_path.value_or(default_socket_path());
	if (ov.api_key.has_value()) {
		opts.api_key = *ov.api_key;
	} else if (const char *env = std::getenv("CINDER_API_KEY"); env && env[0] != '\0') {
		opts.api_key = env;
	}
	if (ov.cors_origin.has_value()) {
		opts.cors_origin = *ov.cors_origin;
	} else if (const char *env = std::getenv("CINDER_CORS_ORIGIN"); env && env[0] != '\0') {
		opts.cors_origin = env;
	}
	const bool listen_unix = cfg.host.rfind("unix:", 0) == 0;
	if (!listen_unix && !cfg.host.empty() && !cinder::is_loopback_host_address(cfg.host) &&
	    opts.api_key.empty()) {
		std::fprintf(
			stderr,
			"[cinder-router] WARNING: listening on non-loopback address '%s' without "
			"--api-key / $CINDER_API_KEY; router endpoints are unauthenticated\n",
			cfg.host.c_str());
	}
	if (::pipe(g_router_sig_pipe) != 0) {
		std::fprintf(stderr, "cinder serve --router: pipe() failed: %s\n",
		             std::strerror(errno));
		return 1;
	}
	router_internal::set_nonblock(g_router_sig_pipe[0]);
	router_internal::set_nonblock(g_router_sig_pipe[1]);
	router_internal::set_cloexec(g_router_sig_pipe[0]);
	router_internal::set_cloexec(g_router_sig_pipe[1]);

	std::signal(SIGPIPE, SIG_IGN);
	std::signal(SIGINT, on_router_signal);
	std::signal(SIGTERM, on_router_signal);
	std::signal(SIGHUP, on_router_signal);

	CinderRouterServer server(paths, opts);
	if (int rc = server.start(&err); rc != 0) {
		std::fprintf(stderr, "cinder serve --router: %s\n", err.c_str());
		::close(g_router_sig_pipe[0]);
		::close(g_router_sig_pipe[1]);
		g_router_sig_pipe[0] = g_router_sig_pipe[1] = -1;
		return 1;
	}

	const PoolStatusSnapshot snap = server.pool_snapshot();
	const std::string listen_addr =
		server.bound_unix_path().empty()
			? "http://" + cfg.host + ":" + std::to_string(server.bound_port())
			: "unix:" + server.bound_unix_path();
	std::fprintf(stderr,
	             "[cinder-router] listening on %s (policy=%s, max_loaded=%u, models=%zu, "
	             "metal_budget=%.1f GiB, hip=%s)\n",
	             listen_addr.c_str(), auto_policy_name(cfg.auto_policy),
	             static_cast<unsigned>(cfg.max_loaded), cfg.models.size(),
	             static_cast<double>(snap.metal_budget_bytes) / (1024.0 * 1024.0 * 1024.0),
	             snap.hardware.hip_available ? "online" : "offline");
	if (!cfg.config_path.empty()) {
		std::fprintf(stderr, "[cinder-router] config: %s (send SIGHUP to reload)\n",
		             cfg.config_path.c_str());
	}

	bool running = true;
	while (running) {
		pollfd pfd{g_router_sig_pipe[0], POLLIN, 0};
		int pr = ::poll(&pfd, 1, 1000);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (pr == 0)
			continue;
		unsigned char sig_b = 0;
		while (::read(g_router_sig_pipe[0], &sig_b, 1u) == 1) {
			if (sig_b == 'H') {
				std::string rerr;
				if (server.reload_config(&rerr) == 0) {
					std::fprintf(
						stderr,
						"[cinder-router] reloaded config successfully\n");
				} else {
					std::fprintf(
						stderr,
						"[cinder-router] config reload rejected (keeping "
						"previous config): %s\n",
						rerr.c_str());
				}
			} else {
				running = false;
			}
		}
	}

	std::fprintf(stderr, "[cinder-router] shutting down...\n");
	server.stop();
	::close(g_router_sig_pipe[0]);
	::close(g_router_sig_pipe[1]);
	g_router_sig_pipe[0] = g_router_sig_pipe[1] = -1;
	return 0;
}

} /* namespace cinder::cli */
