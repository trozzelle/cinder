/*
 * Cinder CLI: src/cli/cinder_service.h
 *
 * Native macOS launchd LaunchAgent manager (~/Library/LaunchAgents,
 * ~/Library/Logs/Cinder) for cinderd, optional model servers
 * (cinder-serve / loom-serve), and optional dock-agent.
 */
#ifndef CINDER_CLI_SERVICE_H
#define CINDER_CLI_SERVICE_H

#include "cli/cinder_paths.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::cli {

enum class ServiceServerKind : uint8_t {
	None        = 0,
	CinderServe = 1,
	LoomServe   = 2,
};

struct ServiceInstallConfig {
	std::string              socket_path     = "/tmp/cinderd.sock";
	uint32_t                 slabs           = 8u;
	uint32_t                 max_slabs       = 16u;
	uint32_t                 slab_mib        = 64u;
	ServiceServerKind        server_kind     = ServiceServerKind::None;
	std::string              model_path;
	std::string              serve_mode;
	std::string              listen_host     = "127.0.0.1";
	uint16_t                 listen_port     = 18080u;
	std::string              loom_preset     = "chat-r9700";
	std::vector<std::string> extra_server_args;
	std::string              dock_host;
	std::string              dock_fallback_host;
	std::string              dock_volume;
	uint32_t                 dock_interval   = 2u;
	uint32_t                 power_limit_w   = 0u;
	bool                     no_overdrive    = false;
};

/* Escape XML special characters for Apple plist string values. */
std::string xml_escape(std::string_view s);

/* Returns true when a path resides under /Volumes/ (external/removable volume). */
bool path_is_external_volume(std::string_view path);

/* Parse CLI flags for `cinder service install ...`. Returns 0 on success or -EINVAL. */
int parse_service_install_args(const std::vector<std::string> &args,
			       ServiceInstallConfig &cfg,
			       std::string &err);

/* Render launchd property list XML for each managed LaunchAgent. */
std::string render_cinderd_plist(const InstallPaths &paths,
				 const ServiceInstallConfig &cfg,
				 const std::string &logs_dir);

std::string render_cinder_serve_plist(const InstallPaths &paths,
				      const ServiceInstallConfig &cfg,
				      const std::string &logs_dir);

std::string render_loom_serve_plist(const InstallPaths &paths,
				    const ServiceInstallConfig &cfg,
				    const std::string &logs_dir);

std::string render_dock_agent_plist(const InstallPaths &paths,
				    const ServiceInstallConfig &cfg,
				    const std::string &logs_dir);

/* CLI handlers: `cinder service <subcmd>` and top-level `cinder logs`. */
int cmd_service(const InstallPaths &paths, const std::vector<std::string> &args);
int cmd_logs(const InstallPaths &paths, const std::vector<std::string> &args);

/* Shared managed LaunchAgent helpers used by `cinder service` and `cinder gpu`. */
bool is_managed_service_loaded(const std::string &label);
std::vector<std::string> list_running_managed_servers();
int stop_managed_service(const std::string &label);
int start_managed_service(const std::string &label);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_SERVICE_H */
