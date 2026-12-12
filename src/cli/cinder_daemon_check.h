/*
 * Cinder CLI: src/cli/cinder_daemon_check.h
 *
 * Mode-aware AMD HIP detection and zero-wire macrdnad socket probe via
 * `macrdna-stat --socket <path> --json`.
 */
#ifndef CINDER_CLI_DAEMON_CHECK_H
#define CINDER_CLI_DAEMON_CHECK_H

#include <cstdint>
#include <string>
#include <vector>

namespace cinder::cli {

struct DaemonTelemetry {
	std::string product_name;
	std::string pci_id;
	std::string gfx_target;
	bool        has_temp         = false;
	double      gpu_temp_c       = 0.0;
	bool        has_mem          = false;
	uint64_t    vram_used_bytes  = 0u;
	uint64_t    vram_total_bytes = 0u;
	uint64_t    dart_used_bytes  = 0u;
	uint64_t    dart_pool_bytes  = 0u;
	uint32_t    active_clients   = 0u;
};

/*
 * Returns true if the given cinder-infer / cinder-serve argument vector
 * selects an execution mode that touches the AMD HIP backend (requiring
 * macrdnad). Mirrors EngineOptions defaults and finalize_engine_options().
 */
bool engine_args_require_hip(const std::vector<std::string> &args);

/*
 * Parse `macrdna-stat --json` output into `out`.
 * Returns 0 on {"ok": true, ...}, or -EIO on invalid JSON / {"ok": false}.
 */
int parse_macrdna_stat_json(const std::string &json_text, DaemonTelemetry &out);

/*
 * Probe macrdnad over sock_path by invoking `macrdna-stat --socket <sock_path> --json`.
 * Returns 0 on success (populating out_resp if non-null), or negated errno
 * (-ENOENT if macrdna-stat or daemon socket is unreachable, -ETIMEDOUT on timeout,
 * -EIO on malformed telemetry).
 */
int probe_macrdnad(const std::string &sock_path,
		   DaemonTelemetry *out_resp = nullptr,
		   int timeout_ms = 2000);

/* Formats actionable fail-fast message when macrdnad is unavailable. */
std::string format_daemon_unavailable_error(const std::string &sock_path, int rc);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_DAEMON_CHECK_H */
