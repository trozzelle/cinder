/*
 * Cinder CLI: src/cli/cinder_daemon_check.h
 *
 * Mode-aware R9700 HIP detection and fail-fast cinderd socket probe.
 */
#ifndef CINDER_CLI_DAEMON_CHECK_H
#define CINDER_CLI_DAEMON_CHECK_H

#include "cinder_wire.h"

#include <string>
#include <vector>

namespace cinder::cli {

/* Returns true if engine CLI argv (for infer/serve/chat) will use the R9700 HIP backend. */
bool engine_args_require_hip(const std::vector<std::string> &args);

/* Probe cinderd over sock_path via CINDER_OP_TELEMETRY.
 * Returns 0 on success (populating out_resp if non-null) or negative errno on failure. */
int probe_cinderd(const std::string &sock_path,
		  struct cinder_telemetry_resp *out_resp = nullptr,
		  int timeout_ms = 1500);

/* Formats actionable fail-fast message when cinderd is unavailable. */
std::string format_daemon_unavailable_error(const std::string &sock_path, int rc);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_DAEMON_CHECK_H */
