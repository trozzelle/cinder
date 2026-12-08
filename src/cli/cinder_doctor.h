/*
 * Cinder CLI: src/cli/cinder_doctor.h
 *
 * Host, Cinder prefix, external macrdna SDK, and macrdnad reachability diagnostics.
 */
#ifndef CINDER_CLI_DOCTOR_H
#define CINDER_CLI_DOCTOR_H

#include "cli/cinder_daemon_check.h"
#include "cli/cinder_paths.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cinder::cli {

enum class CheckStatus : uint8_t {
	Pass = 0,
	Warn = 1,
	Fail = 2,
};

struct DoctorCheck {
	std::string name;
	CheckStatus status = CheckStatus::Pass;
	std::string detail;
	std::string fix;
};

struct DoctorProbes {
	/* Run command without a shell (fork/execvp), capturing combined stdout+stderr.
	 * Returns exit status (0 on success) or negative errno on spawn failure. */
	std::function<int(const std::vector<std::string> &argv, std::string &out)> run_cmd;
	std::function<int(const std::string &sock, DaemonTelemetry *resp)>         query_daemon;
	std::function<bool(const std::string &path)>                               file_exists;
	std::function<std::string()>                                               macrdna_prefix;
	std::function<bool()>                                                      is_arm64;
};

DoctorProbes make_default_doctor_probes();

std::vector<DoctorCheck> run_doctor_checks(const InstallPaths &paths,
					   const std::string &sock_path,
					   const DoctorProbes &probes);

std::string format_doctor_human(const std::vector<DoctorCheck> &checks);
std::string format_doctor_json(const std::vector<DoctorCheck> &checks);

int cmd_doctor(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_DOCTOR_H */
