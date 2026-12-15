/*
 * Cinder CLI: src/cli/cinder_calibrate.h
 *
 * Zero-GPU `cinder calibrate` subcommand driver: delegates hardware and model
 * sweeps to `cinder-infer --calibrate-probe`, solves and persists host/model
 * calibration profiles, and inspects or resets saved profiles.
 */
#ifndef CINDER_CLI_CALIBRATE_H
#define CINDER_CLI_CALIBRATE_H

#include "cli/cinder_paths.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cinder::cli {

using CalibrateProbeRunner = std::function<int(const std::vector<std::string> &argv,
                                               std::string &stdout_out,
                                               std::string &stderr_out)>;
using CalibrateHipStatusFn = std::function<bool(std::string &device_name,
                                                uint64_t &vram_total_bytes)>;

int run_calibrate_command(const InstallPaths &paths,
                          const std::vector<std::string> &args,
                          const CalibrateProbeRunner &runner_override = nullptr,
                          const CalibrateHipStatusFn &hip_status_override = nullptr);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_CALIBRATE_H */
