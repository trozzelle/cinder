/*
 * Cinder: engine/calibrate_probe.h
 *
 * Internal GPU, Thunderbolt 5, and model-targeted probe interfaces executed by
 * `cinder-infer --calibrate-probe` and consumed by `cinder calibrate`.
 */
#ifndef CINDER_ENGINE_CALIBRATE_PROBE_H
#define CINDER_ENGINE_CALIBRATE_PROBE_H

#include "calibration.h"
#include "scheduler.h"

#include <string>
#include <string_view>

namespace cinder {

enum class CalibrateDeviceTarget : uint8_t {
	Auto  = 0, /* Probe Metal + attached R9700/TB5 if available (never fails if R9700 absent) */
	Metal = 1, /* Probe Metal only (never touches libamdhip64 / macrdnad) */
	Hip   = 2, /* Probe R9700 HIP only (fails with -ENODEV if unavailable) */
	Both  = 3, /* Probe Metal + R9700 + TB5 (fails with -ENODEV if R9700 unavailable) */
};

bool        parse_calibrate_device_target(std::string_view s, CalibrateDeviceTarget &out);
const char *calibrate_device_target_name(CalibrateDeviceTarget d);

struct CalibrateProbeOptions {
	CalibrateDeviceTarget device        = CalibrateDeviceTarget::Auto;
	bool                  quick         = false;
	bool                  skip_host     = false; /* true when only probing a model */
	bool                  mode_explicit = false; /* true when caller explicitly passed --mode */
	EngineOptions         engine_opts;           /* non-empty model_path triggers model probe */
};

struct CalibrateProbeOutput {
	bool                        has_host = false;
	CalibrationHostFingerprint  host;
	CalibrationHostMeasurements measurements;
	std::string                 hip_note; /* non-empty when --device auto skipped R9700 */

	bool                        has_model = false;
	CalibrationModelProbeRaw    model;
};

/*
 * Metal host probe (engine/calibrate_probe_metal.mm):
 *   - Populates Metal device info, host RAM/chip, Metal 4 support
 *   - Measures 64 MiB shared-memory blit bandwidth (GB/s)
 *   - Measures production F16 4096x4096 GEMM via MetalQuantRegistry (WMMA + Metal 4 MPP)
 */
/* Lightweight check for Apple10 Metal 4 capability (used when --skip-host-probe runs a model sweep). */
bool probe_metal4_apple10_support();

int run_metal_host_probe(bool quick,
                         CalibrationHostFingerprint &host_out,
                         CalibrationMetalMeasurements &out,
                         std::string *err = nullptr);

/*
 * HIP + TB5 host probe (engine/calibrate_probe_hip.cpp):
 *   - Dynamically loads libamdhip64.dylib + r9700_ops.hsaco (-ENODEV when unavailable)
 *   - Measures 64 MiB GDDR6 device-to-device bandwidth (GB/s)
 *   - Measures production F16 4096x4096 GEMM via HipQuantRegistry
 *   - When probe_tb5 is true, measures zero-copy vs staged TB5 RTT (us) & bulk H2D/D2H (GB/s)
 */
int run_hip_and_tb5_host_probe(const std::string &hip_lib_path,
                               const std::string &hsaco_path,
                               bool quick,
                               bool probe_tb5,
                               CalibrationHostFingerprint &host_out,
                               CalibrationHipMeasurements &hip_out,
                               CalibrationTb5Measurements &tb5_out,
                               std::string *err = nullptr);

/* Full orchestrator invoked by `cinder-infer --calibrate-probe`. */
int run_calibrate_probe(const CalibrateProbeOptions &opts,
                        CalibrateProbeOutput &out,
                        std::string *err = nullptr);

/* Structured JSON wire format between `cinder-infer --calibrate-probe` and `cinder calibrate`. */
JsonValue calibrate_probe_output_to_json(const CalibrateProbeOutput &out);
int       calibrate_probe_output_from_json(const JsonValue &root,
                                           CalibrateProbeOutput &out,
                                           std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_CALIBRATE_PROBE_H */
