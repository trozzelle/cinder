/*
 * Cinder: engine/calibration.h
 *
 * Zero-GPU per-host and per-model calibration profile schema (v1), JSON I/O,
 * atomic persistence, hardware fingerprint matching, deterministic tuning
 * solvers, and EngineOptions override resolution.
 *
 * Shared by `cinder` CLI, `cinder-infer`, `cinder-serve`, and `cinder serve --router`.
 */
#ifndef CINDER_ENGINE_CALIBRATION_H
#define CINDER_ENGINE_CALIBRATION_H

#include "json.h"
#include "model_config.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cinder {

inline constexpr uint32_t kCalibrationSchemaVersion = 1u;
inline constexpr uint32_t kCalHoldCostsLen          = 16u;

/* Clamping bounds enforced on both solve and JSON load. */
inline constexpr uint32_t kCalMinPrefillChunk       = 128u;
inline constexpr uint32_t kCalMaxMetalDenseChunk    = 1024u;
inline constexpr uint32_t kCalMaxMetalMoeChunk      = 2048u;
inline constexpr uint32_t kCalMaxHipDenseChunk      = 2048u;
inline constexpr uint32_t kCalMaxHipMoeChunk        = 4096u;
inline constexpr float    kCalMinSplitRatio         = 0.15f;
inline constexpr float    kCalMaxSplitRatio         = 0.85f;
inline constexpr uint32_t kCalMinPdPromptTokens     = 64u;
inline constexpr uint32_t kCalMaxPdPromptTokens     = 4096u;
inline constexpr uint32_t kCalMinSpecConcurrency    = 2u;
inline constexpr uint32_t kCalMaxSpecConcurrency    = 8u;

struct CalibrationHostFingerprint {
	std::string apple_chip;             /* sysctl machdep.cpu.brand_string */
	std::string metal_device;           /* MTLDevice.name (empty if !metal_probed) */
	uint64_t    host_ram_bytes = 0u;    /* sysctl hw.memsize */
	uint64_t    metal_ws_bytes = 0u;    /* MTLDevice.recommendedMaxWorkingSetSize */
	bool        metal_probed   = false; /* true when metal_device / supports_metal4 were queried live */
	bool        supports_metal4 = false;
	std::string macos_version;          /* sysctl kern.osproductversion */

	bool        hip_present          = false;
	std::string hip_device_name;
	uint64_t    hip_vram_total_bytes = 0u;
	uint64_t    hip_dart_pool_bytes  = 0u;
	std::string macrdna_version;
};

struct CalibrationGemmPoint {
	uint32_t m      = 0u;
	double   gflops = 0.0;
};

struct CalibrationMetalMeasurements {
	double                           mem_bw_gbps = 0.0;
	std::vector<CalibrationGemmPoint> wmma_gflops;
	std::vector<CalibrationGemmPoint> mpp_gflops;
};

struct CalibrationHipMeasurements {
	double                           vram_bw_gbps = 0.0;
	std::vector<CalibrationGemmPoint> gemm_gflops;
};

struct CalibrationTb5Measurements {
	bool   measured            = false;
	bool   zero_copy_supported = false;
	double zero_copy_h2d_gbps  = 0.0;
	double zero_copy_d2h_gbps  = 0.0;
	double zero_copy_rtt_us    = 0.0;
	double staged_h2d_gbps     = 0.0;
	double staged_d2h_gbps     = 0.0;
	double staged_rtt_us       = 0.0;
};

struct CalibrationHostMeasurements {
	CalibrationMetalMeasurements metal;
	bool                         has_hip = false;
	CalibrationHipMeasurements   hip;
	CalibrationTb5Measurements   tb5;
};

struct CalibrationHostDefaults {
	uint32_t    metal_prefill_chunk_dense = 0u; /* 0 = uncalibrated */
	uint32_t    metal_prefill_chunk_moe   = 0u;
	uint32_t    hip_prefill_chunk_dense   = 0u;
	uint32_t    hip_prefill_chunk_moe     = 0u;
	std::string metal_matmul_path;              /* "" | "auto" | "wmma" | "mpp" */
	float       hip_split_ratio      = 0.0f;    /* 0 = uncalibrated; else [0.15, 0.85] */
	uint32_t    pd_min_prompt_tokens = 0u;      /* 0 = uncalibrated; else [64, 4096] */
	bool        prefer_staged_tb5    = false;
};

struct CalibrationModelEntry {
	std::string                         calibrated_at;
	std::string                         display_name;
	std::string                         device;               /* "metal" | "hip" | "both" */
	uint32_t                            prefill_chunk_metal  = 0u;
	uint32_t                            prefill_chunk_hip    = 0u;
	std::string                         matmul_path;          /* "" | "auto" | "wmma" | "mpp" */
	uint32_t                            pd_min_prompt_tokens = 0u;
	uint32_t                            max_spec_concurrency = 0u;
	std::array<float, kCalHoldCostsLen> hold_costs_ms{};      /* index k = M = k + 1; [0] > 0 iff valid */
};

struct CalibrationProfile {
	uint32_t                                        schema_version = kCalibrationSchemaVersion;
	std::string                                     calibrated_at;
	std::string                                     cinder_version;
	CalibrationHostFingerprint                      host;
	CalibrationHostMeasurements                     measurements;
	CalibrationHostDefaults                         defaults;
	std::map<std::string, CalibrationModelEntry>    models;
};

struct CalibrationMatchResult {
	bool        metal_matches = false;
	bool        hip_matches   = false;
	std::string reason;
};

/* Explicit-flag bitset recorded by CLI / router so explicit user flags always override calibration. */
struct CalibrationExplicitFlags {
	bool cli_parsed               = false; /* true once cli::finalize_engine_options() populated these flags */
	bool matmul_path_set          = false;
	bool force_staged_set         = false;
	bool pd_min_prompt_tokens_set = false;
	bool split_layer_set          = false;
	bool expert_ratio_set         = false;
	bool prefill_chunk_set        = false;
};

/* Resolved overrides attached to EngineOptions after hardware/model matching. */
struct CalibratedEngineOverrides {
	bool                                active                    = false;
	bool                                metal_active              = false;
	bool                                hip_active                = false;
	uint32_t                            metal_prefill_chunk_dense = 0u;
	uint32_t                            metal_prefill_chunk_moe   = 0u;
	uint32_t                            hip_prefill_chunk_dense   = 0u;
	uint32_t                            hip_prefill_chunk_moe     = 0u;
	float                               hip_split_ratio           = 0.0f;
	bool                                has_pd_min_prompt_tokens  = false;
	uint32_t                            pd_min_prompt_tokens      = 0u;
	bool                                has_prefer_staged_tb5     = false;
	bool                                prefer_staged_tb5         = false;
	bool                                has_matmul_path           = false;
	std::string                         matmul_path; /* "auto" | "wmma" | "mpp" */
	uint32_t                            max_spec_concurrency      = 0u;
	std::array<float, kCalHoldCostsLen> hold_costs_ms{};
};

/* Raw inputs collected by a model-targeted probe (`cinder-infer --calibrate-probe --model ...`). */
struct CalibrationChunkSample {
	uint32_t chunk_size  = 0u;
	double   prefill_tps = 0.0;
};

struct CalibrationHoldSample {
	uint32_t m_rows    = 0u;
	double   median_ms = 0.0;
};

struct CalibrationPdSample {
	uint32_t prompt_tokens  = 0u;
	double   metal_local_ms = 0.0;
	double   hip_offload_ms = 0.0;
};

struct CalibrationModelProbeRaw {
	std::string                         model_key;
	std::string                         display_name;
	std::string                         device; /* "metal" | "hip" | "both" */
	uint64_t                            kv_bytes_per_token = 0u;
	std::vector<CalibrationChunkSample> metal_chunk_samples;
	std::vector<CalibrationChunkSample> hip_chunk_samples;
	double                              metal_wmma_tps = 0.0;
	double                              metal_mpp_tps  = 0.0;
	std::vector<CalibrationHoldSample>  hold_samples;
	std::vector<CalibrationPdSample>    pd_samples;
};

/* Default calibration file path: $CINDER_CALIBRATION_PATH or ~/.config/cinder/calibration.json. */
std::string default_calibration_path();

/* Current UTC timestamp formatted as ISO-8601 (YYYY-MM-DDTHH:MM:SSZ). */
std::string calibration_utc_timestamp();

/* Zero-GPU host fingerprint detection via sysctl plus optional HIP info. */
CalibrationHostFingerprint detect_local_host_fingerprint(bool hip_present,
                                                         const std::string &hip_device_name,
                                                         uint64_t hip_vram_total_bytes,
                                                         uint64_t hip_dart_pool_bytes,
                                                         const std::string &macrdna_version = {});

/* Deterministic per-model lookup key independent of cache directory location. */
std::string make_calibration_model_key(ArchKind arch,
                                       const std::string &weight_format_label,
                                       uint32_t n_layers,
                                       uint32_t d_model,
                                       uint64_t total_weight_bytes,
                                       const std::string &model_path);

/* Compare a saved host fingerprint against the live machine (supports partial Metal-only match). */
CalibrationMatchResult match_calibration_hardware(const CalibrationHostFingerprint &saved,
                                                  const CalibrationHostFingerprint &live);

/* Pure deterministic host-wide calibration solver. */
CalibrationHostDefaults derive_host_calibration(const CalibrationHostMeasurements &m,
                                                const CalibrationHostFingerprint &host);

/* Pure deterministic per-model calibration solver. */
CalibrationModelEntry derive_model_calibration(const CalibrationModelProbeRaw &raw,
                                               const CalibrationHostMeasurements *host_meas = nullptr);

/* Resolve active overrides for a startup run respecting explicit CLI/router flags. */
CalibratedEngineOverrides resolve_calibrated_overrides(const CalibrationProfile &prof,
                                                       const CalibrationMatchResult &match,
                                                       const std::string &model_key,
                                                       const CalibrationExplicitFlags &explicit_flags);

/* JSON serialization / parsing with strict schema version and value clamping. */
JsonValue calibration_profile_to_json(const CalibrationProfile &profile);
int       calibration_profile_from_json(const JsonValue &root,
                                        CalibrationProfile &out,
                                        std::string *err = nullptr);

/* Load / atomically save calibration.json (0700 parent dir, 0600 temp file + fsync + rename). */
int load_calibration_profile(const std::string &path,
                             CalibrationProfile &out,
                             std::string *err = nullptr);
int save_calibration_profile(const std::string &path,
                             const CalibrationProfile &profile,
                             std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_CALIBRATION_H */
