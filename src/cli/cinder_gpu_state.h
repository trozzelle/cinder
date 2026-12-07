/*
 * Cinder CLI: src/cli/cinder_gpu_state.h
 *
 * Pure multi-device GPU scheduler state model, JSON codec, strict FIFO
 * head-of-line reservation/acquisition engine, dead-PID reaper, managed
 * service auto-yield predicates, and atomic state-file persistence.
 */
#ifndef CINDER_CLI_GPU_STATE_H
#define CINDER_CLI_GPU_STATE_H

#include "json.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::cli {

constexpr uint32_t kGpuDevMetal    = 1u << 0;
constexpr uint32_t kGpuDevR9700    = 1u << 1;
constexpr uint32_t kGpuDevCuda     = 1u << 2;
constexpr uint32_t kGpuDevExternal = kGpuDevR9700 | kGpuDevCuda;
constexpr uint32_t kGpuDevBoth     = kGpuDevMetal | kGpuDevR9700;
constexpr uint32_t kGpuDevAll      = kGpuDevMetal | kGpuDevR9700 | kGpuDevCuda;

constexpr size_t   kGpuMaxHistoryJobs = 50u;
constexpr uint64_t kGpuMaxJobId       = 9999999999999999ULL;

enum class GpuJobMode : uint8_t {
	Sync  = 0,
	Async = 1,
};

enum class GpuJobStatus : uint8_t {
	Queued    = 0,
	Running   = 1,
	Succeeded = 2,
	Failed    = 3,
	Cancelled = 4,
};

struct GpuJobRecord {
	std::string              id;
	uint32_t                 devices          = 0u;
	GpuJobMode               mode             = GpuJobMode::Sync;
	GpuJobStatus             status           = GpuJobStatus::Queued;
	std::string              label;
	std::string              cwd;
	std::vector<std::string> argv;
	int64_t                  worker_pid       = 0;
	int64_t                  child_pgid       = 0;
	bool                     yield_services   = true;
	bool                     cancel_requested = false;
	int64_t                  enqueued_at      = 0;
	int64_t                  started_at       = 0;
	int64_t                  finished_at      = 0;
	int                      exit_code        = 0;
	std::string              log_path;
	std::string              error;
};

struct GpuDevicePause {
	bool        paused    = false;
	std::string reason;
	int64_t     paused_at = 0;
};

struct GpuServiceYieldState {
	std::vector<std::string> yielded_labels;
	bool                     paused_hold    = false;
	int64_t                  transition_pid = 0;
};

struct GpuSchedState {
	uint64_t                  next_job_id = 1u;
	GpuDevicePause            metal_pause;
	GpuDevicePause            r9700_pause;
	GpuDevicePause            cuda_pause;
	std::vector<GpuJobRecord> active;
	std::vector<GpuJobRecord> queue;
	std::vector<GpuJobRecord> history;
	GpuServiceYieldState      yield_state;
};

struct GpuReservationSnapshot {
	uint32_t    leased_mask   = 0u;
	uint32_t    paused_mask   = 0u;
	uint32_t    reserved_mask = 0u;
	std::string metal_active_id;
	std::string r9700_active_id;
	std::string cuda_active_id;
	std::string metal_reserved_by;
	std::string r9700_reserved_by;
	std::string cuda_reserved_by;
};

/* Liveness callback: pid > 0 checks a single process; -pgid (< -1) checks a process group. */
using GpuPidAliveFn = std::function<bool(int64_t pid)>;

/* Parse comma-separated device spec ("metal", "r9700", "cuda", "both", "all").
 * Returns 0 on success or -EINVAL with err populated. */
int parse_gpu_device_spec(std::string_view spec, uint32_t &out_mask, std::string &err);

/* Format a device bitmask canonically ("metal", "r9700", "cuda", joined by ',', or "none"). */
std::string format_gpu_device_mask(uint32_t mask);

/* Validate job ID syntax ("job_" followed by 1..16 ASCII digits). */
bool is_valid_gpu_job_id(std::string_view id);

const char *gpu_job_mode_name(GpuJobMode mode);
const char *gpu_job_status_name(GpuJobStatus status);
bool gpu_job_status_is_terminal(GpuJobStatus status);

/* JSON serialization / deserialization via engine/json. */
JsonValue gpu_job_to_json(const GpuJobRecord &job);
int gpu_job_from_json(const JsonValue &v, GpuJobRecord &out, std::string &err);
JsonValue gpu_sched_state_to_json(const GpuSchedState &state);
int gpu_sched_state_from_json(const JsonValue &v, GpuSchedState &out, std::string &err);

/* Allocate next monotonic job ID ("job_0001", ...) and advance next_job_id.
 * Returns empty string if next_job_id exceeds kGpuMaxJobId. */
std::string allocate_next_gpu_job_id(GpuSchedState &state);

uint32_t active_gpu_device_mask(const GpuSchedState &state);
uint32_t paused_gpu_device_mask(const GpuSchedState &state);

/* Find a job across active, queue, or history (returns nullptr if absent). */
GpuJobRecord *find_gpu_job(GpuSchedState &state, std::string_view job_id);
const GpuJobRecord *find_gpu_job(const GpuSchedState &state, std::string_view job_id);

/* Reap dead active workers (-> Failed once child_pgid group is also gone),
 * dead queued waiters (-> Cancelled), and dead transition_pid. Returns true if modified. */
bool reap_dead_gpu_entries(GpuSchedState &state,
			   const GpuPidAliveFn &is_alive,
			   int64_t now_sec,
			   std::vector<std::string> *pruned_ids = nullptr);

/* Compute current leases, pauses, and strict-FIFO head-of-line reservations. */
GpuReservationSnapshot compute_gpu_reservations(const GpuSchedState &state);

/* Attempt atomic strict-FIFO acquisition for a queued job.
 * Returns true if job_id moved from queue -> active. */
bool try_acquire_gpu_job(GpuSchedState &state,
			 std::string_view job_id,
			 int64_t now_sec);

/* Mark an active job terminal (Succeeded/Failed/Cancelled), move to history,
 * and prune history beyond kGpuMaxHistoryJobs. Returns true if found & moved. */
bool complete_gpu_job(GpuSchedState &state,
		      std::string_view job_id,
		      GpuJobStatus final_status,
		      int exit_code,
		      std::string error,
		      int64_t now_sec,
		      std::vector<std::string> *pruned_ids = nullptr);

/* Cancel a queued job immediately and move it to history. Returns true if found. */
bool cancel_queued_gpu_job(GpuSchedState &state,
			   std::string_view job_id,
			   int64_t now_sec,
			   std::vector<std::string> *pruned_ids = nullptr);

/* Managed LaunchAgent auto-yield / drain-restore predicates for R9700. */
bool should_yield_r9700_services(const GpuSchedState &state);
bool should_restore_r9700_services(const GpuSchedState &state);

/* Append a label to yielded_labels if not already present. Returns true if added. */
bool record_yielded_service_label(GpuSchedState &state, std::string_view label);

/* Prune oldest terminal history entries beyond max_keep; appends removed IDs to pruned_ids. */
void prune_gpu_history(GpuSchedState &state,
		       size_t max_keep,
		       std::vector<std::string> *pruned_ids = nullptr);

/* Safe state-directory validation/creation (0700, owned by geteuid(), rejects symlinks). */
int ensure_safe_gpu_state_dir(const std::string &dir, std::string &err);

/* Load state.json (returns 0 with empty default state on ENOENT). */
int load_gpu_sched_state_file(const std::string &path, GpuSchedState &out, std::string &err);

/* Atomically persist state.json via O_EXCL|O_NOFOLLOW temp file + fsync + rename. */
int save_gpu_sched_state_file_atomic(const std::string &path,
				     const GpuSchedState &state,
				     std::string &err);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_GPU_STATE_H */
