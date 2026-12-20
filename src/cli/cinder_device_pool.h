/*
 * Cinder CLI: src/cli/cinder_device_pool.h
 *
 * Device-aware pool of `cinder-serve` children for `cinder serve --router`.
 *
 * Each configured model runs in its own child process (isolation, and a guaranteed OS-level
 * reclaim of Metal / HIP / DART memory when it stops). The pool decides *which* children may
 * be resident at once:
 *   - separate `metal` and `hip` memory pools; a split model reserves bytes in both
 *   - placement comes from plan_model_fit() with the bytes held by pinned models locked, so an
 *     unpinned `auto` model spills to the other device instead of evicting a pinned one
 *   - device-scoped LRU eviction: only idle, unpinned models that free memory on a device that
 *     is actually short are stopped, and every victim is reaped before the incoming child spawns
 *   - concurrent cold requests for one model share a single spawn
 *   - per-model idle TTL, `pin`, explicit unload / memory release, crash recovery
 *
 * Locking: one mutex guards all bookkeeping and is never held across spawn_and_wait_ready() or
 * stop_and_reap(). Memory for a loading model is reserved under that mutex before it is
 * released, so racing threads can never double-book a device. All process / hardware / clock
 * access goes through ChildProcessOps, which unit tests replace with deterministic fakes.
 */
#ifndef CINDER_CLI_DEVICE_POOL_H
#define CINDER_CLI_DEVICE_POOL_H

#include "cli/cinder_paths.h"
#include "calibration.h"
#include "cli/cinder_router_config.h"
#include "model_fit.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <sys/types.h>
#include <vector>

namespace cinder::cli {

enum class SlotState : uint8_t {
	Unloaded  = 0,
	Loading   = 1,
	Ready     = 2,
	Unloading = 3,
};

/* HTTP mapping used by the router: NotFound 404, ModelTooLarge 503, Busy 503, LoadFailed 502,
 * ShuttingDown 503, DeviceOffline 503 (+ Retry-After: 5). acquire_error_name() gives the stable
 * error code for each. */
enum class AcquireError : uint8_t {
	Ok = 0,
	NotFound = 1,      /* "model_not_found" */
	ModelTooLarge = 2, /* "model_too_large": does not fit the hardware / pinned reservations */
	Busy = 3,       /* "models_busy": capacity or a load did not free up before the deadline */
	LoadFailed = 4, /* "model_server_failed": the child could not be started */
	ShuttingDown = 5,  /* "shutting_down" */
	DeviceOffline = 6, /* "device_offline": explicit eGPU device disconnected / offline */
};

const char *slot_state_name(SlotState s);
const char *acquire_error_name(AcquireError e);

/* Everything the pool needs from the outside world. */
struct ChildProcessOps {
	/*
	 * Start a cinder-serve child for `model` placed as `plan`, hand it `token` as its API key and
	 * block until it is ready: GET /health answers 200 and an authenticated GET /v1/models proves
	 * the listener holds `token`. Returns 0 and sets out_port / out_pid, or a negated errno
	 * with `err` describing the failure (including the tail of the child's stderr). On failure
	 * the implementation must leave no live child behind and should report out_pid = 0; the pool
	 * additionally reaps any pid > 0 reported alongside an error.
	 */
	std::function<int(const RouterModelConfig &model, const FitPlan &plan, const std::string &token,
			  uint16_t &out_port, pid_t &out_pid, std::string &err)>
		spawn_and_wait_ready;
	/* SIGTERM -> grace period -> SIGKILL of the child's process group, then waitpid(). */
	std::function<void(pid_t pid)> stop_and_reap;
	/* True while the child process exists (an exited but unreaped child counts as dead). */
	std::function<bool(pid_t pid)> is_alive;
	std::function<HardwareProfile()> probe_hardware;
	/*
	 * Optional side-effect-free hardware probe for a candidate config (used during init() and
	 * reload_config() before validate_pins() so failed reloads never mutate live spawn state).
	 */
	std::function<HardwareProfile(const std::vector<RouterDeviceConfig> &devices,
	                              AutoPolicy policy, bool experimental_multi_egpu)>
		probe_hardware_for_config;
	std::function<int(const std::string &model_path, KvCacheType k, KvCacheType v, ModelFootprint &out,
			  std::string *err)>
		inspect_model;
	/*
	 * Optional ISQ-aware inspection (populated by make_posix_child_ops). When set and
	 * model.weights is non-empty and not "none", computes the post-ISQ footprint (resolving
	 * weights = "auto" against hw and locked bytes) and returns the resolved scheme string.
	 */
	std::function<int(const RouterModelConfig &model, const HardwareProfile &hw,
	                  AutoPolicy policy, uint64_t locked_metal, uint64_t locked_hip,
	                  uint64_t locked_cuda, ModelFootprint &out,
	                  std::string &out_resolved_weights, std::string *err)>
		inspect_model_isq;
	/* Monotonic milliseconds; drives LRU order and idle TTLs (defaults to steady_clock). */
	std::function<int64_t()> now_ms;
	/*
	 * Optional: called once by shutdown_all() so spawn_and_wait_ready() calls that are still
	 * waiting for a child abort promptly (returning -ECANCELED) instead of for minutes.
	 */
	std::function<void()> cancel_spawns;
	/*
	 * Optional: keeps production PosixChildOptions calibration forwarding synchronized across
	 * DevicePoolManager::init() and reload_config().
	 */
	std::function<void(const std::string &calibration_path, bool no_calibration)>
		update_calibration_options;
	/*
	 * Optional: keeps production PosixChildOps device table & multi-eGPU gate synchronized across
	 * init() and reload_config() before hardware probes and child spawns.
	 */
	std::function<void(const std::vector<RouterDeviceConfig> &devices, AutoPolicy policy,
	                   bool experimental_multi_egpu)>
		update_device_config;
};

struct PosixChildOptions {
	uint32_t stop_grace_ms = 10000u; /* SIGTERM -> SIGKILL grace period */
	uint32_t startup_timeout_ms =
		0u; /* 0 = max(120 s, 30 s + 6 s per GiB of planned memory), capped at 900 s */
	std::string calibration_path; /* forwarded as --calibration when non-empty */
	bool no_calibration = false;  /* forwarded as --no-calibration when true */
};

/*
 * Production ops: fork/exec of `cinder-serve` (own process group via setpgid(0, 0), random 32-byte
 * hex CINDER_API_KEY in its environment instead of the router's CINDER_API_KEY / CINDER_CORS_ORIGIN,
 * `--port 0 --port-file <runtime_dir>/<stem>.port`, output captured in <runtime_dir>/<stem>.log,
 * which is never opened through a symlink), readiness by port file + GET /health + GET /v1/models
 * with the bearer token (a listener that rejects the token fails the spawn at once), hardware from
 * `macrdna-stat` + sysctl, footprints from inspect_model_footprint().
 */
ChildProcessOps make_posix_child_ops(const InstallPaths &paths,
				     const std::string &runtime_dir,
				     const PosixChildOptions &opts = PosixChildOptions{});

/* File stem used for a model's port / log files: a sanitized prefix of the id plus a hash of the
 * exact id, so distinct ids - even ones differing only in case on APFS - never share files. */
std::string child_runtime_stem(const std::string &model_id);

/* Last `max_bytes` of the child's captured output ("" when there is none). */
std::string read_child_log_tail(const std::string &runtime_dir,
				const std::string &model_id,
				size_t max_bytes = 2048u);

/* cinder-serve arguments (without argv[0]) that realize `plan` for `model`: the placement the
 * pool budgeted for (mode, GPUs, split layer, expert ratio, context) is always passed explicitly
 * and taken from the plan alone, never `--mode auto`. */
std::vector<std::string> build_child_serve_args(const RouterModelConfig &model, const FitPlan &plan,
                                                const std::string &port_file,
                                                const std::string &calibration_path = {},
                                                bool no_calibration = false);

/* Map a logical CUDA device index through an optional pre-existing parent CUDA_VISIBLE_DEVICES
 * list so a child process pinned to logical index `logical_idx` targets the right physical GPU. */
std::string resolve_child_cuda_visible_devices(uint32_t logical_idx, const char *parent_cvd);

class DevicePoolManager;

/*
 * One in-flight request's claim on a Ready child. While any lease exists the model is never
 * evicted or idle-reaped. Destroying (or release()-ing) it returns the claim; a lease that
 * outlived its child (unload, crash, shutdown) is ignored. The pool must outlive its leases.
 */
class SlotLease {
public:
	SlotLease() = default;
	~SlotLease() { release(); }
	SlotLease(const SlotLease &)            = delete;
	SlotLease &operator=(const SlotLease &) = delete;
	SlotLease(SlotLease &&other) noexcept;
	SlotLease &operator=(SlotLease &&other) noexcept;

	bool valid() const { return pool_ != nullptr; }
	const std::string &model_id() const { return model_id_; }
	uint16_t port() const { return port_; }
	pid_t pid() const { return pid_; }
	uint64_t generation() const
	{
		return generation_;
	}
	/* Bearer token the child expects (never expose it to clients). */
	const std::string &child_token() const { return child_token_; }

	void release();

private:
	friend class DevicePoolManager;
	SlotLease(DevicePoolManager *pool, std::string model_id, uint16_t port, pid_t pid, std::string token,
		  uint64_t generation);

	DevicePoolManager *pool_ = nullptr;
	std::string        model_id_;
	uint16_t           port_ = 0u;
	pid_t              pid_  = 0;
	std::string        child_token_;
	uint64_t           generation_ = 0u;
};

struct AcquireResult {
	AcquireError error = AcquireError::Ok;
	std::string  message;       /* detail for any error (plan reason, child stderr tail, ...) */
	FitPlan      plan;          /* placement the child runs with (also set for ModelTooLarge) */
	bool         cold_load = false; /* this call started the child */
	uint32_t     evicted   = 0u;    /* models this call stopped to make room */
	SlotLease    lease;         /* valid iff error == Ok */

	bool ok() const { return error == AcquireError::Ok; }
};

struct ReleaseReport {
	std::vector<std::string> released;
	std::vector<std::string> skipped_busy;
	std::vector<std::string> skipped_pinned;
	std::string
		error; /* non-empty when device_scope was not all | metal | hip | cuda | <hip|cuda>:<idx> */
};

struct SlotStatus {
	std::string id;
	SlotState   state          = SlotState::Unloaded;
	bool        pinned         = false;
	bool        draining       = false; /* dropped from the config; stopped once idle */
	uint32_t    active_requests = 0u;
	uint16_t    port           = 0u;
	pid_t       pid            = 0;
	int64_t     last_used_ms   = 0;
	int64_t     effective_idle_ttl_ms = 0; /* < 0 indefinite/disabled, 0 immediate on idle, > 0 finite ms */
	int64_t     idle_remaining_ms     = -1; /* -1 when pinned or no finite deadline, else remaining ms */
	uint64_t    metal_reserved_bytes = 0u;
	uint64_t    hip_reserved_bytes   = 0u;
	uint64_t cuda_reserved_bytes = 0u;
	std::map<std::string, uint64_t> reserved_by_device;
	bool        plan_valid     = false; /* plan = live placement, or the latest estimate when Unloaded */
	FitPlan     plan;
	std::string last_error;
};

struct DeviceStatusSnapshot {
	std::string id;
	GpuChoice kind = GpuChoice::Metal;
	uint32_t device_index = 0u;
	std::string name;
	std::string socket_path;
	bool online = true;
	bool enabled = true;
	uint64_t budget_bytes = 0u;
	uint64_t reserved_bytes = 0u;
	uint64_t pinned_bytes = 0u;
};

struct PoolStatusSnapshot {
	HardwareProfile hardware;
	uint64_t metal_budget_bytes   = 0u;
	uint64_t hip_budget_bytes     = 0u;
	uint64_t cuda_budget_bytes = 0u;
	uint64_t metal_reserved_bytes = 0u;
	uint64_t hip_reserved_bytes   = 0u;
	uint64_t cuda_reserved_bytes = 0u;
	uint64_t pinned_metal_bytes   = 0u;
	uint64_t pinned_hip_bytes     = 0u;
	uint64_t pinned_cuda_bytes = 0u;
	std::vector<DeviceStatusSnapshot> devices;
	uint32_t loaded_count         = 0u; /* Loading + Ready + Unloading */
	uint32_t max_loaded           = 0u;
	uint64_t evictions_total      = 0u; /* pressure evictions only (not idle reaps / unloads) */
	uint64_t cold_loads_total     = 0u;
	uint64_t load_failures_total  = 0u;
	uint64_t crashes_total        = 0u;
	uint64_t egpu_disconnects_total = 0u;
	uint64_t egpu_reconnects_total = 0u;
	uint64_t egpu_failovers_total = 0u;
	double   cold_load_seconds_sum = 0.0;
	std::vector<SlotStatus> slots; /* config order */
};

class DevicePoolManager {
public:
	explicit DevicePoolManager(ChildProcessOps ops);
	~DevicePoolManager(); /* shutdown_all() */
	DevicePoolManager(const DevicePoolManager &)            = delete;
	DevicePoolManager &operator=(const DevicePoolManager &) = delete;

	/*
	 * Probe the hardware, register every model, check that all `pin = true` models fit together
	 * (planned one after another, explicit modes first) and preload them. Nothing is spawned
	 * unless every pin fits. Returns 0; -ENOMEM when pins exceed a device budget or max_loaded
	 * (err lists `pinned_bytes > budget_bytes` per device and the pinned models); -ENOENT for a
	 * pinned model that is not on disk yet; -EIO when a pinned child fails to start; -EALREADY
	 * on a second call; -EINVAL for duplicate ids or incomplete ChildProcessOps; or the error
	 * inspect_model reported for an unreadable pinned checkpoint. On failure no child is left
	 * running and the pool can be initialized again.
	 */
	int init(const RouterConfig &cfg, std::string *err = nullptr);

	/*
	 * Return a lease on a Ready child of `model_id` (a canonical RouterModelConfig::id),
	 * starting it - and stopping idle LRU victims first - when needed. Waits up to
	 * wait_timeout_ms for a load in progress or for busy models to drain; concurrent callers for
	 * the same model share one spawn.
	 */
	AcquireResult acquire(const std::string &model_id, uint32_t wait_timeout_ms);

	/* Stop an idle child. 0 on success or when already unloaded, -ENOENT for unknown ids, -EBUSY
	 * while it has active requests (unless `force`) or is still loading. */
	int unload_model(const std::string &model_id, bool force, std::string *err = nullptr);

	/* Unload idle models holding memory on "metal", "hip" or "all" devices. */
	ReleaseReport release_memory(std::string_view device_scope, bool include_pinned);

	/* A proxied connection to `failed_pid` failed before any response: reap the child, free its
	 * memory and leave the slot Unloaded so the next request respawns it. Stale pids are ignored. */
	void mark_child_crashed(const std::string &model_id, pid_t failed_pid);

	/* Stop idle children whose TTL expired (and idle ones dropped from the config). */
	void reap_idle_now();

	/*
	 * Per-request keep_alive override for a loaded slot: < 0 stay loaded indefinitely, 0 unload as soon as
	 * idle (immediately when already idle), > 0 idle TTL in seconds counted from now. No-op (0) for pinned
	 * or non-Ready slots (Unloaded, Loading, Unloading). When `expected_generation != 0`, also requires
	 * `slot.gen == expected_generation` so stale leases cannot overwrite or reap a replacement child.
	 * Returns -ENOENT for an unknown model.
	 */
	int set_slot_keep_alive(const std::string &model_id, int64_t keep_alive_sec,
	                        uint64_t expected_generation = 0u);

	/*
	 * Probe external GPU availability outside mu_, reconcile online/offline transitions
	 * (2-probe debounce on periodic checks, 1-probe when `reactive_device_id` matches a
	 * crashed child's device), reap children holding bytes on a disconnected eGPU, and
	 * best-effort respawn affected pinned `auto` models onto Metal. Hot-plug reconnects
	 * refresh budgets without evicting running Metal children.
	 */
	void probe_devices_now(const std::string &reactive_device_id = {},
	                       const std::string &reactive_crashed_slot_id = {});

	/*
	 * Run reap_idle_now() (and periodic eGPU health probing when egpu_health_interval_sec > 0)
	 * on a background thread every `interval_ms`. No-op when already running or when the pool
	 * is not initialized; shutdown_all() wakes, stops and joins the thread.
	 */
	void start_idle_reaper(uint32_t interval_ms = 5000u);

	/*
	 * Apply a new configuration without disturbing running children: pins are re-validated first
	 * (those still resident count with their live reservations; -ENOMEM and the old configuration
	 * stays on failure), then catalog, profiles, TTLs, pins and limits change in place. New launch
	 * settings apply the next time a model loads; models dropped from the file stop as soon as
	 * they are idle. Hardware is re-probed.
	 */
	int reload_config(const RouterConfig &new_cfg, std::string *err = nullptr);

	PoolStatusSnapshot snapshot() const;

	/* Wake waiters with ShuttingDown, wait out loads in flight, stop every child. Idempotent. */
	void shutdown_all();

private:
	friend class SlotLease;
	struct Slot;
	struct Victim;
	struct PinReservation;
	struct DeviceState;

	void release_lease(const std::string &model_id, uint64_t generation);

	ChildProcessOps ops_;

	std::mutex probe_mu_; /* serializes probe_devices_now(); strictly outside mu_ */
	mutable std::mutex      mu_;
	std::condition_variable cv_;
	std::condition_variable reaper_cv_;
	std::thread             reaper_;
	bool                    initialized_   = false;
	bool                    shutting_down_ = false;
	uint64_t config_gen_ = 0u;                         /* bumped in apply_config_locked() */
	std::vector<std::string> pending_pinned_respawns_; /* drained by reaper_loop() */
	HardwareProfile         hw_;
	std::vector<RouterDeviceConfig> device_configs_;
	std::map<std::string, DeviceState> devices_;
	AutoPolicy policy_ = AutoPolicy::HipFirst;
	bool auto_disagg_ = false;
	bool experimental_multi_egpu_ = false;
	uint32_t max_loaded_ = 0u;
	uint32_t default_idle_ttl_sec_ = 0u;
	uint32_t egpu_health_interval_sec_ = 5u;
	float calibrated_hip_split_ratio_ = 0.0f;
	FitCalibrationHint calibrated_fit_hint_{};
	bool has_calibration_profile_ = false;
	CalibrationProfile calibration_profile_{};
	CalibrationMatchResult calibration_match_{};
	std::vector<std::unique_ptr<Slot>> slots_;
	std::map<std::string, Slot *>      by_id_;
	uint64_t                evictions_total_       = 0u;
	uint64_t                cold_loads_total_      = 0u;
	uint64_t                load_failures_total_   = 0u;
	uint64_t                crashes_total_         = 0u;
	uint64_t egpu_disconnects_total_ = 0u;
	uint64_t egpu_reconnects_total_ = 0u;
	uint64_t egpu_failovers_total_ = 0u;
	double                  cold_load_seconds_sum_ = 0.0;
	uint64_t                next_lease_gen_        = 0u; /* pool-wide, so a generation is never reused */

	/* ---- helpers (names end in _locked when mu_ must be held) ---- */
	Slot *find_locked(const std::string &id) const;
	void  apply_config_locked(const RouterConfig &cfg, const HardwareProfile &hw);
	int   validate_pins(const RouterConfig &cfg, const HardwareProfile &hw,
			    const std::vector<PinReservation> &live, std::string *err) const;
	std::vector<PinReservation> live_pins_locked(const RouterConfig &cfg) const;
	int   inspect_footprint_locked(std::unique_lock<std::mutex> &lk, Slot &slot, std::string *err);
	void rebuild_device_ledger_locked(const HardwareProfile &hw);
	bool explicit_required_offline_device_locked(const Slot &slot, std::string &out_dev) const;
	FitRequest make_fit_request_locked(const Slot &slot,
	                                   const std::string &target_dev_override = {}) const;
	FitPlan plan_slot_locked(const Slot &slot) const;
	void used_by_device_locked(std::map<std::string, uint64_t> &by_dev, uint32_t &loaded) const;
	void pinned_by_device_locked(std::map<std::string, uint64_t> &by_dev) const;
	Victim begin_unload_locked(Slot &slot);
	void  reap_locked(std::unique_lock<std::mutex> &lk, const std::vector<Victim> &victims);
	void  erase_drained_locked();
	uint32_t idle_ttl_locked(const Slot &slot) const;
	void run_pinned_respawns(const std::vector<std::string> &ids);
	void reaper_loop(uint32_t interval_ms);
};

} /* namespace cinder::cli */

#endif /* CINDER_CLI_DEVICE_POOL_H */
