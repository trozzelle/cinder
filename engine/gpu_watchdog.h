/*
 * engine/gpu_watchdog.h — Hung-GPU watchdog: a checker thread that fires a trip callback once per dispatch whose
 * heartbeat has been silent for the configured timeout. Dependency-free with an injectable clock for tests.
 */
#ifndef CINDER_ENGINE_GPU_WATCHDOG_H
#define CINDER_ENGINE_GPU_WATCHDOG_H

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace cinder {

struct GpuWatchdogConfig {
	uint32_t                 timeout_sec      = 120u; /* 0 = disabled */
	uint32_t                 poll_interval_ms = 0u;   /* 0 = auto: clamp(timeout_ms / 4, 50ms, 1000ms) */
	std::function<int64_t()> now_ms;                  /* optional clock override; defaults to steady_clock */
};

struct GpuWatchdogTripInfo {
	uint64_t    stall_ms = 0u;
	std::string op_label;
	uint64_t    trip_count = 0u;
};

struct GpuWatchdogStatus {
	bool        enabled     = false;
	uint32_t    timeout_sec = 0u;
	bool        in_dispatch = false;
	bool        tripped     = false;
	uint64_t    trips_total = 0u;
	uint64_t    stall_ms    = 0u;
	std::string last_op;
};

class GpuWatchdog {
public:
	using TripCallback = std::function<void(const GpuWatchdogTripInfo &)>;

	GpuWatchdog() = default;
	~GpuWatchdog();

	GpuWatchdog(const GpuWatchdog &)            = delete;
	GpuWatchdog &operator=(const GpuWatchdog &) = delete;

	/* Starts the checker thread iff cfg.timeout_sec > 0; stops a previous run first. on_trip runs on the checker
	 * thread outside the internal lock, so it may call status() or terminate the process. */
	void start(GpuWatchdogConfig cfg, TripCallback on_trip);
	/* Idempotent; wakes and joins the checker thread. Must not be called from the trip callback. */
	void stop();

	/* Called from the worker thread around each blocking GPU/engine dispatch. */
	void begin_dispatch(const char *op_label);
	void heartbeat();
	void end_dispatch();

	/* RAII scope helper for worker_loop(). */
	struct DispatchScope {
		GpuWatchdog *wd = nullptr;
		DispatchScope(GpuWatchdog *w, const char *op) : wd(w) {
			if (wd) {
				wd->begin_dispatch(op);
			}
		}
		~DispatchScope() {
			if (wd) {
				wd->end_dispatch();
			}
		}
		DispatchScope(const DispatchScope &)            = delete;
		DispatchScope &operator=(const DispatchScope &) = delete;
	};

	GpuWatchdogStatus status() const;

private:
	int64_t now_locked() const;
	void    checker_loop(uint32_t poll_ms);

	std::atomic<bool>        enabled_{false};
	mutable std::mutex       mu_;
	std::condition_variable  cv_;
	std::thread              thread_;
	bool                     stop_requested_ = false;
	uint32_t                 timeout_sec_    = 0u;
	std::function<int64_t()> now_ms_;
	TripCallback             on_trip_;

	bool        in_dispatch_        = false;
	uint64_t    dispatch_gen_       = 0u;
	uint64_t    tripped_gen_        = 0u; /* dispatch_gen_ of the last trip; 0 = none (generations start at 1) */
	int64_t     dispatch_start_ms_  = 0;
	int64_t     last_heartbeat_ms_  = 0;
	std::string op_label_;
	bool        tripped_            = false;
	uint64_t    trips_total_        = 0u;
	uint64_t    last_trip_stall_ms_ = 0u;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_GPU_WATCHDOG_H */
