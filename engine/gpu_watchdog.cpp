/*
 * engine/gpu_watchdog.cpp — Hung-GPU watchdog implementation. See gpu_watchdog.h.
 */
#include "gpu_watchdog.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace cinder {

namespace {

int64_t steady_now_ms() {
	return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

uint64_t stall_since(int64_t now, int64_t since) {
	return now > since ? static_cast<uint64_t>(now - since) : 0u;
}

} /* namespace */

GpuWatchdog::~GpuWatchdog() {
	stop();
}

int64_t GpuWatchdog::now_locked() const {
	return now_ms_();
}

void GpuWatchdog::start(GpuWatchdogConfig cfg, TripCallback on_trip) {
	stop();
	std::lock_guard<std::mutex> lk(mu_);
	stop_requested_ = false;
	timeout_sec_    = cfg.timeout_sec;
	now_ms_         = cfg.now_ms ? std::move(cfg.now_ms) : std::function<int64_t()>(steady_now_ms);
	on_trip_        = std::move(on_trip);
	in_dispatch_    = false;
	tripped_        = false;
	if (timeout_sec_ == 0u) {
		enabled_.store(false, std::memory_order_release);
		return;
	}
	const uint64_t timeout_ms = static_cast<uint64_t>(timeout_sec_) * 1000u;
	uint32_t       poll_ms    = cfg.poll_interval_ms;
	if (poll_ms == 0u) {
		poll_ms = static_cast<uint32_t>(std::clamp<uint64_t>(timeout_ms / 4u, 50u, 1000u));
	}
	enabled_.store(true, std::memory_order_release);
	thread_ = std::thread([this, poll_ms] { checker_loop(poll_ms); });
}

void GpuWatchdog::stop() {
	std::thread t;
	{
		std::lock_guard<std::mutex> lk(mu_);
		stop_requested_ = true;
		in_dispatch_    = false;
		enabled_.store(false, std::memory_order_release);
		t = std::move(thread_);
	}
	cv_.notify_all();
	if (t.joinable()) {
		t.join();
	}
}

void GpuWatchdog::begin_dispatch(const char *op_label) {
	if (!enabled_.load(std::memory_order_acquire)) {
		return;
	}
	std::lock_guard<std::mutex> lk(mu_);
	if (!enabled_.load(std::memory_order_relaxed)) {
		return;
	}
	const int64_t now = now_locked();
	op_label_         = op_label ? op_label : "unknown";
	++dispatch_gen_;
	dispatch_start_ms_ = now;
	last_heartbeat_ms_ = now;
	in_dispatch_       = true;
}

void GpuWatchdog::heartbeat() {
	if (!enabled_.load(std::memory_order_acquire)) {
		return;
	}
	std::lock_guard<std::mutex> lk(mu_);
	if (in_dispatch_) {
		last_heartbeat_ms_ = now_locked();
	}
}

void GpuWatchdog::end_dispatch() {
	if (!enabled_.load(std::memory_order_acquire)) {
		return;
	}
	std::lock_guard<std::mutex> lk(mu_);
	in_dispatch_ = false;
}

GpuWatchdogStatus GpuWatchdog::status() const {
	std::lock_guard<std::mutex> lk(mu_);
	GpuWatchdogStatus           s;
	s.enabled     = enabled_.load(std::memory_order_relaxed);
	s.timeout_sec = timeout_sec_;
	s.in_dispatch = in_dispatch_;
	s.tripped     = tripped_;
	s.trips_total = trips_total_;
	s.last_op     = op_label_;
	if (in_dispatch_ && now_ms_) {
		s.stall_ms = stall_since(now_locked(), last_heartbeat_ms_);
	} else if (tripped_) {
		s.stall_ms = last_trip_stall_ms_;
	}
	return s;
}

void GpuWatchdog::checker_loop(uint32_t poll_ms) {
	const int64_t timeout_ms = static_cast<int64_t>(timeout_sec_) * 1000;
	std::unique_lock<std::mutex> lk(mu_);
	while (!stop_requested_) {
		cv_.wait_for(lk, std::chrono::milliseconds(poll_ms), [this] { return stop_requested_; });
		if (stop_requested_) {
			break;
		}
		if (!in_dispatch_ || dispatch_gen_ == tripped_gen_) {
			continue;
		}
		const uint64_t stall = stall_since(now_locked(), last_heartbeat_ms_);
		if (stall < static_cast<uint64_t>(timeout_ms)) {
			continue;
		}
		tripped_            = true;
		tripped_gen_        = dispatch_gen_;
		last_trip_stall_ms_ = stall;
		++trips_total_;
		GpuWatchdogTripInfo info;
		info.stall_ms   = stall;
		info.op_label   = op_label_;
		info.trip_count = trips_total_;
		TripCallback cb = on_trip_;
		lk.unlock();
		if (cb) {
			cb(info);
		}
		lk.lock();
	}
}

} /* namespace cinder */
