/*
 * Cinder Tier 1A: tests/test_gpu_watchdog.cpp
 *
 * Deterministic GpuWatchdog tests on an injectable atomic fake clock with a 10ms real poll interval:
 *   - timeout_sec == 0 is disabled: no trips, begin/heartbeat/end are no-ops
 *   - healthy heartbeats never trip, however much total time passes; idle time between dispatches never trips
 *   - a stalled dispatch fires the callback strictly once with exact op_label / stall_ms / trip_count
 *   - a second stalled dispatch trips again (trips_total == 2); a null op label reports "unknown"
 *   - the callback may call status() without deadlocking
 *   - stop() mid-dispatch (even with a huge poll interval) returns promptly and is idempotent
 */
#include "gpu_watchdog.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace cinder;

static int g_failures = 0;

#define CHECK(cond)                                                                                                    \
	do {                                                                                                               \
		if (!(cond)) {                                                                                                 \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                       \
			++g_failures;                                                                                              \
		}                                                                                                              \
	} while (0)

namespace {

constexpr uint32_t kTimeoutSec = 1u;
constexpr int64_t  kTimeoutMs  = 1000;

struct FakeClock {
	std::atomic<int64_t> ms{1000};
	std::function<int64_t()> fn() {
		return [this] { return ms.load(); };
	}
};

/* Records every trip; wait_for_trips blocks (bounded) until n trips were delivered. */
struct TripLog {
	std::mutex                        mu;
	std::condition_variable           cv;
	std::vector<GpuWatchdogTripInfo>  trips;
	std::function<void()>             on_each;

	GpuWatchdog::TripCallback callback() {
		return [this](const GpuWatchdogTripInfo &info) {
			if (on_each) {
				on_each();
			}
			{
				std::lock_guard<std::mutex> lk(mu);
				trips.push_back(info);
			}
			cv.notify_all();
		};
	}
	bool wait_for_trips(size_t n, std::chrono::milliseconds limit = std::chrono::milliseconds(5000)) {
		std::unique_lock<std::mutex> lk(mu);
		return cv.wait_for(lk, limit, [&] { return trips.size() >= n; });
	}
	size_t count() {
		std::lock_guard<std::mutex> lk(mu);
		return trips.size();
	}
};

void sleep_ms(int ms) {
	std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

GpuWatchdogConfig make_cfg(FakeClock &clk, uint32_t timeout_sec = kTimeoutSec) {
	GpuWatchdogConfig cfg;
	cfg.timeout_sec      = timeout_sec;
	cfg.poll_interval_ms = 10u;
	cfg.now_ms           = clk.fn();
	return cfg;
}

void test_disabled() {
	FakeClock clk;
	TripLog   log;
	GpuWatchdog wd;
	wd.start(make_cfg(clk, 0u), log.callback());
	GpuWatchdogStatus s = wd.status();
	CHECK(!s.enabled);
	CHECK(s.timeout_sec == 0u);
	wd.begin_dispatch("step_batch");
	clk.ms += 10 * kTimeoutMs;
	wd.heartbeat();
	sleep_ms(50);
	s = wd.status();
	CHECK(!s.in_dispatch);
	CHECK(!s.tripped);
	CHECK(s.trips_total == 0u);
	CHECK(s.last_op.empty());
	wd.end_dispatch();
	{
		GpuWatchdog::DispatchScope scope(&wd, "embed");
	}
	{
		GpuWatchdog::DispatchScope scope(nullptr, "embed");
	}
	CHECK(log.count() == 0u);
	wd.stop();
	wd.stop();
}

void test_healthy_heartbeats_never_trip() {
	FakeClock clk;
	TripLog   log;
	GpuWatchdog wd;
	wd.start(make_cfg(clk), log.callback());
	CHECK(wd.status().enabled);
	CHECK(wd.status().timeout_sec == kTimeoutSec);
	wd.begin_dispatch("step_batch");
	for (int i = 0; i < 20; ++i) { /* 10s of fake time, never more than 500ms between heartbeats */
		clk.ms += kTimeoutMs / 2;
		wd.heartbeat();
		sleep_ms(12);
	}
	GpuWatchdogStatus s = wd.status();
	CHECK(s.in_dispatch);
	CHECK(!s.tripped);
	CHECK(s.trips_total == 0u);
	CHECK(s.last_op == "step_batch");
	wd.end_dispatch();
	CHECK(!wd.status().in_dispatch);
	CHECK(log.count() == 0u);
	wd.stop();
}

void test_idle_between_dispatches_never_trips() {
	FakeClock clk;
	TripLog   log;
	GpuWatchdog wd;
	wd.start(make_cfg(clk), log.callback());
	{
		GpuWatchdog::DispatchScope scope(&wd, "embed");
		CHECK(wd.status().in_dispatch);
		clk.ms += kTimeoutMs / 2;
	}
	CHECK(!wd.status().in_dispatch);
	clk.ms += 100 * kTimeoutMs; /* long idle gap */
	sleep_ms(80);
	CHECK(log.count() == 0u);
	CHECK(wd.status().trips_total == 0u);
	/* A fresh dispatch starts its own clock: the idle gap does not count against it. */
	wd.begin_dispatch("rerank");
	sleep_ms(80);
	CHECK(log.count() == 0u);
	wd.end_dispatch();
	wd.stop();
}

void test_stall_trips_once_then_again() {
	FakeClock clk;
	TripLog   log;
	GpuWatchdog wd;
	wd.start(make_cfg(clk), log.callback());

	wd.begin_dispatch("step_batch");
	clk.ms += kTimeoutMs + 500; /* single jump: stall is exactly 1500ms at the first poll that sees it */
	CHECK(log.wait_for_trips(1u));
	sleep_ms(100); /* many more polls: the same dispatch must not trip again */
	clk.ms += 5 * kTimeoutMs;
	sleep_ms(100);
	CHECK(log.count() == 1u);
	{
		std::lock_guard<std::mutex> lk(log.mu);
		CHECK(log.trips.size() == 1u);
		if (!log.trips.empty()) {
			CHECK(log.trips[0].op_label == "step_batch");
			CHECK(log.trips[0].stall_ms == static_cast<uint64_t>(kTimeoutMs + 500));
			CHECK(log.trips[0].trip_count == 1u);
		}
	}
	GpuWatchdogStatus s = wd.status();
	CHECK(s.tripped);
	CHECK(s.trips_total == 1u);
	CHECK(s.in_dispatch);
	CHECK(s.last_op == "step_batch");
	CHECK(s.stall_ms == static_cast<uint64_t>(6 * kTimeoutMs + 500)); /* live stall while still wedged */

	/* The wedged dispatch finally returns: trips_total and tripped stay, stall_ms freezes at the trip value. */
	wd.end_dispatch();
	s = wd.status();
	CHECK(!s.in_dispatch);
	CHECK(s.tripped);
	CHECK(s.trips_total == 1u);
	CHECK(s.stall_ms == static_cast<uint64_t>(kTimeoutMs + 500));

	/* Second dispatch (null label) stalls too and trips again with a fresh generation. */
	wd.begin_dispatch(nullptr);
	clk.ms += kTimeoutMs;
	CHECK(log.wait_for_trips(2u));
	sleep_ms(100);
	CHECK(log.count() == 2u);
	{
		std::lock_guard<std::mutex> lk(log.mu);
		if (log.trips.size() == 2u) {
			CHECK(log.trips[1].op_label == "unknown");
			CHECK(log.trips[1].stall_ms == static_cast<uint64_t>(kTimeoutMs));
			CHECK(log.trips[1].trip_count == 2u);
		}
	}
	s = wd.status();
	CHECK(s.trips_total == 2u);
	CHECK(s.last_op == "unknown");
	wd.end_dispatch();
	wd.stop();
}

void test_callback_may_call_status() {
	FakeClock clk;
	TripLog   log;
	GpuWatchdog wd;
	GpuWatchdogStatus seen;
	std::atomic<bool> seen_ok{false};
	log.on_each = [&] {
		seen    = wd.status(); /* would deadlock if the callback ran under the internal mutex */
		seen_ok = true;
	};
	wd.start(make_cfg(clk), log.callback());
	wd.begin_dispatch("tts");
	clk.ms += kTimeoutMs + 250;
	if (!log.wait_for_trips(1u, std::chrono::milliseconds(3000))) {
		std::fprintf(stderr, "FAIL: callback calling status() deadlocked or never fired\n");
		std::_Exit(1); /* stop() would hang joining the wedged checker thread */
	}
	CHECK(seen_ok.load());
	CHECK(seen.enabled);
	CHECK(seen.tripped);
	CHECK(seen.trips_total == 1u);
	CHECK(seen.in_dispatch);
	CHECK(seen.last_op == "tts");
	CHECK(seen.stall_ms == static_cast<uint64_t>(kTimeoutMs + 250));
	wd.end_dispatch();
	wd.stop();
}

void test_stop_mid_dispatch() {
	FakeClock clk;
	TripLog   log;
	GpuWatchdog wd;
	GpuWatchdogConfig cfg = make_cfg(clk, 120u);
	cfg.poll_interval_ms  = 60000u; /* stop() must wake the checker immediately, not wait out the poll */
	wd.start(cfg, log.callback());
	wd.begin_dispatch("exclusive");
	const auto t0 = std::chrono::steady_clock::now();
	wd.stop();
	const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
	CHECK(elapsed.count() < 2000);
	CHECK(log.count() == 0u);
	wd.stop(); /* idempotent */
	wd.end_dispatch(); /* worker may still unwind its scope after stop() */
	CHECK(!wd.status().enabled);

	/* The same object can be started again after stop(). */
	wd.start(make_cfg(clk), log.callback());
	CHECK(wd.status().enabled);
	wd.begin_dispatch("step_batch");
	clk.ms += kTimeoutMs;
	CHECK(log.wait_for_trips(1u));
	wd.end_dispatch();
	wd.stop();
	CHECK(log.count() == 1u);
}

void test_destructor_joins_running_checker() {
	FakeClock clk;
	TripLog   log;
	{
		GpuWatchdog wd;
		wd.start(make_cfg(clk), log.callback());
		wd.begin_dispatch("audio");
	}
	CHECK(log.count() == 0u);
}

} /* namespace */

int main() {
	test_disabled();
	test_healthy_heartbeats_never_trip();
	test_idle_between_dispatches_never_trips();
	test_stall_trips_once_then_again();
	test_callback_may_call_status();
	test_stop_mid_dispatch();
	test_destructor_joins_running_checker();
	if (g_failures != 0) {
		std::fprintf(stderr, "test_gpu_watchdog: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_gpu_watchdog: all tests passed\n");
	return 0;
}
