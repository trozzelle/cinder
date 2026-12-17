/*
 * Cinder Workstream 6C: tests/test_keep_awake.cpp
 *
 * ActiveKeepAwake policy against a fake power backend and a manually advanced clock (grace_ms = 60): disabled mode,
 * the 0 -> 1 acquire, a stable assertion under concurrent leases, the grace hold across rapid back-to-back requests,
 * release after the grace period, non-fatal acquire failure with recovery, Lease move semantics, and an idempotent
 * shutdown() that releases immediately (including when it races an in-flight acquire).
 */
#include "keep_awake.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace cinder;

namespace {

int g_fail = 0;

#define CHECK(c)                                                                                  \
	do {                                                                                      \
		if (!(c)) {                                                                       \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);        \
			++g_fail;                                                                 \
		}                                                                                 \
	} while (0)

constexpr uint32_t kGraceMs = 60u;

/* Fake backend: counts acquires/releases, fails the first `fail_first` acquires, optionally blocks acquire on a gate,
 * and exposes a clock that only moves when the test advances it. */
struct FakePower {
	std::atomic<int>     acquires{0};
	std::atomic<int>     releases{0};
	std::atomic<int>     fail_first{0};
	std::atomic<int64_t> clock{1000};
	std::atomic<bool>    gate_closed{false};
	std::atomic<bool>    in_acquire{false};

	std::mutex            mu;
	std::string           last_reason;
	std::vector<uint32_t> released_ids;

	KeepAwakeOps ops()
	{
		KeepAwakeOps o;
		o.acquire = [this](std::string_view reason, uint32_t &out_id, std::string *err) {
			const int n = ++acquires;
			{
				std::lock_guard<std::mutex> lk(mu);
				last_reason.assign(reason);
			}
			in_acquire = true;
			while (gate_closed)
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			in_acquire = false;
			if (n <= fail_first) {
				if (err)
					*err = "fake acquire failure";
				return false;
			}
			out_id = 100u + static_cast<uint32_t>(n);
			return true;
		};
		o.release = [this](uint32_t id) {
			{
				std::lock_guard<std::mutex> lk(mu);
				released_ids.push_back(id);
			}
			++releases;
		};
		o.now_ms = [this] { return clock.load(); };
		return o;
	}
};

KeepAwakeOptions grace_opts()
{
	KeepAwakeOptions o;
	o.grace_ms = kGraceMs;
	return o;
}

bool wait_for(const std::function<bool()> &pred, int timeout_ms = 3000)
{
	const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	while (!pred()) {
		if (std::chrono::steady_clock::now() > end)
			return false;
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	return true;
}

/* The timer re-reads the clock at least every ~50 ms, so a frozen-clock hold must survive well past that. */
void settle()
{
	std::this_thread::sleep_for(std::chrono::milliseconds(150));
}

void test_disabled()
{
	FakePower fp;
	KeepAwakeOptions o = grace_opts();
	o.enabled = false;
	ActiveKeepAwake ka(o, fp.ops());
	CHECK(!ka.enabled());
	{
		auto lease = ka.acquire_lease();
		CHECK(ka.active_requests() == 0u);
		CHECK(!ka.is_active());
	}
	ka.shutdown();
	CHECK(fp.acquires == 0);
	CHECK(fp.releases == 0);
}

void test_acquire_on_first_lease_and_idle()
{
	FakePower fp;
	ActiveKeepAwake ka(grace_opts(), fp.ops());
	CHECK(ka.enabled());
	CHECK(!ka.is_active());
	CHECK(ka.active_requests() == 0u);
	CHECK(fp.acquires == 0); /* idle: nothing held, nothing asked for */

	{
		auto lease = ka.acquire_lease();
		CHECK(fp.acquires == 1);
		CHECK(ka.is_active());
		CHECK(ka.active_requests() == 1u);
		std::lock_guard<std::mutex> lk(fp.mu);
		CHECK(fp.last_reason == "Cinder active inference request");
	}
	CHECK(ka.active_requests() == 0u);
	CHECK(ka.is_active()); /* still inside the grace period */
}

void test_concurrent_leases_single_assertion()
{
	FakePower fp;
	ActiveKeepAwake ka(grace_opts(), fp.ops());

	std::vector<std::thread> threads;
	for (int t = 0; t < 8; ++t) {
		threads.emplace_back([&ka] {
			for (int i = 0; i < 200; ++i) {
				auto lease = ka.acquire_lease();
				std::this_thread::yield();
			}
		});
	}
	for (auto &th : threads)
		th.join();

	CHECK(ka.active_requests() == 0u);
	CHECK(fp.acquires == 1); /* the clock never moved, so the grace period never ended */
	CHECK(fp.releases == 0);
	CHECK(ka.is_active());

	/* Overlapping leases keep the assertion past the grace expiry until the last one ends. */
	auto a = ka.acquire_lease();
	auto b = ka.acquire_lease();
	CHECK(ka.active_requests() == 2u);
	fp.clock += 10 * kGraceMs;
	settle();
	CHECK(fp.releases == 0);
	CHECK(ka.is_active());
	a.release();
	settle();
	CHECK(fp.releases == 0); /* b still active */
	b.release();
	fp.clock += kGraceMs; /* the grace period starts when the last lease ends */
	CHECK(wait_for([&] { return fp.releases == 1; }));
	CHECK(!ka.is_active());
	CHECK(fp.acquires == 1);
}

void test_grace_hold_without_churn()
{
	FakePower fp;
	ActiveKeepAwake ka(grace_opts(), fp.ops());

	for (int i = 0; i < 20; ++i) {
		auto lease = ka.acquire_lease();
		fp.clock += kGraceMs / 4u; /* quarter-grace gaps: never a full grace period idle */
	}
	CHECK(fp.acquires == 1);
	CHECK(fp.releases == 0);
	CHECK(ka.is_active());

	settle();
	CHECK(fp.releases == 0); /* still inside the grace period after the last request */
	CHECK(ka.is_active());

	/* A request landing inside the grace period cancels the pending release. */
	fp.clock += kGraceMs - kGraceMs / 4u - 1;
	{
		auto lease = ka.acquire_lease();
		fp.clock += 10 * kGraceMs;
		settle();
		CHECK(fp.releases == 0);
		CHECK(ka.is_active());
	}
	CHECK(fp.acquires == 1);
}

void test_release_after_grace_expiry()
{
	FakePower fp;
	ActiveKeepAwake ka(grace_opts(), fp.ops());
	{
		auto lease = ka.acquire_lease();
	}
	fp.clock += kGraceMs - 1;
	settle();
	CHECK(fp.releases == 0);
	CHECK(ka.is_active());

	fp.clock += 1;
	CHECK(wait_for([&] { return fp.releases == 1; }));
	CHECK(!ka.is_active());
	{
		std::lock_guard<std::mutex> lk(fp.mu);
		CHECK(fp.released_ids.size() == 1u && fp.released_ids[0] == 101u);
	}

	/* A later request starts a fresh assertion. */
	{
		auto lease = ka.acquire_lease();
		CHECK(ka.is_active());
	}
	CHECK(fp.acquires == 2);
	fp.clock += kGraceMs;
	CHECK(wait_for([&] { return fp.releases == 2; }));
}

void test_acquire_failure_is_nonfatal_and_recovers()
{
	FakePower fp;
	fp.fail_first = 1;
	ActiveKeepAwake ka(grace_opts(), fp.ops());
	{
		auto lease = ka.acquire_lease(); /* must neither block nor throw */
		CHECK(fp.acquires == 1);
		CHECK(!ka.is_active());
		CHECK(ka.active_requests() == 1u);
	}
	CHECK(ka.active_requests() == 0u);
	fp.clock += 10 * kGraceMs;
	settle();
	CHECK(fp.releases == 0); /* nothing was held, so nothing is released */
	CHECK(!ka.is_active());

	{
		auto lease = ka.acquire_lease(); /* the next request retries and succeeds */
		CHECK(fp.acquires == 2);
		CHECK(ka.is_active());
	}
	fp.clock += kGraceMs;
	CHECK(wait_for([&] { return fp.releases == 1; }));
	CHECK(!ka.is_active());

	/* A failure while other leases are alive is retried by the next lease, not left unprotected forever. */
	FakePower fp2;
	fp2.fail_first = 1;
	ActiveKeepAwake ka2(grace_opts(), fp2.ops());
	auto first  = ka2.acquire_lease();
	CHECK(!ka2.is_active());
	auto second = ka2.acquire_lease();
	CHECK(ka2.is_active());
	CHECK(fp2.acquires == 2);
	CHECK(ka2.active_requests() == 2u);
}

void test_lease_move_semantics()
{
	FakePower fp;
	ActiveKeepAwake ka(grace_opts(), fp.ops());

	ActiveKeepAwake::Lease empty;
	empty.release(); /* default-constructed lease is inert */
	CHECK(ka.active_requests() == 0u);

	auto a = ka.acquire_lease();
	CHECK(ka.active_requests() == 1u);
	ActiveKeepAwake::Lease b(std::move(a));
	CHECK(ka.active_requests() == 1u); /* ownership moved, not duplicated */
	a.release();                        /* moved-from: no-op */
	CHECK(ka.active_requests() == 1u);

	auto c = ka.acquire_lease();
	CHECK(ka.active_requests() == 2u);
	c = std::move(b); /* assignment releases c's old lease and adopts b's */
	CHECK(ka.active_requests() == 1u);

	c.release();
	CHECK(ka.active_requests() == 0u);
	c.release(); /* idempotent */
	CHECK(ka.active_requests() == 0u);
	CHECK(fp.acquires == 1);
}

void test_shutdown_releases_immediately_and_is_idempotent()
{
	FakePower fp;
	ActiveKeepAwake ka(grace_opts(), fp.ops());
	auto lease = ka.acquire_lease();
	CHECK(ka.is_active());

	ka.shutdown(); /* no grace: released at once even with a live lease and a frozen clock */
	CHECK(fp.releases == 1);
	CHECK(!ka.is_active());
	ka.shutdown();
	CHECK(fp.releases == 1);

	auto late = ka.acquire_lease(); /* after shutdown: inert */
	CHECK(fp.acquires == 1);
	CHECK(!ka.is_active());
	late.release();
	lease.release(); /* a pre-shutdown lease may still end safely */
	CHECK(ka.active_requests() == 0u);
	CHECK(fp.releases == 1);

	/* Shutdown during a pending grace period. */
	FakePower fp2;
	ActiveKeepAwake ka2(grace_opts(), fp2.ops());
	{
		auto l = ka2.acquire_lease();
	}
	CHECK(ka2.is_active());
	ka2.shutdown();
	CHECK(fp2.releases == 1);

	/* The destructor performs the same shutdown. */
	FakePower fp3;
	{
		ActiveKeepAwake ka3(grace_opts(), fp3.ops());
		auto l = ka3.acquire_lease();
	}
	CHECK(fp3.acquires == 1);
	CHECK(fp3.releases == 1);

	/* Never-used instance: shutdown touches nothing. */
	FakePower fp4;
	{
		ActiveKeepAwake ka4(grace_opts(), fp4.ops());
		ka4.shutdown();
	}
	CHECK(fp4.acquires == 0);
	CHECK(fp4.releases == 0);
}

void test_shutdown_racing_inflight_acquire_does_not_leak()
{
	FakePower fp;
	fp.gate_closed = true;
	ActiveKeepAwake ka(grace_opts(), fp.ops());

	std::thread requester([&ka] {
		auto lease = ka.acquire_lease();
	});
	CHECK(wait_for([&] { return fp.in_acquire.load(); }));

	std::thread stopper([&ka] { ka.shutdown(); });
	std::this_thread::sleep_for(std::chrono::milliseconds(30)); /* let shutdown reach the I/O lock */
	fp.gate_closed = false;
	requester.join();
	stopper.join();

	CHECK(fp.acquires == 1);
	CHECK(fp.releases == 1); /* the assertion taken mid-shutdown was released exactly once */
	CHECK(!ka.is_active());
}

} /* namespace */

int main()
{
	test_disabled();
	test_acquire_on_first_lease_and_idle();
	test_concurrent_leases_single_assertion();
	test_grace_hold_without_churn();
	test_release_after_grace_expiry();
	test_acquire_failure_is_nonfatal_and_recovers();
	test_lease_move_semantics();
	test_shutdown_releases_immediately_and_is_idempotent();
	test_shutdown_racing_inflight_acquire_does_not_leak();

	if (g_fail) {
		std::fprintf(stderr, "test_keep_awake: %d failure(s)\n", g_fail);
		return 1;
	}
	std::printf("test_keep_awake: all passed\n");
	return 0;
}
