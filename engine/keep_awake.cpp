/*
 * Cinder Workstream 6C: engine/keep_awake.cpp
 */
#include "keep_awake.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/pwr_mgt/IOPMLib.h>
#endif

namespace cinder
{

namespace
{

/* An injected clock need not be tied to real time, so a pending deadline is re-read at least this often. */
constexpr int64_t kMaxWaitSliceMs = 50;

int64_t steady_now_ms()
{
	using namespace std::chrono;
	return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

bool default_acquire(std::string_view reason, uint32_t &out_id, std::string *err)
{
#ifdef __APPLE__
	CFStringRef cf_reason = CFStringCreateWithBytes(
		kCFAllocatorDefault, reinterpret_cast<const UInt8 *>(reason.data()),
		static_cast<CFIndex>(reason.size()), kCFStringEncodingUTF8, false);
	if (!cf_reason) {
		if (err)
			*err = "failed to allocate CFString for power assertion";
		return false;
	}

	IOPMAssertionID id = 0;
	const IOReturn rc =
		IOPMAssertionCreateWithName(kIOPMAssertionTypePreventUserIdleSystemSleep,
	                                    kIOPMAssertionLevelOn, cf_reason, &id);
	CFRelease(cf_reason);

	if (rc != kIOReturnSuccess) {
		if (err)
			*err = "IOPMAssertionCreateWithName failed (code " +
			       std::to_string(static_cast<int>(rc)) + ")";
		return false;
	}
	out_id = static_cast<uint32_t>(id);
	return true;
#else
	(void)reason;
	(void)out_id;
	if (err)
		*err = "idle-sleep prevention is only supported on macOS";
	return false;
#endif
}

void default_release(uint32_t id)
{
#ifdef __APPLE__
	(void)IOPMAssertionRelease(static_cast<IOPMAssertionID>(id));
#else
	(void)id;
#endif
}

} /* namespace */

ActiveKeepAwake::ActiveKeepAwake(KeepAwakeOptions opts, std::optional<KeepAwakeOps> ops)
    : opts_(std::move(opts))
{
	ops_.acquire = default_acquire;
	ops_.release = default_release;
	ops_.now_ms = steady_now_ms;
	if (ops) {
		if (ops->acquire)
			ops_.acquire = std::move(ops->acquire);
		if (ops->release)
			ops_.release = std::move(ops->release);
		if (ops->now_ms)
			ops_.now_ms = std::move(ops->now_ms);
	}
	if (opts_.reason.empty())
		opts_.reason = KeepAwakeOptions{}.reason;
}

ActiveKeepAwake::~ActiveKeepAwake()
{
	shutdown();
}

ActiveKeepAwake::Lease::Lease(Lease &&o) noexcept : owner_(std::exchange(o.owner_, nullptr)) {}

ActiveKeepAwake::Lease &ActiveKeepAwake::Lease::operator=(Lease &&o) noexcept
{
	if (this != &o) {
		release();
		owner_ = std::exchange(o.owner_, nullptr);
	}
	return *this;
}

ActiveKeepAwake::Lease::~Lease()
{
	release();
}

void ActiveKeepAwake::Lease::release()
{
	if (ActiveKeepAwake *owner = std::exchange(owner_, nullptr))
		owner->release_lease();
}

ActiveKeepAwake::Lease ActiveKeepAwake::acquire_lease()
{
	if (!opts_.enabled)
		return Lease();
	{
		std::lock_guard<std::mutex> lk(mu_);
		if (stopping_)
			return Lease();
		if (!timer_.joinable())
			timer_ = std::thread([this] { timer_loop(); });
		++active_count_;
		has_deadline_ =
			false; /* a pending grace period is cancelled; the held assertion carries over */
		if (assertion_held_)
			return Lease(this);
	}
	ensure_assertion();
	return Lease(this);
}

void ActiveKeepAwake::release_lease()
{
	std::lock_guard<std::mutex> lk(mu_);
	if (active_count_ == 0u)
		return;
	if (--active_count_ == 0u && !stopping_) {
		release_deadline_ms_ = ops_.now_ms() + static_cast<int64_t>(opts_.grace_ms);
		has_deadline_ = true;
		cv_.notify_all();
	}
}

void ActiveKeepAwake::ensure_assertion()
{
	std::lock_guard<std::mutex> io(io_mu_);
	{
		std::lock_guard<std::mutex> lk(mu_);
		if (assertion_held_ || stopping_ || active_count_ == 0u)
			return;
	}

	uint32_t id = 0u;
	std::string err;
	if (!ops_.acquire(opts_.reason, id, &err)) {
		if (!warned_fail_) {
			warned_fail_ = true;
			std::fprintf(stderr,
			             "cinder: warning: could not prevent idle sleep (%s); "
			             "continuing without it\n",
			             err.empty() ? "unknown error" : err.c_str());
		}
		return;
	}

	{
		std::lock_guard<std::mutex> lk(mu_);
		if (!stopping_) {
			assertion_held_ = true;
			assertion_id_ = id;
			return;
		}
	}
	ops_.release(id); /* shutdown() raced the acquire: do not leak the new assertion */
}

void ActiveKeepAwake::release_if_due()
{
	std::lock_guard<std::mutex> io(io_mu_);
	std::unique_lock<std::mutex> lk(mu_);
	const bool due = stopping_ || (active_count_ == 0u && has_deadline_ &&
	                               ops_.now_ms() >= release_deadline_ms_);
	if (!due)
		return;
	has_deadline_ = false;
	if (!assertion_held_)
		return;
	const uint32_t id = assertion_id_;
	assertion_held_ = false;
	assertion_id_ = 0u;
	lk.unlock();
	ops_.release(id);
}

void ActiveKeepAwake::timer_loop()
{
	std::unique_lock<std::mutex> lk(mu_);
	while (!stopping_) {
		if (!has_deadline_ || active_count_ != 0u) {
			cv_.wait(lk);
			continue;
		}
		const int64_t remaining = release_deadline_ms_ - ops_.now_ms();
		if (remaining > 0) {
			cv_.wait_for(lk, std::chrono::milliseconds(
						 std::min(remaining, kMaxWaitSliceMs)));
			continue;
		}
		lk.unlock();
		release_if_due();
		lk.lock();
	}
}

void ActiveKeepAwake::shutdown()
{
	std::thread t;
	{
		std::lock_guard<std::mutex> lk(mu_);
		stopping_ = true;
		t = std::move(timer_);
		cv_.notify_all();
	}
	if (t.joinable())
		t.join();
	release_if_due(); /* stopping_ is set: releases whatever is still held */
}

bool ActiveKeepAwake::is_active() const
{
	std::lock_guard<std::mutex> lk(mu_);
	return assertion_held_;
}

uint32_t ActiveKeepAwake::active_requests() const
{
	std::lock_guard<std::mutex> lk(mu_);
	return active_count_;
}

} /* namespace cinder */
