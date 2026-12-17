/*
 * Cinder Workstream 6C: engine/keep_awake.h
 *
 * Ref-counted idle-sleep prevention for the HTTP server and the router. Every active request holds a Lease; while at
 * least one Lease is alive (and for grace_ms after the last one ends, so back-to-back requests do not churn the
 * assertion) a macOS IOPMAssertion (kIOPMAssertionTypePreventUserIdleSystemSleep) keeps the machine awake. Idle
 * servers hold nothing. The backend is injectable (KeepAwakeOps) so the policy is testable without touching the OS.
 *
 * Contract:
 *   - Failing to take the assertion is never fatal: a one-line warning is logged once, is_active() stays false and
 *     the request proceeds. The next Lease retries.
 *   - No thread exists until the first Lease is taken on an enabled instance. One timer thread then services grace
 *     expiry; shutdown() (or the destructor) joins it and releases the assertion immediately.
 *   - The instance must outlive every Lease it handed out. A Lease taken after shutdown() is inert.
 *   - Off macOS the default backend cannot take an assertion (acquire fails), so the policy is a no-op.
 */
#ifndef CINDER_ENGINE_KEEP_AWAKE_H
#define CINDER_ENGINE_KEEP_AWAKE_H

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

namespace cinder {

struct KeepAwakeOps {
	/* Takes one power assertion; on success stores its id in out_id. On failure fills *err when non-null. */
	std::function<bool(std::string_view reason, uint32_t &out_id, std::string *err)> acquire;
	std::function<void(uint32_t id)>                                                 release;
	std::function<int64_t()>                                                         now_ms; /* monotonic */
};

struct KeepAwakeOptions {
	bool        enabled  = true;  /* --no-keep-awake sets false */
	uint32_t    grace_ms = 5000u; /* hold the assertion this long after the last active request ends */
	std::string reason   = "Cinder active inference request";
};

class ActiveKeepAwake {
public:
	/* Empty members of `ops` fall back to the platform defaults (IOPMAssertion, steady clock). */
	explicit ActiveKeepAwake(KeepAwakeOptions opts = {}, std::optional<KeepAwakeOps> ops = std::nullopt);
	~ActiveKeepAwake();

	ActiveKeepAwake(const ActiveKeepAwake &)            = delete;
	ActiveKeepAwake &operator=(const ActiveKeepAwake &) = delete;

	/* Move-only RAII handle for one active request; releasing the last one starts the grace period. */
	class Lease {
	public:
		Lease() = default;
		Lease(Lease &&o) noexcept;
		Lease &operator=(Lease &&o) noexcept;
		~Lease();
		Lease(const Lease &)            = delete;
		Lease &operator=(const Lease &) = delete;

		void release(); /* idempotent */

	private:
		friend class ActiveKeepAwake;
		explicit Lease(ActiveKeepAwake *owner) : owner_(owner) {}
		ActiveKeepAwake *owner_ = nullptr;
	};

	/* Counts one active request; takes the assertion when none is held. Never blocks on, or fails because of, the OS. */
	Lease acquire_lease();

	/* Joins the timer thread and releases any held assertion now. Idempotent. */
	void shutdown();

	bool     enabled() const { return opts_.enabled; }
	bool     is_active() const;       /* the assertion is currently held */
	uint32_t active_requests() const; /* leases currently alive */

private:
	void release_lease();
	void ensure_assertion();
	void timer_loop();
	void release_if_due();

	KeepAwakeOptions opts_;
	KeepAwakeOps     ops_;

	/* Lock order: io_mu_ -> mu_. io_mu_ serializes ops_.acquire/ops_.release (never held while waiting on cv_);
	 * mu_ guards the state below and is never held across ops_.acquire/ops_.release. */
	std::mutex              io_mu_;
	mutable std::mutex      mu_;
	std::condition_variable cv_;
	std::thread             timer_;

	uint32_t active_count_         = 0u;
	bool     assertion_held_       = false;
	uint32_t assertion_id_         = 0u;
	bool     has_deadline_         = false;
	int64_t  release_deadline_ms_  = 0;
	bool     stopping_             = false;
	bool     warned_fail_          = false; /* guarded by io_mu_ */
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_KEEP_AWAKE_H */
