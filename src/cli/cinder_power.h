/*
 * Cinder CLI: src/cli/cinder_power.h
 *
 * RAII macOS idle-sleep prevention guard (IOPMAssertion) for long-running
 * benchmarks and serving sessions.
 */
#ifndef CINDER_CLI_POWER_H
#define CINDER_CLI_POWER_H

#include <cstdint>
#include <string>
#include <string_view>

namespace cinder::cli {

class KeepAwakeGuard {
public:
	KeepAwakeGuard() = default;
	~KeepAwakeGuard();

	KeepAwakeGuard(const KeepAwakeGuard &)            = delete;
	KeepAwakeGuard &operator=(const KeepAwakeGuard &) = delete;

	/* Acquires kIOPMAssertionTypePreventUserIdleSystemSleep on macOS.
	 * Returns true if active; returns false and populates err on failure (non-fatal). */
	bool acquire(std::string_view reason, std::string *err = nullptr);
	void release();
	bool active() const { return active_; }

private:
	uint32_t assertion_id_ = 0u;
	bool     active_       = false;
};

} /* namespace cinder::cli */

#endif /* CINDER_CLI_POWER_H */
