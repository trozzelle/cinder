/*
 * Cinder CLI: src/cli/cinder_power.cpp
 */

#include "cli/cinder_power.h"

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/pwr_mgt/IOPMLib.h>
#endif

namespace cinder::cli {

KeepAwakeGuard::~KeepAwakeGuard()
{
	release();
}

bool KeepAwakeGuard::acquire(std::string_view reason, std::string *err)
{
	release();

#ifdef __APPLE__
	const std::string text = reason.empty() ? std::string("Cinder inference workload") : std::string(reason);
	CFStringRef cf_reason = CFStringCreateWithBytes(
		kCFAllocatorDefault,
		reinterpret_cast<const UInt8 *>(text.data()),
		static_cast<CFIndex>(text.size()),
		kCFStringEncodingUTF8,
		false);
	if (!cf_reason) {
		if (err)
			*err = "failed to allocate CFString for power assertion";
		return false;
	}

	IOPMAssertionID id = 0;
	const IOReturn rc = IOPMAssertionCreateWithName(
		kIOPMAssertionTypePreventUserIdleSystemSleep,
		kIOPMAssertionLevelOn,
		cf_reason,
		&id);
	CFRelease(cf_reason);

	if (rc != kIOReturnSuccess) {
		if (err)
			*err = "IOPMAssertionCreateWithName failed (code " + std::to_string(static_cast<int>(rc)) + ")";
		return false;
	}

	assertion_id_ = static_cast<uint32_t>(id);
	active_       = true;
	return true;
#else
	(void)reason;
	if (err)
		*err = "idle-sleep prevention is only supported on macOS";
	return false;
#endif
}

void KeepAwakeGuard::release()
{
	if (!active_)
		return;
#ifdef __APPLE__
	(void)IOPMAssertionRelease(static_cast<IOPMAssertionID>(assertion_id_));
#endif
	assertion_id_ = 0u;
	active_       = false;
}

} /* namespace cinder::cli */
