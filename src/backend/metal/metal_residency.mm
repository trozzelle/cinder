/*
 * Cinder: engine/metal_residency.mm
 *
 * Refcounted MTLResidencySet tracker (-fno-objc-arc, explicit retain/release).
 */
#include "backend/metal/metal_residency.h"

#import <Foundation/Foundation.h>

#include <cstdlib>
#include <cstring>

namespace cinder {

void MetalResidencyTracker::init(id<MTLDevice> device,
				 id<MTLCommandQueue> queue,
				 const char *label)
{
	shutdown();
	commit_count_ = 0u;

	const char *no_res = std::getenv("CINDER_NO_METAL_RESIDENCY");
	if (no_res && no_res[0] != '\0' && std::strcmp(no_res, "0") != 0)
		return;

	if (device == nil || queue == nil)
		return;

	@autoreleasepool {
		if (@available(macOS 15.0, *)) {
			if (![device respondsToSelector:@selector(newResidencySetWithDescriptor:error:)] ||
			    ![queue respondsToSelector:@selector(addResidencySet:)]) {
				return;
			}
			MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
			if (desc == nil)
				return;
			desc.initialCapacity = 256u;
			if (label && label[0] != '\0') {
				NSString *ns_label = [NSString stringWithUTF8String:label];
				if (ns_label != nil)
					desc.label = ns_label;
			}
			NSError *err = nil;
			id<MTLResidencySet> set =
				[device newResidencySetWithDescriptor:desc error:&err];
			[desc release];
			if (set == nil)
				return;

			[queue addResidencySet:set];
			[set requestResidency];
			set_     = set;
			queue_   = [queue retain];
			enabled_ = true;
			dirty_   = false;
		}
	}
}

void MetalResidencyTracker::shutdown()
{
	@autoreleasepool {
		if (set_ != nil) {
			if (@available(macOS 15.0, *)) {
				id<MTLResidencySet> set = static_cast<id<MTLResidencySet>>(set_);
				[set endResidency];
				if (queue_ != nil &&
				    [queue_ respondsToSelector:@selector(removeResidencySet:)]) {
					[queue_ removeResidencySet:set];
				}
				[set removeAllAllocations];
				[set commit];
			}
			[set_ release];
			set_ = nil;
		}
		if (queue_ != nil) {
			[queue_ release];
			queue_ = nil;
		}
	}
	refcounts_.clear();
	dirty_   = false;
	enabled_ = false;
}

void MetalResidencyTracker::track(id<MTLBuffer> buf)
{
	if (!enabled_ || set_ == nil || buf == nil)
		return;
	const void *key = static_cast<const void *>(buf);
	uint32_t   &rc  = refcounts_[key];
	rc++;
	if (rc == 1u) {
		if (@available(macOS 15.0, *)) {
			[static_cast<id<MTLResidencySet>>(set_) addAllocation:buf];
		}
		dirty_ = true;
	}
}

void MetalResidencyTracker::untrack(id<MTLBuffer> buf)
{
	if (!enabled_ || set_ == nil || buf == nil)
		return;
	const void *key = static_cast<const void *>(buf);
	auto        it  = refcounts_.find(key);
	if (it == refcounts_.end())
		return;
	if (--it->second == 0u) {
		refcounts_.erase(it);
		if (@available(macOS 15.0, *)) {
			[static_cast<id<MTLResidencySet>>(set_) removeAllocation:buf];
		}
		dirty_ = true;
	}
}

void MetalResidencyTracker::track_weight(const MetalWeight &w)
{
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		track(w.bufs[p]);
}

void MetalResidencyTracker::untrack_weight(const MetalWeight &w)
{
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		untrack(w.bufs[p]);
}

void MetalResidencyTracker::track_expert_weight(const MetalExpertWeight &w)
{
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		track(w.bufs[p]);
}

void MetalResidencyTracker::untrack_expert_weight(const MetalExpertWeight &w)
{
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		untrack(w.bufs[p]);
}

void MetalResidencyTracker::commit_if_dirty()
{
	if (!enabled_ || !dirty_ || set_ == nil)
		return;
	if (@available(macOS 15.0, *)) {
		[static_cast<id<MTLResidencySet>>(set_) commit];
	}
	commit_count_++;
	dirty_ = false;
}

} /* namespace cinder */
