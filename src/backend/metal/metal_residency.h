/*
 * Cinder: engine/metal_residency.h
 *
 * Refcounted MTLResidencySet tracker (macOS 15+) for MetalBackend allocations.
 * Ensures aliased/shared MTLBuffers (tied token_embd/lm_head, InputVec slices,
 * shared LoRA A projections, dummy_buf_) stay resident until their last owner
 * releases them, and batches residency commits via commit_if_dirty().
 */
#ifndef CINDER_ENGINE_METAL_RESIDENCY_H
#define CINDER_ENGINE_METAL_RESIDENCY_H

#import <Metal/Metal.h>

#include "backend/metal/quant/metal_quant_ops.h"

#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace cinder {

class MetalResidencyTracker {
public:
	MetalResidencyTracker() = default;
	~MetalResidencyTracker() { shutdown(); }

	MetalResidencyTracker(const MetalResidencyTracker &) = delete;
	MetalResidencyTracker &operator=(const MetalResidencyTracker &) = delete;

	void init(id<MTLDevice> device, id<MTLCommandQueue> queue, const char *label = nullptr);
	void shutdown();

	void track(id<MTLBuffer> buf);
	void untrack(id<MTLBuffer> buf);

	void track_weight(const MetalWeight &w);
	void untrack_weight(const MetalWeight &w);

	void track_expert_weight(const MetalExpertWeight &w);
	void untrack_expert_weight(const MetalExpertWeight &w);

	void commit_if_dirty();

	bool     enabled() const { return enabled_; }
	size_t   tracked_count() const { return refcounts_.size(); }
	uint64_t commit_count() const { return commit_count_; }

private:
	id                                     set_          = nil; /* id<MTLResidencySet> */
	id<MTLCommandQueue>                    queue_        = nil;
	std::unordered_map<const void *, uint32_t> refcounts_;
	bool                                   enabled_      = false;
	bool                                   dirty_        = false;
	uint64_t                               commit_count_ = 0u;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_METAL_RESIDENCY_H */
