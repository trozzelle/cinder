/*
 * Cinder Stage 2b.3a: engine/prefix_cache.h
 *
 * Bounded LRU host-RAM snapshot cache storing full-attention KV prefix slices
 * and recurrent states (DeltaNet, PLE, QSA, MTP) for hybrid and pure-attention
 * models across single-GPU and dual-GPU execution modes.
 */
#ifndef CINDER_ENGINE_PREFIX_CACHE_H
#define CINDER_ENGINE_PREFIX_CACHE_H

#include "backend.h"
#include "scheduler.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace cinder {

struct PrefixCacheEntry {
	std::vector<int32_t> tokens;
	StateSnapshot        primary_snap;
	StateSnapshot        secondary_snap;

	size_t byte_size() const
	{
		return tokens.size() * sizeof(int32_t) +
		       primary_snap.byte_size() +
		       secondary_snap.byte_size();
	}
};

/*
 * State an entry has to carry before a restoring slot can reuse it. Every entry holds the target's primary snapshot;
 * speculative requests need more:
 *   - Secondary:  a non-empty secondary snapshot (the draft backend, or the second half of a layer split);
 *   - MtpPrimary: a primary snapshot that also holds the MTP block's KV rows and the boundary hidden state, because the
 *                 MTP block lives on the target backend (draft_gpu == target_gpu) and there is no secondary snapshot.
 */
enum class PrefixEntryNeeds : uint8_t {
	Primary    = 0,
	Secondary  = 1,
	MtpPrimary = 2,
};

class PrefixCache {
public:
	PrefixCache(uint32_t max_slots, size_t max_bytes);

	bool enabled() const { return max_slots_ > 0u && max_bytes_ > 0u; }

	/*
	 * Find the longest reusable cached prefix strictly shorter than prompt_ids.size()
	 * (leaving at least 1 uncached token so fresh logits are computed).
	 * Returns an owning shared_ptr to an immutable entry so concurrent insert()/clear()
	 * can never invalidate the caller's handle.
	 * Does not mutate hit/miss telemetry; caller invokes record_hit() once
	 * restore_state_snapshot() succeeds or record_miss() otherwise.
	 *
	 * - Hybrid models (is_hybrid == true): requires exact match of entry.tokens
	 *   against prompt_ids[0..entry.tokens.size()) so recurrent DeltaNet/PLE/MTP
	 *   states match the checkpoint boundary bit-for-bit.
	 * - Pure full-attention models (is_hybrid == false): also allows partial
	 *   prefix matches of length M <= min(entry.tokens.size(), prompt_ids.size() - 1).
	 *
	 * Entries that lack the state `needs` names are skipped, so an older complete entry wins over a longer one that a
	 * target-only turn saved.
	 */
	std::shared_ptr<const PrefixCacheEntry> find_best_match(
		const std::vector<int32_t> &prompt_ids,
		bool is_hybrid,
		uint32_t &out_match_len,
		PrefixEntryNeeds needs = PrefixEntryNeeds::Primary);

	void record_hit(const std::shared_ptr<const PrefixCacheEntry> &entry,
			uint32_t saved_tokens);
	void record_miss();

	/*
	 * Insert or update a snapshot at exact token boundary `tokens`.
	 * Enforces LRU eviction by slot count and byte budget. Re-inserting an existing key keeps the draft state
	 * (secondary snapshot, MTP rows and boundary hidden state of the primary snapshot) the new snapshot lacks.
	 */
	void insert(std::vector<int32_t> tokens,
		    StateSnapshot primary_snap,
		    StateSnapshot secondary_snap);

	void clear();
	PrefixCacheStats stats() const;

private:
	struct Slot {
		std::shared_ptr<const PrefixCacheEntry> entry;
		uint64_t                                last_used_seq = 0u;
		size_t                                  bytes         = 0u;
	};

	mutable std::mutex mu_;
	uint32_t max_slots_ = 0u;
	size_t   max_bytes_ = 0u;
	size_t   cur_bytes_ = 0u;
	uint64_t use_clock_ = 0u;

	uint64_t hits_         = 0u;
	uint64_t misses_       = 0u;
	uint64_t saved_tokens_ = 0u;

	std::vector<Slot> entries_;

	void evict_if_needed();
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_PREFIX_CACHE_H */
