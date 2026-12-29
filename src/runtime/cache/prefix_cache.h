/*
 * Cinder Stage 2b.3a / Tier 1B: engine/prefix_cache.h
 *
 * Bounded LRU host-RAM snapshot cache with optional persistent SSD tier
 * (PrefixDiskStore) storing full-attention KV prefix slices and recurrent
 * states (DeltaNet, PLE, QSA, DSA, MTP, Inkling2) across single-GPU and
 * dual-GPU execution modes.
 */
#ifndef CINDER_ENGINE_PREFIX_CACHE_H
#define CINDER_ENGINE_PREFIX_CACHE_H

#include "backend/common/backend.h"
#include "runtime/cache/prefix_disk_store.h"
#include "runtime/scheduler/scheduler.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace cinder {

struct PrefixCacheEntry {
	std::vector<int32_t> tokens;
	StateSnapshot        primary_snap;
	StateSnapshot        secondary_snap;
	bool                 promoted_from_disk = false;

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

enum class PrefixCandidateSource : uint8_t {
	None = 0,
	VramCow = 1,
	Retained = 2,
	Ram = 3,
	Disk = 4,
};

struct PrefixSelectionInputs {
	uint32_t vram_matched_len = 0u;
	std::shared_ptr<const PrefixCacheEntry> retained_entry;
	uint32_t retained_match_len = 0u;
	uint32_t (*snap_match_len)(const void *ctx, uint32_t raw_len, bool is_hybrid) = nullptr;
	const void *snap_ctx = nullptr;
};

struct PrefixSelectionResult {
	PrefixCandidateSource source = PrefixCandidateSource::None;
	std::shared_ptr<const PrefixCacheEntry> entry;
	uint32_t match_len = 0u;
};

struct PrefixCacheConfig {
	uint32_t         max_slots             = 4u;
	size_t           max_bytes             = 4096ull * 1024ull * 1024ull;
	uint32_t         history_spacing       = 512u; /* min token gap to keep superseded checkpoints on SSD; 0 = keep all */
	uint32_t         min_cold_match_tokens = 16u;  /* min partial-match length / gain over RAM before loading from SSD */
	bool             is_hybrid             = false; /* hybrid models require exact key matches (never supersede short anchors) */
	PrefixDiskConfig disk;
};

class PrefixCache {
public:
	PrefixCache(uint32_t max_slots, size_t max_bytes);
	explicit PrefixCache(const PrefixCacheConfig &cfg, std::string *disk_err = nullptr);

	bool enabled() const { return max_slots_ > 0u && max_bytes_ > 0u; }
	bool disk_enabled() const { return disk_ && disk_->is_open(); }

	/*
	 * Zero-I/O query returning the longest reusable prefix length currently
	 * available across RAM and the cold SSD index (strictly < prompt_ids.size()).
	 */
	uint32_t peek_best_match_len(const std::vector<int32_t> &prompt_ids,
				     bool is_hybrid,
				     PrefixEntryNeeds needs = PrefixEntryNeeds::Primary) const;

	/*
	 * Find the longest reusable cached prefix strictly shorter than prompt_ids.size()
	 * (leaving at least 1 uncached token so fresh logits are computed).
	 * Checks RAM first and falls back to the cold SSD index (promoting cold hits
	 * into RAM). Returns an owning shared_ptr to an immutable entry so concurrent
	 * insert()/clear() can never invalidate the caller's handle.
	 * Does not mutate hit/miss telemetry; caller invokes record_hit() once
	 * restore_state_snapshot() succeeds or record_miss() otherwise.
	 *
	 * - Hybrid models (is_hybrid == true): requires exact match of entry.tokens
	 *   against prompt_ids[0..entry.tokens.size()) so recurrent DeltaNet/PLE/MTP
	 *   states match the checkpoint boundary bit-for-bit.
	 * - Pure full-attention models (is_hybrid == false): also allows partial
	 *   prefix matches of length M <= min(entry.tokens.size(), prompt_ids.size() - 1).
	 *
	 * Entries (RAM or SSD) that lack the state `needs` names are skipped, so an older complete entry wins over a
	 * longer one that a target-only turn saved.
	 */
	/*
	 * Rank all available prefix candidates (in-VRAM CoW, slot-retained snapshot,
	 * host RAM, and cold SSD index) under optional boundary snapping before
	 * issuing any SSD read (`disk_->get()`). Cold SSD candidates are promoted
	 * only when their effective snapped length strictly beats every non-disk
	 * candidate and satisfies `min_cold_match_tokens`. On tie, RAM wins over
	 * Retained and Disk, and VRAM CoW wins when no candidate strictly beats
	 * `vram_matched_len`. Falls back to the best non-disk candidate if cold
	 * loads fail.
	 */
	PrefixSelectionResult
	select_best_candidate(const std::vector<int32_t> &prompt_ids, bool is_hybrid,
	                      PrefixEntryNeeds needs = PrefixEntryNeeds::Primary,
	                      const PrefixSelectionInputs &in = {});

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
	 * Enforces LRU eviction by slot count and byte budget; evicted dirty
	 * entries are spilled to SSD if disk caching is enabled and not superseded.
	 * Re-inserting an existing key keeps the draft state (secondary snapshot, MTP rows and boundary hidden state
	 * of the primary snapshot) the new snapshot lacks.
	 */
	bool insert(std::vector<int32_t> tokens, StateSnapshot primary_snap,
	            StateSnapshot secondary_snap,
	            std::shared_ptr<const PrefixCacheEntry> *out_entry = nullptr);

	/*
	 * Zero-copy overload taking a caller-owned entry. On success the cache
	 * takes shared ownership (and sets *out_entry if non-null). On failure
	 * (disabled or exceeds max_bytes), `entry` is left unmodified so the
	 * caller can retain it directly without duplicating buffers.
	 */
	bool insert(std::shared_ptr<PrefixCacheEntry> entry,
	            std::shared_ptr<const PrefixCacheEntry> *out_entry = nullptr);

	/*
	 * Persist dirty non-superseded RAM entries to SSD (most-recently-used /
	 * longest first) within `deadline_ms` (0 = unlimited). Also refreshes
	 * mtime on clean RAM entries' backing files. Returns entries written.
	 */
	size_t flush_to_disk(uint32_t deadline_ms = 5000u);

	/* Clear RAM entries; optionally also remove .cpx files in the active SSD namespace. */
	void clear(bool include_disk = false);
	PrefixCacheStats stats() const;

private:
	struct Slot {
		std::shared_ptr<const PrefixCacheEntry> entry;
		uint64_t                                last_used_seq = 0u;
		size_t                                  bytes         = 0u;
		bool                                    dirty         = true;
		bool                                    disk_hit_pending = false;
	};

	mutable std::mutex mu_;
	uint32_t max_slots_             = 0u;
	size_t   max_bytes_             = 0u;
	uint32_t history_spacing_       = 512u;
	uint32_t min_cold_match_tokens_ = 16u;
	bool     is_hybrid_             = false;
	size_t   cur_bytes_             = 0u;
	uint64_t use_clock_             = 0u;
	uint64_t clear_gen_             = 0u;
	uint64_t clear_disk_gen_        = 0u;

	uint64_t hits_         = 0u;
	uint64_t misses_       = 0u;
	uint64_t saved_tokens_ = 0u;
	uint64_t disk_hits_    = 0u;

	std::vector<Slot>                entries_;
	std::unique_ptr<PrefixDiskStore> disk_;
	std::vector<ColdIndexEntry>      cold_index_;

	uint32_t find_best_ram_locked(const std::vector<int32_t> &prompt_ids, bool is_hybrid,
	                              PrefixEntryNeeds needs, size_t max_usable,
	                              const PrefixSelectionInputs &in,
	                              std::shared_ptr<const PrefixCacheEntry> &out_entry) const;
	void evict_if_needed_locked(std::vector<std::shared_ptr<const PrefixCacheEntry>> &dirty_victims);
	bool is_superseded_locked(const std::vector<int32_t> &tokens,
				  bool has_secondary,
				  bool has_mtp_primary,
				  const PrefixCacheEntry *self_ptr,
				  bool persisted_only) const;
	const ColdIndexEntry *find_cold_exact_locked(const std::vector<int32_t> &tokens) const;
	bool cold_has_filename_locked(const std::string &filename) const;
	void upsert_cold_index_locked(const ColdIndexEntry &meta);
	void erase_cold_filenames_locked(const std::vector<std::string> &filenames);
	void spill_victims(const std::vector<std::shared_ptr<const PrefixCacheEntry>> &victims,
			   uint64_t start_disk_gen);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_PREFIX_CACHE_H */
