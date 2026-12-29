/*
 * Cinder Stage 2b.4: engine/kv_block_pool.h
 *
 * Standalone zero-GPU-dependency paged KV block allocator supporting:
 *   - Fixed 16-token physical blocks (kKvBlockSize = 16)
 *   - Independent K/V quantization formats (F16, Q8_0, Q4_0)
 *   - Content-addressed immutable full-block Copy-on-Write (CoW) prefix sharing
 *     via SplitMix64 hash chains with exact 16-token collision verification
 *   - O(1) intrusive doubly-linked LRU eviction over Warm (refcount == 0, hashed) blocks
 *   - Atomic multi-slot batch reservation (-ENOSPC with zero partial mutation)
 *   - Per-slot dirty block-table ranges for minimal GPU block-table uploads
 */
#ifndef CINDER_ENGINE_KV_BLOCK_POOL_H
#define CINDER_ENGINE_KV_BLOCK_POOL_H

#include "core/kv_types.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace cinder {

struct BatchItem;

/* Deterministic block-32 Randomized Walsh-Hadamard Transform (n must be a multiple of 32). */
void kv_rht32_forward(float *v, uint32_t n);
void kv_rht32_inverse(float *v, uint32_t n);

/* Reference CPU quantization & attention row primitives for all 7 KvCacheType formats. */
void  quantize_kv_row(KvCacheType t, const float *src, uint8_t *dst, uint32_t hd);
void  dequantize_kv_row(KvCacheType t, const uint8_t *row, float *dst, uint32_t hd);
float dot_kv_row(KvCacheType t, const uint8_t *row, const float *q, uint32_t hd);
void  axpy_kv_row(KvCacheType t, const uint8_t *row, float w, float *acc, uint32_t hd);
float dot_kv_row_rotated(KvCacheType t, const uint8_t *row, const float *q_rot, uint32_t hd);
void  axpy_kv_row_rotated(KvCacheType t, const uint8_t *row, float w, float *acc_rot, uint32_t hd);

uint64_t hash_kv_block(uint64_t parent_hash, const int32_t *tokens_16);

class KvBlockPool {
public:
	KvBlockPool() = default;

	static uint32_t blocks_for_tokens(uint32_t n_tokens)
	{
		return kv_blocks_for_tokens(n_tokens);
	}

	static uint32_t default_pool_blocks(uint32_t max_slots,
					    uint32_t max_seq_len,
					    uint32_t kv_pool_tokens)
	{
		return kv_default_pool_blocks(max_slots, max_seq_len, kv_pool_tokens);
	}

	static uint32_t swa_ring_blocks_for(uint32_t sliding_window, uint32_t max_seq_len,
	                                    uint32_t max_chunk_tokens)
	{
		return kv_swa_ring_blocks_for(sliding_window, max_seq_len, max_chunk_tokens);
	}

	int init(uint32_t max_slots, uint32_t max_seq_len, uint32_t num_blocks,
	         KvCacheType kv_type_k = KvCacheType::F16, KvCacheType kv_type_v = KvCacheType::F16,
	         uint32_t max_blocks = 0u);
	int grow(uint32_t new_num_blocks);
	void clamp_max_blocks(uint32_t new_max_blocks);
	void reset_all();
	void free_slot(uint32_t slot_id);
	void truncate_slot(uint32_t slot_id, uint32_t keep_blocks);

	int      ensure_slot_blocks(uint32_t slot_id, uint32_t end_pos);
	bool     can_ensure_batch_blocks(const BatchItem *items, uint32_t n_items) const;
	int      ensure_batch_blocks(const BatchItem *items, uint32_t n_items);

	/*
	 * Atomically prepare slot_id for restoring a snapshot of length `copy_seq` while
	 * preserving pinned CoW blocks [0 .. skip_kv_blocks):
	 *   - Validates slot_id, copy_seq <= max_seq_len_, skip_kv_blocks <= slot_num_blocks(slot_id),
	 *     and skip_kv_blocks * kKvBlockSize <= copy_seq (-EINVAL with zero mutation).
	 *   - Verifies upfront that avail_blocks() plus slot_id's exclusive (refcount == 1) blocks
	 *     in [skip_kv_blocks .. cur_blks) can satisfy [skip_kv_blocks .. need_blks) (-ENOSPC
	 *     with zero mutation).
	 *   - Releases [skip_kv_blocks .. cur_blks) so pre-existing shared/hashed blocks are never
	 *     overwritten in-place, then allocates fresh private (unhashed, refcount == 1) blocks
	 *     for [skip_kv_blocks .. need_blks).
	 */
	int      prepare_restore_blocks(uint32_t slot_id,
					uint32_t skip_kv_blocks,
					uint32_t copy_seq);

	/*
	 * Read-only count of currently resident (Active or Warm) full 16-token prefix
	 * blocks matching token_ids[0 .. max_tokens). Performs no refcount or LRU mutation.
	 */
	uint32_t count_matching_prefix_blocks(const int32_t *token_ids, uint32_t max_tokens) const;

	/*
	 * Replaces slot_id's block table with the longest matching prefix of full 16-token
	 * blocks in token_ids[0 .. max_tokens). Always frees any pre-existing blocks on slot_id
	 * (including when max_tokens == 0); returns matched tokens (multiple of kKvBlockSize).
	 */
	uint32_t match_and_pin_prefix(uint32_t slot_id, const int32_t *token_ids, uint32_t max_tokens);

	/*
	 * Seal completed 16-token blocks covered by [pos_start, pos_start + n_tokens) as
	 * immutable content-addressed CoW blocks (deduplicating against existing Active/Warm
	 * blocks with identical token history).
	 *
	 * IMPORTANT CONTRACT: `all_token_ids` MUST point to position 0 of slot_id's full token
	 * history (length >= pos_start + n_tokens), NOT a slice starting at `pos_start`.
	 */
	void     commit_full_blocks(uint32_t slot_id,
				    const int32_t *all_token_ids,
				    uint32_t pos_start,
				    uint32_t n_tokens);

	uint32_t lookup_block(uint32_t slot_id, uint32_t logical_blk) const;
	bool     is_block_writable(uint32_t slot_id, uint32_t logical_blk) const;
	uint32_t slot_num_blocks(uint32_t slot_id) const;
	uint32_t avail_blocks() const { return static_cast<uint32_t>(free_list_.size()) + warm_blocks_; }
	uint32_t max_slots() const { return max_slots_; }
	uint32_t max_seq_len() const { return max_seq_len_; }
	uint32_t max_blocks_per_slot() const { return max_blocks_per_slot_; }
	uint32_t total_blocks() const { return num_blocks_; }
	uint32_t initial_blocks() const
	{
		return initial_blocks_;
	}
	uint32_t max_blocks() const
	{
		return max_blocks_;
	}
	uint64_t grow_count() const
	{
		return grow_count_;
	}

	const uint32_t *block_table_data() const { return block_tables_.data(); }
	size_t          block_table_count() const { return block_tables_.size(); }

	bool any_dirty() const { return any_dirty_; }
	bool slot_dirty_range(uint32_t slot_id, uint32_t &lo_out, uint32_t &hi_out) const;
	void clear_dirty();

	KvPoolStats stats() const;

private:
	struct BlockMeta {
		uint32_t refcount    = 0u;
		bool     hashed      = false;
		bool     in_warm     = false;
		uint64_t parent_hash = 0u;
		uint64_t prefix_hash = 0u;
		std::array<int32_t, kKvBlockSize> tokens{};
		uint32_t lru_prev = kInvalidKvBlock;
		uint32_t lru_next = kInvalidKvBlock;
	};

	struct DirtyRange {
		uint32_t lo = 0xFFFFFFFFu;
		uint32_t hi = 0u;
	};

	uint32_t    max_slots_           = 0u;
	uint32_t    max_seq_len_         = 0u;
	uint32_t    max_blocks_per_slot_ = 0u;
	uint32_t    num_blocks_          = 0u;
	uint32_t initial_blocks_ = 0u;
	uint32_t max_blocks_ = 0u;
	uint64_t grow_count_ = 0u;
	KvCacheType kv_type_k_           = KvCacheType::F16;
	KvCacheType kv_type_v_           = KvCacheType::F16;

	std::vector<uint32_t>   block_tables_;
	std::vector<uint32_t>   slot_num_blocks_;
	std::vector<DirtyRange> slot_dirty_;
	bool                    any_dirty_ = false;

	std::vector<BlockMeta>  meta_;
	std::vector<uint32_t>   free_list_;
	uint32_t                warm_head_   = kInvalidKvBlock; /* LRU eviction end */
	uint32_t                warm_tail_   = kInvalidKvBlock; /* MRU insertion end */
	uint32_t                used_blocks_ = 0u;
	uint32_t                warm_blocks_ = 0u;
	uint64_t                shared_hits_ = 0u;
	uint64_t                evictions_   = 0u;
	std::unordered_map<uint64_t, uint32_t> hash_to_block_;

	void     mark_dirty(uint32_t slot_id, uint32_t logical_blk);
	void     warm_push_mru(uint32_t phys);
	void     warm_remove(uint32_t phys);
	uint32_t alloc_one_block();
	void     release_one_block(uint32_t phys);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_KV_BLOCK_POOL_H */
