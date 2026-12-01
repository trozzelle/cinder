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

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace cinder {

struct BatchItem;

inline constexpr uint32_t kKvBlockSize    = 16u;
inline constexpr uint32_t kKvBlockShift   = 4u;
inline constexpr uint32_t kInvalidKvBlock = 0xFFFFFFFFu;
inline constexpr uint64_t kKvHashSeed     = 0x9E3779B97F4A7C15ULL;

enum class KvCacheType : uint8_t {
	F16  = 0,
	Q8_0 = 1,
	Q4_0 = 2,
};

inline const char *kv_cache_type_name(KvCacheType t)
{
	switch (t) {
	case KvCacheType::F16:  return "f16";
	case KvCacheType::Q8_0: return "q8_0";
	case KvCacheType::Q4_0: return "q4_0";
	}
	return "unknown";
}

inline bool kv_type_valid_for_head_dim(KvCacheType t, uint32_t head_dim)
{
	if (head_dim == 0u)
		return false;
	return (t == KvCacheType::F16) || ((head_dim % 32u) == 0u);
}

inline size_t kv_row_bytes(KvCacheType t, uint32_t head_dim)
{
	switch (t) {
	case KvCacheType::F16:  return static_cast<size_t>(head_dim) * sizeof(uint16_t);
	case KvCacheType::Q8_0: return (static_cast<size_t>(head_dim) / 32u) * 34u;
	case KvCacheType::Q4_0: return (static_cast<size_t>(head_dim) / 32u) * 18u;
	}
	return 0u;
}

struct KvPoolConfig {
	uint32_t    max_seq_len    = 0u;
	uint32_t    max_slots      = 1u;
	uint32_t    kv_pool_tokens = 0u; /* 0 = max_slots * max_seq_len */
	KvCacheType kv_type_k      = KvCacheType::F16;
	KvCacheType kv_type_v      = KvCacheType::F16;
};

struct KvPoolStats {
	uint32_t    block_size        = kKvBlockSize;
	uint32_t    total_blocks      = 0u;
	uint32_t    used_blocks       = 0u; /* refcount >= 1 */
	uint32_t    warm_blocks       = 0u; /* refcount == 0, hashed & reclaimable */
	uint32_t    free_blocks       = 0u; /* refcount == 0, unhashed */
	uint64_t    shared_block_hits = 0u;
	uint64_t    block_evictions   = 0u;
	KvCacheType kv_type_k         = KvCacheType::F16;
	KvCacheType kv_type_v         = KvCacheType::F16;
};

uint64_t hash_kv_block(uint64_t parent_hash, const int32_t *tokens_16);

class KvBlockPool {
public:
	KvBlockPool() = default;

	int  init(uint32_t max_slots,
		  uint32_t max_seq_len,
		  uint32_t num_blocks,
		  KvCacheType kv_type_k = KvCacheType::F16,
		  KvCacheType kv_type_v = KvCacheType::F16);
	void reset_all();
	void free_slot(uint32_t slot_id);
	void truncate_slot(uint32_t slot_id, uint32_t keep_blocks);

	int      ensure_slot_blocks(uint32_t slot_id, uint32_t end_pos);
	int      ensure_batch_blocks(const BatchItem *items, uint32_t n_items);
	uint32_t match_and_pin_prefix(uint32_t slot_id, const int32_t *token_ids, uint32_t max_tokens);
	void     commit_full_blocks(uint32_t slot_id,
				    const int32_t *token_ids,
				    uint32_t pos_start,
				    uint32_t n_tokens);

	uint32_t lookup_block(uint32_t slot_id, uint32_t logical_blk) const;
	uint32_t slot_num_blocks(uint32_t slot_id) const;
	uint32_t max_slots() const { return max_slots_; }
	uint32_t max_seq_len() const { return max_seq_len_; }
	uint32_t max_blocks_per_slot() const { return max_blocks_per_slot_; }
	uint32_t total_blocks() const { return num_blocks_; }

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
