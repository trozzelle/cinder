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

#include <algorithm>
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
	F16     = 0,
	Q8_0    = 1,
	Q4_0    = 2,
	BF16    = 3,
	F8_E4M3 = 4,
	TQ4     = 5,
	TQ3     = 6,
};

inline const char *kv_cache_type_name(KvCacheType t)
{
	switch (t) {
	case KvCacheType::F16:     return "f16";
	case KvCacheType::Q8_0:    return "q8_0";
	case KvCacheType::Q4_0:    return "q4_0";
	case KvCacheType::BF16:    return "bf16";
	case KvCacheType::F8_E4M3: return "f8_e4m3";
	case KvCacheType::TQ4:     return "tq4";
	case KvCacheType::TQ3:     return "tq3";
	}
	return "unknown";
}

inline bool kv_type_is_valid(KvCacheType t)
{
	switch (t) {
	case KvCacheType::F16:
	case KvCacheType::Q8_0:
	case KvCacheType::Q4_0:
	case KvCacheType::BF16:
	case KvCacheType::F8_E4M3:
	case KvCacheType::TQ4:
	case KvCacheType::TQ3:
		return true;
	}
	return false;
}

inline bool kv_type_is_rotated(KvCacheType t)
{
	return t == KvCacheType::TQ4 || t == KvCacheType::TQ3;
}

inline bool kv_type_uses_group32(KvCacheType t)
{
	return t == KvCacheType::Q8_0 || t == KvCacheType::Q4_0 ||
	       t == KvCacheType::TQ4 || t == KvCacheType::TQ3;
}

inline bool kv_type_valid_for_head_dim(KvCacheType t, uint32_t head_dim)
{
	if (head_dim == 0u)
		return false;
	switch (t) {
	case KvCacheType::F16:
	case KvCacheType::BF16:
	case KvCacheType::F8_E4M3:
		return true;
	case KvCacheType::Q8_0:
	case KvCacheType::Q4_0:
	case KvCacheType::TQ4:
	case KvCacheType::TQ3:
		return (head_dim % 32u) == 0u;
	}
	return false;
}

inline size_t kv_row_bytes(KvCacheType t, uint32_t head_dim)
{
	switch (t) {
	case KvCacheType::F16:
	case KvCacheType::BF16:
		return static_cast<size_t>(head_dim) * sizeof(uint16_t);
	case KvCacheType::F8_E4M3:
		return static_cast<size_t>(head_dim);
	case KvCacheType::Q8_0:
		return (static_cast<size_t>(head_dim) / 32u) * 34u;
	case KvCacheType::Q4_0:
	case KvCacheType::TQ4:
		return (static_cast<size_t>(head_dim) / 32u) * 18u;
	case KvCacheType::TQ3:
		return (static_cast<size_t>(head_dim) / 32u) * 14u;
	}
	return 0u;
}

/* Live & cached snapshot storage formats for DeltaNet / KDA recurrent state S. */
enum class RecurrentStateFormat : uint8_t {
	Fp32 = 0,
	Bf16 = 1,
	Q8_0 = 2,
};

inline const char *recurrent_state_format_name(RecurrentStateFormat fmt)
{
	switch (fmt) {
	case RecurrentStateFormat::Fp32: return "fp32";
	case RecurrentStateFormat::Bf16: return "bf16";
	case RecurrentStateFormat::Q8_0: return "q8_0";
	}
	return "unknown";
}

inline bool recurrent_state_format_is_valid_live(RecurrentStateFormat fmt)
{
	return fmt == RecurrentStateFormat::Fp32 || fmt == RecurrentStateFormat::Bf16;
}

inline bool recurrent_state_format_is_valid_cached(RecurrentStateFormat fmt)
{
	return fmt == RecurrentStateFormat::Fp32 ||
	       fmt == RecurrentStateFormat::Bf16 ||
	       fmt == RecurrentStateFormat::Q8_0;
}

inline bool recurrent_state_valid_for_elems(RecurrentStateFormat fmt, size_t elems)
{
	if (elems == 0u)
		return false;
	if (fmt == RecurrentStateFormat::Q8_0)
		return (elems % 32u) == 0u;
	return recurrent_state_format_is_valid_cached(fmt);
}

inline size_t recurrent_state_bytes(RecurrentStateFormat fmt, size_t elems)
{
	switch (fmt) {
	case RecurrentStateFormat::Fp32: return elems * sizeof(float);
	case RecurrentStateFormat::Bf16: return elems * sizeof(uint16_t);
	case RecurrentStateFormat::Q8_0: return (elems / 32u) * 34u;
	}
	return 0u;
}

/* TurboQuant block-32 randomized Walsh-Hadamard sign mask & unit-Gaussian Lloyd-Max codebooks. */
inline constexpr uint32_t kTq32SignMask = 0x6A09E667u;
inline constexpr float    kTq32InvSqrt  = 0.17677669529663689f; /* 1 / sqrt(32) */

inline constexpr float kTq4Centroids[16] = {
	-2.7326f, -2.0690f, -1.6180f, -1.2562f,
	-0.9424f, -0.6568f, -0.3881f, -0.1284f,
	+0.1284f, +0.3881f, +0.6568f, +0.9424f,
	+1.2562f, +1.6180f, +2.0690f, +2.7326f,
};

inline constexpr float kTq3Centroids[8] = {
	-2.1519f, -1.3439f, -0.7560f, -0.2451f,
	+0.2451f, +0.7560f, +1.3439f, +2.1519f,
};

/* Byte offset into head-major paged KV pool [num_blocks, n_kv_heads, kKvBlockSize, row_bytes]. */
inline uint64_t kv_pool_row_offset(uint32_t phys_blk,
				   uint32_t kvh,
				   uint32_t off_in_blk,
				   uint32_t n_kv_heads,
				   size_t row_bytes)
{
	return ((static_cast<uint64_t>(phys_blk) * static_cast<uint64_t>(n_kv_heads) +
		 static_cast<uint64_t>(kvh)) *
			static_cast<uint64_t>(kKvBlockSize) +
		static_cast<uint64_t>(off_in_blk)) *
	       static_cast<uint64_t>(row_bytes);
}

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

struct KvPoolConfig {
	uint32_t             max_seq_len         = 0u;
	uint32_t             max_slots           = 1u;
	uint32_t kv_pool_tokens =
		0u; /* initial pool size (0 = max_slots * ceil(max_seq_len / kKvBlockSize) blocks) */
	KvCacheType          kv_type_k           = KvCacheType::F16;
	KvCacheType          kv_type_v           = KvCacheType::F16;
	RecurrentStateFormat live_state_format   = RecurrentStateFormat::Fp32;
	RecurrentStateFormat cached_state_format = RecurrentStateFormat::Fp32;
	uint32_t prefill_chunk = 128u; /* Max tokens per prefill forward call (sizes SWA rings) */
	uint32_t kv_pool_max_tokens = 0u; /* 0 = fixed pool (no dynamic growth) */
};

struct KvPoolStats {
	uint32_t    block_size        = kKvBlockSize;
	uint32_t    total_blocks      = 0u;
	uint32_t initial_blocks = 0u;
	uint32_t max_blocks = 0u;
	uint32_t    used_blocks       = 0u; /* refcount >= 1 */
	uint32_t    warm_blocks       = 0u; /* refcount == 0, hashed & reclaimable */
	uint32_t    free_blocks       = 0u; /* refcount == 0, unhashed */
	uint64_t    shared_block_hits = 0u;
	uint64_t    block_evictions   = 0u;
	uint64_t grow_count = 0u;
	KvCacheType kv_type_k         = KvCacheType::F16;
	KvCacheType kv_type_v         = KvCacheType::F16;
};

uint64_t hash_kv_block(uint64_t parent_hash, const int32_t *tokens_16);

class KvBlockPool {
public:
	KvBlockPool() = default;

	static uint32_t blocks_for_tokens(uint32_t n_tokens)
	{
		if (n_tokens == 0u)
			return 0u;
		return static_cast<uint32_t>(
			(static_cast<uint64_t>(n_tokens) + kKvBlockSize - 1ull) >> kKvBlockShift);
	}

	/*
	 * Compute physical block count for a backend KV pool:
	 *   - kv_pool_tokens > 0: max(1, ceil(kv_pool_tokens / kKvBlockSize))
	 *   - kv_pool_tokens == 0: max_slots * ceil(max_seq_len / kKvBlockSize)
	 *     (every slot gets its own full ceiling of blocks so trailing partial blocks
	 *     never starve concurrent slots). Returns 0 on 32-bit overflow.
	 */
	static uint32_t default_pool_blocks(uint32_t max_slots,
					    uint32_t max_seq_len,
					    uint32_t kv_pool_tokens)
	{
		if (kv_pool_tokens > 0u)
			return std::max<uint32_t>(1u, blocks_for_tokens(kv_pool_tokens));
		const uint64_t total = static_cast<uint64_t>(max_slots) * blocks_for_tokens(max_seq_len);
		if (total == 0u)
			return 1u;
		if (total > 0xFFFFFFFFull)
			return 0u;
		return static_cast<uint32_t>(total);
	}

	/*
	 * Bounded per-slot ring block count for a Sliding Window Attention layer of width
	 * `sliding_window` executing prefill chunks up to `max_chunk_tokens`.
	 *
	 * A chunk writes [pos, pos + chunk) before running attention where query `pos` reads
	 * back to `pos + 1 - W`, spanning at most `W + chunk - 1` consecutive tokens across
	 * 16-token block boundaries (at most ceil((W + chunk - 1) / 16) + 1 blocks). Clamped
	 * to blocks_for_tokens(max_seq_len) so short contexts never over-allocate.
	 */
	static uint32_t swa_ring_blocks_for(uint32_t sliding_window, uint32_t max_seq_len,
	                                    uint32_t max_chunk_tokens)
	{
		if (sliding_window == 0u || max_seq_len == 0u)
			return 0u;
		const uint32_t max_blocks = blocks_for_tokens(max_seq_len);
		const uint64_t chunk = (max_chunk_tokens > 0u) ? max_chunk_tokens : 1ull;
		const uint64_t span = static_cast<uint64_t>(sliding_window) + chunk - 1ull;
		const uint64_t need = (span + kKvBlockSize - 1ull) / kKvBlockSize + 1ull;
		return static_cast<uint32_t>(std::min<uint64_t>(need, max_blocks));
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
