/*
 * Cinder Stage 2b.4: tests/test_engine_kv_pool.cpp
 *
 * Unit & integration tests for:
 *   - Standalone KvBlockPool (alloc/free/dirty ranges, CoW prefix sharing,
 *     exact 16-token collision verification, warm LRU eviction, concurrent
 *     block deduplication, atomic batch -ENOSPC reservation)
 *   - CpuRefBackend paged KV & F16/Q8_0/Q4_0/mixed quantization oracle
 */

#include "backend.h"
#include "kv_block_pool.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

void test_pool_basic_alloc_and_free()
{
	KvBlockPool pool;
	CHECK(pool.init(0u, 64u, 8u) == -EINVAL, "init max_slots==0");
	CHECK(pool.init(kMaxBatchSlots + 1u, 64u, 8u) == -EINVAL, "init max_slots>max");
	CHECK(pool.init(4u, 0u, 8u) == -EINVAL, "init max_seq==0");
	CHECK(pool.init(4u, 64u, 0u) == -EINVAL, "init num_blocks==0");

	CHECK(pool.init(4u, 64u, 8u, KvCacheType::Q8_0, KvCacheType::Q4_0) == 0, "pool init");
	CHECK(pool.max_slots() == 4u && pool.max_seq_len() == 64u &&
	      pool.max_blocks_per_slot() == 4u && pool.total_blocks() == 8u,
	      "pool geometry");
	CHECK(!pool.any_dirty(), "clean after init");
	CHECK(pool.stats().free_blocks == 8u && pool.stats().used_blocks == 0u &&
	      pool.stats().warm_blocks == 0u &&
	      pool.stats().kv_type_k == KvCacheType::Q8_0 &&
	      pool.stats().kv_type_v == KvCacheType::Q4_0, "initial stats");

	CHECK(pool.ensure_slot_blocks(0u, 1u) == 0, "alloc first block");
	CHECK(pool.slot_num_blocks(0u) == 1u, "slot 0 has 1 block");
	CHECK(pool.lookup_block(0u, 0u) != kInvalidKvBlock, "blk 0 valid");
	CHECK(pool.lookup_block(0u, 1u) == kInvalidKvBlock, "blk 1 invalid");
	CHECK(pool.any_dirty(), "dirty after alloc");
	uint32_t lo = 0u, hi = 0u;
	CHECK(pool.slot_dirty_range(0u, lo, hi) && lo == 0u && hi == 1u, "dirty range [0,1)");
	CHECK(!pool.slot_dirty_range(1u, lo, hi), "slot 1 not dirty");

	pool.clear_dirty();
	CHECK(!pool.any_dirty(), "clean after clear_dirty");

	CHECK(pool.ensure_slot_blocks(0u, 16u) == 0, "stay within block 0");
	CHECK(pool.slot_num_blocks(0u) == 1u, "still 1 block");
	CHECK(!pool.any_dirty(), "no extra alloc -> not dirty");

	CHECK(pool.ensure_slot_blocks(0u, 17u) == 0, "alloc 2nd block");
	CHECK(pool.slot_num_blocks(0u) == 2u, "slot 0 has 2 blocks");
	CHECK(pool.any_dirty(), "dirty after 2nd block");
	CHECK(pool.slot_dirty_range(0u, lo, hi) && lo == 1u && hi == 2u, "dirty range [1,2)");

	pool.free_slot(0u);
	CHECK(pool.slot_num_blocks(0u) == 0u, "slot 0 freed");
	CHECK(pool.lookup_block(0u, 0u) == kInvalidKvBlock, "blk 0 invalidated");
	const auto st = pool.stats();
	CHECK(st.free_blocks == 8u && st.used_blocks == 0u && st.warm_blocks == 0u,
	      "all unhashed blocks returned to free_list");

	/* Validation checks */
	CHECK(pool.ensure_slot_blocks(4u, 1u) == -EINVAL, "invalid slot_id");
	CHECK(pool.ensure_slot_blocks(0u, 65u) == -EINVAL, "end_pos > max_seq_len");
	CHECK(kv_type_valid_for_head_dim(KvCacheType::F16, 48u), "F16 accepts hd=48");
	CHECK(!kv_type_valid_for_head_dim(KvCacheType::Q8_0, 48u), "Q8_0 rejects hd=48");
	CHECK(!kv_type_valid_for_head_dim(KvCacheType::Q4_0, 48u), "Q4_0 rejects hd=48");
	CHECK(kv_type_valid_for_head_dim(KvCacheType::Q8_0, 64u) &&
	      kv_row_bytes(KvCacheType::Q8_0, 64u) == 68u, "Q8_0 hd=64 -> 68 B");
	CHECK(kv_type_valid_for_head_dim(KvCacheType::Q4_0, 64u) &&
	      kv_row_bytes(KvCacheType::Q4_0, 64u) == 36u, "Q4_0 hd=64 -> 36 B");
	CHECK(kv_row_bytes(KvCacheType::F16, 64u) == 128u, "F16 hd=64 -> 128 B");

	std::printf("[PASS] test_pool_basic_alloc_and_free\n");
}

void test_pool_cow_prefix_share_and_warm_lru()
{
	KvBlockPool pool;
	CHECK(pool.init(4u, 128u, 8u) == 0, "pool init");

	std::vector<int32_t> toks(32u);
	for (uint32_t i = 0u; i < 32u; i++)
		toks[i] = static_cast<int32_t>(100u + i);

	CHECK(pool.ensure_slot_blocks(0u, 32u) == 0, "slot 0 alloc 2 blocks");
	pool.commit_full_blocks(0u, toks.data(), 0u, 32u);
	const uint32_t p0 = pool.lookup_block(0u, 0u);
	const uint32_t p1 = pool.lookup_block(0u, 1u);
	CHECK(p0 != kInvalidKvBlock && p1 != kInvalidKvBlock && p0 != p1, "slot 0 blocks valid");

	/* Slot 1 pins the exact 32-token prefix */
	const uint32_t matched = pool.match_and_pin_prefix(1u, toks.data(), 32u);
	CHECK(matched == 32u, "slot 1 pinned 32 tokens");
	CHECK(pool.lookup_block(1u, 0u) == p0 && pool.lookup_block(1u, 1u) == p1,
	      "slot 1 shares physical blocks with slot 0");
	auto st = pool.stats();
	CHECK(st.used_blocks == 2u && st.free_blocks == 6u && st.warm_blocks == 0u &&
	      st.shared_block_hits == 2u, "shared active stats");

	/* Verify exact-token verification rejects mismatch in block 1 even with matching block 0 */
	std::vector<int32_t> diff_toks = toks;
	diff_toks[20] ^= 1;
	const uint32_t m_partial = pool.match_and_pin_prefix(3u, diff_toks.data(), 32u);
	CHECK(m_partial == 16u, "mismatched block 1 only matches block 0");
	CHECK(pool.lookup_block(3u, 0u) == p0 && pool.lookup_block(3u, 1u) == kInvalidKvBlock,
	      "slot 3 pinned only blk 0");
	pool.free_slot(3u);

	/* Free slot 0 -> blocks stay active because slot 1 still holds them */
	pool.free_slot(0u);
	st = pool.stats();
	CHECK(st.used_blocks == 2u && st.warm_blocks == 0u && st.free_blocks == 6u,
	      "blocks remain active while slot 1 holds refs");

	/* Free slot 1 -> blocks move to Warm LRU list */
	pool.free_slot(1u);
	st = pool.stats();
	CHECK(st.used_blocks == 0u && st.warm_blocks == 2u && st.free_blocks == 6u,
	      "blocks transition to warm when refcount hits 0");

	/* Allocate 7 blocks on slot 2 -> 6 from free_list_, 1 evicted from warm LRU head */
	CHECK(pool.ensure_slot_blocks(2u, 7u * kKvBlockSize) == 0, "slot 2 alloc 7 blocks");
	st = pool.stats();
	CHECK(st.used_blocks == 7u && st.free_blocks == 0u && st.warm_blocks == 1u &&
	      st.block_evictions == 1u, "evicted 1 warm block");

	/* Root block 0 survived eviction (leaf block 1 was evicted first) */
	const uint32_t m_after = pool.match_and_pin_prefix(0u, toks.data(), 32u);
	CHECK(m_after == 16u, "root block 0 still warm and pinnable after 1 eviction");
	CHECK(pool.lookup_block(0u, 0u) == p0, "promoted warm root block 0");
	st = pool.stats();
	CHECK(st.used_blocks == 8u && st.warm_blocks == 0u && st.free_blocks == 0u,
	      "promoted warm block back to active");

	pool.reset_all();
	st = pool.stats();
	CHECK(st.used_blocks == 0u && st.warm_blocks == 0u && st.free_blocks == 8u,
	      "reset_all restores all blocks to free_list");

	std::printf("[PASS] test_pool_cow_prefix_share_and_warm_lru\n");
}

void test_pool_concurrent_dedup()
{
	KvBlockPool pool;
	CHECK(pool.init(4u, 64u, 8u) == 0, "pool init");

	std::vector<int32_t> toks(16u);
	for (uint32_t i = 0u; i < 16u; i++)
		toks[i] = static_cast<int32_t>(500u + i);

	/* Both slot 0 and slot 1 independently allocate block 0 before either commits */
	CHECK(pool.ensure_slot_blocks(0u, 16u) == 0, "slot 0 alloc");
	CHECK(pool.ensure_slot_blocks(1u, 16u) == 0, "slot 1 alloc");
	const uint32_t p0 = pool.lookup_block(0u, 0u);
	const uint32_t p1 = pool.lookup_block(1u, 0u);
	CHECK(p0 != p1, "distinct private blocks before commit");
	CHECK(pool.stats().used_blocks == 2u, "2 used blocks before dedup");

	pool.clear_dirty();
	pool.commit_full_blocks(0u, toks.data(), 0u, 16u);
	CHECK(!pool.any_dirty(), "first commit seals in-place without changing table");

	pool.commit_full_blocks(1u, toks.data(), 0u, 16u);
	CHECK(pool.lookup_block(1u, 0u) == p0, "slot 1 deduplicated onto slot 0 physical block");
	uint32_t lo = 0u, hi = 0u;
	CHECK(pool.any_dirty() && pool.slot_dirty_range(1u, lo, hi) && lo == 0u && hi == 1u,
	      "dedup marked slot 1 dirty");
	const auto st = pool.stats();
	CHECK(st.used_blocks == 1u && st.free_blocks == 7u && st.warm_blocks == 0u,
	      "duplicate physical block returned to free_list");

	std::printf("[PASS] test_pool_concurrent_dedup\n");
}

void test_pool_enospc_atomicity()
{
	KvBlockPool pool;
	CHECK(pool.init(4u, 64u, 3u) == 0, "pool init with 3 blocks");

	/* Slot 0 consumes 2 blocks -> only 1 block remains */
	CHECK(pool.ensure_slot_blocks(0u, 32u) == 0, "slot 0 takes 2 blocks");
	CHECK(pool.stats().free_blocks == 1u, "1 free block left");
	pool.clear_dirty();

	/* Batch needs 2 blocks (1 for slot 1, 1 for slot 2) -> must fail atomically with -ENOSPC */
	const BatchItem items[2] = {{1u, 0u}, {2u, 0u}};
	CHECK(pool.ensure_batch_blocks(items, 2u) == -ENOSPC, "batch -ENOSPC");
	CHECK(pool.slot_num_blocks(1u) == 0u && pool.slot_num_blocks(2u) == 0u,
	      "zero partial allocation on -ENOSPC");
	CHECK(pool.stats().free_blocks == 1u && pool.stats().used_blocks == 2u,
	      "pool counts unchanged after -ENOSPC");
	CHECK(!pool.any_dirty(), "dirty flags unchanged after -ENOSPC");

	/* Repeated slot_id in batch does not double-count required blocks */
	const BatchItem same_slot[2] = {{1u, 0u}, {1u, 15u}};
	CHECK(pool.ensure_batch_blocks(same_slot, 2u) == 0,
	      "repeated slot_id within same block needs only 1 block");
	CHECK(pool.slot_num_blocks(1u) == 1u && pool.stats().free_blocks == 0u,
	      "slot 1 got the last block");

	std::printf("[PASS] test_pool_enospc_atomicity\n");
}

} /* anonymous namespace */

int main()
{
	test_pool_basic_alloc_and_free();
	test_pool_cow_prefix_share_and_warm_lru();
	test_pool_concurrent_dedup();
	test_pool_enospc_atomicity();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_kv_pool: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("ALL test_engine_kv_pool tests PASSED!\n");
	return 0;
}
