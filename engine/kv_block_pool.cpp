/*
 * Cinder Stage 2b.4: engine/kv_block_pool.cpp
 *
 * Standalone paged KV block allocator with SplitMix64 content-addressed
 * full-block CoW prefix sharing and O(1) warm-block LRU eviction.
 */

#include "kv_block_pool.h"
#include "backend.h"

#include <algorithm>
#include <cstring>

namespace cinder {

namespace {

inline uint64_t splitmix64(uint64_t x)
{
	x += 0x9E3779B97F4A7C15ULL;
	x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
	x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
	return x ^ (x >> 31);
}

inline uint32_t ceil_div_blocks(uint32_t n_tokens)
{
	if (n_tokens == 0u)
		return 0u;
	return static_cast<uint32_t>((static_cast<uint64_t>(n_tokens) + kKvBlockSize - 1u) >> kKvBlockShift);
}

} /* anonymous namespace */

uint64_t hash_kv_block(uint64_t parent_hash, const int32_t *tokens_16)
{
	uint64_t h = splitmix64(parent_hash ^ kKvHashSeed);
	if (!tokens_16)
		return h;
	for (uint32_t i = 0u; i < kKvBlockSize; i++) {
		const uint64_t t = static_cast<uint32_t>(tokens_16[i]);
		h = splitmix64(h ^ (t + (static_cast<uint64_t>(i) << 32)));
	}
	return h;
}

int KvBlockPool::init(uint32_t max_slots,
		      uint32_t max_seq_len,
		      uint32_t num_blocks,
		      KvCacheType kv_type_k,
		      KvCacheType kv_type_v)
{
	if (max_slots == 0u || max_slots > kMaxBatchSlots ||
	    max_seq_len == 0u || num_blocks == 0u)
		return -EINVAL;

	const uint32_t blks_per_slot = ceil_div_blocks(max_seq_len);
	if (blks_per_slot == 0u)
		return -EINVAL;

	max_slots_           = max_slots;
	max_seq_len_         = max_seq_len;
	max_blocks_per_slot_ = blks_per_slot;
	num_blocks_          = num_blocks;
	kv_type_k_           = kv_type_k;
	kv_type_v_           = kv_type_v;

	block_tables_.assign(static_cast<size_t>(max_slots_) * max_blocks_per_slot_, kInvalidKvBlock);
	slot_num_blocks_.assign(max_slots_, 0u);
	slot_dirty_.assign(max_slots_, DirtyRange{});
	any_dirty_ = false;

	meta_.assign(num_blocks_, BlockMeta{});
	free_list_.clear();
	free_list_.reserve(num_blocks_);
	for (uint32_t b = num_blocks_; b-- > 0u;)
		free_list_.push_back(b);

	warm_head_   = kInvalidKvBlock;
	warm_tail_   = kInvalidKvBlock;
	used_blocks_ = 0u;
	warm_blocks_ = 0u;
	shared_hits_ = 0u;
	evictions_   = 0u;
	hash_to_block_.clear();
	hash_to_block_.reserve(num_blocks_);
	return 0;
}

void KvBlockPool::reset_all()
{
	if (max_slots_ == 0u || num_blocks_ == 0u)
		return;

	for (uint32_t s = 0u; s < max_slots_; s++) {
		const uint32_t old_n = slot_num_blocks_[s];
		if (old_n > 0u) {
			const size_t base = static_cast<size_t>(s) * max_blocks_per_slot_;
			for (uint32_t b = 0u; b < old_n; b++) {
				block_tables_[base + b] = kInvalidKvBlock;
				mark_dirty(s, b);
			}
			slot_num_blocks_[s] = 0u;
		}
	}

	hash_to_block_.clear();
	warm_head_   = kInvalidKvBlock;
	warm_tail_   = kInvalidKvBlock;
	used_blocks_ = 0u;
	warm_blocks_ = 0u;

	for (uint32_t p = 0u; p < num_blocks_; p++)
		meta_[p] = BlockMeta{};

	free_list_.clear();
	free_list_.reserve(num_blocks_);
	for (uint32_t b = num_blocks_; b-- > 0u;)
		free_list_.push_back(b);
}

void KvBlockPool::free_slot(uint32_t slot_id)
{
	truncate_slot(slot_id, 0u);
}

void KvBlockPool::truncate_slot(uint32_t slot_id, uint32_t keep_blocks)
{
	if (slot_id >= max_slots_)
		return;
	const uint32_t cur = slot_num_blocks_[slot_id];
	if (keep_blocks >= cur)
		return;

	const size_t base = static_cast<size_t>(slot_id) * max_blocks_per_slot_;
	/* Release leaf blocks first so root prefix blocks stay closer to the MRU tail. */
	for (uint32_t b = cur; b-- > keep_blocks;) {
		const uint32_t phys = block_tables_[base + b];
		if (phys != kInvalidKvBlock)
			release_one_block(phys);
		block_tables_[base + b] = kInvalidKvBlock;
		mark_dirty(slot_id, b);
	}
	slot_num_blocks_[slot_id] = keep_blocks;
}

int KvBlockPool::ensure_slot_blocks(uint32_t slot_id, uint32_t end_pos)
{
	if (slot_id >= max_slots_ || end_pos > max_seq_len_)
		return -EINVAL;
	if (end_pos == 0u)
		return 0;

	const uint32_t need_blks = ceil_div_blocks(end_pos);
	const uint32_t cur_blks  = slot_num_blocks_[slot_id];
	if (need_blks <= cur_blks)
		return 0;

	const uint32_t add   = need_blks - cur_blks;
	const uint64_t avail = static_cast<uint64_t>(free_list_.size()) + warm_blocks_;
	if (add > avail)
		return -ENOSPC;

	const size_t base = static_cast<size_t>(slot_id) * max_blocks_per_slot_;
	for (uint32_t b = cur_blks; b < need_blks; b++) {
		const uint32_t phys = alloc_one_block();
		if (phys == kInvalidKvBlock)
			return -ENOSPC;
		block_tables_[base + b] = phys;
		mark_dirty(slot_id, b);
	}
	slot_num_blocks_[slot_id] = need_blks;
	return 0;
}

int KvBlockPool::ensure_batch_blocks(const BatchItem *items, uint32_t n_items)
{
	if (n_items == 0u)
		return 0;
	if (!items || max_slots_ == 0u)
		return -EINVAL;

	uint32_t need_per_slot[kMaxBatchSlots] = {};
	for (uint32_t i = 0u; i < n_items; i++) {
		const uint32_t sid = items[i].slot_id;
		const uint32_t pos = items[i].pos;
		if (sid >= max_slots_ || pos >= max_seq_len_)
			return -EINVAL;
		const uint32_t need_blks = ceil_div_blocks(pos + 1u);
		if (need_blks > need_per_slot[sid])
			need_per_slot[sid] = need_blks;
	}

	uint64_t total_add = 0u;
	for (uint32_t s = 0u; s < max_slots_; s++) {
		if (need_per_slot[s] > slot_num_blocks_[s])
			total_add += static_cast<uint64_t>(need_per_slot[s] - slot_num_blocks_[s]);
	}

	const uint64_t avail = static_cast<uint64_t>(free_list_.size()) + warm_blocks_;
	if (total_add > avail)
		return -ENOSPC;

	for (uint32_t s = 0u; s < max_slots_; s++) {
		const uint32_t cur_blks = slot_num_blocks_[s];
		if (need_per_slot[s] <= cur_blks)
			continue;
		const size_t base = static_cast<size_t>(s) * max_blocks_per_slot_;
		for (uint32_t b = cur_blks; b < need_per_slot[s]; b++) {
			const uint32_t phys = alloc_one_block();
			block_tables_[base + b] = phys;
			mark_dirty(s, b);
		}
		slot_num_blocks_[s] = need_per_slot[s];
	}
	return 0;
}

uint32_t KvBlockPool::match_and_pin_prefix(uint32_t slot_id,
					   const int32_t *token_ids,
					   uint32_t max_tokens)
{
	if (slot_id >= max_slots_ || !token_ids)
		return 0u;
	if (slot_num_blocks_[slot_id] > 0u)
		free_slot(slot_id);

	const uint32_t clamped   = std::min(max_tokens, max_seq_len_);
	const uint32_t full_blks = clamped >> kKvBlockShift;
	if (full_blks == 0u)
		return 0u;

	const size_t base = static_cast<size_t>(slot_id) * max_blocks_per_slot_;
	uint64_t parent_hash = kKvHashSeed;
	uint32_t matched = 0u;

	for (uint32_t b = 0u; b < full_blks; b++) {
		const int32_t *blk_toks = token_ids + static_cast<size_t>(b) * kKvBlockSize;
		const uint64_t h = hash_kv_block(parent_hash, blk_toks);
		auto it = hash_to_block_.find(h);
		if (it == hash_to_block_.end())
			break;

		const uint32_t phys = it->second;
		if (phys >= num_blocks_)
			break;
		auto &m = meta_[phys];
		if (!m.hashed || m.parent_hash != parent_hash ||
		    std::memcmp(m.tokens.data(), blk_toks, kKvBlockSize * sizeof(int32_t)) != 0)
			break;

		if (m.in_warm) {
			warm_remove(phys);
			used_blocks_++;
		}
		m.refcount++;
		block_tables_[base + b] = phys;
		mark_dirty(slot_id, b);
		shared_hits_++;
		parent_hash = h;
		matched++;
	}

	slot_num_blocks_[slot_id] = matched;
	return matched * kKvBlockSize;
}

void KvBlockPool::commit_full_blocks(uint32_t slot_id,
				     const int32_t *token_ids,
				     uint32_t pos_start,
				     uint32_t n_tokens)
{
	if (slot_id >= max_slots_ || !token_ids || n_tokens == 0u)
		return;
	if (pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
		return;

	const uint32_t end_pos     = pos_start + n_tokens;
	const uint32_t b_first     = pos_start >> kKvBlockShift;
	const uint32_t b_last_excl = end_pos >> kKvBlockShift;
	if (b_last_excl <= b_first)
		return;

	const size_t base = static_cast<size_t>(slot_id) * max_blocks_per_slot_;
	for (uint32_t b = b_first; b < b_last_excl; b++) {
		if (b >= slot_num_blocks_[slot_id])
			break;
		const uint32_t phys = block_tables_[base + b];
		if (phys == kInvalidKvBlock || phys >= num_blocks_)
			break;

		if (meta_[phys].hashed)
			continue;

		uint64_t parent_hash = kKvHashSeed;
		if (b > 0u) {
			const uint32_t prev_phys = block_tables_[base + b - 1u];
			if (prev_phys == kInvalidKvBlock || prev_phys >= num_blocks_ ||
			    !meta_[prev_phys].hashed)
				break;
			parent_hash = meta_[prev_phys].prefix_hash;
		}

		const int32_t *blk_toks = token_ids + static_cast<size_t>(b) * kKvBlockSize;
		const uint64_t h = hash_kv_block(parent_hash, blk_toks);

		auto it = hash_to_block_.find(h);
		if (it != hash_to_block_.end()) {
			const uint32_t existing = it->second;
			if (existing < num_blocks_ && meta_[existing].hashed &&
			    meta_[existing].parent_hash == parent_hash &&
			    std::memcmp(meta_[existing].tokens.data(), blk_toks,
					kKvBlockSize * sizeof(int32_t)) == 0) {
				if (existing != phys) {
					if (meta_[existing].in_warm) {
						warm_remove(existing);
						used_blocks_++;
					}
					meta_[existing].refcount++;
					release_one_block(phys);
					block_tables_[base + b] = existing;
					mark_dirty(slot_id, b);
				}
			} else {
				/* Hash collision with a different block: leave phys unhashed. */
				break;
			}
		} else {
			auto &m = meta_[phys];
			m.hashed      = true;
			m.parent_hash = parent_hash;
			m.prefix_hash = h;
			std::memcpy(m.tokens.data(), blk_toks, kKvBlockSize * sizeof(int32_t));
			hash_to_block_[h] = phys;
		}
	}
}

uint32_t KvBlockPool::lookup_block(uint32_t slot_id, uint32_t logical_blk) const
{
	if (slot_id >= max_slots_ || logical_blk >= slot_num_blocks_[slot_id])
		return kInvalidKvBlock;
	return block_tables_[static_cast<size_t>(slot_id) * max_blocks_per_slot_ + logical_blk];
}

uint32_t KvBlockPool::slot_num_blocks(uint32_t slot_id) const
{
	if (slot_id >= max_slots_)
		return 0u;
	return slot_num_blocks_[slot_id];
}

bool KvBlockPool::slot_dirty_range(uint32_t slot_id, uint32_t &lo_out, uint32_t &hi_out) const
{
	if (slot_id >= max_slots_)
		return false;
	const auto &d = slot_dirty_[slot_id];
	if (d.lo >= d.hi)
		return false;
	lo_out = d.lo;
	hi_out = d.hi;
	return true;
}

void KvBlockPool::clear_dirty()
{
	for (auto &d : slot_dirty_) {
		d.lo = 0xFFFFFFFFu;
		d.hi = 0u;
	}
	any_dirty_ = false;
}

KvPoolStats KvBlockPool::stats() const
{
	KvPoolStats s{};
	s.block_size        = kKvBlockSize;
	s.total_blocks      = num_blocks_;
	s.used_blocks       = used_blocks_;
	s.warm_blocks       = warm_blocks_;
	s.free_blocks       = static_cast<uint32_t>(free_list_.size());
	s.shared_block_hits = shared_hits_;
	s.block_evictions   = evictions_;
	s.kv_type_k         = kv_type_k_;
	s.kv_type_v         = kv_type_v_;
	return s;
}

void KvBlockPool::mark_dirty(uint32_t slot_id, uint32_t logical_blk)
{
	auto &d = slot_dirty_[slot_id];
	if (logical_blk < d.lo)
		d.lo = logical_blk;
	if (logical_blk + 1u > d.hi)
		d.hi = logical_blk + 1u;
	any_dirty_ = true;
}

void KvBlockPool::warm_push_mru(uint32_t phys)
{
	auto &m = meta_[phys];
	m.in_warm  = true;
	m.lru_prev = warm_tail_;
	m.lru_next = kInvalidKvBlock;
	if (warm_tail_ != kInvalidKvBlock)
		meta_[warm_tail_].lru_next = phys;
	else
		warm_head_ = phys;
	warm_tail_ = phys;
	warm_blocks_++;
}

void KvBlockPool::warm_remove(uint32_t phys)
{
	auto &m = meta_[phys];
	if (!m.in_warm)
		return;
	if (m.lru_prev != kInvalidKvBlock)
		meta_[m.lru_prev].lru_next = m.lru_next;
	else
		warm_head_ = m.lru_next;

	if (m.lru_next != kInvalidKvBlock)
		meta_[m.lru_next].lru_prev = m.lru_prev;
	else
		warm_tail_ = m.lru_prev;

	m.lru_prev = kInvalidKvBlock;
	m.lru_next = kInvalidKvBlock;
	m.in_warm  = false;
	if (warm_blocks_ > 0u)
		warm_blocks_--;
}

uint32_t KvBlockPool::alloc_one_block()
{
	if (!free_list_.empty()) {
		const uint32_t phys = free_list_.back();
		free_list_.pop_back();
		meta_[phys]          = BlockMeta{};
		meta_[phys].refcount = 1u;
		used_blocks_++;
		return phys;
	}

	if (warm_head_ == kInvalidKvBlock)
		return kInvalidKvBlock;

	const uint32_t phys = warm_head_;
	warm_remove(phys);
	if (meta_[phys].hashed) {
		auto it = hash_to_block_.find(meta_[phys].prefix_hash);
		if (it != hash_to_block_.end() && it->second == phys)
			hash_to_block_.erase(it);
	}
	evictions_++;
	meta_[phys]          = BlockMeta{};
	meta_[phys].refcount = 1u;
	used_blocks_++;
	return phys;
}

void KvBlockPool::release_one_block(uint32_t phys)
{
	if (phys >= num_blocks_)
		return;
	auto &m = meta_[phys];
	if (m.refcount == 0u)
		return;
	m.refcount--;
	if (m.refcount == 0u) {
		if (used_blocks_ > 0u)
			used_blocks_--;
		if (m.hashed)
			warm_push_mru(phys);
		else
			free_list_.push_back(phys);
	}
}

} /* namespace cinder */
