/*
 * Cinder Stage 2b.3a: engine/prefix_cache.cpp
 *
 * Thread-safe bounded LRU host-RAM snapshot cache for hybrid and pure-attention models.
 */
#include "prefix_cache.h"

#include <algorithm>

namespace cinder {

PrefixCache::PrefixCache(uint32_t max_slots, size_t max_bytes)
	: max_slots_(max_slots), max_bytes_(max_bytes) {}

std::shared_ptr<const PrefixCacheEntry> PrefixCache::find_best_match(
	const std::vector<int32_t> &prompt_ids,
	bool is_hybrid,
	uint32_t &out_match_len,
	PrefixEntryNeeds needs)
{
	std::lock_guard<std::mutex> lk(mu_);
	out_match_len = 0u;
	if (!enabled() || prompt_ids.size() < 2u)
		return nullptr;

	const size_t max_usable = prompt_ids.size() - 1u;
	size_t best_idx = entries_.size();
	size_t best_len = 0u;

	for (size_t i = 0; i < entries_.size(); i++) {
		const PrefixCacheEntry &cand = *entries_[i].entry;
		if ((needs == PrefixEntryNeeds::Secondary && cand.secondary_snap.empty()) ||
		    (needs == PrefixEntryNeeds::MtpPrimary && cand.primary_snap.mtp_boundary_h.empty()))
			continue;
		const auto &et = entries_[i].entry->tokens;
		if (et.empty())
			continue;

		if (is_hybrid) {
			if (et.size() > max_usable || et.size() <= best_len)
				continue;
			if (std::equal(et.begin(), et.end(), prompt_ids.begin())) {
				best_len = et.size();
				best_idx = i;
			}
		} else {
			const size_t lim = std::min(et.size(), max_usable);
			if (lim <= best_len)
				continue;
			size_t common = 0u;
			while (common < lim && et[common] == prompt_ids[common])
				common++;
			if (common > best_len) {
				best_len = common;
				best_idx = i;
			}
		}
	}

	if (best_idx == entries_.size() || best_len == 0u)
		return nullptr;

	out_match_len = static_cast<uint32_t>(best_len);
	return entries_[best_idx].entry;
}

void PrefixCache::record_hit(const std::shared_ptr<const PrefixCacheEntry> &entry,
			     uint32_t saved_tokens)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (entry) {
		for (auto &slot : entries_) {
			if (slot.entry.get() == entry.get()) {
				slot.last_used_seq = ++use_clock_;
				break;
			}
		}
	}
	hits_++;
	saved_tokens_ += static_cast<uint64_t>(saved_tokens);
}

void PrefixCache::record_miss()
{
	std::lock_guard<std::mutex> lk(mu_);
	misses_++;
}

void PrefixCache::insert(std::vector<int32_t> tokens,
			 StateSnapshot primary_snap,
			 StateSnapshot secondary_snap)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (!enabled() || tokens.empty() || primary_snap.empty())
		return;

	auto entry = std::make_shared<PrefixCacheEntry>();
	entry->tokens         = std::move(tokens);
	entry->primary_snap   = std::move(primary_snap);
	entry->secondary_snap = std::move(secondary_snap);

	size_t new_bytes = entry->byte_size();

	/* Replace existing entry with identical token prefix if already present */
	for (size_t i = 0; i < entries_.size(); i++) {
		if (entries_[i].entry->tokens == entry->tokens) {
			const PrefixCacheEntry &old = *entries_[i].entry;
			/*
			 * A batched target-only turn re-inserting the same key must not drop the draft state of a speculative
			 * checkpoint: the secondary snapshot (draft backend or separate MTP block) and, when the MTP block lives on
			 * the target backend, the MTP rows and boundary hidden state inside the primary snapshot. The trunk part of
			 * both snapshots is identical at the same token boundary.
			 */
			if (entry->secondary_snap.empty() && !old.secondary_snap.empty())
				entry->secondary_snap = old.secondary_snap;
			if (entry->primary_snap.mtp_boundary_h.empty() && !old.primary_snap.mtp_boundary_h.empty())
				entry->primary_snap = old.primary_snap;
			new_bytes = entry->byte_size();
			if (new_bytes > max_bytes_)
				return;
			Slot slot{std::move(entry), ++use_clock_, new_bytes};
			cur_bytes_ -= entries_[i].bytes;
			entries_[i] = std::move(slot);
			cur_bytes_ += new_bytes;
			evict_if_needed();
			return;
		}
	}

	if (new_bytes > max_bytes_)
		return;

	Slot slot{std::move(entry), ++use_clock_, new_bytes};
	cur_bytes_ += new_bytes;
	entries_.push_back(std::move(slot));
	evict_if_needed();
}

void PrefixCache::evict_if_needed()
{
	while (!entries_.empty() &&
	       (entries_.size() > max_slots_ || cur_bytes_ > max_bytes_)) {
		size_t victim = 0u;
		for (size_t i = 1u; i < entries_.size(); i++) {
			if (entries_[i].last_used_seq < entries_[victim].last_used_seq)
				victim = i;
		}
		cur_bytes_ -= entries_[victim].bytes;
		entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(victim));
	}
}

void PrefixCache::clear()
{
	std::lock_guard<std::mutex> lk(mu_);
	entries_.clear();
	cur_bytes_ = 0u;
}

PrefixCacheStats PrefixCache::stats() const
{
	std::lock_guard<std::mutex> lk(mu_);
	PrefixCacheStats s{};
	s.entries      = entries_.size();
	s.bytes        = cur_bytes_;
	s.hits         = hits_;
	s.misses       = misses_;
	s.saved_tokens = saved_tokens_;
	return s;
}

} /* namespace cinder */
