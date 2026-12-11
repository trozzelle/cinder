/*
 * Cinder Stage 2b.3a / Tier 1B: engine/prefix_cache.cpp
 *
 * Thread-safe two-tier bounded LRU host-RAM + persistent SSD snapshot cache
 * for hybrid and pure-attention models.
 */
#include "prefix_cache.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace cinder {

namespace {

using SteadyClock = std::chrono::steady_clock;

size_t compute_match_len(const std::vector<int32_t> &key_tokens,
			 const std::vector<int32_t> &prompt_ids,
			 bool is_hybrid,
			 size_t max_usable,
			 size_t best_so_far)
{
	if (key_tokens.empty())
		return 0u;
	if (is_hybrid) {
		if (key_tokens.size() > max_usable || key_tokens.size() <= best_so_far)
			return 0u;
		if (std::equal(key_tokens.begin(), key_tokens.end(), prompt_ids.begin()))
			return key_tokens.size();
		return 0u;
	}
	const size_t lim = std::min(key_tokens.size(), max_usable);
	if (lim <= best_so_far)
		return 0u;
	size_t common = 0u;
	while (common < lim && key_tokens[common] == prompt_ids[common])
		++common;
	return (common > best_so_far) ? common : 0u;
}

} /* namespace */

PrefixCache::PrefixCache(uint32_t max_slots, size_t max_bytes)
	: max_slots_(max_slots), max_bytes_(max_bytes), history_spacing_(0u)
{
}

PrefixCache::PrefixCache(const PrefixCacheConfig &cfg, std::string *disk_err)
	: max_slots_(cfg.max_slots),
	  max_bytes_(cfg.max_bytes),
	  history_spacing_(cfg.history_spacing)
{
	if (!enabled() || cfg.disk.max_disk_bytes == 0u || cfg.disk.dir.empty())
		return;

	auto store = std::make_unique<PrefixDiskStore>();
	std::string err;
	std::vector<ColdIndexEntry> idx;
	const int rc = store->open(cfg.disk, idx, &err);
	if (rc != 0) {
		if (disk_err)
			*disk_err = err;
		std::fprintf(stderr, "[cinder] persistent prefix cache disabled: %s\n", err.c_str());
		return;
	}
	disk_       = std::move(store);
	cold_index_ = std::move(idx);
}

uint32_t PrefixCache::peek_best_match_len(const std::vector<int32_t> &prompt_ids,
					  bool is_hybrid,
					  bool require_secondary) const
{
	std::lock_guard<std::mutex> lk(mu_);
	if (!enabled() || prompt_ids.size() < 2u)
		return 0u;

	const size_t max_usable = prompt_ids.size() - 1u;
	size_t best_len = 0u;

	for (const auto &slot : entries_) {
		if (require_secondary && slot.entry->secondary_snap.empty())
			continue;
		const size_t m = compute_match_len(slot.entry->tokens, prompt_ids, is_hybrid, max_usable, best_len);
		if (m > best_len)
			best_len = m;
	}
	if (disk_ && disk_->is_open()) {
		for (const auto &ce : cold_index_) {
			if (require_secondary && !ce.has_secondary)
				continue;
			const size_t m = compute_match_len(ce.tokens, prompt_ids, is_hybrid, max_usable, best_len);
			if (m > best_len)
				best_len = m;
		}
	}
	return static_cast<uint32_t>(best_len);
}

std::shared_ptr<const PrefixCacheEntry> PrefixCache::find_best_match(
	const std::vector<int32_t> &prompt_ids,
	bool is_hybrid,
	uint32_t &out_match_len,
	bool require_secondary)
{
	out_match_len = 0u;
	if (!enabled() || prompt_ids.size() < 2u)
		return nullptr;

	const size_t max_usable = prompt_ids.size() - 1u;
	std::shared_ptr<const PrefixCacheEntry> ram_entry;
	size_t ram_len = 0u;

	std::string          cold_filename;
	std::vector<int32_t> cold_tokens;
	size_t               cold_len = 0u;

	{
		std::lock_guard<std::mutex> lk(mu_);
		for (const auto &slot : entries_) {
			if (require_secondary && slot.entry->secondary_snap.empty())
				continue;
			const size_t m = compute_match_len(slot.entry->tokens, prompt_ids, is_hybrid, max_usable, ram_len);
			if (m > ram_len) {
				ram_len   = m;
				ram_entry = slot.entry;
			}
		}

		if (disk_ && disk_->is_open()) {
			size_t best_cold_idx = cold_index_.size();
			size_t best_cold_len = ram_len; /* RAM wins on ties to avoid disk I/O */
			for (size_t i = 0u; i < cold_index_.size(); ++i) {
				if (require_secondary && !cold_index_[i].has_secondary)
					continue;
				const size_t m = compute_match_len(cold_index_[i].tokens, prompt_ids, is_hybrid,
								   max_usable, best_cold_len);
				if (m > best_cold_len) {
					best_cold_len = m;
					best_cold_idx = i;
				}
			}
			if (best_cold_idx < cold_index_.size()) {
				cold_filename = cold_index_[best_cold_idx].filename;
				cold_tokens   = cold_index_[best_cold_idx].tokens;
				cold_len      = best_cold_len;
			}
		}
	}

	if (cold_filename.empty()) {
		if (!ram_entry || ram_len == 0u)
			return nullptr;
		out_match_len = static_cast<uint32_t>(ram_len);
		return ram_entry;
	}

	/* Load cold candidate outside mu_ so telemetry/status calls never block on SSD I/O. */
	StateSnapshot pri, sec;
	bool is_corrupt = false;
	const int grc = disk_->get(cold_filename, cold_tokens, pri, sec, is_corrupt);
	if (grc != 0 || pri.empty() || (require_secondary && sec.empty())) {
		{
			std::lock_guard<std::mutex> lk(mu_);
			erase_cold_filenames_locked({cold_filename});
		}
		if (ram_entry && ram_len > 0u) {
			out_match_len = static_cast<uint32_t>(ram_len);
			return ram_entry;
		}
		return nullptr;
	}

	auto promoted = std::make_shared<PrefixCacheEntry>();
	promoted->tokens         = std::move(cold_tokens);
	promoted->primary_snap   = std::move(pri);
	promoted->secondary_snap = std::move(sec);

	std::vector<std::shared_ptr<const PrefixCacheEntry>> dirty_victims;
	{
		std::lock_guard<std::mutex> lk(mu_);
		++disk_hits_;

		const size_t new_bytes = promoted->byte_size();
		if (new_bytes <= max_bytes_) {
			bool replaced = false;
			for (auto &slot : entries_) {
				if (slot.entry->tokens == promoted->tokens) {
					cur_bytes_ -= slot.bytes;
					slot.entry         = promoted;
					slot.last_used_seq = ++use_clock_;
					slot.bytes         = new_bytes;
					slot.dirty         = false;
					cur_bytes_ += new_bytes;
					replaced = true;
					break;
				}
			}
			if (!replaced) {
				entries_.push_back(Slot{promoted, ++use_clock_, new_bytes, /*dirty=*/false});
				cur_bytes_ += new_bytes;
			}
			evict_if_needed_locked(dirty_victims);
		}
	}

	if (!dirty_victims.empty())
		spill_victims(dirty_victims);

	out_match_len = static_cast<uint32_t>(cold_len);
	return promoted;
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
	if (!enabled() || tokens.empty() || primary_snap.empty())
		return;

	auto entry = std::make_shared<PrefixCacheEntry>();
	entry->tokens         = std::move(tokens);
	entry->primary_snap   = std::move(primary_snap);
	entry->secondary_snap = std::move(secondary_snap);

	std::vector<std::shared_ptr<const PrefixCacheEntry>> dirty_victims;
	{
		std::lock_guard<std::mutex> lk(mu_);
		size_t new_bytes = entry->byte_size();

		/* Replace existing entry with identical token prefix if already present */
		for (size_t i = 0u; i < entries_.size(); i++) {
			if (entries_[i].entry->tokens == entry->tokens) {
				/* Preserve existing non-empty secondary_snap (e.g. Option 2 speculative
				 * draft/MTP state) when a batched target-only turn re-inserts the same key. */
				if (entry->secondary_snap.empty() && !entries_[i].entry->secondary_snap.empty()) {
					entry->secondary_snap = entries_[i].entry->secondary_snap;
					new_bytes = entry->byte_size();
				}
				if (new_bytes > max_bytes_)
					return;
				Slot slot{std::move(entry), ++use_clock_, new_bytes, /*dirty=*/true};
				cur_bytes_ -= entries_[i].bytes;
				entries_[i] = std::move(slot);
				cur_bytes_ += new_bytes;
				evict_if_needed_locked(dirty_victims);
				goto spill_out;
			}
		}

		if (new_bytes > max_bytes_)
			return;

		Slot slot{std::move(entry), ++use_clock_, new_bytes, /*dirty=*/true};
		cur_bytes_ += new_bytes;
		entries_.push_back(std::move(slot));
		evict_if_needed_locked(dirty_victims);
	}

spill_out:
	if (!dirty_victims.empty())
		spill_victims(dirty_victims);
}

void PrefixCache::evict_if_needed_locked(
	std::vector<std::shared_ptr<const PrefixCacheEntry>> &dirty_victims)
{
	while (!entries_.empty() &&
	       (entries_.size() > max_slots_ || cur_bytes_ > max_bytes_)) {
		size_t victim = 0u;
		for (size_t i = 1u; i < entries_.size(); i++) {
			if (entries_[i].last_used_seq < entries_[victim].last_used_seq)
				victim = i;
		}
		if (entries_[victim].dirty && disk_ && disk_->is_open())
			dirty_victims.push_back(entries_[victim].entry);
		cur_bytes_ -= entries_[victim].bytes;
		entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(victim));
	}
}

bool PrefixCache::is_superseded_locked(const std::vector<int32_t> &tokens,
				       bool has_secondary,
				       const PrefixCacheEntry *self_ptr) const
{
	if (history_spacing_ == 0u || tokens.empty())
		return false;

	auto supersedes = [&](const std::vector<int32_t> &other, bool other_has_sec) -> bool {
		if (other.size() <= tokens.size())
			return false;
		if ((other.size() - tokens.size()) >= static_cast<size_t>(history_spacing_))
			return false;
		if (has_secondary && !other_has_sec)
			return false;
		return std::equal(tokens.begin(), tokens.end(), other.begin());
	};

	for (const auto &slot : entries_) {
		if (slot.entry.get() == self_ptr)
			continue;
		if (supersedes(slot.entry->tokens, !slot.entry->secondary_snap.empty()))
			return true;
	}
	for (const auto &ce : cold_index_) {
		if (supersedes(ce.tokens, ce.has_secondary))
			return true;
	}
	return false;
}

void PrefixCache::upsert_cold_index_locked(const ColdIndexEntry &meta)
{
	for (auto &ce : cold_index_) {
		if (ce.filename == meta.filename) {
			ce = meta;
			return;
		}
	}
	cold_index_.push_back(meta);
}

void PrefixCache::erase_cold_filenames_locked(const std::vector<std::string> &filenames)
{
	if (filenames.empty())
		return;
	cold_index_.erase(
		std::remove_if(cold_index_.begin(), cold_index_.end(),
			       [&](const ColdIndexEntry &ce) {
				       return std::find(filenames.begin(), filenames.end(), ce.filename) !=
					      filenames.end();
			       }),
		cold_index_.end());
}

void PrefixCache::spill_victims(
	const std::vector<std::shared_ptr<const PrefixCacheEntry>> &victims)
{
	if (!disk_ || !disk_->is_open() || victims.empty())
		return;

	for (const auto &v : victims) {
		if (!v || v->tokens.empty() || v->primary_snap.empty())
			continue;
		{
			std::lock_guard<std::mutex> lk(mu_);
			if (is_superseded_locked(v->tokens, !v->secondary_snap.empty(), v.get()))
				continue;
		}

		ColdIndexEntry meta{};
		bool skipped_budget = false;
		std::vector<std::string> evicted_local;
		const int rc = disk_->put(v->tokens, v->primary_snap, v->secondary_snap,
					  meta, skipped_budget, &evicted_local);

		std::lock_guard<std::mutex> lk(mu_);
		erase_cold_filenames_locked(evicted_local);
		if (rc == 0 && !skipped_budget && meta.file_bytes > 0u)
			upsert_cold_index_locked(meta);
	}
}

size_t PrefixCache::flush_to_disk(uint32_t deadline_ms)
{
	if (!disk_ || !disk_->is_open())
		return 0u;

	const auto deadline = SteadyClock::now() + std::chrono::milliseconds(deadline_ms);

	struct Candidate {
		std::shared_ptr<const PrefixCacheEntry> entry;
		uint64_t                                last_used_seq = 0u;
	};
	std::vector<Candidate> dirty;
	{
		std::lock_guard<std::mutex> lk(mu_);
		for (const auto &slot : entries_) {
			if (slot.dirty && slot.entry)
				dirty.push_back(Candidate{slot.entry, slot.last_used_seq});
		}
	}
	if (dirty.empty())
		return 0u;

	/* Persist freshest and longest checkpoints first so spaced/latest history wins if deadline hits. */
	std::sort(dirty.begin(), dirty.end(), [](const Candidate &a, const Candidate &b) {
		if (a.last_used_seq != b.last_used_seq)
			return a.last_used_seq > b.last_used_seq;
		return a.entry->tokens.size() > b.entry->tokens.size();
	});

	size_t flushed = 0u;
	for (const auto &cand : dirty) {
		if (deadline_ms > 0u && SteadyClock::now() >= deadline)
			break;
		{
			std::lock_guard<std::mutex> lk(mu_);
			if (is_superseded_locked(cand.entry->tokens,
						 !cand.entry->secondary_snap.empty(),
						 cand.entry.get())) {
				for (auto &slot : entries_) {
					if (slot.entry.get() == cand.entry.get()) {
						slot.dirty = false;
						break;
					}
				}
				continue;
			}
		}

		ColdIndexEntry meta{};
		bool skipped_budget = false;
		std::vector<std::string> evicted_local;
		const int rc = disk_->put(cand.entry->tokens, cand.entry->primary_snap,
					  cand.entry->secondary_snap, meta, skipped_budget, &evicted_local);

		std::lock_guard<std::mutex> lk(mu_);
		erase_cold_filenames_locked(evicted_local);
		if (rc == 0 && !skipped_budget && meta.file_bytes > 0u) {
			upsert_cold_index_locked(meta);
			for (auto &slot : entries_) {
				if (slot.entry.get() == cand.entry.get()) {
					slot.dirty = false;
					break;
				}
			}
			++flushed;
		}
	}
	return flushed;
}

void PrefixCache::clear(bool include_disk)
{
	bool do_clear_disk = false;
	{
		std::lock_guard<std::mutex> lk(mu_);
		entries_.clear();
		cur_bytes_ = 0u;
		if (include_disk && disk_ && disk_->is_open()) {
			cold_index_.clear();
			do_clear_disk = true;
		}
	}
	if (do_clear_disk)
		(void)disk_->clear_namespace();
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
	s.disk_hits    = disk_hits_;

	if (disk_ && disk_->is_open()) {
		const PrefixDiskStats ds = disk_->stats();
		uint64_t cold_bytes = 0u;
		for (const auto &ce : cold_index_)
			cold_bytes += ce.file_bytes;
		s.disk_enabled            = ds.enabled;
		s.disk_entries            = cold_index_.size();
		s.disk_bytes              = cold_bytes;
		s.disk_writes             = ds.writes;
		s.disk_bytes_written      = ds.bytes_written;
		s.disk_evictions          = ds.evictions;
		s.disk_write_budget_skips = ds.write_budget_skips;
		s.disk_corrupt_purges     = ds.corrupt_purges;
	}
	return s;
}

} /* namespace cinder */
