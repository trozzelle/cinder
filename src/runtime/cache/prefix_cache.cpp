/*
 * Cinder Stage 2b.3a / Tier 1B: engine/prefix_cache.cpp
 *
 * Thread-safe two-tier bounded LRU host-RAM + persistent SSD snapshot cache
 * for hybrid and pure-attention models.
 */
#include "runtime/cache/prefix_cache.h"
#include "base/log.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>

namespace cinder {

namespace {

using SteadyClock = std::chrono::steady_clock;

/* Draft state an entry carries beyond the target trunk snapshot (see PrefixEntryNeeds). */
struct DraftState {
	bool sec     = false; /* non-empty secondary snapshot */
	bool mtp_pri = false; /* MTP rows + boundary hidden state inside the primary snapshot */
};

DraftState draft_state_of(const PrefixCacheEntry &e)
{
	return DraftState{!e.secondary_snap.empty(), !e.primary_snap.mtp_boundary_h.empty()};
}

DraftState draft_state_of(const ColdIndexEntry &ce)
{
	return DraftState{ce.has_secondary, ce.has_mtp_primary};
}

bool meets_needs(PrefixEntryNeeds needs, DraftState s)
{
	switch (needs) {
	case PrefixEntryNeeds::Secondary:
		return s.sec;
	case PrefixEntryNeeds::MtpPrimary:
		return s.mtp_pri;
	case PrefixEntryNeeds::Primary:
		break;
	}
	return true;
}

/* True when `other` holds every piece of draft state `self` holds (so it can stand in for it). */
bool covers(DraftState other, DraftState self)
{
	return (!self.sec || other.sec) && (!self.mtp_pri || other.mtp_pri);
}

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

bool cold_match_meets_threshold(size_t match_len,
				size_t candidate_tokens,
				size_t ram_len,
				bool is_hybrid,
				uint32_t min_cold_match_tokens)
{
	if (match_len <= ram_len)
		return false;
	if (is_hybrid || min_cold_match_tokens == 0u)
		return true;
	const size_t min_abs = std::min<size_t>(min_cold_match_tokens, candidate_tokens);
	if (match_len < min_abs)
		return false;
	if (ram_len > 0u && (match_len - ram_len) < min_abs)
		return false;
	return true;
}

uint32_t apply_snap(const PrefixSelectionInputs &in, uint32_t raw_len, bool is_hybrid)
{
	if (raw_len == 0u || !in.snap_match_len)
		return raw_len;
	const uint32_t snapped = in.snap_match_len(in.snap_ctx, raw_len, is_hybrid);
	if (snapped >= raw_len)
		return raw_len;
	return is_hybrid ? 0u : snapped;
}

PrefixSelectionResult pick_non_disk_candidate(
	uint32_t vram_matched_len, const std::shared_ptr<const PrefixCacheEntry> &retained_entry,
	uint32_t eff_retained_len, const std::shared_ptr<const PrefixCacheEntry> &ram_entry,
	uint32_t best_ram_len)
{
	PrefixSelectionResult best{};
	if (eff_retained_len > best_ram_len && retained_entry) {
		best.source = PrefixCandidateSource::Retained;
		best.entry = retained_entry;
		best.match_len = eff_retained_len;
	} else if (best_ram_len > 0u && ram_entry) {
		best.source = PrefixCandidateSource::Ram;
		best.entry = ram_entry;
		best.match_len = best_ram_len;
	}
	if (vram_matched_len > 0u && best.match_len <= vram_matched_len) {
		best.source = PrefixCandidateSource::VramCow;
		best.entry.reset();
		best.match_len = vram_matched_len;
	}
	return best;
}

} /* namespace */

PrefixCache::PrefixCache(uint32_t max_slots, size_t max_bytes)
	: max_slots_(max_slots),
	  max_bytes_(max_bytes),
	  history_spacing_(0u),
	  min_cold_match_tokens_(16u)
{
}

PrefixCache::PrefixCache(const PrefixCacheConfig &cfg, std::string *disk_err)
	: max_slots_(cfg.max_slots),
	  max_bytes_(cfg.max_bytes),
	  history_spacing_(cfg.history_spacing),
	  min_cold_match_tokens_(cfg.min_cold_match_tokens),
	  is_hybrid_(cfg.is_hybrid)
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
		CINDER_LOG_WARN("scheduler", "persistent prefix cache disabled: %s", err.c_str());
		return;
	}
	disk_       = std::move(store);
	cold_index_ = std::move(idx);
}

uint32_t PrefixCache::peek_best_match_len(const std::vector<int32_t> &prompt_ids,
					  bool is_hybrid,
					  PrefixEntryNeeds needs) const
{
	std::lock_guard<std::mutex> lk(mu_);
	if (!enabled() || prompt_ids.size() < 2u)
		return 0u;

	const size_t max_usable = prompt_ids.size() - 1u;
	size_t ram_len = 0u;

	for (const auto &slot : entries_) {
		if (!meets_needs(needs, draft_state_of(*slot.entry)))
			continue;
		const size_t m = compute_match_len(slot.entry->tokens, prompt_ids, is_hybrid, max_usable, ram_len);
		if (m > ram_len)
			ram_len = m;
	}
	size_t best_len = ram_len;
	if (disk_ && disk_->is_open()) {
		for (const auto &ce : cold_index_) {
			if (!meets_needs(needs, draft_state_of(ce)))
				continue;
			const size_t m = compute_match_len(ce.tokens, prompt_ids, is_hybrid, max_usable, best_len);
			if (m > best_len &&
			    cold_match_meets_threshold(m, ce.tokens.size(), ram_len, is_hybrid, min_cold_match_tokens_))
				best_len = m;
		}
	}
	return static_cast<uint32_t>(best_len);
}

uint32_t PrefixCache::find_best_ram_locked(const std::vector<int32_t> &prompt_ids, bool is_hybrid,
                                           PrefixEntryNeeds needs, size_t max_usable,
                                           const PrefixSelectionInputs &in,
                                           std::shared_ptr<const PrefixCacheEntry> &out_entry) const
{
	out_entry.reset();
	if (!enabled())
		return 0u;
	uint32_t best_ram_len = 0u;
	for (const auto &slot : entries_) {
		if (!meets_needs(needs, draft_state_of(*slot.entry)))
			continue;
		const size_t raw_m = compute_match_len(slot.entry->tokens, prompt_ids, is_hybrid,
		                                       max_usable, best_ram_len);
		if (raw_m <= best_ram_len)
			continue;
		const uint32_t eff_m = apply_snap(in, static_cast<uint32_t>(raw_m), is_hybrid);
		if (eff_m > best_ram_len) {
			best_ram_len = eff_m;
			out_entry = slot.entry;
		}
	}
	return best_ram_len;
}

PrefixSelectionResult PrefixCache::select_best_candidate(const std::vector<int32_t> &prompt_ids,
                                                         bool is_hybrid, PrefixEntryNeeds needs,
                                                         const PrefixSelectionInputs &in)
{
	if (prompt_ids.size() < 2u)
		return PrefixSelectionResult{};

	const size_t max_usable = prompt_ids.size() - 1u;
	const uint32_t raw_retained =
		(in.retained_entry && in.retained_match_len > 0u)
			? std::min<uint32_t>(in.retained_match_len,
	                                     static_cast<uint32_t>(max_usable))
			: 0u;
	const uint32_t eff_retained_len = apply_snap(in, raw_retained, is_hybrid);
	const uint32_t floor_len = std::max(in.vram_matched_len, eff_retained_len);

	std::vector<std::string> skipped_cold;

	for (int attempt = 0; attempt < 4; ++attempt) {
		std::shared_ptr<const PrefixCacheEntry> ram_entry;
		uint32_t best_ram_len = 0u;

		std::string          cold_filename;
		std::vector<int32_t> cold_tokens;
		uint32_t cold_len = 0u;
		uint64_t             start_clear_gen = 0u;
		uint64_t             start_disk_gen  = 0u;

		{
			std::lock_guard<std::mutex> lk(mu_);
			start_clear_gen = clear_gen_;
			start_disk_gen  = clear_disk_gen_;

			best_ram_len = find_best_ram_locked(prompt_ids, is_hybrid, needs,
			                                    max_usable, in, ram_entry);
			const uint32_t baseline_len = std::max(best_ram_len, floor_len);

			if (enabled() && disk_ && disk_->is_open()) {
				size_t best_cold_idx = cold_index_.size();
				uint32_t best_cold_len =
					baseline_len; /* must strictly beat RAM, Retained, and VRAM CoW */
				for (size_t i = 0u; i < cold_index_.size(); ++i) {
					if (!meets_needs(needs, draft_state_of(cold_index_[i])))
						continue;
					if (std::find(skipped_cold.begin(), skipped_cold.end(),
						      cold_index_[i].filename) != skipped_cold.end())
						continue;
					const size_t raw_m = compute_match_len(
						cold_index_[i].tokens, prompt_ids, is_hybrid,
						max_usable, best_cold_len);
					if (raw_m <= best_cold_len)
						continue;
					const uint32_t eff_m = apply_snap(
						in, static_cast<uint32_t>(raw_m), is_hybrid);
					if (eff_m > best_cold_len &&
					    cold_match_meets_threshold(eff_m,
					                               cold_index_[i].tokens.size(),
					                               baseline_len, is_hybrid,
					                               min_cold_match_tokens_)) {
						best_cold_len = eff_m;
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
			return pick_non_disk_candidate(in.vram_matched_len, in.retained_entry,
			                               eff_retained_len, ram_entry, best_ram_len);
		}

		/* Load cold candidate outside mu_ so telemetry/status calls never block on SSD I/O. */
		StateSnapshot pri, sec;
		bool is_corrupt = false;
		const int grc = disk_->get(cold_filename, cold_tokens, pri, sec, is_corrupt);
		const bool lacks_needs = !pri.empty() &&
					 !meets_needs(needs, DraftState{!sec.empty(), !pri.mtp_boundary_h.empty()});
		if (grc != 0 || pri.empty() || lacks_needs) {
			skipped_cold.push_back(cold_filename);
			if (grc == -ENOENT || is_corrupt || (grc == 0 && (pri.empty() || lacks_needs))) {
				std::lock_guard<std::mutex> lk(mu_);
				erase_cold_filenames_locked({cold_filename});
			}
			continue; /* try next-best cold candidate or fall back to non-disk */
		}

		auto promoted = std::make_shared<PrefixCacheEntry>();
		promoted->tokens             = std::move(cold_tokens);
		promoted->primary_snap       = std::move(pri);
		promoted->secondary_snap     = std::move(sec);
		promoted->promoted_from_disk = true;

		std::vector<std::shared_ptr<const PrefixCacheEntry>> dirty_victims;
		{
			std::lock_guard<std::mutex> lk(mu_);
			if (clear_gen_ != start_clear_gen) {
				return pick_non_disk_candidate(in.vram_matched_len,
				                               in.retained_entry, eff_retained_len,
				                               nullptr, 0u);
			}

			const bool still_on_disk = cold_has_filename_locked(cold_filename);
			const size_t new_bytes   = promoted->byte_size();
			if (new_bytes <= max_bytes_) {
				bool replaced = false;
				for (auto &slot : entries_) {
					if (slot.entry->tokens == promoted->tokens) {
						const PrefixCacheEntry &old = *slot.entry;
						bool merged_richer = false;
						if (promoted->secondary_snap.empty() && !old.secondary_snap.empty()) {
							promoted->secondary_snap = old.secondary_snap;
							merged_richer = true;
						}
						if (promoted->primary_snap.mtp_boundary_h.empty() &&
						    !old.primary_snap.mtp_boundary_h.empty()) {
							promoted->primary_snap = old.primary_snap;
							merged_richer = true;
						}
						const size_t merged_bytes = promoted->byte_size();
						if (merged_bytes <= max_bytes_) {
							cur_bytes_ -= slot.bytes;
							slot.entry            = promoted;
							slot.last_used_seq    = ++use_clock_;
							slot.bytes            = merged_bytes;
							slot.dirty            = merged_richer || !still_on_disk;
							slot.disk_hit_pending = true;
							cur_bytes_ += merged_bytes;
						}
						replaced = true;
						break;
					}
				}
				if (!replaced) {
					entries_.push_back(Slot{promoted, ++use_clock_, new_bytes,
								/*dirty=*/!still_on_disk,
								/*disk_hit_pending=*/true});
					cur_bytes_ += new_bytes;
				}
				evict_if_needed_locked(dirty_victims);
			}
		}

		if (!dirty_victims.empty())
			spill_victims(dirty_victims, start_disk_gen);

		return PrefixSelectionResult{PrefixCandidateSource::Disk, std::move(promoted),
		                             cold_len};
	}

	/* Exhausted cold retries; fall back cleanly to best non-disk candidate. */
	std::lock_guard<std::mutex> lk(mu_);
	std::shared_ptr<const PrefixCacheEntry> ram_entry;
	const uint32_t best_ram_len =
		find_best_ram_locked(prompt_ids, is_hybrid, needs, max_usable, in, ram_entry);
	return pick_non_disk_candidate(in.vram_matched_len, in.retained_entry, eff_retained_len,
	                               ram_entry, best_ram_len);
}

std::shared_ptr<const PrefixCacheEntry>
PrefixCache::find_best_match(const std::vector<int32_t> &prompt_ids, bool is_hybrid,
                             uint32_t &out_match_len, PrefixEntryNeeds needs)
{
	const PrefixSelectionResult sel =
		select_best_candidate(prompt_ids, is_hybrid, needs, PrefixSelectionInputs{});
	out_match_len = sel.match_len;
	return sel.entry;
}

void PrefixCache::record_hit(const std::shared_ptr<const PrefixCacheEntry> &entry,
			     uint32_t saved_tokens)
{
	std::lock_guard<std::mutex> lk(mu_);
	bool counted_disk_hit = false;
	if (entry) {
		for (auto &slot : entries_) {
			if (slot.entry.get() == entry.get()) {
				slot.last_used_seq = ++use_clock_;
				if (slot.disk_hit_pending) {
					++disk_hits_;
					slot.disk_hit_pending = false;
					counted_disk_hit = true;
				}
				break;
			}
		}
		if (!counted_disk_hit && entry->promoted_from_disk && entry->byte_size() > max_bytes_)
			++disk_hits_;
	}
	hits_++;
	saved_tokens_ += static_cast<uint64_t>(saved_tokens);
}

void PrefixCache::record_miss()
{
	std::lock_guard<std::mutex> lk(mu_);
	misses_++;
}

bool PrefixCache::insert(std::vector<int32_t> tokens, StateSnapshot primary_snap,
                         StateSnapshot secondary_snap,
                         std::shared_ptr<const PrefixCacheEntry> *out_entry)
{
	if (out_entry)
		out_entry->reset();
	if (!enabled() || tokens.empty() || primary_snap.empty())
		return false;
	auto entry = std::make_shared<PrefixCacheEntry>();
	entry->tokens         = std::move(tokens);
	entry->primary_snap   = std::move(primary_snap);
	entry->secondary_snap = std::move(secondary_snap);
	return insert(std::move(entry), out_entry);
}

bool PrefixCache::insert(std::shared_ptr<PrefixCacheEntry> entry,
                         std::shared_ptr<const PrefixCacheEntry> *out_entry)
{
	if (out_entry)
		out_entry->reset();
	if (!enabled() || !entry || entry->tokens.empty() || entry->primary_snap.empty())
		return false;

	std::shared_ptr<const PrefixCacheEntry> stored;
	std::vector<std::shared_ptr<const PrefixCacheEntry>> dirty_victims;
	uint64_t start_disk_gen = 0u;
	{
		std::lock_guard<std::mutex> lk(mu_);
		start_disk_gen = clear_disk_gen_;
		size_t new_bytes = entry->byte_size();

		/* Replace existing entry with identical token prefix if already present */
		for (size_t i = 0u; i < entries_.size(); i++) {
			if (entries_[i].entry->tokens == entry->tokens) {
				const PrefixCacheEntry &old = *entries_[i].entry;
				/*
				 * A batched target-only turn re-inserting the same key must not drop the draft state of a
				 * speculative checkpoint: the secondary snapshot (draft backend or separate MTP block) and, when
				 * the MTP block lives on the target backend, the MTP rows and boundary hidden state inside the
				 * primary snapshot. The trunk part of both snapshots is identical at the same token boundary.
				 */
				const bool inherit_sec = entry->secondary_snap.empty() && !old.secondary_snap.empty();
				const bool inherit_mtp = entry->primary_snap.mtp_boundary_h.empty() &&
							 !old.primary_snap.mtp_boundary_h.empty();
				const size_t merged_bytes =
					entry->tokens.size() * sizeof(int32_t) +
					(inherit_mtp ? old.primary_snap.byte_size() : entry->primary_snap.byte_size()) +
					(inherit_sec ? old.secondary_snap.byte_size() : entry->secondary_snap.byte_size());
				if (merged_bytes > max_bytes_)
					return false;
				if (inherit_sec)
					entry->secondary_snap = old.secondary_snap;
				if (inherit_mtp)
					entry->primary_snap = old.primary_snap;
				new_bytes = entry->byte_size();
				stored = entry;
				Slot slot{std::move(entry), ++use_clock_, new_bytes,
					  /*dirty=*/true, /*disk_hit_pending=*/false};
				cur_bytes_ -= entries_[i].bytes;
				entries_[i] = std::move(slot);
				cur_bytes_ += new_bytes;
				evict_if_needed_locked(dirty_victims);
				goto spill_out;
			}
		}

		if (new_bytes > max_bytes_)
			return false;

		stored = entry;
		Slot slot{std::move(entry), ++use_clock_, new_bytes,
			  /*dirty=*/true, /*disk_hit_pending=*/false};
		cur_bytes_ += new_bytes;
		entries_.push_back(std::move(slot));
		evict_if_needed_locked(dirty_victims);
	}

spill_out:
	if (!dirty_victims.empty())
		spill_victims(dirty_victims, start_disk_gen);
	if (out_entry)
		*out_entry = std::move(stored);
	return true;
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
				       bool has_mtp_primary,
				       const PrefixCacheEntry *self_ptr,
				       bool persisted_only) const
{
	/* Hybrid models require exact boundary matches, so a longer checkpoint
	 * cannot serve prompts diverging at a shorter boundary (e.g., system prompt). */
	if (is_hybrid_ || history_spacing_ == 0u || tokens.empty())
		return false;

	const DraftState self_state{has_secondary, has_mtp_primary};
	auto supersedes = [&](const std::vector<int32_t> &other, DraftState other_state) -> bool {
		if (other.size() <= tokens.size())
			return false;
		if ((other.size() - tokens.size()) >= static_cast<size_t>(history_spacing_))
			return false;
		if (!covers(other_state, self_state))
			return false;
		return std::equal(tokens.begin(), tokens.end(), other.begin());
	};

	if (!persisted_only) {
		for (const auto &slot : entries_) {
			if (slot.entry.get() == self_ptr)
				continue;
			if (supersedes(slot.entry->tokens, draft_state_of(*slot.entry)))
				return true;
		}
	}
	for (const auto &ce : cold_index_) {
		if (supersedes(ce.tokens, draft_state_of(ce)))
			return true;
	}
	return false;
}

const ColdIndexEntry *PrefixCache::find_cold_exact_locked(const std::vector<int32_t> &tokens) const
{
	for (const auto &ce : cold_index_) {
		if (ce.tokens == tokens)
			return &ce;
	}
	return nullptr;
}

bool PrefixCache::cold_has_filename_locked(const std::string &filename) const
{
	for (const auto &ce : cold_index_) {
		if (ce.filename == filename)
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
	/* Any hot RAM entry whose backing .cpx was evicted or purged is no longer
	 * backed on SSD — mark it dirty again so future evictions or flush_to_disk()
	 * persist it instead of dropping the hottest entry. */
	for (const auto &ce : cold_index_) {
		if (std::find(filenames.begin(), filenames.end(), ce.filename) == filenames.end())
			continue;
		for (auto &slot : entries_) {
			if (slot.entry && slot.entry->tokens == ce.tokens)
				slot.dirty = true;
		}
	}
	cold_index_.erase(
		std::remove_if(cold_index_.begin(), cold_index_.end(),
			       [&](const ColdIndexEntry &ce) {
				       return std::find(filenames.begin(), filenames.end(), ce.filename) !=
					      filenames.end();
			       }),
		cold_index_.end());
}

void PrefixCache::spill_victims(
	const std::vector<std::shared_ptr<const PrefixCacheEntry>> &victims,
	uint64_t start_disk_gen)
{
	if (!disk_ || !disk_->is_open() || victims.empty())
		return;

	for (const auto &v : victims) {
		if (!v || v->tokens.empty() || v->primary_snap.empty())
			continue;
		const DraftState vs = draft_state_of(*v);
		std::string existing_cold_file;
		{
			std::lock_guard<std::mutex> lk(mu_);
			if (clear_disk_gen_ != start_disk_gen)
				return;
			/* Avoid overwriting an equivalent or draft-state-bearing SSD copy. */
			if (const ColdIndexEntry *ce = find_cold_exact_locked(v->tokens)) {
				if (covers(draft_state_of(*ce), vs))
					existing_cold_file = ce->filename;
			}
			if (existing_cold_file.empty() &&
			    is_superseded_locked(v->tokens, vs.sec, vs.mtp_pri, v.get(), /*persisted_only=*/false))
				continue;
		}
		if (!existing_cold_file.empty()) {
			disk_->touch(existing_cold_file);
			continue;
		}

		ColdIndexEntry meta{};
		bool skipped_budget = false;
		std::vector<std::string> evicted_local;
		const int rc = disk_->put(v->tokens, v->primary_snap, v->secondary_snap,
					  meta, skipped_budget, &evicted_local);

		std::string remove_stale;
		{
			std::lock_guard<std::mutex> lk(mu_);
			erase_cold_filenames_locked(evicted_local);
			if (clear_disk_gen_ != start_disk_gen) {
				if (rc == 0 && !skipped_budget && meta.file_bytes > 0u)
					remove_stale = meta.filename;
			} else if (rc == 0 && !skipped_budget && meta.file_bytes > 0u) {
				upsert_cold_index_locked(meta);
			}
		}
		if (!remove_stale.empty())
			disk_->remove_file(remove_stale);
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
	std::vector<std::string> clean_backing_files;
	uint64_t start_disk_gen = 0u;
	{
		std::lock_guard<std::mutex> lk(mu_);
		start_disk_gen = clear_disk_gen_;
		for (const auto &slot : entries_) {
			if (!slot.entry)
				continue;
			if (slot.dirty) {
				dirty.push_back(Candidate{slot.entry, slot.last_used_seq});
			} else if (const ColdIndexEntry *ce = find_cold_exact_locked(slot.entry->tokens)) {
				clean_backing_files.push_back(ce->filename);
			}
		}
	}

	/* Refresh mtime on hot clean RAM entries' backing files so they stay warm in global LRU. */
	for (const auto &fname : clean_backing_files)
		disk_->touch(fname);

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
		uint32_t lock_budget_ms = 2000u;
		if (deadline_ms > 0u) {
			const auto now = SteadyClock::now();
			if (now >= deadline)
				break;
			const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
			lock_budget_ms = static_cast<uint32_t>(std::min<int64_t>(rem, 2000));
		}

		const DraftState cs = draft_state_of(*cand.entry);
		std::string existing_cold_file;
		{
			std::lock_guard<std::mutex> lk(mu_);
			if (clear_disk_gen_ != start_disk_gen)
				break;
			/* Skip redundant write / preserve existing secondary-bearing SSD file. */
			if (const ColdIndexEntry *ce = find_cold_exact_locked(cand.entry->tokens)) {
				if (covers(draft_state_of(*ce), cs)) {
					existing_cold_file = ce->filename;
					for (auto &slot : entries_) {
						if (slot.entry.get() == cand.entry.get()) {
							slot.dirty = false;
							break;
						}
					}
				}
			}
			/* During flush, only count ALREADY-PERSISTED SSD entries as superseders, and do
			 * NOT clear dirty on skipped entries so they can still persist if a superseder fails. */
			if (existing_cold_file.empty() &&
			    is_superseded_locked(cand.entry->tokens, cs.sec, cs.mtp_pri, cand.entry.get(),
						 /*persisted_only=*/true)) {
				continue;
			}
		}
		if (!existing_cold_file.empty()) {
			disk_->touch(existing_cold_file);
			continue;
		}

		ColdIndexEntry meta{};
		bool skipped_budget = false;
		std::vector<std::string> evicted_local;
		const int rc = disk_->put(cand.entry->tokens, cand.entry->primary_snap,
					  cand.entry->secondary_snap, meta, skipped_budget,
					  &evicted_local, lock_budget_ms);

		std::string remove_stale;
		{
			std::lock_guard<std::mutex> lk(mu_);
			erase_cold_filenames_locked(evicted_local);
			if (clear_disk_gen_ != start_disk_gen) {
				if (rc == 0 && !skipped_budget && meta.file_bytes > 0u)
					remove_stale = meta.filename;
			} else if (rc == 0 && !skipped_budget && meta.file_bytes > 0u) {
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
		if (!remove_stale.empty())
			disk_->remove_file(remove_stale);
	}
	return flushed;
}

void PrefixCache::clear(bool include_disk)
{
	bool do_clear_disk = false;
	{
		std::lock_guard<std::mutex> lk(mu_);
		++clear_gen_;
		entries_.clear();
		cur_bytes_ = 0u;
		if (include_disk && disk_ && disk_->is_open()) {
			++clear_disk_gen_;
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
