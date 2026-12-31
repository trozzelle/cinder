#include "runtime/scheduler/internal/scheduler_impl.h"
#include "runtime/cache/prefix_cache.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

uint32_t DualGpuEngine::ExecState::count_shared_prefix_blocks(const int32_t *token_ids,
                                                              uint32_t max_tokens) const
{
	if (!token_ids || max_tokens < kKvBlockSize || !topology_)
		return 0u;
	const KvHolderSet kvh = topology_->kv_holders().batch_kv_holders();
	bool have = false;
	uint32_t min_active_shared = 0u;

	for (uint32_t i = 0u; i < kvh.count; ++i) {
		const ComputeBackend *be = kvh.holders[i];
		if (!be)
			continue;
		const KvPoolStats st = be->kv_pool_stats();
		if (st.total_blocks == 0u)
			continue;
		const uint32_t matched = be->count_matching_prefix_blocks(token_ids, max_tokens);
		/*
		 * Warm (refcount == 0) blocks are already included in avail_blocks() and
		 * decrement avail_blocks() when pinned; only Active (refcount >= 1) matching
		 * blocks are truly free to share without consuming avail_blocks(). Since at
		 * most st.warm_blocks of `matched` can be Warm, (matched - min(matched, warm))
		 * is a safe lower bound on zero-cost Active shared blocks and prevents
		 * preemption/resume thrashing on Warm blocks.
		 */
		const uint32_t active_lb =
			(matched > st.warm_blocks) ? (matched - st.warm_blocks) : 0u;
		min_active_shared = have ? std::min(min_active_shared, active_lb) : active_lb;
		have = true;
	}
	return have ? min_active_shared : 0u;
}

void DualGpuEngine::ExecState::save_slot_checkpoint(SlotCtx &slot, uint32_t seq_n,
                                                    bool include_secondary, size_t mtp_h_offset)
{
	if (topology_ && !topology_->discard_lookahead_for_checkpoint(slot.id))
		return;
	if (!eng_.prefix_cache_ || !eng_.prefix_cache_->enabled() ||
	    (slot.resumable.item.req.scope_plan &&
	     slot.resumable.item.req.scope_plan->isolates_prefix_cache()) ||
	    seq_n == 0u || seq_n >= eng_.opts_.context_len ||
	    slot.resumable.processed.size() < seq_n)
		return;

	StateSnapshot ps, ss;
	const bool spec_slot0 =
		(eng_.opts_.mode == ExecMode::Speculative && include_secondary && slot.id == 0u);
	const bool is_mtp = (spec_slot0 && eng_.opts_.draft_mode == DraftMode::Mtp);
	/*
	 * With draft_gpu == target_gpu the MTP block lives on the target backend: its KV rows and the boundary hidden
	 * state ride in the primary snapshot and there is no secondary one.
	 */
	const bool mtp_on_target = (is_mtp && eng_.same_gpu_spec_);
	const uint32_t mtp_n = is_mtp ? (seq_n - 1u) : 0u;
	ComputeBackend *owner = decode_state_backend();
	if (!owner || owner->bind_thread() != 0 ||
	    owner->capture_state_snapshot_slot(slot.id, seq_n, mtp_on_target ? mtp_n : 0u, ps) !=
	            0 ||
	    ps.empty())
		return;
	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() != 0 ||
		    eng_.secondary_->capture_state_snapshot_slot(slot.id, seq_n, 0u, ss) != 0 ||
		    ss.empty())
			return;
	} else if (spec_slot0 && eng_.opts_.draft_mode != DraftMode::DFlash2 &&
	           eng_.opts_.draft_mode != DraftMode::Eagle3 &&
	           (eng_.secondary_ || mtp_on_target)) {
		if (!mtp_on_target && (eng_.secondary_->bind_thread() != 0 ||
		                       eng_.secondary_->capture_state_snapshot_slot(
					       0u, is_mtp ? 0u : seq_n, mtp_n, ss) != 0 ||
		                       ss.empty()))
			return;
		if (is_mtp) {
			if (!slot.mtp_has_prev_h || !eng_.shared_)
				return;
			struct macrdna_metal_buf_info bi{};
			const size_t h_row_bytes =
				static_cast<size_t>(eng_.cfg_.mtp_hidden_dim()) *
				(eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (macrdna_metal_buf_get_info(eng_.shared_, &bi) != 0 || !bi.cpu_ptr ||
			    mtp_h_offset > bi.size || bi.size - mtp_h_offset < h_row_bytes)
				return;
			if (eng_.primary_->kind() == BackendKind::Metal &&
			    eng_.draft_backend()->kind() == BackendKind::Metal &&
			    !bi.is_zero_copy) {
				if (macrdna_metal_buf_sync_to_r9700(eng_.shared_, mtp_h_offset,
				                                    h_row_bytes) != 0)
					return;
			}
			const auto *src = static_cast<const uint8_t *>(bi.cpu_ptr) + mtp_h_offset;
			(mtp_on_target ? ps : ss).mtp_boundary_h.assign(src, src + h_row_bytes);
		}
	}

	std::vector<int32_t> key(slot.resumable.processed.begin(),
	                         slot.resumable.processed.begin() + seq_n);
	std::shared_ptr<const PrefixCacheEntry> stored;
	if (eng_.prefix_cache_->insert(std::move(key), std::move(ps), std::move(ss), &stored)) {
		uint32_t created = 0u;
		if (seq_n > slot.resumable.stats.cached_prompt_tokens)
			created = seq_n - slot.resumable.stats.cached_prompt_tokens;
		slot.resumable.stats.cache_created_tokens =
			std::max(slot.resumable.stats.cache_created_tokens, created);
		if (stored && slot.id < retained_snapshots_.size()) {
			std::lock_guard<std::mutex> lk(slot_meta_mu_);
			retained_snapshots_[slot.id] = std::move(stored);
			slot_statuses_[slot.id].has_snapshot = true;
			slot_statuses_[slot.id].snapshot_tokens =
				static_cast<uint32_t>(retained_snapshots_[slot.id]->tokens.size());
		}
	}
}

void DualGpuEngine::ExecState::commit_slot_kv_blocks(uint32_t slot_id, const int32_t *tokens,
                                                     uint32_t pos_start, uint32_t n_tokens,
                                                     bool include_ext_draft)
{
	if (!tokens || n_tokens == 0u)
		return;
	if (slot_id < slots_.size() && slots_[slot_id] &&
	    slots_[slot_id]->resumable.item.req.scope_plan &&
	    slots_[slot_id]->resumable.item.req.scope_plan->isolates_prefix_cache())
		return;
	const KvHolderSet &kvh = topology_->kv_holders();
	ComputeBackend *owner = kvh.decode_owner;
	if (owner && owner->bind_thread() == 0)
		(void)owner->commit_full_kv_blocks(slot_id, tokens, pos_start, n_tokens);
	if (kvh.dual_layer_split && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->commit_full_kv_blocks(slot_id, tokens, pos_start,
			                                             n_tokens);
	} else if (include_ext_draft && slot_id == 0u && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->commit_full_kv_blocks(0u, tokens, pos_start,
			                                             n_tokens);
	}
}

uint32_t DualGpuEngine::ExecState::try_restore_slot_prefix(SlotCtx &slot, bool solo_spec,
                                                           bool record_miss)
{
	slot.pd_prefix_entry.reset();
	if (slot.resumable.item.req.scope_plan &&
	    slot.resumable.item.req.scope_plan->isolates_prefix_cache())
		return 0u;

	ComputeBackend *owner = decode_state_backend();
	if (!owner)
		return 0u;

	const auto &prompt_ids = prefix_keys(slot.resumable.item.req);
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const bool is_mtp_spec = (solo_spec && eng_.opts_.draft_mode == DraftMode::Mtp);
	/* With draft_gpu == target_gpu the MTP rows and the boundary hidden state live in the primary snapshot. */
	const bool mtp_on_target = (is_mtp_spec && eng_.same_gpu_spec_);
	const bool is_hybrid = is_slot_hybrid(solo_spec);
	const bool sec_is_ls =
		(eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	const bool sec_is_ext = (solo_spec && eng_.opts_.draft_mode == DraftMode::External &&
	                         eng_.secondary_ != nullptr);
	const bool require_sec = sec_is_ls || (solo_spec && eng_.secondary_ != nullptr);
	const PrefixEntryNeeds needs = mtp_on_target ? PrefixEntryNeeds::MtpPrimary
	                                             : (require_sec ? PrefixEntryNeeds::Secondary
	                                                            : PrefixEntryNeeds::Primary);
	const uint32_t sec_sid = sec_is_ext ? 0u : slot.id;
	const bool pri_has_kv = (owner->kv_pool_stats().total_blocks > 0u);
	const bool sec_has_kv =
		((sec_is_ls || sec_is_ext) && eng_.secondary_->kv_pool_stats().total_blocks > 0u);
	const size_t expected_h_row_bytes =
		static_cast<size_t>(eng_.cfg_.mtp_hidden_dim()) *
		(eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t));

	/* Soft affinity: inspect this slot's retained snapshot up front so both the
	 * CoW upgrade threshold check and RAM lookup can consider it consistently. */
	std::shared_ptr<const PrefixCacheEntry> retained_snap;
	uint32_t retained_match_len = 0u;
	if (slot.resumable.item.req.preferred_slot == static_cast<int32_t>(slot.id) &&
	    slot.id < retained_snapshots_.size() && prompt_ids.size() > 1u) {
		std::shared_ptr<const PrefixCacheEntry> slot_snap;
		{
			std::lock_guard<std::mutex> lk(slot_meta_mu_);
			slot_snap = retained_snapshots_[slot.id];
		}
		if (slot_snap && !slot_snap->tokens.empty()) {
			const StateSnapshot &slot_boundary =
				mtp_on_target ? slot_snap->primary_snap : slot_snap->secondary_snap;
			const bool meets_sec = !require_sec || !slot_snap->secondary_snap.empty();
			const bool meets_mtp =
				!is_mtp_spec ||
				slot_boundary.mtp_boundary_h.size() == expected_h_row_bytes;
			if (meets_sec && meets_mtp) {
				const size_t max_u = prompt_ids.size() - 1u;
				size_t match_n = 0u;
				if (is_hybrid) {
					if (slot_snap->tokens.size() <= max_u &&
					    std::equal(slot_snap->tokens.begin(),
					               slot_snap->tokens.end(), prompt_ids.begin()))
						match_n = slot_snap->tokens.size();
				} else {
					const size_t lim =
						std::min(slot_snap->tokens.size(), max_u);
					while (match_n < lim &&
					       slot_snap->tokens[match_n] == prompt_ids[match_n])
						match_n++;
				}
				if (match_n > 0u) {
					retained_snap = std::move(slot_snap);
					retained_match_len = static_cast<uint32_t>(match_n);
				}
			}
		}
	}

	/*
	 * 1. Pure-attention models: attempt zero-copy 0 ms in-VRAM CoW prefix block
	 *    pinning first (works even when host-RAM PrefixCache is disabled).
	 */
	uint32_t vram_matched_kv = 0u;
	uint32_t vram_pinned_pri = 0u;
	uint32_t vram_pinned_sec = 0u;
	if (!is_hybrid && prompt_len > kKvBlockSize && (pri_has_kv || sec_has_kv)) {
		const uint32_t max_match = prompt_len - 1u;
		uint32_t matched_pri = 0u;
		uint32_t matched_sec = 0u;
		if (pri_has_kv && owner->bind_thread() == 0)
			(void)owner->match_and_pin_prefix_blocks(slot.id, prompt_ids.data(),
			                                         max_match, matched_pri);
		if (sec_has_kv) {
			const uint32_t sec_limit = pri_has_kv ? matched_pri : max_match;
			if (sec_limit >= kKvBlockSize && eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->match_and_pin_prefix_blocks(
					sec_sid, prompt_ids.data(), sec_limit, matched_sec);
		}
		uint32_t matched_kv = 0u;
		if (pri_has_kv && sec_has_kv) {
			matched_kv = std::min(matched_pri, matched_sec);
			if (matched_pri > matched_kv && owner->bind_thread() == 0)
				owner->truncate_slot_kv_blocks(slot.id,
				                               matched_kv >> kKvBlockShift);
			if (matched_sec > matched_kv && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->truncate_slot_kv_blocks(
					sec_sid, matched_kv >> kKvBlockShift);
		} else if (pri_has_kv) {
			matched_kv = matched_pri;
		} else {
			matched_kv = matched_sec;
		}
		const PreparedVision *pv_pref = slot.resumable.item.vision.get();
		const uint32_t snapped_kv =
			snap_prefix_to_bidir_boundary(pv_pref, matched_kv, /*block_align=*/true);
		if (snapped_kv < matched_kv) {
			matched_kv = snapped_kv;
			if (pri_has_kv && owner->bind_thread() == 0)
				owner->truncate_slot_kv_blocks(slot.id,
				                               matched_kv >> kKvBlockShift);
			if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->truncate_slot_kv_blocks(
					sec_sid, matched_kv >> kKvBlockShift);
		}
		if (matched_kv > 0u) {
			uint32_t cached_peek = (eng_.prefix_cache_ && eng_.prefix_cache_->enabled())
			                               ? eng_.prefix_cache_->peek_best_match_len(
								 prompt_ids, false, needs)
			                               : 0u;
			if (retained_match_len > cached_peek)
				cached_peek = retained_match_len;
			cached_peek = snap_prefix_to_bidir_boundary(pv_pref, cached_peek,
			                                            /*block_align=*/false);
			if (cached_peek < matched_kv + kKvBlockSize) {
				slot.resumable.stats.prefix_cache_hit = true;
				slot.resumable.stats.cached_prompt_tokens = matched_kv;
				return matched_kv;
			}
			/* A meaningfully longer (>= 1 KV block) RAM/SSD/retained snapshot exists: keep
			 * these pinned VRAM blocks so restore_state_snapshot_slot skips re-copying them,
			 * and fall back to matched_kv if the snapshot disappears or fails. */
			vram_matched_kv = matched_kv;
			vram_pinned_pri = pri_has_kv ? matched_kv : 0u;
			vram_pinned_sec = sec_has_kv ? matched_kv : 0u;
		}
	}

	/* 2. Host-RAM / Persistent SSD PrefixCache lookup (plus optional retained slot snapshot) */
	const bool pc_enabled = (eng_.prefix_cache_ && eng_.prefix_cache_->enabled());
	PrefixSelectionResult sel{};
	if (pc_enabled) {
		const PrefixSelectionInputs sel_in{
			vram_matched_kv,
			retained_snap,
			retained_match_len,
			&bidir_snap_fn,
			slot.resumable.item.vision.get(),
		};
		sel = eng_.prefix_cache_->select_best_candidate(prompt_ids, is_hybrid, needs,
		                                                sel_in);
	} else {
		uint32_t eff_retained = 0u;
		if (retained_snap && retained_match_len > 0u && prompt_ids.size() > 1u)
			eff_retained = bidir_snap_fn(slot.resumable.item.vision.get(),
			                             retained_match_len, is_hybrid);
		if (eff_retained > vram_matched_kv) {
			sel.source = PrefixCandidateSource::Retained;
			sel.entry = std::move(retained_snap);
			sel.match_len = eff_retained;
		} else if (vram_matched_kv > 0u) {
			sel.source = PrefixCandidateSource::VramCow;
			sel.match_len = vram_matched_kv;
		}
	}

	if (sel.source == PrefixCandidateSource::VramCow) {
		slot.resumable.stats.prefix_cache_hit = true;
		slot.resumable.stats.cached_prompt_tokens = sel.match_len;
		return sel.match_len;
	}
	if (sel.source == PrefixCandidateSource::None || !sel.entry || sel.match_len == 0u) {
		if (record_miss && pc_enabled)
			eng_.prefix_cache_->record_miss();
		return 0u;
	}

	std::shared_ptr<const PrefixCacheEntry> hit = std::move(sel.entry);
	const uint32_t cached_len = sel.match_len;

	const StateSnapshot &boundary_snap =
		mtp_on_target ? hit->primary_snap : hit->secondary_snap;
	if ((require_sec && hit->secondary_snap.empty()) ||
	    (is_mtp_spec && boundary_snap.mtp_boundary_h.size() != expected_h_row_bytes)) {
		if (vram_matched_kv > 0u) {
			slot.resumable.stats.prefix_cache_hit = true;
			slot.resumable.stats.cached_prompt_tokens = vram_matched_kv;
			return vram_matched_kv;
		}
		if (record_miss && pc_enabled)
			eng_.prefix_cache_->record_miss();
		return 0u;
	}

	/*
	 * Pin any warm/active full 16-token KV blocks up to (cached_len & ~15) so
	 * restore_state_snapshot_slot skips copying them (pure-attention longer-match
	 * upgrades reuse vram_pinned_pri / vram_pinned_sec directly).
	 */
	const uint32_t full_limit = cached_len & ~(kKvBlockSize - 1u);
	uint32_t pinned_pri = vram_pinned_pri;
	uint32_t pinned_sec = vram_pinned_sec;
	if (is_hybrid && full_limit > 0u) {
		if (pri_has_kv && owner->bind_thread() == 0)
			(void)owner->match_and_pin_prefix_blocks(slot.id, prompt_ids.data(),
			                                         full_limit, pinned_pri);
		if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->match_and_pin_prefix_blocks(
				sec_sid, prompt_ids.data(), full_limit, pinned_sec);
	}

	auto restore_once = [&]() -> int {
		int rc = owner->bind_thread();
		if (rc == 0) {
			rc = owner->restore_state_snapshot_slot(
				slot.id, hit->primary_snap, cached_len,
				pri_has_kv ? (pinned_pri >> kKvBlockShift) : 0u);
		}
		if (rc == 0 && sec_is_ls) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0) {
				rc = eng_.secondary_->restore_state_snapshot_slot(
					slot.id, hit->secondary_snap, cached_len,
					sec_has_kv ? (pinned_sec >> kKvBlockShift) : 0u);
			}
		} else if (rc == 0 && solo_spec && eng_.secondary_) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0) {
				rc = eng_.secondary_->restore_state_snapshot_slot(
					0u, hit->secondary_snap, cached_len,
					sec_has_kv ? (pinned_sec >> kKvBlockShift) : 0u);
			}
		}
		return rc;
	};

	int rrc = restore_once();
	if (rrc == -ENOSPC) {
		if (pri_has_kv && owner->bind_thread() == 0)
			owner->truncate_slot_kv_blocks(slot.id, pinned_pri >> kKvBlockShift);
		if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->truncate_slot_kv_blocks(sec_sid,
			                                         pinned_sec >> kKvBlockShift);
		const uint32_t need_blks = KvBlockPool::blocks_for_tokens(cached_len);
		const uint32_t pinned_min =
			(pri_has_kv && sec_has_kv)
				? std::min(pinned_pri >> kKvBlockShift, pinned_sec >> kKvBlockShift)
				: (pri_has_kv ? (pinned_pri >> kKvBlockShift)
		                              : (sec_has_kv ? (pinned_sec >> kKvBlockShift) : 0u));
		const uint32_t unpinned = (need_blks > pinned_min) ? (need_blks - pinned_min) : 1u;
		const uint32_t avail_blks =
			solo_spec ? min_avail_kv_blocks() : min_avail_kv_blocks_for_batch();
		const uint32_t deficit = (unpinned > avail_blks) ? (unpinned - avail_blks) : 1u;
		if (try_grow_kv_pool(deficit) == 0)
			rrc = restore_once();
	}
	if (rrc == 0 && is_mtp_spec && eng_.shared_) {
		struct macrdna_metal_buf_info bi{};
		rrc = macrdna_metal_buf_get_info(eng_.shared_, &bi);
		if (rrc == 0 && (!bi.cpu_ptr || bi.size < expected_h_row_bytes))
			rrc = -EIO;
		if (rrc == 0) {
			std::memcpy(bi.cpu_ptr, boundary_snap.mtp_boundary_h.data(),
			            expected_h_row_bytes);
			rrc = topology_detail::sync_shared_direction(eng_.shared_, BackendKind::Cpu,
			                                             eng_.draft_backend()->kind(),
			                                             0u, expected_h_row_bytes);
		}
		if (rrc == 0)
			slot.mtp_has_prev_h = true;
	}

	if (rrc != 0) {
		if (vram_matched_kv > 0u && !is_hybrid) {
			/* Pinned CoW blocks below vram_matched_kv were never modified by restore;
			 * release only newly allocated blocks above them and preserve the VRAM hit. */
			const uint32_t keep_blks = vram_matched_kv >> kKvBlockShift;
			if (pri_has_kv && owner->bind_thread() == 0)
				owner->truncate_slot_kv_blocks(slot.id, keep_blks);
			if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->truncate_slot_kv_blocks(sec_sid, keep_blks);
			slot.resumable.stats.prefix_cache_hit = true;
			slot.resumable.stats.cached_prompt_tokens = vram_matched_kv;
			return vram_matched_kv;
		}
		/* Roll back any pinned/partial blocks cleanly (e.g. on -ENOSPC) */
		if (owner->bind_thread() == 0)
			owner->reset_slot(slot.id);
		if (sec_is_ls && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(slot.id);
		else if (solo_spec && eng_.secondary_ && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
		if (record_miss && pc_enabled)
			eng_.prefix_cache_->record_miss();
		return 0u;
	}

	/* Seal newly restored full blocks so subsequent slots can share them via CoW */
	if (full_limit > 0u) {
		if (pri_has_kv && full_limit > pinned_pri && owner->bind_thread() == 0)
			(void)owner->commit_full_kv_blocks(slot.id, prompt_ids.data(), pinned_pri,
			                                   full_limit - pinned_pri);
		if (sec_has_kv && full_limit > pinned_sec && eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->commit_full_kv_blocks(
				sec_sid, prompt_ids.data(), pinned_sec, full_limit - pinned_sec);
	}

	if (is_disagg_mode())
		slot.pd_prefix_entry = hit;
	if (pc_enabled)
		eng_.prefix_cache_->record_hit(hit, cached_len);
	slot.resumable.stats.prefix_cache_hit = true;
	slot.resumable.stats.cached_prompt_tokens = cached_len;
	return cached_len;
}

} /* namespace cinder */
