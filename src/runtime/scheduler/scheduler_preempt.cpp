#include "runtime/scheduler/internal/scheduler_impl.h"
#include "runtime/cache/kv_swap_store.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

uint32_t DualGpuEngine::ExecState::pick_victim_slot(bool require_has_blocks) const
{
	auto select = [&](bool skip_slot0) -> uint32_t {
		uint32_t best = UINT32_MAX;
		for (uint32_t s = 0u; s < max_slots_; s++) {
			if (skip_slot0 && s == 0u)
				continue;
			const auto &sl = *slots_[s];
			if (sl.state == SlotState::Empty || sl.state == SlotState::RemotePrefilling)
				continue;
			if (require_has_blocks && sl.resumable.pos == 0u)
				continue;
			if (best == UINT32_MAX) {
				best = s;
				continue;
			}
			const auto &cur = *slots_[best];
			const bool sl_pf = (sl.state == SlotState::Prefilling);
			const bool cur_pf = (cur.state == SlotState::Prefilling);
			if (sl_pf != cur_pf) {
				if (sl_pf)
					best = s;
			} else if (sl.resumable.stats.generated_tokens !=
			           cur.resumable.stats.generated_tokens) {
				if (sl.resumable.stats.generated_tokens <
				    cur.resumable.stats.generated_tokens)
					best = s;
			} else if (s > best) {
				best = s;
			}
		}
		return best;
	};

	uint32_t v = select(/*skip_slot0=*/true);
	if (v != UINT32_MAX)
		return v;
	return select(/*skip_slot0=*/false);
}

int DualGpuEngine::ExecState::try_grow_kv_pool(uint32_t deficit_blocks)
{
	const KvHolderSet kvh = topology_ ? topology_->kv_holders() : KvHolderSet{};
	const bool dual_ls = kvh.dual_layer_split;
	ComputeBackend *pri = kvh.decode_owner;
	if (!pri)
		return -ENOTSUP;

	const KvPoolStats ps = pri->kv_pool_stats();
	const KvPoolStats ss = dual_ls ? eng_.secondary_->kv_pool_stats() : KvPoolStats{};
	const bool pri_has_kv = (ps.total_blocks > 0u);
	const bool sec_has_kv = (dual_ls && ss.total_blocks > 0u);
	if (!pri_has_kv && !sec_has_kv)
		return -ENOSPC;

	uint32_t cur_common = UINT32_MAX;
	uint32_t max_common = UINT32_MAX;
	if (pri_has_kv) {
		if (ps.total_blocks >= ps.max_blocks)
			return -ENOSPC;
		cur_common = std::min(cur_common, ps.total_blocks);
		max_common = std::min(max_common, ps.max_blocks);
	}
	if (sec_has_kv) {
		if (ss.total_blocks >= ss.max_blocks)
			return -ENOSPC;
		cur_common = std::min(cur_common, ss.total_blocks);
		max_common = std::min(max_common, ss.max_blocks);
	}
	if (cur_common >= max_common)
		return -ENOSPC;

	const uint32_t need_min =
		cur_common + std::max<uint32_t>(1u, deficit_blocks) + kDecodeHeadroomBlocks;
	const uint32_t doubled = (cur_common <= max_common / 2u) ? (cur_common * 2u) : max_common;
	uint32_t target = std::max(doubled, need_min);
	const uint32_t gran = (max_common >= 128u) ? 64u : 1u;
	target = ((target + gran - 1u) / gran) * gran;
	target = std::min(target, max_common);
	if (target <= cur_common)
		return -ENOSPC;

	int rc = 0;
	if (pri_has_kv && ps.total_blocks < target) {
		rc = pri->bind_thread();
		if (rc == 0)
			rc = pri->grow_kv_pool(target);
	}
	if (rc == 0 && sec_has_kv && ss.total_blocks < target) {
		rc = eng_.secondary_->bind_thread();
		if (rc == 0)
			rc = eng_.secondary_->grow_kv_pool(target);
	}
	eng_.refresh_kv_pool_stats();
	return rc;
}

Slot0EvalTarget DualGpuEngine::ExecState::resolve_slot0_eval_target(bool use_decode_backend) const
{
	if (topology_)
		return topology_->resolve_slot0_eval_target(use_decode_backend);
	return Slot0EvalTarget{eng_.primary_.get(), nullptr, false};
}

int DualGpuEngine::ExecState::reserve_slot0_or_grow(const Slot0EvalTarget &eval, uint32_t end_pos)
{
	const BatchItem item{0u, end_pos};
	auto reserve_once = [&]() -> int {
		int rc = eval.util_be->bind_thread();
		if (rc == 0)
			rc = eval.util_be->reserve_batch_kv_blocks(&item, 1u);
		if (rc == 0 && eval.dual_kv && eval.secondary_kv) {
			rc = eval.secondary_kv->bind_thread();
			if (rc == 0)
				rc = eval.secondary_kv->reserve_batch_kv_blocks(&item, 1u);
		}
		return rc;
	};
	int rc = reserve_once();
	if (rc == -ENOSPC) {
		const uint32_t need_blks = KvBlockPool::blocks_for_tokens(end_pos + 1u);
		uint32_t deficit = 1u;
		const KvPoolStats ups = eval.util_be->kv_pool_stats();
		if (ups.total_blocks > 0u && need_blks > ups.total_blocks)
			deficit = std::max(deficit, need_blks - ups.total_blocks);
		if (eval.dual_kv && eval.secondary_kv) {
			const KvPoolStats sps = eval.secondary_kv->kv_pool_stats();
			if (sps.total_blocks > 0u && need_blks > sps.total_blocks)
				deficit = std::max(deficit, need_blks - sps.total_blocks);
		}
		if (try_grow_kv_pool(deficit) == 0)
			rc = reserve_once();
	}
	return rc;
}

void DualGpuEngine::ExecState::maybe_prefetch_preempted()
{
	if (preempted_.empty() || !eng_.kv_swap_store_)
		return;
	if (cancel_all_flag_.load(std::memory_order_acquire))
		return;
	const auto &front = *preempted_.front();
	if (front.swap_handle == 0u || is_req_cancelled(front.resumable.item.req))
		return;
	eng_.kv_swap_store_->prefetch(front.swap_handle);
}

int DualGpuEngine::ExecState::preempt_victim_slot(uint32_t victim_id, std::string *err)
{
	if (topology_) {
		if (const int rb_rc =
		            topology_->discard_lookahead_or_abort_owner(&victim_id, 1u, err);
		    rb_rc != 0)
			return rb_rc;
		topology_->on_slot_reset(victim_id);
	}
	auto &v = *slots_[victim_id];
	if (v.state == SlotState::Empty)
		return 0;

	if (victim_id == 0u && v.speculative_eligible)
		transition_slot0_from_spec(v);

	auto pre = std::make_unique<PreemptedSlot>();
	ComputeBackend *owner = decode_state_backend();
	if (v.resumable.pos > 0u) {
		if (!eng_.kv_swap_store_) {
			set_err(err, "kv swap store unavailable for preempted slot");
			return -EIO;
		}
		StateSnapshot pri_snap;
		StateSnapshot sec_snap;
		int rc = owner->bind_thread();
		if (rc == 0)
			rc = owner->capture_state_snapshot_slot(victim_id, v.resumable.pos, 0u,
			                                        pri_snap);
		if (rc == 0 && eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0)
				rc = eng_.secondary_->capture_state_snapshot_slot(
					victim_id, v.resumable.pos, 0u, sec_snap);
		}
		if (rc != 0) {
			set_err(err, "failed to capture state snapshot for preempted slot (" +
			                     std::to_string(rc) + ")");
			return rc;
		}
		pre->swap_priority = ++swap_priority_seq_;
		pre->swap_handle = eng_.kv_swap_store_->put(
			std::move(pri_snap), std::move(sec_snap), pre->swap_priority);
	}

	if (owner->bind_thread() == 0)
		owner->reset_slot(victim_id);
	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(victim_id);
	} else if (eng_.opts_.mode == ExecMode::Speculative && victim_id == 0u && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
	}

	pre->resumable = std::move(v.resumable);
	pre->resume_state = v.state;

	v.clear();
	preempted_.push_front(std::move(pre));
	kv_preemptions_total_.fetch_add(1u, std::memory_order_relaxed);
	update_status_gauges();
	return 0;
}

int DualGpuEngine::ExecState::reserve_or_preempt(const BatchItem *items, uint32_t n_items,
                                                 bool &preempted_any, std::string *err,
                                                 uint32_t prefill_self_slot, bool decode_phase)
{
	preempted_any = false;
	if (n_items == 0u)
		return 0;

	(void)decode_phase;
	const KvHolderSet kvh = topology_ ? topology_->kv_holders() : KvHolderSet{};
	const bool pd_decode = (is_disagg_mode() && eng_.secondary_ != nullptr);
	const bool dual_ls = kvh.dual_layer_split;
	int rc = 0;
	if (pd_decode) {
		rc = eng_.secondary_->bind_thread();
		if (rc == 0)
			rc = eng_.secondary_->reserve_batch_kv_blocks(items, n_items);
	} else if (dual_ls && (!eng_.primary_->can_reserve_batch_kv_blocks(items, n_items) ||
	                       !eng_.secondary_->can_reserve_batch_kv_blocks(items, n_items))) {
		rc = -ENOSPC;
	} else {
		rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->reserve_batch_kv_blocks(items, n_items);
		if (rc == 0 && dual_ls) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0)
				rc = eng_.secondary_->reserve_batch_kv_blocks(items, n_items);
		}
	}
	if (rc == 0)
		return 0;
	if (rc == -ENOSPC) {
		/* Attempt dynamic KV pool growth before preempting any active slot. */
		uint32_t need_extra = 0u;
		for (uint32_t i = 0u; i < n_items; i++) {
			const uint32_t req_blks = KvBlockPool::blocks_for_tokens(items[i].pos + 1u);
			const uint32_t cur_blks =
				(items[i].slot_id < slots_.size())
					? KvBlockPool::blocks_for_tokens(
						  slots_[items[i].slot_id]->resumable.pos)
					: 0u;
			if (req_blks > cur_blks)
				need_extra += (req_blks - cur_blks);
		}
		const uint32_t avail = min_avail_kv_blocks_for_batch();
		const uint32_t deficit = (need_extra > avail) ? (need_extra - avail) : 1u;
		if (try_grow_kv_pool(deficit) == 0) {
			if (pd_decode) {
				rc = eng_.secondary_->bind_thread();
				if (rc == 0)
					rc = eng_.secondary_->reserve_batch_kv_blocks(items,
					                                              n_items);
			} else if (dual_ls &&
			           (!eng_.primary_->can_reserve_batch_kv_blocks(items, n_items) ||
			            !eng_.secondary_->can_reserve_batch_kv_blocks(items,
			                                                          n_items))) {
				rc = -ENOSPC;
			} else {
				rc = eng_.primary_->bind_thread();
				if (rc == 0)
					rc = eng_.primary_->reserve_batch_kv_blocks(items, n_items);
				if (rc == 0 && dual_ls) {
					rc = eng_.secondary_->bind_thread();
					if (rc == 0)
						rc = eng_.secondary_->reserve_batch_kv_blocks(
							items, n_items);
				}
			}
			if (rc == 0)
				return 0;
		}
	}
	if (rc != -ENOSPC) {
		set_err(err, "reserve_batch_kv_blocks failed (" + std::to_string(rc) + ")");
		return rc;
	}

	const uint32_t n_act = count_active_slots();
	if (n_act <= 1u) {
		/* Sole active slot hit physical KV pool limit -> finish cleanly (finish_reason="length") */
		for (uint32_t s = 0u; s < max_slots_; s++) {
			if (slots_[s]->state != SlotState::Empty) {
				finish_slot(s, 0, "");
				break;
			}
		}
		preempted_any = true;
		return 0;
	}

	/* If a fresh prefill slot (pos == 0) triggered -ENOSPC, defer itself cleanly first */
	if (prefill_self_slot < max_slots_ &&
	    slots_[prefill_self_slot]->state == SlotState::Prefilling &&
	    slots_[prefill_self_slot]->resumable.pos == 0u) {
		int prc = preempt_victim_slot(prefill_self_slot, err);
		if (prc != 0)
			return prc;
		preempted_any = true;
		return 0;
	}

	uint32_t slots_with_blocks = 0u;
	for (uint32_t s = 0u; s < max_slots_; s++) {
		if (slots_[s]->state != SlotState::Empty &&
		    (slots_[s]->resumable.pos > 0u ||
		     slots_[s]->state == SlotState::RemotePrefilling))
			slots_with_blocks++;
	}

	uint32_t victim = pick_victim_slot(/*require_has_blocks=*/true);
	if (victim == UINT32_MAX)
		victim = pick_victim_slot(/*require_has_blocks=*/false);
	if (victim == UINT32_MAX)
		return -ENOSPC;

	if (slots_with_blocks <= 1u) {
		/* Only one slot holds all KV blocks and still exceeded physical pool capacity */
		finish_slot(victim, 0, "");
		preempted_any = true;
		return 0;
	}

	int prc = preempt_victim_slot(victim, err);
	if (prc != 0)
		return prc;
	preempted_any = true;
	return 0;
}

bool DualGpuEngine::ExecState::try_resume_preempted(uint32_t free_sid, bool has_external_waiters)
{
	if (preempted_.empty())
		return false;

	auto &pre = *preempted_.front();
	const uint32_t total_blks = min_total_kv_blocks_for_batch();
	const uint32_t active_now = count_active_slots();
	const uint32_t restore_blks = KvBlockPool::blocks_for_tokens(pre.resumable.pos);
	const uint32_t prompt_blks = KvBlockPool::blocks_for_tokens(
		static_cast<uint32_t>(pre.resumable.item.req.prompt_ids.size()));
	const uint32_t target_blks = (pre.resume_state == SlotState::Prefilling)
	                                     ? std::max(restore_blks, prompt_blks)
	                                     : restore_blks;
	const uint32_t full_limit = pre.resumable.pos & ~(kKvBlockSize - 1u);
	const bool isolate_kv = pre.resumable.item.req.scope_plan &&
	                        pre.resumable.item.req.scope_plan->isolates_prefix_cache();
	uint32_t shared_blks = 0u;
	if (!isolate_kv && full_limit > 0u && pre.resumable.processed.size() >= full_limit)
		shared_blks =
			count_shared_prefix_blocks(pre.resumable.processed.data(), full_limit);
	const uint32_t unshared_target =
		(target_blks > shared_blks) ? (target_blks - shared_blks) : 0u;
	const uint32_t need_blks = unshared_target + kDecodeHeadroomBlocks;
	const uint32_t avail_blks = min_avail_kv_blocks_for_batch();
	const uint32_t uncommitted = count_uncommitted_prefill_blocks();
	const uint32_t eff_avail = (avail_blks > uncommitted) ? (avail_blks - uncommitted) : 0u;

	/*
	 * Only defer when active_now > 0u; when zero slots are active, fall through to
	 * restore (or clean error-completion) so step_once() can never busy-spin.
	 */
	if (active_now > 0u && total_blks > 0u && eff_avail < need_blks) {
		const uint32_t deficit = need_blks - eff_avail;
		if (try_grow_kv_pool(deficit) != 0) {
			maybe_prefetch_preempted();
			return false;
		}
		const uint32_t new_avail = min_avail_kv_blocks_for_batch();
		const uint32_t new_eff = (new_avail > uncommitted) ? (new_avail - uncommitted) : 0u;
		if (new_eff < need_blks) {
			maybe_prefetch_preempted();
			return false;
		}
	}

	/* Atomically claim free_sid under slot_meta_mu_ so concurrent /slots operations
	 * see it as busy while backend state is restored (rolled back on early return). */
	{
		std::lock_guard<std::mutex> lk(slot_meta_mu_);
		if (free_sid >= max_slots_ || slot_installing_[free_sid] ||
		    slot_statuses_[free_sid].is_processing)
			return false;
		slot_statuses_[free_sid].is_processing = true;
	}
	bool commit_slot = false;
	struct ClaimRollback {
		std::mutex &mu;
		std::vector<BatchSlotStatus> &statuses;
		uint32_t sid;
		bool &committed;
		~ClaimRollback()
		{
			if (!committed) {
				std::lock_guard<std::mutex> lk(mu);
				statuses[sid].is_processing = false;
			}
		}
	} claim_guard{slot_meta_mu_, slot_statuses_, free_sid, commit_slot};

	if (eng_.opts_.mode == ExecMode::Speculative && slots_[0]->state != SlotState::Empty &&
	    slots_[0]->speculative_eligible) {
		transition_slot0_from_spec(*slots_[0]);
	}

	const KvHolderSet kvh = topology_ ? topology_->kv_holders() : KvHolderSet{};
	ComputeBackend *owner = kvh.decode_owner;
	const bool sec_is_ls = kvh.dual_layer_split;
	const bool pri_has_kv = (owner && owner->kv_pool_stats().total_blocks > 0u);
	const bool sec_has_kv = (sec_is_ls && eng_.secondary_->kv_pool_stats().total_blocks > 0u);

	if (pre.resumable.pos > 0u) {
		uint32_t pinned_pri = 0u;
		uint32_t pinned_sec = 0u;
		if (!isolate_kv && full_limit > 0u &&
		    pre.resumable.processed.size() >= full_limit) {
			if (pri_has_kv && owner->bind_thread() == 0)
				(void)owner->match_and_pin_prefix_blocks(
					free_sid, pre.resumable.processed.data(), full_limit,
					pinned_pri);
			if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->match_and_pin_prefix_blocks(
					free_sid, pre.resumable.processed.data(), full_limit,
					pinned_sec);
		}

		StateSnapshot pri_snap;
		StateSnapshot sec_snap;
		int rrc = 0;
		if (pre.swap_handle != 0u && eng_.kv_swap_store_)
			rrc = eng_.kv_swap_store_->peek(pre.swap_handle, pri_snap, sec_snap);
		else
			rrc = -EIO;

		auto rollback_owner_to_pinned = [&]() {
			if (!owner || owner->bind_thread() != 0)
				return;
			if (pri_has_kv && pinned_pri > 0u)
				owner->truncate_slot_kv_blocks(free_sid,
				                               pinned_pri >> kKvBlockShift);
			else
				owner->reset_slot(free_sid);
		};
		auto rollback_both_to_pinned = [&]() {
			rollback_owner_to_pinned();
			if (sec_is_ls && eng_.secondary_ && eng_.secondary_->bind_thread() == 0) {
				if (sec_has_kv && pinned_sec > 0u)
					eng_.secondary_->truncate_slot_kv_blocks(
						free_sid, pinned_sec >> kKvBlockShift);
				else
					eng_.secondary_->reset_slot(free_sid);
			}
		};

		auto restore_preempted_once = [&]() -> int {
			int rc = owner->bind_thread();
			if (rc == 0) {
				rc = owner->restore_state_snapshot_slot(
					free_sid, pri_snap, pre.resumable.pos,
					pri_has_kv ? (pinned_pri >> kKvBlockShift) : 0u);
			}
			if (rc == 0 && sec_is_ls) {
				rc = eng_.secondary_->bind_thread();
				if (rc == 0) {
					rc = eng_.secondary_->restore_state_snapshot_slot(
						free_sid, sec_snap, pre.resumable.pos,
						sec_has_kv ? (pinned_sec >> kKvBlockShift) : 0u);
				}
				if (rc != 0)
					rollback_owner_to_pinned();
			}
			return rc;
		};
		if (rrc == 0)
			rrc = restore_preempted_once();
		if (rrc == -ENOSPC) {
			rollback_both_to_pinned();
			const uint32_t pinned_min =
				(pri_has_kv && sec_has_kv)
					? std::min(pinned_pri >> kKvBlockShift,
			                           pinned_sec >> kKvBlockShift)
					: (pri_has_kv ? (pinned_pri >> kKvBlockShift)
			                              : (sec_has_kv ? (pinned_sec >> kKvBlockShift)
			                                            : 0u));
			const uint32_t unpinned =
				(restore_blks > pinned_min) ? (restore_blks - pinned_min) : 1u;
			const uint32_t cur_avail = min_avail_kv_blocks_for_batch();
			const uint32_t deficit =
				(unpinned > cur_avail) ? (unpinned - cur_avail) : 1u;
			if (try_grow_kv_pool(deficit) == 0)
				rrc = restore_preempted_once();
		}

		if (rrc != 0) {
			if (owner->bind_thread() == 0)
				owner->reset_slot(free_sid);
			if (sec_is_ls && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->reset_slot(free_sid);
			if (rrc == -ENOSPC && active_now > 0u) {
				if (pre.swap_handle != 0u && eng_.kv_swap_store_)
					eng_.kv_swap_store_->abort_take(pre.swap_handle);
				return false; /* keep pre.swap_handle & .cswp intact while waiting */
			}
			auto failed = std::move(preempted_.front());
			preempted_.pop_front();
			if (failed->swap_handle != 0u && eng_.kv_swap_store_) {
				eng_.kv_swap_store_->commit_take(failed->swap_handle);
				failed->swap_handle = 0u;
			}
			maybe_prefetch_preempted();
			if (failed->resumable.decode_timing) {
				failed->resumable.stats.decode_ms =
					elapsed_ms(failed->resumable.decode_t0, SteadyClock::now());
				failed->resumable.decode_timing = false;
			} else if (failed->resumable.prefill_timing) {
				failed->resumable.stats.prefill_ms = elapsed_ms(
					failed->resumable.prefill_t0, SteadyClock::now());
				failed->resumable.prefill_timing = false;
			}
			const bool clean_len_stop =
				(rrc == -ENOSPC && failed->resumable.stats.generated_tokens > 0u);
			if (clean_len_stop && failed->resumable.stop_filter.active() &&
			    !failed->resumable.stop_filter.stopped() &&
			    !failed->resumable.stats.cancelled)
				emit_stop_tail(failed->resumable.stop_filter,
				               failed->resumable.samp, failed->resumable.item);
			if (failed->resumable.stats.stopped_by_sequence)
				failed->resumable.stats.cancelled = false;
			eng_.release_request_loras(failed->resumable.item.resolved_loras);
			eng_.sweep_draining_loras();
			auto cb = std::move(failed->resumable.item.on_done);
			RunStats st = std::move(failed->resumable.stats);
			update_status_gauges(has_external_waiters);
			if (cb) {
				if (clean_len_stop)
					cb(0, st, "");
				else
					cb(rrc, st, "failed to restore preempted slot state");
			}
			return true;
		}

		if (pre.swap_handle != 0u && eng_.kv_swap_store_) {
			eng_.kv_swap_store_->commit_take(pre.swap_handle);
			pre.swap_handle = 0u;
		}

		if (!isolate_kv && full_limit > 0u &&
		    pre.resumable.processed.size() >= full_limit) {
			if (pri_has_kv && full_limit > pinned_pri && owner->bind_thread() == 0)
				(void)owner->commit_full_kv_blocks(
					free_sid, pre.resumable.processed.data(), pinned_pri,
					full_limit - pinned_pri);
			if (sec_has_kv && full_limit > pinned_sec &&
			    eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->commit_full_kv_blocks(
					free_sid, pre.resumable.processed.data(), pinned_sec,
					full_limit - pinned_sec);
		}
	} else {
		if (owner->bind_thread() == 0)
			owner->reset_slot(free_sid);
		if (sec_is_ls && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(free_sid);
	}

	auto resumed = std::move(preempted_.front());
	preempted_.pop_front();

	auto &slot = *slots_[free_sid];
	slot.clear();
	slot.id = free_sid;
	slot.state = resumed->resume_state;
	slot.resumable = std::move(resumed->resumable);
	slot.speculative_eligible = false;
	commit_slot = true;
	return true;
}

} /* namespace cinder */
