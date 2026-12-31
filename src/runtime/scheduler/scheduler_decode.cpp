#include "runtime/scheduler/internal/scheduler_impl.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

int DualGpuEngine::ExecState::run_decode_batches_grouped(const std::vector<uint32_t> &dec_slots,
                                                         std::string *err)
{
	if (dec_slots.empty())
		return 0;
	auto run_group = [&](const std::vector<uint32_t> &g, std::string *gerr) -> int {
		if (can_multislot_spec(g))
			return run_speculative_round_batched(g, gerr);
		return run_decode_batch(g, gerr);
	};
	/* Fast path: single homogeneous group when all decoding slots share the same LoRA bindings */
	const auto &first_b = slots_[dec_slots[0]]->resumable.item.resolved_loras;
	bool all_same = true;
	for (size_t i = 1u; i < dec_slots.size(); i++) {
		if (!lora_bindings_equal(first_b,
		                         slots_[dec_slots[i]]->resumable.item.resolved_loras)) {
			all_same = false;
			break;
		}
	}
	if (all_same)
		return run_group(dec_slots, err);

	/* Partition active decoding slots into homogeneous sub-batches by active LoRA set */
	std::vector<std::vector<uint32_t>> groups;
	for (uint32_t sid : dec_slots) {
		const auto &b = slots_[sid]->resumable.item.resolved_loras;
		bool placed = false;
		for (auto &g : groups) {
			if (lora_bindings_equal(b, slots_[g[0]]->resumable.item.resolved_loras)) {
				g.push_back(sid);
				placed = true;
				break;
			}
		}
		if (!placed)
			groups.push_back({sid});
	}
	for (const auto &g : groups) {
		std::string gerr;
		int rc = run_group(g, &gerr);
		if (rc != 0) {
			set_err(err, gerr);
			for (uint32_t sid : g)
				finish_slot(sid, rc, gerr);
		}
	}
	return 0;
}

int DualGpuEngine::ExecState::run_decode_batch(const std::vector<uint32_t> &dec_slots_in,
                                               std::string *err)
{
	std::vector<uint32_t> dec_slots = dec_slots_in;
	BatchItem items[kMaxBatchSlots];
	int32_t toks[kMaxBatchSlots];
	uint32_t B = 0u;

	if (topology_) {
		std::vector<BatchItem> probe_items(dec_slots.size());
		std::vector<int32_t> probe_toks(dec_slots.size());
		for (size_t i = 0u; i < dec_slots.size(); ++i) {
			const auto &sl = *slots_[dec_slots[i]];
			probe_items[i] = BatchItem{sl.id, sl.resumable.pos};
			probe_toks[i] = sl.resumable.cur_tok;
		}
		const int rb_rc = topology_->prepare_decode_step(dec_slots, probe_items.data(),
		                                                 probe_toks.data(), err);
		if (rb_rc != 0)
			return rb_rc;
	}

	/* Atomically reserve KV blocks across primary (+ secondary in LayerSplit), preempting on -ENOSPC */
	for (;;) {
		dec_slots.erase(std::remove_if(dec_slots.begin(), dec_slots.end(),
		                               [&](uint32_t sid) {
						       return slots_[sid]->state !=
			                                      SlotState::Decoding;
					       }),
		                dec_slots.end());
		B = static_cast<uint32_t>(dec_slots.size());
		if (B == 0u)
			return 0;
		for (uint32_t i = 0u; i < B; i++) {
			const auto &slot = *slots_[dec_slots[i]];
			items[i] = BatchItem{slot.id, slot.resumable.pos};
			toks[i] = slot.resumable.cur_tok;
		}
		bool preempted_any = false;
		int rrc = reserve_or_preempt(items, B, preempted_any, err, UINT32_MAX,
		                             /*decode_phase=*/true);
		if (rrc != 0)
			return rrc;
		if (!preempted_any)
			break;
	}

	const uint32_t V = eng_.cfg_.vocab_size;
	uint32_t dec_compact_topk = 0u;
	if (eng_.opts_.head_screen != HeadScreenMode::Off && !eng_.opts_.dump_logits) {
		bool all_ok = true;
		for (uint32_t i = 0u; i < B; i++) {
			const auto &sl = *slots_[dec_slots[i]];
			const uint32_t need_k = compact_topk_needed(
				sl.resumable.item.req, sl.resumable.samp, sl.resumable.eff_opts,
				eng_.opts_.head_screen, eng_.opts_.dump_logits);
			if (need_k == 0u) {
				all_ok = false;
				dec_compact_topk = 0u;
				break;
			}
			dec_compact_topk = std::max(dec_compact_topk, need_k);
		}
		if (!all_ok)
			dec_compact_topk = 0u;
	}
	bool dec_used_compact = false;
	if (dec_compact_topk == 0u)
		batch_logits_.resize(static_cast<size_t>(B) * V);

	bool include_primary_lora = true;
	bool include_secondary_lora = false;
	if (topology_)
		topology_->lora_targets(/*is_eval_utility=*/false, /*use_decode_backend=*/false,
		                        include_primary_lora, include_secondary_lora);
	int rc = apply_loras_for_step(slots_[dec_slots[0]]->resumable.item.resolved_loras,
	                              include_primary_lora, include_secondary_lora, err);
	if (rc != 0)
		return rc;

	bool any_dec_scope = false;
	bool any_dec_capture = false;
	const scope::ScopePlan *dec_plans[kMaxBatchSlots]{};
	scope::ScopeStepCapture *dec_cap_ptrs[kMaxBatchSlots]{};
	std::vector<scope::ScopeStepCapture> dec_caps;
	for (uint32_t i = 0u; i < B; i++) {
		const auto &slot = *slots_[dec_slots[i]];
		if (!slot.resumable.item.req.scope_plan)
			continue;
		const bool item_cap = static_cast<bool>(slot.resumable.item.on_scope_token) &&
		                      slot.resumable.item.req.scope_plan->active();
		const bool item_int = slot.resumable.item.req.scope_plan->has_intervention();
		if (item_cap || item_int) {
			any_dec_scope = true;
			dec_plans[i] = slot.resumable.item.req.scope_plan.get();
		}
		if (item_cap)
			any_dec_capture = true;
	}
	if (any_dec_capture) {
		dec_caps.resize(B);
		for (uint32_t i = 0u; i < B; i++) {
			const auto &slot = *slots_[dec_slots[i]];
			if (slot.resumable.item.on_scope_token && dec_plans[i] &&
			    dec_plans[i]->active())
				dec_cap_ptrs[i] = &dec_caps[i];
		}
	}

	bool solo_spec_launched = false;
	DecodeStepContext dctx{};
	dctx.slot_ids = dec_slots.data();
	dctx.items = items;
	dctx.tokens = toks;
	dctx.n_items = B;
	dctx.compact_topk = dec_compact_topk;
	dctx.any_scope = any_dec_scope;
	dctx.scope_plans = dec_plans;
	dctx.scope_caps = dec_cap_ptrs;
	dctx.logits_out = &batch_logits_;
	dctx.compact_rows_out = &batch_compact_rows_;
	dctx.used_compact_out = &dec_used_compact;
	dctx.solo_spec_launched_out = &solo_spec_launched;
	dctx.err = err;
	rc = topology_->run_decode_batch(dctx);

	if (rc != 0) {
		if (err && err->empty())
			set_err(err, "batcher decode step failed (" + std::to_string(rc) + ")");
		return rc;
	}

	eng_.refresh_kv_pool_stats();
	for (uint32_t i = 0u; i < B; i++) {
		const uint32_t sid = dec_slots[i];
		auto &slot = *slots_[sid];
		const uint32_t prev_pos = slot.resumable.pos;
		slot.resumable.processed.push_back(prefix_key_for_token(
			slot.resumable.item.lora_sig, slot.resumable.item.prompt_cache_salt,
			slot.resumable.cur_tok));
		slot.resumable.pos++;
		if ((slot.resumable.pos & (kKvBlockSize - 1u)) == 0u)
			commit_slot_kv_blocks(sid, slot.resumable.processed.data(), prev_pos, 1u);

		TokenLogprob next_lp;
		const bool wants_lp =
			slot.resumable.item.req.include_logprobs && slot.resumable.item.on_logprob;
		const bool wants_scope = static_cast<bool>(slot.resumable.item.on_scope_token) &&
		                         slot.resumable.item.req.scope_plan &&
		                         ((slot.resumable.item.req.scope_plan->flags &
		                           scope::kScopeCaptureTokenStats) != 0u);
		const bool need_lp = wants_lp || wants_scope;
		ScopeStepTelemetry dec_telemetry;
		int32_t next_tok = 0;
		if (dec_used_compact) {
			next_tok = sample_compact_row(batch_compact_rows_[i],
			                              slot.resumable.eff_opts, slot.resumable.rng);
		} else {
			float *row = batch_logits_.data() + static_cast<size_t>(i) * V;
			if (eng_.opts_.dump_logits)
				slot.resumable.stats.last_logits.assign(row, row + V);
			next_tok = sample_request_token(
				row, V, slot.resumable.item.req, slot.resumable.samp,
				slot.resumable.eff_opts, slot.resumable.rng,
				need_lp ? &next_lp : nullptr, wants_scope ? 11u : 0u);
		}
		if (any_dec_capture && dec_cap_ptrs[i]) {
			finalize_scope_telemetry(head_backend_for_step(/*is_prefill=*/false),
			                         dec_plans[i], std::move(dec_caps[i]),
			                         dec_telemetry);
		}
		emit_token(slot, next_tok, need_lp ? &next_lp : nullptr,
		           (any_dec_capture && dec_cap_ptrs[i]) ? &dec_telemetry : nullptr);
		slot.resumable.cur_tok = next_tok;
		feed_copy_history(slot, &next_tok, 1u);
		if (slot.resumable.pred_cursor.initialized())
			slot.resumable.pred_cursor.on_standard_token(
				next_tok, slot.resumable.stats.generated_ids);

		const bool will_stop = should_stop_slot(slot, next_tok, /*check_context=*/true);
		if (solo_spec_launched && topology_) {
			const int rb_rc = topology_->settle_lookahead_after_decode(sid, next_tok,
			                                                           will_stop, err);
			if (rb_rc != 0) {
				finish_slot(sid, rb_rc,
				            (err && !err->empty()) ? *err
				                                   : "layer-split solo lookahead "
				                                     "recurrent rollback failed");
				return rb_rc;
			}
		}
		if (will_stop) {
			if (is_req_cancelled(slot.resumable.item.req))
				slot.resumable.stats.cancelled = true;
			else if (!slot.resumable.stats.stopped_by_sequence)
				save_slot_checkpoint(slot, slot.resumable.pos, false);
			finish_slot(sid, 0, "");
		}
	}

	return 0;
}

bool DualGpuEngine::ExecState::step_once(std::string *err, bool has_external_waiters)
{
	/* 1. Cancel sweep */
	sweep_cancelled();

	/* 2. Admit queued requests into free slots (triggers Option 2 switch if slot 0 was solo spec) */
	admit_pending(has_external_waiters);
	maybe_prefetch_preempted();

	if (count_active_slots() == 0u) {
		eng_.sweep_draining_loras();
		update_status_gauges(has_external_waiters);
		return has_work();
	}

	/* 3. Option 2 Hybrid Speculative Auto-Switch: solo eligible slot 0 decoding */
	if (is_solo_spec_ready(has_external_waiters, /*require_decoding=*/true)) {
		spec_mode_active_.store(true, std::memory_order_relaxed);
		std::string step_err;
		int rc = run_speculative_round_slot0(*slots_[0], &step_err);
		if (rc != 0) {
			set_err(err, step_err);
			finish_slot(0u, rc, step_err);
		}
		eng_.sweep_draining_loras();
		update_status_gauges(has_external_waiters);
		return has_work();
	}

	/*
	 * If slot 0 is Decoding & speculative_eligible here, a concurrent submit()
	 * or external waiter arrived after admit_pending() (or max_slots_ == 1 with
	 * a waiter). Transition slot 0 out of speculative mode before any batched
	 * target decode so recurrent_history_mode is cleanly disabled.
	 */
	if (slots_[0]->state == SlotState::Decoding && slots_[0]->speculative_eligible)
		transition_slot0_from_spec(*slots_[0]);

	/* 4. Prefill scheduling: async overlapped worker for disagg modes, chunked RR for other modes */
	if (is_disagg_mode()) {
		if (!is_pd_active()) {
			for (uint32_t offset = 0u; offset < max_slots_; offset++) {
				const uint32_t s = (prefill_rr_cursor_ + offset) % max_slots_;
				if (slots_[s]->state != SlotState::Prefilling)
					continue;
				prefill_rr_cursor_ = (s + 1u) % max_slots_;
				auto &slot = *slots_[s];
				const uint32_t prompt_len = static_cast<uint32_t>(
					slot.resumable.item.req.prompt_ids.size());
				if (slot.resumable.prompt_pos == 0u) {
					const uint32_t late_cached = try_restore_slot_prefix(
						slot, /*solo_spec=*/false, /*record_miss=*/true);
					if (late_cached > 0u) {
						slot.resumable.stats.prefill_tokens_computed =
							prompt_len - late_cached;
						slot.resumable.prompt_pos = late_cached;
						slot.resumable.pos = late_cached;
						const auto &keys =
							prefix_keys(slot.resumable.item.req);
						slot.resumable.processed.assign(
							keys.begin(), keys.begin() + late_cached);
						feed_copy_history(
							slot,
							slot.resumable.item.req.prompt_ids.data(),
							late_cached);
						if (slot.resumable.ckpt_target <= late_cached)
							slot.resumable.ckpt_target = 0u;
					}
				}
				const uint32_t target_end =
					(!slot.resumable.checkpoint_saved &&
				         slot.resumable.ckpt_target > slot.resumable.prompt_pos)
						? slot.resumable.ckpt_target
						: prompt_len;
				const uint32_t suffix_len = target_end - slot.resumable.prompt_pos;
				std::string step_err;
				int rc = 0;
				if (suffix_len < eng_.opts_.pd_min_prompt_tokens) {
					rc = run_prefill_chunk(slot, has_external_waiters,
					                       &step_err);
				} else {
					const bool is_accel =
						(eng_.opts_.mode == ExecMode::PrefillAccel);
					const uint32_t k_layers =
						is_accel ? eng_.resolved_split_layer_
							 : eng_.cfg_.n_layers;
					rc = launch_pd_remote_prefill(slot, k_layers, is_accel,
					                              &step_err);
				}
				if (rc != 0) {
					set_err(err, step_err);
					finish_slot(s, rc, step_err);
				}
				break;
			}
		}

		sweep_cancelled();
		std::vector<uint32_t> dec_slots;
		dec_slots.reserve(max_slots_);
		for (uint32_t s = 0u; s < max_slots_; s++) {
			if (slots_[s]->state == SlotState::Decoding)
				dec_slots.push_back(s);
		}

		if (is_pd_active()) {
			std::string drain_err;
			int drc = drain_pd_ring(!dec_slots.empty(), &drain_err);
			if (drc != 0)
				set_err(err, drain_err);
		}

		if (!dec_slots.empty()) {
			spec_mode_active_.store(false, std::memory_order_relaxed);
			std::string step_err;
			int rc = run_decode_batches_grouped(dec_slots, &step_err);
			if (rc != 0) {
				set_err(err, step_err);
				for (uint32_t sid : dec_slots)
					finish_slot(sid, rc, step_err);
			}
		}

		eng_.sweep_draining_loras();
		update_status_gauges(has_external_waiters);
		return has_work();
	}

	for (uint32_t offset = 0u; offset < max_slots_; offset++) {
		const uint32_t s = (prefill_rr_cursor_ + offset) % max_slots_;
		if (slots_[s]->state == SlotState::Prefilling) {
			prefill_rr_cursor_ = (s + 1u) % max_slots_;
			if (s == 0u && slots_[0]->speculative_eligible &&
			    !is_solo_spec_ready(has_external_waiters, /*require_decoding=*/false)) {
				transition_slot0_from_spec(*slots_[0]);
			}
			std::string step_err;
			int rc = run_prefill_chunk(*slots_[s], has_external_waiters, &step_err);
			if (rc != 0) {
				set_err(err, step_err);
				finish_slot(s, rc, step_err);
			}
			break;
		}
	}

	/* 5. Re-sweep cancellations & collect all Decoding slots for one batched decode step */
	sweep_cancelled();
	std::vector<uint32_t> dec_slots;
	dec_slots.reserve(max_slots_);
	for (uint32_t s = 0u; s < max_slots_; s++) {
		if (slots_[s]->state == SlotState::Decoding)
			dec_slots.push_back(s);
	}

	if (!dec_slots.empty()) {
		/* If we just finished prefill of solo speculative slot 0, let next step_once run spec round */
		if (!is_solo_spec_ready(has_external_waiters, /*require_decoding=*/true)) {
			if (slots_[0]->state == SlotState::Decoding &&
			    slots_[0]->speculative_eligible)
				transition_slot0_from_spec(*slots_[0]);
			spec_mode_active_.store(false, std::memory_order_relaxed);
			std::string step_err;
			int rc = run_decode_batches_grouped(dec_slots, &step_err);
			if (rc != 0) {
				set_err(err, step_err);
				for (uint32_t sid : dec_slots)
					finish_slot(sid, rc, step_err);
			}
		}
	}

	eng_.sweep_draining_loras();
	update_status_gauges(has_external_waiters);
	return has_work();
}

} /* namespace cinder */
