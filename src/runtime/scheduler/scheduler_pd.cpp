#include "runtime/scheduler/internal/scheduler_impl.h"

#include <macrdna/metal_ring.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace cinder
{
using namespace scheduler_internal;

int DualGpuEngine::ExecState::launch_pd_remote_prefill(SlotCtx &slot, uint32_t k_layers,
                                                       bool is_accel, std::string *err)
{
	const auto &prompt_ids = slot.resumable.item.req.prompt_ids;
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t p = slot.resumable.prompt_pos;
	const PreparedVision *pd_pv = slot.resumable.item.vision.get();
	if (!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > p && pd_pv &&
	    !pd_pv->bidir_spans.empty()) {
		slot.resumable.ckpt_target =
			snap_prefix_to_bidir_boundary(pd_pv, slot.resumable.ckpt_target,
		                                      /*block_align=*/false);
		if (slot.resumable.ckpt_target <= p)
			slot.resumable.ckpt_target = 0u;
	}
	const uint32_t target_end =
		(!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > p)
			? slot.resumable.ckpt_target
			: prompt_len;
	const uint32_t chunk = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	const size_t slot_stride = eng_.prefill_decode_slot_stride_;

	/* Reserve full destination KV blocks [0, target_end) on secondary_ BEFORE launching primary_. */
	for (;;) {
		const BatchItem req_item{slot.id, target_end - 1u};
		bool preempted_any = false;
		int rrc = reserve_or_preempt(&req_item, 1u, preempted_any, err, slot.id,
		                             /*decode_phase=*/true);
		if (rrc != 0)
			return rrc;
		if (slot.state == SlotState::Empty)
			return 0; /* slot itself was deferred to preempted_ or finished cleanly */
		if (!preempted_any)
			break;
	}

	/* Populate [0, p) onto primary_ slot 0 while pd_worker_ is idle, then reserve primary_ slot 0. */
	int prc = prepare_primary_prefix_from_secondary(slot, p, k_layers, err);
	if (prc != 0)
		return prc;
	const BatchItem pri_res{0u, target_end - 1u};
	prc = eng_.primary_->bind_thread();
	if (prc == 0)
		prc = eng_.primary_->reserve_batch_kv_blocks(&pri_res, 1u);
	if (prc != 0) {
		set_err(err, "disagg primary reserve_batch_kv_blocks failed (" +
		                     std::to_string(prc) + ")");
		return prc;
	}
	slot.pd_prefix_entry.reset();

	DisaggJobLaunchSpec spec{};
	spec.slot_id = slot.id;
	spec.k_layers = k_layers;
	spec.start_pos = p;
	spec.target_end = target_end;
	spec.chunk = chunk;
	spec.slot_stride = slot_stride;
	spec.is_last_segment = (target_end == prompt_len);
	spec.is_accel = is_accel;
	spec.isolate_prefix = (slot.resumable.item.req.scope_plan &&
	                       slot.resumable.item.req.scope_plan->isolates_prefix_cache());
	const bool want_intervene = (slot.resumable.item.req.scope_plan &&
	                             slot.resumable.item.req.scope_plan->has_intervention());
	const bool want_capture = (spec.is_last_segment && slot.resumable.item.on_scope_token &&
	                           slot.resumable.item.req.scope_plan &&
	                           slot.resumable.item.req.scope_plan->active());
	spec.scope_plan = (want_capture || want_intervene)
	                          ? slot.resumable.item.req.scope_plan.get()
	                          : nullptr;
	spec.want_scope_cap = want_capture;
	spec.skip_ple = (spec.scope_plan && spec.scope_plan->disable_lookup);
	spec.compact_topk =
		spec.is_last_segment
			? compact_topk_needed(slot.resumable.item.req, slot.resumable.samp,
	                                      slot.resumable.eff_opts, eng_.opts_.head_screen,
	                                      eng_.opts_.dump_logits)
			: 0u;
	spec.prompt_ids = prompt_ids;
	if (slot.resumable.item.vision || slot.resumable.item.lora_sig != 0u ||
	    slot.resumable.item.prompt_cache_salt != 0u ||
	    !slot.resumable.item.req.prefix_key_ids.empty())
		spec.key_ids = prefix_keys(slot.resumable.item.req);
	if (slot.resumable.item.vision) {
		spec.vision_raw = slot.resumable.item.vision.get();
		spec.vision = slot.resumable.item.vision;
	}
	spec.resolved_loras = slot.resumable.item.resolved_loras;
	apply_slot_mrope_delta(slot);

	int lrc = topology_->launch_disagg_prefill(spec, err);
	if (lrc != 0)
		return lrc;
	slot.state = SlotState::RemotePrefilling;
	update_status_gauges();
	return 0;
}

int DualGpuEngine::ExecState::drain_pd_ring(bool has_decoding_slots, std::string *err)
{
	if (!topology_ || !topology_->pd_job_active())
		return 0;
	DisaggDrainResult res = topology_->drain_disagg_prefill(has_decoding_slots);
	if (res.status == DisaggDrainResult::Status::InProgress)
		return 0;
	auto &slot = *slots_[res.slot_id];
	if (res.status == DisaggDrainResult::Status::AbortedCancelled) {
		slot.resumable.stats.cancelled = true;
		finish_slot(res.slot_id, 0, "");
		return 0;
	}
	if (res.status == DisaggDrainResult::Status::AbortedError) {
		set_err(err, res.error_msg);
		finish_slot(res.slot_id, res.error_rc, res.error_msg);
		return 0;
	}

	const uint32_t V = eng_.cfg_.vocab_size;
	const uint32_t start_pos = res.start_pos;
	const uint32_t target_end = res.target_end;
	const uint32_t suffix_len = target_end - start_pos;
	const uint32_t sid = res.slot_id;

	slot.resumable.stats.state_transfer_ms += res.wall_xfer_us * 1e-3;
	slot.resumable.stats.state_transfer_bytes += res.total_state_bytes;
	slot.resumable.stats.handoff_total_us += res.wall_xfer_us;
	slot.resumable.stats.handoff_count += res.xfer_hops;

	if (!res.is_accel && eng_.cfg_.needs_ple_tokens() && !res.skip_ple) {
		int ple_rc = eng_.secondary_->set_ple_tokens_slot(
			sid, slot.resumable.item.req.prompt_ids.data() + start_pos, start_pos,
			suffix_len);
		if (ple_rc != 0) {
			if (eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->sync();
			if (eng_.ring_)
				(void)macrdna_metal_ring_reset(eng_.ring_);
			set_err(err, "disagg secondary PLE setup failed");
			finish_slot(sid, ple_rc, "disagg secondary PLE setup failed");
			return 0;
		}
	}

	const auto &pd_keys = prefix_keys(slot.resumable.item.req);
	slot.resumable.processed.insert(slot.resumable.processed.end(), pd_keys.begin() + start_pos,
	                                pd_keys.begin() + target_end);
	slot.resumable.prompt_pos = target_end;
	slot.resumable.pos = target_end;
	feed_copy_history(slot, slot.resumable.item.req.prompt_ids.data() + start_pos, suffix_len);
	if (slot.resumable.item.on_scope_prefill)
		slot.resumable.item.on_scope_prefill(slot.resumable.pos);

	commit_slot_kv_blocks(sid, slot.resumable.processed.data(), start_pos, suffix_len, false);

	if (!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > 0u &&
	    slot.resumable.prompt_pos == slot.resumable.ckpt_target) {
		save_slot_checkpoint(slot, slot.resumable.ckpt_target, false, 0u);
		slot.resumable.checkpoint_saved = true;
	}

	if (res.is_last_segment) {
		if (res.used_compact)
			batch_compact_rows_ = std::move(res.compact_rows);
		else
			batch_logits_ = std::move(res.logits);
	}

	if (!res.is_last_segment) {
		slot.state = SlotState::Prefilling;
		update_status_gauges();
		return 0;
	}

	slot.resumable.stats.prefill_ms = elapsed_ms(slot.resumable.prefill_t0, SteadyClock::now());
	slot.resumable.prefill_timing = false;
	if (eng_.opts_.dump_logits && !res.used_compact && batch_logits_.size() >= V)
		slot.resumable.stats.last_logits.assign(batch_logits_.begin(),
		                                        batch_logits_.begin() + V);

	if (slot.resumable.item.req.max_tokens == 0u) {
		save_slot_checkpoint(slot, slot.resumable.pos, false, 0u);
		finish_slot(sid, 0, "");
		return 0;
	}

	eng_.refresh_kv_pool_stats();
	TokenLogprob first_lp;
	const bool first_wants_lp =
		slot.resumable.item.req.include_logprobs && slot.resumable.item.on_logprob;
	const bool first_wants_scope = static_cast<bool>(slot.resumable.item.on_scope_token) &&
	                               slot.resumable.item.req.scope_plan &&
	                               ((slot.resumable.item.req.scope_plan->flags &
	                                 scope::kScopeCaptureTokenStats) != 0u);
	const bool first_need_lp = first_wants_lp || first_wants_scope;
	const int32_t first_tok =
		res.used_compact
			? sample_compact_row(batch_compact_rows_[0], slot.resumable.eff_opts,
	                                     slot.resumable.rng)
			: sample_request_token(batch_logits_.data(), V, slot.resumable.item.req,
	                                       slot.resumable.samp, slot.resumable.eff_opts,
	                                       slot.resumable.rng,
	                                       first_need_lp ? &first_lp : nullptr,
	                                       first_wants_scope ? 11u : 0u);
	ScopeStepTelemetry pf_telemetry;
	if (res.want_scope_cap && res.scope_plan) {
		if (res.is_accel) {
			scope::ScopeStepCapture merged_cap;
			topology_detail::merge_split_step_captures(
				res.primary_scope_cap, res.secondary_scope_cap, 0u, res.k_layers,
				res.k_layers, eng_.cfg_.n_layers, eng_.cfg_, merged_cap);
			finalize_scope_telemetry(eng_.secondary_.get(), res.scope_plan,
			                         std::move(merged_cap), pf_telemetry);
		} else {
			finalize_scope_telemetry(eng_.primary_.get(), res.scope_plan,
			                         std::move(res.primary_scope_cap), pf_telemetry);
		}
	}
	emit_token(slot, first_tok, first_need_lp ? &first_lp : nullptr,
	           res.want_scope_cap ? &pf_telemetry : nullptr);
	slot.resumable.cur_tok = first_tok;
	feed_copy_history(slot, &first_tok, 1u);
	if (slot.resumable.pred_cursor.initialized())
		slot.resumable.pred_cursor.on_standard_token(first_tok,
		                                             slot.resumable.stats.generated_ids);

	if (should_stop_slot(slot, first_tok, /*check_context=*/true)) {
		if (is_req_cancelled(slot.resumable.item.req))
			slot.resumable.stats.cancelled = true;
		else if (!slot.resumable.stats.stopped_by_sequence)
			save_slot_checkpoint(slot, slot.resumable.pos, false, 0u);
		finish_slot(sid, 0, "");
		return 0;
	}

	slot.state = SlotState::Decoding;
	slot.resumable.decode_t0 = SteadyClock::now();
	slot.resumable.decode_timing = true;
	update_status_gauges();
	return 0;
}

int DualGpuEngine::ExecState::prepare_primary_prefix_from_secondary(SlotCtx &slot,
                                                                    uint32_t cached_len,
                                                                    uint32_t k_layers,
                                                                    std::string *err)
{
	int rc = eng_.primary_->bind_thread();
	if (rc != 0) {
		set_err(err, "disagg primary bind_thread failed");
		return rc;
	}
	eng_.primary_->reset_slot(0u);
	if (cached_len == 0u)
		return 0;

	const auto &prompt_ids = prefix_keys(slot.resumable.item.req);
	const bool is_hybrid = is_slot_hybrid(/*solo_spec=*/false);
	const bool isolate = (slot.resumable.item.req.scope_plan &&
	                      slot.resumable.item.req.scope_plan->isolates_prefix_cache());
	const bool pri_has_kv = (eng_.primary_->kv_pool_stats().total_blocks > 0u);
	const bool share_cow = pri_has_kv && !isolate;
	const uint32_t full_limit = cached_len & ~(kKvBlockSize - 1u);
	uint32_t pri_cow = 0u;
	if (share_cow && full_limit > 0u)
		(void)eng_.primary_->match_and_pin_prefix_blocks(0u, prompt_ids.data(), full_limit,
		                                                 pri_cow);

	/* Fast path (a): pure-KV and primary_ already has all [0, cached_len) blocks in VRAM CoW */
	if (!is_hybrid && share_cow && pri_cow == cached_len)
		return 0;

	/* Fast path (b): restore [0, k_layers) directly from matched RAM/SSD snapshot (zero extra copy) */
	if (!isolate && slot.pd_prefix_entry &&
	    slot.pd_prefix_entry->primary_snap.seq_len >= cached_len) {
		rc = eng_.primary_->restore_state_snapshot_prefix_slot(
			0u, slot.pd_prefix_entry->primary_snap, cached_len,
			share_cow ? (pri_cow >> kKvBlockShift) : 0u);
		if (rc == 0) {
			if (share_cow && full_limit > pri_cow)
				(void)eng_.primary_->commit_full_kv_blocks(
					0u, prompt_ids.data(), pri_cow, full_limit - pri_cow);
			return 0;
		}
		if (rc != -ENOTSUP) {
			set_err(err, "disagg primary prefix snapshot restore failed (" +
			                     std::to_string(rc) + ")");
			return rc;
		}
	}

	/* Fallback (c1): hybrid model without retained entry (e.g. after local checkpoint segment) ->
	 * capture secondary_ state at cached_len and restore [0, k_layers) onto primary_. */
	if (is_hybrid) {
		StateSnapshot tmp_snap;
		rc = eng_.secondary_->bind_thread();
		if (rc == 0)
			rc = eng_.secondary_->capture_state_snapshot_slot(slot.id, cached_len, 0u,
			                                                  tmp_snap);
		if (rc == 0)
			rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->restore_state_snapshot_prefix_slot(
				0u, tmp_snap, cached_len,
				share_cow ? (pri_cow >> kKvBlockShift) : 0u);
		if (rc != 0) {
			set_err(err, "disagg primary hybrid prefix capture/restore failed (" +
			                     std::to_string(rc) + ")");
			return rc;
		}
		if (share_cow && full_limit > pri_cow)
			(void)eng_.primary_->commit_full_kv_blocks(0u, prompt_ids.data(), pri_cow,
			                                           full_limit - pri_cow);
		return 0;
	}

	/* Fallback (c2): pure-KV VRAM-only CoW hit on secondary_ -> reverse-stream [pri_cow, cached_len)
	 * for KV layers [0, k_layers) from secondary_ slot.id -> primary_ slot 0 over the shared DART buffer. */
	const size_t slot_stride = eng_.prefill_decode_slot_stride_;
	const BatchItem pri_res{0u, cached_len - 1u};
	rc = eng_.primary_->reserve_batch_kv_blocks(&pri_res, 1u);
	if (rc != 0) {
		set_err(err, "disagg primary reverse-stream reserve failed (" + std::to_string(rc) +
		                     ")");
		return rc;
	}
	for (uint32_t l = 0u; l < k_layers; l++) {
		if (!layer_kind_has_kv(eng_.cfg_.layer_kind(l)))
			continue;
		const size_t per_tok = eng_.primary_->layer_state_bytes(l, 1u);
		const uint32_t toks_per_slot =
			(per_tok > 0u) ? std::max<uint32_t>(
						 1u, static_cast<uint32_t>(slot_stride / per_tok))
				       : (cached_len - pri_cow);
		uint32_t p = pri_cow;
		while (p < cached_len) {
			const uint32_t n = std::min(toks_per_slot, cached_len - p);
			const size_t b = eng_.primary_->layer_state_bytes(l, n);
			rc = eng_.secondary_->bind_thread();
			if (rc == 0)
				rc = eng_.secondary_->export_layer_state_slot(slot.id, l, p, n,
				                                              eng_.shared_, 0u);
			if (rc == 0)
				rc = eng_.secondary_->sync();
			if (rc == 0 && b > 0u)
				rc = topology_detail::sync_shared_direction(
					eng_.shared_, eng_.secondary_->kind(),
					eng_.primary_->kind(), 0u, b);
			if (rc == 0)
				rc = eng_.primary_->bind_thread();
			if (rc == 0)
				rc = eng_.primary_->import_layer_state_slot(0u, l, p, n,
				                                            eng_.shared_, 0u);
			if (rc == 0)
				rc = eng_.primary_->sync();
			if (rc != 0) {
				set_err(err, "disagg reverse-stream failed (" + std::to_string(rc) +
				                     ")");
				return rc;
			}
			p += n;
		}
	}
	if (share_cow && full_limit > pri_cow)
		(void)eng_.primary_->commit_full_kv_blocks(0u, prompt_ids.data(), pri_cow,
		                                           full_limit - pri_cow);
	return 0;
}

} /* namespace cinder */
