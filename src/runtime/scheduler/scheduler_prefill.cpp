#include "runtime/scheduler/internal/scheduler_impl.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace cinder
{
using namespace scheduler_internal;

void DualGpuEngine::ExecState::disable_spec_history_mode(SlotCtx &slot)
{
	if (slot.target_zero_replay && eng_.primary_) {
		if (eng_.primary_->bind_thread() == 0)
			(void)eng_.primary_->set_recurrent_history_mode(false, 0u);
		slot.target_zero_replay = false;
	}
	if (slot.draft_zero_replay && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->set_recurrent_history_mode(false, 0u);
		slot.draft_zero_replay = false;
	}
	if (slot.sidecar_taps && eng_.primary_ && eng_.spec_drafter_) {
		(void)eng_.spec_drafter_->disarm_slot0_taps(*eng_.primary_);
		slot.sidecar_taps = false;
	}
}

/*
 * The prompt-copy lookup serves the drafters whose own state does not depend on the width of the verify pass (MTP,
 * DFlash2); an external draft model always verifies exactly its own drafts.
 */
bool DualGpuEngine::ExecState::hybrid_copy_enabled(const SlotCtx &slot) const
{
	if (eng_.opts_.mode != ExecMode::Speculative)
		return false;
	if (eng_.opts_.draft_mode == DraftMode::Ngram)
		return true;
	return slot.speculative_eligible && slot.id == 0u &&
	       eng_.opts_.draft_mode != DraftMode::External &&
	       eng_.opts_.hybrid_draft.enable_prompt_copy;
}

void DualGpuEngine::ExecState::feed_copy_history(SlotCtx &slot, const int32_t *tokens, size_t count)
{
	if (hybrid_copy_enabled(slot) ||
	    (eng_.opts_.mode == ExecMode::LayerSplit && eng_.opts_.layer_split_pipeline &&
	     !eng_.cfg_.is_inkling2()))
		slot.resumable.copy_matcher.append_tokens(tokens, count);
}

/* Starts sidecar tap capture (DFlash2/EAGLE-3) for a solo speculative slot; without taps the slot decodes plainly. */
void DualGpuEngine::ExecState::arm_sidecar_taps(SlotCtx &slot)
{
	slot.sidecar_taps = false;
	if (eng_.spec_drafter_ &&
	    eng_.spec_drafter_->arm_slot0_taps(*eng_.primary_, eng_.sidecar_tap_layers_) == 0) {
		slot.sidecar_taps = true;
		return;
	}
	slot.speculative_eligible = false;
}

void DualGpuEngine::ExecState::transition_slot0_from_spec(SlotCtx &slot)
{
	if (!slot.speculative_eligible)
		return;
	disable_spec_history_mode(slot);
	if (eng_.opts_.mode == ExecMode::Speculative &&
	    eng_.opts_.draft_mode == DraftMode::External && eng_.secondary_ &&
	    eng_.secondary_->bind_thread() == 0) {
		eng_.secondary_->reset_slot(0u);
	}
	slot.speculative_eligible = false;
	spec_mode_active_.store(false, std::memory_order_relaxed);
}

void DualGpuEngine::ExecState::arm_solo_spec_slot0(SlotCtx &slot)
{
	const bool is_external = (eng_.opts_.draft_mode == DraftMode::External);
	AdaptiveDraftConfig acfg = eng_.opts_.adaptive_draft;
	acfg.max_k = std::min<uint32_t>(acfg.max_k, eng_.opts_.draft_tokens);
	slot.resumable.adaptive_ctrl.configure(acfg);
	slot.resumable.adaptive_ctrl.set_cost_curve(eng_.spec_hold_cost_curve_);
	slot.resumable.adaptive_ctrl.reset(eng_.opts_.draft_tokens);
	/* One history slot per row of the widest verify pass: the anchor plus the neural drafts or a prompt-copy window. */
	const uint32_t hist_slots = spec_max_verify_rows(eng_.opts_);
	if (eng_.primary_->bind_thread() == 0 &&
	    eng_.primary_->set_recurrent_history_mode(true, hist_slots) == 0) {
		slot.target_zero_replay = true;
	}
	if (is_external && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0 &&
		    eng_.secondary_->set_recurrent_history_mode(true, hist_slots) == 0) {
			slot.draft_zero_replay = true;
		}
		slot.resumable.stats.spec_zero_replay =
			slot.target_zero_replay && slot.draft_zero_replay;
	} else {
		slot.resumable.stats.spec_zero_replay = slot.target_zero_replay;
	}
}

/*
 * Scalar MRoPE decode offset of this request on every backend that may decode it (restored prefix snapshots carry the
 * delta of the request that produced them). Text-only requests on MRoPE models only clear a stale non-zero delta;
 * models without MRoPE never reach any backend call.
 */
void DualGpuEngine::ExecState::apply_slot_mrope_delta(const SlotCtx &slot)
{
	if (!eng_.cfg_.has_mrope())
		return;
	const int32_t delta =
		slot.resumable.item.vision ? slot.resumable.item.vision->mrope_delta : 0;
	for (ComputeBackend *be : {eng_.primary_.get(), eng_.secondary_.get()}) {
		if (!be)
			continue;
		if (delta != 0 || be->slot_mrope_delta(slot.id) != 0)
			be->set_slot_mrope_delta(slot.id, delta);
	}
}

int DualGpuEngine::ExecState::run_prefill_chunk(SlotCtx &slot, bool has_external_waiters,
                                                std::string *err)
{
	if (topology_) {
		if (const int rb_rc =
		            topology_->discard_lookahead_or_abort_owner(&slot.id, 1u, err);
		    rb_rc != 0)
			return rb_rc;
	}
	const auto &prompt_ids = slot.resumable.item.req.prompt_ids;
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());

	/*
	 * If this slot has not prefilled any tokens yet, retry prefix/CoW lookup
	 * right before compute so simultaneous requests immediately share full
	 * blocks committed by earlier slots in the same batch.
	 */
	if (!is_disagg_mode() && slot.resumable.prompt_pos == 0u) {
		const uint32_t late_cached = try_restore_slot_prefix(
			slot, slot.speculative_eligible, /*record_miss=*/true);
		if (late_cached > 0u) {
			slot.resumable.stats.prefill_tokens_computed = prompt_len - late_cached;
			slot.resumable.prompt_pos = late_cached;
			slot.resumable.pos = late_cached;
			const auto &keys = prefix_keys(slot.resumable.item.req);
			slot.resumable.processed.assign(keys.begin(), keys.begin() + late_cached);
			feed_copy_history(slot, slot.resumable.item.req.prompt_ids.data(),
			                  late_cached);
			if (slot.resumable.ckpt_target <= late_cached)
				slot.resumable.ckpt_target = 0u;
			if (slot.resumable.item.on_prefill_progress)
				slot.resumable.item.on_prefill_progress(late_cached, prompt_len,
				                                        late_cached);
		}
	}

	{
		bool pri = true;
		bool sec = false;
		if (topology_)
			topology_->lora_targets(/*is_eval_utility=*/false,
			                        /*use_decode_backend=*/false, pri, sec);
		int lrc = apply_loras_for_step(slot.resumable.item.resolved_loras, pri, sec, err);
		if (lrc != 0)
			return lrc;
	}
	apply_slot_mrope_delta(slot);
	const PreparedVision *pv = slot.resumable.item.vision.get();

	const uint32_t p = slot.resumable.prompt_pos;
	if (!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > p && pv &&
	    !pv->bidir_spans.empty()) {
		slot.resumable.ckpt_target = snap_prefix_to_bidir_boundary(
			pv, slot.resumable.ckpt_target, /*block_align=*/false);
		if (slot.resumable.ckpt_target <= p)
			slot.resumable.ckpt_target = 0u;
	}
	const uint32_t target_end =
		(!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > p)
			? slot.resumable.ckpt_target
			: prompt_len;
	const uint32_t V = eng_.cfg_.vocab_size;
	const bool is_mtp = (eng_.opts_.mode == ExecMode::Speculative &&
	                     eng_.opts_.draft_mode == DraftMode::Mtp);
	const bool is_external = (eng_.opts_.mode == ExecMode::Speculative &&
	                          eng_.opts_.draft_mode == DraftMode::External);
	const bool solo_uncontended = (count_active_slots() == 1u && pending_empty() &&
	                               preempted_.empty() && !has_external_waiters);
	/*
	 * An auto-sized chunk (no explicit --prefill-chunk) only runs at full size while this slot is alone: with other
	 * streams decoding, each step interleaves one chunk and one decode step, so the default chunk bounds their wait.
	 */
	const uint32_t max_scratch_chunk = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	const uint32_t chunk_cap =
		(!eng_.opts_.prefill_chunk_explicit && !solo_uncontended)
			? std::max<uint32_t>(
				  1u, std::min(eng_.opts_.prefill_chunk, kDefaultPrefillChunk))
			: max_scratch_chunk;
	const bool use_pd_local = is_disagg_mode();
	const bool ls_two_segments =
		!eng_.cfg_.is_inkling2() || (eng_.inkling2_segments_.size() == 2u &&
	                                     eng_.inkling2_segments_[0].owner_gpu == 0u &&
	                                     eng_.inkling2_segments_[1].owner_gpu == 1u);
	const bool use_ls_solo_pipe = (eng_.opts_.mode == ExecMode::LayerSplit && ls_two_segments &&
	                               solo_uncontended && !pv && (target_end - p) > chunk_cap);
	const bool use_spec_ext_solo = (eng_.opts_.mode == ExecMode::Speculative && is_external &&
	                                slot.speculative_eligible && slot.id == 0u &&
	                                eng_.secondary_ != nullptr && solo_uncontended && !pv);
	const uint32_t local_chunk_cap =
		use_pd_local ? std::min(chunk_cap, kDefaultPrefillChunk) : chunk_cap;
	uint32_t n = (use_ls_solo_pipe || use_spec_ext_solo)
	                     ? (target_end - p)
	                     : std::min(local_chunk_cap, target_end - p);
	if (!(use_ls_solo_pipe || use_spec_ext_solo)) {
		n = topology_detail::align_chunk_for_bidir_spans(pv, p, n, target_end,
		                                                 max_scratch_chunk);
	}
	const bool is_last_chunk = (p + n == prompt_len);

	/* Atomically reserve paged KV blocks across primary (+ secondary in LayerSplit) or secondary (disagg) */
	for (;;) {
		const BatchItem req_item{slot.id, p + n - 1u};
		bool preempted_any = false;
		int rrc = reserve_or_preempt(&req_item, 1u, preempted_any, err, slot.id,
		                             /*decode_phase=*/is_disagg_mode());
		if (rrc != 0)
			return rrc;
		if (slot.state == SlotState::Empty)
			return 0; /* slot itself was deferred to preempted_ or finished cleanly */
		if (!preempted_any)
			break;
	}

	const uint32_t pf_compact_topk =
		is_last_chunk ? compact_topk_needed(slot.resumable.item.req, slot.resumable.samp,
	                                            slot.resumable.eff_opts, eng_.opts_.head_screen,
	                                            eng_.opts_.dump_logits)
			      : 0u;
	bool pf_used_compact = false;
	if (pf_compact_topk == 0u || use_ls_solo_pipe || use_spec_ext_solo)
		batch_logits_.resize(V);
	bool cancelled_mid_prefill = false;
	int rc = 0;

	const bool want_pf_intervene = (slot.resumable.item.req.scope_plan &&
	                                slot.resumable.item.req.scope_plan->has_intervention());
	const bool want_pf_capture = (is_last_chunk && slot.resumable.item.on_scope_token &&
	                              slot.resumable.item.req.scope_plan &&
	                              slot.resumable.item.req.scope_plan->active());
	const scope::ScopePlan *pf_scope_plan = (want_pf_capture || want_pf_intervene)
	                                                ? slot.resumable.item.req.scope_plan.get()
	                                                : nullptr;
	const bool pf_skip_ple = (pf_scope_plan && pf_scope_plan->disable_lookup);
	scope::ScopeStepCapture pf_scope_cap;
	scope::ScopeStepCapture *pf_scope_cap_ptr = want_pf_capture ? &pf_scope_cap : nullptr;

	if (use_pd_local)
		slot.pd_prefix_entry.reset();

	bool sidecar_taps_failed = false;
	PrefillStepContext pctx{};
	pctx.slot_id = slot.id;
	pctx.prompt_ids = prompt_ids.data();
	pctx.pos = p;
	pctx.n_tokens = n;
	pctx.target_end = target_end;
	pctx.is_last_chunk = is_last_chunk;
	pctx.skip_ple = pf_skip_ple;
	pctx.use_ls_solo_pipe = use_ls_solo_pipe;
	pctx.use_spec_ext_solo = use_spec_ext_solo;
	pctx.speculative_eligible = slot.speculative_eligible;
	pctx.sidecar_taps = slot.sidecar_taps;
	pctx.is_mtp = is_mtp;
	pctx.is_external = is_external;
	pctx.compact_topk = pf_compact_topk;
	pctx.vision = pv;
	pctx.scope_plan = pf_scope_plan;
	pctx.scope_cap = pf_scope_cap_ptr;
	pctx.req_cancel = slot.resumable.item.req.cancel_flag;
	pctx.logits_out = &batch_logits_;
	pctx.compact_rows_out = &batch_compact_rows_;
	pctx.used_compact_out = &pf_used_compact;
	pctx.cancelled_out = &cancelled_mid_prefill;
	pctx.mtp_has_prev_h = &slot.mtp_has_prev_h;
	pctx.cur_mtp_h_offset = &slot.cur_mtp_h_offset;
	pctx.sidecar_taps_failed_out = &sidecar_taps_failed;
	pctx.err = err;
	rc = topology_->run_prefill_chunk(pctx);
	if (sidecar_taps_failed)
		transition_slot0_from_spec(slot);

	if (cancelled_mid_prefill) {
		slot.resumable.stats.cancelled = true;
		finish_slot(slot.id, 0, "");
		return 0;
	}
	if (rc != 0) {
		if (err && err->empty())
			set_err(err, "prefill chunk failed (" + std::to_string(rc) + ")");
		return rc;
	}

	const auto &chunk_keys = prefix_keys(slot.resumable.item.req);
	slot.resumable.processed.insert(slot.resumable.processed.end(), chunk_keys.begin() + p,
	                                chunk_keys.begin() + p + n);
	slot.resumable.prompt_pos += n;
	slot.resumable.pos += n;
	feed_copy_history(slot, prompt_ids.data() + p, n);
	if (slot.resumable.item.on_scope_prefill)
		slot.resumable.item.on_scope_prefill(slot.resumable.pos);
	if (slot.resumable.item.on_prefill_progress)
		slot.resumable.item.on_prefill_progress(slot.resumable.pos,
		                                        static_cast<uint32_t>(prompt_ids.size()),
		                                        slot.resumable.stats.cached_prompt_tokens);

	/* Seal all completed 16-token blocks for immediate in-VRAM CoW prefix sharing */
	commit_slot_kv_blocks(slot.id, slot.resumable.processed.data(), p, n,
	                      slot.speculative_eligible && slot.id == 0u && is_external);

	if (!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > 0u &&
	    slot.resumable.prompt_pos == slot.resumable.ckpt_target) {
		save_slot_checkpoint(slot, slot.resumable.ckpt_target, slot.speculative_eligible,
		                     slot.cur_mtp_h_offset);
		slot.resumable.checkpoint_saved = true;
	}

	if (!is_last_chunk)
		return 0;

	/* Prompt finished: record prefill_ms, sample first token, enter Decoding or finish */
	slot.resumable.stats.prefill_ms = elapsed_ms(slot.resumable.prefill_t0, SteadyClock::now());
	slot.resumable.prefill_timing = false;
	if (eng_.opts_.dump_logits)
		slot.resumable.stats.last_logits.assign(batch_logits_.begin(),
		                                        batch_logits_.begin() + V);

	if (slot.resumable.item.req.max_tokens == 0u) {
		save_slot_checkpoint(slot, slot.resumable.pos, slot.speculative_eligible,
		                     slot.cur_mtp_h_offset);
		finish_slot(slot.id, 0, "");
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
		pf_used_compact ? sample_compact_row(batch_compact_rows_[0],
	                                             slot.resumable.eff_opts, slot.resumable.rng)
				: sample_request_token(batch_logits_.data(), V,
	                                               slot.resumable.item.req, slot.resumable.samp,
	                                               slot.resumable.eff_opts, slot.resumable.rng,
	                                               first_need_lp ? &first_lp : nullptr,
	                                               first_wants_scope ? 11u : 0u);
	ScopeStepTelemetry pf_telemetry;
	if (pf_scope_cap_ptr) {
		ComputeBackend *pf_head_be = use_pd_local
		                                     ? eng_.secondary_.get()
		                                     : head_backend_for_step(/*is_prefill=*/true);
		finalize_scope_telemetry(pf_head_be, pf_scope_plan, std::move(pf_scope_cap),
		                         pf_telemetry);
	}
	emit_token(slot, first_tok, first_need_lp ? &first_lp : nullptr,
	           pf_scope_cap_ptr ? &pf_telemetry : nullptr);
	slot.resumable.cur_tok = first_tok;
	feed_copy_history(slot, &first_tok, 1u);
	if (slot.resumable.pred_cursor.initialized())
		slot.resumable.pred_cursor.on_standard_token(first_tok,
		                                             slot.resumable.stats.generated_ids);

	if (should_stop_slot(slot, first_tok, /*check_context=*/true)) {
		if (is_req_cancelled(slot.resumable.item.req))
			slot.resumable.stats.cancelled = true;
		else if (!slot.resumable.stats.stopped_by_sequence)
			save_slot_checkpoint(slot, slot.resumable.pos, slot.speculative_eligible,
			                     slot.cur_mtp_h_offset);
		finish_slot(slot.id, 0, "");
		return 0;
	}

	if (slot.speculative_eligible && slot.id == 0u && eng_.opts_.mode == ExecMode::Speculative)
		arm_solo_spec_slot0(slot);

	slot.state = SlotState::Decoding;
	slot.resumable.decode_t0 = SteadyClock::now();
	slot.resumable.decode_timing = true;
	update_status_gauges();
	return 0;
}

} /* namespace cinder */
