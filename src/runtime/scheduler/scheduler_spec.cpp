#include "runtime/scheduler/internal/scheduler_impl.h"
#include "base/log.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

int DualGpuEngine::ExecState::commit_speculative_round_state(
	SlotCtx &slot, const std::vector<int32_t> &verify_tokens, uint32_t K, uint32_t commit_idx,
	bool done, std::string *err)
{
	SpecDrafter *drafter = eng_.spec_drafter_.get();
	const bool is_external = (drafter && drafter->kind() == SpecDrafterKind::External);
	const bool target_has_rec = has_recurrent_state(eng_.cfg_);
	const bool draft_has_rec = is_external && has_recurrent_state(eng_.draft_cfg_);
	const uint32_t accepted_len = commit_idx + 1u;

	SpecCommitContext cctx{};
	cctx.verify_tokens = verify_tokens.data();
	cctx.K = K;
	cctx.commit_idx = commit_idx;
	cctx.slot_pos = slot.resumable.pos;
	cctx.done = done;
	cctx.taps_armed = slot.sidecar_taps;
	cctx.draft_zero_replay = slot.draft_zero_replay;
	cctx.draft_has_recurrent = draft_has_rec;
	cctx.cur_mtp_h_offset = slot.cur_mtp_h_offset;
	cctx.mtp_has_prev_h = slot.mtp_has_prev_h;

	SpecCommitOutcome cout{};
	int rc = 0;

	/*
	 * Same-GPU drafters (Sidecar tap promotion, MTP hidden export/refresh) must run BEFORE
	 * target replay overwrites staged taps or hidden states. External draft sync runs after
	 * target sync below.
	 */
	if (drafter && !is_external) {
		rc = drafter->commit_slot0_round(cctx, cout, err);
		if (rc != 0)
			return rc;
		if (cout.handoff_count > 0u) {
			slot.resumable.stats.handoff_total_us += cout.handoff_us;
			slot.resumable.stats.handoff_count += cout.handoff_count;
		}
		if (cout.next_mtp_has_prev_h) {
			slot.cur_mtp_h_offset = cout.next_mtp_h_offset;
			slot.mtp_has_prev_h = true;
		}
	}

	rc = eng_.primary_->bind_thread();
	if (rc == 0) {
		if (slot.target_zero_replay) {
			rc = eng_.primary_->commit_recurrent_slot(commit_idx);
		} else if (commit_idx < K && target_has_rec) {
			rc = eng_.primary_->rollback_recurrent_state();
			if (rc == 0 && eng_.cfg_.needs_ple_tokens())
				rc = eng_.primary_->set_ple_tokens(
					verify_tokens.data(), slot.resumable.pos, accepted_len);
			if (rc == 0)
				rc = eng_.primary_->embed_tokens(verify_tokens.data(),
				                                 accepted_len);
			if (rc == 0)
				rc = eng_.primary_->run_layer_range(
					0u, eng_.cfg_.n_layers, slot.resumable.pos, accepted_len);
			if (rc == 0)
				rc = eng_.primary_->sync();
		}
	}
	if (rc != 0) {
		set_err(err, "speculative target state sync failed");
		return rc;
	}

	if (is_external) {
		rc = drafter->commit_slot0_round(cctx, cout, err);
		if (rc != 0)
			return rc;
	}
	if (cout.tap_commit_failed) {
		CINDER_LOG_WARN("scheduler",
		                "sidecar tap commit failed (%d); decoding this request "
		                "without speculation",
		                cout.tap_commit_rc);
		transition_slot0_from_spec(slot);
	}
	return 0;
}

int DualGpuEngine::ExecState::commit_verified_round_prefix(
	SlotCtx &slot, const std::vector<int32_t> &verify_tokens, uint32_t K, uint32_t n_accepted,
	int32_t bonus_tok, uint32_t eff_ctx_len, bool solo_spec_hooks, bool from_prediction,
	const float *dump_logits_rows, uint32_t vocab_size, std::string *err)
{
	bool done = false;
	bool stopped_in_drafts = false;
	uint32_t emitted_accepted = 0u;
	uint32_t last_logit_idx = n_accepted;

	for (uint32_t i = 0u; i < n_accepted; i++) {
		const int32_t tok = verify_tokens[i + 1u];
		last_logit_idx = i;
		emit_token(slot, tok);
		emitted_accepted++;
		if (!from_prediction && slot.resumable.pred_cursor.initialized())
			slot.resumable.pred_cursor.on_standard_token(
				tok, slot.resumable.stats.generated_ids);
		if (should_stop_slot(slot, tok, /*check_context=*/false)) {
			if (is_req_cancelled(slot.resumable.item.req))
				slot.resumable.stats.cancelled = true;
			done = true;
			stopped_in_drafts = true;
			break;
		}
	}

	if (!done && slot.resumable.stats.generated_tokens < slot.resumable.item.req.max_tokens) {
		last_logit_idx = n_accepted;
		emit_token(slot, bonus_tok);
		if (!from_prediction && slot.resumable.pred_cursor.initialized())
			slot.resumable.pred_cursor.on_standard_token(
				bonus_tok, slot.resumable.stats.generated_ids);
		if (should_stop_slot(slot, bonus_tok, /*check_context=*/false)) {
			if (is_req_cancelled(slot.resumable.item.req))
				slot.resumable.stats.cancelled = true;
			done = true;
		}
	}

	if (from_prediction) {
		const uint32_t eff_drafted = stopped_in_drafts ? emitted_accepted : K;
		slot.resumable.pred_cursor.on_verify_result(eff_drafted, emitted_accepted,
		                                            done ? -1 : bonus_tok,
		                                            slot.resumable.stats.generated_ids);
		const PredictionStats pstats = slot.resumable.pred_cursor.stats();
		slot.resumable.stats.accepted_prediction_tokens = pstats.accepted_tokens;
		slot.resumable.stats.rejected_prediction_tokens = pstats.rejected_tokens;
	}

	if (dump_logits_rows != nullptr && vocab_size > 0u) {
		const float *src =
			dump_logits_rows + static_cast<size_t>(last_logit_idx) * vocab_size;
		slot.resumable.stats.last_logits.assign(src, src + vocab_size);
	}

	const uint32_t commit_idx = done ? last_logit_idx : n_accepted;
	const uint32_t accepted_prefix_len = commit_idx + 1u;

	SpecDrafter *drafter = eng_.spec_drafter_.get();
	bool state_committed = false;
	if (solo_spec_hooks) {
		if (!done ||
		    (!slot.resumable.stats.cancelled && !slot.resumable.stats.stopped_by_sequence &&
		     eng_.prefix_cache_ && eng_.prefix_cache_->enabled())) {
			const int rc = commit_speculative_round_state(slot, verify_tokens, K,
			                                              commit_idx, done, err);
			if (rc != 0)
				return rc;
			state_committed = true;
		}
	}

	const uint32_t prev_pos = slot.resumable.pos;
	for (uint32_t j = 0u; j < accepted_prefix_len; j++)
		slot.resumable.processed.push_back(prefix_key_for_token(
			slot.resumable.item.lora_sig, slot.resumable.item.prompt_cache_salt,
			verify_tokens[j]));
	slot.resumable.pos += accepted_prefix_len;
	slot.resumable.cur_tok = bonus_tok;

	if (!done && hybrid_copy_enabled(slot)) {
		/* The history already ends with the anchor: add the accepted drafts and the new anchor. */
		if (commit_idx > 0u)
			slot.resumable.copy_matcher.append_tokens(verify_tokens.data() + 1u,
			                                          commit_idx);
		slot.resumable.copy_matcher.append_tokens(&bonus_tok, 1u);
	}

	/*
	 * Seal full 16-token KV blocks ONLY after acceptance for [prev_pos, prev_pos + accepted],
	 * and trim any trailing unhashed blocks allocated for rejected draft tokens.
	 */
	if (!slot.resumable.stats.cancelled) {
		const uint32_t keep_blks = KvBlockPool::blocks_for_tokens(slot.resumable.pos);
		const bool sec_kv = solo_spec_hooks && drafter &&
		                    drafter->owns_secondary_kv_blocks() && state_committed;
		if (commit_idx < K && eng_.primary_->bind_thread() == 0)
			eng_.primary_->truncate_slot_kv_blocks(slot.id, keep_blks);
		if (sec_kv && commit_idx < K)
			drafter->truncate_kv_on_reject(keep_blks);
		commit_slot_kv_blocks(slot.id, slot.resumable.processed.data(), prev_pos,
		                      accepted_prefix_len, sec_kv);
	}

	if (done || slot.resumable.pos >= eff_ctx_len) {
		if (solo_spec_hooks)
			disable_spec_history_mode(slot);
		if (!slot.resumable.stats.cancelled && !slot.resumable.stats.stopped_by_sequence &&
		    slot.resumable.pos < eng_.opts_.context_len) {
			save_slot_checkpoint(slot, slot.resumable.pos, solo_spec_hooks,
			                     solo_spec_hooks ? slot.cur_mtp_h_offset : 0u);
		}
		finish_slot(slot.id, 0, "");
	}
	return 0;
}

int DualGpuEngine::ExecState::run_speculative_round_slot0(SlotCtx &slot, std::string *err)
{
	SpecDrafter *drafter = eng_.spec_drafter_.get();
	if (!drafter) {
		transition_slot0_from_spec(slot);
		return run_decode_batch({0u}, err);
	}
	ComputeBackend *draft = eng_.draft_backend();
	const uint32_t V = eng_.cfg_.vocab_size;
	const uint32_t max_tokens = slot.resumable.item.req.max_tokens;
	const uint32_t remaining = max_tokens - slot.resumable.stats.generated_tokens;
	const uint32_t eff_ctx_len = eng_.effective_kv_seq_limit();
	if (slot.resumable.pos >= eff_ctx_len) {
		disable_spec_history_mode(slot);
		finish_slot(slot.id, 0, "");
		return 0;
	}
	const uint32_t ctx_left = eff_ctx_len - slot.resumable.pos;
	const uint32_t max_pkt_k = drafter->max_round_drafts(eng_.opts_.draft_tokens);
	const uint32_t hard_max_k =
		std::min<uint32_t>({eng_.opts_.draft_tokens, remaining,
	                            ctx_left > 1u ? (ctx_left - 1u) : 0u, max_pkt_k});

	if (hard_max_k == 0u) {
		/* Only 1 context slot left: run 1 normal batched decode step on slot 0 */
		transition_slot0_from_spec(slot);
		return run_decode_batch({0u}, err);
	}

	bool adaptive_backed_off = false;
	uint32_t K = resolve_adaptive_draft_k(eng_.opts_, slot.resumable.adaptive_ctrl, hard_max_k,
	                                      count_active_slots(), adaptive_backed_off);

	int rc = apply_loras_for_step(slot.resumable.item.resolved_loras, /*include_primary=*/true,
	                              /*include_secondary=*/false, err);
	if (rc != 0)
		return rc;
	if (!slot.target_zero_replay && has_recurrent_state(eng_.cfg_)) {
		rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->snapshot_recurrent_state();
		if (rc != 0) {
			set_err(err, "speculative target snapshot_recurrent_state failed");
			return rc;
		}
	}
	rc = drafter->prepare_round_state(slot.draft_zero_replay,
	                                  has_recurrent_state(eng_.draft_cfg_), err);
	if (rc != 0)
		return rc;

	const bool stochastic = is_stochastic_temperature(slot.resumable.eff_opts.temperature);
	draft_logits_.resize(V);
	verify_tokens_.resize(K + 1u);
	verify_tokens_[0] = slot.resumable.cur_tok;
	if (stochastic)
		draft_probs_.resize(K);
	else
		draft_probs_.clear();

	rc = draft->bind_thread();
	if (rc != 0) {
		set_err(err, "speculative draft bind_thread failed");
		return rc;
	}

	/*
	 * A constrained request drafts under its grammar: draft logits are masked and the constraint advances
	 * with every draft, then it is rewound so verification re-advances it with the tokens actually emitted.
	 * The guard rewinds on a failed draft step too, so an error never leaves unemitted drafts accepted.
	 */
	TokenConstraint *constraint = slot.resumable.item.req.constraint.get();
	ScopedConstraintCheckpoint window(constraint);
	const auto t_draft_0 = SteadyClock::now();
	bool ngram_miss = false;
	double draft_ms = 0.0;

	SpecProposeContext pctx{};
	pctx.anchor_token = slot.resumable.cur_tok;
	pctx.pos = slot.resumable.pos;
	pctx.max_drafts = K;
	pctx.vocab_size = V;
	pctx.stochastic = stochastic;
	pctx.eff_opts = &slot.resumable.eff_opts;
	pctx.rng = &slot.resumable.rng;
	pctx.constraint = constraint;
	pctx.tokenizer = &eng_.tok_;
	pctx.copy_matcher = &slot.resumable.copy_matcher;
	pctx.hybrid_cfg = &eng_.opts_.hybrid_draft;
	pctx.hybrid_copy_allowed = hybrid_copy_enabled(slot);
	pctx.hybrid_max_k = std::min<uint32_t>({spec_max_verify_rows(eng_.opts_) - 1u, remaining,
	                                        ctx_left > 1u ? (ctx_left - 1u) : 0u});
	pctx.active_slots = count_active_slots();
	pctx.ngram_min_match = eng_.opts_.ngram_min_match;
	pctx.cur_mtp_h_offset = slot.cur_mtp_h_offset;
	pctx.mtp_has_prev_h = slot.mtp_has_prev_h;
	pctx.scratch_logits = &draft_logits_;

	if (K == 0u) {
		rc = drafter->maintain_on_zero_draft(pctx, err);
		if (rc != 0)
			return rc;
		verify_tokens_.resize(1u);
		draft_probs_.clear();
	} else {
		SpecProposeOutcome pout{};
		std::string propose_err;
		rc = drafter->propose_slot0_round(pctx, pout, &propose_err);
		if (rc != 0) {
			if (drafter->fallback_to_plain_on_propose_error()) {
				CINDER_LOG_WARN("scheduler",
				                "speculative draft failed (%d%s%s); decoding "
				                "this request without speculation",
				                rc, propose_err.empty() ? "" : ": ",
				                propose_err.c_str());
				window.restore();
				transition_slot0_from_spec(slot);
				return run_decode_batch({0u}, err);
			}
			set_err(err, !propose_err.empty() ? propose_err
			                                  : "speculative draft step failed (" +
			                                            std::to_string(rc) + ")");
			return rc;
		}
		K = static_cast<uint32_t>(pout.tokens.size());
		ngram_miss = pout.ngram_miss;
		verify_tokens_.resize(K + 1u);
		verify_tokens_[0] = slot.resumable.cur_tok;
		for (uint32_t i = 0u; i < K; i++)
			verify_tokens_[i + 1u] = pout.tokens[i];
		draft_probs_ = std::move(pout.draft_probs);
		const auto t_draft_1 = SteadyClock::now();
		if (pout.counts_draft_time && K > 0u) {
			draft_ms = std::chrono::duration<double, std::milli>(t_draft_1 - t_draft_0)
			                   .count();
		}
	}
	window.restore();
	if (constraint)
		verify_tokens_.resize(K + 1u);

	const uint32_t verify_end_pos = slot.resumable.pos + K;
	const BatchItem verify_item{0u, verify_end_pos};
	rc = eng_.primary_->bind_thread();
	if (rc == 0)
		rc = eng_.primary_->reserve_batch_kv_blocks(&verify_item, 1u);
	if (rc == -ENOSPC) {
		const uint32_t cur_blks = KvBlockPool::blocks_for_tokens(slot.resumable.pos);
		const uint32_t need_blks = KvBlockPool::blocks_for_tokens(verify_end_pos + 1u);
		const uint32_t deficit = (need_blks > cur_blks) ? (need_blks - cur_blks) : 1u;
		if (try_grow_kv_pool(deficit) == 0) {
			rc = eng_.primary_->bind_thread();
			if (rc == 0)
				rc = eng_.primary_->reserve_batch_kv_blocks(&verify_item, 1u);
		}
	}
	if (rc == -ENOSPC) {
		transition_slot0_from_spec(slot);
		return run_decode_batch({0u}, err);
	}
	if (rc != 0) {
		set_err(err, "speculative target reserve_batch_kv_blocks failed (" +
		                     std::to_string(rc) + ")");
		return rc;
	}

	const uint32_t spec_compact_topk = compact_topk_needed(
		slot.resumable.item.req, slot.resumable.samp, slot.resumable.eff_opts,
		eng_.opts_.head_screen, eng_.opts_.dump_logits);
	bool spec_used_compact = false;
	const auto t_verify_0 = SteadyClock::now();
	rc = eng_.primary_->bind_thread();
	if (rc == 0 && eng_.cfg_.needs_ple_tokens())
		rc = eng_.primary_->set_ple_tokens(verify_tokens_.data(), slot.resumable.pos,
		                                   K + 1u);
	if (rc == 0)
		rc = eng_.primary_->embed_tokens(verify_tokens_.data(), K + 1u);
	if (rc == 0)
		rc = eng_.primary_->run_layer_range(0u, eng_.cfg_.n_layers, slot.resumable.pos,
		                                    K + 1u);
	if (rc == 0)
		rc = topology_detail::call_lm_head(
			eng_.primary_.get(), K + 1u, false, spec_compact_topk, verify_logits_,
			static_cast<size_t>(K + 1u) * V, verify_compact_rows_, spec_used_compact);
	if (rc == 0)
		rc = eng_.primary_->sync();
	if (rc != 0) {
		set_err(err, "speculative target verify failed (" + std::to_string(rc) + ")");
		return rc;
	}
	const auto t_verify_1 = SteadyClock::now();
	const double verify_ms =
		std::chrono::duration<double, std::milli>(t_verify_1 - t_verify_0).count();

	uint32_t n_accepted = 0u;
	int32_t bonus_tok = 0;
	if (constraint) {
		/* Rows are masked in place; dump_logits reports the raw target logits like the batched path does. */
		if (eng_.opts_.dump_logits)
			verify_raw_logits_.assign(verify_logits_.begin(), verify_logits_.end());
		verify_constrained_drafts(
			*constraint, eng_.tok_, verify_logits_.data(), V, verify_tokens_.data(), K,
			remaining, slot.resumable.eff_opts, stochastic, draft_probs_,
			slot.resumable.rng, target_p_, residual_p_, n_accepted, bonus_tok);
	} else if (spec_used_compact) {
		verify_compact_speculative_drafts(verify_compact_rows_.data(), V,
		                                  verify_tokens_.data(), K, slot.resumable.eff_opts,
		                                  stochastic, draft_probs_, slot.resumable.rng,
		                                  n_accepted, bonus_tok);
	} else {
		verify_speculative_drafts(verify_logits_.data(), V, verify_tokens_.data(), K,
		                          slot.resumable.eff_opts, stochastic, draft_probs_,
		                          slot.resumable.rng, target_p_, residual_p_, n_accepted,
		                          bonus_tok);
	}

	if (K > 0u) {
		slot.resumable.stats.spec_rounds++;
		slot.resumable.stats.spec_drafted += K;
		slot.resumable.stats.spec_accepted += n_accepted;
	}
	if (K > 0u || adaptive_backed_off || ngram_miss) {
		if (!ngram_miss)
			slot.resumable.adaptive_ctrl.observe_round(K, n_accepted, draft_ms,
			                                           verify_ms);
		else if (verify_ms > 0.0)
			slot.resumable.adaptive_ctrl.observe_round(0u, 0u, 0.0, verify_ms);
	}

	eng_.refresh_kv_pool_stats();
	const float *dump_rows = eng_.opts_.dump_logits ? (constraint ? verify_raw_logits_.data()
	                                                              : verify_logits_.data())
	                                                : nullptr;
	return commit_verified_round_prefix(slot, verify_tokens_, K, n_accepted, bonus_tok,
	                                    eff_ctx_len, /*solo_spec_hooks=*/true,
	                                    /*from_prediction=*/false, dump_rows, V, err);
}

} /* namespace cinder */
