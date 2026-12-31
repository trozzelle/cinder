#include "runtime/scheduler/internal/scheduler_impl.h"

#include <algorithm>
#include <atomic>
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

bool DualGpuEngine::ExecState::is_slot_multislot_spec_eligible(const SlotCtx &sl) const
{
	return sl.state == SlotState::Decoding && !sl.resumable.item.req.include_logprobs &&
	       !sl.resumable.item.on_scope_token && sl.resumable.item.req.scope_plan == nullptr &&
	       !sl.resumable.samp.penalties_active &&
	       !sampling_filters_from_options(sl.resumable.eff_opts).has_xtc();
}

bool DualGpuEngine::ExecState::is_slot_prediction_verify_eligible(const SlotCtx &sl) const
{
	return is_slot_multislot_spec_eligible(sl) && !sl.resumable.item.req.constraint &&
	       sl.resumable.pred_cursor.active();
}

bool DualGpuEngine::ExecState::mode_supports_prediction_verify() const
{
	return topology_ && topology_->supports_prediction_verify();
}

bool DualGpuEngine::ExecState::has_multislot_spec_active() const
{
	const bool ngram_ok = eng_.opts_.mode == ExecMode::Speculative &&
	                      eng_.opts_.draft_mode == DraftMode::Ngram &&
	                      model_supports_verify_batched(eng_.cfg_) && !eng_.opts_.dump_logits &&
	                      !verify_batched_unsupported_;
	const bool pred_ok = mode_supports_prediction_verify();
	if (!ngram_ok && !pred_ok)
		return false;

	const uint32_t act = count_active_slots();
	const bool ngram_conc_ok =
		ngram_ok && (eng_.opts_.hybrid_draft.max_spec_concurrency == 0u ||
	                     act < eng_.opts_.hybrid_draft.max_spec_concurrency);
	for (const auto &s : slots_) {
		if (!is_slot_multislot_spec_eligible(*s))
			continue;
		const bool slot_wants_verify =
			ngram_conc_ok || (pred_ok && is_slot_prediction_verify_eligible(*s));
		if (!slot_wants_verify)
			continue;
		bool group_ok = true;
		for (const auto &other : slots_) {
			if (other->state == SlotState::Decoding &&
			    lora_bindings_equal(s->resumable.item.resolved_loras,
			                        other->resumable.item.resolved_loras) &&
			    !is_slot_multislot_spec_eligible(*other)) {
				group_ok = false;
				break;
			}
		}
		if (group_ok)
			return true;
	}
	return false;
}

bool DualGpuEngine::ExecState::debug_slot_hold_curve(uint32_t slot_id, SpecHoldCostCurve &out_curve,
                                                     uint32_t *out_current_k) const
{
	if (slot_id >= slots_.size())
		return false;
	const auto &sl = *slots_[slot_id];
	if (sl.state == SlotState::Empty)
		return false;
	out_curve = sl.resumable.adaptive_ctrl.curve();
	if (out_current_k) {
		*out_current_k = sl.resumable.adaptive_ctrl.current_k(
			count_active_slots(), eng_.opts_.hybrid_draft.max_spec_concurrency);
	}
	return true;
}

bool DualGpuEngine::ExecState::can_multislot_spec(const std::vector<uint32_t> &group) const
{
	if (group.empty())
		return false;
	const bool ngram_ok = eng_.opts_.mode == ExecMode::Speculative &&
	                      eng_.opts_.draft_mode == DraftMode::Ngram &&
	                      model_supports_verify_batched(eng_.cfg_) && !eng_.opts_.dump_logits &&
	                      !verify_batched_unsupported_;
	const uint32_t act = count_active_slots();
	const bool ngram_active = ngram_ok && (eng_.opts_.hybrid_draft.max_spec_concurrency == 0u ||
	                                       act < eng_.opts_.hybrid_draft.max_spec_concurrency);
	const bool pred_ok = mode_supports_prediction_verify();
	if (!ngram_active && !pred_ok)
		return false;
	bool any_pred = false;
	for (uint32_t sid : group) {
		const auto &sl = *slots_[sid];
		if (!is_slot_multislot_spec_eligible(sl))
			return false;
		if (pred_ok && is_slot_prediction_verify_eligible(sl))
			any_pred = true;
	}
	return ngram_active || any_pred;
}

int DualGpuEngine::ExecState::run_speculative_round_batched(const std::vector<uint32_t> &group,
                                                            std::string *err)
{
	const uint32_t B = static_cast<uint32_t>(group.size());
	const uint32_t V = eng_.cfg_.vocab_size;
	const uint32_t eff_ctx_len = eng_.effective_kv_seq_limit();
	const uint32_t act_slots = count_active_slots();

	struct SlotDraftPlan {
		uint32_t sid = 0u;
		uint32_t K = 0u;
		uint32_t row_offset = 0u;
		uint32_t remaining = 0u;
		bool stochastic = false;
		bool adaptive_backed_off = false;
		bool ngram_miss = false;
		bool from_prediction = false;
		std::vector<int32_t> verify_tokens;
		std::vector<std::vector<float>> draft_probs;
	};

	std::vector<SlotDraftPlan> plans(B);
	std::vector<BatchItem> items;
	std::vector<int32_t> all_tokens;
	items.reserve(B * 4u);
	all_tokens.reserve(B * 4u);

	uint32_t total_drafted = 0u;
	for (uint32_t bi = 0u; bi < B; bi++) {
		const uint32_t sid = group[bi];
		auto &slot = *slots_[sid];
		auto &pl = plans[bi];
		pl.sid = sid;
		pl.row_offset = static_cast<uint32_t>(items.size());
		pl.stochastic = is_stochastic_temperature(slot.resumable.eff_opts.temperature);
		pl.remaining =
			(slot.resumable.item.req.max_tokens > slot.resumable.stats.generated_tokens)
				? (slot.resumable.item.req.max_tokens -
		                   slot.resumable.stats.generated_tokens)
				: 0u;
		const uint32_t ctx_left = (eff_ctx_len > slot.resumable.pos)
		                                  ? (eff_ctx_len - slot.resumable.pos)
		                                  : 0u;
		const uint32_t slots_left = B - bi;
		const uint32_t budget_items =
			(kMaxVerifyBatchItems > items.size() + slots_left)
				? static_cast<uint32_t>(kMaxVerifyBatchItems - items.size() -
		                                        slots_left)
				: 0u;
		const bool ngram_slot_ok =
			eng_.opts_.mode == ExecMode::Speculative &&
			eng_.opts_.draft_mode == DraftMode::Ngram &&
			(eng_.opts_.hybrid_draft.max_spec_concurrency == 0u ||
		         act_slots < eng_.opts_.hybrid_draft.max_spec_concurrency);
		TokenConstraint *constraint = slot.resumable.item.req.constraint.get();
		ScopedConstraintCheckpoint window(constraint);
		uint32_t K = 0u;
		SpecProposeContext bctx{};
		bctx.anchor_token = slot.resumable.cur_tok;
		bctx.pos = slot.resumable.pos;
		bctx.vocab_size = V;
		bctx.stochastic = pl.stochastic;
		bctx.constraint = constraint;
		bctx.tokenizer = &eng_.tok_;
		bctx.copy_matcher = &slot.resumable.copy_matcher;
		bctx.ngram_min_match = eng_.opts_.ngram_min_match;
		bctx.pred_cursor = &slot.resumable.pred_cursor;

		SpecProposeOutcome bout{};
		if (is_slot_prediction_verify_eligible(slot)) {
			const uint32_t pred_cap = std::max<uint32_t>(8u, eng_.opts_.draft_tokens);
			bctx.max_drafts = std::min<uint32_t>({pred_cap, pl.remaining,
			                                      ctx_left > 1u ? (ctx_left - 1u) : 0u,
			                                      budget_items});
			if (bctx.max_drafts > 0u && pred_drafter_ &&
			    pred_drafter_->propose_slot0_round(bctx, bout, err) == 0) {
				K = static_cast<uint32_t>(bout.tokens.size());
				pl.from_prediction = (K > 0u);
			}
		} else if (ngram_slot_ok) {
			const uint32_t hard_k = std::min<uint32_t>(
				{eng_.opts_.draft_tokens, pl.remaining,
			         ctx_left > 1u ? (ctx_left - 1u) : 0u, budget_items});
			bctx.max_drafts =
				resolve_adaptive_draft_k(eng_.opts_, slot.resumable.adaptive_ctrl,
			                                 hard_k, act_slots, pl.adaptive_backed_off);
			if (bctx.max_drafts > 0u && eng_.spec_drafter_ &&
			    eng_.spec_drafter_->propose_slot0_round(bctx, bout, err) == 0) {
				K = static_cast<uint32_t>(bout.tokens.size());
				pl.ngram_miss = bout.ngram_miss;
			}
		}
		pl.verify_tokens.resize(K + 1u);
		pl.verify_tokens[0] = slot.resumable.cur_tok;
		for (uint32_t i = 0u; i < K; i++)
			pl.verify_tokens[i + 1u] = bout.tokens[i];
		pl.draft_probs = std::move(bout.draft_probs);
		window.restore();
		pl.K = K;
		total_drafted += K;
		for (uint32_t i = 0u; i <= K; i++) {
			items.push_back(BatchItem{sid, slot.resumable.pos + i});
			all_tokens.push_back(pl.verify_tokens[i]);
		}
	}

	/* If no slot found an n-gram match, delegate cleanly to standard batched decode. */
	if (total_drafted == 0u) {
		int drc = run_decode_batch(group, err);
		if (drc == 0) {
			for (const auto &pl : plans) {
				if (pl.adaptive_backed_off &&
				    slots_[pl.sid]->state == SlotState::Decoding) {
					slots_[pl.sid]->resumable.adaptive_ctrl.observe_round(
						0u, 0u, 0.0, 0.0);
				}
			}
		}
		return drc;
	}

	const uint32_t total_items = static_cast<uint32_t>(items.size());
	int rc = eng_.primary_->bind_thread();
	if (rc == 0)
		rc = eng_.primary_->reserve_batch_kv_blocks(items.data(), total_items);
	if (rc == -ENOSPC) {
		uint32_t deficit = 0u;
		for (const auto &pl : plans) {
			const uint32_t cur_blks =
				KvBlockPool::blocks_for_tokens(slots_[pl.sid]->resumable.pos);
			const uint32_t need_blks = KvBlockPool::blocks_for_tokens(
				slots_[pl.sid]->resumable.pos + pl.K + 1u);
			if (need_blks > cur_blks)
				deficit += (need_blks - cur_blks);
		}
		if (try_grow_kv_pool(std::max<uint32_t>(1u, deficit)) == 0) {
			rc = eng_.primary_->bind_thread();
			if (rc == 0)
				rc = eng_.primary_->reserve_batch_kv_blocks(items.data(),
				                                            total_items);
		}
	}
	if (rc == -ENOSPC)
		return run_decode_batch(group, err);
	if (rc != 0) {
		set_err(err, "multi-slot spec reserve_batch_kv_blocks failed (" +
		                     std::to_string(rc) + ")");
		return rc;
	}

	auto release_draft_kv_blocks = [&]() {
		if (eng_.primary_->bind_thread() == 0) {
			for (const auto &pl : plans) {
				if (pl.K > 0u) {
					eng_.primary_->truncate_slot_kv_blocks(
						pl.sid, KvBlockPool::blocks_for_tokens(
								slots_[pl.sid]->resumable.pos));
				}
			}
		}
		eng_.refresh_kv_pool_stats();
	};

	rc = apply_loras_for_step(slots_[group[0]]->resumable.item.resolved_loras,
	                          /*include_primary=*/true,
	                          /*include_secondary=*/false, err);
	if (rc != 0) {
		release_draft_kv_blocks();
		return rc;
	}

	uint32_t batch_compact_topk = 0u;
	if (eng_.opts_.head_screen != HeadScreenMode::Off && !eng_.opts_.dump_logits) {
		bool all_ok = true;
		for (uint32_t bi = 0u; bi < B; bi++) {
			const auto &sl = *slots_[group[bi]];
			const uint32_t need_k = compact_topk_needed(
				sl.resumable.item.req, sl.resumable.samp, sl.resumable.eff_opts,
				eng_.opts_.head_screen, eng_.opts_.dump_logits);
			if (need_k == 0u) {
				all_ok = false;
				break;
			}
			batch_compact_topk = std::max(batch_compact_topk, need_k);
		}
		if (!all_ok)
			batch_compact_topk = 0u;
	}

	bool used_compact = false;
	const auto t_verify_0 = SteadyClock::now();
	rc = eng_.primary_->bind_thread();
	if (rc == 0 && eng_.cfg_.needs_ple_tokens())
		rc = eng_.primary_->set_ple_tokens_batched(items.data(), all_tokens.data(),
		                                           total_items);
	if (rc == 0)
		rc = eng_.primary_->embed_tokens(all_tokens.data(), total_items);
	if (rc == 0) {
		rc = force_verify_batched_enotsup_
		             ? -ENOTSUP
		             : eng_.primary_->run_layer_range_verify_batched(
				       0u, eng_.cfg_.n_layers, items.data(), total_items);
	}
	if (rc == -ENOTSUP) {
		release_draft_kv_blocks();
		verify_batched_unsupported_ = true;
		update_status_gauges();
		return run_decode_batch(group, err);
	}
	if (rc == 0)
		rc = topology_detail::call_lm_head(
			eng_.primary_.get(), total_items, false, batch_compact_topk, verify_logits_,
			static_cast<size_t>(total_items) * V, verify_compact_rows_, used_compact);
	if (rc == 0)
		rc = eng_.primary_->sync();
	if (rc != 0) {
		release_draft_kv_blocks();
		set_err(err, "multi-slot speculative verify failed (" + std::to_string(rc) + ")");
		return rc;
	}
	const auto t_verify_1 = SteadyClock::now();
	const double verify_ms =
		std::chrono::duration<double, std::milli>(t_verify_1 - t_verify_0).count();
	const double single_slot_verify_ms = (B == 1u) ? verify_ms : 0.0;

	spec_mode_active_.store(true, std::memory_order_relaxed);
	eng_.refresh_kv_pool_stats();

	for (uint32_t bi = 0u; bi < B; bi++) {
		auto &pl = plans[bi];
		auto &slot = *slots_[pl.sid];
		TokenConstraint *constraint = slot.resumable.item.req.constraint.get();

		uint32_t n_accepted = 0u;
		int32_t bonus_tok = 0;
		if (constraint) {
			float *slot_logits =
				verify_logits_.data() + static_cast<size_t>(pl.row_offset) * V;
			verify_constrained_drafts(*constraint, eng_.tok_, slot_logits, V,
			                          pl.verify_tokens.data(), pl.K, pl.remaining,
			                          slot.resumable.eff_opts, pl.stochastic,
			                          pl.draft_probs, slot.resumable.rng, target_p_,
			                          residual_p_, n_accepted, bonus_tok);
		} else if (used_compact) {
			verify_compact_speculative_drafts(
				verify_compact_rows_.data() + pl.row_offset, V,
				pl.verify_tokens.data(), pl.K, slot.resumable.eff_opts,
				pl.stochastic, pl.draft_probs, slot.resumable.rng, n_accepted,
				bonus_tok);
		} else {
			float *slot_logits =
				verify_logits_.data() + static_cast<size_t>(pl.row_offset) * V;
			verify_speculative_drafts(slot_logits, V, pl.verify_tokens.data(), pl.K,
			                          slot.resumable.eff_opts, pl.stochastic,
			                          pl.draft_probs, slot.resumable.rng, target_p_,
			                          residual_p_, n_accepted, bonus_tok);
		}

		if (pl.K > 0u) {
			slot.resumable.stats.spec_rounds++;
			slot.resumable.stats.spec_drafted += pl.K;
			slot.resumable.stats.spec_accepted += n_accepted;
		}
		if (!pl.from_prediction) {
			if (pl.K > 0u || pl.adaptive_backed_off)
				slot.resumable.adaptive_ctrl.observe_round(pl.K, n_accepted, 0.0,
				                                           single_slot_verify_ms);
			else if (pl.ngram_miss && single_slot_verify_ms > 0.0)
				slot.resumable.adaptive_ctrl.observe_round(0u, 0u, 0.0,
				                                           single_slot_verify_ms);
		}

		rc = commit_verified_round_prefix(
			slot, pl.verify_tokens, pl.K, n_accepted, bonus_tok, eff_ctx_len,
			/*solo_spec_hooks=*/false, pl.from_prediction, nullptr, 0u, err);
		if (rc != 0)
			return rc;
	}
	return 0;
}

} /* namespace cinder */
