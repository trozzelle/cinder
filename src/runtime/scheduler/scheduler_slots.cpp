#include "runtime/scheduler/internal/scheduler_impl.h"
#include "runtime/cache/kv_swap_store.h"
#include "runtime/session/scope_lens_exec.h"
#include "scope/store/scope_lens.h"
#include "text/reasoning_parser.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

ComputeBackend *DualGpuEngine::ExecState::head_backend_for_step(bool is_prefill) const
{
	return topology_ ? topology_->head_backend_for_step(is_prefill) : eng_.primary_.get();
}

void DualGpuEngine::ExecState::finalize_scope_telemetry(ComputeBackend *head_backend,
                                                        const scope::ScopePlan *plan,
                                                        scope::ScopeStepCapture &&cap,
                                                        ScopeStepTelemetry &out)
{
	out = ScopeStepTelemetry{};
	out.step = std::move(cap);
	if (!plan || !head_backend)
		return;
	if ((plan->flags & scope::kScopeCaptureLens) == 0u || plan->lens_layers.empty())
		return;
	if (head_backend->bind_thread() != 0)
		return;
	const auto jlens = eng_.active_jlens();
	const scope::LoadedJlens *active_jl =
		(jlens && jlens->loaded() && jlens->n_layers == scope_depth_count(eng_.cfg_) &&
	         jlens->d_model == eng_.cfg_.d_model)
			? jlens.get()
			: nullptr;
	(void)scope::compute_step_lens_rows(
		*head_backend, eng_.cfg_.d_model, eng_.cfg_.residual_dim(), eng_.cfg_.vocab_size,
		*plan, out.step, active_jl, out.lens_active, out.lens_logit, out.lens_is_jlens);
}

void DualGpuEngine::ExecState::emit_token(SlotCtx &slot, int32_t tok_id, const TokenLogprob *lp,
                                          ScopeStepTelemetry *telemetry)
{
	slot.resumable.stats.generated_ids.push_back(tok_id);
	slot.resumable.stats.generated_tokens++;
	if (slot.resumable.samp.penalties_active) {
		slot.resumable.samp.gen_counts[tok_id]++;
		if (slot.resumable.samp.penalties.needs_history()) {
			slot.resumable.samp.recent_tokens.push_back(tok_id);
			if (slot.resumable.samp.recent_tokens.size() >
			    static_cast<size_t>(kMaxRepeatWindow)) {
				const size_t excess = slot.resumable.samp.recent_tokens.size() -
				                      static_cast<size_t>(kMaxRepeatWindow);
				slot.resumable.samp.recent_tokens.erase(
					slot.resumable.samp.recent_tokens.begin(),
					slot.resumable.samp.recent_tokens.begin() +
						static_cast<ptrdiff_t>(excess));
			}
		}
	}

	std::string piece = eng_.tok_.decode_token(tok_id);
	const bool is_eos = tok_id >= 0 && eng_.tok_.is_eos(tok_id);
	const bool report_lp = slot.resumable.item.req.include_logprobs &&
	                       slot.resumable.item.on_logprob && !is_eos;
	const bool report_scope = static_cast<bool>(slot.resumable.item.on_scope_token) && !is_eos;
	const uint32_t n_depth = scope_depth_count(eng_.cfg_);

	auto make_client_lp = [&]() -> TokenLogprob {
		TokenLogprob trimmed = *lp;
		if (trimmed.top.size() > slot.resumable.item.req.top_logprobs)
			trimmed.top.resize(slot.resumable.item.req.top_logprobs);
		return trimmed;
	};

	if (slot.resumable.stop_filter.active()) {
		if (is_eos)
			return;
		if (report_lp || report_scope) {
			SlotSampling &s = slot.resumable.samp;
			const size_t t_start = s.text_bytes;
			const size_t t_end = s.text_bytes + piece.size();
			if (report_lp && lp)
				s.pending.push_back({t_start, t_end, make_client_lp()});
			if (report_scope)
				s.scope_pending.push_back(
					{t_start, t_end,
				         build_scope_token_event(tok_id, piece, n_depth, lp,
				                                 telemetry)});
			s.text_bytes = t_end;
		}
		std::string safe = slot.resumable.stop_filter.feed(piece);
		if (report_lp || report_scope) {
			slot.resumable.samp.released_bytes += safe.size();
			if (report_lp)
				release_logprobs(slot.resumable.samp,
				                 slot.resumable.item.on_logprob,
				                 /*include_partial=*/false);
			if (report_scope)
				release_scope_events(slot.resumable.samp,
				                     slot.resumable.item.on_scope_token,
				                     /*include_partial=*/false);
			if (slot.resumable.stop_filter.stopped()) {
				if (report_lp) {
					release_logprobs(slot.resumable.samp,
					                 slot.resumable.item.on_logprob,
					                 /*include_partial=*/true);
					slot.resumable.samp.pending.clear();
				}
				if (report_scope) {
					release_scope_events(slot.resumable.samp,
					                     slot.resumable.item.on_scope_token,
					                     /*include_partial=*/true);
					slot.resumable.samp.scope_pending.clear();
				}
			}
		}
		if (!safe.empty() && slot.resumable.item.on_token)
			slot.resumable.item.on_token(tok_id, safe);
		if (slot.resumable.stop_filter.stopped()) {
			slot.resumable.stats.stopped_by_sequence = true;
			slot.resumable.stats.matched_stop =
				slot.resumable.stop_filter.matched_stop();
		}
	} else {
		if (report_lp && lp)
			slot.resumable.item.on_logprob(tok_id, make_client_lp());
		if (report_scope) {
			scope::ScopeTokenEvent ev =
				build_scope_token_event(tok_id, piece, n_depth, lp, telemetry);
			ev.index = slot.resumable.samp.scope_token_idx++;
			slot.resumable.item.on_scope_token(ev);
		}
		if (slot.resumable.item.on_token)
			slot.resumable.item.on_token(tok_id, piece);
	}
}

void DualGpuEngine::ExecState::finish_slot(uint32_t slot_id, int rc, const std::string &err_msg)
{
	std::string rb_err;
	int final_rc = rc;
	if (topology_) {
		const int rb_rc = topology_->discard_lookahead_for_finish(slot_id, &rb_err);
		if (rb_rc != 0 && final_rc == 0)
			final_rc = rb_rc;
	}
	auto &slot = *slots_[slot_id];
	if (slot.state == SlotState::Empty)
		return;

	if (slot.resumable.decode_timing) {
		slot.resumable.stats.decode_ms =
			elapsed_ms(slot.resumable.decode_t0, SteadyClock::now());
		slot.resumable.decode_timing = false;
	} else if (slot.resumable.prefill_timing) {
		slot.resumable.stats.prefill_ms =
			elapsed_ms(slot.resumable.prefill_t0, SteadyClock::now());
		slot.resumable.prefill_timing = false;
	}

	if (slot_id == 0u)
		disable_spec_history_mode(slot);

	if (final_rc == 0 && slot.resumable.stop_filter.active() &&
	    !slot.resumable.stop_filter.stopped() && !slot.resumable.stats.cancelled)
		emit_stop_tail(slot.resumable.stop_filter, slot.resumable.samp,
		               slot.resumable.item);
	if (slot.resumable.stats.stopped_by_sequence)
		slot.resumable.stats.cancelled = false;

	if (slot.resumable.pred_cursor.initialized()) {
		const PredictionStats pstats = slot.resumable.pred_cursor.stats();
		slot.resumable.stats.accepted_prediction_tokens = pstats.accepted_tokens;
		slot.resumable.stats.rejected_prediction_tokens = pstats.rejected_tokens;
	}

	auto cb = std::move(slot.resumable.item.on_done);
	RunStats final_stats = std::move(slot.resumable.stats);

	/* Immediately reclaim paged KV blocks so they return to Free/Warm without delay */
	if (topology_) {
		const KvHolderSet kvh = topology_->kv_holders().batch_kv_holders();
		for (uint32_t i = 0u; i < kvh.count; ++i) {
			if (kvh.holders[i] && kvh.holders[i]->bind_thread() == 0)
				kvh.holders[i]->reset_slot(slot_id);
		}
		if (eng_.opts_.mode == ExecMode::Speculative && slot_id == 0u && eng_.secondary_ &&
		    eng_.secondary_->bind_thread() == 0) {
			eng_.secondary_->reset_slot(0u);
		}
	}

	eng_.release_request_loras(slot.resumable.item.resolved_loras);
	slot.clear();
	eng_.sweep_draining_loras();
	maybe_prefetch_preempted();
	update_status_gauges();

	if (cb)
		cb(final_rc, final_stats, (final_rc != rc && !rb_err.empty()) ? rb_err : err_msg);
}

void DualGpuEngine::ExecState::sweep_cancelled()
{
	std::deque<BatchSubmitItem> dropped;
	bool global_cancel = false;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		global_cancel = cancel_all_flag_.exchange(false, std::memory_order_acq_rel);
		if (global_cancel) {
			dropped.swap(pending_);
		} else if (!pending_.empty()) {
			auto it = pending_.begin();
			while (it != pending_.end()) {
				if (is_req_cancelled(it->req)) {
					dropped.push_back(std::move(*it));
					it = pending_.erase(it);
				} else {
					++it;
				}
			}
		}
	}

	std::vector<std::unique_ptr<PreemptedSlot>> dropped_preempted;
	auto pit = preempted_.begin();
	while (pit != preempted_.end()) {
		auto &p = **pit;
		if (global_cancel || is_req_cancelled(p.resumable.item.req)) {
			dropped_preempted.push_back(std::move(*pit));
			pit = preempted_.erase(pit);
		} else {
			++pit;
		}
	}

	for (uint32_t s = 0u; s < max_slots_; s++) {
		auto &slot = *slots_[s];
		if (slot.state == SlotState::Empty)
			continue;
		if (global_cancel || is_req_cancelled(slot.resumable.item.req)) {
			slot.resumable.stats.cancelled = true;
			if (slot.state == SlotState::RemotePrefilling && topology_ &&
			    topology_->pd_job_active() && topology_->pd_job_slot_id() == s) {
				topology_->cancel_pd_job();
			} else {
				finish_slot(s, 0, "");
			}
		}
	}

	if (!dropped_preempted.empty() || !dropped.empty())
		update_status_gauges();

	for (auto &p : dropped_preempted) {
		if (p->swap_handle != 0u && eng_.kv_swap_store_) {
			eng_.kv_swap_store_->remove(p->swap_handle);
			p->swap_handle = 0u;
		}
		if (p->resumable.decode_timing) {
			p->resumable.stats.decode_ms =
				elapsed_ms(p->resumable.decode_t0, SteadyClock::now());
			p->resumable.decode_timing = false;
		} else if (p->resumable.prefill_timing) {
			p->resumable.stats.prefill_ms =
				elapsed_ms(p->resumable.prefill_t0, SteadyClock::now());
			p->resumable.prefill_timing = false;
		}
		p->resumable.stats.cancelled = true;
		eng_.release_request_loras(p->resumable.item.resolved_loras);
		if (p->resumable.item.on_done)
			p->resumable.item.on_done(0, p->resumable.stats, "");
	}
	if (!dropped_preempted.empty())
		maybe_prefetch_preempted();

	for (auto &it : dropped) {
		RunStats st{};
		st.prompt_tokens = static_cast<uint32_t>(it.req.prompt_ids.size());
		st.cancelled = true;
		eng_.release_request_loras(it.resolved_loras);
		if (it.on_done)
			it.on_done(0, st, "");
	}
}

void DualGpuEngine::ExecState::admit_pending(bool has_external_waiters)
{
	for (;;) {
		/* Find a free slot that is not concurrently installing a restored snapshot */
		uint32_t free_sid = UINT32_MAX;
		{
			std::lock_guard<std::mutex> lk(slot_meta_mu_);
			for (uint32_t s = 0u; s < max_slots_; s++) {
				if (slots_[s]->state == SlotState::Empty && !slot_installing_[s]) {
					free_sid = s;
					break;
				}
			}
		}
		if (free_sid == UINT32_MAX)
			break;

		/* Always prioritize resuming preempted_ slots before admitting new pending_ requests */
		if (!preempted_.empty()) {
			if (!try_resume_preempted(free_sid, has_external_waiters))
				break;
			continue;
		}

		const uint32_t prior_active = count_active_slots();
		const bool use_batch_bounds = (max_slots_ >= 2u || prior_active > 0u);
		const uint32_t max_blks =
			use_batch_bounds ? min_max_kv_blocks_for_batch() : min_max_kv_blocks();
		const uint32_t avail_blks = (prior_active > 0u) ? min_avail_kv_blocks_for_batch()
		                                                : min_avail_kv_blocks();
		const uint32_t uncommitted = count_uncommitted_prefill_blocks();
		const uint32_t eff_avail =
			(avail_blks > uncommitted) ? (avail_blks - uncommitted) : 0u;
		const bool is_hybrid = is_slot_hybrid(/*solo_spec=*/false);

		BatchSubmitItem item;
		size_t remaining_after = 0u;
		bool deferred_by_watermark = false;
		uint32_t grow_deficit = 0u;
		{
			std::lock_guard<std::mutex> lk(queue_mu_);
			if (pending_.empty())
				break;

			const auto &front_req = pending_.front().req;
			if (!front_req.prompt_ids.empty() &&
			    front_req.prompt_ids.size() <= eng_.opts_.context_len &&
			    max_blks > 0u) {
				const uint32_t prompt_len =
					static_cast<uint32_t>(front_req.prompt_ids.size());
				const uint32_t prompt_blks =
					KvBlockPool::blocks_for_tokens(prompt_len);
				/*
				 * Never defer oversized (prompt_blks > max_blks) or cancelled
				 * prompts behind the watermark: pop and reject/cancel immediately
				 * so they cannot head-of-line block valid requests.
				 */
				if (prompt_blks <= max_blks && !is_req_cancelled(front_req) &&
				    !cancel_all_flag_.load(std::memory_order_acquire) &&
				    prior_active > 0u) {
					const bool isolate_kv =
						front_req.scope_plan &&
						front_req.scope_plan->isolates_prefix_cache();
					uint32_t shared_blks = 0u;
					if (!is_hybrid && !isolate_kv &&
					    prompt_len > kKvBlockSize) {
						shared_blks = count_shared_prefix_blocks(
							prefix_keys(front_req).data(),
							prompt_len - 1u);
					}
					const uint32_t unshared_blks =
						(prompt_blks > shared_blks)
							? (prompt_blks - shared_blks)
							: 0u;
					const uint32_t need_blks =
						unshared_blks + kDecodeHeadroomBlocks;
					if (eff_avail < need_blks) {
						deferred_by_watermark = true;
						grow_deficit = need_blks - eff_avail;
					}
				}
			}

			if (!deferred_by_watermark) {
				item = std::move(pending_.front());
				pending_.pop_front();
				remaining_after = pending_.size();
			}
		}
		if (deferred_by_watermark) {
			if (grow_deficit > 0u && try_grow_kv_pool(grow_deficit) == 0)
				continue;
			break;
		}

		/* Validate before touching any backend slot */
		RunStats err_stats{};
		err_stats.prompt_tokens = static_cast<uint32_t>(item.req.prompt_ids.size());
		if (item.req.prompt_ids.empty()) {
			eng_.release_request_loras(item.resolved_loras);
			update_status_gauges(has_external_waiters);
			if (item.on_done)
				item.on_done(-EINVAL, err_stats, "prompt_ids is empty");
			continue;
		}
		if (item.req.prompt_ids.size() > eng_.opts_.context_len) {
			eng_.release_request_loras(item.resolved_loras);
			update_status_gauges(has_external_waiters);
			if (item.on_done)
				item.on_done(-EINVAL, err_stats,
				             "prompt length exceeds context_len");
			continue;
		}
		if (is_req_cancelled(item.req) ||
		    cancel_all_flag_.load(std::memory_order_acquire)) {
			err_stats.cancelled = true;
			eng_.release_request_loras(item.resolved_loras);
			update_status_gauges(has_external_waiters);
			if (item.on_done)
				item.on_done(0, err_stats, "");
			continue;
		}
		if (max_blks > 0u) {
			const uint32_t prompt_blks =
				KvBlockPool::blocks_for_tokens(err_stats.prompt_tokens);
			if (prompt_blks > max_blks) {
				eng_.release_request_loras(item.resolved_loras);
				update_status_gauges(has_external_waiters);
				if (item.on_done)
					item.on_done(-ENOSPC, err_stats,
					             "prompt exceeds --kv-pool-tokens capacity");
				continue;
			}
		}

		/*
		 * Sampling controls beyond the HTTP caps are refused before any backend slot is touched (the server
		 * already answers 400; this protects every other caller of the engine API).
		 */
		const EngineOptions eff_preview = effective_opts_for(eng_.opts_, item.req);
		SamplingPenalties pen;
		pen.frequency_penalty = item.req.frequency_penalty;
		pen.presence_penalty = item.req.presence_penalty;
		pen.repeat_penalty = eff_preview.repeat_penalty;
		pen.repeat_last_n = eff_preview.repeat_last_n;
		pen.dry_multiplier = eff_preview.dry_multiplier;
		pen.dry_base = eff_preview.dry_base;
		pen.dry_allowed_length = eff_preview.dry_allowed_length;
		pen.dry_penalty_last_n = eff_preview.dry_penalty_last_n;
		pen.dry_sequence_breakers = eff_preview.dry_sequence_breakers;
		pen.logit_bias = item.req.logit_bias;
		const SamplingFilters eff_filters = sampling_filters_from_options(eff_preview);
		std::string samp_err;
		if (validate_sampling_penalties(pen, eng_.cfg_.vocab_size, &samp_err) != 0 ||
		    validate_sampling_filters(eff_filters, &samp_err) != 0 ||
		    validate_logprobs_request(item.req.include_logprobs, item.req.top_logprobs,
		                              &samp_err) != 0) {
			eng_.release_request_loras(item.resolved_loras);
			update_status_gauges(has_external_waiters);
			if (item.on_done)
				item.on_done(-EINVAL, err_stats, samp_err);
			continue;
		}
		if (pen.has_dry()) {
			if (!has_cached_dry_breakers_ ||
			    cached_dry_breakers_ != pen.dry_sequence_breakers) {
				cached_dry_breakers_ = pen.dry_sequence_breakers;
				cached_dry_breaker_ids_ =
					build_dry_breaker_ids(eng_.tok_, cached_dry_breakers_);
				has_cached_dry_breakers_ = true;
			}
			pen.dry_breaker_ids = cached_dry_breaker_ids_;
		}
		/* Penalties, bias, XTC, logprobs and scope tracing are exact only on the row a token is sampled from: no solo speculation. */
		const bool scope_active = (item.req.scope_plan && item.req.scope_plan->active()) ||
		                          static_cast<bool>(item.on_scope_token);
		const bool needs_exact_decode = !pen.empty() || eff_filters.has_xtc() ||
		                                item.req.include_logprobs || scope_active;

		/*
		 * Option 2 Hybrid Speculative Auto-Switch:
		 * If slot 0 is currently active in solo speculative mode and a 2nd request
		 * is being admitted, transition slot 0 cleanly at the round boundary to
		 * batched target decode before admitting the new slot.
		 */
		if (eng_.opts_.mode == ExecMode::Speculative &&
		    slots_[0]->state != SlotState::Empty && slots_[0]->speculative_eligible) {
			transition_slot0_from_spec(*slots_[0]);
		}

		/* Atomically claim an idle, non-installing slot (honoring soft id_slot affinity)
		 * and mark is_processing = true under slot_meta_mu_ before touching slot state. */
		uint32_t chosen = UINT32_MAX;
		{
			std::lock_guard<std::mutex> lk(slot_meta_mu_);
			if (item.req.preferred_slot >= 0 &&
			    static_cast<uint32_t>(item.req.preferred_slot) < max_slots_) {
				const uint32_t pref =
					static_cast<uint32_t>(item.req.preferred_slot);
				if (slots_[pref]->state == SlotState::Empty &&
				    !slot_installing_[pref])
					chosen = pref;
			}
			if (chosen == UINT32_MAX && slots_[free_sid]->state == SlotState::Empty &&
			    !slot_installing_[free_sid]) {
				chosen = free_sid;
			}
			if (chosen == UINT32_MAX) {
				for (uint32_t s = 0u; s < max_slots_; s++) {
					if (slots_[s]->state == SlotState::Empty &&
					    !slot_installing_[s]) {
						chosen = s;
						break;
					}
				}
			}
			if (chosen != UINT32_MAX) {
				free_sid = chosen;
				slot_statuses_[free_sid].is_processing = true;
			}
		}
		if (chosen == UINT32_MAX) {
			std::lock_guard<std::mutex> qlk(queue_mu_);
			pending_.push_front(std::move(item));
			break;
		}

		const bool solo_spec =
			(eng_.opts_.mode == ExecMode::Speculative && free_sid == 0u &&
		         prior_active == 0u && remaining_after == 0u && !has_external_waiters &&
		         !needs_exact_decode && !item.vision && item.req.prediction_ids.empty());

		auto &slot = *slots_[free_sid];
		slot.clear();
		slot.id = free_sid;
		slot.resumable.id_task = next_task_id_++;
		slot.resumable.item = std::move(item);
		if (!slot.resumable.item.req.prediction_ids.empty()) {
			const int32_t vocab_sz = static_cast<int32_t>(eng_.cfg_.vocab_size);
			std::vector<int32_t> valid_pred;
			valid_pred.reserve(slot.resumable.item.req.prediction_ids.size());
			for (int32_t tid : slot.resumable.item.req.prediction_ids) {
				if (tid >= 0 && tid < vocab_sz)
					valid_pred.push_back(tid);
			}
			const int32_t think_close =
				(slot.resumable.item.req.prediction_think_close_id >= 0 &&
			         slot.resumable.item.req.prediction_think_close_id < vocab_sz)
					? slot.resumable.item.req.prediction_think_close_id
					: -1;
			if (!valid_pred.empty()) {
				slot.resumable.pred_cursor.init(std::move(valid_pred),
				                                think_close >= 0, think_close);
			}
		}
		slot.resumable.eff_opts = eff_preview;
		slot.resumable.rng.seed(slot.resumable.eff_opts.seed);
		slot.resumable.stop_filter =
			StopSequenceFilter(slot.resumable.item.req.stop_strings);
		slot.resumable.samp.penalties_active = !pen.empty();
		if (pen.needs_history() && !slot.resumable.item.req.prompt_ids.empty()) {
			const size_t total = slot.resumable.item.req.prompt_ids.size();
			const size_t keep =
				std::min<size_t>(total, static_cast<size_t>(kMaxRepeatWindow));
			slot.resumable.samp.recent_tokens.assign(
				slot.resumable.item.req.prompt_ids.end() -
					static_cast<ptrdiff_t>(keep),
				slot.resumable.item.req.prompt_ids.end());
		}
		slot.resumable.samp.penalties = std::move(pen);
		slot.resumable.stats = RunStats{};
		slot.resumable.stats.prompt_tokens =
			static_cast<uint32_t>(slot.resumable.item.req.prompt_ids.size());
		slot.resumable.stats.shared_zero_copy = eng_.shared_zero_copy_;
		if (eng_.opts_.mode == ExecMode::ExpertSplit)
			slot.resumable.stats.expert_split_count = eng_.resolved_hip_experts_;
		slot.speculative_eligible = solo_spec;
		if (eng_.opts_.mode == ExecMode::Speculative) {
			AdaptiveDraftConfig acfg = eng_.opts_.adaptive_draft;
			acfg.max_k = std::min<uint32_t>(acfg.max_k, eng_.opts_.draft_tokens);
			slot.resumable.adaptive_ctrl.configure(acfg);
			slot.resumable.adaptive_ctrl.set_cost_curve(eng_.spec_hold_cost_curve_);
			slot.resumable.adaptive_ctrl.reset(eng_.opts_.draft_tokens);
		}

		/* Defer miss recording when cached_len == 0 because run_prefill_chunk retries once at pos == 0 */
		const uint32_t cached_len =
			try_restore_slot_prefix(slot, solo_spec, /*record_miss=*/false);
		if (cached_len == 0u) {
			if (is_disagg_mode()) {
				if (eng_.secondary_ && eng_.secondary_->bind_thread() == 0)
					eng_.secondary_->reset_slot(free_sid);
			} else {
				if (eng_.primary_->bind_thread() == 0)
					eng_.primary_->reset_slot(free_sid);
				if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
					if (eng_.secondary_->bind_thread() == 0)
						eng_.secondary_->reset_slot(free_sid);
				} else if (solo_spec && eng_.secondary_) {
					if (eng_.secondary_->bind_thread() == 0)
						eng_.secondary_->reset_slot(0u);
				}
			}
		}

		const uint32_t prompt_len = slot.resumable.stats.prompt_tokens;
		slot.resumable.stats.prefill_tokens_computed = prompt_len - cached_len;
		slot.resumable.prompt_pos = cached_len;
		slot.resumable.pos = cached_len;
		if (cached_len > 0u) {
			const auto &keys = prefix_keys(slot.resumable.item.req);
			slot.resumable.processed.assign(keys.begin(), keys.begin() + cached_len);
		}
		if (solo_spec && eng_.spec_drafter_ && eng_.spec_drafter_->uses_target_taps())
			arm_sidecar_taps(slot);
		if (cached_len > 0u)
			feed_copy_history(slot, slot.resumable.item.req.prompt_ids.data(),
			                  cached_len);
		if (eng_.prefix_cache_ && eng_.prefix_cache_->enabled() &&
		    slot.resumable.item.req.prefix_checkpoint_pos > cached_len &&
		    slot.resumable.item.req.prefix_checkpoint_pos < prompt_len) {
			slot.resumable.ckpt_target = slot.resumable.item.req.prefix_checkpoint_pos;
		}
		slot.state = SlotState::Prefilling;
		slot.resumable.prefill_t0 = SteadyClock::now();
		slot.resumable.prefill_timing = true;
		if (cached_len > 0u && slot.resumable.item.on_prefill_progress)
			slot.resumable.item.on_prefill_progress(cached_len, prompt_len, cached_len);
	}
	update_status_gauges(has_external_waiters);
}

} /* namespace cinder */
