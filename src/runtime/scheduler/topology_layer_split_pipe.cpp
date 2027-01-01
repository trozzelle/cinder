/*
 * Cinder: runtime/scheduler/topology_layer_split_pipe.cpp
 *
 * LayerSplitTopologyRunner pipelined prefill, solo lookahead decode, and
 * dual-microbatch decode execution.
 */

#include "runtime/scheduler/internal/topology_internal.h"
#include "runtime/scheduler/scheduler_topology.h"

#include "backend/common/backend.h"
#include "backend/common/kv_block_pool.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "core/scope_types.h"

#include <macrdna/metal_ring.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "modalities/inkling2/inkling2_model.h"

namespace cinder
{

int LayerSplitTopologyRunner::run_layer_split_solo_prefill(const PrefillStepContext &ctx)
{
	if (ctx.cancelled_out)
		*ctx.cancelled_out = false;
	if (const int rb_rc = discard_lookahead_or_abort_owner(&ctx.slot_id, 1u, ctx.err);
	    rb_rc != 0)
		return rb_rc;

	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	if (ctx.logits_out && ctx.logits_out->size() < cfg.vocab_size)
		ctx.logits_out->resize(cfg.vocab_size);

	scope::ScopeStepCapture cap_primary;
	scope::ScopeStepCapture cap_secondary;
	const bool do_scope_cap =
		(ctx.scope_plan != nullptr && ctx.scope_cap != nullptr && ctx.is_last_chunk);
	const bool is_ink2 = cfg.is_inkling2();
	const auto &segs = host_.inkling2_segments();
	const uint32_t v0_start = is_ink2 ? segs[0].visit_start : 0u;
	const uint32_t v0_end = is_ink2 ? segs[0].visit_end : host_.resolved_split_layer();
	const uint32_t v1_start = is_ink2 ? segs[1].visit_start : host_.resolved_split_layer();
	const uint32_t v1_end = is_ink2 ? segs[1].visit_end : cfg.n_layers;
	const uint32_t chunk = std::max<uint32_t>(1u, opts.prefill_chunk);
	const uint32_t seg_start = ctx.pos;
	const uint32_t seg_end = ctx.target_end;
	const uint32_t seg_len = seg_end - seg_start;
	const uint32_t n_chunks = (seg_len + chunk - 1u) / chunk;
	const size_t elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t res_dim = cfg.residual_dim();
	const uint32_t dir = (pri->kind() == BackendKind::Metal) ? MACRDNA_METAL_DIR_METAL_TO_R9700
	                                                         : MACRDNA_METAL_DIR_R9700_TO_METAL;

	std::atomic<bool> failed{false};
	int prod_rc = 0;
	int cons_rc = 0;
	uint64_t prod_handoffs = 0u;
	std::vector<topology_internal::TimeInterval> prod_intervals;
	std::vector<topology_internal::TimeInterval> cons_intervals;
	prod_intervals.reserve(n_chunks);
	cons_intervals.reserve(n_chunks);

	auto cancelled_now = [&]() -> bool {
		return (ctx.req_cancel && ctx.req_cancel->load(std::memory_order_relaxed)) ||
		       host_.global_cancel_flag().load(std::memory_order_acquire);
	};

	std::thread producer([&]() {
		int rc = pri->bind_thread();
		if (rc != 0) {
			prod_rc = rc;
			failed.store(true, std::memory_order_release);
			return;
		}
		for (uint32_t c = 0u; c < n_chunks; c++) {
			if (failed.load(std::memory_order_acquire) || cancelled_now()) {
				if (cancelled_now()) {
					prod_rc = -ECANCELED;
					failed.store(true, std::memory_order_release);
				}
				return;
			}
			const uint32_t p = seg_start + c * chunk;
			const uint32_t n = std::min(chunk, seg_end - p);
			rc = 0;
			const bool cap_this = do_scope_cap && (c + 1u == n_chunks);
			const bool bind_this =
				cap_this || (ctx.scope_plan && ctx.scope_plan->has_intervention());
			topology_detail::ScopedBackendScope p_scope_guard(
				bind_this ? pri : nullptr, ctx.scope_plan,
				cap_this ? &cap_primary : nullptr);
			if (cfg.needs_ple_tokens() &&
			    !(ctx.scope_plan && ctx.scope_plan->disable_lookup))
				rc = pri->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + p, p,
				                              n);
			if (rc == 0)
				rc = pri->embed_tokens(ctx.prompt_ids + p, n);
			if (rc == 0)
				rc = pri->run_layer_range_slot(v0_start, v0_end, ctx.slot_id, p, n);
			if (rc == 0)
				rc = pri->sync();
			if (rc != 0) {
				prod_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}

			struct macrdna_metal_ring_slot rslot{};
			rc = topology_internal::ring_acquire_write_cancelable(host_.ring(), failed,
			                                                      &rslot);
			if (rc != 0) {
				if (prod_rc == 0 && rc != -ECANCELED)
					prod_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}

			const auto th0 = topology_internal::SteadyClock::now();
			const size_t payload =
				is_ink2 ? topology_detail::inkling2_boundary_payload_bytes(
						  cfg, v0_end, n, opts.wire_f32)
					: (static_cast<size_t>(n) * res_dim * elem_bytes);
			if (payload > rslot.capacity)
				rc = -EINVAL;
			if (rc == 0)
				rc = pri->write_hidden_to_shared(
					host_.shared_buf(), rslot.byte_offset, n, opts.wire_f32);
			if (rc == 0)
				rc = pri->sync();
			if (rc == 0) {
				const uint64_t tag =
					(static_cast<uint64_t>(p) << 32) | static_cast<uint64_t>(n);
				const size_t sync_bytes = is_ink2 ? 0u : payload;
				rc = macrdna_metal_ring_publish(host_.ring(), rslot.slot_index,
				                                sync_bytes, dir, tag);
			}
			const auto th1 = topology_internal::SteadyClock::now();
			prod_intervals.emplace_back(th0, th1);
			prod_handoffs++;

			if (rc != 0) {
				prod_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}
		}
	});

	std::thread consumer([&]() {
		int rc = sec->bind_thread();
		if (rc != 0) {
			cons_rc = rc;
			failed.store(true, std::memory_order_release);
			return;
		}
		for (uint32_t c = 0u; c < n_chunks; c++) {
			struct macrdna_metal_ring_slot rslot{};
			rc = topology_internal::ring_acquire_read_cancelable(host_.ring(), failed,
			                                                     &rslot);
			if (rc != 0) {
				if (cons_rc == 0 && rc != -ECANCELED)
					cons_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}

			const uint32_t p = static_cast<uint32_t>(rslot.tag >> 32);
			const uint32_t n = static_cast<uint32_t>(rslot.tag & 0xFFFFFFFFULL);

			const auto th0 = topology_internal::SteadyClock::now();
			rc = sec->read_hidden_from_shared(host_.shared_buf(), rslot.byte_offset, n,
			                                  opts.wire_f32);
			if (rc == 0)
				rc = sec->sync();
			const auto th1 = topology_internal::SteadyClock::now();
			cons_intervals.emplace_back(th0, th1);

			int rel_rc =
				macrdna_metal_ring_release_read(host_.ring(), rslot.slot_index);
			if (rc == 0 && rel_rc != 0)
				rc = rel_rc;

			if (rc == 0) {
				const bool cap_this = do_scope_cap && (c + 1u == n_chunks);
				const bool bind_this =
					cap_this ||
					(ctx.scope_plan && ctx.scope_plan->has_intervention());
				topology_detail::ScopedBackendScope s_scope_guard(
					bind_this ? sec : nullptr, ctx.scope_plan,
					cap_this ? &cap_secondary : nullptr);
				if (cfg.needs_ple_tokens() &&
				    !(ctx.scope_plan && ctx.scope_plan->disable_lookup))
					rc = sec->set_ple_tokens_slot(ctx.slot_id,
					                              ctx.prompt_ids + p, p, n);
				if (rc == 0)
					rc = sec->run_layer_range_slot(v1_start, v1_end,
					                               ctx.slot_id, p, n);
				if (rc == 0 && ctx.is_last_chunk && c + 1u == n_chunks &&
				    ctx.logits_out)
					rc = sec->final_norm_and_lm_head(n, true,
					                                 ctx.logits_out->data());
				if (rc == 0)
					rc = sec->sync();
			}

			if (rc != 0) {
				cons_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}
		}
	});

	producer.join();
	consumer.join();
	if (do_scope_cap && !failed.load(std::memory_order_acquire) && prod_rc == 0 &&
	    cons_rc == 0) {
		topology_detail::merge_split_step_captures(cap_primary, cap_secondary, v0_start,
		                                           v0_end, v1_start, v1_end, cfg,
		                                           *ctx.scope_cap);
	}

	if (cancelled_now()) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		if (ctx.cancelled_out)
			*ctx.cancelled_out = true;
		return 0;
	}
	if (failed.load(std::memory_order_acquire) || prod_rc != 0 || cons_rc != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		int rc = prod_rc != 0 ? prod_rc : (cons_rc != 0 ? cons_rc : -EIO);
		topology_internal::set_err(ctx.err, "layer-split pipelined prefill failed (" +
		                                            std::to_string(rc) + ")");
		return rc;
	}

	prod_intervals.insert(prod_intervals.end(), cons_intervals.begin(), cons_intervals.end());
	host_.add_slot_handoff_stats(
		ctx.slot_id, topology_internal::merged_intervals_us(std::move(prod_intervals)),
		prod_handoffs);
	return 0;
}

int LayerSplitTopologyRunner::run_layer_split_decode_solo(uint32_t sid, const BatchItem &item,
                                                          int32_t tok, const DecodeStepContext &ctx,
                                                          bool &launched_lookahead)
{
	launched_lookahead = false;
	uint64_t task_id = 0u;
	uint64_t lora_sig = 0u;
	uint32_t remaining = 0u;
	if (!host_.query_slot_lookahead_info(sid, task_id, lora_sig, remaining))
		return -EINVAL;
	if (solo_spec_.last_task_id != task_id) {
		solo_spec_.miss_streak = 0u;
		solo_spec_.cooldown_steps = 0u;
		solo_spec_.last_task_id = task_id;
	}

	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	const uint32_t V = cfg.vocab_size;
	double h_us_pri = 0.0;
	uint64_t h_cnt_pri = 0u;

	const bool hit_buffered = solo_spec_.buffered && solo_spec_.slot_id == sid &&
	                          solo_spec_.draft_pos == item.pos && solo_spec_.draft_tok == tok &&
	                          solo_spec_.lora_sig == lora_sig;
	if (hit_buffered) {
		solo_spec_.buffered = false;
		solo_spec_.has_rec_snap = false;
		h_us_pri = solo_spec_.pri_handoff_us;
		h_cnt_pri = 1u;
	} else {
		if (solo_spec_.buffered) {
			const int rb_rc = discard_lookahead_or_abort_owner(&sid, 1u, ctx.err);
			if (rb_rc != 0)
				return rb_rc;
		}
		dispatch_ls_primary(&item, &tok, 1u, item.pos, /*snapshot_recurrent_first=*/false);
		const int prc = wait_ls_worker();
		if (prc != 0) {
			host_.sync_backends();
			(void)macrdna_metal_ring_reset(host_.ring());
			topology_internal::set_err(ctx.err, "layer-split solo primary failed (" +
			                                            std::to_string(prc) + ")");
			return prc;
		}
		h_us_pri = ls_job_.handoff_us;
		h_cnt_pri = ls_job_.handoff_count;
	}

	bool launched = false;
	bool primary_has_rec_ple = false;
	int32_t draft_tok = -1;
	const uint32_t next_pos = item.pos + 1u;
	const uint32_t eff_ctx = host_.effective_kv_seq_limit();
	const bool can_spec = layer_split_solo_spec_arch_ok(sid, primary_has_rec_ple) &&
	                      remaining > 1u && next_pos < eff_ctx;
	if (can_spec) {
		if (solo_spec_.cooldown_steps > 0u) {
			solo_spec_.cooldown_steps--;
		} else {
			if (host_.propose_solo_lookahead_token(sid, V, draft_tok) &&
			    draft_tok >= 0 && static_cast<uint32_t>(draft_tok) < V) {
				const BatchItem next_item{sid, next_pos};
				if (pri->bind_thread() == 0 &&
				    pri->reserve_batch_kv_blocks(&next_item, 1u) == 0) {
					dispatch_ls_primary(&next_item, &draft_tok, 1u, next_pos,
					                    primary_has_rec_ple);
					launched = true;
					ls_pipe_stats_.solo_attempts++;
				}
			}
		}
	}

	const auto tr0 = topology_internal::SteadyClock::now();
	macrdna_metal_ring_slot rslot{};
	int rc = topology_internal::ring_acquire_read_cancelable(host_.ring(), ls_job_.cancel,
	                                                         &rslot);
	if (rc == 0)
		rc = sec->bind_thread();
	if (rc == 0)
		rc = sec->read_hidden_from_shared(host_.shared_buf(), rslot.byte_offset, 1u,
		                                  opts.wire_f32);
	if (rc == 0)
		rc = sec->sync();
	if (rc == 0)
		rc = macrdna_metal_ring_release_read(host_.ring(), rslot.slot_index);
	const auto tr1 = topology_internal::SteadyClock::now();

	if (rc == 0 && cfg.needs_ple_tokens())
		rc = sec->set_ple_tokens_batched(&item, &tok, 1u);
	if (rc == 0)
		rc = sec->run_layer_range_batched(host_.resolved_split_layer(), cfg.n_layers, &item,
		                                  1u);
	if (rc == 0 && ctx.logits_out && ctx.compact_rows_out && ctx.used_compact_out)
		rc = topology_detail::call_lm_head(sec, 1u, false, ctx.compact_topk,
		                                   *ctx.logits_out, static_cast<size_t>(V),
		                                   *ctx.compact_rows_out, *ctx.used_compact_out);
	if (rc == 0)
		rc = sec->sync();
	if (rc != 0 && launched)
		ls_job_.cancel.store(true, std::memory_order_release);

	int rb_rc = 0;
	if (launched) {
		const int spec_rc = wait_ls_worker();
		const uint32_t keep_blocks = KvBlockPool::blocks_for_tokens(next_pos);
		if (rc == 0 && spec_rc == 0) {
			solo_spec_.buffered = true;
			solo_spec_.slot_id = sid;
			solo_spec_.draft_pos = next_pos;
			solo_spec_.draft_tok = draft_tok;
			solo_spec_.prev_kv_blocks = keep_blocks;
			solo_spec_.has_rec_snap = ls_job_.snapshot_taken;
			solo_spec_.pri_handoff_us = ls_job_.handoff_us;
			solo_spec_.lora_sig = lora_sig;
			launched_lookahead = true;
		} else {
			rb_rc = settle_solo_spec_rollback(sid, keep_blocks, ls_job_.snapshot_taken,
			                                  /*drain_ring=*/(spec_rc == 0),
			                                  /*reset_ring=*/(spec_rc != 0), ctx.err);
		}
		publish_ls_pipe_stats();
	}

	if (rc != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		topology_internal::set_err(ctx.err, "layer-split solo secondary failed (" +
		                                            std::to_string(rc) + ")");
		return rc;
	}
	if (rb_rc != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		return rb_rc;
	}
	host_.add_slot_handoff_stats(sid, h_us_pri + topology_internal::elapsed_us(tr0, tr1),
	                             h_cnt_pri);
	return 0;
}

int LayerSplitTopologyRunner::run_layer_split_decode_microbatch(const DecodeStepContext &ctx)
{
	if (const int rb_rc = discard_lookahead_or_abort_owner(ctx.slot_ids, ctx.n_items, ctx.err);
	    rb_rc != 0)
		return rb_rc;
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *sec = host_.secondary();
	const uint32_t V = cfg.vocab_size;
	const uint32_t B = ctx.n_items;
	const uint32_t B_a = (B + 1u) / 2u;
	const uint32_t B_b = B - B_a;

	dispatch_ls_primary(ctx.items, ctx.tokens, B_a, ctx.items[0].pos,
	                    /*snapshot_recurrent_first=*/false);
	int rc = wait_ls_worker();
	if (rc != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		topology_internal::set_err(ctx.err, "layer-split microbatch primary(A) failed (" +
		                                            std::to_string(rc) + ")");
		return rc;
	}
	const double h_us_a = ls_job_.handoff_us;
	const uint64_t h_cnt_a = ls_job_.handoff_count;

	dispatch_ls_primary(ctx.items + B_a, ctx.tokens + B_a, B_b, ctx.items[B_a].pos,
	                    /*snapshot_recurrent_first=*/false);

	auto run_secondary_micro = [&](const BatchItem *sub_items, const int32_t *sub_toks,
	                               uint32_t sub_n, uint32_t topk,
	                               std::vector<float> &logits_dst,
	                               std::vector<CompactLogitRow> &compact_dst,
	                               bool &used_compact, double &read_us) -> int {
		const auto tr0 = topology_internal::SteadyClock::now();
		macrdna_metal_ring_slot rslot{};
		int s_rc = topology_internal::ring_acquire_read_cancelable(host_.ring(),
		                                                           ls_job_.cancel, &rslot);
		if (s_rc == 0)
			s_rc = sec->bind_thread();
		if (s_rc == 0)
			s_rc = sec->read_hidden_from_shared(host_.shared_buf(), rslot.byte_offset,
			                                    sub_n, opts.wire_f32);
		if (s_rc == 0)
			s_rc = sec->sync();
		if (s_rc == 0)
			s_rc = macrdna_metal_ring_release_read(host_.ring(), rslot.slot_index);
		const auto tr1 = topology_internal::SteadyClock::now();
		read_us = topology_internal::elapsed_us(tr0, tr1);

		if (s_rc == 0 && cfg.needs_ple_tokens())
			s_rc = sec->set_ple_tokens_batched(sub_items, sub_toks, sub_n);
		if (s_rc == 0)
			s_rc = sec->run_layer_range_batched(host_.resolved_split_layer(),
			                                    cfg.n_layers, sub_items, sub_n);
		if (s_rc == 0)
			s_rc = topology_detail::call_lm_head(sec, sub_n, false, topk, logits_dst,
			                                     static_cast<size_t>(sub_n) * V,
			                                     compact_dst, used_compact);
		if (s_rc == 0)
			s_rc = sec->sync();
		return s_rc;
	};

	bool used_a = false;
	double read_ua = 0.0;
	const int rc_a = run_secondary_micro(ctx.items, ctx.tokens, B_a, ctx.compact_topk,
	                                     ls_mb_logits_a_, ls_mb_compact_a_, used_a, read_ua);
	if (rc_a != 0)
		ls_job_.cancel.store(true, std::memory_order_release);

	const int rc_b_pri = wait_ls_worker();
	if (rc_a != 0 || rc_b_pri != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		const int fail_rc = (rc_a != 0) ? rc_a : rc_b_pri;
		topology_internal::set_err(ctx.err, "layer-split microbatch overlap failed (" +
		                                            std::to_string(fail_rc) + ")");
		return fail_rc;
	}
	const double h_us_b = ls_job_.handoff_us;
	const uint64_t h_cnt_b = ls_job_.handoff_count;

	bool used_b = false;
	double read_ub = 0.0;
	const int rc_b = run_secondary_micro(ctx.items + B_a, ctx.tokens + B_a, B_b,
	                                     used_a ? ctx.compact_topk : 0u, ls_mb_logits_b_,
	                                     ls_mb_compact_b_, used_b, read_ub);
	if (rc_b != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		topology_internal::set_err(ctx.err, "layer-split microbatch secondary(B) failed (" +
		                                            std::to_string(rc_b) + ")");
		return rc_b;
	}

	if (used_a && used_b) {
		*ctx.used_compact_out = true;
		ctx.compact_rows_out->resize(B);
		for (uint32_t i = 0u; i < B_a; ++i)
			(*ctx.compact_rows_out)[i] = ls_mb_compact_a_[i];
		for (uint32_t i = 0u; i < B_b; ++i)
			(*ctx.compact_rows_out)[B_a + i] = ls_mb_compact_b_[i];
	} else if (used_a != used_b) {
		topology_internal::set_err(ctx.err,
		                           "layer-split microbatch compact logit mode mismatch");
		return -EIO;
	} else {
		*ctx.used_compact_out = false;
		const size_t need = static_cast<size_t>(B) * V;
		if (ctx.logits_out->size() < need)
			ctx.logits_out->resize(need);
		std::memcpy(ctx.logits_out->data(), ls_mb_logits_a_.data(),
		            static_cast<size_t>(B_a) * V * sizeof(float));
		std::memcpy(ctx.logits_out->data() + static_cast<size_t>(B_a) * V,
		            ls_mb_logits_b_.data(), static_cast<size_t>(B_b) * V * sizeof(float));
	}

	for (uint32_t i = 0u; i < B_a; ++i)
		host_.add_slot_handoff_stats(ctx.slot_ids[i], h_us_a + read_ua, h_cnt_a);
	for (uint32_t i = 0u; i < B_b; ++i)
		host_.add_slot_handoff_stats(ctx.slot_ids[B_a + i], h_us_b + read_ub, h_cnt_b);
	ls_pipe_stats_.microbatch_steps++;
	publish_ls_pipe_stats();
	return 0;
}

} /* namespace cinder */
