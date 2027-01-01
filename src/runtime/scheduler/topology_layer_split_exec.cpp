/*
 * Cinder: runtime/scheduler/topology_layer_split_exec.cpp
 *
 * LayerSplitTopologyRunner synchronous ring handoffs, Inkling2 multi-segment
 * execution, and prefill/decode/embed/teacher-forced entry points.
 */

#include "runtime/scheduler/internal/topology_internal.h"
#include "runtime/scheduler/scheduler_topology.h"

#include "backend/common/backend.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "core/scope_types.h"
#include "modalities/inkling2/inkling2_model.h"

#include <macrdna/metal_ring.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{

int LayerSplitTopologyRunner::run_layer_split_handoff_between(
	ComputeBackend *src, ComputeBackend *dst, uint32_t n_tokens, size_t payload_bytes,
	uint32_t seq_tag, double &handoff_us, uint64_t &handoff_count, std::string *err)
{
	const uint32_t dir = (src->kind() == BackendKind::Metal) ? MACRDNA_METAL_DIR_METAL_TO_R9700
	                                                         : MACRDNA_METAL_DIR_R9700_TO_METAL;

	const auto th0 = topology_internal::SteadyClock::now();
	struct macrdna_metal_ring_slot wslot{};
	int rc = macrdna_metal_ring_acquire_write(host_.ring(), UINT64_MAX, &wslot);
	if (rc == 0 && payload_bytes > wslot.capacity)
		rc = -EINVAL;
	if (rc == 0)
		rc = src->write_hidden_to_shared(host_.shared_buf(), wslot.byte_offset, n_tokens,
		                                 host_.options().wire_f32);
	if (rc == 0)
		rc = src->sync();
	if (rc == 0) {
		const size_t sync_bytes = host_.config().is_inkling2() ? 0u : payload_bytes;
		rc = macrdna_metal_ring_publish(host_.ring(), wslot.slot_index, sync_bytes, dir,
		                                seq_tag);
	}
	struct macrdna_metal_ring_slot rslot{};
	if (rc == 0)
		rc = macrdna_metal_ring_acquire_read(host_.ring(), UINT64_MAX, &rslot);
	if (rc == 0)
		rc = dst->bind_thread();
	if (rc == 0)
		rc = dst->read_hidden_from_shared(host_.shared_buf(), rslot.byte_offset, n_tokens,
		                                  host_.options().wire_f32);
	if (rc == 0)
		rc = macrdna_metal_ring_release_read(host_.ring(), rslot.slot_index);
	const auto th1 = topology_internal::SteadyClock::now();

	if (rc != 0) {
		host_.sync_backends();
		(void)macrdna_metal_ring_reset(host_.ring());
		topology_internal::set_err(err, "batched layer-split ring handoff failed (" +
		                                        std::to_string(rc) + ")");
		return rc;
	}
	handoff_us += topology_internal::elapsed_us(th0, th1);
	handoff_count++;
	return 0;
}

int LayerSplitTopologyRunner::run_layer_split_handoff(uint32_t n_tokens, uint32_t seq_tag,
                                                      double &handoff_us, uint64_t &handoff_count,
                                                      std::string *err)
{
	const EngineOptions &opts = host_.options();
	const ModelConfig &cfg = host_.config();
	const size_t elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t n_bytes = static_cast<size_t>(n_tokens) * cfg.residual_dim() * elem_bytes;
	return run_layer_split_handoff_between(host_.primary(), host_.secondary(), n_tokens,
	                                       n_bytes, seq_tag, handoff_us, handoff_count, err);
}

int LayerSplitTopologyRunner::run_inkling2_layer_split_step(
	const BatchItem *items, uint32_t slot_id, uint32_t pos, uint32_t n_tokens,
	const int32_t *token_ids, bool compute_logits, bool last_token_only, uint32_t seq_tag,
	const std::vector<uint32_t> &stat_slots, std::string *err, float *hidden_out,
	uint32_t compact_topk, bool *out_used_compact, std::vector<float> *logits_dst,
	std::vector<CompactLogitRow> *compact_dst)
{
	const auto &segs = host_.inkling2_segments();
	if (segs.empty()) {
		topology_internal::set_err(err, "inkling2 layer-split segments are empty");
		return -EINVAL;
	}
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	const ModelConfig &cfg = host_.config();
	const bool wire_f32 = host_.options().wire_f32;

	int rc = pri->embed_tokens(token_ids, n_tokens);
	if (rc != 0)
		return rc;

	double h_us = 0.0;
	uint64_t h_cnt = 0u;

	for (size_t s = 0u; s < segs.size(); s++) {
		const Inkling2VisitSegment &seg = segs[s];
		ComputeBackend *owner = (seg.owner_gpu == 0u) ? pri : sec;
		rc = owner->bind_thread();
		if (rc == 0) {
			rc = items ? owner->run_layer_range_batched(seg.visit_start, seg.visit_end,
			                                            items, n_tokens)
			           : owner->run_layer_range_slot(seg.visit_start, seg.visit_end,
			                                         slot_id, pos, n_tokens);
		}
		if (rc != 0)
			return rc;

		if (s + 1u < segs.size()) {
			ComputeBackend *next_owner = (segs[s + 1u].owner_gpu == 0u) ? pri : sec;
			const size_t payload_bytes =
				topology_detail::inkling2_boundary_payload_bytes(
					cfg, seg.visit_end, n_tokens, wire_f32);
			rc = run_layer_split_handoff_between(
				owner, next_owner, n_tokens, payload_bytes,
				seq_tag + static_cast<uint32_t>(s), h_us, h_cnt, err);
			if (rc != 0)
				return rc;
		}
	}

	for (uint32_t sid : stat_slots)
		host_.add_slot_handoff_stats(sid, h_us, h_cnt);

	ComputeBackend *final_owner = (segs.back().owner_gpu == 0u) ? pri : sec;
	rc = final_owner->bind_thread();
	if (rc == 0 && hidden_out) {
		rc = final_owner->extract_last_hidden(n_tokens, hidden_out);
	} else if (rc == 0 && compute_logits && logits_dst && compact_dst) {
		bool local_compact = false;
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
		const size_t need_floats = static_cast<size_t>(out_tokens) * cfg.vocab_size;
		rc = topology_detail::call_lm_head(final_owner, n_tokens, last_token_only,
		                                   out_used_compact ? compact_topk : 0u,
		                                   *logits_dst, need_floats, *compact_dst,
		                                   local_compact);
		if (out_used_compact)
			*out_used_compact = local_compact;
	}
	if (rc == 0)
		rc = final_owner->sync();
	return rc;
}

int LayerSplitTopologyRunner::run_prefill_chunk(const PrefillStepContext &ctx)
{
	if (ctx.use_ls_solo_pipe)
		return run_layer_split_solo_prefill(ctx);

	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	int rc = pri->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "prefill primary bind_thread failed");
		return rc;
	}

	topology_detail::ScopedBackendScope p_scope(pri, ctx.scope_plan, ctx.scope_cap);
	topology_detail::ScopedBackendScope s_scope(sec, ctx.scope_plan, ctx.scope_cap);
	if (cfg.is_inkling2()) {
		return run_inkling2_layer_split_step(nullptr, ctx.slot_id, ctx.pos, ctx.n_tokens,
		                                     ctx.prompt_ids + ctx.pos, ctx.is_last_chunk,
		                                     true, ctx.pos, {ctx.slot_id}, ctx.err, nullptr,
		                                     ctx.compact_topk, ctx.used_compact_out,
		                                     ctx.logits_out, ctx.compact_rows_out);
	}
	if (cfg.needs_ple_tokens() && !ctx.skip_ple)
		rc = pri->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + ctx.pos, ctx.pos,
		                              ctx.n_tokens);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.prompt_ids + ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.vision)
		rc = topology_detail::vision_stage_chunk(pri, *ctx.vision, ctx.pos, ctx.n_tokens,
		                                         /*inject=*/true, 0u,
		                                         host_.resolved_split_layer());
	if (rc == 0)
		rc = pri->run_layer_range_slot(0u, host_.resolved_split_layer(), ctx.slot_id,
		                               ctx.pos, ctx.n_tokens);
	if (rc == 0) {
		double h_us = 0.0;
		uint64_t h_cnt = 0u;
		rc = run_layer_split_handoff(ctx.n_tokens, ctx.pos, h_us, h_cnt, ctx.err);
		if (rc == 0)
			host_.add_slot_handoff_stats(ctx.slot_id, h_us, h_cnt);
	}
	if (rc == 0 && cfg.needs_ple_tokens() && !ctx.skip_ple)
		rc = sec->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + ctx.pos, ctx.pos,
		                              ctx.n_tokens);
	if (rc == 0 && ctx.vision)
		rc = topology_detail::vision_stage_chunk(
			sec, *ctx.vision, ctx.pos, ctx.n_tokens,
			/*inject=*/false, host_.resolved_split_layer(), cfg.n_layers);
	if (rc == 0)
		rc = sec->run_layer_range_slot(host_.resolved_split_layer(), cfg.n_layers,
		                               ctx.slot_id, ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.is_last_chunk && ctx.logits_out && ctx.compact_rows_out &&
	    ctx.used_compact_out)
		rc = topology_detail::call_lm_head(sec, ctx.n_tokens, true, ctx.compact_topk,
		                                   *ctx.logits_out, cfg.vocab_size,
		                                   *ctx.compact_rows_out, *ctx.used_compact_out);
	if (rc == 0)
		rc = sec->sync();
	return rc;
}

int LayerSplitTopologyRunner::run_decode_batch(const DecodeStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();

	if (solo_spec_.buffered && (ctx.n_items != 1u || ctx.any_scope || opts.dump_logits)) {
		const int rb_rc =
			discard_lookahead_or_abort_owner(ctx.slot_ids, ctx.n_items, ctx.err);
		if (rb_rc != 0)
			return rb_rc;
	}

	int rc = pri->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "decode backend bind_thread failed");
		return rc;
	}

	topology_detail::ScopedBackendScope p_scope(ctx.any_scope ? pri : nullptr, ctx.scope_plans,
	                                            ctx.scope_caps, ctx.n_items);
	topology_detail::ScopedBackendScope s_scope(ctx.any_scope ? sec : nullptr, ctx.scope_plans,
	                                            ctx.scope_caps, ctx.n_items);
	if (cfg.is_inkling2()) {
		std::vector<uint32_t> stat_slots(ctx.slot_ids, ctx.slot_ids + ctx.n_items);
		return run_inkling2_layer_split_step(
			ctx.items, 0u, 0u, ctx.n_items, ctx.tokens, true, false, ctx.items[0].pos,
			stat_slots, ctx.err, nullptr, ctx.compact_topk, ctx.used_compact_out,
			ctx.logits_out, ctx.compact_rows_out);
	}
	if (can_layer_split_microbatch(ctx.n_items, ctx.any_scope))
		return run_layer_split_decode_microbatch(ctx);
	if (ctx.n_items == 1u && opts.layer_split_pipeline && !ctx.any_scope && !opts.dump_logits &&
	    host_.ring() != nullptr && host_.shared_buf() != nullptr) {
		bool launched = false;
		rc = run_layer_split_decode_solo(ctx.slot_ids[0], ctx.items[0], ctx.tokens[0], ctx,
		                                 launched);
		if (ctx.solo_spec_launched_out)
			*ctx.solo_spec_launched_out = launched;
		return rc;
	}
	if (solo_spec_.buffered) {
		const int rb_rc =
			discard_lookahead_or_abort_owner(ctx.slot_ids, ctx.n_items, ctx.err);
		if (rb_rc != 0)
			return rb_rc;
	}

	rc = topology_internal::set_batched_ple(cfg, pri, ctx);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.tokens, ctx.n_items);
	if (rc == 0)
		rc = pri->run_layer_range_batched(0u, host_.resolved_split_layer(), ctx.items,
		                                  ctx.n_items);
	if (rc == 0) {
		double h_us = 0.0;
		uint64_t h_cnt = 0u;
		rc = run_layer_split_handoff(ctx.n_items, ctx.items[0].pos, h_us, h_cnt, ctx.err);
		if (rc == 0) {
			for (uint32_t i = 0u; i < ctx.n_items; i++)
				host_.add_slot_handoff_stats(ctx.slot_ids[i], h_us, h_cnt);
		}
	}
	if (rc == 0)
		rc = topology_internal::set_batched_ple(cfg, sec, ctx);
	if (rc == 0)
		rc = sec->run_layer_range_batched(host_.resolved_split_layer(), cfg.n_layers,
		                                  ctx.items, ctx.n_items);
	if (rc == 0 && ctx.logits_out && ctx.compact_rows_out && ctx.used_compact_out)
		rc = topology_detail::call_lm_head(
			sec, ctx.n_items, false, ctx.compact_topk, *ctx.logits_out,
			static_cast<size_t>(ctx.n_items) * cfg.vocab_size, *ctx.compact_rows_out,
			*ctx.used_compact_out);
	if (rc == 0)
		rc = sec->sync();
	return rc;
}

int LayerSplitTopologyRunner::run_embed_chunk(const EmbedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();

	int rc = pri->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "embedding backend bind_thread failed");
		return rc;
	}
	if (cfg.is_inkling2()) {
		return run_inkling2_layer_split_step(nullptr, kSlot, ctx.pos, ctx.n_tokens, ctx.ids,
		                                     false, true, ctx.pos, {kSlot}, ctx.err,
		                                     ctx.hidden_out);
	}
	auto embed_on = [&](ComputeBackend *be) -> int {
		if (ctx.token_type_ids != nullptr || cfg.is_bidirectional())
			return be->embed_tokens_with_types(ctx.ids, ctx.token_type_ids,
			                                   ctx.n_tokens);
		return be->embed_tokens(ctx.ids, ctx.n_tokens);
	};

	double h_us = 0.0;
	uint64_t h_cnt = 0u;
	if (cfg.needs_ple_tokens())
		rc = pri->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = embed_on(pri);
	if (rc == 0)
		rc = pri->run_layer_range_slot(0u, host_.resolved_split_layer(), kSlot, ctx.pos,
		                               ctx.n_tokens);
	if (rc == 0)
		rc = run_layer_split_handoff(ctx.n_tokens, ctx.pos, h_us, h_cnt, ctx.err);
	if (rc == 0 && cfg.needs_ple_tokens())
		rc = sec->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = sec->run_layer_range_slot(host_.resolved_split_layer(), cfg.n_layers, kSlot,
		                               ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.hidden_out) {
		rc = sec->bind_thread();
		if (rc == 0)
			rc = sec->extract_last_hidden(ctx.n_tokens, ctx.hidden_out);
	}
	if (rc == 0)
		rc = sec->sync();
	return rc;
}

int LayerSplitTopologyRunner::run_teacher_forced_step(const TeacherForcedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	const bool skip_ple = (ctx.scope_plan != nullptr && ctx.scope_plan->disable_lookup);

	int rc = pri->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "score_sequence backend bind_thread failed");
		return rc;
	}
	scope::ScopeStepCapture primary_cap;
	scope::ScopeStepCapture secondary_cap;
	const bool want_cap = (ctx.scope_plan != nullptr && ctx.capture_out != nullptr);
	topology_detail::ScopedBackendScope p_scope(ctx.scope_plan ? pri : nullptr, ctx.scope_plan,
	                                            want_cap ? &primary_cap : nullptr);
	topology_detail::ScopedBackendScope s_scope(ctx.scope_plan ? sec : nullptr, ctx.scope_plan,
	                                            want_cap ? &secondary_cap : nullptr);

	if (cfg.is_inkling2()) {
		const uint32_t out_rows = ctx.last_token_only ? 1u : ctx.n_tokens;
		std::vector<float> tmp_logits;
		std::vector<CompactLogitRow> tmp_compact;
		if (ctx.logits_out)
			tmp_logits.resize(static_cast<size_t>(out_rows) * cfg.vocab_size);
		rc = run_inkling2_layer_split_step(nullptr, kSlot, ctx.pos, ctx.n_tokens, ctx.ids,
		                                   ctx.logits_out != nullptr, ctx.last_token_only,
		                                   ctx.pos, {kSlot}, ctx.err, nullptr, 0u, nullptr,
		                                   &tmp_logits, &tmp_compact);
		if (rc == 0 && ctx.logits_out) {
			std::memcpy(ctx.logits_out, tmp_logits.data(),
			            static_cast<size_t>(out_rows) * cfg.vocab_size * sizeof(float));
		}
		if (rc == 0 && want_cap) {
			const auto &segs = host_.inkling2_segments();
			if (segs.empty()) {
				topology_detail::merge_split_step_captures(
					primary_cap, secondary_cap, 0u,
					host_.resolved_split_layer(), host_.resolved_split_layer(),
					topology_internal::scope_depth_count(cfg), cfg,
					*ctx.capture_out);
			} else {
				*ctx.capture_out = primary_cap;
				for (const auto &seg : segs) {
					if (seg.owner_gpu != 1u)
						continue;
					scope::ScopeStepCapture next;
					topology_detail::merge_split_step_captures(
						*ctx.capture_out, secondary_cap, 0u, 0u,
						seg.visit_start, seg.visit_end, cfg, next);
					*ctx.capture_out = std::move(next);
				}
			}
		}
		return rc;
	}

	double h_us = 0.0;
	uint64_t h_cnt = 0u;
	if (cfg.needs_ple_tokens() && !skip_ple)
		rc = pri->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.ids, ctx.n_tokens);
	if (rc == 0)
		rc = pri->run_layer_range_slot(0u, host_.resolved_split_layer(), kSlot, ctx.pos,
		                               ctx.n_tokens);
	if (rc == 0)
		rc = run_layer_split_handoff(ctx.n_tokens, ctx.pos, h_us, h_cnt, ctx.err);
	if (rc == 0 && cfg.needs_ple_tokens() && !skip_ple)
		rc = sec->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = sec->run_layer_range_slot(host_.resolved_split_layer(), cfg.n_layers, kSlot,
		                               ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.logits_out) {
		rc = sec->bind_thread();
		if (rc == 0)
			rc = sec->final_norm_and_lm_head(ctx.n_tokens, ctx.last_token_only,
			                                 ctx.logits_out);
	}
	if (rc == 0)
		rc = sec->sync();
	if (rc == 0 && want_cap) {
		if (sec) {
			topology_detail::merge_split_step_captures(
				primary_cap, secondary_cap, 0u, host_.resolved_split_layer(),
				host_.resolved_split_layer(), cfg.n_layers, cfg, *ctx.capture_out);
		} else {
			*ctx.capture_out = std::move(primary_cap);
		}
	}
	return rc;
}

} /* namespace cinder */
