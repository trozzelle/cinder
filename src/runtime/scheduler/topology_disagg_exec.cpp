/*
 * Cinder: runtime/scheduler/topology_disagg_exec.cpp
 *
 * DisaggTopologyRunner job launch, ring drain/import, and synchronous step
 * entry points (PrefillDecode / PrefillAccel).
 */

#include "runtime/scheduler/internal/topology_internal.h"
#include "runtime/scheduler/scheduler_topology.h"

#include "backend/common/backend.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "core/scope_types.h"

#include <macrdna/metal.h>
#include <macrdna/metal_ring.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{

int DisaggTopologyRunner::launch_disagg_prefill(const DisaggJobLaunchSpec &spec, std::string *err)
{
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();

	auto &job = *pd_job_;
	job.reset_for_launch();
	job.slot_id = spec.slot_id;
	job.k_layers = spec.k_layers;
	job.start_pos = spec.start_pos;
	job.target_end = spec.target_end;
	job.chunk = spec.chunk;
	job.is_last_segment = spec.is_last_segment;
	job.is_accel = spec.is_accel;
	const uint32_t suffix_len = spec.target_end - spec.start_pos;
	job.single_chunk_pipe = (!spec.is_accel && suffix_len <= spec.chunk);
	job.isolate_prefix = spec.isolate_prefix;
	job.scope_plan = spec.scope_plan;
	job.want_scope_cap = spec.want_scope_cap;
	job.skip_ple = spec.skip_ple;
	job.compact_topk = spec.compact_topk;
	job.ring_dir = (pri->kind() == BackendKind::Metal) ? MACRDNA_METAL_DIR_METAL_TO_R9700
	                                                   : MACRDNA_METAL_DIR_R9700_TO_METAL;
	job.prompt_ids = spec.prompt_ids;
	job.key_ids = spec.key_ids;
	job.vision = spec.vision;
	job.resolved_loras = spec.resolved_loras;

	auto append_kv_layer_packets = [&](uint32_t l, uint32_t pos0, uint32_t ntoks) -> int {
		const size_t per_tok = pri->layer_state_bytes(l, 1u);
		const uint32_t toks_per_slot =
			(per_tok > 0u) ? std::max<uint32_t>(1u, static_cast<uint32_t>(
									spec.slot_stride / per_tok))
				       : ntoks;
		uint32_t cur = pos0;
		const uint32_t end = pos0 + ntoks;
		while (cur < end) {
			const uint32_t sn = std::min(toks_per_slot, end - cur);
			const size_t b = pri->layer_state_bytes(l, sn);
			if (b > spec.slot_stride) {
				topology_internal::set_err(
					err, "disagg layer state exceeds ring slot_stride");
				return -EINVAL;
			}
			job.packets.push_back(topology_internal::PdTransferPacket{
				topology_internal::PdPacketKind::LayerState, l, cur, sn, b, false});
			job.total_state_bytes += b;
			cur += sn;
		}
		return 0;
	};

	if (job.single_chunk_pipe) {
		job.layer_pkt_range.resize(spec.k_layers);
		for (uint32_t l = 0u; l < spec.k_layers; l++) {
			const size_t begin = job.packets.size();
			if (topology_internal::layer_kind_is_recurrent_topo(cfg.layer_kind(l))) {
				const size_t b = pri->layer_state_bytes(l, spec.target_end);
				if (b > spec.slot_stride) {
					topology_internal::set_err(
						err, "linear layer state exceeds ring slot_stride");
					return -EINVAL;
				}
				job.packets.push_back(topology_internal::PdTransferPacket{
					topology_internal::PdPacketKind::LayerState, l, 0u,
					spec.target_end, b, false});
				job.total_state_bytes += b;
			} else {
				int arc = append_kv_layer_packets(l, spec.start_pos, suffix_len);
				if (arc != 0)
					return arc;
			}
			job.layer_pkt_range[l] = {begin, job.packets.size()};
		}
	} else {
		const size_t h_elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t h_tok_bytes = static_cast<size_t>(cfg.residual_dim()) * h_elem_bytes;
		uint32_t cp = spec.start_pos;
		while (cp < spec.target_end) {
			const uint32_t cn = topology_detail::align_chunk_for_bidir_spans(
				spec.vision_raw, cp, std::min(spec.chunk, spec.target_end - cp),
				spec.target_end, spec.chunk);
			const bool is_last_c = (cp + cn == spec.target_end);
			const size_t pkt_begin = job.packets.size();
			for (uint32_t l = 0u; l < spec.k_layers; l++) {
				if (topology_internal::layer_kind_is_recurrent_topo(
					    cfg.layer_kind(l))) {
					if (!is_last_c)
						continue;
					const size_t b = pri->layer_state_bytes(l, spec.target_end);
					if (b > spec.slot_stride) {
						topology_internal::set_err(
							err,
							"linear layer state exceeds ring "
							"slot_stride");
						return -EINVAL;
					}
					job.packets.push_back(topology_internal::PdTransferPacket{
						topology_internal::PdPacketKind::LayerState, l, 0u,
						spec.target_end, b, false});
					job.total_state_bytes += b;
				} else {
					int arc = append_kv_layer_packets(l, cp, cn);
					if (arc != 0)
						return arc;
				}
			}
			if (spec.is_accel) {
				const size_t hb = static_cast<size_t>(cn) * h_tok_bytes;
				if (hb > spec.slot_stride) {
					topology_internal::set_err(
						err,
						"prefill-accel boundary hidden chunk exceeds "
						"ring slot_stride");
					return -EINVAL;
				}
				job.packets.push_back(topology_internal::PdTransferPacket{
					topology_internal::PdPacketKind::BoundaryHidden,
					spec.k_layers, cp, cn, hb, is_last_c});
				job.total_state_bytes += hb;
			}
			job.chunk_plans.push_back(topology_internal::PdChunkPlan{
				cp, cn, pkt_begin, job.packets.size(), is_last_c});
			cp += cn;
		}
	}

	job.prod_intervals.reserve(job.packets.size());
	job.cons_intervals.reserve(job.packets.size());
	if (host_.ring())
		(void)macrdna_metal_ring_reset(host_.ring());

	ensure_pd_worker();
	host_.invalidate_primary_lora_cache();
	job.active = true;
	{
		std::lock_guard<std::mutex> lk(pd_mu_);
		pd_req_gen_++;
	}
	pd_cv_req_.notify_one();
	return 0;
}

DisaggDrainResult DisaggTopologyRunner::drain_disagg_prefill(bool has_decoding_slots)
{
	DisaggDrainResult res{};
	auto &job = *pd_job_;
	if (!job.active)
		return res;

	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *sec = host_.secondary();
	macrdna_metal_buf_t *shared = host_.shared_buf();
	macrdna_metal_ring_t *ring = host_.ring();
	const auto &g_cancel = host_.global_cancel_flag();

	auto cancelled_now = [&]() -> bool {
		return job.cancel.load(std::memory_order_acquire) ||
		       host_.slot_req_cancelled(job.slot_id) ||
		       g_cancel.load(std::memory_order_acquire);
	};

	auto abort_and_cleanup = [&](int fail_rc, const std::string &fail_msg,
	                             bool cancelled) -> DisaggDrainResult {
		job.cancel.store(true, std::memory_order_release);
		while (!job.worker_done.load(std::memory_order_acquire)) {
			struct macrdna_metal_ring_slot rslot = {};
			if (macrdna_metal_ring_acquire_read(ring, 0ULL, &rslot) == 0) {
				(void)macrdna_metal_ring_release_read(ring, rslot.slot_index);
				continue;
			}
			std::unique_lock<std::mutex> lk(pd_mu_);
			pd_cv_done_.wait_for(lk, std::chrono::milliseconds(2), [&]() {
				return job.worker_done.load(std::memory_order_acquire);
			});
		}
		if (sec->bind_thread() == 0)
			(void)sec->sync();
		if (ring)
			(void)macrdna_metal_ring_reset(ring);
		res.slot_id = job.slot_id;
		job.active = false;
		if (cancelled) {
			res.status = DisaggDrainResult::Status::AbortedCancelled;
		} else {
			res.status = DisaggDrainResult::Status::AbortedError;
			res.error_rc = fail_rc;
			res.error_msg = fail_msg;
		}
		return res;
	};

	if (job.worker_done.load(std::memory_order_acquire) && job.worker_rc != 0 &&
	    job.worker_rc != -ECANCELED) {
		return abort_and_cleanup(job.worker_rc,
		                         "disagg primary prefill failed (" +
		                                 std::to_string(job.worker_rc) + ")",
		                         false);
	}
	if (cancelled_now())
		return abort_and_cleanup(0, "", /*cancelled=*/true);
	int brc = sec->bind_thread();
	if (brc != 0)
		return abort_and_cleanup(brc, "disagg secondary bind_thread failed", false);

	const uint32_t V = cfg.vocab_size;
	uint64_t wait_ns = has_decoding_slots ? 0ULL : 5'000'000ULL;
	uint32_t hidden_chunks_this_tick = 0u;

	while (job.drained_packets < job.packets.size()) {
		if (job.worker_done.load(std::memory_order_acquire) && job.worker_rc != 0 &&
		    job.worker_rc != -ECANCELED) {
			return abort_and_cleanup(job.worker_rc,
			                         "disagg primary prefill failed (" +
			                                 std::to_string(job.worker_rc) + ")",
			                         false);
		}
		if (cancelled_now())
			return abort_and_cleanup(0, "", /*cancelled=*/true);
		struct macrdna_metal_ring_slot rslot{};
		int arc = macrdna_metal_ring_acquire_read(ring, wait_ns, &rslot);
		if (arc == -ETIMEDOUT || arc == -EAGAIN)
			break;
		if (arc != 0)
			return abort_and_cleanup(arc,
			                         "disagg ring_acquire_read failed (" +
			                                 std::to_string(arc) + ")",
			                         false);

		wait_ns = 0ULL;
		const size_t j = static_cast<size_t>(rslot.tag);
		if (j >= job.packets.size()) {
			(void)macrdna_metal_ring_release_read(ring, rslot.slot_index);
			return abort_and_cleanup(-EIO, "disagg invalid ring packet tag", false);
		}
		const auto &pkt = job.packets[j];
		const auto tx0 = topology_internal::SteadyClock::now();
		int irc = 0;
		if (pkt.kind == topology_internal::PdPacketKind::LayerState) {
			irc = sec->import_layer_state_slot(job.slot_id, pkt.layer, pkt.pos_start,
			                                   pkt.n_tokens, shared, rslot.byte_offset);
			if (irc == 0)
				irc = sec->sync();
			const auto tx1 = topology_internal::SteadyClock::now();
			job.cons_intervals.emplace_back(tx0, tx1);
			int rel_rc = macrdna_metal_ring_release_read(ring, rslot.slot_index);
			if (irc == 0 && rel_rc != 0)
				irc = rel_rc;
		} else {
			irc = sec->read_hidden_from_shared(shared, rslot.byte_offset, pkt.n_tokens,
			                                   opts.wire_f32);
			if (irc == 0)
				irc = sec->sync();
			const auto tx1 = topology_internal::SteadyClock::now();
			job.cons_intervals.emplace_back(tx0, tx1);
			int rel_rc = macrdna_metal_ring_release_read(ring, rslot.slot_index);
			if (irc == 0 && rel_rc != 0)
				irc = rel_rc;
			if (irc == 0) {
				scope::ScopeStepCapture *sec_cap =
					(job.want_scope_cap && job.is_last_segment &&
				         pkt.is_last_chunk)
						? &job.secondary_scope_cap
						: nullptr;
				topology_detail::ScopedBackendScope s_scope(sec, job.scope_plan,
				                                            sec_cap);
				if (cfg.needs_ple_tokens() && !job.skip_ple)
					irc = sec->set_ple_tokens_slot(
						job.slot_id, job.prompt_ids.data() + pkt.pos_start,
						pkt.pos_start, pkt.n_tokens);
				if (irc == 0 && job.vision)
					irc = topology_detail::vision_stage_chunk(
						sec, *job.vision, pkt.pos_start, pkt.n_tokens,
						/*inject=*/false, job.k_layers, cfg.n_layers);
				if (irc == 0)
					irc = host_.apply_backend_loras(sec, job.resolved_loras);
				if (irc == 0)
					irc = sec->run_layer_range_slot(job.k_layers, cfg.n_layers,
					                                job.slot_id, pkt.pos_start,
					                                pkt.n_tokens);
				if (irc == 0 && pkt.is_last_chunk && job.is_last_segment) {
					irc = topology_detail::call_lm_head(
						sec, pkt.n_tokens, true, job.compact_topk,
						job.logits, V, job.compact_rows, job.used_compact);
				}
				if (irc == 0)
					irc = sec->sync();
			}
			hidden_chunks_this_tick++;
		}
		if (irc != 0)
			return abort_and_cleanup(irc,
			                         "disagg consumer import/tail failed (" +
			                                 std::to_string(irc) + ")",
			                         false);
		job.drained_packets++;
		if (has_decoding_slots && hidden_chunks_this_tick >= 1u)
			break;
	}

	if (!job.worker_done.load(std::memory_order_acquire))
		return res;

	if (job.worker_rc != 0 && job.worker_rc != -ECANCELED)
		return abort_and_cleanup(job.worker_rc,
		                         "disagg primary prefill failed (" +
		                                 std::to_string(job.worker_rc) + ")",
		                         false);
	if (job.worker_rc == -ECANCELED || cancelled_now())
		return abort_and_cleanup(0, "", /*cancelled=*/true);
	if (job.drained_packets < job.packets.size())
		return res;

	std::vector<topology_internal::TimeInterval> all_intervals = std::move(job.prod_intervals);
	all_intervals.insert(all_intervals.end(), job.cons_intervals.begin(),
	                     job.cons_intervals.end());

	res.status = DisaggDrainResult::Status::Completed;
	res.slot_id = job.slot_id;
	res.start_pos = job.start_pos;
	res.target_end = job.target_end;
	res.k_layers = job.k_layers;
	res.is_last_segment = job.is_last_segment;
	res.is_accel = job.is_accel;
	res.used_compact = job.used_compact;
	res.skip_ple = job.skip_ple;
	res.want_scope_cap = job.want_scope_cap;
	res.wall_xfer_us = topology_internal::merged_intervals_us(std::move(all_intervals));
	res.total_state_bytes = job.total_state_bytes;
	res.xfer_hops = job.xfer_hops;
	res.scope_plan = job.scope_plan;
	res.primary_scope_cap = std::move(job.primary_scope_cap);
	res.secondary_scope_cap = std::move(job.secondary_scope_cap);
	res.logits = std::move(job.logits);
	res.compact_rows = std::move(job.compact_rows);
	job.active = false;
	return res;
}

int DisaggTopologyRunner::run_prefill_chunk(const PrefillStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	ComputeBackend *sec = host_.secondary();
	int rc = sec->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "disagg prefill secondary bind_thread failed");
		return rc;
	}
	topology_detail::ScopedBackendScope s_scope(sec, ctx.scope_plan, ctx.scope_cap);
	if (cfg.needs_ple_tokens() && !ctx.skip_ple)
		rc = sec->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + ctx.pos, ctx.pos,
		                              ctx.n_tokens);
	if (rc == 0)
		rc = sec->embed_tokens(ctx.prompt_ids + ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.vision)
		rc = topology_detail::vision_stage_chunk(sec, *ctx.vision, ctx.pos, ctx.n_tokens,
		                                         /*inject=*/true);
	if (rc == 0)
		rc = sec->run_layer_range_slot(0u, cfg.n_layers, ctx.slot_id, ctx.pos,
		                               ctx.n_tokens);
	if (rc == 0 && ctx.is_last_chunk && ctx.logits_out && ctx.compact_rows_out &&
	    ctx.used_compact_out)
		rc = topology_detail::call_lm_head(sec, ctx.n_tokens, true, ctx.compact_topk,
		                                   *ctx.logits_out, cfg.vocab_size,
		                                   *ctx.compact_rows_out, *ctx.used_compact_out);
	if (rc == 0)
		rc = sec->sync();
	return rc;
}

int DisaggTopologyRunner::run_decode_batch(const DecodeStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	ComputeBackend *sec = host_.secondary();
	int rc = sec->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "decode backend bind_thread failed");
		return rc;
	}
	topology_detail::ScopedBackendScope s_scope(ctx.any_scope ? sec : nullptr, ctx.scope_plans,
	                                            ctx.scope_caps, ctx.n_items);
	rc = topology_internal::set_batched_ple(cfg, sec, ctx);
	if (rc == 0)
		rc = sec->embed_tokens(ctx.tokens, ctx.n_items);
	if (rc == 0)
		rc = sec->run_layer_range_batched(0u, cfg.n_layers, ctx.items, ctx.n_items);
	if (rc == 0 && ctx.logits_out && ctx.compact_rows_out && ctx.used_compact_out)
		rc = topology_detail::call_lm_head(
			sec, ctx.n_items, false, ctx.compact_topk, *ctx.logits_out,
			static_cast<size_t>(ctx.n_items) * cfg.vocab_size, *ctx.compact_rows_out,
			*ctx.used_compact_out);
	if (rc == 0)
		rc = sec->sync();
	return rc;
}

int DisaggTopologyRunner::run_embed_chunk(const EmbedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *util_be =
		(mode_ == ExecMode::PrefillAccel) ? host_.secondary() : host_.primary();
	int rc = util_be->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "embedding backend bind_thread failed");
		return rc;
	}
	if (cfg.needs_ple_tokens())
		rc = util_be->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0) {
		if (ctx.token_type_ids != nullptr || cfg.is_bidirectional())
			rc = util_be->embed_tokens_with_types(ctx.ids, ctx.token_type_ids,
			                                      ctx.n_tokens);
		else
			rc = util_be->embed_tokens(ctx.ids, ctx.n_tokens);
	}
	if (rc == 0)
		rc = util_be->run_layer_range_slot(0u, cfg.n_layers, kSlot, ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.hidden_out) {
		rc = util_be->bind_thread();
		if (rc == 0)
			rc = util_be->extract_last_hidden(ctx.n_tokens, ctx.hidden_out);
	}
	if (rc == 0)
		rc = util_be->sync();
	return rc;
}

int DisaggTopologyRunner::run_teacher_forced_step(const TeacherForcedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *util_be = resolve_slot0_eval_target(ctx.use_decode_backend).util_be;
	const bool skip_ple = (ctx.scope_plan != nullptr && ctx.scope_plan->disable_lookup);
	int rc = util_be->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "score_sequence backend bind_thread failed");
		return rc;
	}
	scope::ScopeStepCapture primary_cap;
	const bool want_cap = (ctx.scope_plan != nullptr && ctx.capture_out != nullptr);
	topology_detail::ScopedBackendScope p_scope(ctx.scope_plan ? util_be : nullptr,
	                                            ctx.scope_plan,
	                                            want_cap ? &primary_cap : nullptr);
	if (cfg.needs_ple_tokens() && !skip_ple)
		rc = util_be->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = util_be->embed_tokens(ctx.ids, ctx.n_tokens);
	if (rc == 0)
		rc = util_be->run_layer_range_slot(0u, cfg.n_layers, kSlot, ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.logits_out) {
		rc = util_be->bind_thread();
		if (rc == 0)
			rc = util_be->final_norm_and_lm_head(ctx.n_tokens, ctx.last_token_only,
			                                     ctx.logits_out);
	}
	if (rc == 0)
		rc = util_be->sync();
	if (rc == 0 && want_cap)
		*ctx.capture_out = std::move(primary_cap);
	return rc;
}

} /* namespace cinder */
