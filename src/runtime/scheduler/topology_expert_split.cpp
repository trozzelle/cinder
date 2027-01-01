/*
 * Cinder: runtime/scheduler/topology_expert_split.cpp
 *
 * ExpertSplitTopologyRunner implementation.
 */

#include "runtime/scheduler/internal/topology_internal.h"
#include "runtime/scheduler/scheduler_topology.h"

#include "backend/common/backend.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "core/scope_types.h"

#include <macrdna/metal.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cinder
{

ExpertSplitTopologyRunner::ExpertSplitTopologyRunner(TopologyHost &host) : TopologyRunner(host) {}

ExpertSplitTopologyRunner::~ExpertSplitTopologyRunner()
{
	stop_expert_worker();
}

KvHolderSet ExpertSplitTopologyRunner::kv_holders() const
{
	return resolve_kv_holders(ExecMode::ExpertSplit, host_.options().draft_mode,
	                          host_.primary(), host_.secondary());
}

ComputeBackend *ExpertSplitTopologyRunner::head_backend_for_step(bool /*is_prefill*/) const
{
	return host_.primary();
}

Slot0EvalTarget
ExpertSplitTopologyRunner::resolve_slot0_eval_target(bool /*use_decode_backend*/) const
{
	return Slot0EvalTarget{host_.primary(), nullptr, false};
}

void ExpertSplitTopologyRunner::lora_targets(bool /*is_eval_utility*/, bool /*use_decode_backend*/,
                                             bool &include_primary, bool &include_secondary) const
{
	include_primary = true;
	include_secondary = true;
}

void ExpertSplitTopologyRunner::ensure_expert_worker()
{
	if (ew_started_ || !host_.secondary())
		return;
	ew_stop_ = false;
	ew_req_gen_ = 0u;
	ew_done_gen_ = 0u;
	ew_thread_ = std::thread([this]() {
		ComputeBackend *bound_sec = nullptr;
		int brc = 0;
		uint64_t seen = 0u;
		for (;;) {
			uint32_t l = 0u;
			uint32_t n = 0u;
			{
				std::unique_lock<std::mutex> lk(ew_mu_);
				ew_cv_req_.wait(lk,
				                [&]() { return ew_stop_ || ew_req_gen_ != seen; });
				if (ew_stop_)
					return;
				seen = ew_req_gen_;
				l = ew_layer_;
				n = ew_n_tokens_;
			}
			ComputeBackend *sec = host_.secondary();
			int jrc = 0;
			if (!sec) {
				jrc = -EINVAL;
			} else {
				if (sec != bound_sec) {
					brc = sec->bind_thread();
					bound_sec = (brc == 0) ? sec : nullptr;
				}
				jrc = brc;
			}
			if (jrc == 0) {
				jrc = sec->run_moe_experts_from_shared(
					l, n, host_.shared_buf(), host_.expert_in_offset(),
					host_.expert_route_offset(), host_.expert_out_offset(),
					host_.options().wire_f32);
			}
			if (jrc == 0)
				jrc = sec->sync();
			{
				std::lock_guard<std::mutex> lk(ew_mu_);
				ew_rc_ = jrc;
				ew_done_gen_ = seen;
			}
			ew_cv_done_.notify_one();
		}
	});
	ew_started_ = true;
}

void ExpertSplitTopologyRunner::stop_expert_worker()
{
	if (!ew_started_)
		return;
	{
		std::lock_guard<std::mutex> lk(ew_mu_);
		ew_stop_ = true;
	}
	ew_cv_req_.notify_all();
	if (ew_thread_.joinable())
		ew_thread_.join();
	ew_started_ = false;
}

void ExpertSplitTopologyRunner::shutdown_workers_and_rings()
{
	stop_expert_worker();
}

int ExpertSplitTopologyRunner::run_expert_split_layers(const BatchItem *items, uint32_t slot_id,
                                                       uint32_t pos, uint32_t n_tokens,
                                                       const std::vector<uint32_t> &stat_slots,
                                                       std::string *err)
{
	ensure_expert_worker();
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	macrdna_metal_buf_t *shared = host_.shared_buf();
	const size_t elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t io_bytes = static_cast<size_t>(n_tokens) * cfg.d_model * elem_bytes;
	const BackendKind pk = pri->kind();
	const BackendKind sk = sec->kind();

	const uint32_t n_iters =
		cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	for (uint32_t l = 0u; l < n_iters; l++) {
		uint32_t remote_active = 0u;
		int lrc =
			items ? pri->run_layer_split_moe_begin_batched(
					l, items, n_tokens, 0u, host_.resolved_hip_experts(),
					shared, host_.expert_in_offset(),
					host_.expert_route_offset(), opts.wire_f32, &remote_active)
			      : pri->run_layer_split_moe_begin_slot(
					l, slot_id, pos, n_tokens, 0u, host_.resolved_hip_experts(),
					shared, host_.expert_in_offset(),
					host_.expert_route_offset(), opts.wire_f32, &remote_active);
		if (lrc != 0) {
			topology_internal::set_err(err,
			                           items ? "batched expert-split decode begin failed"
			                                 : "batched expert-split prefill begin failed");
			return lrc;
		}
		if (remote_active > 0u) {
			lrc = pri->sync();
			if (lrc == 0)
				lrc = topology_detail::sync_shared_direction(
					shared, pk, sk, host_.expert_in_offset(), io_bytes);
			if (lrc != 0)
				return lrc;
			macrdna_metal_barrier_publish();

			const auto th0 = topology_internal::SteadyClock::now();
			uint64_t my_gen = 0u;
			{
				std::lock_guard<std::mutex> lk(ew_mu_);
				ew_layer_ = l;
				ew_n_tokens_ = n_tokens;
				ew_rc_ = 0;
				my_gen = ++ew_req_gen_;
			}
			ew_cv_req_.notify_one();

			int local_rc = pri->run_layer_split_moe_local(l, n_tokens);
			int remote_rc = 0;
			{
				std::unique_lock<std::mutex> lk(ew_mu_);
				ew_cv_done_.wait(lk, [&]() { return ew_done_gen_ == my_gen; });
				remote_rc = ew_rc_;
			}
			const auto th1 = topology_internal::SteadyClock::now();
			const double h_us = topology_internal::elapsed_us(th0, th1);
			for (uint32_t sid : stat_slots) {
				host_.add_slot_handoff_stats(sid, h_us, 1u);
				host_.add_slot_expert_split_stats(sid, /*active=*/true);
			}

			if (local_rc != 0)
				return local_rc;
			if (remote_rc != 0)
				return remote_rc;
			lrc = topology_detail::sync_shared_direction(
				shared, sk, pk, host_.expert_out_offset(), io_bytes);
			if (lrc != 0)
				return lrc;
		} else {
			lrc = pri->run_layer_split_moe_local(l, n_tokens);
			for (uint32_t sid : stat_slots)
				host_.add_slot_expert_split_stats(sid, /*active=*/false);
			if (lrc != 0)
				return lrc;
		}
		lrc = pri->run_layer_split_moe_finish(l, n_tokens, shared,
		                                      host_.expert_out_offset(), remote_active > 0u,
		                                      opts.wire_f32);
		if (lrc != 0)
			return lrc;
	}
	return 0;
}

int ExpertSplitTopologyRunner::run_prefill_chunk(const PrefillStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	int rc = pri->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "prefill primary bind_thread failed");
		return rc;
	}
	topology_detail::ScopedBackendScope p_scope(pri, ctx.scope_plan, ctx.scope_cap);
	if (cfg.needs_ple_tokens() && !ctx.skip_ple)
		rc = pri->set_ple_tokens_slot(ctx.slot_id, ctx.prompt_ids + ctx.pos, ctx.pos,
		                              ctx.n_tokens);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.prompt_ids + ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.vision)
		rc = topology_detail::vision_stage_chunk(pri, *ctx.vision, ctx.pos, ctx.n_tokens,
		                                         /*inject=*/true);
	if (rc == 0)
		rc = run_expert_split_layers(nullptr, ctx.slot_id, ctx.pos, ctx.n_tokens,
		                             {ctx.slot_id}, ctx.err);
	if (rc == 0 && ctx.is_last_chunk && ctx.logits_out && ctx.compact_rows_out &&
	    ctx.used_compact_out)
		rc = topology_detail::call_lm_head(pri, ctx.n_tokens, true, ctx.compact_topk,
		                                   *ctx.logits_out, cfg.vocab_size,
		                                   *ctx.compact_rows_out, *ctx.used_compact_out);
	if (rc == 0)
		rc = pri->sync();
	return rc;
}

int ExpertSplitTopologyRunner::run_decode_batch(const DecodeStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	int rc = pri->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "decode backend bind_thread failed");
		return rc;
	}
	topology_detail::ScopedBackendScope p_scope(ctx.any_scope ? pri : nullptr, ctx.scope_plans,
	                                            ctx.scope_caps, ctx.n_items);
	rc = topology_internal::set_batched_ple(cfg, pri, ctx);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.tokens, ctx.n_items);
	if (rc == 0) {
		std::vector<uint32_t> stat_slots(ctx.slot_ids, ctx.slot_ids + ctx.n_items);
		rc = run_expert_split_layers(ctx.items, 0u, 0u, ctx.n_items, stat_slots, ctx.err);
	}
	if (rc == 0 && ctx.logits_out && ctx.compact_rows_out && ctx.used_compact_out)
		rc = topology_detail::call_lm_head(
			pri, ctx.n_items, false, ctx.compact_topk, *ctx.logits_out,
			static_cast<size_t>(ctx.n_items) * cfg.vocab_size, *ctx.compact_rows_out,
			*ctx.used_compact_out);
	if (rc == 0)
		rc = pri->sync();
	return rc;
}

int ExpertSplitTopologyRunner::run_embed_chunk(const EmbedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	int rc = pri->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "embedding backend bind_thread failed");
		return rc;
	}
	if (cfg.needs_ple_tokens())
		rc = pri->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0) {
		if (ctx.token_type_ids != nullptr || cfg.is_bidirectional())
			rc = pri->embed_tokens_with_types(ctx.ids, ctx.token_type_ids,
			                                  ctx.n_tokens);
		else
			rc = pri->embed_tokens(ctx.ids, ctx.n_tokens);
	}
	if (rc == 0)
		rc = run_expert_split_layers(nullptr, kSlot, ctx.pos, ctx.n_tokens, {kSlot},
		                             ctx.err);
	if (rc == 0 && ctx.hidden_out) {
		rc = pri->bind_thread();
		if (rc == 0)
			rc = pri->extract_last_hidden(ctx.n_tokens, ctx.hidden_out);
	}
	if (rc == 0)
		rc = pri->sync();
	return rc;
}

int ExpertSplitTopologyRunner::run_teacher_forced_step(const TeacherForcedStepContext &ctx)
{
	constexpr uint32_t kSlot = 0u;
	const ModelConfig &cfg = host_.config();
	ComputeBackend *pri = host_.primary();
	const bool skip_ple = (ctx.scope_plan != nullptr && ctx.scope_plan->disable_lookup);
	int rc = pri->bind_thread();
	if (rc != 0) {
		topology_internal::set_err(ctx.err, "score_sequence backend bind_thread failed");
		return rc;
	}
	scope::ScopeStepCapture primary_cap;
	const bool want_cap = (ctx.scope_plan != nullptr && ctx.capture_out != nullptr);
	topology_detail::ScopedBackendScope p_scope(ctx.scope_plan ? pri : nullptr, ctx.scope_plan,
	                                            want_cap ? &primary_cap : nullptr);
	if (cfg.needs_ple_tokens() && !skip_ple)
		rc = pri->set_ple_tokens_slot(kSlot, ctx.ids, ctx.pos, ctx.n_tokens);
	if (rc == 0)
		rc = pri->embed_tokens(ctx.ids, ctx.n_tokens);
	if (rc == 0)
		rc = run_expert_split_layers(nullptr, kSlot, ctx.pos, ctx.n_tokens, {kSlot},
		                             ctx.err);
	if (rc == 0 && ctx.logits_out) {
		rc = pri->bind_thread();
		if (rc == 0)
			rc = pri->final_norm_and_lm_head(ctx.n_tokens, ctx.last_token_only,
			                                 ctx.logits_out);
	}
	if (rc == 0)
		rc = pri->sync();
	if (rc == 0 && want_cap)
		*ctx.capture_out = std::move(primary_cap);
	return rc;
}

} /* namespace cinder */
