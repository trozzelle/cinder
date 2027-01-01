/*
 * Cinder: runtime/scheduler/topology_single.cpp
 *
 * SingleTopologyRunner implementation (Single* and Speculative modes).
 */

#include "runtime/scheduler/internal/topology_internal.h"
#include "runtime/scheduler/scheduler_topology.h"

#include "backend/common/backend.h"
#include "base/log.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "core/scope_types.h"
#include "runtime/spec/spec_drafter.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>
#include <string>

namespace cinder
{

SingleTopologyRunner::SingleTopologyRunner(ExecMode mode, TopologyHost &host)
    : TopologyRunner(host), mode_(mode)
{
}

KvHolderSet SingleTopologyRunner::kv_holders() const
{
	return resolve_kv_holders(mode_, host_.options().draft_mode, host_.primary(),
	                          host_.secondary());
}

ComputeBackend *SingleTopologyRunner::head_backend_for_step(bool /*is_prefill*/) const
{
	return host_.primary();
}

Slot0EvalTarget SingleTopologyRunner::resolve_slot0_eval_target(bool /*use_decode_backend*/) const
{
	return Slot0EvalTarget{host_.primary(), nullptr, false};
}

bool SingleTopologyRunner::supports_prediction_verify() const
{
	return model_supports_verify_batched(host_.config()) && !host_.options().dump_logits &&
	       !host_.verify_batched_unsupported();
}

void SingleTopologyRunner::lora_targets(bool /*is_eval_utility*/, bool /*use_decode_backend*/,
                                        bool &include_primary, bool &include_secondary) const
{
	include_primary = true;
	include_secondary = false;
}

int SingleTopologyRunner::run_mtp_prefill_chunk(const PrefillStepContext &ctx)
{
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *draft = host_.draft_backend();
	macrdna_metal_buf_t *shared = host_.shared_buf();

	struct macrdna_metal_buf_info pf_info{};
	int rc = macrdna_metal_buf_get_info(shared, &pf_info);
	if (rc == 0 && !pf_info.cpu_ptr)
		rc = -EIO;
	const size_t elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t h_row_bytes = static_cast<size_t>(cfg.mtp_hidden_dim()) * elem_bytes;
	const bool prev_h = ctx.mtp_has_prev_h ? *ctx.mtp_has_prev_h : false;
	const size_t dst_off = prev_h ? h_row_bytes : 0u;
	if (rc == 0)
		rc = pri->export_mtp_hidden(shared, dst_off, ctx.n_tokens, opts.wire_f32);
	if (rc == 0)
		rc = pri->sync();
	if (rc == 0)
		rc = topology_detail::sync_shared_direction(
			shared, pri->kind(), draft->kind(), dst_off,
			static_cast<size_t>(ctx.n_tokens) * h_row_bytes);
	if (rc == 0) {
		const uint32_t mtp_n =
			prev_h ? ctx.n_tokens : (ctx.n_tokens > 1u ? (ctx.n_tokens - 1u) : 0u);
		if (mtp_n > 0u) {
			const uint32_t mtp_pos = prev_h ? (ctx.pos - 1u) : ctx.pos;
			const int32_t *mtp_toks = prev_h ? (ctx.prompt_ids + ctx.pos)
			                                 : (ctx.prompt_ids + ctx.pos + 1u);
			rc = draft->bind_thread();
			if (rc == 0)
				rc = draft->run_mtp_step(mtp_toks, mtp_pos, mtp_n, shared, 0u,
				                         opts.wire_f32, nullptr);
			if (rc == 0)
				rc = draft->sync();
		}
	}
	if (rc != 0)
		return rc;

	const size_t last_row_off = dst_off + static_cast<size_t>(ctx.n_tokens - 1u) * h_row_bytes;
	if (last_row_off > 0u) {
		if (pri->kind() == BackendKind::Metal && draft->kind() == BackendKind::Metal &&
		    !pf_info.is_zero_copy) {
			rc = macrdna_metal_buf_sync_to_r9700(shared, last_row_off, h_row_bytes);
		}
		if (rc == 0) {
			std::memmove(pf_info.cpu_ptr,
			             static_cast<const uint8_t *>(pf_info.cpu_ptr) + last_row_off,
			             h_row_bytes);
			rc = topology_detail::sync_shared_direction(shared, BackendKind::Cpu,
			                                            draft->kind(), 0u, h_row_bytes);
		}
	}
	if (rc == 0) {
		if (ctx.mtp_has_prev_h)
			*ctx.mtp_has_prev_h = true;
		if (ctx.cur_mtp_h_offset)
			*ctx.cur_mtp_h_offset = 0u;
	}
	return rc;
}

int SingleTopologyRunner::run_spec_ext_solo_prefill(const PrefillStepContext &ctx)
{
	if (ctx.cancelled_out)
		*ctx.cancelled_out = false;
	const ModelConfig &cfg = host_.config();
	const ModelConfig &draft_cfg = host_.draft_config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();
	const uint32_t chunk = std::max<uint32_t>(1u, opts.prefill_chunk);
	if (ctx.logits_out && ctx.logits_out->size() < cfg.vocab_size)
		ctx.logits_out->resize(cfg.vocab_size);

	int target_rc = 0;
	int draft_rc = 0;
	const auto &g_cancel = host_.global_cancel_flag();

	std::thread t_target([&]() {
		int rc = pri->bind_thread();
		if (rc != 0) {
			target_rc = rc;
			return;
		}
		uint32_t last_n = 0u;
		rc = topology_internal::prefill_chunks_slot0(
			pri, cfg, chunk, ctx.prompt_ids, ctx.pos, ctx.target_end, 0u, cfg.n_layers,
			last_n, ctx.req_cancel, g_cancel);
		if (rc != 0) {
			target_rc = rc;
			return;
		}
		if (ctx.is_last_chunk && ctx.logits_out)
			rc = pri->final_norm_and_lm_head(last_n, true, ctx.logits_out->data());
		if (rc == 0)
			rc = pri->sync();
		target_rc = rc;
	});

	std::thread t_draft([&]() {
		int rc = sec->bind_thread();
		if (rc != 0) {
			draft_rc = rc;
			return;
		}
		uint32_t last_n = 0u;
		rc = topology_internal::prefill_chunks_slot0(
			sec, draft_cfg, chunk, ctx.prompt_ids, ctx.pos, ctx.target_end, 0u,
			draft_cfg.n_layers, last_n, ctx.req_cancel, g_cancel);
		if (rc == 0)
			rc = sec->sync();
		draft_rc = rc;
	});

	t_target.join();
	t_draft.join();

	const bool req_canc = (ctx.req_cancel && ctx.req_cancel->load(std::memory_order_relaxed)) ||
	                      g_cancel.load(std::memory_order_acquire);
	if (req_canc || target_rc == -ECANCELED || draft_rc == -ECANCELED) {
		if (ctx.cancelled_out)
			*ctx.cancelled_out = true;
		return 0;
	}
	if (target_rc != 0 || draft_rc != 0) {
		int rc = (target_rc != 0) ? target_rc : draft_rc;
		topology_internal::set_err(ctx.err, "speculative parallel prefill failed (" +
		                                            std::to_string(rc) + ")");
		return rc;
	}
	return 0;
}

int SingleTopologyRunner::run_prefill_chunk(const PrefillStepContext &ctx)
{
	if (ctx.use_spec_ext_solo)
		return run_spec_ext_solo_prefill(ctx);

	const ModelConfig &cfg = host_.config();
	const ModelConfig &draft_cfg = host_.draft_config();
	ComputeBackend *pri = host_.primary();
	ComputeBackend *sec = host_.secondary();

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
		rc = pri->run_layer_range_slot(0u, cfg.n_layers, ctx.slot_id, ctx.pos,
		                               ctx.n_tokens);
	if (rc == 0 && ctx.is_last_chunk && ctx.logits_out && ctx.compact_rows_out &&
	    ctx.used_compact_out) {
		rc = topology_detail::call_lm_head(pri, ctx.n_tokens, true, ctx.compact_topk,
		                                   *ctx.logits_out, cfg.vocab_size,
		                                   *ctx.compact_rows_out, *ctx.used_compact_out);
	}

	if (mode_ == ExecMode::Speculative) {
		if (rc == 0 && ctx.speculative_eligible && ctx.slot_id == 0u && ctx.is_mtp) {
			rc = run_mtp_prefill_chunk(ctx);
		} else if (rc == 0 && ctx.speculative_eligible && ctx.slot_id == 0u &&
		           ctx.is_external && sec) {
			rc = pri->sync();
			if (rc == 0)
				rc = sec->bind_thread();
			if (rc == 0 && draft_cfg.needs_ple_tokens())
				rc = sec->set_ple_tokens_slot(0u, ctx.prompt_ids + ctx.pos, ctx.pos,
				                              ctx.n_tokens);
			if (rc == 0)
				rc = sec->embed_tokens(ctx.prompt_ids + ctx.pos, ctx.n_tokens);
			if (rc == 0)
				rc = sec->run_layer_range_slot(0u, draft_cfg.n_layers, 0u, ctx.pos,
				                               ctx.n_tokens);
			if (rc == 0)
				rc = sec->sync();
		} else if (rc == 0) {
			rc = pri->sync();
			if (rc == 0 && ctx.sidecar_taps && host_.spec_drafter()) {
				const int trc = host_.spec_drafter()->commit_prefill_taps(
					*pri, ctx.prompt_ids + ctx.pos, ctx.n_tokens);
				if (trc != 0) {
					CINDER_LOG_WARN("scheduler",
					                "sidecar tap commit failed "
					                "during prefill (%d); "
					                "decoding this request without "
					                "speculation",
					                trc);
					if (ctx.sidecar_taps_failed_out)
						*ctx.sidecar_taps_failed_out = true;
				}
			}
		}
	} else {
		if (rc == 0)
			rc = pri->sync();
	}
	return rc;
}

int SingleTopologyRunner::run_decode_batch(const DecodeStepContext &ctx)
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
	if (rc == 0)
		rc = pri->run_layer_range_batched(0u, cfg.n_layers, ctx.items, ctx.n_items);
	if (rc == 0 && ctx.logits_out && ctx.compact_rows_out && ctx.used_compact_out) {
		rc = topology_detail::call_lm_head(
			pri, ctx.n_items, false, ctx.compact_topk, *ctx.logits_out,
			static_cast<size_t>(ctx.n_items) * cfg.vocab_size, *ctx.compact_rows_out,
			*ctx.used_compact_out);
	}
	if (rc == 0)
		rc = pri->sync();
	return rc;
}

int SingleTopologyRunner::run_embed_chunk(const EmbedStepContext &ctx)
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
		rc = pri->run_layer_range_slot(0u, cfg.n_layers, kSlot, ctx.pos, ctx.n_tokens);
	if (rc == 0 && ctx.hidden_out) {
		rc = pri->bind_thread();
		if (rc == 0)
			rc = pri->extract_last_hidden(ctx.n_tokens, ctx.hidden_out);
	}
	if (rc == 0)
		rc = pri->sync();
	return rc;
}

int SingleTopologyRunner::run_teacher_forced_step(const TeacherForcedStepContext &ctx)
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
		rc = pri->run_layer_range_slot(0u, cfg.n_layers, kSlot, ctx.pos, ctx.n_tokens);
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
