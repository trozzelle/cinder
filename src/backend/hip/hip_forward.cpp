/*
 * Cinder: backend/hip/hip_forward.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/common/backend.h"
#include "core/model_config.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include "backend/common/backend_state_coordinator.h"

namespace cinder::hip_internal
{

uint32_t HipBackend::batched_n_tokens_for_guard(const HipSlotBatchSpec &spec)
{
	if (!spec.is_batched())
		return spec.n_tokens;
	if (spec.n_items == 0u)
		return 0u;
	uint32_t max_run = 1u;
	uint32_t cur_run = 1u;
	for (uint32_t i = 1u; i < spec.n_items; i++) {
		if (spec.batch_slots[i] == spec.batch_slots[i - 1u]) {
			cur_run++;
			if (cur_run > max_run)
				max_run = cur_run;
		} else {
			cur_run = 1u;
		}
	}
	return max_run;
}
int HipBackend::ensure_writable_spec_kv_blocks(const HipSlotBatchSpec &spec)
{
	if (!spec.is_batched())
		return state_coord_.ensure_writable_slot_blocks(spec.slot_id, spec.pos,
		                                                spec.n_tokens);
	std::vector<BatchItem> items(spec.n_items);
	for (uint32_t i = 0u; i < spec.n_items; i++) {
		items[i].slot_id = spec.batch_slots[i];
		items[i].pos = spec.batch_positions[i];
	}
	return state_coord_.ensure_writable_batch_blocks(items.data(), spec.n_items);
}
int HipBackend::run_layer_range_slot(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id,
                                     uint32_t pos, uint32_t n_tokens)
{
	tap_stage_rows_ = 0u;
	/* Transient multimodal inputs apply to this chunk only, whatever the exit path. */
	struct MmPendingGuard {
		HipBackend *self;
		~MmPendingGuard()
		{
			self->clear_pending_multimodal();
		}
	} mm_guard{this};
	if (pending_mrope_tokens_ != 0u && pending_mrope_tokens_ != n_tokens)
		return -EINVAL;
	if (pending_bidir_tokens_ != 0u && pending_bidir_tokens_ != n_tokens)
		return -EINVAL;
	for (const auto &ds : pending_deepstack_) {
		if (ds.second.n_tokens > n_tokens)
			return -EINVAL;
	}
	if (experts_only_ || slot_id >= max_slots_ || n_tokens == 0u)
		return -EINVAL;
	if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	const uint32_t max_hd = cfg_.uses_mla() ? cfg_.head_dim : cfg_.max_head_dim();
	const uint32_t max_dff = (max_d_ff_ > 0u) ? max_d_ff_ : cfg_.max_d_ff();
	if (static_cast<uint64_t>(n_tokens) * cfg_.d_model > std::numeric_limits<uint32_t>::max() ||
	    static_cast<uint64_t>(n_tokens) * max_dff > std::numeric_limits<uint32_t>::max() ||
	    static_cast<uint64_t>(n_tokens) * cfg_.n_heads * max_hd >
	            std::numeric_limits<uint32_t>::max())
		return -EINVAL;

	if (cfg_.is_bidirectional()) {
		if (layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end || states_.size() != layers_.size() ||
		    scratch_tokens_ < n_tokens || !hidden_buf_)
			return -EINVAL;
		if (layer_start == layer_end)
			return 0;
		if (pos != 0u)
			return -EINVAL;
		h_nextn_tokens_ = 0u;
		return run_bidir_layers_hip(layer_start, layer_end, n_tokens);
	}

	return run_layer_range_impl(layer_start, layer_end,
	                            HipSlotBatchSpec::single(slot_id, pos, n_tokens));
}
int HipBackend::run_layer_range_batched(uint32_t layer_start, uint32_t layer_end,
                                        const BatchItem *items, uint32_t n_items)
{
	return run_layer_range_batched_entry(layer_start, layer_end, items, n_items,
	                                     /*allow_verify_runs=*/false);
}
int HipBackend::run_layer_range_verify_batched(uint32_t layer_start, uint32_t layer_end,
                                               const BatchItem *items, uint32_t n_items)
{
	return run_layer_range_batched_entry(layer_start, layer_end, items, n_items,
	                                     /*allow_verify_runs=*/true);
}
int HipBackend::run_layer_range_batched_entry(uint32_t layer_start, uint32_t layer_end,
                                              const BatchItem *items, uint32_t n_items,
                                              bool allow_verify_runs)
{
	tap_stage_rows_ = 0u;
	clear_pending_multimodal();
	if (n_items == 0u)
		return 0;
	if (experts_only_ || max_slots_ == 0u || max_seq_len_ == 0u)
		return -EINVAL;
	bool has_repeated = false;
	int vrc = allow_verify_runs
	                  ? validate_verify_batch_items(items, n_items, max_slots_, max_seq_len_,
	                                                &has_repeated)
	                  : validate_batch_items(items, n_items, max_slots_, max_seq_len_, true);
	if (vrc != 0)
		return vrc;
	if (has_repeated && !model_supports_verify_batched(cfg_))
		return -ENOTSUP;

	std::vector<uint32_t> slot_ids(n_items);
	std::vector<uint32_t> positions(n_items);
	for (uint32_t i = 0u; i < n_items; i++) {
		slot_ids[i] = items[i].slot_id;
		positions[i] = items[i].pos;
	}
	return run_layer_range_impl(layer_start, layer_end,
	                            HipSlotBatchSpec::batched(slot_ids.data(), positions.data(),
	                                                      n_items, allow_verify_runs));
}
int HipBackend::run_layer_range_impl(uint32_t layer_start, uint32_t layer_end,
                                     const HipSlotBatchSpec &spec)
{
	tap_stage_rows_ = 0u;
	const bool batched = spec.is_batched();
	const uint32_t n_tokens = batched ? spec.n_items : spec.n_tokens;
	if (experts_only_ || layer_start < layer_start_ || layer_end > layer_end_ ||
	    layer_start > layer_end || n_tokens == 0u)
		return -EINVAL;
	if (states_.size() != layers_.size() || max_slots_ == 0u || max_seq_len_ == 0u)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || !hidden_buf_)
		return -EINVAL;
	if (has_gemma4_ple_ &&
	    !(batched ? scope_gemma4_ple_all_disabled(n_tokens, true)
	              : scope_disable_lookup_slot()) &&
	    gemma4_ple_tokens_ != n_tokens)
		return -EINVAL;
	if (layer_start == layer_end)
		return 0;

	const uint32_t swa_tokens = batched ? batched_n_tokens_for_guard(spec) : n_tokens;
	if (int swa_rc = validate_swa_ring_chunk(layer_start, layer_end, swa_tokens); swa_rc != 0)
		return swa_rc;

	const bool need_paged =
		state_coord_.has_paged_kv() && range_has_full_attn(layer_start, layer_end);
	if (need_paged) {
		int erc = ensure_writable_spec_kv_blocks(spec);
		if (erc != 0)
			return erc;
		if (!batched) {
			erc = sync_block_tables();
			if (erc != 0)
				return erc;
		}
	}

	const bool want_scope = scope_active_for_step(n_tokens, batched);
	if (want_scope)
		scope_prepare_step(n_tokens, batched);
	h_nextn_tokens_ = 0u;

	bool tap_capture = false;
	tap_stage_rows_ = 0u;
	if (!batched) {
		int trc = tap_begin(layer_start, layer_end, spec.slot_id, spec.pos, n_tokens,
		                    tap_capture);
		if (trc != 0)
			return trc;
	}

	const bool can_graph =
		!want_scope &&
		(batched ? (n_tokens == 1u && graph_decode_eligible(layer_start, layer_end, 1u,
	                                                            /*batched=*/true))
	                 : (!tap_capture && pending_mrope_tokens_ == 0u &&
	                    pending_bidir_tokens_ == 0u && pending_deepstack_.empty() &&
	                    graph_decode_eligible(layer_start, layer_end, n_tokens)));
	if (can_graph) {
		if (batched && need_paged) {
			int src = sync_block_tables();
			if (src != 0)
				return src;
		}
		const uint32_t g_slot = batched ? spec.batch_slots[0] : spec.slot_id;
		const uint32_t g_pos = batched ? spec.batch_positions[0] : spec.pos;
		return run_layers_graphed(layer_start, layer_end, g_slot, g_pos);
	}

	if (batched) {
		int rc = upload_batch_meta(spec.batch_slots, spec.batch_positions, n_tokens);
		if (rc != 0)
			return rc;
		if (need_paged) {
			rc = sync_block_tables();
			if (rc != 0)
				return rc;
		}
	}

	const int trc =
		run_layer_loop(layer_start, layer_end, batched ? 0u : spec.pos, n_tokens,
	                       batched ? 0u : spec.slot_id, nullptr, want_scope, tap_capture,
	                       spec.batch_slots, spec.batch_positions, batched);
	if (trc == 0 && tap_capture)
		tap_stage_rows_ = n_tokens;
	return trc;
}
int HipBackend::run_attention_sublayer_impl(const HipLayerWeights &lw, HipLayerState &st,
                                            uint32_t pos, uint32_t n_tokens, uint32_t slot_id,
                                            const uint32_t *batch_slots,
                                            const uint32_t *batch_positions, bool is_mtp,
                                            const GraphDecodeStep *ind, HipScopeLayerCtx *scope_ctx,
                                            bool pre_attn_norm_done, bool defer_post_residual) const
{
	int rc = 0;
	if (cfg_.parallel_attn_ffn && !par_norm_buf_)
		return -EINVAL;
	void *attn_in = cfg_.parallel_attn_ffn ? par_norm_buf_ : x_norm_buf_;
	if (lw.glm5_hc_attn.valid) {
		rc = run_glm5_hc_pre(lw.glm5_hc_attn, lw.attn_norm_w, n_tokens);
	} else if (lw.hc_attn.valid) {
		rc = run_mhc_pre_mix(hidden_buf_, 0u, lw.hc_attn, n_tokens, x_norm_buf_,
		                     mhc_inject_buf_);
		if (rc == 0 && tap_mixed_live_)
			rc = capture_mixed_taps(tap_run_layer_, n_tokens);
	} else if (!pre_attn_norm_done) {
		if (cfg_.use_layer_norm) {
			rc = launch_layernorm(hidden_buf_, lw.attn_norm_w, lw.attn_norm_b, attn_in,
			                      n_tokens, cfg_.d_model);
		} else {
			rc = launch_rmsnorm(hidden_buf_, 0u, lw.attn_norm_w, attn_in, n_tokens,
			                    cfg_.d_model, cfg_.rms_eps);
		}
		if (rc == 0 && cfg_.parallel_attn_ffn &&
		    (lw.is_mla || lw.has_dsa || lw.kind != LayerKind::FullAttention)) {
			rc = memcpy_async(x_norm_buf_, par_norm_buf_,
			                  static_cast<size_t>(n_tokens) * cfg_.d_model *
			                          sizeof(float),
			                  kHipMemcpyDeviceToDevice);
		}
	}
	if (rc != 0)
		return rc;
	if (scope_ctx && scope_ctx->want_reads && cfg_.has_mhc()) {
		rc = read_back_mhc_reads(lw, n_tokens, scope_ctx->batched, scope_ctx->reads);
		if (rc != 0)
			return rc;
	}
	/* Nemotron-H MlpOnly / MoeOnly: the norm above is the whole mixer stage; there is no residual to add */
	if (layer_kind_is_ffn_only(lw.kind))
		return 0;

	if (batch_slots) {
		if (lw.kind == LayerKind::KdaLinearAttention)
			rc = run_kda_attention(lw, st, n_tokens, 0u, /*batched=*/true);
		else if (lw.has_dsa)
			rc = run_dsa_attention_batched(lw, st, batch_slots, batch_positions,
			                               n_tokens);
		else if (lw.is_mla)
			rc = run_mla_attention_batched(lw, st, batch_positions, n_tokens);
		else if (lw.kind == LayerKind::FullAttention)
			rc = run_full_attention_batched(lw, st, batch_slots, batch_positions,
			                                n_tokens, attn_in);
		else if (lw.kind == LayerKind::Mamba2)
			rc = run_mamba2_layer(lw, st, n_tokens, 0u, /*batched=*/true);
		else if (lw.kind == LayerKind::ShortConv)
			rc = run_shortconv_layer(lw, st, n_tokens, 0u, /*batched=*/true);
		else
			rc = run_linear_attention_batched(lw, st, n_tokens);
	} else {
		if (lw.kind == LayerKind::KdaLinearAttention)
			rc = run_kda_attention(lw, st, n_tokens, slot_id, /*batched=*/false);
		else if (lw.has_dsa)
			rc = run_dsa_attention(lw, st, pos, n_tokens, slot_id, is_mtp);
		else if (lw.is_mla)
			rc = run_mla_attention(lw, st, pos, n_tokens, slot_id, is_mtp);
		else if (lw.kind == LayerKind::FullAttention)
			rc = run_full_attention(lw, st, pos, n_tokens, slot_id, is_mtp, ind,
			                        attn_in);
		else if (lw.kind == LayerKind::Mamba2)
			rc = run_mamba2_layer(lw, st, n_tokens, slot_id, /*batched=*/false);
		else if (lw.kind == LayerKind::ShortConv)
			rc = run_shortconv_layer(lw, st, n_tokens, slot_id,
			                         /*batched=*/false);
		else
			rc = run_linear_attention(lw, st, n_tokens, slot_id);
	}
	if (rc != 0)
		return rc;

	if (lw.attn_post_norm_w) {
		rc = launch_rmsnorm(proj_buf_, 0u, lw.attn_post_norm_w, proj_buf_, n_tokens,
		                    cfg_.d_model, cfg_.rms_eps);
		if (rc != 0)
			return rc;
	}

	if (lw.glm5_hc_attn.valid)
		return run_glm5_hc_post(proj_buf_, n_tokens);
	if (lw.hc_attn.valid)
		return run_mhc_post_combine(hidden_buf_, proj_buf_, mhc_inject_buf_, n_tokens);
	if (defer_post_residual)
		return 0;
	return launch_block_residual(hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
}
int HipBackend::run_full_layer_impl(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
                                    uint32_t n_tokens, uint32_t slot_id,
                                    const uint32_t *batch_slots, const uint32_t *batch_positions,
                                    bool is_mtp, const GraphDecodeStep *ind,
                                    HipScopeLayerCtx *scope_ctx, bool pre_attn_norm_done,
                                    void *next_norm_w) const
{
	if (lw.has_altup)
		return run_gemma3n_layer_impl(lw, st, pos, n_tokens, slot_id, batch_slots,
		                              batch_positions, ind);
	int rc = 0;
	if (lw.has_ple) {
		rc = run_ple_block_impl(lw, st, n_tokens, slot_id, batch_slots);
		if (rc != 0)
			return rc;
	}
	const bool fuse_pre_ffn = !cfg_.use_layer_norm && !cfg_.parallel_attn_ffn &&
	                          !lw.glm5_hc_attn.valid && !lw.hc_attn.valid &&
	                          !lw.glm5_hc_ffn.valid && !lw.hc_ffn.valid &&
	                          lw.ffn_norm_w != nullptr && fn_add_res_rmsnorm_ != nullptr &&
	                          !cfg_.has_residual_scale() && !cfg_.single_sublayer_blocks;
	rc = run_attention_sublayer_impl(lw, st, pos, n_tokens, slot_id, batch_slots,
	                                 batch_positions, is_mtp, ind, scope_ctx,
	                                 pre_attn_norm_done, fuse_pre_ffn);
	if (rc != 0)
		return rc;
	/* A single-sublayer mixer block (Nemotron-H Mamba-2 / attention) ends with its own residual */
	if (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind))
		return run_layer_epilogue(lw, n_tokens, batch_slots != nullptr);
	if (fuse_pre_ffn) {
		rc = launch_add_residual_rmsnorm(hidden_buf_, proj_buf_, lw.ffn_norm_w, x_norm_buf_,
		                                 n_tokens, cfg_.d_model, cfg_.rms_eps);
	} else if (!cfg_.parallel_attn_ffn && !layer_kind_is_ffn_only(lw.kind)) {
		/* an FFN-only block reads the attn_norm output the mixer stage already left in x_norm_buf_ */
		rc = run_pre_ffn_norm(lw, n_tokens);
	}
	if (rc != 0)
		return rc;
	void *ffn_in = cfg_.parallel_attn_ffn ? par_norm_buf_ : x_norm_buf_;

	bool post_ffn_done = false;
	if (cfg_.moe_parallel_dense && lw.is_moe) {
		if (!parallel_dense_buf_)
			return -EINVAL;
		rc = run_dense_swiglu_body(lw, n_tokens, parallel_dense_buf_);
		if (rc != 0)
			return rc;
		if (lw.ffn_post_norm_1_w) {
			rc = launch_rmsnorm(parallel_dense_buf_, 0u, lw.ffn_post_norm_1_w,
			                    parallel_dense_buf_, n_tokens, cfg_.d_model,
			                    cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
		rc = run_moe_router_logits_and_topk(lw, hidden_buf_, n_tokens, x_norm_buf_);
		if (rc != 0)
			return rc;
		if (scope_ctx && scope_ctx->want_routing && !is_mtp) {
			rc = read_back_moe_routing(n_tokens, scope_ctx->batched, scope_ctx->exp_ids,
			                           scope_ctx->exp_weights);
			if (rc != 0)
				return rc;
		}
		rc = launch_rmsnorm(hidden_buf_, 0u, lw.ffn_pre_norm_2_w, x_norm_buf_, n_tokens,
		                    cfg_.d_model, cfg_.rms_eps);
		if (rc != 0)
			return rc;
		rc = run_moe_local_experts(lw, n_tokens, proj_buf_);
		if (rc != 0)
			return rc;
		if (lw.ffn_post_norm_2_w) {
			rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_2_w, proj_buf_,
			                    n_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
		rc = launch_add_residual(proj_buf_, parallel_dense_buf_, n_tokens * cfg_.d_model);
		if (rc != 0)
			return rc;
		if (lw.ffn_post_norm_w) {
			rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n_tokens,
			                    cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
	} else if (lw.is_moe) {
		rc = run_moe_router_logits_and_topk(lw, ffn_in, n_tokens, proj_buf_);
		if (rc != 0)
			return rc;
		if (scope_ctx && scope_ctx->want_routing && !is_mtp) {
			rc = read_back_moe_routing(n_tokens, scope_ctx->batched, scope_ctx->exp_ids,
			                           scope_ctx->exp_weights);
			if (rc != 0)
				return rc;
		}
		rc = run_moe_local_experts(lw, n_tokens, proj_buf_, ffn_in);
		if (rc != 0)
			return rc;
		if (lw.has_shared_expert) {
			const bool can_fuse_shexp =
				!cfg_.use_layer_norm && !cfg_.parallel_attn_ffn &&
				!lw.glm5_hc_ffn.valid && !lw.hc_ffn.valid && !lw.ffn_post_norm_w &&
				!cfg_.has_residual_scale() &&
				(fn_shexp_gate_add_res_ != nullptr ||
			         (next_norm_w && fn_shexp_gate_add_res_rmsnorm_ != nullptr));
			rc = run_shared_expert_add(lw, n_tokens, proj_buf_, can_fuse_shexp,
			                           can_fuse_shexp ? next_norm_w : nullptr, ffn_in);
			if (rc != 0)
				return rc;
			post_ffn_done = can_fuse_shexp;
		}
		if (!post_ffn_done && lw.ffn_post_norm_w) {
			rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n_tokens,
			                    cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
	} else {
		rc = run_dense_swiglu_body(lw, n_tokens, proj_buf_, ffn_in);
		if (rc != 0)
			return rc;
		if (lw.ffn_post_norm_w) {
			rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n_tokens,
			                    cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
	}

	if (!post_ffn_done) {
		if (next_norm_w && !cfg_.use_layer_norm && !cfg_.parallel_attn_ffn &&
		    !lw.glm5_hc_ffn.valid && !lw.hc_ffn.valid && fn_add_res_rmsnorm_) {
			rc = launch_add_residual_rmsnorm(hidden_buf_, proj_buf_, next_norm_w,
			                                 x_norm_buf_, n_tokens, cfg_.d_model,
			                                 cfg_.rms_eps);
		} else {
			rc = run_post_ffn_residual(lw, n_tokens, proj_buf_);
		}
		if (rc != 0)
			return rc;
	}
	return run_layer_epilogue(lw, n_tokens, batch_slots != nullptr);
}
/* Gemma 4 PLE and layer_scalar, the tail of every layer. */
int HipBackend::run_layer_epilogue(const HipLayerWeights &lw, uint32_t n_tokens, bool batched) const
{
	int rc = 0;
	if (lw.has_gemma4_ple) {
		rc = run_gemma4_ple_layer(lw.layer_index - layer_start_, lw, n_tokens, batched);
		if (rc != 0)
			return rc;
	}
	if (lw.layer_output_scale != 1.0f) {
		const uint64_t total = static_cast<uint64_t>(n_tokens) * cfg_.residual_dim();
		rc = launch_vec_scale(hidden_buf_, total, lw.layer_output_scale);
		if (rc != 0)
			return rc;
	}
	return 0;
}
int HipBackend::run_full_layer(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
                               uint32_t n_tokens, uint32_t slot_id, bool is_mtp,
                               const GraphDecodeStep *ind) const
{
	return run_full_layer_impl(lw, st, pos, n_tokens, slot_id, nullptr, nullptr, is_mtp, ind,
	                           nullptr);
}
int HipBackend::run_instrumented_layer(uint32_t layer, const HipLayerWeights &lw, HipLayerState &st,
                                       uint32_t pos, uint32_t n_tokens, uint32_t slot_id,
                                       const uint32_t *batch_slots, const uint32_t *batch_positions,
                                       const GraphDecodeStep *ind, bool capture_scope, bool batched)
{
	if (!capture_scope) {
		return run_full_layer_impl(lw, st, pos, n_tokens, slot_id, batch_slots,
		                           batch_positions, false, ind, nullptr);
	}

	const bool want_writes = scope_wants_writes(n_tokens, batched);
	const bool want_lens = scope_wants_lens_for_layer(layer, n_tokens, batched);
	const bool want_route = lw.is_moe && scope_wants_routing(n_tokens, batched);
	std::vector<float> h_before;
	int rc = 0;
	if (want_writes) {
		rc = read_back_scope_hidden(n_tokens, batched, h_before);
		if (rc != 0)
			return rc;
	}
	HipScopeLayerCtx scope_ctx{};
	scope_ctx.want_reads = want_writes && layer_uses_mhc(lw);
	scope_ctx.want_routing = want_route;
	scope_ctx.batched = batched;
	scope_ctx.n_tokens = n_tokens;

	rc = run_full_layer_impl(lw, st, pos, n_tokens, slot_id, batch_slots, batch_positions,
	                         false, ind, &scope_ctx);
	if (rc != 0)
		return rc;
	/* DeepStack lands before steering and capture, so they observe the post-DeepStack residual. */
	if (!pending_deepstack_.empty()) {
		rc = apply_deepstack(layer, n_tokens);
		if (rc != 0)
			return rc;
	}
	rc = scope_apply_steering_positions(layer, pos, batch_positions, n_tokens, batched);
	if (rc != 0)
		return rc;
	if (scope_ctx.want_reads && !scope_ctx.reads.empty())
		scope_record_reads(layer, scope_ctx.reads.data(), n_tokens, batched);
	if (want_route && !scope_ctx.exp_ids.empty()) {
		scope_record_routing(layer, scope_ctx.exp_ids.data(), scope_ctx.exp_weights.data(),
		                     n_tokens, batched, /*has_all_rows=*/false);
	}
	if (want_writes || want_lens) {
		std::vector<float> h_after;
		rc = read_back_scope_hidden(n_tokens, batched, h_after);
		if (rc != 0)
			return rc;
		scope_record_writes_and_lens(layer, h_before, h_after, n_tokens, batched);
	}
	return 0;
}

} /* namespace cinder::hip_internal */
