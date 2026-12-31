/*
 * Cinder: backend/metal/metal_forward.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "core/model_config.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include "backend/common/backend_state_coordinator.h"
#include "core/engine_options.h"

namespace cinder::metal_internal
{

int MetalBackend::run_layer_range_slot(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id,
                                       uint32_t pos, uint32_t n_tokens)
{
	/* Transient multimodal inputs only apply to this chunk (cleared on every exit). */
	struct PendingGuard {
		MetalBackend *self;
		~PendingGuard()
		{
			self->clear_pending_multimodal();
		}
	} pending_guard{this};
	if (pending_mrope_tokens_ != 0u && pending_mrope_tokens_ != n_tokens)
		return -EINVAL;
	if (pending_bidir_tokens_ != 0u && pending_bidir_tokens_ != n_tokens)
		return -EINVAL;
	if (experts_only_ || slot_id >= max_slots_)
		return -EINVAL;
	if (n_tokens == 0u || pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * cfg_.d_model > std::numeric_limits<uint32_t>::max() ||
	    static_cast<uint64_t>(n_tokens) * cfg_.max_d_ff() >
	            std::numeric_limits<uint32_t>::max() ||
	    static_cast<uint64_t>(n_tokens) * cfg_.n_heads * cfg_.max_head_dim() >
	            std::numeric_limits<uint32_t>::max())
		return -EINVAL;

	if (cfg_.is_bidirectional()) {
		if (pos != 0u)
			return -EINVAL;
		return run_bidir_layers_metal(layer_start, layer_end, n_tokens);
	}

	return run_layer_range_impl(layer_start, layer_end,
	                            SlotBatchSpec::single(slot_id, pos, n_tokens));
}

int MetalBackend::run_layer_range_batched(uint32_t layer_start, uint32_t layer_end,
                                          const BatchItem *items, uint32_t n_items)
{
	clear_pending_multimodal();
	if (n_items == 0u)
		return 0;
	if (cfg_.is_bidirectional())
		return -ENOTSUP;
	if (experts_only_ || max_slots_ == 0u || max_seq_len_ == 0u)
		return -EINVAL;
	int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_,
	                               /*require_unique_slots=*/true);
	if (vrc != 0)
		return vrc;

	uint32_t slot_ids[kMaxBatchSlots]{};
	uint32_t positions[kMaxBatchSlots]{};
	unpack_batch_items(items, n_items, slot_ids, positions);

	return run_layer_range_impl(layer_start, layer_end,
	                            SlotBatchSpec::batched(slot_ids, positions, n_items));
}

int MetalBackend::run_layer_range_verify_batched(uint32_t layer_start, uint32_t layer_end,
                                                 const BatchItem *items, uint32_t n_items)
{
	clear_pending_multimodal();
	if (n_items == 0u)
		return 0;
	if (cfg_.is_bidirectional())
		return -ENOTSUP;
	if (experts_only_ || max_slots_ == 0u || max_seq_len_ == 0u)
		return -EINVAL;
	bool has_repeated = false;
	int vrc = validate_verify_batch_items(items, n_items, max_slots(), max_seq_len_,
	                                      &has_repeated);
	if (vrc != 0)
		return vrc;
	if (has_repeated && !model_supports_verify_batched(cfg_))
		return -ENOTSUP;
	if (scratch_tokens_ < n_items || hidden_buf_ == nil)
		return -EINVAL;

	std::vector<uint32_t> slot_ids(n_items);
	std::vector<uint32_t> positions(n_items);
	unpack_batch_items(items, n_items, slot_ids.data(), positions.data());

	return run_layer_range_impl(
		layer_start, layer_end,
		SlotBatchSpec::batched(slot_ids.data(), positions.data(), n_items));
}

int MetalBackend::run_layer_range_impl(uint32_t layer_start, uint32_t layer_end,
                                       const SlotBatchSpec &spec)
{
	if (layer_start < layer_start_ || layer_end > layer_end_ || layer_start > layer_end ||
	    spec.n_tokens == 0u)
		return -EINVAL;
	if (states_.size() != layers_.size())
		return -EINVAL;
	if (scratch_tokens_ < spec.n_tokens || hidden_buf_ == nil)
		return -EINVAL;
	if (layer_start == layer_end)
		return 0;
	if (has_gemma4_ple_ && !scope_ple_all_disabled(spec) &&
	    gemma4_ple_cur_tokens_ != spec.n_tokens)
		return -EINVAL;

	if (int swa_rc = validate_swa_ring_chunk(layer_start, layer_end,
	                                         batched_n_tokens_for_guard(spec));
	    swa_rc != 0)
		return swa_rc;

	if (state_coord_.has_paged_kv() && range_has_full_attn(layer_start, layer_end)) {
		int erc = ensure_writable_spec_kv_blocks(spec);
		if (erc != 0)
			return erc;
		int brc = sync_block_tables();
		if (brc != 0)
			return brc;
	}

	/* DeepSeek MLA: K / V decompression scratch for a multi-token matrix-core call (grown between calls) */
	int mrc = ensure_mla_kvb(spec);
	if (mrc != 0)
		return mrc;

	const bool batched = spec.is_batched();
	const bool want_capture = scope_active_for_step(spec.n_tokens, batched);
	bool tap_capture = false;
	if (int trc = tap_begin(layer_start, layer_end, spec, tap_capture); trc != 0)
		return trc;
	PackedSteerMap packed_steer;
	if (!want_capture) {
		int rc = prepare_steer_staging(layer_start, layer_end, spec, packed_steer);
		if (rc != 0)
			return rc;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			const bool skip_g4_ple = scope_ple_all_disabled(spec);
			for (uint32_t l = layer_start; l < layer_end; l++) {
				const size_t idx = l - layer_start_;
				if (layers_[idx].moe_cached) {
					/* The host picks and streams experts between router and experts. */
					encode_full_layer_impl(enc, layers_[idx], states_[idx],
					                       static_cast<uint32_t>(idx), spec,
					                       skip_g4_ple, l, tap_capture,
					                       MoeStage::Pre);
					[enc endEncoding];
					commit_cb(cb);
					rc = run_moe_cached_experts(layers_[idx], l, spec.n_tokens,
					                            proj_buf_);
					if (rc != 0)
						return rc;
					cb = [queue_ commandBuffer];
					enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					encode_full_layer_impl(enc, layers_[idx], states_[idx],
					                       static_cast<uint32_t>(idx), spec,
					                       skip_g4_ple, l, tap_capture,
					                       MoeStage::Post);
				} else {
					encode_full_layer_impl(enc, layers_[idx], states_[idx],
					                       static_cast<uint32_t>(idx), spec,
					                       skip_g4_ple, l, tap_capture);
				}
				encode_deepstack_for_layer(enc, l, spec.n_tokens);
				if (!packed_steer.empty())
					encode_scope_steering(enc, l, spec, packed_steer);
				if (tap_capture && !cfg_.has_mhc())
					encode_capture_taps(enc, l, spec.n_tokens);
			}

			[enc endEncoding];
			commit_cb(cb);
		}

		if (tap_capture)
			tap_stage_rows_ = spec.n_tokens;
		h_nextn_tokens_ = 0u;
		return 0;
	}

	int rc = sync();
	if (rc != 0)
		return rc;
	rc = prepare_steer_staging(layer_start, layer_end, spec, packed_steer);
	if (rc != 0)
		return rc;
	scope_prepare_step(spec.n_tokens, batched);
	const bool want_writes = scope_wants_writes(spec.n_tokens, batched);
	const bool want_routing = scope_wants_routing(spec.n_tokens, batched);
	const size_t h_elems = static_cast<size_t>(spec.n_tokens) * cfg_.residual_dim();
	std::vector<float> h_before;

	for (uint32_t l = layer_start; l < layer_end; l++) {
		const size_t idx = l - layer_start_;
		const auto &lw = layers_[idx];
		auto &st = states_[idx];

		if (want_writes) {
			const float *h_cur = static_cast<const float *>([hidden_buf_ contents]);
			h_before.assign(h_cur, h_cur + h_elems);
		}

		if (want_writes && lw.hc_attn.valid) {
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;
				if (lw.has_ple)
					encode_ple_block_impl(enc, lw, st, spec);
				encode_attention_sublayer_impl(enc, lw, st, spec, l, tap_capture);
				[enc endEncoding];
				rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
			}
			scope_capture_mhc_reads(l, spec.n_tokens, batched);

			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;
				encode_ffn_sublayer_impl(enc, lw, static_cast<uint32_t>(idx), spec,
				                         scope_ple_all_disabled(spec));
				encode_deepstack_for_layer(enc, l, spec.n_tokens);
				if (!packed_steer.empty())
					encode_scope_steering(enc, l, spec, packed_steer);
				[enc endEncoding];
				rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
			}
		} else if (want_writes && lw.glm5_hc_attn.valid) {
			if (lw.has_ple && !scope_ple_all_disabled(spec)) {
				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc =
						(cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					encode_ple_block_impl(enc, lw, st, spec);
					[enc endEncoding];
					rc = commit_and_wait(cb);
					if (rc != 0)
						return rc;
				}
			}
			scope_capture_glm5_reads(l, lw.glm5_hc_attn,
			                         static_cast<const float *>([hidden_buf_ contents]),
			                         spec.n_tokens, batched);
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;
				encode_attention_sublayer_impl(enc, lw, st, spec, l, tap_capture);
				encode_ffn_sublayer_impl(enc, lw, static_cast<uint32_t>(idx), spec,
				                         scope_ple_all_disabled(spec));
				encode_deepstack_for_layer(enc, l, spec.n_tokens);
				if (!packed_steer.empty())
					encode_scope_steering(enc, l, spec, packed_steer);
				[enc endEncoding];
				rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
			}
		} else {
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;
				if (lw.moe_cached) {
					encode_full_layer_impl(enc, lw, st,
					                       static_cast<uint32_t>(idx), spec,
					                       scope_ple_all_disabled(spec), l,
					                       tap_capture, MoeStage::Pre);
					[enc endEncoding];
					rc = commit_and_wait(cb);
					if (rc != 0)
						return rc;
					rc = run_moe_cached_experts(lw, l, spec.n_tokens,
					                            proj_buf_);
					if (rc != 0)
						return rc;
					cb = [queue_ commandBuffer];
					enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					encode_full_layer_impl(enc, lw, st,
					                       static_cast<uint32_t>(idx), spec,
					                       scope_ple_all_disabled(spec), l,
					                       tap_capture, MoeStage::Post);
				} else {
					encode_full_layer_impl(
						enc, lw, st, static_cast<uint32_t>(idx), spec,
						scope_ple_all_disabled(spec), l, tap_capture);
				}
				encode_deepstack_for_layer(enc, l, spec.n_tokens);
				if (!packed_steer.empty())
					encode_scope_steering(enc, l, spec, packed_steer);
				if (tap_capture && !cfg_.has_mhc())
					encode_capture_taps(enc, l, spec.n_tokens);
				[enc endEncoding];
				rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
			}
		}

		if (want_routing && lw.is_moe) {
			const auto *eids =
				static_cast<const int32_t *>([moe_exp_ids_buf_ contents]);
			const auto *ewts =
				static_cast<const float *>([moe_exp_weights_buf_ contents]);
			scope_record_routing(l, eids, ewts, spec.n_tokens, batched);
		}
		scope_record_writes_and_lens(l, h_before,
		                             static_cast<const float *>([hidden_buf_ contents]),
		                             spec.n_tokens, batched);
	}

	if (tap_capture)
		tap_stage_rows_ = spec.n_tokens;
	h_nextn_tokens_ = 0u;
	return 0;
}

void MetalBackend::encode_attention_sublayer_impl(id<MTLComputeCommandEncoder> enc,
                                                  const MetalLayerWeights &lw, MetalLayerState &st,
                                                  const SlotBatchSpec &spec, uint32_t global_layer,
                                                  bool tap_capture) const
{
	const uint32_t n_tokens = spec.n_tokens;
	id<MTLBuffer> norm_dst = cfg_.parallel_attn_ffn ? par_norm_buf_ : x_norm_buf_;
	if (lw.hc_attn.valid) {
		encode_mhc_pre_mix(enc, hidden_buf_, 0u, lw.hc_attn, n_tokens, x_norm_buf_,
		                   mhc_inject_buf_);
		if (tap_capture && global_layer > 0u)
			encode_capture_mhc_taps(enc, global_layer, n_tokens);
	} else if (lw.glm5_hc_attn.valid) {
		encode_glm5_mhc_pre(enc, lw.glm5_hc_attn, lw.attn_norm_w, n_tokens);
	} else if (cfg_.use_layer_norm) {
		encode_layernorm(enc, hidden_buf_, lw.attn_norm_w, lw.attn_norm_b, norm_dst,
		                 n_tokens, cfg_.d_model);
	} else {
		encode_rmsnorm(enc, hidden_buf_, 0u, lw.attn_norm_w, norm_dst, n_tokens,
		               cfg_.d_model, cfg_.rms_eps);
	}

	/* Nemotron-H MlpOnly / MoeOnly: the single pre-norm above is the whole attention-side work. */
	if (layer_kind_is_ffn_only(lw.kind))
		return;

	const bool is_standard_full = !lw.kda.present && !lw.dsa.present && !lw.mla.present &&
	                              lw.kind == LayerKind::FullAttention;
	if (cfg_.parallel_attn_ffn && !is_standard_full)
		encode_copy_f32(enc, par_norm_buf_, x_norm_buf_, n_tokens * cfg_.d_model);

	if (lw.kda.present)
		encode_kda_attention_impl(enc, lw, st, spec);
	else if (lw.dsa.present)
		encode_dsa_attention_impl(enc, lw, st, spec);
	else if (lw.mla.present)
		encode_mla_attention_impl(enc, lw, st, spec);
	else if (lw.kind == LayerKind::FullAttention)
		encode_full_attention_impl(enc, lw, st, spec, norm_dst);
	else if (lw.kind == LayerKind::Mamba2)
		encode_mamba2_impl(enc, lw, st, spec);
	else if (lw.kind == LayerKind::ShortConv)
		encode_shortconv_impl(enc, lw, st, spec);
	else
		encode_linear_attention_impl(enc, lw, st, spec);

	if (lw.hc_attn.valid)
		encode_mhc_post_combine(enc, hidden_buf_, proj_buf_, mhc_inject_buf_, n_tokens);
	else if (lw.glm5_hc_attn.valid)
		encode_glm5_mhc_post(enc, proj_buf_, n_tokens);
	else {
		if (lw.attn_post_norm_w != nil)
			encode_rmsnorm(enc, proj_buf_, 0u, lw.attn_post_norm_w, proj_buf_, n_tokens,
			               cfg_.d_model, cfg_.rms_eps);
		encode_block_residual(enc, hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
	}
}

void MetalBackend::encode_full_layer(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
                                     MetalLayerState &st, uint32_t pos, uint32_t n_tokens,
                                     uint32_t slot_id) const
{
	encode_full_layer_impl(enc, lw, st, 0u, SlotBatchSpec::single(slot_id, pos, n_tokens),
	                       true);
}

void MetalBackend::encode_ffn_sublayer_impl(id<MTLComputeCommandEncoder> enc,
                                            const MetalLayerWeights &lw, uint32_t local_idx,
                                            const SlotBatchSpec &spec, bool skip_gemma4_ple,
                                            MoeStage stage) const
{
	const uint32_t n_tokens = spec.n_tokens;
	const bool run_pre = stage != MoeStage::Post;
	const bool run_experts = stage == MoeStage::Full;
	const bool run_post = stage != MoeStage::Pre;
	if (!layer_runs_ffn(lw)) {
		/* Nemotron-H mixer block: no FFN sublayer (its residual was added by the mixer). */
	} else if (cfg_.moe_parallel_dense && lw.is_moe) {
		if (run_pre) {
			if (cfg_.moe_router_rms_scale) {
				encode_moe_route(enc, lw, n_tokens);
				encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_pre_norm_2_w,
				               x_norm_buf_, n_tokens, cfg_.d_model, cfg_.rms_eps);
			} else {
				encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_pre_norm_2_w,
				               x_norm_buf_, n_tokens, cfg_.d_model, cfg_.rms_eps);
				encode_moe_route(enc, lw, n_tokens);
			}
		}
		if (run_experts)
			encode_moe_local_experts(enc, lw, n_tokens, proj_buf_);
		if (run_post) {
			encode_rmsnorm(enc, proj_buf_, 0u, lw.ffn_post_norm_2_w, proj_buf_,
			               n_tokens, cfg_.d_model, cfg_.rms_eps);

			encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_, n_tokens,
			               cfg_.d_model, cfg_.rms_eps);
			encode_dense_swiglu_body(enc, lw, n_tokens, ffn_parallel_buf_);
			encode_rmsnorm(enc, ffn_parallel_buf_, 0u, lw.ffn_post_norm_1_w,
			               ffn_parallel_buf_, n_tokens, cfg_.d_model, cfg_.rms_eps);
			encode_add_residual(enc, proj_buf_, ffn_parallel_buf_,
			                    n_tokens * cfg_.d_model);
			encode_post_ffn_residual(enc, lw, n_tokens, proj_buf_);
		}
	} else {
		if (run_pre) {
			if (lw.is_moe && cfg_.moe_router_rms_scale) {
				encode_moe_route(enc, lw, n_tokens);
				encode_pre_ffn_norm(enc, lw, n_tokens);
			} else {
				encode_pre_ffn_norm(enc, lw, n_tokens);
				if (lw.is_moe && cfg_.parallel_attn_ffn)
					encode_copy_f32(enc, par_norm_buf_, x_norm_buf_,
					                n_tokens * cfg_.d_model);
				if (lw.is_moe)
					encode_moe_route(enc, lw, n_tokens);
			}
		}
		if (lw.is_moe) {
			if (run_experts)
				encode_moe_local_experts(enc, lw, n_tokens, proj_buf_);
			if (run_post && lw.has_shared_expert)
				encode_shared_expert_add(enc, lw, n_tokens, proj_buf_);
		} else {
			encode_dense_swiglu_body(enc, lw, n_tokens, proj_buf_,
			                         cfg_.parallel_attn_ffn ? par_norm_buf_
			                                                : x_norm_buf_);
		}
		if (run_post)
			encode_post_ffn_residual(enc, lw, n_tokens, proj_buf_);
	}

	if (!run_post)
		return;
	if (lw.has_gemma4_ple && !skip_gemma4_ple)
		encode_gemma4_ple_layer(enc, local_idx, lw, spec);
	if (lw.layer_output_scale != 1.0f)
		encode_vec_scale(enc, hidden_buf_, n_tokens * cfg_.residual_dim(),
		                 lw.layer_output_scale);
}

void MetalBackend::encode_full_layer_impl(id<MTLComputeCommandEncoder> enc,
                                          const MetalLayerWeights &lw, MetalLayerState &st,
                                          uint32_t local_idx, const SlotBatchSpec &spec,
                                          bool skip_gemma4_ple, uint32_t global_layer,
                                          bool tap_capture, MoeStage stage) const
{
	if (lw.has_altup) {
		encode_gemma3n_layer(enc, lw, st, local_idx, spec, skip_gemma4_ple);
		return;
	}
	if (stage != MoeStage::Post) {
		if (lw.has_ple)
			encode_ple_block_impl(enc, lw, st, spec);
		encode_attention_sublayer_impl(enc, lw, st, spec, global_layer, tap_capture);
	}
	encode_ffn_sublayer_impl(enc, lw, local_idx, spec, skip_gemma4_ple, stage);
}

} /* namespace cinder::metal_internal */
