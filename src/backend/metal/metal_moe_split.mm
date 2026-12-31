/*
 * Cinder: backend/metal/metal_moe_split.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "shared/metal_params.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include "backend/common/backend_state_coordinator.h"
#include "core/engine_options.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

int MetalBackend::run_layer_split_moe_begin_slot(uint32_t layer, uint32_t slot_id, uint32_t pos,
                                                 uint32_t n_tokens, uint32_t remote_exp_start,
                                                 uint32_t remote_exp_end,
                                                 macrdna_metal_buf_t *shared, size_t in_offset,
                                                 size_t route_offset, bool wire_f32,
                                                 uint32_t *out_remote_active)
{
	if (out_remote_active)
		*out_remote_active = 0u;
	if ((pending_mrope_tokens_ != 0u && pending_mrope_tokens_ != n_tokens) ||
	    (pending_bidir_tokens_ != 0u && pending_bidir_tokens_ != n_tokens)) {
		clear_pending_multimodal();
		return -EINVAL;
	}
	if (slot_id >= max_slots_ || pos > max_seq_len_ || n_tokens > max_seq_len_ - pos) {
		clear_pending_multimodal();
		return -EINVAL;
	}
	const int rc = run_layer_split_moe_begin_impl(
		layer, SlotBatchSpec::single(slot_id, pos, n_tokens), remote_exp_start,
		remote_exp_end, shared, in_offset, route_offset, wire_f32, out_remote_active);
	if (rc != 0)
		clear_pending_multimodal();
	return rc;
}

int MetalBackend::run_layer_split_moe_begin_batched(uint32_t layer, const BatchItem *items,
                                                    uint32_t n_items, uint32_t remote_exp_start,
                                                    uint32_t remote_exp_end,
                                                    macrdna_metal_buf_t *shared, size_t in_offset,
                                                    size_t route_offset, bool wire_f32,
                                                    uint32_t *out_remote_active)
{
	if (out_remote_active)
		*out_remote_active = 0u;
	clear_pending_multimodal();
	if (n_items == 0u)
		return 0;
	if (experts_only_ || max_slots_ == 0u || max_seq_len_ == 0u)
		return -EINVAL;
	int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_,
	                               /*require_unique_slots=*/true);
	if (vrc != 0)
		return vrc;
	uint32_t slot_ids[kMaxBatchSlots]{};
	uint32_t positions[kMaxBatchSlots]{};
	unpack_batch_items(items, n_items, slot_ids, positions);
	return run_layer_split_moe_begin_impl(
		layer, SlotBatchSpec::batched(slot_ids, positions, n_items), remote_exp_start,
		remote_exp_end, shared, in_offset, route_offset, wire_f32, out_remote_active);
}

int MetalBackend::run_layer_split_moe_begin_impl(uint32_t layer, const SlotBatchSpec &spec,
                                                 uint32_t remote_exp_start, uint32_t remote_exp_end,
                                                 macrdna_metal_buf_t *shared, size_t in_offset,
                                                 size_t route_offset, bool wire_f32,
                                                 uint32_t *out_remote_active)
{
	const uint32_t n_tokens = spec.n_tokens;
	if (experts_only_ || !shared || !out_remote_active || n_tokens == 0u)
		return -EINVAL;
	if (layer < layer_start_ || layer >= layer_end_)
		return -EINVAL;
	if (states_.size() != layers_.size() || scratch_tokens_ < n_tokens || hidden_buf_ == nil)
		return -EINVAL;
	if (has_gemma4_ple_ && !scope_ple_all_disabled(spec) && gemma4_ple_cur_tokens_ != n_tokens)
		return -EINVAL;

	struct macrdna_metal_buf_info info;
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.mtl_buffer || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;

	const size_t x_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
	const size_t x_bytes = x_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	const size_t top_k = cfg_.n_experts_used;
	const size_t route_bytes =
		sizeof(MoeRouteHeader) +
		static_cast<size_t>(n_tokens) * top_k * (sizeof(int32_t) + sizeof(float));
	if (in_offset > info.size || x_bytes > info.size - in_offset)
		return -EINVAL;
	if (route_offset > info.size || route_bytes > info.size - route_offset)
		return -EINVAL;
	if (wire_f32 && (in_offset & 3u) != 0u)
		return -EINVAL;
	if (!wire_f32 && (in_offset & 1u) != 0u)
		return -EINVAL;

	const size_t idx = layer - layer_start_;
	const auto &lw = layers_[idx];
	auto &st = states_[idx];

	*out_remote_active = 0u;

	if (int swa_rc =
	            validate_swa_ring_chunk(layer, layer + 1u, batched_n_tokens_for_guard(spec));
	    swa_rc != 0)
		return swa_rc;

	if (state_coord_.has_paged_kv()) {
		int erc = ensure_writable_spec_kv_blocks(spec);
		if (erc != 0)
			return erc;
		if (layer_kind_has_kv(lw.kind)) {
			int brc = sync_block_tables();
			if (brc != 0)
				return brc;
		}
	}

	rc = ensure_mla_kvb(spec);
	if (rc != 0)
		return rc;

	const bool batched = spec.is_batched();
	const bool want_scope = scope_active_for_step(n_tokens, batched);
	const bool want_writes = want_scope && scope_wants_writes(n_tokens, batched);
	split_batched_ = batched;
	split_pre_hidden_.clear();
	split_pos_ = batched ? 0u : spec.pos;
	if (batched) {
		split_batch_items_.resize(n_tokens);
		for (uint32_t i = 0u; i < n_tokens; i++)
			split_batch_items_[i] =
				BatchItem{spec.batch_slot_ids[i], spec.batch_positions[i]};
	} else {
		split_batch_items_.clear();
	}
	if (want_scope) {
		rc = sync();
		if (rc != 0)
			return rc;
		scope_prepare_step(n_tokens, batched);
		if (want_writes) {
			const float *h_cur = static_cast<const float *>([hidden_buf_ contents]);
			split_pre_hidden_.assign(h_cur, h_cur + static_cast<size_t>(n_tokens) *
			                                                cfg_.residual_dim());
		}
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
			encode_attention_sublayer_impl(enc, lw, st, spec);
			[enc endEncoding];
			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
		}
		scope_capture_mhc_reads(layer, n_tokens, batched);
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
		scope_capture_glm5_reads(layer, lw.glm5_hc_attn,
		                         static_cast<const float *>([hidden_buf_ contents]),
		                         n_tokens, batched);
	}

	@autoreleasepool {
		id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		if (!(want_writes && lw.hc_attn.valid)) {
			/* 1. Optional PLE + Attention / DeltaNet + Residual/mHC combine */
			if (lw.has_ple && !(want_writes && lw.glm5_hc_attn.valid))
				encode_ple_block_impl(enc, lw, st, spec);
			encode_attention_sublayer_impl(enc, lw, st, spec);
		}

		/* 2. Pre-FFN Norm (or parallel-MoE router + pre_norm_2) -> x_norm_buf_ */
		if (cfg_.moe_parallel_dense && lw.is_moe) {
			if (cfg_.moe_router_rms_scale) {
				encode_moe_route(enc, lw, n_tokens);
				encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_pre_norm_2_w,
				               x_norm_buf_, n_tokens, cfg_.d_model, cfg_.rms_eps);
			} else {
				encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_pre_norm_2_w,
				               x_norm_buf_, n_tokens, cfg_.d_model, cfg_.rms_eps);
				encode_moe_route(enc, lw, n_tokens);
			}
		} else if (lw.is_moe && cfg_.moe_router_rms_scale) {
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

		/* 4. Pack x_norm_buf_ -> shared@in_offset in same command buffer */
		if (!wire_f32 && lw.is_moe) {
			CastWireParams cp{};
			cp.half_offset = static_cast<uint64_t>(in_offset >> 1);
			cp.count = static_cast<uint32_t>(x_elems);
			cp.pad = 0u;
			[enc setComputePipelineState:pso_pack_f16_];
			[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
			[enc setBuffer:shared_mtl offset:0 atIndex:1];
			[enc setBytes:&cp length:sizeof(cp) atIndex:2];
			dispatch_1d(enc, pso_pack_f16_, static_cast<uint32_t>(x_elems));
		}

		[enc endEncoding];

		if (wire_f32 && lw.is_moe) {
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;
			[blit copyFromBuffer:x_norm_buf_
				     sourceOffset:0u
					 toBuffer:shared_mtl
				destinationOffset:static_cast<NSUInteger>(in_offset)
					     size:static_cast<NSUInteger>(x_bytes)];
			[blit endEncoding];
		}

		rc = commit_and_wait(cb);
		if (rc != 0)
			return rc;
	}

	h_nextn_tokens_ = 0u;
	if (!lw.is_moe)
		return 0;

	const auto *eids = static_cast<const int32_t *>([moe_exp_ids_buf_ contents]);
	const auto *ewts = static_cast<const float *>([moe_exp_weights_buf_ contents]);
	const size_t total_tk = static_cast<size_t>(n_tokens) * top_k;

	if (want_scope && scope_wants_routing(n_tokens, batched))
		scope_record_routing(layer, eids, ewts, n_tokens, batched);

	uint32_t n_remote = 0u;
	for (size_t i = 0; i < total_tk; i++) {
		const int32_t eid = eids[i];
		if (eid >= 0 && static_cast<uint32_t>(eid) >= remote_exp_start &&
		    static_cast<uint32_t>(eid) < remote_exp_end) {
			n_remote++;
		}
	}

	*out_remote_active = n_remote;
	if (n_remote > 0u) {
		uint8_t *rp = static_cast<uint8_t *>(info.cpu_ptr) + route_offset;
		MoeRouteHeader hdr{};
		hdr.n_tokens = n_tokens;
		hdr.top_k = static_cast<uint32_t>(top_k);
		hdr.n_active_remote = n_remote;
		hdr.reserved = 0u;
		std::memcpy(rp, &hdr, sizeof(hdr));
		rp += sizeof(hdr);
		std::memcpy(rp, eids, total_tk * sizeof(int32_t));
		rp += total_tk * sizeof(int32_t);
		std::memcpy(rp, ewts, total_tk * sizeof(float));
	}

	return 0;
}

int MetalBackend::run_layer_split_moe_local(uint32_t layer, uint32_t n_tokens)
{
	if (experts_only_ || n_tokens == 0u)
		return -EINVAL;
	if (layer < layer_start_ || layer >= layer_end_)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || x_norm_buf_ == nil)
		return -EINVAL;
	if (!active_lora_by_key_.empty()) {
		int rc = ensure_lora_tmp_buf(n_tokens);
		if (rc != 0)
			return rc;
	}

	const auto &lw = layers_[layer - layer_start_];

	if (lw.is_moe && lw.moe_cached) {
		int rc = run_moe_cached_experts(lw, layer, n_tokens, proj_buf_);
		if (rc != 0 || !lw.has_shared_expert)
			return rc;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			id<MTLComputeCommandEncoder> enc =
				(cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil)
				return -ENOMEM;
			encode_shared_expert_add(enc, lw, n_tokens, proj_buf_);
			[enc endEncoding];
			commit_cb(cb);
		}
		return 0;
	}

	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		if (!layer_runs_ffn(lw)) {
			/* mixer-only block: nothing to compute, finish skips the residual */
		} else if (lw.is_moe) {
			encode_moe_local_experts(enc, lw, n_tokens, proj_buf_);
			if (lw.has_shared_expert)
				encode_shared_expert_add(enc, lw, n_tokens, proj_buf_);
		} else {
			encode_dense_swiglu_body(enc, lw, n_tokens, proj_buf_,
			                         cfg_.parallel_attn_ffn ? par_norm_buf_
			                                                : x_norm_buf_);
		}

		[enc endEncoding];
		commit_cb(cb);
	}
	return 0;
}

int MetalBackend::run_layer_split_moe_finish(uint32_t layer, uint32_t n_tokens,
                                             macrdna_metal_buf_t *shared, size_t out_offset,
                                             bool has_remote, bool wire_f32)
{
	const int rc = run_layer_split_moe_finish_impl(layer, n_tokens, shared, out_offset,
	                                               has_remote, wire_f32);
	if (rc != 0 || layer + 1u >= layer_end_)
		clear_pending_multimodal();
	return rc;
}

int MetalBackend::run_layer_split_moe_finish_impl(uint32_t layer, uint32_t n_tokens,
                                                  macrdna_metal_buf_t *shared, size_t out_offset,
                                                  bool has_remote, bool wire_f32)
{
	if (experts_only_ || n_tokens == 0u)
		return -EINVAL;
	if (layer < layer_start_ || layer >= layer_end_)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || hidden_buf_ == nil || proj_buf_ == nil)
		return -EINVAL;

	id<MTLBuffer> shared_mtl = nil;
	const size_t out_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
	if (has_remote) {
		if (!shared)
			return -EINVAL;
		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.mtl_buffer)
			return rc != 0 ? rc : -EIO;
		const size_t out_bytes = out_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (out_offset > info.size || out_bytes > info.size - out_offset)
			return -EINVAL;
		if (!wire_f32 && (out_offset & 1u) != 0u)
			return -EINVAL;
		if (wire_f32 && (out_offset & 3u) != 0u)
			return -EINVAL;
		shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
	}

	const auto &lw = layers_[layer - layer_start_];
	std::vector<uint32_t> split_slot_ids;
	std::vector<uint32_t> split_positions;
	SlotBatchSpec split_spec = SlotBatchSpec::single(0u, split_pos_, n_tokens);
	if (split_batched_) {
		const size_t lim = std::min<size_t>(n_tokens, split_batch_items_.size());
		split_slot_ids.resize(n_tokens, 0u);
		split_positions.resize(n_tokens, 0u);
		for (size_t i = 0u; i < lim; i++) {
			split_slot_ids[i] = split_batch_items_[i].slot_id;
			split_positions[i] = split_batch_items_[i].pos;
		}
		split_spec = SlotBatchSpec::batched(split_slot_ids.data(), split_positions.data(),
		                                    n_tokens);
	}
	PackedSteerMap packed_steer;
	{
		const int s_rc = prepare_steer_staging(layer, layer + 1u, split_spec, packed_steer);
		if (s_rc != 0)
			return s_rc;
	}

	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		if (has_remote && shared_mtl != nil) {
			if (wire_f32) {
				ElemParams ep{static_cast<uint32_t>(out_elems)};
				[enc setComputePipelineState:pso_add_res_];
				[enc setBuffer:proj_buf_ offset:0 atIndex:0];
				[enc setBuffer:shared_mtl
					 offset:static_cast<NSUInteger>(out_offset)
					atIndex:1];
				[enc setBytes:&ep length:sizeof(ep) atIndex:2];
				dispatch_1d(enc, pso_add_res_, static_cast<uint32_t>(out_elems));
			} else {
				CastWireParams cp{};
				cp.half_offset = static_cast<uint64_t>(out_offset >> 1);
				cp.count = static_cast<uint32_t>(out_elems);
				cp.pad = 0u;
				[enc setComputePipelineState:pso_add_f16_];
				[enc setBuffer:shared_mtl offset:0 atIndex:0];
				[enc setBuffer:proj_buf_ offset:0 atIndex:1];
				[enc setBytes:&cp length:sizeof(cp) atIndex:2];
				dispatch_1d(enc, pso_add_f16_, static_cast<uint32_t>(out_elems));
			}
		}

		if (cfg_.moe_parallel_dense && lw.is_moe) {
			encode_rmsnorm(enc, proj_buf_, 0u, lw.ffn_post_norm_2_w, proj_buf_,
			               n_tokens, cfg_.d_model, cfg_.rms_eps);
			encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_, n_tokens,
			               cfg_.d_model, cfg_.rms_eps);
			encode_dense_swiglu_body(enc, lw, n_tokens, ffn_parallel_buf_);
			encode_rmsnorm(enc, ffn_parallel_buf_, 0u, lw.ffn_post_norm_1_w,
			               ffn_parallel_buf_, n_tokens, cfg_.d_model, cfg_.rms_eps);
			encode_add_residual(enc, proj_buf_, ffn_parallel_buf_,
			                    n_tokens * cfg_.d_model);
		}
		if (layer_runs_ffn(lw))
			encode_post_ffn_residual(enc, lw, n_tokens, proj_buf_);
		if (lw.has_gemma4_ple && !scope_ple_all_disabled(split_spec))
			encode_gemma4_ple_layer(enc, static_cast<uint32_t>(layer - layer_start_),
			                        lw, split_spec);
		if (lw.layer_output_scale != 1.0f)
			encode_vec_scale(enc, hidden_buf_, n_tokens * cfg_.residual_dim(),
			                 lw.layer_output_scale);
		if (!split_batched_)
			encode_deepstack_for_layer(enc, layer, n_tokens);
		if (!packed_steer.empty())
			encode_scope_steering(enc, layer, split_spec, packed_steer);

		[enc endEncoding];
		if (scope_wants_writes(n_tokens, split_batched_) ||
		    scope_wants_lens(n_tokens, split_batched_)) {
			const int rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
			scope_record_writes_and_lens(
				layer, split_pre_hidden_,
				static_cast<const float *>([hidden_buf_ contents]), n_tokens,
				split_batched_);
		} else {
			commit_cb(cb);
		}
	}
	split_pre_hidden_.clear();
	split_pos_ = 0u;
	split_batch_items_.clear();
	h_nextn_tokens_ = 0u;
	return 0;
}

int MetalBackend::run_moe_experts_from_shared(uint32_t layer, uint32_t n_tokens,
                                              macrdna_metal_buf_t *shared, size_t in_offset,
                                              size_t route_offset, size_t out_offset, bool wire_f32)
{
	if (!shared || n_tokens == 0u || !cfg_.is_moe())
		return -EINVAL;
	if (layer < layer_start_ || layer >= layer_end_)
		return -EINVAL;
	const auto &lw = layers_[layer - layer_start_];
	if (!lw.is_moe)
		return -EINVAL;

	struct macrdna_metal_buf_info info;
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.mtl_buffer || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;

	const size_t top_k = cfg_.n_experts_used;
	const size_t x_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
	const size_t x_bytes = x_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	const size_t total_tk = static_cast<size_t>(n_tokens) * top_k;
	const size_t route_bytes =
		sizeof(MoeRouteHeader) + total_tk * (sizeof(int32_t) + sizeof(float));

	if (in_offset > info.size || x_bytes > info.size - in_offset)
		return -EINVAL;
	if (out_offset > info.size || x_bytes > info.size - out_offset)
		return -EINVAL;
	if (route_offset > info.size || route_bytes > info.size - route_offset)
		return -EINVAL;
	if (wire_f32 && ((in_offset & 3u) != 0u || (out_offset & 3u) != 0u))
		return -EINVAL;
	if (!wire_f32 && ((in_offset & 1u) != 0u || (out_offset & 1u) != 0u))
		return -EINVAL;

	MoeRouteHeader hdr{};
	const uint8_t *rp = static_cast<const uint8_t *>(info.cpu_ptr) + route_offset;
	std::memcpy(&hdr, rp, sizeof(hdr));
	if (hdr.n_tokens != n_tokens || hdr.top_k != top_k)
		return -EINVAL;

	rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;
	rc = sync();
	if (rc != 0)
		return rc;

	std::memcpy([moe_exp_ids_buf_ contents], rp + sizeof(MoeRouteHeader),
	            total_tk * sizeof(int32_t));
	std::memcpy([moe_exp_weights_buf_ contents],
	            rp + sizeof(MoeRouteHeader) + total_tk * sizeof(int32_t),
	            total_tk * sizeof(float));

	@autoreleasepool {
		id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		if (wire_f32) {
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;
			[blit copyFromBuffer:shared_mtl
				     sourceOffset:static_cast<NSUInteger>(in_offset)
					 toBuffer:x_norm_buf_
				destinationOffset:0u
					     size:static_cast<NSUInteger>(x_bytes)];
			[blit endEncoding];
		}

		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		if (!wire_f32) {
			CastWireParams cp{};
			cp.half_offset = static_cast<uint64_t>(in_offset >> 1);
			cp.count = static_cast<uint32_t>(x_elems);
			cp.pad = 0u;
			[enc setComputePipelineState:pso_unpack_f16_];
			[enc setBuffer:shared_mtl offset:0 atIndex:0];
			[enc setBuffer:x_norm_buf_ offset:0 atIndex:1];
			[enc setBytes:&cp length:sizeof(cp) atIndex:2];
			dispatch_1d(enc, pso_unpack_f16_, static_cast<uint32_t>(x_elems));
		}

		if (lw.moe_cached) {
			/* Host-side routing and expert streaming run between two command buffers. */
			[enc endEncoding];
			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
			rc = run_moe_cached_experts(lw, layer, n_tokens, proj_buf_);
			if (rc != 0)
				return rc;
			cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;
		} else {
			encode_moe_local_experts(enc, lw, n_tokens, proj_buf_);
		}

		if (!wire_f32) {
			CastWireParams cp{};
			cp.half_offset = static_cast<uint64_t>(out_offset >> 1);
			cp.count = static_cast<uint32_t>(x_elems);
			cp.pad = 0u;
			[enc setComputePipelineState:pso_pack_f16_];
			[enc setBuffer:proj_buf_ offset:0 atIndex:0];
			[enc setBuffer:shared_mtl offset:0 atIndex:1];
			[enc setBytes:&cp length:sizeof(cp) atIndex:2];
			dispatch_1d(enc, pso_pack_f16_, static_cast<uint32_t>(x_elems));
		}

		[enc endEncoding];

		if (wire_f32) {
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;
			[blit copyFromBuffer:proj_buf_
				     sourceOffset:0u
					 toBuffer:shared_mtl
				destinationOffset:static_cast<NSUInteger>(out_offset)
					     size:static_cast<NSUInteger>(x_bytes)];
			[blit endEncoding];
		}

		rc = commit_and_wait(cb);
	}
	return rc;
}

} /* namespace cinder::metal_internal */
