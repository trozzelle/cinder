/*
 * Cinder: backend/hip/hip_moe_split.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/common/backend.h"

#include <macrdna/metal.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include "backend/common/backend_state_coordinator.h"
#include "core/engine_options.h"
#include "core/model_config.h"

namespace cinder::hip_internal
{

/* ------------------------------------------------------------------ */
/* Stage 2b.2 Heterogeneous MoE expert-split primitives               */
/* ------------------------------------------------------------------ */

int HipBackend::run_layer_split_moe_begin_slot(uint32_t layer, uint32_t slot_id, uint32_t pos,
                                               uint32_t n_tokens, uint32_t remote_exp_start,
                                               uint32_t remote_exp_end, macrdna_metal_buf_t *shared,
                                               size_t in_offset, size_t route_offset, bool wire_f32,
                                               uint32_t *out_remote_active)
{
	/* Pending multimodal inputs must match this chunk; any error drops them. */
	int rc = 0;
	if (pending_mrope_tokens_ != 0u && pending_mrope_tokens_ != n_tokens)
		rc = -EINVAL;
	if (pending_bidir_tokens_ != 0u && pending_bidir_tokens_ != n_tokens)
		rc = -EINVAL;
	for (const auto &ds : pending_deepstack_) {
		if (ds.second.n_tokens > n_tokens)
			rc = -EINVAL;
	}
	if (rc == 0)
		rc = run_layer_split_moe_begin_impl(
			layer, slot_id, pos, n_tokens, nullptr, remote_exp_start, remote_exp_end,
			shared, in_offset, route_offset, wire_f32, out_remote_active);
	if (rc != 0)
		clear_pending_multimodal();
	return rc;
}
int HipBackend::run_layer_split_moe_begin_batched(uint32_t layer, const BatchItem *items,
                                                  uint32_t n_items, uint32_t remote_exp_start,
                                                  uint32_t remote_exp_end,
                                                  macrdna_metal_buf_t *shared, size_t in_offset,
                                                  size_t route_offset, bool wire_f32,
                                                  uint32_t *out_remote_active)
{
	if (out_remote_active)
		*out_remote_active = 0u;
	/* Multimodal inputs are single-slot only; never leak them into a batched step. */
	clear_pending_multimodal();
	if (n_items == 0u)
		return 0;
	if (!items)
		return -EINVAL;
	return run_layer_split_moe_begin_impl(layer, 0u, 0u, n_items, items, remote_exp_start,
	                                      remote_exp_end, shared, in_offset, route_offset,
	                                      wire_f32, out_remote_active);
}
int HipBackend::run_layer_split_moe_begin_impl(uint32_t layer, uint32_t slot_id, uint32_t pos,
                                               uint32_t n_tokens, const BatchItem *items,
                                               uint32_t remote_exp_start, uint32_t remote_exp_end,
                                               macrdna_metal_buf_t *shared, size_t in_offset,
                                               size_t route_offset, bool wire_f32,
                                               uint32_t *out_remote_active)
{
	const bool batched = (items != nullptr);
	if (experts_only_ || !shared || !out_remote_active || n_tokens == 0u)
		return -EINVAL;
	if (layer < layer_start_ || layer >= layer_end_)
		return -EINVAL;
	if (states_.size() != layers_.size() || max_slots_ == 0u || max_seq_len_ == 0u ||
	    scratch_tokens_ < n_tokens || !hidden_buf_)
		return -EINVAL;
	if (has_gemma4_ple_ && !scope_gemma4_ple_all_disabled(n_tokens, batched) &&
	    gemma4_ple_tokens_ != n_tokens)
		return -EINVAL;

	uint32_t batch_slots[kMaxBatchSlots];
	uint32_t batch_positions[kMaxBatchSlots];
	if (batched) {
		int vrc = validate_batch_items(items, n_tokens, max_slots_, max_seq_len_, true);
		if (vrc != 0)
			return vrc;
		for (uint32_t i = 0u; i < n_tokens; i++) {
			batch_slots[i] = items[i].slot_id;
			batch_positions[i] = items[i].pos;
		}
	} else {
		if (slot_id >= max_slots_)
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
	}

	struct macrdna_metal_buf_info info;
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;

	const size_t x_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
	const size_t x_bytes = x_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	const size_t top_k = cfg_.n_experts_used;
	const size_t total_tk = static_cast<size_t>(n_tokens) * top_k;
	const size_t route_bytes =
		sizeof(MoeRouteHeader) + total_tk * (sizeof(int32_t) + sizeof(float));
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

	if (int swa_rc = validate_swa_ring_chunk(layer, layer + 1u, n_tokens); swa_rc != 0)
		return swa_rc;

	if (state_coord_.has_paged_kv() && state_coord_.layer_swa_ring_blocks(idx) == 0u) {
		int erc =
			batched ? state_coord_.ensure_writable_batch_blocks(items, n_tokens)
				: state_coord_.ensure_writable_slot_blocks(slot_id, pos, n_tokens);
		if (erc != 0)
			return erc;
	}

	const uint32_t *bslots = nullptr;
	const uint32_t *bpos = nullptr;
	if (batched) {
		rc = upload_batch_meta(batch_slots, batch_positions, n_tokens);
		if (rc != 0)
			return rc;
		bslots = batch_slots;
		bpos = batch_positions;
	}
	if (layer_kind_has_kv(lw.kind) && cfg_.layer_owns_kv(layer) &&
	    state_coord_.has_paged_kv() && state_coord_.layer_swa_ring_blocks(idx) == 0u) {
		rc = sync_block_tables();
		if (rc != 0)
			return rc;
	}
	h_nextn_tokens_ = 0u;
	split_batched_ = batched;
	split_pos_ = pos;
	split_pre_hidden_.clear();
	split_batch_items_.clear();
	if (batched)
		split_batch_items_.assign(items, items + n_tokens);
	const bool want_scope = scope_active_for_step(n_tokens, batched);
	HipScopeLayerCtx scope_ctx{};
	if (want_scope) {
		scope_prepare_step(n_tokens, batched);
		if (scope_wants_writes(n_tokens, batched)) {
			rc = read_back_scope_hidden(n_tokens, batched, split_pre_hidden_);
			if (rc != 0)
				return rc;
			if (layer_uses_mhc(lw)) {
				scope_ctx.want_reads = true;
				scope_ctx.batched = batched;
				scope_ctx.n_tokens = n_tokens;
			}
		}
	}
	if (lw.has_ple) {
		rc = run_ple_block_impl(lw, st, n_tokens, slot_id, bslots);
		if (rc != 0)
			return rc;
	}
	rc = run_attention_sublayer_impl(lw, st, pos, n_tokens, slot_id, bslots, bpos, false,
	                                 nullptr, scope_ctx.want_reads ? &scope_ctx : nullptr);
	if (rc != 0)
		return rc;
	if (scope_ctx.want_reads && !scope_ctx.reads.empty())
		scope_record_reads(layer, scope_ctx.reads.data(), n_tokens, batched);
	if (cfg_.moe_parallel_dense && lw.is_moe) {
		/* Router runs on post-attention residual hidden_buf_; x_norm_buf_ then receives pre_ffw_norm_2. */
		rc = run_moe_router_logits_and_topk(lw, hidden_buf_, n_tokens, x_norm_buf_);
		if (rc != 0)
			return rc;
		rc = launch_rmsnorm(hidden_buf_, 0u, lw.ffn_pre_norm_2_w, x_norm_buf_, n_tokens,
		                    cfg_.d_model, cfg_.rms_eps);
		if (rc != 0)
			return rc;
	} else if (cfg_.parallel_attn_ffn) {
		if (!lw.is_moe)
			return 0;
		if (!par_norm_buf_)
			return -EINVAL;
		rc = run_moe_router_logits_and_topk(lw, par_norm_buf_, n_tokens, proj_buf_);
		if (rc != 0)
			return rc;
		rc = memcpy_async(x_norm_buf_, par_norm_buf_,
		                  static_cast<size_t>(n_tokens) * cfg_.d_model * sizeof(float),
		                  kHipMemcpyDeviceToDevice);
		if (rc != 0)
			return rc;
	} else {
		/* A single-sublayer mixer block ended with its own residual; an FFN-only block reads the attn_norm output */
		if (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind))
			return 0;
		if (!layer_kind_is_ffn_only(lw.kind)) {
			rc = run_pre_ffn_norm(lw, n_tokens);
			if (rc != 0)
				return rc;
		}
		if (!lw.is_moe)
			return 0;
		rc = run_moe_router_logits_and_topk(lw, x_norm_buf_, n_tokens, proj_buf_);
		if (rc != 0)
			return rc;
	}

	/* Export x_norm_buf_ to shared@in_offset and read back tiny routing table */
	rc = enqueue_export_f32_to_shared(x_norm_buf_, x_elems, info, in_offset, wire_f32);
	if (rc != 0)
		return rc;

	host_moe_ids_.resize(total_tk);
	host_moe_weights_.resize(total_tk);
	rc = memcpy_async(host_moe_ids_.data(), moe_exp_ids_buf_, total_tk * sizeof(int32_t),
	                  kHipMemcpyDeviceToHost);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	rc = memcpy_async(host_moe_weights_.data(), moe_exp_weights_buf_, total_tk * sizeof(float),
	                  kHipMemcpyDeviceToHost);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	rc = sync();
	if (rc != 0)
		return rc;
	if (want_scope && scope_wants_routing(n_tokens, batched)) {
		scope_record_routing(layer, host_moe_ids_.data(), host_moe_weights_.data(),
		                     n_tokens, batched, /*has_all_rows=*/true);
	}

	uint32_t n_remote = 0u;
	for (size_t i = 0; i < total_tk; i++) {
		const int32_t eid = host_moe_ids_[i];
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
		std::memcpy(rp, host_moe_ids_.data(), total_tk * sizeof(int32_t));
		rp += total_tk * sizeof(int32_t);
		std::memcpy(rp, host_moe_weights_.data(), total_tk * sizeof(float));
	}

	return 0;
}
int HipBackend::run_layer_split_moe_local(uint32_t layer, uint32_t n_tokens)
{
	if (experts_only_ || n_tokens == 0u)
		return -EINVAL;
	if (layer < layer_start_ || layer >= layer_end_)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || !x_norm_buf_)
		return -EINVAL;

	const auto &lw = layers_[layer - layer_start_];
	if (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind))
		return 0; /* mixer-only block: nothing to add, finish applies no residual */
	if (lw.is_moe) {
		int rc = run_moe_local_experts(lw, n_tokens, proj_buf_);
		if (rc != 0)
			return rc;
		if (lw.has_shared_expert)
			rc = run_shared_expert_add(lw, n_tokens, proj_buf_);
		return rc;
	}
	void *ffn_in = cfg_.parallel_attn_ffn ? par_norm_buf_ : x_norm_buf_;
	int rc = run_dense_swiglu_body(lw, n_tokens, proj_buf_, ffn_in);
	if (rc == 0 && lw.ffn_post_norm_w)
		rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n_tokens,
		                    cfg_.d_model, cfg_.rms_eps);
	return rc;
}
int HipBackend::run_layer_split_moe_finish(uint32_t layer, uint32_t n_tokens,
                                           macrdna_metal_buf_t *shared, size_t out_offset,
                                           bool has_remote, bool wire_f32)
{
	/* Multimodal inputs end with the last layer of the range or with any error. */
	struct MmFinishGuard {
		HipBackend *self;
		uint32_t layer;
		bool ok = false;
		~MmFinishGuard()
		{
			if (!ok || layer + 1u >= self->layer_end_)
				self->clear_pending_multimodal();
		}
	} mm_guard{this, layer};
	if (experts_only_ || n_tokens == 0u)
		return -EINVAL;
	if (layer < layer_start_ || layer >= layer_end_)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || !hidden_buf_ || !proj_buf_)
		return -EINVAL;

	const auto &lw = layers_[layer - layer_start_];
	const size_t out_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;

	if (has_remote) {
		if (!shared)
			return -EINVAL;
		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0)
			return rc;
		const size_t out_bytes = out_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (out_offset > info.size || out_bytes > info.size - out_offset)
			return -EINVAL;
		if (wire_f32 && (out_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (out_offset & 1u) != 0u)
			return -EINVAL;

		if (info.r9700_gpuva != 0u) {
			if (wire_f32) {
				void *src_dev = reinterpret_cast<void *>(
					static_cast<uintptr_t>(info.r9700_gpuva + out_offset));
				rc = launch_add_residual(proj_buf_, src_dev,
				                         static_cast<uint32_t>(out_elems));
			} else {
				void *src_base = reinterpret_cast<void *>(
					static_cast<uintptr_t>(info.r9700_gpuva));
				rc = launch_add_f16(src_base, proj_buf_,
				                    static_cast<uint64_t>(out_offset >> 1),
				                    static_cast<uint32_t>(out_elems));
			}
			if (rc != 0)
				return rc;
		} else {
			if (!info.cpu_ptr)
				return -EIO;
			rc = ensure_wire_f16_buf(out_bytes);
			if (rc != 0)
				return rc;
			rc = memcpy_async(wire_f16_buf_,
			                  static_cast<const uint8_t *>(info.cpu_ptr) + out_offset,
			                  out_bytes, kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
			if (wire_f32) {
				rc = launch_add_residual(proj_buf_, wire_f16_buf_,
				                         static_cast<uint32_t>(out_elems));
			} else {
				rc = launch_add_f16(wire_f16_buf_, proj_buf_, 0u,
				                    static_cast<uint32_t>(out_elems));
			}
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
		}
	}

	int rc = 0;
	if (cfg_.moe_parallel_dense && lw.is_moe) {
		if (!parallel_dense_buf_)
			return -EINVAL;
		if (lw.ffn_post_norm_2_w) {
			rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_2_w, proj_buf_,
			                    n_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
		rc = launch_rmsnorm(hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_, n_tokens,
		                    cfg_.d_model, cfg_.rms_eps);
		if (rc == 0)
			rc = run_dense_swiglu_body(lw, n_tokens, parallel_dense_buf_);
		if (rc == 0 && lw.ffn_post_norm_1_w)
			rc = launch_rmsnorm(parallel_dense_buf_, 0u, lw.ffn_post_norm_1_w,
			                    parallel_dense_buf_, n_tokens, cfg_.d_model,
			                    cfg_.rms_eps);
		if (rc == 0)
			rc = launch_add_residual(proj_buf_, parallel_dense_buf_,
			                         n_tokens * cfg_.d_model);
		if (rc == 0 && lw.ffn_post_norm_w)
			rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n_tokens,
			                    cfg_.d_model, cfg_.rms_eps);
		if (rc != 0)
			return rc;
	} else if (lw.is_moe && lw.ffn_post_norm_w) {
		rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n_tokens,
		                    cfg_.d_model, cfg_.rms_eps);
		if (rc != 0)
			return rc;
	}

	/* A single-sublayer mixer block already added its residual in begin */
	rc = (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind))
	             ? 0
	             : run_post_ffn_residual(lw, n_tokens, proj_buf_);
	if (rc == 0 && lw.has_gemma4_ple)
		rc = run_gemma4_ple_layer(layer - layer_start_, lw, n_tokens, split_batched_);
	if (rc == 0 && lw.layer_output_scale != 1.0f) {
		const uint64_t total = static_cast<uint64_t>(n_tokens) * cfg_.residual_dim();
		rc = launch_vec_scale(hidden_buf_, total, lw.layer_output_scale);
	}
	if (rc == 0 && !pending_deepstack_.empty())
		rc = apply_deepstack(layer, n_tokens);
	if (rc == 0) {
		rc = scope_apply_steering(layer, split_pos_,
		                          split_batched_ ? split_batch_items_.data() : nullptr,
		                          n_tokens, split_batched_);
		if (rc != 0)
			return rc;
		if (scope_active_for_step(n_tokens, split_batched_) &&
		    (scope_wants_writes(n_tokens, split_batched_) ||
		     scope_wants_lens_for_layer(layer, n_tokens, split_batched_))) {
			std::vector<float> h_after;
			rc = read_back_scope_hidden(n_tokens, split_batched_, h_after);
			if (rc != 0)
				return rc;
			scope_record_writes_and_lens(layer, split_pre_hidden_, h_after, n_tokens,
			                             split_batched_);
		}
		h_nextn_tokens_ = 0u;
		split_pre_hidden_.clear();
		split_batched_ = false;
		split_pos_ = 0u;
		split_batch_items_.clear();
		mm_guard.ok = true;
	}
	return rc;
}
int HipBackend::run_moe_experts_from_shared(uint32_t layer, uint32_t n_tokens,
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
	if (rc != 0 || !info.cpu_ptr)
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

	const uint8_t *rp = static_cast<const uint8_t *>(info.cpu_ptr) + route_offset;
	MoeRouteHeader hdr{};
	std::memcpy(&hdr, rp, sizeof(hdr));
	if (hdr.n_tokens != n_tokens || hdr.top_k != top_k)
		return -EINVAL;

	rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;

	/* Copy tiny routing IDs/weights into VRAM scratch */
	const size_t ids_off = route_offset + sizeof(MoeRouteHeader);
	const size_t wts_off = ids_off + total_tk * sizeof(int32_t);
	if (info.r9700_gpuva != 0u) {
		rc = memcpy_async(moe_exp_ids_buf_,
		                  reinterpret_cast<const void *>(
					  static_cast<uintptr_t>(info.r9700_gpuva + ids_off)),
		                  total_tk * sizeof(int32_t), kHipMemcpyDeviceToDevice);
		if (rc != 0)
			return rc;
		rc = memcpy_async(moe_exp_weights_buf_,
		                  reinterpret_cast<const void *>(
					  static_cast<uintptr_t>(info.r9700_gpuva + wts_off)),
		                  total_tk * sizeof(float), kHipMemcpyDeviceToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
	} else {
		rc = memcpy_async(moe_exp_ids_buf_, rp + sizeof(MoeRouteHeader),
		                  total_tk * sizeof(int32_t), kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		rc = memcpy_async(moe_exp_weights_buf_,
		                  rp + sizeof(MoeRouteHeader) + total_tk * sizeof(int32_t),
		                  total_tk * sizeof(float), kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
	}

	/* Import x_in -> x_norm_buf_ */
	rc = enqueue_import_f32_from_shared(info, in_offset, x_norm_buf_, x_elems, wire_f32);
	if (rc != 0) {
		(void)sync();
		return rc;
	}

	/* Execute local expert slice -> proj_buf_ */
	rc = run_moe_local_experts(lw, n_tokens, proj_buf_);
	if (rc != 0) {
		(void)sync();
		return rc;
	}

	/* Export partial sum -> shared@out_offset and sync */
	rc = enqueue_export_f32_to_shared(proj_buf_, x_elems, info, out_offset, wire_f32);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	return sync();
}

} /* namespace cinder::hip_internal */
