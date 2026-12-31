/*
 * Cinder: modalities/inkling2/metal/inkling2_metal_split_moe.mm
 */

#include "modalities/inkling2/metal/internal/inkling2_metal_impl.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cinder
{
namespace inkling2_metal_detail
{

/* ------------------------------------------------------------------ */
/* Dual-GPU MoE expert-split primitives (visit-indexed)               */
/* ------------------------------------------------------------------ */

int Inkling2MetalBackend::run_layer_split_moe_begin_slot(
	uint32_t visit, uint32_t slot_id, uint32_t pos, uint32_t n_tokens,
	uint32_t remote_exp_start, uint32_t remote_exp_end, macrdna_metal_buf_t *shared,
	size_t in_offset, size_t route_offset, bool wire_f32, uint32_t *out_remote_active)
{
	if (out_remote_active)
		*out_remote_active = 0u;
	clear_split_state();
	if (experts_only_ || schedule_.empty() || !shared || !out_remote_active || n_tokens == 0u ||
	    n_tokens > n_hidden_ || slot_id >= slots_.size())
		return -EINVAL;
	if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;

	Pass pass;
	pass.slot = slot_id;
	pass.pos = pos;
	pass.n = n_tokens;
	pass.row0 = 0u;
	return run_layer_split_moe_begin_impl(visit, &pass, 1u, n_tokens, false, slot_id, nullptr,
	                                      remote_exp_start, remote_exp_end, shared, in_offset,
	                                      route_offset, wire_f32, out_remote_active);
}

int Inkling2MetalBackend::run_layer_split_moe_begin_batched(
	uint32_t visit, const BatchItem *items, uint32_t n_items, uint32_t remote_exp_start,
	uint32_t remote_exp_end, macrdna_metal_buf_t *shared, size_t in_offset, size_t route_offset,
	bool wire_f32, uint32_t *out_remote_active)
{
	if (out_remote_active)
		*out_remote_active = 0u;
	if (n_items == 0u)
		return 0;
	clear_split_state();
	if (experts_only_ || schedule_.empty() || !shared || !out_remote_active || slots_.empty())
		return -EINVAL;
	const int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
	if (vrc != 0)
		return vrc;
	if (n_items > n_hidden_)
		return -EINVAL;

	Pass passes[kMaxBatchSlots];
	for (uint32_t i = 0u; i < n_items; i++) {
		passes[i].slot = items[i].slot_id;
		passes[i].pos = items[i].pos;
		passes[i].n = 1u;
		passes[i].row0 = i;
	}
	return run_layer_split_moe_begin_impl(visit, passes, n_items, n_items, true, 0u, items,
	                                      remote_exp_start, remote_exp_end, shared, in_offset,
	                                      route_offset, wire_f32, out_remote_active);
}

int Inkling2MetalBackend::run_layer_split_moe_local(uint32_t visit, uint32_t n_tokens)
{
	if (experts_only_ || visit != split_visit_ || n_tokens != split_n_tokens_ ||
	    visit >= static_cast<uint32_t>(schedule_.size()))
		return -EINVAL;
	const uint32_t phys = schedule_[visit].layer;
	if (phys < layer_start_ || phys >= layer_end_)
		return -EINVAL;

	split_local_ready_ = false;
	int rc = 0;
	@autoreleasepool {
		rt_.residency().commit_if_dirty();
		id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
		id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
		if (enc == nil)
			return -ENOMEM;

		encode_moe_experts(enc, layers_[phys], scratch_.split_ffn_in, n_tokens,
		                   scratch_.split_local_out);
		[enc endEncoding];
		if (enc_err_ != 0) {
			rc = enc_err_;
			enc_err_ = 0;
			return rc;
		}
		[cb commit];
		track_cb(cb);
		split_local_ready_ = true;
	}
	return 0;
}

int Inkling2MetalBackend::run_layer_split_moe_finish(uint32_t visit, uint32_t n_tokens,
                                                     macrdna_metal_buf_t *shared, size_t out_offset,
                                                     bool has_remote, bool wire_f32)
{
	if (experts_only_ || !split_local_ready_ || visit != split_visit_ ||
	    depth_.visit_idx != visit || n_tokens != split_n_tokens_ ||
	    visit >= static_cast<uint32_t>(schedule_.size()))
		return -EINVAL;
	const uint32_t phys = schedule_[visit].layer;
	if (phys < layer_start_ || phys >= layer_end_)
		return -EINVAL;

	const uint32_t d = cfg_.d_model;
	const uint32_t kvd = cfg_.n_kv_heads * cfg_.head_dim;
	const uint32_t P = cfg_.inkling2.shortconv_kernel - 1u;
	const size_t nd = static_cast<size_t>(n_tokens) * d;

	id<MTLBuffer> shared_mtl = nil;
	struct macrdna_metal_buf_info info{};
	if (has_remote) {
		if (!shared)
			return -EINVAL;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || (!info.mtl_buffer && !info.cpu_ptr))
			return rc != 0 ? rc : -EIO;
		const size_t out_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (out_offset > info.size || out_bytes > info.size - out_offset)
			return -EINVAL;
		if (wire_f32 && (out_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (out_offset & 1u) != 0u)
			return -EINVAL;
		shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
		if (shared_mtl == nil) {
			/* Host-only fallback when no MTLBuffer wraps the shared slab. */
			rc = sync();
			if (rc != 0)
				return rc;
			std::vector<float> remote(nd);
			read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + out_offset,
			                 remote.data(), nd, wire_f32);
			auto *loc = static_cast<float *>([scratch_.split_local_out contents]);
			for (size_t i = 0u; i < nd; i++)
				loc[i] += remote[i];
		}
	}

	const LayerGpu &lw = layers_[phys];
	PackedSteerMap packed_steer;
	{
		const int s_rc = prepare_steer_staging_split(visit, n_tokens, packed_steer);
		if (s_rc != 0)
			return s_rc;
	}
	int rc = 0;
	@autoreleasepool {
		rt_.residency().commit_if_dirty();
		id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
		id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
		if (enc == nil)
			return -ENOMEM;

		if (has_remote && shared_mtl != nil) {
			if (wire_f32) {
				encode_add(enc, at(scratch_.split_local_out),
				           at(shared_mtl, out_offset), nd);
			} else {
				CastWireParams cp{};
				cp.half_offset = static_cast<uint64_t>(out_offset >> 1);
				cp.count = static_cast<uint32_t>(nd);
				cp.pad = 0u;
				[enc setComputePipelineState:pso_add_f16_];
				[enc setBuffer:shared_mtl offset:0 atIndex:0];
				[enc setBuffer:scratch_.split_local_out offset:0 atIndex:1];
				[enc setBytes:&cp length:sizeof(cp) atIndex:2];
				dispatch_1d(enc, pso_add_f16_, cp.count);
			}
		}

		const size_t ffn_hist_bytes = f32_bytes((2u * static_cast<size_t>(kvd) + d) * P);
		if (!split_batched_) {
			VisitGpu &vst = slots_[split_slot_id_][visit];
			encode_conv(enc, at(scratch_.split_local_out), d, n_tokens,
			            lw.ffn_post_conv, at(vst.conv, ffn_hist_bytes), Ref{}, 0u);
		} else {
			for (uint32_t i = 0u; i < n_tokens; i++) {
				VisitGpu &vst = slots_[split_batch_items_[i].slot_id][visit];
				encode_conv(enc,
				            at(scratch_.split_local_out,
				               f32_bytes(static_cast<size_t>(i) * d)),
				            d, 1u, lw.ffn_post_conv, at(vst.conv, ffn_hist_bytes),
				            Ref{}, 0u);
			}
		}
		encode_add(enc, at(scratch_.hidden), at(scratch_.split_local_out), nd);
		if (!packed_steer.empty())
			encode_scope_steering_split(enc, visit, n_tokens, packed_steer);
		[enc endEncoding];
		if (enc_err_ != 0) {
			rc = enc_err_;
			enc_err_ = 0;
			return rc;
		}
		const bool need_post_read = scope_wants_writes(n_tokens, split_batched_) ||
		                            scope_wants_lens(n_tokens, split_batched_);
		if (need_post_read) {
			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
			const auto *h_after =
				static_cast<const float *>([scratch_.hidden contents]);
			if (!split_batched_) {
				if (scope_plan_ && scope_capture_ && n_tokens > 0u) {
					const size_t t_off = static_cast<size_t>(n_tokens - 1u) * d;
					const float *h_before =
						(split_pre_hidden_.size() >= t_off + d)
							? (split_pre_hidden_.data() + t_off)
							: nullptr;
					scope_record_writes_and_lens(visit, h_before,
					                             h_after + t_off, *scope_plan_,
					                             *scope_capture_);
				}
			} else {
				const size_t lim = std::min<size_t>(
					n_tokens, std::min(scope_batch_plans_.size(),
				                           scope_batch_captures_.size()));
				for (size_t i = 0u; i < lim; i++) {
					if (!scope_batch_plans_[i] || !scope_batch_captures_[i])
						continue;
					const size_t t_off = i * d;
					const float *h_before =
						(split_pre_hidden_.size() >= t_off + d)
							? (split_pre_hidden_.data() + t_off)
							: nullptr;
					scope_record_writes_and_lens(
						visit, h_before, h_after + t_off,
						*scope_batch_plans_[i], *scope_batch_captures_[i]);
				}
			}
		} else {
			[cb commit];
			track_cb(cb);
		}
	}

	depth_.visit_idx = visit + 1u;
	prune_dead_loop_state(depth_, depth_.visit_idx);
	clear_split_state();
	return 0;
}

int Inkling2MetalBackend::run_layer_split_moe_begin_impl(
	uint32_t visit, const Pass *passes, uint32_t count, uint32_t n_tokens, bool is_batched,
	uint32_t slot_id, const BatchItem *batch_items, uint32_t remote_exp_start,
	uint32_t remote_exp_end, macrdna_metal_buf_t *shared, size_t in_offset, size_t route_offset,
	bool wire_f32, uint32_t *out_remote_active)
{
	if (visit >= static_cast<uint32_t>(schedule_.size()))
		return -EINVAL;
	const uint32_t phys = schedule_[visit].layer;
	if (phys < layer_start_ || phys >= layer_end_)
		return -EINVAL;
	if (depth_.visit_idx != visit || depth_.n_tokens != n_tokens || scratch_.cap < n_tokens)
		return -EINVAL;
	if (kv_.range_has_pool_visit(visit, visit + 1u)) {
		int grc = is_batched ? kv_.ensure_writable_batch(batch_items, n_tokens)
		                     : kv_.ensure_writable(slot_id, passes[0].pos, n_tokens);
		if (grc == 0)
			grc = sync_block_tables();
		if (grc != 0)
			return grc;
	}

	struct macrdna_metal_buf_info info{};
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;

	const uint32_t d = cfg_.d_model;
	const uint32_t top_k = cfg_.n_experts_used;
	const size_t nd = static_cast<size_t>(n_tokens) * d;
	const size_t in_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	const size_t total_tk = static_cast<size_t>(n_tokens) * top_k;
	const size_t route_bytes =
		sizeof(MoeRouteHeader) + total_tk * (sizeof(int32_t) + sizeof(float));
	if (in_offset > info.size || in_bytes > info.size - in_offset || route_offset > info.size ||
	    route_bytes > info.size - route_offset)
		return -EINVAL;
	if ((route_offset & 3u) != 0u)
		return -EINVAL;
	if (wire_f32 && (in_offset & 3u) != 0u)
		return -EINVAL;
	if (!wire_f32 && (in_offset & 1u) != 0u)
		return -EINVAL;

	const bool want_scope = scope_active_for_step(n_tokens, is_batched);
	const bool want_writes = want_scope && scope_wants_writes(n_tokens, is_batched);
	split_pre_hidden_.clear();
	if (want_scope) {
		scope_prepare_step(n_tokens, is_batched);
		rc = sync();
		if (rc != 0)
			return rc;
		if (want_writes)
			split_pre_hidden_.assign(nd, 0.0f);
	}

	const LayerGpu &lw = layers_[phys];
	id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
	DepthMeta post_dm = depth_;

	if (want_writes) {
		for (uint32_t i = 0u; i < count && rc == 0; i++) {
			const Pass &ps = passes[i];
			const size_t nd_i = static_cast<size_t>(ps.n) * d;
			const size_t row_off = f32_bytes(static_cast<size_t>(ps.row0) * d);
			DepthMeta dm = depth_;
			cur_ = 0u;
			bool has_msgs = false;

			const scope::ScopePlan *bplan = nullptr;
			scope::ScopeStepCapture *bcap = nullptr;
			if (!is_batched) {
				bplan = scope_plan_;
				bcap = scope_capture_;
			} else if (i < scope_batch_plans_.size() &&
			           i < scope_batch_captures_.size()) {
				bplan = scope_batch_plans_[i];
				bcap = scope_batch_captures_[i];
			}
			const bool item_writes =
				(bplan != nullptr && bcap != nullptr &&
			         (bplan->flags & scope::kScopeCaptureWrites) != 0u && ps.n > 0u);

			@autoreleasepool {
				rt_.residency().commit_if_dirty();
				id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;
				encode_copy(enc, at(scratch_.hidden, row_off), at(scratch_.x[cur_]),
				            nd_i);
				rc = encode_prepare_visit_boundary(enc, visit, ps, dm, has_msgs);
				[enc endEncoding];
				if (rc != 0 || enc_err_ != 0) {
					rc = rc != 0 ? rc : enc_err_;
					enc_err_ = 0;
					return rc;
				}
				if (item_writes) {
					rc = commit_and_wait(cb);
					if (rc != 0)
						return rc;
					const float *x_ptr = static_cast<const float *>(
						[scratch_.x[cur_] contents]);
					std::memcpy(split_pre_hidden_.data() +
					                    static_cast<size_t>(ps.row0) * d,
					            x_ptr, nd_i * sizeof(float));
					if (lw.attn_res_nq > 0u) {
						std::vector<float> read_w;
						const float *blk_ptr =
							static_cast<const float *>(
								[scratch_.blk contents]) +
							static_cast<size_t>(ps.row0 + ps.n - 1u) *
								d;
						const float *x_tok =
							x_ptr + static_cast<size_t>(ps.n - 1u) * d;
						const float *q_ptr = static_cast<const float *>(
							[lw.attn_res_query contents]);
						compute_ink2_mix_weights_cpu(
							blk_ptr, block_stride(), dm.nb, x_tok,
							q_ptr, lw.attn_res_nq, d, read_w);
						scope_record_reads(visit, read_w, *bplan, *bcap);
					}
				} else {
					[cb commit];
					track_cb(cb);
				}
			}

			@autoreleasepool {
				rt_.residency().commit_if_dirty();
				id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;
				encode_visit_pre_moe(enc, visit, ps, has_msgs, dm,
				                     at(scratch_.split_ffn_in, row_off));
				encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.hidden, row_off),
				            nd_i);
				post_dm = dm;
				if (i + 1u == count) {
					mm(enc, at(scratch_.split_ffn_in), n_tokens, lw.router,
					   scratch_.router_logits);
					encode_router(enc, lw, n_tokens, /*fold_down_scale=*/false);
					if (!wire_f32 && shared_mtl != nil) {
						CastWireParams cp{};
						cp.half_offset =
							static_cast<uint64_t>(in_offset >> 1);
						cp.count = static_cast<uint32_t>(nd);
						cp.pad = 0u;
						[enc setComputePipelineState:pso_pack_f16_];
						[enc setBuffer:scratch_.split_ffn_in
							 offset:0
							atIndex:0];
						[enc setBuffer:shared_mtl offset:0 atIndex:1];
						[enc setBytes:&cp length:sizeof(cp) atIndex:2];
						dispatch_1d(enc, pso_pack_f16_, cp.count);
					}
				}
				[enc endEncoding];
				if (enc_err_ != 0) {
					rc = enc_err_;
					enc_err_ = 0;
					return rc;
				}
				if (i + 1u == count) {
					if (wire_f32 && shared_mtl != nil) {
						id<MTLBlitCommandEncoder> blit =
							[cb blitCommandEncoder];
						if (blit == nil)
							return -ENOMEM;
						[blit copyFromBuffer:scratch_.split_ffn_in
							     sourceOffset:0u
								 toBuffer:shared_mtl
							destinationOffset:static_cast<NSUInteger>(
										  in_offset)
								     size:static_cast<NSUInteger>(
										  in_bytes)];
						[blit endEncoding];
					}
					rc = commit_and_wait(cb);
					if (rc != 0)
						return rc;
				} else {
					[cb commit];
					track_cb(cb);
				}
			}
		}
	} else {
		@autoreleasepool {
			rt_.residency().commit_if_dirty();
			id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
			id<MTLComputeCommandEncoder> enc =
				(cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil)
				return -ENOMEM;

			for (uint32_t i = 0u; i < count && rc == 0; i++) {
				const Pass &ps = passes[i];
				const size_t nd_i = static_cast<size_t>(ps.n) * d;
				const size_t row_off = f32_bytes(static_cast<size_t>(ps.row0) * d);
				DepthMeta dm = depth_;
				cur_ = 0u;
				encode_copy(enc, at(scratch_.hidden, row_off), at(scratch_.x[cur_]),
				            nd_i);
				bool has_msgs = false;
				rc = encode_prepare_visit_boundary(enc, visit, ps, dm, has_msgs);
				if (rc != 0)
					break;
				encode_visit_pre_moe(enc, visit, ps, has_msgs, dm,
				                     at(scratch_.split_ffn_in, row_off));
				encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.hidden, row_off),
				            nd_i);
				post_dm = dm;
			}

			if (rc == 0) {
				mm(enc, at(scratch_.split_ffn_in), n_tokens, lw.router,
				   scratch_.router_logits);
				/* Leave router weights unscaled for wire parity with Inkling2CpuBackend. */
				encode_router(enc, lw, n_tokens, /*fold_down_scale=*/false);
				if (!wire_f32 && shared_mtl != nil) {
					CastWireParams cp{};
					cp.half_offset = static_cast<uint64_t>(in_offset >> 1);
					cp.count = static_cast<uint32_t>(nd);
					cp.pad = 0u;
					[enc setComputePipelineState:pso_pack_f16_];
					[enc setBuffer:scratch_.split_ffn_in offset:0 atIndex:0];
					[enc setBuffer:shared_mtl offset:0 atIndex:1];
					[enc setBytes:&cp length:sizeof(cp) atIndex:2];
					dispatch_1d(enc, pso_pack_f16_, cp.count);
				}
			}

			[enc endEncoding];
			if (rc != 0 || enc_err_ != 0) {
				rc = rc != 0 ? rc : enc_err_;
				enc_err_ = 0;
				return rc;
			}

			if (wire_f32 && shared_mtl != nil) {
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				if (blit == nil)
					return -ENOMEM;
				[blit copyFromBuffer:scratch_.split_ffn_in
					     sourceOffset:0u
						 toBuffer:shared_mtl
					destinationOffset:static_cast<NSUInteger>(in_offset)
						     size:static_cast<NSUInteger>(in_bytes)];
				[blit endEncoding];
			}

			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
		}
	}

	depth_ = post_dm;
	depth_.visit_idx = visit;
	depth_.n_tokens = n_tokens;

	if (want_writes && lw.attn_res_nq == 0u) {
		const float *h_mid = static_cast<const float *>([scratch_.hidden contents]);
		const float *q_ptr = static_cast<const float *>([lw.ffn_res_query contents]);
		if (!is_batched) {
			if (scope_plan_ && scope_capture_ &&
			    (scope_plan_->flags & scope::kScopeCaptureWrites) != 0u &&
			    n_tokens > 0u) {
				std::vector<float> read_w;
				const size_t tok = static_cast<size_t>(n_tokens - 1u);
				const float *blk_ptr =
					static_cast<const float *>([scratch_.blk contents]) +
					tok * d;
				compute_ink2_mix_weights_cpu(blk_ptr, block_stride(), post_dm.nb,
				                             h_mid + tok * d, q_ptr, 1u, d, read_w);
				scope_record_reads(visit, read_w, *scope_plan_, *scope_capture_);
			}
		} else {
			const size_t lim =
				std::min<size_t>(n_tokens, std::min(scope_batch_plans_.size(),
			                                            scope_batch_captures_.size()));
			for (size_t i = 0u; i < lim; i++) {
				if (!scope_batch_plans_[i] || !scope_batch_captures_[i] ||
				    (scope_batch_plans_[i]->flags & scope::kScopeCaptureWrites) ==
				            0u)
					continue;
				std::vector<float> read_w;
				const float *blk_ptr =
					static_cast<const float *>([scratch_.blk contents]) + i * d;
				compute_ink2_mix_weights_cpu(blk_ptr, block_stride(), post_dm.nb,
				                             h_mid + i * d, q_ptr, 1u, d, read_w);
				scope_record_reads(visit, read_w, *scope_batch_plans_[i],
				                   *scope_batch_captures_[i]);
			}
		}
	}

	const auto *eids = static_cast<const int32_t *>([scratch_.expert_ids contents]);
	auto *ewts = static_cast<float *>([scratch_.expert_weights contents]);
	if (want_scope && scope_wants_routing(n_tokens, is_batched)) {
		if (!is_batched) {
			if (scope_plan_ && scope_capture_ && n_tokens > 0u)
				scope_record_routing(visit, eids, ewts, n_tokens - 1u, *scope_plan_,
				                     *scope_capture_);
		} else {
			const size_t lim =
				std::min<size_t>(n_tokens, std::min(scope_batch_plans_.size(),
			                                            scope_batch_captures_.size()));
			for (size_t i = 0u; i < lim; i++) {
				if (scope_batch_plans_[i] && scope_batch_captures_[i])
					scope_record_routing(
						visit, eids, ewts, static_cast<uint32_t>(i),
						*scope_batch_plans_[i], *scope_batch_captures_[i]);
			}
		}
	}
	uint32_t remote_active = 0u;
	for (size_t i = 0u; i < total_tk; i++) {
		const int32_t eid = eids[i];
		if (eid >= 0 && static_cast<uint32_t>(eid) >= remote_exp_start &&
		    static_cast<uint32_t>(eid) < remote_exp_end)
			remote_active++;
	}

	if (remote_active > 0u) {
		auto *base = static_cast<uint8_t *>(info.cpu_ptr);
		if (shared_mtl == nil) {
			write_floats_wire(
				base + in_offset,
				static_cast<const float *>([scratch_.split_ffn_in contents]), nd,
				wire_f32);
		}
		MoeRouteHeader hdr{};
		hdr.n_tokens = n_tokens;
		hdr.top_k = top_k;
		hdr.n_active_remote = remote_active;
		hdr.reserved = 0u;
		uint8_t *rp = base + route_offset;
		std::memcpy(rp, &hdr, sizeof(hdr));
		rp += sizeof(hdr);
		std::memcpy(rp, eids, total_tk * sizeof(int32_t));
		rp += total_tk * sizeof(int32_t);
		std::memcpy(rp, ewts, total_tk * sizeof(float));
	}

	/* Fold per-expert down_scale into scratch_.expert_weights for local experts. */
	for (size_t i = 0u; i < total_tk; i++) {
		const int32_t eid = eids[i];
		if (eid >= 0 && static_cast<size_t>(eid) < lw.host_down_scale.size())
			ewts[i] *= lw.host_down_scale[static_cast<size_t>(eid)];
	}

	*out_remote_active = remote_active;
	n_hidden_ = n_tokens;
	split_visit_ = visit;
	split_n_tokens_ = n_tokens;
	split_batched_ = is_batched;
	split_slot_id_ = slot_id;
	split_pos_ = is_batched ? 0u : passes[0].pos;
	if (is_batched && batch_items)
		split_batch_items_.assign(batch_items, batch_items + n_tokens);
	else
		split_batch_items_.clear();
	return 0;
}

} /* namespace inkling2_metal_detail */

} /* namespace cinder */
