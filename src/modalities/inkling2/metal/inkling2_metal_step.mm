/*
 * Cinder: modalities/inkling2/metal/inkling2_metal_step.mm
 */

#include "modalities/inkling2/metal/internal/inkling2_metal_impl.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder
{
namespace inkling2_metal_detail
{

int Inkling2MetalBackend::run_layer_range_slot(uint32_t layer_start, uint32_t layer_end,
                                               uint32_t slot_id, uint32_t pos, uint32_t n_tokens)
{
	if (layer_start == layer_end)
		return 0;
	uint32_t v_start = 0u, v_end = 0u;
	int rc = resolve_visit_range(layer_start, layer_end, v_start, v_end);
	if (rc != 0)
		return rc;
	if (slot_id >= slots_.size() || n_tokens == 0u || n_tokens > n_hidden_)
		return -EINVAL;
	if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	if (v_start > 0u && (depth_.visit_idx != v_start || depth_.n_tokens != n_tokens))
		return -EINVAL;
	if (kv_.range_has_pool_visit(v_start, v_end)) {
		rc = kv_.ensure_writable(slot_id, pos, n_tokens);
		if (rc != 0)
			return rc;
	}

	Pass pass;
	pass.slot = slot_id;
	pass.pos = pos;
	pass.n = n_tokens;
	pass.row0 = 0u;
	return run_visit_range_passes(&pass, 1u, v_start, v_end, n_tokens, /*is_batched=*/false);
}

int Inkling2MetalBackend::run_layer_range_batched(uint32_t layer_start, uint32_t layer_end,
                                                  const BatchItem *items, uint32_t n_items)
{
	if (n_items == 0u || layer_start == layer_end)
		return 0;
	uint32_t v_start = 0u, v_end = 0u;
	int rc = resolve_visit_range(layer_start, layer_end, v_start, v_end);
	if (rc != 0)
		return rc;
	rc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
	if (rc != 0)
		return rc;
	if (n_items > n_hidden_ || slots_.empty())
		return -EINVAL;
	if (v_start > 0u && (depth_.visit_idx != v_start || depth_.n_tokens != n_items))
		return -EINVAL;
	if (kv_.range_has_pool_visit(v_start, v_end)) {
		rc = kv_.ensure_writable_batch(items, n_items);
		if (rc != 0)
			return rc;
	}

	Pass passes[kMaxBatchSlots];
	for (uint32_t i = 0u; i < n_items; i++) {
		passes[i].slot = items[i].slot_id;
		passes[i].pos = items[i].pos;
		passes[i].n = 1u;
		passes[i].row0 = i;
	}
	return run_visit_range_passes(passes, n_items, v_start, v_end, n_items,
	                              /*is_batched=*/true);
}

int Inkling2MetalBackend::run_visit_range_passes(const Pass *passes, uint32_t count,
                                                 uint32_t v_start, uint32_t v_end,
                                                 uint32_t total_tokens, bool is_batched)
{
	const uint32_t d = cfg_.d_model;
	DepthMeta init_dm{};
	if (v_start > 0u) {
		init_dm = depth_;
	} else {
		init_dm.visit_idx = 0u;
		init_dm.n_tokens = total_tokens;
	}
	if (kv_.range_has_pool_visit(v_start, v_end)) {
		const int src = sync_block_tables();
		if (src != 0)
			return src;
	}

	const bool want_scope = scope_active_for_step(total_tokens, is_batched);
	PackedSteerMap packed_steer;
	if (!want_scope) {
		int rc = prepare_steer_staging(v_start, v_end, passes, count, is_batched,
		                               packed_steer);
		if (rc != 0)
			return rc;
		DepthMeta final_dm = init_dm;
		@autoreleasepool {
			rt_.residency().commit_if_dirty();
			id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
			id<MTLComputeCommandEncoder> enc =
				(cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil)
				return -ENOMEM;

			for (uint32_t i = 0u; i < count && rc == 0; i++) {
				const Pass &ps = passes[i];
				const size_t nd = static_cast<size_t>(ps.n) * d;
				const size_t row_off = f32_bytes(static_cast<size_t>(ps.row0) * d);
				DepthMeta dm = init_dm;
				cur_ = 0u;
				encode_copy(enc, at(scratch_.hidden, row_off), at(scratch_.x[cur_]),
				            nd);
				for (uint32_t v = v_start; v < v_end; v++) {
					bool has_msgs = false;
					rc = encode_prepare_visit_boundary(enc, v, ps, dm,
					                                   has_msgs);
					if (rc != 0)
						break;
					encode_visit(enc, v, ps, has_msgs, dm);
					if (!packed_steer.empty()) {
						encode_scope_steering(enc, scratch_.x[cur_], v, ps,
						                      is_batched ? i : 0u,
						                      is_batched, packed_steer);
					}
				}
				if (rc == 0) {
					encode_copy(enc, at(scratch_.x[cur_]),
					            at(scratch_.hidden, row_off), nd);
					final_dm = dm;
				}
			}
			[enc endEncoding];
			if (rc != 0 || enc_err_ != 0) {
				rc = rc != 0 ? rc : enc_err_;
				enc_err_ = 0;
				return rc;
			}
			[cb commit];
			track_cb(cb);
		}
		final_dm.visit_idx = v_end;
		final_dm.n_tokens = total_tokens;
		prune_dead_loop_state(final_dm, v_end);
		depth_ = final_dm;
		n_hidden_ = total_tokens;
		clear_split_state();
		return 0;
	}

	scope_prepare_step(total_tokens, is_batched);
	int rc = sync();
	if (rc != 0)
		return rc;
	rc = prepare_steer_staging(v_start, v_end, passes, count, is_batched, packed_steer);
	if (rc != 0)
		return rc;
	DepthMeta final_dm = init_dm;
	for (uint32_t i = 0u; i < count && rc == 0; i++) {
		const Pass &ps = passes[i];
		const size_t nd = static_cast<size_t>(ps.n) * d;
		const size_t row_off = f32_bytes(static_cast<size_t>(ps.row0) * d);
		DepthMeta dm = init_dm;
		cur_ = 0u;

		const scope::ScopePlan *bplan = nullptr;
		scope::ScopeStepCapture *bcap = nullptr;
		if (!is_batched) {
			bplan = scope_plan_;
			bcap = scope_capture_;
		} else if (i < scope_batch_plans_.size() && i < scope_batch_captures_.size()) {
			bplan = scope_batch_plans_[i];
			bcap = scope_batch_captures_[i];
		}
		const bool item_scope = (bplan != nullptr && bcap != nullptr &&
		                         (bplan->flags & kInk2ScopeCaptureMask) != 0u && ps.n > 0u);
		if (!item_scope) {
			@autoreleasepool {
				rt_.residency().commit_if_dirty();
				id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;
				encode_copy(enc, at(scratch_.hidden, row_off), at(scratch_.x[cur_]),
				            nd);
				for (uint32_t v = v_start; v < v_end; v++) {
					bool has_msgs = false;
					rc = encode_prepare_visit_boundary(enc, v, ps, dm,
					                                   has_msgs);
					if (rc != 0)
						break;
					encode_visit(enc, v, ps, has_msgs, dm);
					if (!packed_steer.empty()) {
						encode_scope_steering(enc, scratch_.x[cur_], v, ps,
						                      is_batched ? i : 0u,
						                      is_batched, packed_steer);
					}
				}
				if (rc == 0)
					encode_copy(enc, at(scratch_.x[cur_]),
					            at(scratch_.hidden, row_off), nd);
				[enc endEncoding];
				if (rc != 0 || enc_err_ != 0) {
					rc = rc != 0 ? rc : enc_err_;
					enc_err_ = 0;
					return rc;
				}
				[cb commit];
				track_cb(cb);
			}
			final_dm = dm;
			continue;
		}

		const bool item_writes = (bplan->flags & scope::kScopeCaptureWrites) != 0u;
		const bool item_route = (bplan->flags & scope::kScopeCaptureRouting) != 0u &&
		                        cfg_.is_moe() && cfg_.n_experts_used > 0u;
		const bool item_lens = (bplan->flags & scope::kScopeCaptureLens) != 0u;
		std::vector<float> h_before;

		for (uint32_t v = v_start; v < v_end; v++) {
			const LayerGpu &lw = layers_[schedule_[v].layer];
			bool has_msgs = false;

			@autoreleasepool {
				rt_.residency().commit_if_dirty();
				id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;
				if (v == v_start)
					encode_copy(enc, at(scratch_.hidden, row_off),
					            at(scratch_.x[cur_]), nd);
				rc = encode_prepare_visit_boundary(enc, v, ps, dm, has_msgs);
				if (rc != 0) {
					[enc endEncoding];
					return rc;
				}
				if (item_writes) {
					[enc endEncoding];
					if (enc_err_ != 0) {
						rc = enc_err_;
						enc_err_ = 0;
						return rc;
					}
					rc = commit_and_wait(cb);
					if (rc != 0)
						return rc;

					const size_t t_off = static_cast<size_t>(ps.n - 1u) * d;
					const float *x_ptr = static_cast<const float *>(
								     [scratch_.x[cur_] contents]) +
					                     t_off;
					h_before.assign(x_ptr, x_ptr + d);
					if (lw.attn_res_nq > 0u) {
						std::vector<float> read_w;
						const float *blk_ptr =
							static_cast<const float *>(
								[scratch_.blk contents]) +
							static_cast<size_t>(ps.row0 + ps.n - 1u) *
								d;
						const float *q_ptr = static_cast<const float *>(
							[lw.attn_res_query contents]);
						compute_ink2_mix_weights_cpu(
							blk_ptr, block_stride(), dm.nb, x_ptr,
							q_ptr, lw.attn_res_nq, d, read_w);
						scope_record_reads(v, read_w, *bplan, *bcap);
					}
				} else {
					/* Keep boundary prep inside the visit CB below. */
					[enc endEncoding];
					if (enc_err_ != 0) {
						rc = enc_err_;
						enc_err_ = 0;
						return rc;
					}
					[cb commit];
					track_cb(cb);
				}
			}

			uint32_t x_mid_idx = cur_;
			if (item_route) {
				@autoreleasepool {
					rt_.residency().commit_if_dirty();
					id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
					id<MTLComputeCommandEncoder> enc =
						(cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					encode_visit_pre_moe(enc, v, ps, has_msgs, dm,
					                     at(scratch_.in_buf));
					x_mid_idx = cur_;
					mm(enc, at(scratch_.in_buf), ps.n, lw.router,
					   scratch_.router_logits);
					encode_router(enc, lw, ps.n, /*fold_down_scale=*/false);
					[enc endEncoding];
					if (enc_err_ != 0) {
						rc = enc_err_;
						enc_err_ = 0;
						return rc;
					}
					rc = commit_and_wait(cb);
					if (rc != 0)
						return rc;
				}

				const auto *eids = static_cast<const int32_t *>(
					[scratch_.expert_ids contents]);
				auto *ewts =
					static_cast<float *>([scratch_.expert_weights contents]);
				scope_record_routing(v, eids, ewts, ps.n - 1u, *bplan, *bcap);
				const size_t total_tk =
					static_cast<size_t>(ps.n) * cfg_.n_experts_used;
				for (size_t tk = 0u; tk < total_tk; tk++) {
					const int32_t eid = eids[tk];
					if (eid >= 0 &&
					    static_cast<size_t>(eid) < lw.host_down_scale.size())
						ewts[tk] *= lw.host_down_scale[static_cast<size_t>(
							eid)];
				}

				@autoreleasepool {
					rt_.residency().commit_if_dirty();
					id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
					id<MTLComputeCommandEncoder> enc =
						(cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					encode_visit_post_moe(enc, v, ps, x_mid_idx);
					if (!packed_steer.empty()) {
						encode_scope_steering(enc, scratch_.x[cur_], v, ps,
						                      is_batched ? i : 0u,
						                      is_batched, packed_steer);
					}
					if (v + 1u == v_end)
						encode_copy(enc, at(scratch_.x[cur_]),
						            at(scratch_.hidden, row_off), nd);
					[enc endEncoding];
					if (enc_err_ != 0) {
						rc = enc_err_;
						enc_err_ = 0;
						return rc;
					}
					if (item_writes || item_lens) {
						rc = commit_and_wait(cb);
						if (rc != 0)
							return rc;
					} else {
						[cb commit];
						track_cb(cb);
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
					encode_visit_pre_moe(enc, v, ps, has_msgs, dm,
					                     at(scratch_.in_buf));
					x_mid_idx = cur_;
					mm(enc, at(scratch_.in_buf), ps.n, lw.router,
					   scratch_.router_logits);
					encode_router(enc, lw, ps.n, /*fold_down_scale=*/true);
					encode_visit_post_moe(enc, v, ps, x_mid_idx);
					if (!packed_steer.empty()) {
						encode_scope_steering(enc, scratch_.x[cur_], v, ps,
						                      is_batched ? i : 0u,
						                      is_batched, packed_steer);
					}
					if (v + 1u == v_end)
						encode_copy(enc, at(scratch_.x[cur_]),
						            at(scratch_.hidden, row_off), nd);
					[enc endEncoding];
					if (enc_err_ != 0) {
						rc = enc_err_;
						enc_err_ = 0;
						return rc;
					}
					if (item_writes || item_lens) {
						rc = commit_and_wait(cb);
						if (rc != 0)
							return rc;
					} else {
						[cb commit];
						track_cb(cb);
					}
				}
			}

			if (item_writes || item_lens) {
				const size_t t_off = static_cast<size_t>(ps.n - 1u) * d;
				if (item_writes && lw.attn_res_nq == 0u) {
					std::vector<float> read_w;
					const float *blk_ptr =
						static_cast<const float *>(
							[scratch_.blk contents]) +
						static_cast<size_t>(ps.row0 + ps.n - 1u) * d;
					const float *x_mid_ptr =
						static_cast<const float *>(
							[scratch_.x[x_mid_idx] contents]) +
						t_off;
					const float *q_ptr = static_cast<const float *>(
						[lw.ffn_res_query contents]);
					compute_ink2_mix_weights_cpu(blk_ptr, block_stride(), dm.nb,
					                             x_mid_ptr, q_ptr, 1u, d,
					                             read_w);
					scope_record_reads(v, read_w, *bplan, *bcap);
				}
				const float *x_after =
					static_cast<const float *>([scratch_.x[cur_] contents]) +
					t_off;
				scope_record_writes_and_lens(
					v, h_before.empty() ? nullptr : h_before.data(), x_after,
					*bplan, *bcap);
			}
		}
		final_dm = dm;
	}

	final_dm.visit_idx = v_end;
	final_dm.n_tokens = total_tokens;
	prune_dead_loop_state(final_dm, v_end);
	depth_ = final_dm;
	n_hidden_ = total_tokens;
	clear_split_state();
	return 0;
}

} /* namespace inkling2_metal_detail */

} /* namespace cinder */
