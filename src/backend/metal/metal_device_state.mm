/*
 * Cinder: backend/metal/metal_device_state.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend_state_coordinator.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/metal_residency.h"
#include "backend/metal/metal_runtime.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "backend/common/kv_block_pool.h"
#include "core/kv_types.h"
#include "core/model_config.h"
#include "core/rope_math.h"

namespace cinder::metal_internal
{

bool MetalBackend::has_any_recurrent_state() const
{
	return has_any_linear_ || has_any_mamba2_ || has_any_shortconv_;
}

int MetalBackend::copy_recurrent_states(bool to_snapshot)
{
	if (states_.size() != layers_.size())
		return -EINVAL;
	if (!has_any_recurrent_state() && !has_any_kda_ && !has_any_ple_)
		return 0;

	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		if (blit == nil)
			return -ENOMEM;

		for (size_t idx = 0; idx < layers_.size(); idx++) {
			auto &st = states_[idx];
			if (st.conv_bytes > 0u && st.conv_state != nil &&
			    st.snap_conv_state != nil) {
				id<MTLBuffer> src =
					to_snapshot ? st.conv_state : st.snap_conv_state;
				id<MTLBuffer> dst =
					to_snapshot ? st.snap_conv_state : st.conv_state;
				[blit copyFromBuffer:src
					     sourceOffset:0u
						 toBuffer:dst
					destinationOffset:0u
						     size:static_cast<NSUInteger>(st.conv_bytes)];
			}
			if (st.s_bytes > 0u && st.delta_s != nil && st.snap_delta_s != nil) {
				id<MTLBuffer> src = to_snapshot ? st.delta_s : st.snap_delta_s;
				id<MTLBuffer> dst = to_snapshot ? st.snap_delta_s : st.delta_s;
				[blit copyFromBuffer:src
					     sourceOffset:0u
						 toBuffer:dst
					destinationOffset:0u
						     size:static_cast<NSUInteger>(st.s_bytes)];
			}
			if (st.ple_conv_bytes > 0u && st.ple_conv_state != nil &&
			    st.snap_ple_conv_state != nil) {
				id<MTLBuffer> src =
					to_snapshot ? st.ple_conv_state : st.snap_ple_conv_state;
				id<MTLBuffer> dst =
					to_snapshot ? st.snap_ple_conv_state : st.ple_conv_state;
				[blit copyFromBuffer:src
					     sourceOffset:0u
						 toBuffer:dst
					destinationOffset:0u
						     size:static_cast<NSUInteger>(
								  st.ple_conv_bytes)];
			}
			if (!to_snapshot) {
				st.hist_ssm_cursor = 0u;
				st.hist_ple_cursor = 0u;
			}
		}

		[blit endEncoding];
		commit_cb(cb);
	}
	return 0;
}

int MetalBackend::alloc_device_state(const DeviceStateAllocPlan &plan,
                                     const KvBlockPool &initial_pool)
{
	if (cfg_.uses_mla() && !experts_only_ && kv_type_is_rotated(plan.kv_type_k) &&
	    ((cfg_.mla.kv_lora_rank % 32u) != 0u || (cfg_.mla.rope_dim() % 32u) != 0u))
		return -ENOTSUP;
	uint32_t splitk_cap_items = 0u;
	size_t splitk_o_bytes = 0u;
	size_t splitk_ml_bytes = 0u;
	uint32_t mla_splitk_cap_hs = 0u;
	/*
	 * Absorbed MLA attention needs split-K partial scratch wherever it runs: over the paged trunk cache
	 * and, for the embedded MTP block, over its contiguous cache. A standalone MTP-only slice owns no
	 * trunk layers (so no paged cache) and still allocates it.
	 */
	const bool mla_scratch = cfg_.uses_mla() && (plan.has_paged_kv || mtp_.loaded);
	if (mla_scratch) {
		/* One kv_lora row per (item, head, split): a full chunk of items unsplit, or ~2 * kMetalTargetWg splits. */
		uint64_t hs = 0u, sk_o = 0u, sk_ml = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(kMlaAbsorbChunk),
		                           static_cast<uint64_t>(cfg_.n_heads), &hs))
			return -EINVAL;
		hs = std::max<uint64_t>(hs, 2ULL * kMetalTargetWg);
		if (hs > std::numeric_limits<uint32_t>::max() ||
		    __builtin_mul_overflow(
			    hs, static_cast<uint64_t>(cfg_.mla.kv_lora_rank) * sizeof(float),
			    &sk_o) ||
		    __builtin_mul_overflow(hs, 2ULL * sizeof(float), &sk_ml) ||
		    sk_o > std::numeric_limits<size_t>::max() ||
		    sk_ml > std::numeric_limits<size_t>::max())
			return -EINVAL;
		mla_splitk_cap_hs = static_cast<uint32_t>(hs);
		splitk_o_bytes = static_cast<size_t>(sk_o);
		splitk_ml_bytes = static_cast<size_t>(sk_ml);
	} else if (plan.has_paged_kv || plan.has_swa_ring) {
		const uint32_t nh_safe = std::max<uint32_t>(1u, cfg_.n_heads);
		splitk_cap_items =
			std::max(plan.max_slots, (kMetalTargetWg + nh_safe - 1u) / nh_safe);
		uint64_t sk_base = 0u, sk_o = 0u, sk_ml = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(splitk_cap_items),
		                           static_cast<uint64_t>(cfg_.n_heads), &sk_base) ||
		    __builtin_mul_overflow(sk_base, static_cast<uint64_t>(kMaxSplitK), &sk_base) ||
		    __builtin_mul_overflow(
			    sk_base, static_cast<uint64_t>(cfg_.max_head_dim()) * sizeof(float),
			    &sk_o) ||
		    __builtin_mul_overflow(sk_base, 2ULL * sizeof(float), &sk_ml) ||
		    sk_o > std::numeric_limits<size_t>::max() ||
		    sk_ml > std::numeric_limits<size_t>::max())
			return -EINVAL;
		splitk_o_bytes = static_cast<size_t>(sk_o);
		splitk_ml_bytes = static_cast<size_t>(sk_ml);
	}

	(void)sync();

	const bool prev_rec_hist = rec_history_enabled_;
	const uint32_t prev_rec_slots = rec_history_max_slots_;

	@autoreleasepool {
		clear_state();
		max_seq_len_ = plan.max_seq_len;
		max_slots_ = plan.max_slots;
		slot_mrope_delta_.assign(plan.max_slots, 0);

		if (plan.has_paged_kv) {
			const size_t bt_bytes = initial_pool.block_table_count() * sizeof(uint32_t);
			block_table_buf_ = alloc_shared_buf(bt_bytes);
			if (block_table_buf_ == nil) {
				clear_state();
				return -ENOMEM;
			}
			if (bt_bytes > 0u) {
				std::memcpy([block_table_buf_ contents],
				            initial_pool.block_table_data(), bt_bytes);
			}
		}
		if (plan.has_paged_kv || plan.has_swa_ring || mla_scratch) {
			splitk_o_buf_ = alloc_zero_buf(splitk_o_bytes);
			splitk_ml_buf_ = alloc_zero_buf(splitk_ml_bytes);
			if (splitk_o_buf_ == nil || splitk_ml_buf_ == nil) {
				clear_state();
				return -ENOMEM;
			}
			splitk_cap_items_ = splitk_cap_items;
			mla_splitk_cap_hs_ = mla_splitk_cap_hs;
		}

		if (cfg_.has_ple() && !experts_only_) {
			const int32_t fill_tok =
				(cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
			ple_token_history_slots_.assign(
				max_slots_, std::vector<int32_t>(max_seq_len_, fill_tok));
		}

		states_.resize(layers_.size());
		if (!experts_only_) {
			for (size_t idx = 0; idx < layers_.size(); idx++) {
				const uint32_t gl = layer_start_ + static_cast<uint32_t>(idx);
				const bool owns_kv = cfg_.layer_owns_kv(gl);
				const uint32_t ring_blocks =
					(owns_kv && idx < plan.layer_swa_ring_blocks.size())
						? plan.layer_swa_ring_blocks[idx]
						: 0u;
				const bool ring =
					ring_blocks > 0u && layer_kind_has_kv(layers_[idx].kind);
				const size_t k_bytes = owns_kv ? (ring ? plan.layer_swa_k_bytes[idx]
				                                       : plan.k_pool_bytes)
				                               : 0u;
				const size_t v_bytes = owns_kv ? (ring ? plan.layer_swa_v_bytes[idx]
				                                       : plan.v_pool_bytes)
				                               : 0u;
				int rc = alloc_layer_state(layers_[idx], states_[idx], max_seq_len_,
				                           max_slots_,
				                           /*is_paged=*/true, k_bytes, v_bytes,
				                           plan.live_state_format);
				if (rc != 0) {
					clear_state();
					return rc;
				}
				states_[idx].ring_blocks = ring_blocks;
				states_[idx].kv_cap_blocks =
					(owns_kv && !ring && plan.has_paged_kv &&
				         layer_kind_has_kv(layers_[idx].kind))
						? plan.num_blocks
						: 0u;
				states_[idx].sliding_window =
					ring ? cfg_.layer_sliding_window(gl) : 0u;
				states_[idx].rope_local = rope_uses_local_table(cfg_, gl);
			}
		}

		if (mtp_.loaded) {
			int rc = alloc_layer_state(mtp_.layer, mtp_state_, max_seq_len_, 1u,
			                           /*is_paged=*/false, 0u, 0u,
			                           plan.live_state_format);
			if (rc != 0) {
				clear_state();
				return rc;
			}
		}
	}

	if (prev_rec_hist && prev_rec_slots > 0u) {
		int hrc = set_recurrent_history_mode(true, prev_rec_slots);
		if (hrc != 0) {
			clear_state();
			return hrc;
		}
	}

	return 0;
}

int MetalBackend::grow_kv_pool(uint32_t new_num_blocks, size_t new_k_pool_bytes,
                               size_t new_v_pool_bytes)
{
	if (experts_only_)
		return 0;
	const uint64_t max_buf = max_buffer_length();
	if (max_buf > 0u && (new_k_pool_bytes > max_buf || new_v_pool_bytes > max_buf))
		return -ENOMEM;

	int rc = sync();
	if (rc != 0)
		return rc;

	@autoreleasepool {
		for (auto &st : states_) {
			if (st.ring_blocks > 0u || st.k_pool == nil ||
			    st.kv_cap_blocks >= new_num_blocks)
				continue;
			if (new_k_pool_bytes < st.k_pool_bytes ||
			    (new_v_pool_bytes == 0u ? (st.v_pool != nil)
			                            : (new_v_pool_bytes < st.v_pool_bytes))) {
				rt_.residency().commit_if_dirty();
				return -EINVAL;
			}

			id<MTLBuffer> new_k = alloc_shared_buf(new_k_pool_bytes);
			id<MTLBuffer> new_v =
				(new_v_pool_bytes > 0u) ? alloc_shared_buf(new_v_pool_bytes) : nil;
			if (new_k == nil || (new_v_pool_bytes > 0u && new_v == nil)) {
				free_buf(new_k);
				free_buf(new_v);
				rt_.residency().commit_if_dirty();
				return -ENOMEM;
			}

			if (st.k_pool_bytes > 0u) {
				std::memcpy([new_k contents], [st.k_pool contents],
				            st.k_pool_bytes);
			}
			if (new_k_pool_bytes > st.k_pool_bytes) {
				std::memset(static_cast<uint8_t *>([new_k contents]) +
				                    st.k_pool_bytes,
				            0, new_k_pool_bytes - st.k_pool_bytes);
			}
			if (new_v != nil) {
				if (st.v_pool_bytes > 0u && st.v_pool != nil) {
					std::memcpy([new_v contents], [st.v_pool contents],
					            st.v_pool_bytes);
				}
				if (new_v_pool_bytes > st.v_pool_bytes) {
					std::memset(static_cast<uint8_t *>([new_v contents]) +
					                    st.v_pool_bytes,
					            0, new_v_pool_bytes - st.v_pool_bytes);
				}
			}

			free_buf(st.k_pool);
			st.k_pool = new_k;
			st.k_pool_bytes = new_k_pool_bytes;
			if (new_v != nil) {
				free_buf(st.v_pool);
				st.v_pool = new_v;
				st.v_pool_bytes = new_v_pool_bytes;
			}
			st.kv_cap_blocks = new_num_blocks;
		}
		rt_.residency().commit_if_dirty();
	}
	return 0;
}

void MetalBackend::reset_slot_non_kv(uint32_t slot_id, bool /*do_sync*/)
{
	(void)sync();
	@autoreleasepool {
		reset_slot_locked(slot_id);
	}
}

void MetalBackend::reset_all_non_kv()
{
	(void)sync();
	@autoreleasepool {
		for (uint32_t s = 0u; s < max_slots(); s++)
			reset_slot_locked(s);
	}
}

int MetalBackend::transfer_batch(const StateTransferBatch &batch)
{
	int rc = sync();
	if (rc != 0)
		return rc;
	if (batch.ops.empty())
		return 0;

	@autoreleasepool {
		bool has_qsa_repool = false;
		struct DsaRepool {
			size_t layer;
			bool mtp;
			uint32_t slot, t0, t1;
		};
		std::vector<DsaRepool> dsa_repool;
		for (const auto &op : batch.ops) {
			if (op.kind == StateTransferKind::KvRange) {
				if (op.layer_idx >= states_.size())
					return -EINVAL;
				auto &st = states_[op.layer_idx];
				const uint32_t op_nkvh =
					(op.n_kv_heads > 0u) ? op.n_kv_heads : batch.n_kv_heads;
				const size_t op_k_rb =
					(op.k_row_bytes > 0u) ? op.k_row_bytes : batch.k_row_bytes;
				const size_t op_v_rb =
					(op.k_row_bytes > 0u) ? op.v_row_bytes : batch.v_row_bytes;
				/* a latent (MLA) cache has no V pool: op_v_rb == 0 */
				if (st.k_pool == nil || (op_v_rb > 0u && st.v_pool == nil))
					return -EINVAL;
				auto *k_base = static_cast<uint8_t *>([st.k_pool contents]);
				auto *v_base =
					(st.v_pool != nil)
						? static_cast<uint8_t *>([st.v_pool contents])
						: nullptr;
				if (!k_base || (op_v_rb > 0u && !v_base))
					return -EIO;
				if (op.shared_info && op.shared_info->mtl_buffer) {
					id<MTLBuffer> sh = static_cast<id<MTLBuffer>>(
						op.shared_info->mtl_buffer);
					void *sb = [sh contents];
					if (!sb)
						return -EIO;
					const size_t k_bytes = static_cast<size_t>(op.n_tokens) *
					                       op_nkvh * op_k_rb;
					StateTransferOp mop = op;
					mop.host_k =
						static_cast<uint8_t *>(sb) + op.shared_byte_offset;
					mop.host_v = mop.host_k + k_bytes;
					transfer_kv_range_direct(batch, mop, k_base, v_base);
				} else {
					transfer_kv_range_direct(batch, op, k_base, v_base);
				}
			} else if (op.kind == StateTransferKind::AuxSlice) {
				if (op.bytes == 0u)
					continue;
				uint8_t *host_p = op.host_ptr;
				if (op.shared_info && op.shared_info->mtl_buffer) {
					id<MTLBuffer> sh = static_cast<id<MTLBuffer>>(
						op.shared_info->mtl_buffer);
					void *sb = [sh contents];
					if (!sb)
						return -EIO;
					host_p = static_cast<uint8_t *>(sb) + op.shared_byte_offset;
				}
				if (!host_p)
					return -EIO;

				uint8_t *dev_p = nullptr;
				if (op.aux_kind == StateAuxKind::MtpK) {
					if (mtp_state_.k_cache == nil)
						return -EINVAL;
					dev_p = static_cast<uint8_t *>(
						[mtp_state_.k_cache contents]);
				} else if (op.aux_kind == StateAuxKind::MtpV) {
					if (mtp_state_.v_cache == nil)
						return -EINVAL;
					dev_p = static_cast<uint8_t *>(
						[mtp_state_.v_cache contents]);
				} else if (op.aux_kind == StateAuxKind::MtpDsaIdx) {
					if (mtp_state_.dsa_idx == nil)
						return -EINVAL;
					dev_p = static_cast<uint8_t *>(
						[mtp_state_.dsa_idx contents]);
				} else {
					if (op.layer_idx >= states_.size())
						return -EINVAL;
					auto &st = states_[op.layer_idx];
					switch (op.aux_kind) {
					case StateAuxKind::QsaIdxK:
						if (st.idx_k_raw == nil)
							continue;
						dev_p = static_cast<uint8_t *>(
							slot_ptr(st.idx_k_raw, op.slot_id,
						                 st.idx_k_raw_bytes));
						break;
					case StateAuxKind::ConvState:
						if (st.conv_state == nil)
							continue;
						dev_p = static_cast<uint8_t *>(slot_ptr(
							st.conv_state, op.slot_id, st.conv_bytes));
						break;
					case StateAuxKind::DeltaS:
						if (st.delta_s == nil)
							continue;
						dev_p = static_cast<uint8_t *>(slot_ptr(
							st.delta_s, op.slot_id, st.s_bytes));
						break;
					case StateAuxKind::PleConv:
						if (st.ple_conv_state == nil)
							continue;
						dev_p = static_cast<uint8_t *>(
							slot_ptr(st.ple_conv_state, op.slot_id,
						                 st.ple_conv_bytes));
						break;
					case StateAuxKind::DsaIdx:
						if (st.dsa_idx == nil)
							continue;
						dev_p = static_cast<uint8_t *>(slot_ptr(
							st.dsa_idx, op.slot_id, st.dsa_idx_bytes));
						break;
					default:
						return -EINVAL;
					}
				}
				if (!dev_p)
					return -EIO;
				if (batch.is_read) {
					std::memcpy(host_p, dev_p + op.dev_byte_offset, op.bytes);
				} else {
					std::memcpy(dev_p + op.dev_byte_offset, host_p, op.bytes);
					/* Rewritten indexer rows invalidate the pooled keys derived from them. */
					if (op.aux_kind == StateAuxKind::DsaIdx ||
					    op.aux_kind == StateAuxKind::MtpDsaIdx) {
						const size_t row_bytes = static_cast<size_t>(2u) *
						                         cfg_.glm5.dsa.head_dim *
						                         sizeof(float);
						dsa_repool.push_back(
							{op.layer_idx,
						         op.aux_kind == StateAuxKind::MtpDsaIdx,
						         op.slot_id,
						         static_cast<uint32_t>(op.dev_byte_offset /
						                               row_bytes),
						         static_cast<uint32_t>(
								 (op.dev_byte_offset + op.bytes) /
								 row_bytes)});
					}
				}
			} else if (op.kind == StateTransferKind::QsaRepool) {
				has_qsa_repool = true;
			}
		}

		if (has_qsa_repool) {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;
			for (const auto &op : batch.ops) {
				if (op.kind != StateTransferKind::QsaRepool)
					continue;
				if (op.layer_idx >= layers_.size() ||
				    op.layer_idx >= states_.size()) {
					[enc endEncoding];
					return -EINVAL;
				}
				if (op.pool_end > op.pool_start) {
					encode_qsa_pool_range(enc, layers_[op.layer_idx],
					                      states_[op.layer_idx], op.pool_start,
					                      op.pool_end, op.slot_id);
				}
			}
			[enc endEncoding];
			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
		}

		if (!dsa_repool.empty()) {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;
			for (const DsaRepool &r : dsa_repool) {
				const MetalLayerWeights &lw = r.mtp ? mtp_.layer : layers_[r.layer];
				const MetalLayerState &st = r.mtp ? mtp_state_ : states_[r.layer];
				if (r.t1 > r.t0)
					encode_dsa_pool(
						enc, lw.dsa, st,
						SlotBatchSpec::single(r.slot, r.t0, r.t1 - r.t0));
			}
			[enc endEncoding];
			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
		}
	}
	return 0;
}

} /* namespace cinder::metal_internal */
