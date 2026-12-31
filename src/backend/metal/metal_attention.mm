/*
 * Cinder: backend/metal/metal_attention.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/common/backend_state_coordinator.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include "backend/common/kv_block_pool.h"
#include "core/engine_options.h"
#include "core/kv_types.h"
#include "core/model_config.h"
#include "core/prefill_kernels.h"

namespace cinder::metal_internal
{

/* 3D MRoPE for an explicit prefill chunk: pair i rotates by pending_mrope_buf_[t * 3 + axis_lut[i]]. */
void MetalBackend::encode_rope_mrope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> vec,
                                     uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim,
                                     uint32_t rotary_dim, id<MTLBuffer> inv_freq,
                                     float mscale) const
{
	if (rotary_dim < 2u || inv_freq == nil)
		return;
	RopeMropeParams rp{};
	rp.n_tokens = n_tokens;
	rp.n_heads = n_heads;
	rp.head_dim = head_dim;
	rp.rotary_dim = rotary_dim;
	rp.mscale = mscale;
	rp.rope_neox = cfg_.rope_neox ? 1u : 0u;
	[enc setComputePipelineState:pso_rope_mrope_];
	[enc setBuffer:vec offset:0 atIndex:0];
	[enc setBuffer:inv_freq offset:0 atIndex:1];
	[enc setBuffer:pending_mrope_buf_ offset:0 atIndex:2];
	[enc setBuffer:mrope_axis_lut_buf_ offset:0 atIndex:3];
	[enc setBytes:&rp length:sizeof(rp) atIndex:4];
	dispatch_1d(enc, pso_rope_mrope_, n_tokens * n_heads * (rotary_dim >> 1));
}

void MetalBackend::encode_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> vec,
                               uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim,
                               uint32_t rotary_dim, uint32_t pos, const uint32_t *batch_positions,
                               bool rope_neox, id<MTLBuffer> inv_freq, float mscale) const
{
	if (rotary_dim < 2u || inv_freq == nil)
		return;
	const uint32_t total = n_tokens * n_heads * (rotary_dim >> 1);
	RopeParams rp{};
	rp.n_tokens = n_tokens;
	rp.n_heads = n_heads;
	rp.head_dim = head_dim;
	rp.rotary_dim = rotary_dim;
	rp.pos = batch_positions ? 0u : pos;
	rp.mscale = mscale;
	rp.rope_neox = rope_neox ? 1u : 0u;

	if (batch_positions) {
		/* setBytes is capped at 4 KiB: dispatch 1024-token chunks over offset views of vec. */
		constexpr uint32_t kChunk = 1024u;
		[enc setComputePipelineState:pso_rope_batched_];
		[enc setBuffer:inv_freq offset:0 atIndex:2];
		for (uint32_t t0 = 0u; t0 < n_tokens; t0 += kChunk) {
			const uint32_t m = std::min(kChunk, n_tokens - t0);
			RopeParams crp = rp;
			crp.n_tokens = m;
			[enc setBuffer:vec
				 offset:static_cast<NSUInteger>(t0) * n_heads * head_dim *
					sizeof(float)
				atIndex:0];
			[enc setBytes:batch_positions + t0
				 length:static_cast<NSUInteger>(m) * sizeof(uint32_t)
				atIndex:1];
			[enc setBytes:&crp length:sizeof(crp) atIndex:3];
			dispatch_1d(enc, pso_rope_batched_, m * n_heads * (rotary_dim >> 1));
		}
	} else {
		[enc setComputePipelineState:pso_rope_];
		[enc setBuffer:vec offset:0 atIndex:0];
		[enc setBuffer:inv_freq offset:0 atIndex:1];
		[enc setBytes:&rp length:sizeof(rp) atIndex:2];
		dispatch_1d(enc, pso_rope_, total);
	}
}

bool MetalBackend::range_has_full_attn(uint32_t layer_start, uint32_t layer_end) const
{
	if (!state_coord_.has_paged_kv())
		return false;
	for (uint32_t l = layer_start; l < layer_end; l++) {
		const size_t idx = l - layer_start_;
		if (layer_kind_has_kv(layers_[idx].kind) && cfg_.layer_owns_kv(l) &&
		    state_coord_.layer_swa_ring_blocks(idx) == 0u)
			return true;
	}
	return false;
}

uint32_t MetalBackend::batched_n_tokens_for_guard(const SlotBatchSpec &spec)
{
	if (!spec.is_batched())
		return spec.n_tokens;
	if (spec.n_tokens == 0u)
		return 0u;
	uint32_t max_run = 1u;
	uint32_t cur_run = 1u;
	for (uint32_t i = 1u; i < spec.n_tokens; i++) {
		if (spec.batch_slot_ids[i] == spec.batch_slot_ids[i - 1u]) {
			cur_run++;
			if (cur_run > max_run)
				max_run = cur_run;
		} else {
			cur_run = 1u;
		}
	}
	return max_run;
}

/* Block table binding; pure-SWA models own no paged pool, so ring layers bind the dummy buffer. */
id<MTLBuffer> MetalBackend::bt_buf() const
{
	return (block_table_buf_ != nil) ? block_table_buf_ : dummy_buf_;
}

/* Rejects a prefill chunk whose span exceeds an owned SWA ring (checked before any KV write). */
int MetalBackend::validate_swa_ring_chunk(uint32_t layer_start, uint32_t layer_end,
                                          uint32_t n_tokens) const
{
	if (!state_coord_.has_swa_ring() || n_tokens == 0u || max_seq_len_ == 0u)
		return 0;
	const uint32_t max_blocks = KvBlockPool::blocks_for_tokens(max_seq_len_);
	for (uint32_t l = layer_start; l < layer_end; l++) {
		const size_t idx = l - layer_start_;
		if (idx >= states_.size())
			continue;
		const auto &st = states_[idx];
		if (st.ring_blocks == 0u || st.sliding_window == 0u || st.ring_blocks >= max_blocks)
			continue;
		if (KvBlockPool::swa_ring_blocks_for(st.sliding_window, max_seq_len_, n_tokens) >
		    st.ring_blocks)
			return -EINVAL;
	}
	return 0;
}

int MetalBackend::ensure_writable_spec_kv_blocks(const SlotBatchSpec &spec)
{
	if (!state_coord_.has_paged_kv() || spec.n_tokens == 0u)
		return 0;
	if (!spec.is_batched())
		return state_coord_.ensure_writable_slot_blocks(spec.slot_id, spec.pos,
		                                                spec.n_tokens);
	std::vector<BatchItem> items(spec.n_tokens);
	for (uint32_t i = 0u; i < spec.n_tokens; i++) {
		items[i].slot_id = spec.batch_slot_ids[i];
		items[i].pos = spec.batch_positions[i];
	}
	return state_coord_.ensure_writable_batch_blocks(items.data(), spec.n_tokens);
}

int MetalBackend::sync_block_tables()
{
	auto &pool = state_coord_.kv_pool();
	if (!state_coord_.has_paged_kv() || !pool.any_dirty())
		return 0;
	if (block_table_buf_ == nil)
		return -EINVAL;
	int rc = sync();
	if (rc != 0)
		return rc;
	auto *dst = static_cast<uint32_t *>([block_table_buf_ contents]);
	const uint32_t *src = pool.block_table_data();
	const uint32_t stride = pool.max_blocks_per_slot();
	for (uint32_t s = 0u; s < pool.max_slots(); s++) {
		uint32_t lo = 0u, hi = 0u;
		if (pool.slot_dirty_range(s, lo, hi)) {
			const size_t off = static_cast<size_t>(s) * stride + lo;
			std::memcpy(dst + off, src + off,
			            static_cast<size_t>(hi - lo) * sizeof(uint32_t));
		}
	}
	pool.clear_dirty();
	return 0;
}

uint32_t MetalBackend::choose_split_k(uint32_t max_seq, uint32_t n_heads, uint32_t n_items) const
{
	if (max_seq < kSplitKMinSeq || n_heads == 0u || n_items == 0u)
		return 1u;
	if (splitk_o_buf_ == nil || splitk_ml_buf_ == nil || n_items > splitk_cap_items_)
		return 1u;
	const uint64_t wg = static_cast<uint64_t>(n_heads) * n_items;
	if (wg >= kMetalTargetWg)
		return 1u;
	const uint32_t want = static_cast<uint32_t>((kMetalTargetWg + wg - 1u) / wg);
	const uint32_t by_seq = max_seq / 256u;
	const uint32_t raw = std::min(want, by_seq);
	return std::clamp(raw, 2u, kMaxSplitK);
}

void MetalBackend::encode_gqa_dense_attn(id<MTLComputeCommandEncoder> enc,
                                         const MetalLayerWeights &lw, const MetalLayerState &st,
                                         id<MTLBuffer> q_active, NSUInteger q_off,
                                         uint32_t n_tokens, uint32_t pos, uint32_t slot_id) const
{
	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = lw.n_kv_heads;
	const uint32_t hd = lw.head_dim;
	const NSUInteger kv_off = static_cast<NSUInteger>(slot_id) * st.kv_bytes;

	AttnParams ap{};
	ap.n_tokens = n_tokens;
	ap.n_heads = nh;
	ap.n_kv_heads = nkvh;
	ap.head_dim = hd;
	ap.pos = pos;
	ap.has_output_gate = lw.has_output_gate ? 1u : 0u;
	ap.scale = cfg_.effective_attn_scale();

	[enc setComputePipelineState:pso_gqa_attn_];
	[enc setBuffer:q_active offset:q_off atIndex:0];
	[enc setBuffer:st.k_cache offset:kv_off atIndex:1];
	[enc setBuffer:st.v_cache offset:kv_off atIndex:2];
	[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
		offset:(lw.has_output_gate ? q_off : 0u)atIndex:3];
	[enc setBuffer:attn_out_buf_ offset:q_off atIndex:4];
	[enc setBytes:&ap length:sizeof(ap) atIndex:5];
	const size_t tg_bytes = align16(4u * static_cast<size_t>(hd) * sizeof(float));
	[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
	[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

void MetalBackend::encode_gqa_paged_attn(id<MTLComputeCommandEncoder> enc,
                                         const MetalLayerWeights &lw, const MetalLayerState &st,
                                         id<MTLBuffer> q_active, NSUInteger q_off,
                                         const SlotBatchSpec &spec) const
{
	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = lw.n_kv_heads;
	const uint32_t hd = lw.head_dim;
	const uint32_t n_items = spec.n_tokens;
	const bool batched = spec.is_batched();
	const NSUInteger meta_bytes = static_cast<NSUInteger>(n_items) * sizeof(uint32_t);

	uint32_t max_seq = 0u;
	if (batched) {
		for (uint32_t i = 0u; i < n_items; i++)
			max_seq = std::max(max_seq, spec.batch_positions[i] + 1u);
	} else {
		max_seq = spec.pos + n_items;
	}
	const uint32_t eff_seq =
		(st.sliding_window > 0u) ? std::min(max_seq, st.sliding_window) : max_seq;
	const uint32_t n_splits = choose_split_k(eff_seq, nh, n_items);

	AttnPagedParams ap{};
	ap.n_items = n_items;
	ap.n_heads = nh;
	ap.n_kv_heads = nkvh;
	ap.head_dim = hd;
	ap.slot_id = batched ? 0u : spec.slot_id;
	ap.pos_base = batched ? 0u : spec.pos;
	ap.max_blocks_per_slot = state_coord_.kv_pool().max_blocks_per_slot();
	ap.kv_type_k = static_cast<uint32_t>(state_coord_.kv_type_k());
	ap.kv_type_v = static_cast<uint32_t>(state_coord_.kv_type_v());
	ap.k_row_bytes = static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_k(), hd));
	ap.v_row_bytes = static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_v(), hd));
	ap.has_output_gate = lw.has_output_gate ? 1u : 0u;
	ap.is_batched = batched ? 1u : 0u;
	ap.n_splits = n_splits;
	ap.scale = cfg_.effective_attn_scale();
	ap.attn_logit_softcap = cfg_.attn_logit_softcap;
	ap.sliding_window = st.sliding_window;
	ap.ring_blocks = st.ring_blocks;
	ap.has_attn_sinks = (lw.attn_sinks != nil) ? 1u : 0u;
	ap.swa_is_chunked = cfg_.swa_is_chunked ? 1u : 0u;
	const bool use_bidir = !batched && st.sliding_window > 0u &&
	                       pending_bidir_tokens_ == n_items && pending_bidir_buf_ != nil;
	ap.has_bidir_mask = use_bidir ? 1u : 0u;
	id<MTLBuffer> sinks_buf = (lw.attn_sinks != nil) ? lw.attn_sinks : dummy_buf_;
	id<MTLBuffer> bidir_buf = use_bidir ? pending_bidir_buf_ : dummy_buf_;

	const size_t tg_bytes = align16(4u * static_cast<size_t>(hd) * sizeof(float));

	/* Tiled paged FlashAttention (Metal 4 MPP on Apple10 or Metal 3.1 MMA) for single-sequence
	 * prefill. Static threadgroup memory only: no setThreadgroupMemoryLength. */
	if (matmul_path_ != MatmulPath::Scalar &&
	    flash_attn_prefill_eligible(n_items, hd, batched)) {
		const bool use_mpp = has_metal4_flash_attn_ && (matmul_path_ == MatmulPath::Mpp ||
		                                                matmul_path_ == MatmulPath::Auto);
		if (use_mpp) {
			id<MTLBuffer> sk_o = nil;
			id<MTLBuffer> sk_ml = nil;
			uint64_t sk_cap_item_splits = 0u;
			const uint64_t decode_cap =
				(splitk_o_buf_ != nil && splitk_ml_buf_ != nil)
					? (static_cast<uint64_t>(splitk_cap_items_) *
			                   static_cast<uint64_t>(kMaxSplitK))
					: 0ull;
			const uint64_t flash_cap =
				(flash_splitk_o_buf_ != nil && flash_splitk_ml_buf_ != nil &&
			         flash_splitk_head_dim_ >= hd)
					? static_cast<uint64_t>(flash_splitk_cap_item_splits_)
					: 0ull;
			if (flash_cap > 0ull && flash_cap >= decode_cap) {
				sk_o = flash_splitk_o_buf_;
				sk_ml = flash_splitk_ml_buf_;
				sk_cap_item_splits = flash_cap;
			} else if (decode_cap > 0ull) {
				sk_o = splitk_o_buf_;
				sk_ml = splitk_ml_buf_;
				sk_cap_item_splits = decode_cap;
			}
			const uint32_t max_splits_by_buf =
				(sk_o != nil && sk_ml != nil && n_items > 0u)
					? static_cast<uint32_t>(std::min<uint64_t>(
						  sk_cap_item_splits /
							  static_cast<uint64_t>(n_items),
						  static_cast<uint64_t>(kMaxSplitK)))
					: 0u;
			const uint32_t flash_splits =
				choose_flash_split_k(eff_seq, nh, n_items, 32u, kMetalTargetWg,
			                             max_splits_by_buf, kMaxSplitK);
			if (flash_splits >= 2u) {
				ap.n_splits = flash_splits;
				id<MTLComputePipelineState> splitk_pso =
					(hd == 64u)    ? pso_gqa_paged_flash_mpp_splitk_d64_
					: (hd == 128u) ? pso_gqa_paged_flash_mpp_splitk_d128_
						       : pso_gqa_paged_flash_mpp_splitk_d256_;
				[enc setComputePipelineState:splitk_pso];
				[enc setBuffer:q_active offset:q_off atIndex:0];
				[enc setBuffer:st.k_pool offset:0 atIndex:1];
				[enc setBuffer:st.v_pool offset:0 atIndex:2];
				[enc setBuffer:bt_buf() offset:0 atIndex:3];
				[enc setBuffer:sk_o offset:0 atIndex:4];
				[enc setBuffer:sk_ml offset:0 atIndex:5];
				[enc setBytes:&ap length:sizeof(ap) atIndex:6];
				[enc setBuffer:bidir_buf offset:0 atIndex:7];
				[enc dispatchThreadgroups:MTLSizeMake(nh, (n_items + 31u) / 32u,
				                                      flash_splits)
					threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

				AttnSplitKReduceParams rp{};
				rp.n_items = n_items;
				rp.n_heads = nh;
				rp.head_dim = hd;
				rp.n_splits = flash_splits;
				rp.has_output_gate = lw.has_output_gate ? 1u : 0u;
				rp.kv_type_v = static_cast<uint32_t>(state_coord_.kv_type_v());
				rp.has_attn_sinks = (lw.attn_sinks != nil) ? 1u : 0u;

				[enc setComputePipelineState:pso_gqa_splitk_reduce_];
				[enc setBuffer:sk_o offset:0 atIndex:0];
				[enc setBuffer:sk_ml offset:0 atIndex:1];
				[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
					offset:(lw.has_output_gate ? q_off : 0u)atIndex:2];
				[enc setBuffer:attn_out_buf_ offset:q_off atIndex:3];
				[enc setBytes:&rp length:sizeof(rp) atIndex:4];
				[enc setBuffer:sinks_buf offset:0 atIndex:5];
				[enc dispatchThreadgroups:MTLSizeMake(nh, n_items, 1u)
					threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
				return;
			}

			const bool use_br64 = flash_attn_mpp_use_br64(hd, nh, n_items);
			const uint32_t tile_br = use_br64 ? 64u : 32u;
			id<MTLComputePipelineState> flash_pso =
				use_br64 ? ((hd == 64u) ? pso_gqa_paged_flash_mpp_br64_d64_
			                                : pso_gqa_paged_flash_mpp_br64_d128_)
					 : ((hd == 64u)    ? pso_gqa_paged_flash_mpp_d64_
			                    : (hd == 128u) ? pso_gqa_paged_flash_mpp_d128_
			                                   : pso_gqa_paged_flash_mpp_d256_);
			[enc setComputePipelineState:flash_pso];
			[enc setBuffer:q_active offset:q_off atIndex:0];
			[enc setBuffer:st.k_pool offset:0 atIndex:1];
			[enc setBuffer:st.v_pool offset:0 atIndex:2];
			[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
				offset:(lw.has_output_gate ? q_off : 0u)atIndex:3];
			[enc setBuffer:attn_out_buf_ offset:q_off atIndex:4];
			[enc setBuffer:bt_buf() offset:0 atIndex:5];
			[enc setBytes:&ap length:sizeof(ap) atIndex:6];
			[enc setBuffer:sinks_buf offset:0 atIndex:7];
			[enc setBuffer:bidir_buf offset:0 atIndex:8];
			[enc dispatchThreadgroups:MTLSizeMake(nh,
			                                      (n_items + tile_br - 1u) / tile_br,
			                                      1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			return;
		}

		id<MTLComputePipelineState> flash_pso = (hd == 64u)    ? pso_gqa_paged_flash_d64_
		                                        : (hd == 128u) ? pso_gqa_paged_flash_d128_
		                                                       : pso_gqa_paged_flash_d256_;
		[enc setComputePipelineState:flash_pso];
		[enc setBuffer:q_active offset:q_off atIndex:0];
		[enc setBuffer:st.k_pool offset:0 atIndex:1];
		[enc setBuffer:st.v_pool offset:0 atIndex:2];
		[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
			offset:(lw.has_output_gate ? q_off : 0u)atIndex:3];
		[enc setBuffer:attn_out_buf_ offset:q_off atIndex:4];
		[enc setBuffer:bt_buf() offset:0 atIndex:5];
		[enc setBytes:&ap length:sizeof(ap) atIndex:6];
		[enc setBuffer:sinks_buf offset:0 atIndex:7];
		[enc setBuffer:bidir_buf offset:0 atIndex:8];
		[enc dispatchThreadgroups:MTLSizeMake(nh, (n_items + 31u) / 32u, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		return;
	}

	if (n_splits <= 1u) {
		[enc setComputePipelineState:pso_gqa_paged_];
		[enc setBuffer:q_active offset:q_off atIndex:0];
		[enc setBuffer:st.k_pool offset:0 atIndex:1];
		[enc setBuffer:st.v_pool offset:0 atIndex:2];
		[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
			offset:(lw.has_output_gate ? q_off : 0u)atIndex:3];
		[enc setBuffer:attn_out_buf_ offset:q_off atIndex:4];
		[enc setBuffer:bt_buf() offset:0 atIndex:5];
		if (batched) {
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:6];
			[enc setBytes:spec.batch_positions length:meta_bytes atIndex:7];
		} else {
			[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
			[enc setBuffer:dummy_buf_ offset:0 atIndex:7];
		}
		[enc setBytes:&ap length:sizeof(ap) atIndex:8];
		[enc setBuffer:sinks_buf offset:0 atIndex:9];
		[enc setBuffer:bidir_buf offset:0 atIndex:10];
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake(nh, n_items, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		return;
	}

	/* Pass 1: Split-K FlashDecoding partial softmax */
	[enc setComputePipelineState:pso_gqa_paged_splitk_];
	[enc setBuffer:q_active offset:q_off atIndex:0];
	[enc setBuffer:st.k_pool offset:0 atIndex:1];
	[enc setBuffer:st.v_pool offset:0 atIndex:2];
	[enc setBuffer:bt_buf() offset:0 atIndex:3];
	if (batched) {
		[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:4];
		[enc setBytes:spec.batch_positions length:meta_bytes atIndex:5];
	} else {
		[enc setBuffer:dummy_buf_ offset:0 atIndex:4];
		[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
	}
	[enc setBuffer:splitk_o_buf_ offset:0 atIndex:6];
	[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:7];
	[enc setBytes:&ap length:sizeof(ap) atIndex:8];
	[enc setBuffer:bidir_buf offset:0 atIndex:9];
	[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
	[enc dispatchThreadgroups:MTLSizeMake(nh, n_items, n_splits)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

	/* Pass 2: Log-sum-exp reduction across splits + optional sigmoid(gate) */
	AttnSplitKReduceParams rp{};
	rp.n_items = n_items;
	rp.n_heads = nh;
	rp.head_dim = hd;
	rp.n_splits = n_splits;
	rp.has_output_gate = lw.has_output_gate ? 1u : 0u;
	rp.kv_type_v = static_cast<uint32_t>(state_coord_.kv_type_v());
	rp.has_attn_sinks = (lw.attn_sinks != nil) ? 1u : 0u;

	[enc setComputePipelineState:pso_gqa_splitk_reduce_];
	[enc setBuffer:splitk_o_buf_ offset:0 atIndex:0];
	[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:1];
	[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
		offset:(lw.has_output_gate ? q_off : 0u)atIndex:2];
	[enc setBuffer:attn_out_buf_ offset:q_off atIndex:3];
	[enc setBytes:&rp length:sizeof(rp) atIndex:4];
	[enc setBuffer:sinks_buf offset:0 atIndex:5];
	[enc dispatchThreadgroups:MTLSizeMake(nh, n_items, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

} /* namespace cinder::metal_internal */
