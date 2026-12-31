/*
 * Cinder: backend/metal/metal_attention_full.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <cmath>
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/kv_block_pool.h"
#include "core/kv_types.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

void MetalBackend::encode_qsa_pool_range(id<MTLComputeCommandEncoder> enc,
                                         const MetalLayerWeights &lw, MetalLayerState &st,
                                         uint32_t b_start, uint32_t b_end, uint32_t slot_id) const
{
	if (b_end <= b_start || !lw.has_qsa)
		return;
	const uint32_t idx_hd = cfg_.indexer_head_dim;
	const uint32_t idx_rdim =
		(cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd) ? cfg_.rotary_dim : idx_hd;
	QsaPoolParams pp{};
	pp.b_start = b_start;
	pp.n_blocks = b_end - b_start;
	pp.kpool = lw.qsa_kpool;
	pp.idx_dim = idx_hd;
	pp.idx_rdim = idx_rdim;
	pp.has_norm = (lw.idx_k_norm_w != nil) ? 1u : 0u;
	pp.eps = cfg_.rms_eps;
	pp.rope_theta = cfg_.rope_theta;

	[enc setComputePipelineState:pso_qsa_pool_];
	[enc setBuffer:st.idx_k_raw
		 offset:static_cast<NSUInteger>(slot_id) * st.idx_k_raw_bytes
		atIndex:0];
	[enc setBuffer:(lw.idx_k_norm_w != nil ? lw.idx_k_norm_w : dummy_buf_) offset:0 atIndex:1];
	[enc setBuffer:st.idx_k_pool
		 offset:static_cast<NSUInteger>(slot_id) * st.idx_k_pool_bytes
		atIndex:2];
	[enc setBytes:&pp length:sizeof(pp) atIndex:3];
	const size_t tg_bytes = align16(static_cast<size_t>(cfg_.indexer_head_dim) * sizeof(float));
	[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
	const NSUInteger tg = (cfg_.indexer_head_dim <= 128u) ? 128u : 256u;
	[enc dispatchThreadgroups:MTLSizeMake(pp.n_blocks, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

bool MetalBackend::should_run_qsa_sparse(const MetalLayerWeights &lw, uint32_t end_pos) const
{
	return cfg_.indexer_top_k > 0u && lw.qsa_kpool > 0u && cfg_.indexer_top_k >= lw.qsa_kpool &&
	       end_pos > cfg_.indexer_top_k;
}

void MetalBackend::encode_qsa_sparse_attn(id<MTLComputeCommandEncoder> enc,
                                          const MetalLayerWeights &lw, const MetalLayerState &st,
                                          id<MTLBuffer> q_active, NSUInteger q_off,
                                          NSUInteger qsa_q_off, uint32_t n_tokens, uint32_t pos,
                                          uint32_t slot_id) const
{
	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = cfg_.n_kv_heads;
	const uint32_t hd = cfg_.head_dim;
	const uint32_t idx_nh = cfg_.indexer_n_heads;
	const uint32_t idx_hd = cfg_.indexer_head_dim;
	const uint32_t max_blk = std::max<uint32_t>(1u, max_seq_len_ / lw.qsa_kpool);
	const uint32_t n_sel = std::max<uint32_t>(1u, cfg_.indexer_top_k / lw.qsa_kpool);
	const NSUInteger pool_off = static_cast<NSUInteger>(slot_id) * st.idx_k_pool_bytes;

	QsaSelectParams sp{};
	sp.n_tokens = n_tokens;
	sp.pos = pos;
	sp.kpool = lw.qsa_kpool;
	sp.top_k_tok = cfg_.indexer_top_k;
	sp.n_select_blocks = n_sel;
	sp.max_blocks = max_blk;
	sp.idx_n_heads = idx_nh;
	sp.idx_dim = idx_hd;
	sp.scale = 1.0f / std::sqrtf(static_cast<float>(idx_hd));

	[enc setComputePipelineState:pso_qsa_select_];
	[enc setBuffer:qsa_q_buf_ offset:qsa_q_off atIndex:0];
	[enc setBuffer:st.idx_k_pool offset:pool_off atIndex:1];
	[enc setBuffer:qsa_scores_buf_ offset:0 atIndex:2];
	[enc setBuffer:qsa_sel_blocks_buf_ offset:0 atIndex:3];
	[enc setBuffer:qsa_sel_counts_buf_ offset:0 atIndex:4];
	[enc setBytes:&sp length:sizeof(sp) atIndex:5];
	[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

	const uint32_t eff_attend =
		std::min<uint32_t>(pos + n_tokens, cfg_.indexer_top_k + lw.qsa_kpool);
	const uint32_t n_splits = (pso_gqa_attn_sparse_splitk_ != nil)
	                                  ? choose_split_k(eff_attend, nh, n_tokens)
	                                  : 1u;

	QsaSparseAttnParams sap{};
	sap.n_tokens = n_tokens;
	sap.n_heads = nh;
	sap.n_kv_heads = nkvh;
	sap.head_dim = hd;
	sap.pos = pos;
	sap.has_output_gate = lw.has_output_gate ? 1u : 0u;
	sap.kpool = lw.qsa_kpool;
	sap.max_select_blocks = n_sel;
	sap.scale = 1.0f / std::sqrtf(static_cast<float>(hd));
	sap.slot_id = slot_id;
	sap.max_blocks_per_slot = state_coord_.kv_pool().max_blocks_per_slot();
	sap.kv_type_k = static_cast<uint32_t>(state_coord_.kv_type_k());
	sap.kv_type_v = static_cast<uint32_t>(state_coord_.kv_type_v());
	sap.k_row_bytes = static_cast<uint32_t>(state_coord_.k_row_bytes());
	sap.v_row_bytes = static_cast<uint32_t>(state_coord_.v_row_bytes());
	sap.n_splits = n_splits;

	const size_t tg_bytes = align16(4u * static_cast<size_t>(hd) * sizeof(float));
	if (n_splits <= 1u) {
		[enc setComputePipelineState:pso_gqa_attn_sparse_];
		[enc setBuffer:q_active offset:q_off atIndex:0];
		[enc setBuffer:st.k_pool offset:0 atIndex:1];
		[enc setBuffer:st.v_pool offset:0 atIndex:2];
		[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
			offset:(lw.has_output_gate ? q_off : 0u)atIndex:3];
		[enc setBuffer:qsa_sel_blocks_buf_ offset:0 atIndex:4];
		[enc setBuffer:qsa_sel_counts_buf_ offset:0 atIndex:5];
		[enc setBuffer:block_table_buf_ offset:0 atIndex:6];
		[enc setBuffer:attn_out_buf_ offset:q_off atIndex:7];
		[enc setBytes:&sap length:sizeof(sap) atIndex:8];
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		return;
	}

	/* Pass 1: Split-K sparse FlashDecoding partial softmax */
	[enc setComputePipelineState:pso_gqa_attn_sparse_splitk_];
	[enc setBuffer:q_active offset:q_off atIndex:0];
	[enc setBuffer:st.k_pool offset:0 atIndex:1];
	[enc setBuffer:st.v_pool offset:0 atIndex:2];
	[enc setBuffer:qsa_sel_blocks_buf_ offset:0 atIndex:3];
	[enc setBuffer:qsa_sel_counts_buf_ offset:0 atIndex:4];
	[enc setBuffer:block_table_buf_ offset:0 atIndex:5];
	[enc setBuffer:splitk_o_buf_ offset:0 atIndex:6];
	[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:7];
	[enc setBytes:&sap length:sizeof(sap) atIndex:8];
	[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
	[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, n_splits)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

	/* Pass 2: Log-sum-exp reduction across splits + optional sigmoid(gate) */
	AttnSplitKReduceParams rp{};
	rp.n_items = n_tokens;
	rp.n_heads = nh;
	rp.head_dim = hd;
	rp.n_splits = n_splits;
	rp.has_output_gate = lw.has_output_gate ? 1u : 0u;
	rp.kv_type_v = static_cast<uint32_t>(state_coord_.kv_type_v());

	[enc setComputePipelineState:pso_gqa_splitk_reduce_];
	[enc setBuffer:splitk_o_buf_ offset:0 atIndex:0];
	[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:1];
	[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_)
		offset:(lw.has_output_gate ? q_off : 0u)atIndex:2];
	[enc setBuffer:attn_out_buf_ offset:q_off atIndex:3];
	[enc setBytes:&rp length:sizeof(rp) atIndex:4];
	[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
	[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

void MetalBackend::encode_full_attention_impl(id<MTLComputeCommandEncoder> enc,
                                              const MetalLayerWeights &lw, MetalLayerState &st,
                                              const SlotBatchSpec &spec,
                                              id<MTLBuffer> attn_in) const
{
	id<MTLBuffer> x_in = (attn_in != nil) ? attn_in : x_norm_buf_;
	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = lw.n_kv_heads;
	const uint32_t hd = lw.head_dim;
	const uint32_t rdim = !cfg_.layer_head_dims.empty()
	                              ? hd
	                              : ((cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd);
	const uint32_t n_tokens = spec.n_tokens;
	const bool batched = spec.is_batched();
	const bool owns_kv = (lw.kv_source_layer < 0);
	if (!owns_kv && (static_cast<uint32_t>(lw.kv_source_layer) < layer_start_ ||
	                 static_cast<uint32_t>(lw.kv_source_layer) >= layer_end_)) {
		pending_error_ = true;
		return;
	}
	const MetalLayerState &kv_st =
		owns_kv ? st : states_[static_cast<uint32_t>(lw.kv_source_layer) - layer_start_];
	const bool is_paged = (kv_st.k_pool != nil);

	if (lw.has_fused_qkv) {
		const uint32_t q_raw_dim = lw.has_output_gate ? (2u * nh * hd) : (nh * hd);
		const uint32_t kv_dim = nkvh * hd;
		encode_matmul(enc, x_in, n_tokens, lw.attn_qkv_full, lw.attn_qkv_bias,
		              fused_qkv_buf_);
		SplitQkvParams sqp{n_tokens, q_raw_dim, kv_dim, 0u};
		[enc setComputePipelineState:pso_split_qkv_];
		[enc setBuffer:fused_qkv_buf_ offset:0 atIndex:0];
		[enc setBuffer:q_raw_buf_ offset:0 atIndex:1];
		[enc setBuffer:k_buf_ offset:0 atIndex:2];
		[enc setBuffer:v_buf_ offset:0 atIndex:3];
		[enc setBytes:&sqp length:sizeof(sqp) atIndex:4];
		dispatch_1d(enc, pso_split_qkv_, n_tokens * (q_raw_dim + 2u * kv_dim));
	} else {
		encode_matmul(enc, x_in, n_tokens, lw.attn_q, lw.attn_q_bias, q_raw_buf_);
		if (owns_kv) {
			encode_matmul(enc, x_in, n_tokens, lw.attn_k, lw.attn_k_bias, k_buf_);
			if (lw.k_eq_v) {
				encode_copy_f32(enc, k_buf_, v_buf_, n_tokens * nkvh * hd);
			} else {
				encode_matmul(enc, x_in, n_tokens, lw.attn_v, lw.attn_v_bias,
				              v_buf_);
			}
		}
	}

	id<MTLBuffer> q_active = q_raw_buf_;
	if (lw.has_output_gate) {
		SplitQGateParams sp{n_tokens, nh, hd};
		[enc setComputePipelineState:pso_split_q_];
		[enc setBuffer:q_raw_buf_ offset:0 atIndex:0];
		[enc setBuffer:q_buf_ offset:0 atIndex:1];
		[enc setBuffer:gate_buf_ offset:0 atIndex:2];
		[enc setBytes:&sp length:sizeof(sp) atIndex:3];
		dispatch_1d(enc, pso_split_q_, n_tokens * nh * hd);
		q_active = q_buf_;
	}

	if (lw.attn_q_norm_w != nil) {
		if (cfg_.qk_norm_full_dim) {
			encode_rmsnorm(enc, q_active, 0u, lw.attn_q_norm_w, q_active, n_tokens,
			               nh * hd, cfg_.rms_eps);
		} else if (cfg_.qk_norm_per_head_layernorm) {
			encode_layernorm_heads_2d(enc, q_active, lw.attn_q_norm_w, n_tokens, nh,
			                          hd);
		} else {
			encode_rmsnorm(enc, q_active, 0u, lw.attn_q_norm_w, q_active, n_tokens * nh,
			               hd, cfg_.rms_eps);
		}
	}
	if (owns_kv && lw.attn_k_norm_w != nil) {
		if (cfg_.qk_norm_full_dim) {
			encode_rmsnorm(enc, k_buf_, 0u, lw.attn_k_norm_w, k_buf_, n_tokens,
			               nkvh * hd, cfg_.rms_eps);
		} else if (cfg_.qk_norm_per_head_layernorm) {
			encode_layernorm_heads_2d(enc, k_buf_, lw.attn_k_norm_w, n_tokens, nkvh,
			                          hd);
		} else {
			encode_rmsnorm(enc, k_buf_, 0u, lw.attn_k_norm_w, k_buf_, n_tokens * nkvh,
			               hd, cfg_.rms_eps);
		}
	}

	if (lw.use_rope && rdim >= 2u) {
		const bool use_local = st.rope_local && rope_inv_freq_local_buf_ != nil;
		id<MTLBuffer> rope_tbl = use_local ? rope_inv_freq_local_buf_ : rope_inv_freq_buf_;
		const float rope_ms = use_local ? 1.0f : rope_mscale_;
		const bool use_mrope = !batched && pending_mrope_tokens_ == n_tokens &&
		                       pending_mrope_buf_ != nil && mrope_axis_lut_buf_ != nil;
		if (use_mrope) {
			encode_rope_mrope(enc, q_active, n_tokens, nh, hd, rdim, rope_tbl, rope_ms);
			if (owns_kv)
				encode_rope_mrope(enc, k_buf_, n_tokens, nkvh, hd, rdim, rope_tbl,
				                  rope_ms);
		} else {
			/* RoPE position = max(0, kv_pos + mrope_delta); KV writes / lengths keep spec.pos. */
			uint32_t rope_pos = spec.pos;
			std::vector<uint32_t> rope_tok;
			const uint32_t *rope_bp = nullptr;
			if (batched) {
				rope_tok.resize(n_tokens);
				for (uint32_t i = 0u; i < n_tokens; i++)
					rope_tok[i] = rope_position(spec.batch_slot_ids[i],
					                            spec.batch_positions[i]);
				rope_bp = rope_tok.data();
			} else {
				const int64_t delta = spec.slot_id < slot_mrope_delta_.size()
				                              ? slot_mrope_delta_[spec.slot_id]
				                              : 0;
				if (n_tokens > 1u && delta < 0 &&
				    static_cast<int64_t>(spec.pos) + delta < 0) {
					/* Chunk crosses zero: clamp each token like CpuRefBackend. */
					rope_tok.resize(n_tokens);
					for (uint32_t t = 0u; t < n_tokens; t++)
						rope_tok[t] =
							static_cast<uint32_t>(std::max<int64_t>(
								0, static_cast<int64_t>(spec.pos) +
									   t + delta));
					rope_bp = rope_tok.data();
				} else {
					rope_pos = rope_position(spec.slot_id, spec.pos);
				}
			}
			encode_rope(enc, q_active, n_tokens, nh, hd, rdim, rope_pos, rope_bp,
			            cfg_.rope_neox, rope_tbl, rope_ms);
			if (owns_kv) {
				encode_rope(enc, k_buf_, n_tokens, nkvh, hd, rdim, rope_pos,
				            rope_bp, cfg_.rope_neox, rope_tbl, rope_ms);
			}
		}
	}
	if (lw.use_weightless_qk_norm) {
		encode_rmsnorm_unit(enc, q_active, n_tokens * nh, hd, cfg_.rms_eps);
		if (owns_kv)
			encode_rmsnorm_unit(enc, k_buf_, n_tokens * nkvh, hd, cfg_.rms_eps);
	}
	if (owns_kv && lw.has_v_norm_weightless) {
		encode_rmsnorm_unit(enc, v_buf_, n_tokens * nkvh, hd, cfg_.rms_eps);
	}
	if (lw.use_attn_temp && cfg_.attn_temp_floor_scale > 0.0f) {
		encode_q_attn_temp_scale(enc, q_active, n_tokens, nh, hd, batched ? 0u : spec.pos,
		                         batched ? spec.batch_positions : nullptr);
	}

	const NSUInteger meta_bytes = static_cast<NSUInteger>(n_tokens) * sizeof(uint32_t);
	if (owns_kv) {
		if (is_paged) {
			const bool use_group32 = kv_type_uses_group32(state_coord_.kv_type_k()) ||
			                         kv_type_uses_group32(state_coord_.kv_type_v());
			KvWritePagedParams kp{};
			kp.n_tokens = n_tokens;
			kp.n_kv_heads = nkvh;
			kp.head_dim = hd;
			kp.slot_id = batched ? 0u : spec.slot_id;
			kp.pos_base = batched ? 0u : spec.pos;
			kp.max_blocks_per_slot = state_coord_.kv_pool().max_blocks_per_slot();
			kp.kv_type_k = static_cast<uint32_t>(state_coord_.kv_type_k());
			kp.kv_type_v = static_cast<uint32_t>(state_coord_.kv_type_v());
			kp.k_row_bytes =
				static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_k(), hd));
			kp.v_row_bytes =
				static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_v(), hd));
			kp.is_batched = batched ? 1u : 0u;
			kp.use_group32 = use_group32 ? 1u : 0u;
			kp.ring_blocks = st.ring_blocks;

			[enc setComputePipelineState:pso_kv_write_paged_];
			[enc setBuffer:k_buf_ offset:0 atIndex:0];
			[enc setBuffer:v_buf_ offset:0 atIndex:1];
			[enc setBuffer:st.k_pool offset:0 atIndex:2];
			[enc setBuffer:st.v_pool offset:0 atIndex:3];
			[enc setBuffer:bt_buf() offset:0 atIndex:4];
			if (batched) {
				[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:5];
				[enc setBytes:spec.batch_positions length:meta_bytes atIndex:6];
			} else {
				[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
				[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
			}
			[enc setBytes:&kp length:sizeof(kp) atIndex:7];
			const uint32_t work = use_group32 ? (n_tokens * nkvh * (hd >> 5))
			                                  : (n_tokens * nkvh * hd);
			dispatch_1d(enc, pso_kv_write_paged_, work);
		} else {
			/* Contiguous slot-0-only FP16 MTP cache */
			const NSUInteger kv_off =
				static_cast<NSUInteger>(spec.slot_id) * st.kv_bytes;
			KvWriteParams kp{n_tokens, nkvh, hd, spec.pos};
			[enc setComputePipelineState:pso_kv_write_];
			[enc setBuffer:k_buf_ offset:0 atIndex:0];
			[enc setBuffer:v_buf_ offset:0 atIndex:1];
			[enc setBuffer:st.k_cache offset:kv_off atIndex:2];
			[enc setBuffer:st.v_cache offset:kv_off atIndex:3];
			[enc setBytes:&kp length:sizeof(kp) atIndex:4];
			dispatch_1d(enc, pso_kv_write_, n_tokens * nkvh * hd);
		}
	}

	bool handled_attn = false;
	if (lw.has_qsa && is_paged) {
		const uint32_t idx_nh = cfg_.indexer_n_heads;
		const uint32_t idx_hd = cfg_.indexer_head_dim;

		if (lw.has_fused_idx_qk) {
			encode_matmul_split_pair(enc, x_in, n_tokens, lw.idx_qk, idx_nh * idx_hd,
			                         idx_hd, qsa_q_buf_, qsa_k_buf_);
		} else {
			encode_matmul(enc, x_in, n_tokens, lw.idx_k, nil, qsa_k_buf_);
		}
		bool any_sparse = false;
		auto update_qsa_k = [&](uint32_t tok_idx, uint32_t sid, uint32_t pos_i,
		                        uint32_t count) {
			QsaWriteRawParams wp{count, idx_hd, pos_i};
			[enc setComputePipelineState:pso_qsa_write_raw_];
			[enc setBuffer:qsa_k_buf_
				 offset:static_cast<NSUInteger>(tok_idx) * idx_hd * sizeof(float)
				atIndex:0];
			[enc setBuffer:st.idx_k_raw
				 offset:static_cast<NSUInteger>(sid) * st.idx_k_raw_bytes
				atIndex:1];
			[enc setBytes:&wp length:sizeof(wp) atIndex:2];
			dispatch_1d(enc, pso_qsa_write_raw_, count * idx_hd);

			const uint32_t b_start = pos_i / lw.qsa_kpool;
			const uint32_t b_end = (pos_i + count) / lw.qsa_kpool;
			if (b_end > b_start)
				encode_qsa_pool_range(enc, lw, st, b_start, b_end, sid);
			if (should_run_qsa_sparse(lw, pos_i + count))
				any_sparse = true;
		};
		if (batched) {
			for (uint32_t i = 0u; i < n_tokens; i++)
				update_qsa_k(i, spec.batch_slot_ids[i], spec.batch_positions[i],
				             1u);
		} else {
			update_qsa_k(0u, spec.slot_id, spec.pos, n_tokens);
		}

		if (any_sparse) {
			handled_attn = true;
			if (!lw.has_fused_idx_qk)
				encode_matmul(enc, x_in, n_tokens, lw.idx_q, nil, qsa_q_buf_);
			if (lw.idx_q_norm_w != nil) {
				encode_rmsnorm(enc, qsa_q_buf_, 0u, lw.idx_q_norm_w, qsa_q_buf_,
				               n_tokens * idx_nh, idx_hd, cfg_.rms_eps);
			}
			const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
			                                  ? cfg_.rotary_dim
			                                  : idx_hd;
			if (idx_rdim >= 2u) {
				encode_rope(enc, qsa_q_buf_, n_tokens, idx_nh, idx_hd, idx_rdim,
				            spec.pos, spec.batch_positions, true,
				            qsa_rope_inv_freq_buf_, 1.0f);
			}

			if (batched) {
				for (uint32_t i = 0u; i < n_tokens; i++) {
					const uint32_t sid = spec.batch_slot_ids[i];
					const uint32_t pos_i = spec.batch_positions[i];
					const NSUInteger q_off = static_cast<NSUInteger>(i) * nh *
					                         hd * sizeof(float);
					const NSUInteger qsa_q_off = static_cast<NSUInteger>(i) *
					                             idx_nh * idx_hd *
					                             sizeof(float);
					if (should_run_qsa_sparse(lw, pos_i + 1u)) {
						encode_qsa_sparse_attn(enc, lw, st, q_active, q_off,
						                       qsa_q_off, 1u, pos_i, sid);
					} else {
						encode_gqa_paged_attn(
							enc, lw, st, q_active, q_off,
							SlotBatchSpec::single(sid, pos_i, 1u));
					}
				}
			} else {
				encode_qsa_sparse_attn(enc, lw, st, q_active, 0u, 0u, n_tokens,
				                       spec.pos, spec.slot_id);
			}
		}
	}

	if (!handled_attn) {
		if (is_paged) {
			encode_gqa_paged_attn(enc, lw, kv_st, q_active, 0u, spec);
		} else {
			encode_gqa_dense_attn(enc, lw, kv_st, q_active, 0u, n_tokens, spec.pos,
			                      spec.slot_id);
		}
	}

	encode_matmul(enc, attn_out_buf_, n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
}

} /* namespace cinder::metal_internal */
