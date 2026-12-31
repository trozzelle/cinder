/*
 * Cinder: backend/hip/hip_attention_kernels.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/engine_options.h"
#include "core/prefill_kernels.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/kv_block_pool.h"
#include "core/kv_types.h"

namespace cinder::hip_internal
{

bool HipBackend::should_run_qsa_sparse(const HipLayerWeights &lw, uint32_t end_pos) const
{
	return cfg_.indexer_top_k > 0u && lw.qsa_kpool > 0u && cfg_.indexer_top_k >= lw.qsa_kpool &&
	       end_pos > cfg_.indexer_top_k;
}
int HipBackend::run_qsa_pool_range(const HipLayerWeights &lw, HipLayerState &st, uint32_t b_start,
                                   uint32_t b_end, uint32_t slot_id) const
{
	if (b_end <= b_start || !lw.has_qsa)
		return 0;
	const uint32_t idx_hd = cfg_.indexer_head_dim;
	const uint32_t idx_rdim =
		(cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd) ? cfg_.rotary_dim : idx_hd;
	const uint32_t n_blk = b_end - b_start;
	const unsigned int block = (idx_hd <= 128u) ? 128u : 256u;
	const unsigned int sh = align16_u32(static_cast<size_t>(idx_hd) * sizeof(float));
	return launch(fn_qsa_pool_, n_blk, 1u, block, sh,
	              slot_ptr(st.idx_k_raw, slot_id, st.idx_k_raw_bytes),
	              lw.idx_k_norm_w ? lw.idx_k_norm_w : dummy_buf_,
	              slot_ptr(st.idx_k_pool, slot_id, st.idx_k_pool_bytes), b_start, n_blk,
	              lw.qsa_kpool, idx_hd, idx_rdim, lw.idx_k_norm_w ? 1u : 0u, cfg_.rms_eps,
	              cfg_.rope_theta);
}
int HipBackend::run_full_attention_qkv_prep(const HipLayerWeights &lw, uint32_t n_tokens,
                                            void **out_q_active, void *norm_in) const
{
	void *attn_in = norm_in ? norm_in : x_norm_buf_;
	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = (lw.n_kv_heads > 0u) ? lw.n_kv_heads : cfg_.n_kv_heads;
	const uint32_t hd = (lw.head_dim > 0u) ? lw.head_dim : cfg_.head_dim;
	const bool owns_kv = (lw.kv_source_layer < 0);

	int rc = 0;
	if (lw.has_fused_qkv) {
		if (!fused_qkv_buf_)
			return -EINVAL;
		const uint32_t q_dim = nh * hd;
		const uint32_t kv_dim = nkvh * hd;
		rc = launch_matmul(attn_in, n_tokens, lw.attn_qkv_full, lw.attn_qkv_bias,
		                   fused_qkv_buf_);
		if (rc != 0)
			return rc;
		const uint64_t total =
			static_cast<uint64_t>(n_tokens) *
			(static_cast<uint64_t>(q_dim) + 2ull * static_cast<uint64_t>(kv_dim));
		if (total > 0u) {
			const unsigned int grid_x =
				static_cast<unsigned int>((total + 255ull) / 256ull);
			rc = launch(fn_split_qkv_, grid_x, 1u, 256u, 0u, fused_qkv_buf_, q_raw_buf_,
			            k_buf_, v_buf_, n_tokens, q_dim, kv_dim);
			if (rc != 0)
				return rc;
		}
	} else {
		rc = launch_matmul(attn_in, n_tokens, lw.attn_q, lw.attn_q_bias, q_raw_buf_);
		if (rc != 0)
			return rc;
		if (owns_kv) {
			rc = launch_matmul(attn_in, n_tokens, lw.attn_k, lw.attn_k_bias, k_buf_);
			if (rc != 0)
				return rc;
			if (lw.k_eq_v) {
				const size_t kv_bytes =
					static_cast<size_t>(n_tokens) * nkvh * hd * sizeof(float);
				if (kv_bytes > 0u) {
					rc = memcpy_async(v_buf_, k_buf_, kv_bytes,
					                  kHipMemcpyDeviceToDevice);
					if (rc != 0)
						return rc;
				}
			} else {
				rc = launch_matmul(attn_in, n_tokens, lw.attn_v, lw.attn_v_bias,
				                   v_buf_);
				if (rc != 0)
					return rc;
			}
		}
	}

	void *q_active = q_raw_buf_;
	if (lw.has_output_gate) {
		const uint32_t total = n_tokens * nh * hd;
		if (total > 0u) {
			rc = launch(fn_split_q_, (total + 255u) / 256u, 1u, 256u, 0u, q_raw_buf_,
			            q_buf_, gate_buf_, n_tokens, nh, hd);
			if (rc != 0)
				return rc;
		}
		q_active = q_buf_;
	}

	if (cfg_.qk_norm_full_dim) {
		if (lw.attn_q_norm_w) {
			rc = launch_rmsnorm(q_active, 0u, lw.attn_q_norm_w, q_active, n_tokens,
			                    nh * hd, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
		if (owns_kv && lw.attn_k_norm_w) {
			rc = launch_rmsnorm(k_buf_, 0u, lw.attn_k_norm_w, k_buf_, n_tokens,
			                    nkvh * hd, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
	} else if (cfg_.qk_norm_per_head_layernorm) {
		if (lw.attn_q_norm_w) {
			rc = launch_layernorm_heads_2d(q_active, lw.attn_q_norm_w, n_tokens, nh,
			                               hd);
			if (rc != 0)
				return rc;
		}
		if (owns_kv && lw.attn_k_norm_w) {
			rc = launch_layernorm_heads_2d(k_buf_, lw.attn_k_norm_w, n_tokens, nkvh,
			                               hd);
			if (rc != 0)
				return rc;
		}
	} else {
		if (lw.attn_q_norm_w) {
			rc = launch_rmsnorm(q_active, 0u, lw.attn_q_norm_w, q_active, n_tokens * nh,
			                    hd, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
		if (owns_kv && lw.attn_k_norm_w) {
			rc = launch_rmsnorm(k_buf_, 0u, lw.attn_k_norm_w, k_buf_, n_tokens * nkvh,
			                    hd, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
	}
	*out_q_active = q_active;
	return 0;
}
/* Device RoPE inverse-frequency table / cos-sin scale for a layer: SWA-local layers use the unscaled local base. */
const void *HipBackend::rope_table_for(const HipLayerState &st) const
{
	return (st.rope_local && d_rope_inv_freq_local_) ? d_rope_inv_freq_local_
	                                                 : d_rope_inv_freq_;
}
float HipBackend::rope_mscale_for(const HipLayerState &st) const
{
	return (st.rope_local && d_rope_inv_freq_local_) ? 1.0f : rope_mscale_;
}
/* Rotary embedding of n_tokens x n_heads vectors; a HIP Graph decode step reads pos from DecodeStepArgs. */
int HipBackend::launch_rope(void *vec, uint32_t n_tokens, uint32_t n_heads, uint32_t hd,
                            uint32_t rdim, uint32_t pos, uint32_t neox, bool use_step_args,
                            const void *inv_freq, float mscale) const
{
	const uint32_t total = n_tokens * n_heads * (rdim >> 1);
	if (total == 0u)
		return 0;
	const unsigned int grid_x = (total + 255u) / 256u;
	if (use_step_args)
		return launch(fn_rope_ind_, grid_x, 1u, 256u, 0u, vec, d_step_args_, n_tokens,
		              n_heads, hd, rdim, inv_freq, mscale, neox);
	return launch(fn_rope_, grid_x, 1u, 256u, 0u, vec, n_tokens, n_heads, hd, rdim, pos,
	              inv_freq, mscale, neox);
}
/* Position-dependent Q temperature scaling (Llama 4 NoPE layers & Mistral 3). */
int HipBackend::launch_q_temp_scale(void *q, uint32_t n_tokens, uint32_t n_heads, uint32_t hd,
                                    uint32_t pos_base, bool is_batched, bool use_step_args) const
{
	const uint64_t total = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(n_heads) *
	                       static_cast<uint64_t>(hd);
	if (total == 0u)
		return 0;
	const unsigned int grid_x = static_cast<unsigned int>((total + 255ull) / 256ull);
	if (use_step_args)
		return launch(fn_q_temp_scale_ind_, grid_x, 1u, 256u, 0u, q, d_step_args_, n_tokens,
		              n_heads, hd, cfg_.attn_temp_scale, cfg_.attn_temp_floor_scale,
		              cfg_.attn_temp_pos_offset);
	return launch(fn_q_temp_scale_, grid_x, 1u, 256u, 0u, q,
	              is_batched ? batch_positions_buf_ : dummy_buf_, n_tokens, n_heads, hd,
	              pos_base, is_batched ? 1u : 0u, cfg_.attn_temp_scale,
	              cfg_.attn_temp_floor_scale, cfg_.attn_temp_pos_offset);
}
int HipBackend::launch_kv_write_paged(void *k_in, void *v_in, void *k_pool, void *v_pool,
                                      uint32_t n_tokens, uint32_t slot_id, uint32_t pos_base,
                                      bool is_batched, uint32_t ring_blocks,
                                      const GraphDecodeStep *ind, uint32_t nkvh_in,
                                      uint32_t hd_in) const
{
	const uint32_t nkvh = (nkvh_in > 0u) ? nkvh_in : cfg_.n_kv_heads;
	const uint32_t hd = (hd_in > 0u) ? hd_in : cfg_.head_dim;
	const uint32_t k_rb = static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_k(), hd));
	const uint32_t v_rb = static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_v(), hd));
	const uint32_t use_group32 = (kv_type_uses_group32(state_coord_.kv_type_k()) ||
	                              kv_type_uses_group32(state_coord_.kv_type_v()))
	                                     ? 1u
	                                     : 0u;
	const uint64_t total = (use_group32 != 0u)
	                               ? (static_cast<uint64_t>(n_tokens) * nkvh * (hd >> 5))
	                               : (static_cast<uint64_t>(n_tokens) * nkvh * hd);
	if (total == 0u)
		return 0;
	const unsigned int grid_x = static_cast<unsigned int>((total + 255u) / 256u);
	if (ind)
		return launch(fn_kv_write_paged_ind_, grid_x, 1u, 256u, 0u, k_in, v_in, k_pool,
		              v_pool, block_table_buf_, d_step_args_, n_tokens, nkvh, hd,
		              state_coord_.kv_pool().max_blocks_per_slot(),
		              static_cast<uint32_t>(state_coord_.kv_type_k()),
		              static_cast<uint32_t>(state_coord_.kv_type_v()), k_rb, v_rb,
		              use_group32, ring_blocks);
	return launch(fn_kv_write_paged_, grid_x, 1u, 256u, 0u, k_in, v_in, k_pool, v_pool,
	              block_table_buf_, is_batched ? batch_slots_buf_ : dummy_buf_,
	              is_batched ? batch_positions_buf_ : dummy_buf_, n_tokens, nkvh, hd, slot_id,
	              pos_base, state_coord_.kv_pool().max_blocks_per_slot(),
	              static_cast<uint32_t>(state_coord_.kv_type_k()),
	              static_cast<uint32_t>(state_coord_.kv_type_v()), k_rb, v_rb,
	              is_batched ? 1u : 0u, use_group32, ring_blocks);
}
int HipBackend::launch_gqa_paged_or_splitk(
	void *q_in, void *k_pool, void *v_pool, void *gate_in, void *out_buf, uint32_t n_items,
	uint32_t slot_id, uint32_t pos_base, uint32_t max_seq, bool has_output_gate,
	bool is_batched, uint32_t sliding_window, uint32_t ring_blocks, void *sinks,
	const GraphDecodeStep *ind, uint32_t nkvh_in, uint32_t hd_in, void *bidir_max_k) const
{
	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = (nkvh_in > 0u) ? nkvh_in : cfg_.n_kv_heads;
	const uint32_t hd = (hd_in > 0u) ? hd_in : cfg_.head_dim;
	const float attn_scale = cfg_.effective_attn_scale();
	const float softcap = cfg_.attn_logit_softcap;
	const unsigned int sh = align16_u32(4u * static_cast<size_t>(hd) * sizeof(float));
	const uint32_t has_gate = has_output_gate ? 1u : 0u;
	const uint32_t batched_u = is_batched ? 1u : 0u;
	const uint32_t has_sinks = (sinks != nullptr) ? 1u : 0u;
	const uint32_t max_blks = state_coord_.kv_pool().max_blocks_per_slot();
	const uint32_t kv_tk = static_cast<uint32_t>(state_coord_.kv_type_k());
	const uint32_t kv_tv = static_cast<uint32_t>(state_coord_.kv_type_v());
	const uint32_t k_rb = static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_k(), hd));
	const uint32_t v_rb = static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_v(), hd));
	const uint32_t chunked_u = cfg_.swa_is_chunked ? 1u : 0u;
	void *slots_p = is_batched ? batch_slots_buf_ : dummy_buf_;
	void *pos_p = is_batched ? batch_positions_buf_ : dummy_buf_;
	void *gate_p = has_output_gate ? gate_in : dummy_buf_;
	void *sinks_p = (has_sinks != 0u) ? sinks : dummy_buf_;
	void *bidir_p = (!is_batched && !ind && sliding_window > 0u) ? bidir_max_k : nullptr;

	/* Tiled paged FlashAttention: single-sequence prefill of >= 16 tokens on a non-scalar path. */
	if (active_matmul_path() != MatmulPath::Scalar &&
	    flash_attn_prefill_eligible(n_items, hd, is_batched)) {
		hipFunction_t fn_flash = nullptr;
		switch (hd) {
		case 64u:
			fn_flash = fn_gqa_paged_flash_d64_;
			break;
		case 128u:
			fn_flash = fn_gqa_paged_flash_d128_;
			break;
		case 256u:
			fn_flash = fn_gqa_paged_flash_d256_;
			break;
		default:
			break;
		}
		if (fn_flash) {
			const unsigned int flash_gy =
				(n_items + kHipFlashAttnTileQ - 1u) / kHipFlashAttnTileQ;
			return launch(fn_flash, nh, flash_gy, 128u, 0u, q_in, k_pool, v_pool,
			              block_table_buf_, gate_p, out_buf, n_items, nh, nkvh, slot_id,
			              pos_base, max_blks, kv_tk, kv_tv, k_rb, v_rb, has_gate,
			              attn_scale, softcap, sliding_window, ring_blocks, sinks_p,
			              has_sinks, chunked_u, bidir_p);
		}
	}

	/* A graph step uses the split count it was keyed with; the indirect kernels read slot and KV rows from DecodeStepArgs. */
	const uint32_t eff_seq =
		(sliding_window > 0u) ? std::min(max_seq, sliding_window) : max_seq;
	const uint32_t n_splits =
		ind ? ind->n_splits
		    : (bidir_p ? 1u : attention_split_count(n_items, eff_seq, nkvh, hd));

	if (n_splits <= 1u) {
		if (ind)
			return launch(fn_gqa_paged_ind_, nh, n_items, 128u, sh, q_in, k_pool,
			              v_pool, block_table_buf_, gate_p, out_buf, d_step_args_,
			              n_items, nh, nkvh, hd, max_blks, kv_tk, kv_tv, k_rb, v_rb,
			              has_gate, attn_scale, softcap, sliding_window, ring_blocks,
			              sinks_p, has_sinks, chunked_u);
		return launch(fn_gqa_paged_, nh, n_items, 128u, sh, q_in, k_pool, v_pool,
		              block_table_buf_, gate_p, out_buf, slots_p, pos_p, n_items, nh, nkvh,
		              hd, slot_id, pos_base, max_blks, kv_tk, kv_tv, k_rb, v_rb, has_gate,
		              batched_u, attn_scale, softcap, sliding_window, ring_blocks, sinks_p,
		              has_sinks, chunked_u, bidir_p);
	}

	const uint32_t grp_sz = gqa_splitk_group_size(nkvh, hd);
	const bool use_gqa_grouped =
		(grp_sz >= 2u) && (ind ? (fn_gqa_paged_splitk_gqa_ind_ != nullptr)
	                               : (fn_gqa_paged_splitk_gqa_ != nullptr));
	int rc = 0;
	if (use_gqa_grouped) {
		const uint32_t n_groups = nh / grp_sz;
		rc = ind ? launch3d(fn_gqa_paged_splitk_gqa_ind_, n_groups, n_items, n_splits, 128u,
		                    sh, q_in, k_pool, v_pool, block_table_buf_, splitk_o_buf_,
		                    splitk_ml_buf_, d_step_args_, n_items, nh, nkvh, hd, max_blks,
		                    kv_tk, kv_tv, k_rb, v_rb, n_splits, attn_scale, softcap,
		                    sliding_window, ring_blocks, chunked_u)
		         : launch3d(fn_gqa_paged_splitk_gqa_, n_groups, n_items, n_splits, 128u, sh,
		                    q_in, k_pool, v_pool, block_table_buf_, splitk_o_buf_,
		                    splitk_ml_buf_, slots_p, pos_p, n_items, nh, nkvh, hd, slot_id,
		                    pos_base, max_blks, kv_tk, kv_tv, k_rb, v_rb, batched_u,
		                    n_splits, attn_scale, softcap, sliding_window, ring_blocks,
		                    chunked_u);
	} else {
		rc = ind ? launch3d(fn_gqa_paged_splitk_ind_, nh, n_items, n_splits, 128u, sh, q_in,
		                    k_pool, v_pool, block_table_buf_, splitk_o_buf_, splitk_ml_buf_,
		                    d_step_args_, n_items, nh, nkvh, hd, max_blks, kv_tk, kv_tv,
		                    k_rb, v_rb, n_splits, attn_scale, softcap, sliding_window,
		                    ring_blocks, chunked_u)
		         : launch3d(fn_gqa_paged_splitk_, nh, n_items, n_splits, 128u, sh, q_in,
		                    k_pool, v_pool, block_table_buf_, splitk_o_buf_, splitk_ml_buf_,
		                    slots_p, pos_p, n_items, nh, nkvh, hd, slot_id, pos_base,
		                    max_blks, kv_tk, kv_tv, k_rb, v_rb, batched_u, n_splits,
		                    attn_scale, softcap, sliding_window, ring_blocks, chunked_u);
	}
	if (rc != 0)
		return rc;
	return launch(fn_gqa_splitk_reduce_, nh, n_items, 128u, 0u, splitk_o_buf_, splitk_ml_buf_,
	              gate_p, out_buf, n_items, nh, hd, n_splits, has_gate, kv_tv, sinks_p,
	              has_sinks);
}
int HipBackend::launch_qsa_sparse_attn(void *q_in, void *k_pool, void *v_pool, void *gate_in,
                                       void *out_buf, uint32_t n_tokens, uint32_t slot_id,
                                       uint32_t pos, uint32_t qsa_kpool, uint32_t n_sel_blk,
                                       bool has_output_gate, const GraphDecodeStep *ind) const
{
	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = cfg_.n_kv_heads;
	const uint32_t hd = cfg_.head_dim;
	const float attn_scale = 1.0f / std::sqrtf(static_cast<float>(hd));
	const unsigned int sh = align16_u32(4u * static_cast<size_t>(hd) * sizeof(float));
	const uint32_t has_gate = has_output_gate ? 1u : 0u;
	const uint32_t max_blks = state_coord_.kv_pool().max_blocks_per_slot();
	const uint32_t kv_tk = static_cast<uint32_t>(state_coord_.kv_type_k());
	const uint32_t kv_tv = static_cast<uint32_t>(state_coord_.kv_type_v());
	const uint32_t k_rb = static_cast<uint32_t>(state_coord_.k_row_bytes());
	const uint32_t v_rb = static_cast<uint32_t>(state_coord_.v_row_bytes());
	void *gate_p = has_output_gate ? gate_in : dummy_buf_;

	const uint32_t eff_attend =
		std::min<uint32_t>(pos + n_tokens, cfg_.indexer_top_k + qsa_kpool);
	const uint32_t n_splits =
		ind ? ind->qsa_n_splits
		    : (fn_gqa_attn_sparse_splitk_ ? attention_split_count(n_tokens, eff_attend)
	                                          : 1u);

	if (n_splits <= 1u) {
		if (ind) {
			return launch(fn_gqa_attn_sparse_ind_, nh, n_tokens, 128u, sh, q_in, k_pool,
			              v_pool, block_table_buf_, gate_p, qsa_sel_blocks_buf_,
			              qsa_sel_counts_buf_, out_buf, d_step_args_, n_tokens, nh,
			              nkvh, hd, max_blks, kv_tk, kv_tv, k_rb, v_rb, has_gate,
			              qsa_kpool, n_sel_blk, attn_scale);
		}
		return launch(fn_gqa_attn_sparse_, nh, n_tokens, 128u, sh, q_in, k_pool, v_pool,
		              block_table_buf_, gate_p, qsa_sel_blocks_buf_, qsa_sel_counts_buf_,
		              out_buf, n_tokens, nh, nkvh, hd, slot_id, pos, max_blks, kv_tk, kv_tv,
		              k_rb, v_rb, has_gate, qsa_kpool, n_sel_blk, attn_scale);
	}

	int rc = 0;
	if (ind) {
		rc = launch3d(fn_gqa_attn_sparse_splitk_ind_, nh, n_tokens, n_splits, 128u, sh,
		              q_in, k_pool, v_pool, block_table_buf_, qsa_sel_blocks_buf_,
		              qsa_sel_counts_buf_, splitk_o_buf_, splitk_ml_buf_, d_step_args_,
		              n_tokens, nh, nkvh, hd, max_blks, kv_tk, kv_tv, k_rb, v_rb, qsa_kpool,
		              n_sel_blk, n_splits, attn_scale);
	} else {
		rc = launch3d(fn_gqa_attn_sparse_splitk_, nh, n_tokens, n_splits, 128u, sh, q_in,
		              k_pool, v_pool, block_table_buf_, qsa_sel_blocks_buf_,
		              qsa_sel_counts_buf_, splitk_o_buf_, splitk_ml_buf_, n_tokens, nh,
		              nkvh, hd, slot_id, pos, max_blks, kv_tk, kv_tv, k_rb, v_rb, qsa_kpool,
		              n_sel_blk, n_splits, attn_scale);
	}
	if (rc != 0)
		return rc;
	void *sinks_p = dummy_buf_;
	uint32_t has_sinks = 0u;
	return launch(fn_gqa_splitk_reduce_, nh, n_tokens, 128u, 0u, splitk_o_buf_, splitk_ml_buf_,
	              gate_p, out_buf, n_tokens, nh, hd, n_splits, has_gate, kv_tv, sinks_p,
	              has_sinks);
}

} /* namespace cinder::hip_internal */
