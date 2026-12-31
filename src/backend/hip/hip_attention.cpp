/*
 * Cinder: backend/hip/hip_attention.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cmath>

namespace cinder::hip_internal
{

int HipBackend::run_full_attention(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
                                   uint32_t n_tokens, uint32_t slot_id, bool is_mtp,
                                   const GraphDecodeStep *ind, void *norm_in) const
{
	void *attn_in = norm_in ? norm_in : x_norm_buf_;
	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = (lw.n_kv_heads > 0u) ? lw.n_kv_heads : cfg_.n_kv_heads;
	const uint32_t hd = (lw.head_dim > 0u) ? lw.head_dim : cfg_.head_dim;
	const uint32_t rdim = !cfg_.layer_head_dims.empty()
	                              ? hd
	                              : ((cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd);
	const bool owns_kv = is_mtp || (lw.kv_source_layer < 0);
	const HipLayerState *kv_st_ptr = &st;
	if (!owns_kv) {
		const uint32_t src_gl = static_cast<uint32_t>(lw.kv_source_layer);
		if (src_gl < layer_start_ || src_gl >= layer_end_)
			return -EINVAL;
		kv_st_ptr = &states_[src_gl - layer_start_];
	}
	const HipLayerState &kv_st = *kv_st_ptr;

	void *q_active = nullptr;
	int rc = run_full_attention_qkv_prep(lw, n_tokens, &q_active, attn_in);
	if (rc != 0)
		return rc;

	if (cfg_.layer_uses_rope(lw.layer_index) && rdim >= 2u) {
		const uint32_t neox = cfg_.rope_neox ? 1u : 0u;

		const void *inv_freq = rope_table_for(st);
		const float mscale = rope_mscale_for(st);
		if (pending_mrope_tokens_ == n_tokens && !ind) {
			rc = launch_rope_mrope(q_active, n_tokens, nh, hd, rdim, neox, inv_freq,
			                       mscale);
			if (rc != 0)
				return rc;
			if (owns_kv) {
				rc = launch_rope_mrope(k_buf_, n_tokens, nkvh, hd, rdim, neox,
				                       inv_freq, mscale);
				if (rc != 0)
					return rc;
			}
		} else {
			const uint32_t rope_pos = rope_position(slot_id, pos);
			rc = launch_rope(q_active, n_tokens, nh, hd, rdim, rope_pos, neox,
			                 ind != nullptr, inv_freq, mscale);
			if (rc != 0)
				return rc;
			if (owns_kv) {
				rc = launch_rope(k_buf_, n_tokens, nkvh, hd, rdim, rope_pos, neox,
				                 ind != nullptr, inv_freq, mscale);
				if (rc != 0)
					return rc;
			}
		}
	}
	if (cfg_.layer_uses_weightless_qk_norm(lw.layer_index)) {
		rc = launch_rmsnorm(q_active, 0u, nullptr, q_active, n_tokens * nh, hd,
		                    cfg_.rms_eps);
		if (rc != 0)
			return rc;
		if (owns_kv) {
			rc = launch_rmsnorm(k_buf_, 0u, nullptr, k_buf_, n_tokens * nkvh, hd,
			                    cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
	}
	if (owns_kv && cfg_.has_v_norm_weightless) {
		rc = launch_rmsnorm(v_buf_, 0u, nullptr, v_buf_, n_tokens * nkvh, hd, cfg_.rms_eps);
		if (rc != 0)
			return rc;
	}
	if (cfg_.layer_uses_attn_temp(lw.layer_index)) {
		rc = launch_q_temp_scale(q_active, n_tokens, nh, hd, pos,
		                         /*is_batched=*/false, ind != nullptr);
		if (rc != 0)
			return rc;
	}

	/* Slot-0-only MTP uses legacy contiguous FP16 KV cache */
	if (is_mtp) {
		const uint32_t kv_total = n_tokens * nkvh * hd;
		if (kv_total > 0u) {
			rc = launch(fn_kv_write_, (kv_total + 255u) / 256u, 1u, 256u, 0u, k_buf_,
			            v_buf_, st.k_cache, st.v_cache, n_tokens, nkvh, hd, pos);
			if (rc != 0)
				return rc;
		}
		const unsigned int shared_bytes =
			align16_u32(4u * static_cast<size_t>(hd) * sizeof(float));
		rc = launch(fn_gqa_attn_, nh, n_tokens, 128u, shared_bytes, q_active, st.k_cache,
		            st.v_cache, lw.has_output_gate ? gate_buf_ : dummy_buf_, attn_out_buf_,
		            n_tokens, nh, nkvh, hd, pos, lw.has_output_gate ? 1u : 0u,
		            1.0f / std::sqrtf(static_cast<float>(hd)));
		if (rc != 0)
			return rc;
		return launch_matmul(attn_out_buf_, n_tokens, lw.attn_output, lw.attn_output_bias,
		                     proj_buf_);
	}

	/* Write K, V into head-major paged KV pools when this layer owns its KV cache */
	if (owns_kv) {
		rc = launch_kv_write_paged(k_buf_, v_buf_, kv_st.k_pool, kv_st.v_pool, n_tokens,
		                           slot_id, pos, /*is_batched=*/false, kv_st.ring_blocks,
		                           ind, nkvh, hd);
		if (rc != 0)
			return rc;
	}

	/* QSA sparse indexer update & optional sparse attention */
	bool run_sparse = false;
	if (lw.has_qsa) {
		const uint32_t idx_nh = cfg_.indexer_n_heads;
		const uint32_t idx_hd = cfg_.indexer_head_dim;
		void *idx_raw_slot = slot_ptr(st.idx_k_raw, slot_id, st.idx_k_raw_bytes);
		void *idx_pool_slot = slot_ptr(st.idx_k_pool, slot_id, st.idx_k_pool_bytes);

		if (lw.has_fused_idx_qk) {
			rc = launch_matmul_split_pair(attn_in, n_tokens, lw.idx_qk, idx_nh * idx_hd,
			                              idx_hd, qsa_q_buf_, qsa_k_buf_);
		} else {
			rc = launch_matmul(attn_in, n_tokens, lw.idx_k, nullptr, qsa_k_buf_);
		}
		if (rc != 0)
			return rc;
		{
			const uint32_t total = n_tokens * idx_hd;
			if (ind) {
				rc = launch(fn_qsa_write_raw_ind_, (total + 255u) / 256u, 1u, 256u,
				            0u, qsa_k_buf_, idx_raw_slot, d_step_args_, n_tokens,
				            idx_hd);
			} else {
				rc = launch(fn_qsa_write_raw_, (total + 255u) / 256u, 1u, 256u, 0u,
				            qsa_k_buf_, idx_raw_slot, n_tokens, idx_hd, pos);
			}
			if (rc != 0)
				return rc;
		}

		if (lw.qsa_kpool > 0u) {
			if (ind) {
				const uint32_t idx_rdim =
					(cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
						? cfg_.rotary_dim
						: idx_hd;
				const unsigned int block = (idx_hd <= 128u) ? 128u : 256u;
				const unsigned int sh =
					align16_u32(static_cast<size_t>(idx_hd) * sizeof(float));
				rc = launch(fn_qsa_pool_ind_, 1u, 1u, block, sh, idx_raw_slot,
				            lw.idx_k_norm_w ? lw.idx_k_norm_w : dummy_buf_,
				            idx_pool_slot, d_step_args_, lw.qsa_kpool, idx_hd,
				            idx_rdim, lw.idx_k_norm_w ? 1u : 0u, cfg_.rms_eps,
				            cfg_.rope_theta);
				if (rc != 0)
					return rc;
			} else {
				const uint32_t b_start = pos / lw.qsa_kpool;
				const uint32_t b_end = (pos + n_tokens) / lw.qsa_kpool;
				if (b_end > b_start) {
					rc = run_qsa_pool_range(lw, st, b_start, b_end, slot_id);
					if (rc != 0)
						return rc;
				}
			}
		}

		if (should_run_qsa_sparse(lw, pos + n_tokens)) {
			run_sparse = true;
			if (!lw.has_fused_idx_qk) {
				rc = launch_matmul(attn_in, n_tokens, lw.idx_q, nullptr,
				                   qsa_q_buf_);
				if (rc != 0)
					return rc;
			}
			if (lw.idx_q_norm_w) {
				rc = launch_rmsnorm(qsa_q_buf_, 0u, lw.idx_q_norm_w, qsa_q_buf_,
				                    n_tokens * idx_nh, idx_hd, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
			const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
			                                  ? cfg_.rotary_dim
			                                  : idx_hd;
			if (idx_rdim >= 2u) {
				rc = launch_rope(qsa_q_buf_, n_tokens, idx_nh, idx_hd, idx_rdim,
				                 pos, 1u, ind != nullptr, d_qsa_rope_inv_freq_,
				                 1.0f);
				if (rc != 0)
					return rc;
			}

			const uint32_t n_sel_blk =
				std::max<uint32_t>(1u, cfg_.indexer_top_k / lw.qsa_kpool);
			const uint32_t max_blk =
				static_cast<uint32_t>(std::max<size_t>(1u, qsa_scores_max_blk_));
			if (ind) {
				rc = launch(fn_qsa_select_ind_, n_tokens, 1u, 256u, 0u, qsa_q_buf_,
				            idx_pool_slot, qsa_scores_buf_, qsa_sel_blocks_buf_,
				            qsa_sel_counts_buf_, d_step_args_, n_tokens, idx_nh,
				            idx_hd, lw.qsa_kpool, cfg_.indexer_top_k, n_sel_blk,
				            max_blk, 1.0f / std::sqrtf(static_cast<float>(idx_hd)));
			} else {
				rc = launch(fn_qsa_select_, n_tokens, 1u, 256u, 0u, qsa_q_buf_,
				            idx_pool_slot, qsa_scores_buf_, qsa_sel_blocks_buf_,
				            qsa_sel_counts_buf_, n_tokens, pos, idx_nh, idx_hd,
				            lw.qsa_kpool, cfg_.indexer_top_k, n_sel_blk, max_blk,
				            1.0f / std::sqrtf(static_cast<float>(idx_hd)));
			}
			if (rc != 0)
				return rc;

			rc = launch_qsa_sparse_attn(
				q_active, st.k_pool, st.v_pool, gate_buf_, attn_out_buf_, n_tokens,
				slot_id, pos, lw.qsa_kpool, n_sel_blk, lw.has_output_gate, ind);
			if (rc != 0)
				return rc;
		}
	}

	/* Paged causal / SWA-bidirectional GQA attention (single-pass or adaptive Split-K) */
	if (!run_sparse) {
		void *bidir_p =
			(!ind && kv_st.sliding_window > 0u && pending_bidir_tokens_ == n_tokens)
				? bidir_max_k_buf_
				: nullptr;
		rc = launch_gqa_paged_or_splitk(
			q_active, kv_st.k_pool, kv_st.v_pool, gate_buf_, attn_out_buf_, n_tokens,
			slot_id, pos, pos + n_tokens, lw.has_output_gate,
			/*is_batched=*/false, kv_st.sliding_window, kv_st.ring_blocks,
			lw.attn_sinks, ind, nkvh, hd, bidir_p);
		if (rc != 0)
			return rc;
	}

	return launch_matmul(attn_out_buf_, n_tokens, lw.attn_output, lw.attn_output_bias,
	                     proj_buf_);
}
int HipBackend::run_full_attention_batched(const HipLayerWeights &lw, HipLayerState &st,
                                           const uint32_t *slot_ids, const uint32_t *positions,
                                           uint32_t n_items, void *norm_in) const
{
	void *attn_in = norm_in ? norm_in : x_norm_buf_;
	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = (lw.n_kv_heads > 0u) ? lw.n_kv_heads : cfg_.n_kv_heads;
	const uint32_t hd = (lw.head_dim > 0u) ? lw.head_dim : cfg_.head_dim;
	const uint32_t rdim = !cfg_.layer_head_dims.empty()
	                              ? hd
	                              : ((cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd);
	const bool owns_kv = (lw.kv_source_layer < 0);
	const HipLayerState *kv_st_ptr = &st;
	if (!owns_kv) {
		const uint32_t src_gl = static_cast<uint32_t>(lw.kv_source_layer);
		if (src_gl < layer_start_ || src_gl >= layer_end_)
			return -EINVAL;
		kv_st_ptr = &states_[src_gl - layer_start_];
	}
	const HipLayerState &kv_st = *kv_st_ptr;

	void *q_active = nullptr;
	int rc = run_full_attention_qkv_prep(lw, n_items, &q_active, attn_in);
	if (rc != 0)
		return rc;

	if (cfg_.layer_uses_rope(lw.layer_index) && rdim >= 2u) {
		const uint32_t half_r = rdim >> 1;
		const uint32_t neox = cfg_.rope_neox ? 1u : 0u;
		/* KV rows keep the linear batch positions; only RoPE reads the MRoPE-shifted ones. */
		void *rope_pos_buf = (cfg_.has_mrope() && batch_rope_positions_buf_)
		                             ? batch_rope_positions_buf_
		                             : batch_positions_buf_;

		const uint32_t q_total = n_items * nh * half_r;
		if (q_total > 0u) {
			rc = launch(fn_rope_batched_, (q_total + 255u) / 256u, 1u, 256u, 0u,
			            q_active, rope_pos_buf, n_items, nh, hd, rdim,
			            rope_table_for(st), rope_mscale_for(st), neox);
			if (rc != 0)
				return rc;
		}

		const uint32_t k_total = n_items * nkvh * half_r;
		if (owns_kv && k_total > 0u) {
			rc = launch(fn_rope_batched_, (k_total + 255u) / 256u, 1u, 256u, 0u, k_buf_,
			            rope_pos_buf, n_items, nkvh, hd, rdim, rope_table_for(st),
			            rope_mscale_for(st), neox);
			if (rc != 0)
				return rc;
		}
	}
	if (cfg_.layer_uses_weightless_qk_norm(lw.layer_index)) {
		rc = launch_rmsnorm(q_active, 0u, nullptr, q_active, n_items * nh, hd,
		                    cfg_.rms_eps);
		if (rc != 0)
			return rc;
		if (owns_kv) {
			rc = launch_rmsnorm(k_buf_, 0u, nullptr, k_buf_, n_items * nkvh, hd,
			                    cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
	}
	if (owns_kv && cfg_.has_v_norm_weightless) {
		rc = launch_rmsnorm(v_buf_, 0u, nullptr, v_buf_, n_items * nkvh, hd, cfg_.rms_eps);
		if (rc != 0)
			return rc;
	}
	if (cfg_.layer_uses_attn_temp(lw.layer_index)) {
		rc = launch_q_temp_scale(q_active, n_items, nh, hd, 0u,
		                         /*is_batched=*/true, /*use_step_args=*/false);
		if (rc != 0)
			return rc;
	}

	if (owns_kv) {
		rc = launch_kv_write_paged(k_buf_, v_buf_, kv_st.k_pool, kv_st.v_pool, n_items, 0u,
		                           0u, /*is_batched=*/true, kv_st.ring_blocks, nullptr,
		                           nkvh, hd);
		if (rc != 0)
			return rc;
	}

	bool any_sparse = false;
	if (lw.has_qsa) {
		const uint32_t idx_nh = cfg_.indexer_n_heads;
		const uint32_t idx_hd = cfg_.indexer_head_dim;

		if (lw.has_fused_idx_qk) {
			rc = launch_matmul_split_pair(attn_in, n_items, lw.idx_qk, idx_nh * idx_hd,
			                              idx_hd, qsa_q_buf_, qsa_k_buf_);
		} else {
			rc = launch_matmul(attn_in, n_items, lw.idx_k, nullptr, qsa_k_buf_);
		}
		if (rc != 0)
			return rc;
		for (uint32_t i = 0u; i < n_items; i++) {
			const uint32_t sid = slot_ids[i];
			const uint32_t pos_i = positions[i];
			rc = launch(fn_qsa_write_raw_, (idx_hd + 255u) / 256u, 1u, 256u, 0u,
			            ptr_add_bytes(qsa_k_buf_,
			                          static_cast<size_t>(i) * idx_hd * sizeof(float)),
			            slot_ptr(st.idx_k_raw, sid, st.idx_k_raw_bytes), 1u, idx_hd,
			            pos_i);
			if (rc != 0)
				return rc;

			if (lw.qsa_kpool > 0u) {
				const uint32_t b_start = pos_i / lw.qsa_kpool;
				const uint32_t b_end = (pos_i + 1u) / lw.qsa_kpool;
				if (b_end > b_start) {
					rc = run_qsa_pool_range(lw, st, b_start, b_end, sid);
					if (rc != 0)
						return rc;
				}
			}
			if (should_run_qsa_sparse(lw, pos_i + 1u))
				any_sparse = true;
		}

		if (any_sparse) {
			if (!lw.has_fused_idx_qk) {
				rc = launch_matmul(attn_in, n_items, lw.idx_q, nullptr, qsa_q_buf_);
				if (rc != 0)
					return rc;
			}
			if (lw.idx_q_norm_w) {
				rc = launch_rmsnorm(qsa_q_buf_, 0u, lw.idx_q_norm_w, qsa_q_buf_,
				                    n_items * idx_nh, idx_hd, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
			const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
			                                  ? cfg_.rotary_dim
			                                  : idx_hd;
			if (idx_rdim >= 2u) {
				const uint32_t tot = n_items * idx_nh * (idx_rdim >> 1);
				rc = launch(fn_rope_batched_, (tot + 255u) / 256u, 1u, 256u, 0u,
				            qsa_q_buf_, batch_positions_buf_, n_items, idx_nh,
				            idx_hd, idx_rdim, d_qsa_rope_inv_freq_, 1.0f, 1u);
				if (rc != 0)
					return rc;
			}

			const uint32_t n_sel_blk =
				std::max<uint32_t>(1u, cfg_.indexer_top_k / lw.qsa_kpool);
			const uint32_t max_blk =
				static_cast<uint32_t>(std::max<size_t>(1u, qsa_scores_max_blk_));
			const float idx_scale = 1.0f / std::sqrtf(static_cast<float>(idx_hd));

			for (uint32_t i = 0u; i < n_items; i++) {
				const uint32_t sid = slot_ids[i];
				const uint32_t pos_i = positions[i];
				const size_t q_off =
					static_cast<size_t>(i) * nh * hd * sizeof(float);
				void *qp_i = ptr_add_bytes(q_active, q_off);
				void *gp_i = lw.has_output_gate ? ptr_add_bytes(gate_buf_, q_off)
				                                : dummy_buf_;
				void *op_i = ptr_add_bytes(attn_out_buf_, q_off);

				if (should_run_qsa_sparse(lw, pos_i + 1u)) {
					void *q_idx_i = ptr_add_bytes(
						qsa_q_buf_, static_cast<size_t>(i) * idx_nh *
								    idx_hd * sizeof(float));
					void *kp =
						slot_ptr(st.idx_k_pool, sid, st.idx_k_pool_bytes);
					rc = launch(fn_qsa_select_, 1u, 1u, 256u, 0u, q_idx_i, kp,
					            qsa_scores_buf_, qsa_sel_blocks_buf_,
					            qsa_sel_counts_buf_, 1u, pos_i, idx_nh, idx_hd,
					            lw.qsa_kpool, cfg_.indexer_top_k, n_sel_blk,
					            max_blk, idx_scale);
					if (rc != 0)
						return rc;

					rc = launch_qsa_sparse_attn(
						qp_i, st.k_pool, st.v_pool, gp_i, op_i, 1u, sid,
						pos_i, lw.qsa_kpool, n_sel_blk, lw.has_output_gate);
					if (rc != 0)
						return rc;
				} else {
					rc = launch_gqa_paged_or_splitk(
						qp_i, st.k_pool, st.v_pool, gp_i, op_i, 1u, sid,
						pos_i, pos_i + 1u, lw.has_output_gate,
						/*is_batched=*/false, st.sliding_window,
						st.ring_blocks, lw.attn_sinks);
					if (rc != 0)
						return rc;
				}
			}
		}
	}

	if (!any_sparse) {
		uint32_t max_seq = 0u;
		for (uint32_t i = 0u; i < n_items; i++)
			max_seq = std::max(max_seq, positions[i] + 1u);
		rc = launch_gqa_paged_or_splitk(
			q_active, kv_st.k_pool, kv_st.v_pool, gate_buf_, attn_out_buf_, n_items, 0u,
			0u, max_seq, lw.has_output_gate, /*is_batched=*/true, kv_st.sliding_window,
			kv_st.ring_blocks, lw.attn_sinks, nullptr, nkvh, hd);
		if (rc != 0)
			return rc;
	}

	return launch_matmul(attn_out_buf_, n_items, lw.attn_output, lw.attn_output_bias,
	                     proj_buf_);
}

} /* namespace cinder::hip_internal */
