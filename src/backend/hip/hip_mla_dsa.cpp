/*
 * Cinder: backend/hip/hip_mla_dsa.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "core/glm5_model.h"
#include "core/kv_types.h"
#include "core/mla_model.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/kv_block_pool.h"
#include "core/model_config.h"

namespace cinder::hip_internal
{

uint32_t HipBackend::mla_split_count(uint32_t n_items, uint32_t max_seq) const
{
	return std::clamp(choose_split_k(max_seq, cfg_.n_heads, n_items, kHipSplitKTargetWg), 1u,
	                  mla_splitk_cap_);
}
MlaCacheView HipBackend::mla_cache_view(bool contiguous) const
{
	MlaCacheView v{};
	v.kv_type = contiguous ? static_cast<uint32_t>(KvCacheType::F16)
	                       : static_cast<uint32_t>(state_coord_.kv_type_k());
	v.row_bytes = contiguous ? static_cast<uint32_t>(cfg_.mla.kv_row_elems() * sizeof(uint16_t))
	                         : static_cast<uint32_t>(state_coord_.k_row_bytes());
	v.max_blocks =
		state_coord_.has_paged_kv() ? state_coord_.kv_pool().max_blocks_per_slot() : 0u;
	return v;
}
/* RoPE of the positional slice of n_tokens x n_heads vectors (q heads, or the single shared k_pe row). */
int HipBackend::launch_mla_rope(void *vec, uint32_t n_tokens, uint32_t n_heads, uint32_t row_stride,
                                uint32_t head_stride, uint32_t rope_offset, uint32_t pos_base,
                                bool batched) const
{
	const MlaParams &p = cfg_.mla;
	const uint32_t rope = p.rope_dim();
	const uint64_t total = static_cast<uint64_t>(n_tokens) * n_heads * (rope >> 1);
	if (total == 0u)
		return 0;
	return launch(fn_mla_rope_, static_cast<unsigned int>((total + 255u) / 256u), 1u, 256u, 0u,
	              vec, mla_inv_freq_buf_, batched ? batch_positions_buf_ : dummy_buf_, n_tokens,
	              n_heads, row_stride, head_stride, rope_offset, rope, pos_base,
	              batched ? 1u : 0u, p.rope_yarn_mscale, p.rope_interleave ? 0u : 1u);
}
/* kv_a RMSNorm of c_kv + the finished [c_kv | k_pe] row into the latent cache (paged pool or contiguous MTP cache). */
int HipBackend::launch_mla_kv_commit(const HipLayerWeights &lw, void *k_cache, uint32_t n_tokens,
                                     uint32_t slot_id, uint32_t pos_base, bool batched,
                                     bool contiguous) const
{
	const MlaParams &p = cfg_.mla;
	const MlaCacheView view = mla_cache_view(contiguous);
	return launch(fn_mla_kv_commit_, n_tokens, 1u, 256u, 0u, mla_kv_raw_buf_,
	              lw.mla_kv_a_norm_w, k_cache, block_table_buf_ ? block_table_buf_ : dummy_buf_,
	              batched ? batch_slots_buf_ : dummy_buf_,
	              batched ? batch_positions_buf_ : dummy_buf_, n_tokens, p.kv_lora_rank,
	              p.rope_dim(), p.kv_row_elems(), slot_id, pos_base, view.max_blocks,
	              view.kv_type, view.row_bytes, batched ? 1u : 0u, contiguous ? 1u : 0u,
	              cfg_.rms_eps);
}
/* q / kv_a projections, RoPE and the latent-row commit of n_tokens tokens; their attention follows. */
int HipBackend::mla_project_and_commit(const HipLayerWeights &lw, HipLayerState &st,
                                       uint32_t n_tokens, uint32_t slot_id, uint32_t pos,
                                       bool batched, bool is_mtp) const
{
	const MlaParams &p = cfg_.mla;
	const uint32_t H = cfg_.n_heads;
	const uint32_t dq = p.qk_head_dim();
	const uint32_t rope = p.rope_dim();
	const uint32_t row = p.kv_row_elems();

	int rc = 0;
	if (lw.mla_q_lora) {
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.mla_q_a, lw.mla_q_a_bias, mla_qa_buf_);
		if (rc != 0)
			return rc;
		rc = launch_rmsnorm(mla_qa_buf_, 0u, lw.mla_q_a_norm_w, mla_qan_buf_, n_tokens,
		                    p.q_lora_rank, cfg_.rms_eps);
		if (rc != 0)
			return rc;
		rc = launch_matmul(mla_qan_buf_, n_tokens, lw.mla_q_b, nullptr, mla_q_buf_);
	} else {
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.mla_q, lw.mla_q_bias, mla_q_buf_);
	}
	if (rc != 0)
		return rc;
	rc = launch_matmul(x_norm_buf_, n_tokens, lw.mla_kv_a, lw.mla_kv_a_bias, mla_kv_raw_buf_);
	if (rc != 0)
		return rc;

	if (rope > 0u) {
		rc = launch_mla_rope(mla_q_buf_, n_tokens, H, H * dq, dq, p.qk_nope_head_dim, pos,
		                     batched);
		if (rc != 0)
			return rc;
		rc = launch_mla_rope(mla_kv_raw_buf_, n_tokens, 1u, row, 0u, p.kv_lora_rank, pos,
		                     batched);
		if (rc != 0)
			return rc;
	}
	return launch_mla_kv_commit(lw, is_mtp ? st.k_cache : st.k_pool, n_tokens, slot_id, pos,
	                            batched, is_mtp);
}
/*
 * Absorbed attention (the decode formulation): the query moves into the latent space
 * (q_abs = W_UK^T q_nope), Split-K FlashDecoding reads only the compressed rows, and W_UV maps the latent
 * output back per head. Serves decode, small chunks, batched slots and prefill without matrix cores.
 * Batched items sit at positions batch_positions_buf_[i] of slot batch_slots_buf_[i]; an unbatched call
 * covers positions [pos_base, pos_base + n_items) of slot_id in sub-chunks of mla_abs_items() tokens.
 */
int HipBackend::mla_attend_absorbed(const HipLayerWeights &lw, void *k_cache, uint32_t n_items,
                                    uint32_t slot_id, uint32_t pos_base, bool batched,
                                    uint32_t batched_max_seq, bool contiguous) const
{
	if (!splitk_o_buf_ || !splitk_ml_buf_ || !mla_qabs_buf_ || !mla_olat_buf_)
		return -EINVAL;
	const MlaParams &p = cfg_.mla;
	const MlaCacheView view = mla_cache_view(contiguous);
	const uint32_t H = cfg_.n_heads;
	const uint32_t nope = p.qk_nope_head_dim;
	const uint32_t rope = p.rope_dim();
	const uint32_t dq = p.qk_head_dim();
	const uint32_t dv = p.v_head_dim;
	const uint32_t kvl = p.kv_lora_rank;
	void *bt = block_table_buf_ ? block_table_buf_ : dummy_buf_;
	void *w_kvb = lw.mla_kv_b.bufs[0];

	for (uint32_t off = 0u; off < n_items; off += mla_abs_items()) {
		const uint32_t n = std::min(mla_abs_items(), n_items - off);
		void *q_c = ptr_add_bytes(mla_q_buf_,
		                          static_cast<size_t>(off) * H * dq * sizeof(float));
		void *attn_c = ptr_add_bytes(mla_attn_buf_,
		                             static_cast<size_t>(off) * H * dv * sizeof(float));
		void *slots_c = batched ? ptr_add_bytes(batch_slots_buf_,
		                                        static_cast<size_t>(off) * sizeof(uint32_t))
		                        : dummy_buf_;
		void *poss_c = batched ? ptr_add_bytes(batch_positions_buf_,
		                                       static_cast<size_t>(off) * sizeof(uint32_t))
		                       : dummy_buf_;
		const uint32_t max_seq = batched ? batched_max_seq : (pos_base + off + n);
		const uint32_t ns = mla_split_count(n, max_seq);

		int rc = launch3d(fn_mla_absorb_q_, H, n, (kvl + 127u) / 128u, 128u, 0u, q_c, w_kvb,
		                  mla_qabs_buf_, n, H, nope, dv, kvl, dq);
		if (rc != 0)
			return rc;
		rc = launch3d(fn_mla_p1_, H, n, ns, 128u, 0u, mla_qabs_buf_, q_c, k_cache, bt,
		              splitk_o_buf_, splitk_ml_buf_, slots_c, poss_c, n, H, kvl, rope, dq,
		              nope, slot_id, pos_base + off, view.max_blocks, view.kv_type,
		              view.row_bytes, batched ? 1u : 0u, contiguous ? 1u : 0u, ns,
		              p.attn_scale);
		if (rc != 0)
			return rc;
		rc = launch(fn_mla_p2_, H, n, 128u, 0u, splitk_o_buf_, splitk_ml_buf_,
		            mla_olat_buf_, n, H, kvl, ns, view.kv_type);
		if (rc != 0)
			return rc;
		rc = launch3d(fn_mla_absorb_o_, H, n, (dv + 15u) / 16u, 128u, 0u, mla_olat_buf_,
		              w_kvb, attn_c, n, H, nope, dv, kvl);
		if (rc != 0)
			return rc;
	}
	return 0;
}
/*
 * Decompressed attention (the prefill formulation): the latent rows [0, pos + n_tokens) are dequantized chunk
 * by chunk, expanded to per-head k_nope | v by the dense kv_b matmul, and attended by the matrix-core flash
 * kernel, whose running softmax state carries across the chunks. Reads the same rows decode reads.
 */
int HipBackend::mla_attend_decompressed(const HipLayerWeights &lw, void *k_cache, uint32_t n_tokens,
                                        uint32_t slot_id, uint32_t pos, bool contiguous) const
{
	const MlaParams &p = cfg_.mla;
	const MlaCacheView view = mla_cache_view(contiguous);
	const uint32_t H = cfg_.n_heads;
	const uint32_t nope = p.qk_nope_head_dim;
	const uint32_t rope = p.rope_dim();
	const uint32_t dv = p.v_head_dim;
	const uint32_t kvl = p.kv_lora_rank;
	void *bt = block_table_buf_ ? block_table_buf_ : dummy_buf_;
	const uint32_t total = pos + n_tokens;

	for (uint32_t c0 = 0u; c0 < total; c0 += mla_chunk_keys_) {
		const uint32_t nk = std::min(mla_chunk_keys_, total - c0);
		int rc = launch(fn_mla_gather_, nk, 1u, 256u, 0u, k_cache, bt, mla_ckv_buf_,
		                mla_kpe_buf_, nk, c0, kvl, rope, slot_id, view.max_blocks,
		                view.kv_type, view.row_bytes, contiguous ? 1u : 0u);
		if (rc != 0)
			return rc;
		rc = launch_matmul(mla_ckv_buf_, nk, lw.mla_kv_b, nullptr, mla_kvb_buf_);
		if (rc != 0)
			return rc;
		rc = launch(fn_mla_flash_, H,
		            (n_tokens + kHipFlashAttnTileQ - 1u) / kHipFlashAttnTileQ, 128u, 0u,
		            mla_q_buf_, mla_kvb_buf_, mla_kpe_buf_, mla_attn_buf_, mla_ml_buf_,
		            n_tokens, H, nope, rope, dv, pos, c0, nk, (c0 == 0u) ? 1u : 0u,
		            (c0 + nk >= total) ? 1u : 0u, p.attn_scale);
		if (rc != 0)
			return rc;
	}
	return 0;
}
/* One MLA attention sublayer for n_tokens consecutive tokens of one slot (or of the slot-0 MTP block). */
int HipBackend::run_mla_attention(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
                                  uint32_t n_tokens, uint32_t slot_id, bool is_mtp) const
{
	int rc = mla_project_and_commit(lw, st, n_tokens, slot_id, pos, /*batched=*/false, is_mtp);
	if (rc != 0)
		return rc;
	void *k_cache = is_mtp ? st.k_cache : st.k_pool;
	rc = mla_decompress_prefill_ok(n_tokens)
	             ? mla_attend_decompressed(lw, k_cache, n_tokens, slot_id, pos, is_mtp)
	             : mla_attend_absorbed(lw, k_cache, n_tokens, slot_id, pos, /*batched=*/false,
	                                   0u, is_mtp);
	if (rc != 0)
		return rc;
	return launch_matmul(mla_attn_buf_, n_tokens, lw.attn_output, lw.attn_output_bias,
	                     proj_buf_);
}
/* One MLA attention sublayer for n_items single-token decode items of distinct slots (batched decode). */
int HipBackend::run_mla_attention_batched(const HipLayerWeights &lw, HipLayerState &st,
                                          const uint32_t *positions, uint32_t n_items) const
{
	int rc =
		mla_project_and_commit(lw, st, n_items, 0u, 0u, /*batched=*/true, /*is_mtp=*/false);
	if (rc != 0)
		return rc;
	uint32_t max_seq = 0u;
	for (uint32_t i = 0u; i < n_items; i++)
		max_seq = std::max(max_seq, positions[i] + 1u);
	rc = mla_attend_absorbed(lw, st.k_pool, n_items, 0u, 0u, /*batched=*/true, max_seq,
	                         /*contiguous=*/false);
	if (rc != 0)
		return rc;
	return launch_matmul(mla_attn_buf_, n_items, lw.attn_output, lw.attn_output_bias,
	                     proj_buf_);
}
/* ------------------------------------------------------------------ */
/* GLM-5.3-Flash: generalized mHC, Kimi Delta Attention, DSA (glm5_ops.hip) */
/* ------------------------------------------------------------------ */

/*
 * mHC pre-mix of one GLM-5.3 site: the mix is the flat stream state's projection by fn, RMS-normalized; its Sinkhorn
 * gates collapse the streams, the layer's RMSNorm yields the branch input (x_norm_buf_) and the post | comb record the
 * matching glm5_hc_post folds the branch output back with lands in mhc_inject_buf_.
 */
int HipBackend::run_glm5_hc_pre(const HipGlm5Hc &hc, void *norm_w, uint32_t n_tokens) const
{
	const uint32_t hcm = cfg_.hc_mult;
	const uint32_t rows = (2u + hcm) * hcm;
	const uint32_t flat = hcm * cfg_.d_model;
	int rc = launch(fn_glm5_hc_mix_dot_, rows, n_tokens, 256u, 0u, hidden_buf_, hc.fn,
	                glm5_hc_dots_buf_, glm5_hc_sumsq_buf_, n_tokens, rows, flat);
	if (rc != 0)
		return rc;
	return launch(fn_glm5_hc_pre_, n_tokens, 1u, 256u, 0u, hidden_buf_, glm5_hc_dots_buf_,
	              glm5_hc_sumsq_buf_, hc.base, hc.scale, norm_w, x_norm_buf_, mhc_inject_buf_,
	              n_tokens, hcm, cfg_.d_model, cfg_.glm5.sinkhorn_iters, cfg_.glm5.hc_eps,
	              cfg_.rms_eps);
}
/* hidden[t][s] = post[s] * branch[t] + sum_j comb[j][s] * hidden[t][j], in place. */
int HipBackend::run_glm5_hc_post(void *branch, uint32_t n_tokens) const
{
	return launch(fn_glm5_hc_post_, (cfg_.d_model + 255u) / 256u, n_tokens, 256u, 0u,
	              hidden_buf_, branch, mhc_inject_buf_, n_tokens, cfg_.hc_mult, cfg_.d_model);
}
/*
 * One KDA sublayer for n_tokens tokens of slot_id (decode-sized calls step token by token, prefill-sized calls run the
 * chunked WY form) or, batched, for n_tokens single-token items of the slots in batch_slots_buf_. Unbatched calls
 * longer than the scratch (kda_rows_ tokens) run in passes: the conv history and the delta-rule state carry across them
 * exactly as across two calls.
 */
int HipBackend::run_kda_attention(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
                                  uint32_t slot_id, bool batched) const
{
	const KdaParams &kp = cfg_.glm5.kda;
	const uint32_t W = kp.width();
	const uint32_t H = kp.num_heads;
	const uint32_t hd = kp.head_dim;
	const uint32_t K = kp.conv_kernel;
	/* conv_kernel == 1 keeps no convolution history: such a layer holds no conv_state, only the delta-rule state */
	if (!kda_raw_buf_ || kda_rows_ == 0u || (st.conv_bytes > 0u && !st.conv_state) ||
	    !st.delta_s || (batched && n_tokens > kda_rows_))
		return -EINVAL;

	const uint32_t d = cfg_.d_model;
	const uint32_t stride =
		kda_rows_ * W; /* elements between the q | k | v streams of the scratch */
	const uint32_t b_flag = batched ? 1u : 0u;
	const bool rec = !batched && slot_id == 0u && rec_history_enabled_ &&
	                 (st.conv_bytes == 0u || st.hist_conv) && st.hist_s;
	const uint32_t rec_h = rec ? 1u : 0u;
	const uint32_t max_sl = rec_history_max_slots_;
	const uint32_t sl_off = st.hist_ssm_cursor;
	const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
	const float eps = 1e-6f;
	void *slots = batched ? batch_slots_buf_ : dummy_buf_;
	void *hist_c = st.hist_conv ? st.hist_conv : dummy_buf_;
	void *conv_st =
		st.conv_state ? st.conv_state
			      : dummy_buf_; /* conv_kernel == 1: kept nowhere, never dereferenced */
	void *hist_s = st.hist_s ? st.hist_s : dummy_buf_;
	void *raw_k = ptr_add_bytes(kda_raw_buf_, static_cast<size_t>(stride) * sizeof(float));
	void *raw_v = ptr_add_bytes(kda_raw_buf_, static_cast<size_t>(2u) * stride * sizeof(float));
	void *conv_k = ptr_add_bytes(kda_conv_buf_, static_cast<size_t>(stride) * sizeof(float));
	void *conv_v =
		ptr_add_bytes(kda_conv_buf_, static_cast<size_t>(2u) * stride * sizeof(float));

	for (uint32_t t0 = 0u; t0 < n_tokens; t0 += kda_rows_) {
		const uint32_t m = std::min(kda_rows_, n_tokens - t0);
		void *x = ptr_add_bytes(x_norm_buf_, static_cast<size_t>(t0) * d * sizeof(float));
		void *out = ptr_add_bytes(proj_buf_, static_cast<size_t>(t0) * d * sizeof(float));

		int rc = launch_matmul(x, m, lw.attn_q, nullptr, kda_raw_buf_);
		if (rc == 0)
			rc = launch_matmul(x, m, lw.attn_k, nullptr, raw_k);
		if (rc == 0)
			rc = launch_matmul(x, m, lw.attn_v, nullptr, raw_v);
		if (rc == 0)
			rc = launch_matmul(x, m, lw.kda_f_a, nullptr, kda_low_buf_);
		if (rc == 0)
			rc = launch_matmul(kda_low_buf_, m, lw.kda_f_b, nullptr, kda_f_buf_);
		if (rc == 0)
			rc = launch_matmul(x, m, lw.kda_g_a, nullptr, kda_low_buf_);
		if (rc == 0)
			rc = launch_matmul(kda_low_buf_, m, lw.kda_g_b, nullptr, kda_g_buf_);
		if (rc == 0)
			rc = launch_matmul(x, m, lw.kda_b, nullptr, kda_b_buf_);
		if (rc != 0)
			return rc;

		/* per-channel log-decay of the f projection and beta = sigmoid(b), both in place */
		rc = launch(fn_kda_decay_gate_, (m * W + 255u) / 256u, 1u, 256u, 0u, kda_f_buf_,
		            lw.kda_dt_bias, lw.kda_a_log, kda_b_buf_, m, H, hd,
		            kp.gate_lower_bound);
		if (rc != 0)
			return rc;

		/* causal depthwise convolution + SiLU of q | k | v, carrying (and optionally recording) the history */
		rc = launch3d(fn_kda_conv_silu_, (W + 255u) / 256u, 3u, batched ? m : 1u, 256u, 0u,
		              kda_raw_buf_, lw.kda_conv, conv_st, kda_conv_buf_, hist_c, slots, m,
		              W, K, slot_id, stride, b_flag, rec_h, max_sl, sl_off + t0);
		if (rc != 0)
			return rc;

		const uint32_t state_is_bf16 =
			(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
		if (!batched && !rec && m >= kMlaDecompressMinTokens) {
			const uint32_t n_chunks = (m + kKdaChunkSize - 1u) / kKdaChunkSize;
			rc = launch(fn_kda_wy_prep_, n_chunks, H, 256u, 0u, kda_conv_buf_, conv_k,
			            conv_v, kda_f_buf_, kda_b_buf_, kda_w_buf_, kda_u_buf_,
			            kda_qd_buf_, kda_kd_buf_, kda_aq_buf_, kda_gl_buf_, m, n_chunks,
			            H, hd, q_scale, eps);
			if (rc == 0)
				rc = launch(fn_kda_wy_state_, H, (hd + 15u) / 16u, 128u, 0u,
				            kda_w_buf_, kda_u_buf_, kda_qd_buf_, kda_kd_buf_,
				            kda_aq_buf_, kda_gl_buf_, st.delta_s, kda_y_buf_, m,
				            n_chunks, H, hd, slot_id, state_is_bf16);
		} else {
			rc = launch(fn_kda_decode_step_, H, batched ? m : 1u, 128u, 0u,
			            kda_conv_buf_, conv_k, conv_v, kda_f_buf_, kda_b_buf_,
			            st.delta_s, kda_y_buf_, hist_s, slots, m, H, hd, slot_id,
			            b_flag, rec_h, max_sl, sl_off + t0, q_scale, eps,
			            state_is_bf16);
		}
		if (rc != 0)
			return rc;

		rc = launch(fn_kda_o_norm_gate_, H, m, 128u, 0u, kda_y_buf_, kda_g_buf_,
		            lw.kda_o_norm, m, H, hd, cfg_.rms_eps);
		if (rc == 0)
			rc = launch_matmul(kda_y_buf_, m, lw.attn_output, nullptr, out);
		if (rc != 0)
			return rc;
	}
	if (rec)
		st.hist_ssm_cursor += n_tokens;
	return 0;
}
/*
 * Leading items of positions [pos, pos + n) that attend every key: a query with seq = position + 1 pooled-block
 * count seq / kpool <= topk / kpool selects all of them, so the dense latent attention serves it exactly.
 */
uint32_t HipBackend::dsa_dense_prefix(uint32_t pos, uint32_t n) const
{
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	const uint64_t limit = static_cast<uint64_t>(dp.topk / dp.kpool + 1u) * dp.kpool -
	                       1u; /* largest such seq */
	return (limit <= pos) ? 0u : static_cast<uint32_t>(std::min<uint64_t>(n, limit - pos));
}
uint32_t HipBackend::dsa_idx_rows(const HipLayerState &st) const
{
	return static_cast<uint32_t>(
		st.dsa_idx_bytes /
		(2u * static_cast<size_t>(cfg_.glm5.dsa.head_dim) * sizeof(float)));
}
/*
 * The indexer's per-token rows of n_tokens tokens: key (LayerNorm + RoPE) and key-pool gate land as [key | gate]
 * at the token's position of its slot; the head weights stay in dsa_iw_buf_ for the sparse groups. An uncompressed
 * indexer (kpool == 1) has no key-pool gate: its rows carry a zero gate half and the block is its own pooled key.
 */
int HipBackend::dsa_index_commit(const HipLayerWeights &lw, const HipLayerState &st,
                                 uint32_t n_tokens, uint32_t slot_id, uint32_t pos,
                                 bool batched) const
{
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	if (!dsa_ik_buf_ || !st.dsa_idx)
		return -EINVAL;
	int rc = launch_matmul(x_norm_buf_, n_tokens, lw.dsa_wk, nullptr, dsa_ik_buf_);
	if (rc == 0 && dp.kpool > 1u)
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.dsa_gate, nullptr, dsa_ig_buf_);
	if (rc == 0)
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.dsa_wproj, nullptr, dsa_iw_buf_);
	if (rc != 0)
		return rc;
	return launch(fn_dsa_k_commit_, n_tokens, 1u, 256u, 0u, dsa_ik_buf_, dsa_ig_buf_,
	              lw.dsa_k_norm_w, lw.dsa_k_norm_b ? lw.dsa_k_norm_b : dummy_buf_,
	              mla_inv_freq_buf_ ? mla_inv_freq_buf_ : dummy_buf_, st.dsa_idx,
	              batched ? batch_slots_buf_ : dummy_buf_,
	              batched ? batch_positions_buf_ : dummy_buf_, n_tokens, dp.head_dim,
	              cfg_.mla.rope_dim(), slot_id, pos, dsa_idx_rows(st), batched ? 1u : 0u,
	              lw.dsa_k_norm_b ? 1u : 0u, dp.kpool > 1u ? 1u : 0u,
	              dp.rope_interleave ? 0u : 1u, 1e-6f);
}
/*
 * Pooled keys of the blocks that rows [pos, pos + n) of one slot complete. Blocks from the first one not pooled yet (or
 * from the block of pos, which a rewind or restore may have left stale) up to the last complete one are rebuilt.
 */
int HipBackend::dsa_pool_range(const HipLayerWeights &lw, HipLayerState &st, uint32_t slot,
                               uint32_t pos, uint32_t n) const
{
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	if (slot >= st.dsa_pooled.size() || !st.dsa_pool)
		return -EINVAL;
	const uint32_t first = std::min(st.dsa_pooled[slot], pos / dp.kpool);
	const uint32_t end = (pos + n) / dp.kpool;
	if (end > first) {
		int rc = launch(fn_dsa_kpool_, end - first, 1u, 256u, 0u,
		                slot_ptr(st.dsa_idx, slot, st.dsa_idx_bytes),
		                dp.kpool > 1u ? lw.dsa_ape : dummy_buf_,
		                slot_ptr(st.dsa_pool, slot, st.dsa_pool_bytes), first, dp.kpool,
		                dp.head_dim, dp.kpool > 1u ? 1u : 0u);
		if (rc != 0)
			return rc;
	}
	st.dsa_pooled[slot] = end;
	return 0;
}
/*
 * Sparse absorbed attention of items [first, first + n_items) of the per-token buffers, in groups of kGlm5SparseItems:
 * indexer queries, block scores over the pooled keys, exact top-(topk / kpool) block selection and Split-K attention over
 * the selected blocks plus the tail tokens. Unbatched items sit at positions pos + row of slot_id; batched items (one per
 * slot, n_items <= kGlm5SparseItems) at the positions / slots of the batch metadata. An item whose pooled block count fits
 * the selection attends every key.
 */
int HipBackend::dsa_attend_sparse(const HipLayerWeights &lw, const HipLayerState &st, void *k_cache,
                                  uint32_t first, uint32_t n_items, uint32_t slot_id, uint32_t pos,
                                  bool batched, uint32_t batched_max_pos, bool contiguous) const
{
	if (!dsa_iq_buf_ || !dsa_scores_buf_ || !dsa_sel_buf_ || !dsa_cnt_buf_ || !splitk_o_buf_ ||
	    !splitk_ml_buf_ || !mla_qabs_buf_ || !mla_olat_buf_ || !st.dsa_pool ||
	    (batched && n_items > kGlm5SparseItems))
		return -EINVAL;
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	const MlaParams &p = cfg_.mla;
	const MlaCacheView view = mla_cache_view(contiguous);
	const uint32_t H = cfg_.n_heads;
	const uint32_t nope = p.qk_nope_head_dim;
	const uint32_t rope = p.rope_dim();
	const uint32_t dq = p.qk_head_dim();
	const uint32_t dv = p.v_head_dim;
	const uint32_t kvl = p.kv_lora_rank;
	const uint32_t ih = dp.n_heads;
	const uint32_t id = dp.head_dim;
	const uint32_t kpool = dp.kpool;
	const uint32_t keep = dp.topk / dp.kpool;
	const uint32_t max_blk = static_cast<uint32_t>(dsa_scores_max_blk_);
	const uint32_t pool_blocks = static_cast<uint32_t>(
		st.dsa_pool_bytes / (static_cast<size_t>(id) * sizeof(float)));
	const float w_scale = 1.0f / std::sqrt(static_cast<float>(ih) * static_cast<float>(id));
	const uint32_t b_flag = batched ? 1u : 0u;
	const uint32_t c_flag = contiguous ? 1u : 0u;
	void *bt = block_table_buf_ ? block_table_buf_ : dummy_buf_;
	void *w_kvb = lw.mla_kv_b.bufs[0];
	void *slots = batched ? batch_slots_buf_ : dummy_buf_;
	void *poss = batched ? batch_positions_buf_ : dummy_buf_;

	for (uint32_t off = 0u; off < n_items; off += kGlm5SparseItems) {
		const uint32_t m = std::min(kGlm5SparseItems, n_items - off);
		const uint32_t row = first + off;
		const uint32_t gp = pos + row; /* position of the group's first item (unbatched) */
		void *q_c = ptr_add_bytes(mla_q_buf_,
		                          static_cast<size_t>(row) * H * dq * sizeof(float));
		void *qr_c = ptr_add_bytes(mla_qan_buf_, static_cast<size_t>(row) * p.q_lora_rank *
		                                                 sizeof(float));
		void *iw_c =
			ptr_add_bytes(dsa_iw_buf_, static_cast<size_t>(row) * ih * sizeof(float));
		void *attn_c = ptr_add_bytes(mla_attn_buf_,
		                             static_cast<size_t>(row) * H * dv * sizeof(float));
		const uint32_t max_pos = batched ? batched_max_pos : (gp + m - 1u);
		const uint32_t max_np = (max_pos + 1u) / kpool;
		const uint32_t ns = mla_split_count(m, std::min(max_pos + 1u, dp.topk + kpool));

		/* indexer queries: iq = qr . wq_b, RoPE on the positional head of each indexer head */
		int rc = launch_matmul(qr_c, m, lw.dsa_wq_b, nullptr, dsa_iq_buf_);
		if (rc == 0 && rope > 0u) {
			const uint64_t total = static_cast<uint64_t>(m) * ih * (rope >> 1);
			rc = launch(fn_mla_rope_, (total + 255u) / 256u, 1u, 256u, 0u, dsa_iq_buf_,
			            mla_inv_freq_buf_, poss, m, ih, ih * id, id, 0u, rope, gp,
			            b_flag, 1.0f, dp.rope_interleave ? 0u : 1u);
		}
		/* absorbed MLA queries: q_abs = W_UK^T q_nope */
		if (rc == 0)
			rc = launch3d(fn_mla_absorb_q_, H, m, (kvl + 127u) / 128u, 128u, 0u, q_c,
			              w_kvb, mla_qabs_buf_, m, H, nope, dv, kvl, dq);
		/* block scores, exact top-k block selection (ascending), absorbed Split-K attention over the selection */
		if (rc == 0)
			rc = launch(fn_dsa_score_,
			            (max_np + kDsaScoreBlocks - 1u) / kDsaScoreBlocks, m, 256u, 0u,
			            dsa_iq_buf_, iw_c, st.dsa_pool, dsa_scores_buf_, slots, poss, m,
			            ih, id, kpool, keep, slot_id, gp, pool_blocks, max_blk, b_flag,
			            w_scale);
		if (rc == 0)
			rc = launch(fn_dsa_topk_, m, 1u, 256u, 0u, dsa_scores_buf_, poss,
			            dsa_sel_buf_, dsa_cnt_buf_, m, kpool, keep, max_blk, gp,
			            b_flag);
		if (rc == 0)
			rc = launch3d(fn_mla_sparse_p1_, H, m, ns, 128u, 0u, mla_qabs_buf_, q_c,
			              k_cache, bt, dsa_sel_buf_, dsa_cnt_buf_, splitk_o_buf_,
			              splitk_ml_buf_, slots, poss, m, H, kvl, rope, dq, nope,
			              slot_id, gp, view.max_blocks, view.kv_type, view.row_bytes,
			              b_flag, c_flag, ns, kpool, keep, p.attn_scale);
		if (rc == 0)
			rc = launch(fn_mla_sparse_p2_, H, m, 128u, 0u, splitk_o_buf_,
			            splitk_ml_buf_, mla_olat_buf_, m, H, kvl, ns, view.kv_type);
		if (rc == 0)
			rc = launch3d(fn_mla_absorb_o_, H, m, (dv + 15u) / 16u, 128u, 0u,
			              mla_olat_buf_, w_kvb, attn_c, m, H, nope, dv, kvl);
		if (rc != 0)
			return rc;
	}
	return 0;
}
/* One DSA attention sublayer for n_tokens consecutive tokens of one slot (or of the slot-0 MTP block). */
int HipBackend::run_dsa_attention(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
                                  uint32_t n_tokens, uint32_t slot_id, bool is_mtp) const
{
	int rc = mla_project_and_commit(lw, st, n_tokens, slot_id, pos, /*batched=*/false, is_mtp);
	if (rc == 0)
		rc = dsa_index_commit(lw, st, n_tokens, slot_id, pos, /*batched=*/false);
	if (rc == 0)
		rc = dsa_pool_range(lw, st, slot_id, pos, n_tokens);
	if (rc != 0)
		return rc;

	void *k_cache = is_mtp ? st.k_cache : st.k_pool;
	const uint32_t nd = dsa_dense_prefix(pos, n_tokens);
	if (nd > 0u) {
		rc = mla_decompress_prefill_ok(nd)
		             ? mla_attend_decompressed(lw, k_cache, nd, slot_id, pos, is_mtp)
		             : mla_attend_absorbed(lw, k_cache, nd, slot_id, pos, /*batched=*/false,
		                                   0u, is_mtp);
		if (rc != 0)
			return rc;
	}
	if (nd < n_tokens) {
		rc = dsa_attend_sparse(lw, st, k_cache, nd, n_tokens - nd, slot_id, pos,
		                       /*batched=*/false, 0u, is_mtp);
		if (rc != 0)
			return rc;
	}
	return launch_matmul(mla_attn_buf_, n_tokens, lw.attn_output, lw.attn_output_bias,
	                     proj_buf_);
}
/* One DSA attention sublayer for n_items single-token decode items of distinct slots (batched decode). */
int HipBackend::run_dsa_attention_batched(const HipLayerWeights &lw, HipLayerState &st,
                                          const uint32_t *slots, const uint32_t *positions,
                                          uint32_t n_items) const
{
	int rc =
		mla_project_and_commit(lw, st, n_items, 0u, 0u, /*batched=*/true, /*is_mtp=*/false);
	if (rc == 0)
		rc = dsa_index_commit(lw, st, n_items, 0u, 0u, /*batched=*/true);
	if (rc != 0)
		return rc;
	uint32_t max_pos = 0u;
	bool all_dense = true;
	for (uint32_t i = 0u; i < n_items; i++) {
		rc = dsa_pool_range(lw, st, slots[i], positions[i], 1u);
		if (rc != 0)
			return rc;
		max_pos = std::max(max_pos, positions[i]);
		all_dense = all_dense && dsa_dense_prefix(positions[i], 1u) == 1u;
	}
	rc = all_dense ? mla_attend_absorbed(lw, st.k_pool, n_items, 0u, 0u, /*batched=*/true,
	                                     max_pos + 1u, false)
	               : dsa_attend_sparse(lw, st, st.k_pool, 0u, n_items, 0u, 0u, /*batched=*/true,
	                                   max_pos, false);
	if (rc != 0)
		return rc;
	return launch_matmul(mla_attn_buf_, n_items, lw.attn_output, lw.attn_output_bias,
	                     proj_buf_);
}

} /* namespace cinder::hip_internal */
