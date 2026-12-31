/*
 * Cinder: backend/hip/hip_scratch_alloc.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "core/glm5_model.h"
#include "core/moe_grouping.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <initializer_list>
#include "backend/common/moe_expert_cache.h"
#include "core/model_config.h"

namespace cinder::hip_internal
{

int HipBackend::ensure_mtp_h_buf(uint32_t n_tokens, bool preserve)
{
	const size_t need_bytes =
		static_cast<size_t>(n_tokens) * cfg_.residual_dim() * sizeof(float);
	if (need_bytes <= mtp_h_cap_ && mtp_h_buf_ != nullptr)
		return 0;

	int rc = sync();
	if (rc != 0)
		return rc;

	const uint32_t cap = std::max<uint32_t>(128u, n_tokens);
	const size_t new_bytes = static_cast<size_t>(cap) * cfg_.residual_dim() * sizeof(float);
	void *new_buf = alloc_zero_dev(new_bytes);
	if (!new_buf)
		return -ENOMEM;

	if (preserve && mtp_h_buf_ && mtp_h_tokens_ > 0u) {
		const size_t copy_bytes = std::min(static_cast<size_t>(mtp_h_tokens_) *
		                                           cfg_.residual_dim() * sizeof(float),
		                                   std::min(mtp_h_cap_, new_bytes));
		if (copy_bytes > 0u) {
			rc = memcpy_async(new_buf, mtp_h_buf_, copy_bytes,
			                  kHipMemcpyDeviceToDevice);
			if (rc == 0)
				rc = sync();
			if (rc != 0) {
				free_dev(new_buf);
				return rc;
			}
		}
	}
	free_dev(mtp_h_buf_);
	mtp_h_buf_ = new_buf;
	mtp_h_cap_ = new_bytes;
	return 0;
}
int HipBackend::ensure_scratch(uint32_t n_tokens)
{
	const size_t qsa_kpool = (min_qsa_kpool_ > 0u) ? min_qsa_kpool_ : cfg_.indexer_kpool;
	const size_t need_qsa_blk =
		(!experts_only_ && has_any_qsa_ && qsa_kpool > 0u)
			? (std::max<size_t>(max_seq_len_, cfg_.max_seq_len) / qsa_kpool + 2u)
			: 0u;
	const size_t need_qsa_sel =
		(!experts_only_ && has_any_qsa_ && qsa_kpool > 0u)
			? std::max<size_t>(1u, static_cast<size_t>(cfg_.indexer_top_k) / qsa_kpool)
			: 0u;
	const size_t need_dsa_blk =
		dsa_scratch_wanted()
			? (std::max<size_t>(max_seq_len_, cfg_.max_seq_len) / cfg_.glm5.dsa.kpool +
	                   2u)
			: 0u;
	const bool need_moe_scratch = has_any_moe_ || (mtp_.loaded && mtp_.layer.is_moe);
	uint32_t need_d_ff_exp = cfg_.d_ff_expert;
	if (need_moe_scratch) {
		for (const HipLayerWeights &lw : layers_)
			need_d_ff_exp = std::max(need_d_ff_exp, lw.moe_d_ff_expert);
		if (mtp_.loaded && mtp_.layer.is_moe)
			need_d_ff_exp = std::max(need_d_ff_exp, mtp_.layer.moe_d_ff_expert);
	}
	const size_t need_lora_bytes = lora_tmp_bytes_for_rank(max_active_lora_rank_, n_tokens);
	if (n_tokens <= scratch_tokens_ && x_norm_buf_ != nullptr &&
	    qsa_scores_max_blk_ >= need_qsa_blk && qsa_sel_max_blk_ >= need_qsa_sel &&
	    (!need_moe_scratch || scratch_d_ff_expert_ >= need_d_ff_exp) &&
	    (!need_moe_scratch || !cfg_.moe_scale_input ||
	     (moe_ones_weights_buf_ != nullptr && moe_scaled_x_buf_ != nullptr &&
	      (cfg_.n_experts_used <= 1u || moe_slot_out_buf_ != nullptr))) &&
	    (moe_tile_map_buf_ != nullptr || !moe_group_scratch_wanted()) &&
	    (!moe_group_scratch_wanted() || !cfg_.moe_scale_input ||
	     moe_sorted_weights_buf_ != nullptr) &&
	    (dn_q_norm_buf_ != nullptr || !dn_chunk_scratch_wanted()) &&
	    (mla_q_buf_ != nullptr || !mla_scratch_wanted()) &&
	    (mla_kvb_buf_ != nullptr || !mla_prefill_scratch_wanted()) &&
	    dsa_scores_max_blk_ >= need_dsa_blk &&
	    (kda_raw_buf_ != nullptr || !kda_scratch_wanted()) &&
	    (moe_lim_x_buf_ != nullptr || !moe_limit_scratch_wanted()) &&
	    (hy_proj_buf_ != nullptr || !hybrid_scratch_wanted()) &&
	    (moe_lat_in_buf_ != nullptr || moe_latent_max_dim() == 0u) &&
	    (enc_gu_buf_ != nullptr || !needs_fused_gate_up_buf()) &&
	    (fused_qkv_buf_ != nullptr || !needs_fused_qkv_buf()) &&
	    (fused_pair_buf_ != nullptr || !needs_fused_pair_buf()) &&
	    (enc_type_ids_buf_ != nullptr || !enc_type_ids_wanted()) &&
	    (gemma4_ple_buf_ != nullptr ||
	     !(!experts_only_ && has_gemma4_ple_ && !layers_.empty())) &&
	    (g3n_pred_buf_ != nullptr || !(!experts_only_ && cfg_.has_altup())) &&
	    (parallel_dense_buf_ != nullptr ||
	     !(!experts_only_ && cfg_.moe_parallel_dense && has_any_moe_)) &&
	    (par_norm_buf_ != nullptr ||
	     !(!experts_only_ && cfg_.parallel_attn_ffn && (!layers_.empty() || mtp_.loaded))))
		return ensure_lora_tmp_buf(need_lora_bytes);

	int rc = sync();
	if (rc != 0)
		return rc;

	const uint32_t cap = std::max<uint32_t>(128u, n_tokens);
	const size_t d = cfg_.d_model;
	const size_t res_d = cfg_.residual_dim();
	const size_t d_ff = (max_d_ff_ > 0u) ? max_d_ff_ : cfg_.max_d_ff();
	const uint32_t max_hd = cfg_.uses_mla() ? cfg_.head_dim : cfg_.max_head_dim();
	const uint32_t max_nkvh = cfg_.uses_mla() ? cfg_.n_kv_heads : cfg_.max_n_kv_heads();
	const size_t q_dim = static_cast<size_t>(cfg_.n_heads) * max_hd;
	const size_t kv_dim = static_cast<size_t>(max_nkvh) * max_hd;

	clear_token_scratch();

	x_norm_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
	proj_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
	if (!x_norm_buf_ || !proj_buf_)
		goto oom;

	if (!experts_only_) {
		token_ids_buf_ = alloc_dev(static_cast<size_t>(cap) * sizeof(int32_t));
		hidden_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
		if (!token_ids_buf_ || !hidden_buf_)
			goto oom;
		if (has_head_ && (cfg_.has_mtp() || cfg_.is_moe())) {
			h_nextn_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
			if (!h_nextn_buf_)
				goto oom;
		}
	}

	if (!experts_only_ && d_ff > 0u && (max_d_ff_ > 0u || cfg_.has_any_dense_ffn_layer()) &&
	    (!layers_.empty() || mtp_.loaded)) {
		ffn_gate_buf_ = alloc_dev(static_cast<size_t>(cap) * d_ff * sizeof(float));
		ffn_up_buf_ = alloc_dev(static_cast<size_t>(cap) * d_ff * sizeof(float));
		if (!ffn_gate_buf_ || !ffn_up_buf_)
			goto oom;
	}

	if (needs_fused_gate_up_buf()) {
		enc_gu_buf_ = alloc_dev(static_cast<size_t>(cap) * 2u * d_ff * sizeof(float));
		if (!enc_gu_buf_)
			goto oom;
	}
	if (needs_fused_qkv_buf()) {
		fused_qkv_buf_ =
			alloc_dev(static_cast<size_t>(cap) * (q_dim + 2u * kv_dim) * sizeof(float));
		if (!fused_qkv_buf_)
			goto oom;
	}
	if (needs_fused_pair_buf()) {
		fused_pair_buf_ =
			alloc_dev(static_cast<size_t>(cap) * fused_pair_max_dim_ * sizeof(float));
		if (!fused_pair_buf_)
			goto oom;
	}
	if (enc_type_ids_wanted()) {
		enc_type_ids_buf_ = alloc_dev(static_cast<size_t>(cap) * sizeof(int32_t));
		if (!enc_type_ids_buf_)
			goto oom;
	}

	if (need_moe_scratch) {
		const size_t top_k = std::max<uint32_t>(1u, cfg_.n_experts_used);
		const size_t d_ff_exp = need_d_ff_exp;
		moe_exp_ids_buf_ = alloc_dev(static_cast<size_t>(cap) * top_k * sizeof(int32_t));
		moe_exp_weights_buf_ = alloc_dev(static_cast<size_t>(cap) * top_k * sizeof(float));
		moe_act_buf_ =
			alloc_dev(static_cast<size_t>(cap) * top_k * d_ff_exp * sizeof(float));
		if (!moe_exp_ids_buf_ || !moe_exp_weights_buf_ || !moe_act_buf_)
			goto oom;
		if (moe_cache_.enabled()) {
			moe_wave_tmp_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
			if (!moe_wave_tmp_buf_)
				goto oom;
		}
		if (!experts_only_) {
			moe_logits_buf_ = alloc_dev(static_cast<size_t>(cap) * cfg_.n_experts *
			                            sizeof(float));
			if (!moe_logits_buf_)
				goto oom;
		}
		if (cfg_.moe_scale_input) {
			const size_t n_slots = static_cast<size_t>(cap) * top_k;
			moe_ones_weights_buf_ = alloc_dev(n_slots * sizeof(float));
			moe_scaled_x_buf_ = alloc_dev(n_slots * d * sizeof(float));
			if (top_k > 1u)
				moe_slot_out_buf_ = alloc_dev(n_slots * d * sizeof(float));
			if (!moe_ones_weights_buf_ || !moe_scaled_x_buf_ ||
			    (top_k > 1u && !moe_slot_out_buf_))
				goto oom;
			std::vector<float> ones(n_slots, 1.0f);
			rc = memcpy_async(moe_ones_weights_buf_, ones.data(),
			                  n_slots * sizeof(float), kHipMemcpyHostToDevice);
			if (rc == 0)
				rc = sync();
			if (rc != 0)
				goto oom;
		}
		if (moe_limit_scratch_wanted()) {
			/* clamped-SwiGLU experts run one at a time over the tokens routed to them (run_moe_limited_experts) */
			moe_lim_x_buf_ = alloc_dev(static_cast<size_t>(cap) *
			                           std::max<size_t>(d, moe_latent_max_dim()) *
			                           sizeof(float));
			moe_lim_g_buf_ =
				alloc_dev(static_cast<size_t>(cap) * 2u * d_ff_exp * sizeof(float));
			moe_lim_u_buf_ =
				alloc_dev(static_cast<size_t>(cap) * d_ff_exp * sizeof(float));
			moe_lim_rows_buf_ =
				alloc_dev(static_cast<size_t>(cap) * top_k * sizeof(uint32_t));
			moe_lim_w_buf_ =
				alloc_dev(static_cast<size_t>(cap) * top_k * sizeof(float));
			if (!moe_lim_x_buf_ || !moe_lim_g_buf_ || !moe_lim_u_buf_ ||
			    !moe_lim_rows_buf_ || !moe_lim_w_buf_)
				goto oom;
		}
	}

	/*
	 * Token-grouped MoE prefill scratch (see run_moe_grouped_experts). sorted_act reuses
	 * moe_act_buf_; sorted_out reuses moe_sorted_x_buf_ (the gate/up kernel has finished
	 * reading it by the time the down kernel writes, on the same stream).
	 */
	if (moe_group_scratch_wanted()) {
		const uint32_t top_k = std::max<uint32_t>(1u, cfg_.n_experts_used);
		const uint32_t n_local = exp_end_ - exp_start_;
		const size_t n_slots = static_cast<size_t>(cap) * top_k;
		const size_t max_tiles = moe_max_group_tiles(cap, top_k, n_local, kMoeGroupTileM);
		moe_expert_offsets_buf_ =
			alloc_dev((static_cast<size_t>(n_local) + 1u) * sizeof(uint32_t));
		moe_sorted_tok_idx_buf_ = alloc_dev(n_slots * sizeof(uint32_t));
		moe_tok_slot_map_buf_ = alloc_dev(n_slots * sizeof(uint32_t));
		moe_tile_map_buf_ = alloc_dev(max_tiles * sizeof(MoeGroupTileDesc));
		moe_tile_count_buf_ = alloc_dev(sizeof(uint32_t));
		moe_sorted_x_buf_ = alloc_dev(n_slots * cfg_.d_model * sizeof(float));
		if (!moe_expert_offsets_buf_ || !moe_sorted_tok_idx_buf_ ||
		    !moe_tok_slot_map_buf_ || !moe_tile_map_buf_ || !moe_tile_count_buf_ ||
		    !moe_sorted_x_buf_)
			goto oom;
		moe_group_n_local_ = n_local;
		if (cfg_.moe_scale_input) {
			moe_sorted_weights_buf_ = alloc_dev(n_slots * sizeof(float));
			if (!moe_sorted_weights_buf_)
				goto oom;
		}
		if (cfg_.d_model >= 512u) {
			constexpr uint32_t kL3MaxTok = 32u;
			constexpr size_t kOvfCap = 262144u;
			constexpr size_t kOvfBytes = kOvfCap * 16u; /* sizeof(HipMoeOvfEntry) */
			const size_t acc_bytes =
				static_cast<size_t>(kL3MaxTok) * cfg_.d_model * sizeof(int32_t);
			/*
			 * Optional slabs: any failure rolls the whole set back and grouped MoE keeps the sorted_out +
			 * moe_ungroup_weighted_reduce path. alloc_zero_dev drains stream_ after each memset, so a
			 * rollback never frees a slab while a memset on it is still in flight.
			 */
			void *sw = moe_sorted_weights_buf_ ? moe_sorted_weights_buf_
			                                   : alloc_dev(n_slots * sizeof(float));
			void *acc = sw ? alloc_zero_dev(acc_bytes) : nullptr;
			void *ovf = acc ? alloc_dev(kOvfBytes) : nullptr;
			void *cnt = ovf ? alloc_zero_dev(sizeof(uint32_t)) : nullptr;
			if (cnt) {
				moe_sorted_weights_buf_ = sw;
				moe_acc_i32_slab_ = {acc, acc_bytes, true};
				moe_ovf_log_slab_ = {ovf, kOvfBytes, true};
				moe_ovf_count_slab_ = {cnt, sizeof(uint32_t), true};
			} else {
				if (sw != moe_sorted_weights_buf_)
					free_dev(sw);
				free_dev(acc);
				free_dev(ovf);
			}
		}
	}

	if (!experts_only_ && (has_any_shexp_ || (mtp_.loaded && mtp_.layer.has_shared_expert))) {
		const size_t d_sh =
			(max_d_ff_shared_ > 0u)
				? max_d_ff_shared_
				: ((cfg_.d_ff_shared > 0u) ? cfg_.d_ff_shared : cfg_.d_ff_expert);
		shexp_gate_buf_ = alloc_dev(static_cast<size_t>(cap) * d_sh * sizeof(float));
		shexp_up_buf_ = alloc_dev(static_cast<size_t>(cap) * d_sh * sizeof(float));
		shexp_out_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		if (!shexp_gate_buf_ || !shexp_up_buf_ || !shexp_out_buf_)
			goto oom;
	}

	if (!experts_only_ && cfg_.is_glm5() && cfg_.has_mhc()) {
		const size_t rows = (2u + static_cast<size_t>(cfg_.hc_mult)) * cfg_.hc_mult;
		mhc_inject_buf_ = alloc_dev(static_cast<size_t>(cap) *
		                            glm5_mhc_inject_width(cfg_.hc_mult) * sizeof(float));
		glm5_hc_dots_buf_ = alloc_dev(static_cast<size_t>(cap) * rows * sizeof(float));
		glm5_hc_sumsq_buf_ = alloc_dev(static_cast<size_t>(cap) * sizeof(float));
		if (!mhc_inject_buf_ || !glm5_hc_dots_buf_ || !glm5_hc_sumsq_buf_)
			goto oom;
	} else if (!experts_only_ && cfg_.has_mhc()) {
		const size_t lr = std::max<uint32_t>(1u, max_hc_low_rank_);
		mhc_xn_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
		mhc_lo_buf_ = alloc_dev(static_cast<size_t>(cap) * lr * sizeof(float));
		mhc_fused_buf_ =
			alloc_dev(static_cast<size_t>(cap) * (lr + cfg_.hc_mult) * sizeof(float));
		mhc_inject_buf_ =
			alloc_dev(static_cast<size_t>(cap) * cfg_.hc_mult * sizeof(float));
		mhc_gate_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
		if (!mhc_xn_buf_ || !mhc_lo_buf_ || !mhc_fused_buf_ || !mhc_inject_buf_ ||
		    !mhc_gate_buf_)
			goto oom;
	}

	if (!experts_only_ && (has_any_full_ || mtp_.loaded) && !cfg_.uses_mla()) {
		const size_t q_raw_dim = has_any_gate_ ? (2u * q_dim) : q_dim;
		q_raw_buf_ = alloc_dev(static_cast<size_t>(cap) * q_raw_dim * sizeof(float));
		k_buf_ = alloc_dev(static_cast<size_t>(cap) * kv_dim * sizeof(float));
		v_buf_ = alloc_dev(static_cast<size_t>(cap) * kv_dim * sizeof(float));
		attn_out_buf_ = alloc_dev(static_cast<size_t>(cap) * q_dim * sizeof(float));
		if (!q_raw_buf_ || !k_buf_ || !v_buf_ || !attn_out_buf_)
			goto oom;
		if (has_any_gate_) {
			q_buf_ = alloc_dev(static_cast<size_t>(cap) * q_dim * sizeof(float));
			gate_buf_ = alloc_dev(static_cast<size_t>(cap) * q_dim * sizeof(float));
			if (!q_buf_ || !gate_buf_)
				goto oom;
		}
	}

	if (mla_scratch_wanted()) {
		const MlaParams &mp = cfg_.mla;
		const size_t H = cfg_.n_heads;
		const size_t dq = mp.qk_head_dim();
		const size_t dv = mp.v_head_dim;
		const size_t kvl = mp.kv_lora_rank;
		mla_q_buf_ = alloc_dev(static_cast<size_t>(cap) * H * dq * sizeof(float));
		mla_kv_raw_buf_ =
			alloc_dev(static_cast<size_t>(cap) * mp.kv_row_elems() * sizeof(float));
		mla_attn_buf_ = alloc_dev(static_cast<size_t>(cap) * H * dv * sizeof(float));
		mla_qabs_buf_ =
			alloc_dev(static_cast<size_t>(mla_abs_items()) * H * kvl * sizeof(float));
		mla_olat_buf_ =
			alloc_dev(static_cast<size_t>(mla_abs_items()) * H * kvl * sizeof(float));
		if (!mla_q_buf_ || !mla_kv_raw_buf_ || !mla_attn_buf_ || !mla_qabs_buf_ ||
		    !mla_olat_buf_)
			goto oom;
		if (mp.q_lora_rank > 0u) {
			mla_qa_buf_ = alloc_dev(static_cast<size_t>(cap) * mp.q_lora_rank *
			                        sizeof(float));
			mla_qan_buf_ = alloc_dev(static_cast<size_t>(cap) * mp.q_lora_rank *
			                         sizeof(float));
			if (!mla_qa_buf_ || !mla_qan_buf_)
				goto oom;
		}
		if (mla_prefill_scratch_wanted()) {
			/* decompressed prefill: one bounded chunk of gathered latent rows and their per-head k_nope | v */
			const size_t keys = mla_prefill_chunk_keys();
			mla_ckv_buf_ = alloc_dev(keys * kvl * sizeof(float));
			mla_kpe_buf_ = alloc_dev(keys * std::max<size_t>(1u, mp.rope_dim()) *
			                         sizeof(float));
			mla_kvb_buf_ =
				alloc_dev(keys * H * (mp.qk_nope_head_dim + dv) * sizeof(float));
			mla_ml_buf_ = alloc_dev(static_cast<size_t>(cap) * H * 2u * sizeof(float));
			if (!mla_ckv_buf_ || !mla_kpe_buf_ || !mla_kvb_buf_ || !mla_ml_buf_)
				goto oom;
			mla_chunk_keys_ = static_cast<uint32_t>(keys);
		}
	}

	if (dsa_scratch_wanted()) {
		/* DSA indexer: per-token keys / gates / head weights of a call, plus one sparse group's queries, scores and selection */
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		const size_t id = dp.head_dim;
		const size_t ih = dp.n_heads;
		const size_t keep = std::max<size_t>(1u, dp.topk / dp.kpool);
		const size_t max_blk = std::max<size_t>(16u, need_dsa_blk);
		dsa_ik_buf_ = alloc_dev(static_cast<size_t>(cap) * id * sizeof(float));
		dsa_ig_buf_ = alloc_dev(static_cast<size_t>(cap) * id * sizeof(float));
		dsa_iw_buf_ = alloc_dev(static_cast<size_t>(cap) * ih * sizeof(float));
		dsa_iq_buf_ =
			alloc_dev(static_cast<size_t>(kGlm5SparseItems) * ih * id * sizeof(float));
		dsa_scores_buf_ =
			alloc_dev(static_cast<size_t>(kGlm5SparseItems) * max_blk * sizeof(float));
		dsa_sel_buf_ =
			alloc_dev(static_cast<size_t>(kGlm5SparseItems) * keep * sizeof(uint32_t));
		dsa_cnt_buf_ = alloc_dev(static_cast<size_t>(kGlm5SparseItems) * sizeof(uint32_t));
		if (!dsa_ik_buf_ || !dsa_ig_buf_ || !dsa_iw_buf_ || !dsa_iq_buf_ ||
		    !dsa_scores_buf_ || !dsa_sel_buf_ || !dsa_cnt_buf_)
			goto oom;
		dsa_scores_max_blk_ = max_blk;
	}

	if (kda_scratch_wanted()) {
		/* KDA passes of kda_rows_ tokens: projections, convolved streams, gates, recurrence output, chunked WY scratch */
		const KdaParams &kp = cfg_.glm5.kda;
		const size_t W = kp.width();
		const size_t H = kp.num_heads;
		const size_t hd = kp.head_dim;
		const size_t rows =
			(std::min<size_t>(cap, kKdaSubBatch) / kKdaChunkSize) * kKdaChunkSize;
		kda_raw_buf_ = alloc_dev(3u * rows * W * sizeof(float));
		kda_conv_buf_ = alloc_dev(3u * rows * W * sizeof(float));
		kda_f_buf_ = alloc_dev(rows * W * sizeof(float));
		kda_g_buf_ = alloc_dev(rows * W * sizeof(float));
		kda_b_buf_ = alloc_dev(rows * H * sizeof(float));
		kda_low_buf_ = alloc_dev(rows * hd * sizeof(float));
		kda_y_buf_ = alloc_dev(rows * W * sizeof(float));
		kda_w_buf_ = alloc_dev(H * rows * hd * sizeof(float));
		kda_u_buf_ = alloc_dev(H * rows * hd * sizeof(float));
		kda_qd_buf_ = alloc_dev(H * rows * hd * sizeof(float));
		kda_kd_buf_ = alloc_dev(H * rows * hd * sizeof(float));
		kda_aq_buf_ = alloc_dev(H * rows * kKdaChunkSize * sizeof(float));
		kda_gl_buf_ = alloc_dev(H * (rows / kKdaChunkSize) * hd * sizeof(float));
		if (!kda_raw_buf_ || !kda_conv_buf_ || !kda_f_buf_ || !kda_g_buf_ || !kda_b_buf_ ||
		    !kda_low_buf_ || !kda_y_buf_ || !kda_w_buf_ || !kda_u_buf_ || !kda_qd_buf_ ||
		    !kda_kd_buf_ || !kda_aq_buf_ || !kda_gl_buf_)
			goto oom;
		kda_rows_ = static_cast<uint32_t>(rows);
	}

	if (!experts_only_ && has_any_qsa_ && cfg_.indexer_n_heads > 0u &&
	    cfg_.indexer_head_dim > 0u) {
		const size_t max_blk = std::max<size_t>(256u, need_qsa_blk);
		const size_t max_sel = std::max<size_t>(1u, need_qsa_sel);
		qsa_q_buf_ = alloc_dev(static_cast<size_t>(cap) * cfg_.indexer_n_heads *
		                       cfg_.indexer_head_dim * sizeof(float));
		qsa_k_buf_ =
			alloc_dev(static_cast<size_t>(cap) * cfg_.indexer_head_dim * sizeof(float));
		qsa_scores_buf_ = alloc_dev(static_cast<size_t>(cap) * max_blk * sizeof(float));
		qsa_sel_blocks_buf_ =
			alloc_dev(static_cast<size_t>(cap) * max_sel * sizeof(uint32_t));
		qsa_sel_counts_buf_ = alloc_dev(static_cast<size_t>(cap) * sizeof(uint32_t));
		if (!qsa_q_buf_ || !qsa_k_buf_ || !qsa_scores_buf_ || !qsa_sel_blocks_buf_ ||
		    !qsa_sel_counts_buf_)
			goto oom;
		qsa_scores_max_blk_ = max_blk;
		qsa_sel_max_blk_ = max_sel;
	}

	if (hybrid_scratch_wanted()) {
		/* Mamba-2 in_proj rows [z | xBC | dt] / ShortConv [B | C | x]; convolved xBC (reused for the gated norm); mixer y */
		const size_t in_w = std::max<size_t>(
			has_any_mamba2_ ? static_cast<size_t>(cfg_.ssm_inner_dim) +
						  cfg_.ssm_qkv_dim + cfg_.ssm_val_heads
					: 0u,
			has_any_shortconv_ ? 3u * d : 0u);
		const size_t conv_w = std::max<size_t>(has_any_mamba2_ ? cfg_.ssm_qkv_dim : 0u,
		                                       has_any_shortconv_ ? d : 0u);
		const size_t y_w = std::max<size_t>(has_any_mamba2_ ? cfg_.ssm_inner_dim : 0u,
		                                    has_any_shortconv_ ? d : 0u);
		hy_proj_buf_ = alloc_dev(static_cast<size_t>(cap) * in_w * sizeof(float));
		hy_conv_buf_ = alloc_dev(static_cast<size_t>(cap) * conv_w * sizeof(float));
		hy_y_buf_ = alloc_dev(static_cast<size_t>(cap) * y_w * sizeof(float));
		if (!hy_proj_buf_ || !hy_conv_buf_ || !hy_y_buf_)
			goto oom;
	}

	if (moe_latent_max_dim() > 0u) {
		const size_t lat = moe_latent_max_dim();
		moe_lat_in_buf_ = alloc_dev(static_cast<size_t>(cap) * lat * sizeof(float));
		moe_lat_acc_buf_ = alloc_dev(static_cast<size_t>(cap) * lat * sizeof(float));
		if (!moe_lat_in_buf_ || !moe_lat_acc_buf_)
			goto oom;
	}

	if (!experts_only_ && has_any_linear_) {
		const size_t qkv_d = cfg_.ssm_qkv_dim;
		const size_t inner_d = cfg_.ssm_inner_dim;
		const size_t vh = cfg_.ssm_val_heads;
		lin_qkv_buf_ = alloc_dev(static_cast<size_t>(cap) * qkv_d * sizeof(float));
		lin_qkv_conv_buf_ = alloc_dev(static_cast<size_t>(cap) * qkv_d * sizeof(float));
		lin_z_buf_ = alloc_dev(static_cast<size_t>(cap) * inner_d * sizeof(float));
		lin_a_buf_ = alloc_dev(static_cast<size_t>(cap) * vh * sizeof(float));
		lin_b_buf_ = alloc_dev(static_cast<size_t>(cap) * vh * sizeof(float));
		lin_y_buf_ = alloc_dev(static_cast<size_t>(cap) * inner_d * sizeof(float));
		if (!lin_qkv_buf_ || !lin_qkv_conv_buf_ || !lin_z_buf_ || !lin_a_buf_ ||
		    !lin_b_buf_ || !lin_y_buf_)
			goto oom;
	}

	if (dn_chunk_scratch_wanted()) {
		const size_t vh = cfg_.ssm_val_heads;
		const size_t kd = cfg_.ssm_key_dim;
		const size_t vd = cfg_.ssm_val_dim;
		dn_q_norm_buf_ = alloc_dev(static_cast<size_t>(cap) * vh * kd * sizeof(float));
		dn_k_norm_buf_ = alloc_dev(static_cast<size_t>(cap) * vh * kd * sizeof(float));
		dn_w_buf_ = alloc_dev(static_cast<size_t>(cap) * vh * kd * sizeof(float));
		dn_u_buf_ = alloc_dev(static_cast<size_t>(cap) * vh * vd * sizeof(float));
		dn_g_cum_buf_ = alloc_dev(static_cast<size_t>(cap) * vh * sizeof(float));
		dn_y_raw_buf_ = alloc_dev(static_cast<size_t>(cap) * vh * vd * sizeof(float));
		if (!dn_q_norm_buf_ || !dn_k_norm_buf_ || !dn_w_buf_ || !dn_u_buf_ ||
		    !dn_g_cum_buf_ || !dn_y_raw_buf_)
			goto oom;
	}

	if (!experts_only_ && has_any_ple_) {
		const size_t n_pl = std::max<size_t>(1u, cfg_.ple_layers.size());
		const size_t edim = static_cast<size_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
		ple_emb_buf_ = alloc_dev(n_pl * static_cast<size_t>(cap) * edim * sizeof(float));
		ple_key_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
		ple_val_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		ple_gated_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
		ple_conv_out_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
		if (!ple_emb_buf_ || !ple_key_buf_ || !ple_val_buf_ || !ple_gated_buf_ ||
		    !ple_conv_out_buf_)
			goto oom;
	}

	if (!experts_only_ && has_gemma4_ple_ && !layers_.empty()) {
		const size_t ple_d = cfg_.gemma4_ple_dim;
		gemma4_ple_buf_ = alloc_dev(static_cast<size_t>(cap) * layers_.size() * ple_d *
		                            sizeof(float));
		gemma4_ple_gate_buf_ = alloc_dev(static_cast<size_t>(cap) * ple_d * sizeof(float));
		if (!gemma4_ple_buf_ || !gemma4_ple_gate_buf_)
			goto oom;
	}

	if (!experts_only_ && cfg_.has_altup()) {
		const size_t p = cfg_.altup_num_inputs;
		g3n_logits_buf_ = alloc_dev(static_cast<size_t>(cap) * p * sizeof(float));
		g3n_pred_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
		g3n_active_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		g3n_attn_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		g3n_tmp_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		g3n_laurel_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		g3n_laurel_mid_buf_ =
			alloc_dev(static_cast<size_t>(cap) *
		                  std::max<size_t>(1u, cfg_.laurel_rank) * sizeof(float));
		if (!g3n_logits_buf_ || !g3n_pred_buf_ || !g3n_active_buf_ || !g3n_attn_buf_ ||
		    !g3n_tmp_buf_ || !g3n_laurel_buf_ || !g3n_laurel_mid_buf_)
			goto oom;
	}

	if (!experts_only_ && cfg_.moe_parallel_dense && has_any_moe_) {
		parallel_dense_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		if (!parallel_dense_buf_)
			goto oom;
	}

	if (!experts_only_ && cfg_.parallel_attn_ffn && (!layers_.empty() || mtp_.loaded)) {
		par_norm_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		if (!par_norm_buf_)
			goto oom;
	}

	if (!experts_only_ && mtp_.loaded) {
		const size_t eh_in = std::max<size_t>({
			static_cast<size_t>(mtp_.eh_proj.K),
			static_cast<size_t>(cfg_.d_model) + mtp_.hnorm_dim,
			2u * res_d,
		});
		if (ensure_mtp_h_buf(cap, true) != 0)
			goto oom;
		mtp_e_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
		mtp_h_norm_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
		mtp_eh_buf_ = alloc_dev(static_cast<size_t>(cap) * eh_in * sizeof(float));
		mtp_hidden_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
		if (!mtp_e_buf_ || !mtp_h_buf_ || !mtp_h_norm_buf_ || !mtp_eh_buf_ ||
		    !mtp_hidden_buf_)
			goto oom;
	}

	scratch_tokens_ = cap;
	scratch_d_ff_expert_ = need_moe_scratch ? need_d_ff_exp : 0u;
	if (max_active_lora_rank_ > 0u && ensure_lora_tmp_for_scratch() != 0)
		goto oom;
	return 0;

oom:
	clear_token_scratch();
	return -ENOMEM;
}

} /* namespace cinder::hip_internal */
