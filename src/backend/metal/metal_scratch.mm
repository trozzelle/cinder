/*
 * Cinder: backend/metal/metal_scratch.mm
 */

#import <Foundation/Foundation.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "core/glm5_model.h"
#include "core/moe_grouping.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#import <Metal/Metal.h>
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

/*
 * Grows the decompressed K / V scratch for a call that will use it (outside any encoder: growing
 * drains in-flight work). A call that does not fit the budget, or whose allocation fails, simply
 * runs the absorbed kernels, which need no scratch beyond the fixed chunk buffers.
 */
int MetalBackend::ensure_mla_kvb(const SlotBatchSpec &spec)
{
	if (!cfg_.uses_mla() || !mla_wants_decompress(spec))
		return 0;
	/* A DSA layer decompresses the prefix only while it attends every key. */
	if (cfg_.is_glm5() && !dsa_call_dense(spec))
		return 0;
	const size_t need = mla_kvb_bytes(spec);
	if (need == 0u || need > kMlaKvbBudgetBytes ||
	    need > static_cast<size_t>([device_ maxBufferLength]))
		return 0;
	if (mla_kvb_buf_ != nil && need <= mla_kvb_cap_bytes_)
		return 0;

	int rc = sync();
	if (rc != 0)
		return rc;
	const size_t grown = std::min(kMlaKvbBudgetBytes, std::max(need, 2u * mla_kvb_cap_bytes_));
	@autoreleasepool {
		release_buf(mla_kvb_buf_);
		mla_kvb_cap_bytes_ = 0u;
		mla_kvb_buf_ = alloc_shared_buf(grown);
		if (mla_kvb_buf_ != nil) {
			mla_kvb_cap_bytes_ = grown;
		} else {
			mla_kvb_buf_ = alloc_shared_buf(need);
			if (mla_kvb_buf_ != nil)
				mla_kvb_cap_bytes_ = need;
		}
	}
	return 0;
}

int MetalBackend::ensure_scratch(uint32_t n_tokens)
{
	const uint32_t cap_preview = std::max<uint32_t>(128u, n_tokens);
	const uint32_t need_fsk = flash_splitk_wanted_item_splits(cap_preview);
	const uint32_t need_fsk_hd = (need_fsk > 0u) ? flash_splitk_head_dim() : 0u;
	const size_t qsa_kpool = (min_qsa_kpool_ > 0u) ? min_qsa_kpool_ : cfg_.indexer_kpool;
	const size_t need_qsa_blk =
		(has_any_qsa_ && qsa_kpool > 0u)
			? std::max<size_t>(1u, std::max<size_t>(max_seq_len_, cfg_.max_seq_len) /
	                                               qsa_kpool)
			: 0u;
	const size_t need_qsa_sel = (has_any_qsa_ && qsa_kpool > 0u)
	                                    ? std::max<size_t>(1u, cfg_.indexer_top_k / qsa_kpool)
	                                    : 0u;
	const size_t need_dsa_blk =
		has_any_dsa_
			? std::max<size_t>(1u, std::max<size_t>(max_seq_len_, cfg_.max_seq_len) /
	                                                       cfg_.glm5.dsa.kpool +
	                                               1u)
			: 0u;
	if (n_tokens <= scratch_tokens_ && x_norm_buf_ != nil &&
	    qsa_scores_max_blk_ >= need_qsa_blk && qsa_sel_max_blk_ >= need_qsa_sel &&
	    dsa_scores_max_blk_ >= need_dsa_blk &&
	    (!moe_group_scratch_wanted() || moe_indirect_buf_ != nil) &&
	    (!custom_moe_scratch_wanted() ||
	     (moe_raw_gu_buf_ != nil && moe_sorted_x_buf_ != nil && moe_ones_buf_ != nil &&
	      moe_indirect_gu_buf_ != nil &&
	      (!cfg_.moe_scale_input || moe_sorted_weights_buf_ != nil))) &&
	    (!dn_chunk_scratch_wanted() || dn_q_norm_buf_ != nil) &&
	    (!mamba_scratch_wanted() || mamba_proj_buf_ != nil) &&
	    (!moe_latent_scratch_wanted() || moe_lat_in_buf_ != nil) &&
	    (!has_gemma4_ple_ || experts_only_ || gemma4_ple_cur_buf_ != nil) &&
	    (!cfg_.has_altup() || experts_only_ || altup_pred_buf_ != nil) &&
	    (!cfg_.moe_parallel_dense || experts_only_ || ffn_parallel_buf_ != nil) &&
	    (need_fsk == 0u || (flash_splitk_cap_item_splits_ >= need_fsk &&
	                        flash_splitk_head_dim_ >= need_fsk_hd)) &&
	    (fused_pair_max_dim_ == 0u || (experts_only_ && !mtp_.loaded) ||
	     fused_pair_buf_ != nil) &&
	    (!cfg_.parallel_attn_ffn || (experts_only_ && !mtp_.loaded) || par_norm_buf_ != nil)) {
		if (!active_lora_by_key_.empty())
			return ensure_lora_tmp_buf(n_tokens);
		return 0;
	}

	int rc = sync();
	if (rc != 0)
		return rc;

	const uint32_t cap = std::max<uint32_t>(128u, n_tokens);
	const size_t d = cfg_.d_model;
	const size_t res_d = cfg_.residual_dim();
	const size_t d_ff = std::max<size_t>(max_d_ff_, cfg_.max_d_ff());
	const size_t d_ff_sh = (max_d_ff_shared_ > 0u) ? max_d_ff_shared_ : cfg_.d_ff_shared;
	const size_t max_hd = cfg_.max_head_dim();
	const size_t max_nkvh = cfg_.max_n_kv_heads();
	const size_t q_dim = static_cast<size_t>(cfg_.n_heads) * max_hd;
	const size_t attn_out_dim =
		cfg_.uses_mla() ? std::max<size_t>(q_dim, static_cast<size_t>(cfg_.n_heads) *
	                                                          cfg_.mla.v_head_dim)
				: q_dim;
	const size_t kv_dim = max_nkvh * max_hd;
	const bool need_trunk = (!experts_only_ || mtp_.loaded);

	@autoreleasepool {
		clear_token_scratch();

		token_ids_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * sizeof(int32_t));
		if (token_type_embd_buf_ != nil) {
			token_type_ids_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * sizeof(int32_t));
			if (!token_type_ids_buf_)
				goto oom;
		}
		hidden_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
		x_norm_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
		proj_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
		if (!token_ids_buf_ || !hidden_buf_ || !x_norm_buf_ || !proj_buf_)
			goto oom;

		if (need_trunk && d_ff > 0u && (!layers_.empty() || mtp_.loaded)) {
			ffn_gate_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * d_ff * sizeof(float));
			ffn_up_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * d_ff * sizeof(float));
			if (!ffn_gate_buf_ || !ffn_up_buf_)
				goto oom;
			if (any_fused_gate_up_) {
				fused_gate_up_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                      2u * d_ff * sizeof(float));
				if (!fused_gate_up_buf_)
					goto oom;
			}
		}

		if (has_any_moe_ || cfg_.is_moe()) {
			const size_t n_exp = std::max<size_t>(1u, cfg_.n_experts);
			const size_t top_k = std::max<size_t>(1u, cfg_.n_experts_used);
			const size_t d_ff_exp = std::max<size_t>(1u, cfg_.d_ff_expert);
			moe_logits_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * n_exp * sizeof(float));
			moe_exp_ids_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * top_k *
			                                    sizeof(int32_t));
			moe_exp_weights_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * top_k * sizeof(float));
			moe_act_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * top_k *
			                                d_ff_exp * sizeof(float));
			if (!moe_logits_buf_ || !moe_exp_ids_buf_ || !moe_exp_weights_buf_ ||
			    !moe_act_buf_)
				goto oom;

			if (has_any_shexp_ && d_ff_sh > 0u) {
				shexp_gate_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                   d_ff_sh * sizeof(float));
				shexp_up_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                 d_ff_sh * sizeof(float));
				shexp_out_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * d *
				                                  sizeof(float));
				if (!shexp_gate_buf_ || !shexp_up_buf_ || !shexp_out_buf_)
					goto oom;
			}

			if (moe_group_scratch_wanted()) {
				const size_t cap_exp =
					std::min<size_t>(n_exp, METAL_MOE_GROUP_MAX_LOCAL_EXPERTS);
				const size_t rows = static_cast<size_t>(cap) * top_k;
				const size_t tiles = std::max<size_t>(
					1u, moe_max_group_tiles(cap, static_cast<uint32_t>(top_k),
				                                static_cast<uint32_t>(cap_exp),
				                                METAL_MATMUL_BM_MMA));
				moe_expert_offsets_buf_ =
					alloc_shared_buf((cap_exp + 1u) * sizeof(uint32_t));
				moe_tile_offsets_buf_ =
					alloc_shared_buf((cap_exp + 1u) * sizeof(uint32_t));
				moe_sorted_idx_buf_ = alloc_shared_buf(rows * sizeof(uint32_t));
				moe_tok_slot_buf_ = alloc_shared_buf(rows * sizeof(uint32_t));
				moe_tile_map_buf_ =
					alloc_shared_buf(tiles * sizeof(MetalMoeTileDesc));
				moe_indirect_buf_ = alloc_shared_buf(sizeof(MetalMoeIndirectArgs));
				moe_sorted_x_buf_ = alloc_shared_buf(rows * moe_expert_in_max() *
				                                     sizeof(float));
				if (!moe_expert_offsets_buf_ || !moe_tile_offsets_buf_ ||
				    !moe_sorted_idx_buf_ || !moe_tok_slot_buf_ ||
				    !moe_tile_map_buf_ || !moe_indirect_buf_ || !moe_sorted_x_buf_)
					goto oom;
				moe_group_experts_cap_ = static_cast<uint32_t>(cap_exp);
			}
			if (custom_moe_scratch_wanted()) {
				const size_t rows = static_cast<size_t>(cap) * top_k;
				if (moe_sorted_x_buf_ == nil)
					moe_sorted_x_buf_ = alloc_shared_buf(
						rows * moe_expert_in_max() * sizeof(float));
				moe_raw_gu_buf_ =
					alloc_shared_buf(rows * 2u * d_ff_exp * sizeof(float));
				moe_ones_buf_ = alloc_shared_buf(rows * sizeof(float));
				moe_indirect_gu_buf_ =
					alloc_shared_buf(sizeof(MetalMoeIndirectArgs));
				if (cfg_.moe_scale_input) {
					moe_sorted_weights_buf_ =
						alloc_shared_buf(rows * sizeof(float));
					if (!moe_sorted_weights_buf_)
						goto oom;
				}
				if (!moe_sorted_x_buf_ || !moe_raw_gu_buf_ || !moe_ones_buf_ ||
				    !moe_indirect_gu_buf_)
					goto oom;
				float *ones = static_cast<float *>([moe_ones_buf_ contents]);
				for (size_t i = 0u; i < rows; i++)
					ones[i] = 1.0f;
			}
		}

		if (moe_latent_scratch_wanted()) {
			const size_t lat = cfg_.moe_latent_size;
			moe_lat_in_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * lat * sizeof(float));
			moe_lat_out_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * lat * sizeof(float));
			if (!moe_lat_in_buf_ || !moe_lat_out_buf_)
				goto oom;
		}

		if (mamba_scratch_wanted()) {
			const size_t conv_d = cfg_.ssm_qkv_dim;
			const size_t inner_d = cfg_.ssm_inner_dim;
			const size_t proj_d =
				std::max<size_t>(inner_d + conv_d + cfg_.ssm_val_heads, 3u * d);
			mamba_proj_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * proj_d * sizeof(float));
			mamba_xbc_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) *
			                         std::max<size_t>(conv_d, 1u) * sizeof(float));
			mamba_y_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) *
			                         std::max<size_t>(inner_d, d) * sizeof(float));
			if (!mamba_proj_buf_ || !mamba_xbc_buf_ || !mamba_y_buf_)
				goto oom;
		}

		if (need_trunk && cfg_.has_mhc() && !cfg_.is_glm5()) {
			const size_t lr = std::max<size_t>(1u, max_hc_low_rank_);
			mhc_xn_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
			mhc_di_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
			                               (lr + cfg_.hc_mult) * sizeof(float));
			mhc_lo_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * lr * sizeof(float));
			mhc_inject_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * cfg_.hc_mult *
			                                   sizeof(float));
			mhc_gate_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
			if (!mhc_xn_buf_ || !mhc_di_buf_ || !mhc_lo_buf_ || !mhc_inject_buf_ ||
			    !mhc_gate_buf_)
				goto oom;
		}

		if (need_trunk && has_any_full_) {
			const size_t q_raw_dim = has_any_gate_ ? (2u * q_dim) : q_dim;
			q_raw_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * q_raw_dim *
			                              sizeof(float));
			k_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * kv_dim * sizeof(float));
			v_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * kv_dim * sizeof(float));
			attn_out_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * attn_out_dim *
			                                 sizeof(float));
			if (!q_raw_buf_ || !k_buf_ || !v_buf_ || !attn_out_buf_)
				goto oom;
			if (any_fused_qkv_) {
				fused_qkv_buf_ =
					alloc_shared_buf(static_cast<size_t>(cap) *
				                         (q_raw_dim + 2u * kv_dim) * sizeof(float));
				if (!fused_qkv_buf_)
					goto oom;
			}
			if (has_any_gate_) {
				q_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * q_dim *
				                          sizeof(float));
				gate_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * q_dim *
				                             sizeof(float));
				if (!q_buf_ || !gate_buf_)
					goto oom;
			}
			if (has_any_qsa_ && cfg_.indexer_n_heads > 0u &&
			    cfg_.indexer_head_dim > 0u) {
				const size_t idx_q_dim = static_cast<size_t>(cfg_.indexer_n_heads) *
				                         cfg_.indexer_head_dim;
				const size_t max_blk = std::max<size_t>(1u, need_qsa_blk);
				const size_t n_sel = std::max<size_t>(1u, need_qsa_sel);
				qsa_q_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * idx_q_dim *
				                              sizeof(float));
				qsa_k_buf_ =
					alloc_shared_buf(static_cast<size_t>(cap) *
				                         cfg_.indexer_head_dim * sizeof(float));
				qsa_scores_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                   max_blk * sizeof(float));
				qsa_sel_blocks_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                       n_sel * sizeof(uint32_t));
				qsa_sel_counts_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                       sizeof(uint32_t));
				if (!qsa_q_buf_ || !qsa_k_buf_ || !qsa_scores_buf_ ||
				    !qsa_sel_blocks_buf_ || !qsa_sel_counts_buf_)
					goto oom;
				qsa_scores_max_blk_ = max_blk;
				qsa_sel_max_blk_ = n_sel;
			}
		}

		if (need_trunk && has_any_mla_) {
			const MlaParams &mp = cfg_.mla;
			const size_t row = mp.kv_row_elems();
			const size_t chunk = std::min<size_t>(cap, kMlaAbsorbChunk);
			const size_t lat_f = chunk * cfg_.n_heads * mp.kv_lora_rank;
			mla_kv_raw_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * row * sizeof(float));
			mla_stage_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * row * sizeof(float));
			mla_qabs_buf_ = alloc_shared_buf(lat_f * sizeof(float));
			mla_olat_buf_ = alloc_shared_buf(lat_f * sizeof(float));
			if (mp.q_lora_rank > 0u)
				mla_q_a_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
				                                mp.q_lora_rank * sizeof(float));
			if (!mla_kv_raw_buf_ || !mla_stage_buf_ || !mla_qabs_buf_ ||
			    !mla_olat_buf_ || (mp.q_lora_rank > 0u && !mla_q_a_buf_))
				goto oom;
			mla_absorb_cap_ = static_cast<uint32_t>(chunk);
		}

		if (!experts_only_ && !layers_.empty() && cfg_.is_glm5() && cfg_.has_mhc()) {
			glm5_inject_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
			                                    glm5_mhc_inject_width(cfg_.hc_mult) *
			                                    sizeof(float));
			if (!glm5_inject_buf_)
				goto oom;
		}

		if (!experts_only_ && has_any_kda_) {
			const KdaParams &kp = cfg_.glm5.kda;
			const size_t W = kp.width();
			const size_t win = std::min<size_t>(cap, kKdaChunkWindow);
			const size_t n_chk = (win + kKdaChunkSize - 1u) / kKdaChunkSize;
			kda_q_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
			kda_k_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
			kda_v_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
			kda_f_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
			kda_g_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
			kda_y_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * W * sizeof(float));
			kda_low_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * kp.head_dim *
			                                sizeof(float));
			kda_b_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * kp.num_heads *
			                              sizeof(float));
			kda_gc_buf_ = alloc_shared_buf(win * W * sizeof(float));
			kda_w_buf_ = alloc_shared_buf(win * W * sizeof(float));
			kda_u_buf_ = alloc_shared_buf(win * W * sizeof(float));
			kda_qt_buf_ = alloc_shared_buf(win * W * sizeof(float));
			kda_kh_buf_ = alloc_shared_buf(win * W * sizeof(float));
			kda_aq_buf_ = alloc_shared_buf(n_chk * kp.num_heads * kKdaChunkSize *
			                               kKdaChunkSize * sizeof(float));
			kda_dend_buf_ = alloc_shared_buf(n_chk * W * sizeof(float));
			if (!kda_q_buf_ || !kda_k_buf_ || !kda_v_buf_ || !kda_f_buf_ ||
			    !kda_g_buf_ || !kda_y_buf_ || !kda_low_buf_ || !kda_b_buf_ ||
			    !kda_gc_buf_ || !kda_w_buf_ || !kda_u_buf_ || !kda_qt_buf_ ||
			    !kda_kh_buf_ || !kda_aq_buf_ || !kda_dend_buf_)
				goto oom;
		}

		if (need_trunk && has_any_dsa_) {
			const DsaIndexerParams &dp = cfg_.glm5.dsa;
			const size_t idim = dp.head_dim;
			const size_t keep = std::max<size_t>(1u, dp.topk / dp.kpool);
			const size_t chunk = std::max<size_t>(1u, mla_absorb_cap_);
			dsa_k_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * idim * sizeof(float));
			dsa_q_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * dp.n_heads * idim *
			                              sizeof(float));
			dsa_w_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * dp.n_heads *
			                              sizeof(float));
			dsa_scores_buf_ = alloc_shared_buf(chunk * need_dsa_blk * sizeof(float));
			dsa_sel_buf_ = alloc_shared_buf(chunk * keep * sizeof(uint32_t));
			dsa_cnt_buf_ = alloc_shared_buf(chunk * sizeof(uint32_t));
			if (!dsa_k_buf_ || !dsa_q_buf_ || !dsa_w_buf_ || !dsa_scores_buf_ ||
			    !dsa_sel_buf_ || !dsa_cnt_buf_)
				goto oom;
			if (dp.kpool > 1u) {
				dsa_g_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * idim *
				                              sizeof(float));
				if (!dsa_g_buf_)
					goto oom;
			}
			dsa_scores_max_blk_ = need_dsa_blk;
		}

		if (!experts_only_ && has_any_linear_) {
			const size_t qkv_d = cfg_.ssm_qkv_dim;
			const size_t inner_d = cfg_.ssm_inner_dim;
			const size_t vh = cfg_.ssm_val_heads;
			lin_qkv_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * qkv_d * sizeof(float));
			lin_qkv_conv_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * qkv_d * sizeof(float));
			lin_z_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * inner_d *
			                              sizeof(float));
			lin_a_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * vh * sizeof(float));
			lin_b_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * vh * sizeof(float));
			lin_y_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * inner_d *
			                              sizeof(float));
			if (!lin_qkv_buf_ || !lin_qkv_conv_buf_ || !lin_z_buf_ || !lin_a_buf_ ||
			    !lin_b_buf_ || !lin_y_buf_)
				goto oom;
			if (dn_chunk_scratch_wanted()) {
				const size_t kd = cfg_.ssm_key_dim;
				const size_t vd = cfg_.ssm_val_dim;
				const size_t hc = static_cast<size_t>(cap) * vh;
				dn_q_norm_buf_ = alloc_shared_buf(hc * kd * sizeof(float));
				dn_k_norm_buf_ = alloc_shared_buf(hc * kd * sizeof(float));
				dn_w_buf_ = alloc_shared_buf(hc * kd * sizeof(float));
				dn_u_buf_ = alloc_shared_buf(hc * vd * sizeof(float));
				dn_y_raw_buf_ = alloc_shared_buf(hc * vd * sizeof(float));
				dn_g_cum_buf_ = alloc_shared_buf(hc * sizeof(float));
				if (!dn_q_norm_buf_ || !dn_k_norm_buf_ || !dn_w_buf_ ||
				    !dn_u_buf_ || !dn_y_raw_buf_ || !dn_g_cum_buf_)
					goto oom;
			}
		}

		if (!experts_only_ && has_any_ple_ && cfg_.has_ple()) {
			const size_t emb_dim =
				static_cast<size_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
			const size_t n_pl = std::max<size_t>(1u, cfg_.ple_layers.size());
			ple_emb_buf_ = alloc_zero_buf(n_pl * static_cast<size_t>(cap) * emb_dim *
			                              sizeof(float));
			ple_key_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
			ple_val_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
			ple_gated_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
			ple_conv_out_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
			if (!ple_emb_buf_ || !ple_key_buf_ || !ple_val_buf_ || !ple_gated_buf_ ||
			    !ple_conv_out_buf_)
				goto oom;
		}

		if (need_trunk && has_gemma4_ple_) {
			const size_t n_local = std::max<size_t>(1u, layers_.size());
			gemma4_ple_inp_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
			gemma4_ple_cur_buf_ = alloc_zero_buf(n_local * static_cast<size_t>(cap) *
			                                     cfg_.gemma4_ple_dim * sizeof(float));
			gemma4_ple_gate_buf_ = alloc_shared_buf(
				static_cast<size_t>(cap) * cfg_.gemma4_ple_dim * sizeof(float));
			if (!gemma4_ple_inp_buf_ || !gemma4_ple_cur_buf_ || !gemma4_ple_gate_buf_)
				goto oom;
		}

		if (need_trunk && cfg_.has_altup()) {
			const size_t np = cfg_.altup_num_inputs;
			altup_pred_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
			altup_active_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
			altup_routed_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * np * sizeof(float));
			laurel_mid_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
			                                   std::max<size_t>(1u, cfg_.laurel_rank) *
			                                   sizeof(float));
			laurel_out_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
			if (!altup_pred_buf_ || !altup_active_buf_ || !altup_routed_buf_ ||
			    !laurel_mid_buf_ || !laurel_out_buf_)
				goto oom;
		}

		if (need_trunk && cfg_.moe_parallel_dense) {
			ffn_parallel_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
			if (!ffn_parallel_buf_)
				goto oom;
		}
		if (need_trunk && cfg_.parallel_attn_ffn) {
			par_norm_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
			if (!par_norm_buf_)
				goto oom;
		}
		if (need_trunk && fused_pair_max_dim_ > 0u) {
			fused_pair_buf_ = alloc_shared_buf(static_cast<size_t>(cap) *
			                                   fused_pair_max_dim_ * sizeof(float));
			if (!fused_pair_buf_)
				goto oom;
		}

		if (need_fsk > 0u && need_fsk_hd > 0u) {
			const size_t fsk_hd = static_cast<size_t>(need_fsk_hd);
			const size_t fsk_head_slots =
				static_cast<size_t>(need_fsk) * static_cast<size_t>(cfg_.n_heads);
			const size_t fsk_o_bytes = fsk_head_slots * fsk_hd * sizeof(float);
			const size_t fsk_ml_bytes = fsk_head_slots * 2u * sizeof(float);
			flash_splitk_o_buf_ = alloc_zero_buf(fsk_o_bytes);
			flash_splitk_ml_buf_ = alloc_zero_buf(fsk_ml_bytes);
			if (!flash_splitk_o_buf_ || !flash_splitk_ml_buf_)
				goto oom;
			flash_splitk_cap_item_splits_ = need_fsk;
			flash_splitk_head_dim_ = need_fsk_hd;
		}

		if (mtp_.loaded) {
			const size_t eh_in = std::max<size_t>({
				static_cast<size_t>(mtp_.eh_proj.K),
				static_cast<size_t>(cfg_.d_model) + mtp_.hnorm_dim,
				2u * res_d,
			});
			if (ensure_mtp_h_buf(cap, true) != 0)
				goto oom;
			mtp_e_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
			mtp_h_norm_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
			mtp_eh_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * eh_in * sizeof(float));
			mtp_hidden_buf_ =
				alloc_shared_buf(static_cast<size_t>(cap) * res_d * sizeof(float));
			if (!mtp_h_buf_ || !mtp_e_buf_ || !mtp_h_norm_buf_ || !mtp_eh_buf_ ||
			    !mtp_hidden_buf_)
				goto oom;
		}

		if (!active_lora_by_key_.empty() && ensure_lora_tmp_buf(cap) != 0)
			goto oom;

		scratch_tokens_ = cap;
		return 0;

	oom:
		clear_token_scratch();
		return -ENOMEM;
	}
}

} /* namespace cinder::metal_internal */
