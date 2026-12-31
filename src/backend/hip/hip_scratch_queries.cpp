/*
 * Cinder: backend/hip/hip_scratch_queries.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/engine_options.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "core/prefill_kernels.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <initializer_list>
#include "backend/common/backend.h"

namespace cinder::hip_internal
{

/* ------------------------------------------------------------------ */
/* Encoder (bidirectional / embedding) execution                       */
/* ------------------------------------------------------------------ */

bool HipBackend::needs_fused_gate_up_buf() const
{
	return !experts_only_ && any_fused_gate_up_ &&
	       ((max_d_ff_ > 0u) ? max_d_ff_ : cfg_.d_ff) > 0u;
}
bool HipBackend::needs_fused_qkv_buf() const
{
	return !experts_only_ && any_fused_qkv_ && cfg_.n_heads > 0u && cfg_.n_kv_heads > 0u &&
	       cfg_.head_dim > 0u;
}
bool HipBackend::needs_fused_pair_buf() const
{
	return !experts_only_ && fused_pair_max_dim_ > 0u;
}
void HipBackend::clear_token_scratch()
{
	invalidate_graphs();
	free_dev(token_ids_buf_);
	free_dev(hidden_buf_);
	free_dev(x_norm_buf_);
	free_dev(proj_buf_);
	free_dev(h_nextn_buf_);
	free_dev(fused_qkv_buf_);
	free_dev(fused_pair_buf_);
	free_dev(q_raw_buf_);
	free_dev(q_buf_);
	free_dev(gate_buf_);
	free_dev(k_buf_);
	free_dev(v_buf_);
	free_dev(attn_out_buf_);
	free_dev(enc_gu_buf_);
	free_dev(enc_type_ids_buf_);
	free_dev(hy_proj_buf_);
	free_dev(hy_conv_buf_);
	free_dev(hy_y_buf_);
	free_dev(moe_lat_in_buf_);
	free_dev(moe_lat_acc_buf_);
	free_dev(lin_qkv_buf_);
	free_dev(lin_qkv_conv_buf_);
	free_dev(lin_z_buf_);
	free_dev(lin_a_buf_);
	free_dev(lin_b_buf_);
	free_dev(lin_y_buf_);
	free_dev(dn_q_norm_buf_);
	free_dev(dn_k_norm_buf_);
	free_dev(dn_w_buf_);
	free_dev(dn_u_buf_);
	free_dev(dn_g_cum_buf_);
	free_dev(dn_y_raw_buf_);
	free_dev(ffn_gate_buf_);
	free_dev(ffn_up_buf_);
	free_dev(moe_logits_buf_);
	free_dev(moe_wave_tmp_buf_);
	free_dev(moe_exp_ids_buf_);
	free_dev(moe_exp_weights_buf_);
	free_dev(moe_ones_weights_buf_);
	free_dev(moe_scaled_x_buf_);
	free_dev(moe_slot_out_buf_);
	free_dev(moe_act_buf_);
	free_dev(moe_expert_offsets_buf_);
	free_dev(moe_sorted_tok_idx_buf_);
	free_dev(moe_tok_slot_map_buf_);
	free_dev(moe_tile_map_buf_);
	free_dev(moe_tile_count_buf_);
	free_dev(moe_sorted_x_buf_);
	free_dev(moe_sorted_weights_buf_);
	free_dev(moe_acc_i32_slab_.ptr);
	free_dev(moe_ovf_log_slab_.ptr);
	free_dev(moe_ovf_count_slab_.ptr);
	moe_acc_i32_slab_ = {};
	moe_ovf_log_slab_ = {};
	moe_ovf_count_slab_ = {};
	moe_l3_acc_dirty_ = false;
	moe_group_n_local_ = 0u;
	free_dev(shexp_gate_buf_);
	free_dev(shexp_up_buf_);
	free_dev(shexp_out_buf_);
	free_dev(mhc_xn_buf_);
	free_dev(mhc_lo_buf_);
	free_dev(mhc_fused_buf_);
	free_dev(mhc_inject_buf_);
	free_dev(mhc_gate_buf_);
	free_dev(qsa_q_buf_);
	free_dev(qsa_k_buf_);
	free_dev(qsa_scores_buf_);
	free_dev(qsa_sel_blocks_buf_);
	free_dev(qsa_sel_counts_buf_);
	free_dev(ple_emb_buf_);
	free_dev(ple_key_buf_);
	free_dev(ple_val_buf_);
	free_dev(ple_gated_buf_);
	free_dev(ple_conv_out_buf_);
	free_dev(gemma4_ple_buf_);
	free_dev(gemma4_ple_gate_buf_);
	free_dev(g3n_logits_buf_);
	free_dev(g3n_pred_buf_);
	free_dev(g3n_active_buf_);
	free_dev(g3n_attn_buf_);
	free_dev(g3n_tmp_buf_);
	free_dev(g3n_laurel_mid_buf_);
	free_dev(g3n_laurel_buf_);
	free_dev(parallel_dense_buf_);
	free_dev(par_norm_buf_);
	gemma4_ple_tokens_ = 0u;
	gemma4_ple_pending_ = false;
	free_dev(mtp_e_buf_);
	free_dev(mtp_h_norm_buf_);
	free_dev(mtp_eh_buf_);
	free_dev(mtp_hidden_buf_);
	free_dev(mla_q_buf_);
	free_dev(mla_qa_buf_);
	free_dev(mla_qan_buf_);
	free_dev(mla_kv_raw_buf_);
	free_dev(mla_attn_buf_);
	free_dev(mla_qabs_buf_);
	free_dev(mla_olat_buf_);
	free_dev(mla_ckv_buf_);
	free_dev(mla_kpe_buf_);
	free_dev(mla_kvb_buf_);
	free_dev(mla_ml_buf_);
	free_dev(glm5_hc_dots_buf_);
	free_dev(glm5_hc_sumsq_buf_);
	free_dev(kda_raw_buf_);
	free_dev(kda_conv_buf_);
	free_dev(kda_f_buf_);
	free_dev(kda_g_buf_);
	free_dev(kda_b_buf_);
	free_dev(kda_low_buf_);
	free_dev(kda_y_buf_);
	free_dev(kda_w_buf_);
	free_dev(kda_u_buf_);
	free_dev(kda_qd_buf_);
	free_dev(kda_kd_buf_);
	free_dev(kda_aq_buf_);
	free_dev(kda_gl_buf_);
	free_dev(dsa_ik_buf_);
	free_dev(dsa_ig_buf_);
	free_dev(dsa_iw_buf_);
	free_dev(dsa_iq_buf_);
	free_dev(dsa_scores_buf_);
	free_dev(dsa_sel_buf_);
	free_dev(dsa_cnt_buf_);
	free_dev(moe_lim_x_buf_);
	free_dev(moe_lim_g_buf_);
	free_dev(moe_lim_u_buf_);
	free_dev(moe_lim_rows_buf_);
	free_dev(moe_lim_w_buf_);
	scratch_tokens_ = 0u;
	scratch_d_ff_expert_ = 0u;
	h_nextn_tokens_ = 0u;
	last_hidden_tokens_ = 0u;
	qsa_scores_max_blk_ = 0u;
	qsa_sel_max_blk_ = 0u;
	mla_chunk_keys_ = 0u;
	kda_rows_ = 0u;
	dsa_scores_max_blk_ = 0u;
}
void HipBackend::clear_scratch()
{
	clear_token_scratch();
	free_dev(mtp_h_buf_);
	mtp_h_cap_ = 0u;
	mtp_h_tokens_ = 0u;
	free_dev(logits_buf_);
	free_dev(wire_f16_buf_);
	clear_head_screen_scratch();
	free_dev(scope_res_buf_);
	free_dev(scope_steer_buf_);
	free_dev(lora_tmp_dev_);
	logits_cap_ = 0u;
	wire_f16_cap_ = 0u;
	scope_res_cap_ = 0u;
	scope_steer_cap_ = 0u;
	lora_tmp_bytes_ = 0u;
	host_token_ids_.clear();
	host_ple_emb_.clear();
	host_gemma4_ple_.clear();
	host_moe_ids_.clear();
	host_moe_weights_.clear();
	host_steer_buf_.clear();
	token_ids_pending_ = false;
	type_ids_pending_ = false;
	batch_meta_pending_ = false;
	batch_meta_cached_n_ = 0u;
	steer_pending_ = false;
	split_batched_ = false;
	split_pos_ = 0u;
	split_pre_hidden_.clear();
	split_batch_items_.clear();
}
int HipBackend::ensure_logits_buf(size_t needed_bytes)
{
	if (needed_bytes <= logits_cap_ && logits_buf_ != nullptr)
		return 0;

	int rc = sync();
	if (rc != 0)
		return rc;

	free_dev(logits_buf_);
	logits_cap_ = 0u;
	logits_buf_ = alloc_dev(needed_bytes);
	if (!logits_buf_)
		return -ENOMEM;
	logits_cap_ = needed_bytes;
	return 0;
}
int HipBackend::ensure_wire_f16_buf(size_t needed_bytes)
{
	if (needed_bytes <= wire_f16_cap_ && wire_f16_buf_ != nullptr)
		return 0;

	int rc = sync();
	if (rc != 0)
		return rc;

	free_dev(wire_f16_buf_);
	wire_f16_cap_ = 0u;
	wire_f16_buf_ = alloc_dev(needed_bytes);
	if (!wire_f16_buf_)
		return -ENOMEM;
	wire_f16_cap_ = needed_bytes;
	return 0;
}
int HipBackend::ensure_scope_res_buf(size_t needed_bytes)
{
	if (needed_bytes <= scope_res_cap_ && scope_res_buf_ != nullptr)
		return 0;

	int rc = sync();
	if (rc != 0)
		return rc;

	free_dev(scope_res_buf_);
	scope_res_cap_ = 0u;
	scope_res_buf_ = alloc_dev(needed_bytes);
	if (!scope_res_buf_)
		return -ENOMEM;
	scope_res_cap_ = needed_bytes;
	return 0;
}
int HipBackend::ensure_scope_steer_buf(size_t needed_bytes)
{
	if (needed_bytes <= scope_steer_cap_ && scope_steer_buf_ != nullptr)
		return 0;

	int rc = sync_impl();
	if (rc != 0)
		return rc;

	free_dev(scope_steer_buf_);
	scope_steer_cap_ = 0u;
	scope_steer_buf_ = alloc_dev(needed_bytes);
	if (!scope_steer_buf_)
		return -ENOMEM;
	scope_steer_cap_ = needed_bytes;
	return 0;
}
/* ------------------------------------------------------------------ */
/* DeepSeek-family MLA: attention over the compressed [c_kv | k_pe] KV */
/* ------------------------------------------------------------------ */

/* The flash prefill pads q / k and v heads to whole 16-wide WMMA fragments, up to kMlaFlashMaxDim. */
bool HipBackend::mla_flash_dims_ok() const
{
	return cfg_.mla.qk_head_dim() <= kMlaFlashMaxDim && cfg_.mla.v_head_dim <= kMlaFlashMaxDim;
}
/* Prefill-sized calls attend over decompressed per-head K / V on the matrix cores once their scratch is resident. */
bool HipBackend::mla_decompress_prefill_ok(uint32_t n_tokens) const
{
	return n_tokens >= kMlaDecompressMinTokens && active_matmul_path() != MatmulPath::Scalar &&
	       mla_flash_dims_ok() && mla_kvb_buf_ != nullptr && mla_chunk_keys_ >= 16u;
}
/* True when this instance runs MLA attention (a worker that serves only experts keeps no attention scratch). */
bool HipBackend::mla_scratch_wanted() const
{
	return cfg_.uses_mla() && !experts_only_ && (has_any_mla_ || mtp_.loaded);
}
/* True when the decompressed-prefill chunk scratch is provisioned (the Scalar path never uses it). */
bool HipBackend::mla_prefill_scratch_wanted() const
{
	return mla_scratch_wanted() && active_matmul_path() != MatmulPath::Scalar &&
	       mla_flash_dims_ok();
}
/* Keys per decompressed prefill chunk: a bounded K / V working set whatever the context length. */
uint32_t HipBackend::mla_prefill_chunk_keys() const
{
	const MlaParams &p = cfg_.mla;
	const size_t row_floats =
		static_cast<size_t>(cfg_.n_heads) * (p.qk_nope_head_dim + p.v_head_dim) +
		p.kv_lora_rank + std::max<size_t>(1u, p.rope_dim());
	size_t keys = kMlaPrefillScratchBytes / (row_floats * sizeof(float));
	keys = std::clamp<size_t>(keys, 256u, 8192u);
	const size_t ctx = std::max<size_t>(
		{static_cast<size_t>(max_seq_len_), static_cast<size_t>(cfg_.max_seq_len), 16u});
	keys = std::min(keys, (ctx + 15u) & ~size_t{15u});
	return static_cast<uint32_t>(keys & ~size_t{15u});
}
/* Largest Split-K count choose_split_k() can return for cfg_.n_heads (none once one item fills the grid). */
uint32_t HipBackend::mla_split_capacity() const
{
	if (cfg_.n_heads == 0u || cfg_.n_heads >= kHipSplitKTargetWg)
		return 1u;
	return std::clamp((kHipSplitKTargetWg + cfg_.n_heads - 1u) / cfg_.n_heads, 2u, kMaxSplitK);
}
/* Queries one absorbed attention launch group covers (GLM-5.3 prefill also runs its sparse DSA groups this wide). */
uint32_t HipBackend::mla_abs_items() const
{
	return cfg_.is_glm5() ? std::max(kMlaAbsMaxItems, kGlm5SparseItems) : kMlaAbsMaxItems;
}
/* True when this instance runs GLM-5.3 Kimi Delta Attention layers (a worker that serves only experts keeps no scratch). */
bool HipBackend::kda_scratch_wanted() const
{
	return cfg_.is_glm5() && has_any_kda_ && !experts_only_;
}
/* True when this instance runs DSA layers (trunk or MTP block). */
bool HipBackend::dsa_scratch_wanted() const
{
	return cfg_.is_glm5() && !experts_only_ &&
	       (has_any_dsa_ || (mtp_.loaded && mtp_.layer.has_dsa));
}
bool HipBackend::moe_layer_uses_limited_path(const HipLayerWeights &lw) const
{
	if (!lw.is_moe || lw.exp_end <= lw.exp_start || !lw.ffn_down_exps.valid())
		return false;
	return cfg_.swiglu_limit > 0.0f || cfg_.ffn_act == FfnActivation::GptOssSwiGlu ||
	       cfg_.moe_ffn_act == FfnActivation::GeGluTanh || lw.moe_non_gated ||
	       lw.moe_latent_dim > 0u || (lw.moe_fused_gate_up && cfg_.moe_gate_up_interleaved) ||
	       lw.moe_gate_up_exps_bias != nullptr || lw.moe_gate_exps_bias != nullptr ||
	       lw.moe_up_exps_bias != nullptr || lw.moe_down_exps_bias != nullptr;
}
/* True when routed experts run through the per-expert gather/matmul/scatter path instead of fused registry kernels. */
bool HipBackend::moe_limit_scratch_wanted() const
{
	if (!(has_any_moe_ || (mtp_.loaded && mtp_.layer.is_moe)))
		return false;
	if (cfg_.swiglu_limit > 0.0f || cfg_.ffn_act == FfnActivation::GptOssSwiGlu ||
	    cfg_.moe_ffn_act == FfnActivation::GeGluTanh || cfg_.moe_gate_up_interleaved)
		return true;
	for (const auto &lw : layers_) {
		if (moe_layer_uses_limited_path(lw))
			return true;
	}
	return mtp_.loaded && moe_layer_uses_limited_path(mtp_.layer);
}
bool HipBackend::moe_layer_supports_grouped(const HipLayerWeights &lw,
                                            uint32_t max_sorted_rows) const
{
	if (moe_layer_uses_limited_path(lw))
		return false;
	if (!lw.is_moe || lw.exp_end <= lw.exp_start || !lw.ffn_down_exps.valid())
		return false;
	const HipExpertWeight &gate_w =
		lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
	const HipExpertWeight &up_w = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;
	return quant_registry_.supports_grouped_moe_layer(gate_w, up_w, lw.moe_fused_gate_up,
	                                                  lw.ffn_down_exps, max_sorted_rows);
}
/* True when prefill-sized MoE batches can use the token-grouped kernels (scratch is provisioned). */
bool HipBackend::moe_group_scratch_wanted() const
{
	if (active_matmul_path() == MatmulPath::Scalar)
		return false;
	if (cfg_.swiglu_limit > 0.0f || cfg_.ffn_act == FfnActivation::GptOssSwiGlu ||
	    cfg_.moe_ffn_act == FfnActivation::GeGluTanh || cfg_.moe_gate_up_interleaved)
		return false; /* per-expert path runs via run_moe_limited_experts */
	if (!has_any_moe_ && !(mtp_.loaded && mtp_.layer.is_moe))
		return false;
	const uint32_t n_local = (exp_end_ > exp_start_) ? (exp_end_ - exp_start_) : 0u;
	if (n_local == 0u || n_local > kMoeGroupMaxLocalExperts || cfg_.n_experts_used == 0u ||
	    cfg_.d_ff_expert == 0u || cfg_.d_model == 0u)
		return false;
	for (const auto &layer : layers_) {
		if (moe_layer_supports_grouped(layer))
			return true;
	}
	return mtp_.loaded && moe_layer_supports_grouped(mtp_.layer);
}
/* Mamba-2 / ShortConv layers need token scratch for their in_proj rows, convolved rows and mixer output. */
bool HipBackend::hybrid_scratch_wanted() const
{
	return !experts_only_ && (has_any_mamba2_ || has_any_shortconv_);
}
/* Widest Nemotron-H latent MoE bottleneck among the resident layers (0 when none is latent); an experts_only worker runs it too. */
uint32_t HipBackend::moe_latent_max_dim() const
{
	uint32_t m = 0u;
	for (const HipLayerWeights &lw : layers_)
		m = std::max(m, lw.moe_latent_dim);
	return m;
}
/* True when single-sequence prefill can use the Chunked WY DeltaNet kernels (6 FP32 dn_* scratch buffers are provisioned). */
bool HipBackend::dn_chunk_scratch_wanted() const
{
	return !experts_only_ && active_matmul_path() != MatmulPath::Scalar && has_any_linear_ &&
	       cfg_.ssm_val_heads > 0u &&
	       deltanet_chunk_dims_eligible(cfg_.ssm_key_dim, cfg_.ssm_val_dim);
}
bool HipBackend::use_grouped_moe(const HipLayerWeights &lw, uint32_t n_tokens) const
{
	const uint32_t n_local = lw.exp_end - lw.exp_start;
	if (n_tokens < kMoeGroupMinTokens || n_local > kMoeGroupMaxLocalExperts ||
	    active_matmul_path() == MatmulPath::Scalar || moe_tile_map_buf_ == nullptr ||
	    n_local > moe_group_n_local_ ||
	    static_cast<uint64_t>(n_tokens) * cfg_.n_experts_used >
	            std::numeric_limits<uint32_t>::max())
		return false;
	return moe_layer_supports_grouped(lw, n_tokens * cfg_.n_experts_used);
}

} /* namespace cinder::hip_internal */
