/*
 * Cinder: backend/metal/metal_scratch_helpers.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "core/glm5_model.h"
#include "core/mla_model.h"
#include "core/moe_grouping.h"
#include "core/prefill_kernels.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace cinder::metal_internal
{

void MetalBackend::clear_token_scratch()
{
	release_buf(token_ids_buf_);
	release_buf(token_type_ids_buf_);
	release_buf(hidden_buf_);
	release_buf(x_norm_buf_);
	release_buf(proj_buf_);
	release_buf(fused_qkv_buf_);
	release_buf(fused_pair_buf_);
	release_buf(q_raw_buf_);
	release_buf(q_buf_);
	release_buf(gate_buf_);
	release_buf(k_buf_);
	release_buf(v_buf_);
	release_buf(attn_out_buf_);
	release_buf(lin_qkv_buf_);
	release_buf(lin_qkv_conv_buf_);
	release_buf(lin_z_buf_);
	release_buf(lin_a_buf_);
	release_buf(lin_b_buf_);
	release_buf(lin_y_buf_);
	release_buf(mamba_proj_buf_);
	release_buf(mamba_xbc_buf_);
	release_buf(mamba_y_buf_);
	release_buf(moe_lat_in_buf_);
	release_buf(moe_lat_out_buf_);
	release_buf(dn_q_norm_buf_);
	release_buf(dn_k_norm_buf_);
	release_buf(dn_w_buf_);
	release_buf(dn_u_buf_);
	release_buf(dn_g_cum_buf_);
	release_buf(dn_y_raw_buf_);
	release_buf(ffn_gate_buf_);
	release_buf(ffn_up_buf_);
	release_buf(fused_gate_up_buf_);
	release_buf(moe_logits_buf_);
	release_buf(moe_exp_ids_buf_);
	release_buf(moe_exp_weights_buf_);
	release_buf(moe_act_buf_);
	release_buf(moe_expert_offsets_buf_);
	release_buf(moe_tile_offsets_buf_);
	release_buf(moe_sorted_idx_buf_);
	release_buf(moe_tok_slot_buf_);
	release_buf(moe_tile_map_buf_);
	release_buf(moe_indirect_buf_);
	release_buf(moe_indirect_gu_buf_);
	release_buf(moe_sorted_x_buf_);
	release_buf(moe_sorted_weights_buf_);
	release_buf(moe_raw_gu_buf_);
	release_buf(moe_ones_buf_);
	moe_group_experts_cap_ = 0u;
	release_buf(shexp_gate_buf_);
	release_buf(shexp_up_buf_);
	release_buf(shexp_out_buf_);
	release_buf(mhc_xn_buf_);
	release_buf(mhc_di_buf_);
	release_buf(mhc_lo_buf_);
	release_buf(mhc_inject_buf_);
	release_buf(mhc_gate_buf_);
	release_buf(qsa_q_buf_);
	release_buf(qsa_k_buf_);
	release_buf(qsa_scores_buf_);
	release_buf(qsa_sel_blocks_buf_);
	release_buf(qsa_sel_counts_buf_);
	release_buf(glm5_inject_buf_);
	release_buf(kda_q_buf_);
	release_buf(kda_k_buf_);
	release_buf(kda_v_buf_);
	release_buf(kda_f_buf_);
	release_buf(kda_g_buf_);
	release_buf(kda_y_buf_);
	release_buf(kda_low_buf_);
	release_buf(kda_b_buf_);
	release_buf(kda_gc_buf_);
	release_buf(kda_w_buf_);
	release_buf(kda_u_buf_);
	release_buf(kda_qt_buf_);
	release_buf(kda_kh_buf_);
	release_buf(kda_aq_buf_);
	release_buf(kda_dend_buf_);
	release_buf(dsa_k_buf_);
	release_buf(dsa_g_buf_);
	release_buf(dsa_q_buf_);
	release_buf(dsa_w_buf_);
	release_buf(dsa_scores_buf_);
	release_buf(dsa_sel_buf_);
	release_buf(dsa_cnt_buf_);
	release_buf(ple_emb_buf_);
	release_buf(ple_key_buf_);
	release_buf(ple_val_buf_);
	release_buf(ple_gated_buf_);
	release_buf(ple_conv_out_buf_);
	release_buf(flash_splitk_o_buf_);
	release_buf(flash_splitk_ml_buf_);
	flash_splitk_cap_item_splits_ = 0u;
	flash_splitk_head_dim_ = 0u;
	release_buf(gemma4_ple_inp_buf_);
	release_buf(gemma4_ple_cur_buf_);
	release_buf(gemma4_ple_gate_buf_);
	release_buf(altup_pred_buf_);
	release_buf(altup_active_buf_);
	release_buf(altup_routed_buf_);
	release_buf(laurel_mid_buf_);
	release_buf(laurel_out_buf_);
	release_buf(ffn_parallel_buf_);
	release_buf(par_norm_buf_);
	gemma4_ple_cur_tokens_ = 0u;
	release_buf(mtp_e_buf_);
	release_buf(mtp_h_norm_buf_);
	release_buf(mtp_eh_buf_);
	release_buf(mtp_hidden_buf_);
	release_buf(mla_q_a_buf_);
	release_buf(mla_kv_raw_buf_);
	release_buf(mla_stage_buf_);
	release_buf(mla_qabs_buf_);
	release_buf(mla_olat_buf_);
	release_buf(mla_kvb_buf_);
	mla_kvb_cap_bytes_ = 0u;
	mla_absorb_cap_ = 0u;
	scratch_tokens_ = 0u;
	qsa_scores_max_blk_ = 0u;
	qsa_sel_max_blk_ = 0u;
	dsa_scores_max_blk_ = 0u;
}

void MetalBackend::clear_scratch()
{
	clear_token_scratch();
	clear_head_screen_scratch();
	free_buf(lora_tmp_buf_);
	lora_tmp_cap_bytes_ = 0u;
	free_buf(mtp_h_buf_);
	mtp_h_cap_ = 0u;
	mtp_h_tokens_ = 0u;
	free_buf(logits_buf_);
	logits_cap_ = 0u;
	free_buf(steer_staging_buf_);
	steer_staging_cap_ = 0u;
}

int MetalBackend::ensure_mtp_h_buf(uint32_t n_tokens, bool preserve)
{
	const size_t need_bytes =
		static_cast<size_t>(n_tokens) * cfg_.residual_dim() * sizeof(float);
	if (need_bytes <= mtp_h_cap_ && mtp_h_buf_ != nil)
		return 0;

	int rc = sync();
	if (rc != 0)
		return rc;

	const uint32_t cap = std::max<uint32_t>(128u, n_tokens);
	const size_t new_bytes = static_cast<size_t>(cap) * cfg_.residual_dim() * sizeof(float);
	id<MTLBuffer> new_buf = alloc_zero_buf(new_bytes);
	if (new_buf == nil)
		return -ENOMEM;

	if (preserve && mtp_h_buf_ != nil && mtp_h_tokens_ > 0u) {
		const size_t copy_bytes = std::min(static_cast<size_t>(mtp_h_tokens_) *
		                                           cfg_.residual_dim() * sizeof(float),
		                                   std::min(mtp_h_cap_, new_bytes));
		if (copy_bytes > 0u)
			std::memcpy([new_buf contents], [mtp_h_buf_ contents], copy_bytes);
	}
	release_buf(mtp_h_buf_);
	mtp_h_buf_ = new_buf;
	mtp_h_cap_ = new_bytes;
	return 0;
}

/* Grouped MoE prefill scratch is only needed while a matrix-core path can be selected. */
bool MetalBackend::moe_group_scratch_wanted() const
{
	return (has_any_moe_ || cfg_.is_moe()) && cfg_.n_experts > 0u && cfg_.n_experts_used > 0u &&
	       active_matmul_path() != MatmulPath::Scalar;
}

bool MetalBackend::custom_moe_scratch_wanted() const
{
	if (!(has_any_moe_ || cfg_.is_moe()) || cfg_.n_experts == 0u || cfg_.n_experts_used == 0u)
		return false;
	return cfg_.ffn_act == FfnActivation::GptOssSwiGlu ||
	       cfg_.moe_ffn_act == FfnActivation::GeGluTanh || cfg_.moe_gate_up_interleaved ||
	       cfg_.moe_scale_input || (!cfg_.uses_mla() && cfg_.swiglu_limit > 0.0f) ||
	       has_any_moe_gu_bias_ || has_any_moe_non_gated_;
}

bool MetalBackend::mamba_scratch_wanted() const
{
	return !experts_only_ && (has_any_mamba2_ || has_any_shortconv_);
}

bool MetalBackend::moe_latent_scratch_wanted() const
{
	return (has_any_moe_ || cfg_.is_moe()) && cfg_.moe_latent_size > 0u;
}

/* Widest per-row expert input: d_model, or the latent width when a latent bottleneck feeds the experts. */
size_t MetalBackend::moe_expert_in_max() const
{
	return std::max<size_t>(cfg_.d_model, cfg_.moe_latent_size);
}

/* Chunked DeltaNet prefill scratch is only needed while a matrix-core path can be selected. */
bool MetalBackend::dn_chunk_scratch_wanted() const
{
	return !experts_only_ && active_matmul_path() != MatmulPath::Scalar && has_any_linear_ &&
	       cfg_.ssm_val_heads > 0u &&
	       deltanet_chunk_dims_eligible(cfg_.ssm_key_dim, cfg_.ssm_val_dim);
}

/* Decompressing the prefix is worth its K / V scratch on the matrix-core paths for multi-token single-sequence calls. */
bool MetalBackend::mla_wants_decompress(const SlotBatchSpec &spec) const
{
	return mla_flash_ok_ && matmul_path_ != MatmulPath::Scalar && !spec.is_batched() &&
	       spec.n_tokens >= kMlaDecompressMinTokens;
}

size_t MetalBackend::mla_kvb_bytes(const SlotBatchSpec &spec) const
{
	const size_t cols = static_cast<size_t>(cfg_.n_heads) *
	                    (cfg_.mla.qk_nope_head_dim + cfg_.mla.v_head_dim);
	return (static_cast<size_t>(spec.pos) + spec.n_tokens) * cols * sizeof(uint16_t);
}

bool MetalBackend::mla_use_decompress(const SlotBatchSpec &spec) const
{
	return mla_wants_decompress(spec) && mla_kvb_buf_ != nil &&
	       mla_kvb_bytes(spec) <= mla_kvb_cap_bytes_;
}

uint32_t MetalBackend::flash_splitk_head_dim() const
{
	uint32_t best = 0u;
	for (const auto &lw : layers_) {
		if (lw.head_dim == 64u || lw.head_dim == 128u || lw.head_dim == 256u)
			best = std::max(best, lw.head_dim);
	}
	if (mtp_.loaded && (mtp_.layer.head_dim == 64u || mtp_.layer.head_dim == 128u ||
	                    mtp_.layer.head_dim == 256u))
		best = std::max(best, mtp_.layer.head_dim);
	return best;
}

uint32_t MetalBackend::flash_splitk_wanted_item_splits(uint32_t cap) const
{
	if (!has_metal4_flash_attn_ || experts_only_ || cfg_.uses_mla() ||
	    cap < kFlashAttnMinTokens || cfg_.n_heads == 0u)
		return 0u;
	const uint32_t fsk_hd = flash_splitk_head_dim();
	if (fsk_hd == 0u)
		return 0u;
	auto slots_for = [&](uint32_t n) -> uint32_t {
		const uint64_t q_tiles = (static_cast<uint64_t>(n) + 31ull) / 32ull;
		const uint64_t base_wg = static_cast<uint64_t>(cfg_.n_heads) * q_tiles;
		if (base_wg >= kMetalTargetWg)
			return 0u;
		const uint32_t want =
			static_cast<uint32_t>((kMetalTargetWg + base_wg - 1ull) / base_wg);
		const uint32_t cap_splits = flash_splitk_max_splits_for_bytes(
			kMaxFlashSplitKBytes, n, cfg_.n_heads, fsk_hd, kMaxSplitK);
		const uint32_t splits = std::min(want, cap_splits);
		if (splits < 2u)
			return 0u;
		uint64_t prod = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(n), static_cast<uint64_t>(splits),
		                           &prod) ||
		    prod > std::numeric_limits<uint32_t>::max())
			return 0u;
		return static_cast<uint32_t>(prod);
	};
	/* Budget for both full chunks of `cap` and smaller partial tail chunks (e.g. 32..128 tokens). */
	uint32_t need = slots_for(cap);
	for (uint32_t probe : {32u, 64u, 128u}) {
		if (probe < cap)
			need = std::max(need, slots_for(probe));
	}
	return need;
}

int MetalBackend::ensure_lora_tmp_buf(uint32_t n_tokens)
{
	if (active_lora_by_key_.empty() || max_active_lora_rank_ == 0u || n_tokens == 0u)
		return 0;
	const uint64_t elems64 =
		static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(max_active_lora_rank_);
	if (elems64 > std::numeric_limits<size_t>::max() / sizeof(float))
		return -EINVAL;
	const size_t need_bytes = static_cast<size_t>(elems64) * sizeof(float);
	if (need_bytes <= lora_tmp_cap_bytes_ && lora_tmp_buf_ != nil)
		return 0;

	int rc = sync();
	if (rc != 0)
		return rc;

	const uint32_t cap = std::max<uint32_t>(128u, n_tokens);
	const uint64_t cap_elems64 =
		static_cast<uint64_t>(cap) * static_cast<uint64_t>(max_active_lora_rank_);
	const size_t alloc_bytes =
		(cap_elems64 <= std::numeric_limits<size_t>::max() / sizeof(float))
			? static_cast<size_t>(cap_elems64) * sizeof(float)
			: need_bytes;
	@autoreleasepool {
		release_buf(lora_tmp_buf_);
		lora_tmp_cap_bytes_ = 0u;
		lora_tmp_buf_ = alloc_shared_buf(alloc_bytes);
		if (lora_tmp_buf_ == nil)
			return -ENOMEM;
		lora_tmp_cap_bytes_ = alloc_bytes;
	}
	return 0;
}

int MetalBackend::ensure_logits_buf(size_t needed_bytes)
{
	if (needed_bytes <= logits_cap_ && logits_buf_ != nil)
		return 0;

	int rc = sync();
	if (rc != 0)
		return rc;

	@autoreleasepool {
		release_buf(logits_buf_);
		logits_cap_ = 0u;
		logits_buf_ = alloc_shared_buf(needed_bytes);
		if (logits_buf_ == nil)
			return -ENOMEM;
		logits_cap_ = needed_bytes;
	}
	return 0;
}

} /* namespace cinder::metal_internal */
