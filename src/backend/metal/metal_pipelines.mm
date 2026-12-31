/*
 * Cinder: backend/metal/metal_pipelines.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "base/log.h"
#include "core/mla_model.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include "core/model_config.h"

namespace cinder::metal_internal
{

struct MetalBackend::PsoSpec {
	const char *name;
	id<MTLComputePipelineState> MetalBackend::*slot;
};

const std::vector<MetalBackend::PsoSpec> &MetalBackend::pso_table()
{
	static const std::vector<PsoSpec> kTable = {
		{"rmsnorm", &MetalBackend::pso_rmsnorm_},
		{"rmsnorm_unit", &MetalBackend::pso_rmsnorm_unit_},
		{"split_q_gate", &MetalBackend::pso_split_q_},
		{"split_qkv_rows", &MetalBackend::pso_split_qkv_},
		{"split_pair_rows", &MetalBackend::pso_split_pair_},
		{"rope_apply", &MetalBackend::pso_rope_},
		{"rope_apply_mrope", &MetalBackend::pso_rope_mrope_},
		{"q_attn_temp_scale", &MetalBackend::pso_q_attn_temp_},
		{"inject_hidden_rows", &MetalBackend::pso_inject_rows_},
		{"add_hidden_rows", &MetalBackend::pso_add_rows_},
		{"kv_cache_write", &MetalBackend::pso_kv_write_},
		{"gqa_attention", &MetalBackend::pso_gqa_attn_},
		{"swiglu_mul", &MetalBackend::pso_swiglu_},
		{"geglu_mul", &MetalBackend::pso_geglu_mul_},
		{"altup_extract_stream_f32", &MetalBackend::pso_altup_extract_},
		{"altup_mag_norm_store_f32", &MetalBackend::pso_altup_mag_norm_},
		{"altup_predict_mix_f32", &MetalBackend::pso_altup_predict_},
		{"altup_correct_mix_f32", &MetalBackend::pso_altup_correct_},
		{"altup_ple_add_inactive_f32", &MetalBackend::pso_altup_ple_add_},
		{"laurel_combine_f32", &MetalBackend::pso_laurel_combine_},
		{"gaussian_topk_geglu_tanh_f32", &MetalBackend::pso_gaussian_geglu_},
		{"vec_scale", &MetalBackend::pso_vec_scale_},
		{"logit_softcap", &MetalBackend::pso_logit_softcap_},
		{"add_residual", &MetalBackend::pso_add_res_},
		{"zero_f32", &MetalBackend::pso_zero_f32_},
		{"copy_f32", &MetalBackend::pso_copy_f32_},
		{"concat_2d", &MetalBackend::pso_concat_2d_},
		{"deltanet_conv1d_silu", &MetalBackend::pso_conv1d_},
		{"deltanet_recurrence_norm", &MetalBackend::pso_deltanet_},
		{"pack_fp32_to_fp16", &MetalBackend::pso_pack_f16_},
		{"unpack_fp16_to_fp32", &MetalBackend::pso_unpack_f16_},
		{"add_fp16_to_fp32", &MetalBackend::pso_add_f16_},
		{"moe_router_topk", &MetalBackend::pso_moe_router_},
		{"shared_expert_gate_add", &MetalBackend::pso_shexp_gate_add_},
		{"mhc_broadcast_embed", &MetalBackend::pso_mhc_broadcast_},
		{"mhc_rmsnorm", &MetalBackend::pso_mhc_rmsnorm_},
		{"mhc_split_scale_silu", &MetalBackend::pso_mhc_split_silu_},
		{"mhc_mix_gated", &MetalBackend::pso_mhc_mix_gated_},
		{"mhc_post_combine", &MetalBackend::pso_mhc_combine_},
		{"mhc_mean_collapse", &MetalBackend::pso_mhc_mean_collapse_},
		{"qsa_write_raw_k", &MetalBackend::pso_qsa_write_raw_},
		{"qsa_pool_keys", &MetalBackend::pso_qsa_pool_},
		{"qsa_select_blocks", &MetalBackend::pso_qsa_select_},
		{"gqa_attention_sparse", &MetalBackend::pso_gqa_attn_sparse_},
		{"gqa_attention_sparse_splitk", &MetalBackend::pso_gqa_attn_sparse_splitk_},
		{"ple_gate_value", &MetalBackend::pso_ple_gate_value_},
		{"ple_dilated_conv1d_silu", &MetalBackend::pso_ple_conv1d_},
		{"ple_add_residual", &MetalBackend::pso_ple_add_res_},
		{"rope_apply_batched", &MetalBackend::pso_rope_batched_},
		{"deltanet_conv1d_silu_batched", &MetalBackend::pso_conv1d_batched_},
		{"deltanet_recurrence_norm_batched", &MetalBackend::pso_deltanet_batched_},
		{"kv_cache_write_paged", &MetalBackend::pso_kv_write_paged_},
		{"gqa_attention_paged", &MetalBackend::pso_gqa_paged_},
		{"gqa_attention_paged_splitk", &MetalBackend::pso_gqa_paged_splitk_},
		{"gqa_splitk_reduce", &MetalBackend::pso_gqa_splitk_reduce_},
		{"gqa_attention_paged_flash_d64", &MetalBackend::pso_gqa_paged_flash_d64_},
		{"gqa_attention_paged_flash_d128", &MetalBackend::pso_gqa_paged_flash_d128_},
		{"gqa_attention_paged_flash_d256", &MetalBackend::pso_gqa_paged_flash_d256_},
		{"deltanet_chunk_wy_prep", &MetalBackend::pso_dn_chunk_wy_prep_},
		{"deltanet_chunk_state_out_k64", &MetalBackend::pso_dn_chunk_state_out_k64_},
		{"deltanet_chunk_state_out_k128", &MetalBackend::pso_dn_chunk_state_out_k128_},
		{"deltanet_rms_norm_gate", &MetalBackend::pso_dn_rms_norm_gate_},
		{"mamba2_conv1d_silu_f32", &MetalBackend::pso_mamba2_conv_},
		{"mamba2_decode_ssm_f32", &MetalBackend::pso_mamba2_decode_f32_},
		{"mamba2_decode_ssm_bf16", &MetalBackend::pso_mamba2_decode_bf16_},
		{"mamba2_prefill_ssd_chunk_f32", &MetalBackend::pso_mamba2_ssd_f32_},
		{"mamba2_prefill_ssd_chunk_bf16", &MetalBackend::pso_mamba2_ssd_bf16_},
		{"mamba2_gated_rmsnorm_f32", &MetalBackend::pso_mamba2_norm_},
		{"shortconv_fused_f32", &MetalBackend::pso_shortconv_},
		{"relu2_f32", &MetalBackend::pso_relu2_},
		{"moe_expert_bias_relu2_f32", &MetalBackend::pso_moe_relu2_},
		{"residual_add_scaled_f32", &MetalBackend::pso_add_res_scaled_},
		{"moe_group_tokens", &MetalBackend::pso_moe_group_},
		{"moe_gather_sorted_x", &MetalBackend::pso_moe_gather_},
		{"moe_ungroup_weighted_reduce", &MetalBackend::pso_moe_ungroup_},
		{"moe_ungroup_weighted_reduce_bias", &MetalBackend::pso_moe_ungroup_bias_},
		{"moe_repeat_x_topk", &MetalBackend::pso_moe_repeat_x_},
		{"moe_scatter_sorted_weights", &MetalBackend::pso_moe_scatter_weights_},
		{"moe_set_indirect_gu_args", &MetalBackend::pso_moe_set_gu_indirect_},
		{"moe_gptoss_swiglu_decode", &MetalBackend::pso_moe_gptoss_swiglu_dec_},
		{"moe_gptoss_swiglu_grouped", &MetalBackend::pso_moe_gptoss_swiglu_grp_},
		{"moe_add_weighted_down_bias", &MetalBackend::pso_moe_add_down_bias_},
		{"scope_steer_apply_row", &MetalBackend::pso_scope_steer_},
		{"layernorm_rows_f32", &MetalBackend::pso_layernorm_},
		{"layernorm_heads_2d_f32", &MetalBackend::pso_layernorm_heads_2d_},
		{"gelu_rows_f32", &MetalBackend::pso_gelu_},
		{"geglu_mul_rows_f32", &MetalBackend::pso_geglu_},
		{"add_pos_type_embed_f32", &MetalBackend::pso_pos_type_embed_},
		{"bidir_gqa_attention_f32", &MetalBackend::pso_bidir_attn_},
		{"lora_project_a_f16", &MetalBackend::pso_lora_proj_a_},
		{"lora_project_b_add_f16", &MetalBackend::pso_lora_proj_b_},
		{"head_screen_4b", &MetalBackend::pso_head_screen_4b_},
		{"head_screen_mark_topk", &MetalBackend::pso_head_screen_mark_topk_},
		{"head_screen_refine_2b", &MetalBackend::pso_head_screen_refine_2b_},
		{"head_screen_gather_topk", &MetalBackend::pso_head_screen_gather_topk_},
		{"dflash2_capture_tap", &MetalBackend::pso_tap_capture_},
	};
	return kTable;
}

id<MTLComputePipelineState> MetalBackend::make_pso_from(id<MTLLibrary> lib, const char *fn_name,
                                                        bool quiet)
{
	if (lib == nil)
		return nil;
	std::string err;
	id<MTLComputePipelineState> pso = rt_.new_pso(lib, fn_name, quiet ? nullptr : &err);
	if (pso == nil && !quiet && !err.empty())
		CINDER_LOG_ERROR("metal", "%s", err.c_str());
	return pso;
}

id<MTLComputePipelineState> MetalBackend::make_pso(const char *fn_name)
{
	return make_pso_from(library_, fn_name, false);
}

const std::vector<MetalBackend::PsoSpec> &MetalBackend::metal4_flash_pso_table()
{
	static const std::vector<PsoSpec> kTable = {
		{"gqa_attention_paged_flash_mpp_d64", &MetalBackend::pso_gqa_paged_flash_mpp_d64_},
		{"gqa_attention_paged_flash_mpp_d128",
	         &MetalBackend::pso_gqa_paged_flash_mpp_d128_},
		{"gqa_attention_paged_flash_mpp_d256",
	         &MetalBackend::pso_gqa_paged_flash_mpp_d256_},
		{"gqa_attention_paged_flash_mpp_br64_d64",
	         &MetalBackend::pso_gqa_paged_flash_mpp_br64_d64_},
		{"gqa_attention_paged_flash_mpp_br64_d128",
	         &MetalBackend::pso_gqa_paged_flash_mpp_br64_d128_},
		{"gqa_attention_paged_flash_mpp_splitk_d64",
	         &MetalBackend::pso_gqa_paged_flash_mpp_splitk_d64_},
		{"gqa_attention_paged_flash_mpp_splitk_d128",
	         &MetalBackend::pso_gqa_paged_flash_mpp_splitk_d128_},
		{"gqa_attention_paged_flash_mpp_splitk_d256",
	         &MetalBackend::pso_gqa_paged_flash_mpp_splitk_d256_},
	};
	return kTable;
}

void MetalBackend::release_metal4_flash_pipelines()
{
	for (const auto &spec : metal4_flash_pso_table())
		release_pso(this->*(spec.slot));
	has_metal4_flash_attn_ = false;
}

bool MetalBackend::load_metal4_flash_pipelines()
{
	release_metal4_flash_pipelines();
	if (metal4_library_ == nil)
		return false;
	for (const auto &spec : metal4_flash_pso_table()) {
		id<MTLComputePipelineState> pso = make_pso_from(metal4_library_, spec.name, true);
		if (pso == nil) {
			release_metal4_flash_pipelines();
			return false;
		}
		this->*(spec.slot) = pso;
	}
	has_metal4_flash_attn_ = true;
	return true;
}

int MetalBackend::compile_pipelines()
{
	for (const auto &spec : pso_table()) {
		this->*(spec.slot) = make_pso(spec.name);
		if (this->*(spec.slot) == nil) {
			release_pipelines();
			return -EINVAL;
		}
	}

	int rc = quant_reg_.init_pipelines(device_, library_, metal4_library_);
	if (rc == 0 && metal4_library_ != nil && !load_metal4_flash_pipelines())
		rc = -EINVAL;
	if (rc != 0 && metal4_library_ != nil) {
		/* A companion library that does not match this build must not disable the backend. */
		release_metal4_flash_pipelines();
		metal4_status_ = "companion library rejected (incomplete or mismatched kernels)";
		metal4_library_ = nil;
		rc = quant_reg_.init_pipelines(device_, library_, nil);
	}
	if (rc != 0) {
		release_pipelines();
		return rc;
	}

	return 0;
}

void MetalBackend::release_pipelines()
{
	release_metal4_flash_pipelines();
	quant_reg_.release_pipelines();
	for (const auto &spec : pso_table())
		release_pso(this->*(spec.slot));
	release_mla_pipelines();
	release_glm5_pipelines();
}

const std::vector<MetalBackend::PsoSpec> &MetalBackend::mla_pso_table()
{
	static const std::vector<PsoSpec> kTable = {
		{"mla_rope_interleaved", &MetalBackend::pso_mla_rope_},
		{"mla_kv_commit", &MetalBackend::pso_mla_commit_},
		{"mla_absorb_q_proj", &MetalBackend::pso_mla_absorb_q_},
		{"mla_absorb_o_proj", &MetalBackend::pso_mla_absorb_o_},
		{"mla_decode_splitk_p1", &MetalBackend::pso_mla_decode_p1_},
		{"mla_decode_splitk_p2", &MetalBackend::pso_mla_decode_p2_},
		{"mla_decompress_kv", &MetalBackend::pso_mla_decompress_},
		{"mla_prefill_flash", &MetalBackend::pso_mla_flash_},
		{"moe_router_noaux_tc", &MetalBackend::pso_mla_router_},
		{"swiglu_limit", &MetalBackend::pso_swiglu_limit_},
		{"mla_moe_gate_up_limit", &MetalBackend::pso_mla_moe_limit_},
	};
	return kTable;
}

/* The MLA pipelines are only compiled for checkpoints that need them. */
int MetalBackend::ensure_mla_pipelines()
{
	for (const auto &spec : mla_pso_table()) {
		if (this->*(spec.slot) != nil)
			continue;
		this->*(spec.slot) = make_pso(spec.name);
		if (this->*(spec.slot) == nil) {
			release_mla_pipelines();
			return -EINVAL;
		}
	}
	return 0;
}

void MetalBackend::release_mla_pipelines()
{
	for (const auto &spec : mla_pso_table())
		release_pso(this->*(spec.slot));
}

/*
 * Lazily compiles moe_router_noaux_tc when a non-MLA model (e.g. MiniMax-M2) uses the
 * sigmoid + score-correction bias router, without compiling the rest of the MLA pipelines.
 */
int MetalBackend::ensure_noaux_router_pipeline()
{
	if (cfg_.is_moe() && cfg_.n_experts_used > 32u) {
		std::fprintf(stderr,
		             "MetalBackend: unsupported noaux_tc router (%u experts, top-%u)\n",
		             cfg_.n_experts, cfg_.n_experts_used);
		return -ENOTSUP;
	}
	if (pso_mla_router_ == nil) {
		pso_mla_router_ = make_pso("moe_router_noaux_tc");
		if (pso_mla_router_ == nil)
			return -EINVAL;
	}
	const size_t max_tg_mem = static_cast<size_t>([device_ maxThreadgroupMemoryLength]);
	const size_t groups = std::max<size_t>(1u, cfg_.n_group);
	const size_t tg_dyn =
		align16((2u * static_cast<size_t>(cfg_.n_experts) + 2u * groups) * sizeof(float));
	const size_t tg_total =
		tg_dyn + static_cast<size_t>([pso_mla_router_ staticThreadgroupMemoryLength]);
	if (tg_total > max_tg_mem || [pso_mla_router_ maxTotalThreadsPerThreadgroup] < 128u) {
		CINDER_LOG_ERROR("metal",
		                 "moe_router_noaux_tc requires %zu B threadgroup "
		                 "memory for %u experts (device max %zu B)",
		                 tg_total, cfg_.n_experts, max_tg_mem);
		return -ENOTSUP;
	}
	return 0;
}

const std::vector<MetalBackend::PsoSpec> &MetalBackend::glm5_pso_table()
{
	static const std::vector<PsoSpec> kTable = {
		{"glm5_mhc_pre", &MetalBackend::pso_glm5_mhc_pre_},
		{"glm5_mhc_post", &MetalBackend::pso_glm5_mhc_post_},
		{"kda_gate_prep", &MetalBackend::pso_kda_gate_},
		{"kda_conv_silu", &MetalBackend::pso_kda_conv_},
		{"kda_conv_silu_batched", &MetalBackend::pso_kda_conv_batched_},
		{"kda_l2norm_qk", &MetalBackend::pso_kda_l2norm_},
		{"kda_output_gate", &MetalBackend::pso_kda_out_gate_},
		{"kda_decode_step", &MetalBackend::pso_kda_step_},
		{"kda_chunk_wy_prep", &MetalBackend::pso_kda_chunk_prep_},
		{"kda_chunk_wy_state_out", &MetalBackend::pso_kda_chunk_out_},
		{"dsa_idx_prep", &MetalBackend::pso_dsa_idx_prep_},
		{"dsa_pool_blocks", &MetalBackend::pso_dsa_pool_},
		{"dsa_select_blocks", &MetalBackend::pso_dsa_select_},
		{"mla_decode_sparse_splitk_p1", &MetalBackend::pso_dsa_sparse_p1_},
	};
	return kTable;
}

/* The GLM-5.3 pipelines are only compiled for checkpoints that need them. */
int MetalBackend::ensure_glm5_pipelines()
{
	for (const auto &spec : glm5_pso_table()) {
		if (this->*(spec.slot) != nil)
			continue;
		this->*(spec.slot) = make_pso(spec.name);
		if (this->*(spec.slot) == nil) {
			release_glm5_pipelines();
			return -EINVAL;
		}
	}
	return 0;
}

void MetalBackend::release_glm5_pipelines()
{
	for (const auto &spec : glm5_pso_table())
		release_pso(this->*(spec.slot));
}

/*
 * GLM-5.3 setup for a load_model(): the compiled pipelines and the geometry limits of their register tiles. Runs after
 * prepare_mla_backend(), whose MLA pipelines, router and clamped-SwiGLU kernels the DSA layers and the MoE share.
 */
int MetalBackend::prepare_glm5_backend()
{
	const Glm5Params &g = cfg_.glm5;
	const size_t max_tg_mem = static_cast<size_t>([device_ maxThreadgroupMemoryLength]);
	if (cfg_.hc_mult > 16u || (has_any_kda_ && g.kda.head_dim > 256u) ||
	    (has_any_dsa_ && g.dsa.head_dim > 512u)) {
		CINDER_LOG_ERROR("metal",
		                 "unsupported GLM-5.3 geometry (hc_mult=%u, KDA "
		                 "head_dim=%u, indexer head_dim=%u)",
		                 cfg_.hc_mult, g.kda.head_dim, g.dsa.head_dim);
		return -ENOTSUP;
	}
	int rc = ensure_glm5_pipelines();
	if (rc != 0)
		return rc;

	/* The widest threadgroup each kernel is dispatched with; the sparse decode also stages 4 latent rows. */
	struct Need {
		id<MTLComputePipelineState> pso;
		uint32_t threads;
		const char *name;
	};
	const Need needs[] = {
		{pso_glm5_mhc_pre_, 256u, "glm5_mhc_pre"},
		{pso_kda_l2norm_, 128u, "kda_l2norm_qk"},
		{pso_kda_out_gate_, 128u, "kda_output_gate"},
		{pso_kda_step_, 128u, "kda_decode_step"},
		{pso_kda_chunk_prep_, 128u, "kda_chunk_wy_prep"},
		{pso_kda_chunk_out_, 128u, "kda_chunk_wy_state_out"},
		{pso_dsa_idx_prep_, 128u, "dsa_idx_prep"},
		{pso_dsa_pool_, 128u, "dsa_pool_blocks"},
		{pso_dsa_select_, 256u, "dsa_select_blocks"},
		{pso_dsa_sparse_p1_, 128u, "mla_decode_sparse_splitk_p1"},
	};
	for (const Need &n : needs) {
		if (static_cast<uint32_t>([n.pso maxTotalThreadsPerThreadgroup]) < n.threads) {
			CINDER_LOG_ERROR("metal",
			                 "GLM-5.3 kernel '%s' cannot run %u-thread groups "
			                 "on this device",
			                 n.name, n.threads);
			return -ENOTSUP;
		}
	}
	const size_t sparse_tg =
		align16(4u * static_cast<size_t>(cfg_.mla.kv_lora_rank) * sizeof(float)) +
		static_cast<size_t>([pso_dsa_sparse_p1_ staticThreadgroupMemoryLength]);
	if (sparse_tg > max_tg_mem) {
		CINDER_LOG_ERROR("metal",
		                 "the sparse MLA decode needs %zu B threadgroup memory "
		                 "(device offers %zu B): kv_lora_rank=%u",
		                 sparse_tg, max_tg_mem, cfg_.mla.kv_lora_rank);
		return -ENOTSUP;
	}
	return 0;
}

/*
 * MLA setup for a load_model(): geometry limits of the kernels' register tiles, the lazily
 * compiled pipelines, whether the FlashAttention prefill tiles fit this device, and the
 * RoPE inverse-frequency table (YaRN included).
 */
int MetalBackend::prepare_mla_backend()
{
	const MlaParams &mp = cfg_.mla;
	const uint32_t rope = mp.rope_dim();
	const uint32_t dq = mp.qk_head_dim();
	const uint32_t dv = mp.v_head_dim;
	const size_t max_tg_mem = static_cast<size_t>([device_ maxThreadgroupMemoryLength]);

	/* 16 latent values and 4 rope values per lane bound the decode kernels' registers. */
	if (cfg_.n_heads == 0u || mp.kv_lora_rank == 0u || mp.kv_lora_rank > 512u || rope > 128u ||
	    (rope & 1u) != 0u || mp.qk_nope_head_dim == 0u || dv == 0u) {
		CINDER_LOG_ERROR("metal",
		                 "unsupported MLA geometry (kv_lora_rank=%u, qk_nope=%u, "
		                 "rope=%u, v_head=%u)",
		                 mp.kv_lora_rank, mp.qk_nope_head_dim, rope, dv);
		return -ENOTSUP;
	}
	if (cfg_.is_moe() && cfg_.n_experts_used > 32u) {
		CINDER_LOG_ERROR("metal", "unsupported MLA router (%u experts, top-%u)",
		                 cfg_.n_experts, cfg_.n_experts_used);
		return -ENOTSUP;
	}

	int rc = ensure_mla_pipelines();
	if (rc != 0)
		return rc;

	/*
	 * Kernels that stage rows in threadgroup memory: the dynamic length the encoders request plus
	 * the pipeline's own static allocation must fit what the device grants a threadgroup.
	 */
	auto tg_fits = [&](id<MTLComputePipelineState> pso, size_t dynamic_bytes) -> bool {
		return align16(dynamic_bytes) +
		               static_cast<size_t>([pso staticThreadgroupMemoryLength]) <=
		       max_tg_mem;
	};
	const size_t kvl_bytes = static_cast<size_t>(mp.kv_lora_rank) * sizeof(float);
	bool tg_ok = tg_fits(pso_mla_absorb_q_,
	                     static_cast<size_t>(mp.qk_nope_head_dim) * sizeof(float)) &&
	             tg_fits(pso_mla_decode_p1_, 4u * kvl_bytes) &&
	             tg_fits(pso_mla_absorb_o_, kvl_bytes);
	if (cfg_.is_moe()) {
		const size_t groups = std::max<size_t>(1u, cfg_.n_group);
		tg_ok = tg_ok && tg_fits(pso_mla_router_,
		                         (2u * static_cast<size_t>(cfg_.n_experts) + 2u * groups) *
		                                 sizeof(float));
	}
	if (!tg_ok) {
		CINDER_LOG_ERROR("metal",
		                 "MLA kernels need more threadgroup memory than the device "
		                 "offers (%zu B): "
		                 "qk_nope=%u, kv_lora_rank=%u, %u experts",
		                 max_tg_mem, mp.qk_nope_head_dim, mp.kv_lora_rank, cfg_.n_experts);
		return -ENOTSUP;
	}
	for (const auto &spec : mla_pso_table()) {
		const bool flash_tile = (this->*(spec.slot) == pso_mla_flash_) ||
		                        (this->*(spec.slot) == pso_mla_decompress_);
		if (!flash_tile && [this->*(spec.slot) maxTotalThreadsPerThreadgroup] < 128u) {
			CINDER_LOG_ERROR("metal",
			                 "MLA kernel '%s' cannot run 128-thread groups on "
			                 "this device",
			                 spec.name);
			return -ENOTSUP;
		}
	}
	mla_flash_ok_ = dq <= 256u && dv <= 256u &&
	                mla_flash_tg_bytes(dq, dv) +
	                                static_cast<size_t>(
						[pso_mla_flash_ staticThreadgroupMemoryLength]) <=
	                        max_tg_mem &&
	                [pso_mla_flash_ maxTotalThreadsPerThreadgroup] >= 128u &&
	                [pso_mla_decompress_ maxTotalThreadsPerThreadgroup] >= 128u;

	release_buf(mla_inv_freq_buf_);
	if (rope >= 2u) {
		std::vector<float> inv;
		mla_rope_inv_freq(mp, cfg_.rope_theta, inv);
		mla_inv_freq_buf_ = upload_raw_buf(inv.data(), inv.size() * sizeof(float));
		if (mla_inv_freq_buf_ == nil)
			return -ENOMEM;
	}
	return 0;
}

} /* namespace cinder::metal_internal */
