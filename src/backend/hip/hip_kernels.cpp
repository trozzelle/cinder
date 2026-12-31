/*
 * Cinder: backend/hip/hip_kernels.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "base/log.h"
#include "core/model_config.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include "backend/hip/hip_runtime.h"
#include "backend/hip/sidecar_hip.h"
#include "core/engine_options.h"

namespace cinder::hip_internal
{

/* Bidirectional encoder / embedding-stage kernels (encoder_ops.hip), required like every other core kernel. */
int HipBackend::resolve_encoder_kernels()
{
	static const KernelSpec kEncSpecs[] = {
		{"layernorm_rows_f32", &HipBackend::fn_enc_layernorm_},
		{"layernorm_heads_2d_f32", &HipBackend::fn_enc_layernorm_heads_2d_},
		{"gelu_rows_f32", &HipBackend::fn_enc_gelu_},
		{"geglu_mul_rows_f32", &HipBackend::fn_enc_geglu_},
		{"add_pos_type_embed_f32", &HipBackend::fn_enc_pos_type_},
		{"bidir_gqa_attention_f32", &HipBackend::fn_enc_attn_},
	};
	for (const auto &spec : kEncSpecs) {
		const int rc = get_kernel(spec.name, this->*(spec.slot));
		if (rc != 0)
			return rc;
	}
	return 0;
}
/* Mamba-2 / ShortConv hybrid kernels (mamba2_ops.hip), required like every other core kernel. */
int HipBackend::resolve_hybrid_kernels()
{
	static const KernelSpec kHybridSpecs[] = {
		{"mamba2_conv1d_silu_f32", &HipBackend::fn_m2_conv_},
		{"mamba2_decode_ssm_f32", &HipBackend::fn_m2_ssm_f32_},
		{"mamba2_decode_ssm_bf16", &HipBackend::fn_m2_ssm_bf16_},
		{"mamba2_prefill_ssd_chunk_f32", &HipBackend::fn_m2_ssd_f32_},
		{"mamba2_prefill_ssd_chunk_bf16", &HipBackend::fn_m2_ssd_bf16_},
		{"mamba2_gated_rmsnorm_f32", &HipBackend::fn_m2_gated_norm_},
		{"shortconv_fused_f32", &HipBackend::fn_sc_fused_},
		{"relu2_f32", &HipBackend::fn_relu2_},
		{"residual_add_scaled_f32", &HipBackend::fn_add_scaled_},
	};
	for (const auto &spec : kHybridSpecs) {
		const int rc = get_kernel(spec.name, this->*(spec.slot));
		if (rc != 0)
			return rc;
	}
	return 0;
}
/*
 * The DFlash2 drafter kernels are optional: an HSACO without them only loses the DFlash2
 * drafter; dflash2_capture_tap is resolved independently so EAGLE-3 target tap capture
 * keeps working when only DFlash2-only symbols are absent.
 */
void HipBackend::resolve_dflash2_kernels()
{
	if (sidecar_host_)
		(void)sidecar_hip_host()->resolve_dflash2_kernels();
}
bool HipBackend::is_cuda_symbol_missing(hipError_t hrc, hipFunction_t fn)
{
	if (hrc == kHipSuccess && !fn)
		return true;
	return hrc == -ENOENT || hrc == -EINVAL || hrc == -ENOTSUP || hrc == -EOPNOTSUPP ||
	       hrc == 1 || hrc == 500;
}
int HipBackend::get_kernel(const char *name, hipFunction_t &out, bool optional)
{
	if (!rt_.ready() || !rt_.module() || !hip_ || !hip_->hipModuleGetFunction) {
		out = nullptr;
		return -ENODEV;
	}
	hipError_t hrc = hip_->hipModuleGetFunction(&out, rt_.module(), name);
	if (hrc != kHipSuccess || !out) {
		out = nullptr;
		if (optional && spec_.kind == BackendKind::Cuda && is_cuda_symbol_missing(hrc, out))
			return -ENOTSUP;
		CINDER_LOG_ERROR(log_component(), "get_function('%s') failed: %s", name,
		                 rt_.format_error(hrc).c_str());
		if (hrc < 0 && hrc != -ENOTSUP)
			return hrc;
		return -EINVAL;
	}
	return 0;
}
int HipBackend::get_kernel_thunk(void *ctx, const char *name, hipFunction_t &out)
{
	return static_cast<HipBackend *>(ctx)->get_kernel(name, out, false);
}
int HipBackend::get_optional_kernel_thunk(void *ctx, const char *name, hipFunction_t &out)
{
	return static_cast<HipBackend *>(ctx)->get_kernel(name, out, true);
}
int HipBackend::launch_kernel_thunk(void *ctx, hipFunction_t fn, unsigned int gx, unsigned int gy,
                                    unsigned int gz, unsigned int bx, unsigned int by,
                                    unsigned int bz, unsigned int shared_bytes, void **params)
{
	return static_cast<const HipBackend *>(ctx)->launch_kernel(fn, gx, gy, gz, bx, by, bz,
	                                                           shared_bytes, params);
}
HipQuantLaunchCtx HipBackend::quant_launch_ctx() const
{
	HipQuantLaunchCtx lc{};
	lc.ctx = const_cast<HipBackend *>(this);
	lc.dummy_buf = dummy_buf_;
	lc.matmul_path = matmul_path_;
	lc.fast_prefill_min_tokens = fast_prefill_min_tokens_;
	lc.launch_kernel = &HipBackend::launch_kernel_thunk;
	return lc;
}
int HipBackend::alloc_upload_thunk(void *ctx, const void *src, size_t nbytes, void *&out_dev)
{
	return static_cast<HipBackend *>(ctx)->upload_raw_dev_rc(src, nbytes, out_dev);
}
int HipBackend::alloc_dev_thunk(void *ctx, size_t nbytes, void *&out_dev)
{
	out_dev = static_cast<HipBackend *>(ctx)->alloc_dev(nbytes);
	return out_dev ? 0 : -ENOMEM;
}
void HipBackend::free_dev_thunk(void *ctx, void *dev_ptr)
{
	static_cast<HipBackend *>(ctx)->free_dev(dev_ptr);
}
int HipBackend::resolve_kernels()
{
	const int rms_rc = get_kernel("rmsnorm", fn_rmsnorm_);
	if (rms_rc != 0)
		return rms_rc;
	if (extra_ops_ && quant_registry_.register_ops(*extra_ops_, extra_state_) != 0)
		return -EINVAL;
	HipQuantDeviceOps dev_ops{};
	dev_ops.ctx = this;
	dev_ops.alloc_upload = &HipBackend::alloc_upload_thunk;
	dev_ops.free_dev = &HipBackend::free_dev_thunk;
	dev_ops.alloc_dev = &HipBackend::alloc_dev_thunk;
	dev_ops.get_optional_fn = &HipBackend::get_optional_kernel_thunk;
	const int qrc =
		quant_registry_.load_functions(this, &HipBackend::get_kernel_thunk, &dev_ops);
	if (qrc != 0)
		return qrc;
	static const KernelSpec kSpecs[] = {
		{"rmsnorm_unit_scale", &HipBackend::fn_rmsnorm_unit_scale_},
		{"gelu_tanh_mul", &HipBackend::fn_gelu_tanh_mul_},
		{"split_q_gate", &HipBackend::fn_split_q_},
		{"split_qkv_rows", &HipBackend::fn_split_qkv_},
		{"split_pair_rows", &HipBackend::fn_split_pair_},
		{"rope_apply", &HipBackend::fn_rope_},
		{"rope_apply_batched", &HipBackend::fn_rope_batched_},
		{"q_temp_scale", &HipBackend::fn_q_temp_scale_},
		{"kv_cache_write", &HipBackend::fn_kv_write_},
		{"kv_cache_write_paged", &HipBackend::fn_kv_write_paged_},
		{"gqa_attention", &HipBackend::fn_gqa_attn_},
		{"gqa_attention_paged", &HipBackend::fn_gqa_paged_},
		{"gqa_attention_paged_splitk", &HipBackend::fn_gqa_paged_splitk_},
		{"gqa_attention_paged_splitk_gqa", &HipBackend::fn_gqa_paged_splitk_gqa_},
		{"gqa_splitk_reduce", &HipBackend::fn_gqa_splitk_reduce_},
		{"swiglu_mul", &HipBackend::fn_swiglu_},
		{"gpt_oss_swiglu", &HipBackend::fn_gpt_oss_swiglu_},
		{"gpt_oss_swiglu_fused", &HipBackend::fn_gpt_oss_swiglu_fused_},
		{"geglu_mul", &HipBackend::fn_geglu_},
		{"vec_scale", &HipBackend::fn_vec_scale_},
		{"logit_softcap", &HipBackend::fn_logit_softcap_},
		{"add_residual", &HipBackend::fn_add_res_},
		{"zero_f32", &HipBackend::fn_zero_f32_},
		{"concat_2d", &HipBackend::fn_concat_2d_},
		{"deltanet_conv1d_silu", &HipBackend::fn_conv1d_},
		{"deltanet_conv1d_silu_batched", &HipBackend::fn_conv1d_batched_},
		{"deltanet_recurrence_norm", &HipBackend::fn_deltanet_},
		{"deltanet_recurrence_norm_batched", &HipBackend::fn_deltanet_batched_},
		{"pack_fp32_to_fp16", &HipBackend::fn_pack_f16_},
		{"unpack_fp16_to_fp32", &HipBackend::fn_unpack_f16_},
		{"add_fp16_to_fp32", &HipBackend::fn_add_f16_},
		{"moe_router_topk", &HipBackend::fn_moe_router_},
		{"shared_expert_gate_add", &HipBackend::fn_shexp_gate_add_},
		{"mhc_broadcast_embed", &HipBackend::fn_mhc_broadcast_},
		{"mhc_rmsnorm", &HipBackend::fn_mhc_rmsnorm_},
		{"mhc_split_scale_silu", &HipBackend::fn_mhc_scale_silu_},
		{"mhc_mix_gated", &HipBackend::fn_mhc_mix_gated_},
		{"mhc_post_combine", &HipBackend::fn_mhc_post_combine_},
		{"mhc_mean_collapse", &HipBackend::fn_mhc_mean_collapse_},
		{"qsa_write_raw_k", &HipBackend::fn_qsa_write_raw_},
		{"qsa_pool_keys", &HipBackend::fn_qsa_pool_},
		{"qsa_select_blocks", &HipBackend::fn_qsa_select_},
		{"gqa_attention_sparse", &HipBackend::fn_gqa_attn_sparse_},
		{"gqa_attention_sparse_splitk", &HipBackend::fn_gqa_attn_sparse_splitk_},
		{"ple_gate_value", &HipBackend::fn_ple_gate_value_},
		{"ple_dilated_conv1d_silu", &HipBackend::fn_ple_conv1d_},
		{"ple_add_residual", &HipBackend::fn_ple_add_res_},
		{"moe_group_tokens", &HipBackend::fn_moe_group_},
		{"moe_gather_sorted_x", &HipBackend::fn_moe_gather_},
		{"moe_ungroup_weighted_reduce", &HipBackend::fn_moe_ungroup_},
		{"moe_scatter_sorted_weights", &HipBackend::fn_moe_scatter_weights_},
		{"moe_scale_x_slots", &HipBackend::fn_moe_scale_x_slots_},
		{"moe_sum_slots", &HipBackend::fn_moe_sum_slots_},
		{"moe_scale_rows", &HipBackend::fn_moe_scale_rows_},
		{"moe_combine_i32_to_f32", &HipBackend::fn_moe_combine_i32_},
		{"moe_reset_ovf_count", &HipBackend::fn_moe_reset_ovf_},
		{"gqa_attention_paged_flash_d64", &HipBackend::fn_gqa_paged_flash_d64_},
		{"gqa_attention_paged_flash_d128", &HipBackend::fn_gqa_paged_flash_d128_},
		{"gqa_attention_paged_flash_d256", &HipBackend::fn_gqa_paged_flash_d256_},
		{"deltanet_chunk_wy_prep", &HipBackend::fn_deltanet_chunk_wy_prep_},
		{"deltanet_chunk_state_out_k64", &HipBackend::fn_deltanet_chunk_state_k64_},
		{"deltanet_chunk_state_out_k128", &HipBackend::fn_deltanet_chunk_state_k128_},
		{"deltanet_rms_norm_gate", &HipBackend::fn_deltanet_rms_norm_gate_},
		{"mla_rope_interleaved", &HipBackend::fn_mla_rope_},
		{"mla_kv_commit", &HipBackend::fn_mla_kv_commit_},
		{"mla_gather_latent", &HipBackend::fn_mla_gather_},
		{"mla_absorb_q_proj", &HipBackend::fn_mla_absorb_q_},
		{"mla_absorb_o_proj", &HipBackend::fn_mla_absorb_o_},
		{"mla_decode_splitk_p1", &HipBackend::fn_mla_p1_},
		{"mla_decode_splitk_p2", &HipBackend::fn_mla_p2_},
		{"mla_prefill_flash", &HipBackend::fn_mla_flash_},
		{"moe_router_noaux_tc", &HipBackend::fn_moe_router_noaux_},
		{"mla_swiglu_limit", &HipBackend::fn_mla_swiglu_limit_},
		{"glm5_hc_mix_dot", &HipBackend::fn_glm5_hc_mix_dot_},
		{"glm5_hc_pre", &HipBackend::fn_glm5_hc_pre_},
		{"glm5_hc_post", &HipBackend::fn_glm5_hc_post_},
		{"kda_decay_gate", &HipBackend::fn_kda_decay_gate_},
		{"kda_conv_silu", &HipBackend::fn_kda_conv_silu_},
		{"kda_decode_step", &HipBackend::fn_kda_decode_step_},
		{"kda_chunk_wy_prep", &HipBackend::fn_kda_wy_prep_},
		{"kda_chunk_wy_state", &HipBackend::fn_kda_wy_state_},
		{"kda_o_norm_gate", &HipBackend::fn_kda_o_norm_gate_},
		{"dsa_k_norm_rope_commit", &HipBackend::fn_dsa_k_commit_},
		{"dsa_kpool_compress", &HipBackend::fn_dsa_kpool_},
		{"dsa_index_score", &HipBackend::fn_dsa_score_},
		{"dsa_topk_select", &HipBackend::fn_dsa_topk_},
		{"mla_decode_sparse_splitk_p1", &HipBackend::fn_mla_sparse_p1_},
		{"mla_decode_sparse_splitk_p2", &HipBackend::fn_mla_sparse_p2_},
		{"glm5_moe_gather_rows", &HipBackend::fn_glm5_moe_gather_},
		{"glm5_moe_scatter_add", &HipBackend::fn_glm5_moe_scatter_},
		{"glm5_swiglu_limit_fused", &HipBackend::fn_glm5_swiglu_fused_},
		{"scope_steer_apply_row", &HipBackend::fn_scope_steer_},
		{"add_residual_rmsnorm", &HipBackend::fn_add_res_rmsnorm_},
		{"shared_expert_gate_add_residual", &HipBackend::fn_shexp_gate_add_res_},
		{"shared_expert_gate_add_residual_rmsnorm",
	         &HipBackend::fn_shexp_gate_add_res_rmsnorm_},
		{"head_screen_4b", &HipBackend::fn_head_screen_4b_},
		{"head_screen_mark_topk", &HipBackend::fn_head_screen_mark_topk_},
		{"head_screen_refine_2b", &HipBackend::fn_head_screen_refine_2b_},
		{"head_screen_gather_topk", &HipBackend::fn_head_screen_gather_topk_},
		{"head_screen_draft_2b", &HipBackend::fn_head_screen_draft_2b_},
	};
	for (const auto &spec : kSpecs) {
		const int krc = get_kernel(spec.name, this->*(spec.slot));
		if (krc != 0)
			return krc;
	}
	return 0;
}
/*
 * The indirect decode kernels HIP Graph capture needs. They are optional: an HSACO built without
 * them runs decode eagerly, so a missing one is not an error.
 */
bool HipBackend::resolve_graph_kernels()
{
	static const KernelSpec kGraphSpecs[] = {
		{"rope_apply_ind", &HipBackend::fn_rope_ind_},
		{"q_temp_scale_ind", &HipBackend::fn_q_temp_scale_ind_},
		{"kv_cache_write_paged_ind", &HipBackend::fn_kv_write_paged_ind_},
		{"gqa_attention_paged_ind", &HipBackend::fn_gqa_paged_ind_},
		{"gqa_attention_paged_splitk_ind", &HipBackend::fn_gqa_paged_splitk_ind_},
		{"gqa_attention_paged_splitk_gqa_ind", &HipBackend::fn_gqa_paged_splitk_gqa_ind_},
	};
	for (const auto &spec : kGraphSpecs) {
		hipFunction_t &fn = this->*(spec.slot);
		if (rt_.get_function(spec.name, &fn) != 0 || !fn) {
			CINDER_LOG_WARN(log_component(),
			                "code object has no '%s'; %s decode capture disabled",
			                spec.name, spec_.graph_label);
			for (const auto &cleared : kGraphSpecs)
				this->*(cleared.slot) = nullptr;
			qsa_graph_ready_ = false;
			return false;
		}
	}
	static const KernelSpec kQsaGraphSpecs[] = {
		{"qsa_write_raw_k_ind", &HipBackend::fn_qsa_write_raw_ind_},
		{"qsa_pool_keys_ind", &HipBackend::fn_qsa_pool_ind_},
		{"qsa_select_blocks_ind", &HipBackend::fn_qsa_select_ind_},
		{"gqa_attention_sparse_ind", &HipBackend::fn_gqa_attn_sparse_ind_},
		{"gqa_attention_sparse_splitk_ind", &HipBackend::fn_gqa_attn_sparse_splitk_ind_},
	};
	qsa_graph_ready_ = true;
	for (const auto &spec : kQsaGraphSpecs) {
		hipFunction_t &fn = this->*(spec.slot);
		if (rt_.get_function(spec.name, &fn) != 0 || !fn) {
			CINDER_LOG_WARN(log_component(),
			                "QSA graph kernel '%s' unavailable; disabling QSA "
			                "HIP Graph decode",
			                spec.name);
			for (const auto &cleared : kQsaGraphSpecs)
				this->*(cleared.slot) = nullptr;
			qsa_graph_ready_ = false;
			break;
		}
	}
	return true;
}
/* The multimodal kernels are resolved on first use, so text-only runs never touch them. */
int HipBackend::resolve_multimodal_kernels()
{
	static const KernelSpec kMmSpecs[] = {
		{"rope_apply_mrope", &HipBackend::fn_rope_mrope_},
		{"inject_hidden_rows", &HipBackend::fn_inject_rows_},
		{"add_hidden_rows", &HipBackend::fn_add_rows_},
	};
	for (const auto &spec : kMmSpecs) {
		hipFunction_t &fn = this->*(spec.slot);
		if (fn)
			continue;
		const int rc = get_kernel(spec.name, fn);
		if (rc != 0)
			return rc;
	}
	return 0;
}
/* Gemma 3n kernels (gemma3n_ops.hip): required only by a model that runs AltUp, Laurel or Gaussian Top-K. */
int HipBackend::resolve_gemma3n_kernels(const ModelConfig &cfg, uint32_t layer_start,
                                        uint32_t layer_end)
{
	bool needed = cfg.has_altup() || cfg.has_laurel();
	for (uint32_t l = layer_start; !needed && l < layer_end && l < cfg.n_layers; l++)
		needed = cfg.layer_has_activation_sparsity(l);
	if (!needed)
		return 0;
	static const KernelSpec kGemma3nSpecs[] = {
		{"altup_extract_stream_f32", &HipBackend::fn_g3n_extract_},
		{"altup_mag_norm_store_f32", &HipBackend::fn_g3n_mag_norm_},
		{"altup_predict_mix_f32", &HipBackend::fn_g3n_predict_},
		{"altup_correct_mix_f32", &HipBackend::fn_g3n_correct_},
		{"altup_ple_add_inactive_f32", &HipBackend::fn_g3n_ple_add_},
		{"laurel_combine_f32", &HipBackend::fn_g3n_laurel_},
		{"gaussian_topk_geglu_tanh_f32", &HipBackend::fn_g3n_topk_geglu_},
	};
	for (const auto &spec : kGemma3nSpecs) {
		const int rc = get_kernel(spec.name, this->*(spec.slot));
		if (rc != 0)
			return rc;
	}
	return 0;
}

} /* namespace cinder::hip_internal */
