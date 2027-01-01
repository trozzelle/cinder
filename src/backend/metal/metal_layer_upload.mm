/*
 * Cinder: backend/metal/metal_layer_upload.mm
 */

#include "backend/metal/internal/metal_backend_impl.h"
#include "core/model_config.h"
#include "formats/model_weight_manifest.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cinder::metal_internal
{

int MetalBackend::upload_layer(const LayerWeightManifest &m, MetalLayerWeights &lw, bool is_mtp)
{
	lw.kind = m.kind;
	if (m.experts_only) {
		/* non-MoE layers (leading or interleaved) hold no experts for a worker to serve */
		return m.moe.present ? upload_moe_weights(m.moe, lw, m.layer_index, is_mtp) : 0;
	}
	lw.use_rope = is_mtp ? true : cfg_.layer_uses_rope(m.layer_index);
	lw.use_weightless_qk_norm =
		is_mtp ? false : cfg_.layer_uses_weightless_qk_norm(m.layer_index);
	lw.use_attn_temp = is_mtp ? false : cfg_.layer_uses_attn_temp(m.layer_index);
	lw.n_kv_heads = is_mtp ? cfg_.n_kv_heads : cfg_.n_kv_heads_for_layer(m.layer_index);
	lw.head_dim = is_mtp ? cfg_.head_dim : cfg_.head_dim_for_layer(m.layer_index);
	lw.kv_source_layer = is_mtp ? -1 : cfg_.kv_source_layer(m.layer_index);
	lw.k_eq_v = is_mtp ? false : cfg_.layer_k_eq_v(m.layer_index);
	lw.has_v_norm_weightless = is_mtp ? false : cfg_.has_v_norm_weightless;

	int rc = 0;
	if (m.hc_attn.valid) {
		if ((rc = upload_mhc_block(m.hc_attn, lw.hc_attn)) != 0)
			return rc;
	} else {
		if (m.attn_norm &&
		    (rc = upload_f32_tensor(m.attn_norm, cfg_.d_model, lw.attn_norm_w)) != 0)
			return rc;
	}
	if (m.hc_ffn.valid) {
		if ((rc = upload_mhc_block(m.hc_ffn, lw.hc_ffn)) != 0)
			return rc;
	} else {
		if (m.ffn_norm &&
		    (rc = upload_f32_tensor(m.ffn_norm, cfg_.d_model, lw.ffn_norm_w)) != 0)
			return rc;
	}
	if ((rc = upload_encoder_norms(m, lw)) != 0)
		return rc;
	if (m.glm5_hc_attn.valid) {
		if ((rc = upload_glm5_hc(m.glm5_hc_attn, lw.glm5_hc_attn)) != 0 ||
		    (rc = upload_glm5_hc(m.glm5_hc_ffn, lw.glm5_hc_ffn)) != 0)
			return rc;
	}

	if (m.ple.present) {
		if ((rc = upload_matrix_weight(*m.ple.key, lw.ple_key)) != 0 ||
		    (rc = upload_matrix_weight(*m.ple.value, lw.ple_value)) != 0)
			return rc;
		lw.ple_key_streams = m.ple.key_streams;
		lw.ple_conv_streams = m.ple.conv_streams;
		lw.ple_k_norm_per_stream = m.ple.key_norm_per_stream;
		lw.ple_h_norm_per_stream = m.ple.hidden_norm_per_stream;
		lw.ple_c_norm_per_stream = m.ple.conv_norm_per_stream;
		lw.ple_layer_idx = m.ple.ple_layer_idx;
		if (m.ple.key_norm &&
		    (rc = upload_f32_tensor(m.ple.key_norm,
		                            static_cast<size_t>(m.ple.key_norm->nelements()),
		                            lw.ple_key_norm_w)) != 0)
			return rc;
		if (m.ple.hidden_norm &&
		    (rc = upload_f32_tensor(m.ple.hidden_norm,
		                            static_cast<size_t>(m.ple.hidden_norm->nelements()),
		                            lw.ple_hidden_norm_w)) != 0)
			return rc;
		if (m.ple.conv_norm &&
		    (rc = upload_f32_tensor(m.ple.conv_norm,
		                            static_cast<size_t>(m.ple.conv_norm->nelements()),
		                            lw.ple_conv_norm_w)) != 0)
			return rc;
		if (m.ple.conv1d &&
		    (rc = upload_conv1d_transposed(m.ple.conv1d, m.ple.conv_streams * cfg_.d_model,
		                                   cfg_.ple_conv_kernel, lw.ple_conv1d_w)) != 0)
			return rc;
		lw.has_ple = true;
	}

	if (m.kda_attn.present) {
		if ((rc = upload_kda_attention(m.kda_attn, lw)) != 0)
			return rc;
	} else if (m.mla_attn.present) {
		if ((rc = upload_mla_attention(m.mla_attn, lw)) != 0)
			return rc;
		if (m.dsa_indexer.present && (rc = upload_dsa_indexer(m.dsa_indexer, lw)) != 0)
			return rc;
	} else if (m.kind == LayerKind::FullAttention) {
		const bool owns_kv = (lw.kv_source_layer < 0);
		lw.has_output_gate = m.full_attn.has_output_gate;
		if (m.full_attn.qkv) {
			bool upload_fused = !cfg_.is_bidirectional();
			if (cfg_.is_bidirectional()) {
				SlicePlanStatus split_status = SlicePlanStatus::HardError;
				rc = upload_fused_qkv(m.full_attn, lw, &split_status);
				if (rc == 0) {
					lw.split_fused_qkv = true;
				} else if (rc == -ENOTSUP &&
				           split_status == SlicePlanStatus::Unsliceable) {
					upload_fused = true;
				} else {
					return rc;
				}
			}
			if (upload_fused) {
				if ((rc = upload_matrix_weight(*m.full_attn.qkv,
				                               lw.attn_qkv_full)) != 0)
					return rc;
				const uint64_t q_out = (lw.has_output_gate ? 2u : 1u) *
				                       static_cast<uint64_t>(cfg_.n_heads) *
				                       lw.head_dim;
				const uint64_t kv_out =
					static_cast<uint64_t>(lw.n_kv_heads) * lw.head_dim;
				if (m.full_attn.qkv_bias &&
				    (rc = upload_f32_tensor(
					     m.full_attn.qkv_bias,
					     static_cast<size_t>(q_out + 2u * kv_out),
					     lw.attn_qkv_bias)) != 0)
					return rc;
				lw.has_fused_qkv = true;
				lw.split_fused_qkv = false;
				any_fused_qkv_ = true;
			}
		} else {
			if ((rc = upload_matrix_weight(*m.full_attn.q, lw.attn_q)) != 0)
				return rc;
			if (owns_kv) {
				if ((rc = upload_matrix_weight(*m.full_attn.k, lw.attn_k)) != 0)
					return rc;
				if (!lw.k_eq_v &&
				    (rc = upload_matrix_weight(*m.full_attn.v, lw.attn_v)) != 0)
					return rc;
			}
		}
		if ((rc = upload_matrix_weight(*m.full_attn.output, lw.attn_output)) != 0)
			return rc;
		if (m.full_attn.q_bias &&
		    (rc = upload_f32_tensor(m.full_attn.q_bias,
		                            static_cast<size_t>(m.full_attn.q_bias->nelements()),
		                            lw.attn_q_bias)) != 0)
			return rc;
		if (owns_kv && m.full_attn.k_bias &&
		    (rc = upload_f32_tensor(m.full_attn.k_bias,
		                            static_cast<size_t>(m.full_attn.k_bias->nelements()),
		                            lw.attn_k_bias)) != 0)
			return rc;
		if (owns_kv && !lw.k_eq_v && m.full_attn.v_bias &&
		    (rc = upload_f32_tensor(m.full_attn.v_bias,
		                            static_cast<size_t>(m.full_attn.v_bias->nelements()),
		                            lw.attn_v_bias)) != 0)
			return rc;
		if (m.full_attn.output_bias &&
		    (rc = upload_f32_tensor(m.full_attn.output_bias, cfg_.d_model,
		                            lw.attn_output_bias)) != 0)
			return rc;
		const size_t q_norm_elems =
			(cfg_.qk_norm_full_dim || cfg_.qk_norm_per_head_layernorm)
				? static_cast<size_t>(cfg_.n_heads) * lw.head_dim
				: static_cast<size_t>(lw.head_dim);
		const size_t k_norm_elems =
			(cfg_.qk_norm_full_dim || cfg_.qk_norm_per_head_layernorm)
				? static_cast<size_t>(lw.n_kv_heads) * lw.head_dim
				: static_cast<size_t>(lw.head_dim);
		if (m.full_attn.q_norm && (rc = upload_f32_tensor(m.full_attn.q_norm, q_norm_elems,
		                                                  lw.attn_q_norm_w)) != 0)
			return rc;
		if (owns_kv && m.full_attn.k_norm &&
		    (rc = upload_f32_tensor(m.full_attn.k_norm, k_norm_elems, lw.attn_k_norm_w)) !=
		            0)
			return rc;
		if (m.full_attn.sinks &&
		    (rc = upload_f32_tensor(m.full_attn.sinks, cfg_.n_heads, lw.attn_sinks)) != 0)
			return rc;
		if (m.full_attn.qsa.present) {
			if (m.full_attn.qsa.fused_qk) {
				const uint64_t idx_q_out =
					static_cast<uint64_t>(cfg_.indexer_n_heads) *
					cfg_.indexer_head_dim;
				if (idx_q_out > std::numeric_limits<uint32_t>::max())
					return -EINVAL;
				if ((rc = upload_matrix_split_or_fused(
					     *m.full_attn.qsa.idx_qk,
					     static_cast<uint32_t>(idx_q_out),
					     cfg_.indexer_head_dim, lw.idx_q, lw.idx_k, lw.idx_qk,
					     lw.has_fused_idx_qk)) != 0)
					return rc;
			} else {
				if ((rc = upload_matrix_weight(*m.full_attn.qsa.idx_q, lw.idx_q)) !=
				            0 ||
				    (rc = upload_matrix_weight(*m.full_attn.qsa.idx_k, lw.idx_k)) !=
				            0)
					return rc;
			}
			if (m.full_attn.qsa.idx_q_norm &&
			    (rc = upload_f32_tensor(m.full_attn.qsa.idx_q_norm,
			                            cfg_.indexer_head_dim, lw.idx_q_norm_w)) != 0)
				return rc;
			if (m.full_attn.qsa.idx_k_norm &&
			    (rc = upload_f32_tensor(m.full_attn.qsa.idx_k_norm,
			                            cfg_.indexer_head_dim, lw.idx_k_norm_w)) != 0)
				return rc;
			lw.has_qsa = true;
			lw.qsa_kpool = m.full_attn.qsa.kpool;
		}
	} else if (m.mamba2.present) {
		if ((rc = upload_mamba2_layer(m.mamba2, lw)) != 0)
			return rc;
	} else if (m.shortconv.present) {
		if ((rc = upload_shortconv_layer(m.shortconv, lw)) != 0)
			return rc;
	} else if (layer_kind_is_ffn_only(m.kind)) {
		/* Nemotron-H MlpOnly / MoeOnly: norm -> FFN only, no mixer weights. */
	} else {
		if (m.linear_attn.fused_qkvz) {
			if ((rc = upload_matrix_split_or_fused(
				     *m.linear_attn.qkvz, cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim,
				     lw.attn_qkv, lw.attn_gate, lw.attn_qkvz, lw.has_fused_qkvz)) !=
			    0)
				return rc;
		} else {
			if ((rc = upload_matrix_weight(*m.linear_attn.qkv, lw.attn_qkv)) != 0 ||
			    (rc = upload_matrix_weight(*m.linear_attn.gate, lw.attn_gate)) != 0)
				return rc;
		}
		if (m.linear_attn.fused_ba) {
			if ((rc = upload_matrix_split_or_fused(
				     *m.linear_attn.ba, cfg_.ssm_val_heads, cfg_.ssm_val_heads,
				     lw.ssm_beta, lw.ssm_alpha, lw.ssm_ba, lw.has_fused_ba)) != 0)
				return rc;
		} else {
			if ((rc = upload_matrix_weight(*m.linear_attn.alpha, lw.ssm_alpha)) != 0 ||
			    (rc = upload_matrix_weight(*m.linear_attn.beta, lw.ssm_beta)) != 0)
				return rc;
		}
		if ((rc = upload_matrix_weight(*m.linear_attn.out, lw.ssm_out)) != 0 ||
		    (rc = upload_f32_tensor(m.linear_attn.dt_bias, cfg_.ssm_val_heads,
		                            lw.ssm_dt_bias)) != 0 ||
		    (rc = upload_f32_tensor(m.linear_attn.ssm_a, cfg_.ssm_val_heads, lw.ssm_a)) !=
		            0 ||
		    (rc = upload_f32_tensor(m.linear_attn.norm, cfg_.ssm_val_dim, lw.ssm_norm_w)) !=
		            0 ||
		    (rc = upload_conv1d_transposed(m.linear_attn.conv1d, cfg_.ssm_qkv_dim,
		                                   cfg_.ssm_conv_kernel, lw.ssm_conv1d_w)) != 0)
			return rc;
	}

	if (m.moe.present) {
		if ((rc = upload_moe_weights(m.moe, lw, m.layer_index, is_mtp)) != 0)
			return rc;
	}

	const bool mixer_only_block =
		cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(m.kind);
	if (!mixer_only_block && (!m.moe.present || cfg_.moe_parallel_dense)) {
		if (m.dense_ffn.gate_up) {
			if ((rc = upload_matrix_weight(*m.dense_ffn.gate_up, lw.ffn_gate_up)) != 0)
				return rc;
			lw.has_ffn_gate_up = true;
			any_fused_gate_up_ = true;
			if (m.dense_ffn.gate_up_bias &&
			    (rc = upload_f32_tensor(m.dense_ffn.gate_up_bias,
			                            2u * static_cast<size_t>(m.dense_ffn.d_ff),
			                            lw.ffn_gate_up_bias)) != 0)
				return rc;
		} else {
			if (m.dense_ffn.gate &&
			    (rc = upload_matrix_weight(*m.dense_ffn.gate, lw.ffn_gate)) != 0)
				return rc;
			if ((rc = upload_matrix_weight(*m.dense_ffn.up, lw.ffn_up)) != 0)
				return rc;
		}
		if ((rc = upload_matrix_weight(*m.dense_ffn.down, lw.ffn_down)) != 0)
			return rc;
		if (m.dense_ffn.gate_bias &&
		    (rc = upload_f32_tensor(m.dense_ffn.gate_bias, m.dense_ffn.d_ff,
		                            lw.ffn_gate_bias)) != 0)
			return rc;
		if (m.dense_ffn.up_bias &&
		    (rc = upload_f32_tensor(m.dense_ffn.up_bias, m.dense_ffn.d_ff,
		                            lw.ffn_up_bias)) != 0)
			return rc;
		if (m.dense_ffn.down_bias &&
		    (rc = upload_f32_tensor(m.dense_ffn.down_bias, cfg_.d_model,
		                            lw.ffn_down_bias)) != 0)
			return rc;
	}

	if (m.gemma4_ple.present) {
		if ((rc = upload_matrix_weight(*m.gemma4_ple.inp_gate, lw.gemma4_ple_inp_gate)) !=
		            0 ||
		    (rc = upload_matrix_weight(*m.gemma4_ple.proj, lw.gemma4_ple_proj)) != 0 ||
		    (rc = upload_f32_tensor(m.gemma4_ple.post_norm, cfg_.d_model,
		                            lw.gemma4_ple_post_norm_w)) != 0)
			return rc;
		lw.has_gemma4_ple = true;
	}

	if (m.altup.present) {
		const uint32_t np = cfg_.altup_num_inputs;
		if ((rc = upload_f32_tensor(m.altup.correct_coef, static_cast<size_t>(np) * np,
		                            lw.altup_correct_coef)) != 0 ||
		    (rc = upload_f32_tensor(m.altup.predict_coef, static_cast<size_t>(np) * np * np,
		                            lw.altup_predict_coef)) != 0 ||
		    (rc = upload_f32_tensor(m.altup.router_norm, cfg_.d_model,
		                            lw.altup_router_norm_w)) != 0 ||
		    (rc = upload_matrix_weight(*m.altup.router, lw.altup_router)) != 0)
			return rc;
		if (m.altup.correct_scale &&
		    (rc = upload_f32_tensor(m.altup.correct_scale, cfg_.d_model,
		                            lw.altup_correct_scale)) != 0)
			return rc;
		lw.has_altup = true;
	}
	if (m.laurel.present) {
		if ((rc = upload_matrix_weight(*m.laurel.linear_left, lw.laurel_l)) != 0 ||
		    (rc = upload_matrix_weight(*m.laurel.linear_right, lw.laurel_r)) != 0 ||
		    (rc = upload_f32_tensor(m.laurel.post_norm, cfg_.d_model,
		                            lw.laurel_post_norm_w)) != 0)
			return rc;
		lw.has_laurel = true;
	}
	lw.ffn_sparsity_std_mul = cfg_.layer_activation_sparsity_mul(m.layer_index);

	if (m.layer_output_scale) {
		std::vector<float> ls;
		rc = load_tensor_f32_from_store(active_store_, m.layer_output_scale,
		                                upload_scratch_, ls);
		if (rc != 0 || ls.size() != 1u)
			return (rc != 0) ? rc : -EINVAL;
		lw.layer_output_scale = ls[0];
	}
	return 0;
}

int MetalBackend::upload_mamba2_layer(const Mamba2WeightManifest &a, MetalLayerWeights &lw)
{
	const size_t n_heads = cfg_.ssm_val_heads;
	const size_t d_inner = cfg_.ssm_inner_dim;
	const size_t conv_d = cfg_.ssm_qkv_dim;
	const size_t in_proj_d = d_inner + conv_d + n_heads;
	int rc = 0;
	if (!a.in_proj || !a.out || !a.conv1d || !a.dt_bias || !a.ssm_a || !a.ssm_d || !a.norm)
		return -EINVAL;
	if ((rc = upload_matrix_weight(*a.in_proj, lw.ssm_in)) != 0 ||
	    (rc = upload_matrix_weight(*a.out, lw.ssm_out)) != 0 ||
	    (rc = upload_f32_tensor(a.dt_bias, n_heads, lw.ssm_dt_bias)) != 0 ||
	    (rc = upload_f32_tensor(a.ssm_a, n_heads, lw.ssm_a)) != 0 ||
	    (rc = upload_f32_tensor(a.ssm_d, n_heads, lw.ssm_d)) != 0 ||
	    (rc = upload_f32_tensor(a.norm, d_inner, lw.ssm_norm_w)) != 0 ||
	    (rc = upload_conv1d_transposed(a.conv1d, cfg_.ssm_qkv_dim, cfg_.ssm_conv_kernel,
	                                   lw.ssm_conv1d_w)) != 0)
		return rc;
	if (a.in_proj_bias &&
	    (rc = upload_f32_tensor(a.in_proj_bias, in_proj_d, lw.ssm_in_bias)) != 0)
		return rc;
	if (a.conv1d_bias &&
	    (rc = upload_f32_tensor(a.conv1d_bias, conv_d, lw.ssm_conv1d_bias)) != 0)
		return rc;
	if (a.out_bias && (rc = upload_f32_tensor(a.out_bias, cfg_.d_model, lw.ssm_out_bias)) != 0)
		return rc;
	return 0;
}

int MetalBackend::upload_shortconv_layer(const ShortConvWeightManifest &a, MetalLayerWeights &lw)
{
	int rc = 0;
	if (!a.in_proj || !a.out || !a.conv)
		return -EINVAL;
	if ((rc = upload_matrix_weight(*a.in_proj, lw.ssm_in)) != 0 ||
	    (rc = upload_matrix_weight(*a.out, lw.ssm_out)) != 0 ||
	    (rc = upload_conv1d_transposed(a.conv, cfg_.d_model, cfg_.shortconv_l_cache,
	                                   lw.ssm_conv1d_w)) != 0)
		return rc;
	if (a.in_proj_bias &&
	    (rc = upload_f32_tensor(a.in_proj_bias, 3u * static_cast<size_t>(cfg_.d_model),
	                            lw.ssm_in_bias)) != 0)
		return rc;
	if (a.conv_bias &&
	    (rc = upload_f32_tensor(a.conv_bias, cfg_.d_model, lw.ssm_conv1d_bias)) != 0)
		return rc;
	if (a.out_bias && (rc = upload_f32_tensor(a.out_bias, cfg_.d_model, lw.ssm_out_bias)) != 0)
		return rc;
	return 0;
}

int MetalBackend::upload_mtp_block(const MtpWeightManifest &m)
{
	if (!token_embd_.valid() || !quant_reg_.supports_embed(token_embd_))
		return -ENOTSUP;
	int rc = 0;
	if (m.enorm && (rc = upload_f32_tensor(m.enorm, m.enorm_dim, mtp_.enorm_w)) != 0)
		return rc;
	if (m.hnorm && (rc = upload_f32_tensor(m.hnorm, m.hnorm_dim, mtp_.hnorm_w)) != 0)
		return rc;
	if (m.shared_head_norm &&
	    (rc = upload_f32_tensor(m.shared_head_norm, cfg_.d_model, mtp_.head_norm_w)) != 0)
		return rc;
	if (m.hc_head.valid && (rc = upload_mhc_block(m.hc_head, mtp_.hc_head)) != 0)
		return rc;
	if ((rc = upload_layer(m.layer, mtp_.layer, /*is_mtp=*/true)) != 0)
		return rc;
	if ((rc = upload_matrix_weight(*m.eh_proj, mtp_.eh_proj)) != 0)
		return rc;
	mtp_.enorm_dim = m.enorm_dim;
	mtp_.hnorm_dim = m.hnorm_dim;
	mtp_.loaded = true;
	return 0;
}

} /* namespace cinder::metal_internal */
