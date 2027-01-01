/*
 * Cinder: backend/hip/hip_weight_layer_upload.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cinder::hip_internal
{

int HipBackend::upload_layer(const LayerWeightManifest &m, HipLayerWeights &lw)
{
	lw.kind = m.kind;
	lw.layer_index = m.layer_index;
	const uint32_t layer_hd = cfg_.head_dim_for_layer(m.layer_index);
	const uint32_t layer_nkvh = cfg_.n_kv_heads_for_layer(m.layer_index);
	lw.n_kv_heads = layer_nkvh;
	lw.head_dim = layer_hd;
	lw.kv_source_layer = cfg_.kv_source_layer(m.layer_index);
	lw.k_eq_v = cfg_.layer_k_eq_v(m.layer_index);
	if (m.experts_only) {
		/* Leading dense layers hold no experts for a worker to serve. */
		return m.moe.present ? upload_moe_weights(m.moe, lw) : 0;
	}

	int rc = 0;
	if (m.hc_attn.valid) {
		if ((rc = upload_mhc_block(m.hc_attn, lw.hc_attn)) != 0)
			return rc;
	} else {
		if (m.attn_norm &&
		    (rc = upload_f32_tensor(m.attn_norm, cfg_.d_model, lw.attn_norm_w)) != 0)
			return rc;
		if (m.attn_norm_bias &&
		    (rc = upload_f32_tensor(m.attn_norm_bias, cfg_.d_model, lw.attn_norm_b)) != 0)
			return rc;
		if (m.attn_post_norm && (rc = upload_f32_tensor(m.attn_post_norm, cfg_.d_model,
		                                                lw.attn_post_norm_w)) != 0)
			return rc;
		if (m.attn_post_norm_bias &&
		    (rc = upload_f32_tensor(m.attn_post_norm_bias, cfg_.d_model,
		                            lw.attn_post_norm_b)) != 0)
			return rc;
	}
	if (m.hc_ffn.valid) {
		if ((rc = upload_mhc_block(m.hc_ffn, lw.hc_ffn)) != 0)
			return rc;
	} else {
		if (m.ffn_norm &&
		    (rc = upload_f32_tensor(m.ffn_norm, cfg_.d_model, lw.ffn_norm_w)) != 0)
			return rc;
		if (m.ffn_norm_bias &&
		    (rc = upload_f32_tensor(m.ffn_norm_bias, cfg_.d_model, lw.ffn_norm_b)) != 0)
			return rc;
		if (m.ffn_post_norm && (rc = upload_f32_tensor(m.ffn_post_norm, cfg_.d_model,
		                                               lw.ffn_post_norm_w)) != 0)
			return rc;
		if (m.ffn_post_norm_bias &&
		    (rc = upload_f32_tensor(m.ffn_post_norm_bias, cfg_.d_model,
		                            lw.ffn_post_norm_b)) != 0)
			return rc;
	}
	if (m.glm5_hc_attn.valid) {
		/* GLM-5.3: the generalized mHC mixes and collapses the streams, then the usual norms run on the collapsed row */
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
	} else if (cfg_.uses_mla()) {
		if ((rc = upload_mla_attention(m.mla_attn, lw)) != 0)
			return rc;
		if (m.dsa_indexer.present && (rc = upload_dsa_indexer(m.dsa_indexer, lw)) != 0)
			return rc;
		if (m.kind == LayerKind::DsaMla && !lw.has_dsa)
			return -EINVAL; /* a DSA layer without its indexer cannot select keys */
	} else if (m.kind == LayerKind::FullAttention) {
		lw.has_output_gate = m.full_attn.has_output_gate;
		if (m.full_attn.qkv) {
			if (cfg_.is_bidirectional()) {
				/* Fused Wqkv / bias (ModernBERT): split into Q, K, V or retain fused on -ENOTSUP. */
				const uint32_t qd = cfg_.n_heads * cfg_.head_dim;
				const uint32_t kvd = cfg_.n_kv_heads * cfg_.head_dim;
				const uint32_t rows[3] = {qd, kvd, kvd};
				HipWeight *const outs[3] = {&lw.attn_q, &lw.attn_k, &lw.attn_v};
				WeightBundle qkv_wb{};
				SlicePlanStatus qkv_status = SlicePlanStatus::HardError;
				rc = upload_matrix_row_ranges_impl(*m.full_attn.qkv, rows, 3u, outs,
				                                   &qkv_wb, &qkv_status);
				if (rc == 0) {
					if ((rc = upload_matrix_weight(*m.full_attn.output,
					                               lw.attn_output)) != 0)
						return rc;
					if (m.full_attn.qkv_bias) {
						const size_t counts[3] = {qd, kvd, kvd};
						void **const bias_outs[3] = {&lw.attn_q_bias,
						                             &lw.attn_k_bias,
						                             &lw.attn_v_bias};
						if ((rc = upload_f32_split_ranges(
							     m.full_attn.qkv_bias, counts, 3u,
							     bias_outs)) != 0)
							return rc;
					}
				} else if (qkv_status == SlicePlanStatus::Unsliceable) {
					const uint64_t total_qkv =
						static_cast<uint64_t>(qd) + 2ull * kvd;
					if (m.full_attn.qkv->ndims < 2u ||
					    m.full_attn.qkv->dims[1] != total_qkv ||
					    total_qkv > std::numeric_limits<uint32_t>::max())
						return -EINVAL;
					if ((rc = upload_matrix_bundle(
						     qkv_wb,
						     static_cast<uint32_t>(
							     m.full_attn.qkv->dims[0]),
						     static_cast<uint32_t>(total_qkv),
						     lw.attn_qkv_full)) != 0 ||
					    (rc = upload_matrix_weight(*m.full_attn.output,
					                               lw.attn_output)) != 0)
						return rc;
					if (m.full_attn.qkv_bias &&
					    (rc = upload_f32_tensor(
						     m.full_attn.qkv_bias,
						     static_cast<size_t>(
							     m.full_attn.qkv_bias->nelements()),
						     lw.attn_qkv_bias)) != 0)
						return rc;
					lw.has_fused_qkv = true;
					any_fused_qkv_ = true;
				} else {
					return rc;
				}
			} else {
				/* Causal decoder fused QKV (Phi-3 / Phi-4): keep fused weight & split activation rows. */
				if ((rc = upload_matrix_weight(*m.full_attn.qkv,
				                               lw.attn_qkv_full)) != 0 ||
				    (rc = upload_matrix_weight(*m.full_attn.output,
				                               lw.attn_output)) != 0)
					return rc;
				if (m.full_attn.qkv_bias &&
				    (rc = upload_f32_tensor(
					     m.full_attn.qkv_bias,
					     static_cast<size_t>(m.full_attn.qkv_bias->nelements()),
					     lw.attn_qkv_bias)) != 0)
					return rc;
				lw.has_fused_qkv = true;
				any_fused_qkv_ = true;
			}
		} else {
			if ((rc = upload_matrix_weight(*m.full_attn.q, lw.attn_q)) != 0 ||
			    (rc = upload_matrix_weight(*m.full_attn.output, lw.attn_output)) != 0)
				return rc;
			if (m.full_attn.k &&
			    (rc = upload_matrix_weight(*m.full_attn.k, lw.attn_k)) != 0)
				return rc;
			if (m.full_attn.v &&
			    (rc = upload_matrix_weight(*m.full_attn.v, lw.attn_v)) != 0)
				return rc;
		}
		if (m.full_attn.q_bias &&
		    (rc = upload_f32_tensor(m.full_attn.q_bias,
		                            static_cast<size_t>(m.full_attn.q_bias->nelements()),
		                            lw.attn_q_bias)) != 0)
			return rc;
		if (m.full_attn.k_bias &&
		    (rc = upload_f32_tensor(m.full_attn.k_bias,
		                            static_cast<size_t>(m.full_attn.k_bias->nelements()),
		                            lw.attn_k_bias)) != 0)
			return rc;
		if (m.full_attn.v_bias &&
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
				? (static_cast<size_t>(cfg_.n_heads) * layer_hd)
				: layer_hd;
		const size_t k_norm_elems =
			(cfg_.qk_norm_full_dim || cfg_.qk_norm_per_head_layernorm)
				? (static_cast<size_t>(layer_nkvh) * layer_hd)
				: layer_hd;
		if (m.full_attn.q_norm && (rc = upload_f32_tensor(m.full_attn.q_norm, q_norm_elems,
		                                                  lw.attn_q_norm_w)) != 0)
			return rc;
		if (m.full_attn.k_norm && (rc = upload_f32_tensor(m.full_attn.k_norm, k_norm_elems,
		                                                  lw.attn_k_norm_w)) != 0)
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
	} else if (m.kind == LayerKind::Mamba2) {
		if (!m.mamba2.present || (rc = upload_mamba2(m.mamba2, lw)) != 0)
			return m.mamba2.present ? rc : -EINVAL;
	} else if (m.kind == LayerKind::ShortConv) {
		if (!m.shortconv.present || (rc = upload_shortconv(m.shortconv, lw)) != 0)
			return m.shortconv.present ? rc : -EINVAL;
	} else if (layer_kind_is_ffn_only(m.kind)) {
		/* Nemotron-H MlpOnly / MoeOnly: the norm above is the whole mixer stage */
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
		if ((rc = upload_moe_weights(m.moe, lw)) != 0)
			return rc;
	}

	/* A single-sublayer mixer block (Nemotron-H Mamba-2 / attention) has no FFN sublayer */
	const bool has_ffn_sublayer =
		!cfg_.single_sublayer_blocks || layer_kind_is_ffn_only(m.kind);
	if (has_ffn_sublayer && (!m.moe.present || cfg_.moe_parallel_dense)) {
		const DenseFfnWeightManifest &fm = m.dense_ffn;
		if (fm.gate_up) {
			if ((rc = upload_matrix_weight(*fm.gate_up, lw.ffn_gate_up)) != 0)
				return rc;
			if (fm.gate_up_bias &&
			    (rc = upload_f32_tensor(fm.gate_up_bias, 0u, lw.ffn_gate_up_bias)) != 0)
				return rc;
			any_fused_gate_up_ = true;
		} else {
			if (fm.gate && (rc = upload_matrix_weight(*fm.gate, lw.ffn_gate)) != 0)
				return rc;
			if (fm.gate_bias &&
			    (rc = upload_f32_tensor(fm.gate_bias, 0u, lw.ffn_gate_bias)) != 0)
				return rc;
			if ((rc = upload_matrix_weight(*fm.up, lw.ffn_up)) != 0)
				return rc;
			if (fm.up_bias &&
			    (rc = upload_f32_tensor(fm.up_bias, 0u, lw.ffn_up_bias)) != 0)
				return rc;
		}
		if ((rc = upload_matrix_weight(*fm.down, lw.ffn_down)) != 0)
			return rc;
		if (fm.down_bias &&
		    (rc = upload_f32_tensor(fm.down_bias, 0u, lw.ffn_down_bias)) != 0)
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
		const size_t p = cfg_.altup_num_inputs;
		if ((rc = upload_f32_tensor(m.altup.correct_coef, p * p, lw.altup_correct_coef)) !=
		            0 ||
		    (rc = upload_f32_tensor(m.altup.predict_coef, p * p * p,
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
	if (m.layer_output_scale) {
		std::vector<float> sc;
		if ((rc = load_tensor_f32_from_store(active_store_, m.layer_output_scale,
		                                     upload_scratch_, sc)) != 0 ||
		    sc.empty())
			return rc != 0 ? rc : -EINVAL;
		lw.layer_output_scale = sc[0];
	}
	return 0;
}
/* altup_proj / altup_unembd_proj: p - 1 [d_model -> d_model] matrices, stacked 3D (GGUF) or listed 2D (HF). */
int HipBackend::upload_altup_set(const TensorView *stacked,
                                 const std::vector<const TensorView *> &list,
                                 std::vector<HipWeight> &out)
{
	for (auto &w : out)
		release_weight(w);
	out.clear();
	if (!stacked && list.empty())
		return 0;
	const uint32_t n_extra = cfg_.altup_num_inputs - 1u;
	if (!stacked && list.size() != n_extra)
		return -EINVAL;
	if (stacked &&
	    (stacked->ndims != 3u || stacked->dims[2] != n_extra || stacked->dims[0] == 0u ||
	     stacked->dims[1] == 0u || stacked->dims[0] > std::numeric_limits<uint32_t>::max() ||
	     stacked->dims[1] > std::numeric_limits<uint32_t>::max()))
		return -EINVAL;

	auto cleanup = [&]() {
		for (auto &w : out)
			release_weight(w);
		out.clear();
	};
	out.resize(n_extra);
	for (uint32_t k = 0u; k < n_extra; k++) {
		int rc = 0;
		if (stacked) {
			const uint32_t K = static_cast<uint32_t>(stacked->dims[0]);
			const uint32_t R = static_cast<uint32_t>(stacked->dims[1]);
			WeightBundle raw_1exp{}, wb_2d{};
			plane_scratch_.clear();
			if (active_store_) {
				rc = active_store_->materialize_expert_slice(
					*stacked, k, plane_scratch_, raw_1exp, nullptr);
				if (rc == 0)
					rc = unwrap_expert_compute_bundle(raw_1exp, K, R, wb_2d);
			} else {
				TensorView sliced{};
				rc = slice_weight_expert_2d(*stacked, k, 0u, R, sliced);
				if (rc == 0)
					wb_2d = weight_bundle_from_tensor_view(sliced);
			}
			if (rc == 0)
				rc = upload_matrix_bundle(wb_2d, K, R, out[k]);
		} else {
			if (!list[k]) {
				cleanup();
				return -EINVAL;
			}
			rc = upload_matrix_weight(*list[k], out[k]);
		}
		if (rc != 0) {
			cleanup();
			return rc;
		}
	}
	return 0;
}
int HipBackend::upload_altup_projections(const AltUpWeightManifest &m)
{
	int rc = upload_altup_set(m.proj_3d, m.proj_list, altup_proj_);
	if (rc == 0)
		rc = upload_altup_set(m.unembd_proj_3d, m.unembd_proj_list, altup_unembd_proj_);
	return rc;
}
int HipBackend::upload_mtp_block(const MtpWeightManifest &m)
{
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
	uploading_mtp_layer_ = true;
	rc = upload_layer(m.layer, mtp_.layer);
	uploading_mtp_layer_ = false;
	if (rc != 0)
		return rc;
	if ((rc = upload_matrix_weight(*m.eh_proj, mtp_.eh_proj)) != 0)
		return rc;
	mtp_.enorm_dim = m.enorm_dim;
	mtp_.hnorm_dim = m.hnorm_dim;
	mtp_.loaded = true;
	return 0;
}

} /* namespace cinder::hip_internal */
