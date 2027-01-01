/*
 * Cinder: backend/cpu/layer_load.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "core/kv_types.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/ggml_dequant.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::load_hc_from_manifest(const ModelStore &store, const MhcWeightManifest &m,
                                         CpuHcBlock &out) const
{
	CpuHcBlock tmp{};
	int rc = load_f32_vec(store, m.norm, tmp.norm_w);
	if (rc != 0)
		return rc;
	const TensorView *wu = materialize_view(store, m.up);
	if (!wu)
		return -EIO;
	tmp.up = *wu;

	const uint32_t low_rank = (m.low_rank > 0u) ? m.low_rank : cfg_.hc_low_rank;
	if (low_rank == 0u)
		return -EINVAL;
	tmp.low_rank = low_rank;

	if (m.is_fused) {
		const TensorView *wdi = materialize_view(store, m.down_inject);
		if (!wdi)
			return -EIO;
		tmp.down_inject = *wdi;
		tmp.is_fused = true;
		tmp.has_inject = true;
	} else {
		const TensorView *wd = materialize_view(store, m.down);
		if (!wd)
			return -EIO;
		tmp.down = *wd;
		if (m.has_inject) {
			const TensorView *wi = materialize_view(store, m.inject);
			if (!wi)
				return -EIO;
			tmp.inject = *wi;
			tmp.has_inject = true;
		}
	}
	out = std::move(tmp);
	return 0;
}

int CpuRefBackend::load_glm5_hc_from_manifest(const ModelStore &store,
                                              const Glm5HcWeightManifest &m, CpuGlm5Hc &out) const
{
	std::vector<float> scale;
	int rc = load_f32_vec(store, m.fn, out.fn);
	if (rc == 0)
		rc = load_f32_vec(store, m.base, out.base);
	if (rc == 0)
		rc = load_f32_vec(store, m.scale, scale);
	if (rc != 0)
		return rc;
	const size_t hc = cfg_.hc_mult;
	if (out.fn.size() != (2u + hc) * hc * hc * cfg_.d_model ||
	    out.base.size() != (2u + hc) * hc || scale.size() != 3u)
		return -EINVAL;
	for (size_t i = 0u; i < 3u; i++)
		out.scale[i] = scale[i];
	return 0;
}

int CpuRefBackend::load_layer_from_manifest(const ModelStore &store, const LayerWeightManifest &m,
                                            CpuLayerWeights &lw) const
{
	if (m.experts_only) {
		if (!m.moe.present)
			return 0; /* a leading dense layer owns no routed experts */
		return load_moe_from_manifest(store, m.moe, lw);
	}

	lw.kind = m.kind;
	lw.uses_mhc = m.hc_attn.valid || m.glm5_hc_attn.valid;

	int rc = 0;
	if (m.glm5_hc_attn.valid) {
		/* The norms stay: the generalized mHC collapses the streams, then the usual RMSNorm runs. */
		if ((rc = load_glm5_hc_from_manifest(store, m.glm5_hc_attn, lw.glm5_hc[0])) != 0 ||
		    (rc = load_glm5_hc_from_manifest(store, m.glm5_hc_ffn, lw.glm5_hc[1])) != 0 ||
		    (rc = load_f32_vec(store, m.attn_norm, lw.attn_norm_w)) != 0 ||
		    (rc = load_f32_vec(store, m.ffn_norm, lw.ffn_norm_w)) != 0)
			return rc;
	} else if (m.hc_attn.valid) {
		if ((rc = load_hc_from_manifest(store, m.hc_attn, lw.hc_attn)) != 0 ||
		    (rc = load_hc_from_manifest(store, m.hc_ffn, lw.hc_ffn)) != 0)
			return rc;
	} else {
		if (m.attn_norm && (rc = load_f32_vec(store, m.attn_norm, lw.attn_norm_w)) != 0)
			return rc;
		if (m.attn_norm_bias &&
		    (rc = load_f32_vec(store, m.attn_norm_bias, lw.attn_norm_b)) != 0)
			return rc;
		if (m.attn_post_norm &&
		    (rc = load_f32_vec(store, m.attn_post_norm, lw.attn_post_norm_w)) != 0)
			return rc;
		if (m.attn_post_norm_bias &&
		    (rc = load_f32_vec(store, m.attn_post_norm_bias, lw.attn_post_norm_b)) != 0)
			return rc;
		if (m.ffn_norm && (rc = load_f32_vec(store, m.ffn_norm, lw.ffn_norm_w)) != 0)
			return rc;
		if (m.ffn_norm_bias &&
		    (rc = load_f32_vec(store, m.ffn_norm_bias, lw.ffn_norm_b)) != 0)
			return rc;
		if (m.ffn_post_norm &&
		    (rc = load_f32_vec(store, m.ffn_post_norm, lw.ffn_post_norm_w)) != 0)
			return rc;
		if (m.ffn_post_norm_bias &&
		    (rc = load_f32_vec(store, m.ffn_post_norm_bias, lw.ffn_post_norm_b)) != 0)
			return rc;
		if (m.attn_post_norm &&
		    (rc = load_f32_vec(store, m.attn_post_norm, lw.attn_post_norm_w)) != 0)
			return rc;
		if (m.ffn_post_norm &&
		    (rc = load_f32_vec(store, m.ffn_post_norm, lw.ffn_post_norm_w)) != 0)
			return rc;
	}

	if (m.ple.present) {
		const TensorView *pk = materialize_view(store, m.ple.key);
		const TensorView *pv = materialize_view(store, m.ple.value);
		if (!pk || !pv)
			return -EIO;
		lw.ple_key = *pk;
		lw.ple_value = *pv;
		const size_t hc_dim = cfg_.residual_dim();
		if ((rc = load_ple_norm_tiled(store, m.ple.key_norm, hc_dim, lw.ple_norm_key)) !=
		            0 ||
		    (rc = load_ple_norm_tiled(store, m.ple.hidden_norm, hc_dim,
		                              lw.ple_norm_query)) != 0 ||
		    (rc = load_ple_norm_tiled(store, m.ple.conv_norm, hc_dim, lw.ple_norm_conv)) !=
		            0)
			return rc;
		if (m.ple.conv1d) {
			const TensorView *pcv = materialize_view(store, m.ple.conv1d);
			if (!pcv || load_conv1d_weight_f32(pcv, cfg_.ple_conv_kernel,
			                                   m.ple.conv_streams * cfg_.d_model,
			                                   lw.ple_conv1d_w) != 0)
				return -EINVAL;
		}
		lw.has_ple = true;
		lw.ple_idx = m.ple.ple_layer_idx;
	}

	if (m.kda_attn.present) {
		if ((rc = load_kda_from_manifest(store, m.kda_attn, lw)) != 0)
			return rc;
	} else if (m.mla_attn.present) {
		if ((rc = load_mla_from_manifest(store, m.mla_attn, lw)) != 0)
			return rc;
		if (m.dsa_indexer.present) {
			if (!lw.mla_q_lora)
				return -EINVAL; /* the indexer reads the normalized q_a latent */
			if ((rc = load_dsa_from_manifest(store, m.dsa_indexer, lw)) != 0)
				return rc;
		}
	} else if (m.kind == LayerKind::FullAttention) {
		const TensorView *wo = materialize_view(store, m.full_attn.output);
		if (!wo)
			return -EIO;
		lw.attn_output = *wo;
		if (m.full_attn.qkv) {
			const TensorView *wqkv = materialize_view(store, m.full_attn.qkv);
			if (!wqkv)
				return -EIO;
			lw.has_fused_qkv = true;
			lw.attn_qkv_full = *wqkv;
			if (m.full_attn.qkv_bias &&
			    (rc = load_f32_vec(store, m.full_attn.qkv_bias, lw.attn_qkv_bias)) != 0)
				return rc;
		} else {
			const TensorView *wq = materialize_view(store, m.full_attn.q);
			if (!wq)
				return -EIO;
			lw.has_output_gate = m.full_attn.has_output_gate;
			lw.attn_q = *wq;
			if (m.full_attn.k) {
				const TensorView *wk = materialize_view(store, m.full_attn.k);
				if (!wk)
					return -EIO;
				lw.attn_k = *wk;
			}
			if (m.full_attn.v) {
				const TensorView *wv = materialize_view(store, m.full_attn.v);
				if (!wv)
					return -EIO;
				lw.attn_v = *wv;
			}
			if (m.full_attn.q_bias &&
			    (rc = load_f32_vec(store, m.full_attn.q_bias, lw.attn_q_bias)) != 0)
				return rc;
			if (m.full_attn.k_bias &&
			    (rc = load_f32_vec(store, m.full_attn.k_bias, lw.attn_k_bias)) != 0)
				return rc;
			if (m.full_attn.v_bias &&
			    (rc = load_f32_vec(store, m.full_attn.v_bias, lw.attn_v_bias)) != 0)
				return rc;
		}
		if (m.full_attn.output_bias &&
		    (rc = load_f32_vec(store, m.full_attn.output_bias, lw.attn_output_bias)) != 0)
			return rc;
		if (m.full_attn.q_norm &&
		    (rc = load_f32_vec(store, m.full_attn.q_norm, lw.attn_q_norm_w)) != 0)
			return rc;
		if (m.full_attn.k_norm &&
		    (rc = load_f32_vec(store, m.full_attn.k_norm, lw.attn_k_norm_w)) != 0)
			return rc;
		if (m.full_attn.sinks &&
		    (rc = load_f32_vec(store, m.full_attn.sinks, lw.attn_sinks)) != 0)
			return rc;

		if (m.full_attn.qsa.present) {
			if (m.full_attn.qsa.fused_qk) {
				const TensorView *iqk =
					materialize_view(store, m.full_attn.qsa.idx_qk);
				if (!iqk)
					return -EIO;
				const uint64_t idx_q_out =
					static_cast<uint64_t>(cfg_.indexer_n_heads) *
					cfg_.indexer_head_dim;
				if (idx_q_out == 0u || cfg_.indexer_head_dim == 0u ||
				    idx_q_out > std::numeric_limits<uint32_t>::max())
					return -EINVAL;
				const uint32_t parts[2] = {static_cast<uint32_t>(idx_q_out),
				                           cfg_.indexer_head_dim};
				std::vector<TensorView> split_views;
				int split_rc = 0;
				const SlicePlanStatus st = try_split_tensor_rows(
					*iqk, cfg_.d_model, idx_q_out + cfg_.indexer_head_dim, 0u,
					parts, 2u, split_views, split_rc);
				if (st == SlicePlanStatus::Ready) {
					lw.indexer_q_proj = split_views[0];
					lw.indexer_k_proj = split_views[1];
					lw.has_fused_idx_qk = false;
				} else if (st == SlicePlanStatus::Unsliceable) {
					lw.indexer_q_proj = TensorView{};
					lw.indexer_k_proj = TensorView{};
					lw.indexer_qk_proj = *iqk;
					lw.has_fused_idx_qk = true;
				} else {
					return (split_rc != 0) ? split_rc : -EINVAL;
				}
			} else {
				const TensorView *iq =
					materialize_view(store, m.full_attn.qsa.idx_q);
				const TensorView *ik =
					materialize_view(store, m.full_attn.qsa.idx_k);
				if (!iq || !ik)
					return -EIO;
				lw.indexer_q_proj = *iq;
				lw.indexer_k_proj = *ik;
			}
			if (m.full_attn.qsa.idx_q_norm) {
				if ((rc = load_f32_vec(store, m.full_attn.qsa.idx_q_norm,
				                       lw.indexer_q_norm)) != 0)
					return rc;
			} else {
				lw.indexer_q_norm.assign(cfg_.indexer_head_dim, 1.0f);
			}
			if (m.full_attn.qsa.idx_k_norm) {
				if ((rc = load_f32_vec(store, m.full_attn.qsa.idx_k_norm,
				                       lw.indexer_k_norm)) != 0)
					return rc;
			} else {
				lw.indexer_k_norm.assign(cfg_.indexer_head_dim, 1.0f);
			}
			lw.has_qsa = true;
			lw.qsa_kpool = m.full_attn.qsa.kpool;
		}
	} else if (m.mamba2.present) {
		const TensorView *sin = materialize_view(store, m.mamba2.in_proj);
		const TensorView *sout = materialize_view(store, m.mamba2.out);
		const TensorView *conv = materialize_view(store, m.mamba2.conv1d);
		if (!sin || !sout || !conv)
			return -EIO;
		lw.ssm_in = *sin;
		lw.ssm_out = *sout;
		if ((rc = load_f32_vec(store, m.mamba2.dt_bias, lw.ssm_dt_bias)) != 0 ||
		    (rc = load_f32_vec(store, m.mamba2.ssm_a, lw.ssm_a)) != 0 ||
		    (rc = load_f32_vec(store, m.mamba2.ssm_d, lw.ssm_d)) != 0 ||
		    (rc = load_f32_vec(store, m.mamba2.norm, lw.ssm_norm_w)) != 0 ||
		    load_conv1d_weight_f32(conv, cfg_.ssm_conv_kernel, cfg_.ssm_qkv_dim,
		                           lw.ssm_conv1d_w) != 0)
			return -EINVAL;
		if (m.mamba2.in_proj_bias &&
		    (rc = load_f32_vec(store, m.mamba2.in_proj_bias, lw.ssm_in_bias)) != 0)
			return rc;
		if (m.mamba2.conv1d_bias &&
		    (rc = load_f32_vec(store, m.mamba2.conv1d_bias, lw.ssm_conv1d_bias)) != 0)
			return rc;
		if (m.mamba2.out_bias &&
		    (rc = load_f32_vec(store, m.mamba2.out_bias, lw.ssm_out_bias)) != 0)
			return rc;
	} else if (m.shortconv.present) {
		const TensorView *scin = materialize_view(store, m.shortconv.in_proj);
		const TensorView *scout = materialize_view(store, m.shortconv.out);
		const TensorView *conv = materialize_view(store, m.shortconv.conv);
		if (!scin || !scout || !conv)
			return -EIO;
		lw.shortconv_in = *scin;
		lw.shortconv_out = *scout;
		if (load_conv1d_weight_f32(conv, cfg_.shortconv_l_cache, cfg_.d_model,
		                           lw.shortconv_conv_w) != 0)
			return -EINVAL;
		if (m.shortconv.in_proj_bias &&
		    (rc = load_f32_vec(store, m.shortconv.in_proj_bias, lw.shortconv_in_bias)) != 0)
			return rc;
		if (m.shortconv.conv_bias &&
		    (rc = load_f32_vec(store, m.shortconv.conv_bias, lw.shortconv_conv_bias)) != 0)
			return rc;
		if (m.shortconv.out_bias &&
		    (rc = load_f32_vec(store, m.shortconv.out_bias, lw.shortconv_out_bias)) != 0)
			return rc;
	} else if (m.kind == LayerKind::LinearAttention) {
		if (m.linear_attn.fused_qkvz) {
			const TensorView *qkvz = materialize_view(store, m.linear_attn.qkvz);
			if (!qkvz)
				return -EIO;
			const uint32_t parts[2] = {cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim};
			std::vector<TensorView> split_views;
			int split_rc = 0;
			const SlicePlanStatus st = try_split_tensor_rows(
				*qkvz, cfg_.d_model,
				static_cast<uint64_t>(cfg_.ssm_qkv_dim) + cfg_.ssm_inner_dim, 0u,
				parts, 2u, split_views, split_rc);
			if (st == SlicePlanStatus::Ready) {
				lw.attn_qkv = split_views[0];
				lw.attn_gate = split_views[1];
				lw.has_fused_qkvz = false;
			} else if (st == SlicePlanStatus::Unsliceable) {
				lw.attn_qkv = TensorView{};
				lw.attn_gate = TensorView{};
				lw.attn_qkvz = *qkvz;
				lw.has_fused_qkvz = true;
			} else {
				return (split_rc != 0) ? split_rc : -EINVAL;
			}
		} else {
			const TensorView *qkv = materialize_view(store, m.linear_attn.qkv);
			const TensorView *gate = materialize_view(store, m.linear_attn.gate);
			if (!qkv || !gate)
				return -EIO;
			lw.attn_qkv = *qkv;
			lw.attn_gate = *gate;
		}

		if (m.linear_attn.fused_ba) {
			const TensorView *ba = materialize_view(store, m.linear_attn.ba);
			if (!ba)
				return -EIO;
			const uint32_t parts[2] = {cfg_.ssm_val_heads, cfg_.ssm_val_heads};
			std::vector<TensorView> split_views;
			int split_rc = 0;
			const SlicePlanStatus st = try_split_tensor_rows(
				*ba, cfg_.d_model, 2ull * static_cast<uint64_t>(cfg_.ssm_val_heads),
				0u, parts, 2u, split_views, split_rc);
			if (st == SlicePlanStatus::Ready) {
				lw.ssm_beta = split_views[0];
				lw.ssm_alpha = split_views[1];
				lw.has_fused_ba = false;
			} else if (st == SlicePlanStatus::Unsliceable) {
				lw.ssm_beta = TensorView{};
				lw.ssm_alpha = TensorView{};
				lw.ssm_ba = *ba;
				lw.has_fused_ba = true;
			} else {
				return (split_rc != 0) ? split_rc : -EINVAL;
			}
		} else {
			const TensorView *alpha = materialize_view(store, m.linear_attn.alpha);
			const TensorView *beta = materialize_view(store, m.linear_attn.beta);
			if (!alpha || !beta)
				return -EIO;
			lw.ssm_alpha = *alpha;
			lw.ssm_beta = *beta;
		}

		const TensorView *sout = materialize_view(store, m.linear_attn.out);
		const TensorView *conv = materialize_view(store, m.linear_attn.conv1d);
		if (!sout || !conv)
			return -EIO;
		lw.ssm_out = *sout;

		if ((rc = load_f32_vec(store, m.linear_attn.dt_bias, lw.ssm_dt_bias)) != 0 ||
		    (rc = load_f32_vec(store, m.linear_attn.ssm_a, lw.ssm_a)) != 0 ||
		    (rc = load_f32_vec(store, m.linear_attn.norm, lw.ssm_norm_w)) != 0 ||
		    load_conv1d_weight_f32(conv, cfg_.ssm_conv_kernel, cfg_.ssm_qkv_dim,
		                           lw.ssm_conv1d_w) != 0)
			return -EINVAL;
	} else if (!layer_kind_is_ffn_only(m.kind)) {
		return -EINVAL;
	}

	lw.is_moe = false;
	if (m.moe.present) {
		if ((rc = load_moe_from_manifest(store, m.moe, lw)) != 0)
			return rc;
	}

	if (m.dense_ffn.down != nullptr) {
		const TensorView *fd = materialize_view(store, m.dense_ffn.down);
		if (!fd)
			return -EIO;
		lw.ffn_down = *fd;
		if (m.dense_ffn.gate_up) {
			const TensorView *fgu = materialize_view(store, m.dense_ffn.gate_up);
			if (!fgu)
				return -EIO;
			lw.has_fused_gate_up = true;
			lw.has_gate = true;
			lw.ffn_gate_up = *fgu;
			if (m.dense_ffn.gate_up_bias &&
			    (rc = load_f32_vec(store, m.dense_ffn.gate_up_bias,
			                       lw.ffn_gate_up_bias)) != 0)
				return rc;
		} else {
			const TensorView *fu = materialize_view(store, m.dense_ffn.up);
			if (!fu)
				return -EIO;
			lw.ffn_up = *fu;
			lw.has_gate = (m.dense_ffn.gate != nullptr);
			if (m.dense_ffn.gate) {
				const TensorView *fg = materialize_view(store, m.dense_ffn.gate);
				if (!fg)
					return -EIO;
				lw.ffn_gate = *fg;
			}
			if (m.dense_ffn.gate_bias &&
			    (rc = load_f32_vec(store, m.dense_ffn.gate_bias, lw.ffn_gate_bias)) !=
			            0)
				return rc;
			if (m.dense_ffn.up_bias &&
			    (rc = load_f32_vec(store, m.dense_ffn.up_bias, lw.ffn_up_bias)) != 0)
				return rc;
		}
		if (m.dense_ffn.down_bias &&
		    (rc = load_f32_vec(store, m.dense_ffn.down_bias, lw.ffn_down_bias)) != 0)
			return rc;
	}

	if (m.gemma4_ple.present) {
		const TensorView *ig = materialize_view(store, m.gemma4_ple.inp_gate);
		const TensorView *pr = materialize_view(store, m.gemma4_ple.proj);
		if (!ig || !pr)
			return -EIO;
		if ((rc = load_f32_vec(store, m.gemma4_ple.post_norm, lw.gemma4_ple_post_norm_w)) !=
		    0)
			return rc;
		lw.gemma4_ple_inp_gate = *ig;
		lw.gemma4_ple_proj = *pr;
		lw.has_gemma4_ple = true;
	}
	if (m.altup.present) {
		const TensorView *rt = materialize_view(store, m.altup.router);
		if (!rt)
			return -EIO;
		if ((rc = load_f32_vec(store, m.altup.correct_coef, lw.altup_correct_coef)) != 0 ||
		    (rc = load_f32_vec(store, m.altup.predict_coef, lw.altup_predict_coef)) != 0 ||
		    (rc = load_f32_vec(store, m.altup.router_norm, lw.altup_router_norm_w)) != 0)
			return rc;
		if (m.altup.correct_scale &&
		    (rc = load_f32_vec(store, m.altup.correct_scale, lw.altup_correct_scale)) != 0)
			return rc;
		lw.altup_router = *rt;
		lw.has_altup = true;
	}
	if (m.laurel.present) {
		const TensorView *ll = materialize_view(store, m.laurel.linear_left);
		const TensorView *lr = materialize_view(store, m.laurel.linear_right);
		if (!ll || !lr)
			return -EIO;
		if ((rc = load_f32_vec(store, m.laurel.post_norm, lw.laurel_post_norm_w)) != 0)
			return rc;
		lw.laurel_l = *ll;
		lw.laurel_r = *lr;
		lw.has_laurel = true;
	}
	if (m.layer_output_scale) {
		std::vector<float> sc;
		if ((rc = load_f32_vec(store, m.layer_output_scale, sc)) != 0 || sc.empty())
			return rc != 0 ? rc : -EINVAL;
		lw.layer_output_scale = sc[0];
	}
	return 0;
}

int CpuRefBackend::load_mtp_from_manifest(const ModelStore &store, const MtpWeightManifest &m)
{
	int rc = 0;
	if (m.enorm) {
		if ((rc = load_f32_vec(store, m.enorm, mtp_enorm_w_)) != 0)
			return rc;
	} else {
		mtp_enorm_w_.assign(m.enorm_dim, 1.0f);
	}
	if (m.hnorm) {
		if ((rc = load_f32_vec(store, m.hnorm, mtp_hnorm_w_)) != 0)
			return rc;
	} else {
		mtp_hnorm_w_.assign(m.hnorm_dim, 1.0f);
	}
	if (m.shared_head_norm) {
		if ((rc = load_f32_vec(store, m.shared_head_norm, mtp_shared_head_norm_w_)) != 0)
			return rc;
	}
	if (m.hc_head.valid) {
		if ((rc = load_hc_from_manifest(store, m.hc_head, mtp_hc_head_)) != 0)
			return rc;
		mtp_has_hc_head_ = true;
	}
	if ((rc = load_layer_from_manifest(store, m.layer, mtp_layer_)) != 0)
		return rc;
	const TensorView *eh = materialize_view(store, m.eh_proj);
	if (!eh)
		return -EIO;
	mtp_eh_proj_ = *eh;
	return 0;
}

void CpuRefBackend::alloc_layer_state(const CpuLayerWeights &lw, CpuLayerState &st,
                                      uint32_t max_seq, bool alloc_snapshots,
                                      bool alloc_contiguous_kv,
                                      RecurrentStateFormat live_state_fmt) const
{
	if (layer_kind_has_kv(lw.kind)) {
		if (alloc_contiguous_kv) {
			const size_t row_stride =
				lw.is_mla ? static_cast<size_t>(cfg_.mla.kv_row_elems())
					  : static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
			const size_t kv_elems = static_cast<size_t>(max_seq) * row_stride;
			st.k_cache.assign(kv_elems, 0u);
			if (lw.is_mla)
				st.v_cache.clear(); /* latent cache: no V */
			else
				st.v_cache.assign(kv_elems, 0u);
		} else {
			st.k_cache.clear();
			st.v_cache.clear();
		}
		if (lw.has_qsa && lw.qsa_kpool > 0u) {
			st.idx_k_raw.assign(static_cast<size_t>(max_seq) * cfg_.indexer_head_dim,
			                    0.0f);
			const size_t max_blocks = static_cast<size_t>(max_seq / lw.qsa_kpool) + 1u;
			st.idx_k_pool.assign(max_blocks * cfg_.indexer_head_dim, 0.0f);
		}
		if (lw.kind == LayerKind::DsaMla) {
			const DsaIndexerParams &dp = cfg_.glm5.dsa;
			st.dsa_idx.assign(static_cast<size_t>(max_seq) * 2u * dp.head_dim, 0.0f);
			st.dsa_pool.assign(
				(static_cast<size_t>(max_seq / dp.kpool) + 1u) * dp.head_dim, 0.0f);
			st.dsa_pooled = 0u;
		}
	} else if (layer_kind_is_recurrent(lw.kind)) {
		size_t conv_elems = 0u;
		size_t s_elems = 0u;
		if (lw.kind == LayerKind::KdaLinearAttention) {
			conv_elems = cfg_.glm5.kda.conv_state_elems();
			s_elems = cfg_.glm5.kda.delta_state_elems();
		} else if (lw.kind == LayerKind::ShortConv) {
			const size_t sc_hist =
				(cfg_.shortconv_l_cache > 1u)
					? static_cast<size_t>(cfg_.shortconv_l_cache - 1u)
					: 0u;
			conv_elems = static_cast<size_t>(cfg_.d_model) * sc_hist;
			s_elems = 0u;
		} else {
			/* LinearAttention & Mamba2 */
			const size_t conv_hist =
				(cfg_.ssm_conv_kernel > 1u)
					? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
					: 0u;
			conv_elems = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist;
			s_elems = static_cast<size_t>(cfg_.ssm_val_heads) * cfg_.ssm_key_dim *
			          cfg_.ssm_val_dim;
		}
		const size_t s_bytes = recurrent_state_bytes(live_state_fmt, s_elems);
		st.conv_state.assign(conv_elems, 0.0f);
		st.delta_s.assign(s_bytes, 0u);
		if (alloc_snapshots) {
			st.snap_conv_state.assign(conv_elems, 0.0f);
			st.snap_delta_s.assign(s_bytes, 0u);
		} else {
			st.snap_conv_state.clear();
			st.snap_delta_s.clear();
		}
	} else {
		/* MlpOnly / MoeOnly: stateless */
		st.conv_state.clear();
		st.delta_s.clear();
		st.snap_conv_state.clear();
		st.snap_delta_s.clear();
	}

	if (lw.has_ple) {
		const size_t dil = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
		const size_t ple_hist =
			(cfg_.ple_conv_kernel > 1u)
				? static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil
				: 0u;
		const size_t ple_elems = static_cast<size_t>(cfg_.residual_dim()) * ple_hist;
		st.ple_conv_state.assign(ple_elems, 0.0f);
		if (alloc_snapshots)
			st.snap_ple_conv_state.assign(ple_elems, 0.0f);
		else
			st.snap_ple_conv_state.clear();
	}
	st.hist_ssm_cursor = 0u;
	st.hist_ple_cursor = 0u;
}

void reset_layer_state(CpuLayerState &st)
{
	std::fill(st.k_cache.begin(), st.k_cache.end(), uint16_t{0});
	std::fill(st.v_cache.begin(), st.v_cache.end(), uint16_t{0});
	std::fill(st.idx_k_raw.begin(), st.idx_k_raw.end(), 0.0f);
	std::fill(st.idx_k_pool.begin(), st.idx_k_pool.end(), 0.0f);
	std::fill(st.dsa_idx.begin(), st.dsa_idx.end(), 0.0f);
	std::fill(st.dsa_pool.begin(), st.dsa_pool.end(), 0.0f);
	st.dsa_pooled = 0u;
	std::fill(st.conv_state.begin(), st.conv_state.end(), 0.0f);
	std::fill(st.delta_s.begin(), st.delta_s.end(), uint8_t{0});
	std::fill(st.snap_conv_state.begin(), st.snap_conv_state.end(), 0.0f);
	std::fill(st.snap_delta_s.begin(), st.snap_delta_s.end(), uint8_t{0});
	std::fill(st.ple_conv_state.begin(), st.ple_conv_state.end(), 0.0f);
	std::fill(st.snap_ple_conv_state.begin(), st.snap_ple_conv_state.end(), 0.0f);
	st.hist_ssm_cursor = 0u;
	st.hist_ple_cursor = 0u;
}

} /* namespace cinder::cpu_internal */
