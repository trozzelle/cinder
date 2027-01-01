/*
 * Cinder: formats/manifest/manifest_layer_attn.cpp
 *
 * Per-layer norm, PLE, attention (Full, MLA+DSA, KDA), and recurrent
 * mixer (Mamba-2, ShortConv, LinearAttention) weight resolution.
 */

#include "formats/manifest/internal/manifest_internal.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <string>

namespace cinder::manifest_detail
{
namespace
{

int resolve_full_attention(const ModelStore &store, const ModelConfig &cfg, uint32_t layer_index,
                           const std::string &pfx, bool is_mtp_layer, LayerWeightManifest &lw,
                           ModelWeightManifest &manifest)
{
	manifest.has_any_full = true;
	const uint32_t layer_hd = is_mtp_layer ? cfg.head_dim : cfg.head_dim_for_layer(layer_index);
	const uint32_t layer_kvh =
		is_mtp_layer ? cfg.n_kv_heads : cfg.n_kv_heads_for_layer(layer_index);
	const bool owns_kv = is_mtp_layer || cfg.layer_owns_kv(layer_index);
	const bool k_eq_v = !is_mtp_layer && cfg.layer_k_eq_v(layer_index);
	if (cfg.n_heads == 0u || layer_kvh == 0u || layer_hd == 0u)
		return -EINVAL;
	const uint64_t q_dim = static_cast<uint64_t>(cfg.n_heads) * layer_hd;
	const uint64_t kv_dim = static_cast<uint64_t>(layer_kvh) * layer_hd;

	const TensorView *wqkv = store.find_tensor(pfx + "attn_qkv.weight");
	const TensorView *wq = store.find_tensor(pfx + "attn_q.weight");
	const TensorView *wk = owns_kv ? store.find_tensor(pfx + "attn_k.weight") : nullptr;
	const TensorView *wv =
		(owns_kv && !k_eq_v) ? store.find_tensor(pfx + "attn_v.weight") : nullptr;
	const TensorView *wo = store.find_tensor(pfx + "attn_output.weight");
	if (!wo)
		return -ENOENT;

	uint64_t expected_q_out = q_dim;
	if (owns_kv && !k_eq_v && wqkv && (!wq || !wk || !wv)) {
		const uint64_t qkv_out = q_dim + 2u * kv_dim;
		if (validate_weight_matrix(wqkv, cfg.d_model, qkv_out) != 0 ||
		    validate_weight_matrix(wo, q_dim, cfg.d_model) != 0)
			return -EINVAL;
		lw.full_attn.qkv = wqkv;
		lw.full_attn.output = wo;
		if (const TensorView *bqkv = store.find_tensor(pfx + "attn_qkv.bias")) {
			if (validate_f32_vector_tensor(bqkv, qkv_out) != 0)
				return -EINVAL;
			lw.full_attn.qkv_bias = bqkv;
		}
	} else {
		if (!wq || (owns_kv && !wk) || (owns_kv && !k_eq_v && !wv))
			return -ENOENT;
		const bool has_gate = (wq->dims[1] == 2u * q_dim);
		expected_q_out = has_gate ? (2u * q_dim) : q_dim;
		if (validate_weight_matrix(wq, cfg.d_model, expected_q_out) != 0 ||
		    (wk && validate_weight_matrix(wk, cfg.d_model, kv_dim) != 0) ||
		    (wv && validate_weight_matrix(wv, cfg.d_model, kv_dim) != 0) ||
		    validate_weight_matrix(wo, q_dim, cfg.d_model) != 0)
			return -EINVAL;

		lw.full_attn.has_output_gate = has_gate;
		if (has_gate)
			manifest.has_any_gate = true;
		lw.full_attn.q = wq;
		lw.full_attn.k = wk;
		lw.full_attn.v = wv;
		lw.full_attn.output = wo;

		if (const TensorView *bq = store.find_tensor(pfx + "attn_q.bias")) {
			if (validate_f32_vector_tensor(bq, expected_q_out) != 0)
				return -EINVAL;
			lw.full_attn.q_bias = bq;
		}
		if (wk) {
			if (const TensorView *bk = store.find_tensor(pfx + "attn_k.bias")) {
				if (validate_f32_vector_tensor(bk, kv_dim) != 0)
					return -EINVAL;
				lw.full_attn.k_bias = bk;
			}
		}
		if (wv) {
			if (const TensorView *bv = store.find_tensor(pfx + "attn_v.bias")) {
				if (validate_f32_vector_tensor(bv, kv_dim) != 0)
					return -EINVAL;
				lw.full_attn.v_bias = bv;
			}
		}
	}
	if (const TensorView *bo = store.find_tensor(pfx + "attn_output.bias")) {
		if (validate_f32_vector_tensor(bo, cfg.d_model) != 0)
			return -EINVAL;
		lw.full_attn.output_bias = bo;
	}
	auto validate_qk_norm = [](const TensorView *tv, uint32_t n_h, uint32_t hd, bool full_dim,
	                           bool per_head_ln) -> int {
		if (!tv)
			return -EINVAL;
		const uint64_t full = static_cast<uint64_t>(n_h) * hd;
		if (full_dim)
			return validate_f32_vector_tensor(tv, full);
		if (per_head_ln) {
			if (tv->ndims == 2u) {
				if (!ggml_type_supported(tv->type))
					return -EINVAL;
				if (tv->dims[0] == hd && tv->dims[1] == n_h)
					return 0;
				return -EINVAL;
			}
			if (tv->ndims != 1u)
				return -EINVAL;
			return validate_f32_vector_tensor(tv, full);
		}
		return validate_f32_vector_tensor(tv, hd);
	};
	const bool require_qk_norm = cfg.qk_norm_full_dim || cfg.qk_norm_per_head_layernorm;
	if (const TensorView *qn = store.find_tensor(pfx + "attn_q_norm.weight")) {
		if (validate_qk_norm(qn, cfg.n_heads, layer_hd, cfg.qk_norm_full_dim,
		                     cfg.qk_norm_per_head_layernorm) != 0)
			return -EINVAL;
		lw.full_attn.q_norm = qn;
	} else if (require_qk_norm) {
		return -ENOENT;
	}
	if (owns_kv) {
		if (const TensorView *kn = store.find_tensor(pfx + "attn_k_norm.weight")) {
			if (validate_qk_norm(kn, layer_kvh, layer_hd, cfg.qk_norm_full_dim,
			                     cfg.qk_norm_per_head_layernorm) != 0)
				return -EINVAL;
			lw.full_attn.k_norm = kn;
		} else if (require_qk_norm) {
			return -ENOENT;
		}
	}
	if (const TensorView *sinks =
	            find_tensor_any(store, pfx, {"attn_sinks.weight", "attn_sinks"})) {
		if (validate_f32_vector_tensor(sinks, cfg.n_heads) != 0)
			return -EINVAL;
		lw.full_attn.sinks = sinks;
	} else if (cfg.has_attn_sinks) {
		return -ENOENT;
	}

	/* Optional QSA Sparse Indexer weights (split q_proj+k_proj or fused qk_proj) */
	const uint32_t kpool = is_mtp_layer ? 0u : cfg.qsa_compress_ratio(layer_index);
	if (kpool > 0u && cfg.indexer_n_heads > 0u && cfg.indexer_head_dim > 0u) {
		const TensorView *iqk = find_tensor_any(store, pfx,
		                                        {
								"indexer.qk_proj.weight",
								"indexer.index_qk_proj.weight",
							});
		const TensorView *iq = find_tensor_any(store, pfx,
		                                       {
							       "indexer.q_proj.weight",
							       "index_q.weight",
							       "indexer_q.weight",
							       "attn_index_q.weight",
							       "attn_indexer_q.weight",
							       "qsa_index_q.weight",
						       });
		const TensorView *ik = find_tensor_any(store, pfx,
		                                       {
							       "indexer.k_proj.weight",
							       "index_k.weight",
							       "indexer_k.weight",
							       "attn_index_k.weight",
							       "attn_indexer_k.weight",
							       "qsa_index_k.weight",
						       });
		if (iqk || iq || ik) {
			const uint64_t idx_q_out =
				static_cast<uint64_t>(cfg.indexer_n_heads) * cfg.indexer_head_dim;
			if (iqk) {
				if (validate_weight_matrix(iqk, cfg.d_model,
				                           idx_q_out + cfg.indexer_head_dim) != 0)
					return -EINVAL;
				lw.full_attn.qsa.fused_qk = true;
				lw.full_attn.qsa.idx_qk = iqk;
			} else {
				if (!iq || !ik)
					return -ENOENT;
				if (validate_weight_matrix(iq, cfg.d_model, idx_q_out) != 0 ||
				    validate_weight_matrix(ik, cfg.d_model, cfg.indexer_head_dim) !=
				            0)
					return -EINVAL;
				lw.full_attn.qsa.fused_qk = false;
				lw.full_attn.qsa.idx_q = iq;
				lw.full_attn.qsa.idx_k = ik;
			}
			const TensorView *iqn =
				find_tensor_any(store, pfx,
			                        {
							"indexer.q_norm.weight",
							"index_q_norm.weight",
							"indexer_q_norm.weight",
							"attn_index_q_norm.weight",
							"attn_indexer_q_norm.weight",
							"qsa_index_q_norm.weight",
						});
			const TensorView *ikn =
				find_tensor_any(store, pfx,
			                        {
							"indexer.k_norm.weight",
							"index_k_norm.weight",
							"indexer_k_norm.weight",
							"attn_index_k_norm.weight",
							"attn_indexer_k_norm.weight",
							"qsa_index_k_norm.weight",
						});
			if (iqn && validate_f32_vector_tensor(iqn, cfg.indexer_head_dim) != 0)
				return -EINVAL;
			if (ikn && validate_f32_vector_tensor(ikn, cfg.indexer_head_dim) != 0)
				return -EINVAL;

			lw.full_attn.qsa.present = true;
			lw.full_attn.qsa.kpool = kpool;
			lw.full_attn.qsa.idx_q_norm = iqn;
			lw.full_attn.qsa.idx_k_norm = ikn;
			manifest.has_any_qsa = true;
			if (manifest.min_qsa_kpool == 0u || kpool < manifest.min_qsa_kpool)
				manifest.min_qsa_kpool = kpool;
		}
	}

	return 0;
}

int resolve_mamba2(const ModelStore &store, const ModelConfig &cfg, const std::string &pfx,
                   LayerWeightManifest &lw, ModelWeightManifest &manifest)
{
	manifest.has_any_mamba2 = true;
	if (cfg.ssm_key_heads == 0u || cfg.ssm_val_heads == 0u || cfg.ssm_key_dim == 0u ||
	    cfg.ssm_val_dim == 0u || cfg.ssm_conv_kernel == 0u)
		return -EINVAL;
	if ((cfg.ssm_val_heads % cfg.ssm_key_heads) != 0u)
		return -EINVAL;
	const uint64_t expect_inner = static_cast<uint64_t>(cfg.ssm_val_heads) * cfg.ssm_val_dim;
	const uint64_t expect_conv =
		expect_inner + 2u * static_cast<uint64_t>(cfg.ssm_key_heads) * cfg.ssm_key_dim;
	const uint64_t expect_in_proj =
		expect_inner + expect_conv + static_cast<uint64_t>(cfg.ssm_val_heads);
	const uint32_t norm_groups = cfg.effective_ssm_norm_groups();
	if (cfg.ssm_inner_dim != expect_inner || cfg.ssm_qkv_dim != expect_conv ||
	    norm_groups == 0u || (expect_inner % norm_groups) != 0u)
		return -EINVAL;

	const TensorView *in_p = store.find_tensor(pfx + "ssm_in.weight");
	const TensorView *conv = store.find_tensor(pfx + "ssm_conv1d.weight");
	const TensorView *dt_b = store.find_tensor(pfx + "ssm_dt.bias");
	const TensorView *ssm_a = store.find_tensor(pfx + "ssm_a");
	const TensorView *ssm_d = store.find_tensor(pfx + "ssm_d");
	const TensorView *snorm = store.find_tensor(pfx + "ssm_norm.weight");
	const TensorView *sout = store.find_tensor(pfx + "ssm_out.weight");
	if (!in_p || !conv || !dt_b || !ssm_a || !ssm_d || !snorm || !sout)
		return -ENOENT;
	if (validate_weight_matrix(in_p, cfg.d_model, expect_in_proj) != 0 ||
	    validate_conv1d_tensor_shape(conv, cfg.ssm_conv_kernel, cfg.ssm_qkv_dim) != 0 ||
	    validate_f32_vector_tensor(dt_b, cfg.ssm_val_heads) != 0 ||
	    validate_f32_vector_tensor(ssm_a, cfg.ssm_val_heads) != 0 ||
	    validate_f32_vector_tensor(ssm_d, cfg.ssm_val_heads) != 0 ||
	    validate_f32_vector_tensor(snorm, cfg.ssm_inner_dim) != 0 ||
	    validate_weight_matrix(sout, cfg.ssm_inner_dim, cfg.d_model) != 0)
		return -EINVAL;

	lw.mamba2.present = true;
	lw.mamba2.in_proj = in_p;
	lw.mamba2.conv1d = conv;
	lw.mamba2.dt_bias = dt_b;
	lw.mamba2.ssm_a = ssm_a;
	lw.mamba2.ssm_d = ssm_d;
	lw.mamba2.norm = snorm;
	lw.mamba2.out = sout;
	if (const TensorView *ib = store.find_tensor(pfx + "ssm_in.bias")) {
		if (validate_f32_vector_tensor(ib, expect_in_proj) != 0)
			return -EINVAL;
		lw.mamba2.in_proj_bias = ib;
	}
	if (const TensorView *cb = store.find_tensor(pfx + "ssm_conv1d.bias")) {
		if (validate_f32_vector_tensor(cb, cfg.ssm_qkv_dim) != 0)
			return -EINVAL;
		lw.mamba2.conv1d_bias = cb;
	}
	if (const TensorView *ob = store.find_tensor(pfx + "ssm_out.bias")) {
		if (validate_f32_vector_tensor(ob, cfg.d_model) != 0)
			return -EINVAL;
		lw.mamba2.out_bias = ob;
	}

	return 0;
}

int resolve_shortconv(const ModelStore &store, const ModelConfig &cfg, const std::string &pfx,
                      LayerWeightManifest &lw, ModelWeightManifest &manifest)
{
	manifest.has_any_shortconv = true;
	if (cfg.shortconv_l_cache == 0u)
		return -EINVAL;
	const TensorView *in_p = store.find_tensor(pfx + "shortconv.in_proj.weight");
	const TensorView *conv = store.find_tensor(pfx + "shortconv.conv.weight");
	const TensorView *out_p = store.find_tensor(pfx + "shortconv.out_proj.weight");
	if (!in_p || !conv || !out_p)
		return -ENOENT;
	const uint64_t three_d = 3u * static_cast<uint64_t>(cfg.d_model);
	if (validate_weight_matrix(in_p, cfg.d_model, three_d) != 0 ||
	    validate_conv1d_tensor_shape(conv, cfg.shortconv_l_cache, cfg.d_model) != 0 ||
	    validate_weight_matrix(out_p, cfg.d_model, cfg.d_model) != 0)
		return -EINVAL;
	lw.shortconv.present = true;
	lw.shortconv.in_proj = in_p;
	lw.shortconv.conv = conv;
	lw.shortconv.out = out_p;
	if (const TensorView *ib = store.find_tensor(pfx + "shortconv.in_proj.bias")) {
		if (validate_f32_vector_tensor(ib, three_d) != 0)
			return -EINVAL;
		lw.shortconv.in_proj_bias = ib;
	}
	if (const TensorView *cb = store.find_tensor(pfx + "shortconv.conv.bias")) {
		if (validate_f32_vector_tensor(cb, cfg.d_model) != 0)
			return -EINVAL;
		lw.shortconv.conv_bias = cb;
	}
	if (const TensorView *ob = store.find_tensor(pfx + "shortconv.out_proj.bias")) {
		if (validate_f32_vector_tensor(ob, cfg.d_model) != 0)
			return -EINVAL;
		lw.shortconv.out_bias = ob;
	}

	return 0;
}

int resolve_linear_attention(const ModelStore &store, const ModelConfig &cfg,
                             const std::string &pfx, LayerWeightManifest &lw,
                             ModelWeightManifest &manifest)
{
	manifest.has_any_linear = true;
	if (cfg.ssm_key_heads == 0u || cfg.ssm_val_heads == 0u || cfg.ssm_key_dim == 0u ||
	    cfg.ssm_val_dim == 0u || cfg.ssm_conv_kernel == 0u)
		return -EINVAL;
	const uint64_t expect_qkv =
		2u * static_cast<uint64_t>(cfg.ssm_key_heads) * cfg.ssm_key_dim +
		static_cast<uint64_t>(cfg.ssm_val_heads) * cfg.ssm_val_dim;
	const uint64_t expect_inner = static_cast<uint64_t>(cfg.ssm_val_heads) * cfg.ssm_val_dim;
	if (cfg.ssm_qkv_dim != expect_qkv || cfg.ssm_inner_dim != expect_inner)
		return -EINVAL;

	const TensorView *qkvz = store.find_tensor(pfx + "attn_qkvz.weight");
	const TensorView *qkv = store.find_tensor(pfx + "attn_qkv.weight");
	const TensorView *gate = store.find_tensor(pfx + "attn_gate.weight");
	const TensorView *ba = store.find_tensor(pfx + "ssm_ba.weight");
	const TensorView *alpha = store.find_tensor(pfx + "ssm_alpha.weight");
	const TensorView *beta = store.find_tensor(pfx + "ssm_beta.weight");
	const TensorView *dt_b = store.find_tensor(pfx + "ssm_dt.bias");
	const TensorView *ssm_a = store.find_tensor(pfx + "ssm_a");
	const TensorView *conv = store.find_tensor(pfx + "ssm_conv1d.weight");
	const TensorView *snorm = store.find_tensor(pfx + "ssm_norm.weight");
	const TensorView *sout = store.find_tensor(pfx + "ssm_out.weight");

	if ((!qkvz && (!qkv || !gate)) || (!ba && (!alpha || !beta)) || !dt_b || !ssm_a || !conv ||
	    !snorm || !sout)
		return -ENOENT;

	if (qkvz) {
		if (validate_weight_matrix(qkvz, cfg.d_model,
		                           static_cast<uint64_t>(cfg.ssm_qkv_dim) +
		                                   cfg.ssm_inner_dim) != 0)
			return -EINVAL;
		lw.linear_attn.fused_qkvz = true;
		lw.linear_attn.qkvz = qkvz;
	} else {
		if (validate_weight_matrix(qkv, cfg.d_model, cfg.ssm_qkv_dim) != 0 ||
		    validate_weight_matrix(gate, cfg.d_model, cfg.ssm_inner_dim) != 0)
			return -EINVAL;
		lw.linear_attn.fused_qkvz = false;
		lw.linear_attn.qkv = qkv;
		lw.linear_attn.gate = gate;
	}

	if (ba) {
		if (validate_weight_matrix(ba, cfg.d_model,
		                           2u * static_cast<uint64_t>(cfg.ssm_val_heads)) != 0)
			return -EINVAL;
		lw.linear_attn.fused_ba = true;
		lw.linear_attn.ba = ba;
	} else {
		if (validate_weight_matrix(alpha, cfg.d_model, cfg.ssm_val_heads) != 0 ||
		    validate_weight_matrix(beta, cfg.d_model, cfg.ssm_val_heads) != 0)
			return -EINVAL;
		lw.linear_attn.fused_ba = false;
		lw.linear_attn.alpha = alpha;
		lw.linear_attn.beta = beta;
	}

	if (validate_weight_matrix(sout, cfg.ssm_inner_dim, cfg.d_model) != 0 ||
	    validate_f32_vector_tensor(dt_b, cfg.ssm_val_heads) != 0 ||
	    validate_f32_vector_tensor(ssm_a, cfg.ssm_val_heads) != 0 ||
	    validate_f32_vector_tensor(snorm, cfg.ssm_val_dim) != 0 ||
	    validate_conv1d_tensor_shape(conv, cfg.ssm_conv_kernel, cfg.ssm_qkv_dim) != 0)
		return -EINVAL;

	lw.linear_attn.dt_bias = dt_b;
	lw.linear_attn.ssm_a = ssm_a;
	lw.linear_attn.conv1d = conv;
	lw.linear_attn.norm = snorm;
	lw.linear_attn.out = sout;

	return 0;
}

} /* namespace */

int resolve_layer_norms_and_ple(const ModelStore &store, const ModelConfig &cfg,
                                uint32_t layer_index, const std::string &pfx, bool is_mtp_layer,
                                LayerWeightManifest &lw, ModelWeightManifest &manifest)
{
	/* Pre-attention and pre-FFN norms (or mHC blocks) */
	if (cfg.is_glm5() && cfg.has_mhc() && !is_mtp_layer) {
		/* The norms stay: the generalized mHC collapses the streams, then the usual RMSNorm runs. */
		int rc = resolve_glm5_hc_block(store, cfg, pfx, "attn", lw.glm5_hc_attn);
		if (rc != 0)
			return rc;
		rc = resolve_glm5_hc_block(store, cfg, pfx, "ffn", lw.glm5_hc_ffn);
		if (rc != 0)
			return rc;
	} else if (cfg.has_mhc() && cfg.mhc_variant == MhcVariant::Qwen4Exp) {
		int rc = resolve_mhc_block(store, cfg, pfx, "hc_attn_", true, lw.hc_attn);
		if (rc == 0 && lw.hc_attn.valid) {
			if (lw.hc_attn.low_rank > manifest.max_hc_low_rank)
				manifest.max_hc_low_rank = lw.hc_attn.low_rank;
		} else if (rc != -ENOENT) {
			return rc;
		}

		rc = resolve_mhc_block(store, cfg, pfx, "hc_ffn_", true, lw.hc_ffn);
		if (rc == 0 && lw.hc_ffn.valid) {
			if (lw.hc_ffn.low_rank > manifest.max_hc_low_rank)
				manifest.max_hc_low_rank = lw.hc_ffn.low_rank;
		} else if (rc != -ENOENT) {
			return rc;
		}
	}

	if (!lw.hc_attn.valid) {
		const TensorView *anorm = store.find_tensor(pfx + "attn_norm.weight");
		const bool skip_pre_anorm =
			cfg.encoder.post_norm ||
			(cfg.encoder.skip_layer0_attn_norm && layer_index == 0u);
		if (!anorm && !skip_pre_anorm)
			return -ENOENT;
		if (anorm) {
			if (validate_f32_vector_tensor(anorm, cfg.d_model) != 0)
				return -EINVAL;
			lw.attn_norm = anorm;
		}
		if (const TensorView *ab = store.find_tensor(pfx + "attn_norm.bias")) {
			if (validate_f32_vector_tensor(ab, cfg.d_model) != 0)
				return -EINVAL;
			lw.attn_norm_bias = ab;
		}
	}
	if (cfg.encoder.post_norm || cfg.encoder.has_post_sublayer_norm) {
		const TensorView *apn =
			cfg.is_gemma3() ? find_tensor_any(store, pfx,
		                                          {
								  "attn_post_norm.weight",
								  "post_attention_norm.weight",
								  "attn_output_norm.weight",
							  })
					: find_tensor_any(store, pfx,
		                                          {
								  "attn_post_norm.weight",
								  "attn_output_norm.weight",
							  });
		if (!apn)
			return -ENOENT;
		if (validate_f32_vector_tensor(apn, cfg.d_model) != 0)
			return -EINVAL;
		lw.attn_post_norm = apn;
		if (const TensorView *apnb = find_tensor_any(store, pfx,
		                                             {
								     "attn_post_norm.bias",
								     "attn_output_norm.bias",
							     })) {
			if (validate_f32_vector_tensor(apnb, cfg.d_model) != 0)
				return -EINVAL;
			lw.attn_post_norm_bias = apnb;
		}
	}
	if (!lw.hc_ffn.valid) {
		const TensorView *fnorm =
			(cfg.has_post_norms || cfg.encoder.has_post_sublayer_norm)
				? store.find_tensor(pfx + "ffn_norm.weight")
				: find_tensor_any(store, pfx,
		                                  {
							  "ffn_norm.weight",
							  "post_attention_norm.weight",
						  });
		if (!fnorm && !cfg.encoder.post_norm && !cfg.parallel_attn_ffn &&
		    !cfg.single_sublayer_blocks)
			return -ENOENT;
		if (fnorm) {
			if (validate_f32_vector_tensor(fnorm, cfg.d_model) != 0)
				return -EINVAL;
			lw.ffn_norm = fnorm;
		}
		if (const TensorView *fb = store.find_tensor(pfx + "ffn_norm.bias")) {
			if (validate_f32_vector_tensor(fb, cfg.d_model) != 0)
				return -EINVAL;
			lw.ffn_norm_bias = fb;
		}
	}
	if (cfg.encoder.post_norm || cfg.encoder.has_post_sublayer_norm) {
		const TensorView *fpn = find_tensor_any(store, pfx,
		                                        {
								"ffn_post_norm.weight",
								"layer_output_norm.weight",
								"post_ffw_norm.weight",
							});
		if (!fpn)
			return -ENOENT;
		if (validate_f32_vector_tensor(fpn, cfg.d_model) != 0)
			return -EINVAL;
		lw.ffn_post_norm = fpn;
		if (const TensorView *fpnb = find_tensor_any(store, pfx,
		                                             {
								     "ffn_post_norm.bias",
								     "layer_output_norm.bias",
							     })) {
			if (validate_f32_vector_tensor(fpnb, cfg.d_model) != 0)
				return -EINVAL;
			lw.ffn_post_norm_bias = fpnb;
		}
	}
	if (cfg.has_post_norms && !lw.hc_attn.valid && !lw.hc_ffn.valid) {
		const TensorView *apnorm = find_tensor_any(store, pfx,
		                                           {
								   "attn_post_norm.weight",
								   "post_attention_norm.weight",
							   });
		if (!apnorm)
			return -ENOENT;
		if (validate_f32_vector_tensor(apnorm, cfg.d_model) != 0)
			return -EINVAL;
		lw.attn_post_norm = apnorm;

		const TensorView *fpnorm = find_tensor_any(store, pfx,
		                                           {
								   "ffn_post_norm.weight",
								   "post_ffw_norm.weight",
							   });
		if (!fpnorm)
			return -ENOENT;
		if (validate_f32_vector_tensor(fpnorm, cfg.d_model) != 0)
			return -EINVAL;
		lw.ffn_post_norm = fpnorm;
	}

	/* Optional PLE per-layer weights */
	if (!is_mtp_layer && cfg.is_ple_layer(layer_index)) {
		const TensorView *pk = find_tensor_any(store, pfx,
		                                       {
							       "ple_key.weight",
							       "ple_k.weight",
							       "ple_key_proj.weight",
						       });
		const TensorView *pv = find_tensor_any(store, pfx,
		                                       {
							       "ple_value.weight",
							       "ple_v.weight",
							       "ple_value_proj.weight",
						       });
		const TensorView *pc = find_tensor_any(store, pfx,
		                                       {
							       "ple_conv1d.weight",
							       "ple_conv.weight",
						       });
		if (pk || pv) {
			if (!pk || !pv)
				return -ENOENT;
			const uint64_t emb_dim =
				static_cast<uint64_t>(cfg.ple_n_heads) * cfg.ple_head_dim;
			if (emb_dim == 0u)
				return -EINVAL;
			const uint32_t k_streams =
				(pk->dims[1] == cfg.residual_dim()) ? cfg.hc_mult : 1u;
			if (validate_weight_matrix(
				    pk, emb_dim, static_cast<uint64_t>(k_streams) * cfg.d_model) !=
			            0 ||
			    validate_weight_matrix(pv, emb_dim, cfg.d_model) != 0)
				return -EINVAL;

			lw.ple.key = pk;
			lw.ple.value = pv;
			lw.ple.key_streams = k_streams;

			if (const TensorView *pkn = find_tensor_any(store, pfx,
			                                            {
									    "ple_norm_key.weight",
									    "ple_key_norm.weight",
									    "ple_k_norm.weight",
								    })) {
				const uint64_t ne = pkn->nelements();
				if (!ggml_type_supported(pkn->type) ||
				    (ne != cfg.d_model && ne != cfg.residual_dim()))
					return -EINVAL;
				lw.ple.key_norm = pkn;
				lw.ple.key_norm_per_stream =
					(ne == cfg.residual_dim() && cfg.hc_mult > 1u);
			}
			if (const TensorView *phn =
			            find_tensor_any(store, pfx,
			                            {
							    "ple_norm_query.weight",
							    "ple_hidden_norm.weight",
							    "ple_q_norm.weight",
							    "ple_query_norm.weight",
							    "ple_norm.weight",
						    })) {
				const uint64_t ne = phn->nelements();
				if (!ggml_type_supported(phn->type) ||
				    (ne != cfg.d_model && ne != cfg.residual_dim()))
					return -EINVAL;
				lw.ple.hidden_norm = phn;
				lw.ple.hidden_norm_per_stream =
					(ne == cfg.residual_dim() && cfg.hc_mult > 1u);
			}
			if (const TensorView *pcn = find_tensor_any(store, pfx,
			                                            {
									    "ple_norm_conv.weight",
									    "ple_conv_norm.weight",
								    })) {
				const uint64_t ne = pcn->nelements();
				if (!ggml_type_supported(pcn->type) ||
				    (ne != cfg.d_model && ne != cfg.residual_dim()))
					return -EINVAL;
				lw.ple.conv_norm = pcn;
				lw.ple.conv_norm_per_stream =
					(ne == cfg.residual_dim() && cfg.hc_mult > 1u);
			}
			if (pc && cfg.ple_conv_kernel > 0u) {
				const uint64_t ne = pc->nelements();
				const uint32_t ch = static_cast<uint32_t>(ne / cfg.ple_conv_kernel);
				const uint32_t c_streams =
					(ch == cfg.residual_dim()) ? cfg.hc_mult : 1u;
				if (validate_conv1d_tensor_shape(pc, cfg.ple_conv_kernel,
				                                 c_streams * cfg.d_model) != 0)
					return -EINVAL;
				lw.ple.conv1d = pc;
				lw.ple.conv_streams = c_streams;
			}
			for (size_t pi = 0u; pi < cfg.ple_layers.size(); pi++) {
				if (cfg.ple_layers[pi] == layer_index) {
					lw.ple.ple_layer_idx = static_cast<uint32_t>(pi);
					break;
				}
			}
			lw.ple.present = true;
			manifest.has_any_ple = true;
		}
	}

	return 0;
}

int resolve_layer_attention_mixer(const ModelStore &store, const ModelConfig &cfg,
                                  uint32_t layer_index, const std::string &pfx, bool is_mtp_layer,
                                  LayerWeightManifest &lw, ModelWeightManifest &manifest)
{
	/* Attention vs LinearAttention (Gated DeltaNet / Kimi Delta Attention) */
	if (cfg.is_glm5() && lw.kind == LayerKind::KdaLinearAttention) {
		manifest.has_any_kda = true;
		return resolve_kda_attention(store, cfg, pfx, lw.kda_attn);
	}
	if (cfg.uses_mla()) {
		manifest.has_any_full = true;
		manifest.has_any_mla = true;
		const int mrc = resolve_mla_attention(store, cfg, pfx, lw.mla_attn);
		if (mrc != 0)
			return mrc;
		if (cfg.is_glm5()) {
			manifest.has_any_dsa = true;
			return resolve_dsa_indexer(store, cfg, pfx, lw.dsa_indexer);
		}
		return 0;
	}
	if (lw.kind == LayerKind::FullAttention)
		return resolve_full_attention(store, cfg, layer_index, pfx, is_mtp_layer, lw,
		                              manifest);
	if (lw.kind == LayerKind::Mamba2)
		return resolve_mamba2(store, cfg, pfx, lw, manifest);
	if (lw.kind == LayerKind::ShortConv)
		return resolve_shortconv(store, cfg, pfx, lw, manifest);
	if (layer_kind_is_ffn_only(lw.kind))
		return 0; /* Nemotron-H MlpOnly / MoeOnly: no attention or recurrent mixer sublayer. */
	return resolve_linear_attention(store, cfg, pfx, lw, manifest);
}

} /* namespace cinder::manifest_detail */
