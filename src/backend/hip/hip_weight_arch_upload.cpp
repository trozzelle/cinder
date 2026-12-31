/*
 * Cinder: backend/hip/hip_weight_arch_upload.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/glm5_model.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "formats/model_weight_manifest.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace cinder::hip_internal
{

/* ------------------------------------------------------------------ */
/* Per-layer, mHC, QSA, PLE, MoE & MTP weight loaders                 */
/* ------------------------------------------------------------------ */

int HipBackend::upload_mhc_block(const MhcWeightManifest &m, HipMhcWeights &out)
{
	release_mhc(out);
	int rc = upload_f32_tensor(m.norm, cfg_.residual_dim(), out.norm_w);
	if (rc != 0)
		goto fail;
	if (m.is_fused) {
		if ((rc = upload_matrix_weight(*m.down_inject, out.down_inject)) != 0)
			goto fail;
		out.is_fused = true;
	} else {
		if ((rc = upload_matrix_weight(*m.down, out.down)) != 0)
			goto fail;
		if (m.has_inject && (rc = upload_matrix_weight(*m.inject, out.inject)) != 0)
			goto fail;
		out.is_fused = false;
	}
	if ((rc = upload_matrix_weight(*m.up, out.up)) != 0)
		goto fail;
	out.low_rank = m.low_rank;
	out.valid = true;
	return 0;
fail:
	release_mhc(out);
	return rc;
}
/*
 * kv_b for the MLA kernels: one dense FP32 matrix [n_heads * (nope + v)][kv_lora_rank] whose rows are,
 * per head, the W_UK rows followed by the W_UV rows. Whatever the checkpoint's quantization (or split
 * k_b / v_b storage), it is dequantized once through the format-agnostic ModelStore loader; the same
 * matrix drives the absorbed projections and the decompression matmul (an F32 HipWeight).
 */
int HipBackend::upload_mla_kv_b_dense(const MlaAttnWeightManifest &m, HipWeight &out)
{
	const MlaParams &p = cfg_.mla;
	const size_t heads = cfg_.n_heads;
	const size_t nope = p.qk_nope_head_dim;
	const size_t dv = p.v_head_dim;
	const size_t kvl = p.kv_lora_rank;
	const size_t rows = heads * (nope + dv);
	if (rows == 0u || kvl == 0u || rows > std::numeric_limits<uint32_t>::max() ||
	    kvl > std::numeric_limits<uint32_t>::max() / sizeof(float))
		return -EINVAL;

	std::vector<float> dense;
	int rc = 0;
	if (!m.split_kv_b) {
		rc = load_tensor_f32_from_store(active_store_, m.kv_b, upload_scratch_, dense);
		if (rc != 0)
			return rc;
		if (dense.size() != rows * kvl)
			return -EINVAL;
	} else {
		/* k_b is [H][kv_lora][nope] (the transpose of W_UK); v_b is [H][v][kv_lora] (W_UV). */
		std::vector<float> raw;
		rc = load_tensor_f32_from_store(active_store_, m.k_b, upload_scratch_, raw);
		if (rc != 0)
			return rc;
		if (raw.size() != heads * kvl * nope)
			return -EINVAL;
		dense.assign(rows * kvl, 0.0f);
		for (size_t h = 0u; h < heads; h++)
			for (size_t j = 0u; j < kvl; j++)
				for (size_t i = 0u; i < nope; i++)
					dense[(h * (nope + dv) + i) * kvl + j] =
						raw[(h * kvl + j) * nope + i];
		rc = load_tensor_f32_from_store(active_store_, m.v_b, upload_scratch_, raw);
		if (rc != 0)
			return rc;
		if (raw.size() != heads * dv * kvl)
			return -EINVAL;
		for (size_t h = 0u; h < heads; h++)
			std::memcpy(dense.data() + (h * (nope + dv) + nope) * kvl,
			            raw.data() + h * dv * kvl, dv * kvl * sizeof(float));
	}

	HipWeight tmp{};
	tmp.type = GgmlType::F32;
	tmp.n_planes = 1u;
	tmp.K = static_cast<uint32_t>(kvl);
	tmp.R = static_cast<uint32_t>(rows);
	tmp.plane_dtypes[0] = PlaneDtype::RawBlock;
	tmp.plane_layouts[0] = PlaneLayout::RowMajor;
	tmp.row_bytes[0] = static_cast<uint32_t>(kvl * sizeof(float));
	tmp.plane_bytes[0] = dense.size() * sizeof(float);
	rc = upload_raw_dev_rc(dense.data(), tmp.plane_bytes[0], tmp.bufs[0]);
	if (rc != 0)
		return rc;
	release_weight(out);
	out = tmp;
	return 0;
}
/* DeepSeek-family MLA projections: matrices through the quant registry, norms / biases as FP32, kv_b dense. */
int HipBackend::upload_mla_attention(const MlaAttnWeightManifest &m, HipLayerWeights &lw)
{
	const MlaParams &p = cfg_.mla;
	const size_t q_dim = static_cast<size_t>(cfg_.n_heads) * p.qk_head_dim();
	int rc = 0;

	lw.is_mla = true;
	lw.mla_q_lora = m.has_q_lora;
	if (m.has_q_lora) {
		if ((rc = upload_matrix_weight(*m.q_a, lw.mla_q_a)) != 0 ||
		    (rc = upload_matrix_weight(*m.q_b, lw.mla_q_b)) != 0 ||
		    (rc = upload_f32_tensor(m.q_a_norm, p.q_lora_rank, lw.mla_q_a_norm_w)) != 0)
			return rc;
		if (m.q_a_bias &&
		    (rc = upload_f32_tensor(m.q_a_bias, p.q_lora_rank, lw.mla_q_a_bias)) != 0)
			return rc;
	} else {
		if ((rc = upload_matrix_weight(*m.q, lw.mla_q)) != 0)
			return rc;
		if (m.q_bias && (rc = upload_f32_tensor(m.q_bias, q_dim, lw.mla_q_bias)) != 0)
			return rc;
	}
	if ((rc = upload_matrix_weight(*m.kv_a, lw.mla_kv_a)) != 0 ||
	    (rc = upload_matrix_weight(*m.output, lw.attn_output)) != 0 ||
	    (rc = upload_f32_tensor(m.kv_a_norm, p.kv_lora_rank, lw.mla_kv_a_norm_w)) != 0)
		return rc;
	if (m.kv_a_bias &&
	    (rc = upload_f32_tensor(m.kv_a_bias, p.kv_row_elems(), lw.mla_kv_a_bias)) != 0)
		return rc;
	if (m.output_bias &&
	    (rc = upload_f32_tensor(m.output_bias, cfg_.d_model, lw.attn_output_bias)) != 0)
		return rc;
	return upload_mla_kv_b_dense(m, lw.mla_kv_b);
}
/* GLM-5.3 generalized mHC site: fn, base and scale as FP32 (read by glm5_hc_mix_dot / glm5_hc_pre). */
int HipBackend::upload_glm5_hc(const Glm5HcWeightManifest &m, HipGlm5Hc &out)
{
	const size_t hc = cfg_.hc_mult;
	release_glm5_hc(out);
	int rc = upload_f32_tensor(m.fn, (2u + hc) * hc * hc * cfg_.d_model, out.fn);
	if (rc == 0)
		rc = upload_f32_tensor(m.base, (2u + hc) * hc, out.base);
	if (rc == 0)
		rc = upload_f32_tensor(m.scale, 3u, out.scale);
	if (rc != 0) {
		release_glm5_hc(out);
		return rc;
	}
	out.valid = true;
	return 0;
}
/*
 * GLM-5.3 Kimi Delta Attention projections: matrices through the quant registry (q / k / v / output reuse the attention
 * slots), a_log / dt_bias / o_norm as FP32 and the q | k | v convolution taps as one [3 * width][kernel] FP32 matrix.
 */
int HipBackend::upload_kda_attention(const KdaAttnWeightManifest &a, HipLayerWeights &lw)
{
	const KdaParams &kp = cfg_.glm5.kda;
	const uint32_t W = kp.width();
	const uint32_t K = kp.conv_kernel;
	if (!a.q || !a.k || !a.v || !a.f_a || !a.f_b || !a.g_a || !a.g_b || !a.b || !a.output)
		return -EINVAL;
	int rc = 0;
	if ((rc = upload_matrix_weight(*a.q, lw.attn_q)) != 0 ||
	    (rc = upload_matrix_weight(*a.k, lw.attn_k)) != 0 ||
	    (rc = upload_matrix_weight(*a.v, lw.attn_v)) != 0 ||
	    (rc = upload_matrix_weight(*a.f_a, lw.kda_f_a)) != 0 ||
	    (rc = upload_matrix_weight(*a.f_b, lw.kda_f_b)) != 0 ||
	    (rc = upload_matrix_weight(*a.g_a, lw.kda_g_a)) != 0 ||
	    (rc = upload_matrix_weight(*a.g_b, lw.kda_g_b)) != 0 ||
	    (rc = upload_matrix_weight(*a.b, lw.kda_b)) != 0 ||
	    (rc = upload_matrix_weight(*a.output, lw.attn_output)) != 0 ||
	    (rc = upload_f32_tensor(a.a_log, kp.num_heads, lw.kda_a_log)) != 0 ||
	    (rc = upload_f32_tensor(a.dt_bias, W, lw.kda_dt_bias)) != 0 ||
	    (rc = upload_f32_tensor(a.o_norm, kp.head_dim, lw.kda_o_norm)) != 0)
		return rc;

	std::vector<float> conv;
	if (a.fused_conv) {
		rc = load_conv1d_f32_from_store(active_store_, a.conv, K, 3u * W, upload_scratch_,
		                                conv);
		if (rc != 0)
			return rc;
	} else {
		const TensorView *parts[3] = {a.q_conv, a.k_conv, a.v_conv};
		for (const TensorView *cv : parts) {
			std::vector<float> part;
			rc = load_conv1d_f32_from_store(active_store_, cv, K, W, upload_scratch_,
			                                part);
			if (rc != 0)
				return rc;
			conv.insert(conv.end(), part.begin(), part.end());
		}
	}
	if (conv.size() != static_cast<size_t>(3u) * W * K)
		return -EINVAL;
	return upload_raw_dev_rc(conv.data(), conv.size() * sizeof(float), lw.kda_conv);
}
/*
 * GLM-5.3 DSA indexer: wq_b / wk / weights_proj (and, for blocks of several keys, the key-pool gate) through the quant
 * registry; k_norm, its bias and the key-pool position bias as FP32. An uncompressed indexer (kpool == 1) pools a one-key
 * block as the key itself and ships neither pool tensor, so none is loaded.
 */
int HipBackend::upload_dsa_indexer(const DsaIndexerWeightManifest &d, HipLayerWeights &lw)
{
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	if (!lw.mla_q_lora || !d.wq_b || !d.wk || !d.weights_proj || !d.k_norm)
		return -EINVAL; /* the indexer reads the normalized q_a latent */
	if (dp.kpool > 1u && (!d.pool_gate || !d.pool_ape))
		return -EINVAL; /* blocks of several keys are pooled by the gate and the position bias */
	int rc = 0;
	if ((rc = upload_matrix_weight(*d.wq_b, lw.dsa_wq_b)) != 0 ||
	    (rc = upload_matrix_weight(*d.wk, lw.dsa_wk)) != 0 ||
	    (rc = upload_matrix_weight(*d.weights_proj, lw.dsa_wproj)) != 0 ||
	    (rc = upload_f32_tensor(d.k_norm, dp.head_dim, lw.dsa_k_norm_w)) != 0)
		return rc;
	if (d.k_norm_bias &&
	    (rc = upload_f32_tensor(d.k_norm_bias, dp.head_dim, lw.dsa_k_norm_b)) != 0)
		return rc;
	if (dp.kpool > 1u) {
		if ((rc = upload_matrix_weight(*d.pool_gate, lw.dsa_gate)) != 0 ||
		    (rc = upload_f32_tensor(d.pool_ape, static_cast<size_t>(dp.kpool) * dp.head_dim,
		                            lw.dsa_ape)) != 0)
			return rc;
	}
	lw.has_dsa = true;
	return 0;
}
/* Mamba-2 mixer weights: matrices through the quant registry, vectors FP32, conv taps [channel][tap] like the oracle. */
int HipBackend::upload_mamba2(const Mamba2WeightManifest &a, HipLayerWeights &lw)
{
	const size_t in_proj_dim =
		static_cast<size_t>(cfg_.ssm_inner_dim) + cfg_.ssm_qkv_dim + cfg_.ssm_val_heads;
	int rc = 0;
	if ((rc = upload_matrix_weight(*a.in_proj, lw.ssm_in)) != 0 ||
	    (rc = upload_matrix_weight(*a.out, lw.ssm_out)) != 0 ||
	    (rc = upload_f32_tensor(a.dt_bias, cfg_.ssm_val_heads, lw.ssm_dt_bias)) != 0 ||
	    (rc = upload_f32_tensor(a.ssm_a, cfg_.ssm_val_heads, lw.ssm_a)) != 0 ||
	    (rc = upload_f32_tensor(a.ssm_d, cfg_.ssm_val_heads, lw.ssm_d)) != 0 ||
	    (rc = upload_f32_tensor(a.norm, cfg_.ssm_inner_dim, lw.ssm_norm_w)) != 0 ||
	    (rc = upload_conv1d_transposed(a.conv1d, cfg_.ssm_qkv_dim, cfg_.ssm_conv_kernel,
	                                   lw.ssm_conv1d_w)) != 0)
		return rc;
	if (a.in_proj_bias &&
	    (rc = upload_f32_tensor(a.in_proj_bias, in_proj_dim, lw.ssm_in_bias)) != 0)
		return rc;
	if (a.conv1d_bias &&
	    (rc = upload_f32_tensor(a.conv1d_bias, cfg_.ssm_qkv_dim, lw.ssm_conv1d_bias)) != 0)
		return rc;
	if (a.out_bias && (rc = upload_f32_tensor(a.out_bias, cfg_.d_model, lw.ssm_out_bias)) != 0)
		return rc;
	return 0;
}
/* LFM2 ShortConv weights. */
int HipBackend::upload_shortconv(const ShortConvWeightManifest &a, HipLayerWeights &lw)
{
	const size_t three_d = 3u * static_cast<size_t>(cfg_.d_model);
	int rc = 0;
	if ((rc = upload_matrix_weight(*a.in_proj, lw.sc_in)) != 0 ||
	    (rc = upload_matrix_weight(*a.out, lw.sc_out)) != 0 ||
	    (rc = upload_conv1d_transposed(a.conv, cfg_.d_model, cfg_.shortconv_l_cache,
	                                   lw.sc_conv_w)) != 0)
		return rc;
	if (a.in_proj_bias && (rc = upload_f32_tensor(a.in_proj_bias, three_d, lw.sc_in_bias)) != 0)
		return rc;
	if (a.conv_bias &&
	    (rc = upload_f32_tensor(a.conv_bias, cfg_.d_model, lw.sc_conv_bias)) != 0)
		return rc;
	if (a.out_bias && (rc = upload_f32_tensor(a.out_bias, cfg_.d_model, lw.sc_out_bias)) != 0)
		return rc;
	return 0;
}

} /* namespace cinder::hip_internal */
