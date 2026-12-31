/*
 * Cinder: backend/metal/metal_sublayer_upload.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "base/log.h"
#include "core/glm5_model.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder::metal_internal
{

int MetalBackend::upload_mhc_block(const MhcWeightManifest &m, MetalMhcWeights &out)
{
	release_mhc_weights(out);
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
	release_mhc_weights(out);
	return rc;
}

int MetalBackend::upload_conv1d_transposed(const TensorView *conv, uint32_t channels,
                                           uint32_t conv_k, id<MTLBuffer> &out_buf)
{
	std::vector<float> conv_ordered;
	int rc = load_conv1d_f32_from_store(active_store_, conv, conv_k, channels, upload_scratch_,
	                                    conv_ordered);
	if (rc != 0)
		return rc;
	out_buf = upload_raw_buf(conv_ordered.data(), conv_ordered.size() * sizeof(float));
	return (out_buf != nil) ? 0 : -ENOMEM;
}

/*
 * MLA projections: q_a / q_b / q / kv_a / output through the quantization registry, and the
 * FP16 absorbed-weight cache of kv_b (or of the pre-split k_b / v_b GGUF tensors).
 */
int MetalBackend::upload_mla_attention(const MlaAttnWeightManifest &a, MetalLayerWeights &lw)
{
	const MlaParams &mp = cfg_.mla;
	MetalMlaWeights &m = lw.mla;
	const size_t H = cfg_.n_heads;
	const size_t nope = mp.qk_nope_head_dim;
	const size_t dv = mp.v_head_dim;
	const size_t kvl = mp.kv_lora_rank;
	int rc = 0;

	m.has_q_lora = a.has_q_lora;
	if (a.has_q_lora) {
		if ((rc = upload_matrix_weight(*a.q_a, m.q_a)) != 0 ||
		    (rc = upload_matrix_weight(*a.q_b, m.q_b)) != 0 ||
		    (rc = upload_f32_tensor(a.q_a_norm, mp.q_lora_rank, m.q_a_norm_w)) != 0)
			return rc;
		if (a.q_a_bias &&
		    (rc = upload_f32_tensor(a.q_a_bias, mp.q_lora_rank, m.q_a_bias)) != 0)
			return rc;
	} else {
		if ((rc = upload_matrix_weight(*a.q, m.q)) != 0)
			return rc;
		if (a.q_bias &&
		    (rc = upload_f32_tensor(a.q_bias, H * mp.qk_head_dim(), m.q_bias)) != 0)
			return rc;
	}
	if ((rc = upload_matrix_weight(*a.kv_a, m.kv_a)) != 0 ||
	    (rc = upload_f32_tensor(a.kv_a_norm, kvl, m.kv_a_norm_w)) != 0 ||
	    (rc = upload_matrix_weight(*a.output, lw.attn_output)) != 0)
		return rc;
	if (a.kv_a_bias &&
	    (rc = upload_f32_tensor(a.kv_a_bias, mp.kv_row_elems(), m.kv_a_bias)) != 0)
		return rc;
	if (a.output_bias &&
	    (rc = upload_f32_tensor(a.output_bias, cfg_.d_model, lw.attn_output_bias)) != 0)
		return rc;

	/* W_kvb [H * (nope + v)][kv_lora]: per head, W_UK rows then W_UV rows (the HF kv_b layout). */
	std::vector<float> raw;
	std::vector<uint16_t> half(H * (nope + dv) * kvl);
	if (!a.split_kv_b) {
		if ((rc = load_tensor_f32_from_store(active_store_, a.kv_b, upload_scratch_,
		                                     raw)) != 0)
			return rc;
		if (raw.size() != half.size())
			return -EINVAL;
		for (size_t i = 0u; i < half.size(); i++)
			half[i] = f32_to_f16(raw[i]);
	} else {
		/* attn_k_b is [H][kv_lora][nope] (the transpose of W_UK); attn_v_b is [H][v][kv_lora] (W_UV). */
		std::vector<float> v_raw;
		if ((rc = load_tensor_f32_from_store(active_store_, a.k_b, upload_scratch_, raw)) !=
		            0 ||
		    (rc = load_tensor_f32_from_store(active_store_, a.v_b, upload_scratch_,
		                                     v_raw)) != 0)
			return rc;
		if (raw.size() != H * kvl * nope || v_raw.size() != H * dv * kvl)
			return -EINVAL;
		for (size_t h = 0u; h < H; h++) {
			uint16_t *dst = half.data() + h * (nope + dv) * kvl;
			for (size_t j = 0u; j < kvl; j++)
				for (size_t i = 0u; i < nope; i++)
					dst[i * kvl + j] =
						f32_to_f16(raw[(h * kvl + j) * nope + i]);
			for (size_t i = 0u; i < dv * kvl; i++)
				dst[nope * kvl + i] = f32_to_f16(v_raw[h * dv * kvl + i]);
		}
	}
	m.w_kvb = upload_raw_buf(half.data(), half.size() * sizeof(uint16_t));
	if (m.w_kvb == nil)
		return -ENOMEM;
	m.present = true;
	return 0;
}

/* One generalized-mHC site: fn / base as FP32 buffers, the three scales host-side. */
int MetalBackend::upload_glm5_hc(const Glm5HcWeightManifest &m, MetalGlm5Hc &out)
{
	release_glm5_hc(out);
	const size_t hc = cfg_.hc_mult;
	const size_t rows = (2u + hc) * hc;
	std::vector<float> scale;
	int rc = upload_f32_tensor(m.fn, rows * hc * cfg_.d_model, out.fn);
	if (rc == 0)
		rc = upload_f32_tensor(m.base, rows, out.base);
	if (rc == 0)
		rc = load_tensor_f32_from_store(active_store_, m.scale, upload_scratch_, scale);
	if (rc == 0 && scale.size() != 3u)
		rc = -EINVAL;
	if (rc != 0) {
		release_glm5_hc(out);
		return rc;
	}
	for (size_t i = 0u; i < 3u; i++)
		out.scale[i] = scale[i];
	out.valid = true;
	return 0;
}

/*
 * Kimi Delta Attention: the projections through the registry, the gate / norm vectors and the q | k | v convolution
 * taps [3 * width][conv_kernel] (a checkpoint ships them fused or as three tensors) as FP32.
 */
int MetalBackend::upload_kda_attention(const KdaAttnWeightManifest &a, MetalLayerWeights &lw)
{
	const KdaParams &kp = cfg_.glm5.kda;
	const uint32_t W = kp.width();
	const uint32_t K = kp.conv_kernel;
	MetalKdaWeights &k = lw.kda;
	int rc = 0;
	if ((rc = upload_matrix_weight(*a.q, lw.attn_q)) != 0 ||
	    (rc = upload_matrix_weight(*a.k, lw.attn_k)) != 0 ||
	    (rc = upload_matrix_weight(*a.v, lw.attn_v)) != 0 ||
	    (rc = upload_matrix_weight(*a.output, lw.attn_output)) != 0 ||
	    (rc = upload_matrix_weight(*a.f_a, k.f_a)) != 0 ||
	    (rc = upload_matrix_weight(*a.f_b, k.f_b)) != 0 ||
	    (rc = upload_matrix_weight(*a.g_a, k.g_a)) != 0 ||
	    (rc = upload_matrix_weight(*a.g_b, k.g_b)) != 0 ||
	    (rc = upload_matrix_weight(*a.b, k.b)) != 0)
		return rc;
	if ((rc = upload_f32_tensor(a.a_log, kp.num_heads, k.a_log)) != 0 ||
	    (rc = upload_f32_tensor(a.dt_bias, W, k.dt_bias)) != 0 ||
	    (rc = upload_f32_tensor(a.o_norm, kp.head_dim, k.o_norm_w)) != 0)
		return rc;

	std::vector<float> conv, part;
	if (a.fused_conv) {
		if ((rc = load_conv1d_f32_from_store(active_store_, a.conv, K, 3u * W,
		                                     upload_scratch_, conv)) != 0)
			return rc;
	} else {
		const TensorView *convs[3] = {a.q_conv, a.k_conv, a.v_conv};
		for (const TensorView *cv : convs) {
			if ((rc = load_conv1d_f32_from_store(active_store_, cv, K, W,
			                                     upload_scratch_, part)) != 0)
				return rc;
			conv.insert(conv.end(), part.begin(), part.end());
		}
	}
	if (conv.size() != static_cast<size_t>(3u) * W * K)
		return -EINVAL;
	k.conv_w = upload_raw_buf(conv.data(), conv.size() * sizeof(float));
	if (k.conv_w == nil)
		return -ENOMEM;
	k.present = true;
	return 0;
}

/*
 * DSA indexer: the projections through the registry, the key LayerNorm vectors as FP32 and, with key compression
 * (index_kpool > 1), the pool gate and position bias. A one-key block is its own pooled key (softmax over one element
 * is 1), so such a checkpoint needs neither.
 */
int MetalBackend::upload_dsa_indexer(const DsaIndexerWeightManifest &d, MetalLayerWeights &lw)
{
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	MetalDsaWeights &x = lw.dsa;
	int rc = 0;
	if ((rc = upload_matrix_weight(*d.wq_b, x.wq_b)) != 0 ||
	    (rc = upload_matrix_weight(*d.wk, x.wk)) != 0 ||
	    (rc = upload_matrix_weight(*d.weights_proj, x.weights_proj)) != 0 ||
	    (rc = upload_f32_tensor(d.k_norm, dp.head_dim, x.k_norm_w)) != 0)
		return rc;
	if (d.k_norm_bias && (rc = upload_f32_tensor(d.k_norm_bias, dp.head_dim, x.k_norm_b)) != 0)
		return rc;
	if (dp.kpool > 1u) {
		if (!d.pool_gate || !d.pool_ape)
			return -EINVAL;
		if ((rc = upload_matrix_weight(*d.pool_gate, x.pool_gate)) != 0 ||
		    (rc = upload_f32_tensor(d.pool_ape, static_cast<size_t>(dp.kpool) * dp.head_dim,
		                            x.ape)) != 0)
			return rc;
	}
	x.present = true;
	return 0;
}

/*
 * Routed experts of a layer whose activation is clamped (swiglu_limit > 0). The registry's fused
 * gate / up kernels cannot apply the limit, so these layers keep their gate and up projections as
 * FP16 [n_local][d_ff_exp][d_model] (dequantized once through the format-agnostic loader) and run
 * mla_moe_gate_up_limit; the down projection stays in the registry. This costs VRAM against the
 * checkpoint's own encoding; per-format limited-SwiGLU kernels would remove it.
 */
int MetalBackend::upload_moe_limit_experts(const MoeWeightManifest &m, MetalLayerWeights &lw)
{
	const uint32_t n_local = m.exp_end - m.exp_start;
	if (n_local == 0u)
		return 0;
	const size_t F = m.d_ff_expert;
	const size_t D = cfg_.d_model;
	const size_t per = F * D;
	const size_t rows =
		m.fused_gate_up ? 2u * F : F; /* output rows per expert of the loaded tensor */
	std::vector<float> raw;
	std::vector<uint16_t> half(static_cast<size_t>(n_local) * per);

	auto to_half = [&](size_t row_off, id<MTLBuffer> &out) -> int {
		for (size_t e = 0u; e < n_local; e++) {
			const float *src =
				raw.data() +
				((static_cast<size_t>(m.exp_start) + e) * rows + row_off) * D;
			uint16_t *dst = half.data() + e * per;
			for (size_t i = 0u; i < per; i++)
				dst[i] = f32_to_f16(src[i]);
		}
		out = upload_raw_buf(half.data(), half.size() * sizeof(uint16_t));
		return (out != nil) ? 0 : -ENOMEM;
	};
	auto load = [&](const TensorView *tv) -> int {
		int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, raw);
		if (rc != 0)
			return rc;
		return (raw.size() == static_cast<size_t>(cfg_.n_experts) * rows * D) ? 0 : -EINVAL;
	};

	int rc = 0;
	if (m.fused_gate_up) {
		if ((rc = load(m.gate_up_exps)) != 0 || (rc = to_half(0u, lw.moe_gate_f16)) != 0 ||
		    (rc = to_half(F, lw.moe_up_f16)) != 0)
			return rc;
	} else {
		if ((rc = load(m.gate_exps)) != 0 || (rc = to_half(0u, lw.moe_gate_f16)) != 0 ||
		    (rc = load(m.up_exps)) != 0 || (rc = to_half(0u, lw.moe_up_f16)) != 0)
			return rc;
	}
	return 0;
}

/*
 * Gemma 3n altup_proj / altup_unembd_proj: either one stacked 3D [d_model, d_model, p - 1] tensor
 * (GGUF) sliced per expert plane, or p - 1 separate 2D matrices (HF). Empty inputs leave `out` empty.
 */
int MetalBackend::upload_altup_stack(const TensorView *t3d,
                                     const std::vector<const TensorView *> &list,
                                     std::vector<MetalWeight> &out)
{
	for (auto &w : out)
		free_weight(w);
	out.clear();
	if (!t3d && list.empty())
		return 0;
	const uint32_t n_extra = cfg_.altup_num_inputs - 1u;
	out.resize(n_extra);
	if (!t3d) {
		if (list.size() != n_extra)
			return -EINVAL;
		for (uint32_t k = 0u; k < n_extra; k++) {
			if (!list[k])
				return -EIO;
			int rc = upload_matrix_weight(*list[k], out[k]);
			if (rc != 0)
				return rc;
		}
		return 0;
	}
	if (t3d->ndims != 3u || t3d->dims[2] != n_extra || t3d->dims[0] != cfg_.d_model ||
	    t3d->dims[1] != cfg_.d_model)
		return -EINVAL;
	WeightBundle wb{};
	int rc = active_store_->materialize_bundle(*t3d, plane_scratch_, wb, nullptr);
	if (rc != 0)
		return rc;
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(t3d->dims[0]),
	                                static_cast<uint32_t>(t3d->dims[1]), true);
	if (rc != 0)
		return rc;
	for (uint32_t k = 0u; k < n_extra; k++) {
		MetalWeight &dst = out[k];
		dst.format = wb.format;
		dst.type = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : t3d->type;
		dst.n_planes = wb.n_planes;
		dst.bits = wb.bits;
		dst.group_size = wb.group_size;
		dst.format_flags = wb.format_flags;
		dst.format_meta[0] = wb.format_meta[0];
		dst.format_meta[1] = wb.format_meta[1];
		dst.K = static_cast<uint32_t>(t3d->dims[0]);
		dst.R = static_cast<uint32_t>(t3d->dims[1]);
		for (uint32_t pl_i = 0u; pl_i < wb.n_planes; pl_i++) {
			const WeightPlane &pl = wb.planes[pl_i];
			uint64_t exp_stride = 0u;
			size_t byte_off = 0u, slice_bytes = 0u;
			if (!pl.data ||
			    weight_plane_expert_slice_span(pl, t3d->dims[1], k, 1u, exp_stride,
			                                   byte_off, slice_bytes) != 0 ||
			    slice_bytes == 0u) {
				free_weight(dst);
				return -EINVAL;
			}
			id<MTLBuffer> buf = upload_raw_buf(pl.data + byte_off, slice_bytes);
			if (buf == nil) {
				free_weight(dst);
				return -ENOMEM;
			}
			dst.bufs[pl_i] = buf;
			dst.plane_dtypes[pl_i] = pl.dtype;
			dst.plane_layouts[pl_i] = pl.layout;
			dst.row_bytes[pl_i] = pl.row_bytes;
			dst.plane_bytes[pl_i] = slice_bytes;
			dst.tile_r[pl_i] = pl.tile_r;
			dst.tile_k[pl_i] = pl.tile_k;
			dst.tile_row_phase[pl_i] = pl.tile_row_phase;
		}
		if (!quant_reg_.supports_weight(dst)) {
			free_weight(dst);
			return -ENOTSUP;
		}
	}
	return 0;
}

int MetalBackend::upload_moe_weights(const MoeWeightManifest &m, MetalLayerWeights &lw,
                                     uint32_t layer_index, bool is_mtp)
{
	lw.is_moe = true;
	lw.exp_start = m.exp_start;
	lw.exp_end = m.exp_end;

	const bool use_cache = moe_layer_wants_cache(m, is_mtp);
	if (use_cache && !moe_cache_layer_supported()) {
		CINDER_LOG_ERROR("metal", "MoE expert cache is not supported for this architecture "
		                          "(Inkling 2, mHC, GLM-5, or MLA swiglu_limit)");
		return -ENOTSUP;
	}

	int rc = 0;
	if (m.router && (rc = upload_matrix_weight(*m.router, lw.ffn_gate_inp)) != 0)
		return rc;
	if (m.router_bias &&
	    (rc = upload_f32_tensor(m.router_bias, cfg_.n_experts, lw.moe_router_bias)) != 0)
		return rc;
	if (m.router_scale &&
	    (rc = upload_f32_tensor(m.router_scale, cfg_.d_model, lw.moe_router_scale)) != 0)
		return rc;
	if (m.per_expert_scale && (rc = upload_f32_tensor(m.per_expert_scale, cfg_.n_experts,
	                                                  lw.moe_per_expert_scale)) != 0)
		return rc;
	if (m.ffn_pre_norm_2 &&
	    (rc = upload_f32_tensor(m.ffn_pre_norm_2, cfg_.d_model, lw.ffn_pre_norm_2_w)) != 0)
		return rc;
	if (m.ffn_post_norm_1 &&
	    (rc = upload_f32_tensor(m.ffn_post_norm_1, cfg_.d_model, lw.ffn_post_norm_1_w)) != 0)
		return rc;
	if (m.ffn_post_norm_2 &&
	    (rc = upload_f32_tensor(m.ffn_post_norm_2, cfg_.d_model, lw.ffn_post_norm_2_w)) != 0)
		return rc;

	const uint32_t exp_in_dim = (m.latent_dim > 0u) ? m.latent_dim : cfg_.d_model;
	lw.moe_non_gated = m.non_gated;
	lw.moe_latent_dim = m.latent_dim;
	if (use_cache) {
		if (m.non_gated || m.latent_dim > 0u) {
			CINDER_LOG_ERROR("metal", "MoE expert cache is not supported on "
			                          "non-gated or latent MoE layers");
			return -ENOTSUP;
		}
		if ((rc = upload_moe_cached_experts(m, lw, layer_index)) != 0)
			return rc;
		return upload_moe_shared_expert(m, lw);
	}
	if (m.latent_dim > 0u) {
		if (!m.latent_down || !m.latent_up)
			return -EINVAL;
		if ((rc = upload_matrix_weight(*m.latent_down, lw.moe_latent_down)) != 0 ||
		    (rc = upload_matrix_weight(*m.latent_up, lw.moe_latent_up)) != 0)
			return rc;
		if (m.latent_down_bias && (rc = upload_f32_tensor(m.latent_down_bias, m.latent_dim,
		                                                  lw.moe_latent_down_bias)) != 0)
			return rc;
		/* The primary adds the up-projection bias once; an experts_only secondary must not. */
		if (!experts_only_ && m.latent_up_bias &&
		    (rc = upload_f32_tensor(m.latent_up_bias, cfg_.d_model,
		                            lw.moe_latent_up_bias)) != 0)
			return rc;
	}

	if (m.non_gated) {
		if ((rc = upload_expert_slice(*m.up_exps, m.exp_start, m.exp_end,
		                              lw.ffn_up_exps)) != 0)
			return rc;
		lw.moe_fused_gate_up = false;
		has_any_moe_non_gated_ = true;
	} else if (cfg_.uses_mla() && cfg_.swiglu_limit > 0.0f) {
		if ((rc = upload_moe_limit_experts(m, lw)) != 0)
			return rc;
	} else if (m.fused_gate_up) {
		if ((rc = upload_expert_slice(*m.gate_up_exps, m.exp_start, m.exp_end,
		                              lw.ffn_gate_up_exps)) != 0)
			return rc;
		lw.moe_fused_gate_up = true;
	} else {
		if ((rc = upload_expert_slice(*m.gate_exps, m.exp_start, m.exp_end,
		                              lw.ffn_gate_exps)) != 0 ||
		    (rc = upload_expert_slice(*m.up_exps, m.exp_start, m.exp_end,
		                              lw.ffn_up_exps)) != 0)
			return rc;
		if (m.exp_end > m.exp_start && lw.ffn_gate_exps.format != lw.ffn_up_exps.format)
			return -ENOTSUP;
		lw.moe_fused_gate_up = false;
	}
	if ((rc = upload_expert_slice(*m.down_exps, m.exp_start, m.exp_end, lw.ffn_down_exps)) != 0)
		return rc;

	if (m.fused_gate_up && m.gate_up_exps_bias) {
		if ((rc = upload_expert_bias_slice(m.gate_up_exps_bias, m.exp_start, m.exp_end,
		                                   2u * m.d_ff_expert, lw.moe_gate_up_exps_bias)) !=
		    0)
			return rc;
		has_any_moe_gu_bias_ = true;
	} else {
		if (m.gate_exps_bias) {
			if ((rc = upload_expert_bias_slice(m.gate_exps_bias, m.exp_start, m.exp_end,
			                                   m.d_ff_expert, lw.moe_gate_exps_bias)) !=
			    0)
				return rc;
			has_any_moe_gu_bias_ = true;
		}
		if (m.up_exps_bias) {
			if ((rc = upload_expert_bias_slice(m.up_exps_bias, m.exp_start, m.exp_end,
			                                   m.d_ff_expert, lw.moe_up_exps_bias)) !=
			    0)
				return rc;
			has_any_moe_gu_bias_ = true;
		}
	}
	if (m.down_exps_bias &&
	    (rc = upload_expert_bias_slice(m.down_exps_bias, m.exp_start, m.exp_end, exp_in_dim,
	                                   lw.moe_down_exps_bias)) != 0)
		return rc;

	return upload_moe_shared_expert(m, lw);
}

int MetalBackend::upload_moe_shared_expert(const MoeWeightManifest &m, MetalLayerWeights &lw)
{
	int rc = 0;
	if (m.has_shared_expert) {
		lw.shared_non_gated = m.shared_non_gated;
		if (m.shared_non_gated) {
			if ((rc = upload_matrix_weight(*m.shared_up, lw.ffn_up_shexp)) != 0)
				return rc;
		} else if (m.shared_fused_gate_up) {
			if ((rc = upload_matrix_split_or_fused(
				     *m.shared_gate_up, m.d_ff_shared, m.d_ff_shared,
				     lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_gate_up_shexp,
				     lw.has_fused_shexp_gu)) != 0)
				return rc;
		} else {
			if ((rc = upload_matrix_weight(*m.shared_gate, lw.ffn_gate_shexp)) != 0 ||
			    (rc = upload_matrix_weight(*m.shared_up, lw.ffn_up_shexp)) != 0)
				return rc;
		}
		if ((rc = upload_matrix_weight(*m.shared_down, lw.ffn_down_shexp)) != 0)
			return rc;
		if (m.shared_gate_inp && (rc = upload_f32_tensor(m.shared_gate_inp, cfg_.d_model,
		                                                 lw.ffn_gate_inp_shexp)) != 0)
			return rc;
		lw.has_shared_expert = true;
	}
	return 0;
}

} /* namespace cinder::metal_internal */
