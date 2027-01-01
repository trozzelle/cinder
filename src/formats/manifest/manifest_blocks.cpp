/*
 * Cinder: formats/manifest/manifest_blocks.cpp
 *
 * Shared tensor/shape validators and mHC, MLA, KDA, DSA, and MTP block
 * resolvers for ModelWeightManifest.
 */

#include "formats/manifest/internal/manifest_internal.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <limits>
#include <string>

namespace cinder::manifest_detail
{

const TensorView *find_tensor_any(const ModelStore &store, const std::string &prefix,
                                  std::initializer_list<const char *> suffixes)
{
	for (const char *sfx : suffixes) {
		if (const TensorView *tv = store.find_tensor(prefix + sfx))
			return tv;
	}
	return nullptr;
}

int validate_f32_vector_tensor(const TensorView *tv, uint64_t expected_elems)
{
	if (!tv)
		return -ENOENT;
	if (!ggml_type_supported(tv->type) || tv->nelements() != expected_elems)
		return -EINVAL;
	return 0;
}

int validate_expert_bias_tensor(const TensorView *tv, uint64_t d_out, uint32_t n_experts)
{
	if (!tv)
		return -ENOENT;
	if (tv->type != GgmlType::F32 && tv->type != GgmlType::F16 && tv->type != GgmlType::BF16)
		return -EINVAL;
	if (tv->ndims != 2u || tv->dims[0] != d_out || tv->dims[1] != n_experts)
		return -EINVAL;
	return 0;
}

int validate_conv1d_tensor_shape(const TensorView *conv, uint32_t conv_k, uint32_t channels)
{
	if (!conv)
		return -ENOENT;
	if (conv_k == 0u || channels == 0u || !ggml_type_supported(conv->type))
		return -EINVAL;
	const uint64_t total = static_cast<uint64_t>(conv_k) * channels;
	if (conv->nelements() != total)
		return -EINVAL;
	if (conv->ndims != 2u && conv->ndims != 3u)
		return -EINVAL;
	/*
	 * Singleton axes carry no layout: [C, 1, K] and [C, K, 1] both reduce to a 2D [K, C] / [C, K]. What is left
	 * must be exactly the kernel and channel axes (those of them that are not 1), in either order.
	 */
	uint64_t d[3];
	uint32_t n = 0u;
	for (uint32_t i = 0u; i < conv->ndims; i++) {
		if (conv->dims[i] != 1u)
			d[n++] = conv->dims[i];
	}
	uint64_t want[2];
	uint32_t n_want = 0u;
	if (conv_k != 1u)
		want[n_want++] = conv_k;
	if (channels != 1u)
		want[n_want++] = channels;
	if (n != n_want)
		return -EINVAL;
	if (n == 2u) {
		const bool k_by_c = (d[0] == conv_k && d[1] == channels);
		const bool c_by_k = (d[0] == channels && d[1] == conv_k);
		if (!k_by_c && !c_by_k)
			return -EINVAL;
	} else if (n == 1u && d[0] != want[0]) {
		return -EINVAL;
	}
	return 0;
}

int resolve_mhc_block(const ModelStore &store, const ModelConfig &cfg, const std::string &blk_pfx,
                      const std::string &hc_pfx, bool require_inject, MhcWeightManifest &out)
{
	out = MhcWeightManifest{};
	const std::string p = blk_pfx + hc_pfx;
	const TensorView *norm_tv = store.find_tensor(p + "norm.weight");
	const TensorView *di_tv = store.find_tensor(p + "down_inject.weight");
	const TensorView *dn_tv = store.find_tensor(p + "down.weight");
	const TensorView *up_tv = store.find_tensor(p + "up.weight");
	const TensorView *in_tv = store.find_tensor(p + "inject.weight");

	if (!norm_tv || !up_tv || (!di_tv && !dn_tv))
		return -ENOENT;
	if (!di_tv && !in_tv && require_inject)
		return -ENOENT;

	const uint64_t res_d = cfg.residual_dim();
	if (res_d == 0u || cfg.hc_mult <= 1u)
		return -EINVAL;
	if (validate_f32_vector_tensor(norm_tv, res_d) != 0)
		return -EINVAL;

	uint32_t lr = cfg.hc_low_rank;
	if (di_tv) {
		if (di_tv->ndims < 2u || di_tv->dims[0] != res_d || di_tv->dims[1] <= cfg.hc_mult)
			return -EINVAL;
		if (lr == 0u)
			lr = static_cast<uint32_t>(di_tv->dims[1] - cfg.hc_mult);
		if (validate_weight_matrix(di_tv, res_d, static_cast<uint64_t>(lr) + cfg.hc_mult) !=
		    0)
			return -EINVAL;
		out.is_fused = true;
		out.has_inject = true;
		out.down_inject = di_tv;
	} else {
		if (dn_tv->ndims < 2u || dn_tv->dims[0] != res_d)
			return -EINVAL;
		if (lr == 0u)
			lr = static_cast<uint32_t>(dn_tv->dims[1]);
		if (validate_weight_matrix(dn_tv, res_d, lr) != 0)
			return -EINVAL;
		if (in_tv && validate_weight_matrix(in_tv, res_d, cfg.hc_mult) != 0)
			return -EINVAL;
		out.is_fused = false;
		out.has_inject = (in_tv != nullptr);
		out.down = dn_tv;
		out.inject = in_tv;
	}

	if (lr == 0u || validate_weight_matrix(up_tv, lr, res_d) != 0)
		return -EINVAL;

	out.norm = norm_tv;
	out.up = up_tv;
	out.low_rank = lr;
	out.valid = true;
	return 0;
}

/*
 * DeepSeek-family Multi-head Latent Attention projections. Queries are LoRA-factored
 * (q_a -> q_a_norm -> q_b) when cfg.mla.q_lora_rank > 0, else a direct q projection; keys and
 * values come from kv_a ([kv_lora_rank | rope] rows) expanded per head by kv_b, which current
 * GGUFs may ship pre-split per head as k_b / v_b (3D tensors, one slice per head).
 */
int resolve_mla_attention(const ModelStore &store, const ModelConfig &cfg, const std::string &pfx,
                          MlaAttnWeightManifest &out)
{
	out = MlaAttnWeightManifest{};
	const MlaParams &m = cfg.mla;
	if (cfg.n_heads == 0u || m.kv_lora_rank == 0u || m.qk_nope_head_dim == 0u ||
	    m.v_head_dim == 0u)
		return -EINVAL;

	const uint64_t heads = cfg.n_heads;
	const uint64_t q_dim = heads * m.qk_head_dim();
	const uint64_t kv_rows = m.kv_row_elems();
	const uint64_t kvb_out = heads * (static_cast<uint64_t>(m.qk_nope_head_dim) + m.v_head_dim);
	const uint64_t o_in = heads * m.v_head_dim;

	out.has_q_lora = (m.q_lora_rank > 0u);
	if (out.has_q_lora) {
		const TensorView *qa = store.find_tensor(pfx + "attn_q_a.weight");
		const TensorView *qan = store.find_tensor(pfx + "attn_q_a_norm.weight");
		const TensorView *qb = store.find_tensor(pfx + "attn_q_b.weight");
		if (!qa || !qan || !qb)
			return -ENOENT;
		if (validate_weight_matrix(qa, cfg.d_model, m.q_lora_rank) != 0 ||
		    validate_f32_vector_tensor(qan, m.q_lora_rank) != 0 ||
		    validate_weight_matrix(qb, m.q_lora_rank, q_dim) != 0)
			return -EINVAL;
		out.q_a = qa;
		out.q_a_norm = qan;
		out.q_b = qb;
		if (const TensorView *b = store.find_tensor(pfx + "attn_q_a.bias")) {
			if (validate_f32_vector_tensor(b, m.q_lora_rank) != 0)
				return -EINVAL;
			out.q_a_bias = b;
		}
	} else {
		const TensorView *wq = store.find_tensor(pfx + "attn_q.weight");
		if (!wq)
			return -ENOENT;
		if (validate_weight_matrix(wq, cfg.d_model, q_dim) != 0)
			return -EINVAL;
		out.q = wq;
		if (const TensorView *b = store.find_tensor(pfx + "attn_q.bias")) {
			if (validate_f32_vector_tensor(b, q_dim) != 0)
				return -EINVAL;
			out.q_bias = b;
		}
	}

	const TensorView *kva = store.find_tensor(pfx + "attn_kv_a_mqa.weight");
	const TensorView *kvan = store.find_tensor(pfx + "attn_kv_a_norm.weight");
	const TensorView *kvb = store.find_tensor(pfx + "attn_kv_b.weight");
	const TensorView *kb = store.find_tensor(pfx + "attn_k_b.weight");
	const TensorView *vb = store.find_tensor(pfx + "attn_v_b.weight");
	const TensorView *wo = store.find_tensor(pfx + "attn_output.weight");
	if (!kva || !kvan || !wo || (!kvb && (!kb || !vb)))
		return -ENOENT;

	if (validate_weight_matrix(kva, cfg.d_model, kv_rows) != 0 ||
	    validate_f32_vector_tensor(kvan, m.kv_lora_rank) != 0 ||
	    validate_weight_matrix(wo, o_in, cfg.d_model) != 0)
		return -EINVAL;
	if (kvb) {
		if (validate_weight_matrix(kvb, m.kv_lora_rank, kvb_out) != 0)
			return -EINVAL;
		out.kv_b = kvb;
	} else {
		if (validate_weight_expert(kb, m.qk_nope_head_dim, m.kv_lora_rank, heads) != 0 ||
		    validate_weight_expert(vb, m.kv_lora_rank, m.v_head_dim, heads) != 0)
			return -EINVAL;
		out.split_kv_b = true;
		out.k_b = kb;
		out.v_b = vb;
	}
	out.kv_a = kva;
	out.kv_a_norm = kvan;
	out.output = wo;

	if (const TensorView *b = store.find_tensor(pfx + "attn_kv_a_mqa.bias")) {
		if (validate_f32_vector_tensor(b, kv_rows) != 0)
			return -EINVAL;
		out.kv_a_bias = b;
	}
	if (const TensorView *b = store.find_tensor(pfx + "attn_output.bias")) {
		if (validate_f32_vector_tensor(b, cfg.d_model) != 0)
			return -EINVAL;
		out.output_bias = b;
	}
	out.present = true;
	return 0;
}

/* GLM-5.3 generalized mHC parameters of one sub-layer: fn [(2 + hc) * hc, hc * d_model], base, scale. */
int resolve_glm5_hc_block(const ModelStore &store, const ModelConfig &cfg,
                          const std::string &blk_pfx, const char *site, Glm5HcWeightManifest &out)
{
	out = Glm5HcWeightManifest{};
	const std::string p = blk_pfx + "hc_" + site + "_";
	const TensorView *fn = store.find_tensor(p + "fn");
	const TensorView *base = store.find_tensor(p + "base");
	const TensorView *scale = store.find_tensor(p + "scale");
	if (!fn || !base || !scale)
		return -ENOENT;
	const uint64_t hc = cfg.hc_mult;
	const uint64_t rows = (2u + hc) * hc;
	if (hc < 2u || validate_weight_matrix(fn, hc * cfg.d_model, rows) != 0 ||
	    validate_f32_vector_tensor(base, rows) != 0 ||
	    validate_f32_vector_tensor(scale, 3u) != 0)
		return -EINVAL;
	out.fn = fn;
	out.base = base;
	out.scale = scale;
	out.valid = true;
	return 0;
}

/*
 * Kimi Delta Attention projections of a GLM-5.3 linear-attention layer. q / k / v reuse the generic
 * attention names; the causal convolutions are three tensors or one fused q | k | v tensor.
 */
int resolve_kda_attention(const ModelStore &store, const ModelConfig &cfg, const std::string &pfx,
                          KdaAttnWeightManifest &out)
{
	out = KdaAttnWeightManifest{};
	const KdaParams &kp = cfg.glm5.kda;
	if (kp.num_heads == 0u || kp.head_dim == 0u || kp.conv_kernel == 0u)
		return -EINVAL;
	const uint64_t W = kp.width(), hd = kp.head_dim;

	const TensorView *q = store.find_tensor(pfx + "attn_q.weight");
	const TensorView *k = store.find_tensor(pfx + "attn_k.weight");
	const TensorView *v = store.find_tensor(pfx + "attn_v.weight");
	const TensorView *f_a = store.find_tensor(pfx + "kda_f_a.weight");
	const TensorView *f_b = store.find_tensor(pfx + "kda_f_b.weight");
	const TensorView *g_a = store.find_tensor(pfx + "kda_g_a.weight");
	const TensorView *g_b = store.find_tensor(pfx + "kda_g_b.weight");
	const TensorView *b = store.find_tensor(pfx + "kda_b.weight");
	const TensorView *a_log = store.find_tensor(pfx + "kda_a_log");
	const TensorView *dt = store.find_tensor(pfx + "kda_dt.bias");
	const TensorView *onorm = store.find_tensor(pfx + "kda_o_norm.weight");
	const TensorView *wo = store.find_tensor(pfx + "attn_output.weight");
	if (!q || !k || !v || !f_a || !f_b || !g_a || !g_b || !b || !a_log || !dt || !onorm || !wo)
		return -ENOENT;
	if (validate_weight_matrix(q, cfg.d_model, W) != 0 ||
	    validate_weight_matrix(k, cfg.d_model, W) != 0 ||
	    validate_weight_matrix(v, cfg.d_model, W) != 0 ||
	    validate_weight_matrix(f_a, cfg.d_model, hd) != 0 ||
	    validate_weight_matrix(f_b, hd, W) != 0 ||
	    validate_weight_matrix(g_a, cfg.d_model, hd) != 0 ||
	    validate_weight_matrix(g_b, hd, W) != 0 ||
	    validate_weight_matrix(b, cfg.d_model, kp.num_heads) != 0 ||
	    validate_weight_matrix(wo, W, cfg.d_model) != 0)
		return -EINVAL;
	if (validate_f32_vector_tensor(a_log, kp.num_heads) != 0 ||
	    validate_f32_vector_tensor(dt, W) != 0 || validate_f32_vector_tensor(onorm, hd) != 0)
		return -EINVAL;

	const TensorView *fused = store.find_tensor(pfx + "kda_conv1d.weight");
	const TensorView *qc = store.find_tensor(pfx + "kda_q_conv1d.weight");
	const TensorView *kc = store.find_tensor(pfx + "kda_k_conv1d.weight");
	const TensorView *vc = store.find_tensor(pfx + "kda_v_conv1d.weight");
	if (fused) {
		if (validate_conv1d_tensor_shape(fused, kp.conv_kernel,
		                                 static_cast<uint32_t>(3u * W)) != 0)
			return -EINVAL;
		out.fused_conv = true;
		out.conv = fused;
	} else {
		if (!qc || !kc || !vc)
			return -ENOENT;
		if (validate_conv1d_tensor_shape(qc, kp.conv_kernel, static_cast<uint32_t>(W)) !=
		            0 ||
		    validate_conv1d_tensor_shape(kc, kp.conv_kernel, static_cast<uint32_t>(W)) !=
		            0 ||
		    validate_conv1d_tensor_shape(vc, kp.conv_kernel, static_cast<uint32_t>(W)) != 0)
			return -EINVAL;
		out.q_conv = qc;
		out.k_conv = kc;
		out.v_conv = vc;
	}
	out.q = q;
	out.k = k;
	out.v = v;
	out.f_a = f_a;
	out.f_b = f_b;
	out.g_a = g_a;
	out.g_b = g_b;
	out.b = b;
	out.a_log = a_log;
	out.dt_bias = dt;
	out.o_norm = onorm;
	out.output = wo;
	out.present = true;
	return 0;
}

/* GLM-5.3 DeepSeek Sparse Attention indexer: query / key projections, key LayerNorm, key-pool parameters. */
int resolve_dsa_indexer(const ModelStore &store, const ModelConfig &cfg, const std::string &pfx,
                        DsaIndexerWeightManifest &out)
{
	out = DsaIndexerWeightManifest{};
	const DsaIndexerParams &dp = cfg.glm5.dsa;
	if (dp.n_heads == 0u || dp.head_dim == 0u || dp.kpool == 0u)
		return -EINVAL;
	/* The geometry the config parser guarantees, re-checked for a config built by hand. */
	if (cfg.mla.rope_dim() > dp.head_dim || dp.topk == 0u || (dp.topk % dp.kpool) != 0u)
		return -EINVAL;

	const TensorView *wq_b = store.find_tensor(pfx + "indexer.wq_b.weight");
	const TensorView *wk = store.find_tensor(pfx + "indexer.wk.weight");
	const TensorView *wp = store.find_tensor(pfx + "indexer.weights_proj.weight");
	const TensorView *kn = store.find_tensor(pfx + "indexer.k_norm.weight");
	const TensorView *knb = store.find_tensor(pfx + "indexer.k_norm.bias");
	const TensorView *ape = find_tensor_any(store, pfx, {"indexer.index_kpool_compress_ape"});
	const TensorView *gate = find_tensor_any(store, pfx, {"indexer.index_kpool_compress_gate"});
	if (!wq_b || !wk || !wp || !kn)
		return -ENOENT;
	/*
	 * The key-pool gate and position bias exist only with key compression: an uncompressed indexer (one key per
	 * block) pools nothing and ships neither. Whichever of them is present is validated.
	 */
	if ((dp.compress || dp.kpool > 1u) && (!ape || !gate))
		return -ENOENT;

	const uint64_t hd = dp.head_dim;
	if (validate_weight_matrix(wq_b, cfg.mla.q_lora_rank,
	                           static_cast<uint64_t>(dp.n_heads) * hd) != 0 ||
	    validate_weight_matrix(wk, cfg.d_model, hd) != 0 ||
	    validate_weight_matrix(wp, cfg.d_model, dp.n_heads) != 0 ||
	    (gate && validate_weight_matrix(gate, cfg.d_model, hd) != 0))
		return -EINVAL;
	if (validate_f32_vector_tensor(kn, hd) != 0 ||
	    (knb && validate_f32_vector_tensor(knb, hd) != 0))
		return -EINVAL;
	if (ape && (validate_f32_vector_tensor(ape, static_cast<uint64_t>(dp.kpool) * hd) != 0 ||
	            ape->ndims != 2u || ape->dims[0] != hd || ape->dims[1] != dp.kpool))
		return -EINVAL;

	out.wq_b = wq_b;
	out.wk = wk;
	out.weights_proj = wp;
	out.k_norm = kn;
	out.k_norm_bias = knb;
	out.pool_ape = ape;
	out.pool_gate = gate;
	out.present = true;
	return 0;
}

int resolve_mtp_block(const ModelStore &store, const ModelConfig &cfg, MtpWeightManifest &mtp,
                      ModelWeightManifest &manifest)
{
	mtp = MtpWeightManifest{};
	uint32_t mtp_l = cfg.mtp_layer_idx();
	if (!store.find_tensor("blk." + std::to_string(mtp_l) + ".nextn.eh_proj.weight") &&
	    store.find_tensor("blk.0.nextn.eh_proj.weight")) {
		mtp_l = 0u;
	}
	const std::string blk_pfx = "blk." + std::to_string(mtp_l) + ".";

	const TensorView *eh = store.find_tensor(blk_pfx + "nextn.eh_proj.weight");
	if (!eh)
		eh = find_tensor_any(store, "", {"nextn.eh_proj.weight", "mtp.eh_proj.weight"});
	if (!eh || eh->ndims < 2u)
		return -ENOENT;

	const TensorView *en = store.find_tensor(blk_pfx + "nextn.enorm.weight");
	if (!en)
		en = find_tensor_any(store, "", {"nextn.enorm.weight", "mtp.enorm.weight"});

	const TensorView *hn = store.find_tensor(blk_pfx + "nextn.hnorm.weight");
	if (!hn)
		hn = find_tensor_any(store, "", {"nextn.hnorm.weight", "mtp.hnorm.weight"});

	uint32_t e_dim = cfg.d_model;
	if (en) {
		const uint64_t ne = en->nelements();
		if (!ggml_type_supported(en->type) ||
		    (ne != cfg.d_model && ne != cfg.residual_dim()))
			return -EINVAL;
		e_dim = static_cast<uint32_t>(ne);
	}

	uint32_t h_dim =
		(eh->dims[0] > e_dim) ? static_cast<uint32_t>(eh->dims[0] - e_dim) : cfg.d_model;
	if (hn) {
		const uint64_t ne = hn->nelements();
		if (!ggml_type_supported(hn->type) ||
		    (ne != cfg.d_model && ne != cfg.residual_dim()))
			return -EINVAL;
		h_dim = static_cast<uint32_t>(ne);
	}

	if (cfg.is_glm5()) {
		/* The GLM-5.3 MTP block mixes d_model-wide rows: [enorm(embed) | hnorm(h)] (2 * d_model) -> eh_proj -> d_model. */
		if (e_dim != cfg.d_model || h_dim != cfg.d_model ||
		    eh->dims[0] != 2u * static_cast<uint64_t>(cfg.d_model) ||
		    eh->dims[1] != cfg.d_model)
			return -EINVAL;
	}

	const TensorView *shn = store.find_tensor(blk_pfx + "nextn.shared_head_norm.weight");
	if (!shn)
		shn = find_tensor_any(
			store, "",
			{"nextn.shared_head_norm.weight", "mtp.shared_head_norm.weight"});
	if (shn && validate_f32_vector_tensor(shn, cfg.d_model) != 0)
		return -EINVAL;

	if (cfg.has_mhc() && cfg.mhc_variant == MhcVariant::Qwen4Exp) {
		int rc = resolve_mhc_block(store, cfg, blk_pfx, "nextn.hc_head_", false,
		                           mtp.hc_head);
		if (rc == -ENOENT)
			rc = resolve_mhc_block(store, cfg, "nextn.", "hc_head_", false,
			                       mtp.hc_head);
		if (rc == 0 && mtp.hc_head.valid) {
			if (mtp.hc_head.low_rank > manifest.max_hc_low_rank)
				manifest.max_hc_low_rank = mtp.hc_head.low_rank;
		} else if (rc != -ENOENT) {
			return rc;
		}
	}

	const bool blk_has_attn = store.find_tensor(blk_pfx + "attn_q.weight") != nullptr ||
	                          store.find_tensor(blk_pfx + "attn_kv_a_mqa.weight") != nullptr;
	const std::string layer_pfx = blk_has_attn ? blk_pfx : std::string("nextn.");
	int rc = resolve_layer_weights(store, cfg, cfg.mtp_layer_idx(), layer_pfx,
	                               /*is_mtp_layer=*/true, /*experts_only=*/false, 0u,
	                               cfg.n_experts, mtp.layer, manifest);
	if (rc != 0)
		return rc;

	const bool mtp_uses_mhc = cfg.has_mhc() && mtp.layer.hc_attn.valid;
	const bool per_stream_eh =
		(mtp_uses_mhc && e_dim == cfg.d_model && h_dim == cfg.residual_dim() &&
	         eh->dims[0] == 2u * static_cast<uint64_t>(cfg.d_model) &&
	         eh->dims[1] == cfg.d_model);
	if ((!per_stream_eh && eh->dims[0] != static_cast<uint64_t>(e_dim) + h_dim &&
	     eh->dims[0] != 2u * static_cast<uint64_t>(cfg.residual_dim())) ||
	    (eh->dims[1] != cfg.d_model && eh->dims[1] != cfg.residual_dim()))
		return -EINVAL;
	if (validate_weight_matrix(eh, eh->dims[0], eh->dims[1]) != 0)
		return -EINVAL;

	mtp.present = true;
	mtp.enorm_dim = e_dim;
	mtp.hnorm_dim = h_dim;
	mtp.eh_proj = eh;
	mtp.enorm = en;
	mtp.hnorm = hn;
	mtp.shared_head_norm = shn;
	return 0;
}

} /* namespace cinder::manifest_detail */
