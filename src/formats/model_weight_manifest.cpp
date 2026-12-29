/*
 * Cinder: engine/model_weight_manifest.cpp
 *
 * Zero-GPU-dependency weight resolution, alias fallback, fused-tensor split
 * detection, and shape validation shared across CpuRefBackend, MetalBackend,
 * and HipBackend.
 */

#include "formats/model_weight_manifest.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <string>

namespace cinder {
namespace {

const TensorView *find_tensor_any(const ModelStore &store,
				  const std::string &prefix,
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

int resolve_mhc_block(const ModelStore &store,
		      const ModelConfig &cfg,
		      const std::string &blk_pfx,
		      const std::string &hc_pfx,
		      bool require_inject,
		      MhcWeightManifest &out)
{
	out = MhcWeightManifest{};
	const std::string p = blk_pfx + hc_pfx;
	const TensorView *norm_tv = store.find_tensor(p + "norm.weight");
	const TensorView *di_tv   = store.find_tensor(p + "down_inject.weight");
	const TensorView *dn_tv   = store.find_tensor(p + "down.weight");
	const TensorView *up_tv   = store.find_tensor(p + "up.weight");
	const TensorView *in_tv   = store.find_tensor(p + "inject.weight");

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
		if (validate_weight_matrix(di_tv, res_d, static_cast<uint64_t>(lr) + cfg.hc_mult) != 0)
			return -EINVAL;
		out.is_fused    = true;
		out.has_inject  = true;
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
		out.is_fused   = false;
		out.has_inject = (in_tv != nullptr);
		out.down       = dn_tv;
		out.inject     = in_tv;
	}

	if (lr == 0u || validate_weight_matrix(up_tv, lr, res_d) != 0)
		return -EINVAL;

	out.norm     = norm_tv;
	out.up       = up_tv;
	out.low_rank = lr;
	out.valid    = true;
	return 0;
}

/*
 * DeepSeek-family Multi-head Latent Attention projections. Queries are LoRA-factored
 * (q_a -> q_a_norm -> q_b) when cfg.mla.q_lora_rank > 0, else a direct q projection; keys and
 * values come from kv_a ([kv_lora_rank | rope] rows) expanded per head by kv_b, which current
 * GGUFs may ship pre-split per head as k_b / v_b (3D tensors, one slice per head).
 */
int resolve_mla_attention(const ModelStore &store,
			  const ModelConfig &cfg,
			  const std::string &pfx,
			  MlaAttnWeightManifest &out)
{
	out = MlaAttnWeightManifest{};
	const MlaParams &m = cfg.mla;
	if (cfg.n_heads == 0u || m.kv_lora_rank == 0u || m.qk_nope_head_dim == 0u || m.v_head_dim == 0u)
		return -EINVAL;

	const uint64_t heads   = cfg.n_heads;
	const uint64_t q_dim   = heads * m.qk_head_dim();
	const uint64_t kv_rows = m.kv_row_elems();
	const uint64_t kvb_out = heads * (static_cast<uint64_t>(m.qk_nope_head_dim) + m.v_head_dim);
	const uint64_t o_in    = heads * m.v_head_dim;

	out.has_q_lora = (m.q_lora_rank > 0u);
	if (out.has_q_lora) {
		const TensorView *qa  = store.find_tensor(pfx + "attn_q_a.weight");
		const TensorView *qan = store.find_tensor(pfx + "attn_q_a_norm.weight");
		const TensorView *qb  = store.find_tensor(pfx + "attn_q_b.weight");
		if (!qa || !qan || !qb)
			return -ENOENT;
		if (validate_weight_matrix(qa, cfg.d_model, m.q_lora_rank) != 0 ||
		    validate_f32_vector_tensor(qan, m.q_lora_rank) != 0 ||
		    validate_weight_matrix(qb, m.q_lora_rank, q_dim) != 0)
			return -EINVAL;
		out.q_a      = qa;
		out.q_a_norm = qan;
		out.q_b      = qb;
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

	const TensorView *kva  = store.find_tensor(pfx + "attn_kv_a_mqa.weight");
	const TensorView *kvan = store.find_tensor(pfx + "attn_kv_a_norm.weight");
	const TensorView *kvb  = store.find_tensor(pfx + "attn_kv_b.weight");
	const TensorView *kb   = store.find_tensor(pfx + "attn_k_b.weight");
	const TensorView *vb   = store.find_tensor(pfx + "attn_v_b.weight");
	const TensorView *wo   = store.find_tensor(pfx + "attn_output.weight");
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
		out.k_b        = kb;
		out.v_b        = vb;
	}
	out.kv_a      = kva;
	out.kv_a_norm = kvan;
	out.output    = wo;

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
int resolve_glm5_hc_block(const ModelStore &store,
			  const ModelConfig &cfg,
			  const std::string &blk_pfx,
			  const char *site,
			  Glm5HcWeightManifest &out)
{
	out = Glm5HcWeightManifest{};
	const std::string p = blk_pfx + "hc_" + site + "_";
	const TensorView *fn    = store.find_tensor(p + "fn");
	const TensorView *base  = store.find_tensor(p + "base");
	const TensorView *scale = store.find_tensor(p + "scale");
	if (!fn || !base || !scale)
		return -ENOENT;
	const uint64_t hc   = cfg.hc_mult;
	const uint64_t rows = (2u + hc) * hc;
	if (hc < 2u || validate_weight_matrix(fn, hc * cfg.d_model, rows) != 0 ||
	    validate_f32_vector_tensor(base, rows) != 0 || validate_f32_vector_tensor(scale, 3u) != 0)
		return -EINVAL;
	out.fn    = fn;
	out.base  = base;
	out.scale = scale;
	out.valid = true;
	return 0;
}

/*
 * Kimi Delta Attention projections of a GLM-5.3 linear-attention layer. q / k / v reuse the generic
 * attention names; the causal convolutions are three tensors or one fused q | k | v tensor.
 */
int resolve_kda_attention(const ModelStore &store,
			  const ModelConfig &cfg,
			  const std::string &pfx,
			  KdaAttnWeightManifest &out)
{
	out = KdaAttnWeightManifest{};
	const KdaParams &kp = cfg.glm5.kda;
	if (kp.num_heads == 0u || kp.head_dim == 0u || kp.conv_kernel == 0u)
		return -EINVAL;
	const uint64_t W = kp.width(), hd = kp.head_dim;

	const TensorView *q    = store.find_tensor(pfx + "attn_q.weight");
	const TensorView *k    = store.find_tensor(pfx + "attn_k.weight");
	const TensorView *v    = store.find_tensor(pfx + "attn_v.weight");
	const TensorView *f_a  = store.find_tensor(pfx + "kda_f_a.weight");
	const TensorView *f_b  = store.find_tensor(pfx + "kda_f_b.weight");
	const TensorView *g_a  = store.find_tensor(pfx + "kda_g_a.weight");
	const TensorView *g_b  = store.find_tensor(pfx + "kda_g_b.weight");
	const TensorView *b    = store.find_tensor(pfx + "kda_b.weight");
	const TensorView *a_log = store.find_tensor(pfx + "kda_a_log");
	const TensorView *dt    = store.find_tensor(pfx + "kda_dt.bias");
	const TensorView *onorm = store.find_tensor(pfx + "kda_o_norm.weight");
	const TensorView *wo    = store.find_tensor(pfx + "attn_output.weight");
	if (!q || !k || !v || !f_a || !f_b || !g_a || !g_b || !b || !a_log || !dt || !onorm || !wo)
		return -ENOENT;
	if (validate_weight_matrix(q, cfg.d_model, W) != 0 || validate_weight_matrix(k, cfg.d_model, W) != 0 ||
	    validate_weight_matrix(v, cfg.d_model, W) != 0 || validate_weight_matrix(f_a, cfg.d_model, hd) != 0 ||
	    validate_weight_matrix(f_b, hd, W) != 0 || validate_weight_matrix(g_a, cfg.d_model, hd) != 0 ||
	    validate_weight_matrix(g_b, hd, W) != 0 || validate_weight_matrix(b, cfg.d_model, kp.num_heads) != 0 ||
	    validate_weight_matrix(wo, W, cfg.d_model) != 0)
		return -EINVAL;
	if (validate_f32_vector_tensor(a_log, kp.num_heads) != 0 || validate_f32_vector_tensor(dt, W) != 0 ||
	    validate_f32_vector_tensor(onorm, hd) != 0)
		return -EINVAL;

	const TensorView *fused = store.find_tensor(pfx + "kda_conv1d.weight");
	const TensorView *qc    = store.find_tensor(pfx + "kda_q_conv1d.weight");
	const TensorView *kc    = store.find_tensor(pfx + "kda_k_conv1d.weight");
	const TensorView *vc    = store.find_tensor(pfx + "kda_v_conv1d.weight");
	if (fused) {
		if (validate_conv1d_tensor_shape(fused, kp.conv_kernel, static_cast<uint32_t>(3u * W)) != 0)
			return -EINVAL;
		out.fused_conv = true;
		out.conv       = fused;
	} else {
		if (!qc || !kc || !vc)
			return -ENOENT;
		if (validate_conv1d_tensor_shape(qc, kp.conv_kernel, static_cast<uint32_t>(W)) != 0 ||
		    validate_conv1d_tensor_shape(kc, kp.conv_kernel, static_cast<uint32_t>(W)) != 0 ||
		    validate_conv1d_tensor_shape(vc, kp.conv_kernel, static_cast<uint32_t>(W)) != 0)
			return -EINVAL;
		out.q_conv = qc;
		out.k_conv = kc;
		out.v_conv = vc;
	}
	out.q       = q;
	out.k       = k;
	out.v       = v;
	out.f_a     = f_a;
	out.f_b     = f_b;
	out.g_a     = g_a;
	out.g_b     = g_b;
	out.b       = b;
	out.a_log   = a_log;
	out.dt_bias = dt;
	out.o_norm  = onorm;
	out.output  = wo;
	out.present = true;
	return 0;
}

/* GLM-5.3 DeepSeek Sparse Attention indexer: query / key projections, key LayerNorm, key-pool parameters. */
int resolve_dsa_indexer(const ModelStore &store,
			const ModelConfig &cfg,
			const std::string &pfx,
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
	const TensorView *wk   = store.find_tensor(pfx + "indexer.wk.weight");
	const TensorView *wp   = store.find_tensor(pfx + "indexer.weights_proj.weight");
	const TensorView *kn   = store.find_tensor(pfx + "indexer.k_norm.weight");
	const TensorView *knb  = store.find_tensor(pfx + "indexer.k_norm.bias");
	const TensorView *ape  = find_tensor_any(store, pfx, {"indexer.index_kpool_compress_ape"});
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
	if (validate_weight_matrix(wq_b, cfg.mla.q_lora_rank, static_cast<uint64_t>(dp.n_heads) * hd) != 0 ||
	    validate_weight_matrix(wk, cfg.d_model, hd) != 0 ||
	    validate_weight_matrix(wp, cfg.d_model, dp.n_heads) != 0 ||
	    (gate && validate_weight_matrix(gate, cfg.d_model, hd) != 0))
		return -EINVAL;
	if (validate_f32_vector_tensor(kn, hd) != 0 || (knb && validate_f32_vector_tensor(knb, hd) != 0))
		return -EINVAL;
	if (ape && (validate_f32_vector_tensor(ape, static_cast<uint64_t>(dp.kpool) * hd) != 0 || ape->ndims != 2u ||
		    ape->dims[0] != hd || ape->dims[1] != dp.kpool))
		return -EINVAL;

	out.wq_b         = wq_b;
	out.wk           = wk;
	out.weights_proj = wp;
	out.k_norm       = kn;
	out.k_norm_bias  = knb;
	out.pool_ape     = ape;
	out.pool_gate    = gate;
	out.present      = true;
	return 0;
}

int resolve_moe_weights(const ModelStore &store,
			const ModelConfig &cfg,
			const std::string &pfx,
			bool experts_only,
			uint32_t exp_start,
			uint32_t exp_end,
			MoeWeightManifest &out,
			ModelWeightManifest &manifest)
{
	if (cfg.n_experts == 0u || cfg.n_experts_used == 0u || cfg.n_experts_used > cfg.n_experts)
		return -EINVAL;
	if (cfg.uses_noaux_tc_router() && cfg.n_experts > 1024u)
		return -EINVAL;

	out = MoeWeightManifest{};
	out.present   = true;
	out.exp_start = exp_start;
	out.exp_end   = exp_end;
	manifest.has_any_moe = true;

	if (!experts_only) {
		const TensorView *router = store.find_tensor(pfx + "ffn_gate_inp.weight");
		if (!router)
			return -ENOENT;
		if (validate_weight_matrix(router, cfg.d_model, cfg.n_experts) != 0)
			return -EINVAL;
		out.router = router;
	}

	/* DeepSeek / MiniMax-M2 noaux_tc: per-expert score correction added to the routing scores of the selection only. */
	if (!experts_only && cfg.uses_noaux_tc_router()) {
		if (const TensorView *rb = store.find_tensor(pfx + "exp_probs_b.bias")) {
			if (validate_f32_vector_tensor(rb, cfg.n_experts) != 0)
				return -EINVAL;
			out.router_bias = rb;
		} else if (cfg.has_router_bias) {
			return -ENOENT;
		}
	} else if (!experts_only && cfg.moe_router_bias_pre_gate) {
		if (const TensorView *rb = store.find_tensor(pfx + "ffn_gate_inp.bias")) {
			if (validate_f32_vector_tensor(rb, cfg.n_experts) != 0)
				return -EINVAL;
			out.router_bias = rb;
		}
	}

	if (!experts_only && cfg.moe_router_rms_scale) {
		const TensorView *rs = store.find_tensor(pfx + "ffn_gate_inp.scale");
		const TensorView *pes = find_tensor_any(
			store, pfx, {"ffn_down_exps.scale", "ffn_gate_inp.per_expert_scale"});
		if (!rs || !pes)
			return -ENOENT;
		if (validate_f32_vector_tensor(rs, cfg.d_model) != 0 ||
		    validate_f32_vector_tensor(pes, cfg.n_experts) != 0)
			return -EINVAL;
		out.router_scale = rs;
		out.per_expert_scale = pes;
	}
	if (!experts_only && cfg.moe_parallel_dense) {
		const TensorView *pre2 = find_tensor_any(
			store, pfx,
			{"pre_ffw_norm_2.weight", "ffn_pre_norm_2.weight", "ffn_norm_exps.weight"});
		const TensorView *post1 = find_tensor_any(
			store, pfx, {"post_ffw_norm_1.weight", "ffn_post_norm_1.weight"});
		const TensorView *post2 =
			find_tensor_any(store, pfx,
		                        {"post_ffw_norm_2.weight", "ffn_post_norm_2.weight",
		                         "ffn_post_norm_exps.weight"});
		if (!pre2 || !post1 || !post2)
			return -ENOENT;
		if (validate_f32_vector_tensor(pre2, cfg.d_model) != 0 ||
		    validate_f32_vector_tensor(post1, cfg.d_model) != 0 ||
		    validate_f32_vector_tensor(post2, cfg.d_model) != 0)
			return -EINVAL;
		out.ffn_pre_norm_2 = pre2;
		out.ffn_post_norm_1 = post1;
		out.ffn_post_norm_2 = post2;
	}

	/* Optional Nemotron-H latent MoE bottleneck projections (loaded on experts_only too so ExpertSplit stays [d_model]). */
	const TensorView *lat_down = store.find_tensor(pfx + "ffn_latent_down.weight");
	const TensorView *lat_up = store.find_tensor(pfx + "ffn_latent_up.weight");
	if (lat_down || lat_up || cfg.moe_latent_size > 0u) {
		if (!lat_down || !lat_up)
			return -ENOENT;
		uint32_t lat_d = cfg.moe_latent_size;
		if (lat_d == 0u && lat_down->ndims >= 2u &&
		    lat_down->dims[1] <= std::numeric_limits<uint32_t>::max())
			lat_d = static_cast<uint32_t>(lat_down->dims[1]);
		if (lat_d == 0u || validate_weight_matrix(lat_down, cfg.d_model, lat_d) != 0 ||
		    validate_weight_matrix(lat_up, lat_d, cfg.d_model) != 0)
			return -EINVAL;
		out.latent_dim = lat_d;
		out.latent_down = lat_down;
		out.latent_up = lat_up;
		if (const TensorView *ldb = store.find_tensor(pfx + "ffn_latent_down.bias")) {
			if (validate_f32_vector_tensor(ldb, lat_d) != 0)
				return -EINVAL;
			out.latent_down_bias = ldb;
		}
		if (const TensorView *lub = store.find_tensor(pfx + "ffn_latent_up.bias")) {
			if (validate_f32_vector_tensor(lub, cfg.d_model) != 0)
				return -EINVAL;
			out.latent_up_bias = lub;
		}
	}
	const uint32_t exp_in_dim = (out.latent_dim > 0u) ? out.latent_dim : cfg.d_model;
	const bool want_non_gated = ffn_activation_is_non_gated(cfg.moe_ffn_act);

	const TensorView *gu_exps = store.find_tensor(pfx + "ffn_gate_up_exps.weight");
	const TensorView *g_exps  = store.find_tensor(pfx + "ffn_gate_exps.weight");
	const TensorView *u_exps  = store.find_tensor(pfx + "ffn_up_exps.weight");
	const TensorView *d_exps  = store.find_tensor(pfx + "ffn_down_exps.weight");
	if (want_non_gated) {
		if (!d_exps || !u_exps)
			return -ENOENT;
	} else {
		if (!d_exps || (!gu_exps && (!g_exps || !u_exps)))
			return -ENOENT;
	}

	uint32_t d_ff_exp = cfg.d_ff_expert;
	if (d_ff_exp == 0u)
		d_ff_exp = static_cast<uint32_t>(d_exps->dims[0]);
	if (d_ff_exp == 0u)
		return -EINVAL;

	/* Fail fast with -ENOTSUP on transposed HF BF16 Llama 4 [E, in, out] expert layout. */
	if (d_exps->ndims >= 3u && d_ff_exp != exp_in_dim && d_exps->dims[0] == exp_in_dim &&
	    d_exps->dims[1] == d_ff_exp && d_exps->dims[2] == cfg.n_experts)
		return -ENOTSUP;
	if (!want_non_gated && gu_exps && gu_exps->ndims >= 3u &&
	    exp_in_dim != 2u * static_cast<uint64_t>(d_ff_exp) &&
	    gu_exps->dims[0] == 2u * static_cast<uint64_t>(d_ff_exp) &&
	    gu_exps->dims[1] == exp_in_dim && gu_exps->dims[2] == cfg.n_experts)
		return -ENOTSUP;

	if (validate_weight_expert(d_exps, d_ff_exp, exp_in_dim, cfg.n_experts) != 0)
		return -EINVAL;

	if (want_non_gated) {
		if (validate_weight_expert(u_exps, exp_in_dim, d_ff_exp, cfg.n_experts) != 0)
			return -EINVAL;
		out.non_gated = true;
		out.fused_gate_up = false;
		out.up_exps = u_exps;
	} else if (gu_exps) {
		if (validate_weight_expert(gu_exps, exp_in_dim,
		                           2u * static_cast<uint64_t>(d_ff_exp),
		                           cfg.n_experts) != 0)
			return -EINVAL;
		out.fused_gate_up = true;
		out.gate_up_exps  = gu_exps;
	} else {
		if (validate_weight_expert(g_exps, exp_in_dim, d_ff_exp, cfg.n_experts) != 0 ||
		    validate_weight_expert(u_exps, exp_in_dim, d_ff_exp, cfg.n_experts) != 0)
			return -EINVAL;
		out.fused_gate_up = false;
		out.gate_exps     = g_exps;
		out.up_exps       = u_exps;
	}
	out.down_exps   = d_exps;
	out.d_ff_expert = d_ff_exp;

	if (out.fused_gate_up) {
		if (const TensorView *bg = store.find_tensor(pfx + "ffn_gate_up_exps.bias")) {
			if (validate_expert_bias_tensor(bg, 2u * static_cast<uint64_t>(d_ff_exp),
			                                cfg.n_experts) != 0)
				return -EINVAL;
			out.gate_up_exps_bias = bg;
		}
	} else {
		if (!out.non_gated) {
			if (const TensorView *bg = store.find_tensor(pfx + "ffn_gate_exps.bias")) {
				if (validate_expert_bias_tensor(bg, d_ff_exp, cfg.n_experts) != 0)
					return -EINVAL;
				out.gate_exps_bias = bg;
			}
		}
		if (const TensorView *bu = store.find_tensor(pfx + "ffn_up_exps.bias")) {
			if (validate_expert_bias_tensor(bu, d_ff_exp, cfg.n_experts) != 0)
				return -EINVAL;
			out.up_exps_bias = bu;
		}
	}
	if (const TensorView *bd = store.find_tensor(pfx + "ffn_down_exps.bias")) {
		if (validate_expert_bias_tensor(bd, exp_in_dim, cfg.n_experts) != 0)
			return -EINVAL;
		out.down_exps_bias = bd;
	}

	if (!experts_only) {
		const TensorView *sg  = store.find_tensor(pfx + "ffn_gate_shexp.weight");
		const TensorView *su  = store.find_tensor(pfx + "ffn_up_shexp.weight");
		const TensorView *sgu = store.find_tensor(pfx + "ffn_gate_up_shexp.weight");
		const TensorView *sd  = store.find_tensor(pfx + "ffn_down_shexp.weight");
		const bool have_sh_non_gated = (want_non_gated && sd && su && !sg && !sgu);
		const bool have_sh_gated = (!want_non_gated && sd && ((sg && su) || sgu));
		if (have_sh_non_gated || have_sh_gated) {
			const uint32_t d_sh = (cfg.d_ff_shared > 0u)
						      ? cfg.d_ff_shared
						      : static_cast<uint32_t>(sd->dims[0]);
			if (d_sh == 0u)
				return -EINVAL;
			if (have_sh_non_gated) {
				if (validate_weight_matrix(su, cfg.d_model, d_sh) != 0)
					return -EINVAL;
				out.shared_non_gated = true;
				out.shared_fused_gate_up = false;
				out.shared_up = su;
			} else if (sgu && (!sg || !su)) {
				if (validate_weight_matrix(sgu, cfg.d_model,
							   2u * static_cast<uint64_t>(d_sh)) != 0)
					return -EINVAL;
				out.shared_fused_gate_up = true;
				out.shared_gate_up       = sgu;
			} else {
				if (validate_weight_matrix(sg, cfg.d_model, d_sh) != 0 ||
				    validate_weight_matrix(su, cfg.d_model, d_sh) != 0)
					return -EINVAL;
				out.shared_fused_gate_up = false;
				out.shared_gate          = sg;
				out.shared_up            = su;
			}
			if (validate_weight_matrix(sd, d_sh, cfg.d_model) != 0)
				return -EINVAL;
			out.shared_down = sd;
			if (const TensorView *sginp = store.find_tensor(pfx + "ffn_gate_inp_shexp.weight")) {
				if (validate_f32_vector_tensor(sginp, cfg.d_model) != 0)
					return -EINVAL;
				out.shared_gate_inp = sginp;
			}
			out.has_shared_expert = true;
			out.d_ff_shared       = d_sh;
			manifest.has_any_shexp = true;
			if (d_sh > manifest.max_d_ff_shared)
				manifest.max_d_ff_shared = d_sh;
		} else if (sg || su || sgu || sd || cfg.has_shared_expert) {
			/* Partial shared-expert tensors or config-promised shared expert missing */
			if (sg || su || sgu || sd)
				return -ENOENT;
			if ((cfg.uses_mla() || cfg.is_nemotron_h()) && cfg.has_shared_expert)
				return -ENOENT;
		}
	}

	return 0;
}

int resolve_layer_weights(const ModelStore &store,
			  const ModelConfig &cfg,
			  uint32_t layer_index,
			  const std::string &pfx,
			  bool is_mtp_layer,
			  bool experts_only,
			  uint32_t exp_start,
			  uint32_t exp_end,
			  LayerWeightManifest &lw,
			  ModelWeightManifest &manifest)
{
	lw = LayerWeightManifest{};
	lw.layer_index  = layer_index;
	lw.kind         = is_mtp_layer ? (cfg.is_glm5() ? LayerKind::DsaMla : LayerKind::FullAttention)
					 : cfg.layer_kind(layer_index);
	lw.experts_only = experts_only;

	if (experts_only) {
		if (!cfg.is_moe())
			return -EINVAL;
		/* Non-MoE layers (leading dense, interleaved dense, or Nemotron-H Mamba/Attn/MLP) hold no experts. */
		if ((cfg.single_sublayer_blocks && lw.kind != LayerKind::MoeOnly) ||
		    (!cfg.layer_is_moe.empty() && !cfg.is_moe_layer(layer_index)) ||
		    (!store.find_tensor(pfx + "ffn_gate_inp.weight") &&
		     (store.find_tensor(pfx + "ffn_gate.weight") ||
		      store.find_tensor(pfx + "ffn_gate_up.weight") ||
		      store.find_tensor(pfx + "ffn_down.weight")))) {
			return 0;
		}
		return resolve_moe_weights(store, cfg, pfx, true, exp_start, exp_end,
					   lw.moe, manifest);
	}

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
		const TensorView *pk = find_tensor_any(store, pfx, {
			"ple_key.weight", "ple_k.weight", "ple_key_proj.weight",
		});
		const TensorView *pv = find_tensor_any(store, pfx, {
			"ple_value.weight", "ple_v.weight", "ple_value_proj.weight",
		});
		const TensorView *pc = find_tensor_any(store, pfx, {
			"ple_conv1d.weight", "ple_conv.weight",
		});
		if (pk || pv) {
			if (!pk || !pv)
				return -ENOENT;
			const uint64_t emb_dim = static_cast<uint64_t>(cfg.ple_n_heads) * cfg.ple_head_dim;
			if (emb_dim == 0u)
				return -EINVAL;
			const uint32_t k_streams = (pk->dims[1] == cfg.residual_dim()) ? cfg.hc_mult : 1u;
			if (validate_weight_matrix(pk, emb_dim,
						   static_cast<uint64_t>(k_streams) * cfg.d_model) != 0 ||
			    validate_weight_matrix(pv, emb_dim, cfg.d_model) != 0)
				return -EINVAL;

			lw.ple.key         = pk;
			lw.ple.value       = pv;
			lw.ple.key_streams = k_streams;

			if (const TensorView *pkn = find_tensor_any(store, pfx, {
				"ple_norm_key.weight", "ple_key_norm.weight", "ple_k_norm.weight",
			})) {
				const uint64_t ne = pkn->nelements();
				if (!ggml_type_supported(pkn->type) ||
				    (ne != cfg.d_model && ne != cfg.residual_dim()))
					return -EINVAL;
				lw.ple.key_norm            = pkn;
				lw.ple.key_norm_per_stream = (ne == cfg.residual_dim() && cfg.hc_mult > 1u);
			}
			if (const TensorView *phn = find_tensor_any(store, pfx, {
				"ple_norm_query.weight", "ple_hidden_norm.weight",
				"ple_q_norm.weight", "ple_query_norm.weight", "ple_norm.weight",
			})) {
				const uint64_t ne = phn->nelements();
				if (!ggml_type_supported(phn->type) ||
				    (ne != cfg.d_model && ne != cfg.residual_dim()))
					return -EINVAL;
				lw.ple.hidden_norm            = phn;
				lw.ple.hidden_norm_per_stream = (ne == cfg.residual_dim() && cfg.hc_mult > 1u);
			}
			if (const TensorView *pcn = find_tensor_any(store, pfx, {
				"ple_norm_conv.weight", "ple_conv_norm.weight",
			})) {
				const uint64_t ne = pcn->nelements();
				if (!ggml_type_supported(pcn->type) ||
				    (ne != cfg.d_model && ne != cfg.residual_dim()))
					return -EINVAL;
				lw.ple.conv_norm            = pcn;
				lw.ple.conv_norm_per_stream = (ne == cfg.residual_dim() && cfg.hc_mult > 1u);
			}
			if (pc && cfg.ple_conv_kernel > 0u) {
				const uint64_t ne = pc->nelements();
				const uint32_t ch = static_cast<uint32_t>(ne / cfg.ple_conv_kernel);
				const uint32_t c_streams = (ch == cfg.residual_dim()) ? cfg.hc_mult : 1u;
				if (validate_conv1d_tensor_shape(pc, cfg.ple_conv_kernel,
								 c_streams * cfg.d_model) != 0)
					return -EINVAL;
				lw.ple.conv1d       = pc;
				lw.ple.conv_streams = c_streams;
			}
			for (size_t pi = 0u; pi < cfg.ple_layers.size(); pi++) {
				if (cfg.ple_layers[pi] == layer_index) {
					lw.ple.ple_layer_idx = static_cast<uint32_t>(pi);
					break;
				}
			}
			lw.ple.present       = true;
			manifest.has_any_ple = true;
		}
	}

	/* Attention vs LinearAttention (Gated DeltaNet / Kimi Delta Attention) */
	if (cfg.is_glm5() && lw.kind == LayerKind::KdaLinearAttention) {
		manifest.has_any_kda = true;
		const int krc = resolve_kda_attention(store, cfg, pfx, lw.kda_attn);
		if (krc != 0)
			return krc;
	} else if (cfg.uses_mla()) {
		manifest.has_any_full = true;
		manifest.has_any_mla  = true;
		const int mrc = resolve_mla_attention(store, cfg, pfx, lw.mla_attn);
		if (mrc != 0)
			return mrc;
		if (cfg.is_glm5()) {
			manifest.has_any_dsa = true;
			const int drc = resolve_dsa_indexer(store, cfg, pfx, lw.dsa_indexer);
			if (drc != 0)
				return drc;
		}
	} else if (lw.kind == LayerKind::FullAttention) {
		manifest.has_any_full = true;
		const uint32_t layer_hd =
			is_mtp_layer ? cfg.head_dim : cfg.head_dim_for_layer(layer_index);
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
		auto validate_qk_norm = [](const TensorView *tv, uint32_t n_h, uint32_t hd,
		                           bool full_dim, bool per_head_ln) -> int {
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
			const TensorView *iqk = find_tensor_any(store, pfx, {
				"indexer.qk_proj.weight", "indexer.index_qk_proj.weight",
			});
			const TensorView *iq = find_tensor_any(store, pfx, {
				"indexer.q_proj.weight", "index_q.weight", "indexer_q.weight",
				"attn_index_q.weight", "attn_indexer_q.weight", "qsa_index_q.weight",
			});
			const TensorView *ik = find_tensor_any(store, pfx, {
				"indexer.k_proj.weight", "index_k.weight", "indexer_k.weight",
				"attn_index_k.weight", "attn_indexer_k.weight", "qsa_index_k.weight",
			});
			if (iqk || iq || ik) {
				const uint64_t idx_q_out = static_cast<uint64_t>(cfg.indexer_n_heads) *
							   cfg.indexer_head_dim;
				if (iqk) {
					if (validate_weight_matrix(iqk, cfg.d_model,
								   idx_q_out + cfg.indexer_head_dim) != 0)
						return -EINVAL;
					lw.full_attn.qsa.fused_qk = true;
					lw.full_attn.qsa.idx_qk   = iqk;
				} else {
					if (!iq || !ik)
						return -ENOENT;
					if (validate_weight_matrix(iq, cfg.d_model, idx_q_out) != 0 ||
					    validate_weight_matrix(ik, cfg.d_model, cfg.indexer_head_dim) != 0)
						return -EINVAL;
					lw.full_attn.qsa.fused_qk = false;
					lw.full_attn.qsa.idx_q    = iq;
					lw.full_attn.qsa.idx_k    = ik;
				}
				const TensorView *iqn = find_tensor_any(store, pfx, {
					"indexer.q_norm.weight", "index_q_norm.weight", "indexer_q_norm.weight",
					"attn_index_q_norm.weight", "attn_indexer_q_norm.weight", "qsa_index_q_norm.weight",
				});
				const TensorView *ikn = find_tensor_any(store, pfx, {
					"indexer.k_norm.weight", "index_k_norm.weight", "indexer_k_norm.weight",
					"attn_index_k_norm.weight", "attn_indexer_k_norm.weight", "qsa_index_k_norm.weight",
				});
				if (iqn && validate_f32_vector_tensor(iqn, cfg.indexer_head_dim) != 0)
					return -EINVAL;
				if (ikn && validate_f32_vector_tensor(ikn, cfg.indexer_head_dim) != 0)
					return -EINVAL;

				lw.full_attn.qsa.present    = true;
				lw.full_attn.qsa.kpool      = kpool;
				lw.full_attn.qsa.idx_q_norm = iqn;
				lw.full_attn.qsa.idx_k_norm = ikn;
				manifest.has_any_qsa        = true;
				if (manifest.min_qsa_kpool == 0u || kpool < manifest.min_qsa_kpool)
					manifest.min_qsa_kpool = kpool;
			}
		}
	} else if (lw.kind == LayerKind::Mamba2) {
		manifest.has_any_mamba2 = true;
		if (cfg.ssm_key_heads == 0u || cfg.ssm_val_heads == 0u || cfg.ssm_key_dim == 0u ||
		    cfg.ssm_val_dim == 0u || cfg.ssm_conv_kernel == 0u)
			return -EINVAL;
		if ((cfg.ssm_val_heads % cfg.ssm_key_heads) != 0u)
			return -EINVAL;
		const uint64_t expect_inner =
			static_cast<uint64_t>(cfg.ssm_val_heads) * cfg.ssm_val_dim;
		const uint64_t expect_conv =
			expect_inner +
			2u * static_cast<uint64_t>(cfg.ssm_key_heads) * cfg.ssm_key_dim;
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
	} else if (lw.kind == LayerKind::ShortConv) {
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
	} else if (layer_kind_is_ffn_only(lw.kind)) {
		/* Nemotron-H MlpOnly / MoeOnly: no attention or recurrent mixer sublayer. */
	} else {
		manifest.has_any_linear = true;
		if (cfg.ssm_key_heads == 0u || cfg.ssm_val_heads == 0u ||
		    cfg.ssm_key_dim == 0u || cfg.ssm_val_dim == 0u ||
		    cfg.ssm_conv_kernel == 0u)
			return -EINVAL;
		const uint64_t expect_qkv =
			2u * static_cast<uint64_t>(cfg.ssm_key_heads) * cfg.ssm_key_dim +
			static_cast<uint64_t>(cfg.ssm_val_heads) * cfg.ssm_val_dim;
		const uint64_t expect_inner =
			static_cast<uint64_t>(cfg.ssm_val_heads) * cfg.ssm_val_dim;
		if (cfg.ssm_qkv_dim != expect_qkv || cfg.ssm_inner_dim != expect_inner)
			return -EINVAL;

		const TensorView *qkvz  = store.find_tensor(pfx + "attn_qkvz.weight");
		const TensorView *qkv   = store.find_tensor(pfx + "attn_qkv.weight");
		const TensorView *gate  = store.find_tensor(pfx + "attn_gate.weight");
		const TensorView *ba    = store.find_tensor(pfx + "ssm_ba.weight");
		const TensorView *alpha = store.find_tensor(pfx + "ssm_alpha.weight");
		const TensorView *beta  = store.find_tensor(pfx + "ssm_beta.weight");
		const TensorView *dt_b  = store.find_tensor(pfx + "ssm_dt.bias");
		const TensorView *ssm_a = store.find_tensor(pfx + "ssm_a");
		const TensorView *conv  = store.find_tensor(pfx + "ssm_conv1d.weight");
		const TensorView *snorm = store.find_tensor(pfx + "ssm_norm.weight");
		const TensorView *sout  = store.find_tensor(pfx + "ssm_out.weight");

		if ((!qkvz && (!qkv || !gate)) || (!ba && (!alpha || !beta)) ||
		    !dt_b || !ssm_a || !conv || !snorm || !sout)
			return -ENOENT;

		if (qkvz) {
			if (validate_weight_matrix(qkvz, cfg.d_model,
						   static_cast<uint64_t>(cfg.ssm_qkv_dim) +
							   cfg.ssm_inner_dim) != 0)
				return -EINVAL;
			lw.linear_attn.fused_qkvz = true;
			lw.linear_attn.qkvz       = qkvz;
		} else {
			if (validate_weight_matrix(qkv, cfg.d_model, cfg.ssm_qkv_dim) != 0 ||
			    validate_weight_matrix(gate, cfg.d_model, cfg.ssm_inner_dim) != 0)
				return -EINVAL;
			lw.linear_attn.fused_qkvz = false;
			lw.linear_attn.qkv        = qkv;
			lw.linear_attn.gate       = gate;
		}

		if (ba) {
			if (validate_weight_matrix(ba, cfg.d_model,
						   2u * static_cast<uint64_t>(cfg.ssm_val_heads)) != 0)
				return -EINVAL;
			lw.linear_attn.fused_ba = true;
			lw.linear_attn.ba       = ba;
		} else {
			if (validate_weight_matrix(alpha, cfg.d_model, cfg.ssm_val_heads) != 0 ||
			    validate_weight_matrix(beta, cfg.d_model, cfg.ssm_val_heads) != 0)
				return -EINVAL;
			lw.linear_attn.fused_ba = false;
			lw.linear_attn.alpha    = alpha;
			lw.linear_attn.beta     = beta;
		}

		if (validate_weight_matrix(sout, cfg.ssm_inner_dim, cfg.d_model) != 0 ||
		    validate_f32_vector_tensor(dt_b, cfg.ssm_val_heads) != 0 ||
		    validate_f32_vector_tensor(ssm_a, cfg.ssm_val_heads) != 0 ||
		    validate_f32_vector_tensor(snorm, cfg.ssm_val_dim) != 0 ||
		    validate_conv1d_tensor_shape(conv, cfg.ssm_conv_kernel, cfg.ssm_qkv_dim) != 0)
			return -EINVAL;

		lw.linear_attn.dt_bias = dt_b;
		lw.linear_attn.ssm_a   = ssm_a;
		lw.linear_attn.conv1d  = conv;
		lw.linear_attn.norm    = snorm;
		lw.linear_attn.out     = sout;
	}

	/* Single-sublayer Mamba-2 / FullAttention blocks have no trailing FFN sublayer. */
	if (cfg.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind))
		return 0;

	/* FFN: MoE vs Dense SwiGLU / ReLU2 (or parallel Dense + MoE for Gemma 4 26B-A4B) */
	const bool layer_has_moe =
		cfg.single_sublayer_blocks
			? (lw.kind == LayerKind::MoeOnly)
			: (!cfg.layer_is_moe.empty()
	                           ? cfg.is_moe_layer(layer_index)
	                           : (cfg.is_moe() &&
	                              (store.find_tensor(pfx + "ffn_gate_inp.weight") != nullptr)));
	if (layer_has_moe) {
		int rc = resolve_moe_weights(store, cfg, pfx, false, exp_start, exp_end, lw.moe,
		                             manifest);
		if (rc != 0)
			return rc;
	}

	if (!layer_has_moe || cfg.moe_parallel_dense) {
		const TensorView *fgu = store.find_tensor(pfx + "ffn_gate_up.weight");
		const TensorView *fg = store.find_tensor(pfx + "ffn_gate.weight");
		const TensorView *fu = store.find_tensor(pfx + "ffn_up.weight");
		const TensorView *fd = store.find_tensor(pfx + "ffn_down.weight");
		if (!fd)
			return -ENOENT;

		const FfnActivation dense_act =
			cfg.is_bidirectional() ? cfg.encoder.ffn_act : cfg.ffn_act;
		const bool is_two_matrix_ffn = ffn_activation_is_non_gated(dense_act);
		uint32_t d_ff = is_mtp_layer ? cfg.d_ff : cfg.d_ff_for_layer(layer_index);
		/* llama.cpp phi3 and modern-bert GGUFs store fused gate+up as ffn_up.weight with 2 * d_ff rows. */
		const bool fu_is_fused_gate_up =
			(!fgu && !fg && fu && !is_two_matrix_ffn && d_ff > 0u && fu->ndims >= 2u &&
		         fu->dims[1] == 2u * static_cast<uint64_t>(d_ff));
		const TensorView *fused_gu = fgu ? fgu : (fu_is_fused_gate_up ? fu : nullptr);
		const char *fused_gu_bias_name = fgu ? "ffn_gate_up.bias" : "ffn_up.bias";
		if (fused_gu && (!fg || !fu || fu_is_fused_gate_up)) {
			if (d_ff == 0u && fused_gu->ndims >= 2u && (fused_gu->dims[1] % 2u) == 0u)
				d_ff = static_cast<uint32_t>(fused_gu->dims[1] / 2u);
			if (d_ff == 0u ||
			    validate_weight_matrix(fused_gu, cfg.d_model,
			                           2u * static_cast<uint64_t>(d_ff)) != 0 ||
			    validate_weight_matrix(fd, d_ff, cfg.d_model) != 0)
				return -EINVAL;
			lw.dense_ffn.gate_up = fused_gu;
			if (const TensorView *bgub = store.find_tensor(pfx + fused_gu_bias_name)) {
				if (validate_f32_vector_tensor(
					    bgub, 2u * static_cast<uint64_t>(d_ff)) != 0)
					return -EINVAL;
				lw.dense_ffn.gate_up_bias = bgub;
			}
		} else if (is_two_matrix_ffn && !fg) {
			if (!fu)
				return -ENOENT;
			if (d_ff == 0u && fu->ndims >= 2u)
				d_ff = static_cast<uint32_t>(fu->dims[1]);
			if (d_ff == 0u || validate_weight_matrix(fu, cfg.d_model, d_ff) != 0 ||
			    validate_weight_matrix(fd, d_ff, cfg.d_model) != 0)
				return -EINVAL;
			lw.dense_ffn.up = fu;
			if (const TensorView *fub = store.find_tensor(pfx + "ffn_up.bias")) {
				if (validate_f32_vector_tensor(fub, d_ff) != 0)
					return -EINVAL;
				lw.dense_ffn.up_bias = fub;
			}
		} else {
			if (!fg || !fu)
				return -ENOENT;
			if (d_ff == 0u && fg->ndims >= 2u)
				d_ff = static_cast<uint32_t>(fg->dims[1]);
			if (d_ff == 0u || validate_weight_matrix(fg, cfg.d_model, d_ff) != 0 ||
			    validate_weight_matrix(fu, cfg.d_model, d_ff) != 0 ||
			    validate_weight_matrix(fd, d_ff, cfg.d_model) != 0)
				return -EINVAL;
			lw.dense_ffn.gate = fg;
			lw.dense_ffn.up = fu;
			if (const TensorView *fgb = store.find_tensor(pfx + "ffn_gate.bias")) {
				if (validate_f32_vector_tensor(fgb, d_ff) != 0)
					return -EINVAL;
				lw.dense_ffn.gate_bias = fgb;
			}
			if (const TensorView *fub = store.find_tensor(pfx + "ffn_up.bias")) {
				if (validate_f32_vector_tensor(fub, d_ff) != 0)
					return -EINVAL;
				lw.dense_ffn.up_bias = fub;
			}
		}
		if (const TensorView *fdb = store.find_tensor(pfx + "ffn_down.bias")) {
			if (validate_f32_vector_tensor(fdb, cfg.d_model) != 0)
				return -EINVAL;
			lw.dense_ffn.down_bias = fdb;
		}

		lw.dense_ffn.d_ff = d_ff;
		lw.dense_ffn.down = fd;
		if (d_ff > manifest.max_d_ff)
			manifest.max_d_ff = d_ff;
	}

	/* Optional Gemma 4 per-layer stateless token PLE residual block */
	if (cfg.has_gemma4_ple() && !is_mtp_layer) {
		const TensorView *ig = store.find_tensor(pfx + "inp_gate.weight");
		const TensorView *pr = store.find_tensor(pfx + "proj.weight");
		const TensorView *pn = store.find_tensor(pfx + "post_norm.weight");
		if (!ig || !pr || !pn)
			return -ENOENT;
		if (validate_weight_matrix(ig, cfg.d_model, cfg.gemma4_ple_dim) != 0 ||
		    validate_weight_matrix(pr, cfg.gemma4_ple_dim, cfg.d_model) != 0 ||
		    validate_f32_vector_tensor(pn, cfg.d_model) != 0)
			return -EINVAL;
		lw.gemma4_ple.present = true;
		lw.gemma4_ple.inp_gate = ig;
		lw.gemma4_ple.proj = pr;
		lw.gemma4_ple.post_norm = pn;
	}

	/* Optional Gemma 3n per-layer AltUp residual mixer */
	if (cfg.has_altup() && !is_mtp_layer) {
		const uint64_t p = cfg.altup_num_inputs;
		const TensorView *cc = store.find_tensor(pfx + "altup_correct_coef.weight");
		const TensorView *pc = store.find_tensor(pfx + "altup_predict_coef.weight");
		const TensorView *rt = store.find_tensor(pfx + "altup_router.weight");
		const TensorView *rn = store.find_tensor(pfx + "altup_router_norm.weight");
		if (!cc || !pc || !rt || !rn)
			return -ENOENT;
		if (validate_weight_matrix(cc, p, p) != 0 ||
		    validate_weight_matrix(pc, p, p * p) != 0 ||
		    validate_weight_matrix(rt, cfg.d_model, p) != 0 ||
		    validate_f32_vector_tensor(rn, cfg.d_model) != 0)
			return -EINVAL;
		const TensorView *cs = nullptr;
		if (cfg.altup_correct_scale) {
			cs = find_tensor_any(store, pfx,
			                     {"altup_correct_scale.weight", "altup_correct_scale"});
			if (!cs)
				return -ENOENT;
			if (validate_f32_vector_tensor(cs, cfg.d_model) != 0)
				return -EINVAL;
		}
		lw.altup.present = true;
		lw.altup.correct_coef = cc;
		lw.altup.correct_scale = cs;
		lw.altup.predict_coef = pc;
		lw.altup.router = rt;
		lw.altup.router_norm = rn;
	}

	/* Optional Gemma 3n per-layer Laurel low-rank residual block */
	if (cfg.has_laurel() && !is_mtp_layer) {
		const TensorView *ll = store.find_tensor(pfx + "laurel_l.weight");
		const TensorView *lr = store.find_tensor(pfx + "laurel_r.weight");
		const TensorView *ln = store.find_tensor(pfx + "laurel_post_norm.weight");
		if (!ll || !lr || !ln)
			return -ENOENT;
		if (validate_weight_matrix(ll, cfg.d_model, cfg.laurel_rank) != 0 ||
		    validate_weight_matrix(lr, cfg.laurel_rank, cfg.d_model) != 0 ||
		    validate_f32_vector_tensor(ln, cfg.d_model) != 0)
			return -EINVAL;
		lw.laurel.present = true;
		lw.laurel.linear_left = ll;
		lw.laurel.linear_right = lr;
		lw.laurel.post_norm = ln;
	}

	/* Optional Gemma 4 per-layer output scalar [1] */
	if (const TensorView *los = find_tensor_any(
		    store, pfx, {"layer_output_scale.weight", "out_scale.weight"})) {
		if (validate_f32_vector_tensor(los, 1u) != 0)
			return -EINVAL;
		lw.layer_output_scale = los;
	}
	return 0;
}

int resolve_mtp_block(const ModelStore &store,
		      const ModelConfig &cfg,
		      MtpWeightManifest &mtp,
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

	uint32_t h_dim = (eh->dims[0] > e_dim) ? static_cast<uint32_t>(eh->dims[0] - e_dim) : cfg.d_model;
	if (hn) {
		const uint64_t ne = hn->nelements();
		if (!ggml_type_supported(hn->type) ||
		    (ne != cfg.d_model && ne != cfg.residual_dim()))
			return -EINVAL;
		h_dim = static_cast<uint32_t>(ne);
	}

	if (cfg.is_glm5()) {
		/* The GLM-5.3 MTP block mixes d_model-wide rows: [enorm(embed) | hnorm(h)] (2 * d_model) -> eh_proj -> d_model. */
		if (e_dim != cfg.d_model || h_dim != cfg.d_model || eh->dims[0] != 2u * static_cast<uint64_t>(cfg.d_model) ||
		    eh->dims[1] != cfg.d_model)
			return -EINVAL;
	}

	const TensorView *shn = store.find_tensor(blk_pfx + "nextn.shared_head_norm.weight");
	if (!shn)
		shn = find_tensor_any(store, "", {"nextn.shared_head_norm.weight", "mtp.shared_head_norm.weight"});
	if (shn && validate_f32_vector_tensor(shn, cfg.d_model) != 0)
		return -EINVAL;

	if (cfg.has_mhc() && cfg.mhc_variant == MhcVariant::Qwen4Exp) {
		int rc = resolve_mhc_block(store, cfg, blk_pfx, "nextn.hc_head_", false, mtp.hc_head);
		if (rc == -ENOENT)
			rc = resolve_mhc_block(store, cfg, "nextn.", "hc_head_", false, mtp.hc_head);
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
				       /*is_mtp_layer=*/true, /*experts_only=*/false,
				       0u, cfg.n_experts, mtp.layer, manifest);
	if (rc != 0)
		return rc;

	const bool mtp_uses_mhc = cfg.has_mhc() && mtp.layer.hc_attn.valid;
	const bool per_stream_eh = (mtp_uses_mhc &&
				    e_dim == cfg.d_model &&
				    h_dim == cfg.residual_dim() &&
				    eh->dims[0] == 2u * static_cast<uint64_t>(cfg.d_model) &&
				    eh->dims[1] == cfg.d_model);
	if ((!per_stream_eh &&
	     eh->dims[0] != static_cast<uint64_t>(e_dim) + h_dim &&
	     eh->dims[0] != 2u * static_cast<uint64_t>(cfg.residual_dim())) ||
	    (eh->dims[1] != cfg.d_model && eh->dims[1] != cfg.residual_dim()))
		return -EINVAL;
	if (validate_weight_matrix(eh, eh->dims[0], eh->dims[1]) != 0)
		return -EINVAL;

	mtp.present          = true;
	mtp.enorm_dim        = e_dim;
	mtp.hnorm_dim        = h_dim;
	mtp.eh_proj          = eh;
	mtp.enorm            = en;
	mtp.hnorm            = hn;
	mtp.shared_head_norm = shn;
	return 0;
}

} /* anonymous namespace */

TensorView slice_matrix_rows(const TensorView &mat, uint64_t row_off, uint64_t n_rows)
{
	TensorView sub{};
	if (slice_weight_rows(mat, row_off, n_rows, sub) == 0)
		return sub;
	return TensorView{};
}

int load_tensor_f32_from_store(const ModelStore *store,
			       const TensorView *tv,
			       std::vector<uint8_t> &scratch,
			       std::vector<float> &out)
{
	if (!tv)
		return -EINVAL;
	if (store) {
		std::vector<std::vector<uint8_t>> plane_scratch;
		WeightBundle wb{};
		int rc = store->materialize_bundle(*tv, plane_scratch, wb, nullptr);
		if (rc != 0)
			return rc;
		TensorView mv = *tv;
		mv.bundle = wb;
		if (wb.n_planes > 0u) {
			mv.data   = wb.planes[0].data;
			mv.nbytes = wb.planes[0].nbytes;
		}
		(void)scratch;
		return load_weight_f32(&mv, out);
	}
	return load_weight_f32(tv, out);
}

int load_conv1d_f32_from_store(const ModelStore *store,
			       const TensorView *conv,
			       uint32_t conv_k,
			       uint32_t channels,
			       std::vector<uint8_t> &scratch,
			       std::vector<float> &out)
{
	if (!conv || conv_k == 0u || channels == 0u)
		return -EINVAL;
	std::vector<float> conv_raw;
	int rc = load_tensor_f32_from_store(store, conv, scratch, conv_raw);
	if (rc != 0 || conv_raw.size() != static_cast<size_t>(conv_k) * channels)
		return -EINVAL;
	/* Collapse singleton axes: [C, 1, K] and [C, K, 1] checkpoint layouts reduce to [K, C] (innermost first). */
	uint64_t inner = conv->dims[0], outer = conv->dims[1];
	if (conv->ndims == 3u) {
		uint64_t d[3];
		uint32_t n = 0u;
		for (uint32_t i = 0u; i < 3u; i++) {
			if (conv->dims[i] != 1u)
				d[n++] = conv->dims[i];
		}
		if (n == 2u) {
			inner = d[0];
			outer = d[1];
		}
	}
	if (inner == conv_k) {
		out = std::move(conv_raw);
		return 0;
	}
	if (inner == channels && outer == conv_k) {
		out.resize(conv_raw.size());
		for (uint32_t c = 0u; c < channels; c++) {
			for (uint32_t m = 0u; m < conv_k; m++) {
				out[static_cast<size_t>(c) * conv_k + m] =
					conv_raw[static_cast<size_t>(m) * channels + c];
			}
		}
		return 0;
	}
	return -EINVAL;
}

int resolve_model_weights(const ModelStore &store,
			  const ModelConfig &cfg,
			  const WeightLoadPlan &plan,
			  ModelWeightManifest &out)
{
	out = ModelWeightManifest{};

	if (plan.layer_start > plan.layer_end || plan.layer_end > cfg.n_layers)
		return -EINVAL;
	if (cfg.d_model == 0u || cfg.vocab_size == 0u)
		return -EINVAL;
	if (cfg.qk_norm_full_dim && cfg.qk_norm_per_head_layernorm)
		return -EINVAL;
	if (!std::isfinite(cfg.logit_scale) || cfg.logit_scale < 0.0f)
		return -EINVAL;
	if (!std::isfinite(cfg.residual_scale) || cfg.residual_scale <= 0.0f)
		return -EINVAL;
	if (!std::isfinite(cfg.ssm_dt_min) || cfg.ssm_dt_min < 0.0f ||
	    (!std::isfinite(cfg.ssm_dt_max) && !std::isinf(cfg.ssm_dt_max)) ||
	    (cfg.ssm_dt_max > 0.0f && cfg.ssm_dt_max < cfg.ssm_dt_min))
		return -EINVAL;
	if (plan.slice.experts_only && !cfg.is_moe())
		return -EINVAL;
	if (cfg.has_altup()) {
		if (cfg.has_mhc() || cfg.altup_num_inputs < 2u ||
		    cfg.altup_num_inputs > ModelConfig::kMaxAltUpInputs ||
		    cfg.altup_active_idx >= cfg.altup_num_inputs)
			return -EINVAL;
		uint32_t res_dim_check = 0u;
		if (__builtin_mul_overflow(cfg.d_model, cfg.altup_num_inputs, &res_dim_check))
			return -EINVAL;
	}

	if (plan.slice.exp_end != std::numeric_limits<uint32_t>::max() &&
	    plan.slice.exp_start > plan.slice.exp_end)
		return -EINVAL;
	out.experts_only = plan.slice.experts_only;
	out.exp_start    = cfg.is_moe() ? std::min(plan.slice.exp_start, cfg.n_experts) : 0u;
	out.exp_end      = cfg.is_moe() ? std::min(plan.slice.exp_end, cfg.n_experts) : 0u;
	if (out.exp_start > out.exp_end)
		return -EINVAL;

	out.has_embed       = (!out.experts_only && (plan.load_embed || plan.slice.load_mtp));
	out.has_head        = (!out.experts_only && (plan.load_head  || plan.slice.load_mtp));
	out.max_hc_low_rank = cfg.hc_low_rank;

	/* Host mmap-backed lazy PLE embedding table */
	if (!out.experts_only && cfg.has_ple()) {
		bool owns_ple = false;
		for (uint32_t l = plan.layer_start; l < plan.layer_end; l++) {
			if (cfg.is_ple_layer(l)) {
				owns_ple = true;
				break;
			}
		}
		if (owns_ple) {
			const TensorView *ple_t = find_tensor_any(store, "", {
				"per_layer_token_embd.weight",
				"per_layer_tok_embd.weight",
			});
			static constexpr std::string_view kShardPfx = "per_layer_token_embd.shard.";
			static constexpr std::string_view kShardSuf = ".weight";
			uint32_t found_shards = 0u;
			uint32_t max_shard_id = 0u;
			bool     bad_shard_name = false;
			store.for_each_tensor([&](const std::string &name, const TensorView &) {
				if (is_vision_canonical_name(name))
					return;
				if (name.size() <= kShardPfx.size() + kShardSuf.size() ||
				    name.compare(0u, kShardPfx.size(), kShardPfx) != 0 ||
				    name.compare(name.size() - kShardSuf.size(), kShardSuf.size(), kShardSuf) != 0)
					return;
				const size_t nlen = name.size() - kShardPfx.size() - kShardSuf.size();
				if (nlen > 1u && name[kShardPfx.size()] == '0') {
					bad_shard_name = true;
					return;
				}
				uint64_t idx = 0u;
				for (size_t i = 0u; i < nlen; i++) {
					const char c = name[kShardPfx.size() + i];
					if (c < '0' || c > '9') {
						bad_shard_name = true;
						return;
					}
					idx = idx * 10u + static_cast<uint64_t>(c - '0');
					if (idx >= 65536u) {
						bad_shard_name = true;
						return;
					}
				}
				found_shards++;
				if (static_cast<uint32_t>(idx) > max_shard_id)
					max_shard_id = static_cast<uint32_t>(idx);
			});
			if (bad_shard_name)
				return -EINVAL;
			if (ple_t && found_shards > 0u)
				return -EINVAL; /* ambiguous single + sharded PLE table */

			std::vector<const TensorView *> ple_shards;
			if (ple_t) {
				ple_shards.push_back(ple_t);
			} else if (found_shards > 0u) {
				if (max_shard_id + 1u != found_shards)
					return -EINVAL; /* non-contiguous PLE shard numbering */
				ple_shards.reserve(found_shards);
				for (uint32_t s = 0u; s < found_shards; s++) {
					const TensorView *st = store.find_tensor(
						"per_layer_token_embd.shard." + std::to_string(s) + ".weight");
					if (!st)
						return -EINVAL;
					ple_shards.push_back(st);
				}
			}
			if (ple_shards.empty())
				return -ENOENT;
			uint64_t total_ple_rows = 0u;
			for (const TensorView *st : ple_shards) {
				if (st->ndims < 2u || st->dims[0] != cfg.ple_head_dim || st->dims[1] == 0u)
					return -EINVAL;
				if (st->dims[1] > std::numeric_limits<uint64_t>::max() - total_ple_rows)
					return -EINVAL;
				total_ple_rows += st->dims[1];
				const int ple_rc = validate_weight_matrix(st, cfg.ple_head_dim, st->dims[1]);
				if (ple_rc != 0)
					return ple_rc;
			}
			if (!cfg.ple_head_offsets.empty() || !cfg.ple_head_vocab_sizes.empty()) {
				const size_t n_pl = cfg.ple_layers.empty() ? 1u : cfg.ple_layers.size();
				const size_t n_h  = cfg.ple_n_heads;
				for (size_t pl_i = 0u; pl_i < n_pl; pl_i++) {
					for (size_t h_i = 0u; h_i < n_h; h_i++) {
						uint64_t ho = 0u;
						if (cfg.ple_head_offsets.size() == n_pl * n_h)
							ho = cfg.ple_head_offsets[pl_i * n_h + h_i];
						else if (h_i < cfg.ple_head_offsets.size())
							ho = cfg.ple_head_offsets[h_i];
						uint64_t hv = 1u;
						if (cfg.ple_head_vocab_sizes.size() == n_pl * n_h)
							hv = cfg.ple_head_vocab_sizes[pl_i * n_h + h_i];
						else if (h_i < cfg.ple_head_vocab_sizes.size())
							hv = cfg.ple_head_vocab_sizes[h_i];
						if (hv == 0u)
							hv = 1u;
						if (ho > total_ple_rows || hv > total_ple_rows - ho)
							return -EINVAL;
					}
				}
			}
			out.has_ple_table    = true;
			out.ple_table        = ple_shards[0];
			out.ple_table_shards = std::move(ple_shards);
			out.ple_table_scale  = 1.0f;

			if (const TensorView *ps = find_tensor_any(store, "", {
				"per_layer_token_embd.scale",
				"per_layer_tok_embd.scale",
			})) {
				std::vector<uint8_t> scratch;
				std::vector<float> sv;
				if (load_tensor_f32_from_store(&store, ps, scratch, sv) != 0 || sv.empty())
					return -EINVAL;
				out.ple_table_scale = sv[0];
			}
		}
	}

	if (!out.experts_only && cfg.has_gemma4_ple()) {
		const TensorView *pt = store.find_tensor("per_layer_token_embd.weight");
		const TensorView *mp = store.find_tensor("per_layer_model_proj.weight");
		const TensorView *pn = store.find_tensor("per_layer_proj_norm.weight");
		const TensorView *he = store.find_tensor("token_embd.weight");
		if (!pt || !mp || !pn || !he)
			return -ENOENT;
		const uint64_t ple_cols = static_cast<uint64_t>(cfg.n_layers) * cfg.gemma4_ple_dim;
		const uint64_t ple_vocab = (cfg.gemma4_ple_vocab_size > 0u)
		                                   ? cfg.gemma4_ple_vocab_size
		                                   : cfg.vocab_size;
		if (pt->ndims == 2u) {
			if (validate_weight_matrix(pt, ple_cols, ple_vocab) != 0)
				return -EINVAL;
		} else if (pt->ndims == 3u) {
			if (validate_weight_expert(pt, cfg.gemma4_ple_dim, cfg.n_layers,
			                           ple_vocab) != 0)
				return -EINVAL;
		} else {
			return -EINVAL;
		}
		if (mp->ndims == 2u) {
			if (validate_weight_matrix(mp, cfg.d_model, ple_cols) != 0)
				return -EINVAL;
		} else if (mp->ndims == 3u) {
			if (validate_weight_expert(mp, cfg.d_model, cfg.gemma4_ple_dim,
			                           cfg.n_layers) != 0)
				return -EINVAL;
		} else {
			return -EINVAL;
		}
		if (validate_f32_vector_tensor(pn, cfg.gemma4_ple_dim) != 0 ||
		    validate_weight_matrix(he, cfg.d_model, cfg.vocab_size) != 0)
			return -EINVAL;
		out.gemma4_ple.present = true;
		out.gemma4_ple.token_embd = pt;
		out.gemma4_ple.model_proj = mp;
		out.gemma4_ple.proj_norm = pn;
		out.gemma4_ple.host_embed = he;
	}

	if (!out.experts_only && cfg.has_altup()) {
		const uint32_t n_extra = cfg.altup_num_inputs - 1u;
		if (out.has_embed) {
			if (const TensorView *p3 = store.find_tensor("altup_proj.weight")) {
				if (validate_weight_expert(p3, cfg.d_model, cfg.d_model, n_extra) !=
				    0)
					return -EINVAL;
				out.altup.proj_3d = p3;
			} else {
				out.altup.proj_list.resize(n_extra, nullptr);
				for (uint32_t k = 0u; k < n_extra; k++) {
					const TensorView *pk = store.find_tensor(
						"altup_proj." + std::to_string(k) + ".weight");
					if (!pk)
						return -ENOENT;
					if (validate_weight_matrix(pk, cfg.d_model, cfg.d_model) !=
					    0)
						return -EINVAL;
					out.altup.proj_list[k] = pk;
				}
			}
			out.altup.present = true;
		}
		if (out.has_head) {
			if (const TensorView *u3 = store.find_tensor("altup_unembd_proj.weight")) {
				if (validate_weight_expert(u3, cfg.d_model, cfg.d_model, n_extra) !=
				    0)
					return -EINVAL;
				out.altup.unembd_proj_3d = u3;
			} else {
				out.altup.unembd_proj_list.resize(n_extra, nullptr);
				for (uint32_t k = 0u; k < n_extra; k++) {
					const TensorView *uk =
						store.find_tensor("altup_unembd_proj." +
					                          std::to_string(k) + ".weight");
					if (!uk)
						return -ENOENT;
					if (validate_weight_matrix(uk, cfg.d_model, cfg.d_model) !=
					    0)
						return -EINVAL;
					out.altup.unembd_proj_list[k] = uk;
				}
			}
			out.altup.present = true;
		}
	}

	if (out.has_embed) {
		const TensorView *emb = store.find_tensor("token_embd.weight");
		if (!emb)
			return -ENOENT;
		int rc = validate_weight_matrix(emb, cfg.d_model, cfg.vocab_size);
		if (rc != 0)
			return rc;
		out.token_embd = emb;

		if (const TensorView *pe = store.find_tensor("position_embd.weight")) {
			if (pe->ndims < 2u || pe->dims[0] != cfg.d_model || pe->dims[1] == 0u)
				return -EINVAL;
			out.position_embd = pe;
		} else if (cfg.encoder.has_pos_embd) {
			return -ENOENT;
		}
		if (const TensorView *te = find_tensor_any(store, "",
		                                           {
								   "token_type_embd.weight",
								   "token_types.weight",
							   })) {
			if (te->ndims < 2u || te->dims[0] != cfg.d_model || te->dims[1] == 0u)
				return -EINVAL;
			out.token_type_embd = te;
		}
		/* LFM2 GGUF names its final output RMSNorm `token_embd_norm.weight`, not an input norm. */
		if (!cfg.is_lfm2()) {
			if (const TensorView *en = store.find_tensor("token_embd_norm.weight")) {
				if (validate_f32_vector_tensor(en, cfg.d_model) != 0)
					return -EINVAL;
				out.token_embd_norm = en;
			}
			if (const TensorView *enb = store.find_tensor("token_embd_norm.bias")) {
				if (validate_f32_vector_tensor(enb, cfg.d_model) != 0)
					return -EINVAL;
				out.token_embd_norm_bias = enb;
			}
		}
	}

	if (out.has_head) {
		bool loaded_head_norm = false;
		if (cfg.has_mhc() && cfg.mhc_variant == MhcVariant::Qwen4Exp) {
			int rc = resolve_mhc_block(store, cfg, "", "output_hc_", false, out.hc_head);
			if (rc == -ENOENT)
				rc = resolve_mhc_block(store, cfg, "", "hc_head_", false, out.hc_head);
			if (rc == 0 && out.hc_head.valid) {
				loaded_head_norm = true;
				if (out.hc_head.low_rank > out.max_hc_low_rank)
					out.max_hc_low_rank = out.hc_head.low_rank;
			} else if (rc != -ENOENT) {
				return rc;
			}
		}
		if (!loaded_head_norm) {
			const TensorView *onorm = store.find_tensor("output_norm.weight");
			if (!onorm && cfg.is_lfm2())
				onorm = store.find_tensor("token_embd_norm.weight");
			const bool optional_output_norm = plan.slice.load_mtp || cfg.is_bert();
			if (!onorm && !optional_output_norm)
				return -ENOENT;
			if (onorm) {
				if (validate_f32_vector_tensor(onorm, cfg.d_model) != 0)
					return -EINVAL;
				out.output_norm = onorm;
			}
			if (const TensorView *onb = store.find_tensor("output_norm.bias")) {
				if (validate_f32_vector_tensor(onb, cfg.d_model) != 0)
					return -EINVAL;
				out.output_norm_bias = onb;
			}
		}

		const TensorView *head = store.find_tensor("output.weight");
		bool tied = false;
		if (!head && cfg.tied_embeddings && !cfg.is_encoder_only()) {
			head = store.find_tensor("token_embd.weight");
			tied = (head != nullptr && out.has_embed && out.token_embd != nullptr);
		}
		if (!head) {
			if (!cfg.is_encoder_only())
				return -ENOENT;
			out.lm_head = nullptr;
			out.has_lm_head = false;
			out.tied_lm_head = false;
		} else {
			int rc = validate_weight_matrix(head, cfg.d_model, cfg.vocab_size);
			if (rc != 0)
				return rc;
			out.lm_head = head;
			out.has_lm_head = true;
			out.tied_lm_head = tied;
		}

		/* Optional cross-encoder classification & SentenceTransformers Dense heads */
		out.cls_pooler = store.find_tensor("cls.pooler.weight");
		out.cls_pooler_bias = store.find_tensor("cls.pooler.bias");
		out.cls_norm = store.find_tensor("cls.norm.weight");
		out.cls_norm_bias = store.find_tensor("cls.norm.bias");
		const TensorView *cls_out_exp = store.find_tensor("cls.output.weight");
		const TensorView *cls_out_exp_b = store.find_tensor("cls.output.bias");
		if (cls_out_exp && !out.cls_pooler) {
			out.cls_pooler = store.find_tensor("cls.weight");
			out.cls_pooler_bias = store.find_tensor("cls.bias");
		}
		out.cls_output = cls_out_exp ? cls_out_exp : store.find_tensor("cls.weight");
		out.cls_output_bias = cls_out_exp ? cls_out_exp_b : store.find_tensor("cls.bias");
		for (size_t di = 0u; di < cfg.encoder.st_dense_layers.size(); di++) {
			const std::string p = "st_dense." + std::to_string(di) + ".";
			const std::string gp = "dense_" + std::to_string(di + 2u) + ".";
			const TensorView *w = store.find_tensor(p + "weight");
			const TensorView *b = store.find_tensor(p + "bias");
			if (!w) {
				w = store.find_tensor(gp + "weight");
				b = store.find_tensor(gp + "bias");
			}
			out.st_dense_weights.push_back(w);
			out.st_dense_biases.push_back(b);
		}
	}

	const uint32_t n_layers = plan.layer_end - plan.layer_start;
	out.layers.resize(n_layers);
	for (uint32_t i = 0u; i < n_layers; i++) {
		const uint32_t l = plan.layer_start + i;
		int rc = resolve_layer_weights(store, cfg, l, "blk." + std::to_string(l) + ".",
					       /*is_mtp_layer=*/false, out.experts_only,
					       out.exp_start, out.exp_end, out.layers[i], out);
		if (rc != 0)
			return rc;
	}

	if (plan.slice.load_mtp && !out.experts_only) {
		int rc = resolve_mtp_block(store, cfg, out.mtp, out);
		if (rc != 0)
			return rc;
	}

	return 0;
}

int load_ple_sharded_table_from_store(const ModelStore &store,
				      const ModelWeightManifest &manifest,
				      uint64_t expected_head_dim,
				      PleShardedTable &out_table,
				      std::vector<std::vector<std::vector<uint8_t>>> &out_scratch)
{
	out_table.clear();
	out_scratch.clear();
	if (!manifest.has_ple_table)
		return 0;
	if (manifest.ple_table_shards.empty())
		return -EINVAL;

	const size_t n_shards = manifest.ple_table_shards.size();
	std::vector<WeightBundle> shard_bundles(n_shards);
	std::vector<uint64_t>     shard_rows(n_shards, 0u);
	out_scratch.resize(n_shards);
	for (size_t s = 0u; s < n_shards; s++) {
		const TensorView *st = manifest.ple_table_shards[s];
		if (!st || st->ndims < 2u || st->dims[1] == 0u) {
			out_scratch.clear();
			return -EINVAL;
		}
		int rc = store.materialize_bundle(*st, out_scratch[s], shard_bundles[s]);
		if (rc != 0) {
			out_scratch.clear();
			return rc;
		}
		shard_rows[s] = st->dims[1];
	}
	int rc = out_table.init(std::move(shard_bundles), shard_rows.data(), expected_head_dim);
	if (rc != 0) {
		out_scratch.clear();
		return rc;
	}
	return 0;
}

} /* namespace cinder */
