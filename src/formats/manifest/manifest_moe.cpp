/*
 * Cinder: formats/manifest/manifest_moe.cpp
 *
 * MoE router, expert, latent bottleneck, and shared-expert manifest
 * resolution.
 */

#include "formats/manifest/internal/manifest_internal.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <limits>
#include <string>

namespace cinder::manifest_detail
{

int resolve_moe_weights(const ModelStore &store, const ModelConfig &cfg, const std::string &pfx,
                        bool experts_only, uint32_t exp_start, uint32_t exp_end,
                        MoeWeightManifest &out, ModelWeightManifest &manifest)
{
	if (cfg.n_experts == 0u || cfg.n_experts_used == 0u || cfg.n_experts_used > cfg.n_experts)
		return -EINVAL;
	if (cfg.uses_noaux_tc_router() && cfg.n_experts > 1024u)
		return -EINVAL;

	out = MoeWeightManifest{};
	out.present = true;
	out.exp_start = exp_start;
	out.exp_end = exp_end;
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
	const TensorView *g_exps = store.find_tensor(pfx + "ffn_gate_exps.weight");
	const TensorView *u_exps = store.find_tensor(pfx + "ffn_up_exps.weight");
	const TensorView *d_exps = store.find_tensor(pfx + "ffn_down_exps.weight");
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
		out.gate_up_exps = gu_exps;
	} else {
		if (validate_weight_expert(g_exps, exp_in_dim, d_ff_exp, cfg.n_experts) != 0 ||
		    validate_weight_expert(u_exps, exp_in_dim, d_ff_exp, cfg.n_experts) != 0)
			return -EINVAL;
		out.fused_gate_up = false;
		out.gate_exps = g_exps;
		out.up_exps = u_exps;
	}
	out.down_exps = d_exps;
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
		const TensorView *sg = store.find_tensor(pfx + "ffn_gate_shexp.weight");
		const TensorView *su = store.find_tensor(pfx + "ffn_up_shexp.weight");
		const TensorView *sgu = store.find_tensor(pfx + "ffn_gate_up_shexp.weight");
		const TensorView *sd = store.find_tensor(pfx + "ffn_down_shexp.weight");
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
				out.shared_gate_up = sgu;
			} else {
				if (validate_weight_matrix(sg, cfg.d_model, d_sh) != 0 ||
				    validate_weight_matrix(su, cfg.d_model, d_sh) != 0)
					return -EINVAL;
				out.shared_fused_gate_up = false;
				out.shared_gate = sg;
				out.shared_up = su;
			}
			if (validate_weight_matrix(sd, d_sh, cfg.d_model) != 0)
				return -EINVAL;
			out.shared_down = sd;
			if (const TensorView *sginp =
			            store.find_tensor(pfx + "ffn_gate_inp_shexp.weight")) {
				if (validate_f32_vector_tensor(sginp, cfg.d_model) != 0)
					return -EINVAL;
				out.shared_gate_inp = sginp;
			}
			out.has_shared_expert = true;
			out.d_ff_shared = d_sh;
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

} /* namespace cinder::manifest_detail */
