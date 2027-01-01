/*
 * Cinder: formats/manifest/manifest_layer.cpp
 *
 * Per-layer FFN / residual block resolution and top-level
 * resolve_layer_weights coordinator.
 */

#include "formats/manifest/internal/manifest_internal.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <string>

namespace cinder::manifest_detail
{
namespace
{

int resolve_layer_ffn_and_residuals(const ModelStore &store, const ModelConfig &cfg,
                                    uint32_t layer_index, const std::string &pfx, bool is_mtp_layer,
                                    uint32_t exp_start, uint32_t exp_end, LayerWeightManifest &lw,
                                    ModelWeightManifest &manifest)
{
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

} /* namespace */

int resolve_layer_weights(const ModelStore &store, const ModelConfig &cfg, uint32_t layer_index,
                          const std::string &pfx, bool is_mtp_layer, bool experts_only,
                          uint32_t exp_start, uint32_t exp_end, LayerWeightManifest &lw,
                          ModelWeightManifest &manifest)
{
	lw = LayerWeightManifest{};
	lw.layer_index = layer_index;
	lw.kind = is_mtp_layer ? (cfg.is_glm5() ? LayerKind::DsaMla : LayerKind::FullAttention)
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
		return resolve_moe_weights(store, cfg, pfx, true, exp_start, exp_end, lw.moe,
		                           manifest);
	}

	if (const int rc = resolve_layer_norms_and_ple(store, cfg, layer_index, pfx, is_mtp_layer,
	                                               lw, manifest);
	    rc != 0)
		return rc;

	if (const int rc = resolve_layer_attention_mixer(store, cfg, layer_index, pfx, is_mtp_layer,
	                                                 lw, manifest);
	    rc != 0)
		return rc;

	/* Single-sublayer Mamba-2 / FullAttention blocks have no trailing FFN sublayer. */
	if (cfg.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind))
		return 0;

	return resolve_layer_ffn_and_residuals(store, cfg, layer_index, pfx, is_mtp_layer,
	                                       exp_start, exp_end, lw, manifest);
}

} /* namespace cinder::manifest_detail */
