/*
 * Cinder: formats/hf_config/llm_tensor_map_moe.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"

namespace cinder
{
using namespace cinder::hf_detail;

namespace hf_detail
{

bool map_layer_moe(const std::string &sub, const std::string &pfx, uint32_t layer,
                   const ModelConfig &cfg, std::string &out_canon, int32_t *out_expert_idx,
                   std::string *out_expert_kind, uint32_t *out_expert_layer)
{
	if (sub == "feed_forward.w2.weight") {
		out_canon = pfx + "ffn_down.weight";
		return true;
	}
	if (sub == "feed_forward.router.weight" || sub == "feed_forward.gate.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "feed_forward.expert_bias") {
		out_canon = pfx + "exp_probs_b.bias";
		return true;
	}
	if (starts_with(sub, "feed_forward.experts.")) {
		constexpr size_t kPfxLen = 21u; /* strlen("feed_forward.experts.") */
		size_t edot = sub.find('.', kPfxLen);
		if (edot != std::string::npos) {
			uint64_t eidx_u64 = 0u;
			bool ok = (edot > kPfxLen);
			for (size_t i = kPfxLen; i < edot; i++) {
				char c = sub[i];
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				eidx_u64 = eidx_u64 * 10u + static_cast<uint64_t>(c - '0');
				if (eidx_u64 >
				    static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
					ok = false;
					break;
				}
			}
			if (ok) {
				std::string proj = sub.substr(edot + 1u);
				std::string kind;
				if (proj == "w1.weight" || proj == "gate_proj.weight")
					kind = "gate";
				else if (proj == "w3.weight" || proj == "up_proj.weight")
					kind = "up";
				else if (proj == "w2.weight" || proj == "down_proj.weight")
					kind = "down";
				if (!kind.empty()) {
					out_canon = pfx + "ffn_" + kind + "_exps.weight";
					if (out_expert_idx)
						*out_expert_idx = static_cast<int32_t>(eidx_u64);
					if (out_expert_kind)
						*out_expert_kind = kind;
					if (out_expert_layer)
						*out_expert_layer = layer;
					return true;
				}
			}
		}
	}
	if (sub == "feed_forward.shared_expert.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_shexp.weight";
		return true;
	}
	if (sub == "feed_forward.shared_expert.up_proj.weight") {
		out_canon = pfx + "ffn_up_shexp.weight";
		return true;
	}
	if (sub == "feed_forward.shared_expert.down_proj.weight") {
		out_canon = pfx + "ffn_down_shexp.weight";
		return true;
	}
	if (sub == "feed_forward.experts.gate_up_proj" ||
	    sub == "feed_forward.experts.gate_up_proj.weight" ||
	    sub == "feed_forward.switch_mlp.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "feed_forward.experts.gate_proj" ||
	    sub == "feed_forward.experts.gate_proj.weight" ||
	    sub == "feed_forward.switch_mlp.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "feed_forward.experts.up_proj" || sub == "feed_forward.experts.up_proj.weight" ||
	    sub == "feed_forward.switch_mlp.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "feed_forward.experts.down_proj" ||
	    sub == "feed_forward.experts.down_proj.weight" ||
	    sub == "feed_forward.switch_mlp.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}

	/* Google Gemma 4 per-layer output scalar, router, parallel experts, and token PLE */
	if (sub == "layer_scalar" || sub == "layer_scalar.weight") {
		out_canon = pfx + "layer_output_scale.weight";
		return true;
	}
	if (sub == "router.proj.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "router.scale" || sub == "router.scale.weight") {
		out_canon = pfx + "ffn_gate_inp.scale";
		return true;
	}
	if (sub == "router.per_expert_scale" || sub == "router.per_expert_scale.weight") {
		out_canon = pfx + "ffn_down_exps.scale";
		return true;
	}
	if (sub == "experts.gate_up_proj" || sub == "experts.gate_up_proj.weight" ||
	    sub == "experts.switch_glu.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "experts.gate_proj" || sub == "experts.gate_proj.weight" ||
	    sub == "experts.switch_glu.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "experts.up_proj" || sub == "experts.up_proj.weight" ||
	    sub == "experts.switch_glu.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "experts.down_proj" || sub == "experts.down_proj.weight" ||
	    sub == "experts.switch_glu.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (sub == "per_layer_input_gate.weight") {
		out_canon = pfx + "inp_gate.weight";
		return true;
	}
	if (sub == "per_layer_projection.weight") {
		out_canon = pfx + "proj.weight";
		return true;
	}
	if (sub == "post_per_layer_input_norm.weight") {
		out_canon = pfx + "post_norm.weight";
		return true;
	}
	if (sub == "altup.correct_output_scale" || sub == "altup.correct_output_scale.weight") {
		out_canon = pfx + "altup_correct_scale.weight";
		return true;
	}
	if (sub == "altup.correction_coefs.weight") {
		out_canon = pfx + "altup_correct_coef.weight";
		return true;
	}
	if (sub == "altup.prediction_coefs.weight") {
		out_canon = pfx + "altup_predict_coef.weight";
		return true;
	}
	if (sub == "altup.modality_router.weight") {
		out_canon = pfx + "altup_router.weight";
		return true;
	}
	if (sub == "altup.router_norm.weight") {
		out_canon = pfx + "altup_router_norm.weight";
		return true;
	}
	if (sub == "laurel.linear_left.weight") {
		out_canon = pfx + "laurel_l.weight";
		return true;
	}
	if (sub == "laurel.linear_right.weight") {
		out_canon = pfx + "laurel_r.weight";
		return true;
	}
	if (sub == "laurel.post_laurel_norm.weight") {
		out_canon = pfx + "laurel_post_norm.weight";
		return true;
	}

	if (sub == "mlp.gate.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "mlp.router.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "mlp.router.bias") {
		out_canon = pfx + "ffn_gate_inp.bias";
		return true;
	}
	if (sub == "mlp.switch_mlp.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "mlp.switch_mlp.gate_up_proj.bias") {
		out_canon = pfx + "ffn_gate_up_exps.bias";
		return true;
	}
	if (sub == "mlp.switch_mlp.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "mlp.switch_mlp.gate_proj.bias") {
		out_canon = pfx + "ffn_gate_exps.bias";
		return true;
	}
	if (sub == "mlp.switch_mlp.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "mlp.switch_mlp.up_proj.bias") {
		out_canon = pfx + "ffn_up_exps.bias";
		return true;
	}
	if (sub == "mlp.switch_mlp.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (sub == "mlp.switch_mlp.down_proj.bias") {
		out_canon = pfx + "ffn_down_exps.bias";
		return true;
	}
	if (sub == "mlp.experts.gate_up_proj" || sub == "mlp.experts.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "mlp.experts.gate_up_proj.bias" || sub == "mlp.experts.gate_up_proj_bias") {
		out_canon = pfx + "ffn_gate_up_exps.bias";
		return true;
	}
	if (sub == "mlp.experts.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "mlp.experts.gate_proj.bias" || sub == "mlp.experts.gate_proj_bias") {
		out_canon = pfx + "ffn_gate_exps.bias";
		return true;
	}
	if (sub == "mlp.experts.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "mlp.experts.up_proj.bias" || sub == "mlp.experts.up_proj_bias") {
		out_canon = pfx + "ffn_up_exps.bias";
		return true;
	}
	if (sub == "mlp.experts.down_proj" || sub == "mlp.experts.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (sub == "mlp.experts.down_proj.bias" || sub == "mlp.experts.down_proj_bias") {
		out_canon = pfx + "ffn_down_exps.bias";
		return true;
	}
	if (sub == "mlp.shared_expert_gate.weight") {
		out_canon = pfx + "ffn_gate_inp_shexp.weight";
		return true;
	}
	if (sub == "mlp.shared_expert.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_shexp.weight";
		return true;
	}
	if (sub == "mlp.shared_expert.up_proj.weight") {
		out_canon = pfx + "ffn_up_shexp.weight";
		return true;
	}
	if (sub == "mlp.shared_expert.down_proj.weight") {
		out_canon = pfx + "ffn_down_shexp.weight";
		return true;
	}

	/* DeepSeek / MiniMax-M2 routed-expert score correction and (ungated) shared experts. */
	if (sub == "mlp.gate.e_score_correction_bias" || sub == "mlp.e_score_correction_bias" ||
	    sub == "block_sparse_moe.e_score_correction_bias") {
		out_canon = pfx + "exp_probs_b.bias";
		return true;
	}
	if (sub == "mlp.shared_experts.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_shexp.weight";
		return true;
	}
	if (sub == "mlp.shared_experts.up_proj.weight") {
		out_canon = pfx + "ffn_up_shexp.weight";
		return true;
	}
	if (sub == "mlp.shared_experts.down_proj.weight") {
		out_canon = pfx + "ffn_down_shexp.weight";
		return true;
	}

	/* Mixtral / Granite 4.0 Hybrid MoE router, parallel experts, and shared_mlp */
	if (sub == "block_sparse_moe.gate.weight" ||
	    sub == "block_sparse_moe.router.layer.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "block_sparse_moe.input_linear.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.output_linear.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (sub == "shared_mlp.input_linear.weight") {
		out_canon =
			pfx + (cfg.is_moe() ? "ffn_gate_up_shexp.weight" : "ffn_gate_up.weight");
		return true;
	}
	if (sub == "shared_mlp.output_linear.weight") {
		out_canon = pfx + (cfg.is_moe() ? "ffn_down_shexp.weight" : "ffn_down.weight");
		return true;
	}
	if (sub == "block_sparse_moe.switch_mlp.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.switch_mlp.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.switch_mlp.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.switch_mlp.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.experts.gate_up_proj" ||
	    sub == "block_sparse_moe.experts.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.experts.gate_proj" ||
	    sub == "block_sparse_moe.experts.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.experts.up_proj" ||
	    sub == "block_sparse_moe.experts.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "block_sparse_moe.experts.down_proj" ||
	    sub == "block_sparse_moe.experts.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (starts_with(sub, "block_sparse_moe.experts.")) {
		constexpr size_t kPfxLen = 25u; /* strlen("block_sparse_moe.experts.") */
		size_t edot = sub.find('.', kPfxLen);
		if (edot != std::string::npos) {
			uint64_t eidx_u64 = 0u;
			bool ok = (edot > kPfxLen);
			for (size_t i = kPfxLen; i < edot; i++) {
				char c = sub[i];
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				eidx_u64 = eidx_u64 * 10u + static_cast<uint64_t>(c - '0');
				if (eidx_u64 >
				    static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
					ok = false;
					break;
				}
			}
			if (ok) {
				std::string proj = sub.substr(edot + 1u);
				std::string kind;
				if (proj == "w1.weight" || proj == "gate_proj.weight")
					kind = "gate";
				else if (proj == "w3.weight" || proj == "up_proj.weight")
					kind = "up";
				else if (proj == "w2.weight" || proj == "down_proj.weight")
					kind = "down";
				if (!kind.empty()) {
					out_canon = pfx + "ffn_" + kind + "_exps.weight";
					if (out_expert_idx)
						*out_expert_idx = static_cast<int32_t>(eidx_u64);
					if (out_expert_kind)
						*out_expert_kind = kind;
					if (out_expert_layer)
						*out_expert_layer = layer;
					return true;
				}
			}
		}
	}

	/*
	 * DeepSeek-family embedded multi-token-prediction block: layer index n_layers carries the
	 * usual transformer weights plus the nextn projections. Its embed_tokens / shared_head.head
	 * duplicate the trunk tensors and are left unmapped.
	 */
	if (cfg.uses_mla() && layer == cfg.n_layers) {
		if (sub == "enorm.weight") {
			out_canon = pfx + "nextn.enorm.weight";
			return true;
		}
		if (sub == "hnorm.weight") {
			out_canon = pfx + "nextn.hnorm.weight";
			return true;
		}
		if (sub == "eh_proj.weight") {
			out_canon = pfx + "nextn.eh_proj.weight";
			return true;
		}
		if (sub == "shared_head.norm.weight") {
			out_canon = pfx + "nextn.shared_head_norm.weight";
			return true;
		}
	}

	size_t exp_pfx_len = 0u;
	if (starts_with(sub, "mlp.experts."))
		exp_pfx_len = 12u;
	else if (starts_with(sub, "feed_forward.experts."))
		exp_pfx_len = 21u;
	else if (starts_with(sub, "experts."))
		exp_pfx_len = 8u;
	if (exp_pfx_len > 0u) {
		size_t edot = sub.find('.', exp_pfx_len);
		if (edot != std::string::npos) {
			uint64_t eidx_u64 = 0u;
			bool ok = (edot > exp_pfx_len);
			for (size_t i = exp_pfx_len; i < edot; i++) {
				char c = sub[i];
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				eidx_u64 = eidx_u64 * 10u + static_cast<uint64_t>(c - '0');
				if (eidx_u64 >
				    static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
					ok = false;
					break;
				}
			}
			if (ok) {
				std::string proj = sub.substr(edot + 1u);
				std::string kind;
				if (proj == "gate_proj.weight")
					kind = "gate";
				else if (proj == "up_proj.weight")
					kind = "up";
				else if (proj == "down_proj.weight" || proj == "down" ||
				         proj == "down.weight")
					kind = "down";
				else if (proj == "gate_up" || proj == "gate_up.weight" ||
				         proj == "gate_up_proj.weight")
					kind = "gate_up";
				if (!kind.empty()) {
					out_canon = pfx + "ffn_" + kind + "_exps.weight";
					if (out_expert_idx)
						*out_expert_idx = static_cast<int32_t>(eidx_u64);
					if (out_expert_kind)
						*out_expert_kind = kind;
					if (out_expert_layer)
						*out_expert_layer = layer;
					return true;
				}
			}
		}
	}

	if (starts_with(sub, "hc_") || starts_with(sub, "ple_") || starts_with(sub, "indexer_") ||
	    starts_with(sub, "indexer.")) {
		out_canon = pfx + sub;
		return true;
	}

	return false;
}

} /* namespace hf_detail */

} /* namespace cinder */
