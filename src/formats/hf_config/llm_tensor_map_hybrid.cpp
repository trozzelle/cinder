/*
 * Cinder: formats/hf_config/llm_tensor_map_hybrid.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"

namespace cinder
{
using namespace cinder::hf_detail;

namespace hf_detail
{

bool map_layer_hybrid(const std::string &sub, const std::string &pfx, uint32_t layer,
                      const ModelConfig &cfg, std::string &out_canon, int32_t *out_expert_idx,
                      std::string *out_expert_kind, uint32_t *out_expert_layer)
{
	(void)cfg;
	/* Mamba-2 (Nemotron-H mixer.*, Granite 4.0 Hybrid & Bamba mamba.*) */
	if (sub == "mixer.in_proj.weight" || sub == "mamba.in_proj.weight") {
		out_canon = pfx + "ssm_in.weight";
		return true;
	}
	if (sub == "mixer.in_proj.bias" || sub == "mamba.in_proj.bias") {
		out_canon = pfx + "ssm_in.bias";
		return true;
	}
	if (sub == "mixer.out_proj.weight" || sub == "mamba.out_proj.weight") {
		out_canon = pfx + "ssm_out.weight";
		return true;
	}
	if (sub == "mixer.out_proj.bias" || sub == "mamba.out_proj.bias") {
		out_canon = pfx + "ssm_out.bias";
		return true;
	}
	if (sub == "mixer.conv1d.weight" || sub == "mamba.conv1d.weight") {
		out_canon = pfx + "ssm_conv1d.weight";
		return true;
	}
	if (sub == "mixer.conv1d.bias" || sub == "mamba.conv1d.bias") {
		out_canon = pfx + "ssm_conv1d.bias";
		return true;
	}
	if (sub == "mixer.A_log" || sub == "mamba.A_log") {
		out_canon = pfx + "ssm_a";
		return true;
	}
	if (sub == "mixer.dt_bias" || sub == "mamba.dt_bias") {
		out_canon = pfx + "ssm_dt.bias";
		return true;
	}
	if (sub == "mixer.D" || sub == "mamba.D") {
		out_canon = pfx + "ssm_d";
		return true;
	}
	if (sub == "mixer.norm.weight" || sub == "mamba.norm.weight") {
		out_canon = pfx + "ssm_norm.weight";
		return true;
	}

	/* LFM2 / LFM2.5 ShortConv (conv.*) */
	if (sub == "conv.in_proj.weight") {
		out_canon = pfx + "shortconv.in_proj.weight";
		return true;
	}
	if (sub == "conv.in_proj.bias") {
		out_canon = pfx + "shortconv.in_proj.bias";
		return true;
	}
	if (sub == "conv.conv.weight") {
		out_canon = pfx + "shortconv.conv.weight";
		return true;
	}
	if (sub == "conv.conv.bias") {
		out_canon = pfx + "shortconv.conv.bias";
		return true;
	}
	if (sub == "conv.out_proj.weight") {
		out_canon = pfx + "shortconv.out_proj.weight";
		return true;
	}
	if (sub == "conv.out_proj.bias") {
		out_canon = pfx + "shortconv.out_proj.bias";
		return true;
	}

	/* Nemotron-H attention, MLP, and MoE (mixer.*) */
	if (sub == "mixer.q_proj.weight") {
		out_canon = pfx + "attn_q.weight";
		return true;
	}
	if (sub == "mixer.q_proj.bias") {
		out_canon = pfx + "attn_q.bias";
		return true;
	}
	if (sub == "mixer.k_proj.weight") {
		out_canon = pfx + "attn_k.weight";
		return true;
	}
	if (sub == "mixer.k_proj.bias") {
		out_canon = pfx + "attn_k.bias";
		return true;
	}
	if (sub == "mixer.v_proj.weight") {
		out_canon = pfx + "attn_v.weight";
		return true;
	}
	if (sub == "mixer.v_proj.bias") {
		out_canon = pfx + "attn_v.bias";
		return true;
	}
	if (sub == "mixer.o_proj.weight") {
		out_canon = pfx + "attn_output.weight";
		return true;
	}
	if (sub == "mixer.o_proj.bias") {
		out_canon = pfx + "attn_output.bias";
		return true;
	}
	if (sub == "mixer.up_proj.weight") {
		out_canon = pfx + "ffn_up.weight";
		return true;
	}
	if (sub == "mixer.up_proj.bias") {
		out_canon = pfx + "ffn_up.bias";
		return true;
	}
	if (sub == "mixer.down_proj.weight") {
		out_canon = pfx + "ffn_down.weight";
		return true;
	}
	if (sub == "mixer.down_proj.bias") {
		out_canon = pfx + "ffn_down.bias";
		return true;
	}
	if (sub == "mixer.gate.weight") {
		out_canon = pfx + "ffn_gate_inp.weight";
		return true;
	}
	if (sub == "mixer.gate.e_score_correction_bias") {
		out_canon = pfx + "exp_probs_b.bias";
		return true;
	}
	if (sub == "mixer.fc1_latent_proj.weight") {
		out_canon = pfx + "ffn_latent_down.weight";
		return true;
	}
	if (sub == "mixer.fc1_latent_proj.bias") {
		out_canon = pfx + "ffn_latent_down.bias";
		return true;
	}
	if (sub == "mixer.fc2_latent_proj.weight") {
		out_canon = pfx + "ffn_latent_up.weight";
		return true;
	}
	if (sub == "mixer.fc2_latent_proj.bias") {
		out_canon = pfx + "ffn_latent_up.bias";
		return true;
	}
	if (sub == "mixer.shared_experts.up_proj.weight") {
		out_canon = pfx + "ffn_up_shexp.weight";
		return true;
	}
	if (sub == "mixer.shared_experts.down_proj.weight") {
		out_canon = pfx + "ffn_down_shexp.weight";
		return true;
	}
	if (sub == "mixer.experts.up_proj" || sub == "mixer.experts.up_proj.weight" ||
	    sub == "mixer.switch_mlp.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "mixer.experts.down_proj" || sub == "mixer.experts.down_proj.weight" ||
	    sub == "mixer.switch_mlp.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (starts_with(sub, "mixer.experts.")) {
		constexpr size_t kPfxLen = 14u; /* strlen("mixer.experts.") */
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
				if (proj == "up_proj.weight")
					kind = "up";
				else if (proj == "down_proj.weight")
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
	if (sub == "self_attn.sinks" || sub == "self_attn.sinks.weight") {
		out_canon = pfx + "attn_sinks.weight";
		return true;
	}

	/* DeepSeek-family MLA attention (kv_a_proj_with_mqa emits [kv_lora_rank | rope] rows). */
	if (sub == "self_attn.q_a_proj.weight") {
		out_canon = pfx + "attn_q_a.weight";
		return true;
	}
	if (sub == "self_attn.q_a_proj.bias") {
		out_canon = pfx + "attn_q_a.bias";
		return true;
	}
	if (sub == "self_attn.q_a_layernorm.weight") {
		out_canon = pfx + "attn_q_a_norm.weight";
		return true;
	}
	if (sub == "self_attn.q_b_proj.weight") {
		out_canon = pfx + "attn_q_b.weight";
		return true;
	}
	if (sub == "self_attn.kv_a_proj_with_mqa.weight") {
		out_canon = pfx + "attn_kv_a_mqa.weight";
		return true;
	}
	if (sub == "self_attn.kv_a_proj_with_mqa.bias") {
		out_canon = pfx + "attn_kv_a_mqa.bias";
		return true;
	}
	if (sub == "self_attn.kv_a_layernorm.weight") {
		out_canon = pfx + "attn_kv_a_norm.weight";
		return true;
	}
	if (sub == "self_attn.kv_b_proj.weight") {
		out_canon = pfx + "attn_kv_b.weight";
		return true;
	}
	if (sub == "self_attn.embed_q.weight") {
		out_canon = pfx + "attn_k_b.weight";
		return true;
	}
	if (sub == "self_attn.unembed_out.weight") {
		out_canon = pfx + "attn_v_b.weight";
		return true;
	}

	if (sub == "linear_attn.in_proj_qkv.weight") {
		out_canon = pfx + "attn_qkv.weight";
		return true;
	}
	if (sub == "linear_attn.in_proj_qkvz.weight") {
		out_canon = pfx + "attn_qkvz.weight";
		return true;
	}
	if (sub == "linear_attn.in_proj_z.weight") {
		out_canon = pfx + "attn_gate.weight";
		return true;
	}
	if (sub == "linear_attn.in_proj_a.weight") {
		out_canon = pfx + "ssm_alpha.weight";
		return true;
	}
	if (sub == "linear_attn.in_proj_b.weight") {
		out_canon = pfx + "ssm_beta.weight";
		return true;
	}
	if (sub == "linear_attn.in_proj_ba.weight") {
		out_canon = pfx + "ssm_ba.weight";
		return true;
	}
	if (sub == "linear_attn.out_proj.weight") {
		out_canon = pfx + "ssm_out.weight";
		return true;
	}
	if (sub == "linear_attn.conv1d.weight") {
		out_canon = pfx + "ssm_conv1d.weight";
		return true;
	}
	if (sub == "linear_attn.A_log") {
		out_canon = pfx + "ssm_a";
		return true;
	}
	if (sub == "linear_attn.dt_bias") {
		out_canon = pfx + "ssm_dt.bias";
		return true;
	}
	if (sub == "linear_attn.norm.weight") {
		out_canon = pfx + "ssm_norm.weight";
		return true;
	}

	if (sub == "mlp.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up.weight";
		return true;
	}
	if (sub == "mlp.gate_up_proj.bias") {
		out_canon = pfx + "ffn_gate_up.bias";
		return true;
	}
	if (sub == "mlp.gate_proj.weight") {
		out_canon = pfx + "ffn_gate.weight";
		return true;
	}
	if (sub == "mlp.gate_proj.bias") {
		out_canon = pfx + "ffn_gate.bias";
		return true;
	}
	if (sub == "mlp.up_proj.weight") {
		out_canon = pfx + "ffn_up.weight";
		return true;
	}
	if (sub == "mlp.up_proj.bias") {
		out_canon = pfx + "ffn_up.bias";
		return true;
	}
	if (sub == "mlp.down_proj.weight") {
		out_canon = pfx + "ffn_down.weight";
		return true;
	}
	if (sub == "mlp.down_proj.bias") {
		out_canon = pfx + "ffn_down.bias";
		return true;
	}

	/* Meta Llama 4 dense & MoE feed_forward.* naming */
	if (sub == "feed_forward.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up.weight";
		return true;
	}
	if (sub == "feed_forward.gate_up_proj.bias") {
		out_canon = pfx + "ffn_gate_up.bias";
		return true;
	}
	if (sub == "feed_forward.gate_proj.weight") {
		out_canon = pfx + "ffn_gate.weight";
		return true;
	}
	if (sub == "feed_forward.gate_proj.bias") {
		out_canon = pfx + "ffn_gate.bias";
		return true;
	}
	if (sub == "feed_forward.up_proj.weight") {
		out_canon = pfx + "ffn_up.weight";
		return true;
	}
	if (sub == "feed_forward.up_proj.bias") {
		out_canon = pfx + "ffn_up.bias";
		return true;
	}
	if (sub == "feed_forward.down_proj.weight") {
		out_canon = pfx + "ffn_down.weight";
		return true;
	}
	if (sub == "feed_forward.down_proj.bias") {
		out_canon = pfx + "ffn_down.bias";
		return true;
	}
	if (sub == "feed_forward.w1.weight") {
		out_canon = pfx + "ffn_gate.weight";
		return true;
	}
	if (sub == "feed_forward.w3.weight") {
		out_canon = pfx + "ffn_up.weight";
		return true;
	}
	return false;
}

} /* namespace hf_detail */

} /* namespace cinder */
