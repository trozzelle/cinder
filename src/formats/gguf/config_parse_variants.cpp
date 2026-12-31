/*
 * Cinder: formats/gguf/config_parse_variants.cpp
 */

#include "formats/gguf/internal/gguf_internal.h"
#include <cerrno>
#include <cmath>

namespace cinder
{
using namespace cinder::gguf_detail;

namespace gguf_detail
{

int parse_gguf_arch_variants(const GgufFile &g, const std::string &p, const std::string &moe_blk,
                             uint32_t first_moe_layer, const std::vector<uint32_t> &ff_arr_all,
                             bool has_ff_arr, ModelConfig &out, std::string *err)
{
	auto find_tensor = [&](const std::string &k) { return g.find_tensor(k); };
	auto find_meta = [&](const std::string &k) { return g.find_meta(k); };
	auto get_string = [&](const std::string &k, std::string &v) { return g.get_string(k, v); };
	auto get_u32 = [&](const std::string &k, uint32_t &v) { return g.get_u32(k, v); };
	auto get_i32 = [&](const std::string &k, int32_t &v) { return g.get_i32(k, v); };
	auto get_f32 = [&](const std::string &k, float &v) { return g.get_f32(k, v); };
	auto get_bool = [&](const std::string &k, bool &v) { return g.get_bool(k, v); };
	auto get_u32_array = [&](const std::string &k, std::vector<uint32_t> &v) {
		return g.get_u32_array(k, v);
	};
	auto get_f32_array = [&](const std::string &k, std::vector<float> &v) {
		return g.get_f32_array(k, v);
	};
	auto get_u64_array = [&](const std::string &k, std::vector<uint64_t> &v) {
		return g.get_u64_array(k, v);
	};
	auto materialize_tensor = [&](const TensorView &tv, std::vector<uint8_t> &sc,
	                              const uint8_t **ptr, size_t *nb, std::string *e) {
		return g.materialize_tensor(tv, sc, ptr, nb, e);
	};
	(void)find_tensor;
	(void)find_meta;
	(void)get_string;
	(void)get_u32;
	(void)get_i32;
	(void)get_f32;
	(void)get_bool;
	(void)get_u32_array;
	(void)get_f32_array;
	(void)get_u64_array;
	(void)materialize_tensor;

	if (out.arch == ArchKind::Gemma) {
		out.embed_scale = std::sqrt(static_cast<float>(out.d_model));
		out.ffn_act = FfnActivation::GeGluTanh;
		const bool has_gemma_post_norms =
			(find_tensor("blk.0.attn_post_norm.weight") != nullptr ||
		         find_tensor("blk.0.post_attention_norm.weight") != nullptr) &&
			(find_tensor("blk.0.ffn_post_norm.weight") != nullptr ||
		         find_tensor("blk.0.post_ffw_norm.weight") != nullptr);
		out.has_post_norms = (out.arch_name != "gemma") || has_gemma_post_norms;

		if (get_f32(p + "attn_logit_softcapping", out.attn_logit_softcap)) {
			if (!std::isfinite(out.attn_logit_softcap) ||
			    out.attn_logit_softcap < 0.0f) {
				set_err(err, "invalid negative or non-finite '" + p +
				                     "attn_logit_softcapping'");
				return -EINVAL;
			}
		}
		if (get_f32(p + "final_logit_softcapping", out.final_logit_softcap)) {
			if (!std::isfinite(out.final_logit_softcap) ||
			    out.final_logit_softcap < 0.0f) {
				set_err(err, "invalid negative or non-finite '" + p +
				                     "final_logit_softcapping'");
				return -EINVAL;
			}
		}
		if (get_f32(p + "rope.freq_base_swa", out.rope_theta_local)) {
			if (!std::isfinite(out.rope_theta_local) || out.rope_theta_local < 0.0f) {
				set_err(err, "invalid negative or non-finite '" + p +
				                     "rope.freq_base_swa'");
				return -EINVAL;
			}
		}

		if (out.sliding_window > 0u && out.layer_sliding_windows.empty()) {
			if (out.arch_name == "gemma2") {
				out.layer_sliding_windows.resize(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++)
					out.layer_sliding_windows[l] =
						((l & 1u) == 0u) ? out.sliding_window : 0u;
			} else if (out.arch_name == "gemma3") {
				out.layer_sliding_windows.resize(out.n_layers, 0u);
				for (uint32_t l = 0u; l < out.n_layers; l++)
					out.layer_sliding_windows[l] =
						(((l + 1u) % 6u) == 0u) ? 0u : out.sliding_window;
			}
		}
		if (out.arch_name == "gemma3" && out.has_any_swa() && out.rope_theta_local == 0.0f)
			out.rope_theta_local = 10000.0f;

		float explicit_scale = 0.0f;
		float qpas = 0.0f;
		if (get_f32(p + "attention.scale", explicit_scale)) {
			if (!std::isfinite(explicit_scale) || explicit_scale <= 0.0f) {
				set_err(err, "invalid non-positive or non-finite '" + p +
				                     "attention.scale'");
				return -EINVAL;
			}
			out.attn_scale_override = explicit_scale;
		} else if (get_f32(p + "attention.query_pre_attn_scalar", qpas)) {
			if (!std::isfinite(qpas) || qpas <= 0.0f) {
				set_err(err, "invalid non-positive or non-finite '" + p +
				                     "attention.query_pre_attn_scalar'");
				return -EINVAL;
			}
			out.attn_scale_override = 1.0f / std::sqrt(qpas);
		} else if (out.arch_name == "gemma2" && out.d_model == 4608u &&
		           out.n_heads == 32u && out.head_dim == 128u) {
			out.attn_scale_override = 1.0f / std::sqrt(144.0f);
		} else if (out.arch_name == "gemma3" && out.d_model == 5376u &&
		           out.n_heads == 32u && out.head_dim == 128u) {
			out.attn_scale_override = 1.0f / std::sqrt(168.0f);
		}
	}

	if (out.arch == ArchKind::MiniMaxM2) {
		out.qk_norm_full_dim = true;
		out.has_qk_norm = true;
		out.moe_router_sigmoid = true;
		out.has_router_bias = true;
		out.n_group = 1u;
		out.topk_group = 1u;
		uint32_t gating_func = 2u;
		if (get_u32(p + "expert_gating_func", gating_func)) {
			if (gating_func == 1u) {
				if (find_tensor(moe_blk + "exp_probs_b.bias") != nullptr) {
					set_err(err, "softmax expert_gating_func cannot "
					             "carry an exp_probs_b correction bias");
					return -EINVAL;
				}
				out.moe_router_sigmoid = false;
				out.has_router_bias = false;
			} else if (gating_func == 2u) {
				out.moe_router_sigmoid = true;
			} else {
				set_err(err, "unsupported '" + p + "expert_gating_func' (" +
				                     std::to_string(gating_func) + ")");
				return -ENOTSUP;
			}
		}
		if (!std::isfinite(out.expert_weights_scale) || out.expert_weights_scale <= 0.0f) {
			set_err(err, "invalid non-positive or non-finite '" + p +
			                     "expert_weights_scale'");
			return -EINVAL;
		}
		out.norm_topk_prob = out.expert_weights_norm;
		out.routed_scaling_factor = out.expert_weights_scale;
	}

	if (out.arch == ArchKind::Cohere) {
		out.use_layer_norm = true;
		out.parallel_attn_ffn = true;
		out.tied_embeddings = (find_tensor("output.weight") == nullptr);
		if (get_f32(p + "logit_scale", out.logit_scale)) {
			if (!std::isfinite(out.logit_scale) || out.logit_scale <= 0.0f) {
				set_err(err, "invalid non-positive or non-finite '" + p +
				                     "logit_scale'");
				return -EINVAL;
			}
		}
		if (find_tensor("blk.0.attn_q_norm.weight") != nullptr) {
			out.has_qk_norm = true;
			out.qk_norm_per_head_layernorm = true;
		}
		if (out.arch_name == "cohere2") {
			if (out.sliding_window == 0u &&
			    find_meta(p + "attention.sliding_window") == nullptr)
				out.sliding_window = 4096u;
			if (out.sliding_window > 0u && out.layer_sliding_windows.empty()) {
				std::vector<uint32_t> pat;
				uint32_t period = 4u;
				if (get_u32_array(p + "attention.sliding_window_pattern", pat)) {
					if (pat.size() != out.n_layers) {
						set_err(err, "'" + p +
						                     "attention.sliding_window_"
						                     "pattern' array length "
						                     "must match block_count");
						return -EINVAL;
					}
					out.layer_sliding_windows.resize(out.n_layers, 0u);
					for (uint32_t l = 0u; l < out.n_layers; l++)
						out.layer_sliding_windows[l] =
							(pat[l] != 0u) ? out.sliding_window : 0u;
				} else {
					if (get_u32(p + "attention.sliding_window_pattern",
					            period) &&
					    period == 0u) {
						set_err(err, "invalid zero '" + p +
						                     "attention.sliding_window_"
						                     "pattern'");
						return -EINVAL;
					}
					out.layer_sliding_windows.resize(out.n_layers, 0u);
					for (uint32_t l = 0u; l < out.n_layers; l++) {
						const bool is_full = (((l + 1u) % period) == 0u);
						out.layer_sliding_windows[l] =
							is_full ? 0u : out.sliding_window;
					}
				}
			}
			out.layer_use_rope.resize(out.n_layers, 1u);
			for (uint32_t l = 0u; l < out.n_layers; l++)
				out.layer_use_rope[l] = out.is_swa_layer(l) ? 1u : 0u;
		}
	}

	if (out.arch == ArchKind::NemotronH) {
		out.single_sublayer_blocks = true;
		out.ffn_act = FfnActivation::ReLU2;
		out.moe_ffn_act = FfnActivation::ReLU2;
		out.layer_use_rope.assign(out.n_layers, 0u);
		get_u32(p + "moe_latent_size", out.moe_latent_size);

		if (has_ff_arr && ff_arr_all.size() >= out.n_layers) {
			uint32_t max_ff = 0u;
			bool varies = false;
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				if (ff_arr_all[l] > 0u) {
					if (max_ff == 0u)
						max_ff = ff_arr_all[l];
					else if (ff_arr_all[l] != max_ff)
						varies = true;
					if (ff_arr_all[l] > max_ff)
						max_ff = ff_arr_all[l];
				}
			}
			if (max_ff > 0u)
				out.d_ff = max_ff;
			if (varies) {
				out.layer_d_ff.assign(ff_arr_all.begin(),
				                      ff_arr_all.begin() + out.n_layers);
			}
		}

		if (out.n_experts > 0u) {
			out.layer_is_moe.resize(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++)
				out.layer_is_moe[l] =
					(out.layer_kinds[l] == LayerKind::MoeOnly) ? 1u : 0u;
			out.moe_router_sigmoid = true;
			out.has_router_bias =
				(find_tensor(moe_blk + "exp_probs_b.bias") != nullptr);
			out.n_group = 1u;
			out.topk_group = 1u;
			get_u32(p + "expert_group_count", out.n_group);
			get_u32(p + "expert_group_used_count", out.topk_group);
			if (out.n_group == 0u)
				out.n_group = 1u;
			if (out.topk_group == 0u)
				out.topk_group = out.n_group;
			out.norm_topk_prob = out.expert_weights_norm;
			out.routed_scaling_factor = out.expert_weights_scale;
		}
	}

	if (out.arch == ArchKind::Lfm2) {
		out.shortconv_l_cache = 3u;
		get_u32(p + "shortconv.l_cache", out.shortconv_l_cache);
		if (out.shortconv_l_cache == 0u) {
			set_err(err, "invalid zero '" + p + "shortconv.l_cache'");
			return -EINVAL;
		}
		if (out.sliding_window > 0u && out.layer_sliding_windows.empty()) {
			out.layer_sliding_windows.resize(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++)
				out.layer_sliding_windows[l] =
					(out.layer_kinds[l] == LayerKind::FullAttention)
						? out.sliding_window
						: 0u;
		}
		if (out.n_experts > 0u) {
			out.first_k_dense_replace = first_moe_layer;
			out.layer_is_moe.resize(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++)
				out.layer_is_moe[l] = (l >= first_moe_layer) ? 1u : 0u;
			out.moe_router_sigmoid = true;
			out.has_router_bias =
				(find_tensor(moe_blk + "exp_probs_b.bias") != nullptr);
			out.n_group = 1u;
			out.topk_group = 1u;
			out.norm_topk_prob = out.expert_weights_norm;
			out.routed_scaling_factor = out.expert_weights_scale;
		}
	}

	if (out.arch == ArchKind::GraniteHybrid) {
		bool rope_finetuned = true;
		get_bool(p + "rope.scaling.finetuned", rope_finetuned);
		if (!rope_finetuned)
			out.layer_use_rope.assign(out.n_layers, 0u);

		if (get_f32(p + "embedding_scale", out.embed_scale) &&
		    (!std::isfinite(out.embed_scale) || out.embed_scale <= 0.0f)) {
			set_err(err, "invalid '" + p + "embedding_scale'");
			return -EINVAL;
		}
		if (get_f32(p + "residual_scale", out.residual_scale) &&
		    !std::isfinite(out.residual_scale)) {
			set_err(err, "invalid '" + p + "residual_scale'");
			return -EINVAL;
		}
		float attn_sc = 0.0f;
		if (get_f32(p + "attention.scale", attn_sc)) {
			if (!std::isfinite(attn_sc) || attn_sc <= 0.0f) {
				set_err(err, "invalid '" + p + "attention.scale'");
				return -EINVAL;
			}
			out.attn_scale_override = attn_sc;
		}
		/* Granite GGUF stores logit_scale as a DIVISOR (matching HF logits_scaling). */
		float logit_div = 0.0f;
		if (get_f32(p + "logit_scale", logit_div)) {
			if (!std::isfinite(logit_div) || logit_div <= 0.0f) {
				set_err(err, "invalid '" + p + "logit_scale'");
				return -EINVAL;
			}
			out.logit_scale = 1.0f / logit_div;
		}
		if (out.n_experts > 0u) {
			out.moe_softmax_after_topk = true;
			out.norm_topk_prob = true;
			out.expert_weights_norm = true;
			out.routed_scaling_factor = out.expert_weights_scale;
		}
	}
	return 0;
}

} /* namespace gguf_detail */

} /* namespace cinder */
