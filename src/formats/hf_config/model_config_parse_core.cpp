/*
 * Cinder: formats/hf_config/model_config_parse_core.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"
#include "formats/encoder_model.h"
#include "core/glm5_model.h"
#include "core/mla_model.h"
#include <cerrno>
#include <cmath>

namespace cinder
{
using namespace cinder::hf_detail;

int hf_parse_model_config_json(const JsonValue &config_json, ModelConfig &out_cfg, std::string *err)
{
	out_cfg = ModelConfig{};
	const JsonValue *tc = pick_text_config(config_json);
	const JsonValue *rt = &config_json;

	std::string mtype;
	if (const JsonValue *mt = tc->find("model_type"); mt && mt->is_string())
		mtype = mt->as_string();
	else if (const JsonValue *mt2 = rt->find("model_type"); mt2 && mt2->is_string())
		mtype = mt2->as_string();

	bool handled = false;
	int src = hf_detail::parse_special_arch_config(config_json, tc, rt, mtype, out_cfg, handled,
	                                               err);
	if (src != 0)
		return src;
	if (handled)
		return 0;
	src = hf_detail::detect_model_arch(tc, rt, mtype, out_cfg, err);
	if (src != 0)
		return src;
	const bool is_gemma3_hf = (mtype == "gemma3" || mtype == "gemma3_text");
	if (is_gemma3_hf) {
		out_cfg.vocab_size = 262208u;
		out_cfg.n_layers = 26u;
		out_cfg.n_heads = 8u;
		out_cfg.n_kv_heads = 4u;
		out_cfg.head_dim = 256u;
		out_cfg.max_seq_len = 131072u;
		out_cfg.rope_theta = 1000000.0f;
		out_cfg.sliding_window = 4096u;
	}
	if (out_cfg.arch == ArchKind::MiniMaxM2) {
		out_cfg.rms_eps = 1e-6f;
		out_cfg.rope_theta = 5000000.0f;
	} else if (out_cfg.arch == ArchKind::Cohere) {
		out_cfg.rms_eps = 1e-5f;
		out_cfg.rope_theta = (mtype == "cohere2") ? 10000.0f : 500000.0f;
	} else if (out_cfg.arch == ArchKind::NemotronH) {
		out_cfg.rms_eps = 1e-5f;
		out_cfg.rope_theta = 10000.0f;
	} else if (out_cfg.arch == ArchKind::Lfm2) {
		out_cfg.rms_eps = 1e-5f;
		out_cfg.rope_theta = 1000000.0f;
		out_cfg.tied_embeddings = true;
	} else if (out_cfg.arch == ArchKind::GraniteHybrid) {
		out_cfg.rms_eps = 1e-6f;
		out_cfg.rope_theta = 10000.0f;
	} else if (out_cfg.arch == ArchKind::Bamba) {
		out_cfg.rms_eps = 1e-5f;
		out_cfg.rope_theta = 10000.0f;
	} else if (out_cfg.arch == ArchKind::Gemma3n) {
		out_cfg.vocab_size = 262400u;
		out_cfg.n_layers = 35u;
		out_cfg.d_model = 2048u;
		out_cfg.d_ff = 16384u;
		out_cfg.n_heads = 8u;
		out_cfg.n_kv_heads = 2u;
		out_cfg.max_seq_len = 32768u;
		out_cfg.rms_eps = 1e-6f;
		out_cfg.rope_theta = 1000000.0f;
		out_cfg.sliding_window = 512u;
		out_cfg.tied_embeddings = true;
	}

	get_u32_any(tc, rt, "vocab_size", out_cfg.vocab_size);
	get_u32_any(tc, rt, "num_hidden_layers", out_cfg.n_layers);
	if (out_cfg.arch == ArchKind::NemotronH) {
		if (const JsonValue *lbt = tc->find("layers_block_type");
		    lbt && lbt->is_array() && !lbt->as_array().empty()) {
			out_cfg.n_layers = static_cast<uint32_t>(lbt->as_array().size());
		} else {
			std::string pat;
			if (get_str_any(tc, rt, "hybrid_override_pattern", pat) && !pat.empty())
				out_cfg.n_layers = static_cast<uint32_t>(pat.size());
		}
	}
	constexpr uint32_t kMaxModelLayers = 4096u;
	if (out_cfg.n_layers > kMaxModelLayers) {
		set_err(err, "num_hidden_layers exceeds maximum supported layer count (4096)");
		return -EINVAL;
	}
	get_u32_any(tc, rt, "hidden_size", out_cfg.d_model);
	if (!get_u32_any(tc, rt, "intermediate_size", out_cfg.d_ff))
		get_u32_any(tc, rt, "block_ff_dim", out_cfg.d_ff);
	get_u32_any(tc, rt, "num_attention_heads", out_cfg.n_heads);
	const bool explicit_kv_heads =
		get_u32_any(tc, rt, "num_key_value_heads", out_cfg.n_kv_heads);
	if (out_cfg.n_kv_heads == 0u ||
	    (!explicit_kv_heads && out_cfg.n_heads > 0u && out_cfg.n_kv_heads > out_cfg.n_heads))
		out_cfg.n_kv_heads = out_cfg.n_heads;
	get_u32_any(tc, rt, "head_dim", out_cfg.head_dim);
	if (out_cfg.head_dim == 0u && out_cfg.n_heads > 0u)
		out_cfg.head_dim = out_cfg.d_model / out_cfg.n_heads;
	get_u32_any(tc, rt, "max_position_embeddings", out_cfg.max_seq_len);
	get_f32_any(tc, rt, "rms_norm_eps", out_cfg.rms_eps);
	if (out_cfg.arch == ArchKind::Cohere)
		get_f32_any(tc, rt, "layer_norm_eps", out_cfg.rms_eps);
	else if (out_cfg.arch == ArchKind::NemotronH)
		get_f32_any(tc, rt, "layer_norm_epsilon", out_cfg.rms_eps);
	else if (out_cfg.arch == ArchKind::Lfm2)
		get_f32_any(tc, rt, "norm_eps", out_cfg.rms_eps);
	if (!std::isfinite(out_cfg.rms_eps) || out_cfg.rms_eps <= 0.0f) {
		set_err(err, "invalid non-positive or non-finite norm epsilon in config.json");
		return -EINVAL;
	}
	bool has_explicit_rope_theta = get_f32_any(tc, rt, "rope_theta", out_cfg.rope_theta);
	if (out_cfg.arch == ArchKind::Gemma || out_cfg.arch == ArchKind::Gemma4 ||
	    out_cfg.arch == ArchKind::Gemma3n || out_cfg.arch == ArchKind::Cohere)
		out_cfg.tied_embeddings = true;
	if (!get_bool_any(tc, rt, "tie_word_embeddings", out_cfg.tied_embeddings))
		get_bool_any(tc, rt, "tie_embedding", out_cfg.tied_embeddings);
	get_bool_any(tc, rt, "attention_bias", out_cfg.has_qkv_bias);
	get_u32_any(tc, rt, "mtp_num_hidden_layers", out_cfg.n_mtp_layers);

	float partial_rotary = 1.0f;
	bool has_partial_rotary = get_f32_any(tc, rt, "partial_rotary_factor", partial_rotary);
	const JsonValue *rp_top = tc->find("rope_parameters");
	if ((!rp_top || !rp_top->is_object()) && rt != tc)
		rp_top = rt->find("rope_parameters");
	if (rp_top && rp_top->is_object()) {
		const JsonValue *rp_full = rp_top;
		if (const JsonValue *fa = rp_top->find("full_attention"); fa && fa->is_object())
			rp_full = fa;
		if (const JsonValue *th = rp_full->find("rope_theta"); th && th->is_number()) {
			out_cfg.rope_theta = static_cast<float>(th->as_double(out_cfg.rope_theta));
			has_explicit_rope_theta = true;
		}
		if (const JsonValue *prf = rp_full->find("partial_rotary_factor");
		    prf && prf->is_number()) {
			partial_rotary = static_cast<float>(prf->as_double(partial_rotary));
			has_partial_rotary = true;
		}
	}
	if (out_cfg.arch == ArchKind::Bamba && !has_partial_rotary) {
		partial_rotary = 0.5f;
		has_partial_rotary = true;
	}
	if (has_partial_rotary &&
	    (!std::isfinite(partial_rotary) || partial_rotary <= 0.0f || partial_rotary > 1.0f)) {
		set_err(err, "invalid partial_rotary_factor in config.json");
		return -EINVAL;
	}
	if (out_cfg.arch == ArchKind::Gemma4) {
		/* Gemma 4 global proportional RoPE spans global_head_dim (resolved below). */
		out_cfg.rotary_dim = out_cfg.head_dim;
	} else {
		out_cfg.rotary_dim =
			static_cast<uint32_t>(std::lround(out_cfg.head_dim * partial_rotary));
		if (has_partial_rotary &&
		    (out_cfg.rotary_dim < 2u || (out_cfg.rotary_dim & 1u) != 0u ||
		     out_cfg.rotary_dim > out_cfg.head_dim)) {
			set_err(err, "partial_rotary_factor yields invalid odd or out-of-range "
			             "rotary_dim");
			return -EINVAL;
		}
		if (out_cfg.arch == ArchKind::MiniMaxM2) {
			uint32_t explicit_rot_dim = 0u;
			if (get_u32_any(tc, rt, "rotary_dim", explicit_rot_dim)) {
				if (explicit_rot_dim < 2u || (explicit_rot_dim & 1u) != 0u ||
				    explicit_rot_dim > out_cfg.head_dim) {
					set_err(err,
					        "invalid rotary_dim in MiniMax-M2 config.json");
					return -EINVAL;
				}
				if (!has_partial_rotary)
					out_cfg.rotary_dim = explicit_rot_dim;
			}
		}
		if (out_cfg.rotary_dim == 0u || out_cfg.rotary_dim > out_cfg.head_dim)
			out_cfg.rotary_dim = out_cfg.head_dim;
	}

	out_cfg.rope_neox =
		(out_cfg.arch != ArchKind::Llama && out_cfg.arch != ArchKind::OrpheusTts &&
	         out_cfg.arch != ArchKind::Llama4 && out_cfg.arch != ArchKind::Cohere);

	if (!get_u32_any(tc, rt, "num_experts", out_cfg.n_experts) &&
	    !get_u32_any(tc, rt, "num_local_experts", out_cfg.n_experts))
		get_u32_any(tc, rt, "n_routed_experts", out_cfg.n_experts);
	if (!get_u32_any(tc, rt, "num_experts_per_tok", out_cfg.n_experts_used) &&
	    !get_u32_any(tc, rt, "experts_per_token", out_cfg.n_experts_used))
		get_u32_any(tc, rt, "top_k_experts", out_cfg.n_experts_used);
	if (out_cfg.arch == ArchKind::Gemma4) {
		bool enable_moe = (out_cfg.n_experts > 0u);
		if (get_bool_any(tc, rt, "enable_moe_block", enable_moe) && !enable_moe) {
			out_cfg.n_experts = 0u;
			out_cfg.n_experts_used = 0u;
		}
	}
	get_u32_any(tc, rt, "moe_intermediate_size", out_cfg.d_ff_expert);
	if (out_cfg.n_experts > 0u && out_cfg.d_ff_expert == 0u)
		out_cfg.d_ff_expert = out_cfg.d_ff;
	if (!get_u32_any(tc, rt, "shared_expert_intermediate_size", out_cfg.d_ff_shared) &&
	    !get_u32_any(tc, rt, "moe_shared_expert_intermediate_size", out_cfg.d_ff_shared))
		get_u32_any(tc, rt, "shared_intermediate_size", out_cfg.d_ff_shared);
	if (out_cfg.n_experts > 0u && out_cfg.arch == ArchKind::Qwen35)
		out_cfg.arch = ArchKind::Qwen35Moe;
	if (out_cfg.d_ff_shared > 0u)
		out_cfg.has_shared_expert = true;
	out_cfg.expert_weights_norm = true;
	get_bool_any(tc, rt, "norm_topk_prob", out_cfg.expert_weights_norm);
	if (out_cfg.arch == ArchKind::MiniMaxM2) {
		out_cfg.qk_norm_full_dim = true;
		out_cfg.has_qk_norm = true;
		out_cfg.moe_router_sigmoid = true;
		out_cfg.has_router_bias = true;
		out_cfg.norm_topk_prob = out_cfg.expert_weights_norm;
		out_cfg.n_group = 1u;
		out_cfg.topk_group = 1u;
		out_cfg.routed_scaling_factor = 1.0f;
	}
	src = hf_detail::parse_hybrid_and_ple_config(tc, rt, mtype, out_cfg, err);
	if (src != 0)
		return src;
	if (out_cfg.arch == ArchKind::DeepSeekMla) {
		const int mrc = mla_apply_hf_config(tc, rt, out_cfg, err);
		if (mrc != 0)
			return mrc;
	} else if (out_cfg.arch == ArchKind::Glm5Next) {
		const int grc = glm5_apply_hf_config(tc, rt, out_cfg, err);
		if (grc != 0)
			return grc;
	} else {
		src = hf_detail::parse_swa_and_arch_variants(tc, rt, mtype, out_cfg, err);
		if (src != 0)
			return src;
		src = hf_detail::parse_audio_vlm_config(rt, out_cfg, err);
		if (src != 0)
			return src;
		src = hf_detail::parse_gemma4_gemma3n_config(tc, rt, partial_rotary,
		                                             has_partial_rotary,
		                                             has_explicit_rope_theta, out_cfg, err);
		if (src != 0)
			return src;
		src = hf_detail::parse_rope_scaling_config(tc, rt, partial_rotary, out_cfg, err);
		if (src != 0)
			return src;
	}

	{
		const JsonValue *cands[] = {tc->find("rope_parameters"),
		                            tc->find("rope_scaling"),
		                            rt->find("rope_parameters"),
		                            rt->find("rope_scaling"),
		                            tc,
		                            rt};
		for (const JsonValue *c : cands) {
			if (!c || !c->is_object())
				continue;
			const JsonValue *ms = c->find("mrope_section");
			if (!ms || !ms->is_array() || ms->as_array().size() != 3u)
				continue;
			uint64_t sec[3] = {0u, 0u, 0u};
			bool ok = true;
			for (size_t i = 0u; i < 3u; i++) {
				const JsonValue &e = ms->as_array()[i];
				const int64_t x = e.as_int(-1);
				if (!e.is_number() || x < 0 ||
				    x > std::numeric_limits<int32_t>::max()) {
					ok = false;
					break;
				}
				sec[i] = static_cast<uint64_t>(x);
			}
			const uint64_t total = sec[0] + sec[1] + sec[2];
			if (!ok || total == 0u || total > out_cfg.rotary_dim / 2u)
				continue;
			out_cfg.mrope.enabled = true;
			for (size_t i = 0u; i < 3u; i++)
				out_cfg.mrope.section[i] = static_cast<uint32_t>(sec[i]);
			bool il = false;
			get_bool_any(c, nullptr, "mrope_interleaved", il);
			out_cfg.mrope.interleaved = il;
			break;
		}
		if (!json_i32_any(rt, tc, "image_token_id", out_cfg.image_token_id))
			json_i32_any(rt, tc, "image_token_index", out_cfg.image_token_id);
		json_i32_any(rt, tc, "vision_start_token_id", out_cfg.vision_start_token_id);
		json_i32_any(rt, tc, "vision_end_token_id", out_cfg.vision_end_token_id);
	}

	if (out_cfg.vocab_size == 0u || out_cfg.n_layers == 0u || out_cfg.d_model == 0u ||
	    out_cfg.n_heads == 0u || out_cfg.head_dim == 0u) {
		set_err(err, "incomplete model dimensions in config.json");
		return -EINVAL;
	}
	if (out_cfg.n_experts > 0u &&
	    (out_cfg.n_experts_used == 0u || out_cfg.n_experts_used > out_cfg.n_experts ||
	     out_cfg.d_ff_expert == 0u)) {
		set_err(err, "invalid MoE dimensions in config.json");
		return -EINVAL;
	}
	if (out_cfg.arch == ArchKind::Qwen3) {
		const int qrc = encoder_parse_hf_config(config_json, tc, out_cfg, err);
		if (qrc != 0)
			return qrc;
	}
	return 0;
}

} /* namespace cinder */
