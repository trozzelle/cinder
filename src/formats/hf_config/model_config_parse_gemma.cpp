/*
 * Cinder: formats/hf_config/model_config_parse_gemma.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"
#include "core/rope_math.h"
#include <algorithm>
#include <cerrno>
#include <cmath>

namespace cinder
{
using namespace cinder::hf_detail;

namespace hf_detail
{

int parse_audio_vlm_config(const JsonValue *rt, ModelConfig &out_cfg, std::string *err)
{
	/* Parse optional audio_config (Gemma 4 E2B/E4B USM Conformer or Qwen2.5-Omni) */
	const JsonValue *thinker_cfg = rt->find("thinker_config");
	if (thinker_cfg && !thinker_cfg->is_object())
		thinker_cfg = nullptr;
	const JsonValue *ac = rt->find("audio_config");
	if ((!ac || !ac->is_object()) && thinker_cfg)
		ac = thinker_cfg->find("audio_config");
	if (ac && ac->is_object()) {
		std::string amtype;
		if (const JsonValue *mt = ac->find("model_type"); mt && mt->is_string())
			amtype = mt->as_string();
		if (out_cfg.arch == ArchKind::Gemma4 || amtype == "gemma4_audio") {
			AudioVlmConfig &av = out_cfg.audio_vlm;
			av = AudioVlmConfig{};
			av.arch = AudioVlmArch::Gemma4Conformer;
			av.out_hidden_size = out_cfg.d_model;
			get_u32_any(ac, ac, "hidden_size", av.hidden_size);
			get_u32_any(ac, ac, "num_hidden_layers", av.num_hidden_layers);
			get_u32_any(ac, ac, "num_attention_heads", av.num_attention_heads);
			if (av.num_attention_heads > 0u)
				av.head_dim = av.hidden_size / av.num_attention_heads;
			av.intermediate_size = 4u * av.hidden_size;
			get_u32_any(ac, ac, "intermediate_size", av.intermediate_size);
			get_u32_any(ac, ac, "conv_kernel_size", av.conv_kernel_size);
			get_u32_any(ac, ac, "output_proj_dims", av.output_proj_dims);
			get_u32_any(ac, ac, "attention_chunk_size", av.attention_chunk_size);
			get_u32_any(ac, ac, "attention_context_left", av.attention_context_left);
			get_u32_any(ac, ac, "attention_context_right", av.attention_context_right);
			get_f32_any(ac, ac, "attention_logit_cap", av.attention_logit_cap);
			get_f32_any(ac, ac, "residual_weight", av.residual_weight);
			get_f32_any(ac, ac, "rms_norm_eps", av.rms_norm_eps);
			get_bool_any(ac, ac, "use_clipped_linears", av.use_clipped_linears);
			if (const JsonValue *sc = ac->find("subsampling_conv_channels");
			    sc && sc->is_array() && sc->as_array().size() == 2u) {
				const int64_t c0 = sc->as_array()[0].as_int(-1);
				const int64_t c1 = sc->as_array()[1].as_int(-1);
				if (c0 < 1 || c0 > 4096 || c1 < 1 || c1 > 4096) {
					set_err(err, "invalid "
					             "audio_config.subsampling_conv_channels");
					return -EINVAL;
				}
				av.subsampling_conv_channels[0] = static_cast<uint32_t>(c0);
				av.subsampling_conv_channels[1] = static_cast<uint32_t>(c1);
			}
			get_u32_any(ac, ac, "num_mel_bins", av.n_mels);
			json_i32_any(rt, rt, "audio_token_id", av.audio_token_id);
			json_i32_any(rt, rt, "boa_token_id", av.boa_token_id);
			json_i32_any(rt, rt, "eoa_token_id", av.eoa_token_id);
			if (!av.valid()) {
				set_err(err, "invalid Gemma 4 audio_config in config.json");
				return -EINVAL;
			}
		} else if (amtype == "qwen2_5_omni_audio_encoder" ||
		           amtype == "qwen2_audio_encoder") {
			AudioVlmConfig &av = out_cfg.audio_vlm;
			av = AudioVlmConfig{};
			av.arch = AudioVlmArch::Qwen25Omni;
			av.n_fft = 400u;
			av.win_length = 400u;
			av.hop_length = 160u;
			av.f_min_hz = 0.0f;
			av.f_max_hz = 8000.0f;
			av.out_hidden_size = out_cfg.d_model;
			get_u32_any(ac, ac, "d_model", av.hidden_size);
			get_u32_any(ac, ac, "encoder_layers", av.num_hidden_layers);
			get_u32_any(ac, ac, "encoder_attention_heads", av.num_attention_heads);
			get_u32_any(ac, ac, "encoder_ffn_dim", av.intermediate_size);
			get_u32_any(ac, ac, "num_mel_bins", av.n_mels);
			get_u32_any(ac, ac, "output_dim", av.out_hidden_size);
			if (av.num_attention_heads > 0u)
				av.head_dim = av.hidden_size / av.num_attention_heads;
			const JsonValue *tok_src = thinker_cfg ? thinker_cfg : rt;
			json_i32_any(tok_src, rt, "audio_token_index", av.audio_token_id);
			json_i32_any(tok_src, rt, "audio_token_id", av.audio_token_id);
			json_i32_any(tok_src, rt, "audio_start_token_id", av.boa_token_id);
			json_i32_any(tok_src, rt, "audio_end_token_id", av.eoa_token_id);
			if (!av.valid()) {
				set_err(err, "invalid Qwen2.5-Omni audio_config in config.json");
				return -EINVAL;
			}
		}
	}

	return 0;
}

int parse_gemma4_gemma3n_config(const JsonValue *tc, const JsonValue *rt, float &partial_rotary,
                                bool &has_partial_rotary, bool has_explicit_rope_theta,
                                ModelConfig &out_cfg, std::string *err)
{
	auto find_val_any = [&](const char *k) -> const JsonValue * {
		return hf_detail::find_val_any(tc, rt, k);
	};

	if (out_cfg.arch == ArchKind::Gemma4) {
		out_cfg.embed_scale = std::sqrt(static_cast<float>(out_cfg.d_model));
		out_cfg.ffn_act = FfnActivation::GeGluTanh;
		out_cfg.has_post_norms = true;
		out_cfg.has_qk_norm = true;
		out_cfg.has_v_norm_weightless = true;
		out_cfg.has_layer_scalar = true;
		out_cfg.attn_scale_override = 1.0f;

		if (get_f32_any(tc, rt, "final_logit_softcapping", out_cfg.final_logit_softcap)) {
			if (!std::isfinite(out_cfg.final_logit_softcap) ||
			    out_cfg.final_logit_softcap < 0.0f) {
				set_err(err, "invalid negative or non-finite "
				             "final_logit_softcapping in config.json");
				return -EINVAL;
			}
		}

		/* Default Gemma 4 5:1 SWA:full pattern with last layer forced full. */
		if (out_cfg.sliding_window > 0u && out_cfg.layer_sliding_windows.empty()) {
			out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
				const bool is_full =
					(((l + 1u) % 6u) == 0u) || (l + 1u == out_cfg.n_layers);
				out_cfg.layer_sliding_windows[l] =
					is_full ? 0u : out_cfg.sliding_window;
			}
		} else if (!out_cfg.layer_sliding_windows.empty()) {
			/* Upstream Gemma4TextConfig.__post_init__ forces the final layer to full_attention. */
			out_cfg.layer_sliding_windows.back() = 0u;
		}
		if (out_cfg.has_any_swa() && out_cfg.rope_theta_local == 0.0f)
			out_cfg.rope_theta_local = 10000.0f;

		/* Cross-layer KV sharing (trailing num_kv_shared_layers). */
		uint32_t shared_kv_layers = 0u;
		get_u32_any(tc, rt, "num_kv_shared_layers", shared_kv_layers);
		if (shared_kv_layers >= out_cfg.n_layers) {
			set_err(err, "invalid num_kv_shared_layers >= num_hidden_layers");
			return -EINVAL;
		}
		if (shared_kv_layers > 0u) {
			const uint32_t first_shared = out_cfg.n_layers - shared_kv_layers;
			int32_t last_swa = -1;
			int32_t last_full = -1;
			for (uint32_t l = 0u; l < first_shared; l++) {
				if (out_cfg.is_swa_layer(l))
					last_swa = static_cast<int32_t>(l);
				else
					last_full = static_cast<int32_t>(l);
			}
			out_cfg.layer_kv_source.assign(out_cfg.n_layers, -1);
			for (uint32_t l = first_shared; l < out_cfg.n_layers; l++) {
				const int32_t src = out_cfg.is_swa_layer(l) ? last_swa : last_full;
				if (src < 0) {
					set_err(err, "Gemma 4 shared KV layer " +
					                     std::to_string(l) +
					                     " has no preceding unshared "
					                     "layer of matching type");
					return -EINVAL;
				}
				out_cfg.layer_kv_source[l] = src;
			}
		}

		/* Heterogeneous head_dim vs global_head_dim. */
		const uint32_t swa_hd = out_cfg.head_dim;
		uint32_t global_hd = swa_hd;
		get_u32_any(tc, rt, "global_head_dim", global_hd);
		if (swa_hd == 0u || (swa_hd & 1u) != 0u || global_hd == 0u ||
		    (global_hd & 1u) != 0u) {
			set_err(err, "invalid Gemma 4 head_dim / global_head_dim");
			return -EINVAL;
		}
		out_cfg.head_dim = global_hd;
		out_cfg.rotary_dim = global_hd;
		if (swa_hd != global_hd && out_cfg.has_any_swa()) {
			out_cfg.layer_head_dims.assign(out_cfg.n_layers, global_hd);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
				out_cfg.layer_head_dims[l] =
					out_cfg.is_swa_layer(l) ? swa_hd : global_hd;
		}

		/* attention_k_eq_v and optional num_global_key_value_heads. */
		get_bool_any(tc, rt, "attention_k_eq_v", out_cfg.attention_k_eq_v);
		uint32_t global_kvh = out_cfg.n_kv_heads;
		if (out_cfg.attention_k_eq_v &&
		    get_u32_any(tc, rt, "num_global_key_value_heads", global_kvh) &&
		    global_kvh > 0u) {
			if ((out_cfg.n_heads % global_kvh) != 0u) {
				set_err(err, "Gemma 4 num_attention_heads not divisible "
				             "by num_global_key_value_heads");
				return -EINVAL;
			}
			if (global_kvh != out_cfg.n_kv_heads) {
				out_cfg.layer_n_kv_heads.assign(out_cfg.n_layers, global_kvh);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
					out_cfg.layer_n_kv_heads[l] = out_cfg.is_swa_layer(l)
					                                      ? out_cfg.n_kv_heads
					                                      : global_kvh;
			}
		}

		/* Double-wide MLP on KV-shared layers. */
		bool double_wide = false;
		get_bool_any(tc, rt, "use_double_wide_mlp", double_wide);
		if (double_wide && shared_kv_layers > 0u) {
			uint32_t dff2 = 0u;
			if (__builtin_mul_overflow(out_cfg.d_ff, 2u, &dff2)) {
				set_err(err, "Gemma 4 double-wide intermediate_size "
				             "overflow");
				return -EINVAL;
			}
			out_cfg.layer_d_ff.assign(out_cfg.n_layers, out_cfg.d_ff);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
				if (!out_cfg.layer_owns_kv(l))
					out_cfg.layer_d_ff[l] = dff2;
		}

		/* Parallel Dense GeGLU + Routed GeGLU MoE (26B-A4B). */
		if (out_cfg.n_experts > 0u) {
			out_cfg.moe_parallel_dense = true;
			out_cfg.moe_router_rms_scale = true;
			out_cfg.moe_ffn_act = FfnActivation::GeGluTanh;
			out_cfg.norm_topk_prob = true;
			out_cfg.expert_weights_norm = true;
			out_cfg.routed_scaling_factor = 1.0f;
		} else {
			out_cfg.d_ff_expert = 0u;
		}

		/* Stateless token PLE (E2B / E4B). */
		get_u32_any(tc, rt, "hidden_size_per_layer_input", out_cfg.gemma4_ple_dim);
		if (out_cfg.gemma4_ple_dim > 0u) {
			get_u32_any(tc, rt, "vocab_size_per_layer_input",
			            out_cfg.gemma4_ple_vocab_size);
			if (out_cfg.gemma4_ple_vocab_size == 0u)
				out_cfg.gemma4_ple_vocab_size = out_cfg.vocab_size;
		}

		/* Upstream Gemma4TextConfig default full_attention proportional RoPE when omitted. */
		const bool has_explicit_rope_cfg = (find_val_any("rope_parameters") != nullptr ||
		                                    find_val_any("rope_scaling") != nullptr);
		if (!has_explicit_rope_theta)
			out_cfg.rope_theta = 1000000.0f;
		if (!has_explicit_rope_cfg && !has_partial_rotary) {
			partial_rotary = 0.25f;
			has_partial_rotary = true;
		}
		if (has_partial_rotary && partial_rotary < 1.0f) {
			out_cfg.rope_scaling.type = RopeScalingType::Proportional;
			out_cfg.rope_scaling.partial_rotary_factor = partial_rotary;
			std::vector<float> tmp_inv;
			float tmp_ms = 1.0f;
			if (compute_rope_inv_freq(out_cfg.rotary_dim, out_cfg.rope_theta,
			                          out_cfg.rope_scaling, tmp_inv, tmp_ms) != 0) {
				set_err(err, "invalid Gemma 4 proportional RoPE parameters "
				             "in config.json");
				return -EINVAL;
			}
		}
	}

	if (out_cfg.arch == ArchKind::Gemma3n) {
		out_cfg.embed_scale = std::sqrt(static_cast<float>(out_cfg.d_model));
		out_cfg.ffn_act = FfnActivation::GeGluTanh;
		out_cfg.has_post_norms = true;
		out_cfg.has_qk_norm = true;
		out_cfg.has_v_norm_weightless = true;
		out_cfg.has_layer_scalar = false;
		out_cfg.attn_scale_override = 1.0f;

		out_cfg.final_logit_softcap = 30.0f;
		const JsonValue *fls = tc->find("final_logit_softcapping");
		if (!fls && rt != tc)
			fls = rt->find("final_logit_softcapping");
		if (fls) {
			if (fls->is_null()) {
				out_cfg.final_logit_softcap = 0.0f;
			} else if (get_f32_any(tc, rt, "final_logit_softcapping",
			                       out_cfg.final_logit_softcap)) {
				if (!std::isfinite(out_cfg.final_logit_softcap) ||
				    out_cfg.final_logit_softcap < 0.0f) {
					set_err(err, "invalid negative or non-finite "
					             "final_logit_softcapping in "
					             "config.json");
					return -EINVAL;
				}
			}
		}

		/* MatFormer: intermediate_size may be a scalar or a per-layer array. */
		if (const JsonValue *is_v = find_val_any("intermediate_size");
		    is_v && is_v->is_array()) {
			const auto &arr = is_v->as_array();
			if (arr.size() != out_cfg.n_layers) {
				set_err(err, "Gemma 3n intermediate_size array length must "
				             "match num_hidden_layers");
				return -EINVAL;
			}
			out_cfg.layer_d_ff.resize(out_cfg.n_layers, 0u);
			uint32_t max_dff = 0u;
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
				const int64_t v = arr[l].as_int(-1);
				if (!arr[l].is_number() || v <= 0 ||
				    v > static_cast<int64_t>(
						std::numeric_limits<uint32_t>::max())) {
					set_err(err, "invalid entry in Gemma 3n "
					             "intermediate_size array");
					return -EINVAL;
				}
				const uint32_t u = static_cast<uint32_t>(v);
				out_cfg.layer_d_ff[l] = u;
				if (u > max_dff)
					max_dff = u;
			}
			out_cfg.d_ff = max_dff;
		}

		/* Default Gemma 3n 4:1 SWA:full pattern ((l + 1) % 5 == 0 -> full). */
		if (out_cfg.sliding_window > 0u && out_cfg.layer_sliding_windows.empty()) {
			out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
				const bool is_full = (((l + 1u) % 5u) == 0u);
				out_cfg.layer_sliding_windows[l] =
					is_full ? 0u : out_cfg.sliding_window;
			}
		}
		if (out_cfg.has_any_swa() && out_cfg.rope_theta_local == 0.0f)
			out_cfg.rope_theta_local = 10000.0f;
		if (!has_explicit_rope_theta)
			out_cfg.rope_theta = 1000000.0f;

		/* Cross-layer KV sharing (trailing num_kv_shared_layers). */
		uint32_t shared_kv_layers = (out_cfg.n_layers > 15u) ? 15u : 0u;
		get_u32_any(tc, rt, "num_kv_shared_layers", shared_kv_layers);
		if (shared_kv_layers >= out_cfg.n_layers) {
			set_err(err, "invalid num_kv_shared_layers >= num_hidden_layers");
			return -EINVAL;
		}
		if (shared_kv_layers > 0u) {
			const uint32_t first_shared = out_cfg.n_layers - shared_kv_layers;
			int32_t last_swa = -1;
			int32_t last_full = -1;
			for (uint32_t l = 0u; l < first_shared; l++) {
				if (out_cfg.is_swa_layer(l))
					last_swa = static_cast<int32_t>(l);
				else
					last_full = static_cast<int32_t>(l);
			}
			out_cfg.layer_kv_source.assign(out_cfg.n_layers, -1);
			for (uint32_t l = first_shared; l < out_cfg.n_layers; l++) {
				const int32_t src = out_cfg.is_swa_layer(l) ? last_swa : last_full;
				if (src < 0) {
					set_err(err, "Gemma 3n shared KV layer " +
					                     std::to_string(l) +
					                     " has no preceding unshared "
					                     "layer of matching type");
					return -EINVAL;
				}
				out_cfg.layer_kv_source[l] = src;
			}
		}

		/* AltUp & Laurel geometry. */
		out_cfg.altup_num_inputs = 4u;
		get_u32_any(tc, rt, "altup_num_inputs", out_cfg.altup_num_inputs);
		out_cfg.altup_active_idx = 0u;
		get_u32_any(tc, rt, "altup_active_idx", out_cfg.altup_active_idx);
		out_cfg.altup_correct_scale = true;
		get_bool_any(tc, rt, "altup_correct_scale", out_cfg.altup_correct_scale);
		if (out_cfg.altup_num_inputs < 2u ||
		    out_cfg.altup_num_inputs > ModelConfig::kMaxAltUpInputs ||
		    out_cfg.altup_active_idx >= out_cfg.altup_num_inputs) {
			set_err(err, "invalid Gemma 3n altup_num_inputs or "
			             "altup_active_idx in config.json");
			return -EINVAL;
		}
		uint32_t res_dim_check = 0u;
		if (__builtin_mul_overflow(out_cfg.d_model, out_cfg.altup_num_inputs,
		                           &res_dim_check)) {
			set_err(err, "Gemma 3n altup residual_dim overflow");
			return -EINVAL;
		}

		out_cfg.laurel_rank = 64u;
		get_u32_any(tc, rt, "laurel_rank", out_cfg.laurel_rank);
		if (out_cfg.laurel_rank == 0u) {
			set_err(err, "invalid zero Gemma 3n laurel_rank in config.json");
			return -EINVAL;
		}

		/* Gaussian Top-K activation sparsity pattern (default: first 10 layers 0.95 when L > 10). */
		const JsonValue *asp = find_val_any("activation_sparsity_pattern");
		out_cfg.layer_activation_sparsity_std_mul.assign(
			out_cfg.n_layers, -std::numeric_limits<float>::infinity());
		if (asp && !asp->is_null()) {
			if (asp->is_array()) {
				const auto &arr = asp->as_array();
				if (arr.size() != out_cfg.n_layers) {
					set_err(err, "Gemma 3n activation_sparsity_pattern "
					             "length must match num_hidden_layers");
					return -EINVAL;
				}
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					if (!arr[l].is_number()) {
						set_err(err, "invalid non-numeric entry in "
						             "activation_sparsity_pattern");
						return -EINVAL;
					}
					const float s = static_cast<float>(arr[l].as_double(-1.0));
					if (!std::isfinite(s) || s < 0.0f || s >= 1.0f) {
						set_err(err, "activation_sparsity_pattern "
						             "values must be in [0, 1)");
						return -EINVAL;
					}
					if (s > 0.0f)
						out_cfg.layer_activation_sparsity_std_mul[l] =
							normal_icdf_f32(s);
				}
			} else if (asp->is_number()) {
				const float s = static_cast<float>(asp->as_double(-1.0));
				if (!std::isfinite(s) || s < 0.0f || s >= 1.0f) {
					set_err(err, "activation_sparsity_pattern scalar "
					             "must be in [0, 1)");
					return -EINVAL;
				}
				if (s > 0.0f) {
					const float m = normal_icdf_f32(s);
					out_cfg.layer_activation_sparsity_std_mul.assign(
						out_cfg.n_layers, m);
				}
			} else {
				set_err(err, "invalid activation_sparsity_pattern type in "
				             "config.json");
				return -EINVAL;
			}
		} else if (out_cfg.n_layers > 10u) {
			const float m95 = normal_icdf_f32(0.95f);
			for (uint32_t l = 0u; l < 10u; l++)
				out_cfg.layer_activation_sparsity_std_mul[l] = m95;
		}

		/* Stateless token PLE (defaults: dim 256, vocab min(262144, vocab_size)). */
		out_cfg.gemma4_ple_dim = 256u;
		get_u32_any(tc, rt, "hidden_size_per_layer_input", out_cfg.gemma4_ple_dim);
		if (out_cfg.gemma4_ple_dim > 0u) {
			out_cfg.gemma4_ple_vocab_size =
				std::min<uint32_t>(262144u, out_cfg.vocab_size);
			get_u32_any(tc, rt, "vocab_size_per_layer_input",
			            out_cfg.gemma4_ple_vocab_size);
			if (out_cfg.gemma4_ple_vocab_size == 0u)
				out_cfg.gemma4_ple_vocab_size = out_cfg.vocab_size;
		}
	}
	return 0;
}

} /* namespace hf_detail */

} /* namespace cinder */
