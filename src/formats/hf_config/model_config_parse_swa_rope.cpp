/*
 * Cinder: formats/hf_config/model_config_parse_swa_rope.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"
#include "core/rope_math.h"
#include <cerrno>
#include <cmath>

namespace cinder
{
using namespace cinder::hf_detail;

namespace hf_detail
{

int parse_swa_and_arch_variants(const JsonValue *tc, const JsonValue *rt, const std::string &mtype,
                                ModelConfig &out_cfg, std::string *err)
{
	auto find_val_any = [&](const char *k) -> const JsonValue * {
		return hf_detail::find_val_any(tc, rt, k);
	};
	const bool has_sw_key = (tc->find("sliding_window") != nullptr) ||
	                        (rt != tc && rt->find("sliding_window") != nullptr);
	get_u32_any(tc, rt, "sliding_window", out_cfg.sliding_window);
	if (mtype == "cohere2" && out_cfg.sliding_window == 0u && !has_sw_key)
		out_cfg.sliding_window = 4096u;
	get_f32_any(tc, rt, "rope_local_base_freq", out_cfg.rope_theta_local);
	if (const JsonValue *rp = find_val_any("rope_parameters"); rp && rp->is_object()) {
		if (const JsonValue *sa = rp->find("sliding_attention"); sa && sa->is_object()) {
			float sa_theta = 0.0f;
			if (get_f32_any(sa, nullptr, "rope_theta", sa_theta))
				out_cfg.rope_theta_local = sa_theta;
		}
	}
	if (out_cfg.rope_theta_local < 0.0f || !std::isfinite(out_cfg.rope_theta_local)) {
		set_err(err, "invalid rope_local_base_freq in config.json");
		return -EINVAL;
	}
	bool use_swa_present = false;
	bool use_swa_val = true;
	if (const JsonValue *usw = find_val_any("use_sliding_window"); usw && usw->is_bool()) {
		use_swa_present = true;
		use_swa_val = usw->as_bool(true);
	}

	if (const JsonValue *lt = find_val_any("layer_types")) {
		if (!lt->is_array() || lt->as_array().size() != out_cfg.n_layers) {
			set_err(err, "layer_types array length must match num_hidden_layers");
			return -EINVAL;
		}
		bool has_swa_entry = false;
		for (const JsonValue &el : lt->as_array()) {
			if (el.is_string() && el.as_string() == "sliding_attention") {
				has_swa_entry = true;
				break;
			}
		}
		if (has_swa_entry) {
			out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
				const JsonValue &el = lt->as_array()[l];
				if (el.is_string() && el.as_string() == "sliding_attention")
					out_cfg.layer_sliding_windows[l] = out_cfg.sliding_window;
			}
		} else {
			/* Explicit layer_types with no sliding_attention entries disables scalar sliding_window. */
			out_cfg.sliding_window = 0u;
		}
	} else if (use_swa_present && !use_swa_val) {
		/* Qwen2 / DeepSeek-R1-Distill checkpoints carry a non-zero sliding_window with use_sliding_window=false. */
		out_cfg.sliding_window = 0u;
	} else if (out_cfg.sliding_window > 0u) {
		if (const JsonValue *pat = find_val_any("sliding_window_pattern")) {
			if (pat->is_array()) {
				if (pat->as_array().size() != out_cfg.n_layers) {
					set_err(err, "sliding_window_pattern array length "
					             "must match num_hidden_layers");
					return -EINVAL;
				}
				out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					const JsonValue &el = pat->as_array()[l];
					const bool swa = el.is_bool() ? el.as_bool(false)
					                              : (el.is_number() &&
					                                 el.as_int(0) != 0);
					out_cfg.layer_sliding_windows[l] =
						swa ? out_cfg.sliding_window : 0u;
				}
			} else if (pat->is_number()) {
				const int64_t period = pat->as_int(0);
				if (period <= 0) {
					set_err(err, "invalid non-positive "
					             "sliding_window_pattern in "
					             "config.json");
					return -EINVAL;
				}
				out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					const bool is_full =
						(((l + 1u) % static_cast<uint32_t>(period)) == 0u);
					out_cfg.layer_sliding_windows[l] =
						is_full ? 0u : out_cfg.sliding_window;
				}
			}
		} else if (use_swa_present && use_swa_val) {
			uint32_t max_win_layers = 0u;
			if (get_u32_any(tc, rt, "max_window_layers", max_win_layers)) {
				if (max_win_layers >= out_cfg.n_layers) {
					out_cfg.sliding_window = 0u;
				} else if (max_win_layers > 0u) {
					out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
					for (uint32_t l = max_win_layers; l < out_cfg.n_layers; l++)
						out_cfg.layer_sliding_windows[l] =
							out_cfg.sliding_window;
				}
			}
		}
		if (mtype == "cohere2" && out_cfg.sliding_window > 0u &&
		    out_cfg.layer_sliding_windows.empty()) {
			out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
				const bool is_full = (((l + 1u) % 4u) == 0u);
				out_cfg.layer_sliding_windows[l] =
					is_full ? 0u : out_cfg.sliding_window;
			}
		}
	}
	if (out_cfg.arch == ArchKind::Cohere) {
		out_cfg.use_layer_norm = true;
		out_cfg.parallel_attn_ffn = true;
		out_cfg.logit_scale = 0.0625f;
		if (get_f32_any(tc, rt, "logit_scale", out_cfg.logit_scale)) {
			if (!std::isfinite(out_cfg.logit_scale) || out_cfg.logit_scale <= 0.0f) {
				set_err(err, "invalid non-positive or non-finite "
				             "logit_scale in config.json");
				return -EINVAL;
			}
		}
		bool use_qk_norm = false;
		get_bool_any(tc, rt, "use_qk_norm", use_qk_norm);
		if (use_qk_norm) {
			out_cfg.has_qk_norm = true;
			out_cfg.qk_norm_per_head_layernorm = true;
		}
		if (mtype == "cohere2") {
			out_cfg.layer_use_rope.assign(out_cfg.n_layers, 1u);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
				out_cfg.layer_use_rope[l] = out_cfg.is_swa_layer(l) ? 1u : 0u;
		}
	}
	if (out_cfg.arch == ArchKind::Phi3 && out_cfg.layer_sliding_windows.empty() &&
	    out_cfg.max_seq_len > 0u && out_cfg.sliding_window >= out_cfg.max_seq_len) {
		/* Phi-3.5 / Phi-4-mini ship sentinel sliding_window >= max_seq_len for full attention. */
		out_cfg.sliding_window = 0u;
	}
	if (out_cfg.arch == ArchKind::GptOss) {
		out_cfg.has_attn_sinks = true;
		out_cfg.moe_softmax_after_topk = true;
		out_cfg.moe_router_bias_pre_gate = true;
		out_cfg.moe_gate_up_interleaved = true;
		out_cfg.ffn_act = FfnActivation::GptOssSwiGlu;
		out_cfg.swiglu_limit = 7.0f;
		out_cfg.swiglu_alpha = 1.702f;
		out_cfg.swiglu_up_bias = 1.0f;
		if (get_f32_any(tc, rt, "swiglu_limit", out_cfg.swiglu_limit)) {
			if (!std::isfinite(out_cfg.swiglu_limit) || out_cfg.swiglu_limit < 0.0f) {
				set_err(err, "invalid negative or non-finite swiglu_limit "
				             "in config.json");
				return -EINVAL;
			}
		}
		if (out_cfg.sliding_window > 0u && out_cfg.layer_sliding_windows.empty()) {
			out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
				out_cfg.layer_sliding_windows[l] =
					((l & 1u) == 0u) ? out_cfg.sliding_window : 0u;
		}
	}
	if (out_cfg.arch == ArchKind::Llama4) {
		out_cfg.swa_is_chunked = true;
		out_cfg.moe_router_sigmoid = true;
		out_cfg.moe_scale_input = true;
		out_cfg.has_shared_expert = (out_cfg.n_experts > 0u);
		bool norm_tp = false;
		get_bool_any(tc, rt, "norm_topk_prob", norm_tp);
		out_cfg.norm_topk_prob = norm_tp;
		out_cfg.expert_weights_norm = norm_tp;

		/* In Llama4TextConfig, intermediate_size is the expert/shared width and
			 * intermediate_size_mlp is the dense-layer FFN width. */
		const uint32_t inter_exp = out_cfg.d_ff;
		if (out_cfg.n_experts > 0u) {
			if (out_cfg.d_ff_expert == 0u)
				out_cfg.d_ff_expert = inter_exp;
			if (out_cfg.d_ff_shared == 0u)
				out_cfg.d_ff_shared = inter_exp;
		}
		uint32_t inter_mlp = 0u;
		if (get_u32_any(tc, rt, "intermediate_size_mlp", inter_mlp) && inter_mlp > 0u)
			out_cfg.d_ff = inter_mlp;

		/* iRoPE: no_rope_layers (1=RoPE, 0=NoPE) or no_rope_layer_interval (default 4). */
		const JsonValue *nrl = find_val_any("no_rope_layers");
		if (nrl && nrl->is_array() && !nrl->as_array().empty()) {
			if (nrl->as_array().size() != out_cfg.n_layers) {
				set_err(err, "no_rope_layers length does not match "
				             "num_hidden_layers in config.json");
				return -EINVAL;
			}
			out_cfg.layer_use_rope.resize(out_cfg.n_layers, 1u);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
				const JsonValue &e = nrl->as_array()[l];
				if (e.is_bool())
					out_cfg.layer_use_rope[l] = e.as_bool() ? 1u : 0u;
				else if (e.is_number())
					out_cfg.layer_use_rope[l] = (e.as_int(1) != 0) ? 1u : 0u;
				else {
					set_err(err, "invalid entry in no_rope_layers");
					return -EINVAL;
				}
			}
		} else {
			uint32_t interval = 4u;
			get_u32_any(tc, rt, "no_rope_layer_interval", interval);
			if (interval > 0u) {
				out_cfg.layer_use_rope.resize(out_cfg.n_layers, 1u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
					out_cfg.layer_use_rope[l] =
						(((l + 1u) % interval) == 0u) ? 0u : 1u;
			}
		}

		/* Chunked local attention applies to RoPE layers; NoPE layers stay full causal. */
		uint32_t chunk_sz = 8192u;
		const JsonValue *acs = tc->find("attention_chunk_size");
		if (!acs && rt != tc)
			acs = rt->find("attention_chunk_size");
		if (acs) {
			if (acs->is_null())
				chunk_sz = 0u;
			else
				get_u32_any(tc, rt, "attention_chunk_size", chunk_sz);
		}
		out_cfg.sliding_window = chunk_sz;
		out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
		for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
			out_cfg.layer_sliding_windows[l] =
				out_cfg.layer_uses_rope(l) ? chunk_sz : 0u;

		bool use_qkn = true;
		get_bool_any(tc, rt, "use_qk_norm", use_qkn);
		out_cfg.qk_norm_weightless = use_qkn;

		bool use_temp = true;
		if (const JsonValue *tv = find_val_any("attn_temperature_tuning")) {
			if (tv->is_bool())
				use_temp = tv->as_bool();
			else if (tv->is_number())
				use_temp = (tv->as_int(1) != 0);
		}
		float fl_scale = 8192.0f;
		float a_scale = 0.1f;
		get_f32_any(tc, rt, "floor_scale", fl_scale);
		get_f32_any(tc, rt, "attn_scale", a_scale);
		if (!std::isfinite(fl_scale) || fl_scale <= 0.0f || !std::isfinite(a_scale) ||
		    a_scale < 0.0f) {
			set_err(err, "invalid floor_scale or attn_scale in Llama 4 "
			             "config.json");
			return -EINVAL;
		}
		if (use_temp && a_scale > 0.0f) {
			out_cfg.attn_temp_scale = a_scale;
			out_cfg.attn_temp_floor_scale = fl_scale;
			out_cfg.attn_temp_pos_offset = 1.0f;
			out_cfg.attn_temp_nope_only = true;
		}

		if (out_cfg.n_experts > 0u) {
			const JsonValue *ml = find_val_any("moe_layers");
			if (ml && ml->is_array()) {
				out_cfg.layer_is_moe.assign(out_cfg.n_layers, 0u);
				for (const JsonValue &v : ml->as_array()) {
					const int64_t idx = v.as_int(-1);
					if (!v.is_number() || idx < 0 ||
					    idx >= static_cast<int64_t>(out_cfg.n_layers)) {
						set_err(err, "invalid layer index in "
						             "moe_layers");
						return -EINVAL;
					}
					out_cfg.layer_is_moe[static_cast<size_t>(idx)] = 1u;
				}
			} else {
				uint32_t step = 1u;
				get_u32_any(tc, rt, "interleave_moe_layer_step", step);
				if (step == 0u) {
					set_err(err, "interleave_moe_layer_step must be > 0");
					return -EINVAL;
				}
				out_cfg.layer_is_moe.assign(out_cfg.n_layers, 0u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					if (((l + 1u) % step) == 0u)
						out_cfg.layer_is_moe[l] = 1u;
				}
			}
		}
	}
	if (out_cfg.arch == ArchKind::Gemma) {
		if (out_cfg.d_model > 0u)
			out_cfg.embed_scale = std::sqrt(static_cast<float>(out_cfg.d_model));
		out_cfg.ffn_act = FfnActivation::GeGluTanh;
		out_cfg.has_post_norms = (mtype != "gemma");

		float qpas = 0.0f;
		if (get_f32_any(tc, rt, "query_pre_attn_scalar", qpas)) {
			if (!std::isfinite(qpas) || qpas <= 0.0f) {
				set_err(err, "invalid non-positive or non-finite "
				             "query_pre_attn_scalar in config.json");
				return -EINVAL;
			}
			out_cfg.attn_scale_override = 1.0f / std::sqrt(qpas);
		}
		if (get_f32_any(tc, rt, "attn_logit_softcapping", out_cfg.attn_logit_softcap)) {
			if (!std::isfinite(out_cfg.attn_logit_softcap) ||
			    out_cfg.attn_logit_softcap < 0.0f) {
				set_err(err, "invalid negative or non-finite "
				             "attn_logit_softcapping in config.json");
				return -EINVAL;
			}
		}
		if (get_f32_any(tc, rt, "final_logit_softcapping", out_cfg.final_logit_softcap)) {
			if (!std::isfinite(out_cfg.final_logit_softcap) ||
			    out_cfg.final_logit_softcap < 0.0f) {
				set_err(err, "invalid negative or non-finite "
				             "final_logit_softcapping in config.json");
				return -EINVAL;
			}
		}

		if (out_cfg.sliding_window > 0u && out_cfg.layer_sliding_windows.empty()) {
			if (mtype == "gemma2") {
				out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
					out_cfg.layer_sliding_windows[l] =
						((l & 1u) == 0u) ? out_cfg.sliding_window : 0u;
			} else if (mtype == "gemma3" || mtype == "gemma3_text") {
				out_cfg.layer_sliding_windows.assign(out_cfg.n_layers, 0u);
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
					out_cfg.layer_sliding_windows[l] =
						(((l + 1u) % 6u) == 0u) ? 0u
									: out_cfg.sliding_window;
			}
		}
		if ((mtype == "gemma3" || mtype == "gemma3_text") && out_cfg.has_any_swa() &&
		    out_cfg.rope_theta_local == 0.0f)
			out_cfg.rope_theta_local = 10000.0f;
	}

	return 0;
}

int parse_rope_scaling_config(const JsonValue *tc, const JsonValue *rt, float partial_rotary,
                              ModelConfig &out_cfg, std::string *err)
{
	auto find_val_any = [&](const char *k) -> const JsonValue * {
		return hf_detail::find_val_any(tc, rt, k);
	};

	float llama4_beta = 0.0f;
	bool has_llama4_beta = get_f32_any(tc, rt, "llama_4_scaling_beta", llama4_beta);
	float llama4_floor = 8192.0f;
	bool has_llama4_floor = false;
	if (const JsonValue *l4s = find_val_any("llama_4_scaling"); l4s && l4s->is_object()) {
		if (get_f32_any(l4s, nullptr, "beta", llama4_beta))
			has_llama4_beta = true;
		if (get_f32_any(l4s, nullptr, "original_max_position_embeddings", llama4_floor))
			has_llama4_floor = true;
	}
	const JsonValue *rs = find_val_any("rope_scaling");
	if (!rs || !rs->is_object()) {
		rs = find_val_any("rope_parameters");
		if (rs && rs->is_object()) {
			if (const JsonValue *fa = rs->find("full_attention"); fa && fa->is_object())
				rs = fa;
		}
	}
	if (rs && rs->is_object()) {
		float rs_beta = 0.0f;
		if (get_f32_any(rs, nullptr, "llama_4_scaling_beta", rs_beta)) {
			llama4_beta = rs_beta;
			has_llama4_beta = true;
		}
		if (!has_llama4_floor) {
			float rs_orig = 0.0f;
			if (get_f32_any(rs, nullptr, "original_max_position_embeddings", rs_orig)) {
				llama4_floor = rs_orig;
				has_llama4_floor = true;
			}
		}
	}
	if (has_llama4_beta && out_cfg.arch != ArchKind::Llama4) {
		if (!std::isfinite(llama4_beta) || llama4_beta < 0.0f) {
			set_err(err, "invalid negative or non-finite llama_4_scaling_beta");
			return -EINVAL;
		}
		if (!has_llama4_floor) {
			float orig = 0.0f;
			if (get_f32_any(tc, rt, "original_max_position_embeddings", orig))
				llama4_floor = orig;
		}
		if (!std::isfinite(llama4_floor) || llama4_floor <= 0.0f) {
			set_err(err, "invalid original_max_position_embeddings for "
			             "llama_4_scaling_beta");
			return -EINVAL;
		}
		if (llama4_beta > 0.0f) {
			out_cfg.attn_temp_scale = llama4_beta;
			out_cfg.attn_temp_floor_scale = llama4_floor;
			out_cfg.attn_temp_pos_offset = 0.0f;
			out_cfg.attn_temp_nope_only = false;
		}
	}
	if (rs && rs->is_object()) {

		std::string rtype;
		if (const JsonValue *rtv = rs->find("rope_type"); rtv && rtv->is_string())
			rtype = rtv->as_string();
		else if (const JsonValue *tv = rs->find("type"); tv && tv->is_string())
			rtype = tv->as_string();

		if (!rtype.empty() && rtype != "default" && rtype != "none" && rtype != "mrope") {
			if (rtype == "linear") {
				out_cfg.rope_scaling.type = RopeScalingType::Linear;
			} else if (rtype == "llama3") {
				out_cfg.rope_scaling.type = RopeScalingType::Llama3;
			} else if (rtype == "yarn") {
				out_cfg.rope_scaling.type = RopeScalingType::Yarn;
			} else if (rtype == "proportional") {
				out_cfg.rope_scaling.type = RopeScalingType::Proportional;
				out_cfg.rope_scaling.partial_rotary_factor = partial_rotary;
				get_f32_any(rs, nullptr, "partial_rotary_factor",
				            out_cfg.rope_scaling.partial_rotary_factor);
			} else if (rtype == "longrope" || rtype == "su") {
				out_cfg.rope_scaling.type = RopeScalingType::LongRope;
				out_cfg.rope_scaling.longrope_max_pos = out_cfg.max_seq_len;
				auto parse_factor_arr = [&](const char *key,
				                            std::vector<float> &dst) -> int {
					const JsonValue *arr = rs->find(key);
					if (!arr || arr->is_null())
						return 0;
					if (!arr->is_array()) {
						set_err(err, std::string("rope_scaling.") + key +
						                     " must be an array");
						return -EINVAL;
					}
					dst.clear();
					dst.reserve(arr->as_array().size());
					for (const JsonValue &elem : arr->as_array()) {
						if (!elem.is_number()) {
							set_err(err, std::string("non-numeric "
							                         "entry in "
							                         "rope_scaling.") +
							                     key);
							return -EINVAL;
						}
						dst.push_back(
							static_cast<float>(elem.as_double(0.0)));
					}
					return 0;
				};
				if (int frc = parse_factor_arr("short_factor",
				                               out_cfg.rope_scaling.short_factors);
				    frc != 0)
					return frc;
				if (int frc = parse_factor_arr("long_factor",
				                               out_cfg.rope_scaling.long_factors);
				    frc != 0)
					return frc;
			} else {
				set_err(err, "unsupported rope_scaling type '" + rtype + "'");
				return -ENOTSUP;
			}
			get_f32_any(rs, nullptr, "factor", out_cfg.rope_scaling.factor);
			if (!get_u32_any(rs, nullptr, "original_max_position_embeddings",
			                 out_cfg.rope_scaling.orig_ctx)) {
				get_u32_any(tc, rt, "original_max_position_embeddings",
				            out_cfg.rope_scaling.orig_ctx);
			}
			if (out_cfg.rope_scaling.type == RopeScalingType::LongRope &&
			    out_cfg.rope_scaling.orig_ctx == 0u) {
				out_cfg.rope_scaling.orig_ctx = out_cfg.max_seq_len;
			}
			get_f32_any(rs, nullptr, "low_freq_factor",
			            out_cfg.rope_scaling.low_freq_factor);
			get_f32_any(rs, nullptr, "high_freq_factor",
			            out_cfg.rope_scaling.high_freq_factor);
			get_f32_any(rs, nullptr, "beta_fast", out_cfg.rope_scaling.beta_fast);
			get_f32_any(rs, nullptr, "beta_slow", out_cfg.rope_scaling.beta_slow);
			out_cfg.rope_scaling.mscale = 0.0f;
			get_f32_any(rs, nullptr, "mscale", out_cfg.rope_scaling.mscale);
			get_f32_any(rs, nullptr, "mscale_all_dim",
			            out_cfg.rope_scaling.mscale_all_dim);
			get_f32_any(rs, nullptr, "attention_factor",
			            out_cfg.rope_scaling.attention_factor);
			if (out_cfg.rotary_dim >= 2u) {
				std::vector<float> tmp_inv;
				float tmp_ms = 1.0f;
				if (compute_rope_inv_freq(out_cfg.rotary_dim, out_cfg.rope_theta,
				                          out_cfg.rope_scaling, tmp_inv,
				                          tmp_ms) != 0) {
					set_err(err, "invalid rope_scaling parameters in "
					             "config.json");
					return -EINVAL;
				}
			}
		}
	}
	return 0;
}

} /* namespace hf_detail */

} /* namespace cinder */
