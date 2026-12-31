/*
 * Cinder: formats/gguf/config_parse_swa_rope.cpp
 */

#include "formats/gguf/internal/gguf_internal.h"
#include "quant/ggml_dequant.h"
#include "core/rope_math.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>

namespace cinder
{
using namespace cinder::gguf_detail;

namespace gguf_detail
{

int parse_gguf_swa_and_rope(const GgufFile &g, const std::string &p, const std::string &moe_blk,
                            uint32_t first_moe_layer, ModelConfig &out, std::string *err)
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

	std::vector<uint32_t> swa_arr;
	if (get_u32_array(p + "attention.sliding_window", swa_arr)) {
		if (swa_arr.size() != out.n_layers) {
			set_err(err, "'" + p +
			                     "attention.sliding_window' array length must "
			                     "match block_count");
			return -EINVAL;
		}
		out.layer_sliding_windows = std::move(swa_arr);
		uint32_t max_w = 0u;
		for (uint32_t w : out.layer_sliding_windows)
			max_w = std::max(max_w, w);
		out.sliding_window = max_w;
	} else {
		get_u32(p + "attention.sliding_window", out.sliding_window);
	}

	if (out.sliding_window > 0u && out.layer_sliding_windows.empty()) {
		std::vector<uint32_t> pat;
		uint32_t period = 0u;
		if (get_u32_array(p + "attention.sliding_window_pattern", pat)) {
			if (pat.size() != out.n_layers) {
				set_err(err, "'" + p +
				                     "attention.sliding_window_pattern' "
				                     "array length must match block_count");
				return -EINVAL;
			}
			out.layer_sliding_windows.resize(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++)
				out.layer_sliding_windows[l] =
					(pat[l] != 0u) ? out.sliding_window : 0u;
		} else if ((get_u32(p + "attention.sliding_window_pattern", period) ||
		            get_u32(p + "attention.global_attn_every_n_layers", period)) &&
		           period > 0u) {
			out.layer_sliding_windows.resize(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				const bool is_full = out.is_modernbert()
				                             ? ((l % period) == 0u)
				                             : (((l + 1u) % period) == 0u);
				out.layer_sliding_windows[l] = is_full ? 0u : out.sliding_window;
			}
		} else if (out.is_gemma3()) {
			/* llama.cpp gemma-embedding uses implicit 6-layer SWA pattern (5 local + 1 global). */
			out.layer_sliding_windows.resize(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				const bool is_full = (((l + 1u) % 6u) == 0u);
				out.layer_sliding_windows[l] = is_full ? 0u : out.sliding_window;
			}
		} else if (out.is_modernbert()) {
			out.layer_sliding_windows.resize(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				const bool is_full = ((l % 3u) == 0u);
				out.layer_sliding_windows[l] = is_full ? 0u : out.sliding_window;
			}
		} else if (out.arch == ArchKind::Gemma4) {
			/* Gemma 4 default: 5:1 SWA:full with the last layer forced full. */
			out.layer_sliding_windows.resize(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				const bool is_full =
					(((l + 1u) % 6u) == 0u) || (l + 1u == out.n_layers);
				out.layer_sliding_windows[l] = is_full ? 0u : out.sliding_window;
			}
		} else if (out.arch == ArchKind::Gemma3n) {
			/* Gemma 3n default: 4:1 SWA:full ((l + 1) % 5 == 0 -> full). */
			out.layer_sliding_windows.resize(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				const bool is_full = (((l + 1u) % 5u) == 0u);
				out.layer_sliding_windows[l] = is_full ? 0u : out.sliding_window;
			}
		}
	}

	if (out.arch == ArchKind::Phi3 && out.layer_sliding_windows.empty() &&
	    out.max_seq_len > 0u && out.sliding_window >= out.max_seq_len) {
		/* Phi-3.5 / Phi-4-mini ship sentinel sliding_window >= max_seq_len for full attention. */
		out.sliding_window = 0u;
	}
	if (out.arch == ArchKind::GptOss) {
		out.has_attn_sinks = true;
		out.moe_softmax_after_topk = true;
		out.moe_router_bias_pre_gate = true;
		out.moe_gate_up_interleaved =
			(find_tensor(moe_blk + "ffn_gate_up_exps.weight") != nullptr);

		out.ffn_act = FfnActivation::GptOssSwiGlu;
		out.swiglu_limit = 7.0f;
		out.swiglu_alpha = 1.702f;
		out.swiglu_up_bias = 1.0f;
		if (get_f32(p + "swiglu_limit", out.swiglu_limit) ||
		    get_f32(p + "expert_swiglu_limit", out.swiglu_limit)) {
			if (!std::isfinite(out.swiglu_limit) || out.swiglu_limit < 0.0f) {
				set_err(err,
				        "invalid negative or non-finite '" + p + "swiglu_limit'");
				return -EINVAL;
			}
		}
		if (out.sliding_window > 0u && out.layer_sliding_windows.empty()) {
			out.layer_sliding_windows.assign(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++)
				out.layer_sliding_windows[l] =
					((l & 1u) == 0u) ? out.sliding_window : 0u;
		}
	}
	if (out.arch == ArchKind::Llama4) {
		out.swa_is_chunked = true;
		out.moe_router_sigmoid = true;
		out.moe_scale_input = true;
		out.norm_topk_prob = false;
		out.expert_weights_norm = false;
		get_bool(p + "expert_weights_norm", out.expert_weights_norm);
		out.norm_topk_prob = out.expert_weights_norm;

		/* iRoPE: explicit attention.rope_pattern / rope.no_rope_layers, or no_rope_layer_step (default 4). */
		std::vector<uint32_t> nr_arr;
		const bool has_rope_pat = get_u32_array(p + "attention.rope_pattern", nr_arr) ||
		                          get_u32_array(p + "rope.no_rope_layers", nr_arr);
		if (has_rope_pat) {
			if (nr_arr.size() != out.n_layers) {
				set_err(err, "Llama 4 RoPE layer mask length does not "
				             "match block_count in GGUF");
				return -EINVAL;
			}
			out.layer_use_rope.resize(out.n_layers, 1u);
			for (uint32_t l = 0u; l < out.n_layers; l++)
				out.layer_use_rope[l] = (nr_arr[l] != 0u) ? 1u : 0u;
		} else {
			uint32_t nr_step = 4u;
			get_u32(p + "no_rope_layer_step", nr_step);
			if (nr_step > 0u) {
				out.layer_use_rope.resize(out.n_layers, 1u);
				for (uint32_t l = 0u; l < out.n_layers; l++)
					out.layer_use_rope[l] =
						(((l + 1u) % nr_step) == 0u) ? 0u : 1u;
			}
		}

		/* Chunked local attention applies to RoPE layers; NoPE layers stay full causal. */
		const bool has_sw_meta = (find_meta(p + "attention.sliding_window") != nullptr);
		uint32_t chunk_sz = out.sliding_window;
		if (!get_u32(p + "attention.chunk_size", chunk_sz) && !has_sw_meta &&
		    chunk_sz == 0u)
			chunk_sz = 8192u;
		out.sliding_window = chunk_sz;
		out.layer_sliding_windows.assign(out.n_layers, 0u);
		for (uint32_t l = 0u; l < out.n_layers; l++)
			out.layer_sliding_windows[l] = out.layer_uses_rope(l) ? chunk_sz : 0u;

		/* Upstream GGUF omits use_qk_norm; Maverick 17B-128E disables QK-norm, Scout enables it. */
		bool use_qkn = (out.n_experts != 128u);
		if (!get_bool(p + "use_qk_norm", use_qkn))
			get_bool(p + "attention.use_qk_norm", use_qkn);
		out.qk_norm_weightless = use_qkn;

		bool use_temp = true;
		get_bool(p + "attention.use_temperature_tuning", use_temp);
		float fl_scale = 8192.0f;
		float a_scale = 0.1f;
		get_f32(p + "attention.floor_scale", fl_scale);
		get_f32(p + "attention.temperature_scale", a_scale);
		if (!std::isfinite(fl_scale) || fl_scale <= 0.0f || !std::isfinite(a_scale) ||
		    a_scale < 0.0f) {
			set_err(err, "invalid Llama 4 attention temperature tuning "
			             "parameters in GGUF");
			return -EINVAL;
		}
		if (use_temp && a_scale > 0.0f) {
			out.attn_temp_scale = a_scale;
			out.attn_temp_floor_scale = fl_scale;
			out.attn_temp_pos_offset = 1.0f;
			out.attn_temp_nope_only = true;
		}

		if (out.n_experts > 0u) {
			bool any_router_tensor = false;
			out.layer_is_moe.assign(out.n_layers, 0u);
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				if (find_tensor("blk." + std::to_string(l) +
				                ".ffn_gate_inp.weight") != nullptr) {
					out.layer_is_moe[l] = 1u;
					any_router_tensor = true;
				}
			}
			if (!any_router_tensor) {
				uint32_t step = 1u;
				if (get_u32(p + "interleave_moe_layer_step", step)) {
					if (step == 0u) {
						set_err(err, "invalid llama4."
						             "interleave_moe_layer_step == 0");
						return -EINVAL;
					}
					for (uint32_t l = 0u; l < out.n_layers; l++) {
						if (((l + 1u) % step) == 0u)
							out.layer_is_moe[l] = 1u;
					}
				} else {
					for (uint32_t l = first_moe_layer; l < out.n_layers; l++)
						out.layer_is_moe[l] = 1u;
				}
			}
		}
	}

	/* Generalized RoPE scaling (Linear / Llama 3 / YaRN / LongRoPE) */

	std::string rs_type;
	const bool has_rs_type = get_string(p + "rope.scaling.type", rs_type) && !rs_type.empty() &&
	                         rs_type != "none";
	const TensorView *tv_rf_short = find_tensor("rope_factors_short.weight");
	const TensorView *tv_rf_long = find_tensor("rope_factors_long.weight");
	const bool has_rope_factor_tensors = (tv_rf_short != nullptr || tv_rf_long != nullptr);
	if (has_rs_type || has_rope_factor_tensors) {
		if (has_rs_type) {
			if (rs_type == "linear") {
				out.rope_scaling.type = RopeScalingType::Linear;
			} else if (rs_type == "yarn") {
				out.rope_scaling.type = RopeScalingType::Yarn;
			} else if (rs_type == "llama3") {
				out.rope_scaling.type = RopeScalingType::Llama3;
			} else if (rs_type == "longrope" || rs_type == "su") {
				out.rope_scaling.type = RopeScalingType::LongRope;
			} else if (rs_type == "proportional") {
				out.rope_scaling.type = RopeScalingType::Proportional;
			} else {
				set_err(err, "unsupported '" + p + "rope.scaling.type' '" +
				                     rs_type + "'");
				return -ENOTSUP;
			}
		} else {
			out.rope_scaling.type = RopeScalingType::LongRope;
		}
		get_f32(p + "rope.scaling.factor", out.rope_scaling.factor);
		get_u32(p + "rope.scaling.original_context_length", out.rope_scaling.orig_ctx);
		get_f32(p + "rope.scaling.yarn_beta_fast", out.rope_scaling.beta_fast);
		get_f32(p + "rope.scaling.yarn_beta_slow", out.rope_scaling.beta_slow);
		float yarn_log_mul = 0.0f;
		if (get_f32(p + "rope.scaling.yarn_log_multiplier", yarn_log_mul) &&
		    yarn_log_mul > 0.0f)
			out.rope_scaling.mscale_all_dim = yarn_log_mul;
		if (!get_f32(p + "rope.scaling.attn_factor", out.rope_scaling.attention_factor)) {
			get_f32(p + "rope.scaling.attention_factor",
			        out.rope_scaling.attention_factor);
		}
		get_f32(p + "rope.scaling.low_freq_factor", out.rope_scaling.low_freq_factor);
		get_f32(p + "rope.scaling.high_freq_factor", out.rope_scaling.high_freq_factor);

		if (out.rope_scaling.type == RopeScalingType::LongRope) {
			out.rope_scaling.longrope_max_pos = out.max_seq_len;
			if (out.rope_scaling.orig_ctx == 0u)
				out.rope_scaling.orig_ctx = out.max_seq_len;
			auto load_rf_vec = [&](const TensorView *tv,
			                       std::vector<float> &dst) -> int {
				if (!tv)
					return 0;
				if (tv->ndims == 0u || tv->nelements() == 0u ||
				    tv->nelements() > 65536u) {
					set_err(err,
					        "invalid rope_factors tensor shape: " + tv->name);
					return -EINVAL;
				}
				std::vector<uint8_t> scratch;
				const uint8_t *ptr = nullptr;
				size_t nbytes = 0u;
				int mrc = materialize_tensor(*tv, scratch, &ptr, &nbytes, err);
				if (mrc != 0)
					return mrc;
				const size_t n = static_cast<size_t>(tv->nelements());
				dst.resize(n);
				if (tv->type == GgmlType::F32 && nbytes >= n * sizeof(float)) {
					std::memcpy(dst.data(), ptr, n * sizeof(float));
				} else if (tv->type == GgmlType::F16 &&
				           nbytes >= n * sizeof(uint16_t)) {
					for (size_t i = 0u; i < n; i++)
						dst[i] = f16_to_f32(read_u16_le(ptr + i * 2u));
				} else if (tv->type == GgmlType::BF16 &&
				           nbytes >= n * sizeof(uint16_t)) {
					for (size_t i = 0u; i < n; i++)
						dst[i] = bf16_to_f32(read_u16_le(ptr + i * 2u));
				} else {
					set_err(err, "unsupported rope_factors tensor dtype: " +
					                     tv->name);
					return -EINVAL;
				}
				return 0;
			};
			if (int lrc = load_rf_vec(tv_rf_short, out.rope_scaling.short_factors);
			    lrc != 0)
				return lrc;
			if (int lrc = load_rf_vec(tv_rf_long, out.rope_scaling.long_factors);
			    lrc != 0)
				return lrc;
		}

		const uint32_t rdim = (out.rotary_dim > 0u) ? out.rotary_dim : out.head_dim;
		std::vector<float> tmp_inv;
		float tmp_ms = 1.0f;
		if (rdim >= 2u && compute_rope_inv_freq(rdim, out.rope_theta, out.rope_scaling,
		                                        tmp_inv, tmp_ms) != 0) {
			set_err(err, "invalid '" + p + "rope.scaling.*' parameters");
			return -EINVAL;
		}
	}
	if (out.arch != ArchKind::Llama4) {
		float temp_scale = 0.0f;
		if (get_f32(p + "attention.temperature_scale", temp_scale)) {
			if (!std::isfinite(temp_scale) || temp_scale < 0.0f) {
				set_err(err, "invalid '" + p + "attention.temperature_scale'");
				return -EINVAL;
			}
			if (temp_scale > 0.0f) {
				float fl_scale = 8192.0f;
				if (!get_f32(p + "attention.floor_scale", fl_scale) &&
				    !get_f32(p + "attention.temperature_length", fl_scale)) {
					uint32_t orig_ctx = 0u;
					if (get_u32(p + "rope.scaling.original_context_"
					                "length",
					            orig_ctx) &&
					    orig_ctx > 0u)
						fl_scale = static_cast<float>(orig_ctx);
				}
				if (!std::isfinite(fl_scale) || fl_scale <= 0.0f) {
					set_err(err, "invalid attention temperature "
					             "floor_scale in GGUF");
					return -EINVAL;
				}
				out.attn_temp_scale = temp_scale;
				out.attn_temp_floor_scale = fl_scale;
				out.attn_temp_pos_offset = 0.0f;
				out.attn_temp_nope_only = false;
			}
		}
	}

	return 0;
}

} /* namespace gguf_detail */

} /* namespace cinder */
