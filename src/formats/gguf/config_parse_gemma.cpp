/*
 * Cinder: formats/gguf/config_parse_gemma.cpp
 */

#include "formats/gguf/internal/gguf_internal.h"
#include "quant/ggml_dequant.h"
#include "core/rope_math.h"
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>

namespace cinder
{
using namespace cinder::gguf_detail;

namespace gguf_detail
{

int parse_gguf_gemma4_gemma3n(const GgufFile &g, const std::string &p, ModelConfig &out,
                              std::string *err)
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

	if (out.arch == ArchKind::Gemma4) {
		out.embed_scale = std::sqrt(static_cast<float>(out.d_model));
		out.ffn_act = FfnActivation::GeGluTanh;
		out.has_post_norms = true;
		out.has_qk_norm = true;
		out.has_v_norm_weightless = true;
		out.attn_scale_override = 1.0f;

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
		if (out.has_any_swa() && out.rope_theta_local == 0.0f)
			out.rope_theta_local = 10000.0f;

		/* Cross-layer KV sharing (trailing shared_kv_layers reuse last unshared layer of same type). */
		uint32_t shared_kv_layers = 0u;
		get_u32(p + "attention.shared_kv_layers", shared_kv_layers);
		if (shared_kv_layers >= out.n_layers) {
			set_err(err,
			        "invalid '" + p + "attention.shared_kv_layers' >= block_count");
			return -EINVAL;
		}
		if (shared_kv_layers > 0u) {
			const uint32_t first_shared = out.n_layers - shared_kv_layers;
			int32_t last_swa = -1;
			int32_t last_full = -1;
			for (uint32_t l = 0u; l < first_shared; l++) {
				if (out.is_swa_layer(l))
					last_swa = static_cast<int32_t>(l);
				else
					last_full = static_cast<int32_t>(l);
			}
			out.layer_kv_source.assign(out.n_layers, -1);
			for (uint32_t l = first_shared; l < out.n_layers; l++) {
				const int32_t src = out.is_swa_layer(l) ? last_swa : last_full;
				if (src < 0) {
					set_err(err, "Gemma 4 shared KV layer " +
					                     std::to_string(l) +
					                     " has no preceding unshared layer "
					                     "of matching attention type");
					return -EINVAL;
				}
				out.layer_kv_source[l] = src;
			}
		}

		/* Heterogeneous per-layer head_dim (global key_length vs SWA key_length_swa). */
		const uint32_t global_hd = out.head_dim;
		uint32_t swa_hd = global_hd;
		if (!get_u32(p + "attention.key_length_swa", swa_hd))
			get_u32(p + "attention.value_length_swa", swa_hd);
		if (swa_hd == 0u || (swa_hd & 1u) != 0u || global_hd == 0u ||
		    (global_hd & 1u) != 0u) {
			set_err(err, "invalid Gemma 4 key_length / key_length_swa in GGUF");
			return -EINVAL;
		}
		if (swa_hd != global_hd && out.has_any_swa()) {
			out.layer_head_dims.resize(out.n_layers, global_hd);
			for (uint32_t l = 0u; l < out.n_layers; l++)
				out.layer_head_dims[l] = out.is_swa_layer(l) ? swa_hd : global_hd;
		}

		/* Per-layer n_kv_heads (optional array, e.g. global k_eq_v narrower than SWA). */
		std::vector<uint32_t> kvh_arr;
		if (get_u32_array(p + "attention.head_count_kv", kvh_arr)) {
			if (kvh_arr.size() != out.n_layers) {
				set_err(err, "'" + p +
				                     "attention.head_count_kv' array "
				                     "length must match block_count");
				return -EINVAL;
			}
			bool varies = false;
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				if (kvh_arr[l] == 0u && !out.layer_owns_kv(l)) {
					const uint32_t src =
						static_cast<uint32_t>(out.kv_source_layer(l));
					kvh_arr[l] = kvh_arr[src];
				}
				if (kvh_arr[l] == 0u || (out.n_heads % kvh_arr[l]) != 0u) {
					set_err(err, "invalid Gemma 4 per-layer head_count_kv");
					return -EINVAL;
				}
				if (kvh_arr[l] != kvh_arr[0])
					varies = true;
			}
			if (varies) {
				out.n_kv_heads = kvh_arr[0];
				out.layer_n_kv_heads = std::move(kvh_arr);
			}
		}

		/* Validate shared layers match their producer's (head_dim, n_kv_heads). */
		for (uint32_t l = 0u; l < out.n_layers; l++) {
			const int32_t src = out.kv_source_layer(l);
			if (src >= 0) {
				const uint32_t u = static_cast<uint32_t>(src);
				if (out.head_dim_for_layer(l) != out.head_dim_for_layer(u) ||
				    out.n_kv_heads_for_layer(l) != out.n_kv_heads_for_layer(u)) {
					set_err(err, "Gemma 4 shared KV layer geometry "
					             "mismatches producer layer");
					return -EINVAL;
				}
			}
		}

		/* Per-layer d_ff (double-wide MLP on shared KV layers). */
		std::vector<uint32_t> dff_arr;
		if (get_u32_array(p + "feed_forward_length", dff_arr)) {
			if (dff_arr.size() != out.n_layers) {
				set_err(err, "'" + p +
				                     "feed_forward_length' array length "
				                     "must match block_count");
				return -EINVAL;
			}
			bool varies = false;
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				if (dff_arr[l] == 0u) {
					set_err(err, "invalid zero Gemma 4 feed_forward_length");
					return -EINVAL;
				}
				if (dff_arr[l] != dff_arr[0])
					varies = true;
			}
			if (varies) {
				out.d_ff = dff_arr[0];
				out.layer_d_ff = std::move(dff_arr);
			}
		}

		/* Proportional global RoPE (via rope_freqs.weight tensor or partial rotary count). */
		const TensorView *tv_rf = find_tensor("rope_freqs.weight");
		if (!tv_rf) {
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				if (!out.is_swa_layer(l) && out.layer_owns_kv(l)) {
					tv_rf = find_tensor("blk." + std::to_string(l) +
					                    ".rope_freqs.weight");
					if (tv_rf)
						break;
				}
			}
		}
		if (tv_rf) {
			if (tv_rf->ndims == 0u ||
			    tv_rf->nelements() != static_cast<uint64_t>(global_hd / 2u)) {
				set_err(err,
				        "invalid Gemma 4 rope_freqs.weight shape: " + tv_rf->name);
				return -EINVAL;
			}
			std::vector<uint8_t> rf_scratch;
			const uint8_t *rf_ptr = nullptr;
			size_t rf_bytes = 0u;
			if (int mrc =
			            materialize_tensor(*tv_rf, rf_scratch, &rf_ptr, &rf_bytes, err);
			    mrc != 0)
				return mrc;
			const size_t n = static_cast<size_t>(tv_rf->nelements());
			out.rope_scaling.rope_freqs_factors.resize(n);
			if (tv_rf->type == GgmlType::F32 && rf_bytes >= n * sizeof(float)) {
				std::memcpy(out.rope_scaling.rope_freqs_factors.data(), rf_ptr,
				            n * sizeof(float));
			} else if (tv_rf->type == GgmlType::F16 &&
			           rf_bytes >= n * sizeof(uint16_t)) {
				for (size_t i = 0u; i < n; i++)
					out.rope_scaling.rope_freqs_factors[i] =
						f16_to_f32(read_u16_le(rf_ptr + i * 2u));
			} else if (tv_rf->type == GgmlType::BF16 &&
			           rf_bytes >= n * sizeof(uint16_t)) {
				for (size_t i = 0u; i < n; i++)
					out.rope_scaling.rope_freqs_factors[i] =
						bf16_to_f32(read_u16_le(rf_ptr + i * 2u));
			} else {
				set_err(err, "unsupported Gemma 4 rope_freqs.weight dtype");
				return -EINVAL;
			}
			out.rope_scaling.type = RopeScalingType::Proportional;
			out.rotary_dim = global_hd;
		} else {
			float prf = 1.0f;
			bool has_prf = get_f32(p + "rope.partial_rotary_factor", prf);
			if (!has_prf && out.rotary_dim > 0u && out.rotary_dim < global_hd) {
				prf = static_cast<float>(out.rotary_dim) /
				      static_cast<float>(global_hd);
				has_prf = true;
			}
			if (has_prf && prf < 1.0f) {
				out.rope_scaling.type = RopeScalingType::Proportional;
				out.rope_scaling.partial_rotary_factor = prf;
				out.rotary_dim = global_hd;
			}
		}
		if (out.rope_scaling.type == RopeScalingType::Proportional) {
			std::vector<float> tmp_inv;
			float tmp_ms = 1.0f;
			if (compute_rope_inv_freq(out.rotary_dim, out.rope_theta, out.rope_scaling,
			                          tmp_inv, tmp_ms) != 0) {
				set_err(err, "invalid Gemma 4 proportional RoPE parameters "
				             "in GGUF");
				return -EINVAL;
			}
		}

		/* attention_k_eq_v: explicit metadata or inferred from absent attn_v.weight on first global unshared layer. */
		if (!get_bool(p + "attention.k_eq_v", out.attention_k_eq_v)) {
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				if (!out.is_swa_layer(l) && out.layer_owns_kv(l)) {
					const std::string blk = "blk." + std::to_string(l) + ".";
					if (find_tensor(blk + "attn_k.weight") != nullptr &&
					    find_tensor(blk + "attn_v.weight") == nullptr)
						out.attention_k_eq_v = true;
					break;
				}
			}
		}

		out.has_layer_scalar = (find_tensor("blk.0.layer_output_scale.weight") != nullptr ||
		                        find_tensor("blk.0.out_scale.weight") != nullptr);

		/* Parallel Dense GeGLU + Routed GeGLU MoE (26B-A4B). */
		if (out.n_experts > 0u) {
			out.moe_parallel_dense = true;
			out.moe_router_rms_scale = true;
			out.moe_ffn_act = FfnActivation::GeGluTanh;
			out.norm_topk_prob = true;
			out.expert_weights_norm = true;
			out.routed_scaling_factor = 1.0f;
		}

		/* Stateless token PLE (E2B / E4B). */
		uint32_t ple_dim = 0u;
		get_u32(p + "embedding_length_per_layer_input", ple_dim);
		if (ple_dim > 0u) {
			out.gemma4_ple_dim = ple_dim;
			if (const TensorView *pt = find_tensor("per_layer_token_embd.weight")) {
				if (pt->ndims == 2u &&
				    pt->dims[1] <= std::numeric_limits<uint32_t>::max()) {
					out.gemma4_ple_vocab_size =
						static_cast<uint32_t>(pt->dims[1]);
				} else if (pt->ndims == 3u &&
				           pt->dims[2] <= std::numeric_limits<uint32_t>::max()) {
					out.gemma4_ple_vocab_size =
						static_cast<uint32_t>(pt->dims[2]);
				}
			}
			if (out.gemma4_ple_vocab_size == 0u)
				out.gemma4_ple_vocab_size = out.vocab_size;
		}
	}

	if (out.arch == ArchKind::Gemma3n) {
		out.embed_scale = std::sqrt(static_cast<float>(out.d_model));
		out.ffn_act = FfnActivation::GeGluTanh;
		out.has_post_norms = true;
		out.has_qk_norm = true;
		out.has_v_norm_weightless = true;
		out.has_layer_scalar = false;
		out.attn_scale_override = 1.0f;
		out.final_logit_softcap = 30.0f;

		if (get_f32(p + "final_logit_softcapping", out.final_logit_softcap)) {
			if (!std::isfinite(out.final_logit_softcap) ||
			    out.final_logit_softcap < 0.0f) {
				set_err(err, "invalid negative or non-finite '" + p +
				                     "final_logit_softcapping'");
				return -EINVAL;
			}
		}
		if (!get_f32(p + "rope.freq_base_swa", out.rope_theta_local))
			get_f32(p + "rope.freq_base_local", out.rope_theta_local);
		if (out.rope_theta_local < 0.0f || !std::isfinite(out.rope_theta_local)) {
			set_err(err, "invalid '" + p + "rope.freq_base_swa'");
			return -EINVAL;
		}
		if (out.has_any_swa() && out.rope_theta_local == 0.0f)
			out.rope_theta_local = 10000.0f;

		/* Cross-layer KV sharing (trailing shared_kv_layers reuse last unshared layer of same type). */
		uint32_t shared_kv_layers = 0u;
		get_u32(p + "attention.shared_kv_layers", shared_kv_layers);
		if (shared_kv_layers >= out.n_layers) {
			set_err(err,
			        "invalid '" + p + "attention.shared_kv_layers' >= block_count");
			return -EINVAL;
		}
		if (shared_kv_layers > 0u) {
			const uint32_t first_shared = out.n_layers - shared_kv_layers;
			int32_t last_swa = -1;
			int32_t last_full = -1;
			for (uint32_t l = 0u; l < first_shared; l++) {
				if (out.is_swa_layer(l))
					last_swa = static_cast<int32_t>(l);
				else
					last_full = static_cast<int32_t>(l);
			}
			out.layer_kv_source.assign(out.n_layers, -1);
			for (uint32_t l = first_shared; l < out.n_layers; l++) {
				const int32_t src = out.is_swa_layer(l) ? last_swa : last_full;
				if (src < 0) {
					set_err(err, "Gemma 3n shared KV layer " +
					                     std::to_string(l) +
					                     " has no preceding unshared layer "
					                     "of matching attention type");
					return -EINVAL;
				}
				out.layer_kv_source[l] = src;
			}
		}

		/* MatFormer per-layer feed_forward_length array. */
		std::vector<uint32_t> dff_arr;
		if (get_u32_array(p + "feed_forward_length", dff_arr)) {
			if (dff_arr.size() != out.n_layers) {
				set_err(err, "'" + p +
				                     "feed_forward_length' array length "
				                     "must match block_count");
				return -EINVAL;
			}
			uint32_t max_dff = 0u;
			bool varies = false;
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				if (dff_arr[l] == 0u) {
					set_err(err, "invalid zero Gemma 3n "
					             "feed_forward_length");
					return -EINVAL;
				}
				if (dff_arr[l] != dff_arr[0])
					varies = true;
				if (dff_arr[l] > max_dff)
					max_dff = dff_arr[l];
			}
			if (varies) {
				out.d_ff = max_dff;
				out.layer_d_ff = std::move(dff_arr);
			}
		}

		/* AltUp & Laurel geometry. */
		out.altup_num_inputs = 4u;
		get_u32(p + "altup.num_inputs", out.altup_num_inputs);
		out.altup_active_idx = 0u;
		get_u32(p + "altup.active_idx", out.altup_active_idx);
		if (out.altup_num_inputs < 2u ||
		    out.altup_num_inputs > ModelConfig::kMaxAltUpInputs ||
		    out.altup_active_idx >= out.altup_num_inputs) {
			set_err(err, "invalid Gemma 3n altup.num_inputs / altup.active_idx");
			return -EINVAL;
		}
		uint32_t res_dim_check = 0u;
		if (__builtin_mul_overflow(out.d_model, out.altup_num_inputs, &res_dim_check)) {
			set_err(err, "Gemma 3n altup residual_dim overflow");
			return -EINVAL;
		}
		out.altup_correct_scale =
			(find_tensor("blk.0.altup_correct_scale.weight") != nullptr ||
		         find_tensor("blk.0.altup_correct_scale") != nullptr);

		out.laurel_rank = 0u;
		if (!get_u32(p + "laurel_rank", out.laurel_rank)) {
			if (const TensorView *ll = find_tensor("blk.0.laurel_l.weight");
			    ll && ll->ndims >= 2u &&
			    ll->dims[1] <= std::numeric_limits<uint32_t>::max()) {
				out.laurel_rank = static_cast<uint32_t>(ll->dims[1]);
			}
		}

		/* Gaussian Top-K activation sparsity scale (Phi^{-1}(s); -inf => dense). */
		std::vector<float> sp_arr;
		if (get_f32_array(p + "activation_sparsity_scale", sp_arr)) {
			if (sp_arr.size() != out.n_layers) {
				set_err(err, "'" + p +
				                     "activation_sparsity_scale' array "
				                     "length must match block_count");
				return -EINVAL;
			}
			out.layer_activation_sparsity_std_mul.assign(
				out.n_layers, -std::numeric_limits<float>::infinity());
			for (uint32_t l = 0u; l < out.n_layers; l++) {
				if (std::isnan(sp_arr[l])) {
					set_err(err, "NaN in '" + p + "activation_sparsity_scale'");
					return -EINVAL;
				}
				if (std::isfinite(sp_arr[l]))
					out.layer_activation_sparsity_std_mul[l] = sp_arr[l];
			}
		}

		/* Stateless token PLE (E2B / E4B). */
		uint32_t ple_dim = 0u;
		get_u32(p + "embedding_length_per_layer_input", ple_dim);
		if (ple_dim > 0u) {
			out.gemma4_ple_dim = ple_dim;
			if (const TensorView *pt = find_tensor("per_layer_token_embd.weight")) {
				if (pt->ndims == 2u &&
				    pt->dims[1] <= std::numeric_limits<uint32_t>::max()) {
					out.gemma4_ple_vocab_size =
						static_cast<uint32_t>(pt->dims[1]);
				} else if (pt->ndims == 3u &&
				           pt->dims[2] <= std::numeric_limits<uint32_t>::max()) {
					out.gemma4_ple_vocab_size =
						static_cast<uint32_t>(pt->dims[2]);
				}
			}
			if (out.gemma4_ple_vocab_size == 0u)
				out.gemma4_ple_vocab_size = out.vocab_size;
		}
	}
	return 0;
}

} /* namespace gguf_detail */

} /* namespace cinder */
