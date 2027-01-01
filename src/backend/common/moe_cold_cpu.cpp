/*
 * Cinder: engine/moe_cold_cpu.cpp
 *
 * Format-agnostic host CPU evaluator for cold MoE experts (ADR 0002 compliant).
 */

#include "backend/common/moe_cold_cpu.h"

#include "quant/ggml_dequant.h"
#include "core/mla_model.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>

namespace cinder
{
namespace
{

inline float silu_f32(float x)
{
	return x / (1.0f + std::expf(-x));
}

inline float sigmoid_f32(float x)
{
	return 1.0f / (1.0f + std::expf(-x));
}

inline float gelu_tanh_f32(float x)
{
	constexpr float kSqrt2OverPi = 0.7978845608028654f;
	constexpr float kCoeff = 0.044715f;
	return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

inline float situ_f32(float g, float u, float beta, float linear_beta)
{
	const float g_act = beta * std::tanh(g / beta) * sigmoid_f32(g);
	const float u_act = linear_beta * std::tanh(u / linear_beta);
	return g_act * u_act;
}

/* Read one expert's 1D bias/scale row [n_elems] as FP32 (supports F32/F16/BF16). */
int load_expert_vec_f32(const ModelStore &store, const TensorView *tv, uint32_t expert_id,
                        uint32_t n_elems, std::vector<uint8_t> &raw_scratch,
                        std::vector<float> &out)
{
	out.clear();
	if (!tv || n_elems == 0u)
		return 0;

	const uint8_t *ptr = nullptr;
	size_t nbytes = 0u;
	int rc = store.materialize_tensor(*tv, raw_scratch, &ptr, &nbytes, nullptr);
	if (rc != 0 || !ptr)
		return (rc != 0) ? rc : -EINVAL;

	const size_t row_bytes = ggml_row_nbytes(tv->type, n_elems);
	const size_t byte_off = static_cast<size_t>(expert_id) * row_bytes;
	if (row_bytes == 0u || byte_off + row_bytes > nbytes)
		return -EINVAL;

	out.resize(n_elems);
	const uint8_t *row = ptr + byte_off;
	if (tv->type == GgmlType::F32) {
		std::memcpy(out.data(), row, row_bytes);
	} else if (tv->type == GgmlType::F16 || tv->type == GgmlType::BF16) {
		dequantize_row(tv->type, row, n_elems, out.data());
	} else {
		return -ENOTSUP;
	}
	return 0;
}

int eval_bundle_matvec(const WeightBundle &wb, uint32_t K, uint32_t row_start, uint32_t n_rows,
                       const float *x, float *y)
{
	const QuantCpuOps *ops = find_quant_cpu_ops(wb.format);
	if (!ops || !ops->dot_row)
		return -ENOTSUP;
	for (uint32_t r = 0u; r < n_rows; r++)
		y[r] = ops->dot_row(wb, static_cast<uint64_t>(row_start) + r, x, K);
	return 0;
}

} /* namespace */

int eval_moe_cold_cpu(const ModelStore &store, const ModelConfig &cfg,
                      const MoeColdLayerViews &views, const float *x_in, uint32_t n_tokens,
                      const MoeColdEntry *entries, size_t n_entries, float *out_acc,
                      std::vector<std::vector<uint8_t>> &plane_scratch,
                      std::vector<float> &act_scratch)
{
	if (n_entries == 0u)
		return 0;
	if (!x_in || !entries || !out_acc || !views.down)
		return -EINVAL;
	if (views.fused_gate_up ? !views.gate_up : (!views.gate || !views.up))
		return -EINVAL;

	const uint32_t d = cfg.d_model;
	const uint32_t d_ff_exp = (views.d_ff_expert > 0u) ? views.d_ff_expert : cfg.d_ff_expert;
	if (d == 0u || d_ff_exp == 0u)
		return -EINVAL;

	/* Group entry indices by global_expert so each expert is materialized once. */
	std::vector<size_t> order(n_entries);
	for (size_t i = 0u; i < n_entries; i++) {
		if (entries[i].token_idx >= n_tokens)
			return -EINVAL;
		order[i] = i;
	}
	std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
		return entries[a].global_expert < entries[b].global_expert;
	});

	const bool use_gptoss_act = (cfg.ffn_act == FfnActivation::GptOssSwiGlu);
	const bool use_geglu_tanh = (cfg.moe_ffn_act == FfnActivation::GeGluTanh);

	/* Partition reusable act_scratch into gate[d_ff_exp], up[d_ff_exp], gu[2*d_ff_exp], down[d]. */
	const size_t total_floats = static_cast<size_t>(4u) * d_ff_exp + d;
	if (act_scratch.size() < total_floats)
		act_scratch.resize(total_floats);
	float *gate = act_scratch.data();
	float *up = gate + d_ff_exp;
	float *gate_up = up + d_ff_exp;
	float *down = gate_up + static_cast<size_t>(2u) * d_ff_exp;

	std::vector<std::vector<uint8_t>> up_scratch;
	std::vector<std::vector<uint8_t>> down_scratch;
	std::vector<uint8_t> bias_raw;
	std::vector<float> gu_bias, g_bias, u_bias, d_bias, s_scale;

	for (size_t idx = 0u; idx < n_entries;) {
		const uint32_t eid = entries[order[idx]].global_expert;
		size_t group_end = idx + 1u;
		while (group_end < n_entries && entries[order[group_end]].global_expert == eid)
			group_end++;

		WeightBundle wb_gu_raw{}, wb_g_raw{}, wb_u_raw{}, wb_d_raw{};
		WeightBundle wb_gu{}, wb_g{}, wb_u{}, wb_d{};
		int rc = 0;
		if (views.fused_gate_up) {
			rc = store.materialize_expert_slice(*views.gate_up, eid, plane_scratch,
			                                    wb_gu_raw, nullptr);
			if (rc == 0)
				rc = unwrap_expert_compute_bundle(wb_gu_raw, d, 2u * d_ff_exp,
				                                  wb_gu);
		} else {
			rc = store.materialize_expert_slice(*views.gate, eid, plane_scratch,
			                                    wb_g_raw, nullptr);
			if (rc == 0)
				rc = unwrap_expert_compute_bundle(wb_g_raw, d, d_ff_exp, wb_g);
			if (rc == 0) {
				rc = store.materialize_expert_slice(*views.up, eid, up_scratch,
				                                    wb_u_raw, nullptr);
				if (rc == 0)
					rc = unwrap_expert_compute_bundle(wb_u_raw, d, d_ff_exp,
					                                  wb_u);
			}
		}
		if (rc == 0) {
			rc = store.materialize_expert_slice(*views.down, eid, down_scratch,
			                                    wb_d_raw, nullptr);
			if (rc == 0)
				rc = unwrap_expert_compute_bundle(wb_d_raw, d_ff_exp, d, wb_d);
		}
		if (rc != 0)
			return rc;

		if (views.fused_gate_up && views.gate_up_bias) {
			rc = load_expert_vec_f32(store, views.gate_up_bias, eid, 2u * d_ff_exp,
			                         bias_raw, gu_bias);
			if (rc != 0)
				return rc;
		} else {
			gu_bias.clear();
			if (views.gate_bias) {
				rc = load_expert_vec_f32(store, views.gate_bias, eid, d_ff_exp,
				                         bias_raw, g_bias);
				if (rc != 0)
					return rc;
			} else {
				g_bias.clear();
			}
			if (views.up_bias) {
				rc = load_expert_vec_f32(store, views.up_bias, eid, d_ff_exp,
				                         bias_raw, u_bias);
				if (rc != 0)
					return rc;
			} else {
				u_bias.clear();
			}
		}

		if (views.down_bias) {
			rc = load_expert_vec_f32(store, views.down_bias, eid, d, bias_raw, d_bias);
			if (rc != 0)
				return rc;
		} else {
			d_bias.clear();
		}

		float exp_situ_scale = 1.0f;
		if (views.is_inkling2 && views.situ_scale) {
			rc = load_expert_vec_f32(store, views.situ_scale, eid, 1u, bias_raw,
			                         s_scale);
			if (rc != 0)
				return rc;
			if (!s_scale.empty())
				exp_situ_scale = s_scale[0];
		}

		for (size_t g = idx; g < group_end; g++) {
			const MoeColdEntry &ent = entries[order[g]];
			const float *xt = x_in + static_cast<size_t>(ent.token_idx) * d;
			float *yt = out_acc + static_cast<size_t>(ent.token_idx) * d;
			const float w = ent.weight;

			if (views.fused_gate_up && cfg.moe_gate_up_interleaved) {
				rc = eval_bundle_matvec(wb_gu, d, 0u, 2u * d_ff_exp, xt, gate_up);
				if (rc != 0)
					return rc;
				if (cfg.moe_scale_input) {
					for (uint32_t r = 0u; r < 2u * d_ff_exp; r++)
						gate_up[r] *= w;
				}
				if (!gu_bias.empty()) {
					for (uint32_t r = 0u; r < 2u * d_ff_exp; r++)
						gate_up[r] += gu_bias[r];
				}
				for (uint32_t i = 0u; i < d_ff_exp; i++) {
					const float gv = gate_up[2u * i];
					const float uv = gate_up[2u * i + 1u];
					if (views.is_inkling2) {
						gate[i] = situ_f32(gv * exp_situ_scale,
						                   uv * exp_situ_scale,
						                   cfg.inkling2.situ_beta,
						                   cfg.inkling2.situ_linear_beta);
					} else if (use_gptoss_act) {
						gate[i] = gpt_oss_swiglu_f32(
							gv, uv, cfg.swiglu_limit, cfg.swiglu_alpha,
							cfg.swiglu_up_bias);
					} else if (use_geglu_tanh) {
						gate[i] = gelu_tanh_f32(gv) * uv;
					} else if (cfg.swiglu_limit > 0.0f) {
						gate[i] = mla_swiglu(gv, uv, cfg.swiglu_limit);
					} else {
						gate[i] = silu_f32(gv) * uv;
					}
				}
			} else {
				if (views.fused_gate_up) {
					rc = eval_bundle_matvec(wb_gu, d, 0u, d_ff_exp, xt, gate);
					if (rc == 0) {
						rc = eval_bundle_matvec(wb_gu, d, d_ff_exp,
						                        d_ff_exp, xt, up);
					}
				} else {
					rc = eval_bundle_matvec(wb_g, d, 0u, d_ff_exp, xt, gate);
					if (rc == 0) {
						rc = eval_bundle_matvec(wb_u, d, 0u, d_ff_exp, xt,
						                        up);
					}
				}
				if (rc != 0)
					return rc;

				if (cfg.moe_scale_input) {
					for (uint32_t i = 0u; i < d_ff_exp; i++) {
						gate[i] *= w;
						up[i] *= w;
					}
				}
				if (views.fused_gate_up && !gu_bias.empty()) {
					for (uint32_t i = 0u; i < d_ff_exp; i++) {
						gate[i] += gu_bias[i];
						up[i] += gu_bias[d_ff_exp + i];
					}
				} else {
					if (!g_bias.empty()) {
						for (uint32_t i = 0u; i < d_ff_exp; i++)
							gate[i] += g_bias[i];
					}
					if (!u_bias.empty()) {
						for (uint32_t i = 0u; i < d_ff_exp; i++)
							up[i] += u_bias[i];
					}
				}
				for (uint32_t i = 0u; i < d_ff_exp; i++) {
					const float gv = gate[i];
					const float uv = up[i];
					if (views.is_inkling2) {
						gate[i] = situ_f32(gv * exp_situ_scale,
						                   uv * exp_situ_scale,
						                   cfg.inkling2.situ_beta,
						                   cfg.inkling2.situ_linear_beta);
					} else if (use_gptoss_act) {
						gate[i] = gpt_oss_swiglu_f32(
							gv, uv, cfg.swiglu_limit, cfg.swiglu_alpha,
							cfg.swiglu_up_bias);
					} else if (use_geglu_tanh) {
						gate[i] = gelu_tanh_f32(gv) * uv;
					} else if (cfg.swiglu_limit > 0.0f) {
						gate[i] = mla_swiglu(gv, uv, cfg.swiglu_limit);
					} else {
						gate[i] = silu_f32(gv) * uv;
					}
				}
			}

			rc = eval_bundle_matvec(wb_d, d_ff_exp, 0u, d, gate, down);
			if (rc != 0)
				return rc;
			if (!d_bias.empty()) {
				for (uint32_t j = 0u; j < d; j++)
					down[j] += d_bias[j];
			}
			const float out_scale = cfg.moe_scale_input ? 1.0f : w;
			for (uint32_t j = 0u; j < d; j++)
				yt[j] += out_scale * down[j];
		}

		idx = group_end;
	}

	return 0;
}

} /* namespace cinder */
