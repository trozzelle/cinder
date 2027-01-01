/*
 * Cinder: backend/cpu/ffn_moe.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "formats/encoder_model.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace cinder::cpu_internal
{

void CpuRefBackend::run_swiglu_ffn(const CpuLayerWeights &lw, const float *x_norm,
                                   uint32_t n_tokens, float *out_ffn) const
{
	if (!lw.has_fused_gate_up && !lw.has_gate) {
		/* 2-matrix non-gated FFN (e.g. Nemotron-H ReLU^2, GELU) */
		const uint32_t d_ff = static_cast<uint32_t>(lw.ffn_up.dims[1]);
		const size_t n_ff = static_cast<size_t>(n_tokens) * d_ff;
		std::vector<float> h(n_ff);
		matmul(x_norm, n_tokens, lw.ffn_up, &lw.ffn_up_bias, h.data());
		if (cfg_.ffn_act == FfnActivation::ReLU2) {
			for (size_t i = 0u; i < n_ff; i++)
				h[i] = relu2_f32(h[i]);
		} else if (cfg_.ffn_act == FfnActivation::GeluExact) {
			for (size_t i = 0u; i < n_ff; i++)
				h[i] = encoder_gelu_exact(h[i]);
		} else {
			for (size_t i = 0u; i < n_ff; i++)
				h[i] = gelu_tanh_f32(h[i]);
		}
		matmul(h.data(), n_tokens, lw.ffn_down, &lw.ffn_down_bias, out_ffn);
		return;
	}

	const uint32_t d_ff = lw.has_fused_gate_up
	                              ? static_cast<uint32_t>(lw.ffn_gate_up.dims[1] / 2u)
	                              : static_cast<uint32_t>(lw.ffn_gate.dims[1]);
	const size_t n_ff = static_cast<size_t>(n_tokens) * d_ff;
	std::vector<float> gate(n_ff);

	/* GLM-5.3 clamps its dense SwiGLU like the experts' (swiglu_limit); Gemma uses GeGLU tanh. */
	const bool clamp = cfg_.is_glm5() && cfg_.swiglu_limit > 0.0f;
	if (lw.has_fused_gate_up) {
		std::vector<float> gu(static_cast<size_t>(n_tokens) * 2u * d_ff);
		matmul(x_norm, n_tokens, lw.ffn_gate_up, &lw.ffn_gate_up_bias, gu.data());
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *row = gu.data() + static_cast<size_t>(t) * 2u * d_ff;
			float *dst = gate.data() + static_cast<size_t>(t) * d_ff;
			if (cfg_.ffn_act == FfnActivation::GeGluTanh) {
				for (uint32_t j = 0u; j < d_ff; j++)
					dst[j] = gelu_tanh_f32(row[j]) * row[d_ff + j];
			} else {
				for (uint32_t j = 0u; j < d_ff; j++)
					dst[j] = clamp ? mla_swiglu(row[j], row[d_ff + j],
					                            cfg_.swiglu_limit)
					               : silu_f32(row[j]) * row[d_ff + j];
			}
		}
	} else {
		std::vector<float> up(n_ff);
		matmul(x_norm, n_tokens, lw.ffn_gate, &lw.ffn_gate_bias, gate.data());
		if (std::isfinite(lw.ffn_sparsity_std_mul)) {
			const float std_mul = lw.ffn_sparsity_std_mul;
			const double inv_dff = 1.0 / static_cast<double>(d_ff);
			for (uint32_t t = 0u; t < n_tokens; t++) {
				float *row = gate.data() + static_cast<size_t>(t) * d_ff;
				double sum = 0.0;
				for (uint32_t j = 0u; j < d_ff; j++)
					sum += static_cast<double>(row[j]);
				const double mean = sum * inv_dff;
				double var = 0.0;
				for (uint32_t j = 0u; j < d_ff; j++) {
					const double diff = static_cast<double>(row[j]) - mean;
					var += diff * diff;
				}
				const float cutoff = static_cast<float>(
					mean +
					std::sqrt(var * inv_dff) * static_cast<double>(std_mul));
				for (uint32_t j = 0u; j < d_ff; j++) {
					const float v = row[j] - cutoff;
					row[j] = (v > 0.0f) ? v : 0.0f;
				}
			}
		}
		matmul(x_norm, n_tokens, lw.ffn_up, &lw.ffn_up_bias, up.data());
		if (cfg_.ffn_act == FfnActivation::GeGluTanh) {
			for (size_t i = 0; i < n_ff; i++)
				gate[i] = gelu_tanh_f32(gate[i]) * up[i];
		} else {
			for (size_t i = 0; i < n_ff; i++)
				gate[i] = clamp ? mla_swiglu(gate[i], up[i], cfg_.swiglu_limit)
				                : silu_f32(gate[i]) * up[i];
		}
	}
	matmul(gate.data(), n_tokens, lw.ffn_down, &lw.ffn_down_bias, out_ffn);
}

void CpuRefBackend::run_moe_router(const CpuLayerWeights &lw, const float *x_norm,
                                   uint32_t n_tokens, std::vector<int32_t> &exp_ids,
                                   std::vector<float> &exp_weights) const
{
	const uint32_t n_exp = cfg_.n_experts;
	const uint32_t top_k = cfg_.n_experts_used;

	const float *router_in = x_norm;
	std::vector<float> router_scaled;
	if (cfg_.moe_router_rms_scale) {
		const uint32_t d = cfg_.d_model;
		const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
		router_scaled.resize(static_cast<size_t>(n_tokens) * d);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *src = x_norm + static_cast<size_t>(t) * d;
			float *dst = router_scaled.data() + static_cast<size_t>(t) * d;
			std::memcpy(dst, src, static_cast<size_t>(d) * sizeof(float));
			rmsnorm_vec_unit(dst, d, cfg_.rms_eps);
			for (uint32_t i = 0u; i < d; i++)
				dst[i] *= inv_sqrt_d * lw.router_scale[i];
		}
		router_in = router_scaled.data();
	}

	std::vector<float> logits(static_cast<size_t>(n_tokens) * n_exp);
	const std::vector<float> *pre_gate_bias =
		(cfg_.moe_router_bias_pre_gate && lw.router_bias.size() == n_exp) ? &lw.router_bias
										  : nullptr;
	matmul(router_in, n_tokens, lw.ffn_gate_inp, pre_gate_bias, logits.data());

	if (cfg_.uses_noaux_tc_router()) {
		/* DeepSeek / MiniMax-M2 routing: sigmoid + score-correction bias + group limit (noaux_tc) or V2 softmax. */
		exp_ids.resize(static_cast<size_t>(n_tokens) * top_k);
		exp_weights.resize(static_cast<size_t>(n_tokens) * top_k);
		const float *bias =
			(lw.router_bias.size() == n_exp) ? lw.router_bias.data() : nullptr;
		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *lt = logits.data() + static_cast<size_t>(t) * n_exp;
			int32_t *ids = exp_ids.data() + static_cast<size_t>(t) * top_k;
			float *wts = exp_weights.data() + static_cast<size_t>(t) * top_k;
			if (cfg_.moe_router_sigmoid)
				mla_route_noaux_tc_cpu(lt, bias, n_exp, top_k, cfg_.n_group,
				                       cfg_.topk_group, cfg_.norm_topk_prob,
				                       cfg_.routed_scaling_factor, ids, wts);
			else
				mla_route_softmax_cpu(lt, n_exp, top_k, cfg_.n_group,
				                      cfg_.topk_group, cfg_.norm_topk_prob,
				                      cfg_.routed_scaling_factor, ids, wts);
		}
		return;
	}

	exp_ids.resize(static_cast<size_t>(n_tokens) * top_k);
	exp_weights.resize(static_cast<size_t>(n_tokens) * top_k);

	std::vector<std::pair<float, uint32_t>> probs(n_exp);
	for (uint32_t t = 0; t < n_tokens; t++) {
		const float *lt = logits.data() + static_cast<size_t>(t) * n_exp;
		if (cfg_.moe_router_sigmoid) {
			for (uint32_t e = 0; e < n_exp; e++)
				probs[e] = {lt[e], e};
			std::partial_sort(probs.begin(),
			                  probs.begin() + static_cast<ptrdiff_t>(top_k),
			                  probs.end(), [](const auto &a, const auto &b) {
						  if (a.first != b.first)
							  return a.first > b.first;
						  return a.second < b.second;
					  });
			float top_sum = 0.0f;
			for (uint32_t k = 0; k < top_k; k++) {
				probs[k].first = sigmoid_f32(probs[k].first);
				top_sum += probs[k].first;
			}
			const float norm_scale = (cfg_.norm_topk_prob && top_sum > 0.0f)
			                                 ? (cfg_.expert_weights_scale / top_sum)
			                                 : cfg_.expert_weights_scale;
			for (uint32_t k = 0; k < top_k; k++) {
				exp_ids[static_cast<size_t>(t) * top_k + k] =
					static_cast<int32_t>(probs[k].second);
				exp_weights[static_cast<size_t>(t) * top_k + k] =
					probs[k].first * norm_scale;
			}
			continue;
		}
		if (cfg_.moe_softmax_after_topk) {
			for (uint32_t e = 0; e < n_exp; e++)
				probs[e] = {lt[e], e};
			std::partial_sort(probs.begin(),
			                  probs.begin() + static_cast<ptrdiff_t>(top_k),
			                  probs.end(), [](const auto &a, const auto &b) {
						  if (a.first != b.first)
							  return a.first > b.first;
						  return a.second < b.second;
					  });
			float max_k = -std::numeric_limits<float>::infinity();
			for (uint32_t k = 0; k < top_k; k++) {
				if (probs[k].first > max_k)
					max_k = probs[k].first;
			}
			float sum_k = 0.0f;
			for (uint32_t k = 0; k < top_k; k++) {
				probs[k].first = std::expf(probs[k].first - max_k);
				sum_k += probs[k].first;
			}
			const float inv_k =
				(sum_k > 0.0f) ? (cfg_.expert_weights_scale / sum_k) : 0.0f;
			for (uint32_t k = 0; k < top_k; k++) {
				exp_ids[static_cast<size_t>(t) * top_k + k] =
					static_cast<int32_t>(probs[k].second);
				exp_weights[static_cast<size_t>(t) * top_k + k] =
					probs[k].first * inv_k;
			}
			continue;
		}

		float max_l = -std::numeric_limits<float>::infinity();
		for (uint32_t e = 0; e < n_exp; e++) {
			if (lt[e] > max_l)
				max_l = lt[e];
		}
		float sum_p = 0.0f;
		for (uint32_t e = 0; e < n_exp; e++) {
			const float p = std::expf(lt[e] - max_l);
			probs[e] = {p, e};
			sum_p += p;
		}
		const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
		for (uint32_t e = 0; e < n_exp; e++)
			probs[e].first *= inv_sum;

		std::partial_sort(probs.begin(), probs.begin() + static_cast<ptrdiff_t>(top_k),
		                  probs.end(), [](const auto &a, const auto &b) {
					  if (a.first != b.first)
						  return a.first > b.first;
					  return a.second < b.second;
				  });

		float top_sum = 0.0f;
		for (uint32_t k = 0; k < top_k; k++)
			top_sum += probs[k].first;
		const float norm_scale = (cfg_.expert_weights_norm && top_sum > 0.0f)
		                                 ? (cfg_.expert_weights_scale / top_sum)
		                                 : cfg_.expert_weights_scale;

		for (uint32_t k = 0; k < top_k; k++) {
			const uint32_t eid = probs[k].second;
			exp_ids[static_cast<size_t>(t) * top_k + k] = static_cast<int32_t>(eid);
			float wt = probs[k].first * norm_scale;
			if (eid < lw.per_expert_scale.size())
				wt *= lw.per_expert_scale[eid];
			exp_weights[static_cast<size_t>(t) * top_k + k] = wt;
		}
	}
}

int CpuRefBackend::run_moe_routed_subset(const CpuLayerWeights &lw, const float *x_norm,
                                         uint32_t n_tokens, const int32_t *exp_ids,
                                         const float *exp_weights, uint32_t own_start,
                                         uint32_t own_end, float *out_acc) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t d_in = (lw.moe_latent_dim > 0u) ? lw.moe_latent_dim : d;
	const uint32_t top_k = cfg_.n_experts_used;
	const uint32_t d_ff_exp = lw.d_ff_expert;

	std::vector<float> x_lat;
	std::vector<float> lat_acc;
	const float *exp_in = x_norm;
	float *exp_acc = out_acc;
	if (lw.moe_latent_dim > 0u) {
		x_lat.resize(static_cast<size_t>(n_tokens) * d_in);
		matmul(x_norm, n_tokens, lw.ffn_latent_down,
		       lw.ffn_latent_down_bias.empty() ? nullptr : &lw.ffn_latent_down_bias,
		       x_lat.data());
		lat_acc.assign(static_cast<size_t>(n_tokens) * d_in, 0.0f);
		exp_in = x_lat.data();
		exp_acc = lat_acc.data();
	}

	std::vector<float> gate(d_ff_exp);
	std::vector<float> up(d_ff_exp);
	std::vector<float> gate_up;
	if (!lw.moe_non_gated && lw.fused_gate_up_exps)
		gate_up.resize(static_cast<size_t>(2u) * d_ff_exp);
	std::vector<float> down(d_in);
	const bool use_gptoss_act = (cfg_.ffn_act == FfnActivation::GptOssSwiGlu);
	const bool use_geglu_tanh = (cfg_.moe_ffn_act == FfnActivation::GeGluTanh);
	const bool has_gu_bias = (lw.ffn_gate_up_exps_bias.size() ==
	                          static_cast<size_t>(cfg_.n_experts) * 2u * d_ff_exp);
	const bool has_g_bias =
		(lw.ffn_gate_exps_bias.size() == static_cast<size_t>(cfg_.n_experts) * d_ff_exp);
	const bool has_u_bias =
		(lw.ffn_up_exps_bias.size() == static_cast<size_t>(cfg_.n_experts) * d_ff_exp);
	const bool has_d_bias =
		(lw.ffn_down_exps_bias.size() == static_cast<size_t>(cfg_.n_experts) * d_in);

	for (uint32_t t = 0; t < n_tokens; t++) {
		const float *xt = exp_in + static_cast<size_t>(t) * d_in;
		float *yt = exp_acc + static_cast<size_t>(t) * d_in;

		for (uint32_t k = 0; k < top_k; k++) {
			const int32_t eid_i = exp_ids[static_cast<size_t>(t) * top_k + k];
			if (eid_i < 0)
				continue;
			const uint32_t eid = static_cast<uint32_t>(eid_i);
			if (eid < own_start || eid >= own_end)
				continue;
			const float w = exp_weights[static_cast<size_t>(t) * top_k + k];

			if (lw.moe_non_gated) {
				TensorView wu{};
				const int rc =
					slice_weight_expert_2d(lw.ffn_up_exps, eid, 0u, 0u, wu);
				if (rc != 0)
					return rc;
				matmul(xt, 1u, wu, nullptr, gate.data());
				if (cfg_.moe_scale_input) {
					for (uint32_t i = 0u; i < d_ff_exp; i++)
						gate[i] *= w;
				}
				if (has_u_bias) {
					const float *bu = lw.ffn_up_exps_bias.data() +
					                  static_cast<size_t>(eid) * d_ff_exp;
					for (uint32_t i = 0u; i < d_ff_exp; i++)
						gate[i] += bu[i];
				}
				if (cfg_.moe_ffn_act == FfnActivation::ReLU2) {
					for (uint32_t i = 0u; i < d_ff_exp; i++)
						gate[i] = relu2_f32(gate[i]);
				} else if (cfg_.moe_ffn_act == FfnActivation::GeluExact) {
					for (uint32_t i = 0u; i < d_ff_exp; i++)
						gate[i] = encoder_gelu_exact(gate[i]);
				} else {
					for (uint32_t i = 0u; i < d_ff_exp; i++)
						gate[i] = gelu_tanh_f32(gate[i]);
				}
			} else if (lw.fused_gate_up_exps) {
				/*
				 * Compute the full 1-expert [d_in, 2*d_ff_exp] projection and
				 * index interleaved or contiguous halves from the FP32 output so
				 * non-row-sliceable formats (EXL3, AWQ-GEMM, GPTQ, unaligned FITQ)
				 * never attempt a partial row slice inside a 3D expert tensor.
				 */
				TensorView wgu{};
				const int rc = slice_weight_expert_2d(lw.ffn_gate_up_exps, eid, 0u,
				                                      2u * d_ff_exp, wgu);
				if (rc != 0)
					return rc;
				matmul(xt, 1u, wgu, nullptr, gate_up.data());
				if (cfg_.moe_scale_input) {
					for (uint32_t r = 0u; r < 2u * d_ff_exp; r++)
						gate_up[r] *= w;
				}
				if (has_gu_bias) {
					const float *bgu = lw.ffn_gate_up_exps_bias.data() +
					                   static_cast<size_t>(eid) * 2u * d_ff_exp;
					for (uint32_t r = 0u; r < 2u * d_ff_exp; r++)
						gate_up[r] += bgu[r];
				}
				for (uint32_t i = 0u; i < d_ff_exp; i++) {
					const float g = cfg_.moe_gate_up_interleaved
					                        ? gate_up[2u * i]
					                        : gate_up[i];
					const float u = cfg_.moe_gate_up_interleaved
					                        ? gate_up[2u * i + 1u]
					                        : gate_up[d_ff_exp + i];
					gate[i] =
						use_gptoss_act
							? gpt_oss_swiglu_f32(g, u,
					                                     cfg_.swiglu_limit,
					                                     cfg_.swiglu_alpha,
					                                     cfg_.swiglu_up_bias)
							: (use_geglu_tanh
					                           ? (gelu_tanh_f32(g) * u)
					                           : ((cfg_.swiglu_limit > 0.0f)
					                                      ? mla_swiglu(
											g, u,
											cfg_.swiglu_limit)
					                                      : silu_f32(g) * u));
				}
			} else {
				TensorView wg{}, wu{};
				int rc = slice_weight_expert_2d(lw.ffn_gate_exps, eid, 0u, 0u, wg);
				if (rc != 0)
					return rc;
				rc = slice_weight_expert_2d(lw.ffn_up_exps, eid, 0u, 0u, wu);
				if (rc != 0)
					return rc;
				matmul(xt, 1u, wg, nullptr, gate.data());
				matmul(xt, 1u, wu, nullptr, up.data());
				if (cfg_.moe_scale_input) {
					for (uint32_t i = 0u; i < d_ff_exp; i++) {
						gate[i] *= w;
						up[i] *= w;
					}
				}
				if (has_g_bias) {
					const float *bg = lw.ffn_gate_exps_bias.data() +
					                  static_cast<size_t>(eid) * d_ff_exp;
					for (uint32_t i = 0u; i < d_ff_exp; i++)
						gate[i] += bg[i];
				}
				if (has_u_bias) {
					const float *bu = lw.ffn_up_exps_bias.data() +
					                  static_cast<size_t>(eid) * d_ff_exp;
					for (uint32_t i = 0u; i < d_ff_exp; i++)
						up[i] += bu[i];
				}
				for (uint32_t i = 0u; i < d_ff_exp; i++) {
					const float g = gate[i];
					const float u = up[i];
					gate[i] =
						use_gptoss_act
							? gpt_oss_swiglu_f32(g, u,
					                                     cfg_.swiglu_limit,
					                                     cfg_.swiglu_alpha,
					                                     cfg_.swiglu_up_bias)
							: (use_geglu_tanh
					                           ? (gelu_tanh_f32(g) * u)
					                           : ((cfg_.swiglu_limit > 0.0f)
					                                      ? mla_swiglu(
											g, u,
											cfg_.swiglu_limit)
					                                      : silu_f32(g) * u));
				}
			}
			TensorView wd{};
			const int drc = slice_weight_expert_2d(lw.ffn_down_exps, eid, 0u, 0u, wd);
			if (drc != 0)
				return drc;
			matmul(gate.data(), 1u, wd, nullptr, down.data());
			if (has_d_bias) {
				const float *bd = lw.ffn_down_exps_bias.data() +
				                  static_cast<size_t>(eid) * d_in;
				for (uint32_t i = 0u; i < d_in; i++)
					down[i] += bd[i];
			}

			const float out_w = cfg_.moe_scale_input ? 1.0f : w;
			for (uint32_t i = 0u; i < d_in; i++)
				yt[i] += out_w * down[i];
		}
	}

	if (lw.moe_latent_dim > 0u) {
		std::vector<float> proj_out(static_cast<size_t>(n_tokens) * d);
		const std::vector<float> *up_bias =
			(!experts_only_ && !lw.ffn_latent_up_bias.empty()) ? &lw.ffn_latent_up_bias
									   : nullptr;
		matmul(lat_acc.data(), n_tokens, lw.ffn_latent_up, up_bias, proj_out.data());
		const size_t total = static_cast<size_t>(n_tokens) * d;
		for (size_t i = 0u; i < total; i++)
			out_acc[i] += proj_out[i];
	}
	return 0;
}

void CpuRefBackend::accumulate_shared_expert(const CpuLayerWeights &lw, const float *x_norm,
                                             uint32_t n_tokens, float *out_acc) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t d_ff_sh = lw.d_ff_shared;
	const size_t n_ff = static_cast<size_t>(n_tokens) * d_ff_sh;

	std::vector<float> sg(n_ff);
	std::vector<float> sd(static_cast<size_t>(n_tokens) * d);

	if (lw.shared_non_gated) {
		matmul(x_norm, n_tokens, lw.ffn_up_shexp, nullptr, sg.data());
		if (cfg_.ffn_act == FfnActivation::ReLU2) {
			for (size_t i = 0u; i < n_ff; i++)
				sg[i] = relu2_f32(sg[i]);
		} else if (cfg_.ffn_act == FfnActivation::GeluExact) {
			for (size_t i = 0u; i < n_ff; i++)
				sg[i] = encoder_gelu_exact(sg[i]);
		} else {
			for (size_t i = 0u; i < n_ff; i++)
				sg[i] = gelu_tanh_f32(sg[i]);
		}
	} else {
		std::vector<float> su(n_ff);
		if (lw.has_fused_shexp_gu) {
			matmul_split_pair(x_norm, n_tokens, lw.ffn_gate_up_shexp, d_ff_sh, d_ff_sh,
			                  sg.data(), su.data());
		} else {
			matmul(x_norm, n_tokens, lw.ffn_gate_shexp, nullptr, sg.data());
			matmul(x_norm, n_tokens, lw.ffn_up_shexp, nullptr, su.data());
		}
		for (size_t i = 0; i < n_ff; i++)
			sg[i] = (cfg_.swiglu_limit > 0.0f)
			                ? mla_swiglu(sg[i], su[i], cfg_.swiglu_limit)
			                : silu_f32(sg[i]) * su[i];
	}
	matmul(sg.data(), n_tokens, lw.ffn_down_shexp, nullptr, sd.data());

	for (uint32_t t = 0; t < n_tokens; t++) {
		float scale = 1.0f;
		if (lw.ffn_gate_inp_shexp.size() == d) {
			const float *xt = x_norm + static_cast<size_t>(t) * d;
			float dot = 0.0f;
			for (uint32_t i = 0; i < d; i++)
				dot += xt[i] * lw.ffn_gate_inp_shexp[i];
			scale = sigmoid_f32(dot);
		}
		float *yt = out_acc + static_cast<size_t>(t) * d;
		const float *sdt = sd.data() + static_cast<size_t>(t) * d;
		for (uint32_t i = 0; i < d; i++)
			yt[i] += scale * sdt[i];
	}
}

int CpuRefBackend::run_moe_ffn(const CpuLayerWeights &lw, const float *x_norm, uint32_t n_tokens,
                               uint32_t exp_start, uint32_t exp_end, float *out_ffn,
                               std::vector<int32_t> *exp_ids_out,
                               std::vector<float> *exp_weights_out) const
{
	const uint32_t d = cfg_.d_model;
	std::memset(out_ffn, 0, static_cast<size_t>(n_tokens) * d * sizeof(float));

	std::vector<int32_t> exp_ids;
	std::vector<float> exp_weights;
	run_moe_router(lw, x_norm, n_tokens, exp_ids, exp_weights);

	const int rc = run_moe_routed_subset(lw, x_norm, n_tokens, exp_ids.data(),
	                                     exp_weights.data(), exp_start, exp_end, out_ffn);
	if (rc != 0)
		return rc;

	if (lw.has_shared_expert)
		accumulate_shared_expert(lw, x_norm, n_tokens, out_ffn);

	if (exp_ids_out)
		*exp_ids_out = std::move(exp_ids);
	if (exp_weights_out)
		*exp_weights_out = std::move(exp_weights);
	return 0;
}

} /* namespace cinder::cpu_internal */
