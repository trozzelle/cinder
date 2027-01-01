/*
 * Cinder: backend/cpu/gemma.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::compute_gemma4_ple_tokens(const int32_t *token_ids, uint32_t n_tokens,
                                             bool batched)
{
	if (!has_gemma4_ple_)
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	const uint32_t ple_d = cfg_.gemma4_ple_dim;
	const uint32_t n_local = static_cast<uint32_t>(layers_.size());
	const uint64_t ple_vocab =
		(cfg_.gemma4_ple_vocab_size > 0u) ? cfg_.gemma4_ple_vocab_size : cfg_.vocab_size;
	const uint64_t total_ple_cols = static_cast<uint64_t>(cfg_.n_layers) * ple_d;
	const float emb_scale = cfg_.embed_scale;
	const float tok_ple_scale = std::sqrt(static_cast<float>(ple_d));
	const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
	const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);

	const bool is_3d_tok = (gemma4_ple_tok_embd_.ndims == 3u);
	const WeightBundle emb_b = weight_bundle_from_tensor_view(gemma4_ple_host_embed_);
	const WeightBundle pt_b =
		is_3d_tok ? WeightBundle{} : weight_bundle_from_tensor_view(gemma4_ple_tok_embd_);

	std::vector<float> inp_emb(static_cast<size_t>(n_tokens) * d, 0.0f);
	std::vector<float> tok_row(is_3d_tok ? 0u : static_cast<size_t>(total_ple_cols), 0.0f);
	gemma4_ple_cur_.assign(static_cast<size_t>(n_tokens) * n_local * ple_d, 0.0f);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		if (batched ? scope_disable_lookup_item(t) : scope_disable_lookup_slot())
			continue;
		const int32_t tid = token_ids[t];
		if (tid < 0 || static_cast<uint64_t>(tid) >= cfg_.vocab_size)
			return -EINVAL;
		float *erow = inp_emb.data() + static_cast<size_t>(t) * d;
		dequant_weight_row(emb_b, static_cast<uint64_t>(tid), d, erow);
		for (uint32_t j = 0u; j < d; j++)
			erow[j] *= emb_scale;

		if (static_cast<uint64_t>(tid) < ple_vocab) {
			if (is_3d_tok) {
				TensorView tok_2d{};
				const int s_rc = slice_weight_expert_2d(gemma4_ple_tok_embd_,
				                                        static_cast<uint32_t>(tid),
				                                        0u, 0u, tok_2d);
				if (s_rc != 0)
					return s_rc;
				const WeightBundle tok_b = weight_bundle_from_tensor_view(tok_2d);
				for (uint32_t i = 0u; i < n_local; i++) {
					const uint32_t gl = layer_start_ + i;
					float *dst = gemma4_ple_cur_.data() +
					             (static_cast<size_t>(t) * n_local + i) * ple_d;
					dequant_weight_row(tok_b, gl, ple_d, dst);
					for (uint32_t j = 0u; j < ple_d; j++)
						dst[j] *= tok_ple_scale;
				}
			} else {
				dequant_weight_row(pt_b, static_cast<uint64_t>(tid), total_ple_cols,
				                   tok_row.data());
				for (uint32_t i = 0u; i < n_local; i++) {
					const uint32_t gl = layer_start_ + i;
					const float *src =
						tok_row.data() + static_cast<size_t>(gl) * ple_d;
					float *dst = gemma4_ple_cur_.data() +
					             (static_cast<size_t>(t) * n_local + i) * ple_d;
					for (uint32_t j = 0u; j < ple_d; j++)
						dst[j] = src[j] * tok_ple_scale;
				}
			}
		}
	}

	const WeightBundle mp_b =
		gemma4_ple_model_proj_is_fused_
			? weight_bundle_from_tensor_view(gemma4_ple_model_proj_fused_)
			: WeightBundle{};
	std::vector<float> proj_out(static_cast<size_t>(n_tokens) * ple_d);
	for (uint32_t i = 0u; i < n_local; i++) {
		if (gemma4_ple_model_proj_is_fused_) {
			const uint64_t row_base = static_cast<uint64_t>(layer_start_ + i) * ple_d;
			pool_->parallel_rows(ple_d, [&](uint32_t r0, uint32_t r1) {
				for (uint32_t r = r0; r < r1; r++) {
					const uint64_t row_idx = row_base + r;
					for (uint32_t t = 0u; t < n_tokens; t++) {
						const float *x_t =
							inp_emb.data() + static_cast<size_t>(t) * d;
						proj_out[static_cast<size_t>(t) * ple_d + r] =
							dot_weight_row(mp_b, row_idx, x_t, d);
					}
				}
			});
		} else {
			matmul(inp_emb.data(), n_tokens, gemma4_ple_model_proj_layers_[i], nullptr,
			       proj_out.data());
		}
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (batched ? scope_disable_lookup_item(t) : scope_disable_lookup_slot())
				continue;
			float *pr = proj_out.data() + static_cast<size_t>(t) * ple_d;
			for (uint32_t j = 0u; j < ple_d; j++)
				pr[j] *= inv_sqrt_d;
			rmsnorm_vec(pr, gemma4_ple_proj_norm_w_.data(), pr, ple_d, cfg_.rms_eps);
			float *dst = gemma4_ple_cur_.data() +
			             (static_cast<size_t>(t) * n_local + i) * ple_d;
			for (uint32_t j = 0u; j < ple_d; j++)
				dst[j] = (dst[j] + pr[j]) * inv_sqrt_2;
		}
	}
	return 0;
}

void CpuRefBackend::altup_expand_rows(float *res_buf, uint32_t n_tokens) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t p = cfg_.altup_num_inputs;
	const size_t res_dim = static_cast<size_t>(p) * d;
	const double inv_d = 1.0 / static_cast<double>(d);

	std::vector<float> h0(static_cast<size_t>(n_tokens) * d);
	std::vector<float> target_mag(n_tokens, 0.0f);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *src = res_buf + static_cast<size_t>(t) * res_dim;
		float *dst = h0.data() + static_cast<size_t>(t) * d;
		std::memcpy(dst, src, static_cast<size_t>(d) * sizeof(float));
		double ms = 0.0;
		for (uint32_t i = 0u; i < d; i++) {
			const double v = static_cast<double>(src[i]);
			ms += v * v;
		}
		target_mag[t] = static_cast<float>(std::sqrt(ms * inv_d));
	}

	std::vector<float> proj(static_cast<size_t>(n_tokens) * d);
	for (uint32_t s = 1u; s < p; s++) {
		matmul(h0.data(), n_tokens, altup_proj_[s - 1u], nullptr, proj.data());
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *pr = proj.data() + static_cast<size_t>(t) * d;
			float *dst = res_buf + static_cast<size_t>(t) * res_dim +
			             static_cast<size_t>(s) * d;
			double ms = 0.0;
			for (uint32_t i = 0u; i < d; i++) {
				const double v = static_cast<double>(pr[i]);
				ms += v * v;
			}
			const float new_mag =
				static_cast<float>(std::sqrt(std::max(ms * inv_d, 1e-5)));
			const float scale = target_mag[t] / new_mag;
			for (uint32_t i = 0u; i < d; i++)
				dst[i] = pr[i] * scale;
		}
	}
}

void CpuRefBackend::altup_unembed_rows(const float *res_buf, uint32_t n_tokens,
                                       float *out_rows) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t p = cfg_.altup_num_inputs;
	const size_t res_dim = static_cast<size_t>(p) * d;
	const double inv_d = 1.0 / static_cast<double>(d);

	std::vector<float> target_mag(n_tokens, 0.0f);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *s0 = res_buf + static_cast<size_t>(t) * res_dim;
		float *acc = out_rows + static_cast<size_t>(t) * d;
		std::memcpy(acc, s0, static_cast<size_t>(d) * sizeof(float));
		double ms = 0.0;
		for (uint32_t i = 0u; i < d; i++) {
			const double v = static_cast<double>(s0[i]);
			ms += v * v;
		}
		target_mag[t] = static_cast<float>(std::sqrt(ms * inv_d));
	}

	std::vector<float> stream_in(static_cast<size_t>(n_tokens) * d);
	std::vector<float> proj(static_cast<size_t>(n_tokens) * d);
	for (uint32_t s = 1u; s < p; s++) {
		for (uint32_t t = 0u; t < n_tokens; t++) {
			std::memcpy(stream_in.data() + static_cast<size_t>(t) * d,
			            res_buf + static_cast<size_t>(t) * res_dim +
			                    static_cast<size_t>(s) * d,
			            static_cast<size_t>(d) * sizeof(float));
		}
		matmul(stream_in.data(), n_tokens, altup_unembd_proj_[s - 1u], nullptr,
		       proj.data());
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *pr = proj.data() + static_cast<size_t>(t) * d;
			float *acc = out_rows + static_cast<size_t>(t) * d;
			double ms = 0.0;
			for (uint32_t i = 0u; i < d; i++) {
				const double v = static_cast<double>(pr[i]);
				ms += v * v;
			}
			const float new_mag =
				static_cast<float>(std::sqrt(std::max(ms * inv_d, 1e-5)));
			const float scale = target_mag[t] / new_mag;
			for (uint32_t i = 0u; i < d; i++)
				acc[i] += pr[i] * scale;
		}
	}

	const float inv_p = 1.0f / static_cast<float>(p);
	const size_t total = static_cast<size_t>(n_tokens) * d;
	for (size_t i = 0u; i < total; i++)
		out_rows[i] *= inv_p;
}

void CpuRefBackend::altup_compute_modalities(const CpuLayerWeights &lw, const float *x,
                                             uint32_t n_tokens,
                                             std::vector<float> &modalities_out) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t p = cfg_.altup_num_inputs;
	const float inv_d = 1.0f / static_cast<float>(d);
	std::vector<float> rn(static_cast<size_t>(n_tokens) * d);
	rmsnorm_rows(x, lw.altup_router_norm_w.data(), rn.data(), n_tokens, d, cfg_.rms_eps);
	for (float &v : rn)
		v *= inv_d;
	modalities_out.resize(static_cast<size_t>(n_tokens) * p);
	matmul(rn.data(), n_tokens, lw.altup_router, nullptr, modalities_out.data());
	for (float &v : modalities_out)
		v = std::tanh(v);
}

int CpuRefBackend::run_gemma3n_layer(size_t idx, uint32_t slot_id, uint32_t pos,
                                     const BatchItem *items, uint32_t n_tokens, bool batched,
                                     std::vector<float> &x_norm, std::vector<float> &block_out)
{
	const auto &lw = layers_[idx];
	const uint32_t d = cfg_.d_model;
	const uint32_t p = cfg_.altup_num_inputs;
	const uint32_t active_idx = cfg_.altup_active_idx;
	const size_t res_dim = static_cast<size_t>(p) * d;
	const size_t td = static_cast<size_t>(n_tokens) * d;

	/* 1. AltUp predict: predictions[c] = h[c] + sum_r coef[c, r] * h[r] */
	std::vector<float> active_in(td);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		std::memcpy(active_in.data() + static_cast<size_t>(t) * d,
		            hidden_.data() + static_cast<size_t>(t) * res_dim +
		                    static_cast<size_t>(active_idx) * d,
		            static_cast<size_t>(d) * sizeof(float));
	}
	std::vector<float> modalities;
	altup_compute_modalities(lw, active_in.data(), n_tokens, modalities);

	std::vector<float> predictions(static_cast<size_t>(n_tokens) * res_dim);
	std::vector<float> active_pred(td);
	std::vector<float> coefs_pp(static_cast<size_t>(p) * p);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *mod = modalities.data() + static_cast<size_t>(t) * p;
		for (uint32_t cr = 0u; cr < p * p; cr++) {
			const float *wrow =
				lw.altup_predict_coef.data() + static_cast<size_t>(cr) * p;
			float acc = 0.0f;
			for (uint32_t k = 0u; k < p; k++)
				acc += wrow[k] * mod[k];
			coefs_pp[cr] = acc;
		}
		const float *h_tok = hidden_.data() + static_cast<size_t>(t) * res_dim;
		float *p_tok = predictions.data() + static_cast<size_t>(t) * res_dim;
		for (uint32_t c = 0u; c < p; c++) {
			float *pc = p_tok + static_cast<size_t>(c) * d;
			const float *hc = h_tok + static_cast<size_t>(c) * d;
			std::memcpy(pc, hc, static_cast<size_t>(d) * sizeof(float));
			for (uint32_t r = 0u; r < p; r++) {
				const float w = coefs_pp[static_cast<size_t>(c) * p + r];
				const float *hr = h_tok + static_cast<size_t>(r) * d;
				for (uint32_t i = 0u; i < d; i++)
					pc[i] += w * hr[i];
			}
		}
		std::memcpy(active_pred.data() + static_cast<size_t>(t) * d,
		            p_tok + static_cast<size_t>(active_idx) * d,
		            static_cast<size_t>(d) * sizeof(float));
	}

	/* 2. Input RMSNorm on active_prediction */
	rmsnorm_rows(active_pred.data(), lw.attn_norm_w.data(), x_norm.data(), n_tokens, d,
	             cfg_.rms_eps);

	/* 3. Laurel low-rank residual branch on active_prediction_normed */
	std::vector<float> laurel_out;
	if (lw.has_laurel) {
		std::vector<float> lmid(static_cast<size_t>(n_tokens) * cfg_.laurel_rank);
		laurel_out.resize(td);
		matmul(x_norm.data(), n_tokens, lw.laurel_l, nullptr, lmid.data());
		matmul(lmid.data(), n_tokens, lw.laurel_r, nullptr, laurel_out.data());
		rmsnorm_rows(laurel_out.data(), lw.laurel_post_norm_w.data(), laurel_out.data(),
		             n_tokens, d, cfg_.rms_eps);
		for (size_t i = 0u; i < td; i++)
			laurel_out[i] += x_norm[i];
	}

	/* 4. Self-attention on active_prediction_normed */
	if (batched) {
		for (uint32_t i = 0u; i < n_tokens; i++) {
			const float *xi = x_norm.data() + static_cast<size_t>(i) * d;
			float *oi = block_out.data() + static_cast<size_t>(i) * d;
			int rc = run_full_attention_paged(idx, items[i].slot_id, xi, items[i].pos,
			                                  1u, oi);
			if (rc != 0)
				return rc;
		}
	} else {
		int rc = run_full_attention_paged(idx, slot_id, x_norm.data(), pos, n_tokens,
		                                  block_out.data());
		if (rc != 0)
			return rc;
	}

	/* 5. Post-attention norm + residual + Laurel combine (/ sqrt(2)) */
	if (cfg_.has_post_norms && !lw.attn_post_norm_w.empty()) {
		rmsnorm_rows(block_out.data(), lw.attn_post_norm_w.data(), block_out.data(),
		             n_tokens, d, cfg_.rms_eps);
	}
	std::vector<float> attn_laurel(td);
	if (lw.has_laurel) {
		const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);
		for (size_t i = 0u; i < td; i++)
			attn_laurel[i] =
				((active_pred[i] + block_out[i]) + laurel_out[i]) * inv_sqrt_2;
	} else {
		for (size_t i = 0u; i < td; i++)
			attn_laurel[i] = active_pred[i] + block_out[i];
	}

	/* 6. Pre-FFN norm + MLP (with Gaussian Top-K on sparse layers) + post-FFN norm */
	rmsnorm_rows(attn_laurel.data(), lw.ffn_norm_w.data(), x_norm.data(), n_tokens, d,
	             cfg_.rms_eps);
	run_swiglu_ffn(lw, x_norm.data(), n_tokens, block_out.data());
	if (cfg_.has_post_norms && !lw.ffn_post_norm_w.empty()) {
		rmsnorm_rows(block_out.data(), lw.ffn_post_norm_w.data(), block_out.data(),
		             n_tokens, d, cfg_.rms_eps);
	}
	std::vector<float> activated(td);
	for (size_t i = 0u; i < td; i++)
		activated[i] = attn_laurel[i] + block_out[i];

	/* 7. AltUp correct: corrected[s] = predictions[s] + (coefs[s] + 1) * (activated - predictions[active_idx]) */
	altup_compute_modalities(lw, activated.data(), n_tokens, modalities);
	std::vector<float> coefs_p(p);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *mod = modalities.data() + static_cast<size_t>(t) * p;
		for (uint32_t s = 0u; s < p; s++) {
			const float *wrow =
				lw.altup_correct_coef.data() + static_cast<size_t>(s) * p;
			float acc = 1.0f;
			for (uint32_t k = 0u; k < p; k++)
				acc += wrow[k] * mod[k];
			coefs_p[s] = acc;
		}
		const float *act_t = activated.data() + static_cast<size_t>(t) * d;
		const float *p_tok = predictions.data() + static_cast<size_t>(t) * res_dim;
		const float *p_act = p_tok + static_cast<size_t>(active_idx) * d;
		float *h_tok = hidden_.data() + static_cast<size_t>(t) * res_dim;
		for (uint32_t s = 0u; s < p; s++) {
			const float c = coefs_p[s];
			const float *ps = p_tok + static_cast<size_t>(s) * d;
			float *hs = h_tok + static_cast<size_t>(s) * d;
			for (uint32_t i = 0u; i < d; i++)
				hs[i] = ps[i] + c * (act_t[i] - p_act[i]);
		}
	}

	/* 8. Optional scale_corrected_output + stateless token PLE injected into inactive streams 1..p-1 */
	if (lw.has_gemma4_ple) {
		bool any_enabled = !batched ? !scope_disable_lookup_slot() : false;
		if (batched) {
			for (uint32_t t = 0u; t < n_tokens; t++) {
				if (!scope_disable_lookup_item(t)) {
					any_enabled = true;
					break;
				}
			}
		}
		if (any_enabled) {
			std::vector<float> first_pred(td);
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const float *src = hidden_.data() +
				                   static_cast<size_t>(t) * res_dim +
				                   static_cast<size_t>(active_idx) * d;
				float *dst = first_pred.data() + static_cast<size_t>(t) * d;
				if (!lw.altup_correct_scale.empty()) {
					for (uint32_t i = 0u; i < d; i++)
						dst[i] = src[i] * lw.altup_correct_scale[i];
				} else {
					std::memcpy(dst, src,
					            static_cast<size_t>(d) * sizeof(float));
				}
			}
			const uint32_t ple_d = cfg_.gemma4_ple_dim;
			const size_t n_local = layers_.size();
			std::vector<float> gate(static_cast<size_t>(n_tokens) * ple_d);
			matmul(first_pred.data(), n_tokens, lw.gemma4_ple_inp_gate, nullptr,
			       gate.data());
			for (uint32_t t = 0u; t < n_tokens; t++) {
				float *gt = gate.data() + static_cast<size_t>(t) * ple_d;
				if (batched && scope_disable_lookup_item(t)) {
					std::memset(gt, 0,
					            static_cast<size_t>(ple_d) * sizeof(float));
					continue;
				}
				const float *pt = gemma4_ple_cur_.data() +
				                  (static_cast<size_t>(t) * n_local + idx) * ple_d;
				for (uint32_t j = 0u; j < ple_d; j++)
					gt[j] = gelu_tanh_f32(gt[j]) * pt[j];
			}
			std::vector<float> ple_out(td);
			matmul(gate.data(), n_tokens, lw.gemma4_ple_proj, nullptr, ple_out.data());
			rmsnorm_rows(ple_out.data(), lw.gemma4_ple_post_norm_w.data(),
			             ple_out.data(), n_tokens, d, cfg_.rms_eps);
			for (uint32_t t = 0u; t < n_tokens; t++) {
				if (batched && scope_disable_lookup_item(t))
					continue;
				const float *psrc = ple_out.data() + static_cast<size_t>(t) * d;
				float *h_tok = hidden_.data() + static_cast<size_t>(t) * res_dim;
				for (uint32_t s = 1u; s < p; s++) {
					float *hs = h_tok + static_cast<size_t>(s) * d;
					for (uint32_t i = 0u; i < d; i++)
						hs[i] += psrc[i];
				}
			}
		}
	}

	return 0;
}

void CpuRefBackend::apply_gemma4_ple_layer(size_t local_idx, const CpuLayerWeights &lw,
                                           uint32_t n_tokens, bool batched)
{
	if (!batched && scope_disable_lookup_slot())
		return;
	bool any_enabled = !batched;
	if (batched) {
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (!scope_disable_lookup_item(t)) {
				any_enabled = true;
				break;
			}
		}
	}
	if (!any_enabled)
		return;

	const uint32_t d = cfg_.d_model;
	const uint32_t ple_d = cfg_.gemma4_ple_dim;
	const size_t n_local = layers_.size();
	std::vector<float> gate(static_cast<size_t>(n_tokens) * ple_d);
	matmul(hidden_.data(), n_tokens, lw.gemma4_ple_inp_gate, nullptr, gate.data());
	for (uint32_t t = 0u; t < n_tokens; t++) {
		float *gt = gate.data() + static_cast<size_t>(t) * ple_d;
		if (batched && scope_disable_lookup_item(t)) {
			std::memset(gt, 0, static_cast<size_t>(ple_d) * sizeof(float));
			continue;
		}
		const float *pt = gemma4_ple_cur_.data() +
		                  (static_cast<size_t>(t) * n_local + local_idx) * ple_d;
		for (uint32_t j = 0u; j < ple_d; j++)
			gt[j] = gelu_tanh_f32(gt[j]) * pt[j];
	}
	std::vector<float> proj(static_cast<size_t>(n_tokens) * d);
	matmul(gate.data(), n_tokens, lw.gemma4_ple_proj, nullptr, proj.data());
	rmsnorm_rows(proj.data(), lw.gemma4_ple_post_norm_w.data(), proj.data(), n_tokens, d,
	             cfg_.rms_eps);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		if (batched && scope_disable_lookup_item(t))
			continue;
		float *hdst = hidden_.data() + static_cast<size_t>(t) * d;
		const float *psrc = proj.data() + static_cast<size_t>(t) * d;
		for (uint32_t j = 0u; j < d; j++)
			hdst[j] += psrc[j];
	}
}

} /* namespace cinder::cpu_internal */
