/*
 * Cinder: backend/cpu/encoder.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "formats/encoder_model.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::run_bidir_layer_cpu(uint32_t layer_idx, uint32_t n_tokens)
{
	const auto &lw = layers_[layer_idx - layer_start_];
	const uint32_t d = cfg_.d_model;
	const uint32_t H = cfg_.n_heads;
	const uint32_t KV = cfg_.n_kv_heads;
	const uint32_t HD = cfg_.head_dim;
	const uint32_t qdim = H * HD;
	const uint32_t kvdim = KV * HD;
	const uint32_t gqa = H / KV;
	const size_t n_d = static_cast<size_t>(n_tokens) * d;

	std::vector<float> x_norm(n_d);
	const float *attn_in = hidden_.data();
	if (!cfg_.encoder.post_norm && !lw.attn_norm_w.empty()) {
		if (cfg_.encoder.use_layer_norm) {
			layernorm_rows(hidden_.data(), lw.attn_norm_w.data(),
			               lw.attn_norm_b.empty() ? nullptr : lw.attn_norm_b.data(),
			               x_norm.data(), n_tokens, d, cfg_.rms_eps);
		} else {
			rmsnorm_rows(hidden_.data(), lw.attn_norm_w.data(), x_norm.data(), n_tokens,
			             d, cfg_.rms_eps);
		}
		attn_in = x_norm.data();
	}

	std::vector<float> q(static_cast<size_t>(n_tokens) * qdim);
	std::vector<float> k(static_cast<size_t>(n_tokens) * kvdim);
	std::vector<float> v(static_cast<size_t>(n_tokens) * kvdim);
	if (lw.has_fused_qkv) {
		const uint32_t qkv_dim = qdim + 2u * kvdim;
		std::vector<float> qkv(static_cast<size_t>(n_tokens) * qkv_dim);
		matmul(attn_in, n_tokens, lw.attn_qkv_full, &lw.attn_qkv_bias, qkv.data());
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *src = qkv.data() + static_cast<size_t>(t) * qkv_dim;
			std::memcpy(q.data() + static_cast<size_t>(t) * qdim, src,
			            qdim * sizeof(float));
			std::memcpy(k.data() + static_cast<size_t>(t) * kvdim, src + qdim,
			            kvdim * sizeof(float));
			std::memcpy(v.data() + static_cast<size_t>(t) * kvdim, src + qdim + kvdim,
			            kvdim * sizeof(float));
		}
	} else {
		matmul(attn_in, n_tokens, lw.attn_q, &lw.attn_q_bias, q.data());
		matmul(attn_in, n_tokens, lw.attn_k, &lw.attn_k_bias, k.data());
		matmul(attn_in, n_tokens, lw.attn_v, &lw.attn_v_bias, v.data());
	}

	if (!lw.attn_q_norm_w.empty()) {
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t h = 0u; h < H; h++) {
				float *qh = q.data() + (static_cast<size_t>(t) * H + h) * HD;
				rmsnorm_vec(qh, lw.attn_q_norm_w.data(), qh, HD, cfg_.rms_eps);
			}
		}
	}
	if (!lw.attn_k_norm_w.empty()) {
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t h = 0u; h < KV; h++) {
				float *kh = k.data() + (static_cast<size_t>(t) * KV + h) * HD;
				rmsnorm_vec(kh, lw.attn_k_norm_w.data(), kh, HD, cfg_.rms_eps);
			}
		}
	}
	if (cfg_.encoder.use_rope) {
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t h = 0u; h < H; h++)
				apply_rope(q.data() + (static_cast<size_t>(t) * H + h) * HD, t,
				           layer_idx);
			for (uint32_t h = 0u; h < KV; h++)
				apply_rope(k.data() + (static_cast<size_t>(t) * KV + h) * HD, t,
				           layer_idx);
		}
	}

	const float scale = (cfg_.encoder.attn_scale_override > 0.0f)
	                            ? cfg_.encoder.attn_scale_override
	                            : (1.0f / std::sqrtf(static_cast<float>(HD)));
	const uint32_t swa_r = encoder_swa_radius(cfg_, layer_idx);

	std::vector<float> attn_out(static_cast<size_t>(n_tokens) * qdim, 0.0f);
	std::vector<float> scores(n_tokens);
	for (uint32_t qt = 0u; qt < n_tokens; qt++) {
		const uint32_t k_start = (swa_r > 0u && qt > swa_r) ? (qt - swa_r) : 0u;
		const uint32_t k_end = (swa_r > 0u) ? std::min<uint32_t>(n_tokens - 1u, qt + swa_r)
		                                    : (n_tokens - 1u);
		for (uint32_t h = 0u; h < H; h++) {
			const uint32_t kvh = h / gqa;
			const float *qh = q.data() + (static_cast<size_t>(qt) * H + h) * HD;
			float max_s = -std::numeric_limits<float>::infinity();
			for (uint32_t kt = k_start; kt <= k_end; kt++) {
				const float *kh =
					k.data() + (static_cast<size_t>(kt) * KV + kvh) * HD;
				float dot = 0.0f;
				for (uint32_t i = 0u; i < HD; i++)
					dot += qh[i] * kh[i];
				const float s = dot * scale;
				scores[kt] = s;
				if (s > max_s)
					max_s = s;
			}
			float sum_e = 0.0f;
			for (uint32_t kt = k_start; kt <= k_end; kt++) {
				scores[kt] = std::expf(scores[kt] - max_s);
				sum_e += scores[kt];
			}
			const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
			float *oh = attn_out.data() + (static_cast<size_t>(qt) * H + h) * HD;
			std::fill(oh, oh + HD, 0.0f);
			for (uint32_t kt = k_start; kt <= k_end; kt++) {
				const float w = scores[kt] * inv_s;
				const float *vh =
					v.data() + (static_cast<size_t>(kt) * KV + kvh) * HD;
				for (uint32_t i = 0u; i < HD; i++)
					oh[i] += w * vh[i];
			}
		}
	}

	std::vector<float> proj_out(n_d);
	matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, proj_out.data());
	if (cfg_.encoder.post_norm) {
		for (size_t i = 0u; i < n_d; i++)
			hidden_[i] += proj_out[i];
		layernorm_rows(hidden_.data(), lw.attn_post_norm_w.data(),
		               lw.attn_post_norm_b.empty() ? nullptr : lw.attn_post_norm_b.data(),
		               hidden_.data(), n_tokens, d, cfg_.rms_eps);
	} else if (cfg_.encoder.has_post_sublayer_norm) {
		rmsnorm_rows(proj_out.data(), lw.attn_post_norm_w.data(), proj_out.data(), n_tokens,
		             d, cfg_.rms_eps);
		for (size_t i = 0u; i < n_d; i++)
			hidden_[i] += proj_out[i];
	} else {
		for (size_t i = 0u; i < n_d; i++)
			hidden_[i] += proj_out[i];
	}

	/* FFN sublayer */
	const float *ffn_in = hidden_.data();
	if (!cfg_.encoder.post_norm && !lw.ffn_norm_w.empty()) {
		if (cfg_.encoder.use_layer_norm) {
			layernorm_rows(hidden_.data(), lw.ffn_norm_w.data(),
			               lw.ffn_norm_b.empty() ? nullptr : lw.ffn_norm_b.data(),
			               x_norm.data(), n_tokens, d, cfg_.rms_eps);
		} else {
			rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(), x_norm.data(), n_tokens,
			             d, cfg_.rms_eps);
		}
		ffn_in = x_norm.data();
	}

	const uint32_t d_ff = static_cast<uint32_t>(lw.ffn_down.dims[0]);
	std::vector<float> act(static_cast<size_t>(n_tokens) * d_ff);
	if (lw.has_fused_gate_up) {
		std::vector<float> gu(static_cast<size_t>(n_tokens) * 2u * d_ff);
		matmul(ffn_in, n_tokens, lw.ffn_gate_up, &lw.ffn_gate_up_bias, gu.data());
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const float *g = gu.data() + static_cast<size_t>(t) * 2u * d_ff;
			const float *u = g + d_ff;
			float *dst = act.data() + static_cast<size_t>(t) * d_ff;
			for (uint32_t j = 0u; j < d_ff; j++)
				dst[j] = apply_encoder_ffn_act(cfg_.encoder.ffn_act, g[j]) * u[j];
		}
	} else if (lw.ffn_gate.ndims == 0u) {
		matmul(ffn_in, n_tokens, lw.ffn_up, &lw.ffn_up_bias, act.data());
		for (size_t i = 0u; i < act.size(); i++)
			act[i] = apply_encoder_ffn_act(cfg_.encoder.ffn_act, act[i]);
	} else {
		std::vector<float> gate(static_cast<size_t>(n_tokens) * d_ff);
		std::vector<float> up(static_cast<size_t>(n_tokens) * d_ff);
		matmul(ffn_in, n_tokens, lw.ffn_gate, nullptr, gate.data());
		matmul(ffn_in, n_tokens, lw.ffn_up, &lw.ffn_up_bias, up.data());
		for (size_t i = 0u; i < act.size(); i++)
			act[i] = apply_encoder_ffn_act(cfg_.encoder.ffn_act, gate[i]) * up[i];
	}

	matmul(act.data(), n_tokens, lw.ffn_down, &lw.ffn_down_bias, proj_out.data());
	if (cfg_.encoder.post_norm) {
		for (size_t i = 0u; i < n_d; i++)
			hidden_[i] += proj_out[i];
		layernorm_rows(hidden_.data(), lw.ffn_post_norm_w.data(),
		               lw.ffn_post_norm_b.empty() ? nullptr : lw.ffn_post_norm_b.data(),
		               hidden_.data(), n_tokens, d, cfg_.rms_eps);
	} else if (cfg_.encoder.has_post_sublayer_norm) {
		rmsnorm_rows(proj_out.data(), lw.ffn_post_norm_w.data(), proj_out.data(), n_tokens,
		             d, cfg_.rms_eps);
		for (size_t i = 0u; i < n_d; i++)
			hidden_[i] += proj_out[i];
	} else {
		for (size_t i = 0u; i < n_d; i++)
			hidden_[i] += proj_out[i];
	}
	return 0;
}

} /* namespace cinder::cpu_internal */
