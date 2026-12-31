/*
 * Cinder: backend/cpu/math.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "base/cpu_parallel.h"
#include "core/model_config.h"
#include "core/rope_math.h"
#include "formats/encoder_model.h"
#include "formats/lora.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cinder::cpu_internal
{

void write_floats_wire(uint8_t *dst, const float *src, size_t n_elems, bool wire_f32)
{
	if (wire_f32) {
		std::memcpy(dst, src, n_elems * sizeof(float));
	} else {
		for (size_t i = 0; i < n_elems; i++)
			write_u16_le(dst + i * 2u, f32_to_f16(src[i]));
	}
}

void read_floats_wire(const uint8_t *src, float *dst, size_t n_elems, bool wire_f32)
{
	if (wire_f32) {
		std::memcpy(dst, src, n_elems * sizeof(float));
	} else {
		for (size_t i = 0; i < n_elems; i++)
			dst[i] = f16_to_f32(read_u16_le(src + i * 2u));
	}
}

void rmsnorm_vec(const float *x, const float *w, float *out, uint32_t n, float eps)
{
	float ss = 0.0f;
	for (uint32_t i = 0; i < n; i++)
		ss += x[i] * x[i];
	const float inv = 1.0f / std::sqrtf(ss / static_cast<float>(n) + eps);
	for (uint32_t i = 0; i < n; i++)
		out[i] = x[i] * inv * w[i];
}

void rmsnorm_vec_unit(float *x, uint32_t n, float eps)
{
	float ss = 0.0f;
	for (uint32_t i = 0; i < n; i++)
		ss += x[i] * x[i];
	const float inv = 1.0f / std::sqrtf(ss / static_cast<float>(n) + eps);
	for (uint32_t i = 0; i < n; i++)
		x[i] *= inv;
}

void rmsnorm_rows(const float *x, const float *w, float *out, uint32_t n_tokens, uint32_t d,
                  float eps)
{
	for (uint32_t t = 0; t < n_tokens; t++) {
		rmsnorm_vec(x + static_cast<size_t>(t) * d, w, out + static_cast<size_t>(t) * d, d,
		            eps);
	}
}

void layernorm_vec(const float *x, const float *w, const float *b, float *out, uint32_t n,
                   float eps)
{
	double mean = 0.0;
	for (uint32_t i = 0; i < n; i++)
		mean += static_cast<double>(x[i]);
	mean /= static_cast<double>(n);
	double var = 0.0;
	for (uint32_t i = 0; i < n; i++) {
		const double diff = static_cast<double>(x[i]) - mean;
		var += diff * diff;
	}
	var /= static_cast<double>(n);
	const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
	for (uint32_t i = 0; i < n; i++) {
		double y = (static_cast<double>(x[i]) - mean) * inv;
		if (w)
			y *= static_cast<double>(w[i]);
		if (b)
			y += static_cast<double>(b[i]);
		out[i] = static_cast<float>(y);
	}
}

void layernorm_rows(const float *x, const float *w, const float *b, float *out, uint32_t n_tokens,
                    uint32_t d, float eps)
{
	for (uint32_t t = 0; t < n_tokens; t++) {
		layernorm_vec(x + static_cast<size_t>(t) * d, w, b,
		              out + static_cast<size_t>(t) * d, d, eps);
	}
}

void layernorm_heads_2d(float *buf, const float *w, uint32_t n_tokens, uint32_t n_heads,
                        uint32_t head_dim, float eps)
{
	for (uint32_t t = 0u; t < n_tokens; t++) {
		for (uint32_t h = 0u; h < n_heads; h++) {
			float *row = buf + (static_cast<size_t>(t) * n_heads + h) * head_dim;
			const float *wh = w + static_cast<size_t>(h) * head_dim;
			layernorm_vec(row, wh, nullptr, row, head_dim, eps);
		}
	}
}

float apply_encoder_ffn_act(FfnActivation act, float x)
{
	switch (act) {
	case FfnActivation::SwiGlu:
	case FfnActivation::GptOssSwiGlu:
		return x / (1.0f + std::expf(-x));
	case FfnActivation::GeluExact:
	case FfnActivation::GeGluExact:
		return encoder_gelu_exact(x);
	case FfnActivation::GeluTanh:
	case FfnActivation::GeGluTanh:
		return encoder_gelu_tanh(x);
	case FfnActivation::ReLU2:
		return relu2_f32(x);
	}
	return x;
}

void CpuRefBackend::matmul_split_pair(const float *x, uint32_t n_tokens, const TensorView &w,
                                      uint32_t a_dim, uint32_t b_dim, float *out_a,
                                      float *out_b) const
{
	const size_t row_dim = static_cast<size_t>(a_dim) + static_cast<size_t>(b_dim);
	std::vector<float> tmp(static_cast<size_t>(n_tokens) * row_dim);
	matmul(x, n_tokens, w, nullptr, tmp.data());
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *src = tmp.data() + static_cast<size_t>(t) * row_dim;
		if (a_dim > 0u) {
			std::memcpy(out_a + static_cast<size_t>(t) * a_dim, src,
			            static_cast<size_t>(a_dim) * sizeof(float));
		}
		if (b_dim > 0u) {
			std::memcpy(out_b + static_cast<size_t>(t) * b_dim, src + a_dim,
			            static_cast<size_t>(b_dim) * sizeof(float));
		}
	}
}

void CpuRefBackend::matmul(const float *x, uint32_t n_tokens, const TensorView &w,
                           const std::vector<float> *bias, float *y) const
{
	const uint64_t K = w.dims[0];
	const uint32_t R = static_cast<uint32_t>(w.dims[1]);
	const WeightBundle wb = weight_bundle_from_tensor_view(w);
	const QuantCpuOps *ops = find_quant_cpu_ops(wb.format);
	const float *bias_ptr = (bias && bias->size() == R) ? bias->data() : nullptr;

	pool_->parallel_rows(R, [&](uint32_t r0, uint32_t r1) {
		for (uint32_t r = r0; r < r1; r++) {
			const float b = bias_ptr ? bias_ptr[r] : 0.0f;
			for (uint32_t t = 0; t < n_tokens; t++) {
				const float *xt = x + static_cast<size_t>(t) * K;
				y[static_cast<size_t>(t) * R + r] =
					(ops ? ops->dot_row(wb, r, xt, K) : 0.0f) + b;
			}
		}
	});

	if (!active_lora_by_weight_.empty()) {
		auto it = active_lora_by_weight_.find(&w);
		if (it != active_lora_by_weight_.end()) {
			for (const ActiveCpuLoraEntry &e : it->second) {
				lora_add_residual_cpu(x, n_tokens, static_cast<uint32_t>(K),
				                      e.target->a_f32.data(),
				                      e.target->b_f32.data(), e.target->rank,
				                      e.target->out_dim, R, e.target->out_offset,
				                      e.eff_scale, y);
			}
		}
	}
}

void apply_rope_vec(float *vec, uint32_t rdim, uint32_t pos, float theta, bool neox)
{
	const uint32_t half = rdim / 2u;
	const float fpos = static_cast<float>(pos);
	const float inv_rdim = 1.0f / static_cast<float>(rdim);

	if (neox) {
		for (uint32_t i = 0; i < half; i++) {
			const float freq =
				1.0f / std::powf(theta, 2.0f * static_cast<float>(i) * inv_rdim);
			const float ang = fpos * freq;
			const float c = std::cosf(ang);
			const float s = std::sinf(ang);
			const float x0 = vec[i];
			const float x1 = vec[i + half];
			vec[i] = x0 * c - x1 * s;
			vec[i + half] = x0 * s + x1 * c;
		}
	} else {
		for (uint32_t i = 0; i < half; i++) {
			const float freq =
				1.0f / std::powf(theta, 2.0f * static_cast<float>(i) * inv_rdim);
			const float ang = fpos * freq;
			const float c = std::cosf(ang);
			const float s = std::sinf(ang);
			const float x0 = vec[2u * i];
			const float x1 = vec[2u * i + 1u];
			vec[2u * i] = x0 * c - x1 * s;
			vec[2u * i + 1u] = x0 * s + x1 * c;
		}
	}
}

void CpuRefBackend::apply_rope(float *vec, uint32_t pos, uint32_t global_layer) const
{
	const uint32_t layer_hd = (global_layer != 0xFFFFFFFFu)
	                                  ? cfg_.head_dim_for_layer(global_layer)
	                                  : cfg_.head_dim;
	const uint32_t rdim = !cfg_.layer_head_dims.empty()
	                              ? layer_hd
	                              : (cfg_.rotary_dim > 0u ? cfg_.rotary_dim : layer_hd);
	const uint32_t half = rdim / 2u;
	if (half == 0u)
		return;
	const bool use_local = (global_layer != 0xFFFFFFFFu) &&
	                       rope_uses_local_table(cfg_, global_layer) &&
	                       rope_inv_freq_local_.size() == half;
	const std::vector<float> &tbl = use_local ? rope_inv_freq_local_ : rope_inv_freq_;
	if (tbl.size() == half) {
		const float mscale = use_local ? 1.0f : rope_mscale_;
		for (uint32_t i = 0u; i < half; i++) {
			const float ang = static_cast<float>(pos) * tbl[i];
			const float c = std::cosf(ang) * mscale;
			const float s = std::sinf(ang) * mscale;
			const uint32_t idx0 = cfg_.rope_neox ? i : (2u * i);
			const uint32_t idx1 = cfg_.rope_neox ? (i + half) : (2u * i + 1u);
			const float x0 = vec[idx0];
			const float x1 = vec[idx1];
			vec[idx0] = x0 * c - x1 * s;
			vec[idx1] = x0 * s + x1 * c;
		}
		return;
	}
	apply_rope_vec(vec, rdim, pos, cfg_.rope_theta, cfg_.rope_neox);
}

uint32_t CpuRefBackend::rope_position(uint32_t slot_id, uint32_t kv_pos) const
{
	const int64_t delta = slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
	return static_cast<uint32_t>(std::max<int64_t>(0, static_cast<int64_t>(kv_pos) + delta));
}

void CpuRefBackend::apply_rope_mrope(float *vec, const int32_t *pos3, uint32_t global_layer) const
{
	const uint32_t rdim = cfg_.rotary_dim > 0u ? cfg_.rotary_dim : cfg_.head_dim;
	const uint32_t half = rdim / 2u;
	if (half == 0u || mrope_axis_lut_.size() != half) {
		apply_rope(vec, static_cast<uint32_t>(std::max<int32_t>(0, pos3[0])), global_layer);
		return;
	}
	const bool use_local = (global_layer != 0xFFFFFFFFu) &&
	                       rope_uses_local_table(cfg_, global_layer) &&
	                       rope_inv_freq_local_.size() == half;
	const std::vector<float> &tbl = use_local ? rope_inv_freq_local_ : rope_inv_freq_;
	const float mscale = (use_local || tbl.size() != half) ? 1.0f : rope_mscale_;
	const float inv_rdim = 1.0f / static_cast<float>(rdim);
	for (uint32_t i = 0u; i < half; i++) {
		const float freq =
			(tbl.size() == half)
				? tbl[i]
				: 1.0f / std::powf(cfg_.rope_theta,
		                                   2.0f * static_cast<float>(i) * inv_rdim);
		const float ang =
			static_cast<float>(std::max<int32_t>(0, pos3[mrope_axis_lut_[i]])) * freq;
		const float c = std::cosf(ang) * mscale;
		const float s = std::sinf(ang) * mscale;
		const uint32_t idx0 = cfg_.rope_neox ? i : (2u * i);
		const uint32_t idx1 = cfg_.rope_neox ? (i + half) : (2u * i + 1u);
		const float x0 = vec[idx0];
		const float x1 = vec[idx1];
		vec[idx0] = x0 * c - x1 * s;
		vec[idx1] = x0 * s + x1 * c;
	}
}

void CpuRefBackend::apply_rope_chunk_token(float *vec, uint32_t t, uint32_t rope_pos,
                                           uint32_t global_layer) const
{
	if (!pending_mrope_pos_.empty())
		apply_rope_mrope(vec, pending_mrope_pos_.data() + static_cast<size_t>(t) * 3u,
		                 global_layer);
	else
		apply_rope(vec, rope_pos, global_layer);
}

} /* namespace cinder::cpu_internal */
