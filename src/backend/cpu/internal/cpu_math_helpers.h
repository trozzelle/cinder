/*
 * Cinder: backend/cpu/internal/cpu_math_helpers.h
 *
 * Internal stateless math, norm, RoPE, and wire conversion helpers for
 * src/backend/cpu/. Never include outside src/backend/cpu/.
 */
#ifndef CINDER_BACKEND_CPU_INTERNAL_CPU_MATH_HELPERS_H
#define CINDER_BACKEND_CPU_INTERNAL_CPU_MATH_HELPERS_H

#include "core/model_config.h"
#include "quant/quant_format.h"
#include "quant/quant_slice_plan.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder::cpu_internal
{

struct CpuLayerState;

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

inline float relu2_f32(float x)
{
	return (x > 0.0f) ? (x * x) : 0.0f;
}

inline void apply_logit_scale(float *data, size_t count, float scale)
{
	if (!(scale > 0.0f) || scale == 1.0f)
		return;
	for (size_t i = 0; i < count; i++)
		data[i] *= scale;
}

inline void apply_logit_softcap(float *data, size_t count, float cap)
{
	if (cap <= 0.0f)
		return;
	for (size_t i = 0; i < count; i++)
		data[i] = cap * std::tanh(data[i] / cap);
}

inline TensorView make_sliced_tensor_view(const TensorView &src, uint64_t K, uint64_t n_rows,
                                          const WeightBundle &bound)
{
	TensorView res = src;
	res.ndims = 2u;
	res.dims[0] = K;
	res.dims[1] = n_rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle = bound;
	res.data = bound.planes[0].data;
	res.nbytes = bound.planes[0].nbytes;
	return res;
}

inline SlicePlanStatus try_split_tensor_rows(const TensorView &src, uint64_t expected_K,
                                             uint64_t expected_R, uint64_t base_row_off,
                                             const uint32_t *part_rows, uint32_t n_parts,
                                             std::vector<TensorView> &out_views, int &out_err)
{
	out_views.clear();
	out_err = -EINVAL;
	if (src.ndims != 2u || src.dims[0] != expected_K || src.dims[1] != expected_R ||
	    expected_K == 0u || expected_R == 0u) {
		return SlicePlanStatus::HardError;
	}
	const WeightBundle wb = weight_bundle_from_tensor_view(src);
	if (wb.format != src.format || wb.ggml_type != src.type)
		return SlicePlanStatus::HardError;
	const int vrc = validate_materialized_weight_bundle(wb, expected_K, expected_R);
	if (vrc != 0) {
		out_err = vrc;
		return SlicePlanStatus::HardError;
	}
	std::vector<WeightSlicePlan> plans;
	const SlicePlanStatus st = plan_nway_row_split(wb, expected_K, expected_R, base_row_off,
	                                               part_rows, n_parts, plans, &out_err);
	if (st != SlicePlanStatus::Ready)
		return st;
	out_views.resize(n_parts);
	for (uint32_t i = 0u; i < n_parts; i++) {
		WeightBundle bound{};
		const int brc = bind_weight_slice(wb, plans[i], bound);
		if (brc != 0) {
			out_views.clear();
			out_err = brc;
			return SlicePlanStatus::HardError;
		}
		out_views[i] = make_sliced_tensor_view(src, expected_K, part_rows[i], bound);
	}
	out_err = 0;
	return SlicePlanStatus::Ready;
}

void write_floats_wire(uint8_t *dst, const float *src, size_t n_elems, bool wire_f32);
void read_floats_wire(const uint8_t *src, float *dst, size_t n_elems, bool wire_f32);
void rmsnorm_vec(const float *x, const float *w, float *out, uint32_t n, float eps);
void rmsnorm_vec_unit(float *x, uint32_t n, float eps);
void rmsnorm_rows(const float *x, const float *w, float *out, uint32_t n_tokens, uint32_t d,
                  float eps);
void layernorm_vec(const float *x, const float *w, const float *b, float *out, uint32_t n,
                   float eps);
void layernorm_rows(const float *x, const float *w, const float *b, float *out, uint32_t n_tokens,
                    uint32_t d, float eps);
void layernorm_heads_2d(float *buf, const float *w, uint32_t n_tokens, uint32_t n_heads,
                        uint32_t head_dim, float eps);
float apply_encoder_ffn_act(FfnActivation act, float x);
void apply_rope_vec(float *vec, uint32_t rdim, uint32_t pos, float theta, bool neox);
void reset_layer_state(CpuLayerState &st);

} /* namespace cinder::cpu_internal */

#endif /* CINDER_BACKEND_CPU_INTERNAL_CPU_MATH_HELPERS_H */
