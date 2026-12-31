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

#include <cmath>
#include <cstddef>
#include <cstdint>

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

inline TensorView expert_slice_2d(const TensorView &t3d, uint32_t expert_idx, uint64_t row_off = 0u,
                                  uint64_t n_rows = 0u)
{
	TensorView v{};
	if (slice_weight_expert_2d(t3d, expert_idx, row_off, n_rows, v) == 0)
		return v;
	return v;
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
