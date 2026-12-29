/*
 * Cinder: engine/rope_math.h
 *
 * Pure zero-GPU generalized RoPE inverse-frequency table and attention-magnitude
 * (mscale) computation shared across CpuRefBackend, MetalBackend, and HipBackend.
 *
 * Supports:
 *   - Standard RoPE (RopeScalingType::None)
 *   - Linear interpolation (RopeScalingType::Linear)
 *   - Llama 3 smooth wavelength scaling (RopeScalingType::Llama3)
 *   - YaRN ramp interpolation + mscale (RopeScalingType::Yarn)
 *   - Per-layer local unscaled RoPE base frequency (ModelConfig::rope_theta_local)
 */
#ifndef CINDER_ENGINE_ROPE_MATH_H
#define CINDER_ENGINE_ROPE_MATH_H

#include "core/model_config.h"

#include <cstdint>
#include <vector>

namespace cinder
{

/* YaRN magnitude helper: (factor <= 1) ? 1.0 : (0.1 * mscale * ln(factor) + 1.0). */
float rope_yarn_get_mscale(float factor, float mscale);

/* True when LongRoPE selects long_factors for the given runtime context length. */
bool rope_longrope_uses_long(const RopeScalingParams &scaling, uint32_t runtime_ctx_len);

/*
 * Precompute the [rotary_dim / 2] inverse-frequency table and cosine/sine scale
 * (`mscale_out`) for the requested RoPE configuration.
 * `runtime_ctx_len` (0 = use checkpoint longrope_max_pos) selects LongRoPE short vs. long factors.
 * Returns 0 on success or -EINVAL on invalid geometry/parameters.
 */
int compute_rope_inv_freq(uint32_t rotary_dim, float rope_theta, const RopeScalingParams &scaling,
                          std::vector<float> &inv_freq_out, float &mscale_out,
                          uint32_t runtime_ctx_len = 0u);

/* True when layer `l` should use the unscaled local SWA RoPE table (rope_theta_local). */
bool rope_uses_local_table(const ModelConfig &cfg, uint32_t layer);

/*
 * Build per-rotary-pair axis lookup table of length rotary_dim / 2 with entries
 * in {0 = T, 1 = H, 2 = W} matching upstream contiguous and interleaved MRoPE.
 */
void vision_build_mrope_axis_lut(const MropeParams &mrope, uint32_t rotary_dim,
                                 std::vector<uint8_t> &out_lut);

} /* namespace cinder */

#endif /* CINDER_ENGINE_ROPE_MATH_H */
