/*
 * Cinder: engine/rope_math.cpp
 *
 * Pure zero-GPU generalized RoPE inverse-frequency table and mscale computation.
 */
#include "rope_math.h"

#include <algorithm>
#include <cerrno>
#include <cmath>

namespace cinder
{
namespace
{

constexpr double kTwoPi = 6.283185307179586476925286766559;

} /* namespace */

float rope_yarn_get_mscale(float factor, float mscale)
{
	if (!std::isfinite(factor) || !std::isfinite(mscale) || !(factor > 1.0f))
		return 1.0f;
	return static_cast<float>(
		0.1 * static_cast<double>(mscale) * std::log(static_cast<double>(factor)) + 1.0);
}

int compute_rope_inv_freq(uint32_t rotary_dim, float rope_theta, const RopeScalingParams &scaling,
                          std::vector<float> &inv_freq_out, float &mscale_out)
{
	inv_freq_out.clear();
	mscale_out = 1.0f;

	if (rotary_dim < 2u || (rotary_dim & 1u) != 0u)
		return -EINVAL;
	if (!std::isfinite(rope_theta) || !(rope_theta > 0.0f))
		return -EINVAL;
	if (!std::isfinite(scaling.factor) || !(scaling.factor > 0.0f))
		return -EINVAL;
	if (!std::isfinite(scaling.attention_factor) || scaling.attention_factor < 0.0f)
		return -EINVAL;

	const uint32_t half = rotary_dim / 2u;
	const double dim_d = static_cast<double>(rotary_dim);
	const double theta = static_cast<double>(rope_theta);

	std::vector<double> base(half);
	for (uint32_t i = 0u; i < half; i++)
		base[i] = std::pow(theta, -2.0 * static_cast<double>(i) / dim_d);

	inv_freq_out.resize(half);

	switch (scaling.type) {
	case RopeScalingType::None: {
		for (uint32_t i = 0u; i < half; i++)
			inv_freq_out[i] = static_cast<float>(base[i]);
		mscale_out = (scaling.attention_factor > 0.0f) ? scaling.attention_factor : 1.0f;
		return 0;
	}
	case RopeScalingType::Linear: {
		const double f = static_cast<double>(scaling.factor);
		for (uint32_t i = 0u; i < half; i++)
			inv_freq_out[i] = static_cast<float>(base[i] / f);
		mscale_out = (scaling.attention_factor > 0.0f) ? scaling.attention_factor : 1.0f;
		return 0;
	}
	case RopeScalingType::Llama3: {
		if (scaling.orig_ctx == 0u || !std::isfinite(scaling.low_freq_factor) ||
		    !std::isfinite(scaling.high_freq_factor) || !(scaling.low_freq_factor > 0.0f) ||
		    !(scaling.high_freq_factor > scaling.low_freq_factor))
			return -EINVAL;

		const double factor = static_cast<double>(scaling.factor);
		const double orig_ctx = static_cast<double>(scaling.orig_ctx);
		const double low_f = static_cast<double>(scaling.low_freq_factor);
		const double high_f = static_cast<double>(scaling.high_freq_factor);
		const double low_wl = orig_ctx / low_f;
		const double high_wl = orig_ctx / high_f;

		for (uint32_t i = 0u; i < half; i++) {
			const double freq = base[i];
			const double wl = kTwoPi / freq;
			double out = freq;
			if (wl < high_wl) {
				out = freq;
			} else if (wl > low_wl) {
				out = freq / factor;
			} else {
				const double smooth = (orig_ctx / wl - low_f) / (high_f - low_f);
				out = (1.0 - smooth) * (freq / factor) + smooth * freq;
			}
			inv_freq_out[i] = static_cast<float>(out);
		}
		mscale_out = (scaling.attention_factor > 0.0f) ? scaling.attention_factor : 1.0f;
		return 0;
	}
	case RopeScalingType::Yarn: {
		if (!std::isfinite(scaling.beta_fast) || !std::isfinite(scaling.beta_slow) ||
		    !(scaling.beta_fast > 0.0f) || !(scaling.beta_slow > 0.0f) ||
		    !std::isfinite(scaling.mscale) || !std::isfinite(scaling.mscale_all_dim) ||
		    scaling.mscale < 0.0f || scaling.mscale_all_dim < 0.0f)
			return -EINVAL;
		if (scaling.factor <= 1.0f) {
			for (uint32_t i = 0u; i < half; i++)
				inv_freq_out[i] = static_cast<float>(base[i]);
			mscale_out =
				(scaling.attention_factor > 0.0f) ? scaling.attention_factor : 1.0f;
			return 0;
		}
		if (scaling.orig_ctx == 0u || !(theta > 1.0))
			return -EINVAL;

		const double factor = static_cast<double>(scaling.factor);
		const double orig_ctx = static_cast<double>(scaling.orig_ctx);
		auto correction_dim = [&](double rotations) {
			return dim_d * std::log(orig_ctx / (rotations * kTwoPi)) /
			       (2.0 * std::log(theta));
		};
		const double low = std::max(std::floor(correction_dim(scaling.beta_fast)), 0.0);
		const double high =
			std::min(std::ceil(correction_dim(scaling.beta_slow)), dim_d - 1.0);
		const double span = (high > low) ? (high - low) : 0.001;

		for (uint32_t i = 0u; i < half; i++) {
			const double ramp =
				std::min(std::max((static_cast<double>(i) - low) / span, 0.0), 1.0);
			const double keep = 1.0 - ramp;
			inv_freq_out[i] = static_cast<float>((base[i] / factor) * (1.0 - keep) +
			                                     base[i] * keep);
		}

		if (scaling.attention_factor > 0.0f) {
			mscale_out = scaling.attention_factor;
		} else if (scaling.mscale > 0.0f && scaling.mscale_all_dim > 0.0f) {
			const float num = rope_yarn_get_mscale(scaling.factor, scaling.mscale);
			const float den =
				rope_yarn_get_mscale(scaling.factor, scaling.mscale_all_dim);
			mscale_out = (den > 0.0f) ? (num / den) : 1.0f;
		} else {
			mscale_out = rope_yarn_get_mscale(scaling.factor, 1.0f);
		}
		return 0;
	}
	}

	return -EINVAL;
}

bool rope_uses_local_table(const ModelConfig &cfg, uint32_t layer)
{
	return cfg.rope_theta_local > 0.0f && cfg.layer_sliding_window(layer) > 0u;
}

} /* namespace cinder */
