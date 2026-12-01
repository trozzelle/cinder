/*
 * Cinder Stage 2b: engine/sampling.h
 *
 * Shared hardened token sampling (double-precision softmax subtraction,
 * std::isfinite guards against NaN/Inf/subnormal temperatures) used by both
 * DualGpuEngine (engine/scheduler.cpp) and ContinuousBatcher
 * (engine/batch_scheduler.cpp).
 */
#ifndef CINDER_ENGINE_SAMPLING_H
#define CINDER_ENGINE_SAMPLING_H

#include "scheduler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace cinder {

inline bool is_stochastic_temperature(float temperature)
{
	return std::isfinite(temperature) && temperature > 0.0f;
}

inline int32_t argmax_token(const float *logits, uint32_t vocab_size)
{
	if (!logits || vocab_size == 0u)
		return 0;
	int32_t best_id = 0;
	float best_val = -std::numeric_limits<float>::infinity();
	bool found = false;
	for (uint32_t i = 0; i < vocab_size; i++) {
		const float v = logits[i];
		if (std::isnan(v))
			continue;
		if (!found || v > best_val) {
			best_val = v;
			best_id  = static_cast<int32_t>(i);
			found    = true;
		}
	}
	return best_id;
}

inline void build_filtered_probs(const float *logits,
				 uint32_t vocab_size,
				 float temperature,
				 uint32_t top_k,
				 float top_p,
				 std::vector<float> &probs)
{
	probs.assign(vocab_size, 0.0f);
	if (vocab_size == 0u)
		return;

	if (!is_stochastic_temperature(temperature)) {
		probs[static_cast<size_t>(argmax_token(logits, vocab_size))] = 1.0f;
		return;
	}

	float max_raw = -std::numeric_limits<float>::infinity();
	bool has_finite = false;
	for (uint32_t i = 0; i < vocab_size; i++) {
		if (!std::isfinite(logits[i]))
			continue;
		if (!has_finite || logits[i] > max_raw) {
			max_raw = logits[i];
			has_finite = true;
		}
	}
	if (!has_finite) {
		probs[static_cast<size_t>(argmax_token(logits, vocab_size))] = 1.0f;
		return;
	}

	const double temp_d = static_cast<double>(temperature);
	const double max_d  = static_cast<double>(max_raw);

	std::vector<std::pair<float, uint32_t>> cand;
	cand.reserve(vocab_size);
	double sum = 0.0;
	for (uint32_t i = 0; i < vocab_size; i++) {
		float p = 0.0f;
		if (std::isfinite(logits[i])) {
			/* Subtract max_raw before dividing by temperature so tiny temperatures
			 * (e.g. 1e-40) never overflow the largest logit to +inf and invert argmax. */
			const double scaled = (static_cast<double>(logits[i]) - max_d) / temp_d;
			const double e = std::exp(scaled);
			if (std::isfinite(e) && e > 0.0)
				p = static_cast<float>(e);
		}
		cand.emplace_back(p, i);
		sum += static_cast<double>(p);
	}
	if (!(sum > 0.0) || !std::isfinite(sum)) {
		probs[static_cast<size_t>(argmax_token(logits, vocab_size))] = 1.0f;
		return;
	}
	const float inv_sum = static_cast<float>(1.0 / sum);
	for (auto &c : cand)
		c.first *= inv_sum;

	size_t keep = cand.size();
	if (top_k > 0u && top_k < cand.size()) {
		std::nth_element(cand.begin(), cand.begin() + top_k, cand.end(),
				 [](const auto &a, const auto &b) {
					 if (a.first != b.first)
						 return a.first > b.first;
					 return a.second < b.second;
				 });
		keep = top_k;
	}

	if (std::isfinite(top_p) && top_p > 0.0f && top_p < 1.0f && keep > 1u) {
		std::sort(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(keep),
			  [](const auto &a, const auto &b) {
				  if (a.first != b.first)
					  return a.first > b.first;
				  return a.second < b.second;
			  });
		float cum = 0.0f;
		size_t new_keep = 0u;
		for (size_t i = 0; i < keep; i++) {
			cum += cand[i].first;
			new_keep = i + 1u;
			if (cum >= top_p)
				break;
		}
		keep = std::max<size_t>(1u, new_keep);
	}

	double norm_sum = 0.0;
	for (size_t i = 0; i < keep; i++)
		norm_sum += static_cast<double>(cand[i].first);

	if (!(norm_sum > 0.0) || !std::isfinite(norm_sum)) {
		probs[cand[0].second] = 1.0f;
		return;
	}

	const float inv_norm = static_cast<float>(1.0 / norm_sum);
	for (size_t i = 0; i < keep; i++)
		probs[cand[i].second] = cand[i].first * inv_norm;
}

inline int32_t sample_from_probs(const std::vector<float> &probs, std::mt19937_64 &rng)
{
	std::uniform_real_distribution<float> dist(0.0f, 1.0f);
	float u = dist(rng);
	float cum = 0.0f;
	int32_t last_nonzero = 0;
	for (size_t i = 0; i < probs.size(); i++) {
		if (probs[i] > 0.0f) {
			last_nonzero = static_cast<int32_t>(i);
			cum += probs[i];
			if (u < cum)
				return static_cast<int32_t>(i);
		}
	}
	return last_nonzero;
}

inline int32_t sample_token(const float *logits,
			    uint32_t vocab_size,
			    const EngineOptions &opts,
			    std::mt19937_64 &rng,
			    std::vector<float> *out_probs = nullptr)
{
	if (!is_stochastic_temperature(opts.temperature)) {
		int32_t tok = argmax_token(logits, vocab_size);
		if (out_probs) {
			out_probs->assign(vocab_size, 0.0f);
			if (tok >= 0 && static_cast<uint32_t>(tok) < vocab_size)
				(*out_probs)[static_cast<size_t>(tok)] = 1.0f;
		}
		return tok;
	}

	std::vector<float> local_probs;
	std::vector<float> &p = out_probs ? *out_probs : local_probs;
	build_filtered_probs(logits, vocab_size, opts.temperature, opts.top_k, opts.top_p, p);
	return sample_from_probs(p, rng);
}

} /* namespace cinder */

#endif /* CINDER_ENGINE_SAMPLING_H */
