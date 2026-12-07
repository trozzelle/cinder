/*
 * Cinder Stage 2b: engine/sampling.h
 *
 * Shared hardened token sampling (double-precision softmax subtraction,
 * std::isfinite guards against NaN/Inf/subnormal temperatures) used by
 * DualGpuEngine's unified execution loop (engine/scheduler_exec.cpp), plus the
 * OpenAI sampling-parity helpers (frequency/presence penalties, logit_bias and
 * per-token log-probabilities, implemented in engine/sampling.cpp). None of it
 * touches a GPU.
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
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder {

/*
 * Hard request caps; a request beyond any of them is rejected with HTTP 400:
 * |frequency_penalty|, |presence_penalty| <= 2, logit_bias <= 256 entries with |bias| <= 100,
 * top_logprobs <= 20.
 */
inline constexpr float    kMaxSamplingPenalty  = 2.0f;
inline constexpr float    kMaxLogitBias        = 100.0f;
inline constexpr size_t   kMaxLogitBiasEntries = 256u;
inline constexpr uint32_t kMaxTopLogprobs      = 20u;

struct SamplingPenalties {
	float frequency_penalty = 0.0f;
	float presence_penalty  = 0.0f;
	std::vector<std::pair<int32_t, float>> logit_bias;

	bool empty() const
	{
		return frequency_penalty == 0.0f && presence_penalty == 0.0f && logit_bias.empty();
	}
};

/*
 * Returns 0 when the penalties are within the request caps (finite values, ids in [0, vocab_size)),
 * otherwise -EINVAL with a message naming the offending field in *err.
 */
int validate_sampling_penalties(const SamplingPenalties &p, uint32_t vocab_size, std::string *err);

/*
 * Returns 0 when top_logprobs <= 20 and, if non-zero, include_logprobs is set; otherwise -EINVAL with a
 * message naming top_logprobs in *err.
 */
int validate_logprobs_request(bool include_logprobs, uint32_t top_logprobs, std::string *err);

/*
 * In place on the host logits row, strictly BEFORE TokenConstraint::mask_logits() so a grammar-forbidden
 * token stays -inf: subtracts frequency_penalty * count + presence_penalty from every token of gen_counts
 * (the tokens generated so far; the prompt does not count), then adds every logit_bias entry. Ids outside
 * [0, vocab_size) are ignored and a -inf logit stays -inf.
 */
void apply_sampling_penalties_and_bias(float *logits,
				       uint32_t vocab_size,
				       const SamplingPenalties &p,
				       const std::unordered_map<int32_t, uint32_t> &gen_counts);

/*
 * Exact log-softmax (max-subtracted, accumulated in double) of chosen_id and of the top_k most likely
 * tokens over the finite entries of logits; -inf and NaN entries (grammar-masked tokens) take no part.
 * top is sorted by descending logprob, lower token id first on ties, and holds fewer than top_k entries
 * when fewer finite logits exist. Compute it only when a request asked for logprobs.
 */
TokenLogprob compute_token_logprob(const float *logits,
				   uint32_t vocab_size,
				   int32_t chosen_id,
				   uint32_t top_k);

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
	if (!logits || vocab_size == 0u)
		return;

	if (!is_stochastic_temperature(temperature)) {
		probs[static_cast<size_t>(argmax_token(logits, vocab_size))] = 1.0f;
		return;
	}

	float max_raw = -std::numeric_limits<float>::infinity();
	bool has_finite = false;
	uint32_t pos_inf_count = 0u;
	for (uint32_t i = 0; i < vocab_size; i++) {
		const float v = logits[i];
		if (std::isinf(v) && v > 0.0f) {
			pos_inf_count++;
			continue;
		}
		if (!std::isfinite(v))
			continue;
		if (!has_finite || v > max_raw) {
			max_raw = v;
			has_finite = true;
		}
	}
	if (pos_inf_count == 0u && !has_finite) {
		probs[static_cast<size_t>(argmax_token(logits, vocab_size))] = 1.0f;
		return;
	}

	const double temp_d = static_cast<double>(temperature);
	const double max_d  = static_cast<double>(max_raw);

	std::vector<std::pair<float, uint32_t>> cand;
	cand.reserve(vocab_size);
	double sum = 0.0;
	if (pos_inf_count > 0u) {
		/* Softmax limit lim_{x -> +inf} concentrates uniform mass on +Inf entries
		 * (matching argmax_token instead of inverting to finite logits). */
		for (uint32_t i = 0; i < vocab_size; i++) {
			const float v = logits[i];
			const float p = (std::isinf(v) && v > 0.0f) ? 1.0f : 0.0f;
			cand.emplace_back(p, i);
			sum += static_cast<double>(p);
		}
	} else {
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

inline int32_t sample_from_probs_u(const std::vector<float> &probs, float u)
{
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

inline int32_t sample_from_probs(const std::vector<float> &probs, std::mt19937_64 &rng)
{
	std::uniform_real_distribution<float> dist(0.0f, 1.0f);
	return sample_from_probs_u(probs, dist(rng));
}

inline int32_t sample_token_u(const float *logits,
			      uint32_t vocab_size,
			      const EngineOptions &opts,
			      float u,
			      std::vector<float> *out_probs = nullptr)
{
	if (!logits || vocab_size == 0u) {
		if (out_probs)
			out_probs->assign(vocab_size, 0.0f);
		return 0;
	}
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
	return sample_from_probs_u(p, u);
}

inline int32_t sample_token(const float *logits,
			    uint32_t vocab_size,
			    const EngineOptions &opts,
			    std::mt19937_64 &rng,
			    std::vector<float> *out_probs = nullptr)
{
	if (!is_stochastic_temperature(opts.temperature))
		return sample_token_u(logits, vocab_size, opts, 0.0f, out_probs);
	std::uniform_real_distribution<float> dist(0.0f, 1.0f);
	return sample_token_u(logits, vocab_size, opts, dist(rng), out_probs);
}

/*
 * CPU reference oracle mirroring the exact 2-stage on-device GPU sampler contract:
 *   - Greedy (temperature <= 0 or non-finite): exact argmax_token() (NaN skipped, lowest ID wins ties).
 *   - Stochastic (temperature >= kGpuSampleMinTemp, 1 <= top_k <= kGpuSampleMaxTopK):
 *     computes global max and exp-sum over finite logits, keeps top-K highest logits (lowest ID on ties),
 *     applies top_p cutoff against pre-top-k softmax mass, renormalizes over surviving candidates, sorts
 *     by ascending token ID, and samples via uniform `spec.u`.
 */
inline int32_t gpu_sample_reference(const float *logits,
				    uint32_t vocab_size,
				    const GpuSampleSpec &spec)
{
	if (!logits || vocab_size == 0u)
		return 0;
	if (gpu_sample_spec_is_greedy(spec))
		return argmax_token(logits, vocab_size);

	const uint32_t k_cap = std::min(vocab_size, std::max<uint32_t>(1u, std::min(spec.top_k, kGpuSampleMaxTopK)));
	float max_val = -std::numeric_limits<float>::infinity();
	bool has_finite = false;
	uint32_t pos_inf_count = 0u;
	for (uint32_t i = 0u; i < vocab_size; i++) {
		const float v = logits[i];
		if (std::isinf(v) && v > 0.0f) {
			pos_inf_count++;
			continue;
		}
		if (!std::isfinite(v))
			continue;
		if (!has_finite || v > max_val) {
			max_val = v;
			has_finite = true;
		}
	}
	if (pos_inf_count == 0u && !has_finite)
		return argmax_token(logits, vocab_size);

	std::vector<std::pair<float, uint32_t>> top;
	top.reserve(k_cap + 1u);
	double sum_exp = 0.0;
	const double inv_t = 1.0 / static_cast<double>(spec.temperature);
	const double max_d = static_cast<double>(max_val);

	auto better = [](const std::pair<float, uint32_t> &a, const std::pair<float, uint32_t> &b) {
		if (a.first != b.first)
			return a.first > b.first;
		return a.second < b.second;
	};

	for (uint32_t i = 0u; i < vocab_size; i++) {
		const float v = logits[i];
		float weight = 0.0f;
		if (pos_inf_count > 0u) {
			weight = (std::isinf(v) && v > 0.0f) ? 1.0f : 0.0f;
		} else if (std::isfinite(v)) {
			const double e = std::exp((static_cast<double>(v) - max_d) * inv_t);
			if (std::isfinite(e) && e > 0.0)
				weight = static_cast<float>(e);
		}
		sum_exp += static_cast<double>(weight);

		if (weight > 0.0f || top.size() < k_cap) {
			const std::pair<float, uint32_t> entry{weight, i};
			if (top.size() < k_cap) {
				top.push_back(entry);
				size_t pos = top.size() - 1u;
				while (pos > 0u && better(top[pos], top[pos - 1u])) {
					std::swap(top[pos], top[pos - 1u]);
					pos--;
				}
			} else if (better(entry, top.back())) {
				top.back() = entry;
				size_t pos = top.size() - 1u;
				while (pos > 0u && better(top[pos], top[pos - 1u])) {
					std::swap(top[pos], top[pos - 1u]);
					pos--;
				}
			}
		}
	}

	if (!(sum_exp > 0.0) || !std::isfinite(sum_exp) || top.empty())
		return argmax_token(logits, vocab_size);

	const float inv_sum = static_cast<float>(1.0 / sum_exp);
	for (auto &c : top)
		c.first *= inv_sum;

	size_t keep = top.size();
	if (std::isfinite(spec.top_p) && spec.top_p > 0.0f && spec.top_p < 1.0f && keep > 1u) {
		float cum = 0.0f;
		size_t new_keep = 0u;
		for (size_t i = 0u; i < keep; i++) {
			cum += top[i].first;
			new_keep = i + 1u;
			if (cum >= spec.top_p)
				break;
		}
		keep = std::max<size_t>(1u, new_keep);
	}
	top.resize(keep);

	double norm_sum = 0.0;
	for (const auto &c : top)
		norm_sum += static_cast<double>(c.first);
	if (!(norm_sum > 0.0) || !std::isfinite(norm_sum))
		return static_cast<int32_t>(top[0].second);

	std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) { return a.second < b.second; });
	const float inv_norm = static_cast<float>(1.0 / norm_sum);
	float cum = 0.0f;
	int32_t last_nonzero = static_cast<int32_t>(top[0].second);
	for (const auto &c : top) {
		const float p = c.first * inv_norm;
		if (p > 0.0f) {
			last_nonzero = static_cast<int32_t>(c.second);
			cum += p;
			if (spec.u < cum)
				return static_cast<int32_t>(c.second);
		}
	}
	return last_nonzero;
}

/*
 * Exact greedy or Leviathan et al. (2023) speculative rejection sampling over
 * K draft tokens in verify_tokens[1..K] given target logits [K + 1, vocab_size].
 */
inline void verify_speculative_drafts(const float *verify_logits,
				      uint32_t vocab_size,
				      const int32_t *verify_tokens,
				      uint32_t K,
				      const EngineOptions &eff_opts,
				      bool stochastic,
				      const std::vector<std::vector<float>> &draft_probs,
				      std::mt19937_64 &rng,
				      std::vector<float> &target_p,
				      std::vector<float> &residual_p,
				      uint32_t &out_n_accepted,
				      int32_t &out_bonus_tok)
{
	out_n_accepted = 0u;
	out_bonus_tok  = 0;
	if (!verify_logits || !verify_tokens || vocab_size == 0u)
		return;

	bool all_accepted = true;
	for (uint32_t i = 0u; i < K; i++) {
		const float *t_logits = verify_logits + static_cast<size_t>(i) * vocab_size;
		const int32_t d_tok   = verify_tokens[i + 1u];
		if (!stochastic) {
			const int32_t t_tok = argmax_token(t_logits, vocab_size);
			if (t_tok == d_tok) {
				out_n_accepted++;
			} else {
				out_bonus_tok = t_tok;
				all_accepted  = false;
				break;
			}
		} else {
			build_filtered_probs(t_logits, vocab_size, eff_opts.temperature,
					     eff_opts.top_k, eff_opts.top_p, target_p);
			const bool d_ok = (d_tok >= 0 && static_cast<uint32_t>(d_tok) < vocab_size);
			const float px = d_ok ? target_p[static_cast<size_t>(d_tok)] : 0.0f;
			const float qx = (d_ok && i < draft_probs.size() &&
					  static_cast<size_t>(d_tok) < draft_probs[i].size())
						 ? draft_probs[i][static_cast<size_t>(d_tok)]
						 : 0.0f;
			const float accept_prob = (qx > 0.0f) ? std::min(1.0f, px / qx)
							      : (px > 0.0f ? 1.0f : 0.0f);
			std::uniform_real_distribution<float> dist(0.0f, 1.0f);
			if (dist(rng) < accept_prob) {
				out_n_accepted++;
			} else {
				residual_p.resize(vocab_size);
				double rsum = 0.0;
				for (uint32_t v = 0u; v < vocab_size; v++) {
					const float qv = (i < draft_probs.size() && v < draft_probs[i].size())
								 ? draft_probs[i][v]
								 : 0.0f;
					const float diff  = target_p[v] - qv;
					const float pos_d = diff > 0.0f ? diff : 0.0f;
					residual_p[v]     = pos_d;
					rsum += static_cast<double>(pos_d);
				}
				if (rsum > 0.0) {
					const float inv = static_cast<float>(1.0 / rsum);
					for (uint32_t v = 0u; v < vocab_size; v++)
						residual_p[v] *= inv;
					out_bonus_tok = sample_from_probs(residual_p, rng);
				} else {
					out_bonus_tok = sample_from_probs(target_p, rng);
				}
				all_accepted = false;
				break;
			}
		}
	}

	if (all_accepted) {
		const float *last_t_logits = verify_logits + static_cast<size_t>(K) * vocab_size;
		out_bonus_tok = sample_token(last_t_logits, vocab_size, eff_opts, rng);
	}
}

} /* namespace cinder */

#endif /* CINDER_ENGINE_SAMPLING_H */
