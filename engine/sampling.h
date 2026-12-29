/*
 * Cinder Stage 2b / Tier 1E: engine/sampling.h
 *
 * Shared hardened token sampling (double-precision softmax subtraction,
 * std::isfinite guards against NaN/Inf/subnormal temperatures) used by
 * DualGpuEngine's unified execution loop (engine/scheduler_exec.cpp), plus
 * OpenAI & llama.cpp sampling-parity helpers (frequency/presence penalties,
 * repeat_penalty, DRY, logit_bias, min_p, typical_p, XTC, and per-token
 * log-probabilities, implemented in engine/sampling.cpp). None of it touches
 * a GPU.
 */
#ifndef CINDER_ENGINE_SAMPLING_H
#define CINDER_ENGINE_SAMPLING_H

#include "engine_config.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cinder {

/*
 * Hard request caps; a request beyond any of them is rejected with HTTP 400:
 * |frequency_penalty|, |presence_penalty| <= 2, logit_bias <= 256 entries with |bias| <= 100,
 * top_logprobs <= 20, repeat_penalty in (0, 10], repeat/dry windows <= 4096,
 * dry_multiplier in [0, 10], dry_base in [1, 10], dry_allowed_length in [1, 1024],
 * dry_sequence_breakers <= 64 entries of <= 64 bytes each, xtc_threshold in [0, 0.5].
 */
inline constexpr float    kMaxSamplingPenalty  = 2.0f;
inline constexpr float    kMaxLogitBias        = 100.0f;
inline constexpr size_t   kMaxLogitBiasEntries = 256u;
inline constexpr uint32_t kMaxTopLogprobs      = 20u;
inline constexpr float kMaxRepeatPenalty = 10.0f;
inline constexpr int32_t kMaxRepeatWindow = 4096;
inline constexpr float kMaxDryMultiplier = 10.0f;
inline constexpr float kMaxDryBase = 10.0f;
inline constexpr uint32_t kMaxDryAllowedLength = 256u;
inline constexpr size_t kMaxDryBreakers = 64u;
inline constexpr size_t kMaxDryBreakerBytes = 64u;
inline constexpr float kMaxXtcThreshold = 0.5f;

struct SamplingPenalties {
	float frequency_penalty = 0.0f;
	float presence_penalty = 0.0f;
	float repeat_penalty = 1.0f;
	int32_t repeat_last_n = 64;
	float dry_multiplier = 0.0f;
	float dry_base = 1.75f;
	uint32_t dry_allowed_length = 2u;
	int32_t dry_penalty_last_n = -1;
	std::vector<std::string> dry_sequence_breakers;
	std::unordered_set<int32_t> dry_breaker_ids;
	std::vector<std::pair<int32_t, float>> logit_bias;

	bool has_repeat() const
	{
		return repeat_penalty != 1.0f && repeat_last_n != 0;
	}
	bool has_dry() const
	{
		return dry_multiplier > 0.0f && dry_penalty_last_n != 0;
	}
	bool needs_history() const
	{
		return has_repeat() || has_dry();
	}
	bool empty() const
	{
		return frequency_penalty == 0.0f && presence_penalty == 0.0f && !has_repeat() &&
		       !has_dry() && logit_bias.empty();
	}
};

struct SamplingFilters {
	float temperature = 0.0f;
	uint32_t top_k = 40u;
	float top_p = 0.95f;
	float min_p = 0.0f;
	float typical_p = 1.0f;
	float xtc_probability = 0.0f;
	float xtc_threshold = 0.1f;

	bool has_xtc() const
	{
		return std::isfinite(xtc_probability) && xtc_probability > 0.0f &&
		       std::isfinite(xtc_threshold) && xtc_threshold < kMaxXtcThreshold;
	}
};

inline SamplingFilters sampling_filters_from_options(const EngineOptions &opts)
{
	SamplingFilters f;
	f.temperature = opts.temperature;
	f.top_k = opts.top_k;
	f.top_p = opts.top_p;
	f.min_p = opts.min_p;
	f.typical_p = opts.typical_p;
	f.xtc_probability = opts.xtc_probability;
	f.xtc_threshold = opts.xtc_threshold;
	return f;
}

/*
 * Returns 0 when penalties are within the request caps, otherwise -EINVAL with a message naming the
 * offending field in *err.
 */
int validate_sampling_penalties(const SamplingPenalties &p, uint32_t vocab_size, std::string *err);

/*
 * Returns 0 when extended filter parameters (min_p, typical_p, xtc_probability, xtc_threshold)
 * are finite and within range, otherwise -EINVAL with a field-named message in *err.
 * (temperature and top_p keep their hardened greedy/no-op fallbacks in build_filtered_probs.)
 */
int validate_sampling_filters(const SamplingFilters &f, std::string *err);

/*
 * Returns 0 when top_logprobs <= 20 and, if non-zero, include_logprobs is set; otherwise -EINVAL with a
 * message naming top_logprobs in *err.
 */
int validate_logprobs_request(bool include_logprobs, uint32_t top_logprobs, std::string *err);

/*
 * Resolves DRY sequence-breaker strings (defaulting to {"\n", ":", "\"", "*"} when empty) into the set
 * of vocabulary token IDs whose decoded text equals or contains any breaker string.
 */
std::unordered_set<int32_t> build_dry_breaker_ids(const Tokenizer &tok,
                                                  const std::vector<std::string> &breakers);

/*
 * In place on the host logits row, strictly BEFORE TokenConstraint::mask_logits() so a grammar-forbidden
 * token stays -inf: applies repeat_penalty over recent_tokens, frequency/presence penalties over
 * gen_counts, DRY penalty over recent_tokens, then logit_bias. Ids outside [0, vocab_size) are ignored
 * and non-finite logits (-inf / NaN) stay untouched.
 */
void apply_sampling_penalties_and_bias(float *logits, uint32_t vocab_size,
                                       const SamplingPenalties &p,
                                       const std::unordered_map<int32_t, uint32_t> &gen_counts,
                                       const std::vector<int32_t> *recent_tokens = nullptr);

/*
 * Log-probability of one sampled token. It is the log-softmax of the very logits row the token was
 * sampled from: after frequency/presence penalties, logit_bias and the grammar mask, before temperature,
 * top-k and top-p, so grammar-forbidden tokens (-inf) are never counted. `logprob` is -inf only when the
 * sampled token's own logit is -inf. `top` lists the most likely tokens sorted by descending probability
 * (lower token id first on ties) and never contains a -inf entry.
 */
struct TokenLogprob {
	int32_t token_id = -1;
	float   logprob  = 0.0f;
	float   entropy  = 0.0f; /* Shannon entropy H = -sum(p * ln(p)) in nats over finite logits */
	std::vector<std::pair<int32_t, float>> top; /* sorted desc, size <= top_logprobs */
};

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

inline void build_filtered_probs(const float *logits, uint32_t vocab_size, const SamplingFilters &f,
                                 std::vector<float> &probs, std::mt19937_64 *rng = nullptr)
{
	probs.assign(vocab_size, 0.0f);
	if (!logits || vocab_size == 0u)
		return;

	if (!is_stochastic_temperature(f.temperature)) {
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
		probs[0] = 1.0f;
		return;
	}

	std::vector<std::pair<float, uint32_t>> cand;
	cand.reserve(vocab_size);
	double sum = 0.0;
	if (pos_inf_count > 0u) {
		for (uint32_t i = 0; i < vocab_size; i++) {
			float p = (std::isinf(logits[i]) && logits[i] > 0.0f) ? 1.0f : 0.0f;
			if (p > 0.0f) {
				cand.emplace_back(p, i);
				sum += 1.0;
			}
		}
	} else {
		const double temp_d = static_cast<double>(f.temperature);
		const double max_d = static_cast<double>(max_raw);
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

	auto desc_prob = [](const auto &a, const auto &b) {
		if (a.first != b.first)
			return a.first > b.first;
		return a.second < b.second;
	};

	size_t keep = cand.size();
	if (f.top_k > 0u && f.top_k < keep) {
		std::nth_element(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(f.top_k),
		                 cand.begin() + static_cast<ptrdiff_t>(keep), desc_prob);
		keep = f.top_k;
	}

	/* Locally typical sampling (Meister et al., 2022) */
	if (std::isfinite(f.typical_p) && f.typical_p > 0.0f && f.typical_p < 1.0f && keep > 1u) {
		double cur_sum = 0.0;
		for (size_t i = 0; i < keep; i++)
			cur_sum += static_cast<double>(cand[i].first);
		if (cur_sum > 0.0 && std::isfinite(cur_sum)) {
			const double inv_cur = 1.0 / cur_sum;
			double entropy = 0.0;
			for (size_t i = 0; i < keep; i++) {
				const double p = static_cast<double>(cand[i].first) * inv_cur;
				if (p > 0.0)
					entropy -= p * std::log(p);
			}
			std::vector<std::pair<double, size_t>> shifts;
			shifts.reserve(keep);
			for (size_t i = 0; i < keep; i++) {
				const double p = static_cast<double>(cand[i].first) * inv_cur;
				double dist = std::numeric_limits<double>::infinity();
				if (p > 0.0)
					dist = std::fabs(-std::log(p) - entropy);
				shifts.emplace_back(dist, i);
			}
			std::sort(shifts.begin(), shifts.end(), [&](const auto &a, const auto &b) {
				if (a.first != b.first)
					return a.first < b.first;
				return desc_prob(cand[a.second], cand[b.second]);
			});
			std::vector<std::pair<float, uint32_t>> reordered;
			reordered.reserve(keep);
			double cum = 0.0;
			for (size_t i = 0; i < keep; i++) {
				const auto &entry = cand[shifts[i].second];
				reordered.push_back(entry);
				cum += static_cast<double>(entry.first) * inv_cur;
				if (cum >= static_cast<double>(f.typical_p))
					break;
			}
			for (size_t i = 0; i < reordered.size(); i++)
				cand[i] = reordered[i];
			keep = std::max<size_t>(1u, reordered.size());
		}
	}

	/* Nucleus top_p */
	if (std::isfinite(f.top_p) && f.top_p > 0.0f && f.top_p < 1.0f && keep > 1u) {
		std::sort(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(keep), desc_prob);
		double cur_sum = 0.0;
		for (size_t i = 0; i < keep; i++)
			cur_sum += static_cast<double>(cand[i].first);
		const double target_mass =
			static_cast<double>(f.top_p) * (cur_sum > 0.0 ? cur_sum : 1.0);
		double cum = 0.0;
		size_t new_keep = 0u;
		for (size_t i = 0; i < keep; i++) {
			cum += static_cast<double>(cand[i].first);
			new_keep = i + 1u;
			if (cum >= target_mass)
				break;
		}
		keep = std::max<size_t>(1u, new_keep);
	}

	/* Min-P (Nguyen et al., 2024): keep p >= min_p * p_max, always retaining top-1 */
	if (std::isfinite(f.min_p) && f.min_p > 0.0f && keep > 1u) {
		std::sort(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(keep), desc_prob);
		const float threshold = cand[0].first * f.min_p;
		size_t new_keep = 1u;
		while (new_keep < keep && cand[new_keep].first >= threshold)
			new_keep++;
		keep = new_keep;
	}

	/* XTC (Exclude Top Choices): with probability xtc_probability, drop all positive-probability
	 * tokens >= xtc_threshold except the lowest-probability qualifying token when at least 2 qualify. */
	if (rng && f.has_xtc() && keep > 1u) {
		std::sort(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(keep), desc_prob);
		double cur_sum = 0.0;
		for (size_t i = 0; i < keep; i++)
			cur_sum += static_cast<double>(cand[i].first);
		if (cur_sum > 0.0 && std::isfinite(cur_sum)) {
			const double thresh_mass = static_cast<double>(f.xtc_threshold) * cur_sum;
			size_t n_above = 0u;
			while (n_above < keep && cand[n_above].first > 0.0f &&
			       static_cast<double>(cand[n_above].first) >= thresh_mass)
				n_above++;
			if (n_above >= 2u) {
				std::uniform_real_distribution<float> coin(0.0f, 1.0f);
				if (coin(*rng) < f.xtc_probability) {
					const size_t drop = n_above - 1u;
					for (size_t i = drop; i < keep; i++)
						cand[i - drop] = cand[i];
					keep -= drop;
				}
			}
		}
	}

	double norm_sum = 0.0;
	for (size_t i = 0; i < keep; i++)
		norm_sum += static_cast<double>(cand[i].first);

	if (!(norm_sum > 0.0) || !std::isfinite(norm_sum)) {
		probs[static_cast<size_t>(argmax_token(logits, vocab_size))] = 1.0f;
		return;
	}

	const float inv_norm = static_cast<float>(1.0 / norm_sum);
	for (size_t i = 0; i < keep; i++)
		probs[cand[i].second] = cand[i].first * inv_norm;
}

inline void build_filtered_probs(const float *logits, uint32_t vocab_size, float temperature,
                                 uint32_t top_k, float top_p, std::vector<float> &probs)
{
	SamplingFilters f;
	f.temperature = temperature;
	f.top_k = top_k;
	f.top_p = top_p;
	build_filtered_probs(logits, vocab_size, f, probs, nullptr);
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
	const SamplingFilters f = sampling_filters_from_options(opts);
	build_filtered_probs(logits, vocab_size, f, p, &rng);
	return sample_from_probs(p, rng);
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

	const SamplingFilters f = sampling_filters_from_options(eff_opts);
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
			build_filtered_probs(t_logits, vocab_size, f, target_p, nullptr);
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
