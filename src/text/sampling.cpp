/*
 * Cinder Stage 2b / Tier 1E: engine/sampling.cpp
 *
 * OpenAI & llama.cpp sampling parity: repeat_penalty, frequency/presence penalties,
 * DRY, logit_bias, filter validation, and per-token log-probabilities.
 * Pure host math over a logits row; nothing here knows about a backend or a GPU.
 */
#include "text/sampling.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace cinder {

namespace {

void set_msg(std::string *err, std::string msg)
{
	if (err)
		*err = std::move(msg);
}

constexpr uint32_t kMaxDryMatchLen = 256u;

} /* namespace */

int validate_sampling_penalties(const SamplingPenalties &p, uint32_t vocab_size, std::string *err)
{
	if (!std::isfinite(p.frequency_penalty) || std::fabs(p.frequency_penalty) > kMaxSamplingPenalty) {
		set_msg(err, "'frequency_penalty' must be a number between -2 and 2");
		return -EINVAL;
	}
	if (!std::isfinite(p.presence_penalty) || std::fabs(p.presence_penalty) > kMaxSamplingPenalty) {
		set_msg(err, "'presence_penalty' must be a number between -2 and 2");
		return -EINVAL;
	}
	if (!std::isfinite(p.repeat_penalty) || p.repeat_penalty <= 0.0f ||
	    p.repeat_penalty > kMaxRepeatPenalty) {
		set_msg(err, "'repeat_penalty' must be a number in (0, 10]");
		return -EINVAL;
	}
	if (p.repeat_last_n < -1 || p.repeat_last_n > kMaxRepeatWindow) {
		set_msg(err, "'repeat_last_n' must be -1 or an integer between 0 and " +
		                     std::to_string(kMaxRepeatWindow));
		return -EINVAL;
	}
	if (!std::isfinite(p.dry_multiplier) || p.dry_multiplier < 0.0f ||
	    p.dry_multiplier > kMaxDryMultiplier) {
		set_msg(err, "'dry_multiplier' must be a number between 0 and 10");
		return -EINVAL;
	}
	if (!std::isfinite(p.dry_base) || p.dry_base < 1.0f || p.dry_base > kMaxDryBase) {
		set_msg(err, "'dry_base' must be a number between 1 and 10");
		return -EINVAL;
	}
	if (p.dry_allowed_length < 1u || p.dry_allowed_length > kMaxDryAllowedLength) {
		set_msg(err, "'dry_allowed_length' must be an integer between 1 and " +
		                     std::to_string(kMaxDryAllowedLength));
		return -EINVAL;
	}
	if (p.dry_penalty_last_n < -1 || p.dry_penalty_last_n > kMaxRepeatWindow) {
		set_msg(err, "'dry_penalty_last_n' must be -1 or an integer between 0 and " +
		                     std::to_string(kMaxRepeatWindow));
		return -EINVAL;
	}
	if (p.dry_sequence_breakers.size() > kMaxDryBreakers) {
		set_msg(err, "'dry_sequence_breakers' accepts at most " +
		                     std::to_string(kMaxDryBreakers) + " entries");
		return -EINVAL;
	}
	for (const std::string &b : p.dry_sequence_breakers) {
		if (b.empty() || b.size() > kMaxDryBreakerBytes) {
			set_msg(err, "'dry_sequence_breakers' entries must be non-empty strings of "
			             "at most " +
			                     std::to_string(kMaxDryBreakerBytes) + " bytes");
			return -EINVAL;
		}
	}
	if (p.logit_bias.size() > kMaxLogitBiasEntries) {
		set_msg(err, "'logit_bias' accepts at most " + std::to_string(kMaxLogitBiasEntries) + " entries (got " +
				     std::to_string(p.logit_bias.size()) + ")");
		return -EINVAL;
	}
	for (const auto &[id, bias] : p.logit_bias) {
		if (id < 0 || static_cast<uint32_t>(id) >= vocab_size) {
			set_msg(err, "'logit_bias' token id " + std::to_string(id) + " is outside the vocabulary [0, " +
					     std::to_string(vocab_size) + ")");
			return -EINVAL;
		}
		if (!std::isfinite(bias) || std::fabs(bias) > kMaxLogitBias) {
			set_msg(err, "'logit_bias' value for token " + std::to_string(id) +
			                     " must be a number between -100 and 100");
			return -EINVAL;
		}
	}
	return 0;
}

int validate_sampling_filters(const SamplingFilters &f, std::string *err)
{
	if (!std::isfinite(f.min_p) || f.min_p < 0.0f || f.min_p > 1.0f) {
		set_msg(err, "'min_p' must be a number in [0, 1]");
		return -EINVAL;
	}
	if (!std::isfinite(f.typical_p) || f.typical_p <= 0.0f || f.typical_p > 1.0f) {
		set_msg(err, "'typical_p' must be a number in (0, 1]");
		return -EINVAL;
	}
	if (!std::isfinite(f.xtc_probability) || f.xtc_probability < 0.0f ||
	    f.xtc_probability > 1.0f) {
		set_msg(err, "'xtc_probability' must be a number in [0, 1]");
		return -EINVAL;
	}
	if (!std::isfinite(f.xtc_threshold) || f.xtc_threshold < 0.0f ||
	    f.xtc_threshold > kMaxXtcThreshold) {
		set_msg(err, "'xtc_threshold' must be a number in [0, 0.5]");
		return -EINVAL;
	}
	return 0;
}

int validate_logprobs_request(bool include_logprobs, uint32_t top_logprobs, std::string *err)
{
	if (top_logprobs > kMaxTopLogprobs) {
		set_msg(err, "'top_logprobs' must be an integer between 0 and " + std::to_string(kMaxTopLogprobs));
		return -EINVAL;
	}
	if (top_logprobs > 0u && !include_logprobs) {
		set_msg(err, "'top_logprobs' requires 'logprobs' to be true");
		return -EINVAL;
	}
	return 0;
}

std::unordered_set<int32_t> build_dry_breaker_ids(const Tokenizer &tok,
                                                  const std::vector<std::string> &breakers)
{
	static const std::vector<std::string> kDefaultBreakers = {"\n", ":", "\"", "*"};
	const std::vector<std::string> &active = breakers.empty() ? kDefaultBreakers : breakers;
	std::unordered_set<int32_t> out;
	const uint32_t vocab = tok.vocab_size();
	for (uint32_t id = 0u; id < vocab; id++) {
		const std::string piece = tok.decode_token(static_cast<int32_t>(id));
		if (piece.empty())
			continue;
		for (const std::string &b : active) {
			if (!b.empty() && piece.find(b) != std::string::npos) {
				out.insert(static_cast<int32_t>(id));
				break;
			}
		}
	}
	return out;
}

void apply_sampling_penalties_and_bias(float *logits, uint32_t vocab_size,
                                       const SamplingPenalties &p,
                                       const std::unordered_map<int32_t, uint32_t> &gen_counts,
                                       const std::vector<int32_t> *recent_tokens)
{
	if (!logits || vocab_size == 0u)
		return;

	/* 1. Repeat penalty (Keskar et al. / llama.cpp sign-aware scaling) */
	if (p.has_repeat() && recent_tokens && !recent_tokens->empty()) {
		const size_t total = recent_tokens->size();
		size_t win = std::min<size_t>(total, static_cast<size_t>(kMaxRepeatWindow));
		if (p.repeat_last_n >= 0)
			win = std::min<size_t>(total, static_cast<size_t>(p.repeat_last_n));
		const size_t start = total - win;
		std::unordered_set<int32_t> seen;
		seen.reserve(win);
		for (size_t i = start; i < total; i++) {
			const int32_t id = (*recent_tokens)[i];
			if (id < 0 || static_cast<uint32_t>(id) >= vocab_size)
				continue;
			if (!seen.insert(id).second)
				continue;
			if (!std::isfinite(logits[id]))
				continue;
			if (logits[id] <= 0.0f)
				logits[id] *= p.repeat_penalty;
			else
				logits[id] /= p.repeat_penalty;
		}
	}

	/* 2. Frequency & presence penalties (generated tokens only) */
	if (p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f) {
		for (const auto &[id, count] : gen_counts) {
			if (count == 0u || id < 0 || static_cast<uint32_t>(id) >= vocab_size)
				continue;
			if (!std::isfinite(logits[id]))
				continue;
			logits[id] -= p.frequency_penalty * static_cast<float>(count) + p.presence_penalty;
		}
	}

	/* 3. DRY (Don't Repeat Yourself) suffix-match penalty */
	if (p.has_dry() && recent_tokens &&
	    recent_tokens->size() >= static_cast<size_t>(p.dry_allowed_length)) {
		const size_t total = recent_tokens->size();
		size_t win = std::min<size_t>(total, static_cast<size_t>(kMaxRepeatWindow));
		if (p.dry_penalty_last_n >= 0)
			win = std::min<size_t>(total, static_cast<size_t>(p.dry_penalty_last_n));
		if (win >= static_cast<size_t>(p.dry_allowed_length)) {
			const size_t scan_start = total - win;
			const int32_t last_tok = (*recent_tokens)[total - 1u];
			if (p.dry_breaker_ids.find(last_tok) == p.dry_breaker_ids.end()) {
				std::unordered_map<int32_t, uint32_t> max_match_for_next;
				for (size_t i = scan_start; i + 1u < total; i++) {
					if ((*recent_tokens)[i] != last_tok)
						continue;
					const int32_t next_tok = (*recent_tokens)[i + 1u];
					if (next_tok < 0 ||
					    static_cast<uint32_t>(next_tok) >= vocab_size)
						continue;
					if (p.dry_breaker_ids.find(next_tok) !=
					    p.dry_breaker_ids.end())
						continue;
					uint32_t match_len = 1u;
					while (match_len < kMaxDryMatchLen &&
					       i >= scan_start + match_len &&
					       total - 1u >= scan_start + match_len) {
						const int32_t prev_cand =
							(*recent_tokens)[i - match_len];
						const int32_t prev_tail =
							(*recent_tokens)[total - 1u - match_len];
						if (prev_cand != prev_tail)
							break;
						if (p.dry_breaker_ids.find(prev_cand) !=
						    p.dry_breaker_ids.end())
							break;
						match_len++;
					}
					if (match_len >= p.dry_allowed_length) {
						uint32_t &best = max_match_for_next[next_tok];
						if (match_len > best)
							best = match_len;
					}
				}
				for (const auto &[next_tok, match_len] : max_match_for_next) {
					if (!std::isfinite(logits[next_tok]))
						continue;
					const double raw_exp = static_cast<double>(
						match_len - p.dry_allowed_length);
					double penalty = static_cast<double>(p.dry_multiplier);
					if (p.dry_base > 1.0f && raw_exp > 0.0) {
						const double max_exp =
							69.0 /
							std::log(static_cast<double>(p.dry_base));
						const double eff_exp = std::min(raw_exp, max_exp);
						penalty *= std::pow(static_cast<double>(p.dry_base),
						                    eff_exp);
					}
					/* Keep penalized logits finite so only TokenConstraint produces -inf. */
					constexpr double kMaxDryPenalty = 1e30;
					if (!std::isfinite(penalty) || penalty > kMaxDryPenalty)
						penalty = kMaxDryPenalty;
					const float next_val =
						logits[next_tok] - static_cast<float>(penalty);
					if (std::isfinite(next_val))
						logits[next_tok] = next_val;
					else
						logits[next_tok] =
							-static_cast<float>(kMaxDryPenalty);
				}
			}
		}
	}

	/* 4. Logit bias */
	for (const auto &[id, bias] : p.logit_bias) {
		if (id < 0 || static_cast<uint32_t>(id) >= vocab_size)
			continue;
		if (!std::isfinite(logits[id]))
			continue;
		logits[id] += bias;
	}
}

TokenLogprob compute_token_logprob(const float *logits,
				   uint32_t vocab_size,
				   int32_t chosen_id,
				   uint32_t top_k)
{
	TokenLogprob out;
	out.token_id = chosen_id;
	out.logprob  = -std::numeric_limits<float>::infinity();
	if (!logits || vocab_size == 0u)
		return out;

	/* log_softmax over the finite logits: max-subtracted, accumulated in double. */
	double max_logit = 0.0;
	bool   any       = false;
	for (uint32_t i = 0u; i < vocab_size; i++) {
		const float v = logits[i];
		if (std::isfinite(v) && (!any || static_cast<double>(v) > max_logit)) {
			max_logit = static_cast<double>(v);
			any       = true;
		}
	}
	if (!any)
		return out;
	double sum = 0.0;
	for (uint32_t i = 0u; i < vocab_size; i++) {
		if (std::isfinite(logits[i]))
			sum += std::exp(static_cast<double>(logits[i]) - max_logit);
	}
	const double log_norm = max_logit + std::log(sum);
	double h_nats = 0.0;
	for (uint32_t i = 0u; i < vocab_size; i++) {
		if (!std::isfinite(logits[i]))
			continue;
		const double lp_i = static_cast<double>(logits[i]) - log_norm;
		const double p_i  = std::exp(lp_i);
		if (p_i > 0.0)
			h_nats -= p_i * lp_i;
	}
	out.entropy = static_cast<float>(h_nats > 0.0 ? h_nats : 0.0);
	auto logprob_of = [log_norm](float v) { return static_cast<float>(static_cast<double>(v) - log_norm); };

	if (chosen_id >= 0 && static_cast<uint32_t>(chosen_id) < vocab_size &&
	    std::isfinite(logits[chosen_id]))
		out.logprob = logprob_of(logits[chosen_id]);

	if (top_k == 0u)
		return out;

	/*
	 * Bounded insertion into a list kept sorted by logit (descending): a candidate that does not beat the
	 * current k-th entry is dropped, which also keeps the lower token id on ties because ids ascend.
	 */
	std::vector<std::pair<float, int32_t>> best;
	best.reserve(std::min<size_t>(top_k, vocab_size));
	for (uint32_t i = 0u; i < vocab_size; i++) {
		const float v = logits[i];
		if (!std::isfinite(v))
			continue;
		if (best.size() == top_k && !(v > best.back().first))
			continue;
		auto pos = std::upper_bound(best.begin(), best.end(), v,
					    [](float value, const std::pair<float, int32_t> &e) { return value > e.first; });
		best.insert(pos, {v, static_cast<int32_t>(i)});
		if (best.size() > top_k)
			best.pop_back();
	}
	out.top.reserve(best.size());
	for (const auto &[v, id] : best)
		out.top.emplace_back(id, logprob_of(v));
	return out;
}

} /* namespace cinder */
