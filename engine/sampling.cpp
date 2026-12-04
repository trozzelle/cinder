/*
 * Cinder Stage 2b: engine/sampling.cpp
 *
 * OpenAI sampling parity: frequency/presence penalties, logit_bias and per-token log-probabilities.
 * Pure host math over a logits row; nothing here knows about a backend or a GPU.
 */
#include "sampling.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <limits>

namespace cinder {

namespace {

void set_msg(std::string *err, std::string msg)
{
	if (err)
		*err = std::move(msg);
}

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
			set_msg(err, "'logit_bias' value for token " + std::to_string(id) + " must be a number between -100 and 100");
			return -EINVAL;
		}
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

void apply_sampling_penalties_and_bias(float *logits,
				       uint32_t vocab_size,
				       const SamplingPenalties &p,
				       const std::unordered_map<int32_t, uint32_t> &gen_counts)
{
	if (!logits || vocab_size == 0u)
		return;
	if (p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f) {
		for (const auto &[id, count] : gen_counts) {
			if (count == 0u || id < 0 || static_cast<uint32_t>(id) >= vocab_size)
				continue;
			logits[id] -= p.frequency_penalty * static_cast<float>(count) + p.presence_penalty;
		}
	}
	for (const auto &[id, bias] : p.logit_bias) {
		if (id < 0 || static_cast<uint32_t>(id) >= vocab_size)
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
