/*
 * Cinder: engine/audio_wsola.cpp
 *
 * Stateful pitch-preserving WSOLA time-scaler with periodic Hann windowing and
 * normalized cross-correlation against the previous natural continuation tail.
 */
#include "modalities/audio/audio_wsola.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder
{
namespace
{

inline float sanitize_sample(float v)
{
	return std::isfinite(v) ? v : 0.0f;
}

inline uint64_t abs_diff_u64(uint64_t a, uint64_t b)
{
	return (a >= b) ? (a - b) : (b - a);
}

} /* namespace */

void AudioWsola::reset(uint32_t sample_rate, float speed)
{
	sample_rate_ = (sample_rate == 0u) ? 24000u : sample_rate;
	speed_ = (std::isfinite(speed) && speed > 0.0f) ? speed : 1.0f;
	bypass_ = std::fabs(speed_ - 1.0f) < 1e-3f;

	uint32_t win = std::max<uint32_t>(64u, sample_rate_ / 50u);
	if ((win & 1u) != 0u)
		win += 1u;
	win_len_ = win;
	hs_ = win_len_ / 2u;

	const long long ha_ll =
		std::llround(static_cast<double>(hs_) * static_cast<double>(speed_));
	ha_ = static_cast<uint32_t>(std::max<long long>(1ll, ha_ll));
	search_radius_ = win_len_ / 2u;

	hann_.resize(win_len_);
	constexpr double kTwoPi = 6.28318530717958647692;
	for (uint32_t i = 0u; i < win_len_; ++i) {
		const double phase =
			kTwoPi * static_cast<double>(i) / static_cast<double>(win_len_);
		hann_[i] = static_cast<float>(0.5 * (1.0 - std::cos(phase)));
	}

	in_buf_.clear();
	ola_buf_.clear();
	prev_tail_.clear();
	buf_start_idx_ = 0u;
	nominal_pos_ = 0u;
	started_ = false;
}

void AudioWsola::run_step(uint64_t lo, uint64_t hi, uint64_t nominal_clamped,
                          std::vector<float> &out)
{
	double tmpl_e = 0.0;
	for (uint32_t i = 0u; i < hs_; ++i) {
		const double t = static_cast<double>(prev_tail_[i]);
		tmpl_e += t * t;
	}

	auto score_cand = [&](uint64_t cand) -> double {
		const size_t rel = static_cast<size_t>(cand - buf_start_idx_);
		double dot = 0.0;
		double cand_e = 0.0;
		for (uint32_t i = 0u; i < hs_; ++i) {
			const double x = static_cast<double>(in_buf_[rel + i]);
			dot += static_cast<double>(prev_tail_[i]) * x;
			cand_e += x * x;
		}
		if (cand_e <= 1e-12)
			return 0.0;
		return dot / std::sqrt(tmpl_e * cand_e);
	};

	uint64_t best_pos = nominal_clamped;
	if (tmpl_e > 1e-12 && hi > lo) {
		double best_score = score_cand(nominal_clamped);
		for (uint64_t cand = lo; cand <= hi; ++cand) {
			if (cand == nominal_clamped)
				continue;
			const double s = score_cand(cand);
			const uint64_t d_cand = abs_diff_u64(cand, nominal_clamped);
			const uint64_t d_best = abs_diff_u64(best_pos, nominal_clamped);
			if (s > best_score + 1e-6 ||
			    (std::fabs(s - best_score) <= 1e-6 && d_cand < d_best)) {
				best_score = s;
				best_pos = cand;
			}
		}
	}

	const size_t rel = static_cast<size_t>(best_pos - buf_start_idx_);
	for (uint32_t i = 0u; i < hs_; ++i)
		out.push_back(ola_buf_[i] + in_buf_[rel + i] * hann_[i]);

	for (uint32_t i = 0u; i < hs_; ++i) {
		const float s = in_buf_[rel + hs_ + i];
		prev_tail_[i] = s;
		ola_buf_[i] = s * hann_[hs_ + i];
	}
}

void AudioWsola::process(const float *in, size_t n_in, std::vector<float> &out)
{
	out.clear();
	if (!in || n_in == 0u)
		return;

	if (bypass_) {
		out.resize(n_in);
		for (size_t i = 0u; i < n_in; ++i)
			out[i] = sanitize_sample(in[i]);
		return;
	}

	const size_t prev_sz = in_buf_.size();
	in_buf_.resize(prev_sz + n_in);
	for (size_t i = 0u; i < n_in; ++i)
		in_buf_[prev_sz + i] = sanitize_sample(in[i]);

	const uint64_t total_end = buf_start_idx_ + static_cast<uint64_t>(in_buf_.size());

	if (!started_) {
		if (in_buf_.size() < static_cast<size_t>(win_len_))
			return;
		out.insert(out.end(), in_buf_.begin(), in_buf_.begin() + hs_);
		ola_buf_.resize(hs_);
		prev_tail_.resize(hs_);
		for (uint32_t i = 0u; i < hs_; ++i) {
			const float s = in_buf_[hs_ + i];
			prev_tail_[i] = s;
			ola_buf_[i] = s * hann_[hs_ + i];
		}
		nominal_pos_ = static_cast<uint64_t>(ha_);
		started_ = true;
	}

	while (true) {
		const uint64_t hi = nominal_pos_ + static_cast<uint64_t>(search_radius_);
		if (hi + static_cast<uint64_t>(win_len_) > total_end)
			break;
		uint64_t lo = 0ull;
		if (nominal_pos_ > static_cast<uint64_t>(search_radius_))
			lo = nominal_pos_ - static_cast<uint64_t>(search_radius_);
		run_step(lo, hi, nominal_pos_, out);
		nominal_pos_ += static_cast<uint64_t>(ha_);
	}

	uint64_t keep_from = 0ull;
	if (nominal_pos_ > static_cast<uint64_t>(search_radius_))
		keep_from = nominal_pos_ - static_cast<uint64_t>(search_radius_);
	if (keep_from > buf_start_idx_) {
		const size_t drop = static_cast<size_t>(
			std::min<uint64_t>(keep_from - buf_start_idx_, in_buf_.size()));
		if (drop > 0u) {
			in_buf_.erase(in_buf_.begin(),
			              in_buf_.begin() + static_cast<ptrdiff_t>(drop));
			buf_start_idx_ += static_cast<uint64_t>(drop);
		}
	}
}

void AudioWsola::flush(std::vector<float> &out)
{
	out.clear();
	if (bypass_)
		return;

	if (!started_) {
		if (!in_buf_.empty()) {
			const size_t n = in_buf_.size();
			const double est_n = static_cast<double>(n) / static_cast<double>(speed_);
			const size_t out_n =
				static_cast<size_t>(std::max<long long>(1ll, std::llround(est_n)));
			out.resize(out_n);
			for (size_t i = 0u; i < out_n; ++i) {
				double src_pos = 0.0;
				if (out_n > 1u && n > 1u) {
					src_pos = static_cast<double>(i) *
					          static_cast<double>(n - 1u) /
					          static_cast<double>(out_n - 1u);
				}
				const size_t idx =
					std::min<size_t>(n - 1u, static_cast<size_t>(src_pos));
				const size_t next = std::min<size_t>(n - 1u, idx + 1u);
				const float frac = static_cast<float>(src_pos - idx);
				out[i] = in_buf_[idx] * (1.0f - frac) + in_buf_[next] * frac;
			}
		}
		in_buf_.clear();
		ola_buf_.clear();
		prev_tail_.clear();
		buf_start_idx_ = 0u;
		nominal_pos_ = 0u;
		return;
	}

	const uint64_t total_end = buf_start_idx_ + static_cast<uint64_t>(in_buf_.size());
	while (nominal_pos_ + static_cast<uint64_t>(win_len_) <= total_end) {
		const uint64_t avail_max = total_end - static_cast<uint64_t>(win_len_);
		uint64_t raw_lo = 0ull;
		if (nominal_pos_ > static_cast<uint64_t>(search_radius_))
			raw_lo = nominal_pos_ - static_cast<uint64_t>(search_radius_);
		const uint64_t lo = std::min(avail_max, std::max(buf_start_idx_, raw_lo));
		const uint64_t hi =
			std::min(avail_max, nominal_pos_ + static_cast<uint64_t>(search_radius_));
		const uint64_t nom = std::clamp(nominal_pos_, lo, hi);
		run_step(lo, hi, nom, out);
		nominal_pos_ += static_cast<uint64_t>(ha_);
	}

	if (!ola_buf_.empty())
		out.insert(out.end(), ola_buf_.begin(), ola_buf_.end());

	in_buf_.clear();
	ola_buf_.clear();
	prev_tail_.clear();
	buf_start_idx_ = 0u;
	nominal_pos_ = 0u;
	started_ = false;
}

} /* namespace cinder */
