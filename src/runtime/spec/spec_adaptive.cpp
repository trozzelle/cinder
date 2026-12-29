/*
 * Cinder: engine/spec_adaptive.cpp
 *
 * Empirical hold-cost latency curve and hysteresis-stabilized adaptive
 * speculative draft depth controller.
 */

#include "runtime/spec/spec_adaptive.h"

#include <algorithm>
#include <cmath>

namespace cinder {
namespace {

inline double clamp_unit(double x)
{
	if (!std::isfinite(x) || x <= 0.0)
		return 0.0;
	if (x >= 1.0)
		return 1.0;
	return x;
}

inline void ewma_update(double &slot, double sample)
{
	if (!std::isfinite(sample) || sample <= 0.0)
		return;
	if (slot <= 0.0) {
		slot = sample;
		return;
	}
	/* Clamp isolated OS/thermal spikes to [0.25x, 4x] before smoothing. */
	const double clamped = std::max(slot * 0.25, std::min(slot * 4.0, sample));
	slot = 0.80 * slot + 0.20 * clamped;
}

} /* namespace */

void SpecHoldCostCurve::reset()
{
	for (uint32_t i = 0u; i <= kMaxWidth; i++) {
		verify_ms[i] = 0.0;
		draft_ms[i]  = 0.0;
	}
	calibrated = false;
}

void SpecHoldCostCurve::record_verify_ms(uint32_t m, double ms)
{
	if (m == 0u || m > kMaxWidth || !std::isfinite(ms) || ms <= 0.0)
		return;
	ewma_update(verify_ms[m], ms);
	calibrated = true;
}

void SpecHoldCostCurve::record_draft_ms(uint32_t k, double ms)
{
	if (k == 0u || k > kMaxWidth || !std::isfinite(ms) || ms < 0.0)
		return;
	if (ms == 0.0) {
		/* Explicitly zero-cost drafter (e.g., n-gram lookup). */
		if (draft_ms[k] <= 0.0)
			draft_ms[k] = 0.0;
		return;
	}
	ewma_update(draft_ms[k], ms);
}

double SpecHoldCostCurve::verify_cost_ms(uint32_t m) const
{
	if (m == 0u)
		m = 1u;
	if (m > kMaxWidth)
		m = kMaxWidth;

	if (verify_ms[m] > 0.0)
		return verify_ms[m];

	/* Find nearest measured widths below and above m. */
	uint32_t lo = 0u;
	for (uint32_t i = m; i >= 1u; i--) {
		if (verify_ms[i] > 0.0) {
			lo = i;
			break;
		}
	}
	uint32_t hi = 0u;
	for (uint32_t i = m + 1u; i <= kMaxWidth; i++) {
		if (verify_ms[i] > 0.0) {
			hi = i;
			break;
		}
	}

	if (lo == 0u && hi == 0u) {
		/* Uncalibrated bandwidth-bound fallback (normalized units where M=1 is 1.0). */
		return 1.0 + 0.06 * static_cast<double>(m - 1u);
	}
	if (lo != 0u && hi != 0u) {
		const double t = static_cast<double>(m - lo) / static_cast<double>(hi - lo);
		const double interp = verify_ms[lo] + t * (verify_ms[hi] - verify_ms[lo]);
		return std::max(verify_ms[lo], interp);
	}
	if (lo != 0u) {
		/* Extrapolate upward using the highest measured pair slope, or gentle 6%/row fallback. */
		double slope = 0.06 * ((verify_ms[1] > 0.0) ? verify_ms[1] : verify_ms[lo]);
		for (uint32_t prev = lo - 1u; prev >= 1u; prev--) {
			if (verify_ms[prev] > 0.0) {
				slope = std::max(0.0, (verify_ms[lo] - verify_ms[prev]) /
						      static_cast<double>(lo - prev));
				break;
			}
		}
		return verify_ms[lo] + slope * static_cast<double>(m - lo);
	}
	/* Only hi > m exists: gently scale down toward M=1 without going non-positive. */
	const double denom = 1.0 + 0.06 * static_cast<double>(hi - 1u);
	const double base1 = verify_ms[hi] / denom;
	return std::min(verify_ms[hi], base1 * (1.0 + 0.06 * static_cast<double>(m - 1u)));
}

double SpecHoldCostCurve::draft_cost_ms(uint32_t k) const
{
	if (k == 0u)
		return 0.0;
	if (k > kMaxWidth)
		k = kMaxWidth;
	if (draft_ms[k] > 0.0)
		return draft_ms[k];

	uint32_t lo = 0u;
	for (uint32_t i = k; i >= 1u; i--) {
		if (draft_ms[i] > 0.0) {
			lo = i;
			break;
		}
	}
	uint32_t hi = 0u;
	for (uint32_t i = k + 1u; i <= kMaxWidth; i++) {
		if (draft_ms[i] > 0.0) {
			hi = i;
			break;
		}
	}
	if (lo != 0u && hi != 0u) {
		const double t = static_cast<double>(k - lo) / static_cast<double>(hi - lo);
		return draft_ms[lo] + t * (draft_ms[hi] - draft_ms[lo]);
	}
	if (lo != 0u)
		return draft_cost_parallel ? draft_ms[lo]
					   : draft_ms[lo] * (static_cast<double>(k) / static_cast<double>(lo));
	if (hi != 0u)
		return draft_cost_parallel ? draft_ms[hi]
					   : draft_ms[hi] * (static_cast<double>(k) / static_cast<double>(hi));

	/* Unmeasured fallback proportional to single-row verify cost. */
	const double ratio = std::max(0.0, default_draft_ratio);
	return ratio * verify_cost_ms(1u);
}

double SpecHoldCostCurve::expected_emitted_tokens(uint32_t k, double alpha)
{
	if (k == 0u)
		return 1.0;
	const double a = clamp_unit(alpha);
	if (a <= 1e-12)
		return 1.0;
	if (1.0 - a <= 1e-9)
		return static_cast<double>(k + 1u);
	return (1.0 - std::pow(a, static_cast<double>(k + 1u))) / (1.0 - a);
}

double SpecHoldCostCurve::expected_tok_per_ms(uint32_t k, double alpha) const
{
	const uint32_t verify_rows = std::min<uint32_t>(k + 1u, kMaxWidth);
	const double   v_ms        = verify_cost_ms(verify_rows);
	const double   d_ms        = (k == 0u) ? 0.0 : draft_cost_ms(k);
	const double   total_ms    = v_ms + d_ms;
	if (!std::isfinite(total_ms) || total_ms <= 0.0)
		return 0.0;
	return expected_emitted_tokens(k, alpha) / total_ms;
}

uint32_t SpecHoldCostCurve::optimal_draft_k(double alpha, uint32_t max_k, uint32_t min_k) const
{
	const uint32_t capped_max = std::min<uint32_t>(max_k, kMaxWidth - 1u);
	const uint32_t lo         = std::min<uint32_t>(min_k, capped_max);
	uint32_t       best_k     = lo;
	double         best_tps   = expected_tok_per_ms(lo, alpha);
	for (uint32_t k = lo + 1u; k <= capped_max; k++) {
		const double tps = expected_tok_per_ms(k, alpha);
		if (tps > best_tps + 1e-12) {
			best_tps = tps;
			best_k   = k;
		}
	}
	return best_k;
}

AdaptiveDraftController::AdaptiveDraftController(const AdaptiveDraftConfig &cfg)
{
	configure(cfg);
}

void AdaptiveDraftController::configure(const AdaptiveDraftConfig &cfg)
{
	cfg_ = cfg;
	if (cfg_.max_k > SpecHoldCostCurve::kMaxWidth - 1u)
		cfg_.max_k = SpecHoldCostCurve::kMaxWidth - 1u;
	if (cfg_.min_k > cfg_.max_k)
		cfg_.min_k = cfg_.max_k;
	if (!std::isfinite(cfg_.ema_beta) || cfg_.ema_beta <= 0.0 || cfg_.ema_beta > 1.0)
		cfg_.ema_beta = 0.25;
	if (cfg_.hysteresis_rounds == 0u)
		cfg_.hysteresis_rounds = 1u;
	if (!std::isfinite(cfg_.min_gain_ratio) || cfg_.min_gain_ratio < 1.0)
		cfg_.min_gain_ratio = 1.0;
	initial_k_ = std::max(cfg_.min_k, std::min(cfg_.max_k, initial_k_));
	current_k_ = std::max(cfg_.min_k, std::min(cfg_.max_k, current_k_));
}

void AdaptiveDraftController::reset(uint32_t initial_k)
{
	initial_k_         = std::max(cfg_.min_k, std::min(cfg_.max_k, initial_k));
	current_k_         = initial_k_;
	ema_alpha_         = 0.60;
	pending_dir_       = 0;
	pending_streak_    = 0u;
	plain_since_probe_ = 0u;
}

void AdaptiveDraftController::set_cost_curve(const SpecHoldCostCurve &curve)
{
	curve_ = curve;
}

uint32_t AdaptiveDraftController::current_k(uint32_t active_slots,
					    uint32_t max_spec_concurrency) const
{
	if (max_spec_concurrency > 0u && active_slots >= max_spec_concurrency)
		return 0u;
	if (!cfg_.enabled)
		return initial_k_;
	if (current_k_ == 0u && cfg_.max_k > 0u && cfg_.probe_interval > 0u &&
	    plain_since_probe_ >= cfg_.probe_interval) {
		return std::min<uint32_t>(cfg_.max_k, 2u);
	}
	return current_k_;
}

void AdaptiveDraftController::observe_round(uint32_t drafted_k,
					    uint32_t accepted,
					    double draft_wall_ms,
					    double verify_wall_ms)
{
	if (verify_wall_ms > 0.0)
		curve_.record_verify_ms(drafted_k + 1u, verify_wall_ms);
	if (drafted_k > 0u && draft_wall_ms >= 0.0)
		curve_.record_draft_ms(drafted_k, draft_wall_ms);

	if (drafted_k == 0u) {
		if (current_k_ == 0u)
			plain_since_probe_++;
		return;
	}

	const uint32_t acc = std::min(accepted, drafted_k);
	const double   obs = static_cast<double>(acc) / static_cast<double>(drafted_k);
	ema_alpha_ = (1.0 - cfg_.ema_beta) * ema_alpha_ + cfg_.ema_beta * obs;

	if (!cfg_.enabled) {
		plain_since_probe_ = 0u;
		return;
	}

	const uint32_t opt_k = curve_.optimal_draft_k(ema_alpha_, cfg_.max_k, cfg_.min_k);
	uint32_t       want_k = opt_k;
	if (want_k > current_k_) {
		const double cur_tps  = curve_.expected_tok_per_ms(current_k_, ema_alpha_);
		const double want_tps = curve_.expected_tok_per_ms(want_k, ema_alpha_);
		if (cur_tps > 0.0 && want_tps < cur_tps * cfg_.min_gain_ratio)
			want_k = current_k_;
	}

	if (want_k == current_k_) {
		pending_dir_       = 0;
		pending_streak_    = 0u;
		plain_since_probe_ = 0u;
		return;
	}

	const int dir = (want_k > current_k_) ? 1 : -1;
	if (dir == pending_dir_) {
		pending_streak_++;
	} else {
		pending_dir_    = dir;
		pending_streak_ = 1u;
	}

	if (pending_streak_ >= cfg_.hysteresis_rounds) {
		current_k_         = want_k;
		pending_dir_       = 0;
		pending_streak_    = 0u;
		plain_since_probe_ = 0u;
	} else if (current_k_ == 0u && want_k > 0u && acc > 0u) {
		/* Keep probing consecutively while hysteresis confirms recovery out of K=0. */
		plain_since_probe_ = cfg_.probe_interval;
	} else {
		plain_since_probe_ = 0u;
	}
}

} /* namespace cinder */
