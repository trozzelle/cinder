/*
 * Cinder: engine/spec_adaptive.h
 *
 * Empirical hold-cost latency curve (SpecHoldCostCurve) and hysteresis-stabilized
 * adaptive speculative draft depth controller (AdaptiveDraftController) with
 * concurrency auto-cutoff and periodic re-probing after plain-decode backoff.
 */
#ifndef CINDER_ENGINE_SPEC_ADAPTIVE_H
#define CINDER_ENGINE_SPEC_ADAPTIVE_H

#include <cstdint>

namespace cinder {

struct SpecHoldCostCurve {
	static constexpr uint32_t kMaxWidth = 16u;

	/*
	 * Empirical wall-time milliseconds for verifying `m` rows (m = 1..kMaxWidth)
	 * and drafting `k` tokens (k = 1..kMaxWidth). 0.0 = unmeasured.
	 */
	double verify_ms[kMaxWidth + 1u] = {};
	double draft_ms[kMaxWidth + 1u]  = {};
	double default_draft_ratio       = 0.12; /* fallback draft/verify(1) ratio before calibration */
	bool   draft_cost_parallel       = false; /* true for single-pass block drafters (constant draft_ms) */
	bool   calibrated                = false;

	void reset();

	/* Record an empirical measurement (direct init on first sample, outlier-clamped EWMA thereafter). */
	void record_verify_ms(uint32_t m, double ms);
	void record_draft_ms(uint32_t k, double ms);

	/* Monotone non-decreasing interpolated verify cost for m rows (m >= 1). */
	double verify_cost_ms(uint32_t m) const;

	/* Interpolated draft pass cost for k tokens (0 for k == 0). */
	double draft_cost_ms(uint32_t k) const;

	/* Expected emitted tokens per round E[tok | K, alpha] = sum_{i=0}^{K} alpha^i. */
	static double expected_emitted_tokens(uint32_t k, double alpha);

	/* Predicted throughput (tokens / ms) for drafting k tokens at acceptance rate alpha. */
	double expected_tok_per_ms(uint32_t k, double alpha) const;

	/* Argmax k in [min_k, max_k] maximizing expected_tok_per_ms (k = 0 means plain decode). */
	uint32_t optimal_draft_k(double alpha, uint32_t max_k, uint32_t min_k = 0u) const;
};

struct AdaptiveDraftConfig {
	bool     enabled           = false; /* --adaptive-draft / --no-adaptive-draft (auto-on for GPU when --draft-tokens unset) */
	uint32_t min_k             = 0u;    /* 0 allows dynamic backoff to plain decode */
	uint32_t max_k             = 16u;
	double   ema_beta          = 0.25;  /* EMA smoothing factor for acceptance probability */
	uint32_t hysteresis_rounds = 3u;    /* consecutive rounds favoring a new K before stepping */
	uint32_t probe_interval    = 16u;   /* plain rounds between low-cost re-probes when K == 0 */
	double   min_gain_ratio    = 1.03;  /* require >= 3% predicted gain to step K upward */
};

class AdaptiveDraftController {
public:
	explicit AdaptiveDraftController(const AdaptiveDraftConfig &cfg = {});

	void configure(const AdaptiveDraftConfig &cfg);
	void reset(uint32_t initial_k);
	void set_cost_curve(const SpecHoldCostCurve &curve);

	/*
	 * Choose draft depth K for the upcoming round.
	 * Returns 0 when active_slots >= max_spec_concurrency (concurrency auto-cutoff).
	 * When disabled, returns initial_k (clamped by cfg_.max_k).
	 */
	uint32_t current_k(uint32_t active_slots, uint32_t max_spec_concurrency) const;

	/*
	 * Record an observed round.
	 * - drafted_k == 0 records a plain decode step (advancing the re-probe counter and
	 *   updating verify_ms[1] when verify_wall_ms > 0).
	 * - drafted_k > 0 updates ema_alpha_, refines hold_costs, and steps current_k_
	 *   with hysteresis.
	 */
	void observe_round(uint32_t drafted_k,
			   uint32_t accepted,
			   double draft_wall_ms,
			   double verify_wall_ms);

	double                   ema_alpha() const { return ema_alpha_; }
	const SpecHoldCostCurve &curve() const { return curve_; }
	const AdaptiveDraftConfig &config() const { return cfg_; }

private:
	AdaptiveDraftConfig cfg_{};
	SpecHoldCostCurve   curve_{};
	uint32_t            initial_k_             = 4u;
	uint32_t            current_k_             = 4u;
	double              ema_alpha_             = 0.60;
	int                 pending_dir_           = 0; /* -1 down, 0 none, +1 up */
	uint32_t            pending_streak_        = 0u;
	uint32_t            plain_since_probe_     = 0u;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SPEC_ADAPTIVE_H */
