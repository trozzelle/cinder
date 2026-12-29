/*
 * Cinder: engine/spec_config.h
 *
 * Pure zero-GPU speculative decoding configuration structs shared by
 * EngineOptions, PromptCopyMatcher / HybridDraftArbiter, and AdaptiveDraftController.
 */
#ifndef CINDER_ENGINE_SPEC_CONFIG_H
#define CINDER_ENGINE_SPEC_CONFIG_H

#include <cstdint>

namespace cinder {

struct HybridDraftConfig {
	bool     enable_prompt_copy   = true;
	uint32_t min_match_tokens     = 8u;  /* rejects coincidental indentation */
	uint32_t copy_agree_tokens    = 1u;  /* --draft-hybrid-agree N */
	uint32_t max_verify_window    = 16u; /* 16-row verify window */
	uint32_t max_spec_concurrency = 4u;  /* auto-disable speculation at C >= 4 */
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

} /* namespace cinder */

#endif /* CINDER_ENGINE_SPEC_CONFIG_H */
