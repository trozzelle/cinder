/*
 * Cinder Stage 2b: engine/scheduler_exec.cpp
 *
 * Unified N = 1..kMaxBatchSlots execution engine for DualGpuEngine covering all
 * 7 ExecModes (SingleCpu, SingleMetal, SingleHip, LayerSplit, ExpertSplit,
 * Speculative [external & native MTP with Option 2 auto-switch], PrefillDecode),
 * chunked prefill interleaving, solo overlapped dual-GPU prefill pipelines,
 * paged KV CoW prefix sharing, host-RAM PrefixCache, and graceful preemption.
 */

#include "scheduler.h"
#include "scheduler_topology.h"
#include "hip_runtime.h"
#include "metal_runtime.h"
#include "prediction_cursor.h"
#include "prefix_cache.h"
#include "prefix_disk_store.h"
#include "reasoning_parser.h"
#include "sampling.h"
#include "scope_lens.h"
#include "quant_format.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder {
namespace {

using SteadyClock = std::chrono::steady_clock;

inline double elapsed_ms(SteadyClock::time_point t0, SteadyClock::time_point t1)
{
	return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool has_recurrent_layers(const ModelConfig &cfg)
{
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (layer_kind_is_recurrent(cfg.layer_kind(l)))
			return true;
	}
	return false;
}

/*
 * Per-slot sparse-indexer state kept outside KvBlockPool (DSA / QSA key rows and pooled blocks).
 * Skipping prefill via KV-block-only CoW pinning would leave these indexer rows empty on the new slot.
 */
bool has_per_slot_indexer_layers(const ModelConfig &cfg)
{
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::DsaMla)
			return true;
		if (cfg.qsa_compress_ratio(l) > 0u && cfg.indexer_head_dim > 0u)
			return true;
	}
	return false;
}

/*
 * Recurrent state a prefix snapshot or speculative rollback has to carry: DeltaNet / KDA / PLE state,
 * or the short-convolution history of every Inkling 2 visit. Such a snapshot only restores at the exact
 * token boundary it was captured at.
 */
bool has_recurrent_state(const ModelConfig &cfg)
{
	return has_recurrent_layers(cfg) || cfg.has_ple() || cfg.is_inkling2();
}

inline bool is_req_cancelled(const GenerateRequest &req)
{
	return req.cancel_flag != nullptr && req.cancel_flag->load(std::memory_order_relaxed);
}

inline EngineOptions effective_opts_for(const EngineOptions &base, const GenerateRequest &req)
{
	EngineOptions eff = base;
	if (req.temperature >= 0.0f)
		eff.temperature = req.temperature;
	if (req.top_p > 0.0f)
		eff.top_p = req.top_p;
	if (req.top_k >= 0)
		eff.top_k = static_cast<uint32_t>(req.top_k);
	if (req.has_seed)
		eff.seed = req.seed;
	if (req.min_p >= 0.0f)
		eff.min_p = req.min_p;
	if (req.typical_p > 0.0f)
		eff.typical_p = req.typical_p;
	if (req.repeat_penalty > 0.0f)
		eff.repeat_penalty = req.repeat_penalty;
	if (req.repeat_last_n >= -1)
		eff.repeat_last_n = req.repeat_last_n;
	if (req.xtc_probability >= 0.0f)
		eff.xtc_probability = req.xtc_probability;
	if (req.xtc_threshold >= 0.0f)
		eff.xtc_threshold = req.xtc_threshold;
	if (req.dry_multiplier >= 0.0f)
		eff.dry_multiplier = req.dry_multiplier;
	if (req.dry_base > 0.0f)
		eff.dry_base = req.dry_base;
	if (req.dry_allowed_length != UINT32_MAX)
		eff.dry_allowed_length = req.dry_allowed_length;
	if (req.dry_penalty_last_n >= -1)
		eff.dry_penalty_last_n = req.dry_penalty_last_n;
	if (req.has_dry_sequence_breakers)
		eff.dry_sequence_breakers = req.dry_sequence_breakers;
	return eff;
}

/*
 * Per-request sampling state that follows a request through preemption and resume: the validated penalties,
 * the tokens generated so far (frequency / presence penalties count generated tokens only, never the prompt)
 * and the logprobs of tokens whose text a stop-sequence filter is still holding back.
 */
struct SlotSampling {
	struct PendingLogprob {
		size_t       start = 0u; /* byte offset of the token's text in the decoded output */
		size_t       end   = 0u;
		TokenLogprob lp;
	};
	struct PendingScopeEvent {
		size_t                 start = 0u;
		size_t                 end   = 0u;
		scope::ScopeTokenEvent ev;
	};

	SamplingPenalties                     penalties;
	bool                                  penalties_active = false;
	std::unordered_map<int32_t, uint32_t> gen_counts;
	std::vector<int32_t> recent_tokens;
	std::deque<PendingLogprob>            pending;
	std::deque<PendingScopeEvent>         scope_pending;
	uint32_t                              scope_token_idx = 0u;
	size_t                                text_bytes     = 0u; /* decoded bytes of every token fed to the stop filter */
	size_t                                released_bytes = 0u; /* bytes the stop filter has let through so far */
};

/*
 * Hands over, in generation order, the pending logprobs whose token text has been released: entirely
 * (end <= released) or, once a stop sequence matched, also the token that sequence cut through
 * (start < released), because that token still contributed visible text.
 */
void release_logprobs(SlotSampling &s, const TokenLogprobCallback &cb, bool include_partial)
{
	while (!s.pending.empty()) {
		const SlotSampling::PendingLogprob &front = s.pending.front();
		const bool visible = include_partial ? (front.start < s.released_bytes) : (front.end <= s.released_bytes);
		if (!visible)
			break;
		if (cb)
			cb(front.lp.token_id, front.lp);
		s.pending.pop_front();
	}
}

void release_scope_events(SlotSampling &s, const ScopeTokenCallback &cb, bool include_partial)
{
	while (!s.scope_pending.empty()) {
		SlotSampling::PendingScopeEvent &front = s.scope_pending.front();
		const bool visible = include_partial ? (front.start < s.released_bytes) : (front.end <= s.released_bytes);
		if (!visible)
			break;
		if (cb) {
			front.ev.index = s.scope_token_idx++;
			cb(front.ev);
		}
		s.scope_pending.pop_front();
	}
}

struct ScopeStepTelemetry {
	scope::ScopeStepCapture          step;
	std::vector<scope::TokenLensRow> lens_active;
	std::vector<scope::TokenLensRow> lens_logit;
	bool                             lens_is_jlens = false;
};

uint32_t scope_depth_count(const ModelConfig &cfg)
{
	return cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
}

scope::ScopeTokenEvent build_scope_token_event(int32_t tok_id,
					       const std::string &piece,
					       uint32_t n_layers,
					       const TokenLogprob *lp,
					       ScopeStepTelemetry *telemetry = nullptr)
{
	scope::ScopeTokenEvent ev;
	ev.token_id = tok_id;
	ev.text     = piece;
	ev.n_layers = n_layers;
	if (lp) {
		ev.prob    = std::isfinite(lp->logprob) ? std::exp(lp->logprob) : 0.0f;
		ev.entropy = lp->entropy;
		ev.alts.reserve(10u);
		for (const auto &[alt_id, alt_lp] : lp->top) {
			if (alt_id == tok_id)
				continue;
			if (ev.alts.size() >= 10u)
				break;
			ev.alts.emplace_back(alt_id, std::exp(alt_lp));
		}
	}
	if (telemetry) {
		ev.step          = std::move(telemetry->step);
		ev.lens_active   = std::move(telemetry->lens_active);
		ev.lens_logit    = std::move(telemetry->lens_logit);
		ev.lens_is_jlens = telemetry->lens_is_jlens;
	}
	return ev;
}

/*
 * No stop sequence matched: whatever the filter still holds is visible text, so the logprobs of its
 * tokens are released just before the tail text that completes them.
 */
void emit_stop_tail(StopSequenceFilter &filter, SlotSampling &samp, const BatchSubmitItem &item)
{
	const std::string tail = filter.finish();
	samp.released_bytes += tail.size();
	release_logprobs(samp, item.on_logprob, /*include_partial=*/false);
	release_scope_events(samp, item.on_scope_token, /*include_partial=*/false);
	if (!tail.empty() && item.on_token)
		item.on_token(-1, tail);
}

/*
 * Sample one token from a host logits row. The order is part of the contract: frequency / presence
 * penalties and logit_bias first, then the request's grammar constraint (structured outputs / forced tool
 * calls) masks the row in place - so a grammar-forbidden token stays -inf whatever its bias -, then the
 * token is sampled, its logprob (when requested) is taken from that very row, and finally the constraint
 * advances with the chosen token.
 */
inline int32_t sample_request_token(float *logits, uint32_t vocab, const GenerateRequest &req,
				    const SlotSampling &samp, const EngineOptions &opts, std::mt19937_64 &rng,
				    TokenLogprob *lp_out, uint32_t top_k_override = 0u)
{
	if (samp.penalties_active)
		apply_sampling_penalties_and_bias(
			logits, vocab, samp.penalties, samp.gen_counts,
			samp.penalties.needs_history() ? &samp.recent_tokens : nullptr);
	TokenConstraint *c = req.constraint.get();
	if (c)
		c->mask_logits(logits, vocab);
	const int32_t tok = sample_token(logits, vocab, opts, rng);
	if (lp_out) {
		const uint32_t eff_top_k = std::max(req.include_logprobs ? req.top_logprobs : 0u, top_k_override);
		*lp_out = compute_token_logprob(logits, vocab, tok, eff_top_k);
	}
	if (c)
		(void)c->accept_token(tok);
	return tok;
}

inline uint32_t compact_topk_needed(const GenerateRequest &req,
				    const SlotSampling &samp,
				    const EngineOptions &eff_opts,
				    HeadScreenMode mode,
				    bool dump_logits)
{
	if (mode == HeadScreenMode::Off || dump_logits)
		return 0u;
	if (req.constraint || samp.penalties_active || req.include_logprobs)
		return 0u;
	const bool wants_scope_stats =
		static_cast<bool>(req.scope_plan) &&
		((req.scope_plan->flags & scope::kScopeCaptureTokenStats) != 0u);
	if (wants_scope_stats)
		return 0u;
	if (!is_stochastic_temperature(eff_opts.temperature))
		return 1u;
	if (eff_opts.top_k == 0u || eff_opts.top_k > kCompactLogitMaxK)
		return 0u;
	/* Nucleus top_p needs the full-vocabulary normalizer: use dense logits. */
	if (std::isfinite(eff_opts.top_p) && eff_opts.top_p > 0.0f && eff_opts.top_p < 1.0f)
		return 0u;
	/* min_p, typical_p, and XTC need the full-vocabulary distribution: use dense logits. */
	if (std::isfinite(eff_opts.min_p) && eff_opts.min_p > 0.0f)
		return 0u;
	if (std::isfinite(eff_opts.typical_p) && eff_opts.typical_p > 0.0f &&
	    eff_opts.typical_p < 1.0f)
		return 0u;
	if (std::isfinite(eff_opts.xtc_probability) && eff_opts.xtc_probability > 0.0f)
		return 0u;
	return eff_opts.top_k;
}

inline void build_compact_filtered_probs(const CompactLogitRow &row,
					 float temperature,
					 uint32_t top_k,
					 float top_p,
					 std::vector<std::pair<int32_t, float>> &out_asc)
{
	out_asc.clear();
	if (row.count == 0u) {
		out_asc.emplace_back(0, 1.0f);
		return;
	}
	if (!is_stochastic_temperature(temperature)) {
		out_asc.emplace_back(row.ids[0], 1.0f);
		return;
	}

	const uint32_t limit = (top_k > 0u && top_k < row.count) ? top_k : row.count;
	float    max_raw     = -std::numeric_limits<float>::infinity();
	bool     has_finite  = false;
	uint32_t pos_inf_cnt = 0u;
	for (uint32_t i = 0u; i < limit; i++) {
		const float v = row.logits[i];
		if (std::isinf(v) && v > 0.0f) {
			pos_inf_cnt++;
			continue;
		}
		if (!std::isfinite(v))
			continue;
		if (!has_finite || v > max_raw) {
			max_raw    = v;
			has_finite = true;
		}
	}
	if (pos_inf_cnt == 0u && !has_finite) {
		out_asc.emplace_back(row.ids[0], 1.0f);
		return;
	}

	std::vector<std::pair<float, int32_t>> cand;
	cand.reserve(limit);
	double sum = 0.0;
	if (pos_inf_cnt > 0u) {
		for (uint32_t i = 0u; i < limit; i++) {
			const float v = row.logits[i];
			const float p = (std::isinf(v) && v > 0.0f) ? 1.0f : 0.0f;
			if (p > 0.0f) {
				cand.emplace_back(p, row.ids[i]);
				sum += static_cast<double>(p);
			}
		}
	} else {
		const double temp_d = static_cast<double>(temperature);
		const double max_d  = static_cast<double>(max_raw);
		for (uint32_t i = 0u; i < limit; i++) {
			const float v = row.logits[i];
			if (!std::isfinite(v))
				continue;
			const double e = std::exp((static_cast<double>(v) - max_d) / temp_d);
			if (std::isfinite(e) && e > 0.0) {
				const float p = static_cast<float>(e);
				if (p > 0.0f) {
					cand.emplace_back(p, row.ids[i]);
					sum += static_cast<double>(p);
				}
			}
		}
	}
	if (cand.empty() || !(sum > 0.0) || !std::isfinite(sum)) {
		out_asc.emplace_back(row.ids[0], 1.0f);
		return;
	}

	const float inv_sum = static_cast<float>(1.0 / sum);
	for (auto &c : cand)
		c.first *= inv_sum;

	/* row entries are already sorted descending by logit / ascending by id. */
	size_t keep = cand.size();
	if (std::isfinite(top_p) && top_p > 0.0f && top_p < 1.0f && keep > 1u) {
		float  cum      = 0.0f;
		size_t new_keep = 0u;
		for (size_t i = 0u; i < keep; i++) {
			cum += cand[i].first;
			new_keep = i + 1u;
			if (cum >= top_p)
				break;
		}
		keep = std::max<size_t>(1u, new_keep);
	}

	double norm_sum = 0.0;
	for (size_t i = 0u; i < keep; i++)
		norm_sum += static_cast<double>(cand[i].first);
	if (!(norm_sum > 0.0) || !std::isfinite(norm_sum)) {
		out_asc.emplace_back(cand[0].second, 1.0f);
		return;
	}

	const float inv_norm = static_cast<float>(1.0 / norm_sum);
	out_asc.reserve(keep);
	for (size_t i = 0u; i < keep; i++) {
		const float p = cand[i].first * inv_norm;
		if (p > 0.0f)
			out_asc.emplace_back(cand[i].second, p);
	}
	std::sort(out_asc.begin(), out_asc.end(),
		  [](const auto &a, const auto &b) { return a.first < b.first; });
}

inline int32_t sample_asc_sparse_probs(const std::vector<std::pair<int32_t, float>> &asc_probs,
				       std::mt19937_64 &rng)
{
	if (asc_probs.empty())
		return 0;
	std::uniform_real_distribution<float> dist(0.0f, 1.0f);
	const float u   = dist(rng);
	float       cum = 0.0f;
	for (const auto &kv : asc_probs) {
		cum += kv.second;
		if (u < cum)
			return kv.first;
	}
	return asc_probs.back().first;
}

inline int32_t sample_compact_row(const CompactLogitRow &row,
				  const EngineOptions &opts,
				  std::mt19937_64 &rng)
{
	if (!is_stochastic_temperature(opts.temperature))
		return (row.count > 0u) ? row.ids[0] : 0;
	std::vector<std::pair<int32_t, float>> asc;
	build_compact_filtered_probs(row, opts.temperature, opts.top_k, opts.top_p, asc);
	return sample_asc_sparse_probs(asc, rng);
}

inline void verify_compact_speculative_drafts(const CompactLogitRow *rows,
					      uint32_t vocab_size,
					      const int32_t *verify_tokens,
					      uint32_t K,
					      const EngineOptions &eff_opts,
					      bool stochastic,
					      const std::vector<std::vector<float>> &draft_probs,
					      std::mt19937_64 &rng,
					      uint32_t &out_n_accepted,
					      int32_t &out_bonus_tok)
{
	out_n_accepted = 0u;
	out_bonus_tok  = 0;
	if (!rows || !verify_tokens || vocab_size == 0u)
		return;

	bool all_accepted = true;
	std::vector<std::pair<int32_t, float>> target_asc;
	std::vector<std::pair<int32_t, float>> residual_asc;

	for (uint32_t i = 0u; i < K; i++) {
		const CompactLogitRow &row   = rows[i];
		const int32_t          d_tok = verify_tokens[i + 1u];
		if (!stochastic) {
			const int32_t t_tok = (row.count > 0u) ? row.ids[0] : 0;
			if (t_tok == d_tok) {
				out_n_accepted++;
			} else {
				out_bonus_tok = t_tok;
				all_accepted  = false;
				break;
			}
		} else {
			build_compact_filtered_probs(row, eff_opts.temperature,
						     eff_opts.top_k, eff_opts.top_p, target_asc);
			const bool d_ok = (d_tok >= 0 && static_cast<uint32_t>(d_tok) < vocab_size);
			float px = 0.0f;
			if (d_ok) {
				auto it = std::lower_bound(target_asc.begin(), target_asc.end(), d_tok,
							   [](const auto &p, int32_t k) { return p.first < k; });
				if (it != target_asc.end() && it->first == d_tok)
					px = it->second;
			}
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
				residual_asc.clear();
				double rsum = 0.0;
				for (const auto &kv : target_asc) {
					const int32_t tok_id = kv.first;
					const float   qv     = (tok_id >= 0 && i < draft_probs.size() &&
								static_cast<size_t>(tok_id) < draft_probs[i].size())
									   ? draft_probs[i][static_cast<size_t>(tok_id)]
									   : 0.0f;
					const float diff = kv.second - qv;
					if (diff > 0.0f) {
						residual_asc.emplace_back(tok_id, diff);
						rsum += static_cast<double>(diff);
					}
				}
				if (rsum > 0.0) {
					const float inv = static_cast<float>(1.0 / rsum);
					for (auto &kv : residual_asc)
						kv.second *= inv;
					out_bonus_tok = sample_asc_sparse_probs(residual_asc, rng);
				} else {
					out_bonus_tok = sample_asc_sparse_probs(target_asc, rng);
				}
				all_accepted = false;
				break;
			}
		}
	}

	if (all_accepted)
		out_bonus_tok = sample_compact_row(rows[K], eff_opts, rng);
}

/*
 * Constrained counterpart of verify_speculative_drafts() for a request whose constraint is back at its pre-round
 * state. Row i of verify_logits (the target's logits after verify_tokens[i]) is masked in place just before it is
 * used, once the constraint has accepted drafts 0..i-1: the target distribution p_i then has the same legal
 * support as the equally masked draft distribution q_i that d_i was drawn from. Greedy matching or Leviathan
 * rejection sampling over that shared support keeps the output distribution identical to non-speculative
 * constrained decoding, and the residual max(0, p_i - q_i) is zero outside the legal tokens by construction.
 *
 * The constraint ends up advanced over the tokens the caller emits: the accepted drafts and the bonus /
 * resampled token, which is skipped when the sequence ended on an accepted EOS or the accepted drafts already
 * use up emit_budget (nothing is emitted after them). The Leviathan step mirrors verify_speculative_drafts().
 */
void verify_constrained_drafts(TokenConstraint &constraint, const Tokenizer &tok, float *verify_logits,
			       uint32_t vocab_size, const int32_t *verify_tokens, uint32_t K, uint32_t emit_budget,
			       const EngineOptions &eff_opts, bool stochastic,
			       const std::vector<std::vector<float>> &draft_probs, std::mt19937_64 &rng,
			       std::vector<float> &target_p, std::vector<float> &residual_p,
			       uint32_t &out_n_accepted, int32_t &out_bonus_tok)
{
	out_n_accepted = 0u;
	out_bonus_tok  = verify_tokens[0];
	for (uint32_t i = 0u; i < K; i++) {
		float *row          = verify_logits + static_cast<size_t>(i) * vocab_size;
		const int32_t d_tok = verify_tokens[i + 1u];
		constraint.mask_logits(row, vocab_size);

		bool accepted       = false;
		int32_t replacement = 0;
		if (!stochastic) {
			replacement = argmax_token(row, vocab_size);
			accepted    = (replacement == d_tok);
		} else {
			build_filtered_probs(row, vocab_size,
			                     sampling_filters_from_options(eff_opts), target_p,
			                     nullptr);
			const bool d_ok = (d_tok >= 0 && static_cast<uint32_t>(d_tok) < vocab_size);
			const float px  = d_ok ? target_p[static_cast<size_t>(d_tok)] : 0.0f;
			const float qx  = (d_ok && i < draft_probs.size() &&
					   static_cast<size_t>(d_tok) < draft_probs[i].size())
						  ? draft_probs[i][static_cast<size_t>(d_tok)]
						  : 0.0f;
			const float accept_prob = (qx > 0.0f) ? std::min(1.0f, px / qx) : (px > 0.0f ? 1.0f : 0.0f);
			std::uniform_real_distribution<float> coin(0.0f, 1.0f);
			accepted = coin(rng) < accept_prob;
			if (!accepted) {
				residual_p.resize(vocab_size);
				double rsum = 0.0;
				for (uint32_t v = 0u; v < vocab_size; v++) {
					const float qv   = (i < draft_probs.size() && v < draft_probs[i].size())
								   ? draft_probs[i][v]
								   : 0.0f;
					const float diff = target_p[v] - qv;
					residual_p[v]    = diff > 0.0f ? diff : 0.0f;
					rsum += static_cast<double>(residual_p[v]);
				}
				if (rsum > 0.0) {
					const float inv = static_cast<float>(1.0 / rsum);
					for (uint32_t v = 0u; v < vocab_size; v++)
						residual_p[v] *= inv;
					replacement = sample_from_probs(residual_p, rng);
				} else {
					replacement = sample_from_probs(target_p, rng);
				}
			}
		}

		if (!accepted) {
			out_bonus_tok = replacement;
			(void)constraint.accept_token(replacement);
			return;
		}
		out_n_accepted++;
		out_bonus_tok = d_tok;
		(void)constraint.accept_token(d_tok);
		if (tok.is_eos(d_tok))
			return;
	}

	if (out_n_accepted >= emit_budget)
		return;
	float *bonus_row = verify_logits + static_cast<size_t>(K) * vocab_size;
	constraint.mask_logits(bonus_row, vocab_size);
	out_bonus_tok = sample_token(bonus_row, vocab_size, eff_opts, rng);
	(void)constraint.accept_token(out_bonus_tok);
}

/* Prefix-cache / paged-KV hash keys: collision-free multimodal / LoRA keys when present, else the prompt itself (zero copy). */
inline const std::vector<int32_t> &prefix_keys(const GenerateRequest &req)
{
	return (!req.prefix_key_ids.empty() && req.prefix_key_ids.size() == req.prompt_ids.size())
		       ? req.prefix_key_ids
		       : req.prompt_ids;
}

/*
 * Domain-separated SplitMix64 mixing of a non-zero active LoRA signature into a
 * prefix-cache / CoW KV token key. Preserves exact sharing between requests with the
 * same active LoRA set & scales while isolating them from base-only and differently
 * adapted requests (negative ID space distinct from non-negative vocab token IDs).
 */
inline int32_t lora_prefix_key(uint64_t lora_sig, int32_t raw_key)
{
	if (lora_sig == 0u)
		return raw_key;
	uint64_t z = lora_sig ^ (static_cast<uint64_t>(static_cast<uint32_t>(raw_key)) *
	                         0x9E3779B97F4A7C15ull);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
	z ^= (z >> 31);
	return -static_cast<int32_t>((static_cast<uint32_t>(z) & 0x7FFFFFFEu) | 1u);
}

inline int32_t prefix_key_for_token(uint64_t lora_sig, uint64_t prompt_cache_salt, int32_t raw_key)
{
	int32_t k = lora_prefix_key(lora_sig, raw_key);
	if (prompt_cache_salt != 0u)
		k = lora_prefix_key(prompt_cache_salt, k);
	return k;
}

inline bool lora_bindings_equal(const std::vector<ActiveLoraBinding> &a,
                                const std::vector<ActiveLoraBinding> &b)
{
	if (a.size() != b.size())
		return false;
	for (size_t i = 0u; i < a.size(); i++) {
		if (a[i].adapter_id != b[i].adapter_id)
			return false;
		uint32_t sa = 0u, sb = 0u;
		std::memcpy(&sa, &a[i].scale, sizeof(sa));
		std::memcpy(&sb, &b[i].scale, sizeof(sb));
		if (sa != sb)
			return false;
	}
	return true;
}

/*
 * Snap a prefix-cache length out of the interior of any bidirectional visual span [s, e):
 * returning s ensures a span is either 100% cached or 100% recomputed with full bidirectional
 * self-attention. When block_align is true (VRAM CoW blocks), round s down to a KV block boundary.
 */
uint32_t snap_prefix_to_bidir_boundary(const PreparedVision *pv, uint32_t len, bool block_align)
{
	if (!pv || pv->bidir_spans.empty() || len == 0u)
		return len;
	for (const auto &sp : pv->bidir_spans) {
		if (sp.first < len && len < sp.second)
			return block_align ? (sp.first & ~(kKvBlockSize - 1u)) : sp.first;
	}
	return len;
}

uint32_t bidir_snap_fn(const void *ctx, uint32_t raw_len, bool is_hybrid)
{
	const uint32_t snapped = snap_prefix_to_bidir_boundary(
		static_cast<const PreparedVision *>(ctx), raw_len, /*block_align=*/false);
	return (snapped < raw_len && is_hybrid) ? 0u : snapped;
}

} /* anonymous namespace */

enum class SlotState : uint8_t {
	Empty = 0,
	Prefilling = 1,
	Decoding = 2,
	RemotePrefilling = 3,
};

struct DualGpuEngine::ExecState : public TopologyHost {
	static constexpr uint32_t kDecodeHeadroomBlocks = 2u;

	struct ResumableSlotState;
	struct SlotCtx;
	struct PreemptedSlot;

	DualGpuEngine &eng_;
	uint32_t       max_slots_ = 1u;

	mutable std::mutex          queue_mu_;
	std::deque<BatchSubmitItem> pending_;
	std::atomic<bool>           cancel_all_flag_{false};

	std::vector<std::unique_ptr<SlotCtx>>      slots_;
	std::deque<std::unique_ptr<PreemptedSlot>> preempted_;
	uint32_t                                   prefill_rr_cursor_ = 0u;
	uint64_t                                   next_task_id_      = 1u;
	uint64_t swap_priority_seq_ = 0u;

	mutable std::mutex                                     slot_meta_mu_;
	std::vector<BatchSlotStatus>                           slot_statuses_;
	std::vector<std::shared_ptr<const PrefixCacheEntry>>   retained_snapshots_;
	std::vector<bool>                                      slot_installing_;

	/* Lock-free telemetry gauges */
	std::atomic<uint32_t> active_slots_{0u};
	std::atomic<uint32_t> decoding_slots_{0u};
	std::atomic<uint32_t> prefilling_slots_{0u};
	std::atomic<uint32_t> pending_slots_{0u};
	std::atomic<bool>     spec_mode_active_{false};
	std::atomic<uint64_t> kv_preemptions_total_{0u};
	bool force_verify_batched_enotsup_ = false;
	bool verify_batched_unsupported_ = false;

	/* Reusable scratch buffers for batched decode & speculative verify */
	std::vector<float>              batch_logits_;
	std::vector<float>              draft_logits_;
	std::vector<float>              verify_logits_;
	std::vector<CompactLogitRow>    batch_compact_rows_;
	std::vector<CompactLogitRow>    verify_compact_rows_;
	std::vector<float>              verify_raw_logits_; /* unmasked target rows (dump_logits of a constrained round) */
	std::vector<int32_t>            verify_tokens_;
	std::vector<int32_t> hybrid_drafts_; /* arbitrated drafts / prediction scratch */
	std::unique_ptr<SpecDrafter> pred_drafter_{make_prediction_cursor_spec_drafter()};
	std::vector<std::vector<float>> draft_probs_;
	std::vector<float>              target_p_;
	std::vector<float>              residual_p_;

	std::unique_ptr<TopologyRunner> topology_;

	ExecState(DualGpuEngine &engine, uint32_t max_slots);
	~ExecState() override;

	ExecState(const ExecState &) = delete;
	ExecState &operator=(const ExecState &) = delete;

	/* TopologyHost implementation */
	const EngineOptions &options() const override
	{
		return eng_.opts_;
	}
	const ModelConfig &config() const override
	{
		return eng_.cfg_;
	}
	const ModelConfig &draft_config() const override
	{
		return eng_.draft_cfg_;
	}
	ComputeBackend *primary() const override
	{
		return eng_.primary_.get();
	}
	ComputeBackend *secondary() const override
	{
		return eng_.secondary_.get();
	}
	ComputeBackend *draft_backend() const override
	{
		return eng_.draft_backend();
	}
	macrdna_metal_buf_t *shared_buf() const override
	{
		return eng_.shared_;
	}
	macrdna_metal_ring_t *ring() const override
	{
		return eng_.ring_;
	}
	uint32_t resolved_split_layer() const override
	{
		return eng_.resolved_split_layer_;
	}
	const std::vector<Inkling2VisitSegment> &inkling2_segments() const override
	{
		return eng_.inkling2_segments_;
	}
	uint32_t resolved_hip_experts() const override
	{
		return eng_.resolved_hip_experts_;
	}
	size_t expert_in_offset() const override
	{
		return eng_.expert_in_offset_;
	}
	size_t expert_route_offset() const override
	{
		return eng_.expert_route_offset_;
	}
	size_t expert_out_offset() const override
	{
		return eng_.expert_out_offset_;
	}
	SpecDrafter *spec_drafter() const override
	{
		return eng_.spec_drafter_.get();
	}
	uint32_t effective_kv_seq_limit() const override
	{
		return eng_.effective_kv_seq_limit();
	}
	bool verify_batched_unsupported() const override
	{
		return verify_batched_unsupported_;
	}
	const std::atomic<bool> &global_cancel_flag() const override
	{
		return cancel_all_flag_;
	}
	void sync_backends() override
	{
		eng_.sync_backends();
	}
	void invalidate_primary_lora_cache() override
	{
		primary_lora_valid_ = false;
		applied_primary_loras_.clear();
	}
	void publish_ls_pipe_stats(const LayerSplitPipeStats &stats) override
	{
		std::lock_guard<std::mutex> lk(eng_.kv_stats_mu_);
		eng_.cached_ls_pipe_stats_ = stats;
	}
	void add_slot_handoff_stats(uint32_t slot_id, double us, uint64_t count) override;
	void add_slot_expert_split_stats(uint32_t slot_id, bool active) override;
	void abort_slot_from_topology(uint32_t slot_id, int rc,
	                              const std::string &err_msg) override;
	bool query_slot_lookahead_info(uint32_t slot_id, uint64_t &out_task_id,
	                               uint64_t &out_lora_sig,
	                               uint32_t &out_remaining_tokens) const override;
	bool propose_solo_lookahead_token(uint32_t slot_id, uint32_t vocab_size,
	                                  int32_t &out_tok) override;
	bool slot_req_cancelled(uint32_t slot_id) const override;

	int                submit(BatchSubmitItem item);
	bool               step_once(std::string *err = nullptr, bool has_external_waiters = false);
	void               cancel_all();
	BatchRuntimeStatus status() const;
	uint64_t           preemptions_total() const { return kv_preemptions_total_.load(std::memory_order_relaxed); }
	bool               has_work() const;
	bool is_pd_active() const
	{
		return topology_ && topology_->pd_job_active();
	}

	int launch_pd_remote_prefill(SlotCtx &slot, uint32_t k_layers, bool is_accel,
	                             std::string *err);
	int drain_pd_ring(bool has_decoding_slots, std::string *err);

	void update_status_gauges(bool has_external_waiters = false);
	uint32_t count_active_slots() const;
	uint32_t count_uncommitted_prefill_blocks() const;
	uint32_t count_shared_prefix_blocks(const int32_t *token_ids, uint32_t max_tokens) const;
	uint32_t min_avail_kv_blocks() const;
	uint32_t min_total_kv_blocks() const;
	uint32_t min_max_kv_blocks() const;
	uint32_t min_avail_kv_blocks_for_batch() const;
	uint32_t min_total_kv_blocks_for_batch() const;
	uint32_t min_max_kv_blocks_for_batch() const;
	void prepare_backend_swap();
	void finish_backend_swap();
	bool pending_empty() const;
	bool is_solo_spec_ready(bool has_external_waiters, bool require_decoding = true) const;
	bool should_stop_slot(const SlotCtx &slot, int32_t tok_id, bool check_context) const;
	bool is_slot_hybrid(bool solo_spec) const;
	bool is_cancelled_any(const GenerateRequest &req) const
	{
		return is_req_cancelled(req) || cancel_all_flag_.load(std::memory_order_acquire);
	}

	void sweep_cancelled();
	uint32_t try_restore_slot_prefix(SlotCtx &slot, bool solo_spec, bool record_miss = true);
	void commit_slot_kv_blocks(uint32_t slot_id, const int32_t *tokens,
				   uint32_t pos_start, uint32_t n_tokens,
				   bool include_ext_draft = false);
	uint32_t pick_victim_slot(bool require_has_blocks) const;
	int try_grow_kv_pool(uint32_t deficit_blocks);
	Slot0EvalTarget resolve_slot0_eval_target(bool use_decode_backend = false) const;
	int reserve_slot0_or_grow(const Slot0EvalTarget &eval, uint32_t end_pos);
	void maybe_prefetch_preempted();
	int preempt_victim_slot(uint32_t victim_id, std::string *err);
	int reserve_or_preempt(const BatchItem *items, uint32_t n_items, bool &preempted_any,
	                       std::string *err, uint32_t prefill_self_slot = UINT32_MAX,
	                       bool decode_phase = false);
	bool try_resume_preempted(uint32_t free_sid, bool has_external_waiters);
	void admit_pending(bool has_external_waiters);
	void finish_slot(uint32_t slot_id, int rc, const std::string &err_msg);
	void emit_token(SlotCtx &slot, int32_t tok_id, const TokenLogprob *lp = nullptr,
			ScopeStepTelemetry *telemetry = nullptr);
	ComputeBackend *head_backend_for_step(bool is_prefill) const;
	bool is_disagg_mode() const
	{
		return topology_ && topology_->is_disagg();
	}
	ComputeBackend *decode_state_backend() const
	{
		return topology_ ? topology_->kv_holders().decode_owner : nullptr;
	}
	int prepare_primary_prefix_from_secondary(SlotCtx &slot, uint32_t cached_len,
	                                          uint32_t k_layers, std::string *err);
	void finalize_scope_telemetry(ComputeBackend *head_backend,
				      const scope::ScopePlan *plan,
				      scope::ScopeStepCapture &&cap,
				      ScopeStepTelemetry &out);
	void save_slot_checkpoint(SlotCtx &slot, uint32_t seq_n, bool include_secondary,
				  size_t mtp_h_offset = 0u);

	void disable_spec_history_mode(SlotCtx &slot);
	bool hybrid_copy_enabled(const SlotCtx &slot) const;
	void feed_copy_history(SlotCtx &slot, const int32_t *tokens, size_t count);
	void arm_sidecar_taps(SlotCtx &slot);
	void transition_slot0_from_spec(SlotCtx &slot);

	void arm_solo_spec_slot0(SlotCtx &slot);
	int run_prefill_chunk(SlotCtx &slot, bool has_external_waiters, std::string *err);
	void apply_slot_mrope_delta(const SlotCtx &slot);
	int run_decode_batch(const std::vector<uint32_t> &dec_slots, std::string *err);
	int commit_speculative_round_state(SlotCtx &slot,
					   const std::vector<int32_t> &verify_tokens,
					   uint32_t K,
					   uint32_t commit_idx,
					   bool done,
					   std::string *err);
	int run_speculative_round_slot0(SlotCtx &slot, std::string *err);
	bool is_slot_multislot_spec_eligible(const SlotCtx &sl) const;
	bool is_slot_prediction_verify_eligible(const SlotCtx &sl) const;
	bool mode_supports_prediction_verify() const;
	bool has_multislot_spec_active() const;
	bool can_multislot_spec(const std::vector<uint32_t> &group) const;
	int run_speculative_round_batched(const std::vector<uint32_t> &group, std::string *err);
	std::vector<BatchSlotStatus> list_slot_statuses() const;
	int get_slot_snapshot(uint32_t slot_id, std::shared_ptr<const PrefixCacheEntry> &out) const;
	int install_slot_snapshot(uint32_t slot_id, std::vector<int32_t> tokens,
	                          StateSnapshot primary, StateSnapshot secondary,
	                          uint32_t &out_tokens);
	int erase_slot_snapshot(uint32_t slot_id, uint32_t &out_erased_tokens);
	void set_force_verify_batched_enotsup(bool enable)
	{
		force_verify_batched_enotsup_ = enable;
		if (!enable)
			verify_batched_unsupported_ = false;
	}
	bool debug_slot_hold_curve(uint32_t slot_id, SpecHoldCostCurve &out_curve,
	                           uint32_t *out_current_k) const;

	int embed_sequence(const std::vector<int32_t> &ids, EmbedPoolMode pool, bool l2_normalize,
	                   std::vector<float> &out, std::string *err,
	                   const std::vector<int32_t> *token_type_ids = nullptr);
	int run_embed_chunk(const int32_t *ids, uint32_t p, uint32_t n, float *hidden_out,
	                    std::string *err, const int32_t *token_type_ids = nullptr);
	int rerank_documents(const std::string &query, const std::vector<std::string> &documents,
	                     const RerankOptions &opts, RerankResult &out, std::string *err);
	int score_sequence(const std::vector<int32_t> &all_tokens,
			   const ScoreSequenceOptions &opts,
			   ScoreSequenceResult &out,
			   std::string *err);
	int benchmark_prefill_chunk(const std::vector<int32_t> &tokens, uint32_t chunk_size,
	                            MatmulPath matmul_path, uint32_t warmup_runs,
	                            uint32_t timed_runs, double &out_median_ms, std::string *err);
	int benchmark_verify_window(const std::vector<int32_t> &prefix_tokens, uint32_t m_rows,
	                            uint32_t warmup_runs, uint32_t timed_runs,
	                            double &out_median_ms, std::string *err);
	int run_score_chunk(const int32_t *ids, uint32_t p, uint32_t n,
	                    const scope::ScopePlan *scope_plan, float *logits_out, std::string *err,
	                    scope::ScopeStepCapture *capture_out = nullptr,
	                    bool last_token_only = false, bool use_decode_backend = false);
	int harvest_hidden_sequence(const std::vector<int32_t> &all_tokens,
				    const DualGpuEngine::HarvestHiddenOptions &opts,
				    const DualGpuEngine::HarvestTokenCallback &on_token,
				    std::string *err);
	int project_hidden_to_logits(const float *d_model_rows,
				     uint32_t n_rows,
				     float *logits_out,
				     std::string *err);
	std::vector<std::string> cached_dry_breakers_;
	std::unordered_set<int32_t> cached_dry_breaker_ids_;
	bool has_cached_dry_breakers_ = false;

	/* Per-backend cached active LoRA bindings to avoid redundant set_active_loras() calls */
	uint64_t applied_lora_gen_ = 0u;
	bool primary_lora_valid_ = false;
	bool secondary_lora_valid_ = false;
	std::vector<ActiveLoraBinding> applied_primary_loras_;
	std::vector<ActiveLoraBinding> applied_secondary_loras_;

	int apply_backend_loras(ComputeBackend *be,
	                        const std::vector<ActiveLoraBinding> &bindings) override
	{
		if (!be)
			return 0;
		const uint64_t gen = eng_.lora_generation_.load(std::memory_order_acquire);
		if (gen != applied_lora_gen_) {
			primary_lora_valid_ = false;
			secondary_lora_valid_ = false;
			applied_lora_gen_ = gen;
		}
		bool *valid = nullptr;
		std::vector<ActiveLoraBinding> *cache = nullptr;
		if (be == eng_.primary_.get()) {
			valid = &primary_lora_valid_;
			cache = &applied_primary_loras_;
		} else if (be == eng_.secondary_.get()) {
			valid = &secondary_lora_valid_;
			cache = &applied_secondary_loras_;
		}
		if (valid && *valid && lora_bindings_equal(*cache, bindings))
			return 0;
		LoraCapability *lora = be->lora_capability();
		if (!lora) {
			if (!bindings.empty())
				return -ENOTSUP;
			if (valid && cache) {
				*cache = bindings;
				*valid = true;
			}
			return 0;
		}
		int rc = be->bind_thread();
		if (rc == 0)
			rc = lora->set_active_loras(bindings.empty() ? nullptr : bindings.data(),
			                            bindings.size());
		if (rc == 0 && valid && cache) {
			*cache = bindings;
			*valid = true;
		}
		return rc;
	}

	int apply_loras_for_step(const std::vector<ActiveLoraBinding> &bindings,
	                         bool include_primary, bool include_secondary, std::string *err)
	{
		if (include_primary && eng_.primary_) {
			int rc = apply_backend_loras(eng_.primary_.get(), bindings);
			if (rc != 0) {
				set_err(err, "primary backend set_active_loras failed");
				return rc;
			}
		}
		if (include_secondary && eng_.secondary_ &&
		    eng_.opts_.mode != ExecMode::Speculative) {
			int rc = apply_backend_loras(eng_.secondary_.get(), bindings);
			if (rc != 0) {
				set_err(err, "secondary backend set_active_loras failed");
				return rc;
			}
		}
		return 0;
	}

	int run_decode_batches_grouped(const std::vector<uint32_t> &dec_slots, std::string *err);
};

struct DualGpuEngine::ExecState::ResumableSlotState {
	uint64_t id_task = 0u;
	BatchSubmitItem item;
	EngineOptions eff_opts;
	std::mt19937_64 rng;
	StopSequenceFilter stop_filter;
	RunStats stats;
	SlotSampling samp;
	std::vector<int32_t> processed;
	uint32_t prompt_pos = 0u;
	uint32_t pos = 0u;
	uint32_t ckpt_target = 0u;
	int32_t cur_tok = -1;
	bool checkpoint_saved = false;
	SteadyClock::time_point prefill_t0{};
	SteadyClock::time_point decode_t0{};
	bool prefill_timing = false;
	bool decode_timing = false;
	PromptCopyMatcher
		copy_matcher; /* hybrid/ngram prompt-copy history: processed tokens + [cur_tok] */
	AdaptiveDraftController adaptive_ctrl; /* empirical hold_costs adaptive depth controller */
	PredictionCursor pred_cursor;          /* OpenAI Predicted Outputs verification cursor */

	void clear()
	{
		id_task = 0u;
		item = BatchSubmitItem{};
		eff_opts = EngineOptions{};
		rng = std::mt19937_64{};
		stop_filter = StopSequenceFilter{};
		stats = RunStats{};
		samp = SlotSampling{};
		processed.clear();
		prompt_pos = 0u;
		pos = 0u;
		ckpt_target = 0u;
		cur_tok = -1;
		checkpoint_saved = false;
		prefill_t0 = SteadyClock::time_point{};
		decode_t0 = SteadyClock::time_point{};
		prefill_timing = false;
		decode_timing = false;
		copy_matcher.reset();
		adaptive_ctrl.reset(0u);
		pred_cursor.reset();
	}
};

struct DualGpuEngine::ExecState::SlotCtx {
	uint32_t id = 0u;
	SlotState state = SlotState::Empty;
	ResumableSlotState resumable;

	/* Option 2 Hybrid Speculative state (slot 0 only, intentionally reset on resume) */
	bool   speculative_eligible = false;
	bool   target_zero_replay   = false;
	bool   draft_zero_replay    = false;
	bool   mtp_has_prev_h       = false;
	size_t cur_mtp_h_offset     = 0u;
	bool sidecar_taps =
		false; /* sidecar tap capture (DFlash2/EAGLE-3) armed on target backend */
	std::shared_ptr<const PrefixCacheEntry>
		pd_prefix_entry; /* matched RAM/SSD snapshot for disagg primary restore */

	void clear()
	{
		state = SlotState::Empty;
		resumable.clear();
		speculative_eligible = false;
		target_zero_replay   = false;
		draft_zero_replay    = false;
		mtp_has_prev_h       = false;
		cur_mtp_h_offset     = 0u;
		sidecar_taps = false;
		pd_prefix_entry.reset();
	}
};

struct DualGpuEngine::ExecState::PreemptedSlot {
	ResumableSlotState resumable;
	SlotState resume_state = SlotState::Decoding;
	uint64_t swap_handle = 0u;
	uint64_t swap_priority = 0u;
};

DualGpuEngine::ExecState::ExecState(DualGpuEngine &engine, uint32_t max_slots)
	: eng_(engine),
	  max_slots_(std::clamp(max_slots, 1u, kMaxBatchSlots))
{
	slots_.reserve(max_slots_);
	slot_statuses_.resize(max_slots_);
	retained_snapshots_.resize(max_slots_);
	slot_installing_.assign(max_slots_, false);
	const uint32_t eff_ctx = eng_.effective_kv_seq_limit();
	for (uint32_t s = 0u; s < max_slots_; s++) {
		auto ctx = std::make_unique<SlotCtx>();
		ctx->id = s;
		slots_.push_back(std::move(ctx));
		slot_statuses_[s].id    = s;
		slot_statuses_[s].n_ctx = eff_ctx;
	}
	topology_ = create_topology_runner(eng_.opts_.mode, *this);
}

DualGpuEngine::ExecState::~ExecState()
{
	cancel_all();
	if (topology_)
		topology_->shutdown_workers_and_rings();
	sweep_cancelled();
	topology_.reset();
}

void DualGpuEngine::ExecState::prepare_backend_swap()
{
	if (topology_)
		topology_->shutdown_workers_and_rings();
}

void DualGpuEngine::ExecState::finish_backend_swap()
{
	topology_ = create_topology_runner(eng_.opts_.mode, *this);
	primary_lora_valid_ = false;
	secondary_lora_valid_ = false;
	applied_primary_loras_.clear();
	applied_secondary_loras_.clear();
}

void DualGpuEngine::ExecState::add_slot_handoff_stats(uint32_t slot_id, double us, uint64_t count)
{
	if (slot_id < slots_.size()) {
		slots_[slot_id]->resumable.stats.handoff_total_us += us;
		slots_[slot_id]->resumable.stats.handoff_count += count;
	}
}

void DualGpuEngine::ExecState::add_slot_expert_split_stats(uint32_t slot_id, bool active)
{
	if (slot_id < slots_.size()) {
		if (active)
			slots_[slot_id]->resumable.stats.expert_split_active_layers++;
		else
			slots_[slot_id]->resumable.stats.expert_split_skip_layers++;
	}
}

void DualGpuEngine::ExecState::abort_slot_from_topology(uint32_t slot_id, int rc,
                                                        const std::string &err_msg)
{
	if (slot_id < max_slots_ && slots_[slot_id]->state != SlotState::Empty)
		finish_slot(slot_id, rc, err_msg);
}

bool DualGpuEngine::ExecState::query_slot_lookahead_info(uint32_t slot_id, uint64_t &out_task_id,
                                                         uint64_t &out_lora_sig,
                                                         uint32_t &out_remaining_tokens) const
{
	if (slot_id >= slots_.size() || slots_[slot_id]->state == SlotState::Empty)
		return false;
	const auto &slot = *slots_[slot_id];
	out_task_id = slot.resumable.id_task;
	out_lora_sig = slot.resumable.item.lora_sig;
	out_remaining_tokens =
		(slot.resumable.item.req.max_tokens > slot.resumable.stats.generated_tokens)
			? (slot.resumable.item.req.max_tokens -
	                   slot.resumable.stats.generated_tokens)
			: 0u;
	return true;
}

bool DualGpuEngine::ExecState::propose_solo_lookahead_token(uint32_t slot_id,
                                                            uint32_t /*vocab_size*/,
                                                            int32_t &out_tok)
{
	if (slot_id >= slots_.size() || slots_[slot_id]->state == SlotState::Empty)
		return false;
	auto &slot = *slots_[slot_id];
	if (slot.resumable.pred_cursor.active()) {
		const size_t n_pr = slot.resumable.pred_cursor.propose(1u, hybrid_drafts_);
		if (n_pr >= 1u) {
			out_tok = hybrid_drafts_[0];
			return true;
		}
	}
	int32_t ng = -1;
	if (slot.resumable.copy_matcher.propose_continuation(eng_.opts_.ngram_min_match, &ng, 1u) >=
	    1u) {
		out_tok = ng;
		return true;
	}
	return false;
}

bool DualGpuEngine::ExecState::slot_req_cancelled(uint32_t slot_id) const
{
	if (slot_id >= slots_.size())
		return false;
	return is_req_cancelled(slots_[slot_id]->resumable.item.req);
}

int DualGpuEngine::ExecState::launch_pd_remote_prefill(SlotCtx &slot, uint32_t k_layers,
                                                       bool is_accel, std::string *err)
{
	const auto &prompt_ids = slot.resumable.item.req.prompt_ids;
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t p = slot.resumable.prompt_pos;
	const PreparedVision *pd_pv = slot.resumable.item.vision.get();
	if (!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > p && pd_pv &&
	    !pd_pv->bidir_spans.empty()) {
		slot.resumable.ckpt_target =
			snap_prefix_to_bidir_boundary(pd_pv, slot.resumable.ckpt_target,
		                                      /*block_align=*/false);
		if (slot.resumable.ckpt_target <= p)
			slot.resumable.ckpt_target = 0u;
	}
	const uint32_t target_end =
		(!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > p)
			? slot.resumable.ckpt_target
			: prompt_len;
	const uint32_t chunk = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	const size_t slot_stride = eng_.prefill_decode_slot_stride_;

	/* Reserve full destination KV blocks [0, target_end) on secondary_ BEFORE launching primary_. */
	for (;;) {
		const BatchItem req_item{slot.id, target_end - 1u};
		bool preempted_any = false;
		int rrc = reserve_or_preempt(&req_item, 1u, preempted_any, err, slot.id,
		                             /*decode_phase=*/true);
		if (rrc != 0)
			return rrc;
		if (slot.state == SlotState::Empty)
			return 0; /* slot itself was deferred to preempted_ or finished cleanly */
		if (!preempted_any)
			break;
	}

	/* Populate [0, p) onto primary_ slot 0 while pd_worker_ is idle, then reserve primary_ slot 0. */
	int prc = prepare_primary_prefix_from_secondary(slot, p, k_layers, err);
	if (prc != 0)
		return prc;
	const BatchItem pri_res{0u, target_end - 1u};
	prc = eng_.primary_->bind_thread();
	if (prc == 0)
		prc = eng_.primary_->reserve_batch_kv_blocks(&pri_res, 1u);
	if (prc != 0) {
		set_err(err, "disagg primary reserve_batch_kv_blocks failed (" +
		                     std::to_string(prc) + ")");
		return prc;
	}
	slot.pd_prefix_entry.reset();

	DisaggJobLaunchSpec spec{};
	spec.slot_id = slot.id;
	spec.k_layers = k_layers;
	spec.start_pos = p;
	spec.target_end = target_end;
	spec.chunk = chunk;
	spec.slot_stride = slot_stride;
	spec.is_last_segment = (target_end == prompt_len);
	spec.is_accel = is_accel;
	spec.isolate_prefix = (slot.resumable.item.req.scope_plan &&
	                       slot.resumable.item.req.scope_plan->isolates_prefix_cache());
	const bool want_intervene = (slot.resumable.item.req.scope_plan &&
	                             slot.resumable.item.req.scope_plan->has_intervention());
	const bool want_capture = (spec.is_last_segment && slot.resumable.item.on_scope_token &&
	                           slot.resumable.item.req.scope_plan &&
	                           slot.resumable.item.req.scope_plan->active());
	spec.scope_plan = (want_capture || want_intervene)
	                          ? slot.resumable.item.req.scope_plan.get()
	                          : nullptr;
	spec.want_scope_cap = want_capture;
	spec.skip_ple = (spec.scope_plan && spec.scope_plan->disable_lookup);
	spec.compact_topk =
		spec.is_last_segment
			? compact_topk_needed(slot.resumable.item.req, slot.resumable.samp,
	                                      slot.resumable.eff_opts, eng_.opts_.head_screen,
	                                      eng_.opts_.dump_logits)
			: 0u;
	spec.prompt_ids = prompt_ids;
	if (slot.resumable.item.vision || slot.resumable.item.lora_sig != 0u ||
	    slot.resumable.item.prompt_cache_salt != 0u ||
	    !slot.resumable.item.req.prefix_key_ids.empty())
		spec.key_ids = prefix_keys(slot.resumable.item.req);
	if (slot.resumable.item.vision) {
		spec.vision_raw = slot.resumable.item.vision.get();
		spec.vision = slot.resumable.item.vision;
	}
	spec.resolved_loras = slot.resumable.item.resolved_loras;
	apply_slot_mrope_delta(slot);

	int lrc = topology_->launch_disagg_prefill(spec, err);
	if (lrc != 0)
		return lrc;
	slot.state = SlotState::RemotePrefilling;
	update_status_gauges();
	return 0;
}

int DualGpuEngine::ExecState::drain_pd_ring(bool has_decoding_slots, std::string *err)
{
	if (!topology_ || !topology_->pd_job_active())
		return 0;
	DisaggDrainResult res = topology_->drain_disagg_prefill(has_decoding_slots);
	if (res.status == DisaggDrainResult::Status::InProgress)
		return 0;
	auto &slot = *slots_[res.slot_id];
	if (res.status == DisaggDrainResult::Status::AbortedCancelled) {
		slot.resumable.stats.cancelled = true;
		finish_slot(res.slot_id, 0, "");
		return 0;
	}
	if (res.status == DisaggDrainResult::Status::AbortedError) {
		set_err(err, res.error_msg);
		finish_slot(res.slot_id, res.error_rc, res.error_msg);
		return 0;
	}

	const uint32_t V = eng_.cfg_.vocab_size;
	const uint32_t start_pos = res.start_pos;
	const uint32_t target_end = res.target_end;
	const uint32_t suffix_len = target_end - start_pos;
	const uint32_t sid = res.slot_id;

	slot.resumable.stats.state_transfer_ms += res.wall_xfer_us * 1e-3;
	slot.resumable.stats.state_transfer_bytes += res.total_state_bytes;
	slot.resumable.stats.handoff_total_us += res.wall_xfer_us;
	slot.resumable.stats.handoff_count += res.xfer_hops;

	if (!res.is_accel && eng_.cfg_.needs_ple_tokens() && !res.skip_ple) {
		int ple_rc = eng_.secondary_->set_ple_tokens_slot(
			sid, slot.resumable.item.req.prompt_ids.data() + start_pos, start_pos,
			suffix_len);
		if (ple_rc != 0) {
			if (eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->sync();
			if (eng_.ring_)
				(void)macrdna_metal_ring_reset(eng_.ring_);
			set_err(err, "disagg secondary PLE setup failed");
			finish_slot(sid, ple_rc, "disagg secondary PLE setup failed");
			return 0;
		}
	}

	const auto &pd_keys = prefix_keys(slot.resumable.item.req);
	slot.resumable.processed.insert(slot.resumable.processed.end(), pd_keys.begin() + start_pos,
	                                pd_keys.begin() + target_end);
	slot.resumable.prompt_pos = target_end;
	slot.resumable.pos = target_end;
	feed_copy_history(slot, slot.resumable.item.req.prompt_ids.data() + start_pos, suffix_len);
	if (slot.resumable.item.on_scope_prefill)
		slot.resumable.item.on_scope_prefill(slot.resumable.pos);

	commit_slot_kv_blocks(sid, slot.resumable.processed.data(), start_pos, suffix_len, false);

	if (!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > 0u &&
	    slot.resumable.prompt_pos == slot.resumable.ckpt_target) {
		save_slot_checkpoint(slot, slot.resumable.ckpt_target, false, 0u);
		slot.resumable.checkpoint_saved = true;
	}

	if (res.is_last_segment) {
		if (res.used_compact)
			batch_compact_rows_ = std::move(res.compact_rows);
		else
			batch_logits_ = std::move(res.logits);
	}

	if (!res.is_last_segment) {
		slot.state = SlotState::Prefilling;
		update_status_gauges();
		return 0;
	}

	slot.resumable.stats.prefill_ms = elapsed_ms(slot.resumable.prefill_t0, SteadyClock::now());
	slot.resumable.prefill_timing = false;
	if (eng_.opts_.dump_logits && !res.used_compact && batch_logits_.size() >= V)
		slot.resumable.stats.last_logits.assign(batch_logits_.begin(),
		                                        batch_logits_.begin() + V);

	if (slot.resumable.item.req.max_tokens == 0u) {
		save_slot_checkpoint(slot, slot.resumable.pos, false, 0u);
		finish_slot(sid, 0, "");
		return 0;
	}

	eng_.refresh_kv_pool_stats();
	TokenLogprob first_lp;
	const bool first_wants_lp =
		slot.resumable.item.req.include_logprobs && slot.resumable.item.on_logprob;
	const bool first_wants_scope = static_cast<bool>(slot.resumable.item.on_scope_token) &&
	                               slot.resumable.item.req.scope_plan &&
	                               ((slot.resumable.item.req.scope_plan->flags &
	                                 scope::kScopeCaptureTokenStats) != 0u);
	const bool first_need_lp = first_wants_lp || first_wants_scope;
	const int32_t first_tok =
		res.used_compact
			? sample_compact_row(batch_compact_rows_[0], slot.resumable.eff_opts,
	                                     slot.resumable.rng)
			: sample_request_token(batch_logits_.data(), V, slot.resumable.item.req,
	                                       slot.resumable.samp, slot.resumable.eff_opts,
	                                       slot.resumable.rng,
	                                       first_need_lp ? &first_lp : nullptr,
	                                       first_wants_scope ? 11u : 0u);
	ScopeStepTelemetry pf_telemetry;
	if (res.want_scope_cap && res.scope_plan) {
		if (res.is_accel) {
			scope::ScopeStepCapture merged_cap;
			topology_detail::merge_split_step_captures(
				res.primary_scope_cap, res.secondary_scope_cap, 0u, res.k_layers,
				res.k_layers, eng_.cfg_.n_layers, eng_.cfg_, merged_cap);
			finalize_scope_telemetry(eng_.secondary_.get(), res.scope_plan,
			                         std::move(merged_cap), pf_telemetry);
		} else {
			finalize_scope_telemetry(eng_.primary_.get(), res.scope_plan,
			                         std::move(res.primary_scope_cap), pf_telemetry);
		}
	}
	emit_token(slot, first_tok, first_need_lp ? &first_lp : nullptr,
	           res.want_scope_cap ? &pf_telemetry : nullptr);
	slot.resumable.cur_tok = first_tok;
	feed_copy_history(slot, &first_tok, 1u);
	if (slot.resumable.pred_cursor.initialized())
		slot.resumable.pred_cursor.on_standard_token(first_tok,
		                                             slot.resumable.stats.generated_ids);

	if (should_stop_slot(slot, first_tok, /*check_context=*/true)) {
		if (is_req_cancelled(slot.resumable.item.req))
			slot.resumable.stats.cancelled = true;
		else if (!slot.resumable.stats.stopped_by_sequence)
			save_slot_checkpoint(slot, slot.resumable.pos, false, 0u);
		finish_slot(sid, 0, "");
		return 0;
	}

	slot.state = SlotState::Decoding;
	slot.resumable.decode_t0 = SteadyClock::now();
	slot.resumable.decode_timing = true;
	update_status_gauges();
	return 0;
}

int DualGpuEngine::ExecState::submit(BatchSubmitItem item)
{
	if (!eng_.primary_)
		return -EINVAL;
	std::lock_guard<std::mutex> lk(queue_mu_);
	pending_.push_back(std::move(item));
	pending_slots_.fetch_add(1u, std::memory_order_relaxed);
	return 0;
}

void DualGpuEngine::ExecState::cancel_all()
{
	cancel_all_flag_.store(true, std::memory_order_release);
}

BatchRuntimeStatus DualGpuEngine::ExecState::status() const
{
	BatchRuntimeStatus st{};
	st.active_slots     = active_slots_.load(std::memory_order_relaxed);
	st.max_slots        = max_slots_;
	st.decoding_slots   = decoding_slots_.load(std::memory_order_relaxed);
	st.prefilling_slots = prefilling_slots_.load(std::memory_order_relaxed);
	st.pending_slots    = pending_slots_.load(std::memory_order_relaxed);
	st.spec_mode_active = spec_mode_active_.load(std::memory_order_relaxed);
	return st;
}

bool DualGpuEngine::ExecState::pending_empty() const
{
	std::lock_guard<std::mutex> lk(queue_mu_);
	return pending_.empty();
}

uint32_t DualGpuEngine::ExecState::count_active_slots() const
{
	uint32_t n = 0u;
	for (const auto &s : slots_) {
		if (s->state != SlotState::Empty)
			n++;
	}
	return n;
}

uint32_t DualGpuEngine::ExecState::count_uncommitted_prefill_blocks() const
{
	uint64_t reserved = 0u;
	for (const auto &s : slots_) {
		if (s->state != SlotState::Prefilling)
			continue;
		const uint32_t prompt_blks = KvBlockPool::blocks_for_tokens(
			static_cast<uint32_t>(s->resumable.item.req.prompt_ids.size()));
		const uint32_t done_blks = KvBlockPool::blocks_for_tokens(s->resumable.prompt_pos);
		if (prompt_blks > done_blks)
			reserved += static_cast<uint64_t>(prompt_blks - done_blks);
	}
	return static_cast<uint32_t>(std::min<uint64_t>(reserved, 0xFFFFFFFFull));
}

uint32_t DualGpuEngine::ExecState::count_shared_prefix_blocks(const int32_t *token_ids,
						       uint32_t max_tokens) const
{
	if (!token_ids || max_tokens < kKvBlockSize || !topology_)
		return 0u;
	const KvHolderSet kvh = topology_->kv_holders().batch_kv_holders();
	bool have = false;
	uint32_t min_active_shared = 0u;

	for (uint32_t i = 0u; i < kvh.count; ++i) {
		const ComputeBackend *be = kvh.holders[i];
		if (!be)
			continue;
		const KvPoolStats st = be->kv_pool_stats();
		if (st.total_blocks == 0u)
			continue;
		const uint32_t matched = be->count_matching_prefix_blocks(token_ids, max_tokens);
		/*
		 * Warm (refcount == 0) blocks are already included in avail_blocks() and
		 * decrement avail_blocks() when pinned; only Active (refcount >= 1) matching
		 * blocks are truly free to share without consuming avail_blocks(). Since at
		 * most st.warm_blocks of `matched` can be Warm, (matched - min(matched, warm))
		 * is a safe lower bound on zero-cost Active shared blocks and prevents
		 * preemption/resume thrashing on Warm blocks.
		 */
		const uint32_t active_lb =
			(matched > st.warm_blocks) ? (matched - st.warm_blocks) : 0u;
		min_active_shared = have ? std::min(min_active_shared, active_lb) : active_lb;
		have = true;
	}
	return have ? min_active_shared : 0u;
}

namespace
{

uint32_t min_total_kv_blocks_in(const KvHolderSet &kvh)
{
	uint32_t min_tot = 0u;
	for (uint32_t i = 0u; i < kvh.count; ++i) {
		if (!kvh.holders[i])
			continue;
		const KvPoolStats st = kvh.holders[i]->kv_pool_stats();
		if (st.total_blocks > 0u)
			min_tot = (min_tot > 0u) ? std::min(min_tot, st.total_blocks)
			                         : st.total_blocks;
	}
	return min_tot;
}

uint32_t min_max_kv_blocks_in(const KvHolderSet &kvh)
{
	uint32_t min_cap = 0u;
	for (uint32_t i = 0u; i < kvh.count; ++i) {
		if (!kvh.holders[i])
			continue;
		const KvPoolStats st = kvh.holders[i]->kv_pool_stats();
		if (st.total_blocks > 0u) {
			const uint32_t cap = std::max(st.total_blocks, st.max_blocks);
			min_cap = (min_cap > 0u) ? std::min(min_cap, cap) : cap;
		}
	}
	return min_cap;
}

uint32_t min_avail_kv_blocks_in(const KvHolderSet &kvh)
{
	bool have = false;
	uint32_t min_av = 0u;
	for (uint32_t i = 0u; i < kvh.count; ++i) {
		if (!kvh.holders[i])
			continue;
		const KvPoolStats st = kvh.holders[i]->kv_pool_stats();
		if (st.total_blocks > 0u) {
			const uint32_t av = st.free_blocks + st.warm_blocks;
			min_av = have ? std::min(min_av, av) : av;
			have = true;
		}
	}
	return have ? min_av : 0u;
}

} /* namespace */

uint32_t DualGpuEngine::ExecState::min_total_kv_blocks() const
{
	return topology_ ? min_total_kv_blocks_in(topology_->kv_holders()) : 0u;
}

uint32_t DualGpuEngine::ExecState::min_max_kv_blocks() const
{
	return topology_ ? min_max_kv_blocks_in(topology_->kv_holders()) : 0u;
}

uint32_t DualGpuEngine::ExecState::min_avail_kv_blocks() const
{
	return topology_ ? min_avail_kv_blocks_in(topology_->kv_holders()) : 0u;
}

uint32_t DualGpuEngine::ExecState::min_total_kv_blocks_for_batch() const
{
	return topology_ ? min_total_kv_blocks_in(topology_->kv_holders().batch_kv_holders()) : 0u;
}

uint32_t DualGpuEngine::ExecState::min_max_kv_blocks_for_batch() const
{
	return topology_ ? min_max_kv_blocks_in(topology_->kv_holders().batch_kv_holders()) : 0u;
}

uint32_t DualGpuEngine::ExecState::min_avail_kv_blocks_for_batch() const
{
	return topology_ ? min_avail_kv_blocks_in(topology_->kv_holders().batch_kv_holders()) : 0u;
}

bool DualGpuEngine::ExecState::has_work() const
{
	if (count_active_slots() > 0u || is_pd_active() || !preempted_.empty())
		return true;
	return !pending_empty();
}

bool DualGpuEngine::ExecState::is_solo_spec_ready(bool has_external_waiters, bool require_decoding) const
{
	if (eng_.opts_.mode != ExecMode::Speculative || count_active_slots() != 1u)
		return false;
	const auto &s0 = *slots_[0];
	const bool state_ok = require_decoding
				      ? (s0.state == SlotState::Decoding)
				      : (s0.state != SlotState::Empty);
	return state_ok && s0.speculative_eligible && !has_external_waiters &&
	       preempted_.empty() && pending_empty();
}

bool DualGpuEngine::ExecState::is_slot_hybrid(bool solo_spec) const
{
	const bool is_mtp_spec = (solo_spec && eng_.opts_.draft_mode == DraftMode::Mtp);
	return has_recurrent_state(eng_.cfg_) || has_per_slot_indexer_layers(eng_.cfg_) ||
	       eng_.cfg_.has_any_swa() || is_mtp_spec ||
	       (solo_spec && eng_.opts_.draft_mode == DraftMode::External &&
	        (has_recurrent_state(eng_.draft_cfg_) ||
	         has_per_slot_indexer_layers(eng_.draft_cfg_) || eng_.draft_cfg_.has_any_swa()));
}

bool DualGpuEngine::ExecState::should_stop_slot(const SlotCtx &slot, int32_t tok_id, bool check_context) const
{
	return eng_.tok_.is_eos(tok_id) ||
	       slot.resumable.stats.generated_tokens >= slot.resumable.item.req.max_tokens ||
	       (check_context && slot.resumable.pos >= eng_.effective_kv_seq_limit()) ||
	       slot.resumable.stats.stopped_by_sequence ||
	       is_req_cancelled(slot.resumable.item.req);
}

void DualGpuEngine::ExecState::update_status_gauges(bool has_external_waiters)
{
	uint32_t act = 0u, dec = 0u, pf = 0u;
	for (const auto &s : slots_) {
		if (s->state == SlotState::Prefilling || s->state == SlotState::RemotePrefilling) {
			act++;
			pf++;
		} else if (s->state == SlotState::Decoding) {
			act++;
			dec++;
		}
	}
	uint32_t q_cnt = 0u;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		q_cnt = static_cast<uint32_t>(pending_.size());
	}
	q_cnt += static_cast<uint32_t>(preempted_.size());

	active_slots_.store(act, std::memory_order_relaxed);
	decoding_slots_.store(dec, std::memory_order_relaxed);
	prefilling_slots_.store(pf, std::memory_order_relaxed);
	pending_slots_.store(q_cnt, std::memory_order_relaxed);
	const bool solo_spec = is_solo_spec_ready(has_external_waiters, /*require_decoding=*/false);
	const bool multislot_spec = !solo_spec && dec > 0u && has_multislot_spec_active();
	spec_mode_active_.store(solo_spec || multislot_spec, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(slot_meta_mu_);
		const uint32_t eff_ctx = eng_.effective_kv_seq_limit();
		for (uint32_t s = 0u; s < max_slots_; s++) {
			const auto &sl = *slots_[s];
			auto &st = slot_statuses_[s];
			st.id            = s;
			st.is_processing = (sl.state != SlotState::Empty);
			st.n_ctx         = eff_ctx;
			st.id_task = sl.resumable.id_task;
			st.n_past = sl.resumable.pos;
			st.n_decoded = sl.resumable.stats.generated_tokens;
			st.has_snapshot  = (retained_snapshots_[s] != nullptr);
			st.snapshot_tokens =
				retained_snapshots_[s]
					? static_cast<uint32_t>(retained_snapshots_[s]->tokens.size())
					: 0u;
		}
	}
	eng_.refresh_kv_pool_stats();
}

void DualGpuEngine::ExecState::disable_spec_history_mode(SlotCtx &slot)
{
	if (slot.target_zero_replay && eng_.primary_) {
		if (eng_.primary_->bind_thread() == 0)
			(void)eng_.primary_->set_recurrent_history_mode(false, 0u);
		slot.target_zero_replay = false;
	}
	if (slot.draft_zero_replay && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->set_recurrent_history_mode(false, 0u);
		slot.draft_zero_replay = false;
	}
	if (slot.sidecar_taps && eng_.primary_ && eng_.spec_drafter_) {
		(void)eng_.spec_drafter_->disarm_slot0_taps(*eng_.primary_);
		slot.sidecar_taps = false;
	}
}

/*
 * The prompt-copy lookup serves the drafters whose own state does not depend on the width of the verify pass (MTP,
 * DFlash2); an external draft model always verifies exactly its own drafts.
 */
bool DualGpuEngine::ExecState::hybrid_copy_enabled(const SlotCtx &slot) const
{
	if (eng_.opts_.mode != ExecMode::Speculative)
		return false;
	if (eng_.opts_.draft_mode == DraftMode::Ngram)
		return true;
	return slot.speculative_eligible && slot.id == 0u &&
	       eng_.opts_.draft_mode != DraftMode::External &&
	       eng_.opts_.hybrid_draft.enable_prompt_copy;
}

void DualGpuEngine::ExecState::feed_copy_history(SlotCtx &slot, const int32_t *tokens, size_t count)
{
	if (hybrid_copy_enabled(slot) ||
	    (eng_.opts_.mode == ExecMode::LayerSplit && eng_.opts_.layer_split_pipeline &&
	     !eng_.cfg_.is_inkling2()))
		slot.resumable.copy_matcher.append_tokens(tokens, count);
}

/* Starts sidecar tap capture (DFlash2/EAGLE-3) for a solo speculative slot; without taps the slot decodes plainly. */
void DualGpuEngine::ExecState::arm_sidecar_taps(SlotCtx &slot)
{
	slot.sidecar_taps = false;
	if (eng_.spec_drafter_ &&
	    eng_.spec_drafter_->arm_slot0_taps(*eng_.primary_, eng_.sidecar_tap_layers_) == 0) {
		slot.sidecar_taps = true;
		return;
	}
	slot.speculative_eligible = false;
}

void DualGpuEngine::ExecState::transition_slot0_from_spec(SlotCtx &slot)
{
	if (!slot.speculative_eligible)
		return;
	disable_spec_history_mode(slot);
	if (eng_.opts_.mode == ExecMode::Speculative &&
	    eng_.opts_.draft_mode == DraftMode::External && eng_.secondary_ &&
	    eng_.secondary_->bind_thread() == 0) {
		eng_.secondary_->reset_slot(0u);
	}
	slot.speculative_eligible = false;
	spec_mode_active_.store(false, std::memory_order_relaxed);
}

ComputeBackend *DualGpuEngine::ExecState::head_backend_for_step(bool is_prefill) const
{
	return topology_ ? topology_->head_backend_for_step(is_prefill) : eng_.primary_.get();
}

void DualGpuEngine::ExecState::finalize_scope_telemetry(ComputeBackend *head_backend,
							const scope::ScopePlan *plan,
							scope::ScopeStepCapture &&cap,
							ScopeStepTelemetry &out)
{
	out = ScopeStepTelemetry{};
	out.step = std::move(cap);
	if (!plan || !head_backend)
		return;
	if ((plan->flags & scope::kScopeCaptureLens) == 0u || plan->lens_layers.empty())
		return;
	if (head_backend->bind_thread() != 0)
		return;
	const auto jlens = eng_.active_jlens();
	const scope::LoadedJlens *active_jl =
		(jlens && jlens->loaded() &&
		 jlens->n_layers == scope_depth_count(eng_.cfg_) &&
		 jlens->d_model == eng_.cfg_.d_model)
			? jlens.get()
			: nullptr;
	(void)scope::compute_step_lens_rows(
		*head_backend, eng_.cfg_.d_model, eng_.cfg_.residual_dim(), eng_.cfg_.vocab_size,
		*plan, out.step, active_jl, out.lens_active, out.lens_logit, out.lens_is_jlens);
}

void DualGpuEngine::ExecState::emit_token(SlotCtx &slot,
					  int32_t tok_id,
					  const TokenLogprob *lp,
					  ScopeStepTelemetry *telemetry)
{
	slot.resumable.stats.generated_ids.push_back(tok_id);
	slot.resumable.stats.generated_tokens++;
	if (slot.resumable.samp.penalties_active) {
		slot.resumable.samp.gen_counts[tok_id]++;
		if (slot.resumable.samp.penalties.needs_history()) {
			slot.resumable.samp.recent_tokens.push_back(tok_id);
			if (slot.resumable.samp.recent_tokens.size() >
			    static_cast<size_t>(kMaxRepeatWindow)) {
				const size_t excess = slot.resumable.samp.recent_tokens.size() -
				                      static_cast<size_t>(kMaxRepeatWindow);
				slot.resumable.samp.recent_tokens.erase(
					slot.resumable.samp.recent_tokens.begin(),
					slot.resumable.samp.recent_tokens.begin() +
						static_cast<ptrdiff_t>(excess));
			}
		}
	}

	std::string piece = eng_.tok_.decode_token(tok_id);
	const bool is_eos       = tok_id >= 0 && eng_.tok_.is_eos(tok_id);
	const bool report_lp = slot.resumable.item.req.include_logprobs &&
	                       slot.resumable.item.on_logprob && !is_eos;
	const bool report_scope = static_cast<bool>(slot.resumable.item.on_scope_token) && !is_eos;
	const uint32_t n_depth  = scope_depth_count(eng_.cfg_);

	auto make_client_lp = [&]() -> TokenLogprob {
		TokenLogprob trimmed = *lp;
		if (trimmed.top.size() > slot.resumable.item.req.top_logprobs)
			trimmed.top.resize(slot.resumable.item.req.top_logprobs);
		return trimmed;
	};

	if (slot.resumable.stop_filter.active()) {
		if (is_eos)
			return;
		if (report_lp || report_scope) {
			SlotSampling &s = slot.resumable.samp;
			const size_t t_start = s.text_bytes;
			const size_t t_end   = s.text_bytes + piece.size();
			if (report_lp && lp)
				s.pending.push_back({t_start, t_end, make_client_lp()});
			if (report_scope)
				s.scope_pending.push_back(
					{t_start, t_end, build_scope_token_event(tok_id, piece, n_depth, lp, telemetry)});
			s.text_bytes = t_end;
		}
		std::string safe = slot.resumable.stop_filter.feed(piece);
		if (report_lp || report_scope) {
			slot.resumable.samp.released_bytes += safe.size();
			if (report_lp)
				release_logprobs(slot.resumable.samp,
				                 slot.resumable.item.on_logprob,
				                 /*include_partial=*/false);
			if (report_scope)
				release_scope_events(slot.resumable.samp,
				                     slot.resumable.item.on_scope_token,
				                     /*include_partial=*/false);
			if (slot.resumable.stop_filter.stopped()) {
				if (report_lp) {
					release_logprobs(slot.resumable.samp,
					                 slot.resumable.item.on_logprob,
					                 /*include_partial=*/true);
					slot.resumable.samp.pending.clear();
				}
				if (report_scope) {
					release_scope_events(slot.resumable.samp,
					                     slot.resumable.item.on_scope_token,
					                     /*include_partial=*/true);
					slot.resumable.samp.scope_pending.clear();
				}
			}
		}
		if (!safe.empty() && slot.resumable.item.on_token)
			slot.resumable.item.on_token(tok_id, safe);
		if (slot.resumable.stop_filter.stopped()) {
			slot.resumable.stats.stopped_by_sequence = true;
			slot.resumable.stats.matched_stop =
				slot.resumable.stop_filter.matched_stop();
		}
	} else {
		if (report_lp && lp)
			slot.resumable.item.on_logprob(tok_id, make_client_lp());
		if (report_scope) {
			scope::ScopeTokenEvent ev = build_scope_token_event(tok_id, piece, n_depth, lp, telemetry);
			ev.index = slot.resumable.samp.scope_token_idx++;
			slot.resumable.item.on_scope_token(ev);
		}
		if (slot.resumable.item.on_token)
			slot.resumable.item.on_token(tok_id, piece);
	}
}

void DualGpuEngine::ExecState::save_slot_checkpoint(SlotCtx &slot,
					     uint32_t seq_n,
					     bool include_secondary,
					     size_t mtp_h_offset)
{
	if (topology_ && !topology_->discard_lookahead_for_checkpoint(slot.id))
		return;
	if (!eng_.prefix_cache_ || !eng_.prefix_cache_->enabled() ||
	    (slot.resumable.item.req.scope_plan &&
	     slot.resumable.item.req.scope_plan->isolates_prefix_cache()) ||
	    seq_n == 0u || seq_n >= eng_.opts_.context_len ||
	    slot.resumable.processed.size() < seq_n)
		return;

	StateSnapshot ps, ss;
	const bool spec_slot0 = (eng_.opts_.mode == ExecMode::Speculative && include_secondary && slot.id == 0u);
	const bool is_mtp     = (spec_slot0 && eng_.opts_.draft_mode == DraftMode::Mtp);
	/*
	 * With draft_gpu == target_gpu the MTP block lives on the target backend: its KV rows and the boundary hidden
	 * state ride in the primary snapshot and there is no secondary one.
	 */
	const bool mtp_on_target = (is_mtp && eng_.same_gpu_spec_);
	const uint32_t mtp_n     = is_mtp ? (seq_n - 1u) : 0u;
	ComputeBackend *owner = decode_state_backend();
	if (!owner || owner->bind_thread() != 0 ||
	    owner->capture_state_snapshot_slot(slot.id, seq_n, mtp_on_target ? mtp_n : 0u, ps) !=
	            0 ||
	    ps.empty())
		return;
	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() != 0 ||
		    eng_.secondary_->capture_state_snapshot_slot(slot.id, seq_n, 0u, ss) != 0 ||
		    ss.empty())
			return;
	} else if (spec_slot0 && eng_.opts_.draft_mode != DraftMode::DFlash2 &&
	           eng_.opts_.draft_mode != DraftMode::Eagle3 &&
	           (eng_.secondary_ || mtp_on_target)) {
		if (!mtp_on_target &&
		    (eng_.secondary_->bind_thread() != 0 ||
		     eng_.secondary_->capture_state_snapshot_slot(0u, is_mtp ? 0u : seq_n, mtp_n, ss) != 0 ||
		     ss.empty()))
			return;
		if (is_mtp) {
			if (!slot.mtp_has_prev_h || !eng_.shared_)
				return;
			struct macrdna_metal_buf_info bi{};
			const size_t h_row_bytes =
				static_cast<size_t>(eng_.cfg_.mtp_hidden_dim()) *
				(eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (macrdna_metal_buf_get_info(eng_.shared_, &bi) != 0 ||
			    !bi.cpu_ptr || mtp_h_offset > bi.size ||
			    bi.size - mtp_h_offset < h_row_bytes)
				return;
			if (eng_.primary_->kind() == BackendKind::Metal &&
			    eng_.draft_backend()->kind() == BackendKind::Metal &&
			    !bi.is_zero_copy) {
				if (macrdna_metal_buf_sync_to_r9700(eng_.shared_, mtp_h_offset, h_row_bytes) != 0)
					return;
			}
			const auto *src = static_cast<const uint8_t *>(bi.cpu_ptr) + mtp_h_offset;
			(mtp_on_target ? ps : ss).mtp_boundary_h.assign(src, src + h_row_bytes);
		}
	}

	std::vector<int32_t> key(slot.resumable.processed.begin(),
	                         slot.resumable.processed.begin() + seq_n);
	std::shared_ptr<const PrefixCacheEntry> stored;
	if (eng_.prefix_cache_->insert(std::move(key), std::move(ps), std::move(ss), &stored)) {
		uint32_t created = 0u;
		if (seq_n > slot.resumable.stats.cached_prompt_tokens)
			created = seq_n - slot.resumable.stats.cached_prompt_tokens;
		slot.resumable.stats.cache_created_tokens =
			std::max(slot.resumable.stats.cache_created_tokens, created);
		if (stored && slot.id < retained_snapshots_.size()) {
			std::lock_guard<std::mutex> lk(slot_meta_mu_);
			retained_snapshots_[slot.id] = std::move(stored);
			slot_statuses_[slot.id].has_snapshot = true;
			slot_statuses_[slot.id].snapshot_tokens =
				static_cast<uint32_t>(retained_snapshots_[slot.id]->tokens.size());
		}
	}
}

void DualGpuEngine::ExecState::finish_slot(uint32_t slot_id, int rc, const std::string &err_msg)
{
	std::string rb_err;
	int final_rc = rc;
	if (topology_) {
		const int rb_rc = topology_->discard_lookahead_for_finish(slot_id, &rb_err);
		if (rb_rc != 0 && final_rc == 0)
			final_rc = rb_rc;
	}
	auto &slot = *slots_[slot_id];
	if (slot.state == SlotState::Empty)
		return;

	if (slot.resumable.decode_timing) {
		slot.resumable.stats.decode_ms =
			elapsed_ms(slot.resumable.decode_t0, SteadyClock::now());
		slot.resumable.decode_timing = false;
	} else if (slot.resumable.prefill_timing) {
		slot.resumable.stats.prefill_ms =
			elapsed_ms(slot.resumable.prefill_t0, SteadyClock::now());
		slot.resumable.prefill_timing = false;
	}

	if (slot_id == 0u)
		disable_spec_history_mode(slot);

	if (final_rc == 0 && slot.resumable.stop_filter.active() &&
	    !slot.resumable.stop_filter.stopped() && !slot.resumable.stats.cancelled)
		emit_stop_tail(slot.resumable.stop_filter, slot.resumable.samp,
		               slot.resumable.item);
	if (slot.resumable.stats.stopped_by_sequence)
		slot.resumable.stats.cancelled = false;

	if (slot.resumable.pred_cursor.initialized()) {
		const PredictionStats pstats = slot.resumable.pred_cursor.stats();
		slot.resumable.stats.accepted_prediction_tokens = pstats.accepted_tokens;
		slot.resumable.stats.rejected_prediction_tokens = pstats.rejected_tokens;
	}

	auto cb = std::move(slot.resumable.item.on_done);
	RunStats final_stats = std::move(slot.resumable.stats);

	/* Immediately reclaim paged KV blocks so they return to Free/Warm without delay */
	if (topology_) {
		const KvHolderSet kvh = topology_->kv_holders().batch_kv_holders();
		for (uint32_t i = 0u; i < kvh.count; ++i) {
			if (kvh.holders[i] && kvh.holders[i]->bind_thread() == 0)
				kvh.holders[i]->reset_slot(slot_id);
		}
		if (eng_.opts_.mode == ExecMode::Speculative && slot_id == 0u && eng_.secondary_ &&
		    eng_.secondary_->bind_thread() == 0) {
			eng_.secondary_->reset_slot(0u);
		}
	}

	eng_.release_request_loras(slot.resumable.item.resolved_loras);
	slot.clear();
	eng_.sweep_draining_loras();
	maybe_prefetch_preempted();
	update_status_gauges();

	if (cb)
		cb(final_rc, final_stats, (final_rc != rc && !rb_err.empty()) ? rb_err : err_msg);
}

void DualGpuEngine::ExecState::sweep_cancelled()
{
	std::deque<BatchSubmitItem> dropped;
	bool global_cancel = false;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		global_cancel = cancel_all_flag_.exchange(false, std::memory_order_acq_rel);
		if (global_cancel) {
			dropped.swap(pending_);
		} else if (!pending_.empty()) {
			auto it = pending_.begin();
			while (it != pending_.end()) {
				if (is_req_cancelled(it->req)) {
					dropped.push_back(std::move(*it));
					it = pending_.erase(it);
				} else {
					++it;
				}
			}
		}
	}

	std::vector<std::unique_ptr<PreemptedSlot>> dropped_preempted;
	auto pit = preempted_.begin();
	while (pit != preempted_.end()) {
		auto &p = **pit;
		if (global_cancel || is_req_cancelled(p.resumable.item.req)) {
			dropped_preempted.push_back(std::move(*pit));
			pit = preempted_.erase(pit);
		} else {
			++pit;
		}
	}

	for (uint32_t s = 0u; s < max_slots_; s++) {
		auto &slot = *slots_[s];
		if (slot.state == SlotState::Empty)
			continue;
		if (global_cancel || is_req_cancelled(slot.resumable.item.req)) {
			slot.resumable.stats.cancelled = true;
			if (slot.state == SlotState::RemotePrefilling && topology_ &&
			    topology_->pd_job_active() && topology_->pd_job_slot_id() == s) {
				topology_->cancel_pd_job();
			} else {
				finish_slot(s, 0, "");
			}
		}
	}

	if (!dropped_preempted.empty() || !dropped.empty())
		update_status_gauges();

	for (auto &p : dropped_preempted) {
		if (p->swap_handle != 0u && eng_.kv_swap_store_) {
			eng_.kv_swap_store_->remove(p->swap_handle);
			p->swap_handle = 0u;
		}
		if (p->resumable.decode_timing) {
			p->resumable.stats.decode_ms =
				elapsed_ms(p->resumable.decode_t0, SteadyClock::now());
			p->resumable.decode_timing = false;
		} else if (p->resumable.prefill_timing) {
			p->resumable.stats.prefill_ms =
				elapsed_ms(p->resumable.prefill_t0, SteadyClock::now());
			p->resumable.prefill_timing = false;
		}
		p->resumable.stats.cancelled = true;
		eng_.release_request_loras(p->resumable.item.resolved_loras);
		if (p->resumable.item.on_done)
			p->resumable.item.on_done(0, p->resumable.stats, "");
	}
	if (!dropped_preempted.empty())
		maybe_prefetch_preempted();

	for (auto &it : dropped) {
		RunStats st{};
		st.prompt_tokens = static_cast<uint32_t>(it.req.prompt_ids.size());
		st.cancelled = true;
		eng_.release_request_loras(it.resolved_loras);
		if (it.on_done)
			it.on_done(0, st, "");
	}
}

void DualGpuEngine::ExecState::commit_slot_kv_blocks(uint32_t slot_id,
					      const int32_t *tokens,
					      uint32_t pos_start,
					      uint32_t n_tokens,
					      bool include_ext_draft)
{
	if (!tokens || n_tokens == 0u)
		return;
	if (slot_id < slots_.size() && slots_[slot_id] &&
	    slots_[slot_id]->resumable.item.req.scope_plan &&
	    slots_[slot_id]->resumable.item.req.scope_plan->isolates_prefix_cache())
		return;
	const KvHolderSet &kvh = topology_->kv_holders();
	ComputeBackend *owner = kvh.decode_owner;
	if (owner && owner->bind_thread() == 0)
		(void)owner->commit_full_kv_blocks(slot_id, tokens, pos_start, n_tokens);
	if (kvh.dual_layer_split && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->commit_full_kv_blocks(slot_id, tokens, pos_start, n_tokens);
	} else if (include_ext_draft && slot_id == 0u && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->commit_full_kv_blocks(0u, tokens, pos_start, n_tokens);
	}
}

uint32_t DualGpuEngine::ExecState::try_restore_slot_prefix(SlotCtx &slot, bool solo_spec, bool record_miss)
{
	slot.pd_prefix_entry.reset();
	if (slot.resumable.item.req.scope_plan &&
	    slot.resumable.item.req.scope_plan->isolates_prefix_cache())
		return 0u;

	ComputeBackend *owner = decode_state_backend();
	if (!owner)
		return 0u;

	const auto &prompt_ids = prefix_keys(slot.resumable.item.req);
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const bool is_mtp_spec = (solo_spec && eng_.opts_.draft_mode == DraftMode::Mtp);
	/* With draft_gpu == target_gpu the MTP rows and the boundary hidden state live in the primary snapshot. */
	const bool mtp_on_target = (is_mtp_spec && eng_.same_gpu_spec_);
	const bool is_hybrid   = is_slot_hybrid(solo_spec);
	const bool sec_is_ls   = (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	const bool sec_is_ext  = (solo_spec && eng_.opts_.draft_mode == DraftMode::External &&
				  eng_.secondary_ != nullptr);
	const bool require_sec = sec_is_ls || (solo_spec && eng_.secondary_ != nullptr);
	const PrefixEntryNeeds needs = mtp_on_target ? PrefixEntryNeeds::MtpPrimary
				       : (require_sec ? PrefixEntryNeeds::Secondary : PrefixEntryNeeds::Primary);
	const uint32_t sec_sid = sec_is_ext ? 0u : slot.id;
	const bool pri_has_kv = (owner->kv_pool_stats().total_blocks > 0u);
	const bool sec_has_kv  = ((sec_is_ls || sec_is_ext) &&
				  eng_.secondary_->kv_pool_stats().total_blocks > 0u);
	const size_t expected_h_row_bytes =
		static_cast<size_t>(eng_.cfg_.mtp_hidden_dim()) *
		(eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t));

	/* Soft affinity: inspect this slot's retained snapshot up front so both the
	 * CoW upgrade threshold check and RAM lookup can consider it consistently. */
	std::shared_ptr<const PrefixCacheEntry> retained_snap;
	uint32_t retained_match_len = 0u;
	if (slot.resumable.item.req.preferred_slot == static_cast<int32_t>(slot.id) &&
	    slot.id < retained_snapshots_.size() && prompt_ids.size() > 1u) {
		std::shared_ptr<const PrefixCacheEntry> slot_snap;
		{
			std::lock_guard<std::mutex> lk(slot_meta_mu_);
			slot_snap = retained_snapshots_[slot.id];
		}
		if (slot_snap && !slot_snap->tokens.empty()) {
			const StateSnapshot &slot_boundary =
				mtp_on_target ? slot_snap->primary_snap : slot_snap->secondary_snap;
			const bool meets_sec = !require_sec || !slot_snap->secondary_snap.empty();
			const bool meets_mtp =
				!is_mtp_spec ||
				slot_boundary.mtp_boundary_h.size() == expected_h_row_bytes;
			if (meets_sec && meets_mtp) {
				const size_t max_u = prompt_ids.size() - 1u;
				size_t match_n = 0u;
				if (is_hybrid) {
					if (slot_snap->tokens.size() <= max_u &&
					    std::equal(slot_snap->tokens.begin(),
					               slot_snap->tokens.end(),
					               prompt_ids.begin()))
						match_n = slot_snap->tokens.size();
				} else {
					const size_t lim = std::min(slot_snap->tokens.size(), max_u);
					while (match_n < lim &&
					       slot_snap->tokens[match_n] == prompt_ids[match_n])
						match_n++;
				}
				if (match_n > 0u) {
					retained_snap      = std::move(slot_snap);
					retained_match_len = static_cast<uint32_t>(match_n);
				}
			}
		}
	}

	/*
	 * 1. Pure-attention models: attempt zero-copy 0 ms in-VRAM CoW prefix block
	 *    pinning first (works even when host-RAM PrefixCache is disabled).
	 */
	uint32_t vram_matched_kv  = 0u;
	uint32_t vram_pinned_pri  = 0u;
	uint32_t vram_pinned_sec  = 0u;
	if (!is_hybrid && prompt_len > kKvBlockSize && (pri_has_kv || sec_has_kv)) {
		const uint32_t max_match = prompt_len - 1u;
		uint32_t matched_pri = 0u;
		uint32_t matched_sec = 0u;
		if (pri_has_kv && owner->bind_thread() == 0)
			(void)owner->match_and_pin_prefix_blocks(slot.id, prompt_ids.data(),
			                                         max_match, matched_pri);
		if (sec_has_kv) {
			const uint32_t sec_limit = pri_has_kv ? matched_pri : max_match;
			if (sec_limit >= kKvBlockSize && eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->match_and_pin_prefix_blocks(
					sec_sid, prompt_ids.data(), sec_limit, matched_sec);
		}
		uint32_t matched_kv = 0u;
		if (pri_has_kv && sec_has_kv) {
			matched_kv = std::min(matched_pri, matched_sec);
			if (matched_pri > matched_kv && owner->bind_thread() == 0)
				owner->truncate_slot_kv_blocks(slot.id,
				                               matched_kv >> kKvBlockShift);
			if (matched_sec > matched_kv && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->truncate_slot_kv_blocks(sec_sid, matched_kv >> kKvBlockShift);
		} else if (pri_has_kv) {
			matched_kv = matched_pri;
		} else {
			matched_kv = matched_sec;
		}
		const PreparedVision *pv_pref = slot.resumable.item.vision.get();
		const uint32_t snapped_kv =
			snap_prefix_to_bidir_boundary(pv_pref, matched_kv, /*block_align=*/true);
		if (snapped_kv < matched_kv) {
			matched_kv = snapped_kv;
			if (pri_has_kv && owner->bind_thread() == 0)
				owner->truncate_slot_kv_blocks(slot.id,
				                               matched_kv >> kKvBlockShift);
			if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->truncate_slot_kv_blocks(
					sec_sid, matched_kv >> kKvBlockShift);
		}
		if (matched_kv > 0u) {
			uint32_t cached_peek =
				(eng_.prefix_cache_ && eng_.prefix_cache_->enabled())
					? eng_.prefix_cache_->peek_best_match_len(prompt_ids, false, needs)
					: 0u;
			if (retained_match_len > cached_peek)
				cached_peek = retained_match_len;
			cached_peek = snap_prefix_to_bidir_boundary(pv_pref, cached_peek,
			                                            /*block_align=*/false);
			if (cached_peek < matched_kv + kKvBlockSize) {
				slot.resumable.stats.prefix_cache_hit = true;
				slot.resumable.stats.cached_prompt_tokens = matched_kv;
				return matched_kv;
			}
			/* A meaningfully longer (>= 1 KV block) RAM/SSD/retained snapshot exists: keep
			 * these pinned VRAM blocks so restore_state_snapshot_slot skips re-copying them,
			 * and fall back to matched_kv if the snapshot disappears or fails. */
			vram_matched_kv = matched_kv;
			vram_pinned_pri = pri_has_kv ? matched_kv : 0u;
			vram_pinned_sec = sec_has_kv ? matched_kv : 0u;
		}
	}

	/* 2. Host-RAM / Persistent SSD PrefixCache lookup (plus optional retained slot snapshot) */
	const bool pc_enabled = (eng_.prefix_cache_ && eng_.prefix_cache_->enabled());
	PrefixSelectionResult sel{};
	if (pc_enabled) {
		const PrefixSelectionInputs sel_in{
			vram_matched_kv,
			retained_snap,
			retained_match_len,
			&bidir_snap_fn,
			slot.resumable.item.vision.get(),
		};
		sel = eng_.prefix_cache_->select_best_candidate(prompt_ids, is_hybrid, needs,
		                                                sel_in);
	} else {
		uint32_t eff_retained = 0u;
		if (retained_snap && retained_match_len > 0u && prompt_ids.size() > 1u)
			eff_retained = bidir_snap_fn(slot.resumable.item.vision.get(),
			                             retained_match_len, is_hybrid);
		if (eff_retained > vram_matched_kv) {
			sel.source = PrefixCandidateSource::Retained;
			sel.entry = std::move(retained_snap);
			sel.match_len = eff_retained;
		} else if (vram_matched_kv > 0u) {
			sel.source = PrefixCandidateSource::VramCow;
			sel.match_len = vram_matched_kv;
		}
	}

	if (sel.source == PrefixCandidateSource::VramCow) {
		slot.resumable.stats.prefix_cache_hit = true;
		slot.resumable.stats.cached_prompt_tokens = sel.match_len;
		return sel.match_len;
	}
	if (sel.source == PrefixCandidateSource::None || !sel.entry || sel.match_len == 0u) {
		if (record_miss && pc_enabled)
			eng_.prefix_cache_->record_miss();
		return 0u;
	}

	std::shared_ptr<const PrefixCacheEntry> hit = std::move(sel.entry);
	const uint32_t cached_len = sel.match_len;

	const StateSnapshot &boundary_snap = mtp_on_target ? hit->primary_snap : hit->secondary_snap;
	if ((require_sec && hit->secondary_snap.empty()) ||
	    (is_mtp_spec && boundary_snap.mtp_boundary_h.size() != expected_h_row_bytes)) {
		if (vram_matched_kv > 0u) {
			slot.resumable.stats.prefix_cache_hit = true;
			slot.resumable.stats.cached_prompt_tokens = vram_matched_kv;
			return vram_matched_kv;
		}
		if (record_miss && pc_enabled)
			eng_.prefix_cache_->record_miss();
		return 0u;
	}

	/*
	 * Pin any warm/active full 16-token KV blocks up to (cached_len & ~15) so
	 * restore_state_snapshot_slot skips copying them (pure-attention longer-match
	 * upgrades reuse vram_pinned_pri / vram_pinned_sec directly).
	 */
	const uint32_t full_limit = cached_len & ~(kKvBlockSize - 1u);
	uint32_t pinned_pri = vram_pinned_pri;
	uint32_t pinned_sec = vram_pinned_sec;
	if (is_hybrid && full_limit > 0u) {
		if (pri_has_kv && owner->bind_thread() == 0)
			(void)owner->match_and_pin_prefix_blocks(slot.id, prompt_ids.data(),
			                                         full_limit, pinned_pri);
		if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->match_and_pin_prefix_blocks(
				sec_sid, prompt_ids.data(), full_limit, pinned_sec);
	}

	auto restore_once = [&]() -> int {
		int rc = owner->bind_thread();
		if (rc == 0) {
			rc = owner->restore_state_snapshot_slot(
				slot.id, hit->primary_snap, cached_len,
				pri_has_kv ? (pinned_pri >> kKvBlockShift) : 0u);
		}
		if (rc == 0 && sec_is_ls) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0) {
				rc = eng_.secondary_->restore_state_snapshot_slot(
					slot.id, hit->secondary_snap, cached_len,
					sec_has_kv ? (pinned_sec >> kKvBlockShift) : 0u);
			}
		} else if (rc == 0 && solo_spec && eng_.secondary_) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0) {
				rc = eng_.secondary_->restore_state_snapshot_slot(
					0u, hit->secondary_snap, cached_len,
					sec_has_kv ? (pinned_sec >> kKvBlockShift) : 0u);
			}
		}
		return rc;
	};

	int rrc = restore_once();
	if (rrc == -ENOSPC) {
		if (pri_has_kv && owner->bind_thread() == 0)
			owner->truncate_slot_kv_blocks(slot.id, pinned_pri >> kKvBlockShift);
		if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->truncate_slot_kv_blocks(sec_sid,
			                                         pinned_sec >> kKvBlockShift);
		const uint32_t need_blks = KvBlockPool::blocks_for_tokens(cached_len);
		const uint32_t pinned_min =
			(pri_has_kv && sec_has_kv)
				? std::min(pinned_pri >> kKvBlockShift, pinned_sec >> kKvBlockShift)
				: (pri_has_kv ? (pinned_pri >> kKvBlockShift)
		                              : (sec_has_kv ? (pinned_sec >> kKvBlockShift) : 0u));
		const uint32_t unpinned = (need_blks > pinned_min) ? (need_blks - pinned_min) : 1u;
		const uint32_t avail_blks =
			solo_spec ? min_avail_kv_blocks() : min_avail_kv_blocks_for_batch();
		const uint32_t deficit = (unpinned > avail_blks) ? (unpinned - avail_blks) : 1u;
		if (try_grow_kv_pool(deficit) == 0)
			rrc = restore_once();
	}
	if (rrc == 0 && is_mtp_spec && eng_.shared_) {
		struct macrdna_metal_buf_info bi{};
		rrc = macrdna_metal_buf_get_info(eng_.shared_, &bi);
		if (rrc == 0 && (!bi.cpu_ptr || bi.size < expected_h_row_bytes))
			rrc = -EIO;
		if (rrc == 0) {
			std::memcpy(bi.cpu_ptr, boundary_snap.mtp_boundary_h.data(), expected_h_row_bytes);
			rrc = topology_detail::sync_shared_direction(eng_.shared_, BackendKind::Cpu,
			                                             eng_.draft_backend()->kind(),
			                                             0u, expected_h_row_bytes);
		}
		if (rrc == 0)
			slot.mtp_has_prev_h = true;
	}

	if (rrc != 0) {
		if (vram_matched_kv > 0u && !is_hybrid) {
			/* Pinned CoW blocks below vram_matched_kv were never modified by restore;
			 * release only newly allocated blocks above them and preserve the VRAM hit. */
			const uint32_t keep_blks = vram_matched_kv >> kKvBlockShift;
			if (pri_has_kv && owner->bind_thread() == 0)
				owner->truncate_slot_kv_blocks(slot.id, keep_blks);
			if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->truncate_slot_kv_blocks(sec_sid, keep_blks);
			slot.resumable.stats.prefix_cache_hit = true;
			slot.resumable.stats.cached_prompt_tokens = vram_matched_kv;
			return vram_matched_kv;
		}
		/* Roll back any pinned/partial blocks cleanly (e.g. on -ENOSPC) */
		if (owner->bind_thread() == 0)
			owner->reset_slot(slot.id);
		if (sec_is_ls && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(slot.id);
		else if (solo_spec && eng_.secondary_ && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
		if (record_miss && pc_enabled)
			eng_.prefix_cache_->record_miss();
		return 0u;
	}

	/* Seal newly restored full blocks so subsequent slots can share them via CoW */
	if (full_limit > 0u) {
		if (pri_has_kv && full_limit > pinned_pri && owner->bind_thread() == 0)
			(void)owner->commit_full_kv_blocks(slot.id, prompt_ids.data(), pinned_pri,
			                                   full_limit - pinned_pri);
		if (sec_has_kv && full_limit > pinned_sec && eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->commit_full_kv_blocks(
				sec_sid, prompt_ids.data(), pinned_sec, full_limit - pinned_sec);
	}

	if (is_disagg_mode())
		slot.pd_prefix_entry = hit;
	if (pc_enabled)
		eng_.prefix_cache_->record_hit(hit, cached_len);
	slot.resumable.stats.prefix_cache_hit = true;
	slot.resumable.stats.cached_prompt_tokens = cached_len;
	return cached_len;
}

uint32_t DualGpuEngine::ExecState::pick_victim_slot(bool require_has_blocks) const
{
	auto select = [&](bool skip_slot0) -> uint32_t {
		uint32_t best = UINT32_MAX;
		for (uint32_t s = 0u; s < max_slots_; s++) {
			if (skip_slot0 && s == 0u)
				continue;
			const auto &sl = *slots_[s];
			if (sl.state == SlotState::Empty || sl.state == SlotState::RemotePrefilling)
				continue;
			if (require_has_blocks && sl.resumable.pos == 0u)
				continue;
			if (best == UINT32_MAX) {
				best = s;
				continue;
			}
			const auto &cur = *slots_[best];
			const bool sl_pf  = (sl.state == SlotState::Prefilling);
			const bool cur_pf = (cur.state == SlotState::Prefilling);
			if (sl_pf != cur_pf) {
				if (sl_pf)
					best = s;
			} else if (sl.resumable.stats.generated_tokens !=
			           cur.resumable.stats.generated_tokens) {
				if (sl.resumable.stats.generated_tokens <
				    cur.resumable.stats.generated_tokens)
					best = s;
			} else if (s > best) {
				best = s;
			}
		}
		return best;
	};

	uint32_t v = select(/*skip_slot0=*/true);
	if (v != UINT32_MAX)
		return v;
	return select(/*skip_slot0=*/false);
}

int DualGpuEngine::ExecState::try_grow_kv_pool(uint32_t deficit_blocks)
{
	const KvHolderSet kvh = topology_ ? topology_->kv_holders() : KvHolderSet{};
	const bool dual_ls = kvh.dual_layer_split;
	ComputeBackend *pri = kvh.decode_owner;
	if (!pri)
		return -ENOTSUP;

	const KvPoolStats ps = pri->kv_pool_stats();
	const KvPoolStats ss = dual_ls ? eng_.secondary_->kv_pool_stats() : KvPoolStats{};
	const bool pri_has_kv = (ps.total_blocks > 0u);
	const bool sec_has_kv = (dual_ls && ss.total_blocks > 0u);
	if (!pri_has_kv && !sec_has_kv)
		return -ENOSPC;

	uint32_t cur_common = UINT32_MAX;
	uint32_t max_common = UINT32_MAX;
	if (pri_has_kv) {
		if (ps.total_blocks >= ps.max_blocks)
			return -ENOSPC;
		cur_common = std::min(cur_common, ps.total_blocks);
		max_common = std::min(max_common, ps.max_blocks);
	}
	if (sec_has_kv) {
		if (ss.total_blocks >= ss.max_blocks)
			return -ENOSPC;
		cur_common = std::min(cur_common, ss.total_blocks);
		max_common = std::min(max_common, ss.max_blocks);
	}
	if (cur_common >= max_common)
		return -ENOSPC;

	const uint32_t need_min =
		cur_common + std::max<uint32_t>(1u, deficit_blocks) + kDecodeHeadroomBlocks;
	const uint32_t doubled = (cur_common <= max_common / 2u) ? (cur_common * 2u) : max_common;
	uint32_t target = std::max(doubled, need_min);
	const uint32_t gran = (max_common >= 128u) ? 64u : 1u;
	target = ((target + gran - 1u) / gran) * gran;
	target = std::min(target, max_common);
	if (target <= cur_common)
		return -ENOSPC;

	int rc = 0;
	if (pri_has_kv && ps.total_blocks < target) {
		rc = pri->bind_thread();
		if (rc == 0)
			rc = pri->grow_kv_pool(target);
	}
	if (rc == 0 && sec_has_kv && ss.total_blocks < target) {
		rc = eng_.secondary_->bind_thread();
		if (rc == 0)
			rc = eng_.secondary_->grow_kv_pool(target);
	}
	eng_.refresh_kv_pool_stats();
	return rc;
}

Slot0EvalTarget DualGpuEngine::ExecState::resolve_slot0_eval_target(bool use_decode_backend) const
{
	if (topology_)
		return topology_->resolve_slot0_eval_target(use_decode_backend);
	return Slot0EvalTarget{eng_.primary_.get(), nullptr, false};
}

int DualGpuEngine::ExecState::reserve_slot0_or_grow(const Slot0EvalTarget &eval, uint32_t end_pos)
{
	const BatchItem item{0u, end_pos};
	auto reserve_once = [&]() -> int {
		int rc = eval.util_be->bind_thread();
		if (rc == 0)
			rc = eval.util_be->reserve_batch_kv_blocks(&item, 1u);
		if (rc == 0 && eval.dual_kv && eval.secondary_kv) {
			rc = eval.secondary_kv->bind_thread();
			if (rc == 0)
				rc = eval.secondary_kv->reserve_batch_kv_blocks(&item, 1u);
		}
		return rc;
	};
	int rc = reserve_once();
	if (rc == -ENOSPC) {
		const uint32_t need_blks = KvBlockPool::blocks_for_tokens(end_pos + 1u);
		uint32_t deficit = 1u;
		const KvPoolStats ups = eval.util_be->kv_pool_stats();
		if (ups.total_blocks > 0u && need_blks > ups.total_blocks)
			deficit = std::max(deficit, need_blks - ups.total_blocks);
		if (eval.dual_kv && eval.secondary_kv) {
			const KvPoolStats sps = eval.secondary_kv->kv_pool_stats();
			if (sps.total_blocks > 0u && need_blks > sps.total_blocks)
				deficit = std::max(deficit, need_blks - sps.total_blocks);
		}
		if (try_grow_kv_pool(deficit) == 0)
			rc = reserve_once();
	}
	return rc;
}

void DualGpuEngine::ExecState::maybe_prefetch_preempted()
{
	if (preempted_.empty() || !eng_.kv_swap_store_)
		return;
	if (cancel_all_flag_.load(std::memory_order_acquire))
		return;
	const auto &front = *preempted_.front();
	if (front.swap_handle == 0u || is_req_cancelled(front.resumable.item.req))
		return;
	eng_.kv_swap_store_->prefetch(front.swap_handle);
}

int DualGpuEngine::ExecState::preempt_victim_slot(uint32_t victim_id, std::string *err)
{
	if (topology_) {
		if (const int rb_rc =
		            topology_->discard_lookahead_or_abort_owner(&victim_id, 1u, err);
		    rb_rc != 0)
			return rb_rc;
		topology_->on_slot_reset(victim_id);
	}
	auto &v = *slots_[victim_id];
	if (v.state == SlotState::Empty)
		return 0;

	if (victim_id == 0u && v.speculative_eligible)
		transition_slot0_from_spec(v);

	auto pre = std::make_unique<PreemptedSlot>();
	ComputeBackend *owner = decode_state_backend();
	if (v.resumable.pos > 0u) {
		if (!eng_.kv_swap_store_) {
			set_err(err, "kv swap store unavailable for preempted slot");
			return -EIO;
		}
		StateSnapshot pri_snap;
		StateSnapshot sec_snap;
		int rc = owner->bind_thread();
		if (rc == 0)
			rc = owner->capture_state_snapshot_slot(victim_id, v.resumable.pos, 0u,
			                                        pri_snap);
		if (rc == 0 && eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0)
				rc = eng_.secondary_->capture_state_snapshot_slot(
					victim_id, v.resumable.pos, 0u, sec_snap);
		}
		if (rc != 0) {
			set_err(err, "failed to capture state snapshot for preempted slot (" +
					     std::to_string(rc) + ")");
			return rc;
		}
		pre->swap_priority = ++swap_priority_seq_;
		pre->swap_handle = eng_.kv_swap_store_->put(
			std::move(pri_snap), std::move(sec_snap), pre->swap_priority);
	}

	if (owner->bind_thread() == 0)
		owner->reset_slot(victim_id);
	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(victim_id);
	} else if (eng_.opts_.mode == ExecMode::Speculative && victim_id == 0u && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
	}

	pre->resumable = std::move(v.resumable);
	pre->resume_state = v.state;

	v.clear();
	preempted_.push_front(std::move(pre));
	kv_preemptions_total_.fetch_add(1u, std::memory_order_relaxed);
	update_status_gauges();
	return 0;
}

int DualGpuEngine::ExecState::reserve_or_preempt(const BatchItem *items,
					  uint32_t n_items,
					  bool &preempted_any,
					  std::string *err,
					  uint32_t prefill_self_slot,
					  bool decode_phase)
{
	preempted_any = false;
	if (n_items == 0u)
		return 0;

	(void)decode_phase;
	const KvHolderSet kvh = topology_ ? topology_->kv_holders() : KvHolderSet{};
	const bool pd_decode = (is_disagg_mode() && eng_.secondary_ != nullptr);
	const bool dual_ls = kvh.dual_layer_split;
	int rc = 0;
	if (pd_decode) {
		rc = eng_.secondary_->bind_thread();
		if (rc == 0)
			rc = eng_.secondary_->reserve_batch_kv_blocks(items, n_items);
	} else if (dual_ls &&
		   (!eng_.primary_->can_reserve_batch_kv_blocks(items, n_items) ||
		    !eng_.secondary_->can_reserve_batch_kv_blocks(items, n_items))) {
		rc = -ENOSPC;
	} else {
		rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->reserve_batch_kv_blocks(items, n_items);
		if (rc == 0 && dual_ls) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0)
				rc = eng_.secondary_->reserve_batch_kv_blocks(items, n_items);
		}
	}
	if (rc == 0)
		return 0;
	if (rc == -ENOSPC) {
		/* Attempt dynamic KV pool growth before preempting any active slot. */
		uint32_t need_extra = 0u;
		for (uint32_t i = 0u; i < n_items; i++) {
			const uint32_t req_blks = KvBlockPool::blocks_for_tokens(items[i].pos + 1u);
			const uint32_t cur_blks =
				(items[i].slot_id < slots_.size())
					? KvBlockPool::blocks_for_tokens(
						  slots_[items[i].slot_id]->resumable.pos)
					: 0u;
			if (req_blks > cur_blks)
				need_extra += (req_blks - cur_blks);
		}
		const uint32_t avail = min_avail_kv_blocks_for_batch();
		const uint32_t deficit = (need_extra > avail) ? (need_extra - avail) : 1u;
		if (try_grow_kv_pool(deficit) == 0) {
			if (pd_decode) {
				rc = eng_.secondary_->bind_thread();
				if (rc == 0)
					rc = eng_.secondary_->reserve_batch_kv_blocks(items,
					                                              n_items);
			} else if (dual_ls &&
			           (!eng_.primary_->can_reserve_batch_kv_blocks(items, n_items) ||
			            !eng_.secondary_->can_reserve_batch_kv_blocks(items,
			                                                          n_items))) {
				rc = -ENOSPC;
			} else {
				rc = eng_.primary_->bind_thread();
				if (rc == 0)
					rc = eng_.primary_->reserve_batch_kv_blocks(items, n_items);
				if (rc == 0 && dual_ls) {
					rc = eng_.secondary_->bind_thread();
					if (rc == 0)
						rc = eng_.secondary_->reserve_batch_kv_blocks(
							items, n_items);
				}
			}
			if (rc == 0)
				return 0;
		}
	}
	if (rc != -ENOSPC) {
		set_err(err, "reserve_batch_kv_blocks failed (" + std::to_string(rc) + ")");
		return rc;
	}

	const uint32_t n_act = count_active_slots();
	if (n_act <= 1u) {
		/* Sole active slot hit physical KV pool limit -> finish cleanly (finish_reason="length") */
		for (uint32_t s = 0u; s < max_slots_; s++) {
			if (slots_[s]->state != SlotState::Empty) {
				finish_slot(s, 0, "");
				break;
			}
		}
		preempted_any = true;
		return 0;
	}

	/* If a fresh prefill slot (pos == 0) triggered -ENOSPC, defer itself cleanly first */
	if (prefill_self_slot < max_slots_ &&
	    slots_[prefill_self_slot]->state == SlotState::Prefilling &&
	    slots_[prefill_self_slot]->resumable.pos == 0u) {
		int prc = preempt_victim_slot(prefill_self_slot, err);
		if (prc != 0)
			return prc;
		preempted_any = true;
		return 0;
	}

	uint32_t slots_with_blocks = 0u;
	for (uint32_t s = 0u; s < max_slots_; s++) {
		if (slots_[s]->state != SlotState::Empty &&
		    (slots_[s]->resumable.pos > 0u ||
		     slots_[s]->state == SlotState::RemotePrefilling))
			slots_with_blocks++;
	}

	uint32_t victim = pick_victim_slot(/*require_has_blocks=*/true);
	if (victim == UINT32_MAX)
		victim = pick_victim_slot(/*require_has_blocks=*/false);
	if (victim == UINT32_MAX)
		return -ENOSPC;

	if (slots_with_blocks <= 1u) {
		/* Only one slot holds all KV blocks and still exceeded physical pool capacity */
		finish_slot(victim, 0, "");
		preempted_any = true;
		return 0;
	}

	int prc = preempt_victim_slot(victim, err);
	if (prc != 0)
		return prc;
	preempted_any = true;
	return 0;
}

bool DualGpuEngine::ExecState::try_resume_preempted(uint32_t free_sid, bool has_external_waiters)
{
	if (preempted_.empty())
		return false;

	auto &pre = *preempted_.front();
	const uint32_t total_blks = min_total_kv_blocks_for_batch();
	const uint32_t active_now   = count_active_slots();
	const uint32_t restore_blks = KvBlockPool::blocks_for_tokens(pre.resumable.pos);
	const uint32_t prompt_blks = KvBlockPool::blocks_for_tokens(
		static_cast<uint32_t>(pre.resumable.item.req.prompt_ids.size()));
	const uint32_t target_blks  = (pre.resume_state == SlotState::Prefilling)
					      ? std::max(restore_blks, prompt_blks)
					      : restore_blks;
	const uint32_t full_limit = pre.resumable.pos & ~(kKvBlockSize - 1u);
	const bool isolate_kv = pre.resumable.item.req.scope_plan &&
	                        pre.resumable.item.req.scope_plan->isolates_prefix_cache();
	uint32_t shared_blks = 0u;
	if (!isolate_kv && full_limit > 0u && pre.resumable.processed.size() >= full_limit)
		shared_blks =
			count_shared_prefix_blocks(pre.resumable.processed.data(), full_limit);
	const uint32_t unshared_target = (target_blks > shared_blks) ? (target_blks - shared_blks) : 0u;
	const uint32_t need_blks       = unshared_target + kDecodeHeadroomBlocks;
	const uint32_t avail_blks = min_avail_kv_blocks_for_batch();
	const uint32_t uncommitted     = count_uncommitted_prefill_blocks();
	const uint32_t eff_avail       = (avail_blks > uncommitted) ? (avail_blks - uncommitted) : 0u;

	/*
	 * Only defer when active_now > 0u; when zero slots are active, fall through to
	 * restore (or clean error-completion) so step_once() can never busy-spin.
	 */
	if (active_now > 0u && total_blks > 0u && eff_avail < need_blks) {
		const uint32_t deficit = need_blks - eff_avail;
		if (try_grow_kv_pool(deficit) != 0) {
			maybe_prefetch_preempted();
			return false;
		}
		const uint32_t new_avail = min_avail_kv_blocks_for_batch();
		const uint32_t new_eff = (new_avail > uncommitted) ? (new_avail - uncommitted) : 0u;
		if (new_eff < need_blks) {
			maybe_prefetch_preempted();
			return false;
		}
	}

	/* Atomically claim free_sid under slot_meta_mu_ so concurrent /slots operations
	 * see it as busy while backend state is restored (rolled back on early return). */
	{
		std::lock_guard<std::mutex> lk(slot_meta_mu_);
		if (free_sid >= max_slots_ || slot_installing_[free_sid] ||
		    slot_statuses_[free_sid].is_processing)
			return false;
		slot_statuses_[free_sid].is_processing = true;
	}
	bool commit_slot = false;
	struct ClaimRollback {
		std::mutex &mu;
		std::vector<BatchSlotStatus> &statuses;
		uint32_t sid;
		bool &committed;
		~ClaimRollback()
		{
			if (!committed) {
				std::lock_guard<std::mutex> lk(mu);
				statuses[sid].is_processing = false;
			}
		}
	} claim_guard{slot_meta_mu_, slot_statuses_, free_sid, commit_slot};

	if (eng_.opts_.mode == ExecMode::Speculative &&
	    slots_[0]->state != SlotState::Empty && slots_[0]->speculative_eligible) {
		transition_slot0_from_spec(*slots_[0]);
	}

	const KvHolderSet kvh = topology_ ? topology_->kv_holders() : KvHolderSet{};
	ComputeBackend *owner = kvh.decode_owner;
	const bool sec_is_ls = kvh.dual_layer_split;
	const bool pri_has_kv = (owner && owner->kv_pool_stats().total_blocks > 0u);
	const bool sec_has_kv = (sec_is_ls && eng_.secondary_->kv_pool_stats().total_blocks > 0u);

	if (pre.resumable.pos > 0u) {
		uint32_t pinned_pri = 0u;
		uint32_t pinned_sec = 0u;
		if (!isolate_kv && full_limit > 0u &&
		    pre.resumable.processed.size() >= full_limit) {
			if (pri_has_kv && owner->bind_thread() == 0)
				(void)owner->match_and_pin_prefix_blocks(
					free_sid, pre.resumable.processed.data(), full_limit,
					pinned_pri);
			if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->match_and_pin_prefix_blocks(
					free_sid, pre.resumable.processed.data(), full_limit,
					pinned_sec);
		}

		StateSnapshot pri_snap;
		StateSnapshot sec_snap;
		int rrc = 0;
		if (pre.swap_handle != 0u && eng_.kv_swap_store_)
			rrc = eng_.kv_swap_store_->peek(pre.swap_handle, pri_snap, sec_snap);
		else
			rrc = -EIO;

		auto rollback_owner_to_pinned = [&]() {
			if (!owner || owner->bind_thread() != 0)
				return;
			if (pri_has_kv && pinned_pri > 0u)
				owner->truncate_slot_kv_blocks(free_sid,
				                               pinned_pri >> kKvBlockShift);
			else
				owner->reset_slot(free_sid);
		};
		auto rollback_both_to_pinned = [&]() {
			rollback_owner_to_pinned();
			if (sec_is_ls && eng_.secondary_ && eng_.secondary_->bind_thread() == 0) {
				if (sec_has_kv && pinned_sec > 0u)
					eng_.secondary_->truncate_slot_kv_blocks(
						free_sid, pinned_sec >> kKvBlockShift);
				else
					eng_.secondary_->reset_slot(free_sid);
			}
		};

		auto restore_preempted_once = [&]() -> int {
			int rc = owner->bind_thread();
			if (rc == 0) {
				rc = owner->restore_state_snapshot_slot(
					free_sid, pri_snap, pre.resumable.pos,
					pri_has_kv ? (pinned_pri >> kKvBlockShift) : 0u);
			}
			if (rc == 0 && sec_is_ls) {
				rc = eng_.secondary_->bind_thread();
				if (rc == 0) {
					rc = eng_.secondary_->restore_state_snapshot_slot(
						free_sid, sec_snap, pre.resumable.pos,
						sec_has_kv ? (pinned_sec >> kKvBlockShift) : 0u);
				}
				if (rc != 0)
					rollback_owner_to_pinned();
			}
			return rc;
		};
		if (rrc == 0)
			rrc = restore_preempted_once();
		if (rrc == -ENOSPC) {
			rollback_both_to_pinned();
			const uint32_t pinned_min =
				(pri_has_kv && sec_has_kv)
					? std::min(pinned_pri >> kKvBlockShift,
			                           pinned_sec >> kKvBlockShift)
					: (pri_has_kv ? (pinned_pri >> kKvBlockShift)
			                              : (sec_has_kv ? (pinned_sec >> kKvBlockShift)
			                                            : 0u));
			const uint32_t unpinned =
				(restore_blks > pinned_min) ? (restore_blks - pinned_min) : 1u;
			const uint32_t cur_avail = min_avail_kv_blocks_for_batch();
			const uint32_t deficit =
				(unpinned > cur_avail) ? (unpinned - cur_avail) : 1u;
			if (try_grow_kv_pool(deficit) == 0)
				rrc = restore_preempted_once();
		}

		if (rrc != 0) {
			if (owner->bind_thread() == 0)
				owner->reset_slot(free_sid);
			if (sec_is_ls && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->reset_slot(free_sid);
			if (rrc == -ENOSPC && active_now > 0u) {
				if (pre.swap_handle != 0u && eng_.kv_swap_store_)
					eng_.kv_swap_store_->abort_take(pre.swap_handle);
				return false; /* keep pre.swap_handle & .cswp intact while waiting */
			}
			auto failed = std::move(preempted_.front());
			preempted_.pop_front();
			if (failed->swap_handle != 0u && eng_.kv_swap_store_) {
				eng_.kv_swap_store_->commit_take(failed->swap_handle);
				failed->swap_handle = 0u;
			}
			maybe_prefetch_preempted();
			if (failed->resumable.decode_timing) {
				failed->resumable.stats.decode_ms =
					elapsed_ms(failed->resumable.decode_t0, SteadyClock::now());
				failed->resumable.decode_timing = false;
			} else if (failed->resumable.prefill_timing) {
				failed->resumable.stats.prefill_ms = elapsed_ms(
					failed->resumable.prefill_t0, SteadyClock::now());
				failed->resumable.prefill_timing = false;
			}
			const bool clean_len_stop =
				(rrc == -ENOSPC && failed->resumable.stats.generated_tokens > 0u);
			if (clean_len_stop && failed->resumable.stop_filter.active() &&
			    !failed->resumable.stop_filter.stopped() &&
			    !failed->resumable.stats.cancelled)
				emit_stop_tail(failed->resumable.stop_filter,
				               failed->resumable.samp, failed->resumable.item);
			if (failed->resumable.stats.stopped_by_sequence)
				failed->resumable.stats.cancelled = false;
			eng_.release_request_loras(failed->resumable.item.resolved_loras);
			eng_.sweep_draining_loras();
			auto cb = std::move(failed->resumable.item.on_done);
			RunStats st = std::move(failed->resumable.stats);
			update_status_gauges(has_external_waiters);
			if (cb) {
				if (clean_len_stop)
					cb(0, st, "");
				else
					cb(rrc, st, "failed to restore preempted slot state");
			}
			return true;
		}

		if (pre.swap_handle != 0u && eng_.kv_swap_store_) {
			eng_.kv_swap_store_->commit_take(pre.swap_handle);
			pre.swap_handle = 0u;
		}

		if (!isolate_kv && full_limit > 0u &&
		    pre.resumable.processed.size() >= full_limit) {
			if (pri_has_kv && full_limit > pinned_pri && owner->bind_thread() == 0)
				(void)owner->commit_full_kv_blocks(
					free_sid, pre.resumable.processed.data(), pinned_pri,
					full_limit - pinned_pri);
			if (sec_has_kv && full_limit > pinned_sec && eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->commit_full_kv_blocks(
					free_sid, pre.resumable.processed.data(), pinned_sec,
					full_limit - pinned_sec);
		}
	} else {
		if (owner->bind_thread() == 0)
			owner->reset_slot(free_sid);
		if (sec_is_ls && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(free_sid);
	}

	auto resumed = std::move(preempted_.front());
	preempted_.pop_front();

	auto &slot = *slots_[free_sid];
	slot.clear();
	slot.id                   = free_sid;
	slot.state                = resumed->resume_state;
	slot.resumable = std::move(resumed->resumable);
	slot.speculative_eligible = false;
	commit_slot = true;
	return true;
}

void DualGpuEngine::ExecState::admit_pending(bool has_external_waiters)
{
	for (;;) {
		/* Find a free slot that is not concurrently installing a restored snapshot */
		uint32_t free_sid = UINT32_MAX;
		{
			std::lock_guard<std::mutex> lk(slot_meta_mu_);
			for (uint32_t s = 0u; s < max_slots_; s++) {
				if (slots_[s]->state == SlotState::Empty && !slot_installing_[s]) {
					free_sid = s;
					break;
				}
			}
		}
		if (free_sid == UINT32_MAX)
			break;

		/* Always prioritize resuming preempted_ slots before admitting new pending_ requests */
		if (!preempted_.empty()) {
			if (!try_resume_preempted(free_sid, has_external_waiters))
				break;
			continue;
		}

		const uint32_t prior_active = count_active_slots();
		const bool use_batch_bounds = (max_slots_ >= 2u || prior_active > 0u);
		const uint32_t max_blks =
			use_batch_bounds ? min_max_kv_blocks_for_batch() : min_max_kv_blocks();
		const uint32_t avail_blks = (prior_active > 0u) ? min_avail_kv_blocks_for_batch()
		                                                : min_avail_kv_blocks();
		const uint32_t uncommitted  = count_uncommitted_prefill_blocks();
		const uint32_t eff_avail    = (avail_blks > uncommitted) ? (avail_blks - uncommitted) : 0u;
		const bool is_hybrid        = is_slot_hybrid(/*solo_spec=*/false);

		BatchSubmitItem item;
		size_t remaining_after = 0u;
		bool deferred_by_watermark = false;
		uint32_t grow_deficit = 0u;
		{
			std::lock_guard<std::mutex> lk(queue_mu_);
			if (pending_.empty())
				break;

			const auto &front_req = pending_.front().req;
			if (!front_req.prompt_ids.empty() &&
			    front_req.prompt_ids.size() <= eng_.opts_.context_len &&
			    max_blks > 0u) {
				const uint32_t prompt_len  = static_cast<uint32_t>(front_req.prompt_ids.size());
				const uint32_t prompt_blks = KvBlockPool::blocks_for_tokens(prompt_len);
				/*
				 * Never defer oversized (prompt_blks > max_blks) or cancelled
				 * prompts behind the watermark: pop and reject/cancel immediately
				 * so they cannot head-of-line block valid requests.
				 */
				if (prompt_blks <= max_blks && !is_req_cancelled(front_req) &&
				    !cancel_all_flag_.load(std::memory_order_acquire) &&
				    prior_active > 0u) {
					const bool isolate_kv =
						front_req.scope_plan &&
						front_req.scope_plan->isolates_prefix_cache();
					uint32_t shared_blks = 0u;
					if (!is_hybrid && !isolate_kv && prompt_len > kKvBlockSize) {
						shared_blks = count_shared_prefix_blocks(
							prefix_keys(front_req).data(), prompt_len - 1u);
					}
					const uint32_t unshared_blks =
						(prompt_blks > shared_blks) ? (prompt_blks - shared_blks) : 0u;
					const uint32_t need_blks = unshared_blks + kDecodeHeadroomBlocks;
					if (eff_avail < need_blks) {
						deferred_by_watermark = true;
						grow_deficit = need_blks - eff_avail;
					}
				}
			}

			if (!deferred_by_watermark) {
				item = std::move(pending_.front());
				pending_.pop_front();
				remaining_after = pending_.size();
			}
		}
		if (deferred_by_watermark) {
			if (grow_deficit > 0u && try_grow_kv_pool(grow_deficit) == 0)
				continue;
			break;
		}

		/* Validate before touching any backend slot */
		RunStats err_stats{};
		err_stats.prompt_tokens = static_cast<uint32_t>(item.req.prompt_ids.size());
		if (item.req.prompt_ids.empty()) {
			eng_.release_request_loras(item.resolved_loras);
			update_status_gauges(has_external_waiters);
			if (item.on_done)
				item.on_done(-EINVAL, err_stats, "prompt_ids is empty");
			continue;
		}
		if (item.req.prompt_ids.size() > eng_.opts_.context_len) {
			eng_.release_request_loras(item.resolved_loras);
			update_status_gauges(has_external_waiters);
			if (item.on_done)
				item.on_done(-EINVAL, err_stats, "prompt length exceeds context_len");
			continue;
		}
		if (is_req_cancelled(item.req) || cancel_all_flag_.load(std::memory_order_acquire)) {
			err_stats.cancelled = true;
			eng_.release_request_loras(item.resolved_loras);
			update_status_gauges(has_external_waiters);
			if (item.on_done)
				item.on_done(0, err_stats, "");
			continue;
		}
		if (max_blks > 0u) {
			const uint32_t prompt_blks = KvBlockPool::blocks_for_tokens(err_stats.prompt_tokens);
			if (prompt_blks > max_blks) {
				eng_.release_request_loras(item.resolved_loras);
				update_status_gauges(has_external_waiters);
				if (item.on_done)
					item.on_done(-ENOSPC, err_stats,
						     "prompt exceeds --kv-pool-tokens capacity");
				continue;
			}
		}

		/*
		 * Sampling controls beyond the HTTP caps are refused before any backend slot is touched (the server
		 * already answers 400; this protects every other caller of the engine API).
		 */
		const EngineOptions eff_preview = effective_opts_for(eng_.opts_, item.req);
		SamplingPenalties pen;
		pen.frequency_penalty = item.req.frequency_penalty;
		pen.presence_penalty = item.req.presence_penalty;
		pen.repeat_penalty = eff_preview.repeat_penalty;
		pen.repeat_last_n = eff_preview.repeat_last_n;
		pen.dry_multiplier = eff_preview.dry_multiplier;
		pen.dry_base = eff_preview.dry_base;
		pen.dry_allowed_length = eff_preview.dry_allowed_length;
		pen.dry_penalty_last_n = eff_preview.dry_penalty_last_n;
		pen.dry_sequence_breakers = eff_preview.dry_sequence_breakers;
		pen.logit_bias = item.req.logit_bias;
		const SamplingFilters eff_filters = sampling_filters_from_options(eff_preview);
		std::string samp_err;
		if (validate_sampling_penalties(pen, eng_.cfg_.vocab_size, &samp_err) != 0 ||
		    validate_sampling_filters(eff_filters, &samp_err) != 0 ||
		    validate_logprobs_request(item.req.include_logprobs, item.req.top_logprobs,
		                              &samp_err) != 0) {
			eng_.release_request_loras(item.resolved_loras);
			update_status_gauges(has_external_waiters);
			if (item.on_done)
				item.on_done(-EINVAL, err_stats, samp_err);
			continue;
		}
		if (pen.has_dry()) {
			if (!has_cached_dry_breakers_ ||
			    cached_dry_breakers_ != pen.dry_sequence_breakers) {
				cached_dry_breakers_ = pen.dry_sequence_breakers;
				cached_dry_breaker_ids_ =
					build_dry_breaker_ids(eng_.tok_, cached_dry_breakers_);
				has_cached_dry_breakers_ = true;
			}
			pen.dry_breaker_ids = cached_dry_breaker_ids_;
		}
		/* Penalties, bias, XTC, logprobs and scope tracing are exact only on the row a token is sampled from: no solo speculation. */
		const bool scope_active = (item.req.scope_plan && item.req.scope_plan->active()) ||
					  static_cast<bool>(item.on_scope_token);
		const bool needs_exact_decode = !pen.empty() || eff_filters.has_xtc() ||
		                                item.req.include_logprobs || scope_active;

		/*
		 * Option 2 Hybrid Speculative Auto-Switch:
		 * If slot 0 is currently active in solo speculative mode and a 2nd request
		 * is being admitted, transition slot 0 cleanly at the round boundary to
		 * batched target decode before admitting the new slot.
		 */
		if (eng_.opts_.mode == ExecMode::Speculative &&
		    slots_[0]->state != SlotState::Empty && slots_[0]->speculative_eligible) {
			transition_slot0_from_spec(*slots_[0]);
		}

		/* Atomically claim an idle, non-installing slot (honoring soft id_slot affinity)
		 * and mark is_processing = true under slot_meta_mu_ before touching slot state. */
		uint32_t chosen = UINT32_MAX;
		{
			std::lock_guard<std::mutex> lk(slot_meta_mu_);
			if (item.req.preferred_slot >= 0 &&
			    static_cast<uint32_t>(item.req.preferred_slot) < max_slots_) {
				const uint32_t pref = static_cast<uint32_t>(item.req.preferred_slot);
				if (slots_[pref]->state == SlotState::Empty && !slot_installing_[pref])
					chosen = pref;
			}
			if (chosen == UINT32_MAX &&
			    slots_[free_sid]->state == SlotState::Empty && !slot_installing_[free_sid]) {
				chosen = free_sid;
			}
			if (chosen == UINT32_MAX) {
				for (uint32_t s = 0u; s < max_slots_; s++) {
					if (slots_[s]->state == SlotState::Empty && !slot_installing_[s]) {
						chosen = s;
						break;
					}
				}
			}
			if (chosen != UINT32_MAX) {
				free_sid = chosen;
				slot_statuses_[free_sid].is_processing = true;
			}
		}
		if (chosen == UINT32_MAX) {
			std::lock_guard<std::mutex> qlk(queue_mu_);
			pending_.push_front(std::move(item));
			break;
		}

		const bool solo_spec = (eng_.opts_.mode == ExecMode::Speculative &&
					free_sid == 0u && prior_active == 0u &&
					remaining_after == 0u && !has_external_waiters &&
					!needs_exact_decode && !item.vision &&
					item.req.prediction_ids.empty());

		auto &slot = *slots_[free_sid];
		slot.clear();
		slot.id = free_sid;
		slot.resumable.id_task = next_task_id_++;
		slot.resumable.item = std::move(item);
		if (!slot.resumable.item.req.prediction_ids.empty()) {
			const int32_t vocab_sz = static_cast<int32_t>(eng_.cfg_.vocab_size);
			std::vector<int32_t> valid_pred;
			valid_pred.reserve(slot.resumable.item.req.prediction_ids.size());
			for (int32_t tid : slot.resumable.item.req.prediction_ids) {
				if (tid >= 0 && tid < vocab_sz)
					valid_pred.push_back(tid);
			}
			const int32_t think_close =
				(slot.resumable.item.req.prediction_think_close_id >= 0 &&
			         slot.resumable.item.req.prediction_think_close_id < vocab_sz)
					? slot.resumable.item.req.prediction_think_close_id
					: -1;
			if (!valid_pred.empty()) {
				slot.resumable.pred_cursor.init(std::move(valid_pred),
				                                think_close >= 0, think_close);
			}
		}
		slot.resumable.eff_opts = eff_preview;
		slot.resumable.rng.seed(slot.resumable.eff_opts.seed);
		slot.resumable.stop_filter =
			StopSequenceFilter(slot.resumable.item.req.stop_strings);
		slot.resumable.samp.penalties_active = !pen.empty();
		if (pen.needs_history() && !slot.resumable.item.req.prompt_ids.empty()) {
			const size_t total = slot.resumable.item.req.prompt_ids.size();
			const size_t keep =
				std::min<size_t>(total, static_cast<size_t>(kMaxRepeatWindow));
			slot.resumable.samp.recent_tokens.assign(
				slot.resumable.item.req.prompt_ids.end() -
					static_cast<ptrdiff_t>(keep),
				slot.resumable.item.req.prompt_ids.end());
		}
		slot.resumable.samp.penalties = std::move(pen);
		slot.resumable.stats = RunStats{};
		slot.resumable.stats.prompt_tokens =
			static_cast<uint32_t>(slot.resumable.item.req.prompt_ids.size());
		slot.resumable.stats.shared_zero_copy = eng_.shared_zero_copy_;
		if (eng_.opts_.mode == ExecMode::ExpertSplit)
			slot.resumable.stats.expert_split_count = eng_.resolved_hip_experts_;
		slot.speculative_eligible = solo_spec;
		if (eng_.opts_.mode == ExecMode::Speculative) {
			AdaptiveDraftConfig acfg = eng_.opts_.adaptive_draft;
			acfg.max_k = std::min<uint32_t>(acfg.max_k, eng_.opts_.draft_tokens);
			slot.resumable.adaptive_ctrl.configure(acfg);
			slot.resumable.adaptive_ctrl.set_cost_curve(eng_.spec_hold_cost_curve_);
			slot.resumable.adaptive_ctrl.reset(eng_.opts_.draft_tokens);
		}

		/* Defer miss recording when cached_len == 0 because run_prefill_chunk retries once at pos == 0 */
		const uint32_t cached_len = try_restore_slot_prefix(slot, solo_spec, /*record_miss=*/false);
		if (cached_len == 0u) {
			if (is_disagg_mode()) {
				if (eng_.secondary_ && eng_.secondary_->bind_thread() == 0)
					eng_.secondary_->reset_slot(free_sid);
			} else {
				if (eng_.primary_->bind_thread() == 0)
					eng_.primary_->reset_slot(free_sid);
				if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
					if (eng_.secondary_->bind_thread() == 0)
						eng_.secondary_->reset_slot(free_sid);
				} else if (solo_spec && eng_.secondary_) {
					if (eng_.secondary_->bind_thread() == 0)
						eng_.secondary_->reset_slot(0u);
				}
			}
		}

		const uint32_t prompt_len = slot.resumable.stats.prompt_tokens;
		slot.resumable.stats.prefill_tokens_computed = prompt_len - cached_len;
		slot.resumable.prompt_pos = cached_len;
		slot.resumable.pos = cached_len;
		if (cached_len > 0u) {
			const auto &keys = prefix_keys(slot.resumable.item.req);
			slot.resumable.processed.assign(keys.begin(), keys.begin() + cached_len);
		}
		if (solo_spec && eng_.spec_drafter_ && eng_.spec_drafter_->uses_target_taps())
			arm_sidecar_taps(slot);
		if (cached_len > 0u)
			feed_copy_history(slot, slot.resumable.item.req.prompt_ids.data(),
			                  cached_len);
		if (eng_.prefix_cache_ && eng_.prefix_cache_->enabled() &&
		    slot.resumable.item.req.prefix_checkpoint_pos > cached_len &&
		    slot.resumable.item.req.prefix_checkpoint_pos < prompt_len) {
			slot.resumable.ckpt_target = slot.resumable.item.req.prefix_checkpoint_pos;
		}
		slot.state          = SlotState::Prefilling;
		slot.resumable.prefill_t0 = SteadyClock::now();
		slot.resumable.prefill_timing = true;
		if (cached_len > 0u && slot.resumable.item.on_prefill_progress)
			slot.resumable.item.on_prefill_progress(cached_len, prompt_len, cached_len);
	}
	update_status_gauges(has_external_waiters);
}

void DualGpuEngine::ExecState::arm_solo_spec_slot0(SlotCtx &slot)
{
	const bool is_external = (eng_.opts_.draft_mode == DraftMode::External);
	AdaptiveDraftConfig acfg = eng_.opts_.adaptive_draft;
	acfg.max_k = std::min<uint32_t>(acfg.max_k, eng_.opts_.draft_tokens);
	slot.resumable.adaptive_ctrl.configure(acfg);
	slot.resumable.adaptive_ctrl.set_cost_curve(eng_.spec_hold_cost_curve_);
	slot.resumable.adaptive_ctrl.reset(eng_.opts_.draft_tokens);
	/* One history slot per row of the widest verify pass: the anchor plus the neural drafts or a prompt-copy window. */
	const uint32_t hist_slots = spec_max_verify_rows(eng_.opts_);
	if (eng_.primary_->bind_thread() == 0 &&
	    eng_.primary_->set_recurrent_history_mode(true, hist_slots) == 0) {
		slot.target_zero_replay = true;
	}
	if (is_external && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0 &&
		    eng_.secondary_->set_recurrent_history_mode(true, hist_slots) == 0) {
			slot.draft_zero_replay = true;
		}
		slot.resumable.stats.spec_zero_replay =
			slot.target_zero_replay && slot.draft_zero_replay;
	} else {
		slot.resumable.stats.spec_zero_replay = slot.target_zero_replay;
	}
}

int DualGpuEngine::ExecState::prepare_primary_prefix_from_secondary(SlotCtx &slot,
                                                                    uint32_t cached_len,
                                                                    uint32_t k_layers,
                                                                    std::string *err)
{
	int rc = eng_.primary_->bind_thread();
	if (rc != 0) {
		set_err(err, "disagg primary bind_thread failed");
		return rc;
	}
	eng_.primary_->reset_slot(0u);
	if (cached_len == 0u)
		return 0;

	const auto &prompt_ids = prefix_keys(slot.resumable.item.req);
	const bool is_hybrid = is_slot_hybrid(/*solo_spec=*/false);
	const bool isolate = (slot.resumable.item.req.scope_plan &&
	                      slot.resumable.item.req.scope_plan->isolates_prefix_cache());
	const bool pri_has_kv = (eng_.primary_->kv_pool_stats().total_blocks > 0u);
	const bool share_cow = pri_has_kv && !isolate;
	const uint32_t full_limit = cached_len & ~(kKvBlockSize - 1u);
	uint32_t pri_cow = 0u;
	if (share_cow && full_limit > 0u)
		(void)eng_.primary_->match_and_pin_prefix_blocks(0u, prompt_ids.data(), full_limit,
		                                                 pri_cow);

	/* Fast path (a): pure-KV and primary_ already has all [0, cached_len) blocks in VRAM CoW */
	if (!is_hybrid && share_cow && pri_cow == cached_len)
		return 0;

	/* Fast path (b): restore [0, k_layers) directly from matched RAM/SSD snapshot (zero extra copy) */
	if (!isolate && slot.pd_prefix_entry &&
	    slot.pd_prefix_entry->primary_snap.seq_len >= cached_len) {
		rc = eng_.primary_->restore_state_snapshot_prefix_slot(
			0u, slot.pd_prefix_entry->primary_snap, cached_len,
			share_cow ? (pri_cow >> kKvBlockShift) : 0u);
		if (rc == 0) {
			if (share_cow && full_limit > pri_cow)
				(void)eng_.primary_->commit_full_kv_blocks(
					0u, prompt_ids.data(), pri_cow, full_limit - pri_cow);
			return 0;
		}
		if (rc != -ENOTSUP) {
			set_err(err, "disagg primary prefix snapshot restore failed (" +
			                     std::to_string(rc) + ")");
			return rc;
		}
	}

	/* Fallback (c1): hybrid model without retained entry (e.g. after local checkpoint segment) ->
	 * capture secondary_ state at cached_len and restore [0, k_layers) onto primary_. */
	if (is_hybrid) {
		StateSnapshot tmp_snap;
		rc = eng_.secondary_->bind_thread();
		if (rc == 0)
			rc = eng_.secondary_->capture_state_snapshot_slot(slot.id, cached_len, 0u,
			                                                  tmp_snap);
		if (rc == 0)
			rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->restore_state_snapshot_prefix_slot(
				0u, tmp_snap, cached_len,
				share_cow ? (pri_cow >> kKvBlockShift) : 0u);
		if (rc != 0) {
			set_err(err, "disagg primary hybrid prefix capture/restore failed (" +
			                     std::to_string(rc) + ")");
			return rc;
		}
		if (share_cow && full_limit > pri_cow)
			(void)eng_.primary_->commit_full_kv_blocks(0u, prompt_ids.data(), pri_cow,
			                                           full_limit - pri_cow);
		return 0;
	}

	/* Fallback (c2): pure-KV VRAM-only CoW hit on secondary_ -> reverse-stream [pri_cow, cached_len)
	 * for KV layers [0, k_layers) from secondary_ slot.id -> primary_ slot 0 over the shared DART buffer. */
	const size_t slot_stride = eng_.prefill_decode_slot_stride_;
	const BatchItem pri_res{0u, cached_len - 1u};
	rc = eng_.primary_->reserve_batch_kv_blocks(&pri_res, 1u);
	if (rc != 0) {
		set_err(err, "disagg primary reverse-stream reserve failed (" + std::to_string(rc) +
		                     ")");
		return rc;
	}
	for (uint32_t l = 0u; l < k_layers; l++) {
		if (!layer_kind_has_kv(eng_.cfg_.layer_kind(l)))
			continue;
		const size_t per_tok = eng_.primary_->layer_state_bytes(l, 1u);
		const uint32_t toks_per_slot =
			(per_tok > 0u) ? std::max<uint32_t>(
						 1u, static_cast<uint32_t>(slot_stride / per_tok))
				       : (cached_len - pri_cow);
		uint32_t p = pri_cow;
		while (p < cached_len) {
			const uint32_t n = std::min(toks_per_slot, cached_len - p);
			const size_t b = eng_.primary_->layer_state_bytes(l, n);
			rc = eng_.secondary_->bind_thread();
			if (rc == 0)
				rc = eng_.secondary_->export_layer_state_slot(slot.id, l, p, n,
				                                              eng_.shared_, 0u);
			if (rc == 0)
				rc = eng_.secondary_->sync();
			if (rc == 0 && b > 0u)
				rc = topology_detail::sync_shared_direction(
					eng_.shared_, eng_.secondary_->kind(),
					eng_.primary_->kind(), 0u, b);
			if (rc == 0)
				rc = eng_.primary_->bind_thread();
			if (rc == 0)
				rc = eng_.primary_->import_layer_state_slot(0u, l, p, n,
				                                            eng_.shared_, 0u);
			if (rc == 0)
				rc = eng_.primary_->sync();
			if (rc != 0) {
				set_err(err, "disagg reverse-stream failed (" + std::to_string(rc) +
				                     ")");
				return rc;
			}
			p += n;
		}
	}
	if (share_cow && full_limit > pri_cow)
		(void)eng_.primary_->commit_full_kv_blocks(0u, prompt_ids.data(), pri_cow,
		                                           full_limit - pri_cow);
	return 0;
}

/*
 * Scalar MRoPE decode offset of this request on every backend that may decode it (restored prefix snapshots carry the
 * delta of the request that produced them). Text-only requests on MRoPE models only clear a stale non-zero delta;
 * models without MRoPE never reach any backend call.
 */
void DualGpuEngine::ExecState::apply_slot_mrope_delta(const SlotCtx &slot)
{
	if (!eng_.cfg_.has_mrope())
		return;
	const int32_t delta =
		slot.resumable.item.vision ? slot.resumable.item.vision->mrope_delta : 0;
	for (ComputeBackend *be : {eng_.primary_.get(), eng_.secondary_.get()}) {
		if (!be)
			continue;
		if (delta != 0 || be->slot_mrope_delta(slot.id) != 0)
			be->set_slot_mrope_delta(slot.id, delta);
	}
}

int DualGpuEngine::ExecState::run_prefill_chunk(SlotCtx &slot,
						bool has_external_waiters,
						std::string *err)
{
	if (topology_) {
		if (const int rb_rc =
		            topology_->discard_lookahead_or_abort_owner(&slot.id, 1u, err);
		    rb_rc != 0)
			return rb_rc;
	}
	const auto &prompt_ids = slot.resumable.item.req.prompt_ids;
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());

	/*
	 * If this slot has not prefilled any tokens yet, retry prefix/CoW lookup
	 * right before compute so simultaneous requests immediately share full
	 * blocks committed by earlier slots in the same batch.
	 */
	if (!is_disagg_mode() && slot.resumable.prompt_pos == 0u) {
		const uint32_t late_cached = try_restore_slot_prefix(
			slot, slot.speculative_eligible, /*record_miss=*/true);
		if (late_cached > 0u) {
			slot.resumable.stats.prefill_tokens_computed = prompt_len - late_cached;
			slot.resumable.prompt_pos = late_cached;
			slot.resumable.pos = late_cached;
			const auto &keys = prefix_keys(slot.resumable.item.req);
			slot.resumable.processed.assign(keys.begin(), keys.begin() + late_cached);
			feed_copy_history(slot, slot.resumable.item.req.prompt_ids.data(),
			                  late_cached);
			if (slot.resumable.ckpt_target <= late_cached)
				slot.resumable.ckpt_target = 0u;
			if (slot.resumable.item.on_prefill_progress)
				slot.resumable.item.on_prefill_progress(late_cached, prompt_len,
				                                        late_cached);
		}
	}

	{
		bool pri = true;
		bool sec = false;
		if (topology_)
			topology_->lora_targets(/*is_eval_utility=*/false,
			                        /*use_decode_backend=*/false, pri, sec);
		int lrc = apply_loras_for_step(slot.resumable.item.resolved_loras, pri, sec, err);
		if (lrc != 0)
			return lrc;
	}
	apply_slot_mrope_delta(slot);
	const PreparedVision *pv = slot.resumable.item.vision.get();

	const uint32_t p = slot.resumable.prompt_pos;
	if (!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > p && pv &&
	    !pv->bidir_spans.empty()) {
		slot.resumable.ckpt_target = snap_prefix_to_bidir_boundary(
			pv, slot.resumable.ckpt_target, /*block_align=*/false);
		if (slot.resumable.ckpt_target <= p)
			slot.resumable.ckpt_target = 0u;
	}
	const uint32_t target_end =
		(!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > p)
			? slot.resumable.ckpt_target
			: prompt_len;
	const uint32_t V = eng_.cfg_.vocab_size;
	const bool is_mtp = (eng_.opts_.mode == ExecMode::Speculative &&
			     eng_.opts_.draft_mode == DraftMode::Mtp);
	const bool is_external = (eng_.opts_.mode == ExecMode::Speculative &&
				  eng_.opts_.draft_mode == DraftMode::External);
	const bool solo_uncontended = (count_active_slots() == 1u &&
				       pending_empty() &&
				       preempted_.empty() &&
				       !has_external_waiters);
	/*
	 * An auto-sized chunk (no explicit --prefill-chunk) only runs at full size while this slot is alone: with other
	 * streams decoding, each step interleaves one chunk and one decode step, so the default chunk bounds their wait.
	 */
	const uint32_t max_scratch_chunk = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	const uint32_t chunk_cap =
		(!eng_.opts_.prefill_chunk_explicit && !solo_uncontended)
			? std::max<uint32_t>(
				  1u, std::min(eng_.opts_.prefill_chunk, kDefaultPrefillChunk))
			: max_scratch_chunk;
	const bool use_pd_local = is_disagg_mode();
	const bool ls_two_segments = !eng_.cfg_.is_inkling2() ||
				     (eng_.inkling2_segments_.size() == 2u &&
				      eng_.inkling2_segments_[0].owner_gpu == 0u &&
				      eng_.inkling2_segments_[1].owner_gpu == 1u);
	const bool use_ls_solo_pipe = (eng_.opts_.mode == ExecMode::LayerSplit &&
				       ls_two_segments &&
				       solo_uncontended && !pv &&
				       (target_end - p) > chunk_cap);
	const bool use_spec_ext_solo = (eng_.opts_.mode == ExecMode::Speculative &&
					is_external && slot.speculative_eligible &&
					slot.id == 0u && eng_.secondary_ != nullptr &&
					solo_uncontended && !pv);
	const uint32_t local_chunk_cap =
		use_pd_local ? std::min(chunk_cap, kDefaultPrefillChunk) : chunk_cap;
	uint32_t n = (use_ls_solo_pipe || use_spec_ext_solo)
	                     ? (target_end - p)
	                     : std::min(local_chunk_cap, target_end - p);
	if (!(use_ls_solo_pipe || use_spec_ext_solo)) {
		n = topology_detail::align_chunk_for_bidir_spans(pv, p, n, target_end,
		                                                 max_scratch_chunk);
	}
	const bool is_last_chunk = (p + n == prompt_len);

	/* Atomically reserve paged KV blocks across primary (+ secondary in LayerSplit) or secondary (disagg) */
	for (;;) {
		const BatchItem req_item{slot.id, p + n - 1u};
		bool preempted_any = false;
		int rrc = reserve_or_preempt(&req_item, 1u, preempted_any, err, slot.id,
		                             /*decode_phase=*/is_disagg_mode());
		if (rrc != 0)
			return rrc;
		if (slot.state == SlotState::Empty)
			return 0; /* slot itself was deferred to preempted_ or finished cleanly */
		if (!preempted_any)
			break;
	}

	const uint32_t pf_compact_topk =
		is_last_chunk ? compact_topk_needed(slot.resumable.item.req, slot.resumable.samp,
	                                            slot.resumable.eff_opts, eng_.opts_.head_screen,
	                                            eng_.opts_.dump_logits)
			      : 0u;
	bool pf_used_compact = false;
	if (pf_compact_topk == 0u || use_ls_solo_pipe || use_spec_ext_solo)
		batch_logits_.resize(V);
	bool cancelled_mid_prefill = false;
	int rc = 0;

	const bool want_pf_intervene = (slot.resumable.item.req.scope_plan &&
	                                slot.resumable.item.req.scope_plan->has_intervention());
	const bool want_pf_capture = (is_last_chunk && slot.resumable.item.on_scope_token &&
	                              slot.resumable.item.req.scope_plan &&
	                              slot.resumable.item.req.scope_plan->active());
	const scope::ScopePlan *pf_scope_plan = (want_pf_capture || want_pf_intervene)
	                                                ? slot.resumable.item.req.scope_plan.get()
	                                                : nullptr;
	const bool pf_skip_ple = (pf_scope_plan && pf_scope_plan->disable_lookup);
	scope::ScopeStepCapture pf_scope_cap;
	scope::ScopeStepCapture *pf_scope_cap_ptr = want_pf_capture ? &pf_scope_cap : nullptr;

	if (use_pd_local)
		slot.pd_prefix_entry.reset();

	bool sidecar_taps_failed = false;
	PrefillStepContext pctx{};
	pctx.slot_id = slot.id;
	pctx.prompt_ids = prompt_ids.data();
	pctx.pos = p;
	pctx.n_tokens = n;
	pctx.target_end = target_end;
	pctx.is_last_chunk = is_last_chunk;
	pctx.skip_ple = pf_skip_ple;
	pctx.use_ls_solo_pipe = use_ls_solo_pipe;
	pctx.use_spec_ext_solo = use_spec_ext_solo;
	pctx.speculative_eligible = slot.speculative_eligible;
	pctx.sidecar_taps = slot.sidecar_taps;
	pctx.is_mtp = is_mtp;
	pctx.is_external = is_external;
	pctx.compact_topk = pf_compact_topk;
	pctx.vision = pv;
	pctx.scope_plan = pf_scope_plan;
	pctx.scope_cap = pf_scope_cap_ptr;
	pctx.req_cancel = slot.resumable.item.req.cancel_flag;
	pctx.logits_out = &batch_logits_;
	pctx.compact_rows_out = &batch_compact_rows_;
	pctx.used_compact_out = &pf_used_compact;
	pctx.cancelled_out = &cancelled_mid_prefill;
	pctx.mtp_has_prev_h = &slot.mtp_has_prev_h;
	pctx.cur_mtp_h_offset = &slot.cur_mtp_h_offset;
	pctx.sidecar_taps_failed_out = &sidecar_taps_failed;
	pctx.err = err;
	rc = topology_->run_prefill_chunk(pctx);
	if (sidecar_taps_failed)
		transition_slot0_from_spec(slot);

	if (cancelled_mid_prefill) {
		slot.resumable.stats.cancelled = true;
		finish_slot(slot.id, 0, "");
		return 0;
	}
	if (rc != 0) {
		if (err && err->empty())
			set_err(err, "prefill chunk failed (" + std::to_string(rc) + ")");
		return rc;
	}

	const auto &chunk_keys = prefix_keys(slot.resumable.item.req);
	slot.resumable.processed.insert(slot.resumable.processed.end(), chunk_keys.begin() + p,
	                                chunk_keys.begin() + p + n);
	slot.resumable.prompt_pos += n;
	slot.resumable.pos += n;
	feed_copy_history(slot, prompt_ids.data() + p, n);
	if (slot.resumable.item.on_scope_prefill)
		slot.resumable.item.on_scope_prefill(slot.resumable.pos);
	if (slot.resumable.item.on_prefill_progress)
		slot.resumable.item.on_prefill_progress(slot.resumable.pos,
		                                        static_cast<uint32_t>(prompt_ids.size()),
		                                        slot.resumable.stats.cached_prompt_tokens);

	/* Seal all completed 16-token blocks for immediate in-VRAM CoW prefix sharing */
	commit_slot_kv_blocks(slot.id, slot.resumable.processed.data(), p, n,
	                      slot.speculative_eligible && slot.id == 0u && is_external);

	if (!slot.resumable.checkpoint_saved && slot.resumable.ckpt_target > 0u &&
	    slot.resumable.prompt_pos == slot.resumable.ckpt_target) {
		save_slot_checkpoint(slot, slot.resumable.ckpt_target, slot.speculative_eligible,
		                     slot.cur_mtp_h_offset);
		slot.resumable.checkpoint_saved = true;
	}

	if (!is_last_chunk)
		return 0;

	/* Prompt finished: record prefill_ms, sample first token, enter Decoding or finish */
	slot.resumable.stats.prefill_ms = elapsed_ms(slot.resumable.prefill_t0, SteadyClock::now());
	slot.resumable.prefill_timing = false;
	if (eng_.opts_.dump_logits)
		slot.resumable.stats.last_logits.assign(batch_logits_.begin(),
		                                        batch_logits_.begin() + V);

	if (slot.resumable.item.req.max_tokens == 0u) {
		save_slot_checkpoint(slot, slot.resumable.pos, slot.speculative_eligible,
		                     slot.cur_mtp_h_offset);
		finish_slot(slot.id, 0, "");
		return 0;
	}

	eng_.refresh_kv_pool_stats();
	TokenLogprob first_lp;
	const bool first_wants_lp =
		slot.resumable.item.req.include_logprobs && slot.resumable.item.on_logprob;
	const bool first_wants_scope = static_cast<bool>(slot.resumable.item.on_scope_token) &&
	                               slot.resumable.item.req.scope_plan &&
	                               ((slot.resumable.item.req.scope_plan->flags &
	                                 scope::kScopeCaptureTokenStats) != 0u);
	const bool first_need_lp     = first_wants_lp || first_wants_scope;
	const int32_t first_tok =
		pf_used_compact ? sample_compact_row(batch_compact_rows_[0],
	                                             slot.resumable.eff_opts, slot.resumable.rng)
				: sample_request_token(batch_logits_.data(), V,
	                                               slot.resumable.item.req, slot.resumable.samp,
	                                               slot.resumable.eff_opts, slot.resumable.rng,
	                                               first_need_lp ? &first_lp : nullptr,
	                                               first_wants_scope ? 11u : 0u);
	ScopeStepTelemetry pf_telemetry;
	if (pf_scope_cap_ptr) {
		ComputeBackend *pf_head_be = use_pd_local
		                                     ? eng_.secondary_.get()
		                                     : head_backend_for_step(/*is_prefill=*/true);
		finalize_scope_telemetry(pf_head_be, pf_scope_plan, std::move(pf_scope_cap),
		                         pf_telemetry);
	}
	emit_token(slot, first_tok, first_need_lp ? &first_lp : nullptr,
		   pf_scope_cap_ptr ? &pf_telemetry : nullptr);
	slot.resumable.cur_tok = first_tok;
	feed_copy_history(slot, &first_tok, 1u);
	if (slot.resumable.pred_cursor.initialized())
		slot.resumable.pred_cursor.on_standard_token(first_tok,
		                                             slot.resumable.stats.generated_ids);

	if (should_stop_slot(slot, first_tok, /*check_context=*/true)) {
		if (is_req_cancelled(slot.resumable.item.req))
			slot.resumable.stats.cancelled = true;
		else if (!slot.resumable.stats.stopped_by_sequence)
			save_slot_checkpoint(slot, slot.resumable.pos, slot.speculative_eligible,
			                     slot.cur_mtp_h_offset);
		finish_slot(slot.id, 0, "");
		return 0;
	}

	if (slot.speculative_eligible && slot.id == 0u && eng_.opts_.mode == ExecMode::Speculative)
		arm_solo_spec_slot0(slot);

	slot.state         = SlotState::Decoding;
	slot.resumable.decode_t0 = SteadyClock::now();
	slot.resumable.decode_timing = true;
	update_status_gauges();
	return 0;
}

int DualGpuEngine::ExecState::commit_speculative_round_state(SlotCtx &slot,
						      const std::vector<int32_t> &verify_tokens,
						      uint32_t K,
						      uint32_t commit_idx,
						      bool done,
						      std::string *err)
{
	SpecDrafter *drafter = eng_.spec_drafter_.get();
	const bool is_external = (drafter && drafter->kind() == SpecDrafterKind::External);
	const bool target_has_rec = has_recurrent_state(eng_.cfg_);
	const bool draft_has_rec = is_external && has_recurrent_state(eng_.draft_cfg_);
	const uint32_t accepted_len = commit_idx + 1u;

	SpecCommitContext cctx{};
	cctx.verify_tokens = verify_tokens.data();
	cctx.K = K;
	cctx.commit_idx = commit_idx;
	cctx.slot_pos = slot.resumable.pos;
	cctx.done = done;
	cctx.taps_armed = slot.sidecar_taps;
	cctx.draft_zero_replay = slot.draft_zero_replay;
	cctx.draft_has_recurrent = draft_has_rec;
	cctx.cur_mtp_h_offset = slot.cur_mtp_h_offset;
	cctx.mtp_has_prev_h = slot.mtp_has_prev_h;

	SpecCommitOutcome cout{};
	int rc = 0;

	/*
	 * Same-GPU drafters (Sidecar tap promotion, MTP hidden export/refresh) must run BEFORE
	 * target replay overwrites staged taps or hidden states. External draft sync runs after
	 * target sync below.
	 */
	if (drafter && !is_external) {
		rc = drafter->commit_slot0_round(cctx, cout, err);
		if (rc != 0)
			return rc;
		if (cout.handoff_count > 0u) {
			slot.resumable.stats.handoff_total_us += cout.handoff_us;
			slot.resumable.stats.handoff_count += cout.handoff_count;
		}
		if (cout.next_mtp_has_prev_h) {
			slot.cur_mtp_h_offset = cout.next_mtp_h_offset;
			slot.mtp_has_prev_h = true;
		}
	}

	rc = eng_.primary_->bind_thread();
	if (rc == 0) {
		if (slot.target_zero_replay) {
			rc = eng_.primary_->commit_recurrent_slot(commit_idx);
		} else if (commit_idx < K && target_has_rec) {
			rc = eng_.primary_->rollback_recurrent_state();
			if (rc == 0 && eng_.cfg_.needs_ple_tokens())
				rc = eng_.primary_->set_ple_tokens(
					verify_tokens.data(), slot.resumable.pos, accepted_len);
			if (rc == 0)
				rc = eng_.primary_->embed_tokens(verify_tokens.data(), accepted_len);
			if (rc == 0)
				rc = eng_.primary_->run_layer_range(
					0u, eng_.cfg_.n_layers, slot.resumable.pos, accepted_len);
			if (rc == 0)
				rc = eng_.primary_->sync();
		}
	}
	if (rc != 0) {
		set_err(err, "speculative target state sync failed");
		return rc;
	}

	if (is_external) {
		rc = drafter->commit_slot0_round(cctx, cout, err);
		if (rc != 0)
			return rc;
	}
	if (cout.tap_commit_failed) {
		std::fprintf(stderr,
		             "cinder: sidecar tap commit failed (%d); decoding this request "
		             "without speculation\n",
		             cout.tap_commit_rc);
		transition_slot0_from_spec(slot);
	}
	return 0;
}

int DualGpuEngine::ExecState::run_speculative_round_slot0(SlotCtx &slot, std::string *err)
{
	SpecDrafter *drafter = eng_.spec_drafter_.get();
	if (!drafter) {
		transition_slot0_from_spec(slot);
		return run_decode_batch({0u}, err);
	}
	ComputeBackend *draft = eng_.draft_backend();
	const uint32_t V = eng_.cfg_.vocab_size;
	const uint32_t max_tokens = slot.resumable.item.req.max_tokens;
	const uint32_t remaining = max_tokens - slot.resumable.stats.generated_tokens;
	const uint32_t eff_ctx_len = eng_.effective_kv_seq_limit();
	if (slot.resumable.pos >= eff_ctx_len) {
		disable_spec_history_mode(slot);
		finish_slot(slot.id, 0, "");
		return 0;
	}
	const uint32_t ctx_left = eff_ctx_len - slot.resumable.pos;
	const uint32_t max_pkt_k = drafter->max_round_drafts(eng_.opts_.draft_tokens);
	const uint32_t hard_max_k = std::min<uint32_t>(
		{eng_.opts_.draft_tokens, remaining, ctx_left > 1u ? (ctx_left - 1u) : 0u, max_pkt_k});

	if (hard_max_k == 0u) {
		/* Only 1 context slot left: run 1 normal batched decode step on slot 0 */
		transition_slot0_from_spec(slot);
		return run_decode_batch({0u}, err);
	}

	bool adaptive_backed_off = false;
	uint32_t K = resolve_adaptive_draft_k(eng_.opts_, slot.resumable.adaptive_ctrl, hard_max_k,
	                                      count_active_slots(), adaptive_backed_off);

	int rc = apply_loras_for_step(slot.resumable.item.resolved_loras, /*include_primary=*/true,
	                              /*include_secondary=*/false, err);
	if (rc != 0)
		return rc;
	if (!slot.target_zero_replay && has_recurrent_state(eng_.cfg_)) {
		rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->snapshot_recurrent_state();
		if (rc != 0) {
			set_err(err, "speculative target snapshot_recurrent_state failed");
			return rc;
		}
	}
	rc = drafter->prepare_round_state(slot.draft_zero_replay,
	                                  has_recurrent_state(eng_.draft_cfg_), err);
	if (rc != 0)
		return rc;

	const bool stochastic = is_stochastic_temperature(slot.resumable.eff_opts.temperature);
	draft_logits_.resize(V);
	verify_tokens_.resize(K + 1u);
	verify_tokens_[0] = slot.resumable.cur_tok;
	if (stochastic)
		draft_probs_.resize(K);
	else
		draft_probs_.clear();

	rc = draft->bind_thread();
	if (rc != 0) {
		set_err(err, "speculative draft bind_thread failed");
		return rc;
	}

	/*
	 * A constrained request drafts under its grammar: draft logits are masked and the constraint advances
	 * with every draft, then it is rewound so verification re-advances it with the tokens actually emitted.
	 * The guard rewinds on a failed draft step too, so an error never leaves unemitted drafts accepted.
	 */
	TokenConstraint *constraint = slot.resumable.item.req.constraint.get();
	ScopedConstraintCheckpoint window(constraint);
	const auto t_draft_0 = SteadyClock::now();
	bool       ngram_miss = false;
	double draft_ms = 0.0;

	SpecProposeContext pctx{};
	pctx.anchor_token = slot.resumable.cur_tok;
	pctx.pos = slot.resumable.pos;
	pctx.max_drafts = K;
	pctx.vocab_size = V;
	pctx.stochastic = stochastic;
	pctx.eff_opts = &slot.resumable.eff_opts;
	pctx.rng = &slot.resumable.rng;
	pctx.constraint = constraint;
	pctx.tokenizer = &eng_.tok_;
	pctx.copy_matcher = &slot.resumable.copy_matcher;
	pctx.hybrid_cfg = &eng_.opts_.hybrid_draft;
	pctx.hybrid_copy_allowed = hybrid_copy_enabled(slot);
	pctx.hybrid_max_k = std::min<uint32_t>({spec_max_verify_rows(eng_.opts_) - 1u, remaining,
	                                        ctx_left > 1u ? (ctx_left - 1u) : 0u});
	pctx.active_slots = count_active_slots();
	pctx.ngram_min_match = eng_.opts_.ngram_min_match;
	pctx.cur_mtp_h_offset = slot.cur_mtp_h_offset;
	pctx.mtp_has_prev_h = slot.mtp_has_prev_h;
	pctx.scratch_logits = &draft_logits_;

	if (K == 0u) {
		rc = drafter->maintain_on_zero_draft(pctx, err);
		if (rc != 0)
			return rc;
		verify_tokens_.resize(1u);
		draft_probs_.clear();
	} else {
		SpecProposeOutcome pout{};
		std::string propose_err;
		rc = drafter->propose_slot0_round(pctx, pout, &propose_err);
		if (rc != 0) {
			if (drafter->fallback_to_plain_on_propose_error()) {
				std::fprintf(stderr,
				             "cinder: speculative draft failed (%d%s%s); decoding "
				             "this request without speculation\n",
				             rc, propose_err.empty() ? "" : ": ",
				             propose_err.c_str());
				window.restore();
				transition_slot0_from_spec(slot);
				return run_decode_batch({0u}, err);
			}
			set_err(err, !propose_err.empty() ? propose_err
			                                  : "speculative draft step failed (" +
			                                            std::to_string(rc) + ")");
			return rc;
		}
		K = static_cast<uint32_t>(pout.tokens.size());
		ngram_miss = pout.ngram_miss;
		verify_tokens_.resize(K + 1u);
		verify_tokens_[0] = slot.resumable.cur_tok;
		for (uint32_t i = 0u; i < K; i++)
			verify_tokens_[i + 1u] = pout.tokens[i];
		draft_probs_ = std::move(pout.draft_probs);
		const auto t_draft_1 = SteadyClock::now();
		if (pout.counts_draft_time && K > 0u) {
			draft_ms = std::chrono::duration<double, std::milli>(t_draft_1 - t_draft_0)
			                   .count();
		}
	}
	window.restore();
	if (constraint)
		verify_tokens_.resize(K + 1u);

	const uint32_t verify_end_pos = slot.resumable.pos + K;
	const BatchItem verify_item{0u, verify_end_pos};
	rc = eng_.primary_->bind_thread();
	if (rc == 0)
		rc = eng_.primary_->reserve_batch_kv_blocks(&verify_item, 1u);
	if (rc == -ENOSPC) {
		const uint32_t cur_blks = KvBlockPool::blocks_for_tokens(slot.resumable.pos);
		const uint32_t need_blks = KvBlockPool::blocks_for_tokens(verify_end_pos + 1u);
		const uint32_t deficit = (need_blks > cur_blks) ? (need_blks - cur_blks) : 1u;
		if (try_grow_kv_pool(deficit) == 0) {
			rc = eng_.primary_->bind_thread();
			if (rc == 0)
				rc = eng_.primary_->reserve_batch_kv_blocks(&verify_item, 1u);
		}
	}
	if (rc == -ENOSPC) {
		transition_slot0_from_spec(slot);
		return run_decode_batch({0u}, err);
	}
	if (rc != 0) {
		set_err(err, "speculative target reserve_batch_kv_blocks failed (" +
		                     std::to_string(rc) + ")");
		return rc;
	}

	const uint32_t spec_compact_topk = compact_topk_needed(
		slot.resumable.item.req, slot.resumable.samp, slot.resumable.eff_opts,
		eng_.opts_.head_screen, eng_.opts_.dump_logits);
	bool spec_used_compact = false;
	const auto t_verify_0 = SteadyClock::now();
	rc = eng_.primary_->bind_thread();
	if (rc == 0 && eng_.cfg_.needs_ple_tokens())
		rc = eng_.primary_->set_ple_tokens(verify_tokens_.data(), slot.resumable.pos,
		                                   K + 1u);
	if (rc == 0)
		rc = eng_.primary_->embed_tokens(verify_tokens_.data(), K + 1u);
	if (rc == 0)
		rc = eng_.primary_->run_layer_range(0u, eng_.cfg_.n_layers, slot.resumable.pos,
		                                    K + 1u);
	if (rc == 0)
		rc = topology_detail::call_lm_head(
			eng_.primary_.get(), K + 1u, false, spec_compact_topk, verify_logits_,
			static_cast<size_t>(K + 1u) * V, verify_compact_rows_, spec_used_compact);
	if (rc == 0)
		rc = eng_.primary_->sync();
	if (rc != 0) {
		set_err(err, "speculative target verify failed (" + std::to_string(rc) + ")");
		return rc;
	}
	const auto   t_verify_1 = SteadyClock::now();
	const double verify_ms  = std::chrono::duration<double, std::milli>(t_verify_1 - t_verify_0).count();

	uint32_t n_accepted = 0u;
	int32_t bonus_tok = 0;
	if (constraint) {
		/* Rows are masked in place; dump_logits reports the raw target logits like the batched path does. */
		if (eng_.opts_.dump_logits)
			verify_raw_logits_.assign(verify_logits_.begin(), verify_logits_.end());
		verify_constrained_drafts(
			*constraint, eng_.tok_, verify_logits_.data(), V, verify_tokens_.data(), K,
			remaining, slot.resumable.eff_opts, stochastic, draft_probs_,
			slot.resumable.rng, target_p_, residual_p_, n_accepted, bonus_tok);
	} else if (spec_used_compact) {
		verify_compact_speculative_drafts(verify_compact_rows_.data(), V,
		                                  verify_tokens_.data(), K, slot.resumable.eff_opts,
		                                  stochastic, draft_probs_, slot.resumable.rng,
		                                  n_accepted, bonus_tok);
	} else {
		verify_speculative_drafts(verify_logits_.data(), V, verify_tokens_.data(), K,
		                          slot.resumable.eff_opts, stochastic, draft_probs_,
		                          slot.resumable.rng, target_p_, residual_p_, n_accepted,
		                          bonus_tok);
	}

	if (K > 0u) {
		slot.resumable.stats.spec_rounds++;
		slot.resumable.stats.spec_drafted += K;
		slot.resumable.stats.spec_accepted += n_accepted;
	}
	if (K > 0u || adaptive_backed_off || ngram_miss) {
		if (!ngram_miss)
			slot.resumable.adaptive_ctrl.observe_round(K, n_accepted, draft_ms,
			                                           verify_ms);
		else if (verify_ms > 0.0)
			slot.resumable.adaptive_ctrl.observe_round(0u, 0u, 0.0, verify_ms);
	}

	eng_.refresh_kv_pool_stats();
	bool done = false;
	uint32_t last_logit_idx = n_accepted;

	for (uint32_t i = 0u; i < n_accepted; i++) {
		const int32_t tok = verify_tokens_[i + 1u];
		last_logit_idx = i;
		emit_token(slot, tok);
		if (should_stop_slot(slot, tok, /*check_context=*/false)) {
			if (is_req_cancelled(slot.resumable.item.req))
				slot.resumable.stats.cancelled = true;
			done = true;
			break;
		}
	}

	if (!done && slot.resumable.stats.generated_tokens < max_tokens) {
		last_logit_idx = n_accepted;
		emit_token(slot, bonus_tok);
		if (should_stop_slot(slot, bonus_tok, /*check_context=*/false)) {
			if (is_req_cancelled(slot.resumable.item.req))
				slot.resumable.stats.cancelled = true;
			done = true;
		}
	}

	if (eng_.opts_.dump_logits) {
		const std::vector<float> &rows = constraint ? verify_raw_logits_ : verify_logits_;
		const float *src = rows.data() + static_cast<size_t>(last_logit_idx) * V;
		slot.resumable.stats.last_logits.assign(src, src + V);
	}

	const uint32_t commit_idx = done ? last_logit_idx : n_accepted;
	const uint32_t accepted_prefix_len = commit_idx + 1u;

	bool state_committed = false;
	if (!done ||
	    (!slot.resumable.stats.cancelled && !slot.resumable.stats.stopped_by_sequence &&
	     eng_.prefix_cache_ && eng_.prefix_cache_->enabled())) {
		rc = commit_speculative_round_state(slot, verify_tokens_, K, commit_idx, done, err);
		if (rc != 0)
			return rc;
		state_committed = true;
	}

	const uint32_t prev_pos = slot.resumable.pos;
	for (uint32_t j = 0u; j < accepted_prefix_len; j++)
		slot.resumable.processed.push_back(prefix_key_for_token(
			slot.resumable.item.lora_sig, slot.resumable.item.prompt_cache_salt,
			verify_tokens_[j]));
	slot.resumable.pos += accepted_prefix_len;
	slot.resumable.cur_tok = bonus_tok;
	if (!done && hybrid_copy_enabled(slot)) {
		/* The history already ends with the anchor: add the accepted drafts and the new anchor. */
		if (commit_idx > 0u)
			slot.resumable.copy_matcher.append_tokens(verify_tokens_.data() + 1u,
			                                          commit_idx);
		slot.resumable.copy_matcher.append_tokens(&bonus_tok, 1u);
	}

	/*
	 * Seal full 16-token KV blocks ONLY after acceptance for [prev_pos, prev_pos + accepted],
	 * and trim any trailing unhashed blocks allocated for rejected draft tokens.
	 */
	if (!slot.resumable.stats.cancelled) {
		const uint32_t keep_blks = KvBlockPool::blocks_for_tokens(slot.resumable.pos);
		const bool sec_kv = drafter->owns_secondary_kv_blocks() && state_committed;
		if (commit_idx < K && eng_.primary_->bind_thread() == 0)
			eng_.primary_->truncate_slot_kv_blocks(0u, keep_blks);
		if (sec_kv && commit_idx < K)
			drafter->truncate_kv_on_reject(keep_blks);
		commit_slot_kv_blocks(0u, slot.resumable.processed.data(), prev_pos,
		                      accepted_prefix_len, sec_kv);
	}

	if (done || slot.resumable.pos >= eff_ctx_len) {
		disable_spec_history_mode(slot);
		if (!slot.resumable.stats.cancelled && !slot.resumable.stats.stopped_by_sequence &&
		    slot.resumable.pos < eng_.opts_.context_len)
			save_slot_checkpoint(slot, slot.resumable.pos, true, slot.cur_mtp_h_offset);
		finish_slot(slot.id, 0, "");
	}
	return 0;
}

bool DualGpuEngine::ExecState::is_slot_multislot_spec_eligible(const SlotCtx &sl) const
{
	return sl.state == SlotState::Decoding && !sl.resumable.item.req.include_logprobs &&
	       !sl.resumable.item.on_scope_token && sl.resumable.item.req.scope_plan == nullptr &&
	       !sl.resumable.samp.penalties_active &&
	       !sampling_filters_from_options(sl.resumable.eff_opts).has_xtc();
}

bool DualGpuEngine::ExecState::is_slot_prediction_verify_eligible(const SlotCtx &sl) const
{
	return is_slot_multislot_spec_eligible(sl) && !sl.resumable.item.req.constraint &&
	       sl.resumable.pred_cursor.active();
}

bool DualGpuEngine::ExecState::mode_supports_prediction_verify() const
{
	return topology_ && topology_->supports_prediction_verify();
}

bool DualGpuEngine::ExecState::has_multislot_spec_active() const
{
	const bool ngram_ok =
		eng_.opts_.mode == ExecMode::Speculative &&
		eng_.opts_.draft_mode == DraftMode::Ngram &&
		model_supports_verify_batched(eng_.cfg_) && !eng_.opts_.dump_logits &&
		!verify_batched_unsupported_;
	const bool pred_ok = mode_supports_prediction_verify();
	if (!ngram_ok && !pred_ok)
		return false;

	const uint32_t act = count_active_slots();
	const bool ngram_conc_ok =
		ngram_ok && (eng_.opts_.hybrid_draft.max_spec_concurrency == 0u ||
		             act < eng_.opts_.hybrid_draft.max_spec_concurrency);
	for (const auto &s : slots_) {
		if (!is_slot_multislot_spec_eligible(*s))
			continue;
		const bool slot_wants_verify =
			ngram_conc_ok || (pred_ok && is_slot_prediction_verify_eligible(*s));
		if (!slot_wants_verify)
			continue;
		bool group_ok = true;
		for (const auto &other : slots_) {
			if (other->state == SlotState::Decoding &&
			    lora_bindings_equal(s->resumable.item.resolved_loras,
			                        other->resumable.item.resolved_loras) &&
			    !is_slot_multislot_spec_eligible(*other)) {
				group_ok = false;
				break;
			}
		}
		if (group_ok)
			return true;
	}
	return false;
}

bool DualGpuEngine::ExecState::debug_slot_hold_curve(uint32_t slot_id, SpecHoldCostCurve &out_curve,
                                                     uint32_t *out_current_k) const
{
	if (slot_id >= slots_.size())
		return false;
	const auto &sl = *slots_[slot_id];
	if (sl.state == SlotState::Empty)
		return false;
	out_curve = sl.resumable.adaptive_ctrl.curve();
	if (out_current_k) {
		*out_current_k = sl.resumable.adaptive_ctrl.current_k(
			count_active_slots(), eng_.opts_.hybrid_draft.max_spec_concurrency);
	}
	return true;
}

bool DualGpuEngine::ExecState::can_multislot_spec(const std::vector<uint32_t> &group) const
{
	if (group.empty())
		return false;
	const bool ngram_ok =
		eng_.opts_.mode == ExecMode::Speculative &&
		eng_.opts_.draft_mode == DraftMode::Ngram &&
		model_supports_verify_batched(eng_.cfg_) && !eng_.opts_.dump_logits &&
		!verify_batched_unsupported_;
	const uint32_t act = count_active_slots();
	const bool ngram_active =
		ngram_ok && (eng_.opts_.hybrid_draft.max_spec_concurrency == 0u ||
		             act < eng_.opts_.hybrid_draft.max_spec_concurrency);
	const bool pred_ok = mode_supports_prediction_verify();
	if (!ngram_active && !pred_ok)
		return false;
	bool any_pred = false;
	for (uint32_t sid : group) {
		const auto &sl = *slots_[sid];
		if (!is_slot_multislot_spec_eligible(sl))
			return false;
		if (pred_ok && is_slot_prediction_verify_eligible(sl))
			any_pred = true;
	}
	return ngram_active || any_pred;
}

int DualGpuEngine::ExecState::run_speculative_round_batched(const std::vector<uint32_t> &group,
                                                            std::string *err)
{
	const uint32_t B = static_cast<uint32_t>(group.size());
	const uint32_t V = eng_.cfg_.vocab_size;
	const uint32_t eff_ctx_len = eng_.effective_kv_seq_limit();
	const uint32_t act_slots = count_active_slots();

	struct SlotDraftPlan {
		uint32_t sid = 0u;
		uint32_t K = 0u;
		uint32_t row_offset = 0u;
		uint32_t remaining = 0u;
		bool stochastic = false;
		bool adaptive_backed_off = false;
		bool ngram_miss = false;
		bool from_prediction = false;
		std::vector<int32_t> verify_tokens;
		std::vector<std::vector<float>> draft_probs;
	};

	std::vector<SlotDraftPlan> plans(B);
	std::vector<BatchItem> items;
	std::vector<int32_t> all_tokens;
	items.reserve(B * 4u);
	all_tokens.reserve(B * 4u);

	uint32_t total_drafted = 0u;
	for (uint32_t bi = 0u; bi < B; bi++) {
		const uint32_t sid = group[bi];
		auto &slot = *slots_[sid];
		auto &pl = plans[bi];
		pl.sid = sid;
		pl.row_offset = static_cast<uint32_t>(items.size());
		pl.stochastic = is_stochastic_temperature(slot.resumable.eff_opts.temperature);
		pl.remaining =
			(slot.resumable.item.req.max_tokens > slot.resumable.stats.generated_tokens)
				? (slot.resumable.item.req.max_tokens -
		                   slot.resumable.stats.generated_tokens)
				: 0u;
		const uint32_t ctx_left = (eff_ctx_len > slot.resumable.pos)
		                                  ? (eff_ctx_len - slot.resumable.pos)
		                                  : 0u;
		const uint32_t slots_left = B - bi;
		const uint32_t budget_items =
			(kMaxVerifyBatchItems > items.size() + slots_left)
				? static_cast<uint32_t>(kMaxVerifyBatchItems - items.size() -
		                                        slots_left)
				: 0u;
		const bool ngram_slot_ok =
			eng_.opts_.mode == ExecMode::Speculative &&
			eng_.opts_.draft_mode == DraftMode::Ngram &&
			(eng_.opts_.hybrid_draft.max_spec_concurrency == 0u ||
			 act_slots < eng_.opts_.hybrid_draft.max_spec_concurrency);
		TokenConstraint *constraint = slot.resumable.item.req.constraint.get();
		ScopedConstraintCheckpoint window(constraint);
		uint32_t K = 0u;
		SpecProposeContext bctx{};
		bctx.anchor_token = slot.resumable.cur_tok;
		bctx.pos = slot.resumable.pos;
		bctx.vocab_size = V;
		bctx.stochastic = pl.stochastic;
		bctx.constraint = constraint;
		bctx.tokenizer = &eng_.tok_;
		bctx.copy_matcher = &slot.resumable.copy_matcher;
		bctx.ngram_min_match = eng_.opts_.ngram_min_match;
		bctx.pred_cursor = &slot.resumable.pred_cursor;

		SpecProposeOutcome bout{};
		if (is_slot_prediction_verify_eligible(slot)) {
			const uint32_t pred_cap = std::max<uint32_t>(8u, eng_.opts_.draft_tokens);
			bctx.max_drafts = std::min<uint32_t>({pred_cap, pl.remaining,
			                                      ctx_left > 1u ? (ctx_left - 1u) : 0u,
			                                      budget_items});
			if (bctx.max_drafts > 0u && pred_drafter_ &&
			    pred_drafter_->propose_slot0_round(bctx, bout, err) == 0) {
				K = static_cast<uint32_t>(bout.tokens.size());
				pl.from_prediction = (K > 0u);
			}
		} else if (ngram_slot_ok) {
			const uint32_t hard_k = std::min<uint32_t>(
				{eng_.opts_.draft_tokens, pl.remaining,
			         ctx_left > 1u ? (ctx_left - 1u) : 0u, budget_items});
			bctx.max_drafts =
				resolve_adaptive_draft_k(eng_.opts_, slot.resumable.adaptive_ctrl,
			                                 hard_k, act_slots, pl.adaptive_backed_off);
			if (bctx.max_drafts > 0u && eng_.spec_drafter_ &&
			    eng_.spec_drafter_->propose_slot0_round(bctx, bout, err) == 0) {
				K = static_cast<uint32_t>(bout.tokens.size());
				pl.ngram_miss = bout.ngram_miss;
			}
		}
		pl.verify_tokens.resize(K + 1u);
		pl.verify_tokens[0] = slot.resumable.cur_tok;
		for (uint32_t i = 0u; i < K; i++)
			pl.verify_tokens[i + 1u] = bout.tokens[i];
		pl.draft_probs = std::move(bout.draft_probs);
		window.restore();
		pl.K = K;
		total_drafted += K;
		for (uint32_t i = 0u; i <= K; i++) {
			items.push_back(BatchItem{sid, slot.resumable.pos + i});
			all_tokens.push_back(pl.verify_tokens[i]);
		}
	}

	/* If no slot found an n-gram match, delegate cleanly to standard batched decode. */
	if (total_drafted == 0u) {
		int drc = run_decode_batch(group, err);
		if (drc == 0) {
			for (const auto &pl : plans) {
				if (pl.adaptive_backed_off &&
				    slots_[pl.sid]->state == SlotState::Decoding) {
					slots_[pl.sid]->resumable.adaptive_ctrl.observe_round(
						0u, 0u, 0.0, 0.0);
				}
			}
		}
		return drc;
	}

	const uint32_t total_items = static_cast<uint32_t>(items.size());
	int rc = eng_.primary_->bind_thread();
	if (rc == 0)
		rc = eng_.primary_->reserve_batch_kv_blocks(items.data(), total_items);
	if (rc == -ENOSPC) {
		uint32_t deficit = 0u;
		for (const auto &pl : plans) {
			const uint32_t cur_blks =
				KvBlockPool::blocks_for_tokens(slots_[pl.sid]->resumable.pos);
			const uint32_t need_blks = KvBlockPool::blocks_for_tokens(
				slots_[pl.sid]->resumable.pos + pl.K + 1u);
			if (need_blks > cur_blks)
				deficit += (need_blks - cur_blks);
		}
		if (try_grow_kv_pool(std::max<uint32_t>(1u, deficit)) == 0) {
			rc = eng_.primary_->bind_thread();
			if (rc == 0)
				rc = eng_.primary_->reserve_batch_kv_blocks(items.data(),
				                                            total_items);
		}
	}
	if (rc == -ENOSPC)
		return run_decode_batch(group, err);
	if (rc != 0) {
		set_err(err, "multi-slot spec reserve_batch_kv_blocks failed (" +
		                     std::to_string(rc) + ")");
		return rc;
	}

	auto release_draft_kv_blocks = [&]() {
		if (eng_.primary_->bind_thread() == 0) {
			for (const auto &pl : plans) {
				if (pl.K > 0u) {
					eng_.primary_->truncate_slot_kv_blocks(
						pl.sid, KvBlockPool::blocks_for_tokens(
								slots_[pl.sid]->resumable.pos));
				}
			}
		}
		eng_.refresh_kv_pool_stats();
	};

	rc = apply_loras_for_step(slots_[group[0]]->resumable.item.resolved_loras,
	                          /*include_primary=*/true,
	                          /*include_secondary=*/false, err);
	if (rc != 0) {
		release_draft_kv_blocks();
		return rc;
	}

	uint32_t batch_compact_topk = 0u;
	if (eng_.opts_.head_screen != HeadScreenMode::Off && !eng_.opts_.dump_logits) {
		bool all_ok = true;
		for (uint32_t bi = 0u; bi < B; bi++) {
			const auto &sl = *slots_[group[bi]];
			const uint32_t need_k = compact_topk_needed(
				sl.resumable.item.req, sl.resumable.samp, sl.resumable.eff_opts,
				eng_.opts_.head_screen, eng_.opts_.dump_logits);
			if (need_k == 0u) {
				all_ok = false;
				break;
			}
			batch_compact_topk = std::max(batch_compact_topk, need_k);
		}
		if (!all_ok)
			batch_compact_topk = 0u;
	}

	bool used_compact = false;
	const auto t_verify_0 = SteadyClock::now();
	rc = eng_.primary_->bind_thread();
	if (rc == 0 && eng_.cfg_.needs_ple_tokens())
		rc = eng_.primary_->set_ple_tokens_batched(items.data(), all_tokens.data(),
		                                           total_items);
	if (rc == 0)
		rc = eng_.primary_->embed_tokens(all_tokens.data(), total_items);
	if (rc == 0) {
		rc = force_verify_batched_enotsup_
		             ? -ENOTSUP
		             : eng_.primary_->run_layer_range_verify_batched(
				       0u, eng_.cfg_.n_layers, items.data(), total_items);
	}
	if (rc == -ENOTSUP) {
		release_draft_kv_blocks();
		verify_batched_unsupported_ = true;
		update_status_gauges();
		return run_decode_batch(group, err);
	}
	if (rc == 0)
		rc = topology_detail::call_lm_head(
			eng_.primary_.get(), total_items, false, batch_compact_topk, verify_logits_,
			static_cast<size_t>(total_items) * V, verify_compact_rows_, used_compact);
	if (rc == 0)
		rc = eng_.primary_->sync();
	if (rc != 0) {
		release_draft_kv_blocks();
		set_err(err, "multi-slot speculative verify failed (" + std::to_string(rc) + ")");
		return rc;
	}
	const auto t_verify_1 = SteadyClock::now();
	const double verify_ms =
		std::chrono::duration<double, std::milli>(t_verify_1 - t_verify_0).count();
	const double single_slot_verify_ms = (B == 1u) ? verify_ms : 0.0;

	spec_mode_active_.store(true, std::memory_order_relaxed);
	eng_.refresh_kv_pool_stats();

	for (uint32_t bi = 0u; bi < B; bi++) {
		auto &pl = plans[bi];
		auto &slot = *slots_[pl.sid];
		TokenConstraint *constraint = slot.resumable.item.req.constraint.get();

		uint32_t n_accepted = 0u;
		int32_t bonus_tok = 0;
		if (constraint) {
			float *slot_logits =
				verify_logits_.data() + static_cast<size_t>(pl.row_offset) * V;
			verify_constrained_drafts(*constraint, eng_.tok_, slot_logits, V,
			                          pl.verify_tokens.data(), pl.K, pl.remaining,
			                          slot.resumable.eff_opts, pl.stochastic,
			                          pl.draft_probs, slot.resumable.rng, target_p_,
			                          residual_p_, n_accepted, bonus_tok);
		} else if (used_compact) {
			verify_compact_speculative_drafts(
				verify_compact_rows_.data() + pl.row_offset, V,
				pl.verify_tokens.data(), pl.K, slot.resumable.eff_opts,
				pl.stochastic, pl.draft_probs, slot.resumable.rng, n_accepted,
				bonus_tok);
		} else {
			float *slot_logits =
				verify_logits_.data() + static_cast<size_t>(pl.row_offset) * V;
			verify_speculative_drafts(slot_logits, V, pl.verify_tokens.data(), pl.K,
			                          slot.resumable.eff_opts, pl.stochastic,
			                          pl.draft_probs, slot.resumable.rng, target_p_,
			                          residual_p_, n_accepted, bonus_tok);
		}

		if (pl.K > 0u) {
			slot.resumable.stats.spec_rounds++;
			slot.resumable.stats.spec_drafted += pl.K;
			slot.resumable.stats.spec_accepted += n_accepted;
		}
		if (!pl.from_prediction) {
			if (pl.K > 0u || pl.adaptive_backed_off)
				slot.resumable.adaptive_ctrl.observe_round(pl.K, n_accepted, 0.0,
				                                           single_slot_verify_ms);
			else if (pl.ngram_miss && single_slot_verify_ms > 0.0)
				slot.resumable.adaptive_ctrl.observe_round(0u, 0u, 0.0,
				                                           single_slot_verify_ms);
		}

		bool done = false;
		bool stopped_in_drafts = false;
		uint32_t emitted_accepted = 0u;
		uint32_t last_logit_idx = n_accepted;
		for (uint32_t i = 0u; i < n_accepted; i++) {
			const int32_t tok = pl.verify_tokens[i + 1u];
			last_logit_idx = i;
			emit_token(slot, tok);
			emitted_accepted++;
			if (!pl.from_prediction && slot.resumable.pred_cursor.initialized())
				slot.resumable.pred_cursor.on_standard_token(
					tok, slot.resumable.stats.generated_ids);
			if (should_stop_slot(slot, tok, /*check_context=*/false)) {
				if (is_req_cancelled(slot.resumable.item.req))
					slot.resumable.stats.cancelled = true;
				done = true;
				stopped_in_drafts = true;
				break;
			}
		}
		if (!done &&
		    slot.resumable.stats.generated_tokens < slot.resumable.item.req.max_tokens) {
			last_logit_idx = n_accepted;
			emit_token(slot, bonus_tok);
			if (!pl.from_prediction && slot.resumable.pred_cursor.initialized())
				slot.resumable.pred_cursor.on_standard_token(
					bonus_tok, slot.resumable.stats.generated_ids);
			if (should_stop_slot(slot, bonus_tok, /*check_context=*/false)) {
				if (is_req_cancelled(slot.resumable.item.req))
					slot.resumable.stats.cancelled = true;
				done = true;
			}
		}

		if (pl.from_prediction) {
			const uint32_t eff_drafted = stopped_in_drafts ? emitted_accepted : pl.K;
			slot.resumable.pred_cursor.on_verify_result(
				eff_drafted, emitted_accepted, done ? -1 : bonus_tok,
				slot.resumable.stats.generated_ids);
			const PredictionStats pstats = slot.resumable.pred_cursor.stats();
			slot.resumable.stats.accepted_prediction_tokens = pstats.accepted_tokens;
			slot.resumable.stats.rejected_prediction_tokens = pstats.rejected_tokens;
		}

		const uint32_t commit_idx = done ? last_logit_idx : n_accepted;
		const uint32_t accepted_prefix_len = commit_idx + 1u;
		const uint32_t prev_pos = slot.resumable.pos;
		for (uint32_t j = 0u; j < accepted_prefix_len; j++)
			slot.resumable.processed.push_back(prefix_key_for_token(
				slot.resumable.item.lora_sig, slot.resumable.item.prompt_cache_salt,
				pl.verify_tokens[j]));
		slot.resumable.pos += accepted_prefix_len;
		slot.resumable.cur_tok = bonus_tok;

		if (!done && hybrid_copy_enabled(slot)) {
			if (commit_idx > 0u)
				slot.resumable.copy_matcher.append_tokens(
					pl.verify_tokens.data() + 1u, commit_idx);
			slot.resumable.copy_matcher.append_tokens(&bonus_tok, 1u);
		}

		if (!slot.resumable.stats.cancelled) {
			const uint32_t keep_blks =
				KvBlockPool::blocks_for_tokens(slot.resumable.pos);
			if (commit_idx < pl.K && eng_.primary_->bind_thread() == 0)
				eng_.primary_->truncate_slot_kv_blocks(pl.sid, keep_blks);
			commit_slot_kv_blocks(pl.sid, slot.resumable.processed.data(), prev_pos,
			                      accepted_prefix_len, false);
		}

		if (done || slot.resumable.pos >= eff_ctx_len) {
			if (!slot.resumable.stats.cancelled &&
			    !slot.resumable.stats.stopped_by_sequence &&
			    slot.resumable.pos < eng_.opts_.context_len)
				save_slot_checkpoint(slot, slot.resumable.pos, false);
			finish_slot(pl.sid, 0, "");
		}
	}
	return 0;
}

int DualGpuEngine::ExecState::run_decode_batches_grouped(const std::vector<uint32_t> &dec_slots,
                                                         std::string *err)
{
	if (dec_slots.empty())
		return 0;
	auto run_group = [&](const std::vector<uint32_t> &g, std::string *gerr) -> int {
		if (can_multislot_spec(g))
			return run_speculative_round_batched(g, gerr);
		return run_decode_batch(g, gerr);
	};
	/* Fast path: single homogeneous group when all decoding slots share the same LoRA bindings */
	const auto &first_b = slots_[dec_slots[0]]->resumable.item.resolved_loras;
	bool all_same = true;
	for (size_t i = 1u; i < dec_slots.size(); i++) {
		if (!lora_bindings_equal(first_b,
		                         slots_[dec_slots[i]]->resumable.item.resolved_loras)) {
			all_same = false;
			break;
		}
	}
	if (all_same)
		return run_group(dec_slots, err);

	/* Partition active decoding slots into homogeneous sub-batches by active LoRA set */
	std::vector<std::vector<uint32_t>> groups;
	for (uint32_t sid : dec_slots) {
		const auto &b = slots_[sid]->resumable.item.resolved_loras;
		bool placed = false;
		for (auto &g : groups) {
			if (lora_bindings_equal(b, slots_[g[0]]->resumable.item.resolved_loras)) {
				g.push_back(sid);
				placed = true;
				break;
			}
		}
		if (!placed)
			groups.push_back({sid});
	}
	for (const auto &g : groups) {
		std::string gerr;
		int rc = run_group(g, &gerr);
		if (rc != 0) {
			set_err(err, gerr);
			for (uint32_t sid : g)
				finish_slot(sid, rc, gerr);
		}
	}
	return 0;
}

int DualGpuEngine::ExecState::run_decode_batch(const std::vector<uint32_t> &dec_slots_in, std::string *err)
{
	std::vector<uint32_t> dec_slots = dec_slots_in;
	BatchItem items[kMaxBatchSlots];
	int32_t   toks[kMaxBatchSlots];
	uint32_t  B = 0u;

	if (topology_) {
		std::vector<BatchItem> probe_items(dec_slots.size());
		std::vector<int32_t> probe_toks(dec_slots.size());
		for (size_t i = 0u; i < dec_slots.size(); ++i) {
			const auto &sl = *slots_[dec_slots[i]];
			probe_items[i] = BatchItem{sl.id, sl.resumable.pos};
			probe_toks[i] = sl.resumable.cur_tok;
		}
		const int rb_rc = topology_->prepare_decode_step(dec_slots, probe_items.data(),
		                                                 probe_toks.data(), err);
		if (rb_rc != 0)
			return rb_rc;
	}

	/* Atomically reserve KV blocks across primary (+ secondary in LayerSplit), preempting on -ENOSPC */
	for (;;) {
		dec_slots.erase(
			std::remove_if(dec_slots.begin(), dec_slots.end(),
				       [&](uint32_t sid) { return slots_[sid]->state != SlotState::Decoding; }),
			dec_slots.end());
		B = static_cast<uint32_t>(dec_slots.size());
		if (B == 0u)
			return 0;
		for (uint32_t i = 0u; i < B; i++) {
			const auto &slot = *slots_[dec_slots[i]];
			items[i] = BatchItem{slot.id, slot.resumable.pos};
			toks[i] = slot.resumable.cur_tok;
		}
		bool preempted_any = false;
		int rrc = reserve_or_preempt(items, B, preempted_any, err, UINT32_MAX, /*decode_phase=*/true);
		if (rrc != 0)
			return rrc;
		if (!preempted_any)
			break;
	}

	const uint32_t V = eng_.cfg_.vocab_size;
	uint32_t dec_compact_topk = 0u;
	if (eng_.opts_.head_screen != HeadScreenMode::Off && !eng_.opts_.dump_logits) {
		bool all_ok = true;
		for (uint32_t i = 0u; i < B; i++) {
			const auto &sl = *slots_[dec_slots[i]];
			const uint32_t need_k = compact_topk_needed(
				sl.resumable.item.req, sl.resumable.samp, sl.resumable.eff_opts,
				eng_.opts_.head_screen, eng_.opts_.dump_logits);
			if (need_k == 0u) {
				all_ok = false;
				dec_compact_topk = 0u;
				break;
			}
			dec_compact_topk = std::max(dec_compact_topk, need_k);
		}
		if (!all_ok)
			dec_compact_topk = 0u;
	}
	bool dec_used_compact = false;
	if (dec_compact_topk == 0u)
		batch_logits_.resize(static_cast<size_t>(B) * V);

	bool include_primary_lora = true;
	bool include_secondary_lora = false;
	if (topology_)
		topology_->lora_targets(/*is_eval_utility=*/false, /*use_decode_backend=*/false,
		                        include_primary_lora, include_secondary_lora);
	int rc = apply_loras_for_step(slots_[dec_slots[0]]->resumable.item.resolved_loras,
	                              include_primary_lora, include_secondary_lora, err);
	if (rc != 0)
		return rc;

	bool any_dec_scope   = false;
	bool any_dec_capture = false;
	const scope::ScopePlan *dec_plans[kMaxBatchSlots]{};
	scope::ScopeStepCapture *dec_cap_ptrs[kMaxBatchSlots]{};
	std::vector<scope::ScopeStepCapture> dec_caps;
	for (uint32_t i = 0u; i < B; i++) {
		const auto &slot = *slots_[dec_slots[i]];
		if (!slot.resumable.item.req.scope_plan)
			continue;
		const bool item_cap = static_cast<bool>(slot.resumable.item.on_scope_token) &&
		                      slot.resumable.item.req.scope_plan->active();
		const bool item_int = slot.resumable.item.req.scope_plan->has_intervention();
		if (item_cap || item_int) {
			any_dec_scope = true;
			dec_plans[i] = slot.resumable.item.req.scope_plan.get();
		}
		if (item_cap)
			any_dec_capture = true;
	}
	if (any_dec_capture) {
		dec_caps.resize(B);
		for (uint32_t i = 0u; i < B; i++) {
			const auto &slot = *slots_[dec_slots[i]];
			if (slot.resumable.item.on_scope_token && dec_plans[i] &&
			    dec_plans[i]->active())
				dec_cap_ptrs[i] = &dec_caps[i];
		}
	}

	bool solo_spec_launched = false;
	DecodeStepContext dctx{};
	dctx.slot_ids = dec_slots.data();
	dctx.items = items;
	dctx.tokens = toks;
	dctx.n_items = B;
	dctx.compact_topk = dec_compact_topk;
	dctx.any_scope = any_dec_scope;
	dctx.scope_plans = dec_plans;
	dctx.scope_caps = dec_cap_ptrs;
	dctx.logits_out = &batch_logits_;
	dctx.compact_rows_out = &batch_compact_rows_;
	dctx.used_compact_out = &dec_used_compact;
	dctx.solo_spec_launched_out = &solo_spec_launched;
	dctx.err = err;
	rc = topology_->run_decode_batch(dctx);

	if (rc != 0) {
		if (err && err->empty())
			set_err(err, "batcher decode step failed (" + std::to_string(rc) + ")");
		return rc;
	}

	eng_.refresh_kv_pool_stats();
	for (uint32_t i = 0u; i < B; i++) {
		const uint32_t sid = dec_slots[i];
		auto &slot = *slots_[sid];
		const uint32_t prev_pos = slot.resumable.pos;
		slot.resumable.processed.push_back(prefix_key_for_token(
			slot.resumable.item.lora_sig, slot.resumable.item.prompt_cache_salt,
			slot.resumable.cur_tok));
		slot.resumable.pos++;
		if ((slot.resumable.pos & (kKvBlockSize - 1u)) == 0u)
			commit_slot_kv_blocks(sid, slot.resumable.processed.data(), prev_pos, 1u);

		TokenLogprob next_lp;
		const bool wants_lp =
			slot.resumable.item.req.include_logprobs && slot.resumable.item.on_logprob;
		const bool wants_scope = static_cast<bool>(slot.resumable.item.on_scope_token) &&
		                         slot.resumable.item.req.scope_plan &&
		                         ((slot.resumable.item.req.scope_plan->flags &
		                           scope::kScopeCaptureTokenStats) != 0u);
		const bool need_lp     = wants_lp || wants_scope;
		ScopeStepTelemetry dec_telemetry;
		int32_t next_tok = 0;
		if (dec_used_compact) {
			next_tok = sample_compact_row(batch_compact_rows_[i],
			                              slot.resumable.eff_opts, slot.resumable.rng);
		} else {
			float *row = batch_logits_.data() + static_cast<size_t>(i) * V;
			if (eng_.opts_.dump_logits)
				slot.resumable.stats.last_logits.assign(row, row + V);
			next_tok = sample_request_token(
				row, V, slot.resumable.item.req, slot.resumable.samp,
				slot.resumable.eff_opts, slot.resumable.rng,
				need_lp ? &next_lp : nullptr, wants_scope ? 11u : 0u);
		}
		if (any_dec_capture && dec_cap_ptrs[i]) {
			finalize_scope_telemetry(head_backend_for_step(/*is_prefill=*/false), dec_plans[i],
						 std::move(dec_caps[i]), dec_telemetry);
		}
		emit_token(slot, next_tok, need_lp ? &next_lp : nullptr,
			   (any_dec_capture && dec_cap_ptrs[i]) ? &dec_telemetry : nullptr);
		slot.resumable.cur_tok = next_tok;
		feed_copy_history(slot, &next_tok, 1u);
		if (slot.resumable.pred_cursor.initialized())
			slot.resumable.pred_cursor.on_standard_token(
				next_tok, slot.resumable.stats.generated_ids);

		const bool will_stop = should_stop_slot(slot, next_tok, /*check_context=*/true);
		if (solo_spec_launched && topology_) {
			const int rb_rc = topology_->settle_lookahead_after_decode(sid, next_tok,
			                                                           will_stop, err);
			if (rb_rc != 0) {
				finish_slot(sid, rb_rc,
				            (err && !err->empty()) ? *err
				                                   : "layer-split solo lookahead "
				                                     "recurrent rollback failed");
				return rb_rc;
			}
		}
		if (will_stop) {
			if (is_req_cancelled(slot.resumable.item.req))
				slot.resumable.stats.cancelled = true;
			else if (!slot.resumable.stats.stopped_by_sequence)
				save_slot_checkpoint(slot, slot.resumable.pos, false);
			finish_slot(sid, 0, "");
		}
	}

	return 0;
}

bool DualGpuEngine::ExecState::step_once(std::string *err, bool has_external_waiters)
{
	/* 1. Cancel sweep */
	sweep_cancelled();

	/* 2. Admit queued requests into free slots (triggers Option 2 switch if slot 0 was solo spec) */
	admit_pending(has_external_waiters);
	maybe_prefetch_preempted();

	if (count_active_slots() == 0u) {
		eng_.sweep_draining_loras();
		update_status_gauges(has_external_waiters);
		return has_work();
	}

	/* 3. Option 2 Hybrid Speculative Auto-Switch: solo eligible slot 0 decoding */
	if (is_solo_spec_ready(has_external_waiters, /*require_decoding=*/true)) {
		spec_mode_active_.store(true, std::memory_order_relaxed);
		std::string step_err;
		int rc = run_speculative_round_slot0(*slots_[0], &step_err);
		if (rc != 0) {
			set_err(err, step_err);
			finish_slot(0u, rc, step_err);
		}
		eng_.sweep_draining_loras();
		update_status_gauges(has_external_waiters);
		return has_work();
	}

	/*
	 * If slot 0 is Decoding & speculative_eligible here, a concurrent submit()
	 * or external waiter arrived after admit_pending() (or max_slots_ == 1 with
	 * a waiter). Transition slot 0 out of speculative mode before any batched
	 * target decode so recurrent_history_mode is cleanly disabled.
	 */
	if (slots_[0]->state == SlotState::Decoding && slots_[0]->speculative_eligible)
		transition_slot0_from_spec(*slots_[0]);

	/* 4. Prefill scheduling: async overlapped worker for disagg modes, chunked RR for other modes */
	if (is_disagg_mode()) {
		if (!is_pd_active()) {
			for (uint32_t offset = 0u; offset < max_slots_; offset++) {
				const uint32_t s = (prefill_rr_cursor_ + offset) % max_slots_;
				if (slots_[s]->state != SlotState::Prefilling)
					continue;
				prefill_rr_cursor_ = (s + 1u) % max_slots_;
				auto &slot = *slots_[s];
				const uint32_t prompt_len = static_cast<uint32_t>(
					slot.resumable.item.req.prompt_ids.size());
				if (slot.resumable.prompt_pos == 0u) {
					const uint32_t late_cached = try_restore_slot_prefix(
						slot, /*solo_spec=*/false, /*record_miss=*/true);
					if (late_cached > 0u) {
						slot.resumable.stats.prefill_tokens_computed =
							prompt_len - late_cached;
						slot.resumable.prompt_pos = late_cached;
						slot.resumable.pos = late_cached;
						const auto &keys =
							prefix_keys(slot.resumable.item.req);
						slot.resumable.processed.assign(
							keys.begin(), keys.begin() + late_cached);
						feed_copy_history(
							slot,
							slot.resumable.item.req.prompt_ids.data(),
							late_cached);
						if (slot.resumable.ckpt_target <= late_cached)
							slot.resumable.ckpt_target = 0u;
					}
				}
				const uint32_t target_end =
					(!slot.resumable.checkpoint_saved &&
				         slot.resumable.ckpt_target > slot.resumable.prompt_pos)
						? slot.resumable.ckpt_target
						: prompt_len;
				const uint32_t suffix_len = target_end - slot.resumable.prompt_pos;
				std::string step_err;
				int rc = 0;
				if (suffix_len < eng_.opts_.pd_min_prompt_tokens) {
					rc = run_prefill_chunk(slot, has_external_waiters,
					                       &step_err);
				} else {
					const bool is_accel =
						(eng_.opts_.mode == ExecMode::PrefillAccel);
					const uint32_t k_layers =
						is_accel ? eng_.resolved_split_layer_
							 : eng_.cfg_.n_layers;
					rc = launch_pd_remote_prefill(slot, k_layers, is_accel,
					                              &step_err);
				}
				if (rc != 0) {
					set_err(err, step_err);
					finish_slot(s, rc, step_err);
				}
				break;
			}
		}

		sweep_cancelled();
		std::vector<uint32_t> dec_slots;
		dec_slots.reserve(max_slots_);
		for (uint32_t s = 0u; s < max_slots_; s++) {
			if (slots_[s]->state == SlotState::Decoding)
				dec_slots.push_back(s);
		}

		if (is_pd_active()) {
			std::string drain_err;
			int drc = drain_pd_ring(!dec_slots.empty(), &drain_err);
			if (drc != 0)
				set_err(err, drain_err);
		}

		if (!dec_slots.empty()) {
			spec_mode_active_.store(false, std::memory_order_relaxed);
			std::string step_err;
			int rc = run_decode_batches_grouped(dec_slots, &step_err);
			if (rc != 0) {
				set_err(err, step_err);
				for (uint32_t sid : dec_slots)
					finish_slot(sid, rc, step_err);
			}
		}

		eng_.sweep_draining_loras();
		update_status_gauges(has_external_waiters);
		return has_work();
	}

	for (uint32_t offset = 0u; offset < max_slots_; offset++) {
		const uint32_t s = (prefill_rr_cursor_ + offset) % max_slots_;
		if (slots_[s]->state == SlotState::Prefilling) {
			prefill_rr_cursor_ = (s + 1u) % max_slots_;
			if (s == 0u && slots_[0]->speculative_eligible &&
			    !is_solo_spec_ready(has_external_waiters, /*require_decoding=*/false)) {
				transition_slot0_from_spec(*slots_[0]);
			}
			std::string step_err;
			int rc = run_prefill_chunk(*slots_[s], has_external_waiters, &step_err);
			if (rc != 0) {
				set_err(err, step_err);
				finish_slot(s, rc, step_err);
			}
			break;
		}
	}

	/* 5. Re-sweep cancellations & collect all Decoding slots for one batched decode step */
	sweep_cancelled();
	std::vector<uint32_t> dec_slots;
	dec_slots.reserve(max_slots_);
	for (uint32_t s = 0u; s < max_slots_; s++) {
		if (slots_[s]->state == SlotState::Decoding)
			dec_slots.push_back(s);
	}

	if (!dec_slots.empty()) {
		/* If we just finished prefill of solo speculative slot 0, let next step_once run spec round */
		if (!is_solo_spec_ready(has_external_waiters, /*require_decoding=*/true)) {
			if (slots_[0]->state == SlotState::Decoding && slots_[0]->speculative_eligible)
				transition_slot0_from_spec(*slots_[0]);
			spec_mode_active_.store(false, std::memory_order_relaxed);
			std::string step_err;
			int rc = run_decode_batches_grouped(dec_slots, &step_err);
			if (rc != 0) {
				set_err(err, step_err);
				for (uint32_t sid : dec_slots)
					finish_slot(sid, rc, step_err);
			}
		}
	}

	eng_.sweep_draining_loras();
	update_status_gauges(has_external_waiters);
	return has_work();
}

int DualGpuEngine::ExecState::run_embed_chunk(const int32_t *ids, uint32_t p, uint32_t n,
                                              float *hidden_out, std::string *err,
                                              const int32_t *token_type_ids)
{
	bool include_primary = true;
	bool include_secondary = false;
	if (topology_)
		topology_->lora_targets(/*is_eval_utility=*/true, /*use_decode_backend=*/false,
		                        include_primary, include_secondary);
	if (int lrc = apply_loras_for_step(eng_.default_active_loras(), include_primary,
	                                   include_secondary, err);
	    lrc != 0)
		return lrc;
	EmbedStepContext ectx{};
	ectx.ids = ids;
	ectx.token_type_ids = token_type_ids;
	ectx.pos = p;
	ectx.n_tokens = n;
	ectx.hidden_out = hidden_out;
	ectx.err = err;
	return topology_->run_embed_chunk(ectx);
}

int DualGpuEngine::ExecState::embed_sequence(const std::vector<int32_t> &ids, EmbedPoolMode pool,
                                             bool l2_normalize, std::vector<float> &out,
                                             std::string *err,
                                             const std::vector<int32_t> *token_type_ids)
{
	out.clear();
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (ids.empty()) {
		set_err(err, "embedding input is empty");
		return -EINVAL;
	}
	if (pool != EmbedPoolMode::Auto && pool != EmbedPoolMode::Mean &&
	    pool != EmbedPoolMode::LastToken && pool != EmbedPoolMode::Cls) {
		set_err(err, "unknown embedding pooling mode");
		return -EINVAL;
	}
	if (token_type_ids && !token_type_ids->empty() && token_type_ids->size() != ids.size()) {
		set_err(err, "token_type_ids length does not match input token count");
		return -EINVAL;
	}
	if (ids.size() > eng_.opts_.context_len) {
		set_err(err, "embedding input exceeds context_len");
		return -EINVAL;
	}
	if (ids.size() > eng_.effective_kv_seq_limit()) {
		set_err(err, eng_.cfg_.is_bidirectional()
		                     ? "embedding input exceeds model max sequence length"
		                     : "embedding input exceeds --kv-pool-tokens capacity");
		return -ENOSPC;
	}
	const uint32_t vocab = eng_.cfg_.vocab_size;
	for (int32_t id : ids) {
		if (id < 0 || static_cast<uint32_t>(id) >= vocab) {
			set_err(err, "embedding input token id " + std::to_string(id) + " is outside the vocabulary");
			return -EINVAL;
		}
	}

	const EmbedPoolMode resolved_pool = encoder_resolve_pool_mode(eng_.cfg_, pool);
	const uint32_t d = eng_.cfg_.d_model;
	const uint32_t n_total = static_cast<uint32_t>(ids.size());
	const int32_t *type_ptr =
		(token_type_ids && !token_type_ids->empty()) ? token_type_ids->data() : nullptr;
	std::vector<float> pooled;
	int rc = 0;

	if (eng_.cfg_.is_bidirectional()) {
		std::vector<float> rows(static_cast<size_t>(n_total) * d);
		std::string chunk_err;
		rc = run_embed_chunk(ids.data(), 0u, n_total, rows.data(), &chunk_err, type_ptr);
		if (rc != 0) {
			set_err(err, chunk_err.empty() ? "embedding forward failed (" +
			                                         std::to_string(rc) + ")"
			                               : chunk_err);
			return rc;
		}
		rc = encoder_pool_hidden(rows.data(), n_total, d, resolved_pool, pooled);
		if (rc != 0) {
			set_err(err, "embedding pooling failed (" + std::to_string(rc) + ")");
			return rc;
		}
	} else {
		const uint32_t chunk_cap = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
		const Slot0EvalTarget eval =
			resolve_slot0_eval_target(/*use_decode_backend=*/false);

		/* The engine is idle, so slot 0 is free: run there and give its KV blocks back afterwards. */
		eval.reset_slot0();

		std::vector<double> acc(d, 0.0);
		std::vector<float> rows;
		for (uint32_t p = 0u; p < n_total && rc == 0;) {
			const uint32_t n = std::min(chunk_cap, n_total - p);
			const bool last = (p + n == n_total);
			const bool want_rows = (resolved_pool == EmbedPoolMode::Mean) ||
			                       (resolved_pool == EmbedPoolMode::Cls && p == 0u) ||
			                       (resolved_pool == EmbedPoolMode::LastToken && last);
			if (want_rows)
				rows.resize(static_cast<size_t>(n) * d);

			rc = reserve_slot0_or_grow(eval, p + n - 1u);
			if (rc != 0) {
				set_err(err, rc == -ENOSPC
				                     ? "embedding input exceeds KV pool capacity"
				                     : "reserve_batch_kv_blocks failed (" +
				                               std::to_string(rc) + ")");
				break;
			}

			std::string chunk_err;
			rc = run_embed_chunk(ids.data() + p, p, n,
			                     want_rows ? rows.data() : nullptr, &chunk_err,
			                     type_ptr ? (type_ptr + p) : nullptr);
			if (rc != 0) {
				set_err(err, chunk_err.empty() ? "embedding forward failed (" +
				                                         std::to_string(rc) + ")"
				                               : chunk_err);
				break;
			}

			if (resolved_pool == EmbedPoolMode::Mean) {
				for (uint32_t t = 0u; t < n; t++) {
					const float *row = rows.data() + static_cast<size_t>(t) * d;
					for (uint32_t j = 0u; j < d; j++)
						acc[j] += static_cast<double>(row[j]);
				}
			} else if (resolved_pool == EmbedPoolMode::Cls && p == 0u) {
				for (uint32_t j = 0u; j < d; j++)
					acc[j] = static_cast<double>(rows[j]);
				break;
			} else if (resolved_pool == EmbedPoolMode::LastToken && last) {
				const float *row = rows.data() + static_cast<size_t>(n - 1u) * d;
				for (uint32_t j = 0u; j < d; j++)
					acc[j] = static_cast<double>(row[j]);
			}
			p += n;
		}
		eval.reset_slot0();
		eng_.refresh_kv_pool_stats();
		if (rc != 0)
			return rc;

		const double scale = (resolved_pool == EmbedPoolMode::Mean)
		                             ? 1.0 / static_cast<double>(n_total)
		                             : 1.0;
		pooled.resize(d);
		for (uint32_t j = 0u; j < d; j++)
			pooled[j] = static_cast<float>(acc[j] * scale);
	}

	std::vector<float> projected;
	rc = encoder_apply_st_dense(eng_.encoder_heads_, eng_.cfg_, pooled, projected, err);
	if (rc != 0)
		return rc;
	if (l2_normalize)
		encoder_l2_normalize(projected);
	out = std::move(projected);
	return 0;
}

int DualGpuEngine::ExecState::rerank_documents(const std::string &query,
                                               const std::vector<std::string> &documents,
                                               const RerankOptions &opts, RerankResult &out,
                                               std::string *err)
{
	out = RerankResult{};
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (eng_.cfg_.encoder.task == ModelTask::Embedding) {
		set_err(err, "model does not support reranking");
		return -ENOTSUP;
	}
	if (query.empty()) {
		set_err(err, "rerank query is empty");
		return -EINVAL;
	}
	if (documents.empty())
		return 0;

	uint32_t max_len = std::min(eng_.opts_.context_len, eng_.effective_kv_seq_limit());
	if (eng_.cfg_.max_seq_len > 0u && max_len > eng_.cfg_.max_seq_len)
		max_len = eng_.cfg_.max_seq_len;
	if (max_len == 0u) {
		set_err(err, "effective rerank max sequence length is 0");
		return -EINVAL;
	}

	const uint32_t vocab = eng_.cfg_.vocab_size;
	auto validate_ids = [&](const std::vector<int32_t> &toks) -> int {
		for (int32_t id : toks) {
			if (id < 0 || static_cast<uint32_t>(id) >= vocab) {
				set_err(err, "rerank token id " + std::to_string(id) +
				                     " is outside the vocabulary");
				return -EINVAL;
			}
		}
		return 0;
	};

	out.scores.assign(documents.size(), 0.0f);
	auto is_cancelled = [&]() -> bool {
		return (opts.cancel_flag && opts.cancel_flag->load(std::memory_order_relaxed)) ||
		       cancel_all_flag_.load(std::memory_order_acquire);
	};

	/* Cross-encoder bidirectional reranker (BERT / XLM-RoBERTa / ModernBERT). */
	if (eng_.cfg_.encoder.task == ModelTask::CrossEncoderRerank) {
		const uint32_t d = eng_.cfg_.d_model;
		const EmbedPoolMode pool =
			encoder_resolve_pool_mode(eng_.cfg_, EmbedPoolMode::Auto);
		std::vector<int32_t> ids;
		std::vector<int32_t> type_ids;
		std::vector<float> rows;
		std::vector<float> pooled;
		for (size_t i = 0u; i < documents.size(); i++) {
			if (is_cancelled()) {
				set_err(err, "rerank cancelled");
				return -ECANCELED;
			}
			int rc = encode_rerank_pair(eng_.tok_, eng_.cfg_, query, documents[i],
			                            max_len, ids, type_ids);
			if (rc != 0 || ids.empty()) {
				set_err(err, "failed to encode rerank document pair");
				return rc != 0 ? rc : -EINVAL;
			}
			rc = validate_ids(ids);
			if (rc != 0)
				return rc;
			const uint32_t n = static_cast<uint32_t>(ids.size());
			out.prompt_tokens += n;
			rows.resize(static_cast<size_t>(n) * d);
			std::string chunk_err;
			const int32_t *tptr = type_ids.empty() ? nullptr : type_ids.data();
			rc = run_embed_chunk(ids.data(), 0u, n, rows.data(), &chunk_err, tptr);
			if (rc != 0) {
				set_err(err, chunk_err.empty() ? "rerank forward failed (" +
				                                         std::to_string(rc) + ")"
				                               : chunk_err);
				return rc;
			}
			rc = encoder_pool_hidden(rows.data(), n, d, pool, pooled);
			if (rc != 0) {
				set_err(err, "rerank pooling failed (" + std::to_string(rc) + ")");
				return rc;
			}
			float score = 0.0f;
			rc = encoder_apply_classifier_head(eng_.encoder_heads_, eng_.cfg_, pooled,
			                                   opts.raw_scores, score, err);
			if (rc != 0)
				return -EIO;
			if (!std::isfinite(score)) {
				set_err(err, "non-finite rerank score");
				return -EIO;
			}
			out.scores[i] = score;
		}
		return 0;
	}

	/* Causal yes/no reranker (Qwen3-Reranker or general causal LLM). */
	int32_t yes_id = -1;
	int32_t no_id = -1;
	if (!encoder_resolve_yes_no_tokens(eng_.tok_, yes_id, no_id) || yes_id < 0 ||
	    static_cast<uint32_t>(yes_id) >= vocab || no_id < 0 ||
	    static_cast<uint32_t>(no_id) >= vocab) {
		set_err(err, "tokenizer cannot resolve yes/no tokens for causal reranking");
		return -EINVAL;
	}

	bool has_recurrent = false;
	for (uint32_t l = 0u; l < eng_.cfg_.n_layers; l++) {
		if (!layer_kind_has_kv(eng_.cfg_.layer_kind(l))) {
			has_recurrent = true;
			break;
		}
	}
	const bool pure_full_attn = !eng_.cfg_.has_any_swa() && !has_recurrent &&
	                            !eng_.cfg_.has_ple() && !eng_.cfg_.is_inkling2() &&
	                            !eng_.cfg_.uses_mla();

	const uint32_t chunk_cap = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	const Slot0EvalTarget eval = resolve_slot0_eval_target(/*use_decode_backend=*/false);
	auto reserve_to = [&](uint32_t last_pos) -> int {
		int rc = reserve_slot0_or_grow(eval, last_pos);
		if (rc != 0) {
			set_err(err, rc == -ENOSPC ? "rerank input exceeds KV pool capacity"
			                           : "reserve_batch_kv_blocks failed (" +
			                                     std::to_string(rc) + ")");
		}
		return rc;
	};
	auto run_causal_seq = [&](const int32_t *seq_ids, uint32_t start_pos, uint32_t len,
	                          float *last_logits_out) -> int {
		for (uint32_t off = 0u; off < len;) {
			if (is_cancelled()) {
				set_err(err, "rerank cancelled");
				return -ECANCELED;
			}
			const uint32_t n = std::min(chunk_cap, len - off);
			const bool last = (off + n == len);
			const uint32_t p = start_pos + off;
			int rc = reserve_to(p + n - 1u);
			if (rc != 0)
				return rc;
			std::string chunk_err;
			rc = run_score_chunk(seq_ids + off, p, n, nullptr,
			                     (last ? last_logits_out : nullptr), &chunk_err,
			                     nullptr,
			                     /*last_token_only=*/true);
			if (rc != 0) {
				set_err(err, chunk_err.empty() ? "causal rerank forward failed (" +
				                                         std::to_string(rc) + ")"
				                               : chunk_err);
				return rc;
			}
			off += n;
		}
		return 0;
	};

	/* Encode all documents up front so we know whether every document shares the exact same prefix. */
	std::vector<std::vector<int32_t>> prefixes(documents.size());
	std::vector<std::vector<int32_t>> suffixes(documents.size());
	bool shared_prefix_ok = pure_full_attn;
	for (size_t i = 0u; i < documents.size(); i++) {
		int rc = encode_causal_rerank_prompt(eng_.tok_, eng_.cfg_, opts.instruction, query,
		                                     documents[i], max_len, prefixes[i],
		                                     suffixes[i]);
		if (rc != 0 || suffixes[i].empty()) {
			set_err(err, "failed to encode causal rerank prompt");
			return rc != 0 ? rc : -EINVAL;
		}
		rc = validate_ids(prefixes[i]);
		if (rc != 0)
			return rc;
		rc = validate_ids(suffixes[i]);
		if (rc != 0)
			return rc;
		if (prefixes[i].empty() || (i > 0u && prefixes[i] != prefixes[0]))
			shared_prefix_ok = false;
	}

	eval.reset_slot0();
	std::vector<float> last_logits(vocab, 0.0f);
	int rc = 0;

	if (shared_prefix_ok) {
		const uint32_t prefix_len = static_cast<uint32_t>(prefixes[0].size());
		const uint32_t keep_blks = (prefix_len + kKvBlockSize - 1u) >> kKvBlockShift;
		rc = run_causal_seq(prefixes[0].data(), 0u, prefix_len, nullptr);
		for (size_t i = 0u; i < documents.size() && rc == 0; i++) {
			if (i > 0u)
				eval.truncate_slot0(keep_blks);
			const uint32_t slen = static_cast<uint32_t>(suffixes[i].size());
			out.prompt_tokens += static_cast<uint64_t>(prefix_len) + slen;
			rc = run_causal_seq(suffixes[i].data(), prefix_len, slen,
			                    last_logits.data());
			if (rc != 0)
				break;
			const float diff = last_logits[static_cast<size_t>(yes_id)] -
			                   last_logits[static_cast<size_t>(no_id)];
			const float score = opts.raw_scores ? diff : encoder_sigmoid(diff);
			if (!std::isfinite(score)) {
				set_err(err, "non-finite causal rerank score");
				rc = -EIO;
				break;
			}
			out.scores[i] = score;
		}
	} else {
		std::vector<int32_t> full_ids;
		for (size_t i = 0u; i < documents.size() && rc == 0; i++) {
			eval.reset_slot0();
			full_ids.clear();
			full_ids.reserve(prefixes[i].size() + suffixes[i].size());
			full_ids.insert(full_ids.end(), prefixes[i].begin(), prefixes[i].end());
			full_ids.insert(full_ids.end(), suffixes[i].begin(), suffixes[i].end());
			const uint32_t flen = static_cast<uint32_t>(full_ids.size());
			out.prompt_tokens += flen;
			rc = run_causal_seq(full_ids.data(), 0u, flen, last_logits.data());
			if (rc != 0)
				break;
			const float diff = last_logits[static_cast<size_t>(yes_id)] -
			                   last_logits[static_cast<size_t>(no_id)];
			const float score = opts.raw_scores ? diff : encoder_sigmoid(diff);
			if (!std::isfinite(score)) {
				set_err(err, "non-finite causal rerank score");
				rc = -EIO;
				break;
			}
			out.scores[i] = score;
		}
	}

	eval.reset_slot0();
	eng_.refresh_kv_pool_stats();
	return rc;
}

DualGpuEngine::DualGpuEngine() = default;

DualGpuEngine::~DualGpuEngine()
{
	shutdown();
}

void DualGpuEngine::init_exec_state()
{
	exec_ = std::make_unique<ExecState>(*this, effective_slots_);
}

void DualGpuEngine::destroy_exec_state()
{
	exec_.reset();
}

bool DualGpuEngine::exec_has_work() const
{
	return exec_ && exec_->has_work();
}

bool DualGpuEngine::exec_pd_active() const
{
	return exec_ && exec_->is_pd_active();
}

uint64_t DualGpuEngine::exec_preemptions_total() const
{
	return exec_ ? exec_->preemptions_total() : 0u;
}

namespace
{

inline bool is_zero_sha256(const std::array<uint8_t, 32> &h)
{
	for (uint8_t b : h) {
		if (b != 0u)
			return false;
	}
	return true;
}

inline void put_le32(uint8_t *dst, uint32_t v)
{
	dst[0] = static_cast<uint8_t>(v & 0xFFu);
	dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
	dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
	dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline std::array<uint8_t, 32> domain_tag_video_sha256(const std::array<uint8_t, 32> &vid_sha)
{
	static constexpr char kTag[] = "cinder:video";
	static_assert(sizeof(kTag) - 1u == 12u, "unexpected video domain tag length");
	uint8_t buf[12u + 32u];
	std::memcpy(buf, kTag, 12u);
	std::memcpy(buf + 12u, vid_sha.data(), 32u);
	return sha256_bytes(buf, sizeof(buf));
}

} /* namespace */

int DualGpuEngine::prepare_vision_request(BatchSubmitItem &item, std::string *err)
{
	GenerateRequest &req = item.req;
	if (!vision_backend_) {
		set_err(err, "request contains multimodal media but no vision model is loaded");
		return -ENOTSUP;
	}
	const uint32_t n_prompt = static_cast<uint32_t>(req.prompt_ids.size());
	if (req.image_spans.empty()) {
		set_err(err, "request contains multimodal media but no image spans");
		return -EINVAL;
	}

	auto pv = std::make_shared<PreparedVision>();
	pv->d_model = cfg_.d_model;
	pv->spans   = req.image_spans;
	pv->outputs.reserve(req.image_spans.size());

	/* Per-request memos so one image or video referenced by several spans is encoded once even with cache off. */
	std::vector<std::shared_ptr<const VisionOutput>> img_memo(req.images.size());
	std::vector<uint32_t> img_w(req.images.size(), 0u), img_h(req.images.size(), 0u);
	std::vector<std::shared_ptr<const VisionOutput>> vid_memo(req.videos.size());
	std::vector<uint32_t> vid_w(req.videos.size(), 0u), vid_h(req.videos.size(), 0u),
		vid_gt(req.videos.size(), 0u);
	std::vector<uint32_t> span_w(req.image_spans.size(), 0u),
		span_h(req.image_spans.size(), 0u), span_gt(req.image_spans.size(), 1u);

	auto validate_vision_output = [&](const VisionOutput &vo,
	                                  const VisionGridGeometry &geom) -> int {
		if (vo.d_model != cfg_.d_model || vo.n_tokens != geom.n_visual_tokens ||
		    vo.grid_t != geom.grid_t || vo.grid_h != geom.merged_h ||
		    vo.grid_w != geom.merged_w ||
		    vo.embeddings.size() != static_cast<size_t>(vo.n_tokens) * vo.d_model) {
			set_err(err, "vision embedding shape does not match the text model");
			return -EINVAL;
		}
		for (const auto &ds : vo.deepstack) {
			if (ds.first >= cfg_.n_layers || ds.second.size() != vo.embeddings.size()) {
				set_err(err, "invalid DeepStack embedding output");
				return -EINVAL;
			}
		}
		return 0;
	};

	auto encode_or_cache = [&](const std::array<uint8_t, 32> &cache_sha256,
	                           const VisionGridGeometry &geom, const auto &preprocess_fn,
	                           std::shared_ptr<const VisionOutput> &out) -> int {
		VisionEmbedCacheKey ck;
		ck.model_fp = vision_model_fp_;
		ck.image_sha256 = cache_sha256;
		ck.resized_w = geom.resized_w;
		ck.resized_h = geom.resized_h;
		ck.grid_t = geom.grid_t;
		if (vision_embed_cache_ && vision_embed_cache_->enabled())
			out = vision_embed_cache_->get(ck);
		if (!out) {
			std::string verr;
			PreprocessedImage pre;
			auto fresh = std::make_shared<VisionOutput>();
			int rc;
			std::function<void()> on_heartbeat;
			if (item.on_prefill_progress) {
				const auto &cb = item.on_prefill_progress;
				on_heartbeat = [&cb]() { cb(0u, 0u, 0u); };
			}
			{
				std::lock_guard<std::mutex> lk(vision_encode_mu_);
				rc = preprocess_fn(pre, &verr);
				if (rc == 0)
					rc = vision_backend_->encode(pre, *fresh, &verr,
					                             on_heartbeat);
			}
			if (rc != 0) {
				set_err(err, "vision encode failed: " + verr);
				return rc;
			}
			rc = validate_vision_output(*fresh, geom);
			if (rc != 0)
				return rc;
			out = std::move(fresh);
			if (vision_embed_cache_ && vision_embed_cache_->enabled())
				vision_embed_cache_->put(ck, out);
		} else {
			const int rc = validate_vision_output(*out, geom);
			if (rc != 0)
				return rc;
		}
		return 0;
	};

	for (size_t si = 0u; si < req.image_spans.size(); si++) {
		const VisionImageSpan &sp = req.image_spans[si];
		if (sp.n_tokens == 0u) {
			set_err(err, "image span has no visual tokens");
			return -EINVAL;
		}
		if (!sp.explicit_token_offsets.empty()) {
			if (sp.explicit_token_offsets.size() != sp.n_tokens) {
				set_err(err, "image span explicit offsets do not match n_tokens");
				return -EINVAL;
			}
			for (uint32_t off : sp.explicit_token_offsets) {
				if (off >= n_prompt) {
					set_err(err, "image span offset outside prompt");
					return -EINVAL;
				}
			}
		} else if (sp.token_offset >= n_prompt || sp.n_tokens > n_prompt - sp.token_offset) {
			set_err(err, "image span outside prompt");
			return -EINVAL;
		}

		if (!sp.is_video) {
			if (sp.image_index >= req.images.size()) {
				set_err(err, "image span references a missing image");
				return -EINVAL;
			}
			if (sp.slice_offset != 0u) {
				set_err(err, "image span must have slice_offset == 0");
				return -EINVAL;
			}
			const uint32_t ii = sp.image_index;
			DecodedImage &img = req.images[ii];
			const VisionDetailLevel detail = (ii < req.image_details.size())
			                                         ? req.image_details[ii]
			                                         : VisionDetailLevel::Auto;
			if (!img_memo[ii]) {
				const uint64_t img_px = static_cast<uint64_t>(img.width) *
				                        static_cast<uint64_t>(img.height);
				if (img.width == 0u || img.height == 0u ||
				    img_px > static_cast<uint64_t>(
						     std::numeric_limits<size_t>::max() / 3u) ||
				    img.rgb.size() != static_cast<size_t>(img_px) * 3u) {
					set_err(err, "image has invalid dimensions or RGB8 buffer");
					return -EINVAL;
				}
				if (is_zero_sha256(img.sha256))
					vision_compute_image_sha256(img);
				std::string verr;
				VisionGridGeometry geom;
				if (vision_compute_grid(vision_cfg_, img.width, img.height, detail,
				                        geom, &verr) != 0) {
					set_err(err, "image geometry failed: " + verr);
					return -EINVAL;
				}
				std::shared_ptr<const VisionOutput> out;
				const int rc = encode_or_cache(
					img.sha256, geom,
					[&](PreprocessedImage &pre, std::string *e) {
						return vision_preprocess_image(vision_cfg_, img,
					                                       detail, pre, e);
					},
					out);
				if (rc != 0)
					return rc;
				img_memo[ii] = std::move(out);
				img_w[ii] = geom.resized_w;
				img_h[ii] = geom.resized_h;
			}
			if (img_memo[ii]->n_tokens != sp.n_tokens) {
				set_err(err, "image span token count (" +
				                     std::to_string(sp.n_tokens) +
				                     ") does not match encoded visual tokens (" +
				                     std::to_string(img_memo[ii]->n_tokens) + ")");
				return -EINVAL;
			}
			pv->outputs.push_back(img_memo[ii]);
			span_w[si] = img_w[ii];
			span_h[si] = img_h[ii];
			span_gt[si] = 1u;
		} else {
			if (sp.video_index >= req.videos.size()) {
				set_err(err, "video span references a missing video");
				return -EINVAL;
			}
			const uint32_t vi = sp.video_index;
			DecodedVideo &vid = req.videos[vi];
			const VisionDetailLevel detail = (vi < req.video_details.size())
			                                         ? req.video_details[vi]
			                                         : VisionDetailLevel::Auto;
			if (!vid_memo[vi]) {
				if (vid.frames.empty() ||
				    vid.frames.size() > std::numeric_limits<uint32_t>::max()) {
					set_err(err, "video has invalid frame count");
					return -EINVAL;
				}
				const uint32_t n_frames = static_cast<uint32_t>(vid.frames.size());
				const uint32_t w = vid.frames[0].width;
				const uint32_t h = vid.frames[0].height;
				if (w == 0u || h == 0u) {
					set_err(err, "video has empty frame");
					return -EINVAL;
				}
				const uint64_t frame_px =
					static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
				if (frame_px > static_cast<uint64_t>(
						       std::numeric_limits<size_t>::max() / 3u) ||
				    n_frames > std::numeric_limits<uint64_t>::max() / frame_px) {
					set_err(err, "video frame RGB buffer size overflow");
					return -EINVAL;
				}
				const size_t expected_rgb = static_cast<size_t>(frame_px) * 3u;
				for (const DecodedImage &f : vid.frames) {
					if (f.width != w || f.height != h ||
					    f.rgb.size() != expected_rgb) {
						set_err(err, "video frames must have uniform "
						             "dimensions and valid RGB8 buffers");
						return -EINVAL;
					}
				}
				if (is_zero_sha256(vid.sha256)) {
					for (DecodedImage &f : vid.frames) {
						if (is_zero_sha256(f.sha256))
							vision_compute_image_sha256(f);
					}
					vision_compute_video_sha256(vid);
				}
				std::string verr;
				VisionGridGeometry geom;
				if (vision_compute_video_grid(vision_cfg_, n_frames, w, h, detail,
				                              geom, &verr) != 0) {
					set_err(err, "video geometry failed: " + verr);
					return -EINVAL;
				}
				const std::array<uint8_t, 32> cache_sha =
					domain_tag_video_sha256(vid.sha256);
				std::shared_ptr<const VisionOutput> out;
				const int rc = encode_or_cache(
					cache_sha, geom,
					[&](PreprocessedImage &pre, std::string *e) {
						return vision_preprocess_video(vision_cfg_, vid,
					                                       detail, pre, e);
					},
					out);
				if (rc != 0)
					return rc;
				vid_memo[vi] = std::move(out);
				vid_w[vi] = geom.resized_w;
				vid_h[vi] = geom.resized_h;
				vid_gt[vi] = geom.grid_t;
			}
			const VisionOutput &vo = *vid_memo[vi];
			const uint64_t slice_tokens =
				static_cast<uint64_t>(vo.grid_h) * static_cast<uint64_t>(vo.grid_w);
			if (sp.grid_h != vo.grid_h || sp.grid_w != vo.grid_w ||
			    slice_tokens == 0u || sp.grid_t == 0u ||
			    static_cast<uint64_t>(sp.grid_t) * slice_tokens != sp.n_tokens ||
			    (sp.slice_offset % slice_tokens) != 0u ||
			    static_cast<uint64_t>(sp.slice_offset) + sp.n_tokens > vo.n_tokens) {
				set_err(err, "video span geometry or slice alignment is invalid");
				return -EINVAL;
			}
			for (const auto &ds : vo.deepstack) {
				if (ds.first >= cfg_.n_layers ||
				    ds.second.size() !=
				            static_cast<size_t>(vo.n_tokens) * vo.d_model ||
				    (static_cast<uint64_t>(sp.slice_offset) + sp.n_tokens) *
				                    vo.d_model >
				            ds.second.size()) {
					set_err(err,
					        "video span exceeds DeepStack embedding bounds");
					return -EINVAL;
				}
			}
			pv->outputs.push_back(vid_memo[vi]);
			span_w[si] = vid_w[vi];
			span_h[si] = vid_h[vi];
			span_gt[si] = vid_gt[vi];
		}
	}

	/* Collision-free cache keys: every visual row becomes a negative id derived from the media content. */
	req.prefix_key_ids = req.prompt_ids;
	for (size_t si = 0u; si < req.image_spans.size(); si++) {
		const VisionImageSpan &sp = req.image_spans[si];
		const std::array<uint8_t, 32> &digest = sp.is_video
		                                                ? req.videos[sp.video_index].sha256
		                                                : req.images[sp.image_index].sha256;
		/* Bound to the exact vision store + shape config + media kind + span geometry. */
		uint8_t buf[16u + 32u + 1u + 9u * sizeof(uint32_t)];
		std::memcpy(buf, vision_model_fp_.data(), 16u);
		std::memcpy(buf + 16u, digest.data(), 32u);
		buf[48u] = sp.is_video ? 1u : 0u;
		put_le32(buf + 49u, span_w[si]);
		put_le32(buf + 53u, span_h[si]);
		put_le32(buf + 57u, span_gt[si]);
		put_le32(buf + 61u, sp.grid_t);
		put_le32(buf + 65u, sp.grid_h);
		put_le32(buf + 69u, sp.grid_w);
		put_le32(buf + 73u, sp.slice_offset);
		put_le32(buf + 77u, sp.n_tokens);
		for (uint32_t k = 0u; k < sp.n_tokens; k++) {
			const uint32_t row_idx = sp.slice_offset + k;
			put_le32(buf + 81u, row_idx);
			const Digest32 h = sha256_bytes(buf, sizeof(buf));
			uint32_t hv = 0u;
			std::memcpy(&hv, h.data(), sizeof(hv));
			const uint32_t row = sp.explicit_token_offsets.empty() ? sp.token_offset + k
									       : sp.explicit_token_offsets[k];
			req.prefix_key_ids[row] = -static_cast<int32_t>((hv & 0x7FFFFFFEu) | 1u);
		}
	}

	if (cfg_.has_mrope()) {
		std::string merr;
		const int rc = vision_build_mrope_positions(n_prompt, req.image_spans, pv->mrope_pos_3d,
							    pv->mrope_delta, &merr);
		if (rc != 0) {
			set_err(err, "MRoPE position build failed: " + merr);
			return rc;
		}
	}

	if ((vision_cfg_.arch == VisionArch::Gemma4 || vision_cfg_.use_bidir_image_attn_swa) &&
	    !pv->spans.empty()) {
		pv->bidir_max_k.resize(n_prompt);
		for (uint32_t q = 0u; q < n_prompt; ++q)
			pv->bidir_max_k[q] = q;
		pv->bidir_spans.reserve(pv->spans.size());
		for (const VisionImageSpan &sp : pv->spans) {
			if (sp.n_tokens == 0u)
				continue;
			uint32_t s = sp.token_offset;
			uint32_t e = sp.token_offset + sp.n_tokens;
			if (!sp.explicit_token_offsets.empty()) {
				s = *std::min_element(sp.explicit_token_offsets.begin(),
				                      sp.explicit_token_offsets.end());
				e = *std::max_element(sp.explicit_token_offsets.begin(),
				                      sp.explicit_token_offsets.end()) +
				    1u;
			}
			if (s < e && e <= n_prompt) {
				pv->bidir_spans.emplace_back(s, e);
				for (uint32_t q = s; q < e; ++q)
					pv->bidir_max_k[q] = std::max(pv->bidir_max_k[q], e - 1u);
			}
		}
		std::sort(pv->bidir_spans.begin(), pv->bidir_spans.end());
	}

	item.vision = std::move(pv);
	/* Every embedding is in item.vision; free the raw media buffers now instead of holding them for the generation. */
	std::vector<DecodedImage>().swap(item.req.images);
	std::vector<DecodedVideo>().swap(item.req.videos);
	return 0;
}

int DualGpuEngine::prepare_audio_vlm_request(BatchSubmitItem &item, std::string *err)
{
	GenerateRequest &req = item.req;
	if (!audio_vlm_backend_) {
		set_err(err,
		        "request contains audio input but no audio-capable VLM tower is loaded");
		return -ENOTSUP;
	}
	const uint32_t n_prompt = static_cast<uint32_t>(req.prompt_ids.size());
	if (req.audio_spans.empty()) {
		set_err(err, "request contains audio input but no audio spans");
		return -EINVAL;
	}

	auto pv = item.vision ? std::make_shared<PreparedVision>(*item.vision)
	                      : std::make_shared<PreparedVision>();
	pv->d_model = cfg_.d_model;
	pv->audio_spans = req.audio_spans;
	pv->audio_outputs.reserve(req.audio_spans.size());

	std::vector<std::shared_ptr<const AudioVlmOutput>> clip_memo(req.audios.size());
	std::vector<uint64_t> clip_hashes(req.audios.size(), 0u);

	for (size_t si = 0u; si < req.audio_spans.size(); ++si) {
		AudioVlmSpan &sp = pv->audio_spans[si];
		if (sp.n_tokens == 0u) {
			set_err(err, "audio span has zero soft tokens");
			return -EINVAL;
		}
		if (sp.prompt_offset >= n_prompt || sp.n_tokens > n_prompt - sp.prompt_offset) {
			set_err(err, "audio span lies outside prompt_ids");
			return -EINVAL;
		}
		if (sp.audio_index >= req.audios.size()) {
			set_err(err, "audio span references a missing audio clip");
			return -EINVAL;
		}
		const uint32_t ai = sp.audio_index;
		if (!clip_memo[ai]) {
			const DecodedAudio &au = req.audios[ai];
			if (au.pcm.empty()) {
				set_err(err, "audio clip has empty PCM buffer");
				return -EINVAL;
			}
			const uint64_t h =
				audio_vlm_pcm_hash(au.pcm.data(), au.pcm.size(), au.sample_rate);
			clip_hashes[ai] = h;
			std::shared_ptr<const AudioVlmOutput> cached;
			if (audio_embed_cache_)
				cached = audio_embed_cache_->get(h);
			if (!cached) {
				std::string aerr;
				auto fresh = std::make_shared<AudioVlmOutput>();
				int rc = 0;
				std::function<void()> on_heartbeat;
				if (item.on_prefill_progress) {
					const auto &cb = item.on_prefill_progress;
					on_heartbeat = [&cb]() { cb(0u, 0u, 0u); };
				}
				{
					std::lock_guard<std::mutex> lk(audio_encode_mu_);
					rc = audio_vlm_backend_->encode(au.pcm.data(),
					                                au.pcm.size(), *fresh,
					                                &aerr, on_heartbeat);
				}
				if (rc != 0) {
					set_err(err, "audio_vlm encode failed: " + aerr);
					return rc;
				}
				if (fresh->d_model != cfg_.d_model ||
				    fresh->embeddings.size() !=
				            static_cast<size_t>(fresh->n_tokens) * fresh->d_model) {
					set_err(err, "audio_vlm embedding shape does not match "
					             "text d_model");
					return -EINVAL;
				}
				cached = std::move(fresh);
				if (audio_embed_cache_)
					audio_embed_cache_->put(h, cached);
			}
			clip_memo[ai] = std::move(cached);
		}
		const AudioVlmOutput &ao = *clip_memo[ai];
		if (ao.n_tokens != sp.n_tokens || ao.d_model != cfg_.d_model) {
			set_err(err, "audio_vlm encoded soft token count (" +
			                     std::to_string(ao.n_tokens) + ") != prompt span (" +
			                     std::to_string(sp.n_tokens) + ")");
			return -EINVAL;
		}
		sp.content_hash = clip_hashes[ai];
		pv->audio_outputs.push_back(clip_memo[ai]);
	}

	/* Collision-free prefix cache keys across audio clips (compatible with existing vision keys). */
	if (req.prefix_key_ids.size() != req.prompt_ids.size())
		req.prefix_key_ids = req.prompt_ids;
	for (size_t si = 0u; si < pv->audio_spans.size(); ++si) {
		const AudioVlmSpan &sp = pv->audio_spans[si];
		uint8_t buf[32u];
		std::memcpy(buf, "AVLMKEY1", 8u);
		put_le32(buf + 8u, static_cast<uint32_t>(cfg_.audio_vlm.arch));
		put_le32(buf + 12u, cfg_.audio_vlm.out_hidden_size);
		const uint64_t ch = sp.content_hash;
		std::memcpy(buf + 16u, &ch, sizeof(ch));
		put_le32(buf + 24u, sp.n_tokens);
		for (uint32_t k = 0u; k < sp.n_tokens; ++k) {
			put_le32(buf + 28u, k);
			const Digest32 hd = sha256_bytes(buf, sizeof(buf));
			uint32_t hv = 0u;
			std::memcpy(&hv, hd.data(), sizeof(hv));
			req.prefix_key_ids[sp.prompt_offset + k] =
				-static_cast<int32_t>((hv & 0x7FFFFFFEu) | 1u);
		}
	}

	item.vision = std::move(pv);
	std::vector<DecodedAudio>().swap(item.req.audios);
	return 0;
}

int DualGpuEngine::submit_batch_request(BatchSubmitItem item)
{
	if (!exec_)
		return -ENOTSUP;
	if (cfg_.is_encoder_only())
		return -ENOTSUP;
	if (!item.req.images.empty() || !item.req.videos.empty() || !item.req.image_spans.empty()) {
		std::string verr;
		const int rc = prepare_vision_request(item, &verr);
		if (rc != 0) {
			if (!item.on_done)
				return rc;
			RunStats st;
			st.prompt_tokens = static_cast<uint32_t>(item.req.prompt_ids.size());
			item.on_done(rc, st, verr);
			return 0;
		}
	}
	if (!item.req.audios.empty() || !item.req.audio_spans.empty()) {
		std::string aerr;
		const int rc = prepare_audio_vlm_request(item, &aerr);
		if (rc != 0) {
			if (!item.on_done)
				return rc;
			RunStats st;
			st.prompt_tokens = static_cast<uint32_t>(item.req.prompt_ids.size());
			item.on_done(rc, st, aerr);
			return 0;
		}
	}
	{
		std::string lerr;
		const int lrc =
			resolve_request_loras(item.req, item.resolved_loras, item.lora_sig, &lerr);
		if (lrc != 0) {
			if (!item.on_done)
				return lrc;
			RunStats st;
			st.prompt_tokens = static_cast<uint32_t>(item.req.prompt_ids.size());
			item.on_done(lrc, st, lerr);
			return 0;
		}
		if (!item.req.prompt_cache_key.empty()) {
			const std::string tagged = "cinder-pck-v1:" + item.req.prompt_cache_key;
			const Digest16 d = sha256_prefix16(tagged.data(), tagged.size());
			uint64_t salt = 0u;
			std::memcpy(&salt, d.data(), sizeof(salt));
			if (salt == 0u)
				salt = 0x9E3779B97F4A7C15ULL;
			item.prompt_cache_salt = salt;
		}
		if (item.lora_sig != 0u || item.prompt_cache_salt != 0u) {
			if (item.req.prefix_key_ids.size() != item.req.prompt_ids.size())
				item.req.prefix_key_ids = item.req.prompt_ids;
			for (int32_t &k : item.req.prefix_key_ids)
				k = prefix_key_for_token(item.lora_sig, item.prompt_cache_salt, k);
		}
	}
	return exec_->submit(std::move(item));
}

bool DualGpuEngine::step_batch(std::string *err, bool has_external_waiters)
{
	if (!exec_)
		return false;
	return exec_->step_once(err, has_external_waiters);
}

void DualGpuEngine::cancel_all_batch_requests()
{
	if (exec_)
		exec_->cancel_all();
}

std::vector<BatchSlotStatus> DualGpuEngine::ExecState::list_slot_statuses() const
{
	std::lock_guard<std::mutex> lk(slot_meta_mu_);
	return slot_statuses_;
}

int DualGpuEngine::ExecState::get_slot_snapshot(uint32_t slot_id,
                                                std::shared_ptr<const PrefixCacheEntry> &out) const
{
	out.reset();
	std::lock_guard<std::mutex> lk(slot_meta_mu_);
	if (slot_id >= max_slots_)
		return -EINVAL;
	if (slot_statuses_[slot_id].is_processing || slot_installing_[slot_id])
		return -EBUSY;
	if (!retained_snapshots_[slot_id])
		return -ENOENT;
	out = retained_snapshots_[slot_id];
	return 0;
}

int DualGpuEngine::ExecState::install_slot_snapshot(uint32_t slot_id,
                                                    std::vector<int32_t> tokens,
                                                    StateSnapshot primary,
                                                    StateSnapshot secondary,
                                                    uint32_t &out_tokens)
{
	out_tokens = 0u;
	if (tokens.empty() || primary.empty())
		return -EINVAL;
	{
		std::lock_guard<std::mutex> lk(slot_meta_mu_);
		if (slot_id >= max_slots_)
			return -EINVAL;
		if (slot_statuses_[slot_id].is_processing || slot_installing_[slot_id])
			return -EBUSY;
		slot_installing_[slot_id] = true;
	}
	struct InstallGuard {
		std::mutex &mu;
		std::vector<bool> &installing;
		uint32_t sid;
		bool active = true;
		~InstallGuard()
		{
			if (active) {
				std::lock_guard<std::mutex> lk(mu);
				installing[sid] = false;
			}
		}
	} guard{slot_meta_mu_, slot_installing_, slot_id};

	auto owned = std::make_shared<PrefixCacheEntry>();
	owned->tokens         = std::move(tokens);
	owned->primary_snap   = std::move(primary);
	owned->secondary_snap = std::move(secondary);
	std::shared_ptr<const PrefixCacheEntry> entry;
	if (eng_.prefix_cache_ && eng_.prefix_cache_->enabled()) {
		(void)eng_.prefix_cache_->insert(owned, &entry);
	}
	if (!entry)
		entry = std::move(owned);

	const uint32_t ntok = static_cast<uint32_t>(entry->tokens.size());
	{
		std::lock_guard<std::mutex> lk(slot_meta_mu_);
		retained_snapshots_[slot_id]            = std::move(entry);
		slot_statuses_[slot_id].has_snapshot    = true;
		slot_statuses_[slot_id].snapshot_tokens = ntok;
		slot_installing_[slot_id]               = false;
		guard.active                            = false;
	}
	out_tokens = ntok;
	return 0;
}

int DualGpuEngine::ExecState::erase_slot_snapshot(uint32_t slot_id, uint32_t &out_erased_tokens)
{
	out_erased_tokens = 0u;
	std::lock_guard<std::mutex> lk(slot_meta_mu_);
	if (slot_id >= max_slots_)
		return -EINVAL;
	if (slot_statuses_[slot_id].is_processing || slot_installing_[slot_id])
		return -EBUSY;
	if (retained_snapshots_[slot_id]) {
		out_erased_tokens = static_cast<uint32_t>(retained_snapshots_[slot_id]->tokens.size());
		retained_snapshots_[slot_id].reset();
	}
	slot_statuses_[slot_id].has_snapshot    = false;
	slot_statuses_[slot_id].snapshot_tokens = 0u;
	return 0;
}

BatchRuntimeStatus DualGpuEngine::batch_status() const
{
	if (!exec_) {
		BatchRuntimeStatus st{};
		st.max_slots = effective_slots_;
		return st;
	}
	return exec_->status();
}

std::vector<BatchSlotStatus> DualGpuEngine::list_slot_statuses() const
{
	if (!exec_)
		return {};
	return exec_->list_slot_statuses();
}

int DualGpuEngine::get_slot_snapshot(uint32_t slot_id,
                                     std::shared_ptr<const PrefixCacheEntry> &out) const
{
	if (!exec_)
		return -EINVAL;
	return exec_->get_slot_snapshot(slot_id, out);
}

int DualGpuEngine::install_slot_snapshot(uint32_t slot_id,
                                         std::vector<int32_t> tokens,
                                         StateSnapshot primary,
                                         StateSnapshot secondary,
                                         uint32_t &out_tokens)
{
	if (!exec_)
		return -EINVAL;
	return exec_->install_slot_snapshot(slot_id, std::move(tokens), std::move(primary),
	                                    std::move(secondary), out_tokens);
}

int DualGpuEngine::erase_slot_snapshot(uint32_t slot_id, uint32_t &out_erased_tokens)
{
	if (!exec_)
		return -EINVAL;
	return exec_->erase_slot_snapshot(slot_id, out_erased_tokens);
}
void DualGpuEngine::debug_set_force_verify_batched_enotsup(bool enable)
{
	if (exec_)
		exec_->set_force_verify_batched_enotsup(enable);
}

bool DualGpuEngine::debug_slot_hold_curve(uint32_t slot_id, SpecHoldCostCurve &out_curve,
                                          uint32_t *out_current_k) const
{
	if (!exec_)
		return false;
	return exec_->debug_slot_hold_curve(slot_id, out_curve, out_current_k);
}

bool DualGpuEngine::debug_kv_block_bounds(uint32_t &out_total, uint32_t &out_max,
                                          uint32_t &out_avail) const
{
	out_total = 0u;
	out_max = 0u;
	out_avail = 0u;
	if (!exec_)
		return false;
	out_total = exec_->min_total_kv_blocks();
	out_max = exec_->min_max_kv_blocks();
	out_avail = exec_->min_avail_kv_blocks();
	return true;
}

std::unique_ptr<ComputeBackend>
DualGpuEngine::debug_swap_primary_backend(std::unique_ptr<ComputeBackend> be)
{
	if (exec_has_work())
		return be;
	if (exec_)
		exec_->prepare_backend_swap();
	std::unique_ptr<ComputeBackend> prev = std::move(primary_);
	primary_ = std::move(be);
	rebuild_spec_drafter();
	if (exec_)
		exec_->finish_backend_swap();
	refresh_kv_pool_stats();
	return prev;
}

std::unique_ptr<ComputeBackend>
DualGpuEngine::debug_swap_secondary_backend(std::unique_ptr<ComputeBackend> be)
{
	if (exec_has_work())
		return be;
	if (exec_)
		exec_->prepare_backend_swap();
	std::unique_ptr<ComputeBackend> prev = std::move(secondary_);
	secondary_ = std::move(be);
	rebuild_spec_drafter();
	if (exec_)
		exec_->finish_backend_swap();
	refresh_kv_pool_stats();
	return prev;
}

int DualGpuEngine::embed_sequence(const std::vector<int32_t> &ids, EmbedPoolMode pool,
                                  bool l2_normalize, std::vector<float> &out, std::string *err,
                                  const std::vector<int32_t> *token_type_ids)
{
	out.clear();
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->embed_sequence(ids, pool, l2_normalize, out, err, token_type_ids);
}

int DualGpuEngine::rerank_documents(const std::string &query,
                                    const std::vector<std::string> &documents,
                                    const RerankOptions &opts, RerankResult &out, std::string *err)
{
	out = RerankResult{};
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->rerank_documents(query, documents, opts, out, err);
}

int DualGpuEngine::ExecState::run_score_chunk(const int32_t *ids, uint32_t p, uint32_t n,
                                              const scope::ScopePlan *scope_plan, float *logits_out,
                                              std::string *err,
                                              scope::ScopeStepCapture *capture_out,
                                              bool last_token_only, bool use_decode_backend)
{
	bool include_primary = true;
	bool include_secondary = false;
	if (topology_)
		topology_->lora_targets(/*is_eval_utility=*/true, use_decode_backend,
		                        include_primary, include_secondary);
	if (int lrc = apply_loras_for_step(eng_.default_active_loras(), include_primary,
	                                   include_secondary, err);
	    lrc != 0)
		return lrc;
	TeacherForcedStepContext tctx{};
	tctx.ids = ids;
	tctx.pos = p;
	tctx.n_tokens = n;
	tctx.scope_plan = scope_plan;
	tctx.logits_out = logits_out;
	tctx.capture_out = capture_out;
	tctx.last_token_only = last_token_only;
	tctx.use_decode_backend = use_decode_backend;
	tctx.err = err;
	return topology_->run_teacher_forced_step(tctx);
}

int DualGpuEngine::ExecState::score_sequence(const std::vector<int32_t> &all_tokens,
					     const ScoreSequenceOptions &opts,
					     ScoreSequenceResult &out,
					     std::string *err)
{
	out = ScoreSequenceResult{};
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (all_tokens.size() < 2u) {
		set_err(err, "score_sequence requires at least 2 tokens");
		return -EINVAL;
	}
	const uint32_t feed_len = static_cast<uint32_t>(all_tokens.size() - 1u);
	if (opts.score_start_pos >= feed_len) {
		set_err(err, "score_start_pos out of range");
		return -EINVAL;
	}
	if (feed_len > eng_.opts_.context_len) {
		set_err(err, "score_sequence input exceeds context_len");
		return -EINVAL;
	}
	if (feed_len > eng_.effective_kv_seq_limit()) {
		set_err(err, "score_sequence input exceeds --kv-pool-tokens capacity");
		return -ENOSPC;
	}
	const uint32_t vocab = eng_.cfg_.vocab_size;
	for (int32_t id : all_tokens) {
		if (id < 0 || static_cast<uint32_t>(id) >= vocab) {
			set_err(err, "score_sequence token id outside vocabulary");
			return -EINVAL;
		}
	}

	const uint32_t top_k      = std::min<uint32_t>(opts.top_k, std::min<uint32_t>(10u, vocab));
	/* Every scored row returns full-vocabulary logits, so an auto-sized prefill chunk is not taken here. */
	const uint32_t chunk_cap  = eng_.opts_.prefill_chunk_explicit
					    ? std::max<uint32_t>(1u, eng_.opts_.prefill_chunk)
					    : std::max<uint32_t>(1u, std::min(eng_.opts_.prefill_chunk, kDefaultPrefillChunk));
	const Slot0EvalTarget eval = resolve_slot0_eval_target(/*use_decode_backend=*/false);
	const uint32_t n_scored   = feed_len - opts.score_start_pos;
	out.target_ids.reserve(n_scored);
	out.target_logprobs.reserve(n_scored);
	out.top_ids.reserve(n_scored);
	out.top_logprobs.reserve(n_scored);

	eval.reset_slot0();

	std::vector<float> chunk_logits;
	int                rc = 0;
	for (uint32_t p = 0u; p < feed_len && rc == 0;) {
		if ((opts.cancel_flag && opts.cancel_flag->load(std::memory_order_relaxed)) ||
		    cancel_all_flag_.load(std::memory_order_acquire)) {
			set_err(err, "score_sequence cancelled");
			rc = -ECANCELED;
			break;
		}
		const uint32_t n = std::min(chunk_cap, feed_len - p);
		if (opts.on_progress)
			opts.on_progress(p, p + n, feed_len);

		rc = reserve_slot0_or_grow(eval, p + n - 1u);
		if (rc != 0) {
			set_err(err, rc == -ENOSPC ? "score_sequence exceeds KV pool capacity"
						   : "reserve_batch_kv_blocks failed (" + std::to_string(rc) + ")");
			break;
		}

		const bool chunk_scored = (p + n > opts.score_start_pos);
		if (chunk_scored)
			chunk_logits.resize(static_cast<size_t>(n) * vocab);

		std::string chunk_err;
		rc = run_score_chunk(all_tokens.data() + p, p, n,
				     opts.scope_plan ? opts.scope_plan.get() : nullptr,
				     chunk_scored ? chunk_logits.data() : nullptr,
				     &chunk_err);
		if (rc != 0) {
			set_err(err, chunk_err.empty() ? "score_sequence forward failed (" + std::to_string(rc) + ")" : chunk_err);
			break;
		}

		if (chunk_scored) {
			const uint32_t first_t = (p < opts.score_start_pos) ? (opts.score_start_pos - p) : 0u;
			for (uint32_t t = first_t; t < n; t++) {
				const uint32_t seq_pos   = p + t;
				const int32_t  target_id = all_tokens[seq_pos + 1u];
				const float   *row       = chunk_logits.data() + static_cast<size_t>(t) * vocab;

				float max_v = -std::numeric_limits<float>::infinity();
				for (uint32_t v = 0u; v < vocab; v++) {
					if (std::isfinite(row[v]) && row[v] > max_v)
						max_v = row[v];
				}
				double sum_exp = 0.0;
				if (std::isfinite(max_v)) {
					for (uint32_t v = 0u; v < vocab; v++) {
						if (std::isfinite(row[v]))
							sum_exp += std::exp(static_cast<double>(row[v] - max_v));
					}
				}
				const double lse = (sum_exp > 0.0 && std::isfinite(max_v))
							   ? (static_cast<double>(max_v) + std::log(sum_exp))
							   : 0.0;
				const float target_lp =
					(sum_exp > 0.0 && std::isfinite(row[target_id]))
						? static_cast<float>(static_cast<double>(row[target_id]) - lse)
						: -std::numeric_limits<float>::infinity();

				out.target_ids.push_back(target_id);
				out.target_logprobs.push_back(target_lp);

				std::vector<int32_t> tids;
				std::vector<float>   tlps;
				if (top_k > 0u && sum_exp > 0.0) {
					/* Maintain small sorted top-K list in O(V * K) without sorting full vocab. */
					struct Cand {
						int32_t id;
						float   logit;
					};
					std::vector<Cand> best;
					best.reserve(top_k + 1u);
					for (uint32_t v = 0u; v < vocab; v++) {
						const float lv = row[v];
						if (!std::isfinite(lv))
							continue;
						if (best.size() < top_k || lv > best.back().logit) {
							Cand c{static_cast<int32_t>(v), lv};
							auto it = std::lower_bound(
								best.begin(), best.end(), c,
								[](const Cand &a, const Cand &b) {
									return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
								});
							best.insert(it, c);
							if (best.size() > top_k)
								best.pop_back();
						}
					}
					tids.reserve(best.size());
					tlps.reserve(best.size());
					for (const auto &c : best) {
						tids.push_back(c.id);
						tlps.push_back(static_cast<float>(static_cast<double>(c.logit) - lse));
					}
				}
				out.top_ids.push_back(std::move(tids));
				out.top_logprobs.push_back(std::move(tlps));
			}
		}

		p += n;
	}

	if (rc == 0 && opts.on_progress)
		opts.on_progress(feed_len, feed_len, feed_len);
	eval.reset_slot0();
	eng_.refresh_kv_pool_stats();
	if (rc != 0)
		out = ScoreSequenceResult{};
	return rc;
}

int DualGpuEngine::score_sequence(const std::vector<int32_t> &all_tokens,
				  const ScoreSequenceOptions &opts,
				  ScoreSequenceResult &out,
				  std::string *err)
{
	out = ScoreSequenceResult{};
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->score_sequence(all_tokens, opts, out, err);
}

int DualGpuEngine::ExecState::benchmark_prefill_chunk(const std::vector<int32_t> &tokens,
                                                      uint32_t chunk_size, MatmulPath matmul_path,
                                                      uint32_t warmup_runs, uint32_t timed_runs,
                                                      double &out_median_ms, std::string *err)
{
	out_median_ms = 0.0;
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (tokens.empty() || chunk_size == 0u || timed_runs == 0u) {
		set_err(err, "invalid benchmark_prefill_chunk parameters");
		return -EINVAL;
	}
	if (chunk_size > eng_.opts_.prefill_chunk) {
		set_err(err, "chunk_size exceeds engine prefill_chunk scratch capacity");
		return -EINVAL;
	}
	if (tokens.size() > eng_.opts_.context_len ||
	    tokens.size() > eng_.effective_kv_seq_limit()) {
		set_err(err, "benchmark_prefill_chunk token count exceeds context/KV capacity");
		return -ENOSPC;
	}

	const Slot0EvalTarget eval = resolve_slot0_eval_target(/*use_decode_backend=*/false);
	const MatmulPath orig_path = eng_.opts_.matmul_path;

	struct ScopedMatmulRestore {
		ComputeBackend *p;
		ComputeBackend *s;
		MatmulPath orig;
		~ScopedMatmulRestore()
		{
			if (p && p->bind_thread() == 0)
				(void)p->set_matmul_path(orig);
			if (s && s->bind_thread() == 0)
				(void)s->set_matmul_path(orig);
		}
	} restore{eng_.primary_.get(), eng_.secondary_.get(), orig_path};

	if (eng_.primary_) {
		int brc = eng_.primary_->bind_thread();
		if (brc != 0) {
			set_err(err, "primary bind_thread failed (" + std::to_string(brc) + ")");
			return brc;
		}
		const int mrc = eng_.primary_->set_matmul_path(matmul_path);
		if (mrc != 0) {
			set_err(err,
			        "primary set_matmul_path failed (" + std::to_string(mrc) + ")");
			return mrc;
		}
	}
	if (eng_.secondary_) {
		int brc = eng_.secondary_->bind_thread();
		if (brc != 0) {
			set_err(err, "secondary bind_thread failed (" + std::to_string(brc) + ")");
			return brc;
		}
		const int mrc = eng_.secondary_->set_matmul_path(matmul_path);
		if (mrc != 0) {
			set_err(err,
			        "secondary set_matmul_path failed (" + std::to_string(mrc) + ")");
			return mrc;
		}
	}

	auto reset_slot0 = [&]() {
		eval.reset_slot0();
		eng_.refresh_kv_pool_stats();
	};

	const uint64_t total_runs =
		static_cast<uint64_t>(warmup_runs) + static_cast<uint64_t>(timed_runs);
	const uint32_t feed_len = static_cast<uint32_t>(tokens.size());
	std::vector<double> samples_ms;
	samples_ms.reserve(timed_runs);

	int rc = 0;
	for (uint64_t r = 0u; r < total_runs && rc == 0; ++r) {
		reset_slot0();
		const auto t0 = std::chrono::steady_clock::now();
		for (uint32_t p = 0u; p < feed_len && rc == 0;) {
			const uint32_t n = std::min(chunk_size, feed_len - p);
			rc = reserve_slot0_or_grow(eval, p + n - 1u);
			if (rc == 0) {
				rc = run_score_chunk(tokens.data() + p, p, n, nullptr, nullptr, err,
				                     nullptr, /*last_token_only=*/true);
			}
			p += n;
		}
		if (rc == 0) {
			eng_.sync_backends();
			const auto t1 = std::chrono::steady_clock::now();
			const double ms =
				std::chrono::duration<double, std::milli>(t1 - t0).count();
			if (r >= warmup_runs)
				samples_ms.push_back(ms);
		}
	}
	reset_slot0();
	if (rc != 0)
		return rc;
	if (samples_ms.empty()) {
		set_err(err, "no timing samples collected");
		return -EIO;
	}
	std::sort(samples_ms.begin(), samples_ms.end());
	out_median_ms = samples_ms[samples_ms.size() / 2u];
	return 0;
}

int DualGpuEngine::ExecState::benchmark_verify_window(const std::vector<int32_t> &prefix_tokens,
                                                      uint32_t m_rows, uint32_t warmup_runs,
                                                      uint32_t timed_runs, double &out_median_ms,
                                                      std::string *err)
{
	out_median_ms = 0.0;
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (m_rows == 0u || m_rows > eng_.opts_.prefill_chunk || timed_runs == 0u) {
		set_err(err, "invalid benchmark_verify_window parameters");
		return -EINVAL;
	}
	const uint64_t prefix_len64 = static_cast<uint64_t>(prefix_tokens.size());
	const uint64_t total_len64 = prefix_len64 + static_cast<uint64_t>(m_rows);
	if (total_len64 > static_cast<uint64_t>(eng_.opts_.context_len) ||
	    total_len64 > static_cast<uint64_t>(eng_.effective_kv_seq_limit())) {
		set_err(err, "benchmark_verify_window exceeds context/KV capacity");
		return -ENOSPC;
	}
	const uint32_t prefix_len = static_cast<uint32_t>(prefix_len64);
	const uint32_t total_len = static_cast<uint32_t>(total_len64);

	/* PrefillDecode / PrefillAccel verify & decode on secondary_ (decode_gpu). */
	const Slot0EvalTarget eval = resolve_slot0_eval_target(/*use_decode_backend=*/true);
	auto reset_slot0 = [&]() {
		eval.reset_slot0();
		eng_.refresh_kv_pool_stats();
	};

	reset_slot0();
	int rc = 0;
	const uint32_t pchunk = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	for (uint32_t p = 0u; p < prefix_len && rc == 0;) {
		const uint32_t n = std::min(pchunk, prefix_len - p);
		rc = reserve_slot0_or_grow(eval, p + n - 1u);
		if (rc == 0) {
			rc = run_score_chunk(prefix_tokens.data() + p, p, n, nullptr, nullptr, err,
			                     nullptr, /*last_token_only=*/true,
			                     /*use_decode_backend=*/true);
		}
		p += n;
	}
	if (rc == 0)
		rc = reserve_slot0_or_grow(eval, total_len - 1u);
	if (rc != 0) {
		reset_slot0();
		return rc;
	}

	const uint32_t vocab = std::max<uint32_t>(1u, eng_.cfg_.vocab_size);
	std::vector<int32_t> probe_ids(m_rows, 0);
	for (uint32_t i = 0u; i < m_rows; ++i)
		probe_ids[i] = static_cast<int32_t>((i + 1u) % vocab);
	std::vector<float> logits(static_cast<size_t>(m_rows) * vocab, 0.0f);

	const uint64_t total_runs =
		static_cast<uint64_t>(warmup_runs) + static_cast<uint64_t>(timed_runs);
	std::vector<double> samples_ms;
	samples_ms.reserve(timed_runs);

	for (uint64_t r = 0u; r < total_runs && rc == 0; ++r) {
		const auto t0 = std::chrono::steady_clock::now();
		rc = run_score_chunk(probe_ids.data(), prefix_len, m_rows, nullptr, logits.data(),
		                     err, nullptr, /*last_token_only=*/false,
		                     /*use_decode_backend=*/true);
		if (rc == 0) {
			eng_.sync_backends();
			const auto t1 = std::chrono::steady_clock::now();
			const double ms =
				std::chrono::duration<double, std::milli>(t1 - t0).count();
			if (r >= warmup_runs)
				samples_ms.push_back(ms);
		}
	}
	reset_slot0();
	if (rc != 0)
		return rc;
	if (samples_ms.empty()) {
		set_err(err, "no verify timing samples collected");
		return -EIO;
	}
	std::sort(samples_ms.begin(), samples_ms.end());
	out_median_ms = samples_ms[samples_ms.size() / 2u];
	return 0;
}

int DualGpuEngine::benchmark_prefill_chunk(const std::vector<int32_t> &tokens, uint32_t chunk_size,
                                           MatmulPath matmul_path, uint32_t warmup_runs,
                                           uint32_t timed_runs, double &out_median_ms,
                                           std::string *err)
{
	out_median_ms = 0.0;
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->benchmark_prefill_chunk(tokens, chunk_size, matmul_path, warmup_runs,
	                                      timed_runs, out_median_ms, err);
}

int DualGpuEngine::benchmark_verify_window(const std::vector<int32_t> &prefix_tokens,
                                           uint32_t m_rows, uint32_t warmup_runs,
                                           uint32_t timed_runs, double &out_median_ms,
                                           std::string *err)
{
	out_median_ms = 0.0;
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->benchmark_verify_window(prefix_tokens, m_rows, warmup_runs, timed_runs,
	                                      out_median_ms, err);
}

int DualGpuEngine::ExecState::harvest_hidden_sequence(const std::vector<int32_t> &all_tokens,
						      const DualGpuEngine::HarvestHiddenOptions &opts,
						      const DualGpuEngine::HarvestTokenCallback &on_token,
						      std::string *err)
{
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (all_tokens.empty()) {
		set_err(err, "harvest_hidden_sequence requires at least 1 token");
		return -EINVAL;
	}
	const uint32_t n_tokens = static_cast<uint32_t>(all_tokens.size());
	if (opts.harvest_start_pos >= n_tokens) {
		set_err(err, "harvest_start_pos out of range");
		return -EINVAL;
	}
	if (n_tokens > eng_.opts_.context_len) {
		set_err(err, "harvest_hidden_sequence input exceeds context_len");
		return -EINVAL;
	}
	if (n_tokens > eng_.effective_kv_seq_limit()) {
		set_err(err, "harvest_hidden_sequence input exceeds --kv-pool-tokens capacity");
		return -ENOSPC;
	}
	const uint32_t vocab = eng_.cfg_.vocab_size;
	for (int32_t id : all_tokens) {
		if (id < 0 || static_cast<uint32_t>(id) >= vocab) {
			set_err(err, "harvest_hidden_sequence token id outside vocabulary");
			return -EINVAL;
		}
	}
	if (!on_token) {
		set_err(err, "harvest_hidden_sequence requires a non-null callback");
		return -EINVAL;
	}

	const uint32_t n_depth = eng_.cfg_.is_inkling2()
					 ? eng_.cfg_.inkling2.n_visits(eng_.cfg_.n_layers)
					 : eng_.cfg_.n_layers;
	std::vector<uint32_t> layers = opts.layers;
	if (layers.empty()) {
		layers.resize(n_depth);
		for (uint32_t l = 0u; l < n_depth; l++)
			layers[l] = l;
	} else {
		for (uint32_t l : layers) {
			if (l >= n_depth) {
				set_err(err, "harvest_hidden_sequence layer index out of range");
				return -EINVAL;
			}
		}
		std::sort(layers.begin(), layers.end());
		layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
	}
	const uint32_t stride    = std::max<uint32_t>(1u, opts.stride);
	const uint32_t chunk_cap = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	const Slot0EvalTarget eval = resolve_slot0_eval_target(/*use_decode_backend=*/false);
	ComputeBackend *head = head_backend_for_step(/*is_prefill=*/true);
	if (!head)
		head = eval.util_be;
	const uint32_t d_model   = eng_.cfg_.d_model;
	const uint32_t rdim      = eng_.cfg_.residual_dim();

	scope::ScopePlan cap_plan;
	if (opts.base_plan)
		cap_plan = *opts.base_plan;
	cap_plan.flags |= scope::kScopeCaptureLens;
	cap_plan.lens_layers = layers;

	eval.reset_slot0();

	auto reserve_up_to = [&](uint32_t end_pos) -> int {
		int r = reserve_slot0_or_grow(eval, end_pos);
		if (r != 0) {
			set_err(err, r == -ENOSPC ? "harvest_hidden_sequence exceeds KV pool capacity"
						  : "reserve_batch_kv_blocks failed (" + std::to_string(r) + ")");
		}
		return r;
	};

	std::vector<float> logits_buf;
	if (opts.need_logits)
		logits_buf.resize(vocab);
	std::vector<float> collapsed(static_cast<size_t>(layers.size()) * d_model);

	int      rc      = 0;
	uint32_t p       = 0u;
	auto check_cancel = [&]() -> bool {
		if ((opts.cancel_flag && opts.cancel_flag->load(std::memory_order_relaxed)) ||
		    cancel_all_flag_.load(std::memory_order_acquire)) {
			set_err(err, "harvest_hidden_sequence cancelled");
			rc = -ECANCELED;
			return true;
		}
		return false;
	};

	/* Chunk-prefill unharvested prefix [0, harvest_start_pos) without capture. */
	while (p < opts.harvest_start_pos && rc == 0) {
		if (check_cancel())
			break;
		const uint32_t n = std::min(chunk_cap, opts.harvest_start_pos - p);
		rc = reserve_up_to(p + n - 1u);
		if (rc != 0)
			break;
		std::string cerr;
		rc = run_score_chunk(all_tokens.data() + p, p, n,
				     opts.base_plan ? opts.base_plan.get() : nullptr,
				     nullptr, &cerr, nullptr);
		if (rc != 0) {
			set_err(err, cerr.empty() ? "harvest prefix forward failed" : cerr);
			break;
		}
		p += n;
		if (opts.on_progress)
			opts.on_progress(p, n_tokens);
	}

	/* Step through harvested region [harvest_start_pos, n_tokens). */
	while (p < n_tokens && rc == 0) {
		if (check_cancel())
			break;
		const bool want_this = (((p - opts.harvest_start_pos) % stride) == 0u);
		if (!want_this) {
			const uint32_t rem_to_next = stride - ((p - opts.harvest_start_pos) % stride);
			const uint32_t n = std::min(chunk_cap, std::min(rem_to_next, n_tokens - p));
			rc = reserve_up_to(p + n - 1u);
			if (rc != 0)
				break;
			std::string cerr;
			rc = run_score_chunk(all_tokens.data() + p, p, n,
					     opts.base_plan ? opts.base_plan.get() : nullptr,
					     nullptr, &cerr, nullptr);
			if (rc != 0) {
				set_err(err, cerr.empty() ? "harvest skip forward failed" : cerr);
				break;
			}
			p += n;
			if (opts.on_progress)
				opts.on_progress(p, n_tokens);
			continue;
		}

		rc = reserve_up_to(p);
		if (rc != 0)
			break;
		scope::ScopeStepCapture cap;
		std::string             cerr;
		rc = run_score_chunk(all_tokens.data() + p, p, 1u,
				     &cap_plan,
				     opts.need_logits ? logits_buf.data() : nullptr,
				     &cerr, &cap);
		if (rc != 0) {
			set_err(err, cerr.empty() ? "harvest step forward failed" : cerr);
			break;
		}
		bool all_captured = (cap.lens_hidden.size() >= static_cast<size_t>(layers.size()) * rdim) &&
				    (cap.lens_captured.size() >= layers.size());
		for (size_t i = 0u; all_captured && i < layers.size(); ++i) {
			if (cap.lens_captured[i] == 0u)
				all_captured = false;
		}
		if (!all_captured) {
			set_err(err, "backend did not capture expected lens_hidden layers");
			rc = -EIO;
			break;
		}
		const float *row_ptr = cap.lens_hidden.data();
		if (rdim != d_model) {
			ScopeCapability *head_scope = head->scope_capability();
			if (!head_scope) {
				rc = -ENOTSUP;
			} else {
				rc = head->bind_thread();
				if (rc == 0)
					rc = head_scope->collapse_hc_hidden(
						cap.lens_hidden.data(),
						static_cast<uint32_t>(layers.size()),
						collapsed.data());
			}
			if (rc != 0) {
				set_err(err, "collapse_hc_hidden failed during harvest");
				break;
			}
			row_ptr = collapsed.data();
		}
		const int32_t next_tok = (p + 1u < n_tokens) ? all_tokens[p + 1u] : -1;
		const bool    keep_going = on_token(p, next_tok, row_ptr,
						    opts.need_logits ? logits_buf.data() : nullptr);
		p += 1u;
		if (opts.on_progress)
			opts.on_progress(p, n_tokens);
		if (!keep_going)
			break;
	}

	eval.reset_slot0();
	eng_.refresh_kv_pool_stats();
	return rc;
}

int DualGpuEngine::ExecState::project_hidden_to_logits(const float *d_model_rows,
						       uint32_t n_rows,
						       float *logits_out,
						       std::string *err)
{
	if (!d_model_rows || !logits_out || n_rows == 0u) {
		set_err(err, "project_hidden_to_logits requires non-null buffers and n_rows > 0");
		return -EINVAL;
	}
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	ComputeBackend *head = ((eng_.opts_.mode == ExecMode::LayerSplit ||
	                         eng_.opts_.mode == ExecMode::PrefillAccel) &&
	                        eng_.secondary_)
	                               ? eng_.secondary_.get()
	                               : eng_.primary_.get();
	int rc = apply_backend_loras(head, eng_.default_active_loras());
	if (rc != 0) {
		set_err(err, "project_hidden_to_logits set_active_loras failed");
		return rc;
	}
	ScopeCapability *head_scope = head->scope_capability();
	if (!head_scope) {
		rc = -ENOTSUP;
	} else {
		rc = head->bind_thread();
		if (rc == 0)
			rc = head_scope->project_hidden_to_logits(d_model_rows, n_rows, logits_out);
	}
	if (rc != 0)
		set_err(err, "project_hidden_to_logits failed (" + std::to_string(rc) + ")");
	return rc;
}

int DualGpuEngine::harvest_hidden_sequence(const std::vector<int32_t> &all_tokens,
					   const HarvestHiddenOptions &opts,
					   const HarvestTokenCallback &on_token,
					   std::string *err)
{
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->harvest_hidden_sequence(all_tokens, opts, on_token, err);
}

int DualGpuEngine::project_hidden_to_logits(const float *d_model_rows,
					    uint32_t n_rows,
					    float *logits_out,
					    std::string *err)
{
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->project_hidden_to_logits(d_model_rows, n_rows, logits_out, err);
}

int DualGpuEngine::extract_lm_head_row(int32_t token_id,
				       std::vector<float> &lm_row_out,
				       std::vector<float> &output_norm_out,
				       std::string *err) const
{
	lm_row_out.clear();
	output_norm_out.clear();
	if (!store_) {
		set_err(err, "engine model store is not initialized");
		return -EINVAL;
	}
	if (token_id < 0 || static_cast<uint32_t>(token_id) >= cfg_.vocab_size) {
		set_err(err, "token_id out of vocabulary range");
		return -EINVAL;
	}
	const TensorView *head = store_->find_tensor("output.weight");
	if (!head && cfg_.tied_embeddings)
		head = store_->find_tensor("token_embd.weight");
	if (!head) {
		set_err(err, "model has no output.weight (and embeddings are not tied)");
		return -ENOENT;
	}

	const uint64_t expected_rows =
		(cfg_.is_inkling2() && cfg_.inkling2.vocab_padded > 0u)
			? static_cast<uint64_t>(cfg_.inkling2.vocab_padded)
			: static_cast<uint64_t>(cfg_.vocab_size);
	int rc = validate_weight_matrix(head, cfg_.d_model, expected_rows);
	if (rc != 0) {
		set_err(err, "lm_head tensor validation failed");
		return rc;
	}

	std::vector<std::vector<uint8_t>> plane_scratch;
	WeightBundle                      bundle{};
	rc = store_->materialize_bundle(*head, plane_scratch, bundle, err);
	if (rc != 0)
		return rc;
	const QuantCpuOps *head_ops = find_quant_cpu_ops(bundle.format);
	if (!head_ops || !head_ops->dequant_row) {
		set_err(err, "unsupported lm_head weight format for row extraction");
		return -ENOTSUP;
	}

	lm_row_out.assign(cfg_.d_model, 0.0f);
	dequant_weight_row(bundle, static_cast<uint64_t>(token_id), cfg_.d_model, lm_row_out.data());

	/* Only Qwen4Exp mHC omits output_norm.weight; GLM-5.3 and standard/Inkling2 models apply it. */
	const bool uses_output_norm = !(cfg_.has_mhc() && cfg_.mhc_variant == MhcVariant::Qwen4Exp);
	if (uses_output_norm) {
		const TensorView *onorm = store_->find_tensor("output_norm.weight");
		if (onorm) {
			if (onorm->dims[0] != cfg_.d_model || onorm->nelements() != cfg_.d_model) {
				set_err(err, "output_norm.weight shape mismatch");
				return -EINVAL;
			}
			std::vector<std::vector<uint8_t>> norm_scratch;
			WeightBundle                      norm_bundle{};
			rc = store_->materialize_bundle(*onorm, norm_scratch, norm_bundle, err);
			if (rc != 0)
				return rc;
			const QuantCpuOps *norm_ops = find_quant_cpu_ops(norm_bundle.format);
			if (!norm_ops || !norm_ops->dequant_row) {
				set_err(err, "unsupported output_norm.weight format");
				return -ENOTSUP;
			}
			output_norm_out.assign(cfg_.d_model, 0.0f);
			dequant_weight_row(norm_bundle, 0u, cfg_.d_model, output_norm_out.data());
		}
	}
	return 0;
}

} /* namespace cinder */
