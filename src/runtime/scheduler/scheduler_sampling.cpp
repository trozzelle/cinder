#include "runtime/scheduler/internal/scheduler_impl.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

namespace scheduler_internal
{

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

void release_logprobs(SlotSampling &s, const TokenLogprobCallback &cb, bool include_partial)
{
	while (!s.pending.empty()) {
		const SlotSampling::PendingLogprob &front = s.pending.front();
		const bool visible = include_partial ? (front.start < s.released_bytes)
		                                     : (front.end <= s.released_bytes);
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
		const bool visible = include_partial ? (front.start < s.released_bytes)
		                                     : (front.end <= s.released_bytes);
		if (!visible)
			break;
		if (cb) {
			front.ev.index = s.scope_token_idx++;
			cb(front.ev);
		}
		s.scope_pending.pop_front();
	}
}

uint32_t scope_depth_count(const ModelConfig &cfg)
{
	return cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
}

scope::ScopeTokenEvent build_scope_token_event(int32_t tok_id, const std::string &piece,
                                               uint32_t n_layers, const TokenLogprob *lp,
                                               ScopeStepTelemetry *telemetry)
{
	scope::ScopeTokenEvent ev;
	ev.token_id = tok_id;
	ev.text = piece;
	ev.n_layers = n_layers;
	if (lp) {
		ev.prob = std::isfinite(lp->logprob) ? std::exp(lp->logprob) : 0.0f;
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
		ev.step = std::move(telemetry->step);
		ev.lens_active = std::move(telemetry->lens_active);
		ev.lens_logit = std::move(telemetry->lens_logit);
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
int32_t sample_request_token(float *logits, uint32_t vocab, const GenerateRequest &req,
                             const SlotSampling &samp, const EngineOptions &opts,
                             std::mt19937_64 &rng, TokenLogprob *lp_out, uint32_t top_k_override)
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
		const uint32_t eff_top_k =
			std::max(req.include_logprobs ? req.top_logprobs : 0u, top_k_override);
		*lp_out = compute_token_logprob(logits, vocab, tok, eff_top_k);
	}
	if (c)
		(void)c->accept_token(tok);
	return tok;
}

uint32_t compact_topk_needed(const GenerateRequest &req, const SlotSampling &samp,
                             const EngineOptions &eff_opts, HeadScreenMode mode, bool dump_logits)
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

void build_compact_filtered_probs(const CompactLogitRow &row, float temperature, uint32_t top_k,
                                  float top_p, std::vector<std::pair<int32_t, float>> &out_asc)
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
	float max_raw = -std::numeric_limits<float>::infinity();
	bool has_finite = false;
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
			max_raw = v;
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
		const double max_d = static_cast<double>(max_raw);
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
		float cum = 0.0f;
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

int32_t sample_asc_sparse_probs(const std::vector<std::pair<int32_t, float>> &asc_probs,
                                std::mt19937_64 &rng)
{
	if (asc_probs.empty())
		return 0;
	std::uniform_real_distribution<float> dist(0.0f, 1.0f);
	const float u = dist(rng);
	float cum = 0.0f;
	for (const auto &kv : asc_probs) {
		cum += kv.second;
		if (u < cum)
			return kv.first;
	}
	return asc_probs.back().first;
}

int32_t sample_compact_row(const CompactLogitRow &row, const EngineOptions &opts,
                           std::mt19937_64 &rng)
{
	if (!is_stochastic_temperature(opts.temperature))
		return (row.count > 0u) ? row.ids[0] : 0;
	std::vector<std::pair<int32_t, float>> asc;
	build_compact_filtered_probs(row, opts.temperature, opts.top_k, opts.top_p, asc);
	return sample_asc_sparse_probs(asc, rng);
}

void verify_compact_speculative_drafts(const CompactLogitRow *rows, uint32_t vocab_size,
                                       const int32_t *verify_tokens, uint32_t K,
                                       const EngineOptions &eff_opts, bool stochastic,
                                       const std::vector<std::vector<float>> &draft_probs,
                                       std::mt19937_64 &rng, uint32_t &out_n_accepted,
                                       int32_t &out_bonus_tok)
{
	out_n_accepted = 0u;
	out_bonus_tok = 0;
	if (!rows || !verify_tokens || vocab_size == 0u)
		return;

	bool all_accepted = true;
	std::vector<std::pair<int32_t, float>> target_asc;
	std::vector<std::pair<int32_t, float>> residual_asc;

	for (uint32_t i = 0u; i < K; i++) {
		const CompactLogitRow &row = rows[i];
		const int32_t d_tok = verify_tokens[i + 1u];
		if (!stochastic) {
			const int32_t t_tok = (row.count > 0u) ? row.ids[0] : 0;
			if (t_tok == d_tok) {
				out_n_accepted++;
			} else {
				out_bonus_tok = t_tok;
				all_accepted = false;
				break;
			}
		} else {
			build_compact_filtered_probs(row, eff_opts.temperature, eff_opts.top_k,
			                             eff_opts.top_p, target_asc);
			const bool d_ok = (d_tok >= 0 && static_cast<uint32_t>(d_tok) < vocab_size);
			float px = 0.0f;
			if (d_ok) {
				auto it = std::lower_bound(
					target_asc.begin(), target_asc.end(), d_tok,
					[](const auto &p, int32_t k) { return p.first < k; });
				if (it != target_asc.end() && it->first == d_tok)
					px = it->second;
			}
			const float qx = (d_ok && i < draft_probs.size() &&
			                  static_cast<size_t>(d_tok) < draft_probs[i].size())
			                         ? draft_probs[i][static_cast<size_t>(d_tok)]
			                         : 0.0f;
			const float accept_prob =
				(qx > 0.0f) ? std::min(1.0f, px / qx) : (px > 0.0f ? 1.0f : 0.0f);
			std::uniform_real_distribution<float> dist(0.0f, 1.0f);
			if (dist(rng) < accept_prob) {
				out_n_accepted++;
			} else {
				residual_asc.clear();
				double rsum = 0.0;
				for (const auto &kv : target_asc) {
					const int32_t tok_id = kv.first;
					const float qv =
						(tok_id >= 0 && i < draft_probs.size() &&
					         static_cast<size_t>(tok_id) <
					                 draft_probs[i].size())
							? draft_probs[i]
								     [static_cast<size_t>(tok_id)]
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
void verify_constrained_drafts(TokenConstraint &constraint, const Tokenizer &tok,
                               float *verify_logits, uint32_t vocab_size,
                               const int32_t *verify_tokens, uint32_t K, uint32_t emit_budget,
                               const EngineOptions &eff_opts, bool stochastic,
                               const std::vector<std::vector<float>> &draft_probs,
                               std::mt19937_64 &rng, std::vector<float> &target_p,
                               std::vector<float> &residual_p, uint32_t &out_n_accepted,
                               int32_t &out_bonus_tok)
{
	out_n_accepted = 0u;
	out_bonus_tok = verify_tokens[0];
	for (uint32_t i = 0u; i < K; i++) {
		float *row = verify_logits + static_cast<size_t>(i) * vocab_size;
		const int32_t d_tok = verify_tokens[i + 1u];
		constraint.mask_logits(row, vocab_size);

		bool accepted = false;
		int32_t replacement = 0;
		if (!stochastic) {
			replacement = argmax_token(row, vocab_size);
			accepted = (replacement == d_tok);
		} else {
			build_filtered_probs(row, vocab_size,
			                     sampling_filters_from_options(eff_opts), target_p,
			                     nullptr);
			const bool d_ok = (d_tok >= 0 && static_cast<uint32_t>(d_tok) < vocab_size);
			const float px = d_ok ? target_p[static_cast<size_t>(d_tok)] : 0.0f;
			const float qx = (d_ok && i < draft_probs.size() &&
			                  static_cast<size_t>(d_tok) < draft_probs[i].size())
			                         ? draft_probs[i][static_cast<size_t>(d_tok)]
			                         : 0.0f;
			const float accept_prob =
				(qx > 0.0f) ? std::min(1.0f, px / qx) : (px > 0.0f ? 1.0f : 0.0f);
			std::uniform_real_distribution<float> coin(0.0f, 1.0f);
			accepted = coin(rng) < accept_prob;
			if (!accepted) {
				residual_p.resize(vocab_size);
				double rsum = 0.0;
				for (uint32_t v = 0u; v < vocab_size; v++) {
					const float qv = (i < draft_probs.size() &&
					                  v < draft_probs[i].size())
					                         ? draft_probs[i][v]
					                         : 0.0f;
					const float diff = target_p[v] - qv;
					residual_p[v] = diff > 0.0f ? diff : 0.0f;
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

} /* namespace scheduler_internal */

} /* namespace cinder */
