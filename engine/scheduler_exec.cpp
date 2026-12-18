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

inline double elapsed_us(SteadyClock::time_point t0, SteadyClock::time_point t1)
{
	return std::chrono::duration<double, std::micro>(t1 - t0).count();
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
size_t inkling2_boundary_payload_bytes(const ModelConfig &cfg,
				       uint32_t visit_idx,
				       uint32_t n_tokens,
				       bool wire_f32)
{
	uint32_t nb = 0u, n_bank = 0u;
	bool has_pre = false, has_bank = false;
	size_t bytes = 0u;
	if (inkling2_expected_boundary_shape(cfg, visit_idx, nb, n_bank, has_pre, has_bank) == 0) {
		bytes = inkling2_boundary_state_bytes(
			n_tokens, cfg.d_model, nb, n_bank, has_pre, has_bank, wire_f32);
	}
	if (bytes == 0u)
		bytes = inkling2_boundary_state_bytes(cfg, n_tokens, wire_f32);
	return bytes;
}


int sync_shared_direction(macrdna_metal_buf_t *shared,
			  BackendKind src,
			  BackendKind dst,
			  size_t offset,
			  size_t bytes)
{
	if (!shared || bytes == 0u)
		return 0;
	if (src == BackendKind::Metal && dst != BackendKind::Metal)
		return macrdna_metal_buf_sync_to_r9700(shared, offset, bytes);
	if (src != BackendKind::Metal && dst == BackendKind::Metal)
		return macrdna_metal_buf_sync_to_metal(shared, offset, bytes);
	macrdna_metal_barrier_publish();
	return 0;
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

class ScopedBackendScope {
public:
	ScopedBackendScope() = default;
	ScopedBackendScope(ComputeBackend *backend,
			   const scope::ScopePlan *plan,
			   scope::ScopeStepCapture *cap)
	    : backend_(backend)
	{
		if (backend_ && plan)
			backend_->set_scope_context(plan, cap);
		else
			backend_ = nullptr;
	}
	ScopedBackendScope(ComputeBackend *backend,
			   const scope::ScopePlan *const *plans,
			   scope::ScopeStepCapture *const *caps,
			   uint32_t n_items)
	    : backend_(backend)
	{
		if (backend_ && plans && n_items > 0u)
			backend_->set_scope_context_batched(plans, caps, n_items);
		else
			backend_ = nullptr;
	}
	~ScopedBackendScope()
	{
		if (backend_)
			backend_->set_scope_context(nullptr, nullptr);
	}
	ScopedBackendScope(const ScopedBackendScope &)            = delete;
	ScopedBackendScope &operator=(const ScopedBackendScope &) = delete;

private:
	ComputeBackend *backend_ = nullptr;
};

void merge_split_step_captures(const scope::ScopeStepCapture &primary_cap,
			       const scope::ScopeStepCapture &secondary_cap,
			       uint32_t v0_start,
			       uint32_t v0_end,
			       uint32_t v1_start,
			       uint32_t v1_end,
			       const ModelConfig &cfg,
			       scope::ScopeStepCapture &out)
{
	out = primary_cap;
	const uint32_t total_l = scope_depth_count(cfg);
	const uint32_t wk = std::max(primary_cap.write_k, secondary_cap.write_k);
	if (!secondary_cap.writes.empty() && wk > 0u) {
		out.write_k = wk;
		if (out.writes.size() < static_cast<size_t>(total_l) * wk)
			out.writes.resize(static_cast<size_t>(total_l) * wk, 0.0f);
		for (uint32_t l = v1_start; l < v1_end && l < total_l; l++) {
			const size_t off = static_cast<size_t>(l) * wk;
			if (off + wk <= secondary_cap.writes.size())
				std::copy_n(secondary_cap.writes.data() + off, wk, out.writes.data() + off);
		}
	}
	if (!secondary_cap.shares.empty()) {
		if (out.shares.size() < total_l)
			out.shares.resize(total_l, 0.0f);
		for (uint32_t l = v1_start; l < v1_end && l < total_l; l++) {
			if (l < secondary_cap.shares.size())
				out.shares[l] = secondary_cap.shares[l];
		}
	}
	const uint32_t rk = std::max(primary_cap.read_k, secondary_cap.read_k);
	if (!secondary_cap.reads.empty() && rk > 0u) {
		out.read_k = rk;
		if (out.reads.size() < static_cast<size_t>(total_l) * rk)
			out.reads.resize(static_cast<size_t>(total_l) * rk, 0.0f);
		for (uint32_t l = v1_start; l < v1_end && l < total_l; l++) {
			const size_t off = static_cast<size_t>(l) * rk;
			if (off + rk <= secondary_cap.reads.size())
				std::copy_n(secondary_cap.reads.data() + off, rk, out.reads.data() + off);
		}
	}
	if (secondary_cap.n_moe_layers > 0u && secondary_cap.expert_k > 0u) {
		const uint32_t ek = secondary_cap.expert_k;
		out.n_moe_layers  = std::max(out.n_moe_layers, secondary_cap.n_moe_layers);
		out.expert_k      = ek;
		const size_t tot  = static_cast<size_t>(out.n_moe_layers) * ek;
		if (out.expert_ids.size() < tot)
			out.expert_ids.resize(tot, 0u);
		if (out.expert_shares.size() < tot)
			out.expert_shares.resize(tot, 0u);
		for (uint32_t l = v1_start; l < v1_end; l++) {
			const uint32_t m = cfg.is_inkling2() ? l : cfg.moe_layer_index(l);
			if (m == 0xFFFFFFFFu)
				continue;
			const size_t off = static_cast<size_t>(m) * ek;
			if (off + ek <= secondary_cap.expert_ids.size() &&
			    off + ek <= secondary_cap.expert_shares.size() &&
			    off + ek <= out.expert_ids.size()) {
				std::copy_n(secondary_cap.expert_ids.data() + off, ek, out.expert_ids.data() + off);
				std::copy_n(secondary_cap.expert_shares.data() + off, ek, out.expert_shares.data() + off);
			}
		}
	}
	if (!secondary_cap.lens_captured.empty()) {
		const size_t n_lens = secondary_cap.lens_captured.size();
		const size_t rdim   = cfg.residual_dim();
		if (out.lens_captured.size() < n_lens)
			out.lens_captured.resize(n_lens, 0u);
		if (out.lens_hidden.size() < n_lens * rdim)
			out.lens_hidden.resize(n_lens * rdim, 0.0f);
		for (size_t i = 0u; i < n_lens; i++) {
			if (secondary_cap.lens_captured[i] &&
			    (i + 1u) * rdim <= secondary_cap.lens_hidden.size()) {
				std::copy_n(secondary_cap.lens_hidden.data() + i * rdim, rdim,
					    out.lens_hidden.data() + i * rdim);
				out.lens_captured[i] = 1u;
			}
		}
	}
	(void)v0_start;
	(void)v0_end;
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

using TimeInterval = std::pair<SteadyClock::time_point, SteadyClock::time_point>;

double merged_intervals_us(std::vector<TimeInterval> intervals)
{
	if (intervals.empty())
		return 0.0;
	std::sort(intervals.begin(), intervals.end(),
		  [](const TimeInterval &a, const TimeInterval &b) {
			  if (a.first != b.first)
				  return a.first < b.first;
			  return a.second < b.second;
		  });
	double total_us = 0.0;
	auto cur_start = intervals[0].first;
	auto cur_end   = std::max(intervals[0].first, intervals[0].second);
	for (size_t i = 1; i < intervals.size(); i++) {
		const auto s = intervals[i].first;
		const auto e = std::max(s, intervals[i].second);
		if (s <= cur_end) {
			if (e > cur_end)
				cur_end = e;
		} else {
			total_us += elapsed_us(cur_start, cur_end);
			cur_start = s;
			cur_end   = e;
		}
	}
	total_us += elapsed_us(cur_start, cur_end);
	return total_us;
}

int ring_acquire_write_cancelable(macrdna_metal_ring_t *ring,
				  std::atomic<bool> &failed,
				  struct macrdna_metal_ring_slot *out_slot)
{
	constexpr uint64_t kPollNs = 10'000'000ULL; /* 10 ms */
	for (;;) {
		if (failed.load(std::memory_order_acquire))
			return -ECANCELED;
		int rc = macrdna_metal_ring_acquire_write(ring, kPollNs, out_slot);
		if (rc == 0)
			return 0;
		if (rc == -ETIMEDOUT || rc == -EAGAIN)
			continue;
		return rc;
	}
}

int ring_acquire_read_cancelable(macrdna_metal_ring_t *ring,
				 std::atomic<bool> &failed,
				 struct macrdna_metal_ring_slot *out_slot)
{
	constexpr uint64_t kPollNs = 10'000'000ULL; /* 10 ms */
	for (;;) {
		if (failed.load(std::memory_order_acquire))
			return -ECANCELED;
		int rc = macrdna_metal_ring_acquire_read(ring, kPollNs, out_slot);
		if (rc == 0)
			return 0;
		if (rc == -ETIMEDOUT || rc == -EAGAIN)
			continue;
		return rc;
	}
}

int prefill_chunks_slot0(ComputeBackend *backend,
			 const ModelConfig &cfg,
			 uint32_t chunk_cap,
			 const std::vector<int32_t> &prompt_ids,
			 uint32_t start_pos,
			 uint32_t end_pos,
			 uint32_t layer_start,
			 uint32_t layer_end,
			 uint32_t &last_n_out,
			 const std::atomic<bool> *cancel_flag,
			 const std::atomic<bool> &global_cancel,
			 const scope::ScopePlan *scope_plan = nullptr,
			 scope::ScopeStepCapture *scope_cap = nullptr)
{
	const uint32_t chunk = std::max<uint32_t>(1u, chunk_cap);
	uint32_t pos = start_pos;
	uint32_t last_n = 0u;
	while (pos < end_pos) {
		if ((cancel_flag && cancel_flag->load(std::memory_order_relaxed)) ||
		    global_cancel.load(std::memory_order_acquire))
			return -ECANCELED;
		const uint32_t n = std::min(chunk, end_pos - pos);
		const bool is_last = (pos + n == end_pos);
		const bool bind_scope = (scope_plan != nullptr) &&
					(is_last || scope_plan->has_intervention());
		ScopedBackendScope scope_guard(bind_scope ? backend : nullptr,
					       scope_plan,
					       is_last ? scope_cap : nullptr);
		const bool skip_ple = (scope_plan != nullptr && scope_plan->disable_lookup);
		int rc = (cfg.needs_ple_tokens() && !skip_ple)
		                 ? backend->set_ple_tokens_slot(0u, prompt_ids.data() + pos, pos, n)
		                 : 0;
		if (rc == 0)
			rc = backend->embed_tokens(prompt_ids.data() + pos, n);
		if (rc == 0)
			rc = backend->run_layer_range_slot(layer_start, layer_end, 0u, pos, n);
		if (rc != 0)
			return rc;
		pos += n;
		last_n = n;
	}
	last_n_out = last_n;
	return 0;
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
 * Stage the multimodal inputs of prompt rows [p, p + n) on `be`: visual embedding rows (inject == true, call after
 * embed_tokens()), DeepStack residuals for layers in [layer_begin, layer_end), and explicit 3D MRoPE coordinates.
 * Backends clear all of it once the next run_layer_range_slot() consumes it.
 */
int vision_stage_chunk(ComputeBackend *be,
		       const PreparedVision &pv,
		       uint32_t p,
		       uint32_t n,
		       bool inject,
		       uint32_t layer_begin = 0u,
		       uint32_t layer_end = UINT32_MAX)
{
	if (!be || n == 0u)
		return -EINVAL;
	const size_t d = pv.d_model;
	std::vector<uint32_t> rows;
	std::vector<float>    emb;
	/* (span index, embedding index) for every visual row inside this chunk, in span order. */
	std::vector<std::pair<uint32_t, uint32_t>> srcs;
	for (uint32_t si = 0u; si < pv.spans.size(); si++) {
		const VisionImageSpan &sp = pv.spans[si];
		if (si >= pv.outputs.size() || !pv.outputs[si])
			return -EINVAL;
		const VisionOutput &o = *pv.outputs[si];
		if (o.d_model != d || o.embeddings.size() != static_cast<size_t>(o.n_tokens) * d)
			return -EINVAL;
		for (const auto &ds : o.deepstack) {
			if (ds.second.size() != o.embeddings.size())
				return -EINVAL;
		}
		if (sp.slice_offset > o.n_tokens || sp.n_tokens > o.n_tokens - sp.slice_offset)
			return -EINVAL;
		if (!sp.explicit_token_offsets.empty() &&
		    sp.explicit_token_offsets.size() != sp.n_tokens)
			return -EINVAL;
		for (uint32_t k = 0u; k < sp.n_tokens; k++) {
			const uint32_t row = sp.explicit_token_offsets.empty() ? sp.token_offset + k
									      : sp.explicit_token_offsets[k];
			if (row < p || (row - p) >= n)
				continue;
			rows.push_back(row - p);
			srcs.emplace_back(si, sp.slice_offset + k);
		}
	}
	std::vector<uint32_t> audio_rows;
	std::vector<std::pair<uint32_t, uint32_t>> audio_srcs;
	for (uint32_t si = 0u; si < pv.audio_spans.size(); si++) {
		const AudioVlmSpan &sp = pv.audio_spans[si];
		if (si >= pv.audio_outputs.size() || !pv.audio_outputs[si])
			return -EINVAL;
		const AudioVlmOutput &o = *pv.audio_outputs[si];
		if (o.d_model != d || o.n_tokens < sp.n_tokens ||
		    o.embeddings.size() != static_cast<size_t>(o.n_tokens) * d)
			return -EINVAL;
		for (uint32_t k = 0u; k < sp.n_tokens; k++) {
			const uint32_t row = sp.prompt_offset + k;
			if (row < p || (row - p) >= n)
				continue;
			audio_rows.push_back(row - p);
			audio_srcs.emplace_back(si, k);
		}
	}
	if (inject && (!rows.empty() || !audio_rows.empty())) {
		const uint32_t v_nrows = static_cast<uint32_t>(rows.size());
		const uint32_t a_nrows = static_cast<uint32_t>(audio_rows.size());
		const uint32_t total_nrows = v_nrows + a_nrows;
		std::vector<uint32_t> all_rows;
		all_rows.reserve(total_nrows);
		all_rows.insert(all_rows.end(), rows.begin(), rows.end());
		all_rows.insert(all_rows.end(), audio_rows.begin(), audio_rows.end());
		emb.resize(static_cast<size_t>(total_nrows) * d);
		for (uint32_t i = 0u; i < v_nrows; i++) {
			const VisionOutput &o = *pv.outputs[srcs[i].first];
			std::memcpy(emb.data() + static_cast<size_t>(i) * d,
			            o.embeddings.data() + static_cast<size_t>(srcs[i].second) * d,
			            d * sizeof(float));
		}
		for (uint32_t i = 0u; i < a_nrows; i++) {
			const AudioVlmOutput &o = *pv.audio_outputs[audio_srcs[i].first];
			std::memcpy(emb.data() + static_cast<size_t>(v_nrows + i) * d,
			            o.embeddings.data() +
			                    static_cast<size_t>(audio_srcs[i].second) * d,
			            d * sizeof(float));
		}
		int rc = be->inject_token_embeddings(n, all_rows.data(), emb.data(), total_nrows);
		if (rc != 0)
			return rc;
	}
	if (!rows.empty()) {
		const uint32_t nrows = static_cast<uint32_t>(rows.size());
		/* DeepStack: one residual buffer per target layer, zero rows where a span lacks that layer. */
		std::vector<uint32_t> layers;
		for (const auto &o : pv.outputs) {
			for (const auto &ds : o->deepstack) {
				if (ds.first >= layer_begin && ds.first < layer_end &&
				    std::find(layers.begin(), layers.end(), ds.first) == layers.end())
					layers.push_back(ds.first);
			}
		}
		for (uint32_t layer : layers) {
			emb.assign(static_cast<size_t>(nrows) * d, 0.0f);
			for (uint32_t i = 0u; i < nrows; i++) {
				const VisionOutput &o = *pv.outputs[srcs[i].first];
				for (const auto &ds : o.deepstack) {
					if (ds.first != layer)
						continue;
					std::memcpy(emb.data() + static_cast<size_t>(i) * d,
						    ds.second.data() + static_cast<size_t>(srcs[i].second) * d,
						    d * sizeof(float));
					break;
				}
			}
			int rc = be->set_deepstack_embeddings(layer, n, rows.data(), emb.data(), nrows);
			if (rc != 0)
				return rc;
		}
	}
	if (!pv.mrope_pos_3d.empty()) {
		int rc = be->set_mrope_positions(pv.mrope_pos_3d.data() + static_cast<size_t>(p) * 3u, n);
		if (rc != 0)
			return rc;
	}
	if (!pv.bidir_max_k.empty()) {
		if (p > pv.bidir_max_k.size() || n > pv.bidir_max_k.size() - p)
			return -EINVAL;
		bool any_bidir = false;
		for (uint32_t i = 0u; i < n; ++i) {
			if (pv.bidir_max_k[p + i] > p + i) {
				any_bidir = true;
				break;
			}
		}
		if (any_bidir) {
			int rc = be->set_bidir_attention_spans(pv.bidir_max_k.data() + p, n);
			if (rc != 0)
				return rc;
		}
	}
	return 0;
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

/*
 * Keep every bidirectional visual span [s, e) whole inside a single prefill chunk whenever it
 * fits within max_scratch_chunk: shrink to s - p if the span starts inside the chunk, or expand
 * to e - p if it starts at/before p and fits within max_scratch_chunk.
 */
uint32_t align_chunk_for_bidir_spans(const PreparedVision *pv, uint32_t p, uint32_t n,
                                     uint32_t target_end, uint32_t max_scratch_chunk)
{
	if (!pv || pv->bidir_spans.empty() || n == 0u)
		return n;
	const uint32_t chunk_end = p + n;
	for (const auto &sp : pv->bidir_spans) {
		if (sp.first < chunk_end && chunk_end < sp.second) {
			if (sp.first > p)
				return sp.first - p;
			if (sp.second - p <= max_scratch_chunk)
				return std::min(sp.second - p, target_end - p);
			break;
		}
	}
	return n;
}

} /* anonymous namespace */

enum class SlotState : uint8_t {
	Empty = 0,
	Prefilling = 1,
	Decoding = 2,
	RemotePrefilling = 3,
};

enum class PdPacketKind : uint8_t {
	LayerState = 0,
	BoundaryHidden = 1,
};

struct PdTransferPacket {
	PdPacketKind kind = PdPacketKind::LayerState;
	uint32_t layer = 0u;
	uint32_t pos_start = 0u;
	uint32_t n_tokens = 0u;
	size_t bytes = 0u;
	bool is_last_chunk = false;
};

struct DualGpuEngine::ExecState {
	static constexpr uint32_t kDecodeHeadroomBlocks = 2u;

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
	std::vector<int32_t>            neural_drafts_; /* drafts of the neural drafter before prompt-copy arbitration */
	std::vector<int32_t>            hybrid_drafts_; /* arbitrated drafts (neural + prompt-copy) of one round */
	std::vector<std::vector<float>> draft_probs_;
	std::vector<float>              target_p_;
	std::vector<float>              residual_p_;

	/* Persistent secondary expert worker for ExpertSplit overlap */
	std::mutex              ew_mu_;
	std::condition_variable ew_cv_req_;
	std::condition_variable ew_cv_done_;
	bool                    ew_started_  = false;
	bool                    ew_stop_     = false;
	uint64_t                ew_req_gen_  = 0u;
	uint64_t                ew_done_gen_ = 0u;
	uint32_t                ew_layer_    = 0u;
	uint32_t                ew_n_tokens_ = 0u;
	int                     ew_rc_       = 0;
	std::thread             ew_thread_;

	/* Persistent primary prefill worker for overlapped PrefillDecode / PrefillAccel */
	struct PdChunkPlan {
		uint32_t pos_start = 0u;
		uint32_t n_tokens = 0u;
		size_t pkt_begin = 0u;
		size_t pkt_end = 0u;
		bool is_last = false;
	};
	struct PdInflightJob {
		bool active = false;
		uint32_t slot_id = 0u;
		uint32_t k_layers = 0u;
		uint32_t start_pos = 0u;
		uint32_t target_end = 0u;
		uint32_t chunk = 0u;
		bool is_last_segment = false;
		bool is_accel = false;
		bool single_chunk_pipe = false;
		bool isolate_prefix = false;
		bool skip_ple = false;
		uint32_t compact_topk = 0u;
		uint32_t ring_dir = 0u;
		std::vector<int32_t> prompt_ids;
		std::vector<int32_t> key_ids; /* collision-free multimodal / LoRA KV/prefix keys */
		std::shared_ptr<const PreparedVision> vision;
		std::vector<ActiveLoraBinding> resolved_loras;
		std::vector<PdTransferPacket> packets;
		std::vector<std::pair<size_t, size_t>> layer_pkt_range;
		std::vector<PdChunkPlan> chunk_plans;
		size_t drained_packets = 0u;
		size_t total_state_bytes = 0u;
		uint64_t xfer_hops = 0u;
		std::vector<TimeInterval> prod_intervals;
		std::vector<TimeInterval> cons_intervals;
		std::vector<float> logits;
		std::vector<CompactLogitRow> compact_rows;
		bool used_compact = false;
		const scope::ScopePlan *scope_plan = nullptr;
		bool want_scope_cap = false;
		scope::ScopeStepCapture primary_scope_cap;
		scope::ScopeStepCapture secondary_scope_cap;
		std::atomic<bool> cancel{false};
		std::atomic<bool> worker_done{false};
		int worker_rc = 0;

		void reset_for_launch()
		{
			active = false;
			slot_id = 0u;
			k_layers = 0u;
			start_pos = 0u;
			target_end = 0u;
			chunk = 0u;
			is_last_segment = false;
			is_accel = false;
			single_chunk_pipe = false;
			isolate_prefix = false;
			skip_ple = false;
			compact_topk = 0u;
			ring_dir = 0u;
			prompt_ids.clear();
			key_ids.clear();
			vision.reset();
			resolved_loras.clear();
			packets.clear();
			layer_pkt_range.clear();
			chunk_plans.clear();
			drained_packets = 0u;
			total_state_bytes = 0u;
			xfer_hops = 0u;
			prod_intervals.clear();
			cons_intervals.clear();
			logits.clear();
			compact_rows.clear();
			used_compact = false;
			scope_plan = nullptr;
			want_scope_cap = false;
			primary_scope_cap = scope::ScopeStepCapture{};
			secondary_scope_cap = scope::ScopeStepCapture{};
			cancel.store(false, std::memory_order_relaxed);
			worker_done.store(false, std::memory_order_relaxed);
			worker_rc = 0;
		}
	};
	std::mutex pd_mu_;
	std::condition_variable pd_cv_req_;
	std::condition_variable pd_cv_done_;
	bool pd_started_ = false;
	bool pd_stop_ = false;
	uint64_t pd_req_gen_ = 0u;
	uint64_t pd_done_gen_ = 0u;
	std::thread pd_thread_;
	PdInflightJob pd_job_;

	/* Persistent LayerSplit primary decode worker (overlaps primary_ with secondary_ over eng_.ring_). */
	struct LsPrimaryJob {
		std::vector<BatchItem> items;
		std::vector<int32_t> toks;
		uint32_t seq_tag = 0u;
		bool snapshot_recurrent_first = false;
		bool snapshot_taken = false;
		std::atomic<bool> cancel{false};
		int rc = 0;
		double handoff_us = 0.0;
		uint64_t handoff_count = 0u;
	};
	std::mutex ls_mu_;
	std::condition_variable ls_cv_req_;
	std::condition_variable ls_cv_done_;
	bool ls_started_ = false;
	bool ls_stop_ = false;
	uint64_t ls_req_gen_ = 0u;
	uint64_t ls_done_gen_ = 0u;
	std::thread ls_thread_;
	LsPrimaryJob ls_job_;
	LayerSplitPipeStats ls_pipe_stats_{};
	std::vector<float> ls_mb_logits_a_;
	std::vector<float> ls_mb_logits_b_;
	std::vector<CompactLogitRow> ls_mb_compact_a_;
	std::vector<CompactLogitRow> ls_mb_compact_b_;

	/* Depth-1 solo speculative lookahead state for ExecMode::LayerSplit (B == 1). */
	struct SoloSpecPipeState {
		bool buffered = false; /* unread primary output sitting in eng_.ring_ */
		uint32_t slot_id = 0u;
		uint32_t draft_pos = 0u;
		int32_t draft_tok = -1;
		uint32_t prev_kv_blocks = 0u;
		bool has_rec_snap = false;
		double pri_handoff_us = 0.0;
		uint64_t lora_sig = 0u;
		uint64_t last_task_id = 0u;
		uint32_t miss_streak = 0u;
		uint32_t cooldown_steps = 0u;
	};
	SoloSpecPipeState solo_spec_{};

	ExecState(DualGpuEngine &engine, uint32_t max_slots);
	~ExecState();

	ExecState(const ExecState &) = delete;
	ExecState &operator=(const ExecState &) = delete;

	int                submit(BatchSubmitItem item);
	bool               step_once(std::string *err = nullptr, bool has_external_waiters = false);
	void               cancel_all();
	BatchRuntimeStatus status() const;
	uint64_t           preemptions_total() const { return kv_preemptions_total_.load(std::memory_order_relaxed); }
	bool               has_work() const;
	bool is_pd_active() const
	{
		return pd_job_.active;
	}

	void ensure_expert_worker();
	void stop_expert_worker();
	void ensure_pd_worker();
	void stop_pd_worker();
	void pd_worker_run_job();
	void ensure_ls_worker();
	void stop_ls_worker();
	void ls_worker_run_job();
	void dispatch_ls_primary(const BatchItem *items, const int32_t *toks, uint32_t n_tokens,
	                         uint32_t seq_tag, bool snapshot_recurrent_first);
	int wait_ls_worker();
	void publish_ls_pipe_stats();
	bool can_layer_split_microbatch(uint32_t B, bool any_dec_scope) const;
	int run_layer_split_decode_microbatch(const std::vector<uint32_t> &dec_slots,
	                                      const BatchItem *items, const int32_t *toks,
	                                      uint32_t B, uint32_t dec_compact_topk,
	                                      bool &dec_used_compact, std::string *err);
	bool layer_split_solo_spec_arch_ok(uint32_t slot_id, bool &primary_has_rec_or_ple) const;
	int settle_solo_spec_rollback(uint32_t slot_id, uint32_t keep_blocks, bool has_rec_snap,
	                              bool drain_ring, bool reset_ring, std::string *err);
	int discard_solo_spec_pipe(std::string *err = nullptr);
	int discard_solo_spec_pipe_or_abort_owner(const uint32_t *caller_slots,
	                                          size_t n_caller_slots, std::string *err);
	int run_layer_split_decode_solo(uint32_t sid, const BatchItem &item, int32_t tok,
	                                uint32_t dec_compact_topk, bool &dec_used_compact,
	                                bool &launched_lookahead, std::string *err);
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
	int reserve_slot0_or_grow(ComputeBackend *util_be, bool dual_kv, uint32_t end_pos);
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
		return eng_.opts_.mode == ExecMode::PrefillDecode ||
		       eng_.opts_.mode == ExecMode::PrefillAccel;
	}
	ComputeBackend *decode_state_backend() const
	{
		return is_disagg_mode() ? eng_.secondary_.get() : eng_.primary_.get();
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
	void arm_dflash2_taps(SlotCtx &slot);
	void arm_eagle3_taps(SlotCtx &slot);
	void transition_slot0_from_spec(SlotCtx &slot);

	int run_mtp_prefill_chunk(SlotCtx &slot, uint32_t p, uint32_t n);
	void arm_solo_spec_slot0(SlotCtx &slot);
	int run_layer_split_solo_prefill(SlotCtx &slot, uint32_t p, uint32_t target_end,
					 bool compute_logits, bool &cancelled_out, std::string *err,
					 const scope::ScopePlan *scope_plan = nullptr,
					 scope::ScopeStepCapture *scope_cap = nullptr);
	int run_spec_ext_solo_prefill(SlotCtx &slot, uint32_t p, uint32_t target_end,
				      bool compute_logits, bool &cancelled_out, std::string *err);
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

	int run_expert_split_layers(const BatchItem *items, uint32_t slot_id,
				    uint32_t pos, uint32_t n_tokens,
				    const std::vector<uint32_t> &stat_slots, std::string *err);
	int run_layer_split_handoff_between(ComputeBackend *src, ComputeBackend *dst,
					    uint32_t n_tokens, size_t payload_bytes,
					    uint32_t seq_tag, double &handoff_us,
					    uint64_t &handoff_count, std::string *err);
	int run_layer_split_handoff(uint32_t n_tokens, uint32_t seq_tag,
				    double &handoff_us, uint64_t &handoff_count, std::string *err);
	int run_inkling2_layer_split_step(const BatchItem *items, uint32_t slot_id,
					  uint32_t pos, uint32_t n_tokens,
					  const int32_t *token_ids, bool compute_logits,
					  bool last_token_only, uint32_t seq_tag,
					  const std::vector<uint32_t> &stat_slots,
					  std::string *err, float *hidden_out = nullptr,
					  uint32_t compact_topk = 0u,
					  bool *out_used_compact = nullptr);

	int call_lm_head(ComputeBackend *be,
			 uint32_t n_tokens,
			 bool last_token_only,
			 uint32_t compact_topk,
			 std::vector<float> &full_logits_vec,
			 size_t need_full_floats,
			 std::vector<CompactLogitRow> &compact_out,
			 bool &out_used_compact)
	{
		out_used_compact = false;
		if (!be)
			return -EINVAL;
		if (compact_topk > 0u && compact_topk <= kCompactLogitMaxK) {
			const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
			compact_out.resize(out_tokens);
			const int rc = be->final_norm_and_lm_head_topk(
				n_tokens, last_token_only, compact_topk, compact_out.data());
			if (rc == 0) {
				out_used_compact = true;
				return 0;
			}
			if (rc != -ENOTSUP)
				return rc;
		}
		if (full_logits_vec.size() < need_full_floats)
			full_logits_vec.resize(need_full_floats);
		return be->final_norm_and_lm_head(n_tokens, last_token_only, full_logits_vec.data());
	}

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

	int apply_backend_loras(ComputeBackend *be, const std::vector<ActiveLoraBinding> &bindings)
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
		int rc = be->bind_thread();
		if (rc == 0)
			rc = be->set_active_loras(bindings.empty() ? nullptr : bindings.data(),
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

struct DualGpuEngine::ExecState::SlotCtx {
	uint32_t        id      = 0u;
	uint64_t        id_task = 0u;
	SlotState       state   = SlotState::Empty;
	BatchSubmitItem item;
	EngineOptions   eff_opts;
	std::mt19937_64 rng;
	StopSequenceFilter stop_filter;
	RunStats        stats;
	SlotSampling    samp;

	std::vector<int32_t> processed;
	uint32_t prompt_pos        = 0u;
	uint32_t pos               = 0u;
	uint32_t ckpt_target       = 0u;
	int32_t  cur_tok           = -1;
	bool     checkpoint_saved  = false;

	SteadyClock::time_point prefill_t0{};
	SteadyClock::time_point decode_t0{};
	bool prefill_timing = false;
	bool decode_timing  = false;

	/* Option 2 Hybrid Speculative state (slot 0 only) */
	bool   speculative_eligible = false;
	bool   target_zero_replay   = false;
	bool   draft_zero_replay    = false;
	bool   mtp_has_prev_h       = false;
	size_t cur_mtp_h_offset     = 0u;
	bool   dflash2_taps         = false; /* DFlash2 tap capture is armed on the target backend for this slot */
	bool eagle3_taps =
		false; /* EAGLE-3 tap capture is armed on the target backend for this slot */
	PromptCopyMatcher       copy_matcher;  /* hybrid/ngram prompt-copy history: processed tokens + [cur_tok] */
	AdaptiveDraftController adaptive_ctrl; /* empirical hold_costs adaptive depth controller */
	PredictionCursor        pred_cursor;   /* OpenAI Predicted Outputs verification cursor */
	std::shared_ptr<const PrefixCacheEntry>
		pd_prefix_entry; /* matched RAM/SSD snapshot for disagg primary restore */

	void clear()
	{
		id_task              = 0u;
		state                = SlotState::Empty;
		item                 = BatchSubmitItem{};
		stop_filter          = StopSequenceFilter{};
		stats                = RunStats{};
		samp                 = SlotSampling{};
		processed.clear();
		prompt_pos           = 0u;
		pos                  = 0u;
		ckpt_target          = 0u;
		cur_tok              = -1;
		checkpoint_saved     = false;
		prefill_timing       = false;
		decode_timing        = false;
		speculative_eligible = false;
		target_zero_replay   = false;
		draft_zero_replay    = false;
		mtp_has_prev_h       = false;
		cur_mtp_h_offset     = 0u;
		dflash2_taps         = false;
		eagle3_taps = false;
		copy_matcher.reset();
		adaptive_ctrl.reset(0u);
		pred_cursor.reset();
		pd_prefix_entry.reset();
	}
};

struct DualGpuEngine::ExecState::PreemptedSlot {
	uint64_t             id_task = 0u;
	BatchSubmitItem      item;
	EngineOptions        eff_opts;
	std::mt19937_64      rng;
	StopSequenceFilter   stop_filter;
	RunStats             stats;
	SlotSampling         samp;
	std::vector<int32_t> processed;
	uint32_t             prompt_pos       = 0u;
	uint32_t             pos              = 0u;
	uint32_t             ckpt_target      = 0u;
	int32_t              cur_tok          = -1;
	SlotState            resume_state     = SlotState::Decoding;
	bool                 checkpoint_saved = false;
	SteadyClock::time_point prefill_t0{};
	SteadyClock::time_point decode_t0{};
	bool prefill_timing = false;
	bool decode_timing = false;
	PromptCopyMatcher copy_matcher;
	AdaptiveDraftController adaptive_ctrl;
	PredictionCursor pred_cursor;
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
	ls_pipe_stats_.enabled =
		(eng_.opts_.mode == ExecMode::LayerSplit && eng_.opts_.layer_split_pipeline &&
	         !eng_.cfg_.is_inkling2() && eng_.ring_ != nullptr && eng_.shared_ != nullptr);
	publish_ls_pipe_stats();
}

DualGpuEngine::ExecState::~ExecState()
{
	cancel_all();
	pd_job_.cancel.store(true, std::memory_order_release);
	stop_pd_worker();
	pd_job_.active = false;
	if (discard_solo_spec_pipe() != 0) {
		eng_.sync_backends();
		if (eng_.ring_)
			(void)macrdna_metal_ring_reset(eng_.ring_);
		if (eng_.primary_ && eng_.primary_->bind_thread() == 0)
			eng_.primary_->reset_state();
		if (eng_.secondary_ && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_state();
	}
	ls_job_.cancel.store(true, std::memory_order_release);
	stop_ls_worker();
	sweep_cancelled();
	stop_expert_worker();
}

void DualGpuEngine::ExecState::ensure_expert_worker()
{
	if (ew_started_ || eng_.opts_.mode != ExecMode::ExpertSplit || !eng_.secondary_)
		return;
	ew_stop_ = false;
	ew_req_gen_ = 0u;
	ew_done_gen_ = 0u;
	ew_thread_ = std::thread([this]() {
		int brc = eng_.secondary_->bind_thread();
		uint64_t seen = 0u;
		for (;;) {
			uint32_t l = 0u;
			uint32_t n = 0u;
			{
				std::unique_lock<std::mutex> lk(ew_mu_);
				ew_cv_req_.wait(lk, [&]() { return ew_stop_ || ew_req_gen_ != seen; });
				if (ew_stop_)
					return;
				seen = ew_req_gen_;
				l    = ew_layer_;
				n    = ew_n_tokens_;
			}
			int jrc = brc;
			if (jrc == 0) {
				jrc = eng_.secondary_->run_moe_experts_from_shared(
					l, n, eng_.shared_,
					eng_.expert_in_offset_, eng_.expert_route_offset_, eng_.expert_out_offset_,
					eng_.opts_.wire_f32);
			}
			if (jrc == 0)
				jrc = eng_.secondary_->sync();
			{
				std::lock_guard<std::mutex> lk(ew_mu_);
				ew_rc_       = jrc;
				ew_done_gen_ = seen;
			}
			ew_cv_done_.notify_one();
		}
	});
	ew_started_ = true;
}

void DualGpuEngine::ExecState::stop_expert_worker()
{
	if (!ew_started_)
		return;
	{
		std::lock_guard<std::mutex> lk(ew_mu_);
		ew_stop_ = true;
	}
	ew_cv_req_.notify_all();
	if (ew_thread_.joinable())
		ew_thread_.join();
	ew_started_ = false;
}

void DualGpuEngine::ExecState::ensure_pd_worker()
{
	if (pd_started_ || !is_disagg_mode() || !eng_.primary_)
		return;
	pd_stop_ = false;
	pd_req_gen_ = 0u;
	pd_done_gen_ = 0u;
	pd_thread_ = std::thread([this]() {
		uint64_t seen = 0u;
		for (;;) {
			{
				std::unique_lock<std::mutex> lk(pd_mu_);
				pd_cv_req_.wait(lk,
				                [&]() { return pd_stop_ || pd_req_gen_ != seen; });
				if (pd_stop_)
					return;
				seen = pd_req_gen_;
			}
			pd_worker_run_job();
			{
				std::lock_guard<std::mutex> lk(pd_mu_);
				pd_done_gen_ = seen;
			}
			pd_job_.worker_done.store(true, std::memory_order_release);
			pd_cv_done_.notify_all();
		}
	});
	pd_started_ = true;
}

void DualGpuEngine::ExecState::stop_pd_worker()
{
	if (!pd_started_)
		return;
	pd_job_.cancel.store(true, std::memory_order_release);
	{
		std::lock_guard<std::mutex> lk(pd_mu_);
		pd_stop_ = true;
	}
	pd_cv_req_.notify_all();
	if (pd_thread_.joinable())
		pd_thread_.join();
	pd_started_ = false;
}

void DualGpuEngine::ExecState::publish_ls_pipe_stats()
{
	std::lock_guard<std::mutex> lk(eng_.kv_stats_mu_);
	eng_.cached_ls_pipe_stats_ = ls_pipe_stats_;
}

void DualGpuEngine::ExecState::ensure_ls_worker()
{
	if (ls_started_ || eng_.opts_.mode != ExecMode::LayerSplit || !eng_.primary_)
		return;
	ls_stop_ = false;
	ls_req_gen_ = 0u;
	ls_done_gen_ = 0u;
	ls_thread_ = std::thread([this]() {
		uint64_t seen = 0u;
		for (;;) {
			{
				std::unique_lock<std::mutex> lk(ls_mu_);
				ls_cv_req_.wait(lk,
				                [&]() { return ls_stop_ || ls_req_gen_ != seen; });
				if (ls_stop_)
					return;
				seen = ls_req_gen_;
			}
			ls_worker_run_job();
			{
				std::lock_guard<std::mutex> lk(ls_mu_);
				ls_done_gen_ = seen;
			}
			ls_cv_done_.notify_all();
		}
	});
	ls_started_ = true;
}

void DualGpuEngine::ExecState::stop_ls_worker()
{
	if (!ls_started_)
		return;
	ls_job_.cancel.store(true, std::memory_order_release);
	{
		std::lock_guard<std::mutex> lk(ls_mu_);
		ls_stop_ = true;
	}
	ls_cv_req_.notify_all();
	if (ls_thread_.joinable())
		ls_thread_.join();
	ls_started_ = false;
}

void DualGpuEngine::ExecState::ls_worker_run_job()
{
	const uint32_t n = static_cast<uint32_t>(ls_job_.items.size());
	const size_t elem_bytes = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t payload = static_cast<size_t>(n) * eng_.cfg_.residual_dim() * elem_bytes;
	const uint32_t dir = (eng_.primary_->kind() == BackendKind::Metal)
	                             ? MACRDNA_METAL_DIR_METAL_TO_R9700
	                             : MACRDNA_METAL_DIR_R9700_TO_METAL;

	ls_job_.rc = 0;
	ls_job_.snapshot_taken = false;
	ls_job_.handoff_us = 0.0;
	ls_job_.handoff_count = 0u;

	int rc = eng_.primary_->bind_thread();
	if (rc == 0 && ls_job_.snapshot_recurrent_first) {
		rc = eng_.primary_->snapshot_recurrent_state();
		if (rc == 0)
			ls_job_.snapshot_taken = true;
	}
	if (rc == 0 && eng_.cfg_.needs_ple_tokens())
		rc = eng_.primary_->set_ple_tokens_batched(ls_job_.items.data(),
		                                           ls_job_.toks.data(), n);
	if (rc == 0)
		rc = eng_.primary_->embed_tokens(ls_job_.toks.data(), n);
	if (rc == 0)
		rc = eng_.primary_->run_layer_range_batched(0u, eng_.resolved_split_layer_,
		                                            ls_job_.items.data(), n);
	if (rc == 0)
		rc = eng_.primary_->sync();
	if (rc != 0) {
		ls_job_.rc = rc;
		return;
	}

	const auto th0 = SteadyClock::now();
	macrdna_metal_ring_slot wslot{};
	rc = ring_acquire_write_cancelable(eng_.ring_, ls_job_.cancel, &wslot);
	if (rc == 0 && payload > wslot.capacity)
		rc = -EINVAL;
	if (rc == 0)
		rc = eng_.primary_->write_hidden_to_shared(eng_.shared_, wslot.byte_offset, n,
		                                           eng_.opts_.wire_f32);
	if (rc == 0)
		rc = eng_.primary_->sync();
	if (rc == 0)
		rc = macrdna_metal_ring_publish(eng_.ring_, wslot.slot_index, payload, dir,
		                                ls_job_.seq_tag);
	const auto th1 = SteadyClock::now();

	ls_job_.rc = rc;
	if (rc == 0) {
		ls_job_.handoff_us = elapsed_us(th0, th1);
		ls_job_.handoff_count = 1u;
	}
}

void DualGpuEngine::ExecState::dispatch_ls_primary(const BatchItem *items, const int32_t *toks,
                                                   uint32_t n_tokens, uint32_t seq_tag,
                                                   bool snapshot_recurrent_first)
{
	ensure_ls_worker();
	ls_job_.items.assign(items, items + n_tokens);
	ls_job_.toks.assign(toks, toks + n_tokens);
	ls_job_.seq_tag = seq_tag;
	ls_job_.snapshot_recurrent_first = snapshot_recurrent_first;
	ls_job_.snapshot_taken = false;
	ls_job_.cancel.store(false, std::memory_order_relaxed);
	ls_job_.rc = 0;
	ls_job_.handoff_us = 0.0;
	ls_job_.handoff_count = 0u;
	{
		std::lock_guard<std::mutex> lk(ls_mu_);
		ls_req_gen_++;
	}
	ls_cv_req_.notify_one();
}

int DualGpuEngine::ExecState::wait_ls_worker()
{
	if (!ls_started_)
		return 0;
	std::unique_lock<std::mutex> lk(ls_mu_);
	ls_cv_done_.wait(lk, [&]() { return ls_done_gen_ == ls_req_gen_; });
	return ls_job_.rc;
}

bool DualGpuEngine::ExecState::can_layer_split_microbatch(uint32_t B, bool any_dec_scope) const
{
	return eng_.opts_.mode == ExecMode::LayerSplit && eng_.opts_.layer_split_pipeline &&
	       B >= 2u && !eng_.cfg_.is_inkling2() && !any_dec_scope && !eng_.opts_.dump_logits &&
	       eng_.ring_ != nullptr && eng_.shared_ != nullptr;
}

bool DualGpuEngine::ExecState::layer_split_solo_spec_arch_ok(uint32_t slot_id,
                                                             bool &primary_has_rec_or_ple) const
{
	primary_has_rec_or_ple = false;
	if (eng_.opts_.mode != ExecMode::LayerSplit || !eng_.opts_.layer_split_pipeline ||
	    eng_.cfg_.is_inkling2() || eng_.cfg_.has_kv_sharing() || !eng_.ring_ || !eng_.shared_)
		return false;

	const uint32_t split = std::min(eng_.resolved_split_layer_, eng_.cfg_.n_layers);
	for (uint32_t l = 0u; l < split; ++l) {
		if (eng_.cfg_.is_swa_layer(l))
			return false;
		const LayerKind k = eng_.cfg_.layer_kind(l);
		if (k == LayerKind::DsaMla)
			return false;
		if (layer_kind_is_recurrent(k))
			primary_has_rec_or_ple = true;
	}
	if (eng_.cfg_.has_ple())
		primary_has_rec_or_ple = true;
	if (primary_has_rec_or_ple && slot_id != 0u)
		return false;
	return true;
}

int DualGpuEngine::ExecState::settle_solo_spec_rollback(uint32_t slot_id, uint32_t keep_blocks,
                                                        bool has_rec_snap, bool drain_ring,
                                                        bool reset_ring, std::string *err)
{
	if (eng_.ring_) {
		if (drain_ring) {
			macrdna_metal_ring_slot rslot{};
			if (macrdna_metal_ring_acquire_read(eng_.ring_, 0ULL, &rslot) == 0)
				(void)macrdna_metal_ring_release_read(eng_.ring_, rslot.slot_index);
			else
				(void)macrdna_metal_ring_reset(eng_.ring_);
		} else if (reset_ring) {
			(void)macrdna_metal_ring_reset(eng_.ring_);
		}
	}
	int rb_rc = 0;
	if (eng_.primary_) {
		const int brc = eng_.primary_->bind_thread();
		if (brc != 0) {
			rb_rc = brc;
		} else {
			if (reset_ring)
				(void)eng_.primary_->sync();
			eng_.primary_->truncate_slot_kv_blocks(slot_id, keep_blocks);
			if (has_rec_snap)
				rb_rc = eng_.primary_->rollback_recurrent_state();
		}
	}
	ls_pipe_stats_.solo_rollbacks++;
	if (rb_rc != 0) {
		set_err(err, "layer-split solo lookahead recurrent rollback failed (" +
		                     std::to_string(rb_rc) + ")");
	}
	return rb_rc;
}

int DualGpuEngine::ExecState::discard_solo_spec_pipe(std::string *err)
{
	if (!solo_spec_.buffered)
		return 0;
	(void)wait_ls_worker();
	const uint32_t sid = solo_spec_.slot_id;
	const uint32_t keep_blks = solo_spec_.prev_kv_blocks;
	const bool has_snap = solo_spec_.has_rec_snap;
	solo_spec_.buffered = false;
	solo_spec_.has_rec_snap = false;
	solo_spec_.draft_tok = -1;
	const int rb_rc = settle_solo_spec_rollback(sid, keep_blks, has_snap,
	                                            /*drain_ring=*/true, /*reset_ring=*/false, err);
	publish_ls_pipe_stats();
	return rb_rc;
}

int DualGpuEngine::ExecState::discard_solo_spec_pipe_or_abort_owner(const uint32_t *caller_slots,
                                                                    size_t n_caller_slots,
                                                                    std::string *err)
{
	if (!solo_spec_.buffered)
		return 0;
	const uint32_t spec_sid = solo_spec_.slot_id;
	const int rb_rc = discard_solo_spec_pipe(err);
	if (rb_rc != 0 && spec_sid < max_slots_) {
		bool caller_owns = false;
		for (size_t i = 0u; i < n_caller_slots; ++i) {
			if (caller_slots[i] == spec_sid) {
				caller_owns = true;
				break;
			}
		}
		if (!caller_owns && slots_[spec_sid]->state != SlotState::Empty) {
			finish_slot(
				spec_sid, rb_rc,
				(err && !err->empty())
					? *err
					: "layer-split solo lookahead recurrent rollback failed");
		}
	}
	return rb_rc;
}

int DualGpuEngine::ExecState::run_layer_split_decode_solo(uint32_t sid, const BatchItem &item,
                                                          int32_t tok, uint32_t dec_compact_topk,
                                                          bool &dec_used_compact,
                                                          bool &launched_lookahead,
                                                          std::string *err)
{
	launched_lookahead = false;
	auto &slot = *slots_[sid];
	if (solo_spec_.last_task_id != slot.id_task) {
		solo_spec_.miss_streak = 0u;
		solo_spec_.cooldown_steps = 0u;
		solo_spec_.last_task_id = slot.id_task;
	}
	const uint32_t V = eng_.cfg_.vocab_size;
	double h_us_pri = 0.0;
	uint64_t h_cnt_pri = 0u;

	/* Stage 1: either consume the buffered lookahead in eng_.ring_, or run primary_ for step t. */
	const bool hit_buffered = solo_spec_.buffered && solo_spec_.slot_id == sid &&
	                          solo_spec_.draft_pos == item.pos && solo_spec_.draft_tok == tok &&
	                          solo_spec_.lora_sig == slot.item.lora_sig;
	if (hit_buffered) {
		solo_spec_.buffered = false;
		solo_spec_.has_rec_snap = false;
		h_us_pri = solo_spec_.pri_handoff_us;
		h_cnt_pri = 1u;
	} else {
		if (solo_spec_.buffered) {
			const int rb_rc = discard_solo_spec_pipe_or_abort_owner(&sid, 1u, err);
			if (rb_rc != 0)
				return rb_rc;
		}
		dispatch_ls_primary(&item, &tok, 1u, item.pos, /*snapshot_recurrent_first=*/false);
		const int prc = wait_ls_worker();
		if (prc != 0) {
			eng_.sync_backends();
			(void)macrdna_metal_ring_reset(eng_.ring_);
			set_err(err,
			        "layer-split solo primary failed (" + std::to_string(prc) + ")");
			return prc;
		}
		h_us_pri = ls_job_.handoff_us;
		h_cnt_pri = ls_job_.handoff_count;
	}

	/* Stage 2: propose a zero-extra-VRAM draft for pos + 1 and launch primary_(t+1) concurrently. */
	bool launched = false;
	bool primary_has_rec_ple = false;
	int32_t draft_tok = -1;
	const uint32_t next_pos = item.pos + 1u;
	const uint32_t eff_ctx = eng_.effective_kv_seq_limit();
	const uint32_t remaining =
		(slot.item.req.max_tokens > slot.stats.generated_tokens)
			? (slot.item.req.max_tokens - slot.stats.generated_tokens)
			: 0u;
	const bool can_spec = layer_split_solo_spec_arch_ok(sid, primary_has_rec_ple) &&
	                      remaining > 1u && next_pos < eff_ctx;
	if (can_spec) {
		if (solo_spec_.cooldown_steps > 0u) {
			solo_spec_.cooldown_steps--;
		} else {
			bool have_draft = false;
			if (slot.pred_cursor.active()) {
				const size_t n_pr = slot.pred_cursor.propose(1u, hybrid_drafts_);
				if (n_pr >= 1u) {
					draft_tok = hybrid_drafts_[0];
					have_draft = true;
				}
			}
			if (!have_draft) {
				int32_t ng = -1;
				if (slot.copy_matcher.propose_continuation(
					    eng_.opts_.ngram_min_match, &ng, 1u) >= 1u) {
					draft_tok = ng;
					have_draft = true;
				}
			}
			if (have_draft && draft_tok >= 0 && static_cast<uint32_t>(draft_tok) < V) {
				const BatchItem next_item{sid, next_pos};
				if (eng_.primary_->bind_thread() == 0 &&
				    eng_.primary_->reserve_batch_kv_blocks(&next_item, 1u) == 0) {
					dispatch_ls_primary(&next_item, &draft_tok, 1u, next_pos,
					                    primary_has_rec_ple);
					launched = true;
					ls_pipe_stats_.solo_attempts++;
				}
			}
		}
	}

	/* Stage 3: concurrently consume step t's hidden state from eng_.ring_ and run secondary_. */
	const auto tr0 = SteadyClock::now();
	macrdna_metal_ring_slot rslot{};
	int rc = ring_acquire_read_cancelable(eng_.ring_, ls_job_.cancel, &rslot);
	if (rc == 0)
		rc = eng_.secondary_->bind_thread();
	if (rc == 0)
		rc = eng_.secondary_->read_hidden_from_shared(eng_.shared_, rslot.byte_offset, 1u,
		                                              eng_.opts_.wire_f32);
	if (rc == 0)
		rc = eng_.secondary_->sync();
	if (rc == 0)
		rc = macrdna_metal_ring_release_read(eng_.ring_, rslot.slot_index);
	const auto tr1 = SteadyClock::now();

	if (rc == 0 && eng_.cfg_.needs_ple_tokens())
		rc = eng_.secondary_->set_ple_tokens_batched(&item, &tok, 1u);
	if (rc == 0)
		rc = eng_.secondary_->run_layer_range_batched(eng_.resolved_split_layer_,
		                                              eng_.cfg_.n_layers, &item, 1u);
	if (rc == 0)
		rc = call_lm_head(eng_.secondary_.get(), 1u, false, dec_compact_topk, batch_logits_,
		                  static_cast<size_t>(V), batch_compact_rows_, dec_used_compact);
	if (rc == 0)
		rc = eng_.secondary_->sync();
	if (rc != 0 && launched)
		ls_job_.cancel.store(true, std::memory_order_release);

	/* Stage 4: wait for overlapped primary_(t+1) before returning to post-LM-head primary_ calls. */
	int rb_rc = 0;
	if (launched) {
		const int spec_rc = wait_ls_worker();
		const uint32_t keep_blocks = KvBlockPool::blocks_for_tokens(next_pos);
		if (rc == 0 && spec_rc == 0) {
			solo_spec_.buffered = true;
			solo_spec_.slot_id = sid;
			solo_spec_.draft_pos = next_pos;
			solo_spec_.draft_tok = draft_tok;
			solo_spec_.prev_kv_blocks = keep_blocks;
			solo_spec_.has_rec_snap = ls_job_.snapshot_taken;
			solo_spec_.pri_handoff_us = ls_job_.handoff_us;
			solo_spec_.lora_sig = slot.item.lora_sig;
			launched_lookahead = true;
		} else {
			rb_rc = settle_solo_spec_rollback(sid, keep_blocks, ls_job_.snapshot_taken,
			                                  /*drain_ring=*/(spec_rc == 0),
			                                  /*reset_ring=*/(spec_rc != 0), err);
		}
		publish_ls_pipe_stats();
	}

	if (rc != 0) {
		eng_.sync_backends();
		(void)macrdna_metal_ring_reset(eng_.ring_);
		set_err(err, "layer-split solo secondary failed (" + std::to_string(rc) + ")");
		return rc;
	}
	if (rb_rc != 0) {
		eng_.sync_backends();
		(void)macrdna_metal_ring_reset(eng_.ring_);
		return rb_rc;
	}
	slot.stats.handoff_total_us += h_us_pri + elapsed_us(tr0, tr1);
	slot.stats.handoff_count += h_cnt_pri;
	return 0;
}

int DualGpuEngine::ExecState::run_layer_split_decode_microbatch(
	const std::vector<uint32_t> &dec_slots, const BatchItem *items, const int32_t *toks,
	uint32_t B, uint32_t dec_compact_topk, bool &dec_used_compact, std::string *err)
{
	if (const int rb_rc =
	            discard_solo_spec_pipe_or_abort_owner(dec_slots.data(), dec_slots.size(), err);
	    rb_rc != 0)
		return rb_rc;
	const uint32_t V = eng_.cfg_.vocab_size;
	const uint32_t B_a = (B + 1u) / 2u;
	const uint32_t B_b = B - B_a;

	/* Stage 1: run primary_(A) on ls_worker_ and publish hidden(A) into eng_.ring_. */
	dispatch_ls_primary(items, toks, B_a, items[0].pos, /*snapshot_recurrent_first=*/false);
	int rc = wait_ls_worker();
	if (rc != 0) {
		eng_.sync_backends();
		(void)macrdna_metal_ring_reset(eng_.ring_);
		set_err(err,
		        "layer-split microbatch primary(A) failed (" + std::to_string(rc) + ")");
		return rc;
	}
	const double h_us_a = ls_job_.handoff_us;
	const uint64_t h_cnt_a = ls_job_.handoff_count;

	/* Stage 2: launch primary_(B) concurrently while engine thread runs secondary_(A) + LM head. */
	dispatch_ls_primary(items + B_a, toks + B_a, B_b, items[B_a].pos,
	                    /*snapshot_recurrent_first=*/false);

	auto run_secondary_micro = [&](const BatchItem *sub_items, const int32_t *sub_toks,
	                               uint32_t sub_n, uint32_t topk,
	                               std::vector<float> &logits_dst,
	                               std::vector<CompactLogitRow> &compact_dst,
	                               bool &used_compact, double &read_us) -> int {
		const auto tr0 = SteadyClock::now();
		macrdna_metal_ring_slot rslot{};
		int s_rc = ring_acquire_read_cancelable(eng_.ring_, ls_job_.cancel, &rslot);
		if (s_rc == 0)
			s_rc = eng_.secondary_->bind_thread();
		if (s_rc == 0)
			s_rc = eng_.secondary_->read_hidden_from_shared(
				eng_.shared_, rslot.byte_offset, sub_n, eng_.opts_.wire_f32);
		if (s_rc == 0)
			s_rc = eng_.secondary_->sync();
		if (s_rc == 0)
			s_rc = macrdna_metal_ring_release_read(eng_.ring_, rslot.slot_index);
		const auto tr1 = SteadyClock::now();
		read_us = elapsed_us(tr0, tr1);

		if (s_rc == 0 && eng_.cfg_.needs_ple_tokens())
			s_rc = eng_.secondary_->set_ple_tokens_batched(sub_items, sub_toks, sub_n);
		if (s_rc == 0)
			s_rc = eng_.secondary_->run_layer_range_batched(
				eng_.resolved_split_layer_, eng_.cfg_.n_layers, sub_items, sub_n);
		if (s_rc == 0)
			s_rc = call_lm_head(eng_.secondary_.get(), sub_n, false, topk, logits_dst,
			                    static_cast<size_t>(sub_n) * V, compact_dst,
			                    used_compact);
		if (s_rc == 0)
			s_rc = eng_.secondary_->sync();
		return s_rc;
	};

	bool used_a = false;
	double read_ua = 0.0;
	const int rc_a = run_secondary_micro(items, toks, B_a, dec_compact_topk, ls_mb_logits_a_,
	                                     ls_mb_compact_a_, used_a, read_ua);
	if (rc_a != 0)
		ls_job_.cancel.store(true, std::memory_order_release);

	/* Wait for overlapped primary_(B) to publish hidden(B). */
	const int rc_b_pri = wait_ls_worker();
	if (rc_a != 0 || rc_b_pri != 0) {
		eng_.sync_backends();
		(void)macrdna_metal_ring_reset(eng_.ring_);
		const int fail_rc = (rc_a != 0) ? rc_a : rc_b_pri;
		set_err(err,
		        "layer-split microbatch overlap failed (" + std::to_string(fail_rc) + ")");
		return fail_rc;
	}
	const double h_us_b = ls_job_.handoff_us;
	const uint64_t h_cnt_b = ls_job_.handoff_count;

	/* Stage 3: engine thread finishes secondary_(B) + LM head. */
	bool used_b = false;
	double read_ub = 0.0;
	const int rc_b =
		run_secondary_micro(items + B_a, toks + B_a, B_b, used_a ? dec_compact_topk : 0u,
	                            ls_mb_logits_b_, ls_mb_compact_b_, used_b, read_ub);
	if (rc_b != 0) {
		eng_.sync_backends();
		(void)macrdna_metal_ring_reset(eng_.ring_);
		set_err(err, "layer-split microbatch secondary(B) failed (" + std::to_string(rc_b) +
		                     ")");
		return rc_b;
	}

	if (used_a && used_b) {
		dec_used_compact = true;
		batch_compact_rows_.resize(B);
		for (uint32_t i = 0u; i < B_a; ++i)
			batch_compact_rows_[i] = ls_mb_compact_a_[i];
		for (uint32_t i = 0u; i < B_b; ++i)
			batch_compact_rows_[B_a + i] = ls_mb_compact_b_[i];
	} else if (used_a != used_b) {
		set_err(err, "layer-split microbatch compact logit mode mismatch");
		return -EIO;
	} else {
		dec_used_compact = false;
		const size_t need = static_cast<size_t>(B) * V;
		if (batch_logits_.size() < need)
			batch_logits_.resize(need);
		std::memcpy(batch_logits_.data(), ls_mb_logits_a_.data(),
		            static_cast<size_t>(B_a) * V * sizeof(float));
		std::memcpy(batch_logits_.data() + static_cast<size_t>(B_a) * V,
		            ls_mb_logits_b_.data(), static_cast<size_t>(B_b) * V * sizeof(float));
	}

	for (uint32_t i = 0u; i < B_a; ++i) {
		slots_[dec_slots[i]]->stats.handoff_total_us += h_us_a + read_ua;
		slots_[dec_slots[i]]->stats.handoff_count += h_cnt_a;
	}
	for (uint32_t i = 0u; i < B_b; ++i) {
		slots_[dec_slots[B_a + i]]->stats.handoff_total_us += h_us_b + read_ub;
		slots_[dec_slots[B_a + i]]->stats.handoff_count += h_cnt_b;
	}
	ls_pipe_stats_.microbatch_steps++;
	publish_ls_pipe_stats();
	return 0;
}

void DualGpuEngine::ExecState::pd_worker_run_job()
{
	auto &job = pd_job_;
	const uint32_t V = eng_.cfg_.vocab_size;
	int rc = eng_.primary_->bind_thread();
	if (rc == 0) {
		rc = eng_.primary_->set_active_loras(
			job.resolved_loras.empty() ? nullptr : job.resolved_loras.data(),
			job.resolved_loras.size());
	}
	if (rc != 0) {
		job.worker_rc = rc;
		return;
	}

	auto cancelled_now = [&]() -> bool {
		return job.cancel.load(std::memory_order_acquire) ||
		       cancel_all_flag_.load(std::memory_order_acquire);
	};

	auto publish_packet = [&](size_t pkt_idx) -> int {
		if (cancelled_now())
			return -ECANCELED;
		struct macrdna_metal_ring_slot rslot{};
		int arc = ring_acquire_write_cancelable(eng_.ring_, job.cancel, &rslot);
		if (arc != 0)
			return arc;
		const auto &pkt = job.packets[pkt_idx];
		const auto tx0 = SteadyClock::now();
		int erc = 0;
		if (pkt.kind == PdPacketKind::LayerState) {
			erc = eng_.primary_->export_layer_state_slot(0u, pkt.layer, pkt.pos_start,
			                                             pkt.n_tokens, eng_.shared_,
			                                             rslot.byte_offset);
		} else {
			erc = eng_.primary_->write_hidden_to_shared(
				eng_.shared_, rslot.byte_offset, pkt.n_tokens, eng_.opts_.wire_f32);
		}
		if (erc == 0)
			erc = eng_.primary_->sync();
		if (erc == 0)
			erc = macrdna_metal_ring_publish(eng_.ring_, rslot.slot_index, pkt.bytes,
			                                 job.ring_dir, pkt_idx);
		const auto tx1 = SteadyClock::now();
		job.prod_intervals.emplace_back(tx0, tx1);
		job.xfer_hops++;
		return erc;
	};

	const uint32_t suffix_len = job.target_end - job.start_pos;

	if (job.single_chunk_pipe) {
		/* True layer-overlapped streaming for single-chunk PrefillDecode (K == n_layers) */
		scope::ScopeStepCapture *cap_ptr = (job.want_scope_cap && job.is_last_segment)
		                                           ? &job.primary_scope_cap
		                                           : nullptr;
		ScopedBackendScope pd_scope(eng_.primary_.get(), job.scope_plan, cap_ptr);
		if (rc == 0 && eng_.cfg_.needs_ple_tokens() && !job.skip_ple)
			rc = eng_.primary_->set_ple_tokens_slot(
				0u, job.prompt_ids.data() + job.start_pos, job.start_pos,
				suffix_len);
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(job.prompt_ids.data() + job.start_pos,
			                                 suffix_len);
		if (rc == 0 && job.vision)
			rc = vision_stage_chunk(eng_.primary_.get(), *job.vision, job.start_pos,
			                        suffix_len, /*inject=*/true, 0u, 1u);

		for (uint32_t l = 0u; rc == 0 && l < job.k_layers; l++) {
			if (cancelled_now()) {
				rc = -ECANCELED;
				break;
			}
			/* Staged multimodal inputs are consumed by every run_layer_range_slot() call: restage per layer. */
			if (job.vision && l > 0u)
				rc = vision_stage_chunk(eng_.primary_.get(), *job.vision, job.start_pos,
				                        suffix_len, /*inject=*/false, l, l + 1u);
			if (rc == 0)
				rc = eng_.primary_->run_layer_range_slot(l, l + 1u, 0u, job.start_pos,
				                                         suffix_len);
			if (rc == 0)
				rc = eng_.primary_->sync();
			if (rc != 0)
				break;
			const auto [jb, je] = job.layer_pkt_range[l];
			for (size_t j = jb; rc == 0 && j < je; j++)
				rc = publish_packet(j);
		}
		if (rc == 0 && job.is_last_segment) {
			rc = call_lm_head(eng_.primary_.get(), suffix_len, true, job.compact_topk,
			                  job.logits, V, job.compact_rows, job.used_compact);
			if (rc == 0)
				rc = eng_.primary_->sync();
		}
	} else {
		/* Chunk-pipelined PrefillDecode (multi-chunk) or PrefillAccel (single/multi-chunk) */
		uint32_t last_n = 0u;
		for (const auto &cp : job.chunk_plans) {
			if (cancelled_now()) {
				rc = -ECANCELED;
				break;
			}
			scope::ScopeStepCapture *cap_ptr =
				(job.want_scope_cap && job.is_last_segment && cp.is_last)
					? &job.primary_scope_cap
					: nullptr;
			ScopedBackendScope pd_scope(eng_.primary_.get(), job.scope_plan, cap_ptr);
			if (eng_.cfg_.needs_ple_tokens() && !job.skip_ple)
				rc = eng_.primary_->set_ple_tokens_slot(
					0u, job.prompt_ids.data() + cp.pos_start, cp.pos_start,
					cp.n_tokens);
			if (rc == 0)
				rc = eng_.primary_->embed_tokens(
					job.prompt_ids.data() + cp.pos_start, cp.n_tokens);
			if (rc == 0 && job.vision)
				rc = vision_stage_chunk(eng_.primary_.get(), *job.vision, cp.pos_start,
				                        cp.n_tokens, /*inject=*/true, 0u, job.k_layers);
			if (rc == 0)
				rc = eng_.primary_->run_layer_range_slot(0u, job.k_layers, 0u,
				                                         cp.pos_start, cp.n_tokens);
			if (rc == 0)
				rc = eng_.primary_->sync();
			if (rc != 0)
				break;
			last_n = cp.n_tokens;
			for (size_t j = cp.pkt_begin; rc == 0 && j < cp.pkt_end; j++)
				rc = publish_packet(j);
			if (rc != 0)
				break;
		}
		if (rc == 0 && !job.is_accel && job.is_last_segment && last_n > 0u) {
			scope::ScopeStepCapture *cap_ptr =
				job.want_scope_cap ? &job.primary_scope_cap : nullptr;
			ScopedBackendScope pd_scope(eng_.primary_.get(), job.scope_plan, cap_ptr);
			rc = call_lm_head(eng_.primary_.get(), last_n, true, job.compact_topk,
			                  job.logits, V, job.compact_rows, job.used_compact);
			if (rc == 0)
				rc = eng_.primary_->sync();
		}
	}

	if (rc == 0 && !cancelled_now()) {
		if (!job.isolate_prefix && eng_.primary_->kv_pool_stats().total_blocks > 0u) {
			(void)eng_.primary_->commit_full_kv_blocks(
				0u,
				!job.key_ids.empty() ? job.key_ids.data() : job.prompt_ids.data(),
				job.start_pos, suffix_len);
		}
	} else {
		(void)eng_.primary_->sync();
	}
	eng_.primary_->reset_slot(0u);
	job.worker_rc = (rc == 0 && cancelled_now()) ? -ECANCELED : rc;
}

int DualGpuEngine::ExecState::launch_pd_remote_prefill(SlotCtx &slot, uint32_t k_layers,
                                                       bool is_accel, std::string *err)
{
	const auto &prompt_ids = slot.item.req.prompt_ids;
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t p = slot.prompt_pos;
	const PreparedVision *pd_pv = slot.item.vision.get();
	if (!slot.checkpoint_saved && slot.ckpt_target > p && pd_pv &&
	    !pd_pv->bidir_spans.empty()) {
		slot.ckpt_target = snap_prefix_to_bidir_boundary(pd_pv, slot.ckpt_target,
		                                                 /*block_align=*/false);
		if (slot.ckpt_target <= p)
			slot.ckpt_target = 0u;
	}
	const uint32_t target_end =
		(!slot.checkpoint_saved && slot.ckpt_target > p) ? slot.ckpt_target : prompt_len;
	const uint32_t suffix_len = target_end - p;
	const bool is_last_seg = (target_end == prompt_len);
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

	auto &job = pd_job_;
	job.reset_for_launch();
	job.slot_id = slot.id;
	job.k_layers = k_layers;
	job.start_pos = p;
	job.target_end = target_end;
	job.chunk = chunk;
	job.is_last_segment = is_last_seg;
	job.is_accel = is_accel;
	job.single_chunk_pipe = (!is_accel && suffix_len <= chunk);
	job.isolate_prefix =
		(slot.item.req.scope_plan && slot.item.req.scope_plan->isolates_prefix_cache());
	const bool want_intervene =
		(slot.item.req.scope_plan && slot.item.req.scope_plan->has_intervention());
	const bool want_capture = (is_last_seg && slot.item.on_scope_token &&
	                           slot.item.req.scope_plan && slot.item.req.scope_plan->active());
	job.scope_plan =
		(want_capture || want_intervene) ? slot.item.req.scope_plan.get() : nullptr;
	job.want_scope_cap = want_capture;
	job.skip_ple = (job.scope_plan && job.scope_plan->disable_lookup);
	job.compact_topk =
		is_last_seg ? compact_topk_needed(slot.item.req, slot.samp, slot.eff_opts,
	                                          eng_.opts_.head_screen, eng_.opts_.dump_logits)
			    : 0u;
	job.ring_dir = (eng_.primary_->kind() == BackendKind::Metal)
	                       ? MACRDNA_METAL_DIR_METAL_TO_R9700
	                       : MACRDNA_METAL_DIR_R9700_TO_METAL;
	job.prompt_ids = prompt_ids;
	if (slot.item.vision || slot.item.lora_sig != 0u ||
	    slot.item.prompt_cache_salt != 0u || !slot.item.req.prefix_key_ids.empty())
		job.key_ids = prefix_keys(slot.item.req);
	if (slot.item.vision)
		job.vision = slot.item.vision;
	job.resolved_loras = slot.item.resolved_loras;
	apply_slot_mrope_delta(slot);

	auto append_kv_layer_packets = [&](uint32_t l, uint32_t pos0, uint32_t ntoks) -> int {
		const size_t per_tok = eng_.primary_->layer_state_bytes(l, 1u);
		const uint32_t toks_per_slot =
			(per_tok > 0u) ? std::max<uint32_t>(
						 1u, static_cast<uint32_t>(slot_stride / per_tok))
				       : ntoks;
		uint32_t cur = pos0;
		const uint32_t end = pos0 + ntoks;
		while (cur < end) {
			const uint32_t sn = std::min(toks_per_slot, end - cur);
			const size_t b = eng_.primary_->layer_state_bytes(l, sn);
			if (b > slot_stride) {
				set_err(err, "disagg layer state exceeds ring slot_stride");
				return -EINVAL;
			}
			job.packets.push_back(
				PdTransferPacket{PdPacketKind::LayerState, l, cur, sn, b, false});
			job.total_state_bytes += b;
			cur += sn;
		}
		return 0;
	};

	if (job.single_chunk_pipe) {
		job.layer_pkt_range.resize(k_layers);
		for (uint32_t l = 0u; l < k_layers; l++) {
			const size_t begin = job.packets.size();
			if (layer_kind_is_recurrent(eng_.cfg_.layer_kind(l))) {
				const size_t b = eng_.primary_->layer_state_bytes(l, target_end);
				if (b > slot_stride) {
					set_err(err, "linear layer state exceeds ring slot_stride");
					return -EINVAL;
				}
				job.packets.push_back(PdTransferPacket{PdPacketKind::LayerState, l,
				                                       0u, target_end, b, false});
				job.total_state_bytes += b;
			} else {
				int arc = append_kv_layer_packets(l, p, suffix_len);
				if (arc != 0)
					return arc;
			}
			job.layer_pkt_range[l] = {begin, job.packets.size()};
		}
	} else {
		const size_t h_elem_bytes = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t h_tok_bytes =
			static_cast<size_t>(eng_.cfg_.residual_dim()) * h_elem_bytes;
		uint32_t cp = p;
		while (cp < target_end) {
			const uint32_t cn = align_chunk_for_bidir_spans(
				pd_pv, cp, std::min(chunk, target_end - cp), target_end, chunk);
			const bool is_last_c = (cp + cn == target_end);
			const size_t pkt_begin = job.packets.size();
			for (uint32_t l = 0u; l < k_layers; l++) {
				if (layer_kind_is_recurrent(eng_.cfg_.layer_kind(l))) {
					if (!is_last_c)
						continue;
					const size_t b =
						eng_.primary_->layer_state_bytes(l, target_end);
					if (b > slot_stride) {
						set_err(err, "linear layer state exceeds ring "
						             "slot_stride");
						return -EINVAL;
					}
					job.packets.push_back(
						PdTransferPacket{PdPacketKind::LayerState, l, 0u,
					                         target_end, b, false});
					job.total_state_bytes += b;
				} else {
					int arc = append_kv_layer_packets(l, cp, cn);
					if (arc != 0)
						return arc;
				}
			}
			if (is_accel) {
				const size_t hb = static_cast<size_t>(cn) * h_tok_bytes;
				if (hb > slot_stride) {
					set_err(err, "prefill-accel boundary hidden chunk exceeds "
					             "ring slot_stride");
					return -EINVAL;
				}
				job.packets.push_back(PdTransferPacket{PdPacketKind::BoundaryHidden,
				                                       k_layers, cp, cn, hb,
				                                       is_last_c});
				job.total_state_bytes += hb;
			}
			job.chunk_plans.push_back(
				PdChunkPlan{cp, cn, pkt_begin, job.packets.size(), is_last_c});
			cp += cn;
		}
	}

	job.prod_intervals.reserve(job.packets.size());
	job.cons_intervals.reserve(job.packets.size());
	if (eng_.ring_)
		(void)macrdna_metal_ring_reset(eng_.ring_);

	ensure_pd_worker();
	/* pd_worker_run_job calls primary_->set_active_loras() on pd_thread_; invalidate cached primary state. */
	primary_lora_valid_ = false;
	applied_primary_loras_.clear();
	job.active = true;
	slot.state = SlotState::RemotePrefilling;
	{
		std::lock_guard<std::mutex> lk(pd_mu_);
		pd_req_gen_++;
	}
	pd_cv_req_.notify_one();
	update_status_gauges();
	return 0;
}

int DualGpuEngine::ExecState::drain_pd_ring(bool has_decoding_slots, std::string *err)
{
	auto &job = pd_job_;
	if (!job.active)
		return 0;
	auto &slot = *slots_[job.slot_id];

	auto abort_and_cleanup = [&](int fail_rc, const std::string &fail_msg,
	                             bool cancelled) -> int {
		job.cancel.store(true, std::memory_order_release);
		while (!job.worker_done.load(std::memory_order_acquire)) {
			struct macrdna_metal_ring_slot rslot = {};
			if (macrdna_metal_ring_acquire_read(eng_.ring_, 0ULL, &rslot) == 0) {
				(void)macrdna_metal_ring_release_read(eng_.ring_, rslot.slot_index);
				continue;
			}
			std::unique_lock<std::mutex> lk(pd_mu_);
			pd_cv_done_.wait_for(lk, std::chrono::milliseconds(2), [&]() {
				return job.worker_done.load(std::memory_order_acquire);
			});
		}
		if (eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->sync();
		if (eng_.ring_)
			(void)macrdna_metal_ring_reset(eng_.ring_);
		const uint32_t sid = job.slot_id;
		job.active = false;
		if (cancelled) {
			slot.stats.cancelled = true;
			finish_slot(sid, 0, "");
		} else {
			set_err(err, fail_msg);
			finish_slot(sid, fail_rc, fail_msg);
		}
		return 0;
	};

	if (job.worker_done.load(std::memory_order_acquire) && job.worker_rc != 0 &&
	    job.worker_rc != -ECANCELED) {
		return abort_and_cleanup(job.worker_rc,
		                         "disagg primary prefill failed (" +
		                                 std::to_string(job.worker_rc) + ")",
		                         false);
	}
	if (job.cancel.load(std::memory_order_acquire) || is_cancelled_any(slot.item.req))
		return abort_and_cleanup(0, "", /*cancelled=*/true);
	int brc = eng_.secondary_->bind_thread();
	if (brc != 0)
		return abort_and_cleanup(brc, "disagg secondary bind_thread failed", false);

	const uint32_t V = eng_.cfg_.vocab_size;
	uint64_t wait_ns = has_decoding_slots ? 0ULL : 5'000'000ULL;
	uint32_t hidden_chunks_this_tick = 0u;

	while (job.drained_packets < job.packets.size()) {
		if (job.worker_done.load(std::memory_order_acquire) && job.worker_rc != 0 &&
		    job.worker_rc != -ECANCELED) {
			return abort_and_cleanup(job.worker_rc,
			                         "disagg primary prefill failed (" +
			                                 std::to_string(job.worker_rc) + ")",
			                         false);
		}
		if (job.cancel.load(std::memory_order_acquire) || is_cancelled_any(slot.item.req))
			return abort_and_cleanup(0, "", /*cancelled=*/true);
		struct macrdna_metal_ring_slot rslot{};
		int arc = macrdna_metal_ring_acquire_read(eng_.ring_, wait_ns, &rslot);
		if (arc == -ETIMEDOUT || arc == -EAGAIN)
			break;
		if (arc != 0)
			return abort_and_cleanup(arc,
			                         "disagg ring_acquire_read failed (" +
			                                 std::to_string(arc) + ")",
			                         false);

		wait_ns = 0ULL; /* subsequent drains in this tick stay non-blocking */
		const size_t j = static_cast<size_t>(rslot.tag);
		if (j >= job.packets.size()) {
			(void)macrdna_metal_ring_release_read(eng_.ring_, rslot.slot_index);
			return abort_and_cleanup(-EIO, "disagg invalid ring packet tag", false);
		}
		const auto &pkt = job.packets[j];
		const auto tx0 = SteadyClock::now();
		int irc = 0;
		if (pkt.kind == PdPacketKind::LayerState) {
			irc = eng_.secondary_->import_layer_state_slot(
				job.slot_id, pkt.layer, pkt.pos_start, pkt.n_tokens, eng_.shared_,
				rslot.byte_offset);
			if (irc == 0)
				irc = eng_.secondary_->sync();
			const auto tx1 = SteadyClock::now();
			job.cons_intervals.emplace_back(tx0, tx1);
			int rel_rc = macrdna_metal_ring_release_read(eng_.ring_, rslot.slot_index);
			if (irc == 0 && rel_rc != 0)
				irc = rel_rc;
		} else {
			/* PrefillAccel: copy boundary hidden state from ring, release slot immediately so primary_
			 * can compute the next chunk while secondary_ runs [k_layers, n_layers). */
			irc = eng_.secondary_->read_hidden_from_shared(
				eng_.shared_, rslot.byte_offset, pkt.n_tokens, eng_.opts_.wire_f32);
			if (irc == 0)
				irc = eng_.secondary_->sync();
			const auto tx1 = SteadyClock::now();
			job.cons_intervals.emplace_back(tx0, tx1);
			int rel_rc = macrdna_metal_ring_release_read(eng_.ring_, rslot.slot_index);
			if (irc == 0 && rel_rc != 0)
				irc = rel_rc;
			if (irc == 0) {
				scope::ScopeStepCapture *sec_cap =
					(job.want_scope_cap && job.is_last_segment &&
				         pkt.is_last_chunk)
						? &job.secondary_scope_cap
						: nullptr;
				ScopedBackendScope s_scope(eng_.secondary_.get(), job.scope_plan,
				                           sec_cap);
				if (eng_.cfg_.needs_ple_tokens() && !job.skip_ple)
					irc = eng_.secondary_->set_ple_tokens_slot(
						job.slot_id, job.prompt_ids.data() + pkt.pos_start,
						pkt.pos_start, pkt.n_tokens);
				if (irc == 0 && job.vision)
					irc = vision_stage_chunk(eng_.secondary_.get(), *job.vision,
					                         pkt.pos_start, pkt.n_tokens,
					                         /*inject=*/false, job.k_layers,
					                         eng_.cfg_.n_layers);
				if (irc == 0)
					irc = apply_backend_loras(eng_.secondary_.get(),
					                          job.resolved_loras);
				if (irc == 0)
					irc = eng_.secondary_->run_layer_range_slot(
						job.k_layers, eng_.cfg_.n_layers, job.slot_id,
						pkt.pos_start, pkt.n_tokens);
				if (irc == 0 && pkt.is_last_chunk && job.is_last_segment) {
					irc = call_lm_head(eng_.secondary_.get(), pkt.n_tokens,
					                   true, job.compact_topk, job.logits, V,
					                   job.compact_rows, job.used_compact);
				}
				if (irc == 0)
					irc = eng_.secondary_->sync();
			}
			hidden_chunks_this_tick++;
		}
		if (irc != 0)
			return abort_and_cleanup(irc,
			                         "disagg consumer import/tail failed (" +
			                                 std::to_string(irc) + ")",
			                         false);
		job.drained_packets++;
		if (has_decoding_slots && hidden_chunks_this_tick >= 1u)
			break;
	}

	if (!job.worker_done.load(std::memory_order_acquire))
		return 0;

	/* Worker has finished: check cancellation/error, or finalize once all packets are drained. */
	if (job.worker_rc != 0 && job.worker_rc != -ECANCELED)
		return abort_and_cleanup(job.worker_rc,
		                         "disagg primary prefill failed (" +
		                                 std::to_string(job.worker_rc) + ")",
		                         false);
	if (job.worker_rc == -ECANCELED || job.cancel.load(std::memory_order_acquire) ||
	    is_cancelled_any(slot.item.req))
		return abort_and_cleanup(0, "", /*cancelled=*/true);
	if (job.drained_packets < job.packets.size())
		return 0; /* remaining already-published packets will drain on next tick */

	/* All packets drained and worker succeeded: finalize segment on secondary_. */
	const uint32_t start_pos = job.start_pos;
	const uint32_t target_end = job.target_end;
	const uint32_t suffix_len = target_end - start_pos;
	const uint32_t sid = job.slot_id;

	std::vector<TimeInterval> all_intervals = std::move(job.prod_intervals);
	all_intervals.insert(all_intervals.end(), job.cons_intervals.begin(),
	                     job.cons_intervals.end());
	const double wall_xfer_us = merged_intervals_us(std::move(all_intervals));
	slot.stats.state_transfer_ms += wall_xfer_us * 1e-3;
	slot.stats.state_transfer_bytes += job.total_state_bytes;
	slot.stats.handoff_total_us += wall_xfer_us;
	slot.stats.handoff_count += job.xfer_hops;

	if (!job.is_accel && eng_.cfg_.needs_ple_tokens() && !job.skip_ple) {
		int ple_rc = eng_.secondary_->set_ple_tokens_slot(
			sid, job.prompt_ids.data() + start_pos, start_pos, suffix_len);
		if (ple_rc != 0)
			return abort_and_cleanup(ple_rc, "disagg secondary PLE setup failed",
			                         false);
	}

	const auto &pd_keys = prefix_keys(slot.item.req);
	slot.processed.insert(slot.processed.end(), pd_keys.begin() + start_pos,
	                      pd_keys.begin() + target_end);
	slot.prompt_pos = target_end;
	slot.pos = target_end;
	feed_copy_history(slot, slot.item.req.prompt_ids.data() + start_pos, suffix_len);
	if (slot.item.on_scope_prefill)
		slot.item.on_scope_prefill(slot.pos);

	commit_slot_kv_blocks(sid, slot.processed.data(), start_pos, suffix_len, false);

	if (!slot.checkpoint_saved && slot.ckpt_target > 0u &&
	    slot.prompt_pos == slot.ckpt_target) {
		save_slot_checkpoint(slot, slot.ckpt_target, false, 0u);
		slot.checkpoint_saved = true;
	}

	const bool is_last_seg = job.is_last_segment;
	const bool is_accel = job.is_accel;
	const bool used_compact = job.used_compact;
	const uint32_t k_layers = job.k_layers;
	const scope::ScopePlan *pf_scope_plan = job.scope_plan;
	const bool want_scope_cap = job.want_scope_cap;
	scope::ScopeStepCapture pri_cap = std::move(job.primary_scope_cap);
	scope::ScopeStepCapture sec_cap = std::move(job.secondary_scope_cap);
	if (is_last_seg) {
		if (used_compact)
			batch_compact_rows_ = std::move(job.compact_rows);
		else
			batch_logits_ = std::move(job.logits);
	}
	job.active = false;

	if (!is_last_seg) {
		slot.state = SlotState::Prefilling;
		update_status_gauges();
		return 0;
	}

	slot.stats.prefill_ms = elapsed_ms(slot.prefill_t0, SteadyClock::now());
	slot.prefill_timing = false;
	if (eng_.opts_.dump_logits && !used_compact && batch_logits_.size() >= V)
		slot.stats.last_logits.assign(batch_logits_.begin(), batch_logits_.begin() + V);

	if (slot.item.req.max_tokens == 0u) {
		save_slot_checkpoint(slot, slot.pos, false, 0u);
		finish_slot(sid, 0, "");
		return 0;
	}

	eng_.refresh_kv_pool_stats();
	TokenLogprob first_lp;
	const bool first_wants_lp = slot.item.req.include_logprobs && slot.item.on_logprob;
	const bool first_wants_scope =
		static_cast<bool>(slot.item.on_scope_token) && slot.item.req.scope_plan &&
		((slot.item.req.scope_plan->flags & scope::kScopeCaptureTokenStats) != 0u);
	const bool first_need_lp = first_wants_lp || first_wants_scope;
	const int32_t first_tok =
		used_compact ? sample_compact_row(batch_compact_rows_[0], slot.eff_opts, slot.rng)
			     : sample_request_token(batch_logits_.data(), V, slot.item.req,
	                                            slot.samp, slot.eff_opts, slot.rng,
	                                            first_need_lp ? &first_lp : nullptr,
	                                            first_wants_scope ? 11u : 0u);
	ScopeStepTelemetry pf_telemetry;
	if (want_scope_cap && pf_scope_plan) {
		if (is_accel) {
			scope::ScopeStepCapture merged_cap;
			merge_split_step_captures(pri_cap, sec_cap, 0u, k_layers, k_layers,
			                          eng_.cfg_.n_layers, eng_.cfg_, merged_cap);
			finalize_scope_telemetry(eng_.secondary_.get(), pf_scope_plan,
			                         std::move(merged_cap), pf_telemetry);
		} else {
			finalize_scope_telemetry(eng_.primary_.get(), pf_scope_plan,
			                         std::move(pri_cap), pf_telemetry);
		}
	}
	emit_token(slot, first_tok, first_need_lp ? &first_lp : nullptr,
	           want_scope_cap ? &pf_telemetry : nullptr);
	slot.cur_tok = first_tok;
	feed_copy_history(slot, &first_tok, 1u);
	if (slot.pred_cursor.initialized())
		slot.pred_cursor.on_standard_token(first_tok, slot.stats.generated_ids);

	if (should_stop_slot(slot, first_tok, /*check_context=*/true)) {
		if (is_req_cancelled(slot.item.req))
			slot.stats.cancelled = true;
		else if (!slot.stats.stopped_by_sequence)
			save_slot_checkpoint(slot, slot.pos, false, 0u);
		finish_slot(sid, 0, "");
		return 0;
	}

	slot.state = SlotState::Decoding;
	slot.decode_t0 = SteadyClock::now();
	slot.decode_timing = true;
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
			static_cast<uint32_t>(s->item.req.prompt_ids.size()));
		const uint32_t done_blks = KvBlockPool::blocks_for_tokens(s->prompt_pos);
		if (prompt_blks > done_blks)
			reserved += static_cast<uint64_t>(prompt_blks - done_blks);
	}
	return static_cast<uint32_t>(std::min<uint64_t>(reserved, 0xFFFFFFFFull));
}

uint32_t DualGpuEngine::ExecState::count_shared_prefix_blocks(const int32_t *token_ids,
						       uint32_t max_tokens) const
{
	if (!token_ids || max_tokens < kKvBlockSize)
		return 0u;
	const bool sec_is_ls = (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	bool have = false;
	uint32_t min_active_shared = 0u;

	auto active_discount_for = [&](const ComputeBackend *be) {
		if (!be)
			return;
		const KvPoolStats st = be->kv_pool_stats();
		if (st.total_blocks == 0u)
			return;
		const uint32_t matched = be->count_matching_prefix_blocks(token_ids, max_tokens);
		/*
		 * Warm (refcount == 0) blocks are already included in avail_blocks() and
		 * decrement avail_blocks() when pinned; only Active (refcount >= 1) matching
		 * blocks are truly free to share without consuming avail_blocks(). Since at
		 * most st.warm_blocks of `matched` can be Warm, (matched - min(matched, warm))
		 * is a safe lower bound on zero-cost Active shared blocks and prevents
		 * preemption/resume thrashing on Warm blocks.
		 */
		const uint32_t active_lb = (matched > st.warm_blocks) ? (matched - st.warm_blocks) : 0u;
		min_active_shared = have ? std::min(min_active_shared, active_lb) : active_lb;
		have = true;
	};

	if (is_disagg_mode()) {
		active_discount_for(eng_.secondary_.get());
	} else {
		active_discount_for(eng_.primary_.get());
		if (sec_is_ls)
			active_discount_for(eng_.secondary_.get());
	}

	return have ? min_active_shared : 0u;
}

uint32_t DualGpuEngine::ExecState::min_total_kv_blocks() const
{
	if (is_disagg_mode()) {
		return eng_.secondary_ ? eng_.secondary_->kv_pool_stats().total_blocks : 0u;
	}
	uint32_t min_tot = 0u;
	if (eng_.primary_) {
		const KvPoolStats ps = eng_.primary_->kv_pool_stats();
		if (ps.total_blocks > 0u)
			min_tot = ps.total_blocks;
	}
	if ((eng_.opts_.mode == ExecMode::LayerSplit ||
	     (eng_.opts_.mode == ExecMode::Speculative &&
	      eng_.opts_.draft_mode == DraftMode::External)) &&
	    eng_.secondary_) {
		const KvPoolStats ss = eng_.secondary_->kv_pool_stats();
		if (ss.total_blocks > 0u)
			min_tot = (min_tot > 0u) ? std::min(min_tot, ss.total_blocks) : ss.total_blocks;
	}
	return min_tot;
}

uint32_t DualGpuEngine::ExecState::min_max_kv_blocks() const
{
	if (is_disagg_mode()) {
		if (!eng_.secondary_)
			return 0u;
		const KvPoolStats ss = eng_.secondary_->kv_pool_stats();
		return (ss.total_blocks > 0u) ? std::max(ss.total_blocks, ss.max_blocks) : 0u;
	}
	uint32_t min_cap = 0u;
	if (eng_.primary_) {
		const KvPoolStats ps = eng_.primary_->kv_pool_stats();
		if (ps.total_blocks > 0u)
			min_cap = std::max(ps.total_blocks, ps.max_blocks);
	}
	if ((eng_.opts_.mode == ExecMode::LayerSplit ||
	     (eng_.opts_.mode == ExecMode::Speculative &&
	      eng_.opts_.draft_mode == DraftMode::External)) &&
	    eng_.secondary_) {
		const KvPoolStats ss = eng_.secondary_->kv_pool_stats();
		if (ss.total_blocks > 0u) {
			const uint32_t sec_cap = std::max(ss.total_blocks, ss.max_blocks);
			min_cap = (min_cap > 0u) ? std::min(min_cap, sec_cap) : sec_cap;
		}
	}
	return min_cap;
}

uint32_t DualGpuEngine::ExecState::min_avail_kv_blocks() const
{
	if (is_disagg_mode()) {
		if (!eng_.secondary_)
			return 0u;
		const KvPoolStats ss = eng_.secondary_->kv_pool_stats();
		return (ss.total_blocks > 0u) ? (ss.free_blocks + ss.warm_blocks) : 0u;
	}
	bool have = false;
	uint32_t min_av = 0u;
	if (eng_.primary_) {
		const KvPoolStats ps = eng_.primary_->kv_pool_stats();
		if (ps.total_blocks > 0u) {
			min_av = ps.free_blocks + ps.warm_blocks;
			have   = true;
		}
	}
	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
		const KvPoolStats ss = eng_.secondary_->kv_pool_stats();
		if (ss.total_blocks > 0u) {
			const uint32_t sec_av = ss.free_blocks + ss.warm_blocks;
			min_av = have ? std::min(min_av, sec_av) : sec_av;
			have   = true;
		}
	}
	return have ? min_av : 0u;
}

bool DualGpuEngine::ExecState::has_work() const
{
	if (count_active_slots() > 0u || pd_job_.active || !preempted_.empty())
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
	       slot.stats.generated_tokens >= slot.item.req.max_tokens ||
	       (check_context && slot.pos >= eng_.effective_kv_seq_limit()) ||
	       slot.stats.stopped_by_sequence ||
	       is_req_cancelled(slot.item.req);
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
			st.id_task       = sl.id_task;
			st.n_past        = sl.pos;
			st.n_decoded     = sl.stats.generated_tokens;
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
	if (slot.dflash2_taps && eng_.primary_) {
		if (eng_.primary_->bind_thread() == 0) {
			(void)eng_.primary_->set_hidden_tap_layers({});
			(void)eng_.primary_->reset_dflash2_state();
		}
		slot.dflash2_taps = false;
	}
	if (slot.eagle3_taps && eng_.primary_) {
		if (eng_.primary_->bind_thread() == 0) {
			(void)eng_.primary_->set_hidden_tap_layers({});
			(void)eng_.primary_->reset_eagle3_state();
		}
		slot.eagle3_taps = false;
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
		slot.copy_matcher.append_tokens(tokens, count);
}

/* Starts DFlash2 tap capture for a solo speculative slot; without taps the drafter has no context, so the slot decodes plainly. */
void DualGpuEngine::ExecState::arm_dflash2_taps(SlotCtx &slot)
{
	slot.dflash2_taps = false;
	if (eng_.primary_->bind_thread() == 0 &&
	    eng_.primary_->set_hidden_tap_layers(eng_.dflash2_tap_layers_) == 0 &&
	    eng_.primary_->reset_dflash2_state() == 0) {
		slot.dflash2_taps = true;
		return;
	}
	(void)eng_.primary_->set_hidden_tap_layers({});
	slot.speculative_eligible = false;
}

/* Starts EAGLE-3 tap capture for a solo speculative slot; without taps the drafter has no context, so the slot decodes plainly. */
void DualGpuEngine::ExecState::arm_eagle3_taps(SlotCtx &slot)
{
	slot.eagle3_taps = false;
	if (eng_.primary_->bind_thread() == 0 &&
	    eng_.primary_->set_hidden_tap_layers(eng_.eagle3_tap_layers_) == 0 &&
	    eng_.primary_->reset_eagle3_state() == 0) {
		slot.eagle3_taps = true;
		return;
	}
	(void)eng_.primary_->set_hidden_tap_layers({});
	slot.speculative_eligible = false;
}

void DualGpuEngine::ExecState::transition_slot0_from_spec(SlotCtx &slot)
{
	if (!slot.speculative_eligible)
		return;
	disable_spec_history_mode(slot);
	slot.speculative_eligible = false;
	spec_mode_active_.store(false, std::memory_order_relaxed);
}

ComputeBackend *DualGpuEngine::ExecState::head_backend_for_step(bool is_prefill) const
{
	if (eng_.opts_.mode == ExecMode::PrefillDecode)
		return is_prefill ? eng_.primary_.get() : eng_.secondary_.get();
	if (eng_.opts_.mode == ExecMode::PrefillAccel)
		return eng_.secondary_.get();
	if (eng_.opts_.mode == ExecMode::LayerSplit) {
		if (eng_.cfg_.is_inkling2() && !eng_.inkling2_segments_.empty())
			return (eng_.inkling2_segments_.back().owner_gpu == 0u) ? eng_.primary_.get()
									       : eng_.secondary_.get();
		return eng_.secondary_.get();
	}
	return eng_.primary_.get();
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
	slot.stats.generated_ids.push_back(tok_id);
	slot.stats.generated_tokens++;
	if (slot.samp.penalties_active) {
		slot.samp.gen_counts[tok_id]++;
		if (slot.samp.penalties.needs_history()) {
			slot.samp.recent_tokens.push_back(tok_id);
			if (slot.samp.recent_tokens.size() >
			    static_cast<size_t>(kMaxRepeatWindow)) {
				const size_t excess = slot.samp.recent_tokens.size() -
				                      static_cast<size_t>(kMaxRepeatWindow);
				slot.samp.recent_tokens.erase(
					slot.samp.recent_tokens.begin(),
					slot.samp.recent_tokens.begin() +
						static_cast<ptrdiff_t>(excess));
			}
		}
	}

	std::string piece = eng_.tok_.decode_token(tok_id);
	const bool is_eos       = tok_id >= 0 && eng_.tok_.is_eos(tok_id);
	const bool report_lp    = slot.item.req.include_logprobs && slot.item.on_logprob && !is_eos;
	const bool report_scope = static_cast<bool>(slot.item.on_scope_token) && !is_eos;
	const uint32_t n_depth  = scope_depth_count(eng_.cfg_);

	auto make_client_lp = [&]() -> TokenLogprob {
		TokenLogprob trimmed = *lp;
		if (trimmed.top.size() > slot.item.req.top_logprobs)
			trimmed.top.resize(slot.item.req.top_logprobs);
		return trimmed;
	};

	if (slot.stop_filter.active()) {
		if (is_eos)
			return;
		if (report_lp || report_scope) {
			SlotSampling &s = slot.samp;
			const size_t t_start = s.text_bytes;
			const size_t t_end   = s.text_bytes + piece.size();
			if (report_lp && lp)
				s.pending.push_back({t_start, t_end, make_client_lp()});
			if (report_scope)
				s.scope_pending.push_back(
					{t_start, t_end, build_scope_token_event(tok_id, piece, n_depth, lp, telemetry)});
			s.text_bytes = t_end;
		}
		std::string safe = slot.stop_filter.feed(piece);
		if (report_lp || report_scope) {
			slot.samp.released_bytes += safe.size();
			if (report_lp)
				release_logprobs(slot.samp, slot.item.on_logprob, /*include_partial=*/false);
			if (report_scope)
				release_scope_events(slot.samp, slot.item.on_scope_token, /*include_partial=*/false);
			if (slot.stop_filter.stopped()) {
				if (report_lp) {
					release_logprobs(slot.samp, slot.item.on_logprob, /*include_partial=*/true);
					slot.samp.pending.clear();
				}
				if (report_scope) {
					release_scope_events(slot.samp, slot.item.on_scope_token, /*include_partial=*/true);
					slot.samp.scope_pending.clear();
				}
			}
		}
		if (!safe.empty() && slot.item.on_token)
			slot.item.on_token(tok_id, safe);
		if (slot.stop_filter.stopped()) {
			slot.stats.stopped_by_sequence = true;
			slot.stats.matched_stop = slot.stop_filter.matched_stop();
		}
	} else {
		if (report_lp && lp)
			slot.item.on_logprob(tok_id, make_client_lp());
		if (report_scope) {
			scope::ScopeTokenEvent ev = build_scope_token_event(tok_id, piece, n_depth, lp, telemetry);
			ev.index = slot.samp.scope_token_idx++;
			slot.item.on_scope_token(ev);
		}
		if (slot.item.on_token)
			slot.item.on_token(tok_id, piece);
	}
}

void DualGpuEngine::ExecState::save_slot_checkpoint(SlotCtx &slot,
					     uint32_t seq_n,
					     bool include_secondary,
					     size_t mtp_h_offset)
{
	const uint32_t spec_sid = solo_spec_.slot_id;
	if (discard_solo_spec_pipe() != 0) {
		eng_.sync_backends();
		if (eng_.ring_)
			(void)macrdna_metal_ring_reset(eng_.ring_);
		if (eng_.primary_ && eng_.primary_->bind_thread() == 0) {
			eng_.primary_->reset_slot(spec_sid);
			if (slot.id != spec_sid)
				eng_.primary_->reset_slot(slot.id);
		}
		if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ &&
		    eng_.secondary_->bind_thread() == 0) {
			eng_.secondary_->reset_slot(spec_sid);
			if (slot.id != spec_sid)
				eng_.secondary_->reset_slot(slot.id);
		}
		return;
	}
	if (!eng_.prefix_cache_ || !eng_.prefix_cache_->enabled() ||
	    (slot.item.req.scope_plan && slot.item.req.scope_plan->isolates_prefix_cache()) ||
	    seq_n == 0u || seq_n >= eng_.opts_.context_len || slot.processed.size() < seq_n)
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

	std::vector<int32_t> key(slot.processed.begin(), slot.processed.begin() + seq_n);
	std::shared_ptr<const PrefixCacheEntry> stored;
	if (eng_.prefix_cache_->insert(std::move(key), std::move(ps), std::move(ss), &stored)) {
		uint32_t created = 0u;
		if (seq_n > slot.stats.cached_prompt_tokens)
			created = seq_n - slot.stats.cached_prompt_tokens;
		slot.stats.cache_created_tokens =
			std::max(slot.stats.cache_created_tokens, created);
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
	if (solo_spec_.buffered && solo_spec_.slot_id == slot_id) {
		const int rb_rc = discard_solo_spec_pipe(&rb_err);
		if (rb_rc != 0) {
			eng_.sync_backends();
			if (eng_.ring_)
				(void)macrdna_metal_ring_reset(eng_.ring_);
			if (final_rc == 0)
				final_rc = rb_rc;
		}
	}
	if (solo_spec_.slot_id == slot_id) {
		solo_spec_.miss_streak = 0u;
		solo_spec_.cooldown_steps = 0u;
	}
	auto &slot = *slots_[slot_id];
	if (slot.state == SlotState::Empty)
		return;

	if (slot.decode_timing) {
		slot.stats.decode_ms = elapsed_ms(slot.decode_t0, SteadyClock::now());
		slot.decode_timing = false;
	} else if (slot.prefill_timing) {
		slot.stats.prefill_ms = elapsed_ms(slot.prefill_t0, SteadyClock::now());
		slot.prefill_timing = false;
	}

	if (slot_id == 0u)
		disable_spec_history_mode(slot);

	if (final_rc == 0 && slot.stop_filter.active() && !slot.stop_filter.stopped() &&
	    !slot.stats.cancelled)
		emit_stop_tail(slot.stop_filter, slot.samp, slot.item);
	if (slot.stats.stopped_by_sequence)
		slot.stats.cancelled = false;

	if (slot.pred_cursor.initialized()) {
		const PredictionStats pstats = slot.pred_cursor.stats();
		slot.stats.accepted_prediction_tokens = pstats.accepted_tokens;
		slot.stats.rejected_prediction_tokens = pstats.rejected_tokens;
	}

	auto cb = std::move(slot.item.on_done);
	RunStats final_stats = std::move(slot.stats);

	/* Immediately reclaim paged KV blocks so they return to Free/Warm without delay */
	if (is_disagg_mode()) {
		if (eng_.secondary_ && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(slot_id);
	} else {
		if (eng_.primary_ && eng_.primary_->bind_thread() == 0)
			eng_.primary_->reset_slot(slot_id);
		if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
			if (eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->reset_slot(slot_id);
		} else if (eng_.opts_.mode == ExecMode::Speculative && slot_id == 0u &&
		           eng_.secondary_) {
			if (eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->reset_slot(0u);
		}
	}

	eng_.release_request_loras(slot.item.resolved_loras);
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
		if (global_cancel || is_req_cancelled(p.item.req)) {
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
		if (global_cancel || is_req_cancelled(slot.item.req)) {
			slot.stats.cancelled = true;
			if (slot.state == SlotState::RemotePrefilling && pd_job_.active &&
			    pd_job_.slot_id == s) {
				pd_job_.cancel.store(true, std::memory_order_release);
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
		if (p->decode_timing) {
			p->stats.decode_ms = elapsed_ms(p->decode_t0, SteadyClock::now());
			p->decode_timing = false;
		} else if (p->prefill_timing) {
			p->stats.prefill_ms = elapsed_ms(p->prefill_t0, SteadyClock::now());
			p->prefill_timing = false;
		}
		p->stats.cancelled = true;
		eng_.release_request_loras(p->item.resolved_loras);
		if (p->item.on_done)
			p->item.on_done(0, p->stats, "");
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
	    slots_[slot_id]->item.req.scope_plan &&
	    slots_[slot_id]->item.req.scope_plan->isolates_prefix_cache())
		return;
	ComputeBackend *owner = decode_state_backend();
	if (owner && owner->bind_thread() == 0)
		(void)owner->commit_full_kv_blocks(slot_id, tokens, pos_start, n_tokens);
	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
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
	if (slot.item.req.scope_plan && slot.item.req.scope_plan->isolates_prefix_cache())
		return 0u;

	ComputeBackend *owner = decode_state_backend();
	if (!owner)
		return 0u;

	const auto &prompt_ids = prefix_keys(slot.item.req);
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
	if (slot.item.req.preferred_slot == static_cast<int32_t>(slot.id) &&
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
		const PreparedVision *pv_pref = slot.item.vision.get();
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
				slot.stats.prefix_cache_hit     = true;
				slot.stats.cached_prompt_tokens = matched_kv;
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
	uint32_t cached_len = 0u;
	std::shared_ptr<const PrefixCacheEntry> hit;
	if (pc_enabled) {
		hit = eng_.prefix_cache_->find_best_match(
			prompt_ids, is_hybrid, cached_len, needs);
		if (hit && cached_len > 0u) {
			const uint32_t snapped_cached = snap_prefix_to_bidir_boundary(
				slot.item.vision.get(), cached_len, /*block_align=*/false);
			if (snapped_cached < cached_len)
				cached_len = is_hybrid ? 0u : snapped_cached;
		}
	}
	if (retained_snap && retained_match_len > 0u) {
		uint32_t eff_retained = snap_prefix_to_bidir_boundary(
			slot.item.vision.get(), retained_match_len, /*block_align=*/false);
		if (eff_retained < retained_match_len && is_hybrid)
			eff_retained = 0u;
		if (eff_retained > cached_len) {
			hit = std::move(retained_snap);
			cached_len = eff_retained;
		}
	}
	if (!hit || cached_len == 0u || cached_len <= vram_matched_kv) {
		if (vram_matched_kv > 0u) {
			slot.stats.prefix_cache_hit     = true;
			slot.stats.cached_prompt_tokens = vram_matched_kv;
			return vram_matched_kv;
		}
		if (record_miss && pc_enabled)
			eng_.prefix_cache_->record_miss();
		return 0u;
	}

	const StateSnapshot &boundary_snap = mtp_on_target ? hit->primary_snap : hit->secondary_snap;
	if ((require_sec && hit->secondary_snap.empty()) ||
	    (is_mtp_spec && boundary_snap.mtp_boundary_h.size() != expected_h_row_bytes)) {
		if (vram_matched_kv > 0u) {
			slot.stats.prefix_cache_hit     = true;
			slot.stats.cached_prompt_tokens = vram_matched_kv;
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
		const uint32_t avail_blks = min_avail_kv_blocks();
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
			rrc = sync_shared_direction(eng_.shared_, BackendKind::Cpu, eng_.draft_backend()->kind(),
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
			slot.stats.prefix_cache_hit     = true;
			slot.stats.cached_prompt_tokens = vram_matched_kv;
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
	slot.stats.prefix_cache_hit     = true;
	slot.stats.cached_prompt_tokens = cached_len;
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
			if (require_has_blocks && sl.pos == 0u)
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
			} else if (sl.stats.generated_tokens != cur.stats.generated_tokens) {
				if (sl.stats.generated_tokens < cur.stats.generated_tokens)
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
	const bool pd_decode = (is_disagg_mode() && eng_.secondary_ != nullptr);
	const bool dual_ls =
		(eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	ComputeBackend *pri = pd_decode ? eng_.secondary_.get() : eng_.primary_.get();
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

int DualGpuEngine::ExecState::reserve_slot0_or_grow(ComputeBackend *util_be, bool dual_kv,
                                                    uint32_t end_pos)
{
	const BatchItem item{0u, end_pos};
	auto reserve_once = [&]() -> int {
		int rc = util_be->bind_thread();
		if (rc == 0)
			rc = util_be->reserve_batch_kv_blocks(&item, 1u);
		if (rc == 0 && dual_kv) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0)
				rc = eng_.secondary_->reserve_batch_kv_blocks(&item, 1u);
		}
		return rc;
	};
	int rc = reserve_once();
	if (rc == -ENOSPC) {
		const uint32_t need_blks = KvBlockPool::blocks_for_tokens(end_pos + 1u);
		uint32_t deficit = 1u;
		const KvPoolStats ups = util_be->kv_pool_stats();
		if (ups.total_blocks > 0u && need_blks > ups.total_blocks)
			deficit = std::max(deficit, need_blks - ups.total_blocks);
		if (dual_kv && eng_.secondary_) {
			const KvPoolStats sps = eng_.secondary_->kv_pool_stats();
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
	if (front.swap_handle == 0u || is_req_cancelled(front.item.req))
		return;
	eng_.kv_swap_store_->prefetch(front.swap_handle);
}

int DualGpuEngine::ExecState::preempt_victim_slot(uint32_t victim_id, std::string *err)
{
	if (const int rb_rc = discard_solo_spec_pipe_or_abort_owner(&victim_id, 1u, err);
	    rb_rc != 0)
		return rb_rc;
	if (victim_id == solo_spec_.slot_id) {
		solo_spec_.miss_streak = 0u;
		solo_spec_.cooldown_steps = 0u;
	}
	auto &v = *slots_[victim_id];
	if (v.state == SlotState::Empty)
		return 0;

	if (victim_id == 0u && v.speculative_eligible)
		transition_slot0_from_spec(v);

	auto pre = std::make_unique<PreemptedSlot>();
	ComputeBackend *owner = decode_state_backend();
	if (v.pos > 0u) {
		if (!eng_.kv_swap_store_) {
			set_err(err, "kv swap store unavailable for preempted slot");
			return -EIO;
		}
		StateSnapshot pri_snap;
		StateSnapshot sec_snap;
		int rc = owner->bind_thread();
		if (rc == 0)
			rc = owner->capture_state_snapshot_slot(victim_id, v.pos, 0u, pri_snap);
		if (rc == 0 && eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0)
				rc = eng_.secondary_->capture_state_snapshot_slot(victim_id, v.pos,
				                                                  0u, sec_snap);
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

	pre->id_task          = v.id_task;
	pre->item             = std::move(v.item);
	pre->eff_opts         = v.eff_opts;
	pre->rng              = v.rng;
	pre->stop_filter      = std::move(v.stop_filter);
	pre->stats            = std::move(v.stats);
	pre->samp             = std::move(v.samp);
	pre->processed        = std::move(v.processed);
	pre->prompt_pos       = v.prompt_pos;
	pre->pos              = v.pos;
	pre->ckpt_target      = v.ckpt_target;
	pre->cur_tok          = v.cur_tok;
	pre->resume_state     = v.state;
	pre->checkpoint_saved = v.checkpoint_saved;
	pre->prefill_t0       = v.prefill_t0;
	pre->decode_t0        = v.decode_t0;
	pre->prefill_timing   = v.prefill_timing;
	pre->decode_timing    = v.decode_timing;
	pre->copy_matcher = std::move(v.copy_matcher);
	pre->adaptive_ctrl = v.adaptive_ctrl;
	pre->pred_cursor = std::move(v.pred_cursor);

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
	const bool pd_decode = (is_disagg_mode() && eng_.secondary_ != nullptr);
	const bool dual_ls   = (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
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
			const uint32_t cur_blks = (items[i].slot_id < slots_.size())
			                                  ? KvBlockPool::blocks_for_tokens(
								    slots_[items[i].slot_id]->pos)
			                                  : 0u;
			if (req_blks > cur_blks)
				need_extra += (req_blks - cur_blks);
		}
		const uint32_t avail = min_avail_kv_blocks();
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
	if (prefill_self_slot < max_slots_ && slots_[prefill_self_slot]->state == SlotState::Prefilling &&
	    slots_[prefill_self_slot]->pos == 0u) {
		int prc = preempt_victim_slot(prefill_self_slot, err);
		if (prc != 0)
			return prc;
		preempted_any = true;
		return 0;
	}

	uint32_t slots_with_blocks = 0u;
	for (uint32_t s = 0u; s < max_slots_; s++) {
		if (slots_[s]->state != SlotState::Empty &&
		    (slots_[s]->pos > 0u || slots_[s]->state == SlotState::RemotePrefilling))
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
	const uint32_t total_blks   = min_total_kv_blocks();
	const uint32_t active_now   = count_active_slots();
	const uint32_t restore_blks = KvBlockPool::blocks_for_tokens(pre.pos);
	const uint32_t prompt_blks  = KvBlockPool::blocks_for_tokens(
		static_cast<uint32_t>(pre.item.req.prompt_ids.size()));
	const uint32_t target_blks  = (pre.resume_state == SlotState::Prefilling)
					      ? std::max(restore_blks, prompt_blks)
					      : restore_blks;
	const uint32_t full_limit   = pre.pos & ~(kKvBlockSize - 1u);
	const bool isolate_kv       = pre.item.req.scope_plan &&
				      pre.item.req.scope_plan->isolates_prefix_cache();
	uint32_t shared_blks = 0u;
	if (!isolate_kv && full_limit > 0u && pre.processed.size() >= full_limit)
		shared_blks = count_shared_prefix_blocks(pre.processed.data(), full_limit);
	const uint32_t unshared_target = (target_blks > shared_blks) ? (target_blks - shared_blks) : 0u;
	const uint32_t need_blks       = unshared_target + kDecodeHeadroomBlocks;
	const uint32_t avail_blks      = min_avail_kv_blocks();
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
		const uint32_t new_avail = min_avail_kv_blocks();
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

	ComputeBackend *owner = decode_state_backend();
	const bool sec_is_ls  = (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	const bool pri_has_kv = (owner && owner->kv_pool_stats().total_blocks > 0u);
	const bool sec_has_kv = (sec_is_ls && eng_.secondary_->kv_pool_stats().total_blocks > 0u);

	if (pre.pos > 0u) {
		uint32_t pinned_pri = 0u;
		uint32_t pinned_sec = 0u;
		if (!isolate_kv && full_limit > 0u && pre.processed.size() >= full_limit) {
			if (pri_has_kv && owner->bind_thread() == 0)
				(void)owner->match_and_pin_prefix_blocks(
					free_sid, pre.processed.data(), full_limit, pinned_pri);
			if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->match_and_pin_prefix_blocks(
					free_sid, pre.processed.data(), full_limit, pinned_sec);
		}

		StateSnapshot pri_snap;
		StateSnapshot sec_snap;
		int rrc = 0;
		if (pre.swap_handle != 0u && eng_.kv_swap_store_) {
			rrc = eng_.kv_swap_store_->take(pre.swap_handle, pri_snap, sec_snap);
			if (rrc != -ENOMEM)
				pre.swap_handle = 0u;
		} else {
			rrc = -EIO;
		}
		auto restore_preempted_once = [&]() -> int {
			int rc = owner->bind_thread();
			if (rc == 0) {
				rc = owner->restore_state_snapshot_slot(
					free_sid, pri_snap, pre.pos,
					pri_has_kv ? (pinned_pri >> kKvBlockShift) : 0u);
			}
			if (rc == 0 && sec_is_ls) {
				rc = eng_.secondary_->bind_thread();
				if (rc == 0) {
					rc = eng_.secondary_->restore_state_snapshot_slot(
						free_sid, sec_snap, pre.pos,
						sec_has_kv ? (pinned_sec >> kKvBlockShift) : 0u);
				}
			}
			return rc;
		};
		if (rrc == 0)
			rrc = restore_preempted_once();
		if (rrc == -ENOSPC) {
			if (pri_has_kv && owner->bind_thread() == 0)
				owner->truncate_slot_kv_blocks(free_sid,
				                               pinned_pri >> kKvBlockShift);
			if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->truncate_slot_kv_blocks(
					free_sid, pinned_sec >> kKvBlockShift);
			const uint32_t pinned_min =
				(pri_has_kv && sec_has_kv)
					? std::min(pinned_pri >> kKvBlockShift,
			                           pinned_sec >> kKvBlockShift)
					: (pri_has_kv ? (pinned_pri >> kKvBlockShift)
			                              : (sec_has_kv ? (pinned_sec >> kKvBlockShift)
			                                            : 0u));
			const uint32_t unpinned =
				(restore_blks > pinned_min) ? (restore_blks - pinned_min) : 1u;
			const uint32_t cur_avail = min_avail_kv_blocks();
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
				if (!pri_snap.empty() && eng_.kv_swap_store_) {
					pre.swap_handle = eng_.kv_swap_store_->put(
						std::move(pri_snap), std::move(sec_snap),
						pre.swap_priority);
				}
				return false; /* wait for active slots to finish */
			}
			auto failed = std::move(preempted_.front());
			preempted_.pop_front();
			if (failed->swap_handle != 0u && eng_.kv_swap_store_) {
				eng_.kv_swap_store_->remove(failed->swap_handle);
				failed->swap_handle = 0u;
			}
			maybe_prefetch_preempted();
			if (failed->decode_timing) {
				failed->stats.decode_ms = elapsed_ms(failed->decode_t0, SteadyClock::now());
				failed->decode_timing = false;
			} else if (failed->prefill_timing) {
				failed->stats.prefill_ms = elapsed_ms(failed->prefill_t0, SteadyClock::now());
				failed->prefill_timing = false;
			}
			const bool clean_len_stop = (rrc == -ENOSPC && failed->stats.generated_tokens > 0u);
			if (clean_len_stop && failed->stop_filter.active() &&
			    !failed->stop_filter.stopped() && !failed->stats.cancelled)
				emit_stop_tail(failed->stop_filter, failed->samp, failed->item);
			if (failed->stats.stopped_by_sequence)
				failed->stats.cancelled = false;
			eng_.release_request_loras(failed->item.resolved_loras);
			eng_.sweep_draining_loras();
			auto cb = std::move(failed->item.on_done);
			RunStats st = std::move(failed->stats);
			update_status_gauges(has_external_waiters);
			if (cb) {
				if (clean_len_stop)
					cb(0, st, "");
				else
					cb(rrc, st, "failed to restore preempted slot state");
			}
			return true;
		}

		if (!isolate_kv && full_limit > 0u && pre.processed.size() >= full_limit) {
			if (pri_has_kv && full_limit > pinned_pri && owner->bind_thread() == 0)
				(void)owner->commit_full_kv_blocks(free_sid, pre.processed.data(),
				                                   pinned_pri,
				                                   full_limit - pinned_pri);
			if (sec_has_kv && full_limit > pinned_sec && eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->commit_full_kv_blocks(
					free_sid, pre.processed.data(), pinned_sec, full_limit - pinned_sec);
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
	slot.item                 = std::move(resumed->item);
	slot.eff_opts             = resumed->eff_opts;
	slot.rng                  = resumed->rng;
	slot.stop_filter          = std::move(resumed->stop_filter);
	slot.stats                = std::move(resumed->stats);
	slot.samp                 = std::move(resumed->samp);
	slot.processed            = std::move(resumed->processed);
	slot.prompt_pos           = resumed->prompt_pos;
	slot.pos                  = resumed->pos;
	slot.ckpt_target          = resumed->ckpt_target;
	slot.cur_tok              = resumed->cur_tok;
	slot.checkpoint_saved     = resumed->checkpoint_saved;
	slot.prefill_t0           = resumed->prefill_t0;
	slot.decode_t0            = resumed->decode_t0;
	slot.prefill_timing       = resumed->prefill_timing;
	slot.decode_timing        = resumed->decode_timing;
	slot.id_task              = resumed->id_task;
	slot.copy_matcher         = std::move(resumed->copy_matcher);
	slot.adaptive_ctrl        = resumed->adaptive_ctrl;
	slot.pred_cursor          = std::move(resumed->pred_cursor);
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

		const uint32_t max_blks = min_max_kv_blocks();
		const uint32_t prior_active = count_active_slots();
		const uint32_t avail_blks   = min_avail_kv_blocks();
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
		slot.id_task = next_task_id_++;
		slot.item = std::move(item);
		if (!slot.item.req.prediction_ids.empty()) {
			const int32_t vocab_sz = static_cast<int32_t>(eng_.cfg_.vocab_size);
			std::vector<int32_t> valid_pred;
			valid_pred.reserve(slot.item.req.prediction_ids.size());
			for (int32_t tid : slot.item.req.prediction_ids) {
				if (tid >= 0 && tid < vocab_sz)
					valid_pred.push_back(tid);
			}
			const int32_t think_close =
				(slot.item.req.prediction_think_close_id >= 0 &&
				 slot.item.req.prediction_think_close_id < vocab_sz)
					? slot.item.req.prediction_think_close_id
					: -1;
			if (!valid_pred.empty()) {
				slot.pred_cursor.init(std::move(valid_pred),
				                      think_close >= 0,
				                      think_close);
			}
		}
		slot.eff_opts = eff_preview;
		slot.rng.seed(slot.eff_opts.seed);
		slot.stop_filter = StopSequenceFilter(slot.item.req.stop_strings);
		slot.samp.penalties_active = !pen.empty();
		if (pen.needs_history() && !slot.item.req.prompt_ids.empty()) {
			const size_t total = slot.item.req.prompt_ids.size();
			const size_t keep =
				std::min<size_t>(total, static_cast<size_t>(kMaxRepeatWindow));
			slot.samp.recent_tokens.assign(slot.item.req.prompt_ids.end() -
			                                       static_cast<ptrdiff_t>(keep),
			                               slot.item.req.prompt_ids.end());
		}
		slot.samp.penalties = std::move(pen);
		slot.stats = RunStats{};
		slot.stats.prompt_tokens  = static_cast<uint32_t>(slot.item.req.prompt_ids.size());
		slot.stats.shared_zero_copy = eng_.shared_zero_copy_;
		if (eng_.opts_.mode == ExecMode::ExpertSplit)
			slot.stats.expert_split_count = eng_.resolved_hip_experts_;
		slot.speculative_eligible = solo_spec;
		if (eng_.opts_.mode == ExecMode::Speculative) {
			AdaptiveDraftConfig acfg = eng_.opts_.adaptive_draft;
			acfg.max_k = std::min<uint32_t>(acfg.max_k, eng_.opts_.draft_tokens);
			slot.adaptive_ctrl.configure(acfg);
			slot.adaptive_ctrl.set_cost_curve(eng_.spec_hold_cost_curve_);
			slot.adaptive_ctrl.reset(eng_.opts_.draft_tokens);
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

		const uint32_t prompt_len = slot.stats.prompt_tokens;
		slot.stats.prefill_tokens_computed = prompt_len - cached_len;
		slot.prompt_pos = cached_len;
		slot.pos        = cached_len;
		if (cached_len > 0u) {
			const auto &keys = prefix_keys(slot.item.req);
			slot.processed.assign(keys.begin(), keys.begin() + cached_len);
		}
		if (solo_spec && eng_.opts_.draft_mode == DraftMode::DFlash2)
			arm_dflash2_taps(slot);
		else if (solo_spec && eng_.opts_.draft_mode == DraftMode::Eagle3)
			arm_eagle3_taps(slot);
		if (cached_len > 0u)
			feed_copy_history(slot, slot.item.req.prompt_ids.data(), cached_len);
		if (eng_.prefix_cache_ && eng_.prefix_cache_->enabled() &&
		    slot.item.req.prefix_checkpoint_pos > cached_len &&
		    slot.item.req.prefix_checkpoint_pos < prompt_len) {
			slot.ckpt_target = slot.item.req.prefix_checkpoint_pos;
		}
		slot.state          = SlotState::Prefilling;
		slot.prefill_t0     = SteadyClock::now();
		slot.prefill_timing = true;
		if (cached_len > 0u && slot.item.on_prefill_progress)
			slot.item.on_prefill_progress(cached_len, prompt_len, cached_len);
	}
	update_status_gauges(has_external_waiters);
}

int DualGpuEngine::ExecState::run_layer_split_handoff_between(ComputeBackend *src,
								  ComputeBackend *dst,
								  uint32_t n_tokens,
								  size_t payload_bytes,
								  uint32_t seq_tag,
								  double &handoff_us,
								  uint64_t &handoff_count,
								  std::string *err)
{
	const uint32_t dir = (src->kind() == BackendKind::Metal)
				     ? MACRDNA_METAL_DIR_METAL_TO_R9700
				     : MACRDNA_METAL_DIR_R9700_TO_METAL;

	const auto th0 = SteadyClock::now();
	struct macrdna_metal_ring_slot wslot{};
	int rc = macrdna_metal_ring_acquire_write(eng_.ring_, UINT64_MAX, &wslot);
	if (rc == 0 && payload_bytes > wslot.capacity)
		rc = -EINVAL;
	if (rc == 0)
		rc = src->write_hidden_to_shared(eng_.shared_, wslot.byte_offset, n_tokens, eng_.opts_.wire_f32);
	if (rc == 0)
		rc = src->sync();
	if (rc == 0) {
		/* Inkling 2 backends serialize Inkling2BoundaryState directly through
		 * info.cpu_ptr; pass 0 sync bytes so staged ring sync never copies
		 * mtl_buffer over cpu_ptr while keeping publish/acquire barriers. */
		const size_t sync_bytes = eng_.cfg_.is_inkling2() ? 0u : payload_bytes;
		rc = macrdna_metal_ring_publish(eng_.ring_, wslot.slot_index, sync_bytes, dir, seq_tag);
	}
	struct macrdna_metal_ring_slot rslot{};
	if (rc == 0)
		rc = macrdna_metal_ring_acquire_read(eng_.ring_, UINT64_MAX, &rslot);
	if (rc == 0)
		rc = dst->bind_thread();
	if (rc == 0)
		rc = dst->read_hidden_from_shared(eng_.shared_, rslot.byte_offset, n_tokens, eng_.opts_.wire_f32);
	if (rc == 0)
		rc = macrdna_metal_ring_release_read(eng_.ring_, rslot.slot_index);
	const auto th1 = SteadyClock::now();

	if (rc != 0) {
		eng_.sync_backends();
		(void)macrdna_metal_ring_reset(eng_.ring_);
		set_err(err, "batched layer-split ring handoff failed (" + std::to_string(rc) + ")");
		return rc;
	}
	handoff_us += elapsed_us(th0, th1);
	handoff_count++;
	return 0;
}

int DualGpuEngine::ExecState::run_layer_split_handoff(uint32_t n_tokens,
					       uint32_t seq_tag,
					       double &handoff_us,
					       uint64_t &handoff_count,
					       std::string *err)
{
	const size_t elem_bytes = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t n_bytes    = static_cast<size_t>(n_tokens) * eng_.cfg_.residual_dim() * elem_bytes;
	return run_layer_split_handoff_between(
		eng_.primary_.get(), eng_.secondary_.get(),
		n_tokens, n_bytes, seq_tag, handoff_us, handoff_count, err);
}

int DualGpuEngine::ExecState::run_inkling2_layer_split_step(const BatchItem *items,
								uint32_t slot_id,
								uint32_t pos,
								uint32_t n_tokens,
								const int32_t *token_ids,
								bool compute_logits,
								bool last_token_only,
								uint32_t seq_tag,
								const std::vector<uint32_t> &stat_slots,
								std::string *err,
								float *hidden_out,
								uint32_t compact_topk,
								bool *out_used_compact)
{
	const auto &segs = eng_.inkling2_segments_;
	if (segs.empty()) {
		set_err(err, "inkling2 layer-split segments are empty");
		return -EINVAL;
	}

	int rc = eng_.primary_->embed_tokens(token_ids, n_tokens);
	if (rc != 0)
		return rc;

	double h_us = 0.0;
	uint64_t h_cnt = 0u;

	for (size_t s = 0u; s < segs.size(); s++) {
		const Inkling2VisitSegment &seg = segs[s];
		ComputeBackend *owner = (seg.owner_gpu == 0u) ? eng_.primary_.get() : eng_.secondary_.get();
		rc = owner->bind_thread();
		if (rc == 0) {
			rc = items
				     ? owner->run_layer_range_batched(seg.visit_start, seg.visit_end, items, n_tokens)
				     : owner->run_layer_range_slot(seg.visit_start, seg.visit_end, slot_id, pos, n_tokens);
		}
		if (rc != 0)
			return rc;

		if (s + 1u < segs.size()) {
			ComputeBackend *next_owner =
				(segs[s + 1u].owner_gpu == 0u) ? eng_.primary_.get() : eng_.secondary_.get();
			const size_t payload_bytes = inkling2_boundary_payload_bytes(
				eng_.cfg_, seg.visit_end, n_tokens, eng_.opts_.wire_f32);
			rc = run_layer_split_handoff_between(
				owner, next_owner, n_tokens, payload_bytes,
				seq_tag + static_cast<uint32_t>(s), h_us, h_cnt, err);
			if (rc != 0)
				return rc;
		}
	}

	for (uint32_t sid : stat_slots) {
		slots_[sid]->stats.handoff_total_us += h_us;
		slots_[sid]->stats.handoff_count    += h_cnt;
	}

	ComputeBackend *final_owner =
		(segs.back().owner_gpu == 0u) ? eng_.primary_.get() : eng_.secondary_.get();
	rc = final_owner->bind_thread();
	if (rc == 0 && hidden_out)
		rc = final_owner->extract_last_hidden(n_tokens, hidden_out);
	else if (rc == 0 && compute_logits) {
		bool local_compact = false;
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
		const size_t need_floats  = static_cast<size_t>(out_tokens) * eng_.cfg_.vocab_size;
		rc = call_lm_head(final_owner, n_tokens, last_token_only,
				  out_used_compact ? compact_topk : 0u,
				  batch_logits_, need_floats, batch_compact_rows_, local_compact);
		if (out_used_compact)
			*out_used_compact = local_compact;
	}
	if (rc == 0)
		rc = final_owner->sync();
	return rc;
}

int DualGpuEngine::ExecState::run_expert_split_layers(const BatchItem *items,
					       uint32_t slot_id,
					       uint32_t pos,
					       uint32_t n_tokens,
					       const std::vector<uint32_t> &stat_slots,
					       std::string *err)
{
	ensure_expert_worker();
	const size_t elem_bytes  = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t io_bytes    = static_cast<size_t>(n_tokens) * eng_.cfg_.d_model * elem_bytes;
	const BackendKind pk = eng_.primary_->kind();
	const BackendKind sk = eng_.secondary_->kind();

	const uint32_t n_iters = eng_.cfg_.is_inkling2()
					 ? eng_.cfg_.inkling2.n_visits(eng_.cfg_.n_layers)
					 : eng_.cfg_.n_layers;
	for (uint32_t l = 0u; l < n_iters; l++) {
		uint32_t remote_active = 0u;
		int lrc = items
			  ? eng_.primary_->run_layer_split_moe_begin_batched(
				    l, items, n_tokens, 0u, eng_.resolved_hip_experts_,
				    eng_.shared_, eng_.expert_in_offset_, eng_.expert_route_offset_,
				    eng_.opts_.wire_f32, &remote_active)
			  : eng_.primary_->run_layer_split_moe_begin_slot(
				    l, slot_id, pos, n_tokens, 0u, eng_.resolved_hip_experts_,
				    eng_.shared_, eng_.expert_in_offset_, eng_.expert_route_offset_,
				    eng_.opts_.wire_f32, &remote_active);
		if (lrc != 0) {
			set_err(err, items ? "batched expert-split decode begin failed"
					   : "batched expert-split prefill begin failed");
			return lrc;
		}
		if (remote_active > 0u) {
			lrc = eng_.primary_->sync();
			if (lrc == 0)
				lrc = sync_shared_direction(eng_.shared_, pk, sk,
							    eng_.expert_in_offset_, io_bytes);
			if (lrc != 0)
				return lrc;
			/* Route metadata (MoeRouteHeader + IDs + weights) is always CPU-written
			 * and CPU-read; publish CPU stores rather than syncing mtl_buffer over
			 * cpu_ptr (which would corrupt routes under --force-staged). */
			macrdna_metal_barrier_publish();

			const auto th0 = SteadyClock::now();
			uint64_t my_gen = 0u;
			{
				std::lock_guard<std::mutex> lk(ew_mu_);
				ew_layer_    = l;
				ew_n_tokens_ = n_tokens;
				ew_rc_       = 0;
				my_gen       = ++ew_req_gen_;
			}
			ew_cv_req_.notify_one();

			int local_rc = eng_.primary_->run_layer_split_moe_local(l, n_tokens);
			int remote_rc = 0;
			{
				std::unique_lock<std::mutex> lk(ew_mu_);
				ew_cv_done_.wait(lk, [&]() { return ew_done_gen_ == my_gen; });
				remote_rc = ew_rc_;
			}
			const auto th1 = SteadyClock::now();
			const double h_us = elapsed_us(th0, th1);
			for (uint32_t sid : stat_slots) {
				slots_[sid]->stats.handoff_total_us += h_us;
				slots_[sid]->stats.handoff_count++;
				slots_[sid]->stats.expert_split_active_layers++;
			}

			if (local_rc != 0)
				return local_rc;
			if (remote_rc != 0)
				return remote_rc;
			lrc = sync_shared_direction(eng_.shared_, sk, pk, eng_.expert_out_offset_, io_bytes);
			if (lrc != 0)
				return lrc;
		} else {
			lrc = eng_.primary_->run_layer_split_moe_local(l, n_tokens);
			for (uint32_t sid : stat_slots)
				slots_[sid]->stats.expert_split_skip_layers++;
			if (lrc != 0)
				return lrc;
		}
		lrc = eng_.primary_->run_layer_split_moe_finish(
			l, n_tokens, eng_.shared_, eng_.expert_out_offset_,
			remote_active > 0u, eng_.opts_.wire_f32);
		if (lrc != 0)
			return lrc;
	}
	return 0;
}

int DualGpuEngine::ExecState::run_mtp_prefill_chunk(SlotCtx &slot, uint32_t p, uint32_t n)
{
	const auto &prompt_ids = slot.item.req.prompt_ids;
	ComputeBackend *draft = eng_.draft_backend();
	struct macrdna_metal_buf_info pf_info{};
	int rc = macrdna_metal_buf_get_info(eng_.shared_, &pf_info);
	if (rc == 0 && !pf_info.cpu_ptr)
		rc = -EIO;
	const size_t elem_bytes  = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t h_row_bytes = static_cast<size_t>(eng_.cfg_.mtp_hidden_dim()) * elem_bytes;
	const size_t dst_off     = slot.mtp_has_prev_h ? h_row_bytes : 0u;
	if (rc == 0)
		rc = eng_.primary_->export_mtp_hidden(eng_.shared_, dst_off, n, eng_.opts_.wire_f32);
	if (rc == 0)
		rc = eng_.primary_->sync();
	if (rc == 0)
		rc = sync_shared_direction(eng_.shared_, eng_.primary_->kind(),
					   draft->kind(),
					   dst_off, static_cast<size_t>(n) * h_row_bytes);
	if (rc == 0) {
		const uint32_t mtp_n = slot.mtp_has_prev_h ? n : (n > 1u ? (n - 1u) : 0u);
		if (mtp_n > 0u) {
			const uint32_t mtp_pos  = slot.mtp_has_prev_h ? (p - 1u) : p;
			const int32_t *mtp_toks = slot.mtp_has_prev_h
						  ? (prompt_ids.data() + p)
						  : (prompt_ids.data() + p + 1u);
			rc = draft->bind_thread();
			if (rc == 0)
				rc = draft->run_mtp_step(
					mtp_toks, mtp_pos, mtp_n,
					eng_.shared_, 0u, eng_.opts_.wire_f32,
					nullptr);
			if (rc == 0)
				rc = draft->sync();
		}
	}
	if (rc != 0)
		return rc;

	const size_t last_row_off = dst_off + static_cast<size_t>(n - 1u) * h_row_bytes;
	if (last_row_off > 0u) {
		if (eng_.primary_->kind() == BackendKind::Metal &&
		    draft->kind() == BackendKind::Metal &&
		    !pf_info.is_zero_copy) {
			rc = macrdna_metal_buf_sync_to_r9700(eng_.shared_, last_row_off, h_row_bytes);
		}
		if (rc == 0) {
			std::memmove(pf_info.cpu_ptr,
				     static_cast<const uint8_t *>(pf_info.cpu_ptr) + last_row_off,
				     h_row_bytes);
			rc = sync_shared_direction(eng_.shared_, BackendKind::Cpu,
						   draft->kind(),
						   0u, h_row_bytes);
		}
	}
	if (rc == 0) {
		slot.mtp_has_prev_h   = true;
		slot.cur_mtp_h_offset = 0u;
	}
	return rc;
}

void DualGpuEngine::ExecState::arm_solo_spec_slot0(SlotCtx &slot)
{
	const bool is_external = (eng_.opts_.draft_mode == DraftMode::External);
	AdaptiveDraftConfig acfg = eng_.opts_.adaptive_draft;
	acfg.max_k = std::min<uint32_t>(acfg.max_k, eng_.opts_.draft_tokens);
	slot.adaptive_ctrl.configure(acfg);
	slot.adaptive_ctrl.set_cost_curve(eng_.spec_hold_cost_curve_);
	slot.adaptive_ctrl.reset(eng_.opts_.draft_tokens);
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
		slot.stats.spec_zero_replay = slot.target_zero_replay && slot.draft_zero_replay;
	} else {
		slot.stats.spec_zero_replay = slot.target_zero_replay;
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

	const auto &prompt_ids = prefix_keys(slot.item.req);
	const bool is_hybrid = is_slot_hybrid(/*solo_spec=*/false);
	const bool isolate =
		(slot.item.req.scope_plan && slot.item.req.scope_plan->isolates_prefix_cache());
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
				rc = sync_shared_direction(eng_.shared_, eng_.secondary_->kind(),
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

int DualGpuEngine::ExecState::run_layer_split_solo_prefill(SlotCtx &slot,
							   uint32_t seg_start,
							   uint32_t seg_end,
							   bool compute_logits,
							   bool &cancelled_out,
							   std::string *err,
							   const scope::ScopePlan *scope_plan,
							   scope::ScopeStepCapture *scope_cap)
{
	cancelled_out = false;
	if (const int rb_rc = discard_solo_spec_pipe_or_abort_owner(&slot.id, 1u, err); rb_rc != 0)
		return rb_rc;
	scope::ScopeStepCapture cap_primary;
	scope::ScopeStepCapture cap_secondary;
	const bool do_scope_cap = (scope_plan != nullptr && scope_cap != nullptr && compute_logits);
	const auto &prompt_ids     = slot.item.req.prompt_ids;
	const bool is_ink2          = eng_.cfg_.is_inkling2();
	const uint32_t v0_start     = is_ink2 ? eng_.inkling2_segments_[0].visit_start : 0u;
	const uint32_t v0_end       = is_ink2 ? eng_.inkling2_segments_[0].visit_end : eng_.resolved_split_layer_;
	const uint32_t v1_start     = is_ink2 ? eng_.inkling2_segments_[1].visit_start : eng_.resolved_split_layer_;
	const uint32_t v1_end       = is_ink2 ? eng_.inkling2_segments_[1].visit_end : eng_.cfg_.n_layers;
	const uint32_t chunk        = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	const uint32_t seg_len      = seg_end - seg_start;
	const uint32_t n_chunks     = (seg_len + chunk - 1u) / chunk;
	const size_t elem_bytes     = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t res_dim        = eng_.cfg_.residual_dim();
	const uint32_t dir          = (eng_.primary_->kind() == BackendKind::Metal)
					      ? MACRDNA_METAL_DIR_METAL_TO_R9700
					      : MACRDNA_METAL_DIR_R9700_TO_METAL;
	std::atomic<bool> failed{false};
	int prod_rc = 0;
	int cons_rc = 0;
	uint64_t prod_handoffs = 0u;
	std::vector<TimeInterval> prod_intervals;
	std::vector<TimeInterval> cons_intervals;
	prod_intervals.reserve(n_chunks);
	cons_intervals.reserve(n_chunks);

	std::thread producer([&]() {
		int rc = eng_.primary_->bind_thread();
		if (rc != 0) {
			prod_rc = rc;
			failed.store(true, std::memory_order_release);
			return;
		}
		for (uint32_t c = 0u; c < n_chunks; c++) {
			if (failed.load(std::memory_order_acquire) || is_cancelled_any(slot.item.req)) {
				if (is_cancelled_any(slot.item.req)) {
					prod_rc = -ECANCELED;
					failed.store(true, std::memory_order_release);
				}
				return;
			}
			const uint32_t p = seg_start + c * chunk;
			const uint32_t n = std::min(chunk, seg_end - p);
			rc = 0;
			const bool cap_this  = do_scope_cap && (c + 1u == n_chunks);
			const bool bind_this = cap_this || (scope_plan && scope_plan->has_intervention());
			ScopedBackendScope p_scope_guard(bind_this ? eng_.primary_.get() : nullptr,
							 scope_plan, cap_this ? &cap_primary : nullptr);
			if (eng_.cfg_.needs_ple_tokens() &&
			    !(scope_plan && scope_plan->disable_lookup))
				rc = eng_.primary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
			if (rc == 0)
				rc = eng_.primary_->embed_tokens(prompt_ids.data() + p, n);
			if (rc == 0)
				rc = eng_.primary_->run_layer_range_slot(v0_start, v0_end, slot.id, p, n);
			if (rc == 0)
				rc = eng_.primary_->sync();
			if (rc != 0) {
				prod_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}

			struct macrdna_metal_ring_slot rslot{};
			rc = ring_acquire_write_cancelable(eng_.ring_, failed, &rslot);
			if (rc != 0) {
				if (prod_rc == 0 && rc != -ECANCELED)
					prod_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}

			const auto th0 = SteadyClock::now();
			const size_t payload = is_ink2
						       ? inkling2_boundary_payload_bytes(
								 eng_.cfg_, v0_end, n, eng_.opts_.wire_f32)
						       : (static_cast<size_t>(n) * res_dim * elem_bytes);
			if (payload > rslot.capacity)
				rc = -EINVAL;
			if (rc == 0)
				rc = eng_.primary_->write_hidden_to_shared(eng_.shared_, rslot.byte_offset, n,
									   eng_.opts_.wire_f32);
			if (rc == 0)
				rc = eng_.primary_->sync();
			if (rc == 0) {
				const uint64_t tag = (static_cast<uint64_t>(p) << 32) |
						     static_cast<uint64_t>(n);
				const size_t sync_bytes = is_ink2 ? 0u : payload;
				rc = macrdna_metal_ring_publish(eng_.ring_, rslot.slot_index, sync_bytes, dir, tag);
			}
			const auto th1 = SteadyClock::now();
			prod_intervals.emplace_back(th0, th1);
			prod_handoffs++;

			if (rc != 0) {
				prod_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}
		}
	});

	std::thread consumer([&]() {
		int rc = eng_.secondary_->bind_thread();
		if (rc != 0) {
			cons_rc = rc;
			failed.store(true, std::memory_order_release);
			return;
		}
		for (uint32_t c = 0u; c < n_chunks; c++) {
			struct macrdna_metal_ring_slot rslot{};
			rc = ring_acquire_read_cancelable(eng_.ring_, failed, &rslot);
			if (rc != 0) {
				if (cons_rc == 0 && rc != -ECANCELED)
					cons_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}

			const uint32_t p = static_cast<uint32_t>(rslot.tag >> 32);
			const uint32_t n = static_cast<uint32_t>(rslot.tag & 0xFFFFFFFFu);

			const auto th0 = SteadyClock::now();
			rc = eng_.secondary_->read_hidden_from_shared(eng_.shared_, rslot.byte_offset, n,
								      eng_.opts_.wire_f32);
			if (rc == 0)
				rc = eng_.secondary_->sync();
			const auto th1 = SteadyClock::now();
			cons_intervals.emplace_back(th0, th1);

			int rel_rc = macrdna_metal_ring_release_read(eng_.ring_, rslot.slot_index);
			if (rc == 0 && rel_rc != 0)
				rc = rel_rc;

			const bool cap_this  = do_scope_cap && (c + 1u == n_chunks);
			const bool bind_this = cap_this || (scope_plan && scope_plan->has_intervention());
			ScopedBackendScope s_scope_guard(bind_this ? eng_.secondary_.get() : nullptr,
							 scope_plan, cap_this ? &cap_secondary : nullptr);
			if (rc == 0 && eng_.cfg_.needs_ple_tokens() &&
			    !(scope_plan && scope_plan->disable_lookup))
				rc = eng_.secondary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
			if (rc == 0)
				rc = eng_.secondary_->run_layer_range_slot(v1_start, v1_end, slot.id, p, n);
			if (rc == 0 && compute_logits && c + 1u == n_chunks)
				rc = eng_.secondary_->final_norm_and_lm_head(n, true, batch_logits_.data());
			if (rc == 0)
				rc = eng_.secondary_->sync();
			if (rc != 0) {
				cons_rc = rc;
				failed.store(true, std::memory_order_release);
				return;
			}
		}
	});

	producer.join();
	consumer.join();
	if (do_scope_cap && !failed.load(std::memory_order_acquire) && prod_rc == 0 && cons_rc == 0) {
		merge_split_step_captures(cap_primary, cap_secondary, v0_start, v0_end, v1_start, v1_end,
					  eng_.cfg_, *scope_cap);
	}

	if (is_cancelled_any(slot.item.req)) {
		eng_.sync_backends();
		(void)macrdna_metal_ring_reset(eng_.ring_);
		cancelled_out = true;
		return 0;
	}
	if (failed.load(std::memory_order_acquire) || prod_rc != 0 || cons_rc != 0) {
		eng_.sync_backends();
		(void)macrdna_metal_ring_reset(eng_.ring_);
		int rc = prod_rc != 0 ? prod_rc : (cons_rc != 0 ? cons_rc : -EIO);
		set_err(err, "layer-split pipelined prefill failed (" + std::to_string(rc) + ")");
		return rc;
	}

	prod_intervals.insert(prod_intervals.end(), cons_intervals.begin(), cons_intervals.end());
	slot.stats.handoff_total_us += merged_intervals_us(std::move(prod_intervals));
	slot.stats.handoff_count    += prod_handoffs;
	return 0;
}

int DualGpuEngine::ExecState::run_spec_ext_solo_prefill(SlotCtx &slot,
							uint32_t seg_start,
							uint32_t seg_end,
							bool compute_logits,
							bool &cancelled_out,
							std::string *err)
{
	cancelled_out = false;
	const auto &prompt_ids = slot.item.req.prompt_ids;
	const uint32_t chunk   = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	int target_rc = 0;
	int draft_rc  = 0;

	std::thread t_target([&]() {
		int rc = eng_.primary_->bind_thread();
		if (rc != 0) {
			target_rc = rc;
			return;
		}
		uint32_t last_n = 0u;
		rc = prefill_chunks_slot0(eng_.primary_.get(), eng_.cfg_, chunk, prompt_ids,
					  seg_start, seg_end, 0u, eng_.cfg_.n_layers, last_n,
					  slot.item.req.cancel_flag, cancel_all_flag_);
		if (rc != 0) {
			target_rc = rc;
			return;
		}
		if (compute_logits)
			rc = eng_.primary_->final_norm_and_lm_head(last_n, true, batch_logits_.data());
		if (rc == 0)
			rc = eng_.primary_->sync();
		target_rc = rc;
	});

	std::thread t_draft([&]() {
		int rc = eng_.secondary_->bind_thread();
		if (rc != 0) {
			draft_rc = rc;
			return;
		}
		uint32_t last_n = 0u;
		rc = prefill_chunks_slot0(eng_.secondary_.get(), eng_.draft_cfg_, chunk, prompt_ids,
					  seg_start, seg_end, 0u, eng_.draft_cfg_.n_layers, last_n,
					  slot.item.req.cancel_flag, cancel_all_flag_);
		if (rc != 0) {
			draft_rc = rc;
			return;
		}
		draft_rc = eng_.secondary_->sync();
	});

	t_target.join();
	t_draft.join();

	if (is_cancelled_any(slot.item.req) || target_rc == -ECANCELED || draft_rc == -ECANCELED) {
		cancelled_out = true;
		return 0;
	}
	if (target_rc != 0 || draft_rc != 0) {
		int rc = (target_rc != 0) ? target_rc : draft_rc;
		set_err(err, "speculative parallel prefill failed (" + std::to_string(rc) + ")");
		return rc;
	}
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
	const int32_t delta = slot.item.vision ? slot.item.vision->mrope_delta : 0;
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
	if (const int rb_rc = discard_solo_spec_pipe_or_abort_owner(&slot.id, 1u, err); rb_rc != 0)
		return rb_rc;
	const auto &prompt_ids = slot.item.req.prompt_ids;
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());

	/*
	 * If this slot has not prefilled any tokens yet, retry prefix/CoW lookup
	 * right before compute so simultaneous requests immediately share full
	 * blocks committed by earlier slots in the same batch.
	 */
	if (!is_disagg_mode() && slot.prompt_pos == 0u) {
		const uint32_t late_cached = try_restore_slot_prefix(
			slot, slot.speculative_eligible, /*record_miss=*/true);
		if (late_cached > 0u) {
			slot.stats.prefill_tokens_computed = prompt_len - late_cached;
			slot.prompt_pos = late_cached;
			slot.pos        = late_cached;
			const auto &keys = prefix_keys(slot.item.req);
			slot.processed.assign(keys.begin(), keys.begin() + late_cached);
			feed_copy_history(slot, slot.item.req.prompt_ids.data(), late_cached);
			if (slot.ckpt_target <= late_cached)
				slot.ckpt_target = 0u;
			if (slot.item.on_prefill_progress)
				slot.item.on_prefill_progress(late_cached, prompt_len, late_cached);
		}
	}

	{
		const bool pri = !is_disagg_mode();
		const bool sec = is_disagg_mode() || (eng_.opts_.mode == ExecMode::LayerSplit) ||
		                 (eng_.opts_.mode == ExecMode::ExpertSplit);
		int lrc = apply_loras_for_step(slot.item.resolved_loras, pri, sec, err);
		if (lrc != 0)
			return lrc;
	}
	apply_slot_mrope_delta(slot);
	const PreparedVision *pv = slot.item.vision.get();

	const uint32_t p = slot.prompt_pos;
	if (!slot.checkpoint_saved && slot.ckpt_target > p && pv && !pv->bidir_spans.empty()) {
		slot.ckpt_target =
			snap_prefix_to_bidir_boundary(pv, slot.ckpt_target, /*block_align=*/false);
		if (slot.ckpt_target <= p)
			slot.ckpt_target = 0u;
	}
	const uint32_t target_end =
		(!slot.checkpoint_saved && slot.ckpt_target > p) ? slot.ckpt_target : prompt_len;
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
		n = align_chunk_for_bidir_spans(pv, p, n, target_end, max_scratch_chunk);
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

	const uint32_t pf_compact_topk = is_last_chunk
					       ? compact_topk_needed(slot.item.req, slot.samp, slot.eff_opts,
								     eng_.opts_.head_screen, eng_.opts_.dump_logits)
					       : 0u;
	bool pf_used_compact = false;
	if (pf_compact_topk == 0u || use_ls_solo_pipe || use_spec_ext_solo)
		batch_logits_.resize(V);
	bool cancelled_mid_prefill = false;
	int rc = 0;

	const bool want_pf_intervene =
		(slot.item.req.scope_plan && slot.item.req.scope_plan->has_intervention());
	const bool want_pf_capture =
		(is_last_chunk && slot.item.on_scope_token && slot.item.req.scope_plan &&
		 slot.item.req.scope_plan->active());
	const scope::ScopePlan *pf_scope_plan =
		(want_pf_capture || want_pf_intervene) ? slot.item.req.scope_plan.get() : nullptr;
	const bool pf_skip_ple = (pf_scope_plan && pf_scope_plan->disable_lookup);
	scope::ScopeStepCapture pf_scope_cap;
	scope::ScopeStepCapture *pf_scope_cap_ptr = want_pf_capture ? &pf_scope_cap : nullptr;

	if (use_pd_local) {
		slot.pd_prefix_entry.reset();
		rc = eng_.secondary_->bind_thread();
		if (rc == 0) {
			ScopedBackendScope s_scope(eng_.secondary_.get(), pf_scope_plan,
			                           pf_scope_cap_ptr);
			if (eng_.cfg_.needs_ple_tokens() && !pf_skip_ple)
				rc = eng_.secondary_->set_ple_tokens_slot(
					slot.id, prompt_ids.data() + p, p, n);
			if (rc == 0)
				rc = eng_.secondary_->embed_tokens(prompt_ids.data() + p, n);
			if (rc == 0 && pv)
				rc = vision_stage_chunk(eng_.secondary_.get(), *pv, p, n, /*inject=*/true);
			if (rc == 0)
				rc = eng_.secondary_->run_layer_range_slot(0u, eng_.cfg_.n_layers,
				                                           slot.id, p, n);
			if (rc == 0 && is_last_chunk)
				rc = call_lm_head(eng_.secondary_.get(), n, true, pf_compact_topk,
				                  batch_logits_, V, batch_compact_rows_,
				                  pf_used_compact);
			if (rc == 0)
				rc = eng_.secondary_->sync();
		}
	} else if (use_ls_solo_pipe) {
		rc = run_layer_split_solo_prefill(slot, p, target_end, is_last_chunk,
						  cancelled_mid_prefill, err, pf_scope_plan, pf_scope_cap_ptr);
	} else if (use_spec_ext_solo) {
		rc = run_spec_ext_solo_prefill(slot, p, target_end, is_last_chunk,
					       cancelled_mid_prefill, err);
	} else {
		rc = eng_.primary_->bind_thread();
		if (rc != 0) {
			set_err(err, "prefill primary bind_thread failed");
			return rc;
		}

		switch (eng_.opts_.mode) {
		case ExecMode::SingleCpu:
		case ExecMode::SingleMetal:
		case ExecMode::SingleHip:
		case ExecMode::SingleCuda: {
			ScopedBackendScope p_scope(eng_.primary_.get(), pf_scope_plan, pf_scope_cap_ptr);
			if (eng_.cfg_.needs_ple_tokens() && !pf_skip_ple)
				rc = eng_.primary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
			if (rc == 0)
				rc = eng_.primary_->embed_tokens(prompt_ids.data() + p, n);
			if (rc == 0 && pv)
				rc = vision_stage_chunk(eng_.primary_.get(), *pv, p, n, /*inject=*/true);
			if (rc == 0)
				rc = eng_.primary_->run_layer_range_slot(0u, eng_.cfg_.n_layers, slot.id, p, n);
			if (rc == 0 && is_last_chunk)
				rc = call_lm_head(eng_.primary_.get(), n, true, pf_compact_topk,
						  batch_logits_, V, batch_compact_rows_, pf_used_compact);
			if (rc == 0)
				rc = eng_.primary_->sync();
			break;
		}

		case ExecMode::LayerSplit: {
			ScopedBackendScope p_scope(eng_.primary_.get(), pf_scope_plan, pf_scope_cap_ptr);
			ScopedBackendScope s_scope(eng_.secondary_.get(), pf_scope_plan, pf_scope_cap_ptr);
			if (eng_.cfg_.is_inkling2()) {
				rc = run_inkling2_layer_split_step(
					nullptr, slot.id, p, n, prompt_ids.data() + p,
					is_last_chunk, true, p, {slot.id}, err,
					nullptr, pf_compact_topk, &pf_used_compact);
				break;
			}
			if (eng_.cfg_.needs_ple_tokens() && !pf_skip_ple)
				rc = eng_.primary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
			if (rc == 0)
				rc = eng_.primary_->embed_tokens(prompt_ids.data() + p, n);
			if (rc == 0 && pv)
				rc = vision_stage_chunk(eng_.primary_.get(), *pv, p, n, /*inject=*/true,
							0u, eng_.resolved_split_layer_);
			if (rc == 0)
				rc = eng_.primary_->run_layer_range_slot(0u, eng_.resolved_split_layer_, slot.id, p, n);
			if (rc == 0)
				rc = run_layer_split_handoff(n, p, slot.stats.handoff_total_us,
							     slot.stats.handoff_count, err);
			if (rc == 0 && eng_.cfg_.needs_ple_tokens() && !pf_skip_ple)
				rc = eng_.secondary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
			if (rc == 0 && pv)
				rc = vision_stage_chunk(eng_.secondary_.get(), *pv, p, n, /*inject=*/false,
							eng_.resolved_split_layer_, eng_.cfg_.n_layers);
			if (rc == 0)
				rc = eng_.secondary_->run_layer_range_slot(
					eng_.resolved_split_layer_, eng_.cfg_.n_layers, slot.id, p, n);
			if (rc == 0 && is_last_chunk)
				rc = call_lm_head(eng_.secondary_.get(), n, true, pf_compact_topk,
						  batch_logits_, V, batch_compact_rows_, pf_used_compact);
			if (rc == 0)
				rc = eng_.secondary_->sync();
			break;
		}

		case ExecMode::ExpertSplit: {
			ScopedBackendScope p_scope(eng_.primary_.get(), pf_scope_plan, pf_scope_cap_ptr);
			if (eng_.cfg_.needs_ple_tokens() && !pf_skip_ple)
				rc = eng_.primary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
			if (rc == 0)
				rc = eng_.primary_->embed_tokens(prompt_ids.data() + p, n);
			if (rc == 0 && pv)
				rc = vision_stage_chunk(eng_.primary_.get(), *pv, p, n, /*inject=*/true);
			if (rc == 0)
				rc = run_expert_split_layers(nullptr, slot.id, p, n, {slot.id}, err);
			if (rc == 0 && is_last_chunk)
				rc = call_lm_head(eng_.primary_.get(), n, true, pf_compact_topk,
						  batch_logits_, V, batch_compact_rows_, pf_used_compact);
			if (rc == 0)
				rc = eng_.primary_->sync();
			break;
		}

		case ExecMode::Speculative: {
			ScopedBackendScope p_scope(eng_.primary_.get(), pf_scope_plan, pf_scope_cap_ptr);
			if (eng_.cfg_.needs_ple_tokens() && !pf_skip_ple)
				rc = eng_.primary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
			if (rc == 0)
				rc = eng_.primary_->embed_tokens(prompt_ids.data() + p, n);
			if (rc == 0 && pv)
				rc = vision_stage_chunk(eng_.primary_.get(), *pv, p, n, /*inject=*/true);
			if (rc == 0)
				rc = eng_.primary_->run_layer_range_slot(0u, eng_.cfg_.n_layers, slot.id, p, n);
			if (rc == 0 && is_last_chunk)
				rc = call_lm_head(eng_.primary_.get(), n, true, pf_compact_topk,
						  batch_logits_, V, batch_compact_rows_, pf_used_compact);

			if (rc == 0 && slot.speculative_eligible && slot.id == 0u && is_mtp) {
				rc = run_mtp_prefill_chunk(slot, p, n);
			} else if (rc == 0 && slot.speculative_eligible && slot.id == 0u && is_external &&
				   eng_.secondary_) {
				/* External draft prefill for same chunk on slot 0 */
				rc = eng_.primary_->sync();
				if (rc == 0)
					rc = eng_.secondary_->bind_thread();
				if (rc == 0 && eng_.draft_cfg_.needs_ple_tokens())
					rc = eng_.secondary_->set_ple_tokens_slot(0u, prompt_ids.data() + p, p, n);
				if (rc == 0)
					rc = eng_.secondary_->embed_tokens(prompt_ids.data() + p, n);
				if (rc == 0)
					rc = eng_.secondary_->run_layer_range_slot(0u, eng_.draft_cfg_.n_layers, 0u, p, n);
				if (rc == 0)
					rc = eng_.secondary_->sync();
			} else if (rc == 0) {
				rc = eng_.primary_->sync();
				/* The slot-0 forward staged one tap row per prompt token: they become the drafter's context. */
				if (rc == 0 && slot.dflash2_taps) {
					const int trc = eng_.primary_->commit_dflash2_taps(n);
					if (trc != 0) {
						std::fprintf(stderr,
							     "cinder: DFlash2 tap commit failed during prefill (%d); "
							     "decoding this request without speculation\n",
							     trc);
						transition_slot0_from_spec(slot);
					}
				} else if (rc == 0 && slot.eagle3_taps) {
					const int trc = eng_.primary_->commit_eagle3_taps(
						prompt_ids.data() + p, n);
					if (trc != 0) {
						std::fprintf(stderr,
						             "cinder: EAGLE-3 tap commit failed "
						             "during prefill (%d); "
						             "decoding this request without "
						             "speculation\n",
						             trc);
						transition_slot0_from_spec(slot);
					}
				}
			}
			break;
		}

		default:
			set_err(err, "unsupported ExecMode in prefill");
			return -EINVAL;
		}
	}

	if (cancelled_mid_prefill) {
		slot.stats.cancelled = true;
		finish_slot(slot.id, 0, "");
		return 0;
	}
	if (rc != 0) {
		if (err && err->empty())
			set_err(err, "prefill chunk failed (" + std::to_string(rc) + ")");
		return rc;
	}

	const auto &chunk_keys = prefix_keys(slot.item.req);
	slot.processed.insert(slot.processed.end(),
			      chunk_keys.begin() + p,
			      chunk_keys.begin() + p + n);
	slot.prompt_pos += n;
	slot.pos        += n;
	feed_copy_history(slot, prompt_ids.data() + p, n);
	if (slot.item.on_scope_prefill)
		slot.item.on_scope_prefill(slot.pos);
	if (slot.item.on_prefill_progress)
		slot.item.on_prefill_progress(slot.pos, static_cast<uint32_t>(prompt_ids.size()),
		                              slot.stats.cached_prompt_tokens);

	/* Seal all completed 16-token blocks for immediate in-VRAM CoW prefix sharing */
	commit_slot_kv_blocks(slot.id, slot.processed.data(), p, n,
			      slot.speculative_eligible && slot.id == 0u && is_external);

	if (!slot.checkpoint_saved && slot.ckpt_target > 0u && slot.prompt_pos == slot.ckpt_target) {
		save_slot_checkpoint(slot, slot.ckpt_target, slot.speculative_eligible, slot.cur_mtp_h_offset);
		slot.checkpoint_saved = true;
	}

	if (!is_last_chunk)
		return 0;

	/* Prompt finished: record prefill_ms, sample first token, enter Decoding or finish */
	slot.stats.prefill_ms = elapsed_ms(slot.prefill_t0, SteadyClock::now());
	slot.prefill_timing   = false;
	if (eng_.opts_.dump_logits)
		slot.stats.last_logits.assign(batch_logits_.begin(), batch_logits_.begin() + V);

	if (slot.item.req.max_tokens == 0u) {
		save_slot_checkpoint(slot, slot.pos, slot.speculative_eligible, slot.cur_mtp_h_offset);
		finish_slot(slot.id, 0, "");
		return 0;
	}

	eng_.refresh_kv_pool_stats();
	TokenLogprob first_lp;
	const bool first_wants_lp    = slot.item.req.include_logprobs && slot.item.on_logprob;
	const bool first_wants_scope = static_cast<bool>(slot.item.on_scope_token) &&
				       slot.item.req.scope_plan &&
				       ((slot.item.req.scope_plan->flags & scope::kScopeCaptureTokenStats) != 0u);
	const bool first_need_lp     = first_wants_lp || first_wants_scope;
	const int32_t first_tok = pf_used_compact
					  ? sample_compact_row(batch_compact_rows_[0], slot.eff_opts, slot.rng)
					  : sample_request_token(batch_logits_.data(), V, slot.item.req, slot.samp,
								 slot.eff_opts, slot.rng,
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
	slot.cur_tok = first_tok;
	feed_copy_history(slot, &first_tok, 1u);
	if (slot.pred_cursor.initialized())
		slot.pred_cursor.on_standard_token(first_tok, slot.stats.generated_ids);

	if (should_stop_slot(slot, first_tok, /*check_context=*/true)) {
		if (is_req_cancelled(slot.item.req))
			slot.stats.cancelled = true;
		else if (!slot.stats.stopped_by_sequence)
			save_slot_checkpoint(slot, slot.pos, slot.speculative_eligible, slot.cur_mtp_h_offset);
		finish_slot(slot.id, 0, "");
		return 0;
	}

	if (slot.speculative_eligible && slot.id == 0u && eng_.opts_.mode == ExecMode::Speculative)
		arm_solo_spec_slot0(slot);

	slot.state         = SlotState::Decoding;
	slot.decode_t0     = SteadyClock::now();
	slot.decode_timing = true;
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
	const bool is_mtp            = (eng_.opts_.draft_mode == DraftMode::Mtp);
	const bool is_external       = (eng_.opts_.draft_mode == DraftMode::External);
	ComputeBackend *draft        = eng_.draft_backend();
	const bool target_has_rec    = has_recurrent_state(eng_.cfg_);
	const bool draft_has_rec     = is_external && has_recurrent_state(eng_.draft_cfg_);
	const uint32_t accepted_len  = commit_idx + 1u;
	const size_t elem_bytes      = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t h_row_bytes     = static_cast<size_t>(eng_.cfg_.mtp_hidden_dim()) * elem_bytes;
	int rc = 0;

	/*
	 * DFlash2: the verify pass staged one tap row per verify token. Promote exactly the accepted rows to drafter
	 * context before any target replay below stages new rows over them.
	 */
	/*
	 * Defer transition_slot0_from_spec() until after target recurrent state sync below so zero-replay history
	 * commit still runs on the active slot before disabling speculation.
	 */
	bool dflash2_tap_commit_failed = false;
	int  dflash2_tap_commit_rc     = 0;
	if (slot.dflash2_taps && !done) {
		dflash2_tap_commit_rc = eng_.primary_->bind_thread();
		if (dflash2_tap_commit_rc == 0)
			dflash2_tap_commit_rc = eng_.primary_->commit_dflash2_taps(accepted_len);
		if (dflash2_tap_commit_rc != 0)
			dflash2_tap_commit_failed = true;
	}
	bool eagle3_tap_commit_failed = false;
	int eagle3_tap_commit_rc = 0;
	if (slot.eagle3_taps && !done) {
		eagle3_tap_commit_rc = eng_.primary_->bind_thread();
		if (eagle3_tap_commit_rc == 0)
			eagle3_tap_commit_rc = eng_.primary_->commit_eagle3_taps(
				verify_tokens.data(), accepted_len);
		if (eagle3_tap_commit_rc != 0)
			eagle3_tap_commit_failed = true;
	}

	if (is_mtp) {
		const auto th0 = SteadyClock::now();
		rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->export_mtp_hidden(eng_.shared_, 0u, K + 1u, eng_.opts_.wire_f32);
		if (rc == 0)
			rc = eng_.primary_->sync();
		if (rc == 0)
			rc = sync_shared_direction(eng_.shared_, eng_.primary_->kind(), draft->kind(),
						   0u, static_cast<size_t>(K + 1u) * h_row_bytes);
		const auto th1 = SteadyClock::now();
		slot.stats.handoff_total_us += elapsed_us(th0, th1);
		slot.stats.handoff_count++;
		if (rc != 0) {
			set_err(err, "speculative MTP export_mtp_hidden failed");
			return rc;
		}
		slot.cur_mtp_h_offset = static_cast<size_t>(commit_idx) * h_row_bytes;
		slot.mtp_has_prev_h   = true;

		/*
		 * Refresh MTP KV slots [slot.pos .. slot.pos + commit_idx - 1] with
		 * verified trunk hidden states (fixes n_accepted == K hole and chained drift).
		 */
		if (commit_idx > 0u) {
			rc = draft->bind_thread();
			if (rc == 0) {
				rc = draft->run_mtp_step(
					verify_tokens.data() + 1u, slot.pos, commit_idx,
					eng_.shared_, 0u, eng_.opts_.wire_f32, nullptr);
			}
			if (rc == 0)
				rc = draft->sync();
			if (rc != 0) {
				set_err(err, "speculative MTP KV refresh failed (" + std::to_string(rc) + ")");
				return rc;
			}
		}
	}

	rc = eng_.primary_->bind_thread();
	if (rc == 0) {
		if (slot.target_zero_replay) {
			rc = eng_.primary_->commit_recurrent_slot(commit_idx);
		} else if (commit_idx < K && target_has_rec) {
			rc = eng_.primary_->rollback_recurrent_state();
			if (rc == 0 && eng_.cfg_.needs_ple_tokens())
				rc = eng_.primary_->set_ple_tokens(verify_tokens.data(), slot.pos, accepted_len);
			if (rc == 0)
				rc = eng_.primary_->embed_tokens(verify_tokens.data(), accepted_len);
			if (rc == 0)
				rc = eng_.primary_->run_layer_range(0u, eng_.cfg_.n_layers, slot.pos, accepted_len);
			if (rc == 0)
				rc = eng_.primary_->sync();
		}
	}
	if (rc != 0) {
		set_err(err, "speculative target state sync failed");
		return rc;
	}

	if (is_external) {
		rc = eng_.secondary_->bind_thread();
		if (rc == 0) {
			if (commit_idx == K) {
				if (K > 0u && slot.draft_zero_replay)
					rc = eng_.secondary_->commit_recurrent_slot(K - 1u);
				const int32_t last_d = verify_tokens[K];
				if (rc == 0 && eng_.draft_cfg_.needs_ple_tokens())
					rc = eng_.secondary_->set_ple_tokens(&last_d, slot.pos + K, 1u);
				if (rc == 0)
					rc = eng_.secondary_->embed_tokens(&last_d, 1u);
				if (rc == 0)
					rc = eng_.secondary_->run_layer_range(0u, eng_.draft_cfg_.n_layers, slot.pos + K, 1u);
				if (rc == 0 && slot.draft_zero_replay)
					rc = eng_.secondary_->commit_recurrent_slot(0u);
				if (rc == 0)
					rc = eng_.secondary_->sync();
			} else if (slot.draft_zero_replay) {
				rc = eng_.secondary_->commit_recurrent_slot(commit_idx);
			} else if (accepted_len < K && draft_has_rec) {
				rc = eng_.secondary_->rollback_recurrent_state();
				if (rc == 0 && eng_.draft_cfg_.needs_ple_tokens())
					rc = eng_.secondary_->set_ple_tokens(verify_tokens.data(), slot.pos, accepted_len);
				if (rc == 0)
					rc = eng_.secondary_->embed_tokens(verify_tokens.data(), accepted_len);
				if (rc == 0)
					rc = eng_.secondary_->run_layer_range(0u, eng_.draft_cfg_.n_layers, slot.pos, accepted_len);
				if (rc == 0)
					rc = eng_.secondary_->sync();
			}
		}
		if (rc != 0) {
			set_err(err, "speculative draft state sync failed");
			return rc;
		}
	}
	if (dflash2_tap_commit_failed) {
		std::fprintf(stderr,
			     "cinder: DFlash2 tap commit failed (%d); decoding this request without speculation\n",
			     dflash2_tap_commit_rc);
		transition_slot0_from_spec(slot);
	}
	if (eagle3_tap_commit_failed) {
		std::fprintf(stderr,
		             "cinder: EAGLE-3 tap commit failed (%d); decoding this request "
		             "without speculation\n",
		             eagle3_tap_commit_rc);
		transition_slot0_from_spec(slot);
	}
	return 0;
}

int DualGpuEngine::ExecState::run_speculative_round_slot0(SlotCtx &slot, std::string *err)
{
	const bool is_mtp      = (eng_.opts_.draft_mode == DraftMode::Mtp);
	const bool is_dflash2  = (eng_.opts_.draft_mode == DraftMode::DFlash2);
	const bool is_eagle3 = (eng_.opts_.draft_mode == DraftMode::Eagle3);
	const bool is_ngram    = (eng_.opts_.draft_mode == DraftMode::Ngram);
	const bool is_external = (eng_.opts_.draft_mode == DraftMode::External);
	ComputeBackend *draft  = eng_.draft_backend();
	const uint32_t V = eng_.cfg_.vocab_size;
	const uint32_t max_tokens = slot.item.req.max_tokens;
	const uint32_t remaining  = max_tokens - slot.stats.generated_tokens;
	const uint32_t eff_ctx_len = eng_.effective_kv_seq_limit();
	if (slot.pos >= eff_ctx_len) {
		disable_spec_history_mode(slot);
		finish_slot(slot.id, 0, "");
		return 0;
	}
	const uint32_t ctx_left   = eff_ctx_len - slot.pos;
	const uint32_t max_pkt_k  = is_external
					    ? static_cast<uint32_t>(
						      (MACRDNA_METAL_PAGE_SIZE - sizeof(uint32_t)) /
						      sizeof(int32_t))
					    : eng_.opts_.draft_tokens;
	const uint32_t hard_max_k = std::min<uint32_t>(
		{eng_.opts_.draft_tokens, remaining, ctx_left > 1u ? (ctx_left - 1u) : 0u, max_pkt_k});

	if (hard_max_k == 0u) {
		/* Only 1 context slot left: run 1 normal batched decode step on slot 0 */
		transition_slot0_from_spec(slot);
		return run_decode_batch({0u}, err);
	}

	uint32_t K = hard_max_k;
	bool     adaptive_backed_off = false;
	if (eng_.opts_.adaptive_draft.enabled) {
		const uint32_t adapt_k = slot.adaptive_ctrl.current_k(
			count_active_slots(), eng_.opts_.hybrid_draft.max_spec_concurrency);
		if (adapt_k < K) {
			K = adapt_k;
			adaptive_backed_off = (K == 0u);
		}
	}

	int rc = apply_loras_for_step(slot.item.resolved_loras, /*include_primary=*/true,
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
	if (is_external && !slot.draft_zero_replay && has_recurrent_state(eng_.draft_cfg_)) {
		rc = eng_.secondary_->bind_thread();
		if (rc == 0)
			rc = eng_.secondary_->snapshot_recurrent_state();
		if (rc != 0) {
			set_err(err, "speculative draft snapshot_recurrent_state failed");
			return rc;
		}
	}

	const bool stochastic = is_stochastic_temperature(slot.eff_opts.temperature);
	draft_logits_.resize(V);
	verify_tokens_.resize(K + 1u);
	verify_tokens_[0] = slot.cur_tok;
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
	TokenConstraint *constraint = slot.item.req.constraint.get();
	ScopedConstraintCheckpoint window(constraint);
	const auto t_draft_0 = SteadyClock::now();
	bool       ngram_miss = false;
	if (K == 0u) {
		/*
		 * Adaptive backoff / concurrency cutoff to plain 1-token verify: skip drafting, keep slot
		 * eligible & probe timer active. Under DraftMode::Mtp we must still advance the 1-layer MTP KV
		 * cache at mtp_pos = slot.pos - 1 before verify+commit overwrites shared_[0] with h[slot.pos],
		 * so subsequent re-probes and prefix-cache snapshots see a contiguous [0 .. slot.pos - 1] cache.
		 */
		if (is_mtp && slot.mtp_has_prev_h && slot.pos > 0u) {
			const uint32_t mtp_pos = slot.pos - 1u;
			rc = draft->run_mtp_step(
				&slot.cur_tok, mtp_pos, 1u,
				eng_.shared_, slot.cur_mtp_h_offset,
				eng_.opts_.wire_f32, nullptr);
			if (rc == 0)
				rc = draft->sync();
			if (rc != 0) {
				set_err(err, "speculative MTP KV maintenance failed (" + std::to_string(rc) + ")");
				return rc;
			}
		}
		verify_tokens_.resize(1u);
		draft_probs_.clear();
	} else if (is_ngram) {
		hybrid_drafts_.resize(K);
		const size_t n_ng = slot.copy_matcher.propose_continuation(
			eng_.opts_.ngram_min_match, hybrid_drafts_.data(), K);
		K = static_cast<uint32_t>(n_ng);
		ngram_miss = (K == 0u);
		verify_tokens_.resize(K + 1u);
		if (stochastic)
			draft_probs_.resize(K);
		for (uint32_t i = 0u; i < K; i++) {
			const int32_t d = hybrid_drafts_[i];
			verify_tokens_[i + 1u] = d;
			if (stochastic) {
				draft_probs_[i].assign(V, 0.0f);
				if (d >= 0 && static_cast<uint32_t>(d) < V)
					draft_probs_[i][static_cast<size_t>(d)] = 1.0f;
			}
			if (constraint && (!constraint->accept_token(d) || eng_.tok_.is_eos(d))) {
				K = i + 1u;
				verify_tokens_.resize(K + 1u);
				if (stochastic)
					draft_probs_.resize(K);
				break;
			}
		}
	} else if (is_dflash2) {
		/* One parallel block-diffusion pass over the committed taps drafts every row at once. */
		std::string d2_err;
		rc = draft->run_dflash2_draft_block(slot.cur_tok, slot.pos, K, neural_drafts_, nullptr, &d2_err);
		if (rc != 0) {
			/*
			 * A failed draft pass leaves the target and the drafter's committed context untouched, so the request
			 * decodes plainly instead of aborting. The constraint window closes first (it has not advanced): the plain
			 * decode must keep the tokens it accepts.
			 */
			std::fprintf(stderr, "cinder: DFlash2 draft failed (%d%s%s); decoding this request without speculation\n",
				     rc, d2_err.empty() ? "" : ": ", d2_err.c_str());
			window.restore();
			transition_slot0_from_spec(slot);
			return run_decode_batch({0u}, err);
		}
		K = std::min<uint32_t>(K, static_cast<uint32_t>(neural_drafts_.size()));
		verify_tokens_.resize(K + 1u);
		if (stochastic)
			draft_probs_.resize(K);
		for (uint32_t i = 0u; i < K; i++) {
			const int32_t d = neural_drafts_[i];
			verify_tokens_[i + 1u] = d;
			if (stochastic) {
				/* A DFlash2 draft is a point mass: speculative sampling accepts it with probability p(d) and
				 * otherwise resamples from p without d, which keeps the output distribution exact. */
				draft_probs_[i].assign(V, 0.0f);
				if (d >= 0 && static_cast<uint32_t>(d) < V)
					draft_probs_[i][static_cast<size_t>(d)] = 1.0f;
			}
			/* A draft the grammar refuses or that ends the sequence is the last one. */
			if (constraint && (!constraint->accept_token(d) || eng_.tok_.is_eos(d))) {
				K = i + 1u;
				break;
			}
		}
	} else if (is_eagle3) {
		/* Autoregressive EAGLE-3 chain over the committed target taps and KV cache. */
		std::string e3_err;
		rc = draft->run_eagle3_draft_chain(slot.cur_tok, slot.pos, K, neural_drafts_,
		                                   nullptr, &e3_err);
		if (rc != 0) {
			/*
			 * A failed draft chain leaves the target and EAGLE-3 committed context untouched, so
			 * the request decodes plainly instead of aborting.
			 */
			std::fprintf(stderr,
			             "cinder: EAGLE-3 draft failed (%d%s%s); decoding this request "
			             "without "
			             "speculation\n",
			             rc, e3_err.empty() ? "" : ": ", e3_err.c_str());
			window.restore();
			transition_slot0_from_spec(slot);
			return run_decode_batch({0u}, err);
		}
		K = std::min<uint32_t>(K, static_cast<uint32_t>(neural_drafts_.size()));
		verify_tokens_.resize(K + 1u);
		if (stochastic)
			draft_probs_.resize(K);
		for (uint32_t i = 0u; i < K; i++) {
			const int32_t d = neural_drafts_[i];
			verify_tokens_[i + 1u] = d;
			if (stochastic) {
				/* An EAGLE-3 greedy chain draft is a point mass: speculative sampling accepts
				 * it with probability p(d) and otherwise resamples from p without d, keeping
				 * the output distribution exact. */
				draft_probs_[i].assign(V, 0.0f);
				if (d >= 0 && static_cast<uint32_t>(d) < V)
					draft_probs_[i][static_cast<size_t>(d)] = 1.0f;
			}
			/* A draft the grammar refuses or that ends the sequence is the last one. */
			if (constraint && (!constraint->accept_token(d) || eng_.tok_.is_eos(d))) {
				K = i + 1u;
				break;
			}
		}
	} else {
		int32_t d_in = slot.cur_tok;
		for (uint32_t i = 0u; i < K; i++) {
			if (is_mtp) {
				const uint32_t mtp_pos = (slot.pos > 0u) ? (slot.pos - 1u + i) : i;
				rc = draft->run_mtp_step(
					&d_in, mtp_pos, 1u,
					(i == 0u) ? eng_.shared_ : nullptr,
					(i == 0u) ? slot.cur_mtp_h_offset : 0u,
					eng_.opts_.wire_f32,
					draft_logits_.data());
				if (rc == 0)
					rc = draft->sync();
			} else {
				rc = 0;
				if (eng_.draft_cfg_.needs_ple_tokens())
					rc = draft->set_ple_tokens(&d_in, slot.pos + i, 1u);
				if (rc == 0)
					rc = draft->embed_tokens(&d_in, 1u);
				if (rc == 0)
					rc = draft->run_layer_range(0u, eng_.draft_cfg_.n_layers, slot.pos + i, 1u);
				if (rc == 0)
					rc = draft->final_norm_and_lm_head(1u, true, draft_logits_.data());
				if (rc == 0)
					rc = draft->sync();
			}
			if (rc != 0) {
				set_err(err, "speculative draft step failed (" + std::to_string(rc) + ")");
				return rc;
			}
			if (constraint)
				constraint->mask_logits(draft_logits_.data(), V);
			int32_t next_d = sample_token(draft_logits_.data(), V, slot.eff_opts, slot.rng,
						      stochastic ? &draft_probs_[i] : nullptr);
			verify_tokens_[i + 1u] = next_d;
			d_in = next_d;
			/* A draft the grammar refuses or that ends the sequence is the last one: nothing legal follows it. */
			if (constraint && (!constraint->accept_token(next_d) || eng_.tok_.is_eos(next_d))) {
				K = i + 1u;
				break;
			}
		}
	}
	window.restore();
	if (constraint)
		verify_tokens_.resize(K + 1u);

	/*
	 * Hybrid prompt-copy lookup (MTP, DFlash2): a continuation copied from the slot's own history replaces or extends
	 * the neural drafts, so one verify pass covers up to hybrid_draft.max_verify_window drafts. Only exact greedy
	 * rounds use it; a stochastic or grammar-constrained round keeps the neural drafts.
	 */
	const auto   t_draft_1 = SteadyClock::now();
	const double draft_ms  = (K > 0u && !is_ngram)
					 ? std::chrono::duration<double, std::milli>(t_draft_1 - t_draft_0).count()
					 : 0.0;

	if (!stochastic && !constraint && !is_ngram && K > 0u && hybrid_copy_enabled(slot) &&
	    K < eng_.opts_.hybrid_draft.max_verify_window) {
		const uint32_t max_k = std::min<uint32_t>(
			{spec_max_verify_rows(eng_.opts_) - 1u, remaining, ctx_left > 1u ? (ctx_left - 1u) : 0u});
		if (max_k > K) {
			hybrid_drafts_.resize(max_k);
			const size_t n_h = arbitrate_hybrid_drafts(eng_.opts_.hybrid_draft, slot.copy_matcher,
								   verify_tokens_.data() + 1u, K, count_active_slots(),
								   hybrid_drafts_.data(), max_k);
			if (n_h > 0u) {
				K = static_cast<uint32_t>(n_h);
				verify_tokens_.resize(K + 1u);
				std::memcpy(verify_tokens_.data() + 1u, hybrid_drafts_.data(), n_h * sizeof(int32_t));
			}
		}
	}

	const uint32_t verify_end_pos = slot.pos + K;
	const BatchItem verify_item{0u, verify_end_pos};
	rc = eng_.primary_->bind_thread();
	if (rc == 0)
		rc = eng_.primary_->reserve_batch_kv_blocks(&verify_item, 1u);
	if (rc == -ENOSPC) {
		const uint32_t cur_blks = KvBlockPool::blocks_for_tokens(slot.pos);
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
		slot.item.req, slot.samp, slot.eff_opts, eng_.opts_.head_screen, eng_.opts_.dump_logits);
	bool spec_used_compact = false;
	const auto t_verify_0 = SteadyClock::now();
	rc = eng_.primary_->bind_thread();
	if (rc == 0 && eng_.cfg_.needs_ple_tokens())
		rc = eng_.primary_->set_ple_tokens(verify_tokens_.data(), slot.pos, K + 1u);
	if (rc == 0)
		rc = eng_.primary_->embed_tokens(verify_tokens_.data(), K + 1u);
	if (rc == 0)
		rc = eng_.primary_->run_layer_range(0u, eng_.cfg_.n_layers, slot.pos, K + 1u);
	if (rc == 0)
		rc = call_lm_head(eng_.primary_.get(), K + 1u, false, spec_compact_topk,
				  verify_logits_, static_cast<size_t>(K + 1u) * V,
				  verify_compact_rows_, spec_used_compact);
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
		verify_constrained_drafts(*constraint, eng_.tok_, verify_logits_.data(), V, verify_tokens_.data(), K,
					  remaining, slot.eff_opts, stochastic, draft_probs_, slot.rng,
					  target_p_, residual_p_, n_accepted, bonus_tok);
	} else if (spec_used_compact) {
		verify_compact_speculative_drafts(verify_compact_rows_.data(), V, verify_tokens_.data(), K,
						  slot.eff_opts, stochastic, draft_probs_, slot.rng,
						  n_accepted, bonus_tok);
	} else {
		verify_speculative_drafts(verify_logits_.data(), V, verify_tokens_.data(), K,
					  slot.eff_opts, stochastic, draft_probs_, slot.rng,
					  target_p_, residual_p_, n_accepted, bonus_tok);
	}

	if (K > 0u) {
		slot.stats.spec_rounds++;
		slot.stats.spec_drafted  += K;
		slot.stats.spec_accepted += n_accepted;
	}
	if (K > 0u || adaptive_backed_off || ngram_miss) {
		if (!ngram_miss)
			slot.adaptive_ctrl.observe_round(K, n_accepted, draft_ms, verify_ms);
		else if (verify_ms > 0.0)
			slot.adaptive_ctrl.observe_round(0u, 0u, 0.0, verify_ms);
	}

	eng_.refresh_kv_pool_stats();
	bool done = false;
	uint32_t last_logit_idx = n_accepted;

	for (uint32_t i = 0u; i < n_accepted; i++) {
		const int32_t tok = verify_tokens_[i + 1u];
		last_logit_idx = i;
		emit_token(slot, tok);
		if (should_stop_slot(slot, tok, /*check_context=*/false)) {
			if (is_req_cancelled(slot.item.req))
				slot.stats.cancelled = true;
			done = true;
			break;
		}
	}

	if (!done && slot.stats.generated_tokens < max_tokens) {
		last_logit_idx = n_accepted;
		emit_token(slot, bonus_tok);
		if (should_stop_slot(slot, bonus_tok, /*check_context=*/false)) {
			if (is_req_cancelled(slot.item.req))
				slot.stats.cancelled = true;
			done = true;
		}
	}

	if (eng_.opts_.dump_logits) {
		const std::vector<float> &rows = constraint ? verify_raw_logits_ : verify_logits_;
		const float *src = rows.data() + static_cast<size_t>(last_logit_idx) * V;
		slot.stats.last_logits.assign(src, src + V);
	}

	const uint32_t commit_idx = done ? last_logit_idx : n_accepted;
	const uint32_t accepted_prefix_len = commit_idx + 1u;

	bool state_committed = false;
	if (!done || (!slot.stats.cancelled && !slot.stats.stopped_by_sequence &&
		      eng_.prefix_cache_ && eng_.prefix_cache_->enabled())) {
		rc = commit_speculative_round_state(slot, verify_tokens_, K, commit_idx, done, err);
		if (rc != 0)
			return rc;
		state_committed = true;
	}

	const uint32_t prev_pos = slot.pos;
	for (uint32_t j = 0u; j < accepted_prefix_len; j++)
		slot.processed.push_back(prefix_key_for_token(
			slot.item.lora_sig, slot.item.prompt_cache_salt, verify_tokens_[j]));
	slot.pos += accepted_prefix_len;
	slot.cur_tok = bonus_tok;
	if (!done && hybrid_copy_enabled(slot)) {
		/* The history already ends with the anchor: add the accepted drafts and the new anchor. */
		if (commit_idx > 0u)
			slot.copy_matcher.append_tokens(verify_tokens_.data() + 1u, commit_idx);
		slot.copy_matcher.append_tokens(&bonus_tok, 1u);
	}

	/*
	 * Seal full 16-token KV blocks ONLY after acceptance for [prev_pos, prev_pos + accepted],
	 * and trim any trailing unhashed blocks allocated for rejected draft tokens.
	 */
	if (!slot.stats.cancelled) {
		const uint32_t keep_blks = KvBlockPool::blocks_for_tokens(slot.pos);
		if (commit_idx < K && eng_.primary_->bind_thread() == 0)
			eng_.primary_->truncate_slot_kv_blocks(0u, keep_blks);
		if (is_external && state_committed && commit_idx < K && eng_.secondary_ &&
		    eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->truncate_slot_kv_blocks(0u, keep_blks);
		commit_slot_kv_blocks(0u, slot.processed.data(), prev_pos, accepted_prefix_len,
				      is_external && state_committed);
	}

	if (done || slot.pos >= eff_ctx_len) {
		disable_spec_history_mode(slot);
		if (!slot.stats.cancelled && !slot.stats.stopped_by_sequence &&
		    slot.pos < eng_.opts_.context_len)
			save_slot_checkpoint(slot, slot.pos, true, slot.cur_mtp_h_offset);
		finish_slot(slot.id, 0, "");
	}
	return 0;
}

bool DualGpuEngine::ExecState::is_slot_multislot_spec_eligible(const SlotCtx &sl) const
{
	return sl.state == SlotState::Decoding && !sl.item.req.include_logprobs &&
	       !sl.item.on_scope_token && sl.item.req.scope_plan == nullptr &&
	       !sl.samp.penalties_active && !sampling_filters_from_options(sl.eff_opts).has_xtc();
}

bool DualGpuEngine::ExecState::is_slot_prediction_verify_eligible(const SlotCtx &sl) const
{
	return is_slot_multislot_spec_eligible(sl) && !sl.item.req.constraint &&
	       sl.pred_cursor.active();
}

bool DualGpuEngine::ExecState::mode_supports_prediction_verify() const
{
	switch (eng_.opts_.mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip:
	case ExecMode::SingleCuda:
	case ExecMode::Speculative:
		return model_supports_verify_batched(eng_.cfg_) && !eng_.opts_.dump_logits &&
		       !verify_batched_unsupported_;
	default:
		return false;
	}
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
			    lora_bindings_equal(s->item.resolved_loras,
			                        other->item.resolved_loras) &&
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
	out_curve = sl.adaptive_ctrl.curve();
	if (out_current_k) {
		*out_current_k = sl.adaptive_ctrl.current_k(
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
		pl.stochastic = is_stochastic_temperature(slot.eff_opts.temperature);
		pl.remaining = (slot.item.req.max_tokens > slot.stats.generated_tokens)
		                       ? (slot.item.req.max_tokens - slot.stats.generated_tokens)
		                       : 0u;
		const uint32_t ctx_left = (eff_ctx_len > slot.pos) ? (eff_ctx_len - slot.pos) : 0u;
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
		TokenConstraint *constraint = slot.item.req.constraint.get();
		ScopedConstraintCheckpoint window(constraint);
		uint32_t K = 0u;
		if (is_slot_prediction_verify_eligible(slot)) {
			const uint32_t pred_cap = std::max<uint32_t>(8u, eng_.opts_.draft_tokens);
			const uint32_t max_k = std::min<uint32_t>(
				{pred_cap, pl.remaining, ctx_left > 1u ? (ctx_left - 1u) : 0u,
			         budget_items});
			if (max_k > 0u) {
				const size_t n_pr = slot.pred_cursor.propose(max_k, hybrid_drafts_);
				K = static_cast<uint32_t>(n_pr);
				pl.from_prediction = (K > 0u);
			}
		} else if (ngram_slot_ok) {
			K = std::min<uint32_t>({eng_.opts_.draft_tokens, pl.remaining,
			                        ctx_left > 1u ? (ctx_left - 1u) : 0u, budget_items});
			if (eng_.opts_.adaptive_draft.enabled && K > 0u) {
				const uint32_t ak = slot.adaptive_ctrl.current_k(
					act_slots, eng_.opts_.hybrid_draft.max_spec_concurrency);
				if (ak < K) {
					K = ak;
					pl.adaptive_backed_off = (K == 0u);
				}
			}
			if (K > 0u) {
				hybrid_drafts_.resize(K);
				const size_t n_ng = slot.copy_matcher.propose_continuation(
					eng_.opts_.ngram_min_match, hybrid_drafts_.data(), K);
				K = static_cast<uint32_t>(n_ng);
				pl.ngram_miss = (K == 0u);
			}
		}
		pl.verify_tokens.resize(K + 1u);
		pl.verify_tokens[0] = slot.cur_tok;
		if (pl.stochastic)
			pl.draft_probs.resize(K);
		for (uint32_t i = 0u; i < K; i++) {
			const int32_t d = hybrid_drafts_[i];
			pl.verify_tokens[i + 1u] = d;
			if (pl.stochastic) {
				pl.draft_probs[i].assign(V, 0.0f);
				if (d >= 0 && static_cast<uint32_t>(d) < V)
					pl.draft_probs[i][static_cast<size_t>(d)] = 1.0f;
			}
			if (constraint && (!constraint->accept_token(d) || eng_.tok_.is_eos(d))) {
				K = i + 1u;
				pl.verify_tokens.resize(K + 1u);
				if (pl.stochastic)
					pl.draft_probs.resize(K);
				break;
			}
		}
		window.restore();
		pl.K = K;
		total_drafted += K;
		for (uint32_t i = 0u; i <= K; i++) {
			items.push_back(BatchItem{sid, slot.pos + i});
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
					slots_[pl.sid]->adaptive_ctrl.observe_round(0u, 0u, 0.0,
					                                            0.0);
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
				KvBlockPool::blocks_for_tokens(slots_[pl.sid]->pos);
			const uint32_t need_blks =
				KvBlockPool::blocks_for_tokens(slots_[pl.sid]->pos + pl.K + 1u);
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
								slots_[pl.sid]->pos));
				}
			}
		}
		eng_.refresh_kv_pool_stats();
	};

	rc = apply_loras_for_step(slots_[group[0]]->item.resolved_loras, /*include_primary=*/true,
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
			const uint32_t need_k =
				compact_topk_needed(sl.item.req, sl.samp, sl.eff_opts,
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
		rc = call_lm_head(eng_.primary_.get(), total_items, false, batch_compact_topk,
		                  verify_logits_, static_cast<size_t>(total_items) * V,
		                  verify_compact_rows_, used_compact);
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
		TokenConstraint *constraint = slot.item.req.constraint.get();

		uint32_t n_accepted = 0u;
		int32_t bonus_tok = 0;
		if (constraint) {
			float *slot_logits =
				verify_logits_.data() + static_cast<size_t>(pl.row_offset) * V;
			verify_constrained_drafts(
				*constraint, eng_.tok_, slot_logits, V, pl.verify_tokens.data(),
				pl.K, pl.remaining, slot.eff_opts, pl.stochastic, pl.draft_probs,
				slot.rng, target_p_, residual_p_, n_accepted, bonus_tok);
		} else if (used_compact) {
			verify_compact_speculative_drafts(
				verify_compact_rows_.data() + pl.row_offset, V,
				pl.verify_tokens.data(), pl.K, slot.eff_opts, pl.stochastic,
				pl.draft_probs, slot.rng, n_accepted, bonus_tok);
		} else {
			float *slot_logits =
				verify_logits_.data() + static_cast<size_t>(pl.row_offset) * V;
			verify_speculative_drafts(slot_logits, V, pl.verify_tokens.data(), pl.K,
			                          slot.eff_opts, pl.stochastic, pl.draft_probs,
			                          slot.rng, target_p_, residual_p_, n_accepted,
			                          bonus_tok);
		}

		if (pl.K > 0u) {
			slot.stats.spec_rounds++;
			slot.stats.spec_drafted += pl.K;
			slot.stats.spec_accepted += n_accepted;
		}
		if (!pl.from_prediction) {
			if (pl.K > 0u || pl.adaptive_backed_off)
				slot.adaptive_ctrl.observe_round(pl.K, n_accepted, 0.0,
				                                 single_slot_verify_ms);
			else if (pl.ngram_miss && single_slot_verify_ms > 0.0)
				slot.adaptive_ctrl.observe_round(0u, 0u, 0.0,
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
			if (!pl.from_prediction && slot.pred_cursor.initialized())
				slot.pred_cursor.on_standard_token(tok, slot.stats.generated_ids);
			if (should_stop_slot(slot, tok, /*check_context=*/false)) {
				if (is_req_cancelled(slot.item.req))
					slot.stats.cancelled = true;
				done = true;
				stopped_in_drafts = true;
				break;
			}
		}
		if (!done && slot.stats.generated_tokens < slot.item.req.max_tokens) {
			last_logit_idx = n_accepted;
			emit_token(slot, bonus_tok);
			if (!pl.from_prediction && slot.pred_cursor.initialized())
				slot.pred_cursor.on_standard_token(bonus_tok, slot.stats.generated_ids);
			if (should_stop_slot(slot, bonus_tok, /*check_context=*/false)) {
				if (is_req_cancelled(slot.item.req))
					slot.stats.cancelled = true;
				done = true;
			}
		}

		if (pl.from_prediction) {
			const uint32_t eff_drafted = stopped_in_drafts ? emitted_accepted : pl.K;
			slot.pred_cursor.on_verify_result(eff_drafted, emitted_accepted,
			                                  done ? -1 : bonus_tok,
			                                  slot.stats.generated_ids);
			const PredictionStats pstats = slot.pred_cursor.stats();
			slot.stats.accepted_prediction_tokens = pstats.accepted_tokens;
			slot.stats.rejected_prediction_tokens = pstats.rejected_tokens;
		}

		const uint32_t commit_idx = done ? last_logit_idx : n_accepted;
		const uint32_t accepted_prefix_len = commit_idx + 1u;
		const uint32_t prev_pos = slot.pos;
		for (uint32_t j = 0u; j < accepted_prefix_len; j++)
			slot.processed.push_back(prefix_key_for_token(
				slot.item.lora_sig, slot.item.prompt_cache_salt,
				pl.verify_tokens[j]));
		slot.pos += accepted_prefix_len;
		slot.cur_tok = bonus_tok;

		if (!done && hybrid_copy_enabled(slot)) {
			if (commit_idx > 0u)
				slot.copy_matcher.append_tokens(pl.verify_tokens.data() + 1u,
				                                commit_idx);
			slot.copy_matcher.append_tokens(&bonus_tok, 1u);
		}

		if (!slot.stats.cancelled) {
			const uint32_t keep_blks = KvBlockPool::blocks_for_tokens(slot.pos);
			if (commit_idx < pl.K && eng_.primary_->bind_thread() == 0)
				eng_.primary_->truncate_slot_kv_blocks(pl.sid, keep_blks);
			commit_slot_kv_blocks(pl.sid, slot.processed.data(), prev_pos,
			                      accepted_prefix_len, false);
		}

		if (done || slot.pos >= eff_ctx_len) {
			if (!slot.stats.cancelled && !slot.stats.stopped_by_sequence &&
			    slot.pos < eng_.opts_.context_len)
				save_slot_checkpoint(slot, slot.pos, false);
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
	const auto &first_b = slots_[dec_slots[0]]->item.resolved_loras;
	bool all_same = true;
	for (size_t i = 1u; i < dec_slots.size(); i++) {
		if (!lora_bindings_equal(first_b, slots_[dec_slots[i]]->item.resolved_loras)) {
			all_same = false;
			break;
		}
	}
	if (all_same)
		return run_group(dec_slots, err);

	/* Partition active decoding slots into homogeneous sub-batches by active LoRA set */
	std::vector<std::vector<uint32_t>> groups;
	for (uint32_t sid : dec_slots) {
		const auto &b = slots_[sid]->item.resolved_loras;
		bool placed = false;
		for (auto &g : groups) {
			if (lora_bindings_equal(b, slots_[g[0]]->item.resolved_loras)) {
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

	if (solo_spec_.buffered) {
		const bool exact_hit = dec_slots.size() == 1u &&
		                       dec_slots[0] == solo_spec_.slot_id &&
		                       slots_[dec_slots[0]]->state == SlotState::Decoding &&
		                       slots_[dec_slots[0]]->pos == solo_spec_.draft_pos &&
		                       slots_[dec_slots[0]]->cur_tok == solo_spec_.draft_tok &&
		                       slots_[dec_slots[0]]->item.lora_sig == solo_spec_.lora_sig;
		if (!exact_hit) {
			const int rb_rc = discard_solo_spec_pipe_or_abort_owner(
				dec_slots.data(), dec_slots.size(), err);
			if (rb_rc != 0)
				return rb_rc;
		}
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
			items[i] = BatchItem{slot.id, slot.pos};
			toks[i]  = slot.cur_tok;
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
				sl.item.req, sl.samp, sl.eff_opts,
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

	ComputeBackend *dec_primary =
		is_disagg_mode() ? eng_.secondary_.get() : eng_.primary_.get();
	int rc = apply_loras_for_step(slots_[dec_slots[0]]->item.resolved_loras,
	                              /*include_primary=*/!is_disagg_mode(),
	                              /*include_secondary=*/is_disagg_mode() ||
	                                      (eng_.opts_.mode == ExecMode::LayerSplit) ||
	                                      (eng_.opts_.mode == ExecMode::ExpertSplit),
	                              err);
	if (rc != 0)
		return rc;
	rc = dec_primary->bind_thread();
	if (rc != 0) {
		set_err(err, "decode backend bind_thread failed");
		return rc;
	}

	bool any_dec_scope   = false;
	bool any_dec_capture = false;
	const scope::ScopePlan *dec_plans[kMaxBatchSlots]{};
	scope::ScopeStepCapture *dec_cap_ptrs[kMaxBatchSlots]{};
	std::vector<scope::ScopeStepCapture> dec_caps;
	for (uint32_t i = 0u; i < B; i++) {
		const auto &slot = *slots_[dec_slots[i]];
		if (!slot.item.req.scope_plan)
			continue;
		const bool item_cap = static_cast<bool>(slot.item.on_scope_token) &&
				      slot.item.req.scope_plan->active();
		const bool item_int = slot.item.req.scope_plan->has_intervention();
		if (item_cap || item_int) {
			any_dec_scope = true;
			dec_plans[i]  = slot.item.req.scope_plan.get();
		}
		if (item_cap)
			any_dec_capture = true;
	}
	if (any_dec_capture) {
		dec_caps.resize(B);
		for (uint32_t i = 0u; i < B; i++) {
			const auto &slot = *slots_[dec_slots[i]];
			if (slot.item.on_scope_token && dec_plans[i] && dec_plans[i]->active())
				dec_cap_ptrs[i] = &dec_caps[i];
		}
	}
	auto set_batched_ple = [&](ComputeBackend *be) -> int {
		if (!eng_.cfg_.needs_ple_tokens() || !be)
			return 0;
		BatchItem ple_items[kMaxBatchSlots]{};
		int32_t   ple_toks[kMaxBatchSlots]{};
		uint32_t  n_ple = 0u;
		for (uint32_t i = 0u; i < B; i++) {
			if (dec_plans[i] && dec_plans[i]->disable_lookup)
				continue;
			ple_items[n_ple] = items[i];
			ple_toks[n_ple]  = toks[i];
			n_ple++;
		}
		if (n_ple == 0u)
			return 0;
		if (eng_.cfg_.has_gemma4_ple())
			return be->set_ple_tokens_batched(items, toks, B);
		return be->set_ple_tokens_batched(ple_items, ple_toks, n_ple);
	};

	bool solo_spec_launched = false;
	if (solo_spec_.buffered && (B != 1u || any_dec_scope || eng_.opts_.dump_logits)) {
		const int rb_rc = discard_solo_spec_pipe_or_abort_owner(dec_slots.data(),
		                                                        dec_slots.size(), err);
		if (rb_rc != 0)
			return rb_rc;
	}

	switch (eng_.opts_.mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip:
	case ExecMode::SingleCuda:
	case ExecMode::Speculative: {
		ScopedBackendScope p_scope(any_dec_scope ? eng_.primary_.get() : nullptr,
					   dec_plans, dec_cap_ptrs, B);
		rc = set_batched_ple(eng_.primary_.get());
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(toks, B);
		if (rc == 0)
			rc = eng_.primary_->run_layer_range_batched(0u, eng_.cfg_.n_layers, items, B);
		if (rc == 0)
			rc = call_lm_head(eng_.primary_.get(), B, false, dec_compact_topk,
					  batch_logits_, static_cast<size_t>(B) * V,
					  batch_compact_rows_, dec_used_compact);
		if (rc == 0)
			rc = eng_.primary_->sync();
		break;
	}

	case ExecMode::LayerSplit: {
		ScopedBackendScope p_scope(any_dec_scope ? eng_.primary_.get() : nullptr,
					   dec_plans, dec_cap_ptrs, B);
		ScopedBackendScope s_scope(any_dec_scope ? eng_.secondary_.get() : nullptr,
					   dec_plans, dec_cap_ptrs, B);
		if (eng_.cfg_.is_inkling2()) {
			rc = run_inkling2_layer_split_step(
				items, 0u, 0u, B, toks,
				true, false, items[0].pos, dec_slots, err,
				nullptr, dec_compact_topk, &dec_used_compact);
			break;
		}
		if (can_layer_split_microbatch(B, any_dec_scope)) {
			rc = run_layer_split_decode_microbatch(
				dec_slots, items, toks, B, dec_compact_topk, dec_used_compact, err);
			break;
		}
		if (B == 1u && eng_.opts_.layer_split_pipeline && !any_dec_scope &&
		    !eng_.opts_.dump_logits && eng_.ring_ != nullptr && eng_.shared_ != nullptr) {
			rc = run_layer_split_decode_solo(dec_slots[0], items[0], toks[0],
			                                 dec_compact_topk, dec_used_compact,
			                                 solo_spec_launched, err);
			break;
		}
		if (solo_spec_.buffered) {
			const int rb_rc = discard_solo_spec_pipe_or_abort_owner(
				dec_slots.data(), dec_slots.size(), err);
			if (rb_rc != 0)
				return rb_rc;
		}
		rc = set_batched_ple(eng_.primary_.get());
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(toks, B);
		if (rc == 0)
			rc = eng_.primary_->run_layer_range_batched(0u, eng_.resolved_split_layer_, items, B);
		if (rc == 0) {
			double h_us = 0.0;
			uint64_t h_cnt = 0u;
			rc = run_layer_split_handoff(B, items[0].pos, h_us, h_cnt, err);
			if (rc == 0) {
				for (uint32_t sid : dec_slots) {
					slots_[sid]->stats.handoff_total_us += h_us;
					slots_[sid]->stats.handoff_count += h_cnt;
				}
			}
		}
		if (rc == 0)
			rc = set_batched_ple(eng_.secondary_.get());
		if (rc == 0)
			rc = eng_.secondary_->run_layer_range_batched(
				eng_.resolved_split_layer_, eng_.cfg_.n_layers, items, B);
		if (rc == 0)
			rc = call_lm_head(eng_.secondary_.get(), B, false, dec_compact_topk,
					  batch_logits_, static_cast<size_t>(B) * V,
					  batch_compact_rows_, dec_used_compact);
		if (rc == 0)
			rc = eng_.secondary_->sync();
		break;
	}

	case ExecMode::ExpertSplit: {
		ScopedBackendScope p_scope(any_dec_scope ? eng_.primary_.get() : nullptr,
					   dec_plans, dec_cap_ptrs, B);
		rc = set_batched_ple(eng_.primary_.get());
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(toks, B);
		if (rc == 0)
			rc = run_expert_split_layers(items, 0u, 0u, B, dec_slots, err);
		if (rc == 0)
			rc = call_lm_head(eng_.primary_.get(), B, false, dec_compact_topk,
					  batch_logits_, static_cast<size_t>(B) * V,
					  batch_compact_rows_, dec_used_compact);
		if (rc == 0)
			rc = eng_.primary_->sync();
		break;
	}

	case ExecMode::PrefillDecode:
	case ExecMode::PrefillAccel: {
		ScopedBackendScope s_scope(any_dec_scope ? eng_.secondary_.get() : nullptr,
					   dec_plans, dec_cap_ptrs, B);
		rc = set_batched_ple(eng_.secondary_.get());
		if (rc == 0)
			rc = eng_.secondary_->embed_tokens(toks, B);
		if (rc == 0)
			rc = eng_.secondary_->run_layer_range_batched(0u, eng_.cfg_.n_layers, items, B);
		if (rc == 0)
			rc = call_lm_head(eng_.secondary_.get(), B, false, dec_compact_topk,
					  batch_logits_, static_cast<size_t>(B) * V,
					  batch_compact_rows_, dec_used_compact);
		if (rc == 0)
			rc = eng_.secondary_->sync();
		break;
	}

	default:
		set_err(err, "unsupported ExecMode in decode");
		return -EINVAL;
	}

	if (rc != 0) {
		if (err && err->empty())
			set_err(err, "batcher decode step failed (" + std::to_string(rc) + ")");
		return rc;
	}

	eng_.refresh_kv_pool_stats();
	for (uint32_t i = 0u; i < B; i++) {
		const uint32_t sid = dec_slots[i];
		auto &slot = *slots_[sid];
		const uint32_t prev_pos = slot.pos;
		slot.processed.push_back(prefix_key_for_token(
			slot.item.lora_sig, slot.item.prompt_cache_salt, slot.cur_tok));
		slot.pos++;
		if ((slot.pos & (kKvBlockSize - 1u)) == 0u)
			commit_slot_kv_blocks(sid, slot.processed.data(), prev_pos, 1u);

		TokenLogprob next_lp;
		const bool wants_lp    = slot.item.req.include_logprobs && slot.item.on_logprob;
		const bool wants_scope = static_cast<bool>(slot.item.on_scope_token) &&
					 slot.item.req.scope_plan &&
					 ((slot.item.req.scope_plan->flags & scope::kScopeCaptureTokenStats) != 0u);
		const bool need_lp     = wants_lp || wants_scope;
		ScopeStepTelemetry dec_telemetry;
		int32_t next_tok = 0;
		if (dec_used_compact) {
			next_tok = sample_compact_row(batch_compact_rows_[i], slot.eff_opts, slot.rng);
		} else {
			float *row = batch_logits_.data() + static_cast<size_t>(i) * V;
			if (eng_.opts_.dump_logits)
				slot.stats.last_logits.assign(row, row + V);
			next_tok = sample_request_token(row, V, slot.item.req, slot.samp, slot.eff_opts, slot.rng,
							need_lp ? &next_lp : nullptr,
							wants_scope ? 11u : 0u);
		}
		if (any_dec_capture && dec_cap_ptrs[i]) {
			finalize_scope_telemetry(head_backend_for_step(/*is_prefill=*/false), dec_plans[i],
						 std::move(dec_caps[i]), dec_telemetry);
		}
		emit_token(slot, next_tok, need_lp ? &next_lp : nullptr,
			   (any_dec_capture && dec_cap_ptrs[i]) ? &dec_telemetry : nullptr);
		slot.cur_tok = next_tok;
		feed_copy_history(slot, &next_tok, 1u);
		if (slot.pred_cursor.initialized())
			slot.pred_cursor.on_standard_token(next_tok, slot.stats.generated_ids);

		const bool will_stop = should_stop_slot(slot, next_tok, /*check_context=*/true);
		if (solo_spec_launched && solo_spec_.buffered) {
			if (!will_stop && next_tok == solo_spec_.draft_tok) {
				solo_spec_.miss_streak = 0u;
				ls_pipe_stats_.solo_hits++;
				publish_ls_pipe_stats();
			} else {
				const int rb_rc = discard_solo_spec_pipe(err);
				if (rb_rc != 0) {
					finish_slot(sid, rb_rc,
					            (err && !err->empty())
					                    ? *err
					                    : "layer-split solo lookahead "
					                      "recurrent rollback failed");
					return rb_rc;
				}
				if (!will_stop) {
					ls_pipe_stats_.solo_misses++;
					solo_spec_.miss_streak++;
					if (solo_spec_.miss_streak >= 2u) {
						const uint32_t shift = std::min<uint32_t>(
							3u, solo_spec_.miss_streak - 1u);
						solo_spec_.cooldown_steps =
							std::min<uint32_t>(8u, 1u << shift);
					}
					publish_ls_pipe_stats();
				}
			}
		}
		if (will_stop) {
			if (is_req_cancelled(slot.item.req))
				slot.stats.cancelled = true;
			else if (!slot.stats.stopped_by_sequence)
				save_slot_checkpoint(slot, slot.pos, false);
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
		if (!pd_job_.active) {
			for (uint32_t offset = 0u; offset < max_slots_; offset++) {
				const uint32_t s = (prefill_rr_cursor_ + offset) % max_slots_;
				if (slots_[s]->state != SlotState::Prefilling)
					continue;
				prefill_rr_cursor_ = (s + 1u) % max_slots_;
				auto &slot = *slots_[s];
				const uint32_t prompt_len =
					static_cast<uint32_t>(slot.item.req.prompt_ids.size());
				if (slot.prompt_pos == 0u) {
					const uint32_t late_cached = try_restore_slot_prefix(
						slot, /*solo_spec=*/false, /*record_miss=*/true);
					if (late_cached > 0u) {
						slot.stats.prefill_tokens_computed =
							prompt_len - late_cached;
						slot.prompt_pos = late_cached;
						slot.pos = late_cached;
						const auto &keys = prefix_keys(slot.item.req);
						slot.processed.assign(keys.begin(),
						                      keys.begin() + late_cached);
						feed_copy_history(slot,
						                  slot.item.req.prompt_ids.data(),
						                  late_cached);
						if (slot.ckpt_target <= late_cached)
							slot.ckpt_target = 0u;
					}
				}
				const uint32_t target_end = (!slot.checkpoint_saved &&
				                             slot.ckpt_target > slot.prompt_pos)
				                                    ? slot.ckpt_target
				                                    : prompt_len;
				const uint32_t suffix_len = target_end - slot.prompt_pos;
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

		if (pd_job_.active) {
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
	constexpr uint32_t kSlot = 0u;
	ComputeBackend *util_be = (eng_.opts_.mode == ExecMode::PrefillAccel)
	                                  ? eng_.secondary_.get()
	                                  : eng_.primary_.get();
	if (int lrc = apply_loras_for_step(
		    eng_.default_active_loras(),
		    /*include_primary=*/eng_.opts_.mode != ExecMode::PrefillAccel,
		    /*include_secondary=*/eng_.opts_.mode == ExecMode::PrefillAccel ||
			    eng_.opts_.mode == ExecMode::LayerSplit ||
			    eng_.opts_.mode == ExecMode::ExpertSplit,
		    err);
	    lrc != 0)
		return lrc;
	int rc = util_be->bind_thread();
	if (rc != 0) {
		set_err(err, "embedding backend bind_thread failed");
		return rc;
	}
	/* The backend that owns the output head also produces the hidden rows. */
	ComputeBackend *head = util_be;
	auto embed_on = [&](ComputeBackend *be) -> int {
		if (token_type_ids != nullptr || eng_.cfg_.is_bidirectional())
			return be->embed_tokens_with_types(ids, token_type_ids, n);
		return be->embed_tokens(ids, n);
	};
	switch (eng_.opts_.mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip:
	case ExecMode::SingleCuda:
	case ExecMode::Speculative:    /* the target model; the draft side is never touched */
	case ExecMode::PrefillDecode:  /* the prefill GPU holds the whole model */
	case ExecMode::PrefillAccel:   /* secondary_ holds the full model [0, n_layers) */
		if (eng_.cfg_.needs_ple_tokens())
			rc = util_be->set_ple_tokens_slot(kSlot, ids, p, n);
		if (rc == 0)
			rc = embed_on(util_be);
		if (rc == 0)
			rc = util_be->run_layer_range_slot(0u, eng_.cfg_.n_layers, kSlot, p, n);
		break;

	case ExecMode::LayerSplit: {
		head = eng_.secondary_.get();
		if (eng_.cfg_.is_inkling2())
			return run_inkling2_layer_split_step(nullptr, kSlot, p, n, ids, false, true, p, {kSlot}, err,
							     hidden_out);
		double h_us    = 0.0;
		uint64_t h_cnt = 0u;
		if (eng_.cfg_.needs_ple_tokens())
			rc = eng_.primary_->set_ple_tokens_slot(kSlot, ids, p, n);
		if (rc == 0)
			rc = embed_on(eng_.primary_.get());
		if (rc == 0)
			rc = eng_.primary_->run_layer_range_slot(0u, eng_.resolved_split_layer_, kSlot, p, n);
		if (rc == 0)
			rc = run_layer_split_handoff(n, p, h_us, h_cnt, err);
		if (rc == 0 && eng_.cfg_.needs_ple_tokens())
			rc = eng_.secondary_->set_ple_tokens_slot(kSlot, ids, p, n);
		if (rc == 0)
			rc = eng_.secondary_->run_layer_range_slot(eng_.resolved_split_layer_, eng_.cfg_.n_layers, kSlot, p, n);
		break;
	}

	case ExecMode::ExpertSplit:
		if (eng_.cfg_.needs_ple_tokens())
			rc = eng_.primary_->set_ple_tokens_slot(kSlot, ids, p, n);
		if (rc == 0)
			rc = embed_on(eng_.primary_.get());
		if (rc == 0)
			rc = run_expert_split_layers(nullptr, kSlot, p, n, {kSlot}, err);
		break;

	default:
		set_err(err, "unsupported ExecMode in embedding");
		return -EINVAL;
	}

	if (rc == 0 && hidden_out) {
		rc = head->bind_thread();
		if (rc == 0)
			rc = head->extract_last_hidden(n, hidden_out);
	}
	if (rc == 0)
		rc = head->sync();
	return rc;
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
	if (const int rb_rc = discard_solo_spec_pipe(err); rb_rc != 0)
		return rb_rc;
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
		const bool dual_kv =
			(eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
		ComputeBackend *util_be = (eng_.opts_.mode == ExecMode::PrefillAccel)
		                                  ? eng_.secondary_.get()
		                                  : eng_.primary_.get();

		/* The engine is idle, so slot 0 is free: run there and give its KV blocks back afterwards. */
		auto reset_slot0 = [&]() {
			if (util_be->bind_thread() == 0)
				util_be->reset_slot(0u);
			if (dual_kv && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->reset_slot(0u);
		};
		reset_slot0();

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

			rc = reserve_slot0_or_grow(util_be, dual_kv, p + n - 1u);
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
		reset_slot0();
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
	if (const int rb_rc = discard_solo_spec_pipe(err); rb_rc != 0)
		return rb_rc;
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
	const bool dual_kv =
		(eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	ComputeBackend *util_be = (eng_.opts_.mode == ExecMode::PrefillAccel)
	                                  ? eng_.secondary_.get()
	                                  : eng_.primary_.get();

	auto reset_slot0 = [&]() {
		if (util_be->bind_thread() == 0)
			util_be->reset_slot(0u);
		if (dual_kv && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
	};
	auto reserve_to = [&](uint32_t last_pos) -> int {
		int rc = reserve_slot0_or_grow(util_be, dual_kv, last_pos);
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

	reset_slot0();
	std::vector<float> last_logits(vocab, 0.0f);
	int rc = 0;

	if (shared_prefix_ok) {
		const uint32_t prefix_len = static_cast<uint32_t>(prefixes[0].size());
		const uint32_t keep_blks = (prefix_len + kKvBlockSize - 1u) >> kKvBlockShift;
		rc = run_causal_seq(prefixes[0].data(), 0u, prefix_len, nullptr);
		for (size_t i = 0u; i < documents.size() && rc == 0; i++) {
			if (i > 0u) {
				if (util_be->bind_thread() == 0)
					util_be->truncate_slot_kv_blocks(0u, keep_blks);
				if (dual_kv && eng_.secondary_->bind_thread() == 0)
					eng_.secondary_->truncate_slot_kv_blocks(0u, keep_blks);
			}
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
			reset_slot0();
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

	reset_slot0();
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

std::unique_ptr<ComputeBackend>
DualGpuEngine::debug_swap_primary_backend(std::unique_ptr<ComputeBackend> be)
{
	if (exec_has_work())
		return be;
	std::unique_ptr<ComputeBackend> prev = std::move(primary_);
	primary_ = std::move(be);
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
	constexpr uint32_t kSlot = 0u;
	const bool skip_ple = (scope_plan != nullptr && scope_plan->disable_lookup);
	const bool on_secondary =
		(eng_.opts_.mode == ExecMode::PrefillAccel) ||
		(use_decode_backend && eng_.opts_.mode == ExecMode::PrefillDecode &&
	         eng_.secondary_ != nullptr);
	if (int lrc = apply_loras_for_step(eng_.default_active_loras(),
	                                   /*include_primary=*/!on_secondary,
	                                   /*include_secondary=*/on_secondary ||
	                                           eng_.opts_.mode == ExecMode::LayerSplit ||
	                                           eng_.opts_.mode == ExecMode::ExpertSplit,
	                                   err);
	    lrc != 0)
		return lrc;
	ComputeBackend *util_be = on_secondary ? eng_.secondary_.get() : eng_.primary_.get();
	int rc = util_be->bind_thread();
	if (rc != 0) {
		set_err(err, "score_sequence backend bind_thread failed");
		return rc;
	}
	ComputeBackend *head = util_be;
	scope::ScopeStepCapture primary_cap;
	scope::ScopeStepCapture secondary_cap;
	const bool want_cap = (scope_plan != nullptr && capture_out != nullptr);
	ScopedBackendScope p_scope(scope_plan ? util_be : nullptr, scope_plan,
	                           want_cap ? &primary_cap : nullptr);
	ScopedBackendScope s_scope((scope_plan && eng_.opts_.mode == ExecMode::LayerSplit)
					   ? eng_.secondary_.get()
					   : nullptr,
				   scope_plan,
				   (want_cap && eng_.opts_.mode == ExecMode::LayerSplit) ? &secondary_cap : nullptr);

	switch (eng_.opts_.mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip:
	case ExecMode::SingleCuda:
	case ExecMode::Speculative:
	case ExecMode::PrefillDecode:
	case ExecMode::PrefillAccel:
		if (eng_.cfg_.needs_ple_tokens() && !skip_ple)
			rc = util_be->set_ple_tokens_slot(kSlot, ids, p, n);
		if (rc == 0)
			rc = util_be->embed_tokens(ids, n);
		if (rc == 0)
			rc = util_be->run_layer_range_slot(0u, eng_.cfg_.n_layers, kSlot, p, n);
		break;

	case ExecMode::LayerSplit: {
		head = eng_.secondary_.get();
		if (eng_.cfg_.is_inkling2()) {
			const uint32_t out_rows = last_token_only ? 1u : n;
			if (logits_out)
				batch_logits_.resize(static_cast<size_t>(out_rows) *
				                     eng_.cfg_.vocab_size);
			rc = run_inkling2_layer_split_step(nullptr, kSlot, p, n, ids,
			                                   logits_out != nullptr, last_token_only,
			                                   p, {kSlot}, err, nullptr);
			if (rc == 0 && logits_out) {
				std::memcpy(logits_out, batch_logits_.data(),
				            static_cast<size_t>(out_rows) * eng_.cfg_.vocab_size *
				                    sizeof(float));
			}
			if (rc == 0 && want_cap) {
				if (eng_.inkling2_segments_.empty()) {
					merge_split_step_captures(primary_cap, secondary_cap,
								  0u, eng_.resolved_split_layer_,
								  eng_.resolved_split_layer_,
								  scope_depth_count(eng_.cfg_),
								  eng_.cfg_, *capture_out);
				} else {
					*capture_out = primary_cap;
					for (const auto &seg : eng_.inkling2_segments_) {
						if (seg.owner_gpu != 1u)
							continue;
						scope::ScopeStepCapture next;
						merge_split_step_captures(*capture_out, secondary_cap,
									  0u, 0u,
									  seg.visit_start, seg.visit_end,
									  eng_.cfg_, next);
						*capture_out = std::move(next);
					}
				}
			}
			return rc;
		}
		double   h_us  = 0.0;
		uint64_t h_cnt = 0u;
		if (eng_.cfg_.needs_ple_tokens() && !skip_ple)
			rc = eng_.primary_->set_ple_tokens_slot(kSlot, ids, p, n);
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(ids, n);
		if (rc == 0)
			rc = eng_.primary_->run_layer_range_slot(0u, eng_.resolved_split_layer_, kSlot, p, n);
		if (rc == 0)
			rc = run_layer_split_handoff(n, p, h_us, h_cnt, err);
		if (rc == 0 && eng_.cfg_.needs_ple_tokens() && !skip_ple)
			rc = eng_.secondary_->set_ple_tokens_slot(kSlot, ids, p, n);
		if (rc == 0)
			rc = eng_.secondary_->run_layer_range_slot(eng_.resolved_split_layer_, eng_.cfg_.n_layers,
								   kSlot, p, n);
		break;
	}

	case ExecMode::ExpertSplit:
		if (eng_.cfg_.needs_ple_tokens() && !skip_ple)
			rc = eng_.primary_->set_ple_tokens_slot(kSlot, ids, p, n);
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(ids, n);
		if (rc == 0)
			rc = run_expert_split_layers(nullptr, kSlot, p, n, {kSlot}, err);
		break;

	default:
		set_err(err, "unsupported ExecMode in score_sequence");
		return -EINVAL;
	}

	if (rc == 0 && logits_out) {
		rc = head->bind_thread();
		if (rc == 0)
			rc = head->final_norm_and_lm_head(n, last_token_only, logits_out);
	}
	if (rc == 0)
		rc = head->sync();
	if (rc == 0 && want_cap) {
		if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
			merge_split_step_captures(primary_cap, secondary_cap,
						  0u, eng_.resolved_split_layer_,
						  eng_.resolved_split_layer_, eng_.cfg_.n_layers,
						  eng_.cfg_, *capture_out);
		} else {
			*capture_out = std::move(primary_cap);
		}
	}
	return rc;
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
	if (const int rb_rc = discard_solo_spec_pipe(err); rb_rc != 0)
		return rb_rc;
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
	const bool     dual_kv    = (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	const uint32_t n_scored   = feed_len - opts.score_start_pos;
	out.target_ids.reserve(n_scored);
	out.target_logprobs.reserve(n_scored);
	out.top_ids.reserve(n_scored);
	out.top_logprobs.reserve(n_scored);

	ComputeBackend *util_be = (eng_.opts_.mode == ExecMode::PrefillAccel)
	                                  ? eng_.secondary_.get()
	                                  : eng_.primary_.get();
	auto reset_slot0 = [&]() {
		if (util_be->bind_thread() == 0)
			util_be->reset_slot(0u);
		if (dual_kv && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
	};
	reset_slot0();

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

		rc = reserve_slot0_or_grow(util_be, dual_kv, p + n - 1u);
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
	reset_slot0();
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
	if (const int rb_rc = discard_solo_spec_pipe(err); rb_rc != 0)
		return rb_rc;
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

	ComputeBackend *util_be = (eng_.opts_.mode == ExecMode::PrefillAccel)
	                                  ? eng_.secondary_.get()
	                                  : eng_.primary_.get();
	const bool dual_kv =
		(eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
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
		if (util_be->bind_thread() == 0)
			util_be->reset_slot(0u);
		if (dual_kv && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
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
			rc = reserve_slot0_or_grow(util_be, dual_kv, p + n - 1u);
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
	if (const int rb_rc = discard_solo_spec_pipe(err); rb_rc != 0)
		return rb_rc;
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
	ComputeBackend *util_be = ((eng_.opts_.mode == ExecMode::PrefillAccel ||
	                            eng_.opts_.mode == ExecMode::PrefillDecode) &&
	                           eng_.secondary_ != nullptr)
	                                  ? eng_.secondary_.get()
	                                  : eng_.primary_.get();
	const bool dual_kv =
		(eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	auto reset_slot0 = [&]() {
		if (util_be->bind_thread() == 0)
			util_be->reset_slot(0u);
		if (dual_kv && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
		eng_.refresh_kv_pool_stats();
	};

	reset_slot0();
	int rc = 0;
	const uint32_t pchunk = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	for (uint32_t p = 0u; p < prefix_len && rc == 0;) {
		const uint32_t n = std::min(pchunk, prefix_len - p);
		rc = reserve_slot0_or_grow(util_be, dual_kv, p + n - 1u);
		if (rc == 0) {
			rc = run_score_chunk(prefix_tokens.data() + p, p, n, nullptr, nullptr, err,
			                     nullptr, /*last_token_only=*/true,
			                     /*use_decode_backend=*/true);
		}
		p += n;
	}
	if (rc == 0)
		rc = reserve_slot0_or_grow(util_be, dual_kv, total_len - 1u);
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
	if (const int rb_rc = discard_solo_spec_pipe(err); rb_rc != 0)
		return rb_rc;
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
	const bool dual_kv =
		(eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	ComputeBackend *util_be = (eng_.opts_.mode == ExecMode::PrefillAccel)
	                                  ? eng_.secondary_.get()
	                                  : eng_.primary_.get();
	ComputeBackend *head = (dual_kv || eng_.opts_.mode == ExecMode::PrefillAccel)
	                               ? eng_.secondary_.get()
	                               : eng_.primary_.get();
	const uint32_t d_model   = eng_.cfg_.d_model;
	const uint32_t rdim      = eng_.cfg_.residual_dim();

	scope::ScopePlan cap_plan;
	if (opts.base_plan)
		cap_plan = *opts.base_plan;
	cap_plan.flags |= scope::kScopeCaptureLens;
	cap_plan.lens_layers = layers;

	auto reset_slot0 = [&]() {
		if (util_be->bind_thread() == 0)
			util_be->reset_slot(0u);
		if (dual_kv && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
	};
	reset_slot0();

	auto reserve_up_to = [&](uint32_t end_pos) -> int {
		int r = reserve_slot0_or_grow(util_be, dual_kv, end_pos);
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
			rc = head->bind_thread();
			if (rc == 0)
				rc = head->collapse_hc_hidden(cap.lens_hidden.data(),
							      static_cast<uint32_t>(layers.size()),
							      collapsed.data());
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

	reset_slot0();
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
	rc = head->bind_thread();
	if (rc == 0)
		rc = head->project_hidden_to_logits(d_model_rows, n_rows, logits_out);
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
