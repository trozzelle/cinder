/*
 * Cinder: engine/spec_drafter.cpp
 *
 * Concrete SpecDrafter implementations covering External, Mtp, DFlash2, Eagle3,
 * Ngram, and PredictionCursor, plus shared point-mass constraint truncation,
 * hybrid prompt-copy extension, and adaptive draft-length resolution.
 */
#include "runtime/spec/spec_drafter.h"

#include "backend/common/backend.h"
#include "text/sampling.h"
#include "text/token_constraint.h"
#include "text/tokenizer.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <limits>

namespace cinder
{

namespace
{

using SteadyClock = std::chrono::steady_clock;

inline double elapsed_us(SteadyClock::time_point a, SteadyClock::time_point b)
{
	return std::chrono::duration<double, std::micro>(b - a).count();
}

int sync_shared_buf_direction(macrdna_metal_buf_t *shared, BackendKind src, BackendKind dst,
                              size_t offset, size_t bytes)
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

void finalize_point_mass_drafts(const SpecProposeContext &ctx, bool supports_hybrid_copy,
                                SpecProposeOutcome &out)
{
	if (out.tokens.size() > ctx.max_drafts)
		out.tokens.resize(ctx.max_drafts);
	uint32_t k = static_cast<uint32_t>(out.tokens.size());
	if (ctx.stochastic)
		out.draft_probs.resize(k);
	else
		out.draft_probs.clear();

	for (uint32_t i = 0u; i < k; i++) {
		const int32_t d = out.tokens[i];
		if (ctx.stochastic) {
			out.draft_probs[i].assign(ctx.vocab_size, 0.0f);
			if (d >= 0 && static_cast<uint32_t>(d) < ctx.vocab_size)
				out.draft_probs[i][static_cast<size_t>(d)] = 1.0f;
		}
		if (ctx.constraint && (!ctx.constraint->accept_token(d) ||
		                       (ctx.tokenizer && ctx.tokenizer->is_eos(d)))) {
			k = i + 1u;
			out.tokens.resize(k);
			if (ctx.stochastic)
				out.draft_probs.resize(k);
			break;
		}
	}

	if (!ctx.stochastic && !ctx.constraint && k > 0u && supports_hybrid_copy &&
	    ctx.hybrid_copy_allowed && ctx.copy_matcher && ctx.hybrid_cfg &&
	    ctx.hybrid_cfg->enable_prompt_copy && k < ctx.hybrid_cfg->max_verify_window &&
	    ctx.hybrid_max_k > k) {
		std::vector<int32_t> extended(ctx.hybrid_max_k);
		const size_t n_h = arbitrate_hybrid_drafts(*ctx.hybrid_cfg, *ctx.copy_matcher,
		                                           out.tokens.data(), k, ctx.active_slots,
		                                           extended.data(), ctx.hybrid_max_k);
		if (n_h > 0u)
			out.tokens.assign(extended.begin(),
			                  extended.begin() + static_cast<ptrdiff_t>(n_h));
	}
}

void extend_logit_drafts_with_hybrid(const SpecProposeContext &ctx, bool supports_hybrid_copy,
                                     SpecProposeOutcome &out)
{
	const uint32_t k = static_cast<uint32_t>(out.tokens.size());
	if (!ctx.stochastic && !ctx.constraint && k > 0u && supports_hybrid_copy &&
	    ctx.hybrid_copy_allowed && ctx.copy_matcher && ctx.hybrid_cfg &&
	    ctx.hybrid_cfg->enable_prompt_copy && k < ctx.hybrid_cfg->max_verify_window &&
	    ctx.hybrid_max_k > k) {
		std::vector<int32_t> extended(ctx.hybrid_max_k);
		const size_t n_h = arbitrate_hybrid_drafts(*ctx.hybrid_cfg, *ctx.copy_matcher,
		                                           out.tokens.data(), k, ctx.active_slots,
		                                           extended.data(), ctx.hybrid_max_k);
		if (n_h > 0u)
			out.tokens.assign(extended.begin(),
			                  extended.begin() + static_cast<ptrdiff_t>(n_h));
	}
}

template <typename StepFn>
int run_logit_draft_loop(const SpecProposeContext &ctx, uint32_t vocab_size,
                         bool supports_hybrid_copy, SpecProposeOutcome &out, StepFn &&step_fn)
{
	std::vector<float> local_logits;
	std::vector<float> &logits_buf = ctx.scratch_logits ? *ctx.scratch_logits : local_logits;
	if (logits_buf.size() < vocab_size)
		logits_buf.resize(vocab_size);
	if (ctx.stochastic)
		out.draft_probs.resize(ctx.max_drafts);

	int32_t d_in = ctx.anchor_token;
	for (uint32_t i = 0u; i < ctx.max_drafts; i++) {
		const int rc = step_fn(i, d_in, logits_buf.data());
		if (rc != 0)
			return rc;
		if (ctx.constraint)
			ctx.constraint->mask_logits(logits_buf.data(), vocab_size);
		const int32_t next_d =
			sample_token(logits_buf.data(), vocab_size, *ctx.eff_opts, *ctx.rng,
		                     ctx.stochastic ? &out.draft_probs[i] : nullptr);
		out.tokens.push_back(next_d);
		d_in = next_d;
		if (ctx.constraint && (!ctx.constraint->accept_token(next_d) ||
		                       (ctx.tokenizer && ctx.tokenizer->is_eos(next_d)))) {
			if (ctx.stochastic)
				out.draft_probs.resize(out.tokens.size());
			break;
		}
	}
	extend_logit_drafts_with_hybrid(ctx, supports_hybrid_copy, out);
	return 0;
}

class SidecarSpecDrafter final : public SpecDrafter
{
public:
	SidecarSpecDrafter(SidecarDrafterHost &host, SidecarDrafterKind sc_kind,
	                   ComputeBackend *primary)
	    : host_(host), sc_kind_(sc_kind), primary_(primary)
	{
	}

	SpecDrafterKind kind() const override
	{
		return (sc_kind_ == SidecarDrafterKind::DFlash2) ? SpecDrafterKind::DFlash2
		                                                 : SpecDrafterKind::Eagle3;
	}
	DraftMode mode() const override
	{
		return (sc_kind_ == SidecarDrafterKind::DFlash2) ? DraftMode::DFlash2
		                                                 : DraftMode::Eagle3;
	}
	bool supports_batched() const override
	{
		return false;
	}
	bool supports_hybrid_copy() const override
	{
		return true;
	}
	bool fallback_to_plain_on_propose_error() const override
	{
		return true;
	}
	bool uses_target_taps() const override
	{
		return true;
	}

	int arm_slot0_taps(ComputeBackend &target, const std::vector<uint32_t> &tap_layers) override
	{
		int rc = target.bind_thread();
		if (rc == 0)
			rc = target.set_hidden_tap_layers(tap_layers);
		if (rc == 0)
			rc = host_.reset_state();
		if (rc != 0) {
			(void)target.set_hidden_tap_layers({});
			return rc;
		}
		return 0;
	}

	int disarm_slot0_taps(ComputeBackend &target) override
	{
		if (target.bind_thread() == 0) {
			(void)target.set_hidden_tap_layers({});
			(void)host_.reset_state();
		}
		return 0;
	}

	int propose_slot0_round(const SpecProposeContext &ctx, SpecProposeOutcome &out,
	                        std::string *err) override
	{
		out = SpecProposeOutcome{};
		out.counts_draft_time = (ctx.max_drafts > 0u);
		if (ctx.max_drafts == 0u)
			return 0;
		SidecarDraftResult res;
		const int rc = host_.propose(ctx.anchor_token, ctx.pos, ctx.max_drafts, res,
		                             /*want_logits=*/false, err);
		if (rc != 0)
			return rc;
		out.tokens = std::move(res.tokens);
		finalize_point_mass_drafts(ctx, supports_hybrid_copy(), out);
		return 0;
	}

	int commit_prefill_taps(ComputeBackend &target, const int32_t *tokens,
	                        uint32_t n_tokens) override
	{
		int rc = target.bind_thread();
		if (rc == 0)
			rc = host_.commit_taps(tokens, n_tokens);
		return rc;
	}

	int commit_slot0_round(const SpecCommitContext &ctx, SpecCommitOutcome &out,
	                       std::string *err) override
	{
		(void)err;
		out = SpecCommitOutcome{};
		if (ctx.taps_armed && !ctx.done) {
			int rc = primary_ ? primary_->bind_thread() : 0;
			if (rc == 0)
				rc = host_.commit_taps(ctx.verify_tokens, ctx.commit_idx + 1u);
			if (rc != 0) {
				out.tap_commit_failed = true;
				out.tap_commit_rc = rc;
			}
		}
		return 0;
	}

	int rollback_slot0(size_t new_kv_len, std::string *err) override
	{
		return host_.rollback_kv(new_kv_len, err);
	}

	int reset_slot0() override
	{
		return host_.reset_state();
	}

private:
	SidecarDrafterHost &host_;
	SidecarDrafterKind sc_kind_;
	ComputeBackend *primary_ = nullptr;
};

class NgramSpecDrafter final : public SpecDrafter
{
public:
	NgramSpecDrafter(PromptCopyMatcher *matcher, uint32_t min_match)
	    : matcher_(matcher), min_match_(min_match)
	{
	}

	SpecDrafterKind kind() const override
	{
		return SpecDrafterKind::Ngram;
	}
	DraftMode mode() const override
	{
		return DraftMode::Ngram;
	}
	bool supports_batched() const override
	{
		return true;
	}

	int propose_slot0_round(const SpecProposeContext &ctx, SpecProposeOutcome &out,
	                        std::string *err) override
	{
		out = SpecProposeOutcome{};
		out.counts_draft_time = false;
		if (ctx.max_drafts == 0u)
			return 0;
		PromptCopyMatcher *m = ctx.copy_matcher ? ctx.copy_matcher : matcher_;
		if (!m) {
			if (err)
				*err = "no PromptCopyMatcher provided for Ngram proposal";
			return -EINVAL;
		}
		const uint32_t min_m = ctx.copy_matcher ? ctx.ngram_min_match : min_match_;
		out.tokens.resize(ctx.max_drafts);
		const size_t n = m->propose_continuation(min_m, out.tokens.data(), ctx.max_drafts);
		out.tokens.resize(n);
		out.ngram_miss = (n == 0u);
		finalize_point_mass_drafts(ctx, false, out);
		return 0;
	}

	int commit_slot0_round(const SpecCommitContext &ctx, SpecCommitOutcome &out,
	                       std::string *err) override
	{
		(void)ctx;
		(void)err;
		out = SpecCommitOutcome{};
		return 0;
	}

private:
	PromptCopyMatcher *matcher_ = nullptr;
	uint32_t min_match_ = 2u;
};

class PredictionCursorSpecDrafter final : public SpecDrafter
{
public:
	explicit PredictionCursorSpecDrafter(PredictionCursor *cursor) : cursor_(cursor) {}

	SpecDrafterKind kind() const override
	{
		return SpecDrafterKind::PredictionCursor;
	}
	DraftMode mode() const override
	{
		return DraftMode::Ngram;
	}
	bool supports_batched() const override
	{
		return true;
	}

	int propose_slot0_round(const SpecProposeContext &ctx, SpecProposeOutcome &out,
	                        std::string *err) override
	{
		out = SpecProposeOutcome{};
		out.counts_draft_time = false;
		if (ctx.max_drafts == 0u)
			return 0;
		PredictionCursor *c = ctx.pred_cursor ? ctx.pred_cursor : cursor_;
		if (!c) {
			if (err)
				*err = "no PredictionCursor provided for prediction proposal";
			return -EINVAL;
		}
		const size_t n = c->propose(ctx.max_drafts, out.tokens);
		if (n < out.tokens.size())
			out.tokens.resize(n);
		finalize_point_mass_drafts(ctx, false, out);
		return 0;
	}

	int commit_slot0_round(const SpecCommitContext &ctx, SpecCommitOutcome &out,
	                       std::string *err) override
	{
		(void)ctx;
		(void)err;
		out = SpecCommitOutcome{};
		return 0;
	}

private:
	PredictionCursor *cursor_ = nullptr;
};

class MtpSpecDrafter final : public SpecDrafter
{
public:
	MtpSpecDrafter(ComputeBackend *primary, ComputeBackend *draft, macrdna_metal_buf_t *shared,
	               uint32_t mtp_hidden_dim, uint32_t vocab_size, bool wire_f32)
	    : primary_(primary), draft_(draft), shared_(shared), mtp_hidden_dim_(mtp_hidden_dim),
	      vocab_size_(vocab_size), wire_f32_(wire_f32)
	{
	}

	SpecDrafterKind kind() const override
	{
		return SpecDrafterKind::Mtp;
	}
	DraftMode mode() const override
	{
		return DraftMode::Mtp;
	}
	bool supports_batched() const override
	{
		return false;
	}
	bool supports_hybrid_copy() const override
	{
		return true;
	}

	int maintain_on_zero_draft(const SpecProposeContext &ctx, std::string *err) override
	{
		if (!ctx.mtp_has_prev_h || ctx.pos == 0u || !draft_)
			return 0;
		const uint32_t mtp_pos = ctx.pos - 1u;
		int rc = draft_->run_mtp_step(&ctx.anchor_token, mtp_pos, 1u, shared_,
		                              ctx.cur_mtp_h_offset, wire_f32_, nullptr);
		if (rc == 0)
			rc = draft_->sync();
		if (rc != 0 && err)
			*err = "speculative MTP KV maintenance failed (" + std::to_string(rc) + ")";
		return rc;
	}

	int propose_slot0_round(const SpecProposeContext &ctx, SpecProposeOutcome &out,
	                        std::string *err) override
	{
		out = SpecProposeOutcome{};
		out.counts_draft_time = (ctx.max_drafts > 0u);
		if (ctx.max_drafts == 0u)
			return 0;
		if (!draft_ || !ctx.eff_opts || !ctx.rng) {
			if (err)
				*err = "MTP proposal context is incomplete";
			return -EINVAL;
		}
		const uint32_t V = (ctx.vocab_size > 0u) ? ctx.vocab_size : vocab_size_;
		return run_logit_draft_loop(
			ctx, V, true, out, [&](uint32_t i, int32_t d_in, float *logits) {
				const uint32_t mtp_pos = (ctx.pos > 0u) ? (ctx.pos - 1u + i) : i;
				int rc = draft_->run_mtp_step(
					&d_in, mtp_pos, 1u, (i == 0u) ? shared_ : nullptr,
					(i == 0u) ? ctx.cur_mtp_h_offset : 0u, wire_f32_, logits);
				if (rc == 0)
					rc = draft_->sync();
				if (rc != 0 && err)
					*err = "speculative draft step failed (" +
					       std::to_string(rc) + ")";
				return rc;
			});
	}

	int commit_slot0_round(const SpecCommitContext &ctx, SpecCommitOutcome &out,
	                       std::string *err) override
	{
		out = SpecCommitOutcome{};
		if (!primary_ || !draft_) {
			if (err)
				*err = "speculative MTP backend is null";
			return -EINVAL;
		}
		const size_t elem_bytes = wire_f32_ ? sizeof(float) : sizeof(uint16_t);
		const size_t h_row_bytes = static_cast<size_t>(mtp_hidden_dim_) * elem_bytes;
		const auto th0 = SteadyClock::now();
		int rc = primary_->bind_thread();
		if (rc == 0)
			rc = primary_->export_mtp_hidden(shared_, 0u, ctx.K + 1u, wire_f32_);
		if (rc == 0)
			rc = primary_->sync();
		if (rc == 0)
			rc = sync_shared_buf_direction(
				shared_, primary_->kind(), draft_->kind(), 0u,
				static_cast<size_t>(ctx.K + 1u) * h_row_bytes);
		const auto th1 = SteadyClock::now();
		out.handoff_us = elapsed_us(th0, th1);
		out.handoff_count = 1u;
		if (rc != 0) {
			if (err)
				*err = "speculative MTP export_mtp_hidden failed";
			return rc;
		}
		out.next_mtp_h_offset = static_cast<size_t>(ctx.commit_idx) * h_row_bytes;
		out.next_mtp_has_prev_h = true;

		if (ctx.commit_idx > 0u) {
			rc = draft_->bind_thread();
			if (rc == 0) {
				rc = draft_->run_mtp_step(ctx.verify_tokens + 1u, ctx.slot_pos,
				                          ctx.commit_idx, shared_, 0u, wire_f32_,
				                          nullptr);
			}
			if (rc == 0)
				rc = draft_->sync();
			if (rc != 0) {
				if (err)
					*err = "speculative MTP KV refresh failed (" +
					       std::to_string(rc) + ")";
				return rc;
			}
		}
		return 0;
	}

private:
	ComputeBackend *primary_ = nullptr;
	ComputeBackend *draft_ = nullptr;
	macrdna_metal_buf_t *shared_ = nullptr;
	uint32_t mtp_hidden_dim_ = 0u;
	uint32_t vocab_size_ = 0u;
	bool wire_f32_ = false;
};

class ExternalSpecDrafter final : public SpecDrafter
{
public:
	ExternalSpecDrafter(ComputeBackend *draft, const ModelConfig *draft_cfg)
	    : draft_(draft), draft_cfg_(draft_cfg)
	{
	}

	SpecDrafterKind kind() const override
	{
		return SpecDrafterKind::External;
	}
	DraftMode mode() const override
	{
		return DraftMode::External;
	}
	bool supports_batched() const override
	{
		return false;
	}
	bool owns_secondary_kv_blocks() const override
	{
		return true;
	}

	uint32_t max_round_drafts(uint32_t requested_max_drafts) const override
	{
		const uint32_t max_pkt_k = static_cast<uint32_t>(
			(MACRDNA_METAL_PAGE_SIZE - sizeof(uint32_t)) / sizeof(int32_t));
		return std::min(requested_max_drafts, max_pkt_k);
	}

	int prepare_round_state(bool draft_zero_replay, bool draft_has_recurrent,
	                        std::string *err) override
	{
		if (!draft_ || draft_zero_replay || !draft_has_recurrent)
			return 0;
		int rc = draft_->bind_thread();
		if (rc == 0)
			rc = draft_->snapshot_recurrent_state();
		if (rc != 0 && err)
			*err = "speculative draft snapshot_recurrent_state failed";
		return rc;
	}

	int propose_slot0_round(const SpecProposeContext &ctx, SpecProposeOutcome &out,
	                        std::string *err) override
	{
		out = SpecProposeOutcome{};
		out.counts_draft_time = (ctx.max_drafts > 0u);
		if (ctx.max_drafts == 0u)
			return 0;
		if (!draft_ || !draft_cfg_ || !ctx.eff_opts || !ctx.rng) {
			if (err)
				*err = "external draft proposal context is incomplete";
			return -EINVAL;
		}
		const uint32_t V = (ctx.vocab_size > 0u) ? ctx.vocab_size : draft_cfg_->vocab_size;
		return run_logit_draft_loop(
			ctx, V, false, out, [&](uint32_t i, int32_t d_in, float *logits) {
				int rc = 0;
				if (draft_cfg_->needs_ple_tokens())
					rc = draft_->set_ple_tokens(&d_in, ctx.pos + i, 1u);
				if (rc == 0)
					rc = draft_->embed_tokens(&d_in, 1u);
				if (rc == 0)
					rc = draft_->run_layer_range(0u, draft_cfg_->n_layers,
				                                     ctx.pos + i, 1u);
				if (rc == 0)
					rc = draft_->final_norm_and_lm_head(1u, true, logits);
				if (rc == 0)
					rc = draft_->sync();
				if (rc != 0 && err)
					*err = "speculative draft step failed (" +
					       std::to_string(rc) + ")";
				return rc;
			});
	}

	int commit_slot0_round(const SpecCommitContext &ctx, SpecCommitOutcome &out,
	                       std::string *err) override
	{
		out = SpecCommitOutcome{};
		if (!draft_ || !draft_cfg_) {
			if (err)
				*err = "external draft backend is null";
			return -EINVAL;
		}
		const uint32_t accepted_len = ctx.commit_idx + 1u;
		if (ctx.commit_idx == ctx.K) {
			if (!ctx.verify_tokens) {
				if (err)
					*err = "verify_tokens is null";
				return -EINVAL;
			}
			int rc = draft_->bind_thread();
			if (rc == 0) {
				if (ctx.K > 0u && ctx.draft_zero_replay)
					rc = draft_->commit_recurrent_slot(ctx.K - 1u);
				const int32_t last_d = ctx.verify_tokens[ctx.K];
				if (rc == 0 && draft_cfg_->needs_ple_tokens())
					rc = draft_->set_ple_tokens(&last_d, ctx.slot_pos + ctx.K,
					                            1u);
				if (rc == 0)
					rc = draft_->embed_tokens(&last_d, 1u);
				if (rc == 0)
					rc = draft_->run_layer_range(0u, draft_cfg_->n_layers,
					                             ctx.slot_pos + ctx.K, 1u);
				if (rc == 0 && ctx.draft_zero_replay)
					rc = draft_->commit_recurrent_slot(0u);
				if (rc == 0)
					rc = draft_->sync();
			}
			if (rc != 0 && err)
				*err = "speculative draft state sync failed";
			return rc;
		}
		if (ctx.draft_zero_replay) {
			int rc = draft_->bind_thread();
			if (rc == 0)
				rc = draft_->commit_recurrent_slot(ctx.commit_idx);
			if (rc != 0 && err)
				*err = "speculative draft state sync failed";
			return rc;
		}
		if (accepted_len < ctx.K && ctx.draft_has_recurrent) {
			return sync_recurrent_after_verify(*draft_, *draft_cfg_, ctx.verify_tokens,
			                                   accepted_len, ctx.slot_pos, err);
		}
		return 0;
	}

	void truncate_kv_on_reject(uint32_t keep_blks) override
	{
		if (draft_ && draft_->bind_thread() == 0)
			draft_->truncate_slot_kv_blocks(0u, keep_blks);
	}

private:
	ComputeBackend *draft_ = nullptr;
	const ModelConfig *draft_cfg_ = nullptr;
};

} /* namespace */

int sync_recurrent_after_verify(ComputeBackend &be, const ModelConfig &cfg,
                                const int32_t *verify_tokens, uint32_t accepted_len,
                                uint32_t pos_before_round, std::string *err)
{
	if (accepted_len == 0u)
		return 0;
	if (!verify_tokens) {
		if (err)
			*err = "verify_tokens is null";
		return -EINVAL;
	}
	int rc = be.bind_thread();
	if (rc == 0)
		rc = be.rollback_recurrent_state();
	if (rc == 0 && cfg.needs_ple_tokens())
		rc = be.set_ple_tokens(verify_tokens, pos_before_round, accepted_len);
	if (rc == 0)
		rc = be.embed_tokens(verify_tokens, accepted_len);
	if (rc == 0)
		rc = be.run_layer_range(0u, cfg.n_layers, pos_before_round, accepted_len);
	if (rc == 0)
		rc = be.sync();
	if (rc != 0 && err)
		*err = "speculative draft state sync failed";
	return rc;
}

uint32_t resolve_adaptive_draft_k(const EngineOptions &opts, const AdaptiveDraftController &ctrl,
                                  uint32_t hard_max_k, uint32_t active_slots,
                                  bool &adaptive_backed_off)
{
	adaptive_backed_off = false;
	if (!opts.adaptive_draft.enabled || hard_max_k == 0u)
		return hard_max_k;
	const uint32_t adapt_k =
		ctrl.current_k(active_slots, opts.hybrid_draft.max_spec_concurrency);
	if (adapt_k < hard_max_k) {
		adaptive_backed_off = (adapt_k == 0u);
		return adapt_k;
	}
	return hard_max_k;
}

std::unique_ptr<SpecDrafter> make_sidecar_spec_drafter(SidecarDrafterHost &host,
                                                       SidecarDrafterKind kind,
                                                       ComputeBackend *primary)
{
	return std::make_unique<SidecarSpecDrafter>(host, kind, primary);
}

std::unique_ptr<SpecDrafter> make_ngram_spec_drafter(PromptCopyMatcher *matcher, uint32_t min_match)
{
	return std::make_unique<NgramSpecDrafter>(matcher, min_match);
}

std::unique_ptr<SpecDrafter> make_prediction_cursor_spec_drafter(PredictionCursor *cursor)
{
	return std::make_unique<PredictionCursorSpecDrafter>(cursor);
}

std::unique_ptr<SpecDrafter> make_mtp_spec_drafter(ComputeBackend *primary, ComputeBackend *draft,
                                                   macrdna_metal_buf *shared,
                                                   uint32_t mtp_hidden_dim, uint32_t vocab_size,
                                                   bool wire_f32)
{
	return std::make_unique<MtpSpecDrafter>(primary, draft, shared, mtp_hidden_dim, vocab_size,
	                                        wire_f32);
}

std::unique_ptr<SpecDrafter> make_external_spec_drafter(ComputeBackend *draft,
                                                        const ModelConfig *draft_cfg)
{
	return std::make_unique<ExternalSpecDrafter>(draft, draft_cfg);
}

} /* namespace cinder */
