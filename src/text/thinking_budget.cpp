/*
 * Cinder Tier 1E: engine/thinking_budget.cpp
 *
 * ThinkingBudgetConstraint implementation, tokenizer tag resolution, and
 * symbolic reasoning_effort tier mapping.
 */
#include "text/thinking_budget.h"

#include <cmath>
#include <limits>
#include <string>

namespace cinder
{

namespace
{

std::vector<int32_t> resolve_exact_tag(const Tokenizer &tok, const std::string &literal)
{
	std::vector<int32_t> ids = tok.encode(literal, /*add_bos=*/false);
	if (ids.empty())
		return {};
	std::string decoded;
	for (int32_t id : ids)
		decoded += tok.decode_token(id);
	if (decoded != literal)
		return {};
	return ids;
}

bool is_ascii_whitespace_only(std::string_view s)
{
	if (s.empty())
		return false;
	for (char c : s) {
		if (c != ' ' && c != '\t' && c != '\n' && c != '\r')
			return false;
	}
	return true;
}

} /* namespace */

ThinkingTokenIds resolve_thinking_token_ids(const Tokenizer &tok)
{
	ThinkingTokenIds out;
	out.open_ids = resolve_exact_tag(tok, "<think>");
	out.close_ids = resolve_exact_tag(tok, "</think>");
	out.close_with_nl_ids = resolve_exact_tag(tok, "</think>\n");

	const uint32_t vocab = tok.vocab_size();
	for (uint32_t id = 0u; id < vocab; id++) {
		const std::string piece = tok.decode_token(static_cast<int32_t>(id));
		if (is_ascii_whitespace_only(piece))
			out.leading_whitespace.insert(static_cast<int32_t>(id));
	}
	return out;
}

ReasoningEffortResolution resolve_reasoning_effort(std::string_view effort)
{
	ReasoningEffortResolution r;
	if (effort == "none") {
		r.valid = true;
		r.enable_thinking = false;
		r.budget_tokens = 0;
		r.strict_thinking = true;
	} else if (effort == "minimal") {
		r.valid = true;
		r.enable_thinking = true;
		r.budget_tokens = 256;
	} else if (effort == "low") {
		r.valid = true;
		r.enable_thinking = true;
		r.budget_tokens = 1024;
	} else if (effort == "medium") {
		r.valid = true;
		r.enable_thinking = true;
		r.budget_tokens = 4096;
	} else if (effort == "high") {
		r.valid = true;
		r.enable_thinking = true;
		r.budget_tokens = 16384;
	}
	return r;
}

ThinkingBudgetConstraint::ThinkingBudgetConstraint(ThinkingBudgetConfig cfg,
                                                   std::shared_ptr<TokenConstraint> inner)
    : cfg_(std::move(cfg)), inner_(std::move(inner))
{
	const bool can_close = !cfg_.close_think_ids.empty();
	const bool can_forbid = cfg_.strict_thinking && cfg_.max_thinking_tokens == 0 &&
	                        !cfg_.open_think_ids.empty();
	const bool has_budget = cfg_.max_thinking_tokens >= 0 && can_close;
	active_ = can_forbid || has_budget;

	if (!active_) {
		state_.phase = Phase::AfterThink;
	} else if (cfg_.prompt_prefilled_think) {
		if (cfg_.max_thinking_tokens == 0 && can_close) {
			state_.phase = Phase::ForcingClose;
			state_.forced_close = true;
		} else {
			state_.phase = Phase::InThink;
		}
	} else {
		state_.phase = Phase::BeforeThink;
	}
}

void ThinkingBudgetConstraint::mask_logits(float *logits, uint32_t vocab_size)
{
	if (!logits || vocab_size == 0u)
		return;

	if (inner_)
		inner_->mask_logits(logits, vocab_size);

	if (!active_)
		return;

	const float neg_inf = -std::numeric_limits<float>::infinity();

	switch (state_.phase) {
	case Phase::BeforeThink: {
		if (cfg_.strict_thinking && cfg_.max_thinking_tokens == 0 &&
		    !cfg_.open_think_ids.empty() &&
		    state_.match_idx + 1u == cfg_.open_think_ids.size()) {
			const int32_t forbid = cfg_.open_think_ids.back();
			if (forbid >= 0 && static_cast<uint32_t>(forbid) < vocab_size &&
			    std::isfinite(logits[forbid])) {
				/* Only mask if at least one other finite token remains legal. */
				bool has_other = false;
				for (uint32_t i = 0u; i < vocab_size; i++) {
					if (i != static_cast<uint32_t>(forbid) &&
					    std::isfinite(logits[i])) {
						has_other = true;
						break;
					}
				}
				if (has_other)
					logits[forbid] = neg_inf;
			}
		}
		break;
	}
	case Phase::InThink:
		break;
	case Phase::ForcingClose: {
		if (state_.close_idx >= cfg_.close_think_ids.size()) {
			state_.phase = Phase::AfterThink;
			break;
		}
		const int32_t forced = cfg_.close_think_ids[state_.close_idx];
		if (forced < 0 || static_cast<uint32_t>(forced) >= vocab_size ||
		    !std::isfinite(logits[forced])) {
			/* Inner grammar or vocab bounds disallow forced close; degrade gracefully. */
			state_.phase = Phase::AfterThink;
			break;
		}
		for (uint32_t i = 0u; i < vocab_size; i++) {
			if (i != static_cast<uint32_t>(forced))
				logits[i] = neg_inf;
		}
		break;
	}
	case Phase::AfterThink:
		break;
	}
}

bool ThinkingBudgetConstraint::accept_token(int32_t token_id)
{
	if (inner_ && !inner_->accept_token(token_id))
		return false;

	if (!active_)
		return true;

	switch (state_.phase) {
	case Phase::BeforeThink: {
		if (!cfg_.open_think_ids.empty() &&
		    token_id == cfg_.open_think_ids[state_.match_idx]) {
			state_.match_idx++;
			if (state_.match_idx == cfg_.open_think_ids.size()) {
				state_.match_idx = 0u;
				if (cfg_.max_thinking_tokens == 0 &&
				    !cfg_.close_think_ids.empty()) {
					state_.phase = Phase::ForcingClose;
					state_.close_idx = 0u;
					state_.forced_close = true;
				} else {
					state_.phase = Phase::InThink;
				}
			}
		} else if (state_.match_idx == 0u && cfg_.leading_whitespace.find(token_id) !=
		                                             cfg_.leading_whitespace.end()) {
			/* Leading whitespace before optional <think> keeps waiting. */
		} else {
			/* First visible non-think content: thinking block did not open. */
			state_.match_idx = 0u;
			state_.phase = Phase::AfterThink;
		}
		break;
	}
	case Phase::InThink: {
		if (!cfg_.close_think_ids.empty() &&
		    token_id == cfg_.close_think_ids[state_.match_idx]) {
			state_.match_idx++;
			if (state_.match_idx == cfg_.close_think_ids.size()) {
				state_.match_idx = 0u;
				state_.phase = Phase::AfterThink;
				break;
			}
			/* Partial multi-token close tag: wait before counting unless it mismatches later. */
			break;
		}
		if (state_.match_idx > 0u) {
			/* Earlier partial match tokens turned out to be normal thinking tokens. */
			state_.think_tokens += state_.match_idx;
			state_.match_idx = 0u;
			if (!cfg_.close_think_ids.empty() && token_id == cfg_.close_think_ids[0]) {
				state_.match_idx = 1u;
				if (state_.match_idx == cfg_.close_think_ids.size()) {
					state_.match_idx = 0u;
					state_.phase = Phase::AfterThink;
					break;
				}
				if (cfg_.max_thinking_tokens >= 0 &&
				    state_.think_tokens >=
				            static_cast<uint32_t>(cfg_.max_thinking_tokens)) {
					state_.match_idx = 0u;
					state_.close_idx =
						1u; /* close_think_ids[0] was just accepted */
					state_.phase = Phase::ForcingClose;
					state_.forced_close = true;
				}
				break;
			}
		}
		state_.think_tokens++;
		if (cfg_.max_thinking_tokens >= 0 &&
		    state_.think_tokens >= static_cast<uint32_t>(cfg_.max_thinking_tokens) &&
		    !cfg_.close_think_ids.empty()) {
			state_.match_idx = 0u;
			state_.close_idx = 0u;
			state_.phase = Phase::ForcingClose;
			state_.forced_close = true;
		}
		break;
	}
	case Phase::ForcingClose: {
		if (state_.close_idx < cfg_.close_think_ids.size() &&
		    token_id == cfg_.close_think_ids[state_.close_idx]) {
			state_.close_idx++;
			if (state_.close_idx >= cfg_.close_think_ids.size())
				state_.phase = Phase::AfterThink;
		} else {
			state_.phase = Phase::AfterThink;
		}
		break;
	}
	case Phase::AfterThink:
		break;
	}
	return true;
}

void ThinkingBudgetConstraint::save_checkpoint()
{
	checkpoint_ = state_;
	has_checkpoint_ = true;
	if (inner_)
		inner_->save_checkpoint();
}

void ThinkingBudgetConstraint::restore_checkpoint()
{
	if (has_checkpoint_) {
		state_ = checkpoint_;
		has_checkpoint_ = false;
	}
	if (inner_)
		inner_->restore_checkpoint();
}

} /* namespace cinder */
