/*
 * Cinder Tier 1E: engine/thinking_budget.h
 *
 * Composable TokenConstraint that enforces per-request thinking token budgets
 * (Anthropic thinking.budget_tokens, OpenAI/Responses reasoning_effort,
 * Ollama think, and server --thinking-token-budget / --strict-thinking) by
 * forcing the tokenizer's closing </think> token sequence on budget exhaustion
 * and optionally forbidding unsolicited <think> blocks when thinking is off.
 *
 * Composes cleanly around any inner TokenConstraint (e.g. GrammarConstraint for
 * JSON Schema / forced tool calling) and supports zero-allocation
 * save_checkpoint() / restore_checkpoint() rollback for speculative decoding.
 */
#ifndef CINDER_ENGINE_THINKING_BUDGET_H
#define CINDER_ENGINE_THINKING_BUDGET_H

#include "text/token_constraint.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <memory>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace cinder
{

struct ThinkingTokenIds {
	std::vector<int32_t> open_ids;                  /* token IDs for "<think>" */
	std::vector<int32_t> close_ids;                 /* token IDs for "</think>" */
	std::vector<int32_t> close_with_nl_ids;         /* token IDs for "</think>\n" (optional) */
	std::unordered_set<int32_t> leading_whitespace; /* pure ASCII whitespace token IDs */
};

/*
 * Resolves exact token ID sequences for "<think>", "</think>", and "</think>\n" from tok,
 * verifying round-trip decode equality so models without those literals degrade cleanly.
 */
ThinkingTokenIds resolve_thinking_token_ids(const Tokenizer &tok);

/* Symbolic reasoning_effort / think tier resolution shared across HTTP protocols. */
struct ReasoningEffortResolution {
	bool valid = false;
	bool enable_thinking = true;
	int32_t budget_tokens = -1;
	bool strict_thinking = false;
};

/*
 * Resolves symbolic reasoning effort ("none", "minimal", "low", "medium", "high").
 * Case-sensitive to match API contracts; returns valid = false for unrecognized strings.
 */
ReasoningEffortResolution resolve_reasoning_effort(std::string_view effort);

struct ThinkingBudgetConfig {
	int32_t max_thinking_tokens = -1;    /* -1 = unlimited, >= 0 = cap */
	bool strict_thinking = false;        /* forbid <think> when disabled */
	bool prompt_prefilled_think = false; /* prompt ends inside an open <think> */
	std::vector<int32_t> open_think_ids;
	std::vector<int32_t> close_think_ids;
	std::unordered_set<int32_t> leading_whitespace; /* optional: tolerated before <think> */
};

class ThinkingBudgetConstraint final : public TokenConstraint
{
public:
	ThinkingBudgetConstraint(ThinkingBudgetConfig cfg,
	                         std::shared_ptr<TokenConstraint> inner = nullptr);

	void mask_logits(float *logits, uint32_t vocab_size) override;
	bool accept_token(int32_t token_id) override;
	void save_checkpoint() override;
	void restore_checkpoint() override;

	uint32_t thinking_tokens_used() const
	{
		return state_.think_tokens;
	}
	bool forced_close_triggered() const
	{
		return state_.forced_close;
	}
	bool active() const
	{
		return active_;
	}

private:
	enum class Phase : uint8_t {
		BeforeThink = 0,
		InThink = 1,
		ForcingClose = 2,
		AfterThink = 3,
	};

	struct State {
		Phase phase = Phase::BeforeThink;
		uint32_t think_tokens = 0u;
		uint32_t match_idx = 0u;
		uint32_t close_idx = 0u;
		bool forced_close = false;
	};

	ThinkingBudgetConfig cfg_;
	std::shared_ptr<TokenConstraint> inner_;
	bool active_ = false;
	State state_{};
	State checkpoint_{};
	bool has_checkpoint_ = false;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_THINKING_BUDGET_H */
