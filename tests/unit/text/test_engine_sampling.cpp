/*
 * Unit tests for extended samplers (min_p, repeat_penalty, typical_p, xtc, dry),
 * ThinkingBudgetConstraint (forced </think>, strict mode, GrammarConstraint
 * composition, checkpoint rollback), and compact JSON -0.0 round-trip stability.
 */

#include "text/grammar.h"
#include "base/json.h"
#include "text/sampling.h"
#include "text/thinking_budget.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

void fail(const char *expr, const char *file, int line, const std::string &msg = "")
{
	std::fprintf(stderr, "FAIL %s:%d: %s%s%s\n", file, line, expr, msg.empty() ? "" : " — ",
	             msg.c_str());
	g_failures++;
}

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond))                                                                       \
			fail(#cond, __FILE__, __LINE__);                                           \
	} while (0)

#define CHECK_NEAR(a, b, tol)                                                                      \
	do {                                                                                       \
		const double _a = static_cast<double>(a);                                          \
		const double _b = static_cast<double>(b);                                          \
		if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (tol))        \
			fail(#a " ~= " #b, __FILE__, __LINE__,                                     \
			     std::to_string(_a) + " vs " + std::to_string(_b));                    \
	} while (0)

/* Simple mock TokenConstraint that allows a configurable subset of token IDs. */
class MockAllowedConstraint final : public TokenConstraint
{
public:
	std::vector<bool> allowed;
	std::vector<int32_t> accepted;
	std::vector<int32_t> saved;
	bool has_saved = false;

	explicit MockAllowedConstraint(std::vector<bool> mask) : allowed(std::move(mask)) {}

	void mask_logits(float *logits, uint32_t vocab_size) override
	{
		const float neg_inf = -std::numeric_limits<float>::infinity();
		for (uint32_t i = 0u; i < vocab_size; i++) {
			if (i < allowed.size() && !allowed[i])
				logits[i] = neg_inf;
		}
	}

	bool accept_token(int32_t token_id) override
	{
		if (token_id < 0 || static_cast<size_t>(token_id) >= allowed.size() ||
		    !allowed[static_cast<size_t>(token_id)])
			return false;
		accepted.push_back(token_id);
		return true;
	}

	void save_checkpoint() override
	{
		saved = accepted;
		has_saved = true;
	}

	void restore_checkpoint() override
	{
		if (has_saved) {
			accepted = saved;
			has_saved = false;
		}
	}
};

void test_json_neg_zero_roundtrip()
{
	for (const char *src : {"-0e8", "-0.0", "[-0e8,-0.0,-0]"}) {
		JsonValue v;
		std::string err;
		CHECK(json_parse(src, v, &err) == 0);
		const std::string c1 = json_stringify(v);
		JsonValue v2;
		CHECK(json_parse(c1, v2, &err) == 0);
		const std::string c2 = json_stringify(v2);
		CHECK(c1 == c2);
		CHECK(c1.find("-0") == std::string::npos);
	}
	/* Python float serialization still distinguishes -0.0. */
	JsonValue neg_zero(-0.0);
	CHECK(json_dumps_python(neg_zero) == "-0.0");
	std::printf("[PASS] json_neg_zero_roundtrip\n");
}

void test_min_p_filtering()
{
	/* Logits yielding softmax probs roughly: [0.60, 0.25, 0.10, 0.05] */
	const std::vector<float> logits = {std::log(0.60f), std::log(0.25f), std::log(0.10f),
	                                   std::log(0.05f)};
	SamplingFilters f;
	f.temperature = 1.0f;
	f.top_k = 0u;
	f.top_p = 1.0f;
	f.min_p = 0.30f; /* threshold = 0.30 * 0.60 = 0.18 -> keeps tokens 0 and 1 */

	std::vector<float> probs;
	build_filtered_probs(logits.data(), static_cast<uint32_t>(logits.size()), f, probs);
	CHECK(probs[0] > 0.0f);
	CHECK(probs[1] > 0.0f);
	CHECK(probs[2] == 0.0f);
	CHECK(probs[3] == 0.0f);
	CHECK_NEAR(probs[0] + probs[1], 1.0, 1e-5);
	CHECK_NEAR(probs[0], 0.60 / 0.85, 1e-4);

	/* min_p = 1.0 always keeps at least top-1 */
	f.min_p = 1.0f;
	build_filtered_probs(logits.data(), static_cast<uint32_t>(logits.size()), f, probs);
	CHECK_NEAR(probs[0], 1.0, 1e-6);
	CHECK(probs[1] == 0.0f);
	std::printf("[PASS] min_p_filtering\n");
}

void test_typical_p_filtering()
{
	/* Probabilities: [0.50, 0.25, 0.20, 0.05] -> H ~= 1.158
	 * -ln(0.50)=0.693 (|d|=0.465), -ln(0.25)=1.386 (|d|=0.228),
	 * -ln(0.20)=1.609 (|d|=0.451), -ln(0.05)=2.996 (|d|=1.838).
	 * Closest to H is token 1 (0.25), then token 2 (0.20), cumulative = 0.45.
	 * With typical_p = 0.40, only tokens 1 and 2 should survive. */
	const std::vector<float> logits = {std::log(0.50f), std::log(0.25f), std::log(0.20f),
	                                   std::log(0.05f)};
	SamplingFilters f;
	f.temperature = 1.0f;
	f.top_k = 0u;
	f.top_p = 1.0f;
	f.typical_p = 0.40f;

	std::vector<float> probs;
	build_filtered_probs(logits.data(), static_cast<uint32_t>(logits.size()), f, probs);
	CHECK(probs[0] == 0.0f);
	CHECK(probs[1] > 0.0f);
	CHECK(probs[2] > 0.0f);
	CHECK(probs[3] == 0.0f);
	CHECK_NEAR(probs[1] + probs[2], 1.0, 1e-5);
	std::printf("[PASS] typical_p_filtering\n");
}

void test_xtc_filtering()
{
	/* Probabilities: [0.45, 0.30, 0.20, 0.05] -> 3 tokens >= 0.15 (0, 1, 2).
	 * XTC with prob=1.0, threshold=0.15 drops tokens 0 and 1, keeping token 2 (lowest >= threshold) and token 3. */
	const std::vector<float> logits = {std::log(0.45f), std::log(0.30f), std::log(0.20f),
	                                   std::log(0.05f)};
	SamplingFilters f;
	f.temperature = 1.0f;
	f.top_k = 0u;
	f.top_p = 1.0f;
	f.xtc_probability = 1.0f;
	f.xtc_threshold = 0.15f;

	std::mt19937_64 rng(123u);
	std::vector<float> probs;
	build_filtered_probs(logits.data(), static_cast<uint32_t>(logits.size()), f, probs, &rng);
	CHECK(probs[0] == 0.0f);
	CHECK(probs[1] == 0.0f);
	CHECK_NEAR(probs[2], 0.20 / 0.25, 1e-4);
	CHECK_NEAR(probs[3], 0.05 / 0.25, 1e-4);

	/* When fewer than 2 tokens meet xtc_threshold, XTC is a no-op. */
	f.xtc_threshold = 0.40f; /* only token 0 >= 0.40 */
	build_filtered_probs(logits.data(), static_cast<uint32_t>(logits.size()), f, probs, &rng);
	CHECK_NEAR(probs[0], 0.45, 1e-4);

	/* When xtc_probability == 0, XTC is a no-op. */
	f.xtc_threshold = 0.15f;
	f.xtc_probability = 0.0f;
	build_filtered_probs(logits.data(), static_cast<uint32_t>(logits.size()), f, probs, &rng);
	CHECK_NEAR(probs[0], 0.45, 1e-4);
	std::printf("[PASS] xtc_filtering\n");
}

void test_repeat_penalty()
{
	const float neg_inf = -std::numeric_limits<float>::infinity();
	std::vector<float> logits = {4.0f, -2.0f, 3.0f, neg_inf, 5.0f};
	SamplingPenalties p;
	p.repeat_penalty = 2.0f;
	p.repeat_last_n =
		3; /* window covers last 3 tokens: {0, 1, 3} (token 2 is outside window) */
	const std::vector<int32_t> recent = {2, 0, 1, 3};
	const std::unordered_map<int32_t, uint32_t> empty_counts;

	apply_sampling_penalties_and_bias(logits.data(), static_cast<uint32_t>(logits.size()), p,
	                                  empty_counts, &recent);
	CHECK_NEAR(logits[0], 2.0, 1e-6);                 /* positive divided by 2 */
	CHECK_NEAR(logits[1], -4.0, 1e-6);                /* negative multiplied by 2 */
	CHECK_NEAR(logits[2], 3.0, 1e-6);                 /* outside repeat_last_n window */
	CHECK(std::isinf(logits[3]) && logits[3] < 0.0f); /* -inf untouched */
	CHECK_NEAR(logits[4], 5.0, 1e-6);                 /* never seen */

	/* repeat_last_n == 0 disables repeat_penalty */
	std::vector<float> logits2 = {4.0f, -2.0f};
	p.repeat_last_n = 0;
	apply_sampling_penalties_and_bias(logits2.data(), 2u, p, empty_counts, &recent);
	CHECK_NEAR(logits2[0], 4.0, 1e-6);
	CHECK_NEAR(logits2[1], -2.0, 1e-6);
	std::printf("[PASS] repeat_penalty\n");
}

void test_dry_penalty()
{
	/* History: [1, 2, 3, 4, 9, 1, 2, 3] where token 9 is a sequence breaker.
	 * Tail ends with [1, 2, 3] (match_len = 3 against index 0..2), next token is 4.
	 * allowed_length = 2 -> penalty = 0.8 * 2.0^(3 - 2) = 1.6 subtracted from logits[4]. */
	std::vector<float> logits = {0.0f, 1.0f, 2.0f,
	                             3.0f, 5.0f, -std::numeric_limits<float>::infinity()};
	SamplingPenalties p;
	p.dry_multiplier = 0.8f;
	p.dry_base = 2.0f;
	p.dry_allowed_length = 2u;
	p.dry_penalty_last_n = -1;
	p.dry_breaker_ids.insert(9);
	const std::vector<int32_t> recent = {1, 2, 3, 4, 9, 1, 2, 3};
	const std::unordered_map<int32_t, uint32_t> empty_counts;

	apply_sampling_penalties_and_bias(logits.data(), static_cast<uint32_t>(logits.size()), p,
	                                  empty_counts, &recent);
	CHECK_NEAR(logits[4], 5.0 - 1.6, 1e-5);
	CHECK_NEAR(logits[1], 1.0, 1e-6);
	CHECK(std::isinf(logits[5]) && logits[5] < 0.0f);

	/* Breaker right inside the matching prefix truncates match_len below allowed_length.
	 * History: [1, 9, 3, 4, 1, 9, 3] -> match stops at breaker 9, so match_len = 1 < 2 -> no penalty. */
	std::vector<float> logits2 = {0.0f, 1.0f, 2.0f, 3.0f, 5.0f};
	const std::vector<int32_t> recent2 = {1, 9, 3, 4, 1, 9, 3};
	apply_sampling_penalties_and_bias(logits2.data(), static_cast<uint32_t>(logits2.size()), p,
	                                  empty_counts, &recent2);
	CHECK_NEAR(logits2[4], 5.0, 1e-6);
	std::printf("[PASS] dry_penalty\n");
}

void test_sampling_validation()
{
	std::string err;
	SamplingPenalties p;
	CHECK(validate_sampling_penalties(p, 100u, &err) == 0);

	p.repeat_penalty = 0.0f;
	CHECK(validate_sampling_penalties(p, 100u, &err) == -EINVAL);
	CHECK(err.find("repeat_penalty") != std::string::npos);
	p.repeat_penalty = 1.0f;

	p.repeat_last_n = -2;
	CHECK(validate_sampling_penalties(p, 100u, &err) == -EINVAL);
	p.repeat_last_n = 64;

	p.dry_base = 0.5f;
	CHECK(validate_sampling_penalties(p, 100u, &err) == -EINVAL);
	p.dry_base = 1.75f;

	p.dry_allowed_length = 0u;
	CHECK(validate_sampling_penalties(p, 100u, &err) == -EINVAL);
	p.dry_allowed_length = 2u;

	SamplingFilters f;
	CHECK(validate_sampling_filters(f, &err) == 0);
	f.min_p = 1.5f;
	CHECK(validate_sampling_filters(f, &err) == -EINVAL);
	f.min_p = 0.05f;
	f.typical_p = 0.0f;
	CHECK(validate_sampling_filters(f, &err) == -EINVAL);
	f.typical_p = 1.0f;
	f.xtc_threshold = 0.6f;
	CHECK(validate_sampling_filters(f, &err) == -EINVAL);
	f.xtc_threshold = 0.1f;
	CHECK(validate_sampling_filters(f, &err) == 0);
	std::printf("[PASS] sampling_validation\n");
}

void test_reasoning_effort_mapping()
{
	auto r = resolve_reasoning_effort("none");
	CHECK(r.valid && !r.enable_thinking && r.budget_tokens == 0 && r.strict_thinking);
	r = resolve_reasoning_effort("minimal");
	CHECK(r.valid && r.enable_thinking && r.budget_tokens == 256 && !r.strict_thinking);
	r = resolve_reasoning_effort("low");
	CHECK(r.valid && r.enable_thinking && r.budget_tokens == 1024);
	r = resolve_reasoning_effort("medium");
	CHECK(r.valid && r.enable_thinking && r.budget_tokens == 4096);
	r = resolve_reasoning_effort("high");
	CHECK(r.valid && r.enable_thinking && r.budget_tokens == 16384);
	r = resolve_reasoning_effort("ultra");
	CHECK(!r.valid);
	std::printf("[PASS] reasoning_effort_mapping\n");
}

void test_thinking_budget_constraint()
{
	/* Vocab: 0=ws, 1=<think>, 2=</think>, 3=nl, 4=word_a, 5=word_b, 6=answer */
	constexpr uint32_t V = 7u;

	/* 1. Strict thinking disabled (budget=0, no prefilled <think>): forbids token 1 on first token. */
	{
		ThinkingBudgetConfig cfg;
		cfg.max_thinking_tokens = 0;
		cfg.strict_thinking = true;
		cfg.open_think_ids = {1};
		cfg.close_think_ids = {2};
		cfg.leading_whitespace = {0};
		ThinkingBudgetConstraint c(cfg);

		std::vector<float> logits(V, 1.0f);
		c.mask_logits(logits.data(), V);
		CHECK(std::isinf(logits[1]) && logits[1] < 0.0f);
		CHECK(std::isfinite(logits[4]));

		/* Leading whitespace keeps strict guard active. */
		CHECK(c.accept_token(0));
		logits.assign(V, 1.0f);
		c.mask_logits(logits.data(), V);
		CHECK(std::isinf(logits[1]) && logits[1] < 0.0f);

		/* Once normal answer token 6 is emitted, token 1 is no longer masked later. */
		CHECK(c.accept_token(6));
		logits.assign(V, 1.0f);
		c.mask_logits(logits.data(), V);
		CHECK(std::isfinite(logits[1]));
	}

	/* 2. Prompt prefilled <think> with budget=0: immediately forces multi-token </think>\n ({2, 3}). */
	{
		ThinkingBudgetConfig cfg;
		cfg.max_thinking_tokens = 0;
		cfg.prompt_prefilled_think = true;
		cfg.open_think_ids = {1};
		cfg.close_think_ids = {2, 3};
		ThinkingBudgetConstraint c(cfg);
		CHECK(c.forced_close_triggered());

		std::vector<float> logits(V, 1.0f);
		c.mask_logits(logits.data(), V);
		for (uint32_t i = 0u; i < V; i++)
			CHECK((i == 2u) ? std::isfinite(logits[i])
			                : (std::isinf(logits[i]) && logits[i] < 0.0f));
		CHECK(c.accept_token(2));

		logits.assign(V, 1.0f);
		c.mask_logits(logits.data(), V);
		for (uint32_t i = 0u; i < V; i++)
			CHECK((i == 3u) ? std::isfinite(logits[i])
			                : (std::isinf(logits[i]) && logits[i] < 0.0f));
		CHECK(c.accept_token(3));

		/* After closing sequence completes, all tokens are open again. */
		logits.assign(V, 1.0f);
		c.mask_logits(logits.data(), V);
		for (uint32_t i = 0u; i < V; i++)
			CHECK(std::isfinite(logits[i]));
	}

	/* 3. Budget N=3 with inner constraint composition + checkpoint rollback. */
	{
		/* Inner mock forbids token 5 everywhere, allows 1, 2, 4, 6. */
		auto inner = std::make_shared<MockAllowedConstraint>(
			std::vector<bool>{true, true, true, true, true, false, true});
		ThinkingBudgetConfig cfg;
		cfg.max_thinking_tokens = 3;
		cfg.open_think_ids = {1};
		cfg.close_think_ids = {2};
		ThinkingBudgetConstraint c(cfg, inner);

		CHECK(c.accept_token(1)); /* enter InThink */
		CHECK(c.accept_token(4)); /* think 1 */
		CHECK(c.accept_token(4)); /* think 2 */
		CHECK(c.thinking_tokens_used() == 2u);
		CHECK(!c.forced_close_triggered());

		/* Save checkpoint before token 3 triggers forced close, then roll back. */
		c.save_checkpoint();
		CHECK(c.accept_token(4)); /* think 3 -> triggers ForcingClose */
		CHECK(c.forced_close_triggered());
		std::vector<float> logits(V, 1.0f);
		c.mask_logits(logits.data(), V);
		CHECK(std::isfinite(logits[2]) && std::isinf(logits[4]) && std::isinf(logits[6]));

		/* Restore checkpoint: should undo think 3 and inner's accepted token. */
		c.restore_checkpoint();
		CHECK(c.thinking_tokens_used() == 2u);
		CHECK(!c.forced_close_triggered());
		CHECK(inner->accepted.size() == 3u);

		/* Now advance to budget again, force </think>, then verify inner mask still enforces token 5 forbidden. */
		CHECK(c.accept_token(4)); /* think 3 -> ForcingClose */
		logits.assign(V, 1.0f);
		c.mask_logits(logits.data(), V);
		CHECK(std::isfinite(logits[2]) && std::isinf(logits[6]));
		CHECK(c.accept_token(2)); /* close complete -> AfterThink */

		logits.assign(V, 1.0f);
		c.mask_logits(logits.data(), V);
		CHECK(std::isfinite(logits[6]));
		CHECK(std::isinf(logits[5]) && logits[5] < 0.0f);
	}

	/* 4. Empty close_think_ids degrades gracefully to no-op. */
	{
		ThinkingBudgetConfig cfg;
		cfg.max_thinking_tokens = 1;
		cfg.prompt_prefilled_think = true;
		ThinkingBudgetConstraint c(cfg);
		CHECK(!c.active());
		std::vector<float> logits(V, 1.0f);
		c.mask_logits(logits.data(), V);
		for (uint32_t i = 0u; i < V; i++)
			CHECK(std::isfinite(logits[i]));
	}

	/* 5. Multi-token partial close-tag recovery: {2, 3}, emit 2 then 2 hitting budget=1 -> forces 3 (not 2). */
	{
		ThinkingBudgetConfig cfg;
		cfg.max_thinking_tokens = 1;
		cfg.prompt_prefilled_think = true;
		cfg.open_think_ids = {1};
		cfg.close_think_ids = {2, 3};
		ThinkingBudgetConstraint c(cfg);

		CHECK(c.accept_token(2)); /* partial close match */
		CHECK(c.accept_token(
			2)); /* mismatch on index 1 counts first 2 as think token, hits budget=1, keeps second 2 as close[0] */
		CHECK(c.forced_close_triggered());
		std::vector<float> logits(V, 1.0f);
		c.mask_logits(logits.data(), V);
		CHECK(std::isfinite(logits[3]));
		CHECK(std::isinf(logits[2]) && logits[2] < 0.0f);
		CHECK(c.accept_token(3));
		logits.assign(V, 1.0f);
		c.mask_logits(logits.data(), V);
		CHECK(std::isfinite(logits[6]));
	}

	/* 6. Strict guard preserves <think> if it is the only finite logit. */
	{
		ThinkingBudgetConfig cfg;
		cfg.max_thinking_tokens = 0;
		cfg.strict_thinking = true;
		cfg.open_think_ids = {1};
		cfg.close_think_ids = {2};
		ThinkingBudgetConstraint c(cfg);
		const float neg_inf = -std::numeric_limits<float>::infinity();
		std::vector<float> logits(V, neg_inf);
		logits[1] = 2.0f;
		c.mask_logits(logits.data(), V);
		CHECK(std::isfinite(logits[1]));
	}
	std::printf("[PASS] thinking_budget_constraint\n");
}

void test_round1_regressions()
{
	/* 1. Large DRY match must never overflow float to -inf. */
	{
		std::vector<int32_t> recent;
		for (int rep = 0; rep < 2; rep++) {
			for (int i = 0; i < 60; i++)
				recent.push_back(1 + (i % 5));
			if (rep == 0)
				recent.push_back(6); /* continuation token */
		}
		std::vector<float> logits(8u, 1.0f);
		SamplingPenalties p;
		p.dry_multiplier = 10.0f;
		p.dry_base = 10.0f;
		p.dry_allowed_length = 2u;
		p.dry_penalty_last_n = -1;
		const std::unordered_map<int32_t, uint32_t> empty_counts;
		apply_sampling_penalties_and_bias(logits.data(),
		                                  static_cast<uint32_t>(logits.size()), p,
		                                  empty_counts, &recent);
		CHECK(std::isfinite(logits[6]));
		CHECK(logits[6] < -1e6f);
	}

	/* 2. XTC with threshold == 0.0 and -inf masked tokens must never assign probability to masked tokens. */
	{
		const float neg_inf = -std::numeric_limits<float>::infinity();
		const std::vector<float> logits = {neg_inf, 2.0f, 1.0f, neg_inf, neg_inf};
		SamplingFilters f;
		f.temperature = 1.0f;
		f.top_k = 40u;
		f.top_p = 1.0f;
		f.xtc_probability = 1.0f;
		f.xtc_threshold = 0.0f;
		std::mt19937_64 rng(7u);
		std::vector<float> probs;
		build_filtered_probs(logits.data(), static_cast<uint32_t>(logits.size()), f, probs,
		                     &rng);
		CHECK(probs[0] == 0.0f);
		CHECK(probs[3] == 0.0f);
		CHECK(probs[4] == 0.0f);
		CHECK_NEAR(probs[2], 1.0, 1e-6);
	}

	/* 3. DRY allowed_length > 256 is rejected consistently with kMaxDryAllowedLength. */
	{
		SamplingPenalties p;
		p.dry_allowed_length = 257u;
		std::string err;
		CHECK(validate_sampling_penalties(p, 100u, &err) == -EINVAL);
	}
	std::printf("[PASS] round1_regressions\n");
}

} /* namespace */

int main()
{
	test_json_neg_zero_roundtrip();
	test_min_p_filtering();
	test_typical_p_filtering();
	test_xtc_filtering();
	test_repeat_penalty();
	test_dry_penalty();
	test_sampling_validation();
	test_reasoning_effort_mapping();
	test_thinking_budget_constraint();
	test_round1_regressions();

	if (g_failures != 0) {
		std::fprintf(stderr, "test_engine_sampling: %d FAILURE(S)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_sampling: ALL TESTS PASSED\n");
	return 0;
}
