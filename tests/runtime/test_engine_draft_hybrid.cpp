/*
 * Cinder: tests/test_engine_draft_hybrid.cpp
 *
 * Unit tests for PromptCopyMatcher and arbitrate_hybrid_drafts:
 *   1. Short (< 8 token) coincidental matches rejected
 *   2. >= 8 token match with drafter agreement promotes up to 16 tokens
 *   3. >= 8 token match with drafter disagreement keeps neural drafts
 *   4. Neural draft block ending on a >= 8 token history match appends copied tail
 *   5. active_slots >= max_spec_concurrency disables speculation (returns 0)
 *   6. Truncate / rollback + preference for longest / most recent match
 */

#include "runtime/spec/draft_hybrid.h"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

void test_short_match_rejected()
{
	PromptCopyMatcher m;
	/* 4-token indentation block appears earlier followed by 12 tokens, then repeats at tail. */
	std::vector<int32_t> hist = {
		10, 11, 12, 13, /* 4-token indentation */
		100, 101, 102, 103, 104, 105, 106, 107,
		999, 998,
		10, 11, 12, 13  /* same 4-token prefix, < 8 tokens */
	};
	m.append_tokens(hist.data(), hist.size());

	int32_t out[16] = {};
	CHECK(m.propose_continuation(8u, out, 16u) == 0u,
	      "< 8 token coincidental match must be rejected");

	HybridDraftConfig cfg;
	int32_t neural[3] = {500, 501, 502};
	int32_t drafted[16] = {};
	const size_t n = arbitrate_hybrid_drafts(cfg, m, neural, 3u, 0u, drafted, 16u);
	CHECK(n == 3u, "short match keeps neural drafts");
	CHECK(drafted[0] == 500 && drafted[1] == 501 && drafted[2] == 502,
	      "neural draft tokens preserved");
}

void test_agreement_promotes_to_16()
{
	PromptCopyMatcher m;
	/* 10-token anchor + 20-token continuation, followed by the same 10-token anchor. */
	std::vector<int32_t> hist;
	for (int32_t i = 0; i < 10; i++)
		hist.push_back(1000 + i);
	for (int32_t i = 0; i < 20; i++)
		hist.push_back(2000 + i);
	hist.push_back(777);
	for (int32_t i = 0; i < 10; i++)
		hist.push_back(1000 + i);
	m.append_tokens(hist.data(), hist.size());

	HybridDraftConfig cfg; /* copy_agree_tokens = 1, max_verify_window = 16 */
	int32_t neural[3] = {2000, 9999, 9998}; /* agrees on token 0 */
	int32_t drafted[16] = {};
	const size_t n = arbitrate_hybrid_drafts(cfg, m, neural, 3u, 0u, drafted, 16u);
	CHECK(n == 16u, "agreement promotes prompt copy to full 16-row verify window");
	for (int32_t i = 0; i < 16; i++)
		CHECK(drafted[i] == 2000 + i, "promoted token matches history continuation");

	/* Multi-token agreement (--draft-hybrid-agree 2) */
	cfg.copy_agree_tokens = 2u;
	CHECK(arbitrate_hybrid_drafts(cfg, m, neural, 3u, 0u, drafted, 16u) == 3u,
	      "agree=2 rejects when only token 0 agrees");
	neural[1] = 2001;
	CHECK(arbitrate_hybrid_drafts(cfg, m, neural, 3u, 0u, drafted, 16u) == 16u,
	      "agree=2 promotes when tokens 0 and 1 agree");
}

void test_disagreement_keeps_neural()
{
	PromptCopyMatcher m;
	std::vector<int32_t> hist;
	for (int32_t i = 0; i < 8; i++)
		hist.push_back(300 + i);
	for (int32_t i = 0; i < 16; i++)
		hist.push_back(400 + i);
	for (int32_t i = 0; i < 8; i++)
		hist.push_back(300 + i);
	m.append_tokens(hist.data(), hist.size());

	HybridDraftConfig cfg;
	int32_t neural[4] = {901, 902, 903, 904}; /* disagrees with 400 */
	int32_t drafted[16] = {};
	const size_t n = arbitrate_hybrid_drafts(cfg, m, neural, 4u, 1u, drafted, 16u);
	CHECK(n == 4u, "disagreement keeps neural drafts");
	for (int i = 0; i < 4; i++)
		CHECK(drafted[i] == 901 + i, "kept neural draft token matches");
}

void test_tail_append_after_neural()
{
	PromptCopyMatcher m;
	/* History contains [10..17] followed by [50..69], then ends with [10..13] (only 4 tokens). */
	std::vector<int32_t> hist;
	for (int32_t i = 0; i < 8; i++)
		hist.push_back(10 + i);
	for (int32_t i = 0; i < 20; i++)
		hist.push_back(50 + i);
	hist.push_back(888);
	for (int32_t i = 0; i < 4; i++)
		hist.push_back(10 + i);
	m.append_tokens(hist.data(), hist.size());

	/* Neural drafts supply the remaining 4 tokens [14..17], completing the 8-token match! */
	HybridDraftConfig cfg;
	int32_t neural[4] = {14, 15, 16, 17};
	int32_t drafted[16] = {};
	const size_t n = arbitrate_hybrid_drafts(cfg, m, neural, 4u, 0u, drafted, 16u);
	CHECK(n == 16u, "neural tail completing >= 8-token match appends copied tail up to 16");
	for (int i = 0; i < 4; i++)
		CHECK(drafted[i] == 14 + i, "leading neural drafts preserved");
	for (int i = 0; i < 12; i++)
		CHECK(drafted[4 + i] == 50 + i, "appended tail matches history continuation");
}

void test_concurrency_cutoff()
{
	PromptCopyMatcher m;
	std::vector<int32_t> hist;
	for (int32_t i = 0; i < 8; i++)
		hist.push_back(700 + i);
	for (int32_t i = 0; i < 16; i++)
		hist.push_back(800 + i);
	for (int32_t i = 0; i < 8; i++)
		hist.push_back(700 + i);
	m.append_tokens(hist.data(), hist.size());

	HybridDraftConfig cfg; /* max_spec_concurrency = 4 */
	int32_t neural[3] = {800, 801, 802};
	int32_t drafted[16] = {};
	CHECK(arbitrate_hybrid_drafts(cfg, m, neural, 3u, 3u, drafted, 16u) == 16u,
	      "active_slots < 4 allows speculation");
	CHECK(arbitrate_hybrid_drafts(cfg, m, neural, 3u, 4u, drafted, 16u) == 0u,
	      "active_slots == 4 disables speculation");
	CHECK(arbitrate_hybrid_drafts(cfg, m, neural, 3u, 8u, drafted, 16u) == 0u,
	      "active_slots > 4 disables speculation");
}

void test_truncate_and_longest_recent_preference()
{
	PromptCopyMatcher m;
	/* Occurrence 1 (len 10): [1,2, 10..17] -> [500, 501]
	 * Occurrence 2 (len 8, more recent): [9,9, 10..17] -> [600, 601]
	 * Occurrence 3 (len 10, more recent than 1): [1,2, 10..17] -> [700, 701] */
	std::vector<int32_t> hist = {
		1, 2, 10, 11, 12, 13, 14, 15, 16, 17, 500, 501,
		9, 9, 10, 11, 12, 13, 14, 15, 16, 17, 600, 601,
		1, 2, 10, 11, 12, 13, 14, 15, 16, 17, 700, 701,
		1, 2, 10, 11, 12, 13, 14, 15, 16, 17
	};
	m.append_tokens(hist.data(), hist.size());

	int32_t out[8] = {};
	size_t n = m.propose_continuation(8u, out, 8u);
	CHECK(n >= 2u && out[0] == 700 && out[1] == 701,
	      "prefers longest match (10 > 8) and most recent among ties (700 over 500)");

	/* Truncate back past occurrence 3 and re-query: must cleanly find occurrence 1 (500)
	 * without reading stale hash entries! */
	m.truncate(24u); /* keeps [0..23], ends at [600, 601] */
	CHECK(m.history_len() == 24u, "truncate updates history_len");
	std::vector<int32_t> tail = {1, 2, 10, 11, 12, 13, 14, 15, 16, 17};
	m.append_tokens(tail.data(), tail.size());
	n = m.propose_continuation(8u, out, 8u);
	CHECK(n >= 2u && out[0] == 500 && out[1] == 501,
	      "after truncate, stale entries are gone and occurrence 1 (500) is matched");

	m.reset();
	CHECK(m.history_len() == 0u, "reset clears history");
	CHECK(m.propose_continuation(8u, out, 8u) == 0u, "empty matcher proposes nothing");
}

} /* namespace */

int main()
{
	test_short_match_rejected();
	test_agreement_promotes_to_16();
	test_disagreement_keeps_neural();
	test_tail_append_after_neural();
	test_concurrency_cutoff();
	test_truncate_and_longest_recent_preference();

	if (g_fails == 0) {
		std::printf("[PASS] test_engine_draft_hybrid\n");
		return 0;
	}
	std::fprintf(stderr, "[FAIL] test_engine_draft_hybrid: %d failure(s)\n", g_fails);
	return 1;
}
