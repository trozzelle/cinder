/*
 * Cinder: tests/test_prediction_cursor.cpp
 *
 * Offline CPU tests for PredictionCursor:
 *   1. Exact full-accept run with bonus-token advancement (zero off-by-one) and exact stats.
 *   2. Localized edit + 3-token anchor priority and 2-token fallback resync.
 *   3. Parked edit-region recovery via on_standard_token() and synced standard fallback steps.
 *   4. Lookahead window bound (256 tokens).
 *   5. <think> close gating.
 *   6. Empty/exhausted behavior, propose(max_draft=0), accepted clamping, and reset().
 */

#include "text/prediction_cursor.h"

#include <cstdio>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
	do {                                                                               \
		if (!(cond)) {                                                             \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
				     (msg));                                               \
			g_failures++;                                                      \
		}                                                                          \
	} while (0)

void test_exact_full_accept_run()
{
	cinder::PredictionCursor cur;
	cur.init({100, 101, 102, 103, 104, 105, 106, 107, 108, 109});

	CHECK(cur.initialized(), "cursor initialized after init");
	CHECK(cur.active(), "cursor active after init");
	CHECK(!cur.exhausted(), "cursor not exhausted after init");

	std::vector<int32_t> drafts{999};
	size_t n = cur.propose(4u, drafts);
	CHECK(n == 4u, "round 1 proposes 4 tokens");
	CHECK((drafts == std::vector<int32_t>{100, 101, 102, 103}), "round 1 drafts match");

	/* Accept all 4 + bonus token 104 -> advances pos to 5 (token 105) */
	cur.on_verify_result(4u, 4u, 104, {100, 101, 102, 103, 104});
	CHECK(cur.active(), "cursor still active after round 1");
	CHECK(!cur.exhausted(), "cursor not exhausted after round 1");
	CHECK(cur.stats().accepted_tokens == 4u, "round 1 accepted_tokens == 4");
	CHECK(cur.stats().rejected_tokens == 0u, "round 1 rejected_tokens == 0");

	n = cur.propose(4u, drafts);
	CHECK(n == 4u, "round 2 proposes 4 tokens");
	CHECK((drafts == std::vector<int32_t>{105, 106, 107, 108}),
	      "round 2 drafts start at 105 (zero off-by-one on bonus token)");

	/* Accept all 4 + bonus token 109 -> reaches end (pos == 10) */
	cur.on_verify_result(4u, 4u, 109, {100, 101, 102, 103, 104, 105, 106, 107, 108, 109});
	CHECK(cur.initialized(), "cursor remains initialized when exhausted");
	CHECK(cur.exhausted(), "cursor exhausted after consuming all tokens");
	CHECK(!cur.active(), "cursor inactive when exhausted");
	CHECK(cur.stats().accepted_tokens == 8u, "round 2 accepted_tokens == 8");
	CHECK(cur.stats().rejected_tokens == 0u, "round 2 rejected_tokens == 0");

	n = cur.propose(4u, drafts);
	CHECK(n == 0u && drafts.empty(), "exhausted cursor proposes 0 and clears out_drafts");

	/* Full accept without bonus token (-1) does not advance past drafted count */
	cur.init({10, 20, 30, 40});
	n = cur.propose(2u, drafts);
	CHECK(n == 2u, "propose 2");
	cur.on_verify_result(2u, 2u, -1, {10, 20});
	n = cur.propose(4u, drafts);
	CHECK((drafts == std::vector<int32_t>{30, 40}),
	      "bonus_token < 0 advances only by accepted count");

	/* accepted > drafted is clamped to drafted */
	cur.on_verify_result(2u, 5u, -1, {10, 20, 30, 40});
	CHECK(cur.stats().accepted_tokens == 4u, "accepted clamped to drafted");
	CHECK(cur.stats().rejected_tokens == 0u, "rejected == 0 after clamping");
	CHECK(cur.exhausted(), "cursor exhausted after clamped accept");
}

void test_localized_edit_and_resync()
{
	/* Case 1: Parked edit region + 2-token anchor recovery via on_standard_token */
	cinder::PredictionCursor cur;
	cur.init({10, 11, 12, 13, 14, 15, 16, 17, 18, 19});

	std::vector<int32_t> drafts;
	CHECK(cur.propose(4u, drafts) == 4u, "initial propose returns 4");

	/* Model accepts [10, 11] and emits bonus/replacement 99 */
	std::vector<int32_t> recent{10, 11, 99};
	cur.on_verify_result(4u, 2u, 99, recent);
	CHECK(cur.stats().accepted_tokens == 2u, "partial accept tracks 2 accepted");
	CHECK(cur.stats().rejected_tokens == 2u, "partial accept tracks 2 rejected");
	CHECK(!cur.active(), "cursor parks during edit region when resync misses");
	CHECK(!cur.exhausted(), "parked cursor is not exhausted");
	CHECK(cur.propose(4u, drafts) == 0u, "parked cursor proposes 0");

	/* Standard decode emits 98, 14, then 15 -> 2-token anchor [14, 15] matches index 4..6 */
	recent.push_back(98);
	cur.on_standard_token(98, recent);
	CHECK(!cur.active(), "still parked after 98");

	recent.push_back(14);
	cur.on_standard_token(14, recent);
	CHECK(!cur.active(), "still parked after single token 14");

	recent.push_back(15);
	cur.on_standard_token(15, recent);
	CHECK(cur.active(), "re-synced on 2-token anchor [14, 15]");

	CHECK(cur.propose(4u, drafts) == 4u, "resumes proposing remaining 4 tokens");
	CHECK((drafts == std::vector<int32_t>{16, 17, 18, 19}),
	      "proposes [16, 17, 18, 19] right after matched anchor [14, 15]");

	/* Case 2: 3-token anchor takes priority over earlier 2-token anchor */
	cur.init({1, 2, 10, 11, 50, 10, 11, 12, 88, 89});
	cur.propose(4u, drafts);
	/* Accept 1 ('1'), mismatch, recent ends with [10, 11, 12] */
	cur.on_verify_result(4u, 1u, 77, {1, 77, 10, 11, 12});
	CHECK(cur.active(), "immediate 3-token resync succeeds inside on_verify_result");
	cur.propose(4u, drafts);
	CHECK((drafts == std::vector<int32_t>{88, 89}),
	      "3-token suffix [10, 11, 12] preferred over earlier 2-token [10, 11]");

	/* Case 3: Synced on_standard_token fallback step advances on match, resyncs/parks on miss */
	cur.init({5, 6, 7, 8, 9});
	cur.on_standard_token(5, {5});
	CHECK(cur.active(), "synced standard match advances pos");
	cur.propose(4u, drafts);
	CHECK((drafts == std::vector<int32_t>{6, 7, 8, 9}), "pos advanced to index 1");
	cur.on_standard_token(999, {5, 999});
	CHECK(!cur.active(), "synced standard mismatch parks when no anchor found");

	/* Case 4: Resync window is bounded to 256 tokens */
	std::vector<int32_t> long_pred(300u, 1);
	long_pred[270] = 42;
	long_pred[271] = 43;
	long_pred[272] = 44;
	cur.init(long_pred);
	cur.on_verify_result(4u, 0u, 99, {99, 42, 43, 44});
	CHECK(!cur.active(), "anchor beyond 256-token window does not match");

	long_pred[253] = 42;
	long_pred[254] = 43;
	long_pred[255] = 44;
	cur.init(long_pred);
	cur.on_verify_result(4u, 0u, 99, {99, 42, 43, 44});
	CHECK(cur.active(), "anchor ending at index 256 inside window matches");
	cur.propose(2u, drafts);
	CHECK((drafts == std::vector<int32_t>{1, 1}), "resumes at index 256");

	/* Case 5: Anchor matching at exact end of prediction exhausts cursor */
	cur.init({10, 20, 30, 40});
	cur.on_verify_result(2u, 0u, 99, {99, 30, 40});
	CHECK(cur.exhausted(), "match ending at pred.size() marks cursor exhausted");
	CHECK(!cur.active(), "exhausted after end-of-pred resync is inactive");
}

void test_think_close_gating()
{
	cinder::PredictionCursor cur;
	cur.init({10, 20, 30}, true, 500);

	CHECK(cur.initialized(), "initialized while waiting for </think>");
	CHECK(!cur.active(), "inactive while waiting for </think>");
	CHECK(!cur.exhausted(), "not exhausted while waiting for </think>");

	std::vector<int32_t> drafts{1};
	CHECK(cur.propose(4u, drafts) == 0u && drafts.empty(),
	      "propose returns 0 while waiting for </think>");

	cur.on_standard_token(1, {1});
	cur.on_standard_token(10, {1, 10}); /* matches pred_[0], must still gate */
	CHECK(!cur.active(), "still inactive before think_close_token_id arrives");
	CHECK(cur.propose(4u, drafts) == 0u, "still proposes 0 before </think>");

	cur.on_standard_token(500, {1, 10, 500});
	CHECK(cur.active(), "active once think_close_token_id arrives");
	CHECK(cur.propose(4u, drafts) == 3u, "begins emitting from pred_[0]");
	CHECK((drafts == std::vector<int32_t>{10, 20, 30}), "emits full prediction from index 0");

	/* wait_for_think_close=true with invalid token id (-1) does not stall */
	cur.init({7, 8}, true, -1);
	CHECK(cur.active(), "invalid think_close_token_id does not gate");
}

void test_empty_exhausted_and_reset()
{
	cinder::PredictionCursor cur;
	CHECK(!cur.initialized(), "default cursor is uninitialized");
	CHECK(!cur.active(), "default cursor is inactive");
	CHECK(cur.exhausted(), "default cursor is exhausted");

	std::vector<int32_t> drafts{1, 2, 3};
	CHECK(cur.propose(4u, drafts) == 0u && drafts.empty(), "default propose returns 0");
	cur.on_standard_token(10, {10}); /* safe no-op */
	CHECK(!cur.active() && cur.exhausted(), "still inactive/exhausted after standard token");

	cur.init({}, true, 500);
	CHECK(!cur.initialized(), "empty prediction is uninitialized");
	CHECK(!cur.active(), "empty prediction is inactive");
	CHECK(cur.exhausted(), "empty prediction is exhausted");
	CHECK(cur.propose(4u, drafts) == 0u, "empty prediction proposes 0");

	cur.init({1, 2, 3});
	CHECK(cur.propose(0u, drafts) == 0u && drafts.empty(), "max_draft == 0 proposes 0");
	cur.on_verify_result(2u, 1u, 99, {1, 99});
	CHECK(cur.stats().accepted_tokens == 1u && cur.stats().rejected_tokens == 1u,
	      "stats accumulated before reset");

	cur.reset();
	CHECK(!cur.initialized(), "reset clears initialized");
	CHECK(!cur.active(), "reset clears active");
	CHECK(cur.exhausted(), "reset marks exhausted");
	CHECK(cur.stats().accepted_tokens == 0u && cur.stats().rejected_tokens == 0u,
	      "reset clears stats");

	cur.init({42});
	CHECK(cur.active(), "cursor reusable after reset");
	CHECK(cur.propose(4u, drafts) == 1u && (drafts == std::vector<int32_t>{42}),
	      "proposes after re-init");
}

void test_bonus_divergence_and_negative_ids()
{
	/* Full draft accept where bonus_token diverges from pred_[pos_] must park or resync. */
	cinder::PredictionCursor cur;
	cur.init({10, 11, 12, 13, 14, 15});
	std::vector<int32_t> drafts;
	CHECK(cur.propose(2u, drafts) == 2u && (drafts == std::vector<int32_t>{10, 11}),
	      "propose first 2 tokens");
	cur.on_verify_result(2u, 2u, 99, {10, 11, 99});
	CHECK(!cur.active(), "diverging bonus token with no anchor match must park cursor");
	CHECK(cur.propose(4u, drafts) == 0u, "parked cursor proposes 0");

	/* Resync when model rejoins [13, 14]. */
	cur.on_standard_token(13, {10, 11, 99, 13});
	CHECK(!cur.active(), "1-token match not yet resynced");
	cur.on_standard_token(14, {10, 11, 99, 13, 14});
	CHECK(cur.active(), "2-token anchor [13, 14] resyncs after bonus divergence");
	CHECK(cur.propose(4u, drafts) == 1u && (drafts == std::vector<int32_t>{15}),
	      "proposes remaining token 15");

	/* Negative token IDs in init() are filtered, and negative token_id in on_standard_token() is ignored. */
	cur.init({-5, 20, -1, 21});
	CHECK(cur.active(), "filtered init stays active");
	CHECK(cur.propose(4u, drafts) == 2u && (drafts == std::vector<int32_t>{20, 21}),
	      "negative ids filtered from prediction_ids");
	cur.on_standard_token(-1, {20});
	CHECK(cur.active(), "negative sentinel in on_standard_token does not park cursor");
	CHECK(cur.propose(4u, drafts) == 2u && (drafts == std::vector<int32_t>{20, 21}),
	      "cursor position unchanged by negative sentinel");
}

} /* namespace */

int main()
{
	test_exact_full_accept_run();
	test_localized_edit_and_resync();
	test_think_close_gating();
	test_empty_exhausted_and_reset();
	test_bonus_divergence_and_negative_ids();

	if (g_failures > 0) {
		std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
		return 1;
	}
	std::printf("PASS: test_prediction_cursor\n");
	return 0;
}
