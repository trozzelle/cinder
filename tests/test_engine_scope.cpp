/*
 * Cinder Scope: tests/test_engine_scope.cpp
 *
 * Offline CPU unit & DualGpuEngine tests for Wave 1 PR 1.1:
 *   - ScopePlan active / intervention predicates
 *   - Shannon entropy math inside compute_token_logprob()
 *   - ComputeBackend default no-op / -ENOTSUP scope hooks
 *   - DualGpuEngine prefill & per-token scope observer callbacks
 *   - Decoupled scope top-10 runners-up when client include_logprobs == false
 *     and exact top_logprobs trimming when client requests smaller top_logprobs
 *   - StopSequenceFilter holdback alignment for scope token events
 */
#include "backend.h"
#include "inkling2_synth.h"
#include "sampling.h"
#include "scheduler.h"
#include "scope_types.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, std::string(msg).c_str()); \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

class ScopedTempFile {
public:
	explicit ScopedTempFile(std::string p) : path_(std::move(p)) {}
	~ScopedTempFile()
	{
		if (!path_.empty())
			::unlink(path_.c_str());
	}
	const std::string &path() const { return path_; }

private:
	std::string path_;
};

void test_scope_plan_predicates()
{
	scope::ScopePlan empty;
	CHECK(!empty.active(), "default ScopePlan must be inactive");
	CHECK(!empty.has_intervention(), "default ScopePlan must have no intervention");

	scope::ScopePlan traced;
	traced.flags = scope::kScopeCaptureTokenStats;
	CHECK(traced.active(), "traced plan must be active");
	CHECK(!traced.has_intervention(), "trace-only plan must not be an intervention");

	scope::ScopePlan steered;
	scope::SteerOp op;
	op.layer = 3u;
	op.add_vec = {0.5f, -0.5f};
	steered.steer_ops.push_back(op);
	steered.steer_signature = 0x1234u;
	CHECK(steered.active(), "steered plan must be active");
	CHECK(steered.has_intervention(), "steered plan must mark intervention");

	scope::ScopePlan nolookup;
	nolookup.disable_lookup = true;
	CHECK(nolookup.active(), "disable_lookup plan must be active");
	CHECK(nolookup.has_intervention(), "disable_lookup must mark intervention");
}

void test_entropy_computation()
{
	const float inf = std::numeric_limits<float>::infinity();
	const float logits_uniform[5] = {1.0f, 1.0f, 1.0f, 1.0f, -inf};
	TokenLogprob lp = compute_token_logprob(logits_uniform, 5u, 0, 4u);
	const float expected_h = std::log(4.0f);
	CHECK(std::fabs(lp.entropy - expected_h) < 1e-5f,
	      "uniform 4-way entropy must equal ln(4), got " + std::to_string(lp.entropy));
	CHECK(std::fabs(lp.logprob - (-std::log(4.0f))) < 1e-5f, "uniform logprob must equal -ln(4)");

	const float logits_peaked[3] = {50.0f, 0.0f, 0.0f};
	TokenLogprob lp2 = compute_token_logprob(logits_peaked, 3u, 0, 3u);
	CHECK(lp2.entropy >= 0.0f && lp2.entropy < 1e-5f, "peaked entropy must be ~0");
}

void test_backend_default_scope_hooks()
{
	auto cpu = create_cpu_backend();
	scope::ScopePlan plan;
	scope::ScopeStepCapture cap;
	cpu->set_scope_context(&plan, &cap);
	cpu->set_scope_context(nullptr, nullptr);

	const scope::ScopePlan *plans[1] = {&plan};
	scope::ScopeStepCapture *caps[1] = {&cap};
	cpu->set_scope_context_batched(plans, caps, 1u);

	float dummy_in[4] = {0.0f};
	float dummy_out[4] = {0.0f};
	CHECK(cpu->collapse_hc_hidden(dummy_in, 1u, dummy_out) == -ENOTSUP,
	      "default collapse_hc_hidden must return -ENOTSUP");
	CHECK(cpu->project_hidden_to_logits(dummy_in, 1u, dummy_out) == -ENOTSUP,
	      "default project_hidden_to_logits must return -ENOTSUP");
}

void test_engine_scope_callbacks()
{
	const std::string model_path =
		(fs::temp_directory_path() / ("cinder_scope_test_" + std::to_string(::getpid()) + ".gguf")).string();
	ScopedTempFile tmp(model_path);
	CHECK(!ink2_synth::write_model(model_path, 42u).empty(), "failed to write synthetic model");

	EngineOptions opts;
	opts.mode          = ExecMode::SingleCpu;
	opts.model_path    = model_path;
	opts.context_len   = 64u;
	opts.max_tokens    = 8u;
	opts.prefill_chunk = 2u; /* force multiple prefill chunks */
	opts.temperature   = 0.0f;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "DualGpuEngine::init failed: " + err);

	/* 1. Traced request with include_logprobs == false: client on_logprob must NOT fire;
	 *    scope prefill & token callbacks must fire with exact stats & 10 runners-up. */
	auto plan = std::make_shared<scope::ScopePlan>();
	plan->flags = scope::kScopeCaptureTokenStats;

	std::vector<uint32_t> prefill_reads;
	std::vector<scope::ScopeTokenEvent> scope_events;
	std::vector<int32_t> emitted_ids;
	int client_lp_calls = 0;
	bool done = false;
	int done_rc = -1;

	BatchSubmitItem item;
	item.req.prompt_ids       = {1, 2, 3, 4, 5};
	item.req.max_tokens       = 4u;
	item.req.temperature      = 0.0f;
	item.req.include_logprobs = false;
	item.req.top_logprobs     = 0u;
	item.req.scope_plan       = plan;
	item.on_token = [&](int32_t tid, const std::string &) {
		if (tid >= 0 && !eng.tokenizer().is_eos(tid))
			emitted_ids.push_back(tid);
	};
	item.on_logprob = [&](int32_t, const TokenLogprob &) {
		client_lp_calls++;
	};
	item.on_scope_prefill = [&](uint32_t read) {
		prefill_reads.push_back(read);
	};
	item.on_scope_token = [&](const scope::ScopeTokenEvent &ev) {
		scope_events.push_back(ev);
	};
	item.on_done = [&](int rc, const RunStats &, const std::string &) {
		done    = true;
		done_rc = rc;
	};

	CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit_batch_request failed");
	while (!done)
		(void)eng.step_batch(&err);

	CHECK(done_rc == 0, "generation failed: " + err);
	CHECK(client_lp_calls == 0, "client on_logprob must not fire when include_logprobs == false");
	CHECK(prefill_reads.size() >= 2u, "expected multiple prefill progress callbacks");
	CHECK(prefill_reads.back() == 5u, "final prefill count must equal prompt length 5");
	for (size_t i = 1u; i < prefill_reads.size(); i++)
		CHECK(prefill_reads[i] > prefill_reads[i - 1u], "prefill counts must strictly increase");

	CHECK(!scope_events.empty(), "expected at least one scope token event");
	CHECK(scope_events.size() == emitted_ids.size(), "scope token count must match emitted tokens");
	for (size_t i = 0u; i < scope_events.size(); i++) {
		const auto &ev = scope_events[i];
		CHECK(ev.index == i, "scope event index must be sequential");
		CHECK(ev.token_id == emitted_ids[i], "scope event token_id must match emitted token");
		CHECK(ev.n_layers == eng.config().n_layers, "n_layers must match model config");
		CHECK(ev.prob > 0.0f && ev.prob <= 1.0001f, "prob must be in (0, 1]");
		CHECK(ev.entropy >= 0.0f && std::isfinite(ev.entropy), "entropy must be finite non-negative");
		CHECK(ev.alts.size() == 10u, "expected 10 runner-up alts, got " + std::to_string(ev.alts.size()));
		for (size_t a = 0u; a < ev.alts.size(); a++) {
			CHECK(ev.alts[a].first != ev.token_id, "alts must exclude sampled token");
			if (a > 0u)
				CHECK(ev.alts[a - 1u].second >= ev.alts[a].second - 1e-6f,
				      "alts must be sorted by descending probability");
		}
	}

	/* 2. Traced request WITH client include_logprobs == true, top_logprobs == 2:
	 *    client must receive exactly 2 top entries while scope still receives 10 alts. */
	std::vector<TokenLogprob> client_lps;
	std::vector<scope::ScopeTokenEvent> scope_events2;
	bool done2 = false;
	int done2_rc = -1;

	BatchSubmitItem item2;
	item2.req.prompt_ids       = {1, 2, 3};
	item2.req.max_tokens       = 2u;
	item2.req.temperature      = 0.0f;
	item2.req.include_logprobs = true;
	item2.req.top_logprobs     = 2u;
	item2.req.scope_plan       = plan;
	item2.on_logprob = [&](int32_t, const TokenLogprob &lp) {
		client_lps.push_back(lp);
	};
	item2.on_scope_token = [&](const scope::ScopeTokenEvent &ev) {
		scope_events2.push_back(ev);
	};
	item2.on_done = [&](int rc, const RunStats &, const std::string &) {
		done2    = true;
		done2_rc = rc;
	};

	CHECK(eng.submit_batch_request(std::move(item2)) == 0, "submit item2 failed");
	while (!done2)
		(void)eng.step_batch(&err);

	CHECK(done2_rc == 0, "item2 generation failed");
	CHECK(!client_lps.empty() && client_lps.size() == scope_events2.size(),
	      "client logprobs and scope events must align");
	for (size_t i = 0u; i < client_lps.size(); i++) {
		CHECK(client_lps[i].top.size() == 2u, "client top_logprobs must stay trimmed to 2");
		CHECK(scope_events2[i].alts.size() == 10u, "scope alts must still hold 10 runners-up");
	}

	/* 3. Stop-sequence holdback: stop on the 3rd emitted token's text and verify
	 *    scope events stay strictly aligned with released visible tokens. */
	if (scope_events.size() >= 3u && !scope_events[2].text.empty()) {
		std::vector<scope::ScopeTokenEvent> scope_events3;
		std::string visible_text;
		bool done3 = false;
		int done3_rc = -1;

		BatchSubmitItem item3;
		item3.req.prompt_ids   = {1, 2, 3, 4, 5};
		item3.req.max_tokens   = 4u;
		item3.req.temperature  = 0.0f;
		item3.req.stop_strings = {scope_events[2].text};
		item3.req.scope_plan   = plan;
		item3.on_token = [&](int32_t, const std::string &piece) {
			visible_text += piece;
		};
		item3.on_scope_token = [&](const scope::ScopeTokenEvent &ev) {
			scope_events3.push_back(ev);
		};
		item3.on_done = [&](int rc, const RunStats &, const std::string &) {
			done3    = true;
			done3_rc = rc;
		};

		CHECK(eng.submit_batch_request(std::move(item3)) == 0, "submit item3 failed");
		while (!done3)
			(void)eng.step_batch(&err);

		CHECK(done3_rc == 0, "item3 generation failed");
		CHECK(scope_events3.size() == 2u,
		      "stop-sequence must suppress swallowed token from scope events, got " +
			      std::to_string(scope_events3.size()));
		CHECK(scope_events3[0].index == 0u && scope_events3[1].index == 1u,
		      "stop-filtered scope indices must remain sequential");
		CHECK(visible_text == scope_events[0].text + scope_events[1].text,
		      "visible output must match the two released scope tokens");
	}

	/* 4. PrefixCache & CoW KV isolation: an intervened / non-zero steer_signature plan
	 *    must neither hit existing cached prefixes nor publish steered entries. */
	{
		eng.clear_prefix_cache();
		auto run_one = [&](std::shared_ptr<const scope::ScopePlan> sp, RunStats &out_st) {
			bool d = false;
			int r = -1;
			BatchSubmitItem it;
			it.req.prompt_ids            = {1, 2, 3, 4, 5, 6};
			it.req.prefix_checkpoint_pos = 4u;
			it.req.max_tokens            = 1u;
			it.req.temperature           = 0.0f;
			it.req.scope_plan            = std::move(sp);
			it.on_done = [&](int rc, const RunStats &st, const std::string &) {
				d = true;
				r = rc;
				out_st = st;
			};
			CHECK(eng.submit_batch_request(std::move(it)) == 0, "submit isolation test failed");
			while (!d)
				(void)eng.step_batch(&err);
			CHECK(r == 0, "isolation test run failed");
		};

		auto steered_plan = std::make_shared<scope::ScopePlan>();
		steered_plan->steer_signature = 0xCAFEu;
		steered_plan->disable_lookup  = true;

		RunStats st_steered;
		run_one(steered_plan, st_steered);
		CHECK(!st_steered.prefix_cache_hit, "intervened request must not hit prefix cache");
		CHECK(eng.prefix_cache_stats().entries == 0u,
		      "intervened request must not insert into shared PrefixCache");

		/* Unsteered traced request populates PrefixCache */
		RunStats st_plain1;
		run_one(plan, st_plain1);
		CHECK(eng.prefix_cache_stats().entries > 0u,
		      "unsteered traced request should populate PrefixCache");

		/* Subsequent intervened request must NOT hit the unsteered cached prefix */
		RunStats st_steered2;
		run_one(steered_plan, st_steered2);
		CHECK(!st_steered2.prefix_cache_hit,
		      "intervened request must bypass existing unsteered PrefixCache entries");
		CHECK(st_steered2.cached_prompt_tokens == 0u,
		      "intervened request must not reuse cached prompt tokens");
	}
}

} /* namespace */

int main()
{
	test_scope_plan_predicates();
	test_entropy_computation();
	test_backend_default_scope_hooks();
	test_engine_scope_callbacks();
	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_scope: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("test_engine_scope: PASS\n");
	return 0;
}
