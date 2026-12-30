#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"
#include "text/sampling.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

namespace
{

constexpr float kInf = std::numeric_limits<float>::infinity();

/* Reference log-softmax in double over the finite entries; every other entry is -inf. */
std::vector<double> ref_log_softmax(const std::vector<float> &lg)
{
	double mx = -std::numeric_limits<double>::infinity();
	for (float v : lg) {
		if (std::isfinite(v))
			mx = std::max(mx, static_cast<double>(v));
	}
	double sum = 0.0;
	for (float v : lg) {
		if (std::isfinite(v))
			sum += std::exp(static_cast<double>(v) - mx);
	}
	std::vector<double> out(lg.size(), -std::numeric_limits<double>::infinity());
	for (size_t i = 0; i < lg.size(); i++) {
		if (std::isfinite(lg[i]))
			out[i] = static_cast<double>(lg[i]) - mx - std::log(sum);
	}
	return out;
}

/* A grammar that only ever allows even token ids. */
struct EvenOnlyConstraint final : TokenConstraint {
	void mask_logits(float *logits, uint32_t vocab_size) override
	{
		for (uint32_t i = 1u; i < vocab_size; i += 2u)
			logits[i] = -kInf;
	}
	bool accept_token(int32_t) override
	{
		return true;
	}
	void save_checkpoint() override {}
	void restore_checkpoint() override {}
};

} /* namespace */

void test_sampling_penalties_unit()
{
	/* 1. logit -= freq * count + pres for every generated token, then logit += bias. */
	{
		std::vector<float> lg = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
		SamplingPenalties p;
		p.frequency_penalty = 0.5f;
		p.presence_penalty = 0.25f;
		p.logit_bias = {{0, 1.5f}, {4, -2.0f}, {3, 0.75f}};
		const std::unordered_map<int32_t, uint32_t> counts = {{1, 3u}, {3, 1u}};
		apply_sampling_penalties_and_bias(lg.data(), 5u, p, counts);
		const float want[5] = {2.5f, 0.25f, 3.0f, 4.0f, 3.0f};
		for (size_t i = 0; i < 5u; i++)
			CHECK(std::fabs(lg[i] - want[i]) < 1e-6f,
			      "penalty arithmetic at id " + std::to_string(i));
	}
	/* 2. Without penalties or bias the row is untouched, whatever has been generated. */
	{
		std::vector<float> lg = {0.5f, -1.0f, 2.0f};
		const std::vector<float> orig = lg;
		apply_sampling_penalties_and_bias(lg.data(), 3u, SamplingPenalties{},
		                                  {{0, 5u}, {2, 1u}});
		CHECK(lg == orig, "default penalties must leave the logits bit-identical");
	}
	/* 3. Ids outside the vocabulary are ignored instead of writing out of bounds. */
	{
		std::vector<float> lg = {0.5f, -1.0f, 2.0f};
		const std::vector<float> orig = lg;
		SamplingPenalties p;
		p.frequency_penalty = 1.0f;
		p.logit_bias = {{-1, 5.0f}, {3, 5.0f}, {100, 5.0f}};
		apply_sampling_penalties_and_bias(lg.data(), 3u, p, {{7, 2u}, {-4, 1u}});
		CHECK(lg == orig, "out-of-range ids must be ignored");
	}
	/* 4. A masked (-inf) logit stays -inf under any penalty or bias. */
	{
		std::vector<float> lg = {-kInf, 1.0f};
		SamplingPenalties p;
		p.frequency_penalty = 1.0f;
		p.logit_bias = {{0, 100.0f}};
		apply_sampling_penalties_and_bias(lg.data(), 2u, p, {{0, 2u}});
		CHECK(lg[0] == -kInf && lg[1] == 1.0f, "-inf must stay -inf");
	}
	/* 5. Penalties run before the grammar mask, so a positive bias on a forbidden token cannot revive it. */
	{
		std::vector<float> lg(8, 0.0f);
		lg[2] = 1.0f;
		lg[3] = 0.5f;
		SamplingPenalties p;
		p.logit_bias = {{3, 100.0f}};
		apply_sampling_penalties_and_bias(lg.data(), 8u, p, {});
		CHECK(std::fabs(lg[3] - 100.5f) < 1e-4f, "bias is applied before the mask");
		EvenOnlyConstraint c;
		c.mask_logits(lg.data(), 8u);
		CHECK(lg[3] == -kInf, "mask_logits must override a positive logit_bias");
		CHECK(argmax_token(lg.data(), 8u) == 2, "the legal best token wins after masking");
	}
	std::printf("[PASS] sampling_penalties_unit (arithmetic, no-op, out-of-range, -inf, "
	            "bias-vs-mask ordering)\n");
}

void test_sampling_validation_unit()
{
	const uint32_t V = 300u;
	auto verdict = [&](const SamplingPenalties &p, std::string &msg) {
		msg.clear();
		return validate_sampling_penalties(p, V, &msg);
	};
	std::string msg;
	{
		SamplingPenalties p;
		CHECK(verdict(p, msg) == 0, "defaults are valid");
		p.frequency_penalty = 2.0f;
		p.presence_penalty = -2.0f;
		CHECK(verdict(p, msg) == 0, "the +-2.0 penalty boundaries are valid: " + msg);
		p.frequency_penalty = -2.0f;
		p.presence_penalty = 2.0f;
		CHECK(verdict(p, msg) == 0,
		      "the +-2.0 penalty boundaries are valid (swapped): " + msg);
		p.logit_bias.clear();
		for (int32_t i = 0; i < 256; i++)
			p.logit_bias.emplace_back(i, (i & 1) ? 100.0f : -100.0f);
		CHECK(verdict(p, msg) == 0, "256 entries with |bias| == 100 are valid: " + msg);
		p.logit_bias = {{0, 0.0f}, {static_cast<int32_t>(V) - 1, 1.0f}};
		CHECK(verdict(p, msg) == 0, "ids 0 and vocab-1 are valid: " + msg);
	}
	{
		SamplingPenalties p;
		p.frequency_penalty = 2.5f;
		CHECK(verdict(p, msg) == -EINVAL &&
		              msg.find("frequency_penalty") != std::string::npos,
		      "frequency_penalty 2.5 must be rejected: " + msg);
		p.frequency_penalty = -2.01f;
		CHECK(verdict(p, msg) == -EINVAL, "frequency_penalty -2.01 must be rejected");
		p.frequency_penalty = std::nanf("");
		CHECK(verdict(p, msg) == -EINVAL, "NaN frequency_penalty must be rejected");
		p.frequency_penalty = kInf;
		CHECK(verdict(p, msg) == -EINVAL, "inf frequency_penalty must be rejected");
	}
	{
		SamplingPenalties p;
		p.presence_penalty = -2.5f;
		CHECK(verdict(p, msg) == -EINVAL &&
		              msg.find("presence_penalty") != std::string::npos,
		      "presence_penalty -2.5 must be rejected: " + msg);
		p.presence_penalty = 2.0001f;
		CHECK(verdict(p, msg) == -EINVAL, "presence_penalty 2.0001 must be rejected");
		p.presence_penalty = -kInf;
		CHECK(verdict(p, msg) == -EINVAL, "-inf presence_penalty must be rejected");
	}
	{
		SamplingPenalties p;
		p.logit_bias = {{5, 100.5f}};
		CHECK(verdict(p, msg) == -EINVAL && msg.find("logit_bias") != std::string::npos,
		      "|bias| > 100 must be rejected: " + msg);
		p.logit_bias = {{5, std::nanf("")}};
		CHECK(verdict(p, msg) == -EINVAL, "NaN bias must be rejected");
		p.logit_bias = {{-1, 1.0f}};
		CHECK(verdict(p, msg) == -EINVAL && msg.find("logit_bias") != std::string::npos,
		      "negative token id must be rejected: " + msg);
		p.logit_bias = {{static_cast<int32_t>(V), 1.0f}};
		CHECK(verdict(p, msg) == -EINVAL, "token id == vocab_size must be rejected");
		p.logit_bias.clear();
		for (int32_t i = 0; i < 257; i++)
			p.logit_bias.emplace_back(i, 1.0f);
		CHECK(verdict(p, msg) == -EINVAL && msg.find("256") != std::string::npos,
		      "257 logit_bias entries must be rejected: " + msg);
	}
	/* top_logprobs is capped at 20 and only valid while logprobs are on. */
	{
		auto lp_verdict = [&](bool include, uint32_t top, std::string &m) {
			m.clear();
			return validate_logprobs_request(include, top, &m);
		};
		CHECK(lp_verdict(false, 0u, msg) == 0 && lp_verdict(true, 0u, msg) == 0 &&
		              lp_verdict(true, 20u, msg) == 0,
		      "logprobs off, on, and on with top_logprobs == 20 are valid: " + msg);
		CHECK(lp_verdict(true, 21u, msg) == -EINVAL &&
		              msg.find("top_logprobs") != std::string::npos,
		      "top_logprobs 21 must be rejected: " + msg);
		CHECK(lp_verdict(false, 1u, msg) == -EINVAL &&
		              msg.find("logprobs") != std::string::npos,
		      "top_logprobs without logprobs must be rejected: " + msg);
		CHECK(lp_verdict(false, 21u, msg) == -EINVAL,
		      "top_logprobs 21 without logprobs must be rejected");
	}
	std::printf("[PASS] sampling_validation_unit (caps, boundaries, NaN/inf, ids)\n");
}

void test_sampling_logprob_unit()
{
	/* 1. Exact log-softmax of the chosen token and the sorted top-k against a double reference. */
	{
		const uint32_t V = 300u;
		std::mt19937 rng(12345u);
		std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
		std::vector<float> lg(V);
		for (float &v : lg)
			v = dist(rng);
		const std::vector<double> ref = ref_log_softmax(lg);
		const TokenLogprob lp = compute_token_logprob(lg.data(), V, 17, 5u);
		CHECK(lp.token_id == 17, "token id echoed");
		CHECK(std::fabs(static_cast<double>(lp.logprob) - ref[17]) < 1e-5,
		      "chosen logprob matches log_softmax");
		CHECK(lp.top.size() == 5u,
		      "top_k entries returned: " + std::to_string(lp.top.size()));

		std::vector<int32_t> order(V);
		for (uint32_t i = 0; i < V; i++)
			order[i] = static_cast<int32_t>(i);
		std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
			return lg[static_cast<size_t>(a)] != lg[static_cast<size_t>(b)]
			               ? lg[static_cast<size_t>(a)] > lg[static_cast<size_t>(b)]
			               : a < b;
		});
		for (size_t k = 0; k < lp.top.size(); k++) {
			CHECK(lp.top[k].first == order[k],
			      "top[" + std::to_string(k) + "] is the k-th most likely token");
			CHECK(std::fabs(static_cast<double>(lp.top[k].second) -
			                ref[static_cast<size_t>(order[k])]) < 1e-5,
			      "top logprob matches log_softmax");
			if (k > 0u)
				CHECK(lp.top[k].second <= lp.top[k - 1u].second,
				      "top is sorted descending");
		}
	}
	/* 2. top_k == 0 keeps only the chosen token; top_k beyond the vocabulary returns every finite token. */
	{
		std::vector<float> lg = {0.5f, 1.5f, -0.5f, 2.5f};
		const std::vector<double> ref = ref_log_softmax(lg);
		TokenLogprob none = compute_token_logprob(lg.data(), 4u, 1, 0u);
		CHECK(none.top.empty() &&
		              std::fabs(static_cast<double>(none.logprob) - ref[1]) < 1e-6,
		      "top_k 0 returns no alternatives but the chosen logprob");
		TokenLogprob all = compute_token_logprob(lg.data(), 4u, 3, 99u);
		CHECK(all.top.size() == 4u && all.top[0].first == 3 && all.top[3].first == 2,
		      "top_k > vocab returns all");
		double mass = 0.0;
		for (const auto &t : all.top)
			mass += std::exp(static_cast<double>(t.second));
		CHECK(std::fabs(mass - 1.0) < 1e-6, "probabilities of the full top list sum to 1");
	}
	/* 3. Masked (-inf) and NaN entries take no part in the normalizer or the top list. */
	{
		std::vector<float> lg(10, -kInf);
		lg[2] = 1.0f;
		lg[5] = 3.0f;
		lg[7] = 2.0f;
		const std::vector<double> ref = ref_log_softmax(lg);
		TokenLogprob lp = compute_token_logprob(lg.data(), 10u, 5, 6u);
		CHECK(lp.top.size() == 3u,
		      "only the three finite tokens are listed: " + std::to_string(lp.top.size()));
		CHECK(lp.top[0].first == 5 && lp.top[1].first == 7 && lp.top[2].first == 2,
		      "finite tokens in order");
		CHECK(std::fabs(static_cast<double>(lp.logprob) - ref[5]) < 1e-6,
		      "chosen logprob normalizes over finite logits");
		TokenLogprob masked = compute_token_logprob(lg.data(), 10u, 0, 3u);
		CHECK(masked.logprob == -kInf, "a masked chosen token has logprob -inf, not NaN");

		std::vector<float> nanrow = {0.0f, std::nanf(""), 1.0f};
		TokenLogprob n = compute_token_logprob(nanrow.data(), 3u, 2, 3u);
		CHECK(n.top.size() == 2u && n.top[0].first == 2 && n.top[1].first == 0,
		      "NaN entries are skipped");
		CHECK(compute_token_logprob(nanrow.data(), 3u, 1, 1u).logprob == -kInf,
		      "NaN chosen logit -> -inf");
	}
	/* 4. Large logits stay numerically stable (max-subtracted), ties list the lower id first. */
	{
		std::vector<float> lg = {1000.0f, 1001.0f, -kInf};
		TokenLogprob lp = compute_token_logprob(lg.data(), 3u, 1, 2u);
		CHECK(std::fabs(static_cast<double>(lp.logprob) + std::log1p(std::exp(-1.0))) <
		              1e-6,
		      "no overflow at logit 1000");
		std::vector<float> ties(4, 0.0f);
		TokenLogprob t = compute_token_logprob(ties.data(), 4u, 3, 2u);
		CHECK(t.top.size() == 2u && t.top[0].first == 0 && t.top[1].first == 1,
		      "ties: lower id first");
		CHECK(std::fabs(static_cast<double>(t.logprob) + std::log(4.0)) < 1e-6,
		      "uniform row -> -log(V)");
	}
	std::printf("[PASS] sampling_logprob_unit (exact log_softmax, sorted top-k, masked/NaN "
	            "entries, stability)\n");
}

/* Everything a request produced through the batched API, in callback order. */

namespace
{

struct ForcedSpyConstraint final : TokenConstraint {
	std::vector<int32_t> script;
	std::vector<std::vector<float>> rows;
	size_t step = 0u;

	void mask_logits(float *logits, uint32_t vocab_size) override
	{
		rows.emplace_back(logits, logits + vocab_size);
		const int32_t want = script[std::min(step, script.size() - 1u)];
		for (uint32_t i = 0u; i < vocab_size; i++) {
			if (static_cast<int32_t>(i) != want)
				logits[i] = -kInf;
		}
	}
	bool accept_token(int32_t) override
	{
		step++;
		return true;
	}
	void save_checkpoint() override {}
	void restore_checkpoint() override {}
};

} /* namespace */

void test_sampling_engine_parity(const fs::path &q35_dir, bool cpu_only)
{
	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(sampling_engine_opts(q35_dir, ExecMode::SingleCpu), &err) == 0, err.c_str());
	const uint32_t V = eng.config().vocab_size;

	GenerateRequest base;
	base.prompt_ids = {1, 2, 3, 4};
	base.max_tokens = 6u;
	RunCapture b0;
	CHECK(run_captured(eng, base, b0), "baseline run: " + b0.err);
	CHECK(b0.stats.generated_ids.size() >= 2u, "baseline must generate at least two tokens");
	CHECK(b0.lps.empty() && b0.order == std::vector<int>(b0.pieces.size(), 0),
	      "without include_logprobs the logprob callback is never called");

	/* 1. logit_bias +100 forces every sampled token: the first one (prefill logits) and every decode step. */
	{
		GenerateRequest r = base;
		r.logit_bias = {{5, 100.0f}};
		RunCapture c;
		CHECK(run_captured(eng, r, c), "forced-bias run: " + c.err);
		CHECK(c.stats.generated_ids == std::vector<int32_t>(6u, 5),
		      "logit_bias +100 must force every token to id 5");
		CHECK(c.text == "ffffff", "forced text: " + c.text);
	}
	/* 2. -100 on the baseline's first token bans it for the whole decode. */
	{
		const int32_t banned = b0.stats.generated_ids[0];
		GenerateRequest r = base;
		r.logit_bias = {{banned, -100.0f}};
		RunCapture c;
		CHECK(run_captured(eng, r, c), "banned-token run: " + c.err);
		for (int32_t t : c.stats.generated_ids)
			CHECK(t != banned,
			      "banned token " + std::to_string(banned) + " must never be sampled");
	}
	/* 3. Two concurrent slots keep their own bias, counts and logprob stream. */
	{
		GenerateRequest ra = base, rb = base;
		ra.logit_bias = {{5, 100.0f}};
		ra.include_logprobs = true;
		ra.top_logprobs = 1u;
		rb.logit_bias = {{9, 100.0f}};
		rb.frequency_penalty = 0.5f;
		RunCapture ca, cb;
		CHECK(submit_captured(eng, ra, ca) && submit_captured(eng, rb, cb),
		      "submit two requests");
		CHECK(drive_captured(eng, {&ca, &cb}) && ca.rc == 0 && cb.rc == 0,
		      "both requests finish");
		CHECK(ca.stats.generated_ids == std::vector<int32_t>(6u, 5),
		      "slot A: every token is the +100 token");
		CHECK(cb.stats.generated_ids == std::vector<int32_t>(6u, 9),
		      "slot B: its own +100 token beats its small frequency penalty");
		CHECK(ca.lps.size() == 6u && cb.lps.empty(),
		      "only the request that asked for logprobs receives them");
	}
	/* 4. Exact penalty arithmetic on the row the grammar mask sees (prefill token + every decode token). */
	{
		const std::vector<int32_t> script = {3, 3, 7, 3, 7, 7, 9, 3};
		GenerateRequest r = base;
		r.max_tokens = static_cast<uint32_t>(script.size());

		auto raw_spy = std::make_shared<ForcedSpyConstraint>();
		raw_spy->script = script;
		GenerateRequest rr = r;
		rr.constraint = raw_spy;
		RunCapture craw;
		CHECK(run_captured(eng, rr, craw), "raw spy run: " + craw.err);
		CHECK(craw.stats.generated_ids == script && raw_spy->rows.size() == script.size(),
		      "raw spy forces the script");

		const float freq = 0.75f, pres = 0.5f;
		const std::unordered_map<int32_t, float> bias = {
			{3, 3.0f}, {20, -1.5f}, {41, 100.0f}};
		auto pen_spy = std::make_shared<ForcedSpyConstraint>();
		pen_spy->script = script;
		GenerateRequest rp = r;
		rp.constraint = pen_spy;
		rp.frequency_penalty = freq;
		rp.presence_penalty = pres;
		rp.logit_bias = {{3, 3.0f}, {20, -1.5f}, {41, 100.0f}};
		rp.include_logprobs = true;
		rp.top_logprobs = 3u;
		RunCapture cpen;
		CHECK(run_captured(eng, rp, cpen), "penalized spy run: " + cpen.err);
		CHECK(cpen.stats.generated_ids == script,
		      "the grammar mask must win over a +100 bias on a forbidden token");
		CHECK(pen_spy->rows.size() == script.size(), "one masked row per sampled token");

		std::unordered_map<int32_t, int> counts;
		for (size_t k = 0; k < script.size(); k++) {
			for (uint32_t id = 0u; id < V; id++) {
				float want = raw_spy->rows[k][id];
				if (auto it = counts.find(static_cast<int32_t>(id));
				    it != counts.end())
					want -= freq * static_cast<float>(it->second) + pres;
				if (auto bt = bias.find(static_cast<int32_t>(id)); bt != bias.end())
					want += bt->second;
				CHECK(std::fabs(pen_spy->rows[k][id] - want) < 1e-5f,
				      "step " + std::to_string(k) + " id " + std::to_string(id) +
				              ": got " + std::to_string(pen_spy->rows[k][id]) +
				              " want " + std::to_string(want));
			}
			counts[script[k]]++;
		}
		/* Logprobs are computed after the mask: a single legal token has probability 1. */
		CHECK(cpen.lps.size() == script.size(), "one logprob per sampled token");
		for (size_t k = 0; k < script.size(); k++) {
			CHECK(cpen.lps[k].token_id == script[k] &&
			              std::fabs(cpen.lps[k].logprob) < 1e-6f,
			      "masked single-token row has logprob 0 at step " + std::to_string(k));
			CHECK(cpen.lps[k].top.size() == 1u && cpen.lps[k].top[0].first == script[k],
			      "grammar-forbidden tokens never appear in top_logprobs");
		}
	}
	/* 5. Logprobs are the log-softmax of the sampled row; strictly before the text of their token. */
	{
		GenerateRequest r = base;
		r.max_tokens = 1u;
		r.include_logprobs = true;
		r.top_logprobs = 3u;
		RunCapture c;
		CHECK(run_captured(eng, r, c), "first-token logprob run: " + c.err);
		CHECK(c.lps.size() == 1u && c.stats.last_logits.size() == V,
		      "one logprob for the prefill token");
		const int32_t tok = c.stats.generated_ids[0];
		const std::vector<double> ref = ref_log_softmax(c.stats.last_logits);
		CHECK(c.lps[0].token_id == tok && std::fabs(static_cast<double>(c.lps[0].logprob) -
		                                            ref[static_cast<size_t>(tok)]) < 1e-5,
		      "prefill-token logprob equals log_softmax(last_logits)");
		CHECK(c.lps[0].top.size() == 3u && c.lps[0].top[0].first == tok,
		      "greedy token is the top-1 entry");
		for (const auto &t : c.lps[0].top)
			CHECK(std::fabs(static_cast<double>(t.second) -
			                ref[static_cast<size_t>(t.first)]) < 1e-5,
			      "top entry logprob");
		CHECK(c.order.size() >= 2u && c.order[0] == 1 && c.order[1] == 0,
		      "logprob call precedes its text call");
	}
	/* 6. Under penalties the reported logprob belongs to the penalized row of the final decode step. */
	{
		GenerateRequest r = base;
		r.max_tokens = 5u;
		r.frequency_penalty = 1.0f;
		r.presence_penalty = 0.5f;
		r.include_logprobs = true;
		r.top_logprobs = 2u;
		RunCapture c;
		CHECK(run_captured(eng, r, c), "penalized logprob run: " + c.err);
		const auto &gen = c.stats.generated_ids;
		const int32_t last = gen.back();
		CHECK(!eng.tokenizer().is_eos(last) && c.lps.size() == gen.size(),
		      "choose a prompt whose decode does not end on EOS");
		std::vector<float> adj = c.stats.last_logits;
		CHECK(adj.size() == V, "last_logits dumped");
		std::unordered_map<int32_t, int> counts;
		for (size_t i = 0; i + 1u < gen.size(); i++)
			counts[gen[i]]++;
		for (const auto &kv : counts)
			adj[static_cast<size_t>(kv.first)] -=
				1.0f * static_cast<float>(kv.second) + 0.5f;
		const std::vector<double> ref = ref_log_softmax(adj);
		CHECK(std::fabs(static_cast<double>(c.lps.back().logprob) -
		                ref[static_cast<size_t>(last)]) < 1e-5,
		      "logprob equals log_softmax of the penalized last row");
		for (size_t i = 0; i < gen.size(); i++)
			CHECK(c.order[2u * i] == 1 && c.order[2u * i + 1u] == 0,
			      "logprob call precedes text call for every token");
	}

	if (!cpu_only) {
		DualGpuEngine meng;
		CHECK(meng.init(sampling_engine_opts(q35_dir, ExecMode::SingleMetal), &err) == 0,
		      err.c_str());
		GenerateRequest r = base;
		r.logit_bias = {{5, 100.0f}};
		r.include_logprobs = true;
		r.top_logprobs = 2u;
		RunCapture c;
		CHECK(run_captured(meng, r, c), "metal forced-bias run: " + c.err);
		CHECK(c.stats.generated_ids == std::vector<int32_t>(6u, 5) && c.lps.size() == 6u,
		      "Metal: bias forces every token and every token reports a logprob");
		CHECK(std::fabs(static_cast<double>(c.lps.back().logprob)) < 1.0 &&
		              c.lps.back().top[0].first == 5,
		      "Metal: the forced token is the top-1 entry");
		meng.shutdown();
	}
	eng.shutdown();
	std::printf("[PASS] sampling_engine_parity (%s): bias forces/bans, per-slot isolation, "
	            "exact penalty rows, logprob reference\n",
	            cpu_only ? "cpu" : "cpu+metal");
}

/* A stop sequence swallows tokens: only tokens that contribute visible text report a logprob. */
void test_sampling_logprobs_with_stop_sequences(const fs::path &json_dir)
{
	auto piece_id = [](const std::string &piece) {
		const auto &p = json_vocab_pieces();
		for (size_t i = 0; i < p.size(); i++) {
			if (p[i] == piece)
				return static_cast<int32_t>(i);
		}
		return static_cast<int32_t>(-1);
	};
	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(sampling_engine_opts(json_dir, ExecMode::SingleCpu), &err) == 0,
	      err.c_str());

	struct Case {
		const char *name;
		std::vector<std::string> script;
		std::string stop;
		std::string want_text;
		std::vector<std::string> want_lp;
	};
	const std::vector<Case> cases = {
		{"stop after three visible tokens",
	         {"a", "b", "c", "d", "e", "f", "g"},
	         "de",
	         "abc",
	         {"a", "b", "c"}},
		{"no stop sequence",
	         {"a", "b", "c", "d", "e"},
	         "",
	         "abcde",
	         {"a", "b", "c", "d", "e"}},
		{"stop inside one multi-character token", {"true"}, "ue", "tr", {"true"}},
		{"a held partial stop is released with its tokens",
	         {"a", "b", "d", "c"},
	         "de",
	         "abdc",
	         {"a", "b", "d", "c"}},
		{"held tail is released at max_tokens",
	         {"a", "b", "d"},
	         "de",
	         "abd",
	         {"a", "b", "d"}},
	};
	for (const Case &cs : cases) {
		GenerateRequest r;
		r.prompt_ids = {1, 2, 3};
		r.max_tokens = static_cast<uint32_t>(cs.script.size());
		r.include_logprobs = true;
		r.top_logprobs = 1u;
		if (!cs.stop.empty())
			r.stop_strings = {cs.stop};
		auto spy = std::make_shared<ForcedSpyConstraint>();
		for (const std::string &p : cs.script) {
			CHECK(piece_id(p) >= 0, "script piece must exist in the test vocabulary");
			spy->script.push_back(piece_id(p));
		}
		r.constraint = spy;
		RunCapture c;
		CHECK(run_captured(eng, r, c), std::string(cs.name) + ": " + c.err);
		CHECK(c.text == cs.want_text, std::string(cs.name) + ": text '" + c.text + "'");
		CHECK(c.lp_tokens.size() == cs.want_lp.size(),
		      std::string(cs.name) + ": logprob count " +
		              std::to_string(c.lp_tokens.size()));
		for (size_t i = 0; i < cs.want_lp.size(); i++)
			CHECK(c.lp_tokens[i] == piece_id(cs.want_lp[i]),
			      std::string(cs.name) + ": logprob token order");
		/* Every logprob call is delivered before the text call that completes its token. */
		size_t lps_seen = 0u, text_bytes = 0u;
		for (size_t i = 0; i < c.order.size(); i++) {
			if (c.order[i] == 1) {
				lps_seen++;
				continue;
			}
			text_bytes += c.pieces[i - lps_seen].second.size();
			size_t fully_visible = 0u, cum = 0u;
			for (const std::string &p : cs.script) {
				cum += p.size();
				if (cum > text_bytes)
					break;
				fully_visible++;
			}
			CHECK(lps_seen >= std::min(fully_visible, cs.want_lp.size()),
			      std::string(cs.name) + ": text delivered before the logprob of a "
			                             "token it completes");
		}
	}
	eng.shutdown();
	std::printf("[PASS] sampling_logprobs_with_stop_sequences (swallowed, straddling, held and "
	            "flushed tokens)\n");
}

/* Penalties and logprobs decode exactly through the standard path in every ExecMode. */

} /* namespace cinder::serve_test */
