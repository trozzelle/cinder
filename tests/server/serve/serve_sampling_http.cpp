#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"
#include <cmath>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_sampling_exact_in_every_mode(const fs::path &tmp_root, const fs::path &q35_dir)
{
	std::string err;

	GenerateRequest pen;
	pen.prompt_ids = {1, 2, 3, 4, 5, 6};
	pen.max_tokens = 14u;
	pen.frequency_penalty = 1.0f;
	pen.presence_penalty = 0.5f;
	pen.logit_bias = {{9, 0.25f}};

	/* Reference: single-CPU decode of the penalized request. */
	RunCapture ref;
	{
		DualGpuEngine eng;
		CHECK(eng.init(sampling_engine_opts(q35_dir, ExecMode::SingleCpu), &err) == 0,
		      err.c_str());
		CHECK(run_captured(eng, pen, ref), "reference run: " + ref.err);
		CHECK(ref.stats.generated_ids.size() >= 4u,
		      "reference decode produces several tokens");
		RunCapture plain;
		GenerateRequest p0 = pen;
		p0.frequency_penalty = 0.0f;
		p0.presence_penalty = 0.0f;
		p0.logit_bias.clear();
		CHECK(run_captured(eng, p0, plain), "plain reference run: " + plain.err);
		CHECK(plain.stats.generated_ids != ref.stats.generated_ids,
		      "the penalties must actually change this decode (otherwise the check proves "
		      "nothing)");
		eng.shutdown();
	}

	/* LayerSplit across two CPU backends. */
	{
		EngineOptions o = sampling_engine_opts(q35_dir, ExecMode::LayerSplit);
		o.split_layer = 1u;
		o.first_gpu = GpuChoice::Cpu;
		o.second_gpu = GpuChoice::Cpu;
		o.wire_f32 = true;
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0, err.c_str());
		RunCapture c;
		CHECK(run_captured(eng, pen, c), "layer-split run: " + c.err);
		CHECK(c.stats.generated_ids == ref.stats.generated_ids,
		      "layer-split penalized tokens equal single-CPU");
		eng.shutdown();
	}

	/* Native-MTP speculative engine: requests that use penalties / bias / logprobs never take the solo speculative path. */
	{
		fs::path mtp_dir = tmp_root / "q35_mtp_sampling";
		create_tiny_qwen35_mtp_dir(mtp_dir);
		const EngineOptions mopts = constrained_mtp_options(mtp_dir);

		GenerateRequest base;
		base.prompt_ids = {1, 2, 3, 4, 5, 6};
		base.max_tokens = 14u;

		EngineOptions sopts = mopts;
		sopts.mode = ExecMode::SingleCpu;
		sopts.dump_logits = true;
		RunCapture sref_pen, sref_lp, sref_bias;
		GenerateRequest rpen = base, rlp = base, rbias = base;
		rpen.frequency_penalty = 1.0f;
		rlp.include_logprobs = true;
		rlp.top_logprobs = 2u;
		rbias.logit_bias = {{7, 1.0f}};
		{
			DualGpuEngine eng;
			CHECK(eng.init(sopts, &err) == 0, err.c_str());
			CHECK(run_captured(eng, rpen, sref_pen) &&
			              run_captured(eng, rlp, sref_lp) &&
			              run_captured(eng, rbias, sref_bias),
			      "single-CPU MTP-model references");
			eng.shutdown();
		}

		DualGpuEngine eng;
		CHECK(eng.init(mopts, &err) == 0, err.c_str());
		RunCapture plain;
		CHECK(run_captured(eng, base, plain), "plain speculative run: " + plain.err);
		CHECK(plain.stats.spec_drafted > 0u,
		      "a plain request speculates (so the checks below are meaningful)");

		RunCapture c_pen, c_lp, c_bias;
		CHECK(run_captured(eng, rpen, c_pen) && run_captured(eng, rlp, c_lp) &&
		              run_captured(eng, rbias, c_bias),
		      "speculative engine requests");
		CHECK(c_pen.stats.spec_drafted == 0u && c_lp.stats.spec_drafted == 0u &&
		              c_bias.stats.spec_drafted == 0u,
		      "penalty / logprob / bias requests decode through the standard batched path");
		CHECK(c_pen.stats.generated_ids == sref_pen.stats.generated_ids,
		      "penalized tokens equal single-CPU");
		CHECK(c_bias.stats.generated_ids == sref_bias.stats.generated_ids,
		      "biased tokens equal single-CPU");
		CHECK(c_lp.stats.generated_ids == sref_lp.stats.generated_ids &&
		              c_lp.lps.size() == c_lp.stats.generated_ids.size(),
		      "logprob request: same tokens, one logprob each");
		for (size_t i = 0; i < c_lp.lps.size(); i++)
			CHECK(std::fabs(c_lp.lps[i].logprob - sref_lp.lps[i].logprob) < 1e-4f,
			      "speculative-engine logprob equals single-CPU at token " +
			              std::to_string(i));
		/* The engine keeps speculating for plain requests afterwards. */
		RunCapture again;
		CHECK(run_captured(eng, base, again) && again.stats.spec_drafted > 0u &&
		              again.stats.generated_ids == plain.stats.generated_ids,
		      "plain requests still speculate after sampling-control requests");
		eng.shutdown();
	}
	std::printf("[PASS] sampling_exact_in_every_mode (layer-split == single-CPU; MTP engine "
	            "routes penalties/bias/logprobs to standard decode)\n");
}

/* Out-of-range sampling controls are refused at admission for every caller of the batch API, not only over HTTP. */
void test_sampling_engine_admission(const fs::path &q35_dir)
{
	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(sampling_engine_opts(q35_dir, ExecMode::SingleCpu), &err) == 0, err.c_str());
	const int32_t V = static_cast<int32_t>(eng.config().vocab_size);

	GenerateRequest base;
	base.prompt_ids = {1, 2, 3};
	base.max_tokens = 3u;

	struct Case {
		std::string name;
		std::string field;
		GenerateRequest req;
	};
	std::vector<Case> bad;
	auto add = [&](const char *name, const char *field, auto mutate) {
		GenerateRequest r = base;
		mutate(r);
		bad.push_back({name, field, std::move(r)});
	};
	add("frequency_penalty above 2", "frequency_penalty",
	    [](GenerateRequest &r) { r.frequency_penalty = 2.5f; });
	add("presence_penalty below -2", "presence_penalty",
	    [](GenerateRequest &r) { r.presence_penalty = -2.5f; });
	add("NaN frequency_penalty", "frequency_penalty",
	    [](GenerateRequest &r) { r.frequency_penalty = std::nanf(""); });
	add("bias above 100", "logit_bias",
	    [](GenerateRequest &r) { r.logit_bias = {{3, 101.0f}}; });
	add("bias token outside the vocabulary", "logit_bias",
	    [V](GenerateRequest &r) { r.logit_bias = {{V, 1.0f}}; });
	add("257 bias entries", "logit_bias", [](GenerateRequest &r) {
		for (int32_t i = 0; i < 257; i++)
			r.logit_bias.emplace_back(i % 40, 1.0f);
	});
	add("top_logprobs above 20", "top_logprobs", [](GenerateRequest &r) {
		r.include_logprobs = true;
		r.top_logprobs = 21u;
	});
	add("top_logprobs without logprobs", "top_logprobs",
	    [](GenerateRequest &r) { r.top_logprobs = 2u; });

	for (const Case &c : bad) {
		RunCapture cap;
		CHECK(submit_captured(eng, c.req, cap) && drive_captured(eng, {&cap}),
		      c.name + ": request must complete");
		CHECK(cap.rc == -EINVAL,
		      c.name + ": must be refused with -EINVAL, rc=" + std::to_string(cap.rc));
		CHECK(cap.err.find(c.field) != std::string::npos,
		      c.name + ": the message must name '" + c.field + "': " + cap.err);
		CHECK(cap.pieces.empty() && cap.lps.empty() && cap.stats.generated_ids.empty(),
		      c.name + ": a refused request generates nothing");
	}

	/* The boundary values themselves are accepted, and refusals do not wedge the engine. */
	GenerateRequest ok = base;
	ok.frequency_penalty = 2.0f;
	ok.presence_penalty = -2.0f;
	for (int32_t i = 0; i < 256; i++)
		ok.logit_bias.emplace_back(i % 40, (i & 1) ? 100.0f : -100.0f);
	ok.include_logprobs = true;
	ok.top_logprobs = 20u;
	RunCapture cok;
	CHECK(run_captured(eng, ok, cok), "boundary-valid sampling controls must run: " + cok.err);
	CHECK(!cok.stats.generated_ids.empty() && cok.lps.size() == cok.stats.generated_ids.size(),
	      "boundary-valid request reports one logprob per token");
	for (const TokenLogprob &lp : cok.lps)
		CHECK(lp.top.size() == 20u, "top_logprobs == 20 returns 20 alternatives");
	RunCapture plain;
	CHECK(run_captured(eng, base, plain) && !plain.stats.generated_ids.empty(),
	      "engine still serves plain requests");
	eng.shutdown();
	std::printf("[PASS] sampling_engine_admission (caps enforced for every batch-API caller, "
	            "boundaries accepted)\n");
}

/* Penalty counts, logit_bias and the logprob stream survive KV preemption: a preempted request equals a solo one. */
void test_sampling_survives_preemption(const fs::path &q35_dir)
{
	constexpr uint32_t kReqs = 4u, kGen = 28u;

	EngineOptions solo_o = sampling_engine_opts(q35_dir, ExecMode::SingleCpu);
	solo_o.dump_logits = false;
	solo_o.prefill_chunk = 32u;
	solo_o.max_batch_size = 1u;
	EngineOptions tight_o = solo_o;
	tight_o.max_batch_size = kReqs;
	tight_o.kv_pool_tokens =
		96u; /* 6 blocks across 4 slots: concurrent decodes must preempt each other */

	std::string err;
	std::vector<GenerateRequest> reqs(kReqs);
	std::vector<RunCapture> ref(kReqs);
	{
		DualGpuEngine eng;
		CHECK(eng.init(solo_o, &err) == 0, err.c_str());
		int32_t eos = -1;
		for (uint32_t id = 0u; id < eng.config().vocab_size && eos < 0; id++) {
			if (eng.tokenizer().is_eos(static_cast<int32_t>(id)))
				eos = static_cast<int32_t>(id);
		}
		CHECK(eos >= 0, "tiny model has an EOS token");
		for (uint32_t r = 0u; r < kReqs; r++) {
			GenerateRequest &q = reqs[r];
			q.prompt_ids.resize(24u);
			for (uint32_t i = 0u; i < 24u; i++)
				q.prompt_ids[i] =
					static_cast<int32_t>((i * 7u + r * 11u + 1u) % 40u);
			q.max_tokens = kGen;
			q.frequency_penalty = 0.6f;
			q.presence_penalty = 0.3f;
			/* EOS is banned so every request runs to max_tokens and the pool is genuinely oversubscribed. */
			q.logit_bias = {{eos, -100.0f}, {static_cast<int32_t>(3u + r), 0.4f}};
			q.include_logprobs = true;
			q.top_logprobs = 2u;
			CHECK(run_captured(eng, q, ref[r]),
			      "solo reference " + std::to_string(r) + ": " + ref[r].err);
			CHECK(ref[r].stats.generated_ids.size() == kGen &&
			              ref[r].lps.size() == kGen,
			      "reference request generates all tokens, one logprob each");
		}
		eng.shutdown();
	}

	DualGpuEngine eng;
	CHECK(eng.init(tight_o, &err) == 0, err.c_str());
	CHECK(eng.kv_pool_stats().pool.total_blocks == 6u,
	      "expected 6 pool blocks for kv_pool_tokens=96");
	std::vector<RunCapture> got(kReqs);
	for (uint32_t r = 0u; r < kReqs; r++)
		CHECK(submit_captured(eng, reqs[r], got[r]), "submit under a tight pool");
	CHECK(drive_captured(eng, {&got[0], &got[1], &got[2], &got[3]}),
	      "tight-pool batch converges");
	for (uint32_t r = 0u; r < kReqs; r++) {
		const std::string tag = "request " + std::to_string(r) + ": ";
		CHECK(got[r].rc == 0, tag + got[r].err);
		CHECK(got[r].stats.generated_ids == ref[r].stats.generated_ids,
		      tag + "penalized tokens after preemption must equal the solo decode");
		CHECK(got[r].lp_tokens == ref[r].lp_tokens &&
		              got[r].lps.size() == ref[r].lps.size(),
		      tag + "logprob stream keeps its tokens across preemption");
		for (size_t i = 0; i < got[r].lps.size() && i < ref[r].lps.size(); i++) {
			CHECK(std::fabs(got[r].lps[i].logprob - ref[r].lps[i].logprob) < 1e-3f,
			      tag + "logprob drifted at token " + std::to_string(i));
			CHECK(got[r].lps[i].top.size() == 2u,
			      tag + "top_logprobs width survives preemption");
		}
		CHECK(got[r].order == ref[r].order,
		      tag + "logprob/text callback order is unchanged by preemption");
		CHECK(got[r].text == ref[r].text, tag + "streamed text is unchanged by preemption");
	}
	const KvPoolRuntimeStats kvs = eng.kv_pool_stats();
	CHECK(kvs.preemptions >= 1u,
	      "the tight pool must preempt at least once (otherwise the test proves nothing)");
	CHECK(kvs.pool.used_blocks == 0u, "all KV blocks are returned after the batch");
	eng.shutdown();
	std::printf("[PASS] sampling_survives_preemption: preemptions=%llu, 4/4 penalized + "
	            "logprob streams equal solo\n",
	            static_cast<unsigned long long>(kvs.preemptions));
}

namespace
{

bool chat_logprob_entry_ok(const JsonValue &e, size_t want_top)
{
	const JsonValue *tok = e.find("token"), *lp = e.find("logprob"), *bytes = e.find("bytes"),
			*top = e.find("top_logprobs");
	if (!tok || !tok->is_string() || !lp || !lp->is_number() ||
	    !std::isfinite(lp->as_double()) || lp->as_double() > 1e-6 || !bytes ||
	    !bytes->is_array() || !top || !top->is_array() || top->as_array().size() != want_top)
		return false;
	double prev = 1e9;
	for (const JsonValue &t : top->as_array()) {
		const JsonValue *tt = t.find("token"), *tl = t.find("logprob"),
				*tb = t.find("bytes");
		if (!tt || !tt->is_string() || !tl || !tl->is_number() ||
		    !std::isfinite(tl->as_double()) || tl->as_double() > prev + 1e-12 || !tb ||
		    !tb->is_array())
			return false;
		prev = tl->as_double();
	}
	return true;
}

/* choices[0].logprobs.content of a chat response or chunk (nullptr when absent). */
const JsonValue *chat_logprob_content(const JsonValue &j)
{
	const JsonValue *ch = first_choice(j);
	const JsonValue *lp = ch ? ch->find("logprobs") : nullptr;
	const JsonValue *c = (lp && lp->is_object()) ? lp->find("content") : nullptr;
	return (c && c->is_array()) ? c : nullptr;
}

} /* namespace */

void test_serve_sampling_http(const fs::path &dir)
{
	CinderServer srv;
	std::string err;
	CHECK(srv.start(constrained_server_opts(dir, "q35-sampling"), &err) == 0, err.c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();
	const std::string head =
		R"({"model":"q35-sampling","messages":[{"role":"user","content":"abc"}],"max_tokens":4,"temperature":0)";
	auto chat = [&](const std::string &extra) { return post_chat(port, head + extra + "}"); };
	auto completion = [&](const std::string &extra) {
		return post_path(
			port, "/v1/completions",
			R"({"model":"q35-sampling","prompt":"abc","max_tokens":4,"temperature":0)" +
				extra + "}");
	};

	/* 1. Out-of-range sampling controls are HTTP 400 on both endpoints and name the offending field. */
	std::string bias257 = R"(,"logit_bias":{)";
	for (int i = 0; i < 257; i++)
		bias257 += (i ? "," : "") + std::string("\"") + std::to_string(i) + "\":1";
	bias257 += "}";
	struct Bad {
		const char *extra;
		const char *needle;
	};
	const std::vector<Bad> bad = {
		{R"(,"frequency_penalty":3.0)", "frequency_penalty"},
		{R"(,"frequency_penalty":-2.5)", "frequency_penalty"},
		{R"(,"frequency_penalty":"high")", "frequency_penalty"},
		{R"(,"presence_penalty":-2.5)", "presence_penalty"},
		{R"(,"presence_penalty":2.01)", "presence_penalty"},
		{R"(,"presence_penalty":true)", "presence_penalty"},
		{R"(,"logprobs":true,"top_logprobs":21)", "top_logprobs"},
		{R"(,"top_logprobs":5)", "top_logprobs"},
		{R"(,"logprobs":false,"top_logprobs":2)", "top_logprobs"},
		{R"(,"logprobs":true,"top_logprobs":-1)", "top_logprobs"},
		{R"(,"logprobs":true,"top_logprobs":1.5)", "top_logprobs"},
		{R"(,"logprobs":"yes")", "logprobs"},
		{R"(,"logprobs":3)", "logprobs"},
		{R"(,"logit_bias":{"999":1})", "logit_bias"},
		{R"(,"logit_bias":{"5":101})", "logit_bias"},
		{R"(,"logit_bias":{"5":-100.5})", "logit_bias"},
		{R"(,"logit_bias":{"abc":1})", "logit_bias"},
		{R"(,"logit_bias":{"05":1})", "logit_bias"},
		{R"(,"logit_bias":{"-1":1})", "logit_bias"},
		{R"(,"logit_bias":{"5":"x"})", "logit_bias"},
		{R"(,"logit_bias":[1,2])", "logit_bias"},
	};
	for (const Bad &b : bad) {
		const std::string r = chat(b.extra);
		CHECK(r.find("400 Bad Request") != std::string::npos &&
		              http_body(r).find(b.needle) != std::string::npos,
		      std::string("chat must reject ") + b.extra + ": " + http_body(r));
		/* The legacy endpoint shares every cap except the chat-only logprobs spelling. */
		if (std::strstr(b.extra, "logprobs") == nullptr) {
			const std::string rc = completion(b.extra);
			CHECK(rc.find("400 Bad Request") != std::string::npos &&
			              http_body(rc).find(b.needle) != std::string::npos,
			      std::string("completions must reject ") + b.extra + ": " +
			              http_body(rc));
		}
	}
	{
		const std::string r = chat(bias257);
		CHECK(r.find("400 Bad Request") != std::string::npos &&
		              http_body(r).find("256") != std::string::npos,
		      "257 logit_bias entries must be rejected: " + http_body(r));
	}
	for (const char *extra :
	     {R"(,"logprobs":-1)", R"(,"logprobs":21)", R"(,"logprobs":"yes")",
	      R"(,"logprobs":2.5)", R"(,"logprobs":true)", R"(,"logprobs":2,"echo":true)"}) {
		const std::string r = completion(extra);
		CHECK(r.find("400 Bad Request") != std::string::npos &&
		              http_body(r).find("logprobs") != std::string::npos,
		      std::string("completions must reject ") + extra + ": " + http_body(r));
	}

	/* 2. The cap boundaries and JSON nulls are accepted. */
	{
		const std::string r = chat(
			R"(,"frequency_penalty":2.0,"presence_penalty":-2.0,"logit_bias":{"5":100,"6":-100},"logprobs":true,"top_logprobs":20)");
		CHECK(r.find("200 OK") != std::string::npos,
		      "boundary values must be accepted: " + http_body(r));
		const std::string rn = chat(
			R"(,"frequency_penalty":null,"presence_penalty":null,"logit_bias":null,"logprobs":null,"top_logprobs":null)");
		CHECK(rn.find("200 OK") != std::string::npos &&
		              http_body(rn).find("\"logprobs\"") == std::string::npos,
		      "null controls behave as absent: " + http_body(rn));
		const std::string rp = completion(R"(,"logprobs":20)");
		CHECK(rp.find("200 OK") != std::string::npos,
		      "completions logprobs 20 is accepted: " + http_body(rp));
	}

	/* 3. A plain request carries no logprobs field. */
	{
		const std::string r = chat("");
		CHECK(r.find("200 OK") != std::string::npos &&
		              http_body(r).find("\"logprobs\"") == std::string::npos,
		      "no logprobs unless requested");
	}

	/* 4. Non-streaming chat logprobs. */
	JsonValue nonstream;
	{
		const std::string r = chat(R"(,"logprobs":true,"top_logprobs":3)");
		CHECK(r.find("200 OK") != std::string::npos,
		      "chat logprobs request: " + http_body(r));
		nonstream = parse_resp_json(r);
		const JsonValue *cont = chat_logprob_content(nonstream);
		CHECK(cont && !cont->as_array().empty(),
		      "choices[0].logprobs.content must list the sampled tokens: " + http_body(r));
		const JsonValue *ctok = nonstream.find("usage")
		                                ? nonstream.find("usage")->find("completion_tokens")
		                                : nullptr;
		CHECK(ctok && cont->as_array().size() <= static_cast<size_t>(ctok->as_int()) &&
		              cont->as_array().size() + 1u >= static_cast<size_t>(ctok->as_int()),
		      "one entry per generated token (the closing EOS aside)");
		for (const JsonValue &e : cont->as_array()) {
			CHECK(chat_logprob_entry_ok(e, 3u),
			      "valid logprobs entry: " + json_stringify(e));
			const JsonValue &top0 = e.find("top_logprobs")->as_array()[0];
			CHECK(std::fabs(top0.find("logprob")->as_double() -
			                e.find("logprob")->as_double()) < 1e-6,
			      "greedy decoding samples the top-1 token: " + json_stringify(e));
		}
		const JsonValue *rf = first_choice(nonstream)->find("logprobs")->find("refusal");
		CHECK(rf && rf->is_null(), "refusal is null like OpenAI");
	}
	/* 5. Streaming chat logprobs carry the same entries, spread over the delta chunks. */
	{
		const std::string raw = chat(R"(,"logprobs":true,"top_logprobs":3,"stream":true)");
		CHECK(raw.find("data: [DONE]") != std::string::npos, "stream completes");
		std::vector<const JsonValue *> entries;
		const std::vector<JsonValue> chunks = sse_data_chunks(raw);
		for (const JsonValue &c : chunks) {
			if (const JsonValue *cont = chat_logprob_content(c)) {
				for (const JsonValue &e : cont->as_array())
					entries.push_back(&e);
			}
		}
		const JsonValue *want = chat_logprob_content(nonstream);
		CHECK(entries.size() == want->as_array().size(),
		      "streamed logprob count equals non-streaming: " +
		              std::to_string(entries.size()) + " vs " +
		              std::to_string(want->as_array().size()));
		for (size_t i = 0; i < entries.size(); i++) {
			CHECK(chat_logprob_entry_ok(*entries[i], 3u), "valid streamed entry");
			CHECK(entries[i]->find("token")->as_string() ==
			                      want->as_array()[i].find("token")->as_string() &&
			              std::fabs(entries[i]->find("logprob")->as_double() -
			                        want->as_array()[i].find("logprob")->as_double()) <
			                      1e-6,
			      "streamed entry " + std::to_string(i) +
			              " equals the non-streaming one");
		}
	}

	/* 6. Legacy completions logprobs: tokens / token_logprobs / top_logprobs / text_offset, streaming and not. */
	std::vector<std::string> legacy_tokens;
	{
		const std::string r = completion(R"(,"logprobs":2)");
		CHECK(r.find("200 OK") != std::string::npos,
		      "completions logprobs request: " + http_body(r));
		const JsonValue j = parse_resp_json(r);
		const JsonValue *ch = first_choice(j);
		const JsonValue *lp = ch ? ch->find("logprobs") : nullptr;
		const JsonValue *tokens = lp ? lp->find("tokens") : nullptr;
		const JsonValue *tlp = lp ? lp->find("token_logprobs") : nullptr;
		const JsonValue *top = lp ? lp->find("top_logprobs") : nullptr;
		const JsonValue *offs = lp ? lp->find("text_offset") : nullptr;
		CHECK(tokens && tlp && top && offs && tokens->is_array() && tlp->is_array() &&
		              top->is_array() && offs->is_array(),
		      "legacy logprobs object shape: " + http_body(r));
		const size_t n = tokens->as_array().size();
		CHECK(n >= 1u && tlp->as_array().size() == n && top->as_array().size() == n &&
		              offs->as_array().size() == n,
		      "legacy logprobs arrays are parallel");
		std::string joined;
		int64_t prev_off = -1;
		for (size_t i = 0; i < n; i++) {
			CHECK(tokens->as_array()[i].is_string() && tlp->as_array()[i].is_number() &&
			              std::isfinite(tlp->as_array()[i].as_double()) &&
			              tlp->as_array()[i].as_double() <= 1e-6,
			      "legacy token / token_logprob entry");
			CHECK(top->as_array()[i].is_object() &&
			              !top->as_array()[i].as_object().empty() &&
			              top->as_array()[i].as_object().size() <= 3u,
			      "legacy top_logprobs holds the top 2 plus the sampled token");
			CHECK(offs->as_array()[i].is_int() &&
			              offs->as_array()[i].as_int() >= prev_off,
			      "text_offset is non-decreasing");
			prev_off = offs->as_array()[i].as_int();
			joined += tokens->as_array()[i].as_string();
			legacy_tokens.push_back(tokens->as_array()[i].as_string());
		}
		CHECK(offs->as_array()[0].as_int() == 0, "first text_offset is 0");
		CHECK(joined == ch->find("text")->as_string(),
		      "tokens concatenate to the completion text: " + joined);
	}
	{
		const std::string raw = completion(R"(,"logprobs":2,"stream":true)");
		CHECK(raw.find("data: [DONE]") != std::string::npos, "completion stream completes");
		std::vector<std::string> streamed;
		for (const JsonValue &c : sse_data_chunks(raw)) {
			const JsonValue *ch = first_choice(c);
			const JsonValue *lp = ch ? ch->find("logprobs") : nullptr;
			const JsonValue *tk =
				(lp && lp->is_object()) ? lp->find("tokens") : nullptr;
			if (tk && tk->is_array()) {
				for (const JsonValue &t : tk->as_array())
					streamed.push_back(t.as_string());
			}
		}
		CHECK(streamed == legacy_tokens,
		      "streamed completion logprob tokens equal the non-streaming ones");
	}

	/* 7. logit_bias reaches the sampler through HTTP: +100 forces the token. */
	{
		const std::string r = completion(R"(,"logit_bias":{"5":100})");
		const JsonValue j = parse_resp_json(r);
		const JsonValue *ch = first_choice(j);
		CHECK(r.find("200 OK") != std::string::npos && ch && ch->find("text") &&
		              ch->find("text")->as_string() == "ffff",
		      "logit_bias +100 forces 'f': " + http_body(r));
		const std::string rc = chat(
			R"(,"logit_bias":{"5":100},"chat_template_kwargs":{"enable_thinking":false})");
		CHECK(first_content(parse_resp_json(rc)) == "ffff",
		      "chat logit_bias forces 'f': " + http_body(rc));
	}
	srv.stop();
	std::printf("[PASS] serve_sampling_http (400 caps, boundaries, chat + legacy logprobs "
	            "streaming/non-streaming, bias over HTTP)\n");
}

/* ---- Hidden-state extraction, DualGpuEngine::embed_sequence() and POST /v1/embeddings ---- */

} /* namespace cinder::serve_test */
