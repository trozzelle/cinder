#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"
#include <arpa/inet.h>
#include <limits>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_serve_structured_outputs(const fs::path &dir)
{
	CinderServer srv;
	std::string err;
	CHECK(srv.start(constrained_server_opts(dir, "q3-json"), &err) == 0, err.c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();
	const std::string no_think = R"("chat_template_kwargs":{"enable_thinking":false})";
	/* Bounded schema: whitespace gaps are capped, so 512 tokens always suffice to finish. */
	auto schema_req = [&](bool stream, const std::string &extra) {
		return std::string(
			       R"({"model":"q3-json","messages":[{"role":"user","content":"Pick a color."}],"max_tokens":512,)") +
		       no_think +
		       R"(,"response_format":{"type":"json_schema","json_schema":{"name":"pick","strict":true,"schema":)" +
		       kTestSchema + "}}" + (stream ? R"(,"stream":true)" : "") + extra + "}";
	};

	/* 1. Non-streaming json_schema: schema-valid JSON content, natural stop. */
	{
		std::string r = post_chat(port, schema_req(false, R"(,"temperature":0)"));
		CHECK(r.find("200 OK") != std::string::npos,
		      "json_schema request must succeed: " + http_body(r));
		JsonValue j = parse_resp_json(r);
		const JsonValue &ch = j.find("choices")->as_array()[0];
		const std::string content = ch.find("message")->find("content")->as_string();
		CHECK(schema_output_ok(content),
		      "json_schema content must satisfy the schema: " + http_body(r));
		CHECK(ch.find("finish_reason")->as_string() == "stop",
		      "json_schema finishes with stop");
	}
	/* 2. Streaming json_schema. */
	{
		SseSummary s =
			summarize_sse(post_chat(port, schema_req(true, R"(,"temperature":0)")));
		CHECK(s.done && s.finish == "stop" && schema_output_ok(s.content),
		      "streamed json_schema content: " + s.content);
	}
	/* 3. json_object: output is a JSON object (or a valid prefix of one when cut by max_tokens). */
	{
		std::string body =
			R"({"model":"q3-json","messages":[{"role":"user","content":"x"}],"max_tokens":24,)" +
			no_think + R"(,"response_format":{"type":"json_object"}})";
		JsonValue j = parse_resp_json(post_chat(port, body));
		const JsonValue *chp = first_choice(j);
		CHECK(chp && chp->find("message") && chp->find("finish_reason"),
		      "json_object response shape");
		const JsonValue &ch = *chp;
		const std::string content = first_content(j);
		const size_t first = content.find_first_not_of(" \t\r\n");
		CHECK(first != std::string::npos && content[first] == '{',
		      "json_object output starts an object: " + content);
		JsonValue parsed;
		if (ch.find("finish_reason")->as_string() == "stop")
			CHECK(json_parse(content, parsed) == 0 && parsed.is_object(),
			      "finished json_object output parses");
	}
	/* 4. Validation errors are 400s with explicit messages. */
	{
		auto expect400 = [&](const std::string &rf, const char *needle) -> bool {
			std::string body =
				R"({"model":"q3-json","messages":[{"role":"user","content":"x"}],"response_format":)" +
				rf + "}";
			std::string r = post_chat(port, body);
			return r.find("400 Bad Request") != std::string::npos &&
			       http_body(r).find(needle) != std::string::npos;
		};
		CHECK(expect400(R"({"type":"xml"})", "unsupported response_format"),
		      "unknown response_format type");
		CHECK(expect400(R"({"type":"json_schema","json_schema":{"name":"x"}})", "schema"),
		      "json_schema without schema");
		CHECK(expect400(
			      R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"array","uniqueItems":true}}})",
			      "uniqueItems"),
		      "unsupported schema keyword");
		CHECK(expect400(
			      R"({"type":"json_schema","json_schema":{"name":"x","schema":{"$ref":"#/$defs/none"}}})",
			      "$ref"),
		      "unresolvable $ref");
		{
			std::string props, branches;
			for (int i = 0; i < 46; i++) {
				props += (i ? "," : "") + std::string("\"f") + std::to_string(i) +
				         R"(":{"type":"string"})";
				branches += (i ? "," : "") + std::string(R"({"required":["f)") +
				            std::to_string(i) + "\"]}";
			}
			CHECK(expect400(
				      R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object","properties":{)" +
					      props +
					      R"(},"additionalProperties":false,"anyOf":[)" +
					      branches + "]}}}",
				      "ambiguous"),
			      "schema whose anyOf branches overflow the matcher is a 400, not an "
			      "empty completion");
		}
		CHECK(expect400(R"("json")", "response_format"), "non-object response_format");
		CHECK(expect400(
			      R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"string","pattern":"(a)\\1"}}})",
			      "backreference"),
		      "unsupported regex backreference");
		CHECK(expect400(
			      R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object","properties":{"s":{"type":"string"}},"if":{"properties":{"s":{"pattern":"^a"}}},"then":{"required":["s"]}}}})",
			      "non-discriminable"),
		      "unsupported non-discriminable if");
	}
	/* 4a. Expanded schema features (pattern, fractional bounds, multipleOf, patternProperties, dependentRequired, contains, if/then/else). */
	{
		const std::string exp_schema = R"({
			"type":"object",
			"properties":{
				"code":{"type":"string","pattern":"^[a-z]{2}-[0-9]{2}$"},
				"score":{"type":"number","exclusiveMinimum":0.25,"maximum":1.75,"multipleOf":0.25},
				"kind":{"enum":["a","b"]},
				"flag":{"type":"integer","minimum":0,"maximum":9},
				"tags":{"type":"array","items":{"type":"integer","minimum":1,"maximum":3},"contains":{"const":2},"minContains":1,"maxContains":1,"maxItems":3}
			},
			"required":["code","score","kind"],
			"patternProperties":{"^m_[a-z]$":{"type":"integer","minimum":1,"maximum":5}},
			"propertyNames":{"pattern":"^(?:code|score|kind|flag|tags|m_[a-z])$"},
			"dependentRequired":{"flag":["tags"]},
			"minProperties":3,
			"maxProperties":5,
			"if":{"properties":{"kind":{"const":"a"}},"required":["kind"]},
			"then":{"required":["flag"]},
			"else":{"properties":{"flag":{"type":"integer","minimum":0,"maximum":1}}}
		})";
		const std::string req =
			R"({"model":"q3-json","messages":[{"role":"user","content":"Generate record."}],"max_tokens":512,"temperature":0,)" +
			no_think +
			R"(,"response_format":{"type":"json_schema","json_schema":{"name":"rec","strict":true,"schema":)" +
			exp_schema + "}}}";
		const std::string r = post_chat(port, req);
		CHECK(r.find("200 OK") != std::string::npos,
		      "expanded json_schema request must succeed: " + http_body(r));
		JsonValue j = parse_resp_json(r);
		const JsonValue *chp = first_choice(j);
		CHECK(chp && chp->find("finish_reason") &&
		              chp->find("finish_reason")->as_string() == "stop",
		      "expanded json_schema finishes with stop: " + http_body(r));
		JsonValue obj;
		CHECK(json_parse(first_content(j), obj) == 0 && obj.is_object(),
		      "expanded json_schema parses as object: " + first_content(j));
		const JsonValue *code = obj.find("code"), *score = obj.find("score"),
				*kind = obj.find("kind"), *flag = obj.find("flag"),
				*tags = obj.find("tags");
		const bool code_ok = code && code->is_string() && code->as_string().size() == 5u &&
		                     code->as_string()[0] >= 'a' && code->as_string()[0] <= 'z' &&
		                     code->as_string()[1] >= 'a' && code->as_string()[1] <= 'z' &&
		                     code->as_string()[2] == '-' && code->as_string()[3] >= '0' &&
		                     code->as_string()[3] <= '9' && code->as_string()[4] >= '0' &&
		                     code->as_string()[4] <= '9';
		const double sv = score && score->is_number() ? score->as_double() : -1.0;
		const bool score_ok = score && score->is_number() && sv > 0.25 && sv <= 1.75 &&
		                      std::fabs(sv * 4.0 - std::round(sv * 4.0)) < 1e-9;
		const bool kind_ok = kind && kind->is_string() &&
		                     (kind->as_string() == "a" || kind->as_string() == "b");
		const bool cond_ok =
			kind_ok && (kind->as_string() == "a"
		                            ? (flag && flag->is_int() && flag->as_int() >= 0 &&
		                               flag->as_int() <= 9)
		                            : (!flag || (flag->is_int() && flag->as_int() >= 0 &&
		                                         flag->as_int() <= 1)));
		bool dep_tags_ok = true;
		if (flag) {
			if (!tags || !tags->is_array() || tags->as_array().empty() ||
			    tags->as_array().size() > 3u) {
				dep_tags_ok = false;
			} else {
				int twos = 0;
				for (const JsonValue &tv : tags->as_array())
					if (tv.is_int() && tv.as_int() == 2)
						twos++;
				dep_tags_ok = (twos == 1);
			}
		}
		CHECK(code_ok && score_ok && cond_ok && dep_tags_ok &&
		              obj.as_object().size() >= 3u && obj.as_object().size() <= 5u,
		      "expanded json_schema satisfies all constraints: " + first_content(j));
	}
	/* 4b. Branches sharing the prefix {"k":{...}} pass the compile-time check but overflow while decoding. */
	{
		std::string
			inner = R"({"type":"object","additionalProperties":false,"properties":{)",
			branches;
		for (int i = 0; i < 64; i++)
			inner += (i ? "," : "") + std::string("\"o") + std::to_string(i) +
			         R"(":{"type":"boolean"})";
		inner += "}}";
		for (int b = 0; b < 32; b++)
			branches +=
				(b ? "," : "") +
				std::string(
					R"({"type":"object","additionalProperties":false,"required":["k","b)") +
				std::to_string(b) + R"("],"properties":{"k":)" + inner + R"(,"b)" +
				std::to_string(b) + R"(":{"type":"integer"}}})";
		const std::string body =
			R"({"model":"q3-json","messages":[{"role":"user","content":"x"}],"max_tokens":96,"temperature":0,)" +
			no_think +
			R"(,"response_format":{"type":"json_schema","json_schema":{"name":"o","schema":{"anyOf":[)" +
			branches + "]}}}";
		const std::string r = post_chat(port, body + "}");
		CHECK(r.find("500 Internal Server Error") != std::string::npos &&
		              http_body(r).find("parse-state") != std::string::npos,
		      "decode-time grammar overflow is a 500: " + http_body(r));
		const std::string rs = post_chat(port, body + R"(,"stream":true})");
		CHECK(rs.find("data: [DONE]") == std::string::npos &&
		              rs.find("\"finish_reason\":\"stop\"") == std::string::npos,
		      "an overflowed stream ends without a finish chunk or [DONE]");
	}
	/* 5. Four concurrent constrained clients (mixed streaming, sampling seeds) in one batch. */
	{
		std::vector<std::string> out(4u);
		std::vector<std::thread> th;
		for (size_t i = 0; i < 4u; i++) {
			th.emplace_back([&, i]() {
				const std::string extra =
					R"(,"temperature":0.9,"seed":)" + std::to_string(11 + i);
				const std::string r =
					post_chat(port, schema_req(i % 2u == 0u, extra));
				out[i] = (i % 2u == 0u) ? summarize_sse(r).content
				                        : first_content(parse_resp_json(r));
			});
		}
		for (auto &t : th)
			t.join();
		for (size_t i = 0; i < 4u; i++)
			CHECK(schema_output_ok(out[i]),
			      "concurrent constrained client " + std::to_string(i) + ": " + out[i]);
	}
	/* 6. Disconnect mid-stream of a long constrained request: the slot is released. */
	{
		int fd = ::socket(AF_INET, SOCK_STREAM, 0);
		CHECK(fd >= 0, "socket");
		struct sockaddr_in sa{};
		sa.sin_family = AF_INET;
		sa.sin_port = htons(port);
		inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
		CHECK(::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) == 0,
		      "connect");
		const std::string body =
			R"({"model":"q3-json","messages":[{"role":"user","content":"x"}],"max_tokens":3000,)" +
			no_think + R"(,"stream":true,"response_format":{"type":"json_object"}})";
		const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: "
		                        "localhost\r\nContent-Type: application/json\r\n"
		                        "Content-Length: " +
		                        std::to_string(body.size()) + "\r\n\r\n" + body;
		(void)::send(fd, req.data(), req.size(), 0);
		char buf[256];
		CHECK(::recv(fd, buf, sizeof(buf), 0) > 0, "constrained stream started");
		::close(fd);
		bool drained = false;
		for (int w = 0; w < 300 && !drained; w++) {
			drained = metric_u64(port, "cinder_serve_active_requests") == 0u;
			if (!drained)
				usleep(10000);
		}
		CHECK(drained, "constrained request must be cancelled after disconnect");
	}
	/*
	 * 7. Thinking left at the server default: whether a sampled run opens <think> or answers at once,
	 * any content it produces is schema-valid (never unconstrained text), and some runs do answer.
	 */
	{
		size_t answered = 0u;
		for (int seed = 1; seed <= 12; seed++) {
			const std::string body =
				R"({"model":"q3-json","messages":[{"role":"user","content":"Pick a color."}],"max_tokens":192,)"
				R"("temperature":1.0,"seed":)" +
				std::to_string(seed) +
				R"(,"response_format":{"type":"json_schema","json_schema":{"name":"pick","schema":)" +
				std::string(kTestSchema) + "}}";
			for (bool stream : {false, true}) {
				const std::string r = post_chat(
					port, body + (stream ? R"(,"stream":true})" : "}"));
				std::string content, finish;
				if (stream) {
					SseSummary s = summarize_sse(r);
					CHECK(s.done, "default-thinking stream completes");
					content = s.content;
					finish = s.finish;
				} else {
					JsonValue j = parse_resp_json(r);
					const JsonValue *ch = first_choice(j);
					CHECK(r.find("200 OK") != std::string::npos && ch &&
					              ch->find("finish_reason"),
					      "default-thinking json_schema: " + http_body(r));
					content = first_content(j);
					finish = ch->find("finish_reason")->as_string();
				}
				if (finish == "length") {
					/* Cut off by max_tokens (thinking or a late answer): whatever answer text exists is a JSON prefix. */
					const size_t f = content.find_first_not_of(" \t\r\n");
					CHECK(f == std::string::npos || content[f] == '{',
					      "a truncated answer is still constrained JSON: " +
					              content);
					continue;
				}
				CHECK(finish == "stop" && schema_output_ok(content),
				      "default-thinking content must satisfy the schema (seed " +
				              std::to_string(seed) + "): " + content);
				answered++;
			}
		}
		CHECK(answered >= 2u, "some default-thinking runs must produce an answer: " +
		                              std::to_string(answered));
	}
	/* 8. The constrained counter is incremented by the worker for submitted requests only, so it never exceeds the total. */
	CHECK(metric_u64(port, "cinder_serve_constrained_requests_total") >= 10u &&
	              metric_u64(port, "cinder_serve_constrained_requests_total") <=
	                      metric_u64(port, "cinder_serve_requests_total"),
	      "constrained request counter never exceeds submitted requests");
	srv.stop();
	std::printf("[PASS] serve_structured_outputs (json_schema/json_object, SSE, 4-client "
	            "batch, cancel, 400s)\n");
}

namespace
{
struct InjectedWindowAbort {
};

/*
 * Legal tokens alternate parity with the number of accepted tokens, so legality depends on the whole accepted
 * history: a draft token that is never rolled back, or a token accepted twice, corrupts every later mask.
 */
struct ParityConstraint final : TokenConstraint {
	std::vector<int32_t> accepted;
	size_t saved = 0u;
	uint32_t saves = 0u;
	uint32_t restores = 0u;
	bool held = false;                  /* between save_checkpoint() and restore_checkpoint() */
	uint32_t abort_on_held_accept = 0u; /* n > 0: throw from the n-th accept made while held */
	uint32_t held_accepts = 0u;

	void mask_logits(float *logits, uint32_t vocab_size) override
	{
		for (uint32_t i = 0; i < vocab_size; i++) {
			if ((i & 1u) != (accepted.size() & 1u))
				logits[i] = -std::numeric_limits<float>::infinity();
		}
	}
	bool accept_token(int32_t token_id) override
	{
		if (held && abort_on_held_accept != 0u && ++held_accepts == abort_on_held_accept)
			throw InjectedWindowAbort{};
		if ((static_cast<uint32_t>(token_id) & 1u) != (accepted.size() & 1u))
			return false;
		accepted.push_back(token_id);
		return true;
	}
	void save_checkpoint() override
	{
		saved = accepted.size();
		saves++;
		held = true;
	}
	void restore_checkpoint() override
	{
		accepted.resize(saved);
		restores++;
		held = false;
	}
};

/* The tiny native-MTP engine on CPU: slot 0 drafts three tokens per round. */
void check_constrained_speculation_rollback(const fs::path &mtp_dir)
{
	const EngineOptions opts = constrained_mtp_options(mtp_dir);
	GenerateRequest req;
	req.prompt_ids = {1, 2, 3, 4, 5, 6};
	req.max_tokens = 14u;
	std::string err;

	/* The same constrained request decoded one token at a time is the reference. */
	RunStats ref;
	{
		EngineOptions ref_opts = opts;
		ref_opts.mode = ExecMode::SingleCpu;
		DualGpuEngine ref_eng;
		CHECK(ref_eng.init(ref_opts, &err) == 0, err.c_str());
		GenerateRequest r = req;
		r.constraint = std::make_shared<ParityConstraint>();
		CHECK(ref_eng.generate(r, ref, nullptr, &err) == 0, err.c_str());
		ref_eng.shutdown();
	}
	CHECK(ref.generated_ids.size() >= 4u,
	      "reference constrained run must produce several tokens");

	DualGpuEngine eng;
	CHECK(eng.init(opts, &err) == 0, err.c_str());
	RunStats plain;
	CHECK(eng.generate(req, plain, nullptr, &err) == 0, err.c_str());
	CHECK(plain.spec_drafted > 0u, "unconstrained request uses MTP speculation");

	GenerateRequest constrained = req;
	auto pc = std::make_shared<ParityConstraint>();
	constrained.constraint = pc;
	RunStats sc;
	CHECK(eng.generate(constrained, sc, nullptr, &err) == 0, err.c_str());
	CHECK(sc.spec_rounds > 0u && sc.spec_drafted > 0u,
	      "constrained request must take the speculative path: rounds=" +
	              std::to_string(sc.spec_rounds) +
	              " drafted=" + std::to_string(sc.spec_drafted));
	CHECK(sc.generated_ids == ref.generated_ids,
	      "speculative constrained tokens must equal the non-speculative run");
	for (size_t i = 0; i < sc.generated_ids.size(); i++)
		CHECK((static_cast<uint32_t>(sc.generated_ids[i]) & 1u) == (i & 1u),
		      "token " + std::to_string(i) +
		              " must respect the mask (draft and verify rows are both masked)");
	CHECK(pc->accepted == sc.generated_ids,
	      "after every rollback the constraint must hold exactly the emitted tokens");
	CHECK(pc->saves == sc.spec_rounds && pc->restores == pc->saves,
	      "one checkpoint saved and restored per speculative round: saves=" +
	              std::to_string(pc->saves) + " restores=" + std::to_string(pc->restores) +
	              " rounds=" + std::to_string(sc.spec_rounds));
	eng.shutdown();
	std::printf("[PASS] constrained speculation rollback (MTP, CPU): rounds=%llu drafted=%llu "
	            "accepted=%llu\n",
	            static_cast<unsigned long long>(sc.spec_rounds),
	            static_cast<unsigned long long>(sc.spec_drafted),
	            static_cast<unsigned long long>(sc.spec_accepted));
}

/*
 * An abrupt exit in the middle of a draft window must not strand the constraint advanced over unemitted drafts with its
 * checkpoint still held. No engine option makes a draft step fail (the KV limit clamps every window and the backends
 * only reject arguments the scheduler never builds), so the exit is injected from the constraint callback: it leaves
 * the round between save_checkpoint() and restore_checkpoint() by the same route a failed draft step takes.
 */
void check_constrained_speculation_aborted_window(const fs::path &mtp_dir)
{
	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(constrained_mtp_options(mtp_dir), &err) == 0, err.c_str());

	auto pc = std::make_shared<ParityConstraint>();
	pc->abort_on_held_accept = 2u; /* the second draft of the first window */
	std::vector<int32_t> emitted;
	bool done = false;
	BatchSubmitItem item{};
	item.req.prompt_ids = {1, 2, 3, 4, 5, 6};
	item.req.max_tokens = 14u;
	item.req.constraint = pc;
	item.on_token = [&](int32_t id, const std::string &) { emitted.push_back(id); };
	item.on_done = [&](int, const RunStats &, const std::string &) { done = true; };
	CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit the constrained request");

	bool aborted = false;
	std::string step_err;
	try {
		for (int guard = 0; !done; guard++) {
			CHECK(guard < 200,
			      "the request neither finished nor reached a draft window");
			(void)eng.step_batch(&step_err);
		}
	} catch (const InjectedWindowAbort &) {
		aborted = true;
	}
	CHECK(aborted, "the first draft window must be aborted by the injected fault");
	CHECK(pc->saves == 1u && pc->restores == 1u && !pc->held,
	      "the aborted window must still rewind its checkpoint: saves=" +
	              std::to_string(pc->saves) + " restores=" + std::to_string(pc->restores) +
	              (pc->held ? " (still held)" : " (released)"));
	CHECK(emitted.size() == 1u && pc->accepted == emitted,
	      "the constraint must hold exactly the emitted tokens, not the drafts: accepted=" +
	              std::to_string(pc->accepted.size()) +
	              " emitted=" + std::to_string(emitted.size()));

	/* The aborted request is torn down like any cancelled one. */
	eng.cancel_all_batch_requests();
	for (int guard = 0; !done; guard++) {
		CHECK(guard < 50, "a cancel must finish the aborted request");
		(void)eng.step_batch(&step_err);
	}
	CHECK(eng.batch_status().active_slots == 0u, "no slot may stay active after the cancel");
	eng.shutdown();
	std::printf("[PASS] constrained speculation aborted window: checkpoint rewound (saves=%u "
	            "restores=%u, %zu token emitted)\n",
	            pc->saves, pc->restores, emitted.size());
}

/* A second client arriving mid-speculation moves a grammar-constrained request to batched decode without losing its state. */
void check_constrained_speculation_switch(const fs::path &json_dir)
{
	EngineOptions opts;
	opts.model_path = json_dir.string();
	opts.mode = ExecMode::Speculative;
	opts.draft_mode = DraftMode::Mtp;
	opts.target_gpu = GpuChoice::Cpu;
	opts.draft_gpu = GpuChoice::Cpu;
	opts.draft_tokens = 2u;
	opts.wire_f32 = true;
	opts.context_len = 512u;
	opts.prefill_chunk = 8u;
	opts.max_batch_size = 2u;
	opts.temperature = 0.0f;
	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, err.c_str());
	const auto trie = TokenTrie::build(eng.tokenizer());
	JsonValue schema;
	CHECK(json_parse(kTestSchema, schema, &err) == 0, err.c_str());
	auto grammar = std::make_shared<Grammar>();
	CHECK(build_json_schema_grammar(schema, *grammar, &err) == 0, err.c_str());

	struct Client {
		bool done = false;
		int rc = 0;
		RunStats stats;
		std::string text;
	};
	Client first, second;
	auto make_item = [&](Client &c) {
		BatchSubmitItem item{};
		item.req.prompt_ids = {1, 2, 3, 4, 5, 6};
		item.req.max_tokens = 96u;
		item.req.constraint = std::make_shared<GrammarConstraint>(grammar, trie);
		item.on_token = [&c, &eng](int32_t id, const std::string &piece) {
			if (!eng.tokenizer().is_eos(id))
				c.text += piece;
		};
		item.on_done = [&c](int rc, const RunStats &st, const std::string &) {
			c.done = true;
			c.rc = rc;
			c.stats = st;
		};
		return item;
	};

	CHECK(eng.submit_batch_request(make_item(first)) == 0, "submit first client");
	std::string step_err;
	for (int guard = 0; eng.batch_status().decoding_slots == 0u && !first.done; guard++) {
		CHECK(guard < 200, "first client never reached decode");
		(void)eng.step_batch(&step_err);
	}
	for (int i = 0; i < 2; i++)
		(void)eng.step_batch(&step_err);
	CHECK(!first.done && eng.batch_status().spec_mode_active,
	      "first client must still be decoding in solo speculative mode when the second "
	      "arrives");

	CHECK(eng.submit_batch_request(make_item(second)) == 0, "submit second client");
	for (int guard = 0; !(first.done && second.done); guard++) {
		CHECK(guard < 4000, "clients did not finish: " + step_err);
		(void)eng.step_batch(&step_err);
	}
	CHECK(first.rc == 0 && second.rc == 0, "both clients finish cleanly: " + step_err);
	CHECK(schema_output_ok(first.text),
	      "first client (speculative then batched) output: " + first.text);
	CHECK(schema_output_ok(second.text), "second client (batched) output: " + second.text);
	CHECK(first.stats.spec_rounds >= 1u, "first client speculated before the switch");
	CHECK(second.stats.spec_drafted == 0u,
	      "the second client never takes the solo speculative path");
	eng.shutdown();
	std::printf("[PASS] constrained speculation switches to batched decode (first: %llu "
	            "rounds, both schema-valid)\n",
	            static_cast<unsigned long long>(first.stats.spec_rounds));
}

} /* namespace */

void test_constrained_requests_use_speculation(const fs::path &tmp_root)
{
	fs::path mtp_dir = tmp_root / "q35_mtp_constrained";
	create_tiny_qwen35_mtp_dir(mtp_dir);
	check_constrained_speculation_rollback(mtp_dir);
	check_constrained_speculation_aborted_window(mtp_dir);

	fs::path json_dir = tmp_root / "q35_mtp_json";
	create_tiny_qwen35_mtp_dir(json_dir, /*json_vocab=*/true);
	check_constrained_speculation_switch(json_dir);

	/* Over HTTP: response_format json_schema and tool_choice required run speculatively and stay schema-valid. */
	ServerOptions so = constrained_server_opts(json_dir, "q35-mtp");
	so.engine.mode = ExecMode::Speculative;
	so.engine.draft_mode = DraftMode::Mtp;
	so.engine.target_gpu = GpuChoice::Cpu;
	so.engine.draft_gpu = GpuChoice::Cpu;
	so.engine.draft_tokens = 2u;
	so.engine.wire_f32 = true;
	so.engine.max_batch_size = 2u;
	CinderServer srv;
	std::string err;
	CHECK(srv.start(so, &err) == 0, err.c_str());
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();
	const std::string no_think = R"("chat_template_kwargs":{"enable_thinking":false})";
	const std::string schema_body =
		std::string(
			R"({"model":"q35-mtp","messages":[{"role":"user","content":"Pick a color."}],"max_tokens":512,)") +
		R"("temperature":0,)" + no_think +
		R"(,"response_format":{"type":"json_schema","json_schema":{"name":"pick","strict":true,"schema":)" +
		kTestSchema + "}}}";
	const std::string tool_body =
		std::string(
			R"({"model":"q35-mtp","messages":[{"role":"user","content":"Time?"}],)") +
		no_think +
		R"(,"temperature":0,"max_tokens":96,"parallel_tool_calls":false,"tool_choice":"required",)" +
		R"("tools":)" + kTestTools + "}";

	CHECK(metric_u64(port, "cinder_serve_spec_drafted_total") == 0u,
	      "no draft before the first request");
	{
		const std::string r = post_chat(port, schema_body);
		CHECK(r.find("200 OK") != std::string::npos,
		      "json_schema request must succeed: " + http_body(r));
		CHECK(schema_output_ok(first_content(parse_resp_json(r))),
		      "json_schema content must satisfy the schema: " + http_body(r));
	}
	const uint64_t drafted_after_schema = metric_u64(port, "cinder_serve_spec_drafted_total");
	CHECK(drafted_after_schema > 0u, "a json_schema request must draft speculatively");
	{
		const std::string r = post_chat(port, tool_body);
		CHECK(r.find("200 OK") != std::string::npos,
		      "tool_choice required request must succeed: " + http_body(r));
		JsonValue j = parse_resp_json(r);
		const JsonValue *chp = first_choice(j);
		const JsonValue *msg = chp ? chp->find("message") : nullptr;
		const JsonValue *tcs = msg ? msg->find("tool_calls") : nullptr;
		CHECK(chp && chp->find("finish_reason") &&
		              chp->find("finish_reason")->as_string() == "tool_calls" && tcs &&
		              tcs->as_array().size() == 1u && tool_call_ok(tcs->as_array()[0]),
		      "tool_choice required call must be schema-valid: " + http_body(r));
	}
	CHECK(metric_u64(port, "cinder_serve_spec_drafted_total") > drafted_after_schema,
	      "a tool_choice required request must draft speculatively");

	/* Two concurrent clients: the later arrival moves the earlier request to batched decode. */
	std::string resp_a, resp_b;
	std::thread ta([&]() { resp_a = post_chat(port, schema_body); });
	std::thread tb([&]() { resp_b = post_chat(port, schema_body); });
	ta.join();
	tb.join();
	for (const std::string *r : {&resp_a, &resp_b}) {
		CHECK(r->find("200 OK") != std::string::npos,
		      "concurrent json_schema request must succeed: " + http_body(*r));
		CHECK(schema_output_ok(first_content(parse_resp_json(*r))),
		      "concurrent json_schema content must satisfy the schema: " + http_body(*r));
	}
	CHECK(metric_u64(port, "cinder_serve_constrained_requests_total") >= 4u,
	      "all four requests were constrained");
	srv.stop();
	std::printf("[PASS] constrained_requests_use_speculation (MTP spec mode, CPU: rollback, "
	            "aborted window, batched switch, "
	            "json_schema + tool_choice over HTTP, 2 concurrent clients)\n");
}

/* ---- OpenAI sampling parity: frequency/presence penalties, logit_bias, logprobs ---- */

} /* namespace cinder::serve_test */
