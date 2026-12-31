#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_serve_tool_calls(const fs::path &q3_dir, const fs::path &q35_dir)
{
	const std::string no_think = R"("chat_template_kwargs":{"enable_thinking":false})";
	{
		CinderServer srv;
		std::string err;
		CHECK(srv.start(constrained_server_opts(q3_dir, "q3-tools"), &err) == 0,
		      err.c_str());
		CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t port = srv.bound_port();
		auto req = [&](const std::string &choice, const std::string &extra) {
			return std::string(
				       R"({"model":"q3-tools","messages":[{"role":"user","content":"Weather in Paris?"}],)") +
			       no_think + R"(,"temperature":0,"max_tokens":96,"tools":)" +
			       kTestTools + R"(,"tool_choice":)" + choice + extra + "}";
		};

		/* 1. Required, one call, non-streaming (Hermes JSON format). */
		{
			std::string r = post_chat(
				port, req(R"("required")", R"(,"parallel_tool_calls":false)"));
			CHECK(r.find("200 OK") != std::string::npos,
			      "required tool call request: " + http_body(r));
			JsonValue j = parse_resp_json(r);
			const JsonValue &ch = j.find("choices")->as_array()[0];
			const JsonValue *msg = ch.find("message");
			CHECK(ch.find("finish_reason")->as_string() == "tool_calls",
			      "finish_reason tool_calls");
			CHECK(msg->find("content")->is_null(),
			      "content is null for a pure tool call");
			const JsonValue *tcs = msg->find("tool_calls");
			CHECK(tcs && tcs->as_array().size() == 1u &&
			              tool_call_ok(tcs->as_array()[0]),
			      "one schema-valid tool call: " + http_body(r));
		}
		/* 2. Named function, streaming: one complete tool_calls delta + finish_reason tool_calls. */
		{
			SseSummary s = summarize_sse(post_chat(
				port, req(R"({"type":"function","function":{"name":"get_time"}})",
			                  R"(,"stream":true,"parallel_tool_calls":false)")));
			CHECK(s.done && s.finish == "tool_calls" && s.tool_calls.size() == 1u &&
			              s.tool_calls[0].find("index")->as_int(-1) == 0 &&
			              tool_call_ok(s.tool_calls[0], "get_time") &&
			              s.content.empty(),
			      "streamed named tool call");
		}
		/* 3. Required with parallel calls allowed: every completed call is valid. */
		{
			JsonValue j = parse_resp_json(
				post_chat(port, req(R"("required")", R"(,"max_tokens":160)")));
			const JsonValue *chp = first_choice(j);
			CHECK(chp && chp->find("message") && chp->find("finish_reason"),
			      "parallel tool calls response shape");
			const std::string fr = chp->find("finish_reason")->as_string();
			const JsonValue *tcs = chp->find("message")->find("tool_calls");
			CHECK((fr == "tool_calls" || fr == "length") && tcs &&
			              !tcs->as_array().empty(),
			      "parallel tool calls");
			for (const JsonValue &tc : tcs->as_array())
				CHECK(tool_call_ok(tc), "parallel tool call valid");
		}
		/* 4. Multi-turn: assistant tool_calls + tool result in history. */
		{
			std::string body =
				std::string(
					R"({"model":"q3-tools","messages":[{"role":"system","content":"Be brief."},)"
					R"({"role":"user","content":"Weather in Rome?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1",)"
					R"("type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},)"
					R"({"role":"tool","tool_call_id":"call_1","content":"{\"temp\":21}"}],)") +
				no_think +
				R"(,"temperature":0,"max_tokens":96,"parallel_tool_calls":false,"tool_choice":"required","tools":)" +
				kTestTools + "}";
			std::string r = post_chat(port, body);
			JsonValue j = parse_resp_json(r);
			const JsonValue *chp = first_choice(j);
			const JsonValue *tcs = (chp && chp->find("message"))
			                               ? chp->find("message")->find("tool_calls")
			                               : nullptr;
			CHECK(r.find("200 OK") != std::string::npos && tcs && tcs->is_array() &&
			              !tcs->as_array().empty() && tool_call_ok(tcs->as_array()[0]),
			      "multi-turn tool conversation: " + http_body(r));
		}
		/* 5. tool_choice "none": plain completion, no tool parsing. */
		{
			JsonValue j = parse_resp_json(post_chat(port, req(R"("none")", "")));
			const JsonValue *chp = first_choice(j);
			CHECK(chp && chp->find("message") && chp->find("finish_reason"),
			      "tool_choice none response shape");
			CHECK(!chp->find("message")->find("tool_calls") &&
			              chp->find("finish_reason")->as_string() != "tool_calls",
			      "tool_choice none yields no tool calls");
		}
		/* 5b. tool_choice "auto" + response_format: either schema-valid tool calls or schema-valid JSON content. */
		{
			const std::string extra =
				R"(,"max_tokens":256,"response_format":{"type":"json_schema","json_schema":{"name":"pick","schema":)" +
				std::string(kTestSchema) + "}}";
			std::string r = post_chat(port, req(R"("auto")", extra));
			JsonValue j = parse_resp_json(r);
			const JsonValue *chp = first_choice(j);
			CHECK(r.find("200 OK") != std::string::npos && chp &&
			              chp->find("message") && chp->find("finish_reason"),
			      "auto + response_format: " + http_body(r));
			const JsonValue *tcs = chp->find("message")->find("tool_calls");
			const std::string fr = chp->find("finish_reason")->as_string();
			bool ok = false;
			if (fr == "tool_calls" && tcs && tcs->is_array() &&
			    !tcs->as_array().empty()) {
				ok = true;
				for (const JsonValue &tc : tcs->as_array())
					ok = ok && tool_call_ok(tc);
			} else {
				ok = fr == "stop" && schema_output_ok(first_content(j));
			}
			CHECK(ok,
			      "auto + response_format yields valid tool calls or schema JSON: " +
			              http_body(r));
		}
		/* 5c. Thinking left at the default: a forced call still comes out, with null content. */
		{
			const std::string body =
				std::string(
					R"({"model":"q3-tools","messages":[{"role":"user","content":"Weather in Paris?"}],)") +
				R"("temperature":0,"max_tokens":512,"parallel_tool_calls":false,"tool_choice":"required","tools":)" +
				kTestTools + "}";
			std::string r = post_chat(port, body);
			JsonValue j = parse_resp_json(r);
			const JsonValue *chp = first_choice(j);
			const JsonValue *msg = chp ? chp->find("message") : nullptr;
			const JsonValue *tcs = msg ? msg->find("tool_calls") : nullptr;
			CHECK(chp && msg &&
			              chp->find("finish_reason")->as_string() == "tool_calls" &&
			              tcs && tcs->as_array().size() == 1u &&
			              tool_call_ok(tcs->as_array()[0]) && msg->find("content") &&
			              msg->find("content")->is_null(),
			      "default-thinking forced tool call: " + http_body(r));
			SseSummary s = summarize_sse(post_chat(
				port, body.substr(0, body.size() - 1u) + R"(,"stream":true})"));
			CHECK(s.done && s.finish == "tool_calls" && s.tool_calls.size() == 1u &&
			              tool_call_ok(s.tool_calls[0]) && s.content.empty(),
			      "default-thinking streamed forced call carries no whitespace "
			      "content: '" +
			              s.content + "'");
		}
		/* 6. Validation errors. */
		{
			auto expect400 = [&](const std::string &body, const char *needle) -> bool {
				std::string r = post_chat(port, body);
				return r.find("400 Bad Request") != std::string::npos &&
				       http_body(r).find(needle) != std::string::npos;
			};
			const std::string base =
				R"({"model":"q3-tools","messages":[{"role":"user","content":"x"}])";
			CHECK(expect400(base + R"(,"tools":{}})", "'tools' must be an array"),
			      "tools must be an array");
			CHECK(expect400(
				      base + R"(,"tools":)" + kTestTools +
					      R"(,"tool_choice":{"type":"function","function":{"name":"nope"}}})",
				      "unknown function"),
			      "unknown named function");
			CHECK(expect400(base + R"(,"tool_choice":"required"})", "required"),
			      "required without tools");
			CHECK(expect400(
				      R"({"model":"q3-tools","messages":[{"role":"assistant","tool_calls":[{"function":{}}]}]})",
				      "name"),
			      "malformed message tool_calls");
			CHECK(expect400(
				      base + R"(,"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":)"
					     R"({"type":"object","properties":{"a":{"type":"array","uniqueItems":true}}}}}]})",
				      "uniqueItems"),
			      "unsupported tool parameter schema");
			CHECK(expect400(
				      base + R"(,"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":)"
					     R"({"type":"object","properties":{"s":{"type":"string","pattern":"(a)\\1"}}}}}]})",
				      "backreference"),
			      "unsupported tool parameter regex backreference");
			CHECK(expect400(base + R"(,"tools":)" + kTestTools +
			                        R"(,"parallel_tool_calls":"false"})",
			                "parallel_tool_calls"),
			      "non-boolean parallel_tool_calls");
		}
		/* 6b. Hermes tool call with expanded parameter schema (pattern, fractional bounds, multipleOf, patternProperties, dependentRequired, if/then/else). */
		{
			const std::string exp_tools =
				R"([{"type":"function","function":{"name":"submit","parameters":{
				"type":"object",
				"properties":{
					"code":{"type":"string","pattern":"^[a-z]{2}[0-9]{2}$"},
					"ratio":{"type":"number","exclusiveMinimum":0.25,"maximum":1.25,"multipleOf":0.25},
					"kind":{"enum":["a","b"]},
					"extra":{"type":"integer","minimum":1,"maximum":5},
					"dep":{"type":"integer","minimum":1,"maximum":5}
				},
				"required":["code","ratio","kind"],
				"patternProperties":{"^k_[a-z]$":{"type":"integer","minimum":0,"maximum":3}},
				"dependentRequired":{"extra":["dep"]},
				"maxProperties":6,
				"if":{"properties":{"kind":{"const":"a"}},"required":["kind"]},
				"then":{"required":["extra"]},
				"else":{"properties":{"extra":{"type":"integer","minimum":1,"maximum":2}}}
			}}}])";
			const std::string body =
				R"({"model":"q3-tools","messages":[{"role":"user","content":"Submit."}],"max_tokens":512,"temperature":0,)" +
				no_think +
				R"(,"parallel_tool_calls":false,"tool_choice":"required","tools":)" +
				exp_tools + "}";
			const std::string r = post_chat(port, body);
			CHECK(r.find("200 OK") != std::string::npos,
			      "hermes expanded tool call succeeds: " + http_body(r));
			JsonValue j = parse_resp_json(r);
			const JsonValue *chp = first_choice(j);
			const JsonValue *tcs = (chp && chp->find("message"))
			                               ? chp->find("message")->find("tool_calls")
			                               : nullptr;
			CHECK(chp && chp->find("finish_reason") &&
			              chp->find("finish_reason")->as_string() == "tool_calls" &&
			              tcs && tcs->as_array().size() == 1u,
			      "hermes expanded tool call finishes cleanly: " + http_body(r));
			JsonValue args;
			const std::string astr = tcs ? tcs->as_array()[0]
			                                         .find("function")
			                                         ->find("arguments")
			                                         ->as_string()
			                             : "";
			CHECK(json_parse(astr, args) == 0 && args.is_object(),
			      "hermes expanded tool args parse: " + astr);
			const JsonValue *code = args.find("code"), *ratio = args.find("ratio"),
					*kind = args.find("kind"), *extra = args.find("extra"),
					*dep = args.find("dep");
			const bool code_ok =
				code && code->is_string() && code->as_string().size() == 4u &&
				code->as_string()[0] >= 'a' && code->as_string()[0] <= 'z' &&
				code->as_string()[2] >= '0' && code->as_string()[2] <= '9';
			const double rv = ratio && ratio->is_number() ? ratio->as_double() : -1.0;
			const bool ratio_ok = ratio && ratio->is_number() && rv > 0.25 &&
			                      rv <= 1.25 &&
			                      std::fabs(rv * 4.0 - std::round(rv * 4.0)) < 1e-9;
			const bool cond_ok =
				kind && kind->is_string() &&
				(kind->as_string() == "a" ? (extra != nullptr) : true) &&
				(!extra || dep != nullptr);
			CHECK(code_ok && ratio_ok && cond_ok,
			      "hermes expanded tool args satisfy schema: " + astr);
		}
		CHECK(metric_u64(port, "cinder_serve_tool_calls_total") >= 3u, "tool call counter");
		srv.stop();
	}
	/* 7. Qwen XML family (qwen35): required call parsed into typed JSON arguments. */
	{
		CinderServer srv;
		std::string err;
		CHECK(srv.start(constrained_server_opts(q35_dir, "q35-tools"), &err) == 0,
		      err.c_str());
		CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t port = srv.bound_port();
		for (bool stream : {false, true}) {
			std::string body =
				std::string(
					R"({"model":"q35-tools","messages":[{"role":"user","content":"Time?"}],)") +
				no_think +
				R"(,"temperature":0,"max_tokens":96,"parallel_tool_calls":false,"tool_choice":"required","tools":)" +
				kTestTools + (stream ? R"(,"stream":true})" : "}");
			std::string r = post_chat(port, body);
			if (stream) {
				SseSummary s = summarize_sse(r);
				CHECK(s.done && s.finish == "tool_calls" &&
				              s.tool_calls.size() == 1u &&
				              tool_call_ok(s.tool_calls[0]),
				      "qwen xml streamed tool call");
			} else {
				JsonValue j = parse_resp_json(r);
				const JsonValue *chp = first_choice(j);
				const JsonValue *tcs =
					(chp && chp->find("message"))
						? chp->find("message")->find("tool_calls")
						: nullptr;
				CHECK(chp && chp->find("finish_reason") &&
				              chp->find("finish_reason")->as_string() ==
				                      "tool_calls" &&
				              tcs && tcs->as_array().size() == 1u &&
				              tool_call_ok(tcs->as_array()[0]),
				      "qwen xml tool call: " + http_body(r));
			}
		}
		/* Thinking at the default, sampled: some calls follow a reasoning block; every finished call has no content. */
		size_t calls_done = 0u, after_reasoning = 0u;
		for (int seed = 1; seed <= 12; seed++) {
			const std::string sb =
				std::string(
					R"({"model":"q35-tools","messages":[{"role":"user","content":"Weather in Paris?"}],)") +
				R"("temperature":1.0,"seed":)" + std::to_string(seed) +
				R"(,"max_tokens":256,"parallel_tool_calls":false,"tool_choice":"required","tools":)" +
				kTestTools;
			JsonValue sj = parse_resp_json(post_chat(port, sb + "}"));
			const JsonValue *sc = first_choice(sj);
			const JsonValue *sm = sc ? sc->find("message") : nullptr;
			CHECK(sc && sm && sc->find("finish_reason"),
			      "sampled forced call response shape");
			const std::string fr = sc->find("finish_reason")->as_string();
			if (fr == "tool_calls") {
				const JsonValue *stc = sm->find("tool_calls");
				CHECK(stc && stc->as_array().size() == 1u &&
				              tool_call_ok(stc->as_array()[0]) &&
				              sm->find("content") && sm->find("content")->is_null(),
				      "sampled forced call (seed " + std::to_string(seed) +
				              "): " + json_stringify(sj));
				calls_done++;
				const JsonValue *rc = sm->find("reasoning_content");
				after_reasoning +=
					(rc && rc->is_string() && !rc->as_string().empty()) ? 1u
											    : 0u;
			} else {
				CHECK(fr == "length",
				      "a forced call only ends without a call at max_tokens: " +
				              fr);
			}
			SseSummary ss = summarize_sse(post_chat(port, sb + R"(,"stream":true})"));
			CHECK(ss.done &&
			              (ss.finish == "length" ||
			               (ss.finish == "tool_calls" && ss.tool_calls.size() == 1u &&
			                tool_call_ok(ss.tool_calls[0]) && ss.content.empty())),
			      "sampled streamed forced call (seed " + std::to_string(seed) +
			              "): finish=" + ss.finish + " content='" + ss.content + "'");
		}
		CHECK(calls_done >= 2u && after_reasoning >= 1u,
		      "sampled forced calls must include calls after a reasoning block: calls=" +
		              std::to_string(calls_done) +
		              " after_reasoning=" + std::to_string(after_reasoning));
		/* auto + json_object: a JSON answer is never split into tool calls, even when its strings quote tool-call markup. */
		for (int seed = 1; seed <= 12; seed++) {
			const std::string ab =
				std::string(
					R"({"model":"q35-tools","messages":[{"role":"user","content":"Weather in Paris?"}],)") +
				R"("temperature":1.0,"seed":)" + std::to_string(seed) +
				R"(,"max_tokens":256,"tool_choice":"auto","response_format":{"type":"json_object"},"tools":)" +
				kTestTools + "}";
			JsonValue aj = parse_resp_json(post_chat(port, ab));
			const JsonValue *ac = first_choice(aj);
			const JsonValue *am = ac ? ac->find("message") : nullptr;
			CHECK(ac && am && ac->find("finish_reason"),
			      "auto + json_object response shape");
			const std::string afr = ac->find("finish_reason")->as_string();
			const JsonValue *atc = am->find("tool_calls");
			bool ok = afr == "length";
			if (afr == "tool_calls") {
				ok = atc && atc->is_array() && !atc->as_array().empty() &&
				     am->find("content") && am->find("content")->is_null();
				for (size_t k = 0; ok && k < atc->as_array().size(); k++)
					ok = tool_call_ok(atc->as_array()[k]);
			} else if (afr == "stop") {
				JsonValue parsed;
				ok = !atc && json_parse(first_content(aj), parsed) == 0 &&
				     parsed.is_object();
			}
			CHECK(ok, "auto + json_object (seed " + std::to_string(seed) +
			                  "): " + json_stringify(aj));
		}
		/* 7b. Qwen XML tool call with raw pattern + nested schema expansion, plus 400 for backreference. */
		{
			const std::string qxml_tools =
				R"([{"type":"function","function":{"name":"submit","parameters":{
				"type":"object",
				"properties":{
					"code":{"type":"string","pattern":"^[a-z]{2}-[0-9]{2}$"},
					"meta":{"type":"object","properties":{"n":{"type":"number","minimum":0.5,"maximum":1.5,"multipleOf":0.5}},"required":["n"]}
				},
				"required":["code","meta"]
			}}}])";
			const std::string body =
				R"({"model":"q35-tools","messages":[{"role":"user","content":"Submit."}],"max_tokens":512,"temperature":0,)" +
				no_think +
				R"(,"parallel_tool_calls":false,"tool_choice":"required","tools":)" +
				qxml_tools + "}";
			const std::string r = post_chat(port, body);
			CHECK(r.find("200 OK") != std::string::npos,
			      "qwen xml pattern tool call succeeds: " + http_body(r));
			JsonValue j = parse_resp_json(r);
			const JsonValue *chp = first_choice(j);
			const JsonValue *tcs = (chp && chp->find("message"))
			                               ? chp->find("message")->find("tool_calls")
			                               : nullptr;
			CHECK(chp && chp->find("finish_reason") &&
			              chp->find("finish_reason")->as_string() == "tool_calls" &&
			              tcs && tcs->as_array().size() == 1u,
			      "qwen xml pattern tool call finishes cleanly: " + http_body(r));
			JsonValue args;
			const std::string astr = tcs ? tcs->as_array()[0]
			                                         .find("function")
			                                         ->find("arguments")
			                                         ->as_string()
			                             : "";
			CHECK(json_parse(astr, args) == 0 && args.is_object(),
			      "qwen xml pattern args parse: " + astr);
			const JsonValue *code = args.find("code"), *meta = args.find("meta");
			const JsonValue *mn =
				(meta && meta->is_object()) ? meta->find("n") : nullptr;
			const bool code_ok = code && code->is_string() &&
			                     code->as_string().size() == 5u &&
			                     code->as_string()[2] == '-';
			const bool meta_ok = mn && mn->is_number() && mn->as_double() >= 0.5 &&
			                     mn->as_double() <= 1.5;
			CHECK(code_ok && meta_ok,
			      "qwen xml pattern + nested multipleOf args satisfy schema: " + astr);

			const std::string bad_body =
				R"({"model":"q35-tools","messages":[{"role":"user","content":"x"}],"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string","pattern":"(a)\\1"}}}}}]})";
			const std::string br = post_chat(port, bad_body);
			CHECK(br.find("400 Bad Request") != std::string::npos &&
			              http_body(br).find("backreference") != std::string::npos,
			      "qwen xml tool call rejects regex backreference with 400: " +
			              http_body(br));

			const std::string unsup_body =
				R"({"model":"q35-tools","messages":[{"role":"user","content":"x"}],"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"string"}},"dependentRequired":{"a":["b"]}}}}]})";
			const std::string ur = post_chat(port, unsup_body);
			CHECK(ur.find("400 Bad Request") != std::string::npos &&
			              http_body(ur).find("dependentRequired") != std::string::npos,
			      "qwen xml tool call rejects unsupported root keyword with 400: " +
			              http_body(ur));
		}
		srv.stop();
	}
	std::printf("[PASS] serve_tool_calls (hermes + qwen-xml, required/named/parallel, SSE, "
	            "multi-turn, none, 400s)\n");
}

/* The tokens of the Inkling 2 chat template; the end of sampling token is the EOS. */

} /* namespace cinder::serve_test */
