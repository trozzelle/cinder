#include "server/serve/serve_adapter_helpers.h"
#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_serve_responses_scripted(const fs::path &tmp_root)
{
	const std::string head =
		R"({"model":"gpt-test","max_output_tokens":16,"temperature":0,"input":"hello")";
	/* 1. reasoning, then text */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_think_r", "scripted-think-r",
		                            {"<think>", "t", "</think>", "h", "i"}),
		      "think/text scripted server");
		const std::string chat = post_chat(
			s.port,
			R"({"model":"m","messages":[{"role":"system","content":"Be brief."},)"
			R"({"role":"user","content":"hello"}],"max_tokens":16,"temperature":0})");
		const JsonValue cj = parse_resp_json(chat);
		const JsonValue *cu = cj.find("usage");
		CHECK(cu, "chat reference: " + http_body(chat));

		const std::string r = post_path(s.port, "/v1/responses",
		                                head + R"(,"instructions":"Be brief."})");
		CHECK(r.find("200 OK") != std::string::npos &&
		              r.find("application/json") != std::string::npos,
		      http_body(r));
		const JsonValue j = parse_resp_json(r);
		const JsonValue *o = j.is_object() ? j.find("output") : nullptr;
		CHECK(json_str_is(j.find("object"), "response") &&
		              json_str_is(j.find("status"), "completed") &&
		              json_str_is(j.find("model"), "scripted-think-r") && j.find("id") &&
		              j.find("id")->as_string().rfind("resp_", 0u) == 0u &&
		              json_int_or(j.find("created_at")) > 0 && j.find("error") &&
		              j.find("error")->is_null() && j.find("incomplete_details") &&
		              j.find("incomplete_details")->is_null(),
		      "response envelope: " + http_body(r));
		CHECK(o && o->as_array().size() == 2u &&
		              output_without_ids(*o) ==
		                      R"([{"content":[{"text":"t","type":"reasoning_text"}],"id":"ID","status":"completed","summary":[],"type":"reasoning"},)"
		                      R"({"content":[{"annotations":[],"logprobs":[],"text":"hi","type":"output_text"}],"id":"ID","role":"assistant","status":"completed","type":"message"}])",
		      "reasoning item, then message item: " + http_body(r));
		const JsonValue *u = j.find("usage");
		const JsonValue *ind = u ? u->find("input_tokens_details") : nullptr,
				*outd = u ? u->find("output_tokens_details") : nullptr;
		CHECK(u && cu && ind && outd &&
		              json_int_or(u->find("input_tokens")) ==
		                      json_int_or(cu->find("prompt_tokens")) &&
		              json_int_or(u->find("output_tokens")) ==
		                      json_int_or(cu->find("completion_tokens")) &&
		              json_int_or(u->find("total_tokens")) ==
		                      json_int_or(u->find("input_tokens")) +
		                              json_int_or(u->find("output_tokens")) &&
		              json_int_or(outd->find("reasoning_tokens")) == 1 &&
		              json_int_or(ind->find("cached_tokens")) >= 0,
		      "usage matches the OpenAI path token for token: " + http_body(r));

		/* reasoning.effort "none" turns thinking off and forbids the model from opening a <think> block: the
		 * scripted model's <think> is masked, so there is no reasoning item and no <think> text. */
		const JsonValue off = parse_resp_json(post_path(
			s.port, "/v1/responses", head + R"(,"reasoning":{"effort":"none"}})"));
		const JsonValue *oo = off.is_object() ? off.find("output") : nullptr;
		CHECK(oo && oo->as_array().size() == 1u &&
		              output_without_ids(*oo).find("<think>") == std::string::npos &&
		              output_without_ids(*oo).find("reasoning_text") == std::string::npos &&
		              json_int_or(off.find("usage")
		                                  ->find("output_tokens_details")
		                                  ->find("reasoning_tokens")) == 0,
		      "effort none: " + json_stringify(off));
		/* The same conversation through chat with thinking off: identical prompt. */
		const JsonValue cn = parse_resp_json(post_chat(
			s.port,
			R"({"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"temperature":0,)"
			R"("chat_template_kwargs":{"enable_thinking":false}})"));
		CHECK(json_int_or(off.find("usage")->find("input_tokens")) ==
		              json_int_or(cn.find("usage")->find("prompt_tokens")),
		      "effort none renders the thinking-off prompt");

		check_responses_stream_matches(s.port, head + R"(,"instructions":"Be brief."})",
		                               "reasoning/text");
		const ResponsesStream st = read_responses_stream(
			post_path(s.port, "/v1/responses", head + R"(,"stream":true})"));
		const std::vector<std::string> want = {"response.created",
		                                       "response.in_progress",
		                                       "response.output_item.added",
		                                       "response.content_part.added",
		                                       "response.reasoning_text.delta",
		                                       "response.reasoning_text.done",
		                                       "response.content_part.done",
		                                       "response.output_item.done",
		                                       "response.output_item.added",
		                                       "response.content_part.added",
		                                       "response.output_text.delta",
		                                       "response.output_text.delta",
		                                       "response.output_text.done",
		                                       "response.content_part.done",
		                                       "response.output_item.done",
		                                       "response.completed"};
		CHECK(st.error.empty() && st.events == want,
		      "streamed event sequence: " + st.error);

		/* max_output_tokens cuts the response short: incomplete. */
		const std::string cut =
			R"({"model":"m","max_output_tokens":3,"temperature":0,"input":"hello"})";
		const JsonValue cj3 = parse_resp_json(post_path(s.port, "/v1/responses", cut));
		const JsonValue *det = cj3.is_object() ? cj3.find("incomplete_details") : nullptr;
		CHECK(json_str_is(cj3.find("status"), "incomplete") && det &&
		              json_str_is(det->find("reason"), "max_output_tokens") &&
		              json_int_or(cj3.find("usage")->find("output_tokens")) == 3,
		      "max_output_tokens: " + json_stringify(cj3));
		check_responses_stream_matches(s.port, cut, "max_output_tokens");
		const ResponsesStream sc = read_responses_stream(
			post_path(s.port, "/v1/responses",
		                  cut.substr(0u, cut.size() - 1u) + R"(,"stream":true})"));
		CHECK(sc.error.empty() && sc.terminal == "response.incomplete",
		      "a cut-off stream ends with response.incomplete: " + sc.error);

		/* A repeated long prompt is served from the prefix cache: cached_tokens. */
		const std::string cached =
			R"({"model":"m","max_output_tokens":16,"temperature":0,"input":"hello","instructions":")" +
			std::string(160u, 'x') + R"("})";
		const JsonValue first = parse_resp_json(post_path(s.port, "/v1/responses", cached));
		const JsonValue second =
			parse_resp_json(post_path(s.port, "/v1/responses", cached));
		const JsonValue *u1 = first.find("usage"), *u2 = second.find("usage");
		CHECK(u1 && u2 &&
		              json_int_or(u1->find("input_tokens")) ==
		                      json_int_or(u2->find("input_tokens")) &&
		              json_int_or(u2->find("input_tokens_details")->find("cached_tokens")) >
		                      0 &&
		              json_int_or(
				      u2->find("input_tokens_details")->find("cached_tokens")) <=
		                      json_int_or(u2->find("input_tokens")),
		      "cached_tokens on a repeated prompt: " + json_stringify(*u1) + " then " +
		              json_stringify(*u2));
	}
	std::printf("[PASS] serve_responses_scripted (reasoning, text, effort none, incomplete, "
	            "usage, stream == non-stream)\n");
}

void test_serve_responses_scripted_tools(const fs::path &tmp_root)
{
	const std::string head =
		std::string(
			R"({"model":"gpt-test","max_output_tokens":64,"temperature":0,"input":"Weather in Paris?","tools":)") +
		kResponsesTools;
	/* 1. text, then a call that arrives whole in one token */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_tool_r", "scripted-tool-r",
		                            {"o", "k", kCallParis}, {kCallParis}),
		      "tool scripted server");
		const uint64_t before = metric_u64(s.port, "cinder_serve_tool_calls_total");
		const std::string r = post_path(s.port, "/v1/responses", head + "}");
		const JsonValue j = parse_resp_json(r);
		const JsonValue *o = j.is_object() ? j.find("output") : nullptr;
		CHECK(r.find("200 OK") != std::string::npos && o && o->as_array().size() == 2u &&
		              json_stringify(*o->as_array()[0].find("content")) ==
		                      R"([{"annotations":[],"logprobs":[],"text":"ok","type":"output_text"}])" &&
		              function_call_item_ok(o->as_array()[1], "get_weather") &&
		              o->as_array()[1].find("arguments")->as_string() ==
		                      R"({"city":"Paris"})" &&
		              json_str_is(j.find("status"), "completed"),
		      "message, then function_call: " + http_body(r));
		check_responses_stream_matches(s.port, head + "}", "text + function call");
		const ResponsesStream st = read_responses_stream(
			post_path(s.port, "/v1/responses", head + R"(,"stream":true})"));
		const std::vector<std::string> want = {"response.created",
		                                       "response.in_progress",
		                                       "response.output_item.added",
		                                       "response.content_part.added",
		                                       "response.output_text.delta",
		                                       "response.output_text.delta",
		                                       "response.output_text.done",
		                                       "response.content_part.done",
		                                       "response.output_item.done",
		                                       "response.output_item.added",
		                                       "response.function_call_arguments.delta",
		                                       "response.function_call_arguments.done",
		                                       "response.output_item.done",
		                                       "response.completed"};
		CHECK(st.error.empty() && st.events == want,
		      "streamed event sequence: " + st.error);
		CHECK(metric_u64(s.port, "cinder_serve_tool_calls_total") == before + 4u,
		      "tool call counter (4 responses, 1 call each)");

		/* tool_choice none / no tools: the call text is plain output. */
		const std::string none_body =
			std::string(
				R"({"model":"m","max_output_tokens":64,"temperature":0,"tool_choice":"none","input":"x","tools":)") +
			kResponsesTools + "}";
		const JsonValue nj = parse_resp_json(post_path(s.port, "/v1/responses", none_body));
		const JsonValue *no = nj.is_object() ? nj.find("output") : nullptr;
		CHECK(no && no->as_array().size() == 1u &&
		              json_str_is(no->as_array()[0].find("type"), "message") &&
		              no->as_array()[0]
		                              .find("content")
		                              ->as_array()[0]
		                              .find("text")
		                              ->as_string() == std::string("ok") + kCallParis,
		      "tool_choice none: " + json_stringify(nj));
		const JsonValue nt = parse_resp_json(post_path(
			s.port, "/v1/responses",
			R"({"model":"m","max_output_tokens":64,"temperature":0,"input":"x"})"));
		CHECK(nt.is_object() && nt.find("output")->as_array().size() == 1u &&
		              json_str_is(nt.find("output")->as_array()[0].find("type"), "message"),
		      "no tools: the call text stays text");
	}
	/* 2. reasoning, text and a call split over several tokens */
	{
		ScriptedServer s;
		const std::vector<std::string> extras = {
			"\n{\"name\": \"", "\", \"arguments\": {\"city\": \"", "\"}}\n"};
		CHECK(start_scripted_server(s, tmp_root / "script_split_r", "scripted-split-r",
		                            {"<think>", "t", "</think>", "o", "k", "<tool_call>",
		                             extras[0], "get_weather", extras[1], "Paris",
		                             extras[2], "</tool_call>"},
		                            extras),
		      "split-call scripted server");
		const std::string body = head + "}";
		const JsonValue j = parse_resp_json(post_path(s.port, "/v1/responses", body));
		const JsonValue *o = j.is_object() ? j.find("output") : nullptr;
		CHECK(o && o->as_array().size() == 3u &&
		              json_str_is(o->as_array()[0].find("type"), "reasoning") &&
		              json_str_is(o->as_array()[1].find("type"), "message") &&
		              function_call_item_ok(o->as_array()[2], "get_weather") &&
		              o->as_array()[2].find("arguments")->as_string() ==
		                      R"({"city":"Paris"})",
		      "reasoning, message, function_call in order: " + json_stringify(j));
		check_responses_stream_matches(s.port, body,
		                               "reasoning + text + split function call");
	}
	/* 3. two calls in one turn; parallel_tool_calls false keeps the first */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_two_r", "scripted-two-r",
		                            {kCallParis, kCallTime}, {kCallParis, kCallTime}),
		      "two-call scripted server");
		const JsonValue both =
			parse_resp_json(post_path(s.port, "/v1/responses", head + "}"));
		const JsonValue *o = both.is_object() ? both.find("output") : nullptr;
		CHECK(o && o->as_array().size() == 2u &&
		              function_call_item_ok(o->as_array()[0], "get_weather") &&
		              function_call_item_ok(o->as_array()[1], "get_time") &&
		              o->as_array()[0].find("call_id")->as_string() !=
		                      o->as_array()[1].find("call_id")->as_string(),
		      "two function_call items with distinct call ids: " + json_stringify(both));
		const std::string one_body = head + R"(,"parallel_tool_calls":false})";
		const JsonValue one = parse_resp_json(post_path(s.port, "/v1/responses", one_body));
		CHECK(one.is_object() && one.find("output")->as_array().size() == 1u &&
		              function_call_item_ok(one.find("output")->as_array()[0],
		                                    "get_weather"),
		      "parallel_tool_calls false keeps one call: " + json_stringify(one));
		check_responses_stream_matches(s.port, one_body, "parallel_tool_calls false");
	}
	std::printf("[PASS] serve_responses_scripted_tools (message + function_call, split calls, "
	            "parallel, tool_choice none)\n");
}

void test_serve_responses_grammar(const fs::path &q3_dir, const fs::path &q35_dir)
{
	const std::string tools = std::string(R"("tools":)") + kResponsesTools;
	auto request = [&](const std::string &choice, const std::string &input,
	                   const std::string &extra = "") {
		return std::string(
			       R"({"model":"gpt-test","max_output_tokens":160,"temperature":0,"reasoning":{"effort":"none"},)") +
		       tools + R"(,"tool_choice":)" + choice + R"(,"input":)" + input + extra + "}";
	};
	const std::string weather_q = R"("Weather in Paris?")";
	{
		CinderServer srv;
		std::string err;
		CHECK(srv.start(constrained_server_opts(q3_dir, "q3-responses"), &err) == 0 &&
		              srv.wait_ready(15000u, &err) == 0,
		      err);
		const uint16_t port = srv.bound_port();

		/* tool_choice required / a named function force a schema-valid call (Hermes format), streamed or not. */
		const std::string required =
			request(R"("required")", weather_q, R"(,"parallel_tool_calls":false)");
		const JsonValue j = parse_resp_json(post_path(port, "/v1/responses", required));
		const JsonValue *o = j.is_object() ? j.find("output") : nullptr;
		CHECK(o && o->as_array().size() == 1u && function_call_item_ok(o->as_array()[0]) &&
		              json_str_is(j.find("status"), "completed"),
		      "tool_choice required: " + json_stringify(j));
		check_responses_stream_matches(port, required, "tool_choice required");
		const std::string named = request(R"({"type":"function","name":"get_time"})",
		                                  weather_q, R"(,"parallel_tool_calls":false)");
		const JsonValue nj = parse_resp_json(post_path(port, "/v1/responses", named));
		CHECK(nj.is_object() && nj.find("output")->as_array().size() == 1u &&
		              function_call_item_ok(nj.find("output")->as_array()[0], "get_time"),
		      "tool_choice function: " + json_stringify(nj));
		check_responses_stream_matches(port, named, "tool_choice function");
		/* Parallel calls allowed: every completed call is valid. */
		const JsonValue pj = parse_resp_json(
			post_path(port, "/v1/responses", request(R"("required")", weather_q)));
		const JsonValue *pc = pj.is_object() ? pj.find("output") : nullptr;
		bool all_ok = pc && !pc->as_array().empty();
		for (size_t i = 0u; pc && i < pc->as_array().size(); i++)
			all_ok = all_ok && function_call_item_ok(pc->as_array()[i]);
		CHECK(all_ok, "parallel forced calls: " + json_stringify(pj));

		/* A multi-turn conversation of items renders exactly like its OpenAI chat equivalent: same prompt tokens. */
		const std::string history =
			R"([{"role":"user","content":"Weather in Rome?"},)"
			R"({"type":"message","role":"assistant","content":[{"type":"output_text","text":"Checking."}]},)"
			R"({"type":"function_call","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Rome\"}"},)"
			R"({"type":"function_call_output","call_id":"call_1","output":"{\"temp\":21}"}])";
		const std::string mt =
			request(R"("required")", history,
		                R"(,"instructions":"Be brief.","parallel_tool_calls":false)");
		const std::string mr = post_path(port, "/v1/responses", mt);
		const JsonValue mj = parse_resp_json(mr);
		CHECK(mr.find("200 OK") != std::string::npos &&
		              mj.find("output")->as_array().size() == 1u &&
		              function_call_item_ok(mj.find("output")->as_array()[0]),
		      "multi-turn function_call_output conversation: " + http_body(mr));
		const std::string chat_body =
			std::string(
				R"({"model":"m","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Weather in Rome?"},)"
				R"({"role":"assistant","content":"Checking.","tool_calls":[{"id":"call_1","type":"function","function":)"
				R"({"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"{\"temp\":21}"}],)"
				R"("temperature":0,"max_tokens":160,"parallel_tool_calls":false,"tool_choice":"required","tools":)") +
			kTestTools + R"(,"chat_template_kwargs":{"enable_thinking":false}})";
		const JsonValue cj = parse_resp_json(post_chat(port, chat_body));
		CHECK(mj.find("usage") && cj.find("usage") &&
		              json_int_or(mj.find("usage")->find("input_tokens")) ==
		                      json_int_or(cj.find("usage")->find("prompt_tokens")),
		      "item conversation prompt == OpenAI chat prompt: " + json_stringify(mj) +
		              " vs " + json_stringify(cj));
		/* The input a client echoes back from an earlier response (reasoning item included) is accepted. */
		const std::string echoed =
			R"([{"role":"user","content":"Weather in Rome?"},)"
			R"({"id":"rs_1","type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"Use the tool."}],"status":"completed"},)"
			R"({"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Rome\"}"},)"
			R"({"type":"function_call_output","call_id":"call_1","output":"21 C"}])";
		const JsonValue ej = parse_resp_json(post_path(
			port, "/v1/responses",
			request(R"("required")", echoed, R"(,"parallel_tool_calls":false)")));
		CHECK(ej.is_object() && ej.find("output") &&
		              function_call_item_ok(ej.find("output")->as_array()[0]),
		      "echoed response items as input: " + json_stringify(ej));

		/* text.format json_schema / json_object: grammar-constrained output text. */
		const std::string no_think = R"("reasoning":{"effort":"none"})";
		auto schema_req = [&](const std::string &extra) {
			return std::string(
				       R"({"model":"gpt-test","max_output_tokens":512,"temperature":0,)") +
			       no_think +
			       R"(,"input":"Pick a color.","text":{"format":{"type":"json_schema","name":"pick","strict":true,"schema":)" +
			       kTestSchema + "}}" + extra + "}";
		};
		const std::string sr = post_path(port, "/v1/responses", schema_req(""));
		const JsonValue sj = parse_resp_json(sr);
		const JsonValue *so = sj.is_object() ? sj.find("output") : nullptr;
		CHECK(sr.find("200 OK") != std::string::npos && so && so->as_array().size() == 1u &&
		              json_str_is(sj.find("status"), "completed") &&
		              json_str_is(so->as_array()[0].find("type"), "message") &&
		              schema_output_ok(so->as_array()[0]
		                                       .find("content")
		                                       ->as_array()[0]
		                                       .find("text")
		                                       ->as_string()),
		      "json_schema output satisfies the schema: " + http_body(sr));
		check_responses_stream_matches(port, schema_req(""), "json_schema");
		const std::string objr = post_path(
			port, "/v1/responses",
			R"({"model":"m","max_output_tokens":24,"temperature":0,)" + no_think +
				R"(,"input":"x","text":{"format":{"type":"json_object"}}})");
		const JsonValue oj = parse_resp_json(objr);
		const JsonValue *oo = oj.is_object() ? oj.find("output") : nullptr;
		const std::string otext =
			(oo && !oo->as_array().empty() && oo->as_array()[0].find("content"))
				? oo->as_array()[0]
					  .find("content")
					  ->as_array()[0]
					  .find("text")
					  ->as_string()
				: std::string();
		const size_t first = otext.find_first_not_of(" \t\r\n");
		CHECK(first != std::string::npos && otext[first] == '{',
		      "json_object output starts an object: " + http_body(objr));

		/* HTTP errors keep the OpenAI envelope. */
		struct Err {
			const char *name;
			std::string body;
			const char *needle;
		};
		const std::vector<Err> errs = {
			{"malformed JSON", "{not json", ""},
			{"missing input", R"({"model":"m"})", "input"},
			{"hosted tool",
		         R"({"model":"m","input":"x","tools":[{"type":"web_search"}]})",
		         "web_search"},
			{"previous_response_id is a number",
		         R"({"model":"m","input":"x","previous_response_id":123})",
		         "previous_response_id"},
			{"image part",
		         R"({"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"http://x/y.png"}]}]})",
		         "input_image"},
			{"unknown function in tool_choice",
		         request(R"({"type":"function","name":"nope"})", weather_q), "nope"},
			{"unsupported parameter schema",
		         R"({"model":"m","input":"x","tool_choice":"required","tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"a":{"type":"array","uniqueItems":true}}}}]})",
		         "uniqueItems"},
			{"prompt beyond the context",
		         R"({"model":"m","input":")" + std::string(5000u, 'x') + R"("})",
		         "too long"},
			{"json_schema without a name",
		         R"({"model":"m","input":"x","text":{"format":{"type":"json_schema","schema":{"type":"object"}}}})",
		         "text.format.name"},
			{"json_schema with a bad name",
		         R"({"model":"m","input":"x","text":{"format":{"type":"json_schema","name":"my schema","schema":{"type":"object"}}}})",
		         "text.format.name"},
		};
		for (const Err &e : errs) {
			const std::string r = post_path(port, "/v1/responses", e.body);
			const JsonValue ej2 = parse_resp_json(r);
			const JsonValue *ee = ej2.is_object() ? ej2.find("error") : nullptr;
			const JsonValue *em = ee ? ee->find("message") : nullptr;
			CHECK(r.rfind("HTTP/1.1 400 ", 0u) == 0u && ee &&
			              json_str_is(ee->find("type"), "invalid_request_error") &&
			              em && em->is_string() &&
			              em->as_string().find(e.needle) != std::string::npos,
			      std::string(e.name) + ": " + r.substr(0u, 400u));
		}
		const std::string get =
			http_request(port, "GET /v1/responses HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(get.rfind("HTTP/1.1 405 ", 0u) == 0u, "GET /v1/responses is a 405");
		srv.stop();
	}
	/* Qwen XML family: a forced call is parsed into typed arguments. */
	{
		CinderServer srv;
		std::string err;
		CHECK(srv.start(constrained_server_opts(q35_dir, "q35-responses"), &err) == 0 &&
		              srv.wait_ready(15000u, &err) == 0,
		      err);
		const std::string required =
			request(R"("required")", R"("Time?")", R"(,"parallel_tool_calls":false)");
		const JsonValue j =
			parse_resp_json(post_path(srv.bound_port(), "/v1/responses", required));
		CHECK(j.is_object() && j.find("output")->as_array().size() == 1u &&
		              function_call_item_ok(j.find("output")->as_array()[0]),
		      "qwen xml tool_choice required: " + json_stringify(j));
		check_responses_stream_matches(srv.bound_port(), required,
		                               "qwen xml tool_choice required");
		srv.stop();
	}
	std::printf("[PASS] serve_responses_grammar (tool_choice required/function, parallel, "
	            "multi-turn == chat prompt, text.format, Qwen XML, 400s)\n");
}

} /* namespace cinder::serve_test */
