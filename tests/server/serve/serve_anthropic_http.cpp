#include "server/serve/serve_adapter_helpers.h"
#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_serve_anthropic_scripted(const fs::path &tmp_root)
{
	const std::string head =
		R"({"model":"claude-test","max_tokens":16,"temperature":0,"messages":[{"role":"user","content":"hello"}])";
	/* 1. thinking, then text */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_think", "scripted-think",
		                            {"<think>", "t", "</think>", "h", "i"}),
		      "think/text scripted server");
		const std::string think_on =
			R"(,"thinking":{"type":"enabled","budget_tokens":1024},"system":"Be brief.")";

		/* The same conversation through /v1/chat/completions: the scripted model must split as expected. */
		const std::string chat = post_chat(
			s.port,
			R"({"model":"m","messages":[{"role":"system","content":"Be brief."},)"
			R"({"role":"user","content":"hello"}],"max_tokens":16,"temperature":0,)"
			R"("chat_template_kwargs":{"enable_thinking":true}})");
		const JsonValue cj = parse_resp_json(chat);
		const JsonValue *cm =
			first_choice(cj) ? first_choice(cj)->find("message") : nullptr;
		CHECK(cm && json_str_is(cm->find("reasoning_content"), "t") &&
		              json_str_is(cm->find("content"), "hi"),
		      "scripted model emits <think>t</think>hi: " + http_body(chat));
		const JsonValue *cu = cj.find("usage");

		const std::string r = post_messages(s.port, head + think_on + "}");
		CHECK(r.find("200 OK") != std::string::npos &&
		              r.find("application/json") != std::string::npos,
		      http_body(r));
		const JsonValue j = parse_resp_json(r);
		CHECK(json_str_is(j.find("type"), "message") &&
		              json_str_is(j.find("role"), "assistant") &&
		              json_str_is(j.find("model"), "scripted-think") && j.find("id") &&
		              j.find("id")->as_string().rfind("msg_", 0u) == 0u,
		      "message envelope: " + http_body(r));
		CHECK(json_stringify(*j.find("content")) ==
		              R"([{"signature":"","thinking":"t","type":"thinking"},{"text":"hi","type":"text"}])",
		      "thinking block then text block: " + http_body(r));
		CHECK(json_str_is(j.find("stop_reason"), "end_turn") && j.find("stop_sequence") &&
		              j.find("stop_sequence")->is_null(),
		      "end_turn without a stop sequence");
		const JsonValue *u = j.find("usage");
		CHECK(u && cu &&
		              json_int_or(u->find("output_tokens")) ==
		                      json_int_or(cu->find("completion_tokens")) &&
		              json_int_or(u->find("input_tokens")) +
		                              json_int_or(u->find("cache_read_input_tokens")) +
		                              json_int_or(u->find("cache_creation_input_tokens")) ==
		                      json_int_or(cu->find("prompt_tokens")),
		      "usage matches the OpenAI path token for token: " + http_body(r));

		/* Thinking off (the Anthropic default): the model's <think> text is not split out. */
		for (const std::string &extra :
		     {std::string(), std::string(R"(,"thinking":{"type":"disabled"})")}) {
			const JsonValue off =
				parse_resp_json(post_messages(s.port, head + extra + "}"));
			CHECK(off.is_object() &&
			              json_stringify(*off.find("content")) ==
			                      R"([{"text":"<think>t</think>hi","type":"text"}])",
			      "no thinking blocks unless enabled: " + json_stringify(off));
		}
		/* Header-less and header-full clients are served alike. */
		CHECK(post_messages(s.port, head + "}", "").find("200 OK") != std::string::npos,
		      "no anthropic headers needed");

		check_anthropic_stream_matches(s.port, head + think_on + "}", "think/text");
		const AnthropicStream st = read_anthropic_stream(
			post_messages(s.port, head + think_on + R"(,"stream":true})"));
		CHECK(st.error.empty() && collapsed_events(st.events) == kTwoBlockEvents &&
		              st.frames[1].find("content_block") &&
		              json_str_is(st.frames[1].find("content_block")->find("type"),
		                          "thinking"),
		      "streamed event sequence: " + st.error);

		/* max_tokens cuts the turn short. */
		const std::string cut =
			R"({"model":"m","max_tokens":3,"temperature":0,"thinking":{"type":"enabled"},)"
			R"("messages":[{"role":"user","content":"hello"}]})";
		const JsonValue cj3 = parse_resp_json(post_messages(s.port, cut));
		CHECK(json_str_is(cj3.find("stop_reason"), "max_tokens") &&
		              json_int_or(cj3.find("usage")->find("output_tokens")) == 3 &&
		              json_stringify(*cj3.find("content")) ==
		                      R"([{"signature":"","thinking":"t","type":"thinking"}])",
		      "max_tokens stop: " + json_stringify(cj3));
		check_anthropic_stream_matches(s.port, cut, "max_tokens");

		/* A repeated system prompt is served from the prefix cache: reported as cache reads, not input. */
		const std::string long_system(160u, 'x');
		const std::string cached = head + R"(,"system":")" + long_system + R"("})";
		const JsonValue first = parse_resp_json(post_messages(s.port, cached));
		const JsonValue second = parse_resp_json(post_messages(s.port, cached));
		const JsonValue *u1 = first.find("usage"), *u2 = second.find("usage");
		CHECK(u1 && u2 &&
		              json_int_or(u1->find("input_tokens")) +
		                              json_int_or(u1->find("cache_read_input_tokens")) +
		                              json_int_or(
						      u1->find("cache_creation_input_tokens")) ==
		                      json_int_or(u2->find("input_tokens")) +
		                              json_int_or(u2->find("cache_read_input_tokens")) +
		                              json_int_or(
						      u2->find("cache_creation_input_tokens")) &&
		              json_int_or(u1->find("cache_creation_input_tokens")) > 0 &&
		              json_int_or(u2->find("cache_read_input_tokens")) >
		                      json_int_or(u1->find("cache_read_input_tokens")),
		      "cache reads on a repeated system prompt: " + json_stringify(*u1) + " then " +
		              json_stringify(*u2));
	}
	/* 2. stop sequences */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_words", "scripted-words",
		                            {"w", "o", "r", "d", "s", "!"}),
		      "words scripted server");
		const JsonValue plain = parse_resp_json(post_messages(s.port, head + "}"));
		CHECK(json_stringify(*plain.find("content")) ==
		                      R"([{"text":"words!","type":"text"}])" &&
		              json_str_is(plain.find("stop_reason"), "end_turn"),
		      "script output: " + json_stringify(plain));
		struct StopCase {
			const char *stops, *text, *matched;
		};
		for (const StopCase &c :
		     {StopCase{R"(["!"])", "words", "!"}, StopCase{R"(["zz","s!"])", "word", "s!"},
		      StopCase{R"(["w"])", "", "w"}}) {
			const std::string body = head + R"(,"stop_sequences":)" + c.stops + "}";
			const JsonValue j = parse_resp_json(post_messages(s.port, body));
			const std::string want = std::string(c.text).empty()
			                                 ? std::string("[]")
			                                 : std::string(R"([{"text":")") + c.text +
			                                           R"(","type":"text"}])";
			CHECK(json_str_is(j.find("stop_reason"), "stop_sequence") &&
			              json_str_is(j.find("stop_sequence"), c.matched) &&
			              json_stringify(*j.find("content")) == want,
			      std::string("stop_sequences ") + c.stops + ": " + json_stringify(j));
			check_anthropic_stream_matches(s.port, body,
			                               std::string("stop_sequences ") + c.stops);
		}
		/* A stop sequence that never appears changes nothing. */
		const JsonValue none = parse_resp_json(
			post_messages(s.port, head + R"(,"stop_sequences":["zz"]})"));
		CHECK(json_str_is(none.find("stop_reason"), "end_turn") &&
		              none.find("stop_sequence")->is_null(),
		      "unmatched stop sequence");
	}
	std::printf("[PASS] serve_anthropic_scripted (thinking, text, stop sequences, max_tokens, "
	            "usage, stream == non-stream)\n");
}

void test_serve_anthropic_scripted_tools(const fs::path &tmp_root)
{
	const std::string head =
		std::string(
			R"({"model":"claude-test","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Weather in Paris?"}],"tools":)") +
		kAnthropicTools;
	/* 1. text, then a tool call that arrives whole in one token */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_tool", "scripted-tool",
		                            {"o", "k", kCallParis}, {kCallParis}),
		      "tool scripted server");
		const uint64_t before = metric_u64(s.port, "cinder_serve_tool_calls_total");
		const std::string r = post_messages(s.port, head + "}");
		const JsonValue j = parse_resp_json(r);
		const JsonValue *c = j.is_object() ? j.find("content") : nullptr;
		CHECK(r.find("200 OK") != std::string::npos && c && c->is_array() &&
		              c->as_array().size() == 2u &&
		              json_stringify(c->as_array()[0]) ==
		                      R"({"text":"ok","type":"text"})" &&
		              anthropic_tool_use_ok(c->as_array()[1], "get_weather") &&
		              json_stringify(*c->as_array()[1].find("input")) ==
		                      R"({"city":"Paris"})",
		      "text then tool_use: " + http_body(r));
		CHECK(json_str_is(j.find("stop_reason"), "tool_use") &&
		              j.find("stop_sequence")->is_null(),
		      "stop_reason tool_use");
		check_anthropic_stream_matches(s.port, head + "}", "text + tool call");

		const AnthropicStream st =
			read_anthropic_stream(post_messages(s.port, head + R"(,"stream":true})"));
		CHECK(st.error.empty() && collapsed_events(st.events) == kTwoBlockEvents,
		      "streamed event sequence: " + st.error);
		size_t tool_start = 0u; /* the content_block_start that opens the tool_use block */
		while (tool_start < st.frames.size() &&
		       !(st.frames[tool_start].find("content_block") &&
		         json_str_is(st.frames[tool_start].find("content_block")->find("type"),
		                     "tool_use")))
			tool_start++;
		const JsonValue *tb = tool_start < st.frames.size()
		                              ? st.frames[tool_start].find("content_block")
		                              : nullptr;
		const JsonValue *td = tool_start + 1u < st.frames.size()
		                              ? st.frames[tool_start + 1u].find("delta")
		                              : nullptr;
		CHECK(tb && json_str_is(tb->find("type"), "tool_use") && tb->find("input") &&
		              tb->find("input")->as_object().empty() && td &&
		              json_str_is(td->find("type"), "input_json_delta") &&
		              td->find("partial_json") &&
		              td->find("partial_json")->as_string() == R"({"city":"Paris"})" &&
		              st.stop_reason == "tool_use",
		      "tool_use block opens empty and streams its (compact) arguments as "
		      "input_json_delta");
		/* Four responses so far (plain, stream pair, stream) each carried one call. */
		CHECK(metric_u64(s.port, "cinder_serve_tool_calls_total") == before + 4u,
		      "tool call counter");

		/* tool_choice none / no tools: the call text is plain output. */
		const std::string none_body =
			std::string(R"({"model":"m","max_tokens":64,"temperature":0,"tools":)") +
			kAnthropicTools +
			R"(,"tool_choice":{"type":"none"},"messages":[{"role":"user","content":"x"}]})";
		const JsonValue nj = parse_resp_json(post_messages(s.port, none_body));
		CHECK(nj.is_object() && nj.find("content")->as_array().size() == 1u &&
		              json_str_is(nj.find("content")->as_array()[0].find("type"), "text") &&
		              nj.find("content")->as_array()[0].find("text")->as_string() ==
		                      std::string("ok") + kCallParis &&
		              json_str_is(nj.find("stop_reason"), "end_turn"),
		      "tool_choice none: " + json_stringify(nj));
		const JsonValue nt = parse_resp_json(post_messages(
			s.port,
			R"({"model":"m","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"x"}]})"));
		CHECK(nt.is_object() && nt.find("content")->as_array().size() == 1u &&
		              json_str_is(nt.find("content")->as_array()[0].find("type"), "text") &&
		              json_str_is(nt.find("stop_reason"), "end_turn"),
		      "no tools: the call text stays text");
	}
	/* 2. a call split over several tokens, after thinking and text */
	{
		ScriptedServer s;
		const std::vector<std::string> extras = {
			"\n{\"name\": \"", "\", \"arguments\": {\"city\": \"", "\"}}\n"};
		CHECK(start_scripted_server(s, tmp_root / "script_split", "scripted-split",
		                            {"<think>", "t", "</think>", "o", "k", "<tool_call>",
		                             extras[0], "get_weather", extras[1], "Paris",
		                             extras[2], "</tool_call>"},
		                            extras),
		      "split-call scripted server");
		const std::string body = head + R"(,"thinking":{"type":"enabled"}})";
		const JsonValue j = parse_resp_json(post_messages(s.port, body));
		const JsonValue *c = j.is_object() ? j.find("content") : nullptr;
		CHECK(c && c->as_array().size() == 3u &&
		              json_stringify(c->as_array()[0]) ==
		                      R"({"signature":"","thinking":"t","type":"thinking"})" &&
		              json_stringify(c->as_array()[1]) ==
		                      R"({"text":"ok","type":"text"})" &&
		              anthropic_tool_use_ok(c->as_array()[2], "get_weather") &&
		              json_stringify(*c->as_array()[2].find("input")) ==
		                      R"({"city":"Paris"})" &&
		              json_str_is(j.find("stop_reason"), "tool_use"),
		      "thinking, text, tool_use in order: " + json_stringify(j));
		check_anthropic_stream_matches(s.port, body, "thinking + text + split tool call");
		const AnthropicStream st = read_anthropic_stream(post_messages(
			s.port, body.substr(0u, body.size() - 1u) + R"(,"stream":true})"));
		CHECK(st.error.empty() && st.content.as_array().size() == 3u &&
		              st.frames[st.frames.size() - 2u].find("delta") &&
		              json_str_is(st.frames[st.frames.size() - 2u].find("delta")->find(
						  "stop_reason"),
		                          "tool_use"),
		      "three blocks with increasing indices: " + st.error);
	}
	/* 3. two calls in one turn; disable_parallel_tool_use keeps the first */
	{
		ScriptedServer s;
		CHECK(start_scripted_server(s, tmp_root / "script_two", "scripted-two",
		                            {kCallParis, kCallTime}, {kCallParis, kCallTime}),
		      "two-call scripted server");
		const JsonValue both = parse_resp_json(post_messages(s.port, head + "}"));
		const JsonValue *c = both.is_object() ? both.find("content") : nullptr;
		CHECK(c && c->as_array().size() == 2u &&
		              anthropic_tool_use_ok(c->as_array()[0], "get_weather") &&
		              anthropic_tool_use_ok(c->as_array()[1], "get_time") &&
		              c->as_array()[0].find("id")->as_string() !=
		                      c->as_array()[1].find("id")->as_string() &&
		              json_str_is(both.find("stop_reason"), "tool_use"),
		      "two tool_use blocks with distinct ids: " + json_stringify(both));
		const std::string one_body =
			head +
			R"(,"tool_choice":{"type":"auto","disable_parallel_tool_use":true}})";
		const JsonValue one = parse_resp_json(post_messages(s.port, one_body));
		CHECK(one.is_object() && one.find("content")->as_array().size() == 1u &&
		              anthropic_tool_use_ok(one.find("content")->as_array()[0],
		                                    "get_weather"),
		      "disable_parallel_tool_use keeps one call: " + json_stringify(one));
		check_anthropic_stream_matches(s.port, one_body, "disable_parallel_tool_use");
	}
	/* 4. calls whose string arguments are no JSON object: the input is {} (or the object, compact, in the model's key order) */
	{
		ScriptedServer s;
		auto call = [](const char *name, const std::string &arguments) {
			return std::string("<tool_call>\n{\"name\": \"") + name +
			       "\", \"arguments\": " + json_stringify(JsonValue(arguments)) +
			       "}\n</tool_call>";
		};
		const std::vector<std::string> calls = {
			call("get_weather", "Paris"), call("get_time", "[1]"), call("get_time", ""),
			call("get_weather", "{ \"unit\": \"C\",  \"city\": \"Paris\" }")};
		CHECK(start_scripted_server(s, tmp_root / "script_args", "scripted-args", calls,
		                            calls),
		      "string-arguments scripted server");
		const JsonValue j = parse_resp_json(post_messages(s.port, head + "}"));
		const JsonValue *c = j.is_object() ? j.find("content") : nullptr;
		const std::vector<std::string> want_input = {"{}", "{}", "{}",
		                                             R"({"city":"Paris","unit":"C"})"};
		bool shaped = c && c->as_array().size() == want_input.size() &&
		              json_str_is(j.find("stop_reason"), "tool_use");
		for (size_t i = 0u; shaped && i < want_input.size(); i++) {
			const JsonValue *in = c->as_array()[i].find("input");
			shaped = json_str_is(c->as_array()[i].find("type"), "tool_use") && in &&
			         in->is_object() && json_stringify(*in) == want_input[i];
		}
		CHECK(shaped,
		      "string arguments: a JSON object is the input, anything else is {}: " +
		              json_stringify(j));
		check_anthropic_stream_matches(s.port, head + "}", "string arguments");
		const AnthropicStream st =
			read_anthropic_stream(post_messages(s.port, head + R"(,"stream":true})"));
		std::vector<std::string> partials;
		for (const JsonValue &f : st.frames) {
			const JsonValue *d = f.find("delta");
			if (d && json_str_is(d->find("type"), "input_json_delta") &&
			    d->find("partial_json"))
				partials.push_back(d->find("partial_json")->as_string());
		}
		const std::vector<std::string> want_partials = {"{}", "{}", "{}",
		                                                R"({"unit":"C","city":"Paris"})"};
		CHECK(st.error.empty() && partials == want_partials,
		      "every input_json_delta is an object, in the model's key order: " + st.error);
	}
	std::printf("[PASS] serve_anthropic_scripted_tools (text + tool_use, split calls, "
	            "parallel, tool_choice none)\n");
}

void test_serve_anthropic_grammar(const fs::path &q3_dir, const fs::path &q35_dir)
{
	const std::string tools = std::string(R"("tools":)") + kAnthropicTools;
	auto request = [&](const std::string &choice, const std::string &messages,
	                   const std::string &extra = "") {
		return std::string(R"({"model":"claude-test","max_tokens":160,"temperature":0,)") +
		       tools + R"(,"tool_choice":)" + choice + R"(,"messages":)" + messages +
		       extra + "}";
	};
	const std::string weather_q = R"([{"role":"user","content":"Weather in Paris?"}])";
	{
		CinderServer srv;
		std::string err;
		CHECK(srv.start(constrained_server_opts(q3_dir, "q3-anthropic"), &err) == 0 &&
		              srv.wait_ready(15000u, &err) == 0,
		      err);
		const uint16_t port = srv.bound_port();

		/* tool_choice any / tool force a schema-valid call (Hermes format), streamed or not. */
		const std::string any =
			request(R"({"type":"any","disable_parallel_tool_use":true})", weather_q);
		const JsonValue j = parse_resp_json(post_messages(port, any));
		const JsonValue *c = j.is_object() ? j.find("content") : nullptr;
		CHECK(c && c->as_array().size() == 1u && anthropic_tool_use_ok(c->as_array()[0]) &&
		              json_str_is(j.find("stop_reason"), "tool_use"),
		      "tool_choice any: " + json_stringify(j));
		check_anthropic_stream_matches(port, any, "tool_choice any");
		const std::string named = request(
			R"({"type":"tool","name":"get_time","disable_parallel_tool_use":true})",
			weather_q);
		const JsonValue nj = parse_resp_json(post_messages(port, named));
		CHECK(nj.is_object() && nj.find("content")->as_array().size() == 1u &&
		              anthropic_tool_use_ok(nj.find("content")->as_array()[0],
		                                    "get_time") &&
		              json_str_is(nj.find("stop_reason"), "tool_use"),
		      "tool_choice tool: " + json_stringify(nj));
		check_anthropic_stream_matches(port, named, "tool_choice tool");
		/* Parallel calls allowed: every completed call is valid. */
		const JsonValue pj = parse_resp_json(
			post_messages(port, request(R"({"type":"any"})", weather_q)));
		const JsonValue *pc = pj.is_object() ? pj.find("content") : nullptr;
		bool all_ok = pc && !pc->as_array().empty();
		for (size_t i = 0u; pc && i < pc->as_array().size(); i++)
			all_ok = all_ok && anthropic_tool_use_ok(pc->as_array()[i]);
		CHECK(all_ok, "parallel forced calls: " + json_stringify(pj));

		/* A multi-turn tool conversation renders exactly like its OpenAI chat equivalent: same prompt tokens. */
		const std::string history =
			R"([{"role":"user","content":"Weather in Rome?"},{"role":"assistant","content":[)"
			R"({"type":"text","text":"Checking."},{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Rome"}}]},)"
			R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"{\"temp\":21}"}]}])";
		const std::string mt = request(R"({"type":"any","disable_parallel_tool_use":true})",
		                               history, R"(,"system":"Be brief.")");
		const std::string mr = post_messages(port, mt);
		const JsonValue mj = parse_resp_json(mr);
		CHECK(mr.find("200 OK") != std::string::npos &&
		              mj.find("content")->as_array().size() == 1u &&
		              anthropic_tool_use_ok(mj.find("content")->as_array()[0]),
		      "multi-turn tool_result conversation: " + http_body(mr));
		const std::string chat_body =
			std::string(
				R"({"model":"m","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Weather in Rome?"},)"
				R"({"role":"assistant","content":"Checking.","tool_calls":[{"id":"toolu_1","type":"function","function":)"
				R"({"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},{"role":"tool","tool_call_id":"toolu_1","content":"{\"temp\":21}"}],)"
				R"("temperature":0,"max_tokens":160,"parallel_tool_calls":false,"tool_choice":"required","tools":)") +
			kTestTools + R"(,"chat_template_kwargs":{"enable_thinking":false}})";
		const JsonValue cj = parse_resp_json(post_chat(port, chat_body));
		const JsonValue *au = mj.find("usage"), *cu = cj.find("usage");
		CHECK(au && cu &&
		              json_int_or(au->find("input_tokens")) +
		                              json_int_or(au->find("cache_read_input_tokens")) +
		                              json_int_or(
						      au->find("cache_creation_input_tokens")) ==
		                      json_int_or(cu->find("prompt_tokens")),
		      "tool conversation prompt == OpenAI chat prompt: " + json_stringify(mj) +
		              " vs " + json_stringify(cj));
		/* thinking in the history of an earlier assistant turn is rendered too. */
		const std::string with_thinking =
			R"([{"role":"user","content":"Weather in Rome?"},{"role":"assistant","content":[)"
			R"({"type":"thinking","thinking":"Use the tool.","signature":"s"},)"
			R"({"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Rome"}}]},)"
			R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"21 C"}]}])";
		const JsonValue tj = parse_resp_json(post_messages(
			port, request(R"({"type":"any","disable_parallel_tool_use":true})",
		                      with_thinking)));
		CHECK(tj.is_object() && tj.find("content") &&
		              anthropic_tool_use_ok(tj.find("content")->as_array()[0]),
		      "assistant thinking in history: " + json_stringify(tj));

		/* HTTP errors use the Anthropic envelope. */
		struct Err {
			const char *name;
			std::string body;
			int status;
			const char *type;
			const char *needle;
		};
		const std::string ok_tail = R"("messages":[{"role":"user","content":"hi"}])";
		const std::string huge(5000u, 'x');
		const std::vector<Err> errs = {
			{"malformed JSON", "{not json", 400, "invalid_request_error", ""},
			{"missing max_tokens", R"({"model":"m",)" + ok_tail + "}", 400,
		         "invalid_request_error", "max_tokens"},
			{"image block",
		         R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"http://x/y.png"}}]}]})",
		         400, "invalid_request_error", "image"},
			{"unknown tool_choice name",
		         request(R"({"type":"tool","name":"nope"})", weather_q), 400,
		         "invalid_request_error", "nope"},
			{"unsupported tool parameter schema",
		         R"({"model":"m","max_tokens":8,"tool_choice":{"type":"any"},"tools":[{"name":"f","input_schema":{"type":"object","properties":{"a":{"type":"array","uniqueItems":true}}}}],)" +
		                 ok_tail + "}",
		         400, "invalid_request_error", "uniqueItems"},
			{"prompt beyond the context",
		         R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":")" +
		                 huge + R"("}]})",
		         400, "invalid_request_error", "too long"},
		};
		for (const Err &e : errs) {
			const std::string r = post_messages(port, e.body);
			CHECK(anthropic_error_ok(r, e.status, e.type, e.needle),
			      std::string(e.name) + ": " + r.substr(0u, 400u));
		}
		const std::string get =
			http_request(port, "GET /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(get.rfind("HTTP/1.1 405 ", 0u) == 0u, "GET /v1/messages is a 405");
		/* Local browser clients preflight the Anthropic headers; external origins are rejected by default. */
		const std::string pre = http_request(
			port,
			"OPTIONS /v1/messages HTTP/1.1\r\nHost: localhost\r\nOrigin: "
			"http://localhost:3000\r\n"
			"Access-Control-Request-Method: POST\r\n"
			"Access-Control-Request-Headers: x-api-key, anthropic-version\r\n\r\n");
		std::string pre_lower = pre;
		for (char &ch : pre_lower)
			ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
		CHECK(pre.rfind("HTTP/1.1 204 ", 0u) == 0u &&
		              pre.find("Access-Control-Allow-Origin: http://localhost:3000\r\n") !=
		                      std::string::npos &&
		              pre.find("Vary: Origin\r\n") != std::string::npos &&
		              pre_lower.find("x-api-key") != std::string::npos &&
		              pre_lower.find("anthropic-version") != std::string::npos,
		      "CORS preflight allows loopback origin + x-api-key and anthropic-version: " +
		              pre);
		const std::string pre_bad = http_request(
			port,
			"OPTIONS /v1/messages HTTP/1.1\r\nHost: localhost\r\nOrigin: "
			"https://evil.example\r\n"
			"Access-Control-Request-Method: POST\r\n"
			"Access-Control-Request-Headers: x-api-key, anthropic-version\r\n\r\n");
		CHECK(pre_bad.rfind("HTTP/1.1 403 ", 0u) == 0u &&
		              pre_bad.find("Access-Control-Allow-Origin") == std::string::npos,
		      "CORS preflight rejects external origin by default: " + pre_bad);
		const std::string post_bad = http_request(
			port, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nOrigin: "
			      "https://evil.example\r\n"
			      "Content-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}");
		CHECK(post_bad.rfind("HTTP/1.1 403 ", 0u) == 0u &&
		              post_bad.find("Access-Control-Allow-Origin") == std::string::npos,
		      "Cross-origin POST rejected without preflight: " + post_bad);
		const std::string rebind_get = http_request(
			port, "GET /v1/models HTTP/1.1\r\nHost: rebind.evil.example:18080\r\n\r\n");
		CHECK(rebind_get.rfind("HTTP/1.1 403 ", 0u) == 0u &&
		              rebind_get.find("Access-Control-Allow-Origin") == std::string::npos,
		      "DNS-rebinding Host header rejected on loopback listener: " + rebind_get);
		const std::string dup_host = http_request(
			port,
			"GET /v1/models HTTP/1.1\r\nHost: evil.example\r\nHost: localhost\r\n\r\n");
		CHECK(dup_host.rfind("HTTP/1.1 400 ", 0u) == 0u,
		      "Duplicate Host header rejected with 400: " + dup_host);
		const std::string dup_origin = http_request(
			port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: "
			      "https://evil.example\r\nOrigin: http://localhost:3000\r\n\r\n");
		CHECK(dup_origin.rfind("HTTP/1.1 400 ", 0u) == 0u,
		      "Duplicate Origin header rejected with 400: " + dup_origin);
		srv.stop();
	}
	/* Qwen XML family: a forced call is parsed into typed input. */
	{
		CinderServer srv;
		std::string err;
		CHECK(srv.start(constrained_server_opts(q35_dir, "q35-anthropic"), &err) == 0 &&
		              srv.wait_ready(15000u, &err) == 0,
		      err);
		const std::string any =
			request(R"({"type":"any","disable_parallel_tool_use":true})",
		                R"([{"role":"user","content":"Time?"}])");
		const JsonValue j = parse_resp_json(post_messages(srv.bound_port(), any));
		CHECK(j.is_object() && j.find("content")->as_array().size() == 1u &&
		              anthropic_tool_use_ok(j.find("content")->as_array()[0]) &&
		              json_str_is(j.find("stop_reason"), "tool_use"),
		      "qwen xml tool_choice any: " + json_stringify(j));
		check_anthropic_stream_matches(srv.bound_port(), any, "qwen xml tool_choice any");
		srv.stop();
	}
	std::printf("[PASS] serve_anthropic_grammar (tool_choice any/tool, parallel, multi-turn == "
	            "chat prompt, Qwen XML, 400 envelopes, CORS)\n");
}

/* ---- OpenAI Responses API: POST /v1/responses ---- */

/* A streamed response rebuilt from its events. */

} /* namespace cinder::serve_test */
