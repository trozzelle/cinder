#include "server/serve/serve_adapter_helpers.h"
#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_responses_request_translation()
{
	std::string err;
	ResponsesParseResult r;

	/* The smallest request, and its defaults. */
	CHECK(translate_responses(R"({"model":"m","input":"hi"})", r, err) == 0, err);
	CHECK(r.messages.size() == 1u && r.messages[0].role == "user" &&
	              r.messages[0].content == "hi",
	      "string input is one user message");
	CHECK(r.max_output_tokens == 0u && r.temperature < 0.0f && r.top_p < 0.0f && !r.stream &&
	              !r.enable_thinking.has_value() &&
	              r.text_format.kind == ResponsesTextFormat::Kind::Text && r.tools.empty() &&
	              r.tool_choice.mode == ToolChoiceMode::None && r.parallel_tool_calls,
	      "defaults: server sampling, no stream, server thinking default, no tools");
	CHECK(translate_responses(R"({"model":"m","instructions":"Be brief.","input":"hi"})", r,
	                          err) == 0 &&
	              r.messages.size() == 2u && r.messages[0].role == "system" &&
	              r.messages[0].content == "Be brief." && r.messages[1].role == "user",
	      "instructions are the first (system) message");

	/* Sampling controls, stream, reasoning effort, and fields that are accepted and ignored. */
	CHECK(translate_responses(
		      R"({"model":"m","input":"hi","max_output_tokens":77,"temperature":0.25,"top_p":0.5,"stream":true,)"
		      R"("store":false,"metadata":{"a":"b"},"previous_response_id":null,"truncation":"auto","user":"u",)"
		      R"("include":["reasoning.encrypted_content"],"text":{"verbosity":"low"}})",
		      r, err) == 0,
	      err);
	CHECK(r.max_output_tokens == 77u && r.temperature == 0.25f && r.top_p == 0.5f && r.stream,
	      "sampling controls are carried over");
	for (const auto &[reasoning, want] : std::vector<std::pair<std::string, int>>{
		     {R"({"effort":"none"})", 0},
		     {R"({"effort":"low"})", 1},
		     {R"({"effort":"medium","summary":"auto"})", 1},
		     {R"({"effort":"high"})", 1},
		     {R"({"effort":null})", -1},
		     {R"({})", -1}}) {
		CHECK(translate_responses(R"({"model":"m","input":"hi","reasoning":)" + reasoning +
		                                  "}",
		                          r, err) == 0,
		      reasoning + ": " + err);
		CHECK((want < 0 ? !r.enable_thinking.has_value()
		                : (r.enable_thinking.has_value() &&
		                   *r.enable_thinking == (want == 1))),
		      "reasoning " + reasoning);
	}

	/* Message items: with or without `type`, string or part content, developer == system. */
	CHECK(translate_responses(
		      R"({"model":"m","input":[{"type":"message","role":"developer","content":"Rules."},)"
		      R"({"role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_text","text":"b"}]},)"
		      R"({"type":"message","role":"assistant","content":[{"type":"output_text","text":"c","annotations":[]}]},)"
		      R"({"role":"assistant","content":"d"},{"role":"user","content":"e"}]})",
		      r, err) == 0,
	      err);
	CHECK(r.messages.size() == 5u && r.messages[0].role == "system" &&
	              r.messages[0].content == "Rules." && r.messages[1].role == "user" &&
	              r.messages[1].content == "a\n\nb" && r.messages[2].role == "assistant" &&
	              r.messages[2].content == "c" && r.messages[3].role == "assistant" &&
	              r.messages[3].content == "d" && r.messages[4].content == "e",
	      "message items; consecutive assistant messages stay separate turns");

	/* Function calls fold into the assistant turn; outputs are tool messages. */
	CHECK(translate_responses(
		      R"({"model":"m","input":[{"role":"user","content":"Weather?"},)"
		      R"({"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"Need a tool."}]},)"
		      R"({"type":"message","role":"assistant","content":"Checking."},)"
		      R"({"type":"function_call","call_id":"call_a","name":"get_weather","arguments":"{\"city\":\"Rome\",\"unit\":\"C\"}"},)"
		      R"({"type":"function_call","id":"fc_2","call_id":"call_b","name":"get_time","arguments":{"tz":"UTC"}},)"
		      R"({"type":"function_call_output","call_id":"call_a","output":"21 C"},)"
		      R"({"type":"function_call_output","call_id":"call_b","output":[{"type":"input_text","text":"line1"},{"type":"input_text","text":"line2"}]},)"
		      R"({"role":"user","content":"ok?"}]})",
		      r, err) == 0,
	      err);
	CHECK(r.messages.size() == 5u && r.messages[1].role == "assistant" &&
	              r.messages[1].reasoning_content == "Need a tool." &&
	              r.messages[1].content == "Checking." && r.messages[1].tool_calls.size() == 2u,
	      "reasoning + message + calls are one assistant message");
	CHECK(r.messages[1].tool_calls[0].id == "call_a" &&
	              r.messages[1].tool_calls[0].name == "get_weather" &&
	              r.messages[1].tool_calls[0].arguments == R"({"city":"Rome","unit":"C"})" &&
	              r.messages[1].tool_calls[1].id == "call_b" &&
	              r.messages[1].tool_calls[1].arguments == R"({"tz":"UTC"})",
	      "call arguments (a JSON string, or an object dumped compactly)");
	CHECK(r.messages[2].role == "tool" && r.messages[2].tool_call_id == "call_a" &&
	              r.messages[2].content == "21 C" && r.messages[3].role == "tool" &&
	              r.messages[3].tool_call_id == "call_b" &&
	              r.messages[3].content == "line1\n\nline2" && r.messages[4].role == "user" &&
	              r.messages[4].content == "ok?",
	      "function_call_output items are tool messages");
	/* A reasoning item without reasoning_text (summary / encrypted content only) adds nothing. */
	CHECK(translate_responses(
		      R"({"model":"m","input":[{"role":"user","content":"x"},{"type":"reasoning","id":"rs_1",)"
		      R"("summary":[{"type":"summary_text","text":"s"}],"encrypted_content":"zz"},{"role":"user","content":"y"}]})",
		      r, err) == 0 &&
	              r.messages.size() == 2u,
	      "summary-only reasoning is dropped");
	/* A call after an assistant message that already has content starts a new turn only for a new message. */
	CHECK(translate_responses(
		      R"({"model":"m","input":[{"role":"user","content":"x"},{"role":"assistant","content":"A"},)"
		      R"({"type":"function_call","call_id":"c","name":"f","arguments":"{}"}]})",
		      r, err) == 0 &&
	              r.messages.size() == 2u && r.messages[1].content == "A" &&
	              r.messages[1].tool_calls.size() == 1u &&
	              r.messages[1].tool_calls[0].arguments == "{}",
	      "a call joins the open assistant turn");

	/* text.format. */
	const std::string schema =
		R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})";
	CHECK(translate_responses(
		      R"({"model":"m","input":"x","text":{"format":{"type":"json_schema","name":"pick","strict":true,"schema":)" +
			      schema + "}}}",
		      r, err) == 0,
	      err);
	CHECK(r.text_format.kind == ResponsesTextFormat::Kind::JsonSchema &&
	              r.text_format.name == "pick" && r.text_format.schema.is_object() &&
	              r.text_format.schema.find("properties") != nullptr,
	      "json_schema text format");
	CHECK(translate_responses(
		      R"({"model":"m","input":"x","text":{"format":{"type":"json_object"}}})", r,
		      err) == 0 &&
	              r.text_format.kind == ResponsesTextFormat::Kind::JsonObject,
	      "json_object text format");
	CHECK(translate_responses(R"({"model":"m","input":"x","text":{"format":{"type":"text"}}})",
	                          r, err) == 0 &&
	              r.text_format.kind == ResponsesTextFormat::Kind::Text,
	      "text format");
	/* A json_schema format needs a name: 1 to 64 letters, digits, '_' or '-'. */
	for (const std::string &n :
	     {std::string("a"), std::string("weather_report-v2"), std::string(64u, 'n')}) {
		CHECK(translate_responses(
			      R"({"model":"m","input":"x","text":{"format":{"type":"json_schema","name":")" +
				      n + R"(","schema":)" + schema + "}}}",
			      r, err) == 0 &&
		              r.text_format.name == n,
		      "json_schema name '" + n + "': " + err);
	}

	/* tools, tool_choice and the chat-template `tools` array. */
	const std::string with_tools =
		R"({"model":"m","input":"x","tools":)" + std::string(kResponsesTools);
	CHECK(translate_responses(with_tools + "}", r, err) == 0, err);
	CHECK(r.tools.size() == 2u && r.tools[0].name == "get_weather" &&
	              r.tools[0].description == "Get the weather" && r.tools[0].has_parameters &&
	              r.tools[1].name == "get_time" && r.tool_choice.mode == ToolChoiceMode::Auto &&
	              r.parallel_tool_calls,
	      "tools default to tool_choice auto");
	CHECK(json_dumps_python(r.chat_tools) ==
	              R"([{"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": {"type": "object", )"
	              R"("properties": {"city": {"type": "string", "enum": ["Paris", "Rome"]}, "unit": {"type": "string", "enum": ["C", "F"]}}, )"
	              R"("required": ["city"]}}}, {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", )"
	              R"("properties": {"tz": {"enum": ["UTC", "CET"]}}, "required": ["tz"]}}}])",
	      "chat_tools is the OpenAI chat tools array: " + json_dumps_python(r.chat_tools));
	struct ChoiceCase {
		const char *json;
		ToolChoiceMode mode;
		const char *name;
	};
	for (const ChoiceCase &c : {ChoiceCase{R"("auto")", ToolChoiceMode::Auto, ""},
	                            ChoiceCase{R"("none")", ToolChoiceMode::None, ""},
	                            ChoiceCase{R"("required")", ToolChoiceMode::Required, ""},
	                            ChoiceCase{R"({"type":"function","name":"get_time"})",
	                                       ToolChoiceMode::Function, "get_time"}}) {
		CHECK(translate_responses(with_tools + R"(,"tool_choice":)" + c.json +
		                                  R"(,"parallel_tool_calls":false})",
		                          r, err) == 0,
		      std::string(c.json) + ": " + err);
		CHECK(r.tool_choice.mode == c.mode && r.tool_choice.name == c.name &&
		              !r.parallel_tool_calls,
		      std::string("tool_choice ") + c.json);
	}
	CHECK(translate_responses(R"({"model":"m","input":"x","tool_choice":"auto"})", r, err) ==
	                      0 &&
	              r.tool_choice.mode == ToolChoiceMode::None,
	      "tool_choice auto without tools is no tool use");

	/* The request settings every Response object repeats. */
	CHECK(translate_responses(
		      with_tools +
			      R"(,"instructions":"Be brief.","temperature":0.5,"max_output_tokens":9,"tool_choice":"required"})",
		      r, err) == 0,
	      err);
	{
		const JsonValue *tools = r.echo.find("tools"), *tc = r.echo.find("tool_choice"),
				*ins = r.echo.find("instructions"),
				*temp = r.echo.find("temperature"), *topp = r.echo.find("top_p"),
				*mot = r.echo.find("max_output_tokens"),
				*par = r.echo.find("parallel_tool_calls"),
				*text = r.echo.find("text");
		CHECK(r.echo.is_object() && tools && tools->is_array() &&
		              tools->as_array().size() == 2u && json_str_is(tc, "required") &&
		              json_str_is(ins, "Be brief.") && temp && temp->is_number() &&
		              temp->as_double() == 0.5 && topp && topp->is_null() && mot &&
		              json_int_or(mot) == 9 && par && par->is_bool() &&
		              par->as_bool(false) && text && text->find("format") &&
		              json_str_is(text->find("format")->find("type"), "text"),
		      "echo: " + json_stringify(r.echo));
	}

	/* Rejections: every one is -EINVAL and the message names the offending field. */
	auto with = [&](const std::string &extra) {
		return R"({"model":"m","input":"hi",)" + extra + "}";
	};
	auto items = [&](const std::string &input) {
		return R"({"model":"m","input":)" + input + "}";
	};
	const std::string fn_ok =
		R"({"type":"function","name":"f","parameters":{"type":"object"}})";
	struct Bad {
		std::string name, body, needle;
	};
	const std::vector<Bad> bad = {
		{"body is not an object", "[1]", "JSON object"},
		{"missing model", R"({"input":"hi"})", "model"},
		{"model is a number", R"({"model":5,"input":"hi"})", "model"},
		{"missing input", R"({"model":"m"})", "input"},
		{"input is null", R"({"model":"m","input":null})", "input"},
		{"input is a number", items("5"), "input"},
		{"empty input string", items(R"("")"), "input"},
		{"empty input array", items("[]"), "input"},
		{"input item is a string", items(R"(["hi"])"), "input[0]"},
		{"web_search_call item",
	         items(R"([{"type":"web_search_call","id":"ws_1","status":"completed"}])"),
	         "web_search_call"},
		{"item_reference item", items(R"([{"type":"item_reference","id":"msg_1"}])"),
	         "item_reference"},
		{"computer_call item", items(R"([{"type":"computer_call","call_id":"c"}])"),
	         "computer_call"},
		{"message role tool", items(R"([{"role":"tool","content":"x"}])"), "role"},
		{"message without role", items(R"([{"type":"message","content":"x"}])"), "role"},
		{"message without content", items(R"([{"role":"user"}])"), "content"},
		{"content is a number", items(R"([{"role":"user","content":5}])"), "content"},
		{"input_image part",
	         items(R"([{"role":"user","content":[{"type":"input_image","image_url":"http://x/y.png"}]}])"),
	         "input_image"},
		{"input_file part",
	         items(R"([{"role":"user","content":[{"type":"input_file","file_id":"file_1"}]}])"),
	         "input_file"},
		{"unknown part type",
	         items(R"([{"role":"user","content":[{"type":"input_video"}]}])"), "input_video"},
		{"text part without text",
	         items(R"([{"role":"user","content":[{"type":"input_text"}]}])"), "text"},
		{"function_call without call_id",
	         items(R"([{"type":"function_call","name":"f","arguments":"{}"}])"), "call_id"},
		{"function_call without name",
	         items(R"([{"type":"function_call","call_id":"c","arguments":"{}"}])"), "name"},
		{"function_call arguments are a number",
	         items(R"([{"type":"function_call","call_id":"c","name":"f","arguments":5}])"),
	         "arguments"},
		{"function_call_output without call_id",
	         items(R"([{"type":"function_call_output","output":"x"}])"), "call_id"},
		{"function_call_output without output",
	         items(R"([{"type":"function_call_output","call_id":"c"}])"), "output"},
		{"previous_response_id is a number", with(R"("previous_response_id":123)"),
	         "previous_response_id"},
		{"conversation", with(R"("conversation":"conv_1")"), "conversation"},
		{"background", with(R"("background":true)"), "background"},
		{"prompt", with(R"("prompt":{"id":"pmpt_1"})"), "prompt"},
		{"instructions is a number", with(R"("instructions":5)"), "instructions"},
		{"tools is an object", with(R"("tools":{})"), "tools"},
		{"tool is a string", with(R"("tools":["f"])"), "tools[0]"},
		{"web_search tool", with(R"("tools":[{"type":"web_search"}])"), "web_search"},
		{"file_search tool",
	         with(R"("tools":[{"type":"file_search","vector_store_ids":["vs_1"]}])"),
	         "file_search"},
		{"code_interpreter tool",
	         with(R"("tools":[{"type":"code_interpreter","container":{"type":"auto"}}])"),
	         "code_interpreter"},
		{"tool without type", with(R"("tools":[{"name":"f"}])"), "tools[0].type"},
		{"function without name", with(R"("tools":[{"type":"function","parameters":{}}])"),
	         "name"},
		{"function with a bad name",
	         with(R"("tools":[{"type":"function","name":"bad name"}])"), "name"},
		{"duplicate function", with(R"("tools":[)" + fn_ok + "," + fn_ok + "]"),
	         "duplicate"},
		{"parameters is a string",
	         with(R"("tools":[{"type":"function","name":"f","parameters":"x"}])"),
	         "parameters"},
		{"description is a number",
	         with(R"("tools":[{"type":"function","name":"f","description":5}])"),
	         "description"},
		{"tool_choice is a number", with(R"("tools":[)" + fn_ok + R"(],"tool_choice":5)"),
	         "tool_choice"},
		{"unknown tool_choice string",
	         with(R"("tools":[)" + fn_ok + R"(],"tool_choice":"sometimes")"), "tool_choice"},
		{"hosted tool_choice",
	         with(R"("tools":[)" + fn_ok + R"(],"tool_choice":{"type":"web_search_preview"})"),
	         "web_search_preview"},
		{"tool_choice function without name",
	         with(R"("tools":[)" + fn_ok + R"(],"tool_choice":{"type":"function"})"),
	         "tool_choice"},
		{"tool_choice names an unknown function",
	         with(R"("tools":[)" + fn_ok + R"(],"tool_choice":{"type":"function","name":"g"})"),
	         "'g'"},
		{"tool_choice required without tools", with(R"("tool_choice":"required")"),
	         "tool_choice"},
		{"parallel_tool_calls is a string", with(R"("parallel_tool_calls":"no")"),
	         "parallel_tool_calls"},
		{"text is a string", with(R"("text":"json")"), "text"},
		{"unknown text format", with(R"("text":{"format":{"type":"xml"}})"), "text.format"},
		{"json_schema without schema",
	         with(R"("text":{"format":{"type":"json_schema","name":"x"}})"), "schema"},
		{"json_schema schema is a string",
	         with(R"("text":{"format":{"type":"json_schema","name":"x","schema":"s"}})"),
	         "schema"},
		{"json_schema without name",
	         with(R"("text":{"format":{"type":"json_schema","schema":{"type":"object"}}})"),
	         "text.format.name"},
		{"json_schema name is null",
	         with(R"("text":{"format":{"type":"json_schema","name":null,"schema":{"type":"object"}}})"),
	         "text.format.name"},
		{"json_schema name is empty",
	         with(R"("text":{"format":{"type":"json_schema","name":"","schema":{"type":"object"}}})"),
	         "text.format.name"},
		{"json_schema name has a space",
	         with(R"("text":{"format":{"type":"json_schema","name":"my schema","schema":{"type":"object"}}})"),
	         "text.format.name"},
		{"json_schema name is a number",
	         with(R"("text":{"format":{"type":"json_schema","name":5,"schema":{"type":"object"}}})"),
	         "text.format.name"},
		{"json_schema name is 65 characters",
	         with(R"("text":{"format":{"type":"json_schema","name":")" + std::string(65u, 'n') +
	              R"(","schema":{"type":"object"}}})"),
	         "text.format.name"},
		{"reasoning is a string", with(R"("reasoning":"high")"), "reasoning"},
		{"effort is a number", with(R"("reasoning":{"effort":3})"), "effort"},
		{"max_output_tokens 0", with(R"("max_output_tokens":0)"), "max_output_tokens"},
		{"max_output_tokens negative", with(R"("max_output_tokens":-1)"),
	         "max_output_tokens"},
		{"max_output_tokens string", with(R"("max_output_tokens":"5")"),
	         "max_output_tokens"},
		{"max_output_tokens fraction", with(R"("max_output_tokens":1.5)"),
	         "max_output_tokens"},
		{"temperature negative", with(R"("temperature":-1)"), "temperature"},
		{"temperature too high", with(R"("temperature":3)"), "temperature"},
		{"temperature is a string", with(R"("temperature":"hot")"), "temperature"},
		{"top_p too high", with(R"("top_p":2)"), "top_p"},
		{"top_p is a string", with(R"("top_p":"x")"), "top_p"},
		{"stream is a string", with(R"("stream":"yes")"), "stream"},
	};
	for (const Bad &b : bad) {
		ResponsesParseResult br;
		std::string berr;
		const int rc = translate_responses(b.body, br, berr);
		CHECK(rc == -EINVAL,
		      "rejected with -EINVAL (" + b.name + "), got " + std::to_string(rc));
		CHECK(berr.find(b.needle) != std::string::npos,
		      "error for '" + b.name + "' names '" + b.needle + "': " + berr);
	}
	std::printf("[PASS] responses_request_translation (defaults, items, calls, reasoning, "
	            "text.format, tools, echo, %zu rejected requests)\n",
	            bad.size());
}

void test_responses_builder()
{
	CHECK(responses_usage(100u, 40u, 7u, 2u).input_tokens == 100u &&
	              responses_usage(100u, 40u, 7u, 2u).cached_tokens == 40u &&
	              responses_usage(100u, 40u, 7u, 2u).output_tokens == 7u &&
	              responses_usage(100u, 40u, 7u, 2u).reasoning_tokens == 2u,
	      "usage keeps the whole prompt as input");
	CHECK(responses_usage(10u, 50u, 3u, 9u).cached_tokens == 10u &&
	              responses_usage(10u, 50u, 3u, 9u).reasoning_tokens == 3u,
	      "cached tokens clamp to the prompt, reasoning tokens to the output");
	{
		const std::string a = make_responses_id("resp_"), b = make_responses_id("resp_");
		CHECK(a.rfind("resp_", 0u) == 0u && a.size() == 5u + 24u &&
		              a.find_first_not_of("0123456789abcdef", 5u) == std::string::npos &&
		              a != b,
		      "ids: prefix + 24 hex, unique: " + a);
	}
	JsonValue echo = JsonValue::make_object();
	echo["instructions"] = "Be brief.";
	echo["parallel_tool_calls"] = true;
	echo["tool_choice"] = "auto";
	echo["tools"] = JsonValue::make_array();
	ResponsesUsage usage;
	usage.input_tokens = 30u;
	usage.cached_tokens = 12u;
	usage.output_tokens = 9u;
	usage.reasoning_tokens = 2u;

	/* A streamed response with every item kind, a repeated kind and an empty piece. */
	ResponsesBuilder sb("resp_test", "test-model", 1700000000, echo, /*stream=*/true);
	std::string sse;
	sse += sb.add_reasoning("let me ");
	sse += sb.add_reasoning("think");
	sse += sb.add_text("Hel");
	sse += sb.add_text("lo");
	sse += sb.add_text("");
	sse += sb.add_function_call("call_1", "get_weather", R"({"city":"Paris"})");
	sse += sb.add_function_call("call_2", "get_time", "{}");
	sse += sb.add_text("bye");
	sse += sb.finish(false, usage);
	const ResponsesStream st = read_responses_payload(sse);
	CHECK(st.error.empty(), "event grammar: " + st.error);
	const std::vector<std::string> want_events = {"response.created",
	                                              "response.in_progress",
	                                              "response.output_item.added",
	                                              "response.content_part.added",
	                                              "response.reasoning_text.delta",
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
	                                              "response.output_item.added",
	                                              "response.function_call_arguments.delta",
	                                              "response.function_call_arguments.done",
	                                              "response.output_item.done",
	                                              "response.output_item.added",
	                                              "response.function_call_arguments.delta",
	                                              "response.function_call_arguments.done",
	                                              "response.output_item.done",
	                                              "response.output_item.added",
	                                              "response.content_part.added",
	                                              "response.output_text.delta",
	                                              "response.output_text.done",
	                                              "response.content_part.done",
	                                              "response.output_item.done",
	                                              "response.completed"};
	CHECK(st.events == want_events, "event sequence");
	CHECK(st.terminal == "response.completed", "terminal event");
	{
		const JsonValue *out = st.final_response.find("output");
		CHECK(out && out->is_array() && json_stringify(*out) == json_stringify(st.output),
		      "the terminal response lists exactly the items output_item.done reported");
		const std::string want_out =
			R"([{"content":[{"text":"let me think","type":"reasoning_text"}],"id":"ID","status":"completed","summary":[],"type":"reasoning"},)"
			R"({"content":[{"annotations":[],"logprobs":[],"text":"Hello","type":"output_text"}],"id":"ID","role":"assistant","status":"completed","type":"message"},)"
			R"({"arguments":"{\"city\":\"Paris\"}","call_id":"CALL","id":"ID","name":"get_weather","status":"completed","type":"function_call"},)"
			R"({"arguments":"{}","call_id":"CALL","id":"ID","name":"get_time","status":"completed","type":"function_call"},)"
			R"({"content":[{"annotations":[],"logprobs":[],"text":"bye","type":"output_text"}],"id":"ID","role":"assistant","status":"completed","type":"message"}])";
		CHECK(output_without_ids(st.output) == want_out,
		      "rebuilt output: " + output_without_ids(st.output));
		const JsonValue *id0 = st.output.as_array()[0].find("id"),
				*id1 = st.output.as_array()[1].find("id"),
				*id2 = st.output.as_array()[2].find("id");
		CHECK(id0 && id1 && id2 && id0->as_string().rfind("rs_", 0u) == 0u &&
		              id1->as_string().rfind("msg_", 0u) == 0u &&
		              id2->as_string().rfind("fc_", 0u) == 0u &&
		              id0->as_string() != id1->as_string(),
		      "item ids: rs_ / msg_ / fc_");
	}
	{
		const JsonValue &f = st.final_response;
		const JsonValue *u = f.find("usage");
		const JsonValue *ind = u ? u->find("input_tokens_details") : nullptr,
				*outd = u ? u->find("output_tokens_details") : nullptr;
		CHECK(json_str_is(f.find("id"), "resp_test") &&
		              json_str_is(f.find("object"), "response") &&
		              json_str_is(f.find("status"), "completed") &&
		              json_str_is(f.find("model"), "test-model") &&
		              json_int_or(f.find("created_at")) == 1700000000 && f.find("error") &&
		              f.find("error")->is_null() && f.find("incomplete_details") &&
		              f.find("incomplete_details")->is_null() &&
		              json_str_is(f.find("instructions"), "Be brief.") &&
		              json_str_is(f.find("tool_choice"), "auto") &&
		              f.find("parallel_tool_calls") && f.find("tools") &&
		              f.find("tools")->is_array(),
		      "terminal response envelope + echoed settings: " + json_stringify(f));
		CHECK(u && ind && outd && json_int_or(u->find("input_tokens")) == 30 &&
		              json_int_or(u->find("output_tokens")) == 9 &&
		              json_int_or(u->find("total_tokens")) == 39 &&
		              json_int_or(ind->find("cached_tokens")) == 12 &&
		              json_int_or(outd->find("reasoning_tokens")) == 2,
		      "usage: " + json_stringify(f));
		const JsonValue &c = st.created;
		CHECK(json_str_is(c.find("id"), "resp_test") &&
		              json_str_is(c.find("status"), "in_progress") && c.find("output") &&
		              c.find("output")->is_array() &&
		              c.find("output")->as_array().empty() && c.find("usage") &&
		              c.find("usage")->is_null() &&
		              json_str_is(c.find("instructions"), "Be brief."),
		      "response.created: an in_progress response with no output yet: " +
		              json_stringify(c));
		const JsonValue *fc = st.frames[st.frames.size() - 1u].find("sequence_number");
		CHECK(fc && json_int_or(fc) == static_cast<int64_t>(st.frames.size()) - 1,
		      "sequence_number counts every event");
	}
	/* The non-streamed response holds the same items. */
	{
		ResponsesBuilder nb("resp_test", "test-model", 1700000000, echo, /*stream=*/false);
		std::string none;
		none += nb.add_reasoning("let me ");
		none += nb.add_reasoning("think");
		none += nb.add_text("Hel");
		none += nb.add_text("lo");
		none += nb.add_function_call("call_1", "get_weather", R"({"city":"Paris"})");
		none += nb.add_function_call("call_2", "get_time", "{}");
		none += nb.add_text("bye");
		none += nb.finish(false, usage);
		CHECK(none.empty(), "a non-streaming builder produces no frames");
		CHECK(nb.items().size() == 5u, "items are merged by kind");
		JsonValue resp;
		CHECK(json_parse(nb.response_json(), resp) == 0 && resp.is_object(),
		      "response JSON parses");
		CHECK(output_without_ids(*resp.find("output")) == output_without_ids(st.output),
		      "same output as the streamed response");
		CHECK(json_str_is(resp.find("status"), "completed") &&
		              json_str_is(resp.find("object"), "response") && resp.find("usage") &&
		              json_int_or(resp.find("usage")->find("total_tokens")) == 39,
		      "response envelope: " + json_stringify(resp));
		ResponsesBuilder pb("resp_p", "m", 5, echo, false);
		JsonValue pending;
		CHECK(json_parse(pb.response_json(), pending) == 0 &&
		              json_str_is(pending.find("status"), "in_progress") &&
		              pending.find("output")->as_array().empty() &&
		              pending.find("usage")->is_null(),
		      "before finish() the response is in_progress with no usage");
	}
	/* An incomplete response ends with response.incomplete; an empty one still opens and ends. */
	{
		ResponsesBuilder ib("resp_i", "m", 5, echo, /*stream=*/true);
		std::string frames = ib.add_text("cut off");
		frames += ib.finish(true, usage);
		const ResponsesStream is = read_responses_payload(frames);
		const JsonValue *det = is.final_response.find("incomplete_details");
		CHECK(is.error.empty() && is.terminal == "response.incomplete" &&
		              json_str_is(is.final_response.find("status"), "incomplete") && det &&
		              json_str_is(det->find("reason"), "max_output_tokens"),
		      "response.incomplete: " + is.error);
		ResponsesBuilder eb("resp_e", "m", 5, echo, true);
		const ResponsesStream es = read_responses_payload(eb.finish(false, usage));
		const std::vector<std::string> empty_events = {
			"response.created", "response.in_progress", "response.completed"};
		CHECK(es.error.empty() && es.events == empty_events && es.output.as_array().empty(),
		      "empty response: " + es.error);
		ResponsesBuilder xb("resp_x", "m", 5, echo, true);
		std::string failed = xb.add_text("partial");
		failed += xb.fail("server_error", "engine failed");
		const std::vector<SseFrame> ff =
			split_sse_frames(failed.substr(failed.rfind("event: response.failed")));
		const JsonValue *fr = ff.size() == 1u ? ff[0].data.find("response") : nullptr;
		const JsonValue *fe = fr ? fr->find("error") : nullptr;
		CHECK(fr && fe && ff[0].ok && json_str_is(fr->find("status"), "failed") &&
		              json_str_is(fe->find("code"), "server_error") &&
		              json_str_is(fe->find("message"), "engine failed"),
		      "response.failed carries the error: " + failed);
	}
	std::printf("[PASS] responses_builder (event grammar, merged items, usage, "
	            "incomplete/failed, envelopes)\n");
}

/* Posts body as a non-streamed and as a streamed request: the events must rebuild exactly the non-streamed response. */

} /* namespace cinder::serve_test */
