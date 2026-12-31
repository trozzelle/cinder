#include "server/serve/serve_adapter_helpers.h"
#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_anthropic_request_translation()
{
	std::string err;
	AnthropicParseResult r;
	const std::string user_hi = R"("messages":[{"role":"user","content":"hi"}])";

	/* The smallest request, and its defaults. */
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":16,)" + user_hi + "}", r, err) == 0,
	      err);
	CHECK(r.messages.size() == 1u && r.messages[0].role == "user" &&
	              r.messages[0].content == "hi",
	      "string content");
	CHECK(r.max_tokens == 16u && r.temperature < 0.0f && r.top_p < 0.0f && r.top_k < 0 &&
	              !r.stream && !r.enable_thinking && r.stop_sequences.empty() &&
	              r.tools.empty() && r.tool_choice.mode == ToolChoiceMode::None &&
	              r.parallel_tool_calls,
	      "defaults: server sampling, no stream, no thinking, no tools");

	/* system: a string, or text blocks (extra block fields such as cache_control are ignored). */
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":1,"system":"Be brief.",)" + user_hi +
	                                  "}",
	                          r, err) == 0,
	      err);
	CHECK(r.messages.size() == 2u && r.messages[0].role == "system" &&
	              r.messages[0].content == "Be brief." && r.messages[1].role == "user",
	      "a string system prompt is the first message");
	CHECK(translate_anthropic(
		      R"({"model":"m","max_tokens":1,"system":[{"type":"text","text":"A","cache_control":{"type":"ephemeral"}},)"
		      R"({"type":"text","text":"B"}],"messages":[{"role":"user","content":[{"type":"text","text":"x"},)"
		      R"({"type":"text","text":"y"}]}]})",
		      r, err) == 0,
	      err);
	CHECK(r.messages.size() == 2u && r.messages[0].content == "A\n\nB" &&
	              r.messages[1].content == "x\n\ny",
	      "text blocks join with a blank line");
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":1,"system":"",)" + user_hi + "}", r,
	                          err) == 0 &&
	              r.messages.size() == 1u,
	      "an empty system prompt adds no message");

	/* Sampling controls, stop sequences, stream and thinking. */
	CHECK(translate_anthropic(
		      R"({"model":"m","max_tokens":9,"temperature":0.25,"top_p":0.5,"top_k":7,)"
		      R"("stop_sequences":["END","\n\n"],"stream":true,"metadata":{"user_id":"u"},)" +
			      user_hi + "}",
		      r, err) == 0,
	      err);
	CHECK(r.temperature == 0.25f && r.top_p == 0.5f && r.top_k == 7 && r.stream &&
	              r.stop_sequences.size() == 2u && r.stop_sequences[0] == "END" &&
	              r.stop_sequences[1] == "\n\n",
	      "sampling controls are carried over");
	for (const auto &[thinking, want] : std::vector<std::pair<std::string, bool>>{
		     {R"({"type":"enabled","budget_tokens":2048})", true},
		     {R"({"type":"enabled"})", true},
		     {R"({"type":"adaptive"})", true},
		     {R"({"type":"disabled"})", false}}) {
		CHECK(translate_anthropic(R"({"model":"m","max_tokens":1,"thinking":)" + thinking +
		                                  "," + user_hi + "}",
		                          r, err) == 0,
		      thinking + ": " + err);
		CHECK(r.enable_thinking == want, "thinking " + thinking);
	}
	CHECK(translate_anthropic(
		      R"({"model":"m","max_tokens":1,"temperature":null,"top_k":null,"thinking":null,)" +
			      user_hi + "}",
		      r, err) == 0 &&
	              r.temperature < 0.0f && r.top_k < 0 && !r.enable_thinking,
	      "JSON nulls count as absent");
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":9000000000000,)" + user_hi + "}", r,
	                          err) == 0 &&
	              r.max_tokens == static_cast<uint32_t>(std::numeric_limits<int32_t>::max()),
	      "an enormous max_tokens is clamped (the context limit ends generation first)");

	/* An assistant turn: thinking + text + tool_use blocks become one assistant message. */
	CHECK(translate_anthropic(
		      R"({"model":"m","max_tokens":1,"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":[)"
		      R"({"type":"thinking","thinking":"Need a tool.","signature":"sig"},{"type":"redacted_thinking","data":"zzz"},)"
		      R"({"type":"text","text":"Checking."},{"type":"tool_use","id":"toolu_a","name":"get_weather","input":{"city":"Rome","unit":"C"}},)"
		      R"({"type":"tool_use","id":"toolu_b","name":"get_time","input":{}}]},{"role":"user","content":"ok?"}]})",
		      r, err) == 0,
	      err);
	CHECK(r.messages.size() == 3u && r.messages[1].role == "assistant" &&
	              r.messages[1].content == "Checking." &&
	              r.messages[1].reasoning_content == "Need a tool." &&
	              r.messages[1].tool_calls.size() == 2u,
	      "assistant blocks fold into one message (redacted thinking is dropped)");
	CHECK(r.messages[1].tool_calls[0].id == "toolu_a" &&
	              r.messages[1].tool_calls[0].name == "get_weather" &&
	              r.messages[1].tool_calls[0].arguments == R"({"city":"Rome","unit":"C"})" &&
	              r.messages[1].tool_calls[1].id == "toolu_b" &&
	              r.messages[1].tool_calls[1].arguments == "{}",
	      "tool_use input becomes the call arguments in the client's key order");

	/* A user turn: tool_result blocks come out as tool messages, then the remaining text as a user message. */
	CHECK(translate_anthropic(
		      R"({"model":"m","max_tokens":1,"messages":[{"role":"user","content":"Go."},{"role":"assistant","content":[)"
		      R"({"type":"tool_use","id":"toolu_a","name":"get_weather","input":{}},{"type":"tool_use","id":"toolu_b","name":"get_time","input":{}}]},)"
		      R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a","content":"21 C"},)"
		      R"({"type":"tool_result","tool_use_id":"toolu_b","is_error":true,"content":[{"type":"text","text":"line1"},{"type":"text","text":"line2"}]},)"
		      R"({"type":"text","text":"Thanks."}]}]})",
		      r, err) == 0,
	      err);
	CHECK(r.messages.size() == 5u && r.messages[2].role == "tool" &&
	              r.messages[2].tool_call_id == "toolu_a" && r.messages[2].content == "21 C" &&
	              r.messages[3].role == "tool" && r.messages[3].tool_call_id == "toolu_b" &&
	              r.messages[3].content == "line1\n\nline2" && r.messages[4].role == "user" &&
	              r.messages[4].content == "Thanks.",
	      "tool_result blocks precede the user text");
	CHECK(translate_anthropic(
		      R"({"model":"m","max_tokens":1,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":""}]}]})",
		      r, err) == 0 &&
	              r.messages.size() == 1u && r.messages[0].role == "tool",
	      "a lone tool_result is a single tool message");

	/* tools -> engine tools and the chat-template `tools` array; tool_choice mapping. */
	const std::string with_tools =
		R"({"model":"m","max_tokens":1,)" + user_hi + R"(,"tools":)" + kAnthropicTools;
	CHECK(translate_anthropic(with_tools + "}", r, err) == 0, err);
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
	      "chat_tools is the OpenAI tools array the chat templates render: " +
	              json_dumps_python(r.chat_tools));
	struct ChoiceCase {
		const char *json;
		ToolChoiceMode mode;
		const char *name;
		bool parallel;
	};
	for (const ChoiceCase &c :
	     {ChoiceCase{R"({"type":"auto"})", ToolChoiceMode::Auto, "", true},
	      ChoiceCase{R"({"type":"auto","disable_parallel_tool_use":true})",
	                 ToolChoiceMode::Auto, "", false},
	      ChoiceCase{R"({"type":"any"})", ToolChoiceMode::Required, "", true},
	      ChoiceCase{R"({"type":"any","disable_parallel_tool_use":true})",
	                 ToolChoiceMode::Required, "", false},
	      ChoiceCase{R"({"type":"none"})", ToolChoiceMode::None, "", true},
	      ChoiceCase{R"({"type":"tool","name":"get_time"})", ToolChoiceMode::Function,
	                 "get_time", true},
	      ChoiceCase{R"({"type":"tool","name":"get_time","disable_parallel_tool_use":true})",
	                 ToolChoiceMode::Function, "get_time", false}}) {
		CHECK(translate_anthropic(with_tools + R"(,"tool_choice":)" + c.json + "}", r,
		                          err) == 0,
		      std::string(c.json) + ": " + err);
		CHECK(r.tool_choice.mode == c.mode && r.tool_choice.name == c.name &&
		              r.parallel_tool_calls == c.parallel,
		      std::string("tool_choice ") + c.json);
	}
	CHECK(translate_anthropic(R"({"model":"m","max_tokens":1,)" + user_hi +
	                                  R"(,"tool_choice":{"type":"auto"}})",
	                          r, err) == 0 &&
	              r.tool_choice.mode == ToolChoiceMode::None,
	      "tool_choice auto without tools is no tool use");

	/* Rejections: every one is -EINVAL and the message names the offending field. */
	auto with = [&](const std::string &extra) {
		return R"({"model":"m","max_tokens":16,)" + user_hi + "," + extra + "}";
	};
	auto msgs = [&](const std::string &messages) {
		return R"({"model":"m","max_tokens":16,"messages":)" + messages + "}";
	};
	const std::string tool_def_ok = R"({"name":"f","input_schema":{"type":"object"}})";
	struct Bad {
		std::string name, body, needle;
	};
	const std::vector<Bad> bad = {
		{"body is not an object", "[1]", "JSON object"},
		{"missing model", R"({"max_tokens":16,)" + user_hi + "}", "model"},
		{"model is a number", R"({"model":5,"max_tokens":16,)" + user_hi + "}", "model"},
		{"missing max_tokens", R"({"model":"m",)" + user_hi + "}", "max_tokens"},
		{"max_tokens 0", R"({"model":"m","max_tokens":0,)" + user_hi + "}", "max_tokens"},
		{"max_tokens negative", R"({"model":"m","max_tokens":-3,)" + user_hi + "}",
	         "max_tokens"},
		{"max_tokens string", R"({"model":"m","max_tokens":"16",)" + user_hi + "}",
	         "max_tokens"},
		{"max_tokens fraction", R"({"model":"m","max_tokens":1.5,)" + user_hi + "}",
	         "max_tokens"},
		{"missing messages", R"({"model":"m","max_tokens":16})", "messages"},
		{"empty messages", msgs("[]"), "messages"},
		{"messages is a string", msgs(R"("hi")"), "messages"},
		{"message is a number", msgs("[1]"), "messages[0]"},
		{"system role in messages", msgs(R"([{"role":"system","content":"x"}])"), "role"},
		{"missing role", msgs(R"([{"content":"x"}])"), "role"},
		{"role is a number", msgs(R"([{"role":5,"content":"x"}])"), "role"},
		{"missing content", msgs(R"([{"role":"user"}])"), "content"},
		{"content is a number", msgs(R"([{"role":"user","content":5}])"), "content"},
		{"image block",
	         msgs(R"([{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]}])"),
	         "image"},
		{"document block",
	         msgs(R"([{"role":"user","content":[{"type":"document","source":{"type":"text","media_type":"text/plain","data":"x"}}]}])"),
	         "document"},
		{"unknown block type", msgs(R"([{"role":"user","content":[{"type":"video"}]}])"),
	         "video"},
		{"block without type", msgs(R"([{"role":"user","content":[{"text":"x"}]}])"),
	         "type"},
		{"block is a string", msgs(R"([{"role":"user","content":["x"]}])"),
	         "messages[0].content[0]"},
		{"text block without text",
	         msgs(R"([{"role":"user","content":[{"type":"text"}]}])"), "text"},
		{"tool_use in a user message",
	         msgs(R"([{"role":"user","content":[{"type":"tool_use","id":"a","name":"f","input":{}}]}])"),
	         "tool_use"},
		{"tool_result in an assistant message",
	         msgs(R"([{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"tool_result","tool_use_id":"a","content":"x"}]},{"role":"user","content":"y"}])"),
	         "tool_result"},
		{"tool_use without id",
	         msgs(R"([{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"tool_use","name":"f","input":{}}]},{"role":"user","content":"y"}])"),
	         "id"},
		{"tool_use without name",
	         msgs(R"([{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"tool_use","id":"a","input":{}}]},{"role":"user","content":"y"}])"),
	         "name"},
		{"tool_use input is an array",
	         msgs(R"([{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"f","input":[]}]},{"role":"user","content":"y"}])"),
	         "input"},
		{"tool_result without tool_use_id",
	         msgs(R"([{"role":"user","content":[{"type":"tool_result","content":"x"}]}])"),
	         "tool_use_id"},
		{"image inside a tool_result",
	         msgs(R"([{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":[{"type":"image","source":{}}]}]}])"),
	         "image"},
		{"assistant message last (prefill)",
	         msgs(R"([{"role":"user","content":"x"},{"role":"assistant","content":"The answer is"}])"),
	         "prefill"},
		{"system is a number", with(R"("system":5)"), "system"},
		{"system block is an image", with(R"("system":[{"type":"image"}])"), "system"},
		{"tools is an object", with(R"("tools":{})"), "tools"},
		{"tool is a string", with(R"("tools":["f"])"), "tools[0]"},
		{"server tool", with(R"("tools":[{"type":"bash_20250124","name":"bash"}])"),
	         "bash_20250124"},
		{"tool without name", with(R"("tools":[{"input_schema":{"type":"object"}}])"),
	         "name"},
		{"tool with a bad name",
	         with(R"("tools":[{"name":"bad name","input_schema":{"type":"object"}}])"), "name"},
		{"duplicate tool", with(R"("tools":[)" + tool_def_ok + "," + tool_def_ok + "]"),
	         "duplicate"},
		{"tool without input_schema", with(R"("tools":[{"name":"f"}])"), "input_schema"},
		{"input_schema is a string", with(R"("tools":[{"name":"f","input_schema":"x"}])"),
	         "input_schema"},
		{"tool description is a number",
	         with(R"("tools":[{"name":"f","description":5,"input_schema":{"type":"object"}}])"),
	         "description"},
		{"tool_choice is a string",
	         with(R"("tools":[)" + tool_def_ok + R"(],"tool_choice":"auto")"), "tool_choice"},
		{"unknown tool_choice type",
	         with(R"("tools":[)" + tool_def_ok + R"(],"tool_choice":{"type":"sometimes"})"),
	         "tool_choice"},
		{"tool_choice tool without name",
	         with(R"("tools":[)" + tool_def_ok + R"(],"tool_choice":{"type":"tool"})"),
	         "tool_choice"},
		{"tool_choice names an unknown tool",
	         with(R"("tools":[)" + tool_def_ok +
	              R"(],"tool_choice":{"type":"tool","name":"g"})"),
	         "'g'"},
		{"tool_choice any without tools", with(R"("tool_choice":{"type":"any"})"),
	         "tool_choice"},
		{"disable_parallel_tool_use is a string",
	         with(R"("tools":[)" + tool_def_ok +
	              R"(],"tool_choice":{"type":"auto","disable_parallel_tool_use":"yes"})"),
	         "disable_parallel_tool_use"},
		{"temperature is a string", with(R"("temperature":"hot")"), "temperature"},
		{"temperature negative", with(R"("temperature":-0.1)"), "temperature"},
		{"temperature too high", with(R"("temperature":2.5)"), "temperature"},
		{"top_p too high", with(R"("top_p":1.5)"), "top_p"},
		{"top_p is a string", with(R"("top_p":"x")"), "top_p"},
		{"top_k negative", with(R"("top_k":-1)"), "top_k"},
		{"top_k fraction", with(R"("top_k":1.5)"), "top_k"},
		{"top_k is a string", with(R"("top_k":"5")"), "top_k"},
		{"stop_sequences is a string", with(R"("stop_sequences":"x")"), "stop_sequences"},
		{"stop_sequences entry is a number", with(R"("stop_sequences":[5])"),
	         "stop_sequences"},
		{"stop_sequences entry is empty", with(R"("stop_sequences":[""])"),
	         "stop_sequences"},
		{"too many stop_sequences",
	         with(R"("stop_sequences":["a","b","c","d","e","f","g","h","i"])"),
	         "stop_sequences"},
		{"stream is a string", with(R"("stream":"yes")"), "stream"},
		{"thinking is a string", with(R"("thinking":"on")"), "thinking"},
		{"unknown thinking type", with(R"("thinking":{"type":"sometimes"})"), "thinking"},
		{"budget_tokens is a string",
	         with(R"("thinking":{"type":"enabled","budget_tokens":"lots"})"), "budget_tokens"},
	};
	for (const Bad &b : bad) {
		AnthropicParseResult br;
		std::string berr;
		const int rc = translate_anthropic(b.body, br, berr);
		CHECK(rc == -EINVAL,
		      "rejected with -EINVAL (" + b.name + "), got " + std::to_string(rc));
		CHECK(berr.find(b.needle) != std::string::npos,
		      "error for '" + b.name + "' names '" + b.needle + "': " + berr);
	}
	std::printf("[PASS] anthropic_request_translation (defaults, system, content blocks, "
	            "tools, tool_choice, %zu rejected requests)\n",
	            bad.size());
}

void test_anthropic_message_builder()
{
	/* Wire envelopes. */
	{
		const JsonValue e = [] {
			JsonValue j;
			json_parse(format_anthropic_error("invalid_request_error",
			                                  "max_tokens: Field required \"x\""),
			           j);
			return j;
		}();
		const JsonValue *inner = e.find("error");
		CHECK(e.is_object() && e.as_object().size() == 2u &&
		              json_str_is(e.find("type"), "error") && inner && inner->is_object() &&
		              json_str_is(inner->find("type"), "invalid_request_error") &&
		              json_str_is(inner->find("message"),
		                          "max_tokens: Field required \"x\""),
		      "error envelope: " + json_stringify(e));
		CHECK(std::string(anthropic_error_type_for_status(400)) ==
		                      "invalid_request_error" &&
		              std::string(anthropic_error_type_for_status(404)) ==
		                      "not_found_error" &&
		              std::string(anthropic_error_type_for_status(413)) ==
		                      "request_too_large" &&
		              std::string(anthropic_error_type_for_status(503)) ==
		                      "overloaded_error" &&
		              std::string(anthropic_error_type_for_status(500)) == "api_error",
		      "error type per HTTP status");
		const std::string a = make_anthropic_message_id(), b = make_anthropic_message_id();
		const std::string t = make_anthropic_tool_use_id();
		auto hex24 = [](const std::string &s, const char *prefix) {
			const size_t n = std::strlen(prefix);
			return s.rfind(prefix, 0u) == 0u && s.size() == n + 24u &&
			       s.find_first_not_of("0123456789abcdef", n) == std::string::npos;
		};
		CHECK(hex24(a, "msg_") && hex24(t, "toolu_") && a != b,
		      "ids: msg_/toolu_ + 24 hex, unique: " + a + " " + t);
	}
	/* stop_reason and the usage split. */
	CHECK(std::string(anthropic_stop_reason(true, false, false)) == "max_tokens" &&
	              std::string(anthropic_stop_reason(true, false, true)) == "max_tokens" &&
	              std::string(anthropic_stop_reason(false, true, false)) == "stop_sequence" &&
	              std::string(anthropic_stop_reason(false, true, true)) == "tool_use" &&
	              std::string(anthropic_stop_reason(false, false, true)) == "tool_use" &&
	              std::string(anthropic_stop_reason(false, false, false)) == "end_turn",
	      "stop_reason precedence: max_tokens, tool_use, stop_sequence, end_turn");
	{
		const AnthropicUsage u = anthropic_usage(100u, 40u, 0u, 7u);
		CHECK(u.input_tokens == 60u && u.cache_read_input_tokens == 40u &&
		              u.output_tokens == 7u && u.cache_creation_input_tokens == 0u,
		      "input excludes cache reads");
		const AnthropicUsage c = anthropic_usage(10u, 50u, 0u, 1u);
		CHECK(c.input_tokens == 0u && c.cache_read_input_tokens == 10u,
		      "cache reads are clamped to the prompt");
		const AnthropicUsage w = anthropic_usage(100u, 0u, 64u, 3u);
		CHECK(w.input_tokens == 36u && w.cache_read_input_tokens == 0u &&
		              w.cache_creation_input_tokens == 64u && w.output_tokens == 3u,
		      "cache creations are split out of the input");
		const AnthropicUsage m = anthropic_usage(100u, 40u, 90u, 3u);
		CHECK(m.cache_read_input_tokens == 40u && m.cache_creation_input_tokens == 60u &&
		              m.input_tokens == 0u,
		      "cache creations are clamped to what the cache reads left of the prompt");
		for (uint32_t prompt : {0u, 1u, 17u, 100u}) {
			for (uint32_t read : {0u, 5u, 200u}) {
				for (uint32_t made : {0u, 9u, 300u}) {
					const AnthropicUsage x =
						anthropic_usage(prompt, read, made, 1u);
					CHECK(x.input_tokens + x.cache_read_input_tokens +
					                      x.cache_creation_input_tokens ==
					              prompt,
					      "input + cache_read + cache_creation == "
					      "prompt_tokens");
				}
			}
		}
	}

	/* A streamed message with every block kind, a repeated kind and an empty piece. */
	AnthropicUsage usage;
	usage.input_tokens = 30u;
	usage.cache_read_input_tokens = 12u;
	usage.output_tokens = 9u;
	AnthropicMessageBuilder sb("msg_test", "test-model", /*stream=*/true,
	                           /*prompt_tokens=*/42u);
	std::string sse;
	sse += sb.add_thinking("let me ");
	sse += sb.add_thinking("think");
	sse += sb.add_text("Hel");
	sse += sb.add_text("lo");
	sse += sb.add_text("");
	sse += sb.add_tool_use("toolu_1", "get_weather", R"({"city": "Paris"})");
	sse += sb.add_tool_use("toolu_2", "get_time", "{}");
	sse += sb.add_text("bye");
	sse += sb.finish("tool_use", "", usage);
	const AnthropicStream st = read_anthropic_payload(sse);
	CHECK(st.error.empty(), "event grammar: " + st.error);
	const std::vector<std::string> want_events = {
		"message_start",       "content_block_start", "content_block_delta",
		"content_block_delta", "content_block_stop",  "content_block_start",
		"content_block_delta", "content_block_delta", "content_block_stop",
		"content_block_start", "content_block_delta", "content_block_stop",
		"content_block_start", "content_block_delta", "content_block_stop",
		"content_block_start", "content_block_delta", "content_block_stop",
		"message_delta",       "message_stop"};
	CHECK(st.events == want_events, "event sequence");
	CHECK(json_stringify(st.content) ==
	              R"([{"signature":"","thinking":"let me think","type":"thinking"},{"text":"Hello","type":"text"},)"
	              R"({"id":"toolu_1","input":{"city":"Paris"},"name":"get_weather","type":"tool_use"},)"
	              R"({"id":"toolu_2","input":{},"name":"get_time","type":"tool_use"},{"text":"bye","type":"text"}])",
	      "rebuilt content: " + json_stringify(st.content));
	CHECK(st.stop_reason == "tool_use" && st.stop_sequence.is_null(),
	      "message_delta stop_reason / stop_sequence");
	CHECK(json_int_or(st.delta_usage.find("input_tokens")) == 30 &&
	              json_int_or(st.delta_usage.find("cache_read_input_tokens")) == 12 &&
	              json_int_or(st.delta_usage.find("cache_creation_input_tokens")) == 0 &&
	              json_int_or(st.delta_usage.find("output_tokens")) == 9,
	      "message_delta carries the final usage: " + json_stringify(st.delta_usage));
	{
		const JsonValue *m = st.message_start.find("message");
		const JsonValue *u = m ? m->find("usage") : nullptr;
		CHECK(m && u && json_str_is(m->find("id"), "msg_test") &&
		              json_str_is(m->find("model"), "test-model") &&
		              json_str_is(m->find("role"), "assistant") &&
		              json_str_is(m->find("type"), "message") && m->find("content") &&
		              m->find("content")->is_array() &&
		              m->find("content")->as_array().empty() && m->find("stop_reason") &&
		              m->find("stop_reason")->is_null() && m->find("stop_sequence") &&
		              m->find("stop_sequence")->is_null() &&
		              json_int_or(u->find("input_tokens")) == 42,
		      "message_start: " + json_stringify(st.message_start));
		/* Block starts open empty; tool_use input is streamed only as input_json_delta. */
		const JsonValue *start0 = st.frames[1].find("content_block"),
				*start2 = st.frames[9].find("content_block");
		CHECK(start0 && json_str_is(start0->find("type"), "thinking") &&
		              json_str_is(start0->find("thinking"), "") && start2 &&
		              json_str_is(start2->find("type"), "tool_use") &&
		              json_str_is(start2->find("id"), "toolu_1") &&
		              json_str_is(start2->find("name"), "get_weather") &&
		              start2->find("input") && start2->find("input")->is_object() &&
		              start2->find("input")->as_object().empty(),
		      "content_block_start frames");
	}
	/* The non-streamed message is the same content in one object. */
	{
		AnthropicMessageBuilder nb("msg_test", "test-model", /*stream=*/false, 42u);
		std::string none;
		none += nb.add_thinking("let me ");
		none += nb.add_thinking("think");
		none += nb.add_text("Hel");
		none += nb.add_text("lo");
		none += nb.add_tool_use("toolu_1", "get_weather", R"({"city": "Paris"})");
		none += nb.add_tool_use("toolu_2", "get_time", "{}");
		none += nb.add_text("bye");
		none += nb.finish("tool_use", "", usage);
		CHECK(none.empty(), "a non-streaming builder produces no frames");
		CHECK(nb.blocks().size() == 5u, "blocks are merged by kind");
		JsonValue msg;
		CHECK(json_parse(format_anthropic_message_response("msg_test", "test-model",
		                                                   nb.blocks(), "tool_use", "",
		                                                   usage),
		                 msg) == 0 &&
		              msg.is_object(),
		      "message JSON parses");
		CHECK(json_stringify(*msg.find("content")) == json_stringify(st.content),
		      "same content as the streamed message");
		CHECK(json_str_is(msg.find("type"), "message") &&
		              json_str_is(msg.find("role"), "assistant") &&
		              json_str_is(msg.find("id"), "msg_test") &&
		              json_str_is(msg.find("model"), "test-model") &&
		              json_str_is(msg.find("stop_reason"), "tool_use") &&
		              msg.find("stop_sequence") && msg.find("stop_sequence")->is_null(),
		      "message envelope: " + json_stringify(msg));
		const JsonValue *u = msg.find("usage");
		CHECK(u && json_int_or(u->find("input_tokens")) == 30 &&
		              json_int_or(u->find("output_tokens")) == 9 &&
		              json_int_or(u->find("cache_read_input_tokens")) == 12 &&
		              json_int_or(u->find("cache_creation_input_tokens")) == 0,
		      "message usage");
		JsonValue stopped;
		CHECK(json_parse(format_anthropic_message_response("m", "x", {}, "stop_sequence",
		                                                   "END", usage),
		                 stopped) == 0 &&
		              json_str_is(stopped.find("stop_sequence"), "END") &&
		              stopped.find("content")->as_array().empty(),
		      "stop_sequence is reported verbatim; no blocks is an empty content array");
	}
	/*
	 * A call whose arguments are not a JSON object (an unconstrained Hermes call may carry any string) has an empty
	 * input; an object keeps its key order and is written compactly. Streamed or not the input is the same, so a
	 * strict stream consumer can always parse the input_json_delta.
	 */
	{
		struct Args {
			const char *what, *input, *want;
		};
		const std::vector<Args> cases = {
			{"empty text", "", "{}"},
			{"plain text", "Paris", "{}"},
			{"an array", "[1]", "{}"},
			{"null", "null", "{}"},
			{"a JSON string", "\"{}\"", "{}"},
			{"a truncated object", "{\"city\":", "{}"},
			{"a spaced object", "{ \"b\": 1,\n  \"a\": [1, 2] }",
		         "{\"b\":1,\"a\":[1,2]}"},
		};
		for (const Args &c : cases) {
			AnthropicMessageBuilder xs("msg_x", "m", /*stream=*/true, 1u),
				xn("msg_x", "m", /*stream=*/false, 1u);
			std::string frames = xs.add_tool_use("toolu_1", "f", c.input);
			frames += xs.finish("tool_use", "", usage);
			(void)xn.add_tool_use("toolu_1", "f", c.input);
			const AnthropicStream s = read_anthropic_payload(frames);
			const JsonValue *delta =
				s.frames.size() > 2u ? s.frames[2].find("delta") : nullptr;
			const JsonValue *part = delta ? delta->find("partial_json") : nullptr;
			CHECK(s.error.empty() && part && part->is_string() &&
			              part->as_string() == c.want,
			      std::string("input_json_delta for ") + c.what + ": " + s.error + " " +
			              (part && part->is_string() ? part->as_string()
			                                         : std::string("<none>")));
			JsonValue msg;
			CHECK(json_parse(format_anthropic_message_response(
						 "msg_x", "m", xn.blocks(), "tool_use", "", usage),
			                 msg) == 0 &&
			              msg.is_object() &&
			              json_stringify(*msg.find("content")) ==
			                      json_stringify(s.content),
			      std::string("the same input without streaming for ") + c.what);
		}
	}
	/* No blocks at all: the message still opens and ends; an error event is a bare frame. */
	{
		AnthropicMessageBuilder eb("msg_e", "m", /*stream=*/true, 5u);
		const AnthropicStream es = read_anthropic_payload(eb.finish("end_turn", "", usage));
		const std::vector<std::string> empty_events = {"message_start", "message_delta",
		                                               "message_stop"};
		CHECK(es.error.empty() && es.events == empty_events &&
		              es.content.as_array().empty() && es.stop_reason == "end_turn",
		      "empty message: " + es.error);
		AnthropicMessageBuilder xb("msg_x", "m", true, 5u);
		(void)xb.add_text("partial");
		const std::vector<SseFrame> ef =
			split_sse_frames(xb.error("api_error", "engine failed"));
		CHECK(ef.size() == 1u && ef[0].ok && ef[0].event == "error" &&
		              ef[0].data.find("error") &&
		              json_str_is(ef[0].data.find("error")->find("type"), "api_error") &&
		              json_str_is(ef[0].data.find("error")->find("message"),
		                          "engine failed"),
		      "error event");
	}
	std::printf("[PASS] anthropic_message_builder (event grammar, merged blocks, usage, stop "
	            "reasons, envelopes)\n");
}

/*
 * A tiny Qwen3 whose greedy output is a fixed token script, whatever the prompt: every attention / MLP weight is
 * zero, so the hidden state of a position is the embedding of its token, and lm_head sends the embedding of each
 * token of the chain  "\n" (the last prompt token of a chat turn) -> script[0] -> ... -> script[n-1] -> <|im_end|>
 * to the next one. Script tokens must be distinct vocabulary pieces: single characters, added tokens such as
 * "<think>", or extra pieces (multi-character tokens the model can emit but the tokenizer never produces from
 * text). A grammar mask overrides the script, so scripted models serve unconstrained requests.
 */

} /* namespace cinder::serve_test */
