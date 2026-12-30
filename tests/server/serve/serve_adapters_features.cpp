#include "server/serve/serve_adapter_helpers.h"
#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <netinet/in.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

namespace
{

const std::vector<std::string> kThinkScript = {"<think>", "a",        "b", "c", "d",
                                               "e",       "</think>", "h", "i"};

std::string reasoning_of(const std::string &resp)
{
	const JsonValue j = parse_resp_json(resp);
	const JsonValue *ch = first_choice(j);
	const JsonValue *m = ch ? ch->find("message") : nullptr;
	const JsonValue *r = m ? m->find("reasoning_content") : nullptr;
	return (r && r->is_string()) ? r->as_string() : std::string("<none>");
}

} /* namespace */

void test_serve_thinking_budget_and_samplers(const fs::path &tmp_root)
{
	ScriptedServer s;
	ServerOptions so = constrained_server_opts(tmp_root / "script_budget", "scripted-budget");
	CHECK(create_scripted_qwen3_dir(tmp_root / "script_budget", kThinkScript, {}),
	      "scripted model");
	so.thinking_token_budget = 2; /* the server default: two reasoning tokens */
	std::string err;
	CHECK(s.srv.start(so, &err) == 0 && s.srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = s.srv.bound_port();
	auto chat = [&](const std::string &extra) {
		return post_chat(
			port,
			R"({"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":14,"temperature":0)" +
				extra + "}");
	};

	/* The three sources, by precedence: explicit budget > reasoning_effort > --thinking-token-budget. */
	CHECK(reasoning_of(chat("")) == "ab", "server default budget (2): " + http_body(chat("")));
	CHECK(reasoning_of(chat(R"(,"thinking_token_budget":4)")) == "abcd",
	      "thinking_token_budget overrides the server default");
	CHECK(reasoning_of(chat(R"(,"thinking_token_budget":1,"reasoning_effort":"high")")) == "a",
	      "explicit budget beats reasoning_effort");
	CHECK(reasoning_of(chat(R"(,"reasoning_effort":"high")")) == "abcde",
	      "reasoning_effort high (16384) beats the server default");
	CHECK(reasoning_of(chat(R"(,"thinking_token_budget":-1)")) == "ab",
	      "-1 means no explicit budget: the server default applies");
	CHECK(reasoning_of(chat(R"(,"thinking_token_budget":0)")).find("a") == std::string::npos,
	      "budget 0 closes the block at once");
	{
		/* effort none: thinking off, <think> forbidden, the output carries no reasoning and no <think>. */
		const std::string r = chat(R"(,"reasoning_effort":"none")");
		const JsonValue j = parse_resp_json(r);
		CHECK(r.find("200 OK") != std::string::npos &&
		              first_content(j).find("<think>") == std::string::npos &&
		              reasoning_of(r) == "<none>",
		      "reasoning_effort none forbids <think>: " + http_body(r));
	}
	/* Streaming obeys the same budget. */
	{
		const std::string raw = post_chat(
			port,
			R"({"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":14,)"
			R"("temperature":0,"stream":true,"thinking_token_budget":3})");
		std::string reasoning;
		for (const JsonValue &c : sse_data_chunks(dechunked_body(raw))) {
			const JsonValue *ch = first_choice(c);
			const JsonValue *d = ch ? ch->find("delta") : nullptr;
			const JsonValue *r = d ? d->find("reasoning_content") : nullptr;
			if (r && r->is_string())
				reasoning += r->as_string();
		}
		CHECK(reasoning == "abc", "streamed reasoning is capped too: " + reasoning);
	}
	/* Anthropic thinking.budget_tokens, OpenAI Responses reasoning.effort. */
	{
		const std::string head =
			R"({"model":"m","max_tokens":14,"temperature":0,"messages":[{"role":"user","content":"hello"}],"thinking":{"type":"enabled","budget_tokens":)";
		const JsonValue a = parse_resp_json(post_messages(port, head + "3}}"));
		const JsonValue *blk = a.is_object() ? a.find("content") : nullptr;
		CHECK(blk && blk->is_array() && !blk->as_array().empty() &&
		              json_str_is(blk->as_array()[0].find("type"), "thinking") &&
		              json_str_is(blk->as_array()[0].find("thinking"), "abc"),
		      "anthropic budget_tokens 3: " + json_stringify(a));
		const JsonValue b = parse_resp_json(post_messages(port, head + "5}}"));
		CHECK(json_str_is(b.find("content")->as_array()[0].find("thinking"), "abcde"),
		      "anthropic budget_tokens 5: " + json_stringify(b));
		const std::string rh =
			R"({"model":"m","max_output_tokens":14,"temperature":0,"input":"hello","reasoning":{"effort":")";
		const JsonValue lo =
			parse_resp_json(post_path(port, "/v1/responses", rh + R"(high"}})"));
		const JsonValue *o = lo.is_object() ? lo.find("output") : nullptr;
		CHECK(o && !o->as_array().empty() &&
		              o->as_array()[0].find("content")->as_array()[0].find("text") &&
		              json_str_is(
				      o->as_array()[0].find("content")->as_array()[0].find("text"),
				      "abcde"),
		      "responses effort high: " + json_stringify(lo));
		const JsonValue def = parse_resp_json(post_path(
			port, "/v1/responses",
			R"({"model":"m","max_output_tokens":14,"temperature":0,"input":"hello"})"));
		CHECK(json_str_is(
			      def.find("output")->as_array()[0].find("content")->as_array()[0].find(
				      "text"),
			      "ab"),
		      "responses default budget: " + json_stringify(def));
	}

	/* 400s for the new thinking and sampler fields, on every endpoint. */
	struct Case {
		const char *extra, *needle;
	};
	const std::vector<Case> cases = {
		{R"(,"reasoning_effort":"extreme")", "reasoning_effort"},
		{R"(,"reasoning_effort":3)", "reasoning_effort"},
		{R"(,"thinking_token_budget":-5)", "thinking_token_budget"},
		{R"(,"thinking_token_budget":"x")", "thinking_token_budget"},
		{R"(,"thinking_token_budget":1.5)", "thinking_token_budget"},
		{R"(,"min_p":1.5)", "min_p"},
		{R"(,"min_p":"x")", "min_p"},
		{R"(,"typical_p":0)", "typical_p"},
		{R"(,"typical_p":2)", "typical_p"},
		{R"(,"typical_p":-1)", "typical_p"},
		{R"(,"min_p":-1)", "min_p"},
		{R"(,"dry_base":0)", "dry_base"},
		{R"(,"xtc_threshold":-1)", "xtc_threshold"},
		{R"(,"repeat_penalty":0)", "repeat_penalty"},
		{R"(,"repeat_penalty":11)", "repeat_penalty"},
		{R"(,"repeat_last_n":5000)", "repeat_last_n"},
		{R"(,"repeat_last_n":-2)", "repeat_last_n"},
		{R"(,"xtc_probability":1.5)", "xtc_probability"},
		{R"(,"xtc_threshold":0.9)", "xtc_threshold"},
		{R"(,"dry_multiplier":-1)", "dry_multiplier"},
		{R"(,"dry_multiplier":11)", "dry_multiplier"},
		{R"(,"dry_base":0.5)", "dry_base"},
		{R"(,"dry_allowed_length":0)", "dry_allowed_length"},
		{R"(,"dry_allowed_length":2000)", "dry_allowed_length"},
		{R"(,"dry_penalty_last_n":9999)", "dry_penalty_last_n"},
		{R"(,"dry_sequence_breakers":"x")", "dry_sequence_breakers"},
		{R"(,"dry_sequence_breakers":[1])", "dry_sequence_breakers"},
		{R"(,"return_progress":"yes")", "return_progress"},
	};
	for (const Case &c : cases) {
		const std::string cr = chat(c.extra);
		CHECK(openai_error_ok(cr, 400, "invalid_request_error", c.needle),
		      std::string("chat ") + c.extra + ": " + cr.substr(0u, 300u));
		const std::string comp =
			post_path(port, "/v1/completions",
		                  std::string(R"({"model":"m","prompt":"abc","max_tokens":4)") +
		                          c.extra + "}");
		const bool chat_only = std::strstr(c.extra, "reasoning_effort") ||
		                       std::strstr(c.extra, "thinking_token_budget");
		if (!chat_only)
			CHECK(openai_error_ok(comp, 400, "invalid_request_error", c.needle),
			      std::string("completions ") + c.extra + ": " + comp.substr(0u, 300u));
		if (!chat_only && !std::strstr(c.extra, "return_progress")) {
			const std::string rr = post_path(
				port, "/v1/responses",
				std::string(R"({"model":"m","input":"hi","max_output_tokens":4)") +
					c.extra + "}");
			CHECK(openai_error_ok(rr, 400, "invalid_request_error", c.needle),
			      std::string("responses ") + c.extra + ": " + rr.substr(0u, 300u));
		}
	}
	CHECK(openai_error_ok(
		      post_path(port, "/v1/responses",
	                        R"({"model":"m","input":"hi","reasoning":{"effort":"extreme"}})"),
		      400, "invalid_request_error", "effort"),
	      "responses: unknown effort");
	for (const char *bad : {R"(,"min_p":2)", R"(,"repeat_penalty":0)", R"(,"min_p":"x")"}) {
		const std::string r = post_messages(
			port,
			std::string(
				R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}])") +
				bad + "}");
		CHECK(anthropic_error_ok(r, 400, "invalid_request_error",
		                         std::strstr(bad, "min_p") ? "min_p" : "repeat_penalty"),
		      std::string("messages ") + bad + ": " + r.substr(0u, 300u));
	}
	/* Valid values are served on every endpoint. */
	const std::string samplers =
		R"(,"min_p":0.05,"typical_p":0.95,"repeat_penalty":1.1,"repeat_last_n":16,"xtc_probability":0.1,"xtc_threshold":0.2,)"
		R"("dry_multiplier":0.5,"dry_base":1.5,"dry_allowed_length":3,"dry_penalty_last_n":32,"dry_sequence_breakers":["\n",":"])";
	CHECK(chat(samplers).find("200 OK") != std::string::npos,
	      "chat serves every sampler control: " + chat(samplers).substr(0u, 300u));
	CHECK(post_path(port, "/v1/completions",
	                R"({"model":"m","prompt":"abc","max_tokens":4)" + samplers + "}")
	                      .find("200 OK") != std::string::npos,
	      "completions serves every sampler control");
	CHECK(post_path(port, "/v1/responses",
	                R"({"model":"m","input":"hi","max_output_tokens":4)" + samplers + "}")
	                      .find("200 OK") != std::string::npos,
	      "responses serves every sampler control");
	CHECK(post_messages(
		      port,
		      R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}],"min_p":0.1,"repeat_penalty":1.1})")
	                      .find("200 OK") != std::string::npos,
	      "messages serves min_p / repeat_penalty");
	s.srv.stop();
	std::printf("[PASS] serve_thinking_budget_and_samplers (precedence, streaming, "
	            "anthropic/responses, 400 envelopes, valid samplers)\n");
}

void test_serve_cache_control_and_count_tokens(const fs::path &tmp_root)
{
	ScriptedServer s;
	CHECK(start_scripted_server(s, tmp_root / "script_cache", "scripted-cache", {"o", "k"}),
	      "scripted server");
	const uint16_t port = s.port;
	const std::string sys = std::string(160u, 'x');
	const std::string base =
		R"({"model":"m","max_tokens":8,"temperature":0,"system":[{"type":"text","text":")" +
		sys +
		R"(","cache_control":{"type":"ephemeral","ttl":"1h"}}],"messages":[{"role":"user","content":[{"type":"text","text":"hello",)"
		R"("cache_control":{"type":"ephemeral"}}]}]})";
	const JsonValue first = parse_resp_json(post_messages(port, base));
	const JsonValue second = parse_resp_json(post_messages(port, base));
	const JsonValue *u1 = first.find("usage"), *u2 = second.find("usage");
	CHECK(u1 && u2, "cache_control requests are served: " + json_stringify(first));
	if (u1 && u2) {
		auto sum = [](const JsonValue *u) {
			return json_int_or(u->find("input_tokens")) +
			       json_int_or(u->find("cache_read_input_tokens")) +
			       json_int_or(u->find("cache_creation_input_tokens"));
		};
		CHECK(sum(u1) == sum(u2) && sum(u1) > 160,
		      "input + cache_read + cache_creation == the prompt: " + json_stringify(*u1));
		CHECK(json_int_or(u1->find("cache_creation_input_tokens")) > 0 &&
		              json_int_or(u1->find("cache_read_input_tokens")) <
		                      json_int_or(u2->find("cache_read_input_tokens")),
		      "the first request creates the cache entry, the second reads it: " +
		              json_stringify(*u1) + " then " + json_stringify(*u2));
		/* The streamed message_start/message_delta carry the same split. */
		const AnthropicStream st = read_anthropic_stream(post_messages(
			port, base.substr(0u, base.size() - 1u) + R"(,"stream":true})"));
		const int64_t total =
			json_int_or(st.delta_usage.find("input_tokens")) +
			json_int_or(st.delta_usage.find("cache_read_input_tokens")) +
			json_int_or(st.delta_usage.find("cache_creation_input_tokens"));
		CHECK(st.error.empty() && total == sum(u1),
		      "streamed usage split: " + st.error + " " + json_stringify(st.delta_usage));
	}
	/* Unknown cache_control shapes are 400s in the Anthropic envelope; a null one is ignored. */
	for (const char *cc : {R"({"type":"persistent"})", R"({"type":"ephemeral","ttl":"2h"})",
	                       R"("x")", R"({})"}) {
		const std::string body =
			R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":)" +
			std::string(cc) + "}]}]}";
		CHECK(anthropic_error_ok(post_messages(port, body), 400, "invalid_request_error",
		                         "cache_control"),
		      std::string("messages rejects ") + cc);
		CHECK(anthropic_error_ok(post_path(port, "/v1/messages/count_tokens", body), 400,
		                         "invalid_request_error", "cache_control"),
		      std::string("count_tokens rejects ") + cc);
	}

	/* count_tokens: the prompt /v1/messages would feed the engine, no max_tokens needed. */
	auto count_req = [&](const std::string &body, const char *method = "POST",
	                     const char *extra = "") {
		return http_request(
			port, std::string(method) +
				      " /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\n"
				      "Content-Type: application/json\r\n" +
				      extra + "Content-Length: " + std::to_string(body.size()) +
				      "\r\n\r\n" + body);
	};
	const std::string cbody =
		R"({"model":"m","system":"Be brief.","messages":[{"role":"user","content":"hello"}]})";
	const std::string cr = count_req(cbody);
	const JsonValue cj = parse_resp_json(cr);
	CHECK(cr.find("200 OK") != std::string::npos &&
	              cr.find("application/json") != std::string::npos && cj.is_object() &&
	              cj.as_object().size() == 1u && json_int_or(cj.find("input_tokens")) > 0,
	      "count_tokens answers {input_tokens}: " + cr.substr(0u, 300u));
	const JsonValue mj = parse_resp_json(post_messages(
		port,
		R"({"model":"m","max_tokens":2,"temperature":0,"system":"Be brief.","messages":[{"role":"user","content":"hello"}]})"));
	const JsonValue *mu = mj.find("usage");
	CHECK(mu && json_int_or(cj.find("input_tokens")) ==
	                      json_int_or(mu->find("input_tokens")) +
	                              json_int_or(mu->find("cache_read_input_tokens")) +
	                              json_int_or(mu->find("cache_creation_input_tokens")),
	      "count_tokens == the prompt tokens /v1/messages reports: " + cr.substr(0u, 200u) +
	              " vs " + json_stringify(mj));
	const JsonValue cj2 = parse_resp_json(count_req(
		R"({"model":"m","max_tokens":3,"system":"Be brief.","messages":[{"role":"user","content":"hello"}]})"));
	CHECK(json_int_or(cj2.find("input_tokens")) == json_int_or(cj.find("input_tokens")),
	      "max_tokens is ignored");
	const JsonValue longer = parse_resp_json(count_req(
		R"({"model":"m","system":"Be brief.","messages":[{"role":"user","content":"hello hello hello hello"}]})"));
	CHECK(json_int_or(longer.find("input_tokens")) > json_int_or(cj.find("input_tokens")),
	      "a longer message counts more tokens");
	const JsonValue thinking_on = parse_resp_json(count_req(
		R"({"model":"m","thinking":{"type":"enabled"},"messages":[{"role":"user","content":"hello"}]})"));
	const JsonValue thinking_off = parse_resp_json(
		count_req(R"({"model":"m","messages":[{"role":"user","content":"hello"}]})"));
	CHECK(json_int_or(thinking_on.find("input_tokens")) > 0 &&
	              json_int_or(thinking_off.find("input_tokens")) > 0,
	      "thinking is rendered like on /v1/messages");
	const std::string tools_body = std::string(
		R"({"model":"m","messages":[{"role":"user","content":"Weather?"}],"tools":[{"name":"get_weather",)"
		R"("description":"d","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}]})");
	const JsonValue with_tools = parse_resp_json(count_req(tools_body));
	if (with_tools.find("input_tokens")) {
		const JsonValue plain = parse_resp_json(count_req(
			R"({"model":"m","messages":[{"role":"user","content":"Weather?"}]})"));
		CHECK(json_int_or(with_tools.find("input_tokens")) >
		              json_int_or(plain.find("input_tokens")),
		      "tool declarations are counted");
	}
	/* Errors use the Anthropic envelope: 400 / 405 / 401 / 403 / 413. */
	CHECK(anthropic_error_ok(count_req(R"({"messages":[{"role":"user","content":"hi"}]})"), 400,
	                         "invalid_request_error", "model"),
	      "count_tokens: model required");
	CHECK(anthropic_error_ok(count_req("not json"), 400, "invalid_request_error", ""),
	      "count_tokens: invalid JSON");
	CHECK(anthropic_error_ok(count_req("", "GET"), 405, "invalid_request_error",
	                         "method not allowed"),
	      "count_tokens: GET is 405");
	CHECK(anthropic_error_ok(http_request(port,
	                                      "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: "
	                                      "localhost\r\nContent-Length: 99999999\r\n\r\n"),
	                         413, "request_too_large", "Payload Too Large"),
	      "count_tokens: 413");
	CHECK(anthropic_error_ok(count_req(cbody, "POST", "Origin: https://evil.example\r\n"), 403,
	                         "permission_error", "origin"),
	      "count_tokens: 403 for a foreign origin");
	s.srv.stop();

	/* 401 with an API key, in the Anthropic envelope. */
	{
		ScriptedServer k;
		ServerOptions ko =
			constrained_server_opts(tmp_root / "script_cache_key", "scripted-key");
		CHECK(create_scripted_qwen3_dir(tmp_root / "script_cache_key", {"o", "k"}, {}),
		      "keyed scripted model");
		ko.api_key = "count-secret-key-01";
		std::string kerr;
		CHECK(k.srv.start(ko, &kerr) == 0 && k.srv.wait_ready(15000u, &kerr) == 0, kerr);
		const std::string body =
			R"({"model":"m","messages":[{"role":"user","content":"hi"}]})";
		const std::string head = "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: "
					 "localhost\r\nContent-Type: application/json\r\n";
		const std::string tail =
			"Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
		CHECK(anthropic_error_ok(http_request(k.srv.bound_port(), head + tail), 401,
		                         "authentication_error", "API key"),
		      "count_tokens: 401");
		const std::string ok = http_request(
			k.srv.bound_port(), head + "x-api-key: count-secret-key-01\r\n" + tail);
		CHECK(ok.find("200 OK") != std::string::npos &&
		              json_int_or(parse_resp_json(ok).find("input_tokens")) > 0,
		      "count_tokens: authorized");
		k.srv.stop();
	}
	std::printf("[PASS] serve_cache_control_and_count_tokens (cache accounting, cache_control "
	            "400s, count_tokens == prompt, error envelopes)\n");
}

void test_serve_keepalive_and_progress(const fs::path &q3_dir)
{
	/* A forced tool call whose free-text argument never closes: it keeps the only slot busy for 1500 tokens. */
	const std::string hold_body =
		R"({"model":"m","max_tokens":1500,"temperature":0,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"x"}],)"
		R"("tools":[{"name":"echo","input_schema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}]})";
	ServerOptions so = constrained_server_opts(q3_dir, "q3-keepalive");
	so.sse_keepalive_ms = 30u;
	so.max_queue = 16u;
	so.engine.max_batch_size = 1u; /* one request at a time: the rest wait in the queue */
	so.engine.prefill_chunk = 4u;
	so.engine.prefix_cache_slots = 8u;
	so.engine.max_tokens = 16u;
	so.reasoning_format = ReasoningFormat::None;
	CinderServer srv;
	std::string err;
	CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = srv.bound_port();

	/* 1. Keep-alives while queued: one long request occupies the only slot, one streamed request per protocol waits. */
	{
		std::string hold_resp;
		std::thread holder([&]() { hold_resp = post_messages(port, hold_body); });
		usleep(150 * 1000);
		struct Waiter {
			const char *path;
			std::string body, reply;
		};
		std::vector<Waiter> waiters = {
			{"/v1/chat/completions",
		         R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":3,"temperature":0,"stream":true})",
		         ""},
			{"/v1/completions",
		         R"({"model":"m","prompt":"abc","max_tokens":3,"temperature":0,"stream":true})",
		         ""},
			{"/v1/responses",
		         R"({"model":"m","input":"abc","max_output_tokens":3,"temperature":0,"stream":true})",
		         ""},
			{"/v1/messages",
		         R"({"model":"m","max_tokens":3,"temperature":0,"messages":[{"role":"user","content":"abc"}],"stream":true})",
		         ""},
		};
		std::vector<std::thread> ths;
		for (Waiter &w : waiters)
			ths.emplace_back(
				[&w, port]() { w.reply = post_path(port, w.path, w.body); });
		for (std::thread &t : ths)
			t.join();
		holder.join();
		CHECK(hold_resp.find("200 OK") != std::string::npos,
		      "the holding request completes: " + hold_resp.substr(0u, 200u));
		for (const Waiter &w : waiters) {
			const std::string body = dechunked_body(w.reply);
			const bool anthropic = std::strcmp(w.path, "/v1/messages") == 0;
			CHECK(w.reply.find("200 OK") != std::string::npos &&
			              w.reply.find("text/event-stream") != std::string::npos,
			      std::string(w.path) + ": an SSE reply: " + w.reply.substr(0u, 200u));
			if (anthropic) {
				CHECK(body.rfind("event: ping\ndata: {\"type\":\"ping\"}\n\n",
				                 0u) == 0u,
				      "/v1/messages opens with ping events while queued: " +
				              body.substr(0u, 200u));
				const AnthropicStream st = read_anthropic_stream(w.reply);
				(void)st; /* pings are valid Anthropic events; the message events follow */
				CHECK(body.find("event: message_start") != std::string::npos &&
				              body.find("event: message_stop") != std::string::npos,
				      "the message follows the pings");
			} else {
				CHECK(body.rfind(": keep-alive\n\n", 0u) == 0u,
				      std::string(w.path) +
				              " opens with keep-alive comments while queued: " +
				              body.substr(0u, 200u));
				const bool responses = std::strcmp(w.path, "/v1/responses") == 0;
				CHECK(responses ? (body.find("response.completed") !=
				                           std::string::npos ||
				                   body.find("response.incomplete") !=
				                           std::string::npos)
				                : body.find("[DONE]") != std::string::npos,
				      std::string(w.path) + " still completes: " +
				              body.substr(body.size() > 300u ? body.size() - 300u
				                                             : 0u));
			}
		}
	}

	/* 2. A client that hangs up while waiting behind a long request is cancelled: the queue empties promptly. */
	{
		std::thread holder([&]() { (void)post_messages(port, hold_body); });
		usleep(100 * 1000);
		int fd = ::socket(AF_INET, SOCK_STREAM, 0);
		struct sockaddr_in sa = {};
		sa.sin_family = AF_INET;
		sa.sin_port = htons(port);
		inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
		CHECK(::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) == 0,
		      "connect");
		const std::string body =
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":3,"stream":true})";
		const std::string req =
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
			"application/json\r\nContent-Length: " +
			std::to_string(body.size()) + "\r\n\r\n" + body;
		(void)::send(fd, req.data(), req.size(), 0);
		char buf[512];
		std::string seen;
		while (seen.find(": keep-alive") == std::string::npos &&
		       seen.size() < 4096u) { /* the headers come first */
			const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
			if (n <= 0)
				break;
			seen.append(buf, static_cast<size_t>(n));
		}
		const bool got_keepalive = seen.find(": keep-alive") != std::string::npos;
		::close(fd);
		holder.join();
		CHECK(got_keepalive, "keep-alive reached the client: " + seen.substr(0u, 300u));
		const std::string metrics =
			http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
		const std::string key = "\ncinder_serve_queued_requests ";
		const size_t q = metrics.find(key);
		CHECK(q != std::string::npos &&
		              std::strtoull(metrics.c_str() + q + key.size(), nullptr, 10) == 0u,
		      "the abandoned request left the queue");
	}

	/* 3. return_progress: prompt_progress chunks while the prompt prefills, before any content. */
	{
		const std::string long_prompt(60u, 'x');
		auto progress_run = [&](const char *path, const std::string &body) {
			std::vector<JsonValue> progress;
			bool content_seen = false, order_ok = true;
			for (const JsonValue &c :
			     sse_data_chunks(dechunked_body(post_path(port, path, body)))) {
				if (const JsonValue *pp = c.find("prompt_progress")) {
					if (content_seen)
						order_ok = false;
					progress.push_back(*pp);
				} else if (const JsonValue *ch = first_choice(c)) {
					const JsonValue *d = ch->find("delta");
					const JsonValue *t =
						d ? d->find("content") : ch->find("text");
					if (t && t->is_string() && !t->as_string().empty())
						content_seen = true;
				}
			}
			return std::make_pair(progress, order_ok);
		};
		const std::string chat_body =
			R"({"model":"m","messages":[{"role":"system","content":")" + long_prompt +
			R"("},{"role":"user","content":"abc"}],"max_tokens":3,"temperature":0,"stream":true,"return_progress":true})";
		auto [cold, cold_order] = progress_run("/v1/chat/completions", chat_body);
		CHECK(cold.size() >= 2u && cold_order,
		      "several prompt_progress chunks precede the content: " +
		              std::to_string(cold.size()));
		int64_t prev = 0;
		for (const JsonValue &pp : cold) {
			CHECK(pp.is_object() && pp.as_object().size() == 4u &&
			              json_int_or(pp.find("total")) > 0 &&
			              json_int_or(pp.find("time_ms"), -1) >= 0 &&
			              json_int_or(pp.find("processed")) > prev &&
			              json_int_or(pp.find("processed")) <=
			                      json_int_or(pp.find("total")) &&
			              json_int_or(pp.find("cache")) >= 0,
			      "progress object: " + json_stringify(pp));
			prev = json_int_or(pp.find("processed"));
		}
		CHECK(!cold.empty() && json_int_or(cold.back().find("processed")) ==
		                               json_int_or(cold.back().find("total")),
		      "the last chunk covers the prompt");
		auto [warm, warm_order] = progress_run("/v1/chat/completions", chat_body);
		CHECK(!warm.empty() && warm_order && json_int_or(warm.front().find("cache")) > 0 &&
		              json_int_or(warm.front().find("processed")) >=
		                      json_int_or(warm.front().find("cache")) &&
		              json_int_or(warm.back().find("total")) ==
		                      json_int_or(cold.back().find("total")),
		      "a prefix-cache hit reports cache > 0: " +
		              (warm.empty() ? std::string("none") : json_stringify(warm.front())));
		/* /v1/completions. */
		auto [cp, cp_order] = progress_run(
			"/v1/completions",
			R"({"model":"m","prompt":")" + long_prompt +
				R"(","max_tokens":3,"temperature":0,"stream":true,"return_progress":true})");
		CHECK(cp.size() >= 2u && cp_order &&
		              json_int_or(cp.back().find("processed")) ==
		                      json_int_or(cp.back().find("total")),
		      "completions progress: " + std::to_string(cp.size()));
		/* Without the flag, or without streaming, no progress is emitted. */
		auto [none1, o1] = progress_run(
			"/v1/chat/completions",
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"stream":true})");
		auto [none2, o2] = progress_run(
			"/v1/chat/completions",
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"return_progress":true})");
		auto [none3, o3] = progress_run(
			"/v1/chat/completions",
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"stream":true,"return_progress":false})");
		CHECK(none1.empty() && none2.empty() && none3.empty() && o1 && o2 && o3,
		      "no progress unless streamed with return_progress");
		const std::string plain = post_chat(
			port,
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"return_progress":true})");
		CHECK(plain.find("200 OK") != std::string::npos &&
		              plain.find("prompt_progress") == std::string::npos,
		      "non-streamed replies stay plain JSON");
	}
	srv.stop();

	/* sse_keepalive_ms == 0 turns keep-alives off. */
	{
		ServerOptions off = so;
		off.sse_keepalive_ms = 0u;
		CinderServer osrv;
		CHECK(osrv.start(off, &err) == 0 && osrv.wait_ready(15000u, &err) == 0, err);
		const uint16_t oport = osrv.bound_port();
		std::thread holder([&]() { (void)post_messages(oport, hold_body); });
		usleep(100 * 1000);
		const std::string reply = post_chat(
			oport,
			R"({"model":"m","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"stream":true})");
		holder.join();
		CHECK(reply.find("keep-alive") == std::string::npos &&
		              reply.find("[DONE]") != std::string::npos,
		      "no keep-alives when disabled");
		osrv.stop();
	}
	std::printf("[PASS] serve_keepalive_and_progress (ping / comment keep-alives, cancel on "
	            "hang-up, return_progress chunks)\n");
}

void test_serve_tokenize_and_models(const fs::path &tmp_root)
{
	ScriptedServer s;
	ServerOptions so = constrained_server_opts(tmp_root / "script_util", "scripted-util");
	CHECK(create_scripted_qwen3_dir(tmp_root / "script_util", {"o", "k"}, {}),
	      "scripted model");
	so.engine.context_len = 64u; /* /detokenize accepts at most 2 * context_len tokens */
	std::string err;
	CHECK(s.srv.start(so, &err) == 0 && s.srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = s.srv.bound_port();
	auto tok = [&](const std::string &body, const char *path = "/tokenize") {
		return post_path(port, path, body);
	};

	const JsonValue t = parse_resp_json(tok(R"({"content":"hello world"})"));
	const JsonValue *ids = t.is_object() ? t.find("tokens") : nullptr;
	CHECK(ids && ids->is_array() && ids->as_array().size() == 11u &&
	              json_int_or(t.find("count")) == 11 && t.find("pieces") == nullptr,
	      "tokenize: tokens + count: " + json_stringify(t));
	const JsonValue back =
		parse_resp_json(tok("{\"tokens\":" + json_stringify(*ids) + "}", "/detokenize"));
	CHECK(json_str_is(back.find("content"), "hello world"),
	      "detokenize round-trips: " + json_stringify(back));
	CHECK(json_stringify(parse_resp_json(tok(R"({"prompt":"hello world"})"))) ==
	              json_stringify(t),
	      "prompt is an alias of content");
	CHECK(json_stringify(parse_resp_json(tok(R"({"content":"hello world","prompt":"zzz"})"))) ==
	              json_stringify(t),
	      "content wins over prompt");
	{
		const JsonValue pc =
			parse_resp_json(tok(R"({"content":"hi!","with_pieces":true})"));
		const JsonValue *pieces = pc.is_object() ? pc.find("pieces") : nullptr;
		CHECK(pieces && pieces->is_array() && pieces->as_array().size() == 3u &&
		              json_int_or(pc.find("count")) == 3 &&
		              json_str_is(pieces->as_array()[0].find("piece"), "h") &&
		              json_str_is(pieces->as_array()[2].find("piece"), "!") &&
		              json_int_or(pieces->as_array()[1].find("id")) ==
		                      pc.find("tokens")->as_array()[1].as_int(),
		      "with_pieces: " + json_stringify(pc));
		const JsonValue special =
			parse_resp_json(tok(R"({"content":"hi!","add_special":true})"));
		CHECK(json_int_or(special.find("count")) >= 3,
		      "add_special: " + json_stringify(special));
		const JsonValue empty = parse_resp_json(tok(R"({"content":""})"));
		CHECK(json_int_or(empty.find("count")) == 0 &&
		              empty.find("tokens")->as_array().empty(),
		      "empty content");
	}
	for (const char *bad : {R"({})", R"({"content":3})", R"({"content":null})",
	                        R"({"content":["a"]})", R"({"content":"a","add_special":"yes"})",
	                        R"({"content":"a","with_pieces":1})", R"([])", "not json"}) {
		CHECK(openai_error_ok(tok(bad), 400, "invalid_request_error", ""),
		      std::string("tokenize rejects ") + bad);
	}
	CHECK(openai_error_ok(
		      http_request(port, "GET /tokenize HTTP/1.1\r\nHost: localhost\r\n\r\n"), 405,
		      "invalid_request_error", "method"),
	      "GET /tokenize is 405");
	CHECK(openai_error_ok(
		      http_request(port, "GET /detokenize HTTP/1.1\r\nHost: localhost\r\n\r\n"),
		      405, "invalid_request_error", "method"),
	      "GET /detokenize is 405");

	const JsonValue models0 = parse_resp_json(
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"));
	const uint32_t vocab = static_cast<uint32_t>(json_vocab_size());
	for (const std::string &bad :
	     {std::string(R"({"tokens":[-1]})"), "{\"tokens\":[" + std::to_string(vocab) + "]}",
	      std::string(R"({"tokens":[1.5]})"), std::string(R"({"tokens":["a"]})"),
	      std::string(R"({"tokens":"a"})"), std::string(R"({})"),
	      std::string(R"({"tokens":[1,null]})"), std::string(R"({"tokens":[true]})")}) {
		CHECK(openai_error_ok(tok(bad, "/detokenize"), 400, "invalid_request_error",
		                      "tokens"),
		      "detokenize rejects " + bad);
	}
	CHECK(json_str_is(parse_resp_json(tok(R"({"tokens":[]})", "/detokenize")).find("content"),
	                  ""),
	      "empty tokens decode to the empty string");
	CHECK(tok("{\"tokens\":[" + std::to_string(vocab - 1u) + "]}", "/detokenize")
	                      .find("200 OK") != std::string::npos,
	      "the last vocabulary id is accepted");
	{
		std::string many = "{\"tokens\":[";
		for (int i = 0; i < 128; i++)
			many += std::string(i ? "," : "") + "5";
		CHECK(tok(many + "]}", "/detokenize").find("200 OK") != std::string::npos,
		      "2 * context_len tokens are accepted");
		many.insert(many.size(), ",5");
		CHECK(openai_error_ok(tok(many + "]}", "/detokenize"), 400, "invalid_request_error",
		                      "at most"),
		      "more than 2 * context_len tokens: 400");
	}

	/* Enriched /v1/models, kept while the engine is released. */
	const JsonValue *md = models0.is_object() ? models0.find("data") : nullptr;
	const JsonValue *m0 = (md && md->is_array() && md->as_array().size() == 1u)
	                              ? &md->as_array()[0]
	                              : nullptr;
	CHECK(m0 && json_str_is(m0->find("id"), "scripted-util") &&
	              json_str_is(m0->find("owned_by"), "cinder") &&
	              json_int_or(m0->find("context_length")) == 64 &&
	              json_int_or(m0->find("max_model_len")) > 0 &&
	              json_str_is(m0->find("architecture"), "qwen3") && m0->find("reasoning") &&
	              m0->find("reasoning")->is_bool() && m0->find("reasoning")->as_bool(false),
	      "model metadata: " + json_stringify(models0));
	const std::string rel = post_path(port, "/v1/memory/release", "{}");
	CHECK(rel.find("200 OK") != std::string::npos, "memory release: " + rel.substr(0u, 200u));
	for (int i = 0; i < 100 && s.srv.is_ready(); i++)
		usleep(50 * 1000);
	const JsonValue models1 = parse_resp_json(
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"));
	const JsonValue *md1 = models1.is_object() ? models1.find("data") : nullptr;
	CHECK(!s.srv.is_ready() && md1 && md1->as_array().size() == 1u &&
	              json_int_or(md1->as_array()[0].find("context_length")) == 64 &&
	              json_str_is(md1->as_array()[0].find("architecture"), "qwen3") &&
	              json_int_or(md1->as_array()[0].find("max_model_len")) ==
	                      json_int_or(m0->find("max_model_len")) &&
	              md1->as_array()[0].find("reasoning") &&
	              md1->as_array()[0].find("reasoning")->as_bool(false),
	      "metadata survives the dormant phase: " + json_stringify(models1));
	/* A request wakes the engine and /tokenize works on the reloaded tokenizer. */
	CHECK(json_int_or(parse_resp_json(tok(R"({"content":"hello world"})")).find("count")) == 11,
	      "tokenize after a reload");
	s.srv.stop();
	std::printf("[PASS] serve_tokenize_and_models (tokenize, detokenize validation, enriched "
	            "/v1/models across dormancy)\n");
}

} /* namespace cinder::serve_test */
