#include "server/serve/serve_adapter_helpers.h"
#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"
#include <chrono>
#include <fstream>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_serve_adapters_utf8(const fs::path &tmp_root)
{
	/* "é" arrives as two byte tokens, then a byte that is not UTF-8 at all, then "!". */
	const std::string lead = "\xC3", cont = "\xA9", bad = "\xFF";
	ScriptedServer s;
	CHECK(start_scripted_server(s, tmp_root / "script_utf8", "scripted-utf8",
	                            {lead, cont, bad, "!"}, {lead, cont, bad}),
	      "utf8 scripted server");
	const std::string want = std::string("\xC3\xA9") + "\xEF\xBF\xBD" + "!";

	const std::string amsg =
		R"({"model":"m","max_tokens":16,"temperature":0,"messages":[{"role":"user","content":"hello"}]})";
	const std::string r = post_messages(s.port, amsg);
	const JsonValue j = parse_resp_json(r);
	const JsonValue *c = j.is_object() ? j.find("content") : nullptr;
	CHECK(is_valid_utf8(http_body(r)) && c && c->as_array().size() == 1u &&
	              json_str_is(c->as_array()[0].find("text"), want.c_str()),
	      "Anthropic text is whole UTF-8, the stray byte is U+FFFD: " + http_body(r));
	const AnthropicStream as = read_anthropic_stream(
		post_messages(s.port, amsg.substr(0u, amsg.size() - 1u) + R"(,"stream":true})"));
	bool whole = as.error.empty();
	for (const JsonValue &f : as.frames) {
		const JsonValue *d = f.find("delta");
		const JsonValue *t = d ? d->find("text") : nullptr;
		whole = whole && (!t || (t->is_string() && is_valid_utf8(t->as_string())));
	}
	CHECK(whole && as.content.as_array().size() == 1u &&
	              json_str_is(as.content.as_array()[0].find("text"), want.c_str()),
	      "every Anthropic text_delta is whole UTF-8: " + as.error + " " +
	              json_stringify(as.content));

	const std::string rmsg =
		R"({"model":"m","max_output_tokens":16,"temperature":0,"reasoning":{"effort":"none"},"input":"hello"})";
	const std::string rr = post_path(s.port, "/v1/responses", rmsg);
	const JsonValue rj = parse_resp_json(rr);
	const JsonValue *ro = rj.is_object() ? rj.find("output") : nullptr;
	CHECK(is_valid_utf8(http_body(rr)) && ro && ro->as_array().size() == 1u &&
	              json_str_is(ro->as_array()[0].find("content")->as_array()[0].find("text"),
	                          want.c_str()),
	      "Responses text is whole UTF-8, the stray byte is U+FFFD: " + http_body(rr));
	const ResponsesStream rs = read_responses_stream(post_path(
		s.port, "/v1/responses", rmsg.substr(0u, rmsg.size() - 1u) + R"(,"stream":true})"));
	bool rwhole = rs.error.empty();
	for (const JsonValue &f : rs.frames) {
		const JsonValue *d = f.find("delta");
		rwhole = rwhole && (!d || (d->is_string() && is_valid_utf8(d->as_string())));
	}
	CHECK(rwhole && rs.output.as_array().size() == 1u &&
	              json_str_is(
			      rs.output.as_array()[0].find("content")->as_array()[0].find("text"),
			      want.c_str()),
	      "every Responses output_text.delta is whole UTF-8: " + rs.error + " " +
	              json_stringify(rs.output));
	std::printf("[PASS] serve_adapters_utf8 (split characters stay whole in deltas, invalid "
	            "bytes become U+FFFD, both protocols)\n");
}

void test_serve_adapters_limits(const fs::path &q35_dir)
{
	ServerOptions so = constrained_server_opts(q35_dir, "q35-limits");
	so.engine.context_len = 128u;
	so.engine.kv_pool_tokens = 32u; /* 2 blocks */
	so.engine.prefix_cache_slots = 0u;
	CinderServer srv;
	std::string err;
	CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = srv.bound_port();
	const std::string longer(60u,
	                         'a'); /* over the 32-token pool, under the 128-token context */
	const std::string beyond(200u, 'a'); /* over the context */
	for (const std::string &text : {longer, beyond}) {
		const char *needle =
			text.size() == longer.size() ? "kv-pool-tokens" : "context_len";
		const std::string ra = post_messages(
			port,
			R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":")" +
				text + R"("}]})");
		CHECK(anthropic_error_ok(ra, 400, "invalid_request_error", needle),
		      std::string("Anthropic prompt limit (") + needle +
		              "): " + ra.substr(0u, 300u));
		const std::string rr = post_path(port, "/v1/responses",
		                                 R"({"model":"m","max_output_tokens":4,"input":")" +
		                                         text + R"("})");
		CHECK(openai_error_ok(rr, 400, "invalid_request_error", needle),
		      std::string("Responses prompt limit (") + needle +
		              "): " + rr.substr(0u, 300u));
	}
	const std::string ok = post_messages(
		port,
		R"({"model":"m","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"abc"}]})");
	const std::string ok2 =
		post_path(port, "/v1/responses",
	                  R"({"model":"m","max_output_tokens":4,"temperature":0,"input":"abc"})");
	CHECK(ok.rfind("HTTP/1.1 200 ", 0u) == 0u && ok2.rfind("HTTP/1.1 200 ", 0u) == 0u,
	      "a small prompt still fits: " + http_body(ok) + http_body(ok2));
	srv.stop();
	std::printf("[PASS] serve_adapters_limits (prompt vs context_len and --kv-pool-tokens: 400 "
	            "in each protocol's envelope)\n");
}

/*
 * A request that is turned away before its body is read (too large, bad framing) is answered in the error envelope
 * of the endpoint it was addressed to; the request line names the endpoint even when the headers never complete.
 */
void test_serve_adapters_http_framing(const fs::path &q35_dir)
{
	CinderServer srv;
	std::string err;
	CHECK(srv.start(constrained_server_opts(q35_dir, "q35-framing"), &err) == 0 &&
	              srv.wait_ready(15000u, &err) == 0,
	      err);
	const uint16_t port = srv.bound_port();

	struct Framing {
		const char *what;
		int status;
		std::string tail; /* the request after its first two lines */
		const char *anthropic_type;
		const char *message;
	};
	const std::string pad(70000u, 'a'); /* more header bytes than the server reads (64 KiB) */
	const std::vector<Framing> cases = {
		{"Content-Length over the body limit", 413, "Content-Length: 99999999\r\n\r\n",
	         "request_too_large", "Payload Too Large"},
		{"headers over the limit", 413, "X-Pad: " + pad + "\r\n\r\n", "request_too_large",
	         "Payload Too Large"},
		{"chunk over the body limit", 413, "Transfer-Encoding: chunked\r\n\r\n5000000\r\n",
	         "request_too_large", "Payload Too Large"},
		{"duplicate Content-Length", 400,
	         "Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}", "invalid_request_error",
	         "Bad Request"},
		{"Content-Length with chunked", 400,
	         "Content-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
	         "invalid_request_error", "Bad Request"},
		{"header without a colon", 400, "Malformed\r\n\r\n", "invalid_request_error",
	         "Bad Request"},
		{"bad chunk size", 400, "Transfer-Encoding: chunked\r\n\r\nzz\r\n",
	         "invalid_request_error", "Bad Request"},
	};
	for (const char *path : {"/v1/messages", "/v1/responses", "/v1/chat/completions"}) {
		const bool anthropic = std::strcmp(path, "/v1/messages") == 0;
		for (const Framing &f : cases) {
			const std::string r = http_request(
				port, std::string("POST ") + path +
					      " HTTP/1.1\r\nHost: localhost\r\n" + f.tail);
			CHECK(anthropic
			              ? anthropic_error_ok(r, f.status, f.anthropic_type, f.message)
			              : openai_error_ok(r, f.status, "invalid_request_error",
			                                f.message),
			      std::string(path) + ", " + f.what + ": " + r.substr(0u, 300u));
		}
	}
	/* The endpoint is found even in a request line whose target runs past the header limit. */
	const std::string endless = http_request(
		port, "POST /v1/messages?" + pad + " HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(anthropic_error_ok(endless, 413, "request_too_large", "Payload Too Large"),
	      "Anthropic envelope for an endless request line: " + endless.substr(0u, 300u));
	/* The server carries on. */
	const std::string ok = post_messages(
		port,
		R"({"model":"m","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"abc"}]})");
	CHECK(ok.rfind("HTTP/1.1 200 ", 0u) == 0u,
	      "a valid request is still served: " + ok.substr(0u, 200u));
	srv.stop();
	std::printf("[PASS] serve_adapters_http_framing (413 and framing 400s in the addressed "
	            "endpoint's error envelope)\n");
}

void test_serve_adapters_backpressure_and_disconnect(const fs::path &q3_dir)
{
	ServerOptions so = constrained_server_opts(q3_dir, "q3-bp");
	so.max_queue = 1u;
	so.engine.max_batch_size = 1u;
	so.engine.prefix_cache_slots = 0u;
	CinderServer srv;
	std::string err;
	CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = srv.bound_port();

	/* A forced call whose free-text argument never closes within 1500 tokens: the engine stays busy for a while. */
	constexpr int kLong = 1500;
	auto long_body = [&](bool anthropic, bool stream) {
		const std::string tail = std::string(stream ? R"(,"stream":true})" : "}");
		if (anthropic)
			return std::string(R"({"model":"m","max_tokens":)") +
			       std::to_string(kLong) +
			       R"(,"temperature":0,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"x"}],)"
			       R"("tools":[{"name":"echo","input_schema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}])" +
			       tail;
		return std::string(R"({"model":"m","max_output_tokens":)") + std::to_string(kLong) +
		       R"(,"temperature":0,"reasoning":{"effort":"none"},"tool_choice":"required","input":"x",)"
		       R"("tools":[{"type":"function","name":"echo","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}])" +
		       tail;
	};
	for (bool anthropic : {true, false}) {
		const char *path = anthropic ? "/v1/messages" : "/v1/responses";
		const std::string what = anthropic ? "Anthropic" : "Responses";

		/* A burst beyond slot + queue is turned away with the protocol's own 503 envelope. */
		constexpr size_t kN = 6u;
		std::vector<std::string> resps(kN);
		std::vector<std::thread> ths;
		for (size_t i = 0u; i < kN; i++)
			ths.emplace_back([&, i]() {
				resps[i] = post_path(port, path, long_body(anthropic, false));
			});
		for (auto &t : ths)
			t.join();
		size_t served = 0u, rejected = 0u;
		for (const std::string &r : resps) {
			if (r.rfind("HTTP/1.1 503 ", 0u) == 0u) {
				CHECK(anthropic ? anthropic_error_ok(r, 503, "overloaded_error",
				                                     "queue full")
				                : openai_error_ok(r, 503, "service_unavailable",
				                                  "queue full"),
				      what + " 503 envelope: " + r.substr(0u, 300u));
				rejected++;
				continue;
			}
			const JsonValue j = parse_resp_json(r);
			const JsonValue *u = j.is_object() ? j.find("usage") : nullptr;
			const bool cut = anthropic
			                         ? json_str_is(j.find("stop_reason"), "max_tokens")
			                         : json_str_is(j.find("status"), "incomplete");
			CHECK(r.rfind("HTTP/1.1 200 ", 0u) == 0u && cut && u &&
			              json_int_or(u->find("output_tokens")) == kLong,
			      what + " admitted request runs to its token limit: " +
			              r.substr(0u, 400u));
			served++;
		}
		CHECK(served >= 1u && rejected >= 1u && served + rejected == kN,
		      what + ": served " + std::to_string(served) + ", rejected " +
		              std::to_string(rejected));
		CHECK(wait_until_idle(port, 15000), what + ": idle after the burst");

		/* A client that hangs up mid-generation cancels its request; the engine does not run it to the limit. */
		const uint64_t before = metric_u64(port, "cinder_serve_output_tokens_total");
		const int fd = connect_and_send(
			port, raw_post(path, long_body(anthropic, /*stream=*/true)));
		CHECK(fd >= 0, what + ": connect");
		for (int waited = 0;
		     waited < 400 && metric_u64(port, "cinder_serve_active_requests") == 0u;
		     waited++)
			usleep(5000);
		CHECK(metric_u64(port, "cinder_serve_active_requests") > 0u,
		      what + ": the streamed request is admitted");
		usleep(100000);
		::close(fd);
		CHECK(wait_until_idle(port, 15000),
		      what + ": the engine is idle again after the client left");
		const uint64_t generated =
			metric_u64(port, "cinder_serve_output_tokens_total") - before;
		CHECK(generated < static_cast<uint64_t>(kLong),
		      what + ": the cancelled request generated " + std::to_string(generated) +
		              " of " + std::to_string(kLong) + " tokens");
		/* The server is still healthy. */
		const std::string after = post_path(
			port, path,
			anthropic
				? R"({"model":"m","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"x"}]})"
				: R"({"model":"m","max_output_tokens":4,"temperature":0,"input":"x"})");
		CHECK(after.rfind("HTTP/1.1 200 ", 0u) == 0u,
		      what + ": serves requests after a disconnect: " + after.substr(0u, 200u));
	}
	srv.stop();
	std::printf("[PASS] serve_adapters_backpressure_and_disconnect (503 envelopes, cancelled "
	            "on hang-up, healthy afterwards)\n");
}

void test_serve_chat_template_and_tool_parser(const fs::path &tmp_dir, const fs::path &q3_json_dir)
{
	/* 1. Invalid --tool-call-parser rejected on start(). */
	{
		ServerOptions bad = constrained_server_opts(q3_json_dir, "bad-parser");
		bad.tool_call_parser = "does_not_exist";
		CinderServer srv;
		std::string err;
		CHECK(srv.start(bad, &err) == -EINVAL, "invalid tool_call_parser returns -EINVAL");
	}

	/* 2. Missing --chat-template-file fails engine initialization cleanly. */
	{
		ServerOptions missing = constrained_server_opts(q3_json_dir, "missing-tpl");
		missing.engine.chat_template_file = (tmp_dir / "no_such_template.jinja").string();
		CinderServer srv;
		std::string err;
		CHECK(srv.start(missing, &err) == 0, err.c_str());
		CHECK(srv.wait_ready(15000u, &err) != 0,
		      "missing chat_template_file must fail wait_ready");
		srv.stop();
	}

	/* 3. Syntax-invalid --chat-template-file fails engine initialization cleanly. */
	{
		const fs::path bad_tpl = tmp_dir / "bad_syntax.jinja";
		{
			std::ofstream os(bad_tpl, std::ios::binary);
			os << "{% if unclosed %}hello";
		}
		ServerOptions bad = constrained_server_opts(q3_json_dir, "bad-tpl");
		bad.engine.chat_template_file = bad_tpl.string();
		CinderServer srv;
		std::string err;
		CHECK(srv.start(bad, &err) == 0, err.c_str());
		CHECK(srv.wait_ready(15000u, &err) != 0,
		      "invalid Jinja syntax in chat_template_file must fail wait_ready");
		srv.stop();
	}

	/* 4. Default status fields reflect resolved template source and auto-detected parser. */
	{
		ServerOptions def = constrained_server_opts(q3_json_dir, "def-tpl");
		CinderServer srv;
		std::string err;
		CHECK(srv.start(def, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t port = srv.bound_port();
		const std::string st_resp =
			http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(st_resp.find("200 OK") != std::string::npos, "GET /v1/status ok: " + st_resp);
		JsonValue sj = parse_resp_json(st_resp);
		const JsonValue *data = sj.find("data");
		CHECK(data && data->is_array() && !data->as_array().empty(),
		      "/v1/status data array");
		const JsonValue *cobj = data->as_array()[0].find("cinder");
		CHECK(cobj && cobj->is_object(), "/v1/status cinder object");
		const JsonValue *src = cobj->find("chat_template_source");
		const JsonValue *par = cobj->find("tool_call_parser");
		CHECK(src && src->is_string() && src->as_string() == "builtin",
		      "default chat_template_source is builtin: " + http_body(st_resp));
		CHECK(par && par->is_string() && par->as_string() == "hermes",
		      "default qwen3 tool_call_parser is hermes: " + http_body(st_resp));
		srv.stop();
	}

	/* 5. Custom --chat-template-file + chat_template_kwargs + --tool-call-parser glm_xml. */
	{
		const fs::path tpl_path = tmp_dir / "custom_chat.jinja";
		{
			std::ofstream os(tpl_path, std::ios::binary);
			os << "{%- if custom_tag is defined and custom_tag == 'reject' -%}"
			   << "{{ raise_exception('rejected by custom template') }}"
			   << "{%- endif -%}"
			   << "{%- if enable_thinking is defined and enable_thinking is false "
			      "-%}NO_THINK_MARKER\n{%- endif -%}"
			   << "{%- for m in messages -%}"
			   << "{{ m.role }}:"
			   << "{%- if custom_tag is defined -%}({{ custom_tag }}){%- endif -%}"
			   << "{{ m.content }}\n"
			   << "{%- endfor -%}"
			   << "{%- if add_generation_prompt -%}assistant:{%- endif -%}";
		}
		ServerOptions so = constrained_server_opts(q3_json_dir, "custom-glm");
		so.engine.chat_template_file = tpl_path.string();
		so.tool_call_parser = "glm_xml";
		so.default_enable_thinking = false;
		CinderServer srv;
		std::string err;
		CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t port = srv.bound_port();

		/* /v1/status reports chat_template_source == "file" and tool_call_parser == "glm-xml". */
		{
			const std::string st_resp = http_request(
				port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
			JsonValue sj = parse_resp_json(st_resp);
			const JsonValue *cobj = sj.find("data")->as_array()[0].find("cinder");
			CHECK(cobj->find("chat_template_source")->as_string() == "file",
			      "file chat_template_source: " + http_body(st_resp));
			CHECK(cobj->find("tool_call_parser")->as_string() == "glm-xml",
			      "overridden tool_call_parser is glm-xml: " + http_body(st_resp));
		}

		/* chat_template_kwargs forwards custom_tag and increases prompt_tokens. */
		int64_t base_ptok = 0;
		int64_t tag_ptok = 0;
		{
			const std::string body =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":1})";
			const std::string resp = post_chat(port, body);
			CHECK(resp.find("200 OK") != std::string::npos,
			      "base custom template request: " + http_body(resp));
			JsonValue j = parse_resp_json(resp);
			base_ptok = j.find("usage")->find("prompt_tokens")->as_int(0);
		}
		{
			const std::string body =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":{"custom_tag":"extra_kwargs_payload_value","enable_thinking":false},)"
				R"("temperature":0,"max_tokens":1})";
			const std::string resp = post_chat(port, body);
			CHECK(resp.find("200 OK") != std::string::npos,
			      "kwargs custom template request: " + http_body(resp));
			JsonValue j = parse_resp_json(resp);
			tag_ptok = j.find("usage")->find("prompt_tokens")->as_int(0);
		}
		CHECK(tag_ptok > base_ptok, "chat_template_kwargs expanded prompt_tokens (" +
		                                    std::to_string(tag_ptok) + " > " +
		                                    std::to_string(base_ptok) + ")");

		/* raise_exception() in explicit template file returns HTTP 400 with message. */
		{
			const std::string body =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":{"custom_tag":"reject"},"max_tokens":1})";
			const std::string resp = post_chat(port, body);
			CHECK(resp.rfind("HTTP/1.1 400 ", 0u) == 0u &&
			              resp.find("rejected by custom template") != std::string::npos,
			      "raise_exception returns 400 with message: " + resp);
		}

		/* Non-object chat_template_kwargs rejected with HTTP 400. */
		{
			const std::string body =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":"invalid","max_tokens":1})";
			const std::string resp = post_chat(port, body);
			CHECK(resp.rfind("HTTP/1.1 400 ", 0u) == 0u &&
			              resp.find("chat_template_kwargs") != std::string::npos,
			      "non-object chat_template_kwargs returns 400: " + resp);
		}

		/* Non-boolean chat_template_kwargs.enable_thinking rejected with 400; null inherits server default. */
		{
			const std::string bad_str =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":{"enable_thinking":"false"},"max_tokens":1})";
			const std::string r1 = post_chat(port, bad_str);
			CHECK(r1.rfind("HTTP/1.1 400 ", 0u) == 0u &&
			              r1.find("enable_thinking") != std::string::npos,
			      "string enable_thinking returns 400: " + r1);

			const std::string bad_int =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":{"enable_thinking":0},"max_tokens":1})";
			const std::string r2 = post_chat(port, bad_int);
			CHECK(r2.rfind("HTTP/1.1 400 ", 0u) == 0u &&
			              r2.find("enable_thinking") != std::string::npos,
			      "integer enable_thinking returns 400: " + r2);

			const std::string null_et =
				R"({"model":"custom-glm","messages":[{"role":"user","content":"hi"}],)"
				R"("chat_template_kwargs":{"enable_thinking":null},"temperature":0,"max_tokens":1})";
			const std::string r3 = post_chat(port, null_et);
			CHECK(r3.find("200 OK") != std::string::npos,
			      "null enable_thinking succeeds: " + http_body(r3));
			JsonValue j3 = parse_resp_json(r3);
			CHECK(j3.find("usage")->find("prompt_tokens")->as_int(0) == base_ptok,
			      "null enable_thinking normalizes to default boolean false (same "
			      "prompt_tokens as base)");
		}

		/* Forced tool calling works end-to-end under --tool-call-parser glm_xml. */
		{
			const std::string body =
				std::string(
					R"({"model":"custom-glm","messages":[{"role":"user","content":"Weather in Paris?"}],)") +
				R"("chat_template_kwargs":{"enable_thinking":false},"temperature":0,"max_tokens":96,)"
				R"("parallel_tool_calls":false,"tool_choice":"required","tools":)" +
				kTestTools + "}";
			const std::string resp = post_chat(port, body);
			CHECK(resp.find("200 OK") != std::string::npos,
			      "glm_xml forced tool call: " + http_body(resp));
			JsonValue j = parse_resp_json(resp);
			const JsonValue *chp = first_choice(j);
			const JsonValue *msg = chp ? chp->find("message") : nullptr;
			const JsonValue *tcs = msg ? msg->find("tool_calls") : nullptr;
			CHECK(chp && chp->find("finish_reason")->as_string() == "tool_calls" &&
			              tcs && tcs->is_array() && tcs->as_array().size() == 1u &&
			              tool_call_ok(tcs->as_array()[0]),
			      "glm_xml override produces schema-valid tool_calls: " +
			              http_body(resp));
		}

		srv.stop();
	}

	/* 5b. Embedded tokenizer_config.json chat_template reports chat_template_source == "embedded". */
	{
		const fs::path emb_dir = tmp_dir / "q3_embedded_tpl";
		fs::remove_all(emb_dir);
		fs::copy(q3_json_dir, emb_dir, fs::copy_options::recursive);
		{
			JsonValue cfg = JsonValue::make_object();
			if (fs::exists(emb_dir / "tokenizer_config.json")) {
				std::ifstream is(emb_dir / "tokenizer_config.json",
				                 std::ios::binary);
				std::string cfg_s((std::istreambuf_iterator<char>(is)),
				                  std::istreambuf_iterator<char>());
				CHECK(json_parse(cfg_s, cfg) == 0 && cfg.is_object(),
				      "parse copied tokenizer_config.json");
			}
			cfg["chat_template"] = "{%- for m in messages -%}{{ m.role }}:{{ m.content "
					       "}}\n{%- endfor -%}";
			std::ofstream os(emb_dir / "tokenizer_config.json",
			                 std::ios::binary | std::ios::trunc);
			os << json_stringify(cfg);
		}
		ServerOptions so = constrained_server_opts(emb_dir, "emb-tpl");
		CinderServer srv;
		std::string err;
		CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
		const std::string st_resp = http_request(
			srv.bound_port(), "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		JsonValue sj = parse_resp_json(st_resp);
		const JsonValue *cobj = sj.find("data")->as_array()[0].find("cinder");
		CHECK(cobj->find("chat_template_source")->as_string() == "embedded",
		      "embedded chat_template reports chat_template_source == embedded: " +
		              http_body(st_resp));
		srv.stop();
	}

	/* 6. --tool-call-parser none disables tool calling cleanly. */
	{
		ServerOptions so = constrained_server_opts(q3_json_dir, "no-tools");
		so.tool_call_parser = "none";
		CinderServer srv;
		std::string err;
		CHECK(srv.start(so, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
		const uint16_t port = srv.bound_port();
		const std::string body =
			std::string(
				R"({"model":"no-tools","messages":[{"role":"user","content":"hi"}],)") +
			R"("max_tokens":8,"tools":)" + kTestTools + "}";
		const std::string resp = post_chat(port, body);
		CHECK(resp.rfind("HTTP/1.1 400 ", 0u) == 0u,
		      "--tool-call-parser none rejects active tools with 400: " + resp);
		srv.stop();
	}

	std::printf("[PASS] serve_chat_template_and_tool_parser\n");
}

/* ---- PR 2a: count_tokens, cache_control, samplers, thinking budgets, keep-alives, progress, utility endpoints ---- */

void test_anthropic_2a_translation()
{
	const std::string msgs = R"("messages":[{"role":"user","content":"hi"}])";
	AnthropicParseResult p;
	std::string err;

	/* count_tokens: max_tokens is optional, everything else is validated as on /v1/messages. */
	const JsonValue no_max = parse_resp_json("HTTP/1.1 200 OK\r\n\r\n" +
	                                         std::string(R"({"model":"m",)") + msgs + "}");
	CHECK(parse_anthropic_count_tokens_request(no_max, p, err) == 0 && p.max_tokens == 0u,
	      "count_tokens without max_tokens: " + err);
	CHECK(parse_anthropic_messages_request(no_max, p, err) != 0 &&
	              err.find("max_tokens") != std::string::npos,
	      "messages still requires max_tokens");
	const JsonValue with_max =
		parse_resp_json("HTTP/1.1 200 OK\r\n\r\n" +
	                        std::string(R"({"model":"m","max_tokens":9,)") + msgs + "}");
	CHECK(parse_anthropic_count_tokens_request(with_max, p, err) == 0 && p.max_tokens == 9u,
	      "count_tokens keeps a given max_tokens");
	for (const char *bad :
	     {R"({"model":"m","max_tokens":0,"messages":[{"role":"user","content":"hi"}]})",
	      R"({"model":"m","messages":[]})",
	      R"({"max_tokens":3,"messages":[{"role":"user","content":"hi"}]})",
	      R"({"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"name":"bad name","input_schema":{}}]})",
	      R"({"model":"m","messages":[{"role":"assistant","content":"hi"}]})"}) {
		const JsonValue b = parse_resp_json(std::string("HTTP/1.1 200 OK\r\n\r\n") + bad);
		CHECK(parse_anthropic_count_tokens_request(b, p, err) == -EINVAL && !err.empty(),
		      std::string("count_tokens rejects ") + bad);
	}

	/* cache_control: ephemeral (ttl 5m / 1h) on system blocks, content blocks and tools. */
	auto with = [&](const std::string &cc, const char *where) {
		const std::string c = R"("cache_control":)" + cc;
		std::string body;
		if (std::strcmp(where, "system") == 0)
			body = R"({"model":"m","max_tokens":4,"system":[{"type":"text","text":"s",)" +
			       c + R"(}],)" + msgs + "}";
		else if (std::strcmp(where, "text") == 0)
			body = R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":[{"type":"text","text":"x",)" +
			       c + "}]}]}";
		else if (std::strcmp(where, "tool") == 0)
			body = R"({"model":"m","max_tokens":4,)" + msgs +
			       R"(,"tools":[{"name":"t","input_schema":{"type":"object"},)" + c +
			       "}]}";
		else if (std::strcmp(where, "tool_use") == 0)
			body = R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"a"},{"role":"assistant","content":[)"
			       R"({"type":"tool_use","id":"t1","name":"t","input":{},)" +
			       c +
			       R"(}]},{"role":"user","content":[)"
			       R"({"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"r",)" +
			       c + "}]," + c + "}]}]}";
		else
			body = R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"a"},{"role":"assistant","content":[)"
			       R"({"type":"thinking","thinking":"t","signature":"",)" +
			       c +
			       R"(},{"type":"text","text":"b"}]},{"role":"user","content":"c"}]})";
		return parse_resp_json("HTTP/1.1 200 OK\r\n\r\n" + body);
	};
	for (const char *where : {"system", "text", "tool", "tool_use", "thinking"}) {
		for (const char *ok :
		     {R"({"type":"ephemeral"})", R"({"type":"ephemeral","ttl":"5m"})",
		      R"({"type":"ephemeral","ttl":"1h"})"}) {
			const JsonValue j = with(ok, where);
			CHECK(parse_anthropic_messages_request(j, p, err) == 0 &&
			              p.has_cache_control,
			      std::string("cache_control ") + ok + " on " + where + ": " + err);
			CHECK(parse_anthropic_count_tokens_request(j, p, err) == 0 &&
			              p.has_cache_control,
			      "count_tokens accepts cache_control");
		}
		for (const char *bad :
		     {R"({"type":"persistent"})", R"({"type":"ephemeral","ttl":"2h"})",
		      R"({"type":"ephemeral","ttl":5})", R"({"ttl":"5m"})", R"("ephemeral")",
		      R"([])"}) {
			const JsonValue j = with(bad, where);
			CHECK(parse_anthropic_messages_request(j, p, err) == -EINVAL &&
			              err.find("cache_control") != std::string::npos,
			      std::string("cache_control ") + bad + " on " + where +
			              " is rejected: " + err);
		}
	}
	{
		const JsonValue none = parse_resp_json(
			"HTTP/1.1 200 OK\r\n\r\n" + std::string(R"({"model":"m","max_tokens":4,)") +
			msgs + "}");
		CHECK(parse_anthropic_messages_request(none, p, err) == 0 && !p.has_cache_control,
		      "no cache_control: flag stays off");
		const JsonValue null_cc = with("null", "text");
		CHECK(parse_anthropic_messages_request(null_cc, p, err) == 0 &&
		              !p.has_cache_control,
		      "a null cache_control counts as absent");
	}

	/* thinking.budget_tokens, min_p, repeat_penalty. */
	auto req = [&](const std::string &extra) {
		return parse_resp_json("HTTP/1.1 200 OK\r\n\r\n" +
		                       std::string(R"({"model":"m","max_tokens":4,)") + msgs +
		                       extra + "}");
	};
	CHECK(parse_anthropic_messages_request(
		      req(R"(,"thinking":{"type":"enabled","budget_tokens":2048})"), p, err) == 0 &&
	              p.enable_thinking && p.thinking_budget_tokens == 2048,
	      "budget_tokens captured: " + err);
	CHECK(parse_anthropic_messages_request(req(R"(,"thinking":{"type":"enabled"})"), p, err) ==
	                      0 &&
	              p.thinking_budget_tokens == -1,
	      "no budget: unlimited");
	CHECK(parse_anthropic_messages_request(
		      req(R"(,"thinking":{"type":"disabled","budget_tokens":99})"), p, err) == 0 &&
	              !p.enable_thinking && p.thinking_budget_tokens == -1,
	      "a disabled thinking ignores its budget");
	CHECK(parse_anthropic_messages_request(
		      req(R"(,"thinking":{"type":"enabled","budget_tokens":-1})"), p, err) ==
	              -EINVAL,
	      "negative budget");
	CHECK(parse_anthropic_messages_request(req(R"(,"min_p":0.25,"repeat_penalty":1.5)"), p,
	                                       err) == 0 &&
	              p.min_p == 0.25f && p.repeat_penalty == 1.5f,
	      "min_p / repeat_penalty captured: " + err);
	CHECK(parse_anthropic_messages_request(req(""), p, err) == 0 && p.min_p < 0.0f &&
	              p.repeat_penalty < 0.0f,
	      "samplers default to the server's");
	for (const char *bad : {R"(,"min_p":2)", R"(,"min_p":"x")", R"(,"repeat_penalty":0)",
	                        R"(,"repeat_penalty":11)", R"(,"repeat_penalty":"x")"}) {
		CHECK(parse_anthropic_messages_request(req(bad), p, err) == -EINVAL,
		      std::string("rejects ") + bad);
	}
	std::printf("[PASS] anthropic_2a_translation (count_tokens, cache_control, thinking "
	            "budget, min_p, repeat_penalty)\n");
}

void test_responses_2a_translation()
{
	ResponsesParseResult p;
	std::string err;
	auto parse = [&](const std::string &extra) {
		const JsonValue j =
			parse_resp_json("HTTP/1.1 200 OK\r\n\r\n" +
		                        std::string(R"({"model":"m","input":"hi")") + extra + "}");
		return parse_openai_responses_request(j, p, err);
	};
	CHECK(parse("") == 0 && p.reasoning_effort.empty() && p.samplers.min_p < 0.0f &&
	              p.samplers.repeat_last_n == -2 &&
	              p.samplers.dry_allowed_length == UINT32_MAX &&
	              !p.samplers.has_dry_sequence_breakers,
	      "defaults: " + err);
	CHECK(parse(R"(,"reasoning":{"effort":"medium"})") == 0 && p.reasoning_effort == "medium" &&
	              p.enable_thinking == std::optional<bool>(true),
	      "the symbolic effort is preserved: " + err);
	CHECK(parse(R"(,"reasoning":{"effort":"none"})") == 0 && p.reasoning_effort == "none" &&
	              p.enable_thinking == std::optional<bool>(false),
	      "effort none");
	CHECK(parse(R"(,"min_p":0.1,"typical_p":0.9,"repeat_penalty":1.2,"repeat_last_n":32,"xtc_probability":0.5,"xtc_threshold":0.2,)"
	            R"("dry_multiplier":0.8,"dry_base":2,"dry_allowed_length":3,"dry_penalty_last_n":-1,"dry_sequence_breakers":["a","bc"])") ==
	                      0 &&
	              p.samplers.min_p == 0.1f && p.samplers.typical_p == 0.9f &&
	              p.samplers.repeat_penalty == 1.2f && p.samplers.repeat_last_n == 32 &&
	              p.samplers.xtc_probability == 0.5f && p.samplers.xtc_threshold == 0.2f &&
	              p.samplers.dry_multiplier == 0.8f && p.samplers.dry_base == 2.0f &&
	              p.samplers.dry_allowed_length == 3u && p.samplers.dry_penalty_last_n == -1 &&
	              p.samplers.has_dry_sequence_breakers &&
	              p.samplers.dry_sequence_breakers == std::vector<std::string>({"a", "bc"}),
	      "every sampler control is parsed: " + err);
	CHECK(parse(R"(,"min_p":null,"dry_sequence_breakers":null)") == 0 &&
	              p.samplers.min_p < 0.0f && !p.samplers.has_dry_sequence_breakers,
	      "nulls count as absent");
	CHECK(parse(R"(,"dry_sequence_breakers":[])") == 0 &&
	              p.samplers.has_dry_sequence_breakers &&
	              p.samplers.dry_sequence_breakers.empty(),
	      "an empty breaker list is explicit");
	struct Bad {
		const char *extra, *field;
	};
	for (const Bad &b :
	     {Bad{R"(,"min_p":"x")", "min_p"}, Bad{R"(,"typical_p":true)", "typical_p"},
	      Bad{R"(,"repeat_penalty":[])", "repeat_penalty"},
	      Bad{R"(,"repeat_last_n":1.5)", "repeat_last_n"},
	      Bad{R"(,"xtc_probability":{})", "xtc_probability"},
	      Bad{R"(,"dry_allowed_length":"2")", "dry_allowed_length"},
	      Bad{R"(,"dry_penalty_last_n":0.5)", "dry_penalty_last_n"},
	      Bad{R"(,"dry_sequence_breakers":"a")", "dry_sequence_breakers"},
	      Bad{R"(,"dry_sequence_breakers":[1])", "dry_sequence_breakers"}}) {
		CHECK(parse(b.extra) == -EINVAL && err.find(b.field) != std::string::npos,
		      std::string("rejects ") + b.extra + ": " + err);
	}
	std::printf("[PASS] responses_2a_translation (reasoning effort preserved, every sampler "
	            "control, type errors)\n");
}

/* A tiny Qwen3 scripted server: <think> a b c d e </think> h i. */

} /* namespace cinder::serve_test */
