/*
 * Cinder tests: tests/test_cinder_mcp_protocol.cpp
 *
 * Offline unit tests for MCP JSON-RPC 2.0 protocol dispatch and dual-mode
 * (NDJSON + Content-Length) POSIX stdio framing.
 */

#include "cli/cinder_mcp_protocol.h"

#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace cinder::cli;

namespace
{

JsonValue must_parse(const std::string &s)
{
	JsonValue v;
	std::string err;
	if (json_parse(s, v, &err) != 0) {
		std::fprintf(stderr, "json_parse failed: %s\ninput: %s\n", err.c_str(), s.c_str());
		std::abort();
	}
	return v;
}

void write_all(int fd, const std::string &s)
{
	size_t off = 0u;
	while (off < s.size()) {
		const ssize_t n = ::write(fd, s.data() + off, s.size() - off);
		assert(n > 0);
		off += static_cast<size_t>(n);
	}
}

std::string read_all(int fd)
{
	std::string out;
	char buf[1024];
	for (;;) {
		const ssize_t n = ::read(fd, buf, sizeof(buf));
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			break;
		out.append(buf, static_cast<size_t>(n));
	}
	return out;
}

void test_handshake_and_version_negotiation()
{
	McpServerConfig cfg;
	cfg.server_name = "cinder";
	cfg.server_version = "0.2.0-test";
	McpServer srv(cfg);

	assert(!srv.initialized());

	/* Pre-initialize tools/list is rejected with -32600. */
	auto pre_tools =
		srv.handle_message(must_parse(R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})"));
	assert(pre_tools.has_value());
	assert((*pre_tools)["error"]["code"].as_int() == kMcpErrInvalidRequest);
	assert((*pre_tools)["id"].as_int() == 1);

	/* Pre-initialize ping is allowed. */
	auto pre_ping =
		srv.handle_message(must_parse(R"({"jsonrpc":"2.0","id":"p1","method":"ping"})"));
	assert(pre_ping.has_value());
	assert((*pre_ping)["id"].as_string() == "p1");
	assert((*pre_ping)["result"].is_object());

	/* initialize missing protocolVersion -> -32602. */
	auto bad_init = srv.handle_message(
		must_parse(R"({"jsonrpc":"2.0","id":2,"method":"initialize","params":{}})"));
	assert(bad_init.has_value());
	assert((*bad_init)["error"]["code"].as_int() == kMcpErrInvalidParams);
	assert(!srv.initialized());

	/* Supported version echoed verbatim. */
	auto ok_init = srv.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":3,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"1"}}})"));
	assert(ok_init.has_value());
	assert(srv.initialized());
	assert((*ok_init)["result"]["protocolVersion"].as_string() == "2025-06-18");
	assert((*ok_init)["result"]["serverInfo"]["name"].as_string() == "cinder");
	assert((*ok_init)["result"]["serverInfo"]["version"].as_string() == "0.2.0-test");
	assert((*ok_init)["result"]["capabilities"]["tools"]["listChanged"].as_bool(true) == false);

	/* notifications/initialized emits no response. */
	auto notif = srv.handle_message(
		must_parse(R"({"jsonrpc":"2.0","method":"notifications/initialized"})"));
	assert(!notif.has_value());

	/* Unknown future version falls back to 2025-06-18. */
	McpServer srv2(cfg);
	auto fallback_init = srv2.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":"init-fb","method":"initialize","params":{"protocolVersion":"2099-01-01"}})"));
	assert(fallback_init.has_value());
	assert((*fallback_init)["result"]["protocolVersion"].as_string() == "2025-06-18");

	std::printf("[PASS] test_handshake_and_version_negotiation\n");
}

void test_jsonrpc_validation()
{
	McpServer srv;
	(void)srv.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-06-18"}})"));

	/* Batch array rejected on 2025-06-18 with -32600. */
	auto batch =
		srv.handle_message(must_parse(R"([{"jsonrpc":"2.0","id":1,"method":"ping"}])"));
	assert(batch.has_value());
	assert((*batch)["error"]["code"].as_int() == kMcpErrInvalidRequest);
	assert((*batch)["id"].is_null());

	/* Batch array supported on negotiated 2025-03-26 (notifications omitted, initialize rejected). */
	McpServer srv_batch;
	(void)srv_batch.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-03-26"}})"));
	auto b_ok = srv_batch.handle_message(must_parse(
		R"([{"jsonrpc":"2.0","id":1,"method":"ping"},{"jsonrpc":"2.0","method":"notifications/initialized"},{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}])"));
	assert(b_ok.has_value() && b_ok->is_array() && b_ok->as_array().size() == 2u);
	assert((*b_ok).as_array()[0]["id"].as_int() == 1 &&
	       (*b_ok).as_array()[0]["result"].is_object());
	assert((*b_ok).as_array()[1]["id"].as_int() == 2 &&
	       (*b_ok).as_array()[1]["error"]["code"].as_int() == kMcpErrInvalidRequest);
	/* Notification-only batch returns nullopt; empty batch returns -32600. */
	assert(!srv_batch
	                .handle_message(must_parse(
				R"([{"jsonrpc":"2.0","method":"notifications/cancelled"}])"))
	                .has_value());
	auto b_empty = srv_batch.handle_message(must_parse("[]"));
	assert(b_empty.has_value() &&
	       (*b_empty)["error"]["code"].as_int() == kMcpErrInvalidRequest);

	/* Wrong jsonrpc version -> -32600. */
	auto bad_ver =
		srv.handle_message(must_parse(R"({"jsonrpc":"1.0","id":7,"method":"ping"})"));
	assert(bad_ver.has_value());
	assert((*bad_ver)["error"]["code"].as_int() == kMcpErrInvalidRequest);
	assert((*bad_ver)["id"].as_int() == 7);

	/* Invalid id types (null, bool, float, array) -> -32600 with null id. */
	for (const char *raw : {
		     R"({"jsonrpc":"2.0","id":null,"method":"ping"})",
		     R"({"jsonrpc":"2.0","id":true,"method":"ping"})",
		     R"({"jsonrpc":"2.0","id":1.5,"method":"ping"})",
		     R"({"jsonrpc":"2.0","id":[1],"method":"ping"})",
	     }) {
		auto r = srv.handle_message(must_parse(raw));
		assert(r.has_value());
		assert((*r)["error"]["code"].as_int() == kMcpErrInvalidRequest);
		assert((*r)["id"].is_null());
	}

	/* Unknown method request -> -32601; unknown notification -> nullopt. */
	auto unk = srv.handle_message(must_parse(R"({"jsonrpc":"2.0","id":9,"method":"no/such"})"));
	assert(unk.has_value());
	assert((*unk)["error"]["code"].as_int() == kMcpErrMethodNotFound);
	assert(!srv.handle_message(must_parse(R"({"jsonrpc":"2.0","method":"no/such"})"))
	                .has_value());

	std::printf("[PASS] test_jsonrpc_validation\n");
}

void test_tools_and_read_only()
{
	auto register_sample_tools = [](McpServer &s) {
		JsonValue echo_schema = JsonValue::make_object();
		echo_schema["type"] = "object";
		echo_schema["properties"] = JsonValue::make_object();
		McpToolDef echo;
		echo.name = "echo";
		echo.description = "Echoes text";
		echo.input_schema = echo_schema;
		echo.mutating = false;
		echo.handler = [](const JsonValue &args) -> McpToolResult {
			const JsonValue *t = args.find("text");
			if (!t || !t->is_string()) {
				McpToolResult r;
				r.is_error = true;
				r.text = "missing text";
				return r;
			}
			JsonValue structured = JsonValue::make_object();
			structured["echoed"] = t->as_string();
			McpToolResult r;
			r.is_error = false;
			r.text = json_stringify(structured);
			r.structured = std::move(structured);
			return r;
		};
		s.register_tool(std::move(echo));

		McpToolDef mut;
		mut.name = "mutate";
		mut.description = "Mutates state";
		mut.mutating = true;
		mut.destructive = true;
		mut.open_world = true;
		mut.handler = [](const JsonValue &) -> McpToolResult {
			McpToolResult r;
			r.text = "mutated";
			return r;
		};
		s.register_tool(std::move(mut));

		McpToolDef boom;
		boom.name = "boom";
		boom.description = "Throws";
		boom.handler = [](const JsonValue &) -> McpToolResult {
			throw std::runtime_error("kaboom");
		};
		s.register_tool(std::move(boom));
	};

	/* Read-write server */
	McpServer rw;
	register_sample_tools(rw);
	(void)rw.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}})"));

	auto list =
		rw.handle_message(must_parse(R"({"jsonrpc":"2.0","id":2,"method":"tools/list"})"));
	assert(list.has_value());
	assert((*list)["result"]["tools"].as_array().size() == 3u);
	assert((*list)["result"]["tools"].as_array()[1]["annotations"]["destructiveHint"].as_bool(
		       false) == true);
	assert((*list)["result"]["tools"].as_array()[1]["annotations"]["openWorldHint"].as_bool(
		       false) == true);

	auto call_ok = rw.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"echo","arguments":{"text":"hi"}}})"));
	assert(call_ok.has_value());
	assert((*call_ok)["result"]["isError"].as_bool(true) == false);
	assert((*call_ok)["result"]["structuredContent"]["echoed"].as_string() == "hi");
	assert((*call_ok)["result"]["content"].as_array()[0]["text"].as_string().find("hi") !=
	       std::string::npos);

	auto call_err = rw.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"echo","arguments":{}}})"));
	assert(call_err.has_value());
	assert((*call_err)["result"]["isError"].as_bool(false) == true);
	assert((*call_err)["result"].find("structuredContent") == nullptr);

	auto call_mut = rw.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mutate"}})"));
	assert(call_mut.has_value());
	assert((*call_mut)["result"]["isError"].as_bool(true) == false);
	assert((*call_mut)["result"]["content"].as_array()[0]["text"].as_string() == "mutated");

	auto call_unk = rw.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"nope"}})"));
	assert(call_unk.has_value());
	assert((*call_unk)["error"]["code"].as_int() == kMcpErrInvalidParams);

	auto call_boom = rw.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"boom"}})"));
	assert(call_boom.has_value());
	assert((*call_boom)["error"]["code"].as_int() == kMcpErrInternal);

	/* Read-only server hides mutating tools and rejects direct calls with isError:true */
	McpServerConfig ro_cfg;
	ro_cfg.read_only = true;
	McpServer ro(ro_cfg);
	register_sample_tools(ro);
	(void)ro.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}})"));

	auto ro_list =
		ro.handle_message(must_parse(R"({"jsonrpc":"2.0","id":2,"method":"tools/list"})"));
	assert(ro_list.has_value());
	const auto &ro_tools = (*ro_list)["result"]["tools"].as_array();
	assert(ro_tools.size() == 2u);
	for (const auto &t : ro_tools)
		assert(t.find("name")->as_string() != "mutate");

	auto ro_call_mut = ro.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mutate"}})"));
	assert(ro_call_mut.has_value());
	assert((*ro_call_mut)["result"]["isError"].as_bool(false) == true);
	assert((*ro_call_mut)["result"]["content"].as_array()[0]["text"].as_string().find(
		       "--read-only") != std::string::npos);

	std::printf("[PASS] test_tools_and_read_only\n");
}

void test_resources()
{
	McpServer srv;
	McpResourceDef r;
	r.uri = "cinder://status";
	r.name = "Cinder Status";
	r.description = "Current status";
	r.mime_type = "application/json";
	r.handler = [](McpResourceContent &out, std::string *) -> int {
		out.text = R"({"ok":true})";
		return 0;
	};
	srv.register_resource(std::move(r));

	McpResourceDef failing;
	failing.uri = "cinder://broken";
	failing.name = "Broken";
	failing.handler = [](McpResourceContent &, std::string *err) -> int {
		if (err)
			*err = "disk unavailable";
		return -EIO;
	};
	srv.register_resource(std::move(failing));

	(void)srv.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}})"));

	auto list = srv.handle_message(
		must_parse(R"({"jsonrpc":"2.0","id":2,"method":"resources/list"})"));
	assert(list.has_value());
	assert((*list)["result"]["resources"].as_array().size() == 2u);

	auto read_ok = srv.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri":"cinder://status"}})"));
	assert(read_ok.has_value());
	assert((*read_ok)["result"]["contents"].as_array().size() == 1u);
	assert((*read_ok)["result"]["contents"].as_array()[0]["text"].as_string() ==
	       R"({"ok":true})");

	auto read_missing = srv.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":4,"method":"resources/read","params":{"uri":"cinder://none"}})"));
	assert(read_missing.has_value());
	assert((*read_missing)["error"]["code"].as_int() == kMcpErrResourceNotFound);

	auto read_fail = srv.handle_message(must_parse(
		R"({"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"cinder://broken"}})"));
	assert(read_fail.has_value());
	assert((*read_fail)["error"]["code"].as_int() == kMcpErrInternal);

	std::printf("[PASS] test_resources\n");
}

void test_stdio_framing_ndjson_and_content_length()
{
	/* 1. NDJSON pipelined multi-frame + malformed JSON recovery */
	{
		int in_pipe[2] = {-1, -1};
		int out_pipe[2] = {-1, -1};
		assert(::pipe(in_pipe) == 0 && ::pipe(out_pipe) == 0);

		const std::string input =
			"\n\r\n"
			R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}})"
			"\n"
			R"({"jsonrpc":"2.0","method":"notifications/initialized"})"
			"\r\n"
			"{not valid json\n"
			R"({"jsonrpc":"2.0","id":2,"method":"ping"})"
			"\n";
		write_all(in_pipe[1], input);
		::close(in_pipe[1]);

		McpServer srv;
		const int rc = run_mcp_stdio_loop(srv, in_pipe[0], out_pipe[1]);
		assert(rc == 0);
		::close(in_pipe[0]);
		::close(out_pipe[1]);

		const std::string output = read_all(out_pipe[0]);
		::close(out_pipe[0]);
		std::vector<std::string> lines;
		size_t pos = 0u;
		while (pos < output.size()) {
			const size_t nl = output.find('\n', pos);
			assert(nl != std::string::npos);
			lines.push_back(output.substr(pos, nl - pos));
			pos = nl + 1u;
		}
		assert(lines.size() == 3u);
		assert(must_parse(lines[0])["id"].as_int() == 1);
		assert(must_parse(lines[1])["error"]["code"].as_int() == kMcpErrParse);
		assert(must_parse(lines[1])["id"].is_null());
		assert(must_parse(lines[2])["id"].as_int() == 2);
		assert(must_parse(lines[2])["result"].is_object());
	}

	/* 2. Content-Length framing delivered 1 byte at a time with case-insensitive header */
	{
		int in_pipe[2] = {-1, -1};
		int out_pipe[2] = {-1, -1};
		assert(::pipe(in_pipe) == 0 && ::pipe(out_pipe) == 0);

		const std::string body1 =
			R"({"jsonrpc":"2.0","id":"c1","method":"initialize","params":{"protocolVersion":"2024-11-05"}})";
		const std::string body2 = R"({"jsonrpc":"2.0","id":"c2","method":"ping"})";
		const std::string wire = "content-length: " + std::to_string(body1.size()) +
		                         "\r\nX-Extra: ok\r\n\r\n" + body1 +
		                         "Content-Length: " + std::to_string(body2.size()) +
		                         "\r\n\r\n" + body2;

		std::thread writer([&]() {
			for (char c : wire) {
				const ssize_t n = ::write(in_pipe[1], &c, 1u);
				assert(n == 1);
			}
			::close(in_pipe[1]);
		});

		McpServer srv;
		const int rc = run_mcp_stdio_loop(srv, in_pipe[0], out_pipe[1]);
		writer.join();
		assert(rc == 0);
		::close(in_pipe[0]);
		::close(out_pipe[1]);

		McpFrameReader reader(out_pipe[0]);
		std::string p1, p2, p3;
		McpFramingMode m1 = McpFramingMode::Auto, m2 = McpFramingMode::Auto,
			       m3 = McpFramingMode::Auto;
		assert(reader.read_frame(p1, m1) == 1 && m1 == McpFramingMode::ContentLength);
		assert(reader.read_frame(p2, m2) == 1 && m2 == McpFramingMode::ContentLength);
		assert(reader.read_frame(p3, m3) == 0);
		::close(out_pipe[0]);

		assert(must_parse(p1)["id"].as_string() == "c1");
		assert(must_parse(p1)["result"]["protocolVersion"].as_string() == "2024-11-05");
		assert(must_parse(p2)["id"].as_string() == "c2");
		assert(must_parse(p2)["result"].is_object());
	}

	/* 3. Oversized frame rejected cleanly with -E2BIG and parse error envelope */
	{
		int in_pipe[2] = {-1, -1};
		int out_pipe[2] = {-1, -1};
		assert(::pipe(in_pipe) == 0 && ::pipe(out_pipe) == 0);

		const std::string big(300u, 'a');
		const std::string frame =
			"Content-Length: " + std::to_string(big.size()) + "\r\n\r\n" + big;
		write_all(in_pipe[1], frame);
		::close(in_pipe[1]);

		McpServer srv;
		const int rc = run_mcp_stdio_loop(srv, in_pipe[0], out_pipe[1], nullptr, 128u);
		assert(rc == -E2BIG);
		::close(in_pipe[0]);
		::close(out_pipe[1]);

		McpFrameReader reader(out_pipe[0]);
		std::string err_payload;
		McpFramingMode mode = McpFramingMode::Auto;
		assert(reader.read_frame(err_payload, mode) == 1);
		assert(must_parse(err_payload)["error"]["code"].as_int() == kMcpErrParse);
		::close(out_pipe[0]);
	}

	/* 4. write_mcp_frame rejects raw CR/LF in NDJSON mode */
	{
		int p[2] = {-1, -1};
		assert(::pipe(p) == 0);
		std::string werr;
		assert(write_mcp_frame(p[1], "{\"a\":1}\n{\"b\":2}", McpFramingMode::Ndjson,
		                       &werr) == -EINVAL);
		assert(write_mcp_frame(p[1], "{\"a\":1}\r", McpFramingMode::Ndjson, &werr) ==
		       -EINVAL);
		::close(p[0]);
		::close(p[1]);
	}

	/* 5. Oversized NDJSON line, duplicate/invalid Content-Length, premature EOF, and stop_flag */
	{
		int p[2] = {-1, -1};
		assert(::pipe(p) == 0);
		write_all(p[1], "{" + std::string(200u, 'x') + "}\n");
		::close(p[1]);
		McpFrameReader reader(p[0], 64u);
		std::string payload, err;
		McpFramingMode mode = McpFramingMode::Auto;
		assert(reader.read_frame(payload, mode, nullptr, &err) == -E2BIG);
		::close(p[0]);
	}
	{
		int p[2] = {-1, -1};
		assert(::pipe(p) == 0);
		write_all(p[1], "Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}");
		::close(p[1]);
		McpFrameReader reader(p[0]);
		std::string payload, err;
		McpFramingMode mode = McpFramingMode::Auto;
		assert(reader.read_frame(payload, mode, nullptr, &err) == -EINVAL);
		::close(p[0]);
	}
	{
		int p[2] = {-1, -1};
		assert(::pipe(p) == 0);
		write_all(p[1], "Content-Length: 20\r\n\r\n{\"short\":1}");
		::close(p[1]);
		McpFrameReader reader(p[0]);
		std::string payload, err;
		McpFramingMode mode = McpFramingMode::Auto;
		assert(reader.read_frame(payload, mode, nullptr, &err) == -EIO);
		::close(p[0]);
	}
	{
		int in_pipe[2] = {-1, -1};
		int out_pipe[2] = {-1, -1};
		assert(::pipe(in_pipe) == 0 && ::pipe(out_pipe) == 0);
		volatile sig_atomic_t stop = 1;
		McpServer srv;
		assert(run_mcp_stdio_loop(srv, in_pipe[0], out_pipe[1], &stop) == 0);
		::close(in_pipe[0]);
		::close(in_pipe[1]);
		::close(out_pipe[0]);
		::close(out_pipe[1]);
	}

	std::printf("[PASS] test_stdio_framing_ndjson_and_content_length\n");
}

} /* namespace */

int main()
{
	test_handshake_and_version_negotiation();
	test_jsonrpc_validation();
	test_tools_and_read_only();
	test_resources();
	test_stdio_framing_ndjson_and_content_length();
	std::printf("test_cinder_mcp_protocol: ALL PASSED\n");
	return 0;
}
