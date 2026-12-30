/*
 * Cinder: tests/test_http_transport.cpp
 *
 * Comprehensive offline + ASan unit tests for engine/http_transport.{h,cpp}:
 * strict RFC 9112 request/response header parsing & smuggling rejection,
 * IncrementalChunkDecoder, SseFrameParser, response/chunked writers,
 * constant-time bearer auth, explicit HttpReplyContext CORS, loopback/DNS-rebind
 * guards, and media body-limit calculation.
 */
#include "base/http_transport.h"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder::http;

namespace
{

int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define CHECK_EQ(a, b)                                                                             \
	do {                                                                                       \
		auto _a = (a);                                                                     \
		auto _b = (b);                                                                     \
		if (!(_a == _b)) {                                                                 \
			std::fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #a,     \
			             #b);                                                          \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define CHECK_STR(a, b)                                                                            \
	do {                                                                                       \
		std::string _a = (a);                                                              \
		std::string _b = (b);                                                              \
		if (_a != _b) {                                                                    \
			std::fprintf(stderr, "FAIL %s:%d:\n  got:  [%s]\n  want: [%s]\n",          \
			             __FILE__, __LINE__, _a.c_str(), _b.c_str());                  \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

struct SocketPair {
	int fds[2]{-1, -1};
	SocketPair()
	{
		CHECK_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
	}
	~SocketPair()
	{
		if (fds[0] >= 0)
			::close(fds[0]);
		if (fds[1] >= 0)
			::close(fds[1]);
	}
	void close_client()
	{
		if (fds[1] >= 0) {
			::close(fds[1]);
			fds[1] = -1;
		}
	}
	void close_server()
	{
		if (fds[0] >= 0) {
			::close(fds[0]);
			fds[0] = -1;
		}
	}
};

std::string read_all_fd_until_eof(int fd)
{
	std::string out;
	char buf[1024];
	for (;;) {
		ssize_t n = ::read(fd, buf, sizeof(buf));
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			break;
		out.append(buf, static_cast<size_t>(n));
	}
	return out;
}

void test_validators()
{
	CHECK(!has_bare_cr_or_lf("hello world"));
	CHECK(has_bare_cr_or_lf("hello\rworld"));
	CHECK(has_bare_cr_or_lf("hello\nworld"));
	CHECK(has_bare_cr_or_lf("\n"));

	CHECK(is_valid_http_header_name("Host"));
	CHECK(is_valid_http_header_name("X-Api-Key"));
	CHECK(is_valid_http_header_name("x_custom!#$%&'*+-.^_`|~09"));
	CHECK(!is_valid_http_header_name(""));
	CHECK(!is_valid_http_header_name("Host "));
	CHECK(!is_valid_http_header_name(" Host"));
	CHECK(!is_valid_http_header_name("X:Y"));
	CHECK(!is_valid_http_header_name("X\tY"));
	CHECK(!is_valid_http_header_name("X\x7fY"));
	CHECK(!is_valid_http_header_name("Bad(Name)"));

	CHECK(is_valid_http_origin_literal("http://localhost:3000"));
	CHECK(is_valid_http_origin_literal("HTTPS://app.example.com:8443"));
	CHECK(is_valid_http_origin_literal("http://[::1]:5173"));
	CHECK(!is_valid_http_origin_literal(""));
	CHECK(!is_valid_http_origin_literal("ftp://localhost"));
	CHECK(!is_valid_http_origin_literal("http://localhost/path"));
	CHECK(!is_valid_http_origin_literal("http://localhost?q=1"));
	CHECK(!is_valid_http_origin_literal("http://localhost#frag"));
	CHECK(!is_valid_http_origin_literal("http://user@localhost"));
	CHECK(!is_valid_http_origin_literal("http://localhost\\bad"));
	CHECK(!is_valid_http_origin_literal("http://local host"));
}

void test_parse_request_head_valid_and_smuggling()
{
	/* Valid request with query string, mixed-case headers, OWS trimming, and multi-value header */
	{
		HttpRequest req;
		bool chunked = false, has_cl = false;
		size_t cl = 0u;
		std::string err;
		const char *raw = "POST /v1/chat/completions?stream=true HTTP/1.1\r\n"
				  "Host:   localhost:8080  \r\n"
				  "Content-Length:\t42\t\r\n"
				  "Accept: application/json\r\n"
				  "Accept: text/event-stream\r\n";
		CHECK_EQ(parse_http_request_head(raw, req, chunked, has_cl, cl, &err), 0);
		CHECK_STR(req.method, "POST");
		CHECK_STR(req.target, "/v1/chat/completions?stream=true");
		CHECK_STR(req.path, "/v1/chat/completions");
		CHECK_STR(req.query, "stream=true");
		CHECK_STR(req.version, "HTTP/1.1");
		CHECK(!chunked);
		CHECK(has_cl);
		CHECK_EQ(cl, 42u);
		CHECK_STR(req.headers["host"], "localhost:8080");
		CHECK_STR(req.headers["accept"], "application/json, text/event-stream");
	}

	/* Valid trailing CRLFCRLF is also accepted by parse_http_request_head */
	{
		HttpRequest req;
		bool chunked = false, has_cl = false;
		size_t cl = 0u;
		CHECK_EQ(parse_http_request_head("GET /health HTTP/1.1\r\nHost: "
		                                 "localhost\r\nTransfer-Encoding: Chunked\r\n\r\n",
		                                 req, chunked, has_cl, cl),
		         0);
		CHECK(chunked);
		CHECK(!has_cl);
		CHECK_EQ(cl, 0u);
	}

	/* Bare LF and bare CR -> 400 */
	auto expect_req_err = [](std::string_view raw, int want_code) {
		HttpRequest req;
		bool chunked = false, has_cl = false;
		size_t cl = 0u;
		std::string err;
		CHECK_EQ(parse_http_request_head(raw, req, chunked, has_cl, cl, &err), want_code);
	};

	expect_req_err("GET /health HTTP/1.1\nHost: localhost\r\n", 400);
	expect_req_err("GET /health HTTP/1.1\rHost: localhost\r\n", 400);
	expect_req_err("GET /health HTTP/1.1\r\nHost: localhost\nX-Test: 1", 400);
	expect_req_err("GET /health HTTP/1.1\r\nHost: foo\rbar", 400);

	/* Colon-less header line -> 400 */
	expect_req_err("GET /health HTTP/1.1\r\nHost: localhost\r\nBadHeaderLine\r\n", 400);

	/* Invalid header name (space before colon, CTLs) -> 400 */
	expect_req_err("GET /health HTTP/1.1\r\nHost : localhost\r\n", 400);
	expect_req_err("GET /health HTTP/1.1\r\nBad\x01Name: val\r\n", 400);
	expect_req_err("GET /health HTTP/1.1\r\n: empty-name\r\n", 400);

	/* Request-line edge cases */
	expect_req_err("", 400);
	expect_req_err("GET /health\r\nHost: localhost", 400);
	expect_req_err("GET  /health HTTP/1.1\r\nHost: localhost", 400);
	expect_req_err("GET /health HTTP/2.0\r\nHost: localhost", 505);
	expect_req_err("GET /health NOTHTTP/1.1\r\nHost: localhost", 400);

	/* Transfer-Encoding + Content-Length smuggling (RFC 9112 §6.3) -> 400 */
	expect_req_err("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
	               "Transfer-Encoding: chunked\r\nContent-Length: 4\r\n",
	               400);
	expect_req_err("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
	               "Content-Length: 4\r\nTransfer-Encoding: chunked\r\n",
	               400);

	/* Non-chunked / substring Transfer-Encoding -> rejected (400 / 501), never substring-matched */
	{
		HttpRequest req;
		bool chunked = false, has_cl = false;
		size_t cl = 0u;
		int rc1 =
			parse_http_request_head("POST /v1/chat HTTP/1.1\r\nHost: "
		                                "localhost\r\nTransfer-Encoding: gzip, chunked\r\n",
		                                req, chunked, has_cl, cl);
		CHECK(rc1 == 400 || rc1 == 501);
		int rc2 = parse_http_request_head("POST /v1/chat HTTP/1.1\r\nHost: "
		                                  "localhost\r\nTransfer-Encoding: x-chunked\r\n",
		                                  req, chunked, has_cl, cl);
		CHECK(rc2 == 400 || rc2 == 501);
	}

	/* Duplicate differing / identical Content-Length -> 400 */
	expect_req_err("POST /v1/chat HTTP/1.1\r\nHost: localhost\r\n"
	               "Content-Length: 4\r\nContent-Length: 8\r\n",
	               400);
	expect_req_err("POST /v1/chat HTTP/1.1\r\nHost: localhost\r\n"
	               "Content-Length: 4\r\nContent-Length: 4\r\n",
	               400);
	expect_req_err("POST /v1/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: +4\r\n", 400);
	expect_req_err("POST /v1/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: -1\r\n", 400);

	/* Duplicate security headers -> 400 */
	expect_req_err("GET /health HTTP/1.1\r\nHost: localhost\r\nHost: evil.com\r\n", 400);
	expect_req_err("GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer "
	               "a\r\nAuthorization: Bearer b\r\n",
	               400);

	/* Oversized header block -> 413 */
	std::string big_hdr = "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Pad: " +
	                      std::string(kMaxHttpHeaderBytes + 64u, 'a') + "\r\n";
	expect_req_err(big_hdr, 413);
}

void test_read_http_request_socketpair()
{
	/* Chunked POST with Expect: 100-continue, chunk extensions, and trailers */
	{
		SocketPair sp;
		std::thread client([&]() {
			const char *head = "POST /v1/chat/completions HTTP/1.1\r\n"
					   "Host: localhost\r\n"
					   "Expect: 100-continue\r\n"
					   "Transfer-Encoding: chunked\r\n\r\n";
			CHECK(send_all_fd(sp.fds[1], head, std::strlen(head)));
			char cont[64]{};
			const ssize_t n = ::recv(sp.fds[1], cont, sizeof(cont), 0);
			CHECK(n > 0);
			CHECK(std::string(cont, static_cast<size_t>(n)).find("100 Continue") !=
			      std::string::npos);
			const char *chunks = "5;ext=1\r\nhello\r\n"
					     "6\r\n world\r\n"
					     "0;last=yes\r\n"
					     "X-Trailer: done\r\n\r\n";
			CHECK(send_all_fd(sp.fds[1], chunks, std::strlen(chunks)));
		});

		HttpRequest req;
		std::string err;
		CHECK_EQ(read_http_request(sp.fds[0], req, 1024u, 5000, &err), 0);
		CHECK_STR(req.body, "hello world");
		client.join();
	}

	/* Bare LF sent without closing write half -> immediate 400 without hanging */
	{
		SocketPair sp;
		const char *bad = "GET /health HTTP/1.1\nHost: localhost\n\n";
		CHECK(send_all_fd(sp.fds[1], bad, std::strlen(bad)));
		HttpRequest req;
		CHECK_EQ(read_http_request(sp.fds[0], req, 1024u, 5000), 400);
	}

	/* Content-Length exceeding max_body_bytes -> 413 */
	{
		SocketPair sp;
		const char *big =
			"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2048\r\n\r\n";
		CHECK(send_all_fd(sp.fds[1], big, std::strlen(big)));
		HttpRequest req;
		CHECK_EQ(read_http_request(sp.fds[0], req, 1024u, 5000), 413);
	}
}

void test_response_head_parser_and_reader()
{
	/* Valid response head + leftover body bytes preserved in io_buf */
	{
		SocketPair sp;
		const char *resp = "HTTP/1.1 200 OK\r\n"
				   "Content-Type: application/json\r\n"
				   "Content-Length: 11\r\n"
				   "Connection: close\r\n\r\n"
				   "{\"ok\":true}";
		CHECK(send_all_fd(sp.fds[1], resp, std::strlen(resp)));
		sp.close_client();

		std::string io_buf;
		HttpResponseHead head;
		std::string err;
		CHECK_EQ(read_http_response_head(sp.fds[0], io_buf, head, 5000, nullptr, &err), 0);
		CHECK_EQ(head.status_code, 200);
		CHECK_STR(head.status_text, "OK");
		CHECK(head.has_content_length);
		CHECK_EQ(head.content_length, 11u);
		CHECK(!head.chunked);
		CHECK(head.connection_close);
		CHECK_STR(io_buf, "{\"ok\":true}");
	}

	/* Smuggling / malformed response heads rejected */
	{
		HttpResponseHead h;
		CHECK(parse_http_response_head("HTTP/1.1 200 OK\r\nTransfer-Encoding: "
		                               "chunked\r\nContent-Length: 5\r\n",
		                               h) < 0);
		CHECK(parse_http_response_head(
			      "HTTP/1.1 200 OK\r\nTransfer-Encoding: x-chunked\r\n", h) < 0);
		CHECK(parse_http_response_head(
			      "HTTP/1.1 200 OK\r\nContent-Length: 4\r\nContent-Length: 8\r\n", h) <
		      0);
		CHECK(parse_http_response_head("HTTP/1.1 200 OK\r\nBadLineNoColon\r\n", h) < 0);
		CHECK(parse_http_response_head("HTTP/1.1 200 OK\nContent-Length: 0\r\n", h) < 0);
	}

	/* Cancellation flag triggers -ECANCELED */
	{
		SocketPair sp;
		volatile sig_atomic_t cancel = 1;
		std::string io_buf;
		HttpResponseHead head;
		CHECK_EQ(read_http_response_head(sp.fds[0], io_buf, head, 5000, &cancel),
		         -ECANCELED);
	}
}

void test_incremental_chunk_decoder()
{
	/* Byte-by-byte feeding with extensions and trailers */
	{
		IncrementalChunkDecoder dec;
		std::string out;
		std::string err;
		const std::string wire = "5;foo=bar\r\nhello\r\n"
					 "6\r\n world\r\n"
					 "0;end=1\r\n"
					 "X-Trailer-A: alpha\r\n"
					 "X-Trailer-B: beta\r\n"
					 "\r\n";
		for (size_t i = 0; i < wire.size(); ++i) {
			auto st = dec.feed(std::string_view(&wire[i], 1u), out, SIZE_MAX, &err);
			if (i + 1 < wire.size()) {
				CHECK_EQ(st, IncrementalChunkDecoder::Status::NeedMore);
			} else {
				CHECK_EQ(st, IncrementalChunkDecoder::Status::Done);
			}
		}
		CHECK(dec.finished());
		CHECK_EQ(dec.decoded_bytes(), 11u);
		CHECK_STR(out, "hello world");
	}

	/* Missing \r\n after chunk payload -> Error */
	{
		IncrementalChunkDecoder dec;
		std::string out;
		CHECK_EQ(dec.feed("2\r\nhiXX0\r\n\r\n", out),
		         IncrementalChunkDecoder::Status::Error);
		CHECK(!dec.finished());
	}

	/* Bare LF on chunk size line or trailer -> Error */
	{
		IncrementalChunkDecoder dec1, dec2;
		std::string out;
		CHECK_EQ(dec1.feed("2\nhi\r\n0\r\n\r\n", out),
		         IncrementalChunkDecoder::Status::Error);
		CHECK_EQ(dec2.feed("2\r\nhi\r\n0\r\nX-Bad: 1\n\r\n", out),
		         IncrementalChunkDecoder::Status::Error);
	}

	/* Invalid trailer header without colon -> Error */
	{
		IncrementalChunkDecoder dec;
		std::string out;
		CHECK_EQ(dec.feed("0\r\nBadTrailer\r\n\r\n", out),
		         IncrementalChunkDecoder::Status::Error);
	}

	/* Leading whitespace before chunk-size hex must be rejected (RFC 9112 §7.1) */
	{
		IncrementalChunkDecoder dec;
		std::string out;
		CHECK_EQ(dec.feed(" 5\r\nhello\r\n0\r\n\r\n", out),
		         IncrementalChunkDecoder::Status::Error);
	}

	/* Enforces max_decoded_bytes cap cleanly */
	{
		IncrementalChunkDecoder dec;
		std::string out;
		CHECK_EQ(dec.feed("5\r\nhello\r\n5\r\nworld\r\n0\r\n\r\n", out, 8u),
		         IncrementalChunkDecoder::Status::Error);
	}

	/* read_chunked_body returns 413 when body exceeds max_body_bytes */
	{
		SocketPair sp;
		const char *wire = "6\r\n123456\r\n0\r\n\r\n";
		CHECK(send_all_fd(sp.fds[1], wire, std::strlen(wire)));
		std::string io_buf;
		size_t cursor = 0u;
		std::string body;
		CHECK_EQ(read_chunked_body(sp.fds[0], io_buf, cursor, body, 4u, 5000), 413);
	}
}

void test_sse_frame_parser()
{
	/* Multi-line data, CRLF vs LF, comments, event + id, split across 1-byte chunks */
	{
		SseFrameParser parser;
		std::vector<SseEvent> events;
		const std::string stream = ": keepalive ping\r\n"
					   "event: delta\r\n"
					   "id: 42\r\n"
					   "data: line1\r\n"
					   "data: line2\r\n\r\n"
					   "data: second\n\n"
					   "event: done\rdata: [DONE]\r\n\r\n";

		for (size_t i = 0; i < stream.size(); ++i) {
			parser.feed(std::string_view(&stream[i], 1u), [&](const SseEvent &ev) {
				events.push_back(ev);
				return ev.data != "[DONE]";
			});
		}
		parser.flush([&](const SseEvent &ev) {
			events.push_back(ev);
			return true;
		});

		CHECK_EQ(events.size(), 3u);
		CHECK_STR(events[0].event, "delta");
		CHECK_STR(events[0].id, "42");
		CHECK_STR(events[0].data, "line1\nline2");
		CHECK_STR(events[1].event, "");
		CHECK_STR(events[1].id, "");
		CHECK_STR(events[1].data, "second");
		CHECK_STR(events[2].event, "done");
		CHECK_STR(events[2].data, "[DONE]");
	}

	/* flush() delivers trailing buffered event without final blank line */
	{
		SseFrameParser parser;
		std::vector<SseEvent> events;
		parser.feed("data: final-no-blank", [&](const SseEvent &ev) {
			events.push_back(ev);
			return true;
		});
		CHECK_EQ(events.size(), 0u);
		parser.flush([&](const SseEvent &ev) {
			events.push_back(ev);
			return true;
		});
		CHECK_EQ(events.size(), 1u);
		CHECK_STR(events[0].data, "final-no-blank");
	}

	/* WHATWG SSE §9.2.6: blank line without data clears buffered event/id fields */
	{
		SseFrameParser parser;
		std::vector<SseEvent> events;
		parser.feed("event: ping\n\ndata: payload\n\n", [&](const SseEvent &ev) {
			events.push_back(ev);
			return true;
		});
		CHECK_EQ(events.size(), 1u);
		CHECK_STR(events[0].event, "");
		CHECK_STR(events[0].data, "payload");
	}

	/* pending_bytes() tracks unterminated lines and buffered event fields until dispatched/cleared */
	{
		SseFrameParser parser;
		std::vector<SseEvent> events;
		auto cb = [&](const SseEvent &ev) {
			events.push_back(ev);
			return true;
		};
		CHECK_EQ(parser.pending_bytes(), 0u);
		parser.feed("data: abc", cb); /* 9 bytes in line_buf_ */
		CHECK_EQ(parser.pending_bytes(), 9u);
		parser.feed("\n", cb); /* cur_.data == "abc" */
		CHECK_EQ(parser.pending_bytes(), 3u);
		parser.feed("event: delta\nid: 42\n", cb); /* +5 + 2 = 10 */
		CHECK_EQ(parser.pending_bytes(), 10u);
		parser.feed("\n", cb); /* dispatches event and resets pending_bytes() */
		CHECK_EQ(events.size(), 1u);
		CHECK_EQ(parser.pending_bytes(), 0u);

		parser.feed("event: orphan\n", cb);
		CHECK_EQ(parser.pending_bytes(), 6u);
		parser.feed("\n", cb); /* blank line without data clears cur_ */
		CHECK_EQ(events.size(), 1u);
		CHECK_EQ(parser.pending_bytes(), 0u);
	}

	/* Optional on_comment callback preserves keep-alive and arbitrary SSE comments */
	{
		SseFrameParser parser;
		std::vector<SseEvent> events;
		std::vector<std::string> comments;
		const std::string stream = ": keep-alive\n\n"
					   ":\n"
					   "data: hello\n\n"
					   ": trailing-no-nl";
		parser.feed(
			stream,
			[&](const SseEvent &ev) {
				events.push_back(ev);
				return true;
			},
			[&](std::string_view comment) {
				comments.emplace_back(comment);
				return true;
			});
		parser.flush(
			[&](const SseEvent &ev) {
				events.push_back(ev);
				return true;
			},
			[&](std::string_view comment) {
				comments.emplace_back(comment);
				return true;
			});
		CHECK_EQ(events.size(), 1u);
		CHECK_STR(events[0].data, "hello");
		CHECK_EQ(comments.size(), 3u);
		CHECK_STR(comments[0], " keep-alive");
		CHECK_STR(comments[1], "");
		CHECK_STR(comments[2], " trailing-no-nl");
	}

	/* Returning false from on_comment stops further SSE parsing */
	{
		SseFrameParser parser;
		std::vector<SseEvent> events;
		std::vector<std::string> comments;
		parser.feed(
			": stop-here\ndata: should-not-deliver\n\n",
			[&](const SseEvent &ev) {
				events.push_back(ev);
				return true;
			},
			[&](std::string_view comment) {
				comments.emplace_back(comment);
				return false;
			});
		CHECK_EQ(comments.size(), 1u);
		CHECK_EQ(events.size(), 0u);
	}

	/* Preserves retry:, explicit empty id: vs absent id:, and standalone control blocks */
	{
		SseFrameParser parser;
		std::vector<SseEvent> events;
		std::vector<SseEvent> controls;
		const std::string stream = "retry: 2500\n\n"
					   "retry: not-a-number\n\n"
					   "id: ctrl-1\n\n"
					   "id:\n\n"
					   "event: orphan\nid: ctrl-2\n\n"
					   "retry: 0\nid: \ndata: first\n\n"
					   "data: second\n\n"
					   "retry: 999999999999999999999999999\ndata: third\n\n"
					   "retry: 4000";
		auto on_ev = [&](const SseEvent &ev) {
			events.push_back(ev);
			return true;
		};
		auto on_ctrl = [&](const SseEvent &ctrl) {
			controls.push_back(ctrl);
			return true;
		};
		parser.feed(stream, on_ev, {}, on_ctrl);
		parser.flush(on_ev, {}, on_ctrl);

		CHECK_EQ(controls.size(), 5u);
		CHECK(!controls[0].has_data && !controls[0].has_id && controls[0].has_retry);
		CHECK_EQ(controls[0].retry_ms, 2500u);
		CHECK(!controls[1].has_data && controls[1].has_id && !controls[1].has_retry);
		CHECK_STR(controls[1].id, "ctrl-1");
		CHECK(!controls[2].has_data && controls[2].has_id && !controls[2].has_retry);
		CHECK_STR(controls[2].id, "");
		CHECK(!controls[3].has_data && controls[3].has_id);
		CHECK_STR(controls[3].id, "ctrl-2");
		CHECK_STR(controls[3].event, "");
		CHECK(!controls[4].has_data && controls[4].has_retry);
		CHECK_EQ(controls[4].retry_ms, 4000u);

		CHECK_EQ(events.size(), 3u);
		CHECK(events[0].has_data && events[0].has_id && events[0].has_retry);
		CHECK_STR(events[0].id, "");
		CHECK_EQ(events[0].retry_ms, 0u);
		CHECK_STR(events[0].data, "first");
		CHECK(events[1].has_data && !events[1].has_id && !events[1].has_retry);
		CHECK_STR(events[1].data, "second");
		CHECK(events[2].has_data && !events[2].has_id && !events[2].has_retry);
		CHECK_STR(events[2].data, "third");
	}
}

void test_auth_cors_loopback_and_writers()
{
	/* Constant-time bearer / x-api-key auth */
	CHECK(is_valid_api_key(""));
	CHECK(is_valid_api_key("sk-cinder_1234"));
	CHECK(!is_valid_api_key("bad key"));
	CHECK(!is_valid_api_key("bad\nkey"));

	CHECK(constant_time_equals("secret-123", "secret-123"));
	CHECK(!constant_time_equals("secret-123", "secret-124"));
	CHECK(!constant_time_equals("secret-12", "secret-123"));

	{
		std::unordered_map<std::string, std::string> h;
		CHECK(verify_request_api_key(h, ""));
		CHECK(!verify_request_api_key(h, "top-secret"));
		h["authorization"] = "bearer   top-secret";
		CHECK(verify_request_api_key(h, "top-secret"));
		h["x-api-key"] = "wrong";
		CHECK(!verify_request_api_key(h, "top-secret"));
		h.erase("authorization");
		h["x-api-key"] = "top-secret";
		CHECK(verify_request_api_key(h, "top-secret"));
	}

	/* Loopback IPv4/IPv6 peers, Host headers, Origins, DNS-rebinding & cross-site guards */
	{
		sockaddr_in v4{};
		v4.sin_family = AF_INET;
		CHECK_EQ(::inet_pton(AF_INET, "127.42.0.9", &v4.sin_addr), 1);
		CHECK(is_loopback_peer_addr(reinterpret_cast<const sockaddr *>(&v4), sizeof(v4)));
		CHECK_EQ(::inet_pton(AF_INET, "10.0.0.1", &v4.sin_addr), 1);
		CHECK(!is_loopback_peer_addr(reinterpret_cast<const sockaddr *>(&v4), sizeof(v4)));

		sockaddr_in6 v6{};
		v6.sin6_family = AF_INET6;
		CHECK_EQ(::inet_pton(AF_INET6, "::1", &v6.sin6_addr), 1);
		CHECK(is_loopback_peer_addr(reinterpret_cast<const sockaddr *>(&v6), sizeof(v6)));
		CHECK_EQ(::inet_pton(AF_INET6, "::ffff:127.9.8.7", &v6.sin6_addr), 1);
		CHECK(is_loopback_peer_addr(reinterpret_cast<const sockaddr *>(&v6), sizeof(v6)));
		CHECK_EQ(::inet_pton(AF_INET6, "2001:db8::1", &v6.sin6_addr), 1);
		CHECK(!is_loopback_peer_addr(reinterpret_cast<const sockaddr *>(&v6), sizeof(v6)));

		SocketPair sp;
		CHECK(is_loopback_peer(sp.fds[0]));
	}

	CHECK(is_loopback_host_header("localhost"));
	CHECK(is_loopback_host_header("127.42.0.1:8080"));
	CHECK(is_loopback_host_header("[::1]:18080"));
	CHECK(is_loopback_host_header("[::ffff:127.0.0.1]:8080"));
	CHECK(!is_loopback_host_header("evil.com"));
	CHECK(!is_loopback_host_header("127.0.0.1.evil.com"));
	CHECK(!is_loopback_host_header("localhost:0"));
	CHECK(!is_loopback_host_header("localhost:70000"));
	CHECK(!is_loopback_host_header("[localhost]:8080"));
	CHECK(!is_loopback_host_header("[127.0.0.1]:8080"));

	CHECK(is_loopback_origin("http://localhost:3000"));
	CHECK(is_loopback_origin("https://127.42.0.1:8443"));
	CHECK(is_loopback_origin("http://[::1]:5173"));
	CHECK(is_loopback_origin("http://[::ffff:127.0.0.1]:5173"));
	CHECK(!is_loopback_origin("http://evil.com"));
	CHECK(!is_loopback_origin("http://127.0.0.1.evil.com"));
	CHECK(!is_loopback_origin("http://[localhost]:3000"));
	CHECK(!is_loopback_origin("null"));

	{
		std::unordered_map<std::string, std::string> h;
		std::string err, ao;
		h["host"] = "127.0.0.1:8080";
		h["origin"] = "http://localhost:3000";
		CHECK(validate_loopback_request_headers(h, &err, &ao));
		CHECK_STR(ao, "http://localhost:3000");

		h["sec-fetch-site"] = "cross-site";
		CHECK(is_cross_site_fetch(h));
		CHECK(!validate_loopback_request_headers(h, &err, &ao));
	}

	/* Explicit HttpReplyContext CORS evaluation + send_http_response / SSE round-trip */
	{
		CorsOriginConfig cfg;
		std::string err;
		CHECK_EQ(parse_cors_origin_config("https://app.local:8443, http://127.0.0.1:3000",
		                                  cfg, &err),
		         0);
		CHECK(!cfg.wildcard);
		CHECK_EQ(cfg.allowed.size(), 2u);
		CorsOriginConfig bad_cfg;
		CHECK(parse_cors_origin_config("ftp://bad.example", bad_cfg, &err) < 0);

		std::unordered_map<std::string, std::string> h;
		h["origin"] = "https://app.local:8443";
		HttpReplyContext ctx;
		bool rejected = true;
		evaluate_cors_policy(h, cfg, /*allow_scope_hdr=*/true, /*is_preflight=*/true, ctx,
		                     rejected);
		CHECK(!rejected);
		CHECK_STR(ctx.allow_origin, "https://app.local:8443");
		CHECK(ctx.vary);
		CHECK(!ctx.allow_scope_hdr); /* non-loopback origin */
		CHECK(ctx.is_preflight);

		SocketPair sp;
		CHECK(send_http_response(sp.fds[0], 204, "text/plain", "", ctx));
		sp.close_server();
		std::string wire = read_all_fd_until_eof(sp.fds[1]);
		CHECK(wire.find("HTTP/1.1 204 No Content\r\n") == 0u);
		CHECK(wire.find("Access-Control-Allow-Origin: https://app.local:8443\r\n") !=
		      std::string::npos);
		CHECK(wire.find("Vary: Origin\r\n") != std::string::npos);
		CHECK(wire.find("Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n") !=
		      std::string::npos);
	}

	/* Origin-less preflight OPTIONS under wildcard CORS emits preflight Allow-* headers */
	{
		CorsOriginConfig cfg;
		std::string err;
		CHECK_EQ(parse_cors_origin_config("*", cfg, &err), 0);
		CHECK(cfg.wildcard);

		std::unordered_map<std::string, std::string> h;
		HttpReplyContext ctx;
		bool rejected = true;
		evaluate_cors_policy(h, cfg, /*allow_scope_hdr=*/true, /*is_preflight=*/true, ctx,
		                     rejected);
		CHECK(!rejected);
		CHECK_STR(ctx.allow_origin, "*");
		CHECK(!ctx.vary);
		CHECK(!ctx.allow_scope_hdr);
		CHECK(ctx.is_preflight);

		SocketPair sp;
		CHECK(send_http_response(sp.fds[0], 204, "text/plain", "", ctx));
		sp.close_server();
		std::string wire = read_all_fd_until_eof(sp.fds[1]);
		CHECK(wire.find("Access-Control-Allow-Origin: *\r\n") != std::string::npos);
		CHECK(wire.find("Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n") !=
		      std::string::npos);
		CHECK(wire.find("Access-Control-Allow-Headers: ") != std::string::npos);
	}

	/* Saturated send buffer honors timeout_ms and cancel_flag on blocking socketpair */
	{
		SocketPair sp;
		int buf_sz = 4096;
		::setsockopt(sp.fds[0], SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
		::setsockopt(sp.fds[1], SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
		const std::string big(2u << 20, 'x');
		const auto t0 = std::chrono::steady_clock::now();
		CHECK(!send_all_fd(sp.fds[0], big.data(), big.size(), /*timeout_ms=*/60));
		const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
						std::chrono::steady_clock::now() - t0)
		                                .count();
		CHECK(elapsed_ms < 2000);
	}

	{
		SocketPair sp;
		int buf_sz = 4096;
		::setsockopt(sp.fds[0], SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
		::setsockopt(sp.fds[1], SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
		const std::string big(2u << 20, 'y');
		volatile sig_atomic_t cancel = 0;
		std::thread canceller([&]() {
			std::this_thread::sleep_for(std::chrono::milliseconds(30));
			cancel = 1;
		});
		const auto t0 = std::chrono::steady_clock::now();
		CHECK(!send_all_fd(sp.fds[0], big.data(), big.size(), /*timeout_ms=*/-1, &cancel));
		const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
						std::chrono::steady_clock::now() - t0)
		                                .count();
		canceller.join();
		CHECK(elapsed_ms < 2000);
	}

	/* Saturated send buffer preserves socket SO_SNDTIMEO stall timeout when timeout_ms < 0 */
	{
		SocketPair sp;
		int buf_sz = 4096;
		::setsockopt(sp.fds[0], SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
		::setsockopt(sp.fds[1], SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
		struct timeval tv{};
		tv.tv_sec = 0;
		tv.tv_usec = 100000; /* 100 ms */
		CHECK_EQ(::setsockopt(sp.fds[0], SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)), 0);
		const std::string big(2u << 20, 'z');
		const auto t0 = std::chrono::steady_clock::now();
		CHECK(!send_all_fd(sp.fds[0], big.data(), big.size(), /*timeout_ms=*/-1));
		const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
						std::chrono::steady_clock::now() - t0)
		                                .count();
		CHECK(elapsed_ms >= 80 && elapsed_ms < 500);
	}

	/* send_sse_headers + send_chunked_frame + send_chunked_eof round-trip */
	{
		SocketPair sp;
		HttpReplyContext ctx;
		ctx.allow_origin = "http://localhost:5173";
		ctx.vary = true;
		CHECK(send_sse_headers(sp.fds[0], ctx));
		CHECK(send_chunked_frame(sp.fds[0], "")); /* empty payload must be a no-op */
		CHECK(send_chunked_frame(sp.fds[0], "data: hello\n\n"));
		CHECK(send_chunked_eof(sp.fds[0]));
		CHECK(!peer_disconnected(sp.fds[0]));
		sp.close_server();

		std::string io_buf;
		HttpResponseHead head;
		CHECK_EQ(read_http_response_head(sp.fds[1], io_buf, head, 5000, nullptr), 0);
		CHECK_EQ(head.status_code, 200);
		CHECK(head.chunked);
		CHECK_STR(head.headers["access-control-allow-origin"], "http://localhost:5173");
		CHECK_STR(head.headers["vary"], "Origin");

		std::string body;
		size_t cursor = 0u;
		CHECK_EQ(read_chunked_body(sp.fds[1], io_buf, cursor, body, 4096u, 5000), 0);
		CHECK_STR(body, "data: hello\n\n");
	}

	/* peer_disconnected detects closed peer */
	{
		SocketPair sp;
		CHECK(!peer_disconnected(sp.fds[0]));
		sp.close_client();
		CHECK(peer_disconnected(sp.fds[0]));
	}

	/* SSE media-type classification, SSE serialization, and NDJSON framing */
	CHECK(is_sse_content_type("text/event-stream"));
	CHECK(is_sse_content_type("  TEXT/Event-Stream ; charset=utf-8"));
	CHECK(!is_sse_content_type("application/json; profile=\"text/event-stream\""));
	{
		SseEvent ev;
		ev.event = "delta";
		ev.has_id = true;
		ev.id = "";
		ev.has_retry = true;
		ev.retry_ms = 2500u;
		ev.has_data = true;
		ev.data = "line1\nline2";
		CHECK_STR(format_sse_event(ev),
		          "event: delta\nid:\nretry: 2500\ndata: line1\ndata: line2\n\n");
		CHECK_STR(format_sse_comment(" keepalive"), ": keepalive\n\n");
	}
	{
		NdjsonFrameParser nd;
		std::vector<std::string> lines;
		auto collect = [&](std::string_view line) {
			lines.emplace_back(line);
			return true;
		};
		nd.feed("{\"a\":1}\n{\"b\":", collect);
		CHECK_EQ(lines.size(), 1u);
		CHECK_STR(lines[0], "{\"a\":1}\n");
		CHECK(nd.pending_bytes() > 0u);
		nd.feed("2}\n{\"c\":3}", collect);
		CHECK_EQ(lines.size(), 2u);
		CHECK_STR(lines[1], "{\"b\":2}\n");
		nd.flush(collect);
		CHECK_EQ(lines.size(), 3u);
		CHECK_STR(lines[2], "{\"c\":3}");
		CHECK_EQ(nd.pending_bytes(), 0u);
	}

	/* Unified media body-limit calculator */
	CHECK_EQ(compute_max_media_http_body_bytes(kMinHttpBodyBytes, 64u << 20, 25u << 20, false,
	                                           false),
	         kMinHttpBodyBytes);
	CHECK(compute_max_media_http_body_bytes(kMinHttpBodyBytes, 64u << 20, 25u << 20, true,
	                                        false) > kMinHttpBodyBytes);
	CHECK_EQ(compute_max_media_http_body_bytes(1024u, 0u, 80u << 20, false, true),
	         (80u << 20) + (8u << 20));

	/* X-Request-Id emission and CR/LF rejection in send_http_response / send_sse_headers */
	{
		SocketPair sp;
		HttpReplyContext ctx;
		ctx.request_id = "req_0123456789abcdef";
		CHECK(send_http_response(sp.fds[0], 200, "application/json", "{}", ctx));
		sp.close_server();
		const std::string wire = read_all_fd_until_eof(sp.fds[1]);
		CHECK(wire.find("X-Request-Id: req_0123456789abcdef\r\n") != std::string::npos);
	}
	{
		SocketPair sp;
		HttpReplyContext ctx;
		ctx.request_id = "req-sse-1";
		CHECK(send_sse_headers(sp.fds[0], ctx));
		CHECK(send_chunked_eof(sp.fds[0]));
		sp.close_server();
		const std::string wire = read_all_fd_until_eof(sp.fds[1]);
		CHECK(wire.find("X-Request-Id: req-sse-1\r\n") != std::string::npos);
	}
	{
		SocketPair sp;
		HttpReplyContext ctx;
		ctx.request_id = "bad\r\nX-Injected: 1";
		CHECK(send_http_response(sp.fds[0], 200, "text/plain", "ok", ctx));
		sp.close_server();
		const std::string wire = read_all_fd_until_eof(sp.fds[1]);
		CHECK(wire.find("X-Request-Id:") == std::string::npos);
		CHECK(wire.find("X-Injected:") == std::string::npos);
	}
}

} /* namespace */

int main()
{
	std::signal(SIGPIPE, SIG_IGN);
	test_validators();
	test_parse_request_head_valid_and_smuggling();
	test_read_http_request_socketpair();
	test_response_head_parser_and_reader();
	test_incremental_chunk_decoder();
	test_sse_frame_parser();
	test_auth_cors_loopback_and_writers();

	if (g_failures != 0) {
		std::fprintf(stderr, "test_http_transport: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_http_transport\n");
	return 0;
}
