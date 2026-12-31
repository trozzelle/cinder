#include "base/json.h"
#include "scope/scope_live.h"
#include "text/tokenizer.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace cinder::scope;

static std::string read_nonblocking_until(int fd, const std::string &needle, int timeout_ms = 2000)
{
	std::string out;
	const auto  deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	char        buf[4096];
	while (std::chrono::steady_clock::now() < deadline) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
		if (n > 0) {
			out.append(buf, static_cast<size_t>(n));
			if (!needle.empty() && out.find(needle) != std::string::npos)
				return out;
		} else {
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
	}
	return out;
}

static void test_formatters()
{
	Tokenizer tok;

	JsonValue s;
	assert(json_parse(format_start_event("rid-1", "test-model"), s) == 0);
	assert(s["type"].as_string() == "start");
	assert(s["rid"].as_string() == "rid-1");
	assert(s["model"].as_string() == "test-model");
	assert(s.find("edit") == nullptr);

	JsonValue se;
	assert(json_parse(format_start_event("rid-2", "test-model", "rid-1", 4), se) == 0);
	assert(se["type"].as_string() == "start");
	assert(se["rid"].as_string() == "rid-2");
	assert(se["edit"].is_object());
	assert(se["edit"]["of"].as_string() == "rid-1");
	assert(se["edit"]["at"].as_int() == 4);

	JsonValue lk;
	assert(json_parse(format_lookup_event("ask-7", 1u, 0.25, 0.5, 1.25, 4.5), lk) == 0);
	assert(lk["type"].as_string() == "lookup");
	assert(lk["ask"].as_string() == "ask-7");
	assert(lk["reading"].as_int() == 1);
	assert(lk["done"].as_double() > 0.24 && lk["done"].as_double() < 0.26);
	assert(lk["next"].as_double() > 0.49 && lk["next"].as_double() < 0.51);
	assert(lk["elapsed"].as_double() > 1.24 && lk["elapsed"].as_double() < 1.26);
	assert(lk["expect"].as_double() > 4.49 && lk["expect"].as_double() < 4.51);
	JsonValue p;
	assert(json_parse(format_prefill_event("rid-1", 42u), p) == 0);
	assert(p["type"].as_string() == "prefill");
	assert(p["rid"].as_string() == "rid-1");
	assert(p["read"].as_int() == 42);

	ScopeTokenEvent ev;
	ev.index    = 3u;
	ev.token_id = 17;
	ev.text     = "hello";
	ev.prob     = 0.75f;
	ev.entropy  = 0.5f;
	ev.n_layers = 24u;
	ev.alts.push_back({18, 0.15f});

	JsonValue t;
	assert(json_parse(format_token_event("rid-1", ev, tok), t) == 0);
	assert(t["type"].as_string() == "token");
	assert(t["rid"].as_string() == "rid-1");
	assert(t["i"].as_int() == 3);
	assert(t["id"].as_int() == 17);
	assert(t["text"].as_string() == "hello");
	assert(t["n_layers"].as_int() == 24);
	assert(t["alts"].is_array() && t["alts"].as_array().size() == 1u);

	JsonValue e;
	assert(json_parse(format_end_event("rid-1", 10u, "rid-1"), e) == 0);
	assert(e["type"].as_string() == "end");
	assert(e["rid"].as_string() == "rid-1");
	assert(e["n_tokens"].as_int() == 10);
	assert(e["trace_id"].as_string() == "rid-1");

	/* Rich Wave 2 token fields + selective formatting */
	ScopeTokenEvent rich;
	rich.index         = 5u;
	rich.token_id      = 17;
	rich.text          = "hello";
	rich.prob          = 0.8f;
	rich.entropy       = 0.3f;
	rich.n_layers      = 4u;
	rich.lens_is_jlens = true;

	TokenLensRow lr0{};
	lr0.layer         = 0u;
	lr0.top_k         = 2u;
	lr0.ids[0]        = 1;
	lr0.ids[1]        = 2;
	lr0.prob_bytes[0] = 10u;
	lr0.prob_bytes[1] = 40u;
	TokenLensRow lr3{};
	lr3.layer         = 3u;
	lr3.top_k         = 1u;
	lr3.ids[0]        = 5;
	lr3.prob_bytes[0] = 0u;
	rich.lens_active.push_back(lr0);
	rich.lens_active.push_back(lr3);

	TokenLensRow ll0{};
	ll0.layer         = 0u;
	ll0.top_k         = 1u;
	ll0.ids[0]        = 4;
	ll0.prob_bytes[0] = 20u;
	rich.lens_logit.push_back(ll0);

	rich.step.write_k       = 2u;
	rich.step.writes        = {0.1f, 0.2f, 0.3f, 0.4f};
	rich.step.shares        = {0.25f, 0.75f};
	rich.step.read_k        = 2u;
	rich.step.reads         = {0.5f, 0.5f, 0.6f, 0.4f};
	rich.step.n_moe_layers  = 2u;
	rich.step.expert_k      = 2u;
	rich.step.expert_ids    = {1, 3, 0, 2};
	rich.step.expert_shares = {200, 55, 180, 75};

	JsonValue rt;
	assert(json_parse(format_token_event("rid-rich", rich, tok), rt) == 0);
	assert(rt["lens_by"].as_string() == "jlens");
	assert(rt["lens"].is_array() && rt["lens"].as_array().size() == 2u);
	assert(rt["lens10"].is_object() && rt["lens10"]["k"].as_int() == 2);
	assert(rt["lens10"]["l"].is_array() && rt["lens10"]["l"].as_array().size() == 2u);
	assert(rt["lens_logit"].is_array() && rt["lens_logit"].as_array().size() == 1u);
	assert(rt["lens10_logit"].is_object() && rt["lens10_logit"]["k"].as_int() == 1);
	assert(rt["experts"].is_array() && rt["experts"].as_array().size() == 4u);
	assert(rt["expert_w"].is_array() && rt["expert_w"].as_array().size() == 4u);
	assert(rt["expert_k"].as_int() == 2);
	assert(rt["writes"].is_array() && rt["writes"].as_array().size() == 4u);
	assert(rt["write_k"].as_int() == 2);
	assert(rt["shares"].is_array() && rt["shares"].as_array().size() == 2u);
	assert(rt["reads"].is_array() && rt["reads"].as_array().size() == 4u);
	assert(rt["read_k"].as_int() == 2);

	/* Logit-only mode omits lens_logit/lens10_logit */
	rich.lens_is_jlens = false;
	rich.lens_logit.clear();
	JsonValue rt_logit;
	assert(json_parse(format_token_event("rid-rich", rich, tok), rt_logit) == 0);
	assert(rt_logit["lens_by"].as_string() == "logit");
	assert(rt_logit.find("lens_logit") == nullptr);
	assert(rt_logit.find("lens10_logit") == nullptr);

	/* Flag omissions */
	JsonValue rt_min;
	assert(json_parse(format_token_event("rid-rich", rich, tok, false, false, false), rt_min) == 0);
	assert(rt_min.find("experts") == nullptr);
	assert(rt_min.find("lens") != nullptr && rt_min.find("lens_by") != nullptr);
	assert(rt_min.find("lens10") == nullptr);
	assert(rt_min.find("writes") == nullptr);
	assert(rt_min.find("shares") == nullptr);
	JsonValue cap;
	assert(json_parse(format_capped_event("rid-cap", 128u), cap) == 0);
	assert(cap["type"].as_string() == "capped");
	assert(cap["rid"].as_string() == "rid-cap");
	assert(cap["tokens"].as_int() == 128);
}

static void test_hub_fanout_and_isolation()
{
	ScopeLiveHub      hub(50u);
	std::atomic<bool> stop{false};
	Tokenizer         tok;

	int fds1[2]{-1, -1}, fds2[2]{-1, -1}, fds_other[2]{-1, -1};
	assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds1) == 0);
	assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds2) == 0);
	assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds_other) == 0);

	uint64_t s1 = hub.subscribe("c1", false, false, false, fds1[0]);
	uint64_t s2 = hub.subscribe("c1", false, false, false, fds2[0]);
	uint64_t s3 = hub.subscribe("c2", false, false, false, fds_other[0]);

	std::thread t1([&] { hub.serve_sse_loop(s1, stop); });
	std::thread t2([&] { hub.serve_sse_loop(s2, stop); });
	std::thread t3([&] { hub.serve_sse_loop(s3, stop); });

	std::this_thread::sleep_for(std::chrono::milliseconds(30));

	hub.broadcast_start("c1", "r1", "m1", "r0", 2);
	hub.broadcast_lookup("c1", "ask-1", 0u, 0.5, 1.0, 0.2, 0.4);
	ScopeTokenEvent ev;
	ev.index    = 0u;
	ev.token_id = 1;
	ev.text     = "hi";
	ev.prob     = 0.9f;
	ev.entropy  = 0.1f;
	ev.n_layers = 4u;
	hub.broadcast_token("c1", "r1", ev, tok);
	hub.broadcast_end("c1", "r1", 1u, "r1");

	std::string out1 = read_nonblocking_until(fds1[1], "\"end\"");
	std::string out2 = read_nonblocking_until(fds2[1], "\"end\"");
	if (out1.find("\"start\"") == std::string::npos) { std::fprintf(stderr, "out1(%zu)=[%s]\n", out1.size(), out1.c_str()); }
	assert(out1.find("\"start\"") != std::string::npos);
	assert(out1.find("\"edit\":{\"at\":2,\"of\":\"r0\"}") != std::string::npos);
	assert(out1.find("\"type\":\"lookup\"") != std::string::npos);
	assert(out1.find("\"ask\":\"ask-1\"") != std::string::npos);
	assert(out1.find("\"token\"") != std::string::npos);
	assert(out1.find("\"end\"") != std::string::npos);
	assert(out2.find("\"end\"") != std::string::npos);
	std::string out3 = read_nonblocking_until(fds_other[1], ": ping", 300);
	assert(out3.find("\"start\"") == std::string::npos);
	assert(out3.find("\"lookup\"") == std::string::npos);
	hub.shutdown();
	t1.join();
	t2.join();
	t3.join();

	::close(fds1[0]);
	::close(fds1[1]);
	::close(fds2[0]);
	::close(fds2[1]);
	::close(fds_other[0]);
	::close(fds_other[1]);
}

static void test_hub_backpressure()
{
	ScopeLiveHub      hub(500u);
	std::atomic<bool> stop{false};
	Tokenizer         tok;

	int fds[2]{-1, -1};
	assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
	uint64_t sub_id = hub.subscribe("slow", false, false, false, fds[0]);

	for (uint32_t i = 0u; i < 600u; ++i) {
		ScopeTokenEvent ev;
		ev.index    = i;
		ev.token_id = static_cast<int32_t>(i);
		ev.text     = "x";
		ev.prob     = 0.5f;
		ev.entropy  = 0.5f;
		ev.n_layers = 2u;
		hub.broadcast_token("slow", "r-bp", ev, tok);
	}
	hub.broadcast_end("slow", "r-bp", 600u, "r-bp");

	std::thread t([&] { hub.serve_sse_loop(sub_id, stop); });
	std::string out = read_nonblocking_until(fds[1], "\"end\"");
	assert(out.find("\"type\":\"end\"") != std::string::npos);
	/* Oldest token frames (i=0) were dropped when queue exceeded 512. */
	assert(out.find("\"i\":0,") == std::string::npos);

	hub.shutdown();
	t.join();
	::close(fds[0]);
	::close(fds[1]);
}

static void test_subscriber_cap()
{
	ScopeLiveHub hub(15000u);
	std::vector<uint64_t> ids;
	for (size_t i = 0u; i < ScopeLiveHub::kMaxSubscribers; ++i) {
		uint64_t id = hub.subscribe("c", false, false, false, -1);
		assert(id != 0u);
		ids.push_back(id);
	}
	assert(hub.active_subscriber_count() == ScopeLiveHub::kMaxSubscribers);
	assert(hub.subscribe("c", false, false, false, -1) == 0u);

	hub.unsubscribe(ids.back());
	ids.pop_back();
	uint64_t id2 = hub.subscribe("c", false, false, false, -1);
	assert(id2 != 0u);
	hub.shutdown();
}

static void test_fast_disconnect()
{
	ScopeLiveHub      hub(15000u);
	std::atomic<bool> stop{false};
	int               fds[2]{-1, -1};
	assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

	uint64_t sub_id = hub.subscribe("fast-dc", false, false, false, fds[0]);
	assert(sub_id != 0u);

	std::thread t([&] { hub.serve_sse_loop(sub_id, stop); });
	/* Wait for SSE headers so we know serve_sse_loop is in its poll loop. */
	std::string hdrs = read_nonblocking_until(fds[1], "text/event-stream");
	assert(hdrs.find("text/event-stream") != std::string::npos);

	const auto t0 = std::chrono::steady_clock::now();
	::close(fds[1]);
	t.join();
	const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
	    std::chrono::steady_clock::now() - t0);
	assert(elapsed.count() < 1000);
	assert(hub.active_subscriber_count() == 0u);
	::close(fds[0]);
}

static void test_flag_filtering_and_capped()
{
	ScopeLiveHub      hub(100u);
	std::atomic<bool> stop{false};
	Tokenizer         tok;

	int fds_min[2]{-1, -1}, fds_exp[2]{-1, -1}, fds_lw[2]{-1, -1};
	assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds_min) == 0);
	assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds_exp) == 0);
	assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds_lw) == 0);

	uint64_t s_min = hub.subscribe("c-filt", false, false, false, fds_min[0]);
	uint64_t s_exp = hub.subscribe("c-filt", true, false, false, fds_exp[0]);
	uint64_t s_lw  = hub.subscribe("c-filt", false, true, true, fds_lw[0]);
	assert(s_min != 0u && s_exp != 0u && s_lw != 0u);

	assert(hub.client_capture_flags("c-filt") ==
	       (kScopeCaptureRouting | kScopeCaptureLens | kScopeCaptureWrites));
	assert(hub.client_capture_flags("missing") == kScopeCaptureNone);

	std::thread t1([&] { hub.serve_sse_loop(s_min, stop); });
	std::thread t2([&] { hub.serve_sse_loop(s_exp, stop); });
	std::thread t3([&] { hub.serve_sse_loop(s_lw, stop); });
	std::this_thread::sleep_for(std::chrono::milliseconds(30));

	ScopeTokenEvent ev;
	ev.index    = 0u;
	ev.token_id = 3;
	ev.text     = "ok";
	ev.prob     = 0.9f;
	ev.entropy  = 0.1f;
	ev.n_layers = 2u;
	TokenLensRow lr{};
	lr.layer         = 0u;
	lr.top_k         = 1u;
	lr.ids[0]        = 3;
	lr.prob_bytes[0] = 2u;
	ev.lens_active.push_back(lr);
	ev.step.write_k       = 1u;
	ev.step.writes        = {0.4f, 0.6f};
	ev.step.shares        = {0.4f, 0.6f};
	ev.step.n_moe_layers  = 1u;
	ev.step.expert_k      = 2u;
	ev.step.expert_ids    = {0, 1};
	ev.step.expert_shares = {200, 55};

	hub.broadcast_start("c-filt", "r-filt", "m-filt");
	hub.broadcast_token("c-filt", "r-filt", ev, tok);
	hub.broadcast_capped("c-filt", "r-filt", 10u);
	hub.broadcast_end("c-filt", "r-filt", 11u, "r-filt");

	std::string out_min = read_nonblocking_until(fds_min[1], "\"end\"");
	std::string out_exp = read_nonblocking_until(fds_exp[1], "\"end\"");
	std::string out_lw  = read_nonblocking_until(fds_lw[1], "\"end\"");

	assert(out_min.find("\"token\"") != std::string::npos);
	assert(out_min.find("\"experts\"") == std::string::npos);
	assert(out_min.find("\"lens\"") != std::string::npos);
	assert(out_min.find("\"lens_by\"") != std::string::npos);
	assert(out_min.find("\"lens10\"") == std::string::npos);
	assert(out_min.find("\"writes\"") == std::string::npos);
	assert(out_min.find("\"type\":\"capped\"") != std::string::npos);

	assert(out_exp.find("\"experts\"") != std::string::npos);
	assert(out_exp.find("\"expert_w\"") != std::string::npos);
	assert(out_exp.find("\"lens\"") != std::string::npos);
	assert(out_exp.find("\"lens10\"") == std::string::npos);
	assert(out_exp.find("\"writes\"") == std::string::npos);
	assert(out_exp.find("\"type\":\"capped\"") != std::string::npos);

	assert(out_lw.find("\"lens\"") != std::string::npos);
	assert(out_lw.find("\"lens10\"") != std::string::npos);
	assert(out_lw.find("\"writes\"") != std::string::npos);
	assert(out_lw.find("\"shares\"") != std::string::npos);
	assert(out_lw.find("\"experts\"") == std::string::npos);
	assert(out_lw.find("\"type\":\"capped\"") != std::string::npos);

	hub.unsubscribe(s_exp);
	assert(hub.client_capture_flags("c-filt") == (kScopeCaptureLens | kScopeCaptureWrites));

	hub.shutdown();
	t1.join();
	t2.join();
	t3.join();
	::close(fds_min[0]);
	::close(fds_min[1]);
	::close(fds_exp[0]);
	::close(fds_exp[1]);
	::close(fds_lw[0]);
	::close(fds_lw[1]);
}

int main()
{
	std::signal(SIGPIPE, SIG_IGN);
	test_formatters();
	test_hub_fanout_and_isolation();
	test_hub_backpressure();
	test_subscriber_cap();
	test_fast_disconnect();
	test_flag_filtering_and_capped();
	std::printf("test_scope_live: PASS\n");
	return 0;
}
