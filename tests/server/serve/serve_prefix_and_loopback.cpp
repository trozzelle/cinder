#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"
#include "runtime/cache/prefix_cache.h"
#include <arpa/inet.h>
#include <cmath>
#include <cstring>
#include <netinet/in.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_prefix_cache_extended(const fs::path &tmp_root, const fs::path &q35_dir, bool cpu_only)
{
	/* 1. PrefixCache LRU slot & byte eviction + record_hit/record_miss */
	{
		PrefixCache pc(2u, 256u);
		StateSnapshot s1;
		s1.seq_len = 2u;
		s1.payload.assign(64u, 1u);
		StateSnapshot s2;
		s2.seq_len = 2u;
		s2.payload.assign(64u, 2u);
		StateSnapshot s3;
		s3.seq_len = 2u;
		s3.payload.assign(64u, 3u);
		pc.insert({1, 2}, s1, StateSnapshot{});
		pc.insert({3, 4}, s2, StateSnapshot{});
		uint32_t mlen = 0u;
		std::shared_ptr<const PrefixCacheEntry> e =
			pc.find_best_match({1, 2, 9}, true, mlen);
		CHECK(e != nullptr && mlen == 2u, "LRU hit on {1,2}");
		/* Before record_hit, hits must still be 0 */
		CHECK(pc.stats().hits == 0u, "find_best_match must not prematurely increment hits");
		pc.record_hit(e, mlen); /* bumps {1,2} MRU */
		CHECK(pc.stats().hits == 1u && pc.stats().saved_tokens == 2u,
		      "record_hit updates counters");
		/* Inserting {5,6} must evict LRU {3,4}, preserving {1,2} */
		pc.insert({5, 6}, s3, StateSnapshot{});
		CHECK(pc.stats().entries == 2u, "slot cap must evict to 2 entries");
		CHECK(pc.find_best_match({3, 4, 9}, true, mlen) == nullptr,
		      "LRU entry {3,4} must be evicted");
		CHECK(pc.find_best_match({1, 2, 9}, true, mlen) != nullptr,
		      "MRU entry {1,2} must remain");
		/* Clearing cache while caller holds shared_ptr must keep entry alive & intact */
		pc.clear();
		CHECK(pc.stats().entries == 0u && e->tokens == std::vector<int32_t>({1, 2}) &&
		              e->primary_snap.payload.size() == 64u,
		      "returned shared_ptr must stay valid across clear()");
	}

	/* 2. Pure-attention Qwen3 partial prefix matching + parity */
	{
		fs::path q3_dir = tmp_root / "q3_partial";
		create_tiny_qwen3_dir(q3_dir, false);

		EngineOptions opts;
		opts.model_path = q3_dir.string();
		opts.mode = ExecMode::SingleCpu;
		opts.context_len = 64u;
		opts.prefill_chunk = 4u;
		opts.temperature = 0.0f;
		opts.dump_logits = true;
		opts.prefix_cache_slots = 4u;
		opts.prefix_cache_mb = 64u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		GenerateRequest r1;
		r1.prompt_ids = {1, 2, 3, 4, 5, 6, 7, 8};
		r1.max_tokens = 2u;
		RunStats s1;
		CHECK(eng.generate(r1, s1, nullptr, &err) == 0, err.c_str());

		/* Prompt shares first 5 tokens with cached 9-token snapshot -> partial match len=5 */
		GenerateRequest r2;
		r2.prompt_ids = {1, 2, 3, 4, 5, 20, 21};
		r2.max_tokens = 4u;
		RunStats s2_hit, s2_cold;
		CHECK(eng.generate(r2, s2_hit, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.prefix_cache_hit && s2_hit.cached_prompt_tokens == 5u,
		      "pure-attention model should partial-match 5 tokens");
		eng.clear_prefix_cache();
		CHECK(eng.generate(r2, s2_cold, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.generated_ids == s2_cold.generated_ids,
		      "partial-prefix generated_ids mismatch");
		float perr = 0.0f;
		for (size_t i = 0; i < s2_hit.last_logits.size(); i++)
			perr = std::max(perr,
			                std::fabs(s2_hit.last_logits[i] - s2_cold.last_logits[i]));
		CHECK(perr < 1e-5f, "partial-prefix logit error >= 1e-5");
	}

	/* 3. LayerSplit PrefixCache parity */
	{
		EngineOptions opts;
		opts.model_path = q35_dir.string();
		opts.mode = ExecMode::LayerSplit;
		opts.split_layer = 1u;
		opts.first_gpu = GpuChoice::Cpu;
		opts.second_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		opts.wire_f32 = true;
		opts.context_len = 64u;
		opts.prefill_chunk = 4u;
		opts.temperature = 0.0f;
		opts.dump_logits = true;
		opts.prefix_cache_slots = 4u;
		opts.prefix_cache_mb = 64u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		GenerateRequest r1;
		r1.prompt_ids = {1, 2, 3, 4, 5, 6};
		r1.max_tokens = 4u;
		r1.prefix_checkpoint_pos = 3u;
		RunStats s1;
		CHECK(eng.generate(r1, s1, nullptr, &err) == 0, err.c_str());

		GenerateRequest r2;
		r2.prompt_ids = {1, 2, 3, 9, 10, 11};
		r2.max_tokens = 4u;
		RunStats s2_hit, s2_cold;
		CHECK(eng.generate(r2, s2_hit, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.prefix_cache_hit && s2_hit.cached_prompt_tokens == 3u,
		      "LayerSplit cache hit");
		eng.clear_prefix_cache();
		CHECK(eng.generate(r2, s2_cold, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.generated_ids == s2_cold.generated_ids,
		      "LayerSplit cached generated_ids mismatch");
		float lerr = 0.0f;
		for (size_t i = 0; i < s2_hit.last_logits.size(); i++)
			lerr = std::max(lerr,
			                std::fabs(s2_hit.last_logits[i] - s2_cold.last_logits[i]));
		CHECK(lerr < 1e-4f, "LayerSplit cached logit error >= 1e-4");
	}

	/* 4. Native MTP Speculative PrefixCache bit-exact parity (both prefill ckpt & turn-end ckpt!) */
	{
		fs::path mtp_dir = tmp_root / "q35_mtp";
		create_tiny_qwen35_mtp_dir(mtp_dir);

		EngineOptions opts;
		opts.model_path = mtp_dir.string();
		opts.mode = ExecMode::Speculative;
		opts.draft_mode = DraftMode::Mtp;
		opts.target_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		opts.draft_gpu = cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
		opts.draft_tokens = 2u;
		opts.wire_f32 = true;
		opts.context_len = 64u;
		opts.prefill_chunk = 4u;
		opts.temperature = 0.0f;
		opts.dump_logits = true;
		opts.prefix_cache_slots = 4u;
		opts.prefix_cache_mb = 64u;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, err.c_str());

		/* Turn 1 creates system checkpoint at pos=3 AND turn-end checkpoint */
		GenerateRequest r1;
		r1.prompt_ids = {1, 2, 3, 4, 5, 6};
		r1.max_tokens = 5u;
		r1.prefix_checkpoint_pos = 3u;
		RunStats s1;
		CHECK(eng.generate(r1, s1, nullptr, &err) == 0, err.c_str());
		CHECK(eng.prefix_cache_stats().entries == 2u,
		      "MTP should store sys + turn-end checkpoints");

		/* Turn 2a: system-prefix hit at pos=3 */
		GenerateRequest r2;
		r2.prompt_ids = {1, 2, 3, 9, 10, 11};
		r2.max_tokens = 5u;
		RunStats s2_hit, s2_cold;
		CHECK(eng.generate(r2, s2_hit, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.prefix_cache_hit && s2_hit.cached_prompt_tokens == 3u,
		      "MTP sys cache hit");

		/* Turn 2b: extend turn 2a's end-of-turn checkpoint (proves turn-end MTP KV + boundary h!) */
		std::vector<int32_t> turn3 = r2.prompt_ids;
		for (size_t i = 0; i + 1u < s2_hit.generated_ids.size(); i++)
			turn3.push_back(s2_hit.generated_ids[i]);
		turn3.push_back(14);
		turn3.push_back(15);
		GenerateRequest r3;
		r3.prompt_ids = turn3;
		r3.max_tokens = 5u;
		RunStats s3_hit, s3_cold;
		CHECK(eng.generate(r3, s3_hit, nullptr, &err) == 0, err.c_str());
		CHECK(s3_hit.prefix_cache_hit && s3_hit.cached_prompt_tokens == turn3.size() - 2u,
		      "MTP turn-end cache hit");

		/* Compare both against cold runs (including draft/accept counts, proving MTP KV matched!) */
		eng.clear_prefix_cache();
		CHECK(eng.generate(r2, s2_cold, nullptr, &err) == 0, err.c_str());
		CHECK(s2_hit.generated_ids == s2_cold.generated_ids &&
		              s2_hit.spec_drafted == s2_cold.spec_drafted &&
		              s2_hit.spec_accepted == s2_cold.spec_accepted,
		      "MTP sys-checkpoint cached vs cold mismatch");

		eng.clear_prefix_cache();
		CHECK(eng.generate(r3, s3_cold, nullptr, &err) == 0, err.c_str());
		CHECK(s3_hit.generated_ids == s3_cold.generated_ids &&
		              s3_hit.spec_drafted == s3_cold.spec_drafted &&
		              s3_hit.spec_accepted == s3_cold.spec_accepted,
		      "MTP turn-end-checkpoint cached vs cold mismatch");
	}

	/* 5. StateSnapshot error hardening (oversized restore_seq_len & partial recurrent restore) */
	{
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(q35_dir.string(), store, &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load");
		CHECK(cpu->alloc_state(32u) == 0, "cpu alloc");
		std::vector<int32_t> toks = {1, 2, 3, 4};
		CHECK(cpu->embed_tokens(toks.data(), 4u) == 0 &&
		              cpu->run_layer_range(0u, cfg.n_layers, 0u, 4u) == 0,
		      "run");
		StateSnapshot snap;
		CHECK(cpu->capture_state_snapshot(4u, 0u, snap) == 0, "capture");
		CHECK(cpu->restore_state_snapshot(snap, 6u) == -EINVAL,
		      "restore_seq_len > hdr.seq_len must fail");
		CHECK(cpu->restore_state_snapshot(snap, 2u) == -EINVAL,
		      "partial restore on recurrent model must fail");
		CHECK(cpu->restore_state_snapshot(snap, 4u) == 0,
		      "exact restore on recurrent model must succeed");
	}

	std::printf("[PASS] prefix_cache_extended "
	            "(LRU/partial-attn/LayerSplit/NativeMTP/error-hardening)\n");
}

void test_loopback_http_server(const fs::path &model_dir)
{
	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u; /* ephemeral port */
	sopts.model_alias = "test-qwen35";
	sopts.engine.model_path = model_dir.string();
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.context_len = 128u;
	sopts.engine.max_tokens = 8u;
	sopts.engine.temperature = 0.0f;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0, err.c_str());
	CHECK(srv.bound_port() > 0u, "ephemeral bound_port must be > 0");
	CHECK(srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	/* 1. GET /health */
	std::string r_health =
		http_request(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_health.find("200 OK") != std::string::npos, "/health should return 200");
	CHECK(http_body(r_health).find("\"status\":\"ok\"") != std::string::npos,
	      "/health ok body");

	/* 2. GET /v1/models */
	std::string r_models =
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_models.find("200 OK") != std::string::npos &&
	              http_body(r_models).find("test-qwen35") != std::string::npos,
	      "/v1/models check");

	/* 3. POST /v1/chat/completions (non-streaming) */
	std::string chat_body =
		R"({"model":"test-qwen35","messages":[{"role":"system","content":"abc"},{"role":"user","content":"def"}],"max_tokens":4,"temperature":0})";
	std::string r_chat = http_request(
		port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
		      "application/json\r\nContent-Length: " +
			      std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body);
	CHECK(r_chat.find("200 OK") != std::string::npos, "non-stream chat 200");
	JsonValue cj;
	CHECK(json_parse(http_body(r_chat), cj, &err) == 0 && cj.is_object(), "valid chat JSON");
	CHECK(cj.find("choices") && cj.find("choices")->as_array().size() == 1u, "chat choices");

	/* 4. POST /v1/chat/completions (streaming SSE + include_usage + system prefix cache hit!) */
	std::string sse_body =
		R"({"model":"test-qwen35","messages":[{"role":"system","content":"abc"},{"role":"user","content":"ghi"}],"max_tokens":4,"temperature":0,"stream":true,"stream_options":{"include_usage":true}})";
	std::string r_sse = http_request(
		port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
		      "application/json\r\nContent-Length: " +
			      std::to_string(sse_body.size()) + "\r\n\r\n" + sse_body);
	CHECK(r_sse.find("text/event-stream") != std::string::npos, "SSE content-type");
	CHECK(r_sse.find("chat.completion.chunk") != std::string::npos, "SSE chunks");
	CHECK(r_sse.find("data: [DONE]") != std::string::npos, "SSE DONE marker");
	CHECK(r_sse.find("cached_tokens") != std::string::npos,
	      "SSE usage should report cached_tokens hit");

	/* 5. POST /v1/completions */
	std::string cmp_body =
		R"({"model":"test-qwen35","prompt":"abc","max_tokens":3,"temperature":0,"echo":true})";
	std::string r_cmp = http_request(
		port, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
		      "application/json\r\nContent-Length: " +
			      std::to_string(cmp_body.size()) + "\r\n\r\n" + cmp_body);
	CHECK(r_cmp.find("200 OK") != std::string::npos &&
	              http_body(r_cmp).find("\"object\":\"text_completion\"") != std::string::npos,
	      "/v1/completions check");

	/* 6. Client disconnect mid-stream cancellation (verify worker actually stops early) */
	{
		auto parse_metric_u64 = [&](const char *metric_name) -> uint64_t {
			std::string m = http_request(
				port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
			std::string key = std::string("\n") + metric_name + " ";
			size_t p = m.find(key);
			if (p == std::string::npos)
				return 0u;
			return std::strtoull(m.c_str() + p + key.size(), nullptr, 10);
		};
		const uint64_t before_toks = parse_metric_u64("cinder_serve_output_tokens_total");

		int fd = ::socket(AF_INET, SOCK_STREAM, 0);
		CHECK(fd >= 0, "disconnect test socket");
		struct sockaddr_in sa{};
		sa.sin_family = AF_INET;
		sa.sin_port = htons(port);
		inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
		CHECK(::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) == 0,
		      "disconnect test connect");
		std::string disc_body =
			R"({"model":"test-qwen35","messages":[{"role":"user","content":"abc"}],"max_tokens":96,"temperature":0,"stream":true})";
		std::string disc_req =
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
			"application/json\r\nContent-Length: " +
			std::to_string(disc_body.size()) + "\r\n\r\n" + disc_body;
		(void)::send(fd, disc_req.data(), disc_req.size(), 0);
		char buf[128];
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		CHECK(n > 0, "disconnect test should receive initial SSE header/chunk");
		::close(fd); /* abruptly disconnect mid-stream */

		/* Wait for worker to finish cancelling and return active_requests to 0 */
		for (int w = 0; w < 100; w++) {
			if (parse_metric_u64("cinder_serve_active_requests") == 0u &&
			    parse_metric_u64("cinder_serve_output_tokens_total") > before_toks)
				break;
			usleep(10000);
		}
		const uint64_t after_toks = parse_metric_u64("cinder_serve_output_tokens_total");
		CHECK(parse_metric_u64("cinder_serve_active_requests") == 0u,
		      "active_requests must return to 0 after disconnect");
		CHECK(after_toks - before_toks < 96u,
		      "worker should cancel mid-stream instead of generating all 96 tokens");
	}

	/* 7. Transfer-Encoding: chunked (incl. extensions & trailers) & Expect: 100-continue */
	{
		std::string body =
			R"({"model":"test-qwen35","messages":[{"role":"user","content":"abc"}],"max_tokens":2,"temperature":0})";
		std::string p1 = body.substr(0, 20);
		std::string p2 = body.substr(20);
		char h1[64], h2[64];
		std::snprintf(h1, sizeof(h1), "%zx;ext=foo\r\n", p1.size());
		std::snprintf(h2, sizeof(h2), "%zx;bar=1\r\n", p2.size());
		std::string chunked_req =
			"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			"Content-Type: application/json\r\n"
			"Transfer-Encoding: chunked\r\n\r\n" +
			std::string(h1) + p1 + "\r\n" + std::string(h2) + p2 +
			"\r\n0;last=true\r\nX-Trailer: ok\r\n\r\n";
		std::string r_chk = http_request(port, chunked_req);
		CHECK(r_chk.find("200 OK") != std::string::npos,
		      "chunked POST with extensions/trailers must return 200 OK");

		std::string exp_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
		                      "Content-Type: application/json\r\n"
		                      "Expect: 100-continue\r\n"
		                      "Content-Length: " +
		                      std::to_string(body.size()) + "\r\n\r\n" + body;
		std::string r_exp = http_request(port, exp_req);
		CHECK(r_exp.find("100 Continue") != std::string::npos &&
		              r_exp.find("200 OK") != std::string::npos,
		      "Expect: 100-continue must succeed");
	}

	/* 8. Negative HTTP framing & RFC 9112 status codes (400 / 404 / 405 / 413) */
	{
		std::string r400_dup = http_request(
			port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			      "Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}");
		CHECK(r400_dup.find("400 Bad Request") != std::string::npos,
		      "duplicate Content-Length -> 400");

		std::string r400_neg = http_request(
			port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			      "Content-Length: -1\r\n\r\n");
		CHECK(r400_neg.find("400 Bad Request") != std::string::npos,
		      "negative Content-Length -> 400");

		std::string r400_plus = http_request(
			port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			      "Content-Length: +2\r\n\r\n{}");
		CHECK(r400_plus.find("400 Bad Request") != std::string::npos,
		      "signed Content-Length -> 400");

		std::string r400_both = http_request(
			port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			      "Content-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
		CHECK(r400_both.find("400 Bad Request") != std::string::npos,
		      "TE+CL smuggling -> 400");

		std::string r400_dupte = http_request(
			port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			      "Transfer-Encoding: chunked\r\nTransfer-Encoding: "
			      "chunked\r\n\r\n0\r\n\r\n");
		CHECK(r400_dupte.find("400 Bad Request") != std::string::npos,
		      "duplicate Transfer-Encoding -> 400");

		std::string r400_ws = http_request(
			port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			      "Content-Length : 2\r\n\r\n{}");
		CHECK(r400_ws.find("400 Bad Request") != std::string::npos,
		      "whitespace before ':' -> 400");

		std::string r400_nocolon = http_request(
			port, "GET /health HTTP/1.1\r\nHost: localhost\r\nMalformedHeader\r\n\r\n");
		CHECK(r400_nocolon.find("400 Bad Request") != std::string::npos,
		      "missing ':' -> 400");

		std::string r400_barelf = http_request(
			port, "GET /health HTTP/1.1\r\nHost: localhost\nX-Foo: bar\r\n\r\n");
		CHECK(r400_barelf.find("400 Bad Request") != std::string::npos,
		      "bare LF in headers -> 400");

		std::string r400_badcrlf = http_request(
			port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
			      "Transfer-Encoding: chunked\r\n\r\n2\r\n{}XX0\r\n\r\n");
		CHECK(r400_badcrlf.find("400 Bad Request") != std::string::npos,
		      "malformed chunk CRLF -> 400");

		std::string r405 = http_request(
			port, "GET /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r405.find("405 Method Not Allowed") != std::string::npos,
		      "wrong method -> 405");

		std::string r404 = http_request(
			port, "GET /v1/nonexistent HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r404.find("404 Not Found") != std::string::npos, "unknown route -> 404");

		std::string big_hdr(70000u, 'a');
		std::string r413 = http_request(port, "GET /health HTTP/1.1\r\nX-Pad: " + big_hdr +
		                                              "\r\n\r\n");
		CHECK(r413.find("413 Payload Too Large") != std::string::npos,
		      "oversized header -> 413");
	}

	/* 8b. /v1/completions stream=true, echo=true, max_tokens=0 must still echo prompt cleanly */
	{
		std::string e0_body =
			R"({"model":"test-qwen35","prompt":"abc","max_tokens":0,"temperature":0,"stream":true,"echo":true})";
		std::string r_e0 = http_request(
			port, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
			      "application/json\r\nContent-Length: " +
				      std::to_string(e0_body.size()) + "\r\n\r\n" + e0_body);
		CHECK(r_e0.rfind("HTTP/1.1 200 OK", 0) == 0 &&
		              r_e0.find("\"text\":\"abc\"") != std::string::npos &&
		              r_e0.find("data: [DONE]") != std::string::npos,
		      "stream+echo with max_tokens=0 must emit echoed prompt and [DONE]");
	}

	/* 9. GET /v1/status & /metrics + concurrent stats polling while generating */
	{
		std::atomic<bool> stop_poll{false};
		std::thread poller([&]() {
			while (!stop_poll.load(std::memory_order_relaxed)) {
				(void)http_request(
					port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
				(void)http_request(
					port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
			}
		});
		for (int k = 0; k < 3; k++) {
			std::string b =
				R"({"model":"test-qwen35","messages":[{"role":"system","content":"abc"},{"role":"user","content":"def"}],"max_tokens":4,"temperature":0})";
			std::string resp = http_request(
				port,
				"POST /v1/chat/completions HTTP/1.1\r\nHost: "
				"localhost\r\nContent-Type: application/json\r\nContent-Length: " +
					std::to_string(b.size()) + "\r\n\r\n" + b);
			CHECK(resp.find("200 OK") != std::string::npos, "concurrent chat 200");
		}
		stop_poll.store(true, std::memory_order_relaxed);
		poller.join();
	}

	std::string r_st = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_st.find("200 OK") != std::string::npos &&
	              http_body(r_st).find("\"cinder\"") != std::string::npos &&
	              http_body(r_st).find("\"kv_pool\"") != std::string::npos,
	      "/v1/status check");
	std::string r_m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_m.find("200 OK") != std::string::npos &&
	              r_m.find("cinder_serve_output_tokens_total") != std::string::npos &&
	              r_m.find("cinder_serve_prefix_cache_hits_total") != std::string::npos &&
	              r_m.find("cinder_serve_kv_blocks_total") != std::string::npos &&
	              r_m.find("cinder_serve_kv_blocks_used") != std::string::npos &&
	              r_m.find("cinder_serve_kv_blocks_warm") != std::string::npos &&
	              r_m.find("cinder_serve_kv_shared_hits_total") != std::string::npos &&
	              r_m.find("cinder_serve_kv_preemptions_total") != std::string::npos,
	      "/metrics check");

	/* 10. Clean fast stop() even while an idle client socket is still open */
	int idle_fd = ::socket(AF_INET, SOCK_STREAM, 0);
	CHECK(idle_fd >= 0, "idle socket");
	struct sockaddr_in sa_idle{};
	sa_idle.sin_family = AF_INET;
	sa_idle.sin_port = htons(port);
	inet_pton(AF_INET, "127.0.0.1", &sa_idle.sin_addr);
	CHECK(::connect(idle_fd, reinterpret_cast<struct sockaddr *>(&sa_idle), sizeof(sa_idle)) ==
	              0,
	      "idle connect");
	/* Send partial HTTP request so handler thread is blocked in recv() */
	(void)::send(idle_fd, "GET /health", 11, 0);
	usleep(20000);

	auto t_stop0 = std::chrono::steady_clock::now();
	srv.stop();
	auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			       std::chrono::steady_clock::now() - t_stop0)
	                       .count();
	::close(idle_fd);
	CHECK(stop_ms < 2000, "srv.stop() hung on idle client socket");

	/* 11. /v1/completions stream+echo under queue-full 503 must NOT emit 200 OK SSE headers */
	{
		ServerOptions qopts = sopts;
		qopts.max_queue = 1u;
		qopts.engine.context_len = 256u;
		CinderServer qsrv;
		CHECK(qsrv.start(qopts, &err) == 0 && qsrv.wait_ready(15000u, &err) == 0,
		      "q-full server");
		const uint16_t qport = qsrv.bound_port();

		std::string slow_body =
			R"({"model":"test-qwen35","prompt":"abc","max_tokens":180,"temperature":0,"stream":true,"echo":true})";
		std::string req_str =
			"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
			"application/json\r\nContent-Length: " +
			std::to_string(slow_body.size()) + "\r\n\r\n" + slow_body;

		constexpr size_t kN = 8u;
		std::vector<std::string> resps(kN);
		std::vector<std::thread> ths;
		std::atomic<size_t> ready_cnt{0u};
		std::atomic<bool> go{false};
		for (size_t i = 0; i < kN; i++) {
			ths.emplace_back([&, i]() {
				int fd = ::socket(AF_INET, SOCK_STREAM, 0);
				if (fd < 0)
					return;
				struct sockaddr_in sa{};
				sa.sin_family = AF_INET;
				sa.sin_port = htons(qport);
				inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
				if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa),
				              sizeof(sa)) != 0) {
					::close(fd);
					return;
				}
				ready_cnt.fetch_add(1u, std::memory_order_release);
				while (!go.load(std::memory_order_acquire))
					usleep(100);
				(void)::send(fd, req_str.data(), req_str.size(), 0);
				char buf[4096];
				for (;;) {
					ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
					if (n <= 0)
						break;
					resps[i].append(buf, static_cast<size_t>(n));
				}
				::close(fd);
			});
		}
		while (ready_cnt.load(std::memory_order_acquire) < kN)
			usleep(500);
		go.store(true, std::memory_order_release);
		for (auto &t : ths)
			t.join();

		size_t saw_503 = 0u, saw_200 = 0u;
		for (const auto &r : resps) {
			if (r.find("503 Service Unavailable") != std::string::npos) {
				saw_503++;
				CHECK(r.rfind("HTTP/1.1 503", 0) == 0,
				      "503 under stream+echo must not prepend 200 OK SSE headers");
			} else {
				saw_200++;
				CHECK(r.rfind("HTTP/1.1 200 OK", 0) == 0 &&
				              r.find("\"text\":\"abc\"") != std::string::npos &&
				              r.find("data: [DONE]") != std::string::npos,
				      "admitted stream+echo completion must be valid SSE with "
				      "echoed prompt");
			}
		}
		CHECK(saw_503 > 0u, "Test #11 must actually observe >= 1 queue-full 503 response");
		CHECK(saw_200 > 0u, "Test #11 must actually admit >= 1 streaming response");
		qsrv.stop();
	}

	/* 12. Concurrent stop() vs wait_ready(0) during loading (must never deadlock or leave is_ready()) */
	for (int iter = 0; iter < 16; iter++) {
		CinderServer csrv;
		CHECK(csrv.start(sopts, &err) == 0, "concurrent stop/wait start");
		std::atomic<bool> waiter_done{false};
		std::thread waiter([&]() {
			(void)csrv.wait_ready(0u, nullptr);
			waiter_done.store(true, std::memory_order_release);
		});
		if (iter % 2 == 1)
			usleep(1000);
		csrv.stop();
		waiter.join();
		CHECK(waiter_done.load(std::memory_order_acquire),
		      "wait_ready(0) must wake on stop()");
		CHECK(!csrv.is_ready(), "stopped server must never report is_ready() == true");
	}

	std::printf(
		"[PASS] loopback_http_server "
		"(health/models/chat/sse/chunked/100-continue/errors/queue503/races/fast-stop)\n");
}

/*
 * Multi-token split UTF-8 streaming test over /v1/chat/completions AND
 * /v1/completions with NO stop sequences:
 *   Token 1 decodes to "\xE4\xBA" (first 2 bytes of U+4EBA '人')
 *   Token 2 decodes to "\xBA"     (final byte of U+4EBA '人')
 *   Token 3 is "<|im_end|>" (EOS)
 * Every emitted SSE JSON chunk must contain valid UTF-8, and the concatenated
 * output must equal "\xE4\xBA\xBA".
 */

} /* namespace cinder::serve_test */
