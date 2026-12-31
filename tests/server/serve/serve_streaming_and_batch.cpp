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

void test_utf8_streaming_no_stop(const fs::path &tmp_root)
{
	fs::path dir = tmp_root / "q3_split_utf8";
	fs::create_directories(dir);
	const uint32_t V = 48u, D = 64u, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = 1;
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["tie_word_embeddings"] = false;
	write_text(dir / "config.json", json_stringify(cfg));

	/* ByteLevel GPT-2 tokens: U+00E4 = 0xE4 ("\xC3\xA4"), U+00BA = 0xBA ("\xC2\xBA"). */
	JsonValue vocab = JsonValue::make_object();
	vocab["a"] = 0;
	vocab["\xC3\xA4\xC2\xBA"] =
		1;             /* decodes to raw bytes "\xE4\xBA" (incomplete 3-byte UTF-8) */
	vocab["\xC2\xBA"] = 2; /* decodes to raw byte  "\xBA"     (completes U+4EBA) */
	for (uint32_t i = 3u; i < V - 4u; i++)
		vocab["w" + std::to_string(i)] = static_cast<int64_t>(i);
	JsonValue added = JsonValue::make_array();
	auto sp = [&](uint32_t id, const char *s, bool is_sp) {
		JsonValue a = JsonValue::make_object();
		a["id"] = static_cast<int64_t>(id);
		a["content"] = s;
		a["special"] = is_sp;
		added.push_back(std::move(a));
	};
	sp(V - 4u, "<|im_start|>", true);
	sp(V - 3u, "<|im_end|>", true);
	sp(V - 2u, "<think>", false);
	sp(V - 1u, "</think>", false);

	JsonValue m = JsonValue::make_object();
	m["type"] = "BPE";
	m["vocab"] = std::move(vocab);
	m["merges"] = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object();
	dec["type"] = "ByteLevel";
	JsonValue tj = JsonValue::make_object();
	tj["model"] = std::move(m);
	tj["added_tokens"] = std::move(added);
	tj["decoder"] = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));

	/* Deterministic 3-state identity residual transition:
	 *   any prompt token (dim 0 = +2) -> token 1 (dim 1 = +2) -> token 2 (dim 2 = +2) -> EOS (V-3) */
	std::vector<float> emb(V * D, 0.0f);
	std::vector<float> head(V * D, 0.0f);
	for (uint32_t t = 0; t < V; t++)
		emb[t * D + 0u] = 2.0f;
	emb[1u * D + 0u] = 0.0f;
	emb[1u * D + 1u] = 2.0f;
	emb[2u * D + 0u] = 0.0f;
	emb[2u * D + 2u] = 2.0f;
	head[1u * D + 0u] = 5.0f;
	head[2u * D + 1u] = 5.0f;
	head[(V - 3u) * D + 2u] = 5.0f;

	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, emb);
	add_bf16(ts, "lm_head.weight", {V, D}, head);
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	std::string p0 = "model.layers.0.";
	add_bf16(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_bf16(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_bf16(ts, p0 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	add_bf16(ts, p0 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	add_bf16(ts, p0 + "self_attn.q_proj.weight", {NH * HD, D},
	         std::vector<float>(NH * HD * D, 0.0f));
	add_bf16(ts, p0 + "self_attn.k_proj.weight", {NKV * HD, D},
	         std::vector<float>(NKV * HD * D, 0.0f));
	add_bf16(ts, p0 + "self_attn.v_proj.weight", {NKV * HD, D},
	         std::vector<float>(NKV * HD * D, 0.0f));
	add_bf16(ts, p0 + "self_attn.o_proj.weight", {D, NH * HD},
	         std::vector<float>(D * NH * HD, 0.0f));
	add_bf16(ts, p0 + "mlp.gate_proj.weight", {FF, D}, std::vector<float>(FF * D, 0.0f));
	add_bf16(ts, p0 + "mlp.up_proj.weight", {FF, D}, std::vector<float>(FF * D, 0.0f));
	add_bf16(ts, p0 + "mlp.down_proj.weight", {D, FF}, std::vector<float>(D * FF, 0.0f));
	write_sf(dir / "model.safetensors", ts);

	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "utf8-qwen3";
	sopts.reasoning_format = ReasoningFormat::None;
	sopts.engine.model_path = dir.string();
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.context_len = 64u;
	sopts.engine.max_tokens = 8u;
	sopts.engine.temperature = 0.0f;
	sopts.engine.prefix_cache_slots = 0u;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	auto verify_sse_utf8 = [&](const std::string &endpoint, const std::string &json_body,
	                           bool is_chat) {
		std::string resp = http_request(
			port, "POST " + endpoint +
				      " HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
				      "application/json\r\nContent-Length: " +
				      std::to_string(json_body.size()) + "\r\n\r\n" + json_body);
		CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0,
		      "UTF-8 SSE request must return 200 OK");
		std::string assembled;
		size_t pos = 0;
		size_t data_chunks = 0;
		while ((pos = resp.find("data: ", pos)) != std::string::npos) {
			pos += 6u;
			size_t nl = resp.find('\n', pos);
			std::string payload = (nl == std::string::npos)
			                              ? resp.substr(pos)
			                              : resp.substr(pos, nl - pos);
			if (!payload.empty() && payload.back() == '\r')
				payload.pop_back();
			if (payload == "[DONE]")
				break;
			CHECK(is_valid_utf8(payload),
			      "SSE JSON payload must be valid UTF-8 (no split codepoints)");
			JsonValue j;
			std::string perr;
			CHECK(json_parse(payload, j, &perr) == 0 && j.is_object(), perr.c_str());
			data_chunks++;
			const JsonValue *choices = j.find("choices");
			if (choices && choices->is_array() && !choices->as_array().empty()) {
				const JsonValue &c0 = choices->as_array()[0];
				if (is_chat) {
					if (const JsonValue *d = c0.find("delta");
					    d && d->is_object()) {
						if (const JsonValue *ct = d->find("content");
						    ct && ct->is_string()) {
							CHECK(is_valid_utf8(ct->as_string()),
							      "chat SSE delta.content invalid "
							      "UTF-8");
							assembled.append(ct->as_string());
						}
					}
				} else {
					if (const JsonValue *tx = c0.find("text");
					    tx && tx->is_string()) {
						CHECK(is_valid_utf8(tx->as_string()),
						      "completions SSE text invalid UTF-8");
						assembled.append(tx->as_string());
					}
				}
			}
		}
		CHECK(data_chunks >= 2u, "expected streaming SSE chunks");
		CHECK(assembled == "\xE4\xBA\xBA", "reassembled split UTF-8 output mismatch");
	};

	verify_sse_utf8(
		"/v1/chat/completions",
		R"({"model":"utf8-qwen3","messages":[{"role":"user","content":"a"}],"max_tokens":8,"temperature":0,"stream":true})",
		true);
	verify_sse_utf8(
		"/v1/completions",
		R"({"model":"utf8-qwen3","prompt":"a","max_tokens":8,"temperature":0,"stream":true})",
		false);

	srv.stop();
	std::printf("[PASS] utf8_streaming_no_stop (ByteLevel BPE split CJK over chat & "
	            "completions SSE)\n");
}

void test_loopback_concurrent_batch_sse(const fs::path &model_dir, bool cpu_only)
{
	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "batch-qwen35";
	sopts.engine.mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
	sopts.engine.model_path = model_dir.string();
	sopts.engine.context_len = 128u;
	sopts.engine.prefill_chunk = 4u;
	sopts.engine.max_tokens = 16u;
	sopts.engine.max_batch_size = 4u;
	sopts.engine.prefix_cache_slots = 4u;
	sopts.engine.prefix_cache_mb = 64u;
	sopts.reasoning_format = ReasoningFormat::None;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0, err.c_str());
	CHECK(srv.wait_ready(10000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	/* Check batch telemetry in /v1/status and /metrics */
	std::string r_st = http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_st.find("\"max_batch_size\":4") != std::string::npos,
	      "/v1/status max_batch_size=4");
	std::string r_m = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_m.find("cinder_serve_max_batch_size 4") != std::string::npos &&
	              r_m.find("cinder_serve_batch_size 0") != std::string::npos &&
	              r_m.find("cinder_serve_spec_mode_active 0") != std::string::npos,
	      "/metrics batch gauges");

	const std::vector<std::string> prompts = {"abc", "def", "ghi", "abcdef"};
	auto make_sse_req = [&](const std::string &prompt, int max_tok) {
		std::string body = "{\"model\":\"batch-qwen35\",\"messages\":[{\"role\":\"user\","
		                   "\"content\":\"" +
		                   prompt + "\"}],\"max_tokens\":" + std::to_string(max_tok) +
		                   ",\"temperature\":0,\"stream\":true}";
		return "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
		       "application/json\r\nContent-Length: " +
		       std::to_string(body.size()) + "\r\n\r\n" + body;
	};

	/* 1. Solo baseline for each prompt */
	std::vector<std::string> baseline(4u);
	for (size_t i = 0u; i < 4u; i++) {
		std::string resp = http_request(port, make_sse_req(prompts[i], 8));
		CHECK(resp.find("200 OK") != std::string::npos &&
		              resp.find("data: [DONE]") != std::string::npos,
		      "baseline SSE ok");
		baseline[i] = extract_sse_content(resp);
		CHECK(!baseline[i].empty(), "baseline content non-empty");
	}

	/* 2. Four concurrent SSE clients */
	{
		std::vector<std::string> got(4u);
		std::vector<bool> ok(4u, false);
		std::vector<std::thread> clients;
		for (size_t i = 0u; i < 4u; i++) {
			clients.emplace_back([&, i]() {
				std::string resp = http_request(port, make_sse_req(prompts[i], 8));
				ok[i] = (resp.find("200 OK") != std::string::npos &&
				         resp.find("data: [DONE]") != std::string::npos);
				got[i] = extract_sse_content(resp);
			});
		}
		for (auto &t : clients)
			t.join();
		for (size_t i = 0u; i < 4u; i++) {
			CHECK(ok[i], "concurrent SSE client failed");
			CHECK(got[i] == baseline[i],
			      "concurrent SSE output diverged from solo baseline");
		}
	}

	/* 3. Four concurrent SSE clients where client 1 abruptly disconnects mid-stream */
	{
		std::vector<std::string> got(4u);
		std::vector<bool> ok(4u, false);
		std::vector<std::thread> clients;
		for (size_t i = 0u; i < 4u; i++) {
			if (i == 1u) {
				clients.emplace_back([&, i]() {
					int fd = ::socket(AF_INET, SOCK_STREAM, 0);
					if (fd < 0)
						return;
					struct sockaddr_in sa{};
					sa.sin_family = AF_INET;
					sa.sin_port = htons(port);
					inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
					if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa),
					              sizeof(sa)) == 0) {
						std::string req = make_sse_req(prompts[i], 32);
						(void)::send(fd, req.data(), req.size(), 0);
						char buf[128];
						(void)::recv(fd, buf, sizeof(buf), 0);
						ok[i] = true;
					}
					::close(fd);
				});
			} else {
				clients.emplace_back([&, i]() {
					std::string resp =
						http_request(port, make_sse_req(prompts[i], 8));
					ok[i] = (resp.find("200 OK") != std::string::npos &&
					         resp.find("data: [DONE]") != std::string::npos);
					got[i] = extract_sse_content(resp);
				});
			}
		}
		for (auto &t : clients)
			t.join();
		CHECK(ok[1], "disconnect client connected");
		for (size_t i : {0u, 2u, 3u}) {
			CHECK(ok[i], "surviving concurrent SSE client failed");
			CHECK(got[i] == baseline[i], "surviving SSE client output diverged");
		}
	}

	/* Verify server drained cleanly back to batch_size == 0 */
	std::string r_m2 = http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(r_m2.find("cinder_serve_batch_size 0") != std::string::npos,
	      "batch_size must drain to 0");

	srv.stop();
	std::printf("[PASS] loopback_concurrent_batch_sse (4-client SSE + 1-of-4 disconnect + "
	            "metrics)\n");
}

void test_batched_backpressure_and_queued_cancel(const fs::path &model_dir)
{
	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "bp-qwen35";
	sopts.max_queue = 2u;
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.model_path = model_dir.string();
	sopts.engine.context_len = 2048u;
	sopts.engine.prefill_chunk = 4u;
	sopts.engine.max_tokens = 16u;
	sopts.engine.max_batch_size = 2u;
	sopts.engine.prefix_cache_slots = 0u;
	sopts.reasoning_format = ReasoningFormat::None;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	auto parse_metric_u64 = [&](const char *metric_name) -> uint64_t {
		std::string m =
			http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
		std::string key = std::string("\n") + metric_name + " ";
		size_t p = m.find(key);
		if (p == std::string::npos)
			return 0u;
		return std::strtoull(m.c_str() + p + key.size(), nullptr, 10);
	};

	auto make_req = [&](int max_tok) {
		std::string body = "{\"model\":\"bp-qwen35\",\"messages\":[{\"role\":\"user\","
		                   "\"content\":\"abc\"}],"
		                   "\"max_tokens\":" +
		                   std::to_string(max_tok) + ",\"temperature\":0,\"stream\":true}";
		return "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
		       "application/json\r\nContent-Length: " +
		       std::to_string(body.size()) + "\r\n\r\n" + body;
	};

	/* 1. Burst 8 concurrent long SSE clients with max_batch_size=2 & max_queue=2:
	 *    must enforce 503 backpressure AND report queued_requests > 0 in /metrics & /v1/status */
	{
		const std::string req_str = make_req(1200);
		constexpr size_t kN = 8u;
		std::vector<std::string> resps(kN);
		std::vector<std::thread> ths;
		std::atomic<size_t> ready_cnt{0u};
		std::atomic<bool> poller_ready{false};
		std::atomic<bool> go{false};
		std::atomic<bool> stop_poll{false};
		std::atomic<uint64_t> max_queued_metrics{0u};
		std::atomic<uint64_t> max_queued_status{0u};

		std::thread poller([&]() {
			poller_ready.store(true, std::memory_order_release);
			while (!stop_poll.load(std::memory_order_acquire)) {
				const bool need_m =
					max_queued_metrics.load(std::memory_order_relaxed) == 0u;
				const bool need_s =
					max_queued_status.load(std::memory_order_relaxed) == 0u;
				if (!need_m && !need_s)
					break;
				if (need_m) {
					uint64_t qm =
						parse_metric_u64("cinder_serve_queued_requests");
					uint64_t prev =
						max_queued_metrics.load(std::memory_order_relaxed);
					while (qm > prev &&
					       !max_queued_metrics.compare_exchange_weak(prev,
					                                                 qm)) {}
				}
				if (need_s) {
					std::string st = http_request(
						port, "GET /v1/status HTTP/1.1\r\nHost: "
						      "localhost\r\n\r\n");
					JsonValue sj;
					if (json_parse(http_body(st), sj) == 0 && sj.is_object()) {
						const JsonValue *data = sj.find("data");
						if (data && data->is_array() &&
						    !data->as_array().empty()) {
							const JsonValue *co =
								data->as_array()[0].find("cinder");
							const JsonValue *so =
								(co && co->is_object())
									? co->find("status")
									: nullptr;
							const JsonValue *qv =
								(so && so->is_object())
									? so->find(
										  "queued_requests")
									: nullptr;
							if (qv && qv->is_number()) {
								uint64_t qs = static_cast<uint64_t>(
									std::max<int64_t>(
										0, qv->as_int(0)));
								uint64_t ps = max_queued_status.load(
									std::memory_order_relaxed);
								while (qs > ps &&
								       !max_queued_status
								                .compare_exchange_weak(
											ps, qs)) {}
							}
						}
					}
				}
				usleep(500);
			}
		});

		for (size_t i = 0u; i < kN; i++) {
			ths.emplace_back([&, i]() {
				int fd = ::socket(AF_INET, SOCK_STREAM, 0);
				if (fd < 0)
					return;
				struct sockaddr_in sa{};
				sa.sin_family = AF_INET;
				sa.sin_port = htons(port);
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

		while (ready_cnt.load(std::memory_order_acquire) < kN ||
		       !poller_ready.load(std::memory_order_acquire))
			usleep(500);
		go.store(true, std::memory_order_release);
		for (auto &t : ths)
			t.join();
		stop_poll.store(true, std::memory_order_release);
		poller.join();

		size_t saw_503 = 0u, saw_200 = 0u;
		for (const auto &r : resps) {
			if (r.find("503 Service Unavailable") != std::string::npos) {
				saw_503++;
				CHECK(r.rfind("HTTP/1.1 503", 0) == 0,
				      "batched 503 must be clean HTTP 503");
			} else if (r.find("200 OK") != std::string::npos &&
			           r.find("data: [DONE]") != std::string::npos) {
				saw_200++;
			}
		}
		CHECK(saw_503 > 0u,
		      "batched server with max_batch_size=2 max_queue=2 must return >=1 503");
		CHECK(saw_200 >= 2u, "batched server must complete >=2 admitted requests");
		CHECK(max_queued_metrics.load() > 0u && max_queued_status.load() > 0u,
		      "queued_requests telemetry in /metrics and /v1/status must observe waiting "
		      "requests");
	}

	/* 2. Disconnected queued client must be swept promptly while 2 active slots stay busy */
	{
		const std::string long_req = make_req(1200);
		std::vector<std::string> active_resps(2u);
		std::vector<std::thread> active_ths;
		std::atomic<size_t> act_ready{0u};
		std::atomic<bool> act_go{false};
		for (size_t i = 0u; i < 2u; i++) {
			active_ths.emplace_back([&, i]() {
				int fd = ::socket(AF_INET, SOCK_STREAM, 0);
				if (fd < 0)
					return;
				struct sockaddr_in sa{};
				sa.sin_family = AF_INET;
				sa.sin_port = htons(port);
				inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
				if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa),
				              sizeof(sa)) != 0) {
					::close(fd);
					return;
				}
				act_ready.fetch_add(1u, std::memory_order_release);
				while (!act_go.load(std::memory_order_acquire))
					usleep(100);
				(void)::send(fd, long_req.data(), long_req.size(), 0);
				char buf[4096];
				for (;;) {
					ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
					if (n <= 0)
						break;
					active_resps[i].append(buf, static_cast<size_t>(n));
				}
				::close(fd);
			});
		}
		while (act_ready.load(std::memory_order_acquire) < 2u)
			usleep(200);
		act_go.store(true, std::memory_order_release);

		/* Wait until both batch slots are occupied */
		bool saturated = false;
		for (int w = 0; w < 2000; w++) {
			if (parse_metric_u64("cinder_serve_batch_size") == 2u) {
				saturated = true;
				break;
			}
			usleep(1000);
		}
		CHECK(saturated, "expected batch_size == 2 while 2 long requests run");

		/* Enqueue a 3rd client into queue_, confirm queued_requests >= 1, then abruptly close it */
		int qfd = ::socket(AF_INET, SOCK_STREAM, 0);
		CHECK(qfd >= 0, "queued disconnect socket");
		struct sockaddr_in sa{};
		sa.sin_family = AF_INET;
		sa.sin_port = htons(port);
		inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
		CHECK(::connect(qfd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) == 0,
		      "queued disconnect connect");
		(void)::send(qfd, long_req.data(), long_req.size(), 0);

		bool saw_queued = false;
		for (int w = 0; w < 2000; w++) {
			if (parse_metric_u64("cinder_serve_queued_requests") >= 1u) {
				saw_queued = true;
				break;
			}
			usleep(1000);
		}
		::close(qfd); /* Disconnect while queued! */

		bool swept_while_active = false;
		for (int w = 0; w < 2000; w++) {
			if (parse_metric_u64("cinder_serve_queued_requests") == 0u) {
				swept_while_active = true;
				break;
			}
			usleep(2000);
		}
		CHECK(saw_queued, "3rd client should have been observed in queue_");
		CHECK(swept_while_active,
		      "disconnected queued client must be swept promptly from queue_");

		for (auto &t : active_ths)
			t.join();
		CHECK(active_resps[0].find("200 OK") != std::string::npos &&
		              active_resps[0].find("data: [DONE]") != std::string::npos &&
		              active_resps[1].find("200 OK") != std::string::npos &&
		              active_resps[1].find("data: [DONE]") != std::string::npos,
		      "active batch slots must finish cleanly after queued client disconnect");
	}

	srv.stop();
	std::printf("[PASS] batched_backpressure_and_queued_cancel (max_batch=2 max_queue=2 "
	            "503/metrics/queued-cancel)\n");
}

void test_batched_stop_under_active_load(const fs::path &model_dir)
{
	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "stop-load-qwen35";
	sopts.max_queue = 8u;
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.model_path = model_dir.string();
	sopts.engine.context_len = 2048u;
	sopts.engine.prefill_chunk = 4u;
	sopts.engine.max_tokens = 16u;
	sopts.engine.max_batch_size = 4u;
	sopts.engine.prefix_cache_slots = 0u;
	sopts.reasoning_format = ReasoningFormat::None;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	auto parse_metric_u64 = [&](const char *metric_name) -> uint64_t {
		std::string m =
			http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
		std::string key = std::string("\n") + metric_name + " ";
		size_t p = m.find(key);
		if (p == std::string::npos)
			return 0u;
		return std::strtoull(m.c_str() + p + key.size(), nullptr, 10);
	};

	std::string body =
		R"({"model":"stop-load-qwen35","messages":[{"role":"user","content":"abc"}],"max_tokens":1500,"temperature":0,"stream":true})";
	std::string req_str = "POST /v1/chat/completions HTTP/1.1\r\nHost: "
	                      "localhost\r\nContent-Type: application/json\r\nContent-Length: " +
	                      std::to_string(body.size()) + "\r\n\r\n" + body;

	/* Launch 6 concurrent streaming clients (4 active batch slots + 2 queued waiters) */
	constexpr size_t kClients = 6u;
	std::vector<std::thread> clients;
	std::atomic<size_t> connected{0u};
	std::atomic<bool> go{false};
	for (size_t i = 0u; i < kClients; i++) {
		clients.emplace_back([&]() {
			int fd = ::socket(AF_INET, SOCK_STREAM, 0);
			if (fd < 0)
				return;
			struct sockaddr_in sa{};
			sa.sin_family = AF_INET;
			sa.sin_port = htons(port);
			inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
			if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) !=
			    0) {
				::close(fd);
				return;
			}
			connected.fetch_add(1u, std::memory_order_release);
			while (!go.load(std::memory_order_acquire))
				usleep(100);
			(void)::send(fd, req_str.data(), req_str.size(), 0);
			char buf[4096];
			for (;;) {
				ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
				if (n <= 0)
					break;
			}
			::close(fd);
		});
	}

	while (connected.load(std::memory_order_acquire) < kClients)
		usleep(200);
	go.store(true, std::memory_order_release);

	/* Wait until all 4 batch slots are active and >=1 waiter is queued */
	bool saw_loaded = false;
	for (int w = 0; w < 600; w++) {
		if (parse_metric_u64("cinder_serve_batch_size") == 4u &&
		    parse_metric_u64("cinder_serve_queued_requests") >= 1u) {
			saw_loaded = true;
			break;
		}
		usleep(500);
	}
	CHECK(saw_loaded, "expected 4 active batch slots + >=1 queued waiter before stop()");

	auto t0 = std::chrono::steady_clock::now();
	srv.stop();
	auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			       std::chrono::steady_clock::now() - t0)
	                       .count();

	for (auto &t : clients)
		t.join();

	CHECK(!srv.is_ready(), "stopped multi-slot server must not report is_ready()");
	CHECK(stop_ms < 2000,
	      "CinderServer::stop() under active 4-slot load + queued waiters took >= 2s");
	std::printf(
		"[PASS] batched_stop_under_active_load (4 active + 2 queued drained in %lld ms)\n",
		static_cast<long long>(stop_ms));
}

} /* namespace cinder::serve_test */
