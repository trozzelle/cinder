#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"
#include "quant/quant_format.h"

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_serve_kv_pool_quant_and_enospc(const fs::path &model_dir, bool cpu_only)
{
	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "kv-q8-qwen35";
	sopts.engine.model_path = model_dir.string();
	sopts.engine.mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
	sopts.engine.context_len = 128u;
	sopts.engine.max_tokens = 8u;
	sopts.engine.max_batch_size = 2u;
	sopts.engine.kv_type_k = KvCacheType::Q8_0;
	sopts.engine.kv_type_v = KvCacheType::Q8_0;
	sopts.engine.kv_pool_tokens = 32u; /* 2 blocks */
	sopts.engine.prefix_cache_slots = 0u;
	sopts.reasoning_format = ReasoningFormat::None;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	/* 1. Validate /v1/status cinder.kv_pool schema */
	{
		std::string r_st =
			http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_st.find("200 OK") != std::string::npos, "kv_pool /v1/status 200");
		JsonValue root;
		CHECK(json_parse(http_body(r_st), root, &err) == 0 && root.is_object(),
		      "kv_pool status JSON");
		const JsonValue *data = root.find("data");
		CHECK(data && data->is_array() && !data->as_array().empty(), "kv_pool status data");
		const JsonValue *cobj = data->as_array()[0].find("cinder");
		CHECK(cobj && cobj->is_object(), "kv_pool status cinder");
		const JsonValue *kv = cobj->find("kv_pool");
		CHECK(kv && kv->is_object(), "cinder.kv_pool object missing");
		CHECK(kv->find("block_size") && kv->find("block_size")->as_int(-1) == 16,
		      "block_size==16");
		CHECK(kv->find("total_blocks") && kv->find("total_blocks")->as_int(-1) == 2,
		      "total_blocks==2");
		CHECK(kv->find("used_blocks") && kv->find("used_blocks")->as_int(-1) == 0,
		      "used_blocks==0");
		CHECK(kv->find("warm_blocks") && kv->find("warm_blocks")->as_int(-1) == 0,
		      "warm_blocks==0");
		CHECK(kv->find("free_blocks") && kv->find("free_blocks")->as_int(-1) == 2,
		      "free_blocks==2");
		CHECK(kv->find("shared_block_hits") &&
		              kv->find("shared_block_hits")->as_int(-1) == 0,
		      "shared_hits==0");
		CHECK(kv->find("block_evictions") && kv->find("block_evictions")->as_int(-1) == 0,
		      "evictions==0");
		CHECK(kv->find("preemptions") && kv->find("preemptions")->as_int(-1) == 0,
		      "preemptions==0");
		CHECK(kv->find("kv_type_k") && kv->find("kv_type_k")->as_string() == "q8_0",
		      "kv_type_k==q8_0");
		CHECK(kv->find("kv_type_v") && kv->find("kv_type_v")->as_string() == "q8_0",
		      "kv_type_v==q8_0");
		CHECK(kv->find("state_format") && kv->find("state_format")->as_string() == "fp32",
		      "state_format==fp32");
		CHECK(kv->find("cached_state_format") &&
		              kv->find("cached_state_format")->as_string() == "fp32",
		      "cached_state_format==fp32");
	}

	/* 2. Validate /metrics emits all 5 cinder_serve_kv_* lines */
	{
		std::string r_m =
			http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_m.find("200 OK") != std::string::npos, "kv /metrics 200");
		CHECK(r_m.find("cinder_serve_kv_blocks_total 2\n") != std::string::npos,
		      "kv_blocks_total");
		CHECK(r_m.find("cinder_serve_kv_blocks_used 0\n") != std::string::npos,
		      "kv_blocks_used");
		CHECK(r_m.find("cinder_serve_kv_blocks_warm 0\n") != std::string::npos,
		      "kv_blocks_warm");
		CHECK(r_m.find("cinder_serve_kv_shared_hits_total 0\n") != std::string::npos,
		      "kv_shared_hits");
		CHECK(r_m.find("cinder_serve_kv_preemptions_total 0\n") != std::string::npos,
		      "kv_preemptions");
	}

	/* 3. Streaming Q8_0 completion end-to-end */
	{
		std::string body =
			R"({"model":"kv-q8-qwen35","messages":[{"role":"user","content":"abcd"}],"max_tokens":4,"temperature":0,"stream":true})";
		std::string resp = http_request(
			port, "POST /v1/chat/completions HTTP/1.1\r\nHost: "
			      "localhost\r\nContent-Type: application/json\r\nContent-Length: " +
				      std::to_string(body.size()) + "\r\n\r\n" + body);
		CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0 &&
		              resp.find("text/event-stream") != std::string::npos &&
		              resp.find("data: [DONE]") != std::string::npos,
		      "Q8_0 streaming chat completion must succeed");
	}

	/* 4. Oversized prompt exceeding tight kv_pool_tokens (40 tokens > 32) maps to HTTP 400 */
	{
		const std::string long_prompt(40u, 'a');
		std::string cmp_body = "{\"model\":\"kv-q8-qwen35\",\"prompt\":\"" + long_prompt +
		                       "\",\"max_tokens\":4,\"temperature\":0,\"stream\":true}";
		std::string r_cmp = http_request(
			port, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
			      "application/json\r\nContent-Length: " +
				      std::to_string(cmp_body.size()) + "\r\n\r\n" + cmp_body);
		CHECK(r_cmp.rfind("HTTP/1.1 400 Bad Request", 0) == 0 &&
		              http_body(r_cmp).find("\"invalid_request_error\"") !=
		                      std::string::npos,
		      "/v1/completions oversized prompt must map -ENOSPC to HTTP 400 "
		      "invalid_request_error");

		std::string chat_body = "{\"model\":\"kv-q8-qwen35\",\"messages\":[{\"role\":"
		                        "\"user\",\"content\":\"" +
		                        long_prompt + "\"}],\"max_tokens\":4,\"temperature\":0}";
		std::string r_chat = http_request(
			port, "POST /v1/chat/completions HTTP/1.1\r\nHost: "
			      "localhost\r\nContent-Type: application/json\r\nContent-Length: " +
				      std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body);
		CHECK(r_chat.rfind("HTTP/1.1 400 Bad Request", 0) == 0 &&
		              http_body(r_chat).find("\"invalid_request_error\"") !=
		                      std::string::npos,
		      "/v1/chat/completions oversized prompt must map -ENOSPC to HTTP 400 "
		      "invalid_request_error");
	}

	srv.stop();
	std::printf("[PASS] serve_kv_pool_quant_and_enospc (%s): /v1/status + /metrics + Q8_0 SSE "
	            "+ 400 -ENOSPC ok\n",
	            cpu_only ? "cpu" : "metal");
}

void test_cpx_recurrent_namespace_isolation_and_validation(const fs::path &tmp_dir,
                                                           const fs::path &q3_dir,
                                                           const fs::path &q35_dir)
{
	/* 1. Upfront -EINVAL rejection of invalid live/cached recurrent state formats before weight load. */
	{
		EngineOptions bad{};
		bad.mode = ExecMode::SingleCpu;
		bad.model_path = q35_dir.string();
		bad.state_format = RecurrentStateFormat::Q8_0;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(bad, &err) == -EINVAL,
		      "DualGpuEngine::init rejects Q8_0 live state_format");
		bad.state_format = RecurrentStateFormat::Fp32;
		bad.cached_state_format_auto = false;
		bad.cached_state_format = static_cast<RecurrentStateFormat>(99u);
		CHECK(eng.init(bad, &err) == -EINVAL,
		      "DualGpuEngine::init rejects unknown cached_state_format");
	}

	std::vector<int32_t> prompt(16u);
	for (size_t i = 0u; i < prompt.size(); ++i)
		prompt[i] = static_cast<int32_t>(1u + i);

	auto run_and_get_ns = [&](const fs::path &model_dir, const fs::path &cache_dir,
	                          ExecMode mode, RecurrentStateFormat live_sf,
	                          RecurrentStateFormat cached_sf, std::string &out_ns) {
		out_ns.clear();
		std::error_code ec;
		fs::remove_all(cache_dir, ec);
		EngineOptions o{};
		o.mode = mode;
		o.first_gpu = GpuChoice::Cpu;
		o.second_gpu = GpuChoice::Cpu;
		o.model_path = model_dir.string();
		o.context_len = 64u;
		o.max_tokens = 2u;
		o.max_batch_size = 1u;
		o.prefill_chunk = 32u;
		o.temperature = 0.0f;
		o.prefix_cache_slots = 2u;
		o.prefix_cache_mb = 16u;
		o.prefix_cache_disk_mb = 16u;
		o.prefix_cache_dir = cache_dir.string();
		o.state_format = live_sf;
		o.cached_state_format_auto = false;
		o.cached_state_format = cached_sf;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, err.c_str());
		RunStats rs{};
		CHECK(eng.generate(prompt, 1u, rs, nullptr, &err) == 0, err.c_str());
		eng.shutdown();
		for (const auto &entry : fs::directory_iterator(cache_dir, ec)) {
			if (entry.is_directory()) {
				out_ns = entry.path().filename().string();
				return;
			}
		}
	};

	/* 2. Hybrid GDN model isolates all four (live, cached) combinations into distinct .cpx namespaces. */
	const fs::path cdir = tmp_dir / "cpx_rec_ns";
	std::string ns_f32_f32, ns_bf16_f32, ns_f32_q8, ns_bf16_q8;
	run_and_get_ns(q35_dir, cdir, ExecMode::SingleCpu, RecurrentStateFormat::Fp32,
	               RecurrentStateFormat::Fp32, ns_f32_f32);
	run_and_get_ns(q35_dir, cdir, ExecMode::SingleCpu, RecurrentStateFormat::Bf16,
	               RecurrentStateFormat::Fp32, ns_bf16_f32);
	run_and_get_ns(q35_dir, cdir, ExecMode::SingleCpu, RecurrentStateFormat::Fp32,
	               RecurrentStateFormat::Q8_0, ns_f32_q8);
	run_and_get_ns(q35_dir, cdir, ExecMode::SingleCpu, RecurrentStateFormat::Bf16,
	               RecurrentStateFormat::Q8_0, ns_bf16_q8);
	CHECK(!ns_f32_f32.empty() && !ns_bf16_f32.empty() && !ns_f32_q8.empty() &&
	              !ns_bf16_q8.empty(),
	      "hybrid .cpx namespaces created");
	CHECK(ns_f32_f32 != ns_bf16_f32 && ns_f32_f32 != ns_f32_q8 && ns_f32_f32 != ns_bf16_q8 &&
	              ns_bf16_f32 != ns_f32_q8 && ns_bf16_f32 != ns_bf16_q8 &&
	              ns_f32_q8 != ns_bf16_q8,
	      "hybrid GDN isolates all (live, cached) state format combinations");

	/* 3. Pure-attention strict-mode model (LayerSplit) ignores recurrent state flags (same namespace). */
	std::string ns_pure_f32, ns_pure_q8;
	run_and_get_ns(q3_dir, cdir, ExecMode::LayerSplit, RecurrentStateFormat::Fp32,
	               RecurrentStateFormat::Fp32, ns_pure_f32);
	run_and_get_ns(q3_dir, cdir, ExecMode::LayerSplit, RecurrentStateFormat::Bf16,
	               RecurrentStateFormat::Q8_0, ns_pure_q8);
	CHECK(!ns_pure_f32.empty() && ns_pure_f32 == ns_pure_q8,
	      "non-recurrent strict-mode model shares .cpx namespace regardless of recurrent state "
	      "flags");
	std::printf("[PASS] cpx_recurrent_namespace_isolation_and_validation\n");
}

void test_serve_single_slot_kv_pool_cap_and_cleanup(const fs::path &model_dir, bool cpu_only)
{
	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "kv-cap-single";
	sopts.engine.model_path = model_dir.string();
	sopts.engine.mode = cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
	sopts.engine.context_len = 128u;
	sopts.engine.max_tokens = 32u;
	sopts.engine.max_batch_size = 1u;  /* exercises DualGpuEngine::generate() path */
	sopts.engine.kv_pool_tokens = 32u; /* 2 blocks = 32 tokens < context_len (128) */
	sopts.engine.prefix_cache_slots = 0u;
	sopts.reasoning_format = ReasoningFormat::None;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err.c_str());
	const uint16_t port = srv.bound_port();

	auto check_idle_used_zero = [&](const char *tag) {
		std::string r_st =
			http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_st.find("200 OK") != std::string::npos, tag);
		JsonValue root;
		CHECK(json_parse(http_body(r_st), root, &err) == 0 && root.is_object(), tag);
		const JsonValue *cobj = root.find("data")->as_array()[0].find("cinder");
		const JsonValue *kv = cobj->find("kv_pool");
		const JsonValue *st = cobj->find("status");
		CHECK(kv && kv->find("used_blocks") && kv->find("used_blocks")->as_int(-1) == 0,
		      "single-slot generate() must return used_blocks to 0 while idle");
		CHECK(st && st->find("phase") && st->find("phase")->as_string() == "idle",
		      "single-slot server must return to idle phase");
	};

	/* 1. Non-streaming /v1/completions hitting tight 32-token pool mid-decode -> HTTP 200 finish_reason="length" */
	{
		const std::string p24(24u, 'a');
		std::string body = "{\"model\":\"kv-cap-single\",\"prompt\":\"" + p24 +
		                   "\",\"max_tokens\":20,\"temperature\":0}";
		std::string resp = http_request(
			port, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
			      "application/json\r\nContent-Length: " +
				      std::to_string(body.size()) + "\r\n\r\n" + body);
		CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0,
		      "single-slot mid-decode pool cap must return HTTP 200, not 400 -ENOSPC");
		JsonValue root;
		CHECK(json_parse(http_body(resp), root, &err) == 0 && root.is_object(),
		      "single cap JSON");
		const JsonValue *choices = root.find("choices");
		CHECK(choices && choices->is_array() && !choices->as_array().empty(),
		      "single cap choices");
		const JsonValue *fr = choices->as_array()[0].find("finish_reason");
		CHECK(fr && fr->as_string() == "length",
		      "single-slot mid-decode pool cap must report finish_reason=length");
		const JsonValue *usage = root.find("usage");
		CHECK(usage && usage->find("completion_tokens") &&
		              usage->find("completion_tokens")->as_int(0) >= 1 &&
		              usage->find("completion_tokens")->as_int(0) <= 9,
		      "single-slot mid-decode pool cap completion_tokens bounded by 32-token pool");
		check_idle_used_zero("idle after non-streaming cap");
	}

	/* 2. Streaming /v1/chat/completions hitting tight 32-token pool mid-decode -> clean SSE length + [DONE] */
	{
		const std::string p12(12u, 'b');
		std::string body = "{\"model\":\"kv-cap-single\",\"messages\":[{\"role\":\"user\","
		                   "\"content\":\"" +
		                   p12 +
		                   "\"}],\"max_tokens\":25,\"temperature\":0,\"stream\":true}";
		std::string resp = http_request(
			port, "POST /v1/chat/completions HTTP/1.1\r\nHost: "
			      "localhost\r\nContent-Type: application/json\r\nContent-Length: " +
				      std::to_string(body.size()) + "\r\n\r\n" + body);
		CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0 &&
		              resp.find("text/event-stream") != std::string::npos &&
		              resp.find("\"finish_reason\":\"length\"") != std::string::npos &&
		              resp.find("data: [DONE]") != std::string::npos,
		      "single-slot streaming mid-decode pool cap must emit finish_reason=length "
		      "and [DONE]");
		check_idle_used_zero("idle after streaming cap");
	}

	/* 3. Oversized prompt exceeding 32-token pool -> HTTP 400 invalid_request_error */
	{
		const std::string p40(40u, 'c');
		std::string body = "{\"model\":\"kv-cap-single\",\"prompt\":\"" + p40 +
		                   "\",\"max_tokens\":4,\"temperature\":0}";
		std::string resp = http_request(
			port, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
			      "application/json\r\nContent-Length: " +
				      std::to_string(body.size()) + "\r\n\r\n" + body);
		CHECK(resp.rfind("HTTP/1.1 400 Bad Request", 0) == 0 &&
		              http_body(resp).find("\"invalid_request_error\"") !=
		                      std::string::npos,
		      "single-slot oversized prompt must return HTTP 400 invalid_request_error");
		check_idle_used_zero("idle after oversized 400");
	}

	srv.stop();
	std::printf("[PASS] serve_single_slot_kv_pool_cap_and_cleanup (%s): 200 length + SSE "
	            "[DONE] + idle used==0 ok\n",
	            cpu_only ? "cpu" : "metal");
}

/* ---- Tool calling & structured outputs (grammar-constrained decoding) ---- */

} /* namespace cinder::serve_test */
