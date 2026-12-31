#include "server/serve/serve_http_helpers.h"
#include "server/serve/serve_suites.h"
#include "server/serve/serve_test_harness.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <unistd.h>

namespace cinder::serve_test
{

namespace fs = std::filesystem;

void test_serve_cors_origin_and_scope_isolation(const fs::path &q35_dir)
{
	ServerOptions bad_opts = constrained_server_opts(q35_dir, "cors-bad");
	bad_opts.cors_origin = "not-a-valid-origin";
	CinderServer bad_srv;
	std::string berr;
	CHECK(bad_srv.start(bad_opts, &berr) == -EINVAL, "invalid --cors-origin rejected");

	ServerOptions list_opts = constrained_server_opts(q35_dir, "cors-list");
	list_opts.cors_origin = "https://ui.example.com, https://alt.example:8443";
	CinderServer srv;
	std::string err;
	CHECK(srv.start(list_opts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = srv.bound_port();

	const std::string opt_ok =
		http_request(port, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: "
	                           "localhost\r\nOrigin: https://ui.example.com\r\n\r\n");
	CHECK(opt_ok.rfind("HTTP/1.1 204 ", 0u) == 0u &&
	              opt_ok.find("Access-Control-Allow-Origin: https://ui.example.com\r\n") !=
	                      std::string::npos &&
	              opt_ok.find("Vary: Origin\r\n") != std::string::npos &&
	              opt_ok.find("X-Scope-Steer") == std::string::npos,
	      "explicit allowlist reflects allowed origin without X-Scope-* headers: " + opt_ok);

	const std::string opt_deny =
		http_request(port, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: "
	                           "localhost\r\nOrigin: https://other.example.com\r\n\r\n");
	CHECK(opt_deny.rfind("HTTP/1.1 403 ", 0u) == 0u &&
	              opt_deny.find("Access-Control-Allow-Origin") == std::string::npos,
	      "explicit allowlist rejects unlisted origin: " + opt_deny);

	const std::string scope_deny =
		http_request(port, "GET /scope/api/status HTTP/1.1\r\nHost: localhost\r\nOrigin: "
	                           "https://ui.example.com\r\n\r\n");
	CHECK(scope_deny.rfind("HTTP/1.1 403 ", 0u) == 0u &&
	              scope_deny.find("Access-Control-Allow-Origin") == std::string::npos,
	      "/scope/api/* never inherits --cors-origin allowlist: " + scope_deny);

	const std::string scope_opt_deny =
		http_request(port, "OPTIONS /scope/api/status HTTP/1.1\r\nHost: "
	                           "localhost\r\nOrigin: https://ui.example.com\r\n\r\n");
	CHECK(scope_opt_deny.rfind("HTTP/1.1 403 ", 0u) == 0u &&
	              scope_opt_deny.find("Access-Control-Allow-Origin") == std::string::npos,
	      "OPTIONS /scope/api/* never inherits --cors-origin allowlist: " + scope_opt_deny);

	srv.stop();

	ServerOptions wild_opts = constrained_server_opts(q35_dir, "cors-wild");
	wild_opts.cors_origin = "*";
	CinderServer wsrv;
	CHECK(wsrv.start(wild_opts, &err) == 0 && wsrv.wait_ready(15000u, &err) == 0, err);
	const uint16_t wport = wsrv.bound_port();

	const std::string wmodels =
		http_request(wport, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: "
	                            "https://anywhere.example\r\n\r\n");
	CHECK(wmodels.rfind("HTTP/1.1 200 ", 0u) == 0u &&
	              wmodels.find("Access-Control-Allow-Origin: *\r\n") != std::string::npos,
	      "explicit --cors-origin '*' enables wildcard on /v1/*: " + wmodels);

	const std::string wscope =
		http_request(wport, "GET /scope/api/status HTTP/1.1\r\nHost: localhost\r\nOrigin: "
	                            "https://anywhere.example\r\n\r\n");
	CHECK(wscope.rfind("HTTP/1.1 403 ", 0u) == 0u &&
	              wscope.find("Access-Control-Allow-Origin") == std::string::npos,
	      "/scope/api/* stays blocked even with --cors-origin '*': " + wscope);

	const std::string steer_body = R"({"messages":[{"role":"user","content":"hi"}]})";
	const std::string wsteer = http_request(
		wport,
		"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: "
		"https://anywhere.example\r\n"
		"X-Scope-Steer: foo@1/0\r\nContent-Type: application/json\r\nContent-Length: " +
			std::to_string(steer_body.size()) + "\r\n\r\n" + steer_body);
	CHECK(wsteer.rfind("HTTP/1.1 403 ", 0u) == 0u,
	      "X-Scope-Steer blocked for non-loopback Origin even with --cors-origin '*': " +
	              wsteer);

	wsrv.stop();
	std::printf("[PASS] serve_cors_origin_and_scope_isolation\n");
}

void test_serve_api_key_auth(const fs::path &q35_dir)
{
	ServerOptions bad_key_opts = constrained_server_opts(q35_dir, "auth-bad");
	bad_key_opts.api_key = "bad key\r\n";
	CinderServer bad_srv;
	std::string berr;
	CHECK(bad_srv.start(bad_key_opts, &berr) == -EINVAL, "invalid --api-key rejected");

	ServerOptions auth_opts = constrained_server_opts(q35_dir, "auth-ok");
	auth_opts.api_key = "cinder-secret-key-01";
	CinderServer srv;
	std::string err;
	CHECK(srv.start(auth_opts, &err) == 0 && srv.wait_ready(15000u, &err) == 0, err);
	const uint16_t port = srv.bound_port();

	/* Health, CORS preflight, and loopback-only Scope routes remain accessible without API key. */
	const std::string health =
		http_request(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(health.rfind("HTTP/1.1 200 ", 0u) == 0u,
	      "/health stays public with --api-key: " + health);
	const std::string v1_health =
		http_request(port, "GET /v1/health HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(v1_health.rfind("HTTP/1.1 200 ", 0u) == 0u,
	      "/v1/health stays public with --api-key: " + v1_health);
	const std::string opt_pre =
		http_request(port, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: "
	                           "localhost\r\nOrigin: http://localhost:3000\r\n\r\n");
	CHECK(opt_pre.rfind("HTTP/1.1 204 ", 0u) == 0u,
	      "OPTIONS preflight stays public: " + opt_pre);
	const std::string scope_ok =
		http_request(port, "GET /scope/api/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(scope_ok.rfind("HTTP/1.1 200 ", 0u) == 0u,
	      "loopback /scope/* stays accessible: " + scope_ok);

	/* Missing or wrong credentials -> 401 + WWW-Authenticate: Bearer. */
	const std::string no_auth =
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(no_auth.rfind("HTTP/1.1 401 ", 0u) == 0u &&
	              no_auth.find("WWW-Authenticate: Bearer\r\n") != std::string::npos &&
	              no_auth.find("\"authentication_error\"") != std::string::npos,
	      "missing key on /v1/models returns 401: " + no_auth);
	const std::string no_auth_metrics =
		http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(no_auth_metrics.rfind("HTTP/1.1 401 ", 0u) == 0u,
	      "/metrics requires key: " + no_auth_metrics);
	const std::string no_auth_status =
		http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(no_auth_status.rfind("HTTP/1.1 401 ", 0u) == 0u,
	      "/v1/status requires key: " + no_auth_status);
	const std::string wrong_bearer =
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: "
	                           "Bearer wrong-key\r\n\r\n");
	CHECK(wrong_bearer.rfind("HTTP/1.1 401 ", 0u) == 0u,
	      "wrong Bearer key returns 401: " + wrong_bearer);
	const std::string wrong_scheme =
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: "
	                           "Basic cinder-secret-key-01\r\n\r\n");
	CHECK(wrong_scheme.rfind("HTTP/1.1 401 ", 0u) == 0u,
	      "non-Bearer scheme returns 401: " + wrong_scheme);
	const std::string mixed_bad =
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: "
	                           "Bearer cinder-secret-key-01\r\n"
	                           "X-Api-Key: wrong-key\r\n\r\n");
	CHECK(mixed_bad.rfind("HTTP/1.1 401 ", 0u) == 0u,
	      "mismatched Authorization+X-Api-Key returns 401: " + mixed_bad);
	const std::string mixed_bad_rev = http_request(
		port,
		"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong-key\r\n"
		"X-Api-Key: cinder-secret-key-01\r\n\r\n");
	CHECK(mixed_bad_rev.rfind("HTTP/1.1 401 ", 0u) == 0u,
	      "wrong Authorization + valid X-Api-Key returns 401: " + mixed_bad_rev);
	const std::string empty_bearer = http_request(
		port,
		"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer\r\n\r\n");
	CHECK(empty_bearer.rfind("HTTP/1.1 401 ", 0u) == 0u,
	      "empty Bearer returns 401: " + empty_bearer);
	const std::string empty_xkey = http_request(
		port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Api-Key:\r\n\r\n");
	CHECK(empty_xkey.rfind("HTTP/1.1 401 ", 0u) == 0u,
	      "empty X-Api-Key returns 401: " + empty_xkey);

	/* CORS headers on 401: allowed loopback Origin receives ACAO+Vary, disallowed Origin does not. */
	const std::string cors_401_ok =
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: "
	                           "http://localhost:3000\r\n\r\n");
	CHECK(cors_401_ok.rfind("HTTP/1.1 401 ", 0u) == 0u &&
	              cors_401_ok.find("Access-Control-Allow-Origin: http://localhost:3000\r\n") !=
	                      std::string::npos &&
	              cors_401_ok.find("Vary: Origin\r\n") != std::string::npos,
	      "allowed Origin gets CORS headers on 401: " + cors_401_ok);
	const std::string cors_401_deny =
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: "
	                           "https://evil.example\r\n\r\n");
	CHECK(cors_401_deny.rfind("HTTP/1.1 401 ", 0u) == 0u &&
	              cors_401_deny.find("Access-Control-Allow-Origin") == std::string::npos,
	      "disallowed Origin gets no ACAO header on 401: " + cors_401_deny);

	/* Anthropic /v1/messages returns Anthropic authentication_error envelope on 401. */
	const std::string msg_body =
		R"({"model":"auth-ok","max_tokens":1,"messages":[{"role":"user","content":"hi"}]})";
	const std::string no_auth_anth =
		http_request(port, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: "
	                           "application/json\r\nContent-Length: " +
	                                   std::to_string(msg_body.size()) + "\r\n\r\n" + msg_body);
	CHECK(no_auth_anth.rfind("HTTP/1.1 401 ", 0u) == 0u &&
	              no_auth_anth.find("WWW-Authenticate: Bearer\r\n") != std::string::npos &&
	              no_auth_anth.find("\"type\":\"error\"") != std::string::npos &&
	              no_auth_anth.find("\"authentication_error\"") != std::string::npos,
	      "/v1/messages 401 uses Anthropic envelope: " + no_auth_anth);

	/* Duplicate Authorization / X-Api-Key headers rejected with 400. */
	const std::string dup_auth = http_request(
		port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer a\r\n"
		      "Authorization: Bearer cinder-secret-key-01\r\n\r\n");
	CHECK(dup_auth.rfind("HTTP/1.1 400 ", 0u) == 0u,
	      "duplicate Authorization rejected: " + dup_auth);
	const std::string dup_xkey =
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: a\r\n"
	                           "X-Api-Key: cinder-secret-key-01\r\n\r\n");
	CHECK(dup_xkey.rfind("HTTP/1.1 400 ", 0u) == 0u,
	      "duplicate X-Api-Key rejected: " + dup_xkey);

	/* Valid Bearer (case-insensitive scheme) and X-Api-Key succeed. */
	const std::string ok_bearer =
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: "
	                           "bearer cinder-secret-key-01\r\n\r\n");
	CHECK(ok_bearer.rfind("HTTP/1.1 200 ", 0u) == 0u,
	      "valid Bearer key succeeds: " + ok_bearer);
	const std::string ok_xkey =
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: "
	                           "cinder-secret-key-01\r\n\r\n");
	CHECK(ok_xkey.rfind("HTTP/1.1 200 ", 0u) == 0u, "valid X-Api-Key succeeds: " + ok_xkey);
	const std::string ok_both =
		http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: "
	                           "Bearer cinder-secret-key-01\r\n"
	                           "X-Api-Key: cinder-secret-key-01\r\n\r\n");
	CHECK(ok_both.rfind("HTTP/1.1 200 ", 0u) == 0u,
	      "matching Authorization+X-Api-Key succeeds: " + ok_both);
	const std::string ok_anth_xkey =
		http_request(port, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: "
	                           "cinder-secret-key-01\r\n"
	                           "Content-Type: application/json\r\nContent-Length: " +
	                                   std::to_string(msg_body.size()) + "\r\n\r\n" + msg_body);
	CHECK(ok_anth_xkey.rfind("HTTP/1.1 200 ", 0u) == 0u,
	      "POST /v1/messages with valid X-Api-Key succeeds: " + ok_anth_xkey);

	const std::string chat_body =
		R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":1})";
	const std::string ok_chat = http_request(
		port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: "
		      "Bearer cinder-secret-key-01\r\n"
		      "Content-Type: application/json\r\nContent-Length: " +
			      std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body);
	CHECK(ok_chat.rfind("HTTP/1.1 200 ", 0u) == 0u,
	      "authorized POST /v1/chat/completions succeeds: " + ok_chat);

	srv.stop();
	std::printf("[PASS] serve_api_key_auth\n");
}

void test_serve_layer_split_pipeline_telemetry(const fs::path &q35_dir)
{
	ServerOptions sopts = constrained_server_opts(q35_dir, "ls-pipe");
	sopts.engine.mode = ExecMode::LayerSplit;
	sopts.engine.first_gpu = GpuChoice::Cpu;
	sopts.engine.second_gpu = GpuChoice::Cpu;
	sopts.engine.split_layer = 1u;
	sopts.engine.context_len = 128u;
	sopts.engine.max_batch_size = 4u;
	sopts.engine.prefix_cache_slots = 0u;
	sopts.engine.layer_split_pipeline = true;

	CinderServer srv;
	std::string err;
	CHECK(srv.start(sopts, &err) == 0 && srv.wait_ready(15000u, &err) == 0,
	      "layer-split telemetry server start: " + err);
	const uint16_t port = srv.bound_port();

	const std::string body =
		R"({"messages":[{"role":"user","content":"hello world"}],"max_tokens":6,"temperature":0})";
	const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: "
	                        "localhost\r\nContent-Type: application/json\r\nContent-Length: " +
	                        std::to_string(body.size()) + "\r\n\r\n" + body;
	std::string r1, r2;
	std::thread t1([&]() { r1 = http_request(port, req); });
	std::thread t2([&]() { r2 = http_request(port, req); });
	t1.join();
	t2.join();
	CHECK(r1.rfind("HTTP/1.1 200 ", 0u) == 0u && r2.rfind("HTTP/1.1 200 ", 0u) == 0u,
	      "concurrent layer-split chat requests succeed");

	const std::string st =
		http_request(port, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(st.rfind("HTTP/1.1 200 ", 0u) == 0u &&
	              st.find("\"layer_split_pipeline\"") != std::string::npos &&
	              st.find("\"enabled\":true") != std::string::npos &&
	              st.find("\"microbatch_steps\":") != std::string::npos,
	      "/v1/status exposes layer_split_pipeline telemetry: " + st);

	const std::string met =
		http_request(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
	CHECK(met.rfind("HTTP/1.1 200 ", 0u) == 0u &&
	              met.find("cinder_serve_layer_split_pipe_microbatch_steps_"
	                       "total ") != std::string::npos &&
	              met.find("cinder_serve_layer_split_pipe_solo_attempts_"
	                       "total ") != std::string::npos &&
	              met.find("cinder_serve_layer_split_pipe_solo_hits_total ") !=
	                      std::string::npos &&
	              met.find("cinder_serve_layer_split_pipe_solo_misses_total ") !=
	                      std::string::npos &&
	              met.find("cinder_serve_layer_split_pipe_solo_rollbacks_"
	                       "total ") != std::string::npos,
	      "/metrics exposes layer_split_pipe counters");

	srv.stop();
	std::printf("[PASS] serve_layer_split_pipeline_telemetry\n");
}

} /* namespace cinder::serve_test */

int main(int argc, char **argv)
{
	using namespace cinder::serve_test;
	namespace fs = std::filesystem;

	bool cpu_only = false;
	std::string suite = "all";
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--cpu-only") == 0) {
			cpu_only = true;
		} else if (std::strncmp(argv[i], "--suite=", 8) == 0) {
			suite = argv[i] + 8;
		} else if (std::strcmp(argv[i], "--suite") == 0 && i + 1 < argc) {
			suite = argv[++i];
		} else {
			std::fprintf(stderr, "FAIL: unknown argument '%s'\n", argv[i]);
			return 1;
		}
	}
	if (suite != "all" && suite != "core" && suite != "inkling-embed" && suite != "adapters") {
		std::fprintf(
			stderr,
			"FAIL: unknown --suite '%s' (expected all|core|inkling-embed|adapters)\n",
			suite.c_str());
		return 1;
	}
	const bool run_core = (suite == "all" || suite == "core");
	const bool run_inkling_embed = (suite == "all" || suite == "inkling-embed");
	const bool run_adapters = (suite == "all" || suite == "adapters");

	if (run_core) {
		test_json();
		test_reasoning_and_stop_filters();
	}

	fs::path tmp_dir =
		fs::temp_directory_path() / ("cinder_serve_test_" + std::to_string(getpid()));
	fs::remove_all(tmp_dir);
	/* Removes the scratch tree (models and scope state) on every return path. */
	struct TmpDirGuard {
		const fs::path &dir;
		~TmpDirGuard()
		{
			std::error_code ec;
			fs::remove_all(dir, ec);
		}
	} tmp_guard{tmp_dir};

	/* Keep every CinderServer/ScopeServer off the user's live scope store. */
	const fs::path scope_dir = tmp_dir / "scope";
	fs::create_directories(scope_dir);
	::setenv("CINDER_SCOPE_DIR", scope_dir.c_str(), 1);
	fs::path q35_dir = tmp_dir / "q35";
	create_tiny_qwen35_dir(q35_dir);
	fs::path q3_json_dir = tmp_dir / "q3_json";
	fs::path q35_json_dir = tmp_dir / "q35_json";
	if (run_core || run_adapters) {
		create_tiny_qwen3_dir(q3_json_dir, false, /*json_vocab=*/true);
		create_tiny_qwen35_dir(q35_json_dir, /*json_vocab=*/true);
	}

	if (run_core) {
		test_default_model_alias(tmp_dir);
		test_stop_filter_with_eos(tmp_dir);
		test_hybrid_prefix_cache_parity(q35_dir, cpu_only);
		test_prefix_cache_extended(tmp_dir, q35_dir, cpu_only);
		test_loopback_http_server(q35_dir);
		test_utf8_streaming_no_stop(tmp_dir);
		test_loopback_concurrent_batch_sse(q35_dir, cpu_only);
		test_batched_backpressure_and_queued_cancel(q35_dir);
		test_batched_stop_under_active_load(q35_dir);
		test_serve_kv_pool_quant_and_enospc(q35_dir, /*cpu_only=*/true);
		test_cpx_recurrent_namespace_isolation_and_validation(tmp_dir, q3_json_dir,
		                                                      q35_dir);
		test_serve_single_slot_kv_pool_cap_and_cleanup(q35_dir, /*cpu_only=*/true);
		test_serve_structured_outputs(q3_json_dir);
		test_serve_tool_calls(q3_json_dir, q35_json_dir);
		test_constrained_requests_use_speculation(tmp_dir);
		test_sampling_penalties_unit();
		test_sampling_validation_unit();
		test_sampling_logprob_unit();
		test_sampling_engine_parity(q35_dir, cpu_only);
		test_sampling_logprobs_with_stop_sequences(q35_json_dir);
		test_sampling_exact_in_every_mode(tmp_dir, q35_dir);
		test_sampling_engine_admission(q35_dir);
		test_sampling_survives_preemption(q35_dir);
		test_serve_sampling_http(q35_dir);
	}
	if (run_inkling_embed) {
		test_serve_inkling2_tool_calls(tmp_dir);
		test_embed_sequence_engine(q35_dir, tmp_dir, cpu_only);
		test_embed_sequence_inkling2(tmp_dir, cpu_only);
		test_serve_embeddings(q35_dir, cpu_only);
		test_embedding_telemetry_single_slot(tmp_dir);
	}
	if (run_adapters) {
		test_anthropic_request_translation();
		test_anthropic_message_builder();
		test_serve_anthropic_scripted(tmp_dir);
		test_serve_anthropic_scripted_tools(tmp_dir);
		test_serve_anthropic_grammar(q3_json_dir, q35_json_dir);
		test_responses_request_translation();
		test_responses_builder();
		test_serve_responses_scripted(tmp_dir);
		test_serve_responses_scripted_tools(tmp_dir);
		test_serve_responses_grammar(q3_json_dir, q35_json_dir);
		test_serve_adapters_utf8(tmp_dir);
		test_serve_adapters_limits(q35_dir);
		test_serve_adapters_http_framing(q35_dir);
		test_serve_adapters_backpressure_and_disconnect(q3_json_dir);
		test_anthropic_2a_translation();
		test_responses_2a_translation();
		test_serve_thinking_budget_and_samplers(tmp_dir);
		test_serve_cache_control_and_count_tokens(tmp_dir);
		test_serve_keepalive_and_progress(q3_json_dir);
		test_serve_tokenize_and_models(tmp_dir);
		test_serve_cors_origin_and_scope_isolation(q35_dir);
		test_serve_api_key_auth(q35_dir);
	}
	if (run_core)
		test_serve_layer_split_pipeline_telemetry(q35_dir);
	if (run_adapters)
		test_serve_chat_template_and_tool_parser(tmp_dir, q3_json_dir);
	if (run_core && !cpu_only) {
		test_serve_kv_pool_quant_and_enospc(q35_dir, /*cpu_only=*/false);
		test_serve_single_slot_kv_pool_cap_and_cleanup(q35_dir, /*cpu_only=*/false);
	}
	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_serve (%s): %d FAILURES\n", suite.c_str(),
		             g_fails);
		return 1;
	}
	std::printf("test_engine_serve (%s): ALL TESTS PASSED\n", suite.c_str());
	return 0;
}
