/*
 * Cinder CLI unit tests: tests/test_cinder_bench.cpp
 *
 * Offline tests for `cinder bench`: arg parsing, matrix grouping, synthetic
 * prompt generation (cold nonce vs warm prefix), [cinder-infer] stderr parser,
 * ScalarStats math, mock-driver suite execution (warmups, concurrency, errors,
 * cancellation), and Markdown/JSON/CSV + --baseline round-trip formatting.
 */

#include "cli/cinder_bench.h"
#include "json.h"

#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <arpa/inet.h>
#include <atomic>
#include <cstring>
#include <functional>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder::cli;

namespace {

bool approx(double a, double b, double eps = 1e-3)
{
	return std::fabs(a - b) <= eps;
}

void test_parse_bench_args_defaults_and_sweeps()
{
	BenchOptions opts;
	std::string err;
	const int rc = parse_bench_args(
		{"mlx-community/Qwen3-8B-4bit",
		 "-p", "512,2048,512",
		 "-n", "64,128",
		 "-c", "1,4,1",
		 "--mode", "single-metal,single-hip,single-metal",
		 "--kv-type", "f16,q8_0",
		 "--warmup", "2",
		 "-r", "5",
		 "--seed", "99",
		 "--warm-prefix",
		 "--no-keep-awake",
		 "--format=json",
		 "-o", "/tmp/out.json",
		 "--baseline", "/tmp/base.json",
		 "--", "--fast-prefill", "--split-layer", "20"},
		opts, err);
	assert(rc == 0);
	assert(opts.model == "mlx-community/Qwen3-8B-4bit");
	assert(opts.prompt_tokens == (std::vector<uint32_t>{512u, 2048u}));
	assert(opts.gen_tokens == (std::vector<uint32_t>{64u, 128u}));
	assert(opts.concurrencies == (std::vector<uint32_t>{1u, 4u}));
	assert(opts.modes == (std::vector<std::string>{"single-metal", "single-hip"}));
	assert(opts.kv_types == (std::vector<std::string>{"f16", "q8_0"}));
	assert(opts.warmup == 2u);
	assert(opts.repeats == 5u);
	assert(opts.seed == 99u);
	assert(opts.warm_prefix);
	assert(!opts.keep_awake);
	assert(opts.format == BenchOutputFormat::Json);
	assert(opts.output_path == "/tmp/out.json");
	assert(opts.baseline_path == "/tmp/base.json");
	assert(opts.extra_args == (std::vector<std::string>{"--fast-prefill", "--split-layer", "20"}));
}

void test_parse_bench_args_validation_errors()
{
	auto expect_fail = [](const std::vector<std::string> &args) {
		BenchOptions opts;
		std::string err;
		const int rc = parse_bench_args(args, opts, err);
		assert(rc == -EINVAL);
		assert(!err.empty());
	};

	expect_fail({});
	expect_fail({"--driver", "infer", "--url", "http://127.0.0.1:18080"});
	expect_fail({"m.gguf", "--driver", "infer", "-c", "2"});
	expect_fail({"--url", "http://127.0.0.1:18080", "--mode", "single-metal"});
	expect_fail({"--url", "http://127.0.0.1:18080", "--kv-type", "q8_0"});
	expect_fail({"--url", "https://example.com"});
	expect_fail({"m.gguf", "-p", "0"});
	expect_fail({"m.gguf", "-n", "0"});
	expect_fail({"m.gguf", "-c", "0"});
	expect_fail({"m.gguf", "-r", "0"});
	expect_fail({"m.gguf", "--mode", "quantum-gpu"});
	expect_fail({"m.gguf", "--kv-type", "int2"});
	expect_fail({"m.gguf", "--format", "yaml"});
	expect_fail({"m.gguf", "--unknown-flag"});

	/* --url without model is valid and normalizes mode/kv_type. */
	BenchOptions url_opts;
	std::string err;
	assert(parse_bench_args({"--url", "http://127.0.0.1:18080"}, url_opts, err) == 0);
	assert(url_opts.modes == (std::vector<std::string>{"remote"}));
	assert(url_opts.kv_types == (std::vector<std::string>{"-"}));
}

void test_matrix_expansion_and_context_len()
{
	BenchOptions opts;
	opts.modes         = {"single-metal", "single-hip"};
	opts.kv_types      = {"f16", "q8_0"};
	opts.prompt_tokens = {512u, 4096u};
	opts.gen_tokens    = {128u};
	opts.concurrencies = {1u, 4u};

	assert(resolve_bench_context_len(opts) == 4096u + 128u + 256u);
	opts.context_len = 8192u;
	assert(resolve_bench_context_len(opts) == 8192u);

	const auto cells = expand_bench_cells(opts);
	assert(cells.size() == 16u);
	/* First 4 cells must all be (single-metal, f16). */
	for (size_t i = 0u; i < 4u; ++i) {
		assert(cells[i].mode == "single-metal");
		assert(cells[i].kv_type == "f16");
	}
	/* Next 4 cells must all be (single-metal, q8_0). */
	for (size_t i = 4u; i < 8u; ++i) {
		assert(cells[i].mode == "single-metal");
		assert(cells[i].kv_type == "q8_0");
	}
	/* Last 4 cells must all be (single-hip, q8_0). */
	for (size_t i = 12u; i < 16u; ++i) {
		assert(cells[i].mode == "single-hip");
		assert(cells[i].kv_type == "q8_0");
	}
}

void test_prompt_generation_cold_vs_warm()
{
	const std::string c0 = build_synthetic_prompt_estimated(512u, 4.0, 42u, false, 1u, 0u);
	const std::string c1 = build_synthetic_prompt_estimated(512u, 4.0, 42u, false, 2u, 0u);
	const std::string c2 = build_synthetic_prompt_estimated(512u, 4.0, 42u, false, 2u, 1u);
	assert(c0 != c1);
	assert(c1 != c2);
	/* Varying nonce_seq leads at byte 0 so token 0 differs across calls. */
	assert(c0.rfind("1-0-42 [bench] ", 0u) == 0u);
	assert(c1.rfind("2-0-42 [bench] ", 0u) == 0u);
	assert(c2.rfind("2-1-42 [bench] ", 0u) == 0u);
	assert(c0[0] != c1[0]);

	const std::string w0 = build_synthetic_prompt_estimated(512u, 4.0, 42u, true, 1u, 0u);
	const std::string w1 = build_synthetic_prompt_estimated(512u, 4.0, 42u, true, 5u, 3u);
	assert(w0 == w1);
	assert(w0.rfind("[bench warm 42] ", 0u) == 0u);

	const std::string longer = build_synthetic_prompt_estimated(2048u, 4.0, 42u, false, 1u, 0u);
	assert(longer.size() > c0.size() * 3u);
}

void test_parse_cinder_infer_stats_line()
{
	const std::string stderr_sample =
		"[engine] loading weights...\n"
		"[cinder-infer] mode=layer-split arch=qwen35moe prompt_tokens=512 generated_tokens=128 "
		"prefill_tok_s=1420.50 decode_tok_s=88.25 handoff_us=42.3 "
		"state_transfer_ms=1.75 spec_accept_rate=0.625 spec_zero_replay=true "
		"expert_split_active=12 expert_split_skip=4 zero_copy=true\n";

	ParsedInferStats st;
	assert(parse_cinder_infer_stats_line(stderr_sample, st) == 0);
	assert(st.mode == "layer-split");
	assert(st.arch == "qwen35moe");
	assert(st.prompt_tokens == 512u);
	assert(st.generated_tokens == 128u);
	assert(approx(st.prefill_tok_s, 1420.5));
	assert(approx(st.decode_tok_s, 88.25));
	assert(approx(st.handoff_us, 42.3));
	assert(approx(st.state_transfer_ms, 1.75));
	assert(approx(st.spec_accept_rate, 0.625));
	assert(st.zero_copy);

	ParsedInferStats bad;
	assert(parse_cinder_infer_stats_line("no stats here\n", bad) == -ENOENT);
	assert(parse_cinder_infer_stats_line("[cinder-infer] prompt_tokens=10\n", bad) == -EIO);
}

void test_scalar_stats_math()
{
	const ScalarStats one = compute_scalar_stats({42.5});
	assert(approx(one.mean, 42.5));
	assert(approx(one.stddev, 0.0));
	assert(approx(one.p50, 42.5));
	assert(approx(one.p95, 42.5));
	assert(approx(one.min, 42.5));
	assert(approx(one.max, 42.5));

	/* Sorted: 10, 20, 30, 40, 50 -> mean=30, sample stddev=sqrt(250)=15.8114, p50=30, p95=48 */
	const ScalarStats five = compute_scalar_stats({50.0, 10.0, 40.0, 20.0, 30.0});
	assert(approx(five.mean, 30.0));
	assert(approx(five.stddev, std::sqrt(250.0), 1e-4));
	assert(approx(five.min, 10.0));
	assert(approx(five.max, 50.0));
	assert(approx(five.p50, 30.0));
	assert(approx(five.p95, 48.0));
}

class MockBenchDriver : public BenchDriver {
public:
	int prepare_calls = 0;
	int finish_calls  = 0;
	int iter_calls    = 0;
	bool fail_second_mode = false;
	std::vector<std::vector<std::string>> seen_prompts;

	int prepare_cell(const std::string &mode,
			 const std::string & /*kv_type*/,
			 uint32_t /*max_concurrency*/,
			 uint32_t /*context_len*/,
			 BenchCellContext &ctx,
			 std::string *err) override
	{
		++prepare_calls;
		if (fail_second_mode && mode == "single-hip") {
			if (err)
				*err = "simulated OOM";
			return -ENOMEM;
		}
		ctx.resolved_mode   = (mode == "auto") ? "single-metal" : mode;
		ctx.active_model_id = "mock-model";
		ctx.has_zero_copy   = true;
		ctx.zero_copy       = true;
		return 0;
	}

	int run_iteration(const BenchRequest &req,
			  BenchIterationResult &out,
			  std::string * /*err*/) override
	{
		++iter_calls;
		seen_prompts.push_back(req.prompts);
		out.requests.clear();
		for (uint32_t w = 0u; w < req.concurrency; ++w) {
			BenchSingleSample s;
			s.prompt_tokens = req.target_prompt_tokens;
			s.gen_tokens    = req.target_gen_tokens;
			/* Warmup iteration 0 returns huge outlier so we prove warmup is excluded. */
			const double mult = (req.iteration_index == 0u) ? 100.0 : 1.0;
			s.ttft_ms       = 100.0 * mult;
			s.prefill_tok_s = 2000.0 / mult;
			s.decode_tok_s  = 100.0 / mult;
			out.requests.push_back(s);
		}
		out.wall_ms          = 1000.0;
		out.agg_decode_tok_s = 100.0 * static_cast<double>(req.concurrency);
		return 0;
	}

	void finish_cell() override { ++finish_calls; }
};

void test_mock_driver_suite_stats_errors_and_cancel()
{
	BenchOptions opts;
	opts.model         = "mock";
	opts.modes         = {"auto", "single-hip"};
	opts.kv_types      = {"f16"};
	opts.prompt_tokens = {256u};
	opts.gen_tokens    = {64u};
	opts.concurrencies = {1u, 2u};
	opts.warmup        = 1u;
	opts.repeats       = 2u;

	MockBenchDriver driver;
	driver.fail_second_mode = true;
	BenchReport report;
	volatile sig_atomic_t cancel = 0;

	const int rc = run_benchmark_suite(opts, driver, nullptr, &cancel, nullptr, report);
	assert(rc == 1); /* second mode errored */
	assert(driver.prepare_calls == 2);
	assert(driver.finish_calls == 2);
	/* Mode 0 ran 2 cells * (1 warmup + 2 repeats) = 6 iterations. */
	assert(driver.iter_calls == 6);
	assert(report.results.size() == 4u);

	/* Cell 0: auto (resolved single-metal), c=1 */
	assert(report.results[0].status == "ok");
	assert(report.results[0].mode == "auto");
	assert(report.results[0].resolved_mode == "single-metal");
	assert(approx(report.results[0].ttft_ms.mean, 100.0));
	assert(approx(report.results[0].decode_tok_s.mean, 100.0));
	assert(approx(report.results[0].agg_decode_tok_s.mean, 100.0));

	/* Cell 1: c=2 must have received 2 distinct cold prompts per iteration. */
	assert(report.results[1].status == "ok");
	assert(approx(report.results[1].agg_decode_tok_s.mean, 200.0));
	assert(driver.seen_prompts[4].size() == 2u);
	assert(driver.seen_prompts[4][0] != driver.seen_prompts[4][1]);

	/* Cells 2 & 3: single-hip failed during prepare_cell. */
	assert(report.results[2].status == "error");
	assert(report.results[2].error == "simulated OOM");
	assert(report.results[3].status == "error");

	/* Cancellation returns 130 immediately. */
	cancel = 1;
	MockBenchDriver cancel_driver;
	BenchReport cancel_report;
	assert(run_benchmark_suite(opts, cancel_driver, nullptr, &cancel, nullptr, cancel_report) == 130);
	assert(cancel_driver.prepare_calls == 0);
}

void test_formatters_and_baseline_round_trip()
{
	BenchReport base;
	base.cinder_version = "0.1.0";
	base.timestamp_utc  = "2026-12-12T12:00:00Z";
	base.model.id       = "test-model";
	base.host.cpu       = "Apple M4 Max";
	base.host.ram_bytes = 128ull * 1024ull * 1024ull * 1024ull;

	BenchCellResult r0;
	r0.mode                      = "single-metal";
	r0.resolved_mode             = "single-metal";
	r0.kv_type                   = "f16";
	r0.target_prompt_tokens      = 512u;
	r0.target_gen_tokens         = 128u;
	r0.concurrency               = 1u;
	r0.actual_prompt_tokens_mean = 512.0;
	r0.actual_gen_tokens_mean    = 128.0;
	r0.ttft_ms                   = {100.0, 2.0, 100.0, 102.0, 98.0, 102.0};
	r0.prefill_tok_s             = {2000.0, 20.0, 2000.0, 2020.0, 1980.0, 2020.0};
	r0.decode_tok_s              = {100.0, 1.0, 100.0, 101.0, 99.0, 101.0};
	r0.agg_decode_tok_s          = r0.decode_tok_s;
	base.results.push_back(r0);

	const std::string json_str = format_bench_json(base);
	std::vector<BaselineEntry> parsed_base;
	std::string err;
	assert(load_bench_baseline_json(json_str, parsed_base, &err) == 0);
	assert(parsed_base.size() == 1u);

	/* New run: 25% faster decode, 20% lower TTFT, plus early-EOS second row (unmatched). */
	BenchReport cur = base;
	cur.results[0].ttft_ms.mean       = 80.0;
	cur.results[0].prefill_tok_s.mean = 2500.0;
	cur.results[0].decode_tok_s.mean  = 125.0;

	BenchCellResult r1 = r0;
	r1.target_prompt_tokens   = 2048u;
	r1.actual_gen_tokens_mean = 42.0; /* early EOS: >5% drift from 128 */
	cur.results.push_back(r1);

	apply_bench_baseline(cur, parsed_base);
	assert(cur.results[0].baseline.matched);
	assert(approx(cur.results[0].baseline.prefill_pct, 25.0));
	assert(approx(cur.results[0].baseline.decode_pct, 25.0));
	assert(approx(cur.results[0].baseline.ttft_pct, -20.0));
	assert(!cur.results[1].baseline.matched);

	const std::string md = format_bench_markdown(cur);
	assert(md.find("| Mode") != std::string::npos);
	assert(md.find("+25.0%") != std::string::npos);
	assert(md.find("128 (42)") != std::string::npos);

	const std::string csv = format_bench_csv(cur);
	assert(csv.find("mode,resolved_mode,kv_type") == 0u);
	assert(csv.find("single-metal,single-metal,f16,512,128,1,false") != std::string::npos);
}

struct MultiConnMockServer {
	int      listen_fd = -1;
	uint16_t port      = 0u;
	std::atomic<bool> stop{false};
	std::thread       accept_thread;
	std::function<void(int, const std::string &)> handler;

	MultiConnMockServer(std::function<void(int, const std::string &)> h) : handler(std::move(h))
	{
		listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(listen_fd >= 0);
		int one = 1;
		(void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		struct sockaddr_in addr{};
		addr.sin_family      = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		addr.sin_port        = htons(0);
		assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
		socklen_t len = sizeof(addr);
		assert(::getsockname(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), &len) == 0);
		port = ntohs(addr.sin_port);
		assert(::listen(listen_fd, 16) == 0);

		accept_thread = std::thread([this]() {
			std::vector<std::thread> conns;
			while (!stop.load()) {
				const int cfd = ::accept(listen_fd, nullptr, nullptr);
				if (cfd < 0)
					break;
				conns.emplace_back([this, cfd]() {
					std::string req;
					char buf[4096];
					size_t header_end  = std::string::npos;
					size_t content_len = 0u;
					while (true) {
						const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
						if (n <= 0)
							break;
						req.append(buf, static_cast<size_t>(n));
						if (header_end == std::string::npos) {
							header_end = req.find("\r\n\r\n");
							if (header_end != std::string::npos) {
								const std::string hdrs = req.substr(0u, header_end);
								const size_t cl = hdrs.find("Content-Length:");
								if (cl != std::string::npos)
									content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl + 15, nullptr, 10));
							}
						}
						if (header_end != std::string::npos && req.size() >= header_end + 4u + content_len)
							break;
					}
					handler(cfd, req);
					::close(cfd);
				});
			}
			for (auto &t : conns)
				t.join();
		});
	}

	~MultiConnMockServer()
	{
		stop.store(true);
		if (listen_fd >= 0) {
			::shutdown(listen_fd, SHUT_RDWR);
			::close(listen_fd);
		}
		if (accept_thread.joinable())
			accept_thread.join();
	}

	std::string base_url() const
	{
		return "http://127.0.0.1:" + std::to_string(port);
	}
};

void send_http(int fd, int status, const char *ctype, const std::string &body)
{
	const std::string hdr =
		"HTTP/1.1 " + std::to_string(status) + " OK\r\nContent-Type: " + ctype +
		"\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
	size_t off = 0u;
	while (off < hdr.size()) {
		const ssize_t n = ::send(fd, hdr.data() + off, hdr.size() - off, 0);
		if (n <= 0)
			break;
		off += static_cast<size_t>(n);
	}
}

void test_serve_bench_driver_completions_and_concurrency()
{
	std::atomic<int> auth_hits{0};
	MultiConnMockServer srv([&](int cfd, const std::string &req) {
		if (req.find("Authorization: Bearer tok-xyz\r\n") != std::string::npos)
			auth_hits.fetch_add(1);
		if (req.rfind("GET /v1/models ", 0u) == 0u) {
			send_http(cfd, 200, "application/json", R"({"object":"list","data":[{"id":"demo-7b"}]})");
		} else if (req.rfind("GET /v1/status ", 0u) == 0u) {
			send_http(cfd, 200, "application/json",
				  R"({"object":"list","data":[{"id":"demo-7b","cinder":{"mode":"single-metal","zero_copy":true}}]})");
		} else if (req.rfind("POST /v1/completions ", 0u) == 0u) {
			const std::string sse =
				"data: {\"choices\":[{\"text\":\"A\"}]}\n\n"
				"data: {\"choices\":[{\"text\":\"B\"}]}\n\n"
				"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":16}}\n\n"
				"data: [DONE]\n\n";
			const std::string hdr =
				"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: " +
				std::to_string(sse.size()) + "\r\nConnection: close\r\n\r\n";
			size_t off = 0u;
			while (off < hdr.size()) {
				const ssize_t n = ::send(cfd, hdr.data() + off, hdr.size() - off, 0);
				if (n <= 0)
					return;
				off += static_cast<size_t>(n);
			}
			const size_t split = sse.find("{\"choices\":[{\"text\":\"B\"}]}");
			(void)::send(cfd, sse.data(), split, 0);
			::usleep(10000);
			(void)::send(cfd, sse.data() + split, sse.size() - split, 0);
		} else {
			send_http(cfd, 404, "application/json", R"({"error":"unknown"})");
		}
	});

	BenchOptions opts;
	std::string err;
	assert(parse_bench_args({"--url", srv.base_url(), "--api-key", "tok-xyz",
				 "-p", "64", "-n", "16", "-c", "3", "--warmup", "1", "-r", "1"},
				opts, err) == 0);

	InstallPaths paths;
	volatile sig_atomic_t cancel = 0;
	auto driver = create_serve_bench_driver(paths, opts, "", &cancel);
	BenchReport report;
	const int rc = run_benchmark_suite(opts, *driver, nullptr, &cancel, nullptr, report);
	assert(rc == 0);
	assert(report.model.id == "demo-7b");
	assert(report.results.size() == 1u);
	assert(report.results[0].mode == "single-metal");
	assert(report.results[0].resolved_mode == "single-metal");
	assert(report.results[0].zero_copy);
	assert(approx(report.results[0].actual_prompt_tokens_mean, 64.0));
	assert(approx(report.results[0].actual_gen_tokens_mean, 16.0));
	assert(report.results[0].ttft_ms.mean > 0.0);
	assert(report.results[0].decode_tok_s.mean > 0.0);
	assert(report.results[0].agg_decode_tok_s.mean > 0.0);
	assert(auth_hits.load() >= 6);
}

void test_serve_bench_driver_chat_fallback_on_404()
{
	std::atomic<int> comp_hits{0};
	std::atomic<int> chat_hits{0};
	MultiConnMockServer srv([&](int cfd, const std::string &req) {
		if (req.rfind("GET /v1/models ", 0u) == 0u) {
			send_http(cfd, 200, "application/json", R"({"object":"list","data":[{"id":"chat-only"}]})");
		} else if (req.rfind("POST /v1/completions ", 0u) == 0u) {
			comp_hits.fetch_add(1);
			send_http(cfd, 404, "application/json", R"({"error":"completions unsupported"})");
		} else if (req.rfind("POST /v1/chat/completions ", 0u) == 0u) {
			chat_hits.fetch_add(1);
			const std::string sse =
				"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n"
				"data: {\"choices\":[{\"delta\":{\"content\":\" there\"}}]}\n\n"
				"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":32,\"completion_tokens\":8}}\n\n"
				"data: [DONE]\n\n";
			send_http(cfd, 200, "text/event-stream", sse);
		} else {
			send_http(cfd, 404, "application/json", R"({"error":"not found"})");
		}
	});

	BenchOptions opts;
	std::string err;
	assert(parse_bench_args({"--url", srv.base_url(), "-p", "32", "-n", "8", "--warmup", "0", "-r", "2"},
				opts, err) == 0);

	InstallPaths paths;
	volatile sig_atomic_t cancel = 0;
	auto driver = create_serve_bench_driver(paths, opts, "", &cancel);
	BenchReport report;
	assert(run_benchmark_suite(opts, *driver, nullptr, &cancel, nullptr, report) == 0);
	assert(comp_hits.load() == 1); /* cached fallback after first 404 */
	assert(chat_hits.load() == 2);
	assert(report.results[0].mode == "remote");
	assert(approx(report.results[0].actual_gen_tokens_mean, 8.0));
}

void test_infer_bench_driver_fake_binary()
{
	char tmpl[] = "/tmp/cinder_fake_infer_XXXXXX";
	const int fd = ::mkstemp(tmpl);
	assert(fd >= 0);
	const std::string script =
		"#!/bin/sh\n"
		"echo \"[cinder-infer] mode=layer-split arch=qwen3 prompt_tokens=128 generated_tokens=32 "
		"prefill_tok_s=1280.00 decode_tok_s=64.50 handoff_us=35.2 state_transfer_ms=1.10 "
		"spec_accept_rate=0.500 spec_zero_replay=false expert_split_active=0 expert_split_skip=0 "
		"zero_copy=true\" >&2\n"
		"exit 0\n";
	assert(::write(fd, script.data(), script.size()) == static_cast<ssize_t>(script.size()));
	::close(fd);
	assert(::chmod(tmpl, 0755) == 0);

	BenchOptions opts;
	std::string err;
	assert(parse_bench_args({"fake.gguf", "--driver", "infer", "--mode", "layer-split",
				 "-p", "128", "-n", "32", "--warmup", "0", "-r", "2"},
				opts, err) == 0);

	InstallPaths paths;
	volatile sig_atomic_t cancel = 0;
	auto driver = create_infer_bench_driver(paths, opts, "fake.gguf", &cancel, tmpl);
	BenchReport report;
	const int rc = run_benchmark_suite(opts, *driver, nullptr, &cancel, nullptr, report);
	::unlink(tmpl);

	assert(rc == 0);
	assert(report.results.size() == 1u);
	assert(report.results[0].has_infer_metrics);
	assert(report.results[0].zero_copy);
	assert(approx(report.results[0].prefill_tok_s.mean, 1280.0));
	assert(approx(report.results[0].decode_tok_s.mean, 64.5));
	assert(approx(report.results[0].handoff_us.mean, 35.2));
	assert(approx(report.results[0].state_transfer_ms.mean, 1.1));
	assert(approx(report.results[0].spec_accept_rate.mean, 0.5));
	const std::string md = format_bench_markdown(report);
	assert(md.find("Handoff (us)") != std::string::npos);
	assert(md.find("Spec Acc") != std::string::npos);
}

void test_iteration_failure_recovery_error_diagnostics_and_csv_escaping()
{
	class FlakyDriver : public BenchDriver {
	public:
		int prepare_calls = 0;
		int finish_calls  = 0;
		int fail_once     = 1;

		int prepare_cell(const std::string &mode, const std::string &, uint32_t, uint32_t,
				 BenchCellContext &ctx, std::string *) override
		{
			++prepare_calls;
			ctx.resolved_mode   = mode;
			ctx.active_model_id = "flaky";
			return 0;
		}

		int run_iteration(const BenchRequest &req, BenchIterationResult &out, std::string *err) override
		{
			if (req.target_prompt_tokens == 128u && fail_once > 0) {
				--fail_once;
				if (err)
					*err = "crash, \"OOM\" mid-run";
				return -ECONNRESET;
			}
			BenchSingleSample s;
			s.prompt_tokens = req.target_prompt_tokens;
			s.gen_tokens    = req.target_gen_tokens;
			s.ttft_ms       = 50.0;
			s.prefill_tok_s = 1000.0;
			s.decode_tok_s  = 80.0;
			out.requests.push_back(s);
			out.wall_ms          = 500.0;
			out.agg_decode_tok_s = 64.0;
			return 0;
		}

		void finish_cell() override { ++finish_calls; }
	};

	BenchOptions opts;
	opts.model         = "flaky";
	opts.modes         = {"single-metal"};
	opts.kv_types      = {"f16"};
	opts.prompt_tokens = {128u, 256u};
	opts.gen_tokens    = {32u};
	opts.concurrencies = {1u};
	opts.warmup        = 0u;
	opts.repeats       = 1u;

	FlakyDriver drv;
	BenchReport report;
	std::vector<std::string> logs;
	volatile sig_atomic_t cancel = 0;
	const int rc = run_benchmark_suite(opts, drv, nullptr, &cancel,
					   [&](std::string_view m) { logs.emplace_back(m); },
					   report);
	assert(rc == 1);
	/* Cell 0 failed -> finish_cell + re-prepare_cell before Cell 1! */
	assert(drv.prepare_calls == 2);
	assert(drv.finish_calls == 2);
	assert(report.results.size() == 2u);
	assert(report.results[0].status == "error");
	assert(report.results[1].status == "ok");
	bool saw_err_log = false;
	for (const auto &l : logs) {
		if (l.rfind("ERROR ", 0u) == 0u && l.find("OOM") != std::string::npos)
			saw_err_log = true;
	}
	assert(saw_err_log);

	/* CSV quoting for comma + double quotes in error string. */
	const std::string csv = format_bench_csv(report);
	assert(csv.find("\"crash, \"\"OOM\"\" mid-run\"") != std::string::npos);

	/* Reject explicit --context-len smaller than max(p) + max(n), and timeout overflow. */
	BenchOptions bad;
	std::string perr;
	assert(parse_bench_args({"m.gguf", "-p", "1024", "-n", "256", "--context-len", "512"}, bad, perr) == -EINVAL);
	assert(parse_bench_args({"m.gguf", "--request-timeout", "9999999"}, bad, perr) == -EINVAL);
}

void test_serve_bench_driver_sse_error_and_empty_stream()
{
	/* 1. In-stream JSON error object under HTTP 200. */
	{
		MultiConnMockServer srv([&](int cfd, const std::string &req) {
			if (req.rfind("GET /v1/models ", 0u) == 0u) {
				send_http(cfd, 200, "application/json", R"({"object":"list","data":[{"id":"err-m"}]})");
			} else if (req.rfind("POST /v1/completions ", 0u) == 0u) {
				const std::string sse =
					"data: {\"error\":{\"message\":\"context overflow\"}}\n\n"
					"data: [DONE]\n\n";
				send_http(cfd, 200, "text/event-stream", sse);
			} else {
				send_http(cfd, 404, "application/json", R"({"error":"not found"})");
			}
		});

		BenchOptions opts;
		std::string err;
		assert(parse_bench_args({"--url", srv.base_url(), "-p", "32", "-n", "8", "--warmup", "0", "-r", "1"},
					opts, err) == 0);
		InstallPaths paths;
		volatile sig_atomic_t cancel = 0;
		auto driver = create_serve_bench_driver(paths, opts, "", &cancel);
		BenchReport report;
		assert(run_benchmark_suite(opts, *driver, nullptr, &cancel, nullptr, report) == 1);
		assert(report.results.size() == 1u);
		assert(report.results[0].status == "error");
		assert(report.results[0].error.find("context overflow") != std::string::npos);
	}

	/* 2. Empty SSE stream ([DONE] with zero generated tokens) -> error. */
	{
		MultiConnMockServer srv([&](int cfd, const std::string &req) {
			if (req.rfind("GET /v1/models ", 0u) == 0u) {
				send_http(cfd, 200, "application/json", R"({"object":"list","data":[{"id":"empty-m"}]})");
			} else if (req.rfind("POST /v1/completions ", 0u) == 0u) {
				send_http(cfd, 200, "text/event-stream", "data: [DONE]\n\n");
			} else {
				send_http(cfd, 404, "application/json", R"({"error":"not found"})");
			}
		});

		BenchOptions opts;
		std::string err;
		assert(parse_bench_args({"--url", srv.base_url(), "-p", "32", "-n", "8", "--warmup", "0", "-r", "1"},
					opts, err) == 0);
		InstallPaths paths;
		volatile sig_atomic_t cancel = 0;
		auto driver = create_serve_bench_driver(paths, opts, "", &cancel);
		BenchReport report;
		assert(run_benchmark_suite(opts, *driver, nullptr, &cancel, nullptr, report) == 1);
		assert(report.results.size() == 1u);
		assert(report.results[0].status == "error");
		assert(report.results[0].error.find("no generated tokens") != std::string::npos);
	}

	/* 3. Managed server receives --max-queue N when -c > 16. */
	{
		char arg_log[] = "/tmp/cinder_bench_argv_XXXXXX";
		const int afd = ::mkstemp(arg_log);
		assert(afd >= 0);
		::close(afd);

		char fake_srv[] = "/tmp/cinder_fake_serve_q_XXXXXX";
		const int sfd = ::mkstemp(fake_srv);
		assert(sfd >= 0);
		const std::string script =
			"#!/bin/sh\nprintf '%s\\n' \"$@\" > '" + std::string(arg_log) + "'\nexit 3\n";
		assert(::write(sfd, script.data(), script.size()) == static_cast<ssize_t>(script.size()));
		::close(sfd);
		assert(::chmod(fake_srv, 0755) == 0);

		BenchOptions opts;
		std::string err;
		assert(parse_bench_args({"fake.gguf", "--mode", "single-metal", "-c", "1,24", "--warmup", "0", "-r", "1"},
					opts, err) == 0);
		InstallPaths paths;
		volatile sig_atomic_t cancel = 0;
		auto driver = create_serve_bench_driver(paths, opts, "fake.gguf", &cancel, fake_srv);
		BenchCellContext ctx;
		std::string perr;
		const int prc = driver->prepare_cell("single-metal", "f16", 24u, 2048u, ctx, &perr);
		assert(prc != 0);

		FILE *f = std::fopen(arg_log, "r");
		assert(f != nullptr);
		std::string dumped;
		char b[256];
		while (std::fgets(b, sizeof(b), f) != nullptr)
			dumped += b;
		std::fclose(f);
		::unlink(arg_log);
		::unlink(fake_srv);
		assert(dumped.find("--max-batch-size\n16\n") != std::string::npos);
		assert(dumped.find("--max-queue\n24\n") != std::string::npos);
	}
}

} /* namespace */

int main()
{
	test_parse_bench_args_defaults_and_sweeps();
	test_parse_bench_args_validation_errors();
	test_matrix_expansion_and_context_len();
	test_prompt_generation_cold_vs_warm();
	test_parse_cinder_infer_stats_line();
	test_scalar_stats_math();
	test_mock_driver_suite_stats_errors_and_cancel();
	test_formatters_and_baseline_round_trip();
	test_serve_bench_driver_completions_and_concurrency();
	test_serve_bench_driver_chat_fallback_on_404();
	test_infer_bench_driver_fake_binary();
	test_iteration_failure_recovery_error_diagnostics_and_csv_escaping();
	test_serve_bench_driver_sse_error_and_empty_stream();
	std::printf("test_cinder_bench: ALL PASSED\n");
	return 0;
}
