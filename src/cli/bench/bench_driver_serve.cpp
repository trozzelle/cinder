/*
 * Cinder CLI: src/cli/bench/bench_driver_serve.cpp
 *
 * `cinder-serve` and `--url` attach benchmark driver (`ServeBenchDriver`).
 */

#include "cli/cinder_bench.h"
#include "cli/bench/internal/bench_internal.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_http_client.h"
#include "base/json.h"
#include "base/net_socket.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace cinder::cli
{

namespace bench_detail
{

bool is_local_http_url(const std::string &url)
{
	cinder::HttpEndpoint ep;
	return cinder::parse_http_endpoint(url, ep) == 0 && cinder::is_local_http_endpoint(ep);
}

} /* namespace bench_detail */

namespace
{

using bench_detail::is_local_http_url;
using bench_detail::set_err;
using bench_detail::trim_ws;
using BenchClock = std::chrono::steady_clock;

std::string normalize_base_url(const std::string &raw_url)
{
	std::string url;
	if (cinder::normalize_http_base_url(raw_url, url) != 0)
		url = raw_url;
	constexpr std::string_view kV1 = "/v1";
	if (url.size() > kV1.size() && url.compare(url.size() - kV1.size(), kV1.size(), kV1) == 0)
		url.resize(url.size() - kV1.size());
	return url;
}

void probe_status_endpoint(const std::string &base_url, const std::string &api_key,
                           const volatile sig_atomic_t *cancel_flag, BenchCellContext &ctx)
{
	HttpRequestOptions hopts;
	hopts.timeout_ms = 5000;
	hopts.bearer_token = api_key;
	hopts.cancel_flag = cancel_flag;
	HttpResponse resp;
	if (http_get(base_url + "/v1/status", hopts, resp) != 0 || resp.status != 200)
		return;
	JsonValue root;
	if (json_parse(resp.body, root) != 0 || !root.is_object())
		return;
	const JsonValue *data = root.find("data");
	if (!data || !data->is_array() || data->as_array().empty())
		return;
	const JsonValue &item = data->as_array()[0];
	if (!item.is_object())
		return;
	if (ctx.active_model_id.empty()) {
		if (const JsonValue *id = item.find("id");
		    id && id->is_string() && !id->as_string().empty())
			ctx.active_model_id = id->as_string();
	}
	const JsonValue *cobj = item.find("cinder");
	if (!cobj || !cobj->is_object())
		return;
	if (const JsonValue *m = cobj->find("mode"); m && m->is_string() && !m->as_string().empty())
		ctx.resolved_mode = m->as_string();
	if (const JsonValue *fr = cobj->find("fit_reason"); fr && fr->is_string())
		ctx.fit_reason = fr->as_string();
	if (const JsonValue *zc = cobj->find("zero_copy"); zc && zc->is_bool()) {
		ctx.has_zero_copy = true;
		ctx.zero_copy = zc->as_bool(false);
	}
}

int probe_first_model_id(const std::string &base_url, const std::string &api_key,
                         const volatile sig_atomic_t *cancel_flag, std::string &out_id,
                         std::string *err)
{
	HttpRequestOptions hopts;
	hopts.timeout_ms = 10000;
	hopts.bearer_token = api_key;
	hopts.cancel_flag = cancel_flag;
	HttpResponse resp;
	const int rc = http_get(base_url + "/v1/models", hopts, resp, err);
	if (rc != 0)
		return rc;
	if (resp.status < 200 || resp.status >= 300) {
		set_err(err, "GET /v1/models returned HTTP " + std::to_string(resp.status));
		return -EIO;
	}
	JsonValue root;
	std::string perr;
	if (json_parse(resp.body, root, &perr) != 0 || !root.is_object()) {
		set_err(err, "invalid JSON from GET /v1/models" +
		                     (perr.empty() ? std::string() : (": " + perr)));
		return -EIO;
	}
	const JsonValue *data = root.find("data");
	if (!data || !data->is_array() || data->as_array().empty()) {
		set_err(err, "GET /v1/models returned no models (pass --model <id> explicitly)");
		return -ENOENT;
	}
	const JsonValue &first = data->as_array()[0];
	if (!first.is_object()) {
		set_err(err, "malformed entry in GET /v1/models");
		return -EIO;
	}
	const JsonValue *id = first.find("id");
	if (!id || !id->is_string() || id->as_string().empty()) {
		set_err(err, "model entry in GET /v1/models missing 'id'");
		return -EIO;
	}
	out_id = id->as_string();
	return 0;
}

class ServeBenchDriver final : public BenchDriver
{
public:
	ServeBenchDriver(const InstallPaths &paths, const BenchOptions &opts,
	                 const std::string &resolved_model_path,
	                 const volatile sig_atomic_t *cancel_flag,
	                 const std::string &server_bin_override)
	    : paths_(paths), opts_(opts), resolved_model_path_(resolved_model_path),
	      cancel_flag_(cancel_flag), server_bin_override_(server_bin_override),
	      attach_mode_(!opts.url.empty())
	{
		if (attach_mode_)
			base_url_ = normalize_base_url(opts.url);
	}

	~ServeBenchDriver() override
	{
		finish_cell();
	}

	int prepare_cell(const std::string &mode, const std::string &kv_type,
	                 uint32_t max_concurrency, uint32_t context_len, BenchCellContext &ctx,
	                 std::string *err) override
	{
		finish_cell();
		ctx = BenchCellContext{};
		use_chat_fallback_.store(false, std::memory_order_relaxed);

		if (attach_mode_) {
			ctx.active_model_id = opts_.model;
			if (ctx.active_model_id.empty()) {
				const int mrc =
					probe_first_model_id(base_url_, opts_.api_key, cancel_flag_,
				                             ctx.active_model_id, err);
				if (mrc != 0)
					return mrc;
			}
			probe_status_endpoint(base_url_, opts_.api_key, cancel_flag_, ctx);
			if (ctx.resolved_mode.empty())
				ctx.resolved_mode = "remote";
			if (is_local_http_url(base_url_)) {
				DaemonTelemetry dt;
				if (probe_macrdnad(default_socket_path(), &dt, 1000) == 0) {
					ctx.has_gpu_telemetry = true;
					ctx.gpu_telemetry = dt;
				}
			}
			return 0;
		}

		std::vector<std::string> serve_args;
		serve_args.push_back("--mode");
		serve_args.push_back(mode);
		serve_args.push_back("--kv-type");
		serve_args.push_back(kv_type);
		serve_args.push_back("--context-len");
		serve_args.push_back(std::to_string(context_len));
		if (!opts_.warm_prefix) {
			serve_args.push_back("--prefix-cache-slots");
			serve_args.push_back("0");
		}
		if (max_concurrency > 1u) {
			serve_args.push_back("--max-batch-size");
			serve_args.push_back(
				std::to_string(std::min<uint32_t>(16u, max_concurrency)));
		}
		if (max_concurrency > 16u) {
			serve_args.push_back("--max-queue");
			serve_args.push_back(std::to_string(max_concurrency));
		}
		/* cinder bench owns its own KeepAwakeGuard for the sweep (and honors --no-keep-awake). */
		serve_args.push_back("--no-keep-awake");
		for (const auto &a : opts_.extra_args)
			serve_args.push_back(a);

		if (server_bin_override_.empty() && engine_args_require_hip(serve_args)) {
			const std::string sock = default_socket_path();
			const int drc = probe_macrdnad(sock);
			if (drc != 0) {
				set_err(err, trim_ws(format_daemon_unavailable_error(sock, drc)));
				return drc;
			}
		}

		ManagedServeConfig scfg;
		scfg.model_path = resolved_model_path_;
		scfg.extra_args = std::move(serve_args);
		scfg.startup_timeout_sec = opts_.startup_timeout_sec;
		scfg.cancel_flag = cancel_flag_;
		scfg.server_bin_override = server_bin_override_;

		const int rc = proc_.start(paths_, scfg, err);
		if (rc != 0)
			return rc;

		base_url_ = proc_.base_url();
		probe_status_endpoint(base_url_, "", cancel_flag_, ctx);
		if (ctx.active_model_id.empty()) {
			std::string ignore;
			(void)probe_first_model_id(base_url_, "", cancel_flag_, ctx.active_model_id,
			                           &ignore);
		}
		if (ctx.active_model_id.empty())
			ctx.active_model_id = opts_.model;

		DaemonTelemetry dt;
		if (probe_macrdnad(default_socket_path(), &dt, 1000) == 0) {
			ctx.has_gpu_telemetry = true;
			ctx.gpu_telemetry = dt;
		}
		return 0;
	}

	int run_iteration(const BenchRequest &req, BenchIterationResult &out,
	                  std::string *err) override
	{
		out = BenchIterationResult{};
		const uint32_t conc = std::max<uint32_t>(1u, req.concurrency);
		out.requests.resize(conc);

		auto attach_managed_log = [&](std::string *e) {
			if (!e || attach_mode_)
				return;
			const std::string tail = trim_ws(proc_.read_log_tail(512u));
			if (!tail.empty())
				*e += " (server log: " + tail + ")";
		};

		if (conc == 1u) {
			const std::string prompt =
				req.prompts.empty() ? std::string("Hello") : req.prompts[0];
			const auto t0 = BenchClock::now();
			const int rc = run_one_request(
				req.model_id, prompt, req.target_prompt_tokens,
				req.target_gen_tokens, req.seed, out.requests[0], err);
			const auto t1 = BenchClock::now();
			if (rc != 0) {
				if (rc != -ECANCELED)
					attach_managed_log(err);
				return rc;
			}
			out.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
			out.agg_decode_tok_s =
				(out.wall_ms > 0.0 && out.requests[0].gen_tokens > 0u)
					? (static_cast<double>(out.requests[0].gen_tokens) /
			                   (out.wall_ms / 1000.0))
					: 0.0;
			return 0;
		}

		std::mutex mu;
		std::condition_variable cv_ready;
		std::condition_variable cv_go;
		uint32_t ready_count = 0u;
		bool go = false;

		std::vector<int> rcs(conc, 0);
		std::vector<std::string> errs(conc);
		std::vector<std::thread> threads;
		threads.reserve(conc);

		for (uint32_t w = 0u; w < conc; ++w) {
			threads.emplace_back([&, w]() {
				{
					std::unique_lock<std::mutex> lk(mu);
					++ready_count;
					if (ready_count == conc)
						cv_ready.notify_one();
					cv_go.wait(lk, [&]() { return go; });
				}
				const std::string prompt = (w < req.prompts.size())
				                                   ? req.prompts[w]
				                                   : std::string("Hello");
				rcs[w] = run_one_request(req.model_id, prompt,
				                         req.target_prompt_tokens,
				                         req.target_gen_tokens, req.seed + w,
				                         out.requests[w], &errs[w]);
			});
		}

		{
			std::unique_lock<std::mutex> lk(mu);
			cv_ready.wait(lk, [&]() { return ready_count == conc; });
		}
		const auto batch_t0 = BenchClock::now();
		{
			std::lock_guard<std::mutex> lk(mu);
			go = true;
		}
		cv_go.notify_all();

		for (auto &t : threads)
			t.join();
		const auto batch_t1 = BenchClock::now();

		for (uint32_t w = 0u; w < conc; ++w) {
			if (rcs[w] == -ECANCELED) {
				set_err(err, errs[w].empty() ? "request cancelled" : errs[w]);
				return -ECANCELED;
			}
		}
		for (uint32_t w = 0u; w < conc; ++w) {
			if (rcs[w] != 0) {
				set_err(err,
				        errs[w].empty() ? "concurrent request failed" : errs[w]);
				attach_managed_log(err);
				return rcs[w];
			}
		}

		out.wall_ms =
			std::chrono::duration<double, std::milli>(batch_t1 - batch_t0).count();
		uint64_t total_gen = 0u;
		for (const auto &s : out.requests)
			total_gen += s.gen_tokens;
		out.agg_decode_tok_s =
			(out.wall_ms > 0.0 && total_gen > 0u)
				? (static_cast<double>(total_gen) / (out.wall_ms / 1000.0))
				: 0.0;
		return 0;
	}

	void finish_cell() override
	{
		if (!attach_mode_) {
			proc_.stop();
			base_url_.clear();
		}
	}

private:
	std::string build_completions_body(const std::string &model_id, const std::string &prompt,
	                                   uint32_t max_tokens, uint64_t seed) const
	{
		JsonValue root = JsonValue::make_object();
		root["model"] = model_id.empty() ? std::string("default") : model_id;
		root["prompt"] = prompt;
		root["max_tokens"] = static_cast<int64_t>(max_tokens);
		root["temperature"] = 0.0;
		root["seed"] = static_cast<int64_t>(seed);
		root["stream"] = true;
		JsonValue so = JsonValue::make_object();
		so["include_usage"] = true;
		root["stream_options"] = std::move(so);
		return json_stringify(root);
	}

	std::string build_chat_body(const std::string &model_id, const std::string &prompt,
	                            uint32_t max_tokens, uint64_t seed) const
	{
		JsonValue root = JsonValue::make_object();
		root["model"] = model_id.empty() ? std::string("default") : model_id;
		JsonValue msgs = JsonValue::make_array();
		JsonValue umsg = JsonValue::make_object();
		umsg["role"] = "user";
		umsg["content"] = prompt;
		msgs.push_back(std::move(umsg));
		root["messages"] = std::move(msgs);
		root["max_tokens"] = static_cast<int64_t>(max_tokens);
		root["temperature"] = 0.0;
		root["seed"] = static_cast<int64_t>(seed);
		root["stream"] = true;
		JsonValue so = JsonValue::make_object();
		so["include_usage"] = true;
		root["stream_options"] = std::move(so);
		return json_stringify(root);
	}

	int execute_sse(bool use_chat, const std::string &model_id, const std::string &prompt,
	                uint32_t target_prompt_tokens, uint32_t max_tokens, uint64_t seed,
	                int &http_status, BenchSingleSample &out, std::string *err) const
	{
		const std::string url =
			base_url_ + (use_chat ? "/v1/chat/completions" : "/v1/completions");
		const std::string body =
			use_chat ? build_chat_body(model_id, prompt, max_tokens, seed)
				 : build_completions_body(model_id, prompt, max_tokens, seed);

		HttpRequestOptions hopts;
		hopts.timeout_ms = static_cast<int>(opts_.request_timeout_sec * 1000u);
		hopts.bearer_token = attach_mode_ ? opts_.api_key : std::string();
		hopts.cancel_flag = cancel_flag_;

		bool got_first = false;
		BenchClock::time_point t_first{};
		uint32_t chunk_tokens = 0u;
		bool has_usage_prompt = false;
		bool has_usage_gen = false;
		uint32_t usage_prompt = 0u;
		uint32_t usage_gen = 0u;
		std::string sse_error;

		const auto t0 = BenchClock::now();
		const int rc = http_post_sse(
			url, body, hopts, http_status,
			[&](std::string_view ev) -> bool {
				JsonValue j;
				if (json_parse(std::string(ev), j) != 0 || !j.is_object())
					return true;
				if (const JsonValue *eobj = j.find("error");
			            eobj && !eobj->is_null()) {
					if (eobj->is_object()) {
						if (const JsonValue *m = eobj->find("message");
					            m && m->is_string())
							sse_error = m->as_string();
					} else if (eobj->is_string()) {
						sse_error = eobj->as_string();
					}
					if (sse_error.empty())
						sse_error =
							"server reported error inside SSE stream";
					return false;
				}
				if (const JsonValue *choices = j.find("choices");
			            choices && choices->is_array() &&
			            !choices->as_array().empty()) {
					const JsonValue &ch = choices->as_array()[0];
					if (ch.is_object()) {
						bool has_piece = false;
						if (const JsonValue *txt = ch.find("text");
					            txt && txt->is_string() &&
					            !txt->as_string().empty()) {
							has_piece = true;
						}
						if (const JsonValue *delta = ch.find("delta");
					            delta && delta->is_object()) {
							if (const JsonValue *c =
						                    delta->find("content");
						            c && c->is_string() &&
						            !c->as_string().empty()) {
								has_piece = true;
							}
							if (const JsonValue *rc_v = delta->find(
								    "reasoning_content");
						            rc_v && rc_v->is_string() &&
						            !rc_v->as_string().empty()) {
								has_piece = true;
							}
						}
						if (has_piece) {
							if (!got_first) {
								t_first = BenchClock::now();
								got_first = true;
							}
							++chunk_tokens;
						}
					}
				}
				if (const JsonValue *usage = j.find("usage");
			            usage && usage->is_object()) {
					if (const JsonValue *pt = usage->find("prompt_tokens");
				            pt && pt->is_number()) {
						const int64_t v = pt->as_int(0);
						if (v > 0) {
							has_usage_prompt = true;
							usage_prompt = static_cast<uint32_t>(v);
						}
					}
					if (const JsonValue *ct = usage->find("completion_tokens");
				            ct && ct->is_number()) {
						const int64_t v = ct->as_int(0);
						if (v >= 0) {
							has_usage_gen = true;
							usage_gen = static_cast<uint32_t>(v);
						}
					}
				}
				return true;
			},
			err);
		const auto t_end = BenchClock::now();
		if (!sse_error.empty()) {
			set_err(err, sse_error);
			return -EIO;
		}
		if (rc != 0)
			return rc;
		if (!got_first && chunk_tokens == 0u && (!has_usage_gen || usage_gen == 0u)) {
			set_err(err, "SSE stream completed with no generated tokens");
			return -EIO;
		}

		if (!got_first)
			t_first = t_end;

		out = BenchSingleSample{};
		out.prompt_tokens = has_usage_prompt ? usage_prompt : target_prompt_tokens;
		out.prompt_tokens_from_usage = has_usage_prompt;
		out.gen_tokens = has_usage_gen ? usage_gen : chunk_tokens;
		out.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();
		out.total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
		if (out.ttft_ms > 0.0 && out.prompt_tokens > 0u)
			out.prefill_tok_s =
				static_cast<double>(out.prompt_tokens) / (out.ttft_ms / 1000.0);
		const double decode_s = std::chrono::duration<double>(t_end - t_first).count();
		if (out.gen_tokens > 1u && decode_s > 0.0)
			out.decode_tok_s = static_cast<double>(out.gen_tokens - 1u) / decode_s;
		return 0;
	}

	int run_one_request(const std::string &model_id, const std::string &prompt,
	                    uint32_t target_prompt_tokens, uint32_t max_tokens, uint64_t seed,
	                    BenchSingleSample &out, std::string *err)
	{
		int status = 0;
		const bool use_chat = use_chat_fallback_.load(std::memory_order_acquire);
		int rc = execute_sse(use_chat, model_id, prompt, target_prompt_tokens, max_tokens,
		                     seed, status, out, err);
		if (rc != 0 && !use_chat && (status == 404 || status == 405)) {
			use_chat_fallback_.store(true, std::memory_order_release);
			status = 0;
			rc = execute_sse(true, model_id, prompt, target_prompt_tokens, max_tokens,
			                 seed, status, out, err);
		}
		return rc;
	}

	InstallPaths paths_;
	BenchOptions opts_;
	std::string resolved_model_path_;
	const volatile sig_atomic_t *cancel_flag_ = nullptr;
	std::string server_bin_override_;
	bool attach_mode_ = false;
	ManagedServeProcess proc_;
	std::string base_url_;
	std::atomic<bool> use_chat_fallback_{false};
};

} /* namespace */

std::unique_ptr<BenchDriver> create_serve_bench_driver(const InstallPaths &paths,
                                                       const BenchOptions &opts,
                                                       const std::string &resolved_model_path,
                                                       const volatile sig_atomic_t *cancel_flag,
                                                       const std::string &server_bin_override)
{
	return std::make_unique<ServeBenchDriver>(paths, opts, resolved_model_path, cancel_flag,
	                                          server_bin_override);
}

} /* namespace cinder::cli */
