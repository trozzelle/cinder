/*
 * Cinder CLI: src/cli/bench/bench_runner.cpp
 *
 * Benchmark sweep execution engine (`run_benchmark_suite`).
 */

#include "cli/cinder_bench.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cinder::cli
{

int run_benchmark_suite(const BenchOptions &opts, BenchDriver &driver,
                        const cinder::Tokenizer *local_tok,
                        const volatile sig_atomic_t *cancel_flag,
                        const std::function<void(std::string_view)> &progress_cb,
                        BenchReport &report)
{
	const uint32_t context_len = resolve_bench_context_len(opts);
	const auto cells = expand_bench_cells(opts);
	report.driver = opts.driver;
	report.warm_prefix = opts.warm_prefix;
	report.warmup = opts.warmup;
	report.repeats = opts.repeats;
	report.results.clear();
	report.results.reserve(cells.size());

	uint32_t max_c = 1u;
	for (uint32_t c : opts.concurrencies)
		max_c = std::max(max_c, c);

	bool any_error = false;
	double remote_chars_per_token = 4.0;
	bool remote_calibrated = false;

	size_t idx = 0u;
	uint64_t global_nonce_seq = 1u;
	if (!opts.url.empty()) {
		/* Salt --url cold nonces with wall time + pid so consecutive runs don't hit warm remote cache. */
		const uint64_t now_us = static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::microseconds>(
				std::chrono::system_clock::now().time_since_epoch())
				.count());
		global_nonce_seq =
			((now_us ^ (static_cast<uint64_t>(::getpid()) << 16u)) & 0xffffffffull) *
				1000ull +
			1ull;
	}

	while (idx < cells.size()) {
		if (cancel_flag && *cancel_flag)
			return 130;

		const std::string &group_mode = cells[idx].mode;
		const std::string &group_kv = cells[idx].kv_type;
		size_t group_end = idx;
		while (group_end < cells.size() && cells[group_end].mode == group_mode &&
		       cells[group_end].kv_type == group_kv) {
			++group_end;
		}

		if (progress_cb) {
			progress_cb("Preparing mode=" + group_mode + " kv=" + group_kv +
			            " (context_len=" + std::to_string(context_len) + ")...");
		}

		BenchCellContext ctx;
		std::string prep_err;
		int prc = driver.prepare_cell(group_mode, group_kv, max_c, context_len, ctx,
		                              &prep_err);
		if (prc == -ECANCELED || (cancel_flag && *cancel_flag)) {
			driver.finish_cell();
			return 130;
		}
		if (prc != 0) {
			any_error = true;
			const std::string msg = prep_err.empty() ? "cell setup failed" : prep_err;
			if (progress_cb)
				progress_cb("ERROR mode=" + group_mode + " kv=" + group_kv + ": " +
				            msg);
			for (size_t k = idx; k < group_end; ++k) {
				BenchCellResult res;
				res.mode = cells[k].mode;
				res.resolved_mode = cells[k].mode;
				res.kv_type = cells[k].kv_type;
				res.target_prompt_tokens = cells[k].prompt_tokens;
				res.target_gen_tokens = cells[k].gen_tokens;
				res.concurrency = cells[k].concurrency;
				res.warm_prefix = opts.warm_prefix;
				res.status = "error";
				res.error = msg;
				report.results.push_back(std::move(res));
			}
			driver.finish_cell();
			idx = group_end;
			continue;
		}

		struct CellGuard {
			BenchDriver *d = nullptr;
			~CellGuard()
			{
				if (d)
					d->finish_cell();
			}
		} guard{&driver};

		if (ctx.has_gpu_telemetry && !report.has_gpu) {
			report.has_gpu = true;
			report.gpu = ctx.gpu_telemetry;
		}
		if (!ctx.active_model_id.empty() && report.model.id.empty())
			report.model.id = ctx.active_model_id;

		bool need_reprepare = false;

		for (size_t k = idx; k < group_end; ++k) {
			if (cancel_flag && *cancel_flag)
				return 130;

			const BenchCellSpec &cell = cells[k];
			if (need_reprepare) {
				/* Previous cell failed; tear down and re-prepare before attempting next cell. */
				driver.finish_cell();
				ctx = BenchCellContext{};
				prep_err.clear();
				prc = driver.prepare_cell(group_mode, group_kv, max_c, context_len,
				                          ctx, &prep_err);
				if (prc == -ECANCELED || (cancel_flag && *cancel_flag))
					return 130;
				if (prc != 0) {
					any_error = true;
					const std::string msg = prep_err.empty()
					                                ? "server recovery failed"
					                                : prep_err;
					if (progress_cb)
						progress_cb("ERROR mode=" + group_mode +
						            " kv=" + group_kv + ": " + msg);
					for (size_t j = k; j < group_end; ++j) {
						BenchCellResult er;
						er.mode = cells[j].mode;
						er.resolved_mode = cells[j].mode;
						er.kv_type = cells[j].kv_type;
						er.target_prompt_tokens = cells[j].prompt_tokens;
						er.target_gen_tokens = cells[j].gen_tokens;
						er.concurrency = cells[j].concurrency;
						er.warm_prefix = opts.warm_prefix;
						er.status = "error";
						er.error = msg;
						report.results.push_back(std::move(er));
					}
					break;
				}
				need_reprepare = false;
			}

			BenchCellResult res;
			res.mode = (group_mode == "remote" && !ctx.resolved_mode.empty())
			                   ? ctx.resolved_mode
			                   : cell.mode;
			res.resolved_mode =
				ctx.resolved_mode.empty() ? res.mode : ctx.resolved_mode;
			res.fit_reason = ctx.fit_reason;
			res.kv_type = cell.kv_type;
			res.target_prompt_tokens = cell.prompt_tokens;
			res.target_gen_tokens = cell.gen_tokens;
			res.concurrency = cell.concurrency;
			res.warm_prefix = opts.warm_prefix;
			res.has_zero_copy = ctx.has_zero_copy;
			res.zero_copy = ctx.zero_copy;

			if (progress_cb) {
				progress_cb("Running mode=" + res.resolved_mode +
				            " kv=" + cell.kv_type +
				            " p=" + std::to_string(cell.prompt_tokens) +
				            " n=" + std::to_string(cell.gen_tokens) +
				            " c=" + std::to_string(cell.concurrency) +
				            " (warmup=" + std::to_string(opts.warmup) +
				            ", repeats=" + std::to_string(opts.repeats) + ")...");
			}

			auto make_request = [&](uint32_t iter_idx) -> BenchRequest {
				BenchRequest req;
				req.mode = cell.mode;
				req.kv_type = cell.kv_type;
				req.model_id = !ctx.active_model_id.empty() ? ctx.active_model_id
				                                            : opts.model;
				req.target_prompt_tokens = cell.prompt_tokens;
				req.target_gen_tokens = cell.gen_tokens;
				req.concurrency = cell.concurrency;
				req.seed = opts.seed;
				req.warm_prefix = opts.warm_prefix;
				req.iteration_index = iter_idx;
				req.prompts.reserve(cell.concurrency);
				const uint64_t seq = global_nonce_seq++;
				for (uint32_t w = 0u; w < cell.concurrency; ++w) {
					if (local_tok != nullptr) {
						req.prompts.push_back(build_synthetic_prompt_exact(
							*local_tok, cell.prompt_tokens, opts.seed,
							opts.warm_prefix, seq, w));
					} else {
						req.prompts.push_back(
							build_synthetic_prompt_estimated(
								cell.prompt_tokens,
								remote_chars_per_token, opts.seed,
								opts.warm_prefix, seq, w));
					}
				}
				return req;
			};

			bool cell_failed = false;
			std::string iter_err;

			/* Warmup iterations (excluded from stats; calibrates remote prompt length once). */
			for (uint32_t w = 0u; w < opts.warmup; ++w) {
				if (cancel_flag && *cancel_flag)
					return 130;
				BenchRequest wreq = make_request(w);
				BenchIterationResult wout;
				const int rc = driver.run_iteration(wreq, wout, &iter_err);
				if (rc == -ECANCELED || (cancel_flag && *cancel_flag))
					return 130;
				if (rc != 0) {
					cell_failed = true;
					break;
				}
				if (local_tok == nullptr && !remote_calibrated &&
				    !wout.requests.empty() &&
				    wout.requests[0].prompt_tokens_from_usage &&
				    wout.requests[0].prompt_tokens >= 32u &&
				    !wreq.prompts.empty()) {
					const double measured =
						static_cast<double>(wreq.prompts[0].size()) /
						static_cast<double>(wout.requests[0].prompt_tokens);
					remote_chars_per_token = std::clamp(measured, 1.5, 8.0);
					remote_calibrated = true;
				}
			}

			if (cell_failed) {
				any_error = true;
				need_reprepare = true;
				res.status = "error";
				res.error = iter_err.empty() ? "warmup iteration failed" : iter_err;
				if (progress_cb) {
					progress_cb("ERROR mode=" + res.resolved_mode +
					            " p=" + std::to_string(cell.prompt_tokens) +
					            " n=" + std::to_string(cell.gen_tokens) +
					            " c=" + std::to_string(cell.concurrency) +
					            ": " + res.error);
				}
				report.results.push_back(std::move(res));
				continue;
			}

			std::vector<double> prompt_tok_vals;
			std::vector<double> gen_tok_vals;
			std::vector<double> ttft_vals;
			std::vector<double> prefill_vals;
			std::vector<double> decode_vals;
			std::vector<double> agg_vals;
			std::vector<double> handoff_vals;
			std::vector<double> state_vals;
			std::vector<double> spec_vals;

			for (uint32_t r = 0u; r < opts.repeats; ++r) {
				if (cancel_flag && *cancel_flag)
					return 130;
				BenchRequest mreq = make_request(opts.warmup + r);
				BenchIterationResult mout;
				const int rc = driver.run_iteration(mreq, mout, &iter_err);
				if (rc == -ECANCELED || (cancel_flag && *cancel_flag))
					return 130;
				if (rc != 0) {
					cell_failed = true;
					break;
				}
				for (const auto &s : mout.requests) {
					prompt_tok_vals.push_back(
						static_cast<double>(s.prompt_tokens));
					gen_tok_vals.push_back(static_cast<double>(s.gen_tokens));
					if (s.ttft_ms > 0.0)
						ttft_vals.push_back(s.ttft_ms);
					if (s.prefill_tok_s > 0.0)
						prefill_vals.push_back(s.prefill_tok_s);
					if (s.decode_tok_s > 0.0)
						decode_vals.push_back(s.decode_tok_s);
					if (s.has_infer_metrics) {
						res.has_infer_metrics = true;
						res.has_zero_copy = true;
						res.zero_copy = s.zero_copy;
						if (!s.infer_mode.empty())
							res.resolved_mode = s.infer_mode;
						handoff_vals.push_back(s.handoff_us);
						state_vals.push_back(s.state_transfer_ms);
						spec_vals.push_back(s.spec_accept_rate);
					}
				}
				if (mout.agg_decode_tok_s > 0.0)
					agg_vals.push_back(mout.agg_decode_tok_s);
			}

			if (cell_failed) {
				any_error = true;
				need_reprepare = true;
				res.status = "error";
				res.error =
					iter_err.empty() ? "measured iteration failed" : iter_err;
				if (progress_cb) {
					progress_cb("ERROR mode=" + res.resolved_mode +
					            " p=" + std::to_string(cell.prompt_tokens) +
					            " n=" + std::to_string(cell.gen_tokens) +
					            " c=" + std::to_string(cell.concurrency) +
					            ": " + res.error);
				}
				report.results.push_back(std::move(res));
				continue;
			}

			res.actual_prompt_tokens_mean = compute_scalar_stats(prompt_tok_vals).mean;
			res.actual_gen_tokens_mean = compute_scalar_stats(gen_tok_vals).mean;
			res.ttft_ms = compute_scalar_stats(ttft_vals);
			res.prefill_tok_s = compute_scalar_stats(prefill_vals);
			res.decode_tok_s = compute_scalar_stats(decode_vals);
			res.agg_decode_tok_s = compute_scalar_stats(agg_vals);
			if (res.has_infer_metrics) {
				res.handoff_us = compute_scalar_stats(handoff_vals);
				res.state_transfer_ms = compute_scalar_stats(state_vals);
				res.spec_accept_rate = compute_scalar_stats(spec_vals);
			}
			report.results.push_back(std::move(res));
		}

		idx = group_end;
	}

	return any_error ? 1 : 0;
}

} /* namespace cinder::cli */
