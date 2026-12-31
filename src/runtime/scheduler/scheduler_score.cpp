#include "runtime/scheduler/internal/scheduler_impl.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

int DualGpuEngine::ExecState::run_score_chunk(const int32_t *ids, uint32_t p, uint32_t n,
                                              const scope::ScopePlan *scope_plan, float *logits_out,
                                              std::string *err,
                                              scope::ScopeStepCapture *capture_out,
                                              bool last_token_only, bool use_decode_backend)
{
	bool include_primary = true;
	bool include_secondary = false;
	if (topology_)
		topology_->lora_targets(/*is_eval_utility=*/true, use_decode_backend,
		                        include_primary, include_secondary);
	if (int lrc = apply_loras_for_step(eng_.default_active_loras(), include_primary,
	                                   include_secondary, err);
	    lrc != 0)
		return lrc;
	TeacherForcedStepContext tctx{};
	tctx.ids = ids;
	tctx.pos = p;
	tctx.n_tokens = n;
	tctx.scope_plan = scope_plan;
	tctx.logits_out = logits_out;
	tctx.capture_out = capture_out;
	tctx.last_token_only = last_token_only;
	tctx.use_decode_backend = use_decode_backend;
	tctx.err = err;
	return topology_->run_teacher_forced_step(tctx);
}

int DualGpuEngine::ExecState::score_sequence(const std::vector<int32_t> &all_tokens,
                                             const ScoreSequenceOptions &opts,
                                             ScoreSequenceResult &out, std::string *err)
{
	out = ScoreSequenceResult{};
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (all_tokens.size() < 2u) {
		set_err(err, "score_sequence requires at least 2 tokens");
		return -EINVAL;
	}
	const uint32_t feed_len = static_cast<uint32_t>(all_tokens.size() - 1u);
	if (opts.score_start_pos >= feed_len) {
		set_err(err, "score_start_pos out of range");
		return -EINVAL;
	}
	if (feed_len > eng_.opts_.context_len) {
		set_err(err, "score_sequence input exceeds context_len");
		return -EINVAL;
	}
	if (feed_len > eng_.effective_kv_seq_limit()) {
		set_err(err, "score_sequence input exceeds --kv-pool-tokens capacity");
		return -ENOSPC;
	}
	const uint32_t vocab = eng_.cfg_.vocab_size;
	for (int32_t id : all_tokens) {
		if (id < 0 || static_cast<uint32_t>(id) >= vocab) {
			set_err(err, "score_sequence token id outside vocabulary");
			return -EINVAL;
		}
	}

	const uint32_t top_k = std::min<uint32_t>(opts.top_k, std::min<uint32_t>(10u, vocab));
	/* Every scored row returns full-vocabulary logits, so an auto-sized prefill chunk is not taken here. */
	const uint32_t chunk_cap =
		eng_.opts_.prefill_chunk_explicit
			? std::max<uint32_t>(1u, eng_.opts_.prefill_chunk)
			: std::max<uint32_t>(
				  1u, std::min(eng_.opts_.prefill_chunk, kDefaultPrefillChunk));
	const Slot0EvalTarget eval = resolve_slot0_eval_target(/*use_decode_backend=*/false);
	const uint32_t n_scored = feed_len - opts.score_start_pos;
	out.target_ids.reserve(n_scored);
	out.target_logprobs.reserve(n_scored);
	out.top_ids.reserve(n_scored);
	out.top_logprobs.reserve(n_scored);

	eval.reset_slot0();

	std::vector<float> chunk_logits;
	int rc = 0;
	for (uint32_t p = 0u; p < feed_len && rc == 0;) {
		if ((opts.cancel_flag && opts.cancel_flag->load(std::memory_order_relaxed)) ||
		    cancel_all_flag_.load(std::memory_order_acquire)) {
			set_err(err, "score_sequence cancelled");
			rc = -ECANCELED;
			break;
		}
		const uint32_t n = std::min(chunk_cap, feed_len - p);
		if (opts.on_progress)
			opts.on_progress(p, p + n, feed_len);

		rc = reserve_slot0_or_grow(eval, p + n - 1u);
		if (rc != 0) {
			set_err(err, rc == -ENOSPC ? "score_sequence exceeds KV pool capacity"
			                           : "reserve_batch_kv_blocks failed (" +
			                                     std::to_string(rc) + ")");
			break;
		}

		const bool chunk_scored = (p + n > opts.score_start_pos);
		if (chunk_scored)
			chunk_logits.resize(static_cast<size_t>(n) * vocab);

		std::string chunk_err;
		rc = run_score_chunk(all_tokens.data() + p, p, n,
		                     opts.scope_plan ? opts.scope_plan.get() : nullptr,
		                     chunk_scored ? chunk_logits.data() : nullptr, &chunk_err);
		if (rc != 0) {
			set_err(err, chunk_err.empty() ? "score_sequence forward failed (" +
			                                         std::to_string(rc) + ")"
			                               : chunk_err);
			break;
		}

		if (chunk_scored) {
			const uint32_t first_t =
				(p < opts.score_start_pos) ? (opts.score_start_pos - p) : 0u;
			for (uint32_t t = first_t; t < n; t++) {
				const uint32_t seq_pos = p + t;
				const int32_t target_id = all_tokens[seq_pos + 1u];
				const float *row =
					chunk_logits.data() + static_cast<size_t>(t) * vocab;

				float max_v = -std::numeric_limits<float>::infinity();
				for (uint32_t v = 0u; v < vocab; v++) {
					if (std::isfinite(row[v]) && row[v] > max_v)
						max_v = row[v];
				}
				double sum_exp = 0.0;
				if (std::isfinite(max_v)) {
					for (uint32_t v = 0u; v < vocab; v++) {
						if (std::isfinite(row[v]))
							sum_exp += std::exp(static_cast<double>(
								row[v] - max_v));
					}
				}
				const double lse =
					(sum_exp > 0.0 && std::isfinite(max_v))
						? (static_cast<double>(max_v) + std::log(sum_exp))
						: 0.0;
				const float target_lp =
					(sum_exp > 0.0 && std::isfinite(row[target_id]))
						? static_cast<float>(
							  static_cast<double>(row[target_id]) - lse)
						: -std::numeric_limits<float>::infinity();

				out.target_ids.push_back(target_id);
				out.target_logprobs.push_back(target_lp);

				std::vector<int32_t> tids;
				std::vector<float> tlps;
				if (top_k > 0u && sum_exp > 0.0) {
					/* Maintain small sorted top-K list in O(V * K) without sorting full vocab. */
					struct Cand {
						int32_t id;
						float logit;
					};
					std::vector<Cand> best;
					best.reserve(top_k + 1u);
					for (uint32_t v = 0u; v < vocab; v++) {
						const float lv = row[v];
						if (!std::isfinite(lv))
							continue;
						if (best.size() < top_k || lv > best.back().logit) {
							Cand c{static_cast<int32_t>(v), lv};
							auto it = std::lower_bound(
								best.begin(), best.end(), c,
								[](const Cand &a, const Cand &b) {
									return (a.logit != b.logit)
								                       ? (a.logit >
								                          b.logit)
								                       : (a.id <
								                          b.id);
								});
							best.insert(it, c);
							if (best.size() > top_k)
								best.pop_back();
						}
					}
					tids.reserve(best.size());
					tlps.reserve(best.size());
					for (const auto &c : best) {
						tids.push_back(c.id);
						tlps.push_back(static_cast<float>(
							static_cast<double>(c.logit) - lse));
					}
				}
				out.top_ids.push_back(std::move(tids));
				out.top_logprobs.push_back(std::move(tlps));
			}
		}

		p += n;
	}

	if (rc == 0 && opts.on_progress)
		opts.on_progress(feed_len, feed_len, feed_len);
	eval.reset_slot0();
	eng_.refresh_kv_pool_stats();
	if (rc != 0)
		out = ScoreSequenceResult{};
	return rc;
}

int DualGpuEngine::score_sequence(const std::vector<int32_t> &all_tokens,
                                  const ScoreSequenceOptions &opts, ScoreSequenceResult &out,
                                  std::string *err)
{
	out = ScoreSequenceResult{};
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->score_sequence(all_tokens, opts, out, err);
}

int DualGpuEngine::ExecState::benchmark_prefill_chunk(const std::vector<int32_t> &tokens,
                                                      uint32_t chunk_size, MatmulPath matmul_path,
                                                      uint32_t warmup_runs, uint32_t timed_runs,
                                                      double &out_median_ms, std::string *err)
{
	out_median_ms = 0.0;
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (tokens.empty() || chunk_size == 0u || timed_runs == 0u) {
		set_err(err, "invalid benchmark_prefill_chunk parameters");
		return -EINVAL;
	}
	if (chunk_size > eng_.opts_.prefill_chunk) {
		set_err(err, "chunk_size exceeds engine prefill_chunk scratch capacity");
		return -EINVAL;
	}
	if (tokens.size() > eng_.opts_.context_len ||
	    tokens.size() > eng_.effective_kv_seq_limit()) {
		set_err(err, "benchmark_prefill_chunk token count exceeds context/KV capacity");
		return -ENOSPC;
	}

	const Slot0EvalTarget eval = resolve_slot0_eval_target(/*use_decode_backend=*/false);
	const MatmulPath orig_path = eng_.opts_.matmul_path;

	struct ScopedMatmulRestore {
		ComputeBackend *p;
		ComputeBackend *s;
		MatmulPath orig;
		~ScopedMatmulRestore()
		{
			if (p && p->bind_thread() == 0)
				(void)p->set_matmul_path(orig);
			if (s && s->bind_thread() == 0)
				(void)s->set_matmul_path(orig);
		}
	} restore{eng_.primary_.get(), eng_.secondary_.get(), orig_path};

	if (eng_.primary_) {
		int brc = eng_.primary_->bind_thread();
		if (brc != 0) {
			set_err(err, "primary bind_thread failed (" + std::to_string(brc) + ")");
			return brc;
		}
		const int mrc = eng_.primary_->set_matmul_path(matmul_path);
		if (mrc != 0) {
			set_err(err,
			        "primary set_matmul_path failed (" + std::to_string(mrc) + ")");
			return mrc;
		}
	}
	if (eng_.secondary_) {
		int brc = eng_.secondary_->bind_thread();
		if (brc != 0) {
			set_err(err, "secondary bind_thread failed (" + std::to_string(brc) + ")");
			return brc;
		}
		const int mrc = eng_.secondary_->set_matmul_path(matmul_path);
		if (mrc != 0) {
			set_err(err,
			        "secondary set_matmul_path failed (" + std::to_string(mrc) + ")");
			return mrc;
		}
	}

	auto reset_slot0 = [&]() {
		eval.reset_slot0();
		eng_.refresh_kv_pool_stats();
	};

	const uint64_t total_runs =
		static_cast<uint64_t>(warmup_runs) + static_cast<uint64_t>(timed_runs);
	const uint32_t feed_len = static_cast<uint32_t>(tokens.size());
	std::vector<double> samples_ms;
	samples_ms.reserve(timed_runs);

	int rc = 0;
	for (uint64_t r = 0u; r < total_runs && rc == 0; ++r) {
		reset_slot0();
		const auto t0 = std::chrono::steady_clock::now();
		for (uint32_t p = 0u; p < feed_len && rc == 0;) {
			const uint32_t n = std::min(chunk_size, feed_len - p);
			rc = reserve_slot0_or_grow(eval, p + n - 1u);
			if (rc == 0) {
				rc = run_score_chunk(tokens.data() + p, p, n, nullptr, nullptr, err,
				                     nullptr, /*last_token_only=*/true);
			}
			p += n;
		}
		if (rc == 0) {
			eng_.sync_backends();
			const auto t1 = std::chrono::steady_clock::now();
			const double ms =
				std::chrono::duration<double, std::milli>(t1 - t0).count();
			if (r >= warmup_runs)
				samples_ms.push_back(ms);
		}
	}
	reset_slot0();
	if (rc != 0)
		return rc;
	if (samples_ms.empty()) {
		set_err(err, "no timing samples collected");
		return -EIO;
	}
	std::sort(samples_ms.begin(), samples_ms.end());
	out_median_ms = samples_ms[samples_ms.size() / 2u];
	return 0;
}

int DualGpuEngine::ExecState::benchmark_verify_window(const std::vector<int32_t> &prefix_tokens,
                                                      uint32_t m_rows, uint32_t warmup_runs,
                                                      uint32_t timed_runs, double &out_median_ms,
                                                      std::string *err)
{
	out_median_ms = 0.0;
	if (has_work()) {
		set_err(err, "engine has active batch work");
		return -EBUSY;
	}
	if (topology_) {
		if (const int rb_rc = topology_->discard_lookahead(err); rb_rc != 0)
			return rb_rc;
	}
	if (m_rows == 0u || m_rows > eng_.opts_.prefill_chunk || timed_runs == 0u) {
		set_err(err, "invalid benchmark_verify_window parameters");
		return -EINVAL;
	}
	const uint64_t prefix_len64 = static_cast<uint64_t>(prefix_tokens.size());
	const uint64_t total_len64 = prefix_len64 + static_cast<uint64_t>(m_rows);
	if (total_len64 > static_cast<uint64_t>(eng_.opts_.context_len) ||
	    total_len64 > static_cast<uint64_t>(eng_.effective_kv_seq_limit())) {
		set_err(err, "benchmark_verify_window exceeds context/KV capacity");
		return -ENOSPC;
	}
	const uint32_t prefix_len = static_cast<uint32_t>(prefix_len64);
	const uint32_t total_len = static_cast<uint32_t>(total_len64);

	/* PrefillDecode / PrefillAccel verify & decode on secondary_ (decode_gpu). */
	const Slot0EvalTarget eval = resolve_slot0_eval_target(/*use_decode_backend=*/true);
	auto reset_slot0 = [&]() {
		eval.reset_slot0();
		eng_.refresh_kv_pool_stats();
	};

	reset_slot0();
	int rc = 0;
	const uint32_t pchunk = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	for (uint32_t p = 0u; p < prefix_len && rc == 0;) {
		const uint32_t n = std::min(pchunk, prefix_len - p);
		rc = reserve_slot0_or_grow(eval, p + n - 1u);
		if (rc == 0) {
			rc = run_score_chunk(prefix_tokens.data() + p, p, n, nullptr, nullptr, err,
			                     nullptr, /*last_token_only=*/true,
			                     /*use_decode_backend=*/true);
		}
		p += n;
	}
	if (rc == 0)
		rc = reserve_slot0_or_grow(eval, total_len - 1u);
	if (rc != 0) {
		reset_slot0();
		return rc;
	}

	const uint32_t vocab = std::max<uint32_t>(1u, eng_.cfg_.vocab_size);
	std::vector<int32_t> probe_ids(m_rows, 0);
	for (uint32_t i = 0u; i < m_rows; ++i)
		probe_ids[i] = static_cast<int32_t>((i + 1u) % vocab);
	std::vector<float> logits(static_cast<size_t>(m_rows) * vocab, 0.0f);

	const uint64_t total_runs =
		static_cast<uint64_t>(warmup_runs) + static_cast<uint64_t>(timed_runs);
	std::vector<double> samples_ms;
	samples_ms.reserve(timed_runs);

	for (uint64_t r = 0u; r < total_runs && rc == 0; ++r) {
		const auto t0 = std::chrono::steady_clock::now();
		rc = run_score_chunk(probe_ids.data(), prefix_len, m_rows, nullptr, logits.data(),
		                     err, nullptr, /*last_token_only=*/false,
		                     /*use_decode_backend=*/true);
		if (rc == 0) {
			eng_.sync_backends();
			const auto t1 = std::chrono::steady_clock::now();
			const double ms =
				std::chrono::duration<double, std::milli>(t1 - t0).count();
			if (r >= warmup_runs)
				samples_ms.push_back(ms);
		}
	}
	reset_slot0();
	if (rc != 0)
		return rc;
	if (samples_ms.empty()) {
		set_err(err, "no verify timing samples collected");
		return -EIO;
	}
	std::sort(samples_ms.begin(), samples_ms.end());
	out_median_ms = samples_ms[samples_ms.size() / 2u];
	return 0;
}

int DualGpuEngine::benchmark_prefill_chunk(const std::vector<int32_t> &tokens, uint32_t chunk_size,
                                           MatmulPath matmul_path, uint32_t warmup_runs,
                                           uint32_t timed_runs, double &out_median_ms,
                                           std::string *err)
{
	out_median_ms = 0.0;
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->benchmark_prefill_chunk(tokens, chunk_size, matmul_path, warmup_runs,
	                                      timed_runs, out_median_ms, err);
}

int DualGpuEngine::benchmark_verify_window(const std::vector<int32_t> &prefix_tokens,
                                           uint32_t m_rows, uint32_t warmup_runs,
                                           uint32_t timed_runs, double &out_median_ms,
                                           std::string *err)
{
	out_median_ms = 0.0;
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	return exec_->benchmark_verify_window(prefix_tokens, m_rows, warmup_runs, timed_runs,
	                                      out_median_ms, err);
}

} /* namespace cinder */
