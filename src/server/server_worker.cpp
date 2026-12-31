/*
 * Cinder server: background worker loop and queue scheduling policy.
 */
#include "server/internal/server_impl.h"
#include "modalities/vision/vision_preprocess.h"
#include <algorithm>

namespace cinder
{
using namespace server_internal;

ServeQueuePolicy CinderServer::make_queue_policy_locked(std::string full_msg,
                                                        std::string paused_msg) const
{
	ServeQueuePolicy p;
	p.ready = !stop_requested_.load(std::memory_order_acquire) &&
	          phase_.load(std::memory_order_acquire) == Phase::Ready;
	p.exclusive_paused = exclusive_lease_active_;
	p.pause_reason = exclusive_pause_reason_;
	p.max_queue = opts_.max_queue;
	p.paused_msg = std::move(paused_msg);
	p.full_msg = std::move(full_msg);
	return p;
}

void CinderServer::record_job_metrics(const RunStats &st, uint64_t dur_us)
{
	prompt_tokens_total_.fetch_add(st.prompt_tokens, std::memory_order_relaxed);
	output_tokens_total_.fetch_add(st.generated_tokens, std::memory_order_relaxed);
	request_duration_us_total_.fetch_add(dur_us, std::memory_order_relaxed);
	spec_drafted_total_.fetch_add(st.spec_drafted, std::memory_order_relaxed);
	spec_accepted_total_.fetch_add(st.spec_accepted, std::memory_order_relaxed);
}

void CinderServer::worker_loop()
{
	std::string err;
	const int rc = init_engine_and_scope(&err);
	if (rc == 0)
		touch_activity(); /* the idle clock starts when the model is ready, not when it began loading */
	finish_engine_load(rc, err);
	if (rc != 0)
		return;

	static constexpr size_t kMaxPendingTokens = 4096u;
	auto make_queued_on_token =
		[this](const std::shared_ptr<PendingJob> &job) -> TokenCallback {
		return [this, job](int32_t tok_id, const std::string &piece) {
			gpu_watchdog_.heartbeat();
			if (job->cancel_flag.load(std::memory_order_relaxed) ||
			    (job->req.cancel_flag &&
			     job->req.cancel_flag->load(std::memory_order_relaxed)))
				return;
			{
				std::lock_guard<std::mutex> jlk(job->mu);
				/* A request with logprobs queues up to two entries (logprob + text) per token. */
				const size_t cap = job->req.include_logprobs
				                           ? 2u * kMaxPendingTokens
				                           : kMaxPendingTokens;
				if (job->token_queue.size() >= cap) {
					job->cancel_flag.store(true, std::memory_order_relaxed);
				} else {
					QueuedToken qt;
					qt.id = tok_id;
					qt.piece = piece;
					job->token_queue.push_back(std::move(qt));
				}
			}
			job->notify_waiters();
		};
	};
	/* Logprob entries ride the same ordered queue so the HTTP thread sees each one before its text. */
	auto make_queued_on_logprob =
		[](const std::shared_ptr<PendingJob> &job) -> TokenLogprobCallback {
		return [job](int32_t tok_id, const TokenLogprob &lp) {
			if (job->cancel_flag.load(std::memory_order_relaxed) ||
			    (job->req.cancel_flag &&
			     job->req.cancel_flag->load(std::memory_order_relaxed)))
				return;
			{
				std::lock_guard<std::mutex> jlk(job->mu);
				if (job->token_queue.size() >= 2u * kMaxPendingTokens) {
					job->cancel_flag.store(true, std::memory_order_relaxed);
				} else {
					QueuedToken qt;
					qt.id = tok_id;
					qt.is_logprob = true;
					qt.logprob = lp;
					job->token_queue.push_back(std::move(qt));
				}
			}
			job->notify_waiters();
		};
	};

	const auto is_dedicated_audio = [&]() -> bool {
		return audio_capable_.load(std::memory_order_acquire) ||
		       tts_capable_.load(std::memory_order_acquire);
	};
	uint32_t max_slots =
		is_dedicated_audio() ? 1u : std::max<uint32_t>(1u, engine_.max_batch_slots());
	bool more_work = false;
	bool generation_turn =
		false; /* an embedding just ran: admit waiting generation before the next one */
	uint32_t aux_rr = 0u; /* round-robin across embed_queue_, rerank_queue_, exclusive_queue_ */
	for (;;) {
		const bool is_audio = audio_capable_.load(std::memory_order_acquire);
		const bool is_tts = tts_capable_.load(std::memory_order_acquire);
		const bool is_dedicated = is_audio || is_tts;
		std::deque<std::shared_ptr<PendingJob>> newly_queued;
		std::deque<std::shared_ptr<PendingJob>> cancelled_queued;
		std::deque<std::shared_ptr<EmbedJob>> cancelled_embeds;
		std::shared_ptr<EmbedJob> embed_job;
		std::deque<std::shared_ptr<RerankJob>> cancelled_reranks;
		std::shared_ptr<RerankJob> rerank_job;
		std::deque<std::shared_ptr<AudioJob>> cancelled_audio;
		std::shared_ptr<AudioJob> audio_job;
		std::deque<std::shared_ptr<TtsJob>> cancelled_tts;
		std::shared_ptr<TtsJob> tts_job;
		std::deque<std::shared_ptr<ExclusiveTask>> cancelled_exclusive;
		std::shared_ptr<ExclusiveTask> exclusive_task;
		bool exclusive_is_lease = false;
		bool has_external_waiters = false;
		bool release_engine = false;
		const BatchRuntimeStatus bstat =
			is_dedicated ? BatchRuntimeStatus{} : engine_.batch_status();
		const uint32_t cur_active = bstat.active_slots;
		const bool engine_idle =
			!more_work && cur_active == 0u && bstat.pending_slots == 0u;
		uint32_t free_slots = 0u;
		if (!is_dedicated && bstat.pending_slots == 0u && max_slots > cur_active)
			free_slots = max_slots - cur_active;
		{
			std::unique_lock<std::mutex> lk(queue_mu_);
			/* keep_alive: 0 asked for an unload that nothing blocks right now (a held lease or running scope job
			 * makes the worker poll instead of spinning). */
			const auto unload_due = [&]() {
				return phase_.load(std::memory_order_acquire) != Phase::Degraded &&
				       idle_override_mode_ == IdleOverrideMode::UnloadWhenIdle &&
				       engine_idle && engine_leases_ == 0u &&
				       lease_waiters_ == 0u && !exclusive_lease_active_ &&
				       !(scope_server_ && scope_server_->has_active_job());
			};
			if (!more_work && queue_.empty_locked() && embed_queue_.empty_locked() &&
			    rerank_queue_.empty_locked() && audio_queue_.empty_locked() &&
			    tts_queue_.empty_locked() && exclusive_queue_.empty_locked() &&
			    !exclusive_lease_task_ && !release_requested_ && !unload_due() &&
			    !stop_requested_.load(std::memory_order_acquire)) {
				const auto woken = [&]() {
					return stop_requested_.load(std::memory_order_acquire) ||
					       !queue_.empty_locked() ||
					       !embed_queue_.empty_locked() ||
					       !rerank_queue_.empty_locked() ||
					       !audio_queue_.empty_locked() ||
					       !tts_queue_.empty_locked() ||
					       !exclusive_queue_.empty_locked() ||
					       exclusive_lease_task_ != nullptr ||
					       release_requested_ || unload_due();
				};
				int64_t limit_ns = 0;
				bool timed = false;
				switch (idle_override_mode_) {
				case IdleOverrideMode::DurationSec:
					limit_ns = static_cast<int64_t>(idle_override_sec_) *
					           1000000000ll;
					timed = true;
					break;
				case IdleOverrideMode::Default:
					limit_ns = static_cast<int64_t>(opts_.idle_release_sec) *
					           1000000000ll;
					timed = opts_.idle_release_sec > 0u;
					break;
				case IdleOverrideMode::
					UnloadWhenIdle: /* due now, but a lease still blocks it: poll */
					timed = true;
					break;
				case IdleOverrideMode::Indefinite:
					break;
				}
				/* A degraded server never unloads on idle; wait cleanly without periodic wakeups. */
				if (phase_.load(std::memory_order_acquire) == Phase::Degraded)
					timed = false;
				if (timed) {
					/* Wake when the idle limit is reached, and at least every 500 ms; once it is overdue (a
					 * request thread still holds the engine) check again every 100 ms. */
					const int64_t due_ns =
						last_activity_ns_.load(std::memory_order_relaxed) +
						limit_ns - steady_now_ns();
					const int64_t nap_ns =
						(due_ns > 0)
							? std::min<int64_t>(due_ns, 500000000ll)
							: 100000000ll;
					(void)queue_cv_.wait_for(
						lk, std::chrono::nanoseconds(nap_ns), woken);
				} else {
					queue_cv_.wait(lk, woken);
				}
			}
			if (stop_requested_.load(std::memory_order_acquire)) {
				if (!is_dedicated)
					engine_.cancel_all_batch_requests();
				cancelled_queued = queue_.drain_all_locked();
				cancelled_embeds = embed_queue_.drain_all_locked();
				cancelled_reranks = rerank_queue_.drain_all_locked();
				cancelled_audio = audio_queue_.drain_all_locked();
				cancelled_tts = tts_queue_.drain_all_locked();
				cancelled_exclusive = exclusive_queue_.drain_all_locked();
				if (exclusive_lease_task_)
					cancelled_exclusive.push_back(
						std::move(exclusive_lease_task_));
			} else {
				/* Sweep cancelled jobs directly from queues so disconnected
				 * queued clients never stall holding sockets or queue slots. */
				cancelled_queued = queue_.sweep_cancelled_locked();
				cancelled_embeds = embed_queue_.sweep_cancelled_locked();
				cancelled_reranks = rerank_queue_.sweep_cancelled_locked();
				cancelled_audio = audio_queue_.sweep_cancelled_locked();
				if (is_audio && engine_idle && !audio_queue_.empty_locked())
					audio_job = audio_queue_.pop_front_locked();
				cancelled_tts = tts_queue_.sweep_cancelled_locked();
				if (is_tts && engine_idle && !tts_queue_.empty_locked())
					tts_job = tts_queue_.pop_front_locked();
				cancelled_exclusive = exclusive_queue_.sweep_cancelled_locked();
				if (exclusive_lease_task_ && exclusive_lease_task_->is_cancelled())
					cancelled_exclusive.push_back(
						std::move(exclusive_lease_task_));
				/* An exclusive lease drains queued generation/embedding/lookup rounds, then holds the engine. */
				if (exclusive_lease_task_ && queue_.empty_locked() &&
				    embed_queue_.empty_locked() && rerank_queue_.empty_locked() &&
				    exclusive_queue_.empty_locked()) {
					free_slots = 0u;
					if (engine_idle) {
						exclusive_task = std::move(exclusive_lease_task_);
						exclusive_is_lease = true;
					}
				} else if ((!embed_queue_.empty_locked() ||
				            !rerank_queue_.empty_locked() ||
				            !exclusive_queue_.empty_locked()) &&
				           !generation_turn) {
					/* Embeddings and rerank batches need the engine to themselves: admit nothing new while
					 * one waits, and run it as soon as active generation slots drain. After each round the
					 * next turn belongs to generation, so chat requests cannot be starved. */
					free_slots = 0u;
					if (engine_idle) {
						for (uint32_t step = 0u; step < 3u; step++) {
							const uint32_t qidx = (aux_rr + step) % 3u;
							if (qidx == 0u &&
							    !embed_queue_.empty_locked()) {
								embed_job =
									embed_queue_
										.pop_front_locked();
								aux_rr = 1u;
								break;
							}
							if (qidx == 1u &&
							    !rerank_queue_.empty_locked()) {
								rerank_job =
									rerank_queue_
										.pop_front_locked();
								aux_rr = 2u;
								break;
							}
							if (qidx == 2u &&
							    !exclusive_queue_.empty_locked()) {
								exclusive_task =
									exclusive_queue_
										.pop_front_locked();
								aux_rr = 0u;
								break;
							}
						}
					}
				}
				/* Pop at most free_slots jobs so excess waiting requests stay
				 * in queue_, preserving --max-queue 503 backpressure and accurate
				 * queued_requests telemetry. */
				while (newly_queued.size() < free_slots && !queue_.empty_locked())
					newly_queued.push_back(queue_.pop_front_locked());
				has_external_waiters = !queue_.empty_locked();
				release_engine = begin_engine_release_locked(
					engine_idle && newly_queued.empty() && !embed_job &&
					!rerank_job && !audio_job && !tts_job && !exclusive_task);
			}
		}

		const bool stopping = stop_requested_.load(std::memory_order_acquire);
		const char *req_msg =
			stopping ? "server shutting down" : "request cancelled while queued";
		const char *task_msg =
			stopping ? "server shutting down" : "task cancelled while queued";
		ServeJobQueue<PendingJob>::fail_drained(cancelled_queued, req_msg);
		ServeJobQueue<EmbedJob>::fail_drained(cancelled_embeds, req_msg);
		ServeJobQueue<RerankJob>::fail_drained(cancelled_reranks, req_msg);
		ServeJobQueue<AudioJob>::fail_drained(cancelled_audio, req_msg);
		ServeJobQueue<TtsJob>::fail_drained(cancelled_tts, req_msg);
		ServeJobQueue<ExclusiveTask>::fail_drained(cancelled_exclusive, task_msg);
		if (audio_job) {
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "audio");
				run_audio_job(audio_job);
			}
			touch_activity();
			continue;
		}
		if (tts_job) {
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "tts");
				run_tts_job(tts_job);
			}
			touch_activity();
			continue;
		}
		if (embed_job) {
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "embed");
				run_embed_job(embed_job);
			}
			touch_activity();
			generation_turn = true;
			continue;
		}
		if (rerank_job) {
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "rerank");
				run_rerank_job(rerank_job);
			}
			touch_activity();
			generation_turn = true;
			continue;
		}
		if (exclusive_task) {
			if (exclusive_is_lease || !exclusive_task->arm_watchdog) {
				/* Background scope lease jobs and multi-pass scope lookups legitimately run
				 * outside step_batch without per-token heartbeats; leave them unarmed so they
				 * are not falsely treated as a wedged inference dispatch. */
				execute_exclusive_task(exclusive_task);
			} else {
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "exclusive");
				execute_exclusive_task(exclusive_task);
			}
			touch_activity();
			generation_turn = true;
			continue;
		}
		generation_turn = false;

		if (release_engine) {
			/* Idle for long enough, or asked to: free the engine's memory and sleep until a request needs it. */
			unload_engine_to_dormant();
			if (!wake_engine())
				break;
			max_slots = is_dedicated_audio()
			                    ? 1u
			                    : std::max<uint32_t>(1u, engine_.max_batch_slots());
			continue;
		}

		uint32_t submitted = 0u;
		for (auto &job : newly_queued) {
			requests_total_.fetch_add(1u, std::memory_order_relaxed);
			if (job->req.constraint)
				constrained_requests_total_.fetch_add(1u,
				                                      std::memory_order_relaxed);
			const auto t0 = std::chrono::steady_clock::now();
			BatchSubmitItem bitem{};
			/* Raw pixels are only read by the scheduler; hand them over instead of copying. */
			std::vector<DecodedImage> job_images = std::move(job->req.images);
			bitem.req = job->req;
			bitem.req.images = std::move(job_images);
			bitem.on_token = make_queued_on_token(job);
			if (job->req.include_logprobs)
				bitem.on_logprob = make_queued_on_logprob(job);
			bitem.on_scope_prefill = job->on_scope_prefill;
			bitem.on_scope_token = job->on_scope_token;
			bitem.on_prefill_progress = [this, job](uint32_t processed, uint32_t total,
			                                        uint32_t cached) {
				gpu_watchdog_
					.heartbeat(); /* every prefill chunk proves the GPU is still making progress */
				if (total == 0u || !job->on_prefill)
					return;
				{
					std::lock_guard<std::mutex> jlk(job->mu);
					job->prefill_queue.push_back(
						{processed, total, cached,
					         std::chrono::steady_clock::now()});
				}
				job->notify_waiters();
			};
			bitem.on_done = [this, job, t0](int jrc, const RunStats &st,
			                                const std::string &jerr) {
				const auto t1 = std::chrono::steady_clock::now();
				const uint64_t dur_us = static_cast<uint64_t>(
					std::chrono::duration_cast<std::chrono::microseconds>(t1 -
				                                                              t0)
						.count());
				record_job_metrics(st, dur_us);
				/* Refresh active_requests_ before releasing the client so an
				 * immediate /v1/status or /metrics poll does not see a stale count. */
				active_requests_.store(engine_.batch_status().active_slots,
				                       std::memory_order_release);
				{
					std::lock_guard<std::mutex> jlk(job->mu);
					job->stats = st;
					job->rc = jrc;
					job->err = jerr;
					job->done = true;
				}
				job->notify_waiters();
			};
			int src = 0;
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "submit_batch");
				src = engine_.submit_batch_request(std::move(bitem));
			}
			if (src != 0) {
				{
					std::lock_guard<std::mutex> jlk(job->mu);
					job->rc = src;
					job->err = "failed to submit batch request";
					job->done = true;
				}
				job->notify_waiters();
			} else {
				submitted++;
				more_work = true;
			}
		}

		if (more_work) {
			active_requests_.store(
				std::min<uint64_t>(max_slots,
			                           static_cast<uint64_t>(cur_active) + submitted),
				std::memory_order_relaxed);
			std::string berr;
			{
				GpuWatchdog::DispatchScope wd(&gpu_watchdog_, "step_batch");
				more_work = engine_.step_batch(&berr, has_external_waiters);
			}
			active_requests_.store(engine_.batch_status().active_slots,
			                       std::memory_order_relaxed);
			touch_activity();
		} else if (stop_requested_.load(std::memory_order_acquire)) {
			break;
		}
	}
	active_requests_.store(0u, std::memory_order_relaxed);
}

} /* namespace cinder */
