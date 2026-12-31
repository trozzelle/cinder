/*
 * Cinder server: request queueing, wait loops, embed/rerank/exclusive dispatch.
 */
#include "server/internal/server_impl.h"
#include "base/keep_awake.h"
#include "base/log.h"
#include <algorithm>
#include <cerrno>
#include <poll.h>

namespace cinder
{
using namespace server_internal;

int CinderServer::enqueue_and_wait(int fd, const std::shared_ptr<PendingJob> &job,
                                   std::string &reject_msg)
{
	QueueAdmitStatus admit_status;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		admit_status =
			queue_.admit_or_reject_locked(job, make_queue_policy_locked(), reject_msg);
	}
	if (admit_status != QueueAdmitStatus::Admitted)
		return 503;
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	/*
	 * Wait for tokens and completion on the client's own HTTP handler thread,
	 * draining job->token_queue outside job->mu so worker_thread_ never blocks
	 * in ::send() on a slow or stalled client socket. Always wait for job->done
	 * even after cancellation/error so the worker releases the slot cleanly.
	 *
	 * A streaming request that is still queued or prefilling gets a keep-alive frame every
	 * ServerOptions::sse_keepalive_ms of silence, so proxies and client read timeouts see traffic; a failed
	 * write cancels the job. Prefill chunk events are handed to job->on_prefill (return_progress) here too.
	 */
	using Clock = std::chrono::steady_clock;
	const Clock::time_point queued_at = Clock::now();
	const auto keepalive = std::chrono::milliseconds(opts_.sse_keepalive_ms);
	const bool use_ka = opts_.sse_keepalive_ms > 0u && static_cast<bool>(job->on_keepalive);
	const auto poll_period = use_ka ? std::min(std::chrono::milliseconds(25), keepalive)
	                                : std::chrono::milliseconds(25);
	Clock::time_point last_write = queued_at;
	Clock::time_point first_token_at{};
	bool first_token = false;
	const bool capture_output = log::full_logging_enabled();
	std::string full_output;
	std::deque<QueuedToken> local_tokens;
	std::deque<PrefillEvent> local_events;
	for (;;) {
		bool is_done = false;
		{
			std::unique_lock<std::mutex> jlk(job->mu);
			if (job->token_queue.empty() && job->prefill_queue.empty() && !job->done) {
				job->cv.wait_for(jlk, poll_period, [&]() {
					return !job->token_queue.empty() ||
					       !job->prefill_queue.empty() || job->done;
				});
			}
			if (!job->token_queue.empty())
				local_tokens.swap(job->token_queue);
			if (!job->prefill_queue.empty())
				local_events.swap(job->prefill_queue);
			is_done = job->done;
		}

		if (!local_events.empty()) {
			try {
				for (const PrefillEvent &ev : local_events) {
					if (job->cancel_flag.load(std::memory_order_relaxed))
						break;
					if (!first_token && job->on_prefill) {
						job->on_prefill(ev, queued_at);
						last_write = Clock::now();
					}
				}
			} catch (...) {
				job->cancel_flag.store(true, std::memory_order_relaxed);
				queue_cv_.notify_one();
			}
			local_events.clear();
		}

		if (!local_tokens.empty()) {
			if (!first_token) {
				first_token = true;
				first_token_at = Clock::now();
			}
			try {
				for (const auto &tk : local_tokens) {
					if (job->cancel_flag.load(std::memory_order_relaxed))
						break;
					if (tk.is_logprob) {
						if (job->on_logprob)
							job->on_logprob(tk.id, tk.logprob);
					} else {
						if (capture_output &&
						    !(tk.id >= 0 &&
						      engine_.tokenizer().is_eos(tk.id))) {
							full_output.append(tk.piece);
						}
						if (job->on_token)
							job->on_token(tk.id, tk.piece);
					}
				}
			} catch (...) {
				job->cancel_flag.store(true, std::memory_order_relaxed);
				queue_cv_.notify_one();
			}
			local_tokens.clear();
		}

		if (is_done)
			break;

		if (use_ka && !first_token && !job->cancel_flag.load(std::memory_order_relaxed) &&
		    Clock::now() - last_write >= keepalive) {
			last_write = Clock::now();
			bool sent = false;
			try {
				sent = job->on_keepalive();
			} catch (...) {
			}
			if (!sent) {
				job->cancel_flag.store(true, std::memory_order_relaxed);
				queue_cv_.notify_one();
			}
		}

		if (!job->cancel_flag.load(std::memory_order_relaxed) &&
		    http::peer_disconnected(fd)) {
			job->cancel_flag.store(true, std::memory_order_relaxed);
			queue_cv_.notify_one();
		}
	}
	if (RequestLogContext *rl = find_req_log(fd)) {
		rl->has_inference_stats = true;
		if (rl->model.empty())
			rl->model = model_alias_;
		if (!rl->has_stream) {
			rl->has_stream = true;
			rl->stream = static_cast<bool>(job->on_keepalive);
		}
		rl->prompt_tokens = job->stats.prompt_tokens;
		rl->completion_tokens = job->stats.generated_tokens;
		rl->ttft_ms = first_token ? std::chrono::duration<double, std::milli>(
						    first_token_at - rl->t_start)
		                                    .count()
		                          : job->stats.prefill_ms;
		rl->tok_s = job->stats.decode_tok_s();
		if (job->rc == 0 && !job->stats.cancelled && rl->finish_reason.empty()) {
			rl->finish_reason =
				compute_finish_reason(job->req, job->stats, engine_.tokenizer());
		}
		if (capture_output && !full_output.empty())
			rl->output_payload = log::redact_secrets(full_output);
	}
	return 0;
}

int CinderServer::enqueue_and_wait_many(int fd, std::vector<std::shared_ptr<PendingJob>> &jobs,
                                        std::string &reject_msg,
                                        const std::function<bool()> &on_keepalive)
{
	reject_msg.clear();
	if (jobs.empty())
		return 0;
	if (jobs.size() == 1u) {
		if (on_keepalive && !jobs[0]->on_keepalive)
			jobs[0]->on_keepalive = on_keepalive;
		return enqueue_and_wait(fd, jobs[0], reject_msg);
	}

	auto wake = std::make_shared<MultiJobWake>();
	for (auto &j : jobs)
		j->multi_wake = wake;

	QueueAdmitStatus admit_status;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		admit_status = queue_.admit_or_reject_many_locked(jobs, make_queue_policy_locked(),
		                                                  reject_msg);
	}
	if (admit_status != QueueAdmitStatus::Admitted)
		return 503;
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_all();

	using Clock = std::chrono::steady_clock;
	const Clock::time_point queued_at = Clock::now();
	const auto keepalive = std::chrono::milliseconds(opts_.sse_keepalive_ms);
	const bool use_ka = opts_.sse_keepalive_ms > 0u && static_cast<bool>(on_keepalive);
	const auto poll_period = use_ka ? std::min(std::chrono::milliseconds(25), keepalive)
	                                : std::chrono::milliseconds(25);
	Clock::time_point last_write = queued_at;
	Clock::time_point first_token_at{};
	bool any_first_token = false;
	bool cancelled_all = false;
	const bool capture_output = log::full_logging_enabled();
	std::string full_output;
	std::deque<QueuedToken> local_tokens;
	std::deque<PrefillEvent> local_events;

	auto cancel_all = [&]() {
		if (cancelled_all)
			return;
		cancelled_all = true;
		for (auto &j : jobs)
			j->cancel_flag.store(true, std::memory_order_relaxed);
		queue_cv_.notify_all();
	};

	for (;;) {
		bool all_done = true;
		bool any_work = false;
		for (auto &j : jobs) {
			bool j_done = false;
			{
				std::lock_guard<std::mutex> jlk(j->mu);
				if (!j->token_queue.empty())
					local_tokens.swap(j->token_queue);
				if (!j->prefill_queue.empty())
					local_events.swap(j->prefill_queue);
				j_done = j->done;
			}
			if (!j_done)
				all_done = false;
			if (!local_events.empty()) {
				any_work = true;
				try {
					for (const PrefillEvent &ev : local_events) {
						if (j->cancel_flag.load(std::memory_order_relaxed))
							break;
						if (!any_first_token && j->on_prefill) {
							j->on_prefill(ev, queued_at);
							last_write = Clock::now();
						}
					}
				} catch (...) {
					cancel_all();
				}
				local_events.clear();
			}
			if (!local_tokens.empty()) {
				any_work = true;
				if (!any_first_token) {
					any_first_token = true;
					first_token_at = Clock::now();
				}
				try {
					for (const auto &tk : local_tokens) {
						if (j->cancel_flag.load(std::memory_order_relaxed))
							break;
						if (tk.is_logprob) {
							if (j->on_logprob)
								j->on_logprob(tk.id, tk.logprob);
						} else {
							if (capture_output &&
							    !(tk.id >= 0 &&
							      engine_.tokenizer().is_eos(tk.id))) {
								full_output.append(tk.piece);
							}
							if (j->on_token)
								j->on_token(tk.id, tk.piece);
						}
					}
				} catch (...) {
					cancel_all();
				}
				local_tokens.clear();
			}
		}

		if (all_done)
			break;

		if (use_ka && !any_first_token && !cancelled_all &&
		    Clock::now() - last_write >= keepalive) {
			last_write = Clock::now();
			bool sent = false;
			try {
				sent = on_keepalive();
			} catch (...) {
			}
			if (!sent)
				cancel_all();
		}

		if (!cancelled_all && http::peer_disconnected(fd))
			cancel_all();

		if (!any_work) {
			std::unique_lock<std::mutex> wlk(wake->mu);
			if (!wake->notified)
				wake->cv.wait_for(wlk, poll_period,
				                  [&]() { return wake->notified; });
			wake->notified = false;
		}
	}
	if (RequestLogContext *rl = find_req_log(fd)) {
		rl->has_inference_stats = true;
		if (rl->model.empty())
			rl->model = model_alias_;
		if (!rl->has_stream) {
			rl->has_stream = true;
			rl->stream = static_cast<bool>(on_keepalive);
		}
		rl->prompt_tokens = jobs[0]->stats.prompt_tokens;
		uint64_t comp_sum = 0u;
		for (const auto &jp : jobs)
			comp_sum += jp->stats.generated_tokens;
		rl->completion_tokens = comp_sum;
		rl->ttft_ms = any_first_token ? std::chrono::duration<double, std::milli>(
							first_token_at - rl->t_start)
		                                        .count()
		                              : jobs[0]->stats.prefill_ms;
		rl->tok_s = jobs[0]->stats.decode_tok_s();
		if (jobs[0]->rc == 0 && !jobs[0]->stats.cancelled && rl->finish_reason.empty()) {
			rl->finish_reason = compute_finish_reason(jobs[0]->req, jobs[0]->stats,
			                                          engine_.tokenizer());
		}
		if (capture_output && !full_output.empty())
			rl->output_payload = log::redact_secrets(full_output);
	}
	return 0;
}

int CinderServer::enqueue_embed_and_wait(int fd, const std::shared_ptr<EmbedJob> &job,
                                         std::string &reject_msg)
{
	QueueAdmitStatus admit_status;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		admit_status = embed_queue_.admit_or_reject_locked(job, make_queue_policy_locked(),
		                                                   reject_msg);
	}
	if (admit_status != QueueAdmitStatus::Admitted)
		return 503;
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	/* The worker thread computes; this client thread only waits, watching for a client that went away. */
	embed_queue_.wait_for_completion_with_disconnect(
		job, [fd]() { return http::peer_disconnected(fd); });
	return 0;
}

void CinderServer::run_embed_job(const std::shared_ptr<EmbedJob> &job)
{
	embedding_requests_total_.fetch_add(1u, std::memory_order_relaxed);
	/* The engine is idle while an embedding runs on slot 0: report the server busy for the whole job. */
	active_requests_.store(1u, std::memory_order_relaxed);
	int rc = 0;
	std::string err;
	uint64_t tokens = 0u;
	job->out.assign(job->inputs.size(), {});
	for (size_t i = 0u; i < job->inputs.size(); i++) {
		if (stop_requested_.load(std::memory_order_acquire)) {
			rc = -ECANCELED;
			err = "server shutting down";
			break;
		}
		if (job->cancel_flag.load(std::memory_order_relaxed)) {
			rc = -ECANCELED;
			err = "request cancelled";
			break;
		}
		std::string ierr;
		const std::vector<int32_t> *tids =
			(i < job->token_type_ids.size() && !job->token_type_ids[i].empty())
				? &job->token_type_ids[i]
				: nullptr;
		rc = engine_.embed_sequence(job->inputs[i], job->pool, job->l2_normalize,
		                            job->out[i], &ierr, tids);
		if (rc != 0) {
			err = ierr.empty() ? "embedding failed" : ierr;
			break;
		}
		tokens += job->inputs[i].size();
	}
	if (rc == 0)
		prompt_tokens_total_.fetch_add(tokens, std::memory_order_relaxed);
	/* Idle again before the client is released: a status poll right after the response must not see a stale 1. */
	active_requests_.store(0u, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(job->mu);
		job->rc = rc;
		job->err = err;
		job->done = true;
	}
	job->cv.notify_all();
}

int CinderServer::enqueue_rerank_and_wait(int fd, const std::shared_ptr<RerankJob> &job,
                                          std::string &reject_msg)
{
	QueueAdmitStatus admit_status;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		admit_status = rerank_queue_.admit_or_reject_locked(job, make_queue_policy_locked(),
		                                                    reject_msg);
	}
	if (admit_status != QueueAdmitStatus::Admitted)
		return 503;
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	rerank_queue_.wait_for_completion_with_disconnect(
		job, [fd]() { return http::peer_disconnected(fd); });
	return 0;
}

void CinderServer::run_rerank_job(const std::shared_ptr<RerankJob> &job)
{
	rerank_requests_total_.fetch_add(1u, std::memory_order_relaxed);
	active_requests_.store(1u, std::memory_order_relaxed);
	int rc = 0;
	std::string err;
	if (stop_requested_.load(std::memory_order_acquire)) {
		rc = -ECANCELED;
		err = "server shutting down";
	} else if (job->cancel_flag.load(std::memory_order_relaxed)) {
		rc = -ECANCELED;
		err = "request cancelled";
	} else {
		RerankOptions ro = job->opts;
		ro.cancel_flag = &job->cancel_flag;
		rc = engine_.rerank_documents(job->query, job->documents, ro, job->out, &err);
	}
	if (rc == 0)
		prompt_tokens_total_.fetch_add(job->out.prompt_tokens, std::memory_order_relaxed);
	active_requests_.store(0u, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(job->mu);
		job->rc = rc;
		job->err = err;
		job->done = true;
	}
	job->cv.notify_all();
}

int CinderServer::run_exclusive_engine_task(std::function<int(DualGpuEngine &, std::string *)> fn,
                                            std::atomic<bool> *cancel_flag, std::string *err,
                                            bool arm_watchdog)
{
	if (!fn) {
		if (err)
			*err = "null exclusive task";
		return -EINVAL;
	}
	if (stop_requested_.load(std::memory_order_acquire) ||
	    phase_.load(std::memory_order_acquire) != Phase::Ready) {
		if (err)
			*err = "server not ready";
		return -ECANCELED;
	}
	if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
		if (err)
			*err = "task cancelled";
		return -ECANCELED;
	}

	auto task = std::make_shared<ExclusiveTask>();
	task->fn = std::move(fn);
	task->external_cancel = cancel_flag;
	task->arm_watchdog = arm_watchdog;
	{
		std::string reject_msg;
		QueueAdmitStatus admit_status;
		{
			std::lock_guard<std::mutex> lk(queue_mu_);
			ServeQueuePolicy policy =
				make_queue_policy_locked("server busy: lookup queue full",
			                                 "server paused for background scope job");
			if (!stop_requested_.load(std::memory_order_acquire))
				policy.not_ready_msg = "server not ready";
			admit_status =
				exclusive_queue_.admit_or_reject_locked(task, policy, reject_msg);
		}
		if (admit_status != QueueAdmitStatus::Admitted) {
			if (err)
				*err = reject_msg;
			return admit_status == QueueAdmitStatus::NotReady ? -ECANCELED : -EBUSY;
		}
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	std::unique_lock<std::mutex> tlk(task->mu);
	while (!task->done) {
		if (stop_requested_.load(std::memory_order_acquire) ||
		    (cancel_flag && cancel_flag->load(std::memory_order_relaxed))) {
			queue_cv_.notify_one();
		}
		task->cv.wait_for(tlk, std::chrono::milliseconds(50));
	}
	if (err && !task->err.empty())
		*err = task->err;
	return task->rc;
}

int CinderServer::run_exclusive_lease_task(const std::string &pause_reason,
                                           std::function<int(DualGpuEngine &, std::string *)> fn,
                                           std::atomic<bool> *cancel_flag, std::string *err)
{
	if (!fn) {
		if (err)
			*err = "null exclusive lease task";
		return -EINVAL;
	}
	if (stop_requested_.load(std::memory_order_acquire) ||
	    phase_.load(std::memory_order_acquire) != Phase::Ready) {
		if (err)
			*err = "server not ready";
		return -ECANCELED;
	}
	if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
		if (err)
			*err = "task cancelled";
		return -ECANCELED;
	}

	struct LeaseGuard {
		CinderServer *srv = nullptr;
		~LeaseGuard()
		{
			if (!srv)
				return;
			{
				std::lock_guard<std::mutex> lk(srv->queue_mu_);
				srv->exclusive_lease_active_ = false;
				srv->exclusive_pause_reason_.clear();
			}
			srv->queue_cv_.notify_all();
		}
	};

	auto task = std::make_shared<ExclusiveTask>();
	task->fn = std::move(fn);
	task->external_cancel = cancel_flag;

	LeaseGuard lease_guard;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		if (stop_requested_.load(std::memory_order_acquire) ||
		    phase_.load(std::memory_order_acquire) != Phase::Ready) {
			if (err)
				*err = "server shutting down";
			return -ECANCELED;
		}
		if (exclusive_lease_active_) {
			if (err)
				*err = "server busy: another exclusive scope lease is already "
				       "active";
			return -EBUSY;
		}
		exclusive_lease_active_ = true;
		exclusive_pause_reason_ = pause_reason.empty()
		                                  ? "server is paused for an exclusive scope job"
		                                  : pause_reason;
		lease_guard.srv = this;
		exclusive_lease_task_ = task;
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	std::unique_lock<std::mutex> tlk(task->mu);
	while (!task->done) {
		if (stop_requested_.load(std::memory_order_acquire) ||
		    (cancel_flag && cancel_flag->load(std::memory_order_relaxed))) {
			queue_cv_.notify_one();
		}
		task->cv.wait_for(tlk, std::chrono::milliseconds(20));
	}
	if (err && !task->err.empty())
		*err = task->err;
	return task->rc;
}

int CinderServer::run_internal_generate(const GenerateRequest &req, std::string &text_out,
                                        std::string *err)
{
	text_out.clear();
	if (stop_requested_.load(std::memory_order_acquire) ||
	    phase_.load(std::memory_order_acquire) != Phase::Ready) {
		if (err)
			*err = "server not ready";
		return -ECANCELED;
	}
	if (req.cancel_flag && req.cancel_flag->load(std::memory_order_relaxed)) {
		if (err)
			*err = "generation cancelled";
		return -ECANCELED;
	}
	if (req.prompt_ids.empty()) {
		if (err)
			*err = "empty prompt";
		return -EINVAL;
	}

	auto job = std::make_shared<PendingJob>();
	job->req = req;
	job->req.cancel_flag = &job->cancel_flag;

	{
		std::string reject_msg;
		QueueAdmitStatus admit_status;
		{
			std::lock_guard<std::mutex> lk(queue_mu_);
			ServeQueuePolicy policy = make_queue_policy_locked();
			policy.max_queue = SIZE_MAX;
			admit_status = queue_.admit_or_reject_locked(job, policy, reject_msg);
		}
		if (admit_status != QueueAdmitStatus::Admitted) {
			if (err)
				*err = reject_msg;
			return admit_status == QueueAdmitStatus::NotReady ? -ECANCELED : -EBUSY;
		}
	}
	const ActiveKeepAwake::Lease keep_awake_lease_ = keep_awake_lease();
	queue_cv_.notify_one();

	std::deque<QueuedToken> local_tokens;
	for (;;) {
		if (stop_requested_.load(std::memory_order_acquire) ||
		    (req.cancel_flag && req.cancel_flag->load(std::memory_order_relaxed))) {
			if (!job->cancel_flag.exchange(true, std::memory_order_relaxed))
				queue_cv_.notify_one();
		}

		bool is_done = false;
		{
			std::unique_lock<std::mutex> jlk(job->mu);
			if (job->token_queue.empty() && !job->done) {
				job->cv.wait_for(jlk, std::chrono::milliseconds(20), [&]() {
					return !job->token_queue.empty() || job->done;
				});
			}
			if (!job->token_queue.empty())
				local_tokens.swap(job->token_queue);
			is_done = job->done;
		}

		for (const auto &tk : local_tokens) {
			if (tk.is_logprob)
				continue;
			if (tk.id < 0 || !engine_.tokenizer().is_eos(tk.id))
				text_out.append(tk.piece);
		}
		local_tokens.clear();
		if (is_done)
			break;
	}

	if (job->rc != 0) {
		if (err && !job->err.empty())
			*err = job->err;
		return job->rc;
	}
	const bool caller_cancelled =
		stop_requested_.load(std::memory_order_acquire) ||
		(req.cancel_flag && req.cancel_flag->load(std::memory_order_relaxed));
	if (job->stats.cancelled || caller_cancelled) {
		if (err)
			*err = "generation cancelled";
		return -ECANCELED;
	}
	if (job->cancel_flag.load(std::memory_order_relaxed)) {
		if (err)
			*err = "internal generation token queue overflow";
		return -EIO;
	}
	return 0;
}

void CinderServer::execute_exclusive_task(const std::shared_ptr<ExclusiveTask> &task)
{
	active_requests_.store(1u, std::memory_order_relaxed);
	int rc = 0;
	std::string err;
	if (stop_requested_.load(std::memory_order_acquire)) {
		rc = -ECANCELED;
		err = "server shutting down";
	} else if (task->is_cancelled()) {
		rc = -ECANCELED;
		err = "task cancelled";
	} else {
		rc = task->fn(engine_, &err);
	}
	active_requests_.store(0u, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(task->mu);
		task->rc = rc;
		task->err = std::move(err);
		task->done = true;
	}
	task->cv.notify_all();
}

} /* namespace cinder */
