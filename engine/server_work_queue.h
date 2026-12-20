/*
 * Cinder: engine/server_work_queue.h
 *
 * Shared zero-socket, zero-GPU job base and queue lifecycle helper for
 * CinderServer: bounded admission with exclusive-pause rejection, cancel-sweep
 * removal, atomic fail-drain, and 25 ms peer-disconnect completion waits.
 */
#ifndef CINDER_ENGINE_SERVER_WORK_QUEUE_H
#define CINDER_ENGINE_SERVER_WORK_QUEUE_H

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{

struct QueuedJobBase {
	std::atomic<bool> cancel_flag{false};
	std::mutex mu;
	std::condition_variable cv;
	bool done = false;
	int rc = 0;
	std::string err;

	virtual ~QueuedJobBase() = default;

	virtual void notify_waiters()
	{
		cv.notify_all();
	}

	virtual bool is_cancelled() const
	{
		return cancel_flag.load(std::memory_order_relaxed);
	}

	virtual void on_fail_locked() {}
};

struct ServeQueuePolicy {
	bool ready = true;
	bool exclusive_paused = false;
	std::string pause_reason;
	size_t max_queue = 16u;
	std::string not_ready_msg = "server shutting down";
	std::string paused_msg = "server is paused for an exclusive scope job";
	std::string full_msg = "inference queue full";
	std::string oversized_batch_msg = "requested n exceeds server --max-queue";
};

enum class QueueAdmitStatus : uint8_t {
	Admitted = 0,
	NotReady = 1,
	Paused = 2,
	QueueFull = 3,
};

template <class JobT> class ServeJobQueue
{
public:
	ServeJobQueue() : mu_(&own_mu_), cv_(&own_cv_) {}
	ServeJobQueue(std::mutex &mu, std::condition_variable &cv) : mu_(&mu), cv_(&cv) {}

	ServeJobQueue(const ServeJobQueue &) = delete;
	ServeJobQueue &operator=(const ServeJobQueue &) = delete;

	QueueAdmitStatus admit_or_reject_locked(const std::shared_ptr<JobT> &job,
	                                        const ServeQueuePolicy &policy,
	                                        std::string &reject_msg)
	{
		reject_msg.clear();
		if (!policy.ready) {
			reject_msg = policy.not_ready_msg;
			return QueueAdmitStatus::NotReady;
		}
		if (policy.exclusive_paused) {
			reject_msg = policy.pause_reason.empty() ? policy.paused_msg
			                                         : policy.pause_reason;
			return QueueAdmitStatus::Paused;
		}
		if (items_.size() >= policy.max_queue) {
			reject_msg = policy.full_msg;
			return QueueAdmitStatus::QueueFull;
		}
		items_.push_back(job);
		return QueueAdmitStatus::Admitted;
	}

	QueueAdmitStatus admit_or_reject(const std::shared_ptr<JobT> &job,
	                                 const ServeQueuePolicy &policy, std::string &reject_msg)
	{
		QueueAdmitStatus status;
		{
			std::lock_guard<std::mutex> lk(*mu_);
			status = admit_or_reject_locked(job, policy, reject_msg);
		}
		if (status == QueueAdmitStatus::Admitted)
			cv_->notify_one();
		return status;
	}

	QueueAdmitStatus admit_or_reject_many_locked(const std::vector<std::shared_ptr<JobT>> &jobs,
	                                             const ServeQueuePolicy &policy,
	                                             std::string &reject_msg)
	{
		reject_msg.clear();
		if (!policy.ready) {
			reject_msg = policy.not_ready_msg;
			return QueueAdmitStatus::NotReady;
		}
		if (policy.exclusive_paused) {
			reject_msg = policy.pause_reason.empty() ? policy.paused_msg
			                                         : policy.pause_reason;
			return QueueAdmitStatus::Paused;
		}
		if (items_.size() + jobs.size() > policy.max_queue) {
			reject_msg = jobs.size() > policy.max_queue ? policy.oversized_batch_msg
			                                            : policy.full_msg;
			return QueueAdmitStatus::QueueFull;
		}
		for (const auto &j : jobs)
			items_.push_back(j);
		return QueueAdmitStatus::Admitted;
	}

	QueueAdmitStatus admit_or_reject_many(const std::vector<std::shared_ptr<JobT>> &jobs,
	                                      const ServeQueuePolicy &policy,
	                                      std::string &reject_msg)
	{
		QueueAdmitStatus status;
		{
			std::lock_guard<std::mutex> lk(*mu_);
			status = admit_or_reject_many_locked(jobs, policy, reject_msg);
		}
		if (status == QueueAdmitStatus::Admitted)
			cv_->notify_all();
		return status;
	}

	void push_back_locked(std::shared_ptr<JobT> job)
	{
		items_.push_back(std::move(job));
	}

	bool empty_locked() const
	{
		return items_.empty();
	}
	size_t size_locked() const
	{
		return items_.size();
	}

	std::shared_ptr<JobT> pop_front_locked()
	{
		std::shared_ptr<JobT> front = std::move(items_.front());
		items_.pop_front();
		return front;
	}

	std::deque<std::shared_ptr<JobT>> sweep_cancelled_locked()
	{
		std::deque<std::shared_ptr<JobT>> cancelled;
		for (auto it = items_.begin(); it != items_.end();) {
			if ((*it)->is_cancelled()) {
				cancelled.push_back(std::move(*it));
				it = items_.erase(it);
			} else {
				++it;
			}
		}
		return cancelled;
	}

	size_t sweep_cancelled(const char *err_msg = "request cancelled while queued")
	{
		std::deque<std::shared_ptr<JobT>> cancelled;
		{
			std::lock_guard<std::mutex> lk(*mu_);
			cancelled = sweep_cancelled_locked();
		}
		const size_t n = cancelled.size();
		fail_drained(cancelled, err_msg);
		return n;
	}

	std::deque<std::shared_ptr<JobT>> drain_all_locked()
	{
		std::deque<std::shared_ptr<JobT>> drained;
		drained.swap(items_);
		return drained;
	}

	static void fail_drained(std::deque<std::shared_ptr<JobT>> &drained,
	                         const char *err_msg = nullptr)
	{
		for (auto &j : drained) {
			{
				std::lock_guard<std::mutex> jlk(j->mu);
				j->on_fail_locked();
				j->rc = -ECANCELED;
				j->err = err_msg ? err_msg : "request cancelled";
				j->done = true;
			}
			j->notify_waiters();
		}
		drained.clear();
	}

	size_t fail_all(const char *err_msg = "server shutting down")
	{
		std::deque<std::shared_ptr<JobT>> drained;
		{
			std::lock_guard<std::mutex> lk(*mu_);
			drained = drain_all_locked();
		}
		const size_t n = drained.size();
		fail_drained(drained, err_msg);
		cv_->notify_all();
		return n;
	}

	void wait_for_completion_with_disconnect(
		const std::shared_ptr<JobT> &job, const std::function<bool()> &is_disconnected,
		std::chrono::milliseconds poll_interval = std::chrono::milliseconds(25)) const
	{
		for (;;) {
			{
				std::unique_lock<std::mutex> jlk(job->mu);
				if (!job->done)
					job->cv.wait_for(jlk, poll_interval,
					                 [&]() { return job->done; });
				if (job->done)
					break;
			}
			if (!job->cancel_flag.load(std::memory_order_relaxed) && is_disconnected &&
			    is_disconnected()) {
				job->cancel_flag.store(true, std::memory_order_relaxed);
				cv_->notify_one();
			}
		}
	}

	template <class DrainFn, class ProcessFn, class IdleFn>
	void wait_for_stream_with_disconnect(
		const std::shared_ptr<JobT> &job, DrainFn &&drain_pending_locked,
		ProcessFn &&process_pending, IdleFn &&on_idle_tick,
		const std::function<bool()> &is_disconnected,
		std::chrono::milliseconds poll_interval = std::chrono::milliseconds(25)) const
	{
		for (;;) {
			bool has_pending = false;
			bool is_done = false;
			{
				std::unique_lock<std::mutex> jlk(job->mu);
				has_pending = drain_pending_locked(*job);
				if (!job->done && !has_pending) {
					job->cv.wait_for(jlk, poll_interval, [&]() {
						has_pending = drain_pending_locked(*job);
						return job->done || has_pending;
					});
				}
				is_done = job->done;
			}
			if (!job->cancel_flag.load(std::memory_order_relaxed)) {
				if (has_pending) {
					if (!process_pending()) {
						job->cancel_flag.store(true,
						                       std::memory_order_relaxed);
						cv_->notify_one();
					}
				} else if (!is_done) {
					if (!on_idle_tick()) {
						job->cancel_flag.store(true,
						                       std::memory_order_relaxed);
						cv_->notify_one();
					}
				}
			}
			if (is_done)
				break;
			if (!job->cancel_flag.load(std::memory_order_relaxed) && is_disconnected &&
			    is_disconnected()) {
				job->cancel_flag.store(true, std::memory_order_relaxed);
				cv_->notify_one();
			}
		}
	}

private:
	mutable std::mutex own_mu_;
	std::condition_variable own_cv_;
	std::mutex *mu_ = nullptr;
	std::condition_variable *cv_ = nullptr;
	std::deque<std::shared_ptr<JobT>> items_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SERVER_WORK_QUEUE_H */
