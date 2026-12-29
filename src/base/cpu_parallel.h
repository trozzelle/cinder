/*
 * Cinder engine: engine/cpu_parallel.h
 *
 * Lightweight persistent worker pool for deterministic row-parallel CPU
 * reference kernels. Each call splits [0, n_rows) into one contiguous range
 * per thread, so per-row results never depend on the thread count.
 */
#ifndef CINDER_ENGINE_CPU_PARALLEL_H
#define CINDER_ENGINE_CPU_PARALLEL_H

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace cinder {

class SimplePool {
public:
	explicit SimplePool(uint32_t n_threads)
	{
		if (n_threads <= 1u)
			return;
		workers_.reserve(n_threads - 1u);
		for (uint32_t i = 0; i < n_threads - 1u; i++) {
			workers_.emplace_back([this, tid = i + 1u, total = n_threads]() {
				worker_loop(tid, total);
			});
		}
	}

	~SimplePool()
	{
		{
			std::lock_guard<std::mutex> lk(mu_);
			stop_ = true;
			gen_++;
		}
		cv_start_.notify_all();
		for (auto &t : workers_) {
			if (t.joinable())
				t.join();
		}
	}

	SimplePool(const SimplePool &) = delete;
	SimplePool &operator=(const SimplePool &) = delete;

	void parallel_rows(uint32_t n_rows, const std::function<void(uint32_t, uint32_t)> &fn)
	{
		const uint32_t total = static_cast<uint32_t>(workers_.size()) + 1u;
		if (total <= 1u || n_rows < 256u) {
			fn(0u, n_rows);
			return;
		}

		{
			std::lock_guard<std::mutex> lk(mu_);
			cur_fn_   = &fn;
			cur_rows_ = n_rows;
			pending_  = static_cast<uint32_t>(workers_.size());
			gen_++;
		}
		cv_start_.notify_all();

		const uint32_t r0 = 0u;
		const uint32_t r1 = n_rows / total;
		if (r1 > r0)
			fn(r0, r1);

		std::unique_lock<std::mutex> lk(mu_);
		cv_done_.wait(lk, [this]() { return pending_ == 0u; });
		cur_fn_ = nullptr;
	}

private:
	void worker_loop(uint32_t tid, uint32_t total)
	{
		uint64_t seen = 0u;
		for (;;) {
			const std::function<void(uint32_t, uint32_t)> *fn = nullptr;
			uint32_t n_rows = 0u;
			{
				std::unique_lock<std::mutex> lk(mu_);
				cv_start_.wait(lk, [this, seen]() { return stop_ || gen_ != seen; });
				if (stop_)
					return;
				seen   = gen_;
				fn     = cur_fn_;
				n_rows = cur_rows_;
			}

			const uint32_t r0 = static_cast<uint32_t>(
				(static_cast<uint64_t>(n_rows) * tid) / total);
			const uint32_t r1 = static_cast<uint32_t>(
				(static_cast<uint64_t>(n_rows) * (tid + 1u)) / total);
			if (fn && r1 > r0)
				(*fn)(r0, r1);

			{
				std::lock_guard<std::mutex> lk(mu_);
				pending_--;
				if (pending_ == 0u)
					cv_done_.notify_one();
			}
		}
	}

	std::vector<std::thread> workers_;
	std::mutex               mu_;
	std::condition_variable  cv_start_;
	std::condition_variable  cv_done_;
	bool                     stop_     = false;
	uint64_t                 gen_      = 0u;
	uint32_t                 pending_  = 0u;
	uint32_t                 cur_rows_ = 0u;
	const std::function<void(uint32_t, uint32_t)> *cur_fn_ = nullptr;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_CPU_PARALLEL_H */
