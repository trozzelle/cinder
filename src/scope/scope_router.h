/*
 * Cinder Scope: engine/scope_router.h
 *
 * Zero-socket HTTP/REST router for /scope/api/... endpoints and shared
 * /scope/api/concepts JSON projection across server and CLI.
 */
#ifndef CINDER_ENGINE_SCOPE_ROUTER_H
#define CINDER_ENGINE_SCOPE_ROUTER_H

#include "base/json.h"
#include "scope/store/scope_lens.h"
#include "scope/store/scope_store.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder
{
class DualGpuEngine;
}

namespace cinder::scope
{

class ScopeJobManager;

struct ScopeStatusSnapshot {
	std::string version = "0.1.0";
	std::string model_name;
	uint64_t active_requests = 0u;
	bool reasoning = false;
	std::string thinking_format; /* "qwen", "deepseek", or empty for null */
	bool ready = true;
};

struct ScopeHttpRequest {
	std::string_view method;
	std::string_view path;
	std::string_view query;
	std::string_view body;
	bool is_loopback = true;
	bool headers_valid = true;
	std::string_view header_error;
	std::string_view allowed_origin;
};

struct ScopeHttpResponse {
	int status = 200; /* 0 = suppress socket write (e.g. peer disconnected while waiting) */
	std::string content_type = "application/json";
	std::string body;
	std::string extra_headers;
	bool handled = true;
};

using ScopeExclusiveRunner =
	std::function<int(std::function<int(DualGpuEngine &, std::string *)> fn,
                          std::atomic<bool> *cancel_flag, std::string *err)>;

struct ScopeRouterBoundState {
	DualGpuEngine *engine = nullptr;
	std::string model_name;
	uint32_t n_layers = 0u;
	uint32_t d_model = 0u;
	uint32_t n_experts = 0u;
	uint32_t top_k = 0u;
	uint32_t n_moe_layers = 0u;
	uint32_t hc_mult = 1u;
	bool has_ple = false;
	uint32_t ple_ngram_size = 0u;
	std::vector<LensStepSpec> lens_steps;
	int32_t active_lens_step = 0;
	std::string active_lens_name = "logit";
	std::shared_ptr<ScopeStore> store;
	ScopeExclusiveRunner exclusive_runner;
};

struct ScopeLookupRun {
	std::string trace_id;
	std::string rid;
	std::string ask_id;
	std::atomic<bool> cancel_flag{false};
	std::mutex mu;
	std::condition_variable cv;
	bool done = false;
	int http_status = 200;
	std::string body;
};

struct ScopeLookupState {
	std::mutex mu;
	std::unordered_map<std::string, std::shared_ptr<ScopeLookupRun>> active;

	void cancel_all()
	{
		std::vector<std::shared_ptr<ScopeLookupRun>> runs;
		{
			std::lock_guard<std::mutex> lk(mu);
			runs.reserve(active.size());
			for (auto &[tid, run] : active) {
				(void)tid;
				runs.push_back(run);
			}
		}
		for (const auto &r : runs) {
			r->cancel_flag.store(true, std::memory_order_relaxed);
			r->cv.notify_all();
		}
	}
};

struct ScopeRouterDeps {
	ScopeStatusSnapshot status;
	ScopeRouterBoundState bound;
	bool can_edit_at = false;
	std::function<ScopeRouterBoundState()> snapshot_bound;
	std::function<void(const std::function<void(const ScopeRouterBoundState &)> &)>
		with_config_lock;
	std::function<void(const std::string &target_model, int32_t step)>
		on_active_lens_step_changed;
	std::function<void(const std::string &target_model, const std::string &lens_name)>
		on_active_lens_changed;
	std::function<void(const std::string &target_model, bool activate_best_if_logit,
	                   std::string *warning_out)>
		reload_active_jlens;
	ScopeJobManager *job_manager = nullptr;
	ScopeLookupState *lookup_state = nullptr;
	std::function<void(const std::string &client, const std::string &ask_id, uint32_t reading,
	                   double done_f, double next_f, double elapsed, double expect)>
		on_lookup_progress;
	const std::atomic<bool> *stop_requested = nullptr;
	std::function<bool()> is_disconnected;
};

std::unordered_map<std::string, std::string> parse_query_params(std::string_view query);

ScopeHttpResponse route_scope_request(const ScopeHttpRequest &req, const ScopeRouterDeps &deps);

} /* namespace cinder::scope */

#endif /* CINDER_ENGINE_SCOPE_ROUTER_H */
