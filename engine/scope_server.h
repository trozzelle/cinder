/*
 * Cinder Scope: engine/scope_server.h
 *
 * Loopback-only HTTP/SSE router for /scope/api/... and request-level
 * telemetry hook attachment for inference endpoints.
 */
#ifndef CINDER_ENGINE_SCOPE_SERVER_H
#define CINDER_ENGINE_SCOPE_SERVER_H

#include "scope_live.h"
#include "scope_jobs.h"
#include "scope_lens.h"
#include "scope_types.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unordered_map>

namespace cinder {
class DualGpuEngine;
struct GenerateRequest;
class Tokenizer;
}

namespace cinder::scope {
class ScopeStore;


struct ScopeHookError {
	int                  http_status = 0; /* 0 = ok, else 400 / 403 / 404 / 503 */
	std::string          detail;
	bool                 edited = false;
	std::vector<int32_t> edit_reply_prefix; /* base_trace.reply_tokens[0..at) when X-Scope-Edit is active */
};

struct ScopeRequestHeaders {
	bool        trace     = false;
	std::string client_id;
	bool        has_steer = false;
	std::string steer;
	bool        has_edit  = false;
	std::string edit;
};

struct ScopeStatusSnapshot {
	std::string version = "0.1.0";
	std::string model_name;
	uint64_t    active_requests = 0u;
	bool        reasoning = false;
	std::string thinking_format; /* "qwen", "deepseek", or empty for null */
	bool        ready = true;
};

std::unordered_map<std::string, std::string> parse_query_params(std::string_view query);
bool                                         is_loopback_peer_addr(const struct sockaddr *sa, socklen_t len);
bool                                         is_loopback_peer(int fd);
bool                                         is_loopback_host_header(std::string_view host);
bool                                         is_loopback_origin(std::string_view origin);
bool                                         is_cross_site_fetch(const std::unordered_map<std::string, std::string> &headers);
bool                                         validate_scope_request_headers(
                                                 const std::unordered_map<std::string, std::string> &headers,
                                                 std::string *err_out = nullptr,
                                                 std::string *allowed_origin_out = nullptr);
ScopeRequestHeaders                          parse_scope_headers(const std::unordered_map<std::string, std::string> &headers);

class ScopeServer {
public:
	class RequestHookGuard {
	public:
		struct TraceState;

		RequestHookGuard() = default;
		RequestHookGuard(ScopeLiveHub                *hub,
		                 std::string                  client_id,
		                 std::string                  rid,
		                 std::shared_ptr<TraceState>  trace_state,
		                 std::weak_ptr<ScopeStore>    store);
		~RequestHookGuard();

		RequestHookGuard(const RequestHookGuard &)            = delete;
		RequestHookGuard &operator=(const RequestHookGuard &) = delete;
		RequestHookGuard(RequestHookGuard &&other) noexcept;
		RequestHookGuard &operator=(RequestHookGuard &&other) noexcept;

		void finish();
		bool active() const { return active_; }

	private:
		ScopeLiveHub                *hub_ = nullptr;
		std::string                  client_id_;
		std::string                  rid_;
		std::shared_ptr<TraceState>  trace_state_;
		std::weak_ptr<ScopeStore>    store_;
		bool                         active_ = false;
	};

	/*
	 * Callback that executes an engine-exclusive closure (e.g., DualGpuEngine::score_sequence)
	 * once in-flight generations have drained on the server worker thread.
	 */
	using ExclusiveRunner =
	    std::function<int(std::function<int(DualGpuEngine &, std::string *)> fn,
			      std::atomic<bool> *cancel_flag,
			      std::string *err)>;

	explicit ScopeServer(uint32_t heartbeat_ms = 15000u);
	~ScopeServer();

	ScopeServer(const ScopeServer &)            = delete;
	ScopeServer &operator=(const ScopeServer &) = delete;

	void handle_http(int                        fd,
	                 const std::string         &method,
	                 const std::string         &path,
	                 const std::string         &query,
	                 const std::string         &body,
	                 const ScopeStatusSnapshot &snap,
	                 std::atomic<bool>         &stop_requested,
	                 const std::unordered_map<std::string, std::string> &headers = {});

	RequestHookGuard attach_request_hooks(const std::unordered_map<std::string, std::string> &headers,
	                                      const std::string                                  &model_name,
	                                      const Tokenizer                                    &tok,
	                                      GenerateRequest                                    &req,
	                                      std::function<void(uint32_t)>                      &on_prefill,
	                                      std::function<void(const ScopeTokenEvent &)>       &on_token,
	                                      bool                                                peer_is_loopback = true,
	                                      ScopeHookError                                     *hook_err         = nullptr);

	int  bind_engine(DualGpuEngine *engine,
	                 const std::string &model_name,
	                 const std::string &scope_dir,
	                 std::string *err = nullptr,
	                 ExclusiveRunner exclusive_runner = nullptr,
	                 ExclusiveLeaseRunner exclusive_lease_runner = nullptr,
	                 InternalGenerateFn generate_runner = nullptr);
	void unbind_and_flush();
	void set_trace_cap_tokens(uint32_t cap);
	/* True while a multi-step Scope job (concept learn / calibrate, lens learn) is running. */
	bool has_active_job() const { return job_manager_.has_active_job(); }

	void          shutdown();
	ScopeLiveHub &hub() { return hub_; }

private:
	struct BoundSnapshot {
		DualGpuEngine              *engine       = nullptr;
		std::string                 model_name;
		uint32_t                    n_layers     = 0u;
		uint32_t                    d_model      = 0u;
		uint32_t                    n_experts    = 0u;
		uint32_t                    top_k        = 0u;
		uint32_t                    n_moe_layers = 0u;
		uint32_t                    hc_mult      = 1u;
		bool                        has_ple      = false;
		uint32_t                    ple_ngram_size = 0u;
		std::vector<LensStepSpec>   lens_steps;
		int32_t                     active_lens_step = 0;
		std::string                 active_lens_name = "logit";
		std::shared_ptr<ScopeStore> store;
		ExclusiveRunner             exclusive_runner;
	};

	BoundSnapshot snapshot_bound() const;
	void          reload_active_jlens(const std::string &target_model,
	                                  bool               activate_best_if_logit,
	                                  std::string       *warning_out    = nullptr,
	                                  const std::string &preferred_lens = "");
	struct LookupRun {
		std::string             trace_id;
		std::string             rid;
		std::string             ask_id;
		std::atomic<bool>       cancel_flag{false};
		std::mutex              mu;
		std::condition_variable cv;
		bool                    done        = false;
		int                     http_status = 200;
		std::string             body;
	};

	void cancel_all_lookups();

	ScopeLiveHub                hub_;
	std::atomic<uint64_t>       next_rid_{1u};
	std::atomic<uint32_t>       trace_cap_tokens_{16384u};

	std::mutex                  config_op_mu_;
	mutable std::mutex          state_mu_;
	DualGpuEngine              *engine_       = nullptr;
	std::string                 model_name_;
	uint32_t                    n_layers_     = 0u;
	uint32_t                    d_model_      = 0u;
	uint32_t                    n_experts_    = 0u;
	uint32_t                    top_k_        = 0u;
	uint32_t                    n_moe_layers_ = 0u;
	uint32_t                    hc_mult_      = 1u;
	bool                        has_ple_      = false;
	uint32_t                    ple_ngram_size_ = 0u;
	std::vector<LensStepSpec>   lens_steps_;
	int32_t                     active_lens_step_ = 0;
	std::string                 active_lens_name_ = "logit";
	std::shared_ptr<ScopeStore> store_;
	ExclusiveRunner             exclusive_runner_;
	std::mutex                  lookup_mu_;
	std::unordered_map<std::string, std::shared_ptr<LookupRun>> active_lookups_;
	std::atomic<bool>           shutdown_requested_{false};
	ScopeJobManager             job_manager_;
};

} /* namespace cinder::scope */

#endif /* CINDER_ENGINE_SCOPE_SERVER_H */
