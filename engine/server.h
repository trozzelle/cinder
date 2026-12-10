/*
 * Cinder Stage 2b.3a: engine/server.h
 *
 * Zero-dependency POSIX HTTP/1.1 + SSE inference server (`cinder-serve`) wrapping
 * DualGpuEngine with bounded FIFO queueing, incremental <think> reasoning parsing,
 * disconnect cancellation, clean SIGTERM drain for llama-swap, and /v1/status +
 * /metrics telemetry. It speaks three protocols over the same engine queue: OpenAI
 * chat / completions / embeddings, the Anthropic Messages API (/v1/messages) and the
 * OpenAI Responses API (/v1/responses, engine/server_anthropic.* and
 * engine/server_responses.* translate the wire formats).
 * Chat and text completions honour frequency/presence penalties, logit_bias and
 * logprobs; /v1/embeddings pools the model's final hidden states (mean or last
 * token) and runs between generation rounds on the same engine.
 */
#ifndef CINDER_ENGINE_SERVER_H
#define CINDER_ENGINE_SERVER_H

#include "grammar.h"
#include "scheduler.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <unordered_map>
#include <utility>

namespace cinder {

class JsonValue;
namespace scope {
class ScopeServer;
}


enum class ReasoningFormat : uint8_t {
	Auto     = 0, /* Enable <think> split for Qwen3/3.5/3.6/3.8 */
	DeepSeek = 1, /* Always enable <think> split */
	None     = 2, /* Never split <think> */
};

struct ServerOptions {
	EngineOptions   engine;
	std::string     host                    = "127.0.0.1";
	uint16_t        port                    = 18080u;
	std::string     model_alias;
	uint32_t        max_queue               = 16u;
	ReasoningFormat reasoning_format        = ReasoningFormat::Auto;
	bool            default_enable_thinking = true;
	std::string     scope_dir;
	std::string     cors_origin; /* empty = loopback browser origins only; "*" or comma-separated http(s) origins */
	std::string     api_key;     /* optional shared secret for Authorization: Bearer / X-Api-Key */
};

class CinderServer {
public:
	CinderServer();
	~CinderServer();

	CinderServer(const CinderServer &) = delete;
	CinderServer &operator=(const CinderServer &) = delete;

	/*
	 * Bind socket immediately (returning 503 loading on /health) and spawn
	 * background engine-init + worker thread and HTTP accept thread.
	 * Pass port = 0 in opts for an ephemeral OS-assigned port (read via bound_port()).
	 */
	int  start(const ServerOptions &opts, std::string *err = nullptr);

	/* Block until engine finishes loading (returns 0 on ready, negative errno on load failure). */
	int  wait_ready(uint32_t timeout_ms = 0u, std::string *err = nullptr);

	/* Signal graceful shutdown, cancel active generation, drain worker, close sockets. */
	void stop();

	uint16_t    bound_port() const { return bound_port_; }
	bool        is_ready() const { return phase_.load(std::memory_order_acquire) == Phase::Ready; }
	std::string model_alias() const { return model_alias_; }
	scope::ScopeServer *scope_server() const { return scope_server_.get(); }

private:
	enum class Phase : uint8_t {
		Loading  = 0,
		Ready    = 1,
		Failed   = 2,
		Stopping = 3,
	};

	/*
	 * One entry of PendingJob::token_queue, in the exact order the engine produced it: a text piece, or (for a
	 * request with logprobs) the logprob of a token, which always precedes the text that completes the token.
	 */
	struct QueuedToken {
		int32_t      id         = -1;
		std::string  piece;
		bool         is_logprob = false;
		TokenLogprob logprob;
	};

	struct PendingJob {
		GenerateRequest req;
		RunStats        stats;
		TokenCallback   on_token;
		TokenLogprobCallback on_logprob;
		ScopePrefillCallback on_scope_prefill;
		ScopeTokenCallback   on_scope_token;
		std::atomic<bool> cancel_flag{false};
		std::mutex      mu;
		std::condition_variable cv;
		std::deque<QueuedToken> token_queue;
		bool            done = false;
		int             rc   = 0;
		std::string     err;
	};

	/*
	 * One POST /v1/embeddings request. The worker thread runs it between generation steps, only once the
	 * engine is idle, so it can never share a backend slot with an active request.
	 */
	struct EmbedJob {
		std::vector<std::vector<int32_t>> inputs;
		EmbedPoolMode                     pool = EmbedPoolMode::Mean;
		std::vector<std::vector<float>>   out; /* one L2-normalized d_model vector per input */
		std::atomic<bool>                 cancel_flag{false};
		std::mutex                        mu;
		std::condition_variable           cv;
		bool                              done = false;
		int                               rc   = 0;
		std::string                       err;
	};

	/*
	 * Exclusive idle-engine task (used by Cinder Scope counterfactual lookup scoring).
	 * Runs on the worker thread once active generation slots drain, alternating with
	 * generation rounds so chat requests cannot be starved.
	 */
	struct ExclusiveTask {
		std::function<int(DualGpuEngine &, std::string *)> fn;
		std::atomic<bool>                                 *cancel_flag = nullptr;
		std::mutex                                         mu;
		std::condition_variable                            cv;
		bool                                               done = false;
		int                                                rc   = 0;
		std::string                                        err;
	};

	ServerOptions            opts_;
	bool                     bound_loopback_ = true;
	bool                     cors_wildcard_  = false;
	std::vector<std::string> cors_allowed_origins_;
	std::string              model_alias_;
	int                      listen_fd_   = -1;
	int                      wake_pipe_[2] = {-1, -1};
	uint16_t                 bound_port_  = 0u;

	std::atomic<Phase>       phase_{Phase::Loading};
	std::atomic<ExecMode>    resolved_mode_{ExecMode::SingleMetal};
	mutable std::mutex       phase_mu_;
	std::condition_variable  phase_cv_;
	std::string              init_error_;
	std::string              resolved_fit_reason_;

	DualGpuEngine            engine_;
	std::thread              worker_thread_;
	std::unique_ptr<scope::ScopeServer> scope_server_;
	std::thread              accept_thread_;

	mutable std::mutex       queue_mu_;
	std::condition_variable  queue_cv_;
	std::deque<std::shared_ptr<PendingJob>> queue_;
	std::deque<std::shared_ptr<EmbedJob>> embed_queue_; /* guarded by queue_mu_ */
	std::deque<std::shared_ptr<ExclusiveTask>> exclusive_queue_; /* guarded by queue_mu_ */
	std::shared_ptr<ExclusiveTask> exclusive_lease_task_; /* guarded by queue_mu_ */
	bool        exclusive_lease_active_ = false;           /* guarded by queue_mu_ */
	std::string exclusive_pause_reason_;                   /* guarded by queue_mu_ */
	std::atomic<bool>        stop_requested_{false};

	/* Active HTTP client handler threads & sockets */
	std::mutex               conn_mu_;
	std::condition_variable  conn_cv_;
	uint32_t                 active_conns_ = 0u;
	uint32_t                 max_conns_    = 64u;
	std::unordered_set<int>  active_fds_;

	/* Prometheus telemetry counters */
	std::atomic<uint64_t>    requests_total_{0u};
	std::atomic<uint64_t>    active_requests_{0u};
	std::atomic<uint64_t>    prompt_tokens_total_{0u};
	std::atomic<uint64_t>    output_tokens_total_{0u};
	std::atomic<uint64_t>    request_duration_us_total_{0u};
	std::atomic<uint64_t>    spec_drafted_total_{0u};
	std::atomic<uint64_t>    spec_accepted_total_{0u};
	std::atomic<uint64_t>    req_id_counter_{0u};
	std::atomic<uint64_t>    constrained_requests_total_{0u};
	std::atomic<uint64_t>    tool_calls_total_{0u};
	std::atomic<uint64_t>    embedding_requests_total_{0u};

	/* Shared token trie for grammar-constrained requests (built on first use). */
	std::mutex                       trie_mu_;
	std::shared_ptr<const TokenTrie> token_trie_;
	std::shared_ptr<const TokenTrie> token_trie();

	void worker_loop();
	void accept_loop();
	void handle_connection(int client_fd);

	bool reasoning_enabled_for_model() const;
	std::string format_metrics() const;
	std::string format_status_json() const;
	std::string format_models_json() const;
	std::string format_health_json(int &http_code) const;

	void fail_pending_jobs(std::deque<std::shared_ptr<PendingJob>> &jobs,
			       const char *err_msg) const;
	void fail_pending_embed_jobs(std::deque<std::shared_ptr<EmbedJob>> &jobs,
				     const char *err_msg) const;
	void fail_pending_exclusive_tasks(std::deque<std::shared_ptr<ExclusiveTask>> &tasks,
					  const char *err_msg) const;
	void record_job_metrics(const RunStats &st, uint64_t dur_us);

	int  enqueue_and_wait(int fd,
			     const std::shared_ptr<PendingJob> &job,
			     std::string &reject_msg);
	int  enqueue_embed_and_wait(int fd,
				   const std::shared_ptr<EmbedJob> &job,
				   std::string &reject_msg);
	void run_embed_job(const std::shared_ptr<EmbedJob> &job);
	int  run_exclusive_engine_task(std::function<int(DualGpuEngine &, std::string *)> fn,
				       std::atomic<bool> *cancel_flag,
				       std::string *err);
	int  run_exclusive_lease_task(const std::string &pause_reason,
				      std::function<int(DualGpuEngine &, std::string *)> fn,
				      std::atomic<bool> *cancel_flag,
				      std::string *err);
	int  run_internal_generate(const GenerateRequest &req,
				   std::string &text_out,
				   std::string *err);
	void execute_exclusive_task(const std::shared_ptr<ExclusiveTask> &task);
	/*
	 * Shared by /v1/messages and /v1/responses: a protocol request translated into engine terms (AdapterJobSpec),
	 * and the engine job built from it (PreparedAdapterJob: prompt tokens, sampling, grammar constraint).
	 * Defined in server.cpp.
	 */
	struct AdapterJobSpec;
	struct PreparedAdapterJob;

	/* Error envelope of a rejected request: {"error":{...}} (OpenAI) or {"type":"error","error":{...}} (Anthropic). */
	enum class ApiErrorStyle : uint8_t {
		OpenAi    = 0,
		Anthropic = 1,
	};

	bool parse_ready_json_request(int fd, const std::string &body, JsonValue &out,
				      ApiErrorStyle style = ApiErrorStyle::OpenAi);
	/* Returns 0, or the HTTP status of a rejected request with the reason in err. */
	int  prepare_adapter_job(const AdapterJobSpec &spec, PreparedAdapterJob &out, std::string &err);

	void handle_chat_completions(int fd, const std::string &body,
				     const std::unordered_map<std::string, std::string> &headers);
	void handle_completions(int fd, const std::string &body,
				const std::unordered_map<std::string, std::string> &headers);
	void handle_embeddings(int fd, const std::string &body);
	void handle_anthropic_messages(int fd, const std::string &body,
				       const std::unordered_map<std::string, std::string> &headers);
	void handle_responses(int fd, const std::string &body,
			      const std::unordered_map<std::string, std::string> &headers);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SERVER_H */
