/*
 * Cinder Stage 2b.3a: engine/server.h
 *
 * Zero-dependency POSIX HTTP/1.1 + SSE OpenAI-compatible inference server
 * (`cinder-serve`) wrapping DualGpuEngine with bounded FIFO queueing,
 * incremental <think> reasoning parsing, disconnect cancellation, clean
 * SIGTERM drain for llama-swap, and /v1/status + /metrics telemetry.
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
#include <utility>

namespace cinder {

class JsonValue;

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

private:
	enum class Phase : uint8_t {
		Loading  = 0,
		Ready    = 1,
		Failed   = 2,
		Stopping = 3,
	};

	struct PendingJob {
		GenerateRequest req;
		RunStats        stats;
		TokenCallback   on_token;
		std::atomic<bool> cancel_flag{false};
		std::mutex      mu;
		std::condition_variable cv;
		std::deque<std::pair<int32_t, std::string>> token_queue;
		bool            done = false;
		int             rc   = 0;
		std::string     err;
	};

	ServerOptions            opts_;
	std::string              model_alias_;
	int                      listen_fd_   = -1;
	int                      wake_pipe_[2] = {-1, -1};
	uint16_t                 bound_port_  = 0u;

	std::atomic<Phase>       phase_{Phase::Loading};
	mutable std::mutex       phase_mu_;
	std::condition_variable  phase_cv_;
	std::string              init_error_;

	DualGpuEngine            engine_;
	std::thread              worker_thread_;
	std::thread              accept_thread_;

	mutable std::mutex       queue_mu_;
	std::condition_variable  queue_cv_;
	std::deque<std::shared_ptr<PendingJob>> queue_;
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
	void record_job_metrics(const RunStats &st, uint64_t dur_us);

	int enqueue_and_wait(int fd,
			     const std::shared_ptr<PendingJob> &job,
			     const char *&reject_msg);
	bool parse_ready_json_request(int fd, const std::string &body, JsonValue &out);

	void handle_chat_completions(int fd, const std::string &body);
	void handle_completions(int fd, const std::string &body);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SERVER_H */
