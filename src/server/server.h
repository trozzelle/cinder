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
 * The engine is released (Phase::Dormant) after ServerOptions::idle_release_sec of inactivity,
 * or on POST /v1/memory/release, and the next inference request reloads it. With
 * ServerOptions::port_file the bound port is published for a supervisor to discover.
 */
#ifndef CINDER_ENGINE_SERVER_H
#define CINDER_ENGINE_SERVER_H

#include "base/gpu_watchdog.h"
#include "text/grammar.h"
#include "base/http_transport.h"
#include "base/keep_awake.h"
#include "base/log.h"
#include "base/net_socket.h"
#include "server/responses_store.h"
#include "runtime/scheduler/scheduler.h"
#include "server/server_output_router.h"
#include "server/server_work_queue.h"
#include "text/thinking_budget.h"
#include "base/webui_static.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <unordered_map>
#include <utility>
#include <sys/types.h>

namespace cinder {

class JsonValue;
class SessionRuntimeOwner;
class SttEngine;
class TtsEngine;
struct OllamaKeepAlive;
struct OllamaModelEntry;
struct OllamaShowInfo;
struct ThinkingTokenIds;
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
	int32_t thinking_token_budget =
		-1; /* -1 = unlimited, 0 = forbid/close immediately (--thinking-token-budget) */
	bool strict_thinking =
		false; /* forbid <think> when thinking is disabled (--strict-thinking) */
	uint32_t sse_keepalive_ms =
		5000u; /* keep-alive frame interval while a streamed request is queued or prefilling; 0 = off */
	std::string     scope_dir;
	std::string     cors_origin; /* empty = loopback browser origins only; "*" or comma-separated http(s) origins */
	std::string     api_key;     /* optional shared secret for Authorization: Bearer / X-Api-Key */
	std::string ui_dir; /* override directory for embedded Web UI static assets (--ui-dir) */
	std::optional<bool>
		no_ui; /* disable embedded Web UI static serving (--no-ui); unset = consult $CINDER_NO_UI */
	uint32_t        idle_release_sec        = 0u; /* release the engine after this many idle seconds; the next request reloads it; 0 = never (--idle-release) */
	std::string     port_file;   /* write the bound port here once the socket listens, remove it on stop() (--port-file) */
	std::string     tool_call_parser        = "auto"; /* auto | none | hermes | qwen_xml | llama3 | inkling2 | glm_xml | kimi_k2 | mistral | deepseek | gemma | minimax */
	std::string     slot_save_path; /* optional 0700 dir enabling POST /slots/{id}?action=save|restore (--slot-save-path) */
	size_t          responses_store_max     = 1000u; /* max in-memory /v1/responses entries; 0 disables (--responses-store-max) */
	size_t          responses_store_mb      = 64u;   /* max in-memory /v1/responses MiB (--responses-store-mb) */
	uint32_t        responses_store_ttl_sec = 86400u; /* /v1/responses entry TTL in sec; 0 = no expiry (--responses-store-ttl) */
	bool keep_awake =
		true; /* hold a power assertion while a request is active (--no-keep-awake disables) */
	uint32_t keep_awake_grace_ms =
		5000u; /* keep the assertion this long after the last active request ends */
	std::optional<KeepAwakeOps>
		keep_awake_ops; /* test seam: replaces the IOPMAssertion backend and clock */
	uint32_t gpu_watchdog_sec =
		120u; /* a dispatch silent this long trips the hung-GPU watchdog; 0 disables (--gpu-watchdog-sec) */
	bool gpu_watchdog_exit =
		false; /* exit(75) on a trip so a supervisor restarts the process (--gpu-watchdog-exit / --no-gpu-watchdog-exit) */
	uint32_t gpu_watchdog_poll_ms = 0u; /* test seam: watchdog poll interval; 0 = auto */
	std::function<void(int)>
		gpu_watchdog_exit_fn; /* test seam: called instead of std::_Exit on a trip with gpu_watchdog_exit */
	log::LogConfigOverrides log;
};

/*
 * Parses an --idle-release value: "off" or "0" (disabled), plain seconds ("600"), or a number with an s / m / h
 * suffix ("90s", "10m", "1.5h"). The result is whole seconds, rounded to the nearest; a positive value that rounds
 * to 0 s is rejected rather than silently disabling the release. seconds_out is untouched on failure.
 */
bool parse_idle_release_duration(std::string_view text, uint32_t &seconds_out);

/* Compute the dynamic HTTP request body limit (64 MiB floor; scales up only for vision/audio). */
size_t compute_max_http_body_bytes(const EngineOptions &e, bool has_vision, bool has_audio);

/* Resolve (first_gpu, second_gpu) reported in /v1/status cinder.placement for an EngineOptions mode. */
std::pair<GpuChoice, GpuChoice> resolve_status_placement_gpus(const EngineOptions &eo);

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

	/*
	 * Block until engine finishes loading (returns 0 on ready, negative errno on load failure). A server that has
	 * loaded and is dormant (idle release) counts as ready: it reloads on the next request.
	 */
	int  wait_ready(uint32_t timeout_ms = 0u, std::string *err = nullptr);

	/* Signal graceful shutdown, cancel active generation, drain worker, close sockets. */
	void stop();

	/*
	 * Runs fn on the worker thread with the engine to itself, between generation rounds (the path the LoRA
	 * endpoints use). Returns fn's result, or a negative errno when the server is not ready or is stopping.
	 */
	int run_engine_task(std::function<int(DualGpuEngine &, std::string *)> fn,
	                    std::string *err = nullptr);

	uint16_t    bound_port() const { return bound_port_; }
	/* Filesystem path of the bound AF_UNIX listener ("" when listening on TCP). */
	std::string bound_unix_path() const
	{
		return listen_sock_.unix_path;
	}
	bool        is_ready() const { return phase_.load(std::memory_order_acquire) == Phase::Ready; } /* false while dormant */
	std::string model_alias() const { return model_alias_; }
	scope::ScopeServer *scope_server() const { return scope_server_.get(); }

private:
	enum class Phase : uint8_t {
		Loading = 0, /* first load, or the reload after Dormant (reloading_) */
		Ready = 1,
		Failed = 2,
		Stopping = 3,
		Dormant =
			4, /* engine released (--idle-release, POST /v1/memory/release); the next inference request reloads it */
		Unloading =
			5, /* transient: the worker is releasing the engine on its way to Dormant */
		Degraded =
			6, /* the GPU watchdog tripped: sticky until the process restarts; /health is 503, inference is refused */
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

	/* One prefill chunk completed (PrefillProgressCallback), stamped on the worker thread. */
	struct PrefillEvent {
		uint32_t processed = 0u;
		uint32_t total = 0u;
		uint32_t cached = 0u;
		std::chrono::steady_clock::time_point at;
	};

	/* Shared wakeup coordinator used by enqueue_and_wait_many() for multi-choice (n > 1) requests. */
	struct MultiJobWake {
		std::mutex              mu;
		std::condition_variable cv;
		bool                    notified = false;

		void notify()
		{
			{
				std::lock_guard<std::mutex> lk(mu);
				notified = true;
			}
			cv.notify_all();
		}
	};

	struct PendingJob : public QueuedJobBase {
		GenerateRequest req;
		RunStats        stats;
		TokenCallback   on_token;
		TokenLogprobCallback on_logprob;
		ScopePrefillCallback on_scope_prefill;
		ScopeTokenCallback   on_scope_token;
		/*
		 * Streaming handlers only; both run on the handler thread inside enqueue_and_wait. on_keepalive writes one
		 * keep-alive frame (false: the peer is gone) and fires while no token has arrived for
		 * ServerOptions::sse_keepalive_ms. on_prefill receives every prefill chunk event (the engine is only asked
		 * to report them when it is set); `queued_at` is when the job entered the queue.
		 */
		std::function<bool()> on_keepalive;
		std::function<void(const PrefillEvent &,
		                   std::chrono::steady_clock::time_point queued_at)>
			on_prefill;
		std::shared_ptr<MultiJobWake> multi_wake;
		std::deque<QueuedToken> token_queue;
		std::deque<PrefillEvent> prefill_queue;

		void notify_waiters() override
		{
			cv.notify_all();
			if (multi_wake)
				multi_wake->notify();
		}

		bool is_cancelled() const override
		{
			return cancel_flag.load(std::memory_order_relaxed) ||
			       (req.cancel_flag &&
			        req.cancel_flag->load(std::memory_order_relaxed));
		}

		void on_fail_locked() override
		{
			stats.cancelled = true;
		}
	};

	/*
	 * One POST /v1/embeddings request. The worker thread runs it between generation steps, only once the
	 * engine is idle, so it can never share a backend slot with an active request.
	 */
	struct EmbedJob : public QueuedJobBase {
		std::vector<std::vector<int32_t>> inputs;
		std::vector<std::vector<int32_t>> token_type_ids;
		EmbedPoolMode pool = EmbedPoolMode::Auto;
		bool l2_normalize = true;
		std::vector<std::vector<float>> out; /* one embedding vector per input */
	};

	/*
	 * One POST /v1/rerank (or /rerank) request. Shares the idle-engine scheduling turn
	 * with EmbedJob so rerank batches alternate fairly with chat generation.
	 */
	struct RerankJob : public QueuedJobBase {
		std::string query;
		std::vector<std::string> documents;
		RerankOptions opts;
		RerankResult out;
	};

	/*
	 * Exclusive idle-engine task (used by Cinder Scope counterfactual lookup scoring).
	 * Runs on the worker thread once active generation slots drain, alternating with
	 * generation rounds so chat requests cannot be starved.
	 */
	struct ExclusiveTask : public QueuedJobBase {
		std::function<int(DualGpuEngine &, std::string *)> fn;
		std::atomic<bool> *external_cancel = nullptr;
		bool arm_watchdog = true;

		bool is_cancelled() const override
		{
			return cancel_flag.load(std::memory_order_relaxed) ||
			       (external_cancel &&
			        external_cancel->load(std::memory_order_relaxed));
		}
	};

	ServerOptions            opts_;
	webui::StaticServeConfig webui_cfg_;
	bool                     bound_loopback_ = true;
	http::CorsOriginConfig cors_cfg_;
	std::string              model_alias_;
	BoundListenSocket listen_sock_;
	int                      wake_pipe_[2] = {-1, -1};
	uint16_t                 bound_port_  = 0u;
	bool                     port_file_written_ = false;
	dev_t                    port_file_dev_     = 0;  /* identity of the published --port-file, so stop() */
	ino_t                    port_file_ino_     = 0u; /* removes only its own file */

	std::atomic<Phase>       phase_{Phase::Loading};
	std::atomic<ExecMode>    resolved_mode_{ExecMode::SingleMetal};
	mutable std::mutex       phase_mu_;
	std::condition_variable  phase_cv_;
	std::string              init_error_;
	std::string
		degraded_error_; /* guarded by phase_mu_; why the watchdog degraded the server */
	GpuWatchdog gpu_watchdog_;
	std::string              resolved_fit_reason_;
	std::string              resolved_chat_template_source_;
	std::string              resolved_tool_call_parser_;
	std::shared_ptr<const OllamaShowInfo> cached_ollama_show_;

	struct AudioJob;
	struct TtsJob;
	std::unique_ptr<SessionRuntimeOwner> speech_rt_owner_;
	DualGpuEngine            engine_;
	std::unique_ptr<SttEngine> stt_engine_;
	std::unique_ptr<TtsEngine> tts_engine_;
	std::unique_ptr<ResponsesStore> responses_store_;
	std::thread              worker_thread_;
	std::unique_ptr<scope::ScopeServer> scope_server_;
	std::unique_ptr<ActiveKeepAwake> keep_awake_; /* created in start(), shut down in stop() */
	std::thread              accept_thread_;

	mutable std::mutex queue_mu_;
	std::condition_variable queue_cv_;
	ServeJobQueue<PendingJob> queue_{queue_mu_, queue_cv_};
	ServeJobQueue<EmbedJob> embed_queue_{queue_mu_, queue_cv_};
	ServeJobQueue<RerankJob> rerank_queue_{queue_mu_, queue_cv_};
	ServeJobQueue<AudioJob> audio_queue_{queue_mu_, queue_cv_};
	ServeJobQueue<TtsJob> tts_queue_{queue_mu_, queue_cv_};
	ServeJobQueue<ExclusiveTask> exclusive_queue_{queue_mu_, queue_cv_};
	std::shared_ptr<ExclusiveTask> exclusive_lease_task_; /* guarded by queue_mu_ */
	bool        exclusive_lease_active_ = false;           /* guarded by queue_mu_ */
	std::string exclusive_pause_reason_;                   /* guarded by queue_mu_ */
	std::atomic<bool>        stop_requested_{false};

	/*
	 * Idle release. The worker thread releases the engine (Ready -> Unloading -> Dormant) once it has been idle for
	 * ServerOptions::idle_release_sec, or when POST /v1/memory/release asks, and reloads it (Dormant -> Loading ->
	 * Ready) when an inference request arrives. A request thread touches engine_ (tokenizer, config, stats) only
	 * under an EngineLease, and a release waits for every lease to drop. A running Scope job holds no lease between
	 * its engine steps, so it blocks a release explicitly (ScopeServer::has_active_job()).
	 *
	 * Unless atomic, the state below is guarded by queue_mu_, which also serializes every phase change that leases
	 * and enqueueing depend on (lock order: queue_mu_, then phase_mu_; queue_mu_, then the Scope job manager's lock).
	 */
	class EngineLease {
	public:
		EngineLease() = default;
		~EngineLease() { release(); }
		EngineLease(const EngineLease &)            = delete;
		EngineLease &operator=(const EngineLease &) = delete;

	private:
		friend class CinderServer;
		void release()
		{
			if (srv_) {
				srv_->drop_engine_lease(is_request_);
				srv_ = nullptr;
			}
			keep_awake_.release();
		}
		CinderServer *srv_ = nullptr;
		bool is_request_ =
			false; /* an inference request counts as activity for the idle clock; a status poll does not */
		ActiveKeepAwake::Lease keep_awake_;
	};

	std::condition_variable life_cv_;            /* paired with queue_mu_: request threads waiting for a phase change or a lease drain */
	uint32_t                engine_leases_     = 0u;
	uint32_t                lease_waiters_     = 0u;    /* waking requests waiting for Dormant/Unloading/Loading -> Ready */
	bool                    wake_requested_    = false; /* a request is waiting for the dormant engine to reload */
	bool                    release_requested_ = false; /* POST /v1/memory/release asked the worker to unload */
	/* Ollama keep_alive override of the idle-release policy; guarded by queue_mu_. */
	enum class IdleOverrideMode : uint8_t { Default = 0, DurationSec = 1, Indefinite = 2, UnloadWhenIdle = 3 };
	IdleOverrideMode        idle_override_mode_ = IdleOverrideMode::Default;
	uint32_t                idle_override_sec_  = 0u;
	void apply_keep_alive(const OllamaKeepAlive &ka);
	bool handle_ollama_lifecycle_unload(int fd, const JsonValue &j, bool chat,
	                                    const http::HttpReplyContext &reply_ctx);
	uint64_t                release_declined_  = 0u;    /* release requests the worker refused because work arrived meanwhile */
	uint64_t                unloads_completed_ = 0u;
	uint64_t                phase_epoch_       = 0u;    /* bumped on every phase change, so a waiter never misses an A-B-A change */
	std::atomic<bool>       reloading_{false};          /* Loading is the reload after Dormant (requests wait for it), not the first load */
	std::atomic<bool>       zero_copy_{false};          /* engine_.is_zero_copy() of the resident engine, readable without a lease */
	std::atomic<bool> vision_capable_{
		false}; /* engine_.has_vision() latched on load, survives dormancy for HTTP body cap */
	std::atomic<bool> audio_vlm_capable_{
		false}; /* engine_.has_audio_vlm() latched on load, survives dormancy for HTTP body cap */
	std::atomic<bool> audio_capable_{
		false}; /* dedicated STT (Whisper or Parakeet) model latched on load, survives dormancy */
	std::atomic<bool> tts_capable_{
		false}; /* dedicated TTS model (Qwen3-TTS, Orpheus-3B, or Kokoro-82M) latched on load, survives dormancy */
	std::atomic<int64_t>    last_activity_ns_{0};       /* steady clock: the last request, job or lease start or finish */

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
	std::atomic<uint64_t> rerank_requests_total_{0u};
	std::atomic<uint64_t> audio_requests_total_{0u};
	std::atomic<uint64_t> tts_requests_total_{0u};
	std::atomic<int> active_log_streams_{0};

	/* Shared token trie and thinking tag IDs (built on first use, cleared on unload/stop). */
	std::mutex trie_mu_;
	std::shared_ptr<const TokenTrie> token_trie_;
	std::shared_ptr<const ThinkingTokenIds> thinking_ids_;
	std::shared_ptr<const TokenTrie> token_trie();
	std::shared_ptr<const ThinkingTokenIds> thinking_ids();
	void worker_loop();
	void accept_loop();
	void handle_connection(int client_fd);

	/* Engine lifecycle (see the idle release notes above). */
	int  init_engine_and_scope(std::string *err);
	void finish_engine_load(int rc, const std::string &err);
	void unload_engine_to_dormant();
	bool wake_engine();
	bool begin_engine_release_locked(bool engine_idle);
	void set_phase_locked(Phase next);
	static const char *phase_name(Phase p);
	void touch_activity();
	bool acquire_engine_lease(EngineLease &lease, bool wake);
	/* The 503 message for an inference request that could not get an engine lease. */
	std::string lease_failure_reason() const;
	void on_gpu_watchdog_trip(const GpuWatchdogTripInfo &info);
	void drop_engine_lease(bool is_request);
	int  request_memory_release(std::string &msg);
	bool model_listed() const;

	bool reasoning_enabled_for_model() const;
	std::string format_metrics(bool engine_resident) const;
	std::string format_status_json(bool engine_resident) const;
	std::string format_models_json() const;

	/* What GET /v1/models reports about the loaded model; captured at every load, so it survives Phase::Dormant. */
	struct ModelMetadata {
		bool valid = false;
		uint32_t context_length = 0u; /* the active --context-len */
		uint32_t max_model_len = 0u;  /* the checkpoint's max_seq_len */
		std::string architecture;
		std::string task = "generation";
		bool reasoning = false;
		std::vector<std::string> voices;
	};
	mutable std::mutex meta_mu_;
	ModelMetadata model_meta_;
	std::vector<LoadedLoraInfo> cached_loras_;
	std::vector<std::string>
		live_lora_names_; /* worker-thread only, parallel to opts_.engine.loras */
	std::string format_health_json(int &http_code) const;

	ServeQueuePolicy make_queue_policy_locked(
		std::string full_msg = "inference queue full",
		std::string paused_msg = "server is paused for an exclusive scope job") const;
	void record_job_metrics(const RunStats &st, uint64_t dur_us);

	int  enqueue_and_wait(int fd,
			      const std::shared_ptr<PendingJob> &job,
			      std::string &reject_msg);
	int  enqueue_and_wait_many(int fd,
				   std::vector<std::shared_ptr<PendingJob>> &jobs,
				   std::string &reject_msg,
				   const std::function<bool()> &on_keepalive = {});
	int  enqueue_embed_and_wait(int fd,
				   const std::shared_ptr<EmbedJob> &job,
				   std::string &reject_msg);
	void run_embed_job(const std::shared_ptr<EmbedJob> &job);
	int enqueue_rerank_and_wait(int fd, const std::shared_ptr<RerankJob> &job,
	                            std::string &reject_msg);
	void run_rerank_job(const std::shared_ptr<RerankJob> &job);
	int enqueue_audio_and_wait(int fd, const std::shared_ptr<AudioJob> &job,
	                           const std::function<bool(const std::string &)> &on_delta,
	                           const std::function<bool()> &on_keepalive,
	                           std::string &reject_msg);
	void run_audio_job(const std::shared_ptr<AudioJob> &job);
	int
	enqueue_tts_and_wait(int fd, const std::shared_ptr<TtsJob> &job,
	                     const std::function<bool(const std::vector<float> &)> &on_pcm_chunk,
	                     std::string &reject_msg);
	void run_tts_job(const std::shared_ptr<TtsJob> &job);
	int run_exclusive_engine_task(std::function<int(DualGpuEngine &, std::string *)> fn,
	                              std::atomic<bool> *cancel_flag, std::string *err,
	                              bool arm_watchdog = true);
	int  run_exclusive_lease_task(const std::string &pause_reason,
				      std::function<int(DualGpuEngine &, std::string *)> fn,
				      std::atomic<bool> *cancel_flag,
				      std::string *err);
	int  run_internal_generate(const GenerateRequest &req,
				   std::string &text_out,
				   std::string *err);
	void execute_exclusive_task(const std::shared_ptr<ExclusiveTask> &task);
	/* One active-request lease (inert when keep-awake is disabled or the server is not started). */
	ActiveKeepAwake::Lease keep_awake_lease();
	/*
	 * Shared across OpenAI chat/completions, Anthropic /v1/messages, OpenAI /v1/responses, and Ollama
	 * /api/chat + /api/generate: unified request intake, sampling/grammar/tool/thinking/media resolution,
	 * LoRA parsing, multi-choice PendingJob construction, and Scope hook attachment.
	 */
	struct GenerationIntakeSpec;
	struct PreparedGenerationIntake;

	/* Error envelope of a rejected request: {"error":{...}} (OpenAI) or {"type":"error","error":{...}} (Anthropic). */
	enum class ApiErrorStyle : uint8_t {
		OpenAi = 0,
		Anthropic = 1,
		Ollama = 2, /* {"error": "..."} */
	};

	bool acquire_ready_inference_lease(int fd, EngineLease &lease,
	                                   const http::HttpReplyContext &reply_ctx,
	                                   ApiErrorStyle style = ApiErrorStyle::OpenAi);
	bool parse_ready_json_request(int fd, const std::string &body, JsonValue &out,
	                              EngineLease &lease, const http::HttpReplyContext &reply_ctx,
	                              ApiErrorStyle style = ApiErrorStyle::OpenAi);
	/*
	 * Per-request thinking budget: the effective cap on <think> tokens (-1: unlimited) and whether <think> is
	 * forbidden outright. resolve_thinking_plan applies the precedence explicit budget (budget_tokens /
	 * thinking_token_budget) > symbolic reasoning effort > ServerOptions::thinking_token_budget, and returns 0 or
	 * 400 with the reason in err. compose_thinking_constraint wraps `inner` (a grammar constraint or null) in a
	 * ThinkingBudgetConstraint whenever the plan is active, and returns `inner` untouched otherwise.
	 */
	struct ThinkingPlan {
		int32_t max_thinking_tokens = -1;
		bool strict_thinking = false;
	};
	int resolve_thinking_plan(int32_t explicit_budget, std::string_view effort,
	                          bool enable_thinking, ThinkingPlan &plan, std::string &err) const;
	std::shared_ptr<TokenConstraint>
	compose_thinking_constraint(const ThinkingPlan &plan, bool enable_thinking,
	                            const std::vector<int32_t> &prompt_ids,
	                            std::shared_ptr<TokenConstraint> inner);
	/* Returns 0, or the HTTP status of a rejected request with the reason in err. */
	int prepare_generation_intake(const GenerationIntakeSpec &spec,
	                              PreparedGenerationIntake &out, std::string &err);

	void handle_chat_completions(int fd, const std::string &body,
	                             const std::unordered_map<std::string, std::string> &headers,
	                             const http::HttpReplyContext &reply_ctx);
	void handle_completions(int fd, const std::string &body,
	                        const std::unordered_map<std::string, std::string> &headers,
	                        const http::HttpReplyContext &reply_ctx);
	void handle_embeddings(int fd, const std::string &body,
	                       const http::HttpReplyContext &reply_ctx);
	void handle_rerank(int fd, const std::string &body,
	                   const http::HttpReplyContext &reply_ctx);
	void handle_audio_transcription(int fd, const std::string &body,
	                                const std::unordered_map<std::string, std::string> &headers,
	                                bool translate, const http::HttpReplyContext &reply_ctx);
	void handle_audio_speech(int fd, const std::string &body,
	                         const std::unordered_map<std::string, std::string> &headers,
	                         const http::HttpReplyContext &reply_ctx);
	void handle_audio_voices_list(int fd, const http::HttpReplyContext &reply_ctx);
	void handle_audio_voices_create(int fd, const std::string &body,
	                                const std::unordered_map<std::string, std::string> &headers,
	                                const http::HttpReplyContext &reply_ctx);
	void handle_audio_voices_delete(int fd, const std::string &voice_name,
	                                const http::HttpReplyContext &reply_ctx);
	void handle_anthropic_messages(int fd, const std::string &body,
	                               const std::unordered_map<std::string, std::string> &headers,
	                               const http::HttpReplyContext &reply_ctx);
	void handle_anthropic_count_tokens(int fd, const std::string &body,
	                                   const http::HttpReplyContext &reply_ctx);
	void handle_tokenize(int fd, const std::string &body,
	                     const http::HttpReplyContext &reply_ctx);
	void handle_detokenize(int fd, const std::string &body,
	                       const http::HttpReplyContext &reply_ctx);
	void handle_responses(int fd, const std::string &body,
	                      const std::unordered_map<std::string, std::string> &headers,
	                      const http::HttpReplyContext &reply_ctx);
	void handle_responses_get(int fd, const std::string &id,
	                          const http::HttpReplyContext &reply_ctx);
	void handle_responses_delete(int fd, const std::string &id,
	                             const http::HttpReplyContext &reply_ctx);
	void handle_responses_input_items(int fd, const std::string &id, const std::string &query,
	                                  const http::HttpReplyContext &reply_ctx);
	void handle_slots_list(int fd, const http::HttpReplyContext &reply_ctx);
	void handle_slot_action(int fd, const std::string &slot_id_str, const std::string &query,
	                        const std::string &body, const http::HttpReplyContext &reply_ctx);
	void handle_loras_list(int fd, const http::HttpReplyContext &reply_ctx);
	void handle_loras_load(int fd, const std::string &body,
	                       const std::unordered_map<std::string, std::string> &headers,
	                       const http::HttpReplyContext &reply_ctx);
	void handle_loras_delete(int fd, const std::string &name,
	                         const std::unordered_map<std::string, std::string> &headers,
	                         const http::HttpReplyContext &reply_ctx);
	bool require_logs_loopback(int fd,
	                           const std::unordered_map<std::string, std::string> &headers,
	                           const http::HttpReplyContext &reply_ctx,
	                           const char *endpoint_label);
	void handle_logs_list(int fd, const std::string &query,
	                      const std::unordered_map<std::string, std::string> &headers,
	                      const http::HttpReplyContext &reply_ctx);
	void handle_logs_stream(int fd, const std::string &query,
	                        const std::unordered_map<std::string, std::string> &headers,
	                        const http::HttpReplyContext &reply_ctx);
	void handle_logs_config(int fd, const std::string &body,
	                        const std::unordered_map<std::string, std::string> &headers,
	                        const http::HttpReplyContext &reply_ctx);
	int parse_request_lora_selection(const JsonValue &j, GenerateRequest &req,
	                                 std::string &err) const;
	bool reject_explicit_lora_selection(int fd, const JsonValue &j, ApiErrorStyle style,
	                                    const char *route_label,
	                                    const http::HttpReplyContext &reply_ctx) const;

	/* Ollama-compatible /api routes (engine/server_ollama.h); defined at the end of server.cpp. */
	void handle_ollama_tags(int fd, const http::HttpReplyContext &reply_ctx);
	void handle_ollama_ps(int fd, const http::HttpReplyContext &reply_ctx);
	void handle_ollama_show(int fd, const std::string &body,
	                        const http::HttpReplyContext &reply_ctx);
	void handle_ollama_chat(int fd, const std::string &body,
	                        const std::unordered_map<std::string, std::string> &headers,
	                        const http::HttpReplyContext &reply_ctx);
	void handle_ollama_generate(int fd, const std::string &body,
	                            const std::unordered_map<std::string, std::string> &headers,
	                            const http::HttpReplyContext &reply_ctx);
	void handle_ollama_embed(int fd, const std::string &body, bool legacy,
	                         const http::HttpReplyContext &reply_ctx);
	/* Shared by /api/chat and /api/generate: runs prepared and streams / collects the reply. */
	struct OllamaGeneration;
	void run_ollama_generation(int fd, OllamaGeneration &g,
	                           const http::HttpReplyContext &reply_ctx);
	void list_ollama_models(std::vector<OllamaModelEntry> &out, bool resident_only);
	std::shared_ptr<const OllamaShowInfo> build_ollama_show_info(bool has_tools) const;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SERVER_H */
