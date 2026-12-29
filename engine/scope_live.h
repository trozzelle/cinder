/*
 * Cinder Scope: engine/scope_live.h
 *
 * Thread-safe loopback SSE fan-out hub for live mechanistic interpretability
 * telemetry (start, prefill, token, end) with bounded per-subscriber queues
 * and configurable keepalive heartbeats.
 */
#ifndef CINDER_ENGINE_SCOPE_LIVE_H
#define CINDER_ENGINE_SCOPE_LIVE_H

#include "core/scope_types.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace cinder {
class Tokenizer;
}

namespace cinder::scope {
bool is_fd_disconnected(int fd);


std::string format_start_event(const std::string &rid,
                               const std::string &model,
                               const std::string &edit_of = "",
                               int32_t            edit_at = -1);
std::string format_prefill_event(const std::string &rid, uint32_t read);
std::string format_token_event(const std::string     &rid,
                               const ScopeTokenEvent &ev,
                               const Tokenizer       &tok,
                               bool                   include_experts = true,
                               bool                   include_lens    = true,
                               bool                   include_writes  = true);
std::string format_end_event(const std::string &rid, uint32_t n_tokens, const std::string &trace_id);
std::string format_capped_event(const std::string &rid, uint32_t tokens);
std::string format_lookup_event(const std::string &ask,
                                uint32_t           reading,
                                double             done,
                                double             next,
                                double             elapsed,
                                double             expect);

class ScopeLiveHub {
public:
	static constexpr size_t kMaxPendingFrames = 512u;
	static constexpr size_t kMaxSubscribers   = 16u;

	explicit ScopeLiveHub(uint32_t heartbeat_ms = 15000u);
	~ScopeLiveHub();

	ScopeLiveHub(const ScopeLiveHub &)            = delete;
	ScopeLiveHub &operator=(const ScopeLiveHub &) = delete;

	uint64_t subscribe(const std::string &client_id,
	                   bool               want_experts,
	                   bool               want_lens,
	                   bool               want_writes,
	                   int                fd);

	void serve_sse_loop(uint64_t sub_id, std::atomic<bool> &server_stop, const std::string &cors_origin = "");
	void unsubscribe(uint64_t sub_id);

	void broadcast_start(const std::string &client_id,
	                     const std::string &rid,
	                     const std::string &model,
	                     const std::string &edit_of = "",
	                     int32_t            edit_at = -1);
	void broadcast_prefill(const std::string &client_id, const std::string &rid, uint32_t read);
	void broadcast_token(const std::string     &client_id,
	                     const std::string     &rid,
	                     const ScopeTokenEvent &ev,
	                     const Tokenizer       &tok);
	void broadcast_end(const std::string &client_id,
	                   const std::string &rid,
	                   uint32_t           n_tokens,
	                   const std::string &trace_id);
	void broadcast_capped(const std::string &client_id, const std::string &rid, uint32_t tokens);
	void broadcast_lookup(const std::string &client_id,
	                      const std::string &ask,
	                      uint32_t           reading,
	                      double             done,
	                      double             next,
	                      double             elapsed,
	                      double             expect);

	void   shutdown();
	size_t active_subscriber_count() const;
	uint32_t client_capture_flags(const std::string &client_id) const;

private:
	struct PendingFrame {
		std::string json;
		bool        lifecycle = false;
	};

	struct Subscriber {
		uint64_t                 id = 0u;
		std::string              client_id;
		bool                     want_experts = false;
		bool                     want_lens    = false;
		bool                     want_writes  = false;
		int                      fd           = -1;
		std::mutex               mu;
		std::condition_variable  cv;
		std::deque<PendingFrame> queue;
		bool                     closed = false;
	};

	static void enqueue_to_subscriber(const std::shared_ptr<Subscriber> &sub, std::string json, bool lifecycle);
	void        enqueue_to_client(const std::string &client_id, const std::string &json, bool lifecycle);

	uint32_t                                              heartbeat_ms_ = 15000u;
	std::atomic<bool>                                     stop_requested_{false};
	mutable std::mutex                                    mu_;
	uint64_t                                              next_sub_id_ = 1u;
	std::unordered_map<uint64_t, std::shared_ptr<Subscriber>> subscribers_;
};

} /* namespace cinder::scope */

#endif /* CINDER_ENGINE_SCOPE_LIVE_H */
