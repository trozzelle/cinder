/*
 * Cinder Scope: engine/scope_server.h
 *
 * Loopback-only HTTP/SSE router for /scope/api/... and request-level
 * telemetry hook attachment for inference endpoints.
 */
#ifndef CINDER_ENGINE_SCOPE_SERVER_H
#define CINDER_ENGINE_SCOPE_SERVER_H

#include "scope_live.h"
#include "scope_types.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unordered_map>

namespace cinder {
struct GenerateRequest;
class Tokenizer;
}

namespace cinder::scope {

struct ScopeRequestHeaders {
	bool        trace = false;
	std::string client_id;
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
ScopeRequestHeaders                          parse_scope_headers(const std::unordered_map<std::string, std::string> &headers);

class ScopeServer {
public:
	class RequestHookGuard {
	public:
		RequestHookGuard() = default;
		RequestHookGuard(ScopeLiveHub                       *hub,
		                 std::string                         client_id,
		                 std::string                         rid,
		                 std::shared_ptr<std::atomic<uint32_t>> token_count);
		~RequestHookGuard();

		RequestHookGuard(const RequestHookGuard &)            = delete;
		RequestHookGuard &operator=(const RequestHookGuard &) = delete;
		RequestHookGuard(RequestHookGuard &&other) noexcept;
		RequestHookGuard &operator=(RequestHookGuard &&other) noexcept;

		void finish();
		bool active() const { return active_; }

	private:
		ScopeLiveHub                          *hub_ = nullptr;
		std::string                            client_id_;
		std::string                            rid_;
		std::shared_ptr<std::atomic<uint32_t>> token_count_;
		bool                                   active_ = false;
	};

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
	                 std::atomic<bool>         &stop_requested);

	RequestHookGuard attach_request_hooks(const std::unordered_map<std::string, std::string> &headers,
	                                      const std::string                                  &model_name,
	                                      const Tokenizer                                    &tok,
	                                      GenerateRequest                                    &req,
	                                      std::function<void(uint32_t)>                      &on_prefill,
	                                      std::function<void(const ScopeTokenEvent &)>       &on_token,
	                                      bool                                                peer_is_loopback = true);

	void          shutdown();
	ScopeLiveHub &hub() { return hub_; }

private:
	ScopeLiveHub          hub_;
	std::atomic<uint64_t> next_rid_{1u};
};

} /* namespace cinder::scope */

#endif /* CINDER_ENGINE_SCOPE_SERVER_H */
