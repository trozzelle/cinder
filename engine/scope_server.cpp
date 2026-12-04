/*
 * Cinder Scope: engine/scope_server.cpp
 *
 * Loopback-only HTTP/SSE router for /scope/api/... and request-level
 * telemetry hook attachment.
 */
#include "scope_server.h"

#include "json.h"
#include "scheduler.h"
#include "tokenizer.h"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <sys/socket.h>
#include <utility>

namespace cinder::scope {

namespace {

int hex_val(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return 10 + (c - 'a');
	if (c >= 'A' && c <= 'F')
		return 10 + (c - 'A');
	return -1;
}

std::string url_decode(std::string_view sv)
{
	std::string out;
	out.reserve(sv.size());
	for (size_t i = 0u; i < sv.size(); ++i) {
		char c = sv[i];
		if (c == '+') {
			out.push_back(' ');
		} else if (c == '%' && i + 2u < sv.size()) {
			int hi = hex_val(sv[i + 1u]);
			int lo = hex_val(sv[i + 2u]);
			if (hi >= 0 && lo >= 0) {
				out.push_back(static_cast<char>((hi << 4) | lo));
				i += 2u;
			} else {
				out.push_back(c);
			}
		} else {
			out.push_back(c);
		}
	}
	return out;
}

std::string to_lower_ascii(std::string_view sv)
{
	std::string out;
	out.reserve(sv.size());
	for (unsigned char c : sv)
		out.push_back(static_cast<char>(std::tolower(c)));
	return out;
}

bool write_all_fd(int fd, const char *data, size_t len)
{
	size_t off = 0u;
	while (off < len) {
		ssize_t n = ::send(fd, data + off, len - off, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		if (n == 0)
			return false;
		off += static_cast<size_t>(n);
	}
	return true;
}

void send_json_response(int fd, int status, const char *reason, const std::string &body)
{
	char hdr[512];
	int  n = std::snprintf(hdr,
                           sizeof(hdr),
                           "HTTP/1.1 %d %s\r\n"
                           "Content-Type: application/json\r\n"
                           "Content-Length: %zu\r\n"
                           "Connection: close\r\n"
                           "Access-Control-Allow-Origin: *\r\n"
                           "\r\n",
                           status,
                           reason,
                           body.size());
	if (n > 0) {
		(void)write_all_fd(fd, hdr, static_cast<size_t>(n));
		if (!body.empty())
			(void)write_all_fd(fd, body.data(), body.size());
	}
}

std::string make_detail_json(const std::string &detail)
{
	JsonValue obj = JsonValue::make_object();
	obj["detail"] = JsonValue(detail);
	return json_stringify(obj);
}

bool is_truthy_param(const std::unordered_map<std::string, std::string> &params, const char *key)
{
	auto it = params.find(key);
	if (it == params.end() || it->second.empty())
		return false;
	std::string v = to_lower_ascii(it->second);
	return v != "0" && v != "false" && v != "off" && v != "no";
}

} /* namespace */

std::unordered_map<std::string, std::string> parse_query_params(std::string_view query)
{
	std::unordered_map<std::string, std::string> out;
	if (!query.empty() && query.front() == '?')
		query.remove_prefix(1u);
	size_t pos = 0u;
	while (pos < query.size()) {
		size_t           amp  = query.find('&', pos);
		std::string_view pair = (amp == std::string_view::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
		if (!pair.empty()) {
			size_t eq = pair.find('=');
			if (eq == std::string_view::npos) {
				out[url_decode(pair)] = "";
			} else {
				out[url_decode(pair.substr(0u, eq))] = url_decode(pair.substr(eq + 1u));
			}
		}
		if (amp == std::string_view::npos)
			break;
		pos = amp + 1u;
	}
	return out;
}

bool is_loopback_peer_addr(const struct sockaddr *sa, socklen_t len)
{
	if (!sa)
		return false;
	if (sa->sa_family == AF_UNIX)
		return true;
	if (sa->sa_family == AF_INET) {
		if (len < sizeof(struct sockaddr_in))
			return false;
		const auto *sin  = reinterpret_cast<const struct sockaddr_in *>(sa);
		uint32_t    addr = ntohl(sin->sin_addr.s_addr);
		return (addr >> 24) == 127u;
	}
	if (sa->sa_family == AF_INET6) {
		if (len < sizeof(struct sockaddr_in6))
			return false;
		const auto *sin6 = reinterpret_cast<const struct sockaddr_in6 *>(sa);
		if (IN6_IS_ADDR_LOOPBACK(&sin6->sin6_addr))
			return true;
		if (IN6_IS_ADDR_V4MAPPED(&sin6->sin6_addr)) {
			uint32_t v4 = 0u;
			std::memcpy(&v4, &sin6->sin6_addr.s6_addr[12], sizeof(v4));
			return (ntohl(v4) >> 24) == 127u;
		}
		return false;
	}
	return false;
}

bool is_loopback_peer(int fd)
{
	struct sockaddr_storage ss {};
	socklen_t               slen = sizeof(ss);
	if (::getpeername(fd, reinterpret_cast<struct sockaddr *>(&ss), &slen) != 0)
		return false;
	return is_loopback_peer_addr(reinterpret_cast<const struct sockaddr *>(&ss), slen);
}

ScopeRequestHeaders parse_scope_headers(const std::unordered_map<std::string, std::string> &headers)
{
	ScopeRequestHeaders out;
	auto                it = headers.find("x-scope-trace");
	if (it != headers.end()) {
		std::string v = to_lower_ascii(it->second);
		out.trace     = (v == "on" || v == "1" || v == "true");
	}
	auto cit = headers.find("x-scope-trace-client");
	if (cit != headers.end())
		out.client_id = cit->second;
	return out;
}

ScopeServer::RequestHookGuard::RequestHookGuard(ScopeLiveHub                       *hub,
                                                std::string                         client_id,
                                                std::string                         rid,
                                                std::shared_ptr<std::atomic<uint32_t>> token_count)
    : hub_(hub), client_id_(std::move(client_id)), rid_(std::move(rid)), token_count_(std::move(token_count)), active_(true)
{
}

ScopeServer::RequestHookGuard::~RequestHookGuard()
{
	finish();
}

ScopeServer::RequestHookGuard::RequestHookGuard(RequestHookGuard &&other) noexcept
    : hub_(other.hub_)
    , client_id_(std::move(other.client_id_))
    , rid_(std::move(other.rid_))
    , token_count_(std::move(other.token_count_))
    , active_(other.active_)
{
	other.active_ = false;
	other.hub_    = nullptr;
}

ScopeServer::RequestHookGuard &ScopeServer::RequestHookGuard::operator=(RequestHookGuard &&other) noexcept
{
	if (this != &other) {
		finish();
		hub_          = other.hub_;
		client_id_    = std::move(other.client_id_);
		rid_          = std::move(other.rid_);
		token_count_  = std::move(other.token_count_);
		active_       = other.active_;
		other.active_ = false;
		other.hub_    = nullptr;
	}
	return *this;
}

void ScopeServer::RequestHookGuard::finish()
{
	if (!active_ || !hub_)
		return;
	active_          = false;
	uint32_t n_tok   = token_count_ ? token_count_->load(std::memory_order_relaxed) : 0u;
	hub_->broadcast_end(client_id_, rid_, n_tok, rid_);
}

ScopeServer::ScopeServer(uint32_t heartbeat_ms) : hub_(heartbeat_ms) {}

ScopeServer::~ScopeServer()
{
	shutdown();
}

void ScopeServer::handle_http(int                        fd,
                              const std::string         &method,
                              const std::string         &path,
                              const std::string         &query,
                              const std::string         &body,
                              const ScopeStatusSnapshot &snap,
                              std::atomic<bool>         &stop_requested)
{
	(void)body;
	if (!is_loopback_peer(fd)) {
		send_json_response(fd, 403, "Forbidden", make_detail_json("scope API is loopback-only"));
		return;
	}

	if (!snap.ready) {
		send_json_response(fd, 503, "Service Unavailable", make_detail_json("server not ready"));
		return;
	}

	if (method == "GET" && path == "/scope/api/status") {
		JsonValue root  = JsonValue::make_object();
		root["engine"]  = JsonValue(std::string("cinder"));
		root["version"] = JsonValue(snap.version);
		root["caps"]    = JsonValue::make_array();
		root["active"]  = JsonValue(static_cast<int64_t>(snap.active_requests));
		JsonValue models = JsonValue::make_array();
		JsonValue chat   = JsonValue::make_object();
		if (!snap.model_name.empty()) {
			JsonValue m = JsonValue::make_object();
			m["name"]   = JsonValue(snap.model_name);
			models.push_back(std::move(m));

			JsonValue c          = JsonValue::make_object();
			c["reasoning"]       = JsonValue(snap.reasoning);
			c["thinking_format"] = snap.thinking_format.empty() ? JsonValue(nullptr) : JsonValue(snap.thinking_format);
			c["tested"]          = JsonValue(true);
			c["edit"]            = JsonValue(false);
			chat[snap.model_name] = std::move(c);
		}
		root["models"] = std::move(models);
		root["chat"]   = std::move(chat);

		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (method == "GET" && path == "/scope/api/live") {
		auto        params       = parse_query_params(query);
		std::string client_id    = params.count("client") ? params["client"] : "";
		bool        want_experts = is_truthy_param(params, "experts");
		bool        want_lens    = is_truthy_param(params, "lens");
		bool        want_writes  = is_truthy_param(params, "writes");
		uint64_t    sub_id       = hub_.subscribe(client_id, want_experts, want_lens, want_writes, fd);
		if (sub_id == 0u) {
			send_json_response(fd, 503, "Service Unavailable", make_detail_json("too many live scope subscribers"));
			return;
		}
		hub_.serve_sse_loop(sub_id, stop_requested);
		return;
	}

	if (path == "/scope/api/jobs" || path == "/scope/api/lens" || path == "/scope/api/lens/layers" ||
	    path == "/scope/api/lens/use" || path == "/scope/api/lens/learn" || path == "/scope/api/concepts" ||
	    path == "/scope/api/concept/learn" || path == "/scope/api/concept/calibrate" ||
	    path == "/scope/api/concept/delete" || path == "/scope/api/steering" ||
	    path.rfind("/scope/api/steering/", 0u) == 0u || path == "/scope/api/steer" ||
	    path == "/scope/api/steer/words" || path == "/scope/api/model/link" || path == "/scope/api/lookup" ||
	    path.rfind("/scope/api/experts/", 0u) == 0u || path.rfind("/scope/api/traces/", 0u) == 0u ||
	    path.rfind("/scope/api/jobs/", 0u) == 0u) {
		send_json_response(fd, 501, "Not Implemented", make_detail_json("not available in this build"));
		return;
	}

	send_json_response(fd, 404, "Not Found", make_detail_json("unknown scope endpoint"));
}

ScopeServer::RequestHookGuard ScopeServer::attach_request_hooks(
    const std::unordered_map<std::string, std::string> &headers,
    const std::string                                  &model_name,
    const Tokenizer                                    &tok,
    GenerateRequest                                    &req,
    std::function<void(uint32_t)>                      &on_prefill,
    std::function<void(const ScopeTokenEvent &)>       &on_token,
    bool                                                peer_is_loopback)
{
	if (!peer_is_loopback)
		return RequestHookGuard{};
	ScopeRequestHeaders hdrs = parse_scope_headers(headers);
	if (!hdrs.trace)
		return RequestHookGuard{};

	auto plan = req.scope_plan ? std::make_shared<ScopePlan>(*req.scope_plan) : std::make_shared<ScopePlan>();
	plan->flags |= kScopeCaptureTokenStats;
	req.scope_plan = std::move(plan);
	std::string rid         = "cinder-" + std::to_string(next_rid_.fetch_add(1u, std::memory_order_relaxed));
	auto        token_count = std::make_shared<std::atomic<uint32_t>>(0u);
	std::string client_id   = hdrs.client_id;

	hub_.broadcast_start(client_id, rid, model_name);

	ScopeLiveHub *hub_ptr = &hub_;
	on_prefill            = [hub_ptr, client_id, rid](uint32_t read) {
        hub_ptr->broadcast_prefill(client_id, rid, read);
	};
	on_token = [hub_ptr, client_id, rid, &tok, token_count](const ScopeTokenEvent &ev) {
		token_count->fetch_add(1u, std::memory_order_relaxed);
		hub_ptr->broadcast_token(client_id, rid, ev, tok);
	};

	return RequestHookGuard(hub_ptr, std::move(client_id), std::move(rid), std::move(token_count));
}

void ScopeServer::shutdown()
{
	hub_.shutdown();
}

} /* namespace cinder::scope */
