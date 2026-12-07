/*
 * Cinder Scope: engine/scope_server.cpp
 *
 * Loopback-only HTTP/SSE router for /scope/api/... and request-level
 * telemetry hook attachment + async SQLite trace persistence.
 */
#include "scope_server.h"

#include "json.h"
#include "scheduler.h"
#include "scope_store.h"
#include "scope_steer.h"
#include "tokenizer.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <netinet/in.h>
#include <sys/socket.h>
#include <cmath>
#include <set>
#include <unordered_map>
#include <utility>

namespace cinder::scope {

namespace {

namespace fs = std::filesystem;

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

std::string url_decode(std::string_view sv, bool plus_as_space = true)
{
	std::string out;
	out.reserve(sv.size());
	for (size_t i = 0u; i < sv.size(); ++i) {
		char c = sv[i];
		if (plus_as_space && c == '+') {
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

thread_local std::string g_scope_reply_origin;

struct ScopedScopeReplyOrigin {
	std::string prev;
	explicit ScopedScopeReplyOrigin(std::string next) : prev(std::move(g_scope_reply_origin))
	{
		g_scope_reply_origin = std::move(next);
	}
	~ScopedScopeReplyOrigin() { g_scope_reply_origin = std::move(prev); }
	ScopedScopeReplyOrigin(const ScopedScopeReplyOrigin &)            = delete;
	ScopedScopeReplyOrigin &operator=(const ScopedScopeReplyOrigin &) = delete;
};

void send_scope_response(int                fd,
                         int                status,
                         const char        *reason,
                         const char        *content_type,
                         const std::string &body,
                         bool               is_preflight = false)
{
	std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
	if (content_type && content_type[0] != '\0') {
		hdr += "Content-Type: ";
		hdr += content_type;
		hdr += "\r\n";
	}
	hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
	if (!g_scope_reply_origin.empty() &&
	    g_scope_reply_origin.find('\r') == std::string::npos &&
	    g_scope_reply_origin.find('\n') == std::string::npos) {
		hdr += "Access-Control-Allow-Origin: " + g_scope_reply_origin + "\r\n";
		hdr += "Vary: Origin\r\n";
		if (is_preflight) {
			hdr += "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n";
			hdr += "Access-Control-Allow-Headers: Content-Type, X-Scope-Trace, X-Scope-Trace-Client, "
			       "X-Scope-Steer, X-Scope-Edit\r\n";
		}
	}
	hdr += "Connection: close\r\n\r\n";
	(void)write_all_fd(fd, hdr.data(), hdr.size());
	if (!body.empty())
		(void)write_all_fd(fd, body.data(), body.size());
}

void send_json_response(int fd, int status, const char *reason, const std::string &body)
{
	send_scope_response(fd, status, reason, "application/json", body, false);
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

bool parse_nonneg_u32(std::string_view sv, uint32_t &out)
{
	if (sv.empty())
		return false;
	uint64_t acc = 0u;
	for (unsigned char c : sv) {
		if (c < '0' || c > '9')
			return false;
		acc = acc * 10u + static_cast<uint64_t>(c - '0');
		if (acc > 0xFFFFFFFFull)
			return false;
	}
	out = static_cast<uint32_t>(acc);
	return true;
}

bool parse_clamped_i64(std::string_view sv, int64_t lo, int64_t hi, int64_t &out)
{
	if (sv.empty())
		return false;
	std::string tmp(sv);
	char *endp = nullptr;
	errno = 0;
	long long val = std::strtoll(tmp.c_str(), &endp, 10);
	if (endp == tmp.c_str() || *endp != '\0')
		return false;
	if (errno == ERANGE)
		val = (tmp[0] == '-') ? lo : hi;
	if (val < lo)
		val = lo;
	if (val > hi)
		val = hi;
	out = static_cast<int64_t>(val);
	return true;
}

bool parse_trace_routing_id(const std::string &path, std::string &raw_id_out)
{
	static constexpr std::string_view kPrefix = "/scope/api/traces/";
	static constexpr std::string_view kSuffix = "/routing";
	if (path.size() <= kPrefix.size() + kSuffix.size())
		return false;
	if (path.compare(0u, kPrefix.size(), kPrefix) != 0)
		return false;
	if (path.compare(path.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0)
		return false;
	std::string_view mid(path.data() + kPrefix.size(), path.size() - kPrefix.size() - kSuffix.size());
	if (mid.empty() || mid.find('/') != std::string_view::npos)
		return false;
	raw_id_out.assign(mid);
	return true;
}

bool match_job_action_path(const std::string &path,
                           std::string_view   suffix,
                           std::string       &job_id_out,
                           bool              &bad_id_out)
{
	static constexpr std::string_view kPrefix = "/scope/api/jobs/";
	bad_id_out                                = false;
	if (path.size() < kPrefix.size() + suffix.size())
		return false;
	if (path.compare(0u, kPrefix.size(), kPrefix) != 0)
		return false;
	if (path.compare(path.size() - suffix.size(), suffix.size(), suffix) != 0)
		return false;
	std::string_view mid(path.data() + kPrefix.size(), path.size() - kPrefix.size() - suffix.size());
	if (mid.empty() || mid.find('/') != std::string_view::npos) {
		bad_id_out = true;
		return true;
	}
	std::string decoded = url_decode(mid, false);
	if (decoded.empty() || decoded == "." || decoded == ".." ||
	    decoded.find('/') != std::string::npos || decoded.find('\0') != std::string::npos) {
		bad_id_out = true;
		return true;
	}
	job_id_out = std::move(decoded);
	return true;
}

void send_job_errno(int fd, int rc, const std::string &err, const char *fallback)
{
	const std::string msg = err.empty() ? std::string(fallback ? fallback : "scope job error") : err;
	if (rc == -EINVAL)
		send_json_response(fd, 400, "Bad Request", make_detail_json(msg));
	else if (rc == -ENOENT)
		send_json_response(fd, 404, "Not Found", make_detail_json(msg));
	else if (rc == -EEXIST)
		send_json_response(fd, 409, "Conflict", make_detail_json(msg));
	else if (rc == -ENODEV)
		send_json_response(fd, 503, "Service Unavailable", make_detail_json(msg));
	else
		send_json_response(fd, 500, "Internal Server Error", make_detail_json(msg));
}

bool parse_opt_string_field(const JsonValue &obj, const char *key, std::string &out, std::string &err_out)
{
	const JsonValue *v = obj.find(key);
	if (!v || v->is_null())
		return true;
	if (!v->is_string()) {
		err_out = std::string("'") + key + "' must be a string";
		return false;
	}
	out = v->as_string();
	return true;
}

bool parse_opt_u32_field(const JsonValue &obj, const char *key, bool positive_only, uint32_t &out, std::string &err_out)
{
	const JsonValue *v = obj.find(key);
	if (!v || v->is_null())
		return true;
	if (!v->is_int()) {
		err_out = std::string("'") + key + "' must be an integer";
		return false;
	}
	const int64_t val = v->as_int();
	const int64_t min_val = positive_only ? 1 : 0;
	if (val < min_val || val > 0xFFFFFFFFll) {
		err_out = std::string("'") + key + (positive_only ? "' must be a positive 32-bit integer"
								 : "' must be a non-negative 32-bit integer");
		return false;
	}
	out = static_cast<uint32_t>(val);
	return true;
}

bool parse_opt_origin_field(const JsonValue &obj, std::string &out, std::string &err_out)
{
	const JsonValue *v = obj.find("origin");
	if (!v || v->is_null())
		return true;
	if (!v->is_string()) {
		err_out = "'origin' must be a string";
		return false;
	}
	const std::string &s = v->as_string();
	if (s != "pi" && s != "cli") {
		err_out = "'origin' must be \"pi\" or \"cli\"";
		return false;
	}
	out = s;
	return true;
}

bool is_safe_lens_name(const std::string &name)
{
	if (name.empty() || name == "." || name == "..")
		return false;
	for (char c : name) {
		if (c == '/' || c == '\\' || c == '\0')
			return false;
	}
	return true;
}

uint32_t scope_depth_count_cfg(const ModelConfig &cfg)
{
	return cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
}

uint32_t scope_moe_layer_count_cfg(const ModelConfig &cfg, uint32_t n_depth)
{
	if (!cfg.is_moe() || cfg.n_experts_used == 0u)
		return 0u;
	if (cfg.is_inkling2())
		return n_depth;
	return (n_depth > cfg.first_k_dense_replace) ? (n_depth - cfg.first_k_dense_replace) : 0u;
}

} /* namespace */

struct ScopeServer::RequestHookGuard::TraceState {
	std::mutex                            mu;
	std::atomic<uint32_t>                 total_tokens{0u};
	ScopeTraceWrite                       trace;
	uint32_t                              cap_tokens = 16384u;
	bool                                  has_first_tok = false;
	std::chrono::steady_clock::time_point first_tok_time{};
	std::chrono::steady_clock::time_point last_tok_time{};
	bool                                  capped_sent = false;
};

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
				out[url_decode(pair, true)] = "";
			} else {
				out[url_decode(pair.substr(0u, eq), true)] = url_decode(pair.substr(eq + 1u), true);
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

static bool has_ctl_or_ws(std::string_view sv)
{
	for (unsigned char c : sv) {
		if (c <= 0x20u || c >= 0x7Fu)
			return true;
	}
	return false;
}

static bool is_valid_port_str(std::string_view port_sv)
{
	if (port_sv.empty() || port_sv.size() > 5u)
		return false;
	uint32_t port = 0u;
	for (unsigned char c : port_sv) {
		if (c < '0' || c > '9')
			return false;
		port = port * 10u + static_cast<uint32_t>(c - '0');
	}
	return port >= 1u && port <= 65535u;
}

bool is_loopback_host_header(std::string_view host)
{
	if (host.empty() || has_ctl_or_ws(host))
		return false;
	if (host.find('@') != std::string_view::npos ||
	    host.find('/') != std::string_view::npos ||
	    host.find('?') != std::string_view::npos ||
	    host.find('#') != std::string_view::npos)
		return false;

	if (host.front() == '[') {
		const size_t rb = host.find(']');
		if (rb == std::string_view::npos || rb <= 1u)
			return false;
		const std::string ip6(host.substr(1u, rb - 1u));
		if (rb + 1u < host.size()) {
			if (host[rb + 1u] != ':' || !is_valid_port_str(host.substr(rb + 2u)))
				return false;
		}
		struct in6_addr addr6 {};
		if (::inet_pton(AF_INET6, ip6.c_str(), &addr6) != 1)
			return false;
		if (IN6_IS_ADDR_LOOPBACK(&addr6))
			return true;
		if (IN6_IS_ADDR_V4MAPPED(&addr6)) {
			uint32_t v4 = 0u;
			std::memcpy(&v4, &addr6.s6_addr[12], sizeof(v4));
			return (ntohl(v4) >> 24) == 127u;
		}
		return false;
	}

	std::string_view hpart = host;
	const size_t     colon = host.find(':');
	if (colon != std::string_view::npos) {
		if (host.find(':', colon + 1u) != std::string_view::npos)
			return false;
		hpart = host.substr(0u, colon);
		if (!is_valid_port_str(host.substr(colon + 1u)))
			return false;
	}
	if (hpart.empty())
		return false;

	const std::string hlower = to_lower_ascii(hpart);
	if (hlower == "localhost")
		return true;

	struct in_addr addr4 {};
	if (::inet_pton(AF_INET, hlower.c_str(), &addr4) == 1)
		return (ntohl(addr4.s_addr) >> 24) == 127u;
	return false;
}

bool is_loopback_origin(std::string_view origin)
{
	if (origin.empty() || has_ctl_or_ws(origin))
		return false;
	const size_t sep = origin.find("://");
	if (sep == std::string_view::npos)
		return false;
	const std::string scheme = to_lower_ascii(origin.substr(0u, sep));
	if (scheme != "http" && scheme != "https")
		return false;
	const std::string_view authority = origin.substr(sep + 3u);
	return is_loopback_host_header(authority);
}

bool is_cross_site_fetch(const std::unordered_map<std::string, std::string> &headers)
{
	auto it = headers.find("sec-fetch-site");
	if (it == headers.end())
		return false;
	return to_lower_ascii(it->second) == "cross-site";
}

bool validate_scope_request_headers(const std::unordered_map<std::string, std::string> &headers,
                                    std::string *err_out,
                                    std::string *allowed_origin_out)
{
	if (allowed_origin_out)
		allowed_origin_out->clear();
	if (auto hit = headers.find("host"); hit != headers.end()) {
		if (!is_loopback_host_header(hit->second)) {
			if (err_out)
				*err_out = "scope API requires a loopback Host header";
			return false;
		}
	}
	if (is_cross_site_fetch(headers)) {
		if (err_out)
			*err_out = "scope API rejects cross-site browser requests";
		return false;
	}
	if (auto oit = headers.find("origin"); oit != headers.end()) {
		if (!is_loopback_origin(oit->second)) {
			if (err_out)
				*err_out = "scope API rejects non-loopback Origin";
			return false;
		}
		if (allowed_origin_out)
			*allowed_origin_out = oit->second;
	}
	return true;
}

ScopeRequestHeaders parse_scope_headers(const std::unordered_map<std::string, std::string> &headers)
{
	ScopeRequestHeaders out;
	auto                it = headers.find("x-scope-trace");
	if (it != headers.end()) {
		std::string v = to_lower_ascii(it->second);
		if (!v.empty() && v != "off" && v != "0" && v != "false")
			out.trace = true;
	}
	auto cit = headers.find("x-scope-trace-client");
	if (cit != headers.end())
		out.client_id = cit->second;
	auto sit = headers.find("x-scope-steer");
	if (sit != headers.end()) {
		out.has_steer = true;
		out.steer     = sit->second;
	}
	auto eit = headers.find("x-scope-edit");
	if (eit != headers.end()) {
		out.has_edit = true;
		out.edit     = eit->second;
	}
	return out;
}

ScopeServer::RequestHookGuard::RequestHookGuard(ScopeLiveHub                *hub,
                                                std::string                  client_id,
                                                std::string                  rid,
                                                std::shared_ptr<TraceState>  trace_state,
                                                std::weak_ptr<ScopeStore>    store)
    : hub_(hub)
    , client_id_(std::move(client_id))
    , rid_(std::move(rid))
    , trace_state_(std::move(trace_state))
    , store_(std::move(store))
    , active_(true)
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
    , trace_state_(std::move(other.trace_state_))
    , store_(std::move(other.store_))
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
		trace_state_  = std::move(other.trace_state_);
		store_        = std::move(other.store_);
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
	active_ = false;

	uint32_t n_tok = 0u;
	if (trace_state_) {
		n_tok = trace_state_->total_tokens.load(std::memory_order_relaxed);
		ScopeTraceWrite trace_copy;
		bool should_persist = false;
		{
			std::lock_guard<std::mutex> lk(trace_state_->mu);
			if (trace_state_->trace.reply_tokens.size() >= 2u && trace_state_->has_first_tok && n_tok >= 2u) {
				double secs = std::chrono::duration<double>(
				    trace_state_->last_tok_time - trace_state_->first_tok_time).count();
				if (secs <= 0.0) {
					secs = std::chrono::duration<double>(
					    std::chrono::steady_clock::now() - trace_state_->first_tok_time).count();
				}
				if (secs > 0.0)
					trace_state_->trace.decode_tps = static_cast<double>(n_tok - 1u) / secs;
			}
			if (!trace_state_->trace.reply_tokens.empty()) {
				trace_copy     = std::move(trace_state_->trace);
				should_persist = true;
			}
		}
		if (should_persist) {
			if (auto store = store_.lock(); store && store->is_open())
				(void)store->enqueue_trace(std::move(trace_copy));
		}
	}

	hub_->broadcast_end(client_id_, rid_, n_tok, rid_);
}

ScopeServer::ScopeServer(uint32_t heartbeat_ms) : hub_(heartbeat_ms) {}

ScopeServer::~ScopeServer()
{
	shutdown();
	unbind_and_flush();
}

ScopeServer::BoundSnapshot ScopeServer::snapshot_bound() const
{
	std::lock_guard<std::mutex> lk(state_mu_);
	BoundSnapshot               b;
	b.engine           = engine_;
	b.model_name       = model_name_;
	b.n_layers         = n_layers_;
	b.d_model          = d_model_;
	b.n_experts        = n_experts_;
	b.top_k            = top_k_;
	b.n_moe_layers     = n_moe_layers_;
	b.hc_mult          = hc_mult_;
	b.has_ple          = has_ple_;
	b.ple_ngram_size   = ple_ngram_size_;
	b.lens_steps       = lens_steps_;
	b.active_lens_step = active_lens_step_;
	b.active_lens_name = active_lens_name_;
	b.store            = store_;
	b.exclusive_runner = exclusive_runner_;
	return b;
}

void ScopeServer::cancel_all_lookups()
{
	std::vector<std::shared_ptr<LookupRun>> runs;
	{
		std::lock_guard<std::mutex> lk(lookup_mu_);
		runs.reserve(active_lookups_.size());
		for (auto &[k, r] : active_lookups_) {
			(void)k;
			runs.push_back(r);
		}
	}
	for (const auto &r : runs) {
		r->cancel_flag.store(true, std::memory_order_relaxed);
		r->cv.notify_all();
	}
}

void ScopeServer::set_trace_cap_tokens(uint32_t cap)
{
	trace_cap_tokens_.store(cap > 0u ? cap : 1u, std::memory_order_relaxed);
}

int ScopeServer::bind_engine(DualGpuEngine       *engine,
                             const std::string   &model_name,
                             const std::string   &scope_dir,
                             std::string         *err,
                             ExclusiveRunner      exclusive_runner,
                             ExclusiveLeaseRunner exclusive_lease_runner,
                             InternalGenerateFn   generate_runner)
{
	if (!engine) {
		if (err)
			*err = "null engine";
		return -EINVAL;
	}
	if (shutdown_requested_.load(std::memory_order_acquire)) {
		if (err)
			*err = "scope server shutting down";
		return -ECANCELED;
	}

	unbind_and_flush();
	const ModelConfig &cfg          = engine->config();
	const uint32_t     n_layers     = scope_depth_count_cfg(cfg);
	const uint32_t     d_model      = cfg.d_model;
	const uint32_t     n_experts    = cfg.n_experts;
	const uint32_t     top_k        = cfg.n_experts_used;
	const uint32_t     n_moe_layers = scope_moe_layer_count_cfg(cfg, n_layers);
	const uint32_t     hc_mult      = std::max<uint32_t>(1u, cfg.hc_mult);
	const bool         has_ple      = cfg.has_ple();
	const uint32_t     ple_ngram_size = has_ple ? std::max<uint32_t>(1u, cfg.ple_ngram_size) : 0u;
	std::vector<LensStepSpec> lens_steps = build_lens_steps(n_layers);

	auto store = std::make_shared<ScopeStore>();
	const std::string resolved_dir = scope_dir.empty() ? default_scope_dir() : scope_dir;
	std::string       store_err;
	int               open_rc = store->open(resolved_dir, &store_err);
	if (open_rc != 0) {
		if (err)
			*err = store_err;
		store.reset();
	}

	int32_t     restored_step = lens_steps.empty() ? -1 : 0;
	std::string restored_lens = "logit";

	if (store && !model_name.empty()) {
		ScopeModelRecord rec;
		rec.model_id         = model_name;
		rec.checkpoint_id    = model_name;
		rec.n_layers         = n_layers;
		rec.d_model          = d_model;
		rec.n_experts        = n_experts;
		rec.top_k            = top_k;
		rec.hc_mult          = hc_mult;
		rec.has_ple          = has_ple;
		rec.active_lens      = "logit";
		rec.active_lens_step = restored_step;
		if (store->upsert_model(rec, &store_err) == 0) {
			ScopeModelRecord stored;
			if (store->get_model(model_name, stored) == 0) {
				if (lens_steps.empty()) {
					restored_step = -1;
				} else {
					const int32_t max_step = static_cast<int32_t>(lens_steps.size()) - 1;
					restored_step = std::clamp(stored.active_lens_step, -1, max_step);
				}
				if (!stored.active_lens.empty())
					restored_lens = stored.active_lens;
			}
		}
	}

	if (restored_lens != "logit" && store && n_layers > 0u && d_model > 0u) {
		const auto cands = store->list_lenses(model_name, n_layers, d_model);
		bool       loaded_ok = false;
		for (const auto &cand : cands) {
			const std::string base = fs::path(cand.dir).filename().string();
			if (cand.name != restored_lens && base != restored_lens)
				continue;
			auto jl = std::make_shared<LoadedJlens>();
			if (jl->load_from_dir(cand.dir, n_layers, d_model) == 0) {
				restored_lens = jl->name.empty() ? cand.name : jl->name;
				engine->set_active_jlens(std::move(jl));
				loaded_ok = true;
				break;
			}
		}
		if (!loaded_ok) {
			restored_lens = "logit";
			engine->set_active_jlens(nullptr);
		}
	} else {
		restored_lens = "logit";
		engine->set_active_jlens(nullptr);
	}

	std::shared_ptr<ScopeStore> bound_store = store;
	{
		std::lock_guard<std::mutex> lk(state_mu_);
		if (shutdown_requested_.load(std::memory_order_acquire)) {
			if (err)
				*err = "scope server shutting down";
			engine->set_active_jlens(nullptr);
			if (bound_store) {
				bound_store->flush();
				bound_store->close();
			}
			return -ECANCELED;
		}
		engine_           = engine;
		model_name_       = model_name;
		n_layers_         = n_layers;
		d_model_          = d_model;
		n_experts_        = n_experts;
		top_k_            = top_k;
		n_moe_layers_     = n_moe_layers;
		hc_mult_          = hc_mult;
		has_ple_          = has_ple;
		ple_ngram_size_   = ple_ngram_size;
		lens_steps_       = std::move(lens_steps);
		active_lens_step_ = restored_step;
		active_lens_name_ = std::move(restored_lens);
		store_            = std::move(store);
		exclusive_runner_ = std::move(exclusive_runner);
	}

	auto on_lens_updated = [this, model_name]() {
		std::string     preferred_lens;
		const JsonValue jobs = job_manager_.get_jobs_json();
		if (const JsonValue *latest = jobs.find("latest"); latest && latest->is_object()) {
			if (const JsonValue *fit = latest->find("fit"); fit && fit->is_object()) {
				if (const JsonValue *lv = fit->find("lens"); lv && lv->is_string() && !lv->as_string().empty())
					preferred_lens = lv->as_string();
			}
		}
		std::lock_guard<std::mutex> op_lk(config_op_mu_);
		reload_active_jlens(model_name, /*activate_best_if_logit=*/true, nullptr, preferred_lens);
	};
	job_manager_.bind(engine,
			  std::move(bound_store),
			  model_name,
			  std::move(exclusive_lease_runner),
			  std::move(generate_runner),
			  std::move(on_lens_updated));
	if (shutdown_requested_.load(std::memory_order_acquire)) {
		unbind_and_flush();
		if (err)
			*err = "scope server shutting down";
		return -ECANCELED;
	}

	return open_rc;
}

void ScopeServer::unbind_and_flush()
{
	cancel_all_lookups();
	job_manager_.unbind();
	DualGpuEngine              *old_engine = nullptr;
	std::shared_ptr<ScopeStore> old_store;
	{
		std::lock_guard<std::mutex> lk(state_mu_);
		old_engine        = engine_;
		old_store         = std::move(store_);
		engine_           = nullptr;
		model_name_.clear();
		n_layers_         = 0u;
		d_model_          = 0u;
		n_experts_        = 0u;
		top_k_            = 0u;
		n_moe_layers_     = 0u;
		hc_mult_          = 1u;
		has_ple_          = false;
		ple_ngram_size_   = 0u;
		exclusive_runner_ = nullptr;
		lens_steps_.clear();
		active_lens_step_ = 0;
		active_lens_name_ = "logit";
	}

	if (old_engine)
		old_engine->set_active_jlens(nullptr);
	if (old_store) {
		old_store->flush();
		old_store->close();
	}
}

void ScopeServer::reload_active_jlens(const std::string &target_model,
                                      bool               activate_best_if_logit,
                                      std::string       *warning_out,
                                      const std::string &preferred_lens)
{
	BoundSnapshot snap = snapshot_bound();
	if (!snap.engine || !snap.store || target_model != snap.model_name)
		return;

	const bool has_preferred = !preferred_lens.empty();
	const bool wants_best = activate_best_if_logit &&
	                        (snap.active_lens_name.empty() || snap.active_lens_name == "logit");
	if (!has_preferred &&
	    (snap.active_lens_name.empty() || snap.active_lens_name == "logit") && !wants_best) {
		snap.engine->set_active_jlens(nullptr);
		return;
	}

	std::shared_ptr<LoadedJlens> loaded;
	std::string                  chosen = "logit";
	std::string                  warn;
	bool                         matched_preferred = false;
	if (snap.n_layers > 0u && snap.d_model > 0u) {
		const auto cands = snap.store->list_lenses(target_model, snap.n_layers, snap.d_model);
		if (has_preferred) {
			for (const auto &cand : cands) {
				const std::string base = fs::path(cand.dir).filename().string();
				if (cand.name != preferred_lens && base != preferred_lens)
					continue;
				matched_preferred = true;
				auto        jl = std::make_shared<LoadedJlens>();
				std::string jerr;
				if (jl->load_from_dir(cand.dir, snap.n_layers, snap.d_model, &jerr) == 0) {
					chosen = jl->name.empty() ? cand.name : jl->name;
					loaded = std::move(jl);
				} else {
					warn = "failed to load J-lens " + preferred_lens +
					       (jerr.empty() ? "" : (": " + jerr));
				}
				break;
			}
		}
		if (!matched_preferred) {
			if ((snap.active_lens_name.empty() || snap.active_lens_name == "logit") && !wants_best) {
				snap.engine->set_active_jlens(nullptr);
				return;
			}
			if (wants_best) {
				if (!cands.empty()) {
					auto        jl = std::make_shared<LoadedJlens>();
					std::string jerr;
					if (jl->load_from_dir(cands.front().dir, snap.n_layers, snap.d_model, &jerr) == 0) {
						chosen = jl->name.empty() ? cands.front().name : jl->name;
						loaded = std::move(jl);
					} else {
						warn = "failed to load J-lens " + cands.front().name +
						       (jerr.empty() ? "" : (": " + jerr));
					}
				}
			} else {
				bool found = false;
				for (const auto &cand : cands) {
					const std::string base = fs::path(cand.dir).filename().string();
					if (cand.name != snap.active_lens_name && base != snap.active_lens_name)
						continue;
					found = true;
					auto        jl = std::make_shared<LoadedJlens>();
					std::string jerr;
					if (jl->load_from_dir(cand.dir, snap.n_layers, snap.d_model, &jerr) == 0) {
						chosen = jl->name.empty() ? cand.name : jl->name;
						loaded = std::move(jl);
					} else {
						warn = "failed to reload J-lens " + snap.active_lens_name +
						       (jerr.empty() ? "" : (": " + jerr));
					}
					break;
				}
				if (!found)
					warn = "previous J-lens '" + snap.active_lens_name + "' not found; switched to logit";
			}
		}
	}

	snap.engine->set_active_jlens(loaded);
	int32_t cur_step = snap.active_lens_step;
	{
		std::lock_guard<std::mutex> lk(state_mu_);
		if (engine_ == snap.engine && model_name_ == target_model) {
			active_lens_name_ = chosen;
			cur_step          = active_lens_step_;
		}
	}
	if (chosen != snap.active_lens_name)
		(void)snap.store->set_active_lens(target_model, chosen, cur_step);
	if (warning_out && !warn.empty())
		*warning_out = std::move(warn);
}

void ScopeServer::handle_http(int                        fd,
                              const std::string         &method,
                              const std::string         &path,
                              const std::string         &query,
                              const std::string         &body,
                              const ScopeStatusSnapshot &snap,
                              std::atomic<bool>         &stop_requested,
                              const std::unordered_map<std::string, std::string> &headers)
{
	ScopedScopeReplyOrigin cors_guard("");
	if (!is_loopback_peer(fd)) {
		send_json_response(fd, 403, "Forbidden", make_detail_json("scope API is loopback-only"));
		return;
	}
	std::string hdr_err;
	std::string allowed_origin;
	if (!validate_scope_request_headers(headers, &hdr_err, &allowed_origin)) {
		send_json_response(fd, 403, "Forbidden", make_detail_json(hdr_err));
		return;
	}
	g_scope_reply_origin = allowed_origin;

	if (method == "OPTIONS") {
		send_scope_response(fd, 204, "No Content", "text/plain", "", true);
		return;
	}

	if (!snap.ready || shutdown_requested_.load(std::memory_order_acquire)) {
		send_json_response(fd, 503, "Service Unavailable", make_detail_json("server not ready"));
		return;
	}

	if (path == "/scope/api/status") {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		const BoundSnapshot b = snapshot_bound();
		std::shared_ptr<const LoadedJlens> active_jl;
		if (b.engine)
			active_jl = b.engine->active_jlens();
		const bool can_edit_at = (active_jl && active_jl->loaded() && active_jl->has_edit_band);

		JsonValue root  = JsonValue::make_object();
		root["engine"]  = JsonValue(std::string("cinder"));
		root["version"] = JsonValue(snap.version);
		JsonValue caps  = JsonValue::make_array();
		if (b.has_ple)
			caps.push_back(JsonValue(std::string("lookup")));
		if (can_edit_at)
			caps.push_back(JsonValue(std::string("edit_at")));
		root["caps"]   = std::move(caps);
		root["active"] = JsonValue(static_cast<int64_t>(snap.active_requests));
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
			c["edit"]            = JsonValue(can_edit_at);
			chat[snap.model_name] = std::move(c);
		}
		root["models"] = std::move(models);
		root["chat"]   = std::move(chat);

		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path == "/scope/api/live") {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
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
		hub_.serve_sse_loop(sub_id, stop_requested, allowed_origin);
		return;
	}

	BoundSnapshot bound = snapshot_bound();
	auto resolve_model = [&](const std::string &req_model, std::string &target_out, ScopeModelRecord &mrec_out) -> bool {
		target_out = req_model.empty() ? (!bound.model_name.empty() ? bound.model_name : snap.model_name) : req_model;
		if (target_out.empty()) {
			send_json_response(fd, 404, "Not Found", make_detail_json("no model bound"));
			return false;
		}
		if (!bound.store || !bound.store->is_open()) {
			send_json_response(fd, 503, "Service Unavailable", make_detail_json("scope store unavailable"));
			return false;
		}
		if (bound.store->get_model(target_out, mrec_out) != 0) {
			send_json_response(fd, 404, "Not Found", make_detail_json("unknown model: " + target_out));
			return false;
		}
		return true;
	};

	if (path == "/scope/api/lens") {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		const auto       params = parse_query_params(query);
		const std::string req_model = params.count("model") ? params.at("model") : "";
		std::string       target_model;
		ScopeModelRecord  mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;

		const bool        is_served   = (target_model == bound.model_name && bound.engine != nullptr);
		const uint32_t    m_n_layers  = is_served ? bound.n_layers : mrec.n_layers;
		const uint32_t    m_d_model   = is_served ? bound.d_model : mrec.d_model;
		const std::string active_lens = is_served
		                                    ? bound.active_lens_name
		                                    : (mrec.active_lens.empty() ? std::string("logit") : mrec.active_lens);

		const auto        cands      = bound.store->list_lenses(target_model, m_n_layers, m_d_model);
		const std::string lenses_dir = bound.store->lenses_dir_for_model(target_model);

		const LensCandidateInfo *active_cand = nullptr;
		if (active_lens != "logit") {
			for (const auto &c : cands) {
				if (c.name == active_lens) {
					active_cand = &c;
					break;
				}
			}
		}

		JsonValue cand_arr = JsonValue::make_array();
		for (const auto &c : cands) {
			JsonValue entry  = JsonValue::make_object();
			entry["name"]    = JsonValue(c.name);
			entry["in_use"]  = JsonValue(c.name == active_lens);
			entry["why"]     = JsonValue(c.source.empty() ? std::string("jlens") : c.source);
			entry["n_prompts"] = JsonValue(static_cast<int64_t>(c.n_prompts));
			entry["hit10"]   = (c.hit10 >= 0.0f) ? JsonValue(static_cast<double>(c.hit10)) : JsonValue(nullptr);
			entry["logit"]   = JsonValue(false);
			cand_arr.push_back(std::move(entry));
		}
		if (!cands.empty()) {
			JsonValue logit_entry    = JsonValue::make_object();
			logit_entry["name"]      = JsonValue(std::string("logit"));
			logit_entry["in_use"]    = JsonValue(active_lens == "logit");
			logit_entry["why"]       = JsonValue(std::string("raw logit lens"));
			logit_entry["n_prompts"] = JsonValue(static_cast<int64_t>(0));
			logit_entry["hit10"]     = JsonValue(nullptr);
			logit_entry["logit"]     = JsonValue(true);
			cand_arr.push_back(std::move(logit_entry));
		}

		JsonValue root     = JsonValue::make_object();
		root["model"]      = JsonValue(target_model);
		root["installed"]  = JsonValue(active_cand != nullptr);
		root["path"]       = active_cand ? JsonValue(active_cand->dir) : JsonValue(nullptr);
		root["lenses_dir"] = lenses_dir.empty() ? JsonValue(nullptr) : JsonValue(lenses_dir);
		root["source"]     = (active_cand && !active_cand->source.empty()) ? JsonValue(active_cand->source)
		                                                                   : JsonValue(nullptr);
		root["hf_model"]   = (active_cand && !active_cand->hf_model.empty()) ? JsonValue(active_cand->hf_model)
		                                                                     : JsonValue(nullptr);
		root["n_prompts"]  = active_cand ? JsonValue(static_cast<int64_t>(active_cand->n_prompts))
		                                 : JsonValue(static_cast<int64_t>(0));
		root["layers"]     = active_cand ? JsonValue(static_cast<int64_t>(active_cand->fitted_layers))
		                                 : JsonValue(static_cast<int64_t>(0));
		root["candidates"] = std::move(cand_arr);

		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path == "/scope/api/lens/layers") {
		if (method != "GET" && method != "POST") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		std::string req_model;
		int32_t     requested_step = 0;
		bool        is_post        = (method == "POST");

		if (is_post) {
			JsonValue jbody;
			if (json_parse(body, jbody) != 0 || !jbody.is_object()) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("invalid JSON body"));
				return;
			}
			if (const JsonValue *mv = jbody.find("model")) {
				if (!mv->is_string()) {
					send_json_response(fd, 400, "Bad Request", make_detail_json("'model' must be a string"));
					return;
				}
				req_model = mv->as_string();
			}
			const JsonValue *sv = jbody.find("step");
			if (!sv || !sv->is_int()) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("'step' must be an integer"));
				return;
			}
			const int64_t step64 = sv->as_int();
			if (step64 < -1 || step64 > 1000000) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("'step' out of range"));
				return;
			}
			requested_step = static_cast<int32_t>(step64);
		} else {
			const auto params = parse_query_params(query);
			if (params.count("model"))
				req_model = params.at("model");
		}

		std::unique_lock<std::mutex> op_lk(config_op_mu_, std::defer_lock);
		if (is_post) {
			op_lk.lock();
			bound = snapshot_bound();
			if (!bound.store || !bound.store->is_open()) {
				send_json_response(fd, 503, "Service Unavailable", make_detail_json("scope store unavailable"));
				return;
			}
		}

		std::string      target_model;
		ScopeModelRecord mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;

		const bool                is_served   = (target_model == bound.model_name && bound.engine != nullptr);
		const uint32_t            m_n_layers  = is_served ? bound.n_layers : mrec.n_layers;
		const uint32_t            m_d_model   = is_served ? bound.d_model : mrec.d_model;
		std::vector<LensStepSpec> steps       = is_served ? bound.lens_steps : build_lens_steps(m_n_layers);
		const int32_t             max_step    = static_cast<int32_t>(steps.size()) - 1;
		std::string               active_lens = is_served
		                                            ? bound.active_lens_name
		                                            : (mrec.active_lens.empty() ? std::string("logit") : mrec.active_lens);

		int32_t at_step = 0;
		if (is_post) {
			if (requested_step < -1 || requested_step > max_step) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("'step' out of range"));
				return;
			}
			int src = bound.store->set_active_lens(target_model, active_lens, requested_step);
			if (src != 0) {
				send_json_response(fd, 500, "Internal Server Error", make_detail_json("failed to persist lens step"));
				return;
			}
			if (is_served) {
				std::lock_guard<std::mutex> lk(state_mu_);
				if (model_name_ == target_model)
					active_lens_step_ = requested_step;
			}
			at_step = requested_step;
			op_lk.unlock();
		} else {
			at_step = is_served ? bound.active_lens_step : mrec.active_lens_step;
			if (steps.empty())
				at_step = -1;
			else
				at_step = std::clamp(at_step, -1, max_step);
		}

		bound.store->flush();
		const auto timings = bound.store->recent_lens_timings(target_model, 10u);
		std::unordered_map<int32_t, LensStepTiming> timing_by_step;
		for (const auto &t : timings)
			timing_by_step[t.step] = t;

		JsonValue steps_arr = JsonValue::make_array();
		for (size_t idx = 0u; idx < steps.size(); ++idx) {
			const auto &sp = steps[idx];
			JsonValue   so = JsonValue::make_object();
			so["name"]     = JsonValue(sp.name);
			so["n"]        = JsonValue(static_cast<int64_t>(sp.n));
			JsonValue larr = JsonValue::make_array();
			for (uint32_t l : sp.layers)
				larr.push_back(JsonValue(static_cast<int64_t>(l)));
			so["layers"] = std::move(larr);
			auto tit     = timing_by_step.find(static_cast<int32_t>(idx));
			if (tit != timing_by_step.end() && tit->second.replies > 0u) {
				so["tps"]     = JsonValue(tit->second.tps);
				so["replies"] = JsonValue(static_cast<int64_t>(tit->second.replies));
			} else {
				so["tps"]     = JsonValue(nullptr);
				so["replies"] = JsonValue(static_cast<int64_t>(0));
			}
			steps_arr.push_back(std::move(so));
		}

		JsonValue root = JsonValue::make_object();
		root["model"]  = JsonValue(target_model);
		root["at"]     = JsonValue(static_cast<int64_t>(at_step));
		root["steps"]  = std::move(steps_arr);

		bool     has_band = false;
		uint32_t band_lo  = 0u;
		uint32_t band_hi  = 0u;
		if (is_served && bound.engine) {
			auto jl = bound.engine->active_jlens();
			if (jl && jl->has_edit_band) {
				has_band = true;
				band_lo  = jl->edit_band_lo;
				band_hi  = jl->edit_band_hi;
			}
		} else if (active_lens != "logit") {
			const auto cands = bound.store->list_lenses(target_model, m_n_layers, m_d_model);
			for (const auto &c : cands) {
				if (c.name == active_lens && c.has_edit_band) {
					has_band = true;
					band_lo  = c.edit_band_lo;
					band_hi  = c.edit_band_hi;
					break;
				}
			}
		}
		if (has_band) {
			JsonValue eb = JsonValue::make_array();
			eb.push_back(JsonValue(static_cast<int64_t>(band_lo)));
			eb.push_back(JsonValue(static_cast<int64_t>(band_hi)));
			root["edit_band"] = std::move(eb);
		}

		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path == "/scope/api/lens/use") {
		if (method != "POST") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		JsonValue jbody;
		if (json_parse(body, jbody) != 0 || !jbody.is_object()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("invalid JSON body"));
			return;
		}
		std::string req_model;
		if (const JsonValue *mv = jbody.find("model")) {
			if (!mv->is_string()) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("'model' must be a string"));
				return;
			}
			req_model = mv->as_string();
		}
		const JsonValue *nv = jbody.find("name");
		if (!nv || !nv->is_string() || nv->as_string().empty()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("missing lens 'name'"));
			return;
		}
		const std::string lens_req = nv->as_string();

		std::lock_guard<std::mutex> op_lk(config_op_mu_);
		bound = snapshot_bound();
		if (!bound.store || !bound.store->is_open()) {
			send_json_response(fd, 503, "Service Unavailable", make_detail_json("scope store unavailable"));
			return;
		}

		std::string      target_model;
		ScopeModelRecord mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;

		const bool        is_served   = (target_model == bound.model_name && bound.engine != nullptr);
		const uint32_t    m_n_layers  = is_served ? bound.n_layers : mrec.n_layers;
		const uint32_t    m_d_model   = is_served ? bound.d_model : mrec.d_model;
		const std::string was_lens    = is_served
		                                    ? bound.active_lens_name
		                                    : (mrec.active_lens.empty() ? std::string("logit") : mrec.active_lens);
		const int32_t     cur_step    = is_served ? bound.active_lens_step : mrec.active_lens_step;

		std::shared_ptr<LoadedJlens> new_jlens;
		std::string                  chosen_name;

		if (lens_req == "logit") {
			chosen_name = "logit";
		} else if (lens_req == "jlens") {
			const auto cands = bound.store->list_lenses(target_model, m_n_layers, m_d_model);
			if (cands.empty()) {
				send_json_response(fd, 404, "Not Found", make_detail_json("no valid J-lens installed"));
				return;
			}
			auto        jl = std::make_shared<LoadedJlens>();
			std::string jerr;
			if (jl->load_from_dir(cands.front().dir, m_n_layers, m_d_model, &jerr) != 0) {
				send_json_response(fd, 400, "Bad Request", make_detail_json(jerr.empty() ? "invalid J-lens" : jerr));
				return;
			}
			chosen_name = jl->name.empty() ? cands.front().name : jl->name;
			new_jlens   = std::move(jl);
		} else {
			if (!is_safe_lens_name(lens_req)) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("invalid lens name"));
				return;
			}
			const std::string lenses_dir = bound.store->lenses_dir_for_model(target_model);
			const auto        raw_cands  = bound.store->list_lenses(target_model, 0u, 0u);
			std::string       cand_dir;
			for (const auto &c : raw_cands) {
				const std::string base = fs::path(c.dir).filename().string();
				if (c.name == lens_req || base == lens_req) {
					cand_dir = c.dir;
					break;
				}
			}
			if (cand_dir.empty() && !lenses_dir.empty()) {
				std::error_code ec;
				const fs::path  direct = fs::path(lenses_dir) / lens_req;
				if (fs::exists(direct, ec) && fs::is_directory(direct, ec))
					cand_dir = direct.string();
			}
			if (cand_dir.empty()) {
				send_json_response(fd, 404, "Not Found", make_detail_json("unknown lens: " + lens_req));
				return;
			}
			auto        jl = std::make_shared<LoadedJlens>();
			std::string jerr;
			if (jl->load_from_dir(cand_dir, m_n_layers, m_d_model, &jerr) != 0) {
				send_json_response(fd, 400, "Bad Request", make_detail_json(jerr.empty() ? "invalid J-lens" : jerr));
				return;
			}
			chosen_name = jl->name.empty() ? lens_req : jl->name;
			new_jlens   = std::move(jl);
		}

		if (bound.store->set_active_lens(target_model, chosen_name, cur_step) != 0) {
			send_json_response(fd, 500, "Internal Server Error", make_detail_json("failed to persist active lens"));
			return;
		}

		if (is_served) {
			bound.engine->set_active_jlens(new_jlens);
			std::lock_guard<std::mutex> lk(state_mu_);
			if (model_name_ == target_model)
				active_lens_name_ = chosen_name;
		}

		JsonValue root = JsonValue::make_object();
		root["model"]  = JsonValue(target_model);
		root["lens"]   = JsonValue(chosen_name);
		root["was"]    = JsonValue(was_lens);
		root["live"]   = is_served ? JsonValue(chosen_name) : JsonValue(nullptr);
		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	std::string raw_trace_id;
	if (parse_trace_routing_id(path, raw_trace_id)) {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		if (!bound.store || !bound.store->is_open()) {
			send_json_response(fd, 503, "Service Unavailable", make_detail_json("scope store unavailable"));
			return;
		}

		const std::string trace_id = url_decode(raw_trace_id, false);
		const auto        params   = parse_query_params(query);
		uint32_t          last_n   = 512u;
		if (auto it = params.find("last"); it != params.end()) {
			int64_t parsed = 0;
			if (!parse_clamped_i64(it->second, 1, 16384, parsed)) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("invalid 'last' parameter"));
				return;
			}
			last_n = static_cast<uint32_t>(parsed);
		}

		bound.store->flush();
		ScopeTraceRecord rec;
		const int        grc = bound.store->get_trace(trace_id, rec);
		if (grc == -ENOENT) {
			send_json_response(fd, 404, "Not Found", make_detail_json("trace not found"));
			return;
		}
		if (grc != 0) {
			send_json_response(fd, 500, "Internal Server Error", make_detail_json("failed to load trace"));
			return;
		}

		if (rec.n_moe_layers == 0u || rec.expert_k == 0u || rec.reply_count == 0u) {
			JsonValue root = JsonValue::make_object();
			root["start"]  = JsonValue(static_cast<int64_t>(0));
			root["n"]      = JsonValue(static_cast<int64_t>(0));
			root["L"]      = JsonValue(static_cast<int64_t>(0));
			root["k"]      = JsonValue(static_cast<int64_t>(0));
			root["ids"]    = JsonValue(std::string());
			root["w"]      = JsonValue(std::string());
			send_json_response(fd, 200, "OK", json_stringify(root));
			return;
		}

		TraceRoutingSlice slice;
		const int         rrc = bound.store->read_trace_routing(trace_id, last_n, slice);
		if (rrc == -ENOENT) {
			send_json_response(fd, 404, "Not Found", make_detail_json("trace routing not found"));
			return;
		}
		if (rrc != 0) {
			send_json_response(fd, 500, "Internal Server Error", make_detail_json("failed to read trace routing"));
			return;
		}

		std::vector<uint8_t> le_ids(slice.ids.size() * 2u);
		for (size_t i = 0u; i < slice.ids.size(); ++i) {
			le_ids[2u * i]      = static_cast<uint8_t>(slice.ids[i] & 0xFFu);
			le_ids[2u * i + 1u] = static_cast<uint8_t>((slice.ids[i] >> 8) & 0xFFu);
		}
		JsonValue root = JsonValue::make_object();
		root["start"]  = JsonValue(static_cast<int64_t>(slice.start));
		root["n"]      = JsonValue(static_cast<int64_t>(slice.n));
		root["L"]      = JsonValue(static_cast<int64_t>(slice.L));
		root["k"]      = JsonValue(static_cast<int64_t>(slice.k));
		root["ids"]    = JsonValue(base64_encode(le_ids.data(), le_ids.size()));
		root["w"]      = JsonValue(base64_encode(slice.shares.data(), slice.shares.size()));
		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path == "/scope/api/experts/grid") {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		const auto params = parse_query_params(query);
		uint32_t   layer  = 0u;
		if (auto it = params.find("layer"); it == params.end() || !parse_nonneg_u32(it->second, layer)) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("'layer' must be a non-negative integer"));
			return;
		}
		const std::string req_model = params.count("model") ? params.at("model") : "";
		std::string       target_model;
		ScopeModelRecord  mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;

		const bool     is_served = (target_model == bound.model_name && bound.engine != nullptr);
		const uint32_t n_experts = is_served ? bound.n_experts : mrec.n_experts;
		const uint32_t n_layers  = (is_served && bound.n_moe_layers > 0u) ? bound.n_moe_layers : mrec.n_layers;

		if (n_experts == 0u) {
			JsonValue root        = JsonValue::make_object();
			root["cols"]          = JsonValue(static_cast<int64_t>(32));
			root["rows"]          = JsonValue(nullptr);
			root["pos"]           = JsonValue(nullptr);
			root["num_experts"]   = JsonValue(nullptr);
			root["n_layers"]      = JsonValue(nullptr);
			root["sample_tokens"] = JsonValue(static_cast<int64_t>(0));
			send_json_response(fd, 200, "OK", json_stringify(root));
			return;
		}

		if (n_layers > 0u && layer >= n_layers) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("'layer' out of range"));
			return;
		}

		bound.store->flush();
		ExpertGridResult grid;
		if (bound.store->get_expert_grid(target_model, layer, n_experts, n_layers, grid) != 0) {
			send_json_response(fd, 500, "Internal Server Error", make_detail_json("failed to query expert grid"));
			return;
		}

		JsonValue pos_val(nullptr);
		if (grid.sample_tokens > 0u && !grid.pos.empty()) {
			JsonValue pos_arr = JsonValue::make_array();
			pos_arr.as_array().reserve(grid.pos.size());
			for (uint32_t p : grid.pos)
				pos_arr.push_back(JsonValue(static_cast<int64_t>(p)));
			pos_val = std::move(pos_arr);
		}

		JsonValue root        = JsonValue::make_object();
		root["cols"]          = JsonValue(static_cast<int64_t>(grid.cols));
		root["rows"]          = JsonValue(static_cast<int64_t>(grid.rows));
		root["pos"]           = std::move(pos_val);
		root["num_experts"]   = JsonValue(static_cast<int64_t>(grid.num_experts));
		root["n_layers"]      = JsonValue(static_cast<int64_t>(grid.n_layers));
		root["sample_tokens"] = JsonValue(static_cast<int64_t>(grid.sample_tokens));
		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path == "/scope/api/experts/specialists") {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		const auto params = parse_query_params(query);
		uint32_t   layer  = 0u;
		if (auto it = params.find("layer"); it == params.end() || !parse_nonneg_u32(it->second, layer)) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("'layer' must be a non-negative integer"));
			return;
		}
		const std::string req_model = params.count("model") ? params.at("model") : "";
		const std::string client_id = params.count("client") ? params.at("client") : "";
		std::string       target_model;
		ScopeModelRecord  mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;

		const bool     is_served = (target_model == bound.model_name && bound.engine != nullptr);
		const uint32_t n_layers  = (is_served && bound.n_moe_layers > 0u) ? bound.n_moe_layers : mrec.n_layers;
		if (n_layers > 0u && layer >= n_layers) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("'layer' out of range"));
			return;
		}

		std::function<std::string(int32_t)> decode_fn;
		if (bound.engine &&
		    bound.store->resolve_canonical_checkpoint(target_model) ==
		        bound.store->resolve_canonical_checkpoint(bound.model_name)) {
			DualGpuEngine *eng = bound.engine;
			decode_fn          = [eng](int32_t tid) { return eng->tokenizer().decode_token(tid); };
		}

		bound.store->flush();
		ExpertSpecialistsResult res;
		if (bound.store->query_expert_specialists(target_model, client_id, layer, decode_fn, res) != 0) {
			send_json_response(fd, 500, "Internal Server Error", make_detail_json("failed to query specialists"));
			return;
		}

		JsonValue exps_arr = JsonValue::make_array();
		for (const auto &e : res.experts) {
			JsonValue item = JsonValue::make_object();
			item["e"]      = JsonValue(static_cast<int64_t>(e.e));
			JsonValue top  = JsonValue::make_array();
			for (const auto &tok_s : e.top)
				top.push_back(JsonValue(tok_s));
			item["top"] = std::move(top);
			exps_arr.push_back(std::move(item));
		}

		JsonValue root  = JsonValue::make_object();
		root["against"] = res.against.empty() ? JsonValue(nullptr) : JsonValue(res.against);
		root["experts"] = std::move(exps_arr);
		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path == "/scope/api/experts/expert") {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		const auto params = parse_query_params(query);
		uint32_t   layer  = 0u;
		if (auto it = params.find("layer"); it == params.end() || !parse_nonneg_u32(it->second, layer)) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("'layer' must be a non-negative integer"));
			return;
		}
		uint32_t expert_id = 0u;
		auto     eit       = params.find("e");
		if (eit == params.end())
			eit = params.find("expert");
		if (eit == params.end() || !parse_nonneg_u32(eit->second, expert_id)) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("'e' must be a non-negative integer"));
			return;
		}
		const std::string req_model = params.count("model") ? params.at("model") : "";
		const std::string client_id = params.count("client") ? params.at("client") : "";
		std::string       target_model;
		ScopeModelRecord  mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;

		const bool     is_served = (target_model == bound.model_name && bound.engine != nullptr);
		const uint32_t n_experts = is_served ? bound.n_experts : mrec.n_experts;
		const uint32_t n_layers  = (is_served && bound.n_moe_layers > 0u) ? bound.n_moe_layers : mrec.n_layers;
		if (n_layers > 0u && layer >= n_layers) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("'layer' out of range"));
			return;
		}
		if (n_experts > 0u && expert_id >= n_experts) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("'e' out of range"));
			return;
		}

		std::function<std::string(int32_t)> decode_fn;
		if (bound.engine &&
		    bound.store->resolve_canonical_checkpoint(target_model) ==
		        bound.store->resolve_canonical_checkpoint(bound.model_name)) {
			DualGpuEngine *eng = bound.engine;
			decode_fn          = [eng](int32_t tid) { return eng->tokenizer().decode_token(tid); };
		}

		bound.store->flush();
		ExpertDetailResult res;
		if (bound.store->query_expert_detail(target_model, client_id, layer, expert_id, decode_fn, res) != 0) {
			send_json_response(fd, 500, "Internal Server Error", make_detail_json("failed to query expert detail"));
			return;
		}

		JsonValue top_arr = JsonValue::make_array();
		for (const auto &tt : res.top) {
			JsonValue row = JsonValue::make_array();
			row.push_back(JsonValue(tt.text));
			row.push_back(JsonValue(tt.lift));
			row.push_back(JsonValue(static_cast<int64_t>(tt.count)));
			top_arr.push_back(std::move(row));
		}

		JsonValue ov_arr = JsonValue::make_array();
		for (const auto &ov : res.overlaps) {
			JsonValue item   = JsonValue::make_object();
			item["e"]        = JsonValue(static_cast<int64_t>(ov.e));
			item["lift"]     = JsonValue(ov.lift);
			item["co"]       = JsonValue(static_cast<int64_t>(ov.co));
			JsonValue ov_top = JsonValue::make_array();
			for (const auto &s : ov.top)
				ov_top.push_back(JsonValue(s));
			item["top"] = std::move(ov_top);
			ov_arr.push_back(std::move(item));
		}

		JsonValue root   = JsonValue::make_object();
		root["tokens"]   = JsonValue(static_cast<int64_t>(res.tokens));
		root["against"]  = res.against.empty() ? JsonValue(nullptr) : JsonValue(res.against);
		root["ranked"]   = JsonValue(static_cast<int64_t>(res.ranked));
		root["e"]        = JsonValue(static_cast<int64_t>(res.e));
		root["n"]        = JsonValue(static_cast<int64_t>(res.n));
		root["share"]    = JsonValue(res.share);
		root["rank"]     = (res.rank >= 1) ? JsonValue(static_cast<int64_t>(res.rank)) : JsonValue(nullptr);
		root["top"]      = std::move(top_arr);
		root["overlaps"] = std::move(ov_arr);
		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path == "/scope/api/model/link") {
		if (method == "GET") {
			const auto        params    = parse_query_params(query);
			const std::string req_model = params.count("model") ? params.at("model") : "";
			std::string       target_model;
			ScopeModelRecord  self;
			if (!resolve_model(req_model, target_model, self))
				return;

			const std::string own_ckpt   = self.checkpoint_id.empty() ? self.model_id : self.checkpoint_id;
			const bool        linked     = !self.linked_to.empty();
			const std::string checkpoint = linked ? self.linked_to : own_ckpt;
			const uint32_t    self_concepts = bound.store->count_concepts(target_model);
			const uint32_t    self_lenses   = static_cast<uint32_t>(
			    bound.store->list_lenses(target_model, self.n_layers, self.d_model).size());
			const bool has_own = !linked && (self_concepts > 0u || self_lenses > 0u);

			JsonValue shape   = JsonValue::make_object();
			shape["n_layers"] = JsonValue(static_cast<int64_t>(self.n_layers));
			shape["width"]    = JsonValue(static_cast<int64_t>(self.d_model));

			struct LinkCandRow {
				std::string name;
				uint32_t    concepts = 0u;
				uint32_t    lenses   = 0u;
			};
			std::vector<LinkCandRow> filtered;
			for (const auto &c : bound.store->list_link_candidates(target_model)) {
				if (!c.linked_to.empty())
					continue;
				const uint32_t n_concepts = bound.store->count_concepts(c.model_id);
				const uint32_t n_lenses   = static_cast<uint32_t>(
				    bound.store->list_lenses(c.model_id, c.n_layers, c.d_model).size());
				if (n_concepts == 0u && n_lenses == 0u)
					continue;
				filtered.push_back(LinkCandRow{c.model_id, n_concepts, n_lenses});
			}
			std::sort(filtered.begin(), filtered.end(), [](const LinkCandRow &a, const LinkCandRow &b) {
				const uint32_t ta = a.concepts + a.lenses;
				const uint32_t tb = b.concepts + b.lenses;
				if (ta != tb)
					return ta > tb;
				if (a.concepts != b.concepts)
					return a.concepts > b.concepts;
				return a.name < b.name;
			});

			JsonValue cand_arr = JsonValue::make_array();
			for (const auto &c : filtered) {
				JsonValue item   = JsonValue::make_object();
				item["name"]     = JsonValue(c.name);
				item["concepts"] = JsonValue(static_cast<int64_t>(c.concepts));
				item["lenses"]   = JsonValue(static_cast<int64_t>(c.lenses));
				cand_arr.push_back(std::move(item));
			}

			JsonValue root     = JsonValue::make_object();
			root["model"]      = JsonValue(target_model);
			root["linked"]     = JsonValue(linked);
			root["checkpoint"] = JsonValue(checkpoint);
			root["own"]        = JsonValue(has_own);
			root["shape"]      = std::move(shape);
			root["candidates"] = std::move(cand_arr);
			send_json_response(fd, 200, "OK", json_stringify(root));
			return;
		}

		if (method == "POST") {
			JsonValue jbody;
			if (json_parse(body, jbody) != 0 || !jbody.is_object()) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("invalid JSON body"));
				return;
			}
			std::string req_model;
			if (const JsonValue *mv = jbody.find("model")) {
				if (!mv->is_string()) {
					send_json_response(fd, 400, "Bad Request", make_detail_json("'model' must be a string"));
					return;
				}
				req_model = mv->as_string();
			}
			const JsonValue *cv = jbody.find("checkpoint");
			if (!cv || !cv->is_string()) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("missing 'checkpoint' string"));
				return;
			}
			const std::string target_ckpt = cv->as_string();

			std::lock_guard<std::mutex> op_lk(config_op_mu_);
			bound = snapshot_bound();
			if (!bound.store || !bound.store->is_open()) {
				send_json_response(fd, 503, "Service Unavailable", make_detail_json("scope store unavailable"));
				return;
			}

			std::string      target_model;
			ScopeModelRecord self;
			if (!resolve_model(req_model, target_model, self))
				return;

			if (!target_ckpt.empty()) {
				if (!self.linked_to.empty()) {
					send_json_response(fd,
					                   409,
					                   "Conflict",
					                   make_detail_json("model is already linked to " + self.linked_to));
					return;
				}
				const uint32_t self_concepts = bound.store->count_concepts(target_model);
				const uint32_t self_lenses   = static_cast<uint32_t>(
				    bound.store->list_lenses(target_model, self.n_layers, self.d_model).size());
				if (self_concepts > 0u || self_lenses > 0u) {
					send_json_response(fd,
					                   409,
					                   "Conflict",
					                   make_detail_json("model already has its own concepts or lenses"));
					return;
				}
			}

			std::string link_err;
			const int   lrc = bound.store->set_model_link(target_model, target_ckpt, &link_err);
			if (lrc == -ENOENT) {
				send_json_response(fd, 404, "Not Found", make_detail_json(link_err.empty() ? "link target not found" : link_err));
				return;
			}
			if (lrc == -EINVAL) {
				send_json_response(fd, 400, "Bad Request", make_detail_json(link_err.empty() ? "invalid link target" : link_err));
				return;
			}
			if (lrc != 0) {
				send_json_response(fd, 500, "Internal Server Error", make_detail_json(link_err.empty() ? "failed to set model link" : link_err));
				return;
			}

			std::string reload_note;
			reload_active_jlens(target_model, /*activate_best_if_logit=*/!target_ckpt.empty(), &reload_note);

			ScopeModelRecord updated;
			(void)bound.store->get_model(target_model, updated);
			const std::string own_ckpt   = updated.checkpoint_id.empty() ? target_model : updated.checkpoint_id;
			const std::string canon      = updated.linked_to.empty() ? own_ckpt : updated.linked_to;
			const uint32_t    n_concepts = bound.store->count_concepts(target_model);
			const uint32_t    n_lenses   = static_cast<uint32_t>(
			    bound.store->list_lenses(target_model, updated.n_layers, updated.d_model).size());

			JsonValue root     = JsonValue::make_object();
			root["model"]      = JsonValue(target_model);
			root["checkpoint"] = JsonValue(canon);
			root["concepts"]   = JsonValue(static_cast<int64_t>(n_concepts));
			root["lenses"]     = JsonValue(static_cast<int64_t>(n_lenses));
			if (!reload_note.empty())
				root["note"] = JsonValue(reload_note);
			send_json_response(fd, 200, "OK", json_stringify(root));
			return;
		}

		send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
		return;
	}

	if (path == "/scope/api/concepts") {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		const auto        params    = parse_query_params(query);
		const std::string req_model = params.count("model") ? params.at("model") : "";
		std::string       target_model;
		ScopeModelRecord  mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;

		bool missing_norms = false;
		auto summaries     = bound.store->list_concepts(target_model, &missing_norms);
		JsonValue arr      = JsonValue::make_array();
		for (const auto &s : summaries) {
			JsonValue item       = JsonValue::make_object();
			item["name"]         = JsonValue(s.name);
			item["title"]        = JsonValue(s.title);
			item["description"]  = JsonValue(s.description);
			item["model"]        = JsonValue(s.model);
			item["reader"]       = JsonValue(nullptr);
			item["generation"]   = JsonValue(nullptr);
			item["steer"]        = JsonValue(nullptr);
			item["calibration"]  = JsonValue(nullptr);
			item["texts"]        = s.texts.empty() ? JsonValue(nullptr) : JsonValue(s.texts);
			if (!s.error.empty())
				item["error"] = JsonValue(s.error);

			if (!s.profile_json.empty()) {
				JsonValue pj;
				if (json_parse(s.profile_json, pj) == 0 && pj.is_object()) {
					for (const char *k : {"reader", "generation", "steer", "calibration"}) {
						if (const JsonValue *v = pj.find(k))
							item[k] = *v;
					}
				}
			}
			if (!s.calibration_json.empty()) {
				JsonValue cj;
				if (json_parse(s.calibration_json, cj) == 0 && cj.is_object())
					item["calibration"] = std::move(cj);
			}
			arr.push_back(std::move(item));
		}

		JsonValue root        = JsonValue::make_object();
		root["model"]         = JsonValue(target_model);
		root["steer_enabled"] = JsonValue(mrec.steer_enabled);
		root["norms_note"]    = missing_norms
					        ? JsonValue(std::string("some concepts lack layer_norms; doses use raw vector scale"))
					        : JsonValue(nullptr);
		root["concepts"]      = std::move(arr);
		root["library"]       = JsonValue::make_array();
		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path == "/scope/api/steering") {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		const auto        params    = parse_query_params(query);
		const std::string req_model = params.count("model") ? params.at("model")
								    : (params.count("served") ? params.at("served") : "");
		std::string       target_model;
		ScopeModelRecord  mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;

		const std::string canon     = bound.store->resolve_canonical_checkpoint(target_model);
		auto              summaries = bound.store->list_concepts(target_model);
		JsonValue         arr       = JsonValue::make_array();
		for (const auto &s : summaries) {
			JsonValue item      = JsonValue::make_object();
			item["name"]        = JsonValue(s.name);
			item["title"]       = JsonValue(s.title);
			item["description"] = JsonValue(s.description);
			if (!s.error.empty())
				item["error"] = JsonValue(s.error);

			int64_t reader_layer = -1;
			if (!s.profile_json.empty()) {
				JsonValue pj;
				if (json_parse(s.profile_json, pj) == 0 && pj.is_object()) {
					if (const JsonValue *r = pj.find("reader"); r && r->is_object()) {
						const JsonValue *l = r->find("layer");
						if (!l || !l->is_number())
							l = r->find("best_layer");
						if (l && l->is_number())
							reader_layer = l->as_int();
					}
				}
			}

			bool      chat_stale = false;
			JsonValue cal_obj;
			bool      has_cal = false;
			if (!s.calibration_json.empty() && json_parse(s.calibration_json, cal_obj) == 0 && cal_obj.is_object())
				has_cal = true;
			if (has_cal) {
				if (const JsonValue *l = cal_obj.find("layer");
				    l && l->is_number() && reader_layer >= 0 && l->as_int() != reader_layer)
					chat_stale = true;
				JsonValue chat = JsonValue::make_object();
				if (const JsonValue *v = cal_obj.find("layer"))
					chat["layer"] = *v;
				if (const JsonValue *v = cal_obj.find("turns"))
					chat["turns"] = *v;
				if (const JsonValue *v = cal_obj.find("default_dose"))
					chat["default_dose"] = *v;
				else if (const JsonValue *v = cal_obj.find("dose"))
					chat["default_dose"] = *v;
				if (const JsonValue *v = cal_obj.find("good"))
					chat["good"] = *v;
				if (const JsonValue *v = cal_obj.find("plain"))
					chat["plain"] = *v;
				if (const JsonValue *v = cal_obj.find("strengths"))
					chat["strengths"] = *v;
				item["chat"] = std::move(chat);
			}
			item["chat_stale"] = JsonValue(chat_stale);
			arr.push_back(std::move(item));
		}

		JsonValue root     = JsonValue::make_object();
		root["checkpoint"] = JsonValue(canon);
		root["concepts"]   = std::move(arr);
		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path.rfind("/scope/api/steering/", 0u) == 0u &&
	    path.size() > std::strlen("/scope/api/steering/") + std::strlen("/chats") &&
	    path.compare(path.size() - 6u, 6u, "/chats") == 0) {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		const std::string raw_name =
		    path.substr(std::strlen("/scope/api/steering/"),
				path.size() - std::strlen("/scope/api/steering/") - 6u);
		const std::string cname = url_decode(raw_name, false);
		if (!is_valid_steer_name(cname)) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("invalid concept name"));
			return;
		}
		const auto        params    = parse_query_params(query);
		const std::string req_model = params.count("model") ? params.at("model") : "";
		std::string       target_model;
		ScopeModelRecord  mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;

		std::string chats_json;
		std::string cerr;
		int         rc = bound.store->get_concept_chats_json(target_model, cname, chats_json, &cerr);
		if (rc != 0) {
			send_json_response(fd, 404, "Not Found", make_detail_json(cerr.empty() ? "chats not found" : cerr));
			return;
		}
		JsonValue parsed;
		if (json_parse(chats_json, parsed) != 0 || !parsed.is_object()) {
			send_json_response(fd, 500, "Internal Server Error", make_detail_json("corrupt chats.json"));
			return;
		}
		if (params.count("dose")) {
			if (const JsonValue *by_dose = parsed.find("by_dose"); by_dose && by_dose->is_object()) {
				if (const JsonValue *entry = by_dose->find(params.at("dose")); entry && entry->is_object()) {
					send_json_response(fd, 200, "OK", json_stringify(*entry));
					return;
				}
			}
		}
		send_json_response(fd, 200, "OK", json_stringify(parsed));
		return;
	}

	if (path == "/scope/api/steer") {
		if (method != "POST") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		JsonValue   jbody;
		std::string jerr;
		if (json_parse(body, jbody, &jerr) != 0 || !jbody.is_object()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("invalid JSON body"));
			return;
		}
		const JsonValue *en = jbody.find("enabled");
		if (!en || !en->is_bool()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("boolean 'enabled' field is required"));
			return;
		}
		const JsonValue  *mj        = jbody.find("model");
		const std::string req_model = (mj && mj->is_string()) ? mj->as_string() : "";
		const bool        enabled   = en->as_bool();

		std::lock_guard<std::mutex> op_lk(config_op_mu_);
		bound = snapshot_bound();
		std::string      target_model;
		ScopeModelRecord mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;
		if (bound.store->set_steer_enabled(target_model, enabled) != 0) {
			send_json_response(fd, 500, "Internal Server Error", make_detail_json("failed to persist steer_enabled"));
			return;
		}
		JsonValue root        = JsonValue::make_object();
		root["model"]         = JsonValue(target_model);
		root["steer_enabled"] = JsonValue(enabled);
		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path == "/scope/api/steer/words") {
		if (method != "POST") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		JsonValue   jbody;
		std::string jerr;
		if (json_parse(body, jbody, &jerr) != 0 || !jbody.is_object()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("invalid JSON body"));
			return;
		}
		const JsonValue *name_v  = jbody.find("name");
		const JsonValue *words_v = jbody.find("words");
		const JsonValue *ids_v   = jbody.find("ids");
		const JsonValue *model_v = jbody.find("model");
		if (!name_v || !name_v->is_string() || !is_valid_steer_name(name_v->as_string())) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("valid 'name' is required"));
			return;
		}
		if (!words_v || !words_v->is_array()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("non-empty 'words' string array is required"));
			return;
		}
		const auto &words_arr = words_v->as_array();
		if (words_arr.empty()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("non-empty 'words' string array is required"));
			return;
		}
		std::vector<std::string> word_list;
		word_list.reserve(words_arr.size());
		for (const auto &wv : words_arr) {
			if (!wv.is_string() || wv.as_string().empty()) {
				send_json_response(fd, 400, "Bad Request",
						   make_detail_json("every entry in 'words' must be a non-empty string"));
				return;
			}
			word_list.push_back(wv.as_string());
		}
		const std::string wname     = name_v->as_string();
		const std::string req_model = (model_v && model_v->is_string()) ? model_v->as_string() : "";
		std::string       joined_words;
		for (size_t i = 0u; i < word_list.size(); ++i) {
			if (i > 0u)
				joined_words += ", ";
			joined_words += word_list[i];
		}

		std::lock_guard<std::mutex> op_lk(config_op_mu_);
		bound = snapshot_bound();
		std::string      target_model;
		ScopeModelRecord mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;
		if (!bound.engine || target_model != bound.model_name) {
			send_json_response(fd, 503, "Service Unavailable",
					   make_detail_json("word vector synthesis requires the active served model"));
			return;
		}
		std::shared_ptr<const LoadedJlens> jlens = bound.engine->active_jlens();
		if (!jlens || !jlens->loaded() || !jlens->has_edit_band) {
			send_json_response(fd, 400, "Bad Request",
					   make_detail_json("an active J-lens with an edit band is required for word edits"));
			return;
		}

		const uint32_t           vocab_size = bound.engine->config().vocab_size;
		std::vector<int32_t>     tok_ids;
		std::vector<std::string> cut_words;
		if (ids_v && !ids_v->is_null()) {
			if (!ids_v->is_array() || ids_v->as_array().empty()) {
				send_json_response(fd, 400, "Bad Request",
						   make_detail_json("'ids' must be a non-empty array of integer token IDs"));
				return;
			}
			const auto &ids_arr = ids_v->as_array();
			tok_ids.reserve(ids_arr.size());
			for (const auto &iv : ids_arr) {
				if (!iv.is_int()) {
					send_json_response(fd, 400, "Bad Request", make_detail_json("invalid token id in 'ids'"));
					return;
				}
				const int64_t raw_id = iv.as_int();
				if (raw_id < 0 || static_cast<uint64_t>(raw_id) >= vocab_size) {
					send_json_response(fd, 400, "Bad Request", make_detail_json("token id out of vocabulary range"));
					return;
				}
				tok_ids.push_back(static_cast<int32_t>(raw_id));
			}
		} else {
			tok_ids.reserve(word_list.size());
			for (const auto &wt : word_list) {
				std::vector<int32_t> enc = bound.engine->tokenizer().encode(wt, false);
				if (enc.empty()) {
					send_json_response(fd, 400, "Bad Request", make_detail_json("word tokenized to zero tokens"));
					return;
				}
				if (enc.size() > 1u) {
					std::vector<int32_t> sp_enc = bound.engine->tokenizer().encode(" " + wt, false);
					if (sp_enc.size() == 1u) {
						enc = std::move(sp_enc);
					} else {
						cut_words.push_back(wt);
					}
				}
				tok_ids.push_back(enc[0]);
			}
		}

		std::vector<float> lm_row;
		std::vector<float> onorm_w;
		std::string        serr;
		for (size_t i = 0u; i < tok_ids.size(); ++i) {
			std::vector<float> cur_row;
			std::vector<float> cur_onorm;
			int                erc = bound.engine->extract_lm_head_row(tok_ids[i], cur_row, cur_onorm, &serr);
			if (erc != 0) {
				send_json_response(fd, 500, "Internal Server Error",
						   make_detail_json(serr.empty() ? "failed to extract lm_head row" : serr));
				return;
			}
			if (i == 0u) {
				lm_row  = std::move(cur_row);
				onorm_w = std::move(cur_onorm);
			} else {
				if (cur_row.size() != lm_row.size()) {
					send_json_response(fd, 500, "Internal Server Error",
							   make_detail_json("inconsistent lm_head row dimension"));
					return;
				}
				for (size_t j = 0u; j < lm_row.size(); ++j)
					lm_row[j] += cur_row[j];
			}
		}
		if (tok_ids.size() > 1u) {
			const float inv = 1.0f / static_cast<float>(tok_ids.size());
			for (float &x : lm_row)
				x *= inv;
		}

		std::map<std::string, ScopeTensor> tensors;
		std::pair<uint32_t, uint32_t>      band{};
		int rc = synthesize_word_vectors(*jlens, lm_row.data(),
						 onorm_w.empty() ? nullptr : onorm_w.data(),
						 bound.d_model, tensors, band, &serr);
		if (rc != 0) {
			send_json_response(fd, 400, "Bad Request",
					   make_detail_json(serr.empty() ? "word vector synthesis failed" : serr));
			return;
		}

		rc = bound.store->save_word_vectors(target_model, wname, joined_words, tok_ids[0],
						    band.first, band.second, tensors, &serr);
		if (rc == -EEXIST) {
			send_json_response(fd, 409, "Conflict",
					   make_detail_json(serr.empty() ? "concept already exists with that name" : serr));
			return;
		}
		if (rc != 0) {
			send_json_response(fd, 500, "Internal Server Error",
					   make_detail_json(serr.empty() ? "failed to save word vectors" : serr));
			return;
		}

		JsonValue root  = JsonValue::make_object();
		root["name"]    = JsonValue(wname);
		root["model"]   = JsonValue(target_model);
		JsonValue jband = JsonValue::make_array();
		jband.push_back(JsonValue(static_cast<int64_t>(band.first)));
		jband.push_back(JsonValue(static_cast<int64_t>(band.second)));
		root["band"]   = std::move(jband);
		JsonValue jcut = JsonValue::make_array();
		for (const auto &cw : cut_words)
			jcut.push_back(JsonValue(cw));
		root["cut"] = std::move(jcut);
		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path == "/scope/api/concept/delete") {
		if (method != "POST") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		JsonValue   jbody;
		std::string jerr;
		if (json_parse(body, jbody, &jerr) != 0 || !jbody.is_object()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("invalid JSON body"));
			return;
		}
		const JsonValue *name_v  = jbody.find("name");
		const JsonValue *model_v = jbody.find("model");
		if (!name_v || !name_v->is_string() || !is_valid_steer_name(name_v->as_string())) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("valid concept 'name' is required"));
			return;
		}
		const std::string cname     = name_v->as_string();
		const std::string req_model = (model_v && model_v->is_string()) ? model_v->as_string() : "";

		std::lock_guard<std::mutex> op_lk(config_op_mu_);
		bound = snapshot_bound();
		std::string      target_model;
		ScopeModelRecord mrec;
		if (!resolve_model(req_model, target_model, mrec))
			return;

		std::string canon;
		std::string derr;
		int         rc = bound.store->delete_concept(target_model, cname, &canon, &derr);
		if (rc == -ENOENT) {
			send_json_response(fd, 404, "Not Found", make_detail_json(derr.empty() ? "concept not found" : derr));
			return;
		}
		if (rc == -EINVAL) {
			send_json_response(fd, 400, "Bad Request", make_detail_json(derr));
			return;
		}
		if (rc == -EPERM) {
			send_json_response(fd, 403, "Forbidden", make_detail_json(derr));
			return;
		}
		if (rc != 0) {
			send_json_response(fd, 500, "Internal Server Error",
					   make_detail_json(derr.empty() ? "failed to delete concept" : derr));
			return;
		}
		JsonValue root     = JsonValue::make_object();
		root["definition"] = JsonValue(false);
		root["checkpoint"] = JsonValue(canon);
		send_json_response(fd, 200, "OK", json_stringify(root));
		return;
	}

	if (path == "/scope/api/lookup") {
		if (method != "POST") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		JsonValue   jbody;
		std::string jerr;
		if (json_parse(body, jbody, &jerr) != 0 || !jbody.is_object()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("invalid JSON body"));
			return;
		}
		const JsonValue  *trace_v  = jbody.find("trace");
		const JsonValue  *client_v = jbody.find("client");
		const JsonValue  *ask_v    = jbody.find("ask");
		const JsonValue  *again_v  = jbody.find("again");
		const JsonValue  *stop_v   = jbody.find("stop");
		const std::string trace_id = (trace_v && trace_v->is_string()) ? trace_v->as_string() : "";
		const std::string client   = (client_v && client_v->is_string()) ? client_v->as_string() : "";
		const std::string ask_id   = (ask_v && ask_v->is_string()) ? ask_v->as_string() : "";
		const bool        is_again = (again_v && again_v->is_bool() && again_v->as_bool());
		const bool        is_stop  = (stop_v && stop_v->is_bool() && stop_v->as_bool());

		if (is_stop) {
			bool stopped = false;
			std::lock_guard<std::mutex> lk(lookup_mu_);
			for (auto &[tid, run] : active_lookups_) {
				if ((!trace_id.empty() && (tid == trace_id || run->rid == trace_id)) ||
				    (!ask_id.empty() && run->ask_id == ask_id)) {
					run->cancel_flag.store(true, std::memory_order_relaxed);
					stopped = true;
				}
			}
			JsonValue resp  = JsonValue::make_object();
			resp["stopped"] = JsonValue(stopped);
			send_json_response(fd, 200, "OK", json_stringify(resp));
			return;
		}

		if (trace_id.empty()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("'trace' id is required"));
			return;
		}
		if (!bound.store || !bound.store->is_open()) {
			send_json_response(fd, 503, "Service Unavailable", make_detail_json("scope store unavailable"));
			return;
		}
		if (!bound.has_ple) {
			send_json_response(fd, 400, "Bad Request",
					   make_detail_json("active model does not have PLE/Engram lookup layers"));
			return;
		}
		bound.store->flush();
		ScopeTraceRecord trec;
		if (bound.store->get_trace(trace_id, trec) != 0) {
			send_json_response(fd, 404, "Not Found", make_detail_json("trace not found: " + trace_id));
			return;
		}
		if (!trec.model_id.empty() && trec.model_id != bound.model_name) {
			send_json_response(fd, 400, "Bad Request",
					   make_detail_json("trace belongs to a different model: " + trec.model_id));
			return;
		}
		if (trec.prompt_tokens.empty() || trec.reply_tokens.empty()) {
			send_json_response(fd, 400, "Bad Request",
					   make_detail_json("trace has no prompt/reply tokens to score"));
			return;
		}
		const std::string canon_trace_id = trec.trace_id.empty() ? trace_id : trec.trace_id;

		uint32_t    cached_ng = 0u;
		std::string cached_payload;
		if (bound.store->get_lookup_cache(canon_trace_id, cached_ng, cached_payload) == 0 && !cached_payload.empty()) {
			send_json_response(fd, 200, "OK", cached_payload);
			return;
		}

		std::shared_ptr<LookupRun> run;
		bool                       is_owner = false;
		{
			std::lock_guard<std::mutex> lk(lookup_mu_);
			auto                        it = active_lookups_.find(canon_trace_id);
			if (it != active_lookups_.end()) {
				run = it->second;
			} else if (!is_again) {
				run           = std::make_shared<LookupRun>();
				run->trace_id = canon_trace_id;
				run->rid      = trec.rid;
				run->ask_id   = ask_id;
				active_lookups_.emplace(canon_trace_id, run);
				is_owner = true;
			}
		}

		if (!run) {
			send_json_response(fd, 404, "Not Found", make_detail_json("no active lookup for trace: " + canon_trace_id));
			return;
		}

		if (!is_owner) {
			std::unique_lock<std::mutex> rlk(run->mu);
			while (!run->done && !stop_requested.load(std::memory_order_acquire) &&
			       !is_fd_disconnected(fd))
				run->cv.wait_for(rlk, std::chrono::milliseconds(100));
			if (!run->done) {
				if (!is_fd_disconnected(fd))
					send_json_response(fd, 503, "Service Unavailable", make_detail_json("server stopping"));
				return;
			}
			const char *reason = (run->http_status == 200) ? "OK"
							       : (run->http_status == 400 ? "Bad Request"
											  : (run->http_status == 404 ? "Not Found"
														     : (run->http_status == 409 ? "Conflict"
																		: (run->http_status == 503 ? "Service Unavailable"
																					   : "Internal Server Error"))));
			send_json_response(fd, run->http_status, reason, run->body);
			return;
		}

		auto finish_run = [&](int status, std::string payload) {
			{
				std::lock_guard<std::mutex> rlk(run->mu);
				run->http_status = status;
				run->body        = payload;
				run->done        = true;
			}
			run->cv.notify_all();
			{
				std::lock_guard<std::mutex> lk(lookup_mu_);
				auto                        it = active_lookups_.find(canon_trace_id);
				if (it != active_lookups_.end() && it->second == run)
					active_lookups_.erase(it);
			}
			const char *reason = (status == 200) ? "OK"
							     : (status == 400 ? "Bad Request"
									      : (status == 404 ? "Not Found"
											       : (status == 409 ? "Conflict"
														: (status == 503 ? "Service Unavailable"
																 : "Internal Server Error"))));
			send_json_response(fd, status, reason, payload);
		};

		if (!bound.engine || !bound.exclusive_runner) {
			finish_run(503, make_detail_json("engine exclusive runner unavailable"));
			return;
		}
		std::vector<int32_t> all_tokens;
		all_tokens.reserve(trec.prompt_tokens.size() + trec.reply_tokens.size());
		all_tokens.insert(all_tokens.end(), trec.prompt_tokens.begin(), trec.prompt_tokens.end());
		all_tokens.insert(all_tokens.end(), trec.reply_tokens.begin(), trec.reply_tokens.end());
		const uint32_t score_start = static_cast<uint32_t>(trec.prompt_tokens.size() - 1u);

		ScoreSequenceResult res_on;
		ScoreSequenceResult res_off;
		std::string         run_err;
		int                 run_rc = bound.exclusive_runner(
		    [&](DualGpuEngine &eng, std::string *rerr) -> int {
			    auto make_progress = [&](uint32_t reading,
						     std::chrono::steady_clock::time_point t0) {
				    return [&, reading, t0](uint32_t done_t, uint32_t next_t, uint32_t total_t) {
					    if (client.empty() || total_t == 0u)
						    return;
					    const double elapsed =
						std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
					    const double done_f = static_cast<double>(done_t) / static_cast<double>(total_t);
					    const double next_f = static_cast<double>(next_t) / static_cast<double>(total_t);
					    const double expect = (done_f > 0.05) ? (elapsed / done_f) : 0.0;
					    hub_.broadcast_lookup(client, ask_id, reading, done_f, next_f, elapsed, expect);
				    };
			    };

			    ScoreSequenceOptions opt_on;
			    opt_on.score_start_pos = score_start;
			    opt_on.top_k           = 10u;
			    opt_on.cancel_flag     = &run->cancel_flag;
			    opt_on.on_progress     = make_progress(0u, std::chrono::steady_clock::now());
			    int rc = eng.score_sequence(all_tokens, opt_on, res_on, rerr);
			    if (rc != 0)
				    return rc;

			    auto off_plan             = std::make_shared<ScopePlan>();
			    off_plan->disable_lookup  = true;
			    off_plan->steer_signature = compute_steer_signature({}, true);
			    ScoreSequenceOptions opt_off;
			    opt_off.scope_plan      = std::move(off_plan);
			    opt_off.score_start_pos = score_start;
			    opt_off.top_k           = 10u;
			    opt_off.cancel_flag     = &run->cancel_flag;
			    opt_off.on_progress     = make_progress(1u, std::chrono::steady_clock::now());
			    return eng.score_sequence(all_tokens, opt_off, res_off, rerr);
		    },
		    &run->cancel_flag, &run_err);

		if (run_rc == -ECANCELED) {
			if (stop_requested.load(std::memory_order_acquire))
				finish_run(503, make_detail_json("server stopping"));
			else
				finish_run(409, make_detail_json("lookup cancelled"));
			return;
		}
		if (run_rc == -EBUSY || run_rc == -EAGAIN) {
			finish_run(503, make_detail_json(run_err.empty() ? "server busy: lookup queue full" : run_err));
			return;
		}
		if (run_rc == -EINVAL) {
			finish_run(400, make_detail_json(run_err.empty() ? "invalid lookup sequence" : run_err));
			return;
		}
		if (run_rc == -ENOSPC) {
			finish_run(503, make_detail_json(run_err.empty() ? "insufficient KV capacity for lookup" : run_err));
			return;
		}
		if (run_rc != 0) {
			finish_run(500, make_detail_json(run_err.empty() ? "lookup scoring failed" : run_err));
			return;
		}

		const uint32_t    ngram = std::max<uint32_t>(1u, bound.ple_ngram_size);
		JsonValue         ans   = JsonValue::make_object();
		ans["trace"]            = JsonValue(canon_trace_id);
		ans["ngram"]            = JsonValue(static_cast<int64_t>(ngram));
		JsonValue j_ids         = JsonValue::make_array();
		JsonValue j_lp_on       = JsonValue::make_array();
		JsonValue j_lp_off      = JsonValue::make_array();
		JsonValue j_top_ids_on  = JsonValue::make_array();
		JsonValue j_top_lp_on   = JsonValue::make_array();
		JsonValue j_top_ids_off = JsonValue::make_array();
		JsonValue j_top_lp_off  = JsonValue::make_array();
		std::set<int32_t> vocab_ids;

		const size_t n_rows = std::min(res_on.target_ids.size(), res_off.target_ids.size());
		for (size_t i = 0u; i < n_rows; i++) {
			j_ids.push_back(JsonValue(static_cast<int64_t>(res_on.target_ids[i])));
			vocab_ids.insert(res_on.target_ids[i]);
			j_lp_on.push_back(JsonValue(static_cast<double>(res_on.target_logprobs[i])));
			j_lp_off.push_back(JsonValue(static_cast<double>(res_off.target_logprobs[i])));

			JsonValue tion = JsonValue::make_array();
			JsonValue tlon = JsonValue::make_array();
			for (size_t k = 0u; k < res_on.top_ids[i].size(); k++) {
				tion.push_back(JsonValue(static_cast<int64_t>(res_on.top_ids[i][k])));
				tlon.push_back(JsonValue(static_cast<double>(res_on.top_logprobs[i][k])));
				vocab_ids.insert(res_on.top_ids[i][k]);
			}
			j_top_ids_on.push_back(std::move(tion));
			j_top_lp_on.push_back(std::move(tlon));

			JsonValue tioff = JsonValue::make_array();
			JsonValue tloff = JsonValue::make_array();
			for (size_t k = 0u; k < res_off.top_ids[i].size(); k++) {
				tioff.push_back(JsonValue(static_cast<int64_t>(res_off.top_ids[i][k])));
				tloff.push_back(JsonValue(static_cast<double>(res_off.top_logprobs[i][k])));
				vocab_ids.insert(res_off.top_ids[i][k]);
			}
			j_top_ids_off.push_back(std::move(tioff));
			j_top_lp_off.push_back(std::move(tloff));
		}

		JsonValue j_vocab = JsonValue::make_object();
		for (int32_t tid : vocab_ids)
			j_vocab[std::to_string(tid)] = JsonValue(bound.engine->tokenizer().decode_token(tid));

		ans["ids"]         = std::move(j_ids);
		ans["lp_on"]       = std::move(j_lp_on);
		ans["lp_off"]      = std::move(j_lp_off);
		ans["top_ids_on"]  = std::move(j_top_ids_on);
		ans["top_lp_on"]   = std::move(j_top_lp_on);
		ans["top_ids_off"] = std::move(j_top_ids_off);
		ans["top_lp_off"]  = std::move(j_top_lp_off);
		ans["vocab"]       = std::move(j_vocab);

		const std::string payload = json_stringify(ans);
		(void)bound.store->put_lookup_cache(canon_trace_id, ngram, payload);
		finish_run(200, payload);
		return;
	}

	if (path == "/scope/api/jobs") {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		send_json_response(fd, 200, "OK", json_stringify(job_manager_.get_jobs_json()));
		return;
	}

	{
		std::string job_id;
		bool        bad_id = false;
		if (match_job_action_path(path, "/cancel", job_id, bad_id)) {
			if (method != "POST") {
				send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
				return;
			}
			if (bad_id) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("invalid job id"));
				return;
			}
			if (!bound.store || !bound.store->is_open()) {
				send_json_response(fd, 503, "Service Unavailable", make_detail_json("scope store unavailable"));
				return;
			}
			bool        cancelled = false;
			std::string jerr;
			const int   rc = job_manager_.cancel_job(job_id, cancelled, &jerr);
			if (rc != 0) {
				send_job_errno(fd, rc, jerr, "failed to cancel job");
				return;
			}
			JsonValue resp    = JsonValue::make_object();
			resp["ok"]        = JsonValue(true);
			resp["job"]       = JsonValue(job_id);
			resp["cancelled"] = JsonValue(cancelled);
			send_json_response(fd, 200, "OK", json_stringify(resp));
			return;
		}
		if (match_job_action_path(path, "/seen", job_id, bad_id)) {
			if (method != "POST") {
				send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
				return;
			}
			if (bad_id) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("invalid job id"));
				return;
			}
			if (!bound.store || !bound.store->is_open()) {
				send_json_response(fd, 503, "Service Unavailable", make_detail_json("scope store unavailable"));
				return;
			}
			std::string jerr;
			const int   rc = job_manager_.mark_seen(job_id, &jerr);
			if (rc != 0) {
				send_job_errno(fd, rc, jerr, "failed to mark job seen");
				return;
			}
			JsonValue resp = JsonValue::make_object();
			resp["ok"]     = JsonValue(true);
			resp["job"]    = JsonValue(job_id);
			send_json_response(fd, 200, "OK", json_stringify(resp));
			return;
		}
	}

	if (path == "/scope/api/concept/learn") {
		if (method == "GET") {
			const auto        params = parse_query_params(query);
			const std::string name   = params.count("name") ? params.at("name") : "";
			const std::string model  = params.count("model") ? params.at("model") : "";
			const std::string corpus = params.count("corpus") ? params.at("corpus") : "";
			JsonValue         plan;
			std::string       jerr;
			const int         rc = job_manager_.plan_concept_learn(name, model, corpus, plan, &jerr);
			if (rc != 0) {
				send_job_errno(fd, rc, jerr, "failed to plan concept learn");
				return;
			}
			send_json_response(fd, 200, "OK", json_stringify(plan));
			return;
		}
		if (method == "POST") {
			JsonValue   jbody;
			std::string jerr;
			if (json_parse(body, jbody, &jerr) != 0 || !jbody.is_object()) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("invalid JSON body"));
				return;
			}
			const JsonValue *nv = jbody.find("name");
			if (!nv || !nv->is_string() || nv->as_string().empty()) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("'name' string is required"));
				return;
			}
			ConceptLearnRequest req;
			req.name = nv->as_string();
			std::string ferr;
			if (!parse_opt_string_field(jbody, "description", req.description, ferr) ||
			    !parse_opt_string_field(jbody, "corpus", req.corpus_path, ferr) ||
			    !parse_opt_string_field(jbody, "model", req.model, ferr) ||
			    !parse_opt_origin_field(jbody, req.origin, ferr)) {
				send_json_response(fd, 400, "Bad Request", make_detail_json(ferr));
				return;
			}
			std::string job_id;
			const int   rc = job_manager_.start_concept_learn(req, job_id, &jerr);
			if (rc != 0) {
				send_job_errno(fd, rc, jerr, "failed to start concept learn");
				return;
			}
			JsonValue resp = JsonValue::make_object();
			resp["job"]    = JsonValue(job_id);
			resp["kind"]   = JsonValue(std::string("learn"));
			resp["name"]   = JsonValue(req.name);
			send_json_response(fd, 202, "Accepted", json_stringify(resp));
			return;
		}
		send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
		return;
	}

	if (path == "/scope/api/concept/calibrate") {
		if (method != "POST") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
		JsonValue   jbody;
		std::string jerr;
		if (json_parse(body, jbody, &jerr) != 0 || !jbody.is_object()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("invalid JSON body"));
			return;
		}
		const JsonValue *nv = jbody.find("name");
		if (!nv || !nv->is_string() || nv->as_string().empty()) {
			send_json_response(fd, 400, "Bad Request", make_detail_json("'name' string is required"));
			return;
		}
		ConceptCalibrateRequest req;
		req.name = nv->as_string();
		std::string ferr;
		if (!parse_opt_string_field(jbody, "model", req.model, ferr) ||
		    !parse_opt_origin_field(jbody, req.origin, ferr)) {
			send_json_response(fd, 400, "Bad Request", make_detail_json(ferr));
			return;
		}
		std::string job_id;
		const int   rc = job_manager_.start_concept_calibrate(req, job_id, &jerr);
		if (rc != 0) {
			send_job_errno(fd, rc, jerr, "failed to start concept calibration");
			return;
		}
		JsonValue resp = JsonValue::make_object();
		resp["job"]    = JsonValue(job_id);
		resp["kind"]   = JsonValue(std::string("calibrate"));
		resp["name"]   = JsonValue(req.name);
		send_json_response(fd, 202, "Accepted", json_stringify(resp));
		return;
	}

	if (path == "/scope/api/lens/learn") {
		if (method == "GET") {
			const auto        params = parse_query_params(query);
			const std::string model  = params.count("model") ? params.at("model") : "";
			const std::string source = params.count("source") ? params.at("source") : "";
			const std::string until  = params.count("until") ? params.at("until") : "";
			uint32_t          windows       = 0u;
			uint32_t          window_tokens = 2048u;
			if (auto it = params.find("windows"); it != params.end() && !it->second.empty()) {
				if (!parse_nonneg_u32(it->second, windows)) {
					send_json_response(fd, 400, "Bad Request",
							   make_detail_json("'windows' must be a non-negative integer"));
					return;
				}
			}
			if (auto it = params.find("window_tokens"); it != params.end() && !it->second.empty()) {
				if (!parse_nonneg_u32(it->second, window_tokens) || window_tokens == 0u) {
					send_json_response(fd, 400, "Bad Request",
							   make_detail_json("'window_tokens' must be a positive integer"));
					return;
				}
			}
			JsonValue   plan;
			std::string jerr;
			const int   rc = job_manager_.plan_lens_learn(model, source, until, windows, window_tokens,
								      plan, &jerr);
			if (rc != 0) {
				send_job_errno(fd, rc, jerr, "failed to plan lens learn");
				return;
			}
			send_json_response(fd, 200, "OK", json_stringify(plan));
			return;
		}
		if (method == "POST") {
			JsonValue   jbody;
			std::string jerr;
			if (json_parse(body, jbody, &jerr) != 0 || !jbody.is_object()) {
				send_json_response(fd, 400, "Bad Request", make_detail_json("invalid JSON body"));
				return;
			}
			LensLearnRequest req;
			std::string      ferr;
			if (!parse_opt_string_field(jbody, "model", req.model, ferr) ||
			    !parse_opt_string_field(jbody, "source", req.source_path, ferr) ||
			    !parse_opt_string_field(jbody, "until", req.until_hhmm, ferr) ||
			    !parse_opt_u32_field(jbody, "windows", false, req.windows, ferr) ||
			    !parse_opt_u32_field(jbody, "window_tokens", true, req.window_tokens, ferr) ||
			    !parse_opt_u32_field(jbody, "stride", true, req.stride, ferr) ||
			    !parse_opt_origin_field(jbody, req.origin, ferr)) {
				send_json_response(fd, 400, "Bad Request", make_detail_json(ferr));
				return;
			}
			if (const JsonValue *fv = jbody.find("fresh"); fv && !fv->is_null()) {
				if (!fv->is_bool()) {
					send_json_response(fd, 400, "Bad Request", make_detail_json("'fresh' must be a boolean"));
					return;
				}
				req.fresh = fv->as_bool();
			}
			std::string job_id;
			const int   rc = job_manager_.start_lens_learn(req, job_id, &jerr);
			if (rc != 0) {
				send_job_errno(fd, rc, jerr, "failed to start lens learn");
				return;
			}
			JsonValue resp = JsonValue::make_object();
			resp["job"]    = JsonValue(job_id);
			resp["kind"]   = JsonValue(std::string("lens-learn"));
			send_json_response(fd, 202, "Accepted", json_stringify(resp));
			return;
		}
		send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
		return;
	}

	if (path.rfind("/scope/api/traces/", 0u) == 0u) {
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
    bool                                                peer_is_loopback,
    ScopeHookError                                     *hook_err)
{
	if (hook_err)
		*hook_err = ScopeHookError{};

	auto fail_hook = [&](int code, const std::string &msg) -> RequestHookGuard {
		if (hook_err) {
			hook_err->http_status = code;
			hook_err->detail      = msg;
		}
		return RequestHookGuard{};
	};

	ScopeRequestHeaders hdrs = parse_scope_headers(headers);
	std::string         scope_hdr_err;
	const bool          headers_ok = validate_scope_request_headers(headers, &scope_hdr_err);
	if (!peer_is_loopback || !headers_ok) {
		if ((hdrs.has_steer && !hdrs.steer.empty()) || (hdrs.has_edit && !hdrs.edit.empty()))
			return fail_hook(403, !peer_is_loopback ? "scope steering is loopback-only" : scope_hdr_err);
		return RequestHookGuard{};
	}

	const BoundSnapshot bound     = snapshot_bound();
	const std::string   eff_model = model_name.empty() ? bound.model_name : model_name;

	ParsedEditHeader parsed_edit;
	bool             has_edit_active = false;
	ParsedSteerSpec  parsed_steer;
	bool             has_steer_active = false;
	std::string      steer_label;
	std::string      edit_of;
	int32_t          edit_at = -1;
	if (hdrs.has_edit && !hdrs.edit.empty()) {
		std::string perr;
		if (parse_edit_header(hdrs.edit, parsed_edit, &perr) != 0)
			return fail_hook(400, perr.empty() ? "invalid X-Scope-Edit header" : perr);
		has_edit_active = true;
	}
	if (hdrs.has_steer && !hdrs.steer.empty()) {
		std::string perr;
		if (parse_steer_header(hdrs.steer, parsed_steer, &perr) != 0)
			return fail_hook(400, perr.empty() ? "invalid X-Scope-Steer header" : perr);
		has_steer_active = !parsed_steer.clauses.empty();
	}

	std::vector<SteerOp> compiled_ops;
	if (has_edit_active || has_steer_active) {
		if (!bound.store || !bound.store->is_open())
			return fail_hook(503, "scope store unavailable");
		ScopeModelRecord mrec;
		if (bound.store->get_model(eff_model, mrec) != 0)
			return fail_hook(404, "unknown model: " + eff_model);
		if (!mrec.steer_enabled)
			return fail_hook(403, "steering is disabled on this server (POST /scope/api/steer to enable)");

		if (has_edit_active) {
			bound.store->flush();
			ScopeTraceRecord base_trace;
			if (bound.store->get_trace(parsed_edit.rid, base_trace) != 0)
				return fail_hook(404, "edit base trace not found: " + parsed_edit.rid);
			if (!base_trace.model_id.empty() && base_trace.model_id != eff_model)
				return fail_hook(400, "edit base trace belongs to a different model: " + base_trace.model_id);
			if (parsed_edit.at > base_trace.reply_tokens.size())
				return fail_hook(400, "edit token index out of range for trace " + parsed_edit.rid);
			std::vector<int32_t> spliced = base_trace.prompt_tokens;
			std::vector<int32_t> reply_prefix(
			    base_trace.reply_tokens.begin(),
			    base_trace.reply_tokens.begin() + static_cast<ptrdiff_t>(parsed_edit.at));
			spliced.insert(spliced.end(), reply_prefix.begin(), reply_prefix.end());
			if (spliced.empty())
				return fail_hook(400, "edited prompt is empty");
			if (bound.engine) {
				const uint32_t vocab_size = bound.engine->config().vocab_size;
				for (int32_t tid : spliced) {
					if (tid < 0 || static_cast<uint64_t>(tid) >= vocab_size)
						return fail_hook(400, "edited prompt contains out-of-range token id");
				}
				if (spliced.size() > bound.engine->options().context_len)
					return fail_hook(400, "edited prompt exceeds server context_len");
				if (spliced.size() > bound.engine->effective_kv_seq_limit())
					return fail_hook(400, "edited prompt exceeds --kv-pool-tokens capacity");
			}
			std::vector<SteerOp> edit_ops;
			std::string          cerr;
			const int64_t        edit_pos = static_cast<int64_t>(spliced.size()) - 1;
			int                  rc = compile_steer_spec(*bound.store, eff_model, bound.n_layers,
								     bound.d_model, parsed_edit.steer, edit_pos,
								     edit_ops, &cerr);
			if (rc != 0)
				return fail_hook(rc == -ENOENT ? 404 : 400,
						 cerr.empty() ? "failed to compile X-Scope-Edit" : cerr);
			if (req.constraint && !reply_prefix.empty()) {
				ScopedConstraintCheckpoint ckpt(req.constraint.get());
				for (int32_t tid : reply_prefix) {
					if (!req.constraint->accept_token(tid))
						return fail_hook(400, "edited reply prefix is incompatible with request grammar constraint");
				}
				/* Keep the advanced grammar state: consume the checkpoint without restoring. */
				req.constraint->save_checkpoint();
			}
			req.prompt_ids            = std::move(spliced);
			req.prefix_checkpoint_pos = 0u;
			if (hook_err) {
				hook_err->edited            = true;
				hook_err->edit_reply_prefix = std::move(reply_prefix);
			}
			edit_of     = parsed_edit.rid;
			edit_at     = static_cast<int32_t>(parsed_edit.at);
			steer_label = parsed_edit.steer.canonical_label;
			compiled_ops.insert(compiled_ops.end(),
					    std::make_move_iterator(edit_ops.begin()),
					    std::make_move_iterator(edit_ops.end()));
		}
		if (has_steer_active) {
			std::vector<SteerOp> steer_ops;
			std::string          cerr;
			int                  rc = compile_steer_spec(*bound.store, eff_model, bound.n_layers,
								     bound.d_model, parsed_steer, /*only_at_pos=*/-1,
								     steer_ops, &cerr);
			if (rc != 0)
				return fail_hook(rc == -ENOENT ? 404 : 400,
						 cerr.empty() ? "failed to compile X-Scope-Steer" : cerr);
			if (!steer_label.empty())
				steer_label += "+";
			steer_label += parsed_steer.canonical_label;
			compiled_ops.insert(compiled_ops.end(),
					    std::make_move_iterator(steer_ops.begin()),
					    std::make_move_iterator(steer_ops.end()));
		}
		std::stable_sort(compiled_ops.begin(), compiled_ops.end(),
				 [](const SteerOp &a, const SteerOp &b) { return a.layer < b.layer; });
	}

	if (!hdrs.trace && compiled_ops.empty())
		return RequestHookGuard{};

	auto plan = req.scope_plan ? std::make_shared<ScopePlan>(*req.scope_plan) : std::make_shared<ScopePlan>();
	if (!compiled_ops.empty()) {
		plan->steer_ops.insert(plan->steer_ops.end(),
				       std::make_move_iterator(compiled_ops.begin()),
				       std::make_move_iterator(compiled_ops.end()));
		std::stable_sort(plan->steer_ops.begin(), plan->steer_ops.end(),
				 [](const SteerOp &a, const SteerOp &b) { return a.layer < b.layer; });
		plan->steer_signature = compute_steer_signature(plan->steer_ops, plan->disable_lookup);
	}

	if (!hdrs.trace) {
		req.scope_plan = std::move(plan);
		return RequestHookGuard{};
	}

	const uint32_t sub_flags = hub_.client_capture_flags(hdrs.client_id);
	plan->flags |= kScopeCaptureTokenStats;
	if (bound.n_experts > 0u && bound.top_k > 0u)
		plan->flags |= kScopeCaptureRouting;
	if ((sub_flags & kScopeCaptureWrites) != 0u)
		plan->flags |= kScopeCaptureWrites;

	int32_t captured_lens_step = -1;
	if (bound.active_lens_step >= 0 &&
	    static_cast<size_t>(bound.active_lens_step) < bound.lens_steps.size()) {
		plan->flags |= kScopeCaptureLens;
		plan->lens_layers  = bound.lens_steps[static_cast<size_t>(bound.active_lens_step)].layers;
		captured_lens_step = bound.active_lens_step;
	}
	req.scope_plan = std::move(plan);

	const std::string rid       = "cinder-" + std::to_string(next_rid_.fetch_add(1u, std::memory_order_relaxed));
	const std::string client_id = hdrs.client_id;

	auto state                 = std::make_shared<RequestHookGuard::TraceState>();
	state->cap_tokens          = trace_cap_tokens_.load(std::memory_order_relaxed);
	state->trace.trace_id      = rid;
	state->trace.rid           = rid;
	state->trace.client_id     = client_id;
	state->trace.model_id      = eff_model;
	state->trace.checkpoint_id = eff_model;
	state->trace.prompt_tokens = req.prompt_ids;
	state->trace.steer_label   = steer_label;
	state->trace.edit_of       = edit_of;
	state->trace.edit_at       = edit_at;
	state->trace.lens_step     = captured_lens_step;

	hub_.broadcast_start(client_id, rid, eff_model, edit_of, edit_at);
	ScopeLiveHub *hub_ptr = &hub_;
	on_prefill            = [hub_ptr, client_id, rid](uint32_t read) {
        hub_ptr->broadcast_prefill(client_id, rid, read);
	};
	on_token = [hub_ptr, client_id, rid, &tok, state](const ScopeTokenEvent &ev) {
		state->total_tokens.fetch_add(1u, std::memory_order_relaxed);
		hub_ptr->broadcast_token(client_id, rid, ev, tok);

		bool     emit_capped = false;
		uint32_t cap_at      = 0u;
		{
			std::lock_guard<std::mutex> lk(state->mu);
			const auto                  now = std::chrono::steady_clock::now();
			if (!state->has_first_tok) {
				state->has_first_tok  = true;
				state->first_tok_time = now;
			}
			state->last_tok_time = now;

			if (state->cap_tokens > 0u && state->trace.reply_tokens.size() >= state->cap_tokens) {
				if (state->trace.capped_at == 0)
					state->trace.capped_at = static_cast<int32_t>(state->trace.reply_tokens.size());
				if (!state->capped_sent) {
					state->capped_sent = true;
					emit_capped        = true;
					cap_at             = static_cast<uint32_t>(state->trace.capped_at);
				}
			} else {
				state->trace.reply_tokens.push_back(ev.token_id);
				if (ev.step.n_moe_layers > 0u && ev.step.expert_k > 0u &&
				    ev.step.expert_ids.size() ==
				        static_cast<size_t>(ev.step.n_moe_layers) * ev.step.expert_k &&
				    ev.step.expert_shares.size() == ev.step.expert_ids.size()) {
					if (state->trace.n_moe_layers == 0u) {
						state->trace.n_moe_layers = ev.step.n_moe_layers;
						state->trace.expert_k     = ev.step.expert_k;
					}
					if (state->trace.n_moe_layers == ev.step.n_moe_layers &&
					    state->trace.expert_k == ev.step.expert_k) {
						state->trace.routing_ids.insert(state->trace.routing_ids.end(),
						                                ev.step.expert_ids.begin(),
						                                ev.step.expert_ids.end());
						state->trace.routing_shares.insert(state->trace.routing_shares.end(),
						                                   ev.step.expert_shares.begin(),
						                                   ev.step.expert_shares.end());
					}
				}
			}
		}
		if (emit_capped)
			hub_ptr->broadcast_capped(client_id, rid, cap_at);
	};

	return RequestHookGuard(hub_ptr, client_id, rid, std::move(state), bound.store);
}

void ScopeServer::shutdown()
{
	shutdown_requested_.store(true, std::memory_order_release);
	cancel_all_lookups();
	hub_.shutdown();
	job_manager_.unbind();
}

} /* namespace cinder::scope */
