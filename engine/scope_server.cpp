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
	BoundSnapshot snap;
	snap.engine           = engine_;
	snap.model_name       = model_name_;
	snap.n_layers         = n_layers_;
	snap.d_model          = d_model_;
	snap.n_experts        = n_experts_;
	snap.top_k            = top_k_;
	snap.n_moe_layers     = n_moe_layers_;
	snap.hc_mult          = hc_mult_;
	snap.has_ple          = has_ple_;
	snap.lens_steps       = lens_steps_;
	snap.active_lens_step = active_lens_step_;
	snap.active_lens_name = active_lens_name_;
	snap.store            = store_;
	return snap;
}

void ScopeServer::set_trace_cap_tokens(uint32_t cap)
{
	trace_cap_tokens_.store(cap > 0u ? cap : 1u, std::memory_order_relaxed);
}

int ScopeServer::bind_engine(DualGpuEngine     *engine,
                             const std::string &model_name,
                             const std::string &scope_dir,
                             std::string       *err)
{
	if (!engine) {
		if (err)
			*err = "null engine";
		return -EINVAL;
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

	{
		std::lock_guard<std::mutex> lk(state_mu_);
		engine_           = engine;
		model_name_       = model_name;
		n_layers_         = n_layers;
		d_model_          = d_model;
		n_experts_        = n_experts;
		top_k_            = top_k;
		n_moe_layers_     = n_moe_layers;
		hc_mult_          = hc_mult;
		has_ple_          = has_ple;
		lens_steps_       = std::move(lens_steps);
		active_lens_step_ = restored_step;
		active_lens_name_ = std::move(restored_lens);
		store_            = std::move(store);
	}

	return open_rc;
}

void ScopeServer::unbind_and_flush()
{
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
                                      std::string       *warning_out)
{
	BoundSnapshot snap = snapshot_bound();
	if (!snap.engine || !snap.store || target_model != snap.model_name)
		return;

	const bool wants_best = activate_best_if_logit &&
	                        (snap.active_lens_name.empty() || snap.active_lens_name == "logit");
	if ((snap.active_lens_name.empty() || snap.active_lens_name == "logit") && !wants_best) {
		snap.engine->set_active_jlens(nullptr);
		return;
	}

	std::shared_ptr<LoadedJlens> loaded;
	std::string                  chosen = "logit";
	std::string                  warn;
	if (snap.n_layers > 0u && snap.d_model > 0u) {
		const auto cands = snap.store->list_lenses(target_model, snap.n_layers, snap.d_model);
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
                              std::atomic<bool>         &stop_requested)
{
	if (!is_loopback_peer(fd)) {
		send_json_response(fd, 403, "Forbidden", make_detail_json("scope API is loopback-only"));
		return;
	}

	if (!snap.ready) {
		send_json_response(fd, 503, "Service Unavailable", make_detail_json("server not ready"));
		return;
	}

	if (path == "/scope/api/status") {
		if (method != "GET") {
			send_json_response(fd, 405, "Method Not Allowed", make_detail_json("method not allowed"));
			return;
		}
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
		hub_.serve_sse_loop(sub_id, stop_requested);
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

	if (path == "/scope/api/jobs" || path.rfind("/scope/api/jobs/", 0u) == 0u ||
	    path == "/scope/api/lens/learn" || path == "/scope/api/concepts" ||
	    path == "/scope/api/concept/learn" || path == "/scope/api/concept/calibrate" ||
	    path == "/scope/api/concept/delete" || path == "/scope/api/steering" ||
	    path.rfind("/scope/api/steering/", 0u) == 0u || path == "/scope/api/steer" ||
	    path == "/scope/api/steer/words" || path == "/scope/api/lookup" ||
	    path.rfind("/scope/api/traces/", 0u) == 0u) {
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

	const BoundSnapshot bound     = snapshot_bound();
	const uint32_t      sub_flags = hub_.client_capture_flags(hdrs.client_id);

	auto plan = req.scope_plan ? std::make_shared<ScopePlan>(*req.scope_plan) : std::make_shared<ScopePlan>();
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

	const std::string rid        = "cinder-" + std::to_string(next_rid_.fetch_add(1u, std::memory_order_relaxed));
	const std::string client_id  = hdrs.client_id;
	const std::string eff_model  = model_name.empty() ? bound.model_name : model_name;

	auto state                     = std::make_shared<RequestHookGuard::TraceState>();
	state->cap_tokens              = trace_cap_tokens_.load(std::memory_order_relaxed);
	state->trace.trace_id          = rid;
	state->trace.rid               = rid;
	state->trace.client_id         = client_id;
	state->trace.model_id          = eff_model;
	state->trace.checkpoint_id     = eff_model;
	state->trace.prompt_tokens     = req.prompt_ids;
	state->trace.lens_step         = captured_lens_step;

	hub_.broadcast_start(client_id, rid, eff_model);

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
	hub_.shutdown();
}

} /* namespace cinder::scope */
