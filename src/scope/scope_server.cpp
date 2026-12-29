/*
 * Cinder Scope: engine/scope_server.cpp
 *
 * Loopback-only HTTP/SSE router for /scope/api/... and request-level
 * telemetry hook attachment + async SQLite trace persistence.
 */
#include "scope/scope_server.h"

#include "base/http_transport.h"
#include "base/json.h"
#include "runtime/scheduler/scheduler.h"
#include "scope/store/scope_store.h"
#include "scope/store/scope_steer.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <unordered_map>
#include <utility>

namespace cinder::scope {

namespace {

namespace fs = std::filesystem;

std::string to_lower_ascii(std::string_view sv)
{
	std::string out;
	out.reserve(sv.size());
	for (unsigned char c : sv)
		out.push_back(static_cast<char>(std::tolower(c)));
	return out;
}

void send_scope_response(int fd, int status, const char *content_type, const std::string &body,
                         const http::HttpReplyContext &reply_ctx,
                         std::string_view extra_headers = {})
{
	(void)http::send_http_response(fd, status, content_type ? content_type : "", body,
	                               reply_ctx, extra_headers);
}

void send_json_response(int fd, int status, const std::string &body,
                        const http::HttpReplyContext &reply_ctx)
{
	send_scope_response(fd, status, "application/json", body, reply_ctx);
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
	return cfg.moe_layer_count(n_depth);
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

bool is_loopback_peer_addr(const struct sockaddr *sa, socklen_t len)
{
	return http::is_loopback_peer_addr(sa, len);
}

bool is_loopback_peer(int fd)
{
	return http::is_loopback_peer(fd);
}

bool is_loopback_host_header(std::string_view host)
{
	return http::is_loopback_host_header(host);
}

bool is_loopback_origin(std::string_view origin)
{
	return http::is_loopback_origin(origin);
}

bool is_cross_site_fetch(const std::unordered_map<std::string, std::string> &headers)
{
	return http::is_cross_site_fetch(headers);
}

bool validate_scope_request_headers(const std::unordered_map<std::string, std::string> &headers,
                                    std::string *err_out,
                                    std::string *allowed_origin_out)
{
	return http::validate_loopback_request_headers(headers, err_out, allowed_origin_out);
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

ScopeRouterBoundState ScopeServer::snapshot_bound() const
{
	std::lock_guard<std::mutex> lk(state_mu_);
	ScopeRouterBoundState b;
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
	lookup_state_.cancel_all();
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
	ScopeRouterBoundState snap = snapshot_bound();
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
	const http::HttpReplyContext empty_ctx{};
	if (!http::is_loopback_peer(fd)) {
		send_json_response(fd, 403, make_detail_json("scope API is loopback-only"),
		                   empty_ctx);
		return;
	}
	std::string hdr_err;
	std::string allowed_origin;
	if (!http::validate_loopback_request_headers(headers, &hdr_err, &allowed_origin)) {
		send_json_response(fd, 403, make_detail_json(hdr_err), empty_ctx);
		return;
	}
	http::HttpReplyContext reply_ctx;
	reply_ctx.allow_origin = allowed_origin;
	reply_ctx.vary = !allowed_origin.empty();
	reply_ctx.allow_scope_hdr = true;

	if (method == "OPTIONS") {
		reply_ctx.is_preflight = true;
		send_scope_response(fd, 204, "text/plain", "", reply_ctx);
		return;
	}

	if (!snap.ready || shutdown_requested_.load(std::memory_order_acquire)) {
		send_json_response(fd, 503, make_detail_json("server not ready"), reply_ctx);
		return;
	}

	if (path == "/scope/api/live") {
		if (method != "GET") {
			send_json_response(fd, 405, make_detail_json("method not allowed"),
			                   reply_ctx);
			return;
		}
		auto        params       = parse_query_params(query);
		std::string client_id    = params.count("client") ? params["client"] : "";
		bool        want_experts = is_truthy_param(params, "experts");
		bool        want_lens    = is_truthy_param(params, "lens");
		bool        want_writes  = is_truthy_param(params, "writes");
		uint64_t    sub_id       = hub_.subscribe(client_id, want_experts, want_lens, want_writes, fd);
		if (sub_id == 0u) {
			send_json_response(fd, 503,
			                   make_detail_json("too many live scope subscribers"),
			                   reply_ctx);
			return;
		}
		hub_.serve_sse_loop(sub_id, stop_requested, allowed_origin);
		return;
	}

	ScopeHttpRequest req;
	req.method = method;
	req.path = path;
	req.query = query;
	req.body = body;
	req.is_loopback = true;
	req.headers_valid = true;
	req.allowed_origin = allowed_origin;

	ScopeRouterDeps deps;
	deps.status = snap;
	deps.snapshot_bound = [this]() { return snapshot_bound(); };
	deps.with_config_lock =
		[this](const std::function<void(const ScopeRouterBoundState &)> &fn) {
			std::lock_guard<std::mutex> op_lk(config_op_mu_);
			fn(snapshot_bound());
		};
	deps.on_active_lens_step_changed = [this](const std::string &target_model, int32_t step) {
		std::lock_guard<std::mutex> lk(state_mu_);
		if (model_name_ == target_model)
			active_lens_step_ = step;
	};
	deps.on_active_lens_changed = [this](const std::string &target_model,
	                                     const std::string &lens_name) {
		std::lock_guard<std::mutex> lk(state_mu_);
		if (model_name_ == target_model)
			active_lens_name_ = lens_name;
	};
	deps.reload_active_jlens = [this](const std::string &target_model,
	                                  bool activate_best_if_logit, std::string *warning_out) {
		reload_active_jlens(target_model, activate_best_if_logit, warning_out);
	};
	deps.job_manager = &job_manager_;
	deps.lookup_state = &lookup_state_;
	deps.on_lookup_progress = [this](const std::string &client, const std::string &ask_id,
	                                 uint32_t reading, double done_f, double next_f,
	                                 double elapsed, double expect) {
		hub_.broadcast_lookup(client, ask_id, reading, done_f, next_f, elapsed, expect);
	};
	deps.stop_requested = &stop_requested;
	deps.is_disconnected = [fd]() { return is_fd_disconnected(fd); };

	const ScopeHttpResponse resp = route_scope_request(req, deps);
	if (!resp.handled) {
		send_json_response(fd, 404, make_detail_json("unknown scope endpoint"), reply_ctx);
		return;
	}
	if (resp.status > 0) {
		send_scope_response(fd, resp.status, resp.content_type.c_str(), resp.body,
		                    reply_ctx, resp.extra_headers);
	}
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

	const ScopeRouterBoundState bound = snapshot_bound();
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
