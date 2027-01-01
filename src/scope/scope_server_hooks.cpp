/*
 * Cinder Scope: scope_server_hooks.cpp
 *
 * RequestHookGuard trace lifecycle and ScopeServer::attach_request_hooks
 * implementation for X-Scope-Trace, X-Scope-Steer, and X-Scope-Edit.
 */
#include "scope/scope_server.h"

#include "runtime/scheduler/scheduler.h"
#include "scope/store/scope_steer.h"
#include "scope/store/scope_store.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <iterator>
#include <mutex>
#include <utility>
#include <vector>

namespace cinder::scope
{

struct ScopeServer::RequestHookGuard::TraceState {
	std::mutex mu;
	std::atomic<uint32_t> total_tokens{0u};
	ScopeTraceWrite trace;
	uint32_t cap_tokens = 16384u;
	bool has_first_tok = false;
	std::chrono::steady_clock::time_point first_tok_time{};
	std::chrono::steady_clock::time_point last_tok_time{};
	bool capped_sent = false;
};

ScopeServer::RequestHookGuard::RequestHookGuard(ScopeLiveHub *hub, std::string client_id,
                                                std::string rid,
                                                std::shared_ptr<TraceState> trace_state,
                                                std::weak_ptr<ScopeStore> store)
    : hub_(hub), client_id_(std::move(client_id)), rid_(std::move(rid)),
      trace_state_(std::move(trace_state)), store_(std::move(store)), active_(true)
{
}

ScopeServer::RequestHookGuard::~RequestHookGuard()
{
	finish();
}

ScopeServer::RequestHookGuard::RequestHookGuard(RequestHookGuard &&other) noexcept
    : hub_(other.hub_), client_id_(std::move(other.client_id_)), rid_(std::move(other.rid_)),
      trace_state_(std::move(other.trace_state_)), store_(std::move(other.store_)),
      active_(other.active_)
{
	other.active_ = false;
	other.hub_ = nullptr;
}

ScopeServer::RequestHookGuard &
ScopeServer::RequestHookGuard::operator=(RequestHookGuard &&other) noexcept
{
	if (this != &other) {
		finish();
		hub_ = other.hub_;
		client_id_ = std::move(other.client_id_);
		rid_ = std::move(other.rid_);
		trace_state_ = std::move(other.trace_state_);
		store_ = std::move(other.store_);
		active_ = other.active_;
		other.active_ = false;
		other.hub_ = nullptr;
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
			if (trace_state_->trace.reply_tokens.size() >= 2u &&
			    trace_state_->has_first_tok && n_tok >= 2u) {
				double secs =
					std::chrono::duration<double>(trace_state_->last_tok_time -
				                                      trace_state_->first_tok_time)
						.count();
				if (secs <= 0.0) {
					secs = std::chrono::duration<double>(
						       std::chrono::steady_clock::now() -
						       trace_state_->first_tok_time)
					               .count();
				}
				if (secs > 0.0)
					trace_state_->trace.decode_tps =
						static_cast<double>(n_tok - 1u) / secs;
			}
			if (!trace_state_->trace.reply_tokens.empty()) {
				trace_copy = std::move(trace_state_->trace);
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

ScopeServer::RequestHookGuard
ScopeServer::attach_request_hooks(const std::unordered_map<std::string, std::string> &headers,
                                  const std::string &model_name, const Tokenizer &tok,
                                  GenerateRequest &req, std::function<void(uint32_t)> &on_prefill,
                                  std::function<void(const ScopeTokenEvent &)> &on_token,
                                  bool peer_is_loopback, ScopeHookError *hook_err)
{
	if (hook_err)
		*hook_err = ScopeHookError{};

	auto fail_hook = [&](int code, const std::string &msg) -> RequestHookGuard {
		if (hook_err) {
			hook_err->http_status = code;
			hook_err->detail = msg;
		}
		return RequestHookGuard{};
	};

	ScopeRequestHeaders hdrs = parse_scope_headers(headers);
	std::string scope_hdr_err;
	const bool headers_ok = validate_scope_request_headers(headers, &scope_hdr_err);
	if (!peer_is_loopback || !headers_ok) {
		if ((hdrs.has_steer && !hdrs.steer.empty()) ||
		    (hdrs.has_edit && !hdrs.edit.empty()))
			return fail_hook(403, !peer_is_loopback ? "scope steering is loopback-only"
			                                        : scope_hdr_err);
		return RequestHookGuard{};
	}

	const ScopeRouterBoundState bound = snapshot_bound();
	const std::string eff_model = model_name.empty() ? bound.model_name : model_name;

	ParsedEditHeader parsed_edit;
	bool has_edit_active = false;
	ParsedSteerSpec parsed_steer;
	bool has_steer_active = false;
	std::string steer_label;
	std::string edit_of;
	int32_t edit_at = -1;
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
			return fail_hook(403, "steering is disabled on this server (POST "
			                      "/scope/api/steer to enable)");

		if (has_edit_active) {
			bound.store->flush();
			ScopeTraceRecord base_trace;
			if (bound.store->get_trace(parsed_edit.rid, base_trace) != 0)
				return fail_hook(404,
				                 "edit base trace not found: " + parsed_edit.rid);
			if (!base_trace.model_id.empty() && base_trace.model_id != eff_model)
				return fail_hook(400,
				                 "edit base trace belongs to a different model: " +
				                         base_trace.model_id);
			if (parsed_edit.at > base_trace.reply_tokens.size())
				return fail_hook(400, "edit token index out of range for trace " +
				                              parsed_edit.rid);
			std::vector<int32_t> spliced = base_trace.prompt_tokens;
			std::vector<int32_t> reply_prefix(
				base_trace.reply_tokens.begin(),
				base_trace.reply_tokens.begin() +
					static_cast<ptrdiff_t>(parsed_edit.at));
			spliced.insert(spliced.end(), reply_prefix.begin(), reply_prefix.end());
			if (spliced.empty())
				return fail_hook(400, "edited prompt is empty");
			if (bound.engine) {
				const uint32_t vocab_size = bound.engine->config().vocab_size;
				for (int32_t tid : spliced) {
					if (tid < 0 || static_cast<uint64_t>(tid) >= vocab_size)
						return fail_hook(400, "edited prompt contains "
						                      "out-of-range token id");
				}
				if (spliced.size() > bound.engine->options().context_len)
					return fail_hook(
						400, "edited prompt exceeds server context_len");
				if (spliced.size() > bound.engine->effective_kv_seq_limit())
					return fail_hook(
						400,
						"edited prompt exceeds --kv-pool-tokens capacity");
			}
			std::vector<SteerOp> edit_ops;
			std::string cerr;
			const int64_t edit_pos = static_cast<int64_t>(spliced.size()) - 1;
			int rc = compile_steer_spec(*bound.store, eff_model, bound.n_layers,
			                            bound.d_model, parsed_edit.steer, edit_pos,
			                            edit_ops, &cerr);
			if (rc != 0)
				return fail_hook(rc == -ENOENT ? 404 : 400,
				                 cerr.empty() ? "failed to compile X-Scope-Edit"
				                              : cerr);
			if (req.constraint && !reply_prefix.empty()) {
				ScopedConstraintCheckpoint ckpt(req.constraint.get());
				for (int32_t tid : reply_prefix) {
					if (!req.constraint->accept_token(tid))
						return fail_hook(
							400, "edited reply prefix is incompatible "
							     "with request grammar constraint");
				}
				/* Keep the advanced grammar state: consume the checkpoint without restoring. */
				req.constraint->save_checkpoint();
			}
			req.prompt_ids = std::move(spliced);
			req.prefix_checkpoint_pos = 0u;
			if (hook_err) {
				hook_err->edited = true;
				hook_err->edit_reply_prefix = std::move(reply_prefix);
			}
			edit_of = parsed_edit.rid;
			edit_at = static_cast<int32_t>(parsed_edit.at);
			steer_label = parsed_edit.steer.canonical_label;
			compiled_ops.insert(compiled_ops.end(),
			                    std::make_move_iterator(edit_ops.begin()),
			                    std::make_move_iterator(edit_ops.end()));
		}
		if (has_steer_active) {
			std::vector<SteerOp> steer_ops;
			std::string cerr;
			int rc = compile_steer_spec(*bound.store, eff_model, bound.n_layers,
			                            bound.d_model, parsed_steer, /*only_at_pos=*/-1,
			                            steer_ops, &cerr);
			if (rc != 0)
				return fail_hook(rc == -ENOENT ? 404 : 400,
				                 cerr.empty() ? "failed to compile X-Scope-Steer"
				                              : cerr);
			if (!steer_label.empty())
				steer_label += "+";
			steer_label += parsed_steer.canonical_label;
			compiled_ops.insert(compiled_ops.end(),
			                    std::make_move_iterator(steer_ops.begin()),
			                    std::make_move_iterator(steer_ops.end()));
		}
		std::stable_sort(
			compiled_ops.begin(), compiled_ops.end(),
			[](const SteerOp &a, const SteerOp &b) { return a.layer < b.layer; });
	}

	if (!hdrs.trace && compiled_ops.empty())
		return RequestHookGuard{};

	auto plan = req.scope_plan ? std::make_shared<ScopePlan>(*req.scope_plan)
	                           : std::make_shared<ScopePlan>();
	if (!compiled_ops.empty()) {
		plan->steer_ops.insert(plan->steer_ops.end(),
		                       std::make_move_iterator(compiled_ops.begin()),
		                       std::make_move_iterator(compiled_ops.end()));
		std::stable_sort(
			plan->steer_ops.begin(), plan->steer_ops.end(),
			[](const SteerOp &a, const SteerOp &b) { return a.layer < b.layer; });
		plan->steer_signature =
			compute_steer_signature(plan->steer_ops, plan->disable_lookup);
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
		plan->lens_layers =
			bound.lens_steps[static_cast<size_t>(bound.active_lens_step)].layers;
		captured_lens_step = bound.active_lens_step;
	}
	req.scope_plan = std::move(plan);

	const std::string rid =
		"cinder-" + std::to_string(next_rid_.fetch_add(1u, std::memory_order_relaxed));
	const std::string client_id = hdrs.client_id;

	auto state = std::make_shared<RequestHookGuard::TraceState>();
	state->cap_tokens = trace_cap_tokens_.load(std::memory_order_relaxed);
	state->trace.trace_id = rid;
	state->trace.rid = rid;
	state->trace.client_id = client_id;
	state->trace.model_id = eff_model;
	state->trace.checkpoint_id = eff_model;
	state->trace.prompt_tokens = req.prompt_ids;
	state->trace.steer_label = steer_label;
	state->trace.edit_of = edit_of;
	state->trace.edit_at = edit_at;
	state->trace.lens_step = captured_lens_step;

	hub_.broadcast_start(client_id, rid, eff_model, edit_of, edit_at);
	ScopeLiveHub *hub_ptr = &hub_;
	on_prefill = [hub_ptr, client_id, rid](uint32_t read) {
		hub_ptr->broadcast_prefill(client_id, rid, read);
	};
	on_token = [hub_ptr, client_id, rid, &tok, state](const ScopeTokenEvent &ev) {
		state->total_tokens.fetch_add(1u, std::memory_order_relaxed);
		hub_ptr->broadcast_token(client_id, rid, ev, tok);

		bool emit_capped = false;
		uint32_t cap_at = 0u;
		{
			std::lock_guard<std::mutex> lk(state->mu);
			const auto now = std::chrono::steady_clock::now();
			if (!state->has_first_tok) {
				state->has_first_tok = true;
				state->first_tok_time = now;
			}
			state->last_tok_time = now;

			if (state->cap_tokens > 0u &&
			    state->trace.reply_tokens.size() >= state->cap_tokens) {
				if (state->trace.capped_at == 0)
					state->trace.capped_at = static_cast<int32_t>(
						state->trace.reply_tokens.size());
				if (!state->capped_sent) {
					state->capped_sent = true;
					emit_capped = true;
					cap_at = static_cast<uint32_t>(state->trace.capped_at);
				}
			} else {
				state->trace.reply_tokens.push_back(ev.token_id);
				if (ev.step.n_moe_layers > 0u && ev.step.expert_k > 0u &&
				    ev.step.expert_ids.size() ==
				            static_cast<size_t>(ev.step.n_moe_layers) *
				                    ev.step.expert_k &&
				    ev.step.expert_shares.size() == ev.step.expert_ids.size()) {
					if (state->trace.n_moe_layers == 0u) {
						state->trace.n_moe_layers = ev.step.n_moe_layers;
						state->trace.expert_k = ev.step.expert_k;
					}
					if (state->trace.n_moe_layers == ev.step.n_moe_layers &&
					    state->trace.expert_k == ev.step.expert_k) {
						state->trace.routing_ids.insert(
							state->trace.routing_ids.end(),
							ev.step.expert_ids.begin(),
							ev.step.expert_ids.end());
						state->trace.routing_shares.insert(
							state->trace.routing_shares.end(),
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

} /* namespace cinder::scope */
