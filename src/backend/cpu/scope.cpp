/*
 * Cinder: backend/cpu/scope.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/common/scope_capture.h"
#include "core/scope_types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cinder::cpu_internal
{

template <typename Fn>
static void for_each_scope_token(const scope::ScopePlan *scope_plan,
                                 scope::ScopeStepCapture *scope_capture,
                                 const std::vector<const scope::ScopePlan *> &scope_batch_plans,
                                 const std::vector<scope::ScopeStepCapture *> &scope_batch_captures,
                                 uint32_t n_tokens, bool batched, Fn &&fn)
{
	if (n_tokens == 0u)
		return;
	if (!batched) {
		if (scope_plan && scope_capture)
			fn(n_tokens - 1u, *scope_plan, *scope_capture);
		return;
	}
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans.size(), scope_batch_captures.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans[i] && scope_batch_captures[i])
			fn(static_cast<uint32_t>(i), *scope_batch_plans[i],
			   *scope_batch_captures[i]);
	}
}

void CpuRefBackend::set_scope_context(const scope::ScopePlan *plan,
                                      scope::ScopeStepCapture *capture)
{
	scope_plan_ = plan;
	scope_capture_ = capture;
	scope_batch_plans_.clear();
	scope_batch_captures_.clear();
}

void CpuRefBackend::set_scope_context_batched(const scope::ScopePlan *const *plans,
                                              scope::ScopeStepCapture *const *captures,
                                              uint32_t n_items)
{
	scope_plan_ = nullptr;
	scope_capture_ = nullptr;
	scope_batch_plans_.clear();
	scope_batch_captures_.clear();
	if (plans && n_items > 0u) {
		scope_batch_plans_.assign(plans, plans + n_items);
		if (captures)
			scope_batch_captures_.assign(captures, captures + n_items);
		else
			scope_batch_captures_.assign(n_items, nullptr);
	}
}

bool CpuRefBackend::scope_active_for_step(uint32_t n_tokens, bool batched) const
{
	if (!batched)
		return scope_plan_ != nullptr && scope_capture_ != nullptr &&
		       (scope_plan_->flags & kCpuScopeCaptureMask) != 0u && n_tokens > 0u;
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
		    (scope_batch_plans_[i]->flags & kCpuScopeCaptureMask) != 0u)
			return true;
	}
	return false;
}

bool CpuRefBackend::scope_wants_writes(uint32_t n_tokens, bool batched) const
{
	if (!batched)
		return scope_plan_ && scope_capture_ &&
		       (scope_plan_->flags & scope::kScopeCaptureWrites) != 0u;
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
		    (scope_batch_plans_[i]->flags & scope::kScopeCaptureWrites) != 0u)
			return true;
	}
	return false;
}

bool CpuRefBackend::scope_wants_routing(uint32_t n_tokens, bool batched) const
{
	if (!cfg_.is_moe() || cfg_.n_experts_used == 0u)
		return false;
	if (!batched)
		return scope_plan_ && scope_capture_ &&
		       (scope_plan_->flags & scope::kScopeCaptureRouting) != 0u;
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
		    (scope_batch_plans_[i]->flags & scope::kScopeCaptureRouting) != 0u)
			return true;
	}
	return false;
}

bool CpuRefBackend::scope_disable_lookup_slot() const
{
	return scope_plan_ != nullptr && scope_plan_->disable_lookup;
}

bool CpuRefBackend::scope_disable_lookup_item(uint32_t item_idx) const
{
	return item_idx < scope_batch_plans_.size() && scope_batch_plans_[item_idx] != nullptr &&
	       scope_batch_plans_[item_idx]->disable_lookup;
}

void CpuRefBackend::scope_apply_steering(uint32_t layer, uint32_t pos_base, const BatchItem *items,
                                         uint32_t n_tokens, bool batched)
{
	if (n_tokens == 0u || layer >= cfg_.n_layers)
		return;
	const uint32_t d = cfg_.d_model;
	const uint32_t mult = std::max<uint32_t>(1u, cfg_.hc_mult);
	const uint32_t res_dim = cfg_.residual_dim();
	if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
		return;
	if (!batched) {
		if (!scope_plan_ || scope_plan_->steer_ops.empty())
			return;
		for (uint32_t t = 0u; t < n_tokens; t++) {
			scope::apply_steer_ops_cpu(
				scope_plan_->steer_ops, layer,
				static_cast<int64_t>(pos_base) + static_cast<int64_t>(t), d, mult,
				hidden_.data() + static_cast<size_t>(t) * res_dim);
		}
		return;
	}
	if (!items)
		return;
	const size_t n = std::min<size_t>(n_tokens, scope_batch_plans_.size());
	for (size_t i = 0u; i < n; i++) {
		const scope::ScopePlan *plan = scope_batch_plans_[i];
		if (!plan || plan->steer_ops.empty())
			continue;
		scope::apply_steer_ops_cpu(plan->steer_ops, layer,
		                           static_cast<int64_t>(items[i].pos), d, mult,
		                           hidden_.data() + i * res_dim);
	}
}

void CpuRefBackend::scope_prepare_capture(const scope::ScopePlan &plan,
                                          scope::ScopeStepCapture &cap) const
{
	scope::prepare_capture(scope::transformer_capture_geometry(cfg_), plan, cap);
}

void CpuRefBackend::scope_prepare_step(uint32_t n_tokens, bool batched) const
{
	if (!batched) {
		if (scope_plan_ && scope_capture_)
			scope_prepare_capture(*scope_plan_, *scope_capture_);
		return;
	}
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i])
			scope_prepare_capture(*scope_batch_plans_[i], *scope_batch_captures_[i]);
	}
}

void CpuRefBackend::scope_record_reads(uint32_t layer, const float *read_shares, uint32_t n_tokens,
                                       bool batched) const
{
	if (!read_shares || !cfg_.has_mhc() || layer >= cfg_.n_layers)
		return;
	const uint32_t mult = cfg_.hc_mult;
	for_each_scope_token(
		scope_plan_, scope_capture_, scope_batch_plans_, scope_batch_captures_, n_tokens,
		batched,
		[&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k != mult)
				return;
			const size_t dst_off = static_cast<size_t>(layer) * mult;
			if (dst_off + mult > cap.reads.size())
				return;
			std::memcpy(cap.reads.data() + dst_off,
		                    read_shares + static_cast<size_t>(t) * mult,
		                    static_cast<size_t>(mult) * sizeof(float));
		});
}

void CpuRefBackend::scope_record_routing(uint32_t layer, const std::vector<int32_t> &exp_ids,
                                         const std::vector<float> &exp_weights, uint32_t n_tokens,
                                         bool batched) const
{
	const uint32_t moe_idx = cfg_.moe_layer_index(layer);
	if (moe_idx == 0xFFFFFFFFu)
		return;

	const uint32_t top_k = cfg_.n_experts_used;
	for_each_scope_token(
		scope_plan_, scope_capture_, scope_batch_plans_, scope_batch_captures_, n_tokens,
		batched,
		[&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			if ((plan.flags & scope::kScopeCaptureRouting) == 0u)
				return;
			const size_t src_off = static_cast<size_t>(t) * top_k;
			if (src_off + top_k > exp_ids.size() ||
		            src_off + top_k > exp_weights.size())
				return;
			scope::record_routing(moe_idx, top_k, exp_ids.data() + src_off,
		                              exp_weights.data() + src_off, cap);
		});
}

void CpuRefBackend::scope_record_writes_and_lens(uint32_t layer, const std::vector<float> &h_before,
                                                 uint32_t n_tokens, bool batched) const
{
	if (layer >= cfg_.n_layers)
		return;
	const uint32_t d = cfg_.d_model;
	const uint32_t mult = std::max<uint32_t>(1u, cfg_.hc_mult);
	const uint32_t res_dim = cfg_.residual_dim();
	for_each_scope_token(
		scope_plan_, scope_capture_, scope_batch_plans_, scope_batch_captures_, n_tokens,
		batched,
		[&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			const float *after = hidden_.data() + static_cast<size_t>(t) * res_dim;
			const float *before =
				(h_before.size() >= static_cast<size_t>(t + 1u) * res_dim)
					? (h_before.data() + static_cast<size_t>(t) * res_dim)
					: nullptr;
			scope::record_writes_and_lens_row(layer, d, mult,
		                                          /*reset_delta_from_zero=*/false, before,
		                                          after, plan, cap);
		});
}

} /* namespace cinder::cpu_internal */
