/*
 * Cinder: backend/hip/hip_scope.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/common/scope_capture.h"
#include "core/scope_types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>
#include "core/engine_options.h"

namespace cinder::hip_internal
{

void HipBackend::set_scope_context(const scope::ScopePlan *plan, scope::ScopeStepCapture *capture)
{
	scope_plan_ = plan;
	scope_capture_ = capture;
	scope_batch_plans_.clear();
	scope_batch_captures_.clear();
}
void HipBackend::set_scope_context_batched(const scope::ScopePlan *const *plans,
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
bool HipBackend::plan_wants_lens_for_layer(const scope::ScopePlan &plan, uint32_t layer)
{
	if ((plan.flags & scope::kScopeCaptureLens) == 0u || plan.lens_layers.empty())
		return false;
	auto it = std::lower_bound(plan.lens_layers.begin(), plan.lens_layers.end(), layer);
	return it != plan.lens_layers.end() && *it == layer;
}
bool HipBackend::scope_capture_for_step(uint32_t n_tokens, bool batched) const
{
	if (n_tokens == 0u)
		return false;
	if (!batched) {
		return scope_plan_ != nullptr && scope_capture_ != nullptr &&
		       (scope_plan_->flags & kHipScopeCaptureMask) != 0u;
	}
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
		    (scope_batch_plans_[i]->flags & kHipScopeCaptureMask) != 0u)
			return true;
	}
	return false;
}
bool HipBackend::scope_has_intervention_for_step(uint32_t n_tokens, bool batched) const
{
	if (n_tokens == 0u)
		return false;
	if (!batched)
		return scope_plan_ != nullptr && scope_plan_->has_intervention();
	const size_t n = std::min<size_t>(n_tokens, scope_batch_plans_.size());
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_plans_[i]->has_intervention())
			return true;
	}
	return false;
}
bool HipBackend::scope_active_for_step(uint32_t n_tokens, bool batched) const
{
	return scope_capture_for_step(n_tokens, batched) ||
	       scope_has_intervention_for_step(n_tokens, batched);
}
bool HipBackend::scope_disable_lookup_slot() const
{
	return scope_plan_ != nullptr && scope_plan_->disable_lookup;
}
bool HipBackend::scope_disable_lookup_item(uint32_t item_idx) const
{
	return item_idx < scope_batch_plans_.size() && scope_batch_plans_[item_idx] != nullptr &&
	       scope_batch_plans_[item_idx]->disable_lookup;
}
int HipBackend::scope_apply_steering_positions(uint32_t layer, uint32_t pos_base,
                                               const uint32_t *batch_positions, uint32_t n_tokens,
                                               bool batched)
{
	if (n_tokens == 0u || layer >= cfg_.n_layers || !hidden_buf_)
		return 0;
	const uint32_t d = cfg_.d_model;
	const uint32_t mult = std::max<uint32_t>(1u, cfg_.hc_mult);
	if (d == 0u)
		return 0;

	struct SteerLaunch {
		uint32_t token_row;
		size_t remove_off_floats;
		size_t add_off_floats;
		uint32_t n_remove;
		uint32_t has_add;
	};
	std::vector<SteerLaunch> launches;
	std::vector<float> staged;

	auto pack_op = [&](const scope::SteerOp &op, size_t &remove_off, uint32_t &n_remove,
	                   size_t &add_off, uint32_t &has_add) {
		remove_off = staged.size();
		n_remove = 0u;
		for (const auto &u : op.remove_basis) {
			if (u.size() != d)
				continue;
			staged.insert(staged.end(), u.begin(), u.end());
			n_remove++;
		}
		add_off = staged.size();
		has_add = (op.add_vec.size() == d) ? 1u : 0u;
		if (has_add != 0u)
			staged.insert(staged.end(), op.add_vec.begin(), op.add_vec.end());
		return n_remove > 0u || has_add != 0u;
	};

	if (!batched) {
		if (!scope_plan_ || scope_plan_->steer_ops.empty())
			return 0;
		for (const auto &op : scope_plan_->steer_ops) {
			if (op.layer != layer)
				continue;
			std::vector<uint32_t> matched_tokens;
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const int64_t seq_pos =
					static_cast<int64_t>(pos_base) + static_cast<int64_t>(t);
				if (op.only_at_pos < 0 || op.only_at_pos == seq_pos)
					matched_tokens.push_back(t);
			}
			if (matched_tokens.empty())
				continue;
			size_t remove_off = 0u, add_off = 0u;
			uint32_t n_remove = 0u, has_add = 0u;
			if (!pack_op(op, remove_off, n_remove, add_off, has_add))
				continue;
			for (uint32_t t : matched_tokens)
				launches.push_back(
					SteerLaunch{t, remove_off, add_off, n_remove, has_add});
		}
	} else {
		if (!batch_positions)
			return 0;
		const size_t n = std::min<size_t>(n_tokens, scope_batch_plans_.size());
		for (size_t i = 0u; i < n; i++) {
			const scope::ScopePlan *plan = scope_batch_plans_[i];
			if (!plan || plan->steer_ops.empty())
				continue;
			const int64_t seq_pos = static_cast<int64_t>(batch_positions[i]);
			for (const auto &op : plan->steer_ops) {
				if (op.layer != layer)
					continue;
				if (op.only_at_pos >= 0 && op.only_at_pos != seq_pos)
					continue;
				size_t remove_off = 0u, add_off = 0u;
				uint32_t n_remove = 0u, has_add = 0u;
				if (!pack_op(op, remove_off, n_remove, add_off, has_add))
					continue;
				launches.push_back(SteerLaunch{static_cast<uint32_t>(i), remove_off,
				                               add_off, n_remove, has_add});
			}
		}
	}

	if (launches.empty())
		return 0;

	if (steer_pending_) {
		int rc = sync_impl();
		if (rc != 0)
			return rc;
	}
	host_steer_buf_ = std::move(staged);
	const size_t bytes = host_steer_buf_.size() * sizeof(float);
	int rc = ensure_scope_steer_buf(bytes);
	if (rc != 0)
		return rc;
	rc = memcpy_async(scope_steer_buf_, host_steer_buf_.data(), bytes, kHipMemcpyHostToDevice);
	if (rc != 0) {
		(void)sync_impl();
		return rc;
	}
	steer_pending_ = true;

	for (const auto &item : launches) {
		const uint32_t row_off = (cfg_.has_altup() && mult == 1u)
		                                 ? (item.token_row * cfg_.residual_streams())
		                                 : item.token_row;
		const float *rb_ptr =
			(item.n_remove > 0u)
				? static_cast<const float *>(ptr_add_bytes(
					  scope_steer_buf_, item.remove_off_floats * sizeof(float)))
				: static_cast<const float *>(dummy_buf_);
		const float *av_ptr =
			(item.has_add != 0u)
				? static_cast<const float *>(ptr_add_bytes(
					  scope_steer_buf_, item.add_off_floats * sizeof(float)))
				: static_cast<const float *>(dummy_buf_);
		rc = launch(fn_scope_steer_, mult, 1u, 256u, 0u, hidden_buf_, rb_ptr, av_ptr, d,
		            mult, item.n_remove, item.has_add, row_off);
		if (rc != 0)
			return rc;
	}
	return 0;
}
int HipBackend::scope_apply_steering(uint32_t layer, uint32_t pos_base, const BatchItem *items,
                                     uint32_t n_tokens, bool batched)
{
	if (!batched)
		return scope_apply_steering_positions(layer, pos_base, nullptr, n_tokens, false);
	if (!items || n_tokens == 0u)
		return 0;
	uint32_t stack_pos[kMaxBatchSlots];
	if (n_tokens <= kMaxBatchSlots) {
		for (uint32_t i = 0u; i < n_tokens; i++)
			stack_pos[i] = items[i].pos;
		return scope_apply_steering_positions(layer, 0u, stack_pos, n_tokens, true);
	}
	std::vector<uint32_t> vec_pos(n_tokens);
	for (uint32_t i = 0u; i < n_tokens; i++)
		vec_pos[i] = items[i].pos;
	return scope_apply_steering_positions(layer, 0u, vec_pos.data(), n_tokens, true);
}
bool HipBackend::scope_wants_writes(uint32_t n_tokens, bool batched) const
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
bool HipBackend::scope_wants_routing(uint32_t n_tokens, bool batched) const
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
bool HipBackend::scope_wants_lens_for_layer(uint32_t layer, uint32_t n_tokens, bool batched) const
{
	if (!batched)
		return scope_plan_ && scope_capture_ &&
		       plan_wants_lens_for_layer(*scope_plan_, layer);
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
		    plan_wants_lens_for_layer(*scope_batch_plans_[i], layer))
			return true;
	}
	return false;
}
void HipBackend::scope_prepare_capture(const scope::ScopePlan &plan,
                                       scope::ScopeStepCapture &cap) const
{
	scope::prepare_capture(scope::transformer_capture_geometry(cfg_), plan, cap);
}
void HipBackend::scope_prepare_step(uint32_t n_tokens, bool batched) const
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
int HipBackend::read_back_scope_hidden(uint32_t n_tokens, bool batched,
                                       std::vector<float> &out) const
{
	const size_t res_dim = cfg_.residual_dim();
	const size_t row0 = batched ? 0u : static_cast<size_t>(n_tokens - 1u);
	const size_t n_rows = batched ? static_cast<size_t>(n_tokens) : 1u;
	const size_t elems = n_rows * res_dim;
	out.resize(elems);
	int rc =
		memcpy_async(out.data(), ptr_add_bytes(hidden_buf_, row0 * res_dim * sizeof(float)),
	                     elems * sizeof(float), kHipMemcpyDeviceToHost);
	if (rc != 0) {
		(void)sync_impl();
		return rc;
	}
	return sync_impl();
}
int HipBackend::read_back_mhc_reads(const HipLayerWeights &lw, uint32_t n_tokens, bool batched,
                                    std::vector<float> &out_reads) const
{
	const uint32_t mult = cfg_.hc_mult;
	const uint32_t d = cfg_.d_model;
	const size_t row0 = batched ? 0u : static_cast<size_t>(n_tokens - 1u);
	const size_t n_rows = batched ? static_cast<size_t>(n_tokens) : 1u;
	out_reads.assign(n_rows * mult, 0.0f);
	if (mult == 0u || d == 0u)
		return 0;

	if (lw.glm5_hc_attn.valid) {
		const size_t rows = (2u + static_cast<size_t>(mult)) * mult;
		const size_t flat = static_cast<size_t>(mult) * d;
		std::vector<float> dots(n_rows * rows);
		std::vector<float> sumsq(n_rows);
		std::vector<float> base(mult);
		float scale0 = 0.0f;
		int rc = memcpy_async(dots.data(),
		                      ptr_add_bytes(glm5_hc_dots_buf_, row0 * rows * sizeof(float)),
		                      dots.size() * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc == 0)
			rc = memcpy_async(sumsq.data(),
			                  ptr_add_bytes(glm5_hc_sumsq_buf_, row0 * sizeof(float)),
			                  sumsq.size() * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc == 0)
			rc = memcpy_async(base.data(), lw.glm5_hc_attn.base,
			                  base.size() * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc == 0)
			rc = memcpy_async(&scale0, lw.glm5_hc_attn.scale, sizeof(float),
			                  kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync_impl();
			return rc;
		}
		rc = sync_impl();
		if (rc != 0)
			return rc;

		for (size_t t = 0u; t < n_rows; t++) {
			const float inv_rms = 1.0f / std::sqrt(sumsq[t] / static_cast<float>(flat) +
			                                       cfg_.rms_eps);
			const float *drow = dots.data() + t * rows;
			float sum = 0.0f;
			float *rd = out_reads.data() + t * mult;
			for (uint32_t c = 0u; c < mult; c++) {
				const float z = drow[c] * inv_rms * scale0 + base[c];
				const float pre = (1.0f / (1.0f + std::exp(-z))) + cfg_.glm5.hc_eps;
				const float pv = std::max(0.0f, pre);
				rd[c] = pv;
				sum += pv;
			}
			if (sum > 0.0f) {
				for (uint32_t c = 0u; c < mult; c++)
					rd[c] /= sum;
			} else {
				for (uint32_t c = 0u; c < mult; c++)
					rd[c] = 1.0f / static_cast<float>(mult);
			}
		}
		return 0;
	}

	if (lw.hc_attn.valid) {
		const size_t res_dim = cfg_.residual_dim();
		std::vector<float> gate(n_rows * res_dim);
		int rc = memcpy_async(gate.data(),
		                      ptr_add_bytes(mhc_gate_buf_, row0 * res_dim * sizeof(float)),
		                      gate.size() * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync_impl();
			return rc;
		}
		rc = sync_impl();
		if (rc != 0)
			return rc;

		const float inv_hc = 1.0f / static_cast<float>(mult);
		for (size_t t = 0u; t < n_rows; t++) {
			float *rd = out_reads.data() + t * mult;
			float read_sum = 0.0f;
			for (uint32_t c = 0u; c < mult; c++) {
				const float *gc = gate.data() + (t * mult + c) * d;
				float g_sum = 0.0f;
				for (uint32_t i = 0u; i < d; i++)
					g_sum += 1.0f / (1.0f + std::exp(-gc[i]));
				const float gm = g_sum / static_cast<float>(d);
				rd[c] = gm;
				read_sum += gm;
			}
			if (read_sum > 0.0f) {
				for (uint32_t c = 0u; c < mult; c++)
					rd[c] /= read_sum;
			} else {
				for (uint32_t c = 0u; c < mult; c++)
					rd[c] = inv_hc;
			}
		}
	}
	return 0;
}
void HipBackend::scope_record_reads(uint32_t layer, const float *read_shares, uint32_t n_tokens,
                                    bool batched) const
{
	if (!read_shares || !cfg_.has_mhc() || layer >= cfg_.n_layers || n_tokens == 0u)
		return;
	const uint32_t mult = cfg_.hc_mult;
	auto record_row = [&](const float *src, const scope::ScopePlan &plan,
	                      scope::ScopeStepCapture &cap) {
		if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k != mult)
			return;
		const size_t dst_off = static_cast<size_t>(layer) * mult;
		if (dst_off + mult > cap.reads.size())
			return;
		std::memcpy(cap.reads.data() + dst_off, src,
		            static_cast<size_t>(mult) * sizeof(float));
	};
	if (!batched) {
		if (scope_plan_ && scope_capture_)
			record_row(read_shares, *scope_plan_, *scope_capture_);
		return;
	}
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i])
			record_row(read_shares + i * mult, *scope_batch_plans_[i],
			           *scope_batch_captures_[i]);
	}
}
void HipBackend::scope_record_routing(uint32_t layer, const int32_t *exp_ids,
                                      const float *exp_weights, uint32_t n_tokens, bool batched,
                                      bool has_all_rows) const
{
	const uint32_t moe_idx = cfg_.moe_layer_index(layer);
	if (!exp_ids || !exp_weights || moe_idx == 0xFFFFFFFFu || n_tokens == 0u)
		return;
	const uint32_t top_k = cfg_.n_experts_used;
	auto record_row = [&](const int32_t *ids, const float *wts, const scope::ScopePlan &plan,
	                      scope::ScopeStepCapture &cap) {
		if ((plan.flags & scope::kScopeCaptureRouting) == 0u)
			return;
		scope::record_routing(moe_idx, top_k, ids, wts, cap);
	};
	if (!batched) {
		if (scope_plan_ && scope_capture_) {
			const size_t src_off =
				has_all_rows ? (static_cast<size_t>(n_tokens - 1u) * top_k) : 0u;
			record_row(exp_ids + src_off, exp_weights + src_off, *scope_plan_,
			           *scope_capture_);
		}
		return;
	}
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i]) {
			const size_t src_off = i * top_k;
			record_row(exp_ids + src_off, exp_weights + src_off, *scope_batch_plans_[i],
			           *scope_batch_captures_[i]);
		}
	}
}
void HipBackend::scope_record_writes_and_lens_row(uint32_t layer, const float *before,
                                                  const float *after, const scope::ScopePlan &plan,
                                                  scope::ScopeStepCapture &cap) const
{
	if (layer >= cfg_.n_layers)
		return;
	scope::record_writes_and_lens_row(layer, cfg_.d_model, std::max<uint32_t>(1u, cfg_.hc_mult),
	                                  /*reset_delta_from_zero=*/false, before, after, plan,
	                                  cap);
}
void HipBackend::scope_record_writes_and_lens(uint32_t layer, const std::vector<float> &h_before,
                                              const std::vector<float> &h_after, uint32_t n_tokens,
                                              bool batched) const
{
	if (n_tokens == 0u || layer >= cfg_.n_layers)
		return;
	const size_t res_dim = cfg_.residual_dim();
	if (!batched) {
		if (scope_plan_ && scope_capture_ && h_after.size() >= res_dim) {
			const float *before =
				(h_before.size() >= res_dim) ? h_before.data() : nullptr;
			scope_record_writes_and_lens_row(layer, before, h_after.data(),
			                                 *scope_plan_, *scope_capture_);
		}
		return;
	}
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (!scope_batch_plans_[i] || !scope_batch_captures_[i])
			continue;
		const size_t off = i * res_dim;
		if (off + res_dim > h_after.size())
			continue;
		const float *before =
			(off + res_dim <= h_before.size()) ? (h_before.data() + off) : nullptr;
		scope_record_writes_and_lens_row(layer, before, h_after.data() + off,
		                                 *scope_batch_plans_[i], *scope_batch_captures_[i]);
	}
}

} /* namespace cinder::hip_internal */
