/*
 * Cinder: modalities/inkling2/hip/inkling2_hip_scope.cpp
 */

#include "modalities/inkling2/hip/internal/inkling2_hip_impl.h"
#include "backend/common/scope_capture.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cinder
{
namespace inkling2_hip_detail
{

void Inkling2HipBackend::set_scope_context(const scope::ScopePlan *plan,
                                           scope::ScopeStepCapture *capture)
{
	scope_plan_ = plan;
	scope_capture_ = capture;
	scope_batch_plans_.clear();
	scope_batch_captures_.clear();
}

void Inkling2HipBackend::set_scope_context_batched(const scope::ScopePlan *const *plans,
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

bool Inkling2HipBackend::scope_capture_active(const scope::ScopePlan *plan,
                                              const scope::ScopeStepCapture *cap)
{
	return plan != nullptr && cap != nullptr && (plan->flags & kInk2ScopeCaptureMask) != 0u;
}

bool Inkling2HipBackend::scope_plan_active(const scope::ScopePlan *plan,
                                           const scope::ScopeStepCapture *cap)
{
	return scope_capture_active(plan, cap) || (plan != nullptr && plan->has_intervention());
}

int Inkling2HipBackend::scope_apply_steering_launches(
	const std::vector<std::pair<uint32_t, const scope::SteerOp *>> &items, uint32_t visit)
{
	const uint32_t d = cfg_.d_model;
	if (d == 0u || items.empty() || !s_.x)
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
	launches.reserve(items.size());

	for (const auto &entry : items) {
		const uint32_t token_row = entry.first;
		const scope::SteerOp *op = entry.second;
		if (!op || op->layer != visit)
			continue;
		const size_t remove_off = staged.size();
		uint32_t n_remove = 0u;
		for (const auto &u : op->remove_basis) {
			if (u.size() != d)
				continue;
			staged.insert(staged.end(), u.begin(), u.end());
			n_remove++;
		}
		const size_t add_off = staged.size();
		const uint32_t has_add = (op->add_vec.size() == d) ? 1u : 0u;
		if (has_add != 0u)
			staged.insert(staged.end(), op->add_vec.begin(), op->add_vec.end());
		if (n_remove == 0u && has_add == 0u)
			continue;
		launches.push_back(SteerLaunch{token_row, remove_off, add_off, n_remove, has_add});
	}
	if (launches.empty())
		return 0;

	if (steer_pending_) {
		int rc = sync();
		if (rc != 0)
			return rc;
	}
	host_steer_buf_ = std::move(staged);
	const size_t bytes = host_steer_buf_.size() * sizeof(float);
	int rc = ensure_steer_buf(bytes);
	if (rc != 0)
		return rc;
	rc = memcpy_async(steer_buf_, host_steer_buf_.data(), bytes, kHipMemcpyHostToDevice);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	steer_pending_ = true;

	for (const auto &item : launches) {
		const float *rb_ptr =
			(item.n_remove > 0u)
				? (static_cast<const float *>(steer_buf_) + item.remove_off_floats)
				: static_cast<const float *>(dummy_buf_);
		const float *av_ptr =
			(item.has_add != 0u)
				? (static_cast<const float *>(steer_buf_) + item.add_off_floats)
				: static_cast<const float *>(dummy_buf_);
		rc = launch(fn_scope_steer_, 1u, 1u, 256u, s_.x, rb_ptr, av_ptr, d, 1u,
		            item.n_remove, item.has_add, item.token_row);
		if (rc != 0)
			return rc;
	}
	return 0;
}

int Inkling2HipBackend::scope_apply_steering_slot(uint32_t visit, uint32_t pos_base,
                                                  uint32_t row_base, uint32_t n_tokens,
                                                  const scope::ScopePlan &plan)
{
	if (n_tokens == 0u || plan.steer_ops.empty())
		return 0;
	std::vector<std::pair<uint32_t, const scope::SteerOp *>> items;
	for (const auto &op : plan.steer_ops) {
		if (op.layer != visit)
			continue;
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const int64_t seq_pos =
				static_cast<int64_t>(pos_base) + static_cast<int64_t>(t);
			if (op.only_at_pos < 0 || op.only_at_pos == seq_pos)
				items.emplace_back(row_base + t, &op);
		}
	}
	return scope_apply_steering_launches(items, visit);
}

int Inkling2HipBackend::scope_apply_steering_batched(uint32_t visit, const BatchItem *batch_items,
                                                     uint32_t n_tokens)
{
	if (!batch_items || n_tokens == 0u)
		return 0;
	const size_t n = std::min<size_t>(n_tokens, scope_batch_plans_.size());
	std::vector<std::pair<uint32_t, const scope::SteerOp *>> items;
	for (size_t i = 0u; i < n; i++) {
		const scope::ScopePlan *plan = scope_batch_plans_[i];
		if (!plan || plan->steer_ops.empty())
			continue;
		const int64_t seq_pos = static_cast<int64_t>(batch_items[i].pos);
		for (const auto &op : plan->steer_ops) {
			if (op.layer != visit)
				continue;
			if (op.only_at_pos >= 0 && op.only_at_pos != seq_pos)
				continue;
			items.emplace_back(static_cast<uint32_t>(i), &op);
		}
	}
	return scope_apply_steering_launches(items, visit);
}

bool Inkling2HipBackend::scope_wants_lens_for_visit(uint32_t visit, const scope::ScopePlan &plan)
{
	if ((plan.flags & scope::kScopeCaptureLens) == 0u || plan.lens_layers.empty())
		return false;
	auto it = std::lower_bound(plan.lens_layers.begin(), plan.lens_layers.end(), visit);
	return it != plan.lens_layers.end() && *it == visit;
}

uint32_t Inkling2HipBackend::scope_read_k() const
{
	const uint32_t blk = std::max<uint32_t>(1u, cfg_.inkling2.attn_res_block);
	return 1u + (cfg_.n_layers + blk - 1u) / blk;
}

void Inkling2HipBackend::scope_prepare_capture(const scope::ScopePlan &plan,
                                               scope::ScopeStepCapture &cap) const
{
	scope::prepare_capture(
		scope::inkling2_capture_geometry(cfg_, static_cast<uint32_t>(schedule_.size()),
	                                         scope_read_k()),
		plan, cap);
}

int Inkling2HipBackend::scope_compute_attn_res_reads(uint32_t nb, uint32_t t_last,
                                                     const float *queries_dev, uint32_t nq,
                                                     const float *cur_host_opt,
                                                     std::vector<float> &weights_out)
{
	const uint32_t d = cfg_.d_model;
	weights_out.assign(static_cast<size_t>(nb) + 1u, 0.0f);
	if (nq == 0u || !queries_dev || d == 0u)
		return 0;
	if (nb == 0u) {
		weights_out[0] = 1.0f;
		return 0;
	}
	std::vector<float> cur_buf;
	const float *cur = cur_host_opt;
	if (!cur) {
		cur_buf.resize(d);
		int rc = memcpy_async(cur_buf.data(), s_.x + static_cast<size_t>(t_last) * d,
		                      static_cast<size_t>(d) * sizeof(float),
		                      kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		cur = cur_buf.data();
	}
	std::vector<float> blk_buf(static_cast<size_t>(nb) * d);
	for (uint32_t b = 0u; b < nb; b++) {
		const float *src = s_.blocks + static_cast<size_t>(b) * blk_stride() +
		                   static_cast<size_t>(t_last) * d;
		int rc = memcpy_async(blk_buf.data() + static_cast<size_t>(b) * d, src,
		                      static_cast<size_t>(d) * sizeof(float),
		                      kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
	}
	std::vector<float> q_buf(static_cast<size_t>(nq) * d);
	int rc = memcpy_async(q_buf.data(), queries_dev,
	                      static_cast<size_t>(nq) * d * sizeof(float), kHipMemcpyDeviceToHost);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	rc = sync();
	if (rc != 0)
		return rc;

	double ss = 0.0;
	for (uint32_t i = 0u; i < d; i++) {
		const double v = static_cast<double>(cur[i]);
		ss += v * v;
	}
	const float inv =
		1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(d)) + kMixNormEps);
	std::vector<float> norm_cur(d);
	for (uint32_t i = 0u; i < d; i++)
		norm_cur[i] = cur[i] * inv;

	const float scale = 1.0f / std::sqrt(static_cast<float>(d));
	const uint32_t ns = nb + 1u;
	std::vector<float> sc(ns);
	for (uint32_t qi = 0u; qi < nq; qi++) {
		const float *q = q_buf.data() + static_cast<size_t>(qi) * d;
		float m = -std::numeric_limits<float>::infinity();
		for (uint32_t j = 0u; j < ns; j++) {
			const float *sj = (j < nb) ? (blk_buf.data() + static_cast<size_t>(j) * d)
			                           : norm_cur.data();
			float dot = 0.0f;
			for (uint32_t i = 0u; i < d; i++)
				dot += q[i] * sj[i];
			sc[j] = dot * scale;
			m = std::max(m, sc[j]);
		}
		float den = 0.0f;
		for (uint32_t j = 0u; j < ns; j++) {
			sc[j] = std::exp(sc[j] - m);
			den += sc[j];
		}
		for (uint32_t j = 0u; j < ns; j++)
			weights_out[j] += (sc[j] / den) / static_cast<float>(nq);
	}
	return 0;
}

void Inkling2HipBackend::scope_record_reads(uint32_t visit, const std::vector<float> &weights,
                                            const scope::ScopePlan &plan,
                                            scope::ScopeStepCapture &cap) const
{
	if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k == 0u ||
	    visit >= schedule_.size())
		return;
	const size_t dst_off = static_cast<size_t>(visit) * cap.read_k;
	if (dst_off + cap.read_k > cap.reads.size())
		return;
	std::fill_n(cap.reads.data() + dst_off, cap.read_k, 0.0f);
	const size_t n_copy = std::min<size_t>(weights.size(), cap.read_k);
	for (size_t j = 0u; j < n_copy; j++)
		cap.reads[dst_off + j] = weights[j];
}

void Inkling2HipBackend::scope_record_routing(uint32_t visit, const std::vector<int32_t> &exp_ids,
                                              const std::vector<float> &exp_weights,
                                              uint32_t tok_idx, const scope::ScopePlan &plan,
                                              scope::ScopeStepCapture &cap) const
{
	if ((plan.flags & scope::kScopeCaptureRouting) == 0u || !cfg_.is_moe() ||
	    cfg_.n_experts_used == 0u)
		return;
	const uint32_t top_k = cfg_.n_experts_used;
	const size_t src_off = static_cast<size_t>(tok_idx) * top_k;
	if (src_off + top_k > exp_ids.size() || src_off + top_k > exp_weights.size())
		return;
	scope::record_routing(visit, top_k, exp_ids.data() + src_off, exp_weights.data() + src_off,
	                      cap);
}

void Inkling2HipBackend::scope_record_writes_and_lens(uint32_t visit, const float *h_before,
                                                      const float *h_after,
                                                      const scope::ScopePlan &plan,
                                                      scope::ScopeStepCapture &cap) const
{
	if (visit >= schedule_.size())
		return;
	const uint32_t blk = std::max<uint32_t>(1u, cfg_.inkling2.attn_res_block);
	const bool new_block = (schedule_[visit].layer % blk == 0u);
	scope::record_writes_and_lens_row(visit, cfg_.d_model, /*hc_mult=*/1u, new_block, h_before,
	                                  h_after, plan, cap);
}

} /* namespace inkling2_hip_detail */

} /* namespace cinder */
