/*
 * Cinder: modalities/inkling2/metal/inkling2_metal_scope.mm
 */

#include "modalities/inkling2/metal/internal/inkling2_metal_impl.h"
#include "backend/common/scope_capture.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace cinder
{
namespace inkling2_metal_detail
{

void Inkling2MetalBackend::set_scope_context(const scope::ScopePlan *plan,
                                             scope::ScopeStepCapture *capture)
{
	scope_plan_ = plan;
	scope_capture_ = capture;
	scope_batch_plans_.clear();
	scope_batch_captures_.clear();
}

void Inkling2MetalBackend::set_scope_context_batched(const scope::ScopePlan *const *plans,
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

bool Inkling2MetalBackend::scope_active_for_step(uint32_t n_tokens, bool batched) const
{
	if (!batched)
		return scope_plan_ != nullptr && scope_capture_ != nullptr &&
		       (scope_plan_->flags & kInk2ScopeCaptureMask) != 0u && n_tokens > 0u;
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
		    (scope_batch_plans_[i]->flags & kInk2ScopeCaptureMask) != 0u)
			return true;
	}
	return false;
}

bool Inkling2MetalBackend::scope_wants_flag(uint32_t n_tokens, bool batched, uint32_t flag) const
{
	if (!batched)
		return scope_plan_ && scope_capture_ && (scope_plan_->flags & flag) != 0u;
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
		    (scope_batch_plans_[i]->flags & flag) != 0u)
			return true;
	}
	return false;
}

bool Inkling2MetalBackend::scope_wants_writes(uint32_t n_tokens, bool batched) const
{
	return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureWrites);
}

bool Inkling2MetalBackend::scope_wants_lens(uint32_t n_tokens, bool batched) const
{
	return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureLens);
}

bool Inkling2MetalBackend::scope_wants_routing(uint32_t n_tokens, bool batched) const
{
	if (!cfg_.is_moe() || cfg_.n_experts_used == 0u)
		return false;
	return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureRouting);
}

int Inkling2MetalBackend::ensure_steer_staging_buf(size_t needed_bytes)
{
	int rc = sync();
	if (rc != 0)
		return rc;
	if (needed_bytes <= steer_staging_cap_ && steer_staging_buf_ != nil)
		return 0;
	const size_t new_cap =
		std::max<size_t>(needed_bytes, std::max<size_t>(4096u, steer_staging_cap_ * 2u));
	@autoreleasepool {
		release_buf(steer_staging_buf_);
		steer_staging_cap_ = 0u;
		steer_staging_buf_ = alloc_buf(new_cap);
		if (steer_staging_buf_ == nil)
			return -ENOMEM;
		steer_staging_cap_ = new_cap;
	}
	return 0;
}

template <typename EmitFn>
int Inkling2MetalBackend::pack_steer_ops(uint32_t v_start, uint32_t v_end, EmitFn &&emit_plans,
                                         PackedSteerMap &out_map)
{
	out_map.clear();
	const uint32_t d = cfg_.d_model;
	if (v_start >= v_end || d == 0u)
		return 0;
	size_t total_bytes = 0u;
	std::vector<std::pair<const scope::SteerOp *, PackedSteerOp>> ordered;

	auto consider_plan = [&](const scope::ScopePlan *plan, int64_t pos_lo, int64_t pos_hi) {
		if (!plan || plan->steer_ops.empty())
			return;
		for (const auto &op : plan->steer_ops) {
			if (op.layer < v_start || op.layer >= v_end)
				continue;
			if (op.only_at_pos >= 0 &&
			    (op.only_at_pos < pos_lo || op.only_at_pos > pos_hi))
				continue;
			if (out_map.find(&op) != out_map.end())
				continue;
			uint32_t n_rem = 0u;
			for (const auto &u : op.remove_basis) {
				if (u.size() == d)
					n_rem++;
			}
			const uint32_t has_add = (op.add_vec.size() == d) ? 1u : 0u;
			if (n_rem == 0u && has_add == 0u)
				continue;
			const size_t vec_floats = (static_cast<size_t>(n_rem) + has_add) * d;
			const size_t op_bytes = (vec_floats * sizeof(float) + 15u) & ~size_t(15u);
			PackedSteerOp p{total_bytes, n_rem, has_add};
			total_bytes += op_bytes;
			out_map.emplace(&op, p);
			ordered.emplace_back(&op, p);
		}
	};

	emit_plans(consider_plan);
	if (ordered.empty())
		return 0;
	int rc = ensure_steer_staging_buf(total_bytes);
	if (rc != 0) {
		out_map.clear();
		return rc;
	}
	auto *dst_base = static_cast<uint8_t *>([steer_staging_buf_ contents]);
	for (const auto &kv : ordered) {
		const scope::SteerOp &op = *kv.first;
		const PackedSteerOp &p = kv.second;
		float *dst = reinterpret_cast<float *>(dst_base + p.byte_offset);
		for (const auto &u : op.remove_basis) {
			if (u.size() != d)
				continue;
			std::memcpy(dst, u.data(), static_cast<size_t>(d) * sizeof(float));
			dst += d;
		}
		if (p.has_add != 0u)
			std::memcpy(dst, op.add_vec.data(), static_cast<size_t>(d) * sizeof(float));
	}
	return 0;
}

int Inkling2MetalBackend::prepare_steer_staging(uint32_t v_start, uint32_t v_end,
                                                const Pass *passes, uint32_t count, bool is_batched,
                                                PackedSteerMap &out_map)
{
	return pack_steer_ops(
		v_start, v_end,
		[&](auto &consider_plan) {
			if (!is_batched) {
				for (uint32_t i = 0u; i < count; i++) {
					const int64_t lo = static_cast<int64_t>(passes[i].pos);
					const int64_t hi =
						lo + static_cast<int64_t>(passes[i].n) - 1;
					consider_plan(scope_plan_, lo, hi);
				}
				return;
			}
			const size_t lim = std::min<size_t>(count, scope_batch_plans_.size());
			for (size_t i = 0u; i < lim; i++) {
				const int64_t lo = static_cast<int64_t>(passes[i].pos);
				const int64_t hi = lo + static_cast<int64_t>(passes[i].n) - 1;
				consider_plan(scope_batch_plans_[i], lo, hi);
			}
		},
		out_map);
}

int Inkling2MetalBackend::prepare_steer_staging_split(uint32_t visit, uint32_t n_tokens,
                                                      PackedSteerMap &out_map)
{
	if (n_tokens == 0u) {
		out_map.clear();
		return 0;
	}
	return pack_steer_ops(
		visit, visit + 1u,
		[&](auto &consider_plan) {
			if (!split_batched_) {
				const int64_t lo = static_cast<int64_t>(split_pos_);
				const int64_t hi = lo + static_cast<int64_t>(n_tokens) - 1;
				consider_plan(scope_plan_, lo, hi);
				return;
			}
			const size_t lim =
				std::min<size_t>(n_tokens, std::min(scope_batch_plans_.size(),
		                                                    split_batch_items_.size()));
			for (size_t i = 0u; i < lim; i++) {
				const int64_t p = static_cast<int64_t>(split_batch_items_[i].pos);
				consider_plan(scope_batch_plans_[i], p, p);
			}
		},
		out_map);
}

void Inkling2MetalBackend::encode_scope_steering_row(id<MTLComputeCommandEncoder> enc,
                                                     id<MTLBuffer> target_buf, uint32_t visit,
                                                     uint32_t row_off, int64_t seq_pos,
                                                     const scope::ScopePlan *plan,
                                                     const PackedSteerMap &packed_ops) const
{
	if (!plan || plan->steer_ops.empty() || packed_ops.empty())
		return;
	const uint32_t d = cfg_.d_model;
	const NSUInteger tg = std::min<NSUInteger>(
		256u, std::max<NSUInteger>(1u, [pso_scope_steer_ maxTotalThreadsPerThreadgroup]));
	for (const auto &op : plan->steer_ops) {
		if (op.layer != visit)
			continue;
		if (op.only_at_pos >= 0 && op.only_at_pos != seq_pos)
			continue;
		auto it = packed_ops.find(&op);
		if (it == packed_ops.end())
			continue;
		const PackedSteerOp &p = it->second;
		ScopeSteerParams sp{};
		sp.d_model = d;
		sp.hc_mult = 1u;
		sp.n_remove = p.n_remove;
		sp.has_add = p.has_add;
		sp.row_offset = row_off;
		[enc setComputePipelineState:pso_scope_steer_];
		[enc setBuffer:target_buf offset:0 atIndex:0];
		[enc setBuffer:steer_staging_buf_
			 offset:static_cast<NSUInteger>(p.byte_offset)
			atIndex:1];
		[enc setBytes:&sp length:sizeof(sp) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}
}

void Inkling2MetalBackend::encode_scope_steering(id<MTLComputeCommandEncoder> enc,
                                                 id<MTLBuffer> target_buf, uint32_t visit,
                                                 const Pass &ps, uint32_t batch_idx,
                                                 bool is_batched,
                                                 const PackedSteerMap &packed_ops) const
{
	const scope::ScopePlan *plan = nullptr;
	if (!is_batched)
		plan = scope_plan_;
	else if (batch_idx < scope_batch_plans_.size())
		plan = scope_batch_plans_[batch_idx];
	for (uint32_t t = 0u; t < ps.n; t++) {
		encode_scope_steering_row(enc, target_buf, visit, t,
		                          static_cast<int64_t>(ps.pos) + static_cast<int64_t>(t),
		                          plan, packed_ops);
	}
}

void Inkling2MetalBackend::encode_scope_steering_split(id<MTLComputeCommandEncoder> enc,
                                                       uint32_t visit, uint32_t n_tokens,
                                                       const PackedSteerMap &packed_ops) const
{
	if (packed_ops.empty() || n_tokens == 0u)
		return;
	if (!split_batched_) {
		for (uint32_t t = 0u; t < n_tokens; t++) {
			encode_scope_steering_row(enc, scratch_.hidden, visit, t,
			                          static_cast<int64_t>(split_pos_) +
			                                  static_cast<int64_t>(t),
			                          scope_plan_, packed_ops);
		}
		return;
	}
	const size_t lim = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), split_batch_items_.size()));
	for (size_t i = 0u; i < lim; i++) {
		encode_scope_steering_row(enc, scratch_.hidden, visit, static_cast<uint32_t>(i),
		                          static_cast<int64_t>(split_batch_items_[i].pos),
		                          scope_batch_plans_[i], packed_ops);
	}
}

uint32_t Inkling2MetalBackend::scope_read_k() const
{
	const uint32_t blk = std::max<uint32_t>(1u, cfg_.inkling2.attn_res_block);
	return 1u + (cfg_.n_layers + blk - 1u) / blk;
}

void Inkling2MetalBackend::scope_prepare_capture(const scope::ScopePlan &plan,
                                                 scope::ScopeStepCapture &cap) const
{
	scope::prepare_capture(
		scope::inkling2_capture_geometry(cfg_, static_cast<uint32_t>(schedule_.size()),
	                                         scope_read_k()),
		plan, cap);
}

void Inkling2MetalBackend::scope_prepare_step(uint32_t n_tokens, bool batched) const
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

void Inkling2MetalBackend::compute_ink2_mix_weights_cpu(const float *blocks, size_t block_stride,
                                                        uint32_t nb, const float *cur,
                                                        const float *queries, uint32_t nq,
                                                        uint32_t d, std::vector<float> &weights_out)
{
	const size_t n_states = static_cast<size_t>(nb) + 1u;
	weights_out.assign(n_states, 0.0f);
	if (nq == 0u || d == 0u)
		return;

	std::vector<float> nc(d);
	float ss = 0.0f;
	for (uint32_t i = 0u; i < d; i++)
		ss += cur[i] * cur[i];
	const float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + kMixNormEps);
	for (uint32_t i = 0u; i < d; i++)
		nc[i] = cur[i] * inv;

	const float scale = 1.0f / std::sqrt(static_cast<float>(d));
	std::vector<float> sc(n_states);
	for (uint32_t qi = 0u; qi < nq; qi++) {
		const float *q = queries + static_cast<size_t>(qi) * d;
		float m = -INFINITY;
		for (size_t j = 0u; j < n_states; j++) {
			const float *sj = (j < nb) ? (blocks + j * block_stride) : nc.data();
			float dot = 0.0f;
			for (uint32_t i = 0u; i < d; i++)
				dot += q[i] * sj[i];
			sc[j] = dot * scale;
			m = std::max(m, sc[j]);
		}
		float den = 0.0f;
		for (size_t j = 0u; j < n_states; j++) {
			sc[j] = std::exp(sc[j] - m);
			den += sc[j];
		}
		for (size_t j = 0u; j < n_states; j++)
			weights_out[j] += (sc[j] / den) / static_cast<float>(nq);
	}
}

void Inkling2MetalBackend::scope_record_reads(uint32_t visit, const std::vector<float> &weights,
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

void Inkling2MetalBackend::scope_record_routing(uint32_t visit, const int32_t *exp_ids,
                                                const float *exp_weights, uint32_t tok_idx,
                                                const scope::ScopePlan &plan,
                                                scope::ScopeStepCapture &cap) const
{
	if ((plan.flags & scope::kScopeCaptureRouting) == 0u || !cfg_.is_moe() ||
	    cfg_.n_experts_used == 0u || !exp_ids || !exp_weights)
		return;
	const uint32_t top_k = cfg_.n_experts_used;
	const size_t src_off = static_cast<size_t>(tok_idx) * top_k;
	scope::record_routing(visit, top_k, exp_ids + src_off, exp_weights + src_off, cap);
}

void Inkling2MetalBackend::scope_record_writes_and_lens(uint32_t visit, const float *h_before,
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

} /* namespace inkling2_metal_detail */

} /* namespace cinder */
