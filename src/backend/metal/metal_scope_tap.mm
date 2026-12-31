/*
 * Cinder: backend/metal/metal_scope_tap.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/scope_capture.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/metal_residency.h"
#include "backend/metal/metal_runtime.h"
#include "core/glm5_model.h"
#include "core/scope_types.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include "backend/common/sidecar_host.h"
#include "backend/metal/sidecar_metal.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

int MetalBackend::set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids)
{
	tap_stage_rows_ = 0u;
	if (sidecar_host_ && sidecar_host_->has_loaded(SidecarDrafterKind::DFlash2) &&
	    sidecar_host_->has_loaded(SidecarDrafterKind::Eagle3))
		return -EBUSY;
	if (layer_ids.empty()) {
		tap_layers_.clear();
		return 0;
	}
	if (experts_only_ || layers_.empty())
		return -ENOTSUP;
	for (size_t i = 0u; i < layer_ids.size(); i++) {
		if (layer_ids[i] < layer_start_ || layer_ids[i] >= layer_end_)
			return -EINVAL;
		for (size_t j = 0u; j < i; j++) {
			if (layer_ids[j] == layer_ids[i])
				return -EINVAL;
		}
	}
	if (int src = tap_layers_supported(layer_ids); src != 0)
		return src;
	if (sidecar_host_ &&
	    (sidecar_host_->has_loaded(SidecarDrafterKind::DFlash2) ||
	     sidecar_host_->has_loaded(SidecarDrafterKind::Eagle3)) &&
	    layer_ids != sidecar_host_->loaded_tap_layers())
		return -EINVAL;
	tap_layers_ = layer_ids;
	return 0;
}

void MetalBackend::set_scope_context(const scope::ScopePlan *plan, scope::ScopeStepCapture *capture)
{
	scope_plan_ = plan;
	scope_capture_ = capture;
	scope_batch_plans_.clear();
	scope_batch_captures_.clear();
}

void MetalBackend::set_scope_context_batched(const scope::ScopePlan *const *plans,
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

bool MetalBackend::scope_active_for_step(uint32_t n_tokens, bool batched) const
{
	if (!batched)
		return scope_plan_ != nullptr && scope_capture_ != nullptr &&
		       (scope_plan_->flags & kMetalScopeCaptureMask) != 0u && n_tokens > 0u;
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
		    (scope_batch_plans_[i]->flags & kMetalScopeCaptureMask) != 0u)
			return true;
	}
	return false;
}

bool MetalBackend::scope_wants_flag(uint32_t n_tokens, bool batched, uint32_t flag) const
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

bool MetalBackend::scope_wants_writes(uint32_t n_tokens, bool batched) const
{
	return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureWrites);
}

bool MetalBackend::scope_wants_lens(uint32_t n_tokens, bool batched) const
{
	return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureLens);
}

bool MetalBackend::scope_wants_routing(uint32_t n_tokens, bool batched) const
{
	if (!cfg_.is_moe() || cfg_.n_experts_used == 0u)
		return false;
	return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureRouting);
}

bool MetalBackend::scope_disable_lookup_slot() const
{
	return scope_plan_ != nullptr && scope_plan_->disable_lookup;
}

bool MetalBackend::scope_disable_lookup_item(uint32_t item_idx) const
{
	return item_idx < scope_batch_plans_.size() && scope_batch_plans_[item_idx] != nullptr &&
	       scope_batch_plans_[item_idx]->disable_lookup;
}

bool MetalBackend::scope_ple_all_disabled(const SlotBatchSpec &spec) const
{
	if (!spec.is_batched())
		return scope_disable_lookup_slot();
	for (uint32_t i = 0u; i < spec.n_tokens; i++) {
		if (!scope_disable_lookup_item(i))
			return false;
	}
	return true;
}

int MetalBackend::ensure_steer_staging_buf(size_t needed_bytes)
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
		steer_staging_buf_ = alloc_shared_buf(new_cap);
		if (steer_staging_buf_ == nil)
			return -ENOMEM;
		steer_staging_cap_ = new_cap;
	}
	return 0;
}

int MetalBackend::prepare_steer_staging(uint32_t layer_start, uint32_t layer_end,
                                        const SlotBatchSpec &spec, PackedSteerMap &out_map)
{
	out_map.clear();
	if (spec.n_tokens == 0u || layer_start >= layer_end || cfg_.d_model == 0u)
		return 0;
	const uint32_t d = cfg_.d_model;
	size_t total_bytes = 0u;
	std::vector<std::pair<const scope::SteerOp *, PackedSteerOp>> ordered;

	auto consider_plan = [&](const scope::ScopePlan *plan, int64_t pos_lo, int64_t pos_hi) {
		if (!plan || plan->steer_ops.empty())
			return;
		for (const auto &op : plan->steer_ops) {
			if (op.layer < layer_start || op.layer >= layer_end)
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

	if (!spec.is_batched()) {
		const int64_t lo = static_cast<int64_t>(spec.pos);
		const int64_t hi = lo + static_cast<int64_t>(spec.n_tokens) - 1;
		consider_plan(scope_plan_, lo, hi);
	} else {
		const size_t n = std::min<size_t>(spec.n_tokens, scope_batch_plans_.size());
		for (size_t i = 0u; i < n; i++) {
			const int64_t p = static_cast<int64_t>(spec.batch_positions[i]);
			consider_plan(scope_batch_plans_[i], p, p);
		}
	}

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

void MetalBackend::encode_scope_steering(id<MTLComputeCommandEncoder> enc, uint32_t layer,
                                         const SlotBatchSpec &spec,
                                         const PackedSteerMap &packed_ops) const
{
	if (packed_ops.empty() || spec.n_tokens == 0u || layer >= cfg_.n_layers)
		return;
	const uint32_t d = cfg_.d_model;
	const uint32_t mult = std::max<uint32_t>(1u, cfg_.hc_mult);
	const NSUInteger tg = std::min<NSUInteger>(
		256u, std::max<NSUInteger>(1u, [pso_scope_steer_ maxTotalThreadsPerThreadgroup]));

	auto apply_row = [&](uint32_t row_off, int64_t seq_pos, const scope::ScopePlan *plan) {
		if (!plan || plan->steer_ops.empty())
			return;
		for (const auto &op : plan->steer_ops) {
			if (op.layer != layer)
				continue;
			if (op.only_at_pos >= 0 && op.only_at_pos != seq_pos)
				continue;
			auto it = packed_ops.find(&op);
			if (it == packed_ops.end())
				continue;
			const PackedSteerOp &p = it->second;
			ScopeSteerParams sp{};
			sp.d_model = d;
			sp.hc_mult = mult;
			sp.n_remove = p.n_remove;
			sp.has_add = p.has_add;
			sp.row_offset = (cfg_.has_altup() && mult == 1u)
			                        ? (row_off * cfg_.residual_streams())
			                        : row_off;
			[enc setComputePipelineState:pso_scope_steer_];
			[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
			[enc setBuffer:steer_staging_buf_
				 offset:static_cast<NSUInteger>(p.byte_offset)
				atIndex:1];
			[enc setBytes:&sp length:sizeof(sp) atIndex:2];
			[enc dispatchThreadgroups:MTLSizeMake(mult, 1u, 1u)
				threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
		}
	};

	if (!spec.is_batched()) {
		for (uint32_t t = 0u; t < spec.n_tokens; t++)
			apply_row(t, static_cast<int64_t>(spec.pos) + static_cast<int64_t>(t),
			          scope_plan_);
		return;
	}
	const size_t n = std::min<size_t>(spec.n_tokens, scope_batch_plans_.size());
	for (size_t i = 0u; i < n; i++) {
		apply_row(static_cast<uint32_t>(i), static_cast<int64_t>(spec.batch_positions[i]),
		          scope_batch_plans_[i]);
	}
}

void MetalBackend::scope_prepare_capture(const scope::ScopePlan &plan,
                                         scope::ScopeStepCapture &cap) const
{
	scope::prepare_capture(scope::transformer_capture_geometry(cfg_), plan, cap);
}

void MetalBackend::scope_prepare_step(uint32_t n_tokens, bool batched) const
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

template <typename Fn>
void MetalBackend::for_each_scope_token(uint32_t n_tokens, bool batched, Fn &&fn) const
{
	if (n_tokens == 0u)
		return;
	if (!batched) {
		if (scope_plan_ && scope_capture_)
			fn(n_tokens - 1u, *scope_plan_, *scope_capture_);
		return;
	}
	const size_t n = std::min<size_t>(
		n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
	for (size_t i = 0u; i < n; i++) {
		if (scope_batch_plans_[i] && scope_batch_captures_[i])
			fn(static_cast<uint32_t>(i), *scope_batch_plans_[i],
			   *scope_batch_captures_[i]);
	}
}

void MetalBackend::scope_capture_mhc_reads(uint32_t layer, uint32_t n_tokens, bool batched) const
{
	if (!cfg_.has_mhc() || mhc_gate_buf_ == nil || layer >= cfg_.n_layers)
		return;
	const uint32_t d = cfg_.d_model;
	const uint32_t mult = cfg_.hc_mult;
	const float inv_h = 1.0f / static_cast<float>(mult);
	const float *gates = static_cast<const float *>([mhc_gate_buf_ contents]);
	for_each_scope_token(
		n_tokens, batched,
		[&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k != mult)
				return;
			const size_t dst_off = static_cast<size_t>(layer) * mult;
			if (dst_off + mult > cap.reads.size())
				return;
			float read_sum = 0.0f;
			for (uint32_t c = 0u; c < mult; c++) {
				const float *gc = gates + (static_cast<size_t>(t) * mult + c) * d;
				float g_sum = 0.0f;
				for (uint32_t i = 0u; i < d; i++)
					g_sum += 1.0f / (1.0f + std::exp(-gc[i]));
				const float gm = g_sum / static_cast<float>(d);
				cap.reads[dst_off + c] = gm;
				read_sum += gm;
			}
			if (read_sum > 0.0f) {
				for (uint32_t c = 0u; c < mult; c++)
					cap.reads[dst_off + c] /= read_sum;
			} else {
				for (uint32_t c = 0u; c < mult; c++)
					cap.reads[dst_off + c] = inv_h;
			}
		});
}

void MetalBackend::scope_capture_glm5_reads(uint32_t layer, const MetalGlm5Hc &hc,
                                            const float *hidden_ptr, uint32_t n_tokens,
                                            bool batched) const
{
	if (!cfg_.has_mhc() || !hc.valid || !hidden_ptr || layer >= cfg_.n_layers)
		return;
	const uint32_t H = cfg_.hc_mult;
	const uint32_t D = cfg_.d_model;
	Glm5MhcParams p{};
	p.hc = H;
	p.dim = D;
	p.sinkhorn_iters = cfg_.glm5.sinkhorn_iters;
	p.eps = cfg_.glm5.hc_eps;
	p.rms_eps = cfg_.rms_eps;
	const float *fn_p = static_cast<const float *>([hc.fn contents]);
	const float *base_p = static_cast<const float *>([hc.base contents]);
	std::vector<float> pre(H), post(H), comb(static_cast<size_t>(H) * H);
	for_each_scope_token(
		n_tokens, batched,
		[&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k != H)
				return;
			const size_t dst_off = static_cast<size_t>(layer) * H;
			if (dst_off + H > cap.reads.size())
				return;
			const float *x = hidden_ptr + static_cast<size_t>(t) * H * D;
			glm5_mhc_mix_cpu(x, fn_p, base_p, hc.scale, p, pre.data(), post.data(),
		                         comb.data());
			float sum = 0.0f;
			for (uint32_t c = 0u; c < H; c++)
				sum += std::max(0.0f, pre[c]);
			if (sum > 0.0f) {
				for (uint32_t c = 0u; c < H; c++)
					cap.reads[dst_off + c] = std::max(0.0f, pre[c]) / sum;
			} else {
				for (uint32_t c = 0u; c < H; c++)
					cap.reads[dst_off + c] = 1.0f / static_cast<float>(H);
			}
		});
}

void MetalBackend::scope_record_routing(uint32_t layer, const int32_t *exp_ids,
                                        const float *exp_weights, uint32_t n_tokens,
                                        bool batched) const
{
	const uint32_t moe_idx = cfg_.moe_layer_index(layer);
	if (moe_idx == 0xFFFFFFFFu)
		return;
	const uint32_t top_k = cfg_.n_experts_used;
	for_each_scope_token(
		n_tokens, batched,
		[&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			if ((plan.flags & scope::kScopeCaptureRouting) == 0u)
				return;
			const size_t src_off = static_cast<size_t>(t) * top_k;
			scope::record_routing(moe_idx, top_k, exp_ids + src_off,
		                              exp_weights + src_off, cap);
		});
}

void MetalBackend::scope_record_writes_and_lens(uint32_t layer, const std::vector<float> &h_before,
                                                const float *h_after_all, uint32_t n_tokens,
                                                bool batched) const
{
	if (layer >= cfg_.n_layers || !h_after_all)
		return;
	const uint32_t d = cfg_.d_model;
	const uint32_t mult = std::max<uint32_t>(1u, cfg_.hc_mult);
	const uint32_t res_dim = cfg_.residual_dim();
	for_each_scope_token(
		n_tokens, batched,
		[&](uint32_t t, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			const float *after = h_after_all + static_cast<size_t>(t) * res_dim;
			const float *before =
				(h_before.size() >= static_cast<size_t>(t + 1u) * res_dim)
					? (h_before.data() + static_cast<size_t>(t) * res_dim)
					: nullptr;
			scope::record_writes_and_lens_row(layer, d, mult,
		                                          /*reset_delta_from_zero=*/false, before,
		                                          after, plan, cap);
		});
}

void MetalBackend::clear_tap_stage()
{
	free_buf(tap_stage_buf_);
	tap_stage_cap_bytes_ = 0u;
	tap_stage_rows_ = 0u;
	tap_stage_pos_ = 0u;
	tap_layers_.clear();
}

id<MTLComputePipelineState> MetalBackend::tap_capture_pso() const
{
	return pso_tap_capture_;
}

int MetalBackend::ensure_tap_stage(uint32_t rows)
{
	const size_t need =
		static_cast<size_t>(rows) * tap_layers_.size() * cfg_.d_model * sizeof(float);
	if (tap_stage_buf_ != nil && need <= tap_stage_cap_bytes_)
		return 0;
	if (max_buffer_length() > 0u && need > max_buffer_length())
		return -ENOMEM;
	int rc = sync();
	if (rc != 0)
		return rc;
	free_buf(tap_stage_buf_);
	tap_stage_cap_bytes_ = 0u;
	tap_stage_buf_ = alloc_shared_buf(need);
	if (tap_stage_buf_ == nil)
		return -ENOMEM;
	tap_stage_cap_bytes_ = need;
	rt_.residency().commit_if_dirty();
	return 0;
}

int MetalBackend::tap_layers_supported(const std::vector<uint32_t> &ids, std::string *why) const
{
	if (cfg_.is_glm5() || cfg_.has_altup() ||
	    (cfg_.has_mhc() && cfg_.mhc_variant != MhcVariant::Qwen4Exp)) {
		if (why)
			*why = "DFlash2/EAGLE-3 taps are only defined for plain trunks and "
			       "the "
			       "Qwen4Exp mHC variant";
		return -ENOTSUP;
	}
	if (!cfg_.has_mhc())
		return 0;
	for (uint32_t id : ids) {
		if (id + 1u >= layer_end_ || !layers_[id + 1u - layer_start_].hc_attn.valid) {
			if (why) {
				*why = "an mHC tap L reads the hc_attn readout at the "
				       "entry of layer L + 1, which this backend does not "
				       "own for L = " +
				       std::to_string(id);
			}
			return -ENOTSUP;
		}
	}
	return 0;
}

int MetalBackend::tap_begin(uint32_t layer_start, uint32_t layer_end, const SlotBatchSpec &spec,
                            bool &capture)
{
	capture = false;
	tap_stage_rows_ = 0u;
	if (tap_layers_.empty() || spec.is_batched() || spec.slot_id != 0u)
		return 0;
	const uint32_t tap_reach = cfg_.has_mhc() ? 1u : 0u;
	for (uint32_t id : tap_layers_) {
		if (id < layer_start || id + tap_reach >= layer_end)
			return 0;
	}
	int rc = ensure_tap_stage(spec.n_tokens);
	if (rc != 0)
		return rc;
	tap_stage_pos_ = spec.pos;
	capture = true;
	return 0;
}

void MetalBackend::encode_capture_rows(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
                                       uint32_t n_tokens, uint32_t tap_layer) const
{
	id<MTLComputePipelineState> pso = tap_capture_pso();
	if (pso == nil)
		return;
	const uint32_t d = cfg_.d_model;
	const uint32_t n_taps = static_cast<uint32_t>(tap_layers_.size());
	for (uint32_t k = 0u; k < n_taps; k++) {
		if (tap_layers_[k] != tap_layer)
			continue;
		Dflash2CaptureTapParams p{};
		p.n_tokens = n_tokens;
		p.d_model = d;
		p.row_stride = n_taps * d;
		p.col_offset = k * d;
		[enc setComputePipelineState:pso];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:tap_stage_buf_ offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		dispatch_1d(enc, pso, n_tokens * d);
	}
}

void MetalBackend::encode_capture_taps(id<MTLComputeCommandEncoder> enc, uint32_t layer,
                                       uint32_t n_tokens) const
{
	encode_capture_rows(enc, hidden_buf_, n_tokens, layer);
}

void MetalBackend::encode_capture_mhc_taps(id<MTLComputeCommandEncoder> enc, uint32_t layer,
                                           uint32_t n_tokens) const
{
	if (layer == 0u)
		return;
	encode_capture_rows(enc, x_norm_buf_, n_tokens, layer - 1u);
}

} /* namespace cinder::metal_internal */
