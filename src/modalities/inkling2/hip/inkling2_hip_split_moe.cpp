/*
 * Cinder: modalities/inkling2/hip/inkling2_hip_split_moe.cpp
 */

#include "modalities/inkling2/hip/internal/inkling2_hip_impl.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace cinder
{
namespace inkling2_hip_detail
{

/* ------------------------------------------------------------------ */
/* Dual-GPU MoE expert-split primitives (visit-indexed)               */
/* ------------------------------------------------------------------ */

int Inkling2HipBackend::run_layer_split_moe_begin_slot(
	uint32_t visit, uint32_t slot_id, uint32_t pos, uint32_t n_tokens,
	uint32_t remote_exp_start, uint32_t remote_exp_end, macrdna_metal_buf_t *shared,
	size_t in_offset, size_t route_offset, bool wire_f32, uint32_t *out_remote_active)
{
	if (out_remote_active)
		*out_remote_active = 0u;
	clear_split_state();
	if (!model_loaded_ || experts_only_ || schedule_.empty() || !shared || !out_remote_active ||
	    n_tokens == 0u || n_tokens > n_hidden_ || slot_id >= slots_.size())
		return -EINVAL;
	if (visit >= static_cast<uint32_t>(schedule_.size()))
		return -EINVAL;
	const uint32_t phys = schedule_[visit].layer;
	if (phys < layer_start_ || phys >= layer_end_)
		return -EINVAL;
	if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	if (depth_visit_idx_ != visit || depth_n_tokens_ != n_tokens)
		return -EINVAL;

	struct macrdna_metal_buf_info info{};
	int rc = validate_split_moe_shared(shared, n_tokens, in_offset, route_offset, wire_f32,
	                                   info);
	if (rc != 0)
		return rc;
	rc = prepare_kv_blocks(visit, visit + 1u, slot_id, pos, n_tokens);
	if (rc != 0)
		return rc;

	HipDepthCursor cur = (visit == 0u) ? HipDepthCursor{} : depth_cur_;
	bool has_msgs = false;
	rc = prepare_visit_boundary(cur, visit, n_tokens, 0u, has_msgs);
	if (rc != 0)
		return rc;
	const bool want_scope = scope_plan_active(scope_plan_, scope_capture_);
	if (scope_capture_active(scope_plan_, scope_capture_)) {
		scope_prepare_capture(*scope_plan_, *scope_capture_);
		if ((scope_plan_->flags & scope::kScopeCaptureWrites) != 0u) {
			const uint32_t d = cfg_.d_model;
			split_pre_hidden_.resize(d);
			rc = memcpy_async(split_pre_hidden_.data(),
			                  s_.x + static_cast<size_t>(n_tokens - 1u) * d,
			                  static_cast<size_t>(d) * sizeof(float),
			                  kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
		}
	}
	rc = run_visit_pre_moe(slot_id, pos, n_tokens, 0u, visit, cur.nb, has_msgs, false,
	                       want_scope ? scope_plan_ : nullptr, scope_capture_,
	                       split_pre_hidden_.empty() ? nullptr : split_pre_hidden_.data());
	if (rc != 0)
		return rc;
	n_hidden_ = n_tokens;

	split_depth_cur_ = cur;
	split_batched_ = false;
	split_slot_id_ = slot_id;
	split_pos_ = pos;
	split_batch_items_.clear();
	return finish_split_moe_route(visit, phys, n_tokens, remote_exp_start, remote_exp_end, info,
	                              in_offset, route_offset, wire_f32, out_remote_active);
}

int Inkling2HipBackend::run_layer_split_moe_begin_batched(
	uint32_t visit, const BatchItem *items, uint32_t n_items, uint32_t remote_exp_start,
	uint32_t remote_exp_end, macrdna_metal_buf_t *shared, size_t in_offset, size_t route_offset,
	bool wire_f32, uint32_t *out_remote_active)
{
	if (out_remote_active)
		*out_remote_active = 0u;
	if (n_items == 0u)
		return 0;
	clear_split_state();
	if (!model_loaded_ || experts_only_ || schedule_.empty() || !shared || !out_remote_active ||
	    slots_.empty())
		return -EINVAL;
	if (visit >= static_cast<uint32_t>(schedule_.size()))
		return -EINVAL;
	const uint32_t phys = schedule_[visit].layer;
	if (phys < layer_start_ || phys >= layer_end_)
		return -EINVAL;
	int rc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
	if (rc != 0)
		return rc;
	if (n_items > n_hidden_ || depth_visit_idx_ != visit || depth_n_tokens_ != n_items)
		return -EINVAL;

	struct macrdna_metal_buf_info info{};
	rc = validate_split_moe_shared(shared, n_items, in_offset, route_offset, wire_f32, info);
	if (rc != 0)
		return rc;
	rc = prepare_kv_blocks_batched(visit, visit + 1u, items, n_items);
	if (rc != 0)
		return rc;

	bool any_writes = false;
	for (uint32_t i = 0u; i < n_items; i++) {
		const scope::ScopePlan *bplan =
			(i < scope_batch_plans_.size()) ? scope_batch_plans_[i] : nullptr;
		scope::ScopeStepCapture *bcap =
			(i < scope_batch_captures_.size()) ? scope_batch_captures_[i] : nullptr;
		if (scope_capture_active(bplan, bcap)) {
			scope_prepare_capture(*bplan, *bcap);
			if ((bplan->flags & scope::kScopeCaptureWrites) != 0u)
				any_writes = true;
		}
	}
	if (any_writes) {
		const size_t elems = static_cast<size_t>(n_items) * cfg_.d_model;
		split_pre_hidden_.assign(elems, 0.0f);
	}

	HipDepthCursor end_cur{};
	for (uint32_t i = 0u; i < n_items; i++) {
		const scope::ScopePlan *bplan =
			(i < scope_batch_plans_.size()) ? scope_batch_plans_[i] : nullptr;
		scope::ScopeStepCapture *bcap =
			(i < scope_batch_captures_.size()) ? scope_batch_captures_[i] : nullptr;
		const bool item_scope = scope_plan_active(bplan, bcap);
		HipDepthCursor row_cur = (visit == 0u) ? HipDepthCursor{} : depth_cur_;
		bool has_msgs = false;
		rc = prepare_visit_boundary(row_cur, visit, 1u, i, has_msgs);
		if (rc != 0)
			return rc;
		const float *h_before_row = nullptr;
		if (scope_capture_active(bplan, bcap) &&
		    (bplan->flags & scope::kScopeCaptureWrites) != 0u) {
			const uint32_t d = cfg_.d_model;
			const size_t off = static_cast<size_t>(i) * d;
			float *dst = split_pre_hidden_.data() + off;
			rc = memcpy_async(dst, s_.x + off, static_cast<size_t>(d) * sizeof(float),
			                  kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
			h_before_row = dst;
		}
		rc = run_visit_pre_moe(items[i].slot_id, items[i].pos, 1u, i, visit, row_cur.nb,
		                       has_msgs, false, item_scope ? bplan : nullptr,
		                       item_scope ? bcap : nullptr, h_before_row);
		if (rc != 0)
			return rc;
		end_cur = row_cur;
	}
	n_hidden_ = n_items;

	split_depth_cur_ = end_cur;
	split_batched_ = true;
	split_slot_id_ = 0u;
	split_batch_items_.assign(items, items + n_items);
	return finish_split_moe_route(visit, phys, n_items, remote_exp_start, remote_exp_end, info,
	                              in_offset, route_offset, wire_f32, out_remote_active);
}

int Inkling2HipBackend::run_layer_split_moe_local(uint32_t visit, uint32_t n_tokens)
{
	if (!model_loaded_ || experts_only_ || visit != split_visit_ || n_tokens != split_n_tokens_)
		return -EINVAL;
	if (visit >= static_cast<uint32_t>(schedule_.size()))
		return -EINVAL;
	const uint32_t phys = schedule_[visit].layer;
	if (phys < layer_start_ || phys >= layer_end_)
		return -EINVAL;
	const int rc = run_moe_local_experts(layers_[phys], n_tokens, s_.f, s_.ids, s_.wts,
	                                     s_.moe_act, s_.moe_out);
	if (rc != 0)
		return rc;
	split_local_ready_ = true;
	return 0;
}

int Inkling2HipBackend::run_layer_split_moe_finish(uint32_t visit, uint32_t n_tokens,
                                                   macrdna_metal_buf_t *shared, size_t out_offset,
                                                   bool has_remote, bool wire_f32)
{
	if (!model_loaded_ || experts_only_ || visit != split_visit_ ||
	    n_tokens != split_n_tokens_ || !split_local_ready_)
		return -EINVAL;
	if (visit >= static_cast<uint32_t>(schedule_.size()))
		return -EINVAL;
	const uint32_t phys = schedule_[visit].layer;
	if (phys < layer_start_ || phys >= layer_end_)
		return -EINVAL;

	const uint32_t d = cfg_.d_model;
	const size_t nd = static_cast<size_t>(n_tokens) * d;
	if (has_remote) {
		if (!shared || nd > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		struct macrdna_metal_buf_info info{};
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0)
			return rc;
		const size_t out_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (out_offset > info.size || out_bytes > info.size - out_offset)
			return -EINVAL;
		if (wire_f32 && (out_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (out_offset & 1u) != 0u)
			return -EINVAL;

		if (info.r9700_gpuva != 0u) {
			if (wire_f32) {
				const auto *src_dev = reinterpret_cast<const float *>(
					static_cast<uintptr_t>(info.r9700_gpuva + out_offset));
				rc = launch(fn_add_residual_, grid_for(nd, kEltBlock), 1u,
				            kEltBlock, s_.moe_out, src_dev,
				            static_cast<uint32_t>(nd));
			} else {
				const auto *src_base = reinterpret_cast<const uint16_t *>(
					static_cast<uintptr_t>(info.r9700_gpuva));
				rc = launch(fn_add_f16_, grid_for(nd, kEltBlock), 1u, kEltBlock,
				            src_base, s_.moe_out,
				            static_cast<uint64_t>(out_offset >> 1),
				            static_cast<uint32_t>(nd));
			}
			if (rc != 0)
				return rc;
		} else {
			if (!info.cpu_ptr)
				return -EIO;
			rc = ensure_wire_f16_buf(out_bytes);
			if (rc != 0)
				return rc;
			rc = memcpy_async(wire_f16_buf_,
			                  static_cast<const uint8_t *>(info.cpu_ptr) + out_offset,
			                  out_bytes, kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
			if (wire_f32) {
				rc = launch(fn_add_residual_, grid_for(nd, kEltBlock), 1u,
				            kEltBlock, s_.moe_out,
				            static_cast<const float *>(wire_f16_buf_),
				            static_cast<uint32_t>(nd));
			} else {
				rc = launch(fn_add_f16_, grid_for(nd, kEltBlock), 1u, kEltBlock,
				            static_cast<const uint16_t *>(wire_f16_buf_),
				            s_.moe_out, static_cast<uint64_t>(0u),
				            static_cast<uint32_t>(nd));
			}
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
		}
	}

	const HipInkLayer &lw = layers_[phys];
	const HipVisitState &vs = vstate_[visit];
	const uint32_t kvd = cfg_.n_kv_heads * cfg_.head_dim;
	const uint32_t K = cfg_.inkling2.shortconv_kernel;
	const uint32_t P = K - 1u;
	const size_t ffn_hist_off = (2u * static_cast<size_t>(kvd) + d) * P;
	int rc = 0;
	if (!split_batched_) {
		auto *arena = static_cast<uint8_t *>(slots_[split_slot_id_]);
		float *hist = reinterpret_cast<float *>(arena + vs.conv_off) + ffn_hist_off;
		rc = k_conv(s_.moe_out, lw.ffn_post_conv, nullptr, hist, s_.moe_out2, n_tokens, d,
		            K, 0u);
	} else {
		for (uint32_t i = 0u; i < n_tokens && rc == 0; i++) {
			auto *arena = static_cast<uint8_t *>(slots_[split_batch_items_[i].slot_id]);
			float *hist = reinterpret_cast<float *>(arena + vs.conv_off) + ffn_hist_off;
			rc = k_conv(s_.moe_out + static_cast<size_t>(i) * d, lw.ffn_post_conv,
			            nullptr, hist, s_.moe_out2 + static_cast<size_t>(i) * d, 1u, d,
			            K, 0u);
		}
	}
	if (rc == 0)
		rc = k_residual_merge(s_.x, s_.moe_out2, static_cast<uint32_t>(nd), 0u);
	if (rc != 0)
		return rc;
	if (!split_batched_) {
		if (scope_plan_ && !scope_plan_->steer_ops.empty()) {
			rc = scope_apply_steering_slot(visit, split_pos_, 0u, n_tokens,
			                               *scope_plan_);
			if (rc != 0)
				return rc;
		}
		if (scope_capture_active(scope_plan_, scope_capture_) && n_tokens > 0u &&
		    ((scope_plan_->flags & scope::kScopeCaptureWrites) != 0u ||
		     scope_wants_lens_for_visit(visit, *scope_plan_))) {
			std::vector<float> h_after(d);
			rc = memcpy_async(
				h_after.data(), s_.x + static_cast<size_t>(n_tokens - 1u) * d,
				static_cast<size_t>(d) * sizeof(float), kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
			scope_record_writes_and_lens(
				visit,
				split_pre_hidden_.empty() ? nullptr : split_pre_hidden_.data(),
				h_after.data(), *scope_plan_, *scope_capture_);
		}
	} else {
		rc = scope_apply_steering_batched(visit, split_batch_items_.data(), n_tokens);
		if (rc != 0)
			return rc;
		const size_t lim =
			std::min<size_t>(n_tokens, std::min(scope_batch_plans_.size(),
		                                            scope_batch_captures_.size()));
		bool need_after = false;
		for (size_t i = 0u; i < lim; i++) {
			if (scope_capture_active(scope_batch_plans_[i], scope_batch_captures_[i]) &&
			    ((scope_batch_plans_[i]->flags & scope::kScopeCaptureWrites) != 0u ||
			     scope_wants_lens_for_visit(visit, *scope_batch_plans_[i]))) {
				need_after = true;
				break;
			}
		}
		if (need_after) {
			std::vector<float> h_after(nd);
			rc = memcpy_async(h_after.data(), s_.x, nd * sizeof(float),
			                  kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
			for (size_t i = 0u; i < lim; i++) {
				if (!scope_capture_active(scope_batch_plans_[i],
				                          scope_batch_captures_[i]))
					continue;
				const size_t t_off = i * d;
				const float *h_before = (split_pre_hidden_.size() >= t_off + d)
				                                ? (split_pre_hidden_.data() + t_off)
				                                : nullptr;
				scope_record_writes_and_lens(
					visit, h_before, h_after.data() + t_off,
					*scope_batch_plans_[i], *scope_batch_captures_[i]);
			}
		}
	}
	const uint32_t next_v = visit + 1u;
	depth_visit_idx_ = next_v;
	depth_cur_ = split_depth_cur_;
	prune_dead_loop_state(depth_cur_, next_v);
	if (next_v == static_cast<uint32_t>(schedule_.size()))
		final_blocks_ = depth_cur_.nb;
	clear_split_state();
	return 0;
}

int Inkling2HipBackend::run_moe_experts_from_shared(uint32_t visit, uint32_t n_tokens,
                                                    macrdna_metal_buf_t *shared, size_t in_offset,
                                                    size_t route_offset, size_t out_offset,
                                                    bool wire_f32)
{
	if (!model_loaded_ || !shared || n_tokens == 0u || schedule_.empty() ||
	    visit >= static_cast<uint32_t>(schedule_.size()))
		return -EINVAL;
	const uint32_t phys = schedule_[visit].layer;
	if (phys < layer_start_ || phys >= layer_end_)
		return -EINVAL;

	struct macrdna_metal_buf_info info{};
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;

	const uint32_t d = cfg_.d_model;
	const uint32_t top_k = cfg_.n_experts_used;
	const size_t nd = static_cast<size_t>(n_tokens) * d;
	const size_t io_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	const size_t total_tk = static_cast<size_t>(n_tokens) * top_k;
	const size_t route_bytes =
		sizeof(MoeRouteHeader) + total_tk * (sizeof(int32_t) + sizeof(float));

	if (in_offset > info.size || io_bytes > info.size - in_offset || out_offset > info.size ||
	    io_bytes > info.size - out_offset || route_offset > info.size ||
	    route_bytes > info.size - route_offset)
		return -EINVAL;
	if ((route_offset & 3u) != 0u)
		return -EINVAL;
	if (wire_f32 && ((in_offset & 3u) != 0u || (out_offset & 3u) != 0u))
		return -EINVAL;
	if (!wire_f32 && ((in_offset & 1u) != 0u || (out_offset & 1u) != 0u))
		return -EINVAL;

	const uint8_t *rp = static_cast<const uint8_t *>(info.cpu_ptr) + route_offset;
	MoeRouteHeader hdr{};
	std::memcpy(&hdr, rp, sizeof(hdr));
	if (hdr.n_tokens != n_tokens || hdr.top_k != top_k)
		return -EINVAL;

	/* The experts overwrite the scratch a pending expert-split visit of this backend still reads. */
	clear_split_state();
	rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;
	if (moe_wts_pending_) {
		rc = sync();
		if (rc != 0)
			return rc;
	}

	const HipInkLayer &lw = layers_[phys];
	host_moe_ids_.resize(total_tk);
	host_moe_weights_.resize(total_tk);
	std::memcpy(host_moe_ids_.data(), rp + sizeof(hdr), total_tk * sizeof(int32_t));
	std::memcpy(host_moe_weights_.data(), rp + sizeof(hdr) + total_tk * sizeof(int32_t),
	            total_tk * sizeof(float));
	if (!lw.down_scale_is_ones) {
		for (size_t i = 0u; i < total_tk; i++) {
			const int32_t eid = host_moe_ids_[i];
			if (eid >= 0 && static_cast<uint32_t>(eid) < lw.host_down_scale.size())
				host_moe_weights_[i] *=
					lw.host_down_scale[static_cast<uint32_t>(eid)];
		}
	}

	rc = memcpy_async(s_.ids, host_moe_ids_.data(), total_tk * sizeof(int32_t),
	                  kHipMemcpyHostToDevice);
	if (rc == 0)
		rc = memcpy_async(s_.wts, host_moe_weights_.data(), total_tk * sizeof(float),
		                  kHipMemcpyHostToDevice);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	moe_wts_pending_ = true;

	rc = enqueue_import_f32_from_shared(info, in_offset, s_.f, nd, wire_f32);
	if (rc == 0)
		rc = run_moe_local_experts(lw, n_tokens, s_.f, s_.ids, s_.wts, s_.moe_act,
		                           s_.moe_out);
	if (rc == 0)
		rc = enqueue_export_f32_to_shared(s_.moe_out, nd, info, out_offset, wire_f32);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	return sync();
}

int Inkling2HipBackend::validate_split_moe_shared(macrdna_metal_buf_t *shared, uint32_t n_tokens,
                                                  size_t in_offset, size_t route_offset,
                                                  bool wire_f32,
                                                  struct macrdna_metal_buf_info &info) const
{
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;
	const size_t in_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
	const size_t in_bytes = in_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	const size_t route_entries = static_cast<size_t>(n_tokens) * cfg_.n_experts_used;
	const size_t route_bytes =
		sizeof(MoeRouteHeader) + route_entries * (sizeof(int32_t) + sizeof(float));
	if (in_offset > info.size || in_bytes > info.size - in_offset || route_offset > info.size ||
	    route_bytes > info.size - route_offset)
		return -EINVAL;
	if ((route_offset & 3u) != 0u)
		return -EINVAL;
	if (wire_f32 && (in_offset & 3u) != 0u)
		return -EINVAL;
	if (!wire_f32 && (in_offset & 1u) != 0u)
		return -EINVAL;
	return 0;
}

int Inkling2HipBackend::finish_split_moe_route(uint32_t visit, uint32_t phys_layer,
                                               uint32_t n_tokens, uint32_t remote_exp_start,
                                               uint32_t remote_exp_end,
                                               const struct macrdna_metal_buf_info &info,
                                               size_t in_offset, size_t route_offset, bool wire_f32,
                                               uint32_t *out_remote_active)
{
	const HipInkLayer &lw = layers_[phys_layer];
	const uint32_t E = cfg_.n_experts;
	const uint32_t top_k = cfg_.n_experts_used;
	const size_t nd = static_cast<size_t>(n_tokens) * cfg_.d_model;
	const size_t total_tk = static_cast<size_t>(n_tokens) * top_k;

	if (moe_wts_pending_) {
		int rc = sync();
		if (rc != 0)
			return rc;
	}

	/* Route without down_scale so the shared route table matches Inkling2CpuBackend's wire contract. */
	int rc = mm(s_.f, n_tokens, lw.router, s_.router_logits);
	if (rc == 0)
		rc = launch(fn_router_, n_tokens, 1u, kAttnBlock,
		            static_cast<const float *>(s_.router_logits),
		            static_cast<const float *>(lw.router_bias),
		            static_cast<const float *>(nullptr), s_.ids, s_.wts, E, top_k,
		            static_cast<uint32_t>(cfg_.expert_weights_norm ? 1u : 0u),
		            cfg_.expert_weights_scale);
	if (rc == 0)
		rc = enqueue_export_f32_to_shared(s_.f, nd, info, in_offset, wire_f32);
	if (rc != 0) {
		(void)sync();
		return rc;
	}

	host_moe_ids_.resize(total_tk);
	host_moe_weights_.resize(total_tk);
	rc = memcpy_async(host_moe_ids_.data(), s_.ids, total_tk * sizeof(int32_t),
	                  kHipMemcpyDeviceToHost);
	if (rc == 0)
		rc = memcpy_async(host_moe_weights_.data(), s_.wts, total_tk * sizeof(float),
		                  kHipMemcpyDeviceToHost);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	rc = sync();
	if (rc != 0)
		return rc;
	if (!split_batched_) {
		if (scope_capture_active(scope_plan_, scope_capture_) && n_tokens > 0u) {
			scope_record_routing(visit, host_moe_ids_, host_moe_weights_, n_tokens - 1u,
			                     *scope_plan_, *scope_capture_);
		}
	} else {
		const size_t lim =
			std::min<size_t>(n_tokens, std::min(scope_batch_plans_.size(),
		                                            scope_batch_captures_.size()));
		for (size_t i = 0u; i < lim; i++) {
			if (scope_capture_active(scope_batch_plans_[i], scope_batch_captures_[i])) {
				scope_record_routing(visit, host_moe_ids_, host_moe_weights_,
				                     static_cast<uint32_t>(i),
				                     *scope_batch_plans_[i],
				                     *scope_batch_captures_[i]);
			}
		}
	}

	uint32_t remote_active = 0u;
	for (int32_t eid : host_moe_ids_) {
		if (eid >= 0 && static_cast<uint32_t>(eid) >= remote_exp_start &&
		    static_cast<uint32_t>(eid) < remote_exp_end)
			remote_active++;
	}

	if (remote_active > 0u) {
		MoeRouteHeader hdr{};
		hdr.n_tokens = n_tokens;
		hdr.top_k = top_k;
		hdr.n_active_remote = remote_active;
		hdr.reserved = 0u;

		uint8_t *rp = static_cast<uint8_t *>(info.cpu_ptr) + route_offset;
		std::memcpy(rp, &hdr, sizeof(hdr));
		rp += sizeof(hdr);
		std::memcpy(rp, host_moe_ids_.data(), total_tk * sizeof(int32_t));
		rp += total_tk * sizeof(int32_t);
		std::memcpy(rp, host_moe_weights_.data(), total_tk * sizeof(float));
	}

	/* Fold per-expert down_scale into device s_.wts for local expert execution when non-unit. */
	if (exp_end_ > exp_start_ && !lw.down_scale_is_ones) {
		for (size_t i = 0u; i < total_tk; i++) {
			const int32_t eid = host_moe_ids_[i];
			if (eid >= 0 && static_cast<uint32_t>(eid) < lw.host_down_scale.size())
				host_moe_weights_[i] *=
					lw.host_down_scale[static_cast<uint32_t>(eid)];
		}
		rc = memcpy_async(s_.wts, host_moe_weights_.data(), total_tk * sizeof(float),
		                  kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		moe_wts_pending_ = true;
	}

	*out_remote_active = remote_active;
	split_visit_ = visit;
	split_n_tokens_ = n_tokens;
	return 0;
}

} /* namespace inkling2_hip_detail */

} /* namespace cinder */
