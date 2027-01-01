/*
 * Cinder: backend/cpu/moe_split.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/common/backend_state_coordinator.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "core/model_config.h"

#include <macrdna/metal.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::run_layer_split_moe_begin_slot(uint32_t layer, uint32_t slot_id, uint32_t pos,
                                                  uint32_t n_tokens, uint32_t remote_exp_start,
                                                  uint32_t remote_exp_end,
                                                  macrdna_metal_buf_t *shared, size_t in_offset,
                                                  size_t route_offset, bool wire_f32,
                                                  uint32_t *out_remote_active)
{
	if (out_remote_active)
		*out_remote_active = 0u;
	split_layer_ = 0xFFFFFFFFu;
	split_n_tokens_ = 0u;
	split_local_out_.clear();
	struct SplitPendingErrorGuard {
		CpuRefBackend *self;
		bool armed = true;
		~SplitPendingErrorGuard()
		{
			if (armed) {
				self->pending_mrope_pos_.clear();
				self->pending_bidir_max_k_.clear();
				self->pending_deepstack_.clear();
			}
		}
	} split_err_guard{this};
	if (!pending_mrope_pos_.empty() &&
	    pending_mrope_pos_.size() != static_cast<size_t>(n_tokens) * 3u)
		return -EINVAL;
	if (!pending_bidir_max_k_.empty() && pending_bidir_max_k_.size() != n_tokens)
		return -EINVAL;
	if (experts_only_ || !shared || !out_remote_active || n_tokens == 0u ||
	    slot_id >= slot_states_.size())
		return -EINVAL;
	if (layer < layer_start_ || layer >= layer_end_ ||
	    slot_states_[slot_id].size() != layers_.size())
		return -EINVAL;
	if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;

	const size_t idx = layer - layer_start_;
	const auto &lw = layers_[idx];

	const uint32_t d = cfg_.d_model;
	const uint32_t res_dim = cfg_.residual_dim();
	if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
		return -EINVAL;

	struct macrdna_metal_buf_info info;
	int vrc = validate_split_moe_shared(shared, n_tokens, in_offset, route_offset, wire_f32,
	                                    info);
	if (vrc != 0)
		return vrc;

	if (int swa_rc = validate_swa_ring_chunk(layer, layer + 1u, n_tokens); swa_rc != 0)
		return swa_rc;
	if (layer_kind_has_kv(lw.kind) && state_coord_.has_paged_kv() &&
	    state_coord_.layer_swa_ring_blocks(idx) == 0u) {
		int erc = state_coord_.ensure_writable_slot_blocks(slot_id, pos, n_tokens);
		if (erc != 0)
			return erc;
	}

	const bool want_scope = scope_active_for_step(n_tokens, /*batched=*/false);
	split_batched_ = false;
	split_pos_ = pos;
	split_batch_items_.clear();
	split_pre_hidden_.clear();
	std::vector<float> attn_reads;
	float *reads_ptr = nullptr;
	if (want_scope) {
		scope_prepare_step(n_tokens, /*batched=*/false);
		if (scope_wants_writes(n_tokens, /*batched=*/false)) {
			split_pre_hidden_.assign(
				hidden_.begin(),
				hidden_.begin() + static_cast<ptrdiff_t>(
							  static_cast<size_t>(n_tokens) * res_dim));
			if (lw.uses_mhc) {
				attn_reads.assign(static_cast<size_t>(n_tokens) * cfg_.hc_mult,
				                  0.0f);
				reads_ptr = attn_reads.data();
			}
		}
	}

	std::vector<float> x_norm(static_cast<size_t>(n_tokens) * d);
	std::vector<float> block_out(static_cast<size_t>(n_tokens) * d);
	std::vector<float> attn_inject;

	int rc = run_layer_attn_slot(idx, slot_id, pos, n_tokens, x_norm, block_out, attn_inject,
	                             reads_ptr);
	if (rc != 0)
		return rc;
	if (reads_ptr)
		scope_record_reads(layer, reads_ptr, n_tokens, /*batched=*/false);

	split_err_guard.armed = false;
	return finish_split_moe_route(layer, lw, x_norm, block_out, attn_inject, n_tokens,
	                              /*batched=*/false, remote_exp_start, remote_exp_end, info,
	                              in_offset, route_offset, wire_f32, out_remote_active);
}

int CpuRefBackend::run_layer_split_moe_begin_batched(uint32_t layer, const BatchItem *items,
                                                     uint32_t n_items, uint32_t remote_exp_start,
                                                     uint32_t remote_exp_end,
                                                     macrdna_metal_buf_t *shared, size_t in_offset,
                                                     size_t route_offset, bool wire_f32,
                                                     uint32_t *out_remote_active)
{
	if (out_remote_active)
		*out_remote_active = 0u;
	/* Multimodal inputs are single-slot only; never leak them into a batched step. */
	pending_mrope_pos_.clear();
	pending_bidir_max_k_.clear();
	pending_deepstack_.clear();
	if (n_items == 0u)
		return 0;
	split_layer_ = 0xFFFFFFFFu;
	split_n_tokens_ = 0u;
	split_local_out_.clear();
	if (experts_only_ || !shared || !out_remote_active || slot_states_.empty())
		return -EINVAL;
	if (layer < layer_start_ || layer >= layer_end_)
		return -EINVAL;
	int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
	if (vrc != 0)
		return vrc;
	for (uint32_t i = 0u; i < n_items; i++) {
		if (slot_states_[items[i].slot_id].size() != layers_.size())
			return -EINVAL;
	}

	const size_t idx = layer - layer_start_;
	const auto &lw = layers_[idx];

	const uint32_t d = cfg_.d_model;
	const uint32_t res_dim = cfg_.residual_dim();
	if (hidden_.size() < static_cast<size_t>(n_items) * res_dim)
		return -EINVAL;

	struct macrdna_metal_buf_info info;
	vrc = validate_split_moe_shared(shared, n_items, in_offset, route_offset, wire_f32, info);
	if (vrc != 0)
		return vrc;

	if (layer_kind_has_kv(lw.kind) && state_coord_.has_paged_kv()) {
		int erc = state_coord_.ensure_writable_batch_blocks(items, n_items);
		if (erc != 0)
			return erc;
	}

	const bool want_scope = scope_active_for_step(n_items, /*batched=*/true);
	split_batched_ = true;
	split_pos_ = 0u;
	split_batch_items_.assign(items, items + n_items);
	split_pre_hidden_.clear();
	std::vector<float> attn_reads;
	float *reads_ptr = nullptr;
	if (want_scope) {
		scope_prepare_step(n_items, /*batched=*/true);
		if (scope_wants_writes(n_items, /*batched=*/true)) {
			split_pre_hidden_.assign(
				hidden_.begin(),
				hidden_.begin() + static_cast<ptrdiff_t>(
							  static_cast<size_t>(n_items) * res_dim));
			if (lw.uses_mhc) {
				attn_reads.assign(static_cast<size_t>(n_items) * cfg_.hc_mult,
				                  0.0f);
				reads_ptr = attn_reads.data();
			}
		}
	}

	std::vector<float> x_norm(static_cast<size_t>(n_items) * d);
	std::vector<float> block_out(static_cast<size_t>(n_items) * d);
	std::vector<float> attn_inject;

	int rc = run_layer_attn_batched(idx, items, n_items, x_norm, block_out, attn_inject,
	                                reads_ptr);
	if (rc != 0)
		return rc;
	if (reads_ptr)
		scope_record_reads(layer, reads_ptr, n_items, /*batched=*/true);

	return finish_split_moe_route(layer, lw, x_norm, block_out, attn_inject, n_items,
	                              /*batched=*/true, remote_exp_start, remote_exp_end, info,
	                              in_offset, route_offset, wire_f32, out_remote_active);
}

int CpuRefBackend::run_layer_split_moe_local(uint32_t layer, uint32_t n_tokens)
{
	if (experts_only_ || layer != split_layer_ || n_tokens != split_n_tokens_)
		return -EINVAL;
	if (layer < layer_start_ || layer >= layer_end_)
		return -EINVAL;

	const auto &lw = layers_[layer - layer_start_];
	const uint32_t d = cfg_.d_model;
	split_local_out_.assign(static_cast<size_t>(n_tokens) * d, 0.0f);

	if (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind)) {
		/* Mixer-only single-sublayer block already added its residual in begin. */
		return 0;
	}
	if (lw.is_moe) {
		const int rc = run_moe_routed_subset(
			lw, split_x_norm_.data(), n_tokens, split_exp_ids_.data(),
			split_exp_weights_.data(), exp_start_, exp_end_, split_local_out_.data());
		if (rc != 0)
			return rc;

		if (lw.has_shared_expert)
			accumulate_shared_expert(lw, split_x_norm_.data(), n_tokens,
			                         split_local_out_.data());
	} else {
		run_swiglu_ffn(lw, split_x_norm_.data(), n_tokens, split_local_out_.data());
	}

	return 0;
}

int CpuRefBackend::run_layer_split_moe_finish(uint32_t layer, uint32_t n_tokens,
                                              macrdna_metal_buf_t *shared, size_t out_offset,
                                              bool has_remote, bool wire_f32)
{
	if (experts_only_ || layer != split_layer_ || n_tokens != split_n_tokens_)
		return -EINVAL;
	if (layer < layer_start_ || layer >= layer_end_)
		return -EINVAL;

	const auto &lw = layers_[layer - layer_start_];
	const uint32_t d = cfg_.d_model;
	const size_t n_elems = static_cast<size_t>(n_tokens) * d;
	if (split_local_out_.size() != n_elems ||
	    hidden_.size() < static_cast<size_t>(n_tokens) * cfg_.residual_dim())
		return -EINVAL;

	if (has_remote) {
		if (!shared)
			return -EINVAL;
		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t out_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (out_offset > info.size || out_bytes > info.size - out_offset)
			return -EINVAL;
		if (wire_f32 && (out_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (out_offset & 1u) != 0u)
			return -EINVAL;

		std::vector<float> remote_out(n_elems);
		read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + out_offset,
		                 remote_out.data(), n_elems, wire_f32);
		for (size_t i = 0; i < n_elems; i++)
			split_local_out_[i] += remote_out[i];
	}

	if (lw.uses_mhc) {
		layer_post(hidden_.data(), split_local_out_.data(), split_ffn_inject_.data(),
		           n_tokens);
	} else if (cfg_.moe_parallel_dense && lw.is_moe) {
		rmsnorm_rows(split_local_out_.data(), lw.ffn_post_norm_2_w.data(),
		             split_local_out_.data(), n_tokens, d, cfg_.rms_eps);
		std::vector<float> dense_in(n_elems);
		std::vector<float> dense_out(n_elems);
		rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(), dense_in.data(), n_tokens, d,
		             cfg_.rms_eps);
		run_swiglu_ffn(lw, dense_in.data(), n_tokens, dense_out.data());
		rmsnorm_rows(dense_out.data(), lw.ffn_post_norm_1_w.data(), dense_out.data(),
		             n_tokens, d, cfg_.rms_eps);
		for (size_t i = 0; i < n_elems; i++)
			split_local_out_[i] += dense_out[i];
		if (cfg_.has_post_norms && !lw.ffn_post_norm_w.empty()) {
			rmsnorm_rows(split_local_out_.data(), lw.ffn_post_norm_w.data(),
			             split_local_out_.data(), n_tokens, d, cfg_.rms_eps);
		}
		for (size_t i = 0; i < n_elems; i++)
			hidden_[i] += split_local_out_[i];
	} else if (!cfg_.single_sublayer_blocks || layer_kind_is_ffn_only(lw.kind)) {
		if (cfg_.has_post_norms && !lw.ffn_post_norm_w.empty()) {
			rmsnorm_rows(split_local_out_.data(), lw.ffn_post_norm_w.data(),
			             split_local_out_.data(), n_tokens, d, cfg_.rms_eps);
		}
		const float res_scale = cfg_.residual_scale;
		for (size_t i = 0; i < n_elems; i++)
			hidden_[i] += res_scale * split_local_out_[i];
	}
	if (lw.has_gemma4_ple)
		apply_gemma4_ple_layer(layer - layer_start_, lw, n_tokens, split_batched_);
	if (lw.layer_output_scale != 1.0f) {
		const size_t total = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
		for (size_t i = 0u; i < total; i++)
			hidden_[i] *= lw.layer_output_scale;
	}
	if (!pending_deepstack_.empty()) {
		auto ds = pending_deepstack_.find(layer);
		if (ds != pending_deepstack_.end()) {
			const uint32_t res_dim = cfg_.residual_dim();
			const DeepStackEntry &e = ds->second;
			for (size_t r = 0u; r < e.rows.size(); r++) {
				if (e.rows[r] >= n_tokens)
					continue;
				float *dst =
					hidden_.data() + static_cast<size_t>(e.rows[r]) * res_dim;
				const float *src = e.emb.data() + r * d;
				for (uint32_t c = 0u; c < cfg_.hc_mult; c++)
					for (uint32_t i = 0u; i < d; i++)
						dst[static_cast<size_t>(c) * d + i] += src[i];
			}
		}
	}
	if (layer + 1u >= layer_end_) {
		pending_mrope_pos_.clear();
		pending_bidir_max_k_.clear();
		pending_deepstack_.clear();
	}
	scope_apply_steering(layer, split_pos_,
	                     split_batched_ ? split_batch_items_.data() : nullptr, n_tokens,
	                     split_batched_);
	if (scope_active_for_step(n_tokens, split_batched_))
		scope_record_writes_and_lens(layer, split_pre_hidden_, n_tokens, split_batched_);
	h_nextn_tokens_ = 0u;
	split_layer_ = 0xFFFFFFFFu;
	split_n_tokens_ = 0u;
	split_local_out_.clear();
	split_pre_hidden_.clear();
	split_batch_items_.clear();
	return 0;
}

int CpuRefBackend::run_moe_experts_from_shared(uint32_t layer, uint32_t n_tokens,
                                               macrdna_metal_buf_t *shared, size_t in_offset,
                                               size_t route_offset, size_t out_offset,
                                               bool wire_f32)
{
	if (!shared || n_tokens == 0u || layer < layer_start_ || layer >= layer_end_)
		return -EINVAL;

	const auto &lw = layers_[layer - layer_start_];
	if (!lw.is_moe)
		return -EINVAL;

	struct macrdna_metal_buf_info info;
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;

	const uint32_t d = cfg_.d_model;
	const uint32_t top_k = cfg_.n_experts_used;
	const size_t n_elems = static_cast<size_t>(n_tokens) * d;
	const size_t io_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	const size_t route_entries = static_cast<size_t>(n_tokens) * top_k;
	const size_t route_bytes =
		sizeof(MoeRouteHeader) + route_entries * (sizeof(int32_t) + sizeof(float));

	if (in_offset > info.size || io_bytes > info.size - in_offset || out_offset > info.size ||
	    io_bytes > info.size - out_offset || route_offset > info.size ||
	    route_bytes > info.size - route_offset)
		return -EINVAL;

	auto *base = static_cast<uint8_t *>(info.cpu_ptr);
	MoeRouteHeader hdr{};
	std::memcpy(&hdr, base + route_offset, sizeof(hdr));
	if (hdr.n_tokens != n_tokens || hdr.top_k != top_k)
		return -EINVAL;

	std::vector<int32_t> exp_ids(route_entries);
	std::vector<float> exp_weights(route_entries);
	const uint8_t *rp = base + route_offset + sizeof(hdr);
	std::memcpy(exp_ids.data(), rp, route_entries * sizeof(int32_t));
	rp += route_entries * sizeof(int32_t);
	std::memcpy(exp_weights.data(), rp, route_entries * sizeof(float));

	std::vector<float> x_in(n_elems);
	read_floats_wire(base + in_offset, x_in.data(), n_elems, wire_f32);

	std::vector<float> partial_out(n_elems, 0.0f);
	rc = run_moe_routed_subset(lw, x_in.data(), n_tokens, exp_ids.data(), exp_weights.data(),
	                           exp_start_, exp_end_, partial_out.data());
	if (rc != 0)
		return rc;

	write_floats_wire(base + out_offset, partial_out.data(), n_elems, wire_f32);
	return 0;
}

int CpuRefBackend::validate_split_moe_shared(macrdna_metal_buf_t *shared, uint32_t n_tokens,
                                             size_t in_offset, size_t route_offset, bool wire_f32,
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
	if (wire_f32 && (in_offset & 3u) != 0u)
		return -EINVAL;
	if (!wire_f32 && (in_offset & 1u) != 0u)
		return -EINVAL;
	return 0;
}

int CpuRefBackend::finish_split_moe_route(
	uint32_t layer, const CpuLayerWeights &lw, const std::vector<float> &attn_x_norm,
	const std::vector<float> &block_out, const std::vector<float> &attn_inject,
	uint32_t n_tokens, bool batched, uint32_t remote_exp_start, uint32_t remote_exp_end,
	const struct macrdna_metal_buf_info &info, size_t in_offset, size_t route_offset,
	bool wire_f32, uint32_t *out_remote_active)
{
	const uint32_t d = cfg_.d_model;
	const float res_scale = cfg_.residual_scale;

	if (!layer_kind_is_ffn_only(lw.kind)) {
		if (lw.uses_mhc) {
			layer_post(hidden_.data(), block_out.data(), attn_inject.data(), n_tokens);
		} else {
			if (cfg_.has_post_norms && !lw.attn_post_norm_w.empty()) {
				std::vector<float> attn_normed(block_out.size());
				rmsnorm_rows(block_out.data(), lw.attn_post_norm_w.data(),
				             attn_normed.data(), n_tokens, d, cfg_.rms_eps);
				for (size_t i = 0; i < attn_normed.size(); i++)
					hidden_[i] += res_scale * attn_normed[i];
			} else {
				for (size_t i = 0; i < block_out.size(); i++)
					hidden_[i] += res_scale * block_out[i];
			}
		}
	}
	h_nextn_tokens_ = 0u;

	if (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind)) {
		split_ffn_inject_.clear();
		split_x_norm_.clear();
		*out_remote_active = 0u;
		split_layer_ = layer;
		split_n_tokens_ = n_tokens;
		return 0;
	}

	/* Pre-FFN norm / mHC mix saved for local + remote experts */
	if (cfg_.parallel_attn_ffn || layer_kind_is_ffn_only(lw.kind)) {
		split_ffn_inject_.clear();
		split_x_norm_ = attn_x_norm;
	} else {
		split_x_norm_.resize(static_cast<size_t>(n_tokens) * d);
		if (lw.uses_mhc) {
			split_ffn_inject_.resize(static_cast<size_t>(n_tokens) * hc_inject_width());
			layer_pre(lw, true, hidden_.data(), n_tokens, split_x_norm_.data(),
			          split_ffn_inject_.data());
		} else if (cfg_.moe_parallel_dense && lw.is_moe) {
			split_ffn_inject_.clear();
			rmsnorm_rows(hidden_.data(), lw.ffn_pre_norm_2_w.data(),
			             split_x_norm_.data(), n_tokens, d, cfg_.rms_eps);
		} else if (cfg_.use_layer_norm) {
			split_ffn_inject_.clear();
			layernorm_rows(hidden_.data(), lw.ffn_norm_w.data(),
			               lw.ffn_norm_b.empty() ? nullptr : lw.ffn_norm_b.data(),
			               split_x_norm_.data(), n_tokens, d, cfg_.rms_eps);
		} else {
			split_ffn_inject_.clear();
			rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(), split_x_norm_.data(),
			             n_tokens, d, cfg_.rms_eps);
		}
	}

	if (!lw.is_moe) {
		*out_remote_active = 0u;
		split_layer_ = layer;
		split_n_tokens_ = n_tokens;
		return 0;
	}

	/* Router top-K */
	const uint32_t top_k = cfg_.n_experts_used;
	const float *router_in = cfg_.moe_router_rms_scale ? hidden_.data() : split_x_norm_.data();
	run_moe_router(lw, router_in, n_tokens, split_exp_ids_, split_exp_weights_);
	if (scope_wants_routing(n_tokens, batched))
		scope_record_routing(layer, split_exp_ids_, split_exp_weights_, n_tokens, batched);
	uint32_t remote_active = 0u;
	for (int32_t eid : split_exp_ids_) {
		if (eid >= 0 && static_cast<uint32_t>(eid) >= remote_exp_start &&
		    static_cast<uint32_t>(eid) < remote_exp_end) {
			remote_active++;
		}
	}

	if (remote_active > 0u) {
		const size_t in_elems = static_cast<size_t>(n_tokens) * d;
		const size_t route_entries = static_cast<size_t>(n_tokens) * top_k;
		auto *base = static_cast<uint8_t *>(info.cpu_ptr);
		write_floats_wire(base + in_offset, split_x_norm_.data(), in_elems, wire_f32);

		MoeRouteHeader hdr{};
		hdr.n_tokens = n_tokens;
		hdr.top_k = top_k;
		hdr.n_active_remote = remote_active;
		hdr.reserved = 0u;

		uint8_t *rp = base + route_offset;
		std::memcpy(rp, &hdr, sizeof(hdr));
		rp += sizeof(hdr);
		std::memcpy(rp, split_exp_ids_.data(), route_entries * sizeof(int32_t));
		rp += route_entries * sizeof(int32_t);
		std::memcpy(rp, split_exp_weights_.data(), route_entries * sizeof(float));
	}

	*out_remote_active = remote_active;
	split_layer_ = layer;
	split_n_tokens_ = n_tokens;
	return 0;
}

} /* namespace cinder::cpu_internal */
