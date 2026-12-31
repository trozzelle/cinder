/*
 * Cinder: backend/metal/metal_moe_cache.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/moe_cold_cpu.h"
#include "backend/common/moe_expert_cache.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace cinder::metal_internal
{

int MetalBackend::upload_expert_slice(const TensorView &tv, uint32_t exp_start, uint32_t exp_end,
                                      MetalExpertWeight &out)
{
	free_expert_weight(out);
	if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[2] > std::numeric_limits<uint32_t>::max())
		return -EINVAL;

	const uint32_t total_exps = static_cast<uint32_t>(tv.dims[2]);
	if (exp_start > exp_end || exp_end > total_exps)
		return -EINVAL;

	const uint32_t n_local = exp_end - exp_start;
	if (n_local == 0u) {
		const WeightBundle meta = weight_bundle_from_tensor_view(tv);
		int rc = quant_reg_.validate_bundle(meta, static_cast<uint32_t>(tv.dims[0]),
		                                    static_cast<uint32_t>(tv.dims[1]), true);
		if (rc != 0)
			return rc;
		out.format = meta.format;
		out.type = (meta.ggml_type != GgmlType::Unknown) ? meta.ggml_type : tv.type;
		out.n_planes = meta.n_planes;
		out.bits = meta.bits;
		out.group_size = meta.group_size;
		out.format_flags = meta.format_flags;
		out.format_meta[0] = meta.format_meta[0];
		out.format_meta[1] = meta.format_meta[1];
		out.K = static_cast<uint32_t>(tv.dims[0]);
		out.R = static_cast<uint32_t>(tv.dims[1]);
		out.n_experts = 0u;
		for (uint32_t p = 0u; p < meta.n_planes && p < kMaxWeightPlanes; p++) {
			uint64_t derived_stride = meta.planes[p].expert_stride;
			size_t dummy_off = 0u, dummy_len = 0u;
			if (weight_plane_expert_slice_span(meta.planes[p], tv.dims[1], exp_start,
			                                   0u, derived_stride, dummy_off,
			                                   dummy_len) != 0) {
				free_expert_weight(out);
				return -EINVAL;
			}
			out.plane_dtypes[p] = meta.planes[p].dtype;
			out.plane_layouts[p] = meta.planes[p].layout;
			out.row_bytes[p] = meta.planes[p].row_bytes;
			out.tile_r[p] = meta.planes[p].tile_r;
			out.tile_k[p] = meta.planes[p].tile_k;
			out.expert_stride[p] = derived_stride;
		}
		if (!quant_reg_.supports_expert_weight(out)) {
			free_expert_weight(out);
			return -ENOTSUP;
		}
		return 0;
	}

	WeightBundle wb{};
	int rc = active_store_->materialize_bundle(tv, plane_scratch_, wb, nullptr);
	if (rc != 0)
		return rc;
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
	                                static_cast<uint32_t>(tv.dims[1]), true);
	if (rc != 0)
		return rc;

	out.format = wb.format;
	out.type = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : tv.type;
	out.n_planes = wb.n_planes;
	out.bits = wb.bits;
	out.group_size = wb.group_size;
	out.format_flags = wb.format_flags;
	out.format_meta[0] = wb.format_meta[0];
	out.format_meta[1] = wb.format_meta[1];
	out.K = static_cast<uint32_t>(tv.dims[0]);
	out.R = static_cast<uint32_t>(tv.dims[1]);
	out.n_experts = n_local;

	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		uint64_t exp_stride = 0u;
		size_t byte_off = 0u, slice_bytes = 0u;
		if (!pl.data ||
		    weight_plane_expert_slice_span(pl, tv.dims[1], exp_start, n_local, exp_stride,
		                                   byte_off, slice_bytes) != 0 ||
		    slice_bytes == 0u) {
			free_expert_weight(out);
			return -EINVAL;
		}
		id<MTLBuffer> buf = upload_raw_buf(pl.data + byte_off, slice_bytes);
		if (buf == nil) {
			free_expert_weight(out);
			return -ENOMEM;
		}
		out.bufs[p] = buf;
		out.plane_dtypes[p] = pl.dtype;
		out.plane_layouts[p] = pl.layout;
		out.row_bytes[p] = pl.row_bytes;
		out.plane_bytes[p] = slice_bytes;
		out.tile_r[p] = pl.tile_r;
		out.tile_k[p] = pl.tile_k;
		out.expert_stride[p] = exp_stride;
	}

	if (!quant_reg_.supports_expert_weight(out)) {
		free_expert_weight(out);
		return -ENOTSUP;
	}
	return 0;
}

int MetalBackend::upload_expert_bias_slice(const TensorView *tv, uint32_t exp_start,
                                           uint32_t exp_end, uint32_t rows_per_exp,
                                           id<MTLBuffer> &out_buf)
{
	if (!tv || exp_end <= exp_start || rows_per_exp == 0u)
		return 0;
	if (exp_end > cfg_.n_experts)
		return -EINVAL;
	std::vector<float> tmp;
	int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, tmp);
	if (rc != 0)
		return rc;
	const size_t expected = static_cast<size_t>(cfg_.n_experts) * rows_per_exp;
	if (tmp.size() != expected)
		return -EINVAL;
	const size_t n_local = exp_end - exp_start;
	const size_t off = static_cast<size_t>(exp_start) * rows_per_exp;
	const size_t count = n_local * rows_per_exp;
	id<MTLBuffer> buf = upload_raw_buf(tmp.data() + off, count * sizeof(float));
	if (buf == nil)
		return -ENOMEM;
	out_buf = buf;
	return 0;
}

/*
 * Allocate `n_slots` expert slots for one projection of a cached MoE layer. Per-expert planes
 * (expert_stride > 0) get n_slots * stride bytes filled on demand; shared planes
 * (expert_stride == 0) are uploaded once. The layout is read off expert 0's slice.
 */
int MetalBackend::alloc_expert_cache_slots(const TensorView &tv, uint32_t n_slots,
                                           MetalExpertWeight &out)
{
	free_expert_weight(out);
	if (n_slots == 0u || tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max())
		return -EINVAL;

	WeightBundle wb{};
	int rc = active_store_->materialize_expert_slice(tv, 0u, plane_scratch_, wb, nullptr);
	if (rc != 0)
		return rc;
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
	                                static_cast<uint32_t>(tv.dims[1]), true);
	if (rc != 0)
		return rc;

	out.format = wb.format;
	out.type = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : tv.type;
	out.n_planes = wb.n_planes;
	out.bits = wb.bits;
	out.group_size = wb.group_size;
	out.format_flags = wb.format_flags;
	out.format_meta[0] = wb.format_meta[0];
	out.format_meta[1] = wb.format_meta[1];
	out.K = static_cast<uint32_t>(tv.dims[0]);
	out.R = static_cast<uint32_t>(tv.dims[1]);
	out.n_experts = n_slots;

	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		uint64_t exp_stride = 0u;
		size_t byte_off = 0u, slice_bytes = 0u;
		if (!pl.data ||
		    weight_plane_expert_slice_span(pl, tv.dims[1], 0u, 1u, exp_stride, byte_off,
		                                   slice_bytes) != 0 ||
		    slice_bytes == 0u) {
			free_expert_weight(out);
			return -EINVAL;
		}
		uint64_t buf_bytes = slice_bytes;
		id<MTLBuffer> buf = nil;
		if (exp_stride == 0u) {
			buf = upload_raw_buf(pl.data + byte_off, slice_bytes);
		} else if (__builtin_mul_overflow(static_cast<uint64_t>(n_slots), exp_stride,
		                                  &buf_bytes) ||
		           buf_bytes > std::numeric_limits<size_t>::max()) {
			free_expert_weight(out);
			return -EOVERFLOW;
		} else {
			buf = alloc_zero_buf(static_cast<size_t>(buf_bytes));
		}
		if (buf == nil) {
			free_expert_weight(out);
			return -ENOMEM;
		}
		out.bufs[p] = buf;
		out.plane_dtypes[p] = pl.dtype;
		out.plane_layouts[p] = pl.layout;
		out.row_bytes[p] = pl.row_bytes;
		out.plane_bytes[p] = static_cast<size_t>(buf_bytes);
		out.tile_r[p] = pl.tile_r;
		out.tile_k[p] = pl.tile_k;
		out.expert_stride[p] = exp_stride;
		moe_cache_vram_bytes_ += buf_bytes;
	}

	if (!quant_reg_.supports_expert_weight(out)) {
		free_expert_weight(out);
		return -ENOTSUP;
	}
	return 0;
}

/* [n_slots, rows_per_exp] FP32 bias slots of a cached MoE layer, filled per expert on demand. */
int MetalBackend::alloc_expert_bias_cache(const TensorView &tv, uint32_t rows_per_exp,
                                          uint32_t n_slots, id<MTLBuffer> &out_buf)
{
	if (rows_per_exp == 0u || n_slots == 0u ||
	    tv.nelements() != static_cast<uint64_t>(cfg_.n_experts) * rows_per_exp)
		return -EINVAL;
	if (tv.type != GgmlType::F32 && tv.type != GgmlType::F16 && tv.type != GgmlType::BF16)
		return -ENOTSUP;
	const size_t bytes = static_cast<size_t>(n_slots) * rows_per_exp * sizeof(float);
	id<MTLBuffer> buf = alloc_zero_buf(bytes);
	if (buf == nil)
		return -ENOMEM;
	free_buf(out_buf);
	out_buf = buf;
	moe_cache_vram_bytes_ += bytes;
	return 0;
}

/* Copy expert `global_expert` of one projection into slot `slot` of a cached layer's buffers. */
int MetalBackend::stream_expert_projection(const TensorView &tv, const MetalExpertWeight &ew,
                                           uint32_t global_expert, uint32_t slot, uint64_t &copied)
{
	if (slot >= ew.n_experts)
		return -EINVAL;
	WeightBundle wb{};
	int rc = cached_store_->materialize_expert_slice(tv, global_expert, moe_slice_scratch_, wb,
	                                                 nullptr);
	if (rc != 0)
		return rc;
	if (!wb.materialized || wb.n_planes != ew.n_planes)
		return -EINVAL;
	for (uint32_t p = 0u; p < ew.n_planes; p++) {
		const uint64_t stride = ew.expert_stride[p];
		if (stride == 0u)
			continue; /* shared plane, uploaded once at load */
		const WeightPlane &pl = wb.planes[p];
		uint64_t exp_stride = 0u;
		size_t byte_off = 0u, len = 0u;
		if (!pl.data ||
		    weight_plane_expert_slice_span(pl, tv.dims[1], 0u, 1u, exp_stride, byte_off,
		                                   len) != 0 ||
		    exp_stride != stride || len > stride)
			return -EINVAL;
		std::memcpy(static_cast<uint8_t *>([ew.bufs[p] contents]) +
		                    static_cast<size_t>(slot) * stride,
		            pl.data + byte_off, len);
		copied += len;
	}
	return 0;
}

/* Copy expert `global_expert`'s bias row [rows] (F32/F16/BF16 source) into FP32 slot `slot`. */
int MetalBackend::stream_expert_bias_row(const TensorView &tv, uint32_t global_expert,
                                         uint32_t rows, id<MTLBuffer> dst, uint32_t slot,
                                         uint64_t &copied)
{
	const uint8_t *ptr = nullptr;
	size_t nbytes = 0u;
	int rc = cached_store_->materialize_tensor(tv, moe_bias_scratch_, &ptr, &nbytes, nullptr);
	if (rc != 0 || ptr == nullptr)
		return (rc != 0) ? rc : -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv.type, rows);
	const size_t byte_off = static_cast<size_t>(global_expert) * row_bytes;
	if (row_bytes == 0u || byte_off > nbytes || row_bytes > nbytes - byte_off)
		return -EINVAL;
	float *out = static_cast<float *>([dst contents]) + static_cast<size_t>(slot) * rows;
	if (tv.type == GgmlType::F32)
		std::memcpy(out, ptr + byte_off, row_bytes);
	else if (tv.type == GgmlType::F16 || tv.type == GgmlType::BF16)
		dequantize_row(tv.type, ptr + byte_off, rows, out);
	else
		return -ENOTSUP;
	copied += static_cast<uint64_t>(rows) * sizeof(float);
	return 0;
}

/* Stream every projection and bias row of one upload into the layer's slot buffers. */
int MetalBackend::stream_moe_cached_slot(const MetalLayerWeights &lw, const MoeSlotUpload &up,
                                         uint64_t &copied)
{
	const uint32_t d_ff = cfg_.d_ff_expert;
	int rc = 0;
	if (lw.moe_fused_gate_up) {
		rc = stream_expert_projection(lw.tv_moe_gate_up, lw.ffn_gate_up_exps,
		                              up.global_expert, up.slot_id, copied);
	} else {
		rc = stream_expert_projection(lw.tv_moe_gate, lw.ffn_gate_exps, up.global_expert,
		                              up.slot_id, copied);
		if (rc == 0)
			rc = stream_expert_projection(lw.tv_moe_up, lw.ffn_up_exps,
			                              up.global_expert, up.slot_id, copied);
	}
	if (rc == 0)
		rc = stream_expert_projection(lw.tv_moe_down, lw.ffn_down_exps, up.global_expert,
		                              up.slot_id, copied);
	if (rc == 0 && lw.moe_gate_up_exps_bias != nil)
		rc = stream_expert_bias_row(lw.tv_moe_gate_up_bias, up.global_expert, 2u * d_ff,
		                            lw.moe_gate_up_exps_bias, up.slot_id, copied);
	if (rc == 0 && lw.moe_gate_exps_bias != nil)
		rc = stream_expert_bias_row(lw.tv_moe_gate_bias, up.global_expert, d_ff,
		                            lw.moe_gate_exps_bias, up.slot_id, copied);
	if (rc == 0 && lw.moe_up_exps_bias != nil)
		rc = stream_expert_bias_row(lw.tv_moe_up_bias, up.global_expert, d_ff,
		                            lw.moe_up_exps_bias, up.slot_id, copied);
	if (rc == 0 && lw.moe_down_exps_bias != nil)
		rc = stream_expert_bias_row(lw.tv_moe_down_bias, up.global_expert, cfg_.d_model,
		                            lw.moe_down_exps_bias, up.slot_id, copied);
	return rc;
}

MoeColdLayerViews MetalBackend::make_moe_cold_views(const MetalLayerWeights &lw) const
{
	auto view = [](const TensorView &tv) { return tv.ndims != 0u ? &tv : nullptr; };
	MoeColdLayerViews v{};
	v.gate_up = view(lw.tv_moe_gate_up);
	v.gate = view(lw.tv_moe_gate);
	v.up = view(lw.tv_moe_up);
	v.down = view(lw.tv_moe_down);
	v.gate_up_bias = view(lw.tv_moe_gate_up_bias);
	v.gate_bias = view(lw.tv_moe_gate_bias);
	v.up_bias = view(lw.tv_moe_up_bias);
	v.down_bias = view(lw.tv_moe_down_bias);
	v.d_ff_expert = cfg_.d_ff_expert;
	v.fused_gate_up = lw.moe_fused_gate_up;
	return v;
}

int MetalBackend::ensure_moe_wave_tmp(uint32_t n_tokens)
{
	if (moe_wave_tmp_buf_ != nil && moe_wave_tmp_cap_ >= n_tokens)
		return 0;
	const uint32_t cap = std::max(n_tokens, scratch_tokens_);
	free_buf(moe_wave_tmp_buf_);
	moe_wave_tmp_cap_ = 0u;
	moe_wave_tmp_buf_ =
		alloc_shared_buf(static_cast<size_t>(cap) * cfg_.d_model * sizeof(float));
	if (moe_wave_tmp_buf_ == nil)
		return -ENOMEM;
	moe_wave_tmp_cap_ = cap;
	return 0;
}

/*
 * Routed experts of a cached MoE layer for the tokens whose router output sits in
 * moe_exp_ids_buf_ / moe_exp_weights_buf_ and whose expert input is x_norm_buf_. Plans waves
 * over the slot cache, streams missing experts into slots, runs each wave through the usual
 * MoE kernels against the window [0, slots), and accumulates into out_buf; with the CPU cold
 * tier, misses are evaluated on the host and added to out_buf. Returns fully synchronized,
 * with the original router ids restored for later readers.
 */
int MetalBackend::run_moe_cached_experts(const MetalLayerWeights &lw, uint32_t layer,
                                         uint32_t n_tokens, id<MTLBuffer> out_buf)
{
	int rc = sync();
	if (rc != 0)
		return rc;
	if (!lw.moe_cached || cached_store_ == nullptr || !moe_cache_.layer_cached(layer))
		return -EINVAL;

	const uint32_t top_k = cfg_.n_experts_used;
	const size_t total_tk = static_cast<size_t>(n_tokens) * top_k;
	const size_t elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
	const auto *ids = static_cast<const int32_t *>([moe_exp_ids_buf_ contents]);
	const auto *wts = static_cast<const float *>([moe_exp_weights_buf_ contents]);
	moe_host_ids_.assign(ids, ids + total_tk);
	moe_host_weights_.assign(wts, wts + total_tk);

	rc = moe_cache_.plan_layer_waves(layer, moe_host_ids_.data(), moe_host_weights_.data(),
	                                 n_tokens, top_k,
	                                 /*is_discrete=*/false, moe_wave_plan_);
	if (rc != 0)
		return rc;

	const MoeWavePlan &plan = moe_wave_plan_;
	if (plan.gpu_waves.empty()) {
		std::memset([out_buf contents], 0, elems * sizeof(float));
	} else if (plan.gpu_waves.size() > 1u && (rc = ensure_moe_wave_tmp(n_tokens)) != 0) {
		return rc;
	}

	struct MetalWaveCtx {
		MetalBackend *self = nullptr;
		const MetalLayerWeights *lw = nullptr;
		uint32_t n_tokens = 0u;
		id<MTLBuffer> out_buf = nil;
		size_t total_tk = 0u;
		size_t elems = 0u;
	} wctx{this, &lw, n_tokens, out_buf, total_tk, elems};

	MoeWaveExecOps ops{};
	ops.ctx = &wctx;
	/* Every wave waits via post_wave_sync, so slots and the ids buffer are idle on entry. */
	ops.upload_slot = [](void *vctx, uint32_t, uint32_t slot_id, uint32_t global_expert,
	                     uint64_t *out_copied_bytes) -> int {
		auto *c = static_cast<MetalWaveCtx *>(vctx);
		MoeSlotUpload up{};
		up.global_expert = global_expert;
		up.slot_id = slot_id;
		uint64_t copied = 0u;
		const int u_rc = c->self->stream_moe_cached_slot(*c->lw, up, copied);
		if (out_copied_bytes != nullptr)
			*out_copied_bytes = copied;
		return u_rc;
	};
	ops.run_wave = [](void *vctx, uint32_t, const int32_t *remapped_ids, size_t remapped_count,
	                  bool accumulate) -> int {
		auto *c = static_cast<MetalWaveCtx *>(vctx);
		if (remapped_count != c->total_tk)
			return -EINVAL;
		std::memcpy([c->self->moe_exp_ids_buf_ contents], remapped_ids,
		            remapped_count * sizeof(int32_t));

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [c->self->queue_ commandBuffer];
			id<MTLComputeCommandEncoder> enc =
				(cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil)
				return -ENOMEM;
			c->self->encode_moe_local_experts(enc, *c->lw, c->n_tokens,
			                                  accumulate ? c->self->moe_wave_tmp_buf_
			                                             : c->out_buf);
			if (accumulate)
				c->self->encode_add_residual(enc, c->out_buf,
				                             c->self->moe_wave_tmp_buf_,
				                             static_cast<uint32_t>(c->elems));
			[enc endEncoding];
			c->self->commit_cb(cb);
		}
		return 0;
	};
	ops.post_wave_sync = [](void *vctx, uint32_t) -> int {
		return static_cast<MetalWaveCtx *>(vctx)->self->sync();
	};

	rc = moe_cache_.execute_layer_waves(layer, plan, ops);
	if (rc != 0)
		return rc;

	if (!plan.cpu_cold_entries.empty()) {
		const MoeColdLayerViews views = make_moe_cold_views(lw);
		rc = eval_moe_cold_cpu(*cached_store_, cfg_, views,
		                       static_cast<const float *>([x_norm_buf_ contents]), n_tokens,
		                       plan.cpu_cold_entries.data(), plan.cpu_cold_entries.size(),
		                       static_cast<float *>([out_buf contents]), moe_slice_scratch_,
		                       moe_cpu_act_scratch_);
		if (rc != 0)
			return rc;
	}

	std::memcpy([moe_exp_ids_buf_ contents], moe_host_ids_.data(), total_tk * sizeof(int32_t));
	return 0;
}

int MetalBackend::upload_moe_cached_experts(const MoeWeightManifest &m, MetalLayerWeights &lw,
                                            uint32_t layer_index)
{
	const uint32_t slots = moe_cache_slots_req_;
	int rc = 0;
	if (m.fused_gate_up) {
		if (!m.gate_up_exps)
			return -EINVAL;
		if ((rc = alloc_expert_cache_slots(*m.gate_up_exps, slots, lw.ffn_gate_up_exps)) !=
		    0)
			return rc;
		lw.moe_fused_gate_up = true;
		lw.tv_moe_gate_up = *m.gate_up_exps;
	} else {
		if (!m.gate_exps || !m.up_exps)
			return -EINVAL;
		if ((rc = alloc_expert_cache_slots(*m.gate_exps, slots, lw.ffn_gate_exps)) != 0 ||
		    (rc = alloc_expert_cache_slots(*m.up_exps, slots, lw.ffn_up_exps)) != 0)
			return rc;
		if (lw.ffn_gate_exps.format != lw.ffn_up_exps.format)
			return -ENOTSUP;
		lw.moe_fused_gate_up = false;
		lw.tv_moe_gate = *m.gate_exps;
		lw.tv_moe_up = *m.up_exps;
	}
	if (!m.down_exps ||
	    (rc = alloc_expert_cache_slots(*m.down_exps, slots, lw.ffn_down_exps)) != 0)
		return m.down_exps ? rc : -EINVAL;
	lw.tv_moe_down = *m.down_exps;

	if (m.fused_gate_up && m.gate_up_exps_bias) {
		if ((rc = alloc_expert_bias_cache(*m.gate_up_exps_bias, 2u * m.d_ff_expert, slots,
		                                  lw.moe_gate_up_exps_bias)) != 0)
			return rc;
		lw.tv_moe_gate_up_bias = *m.gate_up_exps_bias;
		has_any_moe_gu_bias_ = true;
	} else {
		if (m.gate_exps_bias) {
			if ((rc = alloc_expert_bias_cache(*m.gate_exps_bias, m.d_ff_expert, slots,
			                                  lw.moe_gate_exps_bias)) != 0)
				return rc;
			lw.tv_moe_gate_bias = *m.gate_exps_bias;
			has_any_moe_gu_bias_ = true;
		}
		if (m.up_exps_bias) {
			if ((rc = alloc_expert_bias_cache(*m.up_exps_bias, m.d_ff_expert, slots,
			                                  lw.moe_up_exps_bias)) != 0)
				return rc;
			lw.tv_moe_up_bias = *m.up_exps_bias;
			has_any_moe_gu_bias_ = true;
		}
	}
	if (m.down_exps_bias) {
		if ((rc = alloc_expert_bias_cache(*m.down_exps_bias, cfg_.d_model, slots,
		                                  lw.moe_down_exps_bias)) != 0)
			return rc;
		lw.tv_moe_down_bias = *m.down_exps_bias;
	}

	if ((rc = moe_cache_.configure_layer(layer_index, m.exp_start, m.exp_end, slots)) != 0)
		return rc;
	lw.moe_cached = true;
	lw.moe_cache_slots = slots;
	return 0;
}

/* True when this layer's routed experts go through the GPU slot cache. */
bool MetalBackend::moe_layer_wants_cache(const MoeWeightManifest &m, bool is_mtp) const
{
	return !is_mtp && moe_cache_slots_req_ > 0u && m.exp_end > m.exp_start &&
	       moe_cache_slots_req_ < m.exp_end - m.exp_start;
}

bool MetalBackend::moe_cache_layer_supported() const
{
	return !cfg_.is_inkling2() && !cfg_.has_mhc() && !cfg_.is_glm5() &&
	       !(cfg_.uses_mla() && cfg_.swiglu_limit > 0.0f);
}

} /* namespace cinder::metal_internal */
