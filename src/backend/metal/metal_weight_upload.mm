/*
 * Cinder: backend/metal/metal_weight_upload.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/metal_residency.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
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

id<MTLBuffer> MetalBackend::alloc_shared_buf(size_t bytes)
{
	if (bytes == 0u)
		bytes = 16u;
	id<MTLBuffer> buf = [device_ newBufferWithLength:static_cast<NSUInteger>(bytes)
						 options:MTLResourceStorageModeShared];
	if (buf != nil)
		rt_.residency().track(buf);
	return buf;
}

id<MTLBuffer> MetalBackend::alloc_zero_buf(size_t bytes)
{
	id<MTLBuffer> b = alloc_shared_buf(bytes);
	if (b != nil && bytes > 0u)
		std::memset([b contents], 0, bytes);
	return b;
}

/* Single-command-buffer staging upload; retained by command encoders rather than MTLResidencySet. */
id<MTLBuffer> MetalBackend::upload_transient_buf(const void *data, size_t bytes)
{
	if (!data || bytes == 0u)
		return nil;
	return [device_ newBufferWithBytes:data
				    length:static_cast<NSUInteger>(bytes)
				   options:MTLResourceStorageModeShared];
}

id<MTLBuffer> MetalBackend::upload_raw_buf(const void *data, size_t bytes)
{
	id<MTLBuffer> buf = upload_transient_buf(data, bytes);
	if (buf != nil)
		rt_.residency().track(buf);
	return buf;
}

int MetalBackend::upload_matrix_bundle(const WeightBundle &wb, GgmlType fallback_type, uint32_t K,
                                       uint32_t R, MetalWeight &out)
{
	free_weight(out);
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes || K == 0u ||
	    R == 0u)
		return -EINVAL;
	int rc = quant_reg_.validate_bundle(wb, K, R, false);
	if (rc != 0)
		return rc;

	out.format = wb.format;
	out.type = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : fallback_type;
	out.n_planes = wb.n_planes;
	out.bits = wb.bits;
	out.group_size = wb.group_size;
	out.format_flags = wb.format_flags;
	out.format_meta[0] = wb.format_meta[0];
	out.format_meta[1] = wb.format_meta[1];
	out.K = K;
	out.R = R;

	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		uint64_t total_bytes = 0u;
		if (!pl.data || weight_plane_byte_span(pl, R, false, total_bytes) != 0 ||
		    total_bytes == 0u || total_bytes > std::numeric_limits<size_t>::max()) {
			free_weight(out);
			return -EINVAL;
		}
		id<MTLBuffer> buf = upload_raw_buf(pl.data, static_cast<size_t>(total_bytes));
		if (buf == nil) {
			free_weight(out);
			return -ENOMEM;
		}
		out.bufs[p] = buf;
		out.plane_dtypes[p] = pl.dtype;
		out.plane_layouts[p] = pl.layout;
		out.row_bytes[p] = pl.row_bytes;
		out.plane_bytes[p] = static_cast<size_t>(total_bytes);
		out.tile_r[p] = pl.tile_r;
		out.tile_k[p] = pl.tile_k;
		out.tile_row_phase[p] = pl.tile_row_phase;
	}

	if (!quant_reg_.supports_weight(out)) {
		free_weight(out);
		return -ENOTSUP;
	}
	return 0;
}

int MetalBackend::upload_matrix_weight(const TensorView &tv, MetalWeight &out)
{
	free_weight(out);
	if (tv.ndims < 2u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max())
		return -EINVAL;

	WeightBundle wb{};
	int rc = active_store_->materialize_bundle(tv, plane_scratch_, wb, nullptr);
	if (rc != 0)
		return rc;
	return upload_matrix_bundle(wb, tv.type, static_cast<uint32_t>(tv.dims[0]),
	                            static_cast<uint32_t>(tv.dims[1]), out);
}

int MetalBackend::upload_planned_row_slices(const WeightBundle &wb, GgmlType fallback_type,
                                            uint32_t K, const uint32_t *rows, uint32_t n_slices,
                                            const std::vector<WeightSlicePlan> &plans,
                                            MetalWeight *const *outs)
{
	auto release_all = [&]() {
		for (uint32_t s = 0u; s < n_slices; s++) {
			if (outs[s])
				free_weight(*outs[s]);
		}
	};
	release_all();
	if (plans.size() != n_slices || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;

	/* Bind and validate every slice before allocating any MTLBuffer. */
	std::vector<WeightBundle> sliced(n_slices);
	for (uint32_t s = 0u; s < n_slices; s++) {
		int rc = bind_weight_slice(wb, plans[s], sliced[s]);
		if (rc != 0)
			return rc;
		if (!sliced[s].materialized || sliced[s].n_planes != wb.n_planes)
			return -EINVAL;
		rc = quant_reg_.validate_bundle(sliced[s], K, rows[s], false);
		if (rc != 0)
			return rc;
		for (uint32_t p = 0u; p < sliced[s].n_planes; p++) {
			const WeightPlane &pl = sliced[s].planes[p];
			const PlaneSliceSpan &sp = plans[s].spans[p];
			if (!pl.data || sp.byte_len == 0u)
				return -EINVAL;
		}
	}

	for (uint32_t s = 0u; s < n_slices; s++) {
		MetalWeight &dst = *outs[s];
		const WeightBundle &sb = sliced[s];
		dst.format = sb.format;
		dst.type = (sb.ggml_type != GgmlType::Unknown) ? sb.ggml_type : fallback_type;
		dst.n_planes = sb.n_planes;
		dst.bits = sb.bits;
		dst.group_size = sb.group_size;
		dst.format_flags = sb.format_flags;
		dst.format_meta[0] = sb.format_meta[0];
		dst.format_meta[1] = sb.format_meta[1];
		dst.K = K;
		dst.R = rows[s];
	}

	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		id<MTLBuffer> shared_in = nil;
		uint8_t shared_src_plane = 0u;
		size_t shared_off = 0u;
		size_t shared_bytes = 0u;
		for (uint32_t s = 0u; s < n_slices; s++) {
			const WeightPlane &pl = sliced[s].planes[p];
			const PlaneSliceSpan &sp = plans[s].spans[p];
			id<MTLBuffer> buf = nil;
			if (pl.layout == PlaneLayout::InputVec && shared_in != nil &&
			    sp.src_plane == shared_src_plane && sp.byte_off == shared_off &&
			    sp.byte_len == shared_bytes) {
				/* Share auxiliary input vector (e.g., EXL3 suh [K]) with balanced retain. */
				buf = [shared_in retain];
				rt_.residency().track(buf);
			} else {
				buf = upload_raw_buf(pl.data, sp.byte_len);
				if (buf == nil) {
					release_all();
					return -ENOMEM;
				}
				if (s == 0u && pl.layout == PlaneLayout::InputVec) {
					shared_in = buf;
					shared_src_plane = sp.src_plane;
					shared_off = sp.byte_off;
					shared_bytes = sp.byte_len;
				}
			}
			MetalWeight &dst = *outs[s];
			dst.bufs[p] = buf;
			dst.plane_dtypes[p] = pl.dtype;
			dst.plane_layouts[p] = pl.layout;
			dst.row_bytes[p] = pl.row_bytes;
			dst.plane_bytes[p] = sp.byte_len;
			dst.tile_r[p] = pl.tile_r;
			dst.tile_k[p] = pl.tile_k;
			dst.tile_row_phase[p] = pl.tile_row_phase;
		}
	}

	for (uint32_t s = 0u; s < n_slices; s++) {
		if (!quant_reg_.supports_weight(*outs[s])) {
			release_all();
			return -ENOTSUP;
		}
	}
	return 0;
}

/*
 * Materializes a [K, R] matrix bundle once, plans row slices via plan_nway_row_split(),
 * and binds/uploads slices sharing PlaneLayout::InputVec buffers across slices.
 */
int MetalBackend::upload_matrix_row_ranges(const TensorView &tv, const uint32_t *rows,
                                           uint32_t n_slices, MetalWeight *const *outs,
                                           uint64_t start_row, SlicePlanStatus *out_plan_status)
{
	if (out_plan_status)
		*out_plan_status = SlicePlanStatus::HardError;
	if (n_slices == 0u || !rows || !outs)
		return -EINVAL;
	for (uint32_t s = 0u; s < n_slices; s++) {
		if (outs[s])
			free_weight(*outs[s]);
	}
	if (tv.ndims < 2u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	uint64_t total_rows = 0u;
	for (uint32_t s = 0u; s < n_slices; s++) {
		if (!outs[s] || rows[s] == 0u)
			return -EINVAL;
		if (start_row > tv.dims[1] || total_rows > tv.dims[1] - start_row ||
		    rows[s] > tv.dims[1] - start_row - total_rows)
			return -EINVAL;
		total_rows += rows[s];
	}

	WeightBundle wb{};
	int rc = active_store_->materialize_bundle(tv, plane_scratch_, wb, nullptr);
	if (rc != 0)
		return rc;
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	const uint32_t K = static_cast<uint32_t>(tv.dims[0]);
	const uint32_t R = static_cast<uint32_t>(tv.dims[1]);
	rc = quant_reg_.validate_bundle(wb, K, R, false);
	if (rc != 0)
		return rc;

	std::vector<WeightSlicePlan> plans;
	int plan_err = 0;
	const SlicePlanStatus status =
		plan_nway_row_split(wb, K, R, start_row, rows, n_slices, plans, &plan_err);
	if (out_plan_status)
		*out_plan_status = status;
	if (status == SlicePlanStatus::Unsliceable)
		return -ENOTSUP;
	if (status == SlicePlanStatus::HardError)
		return (plan_err != 0) ? plan_err : -EINVAL;

	rc = upload_planned_row_slices(wb, tv.type, K, rows, n_slices, plans, outs);
	if (rc != 0 && out_plan_status)
		*out_plan_status = SlicePlanStatus::HardError;
	return rc;
}

int MetalBackend::upload_matrix_split_rows(const TensorView &tv, uint32_t rows_a, uint32_t rows_b,
                                           MetalWeight &out_a, MetalWeight &out_b)
{
	const uint32_t rows[2] = {rows_a, rows_b};
	MetalWeight *const outs[2] = {&out_a, &out_b};
	return upload_matrix_row_ranges(tv, rows, 2u, outs);
}

int MetalBackend::upload_matrix_split_or_fused(const TensorView &tv, uint32_t rows_a,
                                               uint32_t rows_b, MetalWeight &out_a,
                                               MetalWeight &out_b, MetalWeight &out_fused,
                                               bool &has_fused)
{
	has_fused = false;
	free_weight(out_a);
	free_weight(out_b);
	free_weight(out_fused);
	if (tv.ndims < 2u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max() || rows_a == 0u || rows_b == 0u)
		return -EINVAL;
	const uint64_t total_rows = static_cast<uint64_t>(rows_a) + static_cast<uint64_t>(rows_b);
	if (tv.dims[1] != total_rows || total_rows > std::numeric_limits<uint32_t>::max())
		return -EINVAL;

	WeightBundle wb{};
	int rc = active_store_->materialize_bundle(tv, plane_scratch_, wb, nullptr);
	if (rc != 0)
		return rc;
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	const uint32_t K = static_cast<uint32_t>(tv.dims[0]);
	const uint32_t R = static_cast<uint32_t>(tv.dims[1]);
	rc = quant_reg_.validate_bundle(wb, K, R, false);
	if (rc != 0)
		return rc;

	const uint32_t rows[2] = {rows_a, rows_b};
	std::vector<WeightSlicePlan> plans;
	int plan_err = 0;
	const SlicePlanStatus status =
		plan_nway_row_split(wb, K, R, 0u, rows, 2u, plans, &plan_err);
	if (status == SlicePlanStatus::HardError)
		return (plan_err != 0) ? plan_err : -EINVAL;
	if (status == SlicePlanStatus::Ready) {
		MetalWeight *const outs[2] = {&out_a, &out_b};
		return upload_planned_row_slices(wb, tv.type, K, rows, 2u, plans, outs);
	}

	rc = upload_matrix_bundle(wb, tv.type, K, R, out_fused);
	if (rc != 0)
		return rc;
	has_fused = true;
	fused_pair_max_dim_ =
		std::max<uint32_t>(fused_pair_max_dim_, static_cast<uint32_t>(total_rows));
	return 0;
}

/* Splits a fused [d_model, q_dim + 2 * kv_dim] QKV projection (and its bias) into the separate q / k / v weights. */
int MetalBackend::upload_fused_qkv(const FullAttnWeightManifest &a, MetalLayerWeights &lw,
                                   SlicePlanStatus *out_plan_status)
{
	if (out_plan_status)
		*out_plan_status = SlicePlanStatus::HardError;
	const uint32_t q_rows = cfg_.n_heads * lw.head_dim;
	const uint32_t kv_rows = lw.n_kv_heads * lw.head_dim;
	if (a.qkv->ndims < 2u || a.qkv->dims[1] != static_cast<uint64_t>(q_rows) + 2u * kv_rows)
		return -EINVAL;

	const uint32_t rows[3] = {q_rows, kv_rows, kv_rows};
	MetalWeight *const outs[3] = {&lw.attn_q, &lw.attn_k, &lw.attn_v};
	int rc = upload_matrix_row_ranges(*a.qkv, rows, 3u, outs, 0u, out_plan_status);
	if (rc != 0 || !a.qkv_bias)
		return rc;

	std::vector<float> bias;
	rc = load_tensor_f32_from_store(active_store_, a.qkv_bias, upload_scratch_, bias);
	if (rc != 0)
		return rc;
	if (bias.size() != static_cast<size_t>(q_rows) + 2u * kv_rows)
		return -EINVAL;
	lw.attn_q_bias = upload_raw_buf(bias.data(), static_cast<size_t>(q_rows) * sizeof(float));
	lw.attn_k_bias =
		upload_raw_buf(bias.data() + q_rows, static_cast<size_t>(kv_rows) * sizeof(float));
	lw.attn_v_bias = upload_raw_buf(bias.data() + q_rows + kv_rows,
	                                static_cast<size_t>(kv_rows) * sizeof(float));
	return (lw.attn_q_bias && lw.attn_k_bias && lw.attn_v_bias) ? 0 : -ENOMEM;
}

int MetalBackend::upload_encoder_norms(const LayerWeightManifest &m, MetalLayerWeights &lw)
{
	struct Item {
		const TensorView *tv;
		id<MTLBuffer> *dst;
	};
	const Item items[] = {
		{m.attn_norm_bias, &lw.attn_norm_b},
		{m.ffn_norm_bias, &lw.ffn_norm_b},
		{m.attn_post_norm, &lw.attn_post_norm_w},
		{m.attn_post_norm_bias, &lw.attn_post_norm_b},
		{m.ffn_post_norm, &lw.ffn_post_norm_w},
		{m.ffn_post_norm_bias, &lw.ffn_post_norm_b},
	};
	for (const Item &it : items) {
		if (!it.tv)
			continue;
		int rc = upload_f32_tensor(it.tv, cfg_.d_model, *it.dst);
		if (rc != 0)
			return rc;
	}
	return 0;
}

int MetalBackend::upload_f32_tensor(const TensorView *tv, size_t expected_elems,
                                    id<MTLBuffer> &out_buf)
{
	std::vector<float> tmp;
	int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, tmp);
	if (rc != 0)
		return rc;
	if (expected_elems > 0u && tmp.size() != expected_elems)
		return -EINVAL;
	id<MTLBuffer> buf = upload_raw_buf(tmp.data(), tmp.size() * sizeof(float));
	if (buf == nil)
		return -ENOMEM;
	out_buf = buf;
	return 0;
}

void MetalBackend::free_buf(id<MTLBuffer> &buf)
{
	rt_.residency().untrack(buf);
	metal_internal::release_buf(buf);
}

void MetalBackend::free_weight(MetalWeight &w)
{
	rt_.residency().untrack_weight(w);
	w.release();
}

void MetalBackend::free_expert_weight(MetalExpertWeight &w)
{
	rt_.residency().untrack_expert_weight(w);
	w.release();
}

void MetalBackend::release_buf(id<MTLBuffer> &buf)
{
	free_buf(buf);
}

void MetalBackend::release_weight(MetalWeight &w)
{
	free_weight(w);
}

void MetalBackend::release_expert_weight(MetalExpertWeight &w)
{
	free_expert_weight(w);
}

void MetalBackend::release_mhc_weights(MetalMhcWeights &m)
{
	release_buf(m.norm_w);
	release_weight(m.down_inject);
	release_weight(m.down);
	release_weight(m.up);
	release_weight(m.inject);
	m.low_rank = 0u;
	m.is_fused = false;
	m.valid = false;
}

void MetalBackend::release_glm5_hc(MetalGlm5Hc &h)
{
	release_buf(h.fn);
	release_buf(h.base);
	h.valid = false;
}

void MetalBackend::release_layer_weights(MetalLayerWeights &lw)
{
	release_buf(lw.attn_norm_w);
	release_buf(lw.ffn_norm_w);
	release_mhc_weights(lw.hc_attn);
	release_mhc_weights(lw.hc_ffn);

	release_weight(lw.attn_q);
	release_weight(lw.attn_k);
	release_weight(lw.attn_v);
	release_weight(lw.attn_output);
	release_buf(lw.attn_q_bias);
	release_buf(lw.attn_k_bias);
	release_buf(lw.attn_v_bias);
	release_buf(lw.attn_output_bias);
	release_weight(lw.attn_qkv_full);
	release_buf(lw.attn_qkv_bias);
	lw.has_fused_qkv = false;
	lw.split_fused_qkv = false;
	release_buf(lw.attn_q_norm_w);
	release_buf(lw.attn_k_norm_w);
	release_buf(lw.attn_sinks);
	lw.has_output_gate = false;
	lw.use_rope = true;
	lw.use_weightless_qk_norm = false;
	lw.use_attn_temp = false;
	lw.n_kv_heads = 0u;
	lw.head_dim = 0u;
	lw.kv_source_layer = -1;
	lw.k_eq_v = false;
	lw.has_v_norm_weightless = false;

	release_weight(lw.idx_q);
	release_weight(lw.idx_k);
	release_weight(lw.idx_qk);
	release_buf(lw.idx_q_norm_w);
	release_buf(lw.idx_k_norm_w);
	lw.has_qsa = false;
	lw.has_fused_idx_qk = false;
	lw.qsa_kpool = 0u;
	release_weight(lw.attn_qkv);
	release_weight(lw.attn_gate);
	release_weight(lw.attn_qkvz);
	release_weight(lw.ssm_alpha);
	release_weight(lw.ssm_beta);
	release_weight(lw.ssm_ba);
	lw.has_fused_qkvz = false;
	lw.has_fused_ba = false;
	release_weight(lw.ssm_out);
	release_buf(lw.ssm_dt_bias);
	release_buf(lw.ssm_a);
	release_buf(lw.ssm_conv1d_w);
	release_buf(lw.ssm_norm_w);
	release_weight(lw.ssm_in);
	release_buf(lw.ssm_in_bias);
	release_buf(lw.ssm_conv1d_bias);
	release_buf(lw.ssm_out_bias);
	release_buf(lw.ssm_d);
	release_weight(lw.moe_latent_down);
	release_weight(lw.moe_latent_up);
	release_buf(lw.moe_latent_down_bias);
	release_buf(lw.moe_latent_up_bias);
	lw.moe_non_gated = false;
	lw.shared_non_gated = false;
	lw.moe_latent_dim = 0u;

	release_weight(lw.ple_key);
	release_weight(lw.ple_value);
	release_buf(lw.ple_key_norm_w);
	release_buf(lw.ple_hidden_norm_w);
	release_buf(lw.ple_conv_norm_w);
	release_buf(lw.ple_conv1d_w);
	lw.has_ple = false;

	release_weight(lw.ffn_gate);
	release_weight(lw.ffn_up);
	release_weight(lw.ffn_down);
	release_buf(lw.attn_norm_b);
	release_buf(lw.ffn_norm_b);
	release_buf(lw.attn_post_norm_w);
	release_buf(lw.attn_post_norm_b);
	release_buf(lw.ffn_post_norm_w);
	release_buf(lw.ffn_post_norm_b);
	release_weight(lw.ffn_gate_up);
	release_buf(lw.ffn_gate_up_bias);
	release_buf(lw.ffn_gate_bias);
	release_buf(lw.ffn_up_bias);
	release_buf(lw.ffn_down_bias);
	lw.has_ffn_gate_up = false;

	release_weight(lw.ffn_gate_inp);
	release_expert_weight(lw.ffn_gate_exps);
	release_expert_weight(lw.ffn_up_exps);
	release_expert_weight(lw.ffn_gate_up_exps);
	release_expert_weight(lw.ffn_down_exps);

	release_buf(lw.ffn_gate_inp_shexp);
	release_weight(lw.ffn_gate_shexp);
	release_weight(lw.ffn_up_shexp);
	release_weight(lw.ffn_gate_up_shexp);
	lw.has_fused_shexp_gu = false;
	release_weight(lw.ffn_down_shexp);

	release_weight(lw.mla.q);
	release_weight(lw.mla.q_a);
	release_weight(lw.mla.q_b);
	release_weight(lw.mla.kv_a);
	release_buf(lw.mla.q_bias);
	release_buf(lw.mla.q_a_bias);
	release_buf(lw.mla.kv_a_bias);
	release_buf(lw.mla.q_a_norm_w);
	release_buf(lw.mla.kv_a_norm_w);
	release_buf(lw.mla.w_kvb);
	lw.mla.present = false;
	lw.mla.has_q_lora = false;
	release_buf(lw.moe_router_bias);
	release_buf(lw.moe_gate_up_exps_bias);
	release_buf(lw.moe_gate_exps_bias);
	release_buf(lw.moe_up_exps_bias);
	release_buf(lw.moe_down_exps_bias);
	lw.moe_cached = false;
	lw.moe_cache_slots = 0u;
	release_buf(lw.moe_gate_f16);
	release_buf(lw.moe_up_f16);
	release_buf(lw.moe_router_scale);
	release_buf(lw.moe_per_expert_scale);
	release_buf(lw.ffn_pre_norm_2_w);
	release_buf(lw.ffn_post_norm_1_w);
	release_buf(lw.ffn_post_norm_2_w);
	release_weight(lw.gemma4_ple_inp_gate);
	release_weight(lw.gemma4_ple_proj);
	release_buf(lw.gemma4_ple_post_norm_w);
	lw.has_gemma4_ple = false;
	lw.layer_output_scale = 1.0f;
	release_buf(lw.altup_correct_coef);
	release_buf(lw.altup_predict_coef);
	release_buf(lw.altup_correct_scale);
	release_buf(lw.altup_router_norm_w);
	release_weight(lw.altup_router);
	lw.has_altup = false;
	release_weight(lw.laurel_l);
	release_weight(lw.laurel_r);
	release_buf(lw.laurel_post_norm_w);
	lw.has_laurel = false;
	lw.ffn_sparsity_std_mul = -std::numeric_limits<float>::infinity();

	release_glm5_hc(lw.glm5_hc_attn);
	release_glm5_hc(lw.glm5_hc_ffn);
	release_weight(lw.kda.f_a);
	release_weight(lw.kda.f_b);
	release_weight(lw.kda.g_a);
	release_weight(lw.kda.g_b);
	release_weight(lw.kda.b);
	release_buf(lw.kda.conv_w);
	release_buf(lw.kda.a_log);
	release_buf(lw.kda.dt_bias);
	release_buf(lw.kda.o_norm_w);
	lw.kda.present = false;
	release_weight(lw.dsa.wq_b);
	release_weight(lw.dsa.wk);
	release_weight(lw.dsa.weights_proj);
	release_weight(lw.dsa.pool_gate);
	release_buf(lw.dsa.k_norm_w);
	release_buf(lw.dsa.k_norm_b);
	release_buf(lw.dsa.ape);
	lw.dsa.present = false;
}

} /* namespace cinder::metal_internal */
