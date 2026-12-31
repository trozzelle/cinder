/*
 * Cinder: backend/hip/hip_weight_moe_upload.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/backend_hip.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "base/log.h"
#include "core/model_config.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include "backend/common/moe_expert_cache.h"
#include "formats/model_store.h"

namespace cinder::hip_internal
{

int HipBackend::upload_expert_slice(const TensorView &tv, uint32_t exp_start, uint32_t exp_end,
                                    HipExpertWeight &out)
{
	if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[2] > std::numeric_limits<uint32_t>::max() || exp_start > exp_end ||
	    exp_end > tv.dims[2])
		return -EINVAL;

	const uint32_t n_local = exp_end - exp_start;
	if (n_local == 0u) {
		HipExpertWeight tmp{};
		const int rc =
			derive_hip_empty_expert_slice(quant_registry_, tv, exp_start, exp_end, tmp);
		if (rc != 0)
			return rc;
		release_expert_weight(out);
		out = tmp;
		return 0;
	}

	WeightBundle wb{};
	int rc = materialize_weight_bundle(tv, wb);
	if (rc != 0)
		return rc;
	rc = quant_registry_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
	                                     static_cast<uint32_t>(tv.dims[1]), true);
	if (rc != 0)
		return rc;
	rc = quant_registry_.prepare_format(wb.format);
	if (rc != 0)
		return rc;

	uint64_t exp_strides[kMaxWeightPlanes]{};
	size_t slice_offs[kMaxWeightPlanes]{};
	size_t slice_bytes[kMaxWeightPlanes]{};
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		if (!pl.data ||
		    weight_plane_expert_slice_span(pl, tv.dims[1], exp_start, n_local,
		                                   exp_strides[p], slice_offs[p],
		                                   slice_bytes[p]) != 0 ||
		    slice_bytes[p] == 0u)
			return -EINVAL;
	}

	HipExpertWeight tmp{};
	tmp.format = wb.format;
	tmp.type = wb.ggml_type;
	tmp.n_planes = wb.n_planes;
	tmp.bits = wb.bits;
	tmp.group_size = wb.group_size;
	tmp.format_flags = wb.format_flags;
	tmp.format_meta[0] = wb.format_meta[0];
	tmp.format_meta[1] = wb.format_meta[1];
	tmp.K = static_cast<uint32_t>(tv.dims[0]);
	tmp.R = static_cast<uint32_t>(tv.dims[1]);
	tmp.n_local = n_local;

	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		tmp.plane_dtypes[p] = wb.planes[p].dtype;
		tmp.plane_layouts[p] = wb.planes[p].layout;
		tmp.row_bytes[p] = wb.planes[p].row_bytes;
		tmp.plane_bytes[p] = slice_bytes[p];
		tmp.tile_r[p] = wb.planes[p].tile_r;
		tmp.tile_k[p] = wb.planes[p].tile_k;
		tmp.expert_stride[p] = exp_strides[p];
		rc = upload_raw_dev_rc(wb.planes[p].data + slice_offs[p], slice_bytes[p],
		                       tmp.bufs[p]);
		if (rc != 0) {
			release_expert_weight(tmp);
			return rc;
		}
	}

	release_expert_weight(out);
	out = tmp;
	return 0;
}
int HipBackend::upload_expert_bias_slice(const TensorView *tv, uint32_t d_out, uint32_t exp_start,
                                         uint32_t exp_end, void *&out_buf)
{
	if (!tv || exp_end <= exp_start)
		return 0;
	std::vector<float> tmp;
	int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, tmp);
	if (rc != 0)
		return rc;
	const size_t n_exp = static_cast<size_t>(cfg_.n_experts);
	if (d_out == 0u || n_exp == 0u || exp_end > cfg_.n_experts ||
	    tmp.size() != n_exp * static_cast<size_t>(d_out))
		return -EINVAL;
	const size_t n_local = exp_end - exp_start;
	const size_t off = static_cast<size_t>(exp_start) * static_cast<size_t>(d_out);
	const size_t nbytes = n_local * static_cast<size_t>(d_out) * sizeof(float);
	void *buf = nullptr;
	rc = upload_raw_dev_rc(tmp.data() + off, nbytes, buf);
	if (rc != 0)
		return rc;
	out_buf = buf;
	return 0;
}
/*
 * Allocates the S-slot device window of one expert tensor for the slot cache without copying expert bytes: the
 * per-expert planes get S * stride bytes of plain device memory (no pinned or imported host pages), and shared
 * planes (expert_stride == 0) upload once. Layout, validation and the single-expert stride come from expert
 * `exp_start` as the store materializes it, which is exactly what stream_moe_expert_to_slot copies later.
 */
int HipBackend::alloc_expert_cache_slots(const TensorView &tv, uint32_t exp_start, uint32_t exp_end,
                                         uint32_t slots, HipExpertWeight &out, uint64_t &vram_bytes)
{
	if (!active_store_ || slots == 0u || tv.ndims < 3u || tv.dims[0] == 0u ||
	    tv.dims[1] == 0u || tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max() || exp_end <= exp_start ||
	    exp_end > tv.dims[2])
		return -EINVAL;

	WeightBundle wb{};
	std::string err;
	int rc = active_store_->materialize_expert_slice(tv, exp_start, plane_scratch_, wb, &err);
	if (rc != 0) {
		CINDER_LOG_ERROR(log_component(), "expert slice layout for '%s' failed: %s",
		                 tv.name.c_str(), err.c_str());
		return rc;
	}
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	rc = quant_registry_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
	                                     static_cast<uint32_t>(tv.dims[1]), true);
	if (rc != 0)
		return rc;
	rc = quant_registry_.prepare_format(wb.format);
	if (rc != 0)
		return rc;

	HipExpertWeight tmp{};
	tmp.format = wb.format;
	tmp.type = wb.ggml_type;
	tmp.n_planes = wb.n_planes;
	tmp.bits = wb.bits;
	tmp.group_size = wb.group_size;
	tmp.format_flags = wb.format_flags;
	tmp.format_meta[0] = wb.format_meta[0];
	tmp.format_meta[1] = wb.format_meta[1];
	tmp.K = static_cast<uint32_t>(tv.dims[0]);
	tmp.R = static_cast<uint32_t>(tv.dims[1]);
	tmp.n_local = slots;

	uint64_t added = 0u;
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		uint64_t stride = 0u;
		size_t off = 0u;
		size_t len = 0u;
		if (!pl.data ||
		    weight_plane_expert_slice_span(pl, tv.dims[1], 0u, 1u, stride, off, len) != 0 ||
		    len == 0u) {
			release_expert_weight(tmp);
			return -EINVAL;
		}
		tmp.plane_dtypes[p] = pl.dtype;
		tmp.plane_layouts[p] = pl.layout;
		tmp.row_bytes[p] = pl.row_bytes;
		tmp.tile_r[p] = pl.tile_r;
		tmp.tile_k[p] = pl.tile_k;
		tmp.expert_stride[p] = stride;
		if (stride == 0u) {
			/* One plane shared by every expert (e.g. a per-tensor scale): resident once. */
			tmp.plane_bytes[p] = len;
			rc = upload_raw_dev_rc(pl.data + off, len, tmp.bufs[p]);
			if (rc != 0) {
				release_expert_weight(tmp);
				return rc;
			}
			added += len;
			continue;
		}
		const uint64_t bytes = static_cast<uint64_t>(slots) * stride;
		if (stride != len || bytes / slots != stride ||
		    bytes > std::numeric_limits<size_t>::max()) {
			release_expert_weight(tmp);
			return -EINVAL;
		}
		tmp.plane_bytes[p] = static_cast<size_t>(bytes);
		tmp.bufs[p] = alloc_dev(static_cast<size_t>(bytes));
		if (!tmp.bufs[p]) {
			release_expert_weight(tmp);
			return -ENOMEM;
		}
		added += bytes;
	}

	release_expert_weight(out);
	out = tmp;
	vram_bytes += added;
	return 0;
}
/* S-slot FP32 device window of one per-expert bias tensor [d_out, n_experts]. */
int HipBackend::alloc_expert_bias_slots(const TensorView *tv, uint32_t d_out, uint32_t exp_end,
                                        uint32_t slots, void *&out_buf, uint64_t &vram_bytes)
{
	if (!tv)
		return 0;
	if (d_out == 0u || slots == 0u || tv->ndims < 2u || tv->dims[0] != d_out ||
	    tv->dims[1] < exp_end ||
	    (tv->type != GgmlType::F32 && tv->type != GgmlType::F16 && tv->type != GgmlType::BF16))
		return -EINVAL;
	const size_t bytes = static_cast<size_t>(slots) * d_out * sizeof(float);
	void *buf = alloc_dev(bytes);
	if (!buf)
		return -ENOMEM;
	free_dev(out_buf);
	out_buf = buf;
	vram_bytes += bytes;
	return 0;
}
int HipBackend::upload_moe_weights(const MoeWeightManifest &m, HipLayerWeights &lw)
{
	lw.is_moe = true;
	lw.exp_start = m.exp_start;
	lw.exp_end = m.exp_end;
	lw.moe_d_ff_expert = m.d_ff_expert;

	int rc = 0;
	if (m.router && (rc = upload_matrix_weight(*m.router, lw.ffn_gate_inp)) != 0)
		return rc;
	if (m.router_bias &&
	    (rc = upload_f32_tensor(m.router_bias, cfg_.n_experts, lw.moe_router_bias)) != 0)
		return rc;
	if (m.router_scale &&
	    (rc = upload_f32_tensor(m.router_scale, cfg_.d_model, lw.moe_router_scale)) != 0)
		return rc;
	if (m.per_expert_scale && (rc = upload_f32_tensor(m.per_expert_scale, cfg_.n_experts,
	                                                  lw.moe_per_expert_scale)) != 0)
		return rc;
	if (m.ffn_pre_norm_2 &&
	    (rc = upload_f32_tensor(m.ffn_pre_norm_2, cfg_.d_model, lw.ffn_pre_norm_2_w)) != 0)
		return rc;
	if (m.ffn_post_norm_1 &&
	    (rc = upload_f32_tensor(m.ffn_post_norm_1, cfg_.d_model, lw.ffn_post_norm_1_w)) != 0)
		return rc;
	if (m.ffn_post_norm_2 &&
	    (rc = upload_f32_tensor(m.ffn_post_norm_2, cfg_.d_model, lw.ffn_post_norm_2_w)) != 0)
		return rc;

	const uint32_t d_in = (m.latent_dim > 0u) ? m.latent_dim : cfg_.d_model;
	/* ExpertSlice::cache_slots: the MTP layer always stays fully resident (it is not part of the cached layer range). */
	const uint32_t n_local = (m.exp_end > m.exp_start) ? (m.exp_end - m.exp_start) : 0u;
	const uint32_t slots = moe_slice_.cache_slots;
	const bool cached = !uploading_mtp_layer_ && slots > 0u && slots < n_local;
	if (cached && (cfg_.is_inkling2() || m.non_gated || m.latent_dim > 0u))
		return -ENOTSUP; /* HIP slot cache does not support Inkling 2 SiTU or non-gated/latent MoE */
	if (m.latent_dim > 0u) {
		if (!m.latent_down || !m.latent_up)
			return -EINVAL;
		lw.moe_latent_dim = m.latent_dim;
		if ((rc = upload_matrix_weight(*m.latent_down, lw.moe_latent_down)) != 0 ||
		    (rc = upload_matrix_weight(*m.latent_up, lw.moe_latent_up)) != 0)
			return rc;
		if (m.latent_down_bias && (rc = upload_f32_tensor(m.latent_down_bias, m.latent_dim,
		                                                  lw.moe_latent_down_bias)) != 0)
			return rc;
		/* An experts_only worker serves the bare up projection; the primary adds the bias once. */
		if (!experts_only_ && m.latent_up_bias &&
		    (rc = upload_f32_tensor(m.latent_up_bias, cfg_.d_model,
		                            lw.moe_latent_up_bias)) != 0)
			return rc;
	}
	uint64_t cache_bytes = 0u;
	const auto place_experts = [&](const TensorView &tv, HipExpertWeight &out) {
		return cached ? alloc_expert_cache_slots(tv, m.exp_start, m.exp_end, slots, out,
		                                         cache_bytes)
		              : upload_expert_slice(tv, m.exp_start, m.exp_end, out);
	};
	const auto place_bias = [&](const TensorView *tv, uint32_t d_out, void *&out) {
		return cached ? alloc_expert_bias_slots(tv, d_out, m.exp_end, slots, out,
		                                        cache_bytes)
		              : upload_expert_bias_slice(tv, d_out, m.exp_start, m.exp_end, out);
	};

	if (m.non_gated) {
		if ((rc = upload_expert_slice(*m.up_exps, m.exp_start, m.exp_end,
		                              lw.ffn_up_exps)) != 0)
			return rc;
		lw.moe_non_gated = true;
		lw.moe_fused_gate_up = false;
		if (m.up_exps_bias &&
		    (rc = upload_expert_bias_slice(m.up_exps_bias, m.d_ff_expert, m.exp_start,
		                                   m.exp_end, lw.moe_up_exps_bias)) != 0)
			return rc;
	} else if (m.fused_gate_up) {
		if ((rc = place_experts(*m.gate_up_exps, lw.ffn_gate_up_exps)) != 0)
			return rc;
		lw.moe_fused_gate_up = true;
		if (m.gate_up_exps_bias && (rc = place_bias(m.gate_up_exps_bias, 2u * m.d_ff_expert,
		                                            lw.moe_gate_up_exps_bias)) != 0)
			return rc;
	} else {
		if ((rc = place_experts(*m.gate_exps, lw.ffn_gate_exps)) != 0 ||
		    (rc = place_experts(*m.up_exps, lw.ffn_up_exps)) != 0)
			return rc;
		if (m.exp_end > m.exp_start && lw.ffn_gate_exps.format != lw.ffn_up_exps.format)
			return -ENOTSUP;
		lw.moe_fused_gate_up = false;
		if (m.gate_exps_bias &&
		    (rc = place_bias(m.gate_exps_bias, m.d_ff_expert, lw.moe_gate_exps_bias)) != 0)
			return rc;
		if (m.up_exps_bias &&
		    (rc = place_bias(m.up_exps_bias, m.d_ff_expert, lw.moe_up_exps_bias)) != 0)
			return rc;
	}
	if ((rc = place_experts(*m.down_exps, lw.ffn_down_exps)) != 0)
		return rc;
	if (m.down_exps_bias &&
	    (rc = place_bias(m.down_exps_bias, d_in, lw.moe_down_exps_bias)) != 0)
		return rc;

	if (cached) {
		rc = moe_cache_.configure_layer(lw.layer_index, m.exp_start, m.exp_end, slots);
		if (rc != 0)
			return rc;
		cached_store_ = active_store_;
		moe_cache_vram_bytes_ += cache_bytes;
		moe_cache_.set_vram_bytes(moe_cache_vram_bytes_);
		lw.moe_cached = true;
		lw.moe_cache_slots = slots;
		if (m.fused_gate_up) {
			lw.tv_moe_gate_up = *m.gate_up_exps;
		} else {
			lw.tv_moe_gate = *m.gate_exps;
			lw.tv_moe_up = *m.up_exps;
		}
		lw.tv_moe_down = *m.down_exps;
		if (m.gate_up_exps_bias) {
			lw.tv_moe_gate_up_bias = *m.gate_up_exps_bias;
			lw.has_tv_moe_gate_up_bias = true;
		}
		if (m.gate_exps_bias) {
			lw.tv_moe_gate_bias = *m.gate_exps_bias;
			lw.has_tv_moe_gate_bias = true;
		}
		if (m.up_exps_bias) {
			lw.tv_moe_up_bias = *m.up_exps_bias;
			lw.has_tv_moe_up_bias = true;
		}
		if (m.down_exps_bias) {
			lw.tv_moe_down_bias = *m.down_exps_bias;
			lw.has_tv_moe_down_bias = true;
		}
		/* The registry kernels index the slot window; the real expert range stays with moe_cache_. */
		lw.exp_start = 0u;
		lw.exp_end = slots;
	}

	if (m.has_shared_expert) {
		if (m.shared_non_gated) {
			if ((rc = upload_matrix_weight(*m.shared_up, lw.ffn_up_shexp)) != 0)
				return rc;
			lw.shared_non_gated = true;
		} else if (m.shared_fused_gate_up) {
			if ((rc = upload_matrix_split_or_fused(
				     *m.shared_gate_up, m.d_ff_shared, m.d_ff_shared,
				     lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_gate_up_shexp,
				     lw.has_fused_shexp_gu)) != 0)
				return rc;
		} else {
			if ((rc = upload_matrix_weight(*m.shared_gate, lw.ffn_gate_shexp)) != 0 ||
			    (rc = upload_matrix_weight(*m.shared_up, lw.ffn_up_shexp)) != 0)
				return rc;
		}
		if ((rc = upload_matrix_weight(*m.shared_down, lw.ffn_down_shexp)) != 0)
			return rc;
		if (m.shared_gate_inp && (rc = upload_f32_tensor(m.shared_gate_inp, cfg_.d_model,
		                                                 lw.ffn_gate_inp_shexp)) != 0)
			return rc;
		lw.has_shared_expert = true;
	}
	return 0;
}

} /* namespace cinder::hip_internal */
