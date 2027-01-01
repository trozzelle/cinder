/*
 * Cinder: quant/quant_fitq_slice.cpp
 *
 * O(1) FITQ 1-expert compute-view unwrapping (stripping inline FitqExpertMeta
 * on mixed-expert bundles and clearing expert_stride on uniform bundles).
 */

#include "quant/quant_fitq.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>

namespace cinder
{

int fitq_unwrap_expert_compute_bundle(const WeightBundle &storage_1exp, uint64_t K, uint64_t R,
                                      WeightBundle &out_2d)
{
	out_2d = WeightBundle{};
	constexpr uint64_t kU32Max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
	if (!storage_1exp.materialized || storage_1exp.format != WeightFormat::Fitq ||
	    storage_1exp.ggml_type != GgmlType::Unknown || storage_1exp.group_size != 0u ||
	    K == 0u || R == 0u || K > kU32Max || R > kU32Max)
		return -EINVAL;

	const uint32_t k32 = static_cast<uint32_t>(K);
	const uint32_t r32 = static_cast<uint32_t>(R);

	if (!fitq_is_mixed_expert(storage_1exp.format_flags)) {
		if (storage_1exp.n_planes == 0u || storage_1exp.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		WeightBundle tmp = storage_1exp;
		for (uint32_t p = 0u; p < tmp.n_planes; p++) {
			if (tmp.planes[p].expert_stride > 0u &&
			    tmp.planes[p].nbytes != tmp.planes[p].expert_stride)
				return -EINVAL;
			tmp.planes[p].expert_stride = 0u;
		}
		const int rc = fitq_validate_bundle(tmp, k32, r32, false);
		if (rc != 0)
			return rc;
		out_2d = tmp;
		return 0;
	}

	if (storage_1exp.n_planes != fitq_expected_n_planes(storage_1exp.format_flags) ||
	    storage_1exp.planes[0].expert_stride <= sizeof(FitqExpertMeta))
		return -EINVAL;
	for (uint32_t p = 0u; p < storage_1exp.n_planes; p++) {
		if (storage_1exp.planes[p].expert_stride > 0u &&
		    storage_1exp.planes[p].nbytes != storage_1exp.planes[p].expert_stride)
			return -EINVAL;
	}

	const int pre_rc = fitq_validate_bundle(storage_1exp, k32, r32, true);
	if (pre_rc != 0)
		return pre_rc;

	FitqExpertMeta em{};
	std::memcpy(&em, storage_1exp.planes[0].data, sizeof(em));

	WeightBundle tmp{};
	tmp.format = WeightFormat::Fitq;
	tmp.ggml_type = GgmlType::Unknown;
	tmp.group_size = 0u;
	tmp.materialized = true;
	tmp.format_flags = em.flags;
	tmp.format_meta[0] = fitq_pack_meta0(em.unit_f32_bits, em.w_words);
	tmp.format_meta[1] = 0u;
	tmp.n_planes = fitq_expected_n_planes(em.flags);

	const FitqKind ek = fitq_kind_from_flags(em.flags);
	WeightPlane &dp0 = tmp.planes[0];
	dp0.data = storage_1exp.planes[0].data + sizeof(FitqExpertMeta);
	dp0.nbytes = em.payload_bytes;
	dp0.expert_stride = 0u;
	dp0.tile_row_phase = 0u;
	if (ek == FitqKind::Packed) {
		const FitqCodeSpec *spec = fitq_code_spec(fitq_code_from_flags(em.flags));
		if (!spec)
			return -EINVAL;
		tmp.bits = spec->bits_half / 2u;
		dp0.dtype = PlaneDtype::U32;
		dp0.layout = PlaneLayout::Tiled2D;
		dp0.tile_r = kFitqTileDim;
		dp0.tile_k = kFitqTileDim;
		dp0.row_bytes = static_cast<uint32_t>((K / kFitqTileDim) * spec->W * 4u);
	} else {
		tmp.bits = 8u;
		dp0.dtype = PlaneDtype::U8;
		dp0.layout = PlaneLayout::RowMajor;
		dp0.tile_r = 1u;
		dp0.tile_k = 1u;
		dp0.row_bytes = k32;
	}

	tmp.planes[1] = storage_1exp.planes[1];
	tmp.planes[1].expert_stride = 0u;
	tmp.planes[1].tile_row_phase = 0u;

	const uint32_t dst_si = fitq_sign_in_plane(em.flags);
	if (dst_si < kMaxWeightPlanes) {
		const uint32_t src_si = fitq_sign_in_plane(storage_1exp.format_flags);
		if (src_si >= storage_1exp.n_planes)
			return -EINVAL;
		tmp.planes[dst_si] = storage_1exp.planes[src_si];
		tmp.planes[dst_si].expert_stride = 0u;
		tmp.planes[dst_si].tile_row_phase = 0u;
	}

	const uint32_t dst_so = fitq_out_signs_plane(em.flags);
	if (dst_so < kMaxWeightPlanes) {
		const uint32_t src_so = fitq_out_signs_plane(storage_1exp.format_flags);
		if (src_so >= storage_1exp.n_planes)
			return -EINVAL;
		tmp.planes[dst_so] = storage_1exp.planes[src_so];
		tmp.planes[dst_so].expert_stride = 0u;
		tmp.planes[dst_so].tile_row_phase = 0u;
	}

	const int vrc = fitq_validate_bundle(tmp, k32, r32, false);
	if (vrc != 0)
		return vrc;
	out_2d = tmp;
	return 0;
}

void fitq_plan_rows(const WeightBundle &src, uint64_t K, uint64_t R, uint64_t row_off,
                    uint64_t n_rows, WeightSlicePlan &out)
{
	out = WeightSlicePlan{};
	out.status = SlicePlanStatus::HardError;
	out.err_code = -EINVAL;

	constexpr uint64_t kU32Max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
	if (src.format != WeightFormat::Fitq || src.ggml_type != GgmlType::Unknown ||
	    src.group_size != 0u || fitq_is_mixed_expert(src.format_flags) || K == 0u || R == 0u ||
	    K > kU32Max || R > kU32Max || n_rows == 0u || row_off > R || n_rows > R - row_off)
		return;

	WeightBundle meta_parent = src;
	meta_parent.materialized = false;
	for (uint32_t p = 0u; p < meta_parent.n_planes && p < kMaxWeightPlanes; p++)
		meta_parent.planes[p].data = nullptr;
	if (fitq_validate_bundle(meta_parent, static_cast<uint32_t>(K), static_cast<uint32_t>(R),
	                         false) != 0)
		return;

	const bool full_range = (row_off == 0u && n_rows == R);
	const FitqKind kind = fitq_kind_from_flags(src.format_flags);
	const uint32_t rot_out = fitq_rot_out(src.format_flags);
	if (!full_range) {
		if ((kind == FitqKind::Packed || kind == FitqKind::Plain8) &&
		    ((row_off % kFitqTileDim) != 0u || (n_rows % kFitqTileDim) != 0u)) {
			out.status = SlicePlanStatus::Unsliceable;
			out.err_code = -ENOTSUP;
			return;
		}
		if (rot_out > 1u && ((row_off % rot_out) != 0u || (n_rows % rot_out) != 0u)) {
			out.status = SlicePlanStatus::Unsliceable;
			out.err_code = -ENOTSUP;
			return;
		}
	}

	WeightBundle dst = meta_parent;
	for (uint32_t p = 0u; p < src.n_planes; p++) {
		const WeightPlane &src_pl = src.planes[p];
		WeightPlane &dst_pl = dst.planes[p];
		if (src_pl.layout == PlaneLayout::OpaqueBlob) {
			if (!full_range) {
				out.status = SlicePlanStatus::Unsliceable;
				out.err_code = -ENOTSUP;
				return;
			}
			out.spans[p] = {static_cast<uint8_t>(p), 0u, src_pl.nbytes, 0u};
			dst_pl.data = nullptr;
			dst_pl.nbytes = src_pl.nbytes;
			dst_pl.expert_stride = 0u;
			dst_pl.tile_row_phase = 0u;
			continue;
		}
		size_t byte_off = 0u, byte_len = 0u;
		uint16_t row_phase = 0u;
		const int s_rc = weight_plane_row_slice_span(src_pl, R, row_off, n_rows, byte_off,
		                                             byte_len, &row_phase);
		if (s_rc == -ENOTSUP) {
			out.status = SlicePlanStatus::Unsliceable;
			out.err_code = -ENOTSUP;
			return;
		}
		if (s_rc != 0)
			return;
		out.spans[p] = {static_cast<uint8_t>(p), byte_off, byte_len, row_phase};
		dst_pl.data = nullptr;
		dst_pl.nbytes = byte_len;
		dst_pl.expert_stride = 0u;
		dst_pl.tile_row_phase = row_phase;
	}

	if (fitq_validate_bundle(dst, static_cast<uint32_t>(K), static_cast<uint32_t>(n_rows),
	                         false) != 0) {
		out.status = SlicePlanStatus::Unsliceable;
		out.err_code = -ENOTSUP;
		return;
	}
	out.status = SlicePlanStatus::Ready;
	out.err_code = 0;
	out.K = K;
	out.R = n_rows;
	out.out_meta = dst;
}

} /* namespace cinder */
