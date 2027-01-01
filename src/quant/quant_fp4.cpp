/*
 * Cinder: engine/quant_fp4.cpp
 *
 * Native FP4 E2M1 (WeightFormat::Fp4) CPU reference oracle for ModelOpt/HF
 * NVFP4 (block-16 F8E4M3 + F32 weight_scale_2 + optional validated input_scale)
 * and OCP MXFP4 (block-32 U8 E8M0).
 */

#include "quant/quant_fp4.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace cinder {
namespace {

constexpr uint64_t kU32Max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_add_overflow(a, b, &out);
}

inline float read_f32_unaligned(const uint8_t *p)
{
	float v = 0.0f;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

int validate_scalar_scale_plane(const WeightPlane &pl,
				bool is_expert,
				uint64_t n_exp_check,
				bool require_data,
				bool check_values)
{
	if (pl.dtype != PlaneDtype::F32)
		return -EINVAL;
	if (pl.layout != PlaneLayout::InputVec && pl.layout != PlaneLayout::OpaqueBlob)
		return -EINVAL;
	if (pl.tile_row_phase != 0u || pl.nbytes < sizeof(float))
		return -EINVAL;
	if (require_data && !pl.data)
		return -EINVAL;

	uint64_t n_floats = 1u;
	if (is_expert) {
		if (pl.expert_stride != 0u && pl.expert_stride != sizeof(float))
			return -EINVAL;
		if (pl.expert_stride == sizeof(float)) {
			n_floats = n_exp_check;
			uint64_t need = 0u;
			if (n_floats == 0u || !checked_mul_u64(n_floats, sizeof(float), need) ||
			    need > static_cast<uint64_t>(pl.nbytes))
				return -EINVAL;
		}
	}

	if (require_data && check_values) {
		for (uint64_t i = 0u; i < n_floats; i++) {
			const float v = read_f32_unaligned(pl.data + static_cast<size_t>(i * sizeof(float)));
			if (!std::isfinite(v) || v <= 0.0f)
				return -EINVAL;
		}
	}
	return 0;
}

int validate_bundle_impl(const WeightBundle &wb,
			 uint32_t K,
			 uint32_t R,
			 bool is_expert,
			 uint32_t expected_experts,
			 bool scan_values)
{
	if (wb.format != WeightFormat::Fp4 || wb.ggml_type != GgmlType::Unknown ||
	    wb.bits != 4u || K == 0u || R == 0u)
		return -EINVAL;
	if ((wb.format_flags & ~kFp4KnownFlagsMask) != 0u)
		return -EINVAL;

	const bool is_mxfp4   = fp4_is_mxfp4(wb.format_flags);
	const bool has_global = fp4_has_global_scale(wb.format_flags);
	const bool has_input  = fp4_has_input_scale(wb.format_flags);
	if (is_mxfp4 && (has_global || has_input))
		return -EINVAL;

	const uint32_t gs = fp4_expected_group_size(wb.format_flags);
	if (wb.group_size != gs || wb.n_planes != fp4_expected_n_planes(wb.format_flags))
		return -EINVAL;
	if ((K % gs) != 0u)
		return -EINVAL;

	const uint64_t w_rb = static_cast<uint64_t>(K / 2u);
	const uint64_t s_rb = static_cast<uint64_t>(K / gs);
	uint64_t w_per_exp = 0u, s_per_exp = 0u;
	if (!checked_mul_u64(static_cast<uint64_t>(R), w_rb, w_per_exp) ||
	    !checked_mul_u64(static_cast<uint64_t>(R), s_rb, s_per_exp) ||
	    w_per_exp == 0u || s_per_exp == 0u)
		return -EINVAL;

	const WeightPlane &p0 = wb.planes[0];
	if (p0.dtype != PlaneDtype::U8 || p0.layout != PlaneLayout::RowMajor ||
	    p0.tile_row_phase != 0u || static_cast<uint64_t>(p0.row_bytes) != w_rb ||
	    w_per_exp > static_cast<uint64_t>(p0.nbytes))
		return -EINVAL;
	if (wb.materialized && !p0.data)
		return -EINVAL;

	const WeightPlane &p1 = wb.planes[1];
	const PlaneDtype expected_s_dt = is_mxfp4 ? PlaneDtype::U8 : PlaneDtype::F8E4M3;
	if (p1.dtype != expected_s_dt || p1.layout != PlaneLayout::Tiled2D ||
	    p1.tile_r != 1u || p1.tile_k != static_cast<uint16_t>(gs) ||
	    p1.tile_row_phase != 0u || static_cast<uint64_t>(p1.row_bytes) != s_rb ||
	    s_per_exp > static_cast<uint64_t>(p1.nbytes))
		return -EINVAL;
	if (wb.materialized && !p1.data)
		return -EINVAL;

	uint64_t n_exp_check = 1u;
	if (is_expert) {
		if (p0.expert_stride != w_per_exp || p1.expert_stride != s_per_exp)
			return -EINVAL;
		n_exp_check = (expected_experts > 0u)
				      ? static_cast<uint64_t>(expected_experts)
				      : (static_cast<uint64_t>(p0.nbytes) / w_per_exp);
		if (n_exp_check == 0u || n_exp_check > kU32Max)
			return -EINVAL;
		const uint32_t n_exp = static_cast<uint32_t>(n_exp_check);
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			uint64_t stride = 0u;
			size_t off = 0u, len = 0u;
			if (weight_plane_expert_slice_span(wb.planes[p], R, 0u, n_exp,
							   stride, off, len) != 0)
				return -EINVAL;
		}
	}

	if (scan_values && wb.materialized) {
		uint64_t scan_bytes = 0u;
		if (!checked_mul_u64(n_exp_check, s_per_exp, scan_bytes) ||
		    scan_bytes > static_cast<uint64_t>(p1.nbytes) ||
		    scan_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		if (is_mxfp4) {
			if (std::memchr(p1.data, 0xFF, static_cast<size_t>(scan_bytes)) != nullptr)
				return -EINVAL;
		} else {
			if (std::memchr(p1.data, 0x7F, static_cast<size_t>(scan_bytes)) != nullptr ||
			    std::memchr(p1.data, 0xFF, static_cast<size_t>(scan_bytes)) != nullptr)
				return -EINVAL;
		}
	}

	if (has_global) {
		const uint32_t gp = fp4_global_scale_plane(wb.format_flags);
		if (gp >= wb.n_planes ||
		    validate_scalar_scale_plane(wb.planes[gp], is_expert, n_exp_check,
						wb.materialized, scan_values) != 0)
			return -EINVAL;
	}
	if (has_input) {
		const uint32_t ip = fp4_input_scale_plane(wb.format_flags);
		if (ip >= wb.n_planes ||
		    validate_scalar_scale_plane(wb.planes[ip], is_expert, n_exp_check,
						wb.materialized, scan_values) != 0)
			return -EINVAL;
	}

	return 0;
}

bool fp4_row_planes_bounds_ok(const WeightBundle &b,
			      uint64_t row_idx,
			      uint64_t ne0,
			      size_t &w_off,
			      size_t &s_off,
			      float &gscale)
{
	if (b.format != WeightFormat::Fp4 || b.ggml_type != GgmlType::Unknown ||
	    !b.materialized || b.bits != 4u || ne0 == 0u)
		return false;
	if ((b.format_flags & ~kFp4KnownFlagsMask) != 0u)
		return false;

	const bool is_mxfp4   = fp4_is_mxfp4(b.format_flags);
	const bool has_global = fp4_has_global_scale(b.format_flags);
	const bool has_input  = fp4_has_input_scale(b.format_flags);
	if (is_mxfp4 && (has_global || has_input))
		return false;

	const uint32_t gs = fp4_expected_group_size(b.format_flags);
	if (b.group_size != gs || b.n_planes != fp4_expected_n_planes(b.format_flags))
		return false;
	if ((ne0 % gs) != 0u)
		return false;

	const uint64_t w_need = ne0 / 2u;
	const uint64_t s_need = ne0 / gs;

	const WeightPlane &p0 = b.planes[0];
	if (!p0.data || p0.dtype != PlaneDtype::U8 || p0.layout != PlaneLayout::RowMajor ||
	    p0.tile_row_phase != 0u || p0.row_bytes == 0u ||
	    static_cast<uint64_t>(p0.row_bytes) < w_need)
		return false;
	uint64_t off0 = 0u, end0 = 0u;
	if (!checked_mul_u64(row_idx, static_cast<uint64_t>(p0.row_bytes), off0) ||
	    !checked_add_u64(off0, w_need, end0) ||
	    end0 > static_cast<uint64_t>(p0.nbytes) ||
	    off0 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return false;

	const WeightPlane &p1 = b.planes[1];
	const PlaneDtype expected_s_dt = is_mxfp4 ? PlaneDtype::U8 : PlaneDtype::F8E4M3;
	if (!p1.data || p1.dtype != expected_s_dt || p1.layout != PlaneLayout::Tiled2D ||
	    p1.tile_r != 1u || p1.tile_k != static_cast<uint16_t>(gs) ||
	    p1.tile_row_phase != 0u || p1.row_bytes == 0u ||
	    static_cast<uint64_t>(p1.row_bytes) < s_need)
		return false;
	uint64_t off1 = 0u, end1 = 0u;
	if (!checked_mul_u64(row_idx, static_cast<uint64_t>(p1.row_bytes), off1) ||
	    !checked_add_u64(off1, s_need, end1) ||
	    end1 > static_cast<uint64_t>(p1.nbytes) ||
	    off1 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return false;

	gscale = 1.0f;
	if (has_global) {
		const uint32_t gp = fp4_global_scale_plane(b.format_flags);
		if (gp >= b.n_planes ||
		    validate_scalar_scale_plane(b.planes[gp], false, 1u, true, true) != 0)
			return false;
		gscale = read_f32_unaligned(b.planes[gp].data);
	}
	if (has_input) {
		const uint32_t ip = fp4_input_scale_plane(b.format_flags);
		if (ip >= b.n_planes ||
		    validate_scalar_scale_plane(b.planes[ip], false, 1u, true, true) != 0)
			return false;
	}

	w_off = static_cast<size_t>(off0);
	s_off = static_cast<size_t>(off1);
	return true;
}

int fp4_validate_matrix(const TensorView &tv,
			uint64_t expected_in,
			uint64_t expected_out)
{
	if (tv.format != WeightFormat::Fp4 || tv.type != GgmlType::Unknown)
		return -EINVAL;
	if (tv.ndims != 2u || expected_in == 0u || expected_out == 0u ||
	    expected_in > kU32Max || expected_out > kU32Max ||
	    tv.dims[0] != expected_in || tv.dims[1] != expected_out)
		return -EINVAL;
	return fp4_validate_bundle(tv.bundle,
				   static_cast<uint32_t>(expected_in),
				   static_cast<uint32_t>(expected_out),
				   /*is_expert=*/false,
				   /*expected_experts=*/1u);
}

int fp4_validate_expert(const TensorView &tv,
			uint64_t expected_in,
			uint64_t expected_out,
			uint64_t expected_experts)
{
	if (tv.format != WeightFormat::Fp4 || tv.type != GgmlType::Unknown)
		return -EINVAL;
	if (tv.ndims != 3u || expected_in == 0u || expected_out == 0u || expected_experts == 0u ||
	    expected_in > kU32Max || expected_out > kU32Max || expected_experts > kU32Max ||
	    tv.dims[0] != expected_in || tv.dims[1] != expected_out ||
	    tv.dims[2] != expected_experts)
		return -EINVAL;
	return fp4_validate_bundle(tv.bundle,
				   static_cast<uint32_t>(expected_in),
				   static_cast<uint32_t>(expected_out),
				   /*is_expert=*/true,
				   static_cast<uint32_t>(expected_experts));
}

int fp4_slice_rows(const TensorView &mat,
		   uint64_t row_off,
		   uint64_t n_rows,
		   TensorView &out)
{
	if (mat.format != WeightFormat::Fp4 || mat.type != GgmlType::Unknown ||
	    mat.ndims != 2u || !mat.bundle.materialized ||
	    mat.dims[0] == 0u || mat.dims[1] == 0u ||
	    mat.dims[0] > kU32Max || mat.dims[1] > kU32Max)
		return -EINVAL;
	if (validate_bundle_impl(mat.bundle,
				 static_cast<uint32_t>(mat.dims[0]),
				 static_cast<uint32_t>(mat.dims[1]),
				 /*is_expert=*/false,
				 /*expected_experts=*/1u,
				 /*scan_values=*/false) != 0)
		return -EINVAL;
	const uint64_t R = mat.dims[1];
	if (n_rows == 0u || row_off > R || n_rows > R - row_off)
		return -EINVAL;

	const uint32_t np = mat.bundle.n_planes;
	size_t   offs[kMaxWeightPlanes]{};
	size_t   lens[kMaxWeightPlanes]{};
	uint16_t phases[kMaxWeightPlanes]{};
	for (uint32_t p = 0u; p < np; p++) {
		int rc = weight_plane_row_slice_span(mat.bundle.planes[p], R, row_off, n_rows,
						     offs[p], lens[p], &phases[p]);
		if (rc != 0)
			return rc;
	}

	TensorView res = mat;
	res.ndims   = 2u;
	res.dims[0] = mat.dims[0];
	res.dims[1] = n_rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle.materialized = true;
	for (uint32_t p = 0u; p < np; p++) {
		const WeightPlane &src = mat.bundle.planes[p];
		res.bundle.planes[p].data           = src.data + offs[p];
		res.bundle.planes[p].nbytes         = lens[p];
		res.bundle.planes[p].expert_stride  =
			(src.layout == PlaneLayout::InputVec) ? 0u : static_cast<uint64_t>(lens[p]);
		res.bundle.planes[p].tile_row_phase = phases[p];
	}
	res.data   = res.bundle.planes[0].data;
	res.nbytes = res.bundle.planes[0].nbytes;
	out = std::move(res);
	return 0;
}

int fp4_slice_expert(const TensorView &t3d,
		     uint32_t expert_idx,
		     uint64_t row_off,
		     uint64_t n_rows,
		     TensorView &out)
{
	if (t3d.format != WeightFormat::Fp4 || t3d.type != GgmlType::Unknown ||
	    t3d.ndims != 3u || !t3d.bundle.materialized ||
	    t3d.dims[0] == 0u || t3d.dims[1] == 0u || t3d.dims[2] == 0u ||
	    t3d.dims[0] > kU32Max || t3d.dims[1] > kU32Max || t3d.dims[2] > kU32Max ||
	    expert_idx >= t3d.dims[2])
		return -EINVAL;
	if (validate_bundle_impl(t3d.bundle,
				 static_cast<uint32_t>(t3d.dims[0]),
				 static_cast<uint32_t>(t3d.dims[1]),
				 /*is_expert=*/true,
				 static_cast<uint32_t>(t3d.dims[2]),
				 /*scan_values=*/false) != 0)
		return -EINVAL;
	const uint64_t R    = t3d.dims[1];
	const uint64_t rows = (n_rows > 0u) ? n_rows : R;
	if (row_off > R || rows > R - row_off)
		return -EINVAL;

	const uint32_t np = t3d.bundle.n_planes;
	uint64_t strides[kMaxWeightPlanes]{};
	size_t   eoffs[kMaxWeightPlanes]{};
	size_t   elens[kMaxWeightPlanes]{};
	for (uint32_t p = 0u; p < np; p++) {
		int rc = weight_plane_expert_slice_span(t3d.bundle.planes[p], R, expert_idx, 1u,
							strides[p], eoffs[p], elens[p]);
		if (rc != 0)
			return rc;
	}

	TensorView exp2d{};
	exp2d.name    = t3d.name;
	exp2d.format  = WeightFormat::Fp4;
	exp2d.type    = GgmlType::Unknown;
	exp2d.ndims   = 2u;
	exp2d.dims[0] = t3d.dims[0];
	exp2d.dims[1] = R;
	exp2d.dims[2] = 1u;
	exp2d.dims[3] = 1u;
	exp2d.bundle  = t3d.bundle;
	exp2d.bundle.materialized = true;
	for (uint32_t p = 0u; p < np; p++) {
		const WeightPlane &src = t3d.bundle.planes[p];
		exp2d.bundle.planes[p].data   = src.data + eoffs[p];
		exp2d.bundle.planes[p].nbytes = elens[p];
		exp2d.bundle.planes[p].expert_stride =
			(src.layout == PlaneLayout::InputVec || src.layout == PlaneLayout::OpaqueBlob)
				? 0u
				: strides[p];
		exp2d.bundle.planes[p].tile_row_phase = 0u;
	}
	exp2d.data   = exp2d.bundle.planes[0].data;
	exp2d.nbytes = exp2d.bundle.planes[0].nbytes;

	if (row_off == 0u && rows == R) {
		out = std::move(exp2d);
		return 0;
	}
	return fp4_slice_rows(exp2d, row_off, rows, out);
}

void fp4_dequant_row(const WeightBundle &b,
		     uint64_t row_idx,
		     uint64_t ne0,
		     float *out)
{
	if (!out || ne0 == 0u)
		return;
	size_t w_off = 0u, s_off = 0u;
	float gscale = 1.0f;
	if (!fp4_row_planes_bounds_ok(b, row_idx, ne0, w_off, s_off, gscale)) {
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}

	const uint8_t *w_row = b.planes[0].data + w_off;
	const uint8_t *s_row = b.planes[1].data + s_off;

	if (fp4_is_mxfp4(b.format_flags)) {
		const uint64_t nb = ne0 / kFp4Mxfp4GroupSize;
		for (uint64_t blk = 0u; blk < nb; blk++) {
			const float sc = fp4_e8m0_to_f32(s_row[static_cast<size_t>(blk)]);
			const uint8_t *wb = w_row + static_cast<size_t>(blk * 16u);
			float *dst = out + static_cast<size_t>(blk * kFp4Mxfp4GroupSize);
			for (uint32_t j = 0u; j < 16u; j++) {
				const uint8_t byte = wb[j];
				dst[2u * j]      = fp4_e2m1_decode(byte & 0x0Fu) * sc;
				dst[2u * j + 1u] = fp4_e2m1_decode(byte >> 4) * sc;
			}
		}
		return;
	}

	const uint64_t nb = ne0 / kFp4Nvfp4GroupSize;
	for (uint64_t blk = 0u; blk < nb; blk++) {
		const float sc = fp4_f8e4m3_to_f32(s_row[static_cast<size_t>(blk)]) * gscale;
		const uint8_t *wb = w_row + static_cast<size_t>(blk * 8u);
		float *dst = out + static_cast<size_t>(blk * kFp4Nvfp4GroupSize);
		for (uint32_t j = 0u; j < 8u; j++) {
			const uint8_t byte = wb[j];
			dst[2u * j]      = fp4_e2m1_decode(byte & 0x0Fu) * sc;
			dst[2u * j + 1u] = fp4_e2m1_decode(byte >> 4) * sc;
		}
	}
}

float fp4_dot_row(const WeightBundle &b,
		  uint64_t row_idx,
		  const float *x,
		  uint64_t ne0)
{
	if (!x || ne0 == 0u)
		return 0.0f;
	size_t w_off = 0u, s_off = 0u;
	float gscale = 1.0f;
	if (!fp4_row_planes_bounds_ok(b, row_idx, ne0, w_off, s_off, gscale))
		return 0.0f;

	const uint8_t *w_row = b.planes[0].data + w_off;
	const uint8_t *s_row = b.planes[1].data + s_off;
	float sum = 0.0f;

	if (fp4_is_mxfp4(b.format_flags)) {
		const uint64_t nb = ne0 / kFp4Mxfp4GroupSize;
		for (uint64_t blk = 0u; blk < nb; blk++) {
			const float sc = fp4_e8m0_to_f32(s_row[static_cast<size_t>(blk)]);
			const uint8_t *wb = w_row + static_cast<size_t>(blk * 16u);
			const float *xb = x + static_cast<size_t>(blk * kFp4Mxfp4GroupSize);
			float bsum = 0.0f;
			for (uint32_t j = 0u; j < 16u; j++) {
				const uint8_t byte = wb[j];
				bsum += xb[2u * j]      * fp4_e2m1_decode(byte & 0x0Fu) +
					xb[2u * j + 1u] * fp4_e2m1_decode(byte >> 4);
			}
			sum += sc * bsum;
		}
		return sum;
	}

	const uint64_t nb = ne0 / kFp4Nvfp4GroupSize;
	for (uint64_t blk = 0u; blk < nb; blk++) {
		const float sc = fp4_f8e4m3_to_f32(s_row[static_cast<size_t>(blk)]) * gscale;
		const uint8_t *wb = w_row + static_cast<size_t>(blk * 8u);
		const float *xb = x + static_cast<size_t>(blk * kFp4Nvfp4GroupSize);
		float bsum = 0.0f;
		for (uint32_t j = 0u; j < 8u; j++) {
			const uint8_t byte = wb[j];
			bsum += xb[2u * j]      * fp4_e2m1_decode(byte & 0x0Fu) +
				xb[2u * j + 1u] * fp4_e2m1_decode(byte >> 4);
		}
		sum += sc * bsum;
	}
	return sum;
}

void fp4_plan_rows(const WeightBundle &src, uint64_t K, uint64_t R, uint64_t row_off,
                   uint64_t n_rows, WeightSlicePlan &out)
{
	out = WeightSlicePlan{};
	out.status = SlicePlanStatus::HardError;
	out.err_code = -EINVAL;

	if (src.format != WeightFormat::Fp4 || src.ggml_type != GgmlType::Unknown || K == 0u ||
	    R == 0u || K > kU32Max || R > kU32Max || n_rows == 0u || row_off > R ||
	    n_rows > R - row_off)
		return;

	WeightBundle meta_parent = src;
	meta_parent.materialized = false;
	for (uint32_t p = 0u; p < meta_parent.n_planes && p < kMaxWeightPlanes; p++)
		meta_parent.planes[p].data = nullptr;
	if (validate_bundle_impl(meta_parent, static_cast<uint32_t>(K), static_cast<uint32_t>(R),
	                         /*is_expert=*/false, /*expected_experts=*/1u,
	                         /*scan_values=*/false) != 0)
		return;

	WeightBundle dst = meta_parent;
	for (uint32_t p = 0u; p < meta_parent.n_planes; p++) {
		size_t byte_off = 0u, byte_len = 0u;
		uint16_t row_phase = 0u;
		const int s_rc = weight_plane_row_slice_span(
			meta_parent.planes[p], R, row_off, n_rows, byte_off, byte_len, &row_phase);
		if (s_rc == -ENOTSUP) {
			out.status = SlicePlanStatus::Unsliceable;
			out.err_code = -ENOTSUP;
			return;
		}
		if (s_rc != 0)
			return;
		out.spans[p] = {static_cast<uint8_t>(p), byte_off, byte_len, row_phase};
		dst.planes[p].data = nullptr;
		dst.planes[p].nbytes = byte_len;
		dst.planes[p].expert_stride = 0u;
		dst.planes[p].tile_row_phase = row_phase;
	}
	out.status = SlicePlanStatus::Ready;
	out.err_code = 0;
	out.K = K;
	out.R = n_rows;
	out.out_meta = dst;
}

const QuantCpuOps kFp4CpuOps = {
	WeightFormat::Fp4,    "fp4",           &fp4_validate_matrix,
	&fp4_validate_expert, &fp4_slice_rows, &fp4_slice_expert,
	&fp4_dequant_row,     &fp4_dot_row,    nullptr,
	&fp4_plan_rows,
};

} /* namespace */

int fp4_validate_bundle(const WeightBundle &wb,
			uint32_t K,
			uint32_t R,
			bool is_expert,
			uint32_t expected_experts)
{
	return validate_bundle_impl(wb, K, R, is_expert, expected_experts, /*scan_values=*/true);
}

void fp4_dequant_block(const WeightBundle &wb,
		       uint64_t row_idx,
		       uint64_t block_idx,
		       uint64_t ne0,
		       float *out)
{
	if (!out)
		return;
	const uint32_t gs = fp4_expected_group_size(wb.format_flags);
	size_t w_off = 0u, s_off = 0u;
	float gscale = 1.0f;
	if (!fp4_row_planes_bounds_ok(wb, row_idx, ne0, w_off, s_off, gscale) ||
	    block_idx >= (ne0 / gs)) {
		std::memset(out, 0, static_cast<size_t>(gs) * sizeof(float));
		return;
	}

	const uint8_t *w_row = wb.planes[0].data + w_off;
	const uint8_t *s_row = wb.planes[1].data + s_off;

	if (fp4_is_mxfp4(wb.format_flags)) {
		const float sc = fp4_e8m0_to_f32(s_row[static_cast<size_t>(block_idx)]);
		const uint8_t *blk = w_row + static_cast<size_t>(block_idx * 16u);
		for (uint32_t j = 0u; j < 16u; j++) {
			const uint8_t byte = blk[j];
			out[2u * j]      = fp4_e2m1_decode(byte & 0x0Fu) * sc;
			out[2u * j + 1u] = fp4_e2m1_decode(byte >> 4) * sc;
		}
		return;
	}

	const float sc = fp4_f8e4m3_to_f32(s_row[static_cast<size_t>(block_idx)]) * gscale;
	const uint8_t *blk = w_row + static_cast<size_t>(block_idx * 8u);
	for (uint32_t j = 0u; j < 8u; j++) {
		const uint8_t byte = blk[j];
		out[2u * j]      = fp4_e2m1_decode(byte & 0x0Fu) * sc;
		out[2u * j + 1u] = fp4_e2m1_decode(byte >> 4) * sc;
	}
}

const QuantCpuOps &fp4_cpu_ops()
{
	return kFp4CpuOps;
}

} /* namespace cinder */
