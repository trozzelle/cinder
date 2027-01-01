/*
 * Cinder: quant/quant_fp8.cpp
 *
 * Built-in CPU handler for WeightFormat::Fp8Block2D (native zero-copy 2 planes:
 * RowMajor F8E4M3 weights + Tiled2D / OutputVec / InputVec float scales) and
 * OCP FP8 E4M3FN scalar codec.
 */

#include "core/model_config.h"
#include "quant/internal/quant_format_internal.h"
#include "quant/quant_format.h"

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

namespace cinder
{
namespace
{

using quant_detail::checked_add_u64;
using quant_detail::checked_mul_u64;
using quant_detail::plane_row_bounds_ok;
using quant_detail::read_plane_scalar_f32;

const std::array<float, 256> &fp8_e4m3fn_lut()
{
	static const std::array<float, 256> kLut = []() {
		std::array<float, 256> lut{};
		for (uint32_t i = 0u; i < 256u; i++)
			lut[i] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(i));
		return lut;
	}();
	return kLut;
}

int fp8_validate_scale_plane(const WeightPlane &sp, uint64_t K, uint64_t R, bool is_expert,
                             bool require_data, uint64_t &out_per_expert_bytes)
{
	out_per_expert_bytes = 0u;
	if (!plane_dtype_is_fp8_scale(sp.dtype))
		return -EINVAL;
	const uint64_t elem = static_cast<uint64_t>(plane_dtype_bytes(sp.dtype));
	if (elem == 0u)
		return -EINVAL;
	if (require_data && !sp.data)
		return -EINVAL;

	switch (sp.layout) {
	case PlaneLayout::InputVec:
		if (sp.tile_row_phase != 0u || sp.nbytes < elem)
			return -EINVAL;
		out_per_expert_bytes = elem;
		return 0;

	case PlaneLayout::OutputVec: {
		if (sp.tile_row_phase != 0u || static_cast<uint64_t>(sp.row_bytes) != elem)
			return -EINVAL;
		uint64_t need = 0u;
		if (!checked_mul_u64(R, elem, need) || need == 0u || need > sp.nbytes)
			return -EINVAL;
		out_per_expert_bytes = need;
		return 0;
	}

	case PlaneLayout::Tiled2D: {
		if (sp.tile_r == 0u || sp.tile_k == 0u)
			return -EINVAL;
		if (is_expert && sp.tile_row_phase != 0u)
			return -EINVAL;
		if (sp.tile_row_phase >= sp.tile_r)
			return -EINVAL;
		const uint64_t tr = static_cast<uint64_t>(sp.tile_r);
		const uint64_t tk = static_cast<uint64_t>(sp.tile_k);
		const uint64_t sk = (K / tk) + ((K % tk) != 0u ? 1u : 0u);
		uint64_t expected_rb = 0u;
		if (sk == 0u || !checked_mul_u64(sk, elem, expected_rb) ||
		    expected_rb > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
		    static_cast<uint64_t>(sp.row_bytes) != expected_rb)
			return -EINVAL;
		uint64_t eff_rows = 0u;
		if (!checked_add_u64(static_cast<uint64_t>(sp.tile_row_phase), R, eff_rows))
			return -EINVAL;
		const uint64_t sr = (eff_rows / tr) + ((eff_rows % tr) != 0u ? 1u : 0u);
		uint64_t need = 0u;
		if (sr == 0u || !checked_mul_u64(sr, expected_rb, need) || need == 0u ||
		    need > sp.nbytes)
			return -EINVAL;
		out_per_expert_bytes = need;
		return 0;
	}

	default:
		return -EINVAL;
	}
}

int fp8_validate_matrix(const TensorView &tv, uint64_t expected_in, uint64_t expected_out)
{
	if (tv.format != WeightFormat::Fp8Block2D || tv.type != GgmlType::Unknown)
		return -EINVAL;
	if (tv.ndims != 2u || expected_in == 0u || expected_out == 0u ||
	    tv.dims[0] != expected_in || tv.dims[1] != expected_out)
		return -EINVAL;
	const WeightBundle &wb = tv.bundle;
	if (wb.format != WeightFormat::Fp8Block2D || wb.ggml_type != GgmlType::Unknown ||
	    wb.n_planes != 2u || wb.bits != 8u)
		return -EINVAL;

	const WeightPlane &p0 = wb.planes[0];
	if (p0.dtype != PlaneDtype::F8E4M3 || p0.layout != PlaneLayout::RowMajor ||
	    p0.tile_row_phase != 0u ||
	    expected_in > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
	    static_cast<uint64_t>(p0.row_bytes) != expected_in)
		return -EINVAL;
	uint64_t w_need = 0u;
	if (!checked_mul_u64(expected_out, expected_in, w_need) || w_need == 0u ||
	    w_need > p0.nbytes)
		return -EINVAL;
	if (wb.materialized && !p0.data)
		return -EINVAL;

	uint64_t s_need = 0u;
	if (fp8_validate_scale_plane(wb.planes[1], expected_in, expected_out,
	                             /*is_expert=*/false, wb.materialized, s_need) != 0)
		return -EINVAL;
	if (wb.materialized && wb.planes[1].dtype == PlaneDtype::E8M0) {
		if (s_need > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
		    std::memchr(wb.planes[1].data, 0xFF, static_cast<size_t>(s_need)) != nullptr)
			return -EINVAL;
	}
	return 0;
}

int fp8_validate_expert(const TensorView &tv, uint64_t expected_in, uint64_t expected_out,
                        uint64_t expected_experts)
{
	if (tv.format != WeightFormat::Fp8Block2D || tv.type != GgmlType::Unknown)
		return -EINVAL;
	if (tv.ndims != 3u || expected_in == 0u || expected_out == 0u || expected_experts == 0u ||
	    tv.dims[0] != expected_in || tv.dims[1] != expected_out ||
	    tv.dims[2] != expected_experts ||
	    expected_experts > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	const WeightBundle &wb = tv.bundle;
	if (wb.format != WeightFormat::Fp8Block2D || wb.ggml_type != GgmlType::Unknown ||
	    wb.n_planes != 2u || wb.bits != 8u)
		return -EINVAL;

	const WeightPlane &p0 = wb.planes[0];
	if (p0.dtype != PlaneDtype::F8E4M3 || p0.layout != PlaneLayout::RowMajor ||
	    p0.tile_row_phase != 0u ||
	    expected_in > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
	    static_cast<uint64_t>(p0.row_bytes) != expected_in)
		return -EINVAL;
	if (wb.materialized && !p0.data)
		return -EINVAL;

	const WeightPlane &p1 = wb.planes[1];
	uint64_t s_per_exp = 0u;
	if (fp8_validate_scale_plane(p1, expected_in, expected_out,
	                             /*is_expert=*/true, wb.materialized, s_per_exp) != 0)
		return -EINVAL;
	if (p1.layout == PlaneLayout::InputVec && p1.expert_stride > 0u &&
	    p1.expert_stride < s_per_exp)
		return -EINVAL;

	const uint32_t n_exp = static_cast<uint32_t>(expected_experts);
	uint64_t stride0 = 0u, stride1 = 0u;
	size_t off0 = 0u, len0 = 0u, off1 = 0u, len1 = 0u;
	if (weight_plane_expert_slice_span(p0, expected_out, 0u, n_exp, stride0, off0, len0) != 0 ||
	    weight_plane_expert_slice_span(p1, expected_out, 0u, n_exp, stride1, off1, len1) != 0)
		return -EINVAL;
	if (wb.materialized && p1.dtype == PlaneDtype::E8M0) {
		if (s_per_exp > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		const size_t scan_n = static_cast<size_t>(s_per_exp);
		if (stride1 == 0u) {
			if (std::memchr(p1.data, 0xFF, scan_n) != nullptr)
				return -EINVAL;
		} else {
			for (uint32_t e = 0u; e < n_exp; e++) {
				const uint64_t eoff = static_cast<uint64_t>(e) * stride1;
				if (eoff > static_cast<uint64_t>(p1.nbytes) ||
				    s_per_exp > static_cast<uint64_t>(p1.nbytes) - eoff)
					return -EINVAL;
				if (std::memchr(p1.data + static_cast<size_t>(eoff), 0xFF,
				                scan_n) != nullptr)
					return -EINVAL;
			}
		}
	}
	return 0;
}

int fp8_slice_rows(const TensorView &mat, uint64_t row_off, uint64_t n_rows, TensorView &out)
{
	if (mat.format != WeightFormat::Fp8Block2D || mat.type != GgmlType::Unknown ||
	    mat.ndims != 2u || !mat.bundle.materialized)
		return -EINVAL;
	if (fp8_validate_matrix(mat, mat.dims[0], mat.dims[1]) != 0)
		return -EINVAL;
	const uint64_t R = mat.dims[1];
	if (n_rows == 0u || row_off > R || n_rows > R - row_off)
		return -EINVAL;

	size_t off0 = 0u, len0 = 0u;
	size_t off1 = 0u, len1 = 0u;
	uint16_t new_phase = 0u;
	if (weight_plane_row_slice_span(mat.bundle.planes[0], R, row_off, n_rows, off0, len0) !=
	            0 ||
	    weight_plane_row_slice_span(mat.bundle.planes[1], R, row_off, n_rows, off1, len1,
	                                &new_phase) != 0)
		return -EINVAL;

	TensorView res = mat;
	res.ndims = 2u;
	res.dims[0] = mat.dims[0];
	res.dims[1] = n_rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle.materialized = true;

	res.bundle.planes[0].data = mat.bundle.planes[0].data + off0;
	res.bundle.planes[0].nbytes = len0;
	res.bundle.planes[0].expert_stride = static_cast<uint64_t>(len0);
	res.bundle.planes[0].tile_row_phase = 0u;

	res.bundle.planes[1].data = mat.bundle.planes[1].data + off1;
	res.bundle.planes[1].nbytes = len1;
	res.bundle.planes[1].expert_stride = (mat.bundle.planes[1].layout == PlaneLayout::InputVec)
	                                             ? 0u
	                                             : static_cast<uint64_t>(len1);
	res.bundle.planes[1].tile_row_phase = new_phase;

	res.data = res.bundle.planes[0].data;
	res.nbytes = res.bundle.planes[0].nbytes;
	out = std::move(res);
	return 0;
}

int fp8_slice_expert(const TensorView &t3d, uint32_t expert_idx, uint64_t row_off, uint64_t n_rows,
                     TensorView &out)
{
	if (t3d.format != WeightFormat::Fp8Block2D || t3d.type != GgmlType::Unknown ||
	    t3d.ndims != 3u || !t3d.bundle.materialized || expert_idx >= t3d.dims[2])
		return -EINVAL;
	if (fp8_validate_expert(t3d, t3d.dims[0], t3d.dims[1], t3d.dims[2]) != 0)
		return -EINVAL;
	const uint64_t R = t3d.dims[1];
	const uint64_t rows = (n_rows > 0u) ? n_rows : R;
	if (row_off > R || rows > R - row_off)
		return -EINVAL;

	uint64_t stride0 = 0u, stride1 = 0u;
	size_t eoff0 = 0u, elen0 = 0u, eoff1 = 0u, elen1 = 0u;
	if (weight_plane_expert_slice_span(t3d.bundle.planes[0], R, expert_idx, 1u, stride0, eoff0,
	                                   elen0) != 0 ||
	    weight_plane_expert_slice_span(t3d.bundle.planes[1], R, expert_idx, 1u, stride1, eoff1,
	                                   elen1) != 0)
		return -EINVAL;

	TensorView exp2d{};
	exp2d.name = t3d.name;
	exp2d.format = WeightFormat::Fp8Block2D;
	exp2d.type = GgmlType::Unknown;
	exp2d.ndims = 2u;
	exp2d.dims[0] = t3d.dims[0];
	exp2d.dims[1] = R;
	exp2d.dims[2] = 1u;
	exp2d.dims[3] = 1u;
	exp2d.bundle = t3d.bundle;
	exp2d.bundle.materialized = true;
	exp2d.bundle.planes[0].data = t3d.bundle.planes[0].data + eoff0;
	exp2d.bundle.planes[0].nbytes = elen0;
	exp2d.bundle.planes[0].expert_stride = stride0;
	exp2d.bundle.planes[1].data = t3d.bundle.planes[1].data + eoff1;
	exp2d.bundle.planes[1].nbytes = elen1;
	exp2d.bundle.planes[1].expert_stride = stride1;
	exp2d.data = exp2d.bundle.planes[0].data;
	exp2d.nbytes = exp2d.bundle.planes[0].nbytes;

	return fp8_slice_rows(exp2d, row_off, rows, out);
}

bool fp8_row_planes_bounds_ok(const WeightBundle &b, uint64_t row_idx, uint64_t ne0, size_t &w_off,
                              size_t &s_off)
{
	if (b.format != WeightFormat::Fp8Block2D || b.ggml_type != GgmlType::Unknown ||
	    !b.materialized || b.n_planes != 2u || b.bits != 8u || ne0 == 0u)
		return false;

	const WeightPlane &p0 = b.planes[0];
	if (p0.dtype != PlaneDtype::F8E4M3 || p0.tile_row_phase != 0u ||
	    !plane_row_bounds_ok(p0, row_idx, ne0, w_off))
		return false;

	const WeightPlane &p1 = b.planes[1];
	if (!p1.data || !plane_dtype_is_fp8_scale(p1.dtype))
		return false;
	const uint64_t elem = static_cast<uint64_t>(plane_dtype_bytes(p1.dtype));
	if (elem == 0u)
		return false;

	switch (p1.layout) {
	case PlaneLayout::InputVec:
		if (p1.tile_row_phase != 0u || elem > p1.nbytes)
			return false;
		s_off = 0u;
		return true;

	case PlaneLayout::OutputVec: {
		if (p1.tile_row_phase != 0u || static_cast<uint64_t>(p1.row_bytes) != elem)
			return false;
		uint64_t off = 0u, end = 0u;
		if (!checked_mul_u64(row_idx, elem, off) || !checked_add_u64(off, elem, end) ||
		    end > static_cast<uint64_t>(p1.nbytes) ||
		    off > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return false;
		s_off = static_cast<size_t>(off);
		return true;
	}

	case PlaneLayout::Tiled2D: {
		if (p1.tile_r == 0u || p1.tile_k == 0u || p1.row_bytes == 0u ||
		    p1.tile_row_phase >= p1.tile_r)
			return false;
		const uint64_t tr = static_cast<uint64_t>(p1.tile_r);
		const uint64_t tk = static_cast<uint64_t>(p1.tile_k);
		const uint64_t sk = (ne0 / tk) + ((ne0 % tk) != 0u ? 1u : 0u);
		uint64_t s_row_need = 0u;
		if (sk == 0u || !checked_mul_u64(sk, elem, s_row_need) ||
		    static_cast<uint64_t>(p1.row_bytes) < s_row_need)
			return false;
		uint64_t eff_row = 0u;
		if (!checked_add_u64(row_idx, static_cast<uint64_t>(p1.tile_row_phase), eff_row))
			return false;
		const uint64_t sr = eff_row / tr;
		uint64_t off = 0u, end = 0u;
		if (!checked_mul_u64(sr, static_cast<uint64_t>(p1.row_bytes), off) ||
		    !checked_add_u64(off, s_row_need, end) ||
		    end > static_cast<uint64_t>(p1.nbytes) ||
		    off > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return false;
		s_off = static_cast<size_t>(off);
		return true;
	}

	default:
		return false;
	}
}

void fp8_dequant_row(const WeightBundle &b, uint64_t row_idx, uint64_t ne0, float *out)
{
	if (!out || ne0 == 0u)
		return;
	size_t w_off = 0u, s_off = 0u;
	if (!fp8_row_planes_bounds_ok(b, row_idx, ne0, w_off, s_off)) {
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}

	const auto &lut = fp8_e4m3fn_lut();
	const uint8_t *w_row = b.planes[0].data + w_off;
	const uint8_t *s_ptr = b.planes[1].data + s_off;
	const PlaneDtype s_dt = b.planes[1].dtype;

	if (b.planes[1].layout == PlaneLayout::Tiled2D) {
		const uint64_t tk = static_cast<uint64_t>(b.planes[1].tile_k);
		uint64_t kb = 0u;
		for (uint64_t k0 = 0u; k0 < ne0; k0 += tk, kb++) {
			const float s = read_plane_scalar_f32(s_ptr, s_dt, static_cast<size_t>(kb));
			const uint64_t k_end = (ne0 - k0 < tk) ? ne0 : (k0 + tk);
			for (uint64_t k = k0; k < k_end; k++)
				out[k] = lut[w_row[k]] * s;
		}
		return;
	}

	const float s = read_plane_scalar_f32(s_ptr, s_dt, 0u);
	for (uint64_t k = 0u; k < ne0; k++)
		out[k] = lut[w_row[k]] * s;
}

float fp8_dot_row(const WeightBundle &b, uint64_t row_idx, const float *x, uint64_t ne0)
{
	if (!x || ne0 == 0u)
		return 0.0f;
	size_t w_off = 0u, s_off = 0u;
	if (!fp8_row_planes_bounds_ok(b, row_idx, ne0, w_off, s_off))
		return 0.0f;

	const auto &lut = fp8_e4m3fn_lut();
	const uint8_t *w_row = b.planes[0].data + w_off;
	const uint8_t *s_ptr = b.planes[1].data + s_off;
	const PlaneDtype s_dt = b.planes[1].dtype;

	if (b.planes[1].layout == PlaneLayout::Tiled2D) {
		const uint64_t tk = static_cast<uint64_t>(b.planes[1].tile_k);
		float sum = 0.0f;
		uint64_t kb = 0u;
		for (uint64_t k0 = 0u; k0 < ne0; k0 += tk, kb++) {
			const float s = read_plane_scalar_f32(s_ptr, s_dt, static_cast<size_t>(kb));
			const uint64_t k_end = (ne0 - k0 < tk) ? ne0 : (k0 + tk);
			float blk_acc = 0.0f;
			for (uint64_t k = k0; k < k_end; k++)
				blk_acc += x[k] * lut[w_row[k]];
			sum += s * blk_acc;
		}
		return sum;
	}

	const float s = read_plane_scalar_f32(s_ptr, s_dt, 0u);
	float acc = 0.0f;
	for (uint64_t k = 0u; k < ne0; k++)
		acc += x[k] * lut[w_row[k]];
	return s * acc;
}

void fp8_plan_rows(const WeightBundle &src, uint64_t K, uint64_t R, uint64_t row_off,
                   uint64_t n_rows, WeightSlicePlan &out)
{
	out = WeightSlicePlan{};
	out.status = SlicePlanStatus::HardError;
	out.err_code = -EINVAL;

	if (src.format != WeightFormat::Fp8Block2D || src.ggml_type != GgmlType::Unknown ||
	    K == 0u || R == 0u || n_rows == 0u || row_off > R || n_rows > R - row_off)
		return;

	TensorView meta_tv{};
	meta_tv.format = WeightFormat::Fp8Block2D;
	meta_tv.type = GgmlType::Unknown;
	meta_tv.ndims = 2u;
	meta_tv.dims[0] = K;
	meta_tv.dims[1] = R;
	meta_tv.bundle = src;
	meta_tv.bundle.materialized = false;
	for (uint32_t p = 0u; p < meta_tv.bundle.n_planes && p < kMaxWeightPlanes; p++)
		meta_tv.bundle.planes[p].data = nullptr;
	if (fp8_validate_matrix(meta_tv, K, R) != 0)
		return;

	WeightBundle dst = meta_tv.bundle;
	for (uint32_t p = 0u; p < 2u; p++) {
		size_t byte_off = 0u, byte_len = 0u;
		uint16_t row_phase = 0u;
		const int s_rc =
			weight_plane_row_slice_span(meta_tv.bundle.planes[p], R, row_off, n_rows,
		                                    byte_off, byte_len, &row_phase);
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

const QuantCpuOps kFp8Block2DCpuOps = {
	WeightFormat::Fp8Block2D, "fp8_block2d",   &fp8_validate_matrix,
	&fp8_validate_expert,     &fp8_slice_rows, &fp8_slice_expert,
	&fp8_dequant_row,         &fp8_dot_row,    nullptr,
	&fp8_plan_rows,
};

} /* namespace */

float fp8_e4m3fn_to_f32(uint8_t b)
{
	const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
	const uint32_t e = static_cast<uint32_t>((b >> 3) & 0x0Fu);
	const uint32_t m = static_cast<uint32_t>(b & 0x07u);
	if (e == 0u) {
		const float val = static_cast<float>(m) * (1.0f / 512.0f);
		return s ? -val : val;
	}
	if (e == 15u && m == 7u) {
		const uint32_t bits = s | 0x7FC00000u;
		float out = 0.0f;
		std::memcpy(&out, &bits, sizeof(out));
		return out;
	}
	const uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

uint8_t f32_to_fp8_e4m3fn(float v)
{
	uint32_t u = 0u;
	std::memcpy(&u, &v, sizeof(u));
	const uint32_t sign = (u >> 24) & 0x80u;
	const uint32_t a = u & 0x7FFFFFFFu;
	if (a > 0x7F800000u)
		return static_cast<uint8_t>(sign | 0x7Fu);
	if (a < 0x3C800000u) {
		const uint32_t exp = a >> 23;
		if (exp < 117u)
			return static_cast<uint8_t>(sign);
		const uint32_t sig = (1u << 23) | (a & 0x7FFFFFu);
		const uint32_t shift = 141u - exp;
		const uint32_t half = 1u << (shift - 1u);
		const uint32_t rem = sig & ((1u << shift) - 1u);
		const uint32_t lsb = (sig >> shift) & 1u;
		const uint32_t sub =
			(sig >> shift) + ((rem > half || (rem == half && lsb != 0u)) ? 1u : 0u);
		return static_cast<uint8_t>(sign | sub);
	}
	const uint32_t rnd = a + 0x7FFFFu + ((a >> 20) & 1u);
	uint32_t code = (rnd - 0x3C000000u) >> 20;
	if (code > 0x7Eu)
		code = 0x7Eu;
	return static_cast<uint8_t>(sign | code);
}

const QuantCpuOps &fp8_block2d_cpu_ops()
{
	return kFp8Block2DCpuOps;
}

} /* namespace cinder */
