/*
 * Cinder: engine/quant_format.cpp
 *
 * Built-in CPU format handlers (GgmlBlock and native 3-plane zero-copy
 * MlxAffine) and extensible QuantCpuOps registry.
 */

#include "quant_format.h"
#include "ggml_dequant.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>

namespace cinder {
namespace {

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_add_overflow(a, b, &out);
}

inline float read_plane_scalar_f32(const uint8_t *base, PlaneDtype dt, size_t idx)
{
	if (dt == PlaneDtype::F32) {
		float v = 0.0f;
		std::memcpy(&v, base + idx * 4u, 4u);
		return v;
	}
	if (dt == PlaneDtype::F16)
		return f16_to_f32(read_u16_le(base + idx * 2u));
	if (dt == PlaneDtype::BF16)
		return bf16_to_f32(read_u16_le(base + idx * 2u));
	return 0.0f;
}

bool plane_row_bounds_ok(const WeightPlane &pl,
			 uint64_t row_idx,
			 uint64_t min_row_bytes,
			 size_t &out_offset)
{
	if (!pl.data || pl.layout != PlaneLayout::RowMajor ||
	    pl.row_bytes == 0u || static_cast<uint64_t>(pl.row_bytes) < min_row_bytes)
		return false;
	uint64_t row_off = 0u, row_end = 0u;
	if (!checked_mul_u64(row_idx, static_cast<uint64_t>(pl.row_bytes), row_off) ||
	    !checked_add_u64(row_off, min_row_bytes, row_end) ||
	    row_end > static_cast<uint64_t>(pl.nbytes) ||
	    row_off > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return false;
	out_offset = static_cast<size_t>(row_off);
	return true;
}

/* -------------------------------------------------------------------------- */
/* Built-in handler 1: WeightFormat::GgmlBlock (1-plane 1D GGML row blocks)   */
/* -------------------------------------------------------------------------- */

int ggml_validate_matrix(const TensorView &tv,
			 uint64_t expected_in,
			 uint64_t expected_out)
{
	if (tv.format != WeightFormat::GgmlBlock || !ggml_type_supported(tv.type))
		return -EINVAL;
	if (tv.ndims < 2u || tv.dims[0] != expected_in || tv.dims[1] != expected_out)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv.type, tv.dims[0]);
	uint64_t total_bytes = 0u;
	if (row_bytes == 0u ||
	    !checked_mul_u64(tv.dims[1], static_cast<uint64_t>(row_bytes), total_bytes))
		return -EINVAL;

	if (tv.bundle.n_planes > 0u) {
		if (tv.bundle.format != WeightFormat::GgmlBlock || tv.bundle.n_planes != 1u ||
		    tv.bundle.planes[0].layout != PlaneLayout::RowMajor ||
		    tv.bundle.planes[0].row_bytes != row_bytes ||
		    total_bytes > tv.bundle.planes[0].nbytes)
			return -EINVAL;
		if (tv.bundle.materialized && !tv.bundle.planes[0].data)
			return -EINVAL;
		return 0;
	}
	if (!tv.data || total_bytes > tv.nbytes)
		return -EINVAL;
	return 0;
}

int ggml_validate_expert(const TensorView &tv,
			 uint64_t expected_in,
			 uint64_t expected_out,
			 uint64_t expected_experts)
{
	if (tv.format != WeightFormat::GgmlBlock || !ggml_type_supported(tv.type))
		return -EINVAL;
	if (tv.ndims < 3u ||
	    tv.dims[0] != expected_in ||
	    tv.dims[1] != expected_out ||
	    tv.dims[2] != expected_experts)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv.type, expected_in);
	uint64_t exp_bytes = 0u, total_bytes = 0u;
	if (row_bytes == 0u ||
	    !checked_mul_u64(expected_out, static_cast<uint64_t>(row_bytes), exp_bytes) ||
	    !checked_mul_u64(exp_bytes, expected_experts, total_bytes))
		return -EINVAL;

	if (tv.bundle.n_planes > 0u) {
		if (tv.bundle.format != WeightFormat::GgmlBlock || tv.bundle.n_planes != 1u ||
		    tv.bundle.planes[0].layout != PlaneLayout::RowMajor ||
		    tv.bundle.planes[0].row_bytes != row_bytes ||
		    tv.bundle.planes[0].expert_stride != exp_bytes ||
		    total_bytes > tv.bundle.planes[0].nbytes)
			return -EINVAL;
		if (tv.bundle.materialized && !tv.bundle.planes[0].data)
			return -EINVAL;
		return 0;
	}
	if (!tv.data || total_bytes > tv.nbytes)
		return -EINVAL;
	return 0;
}

int ggml_slice_rows(const TensorView &mat,
		    uint64_t row_off,
		    uint64_t n_rows,
		    TensorView &out)
{
	const WeightBundle b = weight_bundle_from_tensor_view(mat);
	if (b.format != WeightFormat::GgmlBlock || !b.materialized ||
	    b.n_planes != 1u || !b.planes[0].data)
		return -EINVAL;
	if (mat.ndims < 2u || row_off > mat.dims[1] || n_rows > mat.dims[1] - row_off)
		return -EINVAL;
	const uint64_t rb = b.planes[0].row_bytes;
	uint64_t byte_off = 0u, slice_bytes = 0u;
	if (rb == 0u ||
	    !checked_mul_u64(row_off, rb, byte_off) ||
	    !checked_mul_u64(n_rows, rb, slice_bytes) ||
	    byte_off > b.planes[0].nbytes ||
	    slice_bytes > b.planes[0].nbytes - byte_off)
		return -EINVAL;

	TensorView res = mat;
	res.format   = WeightFormat::GgmlBlock;
	res.ndims    = 2u;
	res.dims[0]  = mat.dims[0];
	res.dims[1]  = n_rows;
	res.dims[2]  = 1u;
	res.dims[3]  = 1u;
	res.data     = b.planes[0].data + static_cast<size_t>(byte_off);
	res.nbytes   = static_cast<size_t>(slice_bytes);
	res.bundle   = b;
	res.bundle.materialized            = true;
	res.bundle.planes[0].data          = res.data;
	res.bundle.planes[0].nbytes        = res.nbytes;
	res.bundle.planes[0].expert_stride = static_cast<uint64_t>(res.nbytes);
	out = std::move(res);
	return 0;
}

int ggml_slice_expert(const TensorView &t3d,
		      uint32_t expert_idx,
		      uint64_t row_off,
		      uint64_t n_rows,
		      TensorView &out)
{
	const WeightBundle b = weight_bundle_from_tensor_view(t3d);
	if (b.format != WeightFormat::GgmlBlock || !b.materialized ||
	    b.n_planes != 1u || !b.planes[0].data)
		return -EINVAL;
	if (t3d.ndims < 3u || expert_idx >= t3d.dims[2])
		return -EINVAL;
	const uint64_t R    = t3d.dims[1];
	const uint64_t rows = (n_rows > 0u) ? n_rows : R;
	if (row_off > R || rows > R - row_off)
		return -EINVAL;

	const uint64_t rb = b.planes[0].row_bytes;
	uint64_t exp_bytes = 0u, exp_off = 0u, row_byte_off = 0u, slice_bytes = 0u;
	if (rb == 0u ||
	    !checked_mul_u64(R, rb, exp_bytes) ||
	    !checked_mul_u64(expert_idx, exp_bytes, exp_off) ||
	    !checked_mul_u64(row_off, rb, row_byte_off) ||
	    !checked_mul_u64(rows, rb, slice_bytes) ||
	    exp_off > b.planes[0].nbytes ||
	    row_byte_off > b.planes[0].nbytes - exp_off ||
	    slice_bytes > b.planes[0].nbytes - exp_off - row_byte_off)
		return -EINVAL;

	const size_t total_off = static_cast<size_t>(exp_off + row_byte_off);
	TensorView res{};
	res.name     = t3d.name;
	res.format   = WeightFormat::GgmlBlock;
	res.type     = t3d.type;
	res.ndims    = 2u;
	res.dims[0]  = t3d.dims[0];
	res.dims[1]  = rows;
	res.dims[2]  = 1u;
	res.dims[3]  = 1u;
	res.data     = b.planes[0].data + total_off;
	res.nbytes   = static_cast<size_t>(slice_bytes);
	res.bundle   = b;
	res.bundle.materialized            = true;
	res.bundle.planes[0].data          = res.data;
	res.bundle.planes[0].nbytes        = res.nbytes;
	res.bundle.planes[0].expert_stride = static_cast<uint64_t>(res.nbytes);
	out = std::move(res);
	return 0;
}

void ggml_dequant_row(const WeightBundle &b,
		      uint64_t row_idx,
		      uint64_t ne0,
		      float *out)
{
	if (!out || ne0 == 0u)
		return;
	const size_t need = ggml_row_nbytes(b.ggml_type, ne0);
	size_t row_off = 0u;
	if (b.format != WeightFormat::GgmlBlock || !b.materialized ||
	    b.n_planes < 1u || need == 0u ||
	    !plane_row_bounds_ok(b.planes[0], row_idx, need, row_off)) {
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
	dequantize_row(b.ggml_type, b.planes[0].data + row_off, ne0, out);
}

float ggml_dot_row(const WeightBundle &b,
		   uint64_t row_idx,
		   const float *x,
		   uint64_t ne0)
{
	if (!x || ne0 == 0u)
		return 0.0f;
	const size_t need = ggml_row_nbytes(b.ggml_type, ne0);
	size_t row_off = 0u;
	if (b.format != WeightFormat::GgmlBlock || !b.materialized ||
	    b.n_planes < 1u || need == 0u ||
	    !plane_row_bounds_ok(b.planes[0], row_idx, need, row_off))
		return 0.0f;

	const uint8_t *row_ptr = b.planes[0].data + row_off;
	float sum = 0.0f;

	switch (b.ggml_type) {
	case GgmlType::F32: {
		for (uint64_t i = 0; i < ne0; i++) {
			float w = 0.0f;
			std::memcpy(&w, row_ptr + i * 4u, 4u);
			sum += x[i] * w;
		}
		return sum;
	}

	case GgmlType::F16:
		for (uint64_t i = 0; i < ne0; i++)
			sum += x[i] * f16_to_f32(read_u16_le(row_ptr + i * 2u));
		return sum;

	case GgmlType::BF16:
		for (uint64_t i = 0; i < ne0; i++)
			sum += x[i] * bf16_to_f32(read_u16_le(row_ptr + i * 2u));
		return sum;

	case GgmlType::Q4_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
			const uint8_t *blk = row_ptr + blk_i * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			const float *xb = x + blk_i * 32u;
			float bsum = 0.0f;
			for (int l = 0; l < 16; l++) {
				const int q0 = static_cast<int>(qs[l] & 0x0Fu) - 8;
				const int q1 = static_cast<int>(qs[l] >> 4) - 8;
				bsum += xb[l]      * static_cast<float>(q0) +
					xb[l + 16] * static_cast<float>(q1);
			}
			sum += d * bsum;
		}
		return sum;
	}

	case GgmlType::Q5_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
			const uint8_t *blk = row_ptr + blk_i * 22u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint32_t qh = read_u32_le(blk + 2u);
			const uint8_t *qs = blk + 6u;
			const float *xb = x + blk_i * 32u;
			float bsum = 0.0f;
			for (int l = 0; l < 16; l++) {
				const uint32_t xh0 = ((qh >> l) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (l + 16)) & 1u) << 4;
				const int q0 = static_cast<int>((qs[l] & 0x0Fu) | xh0) - 16;
				const int q1 = static_cast<int>((qs[l] >> 4) | xh1) - 16;
				bsum += xb[l]      * static_cast<float>(q0) +
					xb[l + 16] * static_cast<float>(q1);
			}
			sum += d * bsum;
		}
		return sum;
	}

	case GgmlType::Q5_1: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
			const uint8_t *blk = row_ptr + blk_i * 24u;
			const float d = f16_to_f32(read_u16_le(blk));
			const float m = f16_to_f32(read_u16_le(blk + 2u));
			const uint32_t qh = read_u32_le(blk + 4u);
			const uint8_t *qs = blk + 8u;
			const float *xb = x + blk_i * 32u;
			for (int l = 0; l < 16; l++) {
				const uint32_t xh0 = ((qh >> l) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (l + 16)) & 1u) << 4;
				const uint32_t q0 = (qs[l] & 0x0Fu) | xh0;
				const uint32_t q1 = (qs[l] >> 4) | xh1;
				sum += xb[l]      * (d * static_cast<float>(q0) + m) +
				       xb[l + 16] * (d * static_cast<float>(q1) + m);
			}
		}
		return sum;
	}

	case GgmlType::IQ4_NL: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
			const uint8_t *blk = row_ptr + blk_i * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			const float *xb = x + blk_i * 32u;
			float bsum = 0.0f;
			for (int l = 0; l < 16; l++) {
				bsum += xb[l]      * static_cast<float>(kvalues_iq4nl[qs[l] & 0x0Fu]) +
					xb[l + 16] * static_cast<float>(kvalues_iq4nl[qs[l] >> 4]);
			}
			sum += d * bsum;
		}
		return sum;
	}

	case GgmlType::Q8_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
			const uint8_t *blk = row_ptr + blk_i * 34u;
			const float d = f16_to_f32(read_u16_le(blk));
			const auto *qs = reinterpret_cast<const int8_t *>(blk + 2u);
			const float *xb = x + blk_i * 32u;
			float bsum = 0.0f;
			for (int i = 0; i < 32; i++)
				bsum += xb[i] * static_cast<float>(qs[i]);
			sum += d * bsum;
		}
		return sum;
	}

	case GgmlType::Q4_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
			const uint8_t *blk = row_ptr + blk_i * 144u;
			const float d    = f16_to_f32(read_u16_le(blk));
			const float dmin = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs     = blk + 16u;
			const float *xb = x + blk_i * 256u;

			int is = 0;
			const uint8_t *q = qs;
			for (int j = 0; j < 256; j += 64) {
				uint8_t sc = 0, m = 0;
				get_scale_min_k4(is + 0, scales, sc, m);
				const float d1 = d * static_cast<float>(sc);
				const float m1 = dmin * static_cast<float>(m);
				get_scale_min_k4(is + 1, scales, sc, m);
				const float d2 = d * static_cast<float>(sc);
				const float m2 = dmin * static_cast<float>(m);

				for (int l = 0; l < 32; l++)
					sum += xb[j + l] * (d1 * static_cast<float>(q[l] & 0x0Fu) - m1);
				for (int l = 0; l < 32; l++)
					sum += xb[j + 32 + l] * (d2 * static_cast<float>(q[l] >> 4) - m2);

				q += 32;
				is += 2;
			}
		}
		return sum;
	}

	case GgmlType::Q5_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
			const uint8_t *blk = row_ptr + blk_i * 176u;
			const float d    = f16_to_f32(read_u16_le(blk));
			const float dmin = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh     = blk + 16u;
			const uint8_t *ql     = blk + 48u;
			const float *xb = x + blk_i * 256u;

			int is = 0;
			uint8_t u1 = 1u;
			uint8_t u2 = 2u;
			for (int j = 0; j < 256; j += 64) {
				uint8_t sc = 0, m = 0;
				get_scale_min_k4(is + 0, scales, sc, m);
				const float d1 = d * static_cast<float>(sc);
				const float m1 = dmin * static_cast<float>(m);
				get_scale_min_k4(is + 1, scales, sc, m);
				const float d2 = d * static_cast<float>(sc);
				const float m2 = dmin * static_cast<float>(m);

				for (int l = 0; l < 32; l++) {
					const uint32_t v = static_cast<uint32_t>(ql[l] & 0x0Fu) +
							   ((qh[l] & u1) ? 16u : 0u);
					sum += xb[j + l] * (d1 * static_cast<float>(v) - m1);
				}
				for (int l = 0; l < 32; l++) {
					const uint32_t v = static_cast<uint32_t>(ql[l] >> 4) +
							   ((qh[l] & u2) ? 16u : 0u);
					sum += xb[j + 32 + l] * (d2 * static_cast<float>(v) - m2);
				}

				ql += 32;
				is += 2;
				u1 <<= 2;
				u2 <<= 2;
			}
		}
		return sum;
	}

	case GgmlType::Q6_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
			const uint8_t *blk = row_ptr + blk_i * 210u;
			const uint8_t *ql = blk;
			const uint8_t *qh = blk + 128u;
			const auto    *sc = reinterpret_cast<const int8_t *>(blk + 192u);
			const float    d  = f16_to_f32(read_u16_le(blk + 208u));
			const float *xb = x + blk_i * 256u;

			for (int n = 0; n < 256; n += 128) {
				const uint8_t *qlp = ql + (n / 128) * 64;
				const uint8_t *qhp = qh + (n / 128) * 32;
				const int8_t  *scp = sc + (n / 128) * 8;
				const float   *xn  = xb + n;
				for (int l = 0; l < 32; l++) {
					const int is = l / 16;
					const int q1 = static_cast<int>((qlp[l] & 0x0Fu) |
									(((qhp[l] >> 0) & 3u) << 4)) - 32;
					const int q2 = static_cast<int>((qlp[l + 32] & 0x0Fu) |
									(((qhp[l] >> 2) & 3u) << 4)) - 32;
					const int q3 = static_cast<int>((qlp[l] >> 4) |
									(((qhp[l] >> 4) & 3u) << 4)) - 32;
					const int q4 = static_cast<int>((qlp[l + 32] >> 4) |
									(((qhp[l] >> 6) & 3u) << 4)) - 32;

					sum += xn[l + 0]  * (d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1));
					sum += xn[l + 32] * (d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2));
					sum += xn[l + 64] * (d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3));
					sum += xn[l + 96] * (d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4));
				}
			}
		}
		return sum;
	}

	default:
		return 0.0f;
	}
}

/* -------------------------------------------------------------------------- */
/* Built-in handler 2: WeightFormat::MlxAffine (native zero-copy 3 planes)    */
/*   planes[0]: packed U32 weights  [R, K / (32/bits)]                        */
/*   planes[1]: native F16/BF16/F32 scales [R, K / group_size]                */
/*   planes[2]: native F16/BF16/F32 biases [R, K / group_size]                */
/* -------------------------------------------------------------------------- */

bool mlx_row_planes_bounds_ok(const WeightBundle &b,
			      uint64_t row_idx,
			      uint64_t ne0,
			      size_t &w_off,
			      size_t &s_off,
			      size_t &bi_off)
{
	if (b.format != WeightFormat::MlxAffine || !b.materialized || b.n_planes != 3u)
		return false;
	if ((b.bits != 4u && b.bits != 8u) ||
	    (b.group_size != 32u && b.group_size != 64u && b.group_size != 128u))
		return false;
	if (ne0 == 0u || (ne0 % b.group_size) != 0u)
		return false;
	if (b.planes[0].dtype != PlaneDtype::U32 ||
	    !plane_dtype_is_float(b.planes[1].dtype) ||
	    !plane_dtype_is_float(b.planes[2].dtype))
		return false;

	const uint64_t pack   = 32u / b.bits;
	const uint64_t w_need = (ne0 / pack) * 4u;
	const uint64_t nb     = ne0 / b.group_size;
	const uint64_t s_need = nb * plane_dtype_bytes(b.planes[1].dtype);
	const uint64_t b_need = nb * plane_dtype_bytes(b.planes[2].dtype);

	return plane_row_bounds_ok(b.planes[0], row_idx, w_need, w_off) &&
	       plane_row_bounds_ok(b.planes[1], row_idx, s_need, s_off) &&
	       plane_row_bounds_ok(b.planes[2], row_idx, b_need, bi_off);
}

bool mlx_bundle_geometry_valid(const WeightBundle &b,
			       uint64_t expected_in,
			       uint64_t total_rows,
			       bool require_materialized)
{
	if (b.format != WeightFormat::MlxAffine || b.n_planes != 3u)
		return false;
	if (require_materialized && !b.materialized)
		return false;
	if ((b.bits != 4u && b.bits != 8u) ||
	    (b.group_size != 32u && b.group_size != 64u && b.group_size != 128u))
		return false;
	if (expected_in == 0u || (expected_in % b.group_size) != 0u)
		return false;

	const uint64_t pack = 32u / b.bits;
	if ((expected_in % pack) != 0u)
		return false;

	const uint64_t expected_w_rb = (expected_in / pack) * 4u;
	const uint64_t n_groups      = expected_in / b.group_size;

	if (b.planes[0].dtype != PlaneDtype::U32 ||
	    !plane_dtype_is_float(b.planes[1].dtype) ||
	    !plane_dtype_is_float(b.planes[2].dtype))
		return false;

	const uint64_t expected_s_rb = n_groups * plane_dtype_bytes(b.planes[1].dtype);
	const uint64_t expected_b_rb = n_groups * plane_dtype_bytes(b.planes[2].dtype);

	if (b.planes[0].row_bytes != expected_w_rb ||
	    b.planes[1].row_bytes != expected_s_rb ||
	    b.planes[2].row_bytes != expected_b_rb)
		return false;

	for (uint32_t p = 0u; p < 3u; p++) {
		uint64_t need = 0u;
		if (b.planes[p].layout != PlaneLayout::RowMajor)
			return false;
		if ((require_materialized || b.materialized) && !b.planes[p].data)
			return false;
		if (!checked_mul_u64(total_rows, b.planes[p].row_bytes, need) ||
		    need > b.planes[p].nbytes)
			return false;
	}
	return true;
}

int mlx_validate_matrix(const TensorView &tv,
			uint64_t expected_in,
			uint64_t expected_out)
{
	if (tv.format != WeightFormat::MlxAffine || tv.ndims < 2u ||
	    tv.dims[0] != expected_in || tv.dims[1] != expected_out)
		return -EINVAL;
	return mlx_bundle_geometry_valid(tv.bundle, expected_in, expected_out, false) ? 0 : -EINVAL;
}

int mlx_validate_expert(const TensorView &tv,
			uint64_t expected_in,
			uint64_t expected_out,
			uint64_t expected_experts)
{
	if (tv.format != WeightFormat::MlxAffine || tv.ndims < 3u ||
	    tv.dims[0] != expected_in ||
	    tv.dims[1] != expected_out ||
	    tv.dims[2] != expected_experts)
		return -EINVAL;
	uint64_t total_rows = 0u;
	if (!checked_mul_u64(expected_out, expected_experts, total_rows))
		return -EINVAL;
	if (!mlx_bundle_geometry_valid(tv.bundle, expected_in, total_rows, false))
		return -EINVAL;
	for (uint32_t p = 0u; p < 3u; p++) {
		uint64_t exp_stride = 0u;
		if (!checked_mul_u64(expected_out, tv.bundle.planes[p].row_bytes, exp_stride) ||
		    tv.bundle.planes[p].expert_stride != exp_stride)
			return -EINVAL;
	}
	return 0;
}

int mlx_slice_rows(const TensorView &mat,
		   uint64_t row_off,
		   uint64_t n_rows,
		   TensorView &out)
{
	if (mat.format != WeightFormat::MlxAffine || mat.ndims < 2u ||
	    row_off > mat.dims[1] || n_rows > mat.dims[1] - row_off)
		return -EINVAL;
	if (!mlx_bundle_geometry_valid(mat.bundle, mat.dims[0], mat.dims[1], true))
		return -EINVAL;

	TensorView res = mat;
	res.ndims   = 2u;
	res.dims[0] = mat.dims[0];
	res.dims[1] = n_rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle.materialized = true;

	for (uint32_t p = 0u; p < 3u; p++) {
		const WeightPlane &src = mat.bundle.planes[p];
		uint64_t byte_off = 0u, slice_bytes = 0u;
		if (!checked_mul_u64(row_off, src.row_bytes, byte_off) ||
		    !checked_mul_u64(n_rows, src.row_bytes, slice_bytes) ||
		    byte_off > src.nbytes || slice_bytes > src.nbytes - byte_off)
			return -EINVAL;
		res.bundle.planes[p].data          = src.data + static_cast<size_t>(byte_off);
		res.bundle.planes[p].nbytes        = static_cast<size_t>(slice_bytes);
		res.bundle.planes[p].expert_stride = slice_bytes;
	}
	res.data   = res.bundle.planes[0].data;
	res.nbytes = res.bundle.planes[0].nbytes;
	out = std::move(res);
	return 0;
}

int mlx_slice_expert(const TensorView &t3d,
		     uint32_t expert_idx,
		     uint64_t row_off,
		     uint64_t n_rows,
		     TensorView &out)
{
	if (t3d.format != WeightFormat::MlxAffine || t3d.ndims < 3u ||
	    expert_idx >= t3d.dims[2])
		return -EINVAL;
	const uint64_t R    = t3d.dims[1];
	const uint64_t rows = (n_rows > 0u) ? n_rows : R;
	if (row_off > R || rows > R - row_off)
		return -EINVAL;
	uint64_t total_rows = 0u;
	if (!checked_mul_u64(t3d.dims[1], t3d.dims[2], total_rows) ||
	    !mlx_bundle_geometry_valid(t3d.bundle, t3d.dims[0], total_rows, true))
		return -EINVAL;

	TensorView res{};
	res.name    = t3d.name;
	res.format  = WeightFormat::MlxAffine;
	res.type    = t3d.type;
	res.ndims   = 2u;
	res.dims[0] = t3d.dims[0];
	res.dims[1] = rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle  = t3d.bundle;
	res.bundle.materialized = true;

	for (uint32_t p = 0u; p < 3u; p++) {
		const WeightPlane &src = t3d.bundle.planes[p];
		uint64_t expected_exp_stride = 0u;
		if (!checked_mul_u64(R, src.row_bytes, expected_exp_stride) ||
		    src.expert_stride != expected_exp_stride)
			return -EINVAL;
		uint64_t exp_off = 0u, row_byte_off = 0u, slice_bytes = 0u;
		if (!checked_mul_u64(expert_idx, src.expert_stride, exp_off) ||
		    !checked_mul_u64(row_off, src.row_bytes, row_byte_off) ||
		    !checked_mul_u64(rows, src.row_bytes, slice_bytes) ||
		    exp_off > src.nbytes ||
		    row_byte_off > src.nbytes - exp_off ||
		    slice_bytes > src.nbytes - exp_off - row_byte_off)
			return -EINVAL;
		res.bundle.planes[p].data          = src.data + static_cast<size_t>(exp_off + row_byte_off);
		res.bundle.planes[p].nbytes        = static_cast<size_t>(slice_bytes);
		res.bundle.planes[p].expert_stride = slice_bytes;
	}
	res.data   = res.bundle.planes[0].data;
	res.nbytes = res.bundle.planes[0].nbytes;
	out = std::move(res);
	return 0;
}

void mlx_dequant_row(const WeightBundle &b,
		     uint64_t row_idx,
		     uint64_t ne0,
		     float *out)
{
	if (!out || ne0 == 0u)
		return;
	size_t w_off = 0u, s_off = 0u, bi_off = 0u;
	if (!mlx_row_planes_bounds_ok(b, row_idx, ne0, w_off, s_off, bi_off)) {
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
	const uint32_t gs      = b.group_size;
	const uint64_t nb      = ne0 / gs;
	const uint8_t *w_row   = b.planes[0].data + w_off;
	const uint8_t *s_row   = b.planes[1].data + s_off;
	const uint8_t *bi_row  = b.planes[2].data + bi_off;
	const PlaneDtype s_dt  = b.planes[1].dtype;
	const PlaneDtype bi_dt = b.planes[2].dtype;

	if (b.bits == 4u) {
		const uint32_t n_words = gs / 8u;
		for (uint64_t g = 0; g < nb; g++) {
			const float sc = read_plane_scalar_f32(s_row, s_dt, static_cast<size_t>(g));
			const float bi = read_plane_scalar_f32(bi_row, bi_dt, static_cast<size_t>(g));
			const uint8_t *wg = w_row + static_cast<size_t>(g * n_words) * 4u;
			float *dst = out + g * gs;
			for (uint32_t w = 0; w < n_words; w++) {
				const uint32_t word = read_u32_le(wg + w * 4u);
				for (uint32_t j = 0; j < 8u; j++) {
					const uint32_t q = (word >> (j * 4u)) & 0xFu;
					dst[w * 8u + j] = std::fmaf(static_cast<float>(q), sc, bi);
				}
			}
		}
	} else {
		const uint32_t n_words = gs / 4u;
		for (uint64_t g = 0; g < nb; g++) {
			const float sc = read_plane_scalar_f32(s_row, s_dt, static_cast<size_t>(g));
			const float bi = read_plane_scalar_f32(bi_row, bi_dt, static_cast<size_t>(g));
			const uint8_t *wg = w_row + static_cast<size_t>(g * n_words) * 4u;
			float *dst = out + g * gs;
			for (uint32_t w = 0; w < n_words; w++) {
				const uint32_t word = read_u32_le(wg + w * 4u);
				for (uint32_t j = 0; j < 4u; j++) {
					const uint32_t q = (word >> (j * 8u)) & 0xFFu;
					dst[w * 4u + j] = std::fmaf(static_cast<float>(q), sc, bi);
				}
			}
		}
	}
}

float mlx_dot_row(const WeightBundle &b,
		  uint64_t row_idx,
		  const float *x,
		  uint64_t ne0)
{
	if (!x || ne0 == 0u)
		return 0.0f;
	size_t w_off = 0u, s_off = 0u, bi_off = 0u;
	if (!mlx_row_planes_bounds_ok(b, row_idx, ne0, w_off, s_off, bi_off))
		return 0.0f;

	const uint32_t gs      = b.group_size;
	const uint64_t nb      = ne0 / gs;
	const uint8_t *w_row   = b.planes[0].data + w_off;
	const uint8_t *s_row   = b.planes[1].data + s_off;
	const uint8_t *bi_row  = b.planes[2].data + bi_off;
	const PlaneDtype s_dt  = b.planes[1].dtype;
	const PlaneDtype bi_dt = b.planes[2].dtype;
	float sum = 0.0f;

	if (b.bits == 4u) {
		const uint32_t n_words = gs / 8u;
		for (uint64_t g = 0; g < nb; g++) {
			const float sc = read_plane_scalar_f32(s_row, s_dt, static_cast<size_t>(g));
			const float bi = read_plane_scalar_f32(bi_row, bi_dt, static_cast<size_t>(g));
			const uint8_t *wg = w_row + static_cast<size_t>(g * n_words) * 4u;
			const float *xb = x + g * gs;
			float acc_q = 0.0f;
			float acc_x = 0.0f;
			for (uint32_t w = 0; w < n_words; w++) {
				const uint32_t word = read_u32_le(wg + w * 4u);
				const float *xw = xb + w * 8u;
				for (uint32_t j = 0; j < 8u; j++) {
					const uint32_t q = (word >> (j * 4u)) & 0xFu;
					acc_q += xw[j] * static_cast<float>(q);
					acc_x += xw[j];
				}
			}
			sum += sc * acc_q + bi * acc_x;
		}
	} else {
		const uint32_t n_words = gs / 4u;
		for (uint64_t g = 0; g < nb; g++) {
			const float sc = read_plane_scalar_f32(s_row, s_dt, static_cast<size_t>(g));
			const float bi = read_plane_scalar_f32(bi_row, bi_dt, static_cast<size_t>(g));
			const uint8_t *wg = w_row + static_cast<size_t>(g * n_words) * 4u;
			const float *xb = x + g * gs;
			float acc_q = 0.0f;
			float acc_x = 0.0f;
			for (uint32_t w = 0; w < n_words; w++) {
				const uint32_t word = read_u32_le(wg + w * 4u);
				const float *xw = xb + w * 4u;
				for (uint32_t j = 0; j < 4u; j++) {
					const uint32_t q = (word >> (j * 8u)) & 0xFFu;
					acc_q += xw[j] * static_cast<float>(q);
					acc_x += xw[j];
				}
			}
			sum += sc * acc_q + bi * acc_x;
		}
	}
	return sum;
}

const QuantCpuOps kGgmlCpuOps = {
	WeightFormat::GgmlBlock,
	"ggml_block",
	&ggml_validate_matrix,
	&ggml_validate_expert,
	&ggml_slice_rows,
	&ggml_slice_expert,
	&ggml_dequant_row,
	&ggml_dot_row,
};

const QuantCpuOps kMlxCpuOps = {
	WeightFormat::MlxAffine,
	"mlx_affine",
	&mlx_validate_matrix,
	&mlx_validate_expert,
	&mlx_slice_rows,
	&mlx_slice_expert,
	&mlx_dequant_row,
	&mlx_dot_row,
};

struct CustomQuantRegistry {
	static constexpr size_t kMaxCustom = 16u;
	std::mutex  mu;
	QuantCpuOps entries[kMaxCustom]{};
	size_t      count = 0u;
};

CustomQuantRegistry &custom_registry()
{
	static CustomQuantRegistry reg;
	return reg;
}

} /* namespace */

const QuantCpuOps *find_quant_cpu_ops(WeightFormat fmt)
{
	if (fmt == WeightFormat::GgmlBlock)
		return &kGgmlCpuOps;
	if (fmt == WeightFormat::MlxAffine)
		return &kMlxCpuOps;
	CustomQuantRegistry &reg = custom_registry();
	std::lock_guard<std::mutex> lk(reg.mu);
	for (size_t i = 0u; i < reg.count; i++) {
		if (reg.entries[i].format == fmt)
			return &reg.entries[i];
	}
	return nullptr;
}

int register_quant_cpu_ops(const QuantCpuOps *ops)
{
	if (!ops || ops->format == WeightFormat::Unknown ||
	    !ops->validate_matrix || !ops->validate_expert ||
	    !ops->slice_rows || !ops->slice_expert ||
	    !ops->dequant_row || !ops->dot_row)
		return -EINVAL;
	if (ops->format == WeightFormat::GgmlBlock || ops->format == WeightFormat::MlxAffine)
		return -EEXIST;
	CustomQuantRegistry &reg = custom_registry();
	std::lock_guard<std::mutex> lk(reg.mu);
	for (size_t i = 0u; i < reg.count; i++) {
		if (reg.entries[i].format == ops->format)
			return -EEXIST;
	}
	if (reg.count >= CustomQuantRegistry::kMaxCustom)
		return -ENOSPC;
	reg.entries[reg.count++] = *ops;
	return 0;
}

WeightBundle weight_bundle_from_tensor_view(const TensorView &tv)
{
	if (tv.bundle.n_planes > 0u)
		return tv.bundle;
	WeightBundle b{};
	b.format       = tv.format;
	b.ggml_type    = tv.type;
	b.materialized = (tv.data != nullptr);
	if (tv.format == WeightFormat::GgmlBlock && tv.data && tv.dims[0] > 0u) {
		const size_t rb = ggml_row_nbytes(tv.type, tv.dims[0]);
		if (rb > 0u && rb <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
			uint64_t exp_stride = static_cast<uint64_t>(tv.nbytes);
			if (tv.ndims >= 3u) {
				if (!checked_mul_u64(tv.dims[1], static_cast<uint64_t>(rb), exp_stride))
					return b;
			}
			b.n_planes                = 1u;
			b.planes[0].data          = tv.data;
			b.planes[0].nbytes        = tv.nbytes;
			b.planes[0].row_bytes     = static_cast<uint32_t>(rb);
			b.planes[0].expert_stride = exp_stride;
			b.planes[0].dtype         = PlaneDtype::RawBlock;
		}
	}
	return b;
}

int load_weight_f32(const TensorView *tv, std::vector<float> &out)
{
	if (!tv)
		return -EINVAL;
	const WeightBundle wb = weight_bundle_from_tensor_view(*tv);
	if (!wb.materialized || wb.n_planes == 0u)
		return -EINVAL;
	const uint64_t ne0 = tv->dims[0];
	const uint64_t nelements = tv->nelements();
	if (ne0 == 0u || (nelements % ne0) != 0u ||
	    nelements > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return -EINVAL;
	const uint64_t nrows = nelements / ne0;
	if (wb.format == WeightFormat::GgmlBlock) {
		const size_t rb = ggml_row_nbytes(wb.ggml_type, ne0);
		uint64_t need = 0u;
		if (rb == 0u || !checked_mul_u64(nrows, static_cast<uint64_t>(rb), need) ||
		    need > wb.planes[0].nbytes || !wb.planes[0].data)
			return -EINVAL;
	} else if (wb.format == WeightFormat::MlxAffine) {
		if (!mlx_bundle_geometry_valid(wb, ne0, nrows, true))
			return -EINVAL;
	} else {
		if (!find_quant_cpu_ops(wb.format))
			return -ENOTSUP;
	}

	out.resize(static_cast<size_t>(nelements));
	for (uint64_t r = 0u; r < nrows; r++)
		dequant_weight_row(wb, r, ne0, out.data() + r * ne0);
	return 0;
}

int weight_plane_byte_span(const WeightPlane &pl,
			   uint64_t rows,
			   bool is_expert,
			   uint64_t &out_bytes)
{
	out_bytes = 0u;
	if (rows == 0u)
		return -EINVAL;

	switch (pl.layout) {
	case PlaneLayout::RowMajor:
	case PlaneLayout::OutputVec: {
		if (pl.row_bytes == 0u)
			return -EINVAL;
		uint64_t bytes = 0u;
		if (!checked_mul_u64(rows, static_cast<uint64_t>(pl.row_bytes), bytes) ||
		    bytes == 0u || bytes > pl.nbytes)
			return -EINVAL;
		out_bytes = bytes;
		return 0;
	}

	case PlaneLayout::Tiled2D: {
		if (pl.tile_r == 0u || pl.tile_k == 0u || pl.row_bytes == 0u ||
		    pl.tile_row_phase >= pl.tile_r)
			return -EINVAL;
		const uint64_t tr = static_cast<uint64_t>(pl.tile_r);
		uint64_t eff_rows = 0u;
		if (!checked_add_u64(static_cast<uint64_t>(pl.tile_row_phase), rows, eff_rows))
			return -EINVAL;
		const uint64_t tile_rows = (eff_rows / tr) + ((eff_rows % tr) != 0u ? 1u : 0u);
		uint64_t bytes = 0u;
		if (tile_rows == 0u ||
		    !checked_mul_u64(tile_rows, static_cast<uint64_t>(pl.row_bytes), bytes) ||
		    bytes == 0u || bytes > pl.nbytes)
			return -EINVAL;
		out_bytes = bytes;
		return 0;
	}

	case PlaneLayout::InputVec:
	case PlaneLayout::OpaqueBlob: {
		if (pl.nbytes == 0u)
			return -EINVAL;
		if (is_expert && pl.expert_stride > 0u) {
			if (pl.expert_stride > pl.nbytes)
				return -EINVAL;
			out_bytes = pl.expert_stride;
			return 0;
		}
		out_bytes = static_cast<uint64_t>(pl.nbytes);
		return 0;
	}
	}
	return -EINVAL;
}

int weight_plane_row_slice_span(const WeightPlane &pl,
				uint64_t total_rows,
				uint64_t row_off,
				uint64_t n_rows,
				size_t &out_byte_off,
				size_t &out_byte_len,
				uint16_t *out_row_phase)
{
	out_byte_off = 0u;
	out_byte_len = 0u;
	if (out_row_phase)
		*out_row_phase = 0u;
	if (total_rows == 0u || n_rows == 0u || row_off > total_rows || n_rows > total_rows - row_off)
		return -EINVAL;

	switch (pl.layout) {
	case PlaneLayout::RowMajor:
	case PlaneLayout::OutputVec: {
		if (pl.row_bytes == 0u)
			return -EINVAL;
		uint64_t off = 0u, len = 0u, end = 0u;
		if (!checked_mul_u64(row_off, static_cast<uint64_t>(pl.row_bytes), off) ||
		    !checked_mul_u64(n_rows, static_cast<uint64_t>(pl.row_bytes), len) ||
		    len == 0u || off > UINT64_MAX - len)
			return -EINVAL;
		end = off + len;
		if (end > pl.nbytes ||
		    off > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
		    len > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		out_byte_off = static_cast<size_t>(off);
		out_byte_len = static_cast<size_t>(len);
		return 0;
	}

	case PlaneLayout::Tiled2D: {
		if (pl.tile_r == 0u || pl.tile_k == 0u || pl.row_bytes == 0u ||
		    pl.tile_row_phase >= pl.tile_r)
			return -EINVAL;
		const uint64_t tr = static_cast<uint64_t>(pl.tile_r);
		uint64_t tile_off  = 0u;
		uint64_t tile_cnt  = 0u;
		uint64_t new_phase = 0u;
		if (!out_row_phase) {
			if (pl.tile_row_phase != 0u || (row_off % tr) != 0u)
				return -EINVAL;
			if ((n_rows % tr) != 0u && (row_off + n_rows) != total_rows)
				return -EINVAL;
			tile_off = row_off / tr;
			tile_cnt = (n_rows / tr) + ((n_rows % tr) != 0u ? 1u : 0u);
		} else {
			uint64_t abs_off = 0u, span_rows = 0u;
			if (!checked_add_u64(static_cast<uint64_t>(pl.tile_row_phase), row_off, abs_off))
				return -EINVAL;
			tile_off  = abs_off / tr;
			new_phase = abs_off % tr;
			if (!checked_add_u64(new_phase, n_rows, span_rows))
				return -EINVAL;
			tile_cnt = (span_rows / tr) + ((span_rows % tr) != 0u ? 1u : 0u);
		}
		uint64_t off = 0u, len = 0u, end = 0u;
		if (tile_cnt == 0u ||
		    !checked_mul_u64(tile_off, static_cast<uint64_t>(pl.row_bytes), off) ||
		    !checked_mul_u64(tile_cnt, static_cast<uint64_t>(pl.row_bytes), len) ||
		    len == 0u || off > UINT64_MAX - len)
			return -EINVAL;
		end = off + len;
		if (end > pl.nbytes ||
		    off > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
		    len > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		out_byte_off = static_cast<size_t>(off);
		out_byte_len = static_cast<size_t>(len);
		if (out_row_phase)
			*out_row_phase = static_cast<uint16_t>(new_phase);
		return 0;
	}

	case PlaneLayout::InputVec: {
		if (pl.nbytes == 0u)
			return -EINVAL;
		out_byte_off = 0u;
		out_byte_len = pl.nbytes;
		return 0;
	}

	case PlaneLayout::OpaqueBlob:
		return -ENOTSUP;
	}
	return -EINVAL;
}

int weight_plane_expert_slice_span(const WeightPlane &pl,
				   uint64_t rows,
				   uint32_t exp_start,
				   uint32_t n_local,
				   uint64_t &out_exp_stride,
				   size_t &out_byte_off,
				   size_t &out_byte_len)
{
	out_exp_stride = 0u;
	out_byte_off   = 0u;
	out_byte_len   = 0u;
	if (rows == 0u)
		return -EINVAL;

	if (pl.layout == PlaneLayout::InputVec || pl.layout == PlaneLayout::OpaqueBlob) {
		if (pl.nbytes == 0u)
			return -EINVAL;
		if (pl.expert_stride == 0u) {
			/* Shared single auxiliary vector / blob across all experts. */
			out_exp_stride = 0u;
			out_byte_off   = 0u;
			out_byte_len   = (n_local == 0u) ? 0u : pl.nbytes;
			return 0;
		}
		if (pl.expert_stride > pl.nbytes)
			return -EINVAL;
		uint64_t off = 0u, len = 0u;
		if (!checked_mul_u64(static_cast<uint64_t>(exp_start), pl.expert_stride, off) ||
		    !checked_mul_u64(static_cast<uint64_t>(n_local), pl.expert_stride, len) ||
		    off > pl.nbytes || len > pl.nbytes - off ||
		    off > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
		    len > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		out_exp_stride = pl.expert_stride;
		out_byte_off   = (n_local == 0u) ? 0u : static_cast<size_t>(off);
		out_byte_len   = static_cast<size_t>(len);
		return 0;
	}

	uint64_t min_stride = 0u;
	int rc = weight_plane_byte_span(pl, rows, /*is_expert=*/true, min_stride);
	if (rc != 0)
		return rc;

	const uint64_t stride = (pl.expert_stride > 0u) ? pl.expert_stride : min_stride;
	if (stride < min_stride || stride > pl.nbytes)
		return -EINVAL;

	uint64_t off = 0u, len = 0u;
	if (!checked_mul_u64(static_cast<uint64_t>(exp_start), stride, off) ||
	    !checked_mul_u64(static_cast<uint64_t>(n_local), stride, len) ||
	    off > pl.nbytes || len > pl.nbytes - off ||
	    off > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
	    len > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return -EINVAL;

	out_exp_stride = stride;
	out_byte_off   = (n_local == 0u) ? 0u : static_cast<size_t>(off);
	out_byte_len   = static_cast<size_t>(len);
	return 0;
}

int validate_weight_matrix(const TensorView *tv,
			   uint64_t expected_in,
			   uint64_t expected_out)
{
	if (!tv)
		return -EINVAL;
	const QuantCpuOps *ops = find_quant_cpu_ops(tv->format);
	if (!ops)
		return -ENOTSUP;
	return ops->validate_matrix(*tv, expected_in, expected_out);
}

int validate_weight_expert(const TensorView *tv,
			   uint64_t expected_in,
			   uint64_t expected_out,
			   uint64_t expected_experts)
{
	if (!tv)
		return -EINVAL;
	const QuantCpuOps *ops = find_quant_cpu_ops(tv->format);
	if (!ops)
		return -ENOTSUP;
	return ops->validate_expert(*tv, expected_in, expected_out, expected_experts);
}

int slice_weight_rows(const TensorView &mat,
		      uint64_t row_off,
		      uint64_t n_rows,
		      TensorView &out)
{
	const QuantCpuOps *ops = find_quant_cpu_ops(mat.format);
	if (!ops)
		return -ENOTSUP;
	return ops->slice_rows(mat, row_off, n_rows, out);
}

int slice_weight_expert_2d(const TensorView &t3d,
			   uint32_t expert_idx,
			   uint64_t row_off,
			   uint64_t n_rows,
			   TensorView &out)
{
	const QuantCpuOps *ops = find_quant_cpu_ops(t3d.format);
	if (!ops)
		return -ENOTSUP;
	return ops->slice_expert(t3d, expert_idx, row_off, n_rows, out);
}

void dequant_weight_row(const WeightBundle &b,
			uint64_t row_idx,
			uint64_t ne0,
			float *out)
{
	const QuantCpuOps *ops = find_quant_cpu_ops(b.format);
	if (!ops) {
		if (out && ne0 > 0u)
			std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
	ops->dequant_row(b, row_idx, ne0, out);
}

float dot_weight_row(const WeightBundle &b,
		     uint64_t row_idx,
		     const float *x,
		     uint64_t ne0)
{
	const QuantCpuOps *ops = find_quant_cpu_ops(b.format);
	if (!ops)
		return 0.0f;
	return ops->dot_row(b, row_idx, x, ne0);
}

} /* namespace cinder */
