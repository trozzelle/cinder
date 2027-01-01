/*
 * Cinder: quant/quant_mlx.cpp
 *
 * Built-in CPU handler for WeightFormat::MlxAffine (native zero-copy 3 planes:
 * packed U32 weights, F16/BF16/F32 scales, F16/BF16/F32 biases).
 */

#include "core/model_config.h"
#include "quant/ggml_dequant.h"
#include "quant/internal/quant_format_internal.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

namespace cinder
{
namespace
{

using quant_detail::checked_mul_u64;
using quant_detail::plane_row_bounds_ok;
using quant_detail::read_plane_scalar_f32;

bool mlx_row_planes_bounds_ok(const WeightBundle &b, uint64_t row_idx, uint64_t ne0, size_t &w_off,
                              size_t &s_off, size_t &bi_off)
{
	if (b.format != WeightFormat::MlxAffine || !b.materialized || b.n_planes != 3u)
		return false;
	if (!mlx_affine_bits_supported(b.bits) || !mlx_affine_group_size_supported(b.group_size))
		return false;
	if (ne0 == 0u || (ne0 % b.group_size) != 0u)
		return false;
	if (b.planes[0].dtype != PlaneDtype::U32 || !plane_dtype_is_float(b.planes[1].dtype) ||
	    !plane_dtype_is_float(b.planes[2].dtype))
		return false;

	uint64_t w_words = 0u, w_need = 0u;
	if (!mlx_affine_row_words(ne0, b.bits, w_words) || !checked_mul_u64(w_words, 4u, w_need))
		return false;
	const uint64_t nb = ne0 / b.group_size;
	const uint64_t s_need = nb * plane_dtype_bytes(b.planes[1].dtype);
	const uint64_t b_need = nb * plane_dtype_bytes(b.planes[2].dtype);
	return plane_row_bounds_ok(b.planes[0], row_idx, w_need, w_off) &&
	       plane_row_bounds_ok(b.planes[1], row_idx, s_need, s_off) &&
	       plane_row_bounds_ok(b.planes[2], row_idx, b_need, bi_off);
}

int mlx_validate_matrix(const TensorView &tv, uint64_t expected_in, uint64_t expected_out)
{
	if (tv.format != WeightFormat::MlxAffine || tv.ndims < 2u || tv.dims[0] != expected_in ||
	    tv.dims[1] != expected_out)
		return -EINVAL;
	return mlx_bundle_geometry_valid(tv.bundle, expected_in, expected_out, false) ? 0 : -EINVAL;
}

int mlx_validate_expert(const TensorView &tv, uint64_t expected_in, uint64_t expected_out,
                        uint64_t expected_experts)
{
	if (tv.format != WeightFormat::MlxAffine || tv.ndims < 3u || tv.dims[0] != expected_in ||
	    tv.dims[1] != expected_out || tv.dims[2] != expected_experts)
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

int mlx_slice_rows(const TensorView &mat, uint64_t row_off, uint64_t n_rows, TensorView &out)
{
	if (mat.format != WeightFormat::MlxAffine || mat.ndims < 2u || row_off > mat.dims[1] ||
	    n_rows > mat.dims[1] - row_off)
		return -EINVAL;
	if (!mlx_bundle_geometry_valid(mat.bundle, mat.dims[0], mat.dims[1], true))
		return -EINVAL;

	TensorView res = mat;
	res.ndims = 2u;
	res.dims[0] = mat.dims[0];
	res.dims[1] = n_rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle.materialized = true;

	for (uint32_t p = 0u; p < 3u; p++) {
		const WeightPlane &src = mat.bundle.planes[p];
		uint64_t byte_off = 0u, slice_bytes = 0u;
		if (!checked_mul_u64(row_off, src.row_bytes, byte_off) ||
		    !checked_mul_u64(n_rows, src.row_bytes, slice_bytes) || byte_off > src.nbytes ||
		    slice_bytes > src.nbytes - byte_off)
			return -EINVAL;
		res.bundle.planes[p].data = src.data + static_cast<size_t>(byte_off);
		res.bundle.planes[p].nbytes = static_cast<size_t>(slice_bytes);
		res.bundle.planes[p].expert_stride = slice_bytes;
	}
	res.data = res.bundle.planes[0].data;
	res.nbytes = res.bundle.planes[0].nbytes;
	out = std::move(res);
	return 0;
}

int mlx_slice_expert(const TensorView &t3d, uint32_t expert_idx, uint64_t row_off, uint64_t n_rows,
                     TensorView &out)
{
	if (t3d.format != WeightFormat::MlxAffine || t3d.ndims < 3u || expert_idx >= t3d.dims[2])
		return -EINVAL;
	const uint64_t R = t3d.dims[1];
	const uint64_t rows = (n_rows > 0u) ? n_rows : R;
	if (row_off > R || rows > R - row_off)
		return -EINVAL;
	uint64_t total_rows = 0u;
	if (!checked_mul_u64(t3d.dims[1], t3d.dims[2], total_rows) ||
	    !mlx_bundle_geometry_valid(t3d.bundle, t3d.dims[0], total_rows, true))
		return -EINVAL;

	TensorView res{};
	res.name = t3d.name;
	res.format = WeightFormat::MlxAffine;
	res.type = t3d.type;
	res.ndims = 2u;
	res.dims[0] = t3d.dims[0];
	res.dims[1] = rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle = t3d.bundle;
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
		    !checked_mul_u64(rows, src.row_bytes, slice_bytes) || exp_off > src.nbytes ||
		    row_byte_off > src.nbytes - exp_off ||
		    slice_bytes > src.nbytes - exp_off - row_byte_off)
			return -EINVAL;
		res.bundle.planes[p].data = src.data + static_cast<size_t>(exp_off + row_byte_off);
		res.bundle.planes[p].nbytes = static_cast<size_t>(slice_bytes);
		res.bundle.planes[p].expert_stride = slice_bytes;
	}
	res.data = res.bundle.planes[0].data;
	res.nbytes = res.bundle.planes[0].nbytes;
	out = std::move(res);
	return 0;
}

template <uint32_t BITS>
void mlx_dequant_row_bits(const uint8_t *w_row, const uint8_t *s_row, const uint8_t *bi_row,
                          PlaneDtype s_dt, PlaneDtype bi_dt, uint32_t gs, uint64_t nb, float *out)
{
	constexpr uint32_t kMask = (1u << BITS) - 1u;
	constexpr bool kPow2 = (BITS & (BITS - 1u)) == 0u;
	const uint32_t chunks_per_g = gs >> 5;
	const uint32_t words_per_g = chunks_per_g * BITS;

	for (uint64_t g = 0; g < nb; g++) {
		const float sc = read_plane_scalar_f32(s_row, s_dt, static_cast<size_t>(g));
		const float bi = read_plane_scalar_f32(bi_row, bi_dt, static_cast<size_t>(g));
		const uint8_t *wg = w_row + static_cast<size_t>(g * words_per_g) * 4u;
		float *dst_g = out + g * gs;
		for (uint32_t c = 0u; c < chunks_per_g; c++) {
			const uint8_t *wc = wg + static_cast<size_t>(c * BITS) * 4u;
			float *dst = dst_g + c * 32u;
			uint32_t cw[BITS];
			for (uint32_t wi = 0u; wi < BITS; wi++)
				cw[wi] = read_u32_le(wc + wi * 4u);
			for (uint32_t j = 0u; j < 32u; j++) {
				const uint32_t bit_off = j * BITS;
				const uint32_t wi = bit_off >> 5;
				const uint32_t sh = bit_off & 31u;
				uint32_t q = cw[wi] >> sh;
				if constexpr (!kPow2) {
					if (sh + BITS > 32u)
						q |= cw[wi + 1u] << (32u - sh);
				}
				q &= kMask;
				dst[j] = std::fmaf(static_cast<float>(q), sc, bi);
			}
		}
	}
}

template <uint32_t BITS>
float mlx_dot_row_bits(const uint8_t *w_row, const uint8_t *s_row, const uint8_t *bi_row,
                       PlaneDtype s_dt, PlaneDtype bi_dt, uint32_t gs, uint64_t nb, const float *x)
{
	constexpr uint32_t kMask = (1u << BITS) - 1u;
	constexpr bool kPow2 = (BITS & (BITS - 1u)) == 0u;
	const uint32_t chunks_per_g = gs >> 5;
	const uint32_t words_per_g = chunks_per_g * BITS;
	float sum = 0.0f;

	for (uint64_t g = 0; g < nb; g++) {
		const float sc = read_plane_scalar_f32(s_row, s_dt, static_cast<size_t>(g));
		const float bi = read_plane_scalar_f32(bi_row, bi_dt, static_cast<size_t>(g));
		const uint8_t *wg = w_row + static_cast<size_t>(g * words_per_g) * 4u;
		const float *xb = x + g * gs;
		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint32_t c = 0u; c < chunks_per_g; c++) {
			const uint8_t *wc = wg + static_cast<size_t>(c * BITS) * 4u;
			const float *xc = xb + c * 32u;
			uint32_t cw[BITS];
			for (uint32_t wi = 0u; wi < BITS; wi++)
				cw[wi] = read_u32_le(wc + wi * 4u);
			for (uint32_t j = 0u; j < 32u; j++) {
				const uint32_t bit_off = j * BITS;
				const uint32_t wi = bit_off >> 5;
				const uint32_t sh = bit_off & 31u;
				uint32_t q = cw[wi] >> sh;
				if constexpr (!kPow2) {
					if (sh + BITS > 32u)
						q |= cw[wi + 1u] << (32u - sh);
				}
				q &= kMask;
				acc_q += xc[j] * static_cast<float>(q);
				acc_x += xc[j];
			}
		}
		sum += sc * acc_q + bi * acc_x;
	}
	return sum;
}

void mlx_dequant_row(const WeightBundle &b, uint64_t row_idx, uint64_t ne0, float *out)
{
	if (!out || ne0 == 0u)
		return;
	size_t w_off = 0u, s_off = 0u, bi_off = 0u;
	if (!mlx_row_planes_bounds_ok(b, row_idx, ne0, w_off, s_off, bi_off)) {
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
	const uint32_t gs = b.group_size;
	const uint64_t nb = ne0 / gs;
	const uint8_t *w_row = b.planes[0].data + w_off;
	const uint8_t *s_row = b.planes[1].data + s_off;
	const uint8_t *bi_row = b.planes[2].data + bi_off;
	const PlaneDtype s_dt = b.planes[1].dtype;
	const PlaneDtype bi_dt = b.planes[2].dtype;

	switch (b.bits) {
	case 2u:
		mlx_dequant_row_bits<2u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out);
		break;
	case 3u:
		mlx_dequant_row_bits<3u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out);
		break;
	case 4u:
		mlx_dequant_row_bits<4u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out);
		break;
	case 5u:
		mlx_dequant_row_bits<5u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out);
		break;
	case 6u:
		mlx_dequant_row_bits<6u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out);
		break;
	case 8u:
		mlx_dequant_row_bits<8u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out);
		break;
	default:
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		break;
	}
}

float mlx_dot_row(const WeightBundle &b, uint64_t row_idx, const float *x, uint64_t ne0)
{
	if (!x || ne0 == 0u)
		return 0.0f;
	size_t w_off = 0u, s_off = 0u, bi_off = 0u;
	if (!mlx_row_planes_bounds_ok(b, row_idx, ne0, w_off, s_off, bi_off))
		return 0.0f;

	const uint32_t gs = b.group_size;
	const uint64_t nb = ne0 / gs;
	const uint8_t *w_row = b.planes[0].data + w_off;
	const uint8_t *s_row = b.planes[1].data + s_off;
	const uint8_t *bi_row = b.planes[2].data + bi_off;
	const PlaneDtype s_dt = b.planes[1].dtype;
	const PlaneDtype bi_dt = b.planes[2].dtype;

	switch (b.bits) {
	case 2u:
		return mlx_dot_row_bits<2u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	case 3u:
		return mlx_dot_row_bits<3u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	case 4u:
		return mlx_dot_row_bits<4u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	case 5u:
		return mlx_dot_row_bits<5u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	case 6u:
		return mlx_dot_row_bits<6u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	case 8u:
		return mlx_dot_row_bits<8u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	default:
		return 0.0f;
	}
}

void mlx_plan_rows(const WeightBundle &src, uint64_t K, uint64_t R, uint64_t row_off,
                   uint64_t n_rows, WeightSlicePlan &out)
{
	out = WeightSlicePlan{};
	out.status = SlicePlanStatus::HardError;
	out.err_code = -EINVAL;

	if (src.format != WeightFormat::MlxAffine || src.ggml_type != GgmlType::Unknown ||
	    K == 0u || R == 0u || n_rows == 0u || row_off > R || n_rows > R - row_off)
		return;
	WeightBundle meta = src;
	meta.materialized = false;
	for (uint32_t p = 0u; p < meta.n_planes && p < kMaxWeightPlanes; p++)
		meta.planes[p].data = nullptr;
	if (!mlx_bundle_geometry_valid(meta, K, R, /*require_materialized=*/false))
		return;

	WeightBundle dst = meta;
	for (uint32_t p = 0u; p < 3u; p++) {
		size_t byte_off = 0u, byte_len = 0u;
		uint16_t row_phase = 0u;
		const int s_rc = weight_plane_row_slice_span(src.planes[p], R, row_off, n_rows,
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

const QuantCpuOps kMlxCpuOps = {
	WeightFormat::MlxAffine, "mlx_affine",    &mlx_validate_matrix,
	&mlx_validate_expert,    &mlx_slice_rows, &mlx_slice_expert,
	&mlx_dequant_row,        &mlx_dot_row,    nullptr,
	&mlx_plan_rows,
};

} /* namespace */

bool mlx_bundle_geometry_valid(const WeightBundle &b, uint64_t expected_in, uint64_t total_rows,
                               bool require_materialized)
{
	if (b.format != WeightFormat::MlxAffine || b.n_planes != 3u)
		return false;
	if (require_materialized && !b.materialized)
		return false;
	if (!mlx_affine_bits_supported(b.bits) || !mlx_affine_group_size_supported(b.group_size))
		return false;
	if (expected_in == 0u || (expected_in % b.group_size) != 0u)
		return false;

	uint64_t w_words = 0u, expected_w_rb = 0u;
	if (!mlx_affine_row_words(expected_in, b.bits, w_words) ||
	    !checked_mul_u64(w_words, 4u, expected_w_rb))
		return false;
	const uint64_t n_groups = expected_in / b.group_size;
	if (b.planes[0].dtype != PlaneDtype::U32 || !plane_dtype_is_float(b.planes[1].dtype) ||
	    !plane_dtype_is_float(b.planes[2].dtype))
		return false;

	const uint64_t expected_s_rb = n_groups * plane_dtype_bytes(b.planes[1].dtype);
	const uint64_t expected_b_rb = n_groups * plane_dtype_bytes(b.planes[2].dtype);

	if (b.planes[0].row_bytes != expected_w_rb || b.planes[1].row_bytes != expected_s_rb ||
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

const QuantCpuOps &mlx_affine_cpu_ops()
{
	return kMlxCpuOps;
}

} /* namespace cinder */
