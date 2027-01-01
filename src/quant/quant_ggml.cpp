/*
 * Cinder: quant/quant_ggml.cpp
 *
 * Built-in CPU handler for WeightFormat::GgmlBlock (1-2 plane 1D GGML row blocks).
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

inline float ggml_read_global_scale(const WeightBundle &b)
{
	if (!ggml_has_global_scale(b.format_flags))
		return 1.0f;
	if (b.n_planes < 2u || !b.planes[1].data || b.planes[1].nbytes < 4u ||
	    b.planes[1].dtype != PlaneDtype::F32)
		return 0.0f;
	return read_plane_scalar_f32(b.planes[1].data, PlaneDtype::F32, 0u);
}

int ggml_validate_matrix(const TensorView &tv, uint64_t expected_in, uint64_t expected_out)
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
		if (tv.bundle.format != WeightFormat::GgmlBlock ||
		    tv.bundle.planes[0].layout != PlaneLayout::RowMajor ||
		    tv.bundle.planes[0].row_bytes != row_bytes ||
		    total_bytes > tv.bundle.planes[0].nbytes)
			return -EINVAL;
		if (tv.bundle.materialized && !tv.bundle.planes[0].data)
			return -EINVAL;
		return ggml_validate_scale_plane(tv.bundle, 1u, /*is_expert=*/false);
	}
	if (!tv.data || total_bytes > tv.nbytes)
		return -EINVAL;
	return 0;
}

int ggml_validate_expert(const TensorView &tv, uint64_t expected_in, uint64_t expected_out,
                         uint64_t expected_experts)
{
	if (tv.format != WeightFormat::GgmlBlock || !ggml_type_supported(tv.type))
		return -EINVAL;
	if (tv.ndims < 3u || tv.dims[0] != expected_in || tv.dims[1] != expected_out ||
	    tv.dims[2] != expected_experts)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv.type, expected_in);
	uint64_t exp_bytes = 0u, total_bytes = 0u;
	if (row_bytes == 0u ||
	    !checked_mul_u64(expected_out, static_cast<uint64_t>(row_bytes), exp_bytes) ||
	    !checked_mul_u64(exp_bytes, expected_experts, total_bytes))
		return -EINVAL;

	if (tv.bundle.n_planes > 0u) {
		if (tv.bundle.format != WeightFormat::GgmlBlock ||
		    tv.bundle.planes[0].layout != PlaneLayout::RowMajor ||
		    tv.bundle.planes[0].row_bytes != row_bytes ||
		    tv.bundle.planes[0].expert_stride != exp_bytes ||
		    total_bytes > tv.bundle.planes[0].nbytes)
			return -EINVAL;
		if (tv.bundle.materialized && !tv.bundle.planes[0].data)
			return -EINVAL;
		return ggml_validate_scale_plane(tv.bundle, expected_experts, /*is_expert=*/true);
	}
	if (!tv.data || total_bytes > tv.nbytes)
		return -EINVAL;
	return 0;
}

int ggml_slice_rows(const TensorView &mat, uint64_t row_off, uint64_t n_rows, TensorView &out)
{
	const WeightBundle b = weight_bundle_from_tensor_view(mat);
	if (b.format != WeightFormat::GgmlBlock || !b.materialized || !b.planes[0].data ||
	    ggml_validate_scale_plane(b, 1u, /*is_expert=*/false) != 0)
		return -EINVAL;
	if (mat.ndims < 2u || row_off > mat.dims[1] || n_rows > mat.dims[1] - row_off)
		return -EINVAL;
	const uint64_t rb = b.planes[0].row_bytes;
	uint64_t byte_off = 0u, slice_bytes = 0u;
	if (rb == 0u || !checked_mul_u64(row_off, rb, byte_off) ||
	    !checked_mul_u64(n_rows, rb, slice_bytes) || byte_off > b.planes[0].nbytes ||
	    slice_bytes > b.planes[0].nbytes - byte_off)
		return -EINVAL;

	TensorView res = mat;
	res.format = WeightFormat::GgmlBlock;
	res.ndims = 2u;
	res.dims[0] = mat.dims[0];
	res.dims[1] = n_rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.data = b.planes[0].data + static_cast<size_t>(byte_off);
	res.nbytes = static_cast<size_t>(slice_bytes);
	res.bundle = b;
	res.bundle.materialized = true;
	res.bundle.planes[0].data = res.data;
	res.bundle.planes[0].nbytes = res.nbytes;
	res.bundle.planes[0].expert_stride = static_cast<uint64_t>(res.nbytes);
	out = std::move(res);
	return 0;
}

int ggml_slice_expert(const TensorView &t3d, uint32_t expert_idx, uint64_t row_off, uint64_t n_rows,
                      TensorView &out)
{
	const WeightBundle b = weight_bundle_from_tensor_view(t3d);
	if (t3d.ndims < 3u || expert_idx >= t3d.dims[2])
		return -EINVAL;
	if (b.format != WeightFormat::GgmlBlock || !b.materialized || !b.planes[0].data ||
	    ggml_validate_scale_plane(b, t3d.dims[2], /*is_expert=*/true) != 0)
		return -EINVAL;
	const uint64_t R = t3d.dims[1];
	const uint64_t rows = (n_rows > 0u) ? n_rows : R;
	if (row_off > R || rows > R - row_off)
		return -EINVAL;

	const uint64_t rb = b.planes[0].row_bytes;
	uint64_t exp_bytes = 0u, exp_off = 0u, row_byte_off = 0u, slice_bytes = 0u;
	if (rb == 0u || !checked_mul_u64(R, rb, exp_bytes) ||
	    !checked_mul_u64(expert_idx, exp_bytes, exp_off) ||
	    !checked_mul_u64(row_off, rb, row_byte_off) ||
	    !checked_mul_u64(rows, rb, slice_bytes) || exp_off > b.planes[0].nbytes ||
	    row_byte_off > b.planes[0].nbytes - exp_off ||
	    slice_bytes > b.planes[0].nbytes - exp_off - row_byte_off)
		return -EINVAL;

	const size_t total_off = static_cast<size_t>(exp_off + row_byte_off);
	TensorView res{};
	res.name = t3d.name;
	res.format = WeightFormat::GgmlBlock;
	res.type = t3d.type;
	res.ndims = 2u;
	res.dims[0] = t3d.dims[0];
	res.dims[1] = rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.data = b.planes[0].data + total_off;
	res.nbytes = static_cast<size_t>(slice_bytes);
	res.bundle = b;
	res.bundle.materialized = true;
	res.bundle.planes[0].data = res.data;
	res.bundle.planes[0].nbytes = res.nbytes;
	res.bundle.planes[0].expert_stride = static_cast<uint64_t>(res.nbytes);
	if (ggml_has_global_scale(b.format_flags)) {
		const uint64_t s_off =
			(b.planes[1].expert_stride > 0u)
				? static_cast<uint64_t>(expert_idx) * b.planes[1].expert_stride
				: 0u;
		if (s_off + 4u > b.planes[1].nbytes)
			return -EINVAL;
		res.bundle.planes[1].data = b.planes[1].data + static_cast<size_t>(s_off);
		res.bundle.planes[1].nbytes = 4u;
		res.bundle.planes[1].expert_stride = 0u;
	}
	out = std::move(res);
	return 0;
}

void ggml_dequant_row(const WeightBundle &b, uint64_t row_idx, uint64_t ne0, float *out)
{
	if (!out || ne0 == 0u)
		return;
	const size_t need = ggml_row_nbytes(b.ggml_type, ne0);
	size_t row_off = 0u;
	if (b.format != WeightFormat::GgmlBlock || !b.materialized || b.n_planes < 1u ||
	    need == 0u || !plane_row_bounds_ok(b.planes[0], row_idx, need, row_off)) {
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
	dequantize_row(b.ggml_type, b.planes[0].data + row_off, ne0, out);
	if (ggml_has_global_scale(b.format_flags)) {
		const float gs = ggml_read_global_scale(b);
		for (uint64_t i = 0u; i < ne0; i++)
			out[i] *= gs;
	}
}

/*
 * Super-block rows (256-element blocks: Q2_K, Q3_K, IQ2_*, IQ3_*, IQ1_*, IQ4_XS,
 * TQ1_0, TQ2_0): decode one 256-element super-block at a time and dot it with
 * the matching activations. dequantize_row() stays the single source of truth
 * for their layouts, so dot_weight_row() == dot(dequant_weight_row(), x).
 */
float dot_super_block_row(GgmlType type, const uint8_t *row_ptr, uint64_t ne0, const float *x)
{
	constexpr uint64_t kSuperBlock = 256u;
	const size_t block_bytes = ggml_type_size(type);
	const uint64_t nb = ne0 / kSuperBlock;
	float w[kSuperBlock];
	float sum = 0.0f;
	for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
		dequantize_row(type, row_ptr + blk_i * block_bytes, kSuperBlock, w);
		const float *xb = x + blk_i * kSuperBlock;
		float bsum = 0.0f;
		for (uint64_t i = 0; i < kSuperBlock; i++)
			bsum += xb[i] * w[i];
		sum += bsum;
	}
	return sum;
}

float ggml_dot_row_raw(GgmlType type, const uint8_t *row_ptr, const float *x, uint64_t ne0)
{
	float sum = 0.0f;
	switch (type) {
	/* cases below */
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
				bsum += xb[l] * static_cast<float>(q0) +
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
				bsum += xb[l] * static_cast<float>(q0) +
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
				sum += xb[l] * (d * static_cast<float>(q0) + m) +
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
				bsum += xb[l] * static_cast<float>(kvalues_iq4nl[qs[l] & 0x0Fu]) +
				        xb[l + 16] * static_cast<float>(kvalues_iq4nl[qs[l] >> 4]);
			}
			sum += d * bsum;
		}
		return sum;
	}

	case GgmlType::NVFP4: {
		const uint64_t nb = ne0 / 64u;
		for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
			const uint8_t *blk = row_ptr + blk_i * 36u;
			const uint8_t *qs = blk + 4u;
			const float *xb = x + blk_i * 64u;
			for (int s = 0; s < 4; s++) {
				float bsum = 0.0f;
				for (int j = 0; j < 8; j++) {
					const uint8_t q = qs[s * 8 + j];
					bsum += xb[s * 16 + j] * static_cast<float>(
									 kvalues_nvfp4[q & 0x0Fu]) +
					        xb[s * 16 + j + 8] *
					                static_cast<float>(kvalues_nvfp4[q >> 4]);
				}
				sum += ue4m3_to_f32(blk[s]) * bsum;
			}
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
			const float d = f16_to_f32(read_u16_le(blk));
			const float dmin = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs = blk + 16u;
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
					sum += xb[j + l] *
					       (d1 * static_cast<float>(q[l] & 0x0Fu) - m1);
				for (int l = 0; l < 32; l++)
					sum += xb[j + 32 + l] *
					       (d2 * static_cast<float>(q[l] >> 4) - m2);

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
			const float d = f16_to_f32(read_u16_le(blk));
			const float dmin = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh = blk + 16u;
			const uint8_t *ql = blk + 48u;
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
			const auto *sc = reinterpret_cast<const int8_t *>(blk + 192u);
			const float d = f16_to_f32(read_u16_le(blk + 208u));
			const float *xb = x + blk_i * 256u;

			for (int n = 0; n < 256; n += 128) {
				const uint8_t *qlp = ql + (n / 128) * 64;
				const uint8_t *qhp = qh + (n / 128) * 32;
				const int8_t *scp = sc + (n / 128) * 8;
				const float *xn = xb + n;
				for (int l = 0; l < 32; l++) {
					const int is = l / 16;
					const int q1 =
						static_cast<int>((qlp[l] & 0x0Fu) |
					                         (((qhp[l] >> 0) & 3u) << 4)) -
						32;
					const int q2 =
						static_cast<int>((qlp[l + 32] & 0x0Fu) |
					                         (((qhp[l] >> 2) & 3u) << 4)) -
						32;
					const int q3 =
						static_cast<int>((qlp[l] >> 4) |
					                         (((qhp[l] >> 4) & 3u) << 4)) -
						32;
					const int q4 =
						static_cast<int>((qlp[l + 32] >> 4) |
					                         (((qhp[l] >> 6) & 3u) << 4)) -
						32;

					sum += xn[l + 0] * (d * static_cast<float>(scp[is + 0]) *
					                    static_cast<float>(q1));
					sum += xn[l + 32] * (d * static_cast<float>(scp[is + 2]) *
					                     static_cast<float>(q2));
					sum += xn[l + 64] * (d * static_cast<float>(scp[is + 4]) *
					                     static_cast<float>(q3));
					sum += xn[l + 96] * (d * static_cast<float>(scp[is + 6]) *
					                     static_cast<float>(q4));
				}
			}
		}
		return sum;
	}

	case GgmlType::Q4_1: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
			const uint8_t *blk = row_ptr + blk_i * 20u;
			const float d = f16_to_f32(read_u16_le(blk));
			const float m = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *qs = blk + 4u;
			const float *xb = x + blk_i * 32u;
			float bsum = 0.0f;
			float xsum = 0.0f;
			for (int l = 0; l < 16; l++) {
				const float x0 = xb[l];
				const float x1 = xb[l + 16];
				bsum += x0 * static_cast<float>(qs[l] & 0x0Fu);
				bsum += x1 * static_cast<float>(qs[l] >> 4);
				xsum += x0 + x1;
			}
			sum += d * bsum + m * xsum;
		}
		return sum;
	}

	case GgmlType::MXFP4: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t blk_i = 0; blk_i < nb; blk_i++) {
			const uint8_t *blk = row_ptr + blk_i * 17u;
			const float d = ggml_e8m0_to_fp32_half(blk[0]);
			const uint8_t *qs = blk + 1u;
			const float *xb = x + blk_i * 32u;
			float bsum = 0.0f;
			for (int l = 0; l < 16; l++) {
				bsum += xb[l] * static_cast<float>(kvalues_nvfp4[qs[l] & 0x0Fu]) +
				        xb[l + 16] * static_cast<float>(kvalues_nvfp4[qs[l] >> 4]);
			}
			sum += d * bsum;
		}
		return sum;
	}

	case GgmlType::Q2_K:
	case GgmlType::Q3_K:
	case GgmlType::IQ2_XXS:
	case GgmlType::IQ2_XS:
	case GgmlType::IQ3_XXS:
	case GgmlType::IQ1_S:
	case GgmlType::IQ3_S:
	case GgmlType::IQ2_S:
	case GgmlType::IQ4_XS:
	case GgmlType::IQ1_M:
	case GgmlType::TQ1_0:
	case GgmlType::TQ2_0:
		return dot_super_block_row(type, row_ptr, ne0, x);

	default:
		return 0.0f;
	}
}

float ggml_dot_row(const WeightBundle &b, uint64_t row_idx, const float *x, uint64_t ne0)
{
	if (!x || ne0 == 0u)
		return 0.0f;
	const size_t need = ggml_row_nbytes(b.ggml_type, ne0);
	size_t row_off = 0u;
	if (b.format != WeightFormat::GgmlBlock || !b.materialized || b.n_planes < 1u ||
	    need == 0u || !plane_row_bounds_ok(b.planes[0], row_idx, need, row_off))
		return 0.0f;
	const float raw = ggml_dot_row_raw(b.ggml_type, b.planes[0].data + row_off, x, ne0);
	return raw * ggml_read_global_scale(b);
}

void ggml_plan_rows(const WeightBundle &src, uint64_t K, uint64_t R, uint64_t row_off,
                    uint64_t n_rows, WeightSlicePlan &out)
{
	out = WeightSlicePlan{};
	out.status = SlicePlanStatus::HardError;
	out.err_code = -EINVAL;

	if (src.format != WeightFormat::GgmlBlock || !ggml_type_supported(src.ggml_type) ||
	    K == 0u || R == 0u || n_rows == 0u || row_off > R || n_rows > R - row_off)
		return;
	const size_t expected_rb = ggml_row_nbytes(src.ggml_type, K);
	uint64_t total_bytes = 0u;
	if (expected_rb == 0u ||
	    !checked_mul_u64(R, static_cast<uint64_t>(expected_rb), total_bytes))
		return;

	WeightBundle meta_parent = src;
	meta_parent.materialized = false;
	for (uint32_t p = 0u; p < meta_parent.n_planes && p < kMaxWeightPlanes; p++)
		meta_parent.planes[p].data = nullptr;
	if (meta_parent.n_planes == 0u || meta_parent.n_planes > kMaxWeightPlanes ||
	    meta_parent.planes[0].layout != PlaneLayout::RowMajor ||
	    meta_parent.planes[0].row_bytes != expected_rb ||
	    total_bytes > meta_parent.planes[0].nbytes ||
	    ggml_validate_scale_plane(meta_parent, 1u, /*is_expert=*/false) != 0)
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

const QuantCpuOps kGgmlCpuOps = {
	WeightFormat::GgmlBlock, "ggml_block",     &ggml_validate_matrix,
	&ggml_validate_expert,   &ggml_slice_rows, &ggml_slice_expert,
	&ggml_dequant_row,       &ggml_dot_row,    nullptr,
	&ggml_plan_rows,
};

} /* namespace */

int ggml_validate_scale_plane(const WeightBundle &b, uint64_t expected_experts, bool is_expert)
{
	if ((b.format_flags & ~kGgmlKnownFlagsMask) != 0u)
		return -EINVAL;
	const bool has_s = ggml_has_global_scale(b.format_flags);
	const uint32_t expected_planes = has_s ? 2u : 1u;
	if (b.n_planes != expected_planes)
		return -EINVAL;
	if (!has_s)
		return 0;

	const WeightPlane &sp = b.planes[1];
	if (sp.dtype != PlaneDtype::F32 || sp.layout != PlaneLayout::InputVec ||
	    sp.row_bytes != 0u || sp.tile_row_phase != 0u)
		return -EINVAL;

	uint64_t count = 1u;
	if (!is_expert) {
		if (sp.nbytes != 4u || sp.expert_stride != 0u)
			return -EINVAL;
	} else {
		if (sp.expert_stride == 0u) {
			if (sp.nbytes != 4u)
				return -EINVAL;
			count = 1u;
		} else if (sp.expert_stride == 4u) {
			uint64_t need = 0u;
			if (!checked_mul_u64(expected_experts, 4u, need) || sp.nbytes != need)
				return -EINVAL;
			count = expected_experts;
		} else {
			return -EINVAL;
		}
	}

	if (b.materialized) {
		if (!sp.data)
			return -EINVAL;
		for (uint64_t i = 0u; i < count; i++) {
			const float v = read_plane_scalar_f32(sp.data, PlaneDtype::F32,
			                                      static_cast<size_t>(i));
			if (!std::isfinite(v))
				return -EINVAL;
		}
	}
	return 0;
}

const QuantCpuOps &ggml_cpu_ops()
{
	return kGgmlCpuOps;
}

} /* namespace cinder */
