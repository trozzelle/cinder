/*
 * Cinder: engine/quant_format.cpp
 *
 * Built-in CPU format handlers (GgmlBlock, MlxAffine, Fp8Block2D, Exl3, Fp4, Fitq)
 * and extensible QuantCpuOps registry.
 */

#include "quant/quant_format.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_fp4.h"
#include <algorithm>
#include <array>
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
	if (dt == PlaneDtype::E8M0)
		return e8m0_to_f32(base[idx]);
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
/* Built-in handler 1: WeightFormat::GgmlBlock (1-2 plane 1D GGML row blocks) */
/* -------------------------------------------------------------------------- */

int ggml_validate_scale_plane(const WeightBundle &b,
			      uint64_t expected_experts,
			      bool is_expert)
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
	if (sp.dtype != PlaneDtype::F32 ||
	    sp.layout != PlaneLayout::InputVec ||
	    sp.row_bytes != 0u ||
	    sp.tile_row_phase != 0u)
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

inline float ggml_read_global_scale(const WeightBundle &b)
{
	if (!ggml_has_global_scale(b.format_flags))
		return 1.0f;
	if (b.n_planes < 2u || !b.planes[1].data || b.planes[1].nbytes < 4u ||
	    b.planes[1].dtype != PlaneDtype::F32)
		return 0.0f;
	return read_plane_scalar_f32(b.planes[1].data, PlaneDtype::F32, 0u);
}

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

int ggml_slice_rows(const TensorView &mat,
		    uint64_t row_off,
		    uint64_t n_rows,
		    TensorView &out)
{
	const WeightBundle b = weight_bundle_from_tensor_view(mat);
	if (b.format != WeightFormat::GgmlBlock || !b.materialized || !b.planes[0].data ||
	    ggml_validate_scale_plane(b, 1u, /*is_expert=*/false) != 0)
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
	if (t3d.ndims < 3u || expert_idx >= t3d.dims[2])
		return -EINVAL;
	if (b.format != WeightFormat::GgmlBlock || !b.materialized || !b.planes[0].data ||
	    ggml_validate_scale_plane(b, t3d.dims[2], /*is_expert=*/true) != 0)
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
	if (ggml_has_global_scale(b.format_flags)) {
		const uint64_t s_off = (b.planes[1].expert_stride > 0u)
					       ? static_cast<uint64_t>(expert_idx) * b.planes[1].expert_stride
					       : 0u;
		if (s_off + 4u > b.planes[1].nbytes)
			return -EINVAL;
		res.bundle.planes[1].data          = b.planes[1].data + static_cast<size_t>(s_off);
		res.bundle.planes[1].nbytes        = 4u;
		res.bundle.planes[1].expert_stride = 0u;
	}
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

float ggml_dot_row_raw(GgmlType type,
		       const uint8_t *row_ptr,
		       const float *x,
		       uint64_t ne0)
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
					bsum += xb[s * 16 + j]     * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]) +
						xb[s * 16 + j + 8] * static_cast<float>(kvalues_nvfp4[q >> 4]);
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
				bsum += xb[l]      * static_cast<float>(kvalues_nvfp4[qs[l] & 0x0Fu]);
				bsum += xb[l + 16] * static_cast<float>(kvalues_nvfp4[qs[l] >> 4]);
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
	const float raw = ggml_dot_row_raw(b.ggml_type, b.planes[0].data + row_off, x, ne0);
	return raw * ggml_read_global_scale(b);
}

/* -------------------------------------------------------------------------- */
/* Built-in handler 2: WeightFormat::MlxAffine (native zero-copy 3 planes)    */
/*   planes[0]: packed U32 weights  [R, (K / 32) * bits]                      */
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
	if (!mlx_affine_bits_supported(b.bits) ||
	    !mlx_affine_group_size_supported(b.group_size))
		return false;
	if (ne0 == 0u || (ne0 % b.group_size) != 0u)
		return false;
	if (b.planes[0].dtype != PlaneDtype::U32 ||
	    !plane_dtype_is_float(b.planes[1].dtype) ||
	    !plane_dtype_is_float(b.planes[2].dtype))
		return false;

	uint64_t w_words = 0u, w_need = 0u;
	if (!mlx_affine_row_words(ne0, b.bits, w_words) ||
	    !checked_mul_u64(w_words, 4u, w_need))
		return false;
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
	if (!mlx_affine_bits_supported(b.bits) ||
	    !mlx_affine_group_size_supported(b.group_size))
		return false;
	if (expected_in == 0u || (expected_in % b.group_size) != 0u)
		return false;

	uint64_t w_words = 0u, expected_w_rb = 0u;
	if (!mlx_affine_row_words(expected_in, b.bits, w_words) ||
	    !checked_mul_u64(w_words, 4u, expected_w_rb))
		return false;
	const uint64_t n_groups = expected_in / b.group_size;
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

template <uint32_t BITS>
void mlx_dequant_row_bits(const uint8_t *w_row,
			  const uint8_t *s_row,
			  const uint8_t *bi_row,
			  PlaneDtype s_dt,
			  PlaneDtype bi_dt,
			  uint32_t gs,
			  uint64_t nb,
			  float *out)
{
	constexpr uint32_t kMask = (1u << BITS) - 1u;
	constexpr bool     kPow2 = (BITS & (BITS - 1u)) == 0u;
	const uint32_t chunks_per_g = gs >> 5;
	const uint32_t words_per_g  = chunks_per_g * BITS;

	for (uint64_t g = 0; g < nb; g++) {
		const float sc    = read_plane_scalar_f32(s_row, s_dt, static_cast<size_t>(g));
		const float bi    = read_plane_scalar_f32(bi_row, bi_dt, static_cast<size_t>(g));
		const uint8_t *wg = w_row + static_cast<size_t>(g * words_per_g) * 4u;
		float *dst_g      = out + g * gs;
		for (uint32_t c = 0u; c < chunks_per_g; c++) {
			const uint8_t *wc = wg + static_cast<size_t>(c * BITS) * 4u;
			float *dst        = dst_g + c * 32u;
			uint32_t cw[BITS];
			for (uint32_t wi = 0u; wi < BITS; wi++)
				cw[wi] = read_u32_le(wc + wi * 4u);
			for (uint32_t j = 0u; j < 32u; j++) {
				const uint32_t bit_off = j * BITS;
				const uint32_t wi      = bit_off >> 5;
				const uint32_t sh      = bit_off & 31u;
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
float mlx_dot_row_bits(const uint8_t *w_row,
		       const uint8_t *s_row,
		       const uint8_t *bi_row,
		       PlaneDtype s_dt,
		       PlaneDtype bi_dt,
		       uint32_t gs,
		       uint64_t nb,
		       const float *x)
{
	constexpr uint32_t kMask = (1u << BITS) - 1u;
	constexpr bool     kPow2 = (BITS & (BITS - 1u)) == 0u;
	const uint32_t chunks_per_g = gs >> 5;
	const uint32_t words_per_g  = chunks_per_g * BITS;
	float sum = 0.0f;

	for (uint64_t g = 0; g < nb; g++) {
		const float sc    = read_plane_scalar_f32(s_row, s_dt, static_cast<size_t>(g));
		const float bi    = read_plane_scalar_f32(bi_row, bi_dt, static_cast<size_t>(g));
		const uint8_t *wg = w_row + static_cast<size_t>(g * words_per_g) * 4u;
		const float *xb   = x + g * gs;
		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint32_t c = 0u; c < chunks_per_g; c++) {
			const uint8_t *wc = wg + static_cast<size_t>(c * BITS) * 4u;
			const float *xc   = xb + c * 32u;
			uint32_t cw[BITS];
			for (uint32_t wi = 0u; wi < BITS; wi++)
				cw[wi] = read_u32_le(wc + wi * 4u);
			for (uint32_t j = 0u; j < 32u; j++) {
				const uint32_t bit_off = j * BITS;
				const uint32_t wi      = bit_off >> 5;
				const uint32_t sh      = bit_off & 31u;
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

	switch (b.bits) {
	case 2u: mlx_dequant_row_bits<2u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out); break;
	case 3u: mlx_dequant_row_bits<3u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out); break;
	case 4u: mlx_dequant_row_bits<4u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out); break;
	case 5u: mlx_dequant_row_bits<5u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out); break;
	case 6u: mlx_dequant_row_bits<6u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out); break;
	case 8u: mlx_dequant_row_bits<8u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, out); break;
	default: std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float)); break;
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

	switch (b.bits) {
	case 2u: return mlx_dot_row_bits<2u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	case 3u: return mlx_dot_row_bits<3u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	case 4u: return mlx_dot_row_bits<4u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	case 5u: return mlx_dot_row_bits<5u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	case 6u: return mlx_dot_row_bits<6u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	case 8u: return mlx_dot_row_bits<8u>(w_row, s_row, bi_row, s_dt, bi_dt, gs, nb, x);
	default: return 0.0f;
	}
}

/* -------------------------------------------------------------------------- */
/* Built-in handler 3: WeightFormat::Fp8Block2D (native zero-copy 2 planes)   */
/*   planes[0]: RowMajor F8E4M3 weights [R, K]                                */
/*   planes[1]: Tiled2D / OutputVec / InputVec float scales (F32/BF16/F16)    */
/* -------------------------------------------------------------------------- */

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

int fp8_validate_scale_plane(const WeightPlane &sp,
			     uint64_t K,
			     uint64_t R,
			     bool is_expert,
			     bool require_data,
			     uint64_t &out_per_expert_bytes)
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
		if (sr == 0u || !checked_mul_u64(sr, expected_rb, need) ||
		    need == 0u || need > sp.nbytes)
			return -EINVAL;
		out_per_expert_bytes = need;
		return 0;
	}

	default:
		return -EINVAL;
	}
}

int fp8_validate_matrix(const TensorView &tv,
			uint64_t expected_in,
			uint64_t expected_out)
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
	if (!checked_mul_u64(expected_out, expected_in, w_need) ||
	    w_need == 0u || w_need > p0.nbytes)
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

int fp8_validate_expert(const TensorView &tv,
			uint64_t expected_in,
			uint64_t expected_out,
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

int fp8_slice_rows(const TensorView &mat,
		   uint64_t row_off,
		   uint64_t n_rows,
		   TensorView &out)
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
	if (weight_plane_row_slice_span(mat.bundle.planes[0], R, row_off, n_rows,
					off0, len0) != 0 ||
	    weight_plane_row_slice_span(mat.bundle.planes[1], R, row_off, n_rows,
					off1, len1, &new_phase) != 0)
		return -EINVAL;

	TensorView res = mat;
	res.ndims   = 2u;
	res.dims[0] = mat.dims[0];
	res.dims[1] = n_rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle.materialized = true;

	res.bundle.planes[0].data           = mat.bundle.planes[0].data + off0;
	res.bundle.planes[0].nbytes         = len0;
	res.bundle.planes[0].expert_stride  = static_cast<uint64_t>(len0);
	res.bundle.planes[0].tile_row_phase = 0u;

	res.bundle.planes[1].data           = mat.bundle.planes[1].data + off1;
	res.bundle.planes[1].nbytes         = len1;
	res.bundle.planes[1].expert_stride  = (mat.bundle.planes[1].layout == PlaneLayout::InputVec)
						      ? 0u
						      : static_cast<uint64_t>(len1);
	res.bundle.planes[1].tile_row_phase = new_phase;

	res.data   = res.bundle.planes[0].data;
	res.nbytes = res.bundle.planes[0].nbytes;
	out = std::move(res);
	return 0;
}

int fp8_slice_expert(const TensorView &t3d,
		     uint32_t expert_idx,
		     uint64_t row_off,
		     uint64_t n_rows,
		     TensorView &out)
{
	if (t3d.format != WeightFormat::Fp8Block2D || t3d.type != GgmlType::Unknown ||
	    t3d.ndims != 3u || !t3d.bundle.materialized || expert_idx >= t3d.dims[2])
		return -EINVAL;
	if (fp8_validate_expert(t3d, t3d.dims[0], t3d.dims[1], t3d.dims[2]) != 0)
		return -EINVAL;
	const uint64_t R    = t3d.dims[1];
	const uint64_t rows = (n_rows > 0u) ? n_rows : R;
	if (row_off > R || rows > R - row_off)
		return -EINVAL;

	uint64_t stride0 = 0u, stride1 = 0u;
	size_t eoff0 = 0u, elen0 = 0u, eoff1 = 0u, elen1 = 0u;
	if (weight_plane_expert_slice_span(t3d.bundle.planes[0], R, expert_idx, 1u,
					   stride0, eoff0, elen0) != 0 ||
	    weight_plane_expert_slice_span(t3d.bundle.planes[1], R, expert_idx, 1u,
					   stride1, eoff1, elen1) != 0)
		return -EINVAL;

	TensorView exp2d{};
	exp2d.name    = t3d.name;
	exp2d.format  = WeightFormat::Fp8Block2D;
	exp2d.type    = GgmlType::Unknown;
	exp2d.ndims   = 2u;
	exp2d.dims[0] = t3d.dims[0];
	exp2d.dims[1] = R;
	exp2d.dims[2] = 1u;
	exp2d.dims[3] = 1u;
	exp2d.bundle  = t3d.bundle;
	exp2d.bundle.materialized            = true;
	exp2d.bundle.planes[0].data          = t3d.bundle.planes[0].data + eoff0;
	exp2d.bundle.planes[0].nbytes        = elen0;
	exp2d.bundle.planes[0].expert_stride = stride0;
	exp2d.bundle.planes[1].data          = t3d.bundle.planes[1].data + eoff1;
	exp2d.bundle.planes[1].nbytes        = elen1;
	exp2d.bundle.planes[1].expert_stride = stride1;
	exp2d.data   = exp2d.bundle.planes[0].data;
	exp2d.nbytes = exp2d.bundle.planes[0].nbytes;

	return fp8_slice_rows(exp2d, row_off, rows, out);
}

bool fp8_row_planes_bounds_ok(const WeightBundle &b,
			      uint64_t row_idx,
			      uint64_t ne0,
			      size_t &w_off,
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
		if (!checked_mul_u64(row_idx, elem, off) ||
		    !checked_add_u64(off, elem, end) ||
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

void fp8_dequant_row(const WeightBundle &b,
		     uint64_t row_idx,
		     uint64_t ne0,
		     float *out)
{
	if (!out || ne0 == 0u)
		return;
	size_t w_off = 0u, s_off = 0u;
	if (!fp8_row_planes_bounds_ok(b, row_idx, ne0, w_off, s_off)) {
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}

	const auto &lut      = fp8_e4m3fn_lut();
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

float fp8_dot_row(const WeightBundle &b,
		  uint64_t row_idx,
		  const float *x,
		  uint64_t ne0)
{
	if (!x || ne0 == 0u)
		return 0.0f;
	size_t w_off = 0u, s_off = 0u;
	if (!fp8_row_planes_bounds_ok(b, row_idx, ne0, w_off, s_off))
		return 0.0f;

	const auto &lut      = fp8_e4m3fn_lut();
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

const QuantCpuOps kFp8Block2DCpuOps = {
	WeightFormat::Fp8Block2D,
	"fp8_block2d",
	&fp8_validate_matrix,
	&fp8_validate_expert,
	&fp8_slice_rows,
	&fp8_slice_expert,
	&fp8_dequant_row,
	&fp8_dot_row,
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
	const uint32_t a    = u & 0x7FFFFFFFu;
	if (a > 0x7F800000u)
		return static_cast<uint8_t>(sign | 0x7Fu);
	if (a < 0x3C800000u) {
		const uint32_t exp = a >> 23;
		if (exp < 117u)
			return static_cast<uint8_t>(sign);
		const uint32_t sig   = (1u << 23) | (a & 0x7FFFFFu);
		const uint32_t shift = 141u - exp;
		const uint32_t half  = 1u << (shift - 1u);
		const uint32_t rem   = sig & ((1u << shift) - 1u);
		const uint32_t lsb   = (sig >> shift) & 1u;
		const uint32_t sub   = (sig >> shift) + ((rem > half || (rem == half && lsb != 0u)) ? 1u : 0u);
		return static_cast<uint8_t>(sign | sub);
	}
	const uint32_t rnd  = a + 0x7FFFFu + ((a >> 20) & 1u);
	uint32_t       code = (rnd - 0x3C000000u) >> 20;
	if (code > 0x7Eu)
		code = 0x7Eu;
	return static_cast<uint8_t>(sign | code);
}

const QuantCpuOps *find_quant_cpu_ops(WeightFormat fmt)
{
	if (fmt == WeightFormat::GgmlBlock)
		return &kGgmlCpuOps;
	if (fmt == WeightFormat::MlxAffine)
		return &kMlxCpuOps;
	if (fmt == WeightFormat::Fp8Block2D)
		return &kFp8Block2DCpuOps;
	if (fmt == WeightFormat::Exl3)
		return &exl3_cpu_ops();
	if (fmt == WeightFormat::Fp4)
		return &fp4_cpu_ops();
	if (fmt == WeightFormat::Fitq)
		return &fitq_cpu_ops();
	if (fmt == WeightFormat::AwqGptq)
		return &awq_gptq_cpu_ops();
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
	if (ops->format == WeightFormat::GgmlBlock || ops->format == WeightFormat::MlxAffine ||
	    ops->format == WeightFormat::Fp8Block2D || ops->format == WeightFormat::Exl3 ||
	    ops->format == WeightFormat::Fp4 || ops->format == WeightFormat::Fitq ||
	    ops->format == WeightFormat::AwqGptq)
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
		if (ggml_has_global_scale(wb.format_flags)) {
			if (tv->ndims == 3u) {
				if (ggml_validate_expert(*tv, ne0, tv->dims[1], tv->dims[2]) != 0)
					return -EINVAL;
				out.resize(static_cast<size_t>(nelements));
				const uint64_t R = tv->dims[1];
				const uint32_t E = static_cast<uint32_t>(tv->dims[2]);
				for (uint32_t e = 0u; e < E; e++) {
					TensorView exp_tv{};
					int rc = ggml_slice_expert(*tv, e, 0u, R, exp_tv);
					if (rc != 0)
						return rc;
					float *dst = out.data() + static_cast<size_t>(e) * static_cast<size_t>(R * ne0);
					for (uint64_t r = 0u; r < R; r++)
						ggml_dequant_row(exp_tv.bundle, r, ne0, dst + r * ne0);
				}
				return 0;
			}
			if (ggml_validate_scale_plane(wb, 1u, /*is_expert=*/false) != 0)
				return -EINVAL;
		} else if (wb.n_planes != 1u || wb.format_flags != 0u) {
			return -EINVAL;
		}
	} else if (wb.format == WeightFormat::MlxAffine) {
		if (!mlx_bundle_geometry_valid(wb, ne0, nrows, true))
			return -EINVAL;
	} else if (wb.format == WeightFormat::Fp8Block2D) {
		if (tv->ndims == 2u) {
			if (fp8_validate_matrix(*tv, ne0, tv->dims[1]) != 0)
				return -EINVAL;
		} else if (tv->ndims == 3u) {
			if (fp8_validate_expert(*tv, ne0, tv->dims[1], tv->dims[2]) != 0)
				return -EINVAL;
			out.resize(static_cast<size_t>(nelements));
			const uint64_t R = tv->dims[1];
			const uint32_t E = static_cast<uint32_t>(tv->dims[2]);
			for (uint32_t e = 0u; e < E; e++) {
				TensorView exp_tv{};
				int rc = fp8_slice_expert(*tv, e, 0u, R, exp_tv);
				if (rc != 0)
					return rc;
				float *dst = out.data() + static_cast<size_t>(e) * static_cast<size_t>(R * ne0);
				for (uint64_t r = 0u; r < R; r++)
					fp8_dequant_row(exp_tv.bundle, r, ne0, dst + r * ne0);
			}
			return 0;
		} else {
			return -EINVAL;
		}
	} else if (wb.format == WeightFormat::Exl3) {
		const QuantCpuOps &ops = exl3_cpu_ops();
		const uint64_t K = tv->dims[0];
		const uint64_t R = tv->dims[1];
		const uint32_t E = (tv->ndims == 3u) ? static_cast<uint32_t>(tv->dims[2]) : 1u;
		if (tv->ndims == 2u) {
			if (ops.validate_matrix(*tv, K, R) != 0)
				return -EINVAL;
		} else if (tv->ndims == 3u) {
			if (ops.validate_expert(*tv, K, R, tv->dims[2]) != 0)
				return -EINVAL;
		} else {
			return -EINVAL;
		}
		uint64_t blk_floats = 0u;
		if (!checked_mul_u64(K, kExl3HadamardDim, blk_floats) ||
		    blk_floats > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		std::vector<float> blk(static_cast<size_t>(blk_floats));
		out.resize(static_cast<size_t>(nelements));
		for (uint32_t e = 0u; e < E; e++) {
			TensorView exp_tv{};
			const TensorView *src = tv;
			if (tv->ndims == 3u) {
				int rc = ops.slice_expert(*tv, e, 0u, R, exp_tv);
				if (rc != 0)
					return rc;
				src = &exp_tv;
			}
			float *dst = out.data() + static_cast<size_t>(e) * static_cast<size_t>(R * K);
			const uint64_t n_blk = src->bundle.format_meta[1] / kExl3HadamardDim;
			for (uint64_t blk_n = 0u; blk_n < n_blk; blk_n++) {
				exl3_dequant_block_128(src->bundle, blk_n, K, blk.data());
				const uint64_t r0 = blk_n * kExl3HadamardDim;
				for (uint64_t c = 0u; c < kExl3HadamardDim && r0 + c < R; c++)
					std::memcpy(dst + (r0 + c) * K, blk.data() + c * K,
						    static_cast<size_t>(K) * sizeof(float));
			}
		}
		return 0;
	} else if (wb.format == WeightFormat::Fp4) {
		const QuantCpuOps &ops = fp4_cpu_ops();
		if (tv->ndims == 2u) {
			if (ops.validate_matrix(*tv, ne0, tv->dims[1]) != 0)
				return -EINVAL;
		} else if (tv->ndims == 3u) {
			if (ops.validate_expert(*tv, ne0, tv->dims[1], tv->dims[2]) != 0)
				return -EINVAL;
			out.resize(static_cast<size_t>(nelements));
			const uint64_t R = tv->dims[1];
			const uint32_t E = static_cast<uint32_t>(tv->dims[2]);
			for (uint32_t e = 0u; e < E; e++) {
				TensorView exp_tv{};
				int rc = ops.slice_expert(*tv, e, 0u, R, exp_tv);
				if (rc != 0)
					return rc;
				float *dst = out.data() + static_cast<size_t>(e) * static_cast<size_t>(R * ne0);
				for (uint64_t r = 0u; r < R; r++)
					ops.dequant_row(exp_tv.bundle, r, ne0, dst + r * ne0);
			}
			return 0;
		} else {
			return -EINVAL;
		}
	} else {
		const QuantCpuOps *ops = find_quant_cpu_ops(wb.format);
		if (!ops)
			return -ENOTSUP;
		if (tv->ndims == 2u) {
			if (!ops->validate_matrix || ops->validate_matrix(*tv, ne0, tv->dims[1]) != 0)
				return -EINVAL;
		} else if (tv->ndims == 3u) {
			if (!ops->validate_expert || !ops->slice_expert || !ops->dequant_row ||
			    ops->validate_expert(*tv, ne0, tv->dims[1], tv->dims[2]) != 0)
				return -EINVAL;
			out.resize(static_cast<size_t>(nelements));
			const uint64_t R = tv->dims[1];
			const uint32_t E = static_cast<uint32_t>(tv->dims[2]);
			for (uint32_t e = 0u; e < E; e++) {
				TensorView exp_tv{};
				const int rc = ops->slice_expert(*tv, e, 0u, R, exp_tv);
				if (rc != 0)
					return rc;
				float *dst = out.data() + static_cast<size_t>(e) * static_cast<size_t>(R * ne0);
				for (uint64_t r = 0u; r < R; r++)
					ops->dequant_row(exp_tv.bundle, r, ne0, dst + r * ne0);
			}
			return 0;
		} else {
			return -EINVAL;
		}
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
		if (is_expert && pl.tile_row_phase != 0u)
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

int validate_materialized_weight_bundle(const WeightBundle &wb,
					uint64_t expected_in,
					uint64_t expected_out)
{
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes ||
	    expected_in == 0u || expected_out == 0u)
		return -EINVAL;
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		if (!wb.planes[p].data)
			return -EINVAL;
	}
	TensorView tv{};
	tv.format  = wb.format;
	tv.type    = wb.ggml_type;
	tv.ndims   = 2u;
	tv.dims[0] = expected_in;
	tv.dims[1] = expected_out;
	tv.dims[2] = 1u;
	tv.dims[3] = 1u;
	tv.data    = wb.planes[0].data;
	tv.nbytes  = wb.planes[0].nbytes;
	tv.bundle  = wb;
	return validate_weight_matrix(&tv, expected_in, expected_out);
}

void PleShardedTable::clear()
{
	shards_.clear();
	shard_ends_.clear();
	shard_ops_.clear();
	head_dim_   = 0u;
	total_rows_ = 0u;
}

int PleShardedTable::init(std::vector<WeightBundle> &&in_shards,
			  const uint64_t *shard_rows,
			  uint64_t expected_head_dim)
{
	clear();
	const size_t n_shards = in_shards.size();
	if (n_shards == 0u || !shard_rows || expected_head_dim == 0u)
		return -EINVAL;

	std::vector<uint64_t> ends(n_shards);
	std::vector<const QuantCpuOps *> ops_vec(n_shards, nullptr);
	uint64_t tot = 0u;
	for (size_t s = 0u; s < n_shards; s++) {
		if (shard_rows[s] == 0u || !checked_add_u64(tot, shard_rows[s], tot))
			return -EINVAL;
		const int vrc = validate_materialized_weight_bundle(in_shards[s], expected_head_dim, shard_rows[s]);
		if (vrc != 0)
			return vrc;
		const QuantCpuOps *ops = find_quant_cpu_ops(in_shards[s].format);
		if (!ops || !ops->dequant_row)
			return -ENOTSUP;
		ends[s]    = tot;
		ops_vec[s] = ops;
	}
	shards_     = std::move(in_shards);
	shard_ends_ = std::move(ends);
	shard_ops_  = std::move(ops_vec);
	head_dim_   = expected_head_dim;
	total_rows_ = tot;
	return 0;
}

int gather_ple_ngram_embeddings_table(const ModelConfig &cfg,
				      const std::vector<int32_t> &tok_hist,
				      uint32_t pos,
				      uint32_t n_tokens,
				      size_t ple_layer_idx,
				      const PleShardedTable &table,
				      float table_scale,
				      float *dst_out)
{
	if (!table.valid() || !dst_out)
		return -EINVAL;
	if (table.shards_.size() != table.shard_ends_.size() ||
	    table.shards_.size() != table.shard_ops_.size())
		return -EINVAL;
	if (pos > tok_hist.size() || n_tokens > tok_hist.size() - pos)
		return -EINVAL;

	const uint32_t ngram   = cfg.ple_ngram_size;
	const uint32_t h_per_n = cfg.ple_heads_per_ngram;
	const uint32_t n_heads = cfg.ple_n_heads;
	const uint32_t hdim    = cfg.ple_head_dim;
	if (ngram < 2u || h_per_n == 0u || n_heads == 0u || hdim == 0u ||
	    static_cast<uint64_t>(hdim) != table.head_dim_)
		return -EINVAL;

	const size_t n_pl = cfg.ple_layers.empty() ? 1u : cfg.ple_layers.size();
	if (ple_layer_idx >= n_pl)
		return -EINVAL;

	uint64_t emb_dim_u64 = 0u, total_floats_u64 = 0u, total_bytes_u64 = 0u;
	if (!checked_mul_u64(static_cast<uint64_t>(n_heads), static_cast<uint64_t>(hdim), emb_dim_u64) ||
	    !checked_mul_u64(static_cast<uint64_t>(n_tokens), emb_dim_u64, total_floats_u64) ||
	    !checked_mul_u64(total_floats_u64, static_cast<uint64_t>(sizeof(float)), total_bytes_u64) ||
	    total_bytes_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return -EINVAL;

	const size_t n_shards  = table.shards_.size();
	const uint64_t total_rows = table.total_rows_;
	const bool has_eos   = (cfg.ple_eos_token_id >= 0);
	const int32_t eos    = has_eos ? cfg.ple_eos_token_id : 0;
	const int32_t img_id = cfg.ple_image_token_id;
	const size_t emb_dim = static_cast<size_t>(emb_dim_u64);

	if (total_bytes_u64 > 0u)
		std::memset(dst_out, 0, static_cast<size_t>(total_bytes_u64));

	int32_t ctx_stack[64];
	std::vector<int32_t> ctx_heap;
	int32_t *ctx = ctx_stack;
	if (ngram > 64u) {
		ctx_heap.resize(ngram);
		ctx = ctx_heap.data();
	}

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint32_t p = pos + t;
		ctx[0] = tok_hist[p];
		bool cut = false;
		for (uint32_t s = 1u; s < ngram; s++) {
			if (cut || p < s) {
				cut = true;
				ctx[s] = eos;
			} else {
				const int32_t prev = tok_hist[p - s];
				if ((has_eos && prev == eos) || (img_id >= 0 && prev == img_id)) {
					cut = true;
					ctx[s] = eos;
				} else {
					ctx[s] = prev;
				}
			}
		}

		float *tok_dst = dst_out + static_cast<size_t>(t) * emb_dim;
		for (uint32_t n = 2u; n <= ngram; n++) {
			const uint64_t head_base =
				static_cast<uint64_t>(n - 2u) * static_cast<uint64_t>(h_per_n);
			if (head_base >= static_cast<uint64_t>(n_heads))
				break;
			for (uint32_t k = 0u; k < h_per_n; k++) {
				const uint64_t h_i64 = head_base + static_cast<uint64_t>(k);
				if (h_i64 >= static_cast<uint64_t>(n_heads))
					break;
				const uint32_t h_i = static_cast<uint32_t>(h_i64);

				size_t m_base = 0u;
				if (cfg.ple_layer_multipliers.size() == n_pl * n_heads * ngram)
					m_base = (ple_layer_idx * n_heads + h_i) * ngram;
				else if (cfg.ple_layer_multipliers.size() == n_pl * ngram)
					m_base = ple_layer_idx * ngram;
				else if (cfg.ple_layer_multipliers.size() == static_cast<size_t>(n_heads) * ngram)
					m_base = static_cast<size_t>(h_i) * ngram;

				uint64_t mixed = 0u;
				for (uint32_t j = 0u; j < n; j++) {
					const uint64_t mult_j =
						(m_base + j < cfg.ple_layer_multipliers.size())
							? cfg.ple_layer_multipliers[m_base + j]
							: 1u;
					mixed ^= static_cast<uint64_t>(static_cast<int64_t>(ctx[j])) * mult_j;
				}

				uint32_t hv = 1u;
				if (cfg.ple_head_vocab_sizes.size() == n_pl * n_heads)
					hv = cfg.ple_head_vocab_sizes[ple_layer_idx * n_heads + h_i];
				else if (h_i < cfg.ple_head_vocab_sizes.size())
					hv = cfg.ple_head_vocab_sizes[h_i];
				if (hv == 0u)
					hv = 1u;

				uint32_t ho = 0u;
				if (cfg.ple_head_offsets.size() == n_pl * n_heads)
					ho = cfg.ple_head_offsets[ple_layer_idx * n_heads + h_i];
				else if (h_i < cfg.ple_head_offsets.size())
					ho = cfg.ple_head_offsets[h_i];

				const uint64_t row = (mixed % static_cast<uint64_t>(hv)) +
						     static_cast<uint64_t>(ho);
				if (row >= total_rows)
					return -EINVAL;

				size_t s_idx = 0u;
				uint64_t local_row = row;
				if (n_shards > 1u) {
					auto it = std::upper_bound(table.shard_ends_.begin(),
								   table.shard_ends_.end(), row);
					s_idx = static_cast<size_t>(it - table.shard_ends_.begin());
					if (s_idx >= n_shards)
						return -EINVAL;
					const uint64_t s_base = (s_idx > 0u) ? table.shard_ends_[s_idx - 1u] : 0u;
					local_row = row - s_base;
				}
				if (!table.shard_ops_[s_idx])
					return -EINVAL;

				float *h_dst = tok_dst + static_cast<size_t>(h_i) * hdim;
				table.shard_ops_[s_idx]->dequant_row(table.shards_[s_idx], local_row, hdim, h_dst);
				if (table_scale != 1.0f) {
					for (uint32_t d = 0u; d < hdim; d++)
						h_dst[d] *= table_scale;
				}
			}
		}
	}
	return 0;
}

int gather_ple_ngram_embeddings_sharded(const ModelConfig &cfg,
					const std::vector<int32_t> &tok_hist,
					uint32_t pos,
					uint32_t n_tokens,
					size_t ple_layer_idx,
					const WeightBundle *shard_bundles,
					const uint64_t *shard_rows,
					size_t n_shards,
					float table_scale,
					float *dst_out)
{
	if (!shard_bundles || !shard_rows || n_shards == 0u || !dst_out)
		return -EINVAL;
	PleShardedTable tbl;
	std::vector<WeightBundle> copy(shard_bundles, shard_bundles + n_shards);
	const int irc = tbl.init(std::move(copy), shard_rows, cfg.ple_head_dim);
	if (irc != 0)
		return irc;
	return gather_ple_ngram_embeddings_table(cfg, tok_hist, pos, n_tokens,
						 ple_layer_idx, tbl, table_scale, dst_out);
}

int gather_ple_ngram_embeddings_bundle(const ModelConfig &cfg,
				       const std::vector<int32_t> &tok_hist,
				       uint32_t pos,
				       uint32_t n_tokens,
				       size_t ple_layer_idx,
				       const WeightBundle &table_bundle,
				       uint64_t table_rows,
				       float table_scale,
				       float *dst_out)
{
	return gather_ple_ngram_embeddings_sharded(cfg, tok_hist, pos, n_tokens,
						   ple_layer_idx, &table_bundle,
						   &table_rows, 1u, table_scale, dst_out);
}

} /* namespace cinder */
