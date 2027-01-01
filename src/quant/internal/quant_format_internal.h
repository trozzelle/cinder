/*
 * Cinder: quant/internal/quant_format_internal.h
 *
 * Private shared helpers and built-in CPU ops declarations for src/quant/.
 * Never include outside src/quant/.
 */
#ifndef CINDER_QUANT_FORMAT_INTERNAL_H
#define CINDER_QUANT_FORMAT_INTERNAL_H

#include "core/model_config.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace cinder::quant_detail
{

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t &out)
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

inline bool plane_row_bounds_ok(const WeightPlane &pl, uint64_t row_idx, uint64_t min_row_bytes,
                                size_t &out_offset)
{
	if (!pl.data || pl.layout != PlaneLayout::RowMajor || pl.row_bytes == 0u ||
	    static_cast<uint64_t>(pl.row_bytes) < min_row_bytes)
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

} /* namespace cinder::quant_detail */

namespace cinder
{

const QuantCpuOps &ggml_cpu_ops();
const QuantCpuOps &mlx_affine_cpu_ops();
const QuantCpuOps &fp8_block2d_cpu_ops();

int ggml_validate_scale_plane(const WeightBundle &b, uint64_t expected_experts, bool is_expert);

bool mlx_bundle_geometry_valid(const WeightBundle &b, uint64_t expected_in, uint64_t total_rows,
                               bool require_materialized);

} /* namespace cinder */

#endif /* CINDER_QUANT_FORMAT_INTERNAL_H */
