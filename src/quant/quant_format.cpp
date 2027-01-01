/*
 * Cinder: quant/quant_format.cpp
 *
 * Built-in CPU format registry dispatch, WeightBundle promotion/validation,
 * layout-aware plane byte-span and slicing helpers, and full-tensor FP32 loading.
 */

#include "core/model_config.h"
#include "quant/ggml_dequant.h"
#include "quant/internal/quant_format_internal.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace cinder
{
namespace
{

using quant_detail::checked_add_u64;
using quant_detail::checked_mul_u64;

struct CustomQuantRegistry {
	static constexpr size_t kMaxCustom = 16u;
	std::mutex mu;
	QuantCpuOps entries[kMaxCustom]{};
	size_t count = 0u;
};

CustomQuantRegistry &custom_registry()
{
	static CustomQuantRegistry reg;
	return reg;
}

} /* namespace */

size_t builtin_quant_cpu_ops_count()
{
	return kKnownWeightFormatCount;
}

const QuantCpuOps *builtin_quant_cpu_ops(size_t index)
{
	switch (index) {
	case 0u:
		return &ggml_cpu_ops();
	case 1u:
		return &mlx_affine_cpu_ops();
	case 2u:
		return &fp8_block2d_cpu_ops();
	case 3u:
		return &exl3_cpu_ops();
	case 4u:
		return &fp4_cpu_ops();
	case 5u:
		return &fitq_cpu_ops();
	case 6u:
		return &awq_gptq_cpu_ops();
	default:
		return nullptr;
	}
}

const QuantCpuOps *find_quant_cpu_ops(WeightFormat fmt)
{
	for (size_t i = 0u; i < builtin_quant_cpu_ops_count(); i++) {
		const QuantCpuOps *ops = builtin_quant_cpu_ops(i);
		if (ops && ops->format == fmt)
			return ops;
	}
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
	if (!ops || ops->format == WeightFormat::Unknown || !ops->validate_matrix ||
	    !ops->validate_expert || !ops->slice_rows || !ops->slice_expert || !ops->dequant_row ||
	    !ops->dot_row)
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
	b.format = tv.format;
	b.ggml_type = tv.type;
	b.materialized = (tv.data != nullptr);
	if (tv.format == WeightFormat::GgmlBlock && tv.data && tv.dims[0] > 0u) {
		const size_t rb = ggml_row_nbytes(tv.type, tv.dims[0]);
		if (rb > 0u && rb <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
			uint64_t exp_stride = static_cast<uint64_t>(tv.nbytes);
			if (tv.ndims >= 3u) {
				if (!checked_mul_u64(tv.dims[1], static_cast<uint64_t>(rb),
				                     exp_stride))
					return b;
			}
			b.n_planes = 1u;
			b.planes[0].data = tv.data;
			b.planes[0].nbytes = tv.nbytes;
			b.planes[0].row_bytes = static_cast<uint32_t>(rb);
			b.planes[0].expert_stride = exp_stride;
			b.planes[0].dtype = PlaneDtype::RawBlock;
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
				const QuantCpuOps &ops = ggml_cpu_ops();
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
					float *dst =
						out.data() + static_cast<size_t>(e) *
								     static_cast<size_t>(R * ne0);
					for (uint64_t r = 0u; r < R; r++)
						ops.dequant_row(exp_tv.bundle, r, ne0,
						                dst + r * ne0);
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
		const QuantCpuOps &ops = fp8_block2d_cpu_ops();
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
				float *dst = out.data() +
				             static_cast<size_t>(e) * static_cast<size_t>(R * ne0);
				for (uint64_t r = 0u; r < R; r++)
					ops.dequant_row(exp_tv.bundle, r, ne0, dst + r * ne0);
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
			float *dst =
				out.data() + static_cast<size_t>(e) * static_cast<size_t>(R * K);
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
				float *dst = out.data() +
				             static_cast<size_t>(e) * static_cast<size_t>(R * ne0);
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
			if (!ops->validate_matrix ||
			    ops->validate_matrix(*tv, ne0, tv->dims[1]) != 0)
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
				float *dst = out.data() +
				             static_cast<size_t>(e) * static_cast<size_t>(R * ne0);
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

int weight_plane_byte_span(const WeightPlane &pl, uint64_t rows, bool is_expert,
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

int weight_plane_row_slice_span(const WeightPlane &pl, uint64_t total_rows, uint64_t row_off,
                                uint64_t n_rows, size_t &out_byte_off, size_t &out_byte_len,
                                uint16_t *out_row_phase)
{
	out_byte_off = 0u;
	out_byte_len = 0u;
	if (out_row_phase)
		*out_row_phase = 0u;
	if (total_rows == 0u || n_rows == 0u || row_off > total_rows ||
	    n_rows > total_rows - row_off)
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
		uint64_t tile_off = 0u;
		uint64_t tile_cnt = 0u;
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
			if (!checked_add_u64(static_cast<uint64_t>(pl.tile_row_phase), row_off,
			                     abs_off))
				return -EINVAL;
			tile_off = abs_off / tr;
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

int weight_plane_expert_slice_span(const WeightPlane &pl, uint64_t rows, uint32_t exp_start,
                                   uint32_t n_local, uint64_t &out_exp_stride, size_t &out_byte_off,
                                   size_t &out_byte_len)
{
	out_exp_stride = 0u;
	out_byte_off = 0u;
	out_byte_len = 0u;
	if (rows == 0u)
		return -EINVAL;

	if (pl.layout == PlaneLayout::InputVec || pl.layout == PlaneLayout::OpaqueBlob) {
		if (pl.nbytes == 0u)
			return -EINVAL;
		if (pl.expert_stride == 0u) {
			/* Shared single auxiliary vector / blob across all experts. */
			out_exp_stride = 0u;
			out_byte_off = 0u;
			out_byte_len = (n_local == 0u) ? 0u : pl.nbytes;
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
		out_byte_off = (n_local == 0u) ? 0u : static_cast<size_t>(off);
		out_byte_len = static_cast<size_t>(len);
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
	    !checked_mul_u64(static_cast<uint64_t>(n_local), stride, len) || off > pl.nbytes ||
	    len > pl.nbytes - off ||
	    off > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
	    len > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return -EINVAL;

	out_exp_stride = stride;
	out_byte_off = (n_local == 0u) ? 0u : static_cast<size_t>(off);
	out_byte_len = static_cast<size_t>(len);
	return 0;
}

int validate_weight_matrix(const TensorView *tv, uint64_t expected_in, uint64_t expected_out)
{
	if (!tv)
		return -EINVAL;
	const QuantCpuOps *ops = find_quant_cpu_ops(tv->format);
	if (!ops)
		return -ENOTSUP;
	return ops->validate_matrix(*tv, expected_in, expected_out);
}

int validate_weight_expert(const TensorView *tv, uint64_t expected_in, uint64_t expected_out,
                           uint64_t expected_experts)
{
	if (!tv)
		return -EINVAL;
	const QuantCpuOps *ops = find_quant_cpu_ops(tv->format);
	if (!ops)
		return -ENOTSUP;
	return ops->validate_expert(*tv, expected_in, expected_out, expected_experts);
}

int slice_weight_rows(const TensorView &mat, uint64_t row_off, uint64_t n_rows, TensorView &out)
{
	const QuantCpuOps *ops = find_quant_cpu_ops(mat.format);
	if (!ops)
		return -ENOTSUP;
	if (!ops->plan_rows)
		return ops->slice_rows(mat, row_off, n_rows, out);
	if (mat.ndims != 2u || mat.dims[0] == 0u || mat.dims[1] == 0u || n_rows == 0u)
		return -EINVAL;
	const WeightBundle src = weight_bundle_from_tensor_view(mat);
	if (!src.materialized || src.n_planes == 0u || src.format != mat.format ||
	    src.ggml_type != mat.type)
		return -EINVAL;
	const WeightSlicePlan plan =
		plan_weight_rows(src, mat.dims[0], mat.dims[1], row_off, n_rows);
	if (plan.status != SlicePlanStatus::Ready)
		return (plan.err_code != 0) ? plan.err_code : -EINVAL;
	WeightBundle bound{};
	const int brc = bind_weight_slice(src, plan, bound);
	if (brc != 0)
		return brc;
	TensorView res = mat;
	res.ndims = 2u;
	res.dims[0] = mat.dims[0];
	res.dims[1] = n_rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle = bound;
	res.data = bound.planes[0].data;
	res.nbytes = bound.planes[0].nbytes;
	out = std::move(res);
	return 0;
}

int slice_weight_expert_2d(const TensorView &t3d, uint32_t expert_idx, uint64_t row_off,
                           uint64_t n_rows, TensorView &out)
{
	const QuantCpuOps *ops = find_quant_cpu_ops(t3d.format);
	if (!ops)
		return -ENOTSUP;
	return ops->slice_expert(t3d, expert_idx, row_off, n_rows, out);
}

void dequant_weight_row(const WeightBundle &b, uint64_t row_idx, uint64_t ne0, float *out)
{
	const QuantCpuOps *ops = find_quant_cpu_ops(b.format);
	if (!ops) {
		if (out && ne0 > 0u)
			std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
	ops->dequant_row(b, row_idx, ne0, out);
}

float dot_weight_row(const WeightBundle &b, uint64_t row_idx, const float *x, uint64_t ne0)
{
	const QuantCpuOps *ops = find_quant_cpu_ops(b.format);
	if (!ops)
		return 0.0f;
	return ops->dot_row(b, row_idx, x, ne0);
}

int validate_materialized_weight_bundle(const WeightBundle &wb, uint64_t expected_in,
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
	tv.format = wb.format;
	tv.type = wb.ggml_type;
	tv.ndims = 2u;
	tv.dims[0] = expected_in;
	tv.dims[1] = expected_out;
	tv.dims[2] = 1u;
	tv.dims[3] = 1u;
	tv.data = wb.planes[0].data;
	tv.nbytes = wb.planes[0].nbytes;
	tv.bundle = wb;
	return validate_weight_matrix(&tv, expected_in, expected_out);
}

int unwrap_expert_compute_bundle(const WeightBundle &storage_1exp, uint64_t K, uint64_t R,
                                 WeightBundle &out_2d)
{
	out_2d = WeightBundle{};
	const QuantCpuOps *ops = find_quant_cpu_ops(storage_1exp.format);
	if (!ops)
		return -ENOTSUP;
	if (ops->unwrap_expert)
		return ops->unwrap_expert(storage_1exp, K, R, out_2d);
	if (!storage_1exp.materialized || storage_1exp.n_planes == 0u ||
	    storage_1exp.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	WeightBundle tmp = storage_1exp;
	for (uint32_t p = 0u; p < tmp.n_planes; p++) {
		if (tmp.planes[p].expert_stride > 0u &&
		    tmp.planes[p].nbytes != tmp.planes[p].expert_stride)
			return -EINVAL;
		tmp.planes[p].expert_stride = 0u;
	}
	const int rc = validate_materialized_weight_bundle(tmp, K, R);
	if (rc != 0)
		return rc;
	out_2d = tmp;
	return 0;
}

} /* namespace cinder */
