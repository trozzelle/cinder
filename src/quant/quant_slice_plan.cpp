/*
 * Cinder: quant/quant_slice_plan.cpp
 *
 * Executable 2D row-slice planner, N-way row partition planner, and payload
 * binder backed by QuantCpuOps::plan_rows.
 */

#include "quant/quant_slice_plan.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <limits>

namespace cinder
{

WeightSlicePlan plan_weight_rows(const WeightBundle &src, uint64_t K, uint64_t R, uint64_t row_off,
                                 uint64_t n_rows)
{
	WeightSlicePlan plan{};
	plan.status = SlicePlanStatus::HardError;
	plan.err_code = -EINVAL;

	if (K == 0u || R == 0u || n_rows == 0u || row_off > R || n_rows > R - row_off ||
	    src.n_planes == 0u || src.n_planes > kMaxWeightPlanes)
		return plan;

	const QuantCpuOps *ops = find_quant_cpu_ops(src.format);
	if (!ops || !ops->plan_rows) {
		/* Missing format handler is a HardError, never an Unsliceable fused-fallback signal. */
		plan.err_code = -ENOTSUP;
		return plan;
	}

	WeightBundle meta = src;
	meta.materialized = false;
	for (uint32_t p = 0u; p < meta.n_planes && p < kMaxWeightPlanes; p++)
		meta.planes[p].data = nullptr;

	ops->plan_rows(meta, K, R, row_off, n_rows, plan);
	if (plan.status == SlicePlanStatus::Ready) {
		plan.err_code = 0;
		plan.K = K;
		plan.R = n_rows;
		plan.out_meta.materialized = false;
		for (uint32_t p = 0u; p < plan.out_meta.n_planes && p < kMaxWeightPlanes; p++)
			plan.out_meta.planes[p].data = nullptr;
	} else if (plan.status == SlicePlanStatus::Unsliceable) {
		plan.err_code = -ENOTSUP;
		plan.out_meta = WeightBundle{};
	} else {
		if (plan.err_code == 0)
			plan.err_code = -EINVAL;
		plan.out_meta = WeightBundle{};
	}
	return plan;
}

SlicePlanStatus plan_nway_row_split(const WeightBundle &src, uint64_t K, uint64_t R,
                                    uint64_t base_row_off, const uint32_t *part_rows,
                                    uint32_t n_parts, std::vector<WeightSlicePlan> &out_plans,
                                    int *out_err)
{
	out_plans.clear();
	auto fail = [&](SlicePlanStatus st, int rc) {
		out_plans.clear();
		if (out_err)
			*out_err = rc;
		return st;
	};

	if (K == 0u || R == 0u || !part_rows || n_parts == 0u || base_row_off > R)
		return fail(SlicePlanStatus::HardError, -EINVAL);

	uint64_t total_rows = 0u;
	for (uint32_t i = 0u; i < n_parts; i++) {
		if (part_rows[i] == 0u || part_rows[i] > R - base_row_off - total_rows)
			return fail(SlicePlanStatus::HardError, -EINVAL);
		total_rows += part_rows[i];
	}

	std::vector<WeightSlicePlan> plans;
	plans.reserve(n_parts);
	uint64_t cur = base_row_off;
	for (uint32_t i = 0u; i < n_parts; i++) {
		WeightSlicePlan p = plan_weight_rows(src, K, R, cur, part_rows[i]);
		if (p.status == SlicePlanStatus::HardError)
			return fail(SlicePlanStatus::HardError, p.err_code);
		if (p.status == SlicePlanStatus::Unsliceable)
			return fail(SlicePlanStatus::Unsliceable, -ENOTSUP);
		plans.push_back(p);
		cur += part_rows[i];
	}

	out_plans = std::move(plans);
	if (out_err)
		*out_err = 0;
	return SlicePlanStatus::Ready;
}

int bind_weight_slice(const WeightBundle &src_materialized, const WeightSlicePlan &plan,
                      WeightBundle &out_bound)
{
	auto fail = [&](int rc) {
		out_bound = WeightBundle{};
		return rc;
	};
	if (plan.status != SlicePlanStatus::Ready)
		return fail((plan.err_code != 0) ? plan.err_code : -EINVAL);
	if (!src_materialized.materialized || src_materialized.format != plan.out_meta.format ||
	    plan.out_meta.n_planes == 0u || plan.out_meta.n_planes > kMaxWeightPlanes ||
	    src_materialized.n_planes == 0u || src_materialized.n_planes > kMaxWeightPlanes)
		return fail(-EINVAL);

	WeightBundle bound = plan.out_meta;
	bound.materialized = true;
	for (uint32_t p = 0u; p < bound.n_planes; p++) {
		const PlaneSliceSpan &sp = plan.spans[p];
		if (sp.src_plane >= src_materialized.n_planes)
			return fail(-EINVAL);
		const WeightPlane &src_pl = src_materialized.planes[sp.src_plane];
		if (!src_pl.data || sp.byte_off > src_pl.nbytes ||
		    sp.byte_len > src_pl.nbytes - sp.byte_off)
			return fail(-EINVAL);
		bound.planes[p].data = src_pl.data + sp.byte_off;
		bound.planes[p].nbytes = sp.byte_len;
		bound.planes[p].tile_row_phase = sp.tile_row_phase;
	}

	out_bound = bound;
	return 0;
}

} /* namespace cinder */
