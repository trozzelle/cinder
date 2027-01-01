/*
 * Cinder: quant/quant_slice_plan.h
 *
 * Executable, metadata-only 2D row-slice planning (SlicePlanStatus,
 * WeightSlicePlan, plan_weight_rows, plan_nway_row_split) and payload binding
 * (bind_weight_slice). Derives split-vs-fused routing directly from each
 * format's registered QuantCpuOps::plan_rows callback with zero hand-maintained
 * capability flags (ADR 0002 / ADR 0006 L2Q zero-GPU contract).
 */
#ifndef CINDER_QUANT_QUANT_SLICE_PLAN_H
#define CINDER_QUANT_QUANT_SLICE_PLAN_H

#include "core/model_config.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder
{

enum class SlicePlanStatus : uint8_t {
	Ready = 0,       /* Valid physical slice descriptor produced */
	Unsliceable = 1, /* Valid source & range; format/alignment requires fused fallback */
	HardError =
		2, /* Invalid source, corrupt metadata, OOB, or missing handler; NEVER fall back */
};

struct PlaneSliceSpan {
	uint8_t src_plane = 0u;
	size_t byte_off = 0u;
	size_t byte_len = 0u;
	uint16_t tile_row_phase = 0u;
};

struct WeightSlicePlan {
	SlicePlanStatus status = SlicePlanStatus::HardError;
	int err_code =
		-EINVAL; /* 0 on Ready, -ENOTSUP on Unsliceable, negative errno on HardError */
	uint64_t K = 0u;
	uint64_t R = 0u;
	WeightBundle
		out_meta{}; /* Complete output metadata (data pointers are nullptr, materialized = false) */
	PlaneSliceSpan spans[kMaxWeightPlanes]{};
};

/*
 * Plan a 2D row slice [row_off, row_off + n_rows) of a [K, R] WeightBundle
 * purely from metadata (works whether src.materialized is true or false).
 * Only SlicePlanStatus::Unsliceable authorizes fused fallback.
 */
[[nodiscard]] WeightSlicePlan plan_weight_rows(const WeightBundle &src, uint64_t K, uint64_t R,
                                               uint64_t row_off, uint64_t n_rows);

/*
 * Plan N contiguous row partitions starting at `base_row_off` with heights
 * `part_rows[0..n_parts-1]` inside a [K, R] WeightBundle.
 * Returns Ready iff every partition is Ready (populating `out_plans` of size `n_parts`);
 * returns Unsliceable iff source & range are valid but at least one partition cannot
 * physically slice (clearing `out_plans`, setting `*out_err = -ENOTSUP`);
 * returns HardError on any invalid input, malformed parent, or missing handler.
 */
[[nodiscard]] SlicePlanStatus plan_nway_row_split(const WeightBundle &src, uint64_t K, uint64_t R,
                                                  uint64_t base_row_off, const uint32_t *part_rows,
                                                  uint32_t n_parts,
                                                  std::vector<WeightSlicePlan> &out_plans,
                                                  int *out_err = nullptr);

/*
 * Bind a Ready WeightSlicePlan against a materialized source WeightBundle,
 * producing a materialized 2D sliced WeightBundle pointing into `src_materialized`.
 */
[[nodiscard]] int bind_weight_slice(const WeightBundle &src_materialized,
                                    const WeightSlicePlan &plan, WeightBundle &out_bound);

} /* namespace cinder */

#endif /* CINDER_QUANT_QUANT_SLICE_PLAN_H */
