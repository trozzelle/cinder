/*
 * Cinder: fit/model_fit/placement_split.cpp
 *
 * Non-cached ExpertSplit and LayerSplit placement solvers.
 */

#include "fit/model_fit/internal/model_fit_internal.h"

#include "core/engine_config.h"
#include "fit/model_fit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "core/kv_types.h"
#include <vector>

namespace cinder
{
namespace fit_detail
{

bool try_expert_split(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                      uint64_t avail_first, uint64_t avail_second, GpuChoice first_gpu,
                      GpuChoice second_gpu, uint64_t metal_budget, uint64_t hip_budget,
                      FitPlan &out)
{
	if (!fp.is_moe || fp.routed_expert_bytes == 0u || avail_first == 0u || avail_second == 0u)
		return false;
	if (fp.n_experts == 1u)
		return false;
	if (!req.mode_explicit && second_gpu == GpuChoice::Hip && avail_second < kMinHipSplitBudget)
		return false;
	const FitRequest req_first = req_for_partition_device(fp, req, hw, first_gpu);
	const uint32_t kv_cap_first = partition_kv_cap(fp, hw, first_gpu);
	const uint64_t first_trunk_w = apply_signed_delta(
		fp.shared_trunk_bytes, mla_kvb_resident_delta(fp, 0u, fp.n_layers, first_gpu));
	const uint32_t slots = std::max<uint32_t>(1u, req_first.max_batch_size);
	const uint32_t sizing_ctx = resolve_ctx_for_sizing(fp, req_first.requested_context_len);
	const uint64_t second_overhead = resolve_partition_scratch_bytes(
		fp, req_first, /*experts_only=*/true, /*has_head=*/false, slots, sizing_ctx);
	const uint64_t second_fixed = fp.replicated_latent_bytes + second_overhead;
	if (avail_second <= second_fixed)
		return false;

	const uint64_t second_room = avail_second - second_fixed;
	double raw_ratio = 0.0;
	bool target_from_calibration = false;
	if (req.mode_explicit && std::isfinite(req.expert_ratio) && req.expert_ratio > 0.0f) {
		raw_ratio = std::clamp(static_cast<double>(req.expert_ratio), 0.0, 1.0);
	} else {
		const double cap_ratio =
			std::min(1.0, static_cast<double>(second_room) /
		                              static_cast<double>(fp.routed_expert_bytes));
		raw_ratio = cap_ratio;
		const bool is_metal_hip_pair =
			(first_gpu == GpuChoice::Hip && second_gpu == GpuChoice::Metal) ||
			(first_gpu == GpuChoice::Metal && second_gpu == GpuChoice::Hip);
		const bool has_cal_worker = std::isfinite(req.calibrated_hip_split_ratio) &&
		                            req.calibrated_hip_split_ratio > 0.0f &&
		                            is_metal_hip_pair;
		const bool has_default_worker = !has_cal_worker && req.mode_explicit;
		if (has_cal_worker || has_default_worker) {
			double worker_target = 0.35;
			if (has_cal_worker) {
				const double cal_hip = std::clamp(
					static_cast<double>(req.calibrated_hip_split_ratio), 0.15,
					0.85);
				worker_target =
					(second_gpu == GpuChoice::Hip) ? cal_hip : (1.0 - cal_hip);
			}
			/* Never reduce worker offload below what first_gpu needs for trunk + states + target context KV. */
			const uint32_t target_ctx =
				(req_first.requested_context_len > 0u)
					? req_first.requested_context_len
					: std::min<uint32_t>(
						  std::max<uint32_t>(fp.max_model_context, 2048u),
						  32768u);
			const uint64_t first_non_exp = compute_exact_partition_bytes(
				fp, req_first, 0u, fp.n_layers, target_ctx, slots, first_trunk_w,
				/*experts_only=*/false, /*has_head=*/true, 0u, kv_cap_first);
			const uint64_t first_exp_cap = sat_sub(avail_first, first_non_exp);
			const uint64_t must_offload =
				sat_sub(fp.routed_expert_bytes, first_exp_cap);
			double min_offload = static_cast<double>(must_offload) /
			                     static_cast<double>(fp.routed_expert_bytes);
			if (fp.n_experts >= 2u && must_offload > 0u) {
				/* Round required offload UP to whole-expert granularity so floor(raw_ratio * n_experts) never under-offloads. */
				const uint64_t min_exps =
					(must_offload * static_cast<uint64_t>(fp.n_experts) +
				         fp.routed_expert_bytes - 1ull) /
					fp.routed_expert_bytes;
				min_offload = (static_cast<double>(std::min<uint64_t>(
						       min_exps, fp.n_experts - 1u)) +
				               1e-6) /
				              static_cast<double>(fp.n_experts);
			}
			const double desired = std::max(worker_target, min_offload);
			if (desired <= cap_ratio) {
				raw_ratio = desired;
				target_from_calibration = (min_offload <= worker_target);
			}
		}
		if (raw_ratio < 0.10)
			return false;
	}

	/* Snap ratio to whole expert granularity (cap n_experts - 1). */
	const bool explicit_ratio =
		(req.mode_explicit && std::isfinite(req.expert_ratio) && req.expert_ratio > 0.0f);
	float ratio = static_cast<float>(raw_ratio);
	uint64_t second_exp_bytes = static_cast<uint64_t>(
		std::floor(raw_ratio * static_cast<double>(fp.routed_expert_bytes)));
	if (fp.n_experts >= 2u) {
		uint32_t sec_exps = 0u;
		if (explicit_ratio || target_from_calibration) {
			long rounded = std::lround(raw_ratio * static_cast<double>(fp.n_experts));
			sec_exps = static_cast<uint32_t>(std::clamp<long>(
				rounded, 1l, static_cast<long>(fp.n_experts - 1u)));
			if (target_from_calibration &&
			    (fp.routed_expert_bytes * static_cast<uint64_t>(sec_exps)) /
			                    fp.n_experts >
			            second_room) {
				sec_exps = static_cast<uint32_t>(
					std::floor(raw_ratio * static_cast<double>(fp.n_experts)));
			}
		} else {
			sec_exps = static_cast<uint32_t>(
				std::floor(raw_ratio * static_cast<double>(fp.n_experts)));
		}
		if (sec_exps == 0u)
			return false;
		sec_exps = std::min(sec_exps, fp.n_experts - 1u);
		ratio = static_cast<float>(sec_exps) / static_cast<float>(fp.n_experts);
		second_exp_bytes =
			(fp.routed_expert_bytes * static_cast<uint64_t>(sec_exps)) / fp.n_experts;
	}
	if (second_exp_bytes > second_room)
		return false;
	const uint64_t first_exp_bytes = sat_sub(fp.routed_expert_bytes, second_exp_bytes);
	uint32_t ctx = 0u;
	uint64_t first_total = 0u;
	if (!fit_partition_context(fp, req_first, 0u, fp.n_layers, slots, avail_first,
	                           first_trunk_w + first_exp_bytes,
	                           /*experts_only=*/false, /*has_head=*/true, ctx, first_total, 0u,
	                           kv_cap_first)) {
		return false;
	}
	const uint64_t final_second_overhead = resolve_partition_scratch_bytes(
		fp, req_first, /*experts_only=*/true, /*has_head=*/false, slots, ctx);
	const uint64_t final_second_bytes =
		fp.replicated_latent_bytes + second_exp_bytes + final_second_overhead;
	if (final_second_bytes > avail_second)
		return false;

	out = FitPlan{};
	out.fits = true;
	out.chosen_mode = FitExecMode::ExpertSplit;
	out.first_gpu = first_gpu;
	out.second_gpu = second_gpu;
	out.expert_ratio = ratio;
	out.resolved_context_len = ctx;
	out.metal_bytes = (first_gpu == GpuChoice::Metal ? first_total : 0u) +
	                  (second_gpu == GpuChoice::Metal ? final_second_bytes : 0u);
	out.hip_bytes = (first_gpu == GpuChoice::Hip ? first_total : 0u) +
	                (second_gpu == GpuChoice::Hip ? final_second_bytes : 0u);
	out.metal_budget_bytes = metal_budget;
	out.hip_budget_bytes = hip_budget;
	return true;
}

bool reconcile_layer_pair_ctx(const ModelFootprint &fp, const FitRequest &req_first,
                              const FitRequest &req_second, uint32_t kv_cap_first,
                              uint32_t kv_cap_second, uint32_t split, uint32_t slots,
                              uint64_t avail_first, uint64_t avail_second, uint64_t weight_first,
                              uint64_t weight_second, uint32_t ctx_1, uint32_t ctx_2,
                              bool same_device, uint32_t &out_ctx, uint64_t &out_adj_1,
                              uint64_t &out_adj_2)
{
	const bool exact_ctx = (req_first.requested_context_len > 0u);
	auto pair_fits = [&](uint64_t a1, uint64_t a2) -> bool {
		if (same_device)
			return a1 <= avail_first && a2 <= avail_first - a1;
		return a1 <= avail_first && a2 <= avail_second;
	};
	out_ctx = std::min(ctx_1, ctx_2);
	if (exact_ctx) {
		out_adj_1 = compute_exact_partition_bytes(
			fp, req_first, 0u, split, out_ctx, slots, weight_first,
			/*experts_only=*/false, /*has_head=*/false, 0u, kv_cap_first);
		out_adj_2 = compute_exact_partition_bytes(
			fp, req_second, split, fp.n_layers, out_ctx, slots, weight_second,
			/*experts_only=*/false, /*has_head=*/true, 0u, kv_cap_second);
		return pair_fits(out_adj_1, out_adj_2);
	}
	const uint32_t min_ctx = std::min(kMinAutoContext, effective_auto_cap(fp));
	out_adj_1 = compute_exact_partition_bytes(
		fp, req_first, 0u, split, out_ctx, slots, weight_first,
		/*experts_only=*/false, /*has_head=*/false, 0u, kv_cap_first);
	out_adj_2 = compute_exact_partition_bytes(
		fp, req_second, split, fp.n_layers, out_ctx, slots, weight_second,
		/*experts_only=*/false, /*has_head=*/true, 0u, kv_cap_second);
	if (pair_fits(out_adj_1, out_adj_2))
		return true;
	const uint64_t min_1 = compute_exact_partition_bytes(
		fp, req_first, 0u, split, min_ctx, slots, weight_first,
		/*experts_only=*/false, /*has_head=*/false, 0u, kv_cap_first);
	const uint64_t min_2 = compute_exact_partition_bytes(
		fp, req_second, split, fp.n_layers, min_ctx, slots, weight_second,
		/*experts_only=*/false, /*has_head=*/true, 0u, kv_cap_second);
	if (!pair_fits(min_1, min_2))
		return false;
	uint32_t best_ctx = min_ctx;
	uint64_t best_1 = min_1;
	uint64_t best_2 = min_2;
	uint32_t lo_blk = min_ctx / kKvBlockSize;
	uint32_t hi_blk = out_ctx / kKvBlockSize;
	while (lo_blk < hi_blk) {
		const uint32_t mid_blk = lo_blk + (hi_blk - lo_blk + 1u) / 2u;
		const uint32_t mid_ctx = std::max(min_ctx, mid_blk * kKvBlockSize);
		const uint64_t m1 = compute_exact_partition_bytes(
			fp, req_first, 0u, split, mid_ctx, slots, weight_first,
			/*experts_only=*/false, /*has_head=*/false, 0u, kv_cap_first);
		const uint64_t m2 = compute_exact_partition_bytes(
			fp, req_second, split, fp.n_layers, mid_ctx, slots, weight_second,
			/*experts_only=*/false, /*has_head=*/true, 0u, kv_cap_second);
		if (pair_fits(m1, m2)) {
			best_ctx = mid_ctx;
			best_1 = m1;
			best_2 = m2;
			lo_blk = mid_blk;
		} else {
			hi_blk = mid_blk - 1u;
		}
	}
	out_ctx = best_ctx;
	out_adj_1 = best_1;
	out_adj_2 = best_2;
	return true;
}

bool prefer_layer_split_over_best(const FitRequest &req, GpuChoice first_gpu, GpuChoice second_gpu,
                                  uint32_t n_layers, uint32_t fixed_split, uint32_t s,
                                  uint32_t best_split)
{
	const bool is_metal_hip_pair =
		(first_gpu == GpuChoice::Hip && second_gpu == GpuChoice::Metal) ||
		(first_gpu == GpuChoice::Metal && second_gpu == GpuChoice::Hip);
	const bool has_hip_pair = (first_gpu == GpuChoice::Hip) != (second_gpu == GpuChoice::Hip);
	const bool has_cal_split = std::isfinite(req.calibrated_hip_split_ratio) &&
	                           req.calibrated_hip_split_ratio > 0.0f && is_metal_hip_pair;
	const bool has_default_split = !has_cal_split && req.mode_explicit && has_hip_pair;
	if (fixed_split == 0u && (has_cal_split || has_default_split)) {
		const double cal_hip =
			has_cal_split
				? std::clamp(static_cast<double>(req.calibrated_hip_split_ratio),
		                             0.15, 0.85)
				: 0.35;
		const double target_first =
			(first_gpu == GpuChoice::Hip) ? cal_hip : (1.0 - cal_hip);
		const double cur_dist = std::fabs(
			static_cast<double>(s) / static_cast<double>(n_layers) - target_first);
		const double best_dist =
			std::fabs(static_cast<double>(best_split) / static_cast<double>(n_layers) -
		                  target_first);
		if (cur_dist + 1e-9 < best_dist)
			return true;
		/* Match std::lround() half-way tie-breaking (round ties away from zero -> higher s). */
		return (std::fabs(cur_dist - best_dist) <= 1e-9) && (s > best_split);
	}
	return (s > best_split);
}

bool try_layer_split(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                     uint64_t avail_first, uint64_t avail_second, GpuChoice first_gpu,
                     GpuChoice second_gpu, uint64_t metal_budget, uint64_t hip_budget, FitPlan &out)
{
	if (fp.n_layers < 2u || avail_first == 0u || avail_second == 0u)
		return false;
	if (!req.mode_explicit) {
		if (first_gpu == GpuChoice::Hip && avail_first < kMinHipSplitBudget)
			return false;
		if (second_gpu == GpuChoice::Hip && avail_second < kMinHipSplitBudget)
			return false;
	}
	const bool either_metal = (first_gpu == GpuChoice::Metal || second_gpu == GpuChoice::Metal);
	const FitRequest req_first =
		either_metal ? req_for_partition_device(fp, req, hw, GpuChoice::Metal) : req;
	const FitRequest req_second = req_first;
	const uint32_t kv_cap_first =
		either_metal ? partition_kv_cap(fp, hw, GpuChoice::Metal) : 0u;
	const uint32_t kv_cap_second = kv_cap_first;
	const uint32_t slots = std::max<uint32_t>(1u, req.max_batch_size);
	const uint64_t sum_layers = [&]() {
		uint64_t s = 0u;
		for (uint64_t b : fp.per_layer_bytes)
			s += b;
		return s;
	}();
	const uint64_t non_layer_bytes = sat_sub(fp.total_weight_bytes, sum_layers);
	uint64_t embed_est = 0u;
	uint64_t head_est = 0u;
	resolve_layer_split_embed_head_bytes(fp, non_layer_bytes, embed_est, head_est);
	const uint64_t avg_layer = fp.n_layers > 0u ? (sum_layers / fp.n_layers) : 0u;

	const uint32_t fixed_split =
		(req.mode_explicit && req.split_layer > 0u) ? req.split_layer : 0u;
	if (fixed_split >= fp.n_layers)
		return false;

	uint32_t best_split = 0u;
	uint32_t best_ctx = 0u;
	uint64_t best_first = 0u;
	uint64_t best_second = 0u;

	uint64_t prefix_w = 0u;
	const uint32_t split_limit =
		(fp.max_split_layer < fp.n_layers) ? (fp.max_split_layer + 1u) : fp.n_layers;
	if (fixed_split > 0u && fixed_split >= split_limit)
		return false;
	for (uint32_t s = 1u; s < split_limit; ++s) {
		const uint64_t lb = (s - 1u < fp.per_layer_bytes.size())
		                            ? fp.per_layer_bytes[s - 1u]
		                            : avg_layer;
		prefix_w += lb;
		if (fixed_split > 0u && s != fixed_split)
			continue;
		const uint64_t suffix_w = sat_sub(sum_layers, prefix_w);

		const uint64_t weight_first = apply_signed_delta(
			embed_est + prefix_w, mla_kvb_resident_delta(fp, 0u, s, first_gpu));
		const uint64_t weight_second =
			apply_signed_delta(head_est + suffix_w,
		                           mla_kvb_resident_delta(fp, s, fp.n_layers, second_gpu));

		uint32_t ctx_1 = 0u, ctx_2 = 0u;
		uint64_t tot_1 = 0u, tot_2 = 0u;
		if (!fit_partition_context(fp, req_first, 0u, s, slots, avail_first, weight_first,
		                           /*experts_only=*/false, /*has_head=*/false, ctx_1, tot_1,
		                           0u, kv_cap_first))
			continue;
		if (!fit_partition_context(fp, req_second, s, fp.n_layers, slots, avail_second,
		                           weight_second, /*experts_only=*/false, /*has_head=*/true,
		                           ctx_2, tot_2, 0u, kv_cap_second))
			continue;

		const bool same_dev = (first_gpu == second_gpu && (first_gpu == GpuChoice::Metal ||
		                                                   first_gpu == GpuChoice::Hip));
		uint32_t ctx = 0u;
		uint64_t adj_1 = 0u, adj_2 = 0u;
		if (!reconcile_layer_pair_ctx(fp, req_first, req_second, kv_cap_first,
		                              kv_cap_second, s, slots, avail_first, avail_second,
		                              weight_first, weight_second, ctx_1, ctx_2, same_dev,
		                              ctx, adj_1, adj_2))
			continue;

		/* Prefer the largest context; for inkling2 prefer clean loop boundaries; break ties by calibrated bandwidth share when available, else maximize first GPU layers. */
		bool better = (ctx > best_ctx);
		if (!better && ctx == best_ctx && best_split > 0u) {
			const bool cur_clean = is_clean_inkling2_split(fp, s);
			const bool best_clean = is_clean_inkling2_split(fp, best_split);
			if (fixed_split == 0u && cur_clean != best_clean) {
				better = cur_clean;
			} else {
				better = prefer_layer_split_over_best(req, first_gpu, second_gpu,
				                                      fp.n_layers, fixed_split, s,
				                                      best_split);
			}
		}
		if (better) {
			best_ctx = ctx;
			best_split = s;
			best_first = adj_1;
			best_second = adj_2;
		}
	}

	if (best_split == 0u)
		return false;

	out = FitPlan{};
	out.fits = true;
	out.chosen_mode = FitExecMode::LayerSplit;
	out.first_gpu = first_gpu;
	out.second_gpu = second_gpu;
	out.split_layer = best_split;
	out.resolved_context_len = best_ctx;
	out.metal_bytes = (first_gpu == GpuChoice::Metal ? best_first : 0u) +
	                  (second_gpu == GpuChoice::Metal ? best_second : 0u);
	out.hip_bytes = (first_gpu == GpuChoice::Hip ? best_first : 0u) +
	                (second_gpu == GpuChoice::Hip ? best_second : 0u);
	out.metal_budget_bytes = metal_budget;
	out.hip_budget_bytes = hip_budget;
	return true;
}

} /* namespace fit_detail */
} /* namespace cinder */
