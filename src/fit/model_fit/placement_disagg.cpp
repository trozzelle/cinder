/*
 * Cinder: fit/model_fit/placement_disagg.cpp
 *
 * Disaggregated prefill/decode placement solvers (PrefillDecode and PrefillAccel).
 */

#include "fit/model_fit/internal/model_fit_internal.h"

#include "core/engine_config.h"
#include "core/model_config.h"
#include "fit/model_fit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include "core/engine_options.h"
#include "core/kv_types.h"

namespace cinder
{
namespace fit_detail
{
namespace
{

constexpr double kAutoDisaggMinComputeRatio = 1.15;

bool disagg_eligible(const ModelFootprint &fp)
{
	return fp.n_layers >= 2u && !fp.bidirectional && arch_descriptor(fp.arch).supports_disagg;
}

void resolve_disagg_roles(const FitRequest &req, GpuChoice &prefill_gpu, GpuChoice &decode_gpu,
                          bool &same_gpu_wins_both, bool &asymmetry_ok)
{
	if (req.calibration.valid && std::isfinite(req.calibration.metal_peak_gflops) &&
	    std::isfinite(req.calibration.hip_peak_gflops) &&
	    req.calibration.metal_peak_gflops > 0.0 && req.calibration.hip_peak_gflops > 0.0) {
		prefill_gpu = (req.calibration.hip_peak_gflops >= req.calibration.metal_peak_gflops)
		                      ? GpuChoice::Hip
		                      : GpuChoice::Metal;
		decode_gpu = (prefill_gpu == GpuChoice::Hip) ? GpuChoice::Metal : GpuChoice::Hip;
		const double hi = std::max(req.calibration.hip_peak_gflops,
		                           req.calibration.metal_peak_gflops);
		const double lo = std::min(req.calibration.hip_peak_gflops,
		                           req.calibration.metal_peak_gflops);
		asymmetry_ok = (lo > 0.0) && ((hi / lo) >= kAutoDisaggMinComputeRatio);

		if (std::isfinite(req.calibration.metal_mem_bw_gbps) &&
		    std::isfinite(req.calibration.hip_vram_bw_gbps) &&
		    req.calibration.metal_mem_bw_gbps > 0.0 &&
		    req.calibration.hip_vram_bw_gbps > 0.0 &&
		    req.calibration.hip_vram_bw_gbps != req.calibration.metal_mem_bw_gbps) {
			const GpuChoice bw_winner = (req.calibration.hip_vram_bw_gbps >
			                             req.calibration.metal_mem_bw_gbps)
			                                    ? GpuChoice::Hip
			                                    : GpuChoice::Metal;
			same_gpu_wins_both = (bw_winner == prefill_gpu);
		} else {
			same_gpu_wins_both = false;
		}
		return;
	}
	prefill_gpu = GpuChoice::Hip;
	decode_gpu = GpuChoice::Metal;
	same_gpu_wins_both = false;
	asymmetry_ok = true;
}

bool try_prefill_decode(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                        uint64_t avail_first, uint64_t avail_second, GpuChoice first_gpu,
                        GpuChoice second_gpu, uint64_t metal_budget, uint64_t hip_budget,
                        FitPlan &out)
{
	if (!disagg_eligible(fp) || first_gpu == second_gpu || avail_first == 0u ||
	    avail_second == 0u)
		return false;
	const auto mode_for = [](GpuChoice g) {
		return (g == GpuChoice::Hip) ? FitExecMode::SingleHip
		                             : (g == GpuChoice::Metal ? FitExecMode::SingleMetal
		                                                      : FitExecMode::SingleCpu);
	};
	FitRequest req_first = req;
	req_first.max_batch_size = 1u;
	FitPlan p1, p2;
	if (!try_single_device(fp, hw, req_first, mode_for(first_gpu), avail_first, metal_budget,
	                       hip_budget, p1) ||
	    !try_single_device(fp, hw, req, mode_for(second_gpu), avail_second, metal_budget,
	                       hip_budget, p2))
		return false;

	const uint32_t shared_ctx = std::min(p1.resolved_context_len, p2.resolved_context_len);
	if (shared_ctx < p1.resolved_context_len) {
		req_first.requested_context_len = shared_ctx;
		if (!try_single_device(fp, hw, req_first, mode_for(first_gpu), avail_first,
		                       metal_budget, hip_budget, p1))
			return false;
	}
	if (shared_ctx < p2.resolved_context_len) {
		FitRequest req_second = req;
		req_second.requested_context_len = shared_ctx;
		if (!try_single_device(fp, hw, req_second, mode_for(second_gpu), avail_second,
		                       metal_budget, hip_budget, p2))
			return false;
	}

	out = FitPlan{};
	out.fits = true;
	out.chosen_mode = FitExecMode::PrefillDecode;
	out.first_gpu = first_gpu;
	out.second_gpu = second_gpu;
	out.resolved_context_len = shared_ctx;
	out.metal_bytes = p1.metal_bytes + p2.metal_bytes;
	out.hip_bytes = p1.hip_bytes + p2.hip_bytes;
	out.metal_budget_bytes = metal_budget;
	out.hip_budget_bytes = hip_budget;
	return true;
}

} /* namespace */

bool try_prefill_accel(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                       uint64_t avail_first, uint64_t avail_second, GpuChoice first_gpu,
                       GpuChoice second_gpu, uint64_t metal_budget, uint64_t hip_budget,
                       FitPlan &out, bool *out_decode_failed, bool auto_reduced_kv_pool)
{
	if (out_decode_failed)
		*out_decode_failed = false;
	if (fp.n_layers < 2u || !arch_descriptor(fp.arch).supports_prefill_accel ||
	    fp.bidirectional || avail_first == 0u || avail_second == 0u)
		return false;
	const uint32_t fixed_split =
		(req.mode_explicit && req.split_layer > 0u) ? req.split_layer : 0u;
	if (fixed_split >= fp.n_layers)
		return false;

	const auto mode_for = [](GpuChoice g) {
		return (g == GpuChoice::Hip) ? FitExecMode::SingleHip
		                             : (g == GpuChoice::Metal ? FitExecMode::SingleMetal
		                                                      : FitExecMode::SingleCpu);
	};

	/* Decode GPU (second_gpu) must hold the full model [0, n_layers) with full max_batch_size. */
	FitPlan p_dec;
	if (!try_single_device(fp, hw, req, mode_for(second_gpu), avail_second, metal_budget,
	                       hip_budget, p_dec)) {
		if (out_decode_failed)
			*out_decode_failed = true;
		return false;
	}

	FitRequest req_first = req_for_partition_device(fp, req, hw, first_gpu);
	/* When automatic KV pool sizing reduces the multi-slot decoder pool, the 1-slot prefill
	 * producer still sizes its own 1-slot automatic pool independently (scheduler.cpp). */
	if (auto_reduced_kv_pool)
		req_first.kv_pool_tokens = 0u;
	const FitRequest req_second = req_for_partition_device(fp, req, hw, second_gpu);
	const uint32_t kv_cap_first = partition_kv_cap(fp, hw, first_gpu);
	const uint32_t kv_cap_second = partition_kv_cap(fp, hw, second_gpu);
	const bool same_dev = (first_gpu == second_gpu &&
	                       (first_gpu == GpuChoice::Metal || first_gpu == GpuChoice::Hip));
	const uint64_t dec_used = (second_gpu == GpuChoice::Metal) ? p_dec.metal_bytes
	                          : (second_gpu == GpuChoice::Hip) ? p_dec.hip_bytes
	                                                           : 0u;
	const uint64_t avail_first_eff = same_dev ? sat_sub(avail_first, dec_used) : avail_first;
	if (!same_dev && avail_first_eff == 0u)
		return false;

	const uint64_t sum_layers = [&]() {
		uint64_t s = 0u;
		for (uint64_t b : fp.per_layer_bytes)
			s += b;
		return s;
	}();
	const uint64_t non_layer_bytes = sat_sub(fp.total_weight_bytes, sum_layers);
	uint64_t embed_est = 0u;
	uint64_t unused_head_est = 0u;
	resolve_layer_split_embed_head_bytes(fp, non_layer_bytes, embed_est, unused_head_est);
	const uint64_t avg_layer = fp.n_layers > 0u ? (sum_layers / fp.n_layers) : 0u;

	uint32_t best_split = 0u;
	uint32_t best_ctx = 0u;
	uint64_t best_first = 0u;

	const bool exact_ctx = (req.requested_context_len > 0u);
	const uint32_t dec_slots = std::max<uint32_t>(1u, req.max_batch_size);
	const uint32_t min_ctx = std::min(kMinAutoContext, effective_auto_cap(fp));
	const uint64_t dec_full_w = apply_signed_delta(
		fp.total_weight_bytes, mla_kvb_resident_delta(fp, 0u, fp.n_layers, second_gpu));
	uint64_t prefix_w = 0u;
	for (uint32_t s = 1u; s < fp.n_layers; ++s) {
		const uint64_t lb = (s - 1u < fp.per_layer_bytes.size())
		                            ? fp.per_layer_bytes[s - 1u]
		                            : avg_layer;
		prefix_w += lb;
		if (fixed_split > 0u && s != fixed_split)
			continue;

		/* Prefill GPU always uses max_slots = 1 (+1 snapshot headroom slot matching try_single_device). */
		const uint64_t weight_first = apply_signed_delta(
			embed_est + prefix_w, mla_kvb_resident_delta(fp, 0u, s, first_gpu));

		uint32_t ctx = 0u;
		uint64_t adj_1 = 0u;
		if (same_dev && !exact_ctx) {
			/* Shared-device auto-context: search the combined decode + prefill
			 * footprint down to min_ctx rather than pinning decode at its solo max. */
			const uint64_t pre_min = compute_exact_partition_bytes(
				fp, req_first, 0u, s, min_ctx, /*slots=*/1u, weight_first,
				/*experts_only=*/false, /*has_head=*/false, 0u, kv_cap_first);
			const uint64_t dec_min = compute_exact_partition_bytes(
				fp, req_second, 0u, fp.n_layers, min_ctx, dec_slots, dec_full_w,
				/*experts_only=*/false, /*has_head=*/true, 0u, kv_cap_second);
			if (pre_min > avail_second || dec_min > avail_second - pre_min)
				continue;
			ctx = min_ctx;
			adj_1 = pre_min;
			uint32_t lo_blk = min_ctx / kKvBlockSize;
			uint32_t hi_blk = p_dec.resolved_context_len / kKvBlockSize;
			while (lo_blk < hi_blk) {
				const uint32_t mid_blk = lo_blk + (hi_blk - lo_blk + 1u) / 2u;
				const uint32_t mid_ctx = std::max(min_ctx, mid_blk * kKvBlockSize);
				const uint64_t pm = compute_exact_partition_bytes(
					fp, req_first, 0u, s, mid_ctx, /*slots=*/1u, weight_first,
					/*experts_only=*/false, /*has_head=*/false, 0u,
					kv_cap_first);
				const uint64_t dm = compute_exact_partition_bytes(
					fp, req_second, 0u, fp.n_layers, mid_ctx, dec_slots,
					dec_full_w, /*experts_only=*/false, /*has_head=*/true, 0u,
					kv_cap_second);
				if (pm <= avail_second && dm <= avail_second - pm) {
					ctx = mid_ctx;
					adj_1 = pm;
					lo_blk = mid_blk;
				} else {
					hi_blk = mid_blk - 1u;
				}
			}
		} else {
			if (avail_first_eff == 0u)
				continue;
			uint32_t ctx_1 = 0u;
			uint64_t tot_1 = 0u;
			if (!fit_partition_context(fp, req_first, 0u, s, /*slots=*/1u,
			                           avail_first_eff, weight_first,
			                           /*experts_only=*/false, /*has_head=*/false,
			                           ctx_1, tot_1, 0u, kv_cap_first))
				continue;

			ctx = std::min(ctx_1, p_dec.resolved_context_len);
			if (exact_ctx || !fp.has_state_cfg) {
				adj_1 = compute_exact_partition_bytes(
					fp, req_first, 0u, s, ctx, /*slots=*/1u, weight_first,
					/*experts_only=*/false, /*has_head=*/false, 0u,
					kv_cap_first);
				if (adj_1 > avail_first_eff)
					continue;
			} else {
				while (true) {
					adj_1 = compute_exact_partition_bytes(
						fp, req_first, 0u, s, ctx, /*slots=*/1u,
						weight_first, /*experts_only=*/false,
						/*has_head=*/false, 0u, kv_cap_first);
					if (adj_1 <= avail_first_eff)
						break;
					if (ctx <= min_ctx)
						break;
					const uint32_t next_ctx =
						std::max(min_ctx, align_down_block(ctx - 1u));
					if (next_ctx == ctx)
						break;
					ctx = next_ctx;
				}
				if (adj_1 > avail_first_eff)
					continue;
			}
		}
		if (ctx > best_ctx || (ctx == best_ctx && s > best_split)) {
			best_ctx = ctx;
			best_split = s;
			best_first = adj_1;
		}
	}

	if (best_split == 0u)
		return false;

	if (best_ctx < p_dec.resolved_context_len) {
		FitRequest shared = req;
		shared.requested_context_len = best_ctx;
		if (!try_single_device(fp, hw, shared, mode_for(second_gpu), avail_second,
		                       metal_budget, hip_budget, p_dec))
			return false;
	}

	out = FitPlan{};
	out.fits = true;
	out.chosen_mode = FitExecMode::PrefillAccel;
	out.first_gpu = first_gpu;
	out.second_gpu = second_gpu;
	out.split_layer = best_split;
	out.resolved_context_len = best_ctx;
	out.metal_bytes = (first_gpu == GpuChoice::Metal ? best_first : 0u) + p_dec.metal_bytes;
	out.hip_bytes = (first_gpu == GpuChoice::Hip ? best_first : 0u) + p_dec.hip_bytes;
	out.metal_budget_bytes = metal_budget;
	out.hip_budget_bytes = hip_budget;
	return true;
}

bool try_auto_disagg(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                     uint64_t avail_metal, uint64_t avail_hip, uint64_t avail_hip_single,
                     uint64_t metal_budget, uint64_t hip_budget, FitPlan &out)
{
	if (!hw.hip_available || !disagg_eligible(fp) || req.policy == AutoPolicy::MetalOnly)
		return false;

	GpuChoice prefill_gpu = GpuChoice::Hip;
	GpuChoice decode_gpu = GpuChoice::Metal;
	bool same_gpu_wins_both = false;
	bool asymmetry_ok = true;
	resolve_disagg_roles(req, prefill_gpu, decode_gpu, same_gpu_wins_both, asymmetry_ok);
	if (!asymmetry_ok)
		return false;

	auto dev_avail = [&](GpuChoice g) -> uint64_t {
		return (g == GpuChoice::Metal) ? avail_metal : avail_hip;
	};
	auto dev_solo_avail = [&](GpuChoice g) -> uint64_t {
		return (g == GpuChoice::Metal) ? avail_metal : avail_hip_single;
	};
	auto dev_mode = [](GpuChoice g) -> FitExecMode {
		return (g == GpuChoice::Metal) ? FitExecMode::SingleMetal : FitExecMode::SingleHip;
	};
	const uint64_t avail_pre = dev_avail(prefill_gpu);
	const uint64_t avail_dec = dev_avail(decode_gpu);

	if (same_gpu_wins_both) {
		FitPlan single_check;
		const bool fits_prefill_solo = try_single_device(
			fp, hw, req, dev_mode(prefill_gpu), dev_solo_avail(prefill_gpu),
			metal_budget, hip_budget, single_check);
		if (fits_prefill_solo &&
		    (req.policy != AutoPolicy::PrefillFirst || req.max_batch_size <= 1u)) {
			return false;
		}
	}

	/*
	 * Always test PrefillDecode before PrefillAccel even when multi-slot fits_prefill_solo
	 * failed: PrefillDecode sizes prefill_gpu for 1 slot while decode_gpu holds max_batch_size.
	 */
	if (try_prefill_decode(fp, hw, req, avail_pre, avail_dec, prefill_gpu, decode_gpu,
	                       metal_budget, hip_budget, out)) {
		if (req.calibration.valid && req.calibration.pd_min_prompt_tokens > 0u)
			out.resolved_pd_min_prompt_tokens = req.calibration.pd_min_prompt_tokens;
		return true;
	}
	FitPlan accel_plan;
	if (try_prefill_accel(fp, hw, req, avail_pre, avail_dec, prefill_gpu, decode_gpu,
	                      metal_budget, hip_budget, accel_plan)) {
		/*
		 * Avoid paying TB5 boundary-hidden + KV transfer overhead for a trivial layer sliver
		 * when pinned reservations already occupy most of prefill_gpu.
		 */
		const uint64_t pre_locked = (prefill_gpu == GpuChoice::Hip)
		                                    ? req.hip_locked_bytes
		                                    : req.metal_locked_bytes;
		if (pre_locked > 0u && accel_plan.split_layer * 4u < fp.n_layers)
			return false;
		out = std::move(accel_plan);
		if (req.calibration.valid && req.calibration.pd_min_prompt_tokens > 0u)
			out.resolved_pd_min_prompt_tokens = req.calibration.pd_min_prompt_tokens;
		return true;
	}
	return false;
}

} /* namespace fit_detail */
} /* namespace cinder */
