/*
 * Cinder: fit/model_fit/placement_moe_cache.cpp
 *
 * MoE expert-cache-aware placement solvers across single-GPU, ExpertSplit,
 * and LayerSplit topologies.
 */

#include "fit/model_fit/internal/model_fit_internal.h"

#include "core/engine_config.h"
#include "core/model_config.h"
#include "fit/model_fit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include "core/engine_options.h"

namespace cinder
{
namespace fit_detail
{
namespace
{

uint64_t moe_cache_cap_bytes(const FitRequest &req)
{
	if (std::isfinite(req.moe_cache_gb) && req.moe_cache_gb > 0.0f) {
		const double raw = static_cast<double>(req.moe_cache_gb) * 1e9;
		if (raw >= 0x1p64)
			return UINT64_MAX;
		return std::max<uint64_t>(1u, static_cast<uint64_t>(raw));
	}
	return UINT64_MAX;
}

uint64_t per_slot_expert_bytes(uint64_t total_routed_in_range, uint32_t n_experts)
{
	if (n_experts == 0u || total_routed_in_range == 0u)
		return 0u;
	return (total_routed_in_range + static_cast<uint64_t>(n_experts) - 1ull) /
	       static_cast<uint64_t>(n_experts);
}

uint32_t resolve_moe_cache_floor(const ModelFootprint &fp, const FitRequest &req, uint32_t n_local)
{
	if (n_local == 0u)
		return 0u;
	if (req.moe_cache_slots > 0u)
		return std::min(req.moe_cache_slots, n_local);
	const uint32_t floor_base = std::max<uint32_t>(fp.n_experts_used, 8u);
	return std::min(n_local, floor_base);
}

/*
 * Solve feasible expert cache slots S in [min_slots, n_local] for one GPU holding
 * `non_exp_fixed` fixed bytes, `kv_per_ctx_tok` bytes/context-token, and `per_slot`
 * bytes per cached expert slot across its owned layers.
 */
bool solve_partition_cache_slots(const ModelFootprint &fp, const FitRequest &req,
                                 uint32_t layer_start, uint32_t layer_end, uint64_t budget,
                                 uint64_t non_exp_weight_bytes, uint32_t slots, bool experts_only,
                                 bool has_head, uint64_t extra_kv_per_ctx, uint32_t n_local,
                                 uint64_t per_slot, uint32_t &out_slots,
                                 uint32_t max_kv_pool_cap = 0u)
{
	if (budget == 0u || n_local == 0u)
		return false;
	const uint32_t cap_ctx = effective_auto_cap(fp);
	const uint32_t min_ctx = (req.requested_context_len > 0u)
	                                 ? ((fp.max_model_context > 0u &&
	                                     req.requested_context_len > fp.max_model_context)
	                                            ? fp.max_model_context
	                                            : req.requested_context_len)
	                                 : std::min(kMinAutoContext, cap_ctx);
	const uint64_t min_non_exp = compute_exact_partition_bytes(
		fp, req, layer_start, layer_end, min_ctx, slots, non_exp_weight_bytes, experts_only,
		has_head, extra_kv_per_ctx, max_kv_pool_cap);
	if (per_slot == 0u) {
		out_slots = n_local;
		return min_non_exp <= budget;
	}
	const uint32_t min_slots = resolve_moe_cache_floor(fp, req, n_local);
	const uint64_t cap_bytes = moe_cache_cap_bytes(req);

	if (min_non_exp > budget)
		return false;
	const uint64_t max_avail = budget - min_non_exp;

	if (req.moe_cache_slots > 0u) {
		const uint32_t s = min_slots;
		const uint64_t need = static_cast<uint64_t>(s) * per_slot;
		if (need > max_avail)
			return false;
		out_slots = s;
		return true;
	}

	/* Reserve comfortable auto-context headroom (up to 8192 tokens) when it still fits >= min_slots. */
	uint64_t avail_for_cache = max_avail;
	if (req.requested_context_len == 0u) {
		const uint32_t pref_ctx = std::min<uint32_t>(cap_ctx, 8192u);
		if (pref_ctx > min_ctx) {
			const uint64_t pref_non_exp = compute_exact_partition_bytes(
				fp, req, layer_start, layer_end, pref_ctx, slots,
				non_exp_weight_bytes, experts_only, has_head, extra_kv_per_ctx,
				max_kv_pool_cap);
			if (pref_non_exp <= budget) {
				const uint64_t pref_avail =
					std::min(budget - pref_non_exp, cap_bytes);
				if (pref_avail / per_slot >= min_slots)
					avail_for_cache = pref_avail;
			}
		}
	}
	avail_for_cache = std::min(avail_for_cache, cap_bytes);
	const uint64_t s64 = std::min<uint64_t>(n_local, avail_for_cache / per_slot);
	if (s64 < min_slots)
		return false;
	out_slots = static_cast<uint32_t>(s64);
	return true;
}

} /* namespace */

bool moe_cache_eligible(const ModelFootprint &fp)
{
	if (!fp.is_moe || !fp.moe_cache_supported || fp.n_experts <= 1u ||
	    fp.routed_expert_bytes == 0u || fp.bidirectional ||
	    !arch_descriptor(fp.arch).supports_moe_cache)
		return false;
	if (!fp.per_layer_routed_expert_bytes.empty() && fp.moe_layer_count == 0u)
		return false;
	return true;
}

bool moe_cache_explicit_request(const FitRequest &req)
{
	return (std::isfinite(req.moe_cache_gb) && req.moe_cache_gb > 0.0f) ||
	       req.moe_cache_slots > 0u;
}

uint64_t layer_routed_expert_bytes_range(const ModelFootprint &fp, uint32_t l0, uint32_t l1)
{
	if (fp.routed_expert_bytes == 0u || l1 <= l0 || fp.n_layers == 0u)
		return 0u;
	if (l0 == 0u && l1 >= fp.n_layers)
		return fp.routed_expert_bytes;
	if (fp.per_layer_routed_expert_bytes.size() == fp.n_layers) {
		uint64_t sum = 0u;
		const uint32_t end = std::min(l1, fp.n_layers);
		for (uint32_t l = l0; l < end; ++l)
			sum += fp.per_layer_routed_expert_bytes[l];
		return sum;
	}
	const uint32_t span = std::min(l1, fp.n_layers) - l0;
	return (fp.routed_expert_bytes * static_cast<uint64_t>(span) + fp.n_layers - 1ull) /
	       fp.n_layers;
}

bool try_single_device_cached(const ModelFootprint &fp, const HardwareProfile &hw,
                              const FitRequest &req, FitExecMode mode, uint64_t budget,
                              uint64_t metal_budget, uint64_t hip_budget, FitPlan &out,
                              uint64_t extra_fixed_bytes, uint64_t extra_kv_bytes_per_token)
{
	if (!moe_cache_eligible(fp) || budget == 0u)
		return false;
	const GpuChoice mode_gpu =
		(mode == FitExecMode::SingleHip)
			? GpuChoice::Hip
			: ((mode == FitExecMode::SingleMetal) ? GpuChoice::Metal : GpuChoice::Cpu);
	const FitRequest req_eff = req_for_partition_device(fp, req, hw, mode_gpu);
	const uint32_t kv_cap = partition_kv_cap(fp, hw, mode_gpu);
	const uint64_t trunk_w = apply_signed_delta(
		fp.shared_trunk_bytes, mla_kvb_resident_delta(fp, 0u, fp.n_layers, mode_gpu));
	const uint32_t slots = std::max<uint32_t>(1u, req_eff.max_batch_size);
	const uint64_t per_slot = per_slot_expert_bytes(fp.routed_expert_bytes, fp.n_experts);

	uint32_t s = 0u;
	if (!solve_partition_cache_slots(
		    fp, req_eff, 0u, fp.n_layers, budget, trunk_w + extra_fixed_bytes, slots,
		    /*experts_only=*/false, /*has_head=*/true, extra_kv_bytes_per_token,
		    fp.n_experts, per_slot, s, kv_cap))
		return false;

	const bool cached = (s < fp.n_experts);
	const uint64_t exp_bytes =
		cached ? (static_cast<uint64_t>(s) * per_slot) : fp.routed_expert_bytes;
	uint32_t ctx = 0u;
	uint64_t total = 0u;
	if (!fit_partition_context(fp, req_eff, 0u, fp.n_layers, slots, budget,
	                           trunk_w + extra_fixed_bytes + exp_bytes,
	                           /*experts_only=*/false, /*has_head=*/true, ctx, total,
	                           extra_kv_bytes_per_token, kv_cap))
		return false;

	out = FitPlan{};
	out.fits = true;
	out.chosen_mode = mode;
	out.resolved_context_len = ctx;
	out.metal_budget_bytes = metal_budget;
	out.hip_budget_bytes = hip_budget;
	out.moe_cache_enabled = cached;
	out.moe_cache_slots = cached ? s : 0u;
	out.moe_cache_vram_bytes = cached ? exp_bytes : 0u;
	out.moe_cold_tier = req.moe_cold_tier;
	if (mode == FitExecMode::SingleHip) {
		out.first_gpu = GpuChoice::Hip;
		out.second_gpu = GpuChoice::Metal;
		out.hip_bytes = total;
		out.metal_bytes = 0u;
	} else if (mode == FitExecMode::SingleMetal) {
		out.first_gpu = GpuChoice::Metal;
		out.second_gpu = GpuChoice::Hip;
		out.metal_bytes = total;
		out.hip_bytes = 0u;
	} else {
		out.first_gpu = GpuChoice::Cpu;
		out.second_gpu = GpuChoice::Cpu;
		out.metal_bytes = 0u;
		out.hip_bytes = 0u;
	}
	return true;
}

bool try_expert_split_cached(const ModelFootprint &fp, const HardwareProfile &hw,
                             const FitRequest &req, uint64_t avail_first, uint64_t avail_second,
                             GpuChoice first_gpu, GpuChoice second_gpu, uint64_t metal_budget,
                             uint64_t hip_budget, FitPlan &out)
{
	if (!moe_cache_eligible(fp) || avail_first == 0u || avail_second == 0u)
		return false;
	if (!req.mode_explicit && second_gpu == GpuChoice::Hip && avail_second < kMinHipSplitBudget)
		return false;

	const FitRequest req_first = req_for_partition_device(fp, req, hw, first_gpu);
	const uint32_t kv_cap_first = partition_kv_cap(fp, hw, first_gpu);
	const uint64_t first_trunk_w = apply_signed_delta(
		fp.shared_trunk_bytes, mla_kvb_resident_delta(fp, 0u, fp.n_layers, first_gpu));
	const uint32_t slots = std::max<uint32_t>(1u, req_first.max_batch_size);
	const uint32_t min_ctx = (req_first.requested_context_len > 0u)
	                                 ? ((fp.max_model_context > 0u &&
	                                     req_first.requested_context_len > fp.max_model_context)
	                                            ? fp.max_model_context
	                                            : req_first.requested_context_len)
	                                 : std::min(kMinAutoContext, effective_auto_cap(fp));
	const uint64_t second_overhead = resolve_partition_scratch_bytes(
		fp, req_first, /*experts_only=*/true, /*has_head=*/false, slots, min_ctx);
	const uint64_t second_fixed = fp.replicated_latent_bytes + second_overhead;
	if (avail_second <= second_fixed)
		return false;

	const uint64_t first_min_non_exp = compute_exact_partition_bytes(
		fp, req_first, 0u, fp.n_layers, min_ctx, slots, first_trunk_w,
		/*experts_only=*/false, /*has_head=*/true, 0u, kv_cap_first);
	if (first_min_non_exp >= avail_first)
		return false;

	const uint64_t first_room = avail_first - first_min_non_exp;
	const uint64_t second_room = avail_second - second_fixed;

	const bool first_can_cache = (first_gpu != GpuChoice::Cpu);
	const bool second_can_cache = (second_gpu != GpuChoice::Cpu);
	const bool same_dev = (first_gpu == second_gpu &&
	                       (first_gpu == GpuChoice::Metal || first_gpu == GpuChoice::Hip));
	const uint64_t per_slot = per_slot_expert_bytes(fp.routed_expert_bytes, fp.n_experts);
	auto try_candidate = [&](uint32_t sec_exps) -> bool {
		if (sec_exps == 0u || sec_exps >= fp.n_experts)
			return false;
		const uint32_t first_exps = fp.n_experts - sec_exps;

		uint32_t s_first = first_exps;
		if (first_can_cache) {
			if (!solve_partition_cache_slots(fp, req_first, 0u, fp.n_layers,
			                                 avail_first, first_trunk_w, slots,
			                                 /*experts_only=*/false, /*has_head=*/true,
			                                 0u, first_exps, per_slot, s_first,
			                                 kv_cap_first))
				return false;
		} else if (static_cast<uint64_t>(first_exps) * per_slot > first_room) {
			return false;
		}

		uint32_t s_second = sec_exps;
		if (second_can_cache) {
			if (!solve_partition_cache_slots(
				    fp, req_first, 0u, fp.n_layers, avail_second,
				    fp.replicated_latent_bytes, slots, /*experts_only=*/true,
				    /*has_head=*/false, 0u, sec_exps, per_slot, s_second))
				return false;
		} else if (static_cast<uint64_t>(sec_exps) * per_slot > second_room) {
			return false;
		}

		/*
		 * Runtime applies a single scalar cache slot cap (`opts.moe_cache_slots` or
		 * `plan.moe_cache_slots`) independently to each non-CPU side via
		 * `resolve_moe_cache_slots_for_slice(..., n_local)`: a non-CPU side is cached iff
		 * `plan_slots < n_local`, and otherwise (or on CPU) holds all `n_local` experts
		 * resident. Price each device using its actual runtime resident count rather than
		 * clamping both sides to `min(s_first, s_second)`.
		 */
		const bool first_needs_cache = first_can_cache && (s_first < first_exps);
		const bool second_needs_cache = second_can_cache && (s_second < sec_exps);
		uint32_t plan_slots = 0u;
		if (req_first.moe_cache_slots > 0u) {
			plan_slots = req_first.moe_cache_slots;
		} else if (first_needs_cache && second_needs_cache) {
			plan_slots = std::min(s_first, s_second);
		} else if (first_needs_cache) {
			plan_slots = s_first;
		} else if (second_needs_cache) {
			plan_slots = s_second;
		}

		/* On a shared device (Metal+Metal / HIP+HIP) with automatic cache slots, clamp
		 * the scalar cap against combined non-expert + expert residency so the two
		 * independent per-side slot solves do not overshoot the shared budget. */
		if (same_dev && req_first.moe_cache_slots == 0u && per_slot > 0u) {
			const uint64_t combined_fixed = first_min_non_exp + second_fixed;
			if (combined_fixed >= avail_first)
				return false;
			const uint64_t combined_max_res = (avail_first - combined_fixed) / per_slot;
			const uint32_t small_exps = std::min(first_exps, sec_exps);
			const uint32_t large_exps = std::max(first_exps, sec_exps);
			if (combined_max_res < static_cast<uint64_t>(small_exps) + large_exps) {
				const uint64_t s_comb64 = (combined_max_res >= 2ull * small_exps)
				                                  ? (combined_max_res - small_exps)
				                                  : (combined_max_res / 2ull);
				const uint32_t s_comb = static_cast<uint32_t>(
					std::min<uint64_t>(s_comb64, large_exps));
				if (s_comb == 0u)
					return false;
				plan_slots =
					(plan_slots == 0u) ? s_comb : std::min(plan_slots, s_comb);
			}
		}

		const bool first_cached =
			first_can_cache && (plan_slots > 0u && plan_slots < first_exps);
		const bool second_cached =
			second_can_cache && (plan_slots > 0u && plan_slots < sec_exps);
		const bool any_cached = first_cached || second_cached;
		const uint32_t first_res = first_cached ? plan_slots : first_exps;
		const uint32_t second_res = second_cached ? plan_slots : sec_exps;
		const uint32_t min_first =
			first_can_cache ? resolve_moe_cache_floor(fp, req_first, first_exps)
					: first_exps;
		const uint32_t min_second =
			second_can_cache ? resolve_moe_cache_floor(fp, req_first, sec_exps)
					 : sec_exps;
		if (first_res == 0u || second_res == 0u || first_res < min_first ||
		    second_res < min_second || first_res > s_first || second_res > s_second)
			return false;

		const uint64_t first_exp_bytes = static_cast<uint64_t>(first_res) * per_slot;
		const uint64_t second_exp_bytes = static_cast<uint64_t>(second_res) * per_slot;
		if (second_exp_bytes > second_room)
			return false;

		const uint64_t second_min_bytes = second_fixed + second_exp_bytes;
		const uint64_t eff_avail_first =
			same_dev ? sat_sub(avail_first, second_min_bytes) : avail_first;
		if (eff_avail_first == 0u)
			return false;

		uint32_t ctx = 0u;
		uint64_t first_total = 0u;
		if (!fit_partition_context(fp, req_first, 0u, fp.n_layers, slots, eff_avail_first,
		                           first_trunk_w + first_exp_bytes,
		                           /*experts_only=*/false, /*has_head=*/true, ctx,
		                           first_total, 0u, kv_cap_first))
			return false;
		const uint64_t final_second_overhead = resolve_partition_scratch_bytes(
			fp, req_first, /*experts_only=*/true, /*has_head=*/false, slots, ctx);
		const uint64_t final_second_bytes =
			fp.replicated_latent_bytes + second_exp_bytes + final_second_overhead;
		if (final_second_bytes > avail_second)
			return false;
		if (same_dev && first_total + final_second_bytes > avail_first)
			return false;

		out = FitPlan{};
		out.fits = true;
		out.chosen_mode = FitExecMode::ExpertSplit;
		out.first_gpu = first_gpu;
		out.second_gpu = second_gpu;
		out.expert_ratio = static_cast<float>(sec_exps) / static_cast<float>(fp.n_experts);
		out.resolved_context_len = ctx;
		out.metal_bytes = (first_gpu == GpuChoice::Metal ? first_total : 0u) +
		                  (second_gpu == GpuChoice::Metal ? final_second_bytes : 0u);
		out.hip_bytes = (first_gpu == GpuChoice::Hip ? first_total : 0u) +
		                (second_gpu == GpuChoice::Hip ? final_second_bytes : 0u);
		out.metal_budget_bytes = metal_budget;
		out.hip_budget_bytes = hip_budget;
		out.moe_cache_enabled = any_cached;
		out.moe_cache_slots = any_cached ? plan_slots : 0u;
		out.moe_cache_vram_bytes = any_cached ? (first_exp_bytes + second_exp_bytes) : 0u;
		out.moe_cold_tier = req.moe_cold_tier;
		return true;
	};

	const double prop_frac =
		static_cast<double>(second_room) / static_cast<double>(first_room + second_room);
	const uint32_t prop_sec_exps = static_cast<uint32_t>(
		std::clamp<long>(std::lround(prop_frac * static_cast<double>(fp.n_experts)), 1l,
	                         static_cast<long>(fp.n_experts - 1u)));

	if (req.mode_explicit && std::isfinite(req.expert_ratio) && req.expert_ratio > 0.0f) {
		const double raw_ratio =
			std::clamp(static_cast<double>(req.expert_ratio), 0.0, 1.0);
		const long rounded = std::lround(raw_ratio * static_cast<double>(fp.n_experts));
		const uint32_t explicit_sec_exps = static_cast<uint32_t>(
			std::clamp<long>(rounded, 1l, static_cast<long>(fp.n_experts - 1u)));
		return try_candidate(explicit_sec_exps);
	}
	auto search_around = [&](uint32_t anchor, uint32_t skip_a, uint32_t skip_b) -> bool {
		for (uint32_t d = 1u; d < fp.n_experts; ++d) {
			if (anchor + d < fp.n_experts) {
				const uint32_t c = anchor + d;
				if (c != skip_a && c != skip_b && try_candidate(c))
					return true;
			}
			if (anchor > d) {
				const uint32_t c = anchor - d;
				if (c != skip_a && c != skip_b && try_candidate(c))
					return true;
			}
		}
		return false;
	};
	if (req.mode_explicit) {
		const bool is_metal_hip_pair =
			(first_gpu == GpuChoice::Hip && second_gpu == GpuChoice::Metal) ||
			(first_gpu == GpuChoice::Metal && second_gpu == GpuChoice::Hip);
		const bool has_cal_worker = std::isfinite(req.calibrated_hip_split_ratio) &&
		                            req.calibrated_hip_split_ratio > 0.0f &&
		                            is_metal_hip_pair;
		double worker_target = 0.35;
		if (has_cal_worker) {
			const double cal_hip = std::clamp(
				static_cast<double>(req.calibrated_hip_split_ratio), 0.15, 0.85);
			worker_target = (second_gpu == GpuChoice::Hip) ? cal_hip : (1.0 - cal_hip);
		}
		const uint32_t pref_sec_exps = static_cast<uint32_t>(std::clamp<long>(
			std::lround(worker_target * static_cast<double>(fp.n_experts)), 1l,
			static_cast<long>(fp.n_experts - 1u)));
		if (try_candidate(pref_sec_exps))
			return true;
		if (prop_sec_exps != pref_sec_exps && try_candidate(prop_sec_exps))
			return true;
		return search_around(pref_sec_exps, pref_sec_exps, prop_sec_exps);
	}
	if (try_candidate(prop_sec_exps))
		return true;
	return search_around(prop_sec_exps, prop_sec_exps, 0u);
}

bool try_layer_split_cached(const ModelFootprint &fp, const HardwareProfile &hw,
                            const FitRequest &req, uint64_t avail_first, uint64_t avail_second,
                            GpuChoice first_gpu, GpuChoice second_gpu, uint64_t metal_budget,
                            uint64_t hip_budget, FitPlan &out)
{
	if (!moe_cache_eligible(fp) || fp.n_layers < 2u || avail_first == 0u || avail_second == 0u)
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
	const uint32_t split_limit =
		(fp.max_split_layer < fp.n_layers) ? (fp.max_split_layer + 1u) : fp.n_layers;
	if (fixed_split >= split_limit)
		return false;

	const uint32_t min_slots = resolve_moe_cache_floor(fp, req, fp.n_experts);
	uint32_t best_split = 0u;
	uint32_t best_s = 0u;
	uint32_t best_ctx = 0u;
	uint64_t best_first = 0u;
	uint64_t best_second = 0u;
	uint64_t best_cache_vram = 0u;

	uint64_t prefix_w = 0u;
	for (uint32_t split = 1u; split < split_limit; ++split) {
		const uint64_t lb = (split - 1u < fp.per_layer_bytes.size())
		                            ? fp.per_layer_bytes[split - 1u]
		                            : avg_layer;
		prefix_w += lb;
		if (fixed_split > 0u && split != fixed_split)
			continue;
		const uint64_t suffix_w = sat_sub(sum_layers, prefix_w);

		const uint64_t routed_1 = layer_routed_expert_bytes_range(fp, 0u, split);
		const uint64_t routed_2 = layer_routed_expert_bytes_range(fp, split, fp.n_layers);
		const uint64_t non_exp_layer_1 =
			apply_signed_delta(sat_sub(prefix_w, routed_1),
		                           mla_kvb_resident_delta(fp, 0u, split, first_gpu));
		const uint64_t non_exp_layer_2 = apply_signed_delta(
			sat_sub(suffix_w, routed_2),
			mla_kvb_resident_delta(fp, split, fp.n_layers, second_gpu));
		const uint64_t per_slot_1 = per_slot_expert_bytes(routed_1, fp.n_experts);
		const uint64_t per_slot_2 = per_slot_expert_bytes(routed_2, fp.n_experts);

		uint32_t s1 = 0u, s2 = 0u;
		if (!solve_partition_cache_slots(fp, req_first, 0u, split, avail_first,
		                                 embed_est + non_exp_layer_1, slots,
		                                 /*experts_only=*/false, /*has_head=*/false, 0u,
		                                 fp.n_experts, per_slot_1, s1, kv_cap_first))
			continue;
		if (!solve_partition_cache_slots(fp, req_second, split, fp.n_layers, avail_second,
		                                 head_est + non_exp_layer_2, slots,
		                                 /*experts_only=*/false, /*has_head=*/true, 0u,
		                                 fp.n_experts, per_slot_2, s2, kv_cap_second))
			continue;

		const bool same_dev = (first_gpu == second_gpu && (first_gpu == GpuChoice::Metal ||
		                                                   first_gpu == GpuChoice::Hip));
		uint32_t s_uniform = std::min(s1, s2);
		if (same_dev && (per_slot_1 + per_slot_2) > 0u) {
			const uint32_t min_ctx =
				(req.requested_context_len > 0u)
					? ((fp.max_model_context > 0u &&
			                    req.requested_context_len > fp.max_model_context)
			                           ? fp.max_model_context
			                           : req.requested_context_len)
					: std::min(kMinAutoContext, effective_auto_cap(fp));
			const uint64_t m1 = compute_exact_partition_bytes(
				fp, req_first, 0u, split, min_ctx, slots,
				embed_est + non_exp_layer_1, /*experts_only=*/false,
				/*has_head=*/false, 0u, kv_cap_first);
			const uint64_t m2 = compute_exact_partition_bytes(
				fp, req_second, split, fp.n_layers, min_ctx, slots,
				head_est + non_exp_layer_2, /*experts_only=*/false,
				/*has_head=*/true, 0u, kv_cap_second);
			if (m1 > avail_first || m2 > avail_first - m1)
				continue;
			const uint64_t comb_avail =
				std::min(avail_first - m1 - m2, moe_cache_cap_bytes(req));
			const uint64_t comb_s = comb_avail / (per_slot_1 + per_slot_2);
			s_uniform = static_cast<uint32_t>(std::min<uint64_t>(s_uniform, comb_s));
		}
		if (s_uniform < min_slots)
			continue;

		const bool cached = (s_uniform < fp.n_experts);
		const uint64_t exp_1 =
			cached ? (static_cast<uint64_t>(s_uniform) * per_slot_1) : routed_1;
		const uint64_t exp_2 =
			cached ? (static_cast<uint64_t>(s_uniform) * per_slot_2) : routed_2;
		const uint64_t weight_1 = embed_est + non_exp_layer_1 + exp_1;
		const uint64_t weight_2 = head_est + non_exp_layer_2 + exp_2;

		uint32_t ctx_1 = 0u, ctx_2 = 0u;
		uint64_t tot_1 = 0u, tot_2 = 0u;
		if (!fit_partition_context(fp, req_first, 0u, split, slots, avail_first, weight_1,
		                           /*experts_only=*/false, /*has_head=*/false, ctx_1, tot_1,
		                           0u, kv_cap_first))
			continue;
		if (!fit_partition_context(fp, req_second, split, fp.n_layers, slots, avail_second,
		                           weight_2, /*experts_only=*/false, /*has_head=*/true,
		                           ctx_2, tot_2, 0u, kv_cap_second))
			continue;

		uint32_t ctx = 0u;
		uint64_t adj_1 = 0u, adj_2 = 0u;
		if (!reconcile_layer_pair_ctx(fp, req_first, req_second, kv_cap_first,
		                              kv_cap_second, split, slots, avail_first,
		                              avail_second, weight_1, weight_2, ctx_1, ctx_2,
		                              same_dev, ctx, adj_1, adj_2))
			continue;

		/* Prefer highest cache slot count (best hit rate), then largest context, then split balance. */
		bool better = (best_split == 0u) || (s_uniform > best_s) ||
		              (s_uniform == best_s && ctx > best_ctx) ||
		              (s_uniform == best_s && ctx == best_ctx &&
		               prefer_layer_split_over_best(req, first_gpu, second_gpu, fp.n_layers,
		                                            fixed_split, split, best_split));
		if (better) {
			best_split = split;
			best_s = s_uniform;
			best_ctx = ctx;
			best_first = adj_1;
			best_second = adj_2;
			best_cache_vram = cached ? (exp_1 + exp_2) : 0u;
		}
	}

	if (best_split == 0u)
		return false;

	const bool cached = (best_s < fp.n_experts);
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
	out.moe_cache_enabled = cached;
	out.moe_cache_slots = cached ? best_s : 0u;
	out.moe_cache_vram_bytes = best_cache_vram;
	out.moe_cold_tier = req.moe_cold_tier;
	return true;
}

std::string build_moe_cache_floor_diagnostic(const ModelFootprint &fp, const FitRequest &req,
                                             uint64_t avail_metal, uint64_t avail_hip,
                                             bool hip_online)
{
	const uint32_t min_slots = resolve_moe_cache_floor(fp, req, fp.n_experts);
	const uint64_t per_slot = per_slot_expert_bytes(fp.routed_expert_bytes, fp.n_experts);
	const uint32_t req_ctx =
		req.requested_context_len > 0u ? req.requested_context_len : kMinAutoContext;
	const uint32_t slots = std::max<uint32_t>(1u, req.max_batch_size);
	const uint64_t min_need = compute_exact_partition_bytes(
		fp, req, 0u, fp.n_layers, req_ctx, slots,
		fp.shared_trunk_bytes + static_cast<uint64_t>(min_slots) * per_slot,
		/*experts_only=*/false, /*has_head=*/true);
	std::ostringstream os;
	os << "minimum MoE cached footprint (" << min_slots << "/" << fp.n_experts
	   << " slots = " << fmt_gib(static_cast<uint64_t>(min_slots) * per_slot)
	   << " cache + trunk + state = ~" << fmt_gib(min_need) << ") exceeds available Metal ("
	   << fmt_gib(avail_metal) << ")";
	if (hip_online && req.policy != AutoPolicy::MetalOnly)
		os << " and R9700 (" << fmt_gib(avail_hip) << ")";
	return os.str();
}

} /* namespace fit_detail */
} /* namespace cinder */
