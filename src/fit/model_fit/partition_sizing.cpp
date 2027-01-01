/*
 * Cinder: fit/model_fit/partition_sizing.cpp
 *
 * Partition state/KV headroom sizing and single-device fit solver.
 */

#include "fit/model_fit/internal/model_fit_internal.h"

#include "core/engine_config.h"
#include "core/engine_options.h"
#include "fit/model_fit.h"
#include "fit/model_memory_geometry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "core/kv_types.h"
#include "core/model_config.h"

namespace cinder
{
namespace fit_detail
{
namespace
{

void split_kv_fixed_and_per_ctx(uint32_t slots, const PartitionStateTerms &terms,
                                uint32_t kv_pool_tokens, uint64_t extra_kv_per_ctx,
                                uint64_t &out_fixed_kv, uint64_t &out_var_kv_per_ctx)
{
	const uint64_t eff_slots = std::max<uint64_t>(1ull, static_cast<uint64_t>(slots));
	if (kv_pool_tokens > 0u) {
		out_fixed_kv = fit_physical_kv_token_rows(0u, slots, kv_pool_tokens) *
		               terms.paged_kv_per_tok;
		out_var_kv_per_ctx = eff_slots * terms.indexer_per_tok_per_slot + extra_kv_per_ctx;
	} else {
		out_fixed_kv = 0u;
		out_var_kv_per_ctx =
			eff_slots * (terms.paged_kv_per_tok + terms.indexer_per_tok_per_slot) +
			extra_kv_per_ctx;
	}
}

uint64_t total_kv_bytes_for_ctx(uint32_t ctx_len, uint32_t slots, const PartitionStateTerms &terms,
                                uint32_t kv_pool_tokens, uint64_t extra_kv_per_ctx = 0u,
                                bool extra_kv_paged = false, uint32_t max_kv_pool_cap = 0u)
{
	const uint64_t eff_slots = std::max<uint64_t>(1ull, static_cast<uint64_t>(slots));
	uint64_t rows = fit_physical_kv_token_rows(ctx_len, slots, kv_pool_tokens);
	if (max_kv_pool_cap > 0u)
		rows = std::min<uint64_t>(rows, max_kv_pool_cap);
	const uint64_t paged_kv = rows * terms.paged_kv_per_tok;
	const uint64_t indexer_var =
		static_cast<uint64_t>(ctx_len) * eff_slots * terms.indexer_per_tok_per_slot;
	const uint64_t draft_rows = extra_kv_paged ? fit_physical_kv_token_rows(ctx_len, 1u, 0u)
	                                           : static_cast<uint64_t>(ctx_len);
	const uint64_t draft_kv = (extra_kv_per_ctx > 0u) ? (draft_rows * extra_kv_per_ctx) : 0u;
	return paged_kv + indexer_var + draft_kv;
}

PartitionStateTerms resolve_partition_state_terms(const ModelFootprint &fp, const FitRequest &req,
                                                  uint32_t layer_start, uint32_t layer_end,
                                                  uint32_t ctx_for_sizing, uint32_t slots,
                                                  bool experts_only, bool has_head, bool exact_ctx)
{
	PartitionStateTerms terms{};
	terms.scratch_bytes = resolve_partition_scratch_bytes(fp, req, experts_only, has_head,
	                                                      slots, ctx_for_sizing);
	if (experts_only)
		return terms;
	if (fp.has_state_cfg) {
		const uint32_t base_chunk =
			(req.prefill_chunk > 0u) ? req.prefill_chunk : kDefaultPrefillChunk;
		const bool is_spec =
			req.mode_explicit && req.explicit_mode == FitExecMode::Speculative;
		const uint32_t eff_chunk = (is_spec && req.spec_verify_rows > base_chunk)
		                                   ? req.spec_verify_rows
		                                   : base_chunk;
		const uint32_t hist_slots =
			(is_spec && req.spec_verify_rows > 0u) ? req.spec_verify_rows : 0u;
		const uint32_t rec_hist = fp.state_cfg.is_inkling2() ? 0u : (hist_slots + 1u);
		const PartitionStateEstimate est = estimate_partition_state_bytes(
			fp.state_cfg, layer_start, layer_end, ctx_for_sizing, eff_chunk, slots,
			slots, rec_hist, fp.state_kv_type_k, fp.state_kv_type_v,
			fp.state_live_format);
		terms.fixed_state_bytes = est.fixed_swa_ring_bytes + est.recurrent_bytes;
		terms.paged_kv_per_tok = est.kv_bytes_per_token;
		if (est.indexer_bytes > 0u) {
			if (exact_ctx || ctx_for_sizing == 0u) {
				terms.fixed_state_bytes += est.indexer_bytes;
			} else {
				const uint64_t denom =
					static_cast<uint64_t>(slots) * ctx_for_sizing;
				terms.indexer_per_tok_per_slot =
					(est.indexer_bytes + denom - 1ull) / denom;
			}
		}
		return terms;
	}
	const double frac = (fp.n_layers > 0u && layer_end > layer_start)
	                            ? static_cast<double>(layer_end - layer_start) /
	                                      static_cast<double>(fp.n_layers)
	                            : 0.0;
	terms.paged_kv_per_tok =
		static_cast<uint64_t>(std::ceil(static_cast<double>(fp.kv_bytes_per_token) * frac));
	terms.fixed_state_bytes = static_cast<uint64_t>(
		std::ceil(static_cast<double>(static_cast<uint64_t>(slots + 1u) *
	                                      fp.recurrent_state_per_slot) *
	                  frac));
	return terms;
}

} /* namespace */

FitRequest req_for_partition_device(const ModelFootprint &fp, const FitRequest &req,
                                    const HardwareProfile &hw, GpuChoice gpu)
{
	if (gpu != GpuChoice::Metal || hw.metal_max_buffer_bytes == 0u || !fp.has_state_cfg)
		return req;
	const uint32_t cap = metal_buffer_kv_pool_cap(fp, hw.metal_max_buffer_bytes);
	if (cap == 0u)
		return req;
	if (req.kv_pool_tokens > cap) {
		FitRequest r = req;
		r.kv_pool_tokens = cap;
		return r;
	}
	return req;
}

uint64_t resolve_partition_scratch_bytes(const ModelFootprint &fp, const FitRequest &req,
                                         bool experts_only, bool has_head, uint32_t slots,
                                         uint32_t ctx_len)
{
	if (!fp.has_state_cfg || uses_specialized_modality_overhead(fp.state_cfg)) {
		return experts_only ? std::min<uint64_t>(fp.runtime_overhead_bytes, 512ull * kMiB)
		                    : fp.runtime_overhead_bytes;
	}
	EngineOptions eff_opts{};
	eff_opts.prefill_chunk =
		(req.prefill_chunk > 0u) ? req.prefill_chunk : kDefaultPrefillChunk;
	eff_opts.max_batch_size = std::clamp(slots, 1u, kMaxBatchSlots);
	eff_opts.matmul_path = req.matmul_path;
	if (req.spec_verify_rows > 0u) {
		eff_opts.draft_tokens =
			(req.spec_verify_rows > 1u) ? (req.spec_verify_rows - 1u) : 0u;
	}
	const uint64_t scratch = estimate_partition_scratch_bytes(fp.state_cfg, eff_opts,
	                                                          experts_only, has_head, ctx_len);
	const uint64_t snac_scratch =
		(fp.state_cfg.arch == ArchKind::OrpheusTts && !experts_only && has_head)
			? (8ull * kMiB)
			: 0ull;
	return scratch + snac_scratch;
}

/*
 * Resolve context length against remaining `headroom` for KV bytes given per-token KV cost:
 * physical paged KV (fixed when `kv_pool_tokens > 0`, logical block-rounded otherwise),
 * logical-context indexer bytes, and `extra_kv_bytes_per_ctx_token` (a 1-slot drafter, paged
 * when `extra_kv_paged` is true for External checkpoints or contiguous for MTP/EAGLE-3).
 */
bool size_context_for_headroom(const ModelFootprint &fp, uint32_t requested_ctx, uint32_t slots,
                               uint64_t total_budget, uint64_t fixed_non_kv_bytes,
                               const PartitionStateTerms &terms, uint32_t &out_ctx,
                               uint64_t &out_total_bytes, uint64_t extra_kv_bytes_per_ctx_token,
                               uint32_t kv_pool_tokens, bool extra_kv_paged,
                               uint32_t max_kv_pool_cap)
{
	if (fixed_non_kv_bytes > total_budget)
		return false;
	const uint64_t avail_for_kv = total_budget - fixed_non_kv_bytes;
	uint64_t fixed_pool_kv = 0u, per_ctx_tok = 0u;
	split_kv_fixed_and_per_ctx(slots, terms, kv_pool_tokens, extra_kv_bytes_per_ctx_token,
	                           fixed_pool_kv, per_ctx_tok);
	if (kv_pool_tokens > 0u && max_kv_pool_cap > 0u && kv_pool_tokens > max_kv_pool_cap) {
		const uint32_t eff_pool = max_kv_pool_cap;
		split_kv_fixed_and_per_ctx(slots, terms, eff_pool, extra_kv_bytes_per_ctx_token,
		                           fixed_pool_kv, per_ctx_tok);
	}

	if (requested_ctx > 0u) {
		const uint32_t clamped =
			(fp.max_model_context > 0u && requested_ctx > fp.max_model_context)
				? fp.max_model_context
				: requested_ctx;
		const uint64_t need_kv = total_kv_bytes_for_ctx(
			clamped, slots, terms, kv_pool_tokens, extra_kv_bytes_per_ctx_token,
			extra_kv_paged, max_kv_pool_cap);
		if (need_kv > avail_for_kv)
			return false;
		out_ctx = clamped;
		out_total_bytes = fixed_non_kv_bytes + need_kv;
		return true;
	}

	const uint32_t cap = effective_auto_cap(fp);
	if (fixed_pool_kv > avail_for_kv)
		return false;
	const uint64_t avail_var_kv = avail_for_kv - fixed_pool_kv;
	if (per_ctx_tok == 0u) {
		out_ctx = cap;
		out_total_bytes = fixed_non_kv_bytes + fixed_pool_kv;
		return true;
	}
	const uint64_t max_tok = avail_var_kv / per_ctx_tok;
	const uint32_t min_ctx = std::min(kMinAutoContext, cap);
	if (max_tok < min_ctx) {
		if (max_kv_pool_cap > 0u && kv_pool_tokens == 0u) {
			const uint64_t cap_kv = total_kv_bytes_for_ctx(
				cap, slots, terms, kv_pool_tokens, extra_kv_bytes_per_ctx_token,
				extra_kv_paged, max_kv_pool_cap);
			if (cap_kv <= avail_for_kv) {
				out_ctx = cap;
				out_total_bytes = fixed_non_kv_bytes + cap_kv;
				return true;
			}
		}
		return false;
	}
	uint32_t chosen = static_cast<uint32_t>(std::min<uint64_t>(max_tok, cap));
	chosen = align_down_block(chosen);
	if (chosen < min_ctx)
		chosen = min_ctx;
	const uint64_t need_kv = total_kv_bytes_for_ctx(chosen, slots, terms, kv_pool_tokens,
	                                                extra_kv_bytes_per_ctx_token,
	                                                extra_kv_paged, max_kv_pool_cap);
	if (need_kv > avail_for_kv) {
		const uint32_t aligned_min = align_down_block(min_ctx);
		if (aligned_min > 0u && aligned_min < chosen) {
			const uint64_t aligned_kv = total_kv_bytes_for_ctx(
				aligned_min, slots, terms, kv_pool_tokens,
				extra_kv_bytes_per_ctx_token, extra_kv_paged, max_kv_pool_cap);
			if (aligned_kv <= avail_for_kv) {
				out_ctx = aligned_min;
				out_total_bytes = fixed_non_kv_bytes + aligned_kv;
				return true;
			}
		}
		return false;
	}
	out_ctx = chosen;
	out_total_bytes = fixed_non_kv_bytes + need_kv;
	return true;
}

uint32_t resolve_ctx_for_sizing(const ModelFootprint &fp, uint32_t requested_ctx)
{
	if (requested_ctx > 0u) {
		return (fp.max_model_context > 0u && requested_ctx > fp.max_model_context)
		               ? fp.max_model_context
		               : requested_ctx;
	}
	return effective_auto_cap(fp);
}

uint64_t compute_exact_partition_bytes(const ModelFootprint &fp, const FitRequest &req,
                                       uint32_t layer_start, uint32_t layer_end, uint32_t ctx,
                                       uint32_t slots, uint64_t weight_plus_extra_bytes,
                                       bool experts_only, bool has_head, uint64_t extra_kv_per_ctx,
                                       uint32_t max_kv_pool_cap)
{
	const PartitionStateTerms exact_terms = resolve_partition_state_terms(
		fp, req, layer_start, layer_end, ctx, slots, experts_only, has_head,
		/*exact_ctx=*/true);
	return weight_plus_extra_bytes + exact_terms.fixed_state_bytes + exact_terms.scratch_bytes +
	       total_kv_bytes_for_ctx(ctx, slots, exact_terms, req.kv_pool_tokens, extra_kv_per_ctx,
	                              req.spec_draft_kv_paged, max_kv_pool_cap);
}

bool fit_partition_context(const ModelFootprint &fp, const FitRequest &req, uint32_t layer_start,
                           uint32_t layer_end, uint32_t slots, uint64_t budget,
                           uint64_t weight_plus_extra_bytes, bool experts_only, bool has_head,
                           uint32_t &out_ctx, uint64_t &out_total, uint64_t extra_kv_per_ctx,
                           uint32_t max_kv_pool_cap)
{
	const bool exact_ctx = (req.requested_context_len > 0u);
	const uint32_t sizing_ctx = resolve_ctx_for_sizing(fp, req.requested_context_len);
	const PartitionStateTerms terms =
		resolve_partition_state_terms(fp, req, layer_start, layer_end, sizing_ctx, slots,
	                                      experts_only, has_head, exact_ctx);
	const uint64_t fixed =
		weight_plus_extra_bytes + terms.fixed_state_bytes + terms.scratch_bytes;
	if (size_context_for_headroom(fp, req.requested_context_len, slots, budget, fixed, terms,
	                              out_ctx, out_total, extra_kv_per_ctx, req.kv_pool_tokens,
	                              req.spec_draft_kv_paged, max_kv_pool_cap)) {
		if (exact_ctx || !fp.has_state_cfg)
			return true;
		out_total = compute_exact_partition_bytes(
			fp, req, layer_start, layer_end, out_ctx, slots, weight_plus_extra_bytes,
			experts_only, has_head, extra_kv_per_ctx, max_kv_pool_cap);
		const uint32_t min_ctx = std::min(kMinAutoContext, effective_auto_cap(fp));
		while (out_total > budget && out_ctx > min_ctx) {
			const uint32_t next_ctx = std::max(min_ctx, align_down_block(out_ctx - 1u));
			if (next_ctx == out_ctx)
				break;
			out_ctx = next_ctx;
			out_total = compute_exact_partition_bytes(
				fp, req, layer_start, layer_end, out_ctx, slots,
				weight_plus_extra_bytes, experts_only, has_head, extra_kv_per_ctx,
				max_kv_pool_cap);
		}
		return out_total <= budget;
	}
	if (!exact_ctx && fp.has_state_cfg) {
		const uint32_t cap = effective_auto_cap(fp);
		const uint32_t min_ctx = std::min(kMinAutoContext, cap);
		const uint64_t min_total = compute_exact_partition_bytes(
			fp, req, layer_start, layer_end, min_ctx, slots, weight_plus_extra_bytes,
			experts_only, has_head, extra_kv_per_ctx, max_kv_pool_cap);
		if (min_total <= budget) {
			uint32_t best_ctx = min_ctx;
			uint64_t best_total = min_total;
			uint32_t lo_blk = min_ctx / kKvBlockSize;
			uint32_t hi_blk = cap / kKvBlockSize;
			while (lo_blk < hi_blk) {
				const uint32_t mid_blk = lo_blk + (hi_blk - lo_blk + 1u) / 2u;
				const uint32_t mid_ctx = std::max(min_ctx, mid_blk * kKvBlockSize);
				const uint64_t mid_total = compute_exact_partition_bytes(
					fp, req, layer_start, layer_end, mid_ctx, slots,
					weight_plus_extra_bytes, experts_only, has_head,
					extra_kv_per_ctx, max_kv_pool_cap);
				if (mid_total <= budget) {
					best_ctx = mid_ctx;
					best_total = mid_total;
					lo_blk = mid_blk;
				} else {
					hi_blk = mid_blk - 1u;
				}
			}
			out_ctx = best_ctx;
			out_total = best_total;
			return true;
		}
	}
	return false;
}

uint32_t partition_kv_cap(const ModelFootprint &fp, const HardwareProfile &hw, GpuChoice gpu)
{
	return (gpu == GpuChoice::Metal && hw.metal_max_buffer_bytes > 0u)
	               ? metal_buffer_kv_pool_cap(fp, hw.metal_max_buffer_bytes)
	               : 0u;
}

bool try_single_device(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                       FitExecMode mode, uint64_t budget, uint64_t metal_budget,
                       uint64_t hip_budget, FitPlan &out, uint64_t extra_fixed_bytes,
                       uint64_t extra_kv_bytes_per_token)
{
	if (budget == 0u)
		return false;
	const GpuChoice mode_gpu =
		(mode == FitExecMode::SingleHip)
			? GpuChoice::Hip
			: ((mode == FitExecMode::SingleMetal) ? GpuChoice::Metal : GpuChoice::Cpu);
	const FitRequest req_eff = req_for_partition_device(fp, req, hw, mode_gpu);
	const uint32_t kv_cap = partition_kv_cap(fp, hw, mode_gpu);
	const uint64_t resident_weights = apply_signed_delta(
		fp.total_weight_bytes, mla_kvb_resident_delta(fp, 0u, fp.n_layers, mode_gpu));
	const uint32_t slots = std::max<uint32_t>(1u, req_eff.max_batch_size);
	uint32_t ctx = 0u;
	uint64_t total = 0u;
	if (!fit_partition_context(fp, req_eff, 0u, fp.n_layers, slots, budget,
	                           resident_weights + extra_fixed_bytes,
	                           /*experts_only=*/false, /*has_head=*/true, ctx, total,
	                           extra_kv_bytes_per_token, kv_cap)) {
		return false;
	}

	out = FitPlan{};
	out.fits = true;
	out.chosen_mode = mode;
	out.resolved_context_len = ctx;
	out.metal_budget_bytes = metal_budget;
	out.hip_budget_bytes = hip_budget;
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

} /* namespace fit_detail */
} /* namespace cinder */
