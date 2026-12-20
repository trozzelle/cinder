/*
 * Cinder: engine/model_fit.cpp
 *
 * Pure zero-GPU model footprint inspection and hardware-aware placement planner.
 * Strictly format-agnostic per ADR 0002 (never references WeightFormat::*; accounts
 * multi-plane weights via TensorView::total_nbytes()).
 */
#include "model_fit.h"

#include "dflash2_model.h"
#include "eagle3_model.h"
#include "encoder_model.h"
#include "engine_config.h"
#include "json.h"
#include "mla_model.h"
#include "model_memory_geometry.h"
#include "quant_format.h"
#include "safetensors_hf.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <sys/stat.h>
#include <sys/sysctl.h>

namespace cinder {
namespace {

constexpr double   kHipAutoBudgetShare     = 0.875;
constexpr float    kHipFallbackBudgetGb    = 28.0f;
constexpr float kCudaFallbackBudgetGb = 21.0f;
constexpr uint64_t kGiB                    = 1024ull * 1024ull * 1024ull;
constexpr uint64_t kMiB                    = 1024ull * 1024ull;
constexpr uint32_t kMinAutoContext         = 2048u;
constexpr uint32_t kDefaultAutoContextCap  = 32768u;
constexpr uint64_t kUnifiedFirstMinWeights = 8ull * kGiB;
constexpr uint64_t kMinHipSplitBudget      = 2ull * kGiB;

uint64_t sat_sub(uint64_t a, uint64_t b)
{
	return (a > b) ? (a - b) : 0u;
}

uint64_t measure_snac_safetensors_bytes(const std::string &path)
{
	if (path.empty())
		return 0u;
	SafetensorsHfArchive dec_arch;
	if (dec_arch.open_weights_only(path) == 0) {
		uint64_t total = 0u;
		for (const auto &kv : dec_arch.raw_tensors()) {
			uint64_t elems = 1u;
			bool overflow = false;
			for (uint64_t d : kv.second.shape) {
				if (__builtin_mul_overflow(elems, d, &elems)) {
					overflow = true;
					break;
				}
			}
			uint64_t tbytes = 0u;
			if (!overflow &&
			    !__builtin_mul_overflow(elems, static_cast<uint64_t>(sizeof(float)),
			                            &tbytes)) {
				uint64_t sum = 0u;
				if (!__builtin_add_overflow(total, tbytes, &sum))
					total = sum;
				else
					return std::numeric_limits<uint64_t>::max();
			}
		}
		return total;
	}
	struct stat st = {};
	if (::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0)
		return static_cast<uint64_t>(st.st_size);
	return 0u;
}

uint64_t probe_orpheus_snac_bytes(const OrpheusTtsConfig &oc)
{
	constexpr uint64_t kDefaultSnac24kHzBytes = 80ull * kMiB;
	if (!oc.snac_model_path.empty()) {
		const uint64_t b = measure_snac_safetensors_bytes(oc.snac_model_path);
		if (b > 0u)
			return b;
	}
	if (!oc.model_dir.empty()) {
		for (const char *rel : {"/snac_24khz", "/snac.safetensors"}) {
			const uint64_t b = measure_snac_safetensors_bytes(oc.model_dir + rel);
			if (b > 0u)
				return b;
		}
	}
	return kDefaultSnac24kHzBytes;
}

std::string fmt_gib(uint64_t bytes)
{
	char buf[48];
	const double gib = static_cast<double>(bytes) / static_cast<double>(kGiB);
	std::snprintf(buf, sizeof(buf), "%.2f GiB", gib);
	return buf;
}

bool has_any_suffix(std::string_view name, const std::string_view *suffixes, size_t count)
{
	for (size_t i = 0u; i < count; ++i) {
		const std::string_view s = suffixes[i];
		if (name.size() >= s.size() &&
		    name.compare(name.size() - s.size(), s.size(), s) == 0)
			return true;
	}
	return false;
}

bool is_routed_expert_tensor_name(std::string_view name)
{
	static constexpr std::string_view kSuffixes[] = {
		".ffn_gate_exps.weight",  ".ffn_up_exps.weight", ".ffn_gate_up_exps.weight",
		".ffn_down_exps.weight",  ".ffn_gate_exps.bias", ".ffn_up_exps.bias",
		".ffn_gate_up_exps.bias", ".ffn_down_exps.bias",
	};
	return has_any_suffix(name, kSuffixes, sizeof(kSuffixes) / sizeof(kSuffixes[0]));
}

/*
 * In ExpertSplit, both primary and experts_only worker upload ffn_latent_down.{weight,bias}
 * and ffn_latent_up.weight in full, while ffn_latent_up.bias is primary-only.
 */
bool is_replicated_latent_expert_tensor_name(std::string_view name)
{
	static constexpr std::string_view kSuffixes[] = {
		".ffn_latent_down.weight",
		".ffn_latent_down.bias",
		".ffn_latent_up.weight",
	};
	return has_any_suffix(name, kSuffixes, sizeof(kSuffixes) / sizeof(kSuffixes[0]));
}

uint64_t apply_signed_delta(uint64_t base, int64_t delta)
{
	if (delta >= 0)
		return base + static_cast<uint64_t>(delta);
	const uint64_t sub = static_cast<uint64_t>(-(delta + 1)) + 1ull;
	return sat_sub(base, sub);
}

int64_t mla_kvb_resident_delta(const ModelFootprint &fp, uint32_t layer_start, uint32_t layer_end,
                               GpuChoice gpu)
{
	if (fp.mla_kvb_dense_f16_bytes == 0u ||
	    fp.per_layer_mla_kvb_stored_bytes.size() != fp.n_layers)
		return 0;
	if (gpu != GpuChoice::Hip && gpu != GpuChoice::Metal)
		return 0;
	const uint64_t dense = (gpu == GpuChoice::Hip) ? (2ull * fp.mla_kvb_dense_f16_bytes)
	                                               : fp.mla_kvb_dense_f16_bytes;
	int64_t delta = 0;
	const uint32_t end = std::min(layer_end, fp.n_layers);
	for (uint32_t l = layer_start; l < end; ++l) {
		const uint64_t stored = fp.per_layer_mla_kvb_stored_bytes[l];
		if (stored == 0u)
			continue;
		delta += static_cast<int64_t>(dense) - static_cast<int64_t>(stored);
	}
	return delta;
}

void resolve_layer_split_embed_head_bytes(const ModelFootprint &fp, uint64_t non_layer_bytes,
                                          uint64_t &embed_est, uint64_t &head_est)
{
	if (fp.token_embd_bytes > 0u || fp.has_state_cfg) {
		embed_est = std::min(fp.token_embd_bytes, non_layer_bytes);
		head_est = sat_sub(non_layer_bytes, embed_est);
		if (fp.has_state_cfg && fp.state_cfg.tied_embeddings && !fp.has_output_weight)
			head_est += embed_est;
	} else {
		embed_est = non_layer_bytes / 2u;
		head_est = sat_sub(non_layer_bytes, embed_est);
	}
}

uint32_t metal_buffer_kv_pool_cap(const ModelFootprint &fp, uint64_t max_buffer_bytes)
{
	if (max_buffer_bytes == 0u || !fp.has_state_cfg)
		return 0u;
	return kv_pool_max_tokens_for_max_buffer(fp.state_cfg, fp.state_kv_type_k,
	                                         fp.state_kv_type_v, max_buffer_bytes);
}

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

bool is_clean_inkling2_split(const ModelFootprint &fp, uint32_t s)
{
	if (!fp.has_state_cfg || !fp.state_cfg.is_inkling2())
		return false;
	return s > 0u &&
	       (s == fp.state_cfg.inkling2.loop_start || s == fp.state_cfg.inkling2.loop_end);
}

bool parse_blk_layer_idx(std::string_view name, uint32_t n_layers, uint32_t &out_layer)
{
	if (name.size() <= 4u || name.compare(0u, 4u, "blk.") != 0)
		return false;
	size_t pos = 4u;
	uint32_t val = 0u;
	bool any = false;
	while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
		any = true;
		val = val * 10u + static_cast<uint32_t>(name[pos] - '0');
		if (val >= n_layers)
			return false;
		++pos;
	}
	if (!any || pos >= name.size() || name[pos] != '.')
		return false;
	out_layer = val;
	return true;
}

uint32_t effective_auto_cap(const ModelFootprint &fp)
{
	const uint32_t native = fp.max_model_context > 0u ? fp.max_model_context : 4096u;
	return std::min(native, kDefaultAutoContextCap);
}

uint32_t align_down_block(uint32_t tokens)
{
	return (tokens / kKvBlockSize) * kKvBlockSize;
}

struct PartitionStateTerms {
	uint64_t fixed_state_bytes = 0u;
	uint64_t paged_kv_per_tok = 0u;
	uint64_t indexer_per_tok_per_slot = 0u;
	uint64_t scratch_bytes = 0u;
};

bool uses_specialized_modality_overhead(const ModelConfig &cfg)
{
	return cfg.is_bidirectional() || cfg.arch == ArchKind::Qwen3Tts ||
	       cfg.arch == ArchKind::Kokoro || cfg.is_whisper() || cfg.is_parakeet();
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

/*
 * Resolve context length against remaining `headroom` for KV bytes given per-token KV cost:
 * physical paged KV (fixed when `kv_pool_tokens > 0`, logical block-rounded otherwise),
 * logical-context indexer bytes, and `extra_kv_bytes_per_ctx_token` (a 1-slot drafter, paged
 * when `extra_kv_paged` is true for External checkpoints or contiguous for MTP/EAGLE-3).
 */
bool size_context_for_headroom(const ModelFootprint &fp, uint32_t requested_ctx, uint32_t slots,
                               uint64_t total_budget, uint64_t fixed_non_kv_bytes,
                               const PartitionStateTerms &terms, uint32_t &out_ctx,
                               uint64_t &out_total_bytes,
                               uint64_t extra_kv_bytes_per_ctx_token = 0u,
                               uint32_t kv_pool_tokens = 0u, bool extra_kv_paged = false,
                               uint32_t max_kv_pool_cap = 0u)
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
		out_ctx         = clamped;
		out_total_bytes = fixed_non_kv_bytes + need_kv;
		return true;
	}

	const uint32_t cap = effective_auto_cap(fp);
	if (fixed_pool_kv > avail_for_kv)
		return false;
	const uint64_t avail_var_kv = avail_for_kv - fixed_pool_kv;
	if (per_ctx_tok == 0u) {
		out_ctx         = cap;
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
	out_ctx         = chosen;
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

uint64_t compute_exact_partition_bytes(const ModelFootprint &fp, const FitRequest &req,
                                       uint32_t layer_start, uint32_t layer_end, uint32_t ctx,
                                       uint32_t slots, uint64_t weight_plus_extra_bytes,
                                       bool experts_only, bool has_head,
                                       uint64_t extra_kv_per_ctx = 0u,
                                       uint32_t max_kv_pool_cap = 0u)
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
                           uint32_t &out_ctx, uint64_t &out_total, uint64_t extra_kv_per_ctx = 0u,
                           uint32_t max_kv_pool_cap = 0u)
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
                       uint64_t hip_budget, FitPlan &out, uint64_t extra_fixed_bytes = 0u,
                       uint64_t extra_kv_bytes_per_token = 0u)
{
	if (budget == 0u)
		return false;
	const GpuChoice mode_gpu =
		(mode == FitExecMode::SingleHip) ? GpuChoice::Hip
		: (mode == FitExecMode::SingleCuda)
			? GpuChoice::Cuda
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

	out                      = FitPlan{};
	out.fits                 = true;
	out.chosen_mode          = mode;
	out.resolved_context_len = ctx;
	out.metal_budget_bytes   = metal_budget;
	out.hip_budget_bytes     = hip_budget;
	if (mode == FitExecMode::SingleHip) {
		out.first_gpu = GpuChoice::Hip;
		out.second_gpu = GpuChoice::Metal;
		out.hip_bytes   = total;
		out.metal_bytes = 0u;
		out.cuda_bytes = 0u;
	} else if (mode == FitExecMode::SingleCuda) {
		out.first_gpu = GpuChoice::Cuda;
		out.second_gpu = GpuChoice::Metal;
		out.cuda_bytes = total;
		out.hip_bytes = 0u;
		out.metal_bytes = 0u;
	} else if (mode == FitExecMode::SingleMetal) {
		out.first_gpu = GpuChoice::Metal;
		out.second_gpu = GpuChoice::Hip;
		out.metal_bytes = total;
		out.hip_bytes   = 0u;
		out.cuda_bytes = 0u;
	} else {
		out.first_gpu = GpuChoice::Cpu;
		out.second_gpu = GpuChoice::Cpu;
		out.metal_bytes = 0u;
		out.hip_bytes   = 0u;
		out.cuda_bytes = 0u;
	}
	return true;
}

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
	const bool explicit_ratio = (req.mode_explicit && std::isfinite(req.expert_ratio) && req.expert_ratio > 0.0f);
	float ratio = static_cast<float>(raw_ratio);
	uint64_t second_exp_bytes = static_cast<uint64_t>(std::floor(raw_ratio * static_cast<double>(fp.routed_expert_bytes)));
	if (fp.n_experts >= 2u) {
		uint32_t sec_exps = 0u;
		if (explicit_ratio || target_from_calibration) {
			long rounded = std::lround(raw_ratio * static_cast<double>(fp.n_experts));
			sec_exps = static_cast<uint32_t>(std::clamp<long>(rounded, 1l, static_cast<long>(fp.n_experts - 1u)));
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
		second_exp_bytes = (fp.routed_expert_bytes * static_cast<uint64_t>(sec_exps)) / fp.n_experts;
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

	out                      = FitPlan{};
	out.fits                 = true;
	out.chosen_mode          = FitExecMode::ExpertSplit;
	out.first_gpu            = first_gpu;
	out.second_gpu           = second_gpu;
	out.expert_ratio         = ratio;
	out.resolved_context_len = ctx;
	out.metal_bytes = (first_gpu == GpuChoice::Metal ? first_total : 0u) +
	                  (second_gpu == GpuChoice::Metal ? final_second_bytes : 0u);
	out.hip_bytes = (first_gpu == GpuChoice::Hip ? first_total : 0u) +
	                (second_gpu == GpuChoice::Hip ? final_second_bytes : 0u);
	out.metal_budget_bytes   = metal_budget;
	out.hip_budget_bytes     = hip_budget;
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

	const uint32_t fixed_split = (req.mode_explicit && req.split_layer > 0u) ? req.split_layer : 0u;
	if (fixed_split >= fp.n_layers)
		return false;

	uint32_t best_split  = 0u;
	uint32_t best_ctx    = 0u;
	uint64_t best_first  = 0u;
	uint64_t best_second = 0u;

	uint64_t prefix_w = 0u;
	const uint32_t split_limit =
		(fp.max_split_layer < fp.n_layers) ? (fp.max_split_layer + 1u) : fp.n_layers;
	if (fixed_split > 0u && fixed_split >= split_limit)
		return false;
	for (uint32_t s = 1u; s < split_limit; ++s) {
		const uint64_t lb = (s - 1u < fp.per_layer_bytes.size()) ? fp.per_layer_bytes[s - 1u] : avg_layer;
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
			best_ctx    = ctx;
			best_split  = s;
			best_first  = adj_1;
			best_second = adj_2;
		}
	}

	if (best_split == 0u)
		return false;

	out                      = FitPlan{};
	out.fits                 = true;
	out.chosen_mode          = FitExecMode::LayerSplit;
	out.first_gpu            = first_gpu;
	out.second_gpu           = second_gpu;
	out.split_layer          = best_split;
	out.resolved_context_len = best_ctx;
	out.metal_bytes = (first_gpu == GpuChoice::Metal ? best_first : 0u) +
	                  (second_gpu == GpuChoice::Metal ? best_second : 0u);
	out.hip_bytes = (first_gpu == GpuChoice::Hip ? best_first : 0u) +
	                (second_gpu == GpuChoice::Hip ? best_second : 0u);
	out.metal_budget_bytes   = metal_budget;
	out.hip_budget_bytes     = hip_budget;
	return true;
}

bool try_prefill_accel(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                       uint64_t avail_first, uint64_t avail_second, GpuChoice first_gpu,
                       GpuChoice second_gpu, uint64_t metal_budget, uint64_t hip_budget,
                       FitPlan &out, bool *out_decode_failed = nullptr,
                       bool auto_reduced_kv_pool = false)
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

bool try_single_device_cached(const ModelFootprint &fp, const HardwareProfile &hw,
                              const FitRequest &req, FitExecMode mode, uint64_t budget,
                              uint64_t metal_budget, uint64_t hip_budget, FitPlan &out,
                              uint64_t extra_fixed_bytes = 0u,
                              uint64_t extra_kv_bytes_per_token = 0u)
{
	if (!moe_cache_eligible(fp) || budget == 0u)
		return false;
	const GpuChoice mode_gpu =
		(mode == FitExecMode::SingleHip) ? GpuChoice::Hip
		: (mode == FitExecMode::SingleCuda)
			? GpuChoice::Cuda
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
		out.cuda_bytes = 0u;
	} else if (mode == FitExecMode::SingleCuda) {
		out.first_gpu = GpuChoice::Cuda;
		out.second_gpu = GpuChoice::Metal;
		out.cuda_bytes = total;
		out.hip_bytes = 0u;
		out.metal_bytes = 0u;
	} else if (mode == FitExecMode::SingleMetal) {
		out.first_gpu = GpuChoice::Metal;
		out.second_gpu = GpuChoice::Hip;
		out.metal_bytes = total;
		out.hip_bytes = 0u;
		out.cuda_bytes = 0u;
	} else {
		out.first_gpu = GpuChoice::Cpu;
		out.second_gpu = GpuChoice::Cpu;
		out.metal_bytes = 0u;
		out.hip_bytes = 0u;
		out.cuda_bytes = 0u;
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
                                             bool hip_online, uint64_t avail_cuda = 0u,
                                             bool cuda_online = false)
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
	if (cuda_online && req.policy != AutoPolicy::MetalOnly)
		os << " and CUDA (" << fmt_gib(avail_cuda) << ")";
	return os.str();
}

const char *fit_gpu_display_name(GpuChoice g)
{
	switch (g) {
	case GpuChoice::Hip:
		return "R9700";
	case GpuChoice::Metal:
		return "Metal";
	case GpuChoice::Cuda:
		return "CUDA";
	case GpuChoice::Cpu:
		return "CPU";
	}
	return "Metal";
}

std::string build_success_reason(AutoPolicy policy, bool explicit_mode, const ModelFootprint &fp, const FitPlan &p)
{
	std::ostringstream os;
	if (explicit_mode)
		os << "explicit";
	else
		os << auto_policy_name(policy);
	os << ": " << fmt_gib(fp.total_weight_bytes) << " weights, ctx " << p.resolved_context_len << " -> "
	   << fit_exec_mode_name(p.chosen_mode);
	auto dev_bytes_str = [&](GpuChoice g) -> std::string {
		if (g == GpuChoice::Hip)
			return fmt_gib(p.hip_bytes);
		if (g == GpuChoice::Cuda)
			return fmt_gib(p.cuda_bytes);
		if (g == GpuChoice::Metal)
			return fmt_gib(p.metal_bytes);
		return "host RAM";
	};
	if (p.chosen_mode == FitExecMode::SingleHip) {
		os << " (R9700 " << fmt_gib(p.hip_bytes) << " / " << fmt_gib(p.hip_budget_bytes) << ")";
	} else if (p.chosen_mode == FitExecMode::SingleCuda) {
		os << " (CUDA " << fmt_gib(p.cuda_bytes) << " / " << fmt_gib(p.cuda_budget_bytes)
		   << ")";
	} else if (p.chosen_mode == FitExecMode::SingleMetal) {
		os << " (Metal " << fmt_gib(p.metal_bytes) << " / " << fmt_gib(p.metal_budget_bytes) << ")";
	} else if (p.chosen_mode == FitExecMode::ExpertSplit) {
		char pct[16];
		std::snprintf(pct, sizeof(pct), "%.0f%%", p.expert_ratio * 100.0f);
		os << " (" << fit_gpu_display_name(p.first_gpu) << " trunk " << dev_bytes_str(p.first_gpu);
		if (p.first_gpu == GpuChoice::Metal)
			os << " / " << fmt_gib(p.metal_budget_bytes);
		else if (p.first_gpu == GpuChoice::Hip)
			os << " / " << fmt_gib(p.hip_budget_bytes);
		os << ", " << fit_gpu_display_name(p.second_gpu) << " " << pct << " experts " << dev_bytes_str(p.second_gpu);
		if (p.second_gpu == GpuChoice::Metal)
			os << " / " << fmt_gib(p.metal_budget_bytes);
		else if (p.second_gpu == GpuChoice::Hip)
			os << " / " << fmt_gib(p.hip_budget_bytes);
		os << ")";
	} else if (p.chosen_mode == FitExecMode::LayerSplit) {
		os << " (" << fit_gpu_display_name(p.first_gpu) << " layers 0.."
		   << (p.split_layer > 0u ? p.split_layer - 1u : 0u) << " " << dev_bytes_str(p.first_gpu)
		   << ", " << fit_gpu_display_name(p.second_gpu) << " layers " << p.split_layer << ".."
		   << (fp.n_layers > 0u ? fp.n_layers - 1u : 0u) << " " << dev_bytes_str(p.second_gpu) << ")";
	} else if (p.chosen_mode == FitExecMode::PrefillDecode) {
		os << " (" << fit_gpu_display_name(p.first_gpu) << " prefill "
		   << dev_bytes_str(p.first_gpu) << ", " << fit_gpu_display_name(p.second_gpu)
		   << " decode " << dev_bytes_str(p.second_gpu);
		if (p.resolved_pd_min_prompt_tokens > 0u)
			os << ", pd_min=" << p.resolved_pd_min_prompt_tokens;
		os << ")";
	} else if (p.chosen_mode == FitExecMode::PrefillAccel) {
		os << " (" << fit_gpu_display_name(p.first_gpu) << " prefill 0.."
		   << (p.split_layer > 0u ? p.split_layer - 1u : 0u) << " "
		   << dev_bytes_str(p.first_gpu) << ", " << fit_gpu_display_name(p.second_gpu)
		   << " full " << dev_bytes_str(p.second_gpu);
		if (p.resolved_pd_min_prompt_tokens > 0u)
			os << ", pd_min=" << p.resolved_pd_min_prompt_tokens;
		os << ")";
	}
	if (p.moe_cache_enabled) {
		os << " [moe-cache=" << p.moe_cache_slots << "/" << fp.n_experts << " slots, "
		   << fmt_gib(p.moe_cache_vram_bytes)
		   << ", cold=" << moe_cold_tier_name(p.moe_cold_tier) << "]";
	}
	return os.str();
}

void set_fit_err(std::string *err, std::string msg)
{
	if (err)
		*err = std::move(msg);
}

/* Allocator slack plus activation scratch of one backend holding a model of `cfg`. */
uint64_t runtime_overhead_bytes(const ModelConfig &cfg)
{
	if (cfg.arch == ArchKind::Qwen3Tts) {
		const Qwen3TtsConfig &tc = cfg.tts;
		const uint64_t talker_cap = std::min<uint64_t>(
			std::max<uint32_t>(tc.max_position_embeddings, 1024u), 4096ull);
		const uint64_t talker_kv = 2ull * static_cast<uint64_t>(tc.num_hidden_layers) *
		                           talker_cap *
		                           static_cast<uint64_t>(tc.num_key_value_heads) *
		                           static_cast<uint64_t>(tc.head_dim) * sizeof(float);
		const uint64_t cp_kv = 2ull * static_cast<uint64_t>(tc.cp_num_hidden_layers) *
		                       64ull * static_cast<uint64_t>(tc.cp_num_key_value_heads) *
		                       static_cast<uint64_t>(tc.cp_head_dim) * sizeof(float);
		/* Peak 12 Hz Speech Tokenizer Decoder scratch for 152 frames (128 chunk + 24 ctx). */
		uint64_t cur_t = 152ull;
		uint64_t peak_elems = cur_t * static_cast<uint64_t>(tc.dec_latent_dim) * 4ull;
		for (uint32_t r : tc.dec_upsampling_ratios) {
			cur_t *= std::max<uint32_t>(r, 1u);
			const uint64_t e = cur_t * static_cast<uint64_t>(tc.dec_latent_dim) * 4ull;
			if (e > peak_elems)
				peak_elems = e;
		}
		uint64_t cur_c = tc.dec_decoder_dim;
		if (cur_t * cur_c > peak_elems)
			peak_elems = cur_t * cur_c;
		for (uint32_t r : tc.dec_upsample_rates) {
			cur_t *= std::max<uint32_t>(r, 1u);
			cur_c = std::max<uint64_t>(1ull, cur_c / 2ull);
			const uint64_t e = cur_t * cur_c;
			if (e > peak_elems)
				peak_elems = e;
		}
		const uint64_t dec_scratch = 3ull * peak_elems * sizeof(float);
		const uint64_t clone_scratch = tc.is_base() ? (64ull * kMiB) : 0ull;
		return 128ull * kMiB + talker_kv + cp_kv + dec_scratch + clone_scratch;
	}
	if (cfg.arch == ArchKind::Kokoro) {
		const KokoroConfig &kc = cfg.kokoro;
		const uint64_t seq = std::min<uint64_t>(
			std::max<uint32_t>(kc.plbert.max_position_embeddings, 64u), 512u);
		const uint64_t bert_w =
			std::max<uint64_t>(kc.plbert.hidden_size, kc.plbert.intermediate_size);
		const uint64_t bert_scratch = seq * bert_w * 2ull * sizeof(float);
		const uint64_t up0 =
			kc.istftnet.upsample_rates.empty() ? 1u : kc.istftnet.upsample_rates[0];
		const uint64_t up_ch =
			std::max<uint64_t>(kc.istftnet.upsample_initial_channel / 2u, 32u);
		const uint64_t istft_scratch = std::min<uint64_t>(
			24ull * kMiB, seq * 3ull * up0 * up_ch * sizeof(float) / 4ull);
		return 16ull * kMiB + bert_scratch + istft_scratch;
	}
	if (cfg.is_whisper()) {
		const WhisperConfig &wc = cfg.whisper;
		const uint64_t cross_kv = 2ull * static_cast<uint64_t>(wc.decoder_layers) *
		                          static_cast<uint64_t>(wc.max_source_positions) *
		                          static_cast<uint64_t>(wc.d_model) * sizeof(float);
		const uint64_t self_kv = 2ull * static_cast<uint64_t>(wc.decoder_layers) *
		                         static_cast<uint64_t>(wc.max_target_positions) *
		                         static_cast<uint64_t>(wc.d_model) * sizeof(float);
		const uint64_t peak_w = std::max<uint64_t>(4ull * wc.d_model, wc.encoder_ffn_dim);
		const uint64_t scratch = 3ull * static_cast<uint64_t>(wc.max_source_positions) *
		                         peak_w * sizeof(float);
		return 128ull * kMiB + cross_kv + self_kv + scratch;
	}
	if (cfg.is_parakeet()) {
		const ParakeetConfig &pc = cfg.parakeet;
		const uint64_t chunk_frames =
			std::min<uint64_t>(std::max<uint32_t>(pc.pos_emb_max_len, 375u), 512ull);
		const uint64_t lstm_state = 2ull * static_cast<uint64_t>(pc.pred_rnn_layers) *
		                            static_cast<uint64_t>(pc.pred_hidden) * sizeof(float);
		const uint64_t scratch =
			4ull * chunk_frames * static_cast<uint64_t>(pc.d_ff()) * sizeof(float);
		return 128ull * kMiB + lstm_state + scratch;
	}
	if (cfg.is_bidirectional()) {
		const uint64_t seq =
			std::min<uint64_t>(std::max<uint32_t>(cfg.max_seq_len, 512u), 8192u);
		const uint64_t act_scratch =
			seq * static_cast<uint64_t>(std::max<uint32_t>(cfg.d_model, 256u)) * 32ull;
		return 128ull * kMiB + act_scratch;
	}
	EngineOptions opts{};
	const uint32_t ctx_len =
		cfg.max_seq_len > 0u ? std::min(cfg.max_seq_len, kDefaultAutoContextCap) : 4096u;
	const uint64_t scratch = estimate_partition_scratch_bytes(cfg, opts, /*experts_only=*/false,
	                                                          /*has_head=*/true, ctx_len);
	const uint64_t snac_scratch = (cfg.arch == ArchKind::OrpheusTts) ? (8ull * kMiB) : 0ull;
	return scratch + snac_scratch;
}

int open_drafter_store(const std::string &path,
		       const char *what,
		       std::unique_ptr<ModelStore> &store,
		       ModelConfig &cfg,
		       std::string *err)
{
	std::string e;
	int rc = open_model_store(path, store, &e, ModelStoreOpenMode::Metadata);
	if (rc == 0 && !store)
		rc = -EIO;
	if (rc == 0)
		rc = store->parse_model_config(cfg, &e);
	if (rc != 0)
		set_fit_err(err, std::string(what) + " '" + path + "': " + e);
	return rc;
}

/*
 * A standalone MTP drafter backend (separate --mtp-model, or draft GPU != target GPU): the MTP block weights,
 * selected like the engine loader (blk.<n_layers>.*, or blk.0.* in an MTP-only checkpoint, plus nextn.* / mtp.*),
 * its own embedding, head and runtime overhead, and a one-slot FP16 MTP KV cache (+ GLM-5 DSA indexer rows).
 */
/* Extra resident bytes beyond stored tensor size when an MLA MTP layer materializes dense kv_b. */
uint64_t mtp_mla_kvb_resident_delta(const ModelStore &store, const ModelConfig &cfg,
                                    bool fp32_resident, uint64_t *out_stored = nullptr,
                                    uint64_t *out_dense = nullptr)
{
	if (out_stored)
		*out_stored = 0u;
	if (out_dense)
		*out_dense = 0u;
	if (!cfg.uses_mla())
		return 0u;
	uint32_t mtp_l = cfg.mtp_layer_idx();
	if (!store.find_tensor("blk." + std::to_string(mtp_l) + ".nextn.eh_proj.weight") &&
	    store.find_tensor("blk.0.nextn.eh_proj.weight")) {
		mtp_l = 0u;
	}
	const std::string blk_pfx = "blk." + std::to_string(mtp_l) + ".";
	const bool blk_has_attn = store.find_tensor(blk_pfx + "attn_q.weight") != nullptr ||
	                          store.find_tensor(blk_pfx + "attn_kv_a_mqa.weight") != nullptr;
	const std::string layer_pfx = blk_has_attn ? blk_pfx : std::string("nextn.");
	uint64_t stored = 0u;
	bool has_kvb = false;
	if (const TensorView *kvb = store.find_tensor(layer_pfx + "attn_kv_b.weight")) {
		stored = kvb->total_nbytes();
		has_kvb = true;
	} else {
		const TensorView *kb = store.find_tensor(layer_pfx + "attn_k_b.weight");
		const TensorView *vb = store.find_tensor(layer_pfx + "attn_v_b.weight");
		if (kb && vb) {
			stored = kb->total_nbytes() + vb->total_nbytes();
			has_kvb = true;
		}
	}
	if (!has_kvb)
		return 0u;
	const uint64_t dense = estimate_mtp_mla_dense_kvb_bytes(cfg, fp32_resident);
	if (out_stored)
		*out_stored = stored;
	if (out_dense)
		*out_dense = dense;
	return (dense > stored) ? (dense - stored) : 0u;
}

void describe_mtp_drafter(const EngineOptions &o, const ModelStore &store, const ModelConfig &cfg,
                          FitRequest &req)
{
	uint32_t mtp_l = cfg.mtp_layer_idx();
	if (!store.find_tensor("blk." + std::to_string(mtp_l) + ".nextn.eh_proj.weight") &&
	    store.find_tensor("blk.0.nextn.eh_proj.weight")) {
		mtp_l = 0u;
	}
	const std::string blk_pfx   = "blk." + std::to_string(mtp_l) + ".";
	const std::string nextn_pfx = blk_pfx + "nextn.";
	const bool blk_has_attn = store.find_tensor(blk_pfx + "attn_q.weight") != nullptr ||
				  store.find_tensor(blk_pfx + "attn_kv_a_mqa.weight") != nullptr;
	const std::string &block_pfx = blk_has_attn ? blk_pfx : nextn_pfx;
	uint64_t weights = 0u;
	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if (is_vision_canonical_name(name) || is_audio_vlm_canonical_name(name))
			return;
		if (name.compare(0u, block_pfx.size(), block_pfx) == 0 || name.compare(0u, 6u, "nextn.") == 0 ||
		    name.compare(0u, 4u, "mtp.") == 0 || name == "token_embd.weight" || name == "output.weight" ||
		    name == "output_norm.weight") {
			weights += tv.total_nbytes();
		}
	});
	uint64_t stored_kvb = 0u, dense_kvb = 0u;
	(void)mtp_mla_kvb_resident_delta(store, cfg,
	                                 /*fp32_resident=*/o.draft_gpu == GpuChoice::Hip,
	                                 &stored_kvb, &dense_kvb);
	if (dense_kvb > 0u)
		weights = weights - std::min(weights, stored_kvb) + dense_kvb;

	const MtpStateGeometry mtp_geom = estimate_mtp_state_geometry(cfg);
	EngineOptions draft_opts{};
	draft_opts.prefill_chunk = (o.prefill_chunk > 0u) ? o.prefill_chunk : kDefaultPrefillChunk;
	draft_opts.max_batch_size = 1u;
	draft_opts.matmul_path = o.matmul_path;
	const uint32_t draft_ctx =
		(o.context_len > 0u)
			? o.context_len
			: (cfg.max_seq_len > 0u ? std::min(cfg.max_seq_len, kDefaultAutoContextCap)
	                                        : 4096u);
	req.spec_draft_sized = true;
	req.spec_draft_kv_paged = false;
	req.spec_draft_fixed_bytes =
		weights + mtp_geom.fixed_tail_bytes +
		estimate_partition_scratch_bytes(cfg, draft_opts, /*experts_only=*/false,
	                                         /*has_head=*/true, draft_ctx);
	req.spec_draft_kv_bytes_per_token = mtp_geom.kv_bytes_per_token;
}

/* Size the drafter of an explicit Speculative launch `o` (already carrying init's defaults) into `req`. */
int describe_spec_drafter(EngineOptions &o, const ModelStore *store, const ModelConfig &cfg,
                          FitRequest &req, std::string *err)
{
	std::unique_ptr<ModelStore> draft_store;
	ModelConfig                 draft_cfg;
	switch (o.draft_mode) {
	case DraftMode::Ngram: {
		if (!o.draft_tokens_explicit)
			o.draft_tokens = 8u;
		req.spec_draft_sized       = true;
		req.spec_draft_fixed_bytes = 0u;
		return 0;
	}
	case DraftMode::DFlash2: {
		if (o.dflash2_model_path.empty())
			return 0; /* init refuses the launch */
		DFlash2Config d2_cfg;
		std::string   e;
		if (int rc = parse_dflash2_config(o.dflash2_model_path, d2_cfg, &e); rc != 0) {
			set_fit_err(err, "DFlash2 checkpoint '" + o.dflash2_model_path + "': " + e);
			return rc;
		}
		/* As init: without an explicit --draft-tokens a round drafts the whole block. */
		if (!o.draft_tokens_explicit && d2_cfg.block_size > 1u)
			o.draft_tokens = d2_cfg.block_size - 1u;
		req.spec_draft_sized       = true;
		req.spec_draft_fixed_bytes = estimate_dflash2_drafter_bytes(d2_cfg, cfg, o, o.dflash2_model_path);
		return 0;
	}
	case DraftMode::Eagle3: {
		if (o.eagle3_model_path.empty())
			return 0; /* init refuses the launch */
		Eagle3Config e3_cfg;
		std::string e;
		if (int rc = parse_eagle3_config(o.eagle3_model_path, e3_cfg, &e); rc != 0) {
			set_fit_err(err, "EAGLE-3 checkpoint '" + o.eagle3_model_path + "': " + e);
			return rc;
		}
		req.spec_draft_sized = true;
		req.spec_draft_fixed_bytes =
			estimate_eagle3_drafter_bytes(e3_cfg, cfg, o, o.eagle3_model_path);
		if (o.context_len == 0u)
			req.spec_draft_kv_bytes_per_token =
				estimate_eagle3_kv_bytes_per_token(e3_cfg);
		return 0;
	}
	case DraftMode::Mtp:
		if (o.mtp_model_path.empty()) {
			/* An embedded MTP block on the target GPU shares the target's weights
			 * (already in its footprint), but still allocates a dedicated one-slot
			 * FP16 MTP KV cache (+ GLM-5 DSA indexer rows when present). */
			if (o.draft_gpu == o.target_gpu) {
				const MtpStateGeometry mtp_geom = estimate_mtp_state_geometry(cfg);
				const uint64_t kvb_delta =
					(store != nullptr)
						? mtp_mla_kvb_resident_delta(
							  *store, cfg,
							  /*fp32_resident=*/o.draft_gpu ==
								  GpuChoice::Hip)
						: 0u;
				req.spec_draft_sized = true;
				req.spec_draft_kv_paged = false;
				req.spec_draft_fixed_bytes = mtp_geom.fixed_tail_bytes + kvb_delta;
				req.spec_draft_kv_bytes_per_token = mtp_geom.kv_bytes_per_token;
			} else if (store != nullptr) {
				describe_mtp_drafter(o, *store, cfg, req);
			}
			return 0;
		}
		if (int rc = open_drafter_store(o.mtp_model_path, "MTP model", draft_store, draft_cfg, err); rc != 0)
			return rc;
		describe_mtp_drafter(o, *draft_store, draft_cfg, req);
		return 0;
	case DraftMode::External: {
		if (o.draft_model_path.empty())
			return 0; /* init refuses the launch */
		if (int rc = open_drafter_store(o.draft_model_path, "draft model", draft_store, draft_cfg, err); rc != 0)
			return rc;
		/* As init: the draft KV falls back to F16 when its rows cannot hold quantized blocks. */
		const uint32_t row_elems = draft_cfg.uses_mla()
						   ? static_cast<uint32_t>(mla_compressed_kv_row_elems(draft_cfg.mla))
						   : draft_cfg.head_dim;
		const bool quant_ok = kv_type_valid_for_head_dim(o.kv_type_k, row_elems) &&
				      (draft_cfg.uses_mla() || kv_type_valid_for_head_dim(o.kv_type_v, row_elems));
		const KvCacheType draft_kv_k = quant_ok ? o.kv_type_k : KvCacheType::F16;
		const KvCacheType draft_kv_v = quant_ok ? o.kv_type_v : KvCacheType::F16;
		ModelFootprint dfp;
		inspect_model_footprint_store(*draft_store, draft_cfg, draft_kv_k, draft_kv_v, dfp,
		                              o.state_format);
		EngineOptions draft_opts{};
		draft_opts.prefill_chunk =
			(o.prefill_chunk > 0u) ? o.prefill_chunk : kDefaultPrefillChunk;
		draft_opts.max_batch_size = 1u;
		draft_opts.matmul_path = o.matmul_path;
		const uint32_t draft_ctx =
			(o.context_len > 0u)
				? (draft_cfg.max_seq_len > 0u
		                           ? std::min(o.context_len, draft_cfg.max_seq_len)
		                           : o.context_len)
				: (draft_cfg.max_seq_len > 0u
		                           ? std::min(draft_cfg.max_seq_len, kDefaultAutoContextCap)
		                           : 4096u);
		const uint32_t draft_swa_chunk =
			std::max<uint32_t>(draft_opts.prefill_chunk, o.draft_tokens + 1u);
		const PartitionStateEstimate draft_state = estimate_partition_state_bytes(
			draft_cfg, 0u, draft_cfg.n_layers, draft_ctx, draft_swa_chunk,
			/*n_slots=*/1u, /*recurrent_slots=*/1u, /*hist_slots=*/1u, draft_kv_k,
			draft_kv_v, o.state_format, /*include_paged_kv=*/true);
		const uint64_t draft_scratch =
			uses_specialized_modality_overhead(draft_cfg)
				? dfp.runtime_overhead_bytes
				: estimate_partition_scratch_bytes(draft_cfg, draft_opts,
		                                                   /*experts_only=*/false,
		                                                   /*has_head=*/true, draft_ctx);
		/* When context_len is explicit, separate exact logical indexer_bytes into fixed
		 * state and keep spec_draft_kv_bytes_per_token pure paged KV so indexer rows do
		 * not inherit physical KV block rounding. In auto-context mode (block-aligned),
		 * scale amortized indexer bytes with ctx via dfp.kv_bytes_per_token. */
		const bool exact_draft_ctx = (o.context_len > 0u);
		req.spec_draft_sized = true;
		req.spec_draft_kv_paged = true;
		req.spec_draft_fixed_bytes = dfp.total_weight_bytes +
		                             draft_state.fixed_swa_ring_bytes +
		                             (exact_draft_ctx ? draft_state.indexer_bytes : 0u) +
		                             draft_state.recurrent_bytes + draft_scratch;
		req.spec_draft_kv_bytes_per_token =
			exact_draft_ctx ? draft_state.kv_bytes_per_token : dfp.kv_bytes_per_token;
		return 0;
	}
	}
	return 0;
}

} /* namespace */

int inspect_standalone_spec_drafter_fit(const EngineOptions &opts,
                                        const std::string &target_model_path, FitRequest &req,
                                        std::string *err)
{
	EngineOptions o = opts;
	if (o.prefill_chunk == 0u)
		o.prefill_chunk = kDefaultPrefillChunk;
	if (o.draft_mode == DraftMode::External) {
		if (o.draft_model_path.empty())
			return 0;
		ModelConfig unused_cfg{};
		return describe_spec_drafter(o, nullptr, unused_cfg, req, err);
	}
	if (o.draft_mode == DraftMode::Mtp) {
		if (!o.mtp_model_path.empty()) {
			ModelConfig unused_cfg{};
			return describe_spec_drafter(o, nullptr, unused_cfg, req, err);
		}
		if (target_model_path.empty()) {
			if (o.draft_gpu == o.target_gpu)
				req.spec_draft_sized = true;
			return 0;
		}
		std::unique_ptr<ModelStore> target_store;
		ModelConfig target_cfg;
		if (int rc = open_drafter_store(target_model_path, "MTP target model", target_store,
		                                target_cfg, err);
		    rc != 0)
			return rc;
		return describe_spec_drafter(o, target_store.get(), target_cfg, req, err);
	}
	return 0;
}

bool parse_auto_policy(std::string_view s, AutoPolicy &out)
{
	return parse_auto_policy_name(s, out);
}

const char *auto_policy_name(AutoPolicy p)
{
	return auto_policy_name_str(p);
}

const char *fit_exec_mode_name(FitExecMode m)
{
	return exec_mode_name(m);
}

const char *fit_gpu_choice_name(GpuChoice g)
{
	switch (g) {
	case GpuChoice::Cpu:
		return "cpu";
	case GpuChoice::Metal:
		return "metal";
	case GpuChoice::Hip:
		return "hip";
	case GpuChoice::Cuda:
		return "cuda";
	}
	return "metal";
}

const char *fit_arch_name(ArchKind a)
{
	return arch_descriptor(a).canonical_name.data();
}

float fit_resolve_auto_hip_budget_gb(float requested_gb, uint64_t hip_total_vram_bytes)
{
	if (std::isfinite(requested_gb) && requested_gb > 0.0f)
		return requested_gb;
	if (hip_total_vram_bytes > 0u) {
		const double gib = static_cast<double>(hip_total_vram_bytes) / static_cast<double>(kGiB);
		return static_cast<float>(std::max(1.0, gib * kHipAutoBudgetShare));
	}
	return kHipFallbackBudgetGb;
}

float fit_resolve_auto_cuda_budget_gb(float requested_gb, uint64_t cuda_total_vram_bytes)
{
	if (std::isfinite(requested_gb) && requested_gb > 0.0f)
		return requested_gb;
	if (cuda_total_vram_bytes > 0u) {
		const double gib =
			static_cast<double>(cuda_total_vram_bytes) / static_cast<double>(kGiB);
		return static_cast<float>(std::max(1.0, gib * kHipAutoBudgetShare));
	}
	return kCudaFallbackBudgetGb;
}

uint64_t fit_resolve_metal_budget_bytes(float requested_gb, uint64_t recommended_ws_bytes)
{
	if (std::isfinite(requested_gb) && requested_gb > 0.0f) {
		const double raw = static_cast<double>(requested_gb) * 1e9;
		if (raw >= 0x1p64)
			return UINT64_MAX;
		return std::max<uint64_t>(1u, static_cast<uint64_t>(raw));
	}
	if (recommended_ws_bytes > 0u) {
		const double raw = static_cast<double>(recommended_ws_bytes) * 0.90;
		return std::max<uint64_t>(1u, static_cast<uint64_t>(raw));
	}
	return 0u;
}

uint64_t fit_resolve_hip_usable_bytes(float requested_gb, uint64_t hip_total_vram_bytes)
{
	const float bgb = fit_resolve_auto_hip_budget_gb(requested_gb, hip_total_vram_bytes);
	const double raw = static_cast<double>(std::max(1.0f, bgb)) * 1e9 * 0.90;
	if (raw >= 0x1p64)
		return UINT64_MAX;
	return std::max<uint64_t>(1u, static_cast<uint64_t>(raw));
}

uint64_t fit_resolve_cuda_usable_bytes(float requested_gb, uint64_t cuda_total_vram_bytes)
{
	const float bgb = fit_resolve_auto_cuda_budget_gb(requested_gb, cuda_total_vram_bytes);
	const double raw = static_cast<double>(std::max(1.0f, bgb)) * 1e9 * 0.90;
	if (raw >= 0x1p64)
		return UINT64_MAX;
	return std::max<uint64_t>(1u, static_cast<uint64_t>(raw));
}

bool parse_canonical_device_id(std::string_view id, GpuChoice &out_kind, uint32_t &out_index)
{
	if (id == "metal") {
		out_kind = GpuChoice::Metal;
		out_index = 0u;
		return true;
	}
	if (id == "cpu") {
		out_kind = GpuChoice::Cpu;
		out_index = 0u;
		return true;
	}
	GpuChoice kind{};
	std::string_view suffix;
	if (id.size() > 4u && id.compare(0u, 4u, "hip:") == 0) {
		kind = GpuChoice::Hip;
		suffix = id.substr(4u);
	} else if (id.size() > 5u && id.compare(0u, 5u, "cuda:") == 0) {
		kind = GpuChoice::Cuda;
		suffix = id.substr(5u);
	} else {
		return false;
	}
	if (suffix.empty() || suffix.size() > 2u)
		return false;
	if (suffix.size() == 2u && suffix[0] == '0')
		return false;
	uint32_t idx = 0u;
	for (char c : suffix) {
		if (c < '0' || c > '9')
			return false;
		idx = idx * 10u + static_cast<uint32_t>(c - '0');
	}
	if (idx > 15u)
		return false;
	out_kind = kind;
	out_index = idx;
	return true;
}

void normalize_hardware_profile(HardwareProfile &hw)
{
	if (hw.external_gpus.empty()) {
		if (hw.hip_available) {
			ExternalGpuInfo g;
			g.id = "hip:0";
			g.kind = GpuChoice::Hip;
			g.device_index = 0u;
			g.online = true;
			g.vram_total_bytes = hw.hip_vram_total_bytes;
			g.vram_free_bytes = hw.hip_vram_free_bytes;
			g.dart_pool_bytes = hw.hip_dart_pool_bytes;
			hw.external_gpus.push_back(std::move(g));
		}
		if (hw.cuda_available) {
			ExternalGpuInfo g;
			g.id = "cuda:0";
			g.kind = GpuChoice::Cuda;
			g.device_index = 0u;
			g.online = true;
			g.vram_total_bytes = hw.cuda_vram_total_bytes;
			g.vram_free_bytes = hw.cuda_vram_free_bytes;
			hw.external_gpus.push_back(std::move(g));
		}
		return;
	}

	bool has_hip_entry = false;
	bool has_cuda_entry = false;
	bool found_hip = false;
	bool found_cuda = false;
	for (auto &g : hw.external_gpus) {
		if (g.id.empty()) {
			g.id = std::string(g.kind == GpuChoice::Cuda ? "cuda:" : "hip:") +
			       std::to_string(g.device_index);
		}
		if (g.kind == GpuChoice::Hip)
			has_hip_entry = true;
		else if (g.kind == GpuChoice::Cuda)
			has_cuda_entry = true;
		if (!g.online)
			continue;
		if (g.kind == GpuChoice::Hip && !found_hip) {
			found_hip = true;
			hw.hip_available = true;
			hw.hip_vram_total_bytes = g.vram_total_bytes;
			hw.hip_vram_free_bytes = g.vram_free_bytes;
			hw.hip_dart_pool_bytes = g.dart_pool_bytes;
		} else if (g.kind == GpuChoice::Cuda && !found_cuda) {
			found_cuda = true;
			hw.cuda_available = true;
			hw.cuda_vram_total_bytes = g.vram_total_bytes;
			hw.cuda_vram_free_bytes = g.vram_free_bytes;
		}
	}
	/* Preserve legacy scalar overrides when a caller mutated cuda_available / hip_available on
	 * a profile that only had entries of the other kind. */
	if (!has_hip_entry && hw.hip_available) {
		ExternalGpuInfo g;
		g.id = "hip:0";
		g.kind = GpuChoice::Hip;
		g.device_index = 0u;
		g.online = true;
		g.vram_total_bytes = hw.hip_vram_total_bytes;
		g.vram_free_bytes = hw.hip_vram_free_bytes;
		g.dart_pool_bytes = hw.hip_dart_pool_bytes;
		hw.external_gpus.push_back(std::move(g));
		found_hip = true;
	}
	if (!has_cuda_entry && hw.cuda_available) {
		ExternalGpuInfo g;
		g.id = "cuda:0";
		g.kind = GpuChoice::Cuda;
		g.device_index = 0u;
		g.online = true;
		g.vram_total_bytes = hw.cuda_vram_total_bytes;
		g.vram_free_bytes = hw.cuda_vram_free_bytes;
		hw.external_gpus.push_back(std::move(g));
		found_cuda = true;
	}
	if (!found_hip) {
		hw.hip_available = false;
		hw.hip_vram_total_bytes = 0u;
		hw.hip_vram_free_bytes = 0u;
		hw.hip_dart_pool_bytes = 0u;
	}
	if (!found_cuda) {
		hw.cuda_available = false;
		hw.cuda_vram_total_bytes = 0u;
		hw.cuda_vram_free_bytes = 0u;
	}
}

void enforce_single_egpu_gate(HardwareProfile &hw, AutoPolicy policy, bool allow_multi_egpu)
{
	normalize_hardware_profile(hw);
	if (allow_multi_egpu)
		return;

	const GpuChoice pref = (policy == AutoPolicy::CudaFirst) ? GpuChoice::Cuda : GpuChoice::Hip;
	size_t keep_idx = hw.external_gpus.size();
	for (size_t i = 0; i < hw.external_gpus.size(); ++i) {
		const auto &g = hw.external_gpus[i];
		if (!g.online)
			continue;
		if (keep_idx == hw.external_gpus.size()) {
			keep_idx = i;
			continue;
		}
		const auto &cur = hw.external_gpus[keep_idx];
		const bool g_pref = (g.kind == pref);
		const bool c_pref = (cur.kind == pref);
		if (g_pref != c_pref) {
			if (g_pref)
				keep_idx = i;
		} else if (g.device_index < cur.device_index) {
			keep_idx = i;
		}
	}
	for (size_t i = 0; i < hw.external_gpus.size(); ++i) {
		if (i != keep_idx)
			hw.external_gpus[i].online = false;
	}
	normalize_hardware_profile(hw);
}

GpuChoice fit_auto_prefill_chunk_device(FitExecMode mode, GpuChoice prefill_gpu)
{
	switch (mode) {
	case FitExecMode::SingleHip:
		return GpuChoice::Hip;
	case FitExecMode::SingleMetal:
		return GpuChoice::Metal;
	case FitExecMode::PrefillDecode:
	case FitExecMode::PrefillAccel:
		if (prefill_gpu == GpuChoice::Hip || prefill_gpu == GpuChoice::Metal)
			return prefill_gpu;
		return GpuChoice::Cpu;
	default:
		return GpuChoice::Cpu;
	}
}

uint32_t fit_auto_prefill_chunk_ceiling(GpuChoice prefill_dev, uint32_t n_experts,
                                        const CalibratedEngineOverrides &cal)
{
	const bool many_experts = n_experts >= 64u;
	switch (prefill_dev) {
	case GpuChoice::Hip:
		if (cal.hip_active) {
			const uint32_t c = many_experts ? cal.hip_prefill_chunk_moe
			                                : cal.hip_prefill_chunk_dense;
			if (c >= kDefaultPrefillChunk)
				return c;
		}
		return many_experts ? 2048u : 512u;
	case GpuChoice::Metal:
		if (cal.metal_active) {
			const uint32_t c = many_experts ? cal.metal_prefill_chunk_moe
			                                : cal.metal_prefill_chunk_dense;
			if (c >= kDefaultPrefillChunk)
				return c;
		}
		return many_experts ? 512u : kDefaultPrefillChunk;
	case GpuChoice::Cpu:
	case GpuChoice::Cuda:
		break;
	}
	return kDefaultPrefillChunk;
}

HardwareProfile detect_host_hardware_profile(bool hip_available,
					     uint64_t hip_total_bytes,
					     uint64_t hip_free_bytes,
					     uint64_t hip_dart_bytes,
					     uint64_t metal_ws_override)
{
	HardwareProfile hw;
	uint64_t memsize = 0u;
	size_t len = sizeof(memsize);
	if (::sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0)
		hw.host_ram_bytes = memsize;

	if (metal_ws_override > 0u) {
		hw.metal_working_set_bytes = metal_ws_override;
	} else {
		uint64_t wired_mb = 0u;
		size_t wlen = sizeof(wired_mb);
		if (::sysctlbyname("iogpu.wired_limit_mb", &wired_mb, &wlen, nullptr, 0) == 0 && wired_mb > 0u) {
			hw.metal_working_set_bytes = wired_mb * kMiB;
		} else if (hw.host_ram_bytes > 0u) {
			/* Matches macOS Apple Silicon default recommendedMaxWorkingSetSize heuristic. */
			const double frac = (hw.host_ram_bytes >= 36ull * kGiB) ? 0.75 : 0.66;
			hw.metal_working_set_bytes = static_cast<uint64_t>(
				static_cast<double>(hw.host_ram_bytes) * frac);
		}
	}

	hw.hip_available        = hip_available;
	hw.hip_vram_total_bytes = hip_total_bytes;
	hw.hip_vram_free_bytes  = hip_free_bytes;
	hw.hip_dart_pool_bytes  = hip_dart_bytes;
	normalize_hardware_profile(hw);
	return hw;
}

int inspect_model_footprint_store(const ModelStore &store,
				  const ModelConfig &cfg,
				  KvCacheType kv_k,
				  KvCacheType kv_v,
				  ModelFootprint &out,
				  RecurrentStateFormat live_state_format)
{
	if (!kv_type_is_valid(kv_k) || !kv_type_is_valid(kv_v) ||
	    !recurrent_state_format_is_valid_live(live_state_format))
		return -EINVAL;
	out = ModelFootprint{};
	out.arch = cfg.arch;
	out.is_moe = cfg.n_experts > 0u;
	out.moe_cache_supported = !cfg.is_inkling2() && !cfg.has_mhc() && !cfg.is_glm5() &&
	                          !(cfg.uses_mla() && cfg.swiglu_limit > 0.0f) &&
	                          !ffn_activation_is_non_gated(cfg.moe_ffn_act) &&
	                          cfg.moe_latent_size == 0u;
	out.n_layers = cfg.n_layers;
	out.d_model = cfg.d_model;
	if (cfg.has_kv_sharing())
		out.max_split_layer = cfg.first_kv_producer_layer();
	out.n_experts         = cfg.n_experts;
	out.n_experts_used = cfg.n_experts_used;
	out.max_model_context = cfg.max_seq_len > 0u ? cfg.max_seq_len : 4096u;
	out.per_layer_bytes.assign(cfg.n_layers, 0u);
	out.per_layer_routed_expert_bytes.assign(cfg.n_layers, 0u);
	out.per_layer_replicated_latent_bytes.assign(cfg.n_layers, 0u);

	uint64_t routed_bytes = 0u;
	uint64_t replicated_latent_bytes = 0u;
	uint64_t total_bytes  = 0u;
	uint64_t vision_bytes = 0u;
	uint64_t audio_vlm_bytes = 0u;
	std::map<std::string, uint64_t> format_bytes;
	const bool want_mhc = cfg.has_mhc();
	if (cfg.uses_mla()) {
		const MlaParams &mp = cfg.mla;
		out.mla_kvb_dense_f16_bytes =
			static_cast<uint64_t>(cfg.n_heads) *
			(static_cast<uint64_t>(mp.qk_nope_head_dim) + mp.v_head_dim) *
			mp.kv_lora_rank * sizeof(uint16_t);
		out.per_layer_mla_kvb_stored_bytes.assign(cfg.n_layers, 0u);
	}

	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if (is_vision_canonical_name(name)) {
			/* Tower weights run as FP16 (1D biases/norms F32); tallied apart from the text decoder. */
			vision_bytes += tv.nelements() * (tv.ndims >= 2u ? 2u : 4u);
			return;
		}
		if (is_audio_vlm_canonical_name(name)) {
			audio_vlm_bytes += tv.nelements() * (tv.ndims >= 2u ? 2u : 4u);
			return;
		}
		/* Gemma 4 token PLE table stays host-mmap and is never uploaded to GPU VRAM. */
		if (name == "per_layer_token_embd.weight")
			return;
		uint64_t tb = tv.total_nbytes();
		if (cfg.is_whisper() || cfg.is_parakeet() || cfg.arch == ArchKind::Qwen3Tts)
			tb = tv.nelements() * (tv.ndims >= 2u ? 2u : 4u);
		else if (cfg.arch == ArchKind::Kokoro)
			tb = tv.nelements() * sizeof(float);
		total_bytes += tb;
		if (name == "token_embd.weight") {
			out.token_embd_bytes += tb;
		} else if (name == "output.weight") {
			out.has_output_weight = true;
			out.head_weight_bytes += tb;
		} else if (name == "output_norm.weight" ||
		           (cfg.is_lfm2() && name == "token_embd_norm.weight") ||
		           (cfg.is_inkling2() && name == "output_res_query.weight")) {
			out.head_weight_bytes += tb;
		} else if (want_mhc && (name.compare(0u, 10u, "output_hc_") == 0 ||
		                        name.compare(0u, 8u, "hc_head_") == 0)) {
			out.head_weight_bytes += tb;
		}
		const WeightBundle wb = weight_bundle_from_tensor_view(tv);
		const QuantCpuOps *ops = find_quant_cpu_ops(wb.format);
		if (ops && ops->name)
			format_bytes[ops->name] += tv.total_nbytes();
		const bool is_routed = is_routed_expert_tensor_name(name);
		const bool is_rep_latent = is_replicated_latent_expert_tensor_name(name);
		uint32_t layer_idx = 0u;
		if (parse_blk_layer_idx(name, cfg.n_layers, layer_idx)) {
			out.per_layer_bytes[layer_idx] += tb;
			if (is_routed) {
				/* Only trunk layers [0, n_layers) are split/cached; embedded MTP layers stay 100% resident. */
				routed_bytes += tb;
				out.per_layer_routed_expert_bytes[layer_idx] += tb;
			}
			if (is_rep_latent) {
				replicated_latent_bytes += tb;
				out.per_layer_replicated_latent_bytes[layer_idx] += tb;
			}
			if (cfg.uses_mla() && layer_kind_has_kv(cfg.layer_kind(layer_idx))) {
				const std::string pfx = "blk." + std::to_string(layer_idx) + ".";
				if (name == pfx + "attn_kv_b.weight" ||
				    name == pfx + "attn_k_b.weight" ||
				    name == pfx + "attn_v_b.weight") {
					out.per_layer_mla_kvb_stored_bytes[layer_idx] += tb;
				}
			}
		}
	});
	if (cfg.uses_mla()) {
		for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
			if (!layer_kind_has_kv(cfg.layer_kind(l)))
				continue;
			const std::string pfx = "blk." + std::to_string(l) + ".";
			const bool has_kvb =
				store.find_tensor(pfx + "attn_kv_b.weight") != nullptr ||
				(store.find_tensor(pfx + "attn_k_b.weight") != nullptr &&
			         store.find_tensor(pfx + "attn_v_b.weight") != nullptr);
			if (!has_kvb)
				out.per_layer_mla_kvb_stored_bytes[l] = 0u;
		}
	}
	uint32_t moe_layers = 0u;
	for (uint64_t b : out.per_layer_routed_expert_bytes) {
		if (b > 0u)
			++moe_layers;
	}
	out.moe_layer_count = moe_layers;

	std::string dominant_fmt = "unknown";
	uint64_t dominant_bytes = 0u;
	for (const auto &kv : format_bytes) {
		if (kv.second > dominant_bytes) {
			dominant_bytes = kv.second;
			dominant_fmt   = kv.first;
		}
	}
	out.weight_format_label = std::move(dominant_fmt);
	if (const auto *isq_store = dynamic_cast<const IsqModelStore *>(&store);
	    isq_store && isq_store->quantized_tensor_count() > 0u) {
		out.weight_format_label +=
			std::string(" (ISQ ") + isq_scheme_name(isq_store->scheme()) + ")";
	}
	if (cfg.arch == ArchKind::Qwen3Tts && !cfg.tts.speech_tokenizer_dir.empty()) {
		SafetensorsHfArchive dec_arch;
		if (dec_arch.open_weights_only(cfg.tts.speech_tokenizer_dir) == 0) {
			for (const auto &kv : dec_arch.raw_tensors()) {
				uint64_t elems = 1u;
				bool overflow = false;
				for (uint64_t d : kv.second.shape) {
					if (__builtin_mul_overflow(elems, d, &elems)) {
						overflow = true;
						break;
					}
				}
				uint64_t tbytes = 0u;
				if (!overflow &&
				    !__builtin_mul_overflow(
					    elems, static_cast<uint64_t>(sizeof(float)), &tbytes)) {
					uint64_t sum = 0u;
					if (!__builtin_add_overflow(total_bytes, tbytes, &sum))
						total_bytes = sum;
					else
						total_bytes = std::numeric_limits<uint64_t>::max();
				}
			}
		} else {
			const std::string dec_path =
				cfg.tts.speech_tokenizer_dir + "/model.safetensors";
			struct stat st;
			std::memset(&st, 0, sizeof(st));
			if (::stat(dec_path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
			    st.st_size > 0)
				total_bytes += static_cast<uint64_t>(st.st_size);
		}
	}
	if (cfg.arch == ArchKind::OrpheusTts) {
		const uint64_t snac_bytes = probe_orpheus_snac_bytes(cfg.orpheus);
		uint64_t sum = 0u;
		if (!__builtin_add_overflow(total_bytes, snac_bytes, &sum))
			total_bytes = sum;
		else
			total_bytes = std::numeric_limits<uint64_t>::max();
	}
	out.total_weight_bytes  = total_bytes;
	out.routed_expert_bytes = routed_bytes;
	out.replicated_latent_bytes = replicated_latent_bytes;
	out.shared_trunk_bytes  = sat_sub(total_bytes, routed_bytes);
	out.has_vision          = store.has_vision_weights();
	if (out.has_vision) {
		uint64_t scratch_bytes = 128ull * 1024ull * 1024ull;
		VisionConfig vcfg{};
		if (store.parse_vision_config(vcfg, nullptr) == 0 &&
		    (vcfg.arch == VisionArch::Gemma4 || vcfg.arch == VisionArch::Llama4))
			scratch_bytes = 256ull * 1024ull * 1024ull;
		out.vision_bytes = vision_bytes + scratch_bytes;
	}
	if (cfg.has_audio_vlm() && audio_vlm_bytes > 0u) {
		out.audio_vlm_bytes = audio_vlm_bytes + 64ull * 1024ull * 1024ull;
		out.has_audio_vlm = true;
	}

	out.task = cfg.encoder.task;
	out.bidirectional = cfg.is_bidirectional();
	if (cfg.is_whisper()) {
		const WhisperConfig &wc = cfg.whisper;
		out.n_layers = wc.encoder_layers + wc.decoder_layers;
		out.max_model_context =
			wc.max_target_positions > 0u ? wc.max_target_positions : 448u;
	} else if (cfg.is_parakeet()) {
		const ParakeetConfig &pc = cfg.parakeet;
		out.n_layers = pc.n_layers;
		out.max_model_context = pc.pos_emb_max_len > 0u ? pc.pos_emb_max_len : 5000u;
	} else if (cfg.arch == ArchKind::Qwen3Tts) {
		const Qwen3TtsConfig &tc = cfg.tts;
		out.n_layers = tc.num_hidden_layers;
		out.max_model_context =
			tc.max_position_embeddings > 0u ? tc.max_position_embeddings : 32768u;
	} else if (cfg.arch == ArchKind::Kokoro) {
		out.n_layers = cfg.n_layers;
		out.max_model_context = cfg.kokoro.plbert.max_position_embeddings;
	}

	out.has_state_cfg = true;
	out.state_cfg = cfg;
	out.state_kv_type_k = kv_k;
	out.state_kv_type_v = kv_v;
	out.state_live_format = live_state_format;

	const PartitionStateEstimate full_est = estimate_partition_state_bytes(
		cfg, 0u, cfg.n_layers, out.max_model_context, kDefaultPrefillChunk,
		/*n_slots=*/1u, /*recurrent_slots=*/1u, /*hist_slots=*/0u, kv_k, kv_v,
		live_state_format);
	const uint64_t idx_per_tok = (out.max_model_context > 0u && full_est.indexer_bytes > 0u)
	                                     ? (full_est.indexer_bytes + out.max_model_context -
	                                        1ull) / out.max_model_context
	                                     : 0ull;
	out.kv_bytes_per_token = full_est.kv_bytes_per_token + idx_per_tok;
	out.recurrent_state_per_slot = full_est.fixed_swa_ring_bytes + full_est.recurrent_bytes;
	out.runtime_overhead_bytes   = runtime_overhead_bytes(cfg);
	return 0;
}

int inspect_model_footprint(const std::string &model_path, KvCacheType kv_k, KvCacheType kv_v,
                            ModelFootprint &out, std::string *err,
                            RecurrentStateFormat live_state_format, const IsqOptions &isq)
{
	std::unique_ptr<ModelStore> store;
	int rc = open_model_store(model_path, store, err, ModelStoreOpenMode::Metadata);
	if (rc != 0 || !store)
		return rc != 0 ? rc : -EIO;
	ModelConfig cfg;
	rc = store->parse_model_config(cfg, err);
	if (rc != 0)
		return rc;
	if (!isq.is_auto && isq.scheme != IsqScheme::None)
		store = wrap_model_store_isq(std::move(store), isq);
	return inspect_model_footprint_store(*store, cfg, kv_k, kv_v, out, live_state_format);
}

int inspect_mmproj_vision_bytes(const std::string &mmproj_path, uint64_t &out_bytes, std::string *err)
{
	std::unique_ptr<ModelStore> store;
	int rc = open_model_store(mmproj_path, store, err);
	if (rc != 0 || !store)
		return rc != 0 ? rc : -EIO;
	if (!store->has_vision_weights()) {
		if (err)
			*err = "mmproj '" + mmproj_path + "' contains no vision weights";
		return -EINVAL;
	}
	uint64_t vision_bytes = 0u;
	store->for_each_tensor([&](const std::string &name, const TensorView &tv) {
		/* A GGUF mmproj lists its raw clip names (v.*, mm.*); the vision.* names are aliases of those. */
		if (is_vision_canonical_name(name) || name.compare(0u, 2u, "v.") == 0 || name.compare(0u, 3u, "mm.") == 0)
			vision_bytes += tv.nelements() * (tv.ndims >= 2u ? 2u : 4u);
	});
	uint64_t scratch_bytes = 128ull * 1024ull * 1024ull;
	VisionConfig vcfg{};
	if (store->parse_vision_config(vcfg, nullptr) == 0 &&
	    (vcfg.arch == VisionArch::Gemma4 || vcfg.arch == VisionArch::Llama4))
		scratch_bytes = 256ull * 1024ull * 1024ull;
	out_bytes = vision_bytes + scratch_bytes;
	return 0;
}

void apply_mmproj_footprint(ModelFootprint &fp, uint64_t external_vision_bytes)
{
	if (external_vision_bytes == 0u)
		return;
	fp.vision_bytes = external_vision_bytes;
	fp.has_vision = true;
}

int apply_mmproj_footprint(const std::string &mmproj_path, ModelFootprint &fp, std::string *err)
{
	if (mmproj_path.empty())
		return 0;
	uint64_t bytes = 0u;
	const int rc = inspect_mmproj_vision_bytes(mmproj_path, bytes, err);
	if (rc != 0)
		return rc;
	apply_mmproj_footprint(fp, bytes);
	return 0;
}

static FitPlan plan_model_fit_text(const ModelFootprint &fp, const HardwareProfile &hw_in,
                                   const FitRequest &req, uint64_t audio_vlm_auto_bytes = 0u,
                                   bool auto_reduced_kv_pool = false)
{
	HardwareProfile hw = hw_in;
	normalize_hardware_profile(hw);

	std::string resolved_hip_id = "hip:0";
	std::string resolved_cuda_id = "cuda:0";
	bool seen_hip_id = false;
	bool seen_cuda_id = false;
	for (const auto &g : hw.external_gpus) {
		if (!g.online)
			continue;
		if (g.kind == GpuChoice::Hip && !seen_hip_id) {
			resolved_hip_id = g.id;
			seen_hip_id = true;
		} else if (g.kind == GpuChoice::Cuda && !seen_cuda_id) {
			resolved_cuda_id = g.id;
			seen_cuda_id = true;
		}
	}

	const bool preferred_metal = (req.preferred_device_id == "metal");
	const bool preferred_cpu = (req.preferred_device_id == "cpu");
	bool preferred_missing = false;
	if (!req.preferred_device_id.empty()) {
		if (preferred_metal) {
			if (!req.mode_explicit) {
				hw.hip_available = false;
				hw.cuda_available = false;
			}
		} else if (!preferred_cpu) {
			const ExternalGpuInfo *found = nullptr;
			for (const auto &g : hw.external_gpus) {
				if (g.id == req.preferred_device_id && g.online) {
					found = &g;
					break;
				}
			}
			if (!found) {
				preferred_missing = true;
				hw.hip_available = false;
				hw.cuda_available = false;
			} else if (found->kind == GpuChoice::Hip) {
				hw.hip_available = true;
				hw.hip_vram_total_bytes = found->vram_total_bytes;
				hw.hip_vram_free_bytes = found->vram_free_bytes;
				hw.hip_dart_pool_bytes = found->dart_pool_bytes;
				resolved_hip_id = found->id;
				hw.cuda_available = false;
			} else if (found->kind == GpuChoice::Cuda) {
				hw.cuda_available = true;
				hw.cuda_vram_total_bytes = found->vram_total_bytes;
				hw.cuda_vram_free_bytes = found->vram_free_bytes;
				resolved_cuda_id = found->id;
				hw.hip_available = false;
			}
		}
	}

	const uint64_t metal_budget = fit_resolve_metal_budget_bytes(req.metal_vram_budget_gb,
								     hw.metal_working_set_bytes);
	const uint64_t hip_budget   = hw.hip_available
					      ? fit_resolve_hip_usable_bytes(req.hip_vram_budget_gb,
									     hw.hip_vram_total_bytes)
					      : 0u;
	const uint64_t cuda_budget =
		hw.cuda_available ? fit_resolve_cuda_usable_bytes(req.cuda_vram_budget_gb,
	                                                          hw.cuda_vram_total_bytes)
				  : 0u;
	const uint64_t avail_metal  = sat_sub(metal_budget, req.metal_locked_bytes);
	const uint64_t avail_hip    = sat_sub(hip_budget, req.hip_locked_bytes);
	const uint64_t avail_cuda = sat_sub(cuda_budget, req.cuda_locked_bytes);
	const uint64_t avail_hip_single = sat_sub(avail_hip, audio_vlm_auto_bytes);
	const uint64_t avail_metal_other = sat_sub(avail_metal, audio_vlm_auto_bytes);

	FitPlan plan;
	plan.metal_budget_bytes = metal_budget;
	plan.hip_budget_bytes   = hip_budget;
	plan.cuda_budget_bytes = cuda_budget;

	auto device_id_for = [&](GpuChoice g) -> std::string {
		switch (g) {
		case GpuChoice::Metal:
			return "metal";
		case GpuChoice::Hip:
			return resolved_hip_id;
		case GpuChoice::Cuda:
			return resolved_cuda_id;
		case GpuChoice::Cpu:
			return "cpu";
		}
		return "metal";
	};
	auto is_dual_mode = [](FitExecMode m) -> bool {
		return m == FitExecMode::LayerSplit || m == FitExecMode::ExpertSplit ||
		       m == FitExecMode::PrefillDecode || m == FitExecMode::PrefillAccel ||
		       m == FitExecMode::Speculative;
	};
	auto finish_plan = [&](FitPlan &p, bool explicit_mode) -> FitPlan {
		p.cuda_budget_bytes = cuda_budget;
		p.first_device_id = device_id_for(p.first_gpu);
		p.second_device_id = is_dual_mode(p.chosen_mode) ? device_id_for(p.second_gpu) : "";
		if (p.reason.empty())
			p.reason = build_success_reason(req.policy, explicit_mode, fp, p);
		return p;
	};
	auto fail = [&](const std::string &msg) {
		plan.fits   = false;
		plan.reason = msg;
		return plan;
	};
	if (preferred_missing) {
		return fail("preferred device '" + req.preferred_device_id +
		            "' is offline or unavailable");
	}
	if (!req.mode_explicit && preferred_cpu) {
		plan.fits = true;
		plan.chosen_mode = FitExecMode::SingleCpu;
		plan.first_gpu = GpuChoice::Cpu;
		plan.resolved_context_len = req.requested_context_len > 0u
		                                    ? req.requested_context_len
		                                    : effective_auto_cap(fp);
		plan.reason = "preferred device cpu: single-cpu";
		return finish_plan(plan, false);
	}
	const bool audio_or_tts_no_cuda =
		(fp.arch == ArchKind::Whisper || fp.arch == ArchKind::Parakeet ||
	         fp.arch == ArchKind::Qwen3Tts || fp.arch == ArchKind::Kokoro);

	const bool cache_ok = moe_cache_eligible(fp);
	const bool want_cached_first = cache_ok && moe_cache_explicit_request(req);

	if (req.mode_explicit) {
		if (req.explicit_mode == FitExecMode::SingleCpu) {
			plan.fits                 = true;
			plan.chosen_mode          = FitExecMode::SingleCpu;
			plan.first_gpu = GpuChoice::Cpu;
			plan.resolved_context_len = req.requested_context_len > 0u
							    ? req.requested_context_len
							    : effective_auto_cap(fp);
			plan.reason = "explicit: single-cpu";
			return finish_plan(plan, true);
		}
		if (req.explicit_mode == FitExecMode::SingleMetal) {
			if (!want_cached_first &&
			    try_single_device(fp, hw, req, FitExecMode::SingleMetal, avail_metal,
			                      metal_budget, hip_budget, plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok &&
			    try_single_device_cached(fp, hw, req, FitExecMode::SingleMetal,
			                             avail_metal, metal_budget, hip_budget, plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok) {
				return fail("explicit single-metal: " +
				            build_moe_cache_floor_diagnostic(fp, req, avail_metal,
				                                             0u, false));
			}
			return fail("explicit single-metal: model (" + fmt_gib(fp.total_weight_bytes) +
				    " weights + state) exceeds available Metal budget (" + fmt_gib(avail_metal) + ")");
		}
		if (req.explicit_mode == FitExecMode::SingleHip) {
			if (!hw.hip_available)
				return fail("explicit single-hip: R9700 / macrdnad unavailable");
			if (!want_cached_first &&
			    try_single_device(fp, hw, req, FitExecMode::SingleHip, avail_hip,
			                      metal_budget, hip_budget, plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok &&
			    try_single_device_cached(fp, hw, req, FitExecMode::SingleHip, avail_hip,
			                             metal_budget, hip_budget, plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok) {
				return fail("explicit single-hip: " +
				            build_moe_cache_floor_diagnostic(fp, req, 0u, avail_hip,
				                                             true));
			}
			return fail("explicit single-hip: model (" + fmt_gib(fp.total_weight_bytes) +
				    " weights + state) exceeds available R9700 budget (" + fmt_gib(avail_hip) + ")");
		}
		if (req.explicit_mode == FitExecMode::SingleCuda) {
			if (audio_or_tts_no_cuda) {
				const char *kind = "audio/TTS models";
				if (fp.arch == ArchKind::Whisper)
					kind = "Whisper speech-to-text models";
				else if (fp.arch == ArchKind::Parakeet)
					kind = "Parakeet speech-to-text models";
				else if (fp.arch == ArchKind::Qwen3Tts)
					kind = "Qwen3-TTS text-to-speech models";
				else if (fp.arch == ArchKind::Kokoro)
					kind = "Kokoro-82M text-to-speech models";
				return fail(std::string("explicit single-cuda: ") + kind +
				            " support only single-cpu, single-metal, and "
				            "single-hip");
			}
			if (!hw.cuda_available)
				return fail("explicit single-cuda: CUDA / macnv unavailable");
			if (!want_cached_first &&
			    try_single_device(fp, hw, req, FitExecMode::SingleCuda, avail_cuda,
			                      metal_budget, hip_budget, plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok &&
			    try_single_device_cached(fp, hw, req, FitExecMode::SingleCuda,
			                             avail_cuda, metal_budget, hip_budget, plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok) {
				return fail("explicit single-cuda: " +
				            build_moe_cache_floor_diagnostic(fp, req, 0u, 0u, false,
				                                             avail_cuda, true));
			}
			return fail("explicit single-cuda: model (" +
			            fmt_gib(fp.total_weight_bytes) +
			            " weights + state) exceeds available CUDA budget (" +
			            fmt_gib(avail_cuda) + ")");
		}
		if (fp.bidirectional || !arch_descriptor(fp.arch).supports_dual_gpu) {
			const char *kind = "bidirectional encoder models";
			const char *supported =
				"single-cpu, single-metal, single-hip, and single-cuda";
			if (fp.arch == ArchKind::Whisper) {
				kind = "Whisper speech-to-text models";
				supported = "single-cpu, single-metal, and single-hip";
			} else if (fp.arch == ArchKind::Parakeet) {
				kind = "Parakeet speech-to-text models";
				supported = "single-cpu, single-metal, and single-hip";
			} else if (fp.arch == ArchKind::Qwen3Tts) {
				kind = "Qwen3-TTS text-to-speech models";
				supported = "single-cpu, single-metal, and single-hip";
			} else if (fp.arch == ArchKind::Kokoro) {
				kind = "Kokoro-82M text-to-speech models";
				supported = "single-cpu, single-metal, and single-hip";
			}
			return fail(std::string("explicit ") +
			            fit_exec_mode_name(req.explicit_mode) + ": " + kind +
			            " support only " + supported);
		}
		auto dev_avail = [&](GpuChoice g) -> uint64_t {
			if (g == GpuChoice::Metal)
				return avail_metal;
			if (g == GpuChoice::Hip)
				return hw.hip_available ? avail_hip : 0u;
			if (g == GpuChoice::Cuda)
				return hw.cuda_available ? avail_cuda : 0u;
			return hw.host_ram_bytes > 0u ? hw.host_ram_bytes : (256ull * kGiB);
		};
		auto same_device_fits = [&](const FitPlan &p) -> bool {
			if (p.metal_bytes > 0u && p.metal_bytes > avail_metal)
				return false;
			if (p.hip_bytes > 0u && p.hip_bytes > avail_hip)
				return false;
			if (p.cuda_bytes > 0u && p.cuda_bytes > avail_cuda)
				return false;
			return true;
		};
		if (req.explicit_mode == FitExecMode::ExpertSplit) {
			const GpuChoice fg = req.has_first_gpu ? req.first_gpu : GpuChoice::Metal;
			const GpuChoice sg = req.has_second_gpu ? req.second_gpu : GpuChoice::Hip;
			if (fg == GpuChoice::Cuda || sg == GpuChoice::Cuda)
				return fail("CUDA backend supports single-cuda mode only; "
				            "expert-split is unsupported");
			if ((fg == GpuChoice::Hip || sg == GpuChoice::Hip) && !hw.hip_available)
				return fail("explicit expert-split: R9700 / macrdnad unavailable");
			if (!want_cached_first &&
			    try_expert_split(fp, hw, req, dev_avail(fg), dev_avail(sg), fg, sg,
			                     metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok &&
			    try_expert_split_cached(fp, hw, req, dev_avail(fg), dev_avail(sg), fg,
			                            sg, metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				return finish_plan(plan, true);
			}
			return fail(std::string("explicit expert-split: model does not fit ") +
				    fit_gpu_choice_name(fg) + " + " + fit_gpu_choice_name(sg));
		}
		if (req.explicit_mode == FitExecMode::LayerSplit) {
			const GpuChoice fg = req.has_first_gpu ? req.first_gpu : GpuChoice::Hip;
			const GpuChoice sg = req.has_second_gpu ? req.second_gpu : GpuChoice::Metal;
			if (fg == GpuChoice::Cuda || sg == GpuChoice::Cuda)
				return fail("CUDA backend supports single-cuda mode only; "
				            "layer-split is unsupported");
			if ((fg == GpuChoice::Hip || sg == GpuChoice::Hip) && !hw.hip_available)
				return fail("explicit layer-split: R9700 / macrdnad unavailable");
			if (!want_cached_first &&
			    try_layer_split(fp, hw, req, dev_avail(fg), dev_avail(sg), fg, sg,
			                    metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok &&
			    try_layer_split_cached(fp, hw, req, dev_avail(fg), dev_avail(sg), fg,
			                           sg, metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				return finish_plan(plan, true);
			}
			return fail(std::string("explicit layer-split: model does not fit ") +
				    fit_gpu_choice_name(fg) + " + " + fit_gpu_choice_name(sg));
		}
		if (req.explicit_mode == FitExecMode::PrefillAccel) {
			const GpuChoice fg = req.has_first_gpu ? req.first_gpu : GpuChoice::Hip;
			const GpuChoice sg = req.has_second_gpu ? req.second_gpu : GpuChoice::Metal;
			if (fg == GpuChoice::Cuda || sg == GpuChoice::Cuda)
				return fail("CUDA backend supports single-cuda mode only; "
				            "prefill-accel is unsupported");
			if ((fg == GpuChoice::Hip || sg == GpuChoice::Hip) && !hw.hip_available)
				return fail("explicit prefill-accel: R9700 / macrdnad unavailable");
			if (req.split_layer >= fp.n_layers)
				return fail(
					"explicit prefill-accel: split_layer must be < n_layers");
			bool decode_failed = false;
			if (try_prefill_accel(fp, hw, req, dev_avail(fg), dev_avail(sg), fg, sg,
			                      metal_budget, hip_budget, plan, &decode_failed,
			                      auto_reduced_kv_pool) &&
			    same_device_fits(plan)) {
				return finish_plan(plan, true);
			}
			if (fg == sg && decode_failed) {
				const char *budget_lbl =
					(fg == GpuChoice::Hip)
						? "HIP VRAM"
						: ((fg == GpuChoice::Metal) ? "Metal working-set"
				                                            : "host RAM");
				return fail(std::string("prefill-accel: full decode model already "
				                        "exhausts the shared ") +
				            budget_lbl + " budget");
			}
			return fail(std::string("explicit prefill-accel: full model must fit ") +
			            fit_gpu_choice_name(sg) + " and >= 1 prefill layer must fit " +
			            fit_gpu_choice_name(fg));
		}
		/*
		 * PrefillDecode, and Speculative across two GPUs with an unsized drafter: require the full model on both
		 * GPUs (conservative upper bound).
		 */
		const GpuChoice fg = req.has_first_gpu ? req.first_gpu : GpuChoice::Hip;
		const GpuChoice sg = req.has_second_gpu ? req.second_gpu : GpuChoice::Metal;
		if ((fg == GpuChoice::Cuda || sg == GpuChoice::Cuda) &&
		    !(req.explicit_mode == FitExecMode::Speculative && fg == GpuChoice::Cuda &&
		      sg == GpuChoice::Cuda && req.spec_cuda_supported)) {
			return fail(std::string("CUDA backend supports single-cuda (and same-GPU "
			                        "ngram/eagle3 speculative) only; ") +
			            fit_exec_mode_name(req.explicit_mode) + " is unsupported");
		}
		if ((fg == GpuChoice::Hip || sg == GpuChoice::Hip) && !hw.hip_available)
			return fail(std::string("explicit ") + fit_exec_mode_name(req.explicit_mode) +
				    ": R9700 / macrdnad unavailable");
		if ((fg == GpuChoice::Cuda || sg == GpuChoice::Cuda) && !hw.cuda_available)
			return fail(std::string("explicit ") +
			            fit_exec_mode_name(req.explicit_mode) +
			            ": CUDA / macnv unavailable");
		const auto mode_for = [](GpuChoice g) {
			if (g == GpuChoice::Hip)
				return FitExecMode::SingleHip;
			if (g == GpuChoice::Cuda)
				return FitExecMode::SingleCuda;
			if (g == GpuChoice::Metal)
				return FitExecMode::SingleMetal;
			return FitExecMode::SingleCpu;
		};
		/* Same-GPU speculative: one target copy plus the drafter (nothing extra for an embedded MTP block). */
		if (req.explicit_mode == FitExecMode::Speculative && fg == sg) {
			FitPlan p;
			const bool ok_spec =
				(!want_cached_first &&
			         try_single_device(fp, hw, req, mode_for(fg), dev_avail(fg),
			                           metal_budget, hip_budget, p,
			                           req.spec_draft_fixed_bytes,
			                           req.spec_draft_kv_bytes_per_token)) ||
				(cache_ok &&
			         try_single_device_cached(fp, hw, req, mode_for(fg), dev_avail(fg),
			                                  metal_budget, hip_budget, p,
			                                  req.spec_draft_fixed_bytes,
			                                  req.spec_draft_kv_bytes_per_token));
			if (!ok_spec)
				return fail(std::string("explicit speculative: target + drafter do not fit ") +
					    fit_gpu_choice_name(fg));
			plan                      = p;
			plan.chosen_mode          = req.explicit_mode;
			plan.first_gpu            = fg;
			plan.second_gpu           = sg;
			return finish_plan(plan, true);
		}
		/* Cross-GPU speculative: the target GPU holds the target alone, the draft GPU only the drafter. */
		if (req.explicit_mode == FitExecMode::Speculative && req.spec_draft_sized) {
			FitPlan p;
			const bool ok_target =
				(!want_cached_first &&
			         try_single_device(fp, hw, req, mode_for(fg), dev_avail(fg),
			                           metal_budget, hip_budget, p)) ||
				(cache_ok &&
			         try_single_device_cached(fp, hw, req, mode_for(fg), dev_avail(fg),
			                                  metal_budget, hip_budget, p));
			if (!ok_target)
				return fail(std::string("explicit speculative: target does not fit ") +
					    fit_gpu_choice_name(fg));
			uint32_t draft_ctx   = 0u;
			uint64_t draft_bytes = 0u;
			if (!size_context_for_headroom(
				    fp, req.requested_context_len, 1u, dev_avail(sg),
				    req.spec_draft_fixed_bytes, PartitionStateTerms{}, draft_ctx,
				    draft_bytes, req.spec_draft_kv_bytes_per_token, 0u,
				    req.spec_draft_kv_paged))
				return fail(std::string("explicit speculative: drafter does not fit ") +
					    fit_gpu_choice_name(sg));
			if (draft_ctx < p.resolved_context_len) {
				/* Auto context bounded by the draft GPU: size the target at the shared length. */
				FitRequest shared            = req;
				shared.requested_context_len = draft_ctx;
				const bool ok_shared =
					p.moe_cache_enabled
						? try_single_device_cached(
							  fp, hw, shared, mode_for(fg),
							  dev_avail(fg), metal_budget, hip_budget,
							  p)
						: try_single_device(fp, hw, shared, mode_for(fg),
				                                    dev_avail(fg), metal_budget,
				                                    hip_budget, p);
				if (!ok_shared)
					return fail(std::string("explicit speculative: target does not fit ") +
						    fit_gpu_choice_name(fg));
			} else if (p.resolved_context_len < draft_ctx) {
				const uint64_t draft_rows =
					req.spec_draft_kv_paged
						? fit_physical_kv_token_rows(p.resolved_context_len,
				                                             1u, 0u)
						: static_cast<uint64_t>(p.resolved_context_len);
				draft_bytes = req.spec_draft_fixed_bytes +
				              draft_rows * req.spec_draft_kv_bytes_per_token;
			}
			plan             = p;
			plan.chosen_mode = req.explicit_mode;
			plan.first_gpu   = fg;
			plan.second_gpu  = sg;
			if (sg == GpuChoice::Hip)
				plan.hip_bytes += draft_bytes;
			else if (sg == GpuChoice::Metal)
				plan.metal_bytes += draft_bytes;
			return finish_plan(plan, true);
		}
		FitPlan p1, p2;
		const FitExecMode m1 = mode_for(fg);
		const FitExecMode m2 = mode_for(sg);
		FitRequest req_first = req;
		if (req.explicit_mode == FitExecMode::PrefillDecode)
			req_first.max_batch_size = 1u;
		if (try_single_device(fp, hw, req_first, m1, dev_avail(fg), metal_budget,
		                      hip_budget, p1) &&
		    try_single_device(fp, hw, req, m2, dev_avail(sg), metal_budget, hip_budget,
		                      p2)) {
			plan                      = FitPlan{};
			plan.fits                 = true;
			plan.chosen_mode          = req.explicit_mode;
			plan.first_gpu            = fg;
			plan.second_gpu           = sg;
			plan.resolved_context_len = std::min(p1.resolved_context_len, p2.resolved_context_len);
			plan.hip_bytes            = p1.hip_bytes + p2.hip_bytes;
			plan.metal_bytes          = p1.metal_bytes + p2.metal_bytes;
			plan.metal_budget_bytes   = metal_budget;
			if (!same_device_fits(plan)) {
				return fail(std::string("explicit ") + fit_exec_mode_name(req.explicit_mode) +
					    ": combined footprint exceeds available " + fit_gpu_choice_name(fg) + " budget");
			}
			plan.hip_budget_bytes     = hip_budget;
			return finish_plan(plan, true);
		}
		return fail(std::string("explicit ") + fit_exec_mode_name(req.explicit_mode) +
			    ": full model does not fit both " + fit_gpu_choice_name(fg) + " and " +
			    fit_gpu_choice_name(sg));
	}

	auto try_dual = [&]() -> bool {
		if (!hw.hip_available || fp.bidirectional ||
		    !arch_descriptor(fp.arch).supports_dual_gpu)
			return false;

		if (fp.is_moe && fp.routed_expert_bytes > 0u &&
		    try_expert_split(fp, hw, req, avail_metal_other, avail_hip, GpuChoice::Metal,
		                     GpuChoice::Hip, metal_budget, hip_budget, plan))
			return true;
		return try_layer_split(fp, hw, req, avail_hip, avail_metal_other, GpuChoice::Hip,
		                       GpuChoice::Metal, metal_budget, hip_budget, plan);
	};
	const bool cuda_auto_ok = hw.cuda_available && !audio_or_tts_no_cuda;
	bool ok = false;
	if (!want_cached_first) {
		if (req.policy == AutoPolicy::PrefillFirst ||
		    (req.allow_auto_disagg && req.policy != AutoPolicy::MetalOnly &&
		     req.policy != AutoPolicy::CudaFirst)) {
			ok = try_auto_disagg(fp, hw, req, avail_metal_other, avail_hip,
			                     avail_hip_single, metal_budget, hip_budget, plan);
		}
		if (!ok) {
			switch (req.policy) {
			case AutoPolicy::MetalOnly:
				ok = try_single_device(fp, hw, req, FitExecMode::SingleMetal,
				                       avail_metal_other, metal_budget, hip_budget,
				                       plan);
				break;
			case AutoPolicy::CudaFirst:
				if (cuda_auto_ok)
					ok = try_single_device(fp, hw, req, FitExecMode::SingleCuda,
					                       avail_cuda, metal_budget, hip_budget,
					                       plan);
				if (!ok && req.allow_auto_disagg && hw.hip_available)
					ok = try_auto_disagg(fp, hw, req, avail_metal_other,
					                     avail_hip, avail_hip_single,
					                     metal_budget, hip_budget, plan);
				if (!ok && hw.hip_available)
					ok = try_single_device(fp, hw, req, FitExecMode::SingleHip,
					                       avail_hip_single, metal_budget,
					                       hip_budget, plan);
				if (!ok && hw.hip_available)
					ok = try_dual();
				if (!ok)
					ok = try_single_device(
						fp, hw, req, FitExecMode::SingleMetal,
						avail_metal_other, metal_budget, hip_budget, plan);
				break;
			case AutoPolicy::PrefillFirst:
			case AutoPolicy::HipFirst:
				if (hw.hip_available)
					ok = try_single_device(fp, hw, req, FitExecMode::SingleHip,
					                       avail_hip_single, metal_budget,
					                       hip_budget, plan);
				if (!ok && !hw.hip_available && cuda_auto_ok)
					ok = try_single_device(fp, hw, req, FitExecMode::SingleCuda,
					                       avail_cuda, metal_budget, hip_budget,
					                       plan);
				/*
				 * When another pinned model already occupies R9700 (hip_locked_bytes > 0), prefer a clean
				 * SingleMetal placement if the model fits Metal wholly rather than splitting a few layers
				 * onto the leftover R9700 sliver over TB5.
				 */
				if (!ok && req.hip_locked_bytes > 0u)
					ok = try_single_device(
						fp, hw, req, FitExecMode::SingleMetal,
						avail_metal_other, metal_budget, hip_budget, plan);
				if (!ok && hw.hip_available)
					ok = try_dual();
				if (!ok)
					ok = try_single_device(
						fp, hw, req, FitExecMode::SingleMetal,
						avail_metal_other, metal_budget, hip_budget, plan);
				break;
			case AutoPolicy::MetalFirst:
				ok = try_single_device(fp, hw, req, FitExecMode::SingleMetal,
				                       avail_metal_other, metal_budget, hip_budget,
				                       plan);
				if (!ok && hw.hip_available)
					ok = try_single_device(fp, hw, req, FitExecMode::SingleHip,
					                       avail_hip_single, metal_budget,
					                       hip_budget, plan);
				if (!ok && cuda_auto_ok)
					ok = try_single_device(fp, hw, req, FitExecMode::SingleCuda,
					                       avail_cuda, metal_budget, hip_budget,
					                       plan);
				if (!ok && hw.hip_available)
					ok = try_dual();
				break;
			case AutoPolicy::UnifiedFirst:
				if (hw.hip_available &&
				    fp.total_weight_bytes >= kUnifiedFirstMinWeights)
					ok = try_dual();
				if (!ok && hw.hip_available)
					ok = try_single_device(fp, hw, req, FitExecMode::SingleHip,
					                       avail_hip_single, metal_budget,
					                       hip_budget, plan);
				if (!ok && !hw.hip_available && cuda_auto_ok)
					ok = try_single_device(fp, hw, req, FitExecMode::SingleCuda,
					                       avail_cuda, metal_budget, hip_budget,
					                       plan);
				if (!ok)
					ok = try_single_device(
						fp, hw, req, FitExecMode::SingleMetal,
						avail_metal_other, metal_budget, hip_budget, plan);
				break;
			}
		}
	}

	if (!ok && cache_ok) {
		auto try_dual_cached = [&]() -> bool {
			if (!hw.hip_available)
				return false;
			if (try_expert_split_cached(fp, hw, req, avail_metal_other, avail_hip,
			                            GpuChoice::Metal, GpuChoice::Hip, metal_budget,
			                            hip_budget, plan))
				return true;
			return try_layer_split_cached(fp, hw, req, avail_hip, avail_metal_other,
			                              GpuChoice::Hip, GpuChoice::Metal,
			                              metal_budget, hip_budget, plan);
		};
		switch (req.policy) {
		case AutoPolicy::MetalOnly:
			ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleMetal,
			                              avail_metal_other, metal_budget, hip_budget,
			                              plan);
			break;
		case AutoPolicy::CudaFirst:
			if (cuda_auto_ok)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleCuda,
				                              avail_cuda, metal_budget, hip_budget,
				                              plan);
			if (!ok && hw.hip_available)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleHip,
				                              avail_hip_single, metal_budget,
				                              hip_budget, plan);
			if (!ok && hw.hip_available)
				ok = try_dual_cached();
			if (!ok)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleMetal,
				                              avail_metal_other, metal_budget,
				                              hip_budget, plan);
			break;
		case AutoPolicy::PrefillFirst:
		case AutoPolicy::HipFirst:
			if (hw.hip_available)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleHip,
				                              avail_hip_single, metal_budget,
				                              hip_budget, plan);
			if (!ok && !hw.hip_available && cuda_auto_ok)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleCuda,
				                              avail_cuda, metal_budget, hip_budget,
				                              plan);
			if (!ok && req.hip_locked_bytes > 0u)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleMetal,
				                              avail_metal_other, metal_budget,
				                              hip_budget, plan);
			if (!ok && hw.hip_available)
				ok = try_dual_cached();
			if (!ok)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleMetal,
				                              avail_metal_other, metal_budget,
				                              hip_budget, plan);
			break;
		case AutoPolicy::MetalFirst:
			ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleMetal,
			                              avail_metal_other, metal_budget, hip_budget,
			                              plan);
			if (!ok && hw.hip_available)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleHip,
				                              avail_hip_single, metal_budget,
				                              hip_budget, plan);
			if (!ok && cuda_auto_ok)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleCuda,
				                              avail_cuda, metal_budget, hip_budget,
				                              plan);
			if (!ok && hw.hip_available)
				ok = try_dual_cached();
			break;
		case AutoPolicy::UnifiedFirst:
			if (hw.hip_available && fp.total_weight_bytes >= kUnifiedFirstMinWeights)
				ok = try_dual_cached();
			if (!ok && hw.hip_available)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleHip,
				                              avail_hip_single, metal_budget,
				                              hip_budget, plan);
			if (!ok && !hw.hip_available && cuda_auto_ok)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleCuda,
				                              avail_cuda, metal_budget, hip_budget,
				                              plan);
			if (!ok)
				ok = try_single_device_cached(fp, hw, req, FitExecMode::SingleMetal,
				                              avail_metal_other, metal_budget,
				                              hip_budget, plan);
			break;
		}
	}

	if (ok) {
		finish_plan(plan, false);
		if (!preferred_metal && !hw.hip_available && !hw.cuda_available &&
		    req.policy != AutoPolicy::MetalOnly &&
		    plan.chosen_mode == FitExecMode::SingleMetal) {
			plan.reason += (req.policy == AutoPolicy::CudaFirst)
			                       ? " [no eGPU online]"
			                       : " [macrdnad offline]";
		}
		return plan;
	}

	if (cache_ok) {
		return fail(std::string(auto_policy_name(req.policy)) + ": " +
		            build_moe_cache_floor_diagnostic(fp, req, avail_metal, avail_hip,
		                                             hw.hip_available, avail_cuda,
		                                             cuda_auto_ok));
	}

	const uint32_t req_ctx = req.requested_context_len > 0u ? req.requested_context_len : kMinAutoContext;
	const uint32_t slots = std::max<uint32_t>(1u, req.max_batch_size);
	const uint64_t est_need =
		compute_exact_partition_bytes(fp, req, 0u, fp.n_layers, req_ctx, slots,
	                                      fp.total_weight_bytes, /*experts_only=*/false,
	                                      /*has_head=*/true) +
		audio_vlm_auto_bytes;
	std::ostringstream msg;
	msg << auto_policy_name(req.policy) << ": model needs ~" << fmt_gib(est_need) << " ("
	    << fmt_gib(fp.total_weight_bytes) << " weights";
	if (audio_vlm_auto_bytes > 0u)
		msg << " + " << fmt_gib(audio_vlm_auto_bytes) << " audio-VLM";
	msg << "), exceeding available Metal (" << fmt_gib(avail_metal) << ")";
	if (hw.hip_available && req.policy != AutoPolicy::MetalOnly)
		msg << " and R9700 (" << fmt_gib(avail_hip) << ")";
	if (cuda_auto_ok && req.policy != AutoPolicy::MetalOnly)
		msg << " and CUDA (" << fmt_gib(avail_cuda) << ")";
	return fail(msg.str());
}

namespace
{

FitPlan plan_model_fit_with_pool_mode(const ModelFootprint &fp, const HardwareProfile &hw,
                                      const FitRequest &req, bool auto_reduced_kv_pool)
{
	if (!fp.has_vision && !fp.has_audio_vlm)
		return plan_model_fit_text(fp, hw, req, 0u, auto_reduced_kv_pool);

	FitRequest r = req;
	uint64_t audio_vlm_auto_bytes = 0u;
	const ExecMode ref_mode = req.mode_explicit ? req.explicit_mode : FitExecMode::SingleMetal;

	if (fp.has_vision) {
		const VisionGpuChoice vt = resolve_vision_gpu(ref_mode, req.vision_gpu);
		if (vt == VisionGpuChoice::Hip)
			r.hip_locked_bytes += fp.vision_bytes;
		else if (vt == VisionGpuChoice::Metal)
			r.metal_locked_bytes += fp.vision_bytes;
	}
	if (fp.has_audio_vlm) {
		if (!req.mode_explicit && req.vision_gpu == VisionGpuChoice::Auto) {
			/* Auto audio-VLM routes to Hip only if SingleHip is chosen, else Metal. */
			audio_vlm_auto_bytes = fp.audio_vlm_bytes;
		} else {
			const VisionGpuChoice at = resolve_audio_vlm_gpu(ref_mode, req.vision_gpu);
			if (at == VisionGpuChoice::Hip)
				r.hip_locked_bytes += fp.audio_vlm_bytes;
			else if (at == VisionGpuChoice::Metal)
				r.metal_locked_bytes += fp.audio_vlm_bytes;
		}
	}

	FitPlan plan = plan_model_fit_text(fp, hw, r, audio_vlm_auto_bytes, auto_reduced_kv_pool);
	if (plan.fits) {
		if (fp.has_vision) {
			const VisionGpuChoice vt =
				resolve_vision_gpu(plan.chosen_mode, req.vision_gpu);
			if (vt == VisionGpuChoice::Hip)
				plan.hip_bytes += fp.vision_bytes;
			else if (vt == VisionGpuChoice::Metal)
				plan.metal_bytes += fp.vision_bytes;
		}
		if (fp.has_audio_vlm) {
			const VisionGpuChoice at =
				resolve_audio_vlm_gpu(plan.chosen_mode, req.vision_gpu);
			if (at == VisionGpuChoice::Hip)
				plan.hip_bytes += fp.audio_vlm_bytes;
			else if (at == VisionGpuChoice::Metal)
				plan.metal_bytes += fp.audio_vlm_bytes;
		}
	}
	return plan;
}

} /* namespace */

FitPlan plan_model_fit(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req)
{
	return plan_model_fit_with_pool_mode(fp, hw, req, /*auto_reduced_kv_pool=*/false);
}

int build_engine_fit_request(const EngineOptions &opts,
			     const ModelStore &store,
			     const ModelConfig &cfg,
			     FitRequest &out,
			     std::string *err)
{
	/* The option defaults DualGpuEngine::init applies before it plans. */
	EngineOptions o = opts;
	if (o.prefill_chunk == 0u)
		o.prefill_chunk = kDefaultPrefillChunk;
	if (o.draft_tokens == 0u)
		o.draft_tokens = 4u;

	out = FitRequest{};
	out.policy                = o.auto_policy;
	out.mode_explicit         = !o.auto_mode;
	out.explicit_mode = o.mode;
	out.requested_context_len = o.context_len;
	out.prefill_chunk = o.prefill_chunk;
	out.max_batch_size = std::clamp(o.max_batch_size, 1u, kMaxBatchSlots);
	out.matmul_path = o.matmul_path;
	out.kv_type_k             = o.kv_type_k;
	out.kv_type_v             = o.kv_type_v;
	out.kv_pool_tokens = o.kv_pool_tokens;
	out.kv_pool_grow = o.kv_pool_grow;
	out.hip_vram_budget_gb = o.hip_vram_budget_gb;
	out.cuda_vram_budget_gb = o.cuda_vram_budget_gb;
	out.metal_vram_budget_gb = o.metal_vram_budget_gb;
	out.vision_gpu = o.vision_gpu;
	out.calibrated_hip_split_ratio =
		o.calibrated.hip_active ? o.calibrated.hip_split_ratio : 0.0f;
	out.allow_auto_disagg = o.allow_auto_disagg;
	out.calibration = o.calibrated.fit_hint;
	out.moe_cache_gb = o.moe_cache_gb;
	out.moe_cache_slots = o.moe_cache_slots;
	out.moe_cold_tier = o.moe_cold_tier;
	if (o.auto_mode)
		return 0;

	GpuChoice first  = o.first_gpu;
	GpuChoice second = o.second_gpu;
	if (o.mode == ExecMode::PrefillDecode || o.mode == ExecMode::PrefillAccel) {
		first  = o.prefill_gpu;
		second = o.decode_gpu;
	} else if (o.mode == ExecMode::Speculative) {
		if (o.draft_mode == DraftMode::Ngram)
			o.draft_gpu = o.target_gpu;
		first  = o.target_gpu;
		second = o.draft_gpu;
	}
	out.has_first_gpu  = true;
	out.first_gpu = first;
	out.has_second_gpu = true;
	out.second_gpu = second;
	out.split_layer    = o.split_layer;
	out.expert_ratio   = o.expert_ratio;
	if (o.mode != ExecMode::Speculative)
		return 0;
	out.spec_cuda_supported =
		(o.draft_mode == DraftMode::Ngram || o.draft_mode == DraftMode::Eagle3);
	const int drc = describe_spec_drafter(o, &store, cfg, out, err);
	if (drc != 0)
		return drc;
	out.spec_verify_rows = spec_max_verify_rows(o);
	return 0;
}

FitPlan plan_live_explicit_fit(const ModelFootprint &fp, const HardwareProfile &hw,
                               const FitRequest &req, uint32_t *out_kv_pool_tokens)
{
	if (out_kv_pool_tokens)
		*out_kv_pool_tokens = req.kv_pool_tokens;
	FitPlan plan = plan_model_fit(fp, hw, req);
	if (plan.fits || !req.mode_explicit || req.kv_pool_tokens > 0u || req.max_batch_size <= 1u)
		return plan;
	if (req.explicit_mode != FitExecMode::LayerSplit &&
	    req.explicit_mode != FitExecMode::ExpertSplit &&
	    req.explicit_mode != FitExecMode::PrefillAccel)
		return plan;

	const uint32_t cap_ctx = effective_auto_cap(fp);
	const uint32_t eff_ctx = (req.requested_context_len > 0u)
	                                 ? ((fp.max_model_context > 0u &&
	                                     req.requested_context_len > fp.max_model_context)
	                                            ? fp.max_model_context
	                                            : req.requested_context_len)
	                                 : std::min(kMinAutoContext, cap_ctx);
	const uint64_t full_tokens =
		static_cast<uint64_t>(req.max_batch_size) * static_cast<uint64_t>(eff_ctx);
	const uint64_t floor_tokens =
		std::max<uint64_t>(eff_ctx, static_cast<uint64_t>(req.max_batch_size) * 256ull);
	const uint64_t aligned_floor =
		((floor_tokens + kKvBlockSize - 1ull) / kKvBlockSize) * kKvBlockSize;
	if (aligned_floor >= full_tokens || aligned_floor > UINT32_MAX)
		return plan;

	FitRequest reduced = req;
	reduced.kv_pool_tokens = static_cast<uint32_t>(aligned_floor);
	if (req.requested_context_len == 0u)
		reduced.requested_context_len = eff_ctx;
	FitPlan best_plan =
		plan_model_fit_with_pool_mode(fp, hw, reduced, /*auto_reduced_kv_pool=*/true);
	if (!best_plan.fits)
		return plan;

	if (req.explicit_mode == FitExecMode::LayerSplit ||
	    req.explicit_mode == FitExecMode::PrefillAccel) {
		if (reduced.split_layer == 0u && best_plan.split_layer > 0u)
			reduced.split_layer = best_plan.split_layer;
	} else if (req.explicit_mode == FitExecMode::ExpertSplit) {
		if (!(std::isfinite(reduced.expert_ratio) && reduced.expert_ratio > 0.0f) &&
		    best_plan.expert_ratio > 0.0f)
			reduced.expert_ratio = best_plan.expert_ratio;
	}

	uint32_t best_tokens = static_cast<uint32_t>(aligned_floor);
	uint64_t lo_blk = aligned_floor / kKvBlockSize;
	uint64_t hi_blk = (full_tokens - 1ull) / kKvBlockSize;
	while (lo_blk < hi_blk) {
		const uint64_t mid_blk = lo_blk + (hi_blk - lo_blk + 1ull) / 2ull;
		const uint64_t mid_toks = mid_blk * kKvBlockSize;
		if (mid_toks > UINT32_MAX) {
			hi_blk = mid_blk - 1ull;
			continue;
		}
		FitRequest probe = reduced;
		probe.kv_pool_tokens = static_cast<uint32_t>(mid_toks);
		const FitPlan p =
			plan_model_fit_with_pool_mode(fp, hw, probe, /*auto_reduced_kv_pool=*/true);
		if (p.fits) {
			best_plan = p;
			best_tokens = static_cast<uint32_t>(mid_toks);
			lo_blk = mid_blk;
		} else {
			hi_blk = mid_blk - 1ull;
		}
	}
	if (out_kv_pool_tokens)
		*out_kv_pool_tokens = best_tokens;
	return best_plan;
}

uint64_t fit_routed_expert_bytes_in_layers(const ModelFootprint &fp, uint32_t layer_start,
                                           uint32_t layer_end)
{
	return layer_routed_expert_bytes_range(fp, layer_start, layer_end);
}

uint64_t fit_replicated_latent_bytes_in_layers(const ModelFootprint &fp, uint32_t layer_start,
                                               uint32_t layer_end)
{
	if (fp.replicated_latent_bytes == 0u || layer_end <= layer_start || fp.n_layers == 0u)
		return 0u;
	if (layer_start == 0u && layer_end >= fp.n_layers)
		return fp.replicated_latent_bytes;
	if (fp.per_layer_replicated_latent_bytes.size() == fp.n_layers) {
		uint64_t sum = 0u;
		const uint32_t end = std::min(layer_end, fp.n_layers);
		for (uint32_t l = layer_start; l < end; ++l)
			sum += fp.per_layer_replicated_latent_bytes[l];
		return sum;
	}
	const uint32_t span = std::min(layer_end, fp.n_layers) - layer_start;
	return (fp.replicated_latent_bytes * static_cast<uint64_t>(span) + fp.n_layers - 1ull) /
	       fp.n_layers;
}

uint64_t fit_head_weight_bytes(const ModelFootprint &fp, bool has_embed)
{
	uint64_t bytes = fp.head_weight_bytes;
	if (!fp.has_output_weight && fp.has_state_cfg && fp.state_cfg.tied_embeddings && !has_embed)
		bytes += fp.token_embd_bytes;
	return bytes;
}

uint64_t fit_layer_weight_bytes(const ModelFootprint &fp, uint32_t layer_idx, GpuChoice gpu)
{
	if (layer_idx >= fp.per_layer_bytes.size())
		return 0u;
	return apply_signed_delta(fp.per_layer_bytes[layer_idx],
	                          mla_kvb_resident_delta(fp, layer_idx, layer_idx + 1u, gpu));
}

bool fit_request_needs_hip(const FitRequest &req)
{
	if (!req.preferred_device_id.empty()) {
		if (req.preferred_device_id == "metal" || req.preferred_device_id == "cpu" ||
		    req.preferred_device_id.rfind("cuda:", 0u) == 0u)
			return false;
	}
	if (!req.mode_explicit)
		return req.policy != AutoPolicy::MetalOnly;
	switch (req.explicit_mode) {
	case FitExecMode::SingleCpu:
	case FitExecMode::SingleMetal:
	case FitExecMode::SingleCuda:
		return false;
	case FitExecMode::SingleHip:
		return true;
	default:
		/* Dual-GPU modes: every planner default pairs a GPU with the R9700. */
		return !req.has_first_gpu || req.first_gpu == GpuChoice::Hip ||
		       !req.has_second_gpu || req.second_gpu == GpuChoice::Hip;
	}
}

bool fit_request_needs_cuda(const FitRequest &req)
{
	if (!req.preferred_device_id.empty()) {
		if (req.preferred_device_id == "metal" || req.preferred_device_id == "cpu" ||
		    req.preferred_device_id.rfind("hip:", 0u) == 0u)
			return false;
	}
	if (!req.mode_explicit)
		return req.policy != AutoPolicy::MetalOnly;
	switch (req.explicit_mode) {
	case FitExecMode::SingleCuda:
		return true;
	case FitExecMode::Speculative:
		return (req.has_first_gpu && req.first_gpu == GpuChoice::Cuda) ||
		       (req.has_second_gpu && req.second_gpu == GpuChoice::Cuda);
	default:
		return false;
	}
}

uint64_t estimate_dflash2_drafter_bytes(const DFlash2Config &d2_cfg,
					const ModelConfig &target_cfg,
					const EngineOptions &opts,
					const std::string &dflash2_dir)
{
	return estimate_dflash2_drafter_memory_bytes(
		d2_cfg, target_cfg, dflash2_dir, opts.prefill_chunk, spec_max_verify_rows(opts));
}

uint64_t estimate_eagle3_kv_bytes_per_token(const Eagle3Config &e3_cfg)
{
	return estimate_eagle3_kv_bytes_per_token_geom(e3_cfg);
}

uint64_t estimate_eagle3_drafter_bytes(const Eagle3Config &e3_cfg, const ModelConfig &target_cfg,
                                       const EngineOptions &opts, const std::string &eagle3_dir)
{
	return estimate_eagle3_drafter_memory_bytes(e3_cfg, target_cfg, eagle3_dir,
	                                            opts.context_len, opts.prefill_chunk,
	                                            opts.draft_tokens, spec_max_verify_rows(opts));
}

std::string format_fit_plan_json(const ModelFootprint &fp, const HardwareProfile &hw_in,
                                 const FitPlan &plan)
{
	HardwareProfile hw = hw_in;
	normalize_hardware_profile(hw);

	JsonValue root = JsonValue::make_object();
	root["fits"]                 = plan.fits;
	root["mode"]                 = fit_exec_mode_name(plan.chosen_mode);
	root["first_gpu"]            = fit_gpu_choice_name(plan.first_gpu);
	root["second_gpu"]           = fit_gpu_choice_name(plan.second_gpu);
	if (!plan.first_device_id.empty())
		root["first_device_id"] = plan.first_device_id;
	if (!plan.second_device_id.empty())
		root["second_device_id"] = plan.second_device_id;
	root["split_layer"]          = static_cast<int64_t>(plan.split_layer);
	root["expert_ratio"]         = static_cast<double>(plan.expert_ratio);
	root["resolved_context_len"] = static_cast<int64_t>(plan.resolved_context_len);
	root["metal_bytes"]          = static_cast<int64_t>(plan.metal_bytes);
	root["hip_bytes"]            = static_cast<int64_t>(plan.hip_bytes);
	root["cuda_bytes"] = static_cast<int64_t>(plan.cuda_bytes);
	root["metal_budget_bytes"]   = static_cast<int64_t>(plan.metal_budget_bytes);
	root["hip_budget_bytes"]     = static_cast<int64_t>(plan.hip_budget_bytes);
	root["cuda_budget_bytes"] = static_cast<int64_t>(plan.cuda_budget_bytes);
	root["moe_cache_enabled"] = plan.moe_cache_enabled;
	root["moe_cache_slots"] = static_cast<int64_t>(plan.moe_cache_slots);
	root["moe_cache_vram_bytes"] = static_cast<int64_t>(plan.moe_cache_vram_bytes);
	root["moe_cold_tier"] = moe_cold_tier_name(plan.moe_cold_tier);
	root["resolved_pd_min_prompt_tokens"] =
		static_cast<int64_t>(plan.resolved_pd_min_prompt_tokens);
	root["reason"] = plan.reason;

	JsonValue model = JsonValue::make_object();
	model["arch"]                     = fit_arch_name(fp.arch);
	model["task"] = model_task_name(fp.task);
	model["bidirectional"] = fp.bidirectional;
	model["weight_format"]            = fp.weight_format_label;
	model["is_moe"]                   = fp.is_moe;
	model["n_layers"]                 = static_cast<int64_t>(fp.n_layers);
	model["n_experts"]                = static_cast<int64_t>(fp.n_experts);
	model["n_experts_used"] = static_cast<int64_t>(fp.n_experts_used);
	model["moe_layer_count"] = static_cast<int64_t>(fp.moe_layer_count);
	model["max_model_context"]        = static_cast<int64_t>(fp.max_model_context);
	model["total_weight_bytes"]       = static_cast<int64_t>(fp.total_weight_bytes);
	model["shared_trunk_bytes"]       = static_cast<int64_t>(fp.shared_trunk_bytes);
	model["routed_expert_bytes"]      = static_cast<int64_t>(fp.routed_expert_bytes);
	model["kv_bytes_per_token"]       = static_cast<int64_t>(fp.kv_bytes_per_token);
	model["recurrent_state_per_slot"] = static_cast<int64_t>(fp.recurrent_state_per_slot);
	root["model"] = std::move(model);

	JsonValue hwo = JsonValue::make_object();
	hwo["host_ram_bytes"]          = static_cast<int64_t>(hw.host_ram_bytes);
	hwo["metal_working_set_bytes"] = static_cast<int64_t>(hw.metal_working_set_bytes);
	hwo["hip_available"]           = hw.hip_available;
	hwo["hip_vram_total_bytes"]    = static_cast<int64_t>(hw.hip_vram_total_bytes);
	hwo["hip_vram_free_bytes"]     = static_cast<int64_t>(hw.hip_vram_free_bytes);
	hwo["cuda_available"] = hw.cuda_available;
	hwo["cuda_vram_total_bytes"] = static_cast<int64_t>(hw.cuda_vram_total_bytes);
	hwo["cuda_vram_free_bytes"] = static_cast<int64_t>(hw.cuda_vram_free_bytes);
	JsonValue ext = JsonValue::make_array();
	for (const auto &g : hw.external_gpus) {
		JsonValue go = JsonValue::make_object();
		go["id"] = g.id;
		go["kind"] = fit_gpu_choice_name(g.kind);
		go["device_index"] = static_cast<int64_t>(g.device_index);
		go["name"] = g.name;
		go["online"] = g.online;
		go["vram_total_bytes"] = static_cast<int64_t>(g.vram_total_bytes);
		go["vram_free_bytes"] = static_cast<int64_t>(g.vram_free_bytes);
		ext.push_back(std::move(go));
	}
	hwo["external_gpus"] = std::move(ext);
	root["hardware"] = std::move(hwo);

	return json_stringify(root);
}

std::string format_fit_plan_text(const std::string &label, const ModelFootprint &fp,
                                 const HardwareProfile &hw_in, const FitPlan &plan)
{
	HardwareProfile hw = hw_in;
	normalize_hardware_profile(hw);

	std::ostringstream os;
	os << "Model:     " << label << "\n"
	   << "Arch:      " << fit_arch_name(fp.arch)
	   << " (" << fp.n_layers << " layers"
	   << (fp.is_moe ? (", MoE " + std::to_string(fp.n_experts) + " experts") : ", dense")
	   << ", max_ctx=" << fp.max_model_context << ")\n"
	   << "Format:    " << fp.weight_format_label << "\n"
	   << "Weights:   " << fmt_gib(fp.total_weight_bytes);
	if (fp.is_moe && fp.routed_expert_bytes > 0u) {
		os << " (trunk " << fmt_gib(fp.shared_trunk_bytes)
		   << ", routed experts " << fmt_gib(fp.routed_expert_bytes) << ")";
	}
	os << "\n"
	   << "Hardware:  Metal budget " << fmt_gib(plan.metal_budget_bytes) << " | R9700 "
	   << (hw.hip_available ? ("online, budget " + fmt_gib(plan.hip_budget_bytes)) : "offline");
	if (hw.cuda_available || plan.cuda_bytes > 0u) {
		os << " | CUDA "
		   << (hw.cuda_available ? ("online, budget " + fmt_gib(plan.cuda_budget_bytes))
		                         : "offline");
	}
	os << "\n"
	   << "Placement: " << (plan.fits ? "FITS" : "DOES NOT FIT");
	if (plan.fits) {
		os << " -> " << fit_exec_mode_name(plan.chosen_mode)
		   << " (ctx=" << plan.resolved_context_len
		   << ", Metal=" << fmt_gib(plan.metal_bytes)
		   << ", R9700=" << fmt_gib(plan.hip_bytes);
		if (plan.cuda_bytes > 0u)
			os << ", CUDA=" << fmt_gib(plan.cuda_bytes);
		if (plan.moe_cache_enabled) {
			os << ", moe_cache=" << plan.moe_cache_slots << "/" << fp.n_experts
			   << " slots [" << fmt_gib(plan.moe_cache_vram_bytes) << ", "
			   << moe_cold_tier_name(plan.moe_cold_tier) << "]";
		}
		os << ")";
	}
	os << "\n"
	   << "Reason:    " << plan.reason << "\n";
	return os.str();
}

} /* namespace cinder */
