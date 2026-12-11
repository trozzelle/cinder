/*
 * Cinder: engine/model_fit.cpp
 *
 * Pure zero-GPU model footprint inspection and hardware-aware placement planner.
 * Strictly format-agnostic per ADR 0002 (never references WeightFormat::*; accounts
 * multi-plane weights via TensorView::total_nbytes()).
 */
#include "model_fit.h"

#include "json.h"
#include "inkling2_model.h"
#include "mla_model.h"
#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <sys/sysctl.h>

namespace cinder {
namespace {

constexpr double   kHipAutoBudgetShare     = 0.875;
constexpr float    kHipFallbackBudgetGb    = 28.0f;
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

std::string fmt_gib(uint64_t bytes)
{
	char buf[48];
	const double gib = static_cast<double>(bytes) / static_cast<double>(kGiB);
	std::snprintf(buf, sizeof(buf), "%.2f GiB", gib);
	return buf;
}

bool is_routed_expert_tensor_name(std::string_view name)
{
	return name.find("ffn_gate_exps.") != std::string_view::npos ||
	       name.find("ffn_up_exps.") != std::string_view::npos ||
	       name.find("ffn_gate_up_exps.") != std::string_view::npos ||
	       name.find("ffn_down_exps.") != std::string_view::npos;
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

/* Estimate total KV + recurrent state bytes for `ctx_len` tokens and `slots` batch slots. */
uint64_t estimate_state_bytes(const ModelFootprint &fp, uint32_t ctx_len, uint32_t slots)
{
	const uint64_t eff_slots = std::max<uint64_t>(1ull, static_cast<uint64_t>(slots));
	const uint64_t kv_tokens = eff_slots * static_cast<uint64_t>(ctx_len);
	const uint64_t kv_bytes  = kv_tokens * fp.kv_bytes_per_token;
	const uint64_t rec_bytes = (eff_slots + 1ull) * fp.recurrent_state_per_slot;
	return kv_bytes + rec_bytes;
}

/* Resolve context length against remaining `headroom` for KV bytes given per-token KV cost. */
bool size_context_for_headroom(const ModelFootprint &fp,
			       uint32_t requested_ctx,
			       uint32_t slots,
			       uint64_t total_budget,
			       uint64_t fixed_non_kv_bytes,
			       uint64_t kv_bytes_per_token_on_device,
			       uint32_t &out_ctx,
			       uint64_t &out_total_bytes)
{
	if (fixed_non_kv_bytes > total_budget)
		return false;
	const uint64_t avail_for_kv = total_budget - fixed_non_kv_bytes;
	const uint64_t eff_slots    = std::max<uint64_t>(1ull, static_cast<uint64_t>(slots));
	const uint64_t per_ctx_tok  = eff_slots * kv_bytes_per_token_on_device;

	if (requested_ctx > 0u) {
		const uint32_t clamped = (fp.max_model_context > 0u && requested_ctx > fp.max_model_context)
						 ? fp.max_model_context
						 : requested_ctx;
		const uint64_t need_kv = static_cast<uint64_t>(clamped) * per_ctx_tok;
		if (need_kv > avail_for_kv)
			return false;
		out_ctx         = clamped;
		out_total_bytes = fixed_non_kv_bytes + need_kv;
		return true;
	}

	const uint32_t cap = effective_auto_cap(fp);
	if (per_ctx_tok == 0u) {
		out_ctx         = cap;
		out_total_bytes = fixed_non_kv_bytes;
		return true;
	}
	const uint64_t max_tok = avail_for_kv / per_ctx_tok;
	const uint32_t min_ctx = std::min(kMinAutoContext, cap);
	if (max_tok < min_ctx)
		return false;
	uint32_t chosen = static_cast<uint32_t>(std::min<uint64_t>(max_tok, cap));
	chosen = align_down_block(chosen);
	if (chosen < min_ctx)
		chosen = min_ctx;
	out_ctx         = chosen;
	out_total_bytes = fixed_non_kv_bytes + static_cast<uint64_t>(chosen) * per_ctx_tok;
	return true;
}

bool try_single_device(const ModelFootprint &fp,
		       const FitRequest &req,
		       FitExecMode mode,
		       uint64_t budget,
		       uint64_t metal_budget,
		       uint64_t hip_budget,
		       FitPlan &out,
		       uint64_t extra_fixed_bytes = 0u)
{
	if (budget == 0u)
		return false;
	const uint32_t slots = std::max<uint32_t>(1u, req.max_batch_size);
	const uint64_t fixed = fp.total_weight_bytes + extra_fixed_bytes +
			       (static_cast<uint64_t>(slots) + 1ull) * fp.recurrent_state_per_slot +
			       fp.runtime_overhead_bytes;
	uint32_t ctx = 0u;
	uint64_t total = 0u;
	if (!size_context_for_headroom(fp, req.requested_context_len, slots, budget, fixed,
				       fp.kv_bytes_per_token, ctx, total)) {
		return false;
	}

	out                      = FitPlan{};
	out.fits                 = true;
	out.chosen_mode          = mode;
	out.resolved_context_len = ctx;
	out.metal_budget_bytes   = metal_budget;
	out.hip_budget_bytes     = hip_budget;
	if (mode == FitExecMode::SingleHip) {
		out.first_gpu   = FitGpuChoice::Hip;
		out.second_gpu  = FitGpuChoice::Metal;
		out.hip_bytes   = total;
		out.metal_bytes = 0u;
	} else if (mode == FitExecMode::SingleMetal) {
		out.first_gpu   = FitGpuChoice::Metal;
		out.second_gpu  = FitGpuChoice::Hip;
		out.metal_bytes = total;
		out.hip_bytes   = 0u;
	} else {
		out.first_gpu   = FitGpuChoice::Cpu;
		out.second_gpu  = FitGpuChoice::Cpu;
		out.metal_bytes = 0u;
		out.hip_bytes   = 0u;
	}
	return true;
}

bool try_expert_split(const ModelFootprint &fp,
		      const FitRequest &req,
		      uint64_t avail_first,
		      uint64_t avail_second,
		      FitGpuChoice first_gpu,
		      FitGpuChoice second_gpu,
		      uint64_t metal_budget,
		      uint64_t hip_budget,
		      FitPlan &out)
{
	if (!fp.is_moe || fp.routed_expert_bytes == 0u || avail_first == 0u || avail_second == 0u)
		return false;
	if (fp.n_experts == 1u)
		return false;
	if (second_gpu == FitGpuChoice::Hip && avail_second < kMinHipSplitBudget)
		return false;
	const uint32_t slots = std::max<uint32_t>(1u, req.max_batch_size);
	const uint64_t second_overhead = std::min<uint64_t>(fp.runtime_overhead_bytes, 512ull * kMiB);
	if (avail_second <= second_overhead)
		return false;

	const uint64_t second_room = avail_second - second_overhead;
	double raw_ratio = 0.0;
	if (req.mode_explicit && std::isfinite(req.expert_ratio) && req.expert_ratio > 0.0f) {
		raw_ratio = std::clamp(static_cast<double>(req.expert_ratio), 0.0, 1.0);
	} else {
		raw_ratio = std::min(1.0, static_cast<double>(second_room) /
						  static_cast<double>(fp.routed_expert_bytes));
		if (raw_ratio < 0.10)
			return false;
	}

	/* Snap ratio to whole expert granularity matching DualGpuEngine::resolve_hip_experts (cap n_experts - 1). */
	const bool explicit_ratio = (req.mode_explicit && std::isfinite(req.expert_ratio) && req.expert_ratio > 0.0f);
	float ratio = static_cast<float>(raw_ratio);
	uint64_t second_exp_bytes = static_cast<uint64_t>(std::floor(raw_ratio * static_cast<double>(fp.routed_expert_bytes)));
	if (fp.n_experts >= 2u) {
		uint32_t sec_exps = 0u;
		if (explicit_ratio) {
			long rounded = std::lround(raw_ratio * static_cast<double>(fp.n_experts));
			sec_exps = static_cast<uint32_t>(std::clamp<long>(rounded, 1l, static_cast<long>(fp.n_experts - 1u)));
		} else {
			sec_exps = static_cast<uint32_t>(std::floor(raw_ratio * static_cast<double>(fp.n_experts)));
			if (sec_exps == 0u)
				return false;
			sec_exps = std::min(sec_exps, fp.n_experts - 1u);
		}
		ratio = static_cast<float>(sec_exps) / static_cast<float>(fp.n_experts);
		second_exp_bytes = (fp.routed_expert_bytes * static_cast<uint64_t>(sec_exps)) / fp.n_experts;
	}
	if (second_exp_bytes > second_room)
		return false;
	const uint64_t first_exp_bytes = sat_sub(fp.routed_expert_bytes, second_exp_bytes);
	const uint64_t first_fixed = fp.shared_trunk_bytes + first_exp_bytes +
				     (static_cast<uint64_t>(slots) + 1ull) * fp.recurrent_state_per_slot +
				     fp.runtime_overhead_bytes;
	uint32_t ctx = 0u;
	uint64_t first_total = 0u;
	if (!size_context_for_headroom(fp, req.requested_context_len, slots, avail_first, first_fixed,
				       fp.kv_bytes_per_token, ctx, first_total)) {
		return false;
	}

	out                      = FitPlan{};
	out.fits                 = true;
	out.chosen_mode          = FitExecMode::ExpertSplit;
	out.first_gpu            = first_gpu;
	out.second_gpu           = second_gpu;
	out.expert_ratio         = ratio;
	out.resolved_context_len = ctx;
	out.metal_bytes          = (first_gpu == FitGpuChoice::Metal ? first_total : 0u) +
				   (second_gpu == FitGpuChoice::Metal ? (second_exp_bytes + second_overhead) : 0u);
	out.hip_bytes            = (first_gpu == FitGpuChoice::Hip ? first_total : 0u) +
				   (second_gpu == FitGpuChoice::Hip ? (second_exp_bytes + second_overhead) : 0u);
	out.metal_budget_bytes   = metal_budget;
	out.hip_budget_bytes     = hip_budget;
	return true;
}

bool try_layer_split(const ModelFootprint &fp,
		     const FitRequest &req,
		     uint64_t avail_first,
		     uint64_t avail_second,
		     FitGpuChoice first_gpu,
		     FitGpuChoice second_gpu,
		     uint64_t metal_budget,
		     uint64_t hip_budget,
		     FitPlan &out)
{
	if (fp.n_layers < 2u || avail_first == 0u || avail_second == 0u)
		return false;
	if (first_gpu == FitGpuChoice::Hip && avail_first < kMinHipSplitBudget)
		return false;
	if (second_gpu == FitGpuChoice::Hip && avail_second < kMinHipSplitBudget)
		return false;
	const uint32_t slots = std::max<uint32_t>(1u, req.max_batch_size);
	const uint64_t per_dev_overhead = fp.runtime_overhead_bytes;
	const uint64_t sum_layers = [&]() {
		uint64_t s = 0u;
		for (uint64_t b : fp.per_layer_bytes)
			s += b;
		return s;
	}();
	const uint64_t non_layer_bytes = sat_sub(fp.total_weight_bytes, sum_layers);
	/* Split non-layer weights (embed on first GPU, head on second GPU). */
	const uint64_t embed_est = non_layer_bytes / 2u;
	const uint64_t head_est  = sat_sub(non_layer_bytes, embed_est);
	const uint64_t avg_layer = fp.n_layers > 0u ? (sum_layers / fp.n_layers) : 0u;

	const uint32_t fixed_split = (req.mode_explicit && req.split_layer > 0u) ? req.split_layer : 0u;
	if (fixed_split >= fp.n_layers)
		return false;

	uint32_t best_split  = 0u;
	uint32_t best_ctx    = 0u;
	uint64_t best_first  = 0u;
	uint64_t best_second = 0u;

	uint64_t prefix_w = 0u;
	for (uint32_t s = 1u; s < fp.n_layers; ++s) {
		const uint64_t lb = (s - 1u < fp.per_layer_bytes.size()) ? fp.per_layer_bytes[s - 1u] : avg_layer;
		prefix_w += lb;
		if (fixed_split > 0u && s != fixed_split)
			continue;
		const uint64_t suffix_w = sat_sub(sum_layers, prefix_w);

		const double frac_first  = static_cast<double>(s) / static_cast<double>(fp.n_layers);
		const double frac_second = 1.0 - frac_first;

		const uint64_t kv_per_tok_first  = static_cast<uint64_t>(std::ceil(static_cast<double>(fp.kv_bytes_per_token) * frac_first));
		const uint64_t kv_per_tok_second = static_cast<uint64_t>(std::ceil(static_cast<double>(fp.kv_bytes_per_token) * frac_second));
		const uint64_t rec_first   = static_cast<uint64_t>(std::ceil(static_cast<double>((slots + 1ull) * fp.recurrent_state_per_slot) * frac_first));
		const uint64_t rec_second  = static_cast<uint64_t>(std::ceil(static_cast<double>((slots + 1ull) * fp.recurrent_state_per_slot) * frac_second));

		const uint64_t fixed_first  = embed_est + prefix_w + rec_first + per_dev_overhead;
		const uint64_t fixed_second = head_est + suffix_w + rec_second + per_dev_overhead;

		uint32_t ctx_1 = 0u, ctx_2 = 0u;
		uint64_t tot_1 = 0u, tot_2 = 0u;
		if (!size_context_for_headroom(fp, req.requested_context_len, slots, avail_first, fixed_first,
					       kv_per_tok_first, ctx_1, tot_1))
			continue;
		if (!size_context_for_headroom(fp, req.requested_context_len, slots, avail_second, fixed_second,
					       kv_per_tok_second, ctx_2, tot_2))
			continue;

		const uint32_t ctx = std::min(ctx_1, ctx_2);
		const uint64_t eff_slots = std::max<uint64_t>(1ull, static_cast<uint64_t>(slots));
		const uint64_t adj_1 = fixed_first + static_cast<uint64_t>(ctx) * eff_slots * kv_per_tok_first;
		const uint64_t adj_2 = fixed_second + static_cast<uint64_t>(ctx) * eff_slots * kv_per_tok_second;

		/* Prefer the largest context, then maximize layers placed on the first GPU. */
		if (ctx > best_ctx || (ctx == best_ctx && s > best_split)) {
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
	out.metal_bytes          = (first_gpu == FitGpuChoice::Metal ? best_first : 0u) +
				   (second_gpu == FitGpuChoice::Metal ? best_second : 0u);
	out.hip_bytes            = (first_gpu == FitGpuChoice::Hip ? best_first : 0u) +
				   (second_gpu == FitGpuChoice::Hip ? best_second : 0u);
	out.metal_budget_bytes   = metal_budget;
	out.hip_budget_bytes     = hip_budget;
	return true;
}

const char *fit_gpu_display_name(FitGpuChoice g)
{
	switch (g) {
	case FitGpuChoice::Hip:   return "R9700";
	case FitGpuChoice::Metal: return "Metal";
	case FitGpuChoice::Cpu:   return "CPU";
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
	auto dev_bytes_str = [&](FitGpuChoice g) -> std::string {
		if (g == FitGpuChoice::Hip)
			return fmt_gib(p.hip_bytes);
		if (g == FitGpuChoice::Metal)
			return fmt_gib(p.metal_bytes);
		return "host RAM";
	};
	if (p.chosen_mode == FitExecMode::SingleHip) {
		os << " (R9700 " << fmt_gib(p.hip_bytes) << " / " << fmt_gib(p.hip_budget_bytes) << ")";
	} else if (p.chosen_mode == FitExecMode::SingleMetal) {
		os << " (Metal " << fmt_gib(p.metal_bytes) << " / " << fmt_gib(p.metal_budget_bytes) << ")";
	} else if (p.chosen_mode == FitExecMode::ExpertSplit) {
		char pct[16];
		std::snprintf(pct, sizeof(pct), "%.0f%%", p.expert_ratio * 100.0f);
		os << " (" << fit_gpu_display_name(p.first_gpu) << " trunk " << dev_bytes_str(p.first_gpu);
		if (p.first_gpu == FitGpuChoice::Metal)
			os << " / " << fmt_gib(p.metal_budget_bytes);
		else if (p.first_gpu == FitGpuChoice::Hip)
			os << " / " << fmt_gib(p.hip_budget_bytes);
		os << ", " << fit_gpu_display_name(p.second_gpu) << " " << pct << " experts " << dev_bytes_str(p.second_gpu);
		if (p.second_gpu == FitGpuChoice::Metal)
			os << " / " << fmt_gib(p.metal_budget_bytes);
		else if (p.second_gpu == FitGpuChoice::Hip)
			os << " / " << fmt_gib(p.hip_budget_bytes);
		os << ")";
	} else if (p.chosen_mode == FitExecMode::LayerSplit) {
		os << " (" << fit_gpu_display_name(p.first_gpu) << " layers 0.."
		   << (p.split_layer > 0u ? p.split_layer - 1u : 0u) << " " << dev_bytes_str(p.first_gpu)
		   << ", " << fit_gpu_display_name(p.second_gpu) << " layers " << p.split_layer << ".."
		   << (fp.n_layers > 0u ? fp.n_layers - 1u : 0u) << " " << dev_bytes_str(p.second_gpu) << ")";
	}
	return os.str();
}

} /* namespace */

bool parse_auto_policy(std::string_view s, AutoPolicy &out)
{
	if (s == "hip-first" || s == "egpu-first") {
		out = AutoPolicy::HipFirst;
		return true;
	}
	if (s == "metal-first") {
		out = AutoPolicy::MetalFirst;
		return true;
	}
	if (s == "unified-first") {
		out = AutoPolicy::UnifiedFirst;
		return true;
	}
	if (s == "metal-only") {
		out = AutoPolicy::MetalOnly;
		return true;
	}
	return false;
}

const char *auto_policy_name(AutoPolicy p)
{
	switch (p) {
	case AutoPolicy::HipFirst:     return "hip-first";
	case AutoPolicy::MetalFirst:   return "metal-first";
	case AutoPolicy::UnifiedFirst: return "unified-first";
	case AutoPolicy::MetalOnly:    return "metal-only";
	}
	return "hip-first";
}

const char *fit_exec_mode_name(FitExecMode m)
{
	switch (m) {
	case FitExecMode::SingleCpu:     return "single-cpu";
	case FitExecMode::SingleMetal:   return "single-metal";
	case FitExecMode::SingleHip:     return "single-hip";
	case FitExecMode::LayerSplit:    return "layer-split";
	case FitExecMode::Speculative:   return "speculative";
	case FitExecMode::PrefillDecode: return "prefill-decode";
	case FitExecMode::ExpertSplit:   return "expert-split";
	}
	return "unknown";
}

const char *fit_gpu_choice_name(FitGpuChoice g)
{
	switch (g) {
	case FitGpuChoice::Cpu:   return "cpu";
	case FitGpuChoice::Metal: return "metal";
	case FitGpuChoice::Hip:   return "hip";
	}
	return "metal";
}

const char *fit_arch_name(ArchKind a)
{
	switch (a) {
	case ArchKind::Llama:        return "llama";
	case ArchKind::Qwen2:        return "qwen2";
	case ArchKind::Qwen3:        return "qwen3";
	case ArchKind::Qwen35:       return "qwen35";
	case ArchKind::Qwen35Moe:    return "qwen35moe";
	case ArchKind::Qwen4Exp:     return "qwen4exp";
	case ArchKind::Inkling2Loop: return "inkling2_loop";
	case ArchKind::DeepSeekMla:  return "deepseek2";
	case ArchKind::Glm5Next:     return "glm5_next";
	}
	return "unknown";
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
	return hw;
}

int inspect_model_footprint_store(const ModelStore &store,
				  const ModelConfig &cfg,
				  KvCacheType kv_k,
				  KvCacheType kv_v,
				  ModelFootprint &out)
{
	out = ModelFootprint{};
	out.arch              = cfg.arch;
	out.is_moe            = cfg.n_experts > 0u;
	out.n_layers          = cfg.n_layers;
	out.n_experts         = cfg.n_experts;
	out.max_model_context = cfg.max_seq_len > 0u ? cfg.max_seq_len : 4096u;
	out.per_layer_bytes.assign(cfg.n_layers, 0u);

	uint64_t routed_bytes = 0u;
	uint64_t total_bytes  = 0u;
	std::map<std::string, uint64_t> format_bytes;

	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		const uint64_t tb = tv.total_nbytes();
		total_bytes += tb;
		const WeightBundle wb = weight_bundle_from_tensor_view(tv);
		const QuantCpuOps *ops = find_quant_cpu_ops(wb.format);
		if (ops && ops->name)
			format_bytes[ops->name] += tb;
		if (is_routed_expert_tensor_name(name))
			routed_bytes += tb;
		uint32_t layer_idx = 0u;
		if (parse_blk_layer_idx(name, cfg.n_layers, layer_idx))
			out.per_layer_bytes[layer_idx] += tb;
	});

	std::string dominant_fmt = "unknown";
	uint64_t dominant_bytes = 0u;
	for (const auto &kv : format_bytes) {
		if (kv.second > dominant_bytes) {
			dominant_bytes = kv.second;
			dominant_fmt   = kv.first;
		}
	}
	out.weight_format_label = std::move(dominant_fmt);
	out.total_weight_bytes  = total_bytes;
	out.routed_expert_bytes = routed_bytes;
	out.shared_trunk_bytes  = sat_sub(total_bytes, routed_bytes);

	/* Compute KV bytes/token and recurrent/fixed per-slot state bytes across all layers. */
	uint64_t kv_per_tok = 0u;
	uint64_t rec_per_slot = 0u;
	for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
		const LayerKind kind = cfg.layer_kind(l);
		if (cfg.is_inkling2()) {
			const uint32_t visits = inkling2_layer_visits(cfg.inkling2, l);
			const uint64_t row = static_cast<uint64_t>(cfg.n_kv_heads) *
					     (kv_row_bytes(kv_k, cfg.head_dim) + kv_row_bytes(kv_v, cfg.head_dim));
			if (inkling2_layer_uses_ring(cfg.inkling2, l)) {
				const uint32_t win = cfg.inkling2.sliding_window;
				const uint64_t ring_blocks = (static_cast<uint64_t>(win) + kKvBlockSize - 1ull) / kKvBlockSize + 1ull;
				rec_per_slot += static_cast<uint64_t>(visits) * ring_blocks * kKvBlockSize * row;
			} else {
				kv_per_tok += static_cast<uint64_t>(visits) * row;
			}
			if (cfg.inkling2.shortconv_kernel > 1u) {
				const uint64_t conv_b = static_cast<uint64_t>(inkling2_conv_channels(cfg)) *
							static_cast<uint64_t>(cfg.inkling2.shortconv_kernel - 1u) *
							sizeof(float);
				rec_per_slot += static_cast<uint64_t>(visits) * conv_b;
			}
		} else if (layer_kind_has_kv(kind)) {
			if (cfg.uses_mla()) {
				const uint32_t elems = static_cast<uint32_t>(mla_compressed_kv_row_elems(cfg.mla));
				kv_per_tok += kv_row_bytes(kv_k, elems);
			} else {
				kv_per_tok += static_cast<uint64_t>(cfg.n_kv_heads) *
					      (kv_row_bytes(kv_k, cfg.head_dim) + kv_row_bytes(kv_v, cfg.head_dim));
			}
			const uint32_t kpool = cfg.qsa_compress_ratio(l);
			if (kpool > 0u && cfg.indexer_head_dim > 0u) {
				const uint64_t idx_row = static_cast<uint64_t>(cfg.indexer_head_dim) * sizeof(float);
				kv_per_tok += idx_row + (idx_row + kpool - 1ull) / kpool;
				rec_per_slot += idx_row;
			}
			if (kind == LayerKind::DsaMla && cfg.glm5.dsa.head_dim > 0u) {
				const DsaIndexerParams &dp = cfg.glm5.dsa;
				const uint64_t idx_row = static_cast<uint64_t>(dp.head_dim) * sizeof(float);
				kv_per_tok += 2ull * idx_row;
				if (dp.kpool > 0u) {
					kv_per_tok += (idx_row + dp.kpool - 1ull) / dp.kpool;
					rec_per_slot += 2ull * idx_row;
				}
			}
		} else if (kind == LayerKind::KdaLinearAttention) {
			rec_per_slot += (static_cast<uint64_t>(cfg.glm5.kda.conv_state_elems()) +
					 static_cast<uint64_t>(cfg.glm5.kda.delta_state_elems())) * sizeof(float);
		} else {
			const uint64_t conv_hist = (cfg.ssm_conv_kernel > 1u)
							   ? static_cast<uint64_t>(cfg.ssm_conv_kernel - 1u)
							   : 0ull;
			const uint64_t conv_b = static_cast<uint64_t>(cfg.ssm_qkv_dim) * conv_hist * sizeof(float);
			const uint64_t s_b = static_cast<uint64_t>(cfg.ssm_val_heads) *
					     cfg.ssm_key_dim * cfg.ssm_val_dim * sizeof(float);
			rec_per_slot += conv_b + s_b;
		}
		if (cfg.is_ple_layer(l) && cfg.ple_conv_kernel > 1u) {
			const uint64_t dil = std::max<uint32_t>(1u, cfg.ple_ngram_size);
			const uint64_t hist_len = static_cast<uint64_t>(cfg.ple_conv_kernel - 1u) * dil;
			rec_per_slot += static_cast<uint64_t>(cfg.residual_dim()) * hist_len * sizeof(float);
		}
	}

	out.kv_bytes_per_token       = kv_per_tok;
	out.recurrent_state_per_slot = rec_per_slot;
	const uint64_t act_scratch   = static_cast<uint64_t>(std::max<uint32_t>(cfg.d_model, 1024u)) * 128ull * 64ull;
	out.runtime_overhead_bytes   = 512ull * kMiB + act_scratch;
	return 0;
}

int inspect_model_footprint(const std::string &model_path,
			    KvCacheType kv_k,
			    KvCacheType kv_v,
			    ModelFootprint &out,
			    std::string *err)
{
	std::unique_ptr<ModelStore> store;
	int rc = open_model_store(model_path, store, err, ModelStoreOpenMode::Metadata);
	if (rc != 0 || !store)
		return rc != 0 ? rc : -EIO;
	ModelConfig cfg;
	rc = store->parse_model_config(cfg, err);
	if (rc != 0)
		return rc;
	return inspect_model_footprint_store(*store, cfg, kv_k, kv_v, out);
}

FitPlan plan_model_fit(const ModelFootprint &fp,
		       const HardwareProfile &hw,
		       const FitRequest &req)
{
	const uint64_t metal_budget = fit_resolve_metal_budget_bytes(req.metal_vram_budget_gb,
								     hw.metal_working_set_bytes);
	const uint64_t hip_budget   = hw.hip_available
					      ? fit_resolve_hip_usable_bytes(req.hip_vram_budget_gb,
									     hw.hip_vram_total_bytes)
					      : 0u;
	const uint64_t avail_metal  = sat_sub(metal_budget, req.metal_locked_bytes);
	const uint64_t avail_hip    = sat_sub(hip_budget, req.hip_locked_bytes);

	FitPlan plan;
	plan.metal_budget_bytes = metal_budget;
	plan.hip_budget_bytes   = hip_budget;

	auto fail = [&](const std::string &msg) {
		plan.fits   = false;
		plan.reason = msg;
		return plan;
	};

	if (req.mode_explicit) {
		if (req.explicit_mode == FitExecMode::SingleCpu) {
			plan.fits                 = true;
			plan.chosen_mode          = FitExecMode::SingleCpu;
			plan.first_gpu            = FitGpuChoice::Cpu;
			plan.resolved_context_len = req.requested_context_len > 0u
							    ? req.requested_context_len
							    : effective_auto_cap(fp);
			plan.reason = "explicit: single-cpu";
			return plan;
		}
		if (req.explicit_mode == FitExecMode::SingleMetal) {
			if (try_single_device(fp, req, FitExecMode::SingleMetal, avail_metal,
					      metal_budget, hip_budget, plan)) {
				plan.reason = build_success_reason(req.policy, true, fp, plan);
				return plan;
			}
			return fail("explicit single-metal: model (" + fmt_gib(fp.total_weight_bytes) +
				    " weights + state) exceeds available Metal budget (" + fmt_gib(avail_metal) + ")");
		}
		if (req.explicit_mode == FitExecMode::SingleHip) {
			if (!hw.hip_available)
				return fail("explicit single-hip: R9700 / macrdnad unavailable");
			if (try_single_device(fp, req, FitExecMode::SingleHip, avail_hip,
					      metal_budget, hip_budget, plan)) {
				plan.reason = build_success_reason(req.policy, true, fp, plan);
				return plan;
			}
			return fail("explicit single-hip: model (" + fmt_gib(fp.total_weight_bytes) +
				    " weights + state) exceeds available R9700 budget (" + fmt_gib(avail_hip) + ")");
		}
		auto dev_avail = [&](FitGpuChoice g) -> uint64_t {
			if (g == FitGpuChoice::Metal)
				return avail_metal;
			if (g == FitGpuChoice::Hip)
				return hw.hip_available ? avail_hip : 0u;
			return hw.host_ram_bytes > 0u ? hw.host_ram_bytes : (256ull * kGiB);
		};
		auto same_device_fits = [&](const FitPlan &p) -> bool {
			if (p.metal_bytes > 0u && p.metal_bytes > avail_metal)
				return false;
			if (p.hip_bytes > 0u && p.hip_bytes > avail_hip)
				return false;
			return true;
		};
		if (req.explicit_mode == FitExecMode::ExpertSplit) {
			const FitGpuChoice fg = req.has_first_gpu ? req.first_gpu : FitGpuChoice::Metal;
			const FitGpuChoice sg = req.has_second_gpu ? req.second_gpu : FitGpuChoice::Hip;
			if ((fg == FitGpuChoice::Hip || sg == FitGpuChoice::Hip) && !hw.hip_available)
				return fail("explicit expert-split: R9700 / macrdnad unavailable");
			if (try_expert_split(fp, req, dev_avail(fg), dev_avail(sg), fg, sg,
					     metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				plan.reason = build_success_reason(req.policy, true, fp, plan);
				return plan;
			}
			return fail(std::string("explicit expert-split: model does not fit ") +
				    fit_gpu_choice_name(fg) + " + " + fit_gpu_choice_name(sg));
		}
		if (req.explicit_mode == FitExecMode::LayerSplit) {
			const FitGpuChoice fg = req.has_first_gpu ? req.first_gpu : FitGpuChoice::Hip;
			const FitGpuChoice sg = req.has_second_gpu ? req.second_gpu : FitGpuChoice::Metal;
			if ((fg == FitGpuChoice::Hip || sg == FitGpuChoice::Hip) && !hw.hip_available)
				return fail("explicit layer-split: R9700 / macrdnad unavailable");
			if (try_layer_split(fp, req, dev_avail(fg), dev_avail(sg), fg, sg,
					    metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				plan.reason = build_success_reason(req.policy, true, fp, plan);
				return plan;
			}
			return fail(std::string("explicit layer-split: model does not fit ") +
				    fit_gpu_choice_name(fg) + " + " + fit_gpu_choice_name(sg));
		}
		/* PrefillDecode / Speculative: require full model on both GPUs (conservative upper bound). */
		const FitGpuChoice fg = req.has_first_gpu ? req.first_gpu : FitGpuChoice::Hip;
		const FitGpuChoice sg = req.has_second_gpu ? req.second_gpu : FitGpuChoice::Metal;
		if ((fg == FitGpuChoice::Hip || sg == FitGpuChoice::Hip) && !hw.hip_available)
			return fail(std::string("explicit ") + fit_exec_mode_name(req.explicit_mode) +
				    ": R9700 / macrdnad unavailable");
		const auto mode_for = [](FitGpuChoice g) {
			return (g == FitGpuChoice::Hip) ? FitExecMode::SingleHip
			       : (g == FitGpuChoice::Metal ? FitExecMode::SingleMetal : FitExecMode::SingleCpu);
		};
		/* Same-GPU speculative (DFlash2, embedded MTP): one target copy plus the drafter extras. */
		if (req.explicit_mode == FitExecMode::Speculative && fg == sg) {
			FitPlan p;
			if (!try_single_device(fp, req, mode_for(fg), dev_avail(fg), metal_budget, hip_budget, p,
					       req.spec_draft_extra_bytes))
				return fail(std::string("explicit speculative: target + drafter do not fit ") +
					    fit_gpu_choice_name(fg));
			plan                      = p;
			plan.chosen_mode          = req.explicit_mode;
			plan.first_gpu            = fg;
			plan.second_gpu           = sg;
			plan.reason = build_success_reason(req.policy, true, fp, plan);
			return plan;
		}
		FitPlan p1, p2;
		const FitExecMode m1 = mode_for(fg);
		const FitExecMode m2 = mode_for(sg);
		if (try_single_device(fp, req, m1, dev_avail(fg), metal_budget, hip_budget, p1) &&
		    try_single_device(fp, req, m2, dev_avail(sg), metal_budget, hip_budget, p2)) {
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
			plan.reason = build_success_reason(req.policy, true, fp, plan);
			return plan;
		}
		return fail(std::string("explicit ") + fit_exec_mode_name(req.explicit_mode) +
			    ": full model does not fit both " + fit_gpu_choice_name(fg) + " and " +
			    fit_gpu_choice_name(sg));
	}

	auto try_dual = [&]() -> bool {
		if (!hw.hip_available)
			return false;
		if (fp.is_moe && fp.routed_expert_bytes > 0u &&
		    try_expert_split(fp, req, avail_metal, avail_hip, FitGpuChoice::Metal, FitGpuChoice::Hip,
				     metal_budget, hip_budget, plan))
			return true;
		return try_layer_split(fp, req, avail_hip, avail_metal, FitGpuChoice::Hip, FitGpuChoice::Metal,
				       metal_budget, hip_budget, plan);
	};
	bool ok = false;
	switch (req.policy) {
	case AutoPolicy::MetalOnly:
		ok = try_single_device(fp, req, FitExecMode::SingleMetal, avail_metal,
				       metal_budget, hip_budget, plan);
		break;
	case AutoPolicy::HipFirst:
		if (hw.hip_available)
			ok = try_single_device(fp, req, FitExecMode::SingleHip, avail_hip,
					       metal_budget, hip_budget, plan);
		/*
		 * When another pinned model already occupies R9700 (hip_locked_bytes > 0), prefer a clean
		 * SingleMetal placement if the model fits Metal wholly rather than splitting a few layers
		 * onto the leftover R9700 sliver over TB5.
		 */
		if (!ok && req.hip_locked_bytes > 0u)
			ok = try_single_device(fp, req, FitExecMode::SingleMetal, avail_metal,
					       metal_budget, hip_budget, plan);
		if (!ok && hw.hip_available)
			ok = try_dual();
		if (!ok)
			ok = try_single_device(fp, req, FitExecMode::SingleMetal, avail_metal,
					       metal_budget, hip_budget, plan);
		break;
	case AutoPolicy::MetalFirst:
		ok = try_single_device(fp, req, FitExecMode::SingleMetal, avail_metal,
				       metal_budget, hip_budget, plan);
		if (!ok && hw.hip_available)
			ok = try_single_device(fp, req, FitExecMode::SingleHip, avail_hip,
					       metal_budget, hip_budget, plan);
		if (!ok && hw.hip_available)
			ok = try_dual();
		break;
	case AutoPolicy::UnifiedFirst:
		if (hw.hip_available && fp.total_weight_bytes >= kUnifiedFirstMinWeights)
			ok = try_dual();
		if (!ok && hw.hip_available)
			ok = try_single_device(fp, req, FitExecMode::SingleHip, avail_hip,
					       metal_budget, hip_budget, plan);
		if (!ok)
			ok = try_single_device(fp, req, FitExecMode::SingleMetal, avail_metal,
					       metal_budget, hip_budget, plan);
		break;
	}

	if (ok) {
		plan.reason = build_success_reason(req.policy, false, fp, plan);
		if (!hw.hip_available && req.policy != AutoPolicy::MetalOnly &&
		    plan.chosen_mode == FitExecMode::SingleMetal) {
			plan.reason += " [macrdnad offline]";
		}
		return plan;
	}

	const uint32_t req_ctx = req.requested_context_len > 0u ? req.requested_context_len : kMinAutoContext;
	const uint64_t est_need = fp.total_weight_bytes +
				  estimate_state_bytes(fp, req_ctx, req.max_batch_size) +
				  fp.runtime_overhead_bytes;
	std::ostringstream msg;
	msg << auto_policy_name(req.policy) << ": model needs ~" << fmt_gib(est_need)
	    << " (" << fmt_gib(fp.total_weight_bytes) << " weights), exceeding available Metal ("
	    << fmt_gib(avail_metal) << ")";
	if (hw.hip_available && req.policy != AutoPolicy::MetalOnly)
		msg << " and R9700 (" << fmt_gib(avail_hip) << ")";
	return fail(msg.str());
}

std::string format_fit_plan_json(const ModelFootprint &fp,
				 const HardwareProfile &hw,
				 const FitPlan &plan)
{
	JsonValue root = JsonValue::make_object();
	root["fits"]                 = plan.fits;
	root["mode"]                 = fit_exec_mode_name(plan.chosen_mode);
	root["first_gpu"]            = fit_gpu_choice_name(plan.first_gpu);
	root["second_gpu"]           = fit_gpu_choice_name(plan.second_gpu);
	root["split_layer"]          = static_cast<int64_t>(plan.split_layer);
	root["expert_ratio"]         = static_cast<double>(plan.expert_ratio);
	root["resolved_context_len"] = static_cast<int64_t>(plan.resolved_context_len);
	root["metal_bytes"]          = static_cast<int64_t>(plan.metal_bytes);
	root["hip_bytes"]            = static_cast<int64_t>(plan.hip_bytes);
	root["metal_budget_bytes"]   = static_cast<int64_t>(plan.metal_budget_bytes);
	root["hip_budget_bytes"]     = static_cast<int64_t>(plan.hip_budget_bytes);
	root["reason"]               = plan.reason;

	JsonValue model = JsonValue::make_object();
	model["arch"]                     = fit_arch_name(fp.arch);
	model["weight_format"]            = fp.weight_format_label;
	model["is_moe"]                   = fp.is_moe;
	model["n_layers"]                 = static_cast<int64_t>(fp.n_layers);
	model["n_experts"]                = static_cast<int64_t>(fp.n_experts);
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
	root["hardware"] = std::move(hwo);

	return json_stringify(root);
}

std::string format_fit_plan_text(const std::string &label,
				 const ModelFootprint &fp,
				 const HardwareProfile &hw,
				 const FitPlan &plan)
{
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
	   << "Hardware:  Metal budget " << fmt_gib(plan.metal_budget_bytes)
	   << " | R9700 " << (hw.hip_available ? ("online, budget " + fmt_gib(plan.hip_budget_bytes)) : "offline")
	   << "\n"
	   << "Placement: " << (plan.fits ? "FITS" : "DOES NOT FIT");
	if (plan.fits) {
		os << " -> " << fit_exec_mode_name(plan.chosen_mode)
		   << " (ctx=" << plan.resolved_context_len
		   << ", Metal=" << fmt_gib(plan.metal_bytes)
		   << ", R9700=" << fmt_gib(plan.hip_bytes) << ")";
	}
	os << "\n"
	   << "Reason:    " << plan.reason << "\n";
	return os.str();
}

} /* namespace cinder */
