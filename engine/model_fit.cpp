/*
 * Cinder: engine/model_fit.cpp
 *
 * Pure zero-GPU model footprint inspection and hardware-aware placement planner.
 * Strictly format-agnostic per ADR 0002 (never references WeightFormat::*; accounts
 * multi-plane weights via TensorView::total_nbytes()).
 */
#include "model_fit.h"

#include "artifact_paths.h"
#include "dflash2_model.h"
#include "eagle3_model.h"
#include "encoder_model.h"
#include "json.h"
#include "inkling2_model.h"
#include "mla_model.h"
#include "quant_format.h"
#include "safetensors_hf.h"
#include "scheduler.h" /* EngineOptions and its inline helpers only */

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>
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

/*
 * Resolve context length against remaining `headroom` for KV bytes given per-token KV cost: `slots` slots of
 * `kv_bytes_per_token_on_device` plus `extra_kv_bytes_per_ctx_token` that does not scale with slots (a drafter).
 */
bool size_context_for_headroom(const ModelFootprint &fp,
			       uint32_t requested_ctx,
			       uint32_t slots,
			       uint64_t total_budget,
			       uint64_t fixed_non_kv_bytes,
			       uint64_t kv_bytes_per_token_on_device,
			       uint32_t &out_ctx,
			       uint64_t &out_total_bytes,
			       uint64_t extra_kv_bytes_per_ctx_token = 0u)
{
	if (fixed_non_kv_bytes > total_budget)
		return false;
	const uint64_t avail_for_kv = total_budget - fixed_non_kv_bytes;
	const uint64_t eff_slots    = std::max<uint64_t>(1ull, static_cast<uint64_t>(slots));
	const uint64_t per_ctx_tok  = eff_slots * kv_bytes_per_token_on_device + extra_kv_bytes_per_ctx_token;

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
		       uint64_t extra_fixed_bytes = 0u,
		       uint64_t extra_kv_bytes_per_token = 0u)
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
				       fp.kv_bytes_per_token, ctx, total, extra_kv_bytes_per_token)) {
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
		out.cuda_bytes = 0u;
	} else if (mode == FitExecMode::SingleCuda) {
		out.first_gpu = FitGpuChoice::Cuda;
		out.second_gpu = FitGpuChoice::Metal;
		out.cuda_bytes = total;
		out.hip_bytes = 0u;
		out.metal_bytes = 0u;
	} else if (mode == FitExecMode::SingleMetal) {
		out.first_gpu   = FitGpuChoice::Metal;
		out.second_gpu  = FitGpuChoice::Hip;
		out.metal_bytes = total;
		out.hip_bytes   = 0u;
		out.cuda_bytes = 0u;
	} else {
		out.first_gpu   = FitGpuChoice::Cpu;
		out.second_gpu  = FitGpuChoice::Cpu;
		out.metal_bytes = 0u;
		out.hip_bytes   = 0u;
		out.cuda_bytes = 0u;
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
		const bool is_metal_hip_pair =
			(first_gpu == FitGpuChoice::Hip && second_gpu == FitGpuChoice::Metal) ||
			(first_gpu == FitGpuChoice::Metal && second_gpu == FitGpuChoice::Hip);
		if (std::isfinite(req.calibrated_hip_split_ratio) &&
		    req.calibrated_hip_split_ratio > 0.0f && is_metal_hip_pair) {
			const double cal_hip = std::clamp(
				static_cast<double>(req.calibrated_hip_split_ratio), 0.15, 0.85);
			const double cal_worker =
				(second_gpu == FitGpuChoice::Hip) ? cal_hip : (1.0 - cal_hip);
			/* Never reduce worker offload below what first_gpu needs for trunk + states + target context KV. */
			const uint32_t target_ctx =
				(req.requested_context_len > 0u)
					? req.requested_context_len
					: std::min<uint32_t>(
						  std::max<uint32_t>(fp.max_model_context, 2048u),
						  32768u);
			const uint64_t kv_need = static_cast<uint64_t>(target_ctx) *
			                         static_cast<uint64_t>(slots) *
			                         fp.kv_bytes_per_token;
			const uint64_t first_non_exp = fp.shared_trunk_bytes +
			                               (static_cast<uint64_t>(slots) + 1ull) *
			                                       fp.recurrent_state_per_slot +
			                               fp.runtime_overhead_bytes + kv_need;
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
			const double desired = std::max(cal_worker, min_offload);
			raw_ratio = std::min(raw_ratio, desired);
		}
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

		/* Prefer the largest context; break ties by calibrated bandwidth share when available, else maximize first GPU layers. */
		bool better = (ctx > best_ctx);
		if (!better && ctx == best_ctx && best_split > 0u) {
			const bool is_metal_hip_pair = (first_gpu == FitGpuChoice::Hip &&
			                                second_gpu == FitGpuChoice::Metal) ||
			                               (first_gpu == FitGpuChoice::Metal &&
			                                second_gpu == FitGpuChoice::Hip);
			if (fixed_split == 0u && std::isfinite(req.calibrated_hip_split_ratio) &&
			    req.calibrated_hip_split_ratio > 0.0f && is_metal_hip_pair) {
				const double cal_hip = std::clamp(
					static_cast<double>(req.calibrated_hip_split_ratio), 0.15,
					0.85);
				const double target_first = (first_gpu == FitGpuChoice::Hip)
				                                    ? cal_hip
				                                    : (1.0 - cal_hip);
				const double cur_dist = std::fabs(frac_first - target_first);
				const double best_dist =
					std::fabs(static_cast<double>(best_split) /
				                          static_cast<double>(fp.n_layers) -
				                  target_first);
				better = (cur_dist + 1e-9 < best_dist);
			} else {
				better = (s > best_split);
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
	out.metal_bytes          = (first_gpu == FitGpuChoice::Metal ? best_first : 0u) +
				   (second_gpu == FitGpuChoice::Metal ? best_second : 0u);
	out.hip_bytes            = (first_gpu == FitGpuChoice::Hip ? best_first : 0u) +
				   (second_gpu == FitGpuChoice::Hip ? best_second : 0u);
	out.metal_budget_bytes   = metal_budget;
	out.hip_budget_bytes     = hip_budget;
	return true;
}

bool try_prefill_accel(const ModelFootprint &fp, const FitRequest &req, uint64_t avail_first,
                       uint64_t avail_second, FitGpuChoice first_gpu, FitGpuChoice second_gpu,
                       uint64_t metal_budget, uint64_t hip_budget, FitPlan &out)
{
	if (fp.n_layers < 2u || fp.arch == ArchKind::Inkling2Loop || fp.arch == ArchKind::Whisper ||
	    fp.arch == ArchKind::Parakeet || fp.arch == ArchKind::Qwen3Tts ||
	    fp.arch == ArchKind::Kokoro || fp.bidirectional || avail_first == 0u ||
	    avail_second == 0u)
		return false;
	const uint32_t fixed_split =
		(req.mode_explicit && req.split_layer > 0u) ? req.split_layer : 0u;
	if (fixed_split >= fp.n_layers)
		return false;

	const auto mode_for = [](FitGpuChoice g) {
		return (g == FitGpuChoice::Hip)
		               ? FitExecMode::SingleHip
		               : (g == FitGpuChoice::Metal ? FitExecMode::SingleMetal
		                                           : FitExecMode::SingleCpu);
	};

	/* Decode GPU (second_gpu) must hold the full model [0, n_layers) with full max_batch_size. */
	FitPlan p_dec;
	if (!try_single_device(fp, req, mode_for(second_gpu), avail_second, metal_budget,
	                       hip_budget, p_dec))
		return false;

	const uint64_t dec_used = (second_gpu == FitGpuChoice::Metal) ? p_dec.metal_bytes
	                          : (second_gpu == FitGpuChoice::Hip) ? p_dec.hip_bytes
	                                                              : 0u;
	const uint64_t avail_first_eff =
		(first_gpu == second_gpu &&
	         (first_gpu == FitGpuChoice::Metal || first_gpu == FitGpuChoice::Hip))
			? sat_sub(avail_first, dec_used)
			: avail_first;
	if (avail_first_eff == 0u)
		return false;

	const uint64_t per_dev_overhead = fp.runtime_overhead_bytes;
	const uint64_t sum_layers = [&]() {
		uint64_t s = 0u;
		for (uint64_t b : fp.per_layer_bytes)
			s += b;
		return s;
	}();
	const uint64_t non_layer_bytes = sat_sub(fp.total_weight_bytes, sum_layers);
	const uint64_t embed_est = non_layer_bytes / 2u;
	const uint64_t avg_layer = fp.n_layers > 0u ? (sum_layers / fp.n_layers) : 0u;

	uint32_t best_split = 0u;
	uint32_t best_ctx = 0u;
	uint64_t best_first = 0u;

	uint64_t prefix_w = 0u;
	for (uint32_t s = 1u; s < fp.n_layers; ++s) {
		const uint64_t lb = (s - 1u < fp.per_layer_bytes.size())
		                            ? fp.per_layer_bytes[s - 1u]
		                            : avg_layer;
		prefix_w += lb;
		if (fixed_split > 0u && s != fixed_split)
			continue;

		const double frac_first = static_cast<double>(s) / static_cast<double>(fp.n_layers);
		const uint64_t kv_per_tok_first = static_cast<uint64_t>(
			std::ceil(static_cast<double>(fp.kv_bytes_per_token) * frac_first));
		/* Prefill GPU always uses max_slots = 1 (+1 snapshot headroom slot matching try_single_device). */
		const uint64_t rec_first = static_cast<uint64_t>(std::ceil(
			static_cast<double>(2ull * fp.recurrent_state_per_slot) * frac_first));
		const uint64_t fixed_first = embed_est + prefix_w + rec_first + per_dev_overhead;

		uint32_t ctx_1 = 0u;
		uint64_t tot_1 = 0u;
		if (!size_context_for_headroom(fp, req.requested_context_len, /*slots=*/1u,
		                               avail_first_eff, fixed_first, kv_per_tok_first,
		                               ctx_1, tot_1))
			continue;

		const uint32_t ctx = std::min(ctx_1, p_dec.resolved_context_len);
		const uint64_t adj_1 = fixed_first + static_cast<uint64_t>(ctx) * kv_per_tok_first;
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
		if (!try_single_device(fp, shared, mode_for(second_gpu), avail_second, metal_budget,
		                       hip_budget, p_dec))
			return false;
	}

	out = FitPlan{};
	out.fits = true;
	out.chosen_mode = FitExecMode::PrefillAccel;
	out.first_gpu = first_gpu;
	out.second_gpu = second_gpu;
	out.split_layer = best_split;
	out.resolved_context_len = best_ctx;
	out.metal_bytes = (first_gpu == FitGpuChoice::Metal ? best_first : 0u) + p_dec.metal_bytes;
	out.hip_bytes = (first_gpu == FitGpuChoice::Hip ? best_first : 0u) + p_dec.hip_bytes;
	out.metal_budget_bytes = metal_budget;
	out.hip_budget_bytes = hip_budget;
	return true;
}

constexpr double kAutoDisaggMinComputeRatio = 1.15;

bool disagg_eligible(const ModelFootprint &fp)
{
	return fp.n_layers >= 2u && !fp.bidirectional && fp.arch != ArchKind::Inkling2Loop &&
	       fp.arch != ArchKind::Whisper && fp.arch != ArchKind::Parakeet &&
	       fp.arch != ArchKind::Qwen3Tts && fp.arch != ArchKind::Kokoro &&
	       fp.arch != ArchKind::OrpheusTts;
}

void resolve_disagg_roles(const FitRequest &req, FitGpuChoice &prefill_gpu,
                          FitGpuChoice &decode_gpu, bool &same_gpu_wins_both, bool &asymmetry_ok)
{
	if (req.calibration.valid && std::isfinite(req.calibration.metal_peak_gflops) &&
	    std::isfinite(req.calibration.hip_peak_gflops) &&
	    req.calibration.metal_peak_gflops > 0.0 && req.calibration.hip_peak_gflops > 0.0) {
		prefill_gpu = (req.calibration.hip_peak_gflops >= req.calibration.metal_peak_gflops)
		                      ? FitGpuChoice::Hip
		                      : FitGpuChoice::Metal;
		decode_gpu = (prefill_gpu == FitGpuChoice::Hip) ? FitGpuChoice::Metal
		                                                : FitGpuChoice::Hip;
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
			const FitGpuChoice bw_winner = (req.calibration.hip_vram_bw_gbps >
			                                req.calibration.metal_mem_bw_gbps)
			                                       ? FitGpuChoice::Hip
			                                       : FitGpuChoice::Metal;
			same_gpu_wins_both = (bw_winner == prefill_gpu);
		} else {
			same_gpu_wins_both = false;
		}
		return;
	}
	prefill_gpu = FitGpuChoice::Hip;
	decode_gpu = FitGpuChoice::Metal;
	same_gpu_wins_both = false;
	asymmetry_ok = true;
}

bool try_prefill_decode(const ModelFootprint &fp, const FitRequest &req, uint64_t avail_first,
                        uint64_t avail_second, FitGpuChoice first_gpu, FitGpuChoice second_gpu,
                        uint64_t metal_budget, uint64_t hip_budget, FitPlan &out)
{
	if (!disagg_eligible(fp) || first_gpu == second_gpu || avail_first == 0u ||
	    avail_second == 0u)
		return false;
	const auto mode_for = [](FitGpuChoice g) {
		return (g == FitGpuChoice::Hip)
		               ? FitExecMode::SingleHip
		               : (g == FitGpuChoice::Metal ? FitExecMode::SingleMetal
		                                           : FitExecMode::SingleCpu);
	};
	FitRequest req_first = req;
	req_first.max_batch_size = 1u;
	FitPlan p1, p2;
	if (!try_single_device(fp, req_first, mode_for(first_gpu), avail_first, metal_budget,
	                       hip_budget, p1) ||
	    !try_single_device(fp, req, mode_for(second_gpu), avail_second, metal_budget,
	                       hip_budget, p2))
		return false;

	const uint32_t shared_ctx = std::min(p1.resolved_context_len, p2.resolved_context_len);
	if (shared_ctx < p1.resolved_context_len) {
		req_first.requested_context_len = shared_ctx;
		if (!try_single_device(fp, req_first, mode_for(first_gpu), avail_first,
		                       metal_budget, hip_budget, p1))
			return false;
	}
	if (shared_ctx < p2.resolved_context_len) {
		FitRequest req_second = req;
		req_second.requested_context_len = shared_ctx;
		if (!try_single_device(fp, req_second, mode_for(second_gpu), avail_second,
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
                     uint64_t avail_metal, uint64_t avail_hip, uint64_t metal_budget,
                     uint64_t hip_budget, FitPlan &out)
{
	if (!hw.hip_available || !disagg_eligible(fp) || req.policy == AutoPolicy::MetalOnly)
		return false;

	FitGpuChoice prefill_gpu = FitGpuChoice::Hip;
	FitGpuChoice decode_gpu = FitGpuChoice::Metal;
	bool same_gpu_wins_both = false;
	bool asymmetry_ok = true;
	resolve_disagg_roles(req, prefill_gpu, decode_gpu, same_gpu_wins_both, asymmetry_ok);
	if (!asymmetry_ok)
		return false;

	auto dev_avail = [&](FitGpuChoice g) -> uint64_t {
		return (g == FitGpuChoice::Metal) ? avail_metal : avail_hip;
	};
	auto dev_mode = [](FitGpuChoice g) -> FitExecMode {
		return (g == FitGpuChoice::Metal) ? FitExecMode::SingleMetal
		                                  : FitExecMode::SingleHip;
	};
	const uint64_t avail_pre = dev_avail(prefill_gpu);
	const uint64_t avail_dec = dev_avail(decode_gpu);

	if (same_gpu_wins_both) {
		FitPlan single_check;
		const bool fits_prefill_solo =
			try_single_device(fp, req, dev_mode(prefill_gpu), avail_pre, metal_budget,
		                          hip_budget, single_check);
		if (fits_prefill_solo &&
		    (req.policy != AutoPolicy::PrefillFirst || req.max_batch_size <= 1u)) {
			return false;
		}
	}

	/*
	 * Always test PrefillDecode before PrefillAccel even when multi-slot fits_prefill_solo
	 * failed: PrefillDecode sizes prefill_gpu for 1 slot while decode_gpu holds max_batch_size.
	 */
	if (try_prefill_decode(fp, req, avail_pre, avail_dec, prefill_gpu, decode_gpu, metal_budget,
	                       hip_budget, out)) {
		if (req.calibration.valid && req.calibration.pd_min_prompt_tokens > 0u)
			out.resolved_pd_min_prompt_tokens = req.calibration.pd_min_prompt_tokens;
		return true;
	}
	FitPlan accel_plan;
	if (try_prefill_accel(fp, req, avail_pre, avail_dec, prefill_gpu, decode_gpu, metal_budget,
	                      hip_budget, accel_plan)) {
		/*
		 * Avoid paying TB5 boundary-hidden + KV transfer overhead for a trivial layer sliver
		 * when pinned reservations already occupy most of prefill_gpu.
		 */
		const uint64_t pre_locked = (prefill_gpu == FitGpuChoice::Hip)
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
	    fp.routed_expert_bytes == 0u || fp.bidirectional || fp.arch == ArchKind::Inkling2Loop ||
	    fp.arch == ArchKind::Glm5Next || fp.arch == ArchKind::Qwen4Exp ||
	    fp.arch == ArchKind::NemotronH || fp.arch == ArchKind::Whisper ||
	    fp.arch == ArchKind::Parakeet || fp.arch == ArchKind::Qwen3Tts ||
	    fp.arch == ArchKind::Kokoro || fp.arch == ArchKind::OrpheusTts)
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
bool solve_device_cache_slots(const ModelFootprint &fp, const FitRequest &req, uint64_t budget,
                              uint64_t non_exp_fixed, uint64_t kv_per_ctx_tok, uint32_t n_local,
                              uint64_t per_slot, uint32_t &out_slots)
{
	if (budget == 0u || n_local == 0u)
		return false;
	if (per_slot == 0u) {
		out_slots = n_local;
		return non_exp_fixed <= budget;
	}
	const uint32_t min_slots = resolve_moe_cache_floor(fp, req, n_local);
	const uint64_t cap_bytes = moe_cache_cap_bytes(req);

	const uint32_t cap_ctx = effective_auto_cap(fp);
	const uint32_t min_ctx = (req.requested_context_len > 0u)
	                                 ? ((fp.max_model_context > 0u &&
	                                     req.requested_context_len > fp.max_model_context)
	                                            ? fp.max_model_context
	                                            : req.requested_context_len)
	                                 : std::min(kMinAutoContext, cap_ctx);
	const uint64_t min_kv = static_cast<uint64_t>(min_ctx) * kv_per_ctx_tok;

	if (non_exp_fixed > budget || min_kv > budget - non_exp_fixed)
		return false;
	const uint64_t max_avail = budget - non_exp_fixed - min_kv;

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
	if (req.requested_context_len == 0u && kv_per_ctx_tok > 0u) {
		const uint32_t pref_ctx = std::min<uint32_t>(cap_ctx, 8192u);
		if (pref_ctx > min_ctx) {
			const uint64_t pref_kv = static_cast<uint64_t>(pref_ctx) * kv_per_ctx_tok;
			if (pref_kv <= budget - non_exp_fixed) {
				const uint64_t pref_avail =
					std::min(budget - non_exp_fixed - pref_kv, cap_bytes);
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

bool try_single_device_cached(const ModelFootprint &fp, const FitRequest &req, FitExecMode mode,
                              uint64_t budget, uint64_t metal_budget, uint64_t hip_budget,
                              FitPlan &out, uint64_t extra_fixed_bytes = 0u,
                              uint64_t extra_kv_bytes_per_token = 0u)
{
	if (!moe_cache_eligible(fp) || budget == 0u)
		return false;
	const uint32_t slots = std::max<uint32_t>(1u, req.max_batch_size);
	const uint64_t eff_slots = static_cast<uint64_t>(slots);
	const uint64_t non_exp_fixed = fp.shared_trunk_bytes + extra_fixed_bytes +
	                               (eff_slots + 1ull) * fp.recurrent_state_per_slot +
	                               fp.runtime_overhead_bytes;
	const uint64_t per_slot = per_slot_expert_bytes(fp.routed_expert_bytes, fp.n_experts);
	const uint64_t per_ctx_tok = eff_slots * fp.kv_bytes_per_token + extra_kv_bytes_per_token;

	uint32_t s = 0u;
	if (!solve_device_cache_slots(fp, req, budget, non_exp_fixed, per_ctx_tok, fp.n_experts,
	                              per_slot, s))
		return false;

	const bool cached = (s < fp.n_experts);
	const uint64_t exp_bytes =
		cached ? (static_cast<uint64_t>(s) * per_slot) : fp.routed_expert_bytes;
	uint32_t ctx = 0u;
	uint64_t total = 0u;
	if (!size_context_for_headroom(fp, req.requested_context_len, slots, budget,
	                               non_exp_fixed + exp_bytes, fp.kv_bytes_per_token, ctx, total,
	                               extra_kv_bytes_per_token))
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
		out.first_gpu = FitGpuChoice::Hip;
		out.second_gpu = FitGpuChoice::Metal;
		out.hip_bytes = total;
		out.metal_bytes = 0u;
		out.cuda_bytes = 0u;
	} else if (mode == FitExecMode::SingleCuda) {
		out.first_gpu = FitGpuChoice::Cuda;
		out.second_gpu = FitGpuChoice::Metal;
		out.cuda_bytes = total;
		out.hip_bytes = 0u;
		out.metal_bytes = 0u;
	} else if (mode == FitExecMode::SingleMetal) {
		out.first_gpu = FitGpuChoice::Metal;
		out.second_gpu = FitGpuChoice::Hip;
		out.metal_bytes = total;
		out.hip_bytes = 0u;
		out.cuda_bytes = 0u;
	} else {
		out.first_gpu = FitGpuChoice::Cpu;
		out.second_gpu = FitGpuChoice::Cpu;
		out.metal_bytes = 0u;
		out.hip_bytes = 0u;
		out.cuda_bytes = 0u;
	}
	return true;
}

bool try_expert_split_cached(const ModelFootprint &fp, const FitRequest &req, uint64_t avail_first,
                             uint64_t avail_second, FitGpuChoice first_gpu, FitGpuChoice second_gpu,
                             uint64_t metal_budget, uint64_t hip_budget, FitPlan &out)
{
	if (!moe_cache_eligible(fp) || avail_first == 0u || avail_second == 0u)
		return false;
	if (second_gpu == FitGpuChoice::Hip && avail_second < kMinHipSplitBudget)
		return false;

	const uint32_t slots = std::max<uint32_t>(1u, req.max_batch_size);
	const uint64_t eff_slots = static_cast<uint64_t>(slots);
	const uint64_t second_overhead =
		std::min<uint64_t>(fp.runtime_overhead_bytes, 512ull * kMiB);
	if (avail_second <= second_overhead)
		return false;

	const uint64_t first_non_exp = fp.shared_trunk_bytes +
	                               (eff_slots + 1ull) * fp.recurrent_state_per_slot +
	                               fp.runtime_overhead_bytes;
	const uint32_t min_ctx = (req.requested_context_len > 0u)
	                                 ? ((fp.max_model_context > 0u &&
	                                     req.requested_context_len > fp.max_model_context)
	                                            ? fp.max_model_context
	                                            : req.requested_context_len)
	                                 : std::min(kMinAutoContext, effective_auto_cap(fp));
	const uint64_t min_kv = static_cast<uint64_t>(min_ctx) * eff_slots * fp.kv_bytes_per_token;
	if (first_non_exp + min_kv >= avail_first)
		return false;

	const uint64_t first_room = avail_first - first_non_exp - min_kv;
	const uint64_t second_room = avail_second - second_overhead;

	uint32_t sec_exps = 0u;
	if (req.mode_explicit && std::isfinite(req.expert_ratio) && req.expert_ratio > 0.0f) {
		const double raw_ratio =
			std::clamp(static_cast<double>(req.expert_ratio), 0.0, 1.0);
		const long rounded = std::lround(raw_ratio * static_cast<double>(fp.n_experts));
		sec_exps = static_cast<uint32_t>(
			std::clamp<long>(rounded, 1l, static_cast<long>(fp.n_experts - 1u)));
	} else {
		const double frac = static_cast<double>(second_room) /
		                    static_cast<double>(first_room + second_room);
		const long rounded = std::lround(frac * static_cast<double>(fp.n_experts));
		sec_exps = static_cast<uint32_t>(
			std::clamp<long>(rounded, 1l, static_cast<long>(fp.n_experts - 1u)));
	}
	const uint32_t first_exps = fp.n_experts - sec_exps;
	const uint64_t per_slot = per_slot_expert_bytes(fp.routed_expert_bytes, fp.n_experts);

	uint32_t s_first = 0u, s_second = 0u;
	if (!solve_device_cache_slots(fp, req, avail_first, first_non_exp,
	                              eff_slots * fp.kv_bytes_per_token, first_exps, per_slot,
	                              s_first))
		return false;
	if (!solve_device_cache_slots(fp, req, avail_second, second_overhead, 0u, sec_exps,
	                              per_slot, s_second))
		return false;

	const uint32_t s_uniform = std::min(s_first, s_second);
	const uint32_t min_n_local = std::min(first_exps, sec_exps);
	const uint32_t min_slots = resolve_moe_cache_floor(fp, req, min_n_local);
	if (s_uniform == 0u || s_uniform < min_slots)
		return false;

	const bool first_cached = (s_uniform < first_exps);
	const bool second_cached = (s_uniform < sec_exps);
	const bool any_cached = first_cached || second_cached;
	const uint32_t first_res = first_cached ? s_uniform : first_exps;
	const uint32_t second_res = second_cached ? s_uniform : sec_exps;
	const uint64_t first_exp_bytes = static_cast<uint64_t>(first_res) * per_slot;
	const uint64_t second_exp_bytes = static_cast<uint64_t>(second_res) * per_slot;
	if (second_exp_bytes > second_room)
		return false;

	uint32_t ctx = 0u;
	uint64_t first_total = 0u;
	if (!size_context_for_headroom(fp, req.requested_context_len, slots, avail_first,
	                               first_non_exp + first_exp_bytes, fp.kv_bytes_per_token, ctx,
	                               first_total))
		return false;

	out = FitPlan{};
	out.fits = true;
	out.chosen_mode = FitExecMode::ExpertSplit;
	out.first_gpu = first_gpu;
	out.second_gpu = second_gpu;
	out.expert_ratio = static_cast<float>(sec_exps) / static_cast<float>(fp.n_experts);
	out.resolved_context_len = ctx;
	out.metal_bytes =
		(first_gpu == FitGpuChoice::Metal ? first_total : 0u) +
		(second_gpu == FitGpuChoice::Metal ? (second_exp_bytes + second_overhead) : 0u);
	out.hip_bytes =
		(first_gpu == FitGpuChoice::Hip ? first_total : 0u) +
		(second_gpu == FitGpuChoice::Hip ? (second_exp_bytes + second_overhead) : 0u);
	out.metal_budget_bytes = metal_budget;
	out.hip_budget_bytes = hip_budget;
	out.moe_cache_enabled = any_cached;
	out.moe_cache_slots = any_cached ? s_uniform : 0u;
	out.moe_cache_vram_bytes = any_cached ? (first_exp_bytes + second_exp_bytes) : 0u;
	out.moe_cold_tier = req.moe_cold_tier;
	return true;
}

bool try_layer_split_cached(const ModelFootprint &fp, const FitRequest &req, uint64_t avail_first,
                            uint64_t avail_second, FitGpuChoice first_gpu, FitGpuChoice second_gpu,
                            uint64_t metal_budget, uint64_t hip_budget, FitPlan &out)
{
	if (!moe_cache_eligible(fp) || fp.n_layers < 2u || avail_first == 0u || avail_second == 0u)
		return false;
	if (first_gpu == FitGpuChoice::Hip && avail_first < kMinHipSplitBudget)
		return false;
	if (second_gpu == FitGpuChoice::Hip && avail_second < kMinHipSplitBudget)
		return false;

	const uint32_t slots = std::max<uint32_t>(1u, req.max_batch_size);
	const uint64_t eff_slots = static_cast<uint64_t>(slots);
	const uint64_t per_dev_overhead = fp.runtime_overhead_bytes;
	const uint64_t sum_layers = [&]() {
		uint64_t s = 0u;
		for (uint64_t b : fp.per_layer_bytes)
			s += b;
		return s;
	}();
	const uint64_t non_layer_bytes = sat_sub(fp.total_weight_bytes, sum_layers);
	const uint64_t embed_est = non_layer_bytes / 2u;
	const uint64_t head_est = sat_sub(non_layer_bytes, embed_est);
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
		const uint64_t non_exp_layer_1 = sat_sub(prefix_w, routed_1);
		const uint64_t non_exp_layer_2 = sat_sub(suffix_w, routed_2);
		const uint64_t per_slot_1 = per_slot_expert_bytes(routed_1, fp.n_experts);
		const uint64_t per_slot_2 = per_slot_expert_bytes(routed_2, fp.n_experts);

		const double frac_first =
			static_cast<double>(split) / static_cast<double>(fp.n_layers);
		const double frac_second = 1.0 - frac_first;
		const uint64_t kv_per_tok_first = static_cast<uint64_t>(
			std::ceil(static_cast<double>(fp.kv_bytes_per_token) * frac_first));
		const uint64_t kv_per_tok_second = static_cast<uint64_t>(
			std::ceil(static_cast<double>(fp.kv_bytes_per_token) * frac_second));
		const uint64_t rec_first = static_cast<uint64_t>(std::ceil(
			static_cast<double>((eff_slots + 1ull) * fp.recurrent_state_per_slot) *
			frac_first));
		const uint64_t rec_second = static_cast<uint64_t>(std::ceil(
			static_cast<double>((eff_slots + 1ull) * fp.recurrent_state_per_slot) *
			frac_second));

		const uint64_t non_exp_1 =
			embed_est + non_exp_layer_1 + rec_first + per_dev_overhead;
		const uint64_t non_exp_2 =
			head_est + non_exp_layer_2 + rec_second + per_dev_overhead;

		uint32_t s1 = 0u, s2 = 0u;
		if (!solve_device_cache_slots(fp, req, avail_first, non_exp_1,
		                              eff_slots * kv_per_tok_first, fp.n_experts,
		                              per_slot_1, s1))
			continue;
		if (!solve_device_cache_slots(fp, req, avail_second, non_exp_2,
		                              eff_slots * kv_per_tok_second, fp.n_experts,
		                              per_slot_2, s2))
			continue;

		const uint32_t s_uniform = std::min(s1, s2);
		if (s_uniform < min_slots)
			continue;

		const bool cached = (s_uniform < fp.n_experts);
		const uint64_t exp_1 =
			cached ? (static_cast<uint64_t>(s_uniform) * per_slot_1) : routed_1;
		const uint64_t exp_2 =
			cached ? (static_cast<uint64_t>(s_uniform) * per_slot_2) : routed_2;

		uint32_t ctx_1 = 0u, ctx_2 = 0u;
		uint64_t tot_1 = 0u, tot_2 = 0u;
		if (!size_context_for_headroom(fp, req.requested_context_len, slots, avail_first,
		                               non_exp_1 + exp_1, kv_per_tok_first, ctx_1, tot_1))
			continue;
		if (!size_context_for_headroom(fp, req.requested_context_len, slots, avail_second,
		                               non_exp_2 + exp_2, kv_per_tok_second, ctx_2, tot_2))
			continue;

		const uint32_t ctx = std::min(ctx_1, ctx_2);
		const uint64_t adj_1 = non_exp_1 + exp_1 +
		                       static_cast<uint64_t>(ctx) * eff_slots * kv_per_tok_first;
		const uint64_t adj_2 = non_exp_2 + exp_2 +
		                       static_cast<uint64_t>(ctx) * eff_slots * kv_per_tok_second;

		/* Prefer highest cache slot count (best hit rate), then largest context, then split balance. */
		bool better = (best_split == 0u) || (s_uniform > best_s) ||
		              (s_uniform == best_s && ctx > best_ctx) ||
		              (s_uniform == best_s && ctx == best_ctx && split > best_split);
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
	out.metal_bytes = (first_gpu == FitGpuChoice::Metal ? best_first : 0u) +
	                  (second_gpu == FitGpuChoice::Metal ? best_second : 0u);
	out.hip_bytes = (first_gpu == FitGpuChoice::Hip ? best_first : 0u) +
	                (second_gpu == FitGpuChoice::Hip ? best_second : 0u);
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
	const uint64_t min_need =
		fp.shared_trunk_bytes + static_cast<uint64_t>(min_slots) * per_slot +
		estimate_state_bytes(fp, req_ctx, req.max_batch_size) + fp.runtime_overhead_bytes;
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

const char *fit_gpu_display_name(FitGpuChoice g)
{
	switch (g) {
	case FitGpuChoice::Hip:   return "R9700";
	case FitGpuChoice::Cuda:
		return "CUDA";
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
		if (g == FitGpuChoice::Cuda)
			return fmt_gib(p.cuda_bytes);
		if (g == FitGpuChoice::Metal)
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
	const uint64_t act_scratch = static_cast<uint64_t>(std::max<uint32_t>(cfg.d_model, 1024u)) * 128ull * 64ull;
	const uint64_t par_norm_scratch =
		cfg.parallel_attn_ffn
			? (static_cast<uint64_t>(std::max<uint32_t>(cfg.d_model, 1024u)) * 2048ull *
	                   sizeof(float))
			: 0ull;
	const uint64_t snac_scratch = (cfg.arch == ArchKind::OrpheusTts) ? (8ull * kMiB) : 0ull;
	return 512ull * kMiB + act_scratch + par_norm_scratch + snac_scratch;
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
void describe_mtp_drafter(const ModelStore &store, const ModelConfig &cfg, FitRequest &req)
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

	uint64_t kv_per_tok = cfg.uses_mla()
				      ? static_cast<uint64_t>(mla_compressed_kv_row_elems(cfg.mla)) * sizeof(uint16_t)
				      : 2ull * cfg.n_kv_heads * cfg.head_dim * sizeof(uint16_t);
	if (cfg.is_glm5() && cfg.glm5.dsa.head_dim > 0u) {
		const DsaIndexerParams &dp = cfg.glm5.dsa;
		const uint64_t idx_row = static_cast<uint64_t>(dp.head_dim) * sizeof(float);
		kv_per_tok += 2ull * idx_row;
		if (dp.kpool > 0u)
			kv_per_tok += (idx_row + dp.kpool - 1ull) / dp.kpool;
	}
	req.spec_draft_sized              = true;
	req.spec_draft_fixed_bytes        = weights + runtime_overhead_bytes(cfg);
	req.spec_draft_kv_bytes_per_token = kv_per_tok;
}

/* Size the drafter of an explicit Speculative launch `o` (already carrying init's defaults) into `req`. */
int describe_spec_drafter(EngineOptions &o, const ModelStore &store, const ModelConfig &cfg, FitRequest &req,
			  std::string *err)
{
	std::unique_ptr<ModelStore> draft_store;
	ModelConfig                 draft_cfg;
	switch (o.draft_mode) {
	case DraftMode::Ngram: {
		if (!o.draft_tokens_explicit)
			o.draft_tokens = 8u;
		req.spec_draft_sized       = true;
		req.spec_cuda_supported = true;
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
		req.spec_cuda_supported = true;
		req.spec_draft_fixed_bytes =
			estimate_eagle3_drafter_bytes(e3_cfg, cfg, o, o.eagle3_model_path);
		if (o.context_len == 0u)
			req.spec_draft_kv_bytes_per_token =
				estimate_eagle3_kv_bytes_per_token(e3_cfg);
		return 0;
	}
	case DraftMode::Mtp:
		if (o.mtp_model_path.empty()) {
			/* An embedded MTP block on the target GPU shares the target's weights (already in its footprint). */
			if (o.draft_gpu == o.target_gpu)
				req.spec_draft_sized = true;
			else
				describe_mtp_drafter(store, cfg, req);
			return 0;
		}
		if (int rc = open_drafter_store(o.mtp_model_path, "MTP model", draft_store, draft_cfg, err); rc != 0)
			return rc;
		describe_mtp_drafter(*draft_store, draft_cfg, req);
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
		ModelFootprint dfp;
		inspect_model_footprint_store(*draft_store, draft_cfg, quant_ok ? o.kv_type_k : KvCacheType::F16,
					      quant_ok ? o.kv_type_v : KvCacheType::F16, dfp, o.state_format);
		req.spec_draft_sized              = true;
		req.spec_draft_fixed_bytes        = dfp.total_weight_bytes + 2ull * dfp.recurrent_state_per_slot +
						    dfp.runtime_overhead_bytes;
		req.spec_draft_kv_bytes_per_token = dfp.kv_bytes_per_token;
		return 0;
	}
	}
	return 0;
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
	if (s == "prefill-first") {
		out = AutoPolicy::PrefillFirst;
		return true;
	}
	if (s == "cuda-first") {
		out = AutoPolicy::CudaFirst;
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
	case AutoPolicy::PrefillFirst:
		return "prefill-first";
	case AutoPolicy::CudaFirst:
		return "cuda-first";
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
	case FitExecMode::SingleCuda:
		return "single-cuda";
	case FitExecMode::PrefillAccel:
		return "prefill-accel";
	}
	return "unknown";
}

const char *fit_gpu_choice_name(FitGpuChoice g)
{
	switch (g) {
	case FitGpuChoice::Cpu:   return "cpu";
	case FitGpuChoice::Metal: return "metal";
	case FitGpuChoice::Hip:   return "hip";
	case FitGpuChoice::Cuda:
		return "cuda";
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
	case ArchKind::Mistral:
		return "mistral";
	case ArchKind::Gemma:
		return "gemma";
	case ArchKind::Bert:
		return "bert";
	case ArchKind::ModernBert:
		return "modernbert";
	case ArchKind::Gemma3:
		return "gemma3";
	case ArchKind::Phi3:
		return "phi3";
	case ArchKind::GptOss:
		return "gpt-oss";
	case ArchKind::Whisper:
		return "whisper";
	case ArchKind::Llama4:
		return "llama4";
	case ArchKind::Gemma4:
		return "gemma4";
	case ArchKind::Qwen3Tts:
		return "qwen3_tts";
	case ArchKind::MiniMaxM2:
		return "minimax_m2";
	case ArchKind::Cohere:
		return "cohere";
	case ArchKind::Kokoro:
		return "kokoro";
	case ArchKind::OrpheusTts:
		return "orpheus_tts";
	case ArchKind::Parakeet:
		return "parakeet";
	case ArchKind::NemotronH:
		return "nemotron_h";
	case ArchKind::Lfm2:
		return "lfm2";
	case ArchKind::GraniteHybrid:
		return "granitehybrid";
	case ArchKind::Bamba:
		return "bamba";
	case ArchKind::Gemma3n:
		return "gemma3n";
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

void normalize_hardware_profile(HardwareProfile &hw)
{
	if (hw.external_gpus.empty()) {
		if (hw.hip_available) {
			ExternalGpuInfo g;
			g.id = "hip:0";
			g.kind = FitGpuChoice::Hip;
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
			g.kind = FitGpuChoice::Cuda;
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
			g.id = std::string(g.kind == FitGpuChoice::Cuda ? "cuda:" : "hip:") +
			       std::to_string(g.device_index);
		}
		if (g.kind == FitGpuChoice::Hip)
			has_hip_entry = true;
		else if (g.kind == FitGpuChoice::Cuda)
			has_cuda_entry = true;
		if (!g.online)
			continue;
		if (g.kind == FitGpuChoice::Hip && !found_hip) {
			found_hip = true;
			hw.hip_available = true;
			hw.hip_vram_total_bytes = g.vram_total_bytes;
			hw.hip_vram_free_bytes = g.vram_free_bytes;
			hw.hip_dart_pool_bytes = g.dart_pool_bytes;
		} else if (g.kind == FitGpuChoice::Cuda && !found_cuda) {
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
		g.kind = FitGpuChoice::Hip;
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
		g.kind = FitGpuChoice::Cuda;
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

	const FitGpuChoice pref =
		(policy == AutoPolicy::CudaFirst) ? FitGpuChoice::Cuda : FitGpuChoice::Hip;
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

int probe_cuda_devices(std::vector<ExternalGpuInfo> &out, const std::string &cuda_lib_override)
{
	std::string lib_path = cuda_lib_override;
	if (lib_path.empty())
		lib_path = engine::resolve_env_cuda_lib();
	if (lib_path.empty()) {
		lib_path = engine::first_readable(
			engine::cuda_lib_candidates(engine::executable_dir()));
	}
	if (lib_path.empty()) {
		const char *macnv_home = std::getenv("MACNV_HOME");
		const char *home = std::getenv("HOME");
		lib_path = engine::first_readable(engine::macnv_cuda_lib_candidates(
			macnv_home ? macnv_home : "", home ? home : ""));
	}
	if (lib_path.empty())
		return -ENOENT;

	using CuInitFn = int (*)(unsigned int);
	using CuDeviceGetCountFn = int (*)(int *);
	using CuDeviceGetFn = int (*)(int *, int);
	using CuDeviceGetNameFn = int (*)(char *, int, int);
	using CuDeviceTotalMemFn = int (*)(size_t *, int);
	using CuPrimaryCtxRetainFn = int (*)(void **, int);
	using CuPrimaryCtxReleaseFn = int (*)(int);
	using CuCtxGetCurrentFn = int (*)(void **);
	using CuCtxSetCurrentFn = int (*)(void *);
	using CuMemGetInfoFn = int (*)(size_t *, size_t *);

	struct CachedCudaApi {
		void *dl = nullptr;
		CuInitFn cu_init = nullptr;
		CuDeviceGetCountFn cu_count = nullptr;
		CuDeviceGetFn cu_get = nullptr;
		CuDeviceGetNameFn cu_name = nullptr;
		CuDeviceTotalMemFn cu_total = nullptr;
		CuPrimaryCtxRetainFn cu_retain = nullptr;
		CuPrimaryCtxReleaseFn cu_release = nullptr;
		CuCtxGetCurrentFn cu_get_ctx = nullptr;
		CuCtxSetCurrentFn cu_set_ctx = nullptr;
		CuMemGetInfoFn cu_mem_info = nullptr;
	};

	static std::mutex probe_mu;
	static std::unordered_map<std::string, CachedCudaApi> api_cache;
	std::lock_guard<std::mutex> lk(probe_mu);

	CachedCudaApi api;
	auto it = api_cache.find(lib_path);
	if (it != api_cache.end()) {
		api = it->second;
	} else {
		void *dl = ::dlopen(lib_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
		if (!dl)
			return -ENOENT;
		api.dl = dl;
		api.cu_init = reinterpret_cast<CuInitFn>(::dlsym(dl, "cuInit"));
		api.cu_count =
			reinterpret_cast<CuDeviceGetCountFn>(::dlsym(dl, "cuDeviceGetCount"));
		api.cu_get = reinterpret_cast<CuDeviceGetFn>(::dlsym(dl, "cuDeviceGet"));
		if (!api.cu_init || !api.cu_count || !api.cu_get) {
			::dlclose(dl);
			return -ENOTSUP;
		}
		if (api.cu_init(0u) != 0) {
			::dlclose(dl);
			return -ENODEV;
		}
		/* Avoid dlclose() after cuInit(0) succeeded to prevent driver teardown races. */
		api.cu_name = reinterpret_cast<CuDeviceGetNameFn>(::dlsym(dl, "cuDeviceGetName"));
		api.cu_total =
			reinterpret_cast<CuDeviceTotalMemFn>(::dlsym(dl, "cuDeviceTotalMem_v2"));
		if (!api.cu_total)
			api.cu_total = reinterpret_cast<CuDeviceTotalMemFn>(
				::dlsym(dl, "cuDeviceTotalMem"));
		api.cu_retain = reinterpret_cast<CuPrimaryCtxRetainFn>(
			::dlsym(dl, "cuDevicePrimaryCtxRetain"));
		api.cu_release = reinterpret_cast<CuPrimaryCtxReleaseFn>(
			::dlsym(dl, "cuDevicePrimaryCtxRelease_v2"));
		if (!api.cu_release)
			api.cu_release = reinterpret_cast<CuPrimaryCtxReleaseFn>(
				::dlsym(dl, "cuDevicePrimaryCtxRelease"));
		api.cu_get_ctx =
			reinterpret_cast<CuCtxGetCurrentFn>(::dlsym(dl, "cuCtxGetCurrent"));
		api.cu_set_ctx =
			reinterpret_cast<CuCtxSetCurrentFn>(::dlsym(dl, "cuCtxSetCurrent"));
		api.cu_mem_info = reinterpret_cast<CuMemGetInfoFn>(::dlsym(dl, "cuMemGetInfo_v2"));
		if (!api.cu_mem_info)
			api.cu_mem_info =
				reinterpret_cast<CuMemGetInfoFn>(::dlsym(dl, "cuMemGetInfo"));
		api_cache.emplace(lib_path, api);
	}

	if (api.cu_init(0u) != 0)
		return -ENODEV;
	int count = 0;
	if (api.cu_count(&count) != 0 || count <= 0)
		return -ENODEV;

	void *prev_ctx = nullptr;
	const bool have_prev_ctx = api.cu_get_ctx && api.cu_get_ctx(&prev_ctx) == 0;

	const int capped = std::min(count, 16);
	int added = 0;
	for (int i = 0; i < capped; ++i) {
		int dev = 0;
		if (api.cu_get(&dev, i) != 0)
			continue;
		ExternalGpuInfo info;
		info.id = "cuda:" + std::to_string(i);
		info.kind = FitGpuChoice::Cuda;
		info.device_index = static_cast<uint32_t>(i);
		info.online = true;
		char name_buf[256] = {};
		if (api.cu_name &&
		    api.cu_name(name_buf, static_cast<int>(sizeof(name_buf)), dev) == 0 &&
		    name_buf[0] != '\0') {
			info.name = name_buf;
		} else {
			info.name = "CUDA GPU";
		}

		size_t free_b = 0u;
		size_t total_b = 0u;
		bool got_mem_info = false;
		if (api.cu_mem_info) {
			if (api.cu_retain && api.cu_set_ctx) {
				void *ctx = nullptr;
				if (api.cu_retain(&ctx, dev) == 0 && ctx) {
					if (api.cu_set_ctx(ctx) == 0 &&
					    api.cu_mem_info(&free_b, &total_b) == 0 &&
					    total_b > 0u) {
						got_mem_info = true;
					}
					(void)api.cu_set_ctx(have_prev_ctx ? prev_ctx : nullptr);
					if (api.cu_release)
						(void)api.cu_release(dev);
				}
			}
			if (!got_mem_info && api.cu_mem_info(&free_b, &total_b) == 0 &&
			    total_b > 0u)
				got_mem_info = true;
		}
		if (!got_mem_info && api.cu_total && api.cu_total(&total_b, dev) == 0 &&
		    total_b > 0u) {
			free_b = total_b;
		}
		info.vram_total_bytes = static_cast<uint64_t>(total_b);
		info.vram_free_bytes = static_cast<uint64_t>(free_b);
		out.push_back(std::move(info));
		++added;
	}
	return added > 0 ? 0 : -ENODEV;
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

	uint64_t routed_bytes = 0u;
	uint64_t total_bytes  = 0u;
	uint64_t vision_bytes = 0u;
	uint64_t audio_vlm_bytes = 0u;
	std::map<std::string, uint64_t> format_bytes;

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
		const WeightBundle wb = weight_bundle_from_tensor_view(tv);
		const QuantCpuOps *ops = find_quant_cpu_ops(wb.format);
		if (ops && ops->name)
			format_bytes[ops->name] += tv.total_nbytes();
		const bool is_routed = is_routed_expert_tensor_name(name);
		uint32_t layer_idx = 0u;
		if (parse_blk_layer_idx(name, cfg.n_layers, layer_idx)) {
			out.per_layer_bytes[layer_idx] += tb;
			if (is_routed) {
				/* Only trunk layers [0, n_layers) are split/cached; embedded MTP layers stay 100% resident. */
				routed_bytes += tb;
				out.per_layer_routed_expert_bytes[layer_idx] += tb;
			}
		}
	});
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
		out.vision_bytes += audio_vlm_bytes + 64ull * 1024ull * 1024ull;
		out.has_vision = true;
	}

	/* Compute KV bytes/token and recurrent/fixed per-slot state bytes across all layers. */
	uint64_t kv_per_tok = 0u;
	uint64_t rec_per_slot = 0u;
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
	for (uint32_t l = 0u;
	     !cfg.is_bidirectional() && !cfg.is_whisper() && !cfg.is_parakeet() &&
	     cfg.arch != ArchKind::Qwen3Tts && cfg.arch != ArchKind::Kokoro && l < cfg.n_layers;
	     ++l) {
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
			} else if (cfg.layer_owns_kv(l)) {
				const uint32_t l_nkvh = cfg.n_kv_heads_for_layer(l);
				const uint32_t l_hd = cfg.head_dim_for_layer(l);
				const uint64_t row =
					static_cast<uint64_t>(l_nkvh) *
					(kv_row_bytes(kv_k, l_hd) + kv_row_bytes(kv_v, l_hd));
				const uint32_t sw = cfg.layer_sliding_window(l);
				if (sw > 0u) {
					const uint64_t rblks = KvBlockPool::swa_ring_blocks_for(
						sw, out.max_model_context, 512u);
					rec_per_slot += rblks * kKvBlockSize * row;
				} else {
					kv_per_tok += row;
				}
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
			rec_per_slot += static_cast<uint64_t>(cfg.glm5.kda.conv_state_elems()) * sizeof(float) +
					static_cast<uint64_t>(recurrent_state_bytes(live_state_format,
										    cfg.glm5.kda.delta_state_elems()));
		} else if (kind == LayerKind::ShortConv) {
			const uint64_t sc_hist =
				(cfg.shortconv_l_cache > 1u)
					? static_cast<uint64_t>(cfg.shortconv_l_cache - 1u)
					: 0ull;
			rec_per_slot +=
				static_cast<uint64_t>(cfg.d_model) * sc_hist * sizeof(float);
		} else if (kind == LayerKind::LinearAttention || kind == LayerKind::Mamba2) {
			const uint64_t conv_hist = (cfg.ssm_conv_kernel > 1u)
							   ? static_cast<uint64_t>(cfg.ssm_conv_kernel - 1u)
							   : 0ull;
			const uint64_t conv_b = static_cast<uint64_t>(cfg.ssm_qkv_dim) * conv_hist * sizeof(float);
			const size_t   s_elems = static_cast<size_t>(cfg.ssm_val_heads) *
						 static_cast<size_t>(cfg.ssm_key_dim) *
						 static_cast<size_t>(cfg.ssm_val_dim);
			const uint64_t s_b = static_cast<uint64_t>(recurrent_state_bytes(live_state_format, s_elems));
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

int apply_mmproj_footprint(const std::string &mmproj_path, ModelFootprint &fp, std::string *err)
{
	if (mmproj_path.empty())
		return 0;
	uint64_t bytes = 0u;
	const int rc = inspect_mmproj_vision_bytes(mmproj_path, bytes, err);
	if (rc != 0)
		return rc;
	fp.vision_bytes = bytes;
	fp.has_vision   = true;
	return 0;
}

static FitPlan plan_model_fit_text(const ModelFootprint &fp, const HardwareProfile &hw_in,
                                   const FitRequest &req)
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
		if (g.kind == FitGpuChoice::Hip && !seen_hip_id) {
			resolved_hip_id = g.id;
			seen_hip_id = true;
		} else if (g.kind == FitGpuChoice::Cuda && !seen_cuda_id) {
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
			} else if (found->kind == FitGpuChoice::Hip) {
				hw.hip_available = true;
				hw.hip_vram_total_bytes = found->vram_total_bytes;
				hw.hip_vram_free_bytes = found->vram_free_bytes;
				hw.hip_dart_pool_bytes = found->dart_pool_bytes;
				resolved_hip_id = found->id;
				hw.cuda_available = false;
			} else if (found->kind == FitGpuChoice::Cuda) {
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

	FitPlan plan;
	plan.metal_budget_bytes = metal_budget;
	plan.hip_budget_bytes   = hip_budget;
	plan.cuda_budget_bytes = cuda_budget;

	auto device_id_for = [&](FitGpuChoice g) -> std::string {
		switch (g) {
		case FitGpuChoice::Metal:
			return "metal";
		case FitGpuChoice::Hip:
			return resolved_hip_id;
		case FitGpuChoice::Cuda:
			return resolved_cuda_id;
		case FitGpuChoice::Cpu:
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
		plan.first_gpu = FitGpuChoice::Cpu;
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
			plan.first_gpu            = FitGpuChoice::Cpu;
			plan.resolved_context_len = req.requested_context_len > 0u
							    ? req.requested_context_len
							    : effective_auto_cap(fp);
			plan.reason = "explicit: single-cpu";
			return finish_plan(plan, true);
		}
		if (req.explicit_mode == FitExecMode::SingleMetal) {
			if (!want_cached_first &&
			    try_single_device(fp, req, FitExecMode::SingleMetal, avail_metal,
			                      metal_budget, hip_budget, plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok &&
			    try_single_device_cached(fp, req, FitExecMode::SingleMetal, avail_metal,
			                             metal_budget, hip_budget, plan)) {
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
			    try_single_device(fp, req, FitExecMode::SingleHip, avail_hip,
			                      metal_budget, hip_budget, plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok &&
			    try_single_device_cached(fp, req, FitExecMode::SingleHip, avail_hip,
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
			    try_single_device(fp, req, FitExecMode::SingleCuda, avail_cuda,
			                      metal_budget, hip_budget, plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok &&
			    try_single_device_cached(fp, req, FitExecMode::SingleCuda, avail_cuda,
			                             metal_budget, hip_budget, plan)) {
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
		if (fp.bidirectional || audio_or_tts_no_cuda) {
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
		auto dev_avail = [&](FitGpuChoice g) -> uint64_t {
			if (g == FitGpuChoice::Metal)
				return avail_metal;
			if (g == FitGpuChoice::Hip)
				return hw.hip_available ? avail_hip : 0u;
			if (g == FitGpuChoice::Cuda)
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
			const FitGpuChoice fg = req.has_first_gpu ? req.first_gpu : FitGpuChoice::Metal;
			const FitGpuChoice sg = req.has_second_gpu ? req.second_gpu : FitGpuChoice::Hip;
			if (fg == FitGpuChoice::Cuda || sg == FitGpuChoice::Cuda)
				return fail("CUDA backend supports single-cuda mode only; "
				            "expert-split is unsupported");
			if ((fg == FitGpuChoice::Hip || sg == FitGpuChoice::Hip) && !hw.hip_available)
				return fail("explicit expert-split: R9700 / macrdnad unavailable");
			if (!want_cached_first &&
			    try_expert_split(fp, req, dev_avail(fg), dev_avail(sg), fg, sg,
			                     metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok &&
			    try_expert_split_cached(fp, req, dev_avail(fg), dev_avail(sg), fg, sg,
			                            metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				return finish_plan(plan, true);
			}
			return fail(std::string("explicit expert-split: model does not fit ") +
				    fit_gpu_choice_name(fg) + " + " + fit_gpu_choice_name(sg));
		}
		if (req.explicit_mode == FitExecMode::LayerSplit) {
			const FitGpuChoice fg = req.has_first_gpu ? req.first_gpu : FitGpuChoice::Hip;
			const FitGpuChoice sg = req.has_second_gpu ? req.second_gpu : FitGpuChoice::Metal;
			if (fg == FitGpuChoice::Cuda || sg == FitGpuChoice::Cuda)
				return fail("CUDA backend supports single-cuda mode only; "
				            "layer-split is unsupported");
			if ((fg == FitGpuChoice::Hip || sg == FitGpuChoice::Hip) && !hw.hip_available)
				return fail("explicit layer-split: R9700 / macrdnad unavailable");
			if (!want_cached_first &&
			    try_layer_split(fp, req, dev_avail(fg), dev_avail(sg), fg, sg,
			                    metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				return finish_plan(plan, true);
			}
			if (cache_ok &&
			    try_layer_split_cached(fp, req, dev_avail(fg), dev_avail(sg), fg, sg,
			                           metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				return finish_plan(plan, true);
			}
			return fail(std::string("explicit layer-split: model does not fit ") +
				    fit_gpu_choice_name(fg) + " + " + fit_gpu_choice_name(sg));
		}
		if (req.explicit_mode == FitExecMode::PrefillAccel) {
			const FitGpuChoice fg =
				req.has_first_gpu ? req.first_gpu : FitGpuChoice::Hip;
			const FitGpuChoice sg =
				req.has_second_gpu ? req.second_gpu : FitGpuChoice::Metal;
			if (fg == FitGpuChoice::Cuda || sg == FitGpuChoice::Cuda)
				return fail("CUDA backend supports single-cuda mode only; "
				            "prefill-accel is unsupported");
			if ((fg == FitGpuChoice::Hip || sg == FitGpuChoice::Hip) &&
			    !hw.hip_available)
				return fail("explicit prefill-accel: R9700 / macrdnad unavailable");
			if (req.split_layer >= fp.n_layers)
				return fail(
					"explicit prefill-accel: split_layer must be < n_layers");
			if (try_prefill_accel(fp, req, dev_avail(fg), dev_avail(sg), fg, sg,
			                      metal_budget, hip_budget, plan) &&
			    same_device_fits(plan)) {
				return finish_plan(plan, true);
			}
			return fail(std::string("explicit prefill-accel: full model must fit ") +
			            fit_gpu_choice_name(sg) + " and >= 1 prefill layer must fit " +
			            fit_gpu_choice_name(fg));
		}
		/*
		 * PrefillDecode, and Speculative across two GPUs with an unsized drafter: require the full model on both
		 * GPUs (conservative upper bound).
		 */
		const FitGpuChoice fg = req.has_first_gpu ? req.first_gpu : FitGpuChoice::Hip;
		const FitGpuChoice sg = req.has_second_gpu ? req.second_gpu : FitGpuChoice::Metal;
		if ((fg == FitGpuChoice::Cuda || sg == FitGpuChoice::Cuda) &&
		    !(req.explicit_mode == FitExecMode::Speculative && fg == FitGpuChoice::Cuda &&
		      sg == FitGpuChoice::Cuda && req.spec_cuda_supported)) {
			return fail(std::string("CUDA backend supports single-cuda (and same-GPU "
			                        "ngram/eagle3 speculative) only; ") +
			            fit_exec_mode_name(req.explicit_mode) + " is unsupported");
		}
		if ((fg == FitGpuChoice::Hip || sg == FitGpuChoice::Hip) && !hw.hip_available)
			return fail(std::string("explicit ") + fit_exec_mode_name(req.explicit_mode) +
				    ": R9700 / macrdnad unavailable");
		if ((fg == FitGpuChoice::Cuda || sg == FitGpuChoice::Cuda) && !hw.cuda_available)
			return fail(std::string("explicit ") +
			            fit_exec_mode_name(req.explicit_mode) +
			            ": CUDA / macnv unavailable");
		const auto mode_for = [](FitGpuChoice g) {
			if (g == FitGpuChoice::Hip)
				return FitExecMode::SingleHip;
			if (g == FitGpuChoice::Cuda)
				return FitExecMode::SingleCuda;
			if (g == FitGpuChoice::Metal)
				return FitExecMode::SingleMetal;
			return FitExecMode::SingleCpu;
		};
		/* Same-GPU speculative: one target copy plus the drafter (nothing extra for an embedded MTP block). */
		if (req.explicit_mode == FitExecMode::Speculative && fg == sg) {
			FitPlan p;
			const bool ok_spec =
				(!want_cached_first &&
			         try_single_device(fp, req, mode_for(fg), dev_avail(fg),
			                           metal_budget, hip_budget, p,
			                           req.spec_draft_fixed_bytes,
			                           req.spec_draft_kv_bytes_per_token)) ||
				(cache_ok &&
			         try_single_device_cached(fp, req, mode_for(fg), dev_avail(fg),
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
			         try_single_device(fp, req, mode_for(fg), dev_avail(fg),
			                           metal_budget, hip_budget, p)) ||
				(cache_ok &&
			         try_single_device_cached(fp, req, mode_for(fg), dev_avail(fg),
			                                  metal_budget, hip_budget, p));
			if (!ok_target)
				return fail(std::string("explicit speculative: target does not fit ") +
					    fit_gpu_choice_name(fg));
			uint32_t draft_ctx   = 0u;
			uint64_t draft_bytes = 0u;
			if (!size_context_for_headroom(fp, req.requested_context_len, 1u, dev_avail(sg),
						       req.spec_draft_fixed_bytes, 0u, draft_ctx, draft_bytes,
						       req.spec_draft_kv_bytes_per_token))
				return fail(std::string("explicit speculative: drafter does not fit ") +
					    fit_gpu_choice_name(sg));
			if (draft_ctx < p.resolved_context_len) {
				/* Auto context bounded by the draft GPU: size the target at the shared length. */
				FitRequest shared            = req;
				shared.requested_context_len = draft_ctx;
				const bool ok_shared =
					p.moe_cache_enabled
						? try_single_device_cached(
							  fp, shared, mode_for(fg), dev_avail(fg),
							  metal_budget, hip_budget, p)
						: try_single_device(fp, shared, mode_for(fg),
				                                    dev_avail(fg), metal_budget,
				                                    hip_budget, p);
				if (!ok_shared)
					return fail(std::string("explicit speculative: target does not fit ") +
						    fit_gpu_choice_name(fg));
			} else if (p.resolved_context_len < draft_ctx) {
				draft_bytes = req.spec_draft_fixed_bytes +
					      static_cast<uint64_t>(p.resolved_context_len) * req.spec_draft_kv_bytes_per_token;
			}
			plan             = p;
			plan.chosen_mode = req.explicit_mode;
			plan.first_gpu   = fg;
			plan.second_gpu  = sg;
			if (sg == FitGpuChoice::Hip)
				plan.hip_bytes += draft_bytes;
			else if (sg == FitGpuChoice::Metal)
				plan.metal_bytes += draft_bytes;
			return finish_plan(plan, true);
		}
		FitPlan p1, p2;
		const FitExecMode m1 = mode_for(fg);
		const FitExecMode m2 = mode_for(sg);
		FitRequest req_first = req;
		if (req.explicit_mode == FitExecMode::PrefillDecode)
			req_first.max_batch_size = 1u;
		if (try_single_device(fp, req_first, m1, dev_avail(fg), metal_budget, hip_budget,
		                      p1) &&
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
			return finish_plan(plan, true);
		}
		return fail(std::string("explicit ") + fit_exec_mode_name(req.explicit_mode) +
			    ": full model does not fit both " + fit_gpu_choice_name(fg) + " and " +
			    fit_gpu_choice_name(sg));
	}

	auto try_dual = [&]() -> bool {
		if (!hw.hip_available || fp.bidirectional || fp.arch == ArchKind::Whisper ||
		    fp.arch == ArchKind::Parakeet || fp.arch == ArchKind::Qwen3Tts ||
		    fp.arch == ArchKind::Kokoro)
			return false;

		if (fp.is_moe && fp.routed_expert_bytes > 0u &&
		    try_expert_split(fp, req, avail_metal, avail_hip, FitGpuChoice::Metal, FitGpuChoice::Hip,
				     metal_budget, hip_budget, plan))
			return true;
		return try_layer_split(fp, req, avail_hip, avail_metal, FitGpuChoice::Hip, FitGpuChoice::Metal,
				       metal_budget, hip_budget, plan);
	};
	const bool cuda_auto_ok = hw.cuda_available && !audio_or_tts_no_cuda;
	bool ok = false;
	if (!want_cached_first) {
		if (req.policy == AutoPolicy::PrefillFirst ||
		    (req.allow_auto_disagg && req.policy != AutoPolicy::MetalOnly &&
		     req.policy != AutoPolicy::CudaFirst)) {
			ok = try_auto_disagg(fp, hw, req, avail_metal, avail_hip, metal_budget,
			                     hip_budget, plan);
		}
		if (!ok) {
			switch (req.policy) {
			case AutoPolicy::MetalOnly:
				ok = try_single_device(fp, req, FitExecMode::SingleMetal,
				                       avail_metal, metal_budget, hip_budget, plan);
				break;
			case AutoPolicy::CudaFirst:
				if (cuda_auto_ok)
					ok = try_single_device(fp, req, FitExecMode::SingleCuda,
					                       avail_cuda, metal_budget, hip_budget,
					                       plan);
				if (!ok && req.allow_auto_disagg && hw.hip_available)
					ok = try_auto_disagg(fp, hw, req, avail_metal, avail_hip,
					                     metal_budget, hip_budget, plan);
				if (!ok && hw.hip_available)
					ok = try_single_device(fp, req, FitExecMode::SingleHip,
					                       avail_hip, metal_budget, hip_budget,
					                       plan);
				if (!ok && hw.hip_available)
					ok = try_dual();
				if (!ok)
					ok = try_single_device(fp, req, FitExecMode::SingleMetal,
					                       avail_metal, metal_budget,
					                       hip_budget, plan);
				break;
			case AutoPolicy::PrefillFirst:
			case AutoPolicy::HipFirst:
				if (hw.hip_available)
					ok = try_single_device(fp, req, FitExecMode::SingleHip,
					                       avail_hip, metal_budget, hip_budget,
					                       plan);
				if (!ok && !hw.hip_available && cuda_auto_ok)
					ok = try_single_device(fp, req, FitExecMode::SingleCuda,
					                       avail_cuda, metal_budget, hip_budget,
					                       plan);
				/*
				 * When another pinned model already occupies R9700 (hip_locked_bytes > 0), prefer a clean
				 * SingleMetal placement if the model fits Metal wholly rather than splitting a few layers
				 * onto the leftover R9700 sliver over TB5.
				 */
				if (!ok && req.hip_locked_bytes > 0u)
					ok = try_single_device(fp, req, FitExecMode::SingleMetal,
					                       avail_metal, metal_budget,
					                       hip_budget, plan);
				if (!ok && hw.hip_available)
					ok = try_dual();
				if (!ok)
					ok = try_single_device(fp, req, FitExecMode::SingleMetal,
					                       avail_metal, metal_budget,
					                       hip_budget, plan);
				break;
			case AutoPolicy::MetalFirst:
				ok = try_single_device(fp, req, FitExecMode::SingleMetal,
				                       avail_metal, metal_budget, hip_budget, plan);
				if (!ok && hw.hip_available)
					ok = try_single_device(fp, req, FitExecMode::SingleHip,
					                       avail_hip, metal_budget, hip_budget,
					                       plan);
				if (!ok && cuda_auto_ok)
					ok = try_single_device(fp, req, FitExecMode::SingleCuda,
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
					ok = try_single_device(fp, req, FitExecMode::SingleHip,
					                       avail_hip, metal_budget, hip_budget,
					                       plan);
				if (!ok && !hw.hip_available && cuda_auto_ok)
					ok = try_single_device(fp, req, FitExecMode::SingleCuda,
					                       avail_cuda, metal_budget, hip_budget,
					                       plan);
				if (!ok)
					ok = try_single_device(fp, req, FitExecMode::SingleMetal,
					                       avail_metal, metal_budget,
					                       hip_budget, plan);
				break;
			}
		}
	}

	if (!ok && cache_ok) {
		auto try_dual_cached = [&]() -> bool {
			if (!hw.hip_available)
				return false;
			if (try_expert_split_cached(fp, req, avail_metal, avail_hip,
			                            FitGpuChoice::Metal, FitGpuChoice::Hip,
			                            metal_budget, hip_budget, plan))
				return true;
			return try_layer_split_cached(fp, req, avail_hip, avail_metal,
			                              FitGpuChoice::Hip, FitGpuChoice::Metal,
			                              metal_budget, hip_budget, plan);
		};
		switch (req.policy) {
		case AutoPolicy::MetalOnly:
			ok = try_single_device_cached(fp, req, FitExecMode::SingleMetal,
			                              avail_metal, metal_budget, hip_budget, plan);
			break;
		case AutoPolicy::CudaFirst:
			if (cuda_auto_ok)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleCuda,
				                              avail_cuda, metal_budget, hip_budget,
				                              plan);
			if (!ok && hw.hip_available)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleHip,
				                              avail_hip, metal_budget, hip_budget,
				                              plan);
			if (!ok && hw.hip_available)
				ok = try_dual_cached();
			if (!ok)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleMetal,
				                              avail_metal, metal_budget, hip_budget,
				                              plan);
			break;
		case AutoPolicy::PrefillFirst:
		case AutoPolicy::HipFirst:
			if (hw.hip_available)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleHip,
				                              avail_hip, metal_budget, hip_budget,
				                              plan);
			if (!ok && !hw.hip_available && cuda_auto_ok)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleCuda,
				                              avail_cuda, metal_budget, hip_budget,
				                              plan);
			if (!ok && req.hip_locked_bytes > 0u)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleMetal,
				                              avail_metal, metal_budget, hip_budget,
				                              plan);
			if (!ok && hw.hip_available)
				ok = try_dual_cached();
			if (!ok)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleMetal,
				                              avail_metal, metal_budget, hip_budget,
				                              plan);
			break;
		case AutoPolicy::MetalFirst:
			ok = try_single_device_cached(fp, req, FitExecMode::SingleMetal,
			                              avail_metal, metal_budget, hip_budget, plan);
			if (!ok && hw.hip_available)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleHip,
				                              avail_hip, metal_budget, hip_budget,
				                              plan);
			if (!ok && cuda_auto_ok)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleCuda,
				                              avail_cuda, metal_budget, hip_budget,
				                              plan);
			if (!ok && hw.hip_available)
				ok = try_dual_cached();
			break;
		case AutoPolicy::UnifiedFirst:
			if (hw.hip_available && fp.total_weight_bytes >= kUnifiedFirstMinWeights)
				ok = try_dual_cached();
			if (!ok && hw.hip_available)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleHip,
				                              avail_hip, metal_budget, hip_budget,
				                              plan);
			if (!ok && !hw.hip_available && cuda_auto_ok)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleCuda,
				                              avail_cuda, metal_budget, hip_budget,
				                              plan);
			if (!ok)
				ok = try_single_device_cached(fp, req, FitExecMode::SingleMetal,
				                              avail_metal, metal_budget, hip_budget,
				                              plan);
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
	const uint64_t est_need = fp.total_weight_bytes +
				  estimate_state_bytes(fp, req_ctx, req.max_batch_size) +
				  fp.runtime_overhead_bytes;
	std::ostringstream msg;
	msg << auto_policy_name(req.policy) << ": model needs ~" << fmt_gib(est_need)
	    << " (" << fmt_gib(fp.total_weight_bytes) << " weights), exceeding available Metal ("
	    << fmt_gib(avail_metal) << ")";
	if (hw.hip_available && req.policy != AutoPolicy::MetalOnly)
		msg << " and R9700 (" << fmt_gib(avail_hip) << ")";
	if (hw.cuda_available && req.policy != AutoPolicy::MetalOnly)
		msg << " and CUDA (" << fmt_gib(avail_cuda) << ")";
	return fail(msg.str());
}

FitPlan plan_model_fit(const ModelFootprint &fp,
		       const HardwareProfile &hw,
		       const FitRequest &req)
{
	/* An explicit single-cpu run keeps the tower off the GPU even when vision is left on Auto. */
	const bool cpu_only_explicit = req.mode_explicit && req.explicit_mode == FitExecMode::SingleCpu;
	if (!fp.has_vision || req.vision_gpu == VisionGpuChoice::Disabled ||
	    req.vision_gpu == VisionGpuChoice::Cpu ||
	    (req.vision_gpu == VisionGpuChoice::Auto && cpu_only_explicit))
		return plan_model_fit_text(fp, hw, req);

	/* Auto and Metal resolve to Metal; only an explicit Hip charges the R9700. */
	const bool on_hip = req.vision_gpu == VisionGpuChoice::Hip;
	FitRequest r = req;
	if (on_hip)
		r.hip_locked_bytes += fp.vision_bytes;
	else
		r.metal_locked_bytes += fp.vision_bytes;
	FitPlan plan = plan_model_fit_text(fp, hw, r);
	if (plan.fits) {
		if (on_hip)
			plan.hip_bytes += fp.vision_bytes;
		else if (!(req.vision_gpu == VisionGpuChoice::Auto && plan.chosen_mode == FitExecMode::SingleCpu))
			plan.metal_bytes += fp.vision_bytes;
	}
	return plan;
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
	out.explicit_mode         = static_cast<FitExecMode>(o.mode);
	out.requested_context_len = o.context_len;
	out.max_batch_size = std::clamp(o.max_batch_size, 1u, kMaxBatchSlots);
	out.kv_type_k             = o.kv_type_k;
	out.kv_type_v             = o.kv_type_v;
	out.hip_vram_budget_gb = o.hip_vram_budget_gb;
	out.cuda_vram_budget_gb = o.cuda_vram_budget_gb;
	out.metal_vram_budget_gb = o.metal_vram_budget_gb;
	out.vision_gpu = o.vision_gpu;
	out.calibrated_hip_split_ratio = o.calibrated.hip_split_ratio;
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
	out.first_gpu      = static_cast<FitGpuChoice>(first);
	out.has_second_gpu = true;
	out.second_gpu     = static_cast<FitGpuChoice>(second);
	out.split_layer    = o.split_layer;
	out.expert_ratio   = o.expert_ratio;
	if (o.mode != ExecMode::Speculative)
		return 0;
	return describe_spec_drafter(o, store, cfg, out, err);
}

bool fit_request_needs_hip(const FitRequest &req)
{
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
		return !req.has_first_gpu || req.first_gpu == FitGpuChoice::Hip ||
		       !req.has_second_gpu || req.second_gpu == FitGpuChoice::Hip;
	}
}

bool fit_request_needs_cuda(const FitRequest &req)
{
	if (!req.mode_explicit)
		return req.policy != AutoPolicy::MetalOnly;
	if (req.explicit_mode == FitExecMode::SingleCuda)
		return true;
	if (req.explicit_mode == FitExecMode::Speculative)
		return (req.has_first_gpu && req.first_gpu == FitGpuChoice::Cuda) ||
		       (req.has_second_gpu && req.second_gpu == FitGpuChoice::Cuda);
	return false;
}

uint64_t estimate_dflash2_drafter_bytes(const DFlash2Config &d2_cfg,
					const ModelConfig &target_cfg,
					const EngineOptions &opts,
					const std::string &dflash2_dir)
{
	const uint64_t H   = d2_cfg.hidden_size;
	const uint64_t I   = d2_cfg.intermediate_size;
	const uint64_t L   = d2_cfg.num_hidden_layers;
	const uint64_t qd  = static_cast<uint64_t>(d2_cfg.num_attn_heads) * d2_cfg.head_dim;
	const uint64_t kvd = static_cast<uint64_t>(d2_cfg.num_kv_heads) * d2_cfg.head_dim;
	const uint64_t th  = (d2_cfg.target_hidden_size != 0u) ? d2_cfg.target_hidden_size : target_cfg.d_model;
	const uint64_t nt  = d2_cfg.target_layer_ids.size();
	const uint64_t B   = d2_cfg.block_size;
	const uint64_t sw  = d2_cfg.sliding_window;
	const uint64_t V   = (d2_cfg.vocab_size != 0u) ? d2_cfg.vocab_size : target_cfg.vocab_size;
	const uint64_t kv_cap = sw + std::max<uint64_t>(B, 32ull);
	const uint64_t chunk  = std::max<uint64_t>(opts.prefill_chunk, spec_max_verify_rows(opts));
	/* F16 drafter projections + convs + fc + optional embed/head + selector + F32 KV rings + scratch/staging. */
	uint64_t bytes = 0u;
	bytes += H * (nt * th) * 2ull; /* fc */
	bytes += L * (qd * H + 2ull * kvd * H + qd * H + 3ull * I * H) * 2ull; /* layer projections */
	const uint64_t cg = d2_cfg.conv_groups();
	if (d2_cfg.conv_kernel_size > 0u && cg > 0u) {
		const uint64_t conv_per_sublayer = (2ull * d2_cfg.conv_kernel_size * cg * H +
						    2ull * d2_cfg.conv_kernel_size * H) * 2ull;
		bytes += L * 2ull * conv_per_sublayer;
	}
	bool has_embed = false, has_head = false;
	dflash2_probe_own_tables(dflash2_dir, has_embed, has_head);
	if (has_embed)
		bytes += V * H * 2ull;
	if (has_head)
		bytes += V * H * 2ull;
	if (d2_cfg.selector_rank > 0u)
		bytes += (static_cast<uint64_t>(d2_cfg.selector_rank) * H + 2ull * V * d2_cfg.selector_rank) * 2ull;
	bytes += L * 2ull * kv_cap * kvd * 4ull;                     /* ring_k + ring_v (F32) */
	bytes += chunk * nt * th * 4ull;                             /* tap staging buffer (F32) */
	bytes += (B > 1u ? (B - 1u) : 1ull) * V * 4ull;              /* draft logits scratch (F32) */
	bytes += 128ull * (H + 2ull * kvd) * 4ull;                   /* ingest chunk scratch (F32) */
	return bytes;
}

uint64_t estimate_eagle3_kv_bytes_per_token(const Eagle3Config &e3_cfg)
{
	const uint64_t L = std::max<uint64_t>(e3_cfg.num_hidden_layers, 1ull);
	const uint64_t kvd = static_cast<uint64_t>(e3_cfg.num_kv_heads) * e3_cfg.head_dim;
	return L * 2ull * kvd * 4ull;
}

uint64_t estimate_eagle3_drafter_bytes(const Eagle3Config &e3_cfg, const ModelConfig &target_cfg,
                                       const EngineOptions &opts, const std::string &eagle3_dir)
{
	const uint64_t H = e3_cfg.hidden_size;
	const uint64_t I = e3_cfg.intermediate_size;
	const uint64_t L = std::max<uint64_t>(e3_cfg.num_hidden_layers, 1ull);
	const uint64_t qd = static_cast<uint64_t>(e3_cfg.num_attn_heads) * e3_cfg.head_dim;
	const uint64_t kvd = static_cast<uint64_t>(e3_cfg.num_kv_heads) * e3_cfg.head_dim;
	const uint64_t th =
		(e3_cfg.target_hidden_size != 0u) ? e3_cfg.target_hidden_size : target_cfg.d_model;
	const std::vector<uint32_t> taps = resolve_eagle3_tap_layers(e3_cfg, target_cfg.n_layers);
	const uint64_t nt = std::max<uint64_t>(taps.size(), 1ull);
	const uint64_t V = (e3_cfg.vocab_size != 0u) ? e3_cfg.vocab_size : target_cfg.vocab_size;
	const uint64_t DV =
		(e3_cfg.effective_draft_vocab() != 0u) ? e3_cfg.effective_draft_vocab() : V;
	const uint64_t max_pos =
		(e3_cfg.max_position_embeddings != 0u) ? e3_cfg.max_position_embeddings : 32768ull;
	const uint64_t draft_cap = std::max<uint64_t>(opts.draft_tokens, 16ull);
	/* When context_len == 0 (auto), only reserve the in-flight draft tail here; callers add
	 * estimate_eagle3_kv_bytes_per_token() to size_context_for_headroom(). */
	const uint64_t kv_tokens =
		(opts.context_len != 0u)
			? std::min<uint64_t>(static_cast<uint64_t>(opts.context_len) + draft_cap,
	                                     max_pos)
			: std::min<uint64_t>(draft_cap, max_pos);
	const uint64_t chunk = std::max<uint64_t>(opts.prefill_chunk, spec_max_verify_rows(opts));

	uint64_t bytes = 0u;
	bytes += H * (nt * th) * 2ull; /* fc (F16) */
	/* Layer 0 takes concatenated [embed ; hidden] of width 2 * H; subsequent layers take H. */
	bytes += (qd * (2ull * H) + 2ull * kvd * (2ull * H) + qd * H + 3ull * I * H) * 2ull;
	if (L > 1ull)
		bytes += (L - 1ull) * (qd * H + 2ull * kvd * H + qd * H + 3ull * I * H) * 2ull;
	bool has_embed = false, has_head = false;
	eagle3_probe_own_tables(eagle3_dir, has_embed, has_head);
	if (has_embed)
		bytes += V * H * 2ull;
	if (has_head)
		bytes += DV * H * 2ull;
	if (DV < V)
		bytes += DV * 4ull; /* d2t target ID table (int32) */
	bytes +=
		kv_tokens * estimate_eagle3_kv_bytes_per_token(e3_cfg); /* EAGLE-3 KV cache (F32) */
	bytes += chunk * nt * th * 4ull;         /* tap staging buffer (F32) */
	bytes += (draft_cap + 1ull) * DV * 4ull; /* logits_steps + logits_step */
	bytes += 128ull * (8ull * H + 2ull * qd + 2ull * kvd + 2ull * I) * 4ull +
	         2ull * H * 4ull; /* chunk/step scratch + seed_hidden/seed_bak (F32) */
	return bytes;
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
	root["cuda_bytes"] = static_cast<int64_t>(plan.cuda_bytes);
	root["metal_budget_bytes"]   = static_cast<int64_t>(plan.metal_budget_bytes);
	root["hip_budget_bytes"]     = static_cast<int64_t>(plan.hip_budget_bytes);
	root["cuda_budget_bytes"] = static_cast<int64_t>(plan.cuda_budget_bytes);
	root["first_device_id"] = plan.first_device_id;
	root["second_device_id"] = plan.second_device_id;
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

	HardwareProfile hw_norm = hw;
	normalize_hardware_profile(hw_norm);
	JsonValue hwo = JsonValue::make_object();
	hwo["host_ram_bytes"] = static_cast<int64_t>(hw_norm.host_ram_bytes);
	hwo["metal_working_set_bytes"] = static_cast<int64_t>(hw_norm.metal_working_set_bytes);
	hwo["hip_available"] = hw_norm.hip_available;
	hwo["hip_vram_total_bytes"] = static_cast<int64_t>(hw_norm.hip_vram_total_bytes);
	hwo["hip_vram_free_bytes"] = static_cast<int64_t>(hw_norm.hip_vram_free_bytes);
	hwo["cuda_available"] = hw_norm.cuda_available;
	hwo["cuda_vram_total_bytes"] = static_cast<int64_t>(hw_norm.cuda_vram_total_bytes);
	hwo["cuda_vram_free_bytes"] = static_cast<int64_t>(hw_norm.cuda_vram_free_bytes);
	JsonValue egpus = JsonValue::make_array();
	for (const auto &g : hw_norm.external_gpus) {
		JsonValue ge = JsonValue::make_object();
		ge["id"] = g.id;
		ge["kind"] = fit_gpu_choice_name(g.kind);
		ge["device_index"] = static_cast<int64_t>(g.device_index);
		ge["online"] = g.online;
		ge["name"] = g.name;
		ge["vram_total_bytes"] = static_cast<int64_t>(g.vram_total_bytes);
		ge["vram_free_bytes"] = static_cast<int64_t>(g.vram_free_bytes);
		egpus.push_back(std::move(ge));
	}
	hwo["external_gpus"] = std::move(egpus);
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
	if (hw.cuda_available)
		os << " | CUDA online, budget " << fmt_gib(plan.cuda_budget_bytes);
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
