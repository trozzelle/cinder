/*
 * Cinder: fit/model_fit/internal/model_fit_internal.h
 *
 * Private shared helpers and internal decomposition declarations for
 * src/fit/model_fit/. Never include outside src/fit/.
 */
#ifndef CINDER_FIT_MODEL_FIT_INTERNAL_H
#define CINDER_FIT_MODEL_FIT_INTERNAL_H

#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "fit/model_memory_geometry.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

namespace cinder
{

class ModelStore;

namespace fit_detail
{

inline constexpr double kHipAutoBudgetShare = 0.875;
inline constexpr float kHipFallbackBudgetGb = 28.0f;
inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint32_t kMinAutoContext = 2048u;
inline constexpr uint32_t kDefaultAutoContextCap = 32768u;
inline constexpr uint64_t kUnifiedFirstMinWeights = 8ull * kGiB;
inline constexpr uint64_t kMinHipSplitBudget = 2ull * kGiB;

struct PartitionStateTerms {
	uint64_t fixed_state_bytes = 0u;
	uint64_t paged_kv_per_tok = 0u;
	uint64_t indexer_per_tok_per_slot = 0u;
	uint64_t scratch_bytes = 0u;
};

inline uint64_t sat_sub(uint64_t a, uint64_t b)
{
	return (a > b) ? (a - b) : 0u;
}

inline std::string fmt_gib(uint64_t bytes)
{
	char buf[48];
	const double gib = static_cast<double>(bytes) / static_cast<double>(kGiB);
	std::snprintf(buf, sizeof(buf), "%.2f GiB", gib);
	return buf;
}

inline void set_fit_err(std::string *err, std::string msg)
{
	if (err)
		*err = std::move(msg);
}

inline uint64_t apply_signed_delta(uint64_t base, int64_t delta)
{
	if (delta >= 0)
		return base + static_cast<uint64_t>(delta);
	const uint64_t sub = static_cast<uint64_t>(-(delta + 1)) + 1ull;
	return sat_sub(base, sub);
}

inline int64_t mla_kvb_resident_delta(const ModelFootprint &fp, uint32_t layer_start,
                                      uint32_t layer_end, GpuChoice gpu)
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

inline void resolve_layer_split_embed_head_bytes(const ModelFootprint &fp,
                                                 uint64_t non_layer_bytes, uint64_t &embed_est,
                                                 uint64_t &head_est)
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

inline uint32_t metal_buffer_kv_pool_cap(const ModelFootprint &fp, uint64_t max_buffer_bytes)
{
	if (max_buffer_bytes == 0u || !fp.has_state_cfg)
		return 0u;
	return kv_pool_max_tokens_for_max_buffer(fp.state_cfg, fp.state_kv_type_k,
	                                         fp.state_kv_type_v, max_buffer_bytes);
}

inline bool is_clean_inkling2_split(const ModelFootprint &fp, uint32_t s)
{
	if (!fp.has_state_cfg || !fp.state_cfg.is_inkling2())
		return false;
	return s > 0u &&
	       (s == fp.state_cfg.inkling2.loop_start || s == fp.state_cfg.inkling2.loop_end);
}

inline uint32_t effective_auto_cap(const ModelFootprint &fp)
{
	const uint32_t native = fp.max_model_context > 0u ? fp.max_model_context : 4096u;
	return std::min(native, kDefaultAutoContextCap);
}

inline uint32_t align_down_block(uint32_t tokens)
{
	return (tokens / kKvBlockSize) * kKvBlockSize;
}

inline bool uses_specialized_modality_overhead(const ModelConfig &cfg)
{
	return cfg.is_bidirectional() || cfg.arch == ArchKind::Qwen3Tts ||
	       cfg.arch == ArchKind::Kokoro || cfg.is_whisper() || cfg.is_parakeet();
}

FitRequest req_for_partition_device(const ModelFootprint &fp, const FitRequest &req,
                                    const HardwareProfile &hw, GpuChoice gpu);
uint32_t partition_kv_cap(const ModelFootprint &fp, const HardwareProfile &hw, GpuChoice gpu);
uint64_t resolve_partition_scratch_bytes(const ModelFootprint &fp, const FitRequest &req,
                                         bool experts_only, bool has_head, uint32_t slots,
                                         uint32_t ctx_len);
bool size_context_for_headroom(const ModelFootprint &fp, uint32_t requested_ctx, uint32_t slots,
                               uint64_t total_budget, uint64_t fixed_non_kv_bytes,
                               const PartitionStateTerms &terms, uint32_t &out_ctx,
                               uint64_t &out_total_bytes,
                               uint64_t extra_kv_bytes_per_ctx_token = 0u,
                               uint32_t kv_pool_tokens = 0u, bool extra_kv_paged = false,
                               uint32_t max_kv_pool_cap = 0u);
uint32_t resolve_ctx_for_sizing(const ModelFootprint &fp, uint32_t requested_ctx);
uint64_t compute_exact_partition_bytes(const ModelFootprint &fp, const FitRequest &req,
                                       uint32_t layer_start, uint32_t layer_end, uint32_t ctx,
                                       uint32_t slots, uint64_t weight_plus_extra_bytes,
                                       bool experts_only, bool has_head,
                                       uint64_t extra_kv_per_ctx = 0u,
                                       uint32_t max_kv_pool_cap = 0u);
bool fit_partition_context(const ModelFootprint &fp, const FitRequest &req, uint32_t layer_start,
                           uint32_t layer_end, uint32_t slots, uint64_t budget,
                           uint64_t weight_plus_extra_bytes, bool experts_only, bool has_head,
                           uint32_t &out_ctx, uint64_t &out_total, uint64_t extra_kv_per_ctx = 0u,
                           uint32_t max_kv_pool_cap = 0u);
bool try_single_device(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                       FitExecMode mode, uint64_t budget, uint64_t metal_budget,
                       uint64_t hip_budget, FitPlan &out, uint64_t extra_fixed_bytes = 0u,
                       uint64_t extra_kv_bytes_per_token = 0u);

bool try_expert_split(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                      uint64_t avail_first, uint64_t avail_second, GpuChoice first_gpu,
                      GpuChoice second_gpu, uint64_t metal_budget, uint64_t hip_budget,
                      FitPlan &out);
bool reconcile_layer_pair_ctx(const ModelFootprint &fp, const FitRequest &req_first,
                              const FitRequest &req_second, uint32_t kv_cap_first,
                              uint32_t kv_cap_second, uint32_t split, uint32_t slots,
                              uint64_t avail_first, uint64_t avail_second, uint64_t weight_first,
                              uint64_t weight_second, uint32_t ctx_1, uint32_t ctx_2,
                              bool same_device, uint32_t &out_ctx, uint64_t &out_adj_1,
                              uint64_t &out_adj_2);
bool prefer_layer_split_over_best(const FitRequest &req, GpuChoice first_gpu, GpuChoice second_gpu,
                                  uint32_t n_layers, uint32_t fixed_split, uint32_t s,
                                  uint32_t best_split);
bool try_layer_split(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                     uint64_t avail_first, uint64_t avail_second, GpuChoice first_gpu,
                     GpuChoice second_gpu, uint64_t metal_budget, uint64_t hip_budget, FitPlan &out);

bool try_prefill_accel(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                       uint64_t avail_first, uint64_t avail_second, GpuChoice first_gpu,
                       GpuChoice second_gpu, uint64_t metal_budget, uint64_t hip_budget,
                       FitPlan &out, bool *out_decode_failed = nullptr,
                       bool auto_reduced_kv_pool = false);
bool try_auto_disagg(const ModelFootprint &fp, const HardwareProfile &hw, const FitRequest &req,
                     uint64_t avail_metal, uint64_t avail_hip, uint64_t avail_hip_single,
                     uint64_t metal_budget, uint64_t hip_budget, FitPlan &out);

bool moe_cache_eligible(const ModelFootprint &fp);
bool moe_cache_explicit_request(const FitRequest &req);
uint64_t layer_routed_expert_bytes_range(const ModelFootprint &fp, uint32_t l0, uint32_t l1);
bool try_single_device_cached(const ModelFootprint &fp, const HardwareProfile &hw,
                              const FitRequest &req, FitExecMode mode, uint64_t budget,
                              uint64_t metal_budget, uint64_t hip_budget, FitPlan &out,
                              uint64_t extra_fixed_bytes = 0u,
                              uint64_t extra_kv_bytes_per_token = 0u);
bool try_expert_split_cached(const ModelFootprint &fp, const HardwareProfile &hw,
                             const FitRequest &req, uint64_t avail_first, uint64_t avail_second,
                             GpuChoice first_gpu, GpuChoice second_gpu, uint64_t metal_budget,
                             uint64_t hip_budget, FitPlan &out);
bool try_layer_split_cached(const ModelFootprint &fp, const HardwareProfile &hw,
                            const FitRequest &req, uint64_t avail_first, uint64_t avail_second,
                            GpuChoice first_gpu, GpuChoice second_gpu, uint64_t metal_budget,
                            uint64_t hip_budget, FitPlan &out);
std::string build_moe_cache_floor_diagnostic(const ModelFootprint &fp, const FitRequest &req,
                                             uint64_t avail_metal, uint64_t avail_hip,
                                             bool hip_online);

std::string build_success_reason(AutoPolicy policy, bool explicit_mode, const ModelFootprint &fp,
                                 const FitPlan &p);

int describe_spec_drafter(EngineOptions &o, const ModelStore *store, const ModelConfig &cfg,
                          FitRequest &req, std::string *err);

} /* namespace fit_detail */
} /* namespace cinder */

#endif /* CINDER_FIT_MODEL_FIT_INTERNAL_H */
