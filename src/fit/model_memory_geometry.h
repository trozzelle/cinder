/*
 * Cinder: engine/model_memory_geometry.h
 *
 * Single zero-GPU authority for backend state geometry, per-layer KV / SWA /
 * indexer / recurrent state sizing, shared activation scratch bounds,
 * speculative drafter footprints, and modality placement truth (ADR 0004).
 */
#ifndef CINDER_ENGINE_MODEL_MEMORY_GEOMETRY_H
#define CINDER_ENGINE_MODEL_MEMORY_GEOMETRY_H

#include "formats/dflash2_model.h"
#include "formats/eagle3_model.h"
#include "core/engine_config.h"
#include "core/kv_types.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{

/* Per-layer non-weight state layout owned by a backend partition. */
struct StateLayerDesc {
	LayerKind kind = LayerKind::FullAttention;
	bool has_qsa = false;
	uint32_t qsa_kpool = 0u;
	size_t conv_bytes = 0u; /* LinearAttention conv1d state bytes per slot */
	size_t s_elems = 0u;    /* LinearAttention / KDA DeltaNet S state element count per slot */
	size_t ple_conv_bytes = 0u; /* PLE conv1d state bytes per slot (0 if none) */
	uint32_t dsa_idx_dim =
		0u; /* DsaMla: per-token indexer row of 2 * dsa_idx_dim floats ([key | pool gate]) */
	uint32_t sliding_window = 0u; /* Generalized SWA window (> 0: bounded per-slot ring KV) */
	uint32_t n_kv_heads = 0u;     /* 0 = inherit BackendStateGeometry::n_kv_heads */
	uint32_t head_dim = 0u;       /* 0 = inherit BackendStateGeometry::head_dim */
	int32_t kv_source_layer =
		-1; /* >= 0: KV-shared consumer (allocates/transfers 0 KV bytes) */
};

/* Static model/partition geometry configured on load_model(). */
struct BackendStateGeometry {
	uint32_t magic = 0u; /* kSnapMagicCpu / kSnapMagicMetal / kSnapMagicHip */
	uint32_t layer_start = 0u;
	uint32_t layer_end = 0u;
	uint32_t n_kv_heads = 0u;
	uint32_t head_dim = 0u;
	uint32_t indexer_head_dim = 0u;
	bool experts_only = false;
	bool has_mtp = false;
	bool has_ple = false;
	bool require_4b_align = false; /* Metal shared-buffer offset alignment check */
	bool latent_kv =
		false; /* MLA: one latent K row per token in the K pool, no V pool / plane */
	bool require_mtl_buffer = false; /* Metal requires info.mtl_buffer != nullptr */
	uint32_t mtp_dsa_idx_dim =
		0u; /* MTP block is a DSA layer: its per-token indexer row is 2 * this many floats */
	bool supports_swa_ring = false; /* True once backend implements per-layer SWA ring KV */
	bool bidirectional = false;     /* True for bidirectional encoders (KV-cache-free) */
	std::vector<StateLayerDesc>
		layers; /* size == layer_end - layer_start (empty if experts_only) */
};

/* Shared activation / scratch sizing constants consumed by fit, scheduler, and backends. */
inline constexpr uint64_t kGeomMlaPrefillScratchBytes = 192ull << 20;
inline constexpr uint64_t kGeomMlaSplitKTargetWg = 128ull;
inline constexpr uint64_t kGeomMlaMaxSplitK = 32ull;
inline constexpr uint64_t kGeomGlm5SparseItems = 64ull;
inline constexpr uint32_t kGeomGroupedMoeMaxExperts = 512u;
inline constexpr uint32_t kGeomGroupedMoeTileRows = 64u;
inline constexpr uint64_t kGeomMaxGqaSplitK = 64ull;
inline constexpr uint64_t kGeomKdaSubBatch = 512ull;

struct BackendStateGeometryOptions {
	uint32_t magic = 0u;
	bool experts_only = false;
	bool has_mtp = false;
	bool mtp_has_dsa =
		false; /* true for CPU/Metal when cfg.is_glm5(), HIP checks mtp_.layer.has_dsa */
	bool has_any_ple = true;         /* HIP gates cfg.has_ple() && has_any_ple_ */
	bool require_4b_align = false;   /* Metal = true */
	bool latent_kv = false;          /* Metal/HIP/CPU MLA flag */
	bool require_mtl_buffer = false; /* Metal = true */
	bool supports_swa_ring = false;
	bool bidirectional = false;
	bool mla_single_kv_head = false; /* Metal sets n_kv_heads = 1 under MLA */
	bool guard_swa_by_kv =
		false; /* HIP sets sliding_window only when !uses_mla() && layer_kind_has_kv */
};

BackendStateGeometry build_backend_state_geometry(const ModelConfig &cfg, uint32_t layer_start,
                                                  uint32_t layer_end,
                                                  const BackendStateGeometryOptions &opts);

struct LayerStateBreakdown {
	uint64_t kv_bytes_per_token =
		0u; /* Full-attention variable KV bytes per token (0 for SWA/shared/recurrent) */
	uint64_t swa_ring_bytes_per_slot =
		0u; /* Fixed SWA ring bytes per slot for actual prefill_chunk */
	uint64_t indexer_bytes_per_slot =
		0u; /* Exact per-slot QSA/DSA indexer raw + pooled bytes for ctx_len */
	uint64_t recurrent_bytes_per_slot =
		0u; /* Single-slot conv + delta-S + PLE conv state bytes */
};

LayerStateBreakdown estimate_layer_state_breakdown(const ModelConfig &cfg, uint32_t layer_idx,
                                                   uint32_t ctx_len, uint32_t prefill_chunk,
                                                   KvCacheType kv_type_k, KvCacheType kv_type_v,
                                                   RecurrentStateFormat live_fmt,
                                                   bool include_paged_kv = true);

uint64_t fit_physical_kv_token_rows(uint32_t ctx_len, uint32_t slots, uint32_t kv_pool_tokens);

struct PartitionStateEstimate {
	uint64_t kv_bytes_per_token = 0u;
	uint64_t fixed_swa_ring_bytes = 0u; /* Across n_slots */
	uint64_t indexer_bytes = 0u;        /* Across n_slots for ctx_len (QSA/DSA raw + pooled) */
	uint64_t recurrent_bytes = 0u;      /* Across recurrent_slots + slot-0 hist_slots */
	uint64_t total_bytes(uint32_t ctx_len, uint32_t n_slots,
	                     uint32_t kv_pool_tokens = 0u) const;
};

PartitionStateEstimate estimate_partition_state_bytes(const ModelConfig &cfg, uint32_t layer_start,
                                                      uint32_t layer_end, uint32_t ctx_len,
                                                      uint32_t prefill_chunk, uint32_t n_slots,
                                                      uint32_t recurrent_slots, uint32_t hist_slots,
                                                      KvCacheType kv_type_k, KvCacheType kv_type_v,
                                                      RecurrentStateFormat live_fmt,
                                                      bool include_paged_kv = true);

uint64_t estimate_mla_attention_scratch_bytes(const ModelConfig &cfg, uint32_t prefill_chunk,
                                              uint32_t max_batch_size, uint32_t max_verify_rows,
                                              uint64_t cap,
                                              MatmulPath matmul_path = MatmulPath::Auto);

uint64_t estimate_partition_scratch_bytes(const ModelConfig &cfg, const EngineOptions &opts,
                                          bool experts_only, bool has_head, uint32_t ctx_len);

/* Single-source drafter sizing (replaces model_fit.cpp + cinder_device_pool.cpp copies) */
struct MtpStateGeometry {
	uint64_t kv_bytes_per_token = 0u; /* Contiguous 1-slot FP16 KV + linear DSA indexer rows */
	uint64_t fixed_tail_bytes = 0u;   /* Pooled DSA tail rows (HIP allocates ctx/kpool + 2) */
	uint64_t total_bytes(uint32_t ctx_len) const
	{
		return fixed_tail_bytes + static_cast<uint64_t>(ctx_len) * kv_bytes_per_token;
	}
};

MtpStateGeometry estimate_mtp_state_geometry(const ModelConfig &cfg);

/* Resident dense MLA kv_b bytes for an MTP layer (Metal materializes FP16; HIP materializes FP32). */
uint64_t estimate_mtp_mla_dense_kvb_bytes(const ModelConfig &cfg, bool fp32_resident);

uint64_t estimate_dflash2_drafter_memory_bytes(const DFlash2Config &d2_cfg,
                                               const ModelConfig &target_cfg,
                                               const std::string &dflash2_dir,
                                               uint32_t prefill_chunk, uint32_t max_verify_rows);

uint64_t estimate_eagle3_kv_bytes_per_token_geom(const Eagle3Config &e3_cfg);

uint64_t estimate_eagle3_drafter_memory_bytes(const Eagle3Config &e3_cfg,
                                              const ModelConfig &target_cfg,
                                              const std::string &eagle3_dir, uint32_t context_len,
                                              uint32_t prefill_chunk, uint32_t draft_tokens,
                                              uint32_t max_verify_rows);

/*
 * Maximum physical KV pool tokens whose largest single K or V plane stays within
 * `max_buffer_bytes` (0 = unbounded); clamp_kv_pool_tokens_for_max_buffer() caps `pool_tokens`.
 */
uint32_t kv_pool_max_tokens_for_max_buffer(const ModelConfig &cfg, KvCacheType kv_type_k,
                                           KvCacheType kv_type_v, uint64_t max_buffer_bytes);
uint32_t clamp_kv_pool_tokens_for_max_buffer(const ModelConfig &cfg, KvCacheType kv_type_k,
                                             KvCacheType kv_type_v, uint32_t pool_tokens,
                                             uint64_t max_buffer_bytes, bool *out_clamped = nullptr,
                                             uint64_t *out_cap = nullptr);

/* Single-source modality placement truth shared by plan_model_fit and DualGpuEngine::init */
VisionGpuChoice resolve_vision_gpu(ExecMode mode, VisionGpuChoice requested);
VisionGpuChoice resolve_audio_vlm_gpu(ExecMode mode, VisionGpuChoice requested);

} /* namespace cinder */

#endif /* CINDER_ENGINE_MODEL_MEMORY_GEOMETRY_H */
