/*
 * Cinder: engine/model_fit.h
 *
 * Zero-GPU model footprint inspection and hardware-aware placement planner
 * shared by `cinder` CLI (`cinder info`, `cinder models --fit`) and
 * `cinder-serve` / `cinder-infer` (`--mode auto`, `--auto-policy`, `--estimate-only`).
 */
#ifndef CINDER_ENGINE_MODEL_FIT_H
#define CINDER_ENGINE_MODEL_FIT_H

#include "engine_config.h"
#include "engine_options.h"
#include "kv_block_pool.h"
#include "model_config.h"
#include "model_store.h"
#include "quant_isq.h"
#include "vision_config.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {

struct CalibratedEngineOverrides; /* engine/calibration.h */
struct DFlash2Config;             /* engine/dflash2_model.h */
struct Eagle3Config;              /* engine/eagle3_model.h */

/* Compatibility alias for zero-GPU callers; backed by canonical ExecMode in engine_options.h. */
using FitExecMode = ExecMode;

bool        parse_auto_policy(std::string_view s, AutoPolicy &out);
const char *auto_policy_name(AutoPolicy p);
const char *fit_exec_mode_name(FitExecMode m);
const char *fit_gpu_choice_name(GpuChoice g);
const char *fit_arch_name(ArchKind a);

/*
 * Shared VRAM budget helpers (used by both DualGpuEngine and the zero-GPU fit planner):
 *  - HIP: requested_gb when finite & > 0, else 87.5% of hip_total_vram_bytes (GiB), fallback 28.0.
 *  - CUDA: requested_gb when finite & > 0, else 87.5% of cuda_total_vram_bytes (GiB), fallback 21.0.
 *  - Metal: requested_gb * 1e9 when finite & > 0, else 90% of recommended_ws_bytes (0 when unknown).
 */
float    fit_resolve_auto_hip_budget_gb(float requested_gb, uint64_t hip_total_vram_bytes);
float fit_resolve_auto_cuda_budget_gb(float requested_gb, uint64_t cuda_total_vram_bytes);
uint64_t fit_resolve_metal_budget_bytes(float requested_gb, uint64_t recommended_ws_bytes);

/* Usable HIP/CUDA bytes corresponding to DualGpuEngine's 0.90 safety factor on top of budget_gb * 1e9. */
uint64_t fit_resolve_hip_usable_bytes(float requested_gb, uint64_t hip_total_vram_bytes);
uint64_t fit_resolve_cuda_usable_bytes(float requested_gb, uint64_t cuda_total_vram_bytes);

/*
 * Shared zero-GPU auto prefill-chunk policy (used by both DualGpuEngine and the router):
 *  - fit_auto_prefill_chunk_device(): returns Metal/Hip when prefill auto-chunking applies,
 *    or Cpu when the mode keeps kDefaultPrefillChunk.
 *  - fit_auto_prefill_chunk_ceiling(): largest chunk worth trying on that GPU for the model.
 */
GpuChoice fit_auto_prefill_chunk_device(FitExecMode mode, GpuChoice prefill_gpu);
uint32_t fit_auto_prefill_chunk_ceiling(GpuChoice prefill_dev, uint32_t n_experts,
                                        const CalibratedEngineOverrides &cal);

/* One external discrete GPU attached to the host (e.g. "hip:0" via macrdna, "cuda:0" via macnv). */
struct ExternalGpuInfo {
	std::string id; /* canonical: "hip:<0..15>" or "cuda:<0..15>" */
	GpuChoice kind = GpuChoice::Hip;
	uint32_t device_index = 0u;
	std::string name;
	std::string socket_path; /* HIP only; empty for CUDA */
	bool online = false;
	uint64_t vram_total_bytes = 0u;
	uint64_t vram_free_bytes = 0u;
	uint64_t dart_pool_bytes = 0u; /* HIP only; 0 for CUDA */
};

/* Parse a canonical device ID ("metal", "cpu", "hip:<0..15>", or "cuda:<0..15>"). */
bool parse_canonical_device_id(std::string_view id, GpuChoice &out_kind, uint32_t &out_index);

struct HardwareProfile {
	uint64_t host_ram_bytes          = 0u;
	uint64_t metal_working_set_bytes = 0u;
	uint64_t metal_max_buffer_bytes = 0u;
	bool     hip_available           = false;
	uint64_t hip_vram_total_bytes    = 0u;
	uint64_t hip_vram_free_bytes     = 0u;
	uint64_t hip_dart_pool_bytes     = 0u;
	bool cuda_available = false;
	uint64_t cuda_vram_total_bytes = 0u;
	uint64_t cuda_vram_free_bytes = 0u;
	std::vector<ExternalGpuInfo> external_gpus;
};

/* Keep HardwareProfile::external_gpus and legacy hip_available / cuda_available scalars in sync. */
void normalize_hardware_profile(HardwareProfile &hw);

/*
 * Enforce the single active external GPU safety gate (macrdna / macnv currently support one
 * active eGPU per host unless allow_multi_egpu is explicitly enabled). Keeps at most one online
 * entry in hw.external_gpus (preferring CUDA under AutoPolicy::CudaFirst, else HIP, lowest
 * device_index) and marks all other external GPUs offline.
 */
void enforce_single_egpu_gate(HardwareProfile &hw, AutoPolicy policy, bool allow_multi_egpu);

struct FitRequest {
	AutoPolicy  policy                = AutoPolicy::HipFirst;
	bool        mode_explicit         = false;
	FitExecMode explicit_mode         = FitExecMode::SingleMetal;
	uint32_t    requested_context_len = 0u;    /* 0 = auto (clamped to [2048, min(native, 32768)]) */
	uint32_t prefill_chunk = 0u;               /* 0 = kDefaultPrefillChunk */
	uint32_t    max_batch_size        = 4u;
	MatmulPath matmul_path = MatmulPath::Auto;
	/* Effective speculative verification rows (anchor + drafts; 0 = non-speculative default). */
	uint32_t spec_verify_rows = 0u;
	KvCacheType kv_type_k             = KvCacheType::F16;
	KvCacheType kv_type_v             = KvCacheType::F16;
	uint32_t kv_pool_tokens = 0u; /* 0 = logical slots * ctx upper bound; > 0 = physical pool */
	bool kv_pool_grow = true;
	float       hip_vram_budget_gb    = 0.0f;  /* 0 = auto */
	float cuda_vram_budget_gb = 0.0f;          /* 0 = auto */
	float       metal_vram_budget_gb  = 0.0f;  /* 0 = auto */
	uint64_t    metal_locked_bytes    = 0u;    /* bytes already locked by pinned models on Metal */
	uint64_t    hip_locked_bytes      = 0u;    /* bytes already locked by pinned models on HIP */
	uint64_t cuda_locked_bytes = 0u; /* bytes already locked by pinned models on CUDA */
	std::string
		preferred_device_id; /* optional canonical ID ("metal", "cpu", "hip:N", "cuda:N") */
	bool has_first_gpu = false;
	GpuChoice first_gpu = GpuChoice::Metal;
	bool has_second_gpu = false;
	GpuChoice second_gpu = GpuChoice::Hip;
	uint32_t split_layer = 0u; /* 0 = auto */
	float expert_ratio = 0.0f; /* 0 = auto */
	float calibrated_hip_split_ratio =
		0.0f; /* 0 = uncalibrated; else calibrated HIP bandwidth share [0.15, 0.85] */
	bool allow_auto_disagg =
		false; /* opt-in PrefillDecode / PrefillAccel upgrade under non-MetalOnly policies */
	FitCalibrationHint calibration{};
	/*
	 * Explicit Speculative drafter, held by the draft GPU (second_gpu). With spec_draft_sized the target GPU
	 * (first_gpu) holds the target alone and the draft GPU holds spec_draft_fixed_bytes plus
	 * spec_draft_kv_bytes_per_token per context token (the drafter runs one slot); when both are the same GPU the
	 * drafter adds to the target there. A caller that cannot describe the drafter leaves it unsized: a cross-GPU
	 * plan then requires the full target on both GPUs.
	 */
	bool         spec_draft_sized              = false;
	bool spec_draft_kv_paged =
		false; /* true for paged External draft KV; false for contiguous MTP/EAGLE-3 */
	bool spec_cuda_supported = false; /* true for DraftMode::Ngram and DraftMode::Eagle3 */
	uint64_t     spec_draft_fixed_bytes        = 0u;
	uint64_t     spec_draft_kv_bytes_per_token = 0u;
	/* Where the vision tower runs; Auto resolves to Metal. Disabled/Cpu charge no GPU memory. */
	VisionGpuChoice vision_gpu                 = VisionGpuChoice::Auto;
	/* Tiered MoE hot/cold expert cache overrides (0 = auto fallback only if full resident doesn't fit). */
	float moe_cache_gb = 0.0f;
	uint32_t moe_cache_slots = 0u;
	MoeColdTier moe_cold_tier = MoeColdTier::Auto;
};

struct ModelFootprint {
	ArchKind              arch                     = ArchKind::Llama;
	ModelTask task = ModelTask::Generation;
	bool bidirectional = false;
	std::string           weight_format_label;
	bool is_moe = false;
	bool moe_cache_supported =
		true; /* false when architecture/config cannot use slot-cached MoE */
	uint32_t n_layers = 0u;
	uint32_t d_model = 0u;
	uint32_t max_split_layer =
		0xFFFFFFFFu; /* < n_layers when KV sharing constrains LayerSplit */
	uint32_t              n_experts                = 0u;
	uint32_t n_experts_used = 0u;
	uint32_t moe_layer_count = 0u;
	uint32_t              max_model_context        = 4096u;
	uint64_t              total_weight_bytes       = 0u;
	uint64_t              shared_trunk_bytes       = 0u;
	uint64_t              routed_expert_bytes      = 0u;
	uint64_t replicated_latent_bytes = 0u;
	uint64_t token_embd_bytes = 0u;
	uint64_t head_weight_bytes = 0u;
	bool has_output_weight = false;
	uint64_t mla_kvb_dense_f16_bytes = 0u;
	std::vector<uint64_t> per_layer_bytes;
	std::vector<uint64_t> per_layer_routed_expert_bytes;
	std::vector<uint64_t> per_layer_replicated_latent_bytes;
	std::vector<uint64_t> per_layer_mla_kvb_stored_bytes;
	uint64_t              kv_bytes_per_token       = 0u;
	uint64_t              recurrent_state_per_slot = 0u;
	uint64_t              runtime_overhead_bytes   = 0u;
	uint64_t              vision_bytes             = 0u; /* vision.* weights (FP16) + scratch; excluded from total_weight_bytes */
	bool                  has_vision               = false;
	uint64_t audio_vlm_bytes =
		0u; /* audio_vlm.* weights (FP16) + scratch; excluded from total_weight_bytes */
	bool has_audio_vlm = false;
	/* Exact per-layer state sizing metadata (populated by inspect_model_footprint_store). */
	bool has_state_cfg = false;
	ModelConfig state_cfg{};
	KvCacheType state_kv_type_k = KvCacheType::F16;
	KvCacheType state_kv_type_v = KvCacheType::F16;
	RecurrentStateFormat state_live_format = RecurrentStateFormat::Fp32;
};

struct FitPlan {
	bool fits = false;
	FitExecMode chosen_mode = FitExecMode::SingleMetal;
	GpuChoice first_gpu = GpuChoice::Metal;
	GpuChoice second_gpu = GpuChoice::Hip;
	uint32_t     split_layer          = 0u;
	float        expert_ratio         = 0.0f;
	uint32_t     resolved_context_len = 4096u;
	uint64_t     metal_bytes          = 0u;
	uint64_t     hip_bytes            = 0u;
	uint64_t cuda_bytes = 0u;
	uint64_t     metal_budget_bytes   = 0u;
	uint64_t     hip_budget_bytes     = 0u;
	uint64_t cuda_budget_bytes = 0u;
	std::string
		first_device_id; /* canonical ID of first_gpu ("metal", "hip:0", "cuda:0", "cpu") */
	std::string
		second_device_id; /* canonical ID of second_gpu for dual-GPU modes, else empty */
	bool moe_cache_enabled = false;
	uint32_t moe_cache_slots = 0u;
	uint64_t moe_cache_vram_bytes = 0u;
	MoeColdTier moe_cold_tier = MoeColdTier::Auto;
	uint32_t resolved_pd_min_prompt_tokens = 0u;
	uint32_t resolved_prefill_chunk = 0u; /* > 0 when router resolved & priced an auto chunk */
	std::string  reason;
};

HardwareProfile detect_host_hardware_profile(bool hip_available,
					     uint64_t hip_total_bytes,
					     uint64_t hip_free_bytes,
					     uint64_t hip_dart_bytes,
					     uint64_t metal_ws_override = 0u);

int inspect_model_footprint_store(const ModelStore &store,
				  const ModelConfig &cfg,
				  KvCacheType kv_k,
				  KvCacheType kv_v,
				  ModelFootprint &out,
				  RecurrentStateFormat live_state_format = RecurrentStateFormat::Fp32);

/* Weight breakdown helpers backed by a single ModelFootprint inspection (no duplicate store walks). */
uint64_t fit_routed_expert_bytes_in_layers(const ModelFootprint &fp, uint32_t layer_start,
                                           uint32_t layer_end);
uint64_t fit_replicated_latent_bytes_in_layers(const ModelFootprint &fp, uint32_t layer_start,
                                               uint32_t layer_end);
uint64_t fit_head_weight_bytes(const ModelFootprint &fp, bool has_embed);
uint64_t fit_layer_weight_bytes(const ModelFootprint &fp, uint32_t layer_idx, GpuChoice gpu);

int inspect_model_footprint(const std::string &model_path, KvCacheType kv_k, KvCacheType kv_v,
                            ModelFootprint &out, std::string *err = nullptr,
                            RecurrentStateFormat live_state_format = RecurrentStateFormat::Fp32,
                            const IsqOptions &isq = {});

/* Vision bytes (FP16 vision.* weights + scratch) an external mmproj GGUF adds on the GPU. */
int inspect_mmproj_vision_bytes(const std::string &mmproj_path, uint64_t &out_bytes, std::string *err = nullptr);

/* Replaces fp.vision_bytes/has_vision with pre-inspected external mmproj bytes (no-op when 0). */
void apply_mmproj_footprint(ModelFootprint &fp, uint64_t external_vision_bytes);

/* Charges the mmproj's vision tower to fp (vision_bytes/has_vision); a no-op for an empty path. */
int apply_mmproj_footprint(const std::string &mmproj_path, ModelFootprint &fp, std::string *err = nullptr);

FitPlan plan_model_fit(const ModelFootprint &fp,
		       const HardwareProfile &hw,
		       const FitRequest &req);

/*
 * Shared launch placement wrapper around plan_model_fit() used by both DualGpuEngine::init()
 * and estimate_model_session() (--estimate-only) so estimation and live init plan identically.
 * For explicit LayerSplit, ExpertSplit, and PrefillAccel launches with automatic KV pool sizing
 * (kv_pool_tokens == 0), tries the full slots * ctx reservation first, and if that does not fit,
 * solves the largest block-aligned physical KV pool in [max(ctx, slots * 256), slots * ctx) that
 * fits (pricing PrefillAccel's 1-slot producer independently at its own 1-slot automatic pool).
 */
FitPlan plan_live_explicit_fit(const ModelFootprint &fp, const HardwareProfile &hw,
                               const FitRequest &req, uint32_t *out_kv_pool_tokens = nullptr);

/*
 * The FitRequest of one engine launch, shared by DualGpuEngine::init (--mode auto, --context-len auto) and
 * cinder-serve --estimate-only so both plan the same placement. Applies init's option defaults (prefill chunk,
 * draft tokens, batch slots). An explicit Speculative request describes its drafter: the DFlash2 sidecar, an
 * external draft model or separate MTP checkpoint (opened metadata-only), or the target's own MTP block.
 */
int build_engine_fit_request(const EngineOptions &opts,
			     const ModelStore &store,
			     const ModelConfig &cfg,
			     FitRequest &out,
			     std::string *err = nullptr);

/* Planning `req` needs the R9700's VRAM size: probe it before plan_model_fit. */
bool fit_request_needs_hip(const FitRequest &req);

/* Planning `req` may use a CUDA device: probe libcuda before plan_model_fit. */
bool fit_request_needs_cuda(const FitRequest &req);

/*
 * Size a standalone speculative drafter (DraftMode::External --draft-model, separate --mtp-model,
 * or cross-GPU embedded MTP on target_model_path) into `req` using the same metadata-only
 * single-source estimator as build_engine_fit_request().
 */
int inspect_standalone_spec_drafter_fit(const EngineOptions &opts,
                                        const std::string &target_model_path, FitRequest &req,
                                        std::string *err = nullptr);

/*
 * Device bytes of a DFlash2 sidecar drafter next to its target: F16 projections, convs, fc, optional own
 * embedding / head and selector, F32 KV rings, tap staging and draft scratch.
 */
uint64_t estimate_dflash2_drafter_bytes(const DFlash2Config &d2_cfg,
					const ModelConfig &target_cfg,
					const EngineOptions &opts,
					const std::string &dflash2_dir);

/*
 * Per-token F32 KV cache footprint of an EAGLE-3 drafter (L * 2 * n_kv_heads * head_dim * 4).
 */
uint64_t estimate_eagle3_kv_bytes_per_token(const Eagle3Config &e3_cfg);

/*
 * Device bytes of an EAGLE-3 sidecar drafter next to its target: F16 fc and decoder projections,
 * optional own embed / lm_head and d2t table, F32 KV cache (when opts.context_len > 0, else tail
 * draft-step KV only so auto-context planners charge per-token KV separately), tap staging and
 * scratch buffers.
 */
uint64_t estimate_eagle3_drafter_bytes(const Eagle3Config &e3_cfg, const ModelConfig &target_cfg,
                                       const EngineOptions &opts, const std::string &eagle3_dir);

std::string format_fit_plan_json(const ModelFootprint &fp,
				 const HardwareProfile &hw,
				 const FitPlan &plan);

std::string format_fit_plan_text(const std::string &label,
				 const ModelFootprint &fp,
				 const HardwareProfile &hw,
				 const FitPlan &plan);

} /* namespace cinder */

#endif /* CINDER_ENGINE_MODEL_FIT_H */
