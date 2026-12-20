/*
 * Cinder: engine/engine_config.h
 *
 * Pure zero-GPU engine configuration struct and sizing helpers shared by
 * DualGpuEngine, model_fit, model_memory_geometry, and CLI/router consumers.
 */
#ifndef CINDER_ENGINE_CONFIG_H
#define CINDER_ENGINE_CONFIG_H

#include "audio_vlm_config.h"
#include "calibration.h"
#include "draft_hybrid.h"
#include "engine_options.h"
#include "head_screen.h"
#include "lora.h"
#include "moe_cold_cpu.h"
#include "quant_isq.h"
#include "spec_adaptive.h"
#include "vision_config.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{

using GpuChoice = BackendKind;

/* Prefill chunk (tokens per forward pass) used unless the caller sets one; a chunk of 0 is read as this default. */
inline constexpr uint32_t kDefaultPrefillChunk = 128u;
/* Default short-prompt/short-suffix bypass threshold for prefill-decode / prefill-accel CLI invocations. */
inline constexpr uint32_t kDefaultPdMinPromptTokens = 256u;

struct EngineOptions {
	ExecMode mode = ExecMode::SingleMetal;
	bool auto_mode = false;
	AutoPolicy auto_policy = AutoPolicy::HipFirst;
	bool allow_auto_disagg = false;
	bool layer_split_pipeline = true; /* overlap primary/secondary during LayerSplit decode */
	std::string model_path;
	std::string draft_model_path;
	std::string mtp_model_path; /* Optional separate MTP GGUF (e.g. Flash-Next MTP) */
	std::string
		dflash2_model_path; /* DFlash2DraftModel checkpoint directory (--draft-mode dflash2) */
	std::string eagle3_model_path; /* EAGLE-3 checkpoint directory (--draft-mode eagle3) */

	/* Layer-split options */
	uint32_t split_layer = 0; /* 0 = auto VRAM + bandwidth aware */
	float hip_vram_budget_gb =
		0.0f; /* HIP VRAM cap (GB) for auto layer/expert split and KV pool; 0 = auto (87.5% of reported VRAM, 28.0 if unreported) */
	float metal_vram_budget_gb =
		0.0f; /* Metal working-set preflight cap (GB); 0 = auto from device recommendedMaxWorkingSetSize (0 if unreported = no check) */
	GpuChoice first_gpu = GpuChoice::Hip;
	GpuChoice second_gpu = GpuChoice::Metal;

	/* Expert-split options (Stage 2b.2 MoE) */
	float expert_ratio = 0.0f; /* Fraction of routed experts on secondary GPU (0 = auto) */

	/* Tiered MoE hot/cold expert cache options (0 = auto fallback if full resident doesn't fit) */
	float moe_cache_gb = 0.0f;     /* Expert cache VRAM budget in GB (0 = auto) */
	uint32_t moe_cache_slots = 0u; /* Explicit resident expert slots per MoE layer (0 = auto) */
	MoeColdTier moe_cold_tier = MoeColdTier::Auto;

	/* Prefill-decode options */
	GpuChoice prefill_gpu = GpuChoice::Hip;
	GpuChoice decode_gpu = GpuChoice::Metal;
	uint32_t pd_min_prompt_tokens =
		0u; /* 0 = always offload to prefill GPU; CLI defaults to 256 */

	/* Speculative decoding options */
	DraftMode draft_mode = DraftMode::External;
	GpuChoice draft_gpu = GpuChoice::Hip;
	GpuChoice target_gpu = GpuChoice::Metal;
	uint32_t draft_tokens = 4;
	/*
	 * True once the user chose draft_tokens (--draft-tokens). Without it DraftMode::DFlash2 drafts its whole block:
	 * init() raises draft_tokens to block_size - 1 rather than discarding the drafts beyond the default.
	 */
	bool draft_tokens_explicit = false;

	/*
	 * Hybrid prompt-copy lookup of the solo speculative round (--draft-hybrid-agree / --no-prompt-copy): the MTP
	 * and DFlash2 drafters extend (or replace) their neural drafts with a continuation copied from the slot's own
	 * token history, so one verify pass can cover up to hybrid_draft.max_verify_window drafts.
	 */
	HybridDraftConfig hybrid_draft{};

	/*
	 * Standalone n-gram drafter minimum match length (--ngram-min-match, --draft-mode ngram),
	 * empirical hold_costs adaptive draft depth (--adaptive-draft / --no-adaptive-draft), and
	 * optional startup verify-width warmup calibration (--spec-calibrate / --no-spec-calibrate).
	 */
	uint32_t ngram_min_match = 4u;
	AdaptiveDraftConfig adaptive_draft{};
	bool adaptive_draft_explicit = false;
	bool spec_calibrate_hold_costs = false;

	/* Runtime & sampling */
	uint32_t context_len = 2048;
	uint32_t max_tokens = 64;
	/*
	 * Prefill chunk in tokens. Left at kDefaultPrefillChunk (or 0) without prefill_chunk_explicit it is auto-sized
	 * for the device that runs prefill (auto_prefill_chunk_device); a chunk the caller chose is always kept.
	 */
	uint32_t prefill_chunk = kDefaultPrefillChunk;
	bool prefill_chunk_explicit = false;
	/* Optional upper bound on auto-sized prefill_chunk (0 = uncapped; set by --prefill-chunk auto:<N>). */
	uint32_t prefill_chunk_auto_cap = 0u;
	float temperature = 0.0f; /* 0 = greedy */
	float top_p = 0.95f;
	uint32_t top_k = 40;
	uint64_t seed = 42;
	float min_p = 0.0f;               /* 0 = disabled */
	float typical_p = 1.0f;           /* 1 = disabled */
	float repeat_penalty = 1.0f;      /* 1 = disabled */
	int32_t repeat_last_n = 64;       /* -1 = full window (capped at 4096), 0 = disabled */
	float xtc_probability = 0.0f;     /* 0 = disabled */
	float xtc_threshold = 0.1f;       /* [0, 0.5] */
	float dry_multiplier = 0.0f;      /* 0 = disabled */
	float dry_base = 1.75f;           /* >= 1 */
	uint32_t dry_allowed_length = 2u; /* >= 1 */
	int32_t dry_penalty_last_n = -1;  /* -1 = full window (capped at 4096), 0 = disabled */
	std::vector<std::string> dry_sequence_breakers;
	bool wire_f32 = false;     /* false = compact FP16 over TB5 */
	bool force_staged = false; /* MACRDNA_METAL_FLAG_FORCE_STAGED A/B */
	bool dump_logits = false;

	/* Stage 2b.3a / Tier 1B Prefix cache options */
	uint32_t prefix_cache_slots = 4u; /* 0 disables prefix cache */
	size_t prefix_cache_mb = 4096u;   /* host RAM cap in MiB */
	size_t prefix_cache_disk_mb = 0u; /* persistent SSD cap in MiB (0 = disabled) */
	std::string
		prefix_cache_dir; /* empty = $CINDER_PREFIX_CACHE_DIR or ~/.cache/cinder/prefix-cache */
	uint32_t prefix_cache_disk_writes_gb =
		20u; /* rolling 24h SSD write-wear cap in GiB (0 = unlimited) */
	/* Multimodal vision (mmproj / embedded vision.* tensors) */
	std::string mmproj_path; /* optional external mmproj GGUF/safetensors */
	VisionGpuChoice vision_gpu = VisionGpuChoice::
		Auto; /* Auto = Metal (Cpu for single-cpu), Disabled = --no-vision */
	size_t vision_cache_mb = 512u; /* host RAM cap for VisionEmbedCache in MiB */
	size_t audio_vlm_cache_mb =
		kDefaultAudioEmbedCacheMb; /* host RAM cap for AudioEmbedCache in MiB */
	uint32_t max_pdf_pages = 16u;
	uint32_t pdf_dpi = 150u;
	bool allow_image_urls = false;                /* allow http(s) image_url fetches */
	double video_fps = 1.0;                       /* --video-fps [0.1, 30.0] */
	uint32_t max_video_frames = 32u;              /* --max-video-frames [1, 128] */
	size_t max_video_bytes = 64u * 1024u * 1024u; /* --max-video-bytes [1 MiB, 256 MiB] */
	/* Speech-to-text audio upload/decode caps (Whisper) */
	size_t max_audio_bytes = kDefaultMaxAudioBytes;   /* --max-audio-bytes [1 MiB, 256 MiB] */
	uint32_t max_audio_seconds = kDefaultMaxAudioSec; /* --max-audio-seconds [1, 28800] */
	/* Text-to-speech synthesis options (Qwen3-TTS, Orpheus-3B + SNAC, Kokoro-82M) */
	uint32_t max_tts_chars = kDefaultMaxTtsChars; /* --max-tts-chars [64, 32768] */
	uint32_t max_tts_seconds = kDefaultMaxTtsSec; /* --max-tts-seconds [1, 1800] */
	std::string snac_model_path;                  /* --snac-model PATH for Orpheus */
	TtsArchOverride tts_arch =
		TtsArchOverride::Auto; /* --tts-arch <auto|qwen3|orpheus|kokoro> */

	uint32_t cache_history_spacing =
		512u; /* min token gap to keep superseded checkpoints on SSD (0 = keep all) */
	/* Stage 2b.3b Continuous batching options */
	uint32_t max_batch_size =
		1u; /* 1 = single-request FIFO; 2..kMaxBatchSlots = continuous batching */

	/* Stage 2b.4 Paged & quantized KV cache options */
	KvCacheType kv_type_k = KvCacheType::F16;
	KvCacheType kv_type_v = KvCacheType::F16;
	uint32_t kv_pool_tokens = 0u; /* 0 = auto */
	bool kv_pool_grow =
		true; /* dynamic layer-by-layer KV pool growth when kv_pool_tokens == 0 */
	size_t kv_swap_ram_mb =
		2048u; /* bounded host-RAM swap cap in MiB when NVMe swap is enabled */
	size_t kv_swap_disk_mb = 0u; /* ephemeral NVMe swap cap in MiB (0 = disabled / RAM-only) */
	std::string kv_swap_dir;     /* empty = $CINDER_KV_SWAP_DIR or ~/.cache/cinder/kv-swap */
	uint32_t kv_swap_disk_writes_gb =
		40u; /* rolling 24h SSD write-wear cap in GiB (0 = unlimited) */
	/* Tier 1D Part 2 Recurrent state compression options (GDN / KDA delta_s) */
	RecurrentStateFormat state_format = RecurrentStateFormat::Fp32;
	RecurrentStateFormat cached_state_format = RecurrentStateFormat::Fp32;
	bool cached_state_format_auto = true;

	RecurrentStateFormat resolved_cached_state_format() const
	{
		return cached_state_format_auto ? state_format : cached_state_format;
	}

	/* Load-time in-situ quantization (--weights none|auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4) */
	IsqOptions isq{};

	/* Matrix-core GEMM path selection (applied to every created backend) */
	MatmulPath matmul_path = MatmulPath::Auto;

	/*
	 * R9700 HIP Graph decode capture, applied to every HIP backend this engine creates: single-token decode
	 * steps are recorded once and replayed with one graph launch, falling back to eager kernel launches
	 * whenever graphs are unavailable or fail. `false` (--no-hip-graph) turns capture off for this engine
	 * only; CINDER_NO_HIP_GRAPH=1 turns it off for every HIP backend created in the process.
	 */
	bool enable_hip_graph = true;

	/* HeadScreen 2-stage exact LM-head pruning & compact top-k handoff */
	HeadScreenMode head_screen = HeadScreenMode::Auto;

	/*
	 * Lossy 8-bit activations in R9700 HIP matrix-core prefill (EXL3 and FITQ, --fast-prefill). Off by default:
	 * prefill GEMMs then stage activations as FP16, matching the exactness gates. Only prompt-sized forwards take it:
	 * the backend threshold is kept above the widest speculative verify pass and batched decode.
	 */
	bool fast_prefill = false;

	/* HIP paths */
	std::string hip_lib_path;
	std::string hsaco_path;
	/*
	 * CUDA Graph decode capture and runtime options (applied to single-cuda backends).
	 * `false` (--no-cuda-graph) disables capture for this engine; CINDER_NO_CUDA_GRAPH=1
	 * disables capture for every CUDA backend created in the process.
	 */
	float cuda_vram_budget_gb =
		0.0f; /* CUDA VRAM cap (GB) for KV pool sizing; 0 = auto (87.5% of reported VRAM, 21.0 if unreported) */
	bool enable_cuda_graph = true;
	std::string cuda_lib_path;
	std::string cubin_path;
	/* Optional explicit Jinja2 chat template file (--chat-template-file). */
	std::string chat_template_file;
	/* Startup runtime LoRA adapters (--lora [<name>=]<path>[:<scale>]). */
	std::vector<LoraSpec> loras;

	/* Per-host / per-model calibration (--calibration / --no-calibration). */
	std::string calibration_path;
	bool no_calibration = false;
	CalibrationExplicitFlags explicit_flags{};
	CalibratedEngineOverrides calibrated{};
};

/*
 * Rows of the largest verify pass one speculative round can run: the anchor plus the neural drafts, or a prompt-copy
 * continuation up to hybrid_draft.max_verify_window (MTP, DFlash2 and EAGLE-3; an external draft model verifies
 * exactly its own drafts). Sizes the recurrent history ring, the draft / verify scratch and the VRAM estimates.
 */
inline uint32_t spec_max_verify_rows(const EngineOptions &o)
{
	const bool hybrid = o.hybrid_draft.enable_prompt_copy &&
	                    (o.draft_mode == DraftMode::Mtp || o.draft_mode == DraftMode::DFlash2 ||
	                     o.draft_mode == DraftMode::Eagle3);
	return std::max<uint32_t>(o.draft_tokens, hybrid ? o.hybrid_draft.max_verify_window : 0u) +
	       1u;
}

} /* namespace cinder */

#endif /* CINDER_ENGINE_CONFIG_H */
