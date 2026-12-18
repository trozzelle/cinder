/*
 * Cinder Stage 2b.1 / 2b.2: engine/scheduler.h
 *
 * DualGpuEngine orchestrating all 6 execution modes (single-metal, single-hip,
 * layer-split, expert-split, speculative [external & native MTP], prefill-decode, prefill-accel)
 * plus single-cpu reference over ComputeBackend + Stage 2a libmacrdna_metal /
 * macrdna_metal_ring.
 */
#ifndef CINDER_ENGINE_SCHEDULER_H
#define CINDER_ENGINE_SCHEDULER_H

#include "backend.h"
#include "calibration.h"
#include "kv_swap_store.h"
#include "lora.h"
#include <macrdna/metal.h>
#include <macrdna/metal_ring.h>
#include "model_config.h"
#include "encoder_model.h"
#include "inkling2_model.h"
#include "draft_hybrid.h"
#include "spec_adaptive.h"
#include "model_store.h"
#include "model_fit.h"
#include "token_constraint.h"
#include "tokenizer.h"
#include "scope_types.h"
#include "vision_config.h"
#include "vision_image.h"
#include "vision_video.h"
#include "vision_backend.h"
#include "vision_embed_cache.h"
#include "audio_decode.h"
#include "audio_vlm_backend.h"
#include "audio_embed_cache.h"

namespace cinder::scope {
struct LoadedJlens;
}

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cinder {

class PrefixCache;
struct PrefixCacheEntry;

struct PrefixCacheStats {
	size_t   entries      = 0u;
	size_t   bytes        = 0u;
	uint64_t hits         = 0u;
	uint64_t misses       = 0u;
	uint64_t saved_tokens = 0u;

	/* Tier 2 persistent SSD cache telemetry (all zero / false when disabled) */
	bool     disk_enabled            = false;
	size_t   disk_entries            = 0u;
	uint64_t disk_bytes              = 0u;
	uint64_t disk_hits               = 0u;
	uint64_t disk_writes             = 0u;
	uint64_t disk_bytes_written      = 0u;
	uint64_t disk_evictions          = 0u;
	uint64_t disk_write_budget_skips = 0u;
	uint64_t disk_corrupt_purges     = 0u;
};

enum class ExecMode : uint32_t {
	SingleCpu = 0,
	SingleMetal = 1,
	SingleHip = 2,
	LayerSplit = 3,
	Speculative = 4,
	PrefillDecode = 5,
	ExpertSplit = 6, /* Stage 2b.2 heterogeneous MoE expert-split */
	SingleCuda = 7,
	PrefillAccel = 8, /* Partial-layer disaggregated prefill accelerator */
};

inline const char *exec_mode_name(ExecMode m)
{
	switch (m) {
	case ExecMode::SingleCpu:     return "single-cpu";
	case ExecMode::SingleMetal:   return "single-metal";
	case ExecMode::SingleHip:     return "single-hip";
	case ExecMode::LayerSplit:    return "layer-split";
	case ExecMode::ExpertSplit:   return "expert-split";
	case ExecMode::Speculative:   return "speculative";
	case ExecMode::PrefillDecode: return "prefill-decode";
	case ExecMode::SingleCuda:    return "single-cuda";
	case ExecMode::PrefillAccel:
		return "prefill-accel";
	}
	return "unknown";
}

using GpuChoice = BackendKind;

enum class DraftMode : uint32_t {
	External = 0, /* Separate draft GGUF (e.g. Qwen3.5-0.8B -> 9B/27B) */
	Mtp = 1,      /* Native nextn MTP block (embedded or separate mtp GGUF) */
	DFlash2 =
		2, /* Native parallel block-diffusion DFlash2 sidecar drafter (single-GPU, --dflash2-model) */
	Ngram = 3, /* Zero-weight standalone prompt-copy n-gram drafter (single-GPU, all backends) */
	Eagle3 =
		4, /* Native EAGLE-3 autoregressive hidden-state drafter (single-GPU, --eagle3-model) */
};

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
	std::string dflash2_model_path; /* DFlash2DraftModel checkpoint directory (--draft-mode dflash2) */
	std::string eagle3_model_path;  /* EAGLE-3 checkpoint directory (--draft-mode eagle3) */

	/* Layer-split options */
	uint32_t  split_layer        = 0;     /* 0 = auto VRAM + bandwidth aware */
	float     hip_vram_budget_gb = 0.0f;  /* HIP VRAM cap (GB) for auto layer/expert split and KV pool; 0 = auto (87.5% of reported VRAM, 28.0 if unreported) */
	float     metal_vram_budget_gb = 0.0f; /* Metal working-set preflight cap (GB); 0 = auto from device recommendedMaxWorkingSetSize (0 if unreported = no check) */
	GpuChoice first_gpu          = GpuChoice::Hip;
	GpuChoice second_gpu         = GpuChoice::Metal;

	/* Expert-split options (Stage 2b.2 MoE) */
	float     expert_ratio = 0.0f; /* Fraction of routed experts on secondary GPU (0 = auto) */

	/* Tiered MoE hot/cold expert cache options (0 = auto fallback if full resident doesn't fit) */
	float moe_cache_gb = 0.0f;     /* Expert cache VRAM budget in GB (0 = auto) */
	uint32_t moe_cache_slots = 0u; /* Explicit resident expert slots per MoE layer (0 = auto) */
	MoeColdTier moe_cold_tier = MoeColdTier::Auto;

	/* Prefill-decode options */
	GpuChoice prefill_gpu = GpuChoice::Hip;
	GpuChoice decode_gpu  = GpuChoice::Metal;
	uint32_t pd_min_prompt_tokens =
		0u; /* 0 = always offload to prefill GPU; CLI defaults to 256 */

	/* Speculative decoding options */
	DraftMode draft_mode   = DraftMode::External;
	GpuChoice draft_gpu    = GpuChoice::Hip;
	GpuChoice target_gpu   = GpuChoice::Metal;
	uint32_t  draft_tokens = 4;
	/*
	 * True once the user chose draft_tokens (--draft-tokens). Without it DraftMode::DFlash2 drafts its whole block:
	 * init() raises draft_tokens to block_size - 1 rather than discarding the drafts beyond the default.
	 */
	bool      draft_tokens_explicit = false;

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
	uint32_t            ngram_min_match          = 4u;
	AdaptiveDraftConfig adaptive_draft{};
	bool                adaptive_draft_explicit   = false;
	bool                spec_calibrate_hold_costs = false;

	/* Runtime & sampling */
	uint32_t    context_len   = 2048;
	uint32_t    max_tokens    = 64;
	/*
	 * Prefill chunk in tokens. Left at kDefaultPrefillChunk (or 0) without prefill_chunk_explicit it is auto-sized
	 * for the device that runs prefill (auto_prefill_chunk_device); a chunk the caller chose is always kept.
	 */
	uint32_t    prefill_chunk = kDefaultPrefillChunk;
	bool        prefill_chunk_explicit = false;
	float       temperature   = 0.0f; /* 0 = greedy */
	float       top_p         = 0.95f;
	uint32_t    top_k         = 40;
	uint64_t    seed          = 42;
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
	bool        wire_f32      = false; /* false = compact FP16 over TB5 */
	bool        force_staged  = false; /* MACRDNA_METAL_FLAG_FORCE_STAGED A/B */
	bool        dump_logits   = false;

	/* Stage 2b.3a / Tier 1B Prefix cache options */
	uint32_t    prefix_cache_slots           = 4u;    /* 0 disables prefix cache */
	size_t      prefix_cache_mb              = 4096u; /* host RAM cap in MiB */
	size_t      prefix_cache_disk_mb         = 0u;    /* persistent SSD cap in MiB (0 = disabled) */
	std::string prefix_cache_dir;                     /* empty = $CINDER_PREFIX_CACHE_DIR or ~/.cache/cinder/prefix-cache */
	uint32_t    prefix_cache_disk_writes_gb  = 20u;   /* rolling 24h SSD write-wear cap in GiB (0 = unlimited) */
	/* Multimodal vision (mmproj / embedded vision.* tensors) */
	std::string     mmproj_path;                             /* optional external mmproj GGUF/safetensors */
	VisionGpuChoice vision_gpu       = VisionGpuChoice::Auto; /* Auto = Metal (Cpu for single-cpu), Disabled = --no-vision */
	size_t          vision_cache_mb  = 512u;                  /* host RAM cap for VisionEmbedCache in MiB */
	size_t audio_vlm_cache_mb =
		kDefaultAudioEmbedCacheMb; /* host RAM cap for AudioEmbedCache in MiB */
	uint32_t        max_pdf_pages    = 16u;
	uint32_t        pdf_dpi          = 150u;
	bool            allow_image_urls = false;                 /* allow http(s) image_url fetches */
	double video_fps = 1.0;                                   /* --video-fps [0.1, 30.0] */
	uint32_t max_video_frames = 32u;                          /* --max-video-frames [1, 128] */
	size_t max_video_bytes = 64u * 1024u * 1024u;     /* --max-video-bytes [1 MiB, 256 MiB] */
	/* Speech-to-text audio upload/decode caps (Whisper) */
	size_t max_audio_bytes = kDefaultMaxAudioBytes;   /* --max-audio-bytes [1 MiB, 256 MiB] */
	uint32_t max_audio_seconds = kDefaultMaxAudioSec; /* --max-audio-seconds [1, 28800] */
	/* Text-to-speech synthesis options (Qwen3-TTS, Orpheus-3B + SNAC, Kokoro-82M) */
	uint32_t max_tts_chars = kDefaultMaxTtsChars;     /* --max-tts-chars [64, 32768] */
	uint32_t max_tts_seconds = kDefaultMaxTtsSec;     /* --max-tts-seconds [1, 1800] */
	std::string snac_model_path;                      /* --snac-model PATH for Orpheus */
	TtsArchOverride tts_arch =
		TtsArchOverride::Auto; /* --tts-arch <auto|qwen3|orpheus|kokoro> */

	uint32_t    cache_history_spacing        = 512u;  /* min token gap to keep superseded checkpoints on SSD (0 = keep all) */
	/* Stage 2b.3b Continuous batching options */
	uint32_t    max_batch_size     = 1u;    /* 1 = single-request FIFO; 2..kMaxBatchSlots = continuous batching */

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
	RecurrentStateFormat state_format             = RecurrentStateFormat::Fp32;
	RecurrentStateFormat cached_state_format      = RecurrentStateFormat::Fp32;
	bool                 cached_state_format_auto = true;

	RecurrentStateFormat resolved_cached_state_format() const
	{
		return cached_state_format_auto ? state_format : cached_state_format;
	}

	/* Load-time in-situ quantization (--weights none|auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4) */
	IsqOptions isq{};

	/* Matrix-core GEMM path selection (applied to every created backend) */
	MatmulPath  matmul_path        = MatmulPath::Auto;

	/*
	 * R9700 HIP Graph decode capture, applied to every HIP backend this engine creates: single-token decode
	 * steps are recorded once and replayed with one graph launch, falling back to eager kernel launches
	 * whenever graphs are unavailable or fail. `false` (--no-hip-graph) turns capture off for this engine
	 * only; CINDER_NO_HIP_GRAPH=1 turns it off for every HIP backend created in the process.
	 */
	bool        enable_hip_graph   = true;

	/* HeadScreen 2-stage exact LM-head pruning & compact top-k handoff */
	HeadScreenMode head_screen     = HeadScreenMode::Auto;

	/*
	 * Lossy 8-bit activations in R9700 HIP matrix-core prefill (EXL3 and FITQ, --fast-prefill). Off by default:
	 * prefill GEMMs then stage activations as FP16, matching the exactness gates. Only prompt-sized forwards take it:
	 * the backend threshold is kept above the widest speculative verify pass and batched decode.
	 */
	bool        fast_prefill       = false;

	/* HIP paths */
	std::string hip_lib_path;
	std::string hsaco_path;
	/*
	 * CUDA Graph decode capture and runtime options (applied to single-cuda backends).
	 * `false` (--no-cuda-graph) disables capture for this engine; CINDER_NO_CUDA_GRAPH=1
	 * disables capture for every CUDA backend created in the process.
	 */
	float       cuda_vram_budget_gb = 0.0f; /* CUDA VRAM cap (GB) for KV pool sizing; 0 = auto (87.5% of reported VRAM, 21.0 if unreported) */
	bool        enable_cuda_graph   = true;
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

struct LoraRequestItem {
	std::string name;
	float scale = 1.0f;
	bool has_scale = false; /* false = use adapter's registered default_scale */
};

struct LoadedLoraInfo {
	uint32_t id = 0u;
	std::string name;
	std::string path;
	LoraFormat format = LoraFormat::HfPeft;
	float default_scale = 1.0f;
	bool default_active = false;
	uint32_t rank_max = 0u;
	size_t target_count = 0u;
	size_t memory_bytes = 0u;
	bool draining = false;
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
	return std::max<uint32_t>(o.draft_tokens, hybrid ? o.hybrid_draft.max_verify_window : 0u) + 1u;
}

/*
 * Log-probability of one sampled token. It is the log-softmax of the very logits row the token was
 * sampled from: after frequency/presence penalties, logit_bias and the grammar mask, before temperature,
 * top-k and top-p, so grammar-forbidden tokens (-inf) are never counted. `logprob` is -inf only when the
 * sampled token's own logit is -inf. `top` lists the most likely tokens sorted by descending probability
 * (lower token id first on ties) and never contains a -inf entry.
 */
struct TokenLogprob {
	int32_t token_id = -1;
	float   logprob  = 0.0f;
	float   entropy  = 0.0f; /* Shannon entropy H = -sum(p * ln(p)) in nats over finite logits */
	std::vector<std::pair<int32_t, float>> top; /* sorted desc, size <= top_logprobs */
};

struct GenerateRequest {
	std::vector<int32_t> prompt_ids;
	uint32_t             max_tokens            = 64u;
	uint32_t             prefix_checkpoint_pos = 0u; /* optional system-prompt boundary */

	/* Multimodal: decoded images/videos, per-item detail, and expanded placeholder spans in prompt_ids. */
	std::vector<DecodedImage>       images;
	std::vector<VisionDetailLevel>  image_details;
	std::vector<DecodedVideo> videos;
	std::vector<VisionDetailLevel> video_details;
	std::vector<VisionImageSpan>    image_spans;
	/* Multimodal audio-in-VLM: decoded 16 kHz mono PCM clips and expanded placeholder spans. */
	std::vector<DecodedAudio> audios;
	std::vector<AudioVlmSpan> audio_spans;
	/* Optional collision-free PrefixCache key tokens (same length as prompt_ids); built by the engine when media or LoRAs are present. */
	std::vector<int32_t>            prefix_key_ids;
	/* Optional caller-supplied prefix cache namespace key (0..256 bytes); isolates PrefixCache entries. */
	std::string                     prompt_cache_key;
	/* Optional OpenAI Predicted Outputs token IDs and optional </think> token ID to gate activation. */
	std::vector<int32_t>            prediction_ids;
	int32_t                         prediction_think_close_id = -1;
	/* Optional soft batch-slot affinity (-1 = auto, 0..max_batch_slots()-1 = prefer that slot). */
	int32_t                         preferred_slot = -1;

	/* Optional per-request runtime LoRA selection. When has_explicit_loras is false, default-active startup adapters apply. */
	std::vector<LoraRequestItem> loras;
	bool has_explicit_loras = false;

	/* Optional per-request sampling overrides (negative / 0 = use EngineOptions default) */
	float    temperature    = -1.0f;
	float    top_p          = -1.0f;
	int32_t  top_k          = -1;
	uint64_t seed           = 0u;
	bool     has_seed       = false;
	float min_p = -1.0f;                      /* negative = EngineOptions default */
	float typical_p = -1.0f;                  /* negative = EngineOptions default */
	float repeat_penalty = -1.0f;             /* negative = EngineOptions default */
	int32_t repeat_last_n = -2;               /* -2 = EngineOptions default */
	float xtc_probability = -1.0f;            /* negative = EngineOptions default */
	float xtc_threshold = -1.0f;              /* negative = EngineOptions default */
	float dry_multiplier = -1.0f;             /* negative = EngineOptions default */
	float dry_base = -1.0f;                   /* negative = EngineOptions default */
	uint32_t dry_allowed_length = UINT32_MAX; /* UINT32_MAX = EngineOptions default */
	int32_t dry_penalty_last_n = -2;          /* -2 = EngineOptions default */
	std::vector<std::string> dry_sequence_breakers;
	bool has_dry_sequence_breakers = false;

	/*
	 * OpenAI sampling parity. frequency_penalty / presence_penalty (each in [-2, 2]) subtract
	 * freq * count + pres from the logit of every token generated so far; logit_bias (<= 256 entries,
	 * |bias| <= 100, ids in [0, vocab)) adds a fixed offset per token id. Both are applied to the host
	 * logits row strictly before the grammar constraint masks it, so a grammar-forbidden token stays -inf.
	 * include_logprobs / top_logprobs (<= 20) report the log-probabilities of every visible sampled token
	 * through BatchSubmitItem::on_logprob. A request that uses any of them decodes through the standard
	 * batched path (never solo speculative decoding), so every row is exactly the one its token is sampled
	 * from.
	 */
	float    frequency_penalty = 0.0f;
	float    presence_penalty  = 0.0f;
	std::vector<std::pair<int32_t, float>> logit_bias;
	bool     include_logprobs  = false;
	uint32_t top_logprobs      = 0u;

	std::vector<std::string> stop_strings;
	std::atomic<bool>       *cancel_flag = nullptr;

	/*
	 * Optional per-request grammar constraint (structured outputs / forced tool
	 * calls). Applied to the host logits row before every sampled token; such
	 * requests never take the solo speculative path.
	 */
	std::shared_ptr<TokenConstraint> constraint;

	/* Optional per-request interpretability capture / intervention plan (null = inactive fast path). */
	std::shared_ptr<const scope::ScopePlan> scope_plan;
};

struct RunStats {
	uint32_t prompt_tokens      = 0;
	uint32_t generated_tokens   = 0;
	double   prefill_ms         = 0.0;
	double   decode_ms          = 0.0;
	double   handoff_total_us   = 0.0;
	uint64_t handoff_count      = 0;
	double   state_transfer_ms  = 0.0;
	size_t   state_transfer_bytes = 0;

	/* Prefix cache stats (Stage 2b.3a) */
	bool     prefix_cache_hit        = false;
	uint32_t cached_prompt_tokens    = 0;
	uint32_t cache_created_tokens =
		0; /* prompt tokens newly stored (or extended) in the PrefixCache by this request */
	uint32_t prefill_tokens_computed = 0;
	bool     cancelled               = false;
	bool     stopped_by_sequence     = false;
	std::string matched_stop;

	/* Speculative stats */
	uint64_t spec_drafted       = 0;
	uint64_t spec_accepted      = 0;
	uint64_t spec_rounds        = 0;
	bool     spec_zero_replay   = false;

	/* OpenAI Predicted Outputs stats */
	uint64_t accepted_prediction_tokens = 0u;
	uint64_t rejected_prediction_tokens = 0u;

	/* Expert-split stats */
	uint64_t expert_split_active_layers = 0;
	uint64_t expert_split_skip_layers   = 0;
	uint32_t expert_split_count         = 0; /* Experts hosted on secondary GPU */

	bool     shared_zero_copy   = false;
	std::vector<int32_t> generated_ids;
	std::vector<float>   last_logits; /* populated when dump_logits == true */

	double prefill_tok_s() const
	{
		return prefill_ms > 0.0 ? (static_cast<double>(prompt_tokens) * 1e3 / prefill_ms) : 0.0;
	}
	double decode_tok_s() const
	{
		return (decode_ms > 0.0 && generated_tokens > 1u)
			       ? (static_cast<double>(generated_tokens - 1u) * 1e3 / decode_ms)
			       : 0.0;
	}
	double mean_handoff_us() const
	{
		return handoff_count > 0 ? (handoff_total_us / static_cast<double>(handoff_count)) : 0.0;
	}
	double spec_accept_rate() const
	{
		return spec_drafted > 0 ? (static_cast<double>(spec_accepted) / static_cast<double>(spec_drafted)) : 0.0;
	}
};

using TokenCallback = std::function<void(int32_t token_id, const std::string &piece)>;

/*
 * Per-token log-probabilities of a request with include_logprobs. Called once for every sampled token that
 * contributes visible text (EOS and tokens swallowed by a stop sequence are skipped), in generation order,
 * strictly before the TokenCallback call that delivers the text containing the token's last byte.
 */
using TokenLogprobCallback = std::function<void(int32_t token_id, const TokenLogprob &lp)>;

/* Optional per-request interpretability observers (active when req.scope_plan is active). */
using ScopePrefillCallback = std::function<void(uint32_t tokens_read)>;
using ScopeTokenCallback   = std::function<void(const scope::ScopeTokenEvent &ev)>;

/*
 * HIP VRAM budget in GB for auto placement: `requested_gb` when > 0, otherwise 87.5% of the reported HIP VRAM
 * (GiB), or 28.0 when the runtime reports none (hip_total_vram_bytes == 0).
 */
float resolve_auto_hip_budget_gb(float requested_gb, uint64_t hip_total_vram_bytes);
float resolve_auto_cuda_budget_gb(float requested_gb, uint64_t cuda_total_vram_bytes);

/*
 * Metal working-set budget in bytes for the placement preflight: `requested_gb` (GB) when finite and > 0,
 * otherwise 90% of the device's recommendedMaxWorkingSetSize (headroom for the OS, host allocations and DMA
 * slabs), or 0 when the device reports none (no preflight clamp).
 */
uint64_t resolve_metal_budget_bytes(float requested_gb, uint64_t recommended_ws_bytes);

/*
 * Fails with -ENOMEM and an actionable message in `err` when a nonzero Metal budget is smaller than the Metal
 * side's estimated weights + state + scratch; a zero budget (unknown) or an estimate within it returns 0.
 * `mode`, `split_layer` and `expert_ratio` give the message the placement that produced the estimate.
 */
int check_metal_working_set_preflight(uint64_t estimated_metal_bytes,
				      uint64_t metal_budget_bytes,
				      ExecMode mode,
				      uint32_t split_layer,
				      float expert_ratio,
				      std::string *err);

/*
 * Auto prefill chunk sizing (exposed for unit testing). A chunk left at its default is raised on the device
 * that runs prefill, within that device's free memory:
 *   1. auto_prefill_chunk_device(): which device that is for the mode (None keeps the default chunk);
 *   2. auto_prefill_chunk_ceiling(): the largest chunk worth trying on it for the model;
 *   3. fit_auto_prefill_chunk(): the largest power of two up to the ceiling whose activation scratch beyond the
 *      default chunk's fits a quarter of the device's free memory (`headroom_bytes`);
 *   4. once the model is loaded, clamp_auto_prefill_chunk() to ComputeBackend::max_grouped_moe_prefill_tokens().
 */
enum class AutoChunkDevice : uint32_t { None = 0, Hip, Metal };

AutoChunkDevice auto_prefill_chunk_device(const EngineOptions &opts);
uint32_t        auto_prefill_chunk_ceiling(AutoChunkDevice device, const ModelConfig &cfg);
uint32_t auto_prefill_chunk_ceiling(AutoChunkDevice device, const ModelConfig &cfg,
                                    const CalibratedEngineOverrides &cal);
void apply_calibration_overrides_to_options(const CalibratedEngineOverrides &ov,
                                            const CalibrationExplicitFlags &explicit_flags,
                                            EngineOptions &opts);
void maybe_load_engine_calibration(const ModelStore &store, const ModelConfig &cfg,
                                   EngineOptions &opts);
uint32_t        fit_auto_prefill_chunk(uint32_t ceiling,
				       uint64_t headroom_bytes,
				       const std::function<uint64_t(uint32_t)> &scratch_bytes);
uint32_t        clamp_auto_prefill_chunk(uint32_t chunk, uint32_t backend_cap_tokens);

/*
 * Per-device activation scratch estimate for one backend: `experts_only` for an expert-split secondary,
 * `has_head` when it owns the LM head (exposed for unit testing).
 */
uint64_t estimate_scratch_vram_bytes(const ModelConfig &cfg, const EngineOptions &opts,
                                     bool experts_only, bool has_head, uint32_t ctx_len);

/* Auto-placement resolvers (exposed for unit testing). */
uint32_t resolve_split_layer(const ModelStore &store,
			     const ModelConfig &cfg,
			     const EngineOptions &opts);
uint32_t resolve_prefill_accel_split_layer(const ModelStore &store, const ModelConfig &cfg,
                                           const EngineOptions &opts,
                                           uint64_t prefill_budget_bytes);
uint32_t resolve_hip_experts(const ModelStore &store,
			     const ModelConfig &cfg,
			     const EngineOptions &opts);

/* Prefill progress: tokens of the prompt processed so far (cached ones included), the prompt size and the cached part. */
using PrefillProgressCallback = std::function<void(uint32_t processed_tokens, uint32_t total_tokens,
                                                   uint32_t cached_tokens)>;

/*
 * Per-request multimodal state built once by DualGpuEngine::submit_batch_request() (never for text-only
 * requests): encoded embeddings per image span (shared with VisionEmbedCache), explicit 3D MRoPE
 * coordinates for every prompt row (Qwen-VL style models) and the scalar decode offset.
 */
struct PreparedVision {
	uint32_t                                         d_model = 0u;
	std::vector<VisionImageSpan>                     spans;
	std::vector<std::shared_ptr<const VisionOutput>> outputs;       /* parallel to spans */
	std::vector<AudioVlmSpan> audio_spans;
	std::vector<std::shared_ptr<const AudioVlmOutput>>
		audio_outputs; /* parallel to audio_spans */
	std::vector<int32_t>                             mrope_pos_3d;  /* [n_prompt * 3] or empty */
	int32_t                                          mrope_delta = 0;
	/* Gemma 4 SWA blockwise bidirectional attention spans: [n_prompt] max_k_pos per prompt
	 * token (empty when strictly causal) and sorted disjoint [start, end) span intervals. */
	std::vector<uint32_t> bidir_max_k;
	std::vector<std::pair<uint32_t, uint32_t>> bidir_spans;
};

struct BatchSubmitItem {
	GenerateRequest      req;
	std::shared_ptr<const PreparedVision>
		vision; /* set by submit_batch_request() when multimodal media is present */
	std::vector<ActiveLoraBinding>
		resolved_loras; /* resolved & ref-counted by submit_batch_request() */
	uint64_t lora_sig =
		0u; /* non-zero deterministic hash of resolved_loras for KV/prefix isolation */
	uint64_t prompt_cache_salt =
		0u; /* non-zero deterministic hash of req.prompt_cache_key for KV/prefix isolation */
	TokenCallback        on_token;
	TokenLogprobCallback on_logprob;       /* optional; only called when req.include_logprobs */
	ScopePrefillCallback on_scope_prefill; /* optional; prefill progress for scope observers */
	ScopeTokenCallback   on_scope_token;   /* optional; per-token telemetry for scope observers */
	PrefillProgressCallback
		on_prefill_progress; /* optional; after each prefill chunk and once on a prefix-cache hit */
	std::function<void(int rc, const RunStats &stats, const std::string &err)> on_done;
};

struct BatchRuntimeStatus {
	uint32_t active_slots     = 0u;
	uint32_t max_slots        = 1u;
	uint32_t decoding_slots   = 0u;
	uint32_t prefilling_slots = 0u;
	uint32_t pending_slots    = 0u; /* queued in batcher pending_ + preempted_ */
	bool     spec_mode_active = false;
};

struct BatchSlotStatus {
	uint32_t id              = 0u;
	bool     is_processing   = false;
	uint32_t n_ctx           = 0u;
	uint64_t id_task         = 0u;
	uint32_t n_past          = 0u;
	uint32_t n_decoded       = 0u;
	bool     has_snapshot    = false;
	uint32_t snapshot_tokens = 0u;
};

struct KvPoolRuntimeStats {
	KvPoolStats pool;
	uint64_t    preemptions = 0u;
};

struct ScoreSequenceOptions {
	std::shared_ptr<const scope::ScopePlan> scope_plan;
	uint32_t                                score_start_pos = 0u; /* first token position in [0, all_tokens.size()-1) whose logits are scored */
	uint32_t                                top_k           = 10u; /* 0..10 top choices per scored position */
	const std::atomic<bool>                *cancel_flag     = nullptr;
	/* Invoked before and after each chunk with (done_tokens, next_tokens, total_feed_tokens). */
	std::function<void(uint32_t done_tokens, uint32_t next_tokens, uint32_t total_tokens)> on_progress;
};

struct ScoreSequenceResult {
	std::vector<int32_t>              target_ids;      /* all_tokens[pos + 1] for each scored position */
	std::vector<float>                target_logprobs; /* exact log-softmax probability of target_ids[j] */
	std::vector<std::vector<int32_t>> top_ids;         /* [j][<=top_k], descending logprob */
	std::vector<std::vector<float>>   top_logprobs;    /* [j][<=top_k], descending logprob */
};

struct RerankOptions {
	std::string instruction; /* Optional task instruction for causal rerankers */
	bool raw_scores = false; /* false: sigmoid probability in [0,1]; true: raw logit */
	const std::atomic<bool> *cancel_flag = nullptr;
};

struct RerankResult {
	std::vector<float> scores; /* Parallel to input documents */
	uint64_t prompt_tokens = 0u;
};

class DualGpuEngine {
public:
	DualGpuEngine();
	~DualGpuEngine();

	DualGpuEngine(const DualGpuEngine &) = delete;
	DualGpuEngine &operator=(const DualGpuEngine &) = delete;

	int  init(const EngineOptions &opts, std::string *err = nullptr);
	void shutdown();

	const ModelConfig &config() const { return cfg_; }
	const Tokenizer   &tokenizer() const { return tok_; }
	const EngineOptions &options() const { return opts_; }
	bool               is_zero_copy() const { return shared_zero_copy_; }
	uint32_t embedding_dim() const
	{
		return encoder_output_dim(cfg_);
	}
	ModelTask model_task() const
	{
		return cfg_.encoder.task;
	}
	uint32_t           max_batch_slots() const { return effective_slots_; }
	uint32_t           effective_kv_seq_limit() const
	{
		return (effective_kv_seq_limit_ > 0u) ? effective_kv_seq_limit_ : opts_.context_len;
	}
	PrefixCacheStats   prefix_cache_stats() const;
	void               clear_prefix_cache();

	bool                  has_vision() const { return vision_backend_ != nullptr; }
	const VisionConfig   &vision_config() const { return vision_cfg_; }
	std::string           vision_device_name() const;
	size_t                vision_memory_bytes() const;
	VisionEmbedCacheStats vision_embed_cache_stats() const;

	bool has_audio_vlm() const
	{
		return audio_vlm_backend_ != nullptr;
	}
	const AudioVlmConfig &audio_vlm_config() const
	{
		return cfg_.audio_vlm;
	}
	std::string audio_vlm_device_name() const;
	size_t audio_vlm_memory_bytes() const;
	AudioEmbedCacheStats audio_embed_cache_stats() const;
	void set_active_jlens(std::shared_ptr<const scope::LoadedJlens> jlens);
	std::shared_ptr<const scope::LoadedJlens> active_jlens() const;

	int generate(const std::vector<int32_t> &prompt_ids,
		     uint32_t max_tokens,
		     RunStats &stats,
		     const TokenCallback &on_token = nullptr,
		     std::string *err = nullptr);

	int generate(const GenerateRequest &req,
		     RunStats &stats,
		     const TokenCallback &on_token = nullptr,
		     std::string *err = nullptr);

	/*
	 * Pooled final hidden state of `ids` (the model's last layer output after the output norm / mHC head,
	 * before lm_head) for POST /v1/embeddings. Mean pooling averages every token's row, LastToken keeps the
	 * final one; l2_normalize scales the result to unit length. `out` receives d_model floats.
	 *
	 * Runs the sequence through slot 0 of the primary (and secondary in layer-split) backend and resets it
	 * afterwards, without touching the prefix cache. It must be called from the thread that drives
	 * step_batch() while no request is in flight (-EBUSY otherwise): the server's worker loop drains the
	 * engine first, so an embedding can never collide with an active generation slot.
	 */
	int embed_sequence(const std::vector<int32_t> &ids, EmbedPoolMode pool, bool l2_normalize,
	                   std::vector<float> &out, std::string *err = nullptr,
	                   const std::vector<int32_t> *token_type_ids = nullptr);

	/*
	 * Score `documents` against `query` for POST /v1/rerank.
	 * Cross-encoder models (BERT / XLM-R / ModernBERT) run bidirectional pair classification;
	 * causal models (Qwen3-Reranker / general LLMs) score P(yes)/(P(yes)+P(no)) with shared-query
	 * KV prefix reuse across documents when the model is pure full-attention.
	 * Rejects dedicated non-reranker embedding models with -ENOTSUP.
	 */
	int rerank_documents(const std::string &query, const std::vector<std::string> &documents,
	                     const RerankOptions &opts, RerankResult &out,
	                     std::string *err = nullptr);

	/*
	 * Teacher-forced chunked sequence scoring for PLE/Engram counterfactual lookup
	 * (POST /scope/api/lookup) and offline concept reader sweeps. Feeds `all_tokens[0..N-2]`
	 * on slot 0 (idle engine, zero prefix-cache pollution) with optional `opts.scope_plan`
	 * (e.g. `disable_lookup = true`), scoring `all_tokens[pos + 1]` for every position
	 * `pos` in `[opts.score_start_pos, N - 1)`.
	 */
	int score_sequence(const std::vector<int32_t> &all_tokens,
			   const ScoreSequenceOptions &opts,
			   ScoreSequenceResult &out,
			   std::string *err = nullptr);

	/*
	 * Idle-engine calibration benchmarks executed on slot 0 without touching the
	 * prefix cache (-EBUSY while batch work is active).
	 *  - benchmark_prefill_chunk: times chunked prefill of `tokens` using `chunk_size`
	 *    (<= opts_.prefill_chunk) and `matmul_path`, restoring the original matmul path.
	 *  - benchmark_verify_window: prefills `prefix_tokens` once and times single-pass
	 *    M-row verify forwards (including full-row lm_head logits) at fixed KV offset.
	 */
	int benchmark_prefill_chunk(const std::vector<int32_t> &tokens, uint32_t chunk_size,
	                            MatmulPath matmul_path, uint32_t warmup_runs,
	                            uint32_t timed_runs, double &out_median_ms,
	                            std::string *err = nullptr);
	int benchmark_verify_window(const std::vector<int32_t> &prefix_tokens, uint32_t m_rows,
	                            uint32_t warmup_runs, uint32_t timed_runs,
	                            double &out_median_ms, std::string *err = nullptr);
	/*
	 * Teacher-forced hidden-state harvesting for offline concept learning and Jacobian
	 * lens fitting. Prefills `[0, opts.harvest_start_pos)` in chunks without capture,
	 * then captures collapsed `d_model`-wide post-layer hidden states at each harvested
	 * position `pos` (every `opts.stride` tokens) across `opts.layers` (default all
	 * depth layers `[0..n_depth-1]`), plus optional final-layer logits when
	 * `opts.need_logits` is true. Runs on slot 0 while the engine is idle (-EBUSY
	 * otherwise) without polluting the prefix cache.
	 */
	struct HarvestHiddenOptions {
		uint32_t                                harvest_start_pos = 0u;
		uint32_t                                stride            = 1u;
		std::vector<uint32_t>                   layers; /* empty => all depth layers */
		bool                                    need_logits       = false;
		std::shared_ptr<const scope::ScopePlan> base_plan; /* optional steering / disable_lookup */
		std::atomic<bool>                      *cancel_flag       = nullptr;
		std::function<void(uint32_t done, uint32_t total)> on_progress;
	};
	using HarvestTokenCallback = std::function<bool(uint32_t pos,
							int32_t next_token_id,
							const float *layer_hidden_d,
							const float *final_logits)>;
	int harvest_hidden_sequence(const std::vector<int32_t> &all_tokens,
				    const HarvestHiddenOptions &opts,
				    const HarvestTokenCallback &on_token,
				    std::string *err = nullptr);

	/*
	 * Batched projection of `n_rows` collapsed `d_model`-wide hidden states through
	 * the head backend's final output norm and `lm_head` into `[n_rows, vocab_size]`
	 * FP32 logits (used for held-out J-lens `hit@10` evaluation).
	 */
	int project_hidden_to_logits(const float *d_model_rows,
				     uint32_t n_rows,
				     float *logits_out,
				     std::string *err = nullptr);


	/*
	 * Format-agnostic single-row extraction of the output projection (`output.weight` or
	 * tied `token_embd.weight`) plus optional `output_norm.weight` (when !cfg_.has_mhc())
	 * for J-lens word-vector synthesis. Routes through QuantCpuOps::dequant_row.
	 */
	int extract_lm_head_row(int32_t token_id,
				std::vector<float> &lm_row_out,
				std::vector<float> &output_norm_out,
				std::string *err = nullptr) const;

	/* Runtime LoRA adapter registry (load/unload must run on the scheduler/worker thread or before batching). */
	int load_lora(const std::string &name, const std::string &path, float default_scale,
	              bool default_active, std::string *err = nullptr);
	int unload_lora(const std::string &name, std::string *err = nullptr);
	std::vector<LoadedLoraInfo> list_loras() const;

	/* Stage 2b.3b continuous batching API */
	int                submit_batch_request(BatchSubmitItem item);
	bool               step_batch(std::string *err = nullptr, bool has_external_waiters = false);
	const std::string &fit_reason() const { return fit_reason_; }
	void               cancel_all_batch_requests();
	BatchRuntimeStatus           batch_status() const;
	std::vector<BatchSlotStatus> list_slot_statuses() const;
	std::array<uint8_t, 16>      prefix_namespace_hash() const { return prefix_ns_hash_; }
	bool                         prefix_portable_pure_kv() const { return prefix_portable_pure_kv_; }
	int get_slot_snapshot(uint32_t slot_id, std::shared_ptr<const PrefixCacheEntry> &out) const;
	int install_slot_snapshot(uint32_t slot_id, std::vector<int32_t> tokens,
	                          StateSnapshot primary, StateSnapshot secondary,
	                          uint32_t &out_tokens);
	int erase_slot_snapshot(uint32_t slot_id, uint32_t &out_erased_tokens);
	KvPoolRuntimeStats kv_pool_stats() const;
	KvSwapStats kv_swap_stats() const;
	MoeCacheStats moe_cache_stats() const;
	LayerSplitPipeStats layer_split_pipe_stats() const;
	/* Unit-testing hooks for multi-slot speculative verification, hold-cost curves & fault injection. */
	void debug_set_force_verify_batched_enotsup(bool enable);
	bool debug_slot_hold_curve(uint32_t slot_id, SpecHoldCostCurve &out_curve,
	                           uint32_t *out_current_k = nullptr) const;
	std::unique_ptr<ComputeBackend>
	debug_swap_primary_backend(std::unique_ptr<ComputeBackend> be);

private:
	struct ExecState;

	EngineOptions               opts_;
	std::unique_ptr<ModelStore> store_;
	std::unique_ptr<ModelStore> draft_store_;
	ModelConfig                 cfg_;
	ModelConfig                 draft_cfg_;
	Tokenizer                   tok_;
	EncoderHeadWeights encoder_heads_;
	std::unique_ptr<PrefixCache> prefix_cache_;
	std::array<uint8_t, 16>      prefix_ns_hash_{};
	bool                         prefix_portable_pure_kv_ = false;
	std::unique_ptr<KvSwapStore> kv_swap_store_;
	std::unique_ptr<ExecState>   exec_;

	VisionConfig                      vision_cfg_;
	std::unique_ptr<VisionBackend>    vision_backend_;
	std::array<uint8_t, 16>           vision_model_fp_{};
	std::unique_ptr<VisionEmbedCache> vision_embed_cache_;
	std::mutex                        vision_encode_mu_; /* serializes ViT encodes across submitting threads */
	int prepare_vision_request(BatchSubmitItem &item, std::string *err);

	std::unique_ptr<AudioVlmBackend> audio_vlm_backend_;
	std::unique_ptr<AudioEmbedCache> audio_embed_cache_;
	std::mutex audio_encode_mu_; /* serializes AudioVlm encodes across submitting threads */
	int prepare_audio_vlm_request(BatchSubmitItem &item, std::string *err);
	bool                        shared_zero_copy_ = false;
	uint32_t                    effective_slots_  = 1u;

	macrdna_metal_ctx_t  *mctx_      = nullptr;
	macrdna_metal_buf_t  *shared_    = nullptr;
	macrdna_metal_ring_t *ring_      = nullptr;

	std::unique_ptr<ComputeBackend> primary_;   /* single / first / prefill / target / expert-primary */
	std::unique_ptr<ComputeBackend> secondary_; /* second / decode / draft / expert-worker */
	/*
	 * Speculative MTP / DFlash2 / EAGLE-3 with draft_gpu == target_gpu: one backend loads the target plus its embedded
	 * MTP block (or the DFlash2 / EAGLE-3 sidecar), secondary_ stays null and the draft side runs through draft_backend().
	 */
	bool                            same_gpu_spec_ = false;
	std::vector<uint32_t>           dflash2_tap_layers_; /* target_layer_ids of the DFlash2 checkpoint (tap capture) */
	std::vector<uint32_t>
		eagle3_tap_layers_; /* resolved target tap layer IDs for EAGLE-3 (tap capture) */
	SpecHoldCostCurve               spec_hold_cost_curve_{}; /* shared empirical verify/draft cost curve */

	mutable std::mutex              kv_stats_mu_;
	KvPoolStats                     cached_kv_stats_{};
	MoeCacheStats cached_moe_cache_stats_{};
	LayerSplitPipeStats cached_ls_pipe_stats_{};
	mutable std::mutex                        jlens_mu_;
	std::shared_ptr<const scope::LoadedJlens> active_jlens_;

	/* Multi-adapter runtime LoRA registry */
	struct RegisteredLora {
		uint32_t id = 0u;
		std::string name;
		std::string path;
		LoraFormat format = LoraFormat::HfPeft;
		float default_scale = 1.0f;
		bool default_active = false;
		uint32_t rank_max = 0u;
		size_t target_count = 0u;
		size_t memory_bytes = 0u;
		std::array<uint8_t, 16> fingerprint{};
		bool draining = false;
		uint32_t active_refs = 0u;
	};
	mutable std::mutex lora_mu_;
	std::vector<RegisteredLora> lora_registry_;
	uint32_t next_lora_id_ = 1u;
	std::atomic<uint64_t> lora_generation_{0u};

	int resolve_request_loras(const GenerateRequest &req,
	                          std::vector<ActiveLoraBinding> &out_bindings, uint64_t &out_sig,
	                          std::string *err);
	void release_request_loras(std::vector<ActiveLoraBinding> &bindings);
	std::vector<ActiveLoraBinding> default_active_loras() const;
	void sweep_draining_loras();
	uint32_t                        effective_kv_seq_limit_ = 0u;
	uint32_t                        compute_effective_kv_seq_limit() const;
	void                            refresh_kv_pool_stats();

	uint32_t resolved_split_layer_        = 0;
	std::string fit_reason_;
	std::vector<Inkling2VisitSegment> inkling2_segments_;
	uint32_t resolved_hip_experts_        = 0;
	size_t   expert_in_offset_            = 0;
	size_t   expert_route_offset_         = 0;
	size_t   expert_out_offset_           = 0;
	size_t   prefill_decode_slot_stride_  = 0;

	std::unique_ptr<ComputeBackend> make_backend(GpuChoice choice, std::string *err);
	ComputeBackend *draft_backend() const { return secondary_ ? secondary_.get() : primary_.get(); }
	void sync_backends();
	int alloc_shared_arena(size_t arena_bytes,
			       uint32_t slot_count,
			       size_t slot_stride,
			       std::string *err);

	/* Unified N = 1..kMaxBatchSlots execution state helpers (defined in scheduler_exec.cpp) */
	void     init_exec_state();
	void     destroy_exec_state();
	bool     exec_has_work() const;
	bool exec_pd_active() const;
	uint64_t exec_preemptions_total() const;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SCHEDULER_H */
