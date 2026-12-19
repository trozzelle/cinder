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
#include "engine_config.h"
#include "engine_options.h"
#include "kv_swap_store.h"
#include "lora.h"
#include <macrdna/metal.h>
#include <macrdna/metal_ring.h>
#include "model_config.h"
#include "encoder_model.h"
#include "inkling2_model.h"
#include "draft_hybrid.h"
#include "spec_adaptive.h"
#include "spec_drafter.h"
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
 *   4. once the model is loaded, clamp_auto_prefill_chunk() to MoeCacheCapability::max_grouped_moe_prefill_tokens().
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
	bool debug_kv_block_bounds(uint32_t &out_total, uint32_t &out_max,
	                           uint32_t &out_avail) const;
	std::unique_ptr<ComputeBackend>
	debug_swap_primary_backend(std::unique_ptr<ComputeBackend> be);
	std::unique_ptr<ComputeBackend>
	debug_swap_secondary_backend(std::unique_ptr<ComputeBackend> be);

	MetalRuntime *ensure_snac_metal_rt(std::string *err = nullptr)
	{
		return ensure_metal_rt_for(snac_metal_rt_, "cinder-snac", err);
	}
	HipRuntime *ensure_snac_hip_rt(std::string *err = nullptr)
	{
		return ensure_hip_rt_for(snac_hip_rt_, err);
	}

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

	macrdna_metal_ctx_t *mctx_ = nullptr;
	bool mctx_owned_ = false;

	VisionConfig                      vision_cfg_;
	std::unique_ptr<MetalRuntime> vision_metal_rt_;
	std::unique_ptr<HipRuntime> vision_hip_rt_;
	std::unique_ptr<VisionBackend>    vision_backend_;
	std::array<uint8_t, 16>           vision_model_fp_{};
	std::unique_ptr<VisionEmbedCache> vision_embed_cache_;
	std::mutex                        vision_encode_mu_; /* serializes ViT encodes across submitting threads */
	int prepare_vision_request(BatchSubmitItem &item, std::string *err);

	std::unique_ptr<MetalRuntime> audio_vlm_metal_rt_;
	std::unique_ptr<HipRuntime> audio_vlm_hip_rt_;
	std::unique_ptr<AudioVlmBackend> audio_vlm_backend_;
	std::unique_ptr<MetalRuntime> snac_metal_rt_;
	std::unique_ptr<HipRuntime> snac_hip_rt_;
	std::unique_ptr<AudioEmbedCache> audio_embed_cache_;
	std::mutex audio_encode_mu_; /* serializes AudioVlm encodes across submitting threads */
	int prepare_audio_vlm_request(BatchSubmitItem &item, std::string *err);
	bool                        shared_zero_copy_ = false;
	uint32_t                    effective_slots_  = 1u;

	macrdna_metal_buf_t  *shared_    = nullptr;
	macrdna_metal_ring_t *ring_      = nullptr;

	std::unique_ptr<ComputeBackend> primary_;   /* single / first / prefill / target / expert-primary */
	std::unique_ptr<ComputeBackend> secondary_; /* second / decode / draft / expert-worker */
	/*
	 * Speculative MTP / DFlash2 / EAGLE-3 with draft_gpu == target_gpu: one backend loads the target plus its embedded
	 * MTP block (or the DFlash2 / EAGLE-3 sidecar), secondary_ stays null and the draft side runs through draft_backend().
	 */
	bool                            same_gpu_spec_ = false;
	std::vector<uint32_t> sidecar_tap_layers_; /* target tap layer IDs for DFlash2 / EAGLE-3 */
	std::unique_ptr<SpecDrafter>
		spec_drafter_; /* unified speculative drafter (ExecMode::Speculative) */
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

	int ensure_metal_ctx(std::string *err);
	MetalRuntime *ensure_metal_rt_for(std::unique_ptr<MetalRuntime> &slot,
	                                  const char *residency_label, std::string *err = nullptr);
	HipRuntime *ensure_hip_rt_for(std::unique_ptr<HipRuntime> &slot,
	                              std::string *err = nullptr);
	MetalRuntime *ensure_vision_metal_rt(std::string *err = nullptr)
	{
		return ensure_metal_rt_for(vision_metal_rt_, "cinder-vision", err);
	}
	HipRuntime *ensure_vision_hip_rt(std::string *err = nullptr)
	{
		return ensure_hip_rt_for(vision_hip_rt_, err);
	}
	MetalRuntime *ensure_audio_vlm_metal_rt(std::string *err = nullptr)
	{
		return ensure_metal_rt_for(audio_vlm_metal_rt_, "cinder-audio-vlm", err);
	}
	HipRuntime *ensure_audio_vlm_hip_rt(std::string *err = nullptr)
	{
		return ensure_hip_rt_for(audio_vlm_hip_rt_, err);
	}
	std::unique_ptr<ComputeBackend> make_backend(GpuChoice choice, std::string *err);
	ComputeBackend *draft_backend() const { return secondary_ ? secondary_.get() : primary_.get(); }
	void sync_backends();
	void rebuild_spec_drafter();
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
