/*
 * Cinder Stage 2b.1 / 2b.2: engine/scheduler.h
 *
 * DualGpuEngine orchestrating all 6 execution modes (single-metal, single-hip,
 * layer-split, expert-split, speculative [external & native MTP], prefill-decode)
 * plus single-cpu reference over ComputeBackend + Stage 2a libcinder_metal /
 * cinder_metal_ring.
 */
#ifndef CINDER_ENGINE_SCHEDULER_H
#define CINDER_ENGINE_SCHEDULER_H

#include "backend.h"
#include "cinder_metal.h"
#include "cinder_metal_ring.h"
#include "model_config.h"
#include "model_store.h"
#include "tokenizer.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace cinder {

class PrefixCache;
class ContinuousBatcher;

struct PrefixCacheStats {
	size_t   entries      = 0u;
	size_t   bytes        = 0u;
	uint64_t hits         = 0u;
	uint64_t misses       = 0u;
	uint64_t saved_tokens = 0u;
};

enum class ExecMode : uint32_t {
	SingleCpu     = 0,
	SingleMetal   = 1,
	SingleHip     = 2,
	LayerSplit    = 3,
	Speculative   = 4,
	PrefillDecode = 5,
	ExpertSplit   = 6, /* Stage 2b.2 heterogeneous MoE expert-split */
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
	}
	return "unknown";
}

using GpuChoice = BackendKind;

enum class DraftMode : uint32_t {
	External = 0, /* Separate draft GGUF (e.g. Qwen3.5-0.8B -> 9B/27B) */
	Mtp      = 1, /* Native nextn MTP block (embedded or separate mtp GGUF) */
};

struct EngineOptions {
	ExecMode    mode          = ExecMode::SingleMetal;
	std::string model_path;
	std::string draft_model_path;
	std::string mtp_model_path; /* Optional separate MTP GGUF (e.g. Flash-Next MTP) */

	/* Layer-split options */
	uint32_t  split_layer        = 0;     /* 0 = auto VRAM + bandwidth aware */
	float     hip_vram_budget_gb = 28.0f; /* R9700 VRAM cap for auto layer/expert split */
	GpuChoice first_gpu          = GpuChoice::Hip;
	GpuChoice second_gpu         = GpuChoice::Metal;

	/* Expert-split options (Stage 2b.2 MoE) */
	float     expert_ratio = 0.0f; /* Fraction of routed experts on secondary GPU (0 = auto) */

	/* Prefill-decode options */
	GpuChoice prefill_gpu = GpuChoice::Hip;
	GpuChoice decode_gpu  = GpuChoice::Metal;

	/* Speculative decoding options */
	DraftMode draft_mode   = DraftMode::External;
	GpuChoice draft_gpu    = GpuChoice::Hip;
	GpuChoice target_gpu   = GpuChoice::Metal;
	uint32_t  draft_tokens = 4;

	/* Runtime & sampling */
	uint32_t    context_len   = 2048;
	uint32_t    max_tokens    = 64;
	uint32_t    prefill_chunk = 128;
	float       temperature   = 0.0f; /* 0 = greedy */
	float       top_p         = 0.95f;
	uint32_t    top_k         = 40;
	uint64_t    seed          = 42;
	bool        wire_f32      = false; /* false = compact FP16 over TB5 */
	bool        force_staged  = false; /* CINDER_METAL_FLAG_FORCE_STAGED A/B */
	bool        dump_logits   = false;

	/* Stage 2b.3a Prefix cache options */
	uint32_t    prefix_cache_slots = 4u;    /* 0 disables prefix cache */
	size_t      prefix_cache_mb    = 4096u; /* host RAM cap in MiB */

	/* Stage 2b.3b Continuous batching options */
	uint32_t    max_batch_size     = 1u;    /* 1 = single-request FIFO; 2..kMaxBatchSlots = continuous batching */

	/* Stage 2b.4 Paged & quantized KV cache options */
	KvCacheType kv_type_k          = KvCacheType::F16;
	KvCacheType kv_type_v          = KvCacheType::F16;
	uint32_t    kv_pool_tokens     = 0u;    /* 0 = auto */

	/* HIP paths */
	std::string hip_lib_path;
	std::string hsaco_path;
};

struct GenerateRequest {
	std::vector<int32_t> prompt_ids;
	uint32_t             max_tokens            = 64u;
	uint32_t             prefix_checkpoint_pos = 0u; /* optional system-prompt boundary */

	/* Optional per-request sampling overrides (negative / 0 = use EngineOptions default) */
	float    temperature    = -1.0f;
	float    top_p          = -1.0f;
	int32_t  top_k          = -1;
	uint64_t seed           = 0u;
	bool     has_seed       = false;

	std::vector<std::string> stop_strings;
	std::atomic<bool>       *cancel_flag = nullptr;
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
	uint32_t prefill_tokens_computed = 0;
	bool     cancelled               = false;
	bool     stopped_by_sequence     = false;
	std::string matched_stop;

	/* Speculative stats */
	uint64_t spec_drafted       = 0;
	uint64_t spec_accepted      = 0;
	uint64_t spec_rounds        = 0;
	bool     spec_zero_replay   = false;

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

/* Auto-placement resolvers (exposed for unit testing). */
uint32_t resolve_split_layer(const ModelStore &store,
			     const ModelConfig &cfg,
			     const EngineOptions &opts);
uint32_t resolve_hip_experts(const ModelStore &store,
			     const ModelConfig &cfg,
			     const EngineOptions &opts);

struct BatchSubmitItem {
	GenerateRequest req;
	TokenCallback   on_token;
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

struct KvPoolRuntimeStats {
	KvPoolStats pool;
	uint64_t    preemptions = 0u;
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
	uint32_t           max_batch_slots() const { return effective_slots_; }
	uint32_t           effective_kv_seq_limit() const
	{
		return (effective_kv_seq_limit_ > 0u) ? effective_kv_seq_limit_ : opts_.context_len;
	}
	PrefixCacheStats   prefix_cache_stats() const;
	void               clear_prefix_cache();

	int generate(const std::vector<int32_t> &prompt_ids,
		     uint32_t max_tokens,
		     RunStats &stats,
		     const TokenCallback &on_token = nullptr,
		     std::string *err = nullptr);

	int generate(const GenerateRequest &req,
		     RunStats &stats,
		     const TokenCallback &on_token = nullptr,
		     std::string *err = nullptr);

	/* Stage 2b.3b continuous batching API */
	int                submit_batch_request(BatchSubmitItem item);
	bool               step_batch(std::string *err = nullptr, bool has_external_waiters = false);
	void               cancel_all_batch_requests();
	BatchRuntimeStatus batch_status() const;
	KvPoolRuntimeStats kv_pool_stats() const;

private:
	friend class ContinuousBatcher;

	EngineOptions               opts_;
	std::unique_ptr<ModelStore> store_;
	std::unique_ptr<ModelStore> draft_store_;
	ModelConfig                 cfg_;
	ModelConfig                 draft_cfg_;
	Tokenizer                   tok_;
	std::unique_ptr<PrefixCache> prefix_cache_;
	std::vector<uint8_t>               cached_mtp_boundary_h_;
	std::unique_ptr<ContinuousBatcher> batcher_;
	bool                        shared_zero_copy_ = false;
	uint32_t                    effective_slots_  = 1u;

	cinder_metal_ctx_t  *mctx_      = nullptr;
	cinder_metal_buf_t  *shared_    = nullptr;
	cinder_metal_ring_t *ring_      = nullptr;

	std::unique_ptr<ComputeBackend> primary_;   /* single / first / prefill / target / expert-primary */
	std::unique_ptr<ComputeBackend> secondary_; /* second / decode / draft / expert-worker */

	mutable std::mutex              kv_stats_mu_;
	KvPoolStats                     cached_kv_stats_{};
	uint32_t                        effective_kv_seq_limit_ = 0u;
	uint32_t                        compute_effective_kv_seq_limit() const;
	void                            refresh_kv_pool_stats();

	uint32_t resolved_split_layer_  = 0;
	uint32_t resolved_hip_experts_  = 0;
	size_t   expert_in_offset_      = 0;
	size_t   expert_route_offset_   = 0;
	size_t   expert_out_offset_     = 0;

	std::unique_ptr<ComputeBackend> make_backend(GpuChoice choice, std::string *err);
	void sync_backends();
	int alloc_shared_arena(size_t arena_bytes,
			       uint32_t slot_count,
			       size_t slot_stride,
			       std::string *err);
	int prefill_chunks(ComputeBackend *backend,
			   const ModelConfig &cfg,
			   const std::vector<int32_t> &prompt_ids,
			   uint32_t start_pos,
			   uint32_t end_pos,
			   uint32_t layer_start,
			   uint32_t layer_end,
			   uint32_t &last_n_out,
			   const std::atomic<bool> *cancel_flag = nullptr);

	bool emit_token(int32_t tok_id,
			const GenerateRequest &req,
			RunStats &stats,
			const TokenCallback &on_token) const;

	void save_prefix_snapshot(const std::vector<int32_t> &toks,
				  uint32_t seq_n,
				  bool include_secondary,
				  bool is_mtp = false,
				  const uint8_t *mtp_boundary_h = nullptr,
				  size_t mtp_boundary_bytes = 0u);

	int decode_single_backend(ComputeBackend *backend,
				  int32_t cur_tok,
				  uint32_t &pos,
				  std::vector<int32_t> *processed,
				  const GenerateRequest &req,
				  const EngineOptions &eff,
				  std::vector<float> &logits,
				  std::mt19937_64 &rng,
				  RunStats &stats,
				  const TokenCallback &on_token,
				  const char *err_prefix,
				  std::string *err);

	int run_single(const GenerateRequest &req,
		       RunStats &stats,
		       const TokenCallback &on_token,
		       std::string *err);
	int run_layer_split(const GenerateRequest &req,
			    RunStats &stats,
			    const TokenCallback &on_token,
			    std::string *err);
	int run_expert_split(const GenerateRequest &req,
			     RunStats &stats,
			     const TokenCallback &on_token,
			     std::string *err);
	int run_speculative(const GenerateRequest &req,
			    RunStats &stats,
			    const TokenCallback &on_token,
			    std::string *err);
	int run_prefill_decode(const GenerateRequest &req,
			       RunStats &stats,
			       const TokenCallback &on_token,
			       std::string *err);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SCHEDULER_H */
