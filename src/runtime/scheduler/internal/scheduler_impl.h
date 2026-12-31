/*
 * Private internal header shared across split DualGpuEngine compilation units.
 * Never include outside src/runtime/scheduler/.
 */
#ifndef CINDER_RUNTIME_SCHEDULER_INTERNAL_SCHEDULER_IMPL_H
#define CINDER_RUNTIME_SCHEDULER_INTERNAL_SCHEDULER_IMPL_H

#include "backend/common/backend.h"
#include "backend/common/backend_capabilities.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "core/scope_types.h"
#include "formats/model_store.h"
#include "fit/model_fit.h"
#include "runtime/cache/prefix_cache.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/scheduler/scheduler_topology.h"
#include "runtime/spec/draft_hybrid.h"
#include "runtime/spec/spec_adaptive.h"
#include "runtime/spec/spec_drafter.h"
#include "text/prediction_cursor.h"
#include "text/reasoning_parser.h"
#include "text/sampling.h"
#include "text/token_constraint.h"
#include "text/tokenizer.h"

#include <macrdna/metal.h>
#include <macrdna/metal_ring.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cinder
{

namespace scheduler_internal
{

using SteadyClock = std::chrono::steady_clock;

inline double elapsed_ms(SteadyClock::time_point t0, SteadyClock::time_point t1)
{
	return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline size_t align_up(size_t val, size_t align)
{
	return (val + align - 1u) & ~(align - 1u);
}

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline bool is_req_cancelled(const GenerateRequest &req)
{
	return req.cancel_flag != nullptr && req.cancel_flag->load(std::memory_order_relaxed);
}

inline EngineOptions effective_opts_for(const EngineOptions &base, const GenerateRequest &req)
{
	EngineOptions eff = base;
	if (req.temperature >= 0.0f)
		eff.temperature = req.temperature;
	if (req.top_p > 0.0f)
		eff.top_p = req.top_p;
	if (req.top_k >= 0)
		eff.top_k = static_cast<uint32_t>(req.top_k);
	if (req.has_seed)
		eff.seed = req.seed;
	if (req.min_p >= 0.0f)
		eff.min_p = req.min_p;
	if (req.typical_p > 0.0f)
		eff.typical_p = req.typical_p;
	if (req.repeat_penalty > 0.0f)
		eff.repeat_penalty = req.repeat_penalty;
	if (req.repeat_last_n >= -1)
		eff.repeat_last_n = req.repeat_last_n;
	if (req.xtc_probability >= 0.0f)
		eff.xtc_probability = req.xtc_probability;
	if (req.xtc_threshold >= 0.0f)
		eff.xtc_threshold = req.xtc_threshold;
	if (req.dry_multiplier >= 0.0f)
		eff.dry_multiplier = req.dry_multiplier;
	if (req.dry_base > 0.0f)
		eff.dry_base = req.dry_base;
	if (req.dry_allowed_length != UINT32_MAX)
		eff.dry_allowed_length = req.dry_allowed_length;
	if (req.dry_penalty_last_n >= -1)
		eff.dry_penalty_last_n = req.dry_penalty_last_n;
	if (req.has_dry_sequence_breakers)
		eff.dry_sequence_breakers = req.dry_sequence_breakers;
	return eff;
}

inline const std::vector<int32_t> &prefix_keys(const GenerateRequest &req)
{
	return (!req.prefix_key_ids.empty() && req.prefix_key_ids.size() == req.prompt_ids.size())
	               ? req.prefix_key_ids
	               : req.prompt_ids;
}

inline int32_t lora_prefix_key(uint64_t lora_sig, int32_t raw_key)
{
	if (lora_sig == 0u)
		return raw_key;
	uint64_t z = lora_sig ^ (static_cast<uint64_t>(static_cast<uint32_t>(raw_key)) *
	                         0x9E3779B97F4A7C15ULL);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	z ^= (z >> 31);
	return -static_cast<int32_t>((static_cast<uint32_t>(z) & 0x7FFFFFFEu) | 1u);
}

inline int32_t prefix_key_for_token(uint64_t lora_sig, uint64_t prompt_cache_salt, int32_t raw_key)
{
	int32_t k = lora_prefix_key(lora_sig, raw_key);
	if (prompt_cache_salt != 0u)
		k = lora_prefix_key(prompt_cache_salt, k);
	return k;
}

inline bool lora_bindings_equal(const std::vector<ActiveLoraBinding> &a,
                                const std::vector<ActiveLoraBinding> &b)
{
	if (a.size() != b.size())
		return false;
	for (size_t i = 0u; i < a.size(); i++) {
		if (a[i].adapter_id != b[i].adapter_id)
			return false;
		uint32_t sa = 0u, sb = 0u;
		std::memcpy(&sa, &a[i].scale, sizeof(sa));
		std::memcpy(&sb, &b[i].scale, sizeof(sb));
		if (sa != sb)
			return false;
	}
	return true;
}

/*
 * Per-request sampling state that follows a request through preemption and resume: the validated penalties,
 * the tokens generated so far (frequency / presence penalties count generated tokens only, never the prompt)
 * and the logprobs of tokens whose text a stop-sequence filter is still holding back.
 */
struct SlotSampling {
	struct PendingLogprob {
		size_t start = 0u; /* byte offset of the token's text in the decoded output */
		size_t end = 0u;
		TokenLogprob lp;
	};
	struct PendingScopeEvent {
		size_t start = 0u;
		size_t end = 0u;
		scope::ScopeTokenEvent ev;
	};

	SamplingPenalties penalties;
	bool penalties_active = false;
	std::unordered_map<int32_t, uint32_t> gen_counts;
	std::vector<int32_t> recent_tokens;
	std::deque<PendingLogprob> pending;
	std::deque<PendingScopeEvent> scope_pending;
	uint32_t scope_token_idx = 0u;
	size_t text_bytes = 0u;     /* decoded bytes of every token fed to the stop filter */
	size_t released_bytes = 0u; /* bytes the stop filter has let through so far */
};

struct ScopeStepTelemetry {
	scope::ScopeStepCapture step;
	std::vector<scope::TokenLensRow> lens_active;
	std::vector<scope::TokenLensRow> lens_logit;
	bool lens_is_jlens = false;
};

/* The slice of a model one backend owns, for sizing its Metal working set before any weight upload. */
struct MetalSideSpec {
	const ModelStore *store = nullptr;
	const ModelConfig *cfg = nullptr;
	uint32_t layer_start = 0u;
	uint32_t layer_end = 0u;
	bool has_embed = false;
	bool has_head = false;
	uint32_t exp_start =
		0u;            /* owned routed experts [exp_start, exp_end) of every owned layer */
	uint32_t exp_end = 0u; /* 0 with exp_start == 0: all experts */
	uint32_t moe_cache_slots = 0u; /* 0 = all local experts resident */
	bool experts_only = false;
	uint32_t n_slots = 1u;
	uint32_t hist_slots = 0u;
	uint32_t kv_pool_tokens = 0u;
};

/* scheduler_fingerprint.cpp */
inline void append_pod(std::vector<uint8_t> &buf, const void *ptr, size_t nbytes)
{
	const auto *p = static_cast<const uint8_t *>(ptr);
	buf.insert(buf.end(), p, p + nbytes);
}

template <typename T> inline void append_val(std::vector<uint8_t> &buf, const T &v)
{
	append_pod(buf, &v, sizeof(T));
}

void append_str(std::vector<uint8_t> &buf, const std::string &s);
std::string expand_tilde_path(const std::string &p);
Digest32 compute_store_fingerprint(const ModelStore &store, const ModelConfig *cfg,
                                   const Tokenizer *tok);
Digest16 compute_prefix_namespace(const EngineOptions &opts, const ModelConfig &cfg,
                                  const ModelStore &store, const ModelStore *draft_store,
                                  const ModelConfig *draft_cfg, const Tokenizer &tok,
                                  const ComputeBackend *primary, const ComputeBackend *secondary,
                                  uint32_t resolved_split_layer, uint32_t resolved_hip_experts,
                                  bool has_recurrent_delta_s, bool &out_portable);
void munmap_backing_free(void *backing_ctx, void *cpu_ptr, size_t size);
uint32_t effective_context_len(const ModelConfig &cfg, const EngineOptions &opts);
uint32_t effective_batch_slots(const EngineOptions &opts);
uint64_t kv_pool_token_bytes(const ModelConfig &cfg, const EngineOptions &opts);
bool kv_types_fit_model(const ModelConfig &cfg, const EngineOptions &opts);
bool model_has_recurrent_delta_s(const ModelConfig &cfg);
bool state_formats_fit_model(const ModelConfig &cfg, const EngineOptions &opts);
uint64_t estimate_layer_state_vram_bytes(const ModelConfig &cfg, uint32_t layer, uint32_t ctx_len,
                                         uint32_t hist_slots, uint32_t effective_slots,
                                         const EngineOptions &opts, bool include_paged_kv = true);

/* scheduler_sizing.cpp */
uint64_t count_paged_kv_layers(const ModelConfig &cfg, uint32_t layer_start, uint32_t layer_end);
uint32_t resolve_moe_cache_slots_for_slice(const ModelStore &store, const ModelConfig &cfg,
                                           const EngineOptions &opts, uint32_t layer_start,
                                           uint32_t layer_end, uint32_t n_local_experts);
ExpertSlice make_moe_cache_slice(uint32_t exp_start, uint32_t exp_end, bool experts_only,
                                 bool load_mtp, uint32_t cache_slots, MoeColdTier cold_tier);
uint64_t estimate_hip_resident_bytes(const ModelStore &store, const ModelConfig &cfg,
                                     const EngineOptions &opts, uint32_t ctx_len,
                                     uint32_t effective_slots, uint32_t hist_slots,
                                     uint32_t layer_start, uint32_t layer_end, bool has_embed,
                                     bool has_head, uint32_t offloaded_experts,
                                     uint32_t moe_cache_slots = 0u);
KvPoolConfig build_paged_kv_config(const EngineOptions &opts, const ModelConfig &cfg,
                                   uint32_t context_len, uint32_t slots, uint32_t max_pool_tokens,
                                   uint32_t pchunk, bool allow_grow);
uint32_t resolve_auto_kv_pool_tokens(const ModelStore &store, const ModelConfig &cfg,
                                     const EngineOptions &opts, uint32_t ctx_len,
                                     uint32_t effective_slots, bool hip_owns_layers,
                                     uint32_t hip_layer_start, uint32_t hip_layer_end,
                                     bool hip_has_embed, bool hip_has_head,
                                     uint32_t hip_offloaded_experts = 0u,
                                     uint64_t extra_fixed_bytes = 0u,
                                     uint32_t moe_cache_slots = 0u);
uint64_t estimate_metal_side_bytes(const EngineOptions &opts, const MetalSideSpec &spec);
uint64_t estimate_mtp_metal_side_bytes(const ModelStore &store, const ModelConfig &cfg,
                                       const EngineOptions &opts, bool standalone);
MetalSideSpec full_model_side(const ModelStore &store, const ModelConfig &cfg, uint32_t n_slots,
                              uint32_t hist_slots, uint32_t kv_pool_tokens,
                              uint32_t moe_cache_slots = 0u);
uint64_t metal_budget_bytes_for(const EngineOptions &opts, GpuChoice choice,
                                const ComputeBackend *b);
uint64_t tighter_limit(uint64_t a, uint64_t b);
uint32_t clamp_kv_pool_to_buffer_limit(const ModelConfig &cfg, const EngineOptions &opts,
                                       uint32_t pool_tokens, uint64_t max_buffer_bytes);
EngineOptions with_prefill_chunk(const EngineOptions &opts, uint32_t chunk);
bool store_has_mtp_block(const ModelStore &store, const ModelConfig &cfg);
size_t compute_prefill_decode_slot_stride(const ModelConfig &cfg, const ComputeBackend *backend,
                                          uint32_t layer_end, uint32_t context_len);

/* scheduler_calibration.cpp */
uint64_t hip_total_vram_bytes(GpuChoice choice, const ComputeBackend *b);
uint64_t discrete_total_vram_bytes(GpuChoice choice, const ComputeBackend *b);
void resolve_auto_hip_budget(EngineOptions &opts, uint64_t hip_total_bytes);
double resolve_discrete_budget_bytes(const EngineOptions &opts, bool is_cuda);
double resolve_hip_budget_bytes(const EngineOptions &opts);
uint32_t resolve_auto_prefill_chunk(AutoChunkDevice device, const ModelStore &store,
                                    const ModelConfig &cfg, const EngineOptions &opts,
                                    uint32_t effective_slots, uint32_t pool_tokens,
                                    uint64_t metal_budget_bytes, uint64_t other_resident_bytes,
                                    uint32_t layer_end = 0u, bool has_head = true,
                                    uint32_t moe_cache_slots = 0u);
int resolve_live_fit_plan(const ModelStore &store, const ModelConfig &cfg,
                          const EngineOptions &opts, const ComputeBackend *primary,
                          const ComputeBackend *secondary, GpuChoice first_gpu,
                          GpuChoice second_gpu, FitPlan &out_plan, std::string *err,
                          uint32_t *out_kv_pool_tokens = nullptr);

/* scheduler_sampling.cpp */
bool has_recurrent_layers(const ModelConfig &cfg);
bool has_per_slot_indexer_layers(const ModelConfig &cfg);
bool has_recurrent_state(const ModelConfig &cfg);
void release_logprobs(SlotSampling &s, const TokenLogprobCallback &cb, bool include_partial);
void release_scope_events(SlotSampling &s, const ScopeTokenCallback &cb, bool include_partial);
uint32_t scope_depth_count(const ModelConfig &cfg);
scope::ScopeTokenEvent build_scope_token_event(int32_t tok_id, const std::string &piece,
                                               uint32_t n_layers, const TokenLogprob *lp,
                                               ScopeStepTelemetry *telemetry = nullptr);
void emit_stop_tail(StopSequenceFilter &filter, SlotSampling &samp, const BatchSubmitItem &item);
int32_t sample_request_token(float *logits, uint32_t vocab, const GenerateRequest &req,
                             const SlotSampling &samp, const EngineOptions &opts,
                             std::mt19937_64 &rng, TokenLogprob *lp_out,
                             uint32_t top_k_override = 0u);
uint32_t compact_topk_needed(const GenerateRequest &req, const SlotSampling &samp,
                             const EngineOptions &eff_opts, HeadScreenMode mode, bool dump_logits);
void build_compact_filtered_probs(const CompactLogitRow &row, float temperature, uint32_t top_k,
                                  float top_p, std::vector<std::pair<int32_t, float>> &out_asc);
int32_t sample_asc_sparse_probs(const std::vector<std::pair<int32_t, float>> &asc_probs,
                                std::mt19937_64 &rng);
int32_t sample_compact_row(const CompactLogitRow &row, const EngineOptions &opts,
                           std::mt19937_64 &rng);
void verify_compact_speculative_drafts(const CompactLogitRow *rows, uint32_t vocab_size,
                                       const int32_t *verify_tokens, uint32_t K,
                                       const EngineOptions &eff_opts, bool stochastic,
                                       const std::vector<std::vector<float>> &draft_probs,
                                       std::mt19937_64 &rng, uint32_t &out_n_accepted,
                                       int32_t &out_bonus_tok);
void verify_constrained_drafts(TokenConstraint &constraint, const Tokenizer &tok,
                               float *verify_logits, uint32_t vocab_size,
                               const int32_t *verify_tokens, uint32_t K, uint32_t emit_budget,
                               const EngineOptions &eff_opts, bool stochastic,
                               const std::vector<std::vector<float>> &draft_probs,
                               std::mt19937_64 &rng, std::vector<float> &target_p,
                               std::vector<float> &residual_p, uint32_t &out_n_accepted,
                               int32_t &out_bonus_tok);
uint32_t snap_prefix_to_bidir_boundary(const PreparedVision *pv, uint32_t len, bool block_align);
uint32_t bidir_snap_fn(const void *ctx, uint32_t raw_len, bool is_hybrid);

} /* namespace scheduler_internal */

enum class SlotState : uint8_t {
	Empty = 0,
	Prefilling = 1,
	Decoding = 2,
	RemotePrefilling = 3,
};

struct DualGpuEngine::ExecState : public TopologyHost {
	static constexpr uint32_t kDecodeHeadroomBlocks = 2u;

	struct ResumableSlotState;
	struct SlotCtx;
	struct PreemptedSlot;

	DualGpuEngine &eng_;
	uint32_t max_slots_ = 1u;

	mutable std::mutex queue_mu_;
	std::deque<BatchSubmitItem> pending_;
	std::atomic<bool> cancel_all_flag_{false};

	std::vector<std::unique_ptr<SlotCtx>> slots_;
	std::deque<std::unique_ptr<PreemptedSlot>> preempted_;
	uint32_t prefill_rr_cursor_ = 0u;
	uint64_t next_task_id_ = 1u;
	uint64_t swap_priority_seq_ = 0u;

	mutable std::mutex slot_meta_mu_;
	std::vector<BatchSlotStatus> slot_statuses_;
	std::vector<std::shared_ptr<const PrefixCacheEntry>> retained_snapshots_;
	std::vector<bool> slot_installing_;

	/* Lock-free telemetry gauges */
	std::atomic<uint32_t> active_slots_{0u};
	std::atomic<uint32_t> decoding_slots_{0u};
	std::atomic<uint32_t> prefilling_slots_{0u};
	std::atomic<uint32_t> pending_slots_{0u};
	std::atomic<bool> spec_mode_active_{false};
	std::atomic<uint64_t> kv_preemptions_total_{0u};
	bool force_verify_batched_enotsup_ = false;
	bool verify_batched_unsupported_ = false;

	/* Reusable scratch buffers for batched decode & speculative verify */
	std::vector<float> batch_logits_;
	std::vector<float> draft_logits_;
	std::vector<float> verify_logits_;
	std::vector<CompactLogitRow> batch_compact_rows_;
	std::vector<CompactLogitRow> verify_compact_rows_;
	std::vector<float>
		verify_raw_logits_; /* unmasked target rows (dump_logits of a constrained round) */
	std::vector<int32_t> verify_tokens_;
	std::vector<int32_t> hybrid_drafts_; /* arbitrated drafts / prediction scratch */
	std::unique_ptr<SpecDrafter> pred_drafter_{make_prediction_cursor_spec_drafter()};
	std::vector<std::vector<float>> draft_probs_;
	std::vector<float> target_p_;
	std::vector<float> residual_p_;

	std::unique_ptr<TopologyRunner> topology_;

	ExecState(DualGpuEngine &engine, uint32_t max_slots);
	~ExecState() override;

	ExecState(const ExecState &) = delete;
	ExecState &operator=(const ExecState &) = delete;

	/* Init phases (defined in scheduler_init_*.cpp) */
	static int init_validate_and_load(DualGpuEngine &eng, std::string *err);
	static int init_vision_and_audio(DualGpuEngine &eng, std::string *err);
	static int init_isq_and_fit(DualGpuEngine &eng, std::string *err);
	static int init_mode_single(DualGpuEngine &eng, bool auto_chunk, std::string *err);
	static int init_mode_layer_split(DualGpuEngine &eng, bool auto_chunk, std::string *err);
	static int init_mode_expert_split(DualGpuEngine &eng, bool auto_chunk, std::string *err);
	static int init_mode_speculative(DualGpuEngine &eng, bool auto_chunk, std::string *err);
	static int init_mode_prefill_decode(DualGpuEngine &eng, bool auto_chunk, std::string *err);
	static int init_mode_prefill_accel(DualGpuEngine &eng, bool auto_chunk, std::string *err);
	static int init_post_load(DualGpuEngine &eng, std::string *err);

	/* TopologyHost implementation */
	const EngineOptions &options() const override
	{
		return eng_.opts_;
	}
	const ModelConfig &config() const override
	{
		return eng_.cfg_;
	}
	const ModelConfig &draft_config() const override
	{
		return eng_.draft_cfg_;
	}
	ComputeBackend *primary() const override
	{
		return eng_.primary_.get();
	}
	ComputeBackend *secondary() const override
	{
		return eng_.secondary_.get();
	}
	ComputeBackend *draft_backend() const override
	{
		return eng_.draft_backend();
	}
	macrdna_metal_buf_t *shared_buf() const override
	{
		return eng_.shared_;
	}
	macrdna_metal_ring_t *ring() const override
	{
		return eng_.ring_;
	}
	uint32_t resolved_split_layer() const override
	{
		return eng_.resolved_split_layer_;
	}
	const std::vector<Inkling2VisitSegment> &inkling2_segments() const override
	{
		return eng_.inkling2_segments_;
	}
	uint32_t resolved_hip_experts() const override
	{
		return eng_.resolved_hip_experts_;
	}
	size_t expert_in_offset() const override
	{
		return eng_.expert_in_offset_;
	}
	size_t expert_route_offset() const override
	{
		return eng_.expert_route_offset_;
	}
	size_t expert_out_offset() const override
	{
		return eng_.expert_out_offset_;
	}
	SpecDrafter *spec_drafter() const override
	{
		return eng_.spec_drafter_.get();
	}
	uint32_t effective_kv_seq_limit() const override
	{
		return eng_.effective_kv_seq_limit();
	}
	bool verify_batched_unsupported() const override
	{
		return verify_batched_unsupported_;
	}
	const std::atomic<bool> &global_cancel_flag() const override
	{
		return cancel_all_flag_;
	}
	void sync_backends() override
	{
		eng_.sync_backends();
	}
	void invalidate_primary_lora_cache() override
	{
		primary_lora_valid_ = false;
		applied_primary_loras_.clear();
	}
	void publish_ls_pipe_stats(const LayerSplitPipeStats &stats) override
	{
		std::lock_guard<std::mutex> lk(eng_.kv_stats_mu_);
		eng_.cached_ls_pipe_stats_ = stats;
	}
	void add_slot_handoff_stats(uint32_t slot_id, double us, uint64_t count) override;
	void add_slot_expert_split_stats(uint32_t slot_id, bool active) override;
	void abort_slot_from_topology(uint32_t slot_id, int rc,
	                              const std::string &err_msg) override;
	bool query_slot_lookahead_info(uint32_t slot_id, uint64_t &out_task_id,
	                               uint64_t &out_lora_sig,
	                               uint32_t &out_remaining_tokens) const override;
	bool propose_solo_lookahead_token(uint32_t slot_id, uint32_t vocab_size,
	                                  int32_t &out_tok) override;
	bool slot_req_cancelled(uint32_t slot_id) const override;

	int submit(BatchSubmitItem item);
	bool step_once(std::string *err = nullptr, bool has_external_waiters = false);
	void cancel_all();
	BatchRuntimeStatus status() const;
	uint64_t preemptions_total() const
	{
		return kv_preemptions_total_.load(std::memory_order_relaxed);
	}
	bool has_work() const;
	bool is_pd_active() const
	{
		return topology_ && topology_->pd_job_active();
	}

	int launch_pd_remote_prefill(SlotCtx &slot, uint32_t k_layers, bool is_accel,
	                             std::string *err);
	int drain_pd_ring(bool has_decoding_slots, std::string *err);

	void update_status_gauges(bool has_external_waiters = false);
	uint32_t count_active_slots() const;
	uint32_t count_uncommitted_prefill_blocks() const;
	uint32_t count_shared_prefix_blocks(const int32_t *token_ids, uint32_t max_tokens) const;
	uint32_t min_avail_kv_blocks() const;
	uint32_t min_total_kv_blocks() const;
	uint32_t min_max_kv_blocks() const;
	uint32_t min_avail_kv_blocks_for_batch() const;
	uint32_t min_total_kv_blocks_for_batch() const;
	uint32_t min_max_kv_blocks_for_batch() const;
	void prepare_backend_swap();
	void finish_backend_swap();
	bool pending_empty() const;
	bool is_solo_spec_ready(bool has_external_waiters, bool require_decoding = true) const;
	bool should_stop_slot(const SlotCtx &slot, int32_t tok_id, bool check_context) const;
	bool is_slot_hybrid(bool solo_spec) const;
	bool is_cancelled_any(const GenerateRequest &req) const
	{
		return scheduler_internal::is_req_cancelled(req) ||
		       cancel_all_flag_.load(std::memory_order_acquire);
	}

	void sweep_cancelled();
	uint32_t try_restore_slot_prefix(SlotCtx &slot, bool solo_spec, bool record_miss = true);
	void commit_slot_kv_blocks(uint32_t slot_id, const int32_t *tokens, uint32_t pos_start,
	                           uint32_t n_tokens, bool include_ext_draft = false);
	uint32_t pick_victim_slot(bool require_has_blocks) const;
	int try_grow_kv_pool(uint32_t deficit_blocks);
	Slot0EvalTarget resolve_slot0_eval_target(bool use_decode_backend = false) const;
	int reserve_slot0_or_grow(const Slot0EvalTarget &eval, uint32_t end_pos);
	void maybe_prefetch_preempted();
	int preempt_victim_slot(uint32_t victim_id, std::string *err);
	int reserve_or_preempt(const BatchItem *items, uint32_t n_items, bool &preempted_any,
	                       std::string *err, uint32_t prefill_self_slot = UINT32_MAX,
	                       bool decode_phase = false);
	bool try_resume_preempted(uint32_t free_sid, bool has_external_waiters);
	void admit_pending(bool has_external_waiters);
	void finish_slot(uint32_t slot_id, int rc, const std::string &err_msg);
	void emit_token(SlotCtx &slot, int32_t tok_id, const TokenLogprob *lp = nullptr,
	                scheduler_internal::ScopeStepTelemetry *telemetry = nullptr);
	ComputeBackend *head_backend_for_step(bool is_prefill) const;
	bool is_disagg_mode() const
	{
		return topology_ && topology_->is_disagg();
	}
	ComputeBackend *decode_state_backend() const
	{
		return topology_ ? topology_->kv_holders().decode_owner : nullptr;
	}
	int prepare_primary_prefix_from_secondary(SlotCtx &slot, uint32_t cached_len,
	                                          uint32_t k_layers, std::string *err);
	void finalize_scope_telemetry(ComputeBackend *head_backend, const scope::ScopePlan *plan,
	                              scope::ScopeStepCapture &&cap,
	                              scheduler_internal::ScopeStepTelemetry &out);
	void save_slot_checkpoint(SlotCtx &slot, uint32_t seq_n, bool include_secondary,
	                          size_t mtp_h_offset = 0u);

	void disable_spec_history_mode(SlotCtx &slot);
	bool hybrid_copy_enabled(const SlotCtx &slot) const;
	void feed_copy_history(SlotCtx &slot, const int32_t *tokens, size_t count);
	void arm_sidecar_taps(SlotCtx &slot);
	void transition_slot0_from_spec(SlotCtx &slot);

	void arm_solo_spec_slot0(SlotCtx &slot);
	int run_prefill_chunk(SlotCtx &slot, bool has_external_waiters, std::string *err);
	void apply_slot_mrope_delta(const SlotCtx &slot);
	int run_decode_batch(const std::vector<uint32_t> &dec_slots, std::string *err);
	int commit_speculative_round_state(SlotCtx &slot, const std::vector<int32_t> &verify_tokens,
	                                   uint32_t K, uint32_t commit_idx, bool done,
	                                   std::string *err);
	int commit_verified_round_prefix(SlotCtx &slot, const std::vector<int32_t> &verify_tokens,
	                                 uint32_t K, uint32_t n_accepted, int32_t bonus_tok,
	                                 uint32_t eff_ctx_len, bool solo_spec_hooks,
	                                 bool from_prediction, const float *dump_logits_rows,
	                                 uint32_t vocab_size, std::string *err);
	int run_speculative_round_slot0(SlotCtx &slot, std::string *err);
	bool is_slot_multislot_spec_eligible(const SlotCtx &sl) const;
	bool is_slot_prediction_verify_eligible(const SlotCtx &sl) const;
	bool mode_supports_prediction_verify() const;
	bool has_multislot_spec_active() const;
	bool can_multislot_spec(const std::vector<uint32_t> &group) const;
	int run_speculative_round_batched(const std::vector<uint32_t> &group, std::string *err);
	std::vector<BatchSlotStatus> list_slot_statuses() const;
	int get_slot_snapshot(uint32_t slot_id, std::shared_ptr<const PrefixCacheEntry> &out) const;
	int install_slot_snapshot(uint32_t slot_id, std::vector<int32_t> tokens,
	                          StateSnapshot primary, StateSnapshot secondary,
	                          uint32_t &out_tokens);
	int erase_slot_snapshot(uint32_t slot_id, uint32_t &out_erased_tokens);
	void set_force_verify_batched_enotsup(bool enable)
	{
		force_verify_batched_enotsup_ = enable;
		if (!enable)
			verify_batched_unsupported_ = false;
	}
	bool debug_slot_hold_curve(uint32_t slot_id, SpecHoldCostCurve &out_curve,
	                           uint32_t *out_current_k) const;

	int embed_sequence(const std::vector<int32_t> &ids, EmbedPoolMode pool, bool l2_normalize,
	                   std::vector<float> &out, std::string *err,
	                   const std::vector<int32_t> *token_type_ids = nullptr);
	int run_embed_chunk(const int32_t *ids, uint32_t p, uint32_t n, float *hidden_out,
	                    std::string *err, const int32_t *token_type_ids = nullptr);
	int rerank_documents(const std::string &query, const std::vector<std::string> &documents,
	                     const RerankOptions &opts, RerankResult &out, std::string *err);
	int score_sequence(const std::vector<int32_t> &all_tokens, const ScoreSequenceOptions &opts,
	                   ScoreSequenceResult &out, std::string *err);
	int benchmark_prefill_chunk(const std::vector<int32_t> &tokens, uint32_t chunk_size,
	                            MatmulPath matmul_path, uint32_t warmup_runs,
	                            uint32_t timed_runs, double &out_median_ms, std::string *err);
	int benchmark_verify_window(const std::vector<int32_t> &prefix_tokens, uint32_t m_rows,
	                            uint32_t warmup_runs, uint32_t timed_runs,
	                            double &out_median_ms, std::string *err);
	int run_score_chunk(const int32_t *ids, uint32_t p, uint32_t n,
	                    const scope::ScopePlan *scope_plan, float *logits_out, std::string *err,
	                    scope::ScopeStepCapture *capture_out = nullptr,
	                    bool last_token_only = false, bool use_decode_backend = false);
	int harvest_hidden_sequence(const std::vector<int32_t> &all_tokens,
	                            const DualGpuEngine::HarvestHiddenOptions &opts,
	                            const DualGpuEngine::HarvestTokenCallback &on_token,
	                            std::string *err);
	int project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows, float *logits_out,
	                             std::string *err);

	std::vector<std::string> cached_dry_breakers_;
	std::unordered_set<int32_t> cached_dry_breaker_ids_;
	bool has_cached_dry_breakers_ = false;

	/* Per-backend cached active LoRA bindings to avoid redundant set_active_loras() calls */
	uint64_t applied_lora_gen_ = 0u;
	bool primary_lora_valid_ = false;
	bool secondary_lora_valid_ = false;
	std::vector<ActiveLoraBinding> applied_primary_loras_;
	std::vector<ActiveLoraBinding> applied_secondary_loras_;

	int apply_backend_loras(ComputeBackend *be,
	                        const std::vector<ActiveLoraBinding> &bindings) override;
	int apply_loras_for_step(const std::vector<ActiveLoraBinding> &bindings,
	                         bool include_primary, bool include_secondary, std::string *err);
	int run_decode_batches_grouped(const std::vector<uint32_t> &dec_slots, std::string *err);
};

struct DualGpuEngine::ExecState::ResumableSlotState {
	uint64_t id_task = 0u;
	BatchSubmitItem item;
	EngineOptions eff_opts;
	std::mt19937_64 rng;
	StopSequenceFilter stop_filter;
	RunStats stats;
	scheduler_internal::SlotSampling samp;
	std::vector<int32_t> processed;
	uint32_t prompt_pos = 0u;
	uint32_t pos = 0u;
	uint32_t ckpt_target = 0u;
	int32_t cur_tok = -1;
	bool checkpoint_saved = false;
	scheduler_internal::SteadyClock::time_point prefill_t0{};
	scheduler_internal::SteadyClock::time_point decode_t0{};
	bool prefill_timing = false;
	bool decode_timing = false;
	PromptCopyMatcher copy_matcher;
	AdaptiveDraftController adaptive_ctrl;
	PredictionCursor pred_cursor;

	void clear()
	{
		id_task = 0u;
		item = BatchSubmitItem{};
		eff_opts = EngineOptions{};
		rng = std::mt19937_64{};
		stop_filter = StopSequenceFilter{};
		stats = RunStats{};
		samp = scheduler_internal::SlotSampling{};
		processed.clear();
		prompt_pos = 0u;
		pos = 0u;
		ckpt_target = 0u;
		cur_tok = -1;
		checkpoint_saved = false;
		prefill_t0 = scheduler_internal::SteadyClock::time_point{};
		decode_t0 = scheduler_internal::SteadyClock::time_point{};
		prefill_timing = false;
		decode_timing = false;
		copy_matcher.reset();
		adaptive_ctrl.reset(0u);
		pred_cursor.reset();
	}
};

struct DualGpuEngine::ExecState::SlotCtx {
	uint32_t id = 0u;
	SlotState state = SlotState::Empty;
	ResumableSlotState resumable;
	bool speculative_eligible = false;
	bool target_zero_replay = false;
	bool draft_zero_replay = false;
	bool mtp_has_prev_h = false;
	size_t cur_mtp_h_offset = 0u;
	bool sidecar_taps = false;
	std::shared_ptr<const PrefixCacheEntry> pd_prefix_entry;

	void clear()
	{
		state = SlotState::Empty;
		resumable.clear();
		speculative_eligible = false;
		target_zero_replay = false;
		draft_zero_replay = false;
		mtp_has_prev_h = false;
		cur_mtp_h_offset = 0u;
		sidecar_taps = false;
		pd_prefix_entry.reset();
	}
};

struct DualGpuEngine::ExecState::PreemptedSlot {
	ResumableSlotState resumable;
	SlotState resume_state = SlotState::Decoding;
	uint64_t swap_handle = 0u;
	uint64_t swap_priority = 0u;
};

} /* namespace cinder */

#endif /* CINDER_RUNTIME_SCHEDULER_INTERNAL_SCHEDULER_IMPL_H */
