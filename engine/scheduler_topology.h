/*
 * Cinder: engine/scheduler_topology.h
 *
 * TopologyRunner seam isolating multi-GPU execution topologies (Single/Speculative,
 * LayerSplit, ExpertSplit, PrefillDecode/PrefillAccel) and authoritative KV-holder
 * resolution from DualGpuEngine::ExecState's continuous batching loop.
 */
#ifndef CINDER_ENGINE_SCHEDULER_TOPOLOGY_H
#define CINDER_ENGINE_SCHEDULER_TOPOLOGY_H

#include "backend/common/backend.h"
#include "backend/common/backend_capabilities.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "modalities/inkling2/inkling2_model.h"
#include "core/model_config.h"
#include "core/scope_types.h"

#include <macrdna/metal.h>
#include <macrdna/metal_ring.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cinder
{

struct PreparedVision;
class SpecDrafter;

struct KvHolderSet {
	ComputeBackend *holders[2] = {nullptr, nullptr};
	uint32_t count = 0u;
	ComputeBackend *decode_owner =
		nullptr; /* primary_ except PrefillDecode/PrefillAccel -> secondary_ */
	bool dual_layer_split = false; /* true iff LayerSplit with secondary_ != nullptr */

	/* Backends that hold paged KV blocks across multi-slot batch execution
	 * (excludes solo-only DraftMode::External secondary_). */
	KvHolderSet batch_kv_holders() const;
};

/*
 * Authoritative KV-holder membership across all 9 ExecModes x 5 DraftModes.
 * Guarantees min_total_kv_blocks(), min_max_kv_blocks(), and min_avail_kv_blocks()
 * inspect the exact same backend set (including Speculative + DraftMode::External).
 */
KvHolderSet resolve_kv_holders(ExecMode mode, DraftMode draft_mode, ComputeBackend *primary,
                               ComputeBackend *secondary);

struct Slot0EvalTarget {
	ComputeBackend *util_be = nullptr;
	ComputeBackend *secondary_kv = nullptr; /* non-null iff LayerSplit dual-KV active */
	bool dual_kv = false;

	void reset_slot0() const;
	void truncate_slot0(uint32_t keep_blocks) const;
};

struct PrefillStepContext {
	uint32_t slot_id = 0u;
	const int32_t *prompt_ids = nullptr;
	uint32_t pos = 0u;
	uint32_t n_tokens = 0u;
	uint32_t target_end = 0u;
	bool is_last_chunk = false;
	bool skip_ple = false;
	bool use_ls_solo_pipe = false;
	bool use_spec_ext_solo = false;
	bool speculative_eligible = false;
	bool sidecar_taps = false;
	bool is_mtp = false;
	bool is_external = false;
	uint32_t compact_topk = 0u;
	const PreparedVision *vision = nullptr;
	const scope::ScopePlan *scope_plan = nullptr;
	scope::ScopeStepCapture *scope_cap = nullptr;
	const std::atomic<bool> *req_cancel = nullptr;
	std::vector<float> *logits_out = nullptr;
	std::vector<CompactLogitRow> *compact_rows_out = nullptr;
	bool *used_compact_out = nullptr;
	bool *cancelled_out = nullptr;
	bool *mtp_has_prev_h = nullptr;
	size_t *cur_mtp_h_offset = nullptr;
	bool *sidecar_taps_failed_out = nullptr;
	std::string *err = nullptr;
};

struct DecodeStepContext {
	const uint32_t *slot_ids = nullptr;
	const BatchItem *items = nullptr;
	const int32_t *tokens = nullptr;
	uint32_t n_items = 0u;
	uint32_t compact_topk = 0u;
	bool any_scope = false;
	const scope::ScopePlan *const *scope_plans = nullptr;
	scope::ScopeStepCapture *const *scope_caps = nullptr;
	std::vector<float> *logits_out = nullptr;
	std::vector<CompactLogitRow> *compact_rows_out = nullptr;
	bool *used_compact_out = nullptr;
	bool *solo_spec_launched_out = nullptr;
	std::string *err = nullptr;
};

struct EmbedStepContext {
	const int32_t *ids = nullptr;
	const int32_t *token_type_ids = nullptr;
	uint32_t pos = 0u;
	uint32_t n_tokens = 0u;
	float *hidden_out = nullptr;
	std::string *err = nullptr;
};

struct TeacherForcedStepContext {
	const int32_t *ids = nullptr;
	uint32_t pos = 0u;
	uint32_t n_tokens = 0u;
	const scope::ScopePlan *scope_plan = nullptr;
	float *logits_out = nullptr;
	scope::ScopeStepCapture *capture_out = nullptr;
	bool last_token_only = false;
	bool use_decode_backend = false;
	std::string *err = nullptr;
};

struct DisaggJobLaunchSpec {
	uint32_t slot_id = 0u;
	uint32_t k_layers = 0u;
	uint32_t start_pos = 0u;
	uint32_t target_end = 0u;
	uint32_t chunk = 0u;
	size_t slot_stride = 0u;
	bool is_last_segment = false;
	bool is_accel = false;
	bool isolate_prefix = false;
	bool skip_ple = false;
	uint32_t compact_topk = 0u;
	const scope::ScopePlan *scope_plan = nullptr;
	bool want_scope_cap = false;
	const PreparedVision *vision_raw = nullptr;
	std::shared_ptr<const PreparedVision> vision;
	std::vector<int32_t> prompt_ids;
	std::vector<int32_t> key_ids;
	std::vector<ActiveLoraBinding> resolved_loras;
};

struct DisaggDrainResult {
	enum class Status : uint8_t {
		InProgress = 0,
		Completed = 1,
		AbortedCancelled = 2,
		AbortedError = 3,
	};

	Status status = Status::InProgress;
	uint32_t slot_id = 0u;
	int error_rc = 0;
	std::string error_msg;
	uint32_t start_pos = 0u;
	uint32_t target_end = 0u;
	uint32_t k_layers = 0u;
	bool is_last_segment = false;
	bool is_accel = false;
	bool used_compact = false;
	bool skip_ple = false;
	bool want_scope_cap = false;
	double wall_xfer_us = 0.0;
	size_t total_state_bytes = 0u;
	uint64_t xfer_hops = 0u;
	const scope::ScopePlan *scope_plan = nullptr;
	scope::ScopeStepCapture primary_scope_cap;
	scope::ScopeStepCapture secondary_scope_cap;
	std::vector<float> logits;
	std::vector<CompactLogitRow> compact_rows;
};

/*
 * Host seam provided by DualGpuEngine::ExecState to TopologyRunner implementations.
 * Keeps slot state, LoRA caches, and engine resources decoupled from topology mechanics.
 */
class TopologyHost
{
public:
	virtual ~TopologyHost() = default;

	virtual const EngineOptions &options() const = 0;
	virtual const ModelConfig &config() const = 0;
	virtual const ModelConfig &draft_config() const = 0;
	virtual ComputeBackend *primary() const = 0;
	virtual ComputeBackend *secondary() const = 0;
	virtual ComputeBackend *draft_backend() const = 0;
	virtual macrdna_metal_buf_t *shared_buf() const = 0;
	virtual macrdna_metal_ring_t *ring() const = 0;
	virtual uint32_t resolved_split_layer() const = 0;
	virtual const std::vector<Inkling2VisitSegment> &inkling2_segments() const = 0;
	virtual uint32_t resolved_hip_experts() const = 0;
	virtual size_t expert_in_offset() const = 0;
	virtual size_t expert_route_offset() const = 0;
	virtual size_t expert_out_offset() const = 0;
	virtual SpecDrafter *spec_drafter() const = 0;
	virtual uint32_t effective_kv_seq_limit() const = 0;
	virtual bool verify_batched_unsupported() const = 0;
	virtual const std::atomic<bool> &global_cancel_flag() const = 0;
	virtual void sync_backends() = 0;
	virtual int apply_backend_loras(ComputeBackend *be,
	                                const std::vector<ActiveLoraBinding> &bindings) = 0;
	virtual void invalidate_primary_lora_cache() = 0;
	virtual void publish_ls_pipe_stats(const LayerSplitPipeStats &stats) = 0;
	virtual void add_slot_handoff_stats(uint32_t slot_id, double us, uint64_t count) = 0;
	virtual void add_slot_expert_split_stats(uint32_t slot_id, bool active) = 0;
	virtual void abort_slot_from_topology(uint32_t slot_id, int rc,
	                                      const std::string &err_msg) = 0;
	virtual bool query_slot_lookahead_info(uint32_t slot_id, uint64_t &out_task_id,
	                                       uint64_t &out_lora_sig,
	                                       uint32_t &out_remaining_tokens) const = 0;
	virtual bool propose_solo_lookahead_token(uint32_t slot_id, uint32_t vocab_size,
	                                          int32_t &out_tok) = 0;
	virtual bool slot_req_cancelled(uint32_t slot_id) const = 0;
};

namespace topology_detail
{

int sync_shared_direction(macrdna_metal_buf_t *shared, BackendKind src, BackendKind dst,
                          size_t offset, size_t bytes);

int call_lm_head(ComputeBackend *be, uint32_t n_tokens, bool last_token_only, uint32_t compact_topk,
                 std::vector<float> &full_logits_vec, size_t need_full_floats,
                 std::vector<CompactLogitRow> &compact_out, bool &out_used_compact);

uint32_t align_chunk_for_bidir_spans(const PreparedVision *pv, uint32_t p, uint32_t n,
                                     uint32_t target_end, uint32_t max_scratch_chunk);

size_t inkling2_boundary_payload_bytes(const ModelConfig &cfg, uint32_t visit_idx,
                                       uint32_t n_tokens, bool wire_f32);

class ScopedBackendScope
{
public:
	ScopedBackendScope() = default;
	ScopedBackendScope(ComputeBackend *backend, const scope::ScopePlan *plan,
	                   scope::ScopeStepCapture *cap);
	ScopedBackendScope(ComputeBackend *backend, const scope::ScopePlan *const *plans,
	                   scope::ScopeStepCapture *const *caps, uint32_t n_items);
	~ScopedBackendScope();
	ScopedBackendScope(const ScopedBackendScope &) = delete;
	ScopedBackendScope &operator=(const ScopedBackendScope &) = delete;

private:
	ScopeCapability *scope_ = nullptr;
};

void merge_split_step_captures(const scope::ScopeStepCapture &primary_cap,
                               const scope::ScopeStepCapture &secondary_cap, uint32_t v0_start,
                               uint32_t v0_end, uint32_t v1_start, uint32_t v1_end,
                               const ModelConfig &cfg, scope::ScopeStepCapture &out);

int vision_stage_chunk(ComputeBackend *be, const PreparedVision &pv, uint32_t p, uint32_t n,
                       bool inject, uint32_t layer_begin = 0u, uint32_t layer_end = UINT32_MAX);

} /* namespace topology_detail */

class TopologyRunner
{
public:
	explicit TopologyRunner(TopologyHost &host) : host_(host) {}
	virtual ~TopologyRunner() = default;

	TopologyRunner(const TopologyRunner &) = delete;
	TopologyRunner &operator=(const TopologyRunner &) = delete;

	virtual KvHolderSet kv_holders() const = 0;
	virtual ComputeBackend *head_backend_for_step(bool is_prefill) const = 0;
	virtual Slot0EvalTarget
	resolve_slot0_eval_target(bool use_decode_backend = false) const = 0;
	virtual bool is_disagg() const
	{
		return false;
	}
	virtual bool supports_prediction_verify() const
	{
		return false;
	}
	virtual void lora_targets(bool is_eval_utility, bool use_decode_backend,
	                          bool &include_primary, bool &include_secondary) const = 0;

	virtual int run_prefill_chunk(const PrefillStepContext &ctx) = 0;
	virtual int run_decode_batch(const DecodeStepContext &ctx) = 0;
	virtual int run_embed_chunk(const EmbedStepContext &ctx) = 0;
	virtual int run_teacher_forced_step(const TeacherForcedStepContext &ctx) = 0;
	virtual void shutdown_workers_and_rings() = 0;

	/* LayerSplit solo lookahead pipeline hooks (no-op for other topologies). */
	virtual int prepare_decode_step(const std::vector<uint32_t> &dec_slots,
	                                const BatchItem *items, const int32_t *tokens,
	                                std::string *err)
	{
		(void)dec_slots;
		(void)items;
		(void)tokens;
		(void)err;
		return 0;
	}
	virtual int settle_lookahead_after_decode(uint32_t slot_id, int32_t next_tok,
	                                          bool will_stop, std::string *err)
	{
		(void)slot_id;
		(void)next_tok;
		(void)will_stop;
		(void)err;
		return 0;
	}
	virtual int discard_lookahead(std::string *err = nullptr)
	{
		(void)err;
		return 0;
	}
	virtual int discard_lookahead_or_abort_owner(const uint32_t *caller_slots,
	                                             size_t n_caller_slots,
	                                             std::string *err = nullptr)
	{
		(void)caller_slots;
		(void)n_caller_slots;
		(void)err;
		return 0;
	}
	virtual void on_slot_reset(uint32_t slot_id)
	{
		(void)slot_id;
	}
	virtual int discard_lookahead_for_finish(uint32_t slot_id, std::string *err)
	{
		(void)slot_id;
		(void)err;
		return 0;
	}
	virtual bool discard_lookahead_for_checkpoint(uint32_t slot_id)
	{
		(void)slot_id;
		return true;
	}

	/* Disagg (PrefillDecode / PrefillAccel) async ring worker hooks. */
	virtual bool pd_job_active() const
	{
		return false;
	}
	virtual uint32_t pd_job_slot_id() const
	{
		return UINT32_MAX;
	}
	virtual void cancel_pd_job() {}
	virtual int launch_disagg_prefill(const DisaggJobLaunchSpec &spec, std::string *err)
	{
		(void)spec;
		(void)err;
		return -ENOTSUP;
	}
	virtual DisaggDrainResult drain_disagg_prefill(bool has_decoding_slots)
	{
		(void)has_decoding_slots;
		return DisaggDrainResult{};
	}

protected:
	TopologyHost &host_;
};

class SingleTopologyRunner final : public TopologyRunner
{
public:
	SingleTopologyRunner(ExecMode mode, TopologyHost &host);

	KvHolderSet kv_holders() const override;
	ComputeBackend *head_backend_for_step(bool is_prefill) const override;
	Slot0EvalTarget resolve_slot0_eval_target(bool use_decode_backend) const override;
	bool supports_prediction_verify() const override;
	void lora_targets(bool is_eval_utility, bool use_decode_backend, bool &include_primary,
	                  bool &include_secondary) const override;

	int run_prefill_chunk(const PrefillStepContext &ctx) override;
	int run_decode_batch(const DecodeStepContext &ctx) override;
	int run_embed_chunk(const EmbedStepContext &ctx) override;
	int run_teacher_forced_step(const TeacherForcedStepContext &ctx) override;
	void shutdown_workers_and_rings() override {}

private:
	int run_mtp_prefill_chunk(const PrefillStepContext &ctx);
	int run_spec_ext_solo_prefill(const PrefillStepContext &ctx);

	ExecMode mode_;
};

class LayerSplitTopologyRunner final : public TopologyRunner
{
public:
	explicit LayerSplitTopologyRunner(TopologyHost &host);
	~LayerSplitTopologyRunner() override;

	KvHolderSet kv_holders() const override;
	ComputeBackend *head_backend_for_step(bool is_prefill) const override;
	Slot0EvalTarget resolve_slot0_eval_target(bool use_decode_backend) const override;
	void lora_targets(bool is_eval_utility, bool use_decode_backend, bool &include_primary,
	                  bool &include_secondary) const override;

	int run_prefill_chunk(const PrefillStepContext &ctx) override;
	int run_decode_batch(const DecodeStepContext &ctx) override;
	int run_embed_chunk(const EmbedStepContext &ctx) override;
	int run_teacher_forced_step(const TeacherForcedStepContext &ctx) override;
	void shutdown_workers_and_rings() override;

	int prepare_decode_step(const std::vector<uint32_t> &dec_slots, const BatchItem *items,
	                        const int32_t *tokens, std::string *err) override;
	int settle_lookahead_after_decode(uint32_t slot_id, int32_t next_tok, bool will_stop,
	                                  std::string *err) override;
	int discard_lookahead(std::string *err = nullptr) override;
	int discard_lookahead_or_abort_owner(const uint32_t *caller_slots, size_t n_caller_slots,
	                                     std::string *err = nullptr) override;
	void on_slot_reset(uint32_t slot_id) override;
	int discard_lookahead_for_finish(uint32_t slot_id, std::string *err) override;
	bool discard_lookahead_for_checkpoint(uint32_t slot_id) override;

private:
	struct LsPrimaryJob {
		std::vector<BatchItem> items;
		std::vector<int32_t> toks;
		uint32_t seq_tag = 0u;
		bool snapshot_recurrent_first = false;
		bool snapshot_taken = false;
		std::atomic<bool> cancel{false};
		int rc = 0;
		double handoff_us = 0.0;
		uint64_t handoff_count = 0u;
	};

	struct SoloSpecPipeState {
		bool buffered = false;
		uint32_t slot_id = 0u;
		uint32_t draft_pos = 0u;
		int32_t draft_tok = -1;
		uint32_t prev_kv_blocks = 0u;
		bool has_rec_snap = false;
		double pri_handoff_us = 0.0;
		uint64_t lora_sig = 0u;
		uint64_t last_task_id = 0u;
		uint32_t miss_streak = 0u;
		uint32_t cooldown_steps = 0u;
	};

	void ensure_ls_worker();
	void stop_ls_worker();
	void ls_worker_run_job();
	void dispatch_ls_primary(const BatchItem *items, const int32_t *toks, uint32_t n_tokens,
	                         uint32_t seq_tag, bool snapshot_recurrent_first);
	int wait_ls_worker();
	void publish_ls_pipe_stats();
	bool can_layer_split_microbatch(uint32_t b, bool any_dec_scope) const;
	bool layer_split_solo_spec_arch_ok(uint32_t slot_id, bool &primary_has_rec_or_ple) const;
	int settle_solo_spec_rollback(uint32_t slot_id, uint32_t keep_blocks, bool has_rec_snap,
	                              bool drain_ring, bool reset_ring, std::string *err);
	int run_layer_split_handoff_between(ComputeBackend *src, ComputeBackend *dst,
	                                    uint32_t n_tokens, size_t payload_bytes,
	                                    uint32_t seq_tag, double &handoff_us,
	                                    uint64_t &handoff_count, std::string *err);
	int run_layer_split_handoff(uint32_t n_tokens, uint32_t seq_tag, double &handoff_us,
	                            uint64_t &handoff_count, std::string *err);
	int run_inkling2_layer_split_step(const BatchItem *items, uint32_t slot_id, uint32_t pos,
	                                  uint32_t n_tokens, const int32_t *token_ids,
	                                  bool compute_logits, bool last_token_only,
	                                  uint32_t seq_tag, const std::vector<uint32_t> &stat_slots,
	                                  std::string *err, float *hidden_out = nullptr,
	                                  uint32_t compact_topk = 0u,
	                                  bool *out_used_compact = nullptr,
	                                  std::vector<float> *logits_dst = nullptr,
	                                  std::vector<CompactLogitRow> *compact_dst = nullptr);
	int run_layer_split_solo_prefill(const PrefillStepContext &ctx);
	int run_layer_split_decode_solo(uint32_t sid, const BatchItem &item, int32_t tok,
	                                const DecodeStepContext &ctx, bool &launched_lookahead);
	int run_layer_split_decode_microbatch(const DecodeStepContext &ctx);

	std::mutex ls_mu_;
	std::condition_variable ls_cv_req_;
	std::condition_variable ls_cv_done_;
	bool ls_started_ = false;
	bool ls_stop_ = false;
	uint64_t ls_req_gen_ = 0u;
	uint64_t ls_done_gen_ = 0u;
	std::thread ls_thread_;
	LsPrimaryJob ls_job_;
	LayerSplitPipeStats ls_pipe_stats_{};
	std::vector<float> ls_mb_logits_a_;
	std::vector<float> ls_mb_logits_b_;
	std::vector<CompactLogitRow> ls_mb_compact_a_;
	std::vector<CompactLogitRow> ls_mb_compact_b_;
	SoloSpecPipeState solo_spec_{};
};

class ExpertSplitTopologyRunner final : public TopologyRunner
{
public:
	explicit ExpertSplitTopologyRunner(TopologyHost &host);
	~ExpertSplitTopologyRunner() override;

	KvHolderSet kv_holders() const override;
	ComputeBackend *head_backend_for_step(bool is_prefill) const override;
	Slot0EvalTarget resolve_slot0_eval_target(bool use_decode_backend) const override;
	void lora_targets(bool is_eval_utility, bool use_decode_backend, bool &include_primary,
	                  bool &include_secondary) const override;

	int run_prefill_chunk(const PrefillStepContext &ctx) override;
	int run_decode_batch(const DecodeStepContext &ctx) override;
	int run_embed_chunk(const EmbedStepContext &ctx) override;
	int run_teacher_forced_step(const TeacherForcedStepContext &ctx) override;
	void shutdown_workers_and_rings() override;

private:
	void ensure_expert_worker();
	void stop_expert_worker();
	int run_expert_split_layers(const BatchItem *items, uint32_t slot_id, uint32_t pos,
	                            uint32_t n_tokens, const std::vector<uint32_t> &stat_slots,
	                            std::string *err);

	std::mutex ew_mu_;
	std::condition_variable ew_cv_req_;
	std::condition_variable ew_cv_done_;
	bool ew_started_ = false;
	bool ew_stop_ = false;
	uint64_t ew_req_gen_ = 0u;
	uint64_t ew_done_gen_ = 0u;
	uint32_t ew_layer_ = 0u;
	uint32_t ew_n_tokens_ = 0u;
	int ew_rc_ = 0;
	std::thread ew_thread_;
};

class DisaggTopologyRunner final : public TopologyRunner
{
public:
	DisaggTopologyRunner(ExecMode mode, TopologyHost &host);
	~DisaggTopologyRunner() override;

	KvHolderSet kv_holders() const override;
	ComputeBackend *head_backend_for_step(bool is_prefill) const override;
	Slot0EvalTarget resolve_slot0_eval_target(bool use_decode_backend) const override;
	bool is_disagg() const override
	{
		return true;
	}
	void lora_targets(bool is_eval_utility, bool use_decode_backend, bool &include_primary,
	                  bool &include_secondary) const override;

	int run_prefill_chunk(const PrefillStepContext &ctx) override;
	int run_decode_batch(const DecodeStepContext &ctx) override;
	int run_embed_chunk(const EmbedStepContext &ctx) override;
	int run_teacher_forced_step(const TeacherForcedStepContext &ctx) override;
	void shutdown_workers_and_rings() override;

	bool pd_job_active() const override;
	uint32_t pd_job_slot_id() const override;
	void cancel_pd_job() override;
	int launch_disagg_prefill(const DisaggJobLaunchSpec &spec, std::string *err) override;
	DisaggDrainResult drain_disagg_prefill(bool has_decoding_slots) override;

private:
	struct PdInflightJob;

	void ensure_pd_worker();
	void stop_pd_worker();
	void pd_worker_run_job();

	ExecMode mode_;
	std::mutex pd_mu_;
	std::condition_variable pd_cv_req_;
	std::condition_variable pd_cv_done_;
	bool pd_started_ = false;
	bool pd_stop_ = false;
	uint64_t pd_req_gen_ = 0u;
	uint64_t pd_done_gen_ = 0u;
	std::thread pd_thread_;
	std::unique_ptr<PdInflightJob> pd_job_;
};

std::unique_ptr<TopologyRunner> create_topology_runner(ExecMode mode, TopologyHost &host);

} /* namespace cinder */

#endif /* CINDER_ENGINE_SCHEDULER_TOPOLOGY_H */
