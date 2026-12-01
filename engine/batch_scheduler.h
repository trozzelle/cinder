/*
 * Cinder Stage 2b.3b: engine/batch_scheduler.h
 *
 * Iteration-level continuous batcher over multi-slot ComputeBackend with:
 *   - Chunked prefill interleaved with batched decode (1..kMaxBatchSlots)
 *   - Per-slot independent RNG, StopSequenceFilter, and PrefixCache capture/restore
 *   - Mid-stream per-slot cancellation & immediate slot reclamation
 *   - Option 2 Hybrid Speculative Auto-Switch: solo requests in ExecMode::Speculative
 *     run full zero-replay external/MTP speculative decoding; when a 2nd concurrent
 *     request arrives, slot 0 transitions cleanly at the round boundary to batched
 *     target decode alongside slots 1..N-1 with zero replay, and solo speculative
 *     decoding automatically re-engages on the next solo request once idle.
 *
 *   - Stage 2b.4 paged KV block pool (Approach B, block_size = 16) with immutable
 *     full-block in-VRAM CoW prefix sharing, watermark-gated admission, immediate
 *     block reclamation on slot finish, and graceful host-RAM preemption.
 */
#ifndef CINDER_ENGINE_BATCH_SCHEDULER_H
#define CINDER_ENGINE_BATCH_SCHEDULER_H

#include "scheduler.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace cinder {

class DualGpuEngine;

class ContinuousBatcher {
public:
	ContinuousBatcher(DualGpuEngine &engine, uint32_t max_slots);
	~ContinuousBatcher();

	ContinuousBatcher(const ContinuousBatcher &) = delete;
	ContinuousBatcher &operator=(const ContinuousBatcher &) = delete;

	/* Thread-safe submission into pending queue (returns 0 or negative errno). */
	int  submit(BatchSubmitItem item);

	/*
	 * Execute one iteration-level scheduling step on the worker thread:
	 *   1. Cancel sweep (active & pending)
	 *   2. Admit pending requests into free slots (with PrefixCache lookup)
	 *   3. Option 2 solo speculative round OR chunked prefill + batched decode
	 * Returns true if any active or pending work remains, false when fully idle.
	 */
	bool step_once(std::string *err = nullptr, bool has_external_waiters = false);

	/* Thread-safe cancellation of all active and queued requests. */
	void cancel_all();

	/* Lock-free runtime telemetry snapshot for /metrics and /v1/status. */
	BatchRuntimeStatus status() const;
	uint64_t           preemptions_total() const { return kv_preemptions_total_.load(std::memory_order_relaxed); }

	bool has_work() const;

private:
	static constexpr uint32_t kDecodeHeadroomBlocks = 2u;

	struct SlotCtx;
	struct PreemptedSlot;

	DualGpuEngine &eng_;
	uint32_t       max_slots_ = 1u;

	mutable std::mutex        queue_mu_;
	std::deque<BatchSubmitItem> pending_;
	std::atomic<bool>         cancel_all_flag_{false};

	std::vector<std::unique_ptr<SlotCtx>>       slots_;
	std::deque<std::unique_ptr<PreemptedSlot>>  preempted_;
	uint32_t                                    prefill_rr_cursor_ = 0u;

	/* Lock-free telemetry gauges */
	std::atomic<uint32_t> active_slots_{0u};
	std::atomic<uint32_t> decoding_slots_{0u};
	std::atomic<uint32_t> prefilling_slots_{0u};
	std::atomic<uint32_t> pending_slots_{0u};
	std::atomic<bool>     spec_mode_active_{false};
	std::atomic<uint64_t> kv_preemptions_total_{0u};

	/* Reusable scratch buffers for batched decode & speculative verify */
	std::vector<float>              batch_logits_;
	std::vector<float>              draft_logits_;
	std::vector<float>              verify_logits_;
	std::vector<int32_t>            verify_tokens_;
	std::vector<std::vector<float>> draft_probs_;
	std::vector<float>              target_p_;
	std::vector<float>              residual_p_;

	/* Persistent secondary expert worker for ExpertSplit overlap */
	std::mutex              ew_mu_;
	std::condition_variable ew_cv_req_;
	std::condition_variable ew_cv_done_;
	bool                    ew_started_  = false;
	bool                    ew_stop_     = false;
	uint64_t                ew_req_gen_  = 0u;
	uint64_t                ew_done_gen_ = 0u;
	uint32_t                ew_layer_    = 0u;
	uint32_t                ew_n_tokens_ = 0u;
	int                     ew_rc_       = 0;
	std::thread             ew_thread_;

	void ensure_expert_worker();
	void stop_expert_worker();

	void update_status_gauges(bool has_external_waiters = false);
	uint32_t count_active_slots() const;
	uint32_t count_uncommitted_prefill_blocks() const;
	uint32_t count_shared_prefix_blocks(const int32_t *token_ids, uint32_t max_tokens) const;
	uint32_t min_avail_kv_blocks() const;
	uint32_t min_total_kv_blocks() const;
	bool pending_empty() const;
	bool is_solo_spec_ready(bool has_external_waiters, bool require_decoding = true) const;
	bool should_stop_slot(const SlotCtx &slot, int32_t tok_id, bool check_context) const;
	bool is_slot_hybrid(bool solo_spec) const;

	void sweep_cancelled();
	uint32_t try_restore_slot_prefix(SlotCtx &slot, bool solo_spec, bool record_miss = true);
	void commit_slot_kv_blocks(uint32_t slot_id, const int32_t *tokens,
				   uint32_t pos_start, uint32_t n_tokens,
				   bool include_ext_draft = false);
	uint32_t pick_victim_slot(bool require_has_blocks) const;
	int preempt_victim_slot(uint32_t victim_id, std::string *err);
	int reserve_or_preempt(const BatchItem *items, uint32_t n_items,
			       bool &preempted_any, std::string *err,
			       uint32_t prefill_self_slot = UINT32_MAX);
	bool try_resume_preempted(uint32_t free_sid, bool has_external_waiters);
	void admit_pending(bool has_external_waiters);
	void finish_slot(uint32_t slot_id, int rc, const std::string &err_msg);
	void emit_token(SlotCtx &slot, int32_t tok_id);
	void save_slot_checkpoint(SlotCtx &slot, uint32_t seq_n, bool include_secondary,
				  size_t mtp_h_offset = 0u);

	void disable_spec_history_mode(SlotCtx &slot);
	void transition_slot0_from_spec(SlotCtx &slot);

	int run_mtp_prefill_chunk(SlotCtx &slot, uint32_t p, uint32_t n);
	void arm_solo_spec_slot0(SlotCtx &slot);
	int run_prefill_chunk(SlotCtx &slot, std::string *err);
	int run_decode_batch(const std::vector<uint32_t> &dec_slots, std::string *err);
	int commit_speculative_round_state(SlotCtx &slot,
					   const std::vector<int32_t> &verify_tokens,
					   uint32_t K,
					   uint32_t commit_idx,
					   std::string *err);
	int run_speculative_round_slot0(SlotCtx &slot, std::string *err);

	int run_expert_split_layers(const BatchItem *items, uint32_t slot_id,
				    uint32_t pos, uint32_t n_tokens,
				    const std::vector<uint32_t> &stat_slots, std::string *err);
	int run_layer_split_handoff(uint32_t n_tokens, uint32_t seq_tag,
				    double &handoff_us, uint64_t &handoff_count, std::string *err);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_BATCH_SCHEDULER_H */
