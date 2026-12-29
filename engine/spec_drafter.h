/*
 * Cinder: engine/spec_drafter.h
 *
 * Unified speculative drafter interfaces:
 *   - SidecarDrafterHost: zero-copy device-resident sidecar capability (DFlash2, EAGLE-3)
 *     implemented by CpuRefBackend and standalone SidecarMetalHost / SidecarHipHost
 *     adapters via SidecarTargetBridge.
 *   - SidecarTargetBridge: narrow trunk descriptor exposing target embed_tokens, lm_head,
 *     and tap-staging handles to standalone SidecarMetalHost / SidecarHipHost adapters.
 *   - SpecDrafter: scheduler-facing drafter abstraction covering External, Mtp, DFlash2,
 *     Eagle3, Ngram, and PredictionCursor, including hybrid prompt-copy extension and
 *     adaptive draft-length resolution.
 */
#ifndef CINDER_ENGINE_SPEC_DRAFTER_H
#define CINDER_ENGINE_SPEC_DRAFTER_H

#include "draft_hybrid.h"
#include "core/engine_options.h"
#include "text/prediction_cursor.h"
#include "spec_adaptive.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

struct macrdna_metal_buf;

namespace cinder
{

class ComputeBackend;
struct EngineOptions;
struct ModelConfig;
class TokenConstraint;
class Tokenizer;

enum class SidecarDrafterKind : uint8_t {
	DFlash2 = 0,
	Eagle3 = 1,
};

struct SidecarDraftResult {
	std::vector<int32_t> tokens;
	std::vector<float> logits; /* populated only when want_logits == true */
};

/*
 * Narrow target-trunk seam supplying target embedding, lm_head, and tap-staging
 * descriptors/handles to standalone SidecarMetalHost and SidecarHipHost adapters.
 *
 * Lifetime, borrowing, synchronization, and tap-stage invalidation rules:
 *   - Per-operation borrowing: every pointer in SidecarTargetBridge is a non-owning
 *     borrowed view into the target ComputeBackend valid ONLY for a single
 *     SidecarDrafterHost call (load, propose, commit_taps, rollback_kv, reset_state).
 *     Adapters must never retain or cache bridge pointers across target load_model(),
 *     reset_state(), set_hidden_tap_layers(), run_layer_range_slot(), or backend
 *     destruction. Target embed_tokens_weight and lm_head_weight remain backend-owned
 *     and immutable post-load_model(); adapters must only read them.
 *   - Synchronization: callers must ensure target bind_thread() is active on the calling
 *     thread before sidecar operations. tap_stage_view is written by target
 *     run_layer_range_slot() and read by commit_taps() on the shared device queue/stream
 *     (or after target sync() before host-visible inspection or buffer reallocation).
 *   - Tap-stage invalidation: tap_stage_view, tap_stage_rows, and tap_stage_pos reflect
 *     only the immediately preceding slot-0 run_layer_range_slot() call that covered all
 *     armed tap layers. tap_stage_rows is cleared to 0 (invalidating uncommitted staged
 *     taps) on any subsequent run_layer_range_slot() (including batched, non-slot-0, or
 *     partial-layer calls), set_hidden_tap_layers(), commit_taps() (even when
 *     n_accepted == 0), rollback_kv(), reset_state(), load(), or target reset/reload.
 *     commit_taps() must reject n_accepted > tap_stage_rows with -EINVAL.
 */
struct SidecarTargetBridge {
	const ModelConfig *target_cfg = nullptr;
	uint32_t layer_start = 0u;
	uint32_t layer_end = 0u;
	uint32_t max_seq_len = 0u;
	bool has_trunk_layers = false;
	const void *embed_tokens_weight = nullptr; /* backend-owned MetalWeight* or HipWeight* */
	const void *lm_head_weight = nullptr;      /* backend-owned MetalWeight* or HipWeight* */
	const void *tap_stage_view = nullptr;      /* backend-owned tap staging handle */
	uint32_t tap_stage_rows = 0u;
	uint32_t tap_stage_pos = 0u;
};

/*
 * Zero-copy device-resident sidecar drafter capability exposed by ComputeBackend::sidecar_drafter_host()
 * (implemented by CpuRefBackend and standalone SidecarMetalHost / SidecarHipHost adapters).
 */
class SidecarDrafterHost
{
public:
	virtual ~SidecarDrafterHost() = default;

	virtual int load(SidecarDrafterKind kind, const std::string &dir,
	                 std::string *err = nullptr) = 0;
	virtual bool has_loaded(SidecarDrafterKind kind) const = 0;
	virtual uint32_t max_draft_tokens() const = 0; /* block_size - 1 for DFlash2, 0 if none */
	virtual uint32_t block_size() const
	{
		return 0u;
	}
	virtual int propose(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
	                    SidecarDraftResult &out, bool want_logits = false,
	                    std::string *err = nullptr) = 0;
	virtual int commit_taps(const int32_t *accepted_tokens, uint32_t n_accepted) = 0;
	virtual int rollback_kv(size_t new_kv_len, std::string *err = nullptr) = 0;
	virtual int reset_state() = 0;
};

enum class SpecDrafterKind : uint8_t {
	External = 0,
	Mtp = 1,
	DFlash2 = 2,
	Eagle3 = 3,
	Ngram = 4,
	PredictionCursor = 5,
};

struct SpecProposeContext {
	int32_t anchor_token = 0;
	uint32_t pos = 0u;
	uint32_t max_drafts = 0u;
	uint32_t vocab_size = 0u;
	bool stochastic = false;
	const EngineOptions *eff_opts = nullptr;
	std::mt19937_64 *rng = nullptr;
	TokenConstraint *constraint = nullptr;
	const Tokenizer *tokenizer = nullptr;
	PromptCopyMatcher *copy_matcher = nullptr;
	const HybridDraftConfig *hybrid_cfg = nullptr;
	bool hybrid_copy_allowed = false;
	uint32_t hybrid_max_k = 0u;
	uint32_t active_slots = 1u;
	uint32_t ngram_min_match = 2u;
	PredictionCursor *pred_cursor = nullptr;
	size_t cur_mtp_h_offset = 0u;
	bool mtp_has_prev_h = false;
	std::vector<float> *scratch_logits = nullptr;
};

struct SpecProposeOutcome {
	std::vector<int32_t> tokens;
	std::vector<std::vector<float>> draft_probs;
	bool counts_draft_time = true;
	bool ngram_miss = false;
};

struct SpecCommitContext {
	const int32_t *verify_tokens = nullptr;
	uint32_t K = 0u;
	uint32_t commit_idx = 0u;
	uint32_t slot_pos = 0u;
	bool done = false;
	bool taps_armed = false;
	bool draft_zero_replay = false;
	bool draft_has_recurrent = false;
	size_t cur_mtp_h_offset = 0u;
	bool mtp_has_prev_h = false;
};

struct SpecCommitOutcome {
	bool tap_commit_failed = false;
	int tap_commit_rc = 0;
	size_t next_mtp_h_offset = 0u;
	bool next_mtp_has_prev_h = false;
	double handoff_us = 0.0;
	uint64_t handoff_count = 0u;
};

/* Unified scheduler-facing drafter contract covering External, Mtp, DFlash2, Eagle3, Ngram, PredictionCursor. */
class SpecDrafter
{
public:
	virtual ~SpecDrafter() = default;

	virtual SpecDrafterKind kind() const = 0;
	virtual DraftMode mode() const = 0;
	virtual bool supports_batched() const = 0;
	virtual bool supports_hybrid_copy() const
	{
		return false;
	}
	virtual bool fallback_to_plain_on_propose_error() const
	{
		return false;
	}
	virtual bool uses_target_taps() const
	{
		return false;
	}
	virtual bool owns_secondary_kv_blocks() const
	{
		return false;
	}
	virtual uint32_t max_round_drafts(uint32_t requested_max_drafts) const
	{
		return requested_max_drafts;
	}

	virtual int arm_slot0_taps(ComputeBackend &target, const std::vector<uint32_t> &tap_layers)
	{
		(void)target;
		(void)tap_layers;
		return 0;
	}
	virtual int disarm_slot0_taps(ComputeBackend &target)
	{
		(void)target;
		return 0;
	}
	virtual int prepare_round_state(bool draft_zero_replay, bool draft_has_recurrent,
	                                std::string *err = nullptr)
	{
		(void)draft_zero_replay;
		(void)draft_has_recurrent;
		(void)err;
		return 0;
	}

	virtual int propose_slot0_round(const SpecProposeContext &ctx, SpecProposeOutcome &out,
	                                std::string *err = nullptr) = 0;

	virtual int maintain_on_zero_draft(const SpecProposeContext &ctx,
	                                   std::string *err = nullptr)
	{
		(void)ctx;
		(void)err;
		return 0;
	}

	virtual int commit_prefill_taps(ComputeBackend &target, const int32_t *tokens,
	                                uint32_t n_tokens)
	{
		(void)target;
		(void)tokens;
		(void)n_tokens;
		return 0;
	}

	virtual int commit_slot0_round(const SpecCommitContext &ctx, SpecCommitOutcome &out,
	                               std::string *err = nullptr) = 0;

	virtual void truncate_kv_on_reject(uint32_t keep_blks)
	{
		(void)keep_blks;
	}

	virtual int rollback_slot0(size_t new_kv_len, std::string *err = nullptr)
	{
		(void)new_kv_len;
		(void)err;
		return 0;
	}
	virtual int reset_slot0()
	{
		return 0;
	}
};

int sync_recurrent_after_verify(ComputeBackend &be, const ModelConfig &cfg,
                                const int32_t *verify_tokens, uint32_t accepted_len,
                                uint32_t pos_before_round, std::string *err = nullptr);

uint32_t resolve_adaptive_draft_k(const EngineOptions &opts, const AdaptiveDraftController &ctrl,
                                  uint32_t hard_max_k, uint32_t active_slots,
                                  bool &adaptive_backed_off);

std::unique_ptr<SpecDrafter> make_sidecar_spec_drafter(SidecarDrafterHost &host,
                                                       SidecarDrafterKind kind,
                                                       ComputeBackend *primary);

std::unique_ptr<SpecDrafter> make_ngram_spec_drafter(PromptCopyMatcher *matcher = nullptr,
                                                     uint32_t min_match = 2u);

std::unique_ptr<SpecDrafter>
make_prediction_cursor_spec_drafter(PredictionCursor *cursor = nullptr);

std::unique_ptr<SpecDrafter> make_mtp_spec_drafter(ComputeBackend *primary, ComputeBackend *draft,
                                                   macrdna_metal_buf *shared,
                                                   uint32_t mtp_hidden_dim, uint32_t vocab_size,
                                                   bool wire_f32);

std::unique_ptr<SpecDrafter> make_external_spec_drafter(ComputeBackend *draft,
                                                        const ModelConfig *draft_cfg);

} /* namespace cinder */

#endif /* CINDER_ENGINE_SPEC_DRAFTER_H */
