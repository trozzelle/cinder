/*
 * Cinder: src/backend/common/sidecar_host.h
 *
 * Backend-layer sidecar drafter capability contract (DFlash2, EAGLE-3):
 *   - SidecarDrafterKind: sidecar architecture tag
 *   - SidecarDraftResult: proposed token / optional logit buffer
 *   - SidecarTargetBridge: narrow trunk descriptor exposing target embed_tokens, lm_head,
 *     and tap-staging handles to standalone SidecarMetalHost / SidecarHipHost adapters
 *   - SidecarDrafterHost: zero-copy device-resident sidecar capability exposed by
 *     ComputeBackend::sidecar_drafter_host()
 */
#ifndef CINDER_BACKEND_COMMON_SIDECAR_HOST_H
#define CINDER_BACKEND_COMMON_SIDECAR_HOST_H

#include "core/model_config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{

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

} /* namespace cinder */

#endif /* CINDER_BACKEND_COMMON_SIDECAR_HOST_H */
