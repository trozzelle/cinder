/*
 * Cinder: backend/hip/hip_sidecar_bridge.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/common/sidecar_host.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "backend/hip/sidecar_hip.h"
#include "core/engine_options.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "core/model_config.h"

namespace cinder::hip_internal
{

/* ------------------------------------------------------------------ */
/* Sidecar drafter bridge & trunk tap staging (slot 0)                */
/* ------------------------------------------------------------------ */

SidecarDrafterHost *HipBackend::sidecar_drafter_host()
{
	return sidecar_host_.get();
}
int HipBackend::set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids)
{
	tap_stage_rows_ = 0u;
	if (sidecar_host_ && sidecar_host_->has_loaded(SidecarDrafterKind::DFlash2) &&
	    sidecar_host_->has_loaded(SidecarDrafterKind::Eagle3)) {
		return -EBUSY;
	}
	if (layer_ids.empty()) {
		tap_layers_.clear();
		return 0;
	}
	if (!fn_d2_capture_tap_ || experts_only_ || layers_.empty())
		return -ENOTSUP;
	for (size_t i = 0u; i < layer_ids.size(); i++) {
		if (layer_ids[i] < layer_start_ || layer_ids[i] >= layer_end_)
			return -EINVAL;
		for (size_t j = 0u; j < i; j++) {
			if (layer_ids[j] == layer_ids[i])
				return -EINVAL;
		}
	}
	if (int src = tap_layers_supported(layer_ids); src != 0)
		return src;
	if (sidecar_host_) {
		if (const int vrc = sidecar_hip_host()->validate_tap_layers_for_loaded(layer_ids);
		    vrc != 0) {
			return vrc;
		}
	}
	tap_layers_ = layer_ids;
	return 0;
}
/* ------------------------------------------------------------------ */
/* Trunk hidden-state tap staging & capture (slot 0)                  */
/* ------------------------------------------------------------------ */

void HipBackend::clear_tap_stage()
{
	free_dev(tap_stage_buf_);
	tap_stage_cap_bytes_ = 0u;
	tap_stage_rows_ = 0u;
	tap_stage_pos_ = 0u;
	tap_layers_.clear();
}
/* Tap staging holds the [n_tokens, n_taps * d_model] rows of the last captured call. */
int HipBackend::ensure_tap_stage(uint32_t rows)
{
	const size_t need =
		static_cast<size_t>(rows) * tap_layers_.size() * cfg_.d_model * sizeof(float);
	if (tap_stage_buf_ && need <= tap_stage_cap_bytes_)
		return 0;
	const int rc = sync(); /* queued ingest kernels may still read the old rows */
	if (rc != 0)
		return rc;
	free_dev(tap_stage_buf_);
	tap_stage_cap_bytes_ = 0u;
	tap_stage_buf_ = alloc_dev(need);
	if (!tap_stage_buf_)
		return -ENOMEM;
	tap_stage_cap_bytes_ = need;
	return 0;
}
/*
 * Whether every layer of `ids` (all inside [layer_start_, layer_end_)) can be tapped on
 * this target. A plain trunk taps the residual after layer L. An mHC Qwen4Exp trunk taps
 * the hc_attn readout at the entry of layer L + 1, so that layer must be owned; other
 * mHC variants (GLM-5) have no tap definition.
 */
int HipBackend::tap_layers_supported(const std::vector<uint32_t> &ids, std::string *why) const
{
	if (cfg_.is_glm5() || cfg_.has_altup() ||
	    (cfg_.has_mhc() && cfg_.mhc_variant != MhcVariant::Qwen4Exp)) {
		if (why) {
			*why = "DFlash2 taps are only defined for plain trunks and the "
			       "Qwen4Exp mHC variant, not AltUp";
		}
		return -ENOTSUP;
	}
	if (!cfg_.has_mhc())
		return 0;
	for (uint32_t id : ids) {
		if (id + 1u >= layer_end_ || !layers_[id + 1u - layer_start_].hc_attn.valid) {
			if (why) {
				*why = "an mHC DFlash2 tap L reads the hc_attn readout at "
				       "the entry of layer L + 1, which this backend does "
				       "not own for L = " +
				       std::to_string(id);
			}
			return -ENOTSUP;
		}
	}
	return 0;
}
/*
 * Decides whether this run_layer_range_slot() call is tapped: slot 0 only, and only when
 * it spans every tap layer (otherwise a row could not be completed). An mHC tap is read at
 * the entry of the next layer, which therefore has to run in this call too.
 */
int HipBackend::tap_begin(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id, uint32_t pos,
                          uint32_t n_tokens, bool &capture)
{
	capture = false;
	tap_stage_rows_ = 0u;
	if (tap_layers_.empty() || slot_id != 0u)
		return 0;
	const uint32_t tap_reach = cfg_.has_mhc() ? 1u : 0u;
	for (uint32_t id : tap_layers_) {
		if (id < layer_start || id + tap_reach >= layer_end)
			return 0;
	}
	const int rc = ensure_tap_stage(n_tokens);
	if (rc != 0)
		return rc;
	tap_stage_pos_ = pos;
	capture = true;
	return 0;
}
/* Copies the d_model-wide [n_tokens, d_model] rows of `src` into every tap column block of tap layer `tap_layer`. */
int HipBackend::capture_tap_rows(const void *src, uint32_t n_tokens, uint32_t tap_layer) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t n_taps = static_cast<uint32_t>(tap_layers_.size());
	for (uint32_t k = 0u; k < n_taps; k++) {
		if (tap_layers_[k] != tap_layer)
			continue;
		const uint32_t row_stride = n_taps * d;
		const uint32_t col_offset = k * d;
		const uint32_t total = n_tokens * d;
		const int rc = launch(fn_d2_capture_tap_, (total + 255u) / 256u, 1u, 256u, 0u, src,
		                      tap_stage_buf_, n_tokens, d, row_stride, col_offset);
		if (rc != 0)
			return rc;
	}
	return 0;
}
/* Plain trunk: tap L is the residual stream after layer L. */
int HipBackend::capture_taps(uint32_t layer, uint32_t n_tokens) const
{
	return capture_tap_rows(hidden_buf_, n_tokens, layer);
}
/*
 * mHC trunk: tap L is the hc_attn readout (`mixed_out`, [n_tokens, d_model]) at the entry
 * of layer L + 1, so the attention-stage pre-mix x_norm_buf_ of `layer` feeds the taps
 * listening to layer - 1.
 */
int HipBackend::capture_mixed_taps(uint32_t layer, uint32_t n_tokens) const
{
	if (layer == 0u)
		return 0;
	return capture_tap_rows(x_norm_buf_, n_tokens, layer - 1u);
}
SidecarHipHost *HipBackend::sidecar_hip_host()
{
	return static_cast<SidecarHipHost *>(sidecar_host_.get());
}
const SidecarHipHost *HipBackend::sidecar_hip_host() const
{
	return static_cast<const SidecarHipHost *>(sidecar_host_.get());
}
void HipBackend::snapshot_sidecar_bridge(SidecarTargetBridge &out_bridge,
                                         HipSidecarCoreKernels &out_kernels, void *&out_dummy_buf,
                                         MatmulPath &out_matmul_path,
                                         uint32_t &out_fast_prefill_min_tokens,
                                         HeadScreenMode &out_head_screen_mode,
                                         bool &out_tap_capture_ready) const
{
	out_bridge = SidecarTargetBridge{};
	out_bridge.target_cfg = &cfg_;
	out_bridge.layer_start = layer_start_;
	out_bridge.layer_end = layer_end_;
	out_bridge.max_seq_len = max_seq_len_;
	out_bridge.has_trunk_layers = !experts_only_ && !layers_.empty();
	out_bridge.embed_tokens_weight =
		(has_embed_ && token_embd_.valid()) ? &token_embd_ : nullptr;
	out_bridge.lm_head_weight = (has_head_ && lm_head_.valid()) ? &lm_head_ : nullptr;
	out_bridge.tap_stage_view = tap_stage_buf_;
	out_bridge.tap_stage_rows = tap_stage_rows_;
	out_bridge.tap_stage_pos = tap_stage_pos_;

	out_kernels.rmsnorm = fn_rmsnorm_;
	out_kernels.swiglu = fn_swiglu_;
	out_kernels.add_residual = fn_add_res_;
	out_kernels.head_screen_draft_2b = fn_head_screen_draft_2b_;

	out_dummy_buf = dummy_buf_;
	out_matmul_path = matmul_path_;
	out_fast_prefill_min_tokens = fast_prefill_min_tokens_;
	out_head_screen_mode = head_screen_mode_;
	out_tap_capture_ready = (fn_d2_capture_tap_ != nullptr);
}
void HipBackend::sidecar_snapshot_thunk(void *ctx, SidecarTargetBridge &out_bridge,
                                        HipSidecarCoreKernels &out_kernels, void *&out_dummy_buf,
                                        MatmulPath &out_matmul_path,
                                        uint32_t &out_fast_prefill_min_tokens,
                                        HeadScreenMode &out_head_screen_mode,
                                        bool &out_tap_capture_ready)
{
	static_cast<const HipBackend *>(ctx)->snapshot_sidecar_bridge(
		out_bridge, out_kernels, out_dummy_buf, out_matmul_path,
		out_fast_prefill_min_tokens, out_head_screen_mode, out_tap_capture_ready);
}
int HipBackend::sidecar_validate_taps_thunk(void *ctx, const std::vector<uint32_t> &ids,
                                            std::string *why)
{
	return static_cast<const HipBackend *>(ctx)->tap_layers_supported(ids, why);
}
void HipBackend::sidecar_on_loaded_thunk(void *ctx, const std::vector<uint32_t> &tap_layers)
{
	auto *self = static_cast<HipBackend *>(ctx);
	self->tap_layers_ = tap_layers;
	self->tap_stage_rows_ = 0u;
}
void HipBackend::sidecar_on_tap_resolved_thunk(void *ctx, hipFunction_t tap_fn)
{
	static_cast<HipBackend *>(ctx)->fn_d2_capture_tap_ = tap_fn;
}
void HipBackend::sidecar_clear_stage_rows_thunk(void *ctx)
{
	static_cast<HipBackend *>(ctx)->tap_stage_rows_ = 0u;
}
void HipBackend::sidecar_mark_dirty_thunk(void *ctx)
{
	static_cast<HipBackend *>(ctx)->stream_dirty_ = true;
}
int HipBackend::sidecar_sync_thunk(void *ctx)
{
	return static_cast<const HipBackend *>(ctx)->sync_impl();
}
HipSidecarTargetBridge HipBackend::make_sidecar_bridge()
{
	HipSidecarTargetBridge b{};
	b.ctx = this;
	b.snapshot_bridge = &HipBackend::sidecar_snapshot_thunk;
	b.validate_tap_layers = &HipBackend::sidecar_validate_taps_thunk;
	b.on_drafter_loaded = &HipBackend::sidecar_on_loaded_thunk;
	b.on_tap_capture_resolved = &HipBackend::sidecar_on_tap_resolved_thunk;
	b.clear_tap_stage_rows = &HipBackend::sidecar_clear_stage_rows_thunk;
	b.mark_stream_dirty = &HipBackend::sidecar_mark_dirty_thunk;
	b.sync_stream = &HipBackend::sidecar_sync_thunk;
	b.apply_target_lm_head_lora = &HipBackend::sidecar_apply_lm_head_lora_thunk;
	return b;
}

} /* namespace cinder::hip_internal */
