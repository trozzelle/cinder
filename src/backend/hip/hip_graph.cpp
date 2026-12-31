/*
 * Cinder: backend/hip/hip_graph.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/hip_graph_cache.h"
#include "core/model_config.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/moe_expert_cache.h"
#include "backend/hip/hip_runtime.h"

namespace cinder::hip_internal
{

/* ------------------------------------------------------------------ */
/* HIP Graph decode capture                                           */
/* ------------------------------------------------------------------ */

/* Decode steps may record and replay: the runtime can, and neither the engine option nor the environment says no. */
bool HipBackend::graph_enabled() const
{
	/* Cached-expert layers upload weights and read the router's picks on the host mid-layer, which no graph can record. */
	return graph_ready_ && graph_requested_ && !moe_cache_.enabled();
}
/*
 * A single-token decode step through a layer range replays as one graph when every kernel in it is
 * a static launch: graphs on, paged KV (the indirect attention kernels read block tables), no
 * recurrent history ring (its cursor is a host-advanced kernel argument), and indirect QSA kernels
 * present whenever the range contains QSA layers. PLE layers use pre-uploaded ple_emb_buf_ and
 * slot-keyed conv state (static per slot when rec_history_enabled_ is false and lookup is enabled).
 * MLA decode always runs eagerly: its kernels have no indirect variants.
 */
bool HipBackend::graph_decode_eligible(uint32_t layer_start, uint32_t layer_end, uint32_t n_tokens,
                                       bool batched) const
{
	const bool lookup_disabled =
		scope_disable_lookup_slot() || (batched && scope_disable_lookup_item(0u));
	if (!graph_enabled() || n_tokens != 1u ||
	    !(state_coord_.has_paged_kv() || state_coord_.has_swa_ring()) || rec_history_enabled_ ||
	    cfg_.uses_mla() || lookup_disabled)
		return false;
	for (uint32_t l = layer_start; l < layer_end; l++) {
		const HipLayerWeights &lw = layers_[l - layer_start_];
		if (lw.has_qsa && !qsa_graph_ready_)
			return false;
		if (moe_layer_uses_limited_path(lw))
			return false;
	}
	return true;
}
uint32_t HipBackend::gqa_splitk_group_size(uint32_t nkvh, uint32_t hd) const
{
	const uint32_t eff_nkvh = (nkvh > 0u) ? nkvh : cfg_.n_kv_heads;
	const uint32_t eff_hd = (hd > 0u) ? hd : cfg_.head_dim;
	if (eff_nkvh == 0u || cfg_.n_heads == 0u || (cfg_.n_heads % eff_nkvh) != 0u)
		return 1u;
	if (eff_hd != 64u && eff_hd != 128u && eff_hd != 256u)
		return 1u;
	const uint32_t r = cfg_.n_heads / eff_nkvh;
	if (r <= 4u)
		return r;
	if ((r % 4u) == 0u)
		return 4u;
	if ((r % 3u) == 0u)
		return 3u;
	if ((r % 2u) == 0u)
		return 2u;
	return 1u;
}
/* Attention split count for n_items queries over max_seq cached rows (1 = one pass). */
uint32_t HipBackend::attention_split_count(uint32_t n_items, uint32_t max_seq, uint32_t nkvh,
                                           uint32_t hd) const
{
	if (n_items <= splitk_max_items_ && splitk_o_buf_ && splitk_ml_buf_) {
		const uint32_t grp_sz = gqa_splitk_group_size(nkvh, hd);
		if (grp_sz >= 2u && fn_gqa_paged_splitk_gqa_)
			return choose_split_k(max_seq, cfg_.n_heads / grp_sz, n_items,
			                      kGqaSplitKTargetWg, kMaxGqaSplitK, 128u);
		return choose_split_k(max_seq, cfg_.n_heads, n_items, kHipSplitKTargetWg);
	}
	return 1u;
}
/* Uploads the step's DecodeStepArgs: an ordinary async copy, never part of a recording. */
int HipBackend::upload_step_args(uint32_t pos, uint32_t slot_id)
{
	if (step_args_pending_) {
		int rc = sync();
		if (rc != 0)
			return rc;
	}
	h_step_args_ = DecodeStepArgs{pos, pos + 1u, slot_id, 0u, rope_position(slot_id, pos)};
	int rc = memcpy_async(d_step_args_, &h_step_args_, sizeof(h_step_args_),
	                      kHipMemcpyHostToDevice);
	if (rc != 0)
		return rc;
	step_args_pending_ = true;
	return 0;
}
void *HipBackend::next_layer_fused_norm_w(uint32_t l, uint32_t layer_end,
                                          const HipLayerWeights &lw) const
{
	if (cfg_.use_layer_norm || cfg_.parallel_attn_ffn || l + 1u >= layer_end || lw.has_altup ||
	    lw.glm5_hc_ffn.valid || lw.hc_ffn.valid || lw.has_gemma4_ple ||
	    lw.layer_output_scale != 1.0f || cfg_.has_residual_scale() ||
	    cfg_.single_sublayer_blocks)
		return nullptr;
	const HipLayerWeights &nlw = layers_[(l + 1u) - layer_start_];
	if (nlw.has_ple || nlw.glm5_hc_attn.valid || nlw.hc_attn.valid || !nlw.attn_norm_w)
		return nullptr;
	if (lw.is_moe && lw.has_shared_expert)
		return (!lw.ffn_post_norm_w && fn_shexp_gate_add_res_rmsnorm_) ? nlw.attn_norm_w
		                                                               : nullptr;
	return fn_add_res_rmsnorm_ ? nlw.attn_norm_w : nullptr;
}
int HipBackend::run_layer_loop(uint32_t layer_start, uint32_t layer_end, uint32_t pos,
                               uint32_t n_tokens, uint32_t slot_id, const GraphDecodeStep *ind,
                               bool capture_scope, bool capture_taps, const uint32_t *batch_slots,
                               const uint32_t *batch_positions, bool batched)
{
	int rc = 0;
	bool pre_attn_norm_done = false;
	for (uint32_t l = layer_start; l < layer_end; l++) {
		const size_t idx = l - layer_start_;
		tap_mixed_live_ = capture_taps && cfg_.has_mhc();
		tap_run_layer_ = l;
		if (capture_scope) {
			rc = run_instrumented_layer(l, layers_[idx], states_[idx], pos, n_tokens,
			                            slot_id, batch_slots, batch_positions, ind,
			                            /*capture_scope=*/true, batched);
			pre_attn_norm_done = false;
		} else {
			/* A DeepStack residual lands after the layer, so the next layer's fused norm cannot be reused. */
			void *next_norm_w =
				(!batched && pending_deepstack_.count(l) != 0u)
					? nullptr
					: next_layer_fused_norm_w(l, layer_end, layers_[idx]);
			rc = run_full_layer_impl(layers_[idx], states_[idx], pos, n_tokens, slot_id,
			                         batch_slots, batch_positions, false, ind, nullptr,
			                         pre_attn_norm_done, next_norm_w);
			pre_attn_norm_done = (next_norm_w != nullptr);
		}
		if (rc != 0)
			break;
		if (!batched && !capture_scope && !pending_deepstack_.empty()) {
			rc = apply_deepstack(l, n_tokens);
			if (rc != 0)
				break;
		}
		if (capture_taps && !cfg_.has_mhc()) {
			rc = this->capture_taps(l, n_tokens);
			if (rc != 0)
				break;
		}
	}
	tap_mixed_live_ = false;
	return rc;
}
/*
 * One single-token decode step of a layer range through the graph cache: DecodeStepArgs go to the
 * device first, then the whole range replays as one graph, recorded by the first step with this
 * key. Without a usable graph the cache runs the same indirect kernels eagerly.
 */
int HipBackend::run_layers_graphed(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id,
                                   uint32_t pos)
{
	int rc = upload_step_args(pos, slot_id);
	if (rc != 0)
		return rc;

	bool has_dense_full_attn = false;
	bool has_active_qsa = false;
	uint32_t max_qsa_kpool = 0u;
	uint32_t dense_eff_seq =
		0u; /* widest per-layer attended span: SWA layers see at most their window */
	for (uint32_t l = layer_start; l < layer_end; l++) {
		const HipLayerWeights &lw = layers_[l - layer_start_];
		if (lw.kind != LayerKind::FullAttention)
			continue;
		if (lw.has_qsa && should_run_qsa_sparse(lw, pos + 1u)) {
			has_active_qsa = true;
			if (lw.qsa_kpool > max_qsa_kpool)
				max_qsa_kpool = lw.qsa_kpool;
		} else {
			has_dense_full_attn = true;
			const uint32_t w = states_[l - layer_start_].sliding_window;
			dense_eff_seq = std::max(dense_eff_seq,
			                         (w > 0u) ? std::min(pos + 1u, w) : (pos + 1u));
		}
	}
	const uint32_t dense_splits =
		has_dense_full_attn ? attention_split_count(1u, dense_eff_seq) : 1u;
	const uint32_t qsa_splits =
		has_active_qsa ? attention_split_count(
					 1u, std::min<uint32_t>(pos + 1u,
	                                                        cfg_.indexer_top_k + max_qsa_kpool))
			       : 1u;
	const GraphDecodeStep mode{dense_splits, qsa_splits};
	static_assert(kMaxSplitK <= 0xFFu, "HipGraphKey::shape packs split counts in 8-bit lanes");
	HipGraphKey key{};
	key.v_start = layer_start;
	key.v_end = layer_end;
	key.slot_id = slot_id;
	key.matmul_path = static_cast<uint32_t>(active_matmul_path());
	key.kv_gen = graph_gen_;
	key.shape = mode.n_splits | (mode.qsa_n_splits << 8) | (has_active_qsa ? (1u << 16) : 0u);
	/* A recording starts from an idle stream. */
	if (stream_dirty_ && graph_cache_.needs_capture(key)) {
		rc = sync();
		if (rc != 0)
			return rc;
	}

	struct Step {
		HipBackend *self;
		uint32_t layer_start;
		uint32_t layer_end;
		uint32_t pos;
		uint32_t slot_id;
		const GraphDecodeStep *mode;
	} step{this, layer_start, layer_end, pos, slot_id, &mode};
	rc = graph_cache_.run_or_capture(key, rt_.stream(), [&step]() {
		return step.self->run_layer_loop(step.layer_start, step.layer_end, step.pos, 1u,
		                                 step.slot_id, step.mode);
	});
	stream_dirty_ = true; /* a replay leaves work on the stream */
	return rc;
}
/*
 * Destroys every cached graph. A graph freezes buffer and weight pointers, kernel choices and the
 * slot / layer range it ran, so it cannot outlive a change to any of them.
 */
void HipBackend::invalidate_graphs()
{
	graph_gen_++;
	if (graph_cache_.size() != 0u)
		(void)sync(); /* a replay in flight may still read what is about to change */
	graph_cache_.invalidate_all();
}

} /* namespace cinder::hip_internal */
