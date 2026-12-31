/*
 * Cinder: backend/metal/metal_kv_state.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/common/backend_state_coordinator.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/metal_residency.h"
#include "backend/metal/metal_runtime.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "core/rope_math.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cinder::metal_internal
{

int MetalBackend::alloc_state_paged(const KvPoolConfig &cfg)
{
	id<MTLBuffer> new_rope_buf = nil;
	float new_rope_mscale = rope_mscale_;
	bool update_longrope = false;
	if ((!layers_.empty() || mtp_.loaded) && cfg.max_seq_len > 0u &&
	    cfg_.rope_scaling.type == RopeScalingType::LongRope && !cfg_.uses_mla() &&
	    !cfg_.is_inkling2() && (!cfg_.is_bidirectional() || cfg_.encoder.use_rope)) {
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
		if (rdim >= 2u) {
			std::vector<float> tbl;
			const int rrc =
				compute_rope_inv_freq(rdim, cfg_.rope_theta, cfg_.rope_scaling, tbl,
			                              new_rope_mscale, cfg.max_seq_len);
			if (rrc != 0)
				return rrc;
			new_rope_buf = alloc_shared_buf(tbl.size() * sizeof(float));
			if (new_rope_buf == nil)
				return -ENOMEM;
			std::memcpy([new_rope_buf contents], tbl.data(),
			            tbl.size() * sizeof(float));
			update_longrope = true;
		}
	}
	const int rc = state_coord_.alloc_state_paged(cfg, *this);
	if (rc != 0) {
		release_buf(new_rope_buf);
		return rc;
	}
	if (update_longrope) {
		const int sync_rc = sync();
		release_buf(rope_inv_freq_buf_);
		rope_inv_freq_buf_ = new_rope_buf;
		rope_mscale_ = new_rope_mscale;
		if (sync_rc != 0)
			return sync_rc;
	}
	rt_.residency().commit_if_dirty();
	return 0;
}

int MetalBackend::grow_kv_pool(uint32_t new_num_blocks)
{
	return state_coord_.grow_kv_pool(new_num_blocks, *this);
}

bool MetalBackend::can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const
{
	return state_coord_.can_reserve_batch_kv_blocks(items, n_items);
}

int MetalBackend::reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items)
{
	return state_coord_.reserve_batch_kv_blocks(items, n_items);
}

uint32_t MetalBackend::count_matching_prefix_blocks(const int32_t *token_ids,
                                                    uint32_t n_tokens) const
{
	return state_coord_.count_matching_prefix_blocks(token_ids, n_tokens);
}

int MetalBackend::match_and_pin_prefix_blocks(uint32_t slot_id, const int32_t *token_ids,
                                              uint32_t n_tokens, uint32_t &matched_tokens_out)
{
	return state_coord_.match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens,
	                                                matched_tokens_out);
}

int MetalBackend::commit_full_kv_blocks(uint32_t slot_id, const int32_t *all_token_ids,
                                        uint32_t pos_start, uint32_t n_tokens)
{
	return state_coord_.commit_full_kv_blocks(slot_id, all_token_ids, pos_start, n_tokens);
}

void MetalBackend::truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks)
{
	state_coord_.truncate_slot_kv_blocks(slot_id, keep_blocks);
}

KvPoolStats MetalBackend::kv_pool_stats() const
{
	return state_coord_.kv_pool_stats();
}

bool MetalBackend::is_portable_pure_kv() const
{
	return state_coord_.is_portable_pure_kv();
}

uint32_t MetalBackend::max_slots() const
{
	return state_coord_.max_slots();
}

void MetalBackend::reset_slot(uint32_t slot_id)
{
	state_coord_.reset_slot(slot_id, *this);
}

void MetalBackend::reset_state()
{
	clear_pending_multimodal();
	state_coord_.reset_state(*this);
}

int MetalBackend::snapshot_recurrent_state()
{
	return copy_recurrent_states(true);
}

int MetalBackend::rollback_recurrent_state()
{
	return copy_recurrent_states(false);
}

int MetalBackend::set_recurrent_history_mode(bool enabled, uint32_t max_slots)
{
	int rc = sync();
	if (rc != 0)
		return rc;

	if (!enabled) {
		rec_history_enabled_ = false;
		rec_history_max_slots_ = 0u;
		for (auto &st : states_) {
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
		}
		return 0;
	}
	if (max_slots == 0u)
		return -EINVAL;
	if (states_.size() != layers_.size())
		return -EINVAL;

	for (auto &st : states_) {
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
	}

	if (max_slots > hist_alloc_slots_) {
		@autoreleasepool {
			bool oom = false;
			for (size_t idx = 0; idx < layers_.size(); idx++) {
				auto &st = states_[idx];
				release_buf(st.hist_conv);
				release_buf(st.hist_s);
				release_buf(st.hist_ple_conv);

				if (st.conv_bytes > 0u) {
					st.hist_conv = alloc_zero_buf(
						static_cast<size_t>(max_slots) * st.conv_bytes);
					if (st.hist_conv == nil) {
						oom = true;
						break;
					}
				}
				if (st.s_bytes > 0u) {
					st.hist_s = alloc_zero_buf(static_cast<size_t>(max_slots) *
					                           st.s_bytes);
					if (st.hist_s == nil) {
						oom = true;
						break;
					}
				}
				if (st.ple_conv_bytes > 0u) {
					st.hist_ple_conv = alloc_zero_buf(
						static_cast<size_t>(max_slots) * st.ple_conv_bytes);
					if (st.hist_ple_conv == nil) {
						oom = true;
						break;
					}
				}
			}
			if (oom) {
				for (auto &st : states_) {
					release_buf(st.hist_conv);
					release_buf(st.hist_s);
					release_buf(st.hist_ple_conv);
				}
				hist_alloc_slots_ = 0u;
				rec_history_enabled_ = false;
				rec_history_max_slots_ = 0u;
				return -ENOMEM;
			}
			hist_alloc_slots_ = max_slots;
		}
	}

	rec_history_enabled_ = true;
	rec_history_max_slots_ = max_slots;
	return 0;
}

int MetalBackend::commit_recurrent_slot(uint32_t slot_idx)
{
	if (states_.size() != layers_.size())
		return -EINVAL;
	if (!rec_history_enabled_ || slot_idx >= rec_history_max_slots_)
		return -EINVAL;
	if (!has_any_recurrent_state() && !has_any_kda_ && !has_any_ple_)
		return 0;
	if (slot_idx >= hist_alloc_slots_)
		return -EINVAL;

	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		if (blit == nil)
			return -ENOMEM;

		for (size_t idx = 0; idx < layers_.size(); idx++) {
			auto &st = states_[idx];
			if (st.conv_bytes > 0u && st.hist_conv != nil && st.conv_state != nil &&
			    slot_idx < st.hist_ssm_cursor) {
				[blit copyFromBuffer:st.hist_conv
					     sourceOffset:static_cast<NSUInteger>(
								  static_cast<size_t>(slot_idx) *
								  st.conv_bytes)
						 toBuffer:st.conv_state
					destinationOffset:0u
						     size:static_cast<NSUInteger>(st.conv_bytes)];
			}
			if (st.s_bytes > 0u && st.hist_s != nil && st.delta_s != nil &&
			    slot_idx < st.hist_ssm_cursor) {
				[blit copyFromBuffer:st.hist_s
					     sourceOffset:static_cast<NSUInteger>(
								  static_cast<size_t>(slot_idx) *
								  st.s_bytes)
						 toBuffer:st.delta_s
					destinationOffset:0u
						     size:static_cast<NSUInteger>(st.s_bytes)];
			}
			if (st.ple_conv_bytes > 0u && st.hist_ple_conv != nil &&
			    st.ple_conv_state != nil && slot_idx < st.hist_ple_cursor) {
				[blit copyFromBuffer:st.hist_ple_conv
					     sourceOffset:static_cast<NSUInteger>(
								  static_cast<size_t>(slot_idx) *
								  st.ple_conv_bytes)
						 toBuffer:st.ple_conv_state
					destinationOffset:0u
						     size:static_cast<NSUInteger>(
								  st.ple_conv_bytes)];
			}
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
		}

		[blit endEncoding];
		commit_cb(cb);
	}
	return 0;
}

size_t MetalBackend::layer_state_bytes(uint32_t layer, uint32_t n_tokens) const
{
	return state_coord_.layer_state_bytes(cfg_, layer, n_tokens);
}

int MetalBackend::export_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
                                          uint32_t n_tokens, macrdna_metal_buf_t *shared,
                                          size_t byte_offset)
{
	return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens, shared,
	                                         byte_offset, true, *this);
}

int MetalBackend::import_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
                                          uint32_t n_tokens, macrdna_metal_buf_t *shared,
                                          size_t byte_offset)
{
	return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens, shared,
	                                         byte_offset, false, *this);
}

int MetalBackend::capture_state_snapshot_slot(uint32_t slot_id, uint32_t seq_len,
                                              uint32_t mtp_seq_len, StateSnapshot &out)
{
	const int rc =
		state_coord_.capture_state_snapshot_slot(slot_id, seq_len, mtp_seq_len, out, *this);
	if (rc == 0)
		out.mrope_delta = slot_mrope_delta(slot_id);
	return rc;
}

int MetalBackend::restore_state_snapshot_slot(uint32_t slot_id, const StateSnapshot &snap,
                                              uint32_t restore_seq_len, uint32_t skip_kv_blocks)
{
	const int rc = state_coord_.restore_state_snapshot_slot(slot_id, snap, restore_seq_len,
	                                                        skip_kv_blocks, *this);
	if (rc == 0)
		set_slot_mrope_delta(slot_id, snap.mrope_delta);
	return rc;
}

int MetalBackend::restore_state_snapshot_prefix_slot(uint32_t slot_id, const StateSnapshot &snap,
                                                     uint32_t restore_seq_len,
                                                     uint32_t skip_kv_blocks)
{
	const int rc = state_coord_.restore_state_snapshot_prefix_slot(
		slot_id, snap, restore_seq_len, skip_kv_blocks, *this);
	if (rc == 0)
		set_slot_mrope_delta(slot_id, snap.mrope_delta);
	return rc;
}

void MetalBackend::release_layer_state(MetalLayerState &st)
{
	release_buf(st.k_pool);
	release_buf(st.v_pool);
	release_buf(st.k_cache);
	release_buf(st.v_cache);
	release_buf(st.idx_k_raw);
	release_buf(st.idx_k_pool);
	release_buf(st.dsa_idx);
	release_buf(st.dsa_pool);
	release_buf(st.conv_state);
	release_buf(st.delta_s);
	release_buf(st.snap_conv_state);
	release_buf(st.snap_delta_s);
	release_buf(st.hist_conv);
	release_buf(st.hist_s);
	release_buf(st.ple_conv_state);
	release_buf(st.snap_ple_conv_state);
	release_buf(st.hist_ple_conv);
	st.k_pool_bytes = 0u;
	st.v_pool_bytes = 0u;
	st.kv_bytes = 0u;
	st.idx_k_raw_bytes = 0u;
	st.idx_k_pool_bytes = 0u;
	st.dsa_idx_bytes = 0u;
	st.dsa_pool_bytes = 0u;
	st.conv_bytes = 0u;
	st.s_bytes = 0u;
	st.ple_conv_bytes = 0u;
	st.ring_blocks = 0u;
	st.kv_cap_blocks = 0u;
	st.sliding_window = 0u;
	st.rope_local = false;
}

void MetalBackend::zero_layer_state_slot(MetalLayerState &st, uint32_t slot_id)
{
	zero_buf_slot(st.k_cache, slot_id, st.kv_bytes);
	zero_buf_slot(st.v_cache, slot_id, st.kv_bytes);
	zero_buf_slot(st.idx_k_raw, slot_id, st.idx_k_raw_bytes);
	zero_buf_slot(st.idx_k_pool, slot_id, st.idx_k_pool_bytes);
	zero_buf_slot(st.dsa_idx, slot_id, st.dsa_idx_bytes);
	zero_buf_slot(st.dsa_pool, slot_id, st.dsa_pool_bytes);
	zero_buf_slot(st.conv_state, slot_id, st.conv_bytes);
	zero_buf_slot(st.delta_s, slot_id, st.s_bytes);
	zero_buf_slot(st.ple_conv_state, slot_id, st.ple_conv_bytes);
	if (slot_id == 0u) {
		zero_buf_slot(st.snap_conv_state, 0u, st.conv_bytes);
		zero_buf_slot(st.snap_delta_s, 0u, st.s_bytes);
		zero_buf_slot(st.snap_ple_conv_state, 0u, st.ple_conv_bytes);
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
	}
}

void MetalBackend::reset_slot_locked(uint32_t slot_id)
{
	if (slot_id < max_slots_) {
		if (slot_id < slot_mrope_delta_.size())
			slot_mrope_delta_[slot_id] = 0;
		for (auto &st : states_)
			zero_layer_state_slot(st, slot_id);
		if (slot_id < ple_token_history_slots_.size() &&
		    !ple_token_history_slots_[slot_id].empty()) {
			const int32_t fill_tok =
				(cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
			std::fill(ple_token_history_slots_[slot_id].begin(),
			          ple_token_history_slots_[slot_id].end(), fill_tok);
		}
	}
	if (slot_id == 0u) {
		if (mtp_.loaded)
			zero_layer_state_slot(mtp_state_, 0u);
		h_nextn_first_t_ = 0u;
		h_nextn_tokens_ = 0u;
		last_hidden_tokens_ = 0u;
		mtp_h_tokens_ = 0u;
		tap_stage_rows_ = 0u;
	}
}

void MetalBackend::clear_state()
{
	for (auto &st : states_)
		release_layer_state(st);
	states_.clear();
	release_layer_state(mtp_state_);
	release_buf(block_table_buf_);
	release_buf(splitk_o_buf_);
	release_buf(splitk_ml_buf_);
	splitk_cap_items_ = 0u;
	mla_splitk_cap_hs_ = 0u;
	ple_token_history_slots_.clear();
	gemma4_ple_cur_tokens_ = 0u;
	max_seq_len_ = 0u;
	max_slots_ = 0u;
	rec_history_enabled_ = false;
	rec_history_max_slots_ = 0u;
	hist_alloc_slots_ = 0u;
	mtp_h_tokens_ = 0u;
	h_nextn_first_t_ = 0u;
	h_nextn_tokens_ = 0u;
	last_hidden_tokens_ = 0u;
	tap_stage_rows_ = 0u;
}

int MetalBackend::alloc_layer_state(const MetalLayerWeights &lw, MetalLayerState &st,
                                    uint32_t max_seq_len, uint32_t n_slots, bool is_paged,
                                    size_t k_pool_bytes, size_t v_pool_bytes,
                                    RecurrentStateFormat live_state_format)
{
	const size_t ns = static_cast<size_t>(n_slots);
	if (layer_kind_has_kv(lw.kind)) {
		if (is_paged) {
			st.k_pool_bytes = k_pool_bytes;
			st.v_pool_bytes = v_pool_bytes;
			if (k_pool_bytes > 0u) {
				st.k_pool = alloc_zero_buf(k_pool_bytes);
				if (st.k_pool == nil)
					return -ENOMEM;
			}
			if (v_pool_bytes > 0u) {
				st.v_pool = alloc_zero_buf(v_pool_bytes);
				if (st.v_pool == nil)
					return -ENOMEM;
			}
		} else if (cfg_.uses_mla()) {
			/* Contiguous FP16 latent cache [pos][kv_row_elems] of the slot-0-only MTP block (no V). */
			const size_t kv_bytes = static_cast<size_t>(max_seq_len) *
			                        cfg_.mla.kv_row_elems() * sizeof(uint16_t);
			st.kv_bytes = kv_bytes;
			if (kv_bytes > 0u) {
				st.k_cache = alloc_zero_buf(ns * kv_bytes);
				if (st.k_cache == nil)
					return -ENOMEM;
			}
		} else {
			const size_t kv_bytes = static_cast<size_t>(max_seq_len) * cfg_.n_kv_heads *
			                        cfg_.head_dim * sizeof(uint16_t);
			st.kv_bytes = kv_bytes;
			if (kv_bytes > 0u) {
				st.k_cache = alloc_zero_buf(ns * kv_bytes);
				st.v_cache = alloc_zero_buf(ns * kv_bytes);
				if (st.k_cache == nil || st.v_cache == nil)
					return -ENOMEM;
			}
		}
		if (lw.has_qsa && cfg_.indexer_head_dim > 0u && lw.qsa_kpool > 0u) {
			const size_t raw_bytes = static_cast<size_t>(max_seq_len) *
			                         cfg_.indexer_head_dim * sizeof(float);
			const size_t max_blocks = std::max<size_t>(1u, max_seq_len / lw.qsa_kpool);
			const size_t pool_bytes =
				max_blocks * cfg_.indexer_head_dim * sizeof(float);
			st.idx_k_raw_bytes = raw_bytes;
			st.idx_k_pool_bytes = pool_bytes;
			st.idx_k_raw = alloc_zero_buf(ns * raw_bytes);
			st.idx_k_pool = alloc_zero_buf(ns * pool_bytes);
			if (st.idx_k_raw == nil || st.idx_k_pool == nil)
				return -ENOMEM;
		}
		if (lw.dsa.present) {
			const DsaIndexerParams &dp = cfg_.glm5.dsa;
			const size_t idx_bytes =
				static_cast<size_t>(max_seq_len) * 2u * dp.head_dim * sizeof(float);
			const size_t pool_bytes =
				(static_cast<size_t>(max_seq_len) / dp.kpool + 1u) * dp.head_dim *
				sizeof(float);
			st.dsa_idx_bytes = idx_bytes;
			st.dsa_pool_bytes = pool_bytes;
			st.dsa_idx = alloc_zero_buf(ns * idx_bytes);
			st.dsa_pool = alloc_zero_buf(ns * pool_bytes);
			if (st.dsa_idx == nil || st.dsa_pool == nil)
				return -ENOMEM;
		}
	} else if (!layer_kind_is_ffn_only(lw.kind)) {
		const bool kda = (lw.kind == LayerKind::KdaLinearAttention);
		const bool shortconv = (lw.kind == LayerKind::ShortConv);
		const size_t conv_hist =
			shortconv ? ((cfg_.shortconv_l_cache > 1u)
		                             ? static_cast<size_t>(cfg_.shortconv_l_cache - 1u)
		                             : 0u)
				  : ((cfg_.ssm_conv_kernel > 1u)
		                             ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
		                             : 0u);
		const size_t conv_bytes = kda ? cfg_.glm5.kda.conv_state_elems() * sizeof(float)
		                              : (shortconv ? static_cast<size_t>(cfg_.d_model) *
		                                                     conv_hist * sizeof(float)
		                                           : static_cast<size_t>(cfg_.ssm_qkv_dim) *
		                                                     conv_hist * sizeof(float));
		const size_t s_elems =
			kda ? cfg_.glm5.kda.delta_state_elems()
			    : (shortconv ? 0u
		                         : static_cast<size_t>(cfg_.ssm_val_heads) *
		                                   cfg_.ssm_key_dim * cfg_.ssm_val_dim);
		const size_t s_bytes = recurrent_state_bytes(live_state_format, s_elems);
		st.conv_bytes = conv_bytes;
		st.s_bytes = s_bytes;
		if (conv_bytes > 0u) {
			st.conv_state = alloc_zero_buf(ns * conv_bytes);
			st.snap_conv_state = alloc_zero_buf(conv_bytes);
			if (st.conv_state == nil || st.snap_conv_state == nil)
				return -ENOMEM;
		}
		if (s_bytes > 0u) {
			st.delta_s = alloc_zero_buf(ns * s_bytes);
			st.snap_delta_s = alloc_zero_buf(s_bytes);
			if (st.delta_s == nil || st.snap_delta_s == nil)
				return -ENOMEM;
		}
	}

	if (lw.has_ple && cfg_.ple_conv_kernel > 1u) {
		const size_t dil = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
		const size_t hist_len = static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil;
		const size_t channels = static_cast<size_t>(lw.ple_conv_streams) * cfg_.d_model;
		const size_t pbytes = channels * hist_len * sizeof(float);
		st.ple_conv_bytes = pbytes;
		if (pbytes > 0u) {
			st.ple_conv_state = alloc_zero_buf(ns * pbytes);
			st.snap_ple_conv_state = alloc_zero_buf(pbytes);
			if (st.ple_conv_state == nil || st.snap_ple_conv_state == nil)
				return -ENOMEM;
		}
	}

	return 0;
}

} /* namespace cinder::metal_internal */
