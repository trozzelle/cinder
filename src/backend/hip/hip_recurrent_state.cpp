/*
 * Cinder: backend/hip/hip_recurrent_state.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "core/kv_types.h"
#include "core/model_config.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include "backend/common/backend_state_coordinator.h"

namespace cinder::hip_internal
{

void HipBackend::reset_state()
{
	tap_stage_rows_ = 0u;
	invalidate_graphs();
	clear_pending_multimodal();
	std::fill(slot_mrope_delta_.begin(), slot_mrope_delta_.end(), 0);
	state_coord_.reset_state(*this);
}
void HipBackend::reset_slot(uint32_t slot_id)
{
	if (slot_id == 0u)
		tap_stage_rows_ = 0u;
	invalidate_graphs();
	if (slot_id < slot_mrope_delta_.size())
		slot_mrope_delta_[slot_id] = 0;
	state_coord_.reset_slot(slot_id, *this);
}
int HipBackend::snapshot_recurrent_state()
{
	return copy_recurrent_states(true);
}
int HipBackend::rollback_recurrent_state()
{
	return copy_recurrent_states(false);
}
int HipBackend::set_recurrent_history_mode(bool enabled, uint32_t max_slots)
{
	if (enabled && max_slots == 0u)
		return -EINVAL;
	int rc = bind_thread();
	if (rc != 0)
		return rc;
	rc = sync();
	if (rc != 0)
		return rc;

	free_history_buffers();
	rec_history_enabled_ = enabled;
	rec_history_max_slots_ = enabled ? max_slots : 0u;
	for (auto &st : states_) {
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
	}
	if (!enabled || experts_only_ || states_.empty())
		return 0;

	rc = alloc_history_buffers(max_slots);
	if (rc != 0) {
		rec_history_enabled_ = false;
		rec_history_max_slots_ = 0u;
	}
	return rc;
}
int HipBackend::commit_recurrent_slot(uint32_t slot_idx)
{
	if (!rec_history_enabled_ || slot_idx >= rec_history_max_slots_)
		return -EINVAL;
	if (experts_only_ || states_.size() != layers_.size())
		return 0;
	int brc = bind_thread();
	if (brc != 0)
		return brc;

	for (size_t idx = 0; idx < layers_.size(); idx++) {
		auto &st = states_[idx];
		if (st.conv_bytes > 0u && st.conv_state && st.hist_conv &&
		    slot_idx < st.hist_ssm_cursor) {
			void *src = ptr_add_bytes(st.hist_conv,
			                          static_cast<size_t>(slot_idx) * st.conv_bytes);
			int rc = memcpy_async(st.conv_state, src, st.conv_bytes,
			                      kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
		}
		if (st.s_bytes > 0u && st.delta_s && st.hist_s && slot_idx < st.hist_ssm_cursor) {
			void *src = ptr_add_bytes(st.hist_s,
			                          static_cast<size_t>(slot_idx) * st.s_bytes);
			int rc =
				memcpy_async(st.delta_s, src, st.s_bytes, kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
		}
		if (st.ple_conv_bytes > 0u && st.ple_conv_state && st.hist_ple_conv &&
		    slot_idx < st.hist_ple_cursor) {
			void *src = ptr_add_bytes(st.hist_ple_conv, static_cast<size_t>(slot_idx) *
			                                                    st.ple_conv_bytes);
			int rc = memcpy_async(st.ple_conv_state, src, st.ple_conv_bytes,
			                      kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
		}
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
	}
	return 0;
}
void HipBackend::release_layer_state(HipLayerState &st)
{
	free_dev(st.k_cache);
	free_dev(st.v_cache);
	free_dev(st.k_pool);
	free_dev(st.v_pool);
	free_dev(st.idx_k_raw);
	free_dev(st.idx_k_pool);
	free_dev(st.dsa_idx);
	free_dev(st.dsa_pool);
	free_dev(st.conv_state);
	free_dev(st.delta_s);
	free_dev(st.snap_conv_state);
	free_dev(st.snap_delta_s);
	free_dev(st.hist_conv);
	free_dev(st.hist_s);
	free_dev(st.ple_conv_state);
	free_dev(st.snap_ple_conv_state);
	free_dev(st.hist_ple_conv);
	st = HipLayerState{};
}
void HipBackend::clear_state()
{
	invalidate_graphs();
	for (auto &st : states_)
		release_layer_state(st);
	states_.clear();
	release_layer_state(mtp_state_);
	free_dev(block_table_buf_);
	free_dev(splitk_o_buf_);
	free_dev(splitk_ml_buf_);
	host_block_table_.clear();
	block_table_pending_ = false;
	splitk_max_items_ = 0u;
	mla_splitk_cap_ = 1u;
	ple_token_history_slots_.clear();
	max_seq_len_ = 0u;
	max_slots_ = 0u;
	h_nextn_tokens_ = 0u;
	last_hidden_tokens_ = 0u;
	mtp_h_tokens_ = 0u;
	batch_meta_cached_n_ = 0u;
	slot_mrope_delta_.clear();
	clear_pending_multimodal();
}
void HipBackend::free_history_buffers()
{
	for (auto &st : states_) {
		free_dev(st.hist_conv);
		free_dev(st.hist_s);
		free_dev(st.hist_ple_conv);
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
	}
}
int HipBackend::alloc_history_buffers(uint32_t max_slots)
{
	for (size_t idx = 0; idx < states_.size(); idx++) {
		auto &st = states_[idx];
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
		if (st.conv_bytes > 0u) {
			st.hist_conv =
				alloc_zero_dev(static_cast<size_t>(max_slots) * st.conv_bytes);
			if (!st.hist_conv) {
				free_history_buffers();
				return -ENOMEM;
			}
		}
		if (st.s_bytes > 0u) {
			st.hist_s = alloc_zero_dev(static_cast<size_t>(max_slots) * st.s_bytes);
			if (!st.hist_s) {
				free_history_buffers();
				return -ENOMEM;
			}
		}
		if (st.ple_conv_bytes > 0u) {
			st.hist_ple_conv =
				alloc_zero_dev(static_cast<size_t>(max_slots) * st.ple_conv_bytes);
			if (!st.hist_ple_conv) {
				free_history_buffers();
				return -ENOMEM;
			}
		}
	}
	return 0;
}
int HipBackend::alloc_layer_state(const HipLayerWeights &lw, HipLayerState &st, uint32_t max_seq,
                                  uint32_t max_slots, bool is_mtp, size_t k_pool_bytes,
                                  size_t v_pool_bytes, RecurrentStateFormat live_state_fmt)
{
	const size_t ns = static_cast<size_t>(max_slots);
	if (layer_kind_has_kv(lw.kind)) {
		if (is_mtp) {
			/* MLA keeps one compressed [c_kv | k_pe] row per token and no V cache. */
			const bool latent = cfg_.uses_mla();
			const size_t row_elems =
				latent ? static_cast<size_t>(cfg_.mla.kv_row_elems())
				       : static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
			const size_t kv_bytes =
				static_cast<size_t>(max_seq) * row_elems * sizeof(uint16_t);
			st.kv_bytes = kv_bytes;
			if (kv_bytes > 0u) {
				const size_t total_kv = ns * kv_bytes;
				st.k_cache = alloc_dev(total_kv);
				st.v_cache = latent ? nullptr : alloc_dev(total_kv);
				if (!st.k_cache || (!latent && !st.v_cache))
					return -ENOMEM;
				if (memset_async(st.k_cache, 0, total_kv) != 0 ||
				    (st.v_cache && memset_async(st.v_cache, 0, total_kv) != 0))
					return -EIO;
			}
		} else {
			st.k_pool_bytes = k_pool_bytes;
			st.v_pool_bytes = v_pool_bytes;
			if (k_pool_bytes > 0u) {
				st.k_pool = alloc_dev(k_pool_bytes);
				if (!st.k_pool)
					return -ENOMEM;
				if (memset_async(st.k_pool, 0, k_pool_bytes) != 0)
					return -EIO;
			}
			if (v_pool_bytes > 0u) {
				st.v_pool = alloc_dev(v_pool_bytes);
				if (!st.v_pool)
					return -ENOMEM;
				if (memset_async(st.v_pool, 0, v_pool_bytes) != 0)
					return -EIO;
			}
		}
		if (lw.has_qsa && lw.qsa_kpool > 0u && cfg_.indexer_head_dim > 0u) {
			st.idx_k_raw_bytes = static_cast<size_t>(max_seq) * cfg_.indexer_head_dim *
			                     sizeof(float);
			const size_t max_blk = static_cast<size_t>(max_seq / lw.qsa_kpool) + 1u;
			st.idx_k_pool_bytes = max_blk * cfg_.indexer_head_dim * sizeof(float);
			const size_t total_raw = ns * st.idx_k_raw_bytes;
			const size_t total_pool = ns * st.idx_k_pool_bytes;
			st.idx_k_raw = alloc_dev(total_raw);
			st.idx_k_pool = alloc_dev(total_pool);
			if (!st.idx_k_raw || !st.idx_k_pool)
				return -ENOMEM;
			if (memset_async(st.idx_k_raw, 0, total_raw) != 0 ||
			    memset_async(st.idx_k_pool, 0, total_pool) != 0)
				return -EIO;
		}
		if (lw.has_dsa) {
			/* GLM-5.3 indexer: per-token [key | pool gate] rows (the state snapshot's wire format) and the pooled keys */
			const DsaIndexerParams &dp = cfg_.glm5.dsa;
			st.dsa_idx_bytes =
				static_cast<size_t>(max_seq) * 2u * dp.head_dim * sizeof(float);
			st.dsa_pool_bytes = (static_cast<size_t>(max_seq / dp.kpool) + 2u) *
			                    dp.head_dim * sizeof(float);
			const size_t total_idx = ns * st.dsa_idx_bytes;
			const size_t total_pool = ns * st.dsa_pool_bytes;
			st.dsa_idx = alloc_dev(total_idx);
			st.dsa_pool = alloc_dev(total_pool);
			if (!st.dsa_idx || !st.dsa_pool)
				return -ENOMEM;
			if (memset_async(st.dsa_idx, 0, total_idx) != 0 ||
			    memset_async(st.dsa_pool, 0, total_pool) != 0)
				return -EIO;
			st.dsa_pooled.assign(ns, 0u);
		}
	} else if (layer_kind_is_ffn_only(lw.kind)) {
		/* MlpOnly / MoeOnly: stateless */
	} else {
		size_t s_elems = 0u;
		if (lw.kind == LayerKind::KdaLinearAttention) {
			st.conv_bytes = cfg_.glm5.kda.conv_state_elems() * sizeof(float);
			s_elems = cfg_.glm5.kda.delta_state_elems();
		} else if (lw.kind == LayerKind::ShortConv) {
			const size_t sc_hist =
				(cfg_.shortconv_l_cache > 1u)
					? static_cast<size_t>(cfg_.shortconv_l_cache - 1u)
					: 0u;
			st.conv_bytes = static_cast<size_t>(cfg_.d_model) * sc_hist * sizeof(float);
		} else {
			const size_t conv_hist =
				(cfg_.ssm_conv_kernel > 1u)
					? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
					: 0u;
			st.conv_bytes =
				static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist * sizeof(float);
			s_elems = static_cast<size_t>(cfg_.ssm_val_heads) * cfg_.ssm_key_dim *
			          cfg_.ssm_val_dim;
		}
		st.s_bytes = (s_elems > 0u) ? recurrent_state_bytes(live_state_fmt, s_elems) : 0u;
		if (st.conv_bytes > 0u) {
			const size_t total_conv = ns * st.conv_bytes;
			st.conv_state = alloc_dev(total_conv);
			st.snap_conv_state = alloc_dev(st.conv_bytes);
			if (!st.conv_state || !st.snap_conv_state)
				return -ENOMEM;
			if (memset_async(st.conv_state, 0, total_conv) != 0 ||
			    memset_async(st.snap_conv_state, 0, st.conv_bytes) != 0)
				return -EIO;
		}
		if (st.s_bytes > 0u) {
			const size_t total_s = ns * st.s_bytes;
			st.delta_s = alloc_dev(total_s);
			st.snap_delta_s = alloc_dev(st.s_bytes);
			if (!st.delta_s || !st.snap_delta_s)
				return -ENOMEM;
			if (memset_async(st.delta_s, 0, total_s) != 0 ||
			    memset_async(st.snap_delta_s, 0, st.s_bytes) != 0)
				return -EIO;
		}
	}

	if (lw.has_ple && lw.ple_conv1d_w && cfg_.ple_conv_kernel > 1u) {
		const size_t dil = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
		const size_t hist_len = static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil;
		const size_t ch = static_cast<size_t>(lw.ple_conv_streams) * cfg_.d_model;
		st.ple_conv_bytes = ch * hist_len * sizeof(float);
		const size_t total_ple = ns * st.ple_conv_bytes;
		st.ple_conv_state = alloc_dev(total_ple);
		st.snap_ple_conv_state = alloc_dev(st.ple_conv_bytes);
		if (!st.ple_conv_state || !st.snap_ple_conv_state)
			return -ENOMEM;
		if (memset_async(st.ple_conv_state, 0, total_ple) != 0 ||
		    memset_async(st.snap_ple_conv_state, 0, st.ple_conv_bytes) != 0)
			return -EIO;
	}
	return 0;
}
void HipBackend::reset_layer_state_range(HipLayerState &st, uint32_t slot_start,
                                         uint32_t slot_count)
{
	const size_t ns = std::max<size_t>(1u, slot_count);
	auto zero_buf = [&](void *base, size_t per_slot_bytes) {
		if (base && per_slot_bytes > 0u)
			(void)memset_async(slot_ptr(base, slot_start, per_slot_bytes), 0,
			                   ns * per_slot_bytes);
	};
	zero_buf(st.k_cache, st.kv_bytes);
	zero_buf(st.v_cache, st.kv_bytes);
	if (st.ring_blocks > 0u) { /* a SWA ring is a per-slot slice of the layer's pool */
		zero_buf(st.k_pool, st.ring_k_slot_bytes);
		zero_buf(st.v_pool, st.ring_v_slot_bytes);
	}
	zero_buf(st.idx_k_raw, st.idx_k_raw_bytes);
	zero_buf(st.idx_k_pool, st.idx_k_pool_bytes);
	zero_buf(st.conv_state, st.conv_bytes);
	zero_buf(st.delta_s, st.s_bytes);
	zero_buf(st.ple_conv_state, st.ple_conv_bytes);
	for (size_t s = slot_start;
	     s < static_cast<size_t>(slot_start) + ns && s < st.dsa_pooled.size(); s++)
		st.dsa_pooled[s] =
			0u; /* the pooled keys are rebuilt from rows written after the reset */
	if (slot_start == 0u) {
		if (st.snap_conv_state && st.conv_bytes > 0u)
			(void)memset_async(st.snap_conv_state, 0, st.conv_bytes);
		if (st.snap_delta_s && st.s_bytes > 0u)
			(void)memset_async(st.snap_delta_s, 0, st.s_bytes);
		if (st.snap_ple_conv_state && st.ple_conv_bytes > 0u)
			(void)memset_async(st.snap_ple_conv_state, 0, st.ple_conv_bytes);
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
	}
}
void HipBackend::reset_layer_state(HipLayerState &st, uint32_t n_slots)
{
	reset_layer_state_range(st, 0u, n_slots);
}
void HipBackend::reset_layer_state_slot(HipLayerState &st, uint32_t slot_id)
{
	reset_layer_state_range(st, slot_id, 1u);
}
int HipBackend::copy_recurrent_states(bool to_snapshot)
{
	if (experts_only_)
		return 0;
	if (states_.size() != layers_.size())
		return -EINVAL;
	if (!has_any_linear_ && !has_any_mamba2_ && !has_any_shortconv_ && !has_any_kda_ &&
	    !has_any_ple_)
		return 0;

	for (size_t idx = 0; idx < layers_.size(); idx++) {
		auto &st = states_[idx];
		if (st.conv_bytes > 0u && st.conv_state && st.snap_conv_state) {
			void *src = to_snapshot ? st.conv_state : st.snap_conv_state;
			void *dst = to_snapshot ? st.snap_conv_state : st.conv_state;
			int rc = memcpy_async(dst, src, st.conv_bytes, kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
		}
		if (st.s_bytes > 0u && st.delta_s && st.snap_delta_s) {
			void *src = to_snapshot ? st.delta_s : st.snap_delta_s;
			void *dst = to_snapshot ? st.snap_delta_s : st.delta_s;
			int rc = memcpy_async(dst, src, st.s_bytes, kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
		}
		if (st.ple_conv_bytes > 0u && st.ple_conv_state && st.snap_ple_conv_state) {
			void *src = to_snapshot ? st.ple_conv_state : st.snap_ple_conv_state;
			void *dst = to_snapshot ? st.snap_ple_conv_state : st.ple_conv_state;
			int rc =
				memcpy_async(dst, src, st.ple_conv_bytes, kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
		}
		if (!to_snapshot) {
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
		}
	}
	return 0;
}
void HipBackend::reset_slot_non_kv(uint32_t slot_id, bool do_sync)
{
	(void)bind_thread();
	if (slot_id < slot_mrope_delta_.size())
		slot_mrope_delta_[slot_id] = 0;
	for (auto &st : states_)
		reset_layer_state_slot(st, slot_id);
	if (slot_id == 0u && mtp_.loaded)
		reset_layer_state(mtp_state_, 1u);
	if (slot_id < ple_token_history_slots_.size()) {
		const int32_t fill = (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
		std::fill(ple_token_history_slots_[slot_id].begin(),
		          ple_token_history_slots_[slot_id].end(), fill);
	}
	if (slot_id == 0u) {
		h_nextn_tokens_ = 0u;
		mtp_h_tokens_ = 0u;
	}
	if (do_sync)
		(void)sync();
}
void HipBackend::reset_all_non_kv()
{
	(void)bind_thread();
	for (auto &st : states_)
		reset_layer_state(st, max_slots_);
	if (mtp_.loaded)
		reset_layer_state(mtp_state_, 1u);
	if (!ple_token_history_slots_.empty()) {
		const int32_t fill = (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
		for (auto &hist : ple_token_history_slots_)
			std::fill(hist.begin(), hist.end(), fill);
	}
	h_nextn_tokens_ = 0u;
	last_hidden_tokens_ = 0u;
	mtp_h_tokens_ = 0u;
	(void)sync();
}

} /* namespace cinder::hip_internal */
