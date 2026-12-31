/*
 * Cinder: backend/cpu/state.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/kv_block_pool.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "core/kv_types.h"
#include "core/model_config.h"
#include "core/rope_math.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::alloc_state_paged(const KvPoolConfig &cfg)
{
	std::vector<float> new_inv_freq;
	float new_mscale = rope_mscale_;
	bool refresh_longrope = false;
	if (cfg.max_seq_len > 0u && cfg_.rope_scaling.type == RopeScalingType::LongRope &&
	    !cfg_.uses_mla() && !cfg_.is_inkling2() &&
	    (!cfg_.is_bidirectional() || cfg_.encoder.use_rope)) {
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
		if (rdim >= 2u) {
			int rrc = compute_rope_inv_freq(rdim, cfg_.rope_theta, cfg_.rope_scaling,
			                                new_inv_freq, new_mscale, cfg.max_seq_len);
			if (rrc != 0)
				return rrc;
			refresh_longrope = true;
		}
	}
	const int rc = state_coord_.alloc_state_paged(cfg, *this);
	if (rc == 0 && refresh_longrope) {
		rope_inv_freq_ = std::move(new_inv_freq);
		rope_mscale_ = new_mscale;
	}
	return rc;
}

bool CpuRefBackend::can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const
{
	return state_coord_.can_reserve_batch_kv_blocks(items, n_items);
}

int CpuRefBackend::reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items)
{
	return state_coord_.reserve_batch_kv_blocks(items, n_items);
}

uint32_t CpuRefBackend::count_matching_prefix_blocks(const int32_t *token_ids,
                                                     uint32_t n_tokens) const
{
	return state_coord_.count_matching_prefix_blocks(token_ids, n_tokens);
}

int CpuRefBackend::match_and_pin_prefix_blocks(uint32_t slot_id, const int32_t *token_ids,
                                               uint32_t n_tokens, uint32_t &matched_tokens_out)
{
	return state_coord_.match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens,
	                                                matched_tokens_out);
}

int CpuRefBackend::commit_full_kv_blocks(uint32_t slot_id, const int32_t *all_token_ids,
                                         uint32_t pos_start, uint32_t n_tokens)
{
	return state_coord_.commit_full_kv_blocks(slot_id, all_token_ids, pos_start, n_tokens);
}

void CpuRefBackend::truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks)
{
	state_coord_.truncate_slot_kv_blocks(slot_id, keep_blocks);
}

int CpuRefBackend::grow_kv_pool(uint32_t new_num_blocks)
{
	return state_coord_.grow_kv_pool(new_num_blocks, *this);
}

KvPoolStats CpuRefBackend::kv_pool_stats() const
{
	return state_coord_.kv_pool_stats();
}

bool CpuRefBackend::is_portable_pure_kv() const
{
	return state_coord_.is_portable_pure_kv();
}

uint32_t CpuRefBackend::max_slots() const
{
	return state_coord_.max_slots();
}

void CpuRefBackend::reset_slot(uint32_t slot_id)
{
	state_coord_.reset_slot(slot_id, *this);
}

void CpuRefBackend::reset_state()
{
	state_coord_.reset_state(*this);
}

int CpuRefBackend::snapshot_recurrent_state()
{
	if (slot_states_.empty() || slot_states_[0].size() != layers_.size())
		return -EINVAL;
	auto &st0 = slot_states_[0];
	for (size_t idx = 0; idx < layers_.size(); idx++) {
		if (layer_kind_is_recurrent(layers_[idx].kind)) {
			st0[idx].snap_conv_state = st0[idx].conv_state;
			st0[idx].snap_delta_s = st0[idx].delta_s;
		}
		if (layers_[idx].has_ple)
			st0[idx].snap_ple_conv_state = st0[idx].ple_conv_state;
	}
	return 0;
}

int CpuRefBackend::rollback_recurrent_state()
{
	if (slot_states_.empty() || slot_states_[0].size() != layers_.size())
		return -EINVAL;
	auto &st0 = slot_states_[0];
	for (size_t idx = 0; idx < layers_.size(); idx++) {
		if (layer_kind_is_recurrent(layers_[idx].kind)) {
			st0[idx].conv_state = st0[idx].snap_conv_state;
			st0[idx].delta_s = st0[idx].snap_delta_s;
		}
		if (layers_[idx].has_ple)
			st0[idx].ple_conv_state = st0[idx].snap_ple_conv_state;
		st0[idx].hist_ssm_cursor = 0u;
		st0[idx].hist_ple_cursor = 0u;
	}
	return 0;
}

int CpuRefBackend::set_recurrent_history_mode(bool enabled, uint32_t max_slots)
{
	if (enabled && max_slots == 0u)
		return -EINVAL;
	recurrent_history_enabled_ = enabled;
	recurrent_history_slots_ = enabled ? max_slots : 0u;
	if (slot_states_.empty() || slot_states_[0].size() != layers_.size())
		return 0;

	auto &st0 = slot_states_[0];
	for (size_t idx = 0; idx < layers_.size(); idx++) {
		auto &st = st0[idx];
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
		if (!enabled) {
			st.hist_conv_state.clear();
			st.hist_delta_s.clear();
			st.hist_ple_conv.clear();
			continue;
		}
		if (layer_kind_is_recurrent(layers_[idx].kind)) {
			st.hist_conv_state.assign(max_slots,
			                          std::vector<float>(st.conv_state.size(), 0.0f));
			st.hist_delta_s.assign(max_slots,
			                       std::vector<uint8_t>(st.delta_s.size(), 0u));
		}
		if (layers_[idx].has_ple) {
			st.hist_ple_conv.assign(max_slots,
			                        std::vector<float>(st.ple_conv_state.size(), 0.0f));
		}
	}
	return 0;
}

int CpuRefBackend::commit_recurrent_slot(uint32_t slot_idx)
{
	if (!recurrent_history_enabled_ || slot_idx >= recurrent_history_slots_ ||
	    slot_states_.empty() || slot_states_[0].size() != layers_.size())
		return -EINVAL;

	auto &st0 = slot_states_[0];
	for (size_t idx = 0; idx < layers_.size(); idx++) {
		auto &st = st0[idx];
		if (layer_kind_is_recurrent(layers_[idx].kind)) {
			if (slot_idx < st.hist_conv_state.size() && slot_idx < st.hist_ssm_cursor) {
				st.conv_state = st.hist_conv_state[slot_idx];
				st.delta_s = st.hist_delta_s[slot_idx];
			}
			st.hist_ssm_cursor = 0u;
		}
		if (layers_[idx].has_ple) {
			if (slot_idx < st.hist_ple_conv.size() && slot_idx < st.hist_ple_cursor)
				st.ple_conv_state = st.hist_ple_conv[slot_idx];
			st.hist_ple_cursor = 0u;
		}
	}
	return 0;
}

size_t CpuRefBackend::layer_state_bytes(uint32_t layer, uint32_t n_tokens) const
{
	return state_coord_.layer_state_bytes(cfg_, layer, n_tokens);
}

int CpuRefBackend::export_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
                                           uint32_t n_tokens, macrdna_metal_buf_t *shared,
                                           size_t byte_offset)
{
	return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens, shared,
	                                         byte_offset, true, *this);
}

int CpuRefBackend::import_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
                                           uint32_t n_tokens, macrdna_metal_buf_t *shared,
                                           size_t byte_offset)
{
	return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens, shared,
	                                         byte_offset, false, *this);
}

int CpuRefBackend::capture_state_snapshot_slot(uint32_t slot_id, uint32_t seq_len,
                                               uint32_t mtp_seq_len, StateSnapshot &out)
{
	const int rc =
		state_coord_.capture_state_snapshot_slot(slot_id, seq_len, mtp_seq_len, out, *this);
	if (rc == 0)
		out.mrope_delta = slot_mrope_delta(slot_id);
	return rc;
}

int CpuRefBackend::restore_state_snapshot_slot(uint32_t slot_id, const StateSnapshot &snap,
                                               uint32_t restore_seq_len, uint32_t skip_kv_blocks)
{
	const int rc = state_coord_.restore_state_snapshot_slot(slot_id, snap, restore_seq_len,
	                                                        skip_kv_blocks, *this);
	if (rc == 0)
		set_slot_mrope_delta(slot_id, snap.mrope_delta);
	return rc;
}

int CpuRefBackend::restore_state_snapshot_prefix_slot(uint32_t slot_id, const StateSnapshot &snap,
                                                      uint32_t restore_seq_len,
                                                      uint32_t skip_kv_blocks)
{
	const int rc = state_coord_.restore_state_snapshot_prefix_slot(
		slot_id, snap, restore_seq_len, skip_kv_blocks, *this);
	if (rc == 0)
		set_slot_mrope_delta(slot_id, snap.mrope_delta);
	return rc;
}

int32_t CpuRefBackend::ple_fill_token() const
{
	return (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
}

int CpuRefBackend::alloc_device_state(const DeviceStateAllocPlan &plan,
                                      const KvBlockPool & /*initial_pool*/)
{
	max_seq_len_ = plan.max_seq_len;
	paged_kv_layers_.clear();
	if (plan.has_paged_kv || plan.has_swa_ring) {
		paged_kv_layers_.resize(layers_.size());
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			if (!layer_kind_has_kv(layers_[idx].kind))
				continue;
			const uint32_t gl = layer_start_ + static_cast<uint32_t>(idx);
			if (!cfg_.layer_owns_kv(gl)) {
				paged_kv_layers_[idx].ring_blocks = 0u;
				paged_kv_layers_[idx].sliding_window =
					cfg_.layer_sliding_window(gl);
				continue;
			}
			const uint32_t rblks = (idx < plan.layer_swa_ring_blocks.size())
			                               ? plan.layer_swa_ring_blocks[idx]
			                               : 0u;
			if (rblks > 0u) {
				paged_kv_layers_[idx].k_pool.assign(plan.layer_swa_k_bytes[idx],
				                                    0u);
				paged_kv_layers_[idx].v_pool.assign(plan.layer_swa_v_bytes[idx],
				                                    0u);
				paged_kv_layers_[idx].ring_blocks = rblks;
				paged_kv_layers_[idx].sliding_window =
					cfg_.layer_sliding_window(gl);
			} else if (plan.has_paged_kv) {
				paged_kv_layers_[idx].k_pool.assign(plan.k_pool_bytes, 0u);
				paged_kv_layers_[idx].v_pool.assign(plan.v_pool_bytes, 0u);
				paged_kv_layers_[idx].ring_blocks = 0u;
				paged_kv_layers_[idx].sliding_window = 0u;
				paged_kv_layers_[idx].kv_cap_blocks = plan.num_blocks;
			}
		}
	}

	slot_states_.clear();
	slot_states_.resize(plan.max_slots);
	slot_ple_tok_hist_.clear();
	slot_ple_tok_hist_.resize(plan.max_slots);
	slot_mrope_delta_.assign(plan.max_slots, 0);

	const int32_t fill_tok = ple_fill_token();
	for (uint32_t s = 0u; s < plan.max_slots; s++) {
		slot_states_[s].resize(layers_.size());
		if (!experts_only_ && cfg_.has_ple())
			slot_ple_tok_hist_[s].assign(max_seq_len_, fill_tok);
		if (!experts_only_) {
			for (size_t idx = 0; idx < layers_.size(); idx++)
				alloc_layer_state(layers_[idx], slot_states_[s][idx], max_seq_len_,
				                  s == 0u, false, plan.live_state_format);
		}
	}

	if (has_mtp_)
		alloc_layer_state(mtp_layer_, mtp_state_, max_seq_len_, false, true,
		                  plan.live_state_format);
	if (recurrent_history_enabled_ && recurrent_history_slots_ > 0u)
		(void)set_recurrent_history_mode(true, recurrent_history_slots_);

	return 0;
}

int CpuRefBackend::grow_kv_pool(uint32_t new_num_blocks, size_t new_k_pool_bytes,
                                size_t new_v_pool_bytes)
{
	if (experts_only_)
		return 0;
	struct PriorLayer {
		size_t idx;
		size_t old_k;
		size_t old_v;
		uint32_t old_cap;
	};
	std::vector<PriorLayer> modified;
	modified.reserve(paged_kv_layers_.size());
	for (size_t idx = 0u; idx < paged_kv_layers_.size(); idx++) {
		auto &pl = paged_kv_layers_[idx];
		if (pl.ring_blocks > 0u || pl.k_pool.empty())
			continue;
		if (pl.kv_cap_blocks >= new_num_blocks)
			continue;
		if (new_k_pool_bytes < pl.k_pool.size() || new_v_pool_bytes < pl.v_pool.size())
			return -EINVAL;
		modified.push_back(
			PriorLayer{idx, pl.k_pool.size(), pl.v_pool.size(), pl.kv_cap_blocks});
		try {
			pl.k_pool.resize(new_k_pool_bytes, 0u);
			if (new_v_pool_bytes > 0u)
				pl.v_pool.resize(new_v_pool_bytes, 0u);
		} catch (const std::bad_alloc &) {
			for (const auto &pr : modified) {
				auto &rb = paged_kv_layers_[pr.idx];
				rb.k_pool.resize(pr.old_k);
				rb.v_pool.resize(pr.old_v);
				rb.kv_cap_blocks = pr.old_cap;
				try {
					rb.k_pool.shrink_to_fit();
					rb.v_pool.shrink_to_fit();
				} catch (...) {
				}
			}
			return -ENOMEM;
		}
		pl.kv_cap_blocks = new_num_blocks;
	}
	return 0;
}

void CpuRefBackend::reset_slot_non_kv(uint32_t slot_id, bool /*do_sync*/)
{
	if (slot_id >= slot_states_.size())
		return;
	slot_mrope_delta_[slot_id] = 0;
	if (!slot_ple_tok_hist_[slot_id].empty()) {
		std::fill(slot_ple_tok_hist_[slot_id].begin(), slot_ple_tok_hist_[slot_id].end(),
		          ple_fill_token());
	}
	for (auto &st : slot_states_[slot_id])
		reset_layer_state(st);
	if (slot_id == 0u)
		reset_mtp_state();
}

void CpuRefBackend::reset_all_non_kv()
{
	for (uint32_t s = 0u; s < slot_states_.size(); s++)
		reset_slot_non_kv(s, false);
	if (slot_states_.empty())
		reset_mtp_state();
}

int CpuRefBackend::transfer_batch(const StateTransferBatch &batch)
{
	for (const auto &op : batch.ops) {
		if (op.kind == StateTransferKind::KvRange) {
			if (op.layer_idx >= paged_kv_layers_.size())
				return -EINVAL;
			auto &pk = paged_kv_layers_[op.layer_idx];
			transfer_kv_range_direct(batch, op, pk.k_pool.data(), pk.v_pool.data());
		} else if (op.kind == StateTransferKind::AuxSlice) {
			if (op.bytes == 0u)
				continue;
			if (!op.host_ptr)
				return -EIO;
			uint8_t *dev_ptr = nullptr;
			size_t dev_cap = 0u;
			CpuLayerState *pool_owner =
				nullptr; /* a DSA indexer-row write invalidates its pooled keys */
			if (op.aux_kind == StateAuxKind::MtpK) {
				dev_ptr = reinterpret_cast<uint8_t *>(mtp_state_.k_cache.data());
				dev_cap = mtp_state_.k_cache.size() * sizeof(uint16_t);
			} else if (op.aux_kind == StateAuxKind::MtpV) {
				dev_ptr = reinterpret_cast<uint8_t *>(mtp_state_.v_cache.data());
				dev_cap = mtp_state_.v_cache.size() * sizeof(uint16_t);
			} else if (op.aux_kind == StateAuxKind::MtpDsaIdx) {
				dev_ptr = reinterpret_cast<uint8_t *>(mtp_state_.dsa_idx.data());
				dev_cap = mtp_state_.dsa_idx.size() * sizeof(float);
				pool_owner = &mtp_state_;
			} else {
				if (op.slot_id >= slot_states_.size() ||
				    op.layer_idx >= slot_states_[op.slot_id].size())
					return -EINVAL;
				auto &st = slot_states_[op.slot_id][op.layer_idx];
				switch (op.aux_kind) {
				case StateAuxKind::QsaIdxK:
					dev_ptr = reinterpret_cast<uint8_t *>(st.idx_k_raw.data());
					dev_cap = st.idx_k_raw.size() * sizeof(float);
					break;
				case StateAuxKind::ConvState:
					dev_ptr = reinterpret_cast<uint8_t *>(st.conv_state.data());
					dev_cap = st.conv_state.size() * sizeof(float);
					break;
				case StateAuxKind::DeltaS:
					dev_ptr = st.delta_s.data();
					dev_cap = st.delta_s.size();
					break;
				case StateAuxKind::PleConv:
					dev_ptr = reinterpret_cast<uint8_t *>(
						st.ple_conv_state.data());
					dev_cap = st.ple_conv_state.size() * sizeof(float);
					break;
				case StateAuxKind::DsaIdx:
					dev_ptr = reinterpret_cast<uint8_t *>(st.dsa_idx.data());
					dev_cap = st.dsa_idx.size() * sizeof(float);
					pool_owner = &st;
					break;
				default:
					return -EINVAL;
				}
			}
			if (op.bytes == 0u)
				continue;
			if (!dev_ptr || op.dev_byte_offset > dev_cap ||
			    op.bytes > dev_cap - op.dev_byte_offset)
				return -EINVAL;
			if (batch.is_read) {
				std::memcpy(op.host_ptr, dev_ptr + op.dev_byte_offset, op.bytes);
			} else {
				std::memcpy(dev_ptr + op.dev_byte_offset, op.host_ptr, op.bytes);
				if (pool_owner)
					pool_owner->dsa_pooled = 0u;
			}
		} else if (op.kind == StateTransferKind::QsaRepool) {
			if (op.slot_id >= slot_states_.size() || op.layer_idx >= layers_.size() ||
			    op.layer_idx >= slot_states_[op.slot_id].size())
				return -EINVAL;
			const auto &lw = layers_[op.layer_idx];
			auto &st = slot_states_[op.slot_id][op.layer_idx];
			if (lw.qsa_kpool > 0u && op.pool_end > op.pool_start) {
				update_qsa_kpool(lw, st, op.pool_start * lw.qsa_kpool,
				                 (op.pool_end - op.pool_start) * lw.qsa_kpool);
			}
		}
	}
	return 0;
}

void CpuRefBackend::capture_ple_history(uint32_t slot_id, uint32_t seq_len,
                                        std::vector<int32_t> &out) const
{
	if (slot_id < slot_ple_tok_hist_.size() && seq_len <= slot_ple_tok_hist_[slot_id].size()) {
		const auto &hist = slot_ple_tok_hist_[slot_id];
		out.assign(hist.begin(), hist.begin() + seq_len);
	}
}

void CpuRefBackend::restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
                                        const std::vector<int32_t> &tokens)
{
	if (slot_id >= slot_ple_tok_hist_.size())
		return;
	auto &hist = slot_ple_tok_hist_[slot_id];
	size_t n = std::min<size_t>(copy_seq, tokens.size());
	if (n <= hist.size())
		std::memcpy(hist.data(), tokens.data(), n * sizeof(int32_t));
}

bool CpuRefBackend::range_has_full_attn(uint32_t layer_start, uint32_t layer_end) const
{
	if (!state_coord_.has_paged_kv())
		return false;
	for (uint32_t l = layer_start; l < layer_end; l++) {
		const size_t idx = l - layer_start_;
		if (layer_kind_has_kv(layers_[idx].kind) && cfg_.layer_owns_kv(l) &&
		    state_coord_.layer_swa_ring_blocks(idx) == 0u)
			return true;
	}
	return false;
}

int CpuRefBackend::validate_swa_ring_chunk(uint32_t layer_start, uint32_t layer_end,
                                           uint32_t n_tokens) const
{
	if (!state_coord_.has_swa_ring() || n_tokens == 0u || max_seq_len_ == 0u)
		return 0;
	const uint32_t max_blocks = KvBlockPool::blocks_for_tokens(max_seq_len_);
	for (uint32_t l = layer_start; l < layer_end; l++) {
		const size_t idx = l - layer_start_;
		if (idx >= paged_kv_layers_.size())
			continue;
		const auto &pk = paged_kv_layers_[idx];
		if (pk.ring_blocks == 0u || pk.sliding_window == 0u || pk.ring_blocks >= max_blocks)
			continue;
		if (KvBlockPool::swa_ring_blocks_for(pk.sliding_window, max_seq_len_, n_tokens) >
		    pk.ring_blocks)
			return -EINVAL;
	}
	return 0;
}

void CpuRefBackend::reset_mtp_state()
{
	if (has_mtp_)
		reset_layer_state(mtp_state_);
	h_nextn_.clear();
	h_nextn_tokens_ = 0u;
	mtp_h_nextn_.clear();
}

} /* namespace cinder::cpu_internal */
