/*
 * Cinder: backend/hip/hip_kv_pool.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/common/backend.h"
#include "base/log.h"
#include "core/kv_types.h"
#include "core/model_config.h"
#include "core/rope_math.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/kv_block_pool.h"
#include "backend/common/moe_expert_cache.h"

namespace cinder::hip_internal
{

int HipBackend::alloc_state_paged(const KvPoolConfig &cfg)
{
	const int rc = state_coord_.alloc_state_paged(cfg, *this);
	if (rc == 0)
		slot_mrope_delta_.assign(max_slots(), 0);
	return rc;
}
int HipBackend::grow_kv_pool(uint32_t new_num_blocks)
{
	return state_coord_.grow_kv_pool(new_num_blocks, *this);
}
bool HipBackend::can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const
{
	return state_coord_.can_reserve_batch_kv_blocks(items, n_items);
}
int HipBackend::reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items)
{
	return state_coord_.reserve_batch_kv_blocks(items, n_items);
}
uint32_t HipBackend::count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const
{
	return state_coord_.count_matching_prefix_blocks(token_ids, n_tokens);
}
int HipBackend::match_and_pin_prefix_blocks(uint32_t slot_id, const int32_t *token_ids,
                                            uint32_t n_tokens, uint32_t &matched_tokens_out)
{
	return state_coord_.match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens,
	                                                matched_tokens_out);
}
int HipBackend::commit_full_kv_blocks(uint32_t slot_id, const int32_t *all_token_ids,
                                      uint32_t pos_start, uint32_t n_tokens)
{
	return state_coord_.commit_full_kv_blocks(slot_id, all_token_ids, pos_start, n_tokens);
}
void HipBackend::truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks)
{
	state_coord_.truncate_slot_kv_blocks(slot_id, keep_blocks);
}
KvPoolStats HipBackend::kv_pool_stats() const
{
	return state_coord_.kv_pool_stats();
}
MoeCacheStats HipBackend::moe_cache_stats() const
{
	return moe_cache_.stats();
}
bool HipBackend::is_portable_pure_kv() const
{
	return state_coord_.is_portable_pure_kv();
}
uint32_t HipBackend::max_slots() const
{
	return state_coord_.max_slots();
}
bool HipBackend::range_has_full_attn(uint32_t layer_start, uint32_t layer_end) const
{
	for (uint32_t l = layer_start; l < layer_end; l++) {
		const size_t idx = l - layer_start_;
		if (layer_kind_has_kv(layers_[idx].kind) && cfg_.layer_owns_kv(l) &&
		    state_coord_.layer_swa_ring_blocks(idx) == 0u)
			return true;
	}
	return false;
}
/* A multi-token chunk must fit every owned SWA ring that is smaller than the full context. */
int HipBackend::validate_swa_ring_chunk(uint32_t layer_start, uint32_t layer_end,
                                        uint32_t n_tokens) const
{
	if (!state_coord_.has_swa_ring() || n_tokens == 0u || max_seq_len_ == 0u)
		return 0;
	const uint32_t max_blocks = KvBlockPool::blocks_for_tokens(max_seq_len_);
	for (uint32_t l = layer_start; l < layer_end; l++) {
		const size_t idx = l - layer_start_;
		if (idx >= states_.size())
			continue;
		const HipLayerState &st = states_[idx];
		if (st.ring_blocks == 0u || st.sliding_window == 0u || st.ring_blocks >= max_blocks)
			continue;
		if (KvBlockPool::swa_ring_blocks_for(st.sliding_window, max_seq_len_, n_tokens) >
		    st.ring_blocks)
			return -EINVAL;
	}
	return 0;
}
int HipBackend::sync_block_tables()
{
	auto &pool = state_coord_.kv_pool();
	if (!state_coord_.has_paged_kv() || !pool.any_dirty())
		return 0;
	if (!block_table_buf_)
		return -EINVAL;
	if (block_table_pending_) {
		int rc = sync();
		if (rc != 0)
			return rc;
	}
	const uint32_t *src = pool.block_table_data();
	const size_t total_entries = pool.block_table_count();
	if (host_block_table_.size() != total_entries)
		host_block_table_.resize(total_entries, kInvalidKvBlock);
	const uint32_t stride = pool.max_blocks_per_slot();
	for (uint32_t s = 0u; s < pool.max_slots(); s++) {
		uint32_t lo = 0u, hi = 0u;
		if (!pool.slot_dirty_range(s, lo, hi))
			continue;
		const size_t off = static_cast<size_t>(s) * stride + lo;
		const size_t bytes = static_cast<size_t>(hi - lo) * sizeof(uint32_t);
		std::memcpy(host_block_table_.data() + off, src + off, bytes);
		int rc =
			memcpy_async(ptr_add_bytes(block_table_buf_, off * sizeof(uint32_t)),
		                     host_block_table_.data() + off, bytes, kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		block_table_pending_ = true;
	}
	pool.clear_dirty();
	return 0;
}
/* RoPE position of the token at KV row kv_pos of a slot; KV storage stays linear. */
uint32_t HipBackend::rope_position(uint32_t slot_id, uint32_t kv_pos) const
{
	const int64_t delta = slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
	return static_cast<uint32_t>(std::max<int64_t>(0, static_cast<int64_t>(kv_pos) + delta));
}
/* ------------------------------------------------------------------ */
/* DeviceStateAdapter overrides                                       */
/* ------------------------------------------------------------------ */

int HipBackend::alloc_device_state(const DeviceStateAllocPlan &plan,
                                   const KvBlockPool &initial_pool)
{
	if (!kv_type_is_valid(plan.kv_type_k) || !kv_type_is_valid(plan.kv_type_v))
		return -EINVAL;
	if (cfg_.uses_mla() && !experts_only_ && kv_type_is_rotated(plan.kv_type_k) &&
	    ((cfg_.mla.kv_lora_rank % 32u) != 0u || (cfg_.mla.rope_dim() % 32u) != 0u))
		return -ENOTSUP;
	if (!recurrent_state_format_is_valid_live(plan.live_state_format))
		return -EINVAL;
	/* A standalone MLA MTP block has no trunk layers, hence no paged KV, yet still decodes through the Split-K scratch. */
	const bool want_splitk =
		plan.has_paged_kv || plan.has_swa_ring || (cfg_.uses_mla() && mtp_.loaded);
	size_t bt_bytes = 0u;
	size_t splitk_o_bytes = 0u;
	size_t splitk_ml_bytes = 0u;
	if (plan.has_paged_kv)
		bt_bytes = initial_pool.block_table_count() * sizeof(uint32_t);
	if (want_splitk) {
		/*
		 * Split-K decode scratch: one normalized partial per (item, head, split). GQA partials are
		 * head_dim wide for plan.max_slots items and kMaxGqaSplitK splits; MLA partials are kv_lora_rank
		 * wide (the latent output) for up to mla_abs_items() items and the largest split count
		 * choose_split_k() can pick for n_heads.
		 */
		const bool mla = cfg_.uses_mla();
		const uint64_t n_items = mla ? mla_abs_items() : plan.max_slots;
		const uint64_t n_splits = mla ? mla_split_capacity() : kMaxGqaSplitK;
		const uint64_t o_dim = mla ? cfg_.mla.kv_lora_rank : cfg_.max_head_dim();
		uint64_t sh = 0u, shs = 0u, shsd = 0u, ob = 0u, mlb = 0u;
		if (__builtin_mul_overflow(n_items, static_cast<uint64_t>(cfg_.n_heads), &sh) ||
		    __builtin_mul_overflow(sh, n_splits, &shs) ||
		    __builtin_mul_overflow(shs, o_dim, &shsd) ||
		    __builtin_mul_overflow(shsd, static_cast<uint64_t>(sizeof(float)), &ob) ||
		    __builtin_mul_overflow(shs, static_cast<uint64_t>(2u * sizeof(float)), &mlb) ||
		    ob > std::numeric_limits<size_t>::max() ||
		    mlb > std::numeric_limits<size_t>::max())
			return -EINVAL;
		splitk_o_bytes = static_cast<size_t>(ob);
		splitk_ml_bytes = static_cast<size_t>(mlb);
	}

	/* The DSA top-k select keeps one bit per pooled block of a sequence in LDS. */
	if ((has_any_dsa_ || (mtp_.loaded && mtp_.layer.has_dsa)) && cfg_.glm5.dsa.kpool > 0u &&
	    static_cast<uint64_t>(plan.max_seq_len / cfg_.glm5.dsa.kpool) + 2u > kDsaMaxBlocks) {
		CINDER_LOG_ERROR(log_component(),
		                 "DSA context %u tokens exceeds the %u pooled blocks the "
		                 "top-k select holds",
		                 plan.max_seq_len, kDsaMaxBlocks);
		return -EINVAL;
	}

	int rc = bind_thread();
	if (rc != 0)
		return rc;
	(void)sync();

	clear_state();
	max_seq_len_ = plan.max_seq_len;
	max_slots_ = plan.max_slots;
	if (experts_only_)
		return 0;

	std::vector<float> longrope_inv_freq;
	float new_mscale = rope_mscale_;

	if (plan.has_paged_kv) {
		block_table_buf_ = alloc_dev(bt_bytes);
		if (!block_table_buf_) {
			rc = -ENOMEM;
			goto fail;
		}
		host_block_table_.assign(initial_pool.block_table_count(), kInvalidKvBlock);
		rc = memcpy_async(block_table_buf_, host_block_table_.data(), bt_bytes,
		                  kHipMemcpyHostToDevice);
		if (rc != 0)
			goto fail;
		block_table_pending_ = true;
	}
	if (want_splitk) {
		splitk_o_buf_ = alloc_dev(splitk_o_bytes);
		if (!splitk_o_buf_) {
			rc = -ENOMEM;
			goto fail;
		}
		splitk_ml_buf_ = alloc_dev(splitk_ml_bytes);
		if (!splitk_ml_buf_) {
			rc = -ENOMEM;
			goto fail;
		}
		splitk_max_items_ = cfg_.uses_mla() ? mla_abs_items() : max_slots_;
		mla_splitk_cap_ = cfg_.uses_mla() ? mla_split_capacity() : 1u;
	}

	states_.resize(layers_.size());
	for (size_t idx = 0; idx < layers_.size(); idx++) {
		const uint32_t gl = layer_start_ + static_cast<uint32_t>(idx);
		const bool is_kv = layer_kind_has_kv(layers_[idx].kind) && !cfg_.uses_mla();
		const bool owns_kv = !is_kv || cfg_.layer_owns_kv(gl);
		const uint32_t ring_blks = (idx < plan.layer_swa_ring_blocks.size())
		                                   ? plan.layer_swa_ring_blocks[idx]
		                                   : 0u;
		const size_t k_bytes = !owns_kv ? 0u
		                                : ((ring_blks > 0u) ? plan.layer_swa_k_bytes[idx]
		                                                    : plan.k_pool_bytes);
		const size_t v_bytes = !owns_kv ? 0u
		                                : ((ring_blks > 0u) ? plan.layer_swa_v_bytes[idx]
		                                                    : plan.v_pool_bytes);
		rc = alloc_layer_state(layers_[idx], states_[idx], max_seq_len_, max_slots_,
		                       /*is_mtp=*/false, k_bytes, v_bytes, plan.live_state_format);
		if (rc != 0)
			goto fail;
		states_[idx].kv_cap_blocks = (owns_kv && ring_blks == 0u && plan.has_paged_kv &&
		                              states_[idx].k_pool != nullptr)
		                                     ? plan.num_blocks
		                                     : 0u;
		if (is_kv) {
			const uint32_t global_rdim =
				(cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
			states_[idx].sliding_window = cfg_.layer_sliding_window(gl);
			states_[idx].rope_local = (d_rope_inv_freq_local_ != nullptr) &&
			                          (rope_uses_local_table(cfg_, gl) ||
			                           (cfg_.is_swa_layer(gl) &&
			                            cfg_.head_dim_for_layer(gl) != global_rdim));
			if (owns_kv && ring_blks > 0u) {
				states_[idx].ring_blocks = ring_blks;
				states_[idx].ring_k_slot_bytes =
					k_bytes / std::max<size_t>(1u, plan.max_slots);
				states_[idx].ring_v_slot_bytes =
					v_bytes / std::max<size_t>(1u, plan.max_slots);
			}
		}
	}

	if (mtp_.loaded) {
		rc = alloc_layer_state(mtp_.layer, mtp_state_, max_seq_len_, 1u,
		                       /*is_mtp=*/true, 0u, 0u, plan.live_state_format);
		if (rc != 0)
			goto fail;
	}

	if (cfg_.has_ple() && has_any_ple_) {
		const int32_t fill = (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
		ple_token_history_slots_.assign(max_slots_,
		                                std::vector<int32_t>(max_seq_len_, fill));
	}

	if (rec_history_enabled_ && rec_history_max_slots_ > 0u) {
		rc = alloc_history_buffers(rec_history_max_slots_);
		if (rc != 0)
			goto fail;
	}

	if (cfg_.rope_scaling.type == RopeScalingType::LongRope && !cfg_.uses_mla() &&
	    !cfg_.is_inkling2() && (!cfg_.is_bidirectional() || cfg_.encoder.use_rope) &&
	    d_rope_inv_freq_ != nullptr && plan.max_seq_len > 0u) {
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
		if (rdim >= 2u) {
			rc = compute_rope_inv_freq(rdim, cfg_.rope_theta, cfg_.rope_scaling,
			                           longrope_inv_freq, new_mscale, plan.max_seq_len);
			if (rc != 0)
				goto fail;
			rc = memcpy_async(d_rope_inv_freq_, longrope_inv_freq.data(),
			                  longrope_inv_freq.size() * sizeof(float),
			                  kHipMemcpyHostToDevice);
			if (rc != 0)
				goto fail;
		}
	}

	rc = sync();
	if (rc != 0) {
		clear_state();
		return rc;
	}
	rope_mscale_ = new_mscale;
	return 0;

fail:
	/* Drain any prior layers' hipMemsetAsync / hipMemcpyAsync before freeing VRAM buffers. */
	(void)sync();
	clear_state();
	return rc;
}
int HipBackend::grow_kv_pool(uint32_t new_num_blocks, size_t new_k_pool_bytes,
                             size_t new_v_pool_bytes)
{
	if (experts_only_)
		return 0;
	int rc = bind_thread();
	if (rc != 0)
		return rc;
	rc = sync();
	if (rc != 0)
		return rc;

	bool swapped_any = false;
	for (auto &st : states_) {
		if (st.ring_blocks > 0u || st.k_pool == nullptr ||
		    st.kv_cap_blocks >= new_num_blocks)
			continue;
		if (new_k_pool_bytes < st.k_pool_bytes ||
		    (new_v_pool_bytes == 0u && st.v_pool != nullptr) ||
		    (new_v_pool_bytes > 0u && new_v_pool_bytes < st.v_pool_bytes)) {
			if (swapped_any)
				invalidate_graphs();
			return -EINVAL;
		}

		void *new_k = alloc_dev(new_k_pool_bytes);
		void *new_v =
			(new_k && new_v_pool_bytes > 0u) ? alloc_dev(new_v_pool_bytes) : nullptr;
		if (!new_k || (new_v_pool_bytes > 0u && !new_v)) {
			free_dev(new_k);
			free_dev(new_v);
			if (swapped_any)
				invalidate_graphs();
			return -ENOMEM;
		}

		rc = memcpy_async(new_k, st.k_pool, st.k_pool_bytes, kHipMemcpyDeviceToDevice);
		if (rc == 0 && new_k_pool_bytes > st.k_pool_bytes) {
			rc = memset_async(ptr_add_bytes(new_k, st.k_pool_bytes), 0,
			                  new_k_pool_bytes - st.k_pool_bytes);
		}
		if (rc == 0 && new_v_pool_bytes > 0u) {
			if (st.v_pool != nullptr && st.v_pool_bytes > 0u) {
				rc = memcpy_async(new_v, st.v_pool, st.v_pool_bytes,
				                  kHipMemcpyDeviceToDevice);
			}
			if (rc == 0 && new_v_pool_bytes > st.v_pool_bytes) {
				rc = memset_async(ptr_add_bytes(new_v, st.v_pool_bytes), 0,
				                  new_v_pool_bytes - st.v_pool_bytes);
			}
		}
		if (rc == 0)
			rc = sync();
		if (rc != 0) {
			(void)sync();
			free_dev(new_k);
			free_dev(new_v);
			if (swapped_any)
				invalidate_graphs();
			return rc;
		}

		free_dev(st.k_pool);
		free_dev(st.v_pool);
		st.k_pool = new_k;
		st.v_pool = new_v;
		st.k_pool_bytes = new_k_pool_bytes;
		st.v_pool_bytes = new_v_pool_bytes;
		st.kv_cap_blocks = new_num_blocks;
		swapped_any = true;
	}
	if (swapped_any)
		invalidate_graphs();
	return 0;
}

} /* namespace cinder::hip_internal */
