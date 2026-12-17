/*
 * engine/backend_state_coordinator.cpp — Shared paged KV lifecycle, StateSnapshot v2
 * codec, and PrefillDecode layer-state transfer coordinator.
 */
#include "backend_state_coordinator.h"
#include "ggml_dequant.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>

#include <macrdna/metal.h>

namespace cinder {

/*
 * V is optional: a latent (MLA) cache has batch.v_row_bytes == 0 and no V pool, so only the
 * [c_kv | k_pe] rows of the K pool move.
 */
namespace
{

inline uint32_t op_nkvh(const StateTransferBatch &batch, const StateTransferOp &op)
{
	return (op.n_kv_heads > 0u) ? op.n_kv_heads : batch.n_kv_heads;
}

inline size_t op_k_rb(const StateTransferBatch &batch, const StateTransferOp &op)
{
	return (op.k_row_bytes > 0u) ? op.k_row_bytes : batch.k_row_bytes;
}

inline size_t op_v_rb(const StateTransferBatch &batch, const StateTransferOp &op)
{
	return (op.k_row_bytes > 0u) ? op.v_row_bytes : batch.v_row_bytes;
}

inline bool desc_owns_kv(const StateLayerDesc &ld)
{
	return layer_kind_has_kv(ld.kind) && ld.kv_source_layer < 0;
}

inline uint32_t desc_nkvh(const BackendStateGeometry &g, const StateLayerDesc &ld)
{
	return (ld.n_kv_heads > 0u) ? ld.n_kv_heads : g.n_kv_heads;
}

inline uint32_t desc_hd(const BackendStateGeometry &g, const StateLayerDesc &ld)
{
	return (ld.head_dim > 0u) ? ld.head_dim : g.head_dim;
}

} /* namespace */

void transfer_kv_range_direct(const StateTransferBatch &batch,
			      const StateTransferOp &op,
			      uint8_t *k_pool_base,
			      uint8_t *v_pool_base)
{
	const size_t v_rb = op_v_rb(batch, op);
	if (op.n_tokens == 0u || !k_pool_base || !op.host_k ||
	    (v_rb > 0u && (!v_pool_base || !op.host_v)))
		return;
	const uint32_t nkvh = op_nkvh(batch, op);
	const size_t k_rb = op_k_rb(batch, op);
	for (uint32_t t = 0u; t < op.n_tokens; t++) {
		const uint32_t p          = op.pos_start + t;
		const uint32_t blk = p >> kKvBlockShift;
		const uint32_t phys =
			op.is_swa_ring ? (op.slot_id * op.ring_blocks + (blk % op.ring_blocks))
				       : batch.phys_blocks[op.phys_offset + (blk - op.block_start)];
		const uint32_t off_in_blk = p & (kKvBlockSize - 1u);
		for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
			const uint64_t k_dev = kv_pool_row_offset(phys, kvh, off_in_blk, nkvh, k_rb);
			const size_t   k_hst = (static_cast<size_t>(t) * nkvh + kvh) * k_rb;
			if (batch.is_read)
				std::memcpy(op.host_k + k_hst, k_pool_base + k_dev, k_rb);
			else
				std::memcpy(k_pool_base + k_dev, op.host_k + k_hst, k_rb);
			if (v_rb == 0u)
				continue;
			const uint64_t v_dev = kv_pool_row_offset(phys, kvh, off_in_blk, nkvh, v_rb);
			const size_t   v_hst = (static_cast<size_t>(t) * nkvh + kvh) * v_rb;
			if (batch.is_read)
				std::memcpy(op.host_v + v_hst, v_pool_base + v_dev, v_rb);
			else
				std::memcpy(v_pool_base + v_dev, op.host_v + v_hst, v_rb);
		}
	}
}

void pack_kv_range_to_stage(const StateTransferBatch &batch,
			    const StateTransferOp &op,
			    uint8_t *k_stage_base,
			    uint8_t *v_stage_base)
{
	const size_t v_rb = op_v_rb(batch, op);
	if (op.n_tokens == 0u || !k_stage_base || !op.host_k ||
	    (v_rb > 0u && (!v_stage_base || !op.host_v)))
		return;
	const uint32_t nkvh = op_nkvh(batch, op);
	const size_t k_rb = op_k_rb(batch, op);
	for (uint32_t t = 0u; t < op.n_tokens; t++) {
		const uint32_t p          = op.pos_start + t;
		const uint32_t b_rel      = (p >> kKvBlockShift) - op.block_start;
		const uint32_t off_in_blk = p & (kKvBlockSize - 1u);
		for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
			const uint64_t k_dst = kv_pool_row_offset(b_rel, kvh, off_in_blk, nkvh, k_rb);
			const size_t   k_src = (static_cast<size_t>(t) * nkvh + kvh) * k_rb;
			std::memcpy(k_stage_base + k_dst, op.host_k + k_src, k_rb);
			if (v_rb == 0u)
				continue;
			const uint64_t v_dst = kv_pool_row_offset(b_rel, kvh, off_in_blk, nkvh, v_rb);
			const size_t   v_src = (static_cast<size_t>(t) * nkvh + kvh) * v_rb;
			std::memcpy(v_stage_base + v_dst, op.host_v + v_src, v_rb);
		}
	}
}

void unpack_kv_stage_to_host(const StateTransferBatch &batch,
			     const StateTransferOp &op,
			     const uint8_t *k_stage_base,
			     const uint8_t *v_stage_base)
{
	const size_t v_rb = op_v_rb(batch, op);
	if (op.n_tokens == 0u || !k_stage_base || !op.host_k ||
	    (v_rb > 0u && (!v_stage_base || !op.host_v)))
		return;
	const uint32_t nkvh = op_nkvh(batch, op);
	const size_t k_rb = op_k_rb(batch, op);
	for (uint32_t t = 0u; t < op.n_tokens; t++) {
		const uint32_t p          = op.pos_start + t;
		const uint32_t b_rel      = (p >> kKvBlockShift) - op.block_start;
		const uint32_t off_in_blk = p & (kKvBlockSize - 1u);
		for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
			const uint64_t k_src = kv_pool_row_offset(b_rel, kvh, off_in_blk, nkvh, k_rb);
			const size_t   k_dst = (static_cast<size_t>(t) * nkvh + kvh) * k_rb;
			std::memcpy(op.host_k + k_dst, k_stage_base + k_src, k_rb);
			if (v_rb == 0u)
				continue;
			const uint64_t v_src = kv_pool_row_offset(b_rel, kvh, off_in_blk, nkvh, v_rb);
			const size_t   v_dst = (static_cast<size_t>(t) * nkvh + kvh) * v_rb;
			std::memcpy(op.host_v + v_dst, v_stage_base + v_src, v_rb);
		}
	}
}

void convert_recurrent_state(RecurrentStateFormat src_fmt,
			     const uint8_t *src,
			     RecurrentStateFormat dst_fmt,
			     uint8_t *dst,
			     size_t n_elems)
{
	if (n_elems == 0u || !src || !dst)
		return;
	if (src_fmt == dst_fmt) {
		if (src != dst)
			std::memcpy(dst, src, recurrent_state_bytes(src_fmt, n_elems));
		return;
	}

	/* Fast direct pairs without intermediate buffer allocation; memcpy avoids misaligned float UB. */
	if (src_fmt == RecurrentStateFormat::Fp32 && dst_fmt == RecurrentStateFormat::Bf16) {
		for (size_t i = 0u; i < n_elems; i++) {
			float v = 0.0f;
			std::memcpy(&v, src + i * sizeof(float), sizeof(float));
			write_u16_le(dst + i * 2u, f32_to_bf16(v));
		}
		return;
	}
	if (src_fmt == RecurrentStateFormat::Bf16 && dst_fmt == RecurrentStateFormat::Fp32) {
		for (size_t i = 0u; i < n_elems; i++) {
			const float v = bf16_to_f32(read_u16_le(src + i * 2u));
			std::memcpy(dst + i * sizeof(float), &v, sizeof(float));
		}
		return;
	}

	/* Block-32 streaming path for Q8_0 conversions (matches quantize_kv_row(Q8_0) identically). */
	const size_t n_groups = n_elems / 32u;
	for (size_t g = 0u; g < n_groups; g++) {
		float tmp[32];
		if (src_fmt == RecurrentStateFormat::Fp32) {
			std::memcpy(tmp, src + g * 32u * sizeof(float), sizeof(tmp));
		} else if (src_fmt == RecurrentStateFormat::Bf16) {
			const uint8_t *sp = src + g * 32u * 2u;
			for (size_t j = 0u; j < 32u; j++)
				tmp[j] = bf16_to_f32(read_u16_le(sp + j * 2u));
		} else {
			const uint8_t *blk = src + g * 34u;
			const float    d   = f16_to_f32(read_u16_le(blk));
			const auto    *qs  = reinterpret_cast<const int8_t *>(blk + 2u);
			for (size_t j = 0u; j < 32u; j++)
				tmp[j] = d * static_cast<float>(qs[j]);
		}

		if (dst_fmt == RecurrentStateFormat::Fp32) {
			std::memcpy(dst + g * 32u * sizeof(float), tmp, sizeof(tmp));
		} else if (dst_fmt == RecurrentStateFormat::Bf16) {
			uint8_t *dp = dst + g * 32u * 2u;
			for (size_t j = 0u; j < 32u; j++)
				write_u16_le(dp + j * 2u, f32_to_bf16(tmp[j]));
		} else {
			uint8_t *blk  = dst + g * 34u;
			float    amax = 0.0f;
			for (size_t j = 0u; j < 32u; j++) {
				const float a = std::fabs(tmp[j]);
				if (a > amax)
					amax = a;
			}
			const float d  = amax / 127.0f;
			const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
			write_u16_le(blk, f32_to_f16(d));
			auto *qs = reinterpret_cast<int8_t *>(blk + 2u);
			for (size_t j = 0u; j < 32u; j++) {
				float scaled = tmp[j] * id;
				if (!std::isfinite(scaled))
					scaled = 0.0f;
				else if (scaled < -127.0f)
					scaled = -127.0f;
				else if (scaled > 127.0f)
					scaled = 127.0f;
				const long q = std::lrintf(scaled);
				qs[j] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
			}
		}
	}
}

void BackendStateCoordinator::configure(BackendStateGeometry geom)
{
	geom_ = std::move(geom);
	clear_allocation();
}

void BackendStateCoordinator::clear_allocation()
{
	kv_pool_             = KvBlockPool{};
	allocated_           = false;
	has_paged_kv_        = false;
	has_swa_ring_ = false;
	layer_swa_ring_blocks_.clear();
	max_seq_len_         = 0u;
	max_slots_           = 0u;
	kv_type_k_           = KvCacheType::F16;
	kv_type_v_           = KvCacheType::F16;
	live_state_format_   = RecurrentStateFormat::Fp32;
	cached_state_format_ = RecurrentStateFormat::Fp32;
	paged_n_kv_heads_ = 0u;
	k_row_bytes_         = 0u;
	v_row_bytes_         = 0u;
}

void BackendStateCoordinator::reset_all_metadata()
{
	geom_ = BackendStateGeometry{};
	clear_allocation();
}

bool BackendStateCoordinator::has_owned_recurrent() const
{
	if (geom_.experts_only)
		return false;
	for (const auto &ld : geom_.layers) {
		if (layer_kind_is_recurrent(ld.kind) || ld.ple_conv_bytes > 0u)
			return true;
	}
	return false;
}

bool BackendStateCoordinator::has_owned_delta_s() const
{
	if (geom_.experts_only)
		return false;
	for (const auto &ld : geom_.layers) {
		if (!layer_kind_has_kv(ld.kind) && ld.s_elems > 0u)
			return true;
	}
	return false;
}

bool BackendStateCoordinator::has_owned_swa_ring() const
{
	if (geom_.experts_only)
		return false;
	for (const auto &ld : geom_.layers) {
		if (layer_kind_has_kv(ld.kind) && ld.sliding_window > 0u)
			return true;
	}
	return false;
}

uint32_t BackendStateCoordinator::layer_swa_ring_blocks(size_t local_layer) const
{
	if (local_layer >= layer_swa_ring_blocks_.size())
		return 0u;
	return layer_swa_ring_blocks_[local_layer];
}

size_t BackendStateCoordinator::layer_live_s_bytes(size_t local_layer) const
{
	if (local_layer >= geom_.layers.size() || geom_.layers[local_layer].s_elems == 0u)
		return 0u;
	return recurrent_state_bytes(live_state_format_, geom_.layers[local_layer].s_elems);
}

size_t BackendStateCoordinator::layer_cached_s_bytes(size_t local_layer) const
{
	if (local_layer >= geom_.layers.size() || geom_.layers[local_layer].s_elems == 0u)
		return 0u;
	return recurrent_state_bytes(cached_state_format_, geom_.layers[local_layer].s_elems);
}
bool BackendStateCoordinator::is_portable_pure_kv() const
{
	if (geom_.experts_only || geom_.has_mtp || geom_.has_ple || geom_.layers.empty())
		return false;
	for (const auto &ld : geom_.layers) {
		if (!layer_kind_has_kv(ld.kind) || layer_kind_is_recurrent(ld.kind) ||
		    ld.sliding_window > 0u || ld.has_qsa || ld.dsa_idx_dim > 0u ||
		    ld.ple_conv_bytes > 0u)
			return false;
	}
	return true;
}

int BackendStateCoordinator::alloc_state_paged(const KvPoolConfig &cfg,
					       DeviceStateAdapter &adapter)
{
	if (cfg.max_seq_len == 0u || cfg.max_slots == 0u || cfg.max_slots > kMaxBatchSlots)
		return -EINVAL;
	if (!kv_type_is_valid(cfg.kv_type_k) || !kv_type_is_valid(cfg.kv_type_v))
		return -EINVAL;
	if (!recurrent_state_format_is_valid_live(cfg.live_state_format) ||
	    !recurrent_state_format_is_valid_cached(cfg.cached_state_format))
		return -EINVAL;

	bool owns_full_attn = false;
	bool owns_swa_ring = false;
	uint32_t paged_nkvh = geom_.n_kv_heads;
	uint32_t paged_hd = geom_.head_dim;
	bool have_paged_geom = false;
	const bool latent = geom_.latent_kv;
	if (!geom_.experts_only && !geom_.bidirectional) {
		for (const auto &ld : geom_.layers) {
			if (layer_kind_has_kv(ld.kind)) {
				if (ld.kv_source_layer >= 0)
					continue;
				const uint32_t l_nkvh = desc_nkvh(geom_, ld);
				const uint32_t l_hd = desc_hd(geom_, ld);
				if (!kv_type_valid_for_head_dim(cfg.kv_type_k, l_hd) ||
				    (!latent && !kv_type_valid_for_head_dim(cfg.kv_type_v, l_hd)))
					return -EINVAL;
				if (ld.sliding_window > 0u) {
					owns_swa_ring = true;
				} else {
					owns_full_attn = true;
					if (!have_paged_geom) {
						paged_nkvh = l_nkvh;
						paged_hd = l_hd;
						have_paged_geom = true;
					} else if (paged_nkvh != l_nkvh || paged_hd != l_hd) {
						return -EINVAL;
					}
				}
			} else if (ld.s_elems > 0u) {
				if (!recurrent_state_valid_for_elems(cfg.live_state_format, ld.s_elems) ||
				    !recurrent_state_valid_for_elems(cfg.cached_state_format, ld.s_elems))
					return -EINVAL;
			}
		}
	}
	if (owns_swa_ring && !geom_.supports_swa_ring)
		return -ENOTSUP;

	/* A latent (MLA) cache holds one K row per token; its V type is never used. */
	if (!geom_.experts_only && !geom_.bidirectional &&
	    (owns_full_attn || owns_swa_ring || geom_.head_dim > 0u)) {
		if (!kv_type_valid_for_head_dim(cfg.kv_type_k, paged_hd) ||
		    (!latent && !kv_type_valid_for_head_dim(cfg.kv_type_v, paged_hd)))
			return -EINVAL;
	}

	const size_t k_rb = (paged_hd > 0u) ? kv_row_bytes(cfg.kv_type_k, paged_hd) : 0u;
	const size_t v_rb = (paged_hd > 0u && !latent) ? kv_row_bytes(cfg.kv_type_v, paged_hd) : 0u;

	KvBlockPool new_pool;
	DeviceStateAllocPlan plan{};
	plan.max_seq_len         = cfg.max_seq_len;
	plan.max_slots           = cfg.max_slots;
	plan.has_paged_kv        = owns_full_attn;
	plan.has_swa_ring = owns_swa_ring;
	plan.kv_type_k           = cfg.kv_type_k;
	plan.kv_type_v           = cfg.kv_type_v;
	plan.live_state_format   = cfg.live_state_format;
	plan.cached_state_format = cfg.cached_state_format;
	plan.paged_n_kv_heads = paged_nkvh;
	plan.paged_head_dim = paged_hd;
	plan.k_row_bytes         = k_rb;
	plan.v_row_bytes         = v_rb;

	if (owns_full_attn) {
		const uint32_t num_blocks = KvBlockPool::default_pool_blocks(
			cfg.max_slots, cfg.max_seq_len, cfg.kv_pool_tokens);
		if (num_blocks == 0u)
			return -EINVAL;

		uint32_t max_blocks = num_blocks;
		if (cfg.kv_pool_max_tokens > 0u) {
			const uint32_t req_max = std::max<uint32_t>(
				1u, KvBlockPool::blocks_for_tokens(cfg.kv_pool_max_tokens));
			if (req_max > max_blocks)
				max_blocks = req_max;
		}

		uint64_t bh = 0u, bht = 0u, kb = 0u, vb = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(num_blocks),
		                           static_cast<uint64_t>(paged_nkvh), &bh) ||
		    __builtin_mul_overflow(bh, static_cast<uint64_t>(kKvBlockSize), &bht) ||
		    __builtin_mul_overflow(bht, static_cast<uint64_t>(k_rb), &kb) ||
		    __builtin_mul_overflow(bht, static_cast<uint64_t>(v_rb), &vb) ||
		    kb > std::numeric_limits<size_t>::max() ||
		    vb > std::numeric_limits<size_t>::max())
			return -EINVAL;

		plan.num_blocks   = num_blocks;
		plan.max_blocks = max_blocks;
		plan.k_pool_bytes = static_cast<size_t>(kb);
		plan.v_pool_bytes = static_cast<size_t>(vb);

		int prc = new_pool.init(cfg.max_slots, cfg.max_seq_len, num_blocks, cfg.kv_type_k,
		                        cfg.kv_type_v, max_blocks);
		if (prc != 0)
			return prc;
	}

	plan.layer_swa_ring_blocks.assign(geom_.layers.size(), 0u);
	plan.layer_swa_k_bytes.assign(geom_.layers.size(), 0u);
	plan.layer_swa_v_bytes.assign(geom_.layers.size(), 0u);
	if (owns_swa_ring) {
		const uint32_t chunk = (cfg.prefill_chunk > 0u) ? cfg.prefill_chunk : 128u;
		for (size_t i = 0u; i < geom_.layers.size(); i++) {
			const auto &ld = geom_.layers[i];
			if (!desc_owns_kv(ld) || ld.sliding_window == 0u)
				continue;
			const uint32_t l_nkvh = desc_nkvh(geom_, ld);
			const uint32_t l_hd = desc_hd(geom_, ld);
			const size_t l_krb = kv_row_bytes(cfg.kv_type_k, l_hd);
			const size_t l_vrb = latent ? 0u : kv_row_bytes(cfg.kv_type_v, l_hd);
			const uint32_t rblks = KvBlockPool::swa_ring_blocks_for(
				ld.sliding_window, cfg.max_seq_len, chunk);
			if (rblks == 0u)
				return -EINVAL;
			uint64_t total_blks = 0u, bh = 0u, bht = 0u, kb = 0u, vb = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(cfg.max_slots),
			                           static_cast<uint64_t>(rblks), &total_blks) ||
			    total_blks > 0xFFFFFFFFull ||
			    __builtin_mul_overflow(total_blks, static_cast<uint64_t>(l_nkvh),
			                           &bh) ||
			    __builtin_mul_overflow(bh, static_cast<uint64_t>(kKvBlockSize), &bht) ||
			    __builtin_mul_overflow(bht, static_cast<uint64_t>(l_krb), &kb) ||
			    __builtin_mul_overflow(bht, static_cast<uint64_t>(l_vrb), &vb) ||
			    kb > std::numeric_limits<size_t>::max() ||
			    vb > std::numeric_limits<size_t>::max())
				return -EINVAL;
			plan.layer_swa_ring_blocks[i] = rblks;
			plan.layer_swa_k_bytes[i] = static_cast<size_t>(kb);
			plan.layer_swa_v_bytes[i] = static_cast<size_t>(vb);
		}
	}

	int arc = adapter.alloc_device_state(plan, new_pool);
	if (arc != 0) {
		if (arc != -EINVAL && arc != -ENOTSUP)
			clear_allocation();
		return arc;
	}

	allocated_ = true;
	has_paged_kv_ = owns_full_attn;
	has_swa_ring_ = owns_swa_ring;
	max_seq_len_ = cfg.max_seq_len;
	max_slots_ = cfg.max_slots;
	kv_type_k_ = cfg.kv_type_k;
	kv_type_v_ = cfg.kv_type_v;
	live_state_format_ = cfg.live_state_format;
	cached_state_format_ = cfg.cached_state_format;
	paged_n_kv_heads_ = paged_nkvh;
	k_row_bytes_ = k_rb;
	v_row_bytes_ = v_rb;
	layer_swa_ring_blocks_ = std::move(plan.layer_swa_ring_blocks);
	kv_pool_ = std::move(new_pool);
	return 0;
}

int BackendStateCoordinator::grow_kv_pool(uint32_t new_num_blocks, DeviceStateAdapter &adapter)
{
	if (!allocated_ || !has_paged_kv_ || geom_.experts_only)
		return -EINVAL;
	const uint32_t cur = kv_pool_.total_blocks();
	if (new_num_blocks <= cur || new_num_blocks > kv_pool_.max_blocks())
		return -EINVAL;

	uint64_t bh = 0u, bht = 0u, kb = 0u, vb = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(new_num_blocks),
	                           static_cast<uint64_t>(paged_n_kv_heads_), &bh) ||
	    __builtin_mul_overflow(bh, static_cast<uint64_t>(kKvBlockSize), &bht) ||
	    __builtin_mul_overflow(bht, static_cast<uint64_t>(k_row_bytes_), &kb) ||
	    (!geom_.latent_kv &&
	     __builtin_mul_overflow(bht, static_cast<uint64_t>(v_row_bytes_), &vb)) ||
	    kb > std::numeric_limits<size_t>::max() || vb > std::numeric_limits<size_t>::max())
		return -EINVAL;

	const int rc = adapter.grow_kv_pool(new_num_blocks, static_cast<size_t>(kb),
	                                    geom_.latent_kv ? 0u : static_cast<size_t>(vb));
	if (rc == -ENOMEM) {
		kv_pool_.clamp_max_blocks(cur);
		return -ENOMEM;
	}
	if (rc != 0)
		return rc;
	return kv_pool_.grow(new_num_blocks);
}

bool BackendStateCoordinator::can_reserve_batch_kv_blocks(const BatchItem *items,
							  uint32_t n_items) const
{
	if (n_items == 0u || geom_.experts_only || !has_paged_kv_)
		return true;
	return kv_pool_.can_ensure_batch_blocks(items, n_items);
}

int BackendStateCoordinator::reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items)
{
	if (n_items == 0u || geom_.experts_only || !has_paged_kv_)
		return 0;
	return kv_pool_.ensure_batch_blocks(items, n_items);
}

uint32_t BackendStateCoordinator::count_matching_prefix_blocks(const int32_t *token_ids,
							       uint32_t n_tokens) const
{
	if (geom_.experts_only || !has_paged_kv_ || !token_ids || n_tokens == 0u)
		return 0u;
	return kv_pool_.count_matching_prefix_blocks(token_ids, n_tokens);
}

int BackendStateCoordinator::match_and_pin_prefix_blocks(uint32_t slot_id,
							 const int32_t *token_ids,
							 uint32_t n_tokens,
							 uint32_t &matched_tokens_out)
{
	matched_tokens_out = 0u;
	if (!allocated_ || slot_id >= max_slots_)
		return -EINVAL;
	if (n_tokens > 0u && !token_ids)
		return -EINVAL;
	if (geom_.experts_only || !has_paged_kv_)
		return 0;
	matched_tokens_out = kv_pool_.match_and_pin_prefix(slot_id, token_ids, n_tokens);
	return 0;
}

int BackendStateCoordinator::commit_full_kv_blocks(uint32_t slot_id,
						   const int32_t *all_token_ids,
						   uint32_t pos_start,
						   uint32_t n_tokens)
{
	if (!allocated_ || slot_id >= max_slots_)
		return -EINVAL;
	if (n_tokens == 0u || geom_.experts_only || !has_paged_kv_)
		return 0;
	if (!all_token_ids || pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
		return -EINVAL;
	kv_pool_.commit_full_blocks(slot_id, all_token_ids, pos_start, n_tokens);
	return 0;
}

void BackendStateCoordinator::truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks)
{
	if (!allocated_ || geom_.experts_only || !has_paged_kv_ || slot_id >= max_slots_)
		return;
	kv_pool_.truncate_slot(slot_id, keep_blocks);
}

KvPoolStats BackendStateCoordinator::kv_pool_stats() const
{
	if (geom_.experts_only || !has_paged_kv_)
		return KvPoolStats{};
	return kv_pool_.stats();
}

void BackendStateCoordinator::reset_slot(uint32_t slot_id, DeviceStateAdapter &adapter)
{
	if (!allocated_ || slot_id >= max_slots_)
		return;
	if (has_paged_kv_)
		kv_pool_.free_slot(slot_id);
	adapter.reset_slot_non_kv(slot_id, /*do_sync=*/true);
}

void BackendStateCoordinator::reset_state(DeviceStateAdapter &adapter)
{
	if (has_paged_kv_)
		kv_pool_.reset_all();
	adapter.reset_all_non_kv();
}

bool BackendStateCoordinator::kv_range_writable(uint32_t slot_id,
						uint32_t pos,
						uint32_t n_tokens) const
{
	if (!has_paged_kv_ || n_tokens == 0u)
		return true;
	const uint32_t cur_blks = kv_pool_.slot_num_blocks(slot_id);
	const uint32_t b_first  = pos >> kKvBlockShift;
	const uint32_t b_last   = (pos + n_tokens - 1u) >> kKvBlockShift;
	for (uint32_t b = b_first; b <= b_last && b < cur_blks; b++) {
		if (!kv_pool_.is_block_writable(slot_id, b))
			return false;
	}
	return true;
}

int BackendStateCoordinator::ensure_writable_slot_blocks(uint32_t slot_id,
							 uint32_t pos,
							 uint32_t n_tokens)
{
	if (!has_paged_kv_ || n_tokens == 0u)
		return 0;
	if (!kv_range_writable(slot_id, pos, n_tokens))
		return -EINVAL;
	return kv_pool_.ensure_slot_blocks(slot_id, pos + n_tokens);
}

int BackendStateCoordinator::ensure_writable_batch_blocks(const BatchItem *items, uint32_t n_items)
{
	if (!has_paged_kv_ || n_items == 0u)
		return 0;
	if (!items)
		return -EINVAL;
	for (uint32_t i = 0u; i < n_items; i++) {
		if (!kv_range_writable(items[i].slot_id, items[i].pos, 1u))
			return -EINVAL;
	}
	return kv_pool_.ensure_batch_blocks(items, n_items);
}

size_t BackendStateCoordinator::layer_state_bytes(const ModelConfig &cfg,
						  uint32_t layer,
						  uint32_t n_tokens) const
{
	if (layer >= cfg.n_layers)
		return 0u;
	size_t bytes = 0u;
	const LayerKind kind = cfg.layer_kind(layer);
	if (layer_kind_has_kv(kind)) {
		if (cfg.uses_mla()) {
			/* One latent [c_kv | k_pe] row per token, no V cache. */
			const size_t k_rb = (k_row_bytes_ > 0u)
						    ? k_row_bytes_
						    : kv_row_bytes(kv_type_k_, cfg.mla.kv_row_elems());
			bytes += static_cast<size_t>(n_tokens) * k_rb;
		} else if (cfg.layer_owns_kv(layer)) {
			const uint32_t l_nkvh = cfg.n_kv_heads_for_layer(layer);
			const uint32_t l_hd = cfg.head_dim_for_layer(layer);
			const size_t k_rb = kv_row_bytes(kv_type_k_, l_hd);
			const size_t v_rb = kv_row_bytes(kv_type_v_, l_hd);
			const uint32_t sw = cfg.layer_sliding_window(layer);
			const uint32_t eff_toks = (sw > 0u && n_tokens > sw) ? sw : n_tokens;
			bytes += static_cast<size_t>(eff_toks) * l_nkvh * (k_rb + v_rb);
		}
		if (cfg.qsa_compress_ratio(layer) > 0u && cfg.indexer_head_dim > 0u) {
			bytes += static_cast<size_t>(n_tokens) *
				 cfg.indexer_head_dim * sizeof(float);
		}
		if (kind == LayerKind::DsaMla) {
			/* The indexer's per-token [key | pool gate] row; the pooled keys are derived from it. */
			bytes += static_cast<size_t>(n_tokens) * 2u * cfg.glm5.dsa.head_dim * sizeof(float);
		}
	} else if (kind == LayerKind::KdaLinearAttention) {
		bytes += cfg.glm5.kda.conv_state_elems() * sizeof(float) +
			 recurrent_state_bytes(live_state_format_, cfg.glm5.kda.delta_state_elems());
	} else if (kind == LayerKind::ShortConv) {
		const size_t conv_hist = (cfg.shortconv_l_cache > 1u)
		                                 ? static_cast<size_t>(cfg.shortconv_l_cache - 1u)
		                                 : 0u;
		bytes += static_cast<size_t>(cfg.d_model) * conv_hist * sizeof(float);
	} else if (layer_kind_is_ffn_only(kind)) {
		/* MlpOnly / MoeOnly blocks hold zero KV or recurrent state. */
	} else {
		/* LinearAttention and Mamba2 share conv_dim=ssm_qkv_dim and S=[ssm_val_heads, ssm_val_dim, ssm_key_dim]. */
		const size_t conv_hist = (cfg.ssm_conv_kernel > 1u)
						 ? static_cast<size_t>(cfg.ssm_conv_kernel - 1u)
						 : 0u;
		const size_t conv_elems = static_cast<size_t>(cfg.ssm_qkv_dim) * conv_hist;
		const size_t s_elems    = static_cast<size_t>(cfg.ssm_val_heads) *
					  cfg.ssm_key_dim * cfg.ssm_val_dim;
		bytes += conv_elems * sizeof(float) +
			 recurrent_state_bytes(live_state_format_, s_elems);
	}
	if (cfg.is_ple_layer(layer) && cfg.ple_conv_kernel > 1u) {
		const size_t idx = (layer >= geom_.layer_start && layer < geom_.layer_end)
					   ? static_cast<size_t>(layer - geom_.layer_start)
					   : std::numeric_limits<size_t>::max();
		if (idx < geom_.layers.size() && geom_.layers[idx].ple_conv_bytes > 0u) {
			bytes += geom_.layers[idx].ple_conv_bytes;
		} else {
			const size_t dil = (cfg.ple_ngram_size > 0u)
						   ? static_cast<size_t>(cfg.ple_ngram_size)
						   : 1u;
			const size_t ple_elems = static_cast<size_t>(cfg.residual_dim()) *
						 static_cast<size_t>(cfg.ple_conv_kernel - 1u) * dil;
			bytes += ple_elems * sizeof(float);
		}
	}
	return bytes;
}

int BackendStateCoordinator::transfer_layer_state(const ModelConfig &cfg, uint32_t slot_id,
                                                  uint32_t layer, uint32_t pos_start,
                                                  uint32_t n_tokens, macrdna_metal_buf_t *shared,
                                                  size_t byte_offset, bool is_export,
                                                  DeviceStateAdapter &adapter)
{
	if (!allocated_ || geom_.experts_only || !shared || slot_id >= max_slots_ ||
	    layer < geom_.layer_start || layer >= geom_.layer_end)
		return -EINVAL;
	const size_t idx = static_cast<size_t>(layer - geom_.layer_start);
	if (idx >= geom_.layers.size())
		return -EINVAL;

	struct macrdna_metal_buf_info info{};
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0)
		return rc;
	if (geom_.require_mtl_buffer && !info.mtl_buffer)
		return -EIO;

	const auto  &ld   = geom_.layers[idx];
	const size_t need = layer_state_bytes(cfg, layer, n_tokens);
	if (byte_offset > info.size || need > info.size - byte_offset)
		return -EINVAL;
	if (geom_.require_4b_align && (byte_offset & 3u) != 0u)
		return -EINVAL;

	StateTransferBatch batch{};
	batch.is_read     = is_export;
	batch.n_kv_heads  = geom_.n_kv_heads;
	batch.k_row_bytes = k_row_bytes_;
	batch.v_row_bytes = v_row_bytes_;

	size_t cur_off = byte_offset;
	auto *shared_base = static_cast<uint8_t *>(info.cpu_ptr);

	if (layer_kind_has_kv(ld.kind)) {
		if (pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
			return -EINVAL;
		if ((n_tokens == 0u || ld.kv_source_layer >= 0) && ld.ple_conv_bytes == 0u &&
		    !ld.has_qsa && ld.dsa_idx_dim == 0u)
			return adapter.transfer_batch(batch);

		if (n_tokens > 0u && ld.kv_source_layer < 0) {
			const uint32_t rblks = layer_swa_ring_blocks(idx);
			const bool is_ring = (rblks > 0u && ld.sliding_window > 0u);
			if (!is_ring && !has_paged_kv_)
				return -EINVAL;
			if (!shared_base)
				return -EIO;

			const uint32_t l_nkvh = desc_nkvh(geom_, ld);
			const uint32_t l_hd = desc_hd(geom_, ld);
			const size_t l_krb = kv_row_bytes(kv_type_k_, l_hd);
			const size_t l_vrb = geom_.latent_kv ? 0u : kv_row_bytes(kv_type_v_, l_hd);
			const uint32_t xfer_toks =
				is_ring ? std::min(n_tokens, ld.sliding_window) : n_tokens;
			const uint32_t xfer_start = pos_start + (n_tokens - xfer_toks);
			const uint32_t b_start = xfer_start >> kKvBlockShift;
			const uint32_t b_end =
				KvBlockPool::blocks_for_tokens(xfer_start + xfer_toks);

			size_t phys_off = batch.phys_blocks.size();
			if (!is_ring) {
				if (is_export) {
					if (kv_pool_.slot_num_blocks(slot_id) < b_end)
						return -EINVAL;
				} else {
					if (!kv_range_writable(slot_id, xfer_start, xfer_toks))
						return -EINVAL;
					int erc = kv_pool_.ensure_slot_blocks(
						slot_id, xfer_start + xfer_toks);
					if (erc != 0)
						return erc;
				}

				batch.phys_blocks.reserve(phys_off +
				                          static_cast<size_t>(b_end - b_start));
				for (uint32_t b = b_start; b < b_end; b++) {
					if (!is_export && !kv_pool_.is_block_writable(slot_id, b))
						return -EINVAL;
					const uint32_t phys = kv_pool_.lookup_block(slot_id, b);
					if (phys == kInvalidKvBlock)
						return -EINVAL;
					batch.phys_blocks.push_back(phys);
				}
			}

			const size_t k_bytes = static_cast<size_t>(xfer_toks) * l_nkvh * l_krb;
			const size_t v_bytes = static_cast<size_t>(xfer_toks) * l_nkvh * l_vrb;

			StateTransferOp kv_op{};
			kv_op.kind               = StateTransferKind::KvRange;
			kv_op.layer_idx          = static_cast<uint32_t>(idx);
			kv_op.slot_id = slot_id;
			kv_op.pos_start = xfer_start;
			kv_op.n_tokens = xfer_toks;
			kv_op.block_start        = b_start;
			kv_op.block_count        = b_end - b_start;
			kv_op.phys_offset        = phys_off;
			kv_op.is_swa_ring = is_ring;
			kv_op.ring_blocks = rblks;
			kv_op.n_kv_heads = l_nkvh;
			kv_op.k_row_bytes = l_krb;
			kv_op.v_row_bytes = l_vrb;
			kv_op.host_k             = shared_base + cur_off;
			kv_op.host_v             = shared_base + cur_off + k_bytes;
			kv_op.shared_info        = &info;
			kv_op.shared_byte_offset = cur_off;
			batch.ops.push_back(kv_op);
			cur_off += k_bytes + v_bytes;
		}

		if (ld.has_qsa && geom_.indexer_head_dim > 0u && n_tokens > 0u) {
			const size_t qsa_off   = static_cast<size_t>(pos_start) * geom_.indexer_head_dim * sizeof(float);
			const size_t qsa_bytes = static_cast<size_t>(n_tokens) * geom_.indexer_head_dim * sizeof(float);
			StateTransferOp qop{};
			qop.kind               = StateTransferKind::AuxSlice;
			qop.aux_kind           = StateAuxKind::QsaIdxK;
			qop.layer_idx          = static_cast<uint32_t>(idx);
			qop.slot_id = slot_id;
			qop.dev_byte_offset    = qsa_off;
			qop.bytes              = qsa_bytes;
			qop.host_ptr           = shared_base ? (shared_base + cur_off) : nullptr;
			qop.shared_info        = &info;
			qop.shared_byte_offset = cur_off;
			batch.ops.push_back(qop);
			cur_off += qsa_bytes;
		}

		if (ld.dsa_idx_dim > 0u && n_tokens > 0u) {
			const size_t row_bytes = static_cast<size_t>(2u) * ld.dsa_idx_dim * sizeof(float);
			const size_t dsa_bytes = static_cast<size_t>(n_tokens) * row_bytes;
			StateTransferOp dop{};
			dop.kind               = StateTransferKind::AuxSlice;
			dop.aux_kind           = StateAuxKind::DsaIdx;
			dop.layer_idx          = static_cast<uint32_t>(idx);
			dop.slot_id = slot_id;
			dop.dev_byte_offset    = static_cast<size_t>(pos_start) * row_bytes;
			dop.bytes              = dsa_bytes;
			dop.host_ptr           = shared_base ? (shared_base + cur_off) : nullptr;
			dop.shared_info        = &info;
			dop.shared_byte_offset = cur_off;
			batch.ops.push_back(dop);
			cur_off += dsa_bytes;
		}
	} else {
		if (ld.conv_bytes > 0u) {
			StateTransferOp cop{};
			cop.kind               = StateTransferKind::AuxSlice;
			cop.aux_kind           = StateAuxKind::ConvState;
			cop.layer_idx          = static_cast<uint32_t>(idx);
			cop.slot_id = slot_id;
			cop.bytes              = ld.conv_bytes;
			cop.host_ptr           = shared_base ? (shared_base + cur_off) : nullptr;
			cop.shared_info        = &info;
			cop.shared_byte_offset = cur_off;
			batch.ops.push_back(cop);
			cur_off += ld.conv_bytes;
		}
		const size_t live_s_b = recurrent_state_bytes(live_state_format_, ld.s_elems);
		if (live_s_b > 0u) {
			StateTransferOp sop{};
			sop.kind               = StateTransferKind::AuxSlice;
			sop.aux_kind           = StateAuxKind::DeltaS;
			sop.layer_idx          = static_cast<uint32_t>(idx);
			sop.slot_id = slot_id;
			sop.bytes              = live_s_b;
			sop.host_ptr           = shared_base ? (shared_base + cur_off) : nullptr;
			sop.shared_info        = &info;
			sop.shared_byte_offset = cur_off;
			batch.ops.push_back(sop);
			cur_off += live_s_b;
		}
	}

	if (ld.ple_conv_bytes > 0u) {
		StateTransferOp pop{};
		pop.kind               = StateTransferKind::AuxSlice;
		pop.aux_kind           = StateAuxKind::PleConv;
		pop.layer_idx          = static_cast<uint32_t>(idx);
		pop.slot_id = slot_id;
		pop.bytes              = ld.ple_conv_bytes;
		pop.host_ptr           = shared_base ? (shared_base + cur_off) : nullptr;
		pop.shared_info        = &info;
		pop.shared_byte_offset = cur_off;
		batch.ops.push_back(pop);
	}

	if (!is_export && layer_kind_has_kv(ld.kind) && ld.has_qsa &&
	    n_tokens > 0u && ld.qsa_kpool > 0u) {
		const uint32_t p_start = pos_start / ld.qsa_kpool;
		const uint32_t p_end   = (pos_start + n_tokens) / ld.qsa_kpool;
		if (p_end > p_start) {
			StateTransferOp rop{};
			rop.kind       = StateTransferKind::QsaRepool;
			rop.layer_idx  = static_cast<uint32_t>(idx);
			rop.slot_id = slot_id;
			rop.pool_start = p_start;
			rop.pool_end   = p_end;
			batch.ops.push_back(rop);
		}
	}

	return adapter.transfer_batch(batch);
}

int BackendStateCoordinator::capture_state_snapshot_slot(uint32_t slot_id,
							 uint32_t seq_len,
							 uint32_t mtp_seq_len,
							 StateSnapshot &out,
							 DeviceStateAdapter &adapter)
{
	if (!allocated_ || slot_id >= max_slots_ || seq_len > max_seq_len_ ||
	    (slot_id == 0u && mtp_seq_len > max_seq_len_))
		return -EINVAL;
	if (!geom_.experts_only && has_paged_kv_ && seq_len > 0u) {
		const uint32_t need_blks = KvBlockPool::blocks_for_tokens(seq_len);
		if (kv_pool_.slot_num_blocks(slot_id) < need_blks)
			return -EINVAL;
		for (uint32_t b = 0u; b < need_blks; b++) {
			if (kv_pool_.lookup_block(slot_id, b) == kInvalidKvBlock)
				return -EINVAL;
		}
	}

	const uint32_t eff_mtp = (slot_id == 0u && geom_.has_mtp) ? mtp_seq_len : 0u;
	out = StateSnapshot{};
	out.seq_len     = seq_len;
	out.mtp_seq_len = eff_mtp;

	const bool   use_v3      = has_owned_delta_s() && cached_state_format_ != RecurrentStateFormat::Fp32;
	const size_t hdr_bytes   = sizeof(StateSnapshotHeader) + (use_v3 ? sizeof(StateSnapshotHeaderV3Ext) : 0u);
	const bool   convert_s   = (cached_state_format_ != live_state_format_);

	StateSnapshotHeader hdr{geom_.magic, use_v3 ? 3u : 2u, geom_.layer_start, geom_.layer_end,
				seq_len, eff_mtp, geom_.has_mtp ? 1u : 0u,
				geom_.experts_only ? 1u : 0u,
				static_cast<uint32_t>(kv_type_k_),
				static_cast<uint32_t>(kv_type_v_)};

	const uint32_t nkvh        = geom_.n_kv_heads;
	const size_t kv_stride16 = static_cast<size_t>(nkvh) * geom_.head_dim;
	const size_t   idx_bytes   = static_cast<size_t>(seq_len) * geom_.indexer_head_dim * sizeof(float);
	const size_t   mtp_bytes   = static_cast<size_t>(eff_mtp) * kv_stride16 * sizeof(uint16_t);

	const size_t   mtp_dsa_row = static_cast<size_t>(2u) * geom_.mtp_dsa_idx_dim * sizeof(float);
	const size_t   mtp_dsa_bytes = static_cast<size_t>(eff_mtp) * mtp_dsa_row;

	size_t total_bytes = hdr_bytes;
	size_t stage_s_total = 0u;
	if (!geom_.experts_only) {
		for (size_t i = 0u; i < geom_.layers.size(); i++) {
			const auto &ld = geom_.layers[i];
			if (layer_kind_has_kv(ld.kind)) {
				if (ld.kv_source_layer < 0) {
					const uint32_t l_nkvh = desc_nkvh(geom_, ld);
					const uint32_t l_hd = desc_hd(geom_, ld);
					const size_t l_krb = kv_row_bytes(kv_type_k_, l_hd);
					const size_t l_vrb =
						geom_.latent_kv ? 0u
								: kv_row_bytes(kv_type_v_, l_hd);
					const uint32_t rblks = layer_swa_ring_blocks(i);
					const uint32_t n_keep =
						(rblks > 0u && ld.sliding_window > 0u)
							? std::min(seq_len, ld.sliding_window)
							: seq_len;
					total_bytes += static_cast<size_t>(n_keep) * l_nkvh *
					               (l_krb + l_vrb);
				}
				if (ld.has_qsa && geom_.indexer_head_dim > 0u && seq_len > 0u)
					total_bytes += idx_bytes;
				if (ld.dsa_idx_dim > 0u)
					total_bytes += static_cast<size_t>(seq_len) * 2u * ld.dsa_idx_dim * sizeof(float);
			} else {
				total_bytes += ld.conv_bytes + recurrent_state_bytes(cached_state_format_, ld.s_elems);
				if (convert_s && ld.s_elems > 0u)
					stage_s_total += recurrent_state_bytes(live_state_format_, ld.s_elems);
			}
			total_bytes += ld.ple_conv_bytes;
		}
		if (eff_mtp > 0u) {
			total_bytes += (geom_.latent_kv ? 1u : 2u) * mtp_bytes; /* latent: K plane only */
			total_bytes += mtp_dsa_bytes;
		}
	}

	out.payload.resize(total_bytes);
	std::memcpy(out.payload.data(), &hdr, sizeof(hdr));
	if (use_v3) {
		StateSnapshotHeaderV3Ext ext{static_cast<uint32_t>(cached_state_format_), 0u};
		std::memcpy(out.payload.data() + sizeof(hdr), &ext, sizeof(ext));
	}

	struct DeltaSConvertJob {
		size_t stage_off = 0u;
		size_t pay_off   = 0u;
		size_t n_elems   = 0u;
	};
	std::vector<uint8_t>          stage_s_buf(stage_s_total);
	std::vector<DeltaSConvertJob> s_jobs;
	size_t                        stage_s_off = 0u;

	StateTransferBatch batch{};
	batch.is_read     = true;
	batch.n_kv_heads  = nkvh;
	batch.k_row_bytes = k_row_bytes_;
	batch.v_row_bytes = v_row_bytes_;

	size_t off = hdr_bytes;
	if (!geom_.experts_only) {
		const uint32_t n_blks = KvBlockPool::blocks_for_tokens(seq_len);
		size_t phys_off = 0u;
		if (has_paged_kv_ && seq_len > 0u) {
			batch.phys_blocks.reserve(n_blks);
			for (uint32_t b = 0u; b < n_blks; b++)
				batch.phys_blocks.push_back(kv_pool_.lookup_block(slot_id, b));
		}

		for (size_t i = 0u; i < geom_.layers.size(); i++) {
			const auto &ld = geom_.layers[i];
			if (layer_kind_has_kv(ld.kind)) {
				if (seq_len > 0u && ld.kv_source_layer < 0) {
					const uint32_t l_nkvh = desc_nkvh(geom_, ld);
					const uint32_t l_hd = desc_hd(geom_, ld);
					const size_t l_krb = kv_row_bytes(kv_type_k_, l_hd);
					const size_t l_vrb =
						geom_.latent_kv ? 0u
								: kv_row_bytes(kv_type_v_, l_hd);
					const uint32_t rblks = layer_swa_ring_blocks(i);
					const bool is_ring = (rblks > 0u && ld.sliding_window > 0u);
					const uint32_t n_keep =
						is_ring ? std::min(seq_len, ld.sliding_window)
							: seq_len;
					const uint32_t p_start = seq_len - n_keep;
					const uint32_t b_start = p_start >> kKvBlockShift;
					const uint32_t b_count =
						KvBlockPool::blocks_for_tokens(seq_len) - b_start;
					const size_t k_bytes =
						static_cast<size_t>(n_keep) * l_nkvh * l_krb;
					const size_t v_bytes =
						static_cast<size_t>(n_keep) * l_nkvh * l_vrb;
					StateTransferOp kv_op{};
					kv_op.kind        = StateTransferKind::KvRange;
					kv_op.layer_idx   = static_cast<uint32_t>(i);
					kv_op.slot_id     = slot_id;
					kv_op.pos_start = p_start;
					kv_op.n_tokens = n_keep;
					kv_op.block_start = b_start;
					kv_op.block_count = b_count;
					kv_op.phys_offset = phys_off;
					kv_op.is_swa_ring = is_ring;
					kv_op.ring_blocks = rblks;
					kv_op.n_kv_heads = l_nkvh;
					kv_op.k_row_bytes = l_krb;
					kv_op.v_row_bytes = l_vrb;
					kv_op.host_k      = out.payload.data() + off;
					kv_op.host_v = out.payload.data() + off + k_bytes;
					batch.ops.push_back(kv_op);
					off += k_bytes + v_bytes;
				}
				if (ld.has_qsa && geom_.indexer_head_dim > 0u && seq_len > 0u) {
					StateTransferOp qop{};
					qop.kind      = StateTransferKind::AuxSlice;
					qop.aux_kind  = StateAuxKind::QsaIdxK;
					qop.layer_idx = static_cast<uint32_t>(i);
					qop.slot_id   = slot_id;
					qop.bytes     = idx_bytes;
					qop.host_ptr  = out.payload.data() + off;
					batch.ops.push_back(qop);
					off += idx_bytes;
				}
				if (ld.dsa_idx_dim > 0u && seq_len > 0u) {
					const size_t dsa_bytes = static_cast<size_t>(seq_len) * 2u * ld.dsa_idx_dim * sizeof(float);
					StateTransferOp dop{};
					dop.kind      = StateTransferKind::AuxSlice;
					dop.aux_kind  = StateAuxKind::DsaIdx;
					dop.layer_idx = static_cast<uint32_t>(i);
					dop.slot_id   = slot_id;
					dop.bytes     = dsa_bytes;
					dop.host_ptr  = out.payload.data() + off;
					batch.ops.push_back(dop);
					off += dsa_bytes;
				}
			} else {
				if (ld.conv_bytes > 0u) {
					StateTransferOp cop{};
					cop.kind      = StateTransferKind::AuxSlice;
					cop.aux_kind  = StateAuxKind::ConvState;
					cop.layer_idx = static_cast<uint32_t>(i);
					cop.slot_id   = slot_id;
					cop.bytes     = ld.conv_bytes;
					cop.host_ptr  = out.payload.data() + off;
					batch.ops.push_back(cop);
					off += ld.conv_bytes;
				}
				if (ld.s_elems > 0u) {
					const size_t live_s_b   = recurrent_state_bytes(live_state_format_, ld.s_elems);
					const size_t cached_s_b = recurrent_state_bytes(cached_state_format_, ld.s_elems);
					StateTransferOp sop{};
					sop.kind      = StateTransferKind::AuxSlice;
					sop.aux_kind  = StateAuxKind::DeltaS;
					sop.layer_idx = static_cast<uint32_t>(i);
					sop.slot_id   = slot_id;
					sop.bytes     = live_s_b;
					if (convert_s) {
						sop.host_ptr = stage_s_buf.data() + stage_s_off;
						s_jobs.push_back(DeltaSConvertJob{stage_s_off, off, ld.s_elems});
						stage_s_off += live_s_b;
					} else {
						sop.host_ptr = out.payload.data() + off;
					}
					batch.ops.push_back(sop);
					off += cached_s_b;
				}
			}
			if (ld.ple_conv_bytes > 0u) {
				StateTransferOp pop{};
				pop.kind      = StateTransferKind::AuxSlice;
				pop.aux_kind  = StateAuxKind::PleConv;
				pop.layer_idx = static_cast<uint32_t>(i);
				pop.slot_id   = slot_id;
				pop.bytes     = ld.ple_conv_bytes;
				pop.host_ptr  = out.payload.data() + off;
				batch.ops.push_back(pop);
				off += ld.ple_conv_bytes;
			}
		}

		if (eff_mtp > 0u) {
			StateTransferOp mk{};
			mk.kind     = StateTransferKind::AuxSlice;
			mk.aux_kind = StateAuxKind::MtpK;
			mk.slot_id  = 0u;
			mk.bytes    = mtp_bytes;
			mk.host_ptr = out.payload.data() + off;
			batch.ops.push_back(mk);
			off += mtp_bytes;

			if (!geom_.latent_kv) {
				StateTransferOp mv{};
				mv.kind     = StateTransferKind::AuxSlice;
				mv.aux_kind = StateAuxKind::MtpV;
				mv.slot_id  = 0u;
				mv.bytes    = mtp_bytes;
				mv.host_ptr = out.payload.data() + off;
				batch.ops.push_back(mv);
				off += mtp_bytes;
			}
			if (mtp_dsa_bytes > 0u) {
				StateTransferOp md{};
				md.kind     = StateTransferKind::AuxSlice;
				md.aux_kind = StateAuxKind::MtpDsaIdx;
				md.slot_id  = 0u;
				md.bytes    = mtp_dsa_bytes;
				md.host_ptr = out.payload.data() + off;
				batch.ops.push_back(md);
				off += mtp_dsa_bytes;
			}
		}
	}

	int rc = adapter.transfer_batch(batch);
	if (rc != 0) {
		out = StateSnapshot{};
		return rc;
	}

	for (const auto &job : s_jobs) {
		convert_recurrent_state(live_state_format_,
					stage_s_buf.data() + job.stage_off,
					cached_state_format_,
					out.payload.data() + job.pay_off,
					job.n_elems);
	}

	if (!geom_.experts_only && geom_.has_ple && seq_len > 0u)
		adapter.capture_ple_history(slot_id, seq_len, out.ple_tail_tokens);
	return 0;
}

int BackendStateCoordinator::restore_state_snapshot_slot(uint32_t slot_id,
							 const StateSnapshot &snap,
							 uint32_t restore_seq_len,
							 uint32_t skip_kv_blocks,
							 DeviceStateAdapter &adapter)
{
	return restore_state_snapshot_slot_impl(slot_id, snap, restore_seq_len, skip_kv_blocks,
	                                        /*prefix_slice=*/false, adapter);
}

int BackendStateCoordinator::restore_state_snapshot_prefix_slot(uint32_t slot_id,
                                                                const StateSnapshot &snap,
                                                                uint32_t restore_seq_len,
                                                                uint32_t skip_kv_blocks,
                                                                DeviceStateAdapter &adapter)
{
	return restore_state_snapshot_slot_impl(slot_id, snap, restore_seq_len, skip_kv_blocks,
	                                        /*prefix_slice=*/true, adapter);
}

int BackendStateCoordinator::restore_state_snapshot_slot_impl(
	uint32_t slot_id, const StateSnapshot &snap, uint32_t restore_seq_len,
	uint32_t skip_kv_blocks, bool prefix_slice, DeviceStateAdapter &adapter)
{
	if (!allocated_ || slot_id >= max_slots_)
		return -EINVAL;

	StateSnapshotHeader hdr{};
	uint32_t copy_seq = 0u;
	uint32_t mtp_copy = 0u;
	size_t   hdr_bytes = 0u;
	const bool owned_delta_s = has_owned_delta_s();
	const RecurrentStateFormat expected_state_fmt =
		owned_delta_s ? cached_state_format_ : RecurrentStateFormat::Fp32;
	int vrc = validate_state_snapshot_header(
		snap, geom_.magic, geom_.layer_start, geom_.layer_end, geom_.has_mtp,
		geom_.experts_only, has_owned_recurrent() || has_owned_swa_ring(), max_seq_len_,
		restore_seq_len, hdr, copy_seq, mtp_copy, !prefix_slice && slot_id == 0u,
		kv_type_k_, kv_type_v_, is_portable_pure_kv(), expected_state_fmt, &hdr_bytes,
		prefix_slice, owned_delta_s);
	if (vrc != 0)
		return vrc;
	if (geom_.experts_only) {
		if (skip_kv_blocks > 0u)
			return -EINVAL;
		reset_slot(slot_id, adapter);
		return 0;
	}

	if (skip_kv_blocks > 0u) {
		if (!has_paged_kv_ || skip_kv_blocks > kv_pool_.slot_num_blocks(slot_id))
			return -EINVAL;
		if (static_cast<uint64_t>(skip_kv_blocks) * kKvBlockSize > copy_seq)
			return -EINVAL;
	}

	const uint32_t nkvh        = geom_.n_kv_heads;
	const size_t   kv_stride16 = static_cast<size_t>(nkvh) * geom_.head_dim;
	const uint32_t start_tok   = skip_kv_blocks * kKvBlockSize;

	const bool convert_s = (cached_state_format_ != live_state_format_);
	size_t     stage_s_total = 0u;

	/* Dry-run payload walk to verify exact required byte length BEFORE any mutation. */
	{
		size_t off = hdr_bytes;
		auto advance = [&](size_t n) -> bool {
			if (n > snap.payload.size() - off)
				return false;
			off += n;
			return true;
		};
		for (size_t i = 0u; i < geom_.layers.size(); i++) {
			const auto &ld = geom_.layers[i];
			if (layer_kind_has_kv(ld.kind)) {
				if (ld.kv_source_layer < 0) {
					const uint32_t l_nkvh = desc_nkvh(geom_, ld);
					const uint32_t l_hd = desc_hd(geom_, ld);
					const size_t l_krb = kv_row_bytes(kv_type_k_, l_hd);
					const size_t l_vrb =
						geom_.latent_kv ? 0u
								: kv_row_bytes(kv_type_v_, l_hd);
					const uint32_t rblks = layer_swa_ring_blocks(i);
					const uint32_t n_keep =
						(rblks > 0u && ld.sliding_window > 0u)
							? std::min(hdr.seq_len, ld.sliding_window)
							: hdr.seq_len;
					const size_t stored_k =
						static_cast<size_t>(n_keep) * l_nkvh * l_krb;
					const size_t stored_v =
						static_cast<size_t>(n_keep) * l_nkvh * l_vrb;
					if (!advance(stored_k) || !advance(stored_v))
						return -EINVAL;
				}
				if (ld.has_qsa && geom_.indexer_head_dim > 0u && hdr.seq_len > 0u) {
					const size_t stored_idx = static_cast<size_t>(hdr.seq_len) *
								  geom_.indexer_head_dim * sizeof(float);
					if (!advance(stored_idx))
						return -EINVAL;
				}
				if (ld.dsa_idx_dim > 0u && !advance(static_cast<size_t>(hdr.seq_len) * 2u * ld.dsa_idx_dim * sizeof(float)))
					return -EINVAL;
			} else {
				const size_t cached_s_b = recurrent_state_bytes(cached_state_format_, ld.s_elems);
				if (!advance(ld.conv_bytes) || !advance(cached_s_b))
					return -EINVAL;
				if (convert_s && ld.s_elems > 0u)
					stage_s_total += recurrent_state_bytes(live_state_format_, ld.s_elems);
			}
			if (ld.ple_conv_bytes > 0u && !advance(ld.ple_conv_bytes))
				return -EINVAL;
		}
		if (!prefix_slice && geom_.has_mtp && hdr.mtp_seq_len > 0u) {
			const size_t stored_kv = static_cast<size_t>(hdr.mtp_seq_len) * kv_stride16 * sizeof(uint16_t);
			if (!advance(stored_kv) || (!geom_.latent_kv && !advance(stored_kv)))
				return -EINVAL;
			if (geom_.mtp_dsa_idx_dim > 0u &&
			    !advance(static_cast<size_t>(hdr.mtp_seq_len) * 2u * geom_.mtp_dsa_idx_dim * sizeof(float)))
				return -EINVAL;
		}
	}

	/* Atomically prepare [skip_kv_blocks .. need_blks) BEFORE mutating non-KV state. */
	if (has_paged_kv_) {
		int erc = kv_pool_.prepare_restore_blocks(slot_id, skip_kv_blocks, copy_seq);
		if (erc != 0)
			return erc;
	}

	adapter.reset_slot_non_kv(slot_id, /*do_sync=*/false);

	StateTransferBatch batch{};
	batch.is_read     = false;
	batch.n_kv_heads  = nkvh;
	batch.k_row_bytes = k_row_bytes_;
	batch.v_row_bytes = v_row_bytes_;

	const uint32_t b_end = KvBlockPool::blocks_for_tokens(copy_seq);
	if (has_paged_kv_ && copy_seq > start_tok) {
		batch.phys_blocks.reserve(b_end - skip_kv_blocks);
		for (uint32_t b = skip_kv_blocks; b < b_end; b++) {
			if (!kv_pool_.is_block_writable(slot_id, b))
				return -EINVAL;
			const uint32_t phys = kv_pool_.lookup_block(slot_id, b);
			if (phys == kInvalidKvBlock)
				return -EINVAL;
			batch.phys_blocks.push_back(phys);
		}
	}

	std::vector<uint8_t> stage_s_buf(stage_s_total);
	size_t               stage_s_off = 0u;
	size_t               off         = hdr_bytes;
	/* Payload is read-only when batch.is_read == false; adapters never mutate host pointers on write. */
	uint8_t *pay = const_cast<uint8_t *>(snap.payload.data());

	for (size_t i = 0u; i < geom_.layers.size(); i++) {
		const auto &ld = geom_.layers[i];
		if (layer_kind_has_kv(ld.kind)) {
			if (ld.kv_source_layer < 0) {
				const uint32_t l_nkvh = desc_nkvh(geom_, ld);
				const uint32_t l_hd = desc_hd(geom_, ld);
				const size_t l_krb = kv_row_bytes(kv_type_k_, l_hd);
				const size_t l_vrb =
					geom_.latent_kv ? 0u : kv_row_bytes(kv_type_v_, l_hd);
				const uint32_t rblks = layer_swa_ring_blocks(i);
				const bool is_ring = (rblks > 0u && ld.sliding_window > 0u);
				const uint32_t n_keep =
					is_ring ? std::min(hdr.seq_len, ld.sliding_window)
						: hdr.seq_len;
				const size_t stored_k =
					static_cast<size_t>(n_keep) * l_nkvh * l_krb;
				const size_t stored_v =
					static_cast<size_t>(n_keep) * l_nkvh * l_vrb;
				uint8_t *src_k = pay + off;
				off += stored_k;
				uint8_t *src_v = pay + off;
				off += stored_v;

				if (is_ring) {
					if (n_keep > 0u) {
						const uint32_t p_start = copy_seq - n_keep;
						const uint32_t b_start = p_start >> kKvBlockShift;
						const uint32_t b_count =
							KvBlockPool::blocks_for_tokens(copy_seq) -
							b_start;
						StateTransferOp kv_op{};
						kv_op.kind = StateTransferKind::KvRange;
						kv_op.layer_idx = static_cast<uint32_t>(i);
						kv_op.slot_id = slot_id;
						kv_op.pos_start = p_start;
						kv_op.n_tokens = n_keep;
						kv_op.block_start = b_start;
						kv_op.block_count = b_count;
						kv_op.phys_offset = 0u;
						kv_op.whole_blocks = true;
						kv_op.is_swa_ring = true;
						kv_op.ring_blocks = rblks;
						kv_op.n_kv_heads = l_nkvh;
						kv_op.k_row_bytes = l_krb;
						kv_op.v_row_bytes = l_vrb;
						kv_op.host_k = src_k;
						kv_op.host_v = src_v;
						batch.ops.push_back(kv_op);
					}
				} else if (copy_seq > start_tok) {
					StateTransferOp kv_op{};
					kv_op.kind = StateTransferKind::KvRange;
					kv_op.layer_idx = static_cast<uint32_t>(i);
					kv_op.slot_id = slot_id;
					kv_op.pos_start = start_tok;
					kv_op.n_tokens = copy_seq - start_tok;
					kv_op.block_start = skip_kv_blocks;
					kv_op.block_count = b_end - skip_kv_blocks;
					kv_op.phys_offset = 0u;
					kv_op.whole_blocks = true;
					kv_op.n_kv_heads = l_nkvh;
					kv_op.k_row_bytes = l_krb;
					kv_op.v_row_bytes = l_vrb;
					kv_op.host_k = src_k + static_cast<size_t>(start_tok) *
					                               l_nkvh * l_krb;
					kv_op.host_v = src_v + static_cast<size_t>(start_tok) *
					                               l_nkvh * l_vrb;
					batch.ops.push_back(kv_op);
				}
			}
			if (ld.has_qsa && geom_.indexer_head_dim > 0u && hdr.seq_len > 0u) {
				const size_t stored_idx = static_cast<size_t>(hdr.seq_len) *
							  geom_.indexer_head_dim * sizeof(float);
				const size_t copy_idx   = static_cast<size_t>(copy_seq) *
							  geom_.indexer_head_dim * sizeof(float);
				if (copy_idx > 0u) {
					StateTransferOp qop{};
					qop.kind      = StateTransferKind::AuxSlice;
					qop.aux_kind  = StateAuxKind::QsaIdxK;
					qop.layer_idx = static_cast<uint32_t>(i);
					qop.slot_id   = slot_id;
					qop.bytes     = copy_idx;
					qop.host_ptr  = pay + off;
					batch.ops.push_back(qop);
				}
				off += stored_idx;
				if (ld.qsa_kpool > 0u && copy_seq >= ld.qsa_kpool) {
					StateTransferOp rop{};
					rop.kind       = StateTransferKind::QsaRepool;
					rop.layer_idx  = static_cast<uint32_t>(i);
					rop.slot_id    = slot_id;
					rop.pool_start = 0u;
					rop.pool_end   = copy_seq / ld.qsa_kpool;
					batch.ops.push_back(rop);
				}
			}
			if (ld.dsa_idx_dim > 0u) {
				const size_t row_bytes   = static_cast<size_t>(2u) * ld.dsa_idx_dim * sizeof(float);
				const size_t stored_dsa  = static_cast<size_t>(hdr.seq_len) * row_bytes;
				const size_t copy_dsa    = static_cast<size_t>(copy_seq) * row_bytes;
				if (copy_dsa > 0u) {
					StateTransferOp dop{};
					dop.kind      = StateTransferKind::AuxSlice;
					dop.aux_kind  = StateAuxKind::DsaIdx;
					dop.layer_idx = static_cast<uint32_t>(i);
					dop.slot_id   = slot_id;
					dop.bytes     = copy_dsa;
					dop.host_ptr  = pay + off;
					batch.ops.push_back(dop);
				}
				off += stored_dsa;
			}
		} else {
			if (ld.conv_bytes > 0u) {
				StateTransferOp cop{};
				cop.kind      = StateTransferKind::AuxSlice;
				cop.aux_kind  = StateAuxKind::ConvState;
				cop.layer_idx = static_cast<uint32_t>(i);
				cop.slot_id   = slot_id;
				cop.bytes     = ld.conv_bytes;
				cop.host_ptr  = pay + off;
				batch.ops.push_back(cop);
				off += ld.conv_bytes;
			}
			if (ld.s_elems > 0u) {
				const size_t live_s_b   = recurrent_state_bytes(live_state_format_, ld.s_elems);
				const size_t cached_s_b = recurrent_state_bytes(cached_state_format_, ld.s_elems);
				StateTransferOp sop{};
				sop.kind      = StateTransferKind::AuxSlice;
				sop.aux_kind  = StateAuxKind::DeltaS;
				sop.layer_idx = static_cast<uint32_t>(i);
				sop.slot_id   = slot_id;
				sop.bytes     = live_s_b;
				if (convert_s) {
					uint8_t *dst_stage = stage_s_buf.data() + stage_s_off;
					convert_recurrent_state(cached_state_format_,
								pay + off,
								live_state_format_,
								dst_stage,
								ld.s_elems);
					sop.host_ptr = dst_stage;
					stage_s_off += live_s_b;
				} else {
					sop.host_ptr = pay + off;
				}
				batch.ops.push_back(sop);
				off += cached_s_b;
			}
		}
		if (ld.ple_conv_bytes > 0u) {
			StateTransferOp pop{};
			pop.kind      = StateTransferKind::AuxSlice;
			pop.aux_kind  = StateAuxKind::PleConv;
			pop.layer_idx = static_cast<uint32_t>(i);
			pop.slot_id   = slot_id;
			pop.bytes     = ld.ple_conv_bytes;
			pop.host_ptr  = pay + off;
			batch.ops.push_back(pop);
			off += ld.ple_conv_bytes;
		}
	}

	if (!prefix_slice && geom_.has_mtp && hdr.mtp_seq_len > 0u) {
		const uint32_t eff_mtp_copy = (slot_id == 0u) ? mtp_copy : 0u;
		const size_t   stored_kv    = static_cast<size_t>(hdr.mtp_seq_len) * kv_stride16 * sizeof(uint16_t);
		const size_t   copy_kv      = static_cast<size_t>(eff_mtp_copy) * kv_stride16 * sizeof(uint16_t);
		if (copy_kv > 0u) {
			StateTransferOp mk{};
			mk.kind     = StateTransferKind::AuxSlice;
			mk.aux_kind = StateAuxKind::MtpK;
			mk.slot_id  = 0u;
			mk.bytes    = copy_kv;
			mk.host_ptr = pay + off;
			batch.ops.push_back(mk);
		}
		off += stored_kv;
		if (!geom_.latent_kv) { /* a latent MTP cache has no V plane */
			if (copy_kv > 0u) {
				StateTransferOp mv{};
				mv.kind     = StateTransferKind::AuxSlice;
				mv.aux_kind = StateAuxKind::MtpV;
				mv.slot_id  = 0u;
				mv.bytes    = copy_kv;
				mv.host_ptr = pay + off;
				batch.ops.push_back(mv);
			}
			off += stored_kv;
		}
		if (geom_.mtp_dsa_idx_dim > 0u) {
			const size_t row_bytes  = static_cast<size_t>(2u) * geom_.mtp_dsa_idx_dim * sizeof(float);
			const size_t stored_dsa = static_cast<size_t>(hdr.mtp_seq_len) * row_bytes;
			const size_t copy_dsa   = static_cast<size_t>(eff_mtp_copy) * row_bytes;
			if (copy_dsa > 0u) {
				StateTransferOp md{};
				md.kind     = StateTransferKind::AuxSlice;
				md.aux_kind = StateAuxKind::MtpDsaIdx;
				md.slot_id  = 0u;
				md.bytes    = copy_dsa;
				md.host_ptr = pay + off;
				batch.ops.push_back(md);
			}
			off += stored_dsa;
		}
	}

	int rc = adapter.transfer_batch(batch);
	if (rc != 0)
		return rc;

	if (geom_.has_ple && !snap.ple_tail_tokens.empty())
		adapter.restore_ple_history(slot_id, copy_seq, snap.ple_tail_tokens);

	return 0;
}

} /* namespace cinder */
