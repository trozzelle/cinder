/*
 * Cinder: engine/kv_types.h
 *
 * Pure zero-GPU paged KV cache enums, geometry/block sizing math, TurboQuant
 * codebook constants, and pool configuration/statistics structs shared across
 * options, memory geometry, fit planning, and backend KV block pools.
 */
#ifndef CINDER_ENGINE_KV_TYPES_H
#define CINDER_ENGINE_KV_TYPES_H

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace cinder {

inline constexpr uint32_t kKvBlockSize    = 16u;
inline constexpr uint32_t kKvBlockShift   = 4u;
inline constexpr uint32_t kInvalidKvBlock = 0xFFFFFFFFu;
inline constexpr uint64_t kKvHashSeed     = 0x9E3779B97F4A7C15ULL;

enum class KvCacheType : uint8_t {
	F16     = 0,
	Q8_0    = 1,
	Q4_0    = 2,
	BF16    = 3,
	F8_E4M3 = 4,
	TQ4     = 5,
	TQ3     = 6,
};

inline const char *kv_cache_type_name(KvCacheType t)
{
	switch (t) {
	case KvCacheType::F16:     return "f16";
	case KvCacheType::Q8_0:    return "q8_0";
	case KvCacheType::Q4_0:    return "q4_0";
	case KvCacheType::BF16:    return "bf16";
	case KvCacheType::F8_E4M3: return "f8_e4m3";
	case KvCacheType::TQ4:     return "tq4";
	case KvCacheType::TQ3:     return "tq3";
	}
	return "unknown";
}

inline bool kv_type_is_valid(KvCacheType t)
{
	switch (t) {
	case KvCacheType::F16:
	case KvCacheType::Q8_0:
	case KvCacheType::Q4_0:
	case KvCacheType::BF16:
	case KvCacheType::F8_E4M3:
	case KvCacheType::TQ4:
	case KvCacheType::TQ3:
		return true;
	}
	return false;
}

inline bool kv_type_is_rotated(KvCacheType t)
{
	return t == KvCacheType::TQ4 || t == KvCacheType::TQ3;
}

inline bool kv_type_uses_group32(KvCacheType t)
{
	return t == KvCacheType::Q8_0 || t == KvCacheType::Q4_0 ||
	       t == KvCacheType::TQ4 || t == KvCacheType::TQ3;
}

inline bool kv_type_valid_for_head_dim(KvCacheType t, uint32_t head_dim)
{
	if (head_dim == 0u)
		return false;
	switch (t) {
	case KvCacheType::F16:
	case KvCacheType::BF16:
	case KvCacheType::F8_E4M3:
		return true;
	case KvCacheType::Q8_0:
	case KvCacheType::Q4_0:
	case KvCacheType::TQ4:
	case KvCacheType::TQ3:
		return (head_dim % 32u) == 0u;
	}
	return false;
}

inline size_t kv_row_bytes(KvCacheType t, uint32_t head_dim)
{
	switch (t) {
	case KvCacheType::F16:
	case KvCacheType::BF16:
		return static_cast<size_t>(head_dim) * sizeof(uint16_t);
	case KvCacheType::F8_E4M3:
		return static_cast<size_t>(head_dim);
	case KvCacheType::Q8_0:
		return (static_cast<size_t>(head_dim) / 32u) * 34u;
	case KvCacheType::Q4_0:
	case KvCacheType::TQ4:
		return (static_cast<size_t>(head_dim) / 32u) * 18u;
	case KvCacheType::TQ3:
		return (static_cast<size_t>(head_dim) / 32u) * 14u;
	}
	return 0u;
}

/* Live & cached snapshot storage formats for DeltaNet / KDA recurrent state S. */
enum class RecurrentStateFormat : uint8_t {
	Fp32 = 0,
	Bf16 = 1,
	Q8_0 = 2,
};

inline const char *recurrent_state_format_name(RecurrentStateFormat fmt)
{
	switch (fmt) {
	case RecurrentStateFormat::Fp32: return "fp32";
	case RecurrentStateFormat::Bf16: return "bf16";
	case RecurrentStateFormat::Q8_0: return "q8_0";
	}
	return "unknown";
}

inline bool recurrent_state_format_is_valid_live(RecurrentStateFormat fmt)
{
	return fmt == RecurrentStateFormat::Fp32 || fmt == RecurrentStateFormat::Bf16;
}

inline bool recurrent_state_format_is_valid_cached(RecurrentStateFormat fmt)
{
	return fmt == RecurrentStateFormat::Fp32 ||
	       fmt == RecurrentStateFormat::Bf16 ||
	       fmt == RecurrentStateFormat::Q8_0;
}

inline bool recurrent_state_valid_for_elems(RecurrentStateFormat fmt, size_t elems)
{
	if (elems == 0u)
		return false;
	if (fmt == RecurrentStateFormat::Q8_0)
		return (elems % 32u) == 0u;
	return recurrent_state_format_is_valid_cached(fmt);
}

inline size_t recurrent_state_bytes(RecurrentStateFormat fmt, size_t elems)
{
	switch (fmt) {
	case RecurrentStateFormat::Fp32: return elems * sizeof(float);
	case RecurrentStateFormat::Bf16: return elems * sizeof(uint16_t);
	case RecurrentStateFormat::Q8_0: return (elems / 32u) * 34u;
	}
	return 0u;
}

/* TurboQuant block-32 randomized Walsh-Hadamard sign mask & unit-Gaussian Lloyd-Max codebooks. */
inline constexpr uint32_t kTq32SignMask = 0x6A09E667u;
inline constexpr float    kTq32InvSqrt  = 0.17677669529663689f; /* 1 / sqrt(32) */

inline constexpr float kTq4Centroids[16] = {
	-2.7326f, -2.0690f, -1.6180f, -1.2562f,
	-0.9424f, -0.6568f, -0.3881f, -0.1284f,
	+0.1284f, +0.3881f, +0.6568f, +0.9424f,
	+1.2562f, +1.6180f, +2.0690f, +2.7326f,
};

inline constexpr float kTq3Centroids[8] = {
	-2.1519f, -1.3439f, -0.7560f, -0.2451f,
	+0.2451f, +0.7560f, +1.3439f, +2.1519f,
};

/* Byte offset into head-major paged KV pool [num_blocks, n_kv_heads, kKvBlockSize, row_bytes]. */
inline uint64_t kv_pool_row_offset(uint32_t phys_blk,
				   uint32_t kvh,
				   uint32_t off_in_blk,
				   uint32_t n_kv_heads,
				   size_t row_bytes)
{
	return ((static_cast<uint64_t>(phys_blk) * static_cast<uint64_t>(n_kv_heads) +
		 static_cast<uint64_t>(kvh)) *
			static_cast<uint64_t>(kKvBlockSize) +
		static_cast<uint64_t>(off_in_blk)) *
	       static_cast<uint64_t>(row_bytes);
}

inline uint32_t kv_blocks_for_tokens(uint32_t n_tokens)
{
	if (n_tokens == 0u)
		return 0u;
	return static_cast<uint32_t>(
		(static_cast<uint64_t>(n_tokens) + kKvBlockSize - 1ull) >> kKvBlockShift);
}

inline uint32_t kv_default_pool_blocks(uint32_t max_slots,
				       uint32_t max_seq_len,
				       uint32_t kv_pool_tokens)
{
	if (kv_pool_tokens > 0u)
		return std::max<uint32_t>(1u, kv_blocks_for_tokens(kv_pool_tokens));
	const uint64_t total = static_cast<uint64_t>(max_slots) * kv_blocks_for_tokens(max_seq_len);
	if (total == 0u)
		return 1u;
	if (total > 0xFFFFFFFFull)
		return 0u;
	return static_cast<uint32_t>(total);
}

inline uint32_t kv_swa_ring_blocks_for(uint32_t sliding_window,
				       uint32_t max_seq_len,
				       uint32_t max_chunk_tokens)
{
	if (sliding_window == 0u || max_seq_len == 0u)
		return 0u;
	const uint32_t max_blocks = kv_blocks_for_tokens(max_seq_len);
	const uint64_t chunk      = (max_chunk_tokens > 0u) ? max_chunk_tokens : 1ull;
	const uint64_t span       = static_cast<uint64_t>(sliding_window) + chunk - 1ull;
	const uint64_t need       = (span + kKvBlockSize - 1ull) / kKvBlockSize + 1ull;
	return static_cast<uint32_t>(std::min<uint64_t>(need, max_blocks));
}

struct KvPoolConfig {
	uint32_t             max_seq_len         = 0u;
	uint32_t             max_slots           = 1u;
	uint32_t kv_pool_tokens =
		0u; /* initial pool size (0 = max_slots * ceil(max_seq_len / kKvBlockSize) blocks) */
	KvCacheType          kv_type_k           = KvCacheType::F16;
	KvCacheType          kv_type_v           = KvCacheType::F16;
	RecurrentStateFormat live_state_format   = RecurrentStateFormat::Fp32;
	RecurrentStateFormat cached_state_format = RecurrentStateFormat::Fp32;
	uint32_t prefill_chunk = 128u; /* Max tokens per prefill forward call (sizes SWA rings) */
	uint32_t kv_pool_max_tokens = 0u; /* 0 = fixed pool (no dynamic growth) */
};

struct KvPoolStats {
	uint32_t    block_size        = kKvBlockSize;
	uint32_t    total_blocks      = 0u;
	uint32_t    initial_blocks    = 0u;
	uint32_t    max_blocks        = 0u;
	uint32_t    used_blocks       = 0u; /* refcount >= 1 */
	uint32_t    warm_blocks       = 0u; /* refcount == 0, hashed & reclaimable */
	uint32_t    free_blocks       = 0u; /* refcount == 0, unhashed */
	uint64_t    shared_block_hits = 0u;
	uint64_t    block_evictions   = 0u;
	uint64_t    grow_count        = 0u;
	KvCacheType kv_type_k         = KvCacheType::F16;
	KvCacheType kv_type_v         = KvCacheType::F16;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_KV_TYPES_H */
