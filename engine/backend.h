/*
 * Cinder Stage 2b.1 / 2b.2: engine/backend.h
 *
 * Symmetric ComputeBackend interface implemented identically by:
 *   - CpuRefBackend  (FP32 offline reference oracle)
 *   - MetalBackend   (Apple Silicon Metal 4 over libmacrdna_metal.dylib)
 *   - HipBackend     (AMD R9700 gfx1201 via dlopen libamdhip64.dylib)
 */
#ifndef CINDER_ENGINE_BACKEND_H
#define CINDER_ENGINE_BACKEND_H

#include <macrdna/metal.h>
#include <macrdna/metal_hip.h>
#include "kv_block_pool.h"
#include "lora.h"
#include "model_config.h"
#include "model_store.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace cinder {

namespace scope {
struct ScopePlan;
struct ScopeStepCapture;
} /* namespace scope */

enum class BackendKind : uint32_t {
	Cpu   = 0,
	Metal = 1,
	Hip   = 2,
	Cuda  = 3,
};

inline constexpr uint32_t kMaxBatchSlots = 16u;
static_assert(kMaxBatchSlots <= 32u, "slot bitmask fits in uint32_t");

/*
 * Per-token descriptor for Stage 2b.3b continuous-batching decode forward passes.
 * Each item selects an independent state slot [0, max_slots) and sequence position.
 */
struct BatchItem {
	uint32_t slot_id = 0u;
	uint32_t pos     = 0u;
};

/* Maximum total tokens across all slots in one multi-slot speculative verify batch. */
inline constexpr uint32_t kMaxVerifyBatchItems = 256u;

/* True when all trunk layers support multi-token-per-slot batched speculative verify. */
inline bool model_supports_verify_batched(const ModelConfig &cfg)
{
	if (cfg.is_bidirectional() || cfg.has_ple() || cfg.is_glm5() || cfg.is_inkling2())
		return false;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) != LayerKind::FullAttention)
			return false;
		if (cfg.qsa_compress_ratio(l) > 0u && cfg.indexer_head_dim > 0u)
			return false;
	}
	return true;
}

/*
 * Validate BatchItem[0..n_items) for multi-slot speculative verify:
 *   - n_items <= kMaxVerifyBatchItems
 *   - each slot_id < max_slots and pos < max_seq_len
 *   - all items sharing a slot_id form ONE contiguous run with strictly consecutive
 *     ascending positions (pos0, pos0 + 1, ..., pos0 + k).
 * Returns 0 on success or -EINVAL otherwise.
 */
inline int validate_verify_batch_items(const BatchItem *items,
				       uint32_t n_items,
				       uint32_t max_slots,
				       uint32_t max_seq_len,
				       bool *out_has_repeated_slots = nullptr)
{
	if (out_has_repeated_slots)
		*out_has_repeated_slots = false;
	if (n_items == 0u)
		return 0;
	if (!items || max_slots == 0u || max_seq_len == 0u || n_items > kMaxVerifyBatchItems)
		return -EINVAL;
	uint64_t closed_mask = 0u;
	bool     repeated    = false;
	for (uint32_t i = 0u; i < n_items; i++) {
		const uint32_t sid = items[i].slot_id;
		const uint32_t pos = items[i].pos;
		if (sid >= max_slots || pos >= max_seq_len)
			return -EINVAL;
		if (i > 0u) {
			if (sid == items[i - 1u].slot_id) {
				if (pos != items[i - 1u].pos + 1u)
					return -EINVAL;
				repeated = true;
			} else {
				const uint32_t prev_sid = items[i - 1u].slot_id;
				if (prev_sid < 64u)
					closed_mask |= (uint64_t{1} << prev_sid);
				if (sid < 64u) {
					if ((closed_mask & (uint64_t{1} << sid)) != 0u)
						return -EINVAL;
				} else {
					for (uint32_t j = 0u; j < i; j++) {
						if (items[j].slot_id == sid)
							return -EINVAL;
					}
				}
			}
		}
	}
	if (out_has_repeated_slots)
		*out_has_repeated_slots = repeated;
	return 0;
}

/*
 * Maximum per-slot contiguous run length across items[0..n_items).
 * Assumes items has already passed validate_verify_batch_items() (or
 * validate_batch_items()), where all entries sharing a slot_id are contiguous.
 */
inline uint32_t verify_batch_max_slot_run(const BatchItem *items, uint32_t n_items)
{
	if (!items || n_items == 0u)
		return 0u;
	uint32_t max_run = 1u;
	uint32_t cur_run = 1u;
	for (uint32_t i = 1u; i < n_items; i++) {
		if (items[i].slot_id == items[i - 1u].slot_id) {
			cur_run++;
			if (cur_run > max_run)
				max_run = cur_run;
		} else {
			cur_run = 1u;
		}
	}
	return max_run;
}

/*
 * Validate a BatchItem[0..n_items) span against active slot capacity and context length.
 * When require_unique_slots is true (required for all batched forward/decode ops to
 * prevent concurrent GPU RMW races), duplicate slot_ids are rejected with -EINVAL.
 * Callers should treat n_items == 0u as a valid no-op returning 0 before calling this.
 */
inline int validate_batch_items(const BatchItem *items,
				uint32_t n_items,
				uint32_t max_slots,
				uint32_t max_seq_len,
				bool require_unique_slots)
{
	if (n_items == 0u)
		return 0;
	if (!items || max_slots == 0u || max_slots > kMaxBatchSlots || max_seq_len == 0u)
		return -EINVAL;
	if (require_unique_slots && n_items > max_slots)
		return -EINVAL;
	uint32_t seen_mask = 0u;
	for (uint32_t i = 0u; i < n_items; i++) {
		const uint32_t sid = items[i].slot_id;
		if (sid >= max_slots)
			return -EINVAL;
		if (items[i].pos >= max_seq_len)
			return -EINVAL;
		if (require_unique_slots) {
			const uint32_t bit = 1u << sid;
			if ((seen_mask & bit) != 0u)
				return -EINVAL;
			seen_mask |= bit;
		}
	}
	return 0;
}

/*
 * Shared binary header written at the start of StateSnapshot::payload across
 * CpuRefBackend, MetalBackend, and HipBackend (v2: Stage 2b.4 KV quant types;
 * v3: optional 8-byte StateSnapshotHeaderV3Ext for compressed recurrent state).
 */
struct StateSnapshotHeader {
	uint32_t magic;
	uint32_t version;
	uint32_t layer_start;
	uint32_t layer_end;
	uint32_t seq_len;
	uint32_t mtp_seq_len;
	uint32_t has_mtp;
	uint32_t experts_only;
	uint32_t kv_type_k;
	uint32_t kv_type_v;
};
static_assert(sizeof(StateSnapshotHeader) == 40u, "StateSnapshotHeader v2 must be 40 bytes");

struct StateSnapshotHeaderV3Ext {
	uint32_t state_format;
	uint32_t reserved;
};
static_assert(sizeof(StateSnapshotHeaderV3Ext) == 8u, "StateSnapshotHeaderV3Ext must be 8 bytes");
inline constexpr uint32_t kSnapMagicCpu   = 0x43534E50u; /* "CSNP" */
inline constexpr uint32_t kSnapMagicMetal = 0x4D534E50u; /* "MSNP" */
inline constexpr uint32_t kSnapMagicHip   = 0x48534E50u; /* "HSNP" */
inline constexpr uint32_t kSnapMagicCuda  = 0x43554441u; /* "CUDA" */

/*
 * Host-RAM serialized snapshot of a backend's owned KV cache + recurrent
 * (DeltaNet / PLE / QSA / MTP) state at an exact token sequence length.
 */
struct StateSnapshot {
	uint32_t             seq_len     = 0u;
	uint32_t             mtp_seq_len = 0u;
	std::vector<uint8_t> payload;
	std::vector<int32_t> ple_tail_tokens;
	/* Boundary trunk hidden state h[seq_len - 1] (wire format) for native/standalone MTP */
	std::vector<uint8_t> mtp_boundary_h;
	/* Scalar MRoPE decode offset (rope_pos = max(0, kv_pos + mrope_delta)) for VLMs. */
	int32_t              mrope_delta = 0;

	bool   empty() const { return payload.empty(); }
	size_t byte_size() const
	{
		return payload.size() +
		       ple_tail_tokens.size() * sizeof(int32_t) +
		       mtp_boundary_h.size();
	}
};

/*
 * Validate StateSnapshotHeader identity and compute exact (copy_seq, mtp_copy)
 * lengths across CpuRefBackend, MetalBackend, and HipBackend.
 * Returns 0 on success (with hdr/copy_seq/mtp_copy populated), or -EINVAL.
 */
inline int validate_state_snapshot_header(
	const StateSnapshot &snap, uint32_t expected_magic, uint32_t layer_start,
	uint32_t layer_end, bool has_mtp, bool experts_only, bool has_owned_recurrent,
	uint32_t max_seq_len, uint32_t restore_seq_len, StateSnapshotHeader &hdr_out,
	uint32_t &copy_seq_out, uint32_t &mtp_copy_out, bool restore_mtp = true,
	KvCacheType expected_kv_k = KvCacheType::F16, KvCacheType expected_kv_v = KvCacheType::F16,
	bool allow_portable_kv = false,
	RecurrentStateFormat expected_state_fmt = RecurrentStateFormat::Fp32,
	size_t *header_bytes_out = nullptr, bool allow_prefix_slice = false,
	bool prefix_slice_has_delta_s = true)
{
	copy_seq_out = 0u;
	mtp_copy_out = 0u;
	if (header_bytes_out)
		*header_bytes_out = 0u;
	if (snap.payload.size() < sizeof(StateSnapshotHeader))
		return -EINVAL;

	StateSnapshotHeader hdr{};
	std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
	const bool any_known_magic = (hdr.magic == kSnapMagicCpu || hdr.magic == kSnapMagicMetal ||
	                              hdr.magic == kSnapMagicHip || hdr.magic == kSnapMagicCuda);
	const bool portable_magic =
		(allow_prefix_slice || (allow_portable_kv && !has_owned_recurrent && !has_mtp)) &&
		!experts_only && any_known_magic;
	const bool layer_range_ok =
		allow_prefix_slice ? (layer_start == 0u && hdr.layer_start == 0u &&
	                              layer_end <= hdr.layer_end && !experts_only)
				   : (hdr.layer_start == layer_start && hdr.layer_end == layer_end);
	const bool mtp_ok = allow_prefix_slice ? !has_mtp : (hdr.has_mtp == (has_mtp ? 1u : 0u));
	if ((hdr.magic != expected_magic && !portable_magic) || !layer_range_ok || !mtp_ok ||
	    hdr.experts_only != (experts_only ? 1u : 0u) ||
	    hdr.kv_type_k != static_cast<uint32_t>(expected_kv_k) ||
	    hdr.kv_type_v != static_cast<uint32_t>(expected_kv_v))
		return -EINVAL;

	size_t hdr_bytes = sizeof(StateSnapshotHeader);
	if (hdr.version == 2u) {
		if ((!allow_prefix_slice || prefix_slice_has_delta_s) &&
		    expected_state_fmt != RecurrentStateFormat::Fp32)
			return -EINVAL;
	} else if (hdr.version == 3u) {
		if (!header_bytes_out)
			return -EINVAL;
		if (!allow_prefix_slice &&
		    (!has_owned_recurrent || expected_state_fmt == RecurrentStateFormat::Fp32))
			return -EINVAL;
		hdr_bytes = sizeof(StateSnapshotHeader) + sizeof(StateSnapshotHeaderV3Ext);
		if (snap.payload.size() < hdr_bytes)
			return -EINVAL;
		StateSnapshotHeaderV3Ext ext{};
		std::memcpy(&ext, snap.payload.data() + sizeof(StateSnapshotHeader), sizeof(ext));
		if (ext.reserved != 0u)
			return -EINVAL;
		if (!allow_prefix_slice || prefix_slice_has_delta_s) {
			if (expected_state_fmt == RecurrentStateFormat::Fp32 ||
			    ext.state_format != static_cast<uint32_t>(expected_state_fmt))
				return -EINVAL;
		} else {
			const auto sf = static_cast<RecurrentStateFormat>(ext.state_format);
			if (!recurrent_state_format_is_valid_cached(sf) ||
			    sf == RecurrentStateFormat::Fp32)
				return -EINVAL;
		}
	} else {
		return -EINVAL;
	}

	hdr_out = hdr;
	if (header_bytes_out)
		*header_bytes_out = hdr_bytes;
	if (experts_only)
		return 0;
	uint32_t copy_seq = 0u;
	uint32_t mtp_copy = 0u;
	if (hdr.seq_len > 0u) {
		if (restore_seq_len > hdr.seq_len)
			return -EINVAL;
		copy_seq = (restore_seq_len > 0u) ? restore_seq_len : hdr.seq_len;
		if (copy_seq < hdr.seq_len && has_owned_recurrent)
			return -EINVAL;
		if (has_mtp && restore_mtp && hdr.mtp_seq_len > 0u)
			mtp_copy = std::min(hdr.mtp_seq_len, copy_seq > 0u ? (copy_seq - 1u) : 0u);
	} else if (has_mtp && restore_mtp && hdr.mtp_seq_len > 0u) {
		const uint32_t want_mtp = (restore_seq_len > 0u) ? (restore_seq_len - 1u) : hdr.mtp_seq_len;
		if (want_mtp > hdr.mtp_seq_len)
			return -EINVAL;
		mtp_copy = want_mtp;
	} else if (restore_seq_len > 0u) {
		return -EINVAL;
	}

	if (copy_seq > max_seq_len || mtp_copy > max_seq_len)
		return -EINVAL;

	copy_seq_out = copy_seq;
	mtp_copy_out = mtp_copy;
	return 0;
}

/*
 * Materialize a TensorView through an optional ModelStore into `scratch`,
 * or return the raw view bytes directly when `store` is null.
 */
inline int materialize_tensor_view(const ModelStore *store,
				   const TensorView &tv,
				   std::vector<uint8_t> &scratch,
				   const uint8_t **out_ptr,
				   size_t *out_bytes)
{
	if (!out_ptr || !out_bytes)
		return -EINVAL;
	*out_ptr   = tv.data;
	*out_bytes = tv.nbytes;
	if (store)
		return store->materialize_tensor(tv, scratch, out_ptr, out_bytes, nullptr);
	return 0;
}

/*
 * Hardware GEMM path selection for token-batched matmuls.
 *   Auto   - backend picks the fastest supported path per shape.
 *   Scalar - existing vectorized GEMV / scalar kernels only.
 *   Wmma   - tiled matrix-core path (simdgroup_matrix / v_wmma).
 *   Mpp    - Metal 4 MetalPerformancePrimitives matmul2d (Neural Accelerators).
 */
enum class MatmulPath : uint32_t {
	Auto   = 0,
	Scalar = 1,
	Wmma   = 2,
	Mpp    = 3,
};

/*
 * HeadScreen (exact 2-stage LM-head pruning) policy:
 *   Auto - build the index only for large vocabularies (>= 64k rows).
 *   On   - build it for any vocabulary the structural checks admit.
 *   Off  - never build it.
 */
enum class HeadScreenMode : uint32_t {
	Auto = 0,
	On   = 1,
	Off  = 2,
};

inline const char *matmul_path_name(MatmulPath p)
{
	switch (p) {
	case MatmulPath::Auto:   return "auto";
	case MatmulPath::Scalar: return "scalar";
	case MatmulPath::Wmma:   return "wmma";
	case MatmulPath::Mpp:    return "mpp";
	}
	return "unknown";
}

/* Below this many tokens, decode-shaped batches stay on the GEMV / scalar paths. */
inline constexpr uint32_t kWmmaMinTokens     = 8u;
inline constexpr uint32_t kMoeGroupMinTokens = 8u;
/*
 * Floor of the --fast-prefill threshold: the lossy INT8-activation kernels never run for fewer token rows than this,
 * which is more than a batched decode (kMaxBatchSlots rows) and the default speculative verify window. Schedulers raise
 * the threshold above wider verify passes (set_fast_prefill).
 */
inline constexpr uint32_t kFastPrefillMinTokens = 64u;
static_assert(kFastPrefillMinTokens > kMaxBatchSlots, "batched decode rows must stay on FP16");

/* Maximum k supported by CompactLogitRow GPU-to-CPU handoff. */
inline constexpr uint32_t kCompactLogitMaxK = 256u;

/* Compact top-k logit row returned by final_norm_and_lm_head_topk() so decode
 * and small-batch speculative verify avoid shipping the full [M, V] FP32
 * logit tensor across Thunderbolt 5. Ordered descending by logit (ties broken
 * by ascending token ID); entries at idx >= count are sentinel (-1, -INFINITY). */
struct CompactLogitRow {
	uint32_t count = 0u;
	int32_t  ids[kCompactLogitMaxK]{};
	float    logits[kCompactLogitMaxK]{};
};

class ComputeBackend {
public:
	virtual ~ComputeBackend() = default;

	virtual BackendKind kind() const = 0;
	virtual std::string device_name() const = 0;

	/* Total device memory in bytes as reported by the runtime; 0 when unknown or not a discrete-VRAM device. */
	virtual uint64_t total_vram_bytes() const { return 0u; }

	/* Metal recommendedMaxWorkingSetSize in bytes; 0 when unknown or not a Metal device. */
	virtual uint64_t recommended_working_set_bytes() const { return 0u; }

	/* Largest single device buffer the runtime allows (Metal maxBufferLength) in bytes; 0 when unknown. */
	virtual uint64_t max_buffer_length() const { return 0u; }

	/*
	 * Largest prefill chunk (tokens per forward pass) whose token-grouped MoE launches stay inside this
	 * backend's fixed quantized-format scratch for the loaded model; 0 when unbounded or no grouped MoE
	 * path applies. Valid after load_model(). A larger chunk makes the grouped kernels return -ENOTSUP, so
	 * the layer runs token by token; auto chunk sizing clamps to this.
	 */
	virtual uint32_t max_grouped_moe_prefill_tokens() const { return 0u; }

	/*
	 * Upload weights for layers [layer_start, layer_end), plus token_embd if
	 * load_embed == true and output_norm/hc_head + lm_head if load_head == true.
	 * ExpertSlice optionally restricts MoE routed experts to [exp_start, exp_end)
	 * and/or loads only routed experts (experts_only) or the MTP draft block.
	 *
	 * Lifetime note: CpuRefBackend retains non-owning TensorView pointers into
	 * `store`'s mmap'd region; MetalBackend and HipBackend copy dense/MoE weights
	 * into GPU memory, except for qwen4exp's lazy host-mmap PLE table
	 * (`per_layer_token_embd.weight`) when `cfg.has_ple()` and cached MoE layers
	 * when `slice.cache_slots > 0`, which retain a non-owning `const ModelStore *`
	 * for on-demand expert streaming until `free_weights()` / destruction.
	 * Callers must therefore keep `store` open for the lifetime of a loaded
	 * CpuRefBackend, any PLE-enabled GPU backend, or any MoE-cached GPU backend.
	 */
	virtual int load_model(const ModelStore &store,
			       const ModelConfig &cfg,
			       uint32_t layer_start,
			       uint32_t layer_end,
			       bool load_embed,
			       bool load_head,
			       const ExpertSlice &slice = {}) = 0;

	/*
	 * Allocate full-attention KV cache (F16 / Q8_0 / Q4_0 paged pool), QSA indexer
	 * cache, and DeltaNet/PLE states.
	 * alloc_state() and alloc_state_slots() are non-virtual convenience forwarders
	 * into the canonical alloc_state_paged() seam.
	 *
	 * reset_slot(slot_id) zeroes only slot `slot_id` without perturbing neighbor slots;
	 * out-of-range slot_id is a silent no-op. Resetting slot 0 also resets slot-0-only MTP state.
	 */
	int alloc_state(uint32_t max_seq_len)
	{
		return alloc_state_slots(max_seq_len, 1u);
	}
	int alloc_state_slots(uint32_t max_seq_len, uint32_t max_slots)
	{
		if (max_seq_len == 0u || max_slots == 0u || max_slots > kMaxBatchSlots)
			return -EINVAL;
		KvPoolConfig cfg{};
		cfg.max_seq_len    = max_seq_len;
		cfg.max_slots      = max_slots;
		cfg.kv_pool_tokens = 0u;
		cfg.kv_type_k      = KvCacheType::F16;
		cfg.kv_type_v      = KvCacheType::F16;
		return alloc_state_paged(cfg);
	}

	/*
	 * Stage 2b.4 Paged & Quantized KV Pool primitives:
	 *   - alloc_state_paged(): allocates paged F16/Q8_0/Q4_0 KV pool and per-slot states.
	 *   - can_reserve_batch_kv_blocks(): read-only preflight check (zero mutation) used
	 *     by multi-backend schedulers (e.g. LayerSplit) before reserving across backends.
	 *   - reserve_batch_kv_blocks(): atomically reserves physical KV blocks for all
	 *     BatchItems (-ENOSPC with zero partial mutation).
	 *   - count_matching_prefix_blocks(): read-only count of currently resident (Active or
	 *     Warm) full 16-token prefix blocks matching token_ids[0..n_tokens).
	 *   - match_and_pin_prefix_blocks(): frees any prior blocks on slot_id and pins the
	 *     longest matching prefix of full 16-token blocks in token_ids[0..n_tokens),
	 *     writing matched token count (multiple of kKvBlockSize) to matched_tokens_out.
	 *   - commit_full_kv_blocks(): seals completed 16-token blocks covered by
	 *     [pos_start, pos_start + n_tokens) as immutable content-addressed CoW blocks.
	 *     IMPORTANT CONTRACT: `all_token_ids` MUST point to position 0 of slot_id's full
	 *     token history (length >= pos_start + n_tokens), NOT a slice starting at pos_start
	 *     (unlike set_ple_tokens_slot which takes a slice pointer at pos).
	 *   - truncate_slot_kv_blocks(): releases logical blocks [keep_blocks..end) on slot_id.
	 *   - kv_pool_stats(): returns live block pool utilization and hit/eviction counters.
	 */
	virtual int      alloc_state_paged(const KvPoolConfig &cfg) = 0;
	virtual int grow_kv_pool(uint32_t new_num_blocks)
	{
		(void)new_num_blocks;
		return -ENOTSUP;
	}
	virtual bool     can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const
	{
		(void)items;
		(void)n_items;
		return true;
	}
	virtual int      reserve_batch_kv_blocks(const BatchItem * /*items*/, uint32_t /*n_items*/)
	{
		return 0;
	}
	virtual uint32_t count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const
	{
		(void)token_ids;
		(void)n_tokens;
		return 0u;
	}
	virtual int      match_and_pin_prefix_blocks(uint32_t /*slot_id*/,
						     const int32_t * /*token_ids*/,
						     uint32_t /*n_tokens*/,
						     uint32_t &matched_tokens_out)
	{
		matched_tokens_out = 0u;
		return 0;
	}
	virtual int      commit_full_kv_blocks(uint32_t /*slot_id*/,
					       const int32_t * /*all_token_ids*/,
					       uint32_t /*pos_start*/,
					       uint32_t /*n_tokens*/)
	{
		return 0;
	}
	virtual void     truncate_slot_kv_blocks(uint32_t /*slot_id*/, uint32_t /*keep_blocks*/) {}
	virtual KvPoolStats kv_pool_stats() const { return KvPoolStats{}; }
	virtual MoeCacheStats moe_cache_stats() const
	{
		return MoeCacheStats{};
	}
	virtual bool     is_portable_pure_kv() const { return false; }
	virtual uint32_t max_slots() const { return 1u; }
	virtual void     reset_state() = 0;
	virtual void     reset_slot(uint32_t slot_id)
	{
		if (slot_id == 0u)
			reset_state();
	}

	/*
	 * Stage 2b.3a/2b.3b/2b.4 host-RAM state snapshot/restore for hybrid PrefixCache
	 * and graceful preemption. Captures owned layers [layer_start, layer_end)
	 * KV[0..seq_len) + recurrent states (+ MTP KV[0..mtp_seq_len) if MTP block is
	 * loaded on slot 0; non-zero slot snapshots ignore mtp_seq_len).
	 * Slot-0 overloads forward non-virtually to *_slot(0u, ...).
	 */
	int capture_state_snapshot(uint32_t seq_len,
				   uint32_t mtp_seq_len,
				   StateSnapshot &out)
	{
		return capture_state_snapshot_slot(0u, seq_len, mtp_seq_len, out);
	}
	int restore_state_snapshot(const StateSnapshot &snap,
				   uint32_t restore_seq_len = 0u)
	{
		return restore_state_snapshot_slot(0u, snap, restore_seq_len, 0u);
	}
	virtual int capture_state_snapshot_slot(uint32_t /*slot_id*/,
						uint32_t /*seq_len*/,
						uint32_t /*mtp_seq_len*/,
						StateSnapshot & /*out*/)
	{
		return -ENOSYS;
	}
	virtual int restore_state_snapshot_slot(uint32_t /*slot_id*/,
						const StateSnapshot & /*snap*/,
						uint32_t /*restore_seq_len*/ = 0u,
						uint32_t /*skip_kv_blocks*/ = 0u)
	{
		return -ENOSYS;
	}
	/*
	 * Restore prefix layers [0, layer_end) from a full-model StateSnapshot captured on any
	 * backend (layer_start == 0, layer_end <= hdr.layer_end). Used by PrefillDecode and
	 * PrefillAccel so the prefill GPU restores directly from the decode GPU's single snapshot.
	 */
	virtual int restore_state_snapshot_prefix_slot(uint32_t /*slot_id*/,
	                                               const StateSnapshot & /*snap*/,
	                                               uint32_t /*restore_seq_len*/ = 0u,
	                                               uint32_t /*skip_kv_blocks*/ = 0u)
	{
		return -ENOTSUP;
	}

	/* Legacy 1-slot snapshot/restore (Stage 2b.1 compatibility; slot-0-only primitive). */
	virtual int snapshot_recurrent_state() = 0;
	virtual int rollback_recurrent_state() = 0;

	/*
	 * Zero-replay per-token recurrent state ring (Stage 2b.2; slot-0-only primitive):
	 * When enabled with max_slots >= K+1, DeltaNet (conv1d + S) and PLE conv1d
	 * write each post-token state t into history slot t during single-slot slot-0
	 * batched verify. commit_recurrent_slot(accepted_idx) promotes slot accepted_idx
	 * to live slot-0 state on-device with zero target/drafter layer replay.
	 */
	virtual int set_recurrent_history_mode(bool /*enabled*/, uint32_t /*max_slots*/)
	{
		return -ENOSYS;
	}
	virtual int commit_recurrent_slot(uint32_t /*slot_idx*/)
	{
		return -ENOSYS;
	}

	/*
	 * Supply raw token IDs for qwen4exp PLE n-gram hash lookup prior to
	 * running a layer range containing a PLE layer. No-op on non-PLE models.
	 *
	 * Contract: set_ple_tokens_* MUST be strictly paired with the immediately
	 * following run_layer_range_* / run_layer_split_moe_begin_* call (no interleaved
	 * calls across slots) because GPU backends stage PLE embeddings in a transient
	 * buffer. set_ple_tokens_batched allows repeated slot_ids with increasing
	 * positions (used by multi-token prefill delegation) and treats n_items == 0
	 * as a valid no-op returning 0.
	 */
	int set_ple_tokens(const int32_t *token_ids,
			   uint32_t pos,
			   uint32_t n_tokens)
	{
		return set_ple_tokens_slot(0u, token_ids, pos, n_tokens);
	}
	virtual int set_ple_tokens_slot(uint32_t /*slot_id*/,
					const int32_t * /*token_ids*/,
					uint32_t /*pos*/,
					uint32_t /*n_tokens*/)
	{
		return 0;
	}
	virtual int set_ple_tokens_batched(const BatchItem *items,
					   const int32_t *token_ids,
					   uint32_t n_items)
	{
		if (n_items == 0u)
			return 0;
		if (!items || !token_ids)
			return -EINVAL;
		if (n_items == 1u)
			return set_ple_tokens_slot(items[0].slot_id, token_ids, items[0].pos, 1u);
		return -ENOSYS;
	}

	/*
	 * Forward primitives on internal backend-owned FP32 hidden buffer [n_tokens, hc_mult * d_model].
	 *
	 * Contract for run_layer_range_batched():
	 *   - BatchItem[0..n_items) MUST have unique slot_ids (n_items <= max_slots());
	 *     duplicates or out-of-range slot_id/pos are rejected with -EINVAL.
	 *   - n_items == 0 is a valid no-op returning 0.
	 */
	virtual int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) = 0;
	virtual int embed_tokens_with_types(const int32_t *token_ids, const int32_t *token_type_ids,
	                                    uint32_t n_tokens)
	{
		if (!token_type_ids)
			return embed_tokens(token_ids, n_tokens);
		return -ENOTSUP;
	}
	/*
	 * Multimodal vision hooks (all no-ops on text-only prompts):
	 *   - inject_token_embeddings(): overwrites selected rows of the internal FP32 hidden
	 *     buffer [n_tokens, hc_mult * d_model] after embed_tokens(), broadcasting across
	 *     hc_mult streams when cfg.has_mhc().
	 *   - set_deepstack_embeddings(): registers optional Qwen3-VL DeepStack visual residuals
	 *     to add after `layer` completes during the immediately following run_layer_range_slot().
	 *   - set_mrope_positions(): supplies explicit 3D MRoPE coordinates [n_tokens * 3] = (t, h, w)
	 *     for the immediately following run_layer_range_slot() / run_layer_split_moe_begin_slot().
	 *   - set_slot_mrope_delta() / slot_mrope_delta(): per-slot scalar decode RoPE offset.
	 */
	virtual int inject_token_embeddings(uint32_t /*n_tokens*/,
					    const uint32_t * /*row_indices*/,
					    const float * /*embeddings*/,
					    uint32_t /*n_rows*/)
	{
		return -ENOTSUP;
	}
	virtual int set_deepstack_embeddings(uint32_t /*layer*/,
					     uint32_t /*n_tokens*/,
					     const uint32_t * /*row_indices*/,
					     const float * /*embeddings*/,
					     uint32_t /*n_rows*/)
	{
		return -ENOTSUP;
	}
	virtual int set_mrope_positions(const int32_t * /*pos_3d*/,
					uint32_t /*n_tokens*/)
	{
		return -ENOTSUP;
	}
	/*
	 * Optional per-token upper key bound [n_tokens] for blockwise bidirectional attention
	 * inside contiguous multimodal spans on SWA layers (e.g. Gemma 4). Consumed and cleared
	 * by the immediately following run_layer_range_slot() call; nullptr clears any pending mask.
	 */
	virtual int set_bidir_attention_spans(const uint32_t * /*max_k_pos*/, uint32_t /*n_tokens*/)
	{
		return 0;
	}
	virtual void    set_slot_mrope_delta(uint32_t /*slot_id*/, int32_t /*delta*/) {}
	virtual int32_t slot_mrope_delta(uint32_t /*slot_id*/) const { return 0; }
	int run_layer_range(uint32_t layer_start,
			    uint32_t layer_end,
			    uint32_t pos,
			    uint32_t n_tokens)
	{
		return run_layer_range_slot(layer_start, layer_end, 0u, pos, n_tokens);
	}
	virtual int run_layer_range_slot(uint32_t layer_start,
					 uint32_t layer_end,
					 uint32_t slot_id,
					 uint32_t pos,
					 uint32_t n_tokens) = 0;
	virtual int run_layer_range_batched(uint32_t layer_start,
					    uint32_t layer_end,
					    const BatchItem *items,
					    uint32_t n_items)
	{
		if (n_items == 0u)
			return 0;
		if (!items)
			return -EINVAL;
		if (n_items == 1u)
			return run_layer_range_slot(layer_start, layer_end,
						    items[0].slot_id, items[0].pos, 1u);
		return -ENOSYS;
	}
	/*
	 * Multi-slot speculative verify forward pass: like run_layer_range_batched()
	 * but allows contiguous ascending runs [(slot_s, pos_s), ..., (slot_s, pos_s + K_s)]
	 * per slot (validated by validate_verify_batch_items). Returns -ENOTSUP when the
	 * backend or loaded architecture (e.g. recurrent DeltaNet/KDA/PLE layers) cannot
	 * run multi-token-per-slot batched verify.
	 */
	virtual int run_layer_range_verify_batched(uint32_t layer_start,
						   uint32_t layer_end,
						   const BatchItem *items,
						   uint32_t n_items)
	{
		(void)layer_start;
		(void)layer_end;
		(void)items;
		(void)n_items;
		return -ENOTSUP;
	}
	virtual int final_norm_and_lm_head(uint32_t n_tokens,
					   bool last_token_only,
					   float *logits_out) = 0;

	/* Optional exact top-k variant of final_norm_and_lm_head(): computes
	 * exact top_k (1 <= top_k <= kCompactLogitMaxK) logits and token IDs on
	 * device (breaking ties by lowest token ID) into out_rows[0..out_tokens).
	 * Returns -ENOTSUP when not supported or disabled for the loaded model,
	 * allowing the caller to fall back cleanly to final_norm_and_lm_head(). */
	virtual int final_norm_and_lm_head_topk(uint32_t /*n_tokens*/,
						bool /*last_token_only*/,
						uint32_t /*top_k*/,
						CompactLogitRow * /*out_rows*/) {
		return -ENOTSUP;
	}

	/*
	 * Final normalized hidden states for embeddings: runs the same output RMSNorm (or the mHC / Inkling 2
	 * depth head plus output norm) as final_norm_and_lm_head() over all n_tokens rows of the backend's
	 * hidden buffer, but never multiplies by lm_head. Writes [n_tokens, d_model] FP32 to out_hidden
	 * (host memory) and leaves the layer state untouched. The backend must own the head (load_head), as
	 * for final_norm_and_lm_head(). Backends without support keep the -ENOTSUP default.
	 */
	virtual int extract_last_hidden(uint32_t n_tokens, float *out_hidden)
	{
		(void)n_tokens;
		(void)out_hidden;
		return -ENOTSUP;
	}

	/*
	 * Zero-copy hidden-state transfer against a Stage 2a macrdna_metal_buf_t slot.
	 * Transfers n_tokens * cfg.residual_dim() elements (d_model * hc_mult).
	 * wire_f32 == false converts FP32 <-> FP16 (2 B/elem); true transfers raw FP32.
	 */
	virtual int write_hidden_to_shared(macrdna_metal_buf_t *shared,
					   size_t byte_offset,
					   uint32_t n_tokens,
					   bool wire_f32) = 0;
	virtual int read_hidden_from_shared(macrdna_metal_buf_t *shared,
					    size_t byte_offset,
					    uint32_t n_tokens,
					    bool wire_f32) = 0;

	/*
	 * Per-layer state export/import for prefill-decode and prefill-accel modes:
	 *   - FullAttention:   K + V in the backend's configured KV format (plus QSA/DSA indexer keys)
	 *   - LinearAttention: fixed-size conv1d + DeltaNet/KDA S (+ PLE conv if PLE layer)
	 */
	virtual size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const = 0;
	virtual int export_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                                    uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                                    size_t byte_offset) = 0;
	virtual int import_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                                    uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                                    size_t byte_offset) = 0;
	int export_layer_state(uint32_t layer, uint32_t pos_start, uint32_t n_tokens,
	                       macrdna_metal_buf_t *shared, size_t byte_offset)
	{
		return export_layer_state_slot(0u, layer, pos_start, n_tokens, shared, byte_offset);
	}
	int import_layer_state(uint32_t layer, uint32_t pos_start, uint32_t n_tokens,
	                       macrdna_metal_buf_t *shared, size_t byte_offset)
	{
		return import_layer_state_slot(0u, layer, pos_start, n_tokens, shared, byte_offset);
	}
	/*
	 * Stage 2b.2 Heterogeneous MoE expert-split primitives:
	 *   1. primary_->run_layer_split_moe_begin(): runs attention/GDN + pre-FFN norm/mHC +
	 *      router top-K. If any active expert falls in [remote_exp_start, remote_exp_end),
	 *      writes normalized FFN input to shared@in_offset and MoeRouteHeader+ids+weights
	 *      to shared@route_offset, setting *out_remote_active > 0. On dense layers
	 *      (!is_moe), still validates shared/offsets, skips routing/shared writes, sets
	 *      *out_remote_active = 0, and returns 0.
	 *   2. In parallel:
	 *      - secondary_->run_moe_experts_from_shared(): reads shared@in_offset & route_offset,
	 *        executes its local [exp_start, exp_end) experts, writes partial sum to out_offset.
	 *      - primary_->run_layer_split_moe_local(): executes primary_'s local experts + shared
	 *        expert (or dense SwiGLU FFN on dense layers).
	 *   3. primary_->run_layer_split_moe_finish(): accumulates shared@out_offset (if has_remote)
	 *      and applies residual / hc_combine.
	 *
	 * Contract for run_layer_split_moe_begin_batched():
	 *   - BatchItem[0..n_items) MUST have unique slot_ids (n_items <= max_slots());
	 *     duplicates or out-of-range slot_id/pos are rejected with -EINVAL.
	 *   - n_items == 0 is a valid no-op returning 0 and setting *out_remote_active = 0 (if non-null).
	 */
	int run_layer_split_moe_begin(uint32_t layer,
				      uint32_t pos,
				      uint32_t n_tokens,
				      uint32_t remote_exp_start,
				      uint32_t remote_exp_end,
				      macrdna_metal_buf_t *shared,
				      size_t in_offset,
				      size_t route_offset,
				      bool wire_f32,
				      uint32_t *out_remote_active)
	{
		return run_layer_split_moe_begin_slot(layer, 0u, pos, n_tokens,
						      remote_exp_start, remote_exp_end,
						      shared, in_offset, route_offset,
						      wire_f32, out_remote_active);
	}
	virtual int run_layer_split_moe_begin_slot(uint32_t /*layer*/,
						   uint32_t /*slot_id*/,
						   uint32_t /*pos*/,
						   uint32_t /*n_tokens*/,
						   uint32_t /*remote_exp_start*/,
						   uint32_t /*remote_exp_end*/,
						   macrdna_metal_buf_t * /*shared*/,
						   size_t /*in_offset*/,
						   size_t /*route_offset*/,
						   bool /*wire_f32*/,
						   uint32_t *out_remote_active)
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		return -ENOSYS;
	}
	virtual int run_layer_split_moe_begin_batched(uint32_t layer,
						      const BatchItem *items,
						      uint32_t n_items,
						      uint32_t remote_exp_start,
						      uint32_t remote_exp_end,
						      macrdna_metal_buf_t *shared,
						      size_t in_offset,
						      size_t route_offset,
						      bool wire_f32,
						      uint32_t *out_remote_active)
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		if (n_items == 0u)
			return 0;
		if (!items)
			return -EINVAL;
		if (n_items == 1u)
			return run_layer_split_moe_begin_slot(layer, items[0].slot_id, items[0].pos, 1u,
							      remote_exp_start, remote_exp_end,
							      shared, in_offset, route_offset,
							      wire_f32, out_remote_active);
		return -ENOSYS;
	}
	virtual int run_layer_split_moe_local(uint32_t /*layer*/, uint32_t /*n_tokens*/)
	{
		return -ENOSYS;
	}
	virtual int run_layer_split_moe_finish(uint32_t /*layer*/,
					       uint32_t /*n_tokens*/,
					       macrdna_metal_buf_t * /*shared*/,
					       size_t /*out_offset*/,
					       bool /*has_remote*/,
					       bool /*wire_f32*/)
	{
		return -ENOSYS;
	}
	virtual int run_moe_experts_from_shared(uint32_t /*layer*/,
						uint32_t /*n_tokens*/,
						macrdna_metal_buf_t * /*shared*/,
						size_t /*in_offset*/,
						size_t /*route_offset*/,
						size_t /*out_offset*/,
						bool /*wire_f32*/)
	{
		return -ENOSYS;
	}

	/*
	 * Stage 2b.2 Native MTP (nextn) draft block primitives (slot-0-only):
	 *   - export_mtp_hidden(): writes post-trunk hidden state h_nextn
	 *     ([n_tokens, d_model] for qwen35/35moe, [n_tokens, hc_mult * d_model] for qwen4exp)
	 *     into shared@byte_offset.
	 *   - run_mtp_step(): runs the 1-layer nextn block on token_ids + h_nextn from shared
	 *     (or internal previous MTP hidden state if h_shared == nullptr). Updates slot-0 MTP KV
	 *     and saves post-MTP hidden for chaining; if logits_out != nullptr, computes and
	 *     writes [n_tokens, vocab_size] logits (when nullptr, skips lm_head projection).
	 */
	virtual int export_mtp_hidden(macrdna_metal_buf_t * /*shared*/,
				      size_t /*byte_offset*/,
				      uint32_t /*n_tokens*/,
				      bool /*wire_f32*/)
	{
		return -ENOSYS;
	}
	virtual int run_mtp_step(const int32_t * /*token_ids*/,
				 uint32_t /*pos*/,
				 uint32_t /*n_tokens*/,
				 macrdna_metal_buf_t * /*h_shared*/,
				 size_t /*h_offset*/,
				 bool /*wire_f32*/,
				 float * /*logits_out*/)
	{
		return -ENOSYS;
	}

	/* Ensure current thread has this backend's device context bound (e.g. hipSetDevice). */
	virtual int bind_thread() { return 0; }

	/* Synchronize pending GPU work on this backend. */
	virtual int sync() = 0;

	/*
	 * Optional HIP host-mapped allocator callbacks exposed by HipBackend so
	 * DualGpuEngine allocates zero-copy shared arenas via macrdna_metal_hip_alloc()
	 * without opening a second dlopen/HIP context.
	 */
	virtual const struct macrdna_metal_hip_fns *hip_alloc_fns() const { return nullptr; }

	/*
	 * Select the matmul path. Default: Auto and Scalar are accepted, Wmma and Mpp
	 * are unsupported (-ENOTSUP) until a backend implements them.
	 */
	virtual int set_matmul_path(MatmulPath path)
	{
		return (path == MatmulPath::Auto || path == MatmulPath::Scalar) ? 0 : -ENOTSUP;
	}
	virtual MatmulPath active_matmul_path() const { return MatmulPath::Scalar; }

	/*
	 * R9700 HIP Graph decode capture on or off for this backend (EngineOptions::enable_hip_graph, applied by
	 * DualGpuEngine to every backend it creates). On by default. Backends that cannot capture ignore it;
	 * switching a HIP backend off destroys every graph it recorded and keeps its decode on the eager launches.
	 */
	virtual void set_hip_graph_enabled(bool /*enabled*/) {}
	virtual void set_head_screen_mode(HeadScreenMode /*mode*/) {}
	/*
	 * Lossy INT8-activation matrix-core prefill (EngineOptions::fast_prefill) for forwards of at least `min_tokens`
	 * token rows; 0 = off (exact FP16 activations). The scheduler passes a threshold above its widest verify pass, so
	 * only prompt chunks take it. Backends without such kernels ignore it.
	 */
	virtual void set_fast_prefill(uint32_t /*min_tokens*/) {}
	/*
	 * Build the optional HeadScreen LM-head index staged by load_model. DualGpuEngine calls it once, after every
	 * required allocation (weights, KV pool) exists; the backend skips it unless free VRAM still covers the index plus
	 * `reserve_bytes` (the engine's not-yet-allocated scratch).
	 */
	virtual void prepare_head_screen(uint64_t /*reserve_bytes*/) {}

	/*
	 * Optional mechanistic interpretability capture & intervention seams (cinder::scope).
	 * Default implementations are zero-overhead no-ops / -ENOTSUP so backends without
	 * scope instrumentation stay untouched.
	 */
	virtual void set_scope_context(const scope::ScopePlan * /*plan*/,
				       scope::ScopeStepCapture * /*capture*/) {}
	virtual void set_scope_context_batched(const scope::ScopePlan *const * /*plans*/,
					       scope::ScopeStepCapture *const * /*captures*/,
					       uint32_t /*n_items*/) {}
	virtual int collapse_hc_hidden(const float * /*res_rows*/,
				       uint32_t /*n_rows*/,
				       float * /*d_model_out*/)
	{
		return -ENOTSUP;
	}
	virtual int project_hidden_to_logits(const float * /*d_model_rows*/,
					     uint32_t /*n_rows*/,
					     float * /*logits_out*/)
	{
		return -ENOTSUP;
	}

	/*
	 * Native parallel block-diffusion DFlash2 drafter (slot-0-only, solo speculative decoding).
	 *
	 *   - load_dflash2_drafter(dir): loads a DFlash2DraftModel checkpoint directory next to the target model
	 *     this backend already owns and registers the checkpoint's target_layer_ids as the active tap layers.
	 *     Fails with -ENOTSUP when the backend has no DFlash2 path or the target's taps are unsupported (see
	 *     set_hidden_tap_layers) and with -EINVAL for a checkpoint that does not fit the loaded target.
	 *   - set_hidden_tap_layers(ids): selects the target layers whose hidden state every following
	 *     slot-0 run_layer_range_slot() call captures into a per-call staging area ([n_tokens, n_taps * d_model],
	 *     tap t of a row at columns [t * d_model, (t + 1) * d_model)). For a plain trunk, tap L is the residual
	 *     after layer L. For an MhcVariant::Qwen4Exp trunk (cfg.has_mhc() && !cfg.is_glm5()), tap L is the d_model-wide
	 *     attention-stage hyper-connection readout (`mixed_out` of hc_attn) at the entry of layer L + 1, as upstream
	 *     SGLang captures it, so L + 1 < layer_end is required: L == n_layers - 1, a layer whose successor this
	 *     backend does not own, and other mHC variants (GLM-5) return -ENOTSUP. The staging area replaces the previous
	 *     call's. An empty list switches capture off (a loaded drafter stays loaded); a non-empty list must name
	 *     owned layers and, when a drafter is loaded, equal its target_layer_ids.
	 *   - commit_dflash2_taps(n): promotes the first n staged rows to drafter context and drops the rest (the
	 *     rows of rejected drafts), so the next draft consumes exactly the accepted taps. Row i of the staging
	 *     area sits at the absolute position pos + i of the run_layer_range_slot() call that produced it; a
	 *     commit that does not continue the previous one restarts the drafter context at that position.
	 *   - run_dflash2_draft_block(anchor, pos, max_drafts, ...): one parallel block-diffusion pass over
	 *     [anchor, MASK x (B - 1)] with the anchor at absolute position pos (every earlier position's taps are
	 *     committed). Returns min(max_drafts, B - 1) drafted token IDs; out_logits (optional) receives the
	 *     [B - 1, vocab] draft logits. A failed call leaves the drafter state unchanged.
	 *   - rollback_dflash2_kv(len): rewinds the drafter context to the absolute positions [0, len): rows at or
	 *     beyond len are dropped and the next commit continues at len. A draft whose pos is not the end of the
	 *     committed context starts from an empty one.
	 *   - reset_dflash2_state(): forgets all context and staged rows (slot start / end); weights stay loaded.
	 *   - dflash2_block_size(): B of the loaded drafter, 0 when none is loaded.
	 *
	 * Without a DFlash2 path the defaults below keep every call inert: load fails with -ENOTSUP, the
	 * state-only calls (commit, rollback, reset) succeed as no-ops.
	 */
	virtual int load_dflash2_drafter(const std::string &dir, std::string *err = nullptr)
	{
		(void)dir;
		if (err)
			*err = "this backend has no DFlash2 drafter path";
		return -ENOTSUP;
	}
	virtual int set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids)
	{
		(void)layer_ids;
		return -ENOTSUP;
	}
	virtual int run_dflash2_draft_block(int32_t anchor_token,
					    uint32_t pos,
					    uint32_t max_drafts,
					    std::vector<int32_t> &out_tokens,
					    std::vector<float> *out_logits = nullptr,
					    std::string *err = nullptr)
	{
		(void)anchor_token;
		(void)pos;
		(void)max_drafts;
		(void)out_logits;
		out_tokens.clear();
		if (err)
			*err = "this backend has no DFlash2 drafter path";
		return -ENOTSUP;
	}
	virtual int commit_dflash2_taps(uint32_t n_accepted_tokens)
	{
		(void)n_accepted_tokens;
		return 0;
	}
	virtual int rollback_dflash2_kv(size_t new_kv_len, std::string *err = nullptr)
	{
		(void)new_kv_len;
		(void)err;
		return 0;
	}
	virtual int reset_dflash2_state() { return 0; }
	virtual uint32_t dflash2_block_size() const { return 0u; }

	/*
	 * Native EAGLE-3 multi-layer feature-fusion speculative drafter (slot-0-only, solo speculative decoding).
	 * Shares set_hidden_tap_layers() with DFlash2; loading both simultaneously returns -EBUSY.
	 *   - load_eagle3_drafter(dir): loads an EAGLE-3 checkpoint next to the target trunk and registers its
	 *     resolved target tap layers.
	 *   - commit_eagle3_taps(accepted_tokens, n_accepted): promotes the first n_accepted staged tap rows +
	 *     their accepted token IDs into EAGLE-3's KV cache and updates the seed hidden state.
	 *   - run_eagle3_draft_chain(anchor, pos, n_steps, ...): runs n_steps autoregressive EAGLE-3 chain steps
	 *     without mutating committed KV length (temporary draft KV rows are discarded before returning).
	 *   - rollback_eagle3_kv(new_kv_len): rewinds EAGLE-3 committed KV length.
	 *   - reset_eagle3_state(): clears KV context and staged rows; weights stay loaded.
	 */
	virtual int load_eagle3_drafter(const std::string &dir, std::string *err = nullptr)
	{
		(void)dir;
		if (err)
			*err = "this backend has no EAGLE-3 drafter path";
		return -ENOTSUP;
	}
	virtual int commit_eagle3_taps(const int32_t *accepted_tokens, uint32_t n_accepted_tokens)
	{
		(void)accepted_tokens;
		(void)n_accepted_tokens;
		return 0;
	}
	virtual int run_eagle3_draft_chain(int32_t anchor_token,
					   uint32_t pos,
					   uint32_t n_steps,
					   std::vector<int32_t> &out_tokens,
					   std::vector<float> *out_logits = nullptr,
					   std::string *err = nullptr)
	{
		(void)anchor_token;
		(void)pos;
		(void)n_steps;
		(void)out_logits;
		out_tokens.clear();
		if (err)
			*err = "this backend has no EAGLE-3 drafter path";
		return -ENOTSUP;
	}
	virtual int rollback_eagle3_kv(size_t new_kv_len, std::string *err = nullptr)
	{
		(void)new_kv_len;
		(void)err;
		return 0;
	}
	virtual int reset_eagle3_state() { return 0; }
	virtual bool has_eagle3_drafter() const { return false; }

	/*
	 * Runtime LoRA adapter lifecycle (format-agnostic over any quantized or unquantized base
	 * weights). Adapters are uploaded once via load_lora_adapter(), toggled/scaled per forward
	 * batch via set_active_loras() (empty = zero-overhead fast path), and freed via
	 * unload_lora_adapter().
	 */
	virtual int load_lora_adapter(uint32_t adapter_id, const LoraAdapter &adapter,
	                              std::string *err = nullptr)
	{
		(void)adapter_id;
		(void)adapter;
		if (err)
			*err = "runtime LoRA adapters are not supported on this backend";
		return -ENOTSUP;
	}
	virtual void unload_lora_adapter(uint32_t adapter_id)
	{
		(void)adapter_id;
	}
	virtual int set_active_loras(const ActiveLoraBinding *bindings, size_t count)
	{
		(void)bindings;
		return count == 0u ? 0 : -ENOTSUP;
	}
};

std::unique_ptr<ComputeBackend> create_cpu_backend();
/* Inkling 2 (inkling2_loop) looped-transformer CPU reference oracle. */
std::unique_ptr<ComputeBackend> create_inkling2_cpu_backend();
/* Inkling 2 (inkling2_loop) Metal backend; validated against the CPU oracle above. */
std::unique_ptr<ComputeBackend> create_inkling2_metal_backend(macrdna_metal_ctx_t *mctx);
std::unique_ptr<ComputeBackend> create_metal_backend(macrdna_metal_ctx_t *mctx);
struct HipQuantOps;
/*
 * R9700 HIP backend. `extra_ops` optionally registers one more weight-format handler next to the built-in
 * ones before the kernels load; the caller keeps it, and `extra_state`, alive for the backend's lifetime.
 */
std::unique_ptr<ComputeBackend> create_hip_backend(const std::string &hip_lib_path,
						   const std::string &hsaco_path,
						   const HipQuantOps *extra_ops = nullptr,
						   void *extra_state = nullptr);
/*
 * Inkling 2 (inkling2_loop) R9700 HIP backend (single-hip topology). `extra_ops` optionally registers one
 * more weight-format handler next to the built-in ones before the kernels load; the caller keeps it, and
 * `extra_state`, alive for the backend's lifetime.
 */
std::unique_ptr<ComputeBackend> create_inkling2_hip_backend(const std::string &hip_lib_path,
							    const std::string &hsaco_path,
							    const HipQuantOps *extra_ops = nullptr,
							    void *extra_state = nullptr);
/*
 * Lightweight quiet probe: checks whether libamdhip64 and device 0 are online
 * without loading HSACO kernels or printing diagnostics on Metal-only hosts.
 */
bool probe_hip_device_vram(const std::string &hip_lib_path,
			   uint64_t &out_total_bytes,
			   uint64_t &out_free_bytes);

/*
 * NVIDIA CUDA backend over macnv's libcuda.dylib + precompiled cubin. `extra_ops` optionally registers
 * one more weight-format handler next to the built-in ones before the kernels load; the caller keeps it,
 * and `extra_state`, alive for the backend's lifetime.
 */
std::unique_ptr<ComputeBackend> create_cuda_backend(const std::string &cuda_lib_path,
						    const std::string &cubin_path,
						    const HipQuantOps *extra_ops = nullptr,
						    void *extra_state = nullptr);
/*
 * Inkling 2 (inkling2_loop) NVIDIA CUDA backend (single-cuda topology).
 */
std::unique_ptr<ComputeBackend> create_inkling2_cuda_backend(const std::string &cuda_lib_path,
							     const std::string &cubin_path,
							     const HipQuantOps *extra_ops = nullptr,
							     void *extra_state = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_BACKEND_H */
