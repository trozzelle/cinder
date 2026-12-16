/*
 * engine/backend_state_coordinator.h — Shared paged KV lifecycle, StateSnapshot v2
 * codec, and PrefillDecode layer-state transfer coordinator across ComputeBackend
 * adapters (CpuRefBackend, MetalBackend, HipBackend, and offline test fakes).
 */
#ifndef CINDER_ENGINE_BACKEND_STATE_COORDINATOR_H
#define CINDER_ENGINE_BACKEND_STATE_COORDINATOR_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backend.h"
#include "kv_block_pool.h"
#include "model_config.h"

namespace cinder {

/* Per-layer non-weight state layout owned by a backend partition. */
struct StateLayerDesc {
	LayerKind kind           = LayerKind::FullAttention;
	bool      has_qsa        = false;
	uint32_t  qsa_kpool      = 0u;
	size_t    conv_bytes     = 0u; /* LinearAttention conv1d state bytes per slot */
	size_t    s_elems        = 0u; /* LinearAttention / KDA DeltaNet S state element count per slot */
	size_t    ple_conv_bytes = 0u; /* PLE conv1d state bytes per slot (0 if none) */
	uint32_t  dsa_idx_dim    = 0u; /* DsaMla: per-token indexer row of 2 * dsa_idx_dim floats ([key | pool gate]) */
	uint32_t sliding_window = 0u;  /* Generalized SWA window (> 0: bounded per-slot ring KV) */
	uint32_t n_kv_heads = 0u;      /* 0 = inherit BackendStateGeometry::n_kv_heads */
	uint32_t head_dim = 0u;        /* 0 = inherit BackendStateGeometry::head_dim */
	int32_t kv_source_layer =
		-1; /* >= 0: KV-shared consumer (allocates/transfers 0 KV bytes) */
};

/* Static model/partition geometry configured on load_model(). */
struct BackendStateGeometry {
	uint32_t magic              = 0u; /* kSnapMagicCpu / kSnapMagicMetal / kSnapMagicHip */
	uint32_t layer_start        = 0u;
	uint32_t layer_end          = 0u;
	uint32_t n_kv_heads         = 0u;
	uint32_t head_dim           = 0u;
	uint32_t indexer_head_dim   = 0u;
	bool     experts_only       = false;
	bool     has_mtp            = false;
	bool     has_ple            = false;
	bool     require_4b_align   = false; /* Metal shared-buffer offset alignment check */
	bool     latent_kv          = false; /* MLA: one latent K row per token in the K pool, no V pool / plane */
	bool     require_mtl_buffer = false; /* Metal requires info.mtl_buffer != nullptr */
	uint32_t mtp_dsa_idx_dim    = 0u;    /* MTP block is a DSA layer: its per-token indexer row is 2 * this many floats */
	bool supports_swa_ring = false; /* True once backend implements per-layer SWA ring KV */
	bool bidirectional = false;     /* True for bidirectional encoders (KV-cache-free) */
	std::vector<StateLayerDesc> layers;  /* size == layer_end - layer_start (empty if experts_only) */
};

/* Validated sizing plan handed to DeviceStateAdapter::alloc_device_state(). */
struct DeviceStateAllocPlan {
	uint32_t             max_seq_len         = 0u;
	uint32_t             max_slots           = 0u;
	uint32_t             num_blocks          = 0u; /* 0 when !has_paged_kv */
	uint32_t max_blocks = 0u;                      /* >= num_blocks when has_paged_kv */
	bool                 has_paged_kv        = false;
	KvCacheType          kv_type_k           = KvCacheType::F16;
	KvCacheType          kv_type_v           = KvCacheType::F16;
	RecurrentStateFormat live_state_format   = RecurrentStateFormat::Fp32;
	RecurrentStateFormat cached_state_format = RecurrentStateFormat::Fp32;
	uint32_t paged_n_kv_heads = 0u; /* Effective KV heads of the shared paged pool */
	uint32_t paged_head_dim = 0u;   /* Effective head_dim of the shared paged pool */
	size_t               k_row_bytes         = 0u;
	size_t               v_row_bytes         = 0u;
	size_t               k_pool_bytes        = 0u;
	size_t               v_pool_bytes        = 0u;
	bool has_swa_ring = false;
	std::vector<uint32_t>
		layer_swa_ring_blocks; /* Per local layer: 0 = shared paged pool, >0 = ring blocks/slot */
	std::vector<size_t>
		layer_swa_k_bytes; /* Per local layer: total K ring buffer bytes across all slots */
	std::vector<size_t>
		layer_swa_v_bytes; /* Per local layer: total V ring buffer bytes across all slots */
};
enum class StateAuxKind : uint8_t {
	QsaIdxK   = 0,
	ConvState = 1,
	DeltaS    = 2,
	PleConv   = 3,
	MtpK      = 4,
	MtpV      = 5,
	DsaIdx    = 6, /* DsaMla layer: per-token [indexer key | pool gate] rows, 2 * dsa_idx_dim floats each */
	MtpDsaIdx = 7, /* the same rows of a DSA MTP block */
};

enum class StateTransferKind : uint8_t {
	KvRange   = 0, /* Paged K+V blocks for [pos_start, pos_start + n_tokens) */
	AuxSlice  = 1, /* Contiguous device slice (QSA idx_k, DSA idx rows, conv, delta_s, ple_conv, MTP K/V) */
	QsaRepool = 2, /* Post-write QSA indexer pool recomputation for [pool_start, pool_end) */
};

struct StateTransferOp {
	StateTransferKind kind      = StateTransferKind::KvRange;
	StateAuxKind      aux_kind  = StateAuxKind::ConvState;
	uint32_t          layer_idx = 0u; /* local index [0, layer_end - layer_start) */
	uint32_t          slot_id   = 0u;

	/* KvRange fields: token range [pos_start, pos_start + n_tokens) */
	uint32_t          pos_start   = 0u;
	uint32_t          n_tokens    = 0u;
	uint32_t          block_start = 0u; /* pos_start >> kKvBlockShift */
	uint32_t          block_count = 0u; /* number of logical blocks covered */
	size_t            phys_offset = 0u; /* start offset into batch.phys_blocks */
	bool              whole_blocks = false; /* true when destination blocks are freshly allocated (snapshot restore) */
	bool is_swa_ring = false;  /* True when layer uses bounded per-slot ring addressing */
	uint32_t ring_blocks = 0u; /* Blocks per slot in the ring (when is_swa_ring) */
	uint32_t n_kv_heads = 0u;  /* 0 = inherit StateTransferBatch::n_kv_heads */
	size_t k_row_bytes = 0u;   /* 0 = inherit StateTransferBatch::{k,v}_row_bytes */
	size_t v_row_bytes = 0u;   /* used when k_row_bytes > 0 (0 = latent / no V) */
	uint8_t          *host_k      = nullptr; /* token-major [n_tokens, nkvh, k_row_bytes] */
	uint8_t          *host_v      = nullptr; /* token-major [n_tokens, nkvh, v_row_bytes] */

	/* AuxSlice fields: device byte offset + length + host ptr (+ optional shared buf info) */
	size_t                             dev_byte_offset    = 0u;
	size_t                             bytes              = 0u;
	uint8_t                           *host_ptr           = nullptr;
	const struct macrdna_metal_buf_info *shared_info       = nullptr;
	size_t                             shared_byte_offset = 0u;

	/* QsaRepool fields: [pool_start, pool_end) */
	uint32_t          pool_start = 0u;
	uint32_t          pool_end   = 0u;
};

struct StateTransferBatch {
	bool                         is_read     = true; /* true = device->host, false = host->device */
	uint32_t                     n_kv_heads  = 0u;
	size_t                       k_row_bytes = 0u;
	size_t                       v_row_bytes = 0u;
	std::vector<uint32_t>        phys_blocks;
	std::vector<StateTransferOp> ops;
};

/*
 * Device-storage seam satisfied by CPU, Metal, HIP, and offline test fakes.
 *
 * Contract:
 *   - alloc_device_state(): if validation fails before mutating device buffers,
 *     return -EINVAL (prior device state intact). On any device allocation error
 *     (e.g. -ENOMEM / -EIO), drain pending work, release partial allocations, and
 *     return negative errno.
 *   - transfer_batch(): execute all ops atomically with respect to device sync
 *     (CPU/Metal direct unified-memory copies + QSA repool; HIP pipelined async
 *     DMA + single sync() at end, draining sync() on error before freeing staging).
 */
class DeviceStateAdapter {
public:
	virtual ~DeviceStateAdapter() = default;

	virtual int  alloc_device_state(const DeviceStateAllocPlan &plan,
					const KvBlockPool &initial_pool) = 0;
	virtual int grow_kv_pool(uint32_t new_num_blocks, size_t new_k_pool_bytes,
	                         size_t new_v_pool_bytes)
	{
		(void)new_num_blocks;
		(void)new_k_pool_bytes;
		(void)new_v_pool_bytes;
		return -ENOTSUP;
	}
	virtual void reset_slot_non_kv(uint32_t slot_id, bool do_sync) = 0;
	virtual void reset_all_non_kv() = 0;
	virtual int  transfer_batch(const StateTransferBatch &batch) = 0;
	virtual void capture_ple_history(uint32_t slot_id, uint32_t seq_len,
					 std::vector<int32_t> &out) const
	{
		(void)slot_id;
		(void)seq_len;
		(void)out;
	}
	virtual void restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
					 const std::vector<int32_t> &tokens)
	{
		(void)slot_id;
		(void)copy_seq;
		(void)tokens;
	}
};

/*
 * Shared row pack/unpack helpers between token-major host/shared buffers and
 * head-major paged KV pools [num_blocks, n_kv_heads, kKvBlockSize, row_bytes].
 */
void transfer_kv_range_direct(const StateTransferBatch &batch,
			      const StateTransferOp &op,
			      uint8_t *k_pool_base,
			      uint8_t *v_pool_base);

void pack_kv_range_to_stage(const StateTransferBatch &batch,
			    const StateTransferOp &op,
			    uint8_t *k_stage_base,
			    uint8_t *v_stage_base);

void unpack_kv_stage_to_host(const StateTransferBatch &batch,
			     const StateTransferOp &op,
			     const uint8_t *k_stage_base,
			     const uint8_t *v_stage_base);

/* Shared host codec converting DeltaNet / KDA state S between Fp32, Bf16, and block-32 Q8_0. */
void convert_recurrent_state(RecurrentStateFormat src_fmt,
			     const uint8_t *src,
			     RecurrentStateFormat dst_fmt,
			     uint8_t *dst,
			     size_t n_elems);

/*
 * Deep stateful module owning KvBlockPool, CoW write-guards, StateSnapshot v2
 * framing, and PrefillDecode layer-state export/import across all backends.
 */
class BackendStateCoordinator {
public:
	void configure(BackendStateGeometry geom);
	void clear_allocation();
	void reset_all_metadata();

	int      alloc_state_paged(const KvPoolConfig &cfg, DeviceStateAdapter &adapter);
	int grow_kv_pool(uint32_t new_num_blocks, DeviceStateAdapter &adapter);

	bool     can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const;
	int      reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items);
	uint32_t count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const;
	int      match_and_pin_prefix_blocks(uint32_t slot_id,
					     const int32_t *token_ids,
					     uint32_t n_tokens,
					     uint32_t &matched_tokens_out);
	int      commit_full_kv_blocks(uint32_t slot_id,
				       const int32_t *all_token_ids,
				       uint32_t pos_start,
				       uint32_t n_tokens);
	void     truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks);
	KvPoolStats kv_pool_stats() const;

	void     reset_slot(uint32_t slot_id, DeviceStateAdapter &adapter);
	void     reset_state(DeviceStateAdapter &adapter);

	/* Forward-path CoW write-guards & block reservation helpers. */
	bool     kv_range_writable(uint32_t slot_id, uint32_t pos, uint32_t n_tokens) const;
	int      ensure_writable_slot_blocks(uint32_t slot_id, uint32_t pos, uint32_t n_tokens);
	int      ensure_writable_batch_blocks(const BatchItem *items, uint32_t n_items);

	/* PrefillDecode / PrefillAccel layer-state sizing and slot-aware export/import. */
	size_t   layer_state_bytes(const ModelConfig &cfg, uint32_t layer, uint32_t n_tokens) const;
	int transfer_layer_state(const ModelConfig &cfg, uint32_t slot_id, uint32_t layer,
	                         uint32_t pos_start, uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                         size_t byte_offset, bool is_export, DeviceStateAdapter &adapter);

	/* StateSnapshot v2/v3 capture & restore across slots with optional skip_kv_blocks. */
	int      capture_state_snapshot_slot(uint32_t slot_id,
					     uint32_t seq_len,
					     uint32_t mtp_seq_len,
					     StateSnapshot &out,
					     DeviceStateAdapter &adapter);
	int      restore_state_snapshot_slot(uint32_t slot_id,
					     const StateSnapshot &snap,
					     uint32_t restore_seq_len,
					     uint32_t skip_kv_blocks,
					     DeviceStateAdapter &adapter);
	int restore_state_snapshot_prefix_slot(uint32_t slot_id, const StateSnapshot &snap,
	                                       uint32_t restore_seq_len, uint32_t skip_kv_blocks,
	                                       DeviceStateAdapter &adapter);
	/* Accessors for backend forward kernels. */
	KvBlockPool       &kv_pool() { return kv_pool_; }
	const KvBlockPool &kv_pool() const { return kv_pool_; }
	const BackendStateGeometry &geometry() const { return geom_; }

	bool                 is_allocated() const { return allocated_; }
	bool                 has_paged_kv() const { return has_paged_kv_; }
	bool has_swa_ring() const
	{
		return has_swa_ring_;
	}
	uint32_t layer_swa_ring_blocks(size_t local_layer) const;
	bool                 is_portable_pure_kv() const;
	uint32_t             max_seq_len() const { return max_seq_len_; }
	uint32_t             max_slots() const { return max_slots_ > 0u ? max_slots_ : 1u; }
	uint32_t             allocated_slots() const { return max_slots_; }
	KvCacheType          kv_type_k() const { return kv_type_k_; }
	KvCacheType          kv_type_v() const { return kv_type_v_; }
	RecurrentStateFormat live_state_format() const { return live_state_format_; }
	RecurrentStateFormat cached_state_format() const { return cached_state_format_; }
	size_t               k_row_bytes() const { return k_row_bytes_; }
	size_t               v_row_bytes() const { return v_row_bytes_; }
	size_t               layer_live_s_bytes(size_t local_layer) const;
	size_t               layer_cached_s_bytes(size_t local_layer) const;

private:
	bool has_owned_recurrent() const;
	bool has_owned_delta_s() const;
	bool has_owned_swa_ring() const;
	int restore_state_snapshot_slot_impl(uint32_t slot_id, const StateSnapshot &snap,
	                                     uint32_t restore_seq_len, uint32_t skip_kv_blocks,
	                                     bool prefix_slice, DeviceStateAdapter &adapter);

	BackendStateGeometry geom_{};
	KvBlockPool          kv_pool_{};
	bool                 allocated_           = false;
	bool                 has_paged_kv_        = false;
	bool has_swa_ring_ = false;
	std::vector<uint32_t> layer_swa_ring_blocks_;
	uint32_t             max_seq_len_         = 0u;
	uint32_t             max_slots_           = 0u;
	KvCacheType          kv_type_k_           = KvCacheType::F16;
	KvCacheType          kv_type_v_           = KvCacheType::F16;
	RecurrentStateFormat live_state_format_   = RecurrentStateFormat::Fp32;
	RecurrentStateFormat cached_state_format_ = RecurrentStateFormat::Fp32;
	uint32_t paged_n_kv_heads_ = 0u;
	size_t               k_row_bytes_         = 0u;
	size_t               v_row_bytes_         = 0u;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_BACKEND_STATE_COORDINATOR_H */
