/*
 * Cinder engine: engine/inkling2_model.h
 *
 * Backend-agnostic Inkling 2 (inkling2_loop) contracts shared by the CPU
 * reference, Metal and HIP backends:
 *   - the per-token visit schedule of the looped core, and
 *   - resolution and shape validation of every checkpoint tensor into
 *     format-tagged TensorViews (matrices) plus small FP32 vectors.
 *
 * Format-agnostic by construction (ADR 0002): matrices stay TensorViews whose
 * WeightBundle is produced by ModelStore::materialize_bundle(); this module
 * never inspects WeightFormat or block layouts.
 */
#ifndef CINDER_ENGINE_INKLING2_MODEL_H
#define CINDER_ENGINE_INKLING2_MODEL_H

#include "backend.h"
#include "kv_block_pool.h"
#include "model_config.h"
#include "model_store.h"

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace cinder {

/* Cross-pass message controllers, in GGUF / message-query order. */
enum Inkling2Ctrl : uint32_t {
	kInkling2CtrlQ   = 0u,
	kInkling2CtrlK   = 1u,
	kInkling2CtrlV   = 2u,
	kInkling2CtrlFfn = 3u,
	kInkling2CtrlCount = 4u,
};

/* One execution of a physical layer within a token step. */
struct Inkling2Visit {
	uint32_t layer = 0u; /* physical layer index */
	uint32_t pass  = 0u; /* loop pass (0 outside the core) */
	bool     core  = false;
};

/*
 * Visits in execution order: prelude [0, loop_start), loop_passes x core
 * [loop_start, loop_end), coda [loop_end, n_layers). Visit index v owns KV and
 * convolution state slot v.
 */
std::vector<Inkling2Visit> inkling2_visit_schedule(const ModelConfig &cfg);

/*
 * Dual-GPU layer-split boundary state header carried across the zero-copy
 * shared slab via write_hidden_to_shared() / read_hidden_from_shared().
 *
 * Payload layout immediately following this 40-byte header (all tensors
 * [n_tokens, d_model] in wire format: FP32 when wire_f32 != 0, else FP16):
 *   1. x              [1]
 *   2. blk[0..nb)     [nb]
 *   3. prelude_x      [1]          (present iff has_prelude_x != 0)
 *   4. bank[0..n_bank)[n_bank]     (present iff has_bank != 0)
 *   5. bank_out       [1]          (present iff has_bank != 0)
 */
inline constexpr uint32_t kInkling2BoundaryMagic   = 0x494B3242u; /* "IK2B" */
inline constexpr uint32_t kInkling2BoundaryVersion = 1u;

struct Inkling2BoundaryHeader {
	uint32_t magic         = kInkling2BoundaryMagic;
	uint32_t version       = kInkling2BoundaryVersion;
	uint32_t n_tokens      = 0u;
	uint32_t d_model       = 0u;
	uint32_t nb            = 0u;
	uint32_t n_bank        = 0u;
	uint32_t has_prelude_x = 0u;
	uint32_t has_bank      = 0u;
	uint32_t wire_f32      = 0u;
	uint32_t visit_idx     = 0u;
};
static_assert(sizeof(Inkling2BoundaryHeader) == 40u, "Inkling2BoundaryHeader must be 40 bytes");

/* Contiguous slice of the visit schedule owned by one GPU in layer-split mode. */
struct Inkling2VisitSegment {
	uint32_t visit_start = 0u;
	uint32_t visit_end   = 0u;
	uint32_t owner_gpu   = 0u; /* 0 = primary [0, split_layer), 1 = secondary [split_layer, n_layers) */
};

/* AttnRes block counts derived from cfg.inkling2. */
uint32_t inkling2_prelude_blocks(const ModelConfig &cfg);
uint32_t inkling2_core_blocks(const ModelConfig &cfg);
uint32_t inkling2_bank_blocks(const ModelConfig &cfg);
uint32_t inkling2_max_blocks(const ModelConfig &cfg);

/*
 * Exact expected (nb, n_bank, has_prelude_x, has_bank) for a boundary packet
 * written immediately before `visit_idx` (in [0, n_visits]). Returns 0 on
 * success, or -EINVAL when `cfg` or `visit_idx` is invalid.
 */
int inkling2_expected_boundary_shape(const ModelConfig &cfg,
				     uint32_t visit_idx,
				     uint32_t &nb_out,
				     uint32_t &n_bank_out,
				     bool &has_prelude_x_out,
				     bool &has_bank_out);

/* Exact number of [n_tokens, d_model] tensors carried in one boundary packet. */
inline size_t inkling2_boundary_tensor_count(uint32_t nb,
					     uint32_t n_bank,
					     bool has_prelude_x,
					     bool has_bank)
{
	return 1u + static_cast<size_t>(nb) +
	       (has_prelude_x ? 1u : 0u) +
	       (has_bank ? (static_cast<size_t>(n_bank) + 1u) : 0u);
}

/* Exact serialized byte size of one Inkling2BoundaryHeader + tensor payload (0 on invalid/overflow). */
size_t inkling2_boundary_state_bytes(uint32_t n_tokens,
				     uint32_t d_model,
				     uint32_t nb,
				     uint32_t n_bank,
				     bool has_prelude_x,
				     bool has_bank,
				     bool wire_f32);

/* Worst-case boundary packet size across all possible layer-split boundaries for `cfg`. */
size_t inkling2_boundary_state_bytes(const ModelConfig &cfg,
				     uint32_t n_tokens,
				     bool wire_f32);

/*
 * Partition the full visit schedule into contiguous per-GPU visit segments for
 * `split_layer` in (0, cfg.n_layers). Clean splits at <= loop_start or >= loop_end
 * produce 2 segments (1 handoff); mid-core splits produce 2 * loop_passes segments.
 */
int inkling2_plan_layer_split_segments(const ModelConfig &cfg,
				       uint32_t split_layer,
				       std::vector<Inkling2VisitSegment> &out);

/* Per-visit convolution history channels: K, V, attention output, FFN output. */
inline uint32_t inkling2_conv_channels(const ModelConfig &cfg)
{
	return 2u * cfg.n_kv_heads * cfg.head_dim + 2u * cfg.d_model;
}

/* ------------------------------------------------------------------------ */
/* Paged per-visit KV cache and copy-on-write prefix snapshots               */
/* ------------------------------------------------------------------------ */

/*
 * K and V of every visit live in 16-token blocks shaped like the paged pool of the other
 * architectures: [block][kv_head][16 rows][row_bytes] with row_bytes = kv_row_bytes(type, head_dim),
 * where K and V each use F16, Q8_0 or Q4_0 independently.
 *   - A full-attention visit addresses its blocks through the backend's KvBlockPool block table.
 *     Every full visit of a slot covers the same positions, so one table serves all of them and
 *     sealed 16-token blocks are shared copy-on-write between slots with a common prefix.
 *   - A sliding-window visit keeps a private ring of Inkling2VisitKv::ring_blocks blocks per slot:
 *     position p lives in ring block (p >> 4) % ring_blocks, so the ring always holds the newest
 *     16 * ring_blocks positions and never grows with the context.
 */

/* Ring blocks of a sliding window: it spans at most ceil(window / 16) + 1 blocks; capped by the context. */
uint32_t inkling2_swa_ring_blocks(uint32_t sliding_window, uint32_t max_seq_len);

/* A sliding layer with a window keeps its K / V in a private ring; every other layer is table-addressed. */
inline bool inkling2_layer_uses_ring(const Inkling2Params &ik, uint32_t layer)
{
	return ik.is_swa(layer) && ik.sliding_window > 0u;
}

/* Visits of physical layer `layer` per token: loop_passes inside the core, one outside it. */
inline uint32_t inkling2_layer_visits(const Inkling2Params &ik, uint32_t layer)
{
	return (layer >= ik.loop_start && layer < ik.loop_end && ik.loop_passes > 1u) ? ik.loop_passes : 1u;
}

struct Inkling2VisitKv {
	bool     owned       = false; /* the backend's layer range owns this visit */
	uint32_t window      = 0u;    /* attention window in tokens (0: the whole context) */
	uint32_t ring_blocks = 0u;    /* sliding visit: private ring per slot; 0: addressed through the pool table */
	uint32_t phys_blocks = 0u;    /* blocks in the visit's K array and in its V array */
};

/*
 * Payload layout of a StateSnapshot of an Inkling 2 backend: one StateSnapshotHeader (v2, the backend's
 * magic, mtp / experts_only zero) followed, for every owned visit in schedule order, by
 *   K     [n_rows][kv_head][k_row_bytes]   token-major, positions [pos_start, pos_start + n_rows)
 *   V     [n_rows][kv_head][v_row_bytes]
 *   conv  F32 [conv_channels][kernel - 1], oldest tap first
 * A full visit stores every row [0, seq_len); a sliding visit only the trailing min(seq_len, window)
 * rows, which is all a later token can attend to. The same bytes serve every backend.
 */
struct Inkling2SnapshotVisit {
	uint32_t visit       = 0u;
	bool     swa         = false; /* sliding visit: its rows live in the slot's ring */
	uint32_t pos_start   = 0u;
	uint32_t n_rows      = 0u;
	size_t   k_offset    = 0u;
	size_t   v_offset    = 0u;
	size_t   conv_offset = 0u;
};

struct Inkling2SnapshotLayout {
	size_t                             total_bytes = 0u; /* header + every entry */
	size_t                             conv_bytes  = 0u; /* of one visit */
	std::vector<Inkling2SnapshotVisit> visits;
};

/*
 * Layout of the snapshot of `seq_len` tokens of the visits whose physical layer is in
 * [layer_start, layer_end). Returns -EINVAL for a KV type the head dimension cannot hold.
 */
int inkling2_snapshot_layout(const ModelConfig &cfg,
			     const std::vector<Inkling2Visit> &schedule,
			     uint32_t layer_start,
			     uint32_t layer_end,
			     uint32_t seq_len,
			     KvCacheType kv_type_k,
			     KvCacheType kv_type_v,
			     Inkling2SnapshotLayout &out);

/* Validated capture / restore plan handed to a backend's device copies. */
struct Inkling2SnapshotPlan {
	StateSnapshotHeader    hdr{};
	Inkling2SnapshotLayout layout;
	uint32_t               copy_seq       = 0u; /* tokens captured / restored */
	uint32_t               skip_kv_blocks = 0u; /* restore: leading full-visit blocks shared copy-on-write */
};

/*
 * Rows a restore writes for one entry: a sliding visit rewrites its whole stored window, a full visit
 * only the rows beyond the `skip_kv_blocks` leading blocks it already shares.
 */
void inkling2_restore_span(const Inkling2SnapshotVisit &v,
			   uint32_t skip_kv_blocks,
			   uint32_t &pos_start,
			   uint32_t &n_rows);

/*
 * Everything a backend needs to know about its paged KV without owning any device memory: the
 * per-visit geometry, the KvBlockPool of the full visits and the snapshot framing. Backends allocate
 * one K array and one V array of visit(v).phys_blocks blocks per owned visit, plus one convolution
 * history per slot and visit, and run the kernels / copies this class plans.
 */
class Inkling2KvState {
public:
	/*
	 * Validates `kv` for the model (-EINVAL: bad sizes, unknown KV types, quantized types on a head
	 * dimension that is not a multiple of 32) and builds the geometry for visits owned by layers
	 * [layer_start, layer_end). A failed call leaves the state cleared.
	 */
	int  configure(const ModelConfig &cfg,
		       const std::vector<Inkling2Visit> &schedule,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       const KvPoolConfig &kv);
	void clear();
	bool configured() const { return configured_; }

	uint32_t               n_visits() const { return static_cast<uint32_t>(visits_.size()); }
	const Inkling2VisitKv &visit(uint32_t v) const { return visits_[v]; }
	uint32_t               n_kv_heads() const { return n_kv_heads_; }
	uint32_t               head_dim() const { return head_dim_; }
	KvCacheType            type_k() const { return type_k_; }
	KvCacheType            type_v() const { return type_v_; }
	size_t                 k_row_bytes() const { return k_row_bytes_; }
	size_t                 v_row_bytes() const { return v_row_bytes_; }
	uint32_t               max_slots() const { return max_slots_; }
	uint32_t               max_seq_len() const { return max_seq_len_; }
	size_t                 conv_bytes() const { return conv_bytes_; }
	/* Byte size of the K / V array of owned visit `v` (0 for a visit the backend does not own). */
	uint64_t               visit_k_bytes(uint32_t v) const;
	uint64_t               visit_v_bytes(uint32_t v) const;

	/* True when an owned full-attention visit exists, i.e. when the block pool is in use. */
	bool                   has_pool() const { return has_pool_; }
	KvBlockPool           &pool() { return pool_; }
	const KvBlockPool     &pool() const { return pool_; }
	/* Does the visit range [v_start, v_end) contain an owned full-attention visit? */
	bool                   range_has_pool_visit(uint32_t v_start, uint32_t v_end) const;

	/* Block of pool / ring `visit` holding position `pos` of `slot`: kInvalidKvBlock when unmapped. */
	uint32_t               phys_block(uint32_t visit, uint32_t slot, uint32_t pos) const;

	/*
	 * Forward-path write guards for full visits: every block of [pos, pos + n_tokens) already in the
	 * slot must be private (never a sealed or shared block: -EINVAL), and the slot grows to cover the
	 * range (-ENOSPC when the pool cannot supply it). No-ops without a pool.
	 */
	int                    ensure_writable(uint32_t slot, uint32_t pos, uint32_t n_tokens);
	int                    ensure_writable_batch(const BatchItem *items, uint32_t n_items);

	/* ComputeBackend paged-KV surface (no-ops without a pool). */
	bool        can_reserve(const BatchItem *items, uint32_t n_items) const;
	int         reserve(const BatchItem *items, uint32_t n_items);
	uint32_t    count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const;
	int         match_and_pin_prefix_blocks(uint32_t slot, const int32_t *token_ids, uint32_t n_tokens,
						uint32_t &matched_tokens_out);
	int         commit_full_blocks(uint32_t slot, const int32_t *all_token_ids, uint32_t pos_start,
				       uint32_t n_tokens);
	void        truncate_slot(uint32_t slot, uint32_t keep_blocks);
	KvPoolStats stats() const;
	void        release_slot(uint32_t slot);
	void        release_all();

	/*
	 * Capture: checks that `slot` holds every block of [0, seq_len) and frames the snapshot. Restore
	 * validates the snapshot against this backend (magic, layer range, KV types, exact payload size)
	 * and `skip_kv_blocks`, then atomically prepares the slot's pool blocks (-ENOSPC leaves the
	 * pool untouched) before the backend writes any bytes. A snapshot only restores at the length it
	 * captured: the short-convolution history cannot be rewound.
	 */
	int plan_capture(uint32_t slot, uint32_t seq_len, uint32_t magic, Inkling2SnapshotPlan &out) const;
	int begin_restore(uint32_t slot,
			  const StateSnapshot &snap,
			  uint32_t magic,
			  uint32_t restore_seq_len,
			  uint32_t skip_kv_blocks,
			  Inkling2SnapshotPlan &out);

private:
	bool                         configured_ = false;
	bool                         has_pool_   = false;
	ModelConfig                  cfg_;
	std::vector<Inkling2Visit>   schedule_;
	uint32_t                     layer_start_ = 0u;
	uint32_t                     layer_end_   = 0u;
	uint32_t                     n_kv_heads_  = 0u;
	uint32_t                     head_dim_    = 0u;
	uint32_t                     max_slots_   = 0u;
	uint32_t                     max_seq_len_ = 0u;
	KvCacheType                  type_k_      = KvCacheType::F16;
	KvCacheType                  type_v_      = KvCacheType::F16;
	size_t                       k_row_bytes_ = 0u;
	size_t                       v_row_bytes_ = 0u;
	size_t                       conv_bytes_  = 0u;
	std::vector<Inkling2VisitKv> visits_;
	KvBlockPool                  pool_;
};

/*
 * Moves rows [pos_start, pos_start + n_rows) of one slot between the K / V arrays of a visit (host-visible
 * memory) and token-major host buffers ([row][kv_head][row_bytes], row 0 = position pos_start): `read`
 * gathers the paged rows into the host buffers, `write` scatters host rows into the paged arrays.
 * -EINVAL when a position has no block.
 */
int inkling2_read_visit_rows(const Inkling2KvState &kv,
			     uint32_t visit,
			     uint32_t slot,
			     uint32_t pos_start,
			     uint32_t n_rows,
			     const uint8_t *pool_k,
			     const uint8_t *pool_v,
			     uint8_t *host_k,
			     uint8_t *host_v);
int inkling2_write_visit_rows(const Inkling2KvState &kv,
			      uint32_t visit,
			      uint32_t slot,
			      uint32_t pos_start,
			      uint32_t n_rows,
			      uint8_t *pool_k,
			      uint8_t *pool_v,
			      const uint8_t *host_k,
			      const uint8_t *host_v);

/*
 * Device bytes of the K and V arrays of every visit of physical layer `layer` (one pool-sized array
 * pair per full visit, one ring per slot for a sliding one); `pool_blocks` is the full visits' pool.
 */
uint64_t inkling2_layer_kv_bytes(const ModelConfig &cfg,
				 uint32_t layer,
				 uint32_t max_slots,
				 uint32_t max_seq_len,
				 uint32_t pool_blocks,
				 KvCacheType kv_type_k,
				 KvCacheType kv_type_v);

struct Inkling2LayerWeights {
	bool     swa        = false;
	uint32_t rel_extent = 0u; /* bias table rows (sliding_window or rel_extent) */

	/* Attention projections, TensorView dims = [in, out] */
	TensorView wq;      /* [d, H * hd] */
	TensorView wk;      /* [d, Hkv * hd] */
	TensorView wv;      /* [d, Hkv * hd] */
	TensorView wo;      /* [H * hd, d] */
	TensorView wgate;   /* [d, H * hd]: sigmoid output gate */
	TensorView wrel;    /* [d, H * rel_dim]: relative states */
	TensorView wsink;   /* [d, H]: per-token sink logits */
	TensorView k_conv_proj; /* full layers: [d, kernel * Hkv] dynamic taps */
	TensorView v_conv_proj;

	std::vector<float> attn_norm;  /* sliding layers */
	std::vector<float> q_inp_norm; /* full layers */
	std::vector<float> k_inp_norm;
	std::vector<float> v_inp_norm;
	std::vector<float> q_clip;     /* [H][hd] per-channel scale before the L2 clip */
	std::vector<float> rel_clip;   /* [H][rel_dim] */
	std::vector<float> rel_bias;   /* [rel_extent][rel_dim] */
	std::vector<float> k_conv;     /* [Hkv * hd][kernel], tap kernel-1 = current token */
	std::vector<float> v_conv;
	std::vector<float> attn_post_conv; /* [d][kernel] */
	std::vector<float> ffn_post_conv;

	/* Attention residuals */
	uint32_t           attn_res_nq = 0u;   /* 0 (layer 0), 1 (sliding), 3 (full) */
	std::vector<float> attn_res_query;     /* [attn_res_nq][d] */
	std::vector<float> ffn_res_query;      /* [d] */

	/* MoE */
	std::vector<float> ffn_norm;
	TensorView         router;             /* [d, n_experts] */
	std::vector<float> router_bias;        /* [n_experts] selection bias (zeros if absent) */
	TensorView         gate_up_exps;       /* [d, 2 * d_ff_expert, n_experts]: gate rows then up rows */
	TensorView         down_exps;          /* [d_ff_expert, d, n_experts] */
	std::vector<float> gate_up_scale;      /* [n_experts] per-expert output scale (ones if absent) */
	std::vector<float> down_scale;

	/* Loop core only: cross-pass message queries and controllers */
	bool               has_loop = false;
	std::vector<float> msg_query;                 /* [kInkling2CtrlCount][d] */
	TensorView         ctrl_down[kInkling2CtrlCount];   /* [2d, rank] */
	TensorView         ctrl_gain[kInkling2CtrlCount];   /* [rank, d] */
	TensorView         ctrl_forget[kInkling2CtrlCount]; /* [rank, d] */
};

struct Inkling2Weights {
	TensorView         token_embd;       /* [d, vocab_padded] */
	std::vector<float> token_embd_norm;  /* [d] */
	TensorView         lm_head;          /* [d, vocab_padded] */
	std::vector<float> output_norm;      /* [d] */
	std::vector<float> output_res_query; /* [d] */
	std::vector<Inkling2LayerWeights> layers;

	/* Owns materialized plane bytes of non-zero-copy stores. */
	std::deque<std::vector<std::vector<uint8_t>>> plane_storage;
};

/*
 * Controls which subset of Inkling 2 weights to resolve for single-GPU,
 * layer-split, or expert-split topologies.
 */
struct Inkling2LoadPlan {
	uint32_t layer_start  = 0u;
	uint32_t layer_end    = 0xFFFFFFFFu; /* clamped to cfg.n_layers when 0xFFFFFFFFu */
	bool     load_embed   = true;
	bool     load_head    = true;
	bool     experts_only = false;       /* load only MoE routed experts + per-expert scales */
};

/*
 * Resolve and validate the requested Inkling 2 tensor slice. `out.layers` is
 * always sized to `cfg.n_layers` with only `[layer_start, layer_end)` populated
 * so callers can index directly by physical layer id.
 */
int resolve_inkling2_weights_slice(const ModelStore &store,
				   const ModelConfig &cfg,
				   const Inkling2LoadPlan &plan,
				   Inkling2Weights &out,
				   std::string *err = nullptr);

/*
 * Resolve and validate every Inkling 2 tensor. Matrices are returned as
 * TensorViews with a populated bundle (zero-copy when the store allows it);
 * all small vectors are dequantized to FP32. The store must outlive `out`.
 */
int resolve_inkling2_weights(const ModelStore &store,
			     const ModelConfig &cfg,
			     Inkling2Weights &out,
			     std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_INKLING2_MODEL_H */
