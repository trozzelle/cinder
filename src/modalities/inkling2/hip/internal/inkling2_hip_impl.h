/*
 * Cinder: modalities/inkling2/hip/internal/inkling2_hip_impl.h
 *
 * Private implementation declarations for src/modalities/inkling2/hip/.
 * Never include outside src/modalities/inkling2/.
 */
#ifndef CINDER_MODALITIES_INKLING2_HIP_INTERNAL_INKLING2_HIP_IMPL_H
#define CINDER_MODALITIES_INKLING2_HIP_INTERNAL_INKLING2_HIP_IMPL_H

#include "backend/common/backend.h"
#include "backend/hip/hip_graph_cache.h"
#include "backend/hip/hip_runtime.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"
#include "core/moe_grouping.h"
#include "core/scope_types.h"
#include "modalities/inkling2/inkling2_model.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
namespace inkling2_hip_detail
{

constexpr int kHipMemcpyHostToDevice = 1;
constexpr int kHipMemcpyDeviceToHost = 2;
constexpr int kHipMemcpyDeviceToDevice = 3;

struct GpuRuntimeSpec {
	BackendKind kind;
	GpuRuntimeFlavor flavor;
	uint32_t snap_magic;
	const char *tag;
	const char *graph_label;
	bool (*graph_disabled_by_env)();
	HipGraphApi (*load_graph_api)(void *);
};

const GpuRuntimeSpec &hip_runtime_spec();
const GpuRuntimeSpec &cuda_runtime_spec();

/* -------------------------------------------------------------------------- */
/* Kernel contract constants (engine/kernels/inkling2_ops.hip)                */
/* -------------------------------------------------------------------------- */

constexpr float kMixNormEps = 1e-6f;   /* depth-mix and controller RMS norms */
constexpr uint32_t kMaxStates = 64u;   /* INK2_MAX_STATES */
constexpr uint32_t kMaxHeadDim = 256u; /* INK2_MAX_HD */
constexpr uint32_t kMaxRelDim = 64u;   /* INK2_MAX_REL */
constexpr uint32_t kMaxExperts = 512u; /* INK2_MAX_EXPERTS */
constexpr uint32_t kMaxTopK = 32u;     /* INK2_MAX_TOPK */
constexpr uint32_t kNormBlock = 256u;  /* ink2_rmsnorm / ink2_mix / ink2_ctrl_concat workgroup */
constexpr uint32_t kEltBlock = 256u;   /* elementwise / conv / commit kernels */
constexpr uint32_t kAttnBlock = 128u;  /* ink2_attention / ink2_qkrv_prep / ink2_router workgroup */
constexpr uint32_t kScratchAlign = 256u;
constexpr uint32_t kScratchGrain = 64u;                     /* scratch token capacity granularity */
constexpr size_t kInk2H2DChunkBytes = 128u * 1024u * 1024u; /* <= 256 MiB DART staging chunk */
constexpr uint32_t kMoeGroupTileM = 64u;                    /* matches WMMA_BM */
constexpr uint32_t kMoeGroupMaxLocalExperts = 512u;         /* matches MOE_GROUP_MAX_LOCAL */

inline uint64_t align_up(uint64_t v, uint64_t a)
{
	return (v + a - 1u) / a * a;
}

inline unsigned int grid_for(uint64_t count, uint32_t block)
{
	return static_cast<unsigned int>((count + block - 1u) / block);
}

/* Device weights of one physical layer (shared by every visit of that layer). */
struct HipInkLayer {
	bool swa = false;
	bool has_loop = false;
	uint32_t rel_extent = 0u;
	uint32_t attn_res_nq = 0u;

	HipWeight wq, wk, wv, wo, wgate, wrel, wsink, k_conv_proj, v_conv_proj, router;
	HipExpertWeight gate_up, down;
	HipWeight ctrl_down[kInkling2CtrlCount];
	HipWeight ctrl_gain[kInkling2CtrlCount];
	HipWeight ctrl_forget[kInkling2CtrlCount];

	float *in_norm_w =
		nullptr; /* [3][d]: attn_norm x3 (SWA), or [q; k; v] input norms (full) */
	float *q_clip = nullptr;
	float *rel_clip = nullptr;
	float *rel_bias = nullptr;
	float *k_conv = nullptr;
	float *v_conv = nullptr;
	float *attn_post_conv = nullptr;
	float *ffn_post_conv = nullptr;
	float *attn_res_query = nullptr;
	float *ffn_res_query = nullptr;
	float *ffn_norm = nullptr;
	float *router_bias = nullptr;
	float *gate_up_scale = nullptr;
	float *down_scale = nullptr;
	float *msg_query = nullptr;

	std::vector<float> host_down_scale; /* [n_experts] for split-MoE wire weight scaling */
	bool down_scale_is_ones = true;
};

/* Cross-visit depth-residual and loop-pass metadata mirroring Inkling2CpuBackend::DepthState. */
struct HipDepthCursor {
	uint32_t nb = 0u;
	uint32_t n_bank = 0u;
	bool has_prelude_x = false;
	bool has_bank = false;
};

/* Byte layout of one slot's state arena: the short-convolution histories of the owned visits, back to back.
 * K / V are not per slot: every visit keeps one K and one V array (kv_k_ / kv_v_) of 16-token blocks, indexed
 * through the visit's ring or the pool's block table. */
struct HipVisitState {
	size_t conv_off = 0u;
};

/* Device scratch carved out of one allocation; widths are per token, `cap` tokens deep. */
struct HipScratch {
	uint32_t cap = 0u;
	void *base = nullptr;

	float *x = nullptr;           /* [cap][d]           residual stream */
	float *prelude_x = nullptr;   /* [cap][d]           stream at the end of the prelude */
	float *blocks = nullptr;      /* [max_blocks][cap][d] normalized block states */
	float *bank = nullptr;        /* [max_bank][cap][d] previous-pass blocks (messages) */
	float *bank_out = nullptr;    /* [cap][d]           previous-pass stream (messages) */
	float *msgs = nullptr;        /* [4][cap][d]        cross-pass messages */
	float *mix = nullptr;         /* [3][cap][d]        attention depth mixes */
	float *in = nullptr;          /* [3][cap][d]        Q / K / V attention inputs */
	float *ctrl_g = nullptr;      /* [cap][2d]          controller input */
	float *ctrl_low = nullptr;    /* [cap][rank] */
	float *ctrl_gain = nullptr;   /* [cap][d] */
	float *ctrl_forget = nullptr; /* [cap][d] */
	float *q = nullptr;           /* [cap][H hd] */
	float *k = nullptr;           /* [cap][Hkv hd] */
	float *v = nullptr;           /* [cap][Hkv hd] */
	float *kc = nullptr;          /* [cap][Hkv hd]      convolved K */
	float *vc = nullptr;          /* [cap][Hkv hd]      convolved V */
	float *rel = nullptr;         /* [cap][H rel_dim] */
	float *sink = nullptr;        /* [cap][H] */
	float *gate = nullptr;        /* [cap][H hd] */
	float *dyn_k = nullptr;       /* [cap][K Hkv]       dynamic conv taps */
	float *dyn_v = nullptr;       /* [cap][K Hkv] */
	uint8_t *kstage =
		nullptr; /* [cap][Hkv][k_row_bytes] chunk K rows in the cache row format */
	uint8_t *vstage =
		nullptr;      /* [cap][Hkv][v_row_bytes] chunk V rows in the cache row format */
	float *att = nullptr; /* [cap][H hd] */
	float *o = nullptr;   /* [cap][d]           attention output projection */
	float *o2 = nullptr;  /* [cap][d]           ... after the post-convolution */
	float *f = nullptr;   /* [cap][d]           FFN input / final head input */
	float *router_logits = nullptr; /* [cap][E] */
	int32_t *ids = nullptr;         /* [cap][top_k] */
	float *wts = nullptr;           /* [cap][top_k] */
	float *moe_act = nullptr;       /* [cap][top_k][d_ff_expert] */
	float *moe_out = nullptr;       /* [cap][d] */
	float *moe_out2 = nullptr;      /* [cap][d] */
	float *emb = nullptr;           /* [cap][d]           embedding rows before the norm */
	int32_t *token_ids = nullptr;   /* [cap] */

	/* Token-grouped MoE prefill buffers (zero-sync counting sort + WMMA tiles) */
	uint32_t *moe_expert_offsets = nullptr;   /* [n_local + 1] */
	uint32_t *moe_sorted_tok_idx = nullptr;   /* [cap * top_k] */
	uint32_t *moe_tok_slot_map = nullptr;     /* [cap * top_k] */
	MoeGroupTileDesc *moe_tile_map = nullptr; /* [max_tiles] */
	uint32_t *moe_tile_count = nullptr;       /* [1] */
	float *moe_sorted_x = nullptr;            /* [cap * top_k * d] (aliases sorted_out) */
	uint32_t moe_group_n_local = 0u;
};

class Inkling2HipBackend final : public ComputeBackend, private ScopeCapability
{
public:
	explicit Inkling2HipBackend(const GpuRuntimeSpec &spec = hip_runtime_spec());
	~Inkling2HipBackend() override;
	int init(const std::string &lib_path, const std::string &code_path,
	         const HipQuantOps *extra_ops, void *extra_state);
	BackendKind kind() const override;
	std::string device_name() const override;
	ScopeCapability *scope_capability() override;
	uint64_t total_vram_bytes() const override;
	/* HIP has no Metal 4 MPP path: Auto, Scalar and Wmma are accepted, Mpp fails fast. */
	int set_matmul_path(MatmulPath path) override;
	MatmulPath active_matmul_path() const override;
	/*
	 * HIP Graph decode capture for this backend only (EngineOptions::enable_hip_graph); CINDER_NO_HIP_GRAPH=1 when
	 * the backend was created takes it away for good. Switching it off destroys every recorded graph and keeps
	 * decode on the eager launches.
	 */
	void set_hip_graph_enabled(bool enabled) override;
	const struct macrdna_metal_hip_fns *hip_alloc_fns() const override;
	int bind_thread() override;
	int load_model(const ModelStore &store, const ModelConfig &cfg, uint32_t layer_start,
	               uint32_t layer_end, bool load_embed, bool load_head,
	               const ExpertSlice &slice) override;
	int alloc_state_paged(const KvPoolConfig &kv) override;
	uint32_t max_slots() const override;
	/* ---- paged KV pool surface (full-attention visits) ---- */

	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override;
	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override;
	uint32_t count_matching_prefix_blocks(const int32_t *token_ids,
	                                      uint32_t n_tokens) const override;
	int match_and_pin_prefix_blocks(uint32_t slot_id, const int32_t *token_ids,
	                                uint32_t n_tokens, uint32_t &matched_tokens_out) override;
	int commit_full_kv_blocks(uint32_t slot_id, const int32_t *all_token_ids,
	                          uint32_t pos_start, uint32_t n_tokens) override;
	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override;
	KvPoolStats kv_pool_stats() const override;
	/* ---- prefix snapshots: per-visit K / V rows (the window tail on sliding visits) + short-convolution taps ---- */

	int capture_state_snapshot_slot(uint32_t slot_id, uint32_t seq_len,
	                                uint32_t /*mtp_seq_len*/, StateSnapshot &out) override;
	int restore_state_snapshot_slot(uint32_t slot_id, const StateSnapshot &snap,
	                                uint32_t restore_seq_len, uint32_t skip_kv_blocks) override;
	void reset_slot(uint32_t slot_id) override;
	void reset_state() override;
	int snapshot_recurrent_state() override;
	int rollback_recurrent_state() override;
	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override;
	int run_layer_range_slot(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id,
	                         uint32_t pos, uint32_t n_tokens) override;
	int run_layer_range_batched(uint32_t layer_start, uint32_t layer_end,
	                            const BatchItem *items, uint32_t n_items) override;
	int final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only,
	                           float *logits_out) override;
	/* Embedding rows: depth head and output norm of every token, before lm_head and the logit softcap. */
	int extract_last_hidden(uint32_t n_tokens, float *out_hidden) override;
	void set_scope_context(const scope::ScopePlan *plan,
	                       scope::ScopeStepCapture *capture) override;
	void set_scope_context_batched(const scope::ScopePlan *const *plans,
	                               scope::ScopeStepCapture *const *captures,
	                               uint32_t n_items) override;
	int collapse_hc_hidden(const float *res_rows, uint32_t n_rows, float *d_model_out) override;
	int project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows,
	                             float *logits_out) override;
	/* Depth mix of the final residual stream with every block state, with fused output RMSNorm, into s_.f. */
	int run_depth_head(uint32_t first, uint32_t n_out);
	/*
	 * Zero-copy / host-staged Inkling2BoundaryState transport for visit-aware layer-split:
	 * serializes Inkling2BoundaryHeader + x + blk[0..nb) + optional prelude_x
	 * + optional (bank[0..n_bank) + bank_out), matching Inkling2CpuBackend byte-for-byte.
	 */
	int write_hidden_to_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
	                           uint32_t n_tokens, bool wire_f32) override;
	int read_hidden_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
	                            uint32_t n_tokens, bool wire_f32) override;
	/* ------------------------------------------------------------------ */
	/* Dual-GPU MoE expert-split primitives (visit-indexed)               */
	/* ------------------------------------------------------------------ */

	int run_layer_split_moe_begin_slot(uint32_t visit, uint32_t slot_id, uint32_t pos,
	                                   uint32_t n_tokens, uint32_t remote_exp_start,
	                                   uint32_t remote_exp_end, macrdna_metal_buf_t *shared,
	                                   size_t in_offset, size_t route_offset, bool wire_f32,
	                                   uint32_t *out_remote_active) override;
	int run_layer_split_moe_begin_batched(uint32_t visit, const BatchItem *items,
	                                      uint32_t n_items, uint32_t remote_exp_start,
	                                      uint32_t remote_exp_end, macrdna_metal_buf_t *shared,
	                                      size_t in_offset, size_t route_offset, bool wire_f32,
	                                      uint32_t *out_remote_active) override;
	int run_layer_split_moe_local(uint32_t visit, uint32_t n_tokens) override;
	int run_layer_split_moe_finish(uint32_t visit, uint32_t n_tokens,
	                               macrdna_metal_buf_t *shared, size_t out_offset,
	                               bool has_remote, bool wire_f32) override;
	int run_moe_experts_from_shared(uint32_t visit, uint32_t n_tokens,
	                                macrdna_metal_buf_t *shared, size_t in_offset,
	                                size_t route_offset, size_t out_offset,
	                                bool wire_f32) override;
	size_t layer_state_bytes(uint32_t, uint32_t) const override;
	int export_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *,
	                            size_t) override;
	int import_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *,
	                            size_t) override;
	int sync() override;

private:
	const char *log_component() const;
	/* ------------------------------------------------------------------ */
	/* HIP runtime helpers                                                */
	/* ------------------------------------------------------------------ */

	struct DevPool {
		std::vector<void *> ptrs;
	};
	/* Every device allocation belongs to exactly one pool so a failed phase frees all of it. */
	void *alloc_in(DevPool &pool, size_t bytes);
	void *alloc_zero(DevPool &pool, size_t bytes);
	/*
	 * Drains in-flight work first: nothing may still read a buffer that is about to be freed. A failed
	 * drain is dropped here (destructor, load and state teardown); the growth paths that run while a
	 * forward may be in flight call sync() themselves and propagate its result before freeing.
	 */
	void free_pool(DevPool &pool);
	/* Releases one allocation of `pool`; a pointer the pool does not own is never handed to hipFree. */
	void free_one(DevPool &pool, void *ptr);
	int memcpy_async(void *dst, const void *src, size_t bytes, int kind) const;
	int memset_async(void *dst, int value, size_t bytes) const;
	/*
	 * Single device allocation in R9700 GDDR6, streamed H2D in <= 128 MiB synchronized chunks so
	 * large expert weight planes stay within Apple's DART staging window. The host source can be
	 * released as soon as this returns.
	 */
	int upload_raw(DevPool &pool, const void *data, size_t bytes, void *&out_ptr);
	int launch_kernel(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int gz,
	                  unsigned int bx, unsigned int by, unsigned int bz,
	                  unsigned int shared_bytes, void **params) const;
	/* Every argument must have exactly the kernel parameter's type (u32 / u64 / f32 / pointer). */
	template <typename... Args>
	int launch(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int bx,
	           Args... args) const
	{
		void *params[] = {static_cast<void *>(&args)...};
		return launch_kernel(fn, gx, gy, 1u, bx, 1u, 1u, 0u, params);
	}
	/* ------------------------------------------------------------------ */
	/* HIP Graph decode capture                                           */
	/* ------------------------------------------------------------------ */

	/*
	 * A single-token decode step replays as one graph: every kernel in it is a static launch, and the
	 * two position-dependent ones (fused Q / K / R / V commit, attention) read DecodeStepArgs.
	 */
	bool graph_decode_eligible(uint32_t n_tokens) const;
	/*
	 * A depth cursor as one word (block counts stay far below 256): the start shape of a graph key and
	 * the end state a replay restores.
	 */
	static uint32_t pack_depth_cursor(const HipDepthCursor &c);
	static HipDepthCursor unpack_depth_cursor(uint64_t word);
	/* Uploads the step's DecodeStepArgs: an ordinary async copy, never part of a recording. */
	int upload_step_args(uint32_t pos, uint32_t slot_id);
	/*
	 * One single-token decode step of a visit range through the graph cache: DecodeStepArgs go to the
	 * device first, then the whole forward replays as one graph, recorded by the first step with this
	 * key. Without a usable graph the cache runs the same indirect kernels eagerly. `cur` is the depth
	 * cursor before the range on entry and after it on return; a replay restores the end state the
	 * recording left.
	 */
	int run_visit_range_graphed(uint32_t slot, uint32_t pos, uint32_t v_start, uint32_t v_end,
	                            HipDepthCursor &cur);
	/*
	 * Destroys every cached graph. A graph freezes buffer and weight pointers, kernel choices and the
	 * slot / visit range it ran, so it cannot outlive a change to any of them.
	 */
	void invalidate_graphs();
	static bool is_cuda_symbol_missing(hipError_t hrc, hipFunction_t fn);
	int get_kernel(const char *name, hipFunction_t &out, bool optional = false);
	static int get_kernel_thunk(void *ctx, const char *name, hipFunction_t &out);
	static int get_optional_kernel_thunk(void *ctx, const char *name, hipFunction_t &out);
	static int launch_kernel_thunk(void *ctx, hipFunction_t fn, unsigned int gx,
	                               unsigned int gy, unsigned int gz, unsigned int bx,
	                               unsigned int by, unsigned int bz, unsigned int shared_bytes,
	                               void **params);
	/*
	 * Handler-owned device tables (ADR 0002 section 7: allocated in load_functions, freed by the handler's
	 * reset()) live in registry_pool_, which load_model() / clear_model() never release.
	 */
	static int alloc_upload_thunk(void *ctx, const void *src, size_t nbytes, void *&out_dev);
	static int alloc_dev_thunk(void *ctx, size_t nbytes, void *&out_dev);
	static void free_dev_thunk(void *ctx, void *dev_ptr);
	HipQuantLaunchCtx quant_launch_ctx() const;
	int resolve_kernels();
	/*
	 * The indirect decode kernels HIP Graph capture needs. They are optional: an HSACO built without
	 * them runs decode eagerly, so a missing one is not an error.
	 */
	bool resolve_graph_kernels();
	/* ------------------------------------------------------------------ */
	/* Kernel wrappers (argument order and types mirror inkling2_ops.hip) */
	/* ------------------------------------------------------------------ */

	uint64_t blk_stride() const;
	int k_rmsnorm(const float *x, const float *w, float *out, uint32_t rows, uint32_t dim,
	              float eps) const;
	/* out[qi * out_qstride + t * d + i] = depth mix of block slots 0..nb-1 and rms(cur[t]), with optional fused RMSNorm. */
	int k_mix(const float *blocks, uint64_t stride, uint32_t nb, const float *cur,
	          const float *queries, const float *norm_w, float *out, uint64_t out_qstride,
	          uint32_t n, uint32_t nq, uint32_t d, float eps, float norm_eps) const;
	int k_copy_bank(const float *src, float *dst, uint64_t stride, uint32_t span_elems,
	                uint32_t n_bank) const;
	int k_ctrl_concat(const float *cur, const float *msg, float *g, uint32_t n,
	                  uint32_t d) const;
	int k_ctrl_apply(const float *cur, const float *msg, const float *gain, const float *forget,
	                 float *out, uint32_t count) const;
	int k_conv(const float *in, const float *w, const float *dyn, float *hist, float *out,
	           uint32_t n, uint32_t channels, uint32_t kernel, uint32_t dyn_heads) const;
	int k_residual_merge(float *x, const float *o, uint32_t count, uint32_t replace) const;
	int k_softcap(float *z, uint64_t count, float cap) const;
	/* Y[t][r] = W[r] . X[t] through the format-dispatched matmul. */
	int mm(const float *x, uint32_t n, const HipWeight &w, float *y) const;
	/* ------------------------------------------------------------------ */
	/* Model validation and upload                                        */
	/* ------------------------------------------------------------------ */

	/* Kernel bounds and the attention-residual block bookkeeping of the visit schedule. */
	int validate_config(const ModelConfig &cfg, uint32_t &max_blocks, uint32_t &n_bank) const;
	int upload_matrix(const TensorView &tv, HipWeight &out);
	/* Expert slice [exp_start, exp_end) of a [K, R, E] stack. */
	int upload_experts(const TensorView &tv, uint32_t exp_start, uint32_t exp_end,
	                   HipExpertWeight &out);
	/* Empty vectors (absent optional tensors) stay null. */
	int upload_vec(const std::vector<float> &v, float *&dst);
	int upload_layer(const Inkling2LayerWeights &src, HipInkLayer &dst);
	int upload_model(const Inkling2Weights &w);
	void clear_model();
	/* ------------------------------------------------------------------ */
	/* Per-slot state and scratch                                         */
	/* ------------------------------------------------------------------ */

	void clear_state();
	/* Zeroes the short-convolution history of one slot; K / V rows need no reset: they are written before they are read. */
	void zero_conv_history(uint32_t slot_id);
	/*
	 * Mirrors the host block table of the full-attention visits into block_table_buf_: one async copy per dirty
	 * slot range, never part of a graph recording. The graphs read the table when they replay, so a table that
	 * grows needs no new recording. The host staging copy is only rewritten once the previous upload has landed.
	 */
	int sync_block_tables();
	/*
	 * Before a pass over the visits [v_start, v_end): their full-attention visits write positions
	 * [pos, pos + n_tokens) of `slot`, so the slot's table must cover them through blocks only it owns (-EINVAL for a
	 * sealed or shared block, -ENOSPC when the pool is exhausted; nothing changes on failure) and the device table
	 * must hold them. Both happen here, outside any graph recording.
	 */
	int prepare_kv_blocks(uint32_t v_start, uint32_t v_end, uint32_t slot, uint32_t pos,
	                      uint32_t n_tokens);
	int prepare_kv_blocks_batched(uint32_t v_start, uint32_t v_end, const BatchItem *items,
	                              uint32_t n_items);
	/* Blocks of K / V a snapshot copy stages on the host per round trip. */
	static constexpr uint32_t kSnapStageBlocks = 128u;
	/*
	 * One visit of a capture: rows [pos_start, pos_start + n_rows) of the slot gathered token-major into the payload
	 * (K at sv.k_offset, V at sv.v_offset) and the slot's convolution history copied behind them. The device arrays
	 * are paged, so whole blocks are staged on the host first and the rows picked out of those images; the history
	 * copy is only queued, the caller drains the stream.
	 */
	int read_visit_snapshot(uint32_t slot_id, const Inkling2SnapshotVisit &sv,
	                        size_t conv_bytes, uint8_t *payload, std::vector<uint8_t> &stage_k,
	                        std::vector<uint8_t> &stage_v);
	/*
	 * One visit of a restore: rows [pos0, pos0 + rows) of the payload scattered into the slot's blocks and its
	 * convolution history uploaded. Whole block images are built on the host (rows the snapshot does not carry stay
	 * zero: a later token writes them before it reads them) and uploaded block by block; blocks below pos0, shared
	 * copy-on-write with other slots, are never touched. The stream is drained after every staged round trip, so
	 * the staging buffers can be rewritten, and by the caller at the end.
	 */
	int write_visit_snapshot(uint32_t slot_id, const Inkling2SnapshotVisit &sv, uint32_t pos0,
	                         uint32_t rows, size_t conv_bytes, const uint8_t *payload,
	                         std::vector<uint8_t> &stage_k, std::vector<uint8_t> &stage_v);
	void clear_scratch();
	int ensure_wire_f16_buf(size_t bytes);
	int ensure_steer_buf(size_t bytes);
	int ensure_scratch(uint32_t n_tokens);
	int ensure_logits(size_t bytes);
	int copy_logits_d2h(uint32_t n_rows, uint32_t vocab, uint32_t stride, float *logits_out,
	                    std::vector<float> &staged);
	/* ------------------------------------------------------------------ */
	/* Shared-slab wire conversion helpers                                */
	/* ------------------------------------------------------------------ */

	int enqueue_export_f32_to_shared(float *src_f32, size_t n_elems,
	                                 const struct macrdna_metal_buf_info &info,
	                                 size_t byte_offset, bool wire_f32);
	int enqueue_import_f32_from_shared(const struct macrdna_metal_buf_info &info,
	                                   size_t byte_offset, float *dst_f32, size_t n_elems,
	                                   bool wire_f32);
	/* ------------------------------------------------------------------ */
	/* Visit-range, depth-state, and split-MoE helpers                    */
	/* ------------------------------------------------------------------ */

	bool owns_full_stack() const;
	void clear_split_state();
	/*
	 * Resolve [arg_start, arg_end) to visit indices [v_start, v_end).
	 *
	 * Compatibility sentinel: when this backend owns the full physical stack
	 * (`owns_full_stack() == true`), callers using the single-GPU convention
	 * `(0, cfg_.n_layers)` map to the full visit schedule `[0, n_visits)`.
	 * Partial-stack backends (`!owns_full_stack()`) always interpret
	 * `[arg_start, arg_end)` strictly as visit indices and reject any visit
	 * whose physical layer falls outside `[layer_start_, layer_end_)`.
	 */
	int resolve_visit_range(uint32_t arg_start, uint32_t arg_end, uint32_t &v_start,
	                        uint32_t &v_end) const;
	void prune_dead_loop_state(HipDepthCursor &cur, uint32_t next_v) const;
	int prepare_visit_boundary(HipDepthCursor &cur, uint32_t v, uint32_t n, uint32_t t0,
	                           bool &has_msgs);
	int validate_split_moe_shared(macrdna_metal_buf_t *shared, uint32_t n_tokens,
	                              size_t in_offset, size_t route_offset, bool wire_f32,
	                              struct macrdna_metal_buf_info &info) const;
	int finish_split_moe_route(uint32_t visit, uint32_t phys_layer, uint32_t n_tokens,
	                           uint32_t remote_exp_start, uint32_t remote_exp_end,
	                           const struct macrdna_metal_buf_info &info, size_t in_offset,
	                           size_t route_offset, bool wire_f32, uint32_t *out_remote_active);
	bool use_grouped_moe(const HipInkLayer &lw, uint32_t n_tokens) const;
	int run_moe_local_experts(const HipInkLayer &lw, uint32_t n_tokens, float *f_in,
	                          int32_t *ids, float *wts, float *act, float *moe_out) const;
	/* ------------------------------------------------------------------ */
	/* Forward                                                            */
	/* ------------------------------------------------------------------ */

	int run_visit_range(uint32_t slot, uint32_t pos, uint32_t n, uint32_t t0, uint32_t v_start,
	                    uint32_t v_end, HipDepthCursor &cur, bool use_step_args = false,
	                    const scope::ScopePlan *plan = nullptr,
	                    scope::ScopeStepCapture *cap = nullptr);
	/*
	 * Cross-pass controller: dst = cur - tanh(forget) * cur + tanh(gain) * msg with the gates read
	 * from [rms(cur); rms(msg)]. `dst` may alias `cur`.
	 */
	int control(const float *cur, const float *msg, const HipInkLayer &lw, uint32_t ctrl,
	            uint32_t n, float *dst);
	/* Executes attention, residual update, and pre-MoE depth-mix/norm; leaves FFN input in row t0 of s_.f. */
	int run_visit_pre_moe(uint32_t slot, uint32_t pos, uint32_t n, uint32_t t0, size_t visit,
	                      uint32_t &nb, bool msgs, bool use_step_args = false,
	                      const scope::ScopePlan *plan = nullptr,
	                      scope::ScopeStepCapture *scope_cap = nullptr,
	                      const float *h_before_opt = nullptr);
	int run_visit(uint32_t slot, uint32_t pos, uint32_t n, uint32_t t0, size_t visit,
	              uint32_t &nb, bool msgs, bool use_step_args = false,
	              const scope::ScopePlan *plan = nullptr,
	              scope::ScopeStepCapture *cap = nullptr);
	/* ------------------------------------------------------------------ */
	/* State                                                              */
	/* ------------------------------------------------------------------ */

	GpuRuntimeSpec spec_;
	HipRuntime rt_;
	struct macrdna_metal_hip_fns hip_alloc_fns_{};
	mutable bool stream_dirty_ = false;
	bool token_ids_pending_ = false;
	bool moe_wts_pending_ = false;
	/* HIP Graph decode capture (hip_graph_cache.h) */
	HipGraphDecodeCache graph_cache_;
	bool graph_ready_ =
		false; /* runtime API, indirect kernels and step buffer present, no env veto */
	bool graph_requested_ = true; /* set_hip_graph_enabled (EngineOptions::enable_hip_graph) */
	uint32_t graph_gen_ =
		0u; /* bumped whenever a recorded graph's frozen pointers may change */
	void *d_step_args_ =
		nullptr; /* kDecodeStepArgsBufferBytes of device memory for DecodeStepArgs */
	DecodeStepArgs h_step_args_{};
	bool step_args_pending_ = false; /* the async upload of h_step_args_ is still in flight */

	HipQuantRegistry quant_registry_;
	const HipQuantOps *extra_ops_ =
		nullptr; /* optional additional handler, registered before the kernels load */
	void *extra_state_ = nullptr;
	MatmulPath matmul_path_ = MatmulPath::Auto;
	hipFunction_t fn_rmsnorm_ = nullptr;
	hipFunction_t fn_mix_ = nullptr;
	hipFunction_t fn_copy_bank_ = nullptr;
	hipFunction_t fn_ctrl_concat_ = nullptr;
	hipFunction_t fn_ctrl_apply_ = nullptr;
	hipFunction_t fn_conv_ = nullptr;
	hipFunction_t fn_qkrv_prep_ = nullptr;
	hipFunction_t fn_qkrv_kv_commit_ = nullptr;
	hipFunction_t fn_attention_ = nullptr;
	hipFunction_t fn_kv_commit_ = nullptr;
	hipFunction_t fn_residual_merge_ = nullptr;
	hipFunction_t fn_router_ = nullptr;
	hipFunction_t fn_softcap_ = nullptr;
	hipFunction_t fn_moe_group_ = nullptr;
	hipFunction_t fn_moe_gather_ = nullptr;
	hipFunction_t fn_moe_ungroup_ = nullptr;
	hipFunction_t fn_pack_f16_ = nullptr;
	hipFunction_t fn_unpack_f16_ = nullptr;
	hipFunction_t fn_add_f16_ = nullptr;
	hipFunction_t fn_add_residual_ = nullptr;
	hipFunction_t fn_scope_steer_ = nullptr;
	hipFunction_t fn_qkrv_kv_commit_ind_ = nullptr;
	hipFunction_t fn_attention_ind_ = nullptr;
	DevPool persist_pool_;
	DevPool weight_pool_;
	DevPool state_pool_;
	DevPool scratch_pool_;
	DevPool wire_pool_;
	DevPool steer_pool_;
	DevPool logits_pool_;
	DevPool registry_pool_; /* handler-owned device tables (ADR 0002 section 7), outside the weight teardown */
	void *dummy_buf_ = nullptr;
	bool model_loaded_ = false;
	ModelConfig cfg_;
	std::vector<Inkling2Visit> schedule_;
	uint32_t max_blocks_ = 0u; /* block-state slots per token */
	uint32_t n_bank_ = 0u;     /* previous-pass blocks read by the controllers */
	uint32_t layer_start_ = 0u;
	uint32_t layer_end_ = 0u;
	bool has_embed_ = false;
	bool has_head_ = false;
	bool experts_only_ = false;
	uint32_t exp_start_ = 0u;
	uint32_t exp_end_ = 0u;
	HipWeight token_embd_;
	HipWeight lm_head_;
	float *token_embd_norm_ = nullptr;
	float *output_norm_ = nullptr;
	float *output_res_query_ = nullptr;
	std::vector<HipInkLayer> layers_;
	std::vector<void *>
		slots_; /* one state arena per slot: the convolution histories of the owned visits */
	std::vector<HipVisitState> vstate_;
	size_t conv_bytes_ = 0u; /* one slot's arena */
	uint32_t max_seq_len_ = 0u;
	/* Paged K / V (Inkling2KvState owns the geometry, the block pool and the snapshot framing). */
	Inkling2KvState kv_;
	std::vector<void *> kv_k_; /* per visit: K array of 16-token blocks (null when not owned) */
	std::vector<void *> kv_v_; /* per visit: V array */
	void *block_table_buf_ =
		nullptr; /* device mirror of the pool's block table (full visits) */
	std::vector<uint32_t> host_block_table_; /* staging for its uploads */
	bool block_table_pending_ = false; /* an async copy out of host_block_table_ is in flight */

	HipScratch s_;
	void *wire_f16_buf_ = nullptr;
	size_t wire_f16_bytes_ = 0u;
	void *steer_buf_ = nullptr;
	size_t steer_bytes_ = 0u;
	std::vector<float> host_steer_buf_;
	bool steer_pending_ = false;
	uint32_t n_hidden_ = 0u;
	uint32_t final_blocks_ = 0u;
	uint32_t depth_visit_idx_ = 0u;
	uint32_t depth_n_tokens_ = 0u;
	HipDepthCursor depth_cur_{};
	float *logits_buf_ = nullptr;
	size_t logits_bytes_ = 0u;
	std::vector<int32_t> host_token_ids_;
	/* Transient state across run_layer_split_moe_{begin,local,finish}. */
	uint32_t split_visit_ = 0xFFFFFFFFu;
	uint32_t split_n_tokens_ = 0u;
	bool split_batched_ = false;
	bool split_local_ready_ = false; /* the experts of split_visit_ have run on this backend */
	uint32_t split_slot_id_ = 0u;
	uint32_t split_pos_ = 0u;
	HipDepthCursor
		split_depth_cur_{}; /* cursor after the pending visit's attention half; committed by finish */
	std::vector<BatchItem> split_batch_items_;
	std::vector<int32_t> host_moe_ids_;
	std::vector<float> host_moe_weights_;
	/* Cinder Scope capture helpers */
	static constexpr uint32_t kInk2ScopeCaptureMask =
		scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
	static bool scope_capture_active(const scope::ScopePlan *plan,
	                                 const scope::ScopeStepCapture *cap);
	static bool scope_plan_active(const scope::ScopePlan *plan,
	                              const scope::ScopeStepCapture *cap);
	int scope_apply_steering_launches(
		const std::vector<std::pair<uint32_t, const scope::SteerOp *>> &items,
		uint32_t visit);
	int scope_apply_steering_slot(uint32_t visit, uint32_t pos_base, uint32_t row_base,
	                              uint32_t n_tokens, const scope::ScopePlan &plan);
	int scope_apply_steering_batched(uint32_t visit, const BatchItem *batch_items,
	                                 uint32_t n_tokens);
	static bool scope_wants_lens_for_visit(uint32_t visit, const scope::ScopePlan &plan);
	uint32_t scope_read_k() const;
	void scope_prepare_capture(const scope::ScopePlan &plan,
	                           scope::ScopeStepCapture &cap) const;
	int scope_compute_attn_res_reads(uint32_t nb, uint32_t t_last, const float *queries_dev,
	                                 uint32_t nq, const float *cur_host_opt,
	                                 std::vector<float> &weights_out);
	void scope_record_reads(uint32_t visit, const std::vector<float> &weights,
	                        const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) const;
	void scope_record_routing(uint32_t visit, const std::vector<int32_t> &exp_ids,
	                          const std::vector<float> &exp_weights, uint32_t tok_idx,
	                          const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) const;
	void scope_record_writes_and_lens(uint32_t visit, const float *h_before,
	                                  const float *h_after, const scope::ScopePlan &plan,
	                                  scope::ScopeStepCapture &cap) const;
	/* Cinder Scope capture context (non-owning; cleared by RAII guard after each step) */
	const scope::ScopePlan *scope_plan_ = nullptr;
	scope::ScopeStepCapture *scope_capture_ = nullptr;
	std::vector<const scope::ScopePlan *> scope_batch_plans_;
	std::vector<scope::ScopeStepCapture *> scope_batch_captures_;
	std::vector<float> split_pre_hidden_;
};

} /* namespace inkling2_hip_detail */
} /* namespace cinder */

#endif /* CINDER_MODALITIES_INKLING2_HIP_INTERNAL_INKLING2_HIP_IMPL_H */
