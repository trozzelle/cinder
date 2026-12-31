/*
 * Cinder: modalities/inkling2/metal/internal/inkling2_metal_impl.h
 *
 * Private implementation declarations for src/modalities/inkling2/metal/.
 * Never include outside src/modalities/inkling2/.
 */
#ifndef CINDER_MODALITIES_INKLING2_METAL_INTERNAL_INKLING2_METAL_IMPL_H
#define CINDER_MODALITIES_INKLING2_METAL_INTERNAL_INKLING2_METAL_IMPL_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/common/scope_capture.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "core/scope_types.h"
#include "modalities/inkling2/inkling2_model.h"
#include "quant/quant_format.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder
{
namespace inkling2_metal_detail
{

/* Kernel capacities of inkling2_ops.metal. */
constexpr uint32_t kMaxMixStates = 16u; /* block states + the current residual */
constexpr uint32_t kMaxConvTaps = 8u;
constexpr uint32_t kMaxHeadDim = 256u;
constexpr uint32_t kMaxRelDim = 64u;
constexpr uint32_t kMaxExperts = 512u;
constexpr uint32_t kMaxTopK = 32u;
constexpr uint32_t kMixThreads = 256u;
constexpr uint32_t kAttnSimdgroups = 8u;   /* simdgroups per ink2_attention threadgroup */
constexpr uint32_t kInlineIdLimit = 1024u; /* token ids passed through setBytes (<= 4096 B) */
constexpr float kMixNormEps = 1e-6f;
constexpr float kRouterNormEps = 1e-20f;

inline void release_rt_buf(MetalRuntime &rt, id<MTLBuffer> &buf)
{
	rt.release_buffer(buf);
}

template <typename W> inline void release_rt_weight(MetalRuntime &rt, W &w)
{
	for (uint32_t p = 0u; p < kMaxWeightPlanes; ++p) {
		if (w.bufs[p] != nil)
			rt.residency().untrack(w.bufs[p]);
	}
	w.release();
}

inline void release_pso(id<MTLComputePipelineState> &pso)
{
	if (pso != nil) {
		[pso release];
		pso = nil;
	}
}

inline uint32_t ceil_div(uint32_t a, uint32_t b)
{
	return (a + b - 1u) / b;
}

/*
 * Simdgroups that share one (token, head) attention pair (ink2_attention splits the key range
 * between them). Decode-sized batches have too few pairs to occupy the GPU, so they split 8 ways.
 */
inline uint32_t attention_split(uint32_t pairs)
{
	if (pairs < 64u)
		return kAttnSimdgroups;
	if (pairs < 256u)
		return kAttnSimdgroups / 2u;
	if (pairs < 1024u)
		return kAttnSimdgroups / 4u;
	return 1u;
}

/* A byte window into a Metal buffer. */
struct Ref {
	id<MTLBuffer> b = nil;
	size_t off = 0u;
};

inline Ref at(id<MTLBuffer> b, size_t byte_off = 0u)
{
	return Ref{b, byte_off};
}

inline size_t f32_bytes(size_t elems)
{
	return elems * sizeof(float);
}

void write_floats_wire(uint8_t *dst, const float *src, size_t n, bool wire_f32);
void read_floats_wire(const uint8_t *src, float *dst, size_t n, bool wire_f32);

struct LayerGpu {
	bool swa = false;
	bool has_loop = false;
	uint32_t rel_extent = 0u;
	uint32_t attn_res_nq = 0u;

	MetalWeight wq, wk, wv, wo, wgate, wrel, wsink, k_conv_proj, v_conv_proj, router;
	MetalWeight ctrl_down[kInkling2CtrlCount];
	MetalWeight ctrl_gain[kInkling2CtrlCount];
	MetalWeight ctrl_forget[kInkling2CtrlCount];
	MetalExpertWeight gate_up, down;

	id<MTLBuffer> in_norm_w = nil; /* [3][d]: attn_norm x3, or q / k / v input norms */
	id<MTLBuffer> q_clip = nil;
	id<MTLBuffer> rel_clip = nil;
	id<MTLBuffer> rel_bias = nil;
	id<MTLBuffer> k_conv = nil;
	id<MTLBuffer> v_conv = nil;
	id<MTLBuffer> attn_post_conv = nil;
	id<MTLBuffer> ffn_post_conv = nil;
	id<MTLBuffer> attn_res_query = nil;
	id<MTLBuffer> ffn_res_query = nil;
	id<MTLBuffer> ffn_norm = nil;
	id<MTLBuffer> router_bias = nil;
	id<MTLBuffer> gate_up_scale = nil;
	id<MTLBuffer> down_scale = nil;
	id<MTLBuffer> msg_query = nil;
	std::vector<float> host_down_scale;

	void release(MetalRuntime &rt)
	{
		MetalWeight *mats[] = {&wq,   &wk,    &wv,          &wo,          &wgate,
		                       &wrel, &wsink, &k_conv_proj, &v_conv_proj, &router};
		for (MetalWeight *m : mats)
			release_rt_weight(rt, *m);
		for (uint32_t c = 0u; c < kInkling2CtrlCount; c++) {
			release_rt_weight(rt, ctrl_down[c]);
			release_rt_weight(rt, ctrl_gain[c]);
			release_rt_weight(rt, ctrl_forget[c]);
		}
		release_rt_weight(rt, gate_up);
		release_rt_weight(rt, down);
		id<MTLBuffer> *bufs[] = {&in_norm_w,      &q_clip,        &rel_clip,
		                         &rel_bias,       &k_conv,        &v_conv,
		                         &attn_post_conv, &ffn_post_conv, &attn_res_query,
		                         &ffn_res_query,  &ffn_norm,      &router_bias,
		                         &gate_up_scale,  &down_scale,    &msg_query};
		for (id<MTLBuffer> *b : bufs)
			release_rt_buf(rt, *b);
		host_down_scale.clear();
	}
};

/*
 * Convolution history of one visit of one slot. K / V rows live in the backend-wide paged arrays
 * kv_k_[visit] / kv_v_[visit] (geometry and copy-on-write bookkeeping: Inkling2KvState).
 */
struct VisitGpu {
	id<MTLBuffer> conv = nil; /* [conv_channels][kernel - 1] F32, oldest tap first */
};

/* Transient buffers of one forward over up to `cap` tokens. */
struct Scratch {
	uint32_t cap = 0u;
	uint32_t moe_group_experts_cap = 0u;

	id<MTLBuffer> hidden = nil;    /* [cap][d]: embedding in, current/final residual out */
	id<MTLBuffer> x[3] = {};       /* rotating residual buffers [cap][d] */
	id<MTLBuffer> blk = nil;       /* [max_blocks][cap][d] normalized block states */
	id<MTLBuffer> bank = nil;      /* [max_blocks][cap][d] message bank of the previous pass */
	id<MTLBuffer> bank_out = nil;  /* [cap][d] residual at the end of the previous pass */
	id<MTLBuffer> prelude_x = nil; /* [cap][d] residual at the end of the prelude */
	id<MTLBuffer> in_buf = nil;    /* [3][n][d] normalized q / k / v (and FFN) inputs */
	id<MTLBuffer> mixed = nil;     /* [3][n][d] depth-mix outputs ahead of the controllers */
	id<MTLBuffer> msgs = nil;      /* [4][n][d] cross-pass messages */
	id<MTLBuffer> ctrl_g = nil;    /* [3][n][2d] controller inputs */
	id<MTLBuffer> ctrl_low[3] = {};
	id<MTLBuffer> ctrl_gain[3] = {};
	id<MTLBuffer> ctrl_forget[3] = {};

	id<MTLBuffer> q = nil, k = nil, v = nil, rel = nil, sink = nil, gate = nil;
	id<MTLBuffer> dyn_k = nil, dyn_v = nil, att = nil;
	id<MTLBuffer> kc = nil, vc = nil; /* [n][kv_dim] F16 chunk K / V */

	id<MTLBuffer> router_logits = nil;
	id<MTLBuffer> expert_ids = nil;
	id<MTLBuffer> expert_weights = nil;
	id<MTLBuffer> moe_act = nil;
	id<MTLBuffer> moe_expert_offsets = nil;
	id<MTLBuffer> moe_tile_offsets = nil;
	id<MTLBuffer> moe_sorted_idx = nil;
	id<MTLBuffer> moe_tok_slot = nil;
	id<MTLBuffer> moe_tile_map = nil;
	id<MTLBuffer> moe_indirect = nil;
	id<MTLBuffer> moe_sorted_x = nil;
	id<MTLBuffer> split_ffn_in = nil;    /* [cap][d] pre-MoE normalized input for split-MoE */
	id<MTLBuffer> split_local_out = nil; /* [cap][d] local/remote MoE partial output */
	id<MTLBuffer> head_h = nil;          /* [cap][d] */

	void release(MetalRuntime &rt)
	{
		id<MTLBuffer> *singles[] = {&hidden,
		                            &blk,
		                            &bank,
		                            &bank_out,
		                            &prelude_x,
		                            &in_buf,
		                            &mixed,
		                            &msgs,
		                            &ctrl_g,
		                            &q,
		                            &k,
		                            &v,
		                            &rel,
		                            &sink,
		                            &gate,
		                            &dyn_k,
		                            &dyn_v,
		                            &att,
		                            &kc,
		                            &vc,
		                            &router_logits,
		                            &expert_ids,
		                            &expert_weights,
		                            &moe_act,
		                            &moe_expert_offsets,
		                            &moe_tile_offsets,
		                            &moe_sorted_idx,
		                            &moe_tok_slot,
		                            &moe_tile_map,
		                            &moe_indirect,
		                            &moe_sorted_x,
		                            &split_ffn_in,
		                            &split_local_out,
		                            &head_h};
		for (id<MTLBuffer> *b : singles)
			release_rt_buf(rt, *b);
		for (uint32_t i = 0u; i < 3u; i++) {
			release_rt_buf(rt, x[i]);
			release_rt_buf(rt, ctrl_low[i]);
			release_rt_buf(rt, ctrl_gain[i]);
			release_rt_buf(rt, ctrl_forget[i]);
		}
		cap = 0u;
		moe_group_experts_cap = 0u;
	}
};

/* Cross-visit depth-residual and loop-pass metadata mirroring Scratch GPU buffers. */
struct DepthMeta {
	uint32_t visit_idx = 0u;
	uint32_t n_tokens = 0u;
	uint32_t nb = 0u;
	uint32_t n_bank = 0u;
	bool has_prelude_x = false;
	bool has_bank = false;

	void clear()
	{
		*this = DepthMeta{};
	}
};

/* Per-forward bookkeeping shared by the visit encoders. */
struct Pass {
	uint32_t slot = 0u;
	uint32_t pos = 0u;
	uint32_t n = 0u;
	uint32_t row0 = 0u; /* first row of the hidden / final-block buffers this pass owns */
};

class Inkling2MetalBackend final : public ComputeBackend, private ScopeCapability
{
public:
	Inkling2MetalBackend() = default;
	~Inkling2MetalBackend() override;
	int init(macrdna_metal_ctx_t *mctx);
	BackendKind kind() const override;
	std::string device_name() const override;
	ScopeCapability *scope_capability() override;
	uint64_t recommended_working_set_bytes() const override;
	uint64_t max_buffer_length() const override;
	/*
	 * Auto / Scalar / Wmma are always accepted. Mpp needs the Metal 4 companion library on an
	 * Apple10-class GPU (macOS 26+); without it the request fails with -ENOTSUP.
	 */
	int set_matmul_path(MatmulPath path) override;
	MatmulPath active_matmul_path() const override;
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
	/* ---- prefix snapshots: per-visit K / V (window tail on sliding visits) + short-convolution taps ---- */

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
	/* Depth mix of the final residual stream with every block state, then the output norm, into scratch_.head_h. */
	void encode_depth_head(id<MTLComputeCommandEncoder> enc, uint32_t first, uint32_t n_out);
	/*
	 * Zero-copy Inkling2BoundaryState transport for visit-aware layer-split:
	 * byte-identical to Inkling2CpuBackend (Inkling2BoundaryHeader + x + blk[0..nb) +
	 * optional prelude_x + optional (bank[0..n_bank) + bank_out)).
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
	/* Prefill-decode layer-state export/import remains unsupported for inkling2_loop. */
	size_t layer_state_bytes(uint32_t, uint32_t) const override;
	int export_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *,
	                            size_t) override;
	int import_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *,
	                            size_t) override;
	int sync() override;

private:
	/* ------------------------------------------------------------------ */
	/* Pipelines                                                          */
	/* ------------------------------------------------------------------ */

	struct PsoSpec {
		const char *name;
		id<MTLComputePipelineState> Inkling2MetalBackend::*slot;
		NSUInteger min_threads; /* threadgroup size the dispatch geometry assumes */
	};
	static const std::vector<PsoSpec> &pso_table();
	id<MTLComputePipelineState> make_pso(const char *fn_name);
	int compile_pipelines();
	void release_pipelines();
	/* ------------------------------------------------------------------ */
	/* Buffers and command buffers                                        */
	/* ------------------------------------------------------------------ */

	id<MTLBuffer> alloc_buf(size_t bytes);
	id<MTLBuffer> alloc_zero_buf(size_t bytes);
	id<MTLBuffer> upload_bytes(const void *data, size_t bytes);
	void prune_completed_cbs();
	void track_cb(id<MTLCommandBuffer> cb);
	int commit_and_wait(id<MTLCommandBuffer> cb);
	/* ------------------------------------------------------------------ */
	/* Weights                                                            */
	/* ------------------------------------------------------------------ */

	/* The kernel capacities every configuration must respect. */
	static int check_kernel_limits(const ModelConfig &cfg);
	int upload_vector(const std::vector<float> &v, id<MTLBuffer> &out);
	/* Matrix [K = dims[0], dims[1] rows]; `rows` (when non-zero) limits the rows computed. */
	int upload_matrix(const TensorView &tv, MetalWeight &out, uint32_t rows = 0u);
	/* Expert slice [exp_start, exp_end) of a 3D tensor [K, R, n_experts]. */
	int upload_experts(const TensorView &tv, MetalExpertWeight &out, uint32_t exp_start,
	                   uint32_t exp_end);
	int upload_layer(uint32_t l, const Inkling2LayerWeights &src);
	int upload_weights(const Inkling2Weights &w);
	void release_buf(id<MTLBuffer> &buf);
	void clear_weights();
	void clear_state();
	/*
	 * Mirrors the host block tables of the full-attention visits into block_table_buf_. The device reads
	 * them while a queued forward runs, so the tables are only rewritten once the queue has drained.
	 */
	int sync_block_tables();
	/* ------------------------------------------------------------------ */
	/* Scratch                                                            */
	/* ------------------------------------------------------------------ */

	int ensure_scratch(uint32_t n_tokens);
	int ensure_logits(size_t bytes);
	/* ------------------------------------------------------------------ */
	/* Kernel encoders (all append to the active compute encoder)          */
	/* ------------------------------------------------------------------ */

	void note_error(int rc, const char *what);
	static void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
	                        uint32_t count);
	size_t block_stride() const;
	void encode_copy(id<MTLComputeCommandEncoder> enc, Ref src, Ref dst, size_t count);
	/* Coalesced copy of n_blocks strided [count] slices in a single dispatch. */
	void encode_copy_bank(id<MTLComputeCommandEncoder> enc, Ref src, size_t src_stride, Ref dst,
	                      size_t dst_stride, size_t count, uint32_t n_blocks);
	void encode_zero(id<MTLComputeCommandEncoder> enc, Ref dst, size_t count);
	/* out = rmsnorm(x) * w[w_off ...] row by row; x and out may alias. */
	void encode_rmsnorm(id<MTLComputeCommandEncoder> enc, Ref x, id<MTLBuffer> w, Ref out,
	                    uint32_t n_rows, uint32_t dim, float eps, size_t w_off = 0u);
	void encode_add(id<MTLComputeCommandEncoder> enc, Ref h, Ref delta, size_t count);
	void mm(id<MTLComputeCommandEncoder> enc, Ref x, uint32_t n, const MetalWeight &w,
	        id<MTLBuffer> y);
	/*
	 * Depth mix of `nb` block states (slot stride `slot_stride` elements, starting at
	 * `blocks`) plus norm(cur) for tokens [tok_off, tok_off + n): out[qi][t], optionally
	 * RMS-normalized with norm_w[qi] (norm_w nil: raw mix).
	 */
	void encode_mix(id<MTLComputeCommandEncoder> enc, Ref blocks, size_t slot_stride,
	                uint32_t nb, Ref cur, uint32_t tok_off, uint32_t n, Ref queries,
	                uint32_t nq, id<MTLBuffer> norm_w, Ref out);
	/*
	 * nj message controllers starting at controller index `ctrl0`. Controller j reads the
	 * pre-control input cur + j * cur_stride and its message msgs[ctrl0 + j], and writes the
	 * RMS-normalized controlled input (norm_w[j]) to out[j].
	 */
	void encode_controllers(id<MTLComputeCommandEncoder> enc, const LayerGpu &lw,
	                        uint32_t ctrl0, uint32_t nj, uint32_t n, Ref cur,
	                        size_t cur_stride_elems, id<MTLBuffer> norm_w, Ref out);
	void encode_conv(id<MTLComputeCommandEncoder> enc, Ref x, uint32_t channels, uint32_t n,
	                 id<MTLBuffer> w, Ref hist, Ref dyn, uint32_t dyn_heads);
	void encode_router(id<MTLComputeCommandEncoder> enc, const LayerGpu &lw, uint32_t n,
	                   bool fold_down_scale);
	/*
	 * Token-grouped SiTU MoE prefill for n_tokens >= kMoeGroupMinTokens when
	 * matmul_path != Scalar. Uses zero-sync moe_group_tokens -> moe_gather_sorted_x ->
	 * encode_moe_grouped_gate_up_situ -> encode_moe_grouped_down ->
	 * moe_ungroup_weighted_reduce. expert_weights already holds down_scale-folded weights.
	 */
	bool encode_moe_grouped_experts(id<MTLComputeCommandEncoder> enc, const LayerGpu &lw,
	                                id<MTLBuffer> x_buf, uint32_t n_tokens,
	                                id<MTLBuffer> out_buf);
	/* Dispatches local routed experts [exp_start_, exp_end_) over x_buf -> out_buf. */
	void encode_moe_experts(id<MTLComputeCommandEncoder> enc, const LayerGpu &lw,
	                        id<MTLBuffer> x_buf, uint32_t n_tokens, id<MTLBuffer> out_buf);
	/* ------------------------------------------------------------------ */
	/* Visit-schedule & boundary state machine (mirrors Inkling2CpuBackend)*/
	/* ------------------------------------------------------------------ */

	bool owns_full_stack() const;
	void clear_split_state();
	int resolve_visit_range(uint32_t arg_start, uint32_t arg_end, uint32_t &v_start,
	                        uint32_t &v_end) const;
	void prune_dead_loop_state(DepthMeta &s, uint32_t next_v) const;
	int encode_prepare_visit_boundary(id<MTLComputeCommandEncoder> enc, uint32_t v,
	                                  const Pass &ps, DepthMeta &dm, bool &has_msgs);
	/* ------------------------------------------------------------------ */
	/* One visit of one layer                                              */
	/* ------------------------------------------------------------------ */

	/*
	 * Runs depth-mix, attention (with fused decode ink2_qkrv_kv_commit for n == 1),
	 * post-attn conv, block push / residual add, and pre-MoE depth-mix + controller +
	 * ffn_norm into `ffn_in_dst`. Leaves post-attention residual in x[cur_].
	 */
	void encode_visit_pre_moe(id<MTLComputeCommandEncoder> enc, uint32_t v, const Pass &ps,
	                          bool msgs, DepthMeta &dm, Ref ffn_in_dst);
	void encode_visit_post_moe(id<MTLComputeCommandEncoder> enc, uint32_t v, const Pass &ps,
	                           uint32_t x_mid_idx);
	void encode_visit(id<MTLComputeCommandEncoder> enc, uint32_t v, const Pass &ps, bool msgs,
	                  DepthMeta &dm);
	int run_visit_range_passes(const Pass *passes, uint32_t count, uint32_t v_start,
	                           uint32_t v_end, uint32_t total_tokens, bool is_batched);
	int run_layer_split_moe_begin_impl(uint32_t visit, const Pass *passes, uint32_t count,
	                                   uint32_t n_tokens, bool is_batched, uint32_t slot_id,
	                                   const BatchItem *batch_items, uint32_t remote_exp_start,
	                                   uint32_t remote_exp_end, macrdna_metal_buf_t *shared,
	                                   size_t in_offset, size_t route_offset, bool wire_f32,
	                                   uint32_t *out_remote_active);
	/* ------------------------------------------------------------------ */
	/* Cinder Scope capture helpers                                       */
	/* ------------------------------------------------------------------ */

	static constexpr uint32_t kInk2ScopeCaptureMask =
		scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
	bool scope_active_for_step(uint32_t n_tokens, bool batched) const;
	bool scope_wants_flag(uint32_t n_tokens, bool batched, uint32_t flag) const;
	bool scope_wants_writes(uint32_t n_tokens, bool batched) const;
	bool scope_wants_lens(uint32_t n_tokens, bool batched) const;
	bool scope_wants_routing(uint32_t n_tokens, bool batched) const;
	struct PackedSteerOp {
		size_t byte_offset = 0u;
		uint32_t n_remove = 0u;
		uint32_t has_add = 0u;
	};
	using PackedSteerMap = std::unordered_map<const scope::SteerOp *, PackedSteerOp>;
	int ensure_steer_staging_buf(size_t needed_bytes);
	template <typename EmitFn>
	int pack_steer_ops(uint32_t v_start, uint32_t v_end, EmitFn &&emit_plans,
	                   PackedSteerMap &out_map);
	int prepare_steer_staging(uint32_t v_start, uint32_t v_end, const Pass *passes,
	                          uint32_t count, bool is_batched, PackedSteerMap &out_map);
	int prepare_steer_staging_split(uint32_t visit, uint32_t n_tokens, PackedSteerMap &out_map);
	void encode_scope_steering_row(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> target_buf,
	                               uint32_t visit, uint32_t row_off, int64_t seq_pos,
	                               const scope::ScopePlan *plan,
	                               const PackedSteerMap &packed_ops) const;
	void encode_scope_steering(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> target_buf,
	                           uint32_t visit, const Pass &ps, uint32_t batch_idx,
	                           bool is_batched, const PackedSteerMap &packed_ops) const;
	void encode_scope_steering_split(id<MTLComputeCommandEncoder> enc, uint32_t visit,
	                                 uint32_t n_tokens, const PackedSteerMap &packed_ops) const;
	uint32_t scope_read_k() const;
	void scope_prepare_capture(const scope::ScopePlan &plan,
	                           scope::ScopeStepCapture &cap) const;
	void scope_prepare_step(uint32_t n_tokens, bool batched) const;
	static void compute_ink2_mix_weights_cpu(const float *blocks, size_t block_stride,
	                                         uint32_t nb, const float *cur,
	                                         const float *queries, uint32_t nq, uint32_t d,
	                                         std::vector<float> &weights_out);
	void scope_record_reads(uint32_t visit, const std::vector<float> &weights,
	                        const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) const;
	void scope_record_routing(uint32_t visit, const int32_t *exp_ids, const float *exp_weights,
	                          uint32_t tok_idx, const scope::ScopePlan &plan,
	                          scope::ScopeStepCapture &cap) const;
	void scope_record_writes_and_lens(uint32_t visit, const float *h_before,
	                                  const float *h_after, const scope::ScopePlan &plan,
	                                  scope::ScopeStepCapture &cap) const;
	/* ------------------------------------------------------------------ */
	/* Members                                                             */
	/* ------------------------------------------------------------------ */

	MetalRuntime rt_;
	id<MTLBuffer> dummy_buf_ = nil;
	std::string device_name_;
	std::string metal4_status_;
	MetalQuantRegistry quant_reg_;
	MatmulPath matmul_path_ = MatmulPath::Auto;
	id<MTLComputePipelineState> pso_copy_ = nil;
	id<MTLComputePipelineState> pso_copy_bank_ = nil;
	id<MTLComputePipelineState> pso_zero_f32_ = nil;
	id<MTLComputePipelineState> pso_rmsnorm_ = nil;
	id<MTLComputePipelineState> pso_add_res_ = nil;
	id<MTLComputePipelineState> pso_pack_f16_ = nil;
	id<MTLComputePipelineState> pso_unpack_f16_ = nil;
	id<MTLComputePipelineState> pso_add_f16_ = nil;
	id<MTLComputePipelineState> pso_mix_ = nil;
	id<MTLComputePipelineState> pso_ctrl_concat_ = nil;
	id<MTLComputePipelineState> pso_ctrl_apply_ = nil;
	id<MTLComputePipelineState> pso_conv_ = nil;
	id<MTLComputePipelineState> pso_prep_ = nil;
	id<MTLComputePipelineState> pso_prep_commit_ = nil;
	id<MTLComputePipelineState> pso_attn_ = nil;
	id<MTLComputePipelineState> pso_commit_ = nil;
	id<MTLComputePipelineState> pso_router_ = nil;
	id<MTLComputePipelineState> pso_softcap_ = nil;
	id<MTLComputePipelineState> pso_moe_group_ = nil;
	id<MTLComputePipelineState> pso_moe_gather_ = nil;
	id<MTLComputePipelineState> pso_moe_ungroup_ = nil;
	id<MTLComputePipelineState> pso_scope_steer_ = nil;
	ModelConfig cfg_;
	std::vector<Inkling2Visit> schedule_;
	uint32_t layer_start_ = 0u;
	uint32_t layer_end_ = 0u;
	bool has_embed_ = false;
	bool has_head_ = false;
	bool experts_only_ = false;
	uint32_t exp_start_ = 0u;
	uint32_t exp_end_ = 0u;
	std::vector<LayerGpu> layers_;
	MetalWeight token_embd_;
	MetalWeight lm_head_;
	id<MTLBuffer> embd_norm_w_ = nil;
	id<MTLBuffer> output_norm_w_ = nil;
	id<MTLBuffer> output_res_query_ = nil;
	id<MTLBuffer> ones_ = nil;
	id<MTLBuffer> ones_exp_ = nil;
	std::vector<std::vector<VisitGpu>> slots_;
	Inkling2KvState kv_; /* paged K / V geometry, block pool and snapshot framing */
	std::vector<id<MTLBuffer>> kv_k_; /* per visit: [block][Hkv][16][k_row_bytes] */
	std::vector<id<MTLBuffer>> kv_v_;
	id<MTLBuffer> block_table_buf_ = nil; /* [slot][max_blocks_per_slot] pool block ids */
	uint32_t max_slots_ = 0u;
	uint32_t max_seq_len_ = 0u;
	Scratch scratch_;
	id<MTLBuffer> logits_buf_ = nil;
	id<MTLBuffer> steer_staging_buf_ = nil;
	size_t steer_staging_cap_ = 0u;
	uint32_t n_hidden_ = 0u; /* tokens in the hidden buffer */
	DepthMeta depth_;        /* cross-visit depth-residual and loop-pass metadata */
	uint32_t cur_ = 0u;      /* rotating residual buffer holding the current stream */
	int enc_err_ = 0;
	/* Transient state across run_layer_split_moe_{begin,local,finish}. */
	uint32_t split_visit_ = 0xFFFFFFFFu;
	uint32_t split_n_tokens_ = 0u;
	bool split_batched_ = false;
	bool split_local_ready_ = false;
	uint32_t split_slot_id_ = 0u;
	uint32_t split_pos_ = 0u;
	std::vector<BatchItem> split_batch_items_;
	std::vector<id<MTLCommandBuffer>> pending_cbs_;
	bool pending_error_ = false;
	std::vector<float> split_pre_hidden_;
	/* Cinder Scope capture context (non-owning; cleared by RAII guard after each step) */
	const scope::ScopePlan *scope_plan_ = nullptr;
	scope::ScopeStepCapture *scope_capture_ = nullptr;
	std::vector<const scope::ScopePlan *> scope_batch_plans_;
	std::vector<scope::ScopeStepCapture *> scope_batch_captures_;
};

} /* namespace inkling2_metal_detail */
} /* namespace cinder */

#endif /* CINDER_MODALITIES_INKLING2_METAL_INTERNAL_INKLING2_METAL_IMPL_H */
