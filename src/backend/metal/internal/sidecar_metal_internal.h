/*
 * Cinder: backend/metal/internal/sidecar_metal_internal.h
 *
 * Private state, helpers, and SidecarMetalHost::Impl declaration shared across
 * the split sidecar_metal*.mm translation units (-fno-objc-arc, explicit
 * @autoreleasepool, manual retain/release). Never include outside
 * src/backend/metal/.
 */
#ifndef CINDER_BACKEND_METAL_INTERNAL_SIDECAR_METAL_INTERNAL_H
#define CINDER_BACKEND_METAL_INTERNAL_SIDECAR_METAL_INTERNAL_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/sidecar_host.h"
#include "backend/metal/metal_residency.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/sidecar_metal.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "formats/dflash2_model.h"
#include "formats/eagle3_model.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{
namespace sidecar_metal_internal
{

inline constexpr uint32_t kDflash2MaxKeys = 8208u;
inline constexpr uint32_t kDflash2MaxBlock = 16u;
inline constexpr uint32_t kDflash2MaxTopK = 32u;
inline constexpr uint32_t kDflash2MaxHeadDim = 256u;
inline constexpr uint32_t kDflash2IngestChunk = 128u;

inline constexpr uint32_t kEagle3MaxHeadDim = 256u;
inline constexpr uint32_t kEagle3IngestChunk = 128u;
inline constexpr uint32_t kEagle3DefaultDraftSteps = 16u;

inline constexpr uint32_t kHeadScreenMinVocab = 65536u;

inline size_t align16(size_t n)
{
	return (n + 15u) & ~size_t{15u};
}

inline id<MTLBuffer> bridge_mtl_buffer(const void *view)
{
	return static_cast<id<MTLBuffer>>(const_cast<void *>(view));
}

inline void release_pso(id<MTLComputePipelineState> &pso)
{
	if (pso != nil) {
		[pso release];
		pso = nil;
	}
}

uint64_t metal_queue_epoch(id<MTLCommandQueue> q);

inline bool checked_mul_bytes(size_t a, size_t b, size_t elem_size, size_t &out)
{
	size_t elems = 0u;
	return !__builtin_mul_overflow(a, b, &elems) &&
	       !__builtin_mul_overflow(elems, elem_size, &out);
}

inline bool valid_borrowed_embed(const MetalWeight *w, uint32_t H, uint32_t V)
{
	return w != nullptr && w->valid() && w->K == H && w->R >= V;
}

inline bool valid_borrowed_head(const MetalWeight *w, uint32_t H, uint32_t V)
{
	return w != nullptr && w->valid() && w->K == H && w->R == V;
}

inline int validate_tap_stage(const SidecarTargetBridge &tb, uint32_t n_taps,
                              uint32_t expected_d_model, uint32_t row0, uint32_t count,
                              id<MTLBuffer> &out_buf, size_t &out_row_floats)
{
	out_buf = bridge_mtl_buffer(tb.tap_stage_view);
	if (!tb.target_cfg || out_buf == nil || tb.target_cfg->d_model != expected_d_model)
		return -EINVAL;
	size_t total_rows = 0u;
	size_t row_floats = 0u;
	size_t required_floats = 0u;
	size_t required_bytes = 0u;
	if (__builtin_add_overflow(static_cast<size_t>(row0), static_cast<size_t>(count),
	                           &total_rows) ||
	    __builtin_mul_overflow(static_cast<size_t>(n_taps),
	                           static_cast<size_t>(tb.target_cfg->d_model), &row_floats) ||
	    __builtin_mul_overflow(total_rows, row_floats, &required_floats) ||
	    __builtin_mul_overflow(required_floats, sizeof(float), &required_bytes)) {
		return -EINVAL;
	}
	if ([out_buf length] < static_cast<NSUInteger>(required_bytes))
		return -EINVAL;
	out_row_floats = row_floats;
	return 0;
}

struct MetalDflash2Layer {
	id<MTLBuffer> input_ln_w = nil;
	id<MTLBuffer> post_ln_w = nil;
	MetalWeight q_proj;
	MetalWeight k_proj;
	MetalWeight v_proj;
	MetalWeight o_proj;
	id<MTLBuffer> q_bias = nil;
	id<MTLBuffer> k_bias = nil;
	id<MTLBuffer> v_bias = nil;
	id<MTLBuffer> o_bias = nil;
	id<MTLBuffer> q_norm_w = nil;
	id<MTLBuffer> k_norm_w = nil;
	MetalWeight attn_conv_proj;
	id<MTLBuffer> attn_conv_base = nil;
	MetalWeight mlp_conv_proj;
	id<MTLBuffer> mlp_conv_base = nil;
	MetalWeight gate_proj;
	MetalWeight up_proj;
	MetalWeight down_proj;
	id<MTLBuffer> ring_k = nil;
	id<MTLBuffer> ring_v = nil;
};

struct MetalDflash2 {
	bool loaded = false;
	DFlash2Config cfg;
	uint32_t H = 0u, I = 0u, n_head = 0u, n_kv = 0u, head_dim = 0u;
	uint32_t q_dim = 0u, kv_dim = 0u, B = 0u, V = 0u, kv_cap = 0u, n_taps = 0u;
	uint32_t R = 0u, topk = 1u, ks = 0u, group_size = 0u;
	bool has_selector = false;
	bool own_embed = false;
	bool own_head = false;
	bool head_2b = false;
	MetalWeight fc;
	id<MTLBuffer> fc_b = nil;
	id<MTLBuffer> hidden_norm_w = nil;
	id<MTLBuffer> norm_w = nil;
	std::vector<MetalDflash2Layer> layers;
	MetalWeight embed;
	MetalWeight head;
	id<MTLBuffer> head_codes2 = nil;
	id<MTLBuffer> head_scales2 = nil;
	MetalWeight sel_proj;
	id<MTLBuffer> pred_cb = nil;
	id<MTLBuffer> succ_cb = nil;
	id<MTLBuffer> x = nil, xn = nil, xc = nil, q = nil, k = nil, v = nil, attn = nil;
	id<MTLBuffer> proj = nil, conv = nil, craw = nil, gate = nil, up = nil, out_h = nil;
	id<MTLBuffer> logits = nil, proj_h = nil, topk_ids = nil, topk_unary = nil;
	id<MTLBuffer> out_tok = nil, tok_ids = nil;
	id<MTLBuffer> ctx_raw = nil, ctx_proj = nil, ctx_k = nil, ctx_v = nil;
	std::vector<int32_t> host_tok_ids;
	std::vector<int32_t> host_out_tok;
};

struct MetalEagle3Layer {
	uint32_t attn_in_dim = 0u; /* 2 * hidden_size on layer 0 (standard EAGLE-3) or H */
	id<MTLBuffer> input_ln_w = nil;
	id<MTLBuffer> hidden_norm_w = nil; /* optional */
	id<MTLBuffer> post_ln_w = nil;
	MetalWeight q_proj;
	MetalWeight k_proj;
	MetalWeight v_proj;
	MetalWeight o_proj;
	id<MTLBuffer> q_bias = nil;
	id<MTLBuffer> k_bias = nil;
	id<MTLBuffer> v_bias = nil;
	id<MTLBuffer> o_bias = nil;
	id<MTLBuffer> q_norm_w = nil;
	id<MTLBuffer> k_norm_w = nil;
	MetalWeight gate_proj;
	MetalWeight up_proj;
	MetalWeight down_proj;
	id<MTLBuffer> k_cache = nil;
	id<MTLBuffer> v_cache = nil;
};

struct MetalEagle3 {
	bool loaded = false;
	Eagle3Config cfg;
	uint32_t H = 0u;
	uint32_t I = 0u;
	uint32_t n_head = 0u;
	uint32_t n_kv = 0u;
	uint32_t head_dim = 0u;
	uint32_t q_dim = 0u;
	uint32_t kv_dim = 0u;
	uint32_t V = 0u;
	uint32_t DV = 0u;
	uint32_t n_taps = 0u;
	uint32_t kv_cap = 0u;
	uint32_t kv_len = 0u;
	uint64_t origin = 0u;
	uint64_t next_pos = 0u;
	uint32_t draft_cap = 0u;
	bool has_seed_hidden = false;
	bool own_embed = false;
	bool own_head = false;
	MetalWeight fc;
	id<MTLBuffer> fc_b = nil;
	id<MTLBuffer> norm_w = nil;
	id<MTLBuffer> d2t_dev = nil;
	std::vector<int32_t> host_d2t;
	std::vector<MetalEagle3Layer> layers;
	MetalWeight embed;
	MetalWeight head;
	/* scratch */
	id<MTLBuffer> x = nil;
	id<MTLBuffer> xn = nil;
	id<MTLBuffer> cat_in = nil;
	id<MTLBuffer> q = nil;
	id<MTLBuffer> k = nil;
	id<MTLBuffer> v = nil;
	id<MTLBuffer> attn = nil;
	id<MTLBuffer> proj = nil;
	id<MTLBuffer> gate = nil;
	id<MTLBuffer> up = nil;
	id<MTLBuffer> ctx_fused = nil;
	id<MTLBuffer> ctx_emb = nil;
	id<MTLBuffer> ctx_hid = nil;
	id<MTLBuffer> seed_hidden = nil;
	id<MTLBuffer> seed_bak = nil;
	id<MTLBuffer> cur_tok = nil;
	id<MTLBuffer> out_tok = nil;
	id<MTLBuffer> logits_step = nil;
	id<MTLBuffer> logits_steps = nil;
	std::vector<int32_t> host_tok_ids;
	std::vector<int32_t> host_out_tok;
	std::vector<float> host_logits_dv;
};

} /* namespace sidecar_metal_internal */

struct SidecarMetalHost::Impl {
	MetalRuntime &rt;
	MetalQuantRegistry &qreg;
	MetalSidecarTargetBridge bridge;

	bool pipelines_ready = false;
	id<MTLDevice> built_device = nil;
	id<MTLLibrary> built_library = nil;
	uint64_t built_queue_epoch = 0u;
	id<MTLBuffer> dummy_buf = nil;
	std::vector<id<MTLCommandBuffer>> pending_cbs;
	bool pending_error = false;

	id<MTLComputePipelineState> pso_rmsnorm = nil;
	id<MTLComputePipelineState> pso_swiglu = nil;
	id<MTLComputePipelineState> pso_add_res = nil;
	id<MTLComputePipelineState> pso_copy_f32 = nil;
	id<MTLComputePipelineState> pso_head_screen_draft_2b = nil;

	id<MTLComputePipelineState> pso_d2_head_norm_rope = nil;
	id<MTLComputePipelineState> pso_d2_ring_store = nil;
	id<MTLComputePipelineState> pso_d2_causal_conv = nil;
	id<MTLComputePipelineState> pso_d2_attn = nil;
	id<MTLComputePipelineState> pso_d2_topk = nil;
	id<MTLComputePipelineState> pso_d2_greedy = nil;

	id<MTLComputePipelineState> pso_e3_head_norm_rope = nil;
	id<MTLComputePipelineState> pso_e3_concat_norm = nil;
	id<MTLComputePipelineState> pso_e3_kv_append = nil;
	id<MTLComputePipelineState> pso_e3_causal_gqa = nil;
	id<MTLComputePipelineState> pso_e3_argmax_d2t = nil;

	sidecar_metal_internal::MetalDflash2 d2;
	uint64_t d2_ring_lo = 0u;
	uint64_t d2_next_pos = 0u;
	sidecar_metal_internal::MetalEagle3 e3;

	Impl(MetalRuntime &rt_in, MetalQuantRegistry &qreg_in, MetalSidecarTargetBridge bridge_in);
	~Impl();

	MatmulPath matmul_path() const
	{
		return bridge.matmul_path ? bridge.matmul_path() : MatmulPath::Scalar;
	}

	HeadScreenMode head_screen_mode() const
	{
		return bridge.head_screen_mode ? bridge.head_screen_mode() : HeadScreenMode::Auto;
	}

	void invalidate_tap_stage() const
	{
		if (bridge.invalidate_tap_stage)
			bridge.invalidate_tap_stage();
	}

	id<MTLBuffer> alloc_shared_buf(size_t bytes)
	{
		if (bytes == 0u)
			bytes = 16u;
		return rt.alloc_shared_buffer(bytes);
	}

	id<MTLBuffer> upload_raw_buf(const void *data, size_t bytes)
	{
		if (!data || bytes == 0u)
			return nil;
		return rt.alloc_shared_buffer(bytes, data);
	}

	void release_buf(id<MTLBuffer> &buf)
	{
		rt.release_buffer(buf);
	}

	void release_weight(MetalWeight &w)
	{
		rt.residency().untrack_weight(w);
		w.release();
	}

	bool runtime_matches_built() const
	{
		return pipelines_ready && rt.ready() && rt.device() != nil && rt.queue() != nil &&
		       rt.library() != nil && rt.device() == built_device &&
		       rt.library() == built_library && built_queue_epoch != 0u &&
		       sidecar_metal_internal::metal_queue_epoch(rt.queue()) == built_queue_epoch;
	}

	void invalidate_stale_runtime();
	int ensure_pipelines(std::string *err);
	void release_pipelines();

	void prune_completed_cbs();
	void track_cb(id<MTLCommandBuffer> cb);
	void commit_cb(id<MTLCommandBuffer> cb);
	int sync_own();
	int sync_all();
	int commit_and_wait(id<MTLCommandBuffer> cb);

	static void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
	                        uint32_t count);
	void encode_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                    uint32_t x_elem_offset, id<MTLBuffer> w, id<MTLBuffer> out,
	                    uint32_t n_rows, uint32_t dim, float eps) const;
	void encode_add_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h,
	                         id<MTLBuffer> delta, uint32_t count,
	                         NSUInteger h_byte_offset = 0u) const;
	void encode_copy_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst,
	                     uint32_t count, NSUInteger src_byte_offset = 0u,
	                     NSUInteger dst_byte_offset = 0u) const;

	int upload_f32(const std::vector<float> &v, size_t expected_elems, id<MTLBuffer> &out_buf);
	int upload_f16_buf(const float *src, size_t rows, size_t cols, id<MTLBuffer> &out_buf);
	int upload_f16_matrix(const std::vector<float> &w, uint32_t K, uint32_t R,
	                      MetalWeight &out);

	/* DFlash2 */
	void d2_restart(uint64_t at)
	{
		d2_ring_lo = at;
		d2_next_pos = at;
	}

	void release_dflash2(sidecar_metal_internal::MetalDflash2 &m,
	                     bool sync_target_queue = true);
	int build_dflash2_head(const std::vector<float> &lm_head, uint32_t V, uint32_t H,
	                       sidecar_metal_internal::MetalDflash2 &m);
	int build_dflash2(const DFlash2ModelStore &store, const SidecarTargetBridge &tb,
	                  sidecar_metal_internal::MetalDflash2 &m, std::string *err);
	void encode_d2_head_norm_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                              id<MTLBuffer> norm_w, uint32_t n_rows, uint32_t n_heads,
	                              uint32_t pos0) const;
	void encode_d2_ring_store(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> k_src,
	                          id<MTLBuffer> v_src, id<MTLBuffer> ring_k, id<MTLBuffer> ring_v,
	                          uint32_t n_rows, uint32_t first_pos) const;
	void encode_d2_causal_conv(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                           id<MTLBuffer> base, uint32_t side, id<MTLBuffer> out) const;
	int d2_ingest(const SidecarTargetBridge &tb, uint32_t row0, uint32_t count,
	              uint64_t abs_first);
	int d2_draft_pass(const SidecarTargetBridge &tb, int32_t anchor_token, uint32_t pos,
	                  std::vector<float> *logits_out);
	int load_dflash2_drafter(const std::string &dir, std::string *err);
	int commit_dflash2_taps(const SidecarTargetBridge &tb, uint32_t n_accepted_tokens);
	int run_dflash2_draft_block(const SidecarTargetBridge &tb, int32_t anchor_token,
	                            uint32_t pos, uint32_t max_drafts,
	                            std::vector<int32_t> &out_tokens,
	                            std::vector<float> *out_logits, std::string *err);
	int rollback_dflash2_kv(size_t new_kv_len, std::string *err);
	int reset_dflash2_state();

	/* EAGLE-3 */
	void release_eagle3(sidecar_metal_internal::MetalEagle3 &m, bool sync_target_queue = true);
	int ensure_e3_kv_cap(uint32_t need_len);
	int ensure_e3_draft_cap(uint32_t need_steps);
	void e3_encode_head_norm_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                              id<MTLBuffer> norm_w, uint32_t n_rows, uint32_t n_heads,
	                              uint32_t pos0) const;
	int e3_encode_forward_steps(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> emb_buf,
	                            id<MTLBuffer> hid_buf, uint32_t n_rows, uint32_t pos_base,
	                            uint32_t kv_start, id<MTLBuffer> out_buf) const;
	int e3_draft_pass(const SidecarTargetBridge &tb, int32_t anchor_token, uint32_t pos,
	                  uint32_t n_steps, bool want_logits);
	int build_eagle3(const Eagle3ModelStore &store, const SidecarTargetBridge &tb,
	                 sidecar_metal_internal::MetalEagle3 &m, std::string *err);
	int load_eagle3_drafter(const std::string &dir, std::string *err);
	int commit_eagle3_taps(const SidecarTargetBridge &tb, const int32_t *accepted_tokens,
	                       uint32_t n_accepted_tokens);
	int run_eagle3_draft_chain(const SidecarTargetBridge &tb, int32_t anchor_token,
	                           uint32_t pos, uint32_t n_steps, std::vector<int32_t> &out_tokens,
	                           std::vector<float> *out_logits, std::string *err);
	int rollback_eagle3_kv(size_t new_kv_len, std::string *err);
	int reset_eagle3_state();

	void clear_with_target_sync();
	void clear_without_target_sync();
};

} /* namespace cinder */

#endif /* CINDER_BACKEND_METAL_INTERNAL_SIDECAR_METAL_INTERNAL_H */
