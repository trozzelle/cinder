/*
 * Cinder: engine/sidecar_metal.mm
 *
 * Standalone Apple Silicon Metal 3.1 / Metal 4 SidecarDrafterHost adapter for
 * DFlash2 and EAGLE-3 speculative drafters (-fno-objc-arc, explicit
 * @autoreleasepool, manual retain/release), sharing MetalRuntime and
 * MetalQuantRegistry with the target MetalBackend via MetalSidecarTargetBridge.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include "backend/metal/sidecar_metal.h"

#include "formats/dflash2_model.h"
#include "formats/eagle3_model.h"
#include "quant/ggml_dequant.h"
#include "fit/head_screen.h"
#include "shared/metal_params.h"
#include "base/log.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

namespace cinder
{
namespace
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

uint64_t metal_queue_epoch(id<MTLCommandQueue> q)
{
	if (q == nil)
		return 0u;
	static const char kQueueEpochKey = 0;
	static std::mutex mu;
	static std::atomic<uint64_t> next_epoch{1u};
	std::lock_guard<std::mutex> lock(mu);
	NSNumber *num = static_cast<NSNumber *>(objc_getAssociatedObject(q, &kQueueEpochKey));
	if (num == nil) {
		const uint64_t epoch = next_epoch.fetch_add(1u, std::memory_order_relaxed);
		NSNumber *boxed = [[NSNumber alloc] initWithUnsignedLongLong:epoch];
		objc_setAssociatedObject(q, &kQueueEpochKey, boxed,
		                         OBJC_ASSOCIATION_RETAIN_NONATOMIC);
		[boxed release];
		return epoch;
	}
	return [num unsignedLongLongValue];
}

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

} /* namespace */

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

	MetalDflash2 d2;
	uint64_t d2_ring_lo = 0u;
	uint64_t d2_next_pos = 0u;
	MetalEagle3 e3;

	Impl(MetalRuntime &rt_in, MetalQuantRegistry &qreg_in, MetalSidecarTargetBridge bridge_in)
	    : rt(rt_in), qreg(qreg_in), bridge(std::move(bridge_in))
	{
	}

	~Impl()
	{
		@autoreleasepool {
			clear_without_target_sync();
			release_buf(dummy_buf);
			release_pipelines();
		}
	}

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
		       metal_queue_epoch(rt.queue()) == built_queue_epoch;
	}

	void invalidate_stale_runtime()
	{
		clear_without_target_sync();
		release_buf(dummy_buf);
		release_pipelines();
	}

	int ensure_pipelines(std::string *err)
	{
		if (!rt.ready() || rt.device() == nil || rt.queue() == nil || rt.library() == nil) {
			invalidate_stale_runtime();
			if (err)
				*err = "Metal runtime is not initialized";
			return -ENOTSUP;
		}
		if (runtime_matches_built())
			return 0;
		if (pipelines_ready || built_device != nil || built_library != nil ||
		    built_queue_epoch != 0u || dummy_buf != nil || d2.loaded || e3.loaded) {
			invalidate_stale_runtime();
		}
		if (dummy_buf == nil) {
			std::vector<uint8_t> zeros(64u, 0u);
			dummy_buf = rt.alloc_shared_buffer(zeros.size(), zeros.data(), err);
			if (dummy_buf == nil) {
				invalidate_stale_runtime();
				return -ENOMEM;
			}
		}
		struct PsoEntry {
			const char *name;
			id<MTLComputePipelineState> Impl::*slot;
			bool required;
		};
		static constexpr PsoEntry kEntries[] = {
			{"rmsnorm", &Impl::pso_rmsnorm, true},
			{"swiglu_mul", &Impl::pso_swiglu, true},
			{"add_residual", &Impl::pso_add_res, true},
			{"copy_f32", &Impl::pso_copy_f32, true},
			{"head_screen_draft_2b", &Impl::pso_head_screen_draft_2b, false},
			{"dflash2_head_norm_rope", &Impl::pso_d2_head_norm_rope, true},
			{"dflash2_ring_store", &Impl::pso_d2_ring_store, true},
			{"dflash2_causal_conv", &Impl::pso_d2_causal_conv, true},
			{"dflash2_sw_gqa_attn", &Impl::pso_d2_attn, true},
			{"dflash2_selector_topk", &Impl::pso_d2_topk, true},
			{"dflash2_selector_greedy", &Impl::pso_d2_greedy, true},
			{"eagle3_head_norm_rope", &Impl::pso_e3_head_norm_rope, true},
			{"eagle3_concat_norm", &Impl::pso_e3_concat_norm, true},
			{"eagle3_kv_append", &Impl::pso_e3_kv_append, true},
			{"eagle3_causal_gqa", &Impl::pso_e3_causal_gqa, true},
			{"eagle3_argmax_d2t", &Impl::pso_e3_argmax_d2t, true},
		};
		for (const PsoEntry &e : kEntries) {
			std::string sub_err;
			id<MTLComputePipelineState> pso =
				rt.new_pso(e.name, e.required ? &sub_err : nullptr);
			if (pso == nil && e.required) {
				invalidate_stale_runtime();
				if (err)
					*err = sub_err.empty()
					               ? (std::string("missing Metal sidecar "
					                              "kernel ") +
					                  e.name)
					               : sub_err;
				return -ENOTSUP;
			}
			this->*(e.slot) = pso;
		}
		built_device = rt.device();
		built_library = rt.library();
		built_queue_epoch = metal_queue_epoch(rt.queue());
		pipelines_ready = true;
		return 0;
	}

	void release_pipelines()
	{
		release_pso(pso_rmsnorm);
		release_pso(pso_swiglu);
		release_pso(pso_add_res);
		release_pso(pso_copy_f32);
		release_pso(pso_head_screen_draft_2b);
		release_pso(pso_d2_head_norm_rope);
		release_pso(pso_d2_ring_store);
		release_pso(pso_d2_causal_conv);
		release_pso(pso_d2_attn);
		release_pso(pso_d2_topk);
		release_pso(pso_d2_greedy);
		release_pso(pso_e3_head_norm_rope);
		release_pso(pso_e3_concat_norm);
		release_pso(pso_e3_kv_append);
		release_pso(pso_e3_causal_gqa);
		release_pso(pso_e3_argmax_d2t);
		built_device = nil;
		built_library = nil;
		built_queue_epoch = 0u;
		pipelines_ready = false;
	}

	void prune_completed_cbs()
	{
		size_t write_idx = 0u;
		for (size_t i = 0u; i < pending_cbs.size(); i++) {
			id<MTLCommandBuffer> cb = pending_cbs[i];
			if (cb == nil)
				continue;
			const MTLCommandBufferStatus st = [cb status];
			if (st == MTLCommandBufferStatusCompleted ||
			    st == MTLCommandBufferStatusError) {
				if (st == MTLCommandBufferStatusError) {
					@autoreleasepool {
						NSError *cb_err = [cb error];
						const char *desc =
							cb_err != nil
								? [[cb_err localizedDescription]
									  UTF8String]
								: "unknown Metal command buffer "
								  "error";
						CINDER_LOG_ERROR("metal",
						                 "sidecar async command buffer "
						                 "error: %s",
						                 desc);
					}
					pending_error = true;
				}
				[cb release];
			} else {
				pending_cbs[write_idx++] = cb;
			}
		}
		pending_cbs.resize(write_idx);
	}

	void track_cb(id<MTLCommandBuffer> cb)
	{
		prune_completed_cbs();
		if (cb != nil)
			pending_cbs.push_back([cb retain]);
	}

	void commit_cb(id<MTLCommandBuffer> cb)
	{
		rt.flush_residency();
		[cb commit];
		track_cb(cb);
	}

	int sync_own()
	{
		int rc = pending_error ? -EIO : 0;
		pending_error = false;
		@autoreleasepool {
			for (id<MTLCommandBuffer> cb : pending_cbs) {
				if (cb == nil)
					continue;
				[cb waitUntilCompleted];
				if ([cb status] != MTLCommandBufferStatusCompleted) {
					NSError *cb_err = [cb error];
					const char *desc =
						cb_err != nil
							? [[cb_err localizedDescription] UTF8String]
							: "unknown Metal command buffer error";
					CINDER_LOG_ERROR("metal",
					                 "sidecar command buffer failed "
					                 "(status=%lu): %s",
					                 static_cast<unsigned long>([cb status]),
					                 desc);
					rc = -EIO;
				}
				[cb release];
			}
			pending_cbs.clear();
		}
		return rc;
	}

	int sync_all()
	{
		const int own_rc = sync_own();
		const int tgt_rc = bridge.sync_target ? bridge.sync_target() : 0;
		return (own_rc != 0) ? own_rc : tgt_rc;
	}

	int commit_and_wait(id<MTLCommandBuffer> cb)
	{
		commit_cb(cb);
		return sync_all();
	}

	static void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
	                        uint32_t count)
	{
		if (count == 0u)
			return;
		NSUInteger max_tg = [pso maxTotalThreadsPerThreadgroup];
		if (max_tg == 0u)
			max_tg = 1u;
		NSUInteger tg = std::min<NSUInteger>(256u, max_tg);
		NSUInteger tc = static_cast<NSUInteger>(count);
		if (tg > tc)
			tg = tc;
		[enc dispatchThreads:MTLSizeMake(tc, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	void encode_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                    uint32_t x_elem_offset, id<MTLBuffer> w, id<MTLBuffer> out,
	                    uint32_t n_rows, uint32_t dim, float eps) const
	{
		if (n_rows == 0u || dim == 0u)
			return;
		RmsNormParams p{};
		p.n_rows = n_rows;
		p.dim = dim;
		p.eps = eps;
		p.x_elem_offset = x_elem_offset;

		[enc setComputePipelineState:pso_rmsnorm];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:w offset:0 atIndex:1];
		[enc setBuffer:out offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];

		const NSUInteger tg = (dim <= 128u) ? 128u : 256u;
		[enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	void encode_add_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h,
	                         id<MTLBuffer> delta, uint32_t count,
	                         NSUInteger h_byte_offset = 0u) const
	{
		ElemParams p{count};
		[enc setComputePipelineState:pso_add_res];
		[enc setBuffer:h offset:h_byte_offset atIndex:0];
		[enc setBuffer:delta offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		dispatch_1d(enc, pso_add_res, count);
	}

	void encode_copy_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst,
	                     uint32_t count, NSUInteger src_byte_offset = 0u,
	                     NSUInteger dst_byte_offset = 0u) const
	{
		if (count == 0u)
			return;
		ElemParams p{count};
		[enc setComputePipelineState:pso_copy_f32];
		[enc setBuffer:src offset:src_byte_offset atIndex:0];
		[enc setBuffer:dst offset:dst_byte_offset atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		dispatch_1d(enc, pso_copy_f32, count);
	}

	int upload_f32(const std::vector<float> &v, size_t expected_elems, id<MTLBuffer> &out_buf)
	{
		release_buf(out_buf);
		if (v.empty())
			return 0;
		if (expected_elems > 0u && v.size() != expected_elems)
			return -EINVAL;
		size_t bytes = 0u;
		if (__builtin_mul_overflow(v.size(), sizeof(float), &bytes))
			return -EINVAL;
		const uint64_t max_buf = rt.max_buffer_length();
		if (max_buf > 0u && bytes > max_buf)
			return -ENOMEM;
		id<MTLBuffer> buf = upload_raw_buf(v.data(), bytes);
		if (buf == nil)
			return -ENOMEM;
		out_buf = buf;
		return 0;
	}

	int upload_f16_buf(const float *src, size_t rows, size_t cols, id<MTLBuffer> &out_buf)
	{
		release_buf(out_buf);
		if (!src || rows == 0u || cols == 0u)
			return -EINVAL;
		size_t elems = 0u, bytes = 0u;
		if (__builtin_mul_overflow(rows, cols, &elems) ||
		    __builtin_mul_overflow(elems, sizeof(uint16_t), &bytes))
			return -EINVAL;
		const uint64_t max_buf = rt.max_buffer_length();
		if (max_buf > 0u && bytes > max_buf)
			return -ENOMEM;
		id<MTLBuffer> buf = alloc_shared_buf(bytes);
		if (buf == nil)
			return -ENOMEM;
		uint16_t *dst = static_cast<uint16_t *>([buf contents]);
		for (size_t i = 0u; i < elems; i++)
			dst[i] = f32_to_f16(src[i]);
		out_buf = buf;
		return 0;
	}

	int upload_f16_matrix(const std::vector<float> &w, uint32_t K, uint32_t R, MetalWeight &out)
	{
		release_weight(out);
		if (K == 0u || R == 0u || w.size() != static_cast<size_t>(K) * R)
			return -EINVAL;
		id<MTLBuffer> buf = nil;
		int rc = upload_f16_buf(w.data(), R, K, buf);
		if (rc != 0)
			return rc;
		rc = make_f16_metal_weight(buf, K, R, out);
		if (rc != 0) {
			release_buf(buf);
			return rc;
		}
		if (!qreg.supports_weight(out)) {
			release_weight(out);
			return -ENOTSUP;
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* DFlash2 internals                                                  */
	/* ------------------------------------------------------------------ */

	void d2_restart(uint64_t at)
	{
		d2_ring_lo = at;
		d2_next_pos = at;
	}

	void release_dflash2(MetalDflash2 &m, bool sync_target_queue = true)
	{
		(void)sync_own();
		if (sync_target_queue && rt.queue() != nil && bridge.sync_target)
			(void)bridge.sync_target();
		release_weight(m.fc);
		release_buf(m.fc_b);
		release_buf(m.hidden_norm_w);
		release_buf(m.norm_w);
		for (MetalDflash2Layer &dl : m.layers) {
			release_buf(dl.input_ln_w);
			release_buf(dl.post_ln_w);
			release_weight(dl.q_proj);
			release_weight(dl.k_proj);
			release_weight(dl.v_proj);
			release_weight(dl.o_proj);
			release_buf(dl.q_bias);
			release_buf(dl.k_bias);
			release_buf(dl.v_bias);
			release_buf(dl.o_bias);
			release_buf(dl.q_norm_w);
			release_buf(dl.k_norm_w);
			release_weight(dl.attn_conv_proj);
			release_buf(dl.attn_conv_base);
			release_weight(dl.mlp_conv_proj);
			release_buf(dl.mlp_conv_base);
			release_weight(dl.gate_proj);
			release_weight(dl.up_proj);
			release_weight(dl.down_proj);
			release_buf(dl.ring_k);
			release_buf(dl.ring_v);
		}
		m.layers.clear();
		release_weight(m.embed);
		release_weight(m.head);
		release_buf(m.head_codes2);
		release_buf(m.head_scales2);
		release_weight(m.sel_proj);
		release_buf(m.pred_cb);
		release_buf(m.succ_cb);
		id<MTLBuffer> *scratch_ptrs[] = {
			&m.x,       &m.xn,      &m.xc,       &m.q,        &m.k,          &m.v,
			&m.attn,    &m.proj,    &m.conv,     &m.craw,     &m.gate,       &m.up,
			&m.out_h,   &m.logits,  &m.proj_h,   &m.topk_ids, &m.topk_unary, &m.out_tok,
			&m.tok_ids, &m.ctx_raw, &m.ctx_proj, &m.ctx_k,    &m.ctx_v,
		};
		for (id<MTLBuffer> *p : scratch_ptrs)
			release_buf(*p);
		m = MetalDflash2{};
		rt.flush_residency();
	}

	int build_dflash2_head(const std::vector<float> &lm_head, uint32_t V, uint32_t H,
	                       MetalDflash2 &m)
	{
		const HeadScreenMode hs_mode = head_screen_mode();
		const bool want_2b = hs_mode != HeadScreenMode::Off &&
		                     pso_head_screen_draft_2b != nil &&
		                     (H % kHeadScreenGroupSize) == 0u &&
		                     (hs_mode == HeadScreenMode::On || V >= kHeadScreenMinVocab);
		if (want_2b) {
			HeadScreenData hs;
			if (build_head_screen_draft2b_f32(lm_head.data(), lm_head.size(), V, H,
			                                  hs) == 0 &&
			    hs.valid_draft2b()) {
				m.head_codes2 = upload_raw_buf(hs.codes2.data(),
				                               hs.codes2.size() * sizeof(uint32_t));
				m.head_scales2 = upload_raw_buf(
					hs.scales2.data(), hs.scales2.size() * sizeof(uint16_t));
				if (m.head_codes2 == nil || m.head_scales2 == nil) {
					release_buf(m.head_codes2);
					release_buf(m.head_scales2);
					return -ENOMEM;
				}
				m.head_2b = true;
				return 0;
			}
		}
		return upload_f16_matrix(lm_head, H, V, m.head);
	}

	int build_dflash2(const DFlash2ModelStore &store, const SidecarTargetBridge &tb,
	                  MetalDflash2 &m, std::string *err)
	{
		const DFlash2Config &c = store.config();
		const DFlash2Weights &w = store.weights();
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};

		if (!tb.target_cfg)
			return fail(-EINVAL, "DFlash2 target bridge is missing target_cfg");

		const uint32_t V = tb.target_cfg->vocab_size;
		const uint32_t H = c.hidden_size;
		const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
		if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u ||
		    c.num_attn_heads == 0u || c.num_kv_heads == 0u ||
		    (c.num_attn_heads % c.num_kv_heads) != 0u || c.head_dim == 0u ||
		    (c.head_dim & 1u) != 0u || c.head_dim > kDflash2MaxHeadDim ||
		    c.sliding_window == 0u || c.block_size < 2u ||
		    c.block_size > kDflash2MaxBlock || n_taps == 0u || c.mask_token_id < 0 ||
		    static_cast<uint32_t>(c.mask_token_id) >= V || !std::isfinite(c.rms_eps) ||
		    c.rms_eps <= 0.0f || !std::isfinite(c.rope_theta) || c.rope_theta <= 0.0f) {
			return fail(
				-EINVAL,
				"DFlash2 config is invalid or outside the Metal drafter limits");
		}
		if (static_cast<uint64_t>(c.sliding_window) + c.block_size > kDflash2MaxKeys) {
			return fail(-ENOTSUP, "DFlash2 sliding_window + block_size exceeds the "
			                      "Metal attention limit (" +
			                              std::to_string(kDflash2MaxKeys) + ")");
		}
		const size_t attn_tg = align16(
			(static_cast<size_t>(c.sliding_window) + c.block_size) * sizeof(float));
		const size_t fixed_tg =
			static_cast<size_t>(kDflash2MaxHeadDim + 32u) * sizeof(float);
		const size_t dev_max_tg =
			static_cast<size_t>([rt.device() maxThreadgroupMemoryLength]);
		if (dev_max_tg > 0u && attn_tg + fixed_tg > dev_max_tg) {
			return fail(-ENOTSUP, "DFlash2 sliding_window + block_size exceeds device "
			                      "threadgroup memory");
		}
		if (w.target_hidden_size != tb.target_cfg->d_model) {
			return fail(-EINVAL, "DFlash2 target_hidden_size " +
			                             std::to_string(w.target_hidden_size) +
			                             " != target d_model " +
			                             std::to_string(tb.target_cfg->d_model));
		}
		for (uint32_t id : c.target_layer_ids) {
			if (id < tb.layer_start || id >= tb.layer_end) {
				return fail(-EINVAL, "DFlash2 target layer " + std::to_string(id) +
				                             " is not an owned trunk layer [" +
				                             std::to_string(tb.layer_start) + ", " +
				                             std::to_string(tb.layer_end) + ")");
			}
		}
		if (bridge.validate_tap_layers) {
			std::string why;
			if (bridge.validate_tap_layers(c.target_layer_ids, &why) != 0)
				return fail(-ENOTSUP, "DFlash2 target_layer_ids: " + why);
		}
		if (c.vocab_size != 0u && c.vocab_size != V) {
			return fail(-EINVAL, "DFlash2 vocab_size " + std::to_string(c.vocab_size) +
			                             " != target vocab_size " + std::to_string(V));
		}
		const uint64_t q_dim64 = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
		const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
		const uint64_t fc_in64 = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
		const uint64_t lim = std::numeric_limits<uint32_t>::max();
		if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim ||
		    static_cast<uint64_t>(V) * H > lim * 8ull)
			return fail(-EINVAL, "DFlash2 dimensions overflow 32-bit kernel indexing");
		if (w.layers.size() != c.num_hidden_layers)
			return fail(-EINVAL, "DFlash2 layer count does not match its weights");

		bool any_conv = false;
		for (const DFlash2LayerWeights &lw : w.layers) {
			if (lw.attn_conv_kernel_proj_w.empty() !=
			            lw.attn_conv_base_kernel.empty() ||
			    lw.mlp_conv_kernel_proj_w.empty() != lw.mlp_conv_base_kernel.empty())
				return fail(-EINVAL, "DFlash2 conv base_kernel and "
				                     "kernel_projection must come as a pair");
			any_conv = any_conv || !lw.attn_conv_kernel_proj_w.empty() ||
			           !lw.mlp_conv_kernel_proj_w.empty();
		}
		uint32_t conv_rows = 0u;
		if (any_conv) {
			const uint64_t rows64 = 2ull * c.conv_kernel_size * c.conv_groups();
			if (c.conv_kernel_size == 0u || c.conv_kernel_size > c.block_size ||
			    c.conv_group_size == 0u || rows64 > lim) {
				return fail(-EINVAL, "DFlash2 conv_kernel_size / conv_group_size "
				                     "is invalid or outside the Metal "
				                     "drafter limits");
			}
			conv_rows = static_cast<uint32_t>(rows64);
		}

		uint32_t sel_vocab = 0u;
		if (w.has_selector) {
			const size_t cb = w.selector.predecessor_codebook.size();
			if (c.selector_rank == 0u || c.selector_top_k == 0u ||
			    c.selector_top_k > kDflash2MaxTopK || cb == 0u ||
			    cb != w.selector.successor_codebook.size() ||
			    (cb % c.selector_rank) != 0u ||
			    w.selector.hidden_projection_w.size() !=
			            static_cast<size_t>(c.selector_rank) * H)
				return fail(-EINVAL, "DFlash2 selector is invalid or outside the "
				                     "Metal drafter limits");
			sel_vocab = static_cast<uint32_t>(cb / c.selector_rank);
			if (sel_vocab < V)
				return fail(
					-EINVAL,
					"DFlash2 selector codebook is smaller than the vocabulary");
		}

		const bool same_width = (H == tb.target_cfg->d_model);
		const MetalWeight *target_emb =
			static_cast<const MetalWeight *>(tb.embed_tokens_weight);
		const MetalWeight *target_head =
			static_cast<const MetalWeight *>(tb.lm_head_weight);
		const bool own_embed = !w.embed_tokens_w.empty();
		const bool own_head = !w.lm_head_w.empty();
		if (!own_embed && !(same_width && valid_borrowed_embed(target_emb, H, V)))
			return fail(-EINVAL, "DFlash2 checkpoint has no embed_tokens and no target "
			                     "embedding of its width/vocab");
		if (!own_head && !(same_width && valid_borrowed_head(target_head, H, V)))
			return fail(-EINVAL, "DFlash2 checkpoint has no lm_head and no target "
			                     "lm_head of its width");
		if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
		    (own_head && w.lm_head_w.size() != static_cast<size_t>(V) * H))
			return fail(-EINVAL, "DFlash2 embed_tokens / lm_head size does not match "
			                     "vocab_size * hidden_size");

		m.cfg = c;
		m.cfg.target_hidden_size = w.target_hidden_size;
		m.cfg.vocab_size = V;
		m.H = H;
		m.I = c.intermediate_size;
		m.n_head = c.num_attn_heads;
		m.n_kv = c.num_kv_heads;
		m.head_dim = c.head_dim;
		m.q_dim = static_cast<uint32_t>(q_dim64);
		m.kv_dim = static_cast<uint32_t>(kv_dim64);
		m.B = c.block_size;
		m.V = V;
		m.kv_cap = c.sliding_window + std::max<uint32_t>(c.block_size, 32u);
		m.n_taps = n_taps;
		m.ks = any_conv ? c.conv_kernel_size : 0u;
		m.group_size = c.conv_group_size;
		m.has_selector = w.has_selector;
		m.R = w.has_selector ? c.selector_rank : 0u;
		m.topk = w.has_selector ? std::min<uint32_t>(c.selector_top_k, V) : 1u;
		m.own_embed = own_embed;
		m.own_head = own_head;

		int rc = upload_f16_matrix(w.fc_w, static_cast<uint32_t>(fc_in64), H, m.fc);
		if (rc == 0)
			rc = upload_f32(w.fc_b, H, m.fc_b);
		if (rc == 0)
			rc = upload_f32(w.hidden_norm_w, H, m.hidden_norm_w);
		if (rc == 0)
			rc = upload_f32(w.norm_w, H, m.norm_w);
		if (rc != 0)
			return fail(rc, "DFlash2: uploading the fc / norm weights failed");

		const size_t ring_bytes = static_cast<size_t>(m.kv_cap) * m.kv_dim * sizeof(float);
		m.layers.resize(c.num_hidden_layers);
		for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
			const DFlash2LayerWeights &lw = w.layers[l];
			MetalDflash2Layer &dl = m.layers[l];
			rc = upload_f32(lw.input_layernorm_w, H, dl.input_ln_w);
			if (rc == 0)
				rc = upload_f32(lw.post_attention_layernorm_w, H, dl.post_ln_w);
			if (rc == 0)
				rc = upload_f16_matrix(lw.q_proj_w, H, m.q_dim, dl.q_proj);
			if (rc == 0)
				rc = upload_f16_matrix(lw.k_proj_w, H, m.kv_dim, dl.k_proj);
			if (rc == 0)
				rc = upload_f16_matrix(lw.v_proj_w, H, m.kv_dim, dl.v_proj);
			if (rc == 0)
				rc = upload_f16_matrix(lw.o_proj_w, m.q_dim, H, dl.o_proj);
			if (rc == 0)
				rc = upload_f32(lw.q_bias, m.q_dim, dl.q_bias);
			if (rc == 0)
				rc = upload_f32(lw.k_bias, m.kv_dim, dl.k_bias);
			if (rc == 0)
				rc = upload_f32(lw.v_bias, m.kv_dim, dl.v_bias);
			if (rc == 0)
				rc = upload_f32(lw.o_bias, H, dl.o_bias);
			if (rc == 0)
				rc = upload_f32(lw.q_norm_w, m.head_dim, dl.q_norm_w);
			if (rc == 0)
				rc = upload_f32(lw.k_norm_w, m.head_dim, dl.k_norm_w);
			if (rc == 0 && !lw.attn_conv_kernel_proj_w.empty()) {
				rc = upload_f16_matrix(lw.attn_conv_kernel_proj_w, H, conv_rows,
				                       dl.attn_conv_proj);
				if (rc == 0)
					rc = upload_f32(lw.attn_conv_base_kernel,
					                static_cast<size_t>(2u) *
					                        c.conv_kernel_size * H,
					                dl.attn_conv_base);
			}
			if (rc == 0 && !lw.mlp_conv_kernel_proj_w.empty()) {
				rc = upload_f16_matrix(lw.mlp_conv_kernel_proj_w, H, conv_rows,
				                       dl.mlp_conv_proj);
				if (rc == 0)
					rc = upload_f32(lw.mlp_conv_base_kernel,
					                static_cast<size_t>(2u) *
					                        c.conv_kernel_size * H,
					                dl.mlp_conv_base);
			}
			if (rc == 0)
				rc = upload_f16_matrix(lw.gate_proj_w, H, m.I, dl.gate_proj);
			if (rc == 0)
				rc = upload_f16_matrix(lw.up_proj_w, H, m.I, dl.up_proj);
			if (rc == 0)
				rc = upload_f16_matrix(lw.down_proj_w, m.I, H, dl.down_proj);
			if (rc == 0) {
				dl.ring_k = alloc_shared_buf(ring_bytes);
				dl.ring_v = alloc_shared_buf(ring_bytes);
				if (dl.ring_k == nil || dl.ring_v == nil)
					rc = -ENOMEM;
			}
		}
		if (rc != 0)
			return fail(rc, "DFlash2: uploading the layer weights failed");

		if (w.has_selector) {
			rc = upload_f16_matrix(w.selector.hidden_projection_w, H, m.R, m.sel_proj);
			if (rc == 0)
				rc = upload_f16_buf(w.selector.predecessor_codebook.data(),
				                    sel_vocab, m.R, m.pred_cb);
			if (rc == 0)
				rc = upload_f16_buf(w.selector.successor_codebook.data(), sel_vocab,
				                    m.R, m.succ_cb);
			if (rc != 0)
				return fail(rc, "DFlash2: uploading the selector failed");
		}
		if (own_embed) {
			rc = upload_f16_matrix(w.embed_tokens_w, H, V, m.embed);
			if (rc != 0)
				return fail(rc, "DFlash2: uploading embed_tokens failed");
		}
		if (own_head) {
			rc = build_dflash2_head(w.lm_head_w, V, H, m);
			if (rc != 0)
				return fail(rc, "DFlash2: uploading lm_head failed");
		}

		const size_t B = m.B;
		const size_t nd = static_cast<size_t>(m.B) - 1u;
		const size_t fsz = sizeof(float);
		struct Scratch {
			id<MTLBuffer> *slot;
			size_t bytes;
		};
		const Scratch scratch[] = {
			{&m.x, B * H * fsz},
			{&m.xn, B * H * fsz},
			{&m.xc, B * H * fsz},
			{&m.proj, B * H * fsz},
			{&m.conv, B * H * fsz},
			{&m.out_h, B * H * fsz},
			{&m.q, B * m.q_dim * fsz},
			{&m.attn, B * m.q_dim * fsz},
			{&m.k, B * m.kv_dim * fsz},
			{&m.v, B * m.kv_dim * fsz},
			{&m.craw, B * std::max<size_t>(conv_rows, 1u) * fsz},
			{&m.gate, B * m.I * fsz},
			{&m.up, B * m.I * fsz},
			{&m.logits, nd * V * fsz},
			{&m.proj_h, nd * std::max<size_t>(m.R, 1u) * fsz},
			{&m.topk_ids, nd * m.topk * sizeof(int32_t)},
			{&m.topk_unary, nd * m.topk * fsz},
			{&m.out_tok, B * sizeof(int32_t)},
			{&m.tok_ids, B * sizeof(int32_t)},
			{&m.ctx_raw, static_cast<size_t>(kDflash2IngestChunk) * H * fsz},
			{&m.ctx_proj, static_cast<size_t>(kDflash2IngestChunk) * H * fsz},
			{&m.ctx_k, static_cast<size_t>(kDflash2IngestChunk) * m.kv_dim * fsz},
			{&m.ctx_v, static_cast<size_t>(kDflash2IngestChunk) * m.kv_dim * fsz},
		};
		for (const Scratch &s : scratch) {
			*s.slot = alloc_shared_buf(s.bytes);
			if (*s.slot == nil)
				return fail(
					-ENOMEM,
					"DFlash2: out of device memory for the drafter scratch");
		}
		m.loaded = true;
		return 0;
	}

	void encode_d2_head_norm_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                              id<MTLBuffer> norm_w, uint32_t n_rows, uint32_t n_heads,
	                              uint32_t pos0) const
	{
		Dflash2HeadNormRopeParams p{};
		p.n_heads = n_heads;
		p.head_dim = d2.head_dim;
		p.eps = d2.cfg.rms_eps;
		p.pos0 = pos0;
		p.rope_theta = d2.cfg.rope_theta;
		p.has_norm = (norm_w != nil) ? 1u : 0u;
		[enc setComputePipelineState:pso_d2_head_norm_rope];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:(norm_w != nil ? norm_w : dummy_buf) offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake(n_heads, n_rows, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void encode_d2_ring_store(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> k_src,
	                          id<MTLBuffer> v_src, id<MTLBuffer> ring_k, id<MTLBuffer> ring_v,
	                          uint32_t n_rows, uint32_t first_pos) const
	{
		Dflash2RingStoreParams p{};
		p.n_rows = n_rows;
		p.kv_dim = d2.kv_dim;
		p.first_pos = first_pos;
		p.kv_cap = d2.kv_cap;
		[enc setComputePipelineState:pso_d2_ring_store];
		[enc setBuffer:k_src offset:0 atIndex:0];
		[enc setBuffer:v_src offset:0 atIndex:1];
		[enc setBuffer:ring_k offset:0 atIndex:2];
		[enc setBuffer:ring_v offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		dispatch_1d(enc, pso_d2_ring_store, n_rows * d2.kv_dim);
	}

	void encode_d2_causal_conv(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                           id<MTLBuffer> base, uint32_t side, id<MTLBuffer> out) const
	{
		Dflash2CausalConvParams p{};
		p.hidden = d2.H;
		p.group_size = d2.group_size;
		p.taps = d2.ks;
		p.side = side;
		[enc setComputePipelineState:pso_d2_causal_conv];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:d2.craw offset:0 atIndex:1];
		[enc setBuffer:base offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((d2.H + 255u) / 256u, d2.B, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	int d2_ingest(const SidecarTargetBridge &tb, uint32_t row0, uint32_t count,
	              uint64_t abs_first)
	{
		if (!runtime_matches_built()) {
			invalidate_stale_runtime();
			return -ENODEV;
		}
		if (count == 0u)
			return 0;
		const MetalDflash2 &m = d2;
		id<MTLBuffer> tap_stage_buf = nil;
		size_t row_floats = 0u;
		int rc = validate_tap_stage(tb, m.n_taps, m.cfg.target_hidden_size, row0, count,
		                            tap_stage_buf, row_floats);
		if (rc != 0)
			return rc;
		const MatmulPath mp = matmul_path();
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			for (uint32_t off = 0u; rc == 0 && off < count;
			     off += kDflash2IngestChunk) {
				const uint32_t cnt = std::min(kDflash2IngestChunk, count - off);
				const uint32_t first = static_cast<uint32_t>(abs_first + off);
				const size_t taps_bytes = (static_cast<size_t>(row0) + off) *
				                          row_floats * sizeof(float);
				/* Raw target residuals can exceed FP16 range: fc stays on the FP32 scalar kernel. */
				rc = qreg.encode_matmul(enc, tap_stage_buf, taps_bytes, cnt, m.fc,
				                        m.fc_b, dummy_buf, m.ctx_raw,
				                        MatmulPath::Scalar);
				if (rc != 0)
					break;
				encode_rmsnorm(enc, m.ctx_raw, 0u, m.hidden_norm_w, m.ctx_proj, cnt,
				               m.H, m.cfg.rms_eps);
				for (size_t l = 0u; l < m.layers.size(); l++) {
					const MetalDflash2Layer &dl = m.layers[l];
					rc = qreg.encode_matmul(enc, m.ctx_proj, 0u, cnt, dl.k_proj,
					                        dl.k_bias, dummy_buf, m.ctx_k, mp);
					if (rc == 0) {
						rc = qreg.encode_matmul(enc, m.ctx_proj, 0u, cnt,
						                        dl.v_proj, dl.v_bias,
						                        dummy_buf, m.ctx_v, mp);
					}
					if (rc != 0)
						break;
					encode_d2_head_norm_rope(enc, m.ctx_k, dl.k_norm_w, cnt,
					                         m.n_kv, first);
					encode_d2_ring_store(enc, m.ctx_k, m.ctx_v, dl.ring_k,
					                     dl.ring_v, cnt, first);
				}
			}

			[enc endEncoding];
			if (rc != 0) {
				(void)sync_all();
				return rc;
			}
			commit_cb(cb);
		}
		return 0;
	}

	int d2_draft_pass(const SidecarTargetBridge &tb, int32_t anchor_token, uint32_t pos,
	                  std::vector<float> *logits_out)
	{
		if (!runtime_matches_built()) {
			invalidate_stale_runtime();
			return -ENODEV;
		}
		MetalDflash2 &m = d2;
		const MetalWeight *target_emb =
			static_cast<const MetalWeight *>(tb.embed_tokens_weight);
		const MetalWeight *target_head =
			static_cast<const MetalWeight *>(tb.lm_head_weight);
		if (!m.own_embed && !valid_borrowed_embed(target_emb, m.H, m.V))
			return -EINVAL;
		if (!m.own_head && !m.head_2b && !valid_borrowed_head(target_head, m.H, m.V))
			return -EINVAL;

		const uint32_t B = m.B;
		const uint32_t H = m.H;
		const uint32_t nd = B - 1u;
		const uint32_t V = m.V;
		const uint32_t sw = m.cfg.sliding_window;
		const float eps = m.cfg.rms_eps;
		const MatmulPath mp = matmul_path();

		const uint64_t win_lo =
			std::max<uint64_t>(d2_ring_lo, (pos > sw) ? (pos - sw) : 0u);
		const uint32_t win_start = static_cast<uint32_t>(win_lo);
		const uint32_t win_len = pos - win_start;

		m.host_tok_ids.assign(B, m.cfg.mask_token_id);
		m.host_tok_ids[0] = anchor_token;
		std::memcpy([m.tok_ids contents], m.host_tok_ids.data(),
		            static_cast<size_t>(B) * sizeof(int32_t));

		int rc = 0;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			rc = qreg.encode_embed(enc, m.own_embed ? m.embed : *target_emb, nullptr,
			                       m.tok_ids, m.x, B, H);
			const uint32_t is_causal = m.cfg.is_causal ? 1u : 0u;
			for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
				const MetalDflash2Layer &dl = m.layers[l];
				encode_rmsnorm(enc, m.x, 0u, dl.input_ln_w, m.xn, B, H, eps);
				id<MTLBuffer> attn_in = m.xn;
				if (dl.attn_conv_proj.valid()) {
					rc = qreg.encode_matmul(enc, m.xn, 0u, B, dl.attn_conv_proj,
					                        nil, dummy_buf, m.craw, mp);
					if (rc == 0)
						encode_d2_causal_conv(enc, m.xn, dl.attn_conv_base,
						                      0u, m.xc);
					attn_in = m.xc;
				}
				if (rc == 0)
					rc = qreg.encode_matmul(enc, attn_in, 0u, B, dl.q_proj,
					                        dl.q_bias, dummy_buf, m.q, mp);
				if (rc == 0)
					rc = qreg.encode_matmul(enc, attn_in, 0u, B, dl.k_proj,
					                        dl.k_bias, dummy_buf, m.k, mp);
				if (rc == 0)
					rc = qreg.encode_matmul(enc, attn_in, 0u, B, dl.v_proj,
					                        dl.v_bias, dummy_buf, m.v, mp);
				if (rc != 0)
					break;
				encode_d2_head_norm_rope(enc, m.q, dl.q_norm_w, B, m.n_head, pos);
				encode_d2_head_norm_rope(enc, m.k, dl.k_norm_w, B, m.n_kv, pos);

				Dflash2SwGqaAttnParams ap{};
				ap.block_rows = B;
				ap.n_head = m.n_head;
				ap.n_kv = m.n_kv;
				ap.head_dim = m.head_dim;
				ap.win_start = win_start;
				ap.win_len = win_len;
				ap.kv_cap = m.kv_cap;
				ap.sliding_window = sw;
				ap.is_causal = is_causal;
				const NSUInteger tg_bytes = static_cast<NSUInteger>(
					align16(static_cast<size_t>(win_len + B) * sizeof(float)));
				[enc setComputePipelineState:pso_d2_attn];
				[enc setBuffer:m.q offset:0 atIndex:0];
				[enc setBuffer:m.k offset:0 atIndex:1];
				[enc setBuffer:m.v offset:0 atIndex:2];
				[enc setBuffer:dl.ring_k offset:0 atIndex:3];
				[enc setBuffer:dl.ring_v offset:0 atIndex:4];
				[enc setBuffer:m.attn offset:0 atIndex:5];
				[enc setBytes:&ap length:sizeof(ap) atIndex:6];
				[enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
				[enc dispatchThreadgroups:MTLSizeMake(m.n_head, B, 1u)
					threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

				rc = qreg.encode_matmul(enc, m.attn, 0u, B, dl.o_proj, dl.o_bias,
				                        dummy_buf, m.proj, mp);
				if (rc != 0)
					break;
				id<MTLBuffer> delta = m.proj;
				if (dl.attn_conv_proj.valid()) {
					encode_d2_causal_conv(enc, m.proj, dl.attn_conv_base, 1u,
					                      m.conv);
					delta = m.conv;
				}
				encode_add_residual(enc, m.x, delta, B * H);

				encode_rmsnorm(enc, m.x, 0u, dl.post_ln_w, m.xn, B, H, eps);
				id<MTLBuffer> mlp_in = m.xn;
				if (dl.mlp_conv_proj.valid()) {
					rc = qreg.encode_matmul(enc, m.xn, 0u, B, dl.mlp_conv_proj,
					                        nil, dummy_buf, m.craw, mp);
					if (rc == 0)
						encode_d2_causal_conv(enc, m.xn, dl.mlp_conv_base,
						                      0u, m.xc);
					mlp_in = m.xc;
				}
				if (rc == 0)
					rc = qreg.encode_matmul(enc, mlp_in, 0u, B, dl.gate_proj,
					                        nil, dummy_buf, m.gate, mp);
				if (rc == 0)
					rc = qreg.encode_matmul(enc, mlp_in, 0u, B, dl.up_proj, nil,
					                        dummy_buf, m.up, mp);
				if (rc != 0)
					break;
				{
					ElemParams ep{B * m.I};
					[enc setComputePipelineState:pso_swiglu];
					[enc setBuffer:m.gate offset:0 atIndex:0];
					[enc setBuffer:m.up offset:0 atIndex:1];
					[enc setBuffer:m.gate offset:0 atIndex:2];
					[enc setBytes:&ep length:sizeof(ep) atIndex:3];
					dispatch_1d(enc, pso_swiglu, B * m.I);
				}
				rc = qreg.encode_matmul(enc, m.gate, 0u, B, dl.down_proj, nil,
				                        dummy_buf, m.proj, mp);
				if (rc != 0)
					break;
				delta = m.proj;
				if (dl.mlp_conv_proj.valid()) {
					encode_d2_causal_conv(enc, m.proj, dl.mlp_conv_base, 1u,
					                      m.conv);
					delta = m.conv;
				}
				encode_add_residual(enc, m.x, delta, B * H);
			}

			if (rc == 0) {
				encode_rmsnorm(enc, m.x, 0u, m.norm_w, m.out_h, B, H, eps);
				const size_t draft_off = static_cast<size_t>(H) * sizeof(float);
				if (m.head_2b) {
					HeadScreenDraft2bParams hp{};
					hp.V = V;
					hp.K = H;
					[enc setComputePipelineState:pso_head_screen_draft_2b];
					[enc setBuffer:m.out_h
						 offset:static_cast<NSUInteger>(draft_off)
						atIndex:0];
					[enc setBuffer:m.head_codes2 offset:0 atIndex:1];
					[enc setBuffer:m.head_scales2 offset:0 atIndex:2];
					[enc setBuffer:m.logits offset:0 atIndex:3];
					[enc setBytes:&hp length:sizeof(hp) atIndex:4];
					[enc dispatchThreadgroups:
							MTLSizeMake((V + kHeadScreenBlockRows -
					                             1u) / kHeadScreenBlockRows,
					                            nd, 1u)
						threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
				} else {
					rc = qreg.encode_matmul(enc, m.out_h, draft_off, nd,
					                        m.own_head ? m.head : *target_head,
					                        nil, dummy_buf, m.logits, mp);
				}
				if (rc == 0 && m.has_selector) {
					rc = qreg.encode_matmul(enc, m.out_h, draft_off, nd,
					                        m.sel_proj, nil, dummy_buf,
					                        m.proj_h, mp);
				}
				if (rc == 0) {
					Dflash2SelectorTopkParams tp{};
					tp.V = V;
					tp.K = m.topk;
					[enc setComputePipelineState:pso_d2_topk];
					[enc setBuffer:m.logits offset:0 atIndex:0];
					[enc setBuffer:m.topk_ids offset:0 atIndex:1];
					[enc setBuffer:m.topk_unary offset:0 atIndex:2];
					[enc setBuffer:m.out_tok offset:0 atIndex:3];
					[enc setBytes:&tp length:sizeof(tp) atIndex:4];
					[enc dispatchThreadgroups:MTLSizeMake(nd, 1u, 1u)
						threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
				}
				if (rc == 0 && m.has_selector) {
					Dflash2SelectorGreedyParams gp{};
					gp.anchor_token = static_cast<uint32_t>(anchor_token);
					gp.n_draft = nd;
					gp.K = m.topk;
					gp.R = m.R;
					[enc setComputePipelineState:pso_d2_greedy];
					[enc setBuffer:m.topk_ids offset:0 atIndex:0];
					[enc setBuffer:m.topk_unary offset:0 atIndex:1];
					[enc setBuffer:m.proj_h offset:0 atIndex:2];
					[enc setBuffer:m.pred_cb offset:0 atIndex:3];
					[enc setBuffer:m.succ_cb offset:0 atIndex:4];
					[enc setBuffer:m.out_tok offset:0 atIndex:5];
					[enc setBytes:&gp length:sizeof(gp) atIndex:6];
					[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
						threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
				}
			}

			[enc endEncoding];
			if (rc != 0) {
				(void)sync_all();
				return rc;
			}
			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
		}

		m.host_out_tok.assign(nd, 0);
		std::memcpy(m.host_out_tok.data(), [m.out_tok contents],
		            static_cast<size_t>(nd) * sizeof(int32_t));
		if (logits_out != nullptr) {
			const size_t n_floats = static_cast<size_t>(nd) * V;
			logits_out->assign(n_floats, 0.0f);
			std::memcpy(logits_out->data(), [m.logits contents],
			            n_floats * sizeof(float));
		}
		return 0;
	}

	int load_dflash2_drafter(const std::string &dir, std::string *err)
	{
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};
		int rc = ensure_pipelines(err);
		if (rc != 0)
			return rc;
		if (e3.loaded)
			return fail(-EBUSY,
			            "cannot load DFlash2 while an EAGLE-3 drafter is loaded");

		const SidecarTargetBridge tb =
			bridge.target_view ? bridge.target_view() : SidecarTargetBridge{};
		if (!tb.has_trunk_layers || !tb.target_cfg)
			return fail(-EINVAL,
			            "DFlash2 needs a backend that owns the target trunk layers");

		DFlash2ModelStore store;
		std::string sub_err;
		rc = store.open(dir, &sub_err);
		if (rc != 0)
			return fail(rc, "DFlash2 checkpoint '" + dir + "': " + sub_err);

		MetalDflash2 fresh;
		rc = build_dflash2(store, tb, fresh, &sub_err);
		if (rc != 0) {
			release_dflash2(fresh);
			return fail(rc, sub_err);
		}
		release_dflash2(d2);
		d2 = std::move(fresh);
		if (bridge.on_drafter_loaded)
			bridge.on_drafter_loaded(d2.cfg.target_layer_ids);
		else
			invalidate_tap_stage();
		d2_restart(0u);
		rt.flush_residency();
		return 0;
	}

	int commit_dflash2_taps(const SidecarTargetBridge &tb, uint32_t n_accepted_tokens)
	{
		if (n_accepted_tokens > tb.tap_stage_rows)
			return -EINVAL;
		const uint32_t n = n_accepted_tokens;
		if (n == 0u) {
			invalidate_tap_stage();
			return 0;
		}
		if (!d2.loaded)
			return -ENOTSUP;

		const uint64_t first_pos = tb.tap_stage_pos;
		if (first_pos != d2_next_pos)
			d2_restart(first_pos);
		const uint32_t skip = (n > d2.kv_cap) ? (n - d2.kv_cap) : 0u;
		int rc = d2_ingest(tb, skip, n - skip, first_pos + skip);
		if (rc != 0) {
			(void)sync_all();
			d2_restart(first_pos);
			return rc;
		}
		d2_next_pos = first_pos + n;
		d2_ring_lo = std::max<uint64_t>(
			d2_ring_lo, (d2_next_pos > d2.kv_cap) ? (d2_next_pos - d2.kv_cap) : 0u);
		invalidate_tap_stage();
		return 0;
	}

	int run_dflash2_draft_block(const SidecarTargetBridge &tb, int32_t anchor_token,
	                            uint32_t pos, uint32_t max_drafts,
	                            std::vector<int32_t> &out_tokens,
	                            std::vector<float> *out_logits, std::string *err)
	{
		out_tokens.clear();
		if (out_logits)
			out_logits->clear();
		auto fail = [&](int rc, const char *msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (!d2.loaded)
			return fail(-ENOTSUP, "no DFlash2 drafter is loaded");
		if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= d2.V)
			return fail(-EINVAL, "anchor_token out of range for DFlash2 vocab_size");
		if (static_cast<uint64_t>(pos) + d2.B > std::numeric_limits<uint32_t>::max())
			return fail(-EINVAL, "DFlash2 draft position exceeds 32-bit range");
		if (max_drafts == 0u)
			return 0;
		if (pos != d2_next_pos)
			d2_restart(pos);

		const uint32_t n_draft = d2.B - 1u;
		const uint32_t n_out = std::min(max_drafts, n_draft);
		int rc = d2_draft_pass(tb, anchor_token, pos, out_logits);
		if (rc != 0)
			return fail(rc, "DFlash2 draft pass failed on the device");
		for (uint32_t i = 0u; i < n_out; i++) {
			if (d2.host_out_tok[i] < 0 ||
			    static_cast<uint32_t>(d2.host_out_tok[i]) >= d2.V) {
				if (out_logits)
					out_logits->clear();
				return fail(-ERANGE, "DFlash2 drafter produced non-finite logits");
			}
		}
		out_tokens.assign(d2.host_out_tok.begin(), d2.host_out_tok.begin() + n_out);
		if (out_logits)
			out_logits->resize(static_cast<size_t>(n_out) * d2.V);
		return 0;
	}

	int rollback_dflash2_kv(size_t new_kv_len, std::string *err)
	{
		if (!d2.loaded)
			return 0;
		if (new_kv_len > d2_next_pos) {
			if (err)
				*err = "cannot roll the DFlash2 context forward past its committed "
				       "end";
			return -ERANGE;
		}
		if (new_kv_len <= d2_ring_lo)
			d2_restart(new_kv_len);
		else
			d2_next_pos = new_kv_len;
		invalidate_tap_stage();
		return 0;
	}

	int reset_dflash2_state()
	{
		d2_restart(0u);
		invalidate_tap_stage();
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* EAGLE-3 internals                                                  */
	/* ------------------------------------------------------------------ */

	void release_eagle3(MetalEagle3 &m, bool sync_target_queue = true)
	{
		(void)sync_own();
		if (sync_target_queue && rt.queue() != nil && bridge.sync_target)
			(void)bridge.sync_target();
		release_weight(m.fc);
		release_buf(m.fc_b);
		release_buf(m.norm_w);
		release_buf(m.d2t_dev);
		for (MetalEagle3Layer &el : m.layers) {
			release_buf(el.input_ln_w);
			release_buf(el.hidden_norm_w);
			release_buf(el.post_ln_w);
			release_weight(el.q_proj);
			release_weight(el.k_proj);
			release_weight(el.v_proj);
			release_weight(el.o_proj);
			release_buf(el.q_bias);
			release_buf(el.k_bias);
			release_buf(el.v_bias);
			release_buf(el.o_bias);
			release_buf(el.q_norm_w);
			release_buf(el.k_norm_w);
			release_weight(el.gate_proj);
			release_weight(el.up_proj);
			release_weight(el.down_proj);
			release_buf(el.k_cache);
			release_buf(el.v_cache);
		}
		m.layers.clear();
		release_weight(m.embed);
		release_weight(m.head);
		id<MTLBuffer> *scratch_ptrs[] = {
			&m.x,       &m.xn,          &m.cat_in,       &m.q,
			&m.k,       &m.v,           &m.attn,         &m.proj,
			&m.gate,    &m.up,          &m.ctx_fused,    &m.ctx_emb,
			&m.ctx_hid, &m.seed_hidden, &m.seed_bak,     &m.cur_tok,
			&m.out_tok, &m.logits_step, &m.logits_steps,
		};
		for (id<MTLBuffer> *p : scratch_ptrs)
			release_buf(*p);
		m = MetalEagle3{};
		rt.flush_residency();
	}

	int ensure_e3_kv_cap(uint32_t need_len)
	{
		if (need_len <= e3.kv_cap)
			return 0;
		if (need_len > e3.cfg.max_position_embeddings)
			return -ERANGE;
		uint32_t new_cap = std::max<uint32_t>(256u, e3.kv_cap);
		while (new_cap < need_len) {
			if (new_cap > e3.cfg.max_position_embeddings / 2u) {
				new_cap = e3.cfg.max_position_embeddings;
				break;
			}
			new_cap *= 2u;
		}
		new_cap = std::min(new_cap, e3.cfg.max_position_embeddings);
		if (new_cap < need_len)
			return -ERANGE;

		size_t new_bytes = 0u;
		if (!checked_mul_bytes(static_cast<size_t>(new_cap), static_cast<size_t>(e3.kv_dim),
		                       sizeof(float), new_bytes)) {
			return -EINVAL;
		}
		const uint64_t max_buf = rt.max_buffer_length();
		if (max_buf > 0u && new_bytes > max_buf)
			return -ENOMEM;
		const size_t L = e3.layers.size();
		std::vector<id<MTLBuffer>> new_k(L, nil);
		std::vector<id<MTLBuffer>> new_v(L, nil);
		auto free_tmp = [&]() {
			for (size_t l = 0u; l < L; l++) {
				release_buf(new_k[l]);
				release_buf(new_v[l]);
			}
		};
		for (size_t l = 0u; l < L; l++) {
			new_k[l] = alloc_shared_buf(new_bytes);
			new_v[l] = alloc_shared_buf(new_bytes);
			if (new_k[l] == nil || new_v[l] == nil) {
				free_tmp();
				return -ENOMEM;
			}
		}
		if (e3.kv_len > 0u) {
			const int src = sync_all();
			if (src != 0) {
				free_tmp();
				return src;
			}
			size_t copy_bytes = 0u;
			if (!checked_mul_bytes(static_cast<size_t>(e3.kv_len),
			                       static_cast<size_t>(e3.kv_dim), sizeof(float),
			                       copy_bytes)) {
				free_tmp();
				return -EINVAL;
			}
			for (size_t l = 0u; l < L; l++) {
				std::memcpy([new_k[l] contents], [e3.layers[l].k_cache contents],
				            copy_bytes);
				std::memcpy([new_v[l] contents], [e3.layers[l].v_cache contents],
				            copy_bytes);
			}
		}
		for (size_t l = 0u; l < L; l++) {
			release_buf(e3.layers[l].k_cache);
			release_buf(e3.layers[l].v_cache);
			e3.layers[l].k_cache = new_k[l];
			e3.layers[l].v_cache = new_v[l];
		}
		e3.kv_cap = new_cap;
		return 0;
	}

	int ensure_e3_draft_cap(uint32_t need_steps)
	{
		if (need_steps <= e3.draft_cap)
			return 0;
		uint32_t new_cap = std::max<uint32_t>(kEagle3DefaultDraftSteps, e3.draft_cap);
		while (new_cap < need_steps) {
			if (new_cap > std::numeric_limits<uint32_t>::max() / 2u) {
				new_cap = need_steps;
				break;
			}
			new_cap *= 2u;
		}
		size_t tok_bytes = 0u;
		size_t lg_bytes = 0u;
		if (!checked_mul_bytes(static_cast<size_t>(new_cap), 1u, sizeof(int32_t),
		                       tok_bytes) ||
		    !checked_mul_bytes(static_cast<size_t>(new_cap), static_cast<size_t>(e3.DV),
		                       sizeof(float), lg_bytes)) {
			return -EINVAL;
		}
		const uint64_t max_buf = rt.max_buffer_length();
		if (max_buf > 0u && (tok_bytes > max_buf || lg_bytes > max_buf))
			return -ENOMEM;
		id<MTLBuffer> new_out_tok = alloc_shared_buf(tok_bytes);
		id<MTLBuffer> new_logits = alloc_shared_buf(lg_bytes);
		if (new_out_tok == nil || new_logits == nil) {
			release_buf(new_out_tok);
			release_buf(new_logits);
			return -ENOMEM;
		}
		(void)sync_all();
		release_buf(e3.out_tok);
		release_buf(e3.logits_steps);
		e3.out_tok = new_out_tok;
		e3.logits_steps = new_logits;
		e3.draft_cap = new_cap;
		return 0;
	}

	void e3_encode_head_norm_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                              id<MTLBuffer> norm_w, uint32_t n_rows, uint32_t n_heads,
	                              uint32_t pos0) const
	{
		Eagle3HeadNormRopeParams p{};
		p.n_heads = n_heads;
		p.head_dim = e3.head_dim;
		p.eps = e3.cfg.rms_eps;
		p.pos0 = pos0;
		p.rope_theta = e3.cfg.rope_theta;
		p.has_norm = (norm_w != nil) ? 1u : 0u;
		p.rope_neox = e3.cfg.rope_neox ? 1u : 0u;
		[enc setComputePipelineState:pso_e3_head_norm_rope];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:(norm_w != nil ? norm_w : dummy_buf) offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake(n_heads, n_rows, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	int e3_encode_forward_steps(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> emb_buf,
	                            id<MTLBuffer> hid_buf, uint32_t n_rows, uint32_t pos_base,
	                            uint32_t kv_start, id<MTLBuffer> out_buf) const
	{
		const MetalEagle3 &m = e3;
		const uint32_t H = m.H;
		const uint32_t I = m.I;
		const float eps = m.cfg.rms_eps;
		const MatmulPath mp = matmul_path();
		int rc = 0;

		if (hid_buf != m.x)
			encode_copy_f32(enc, hid_buf, m.x, n_rows * H);

		for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
			const MetalEagle3Layer &el = m.layers[l];
			id<MTLBuffer> attn_in = nil;
			if (l == 0u && el.attn_in_dim == 2u * H) {
				Eagle3ConcatNormParams cp{};
				cp.n_rows = n_rows;
				cp.H = H;
				cp.eps = eps;
				cp.has_input_ln_w = (el.input_ln_w != nil) ? 1u : 0u;
				cp.has_hidden_norm_w = (el.hidden_norm_w != nil) ? 1u : 0u;
				[enc setComputePipelineState:pso_e3_concat_norm];
				[enc setBuffer:emb_buf offset:0 atIndex:0];
				[enc setBuffer:m.x offset:0 atIndex:1];
				[enc setBuffer:(el.input_ln_w != nil ? el.input_ln_w : dummy_buf)
					 offset:0
					atIndex:2];
				[enc setBuffer:(el.hidden_norm_w != nil ? el.hidden_norm_w
				                                        : dummy_buf)
					 offset:0
					atIndex:3];
				[enc setBuffer:m.cat_in offset:0 atIndex:4];
				[enc setBytes:&cp length:sizeof(cp) atIndex:5];
				[enc dispatchThreadgroups:MTLSizeMake(n_rows, 2u, 1u)
					threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
				attn_in = m.cat_in;
			} else {
				encode_rmsnorm(enc, m.x, 0u, el.input_ln_w, m.xn, n_rows, H, eps);
				attn_in = m.xn;
			}

			rc = qreg.encode_matmul(enc, attn_in, 0u, n_rows, el.q_proj, el.q_bias,
			                        dummy_buf, m.q, mp);
			if (rc == 0) {
				rc = qreg.encode_matmul(enc, attn_in, 0u, n_rows, el.k_proj,
				                        el.k_bias, dummy_buf, m.k, mp);
			}
			if (rc == 0) {
				rc = qreg.encode_matmul(enc, attn_in, 0u, n_rows, el.v_proj,
				                        el.v_bias, dummy_buf, m.v, mp);
			}
			if (rc != 0)
				break;

			e3_encode_head_norm_rope(enc, m.q, el.q_norm_w, n_rows, m.n_head, pos_base);
			e3_encode_head_norm_rope(enc, m.k, el.k_norm_w, n_rows, m.n_kv, pos_base);

			{
				Eagle3KvAppendParams kp{};
				kp.n_rows = n_rows;
				kp.kv_dim = m.kv_dim;
				kp.kv_start = kv_start;
				[enc setComputePipelineState:pso_e3_kv_append];
				[enc setBuffer:m.k offset:0 atIndex:0];
				[enc setBuffer:m.v offset:0 atIndex:1];
				[enc setBuffer:el.k_cache offset:0 atIndex:2];
				[enc setBuffer:el.v_cache offset:0 atIndex:3];
				[enc setBytes:&kp length:sizeof(kp) atIndex:4];
				dispatch_1d(enc, pso_e3_kv_append, n_rows * m.kv_dim);
			}
			{
				Eagle3CausalGqaParams gp{};
				gp.n_rows = n_rows;
				gp.n_head = m.n_head;
				gp.n_kv = m.n_kv;
				gp.head_dim = m.head_dim;
				gp.kv_start = kv_start;
				[enc setComputePipelineState:pso_e3_causal_gqa];
				[enc setBuffer:m.q offset:0 atIndex:0];
				[enc setBuffer:el.k_cache offset:0 atIndex:1];
				[enc setBuffer:el.v_cache offset:0 atIndex:2];
				[enc setBuffer:m.attn offset:0 atIndex:3];
				[enc setBytes:&gp length:sizeof(gp) atIndex:4];
				[enc dispatchThreadgroups:MTLSizeMake(m.n_head, n_rows, 1u)
					threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
			}

			rc = qreg.encode_matmul(enc, m.attn, 0u, n_rows, el.o_proj, el.o_bias,
			                        dummy_buf, m.proj, mp);
			if (rc != 0)
				break;
			encode_add_residual(enc, m.x, m.proj, n_rows * H);
			encode_rmsnorm(enc, m.x, 0u, el.post_ln_w, m.xn, n_rows, H, eps);

			rc = qreg.encode_matmul(enc, m.xn, 0u, n_rows, el.gate_proj, nil, dummy_buf,
			                        m.gate, mp);
			if (rc == 0) {
				rc = qreg.encode_matmul(enc, m.xn, 0u, n_rows, el.up_proj, nil,
				                        dummy_buf, m.up, mp);
			}
			if (rc != 0)
				break;
			{
				ElemParams ep{n_rows * I};
				[enc setComputePipelineState:pso_swiglu];
				[enc setBuffer:m.gate offset:0 atIndex:0];
				[enc setBuffer:m.up offset:0 atIndex:1];
				[enc setBuffer:m.gate offset:0 atIndex:2];
				[enc setBytes:&ep length:sizeof(ep) atIndex:3];
				dispatch_1d(enc, pso_swiglu, n_rows * I);
			}
			rc = qreg.encode_matmul(enc, m.gate, 0u, n_rows, el.down_proj, nil,
			                        dummy_buf, m.proj, mp);
			if (rc != 0)
				break;
			encode_add_residual(enc, m.x, m.proj, n_rows * H);
		}

		if (rc == 0 && out_buf != nil && out_buf != m.x)
			encode_copy_f32(enc, m.x, out_buf, n_rows * H);
		return rc;
	}

	int e3_draft_pass(const SidecarTargetBridge &tb, int32_t anchor_token, uint32_t pos,
	                  uint32_t n_steps, bool want_logits)
	{
		if (!runtime_matches_built()) {
			invalidate_stale_runtime();
			return -ENODEV;
		}
		MetalEagle3 &m = e3;
		const MetalWeight *target_emb =
			static_cast<const MetalWeight *>(tb.embed_tokens_weight);
		const MetalWeight *target_head =
			static_cast<const MetalWeight *>(tb.lm_head_weight);
		if (!m.own_embed && !valid_borrowed_embed(target_emb, m.H, m.V))
			return -EINVAL;
		if (!m.own_head && !valid_borrowed_head(target_head, m.H, m.V))
			return -EINVAL;

		const uint32_t H = m.H;
		const uint32_t DV = m.DV;
		const float eps = m.cfg.rms_eps;
		const uint32_t saved_kv = m.kv_len;
		const MatmulPath mp = matmul_path();
		int rc = 0;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			encode_copy_f32(enc, m.seed_hidden, m.x, H);

			const MetalWeight &emb_w = m.own_embed ? m.embed : *target_emb;
			const MetalWeight &head_w = m.own_head ? m.head : *target_head;

			for (uint32_t s = 0u; rc == 0 && s < n_steps; s++) {
				if (s == 0u) {
					rc = qreg.encode_embed(enc, emb_w, &anchor_token, nil,
					                       m.ctx_emb, 1u, H);
				} else {
					rc = qreg.encode_embed(enc, emb_w, nullptr, m.cur_tok,
					                       m.ctx_emb, 1u, H);
				}
				if (rc == 0) {
					rc = e3_encode_forward_steps(enc, m.ctx_emb, m.x, 1u,
					                             (pos - 1u) + s, saved_kv + s,
					                             nil);
				}
				if (rc == 0)
					encode_rmsnorm(enc, m.x, 0u, m.norm_w, m.xn, 1u, H, eps);
				if (rc == 0) {
					rc = qreg.encode_matmul(enc, m.xn, 0u, 1u, head_w, nil,
					                        dummy_buf, m.logits_step, mp);
				}
				if (rc == 0) {
					Eagle3ArgmaxD2tParams ap{};
					ap.draft_vocab_size = DV;
					ap.vocab_size = m.V;
					ap.has_d2t = (m.d2t_dev != nil) ? 1u : 0u;
					ap.step_idx = s;
					ap.copy_logits = want_logits ? 1u : 0u;
					[enc setComputePipelineState:pso_e3_argmax_d2t];
					[enc setBuffer:m.logits_step offset:0 atIndex:0];
					[enc setBuffer:(m.d2t_dev != nil ? m.d2t_dev : dummy_buf)
						 offset:0
						atIndex:1];
					[enc setBuffer:m.out_tok offset:0 atIndex:2];
					[enc setBuffer:m.cur_tok offset:0 atIndex:3];
					[enc setBuffer:(want_logits ? m.logits_steps : dummy_buf)
						 offset:0
						atIndex:4];
					[enc setBytes:&ap length:sizeof(ap) atIndex:5];
					[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
						threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
				}
			}

			[enc endEncoding];
			if (rc != 0) {
				(void)sync_all();
				return rc;
			}
			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
		}

		m.host_out_tok.assign(n_steps, 0);
		std::memcpy(m.host_out_tok.data(), [m.out_tok contents],
		            static_cast<size_t>(n_steps) * sizeof(int32_t));
		if (want_logits) {
			m.host_logits_dv.assign(static_cast<size_t>(n_steps) * DV, 0.0f);
			std::memcpy(m.host_logits_dv.data(), [m.logits_steps contents],
			            m.host_logits_dv.size() * sizeof(float));
		}
		return 0;
	}

	int build_eagle3(const Eagle3ModelStore &store, const SidecarTargetBridge &tb,
	                 MetalEagle3 &m, std::string *err)
	{
		const Eagle3Config &c = store.config();
		const Eagle3Weights &w = store.weights();
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};

		if (!tb.target_cfg)
			return fail(-EINVAL, "EAGLE-3 target bridge is missing target_cfg");

		const uint32_t V = tb.target_cfg->vocab_size;
		const uint32_t H = c.hidden_size;
		const uint32_t DV = (c.draft_vocab_size > 0u) ? c.draft_vocab_size : V;
		const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
		if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u ||
		    c.num_attn_heads == 0u || c.num_kv_heads == 0u ||
		    (c.num_attn_heads % c.num_kv_heads) != 0u || c.head_dim == 0u ||
		    (c.head_dim & 1u) != 0u || c.head_dim > kEagle3MaxHeadDim || n_taps == 0u ||
		    c.max_position_embeddings == 0u || !std::isfinite(c.rms_eps) ||
		    c.rms_eps <= 0.0f || !std::isfinite(c.rope_theta) || c.rope_theta <= 0.0f) {
			return fail(
				-EINVAL,
				"EAGLE-3 config is invalid or outside the Metal drafter limits");
		}
		if ([pso_e3_causal_gqa maxTotalThreadsPerThreadgroup] < 256u ||
		    [pso_e3_concat_norm maxTotalThreadsPerThreadgroup] < 256u ||
		    [pso_e3_argmax_d2t maxTotalThreadsPerThreadgroup] < 256u ||
		    [pso_e3_head_norm_rope maxTotalThreadsPerThreadgroup] < 128u) {
			return fail(
				-ENOTSUP,
				"Metal GPU threadgroup capacity insufficient for EAGLE-3 kernels");
		}
		if (c.vocab_size != 0u && c.vocab_size != V) {
			return fail(-EINVAL, "EAGLE-3 vocab_size " + std::to_string(c.vocab_size) +
			                             " != target vocab_size " + std::to_string(V));
		}
		if (DV == 0u || DV > V)
			return fail(-EINVAL, "EAGLE-3 draft_vocab_size out of range");
		if (w.target_hidden_size != tb.target_cfg->d_model) {
			return fail(-EINVAL, "EAGLE-3 target_hidden_size " +
			                             std::to_string(w.target_hidden_size) +
			                             " != target d_model " +
			                             std::to_string(tb.target_cfg->d_model));
		}
		if (c.target_layer_ids.size() != w.n_taps)
			return fail(-EINVAL, "EAGLE-3 target_layer_ids count does not match "
			                     "fc.weight tap count");
		for (uint32_t id : c.target_layer_ids) {
			if (id < tb.layer_start || id >= tb.layer_end) {
				return fail(-EINVAL, "EAGLE-3 target layer " + std::to_string(id) +
				                             " is not an owned trunk layer [" +
				                             std::to_string(tb.layer_start) + ", " +
				                             std::to_string(tb.layer_end) + ")");
			}
		}
		if (bridge.validate_tap_layers) {
			std::string why;
			if (bridge.validate_tap_layers(c.target_layer_ids, &why) != 0)
				return fail(-ENOTSUP, "EAGLE-3 target_layer_ids: " + why);
		}

		const uint64_t q_dim64 = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
		const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
		const uint64_t fc_in64 = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
		const uint64_t lim = std::numeric_limits<uint32_t>::max();
		if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim ||
		    static_cast<uint64_t>(V) * H > lim * 8ull ||
		    static_cast<uint64_t>(DV) * H > lim * 8ull) {
			return fail(-EINVAL, "EAGLE-3 dimensions overflow 32-bit kernel indexing");
		}
		if (w.layers.size() != c.num_hidden_layers || w.fc_w.empty() || w.norm_w.empty())
			return fail(-EINVAL, "incomplete EAGLE-3 weights");

		if (DV < V && w.d2t_target_ids.size() != DV)
			return fail(
				-EINVAL,
				"compressed EAGLE-3 draft_vocab_size requires d2t mapping table");
		if (!w.d2t_target_ids.empty()) {
			if (w.d2t_target_ids.size() != DV)
				return fail(-EINVAL,
				            "EAGLE-3 d2t table length != draft_vocab_size");
			for (int32_t tid : w.d2t_target_ids) {
				if (tid < 0 || static_cast<uint32_t>(tid) >= V)
					return fail(
						-EINVAL,
						"EAGLE-3 d2t target token ID out of vocab bounds");
			}
		}
		if (!w.t2d_mask.empty() && w.t2d_mask.size() != V)
			return fail(-EINVAL, "EAGLE-3 t2d_mask length != vocab_size");

		const bool same_width = (H == tb.target_cfg->d_model);
		const MetalWeight *target_emb =
			static_cast<const MetalWeight *>(tb.embed_tokens_weight);
		const MetalWeight *target_head =
			static_cast<const MetalWeight *>(tb.lm_head_weight);
		const bool own_embed = !w.embed_tokens_w.empty();
		const bool own_head = !w.lm_head_w.empty();
		if (!own_embed && !(same_width && valid_borrowed_embed(target_emb, H, V)))
			return fail(-EINVAL, "EAGLE-3 checkpoint has no embed_tokens and no target "
			                     "embedding of its width/vocab");
		if (!own_head) {
			if (DV != V)
				return fail(-EINVAL, "EAGLE-3 compressed draft_vocab_size requires "
				                     "its own lm_head.weight");
			if (!(same_width && valid_borrowed_head(target_head, H, V)))
				return fail(-EINVAL, "EAGLE-3 checkpoint has no lm_head and no "
				                     "target lm_head of its width");
		}
		if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
		    (own_head && w.lm_head_w.size() != static_cast<size_t>(DV) * H)) {
			return fail(-EINVAL, "EAGLE-3 embed_tokens / lm_head size mismatch");
		}

		for (uint32_t l = 0u; l < c.num_hidden_layers; l++) {
			const Eagle3LayerWeights &lw = w.layers[l];
			const bool valid_in =
				(l == 0u) ? (lw.attn_in_dim == 2u * H || lw.attn_in_dim == H)
					  : (lw.attn_in_dim == H);
			if (!valid_in)
				return fail(-EINVAL,
				            "EAGLE-3 invalid self_attn input width on layer " +
				                    std::to_string(l));
		}

		m.cfg = c;
		m.cfg.target_hidden_size = w.target_hidden_size;
		m.cfg.vocab_size = V;
		m.cfg.draft_vocab_size = DV;
		m.H = H;
		m.I = c.intermediate_size;
		m.n_head = c.num_attn_heads;
		m.n_kv = c.num_kv_heads;
		m.head_dim = c.head_dim;
		m.q_dim = static_cast<uint32_t>(q_dim64);
		m.kv_dim = static_cast<uint32_t>(kv_dim64);
		m.V = V;
		m.DV = DV;
		m.n_taps = n_taps;
		m.kv_cap = std::min<uint32_t>(c.max_position_embeddings,
		                              std::max<uint32_t>(tb.max_seq_len, 256u));
		m.kv_len = 0u;
		m.origin = 0u;
		m.next_pos = 0u;
		m.draft_cap = kEagle3DefaultDraftSteps;
		m.has_seed_hidden = false;
		m.own_embed = own_embed;
		m.own_head = own_head;
		m.host_d2t = w.d2t_target_ids;

		int rc = upload_f16_matrix(w.fc_w, static_cast<uint32_t>(fc_in64), H, m.fc);
		if (rc == 0)
			rc = upload_f32(w.fc_b, H, m.fc_b);
		if (rc == 0)
			rc = upload_f32(w.norm_w, H, m.norm_w);
		if (rc == 0 && !w.d2t_target_ids.empty()) {
			const size_t d2t_bytes = w.d2t_target_ids.size() * sizeof(int32_t);
			const uint64_t max_buf = rt.max_buffer_length();
			if (max_buf > 0u && d2t_bytes > max_buf) {
				rc = -ENOMEM;
			} else {
				m.d2t_dev = upload_raw_buf(w.d2t_target_ids.data(), d2t_bytes);
				if (m.d2t_dev == nil)
					rc = -ENOMEM;
			}
		}
		if (rc != 0)
			return fail(rc, "EAGLE-3: uploading fc / norm / d2t weights failed");

		size_t kv_bytes = 0u;
		if (!checked_mul_bytes(static_cast<size_t>(m.kv_cap), static_cast<size_t>(m.kv_dim),
		                       sizeof(float), kv_bytes)) {
			return fail(-EINVAL, "EAGLE-3 KV cache byte size overflows");
		}
		const uint64_t max_buf = rt.max_buffer_length();
		if (max_buf > 0u && kv_bytes > max_buf)
			return fail(-ENOMEM, "EAGLE-3 KV cache exceeds max_buffer_length");

		m.layers.resize(c.num_hidden_layers);
		for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
			const Eagle3LayerWeights &lw = w.layers[l];
			MetalEagle3Layer &el = m.layers[l];
			el.attn_in_dim = lw.attn_in_dim;
			rc = upload_f32(lw.input_layernorm_w, H, el.input_ln_w);
			if (rc == 0)
				rc = upload_f32(lw.hidden_norm_w, H, el.hidden_norm_w);
			if (rc == 0)
				rc = upload_f32(lw.post_attention_layernorm_w, H, el.post_ln_w);
			if (rc == 0)
				rc = upload_f16_matrix(lw.q_proj_w, lw.attn_in_dim, m.q_dim,
				                       el.q_proj);
			if (rc == 0)
				rc = upload_f16_matrix(lw.k_proj_w, lw.attn_in_dim, m.kv_dim,
				                       el.k_proj);
			if (rc == 0)
				rc = upload_f16_matrix(lw.v_proj_w, lw.attn_in_dim, m.kv_dim,
				                       el.v_proj);
			if (rc == 0)
				rc = upload_f16_matrix(lw.o_proj_w, m.q_dim, H, el.o_proj);
			if (rc == 0)
				rc = upload_f32(lw.q_bias, m.q_dim, el.q_bias);
			if (rc == 0)
				rc = upload_f32(lw.k_bias, m.kv_dim, el.k_bias);
			if (rc == 0)
				rc = upload_f32(lw.v_bias, m.kv_dim, el.v_bias);
			if (rc == 0)
				rc = upload_f32(lw.o_bias, H, el.o_bias);
			if (rc == 0)
				rc = upload_f32(lw.q_norm_w, m.head_dim, el.q_norm_w);
			if (rc == 0)
				rc = upload_f32(lw.k_norm_w, m.head_dim, el.k_norm_w);
			if (rc == 0)
				rc = upload_f16_matrix(lw.gate_proj_w, H, m.I, el.gate_proj);
			if (rc == 0)
				rc = upload_f16_matrix(lw.up_proj_w, H, m.I, el.up_proj);
			if (rc == 0)
				rc = upload_f16_matrix(lw.down_proj_w, m.I, H, el.down_proj);
			if (rc == 0) {
				el.k_cache = alloc_shared_buf(kv_bytes);
				el.v_cache = alloc_shared_buf(kv_bytes);
				if (el.k_cache == nil || el.v_cache == nil)
					rc = -ENOMEM;
			}
		}
		if (rc != 0)
			return fail(rc, "EAGLE-3: uploading layer weights failed (device memory?)");

		if (own_embed) {
			rc = upload_f16_matrix(w.embed_tokens_w, H, V, m.embed);
			if (rc != 0)
				return fail(rc, "EAGLE-3: uploading embed_tokens failed");
		}
		if (own_head) {
			rc = upload_f16_matrix(w.lm_head_w, H, DV, m.head);
			if (rc != 0)
				return fail(rc, "EAGLE-3: uploading lm_head failed");
		}

		const size_t C = kEagle3IngestChunk;
		const size_t fsz = sizeof(float);
		struct Scratch {
			id<MTLBuffer> *slot;
			size_t bytes;
		};
		const Scratch scratch[] = {
			{&m.x, C * H * fsz},
			{&m.xn, C * H * fsz},
			{&m.cat_in, C * 2u * H * fsz},
			{&m.q, C * m.q_dim * fsz},
			{&m.k, C * m.kv_dim * fsz},
			{&m.v, C * m.kv_dim * fsz},
			{&m.attn, C * m.q_dim * fsz},
			{&m.proj, C * H * fsz},
			{&m.gate, C * m.I * fsz},
			{&m.up, C * m.I * fsz},
			{&m.ctx_fused, C * H * fsz},
			{&m.ctx_emb, C * H * fsz},
			{&m.ctx_hid, C * H * fsz},
			{&m.seed_hidden, H * fsz},
			{&m.seed_bak, H * fsz},
			{&m.cur_tok, sizeof(int32_t)},
			{&m.out_tok, static_cast<size_t>(m.draft_cap) * sizeof(int32_t)},
			{&m.logits_step, static_cast<size_t>(DV) * fsz},
			{&m.logits_steps, static_cast<size_t>(m.draft_cap) * DV * fsz},
		};
		for (const Scratch &s : scratch) {
			if (max_buf > 0u && s.bytes > max_buf)
				return fail(-ENOMEM, "EAGLE-3 scratch exceeds max_buffer_length");
			*s.slot = alloc_shared_buf(s.bytes);
			if (*s.slot == nil)
				return fail(-ENOMEM,
				            "EAGLE-3: out of device memory for drafter scratch");
		}
		m.loaded = true;
		return 0;
	}

	int load_eagle3_drafter(const std::string &dir, std::string *err)
	{
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};
		int rc = ensure_pipelines(err);
		if (rc != 0)
			return rc;
		if (d2.loaded)
			return fail(-EBUSY,
			            "cannot load EAGLE-3 while a DFlash2 drafter is loaded");

		const SidecarTargetBridge tb =
			bridge.target_view ? bridge.target_view() : SidecarTargetBridge{};
		if (!tb.has_trunk_layers || !tb.target_cfg)
			return fail(-EINVAL,
			            "EAGLE-3 needs a backend that owns the target trunk layers");

		Eagle3ModelStore store;
		std::string sub_err;
		rc = store.open(dir, tb.target_cfg->n_layers, &sub_err);
		if (rc != 0)
			return fail(rc, "EAGLE-3 checkpoint '" + dir + "': " + sub_err);

		MetalEagle3 fresh;
		rc = build_eagle3(store, tb, fresh, &sub_err);
		if (rc != 0) {
			release_eagle3(fresh);
			return fail(rc, sub_err);
		}
		release_eagle3(e3);
		e3 = std::move(fresh);
		fresh = MetalEagle3{};
		if (bridge.on_drafter_loaded)
			bridge.on_drafter_loaded(e3.cfg.target_layer_ids);
		else
			invalidate_tap_stage();
		rt.flush_residency();
		return 0;
	}

	int commit_eagle3_taps(const SidecarTargetBridge &tb, const int32_t *accepted_tokens,
	                       uint32_t n_accepted_tokens)
	{
		if (!runtime_matches_built()) {
			invalidate_stale_runtime();
			return -ENODEV;
		}
		if (n_accepted_tokens > tb.tap_stage_rows)
			return -EINVAL;
		if (n_accepted_tokens == 0u) {
			invalidate_tap_stage();
			return 0;
		}
		if (!e3.loaded)
			return -ENOTSUP;
		if (!accepted_tokens)
			return -EINVAL;

		id<MTLBuffer> tap_stage_buf = nil;
		size_t row_floats = 0u;
		int rc = validate_tap_stage(tb, e3.n_taps, e3.cfg.target_hidden_size, 0u,
		                            n_accepted_tokens, tap_stage_buf, row_floats);
		if (rc != 0)
			return rc;

		const MetalWeight *target_emb =
			static_cast<const MetalWeight *>(tb.embed_tokens_weight);
		if (!e3.own_embed && !valid_borrowed_embed(target_emb, e3.H, e3.V))
			return -EINVAL;

		for (uint32_t i = 0u; i < n_accepted_tokens; i++) {
			if (accepted_tokens[i] < 0 ||
			    static_cast<uint32_t>(accepted_tokens[i]) >= e3.V)
				return -EINVAL;
		}

		const uint32_t pos_base = tb.tap_stage_pos;
		if (static_cast<uint64_t>(pos_base) + n_accepted_tokens >
		    std::numeric_limits<uint32_t>::max())
			return -EINVAL;

		const bool restart = (static_cast<uint64_t>(pos_base) != e3.next_pos);
		const uint32_t base_kv = restart ? 0u : e3.kv_len;
		const bool had_seed = restart ? false : e3.has_seed_hidden;
		const uint64_t next_origin = restart ? static_cast<uint64_t>(pos_base) : e3.origin;
		const bool use_prev = had_seed && pos_base > 0u;
		const uint32_t n_adv = (use_prev ? 1u : 0u) + (n_accepted_tokens - 1u);
		if (static_cast<uint64_t>(base_kv) + n_adv > e3.cfg.max_position_embeddings)
			return -ERANGE;

		if (n_adv > 0u) {
			const int cap_rc = ensure_e3_kv_cap(base_kv + n_adv);
			if (cap_rc != 0)
				return cap_rc;
		}

		MetalEagle3 &m = e3;
		const uint32_t H = m.H;
		const bool bak_seed = m.has_seed_hidden;
		uint32_t cur_kv = base_kv;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (bak_seed)
				encode_copy_f32(enc, m.seed_hidden, m.seed_bak, H);

			for (uint32_t off = 0u; rc == 0 && off < n_accepted_tokens;
			     off += kEagle3IngestChunk) {
				const uint32_t cnt =
					std::min(kEagle3IngestChunk, n_accepted_tokens - off);
				const uint32_t chunk_pos = pos_base + off;
				const bool chunk_use_prev = (off == 0u) ? use_prev : true;
				const uint32_t chunk_adv = (chunk_use_prev ? 1u : 0u) + (cnt - 1u);
				const size_t taps_bytes =
					static_cast<size_t>(off) * row_floats * sizeof(float);

				/* Raw target residuals can exceed FP16 range: fc stays on the FP32 scalar kernel. */
				rc = qreg.encode_matmul(enc, tap_stage_buf, taps_bytes, cnt, m.fc,
				                        m.fc_b, dummy_buf, m.ctx_fused,
				                        MatmulPath::Scalar);

				if (rc == 0 && chunk_adv > 0u) {
					m.host_tok_ids.clear();
					m.host_tok_ids.reserve(chunk_adv);
					if (chunk_use_prev)
						m.host_tok_ids.push_back(accepted_tokens[off]);
					for (uint32_t i = 0u; i + 1u < cnt; i++)
						m.host_tok_ids.push_back(
							accepted_tokens[off + i + 1u]);

					rc = qreg.encode_embed(enc,
					                       m.own_embed ? m.embed : *target_emb,
					                       m.host_tok_ids.data(), nil,
					                       m.ctx_emb, chunk_adv, H);
					if (rc == 0 && chunk_use_prev) {
						encode_copy_f32(enc, m.seed_hidden, m.ctx_hid, H);
						if (cnt > 1u) {
							encode_copy_f32(enc, m.ctx_fused, m.ctx_hid,
							                (cnt - 1u) * H, 0u,
							                static_cast<NSUInteger>(H) *
							                        sizeof(float));
						}
					}
					if (rc == 0) {
						id<MTLBuffer> hid_src =
							chunk_use_prev ? m.ctx_hid : m.ctx_fused;
						const uint32_t adv_pos = chunk_use_prev
						                                 ? (chunk_pos - 1u)
						                                 : chunk_pos;
						rc = e3_encode_forward_steps(enc, m.ctx_emb,
						                             hid_src, chunk_adv,
						                             adv_pos, cur_kv, nil);
					}
					if (rc == 0)
						cur_kv += chunk_adv;
				}
				if (rc == 0) {
					encode_copy_f32(enc, m.ctx_fused, m.seed_hidden, H,
					                static_cast<NSUInteger>(cnt - 1u) * H *
					                        sizeof(float),
					                0u);
				}
			}

			[enc endEncoding];
			if (rc != 0) {
				(void)sync_all();
				return rc;
			}
			const int src = commit_and_wait(cb);
			if (src != 0) {
				if (bak_seed) {
					std::memcpy([m.seed_hidden contents], [m.seed_bak contents],
					            static_cast<size_t>(H) * sizeof(float));
				}
				return src;
			}
		}

		m.kv_len = cur_kv;
		m.has_seed_hidden = true;
		m.origin = next_origin;
		m.next_pos = static_cast<uint64_t>(pos_base) + n_accepted_tokens;
		invalidate_tap_stage();
		return 0;
	}

	int run_eagle3_draft_chain(const SidecarTargetBridge &tb, int32_t anchor_token,
	                           uint32_t pos, uint32_t n_steps, std::vector<int32_t> &out_tokens,
	                           std::vector<float> *out_logits, std::string *err)
	{
		out_tokens.clear();
		if (out_logits)
			out_logits->clear();
		auto fail = [&](int rc, const char *msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (!e3.loaded)
			return fail(-ENOTSUP, "no EAGLE-3 drafter is loaded");
		if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= e3.V)
			return fail(-EINVAL, "anchor_token out of range for EAGLE-3 vocab_size");
		if (n_steps == 0u)
			return 0;
		if (pos == 0u)
			return fail(-EINVAL, "EAGLE-3 draft_chain requires pos >= 1");
		if (!e3.has_seed_hidden)
			return fail(
				-EINVAL,
				"EAGLE-3 has no committed target hidden state to seed draft_chain");
		if (static_cast<uint64_t>(pos) != e3.next_pos) {
			e3.kv_len = 0u;
			e3.has_seed_hidden = false;
			e3.origin = pos;
			e3.next_pos = pos;
			return fail(-EINVAL,
			            "EAGLE-3 draft position does not match committed tap context");
		}
		if (static_cast<uint64_t>(pos) + n_steps > std::numeric_limits<uint32_t>::max())
			return fail(-EINVAL, "EAGLE-3 draft position exceeds 32-bit range");
		if (static_cast<uint64_t>(e3.kv_len) + n_steps > e3.cfg.max_position_embeddings)
			return fail(-ERANGE, "EAGLE-3 draft chain exceeds max_position_embeddings");
		if (!runtime_matches_built()) {
			invalidate_stale_runtime();
			return fail(-ENODEV, "Metal backend is not initialized");
		}

		int rc = ensure_e3_kv_cap(e3.kv_len + n_steps);
		if (rc != 0)
			return fail(rc, "EAGLE-3: failed to grow KV cache for draft chain");
		rc = ensure_e3_draft_cap(n_steps);
		if (rc != 0)
			return fail(rc, "EAGLE-3: failed to grow draft step scratch");

		rc = e3_draft_pass(tb, anchor_token, pos, n_steps, out_logits != nullptr);
		if (rc != 0)
			return fail(rc, "EAGLE-3 draft chain failed on the device");

		for (uint32_t i = 0u; i < n_steps; i++) {
			if (e3.host_out_tok[i] < 0 ||
			    static_cast<uint32_t>(e3.host_out_tok[i]) >= e3.V) {
				if (out_logits)
					out_logits->clear();
				return fail(-ERANGE, "EAGLE-3 drafter produced non-finite or "
				                     "out-of-range logits");
			}
		}

		out_tokens = e3.host_out_tok;
		if (out_logits) {
			if (e3.host_d2t.empty()) {
				*out_logits = e3.host_logits_dv;
			} else {
				const uint32_t DV = e3.DV;
				const uint32_t V = e3.V;
				out_logits->assign(static_cast<size_t>(n_steps) * V,
				                   -std::numeric_limits<float>::infinity());
				for (uint32_t s = 0u; s < n_steps; s++) {
					const float *src_row = e3.host_logits_dv.data() +
					                       static_cast<size_t>(s) * DV;
					float *dst_row =
						out_logits->data() + static_cast<size_t>(s) * V;
					for (uint32_t i = 0u; i < DV; i++)
						dst_row[e3.host_d2t[i]] = src_row[i];
				}
			}
		}
		return 0;
	}

	int rollback_eagle3_kv(size_t new_kv_len, std::string *err)
	{
		invalidate_tap_stage();
		if (!e3.loaded)
			return 0;
		if (new_kv_len > e3.kv_len) {
			if (err)
				*err = "cannot roll EAGLE-3 KV cache forward past kv_len";
			return -ERANGE;
		}
		const uint32_t old_kv_len = e3.kv_len;
		if (new_kv_len < old_kv_len)
			e3.has_seed_hidden = false;
		e3.kv_len = static_cast<uint32_t>(new_kv_len);
		if (new_kv_len == 0u) {
			e3.has_seed_hidden = false;
			e3.origin = 0u;
			e3.next_pos = 0u;
		} else if (new_kv_len < old_kv_len) {
			e3.next_pos = e3.origin + new_kv_len;
		}
		return 0;
	}

	int reset_eagle3_state()
	{
		invalidate_tap_stage();
		if (e3.loaded) {
			e3.kv_len = 0u;
			e3.has_seed_hidden = false;
			e3.origin = 0u;
			e3.next_pos = 0u;
		}
		return 0;
	}

	void clear_with_target_sync()
	{
		release_dflash2(d2, /*sync_target_queue=*/true);
		release_eagle3(e3, /*sync_target_queue=*/true);
		d2_restart(0u);
		invalidate_tap_stage();
	}

	void clear_without_target_sync()
	{
		release_dflash2(d2, /*sync_target_queue=*/false);
		release_eagle3(e3, /*sync_target_queue=*/false);
		d2_restart(0u);
	}
};

SidecarMetalHost::SidecarMetalHost(MetalRuntime &rt, MetalQuantRegistry &qreg,
                                   MetalSidecarTargetBridge bridge)
    : impl_(std::make_unique<Impl>(rt, qreg, std::move(bridge)))
{
}

SidecarMetalHost::~SidecarMetalHost() = default;

int SidecarMetalHost::load(SidecarDrafterKind kind, const std::string &dir, std::string *err)
{
	return (kind == SidecarDrafterKind::DFlash2) ? impl_->load_dflash2_drafter(dir, err)
	                                             : impl_->load_eagle3_drafter(dir, err);
}

bool SidecarMetalHost::has_loaded(SidecarDrafterKind kind) const
{
	return (kind == SidecarDrafterKind::DFlash2) ? impl_->d2.loaded : impl_->e3.loaded;
}

uint32_t SidecarMetalHost::max_draft_tokens() const
{
	return (impl_->d2.loaded && impl_->d2.B > 1u) ? (impl_->d2.B - 1u) : 0u;
}

uint32_t SidecarMetalHost::block_size() const
{
	return impl_->d2.loaded ? impl_->d2.B : 0u;
}

int SidecarMetalHost::propose(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
                              SidecarDraftResult &out, bool want_logits, std::string *err)
{
	out.tokens.clear();
	out.logits.clear();
	if ((impl_->d2.loaded || impl_->e3.loaded) && !impl_->runtime_matches_built()) {
		impl_->invalidate_stale_runtime();
		if (err)
			*err = "Metal runtime changed or shut down since sidecar drafter was "
			       "loaded";
		return -ENODEV;
	}
	const SidecarTargetBridge tb =
		impl_->bridge.target_view ? impl_->bridge.target_view() : SidecarTargetBridge{};
	if (impl_->d2.loaded) {
		return impl_->run_dflash2_draft_block(tb, anchor_token, pos, max_drafts, out.tokens,
		                                      want_logits ? &out.logits : nullptr, err);
	}
	if (impl_->e3.loaded) {
		return impl_->run_eagle3_draft_chain(tb, anchor_token, pos, max_drafts, out.tokens,
		                                     want_logits ? &out.logits : nullptr, err);
	}
	if (err)
		*err = "no sidecar drafter is loaded";
	return -ENOTSUP;
}

int SidecarMetalHost::commit_taps(const int32_t *accepted_tokens, uint32_t n_accepted)
{
	if ((impl_->d2.loaded || impl_->e3.loaded) && !impl_->runtime_matches_built()) {
		impl_->invalidate_stale_runtime();
		impl_->invalidate_tap_stage();
		return -ENODEV;
	}
	const SidecarTargetBridge tb =
		impl_->bridge.target_view ? impl_->bridge.target_view() : SidecarTargetBridge{};
	if (n_accepted > tb.tap_stage_rows)
		return -EINVAL;
	if (n_accepted == 0u) {
		impl_->invalidate_tap_stage();
		return 0;
	}
	if (impl_->d2.loaded)
		return impl_->commit_dflash2_taps(tb, n_accepted);
	if (impl_->e3.loaded)
		return impl_->commit_eagle3_taps(tb, accepted_tokens, n_accepted);
	return -ENOTSUP;
}

int SidecarMetalHost::rollback_kv(size_t new_kv_len, std::string *err)
{
	if (impl_->d2.loaded)
		return impl_->rollback_dflash2_kv(new_kv_len, err);
	if (impl_->e3.loaded)
		return impl_->rollback_eagle3_kv(new_kv_len, err);
	impl_->invalidate_tap_stage();
	return 0;
}

int SidecarMetalHost::reset_state()
{
	if (impl_->d2.loaded)
		return impl_->reset_dflash2_state();
	if (impl_->e3.loaded)
		return impl_->reset_eagle3_state();
	impl_->invalidate_tap_stage();
	return 0;
}

const std::vector<uint32_t> &SidecarMetalHost::loaded_tap_layers() const
{
	static const std::vector<uint32_t> kEmpty;
	if (impl_->d2.loaded)
		return impl_->d2.cfg.target_layer_ids;
	if (impl_->e3.loaded)
		return impl_->e3.cfg.target_layer_ids;
	return kEmpty;
}

int SidecarMetalHost::sync()
{
	return impl_->sync_own();
}

void SidecarMetalHost::clear()
{
	impl_->clear_with_target_sync();
}

std::unique_ptr<SidecarDrafterHost>
make_metal_sidecar_drafter_host(MetalRuntime &rt, MetalQuantRegistry &qreg,
                                const MetalSidecarTargetBridge &bridge)
{
	return std::make_unique<SidecarMetalHost>(rt, qreg, bridge);
}

} /* namespace cinder */
