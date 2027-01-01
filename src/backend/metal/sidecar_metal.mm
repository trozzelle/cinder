/*
 * Cinder: backend/metal/sidecar_metal.mm
 *
 * Standalone Apple Silicon Metal 3.1 / Metal 4 SidecarDrafterHost adapter for
 * DFlash2 and EAGLE-3 speculative drafters (-fno-objc-arc, explicit
 * @autoreleasepool, manual retain/release): pipeline lifecycle, command-buffer
 * sync, shared kernel dispatch/upload helpers, and public SidecarMetalHost
 * entry points.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include "backend/common/sidecar_host.h"
#include "backend/metal/internal/sidecar_metal_internal.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/sidecar_metal.h"
#include "base/log.h"
#include "quant/ggml_dequant.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
namespace sidecar_metal_internal
{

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

} /* namespace sidecar_metal_internal */

SidecarMetalHost::Impl::Impl(MetalRuntime &rt_in, MetalQuantRegistry &qreg_in,
                             MetalSidecarTargetBridge bridge_in)
    : rt(rt_in), qreg(qreg_in), bridge(std::move(bridge_in))
{
}

SidecarMetalHost::Impl::~Impl()
{
	@autoreleasepool {
		clear_without_target_sync();
		release_buf(dummy_buf);
		release_pipelines();
	}
}

void SidecarMetalHost::Impl::invalidate_stale_runtime()
{
	clear_without_target_sync();
	release_buf(dummy_buf);
	release_pipelines();
}

int SidecarMetalHost::Impl::ensure_pipelines(std::string *err)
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
				*err = sub_err.empty() ? (std::string("missing Metal sidecar "
				                                      "kernel ") +
				                          e.name)
				                       : sub_err;
			return -ENOTSUP;
		}
		this->*(e.slot) = pso;
	}
	built_device = rt.device();
	built_library = rt.library();
	built_queue_epoch = sidecar_metal_internal::metal_queue_epoch(rt.queue());
	pipelines_ready = true;
	return 0;
}

void SidecarMetalHost::Impl::release_pipelines()
{
	sidecar_metal_internal::release_pso(pso_rmsnorm);
	sidecar_metal_internal::release_pso(pso_swiglu);
	sidecar_metal_internal::release_pso(pso_add_res);
	sidecar_metal_internal::release_pso(pso_copy_f32);
	sidecar_metal_internal::release_pso(pso_head_screen_draft_2b);
	sidecar_metal_internal::release_pso(pso_d2_head_norm_rope);
	sidecar_metal_internal::release_pso(pso_d2_ring_store);
	sidecar_metal_internal::release_pso(pso_d2_causal_conv);
	sidecar_metal_internal::release_pso(pso_d2_attn);
	sidecar_metal_internal::release_pso(pso_d2_topk);
	sidecar_metal_internal::release_pso(pso_d2_greedy);
	sidecar_metal_internal::release_pso(pso_e3_head_norm_rope);
	sidecar_metal_internal::release_pso(pso_e3_concat_norm);
	sidecar_metal_internal::release_pso(pso_e3_kv_append);
	sidecar_metal_internal::release_pso(pso_e3_causal_gqa);
	sidecar_metal_internal::release_pso(pso_e3_argmax_d2t);
	built_device = nil;
	built_library = nil;
	built_queue_epoch = 0u;
	pipelines_ready = false;
}

void SidecarMetalHost::Impl::prune_completed_cbs()
{
	size_t write_idx = 0u;
	for (size_t i = 0u; i < pending_cbs.size(); i++) {
		id<MTLCommandBuffer> cb = pending_cbs[i];
		if (cb == nil)
			continue;
		const MTLCommandBufferStatus st = [cb status];
		if (st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError) {
			if (st == MTLCommandBufferStatusError) {
				@autoreleasepool {
					NSError *cb_err = [cb error];
					const char *desc =
						cb_err != nil
							? [[cb_err localizedDescription] UTF8String]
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

void SidecarMetalHost::Impl::track_cb(id<MTLCommandBuffer> cb)
{
	prune_completed_cbs();
	if (cb != nil)
		pending_cbs.push_back([cb retain]);
}

void SidecarMetalHost::Impl::commit_cb(id<MTLCommandBuffer> cb)
{
	rt.flush_residency();
	[cb commit];
	track_cb(cb);
}

int SidecarMetalHost::Impl::sync_own()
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
					cb_err != nil ? [[cb_err localizedDescription] UTF8String]
						      : "unknown Metal command buffer error";
				CINDER_LOG_ERROR("metal",
				                 "sidecar command buffer failed "
				                 "(status=%lu): %s",
				                 static_cast<unsigned long>([cb status]), desc);
				rc = -EIO;
			}
			[cb release];
		}
		pending_cbs.clear();
	}
	return rc;
}

int SidecarMetalHost::Impl::sync_all()
{
	const int own_rc = sync_own();
	const int tgt_rc = bridge.sync_target ? bridge.sync_target() : 0;
	return (own_rc != 0) ? own_rc : tgt_rc;
}

int SidecarMetalHost::Impl::commit_and_wait(id<MTLCommandBuffer> cb)
{
	commit_cb(cb);
	return sync_all();
}

void SidecarMetalHost::Impl::dispatch_1d(id<MTLComputeCommandEncoder> enc,
                                         id<MTLComputePipelineState> pso, uint32_t count)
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
	[enc dispatchThreads:MTLSizeMake(tc, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

void SidecarMetalHost::Impl::encode_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                            uint32_t x_elem_offset, id<MTLBuffer> w,
                                            id<MTLBuffer> out, uint32_t n_rows, uint32_t dim,
                                            float eps) const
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

void SidecarMetalHost::Impl::encode_add_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h,
                                                 id<MTLBuffer> delta, uint32_t count,
                                                 NSUInteger h_byte_offset) const
{
	ElemParams p{count};
	[enc setComputePipelineState:pso_add_res];
	[enc setBuffer:h offset:h_byte_offset atIndex:0];
	[enc setBuffer:delta offset:0 atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	dispatch_1d(enc, pso_add_res, count);
}

void SidecarMetalHost::Impl::encode_copy_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
                                             id<MTLBuffer> dst, uint32_t count,
                                             NSUInteger src_byte_offset,
                                             NSUInteger dst_byte_offset) const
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

int SidecarMetalHost::Impl::upload_f32(const std::vector<float> &v, size_t expected_elems,
                                       id<MTLBuffer> &out_buf)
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

int SidecarMetalHost::Impl::upload_f16_buf(const float *src, size_t rows, size_t cols,
                                           id<MTLBuffer> &out_buf)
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

int SidecarMetalHost::Impl::upload_f16_matrix(const std::vector<float> &w, uint32_t K, uint32_t R,
                                              MetalWeight &out)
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

void SidecarMetalHost::Impl::clear_with_target_sync()
{
	release_dflash2(d2, /*sync_target_queue=*/true);
	release_eagle3(e3, /*sync_target_queue=*/true);
	d2_restart(0u);
	invalidate_tap_stage();
}

void SidecarMetalHost::Impl::clear_without_target_sync()
{
	release_dflash2(d2, /*sync_target_queue=*/false);
	release_eagle3(e3, /*sync_target_queue=*/false);
	d2_restart(0u);
}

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
