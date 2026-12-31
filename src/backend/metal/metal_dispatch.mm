/*
 * Cinder: backend/metal/metal_dispatch.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/metal_residency.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "base/log.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include "backend/metal/sidecar_metal.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

int MetalBackend::sync_own_cbs()
{
	int rc = pending_error_ ? -EIO : 0;
	pending_error_ = false;
	@autoreleasepool {
		for (id<MTLCommandBuffer> cb : pending_cbs_) {
			if (cb == nil)
				continue;
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted) {
				NSError *cb_err = [cb error];
				const char *desc =
					cb_err != nil ? [[cb_err localizedDescription] UTF8String]
						      : "unknown Metal command buffer error";
				CINDER_LOG_ERROR("metal", "command buffer failed (status=%lu): %s",
				                 static_cast<unsigned long>([cb status]), desc);
				rc = -EIO;
			}
			[cb release];
		}
		pending_cbs_.clear();
	}
	return rc;
}

int MetalBackend::sync()
{
	const int own_rc = sync_own_cbs();
	const int sc_rc = sidecar_host_ ? sidecar_host_->sync() : 0;
	return (own_rc != 0) ? own_rc : sc_rc;
}

void MetalBackend::prune_completed_cbs()
{
	size_t write_idx = 0u;
	for (size_t i = 0; i < pending_cbs_.size(); i++) {
		id<MTLCommandBuffer> cb = pending_cbs_[i];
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
							: "unknown Metal command buffer error";
					CINDER_LOG_ERROR("metal", "async command buffer error: %s",
					                 desc);
				}
				pending_error_ = true;
			}
			[cb release];
		} else {
			pending_cbs_[write_idx++] = cb;
		}
	}
	pending_cbs_.resize(write_idx);
}

void MetalBackend::track_cb(id<MTLCommandBuffer> cb)
{
	prune_completed_cbs();
	if (cb != nil)
		pending_cbs_.push_back([cb retain]);
}

void MetalBackend::commit_cb(id<MTLCommandBuffer> cb)
{
	rt_.residency().commit_if_dirty();
	[cb commit];
	track_cb(cb);
}

int MetalBackend::commit_and_wait(id<MTLCommandBuffer> cb)
{
	commit_cb(cb);
	return sync();
}

void MetalBackend::dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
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
	[enc dispatchThreads:MTLSizeMake(tc, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

void MetalBackend::encode_vec_scale(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                    uint32_t count, float scale, NSUInteger byte_offset) const
{
	ScaleParams sp{count, scale};
	[enc setComputePipelineState:pso_vec_scale_];
	[enc setBuffer:x offset:byte_offset atIndex:0];
	[enc setBytes:&sp length:sizeof(sp) atIndex:1];
	dispatch_1d(enc, pso_vec_scale_, count);
}

void MetalBackend::encode_logit_softcap(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                        uint32_t count, float cap) const
{
	ScaleParams sp{count, cap};
	[enc setComputePipelineState:pso_logit_softcap_];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBytes:&sp length:sizeof(sp) atIndex:1];
	dispatch_1d(enc, pso_logit_softcap_, count);
}

void MetalBackend::encode_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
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

	[enc setComputePipelineState:pso_rmsnorm_];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:w offset:0 atIndex:1];
	[enc setBuffer:out offset:0 atIndex:2];
	[enc setBytes:&p length:sizeof(p) atIndex:3];

	const NSUInteger tg = (dim <= 128u) ? 128u : 256u;
	[enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

void MetalBackend::encode_rmsnorm_unit(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> buf,
                                       uint32_t n_rows, uint32_t dim, float eps) const
{
	if (n_rows == 0u || dim == 0u)
		return;
	RmsNormParams p{};
	p.n_rows = n_rows;
	p.dim = dim;
	p.eps = eps;
	p.x_elem_offset = 0u;

	[enc setComputePipelineState:pso_rmsnorm_unit_];
	[enc setBuffer:buf offset:0 atIndex:0];
	[enc setBuffer:buf offset:0 atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];

	const NSUInteger tg = (dim <= 128u) ? 128u : 256u;
	[enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

void MetalBackend::encode_q_attn_temp_scale(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q_buf,
                                            uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim,
                                            uint32_t pos_base,
                                            const uint32_t *batch_positions) const
{
	const uint32_t total = n_tokens * n_heads * head_dim;
	if (total == 0u || cfg_.attn_temp_scale <= 0.0f || cfg_.attn_temp_floor_scale <= 0.0f)
		return;
	QAttnTempParams qp{};
	qp.n_tokens = n_tokens;
	qp.n_heads = n_heads;
	qp.head_dim = head_dim;
	qp.pos_base = batch_positions ? 0u : pos_base;
	qp.attn_temp_scale = cfg_.attn_temp_scale;
	qp.attn_temp_floor_scale = cfg_.attn_temp_floor_scale;
	qp.is_batched = batch_positions ? 1u : 0u;
	qp.attn_temp_pos_offset = cfg_.attn_temp_pos_offset;

	[enc setComputePipelineState:pso_q_attn_temp_];
	[enc setBuffer:q_buf offset:0 atIndex:0];
	if (batch_positions) {
		[enc setBytes:batch_positions
			 length:static_cast<NSUInteger>(n_tokens) * sizeof(uint32_t)
			atIndex:1];
	} else {
		[enc setBuffer:dummy_buf_ offset:0 atIndex:1];
	}
	[enc setBytes:&qp length:sizeof(qp) atIndex:2];
	dispatch_1d(enc, pso_q_attn_temp_, total);
}

void MetalBackend::encode_lora_for_weight(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                          size_t x_byte_offset, uint32_t n_tokens,
                                          const MetalWeight &w, id<MTLBuffer> y,
                                          size_t y_byte_offset) const
{
	const auto sit = weight_slot_keys_.find(&w);
	if (sit == weight_slot_keys_.end())
		return;
	const auto lit = active_lora_by_key_.find(sit->second);
	if (lit == active_lora_by_key_.end() || lit->second.empty())
		return;

	if (pso_lora_proj_a_ == nil || pso_lora_proj_b_ == nil) {
		pending_error_ = true;
		return;
	}

	const uint32_t tok_tgs = (n_tokens + 3u) / 4u;
	for (const ActiveMetalLoraEntry &e : lit->second) {
		const MetalLoraTarget *t = e.target;
		if (!t || t->rank == 0u || t->in_dim == 0u || t->out_dim == 0u ||
		    e.eff_scale == 0.0f) {
			continue;
		}
		const size_t need_tmp = static_cast<size_t>(n_tokens) * t->rank * sizeof(float);
		if (lora_tmp_buf_ == nil || lora_tmp_cap_bytes_ < need_tmp) {
			std::fprintf(stderr,
			             "MetalBackend: lora_tmp_buf_ under-allocated (%zu < %zu)\n",
			             lora_tmp_cap_bytes_, need_tmp);
			pending_error_ = true;
			return;
		}

		LoraProjectAParams pa{};
		pa.x_byte_offset = static_cast<uint64_t>(x_byte_offset);
		pa.in_dim = t->in_dim;
		pa.rank = t->rank;
		pa.n_tokens = n_tokens;

		[enc setComputePipelineState:pso_lora_proj_a_];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:t->a_buf offset:0 atIndex:1];
		[enc setBuffer:lora_tmp_buf_ offset:0 atIndex:2];
		[enc setBytes:&pa length:sizeof(pa) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((t->rank + 3u) / 4u, tok_tgs, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		LoraProjectBParams pb{};
		pb.y_byte_offset = static_cast<uint64_t>(y_byte_offset);
		pb.out_stride = w.R;
		pb.out_offset = t->out_offset;
		pb.out_dim = t->out_dim;
		pb.rank = t->rank;
		pb.n_tokens = n_tokens;
		pb.eff_scale = e.eff_scale;

		[enc setComputePipelineState:pso_lora_proj_b_];
		[enc setBuffer:lora_tmp_buf_ offset:0 atIndex:0];
		[enc setBuffer:t->b_buf offset:0 atIndex:1];
		[enc setBuffer:y offset:0 atIndex:2];
		[enc setBytes:&pb length:sizeof(pb) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((t->out_dim + 3u) / 4u, tok_tgs, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}
}

void MetalBackend::encode_matmul(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                 uint32_t n_tokens, const MetalWeight &w, id<MTLBuffer> bias,
                                 id<MTLBuffer> y, size_t x_byte_offset) const
{
	int rc = quant_reg_.encode_matmul(enc, x, x_byte_offset, n_tokens, w, bias, dummy_buf_, y,
	                                  matmul_path_);
	if (rc != 0) {
		CINDER_LOG_ERROR("metal", "encode_matmul failed (rc=%d, fmt=%u, type=%u)", rc,
		                 static_cast<unsigned>(w.format), static_cast<unsigned>(w.type));
		pending_error_ = true;
		return;
	}
	if (!active_lora_by_key_.empty() && n_tokens > 0u)
		encode_lora_for_weight(enc, x, x_byte_offset, n_tokens, w, y);
}

void MetalBackend::encode_add_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h,
                                       id<MTLBuffer> delta, uint32_t count,
                                       NSUInteger h_byte_offset) const
{
	ElemParams p{count};
	[enc setComputePipelineState:pso_add_res_];
	[enc setBuffer:h offset:h_byte_offset atIndex:0];
	[enc setBuffer:delta offset:0 atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	dispatch_1d(enc, pso_add_res_, count);
}

void MetalBackend::encode_copy_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
                                   id<MTLBuffer> dst, uint32_t count, NSUInteger src_byte_offset,
                                   NSUInteger dst_byte_offset) const
{
	if (count == 0u)
		return;
	ElemParams p{count};
	[enc setComputePipelineState:pso_copy_f32_];
	[enc setBuffer:src offset:src_byte_offset atIndex:0];
	[enc setBuffer:dst offset:dst_byte_offset atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	dispatch_1d(enc, pso_copy_f32_, count);
}

void MetalBackend::encode_zero_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> dst,
                                   uint32_t count) const
{
	ElemParams p{count};
	[enc setComputePipelineState:pso_zero_f32_];
	[enc setBuffer:dst offset:0 atIndex:0];
	[enc setBytes:&p length:sizeof(p) atIndex:1];
	dispatch_1d(enc, pso_zero_f32_, count);
}

} /* namespace cinder::metal_internal */
