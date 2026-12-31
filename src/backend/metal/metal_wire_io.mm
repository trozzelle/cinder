/*
 * Cinder: backend/metal/metal_wire_io.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "shared/metal_params.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

int MetalBackend::collapse_hc_hidden(const float *res_rows, uint32_t n_rows, float *d_model_out)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!res_rows || !d_model_out || n_rows == 0u)
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	if (cfg_.is_glm5()) {
		const uint32_t hc = cfg_.hc_mult;
		for (uint32_t t = 0u; t < n_rows; t++) {
			const float *src = res_rows + static_cast<size_t>(t) * hc * d;
			float *dst = d_model_out + static_cast<size_t>(t) * d;
			for (uint32_t i = 0u; i < d; i++) {
				float s = 0.0f;
				for (uint32_t c = 0u; c < hc; c++)
					s += src[static_cast<size_t>(c) * d + i];
				dst[i] = s / static_cast<float>(hc);
			}
		}
		return 0;
	}
	if (cfg_.has_altup()) {
		if (altup_unembd_proj_.size() != cfg_.altup_num_inputs - 1u)
			return -EINVAL;
		if (scratch_tokens_ == 0u || altup_active_buf_ == nil) {
			int rc = ensure_scratch(std::min<uint32_t>(n_rows, 128u));
			if (rc != 0)
				return rc;
		}
		int rc = sync();
		if (rc != 0)
			return rc;
		const uint32_t chunk_cap = std::max<uint32_t>(1u, scratch_tokens_);
		const uint32_t res_dim = cfg_.residual_dim();
		const uint32_t first_m = std::min(n_rows, chunk_cap);
		@autoreleasepool {
			id<MTLBuffer> in_buf = alloc_shared_buf(static_cast<size_t>(first_m) *
			                                        res_dim * sizeof(float));
			id<MTLBuffer> out_buf =
				alloc_shared_buf(static_cast<size_t>(first_m) * d * sizeof(float));
			if (in_buf == nil || out_buf == nil) {
				release_buf(in_buf);
				release_buf(out_buf);
				return -ENOMEM;
			}
			for (uint32_t row0 = 0u; row0 < n_rows && rc == 0; row0 += chunk_cap) {
				const uint32_t m = std::min(chunk_cap, n_rows - row0);
				std::memcpy([in_buf contents],
				            res_rows + static_cast<size_t>(row0) * res_dim,
				            static_cast<size_t>(m) * res_dim * sizeof(float));
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil) {
					rc = -ENOMEM;
					break;
				}
				encode_altup_collapse(enc, in_buf, 0u, m, out_buf);
				[enc endEncoding];
				rc = commit_and_wait(cb);
				if (rc == 0) {
					std::memcpy(d_model_out + static_cast<size_t>(row0) * d,
					            [out_buf contents],
					            static_cast<size_t>(m) * d * sizeof(float));
				}
			}
			release_buf(in_buf);
			release_buf(out_buf);
		}
		return rc;
	}
	if (cfg_.has_mhc()) {
		if (!hc_head_.valid)
			return -EINVAL;
		if (scratch_tokens_ == 0u || mhc_xn_buf_ == nil) {
			int rc = ensure_scratch(std::min<uint32_t>(n_rows, 128u));
			if (rc != 0)
				return rc;
		}
		int rc = sync();
		if (rc != 0)
			return rc;
		const uint32_t chunk_cap = std::max<uint32_t>(1u, scratch_tokens_);
		const uint32_t res_dim = cfg_.residual_dim();
		const uint32_t first_m = std::min(n_rows, chunk_cap);
		@autoreleasepool {
			id<MTLBuffer> in_buf = alloc_shared_buf(static_cast<size_t>(first_m) *
			                                        res_dim * sizeof(float));
			id<MTLBuffer> out_buf =
				alloc_shared_buf(static_cast<size_t>(first_m) * d * sizeof(float));
			if (in_buf == nil || out_buf == nil) {
				release_buf(in_buf);
				release_buf(out_buf);
				return -ENOMEM;
			}
			for (uint32_t row0 = 0u; row0 < n_rows && rc == 0; row0 += chunk_cap) {
				const uint32_t m = std::min(chunk_cap, n_rows - row0);
				std::memcpy([in_buf contents],
				            res_rows + static_cast<size_t>(row0) * res_dim,
				            static_cast<size_t>(m) * res_dim * sizeof(float));
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc =
					(cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil) {
					rc = -ENOMEM;
					break;
				}
				encode_mhc_pre_mix(enc, in_buf, 0u, hc_head_, m, out_buf, nil);
				[enc endEncoding];
				rc = commit_and_wait(cb);
				if (rc == 0) {
					std::memcpy(d_model_out + static_cast<size_t>(row0) * d,
					            [out_buf contents],
					            static_cast<size_t>(m) * d * sizeof(float));
				}
			}
			release_buf(in_buf);
			release_buf(out_buf);
		}
		return rc;
	}
	std::memcpy(d_model_out, res_rows, static_cast<size_t>(n_rows) * d * sizeof(float));
	return 0;
}

int MetalBackend::project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows,
                                           float *logits_out)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!d_model_rows || !logits_out || n_rows == 0u || !lm_head_.valid())
		return -EINVAL;
	const bool need_norm = !(cfg_.has_mhc() && !cfg_.is_glm5());
	if (need_norm && output_norm_w_ == nil)
		return -EINVAL;

	const uint32_t d = cfg_.d_model;
	const uint32_t vocab = cfg_.vocab_size;
	const uint32_t out_cols = std::max(vocab, lm_head_.R);
	const uint32_t chunk_cap = std::min<uint32_t>(n_rows, 64u);
	int rc = 0;
	if (!active_lora_by_key_.empty()) {
		rc = ensure_lora_tmp_buf(chunk_cap);
		if (rc != 0)
			return rc;
	}
	@autoreleasepool {
		id<MTLBuffer> in_buf =
			alloc_shared_buf(static_cast<size_t>(chunk_cap) * d * sizeof(float));
		id<MTLBuffer> norm_buf = need_norm
		                                 ? alloc_shared_buf(static_cast<size_t>(chunk_cap) *
		                                                    d * sizeof(float))
		                                 : nil;
		id<MTLBuffer> out_buf =
			alloc_shared_buf(static_cast<size_t>(chunk_cap) * out_cols * sizeof(float));
		if (in_buf == nil || (need_norm && norm_buf == nil) || out_buf == nil) {
			release_buf(in_buf);
			release_buf(norm_buf);
			release_buf(out_buf);
			return -ENOMEM;
		}
		for (uint32_t row0 = 0u; row0 < n_rows && rc == 0; row0 += chunk_cap) {
			const uint32_t m = std::min(chunk_cap, n_rows - row0);
			std::memcpy([in_buf contents], d_model_rows + static_cast<size_t>(row0) * d,
			            static_cast<size_t>(m) * d * sizeof(float));
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			id<MTLComputeCommandEncoder> enc =
				(cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil) {
				rc = -ENOMEM;
				break;
			}
			id<MTLBuffer> mm_in = in_buf;
			if (need_norm) {
				if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
					encode_layernorm(enc, in_buf, output_norm_w_,
					                 output_norm_b_, norm_buf, m, d);
				} else {
					encode_rmsnorm(enc, in_buf, 0u, output_norm_w_, norm_buf, m,
					               d, cfg_.rms_eps);
				}
				mm_in = norm_buf;
			}
			encode_matmul(enc, mm_in, m, lm_head_, nil, out_buf);
			if (cfg_.has_logit_scale())
				encode_vec_scale(enc, out_buf, m * out_cols, cfg_.logit_scale);
			if (cfg_.final_logit_softcap > 0.0f)
				encode_logit_softcap(enc, out_buf, m * out_cols,
				                     cfg_.final_logit_softcap);
			[enc endEncoding];
			rc = commit_and_wait(cb);
			if (rc == 0) {
				const float *src = static_cast<const float *>([out_buf contents]);
				float *dst = logits_out + static_cast<size_t>(row0) * vocab;
				if (out_cols == vocab) {
					std::memcpy(dst, src,
					            static_cast<size_t>(m) * vocab * sizeof(float));
				} else {
					for (uint32_t r = 0u; r < m; r++) {
						std::memcpy(dst + static_cast<size_t>(r) * vocab,
						            src + static_cast<size_t>(r) * out_cols,
						            static_cast<size_t>(vocab) *
						                    sizeof(float));
					}
				}
			}
		}
		release_buf(in_buf);
		release_buf(norm_buf);
		release_buf(out_buf);
	}
	return rc;
}

int MetalBackend::write_hidden_to_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                         uint32_t n_tokens, bool wire_f32)
{
	if (!shared || n_tokens == 0u || cfg_.residual_dim() == 0u)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
		return -EINVAL;

	return export_f32_buf_to_shared(hidden_buf_,
	                                static_cast<size_t>(n_tokens) * cfg_.residual_dim(), shared,
	                                byte_offset, wire_f32);
}

int MetalBackend::read_hidden_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                          uint32_t n_tokens, bool wire_f32)
{
	if (!shared || n_tokens == 0u || cfg_.residual_dim() == 0u)
		return -EINVAL;

	int rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;

	rc = import_f32_buf_from_shared(shared, byte_offset, hidden_buf_,
	                                static_cast<size_t>(n_tokens) * cfg_.residual_dim(),
	                                wire_f32);
	if (rc == 0) {
		last_hidden_tokens_ = n_tokens;
		h_nextn_tokens_ = 0u;
	}
	return rc;
}

int MetalBackend::export_f32_buf_to_shared(id<MTLBuffer> src_buf, size_t n_elems,
                                           macrdna_metal_buf_t *shared, size_t byte_offset,
                                           bool wire_f32, size_t src_elem_offset)
{
	struct macrdna_metal_buf_info info;
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.mtl_buffer)
		return rc != 0 ? rc : -EIO;

	const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	const size_t src_byte_off = src_elem_offset * sizeof(float);
	if (n_elems > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	if (byte_offset > info.size || n_bytes > info.size - byte_offset)
		return -EINVAL;
	if (wire_f32 && ((byte_offset & 3u) != 0u || (n_bytes & 3u) != 0u))
		return -EINVAL;
	if (!wire_f32 && (byte_offset & 1u) != 0u)
		return -EINVAL;

	@autoreleasepool {
		id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		if (wire_f32) {
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;
			[blit copyFromBuffer:src_buf
				     sourceOffset:static_cast<NSUInteger>(src_byte_off)
					 toBuffer:shared_mtl
				destinationOffset:static_cast<NSUInteger>(byte_offset)
					     size:static_cast<NSUInteger>(n_bytes)];
			[blit endEncoding];
		} else {
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;
			CastWireParams p{};
			p.half_offset = static_cast<uint64_t>(byte_offset >> 1);
			p.count = static_cast<uint32_t>(n_elems);
			p.pad = 0u;
			[enc setComputePipelineState:pso_pack_f16_];
			[enc setBuffer:src_buf
				 offset:static_cast<NSUInteger>(src_byte_off)
				atIndex:0];
			[enc setBuffer:shared_mtl offset:0 atIndex:1];
			[enc setBytes:&p length:sizeof(p) atIndex:2];
			dispatch_1d(enc, pso_pack_f16_, static_cast<uint32_t>(n_elems));
			[enc endEncoding];
		}

		rc = commit_and_wait(cb);
	}
	return rc;
}

int MetalBackend::import_f32_buf_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                             id<MTLBuffer> dst_buf, size_t n_elems, bool wire_f32)
{
	struct macrdna_metal_buf_info info;
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.mtl_buffer)
		return rc != 0 ? rc : -EIO;

	const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	if (n_elems > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	if (byte_offset > info.size || n_bytes > info.size - byte_offset)
		return -EINVAL;
	if (wire_f32 && ((byte_offset & 3u) != 0u || (n_bytes & 3u) != 0u))
		return -EINVAL;
	if (!wire_f32 && (byte_offset & 1u) != 0u)
		return -EINVAL;

	@autoreleasepool {
		id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		if (wire_f32) {
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;
			[blit copyFromBuffer:shared_mtl
				     sourceOffset:static_cast<NSUInteger>(byte_offset)
					 toBuffer:dst_buf
				destinationOffset:0u
					     size:static_cast<NSUInteger>(n_bytes)];
			[blit endEncoding];
		} else {
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;
			CastWireParams p{};
			p.half_offset = static_cast<uint64_t>(byte_offset >> 1);
			p.count = static_cast<uint32_t>(n_elems);
			p.pad = 0u;
			[enc setComputePipelineState:pso_unpack_f16_];
			[enc setBuffer:shared_mtl offset:0 atIndex:0];
			[enc setBuffer:dst_buf offset:0 atIndex:1];
			[enc setBytes:&p length:sizeof(p) atIndex:2];
			dispatch_1d(enc, pso_unpack_f16_, static_cast<uint32_t>(n_elems));
			[enc endEncoding];
		}

		rc = commit_and_wait(cb);
	}
	return rc;
}

} /* namespace cinder::metal_internal */
