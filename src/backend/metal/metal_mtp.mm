/*
 * Cinder: backend/metal/metal_mtp.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"
#include "shared/metal_params.h"

#include <macrdna/metal.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cinder::metal_internal
{

int MetalBackend::export_mtp_hidden(macrdna_metal_buf_t *shared, size_t byte_offset,
                                    uint32_t n_tokens, bool wire_f32)
{
	if (!shared || experts_only_ || n_tokens == 0u || cfg_.residual_dim() == 0u)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
		return -EINVAL;

	/* GLM-5.3 hands the MTP block the head-normed d_model hidden (as CpuRefBackend does), not its hc streams. */
	if (cfg_.is_glm5()) {
		const size_t d = cfg_.d_model;
		const size_t ne = static_cast<size_t>(n_tokens) * d;
		if (h_nextn_tokens_ >= n_tokens && x_norm_buf_ != nil)
			return export_f32_buf_to_shared(
				x_norm_buf_, ne, shared, byte_offset, wire_f32,
				static_cast<size_t>(h_nextn_tokens_ - n_tokens) * d);
		if (output_norm_w_ == nil || x_norm_buf_ == nil || last_hidden_tokens_ < n_tokens)
			return -EINVAL;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;
			encode_glm5_head_norm(enc, last_hidden_tokens_ - n_tokens, n_tokens,
			                      x_norm_buf_);
			[enc endEncoding];
			commit_cb(cb);
		}
		/* x_norm_buf_ now holds exactly these rows, so they are the window any narrower export is served from. */
		h_nextn_first_t_ = last_hidden_tokens_ - n_tokens;
		h_nextn_tokens_ = n_tokens;
		return export_f32_buf_to_shared(x_norm_buf_, ne, shared, byte_offset, wire_f32, 0u);
	}

	const size_t h_dim = cfg_.residual_dim();
	const size_t n_elems = static_cast<size_t>(n_tokens) * h_dim;

	/*
	 * Exact match with CpuRefBackend:
	 *   - qwen4exp (mHC): export pre-head hidden [n_tokens, hc_mult * d_model]
	 *   - qwen35 / qwen35moe: export post-output_norm [n_tokens, d_model]
	 */
	if (cfg_.has_mhc()) {
		uint32_t row_off = 0u;
		if (h_nextn_tokens_ >= n_tokens)
			row_off = h_nextn_first_t_ + (h_nextn_tokens_ - n_tokens);
		else if (last_hidden_tokens_ >= n_tokens)
			row_off = last_hidden_tokens_ - n_tokens;
		return export_f32_buf_to_shared(hidden_buf_, n_elems, shared, byte_offset, wire_f32,
		                                static_cast<size_t>(row_off) * h_dim);
	}

	if (h_nextn_tokens_ >= n_tokens && x_norm_buf_ != nil) {
		const size_t elem_off = static_cast<size_t>(h_nextn_tokens_ - n_tokens) * h_dim;
		return export_f32_buf_to_shared(x_norm_buf_, n_elems, shared, byte_offset, wire_f32,
		                                elem_off);
	}

	if (output_norm_w_ == nil)
		return -EINVAL;
	const uint32_t row_off =
		(last_hidden_tokens_ >= n_tokens) ? (last_hidden_tokens_ - n_tokens) : 0u;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;
		if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
			encode_layernorm(enc, hidden_buf_, output_norm_w_, output_norm_b_,
			                 x_norm_buf_, n_tokens, cfg_.d_model,
			                 static_cast<size_t>(row_off) * cfg_.d_model *
			                         sizeof(float));
		} else {
			encode_rmsnorm(enc, hidden_buf_, row_off * cfg_.d_model, output_norm_w_,
			               x_norm_buf_, n_tokens, cfg_.d_model, cfg_.rms_eps);
		}
		[enc endEncoding];
		commit_cb(cb);
	}
	return export_f32_buf_to_shared(x_norm_buf_, n_elems, shared, byte_offset, wire_f32, 0u);
}

int MetalBackend::run_mtp_step(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens,
                               macrdna_metal_buf_t *h_shared, size_t h_offset, bool wire_f32,
                               float *logits_out)
{
	if (!mtp_.loaded || !token_ids || n_tokens == 0u || !token_embd_.valid())
		return -EINVAL;
	if (!quant_reg_.supports_embed(token_embd_))
		return -ENOTSUP;
	if (logits_out != nullptr && !lm_head_.valid())
		return -EINVAL;
	if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
		return -EINVAL;
	if (cfg_.is_glm5())
		return run_mtp_step_glm5(token_ids, pos, n_tokens, h_shared, h_offset, wire_f32,
		                         logits_out);

	const bool mtp_uses_mhc = mtp_.layer.hc_attn.valid;
	id<MTLBuffer> fallback_hn_buf = nil;
	if (!mtp_.hc_head.valid && !(mtp_uses_mhc && hc_head_.valid)) {
		fallback_hn_buf = (mtp_.head_norm_w != nil) ? mtp_.head_norm_w : output_norm_w_;
		if (fallback_hn_buf == nil)
			return -EINVAL;
	}

	for (uint32_t t = 0; t < n_tokens; t++) {
		int32_t id = token_ids[t];
		if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
			return -EINVAL;
	}

	const size_t res_d = cfg_.residual_dim();
	const size_t res_elems = static_cast<size_t>(n_tokens) * res_d;
	if (h_shared == nullptr) {
		if (mtp_h_tokens_ < n_tokens || mtp_h_buf_ == nil)
			return -EINVAL;
	}

	int rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;

	const size_t logits_bytes = static_cast<size_t>(n_tokens) * cfg_.vocab_size * sizeof(float);
	if (logits_out != nullptr) {
		rc = ensure_logits_buf(logits_bytes);
		if (rc != 0)
			return rc;
	}

	size_t h_read_byte_off = 0u;
	if (h_shared != nullptr) {
		rc = ensure_mtp_h_buf(n_tokens, false);
		if (rc != 0)
			return rc;
		rc = import_f32_buf_from_shared(h_shared, h_offset, mtp_h_buf_, res_elems,
		                                wire_f32);
		if (rc != 0)
			return rc;
		mtp_h_tokens_ = n_tokens;
		h_read_byte_off = 0u;
	} else {
		h_read_byte_off =
			static_cast<size_t>(mtp_h_tokens_ - n_tokens) * res_d * sizeof(float);
	}

	const size_t ids_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
	const bool use_inline_bytes = (ids_bytes <= 4096u);
	if (!use_inline_bytes) {
		rc = sync();
		if (rc != 0)
			return rc;
		std::memcpy([token_ids_buf_ contents], token_ids, ids_bytes);
	}

	rc = ensure_mla_kvb(SlotBatchSpec::single(0u, pos, n_tokens));
	if (rc != 0)
		return rc;

	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		/* 1. Embed token_ids -> mtp_e_buf_ [n_tokens, d_model] */
		rc = quant_reg_.encode_embed(enc, token_embd_,
		                             use_inline_bytes ? token_ids : nullptr,
		                             use_inline_bytes ? nil : token_ids_buf_, mtp_e_buf_,
		                             n_tokens, cfg_.d_model);
		if (rc != 0) {
			[enc endEncoding];
			return rc;
		}

		/* 2. enorm(e) and hnorm(h_prev) */
		const uint32_t e_dim = mtp_.enorm_dim;
		const uint32_t h_dim = mtp_.hnorm_dim;
		const uint32_t eh_in_dim = mtp_.eh_proj.K;
		id<MTLBuffer> e_src = mtp_e_buf_;
		if (mtp_.enorm_w != nil) {
			if (e_dim == cfg_.residual_dim() && cfg_.has_mhc()) {
				MhcBroadcastParams bp{n_tokens, cfg_.hc_mult, cfg_.d_model};
				[enc setComputePipelineState:pso_mhc_broadcast_];
				[enc setBuffer:mtp_e_buf_ offset:0 atIndex:0];
				[enc setBuffer:mtp_hidden_buf_ offset:0 atIndex:1];
				[enc setBytes:&bp length:sizeof(bp) atIndex:2];
				dispatch_1d(enc, pso_mhc_broadcast_,
				            n_tokens * cfg_.residual_dim());

				MhcRmsNormParams np{};
				np.n_tokens = n_tokens;
				np.hc_mult = cfg_.hc_mult;
				np.d_model = cfg_.d_model;
				np.eps = cfg_.rms_eps;
				np.x_elem_offset = 0u;
				[enc setComputePipelineState:pso_mhc_rmsnorm_];
				[enc setBuffer:mtp_hidden_buf_ offset:0 atIndex:0];
				[enc setBuffer:mtp_.enorm_w offset:0 atIndex:1];
				[enc setBuffer:mtp_e_buf_ offset:0 atIndex:2];
				[enc setBytes:&np length:sizeof(np) atIndex:3];
				const NSUInteger tg = (cfg_.d_model <= 128u) ? 128u : 256u;
				[enc dispatchThreadgroups:MTLSizeMake(n_tokens * cfg_.hc_mult, 1u,
				                                      1u)
					threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
			} else {
				encode_rmsnorm(enc, mtp_e_buf_, 0u, mtp_.enorm_w, mtp_e_buf_,
				               n_tokens, cfg_.d_model, cfg_.rms_eps);
			}
		}

		uint32_t e_cat_dim = e_dim;
		const bool per_stream_eh =
			(cfg_.has_mhc() && mtp_uses_mhc && e_dim == cfg_.d_model &&
		         h_dim == cfg_.residual_dim() && eh_in_dim == 2u * cfg_.d_model &&
		         mtp_.eh_proj.R == cfg_.d_model);
		if (cfg_.has_mhc() && e_dim == cfg_.d_model && h_dim == cfg_.residual_dim() &&
		    (eh_in_dim == 2u * cfg_.residual_dim() || per_stream_eh)) {
			MhcBroadcastParams bp{n_tokens, cfg_.hc_mult, cfg_.d_model};
			[enc setComputePipelineState:pso_mhc_broadcast_];
			[enc setBuffer:mtp_e_buf_ offset:0 atIndex:0];
			[enc setBuffer:mtp_hidden_buf_ offset:0 atIndex:1];
			[enc setBytes:&bp length:sizeof(bp) atIndex:2];
			dispatch_1d(enc, pso_mhc_broadcast_, n_tokens * cfg_.residual_dim());
			e_src = mtp_hidden_buf_;
			e_cat_dim = cfg_.residual_dim();
		}

		if (mtp_.hnorm_w != nil) {
			if (cfg_.has_mhc() && h_dim == cfg_.residual_dim()) {
				MhcRmsNormParams np{};
				np.n_tokens = n_tokens;
				np.hc_mult = cfg_.hc_mult;
				np.d_model = cfg_.d_model;
				np.eps = cfg_.rms_eps;
				np.x_elem_offset = 0u;
				[enc setComputePipelineState:pso_mhc_rmsnorm_];
				[enc setBuffer:mtp_h_buf_
					 offset:static_cast<NSUInteger>(h_read_byte_off)
					atIndex:0];
				[enc setBuffer:mtp_.hnorm_w offset:0 atIndex:1];
				[enc setBuffer:mtp_h_norm_buf_ offset:0 atIndex:2];
				[enc setBytes:&np length:sizeof(np) atIndex:3];
				const NSUInteger tg = (cfg_.d_model <= 128u) ? 128u : 256u;
				[enc dispatchThreadgroups:MTLSizeMake(n_tokens * cfg_.hc_mult, 1u,
				                                      1u)
					threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
			} else if (cfg_.has_mhc() && h_dim == cfg_.d_model) {
				MhcBroadcastParams mp{n_tokens, cfg_.hc_mult, cfg_.d_model};
				[enc setComputePipelineState:pso_mhc_mean_collapse_];
				[enc setBuffer:mtp_h_buf_
					 offset:static_cast<NSUInteger>(h_read_byte_off)
					atIndex:0];
				[enc setBuffer:x_norm_buf_ offset:0 atIndex:1];
				[enc setBytes:&mp length:sizeof(mp) atIndex:2];
				dispatch_1d(enc, pso_mhc_mean_collapse_, n_tokens * cfg_.d_model);
				encode_rmsnorm(enc, x_norm_buf_, 0u, mtp_.hnorm_w, mtp_h_norm_buf_,
				               n_tokens, cfg_.d_model, cfg_.rms_eps);
			} else {
				encode_rmsnorm(
					enc, mtp_h_buf_,
					static_cast<uint32_t>(h_read_byte_off / sizeof(float)),
					mtp_.hnorm_w, mtp_h_norm_buf_, n_tokens, h_dim,
					cfg_.rms_eps);
			}
		}

		/* 3. Concat [e_norm, h_norm] -> mtp_eh_buf_ and project via eh_proj */
		id<MTLBuffer> h_src = (mtp_.hnorm_w != nil) ? mtp_h_norm_buf_ : mtp_h_buf_;
		const NSUInteger h_src_off =
			(mtp_.hnorm_w != nil) ? 0u : static_cast<NSUInteger>(h_read_byte_off);
		if (per_stream_eh) {
			/* Real qwen4exp MTP: per hc stream concat [enorm(e), hnorm(h)_s] -> eh_proj */
			const uint32_t n_rows = n_tokens * cfg_.hc_mult;
			Concat2dParams cp{n_rows, cfg_.d_model, cfg_.d_model};
			[enc setComputePipelineState:pso_concat_2d_];
			[enc setBuffer:e_src offset:0 atIndex:0];
			[enc setBuffer:h_src offset:h_src_off atIndex:1];
			[enc setBuffer:mtp_eh_buf_ offset:0 atIndex:2];
			[enc setBytes:&cp length:sizeof(cp) atIndex:3];
			dispatch_1d(enc, pso_concat_2d_, n_rows * 2u * cfg_.d_model);
			encode_matmul(enc, mtp_eh_buf_, n_rows, mtp_.eh_proj, nil, mtp_hidden_buf_);
		} else {
			Concat2dParams cp{n_tokens, e_cat_dim, h_dim};
			[enc setComputePipelineState:pso_concat_2d_];
			[enc setBuffer:e_src offset:0 atIndex:0];
			[enc setBuffer:h_src offset:h_src_off atIndex:1];
			[enc setBuffer:mtp_eh_buf_ offset:0 atIndex:2];
			[enc setBytes:&cp length:sizeof(cp) atIndex:3];
			dispatch_1d(enc, pso_concat_2d_, n_tokens * (e_cat_dim + h_dim));

			id<MTLBuffer> proj_dst = (mtp_uses_mhc && mtp_.eh_proj.R == cfg_.d_model)
			                                 ? x_norm_buf_
			                                 : mtp_hidden_buf_;
			encode_matmul(enc, mtp_eh_buf_, n_tokens, mtp_.eh_proj, nil, proj_dst);

			if (mtp_uses_mhc && mtp_.eh_proj.R == cfg_.d_model) {
				MhcBroadcastParams bp{n_tokens, cfg_.hc_mult, cfg_.d_model};
				[enc setComputePipelineState:pso_mhc_broadcast_];
				[enc setBuffer:proj_dst offset:0 atIndex:0];
				[enc setBuffer:mtp_hidden_buf_ offset:0 atIndex:1];
				[enc setBytes:&bp length:sizeof(bp) atIndex:2];
				dispatch_1d(enc, pso_mhc_broadcast_,
				            n_tokens * cfg_.residual_dim());
			}
		}

		/* 4. Run 1-layer MTP decoder block using mtp_hidden_buf_ without touching trunk hidden_buf_ */
		id<MTLBuffer> saved_hidden = hidden_buf_;
		hidden_buf_ = mtp_hidden_buf_;
		encode_full_layer(enc, mtp_.layer, mtp_state_, pos, n_tokens);
		hidden_buf_ = saved_hidden;

		/* 5. Norm + optional LM head -> logits_buf_ + save next MTP hidden state */
		id<MTLBuffer> next_h_src = mtp_hidden_buf_;
		bool next_h_needs_broadcast = false;
		if (mtp_.hc_head.valid) {
			if (logits_out != nullptr) {
				encode_mhc_pre_mix(enc, mtp_hidden_buf_, 0u, mtp_.hc_head, n_tokens,
				                   x_norm_buf_, nil);
			}
			next_h_src = mtp_hidden_buf_;
		} else if (mtp_uses_mhc && hc_head_.valid) {
			if (logits_out != nullptr) {
				encode_mhc_pre_mix(enc, mtp_hidden_buf_, 0u, hc_head_, n_tokens,
				                   x_norm_buf_, nil);
			}
			next_h_src = mtp_hidden_buf_;
		} else {
			encode_rmsnorm(enc, mtp_hidden_buf_, 0u, fallback_hn_buf, x_norm_buf_,
			               n_tokens, cfg_.d_model, cfg_.rms_eps);
			next_h_src = x_norm_buf_;
			next_h_needs_broadcast = cfg_.has_mhc();
		}

		if (logits_out != nullptr)
			encode_matmul(enc, x_norm_buf_, n_tokens, lm_head_, nil, logits_buf_);

		if (next_h_needs_broadcast) {
			MhcBroadcastParams bp{n_tokens, cfg_.hc_mult, cfg_.d_model};
			[enc setComputePipelineState:pso_mhc_broadcast_];
			[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
			[enc setBuffer:mtp_h_buf_ offset:0 atIndex:1];
			[enc setBytes:&bp length:sizeof(bp) atIndex:2];
			dispatch_1d(enc, pso_mhc_broadcast_, n_tokens * cfg_.residual_dim());
		}
		[enc endEncoding];

		/* 6. Save post-MTP hidden into mtp_h_buf_ for chained multi-step drafting */
		if (!next_h_needs_broadcast) {
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;
			[blit copyFromBuffer:next_h_src
				     sourceOffset:0u
					 toBuffer:mtp_h_buf_
				destinationOffset:0u
					     size:static_cast<NSUInteger>(res_elems *
			                                                  sizeof(float))];
			[blit endEncoding];
		}

		rc = commit_and_wait(cb);
		if (rc == 0) {
			h_nextn_tokens_ = 0u;
			mtp_h_tokens_ = n_tokens;
			if (logits_out != nullptr)
				std::memcpy(logits_out, [logits_buf_ contents], logits_bytes);
		}
	}
	return rc;
}

/*
 * GLM-5.3 embedded MTP block (mirrors CpuRefBackend::run_mtp_step_glm5): [RMSNorm(embed; enorm) | RMSNorm(h; hnorm)] ->
 * eh_proj -> one plain-residual DSA + MoE block over its own contiguous latent / indexer caches -> shared_head.norm ->
 * lm_head. The first draft's h is the trunk's head-normed hidden; chained drafts feed the block output from before
 * shared_head.norm. Every row is d_model wide: the block has no hc streams.
 */
int MetalBackend::run_mtp_step_glm5(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens,
                                    macrdna_metal_buf_t *h_shared, size_t h_offset, bool wire_f32,
                                    float *logits_out)
{
	const uint32_t d = cfg_.d_model;
	id<MTLBuffer> head_norm = (mtp_.head_norm_w != nil) ? mtp_.head_norm_w : output_norm_w_;
	if (mtp_.layer.kind != LayerKind::DsaMla || !mtp_.layer.dsa.present ||
	    mtp_.enorm_w == nil || mtp_.hnorm_w == nil ||
	    (logits_out != nullptr && head_norm == nil))
		return -EINVAL;
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const int32_t id = token_ids[t];
		if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
			return -EINVAL;
	}
	if (h_shared == nullptr && (mtp_h_tokens_ < n_tokens || mtp_h_buf_ == nil))
		return -EINVAL;

	int rc = ensure_scratch(n_tokens);
	if (rc != 0)
		return rc;
	const size_t logits_bytes = static_cast<size_t>(n_tokens) * cfg_.vocab_size * sizeof(float);
	if (logits_out != nullptr) {
		rc = ensure_logits_buf(logits_bytes);
		if (rc != 0)
			return rc;
	}

	const size_t h_elems = static_cast<size_t>(n_tokens) * d;
	uint32_t h_read_elem_off = 0u;
	if (h_shared != nullptr) {
		rc = ensure_mtp_h_buf(n_tokens, false);
		if (rc != 0)
			return rc;
		rc = import_f32_buf_from_shared(h_shared, h_offset, mtp_h_buf_, h_elems, wire_f32);
		if (rc != 0)
			return rc;
		mtp_h_tokens_ = n_tokens;
	} else {
		h_read_elem_off = (mtp_h_tokens_ - n_tokens) * d;
	}

	const size_t ids_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
	const bool use_inline_bytes = (ids_bytes <= 4096u);
	if (!use_inline_bytes) {
		rc = sync();
		if (rc != 0)
			return rc;
		std::memcpy([token_ids_buf_ contents], token_ids, ids_bytes);
	}

	rc = ensure_mla_kvb(SlotBatchSpec::single(0u, pos, n_tokens));
	if (rc != 0)
		return rc;

	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		rc = quant_reg_.encode_embed(
			enc, token_embd_, use_inline_bytes ? token_ids : nullptr,
			use_inline_bytes ? nil : token_ids_buf_, mtp_e_buf_, n_tokens, d);
		if (rc != 0) {
			[enc endEncoding];
			return rc;
		}
		encode_rmsnorm(enc, mtp_e_buf_, 0u, mtp_.enorm_w, mtp_e_buf_, n_tokens, d,
		               cfg_.rms_eps);
		encode_rmsnorm(enc, mtp_h_buf_, h_read_elem_off, mtp_.hnorm_w, mtp_h_norm_buf_,
		               n_tokens, d, cfg_.rms_eps);

		Concat2dParams cp{n_tokens, d, d};
		[enc setComputePipelineState:pso_concat_2d_];
		[enc setBuffer:mtp_e_buf_ offset:0 atIndex:0];
		[enc setBuffer:mtp_h_norm_buf_ offset:0 atIndex:1];
		[enc setBuffer:mtp_eh_buf_ offset:0 atIndex:2];
		[enc setBytes:&cp length:sizeof(cp) atIndex:3];
		dispatch_1d(enc, pso_concat_2d_, n_tokens * 2u * d);
		encode_matmul(enc, mtp_eh_buf_, n_tokens, mtp_.eh_proj, nil, mtp_hidden_buf_);

		/* The block runs over mtp_hidden_buf_ without touching the trunk's hidden_buf_. */
		id<MTLBuffer> saved_hidden = hidden_buf_;
		hidden_buf_ = mtp_hidden_buf_;
		encode_full_layer(enc, mtp_.layer, mtp_state_, pos, n_tokens);
		hidden_buf_ = saved_hidden;

		if (logits_out != nullptr) {
			encode_rmsnorm(enc, mtp_hidden_buf_, 0u, head_norm, x_norm_buf_, n_tokens,
			               d, cfg_.rms_eps);
			encode_matmul(enc, x_norm_buf_, n_tokens, lm_head_, nil, logits_buf_);
		}
		[enc endEncoding];

		/* The pre-norm block output feeds the next chained draft. */
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		if (blit == nil)
			return -ENOMEM;
		[blit copyFromBuffer:mtp_hidden_buf_
			     sourceOffset:0u
				 toBuffer:mtp_h_buf_
			destinationOffset:0u
				     size:static_cast<NSUInteger>(h_elems * sizeof(float))];
		[blit endEncoding];

		rc = commit_and_wait(cb);
		if (rc == 0) {
			h_nextn_tokens_ = 0u;
			mtp_h_tokens_ = n_tokens;
			if (logits_out != nullptr)
				std::memcpy(logits_out, [logits_buf_ contents], logits_bytes);
		}
	}
	return rc;
}

} /* namespace cinder::metal_internal */
