/*
 * Cinder: backend/metal/metal_encoder.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "core/rope_math.h"
#include "formats/encoder_model.h"
#include "shared/metal_params.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

void MetalBackend::encode_layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                    id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> out,
                                    uint32_t n_rows, uint32_t dim, size_t x_byte_offset) const
{
	if (n_rows == 0u || dim == 0u)
		return;
	MetalLayerNormParams p{};
	p.n_rows = n_rows;
	p.dim = dim;
	p.eps = cfg_.rms_eps;
	p.has_bias = (b != nil) ? 1u : 0u;

	[enc setComputePipelineState:pso_layernorm_];
	[enc setBuffer:x offset:static_cast<NSUInteger>(x_byte_offset) atIndex:0];
	[enc setBuffer:w offset:0 atIndex:1];
	[enc setBuffer:(b != nil ? b : dummy_buf_) offset:0 atIndex:2];
	[enc setBuffer:out offset:0 atIndex:3];
	[enc setBytes:&p length:sizeof(p) atIndex:4];

	const NSUInteger tg = (dim <= 128u) ? 128u : 256u;
	[enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

void MetalBackend::encode_layernorm_heads_2d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                             id<MTLBuffer> w, uint32_t n_tokens, uint32_t n_heads,
                                             uint32_t head_dim) const
{
	if (n_tokens == 0u || n_heads == 0u || head_dim == 0u)
		return;
	MetalLayerNormHeads2DParams p{};
	p.n_tokens = n_tokens;
	p.n_heads = n_heads;
	p.head_dim = head_dim;
	p.eps = cfg_.rms_eps;

	[enc setComputePipelineState:pso_layernorm_heads_2d_];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:w offset:0 atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];

	const NSUInteger tg = (head_dim <= 128u) ? 128u : 256u;
	[enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_tokens) * n_heads, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

/* Pre-sublayer norm: LayerNorm (ModernBERT) or RMSNorm (Gemma 3 / Qwen3-style). */
void MetalBackend::encode_encoder_norm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                       id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> out,
                                       uint32_t n_rows) const
{
	if (cfg_.encoder.use_layer_norm)
		encode_layernorm(enc, x, w, b, out, n_rows, cfg_.d_model);
	else
		encode_rmsnorm(enc, x, 0u, w, out, n_rows, cfg_.d_model, cfg_.rms_eps);
}

/* Adds the sublayer output (proj_buf_) into the residual stream per the checkpoint's norm placement. */
void MetalBackend::encode_encoder_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> post_w,
                                           id<MTLBuffer> post_b, uint32_t n_tokens) const
{
	const uint32_t d = cfg_.d_model;
	if (cfg_.encoder.post_norm) {
		encode_add_residual(enc, hidden_buf_, proj_buf_, n_tokens * d);
		encode_layernorm(enc, hidden_buf_, post_w, post_b, hidden_buf_, n_tokens, d);
		return;
	}
	if (cfg_.encoder.has_post_sublayer_norm)
		encode_rmsnorm(enc, proj_buf_, 0u, post_w, proj_buf_, n_tokens, d, cfg_.rms_eps);
	encode_add_residual(enc, hidden_buf_, proj_buf_, n_tokens * d);
}

void MetalBackend::encode_bidir_layer(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
                                      uint32_t layer, uint32_t n_tokens) const
{
	const uint32_t nh = cfg_.n_heads;
	const uint32_t nkvh = cfg_.n_kv_heads;
	const uint32_t hd = cfg_.head_dim;
	const bool pre_norm = !cfg_.encoder.post_norm;

	/* Attention sublayer */
	id<MTLBuffer> attn_in = hidden_buf_;
	if (pre_norm && lw.attn_norm_w != nil) {
		encode_encoder_norm(enc, hidden_buf_, lw.attn_norm_w, lw.attn_norm_b, x_norm_buf_,
		                    n_tokens);
		attn_in = x_norm_buf_;
	}

	if (lw.has_fused_qkv) {
		const uint32_t q_raw_dim = lw.has_output_gate ? (2u * nh * hd) : (nh * hd);
		const uint32_t kv_dim = nkvh * hd;
		encode_matmul(enc, attn_in, n_tokens, lw.attn_qkv_full, lw.attn_qkv_bias,
		              fused_qkv_buf_);
		SplitQkvParams sqp{n_tokens, q_raw_dim, kv_dim, 0u};
		[enc setComputePipelineState:pso_split_qkv_];
		[enc setBuffer:fused_qkv_buf_ offset:0 atIndex:0];
		[enc setBuffer:q_raw_buf_ offset:0 atIndex:1];
		[enc setBuffer:k_buf_ offset:0 atIndex:2];
		[enc setBuffer:v_buf_ offset:0 atIndex:3];
		[enc setBytes:&sqp length:sizeof(sqp) atIndex:4];
		dispatch_1d(enc, pso_split_qkv_, n_tokens * (q_raw_dim + 2u * kv_dim));
	} else {
		encode_matmul(enc, attn_in, n_tokens, lw.attn_q, lw.attn_q_bias, q_raw_buf_);
		encode_matmul(enc, attn_in, n_tokens, lw.attn_k, lw.attn_k_bias, k_buf_);
		encode_matmul(enc, attn_in, n_tokens, lw.attn_v, lw.attn_v_bias, v_buf_);
	}

	if (lw.attn_q_norm_w != nil)
		encode_rmsnorm(enc, q_raw_buf_, 0u, lw.attn_q_norm_w, q_raw_buf_, n_tokens * nh, hd,
		               cfg_.rms_eps);
	if (lw.attn_k_norm_w != nil)
		encode_rmsnorm(enc, k_buf_, 0u, lw.attn_k_norm_w, k_buf_, n_tokens * nkvh, hd,
		               cfg_.rms_eps);

	if (cfg_.encoder.use_rope) {
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd;
		if (rdim >= 2u) {
			const bool use_local = rope_uses_local_table(cfg_, layer) &&
			                       rope_inv_freq_local_buf_ != nil;
			id<MTLBuffer> rope_tbl =
				use_local ? rope_inv_freq_local_buf_ : rope_inv_freq_buf_;
			const float rope_ms = use_local ? 1.0f : rope_mscale_;
			encode_rope(enc, q_raw_buf_, n_tokens, nh, hd, rdim, 0u, nullptr,
			            cfg_.rope_neox, rope_tbl, rope_ms);
			encode_rope(enc, k_buf_, n_tokens, nkvh, hd, rdim, 0u, nullptr,
			            cfg_.rope_neox, rope_tbl, rope_ms);
		}
	}

	MetalBidirAttnParams ap{};
	ap.n_tokens = n_tokens;
	ap.n_heads = nh;
	ap.n_kv_heads = nkvh;
	ap.head_dim = hd;
	ap.swa_radius = encoder_swa_radius(cfg_, layer);
	ap.scale = (cfg_.encoder.attn_scale_override > 0.0f)
	                   ? cfg_.encoder.attn_scale_override
	                   : (1.0f / std::sqrtf(static_cast<float>(hd)));
	[enc setComputePipelineState:pso_bidir_attn_];
	[enc setBuffer:q_raw_buf_ offset:0 atIndex:0];
	[enc setBuffer:k_buf_ offset:0 atIndex:1];
	[enc setBuffer:v_buf_ offset:0 atIndex:2];
	[enc setBuffer:attn_out_buf_ offset:0 atIndex:3];
	[enc setBytes:&ap length:sizeof(ap) atIndex:4];
	[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

	encode_matmul(enc, attn_out_buf_, n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
	encode_encoder_residual(enc, lw.attn_post_norm_w, lw.attn_post_norm_b, n_tokens);

	/* FFN sublayer */
	id<MTLBuffer> ffn_in = hidden_buf_;
	if (pre_norm && lw.ffn_norm_w != nil) {
		encode_encoder_norm(enc, hidden_buf_, lw.ffn_norm_w, lw.ffn_norm_b, x_norm_buf_,
		                    n_tokens);
		ffn_in = x_norm_buf_;
	}

	const FfnActivation act = cfg_.encoder.ffn_act;
	const uint32_t act_mode =
		(act == FfnActivation::SwiGlu)
			? 2u
			: ((act == FfnActivation::GeluTanh || act == FfnActivation::GeGluTanh)
	                           ? 1u
	                           : 0u);
	const uint32_t d_ff = lw.ffn_down.K;
	const uint32_t n_ff = n_tokens * d_ff;
	id<MTLBuffer> act_buf = ffn_gate_buf_;

	if (lw.has_ffn_gate_up) {
		encode_matmul(enc, ffn_in, n_tokens, lw.ffn_gate_up, lw.ffn_gate_up_bias,
		              fused_gate_up_buf_);
		MetalGeGluParams gp{};
		gp.n_rows = n_tokens;
		gp.d_ff = d_ff;
		gp.mode = act_mode;
		gp.fused = 1u;
		[enc setComputePipelineState:pso_geglu_];
		[enc setBuffer:fused_gate_up_buf_ offset:0 atIndex:0];
		[enc setBuffer:dummy_buf_ offset:0 atIndex:1];
		[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
		[enc setBytes:&gp length:sizeof(gp) atIndex:3];
		dispatch_1d(enc, pso_geglu_, n_ff);
	} else if (!lw.ffn_gate.valid()) {
		encode_matmul(enc, ffn_in, n_tokens, lw.ffn_up, lw.ffn_up_bias, ffn_up_buf_);
		MetalGeluParams gp{};
		gp.count = n_ff;
		gp.mode = act_mode;
		[enc setComputePipelineState:pso_gelu_];
		[enc setBuffer:ffn_up_buf_ offset:0 atIndex:0];
		[enc setBytes:&gp length:sizeof(gp) atIndex:1];
		dispatch_1d(enc, pso_gelu_, n_ff);
		act_buf = ffn_up_buf_;
	} else {
		encode_matmul(enc, ffn_in, n_tokens, lw.ffn_gate, lw.ffn_gate_bias, ffn_gate_buf_);
		encode_matmul(enc, ffn_in, n_tokens, lw.ffn_up, lw.ffn_up_bias, ffn_up_buf_);
		if (act == FfnActivation::SwiGlu) {
			ElemParams ep{n_ff};
			[enc setComputePipelineState:pso_swiglu_];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&ep length:sizeof(ep) atIndex:3];
			dispatch_1d(enc, pso_swiglu_, n_ff);
		} else {
			MetalGeGluParams gp{};
			gp.n_rows = n_tokens;
			gp.d_ff = d_ff;
			gp.mode = act_mode;
			gp.fused = 0u;
			[enc setComputePipelineState:pso_geglu_];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&gp length:sizeof(gp) atIndex:3];
			dispatch_1d(enc, pso_geglu_, n_ff);
		}
	}

	encode_matmul(enc, act_buf, n_tokens, lw.ffn_down, lw.ffn_down_bias, proj_buf_);
	encode_encoder_residual(enc, lw.ffn_post_norm_w, lw.ffn_post_norm_b, n_tokens);
}

int MetalBackend::run_bidir_layers_metal(uint32_t layer_start, uint32_t layer_end,
                                         uint32_t n_tokens)
{
	if (layer_start < layer_start_ || layer_end > layer_end_ || layer_start > layer_end ||
	    n_tokens == 0u)
		return -EINVAL;
	if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
		return -EINVAL;
	if (layer_start == layer_end)
		return 0;
	if (!active_lora_by_key_.empty()) {
		int rc = ensure_lora_tmp_buf(n_tokens);
		if (rc != 0)
			return rc;
	}

	@autoreleasepool {
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return -ENOMEM;
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		for (uint32_t l = layer_start; l < layer_end; l++)
			encode_bidir_layer(enc, layers_[l - layer_start_], l, n_tokens);

		[enc endEncoding];
		commit_cb(cb);
	}
	h_nextn_tokens_ = 0u;
	return 0;
}

} /* namespace cinder::metal_internal */
