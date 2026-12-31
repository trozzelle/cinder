/*
 * Cinder: backend/metal/metal_ffn.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "core/model_config.h"

namespace cinder::metal_internal
{

void MetalBackend::encode_pre_ffn_norm(id<MTLComputeCommandEncoder> enc,
                                       const MetalLayerWeights &lw, uint32_t n_tokens) const
{
	if (cfg_.parallel_attn_ffn)
		return;
	/* Nemotron-H FFN-only blocks reuse the single pre-norm already in x_norm_buf_; mixer blocks have no FFN. */
	if (cfg_.single_sublayer_blocks)
		return;
	if (lw.hc_ffn.valid) {
		encode_mhc_pre_mix(enc, hidden_buf_, 0u, lw.hc_ffn, n_tokens, x_norm_buf_,
		                   mhc_inject_buf_);
	} else if (lw.glm5_hc_ffn.valid) {
		encode_glm5_mhc_pre(enc, lw.glm5_hc_ffn, lw.ffn_norm_w, n_tokens);
	} else if (cfg_.use_layer_norm) {
		encode_layernorm(enc, hidden_buf_, lw.ffn_norm_w, lw.ffn_norm_b, x_norm_buf_,
		                 n_tokens, cfg_.d_model);
	} else {
		encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_, n_tokens,
		               cfg_.d_model, cfg_.rms_eps);
	}
}

void MetalBackend::encode_post_ffn_residual(id<MTLComputeCommandEncoder> enc,
                                            const MetalLayerWeights &lw, uint32_t n_tokens,
                                            id<MTLBuffer> ffn_out) const
{
	if (lw.hc_ffn.valid)
		encode_mhc_post_combine(enc, hidden_buf_, ffn_out, mhc_inject_buf_, n_tokens);
	else if (lw.glm5_hc_ffn.valid)
		encode_glm5_mhc_post(enc, ffn_out, n_tokens);
	else {
		if (lw.ffn_post_norm_w != nil)
			encode_rmsnorm(enc, ffn_out, 0u, lw.ffn_post_norm_w, ffn_out, n_tokens,
			               cfg_.d_model, cfg_.rms_eps);
		encode_block_residual(enc, hidden_buf_, ffn_out, n_tokens * cfg_.d_model);
	}
}

void MetalBackend::encode_dense_swiglu_body(id<MTLComputeCommandEncoder> enc,
                                            const MetalLayerWeights &lw, uint32_t n_tokens,
                                            id<MTLBuffer> out_buf, id<MTLBuffer> ffn_in) const
{
	id<MTLBuffer> x_in = (ffn_in != nil) ? ffn_in : x_norm_buf_;
	if (!lw.has_ffn_gate_up && !lw.ffn_gate.valid()) {
		/* 2-matrix non-gated FFN (Nemotron-H): up -> ReLU^2 -> down */
		const uint32_t n_up = n_tokens * lw.ffn_up.R;
		encode_matmul(enc, x_in, n_tokens, lw.ffn_up, lw.ffn_up_bias, ffn_up_buf_);
		ElemParams ep{n_up};
		[enc setComputePipelineState:pso_relu2_];
		[enc setBuffer:ffn_up_buf_ offset:0 atIndex:0];
		[enc setBytes:&ep length:sizeof(ep) atIndex:1];
		dispatch_1d(enc, pso_relu2_, n_up);
		encode_matmul(enc, ffn_up_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias, out_buf);
		return;
	}
	if (lw.has_ffn_gate_up) {
		const uint32_t d_ff = lw.ffn_down.K;
		const uint32_t n_ff = n_tokens * d_ff;

		encode_matmul(enc, x_in, n_tokens, lw.ffn_gate_up, lw.ffn_gate_up_bias,
		              fused_gate_up_buf_);

		if (cfg_.ffn_act != FfnActivation::GeGluTanh &&
		    cfg_.ffn_act != FfnActivation::GeGluExact && cfg_.is_glm5() &&
		    cfg_.swiglu_limit > 0.0f) {
			SwigluLimitParams sp{};
			sp.count = n_ff;
			sp.limit = cfg_.swiglu_limit;
			sp.d_ff = d_ff;
			sp.fused = 1u;
			[enc setComputePipelineState:pso_swiglu_limit_];
			[enc setBuffer:fused_gate_up_buf_ offset:0 atIndex:0];
			[enc setBuffer:dummy_buf_ offset:0 atIndex:1];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&sp length:sizeof(sp) atIndex:3];
			dispatch_1d(enc, pso_swiglu_limit_, n_ff);
		} else {
			MetalGeGluParams gp{};
			gp.n_rows = n_tokens;
			gp.d_ff = d_ff;
			gp.mode = (cfg_.ffn_act == FfnActivation::GeGluExact)
			                  ? 0u
			                  : ((cfg_.ffn_act == FfnActivation::GeGluTanh) ? 1u : 2u);
			gp.fused = 1u;
			[enc setComputePipelineState:pso_geglu_];
			[enc setBuffer:fused_gate_up_buf_ offset:0 atIndex:0];
			[enc setBuffer:dummy_buf_ offset:0 atIndex:1];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&gp length:sizeof(gp) atIndex:3];
			dispatch_1d(enc, pso_geglu_, n_ff);
		}

		encode_matmul(enc, ffn_gate_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias, out_buf);
		return;
	}

	const uint32_t d_ff = lw.ffn_gate.R;
	const uint32_t n_ff = n_tokens * d_ff;

	encode_matmul(enc, x_in, n_tokens, lw.ffn_gate, lw.ffn_gate_bias, ffn_gate_buf_);
	encode_matmul(enc, x_in, n_tokens, lw.ffn_up, lw.ffn_up_bias, ffn_up_buf_);

	if (cfg_.is_glm5() && cfg_.swiglu_limit > 0.0f) {
		SwigluLimitParams sp{};
		sp.count = n_ff;
		sp.limit = cfg_.swiglu_limit;
		[enc setComputePipelineState:pso_swiglu_limit_];
		[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
		[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
		[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
		[enc setBytes:&sp length:sizeof(sp) atIndex:3];
		dispatch_1d(enc, pso_swiglu_limit_, n_ff);
	} else if (cfg_.ffn_act == FfnActivation::GeGluTanh &&
	           std::isfinite(lw.ffn_sparsity_std_mul)) {
		GaussianTopkGegluParams gp{n_tokens, d_ff, lw.ffn_sparsity_std_mul, 0u};
		[enc setComputePipelineState:pso_gaussian_geglu_];
		[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
		[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
		[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
		[enc setBytes:&gp length:sizeof(gp) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
			threadsPerThreadgroup:
				MTLSizeMake(std::min<NSUInteger>(
						    (d_ff <= 128u) ? 128u : 256u,
						    [pso_gaussian_geglu_
							    maxTotalThreadsPerThreadgroup]),
		                            1u, 1u)];
	} else {
		ElemParams ep{n_ff};
		id<MTLComputePipelineState> act_pso =
			(cfg_.ffn_act == FfnActivation::GeGluTanh) ? pso_geglu_mul_ : pso_swiglu_;
		[enc setComputePipelineState:act_pso];
		[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
		[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
		[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
		[enc setBytes:&ep length:sizeof(ep) atIndex:3];
		dispatch_1d(enc, act_pso, n_ff);
	}

	encode_matmul(enc, ffn_gate_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias, out_buf);
}

void MetalBackend::encode_matmul_split_pair(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                            uint32_t n_tokens, const MetalWeight &w, uint32_t a_dim,
                                            uint32_t b_dim, id<MTLBuffer> out_a,
                                            id<MTLBuffer> out_b) const
{
	encode_matmul(enc, x, n_tokens, w, nil, fused_pair_buf_);
	SplitPairParams spp{n_tokens, a_dim, b_dim, 0u};
	[enc setComputePipelineState:pso_split_pair_];
	[enc setBuffer:fused_pair_buf_ offset:0 atIndex:0];
	[enc setBuffer:out_a offset:0 atIndex:1];
	[enc setBuffer:out_b offset:0 atIndex:2];
	[enc setBytes:&spp length:sizeof(spp) atIndex:3];
	dispatch_1d(enc, pso_split_pair_, n_tokens * (a_dim + b_dim));
}

void MetalBackend::encode_shared_expert_add(id<MTLComputeCommandEncoder> enc,
                                            const MetalLayerWeights &lw, uint32_t n_tokens,
                                            id<MTLBuffer> moe_out_buf) const
{
	const uint32_t d_sh = lw.shared_non_gated
	                              ? lw.ffn_up_shexp.R
	                              : (lw.has_fused_shexp_gu ? (lw.ffn_gate_up_shexp.R / 2u)
	                                                       : lw.ffn_gate_shexp.R);
	const uint32_t n_sh = n_tokens * d_sh;

	if (lw.shared_non_gated) {
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_up_shexp, nil, shexp_gate_buf_);
		ElemParams ep{n_sh};
		[enc setComputePipelineState:pso_relu2_];
		[enc setBuffer:shexp_gate_buf_ offset:0 atIndex:0];
		[enc setBytes:&ep length:sizeof(ep) atIndex:1];
		dispatch_1d(enc, pso_relu2_, n_sh);
	} else if (lw.has_fused_shexp_gu) {
		encode_matmul_split_pair(enc, x_norm_buf_, n_tokens, lw.ffn_gate_up_shexp, d_sh,
		                         d_sh, shexp_gate_buf_, shexp_up_buf_);
	} else {
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_gate_shexp, nil, shexp_gate_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_up_shexp, nil, shexp_up_buf_);
	}
	if (lw.shared_non_gated) {
		/* activation applied above */
	} else if (cfg_.uses_mla() && cfg_.swiglu_limit > 0.0f) {
		SwigluLimitParams sp{};
		sp.count = n_sh;
		sp.limit = cfg_.swiglu_limit;
		[enc setComputePipelineState:pso_swiglu_limit_];
		[enc setBuffer:shexp_gate_buf_ offset:0 atIndex:0];
		[enc setBuffer:shexp_up_buf_ offset:0 atIndex:1];
		[enc setBuffer:shexp_gate_buf_ offset:0 atIndex:2];
		[enc setBytes:&sp length:sizeof(sp) atIndex:3];
		dispatch_1d(enc, pso_swiglu_limit_, n_sh);
	} else {
		ElemParams ep{n_sh};
		[enc setComputePipelineState:pso_swiglu_];
		[enc setBuffer:shexp_gate_buf_ offset:0 atIndex:0];
		[enc setBuffer:shexp_up_buf_ offset:0 atIndex:1];
		[enc setBuffer:shexp_gate_buf_ offset:0 atIndex:2];
		[enc setBytes:&ep length:sizeof(ep) atIndex:3];
		dispatch_1d(enc, pso_swiglu_, n_sh);
	}
	encode_matmul(enc, shexp_gate_buf_, n_tokens, lw.ffn_down_shexp, nil, shexp_out_buf_);

	SharedExpGateParams gp{};
	gp.n_tokens = n_tokens;
	gp.d_model = cfg_.d_model;
	gp.has_gate = (lw.ffn_gate_inp_shexp != nil) ? 1u : 0u;

	[enc setComputePipelineState:pso_shexp_gate_add_];
	[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
	[enc setBuffer:(lw.ffn_gate_inp_shexp != nil ? lw.ffn_gate_inp_shexp : dummy_buf_)
		 offset:0
		atIndex:1];
	[enc setBuffer:shexp_out_buf_ offset:0 atIndex:2];
	[enc setBuffer:moe_out_buf offset:0 atIndex:3];
	[enc setBytes:&gp length:sizeof(gp) atIndex:4];
	[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

} /* namespace cinder::metal_internal */
