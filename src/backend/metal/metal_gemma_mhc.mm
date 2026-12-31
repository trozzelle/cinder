/*
 * Cinder: backend/metal/metal_gemma_mhc.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

void MetalBackend::encode_mhc_pre_mix(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> res_hc,
                                      uint32_t x_elem_offset, const MetalMhcWeights &hc,
                                      uint32_t n_tokens, id<MTLBuffer> mixed_out,
                                      id<MTLBuffer> inject_out) const
{
	/* 1. Per-stream RMSNorm -> mhc_xn_buf_ [n_tokens, hc_mult, d_model] */
	{
		MhcRmsNormParams np{};
		np.n_tokens = n_tokens;
		np.hc_mult = cfg_.hc_mult;
		np.d_model = cfg_.d_model;
		np.eps = cfg_.rms_eps;
		np.x_elem_offset = x_elem_offset;

		[enc setComputePipelineState:pso_mhc_rmsnorm_];
		[enc setBuffer:res_hc offset:0 atIndex:0];
		[enc setBuffer:hc.norm_w offset:0 atIndex:1];
		[enc setBuffer:mhc_xn_buf_ offset:0 atIndex:2];
		[enc setBytes:&np length:sizeof(np) atIndex:3];
		const NSUInteger tg = (cfg_.d_model <= 128u) ? 128u : 256u;
		[enc dispatchThreadgroups:MTLSizeMake(n_tokens * cfg_.hc_mult, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	/* 2. Low-rank down (+ optional inject) projection -> scale 1/hc -> SiLU */
	if (hc.is_fused) {
		encode_matmul(enc, mhc_xn_buf_, n_tokens, hc.down_inject, nil, mhc_di_buf_);
		MhcScaleSiluParams sp{};
		sp.n_tokens = n_tokens;
		sp.low_rank = hc.low_rank;
		sp.hc_mult = cfg_.hc_mult;
		sp.is_fused = 1u;
		sp.has_inject = (inject_out != nil) ? 1u : 0u;

		[enc setComputePipelineState:pso_mhc_split_silu_];
		[enc setBuffer:mhc_di_buf_ offset:0 atIndex:0];
		[enc setBuffer:mhc_lo_buf_ offset:0 atIndex:1];
		[enc setBuffer:(inject_out != nil ? inject_out : mhc_inject_buf_)
			 offset:0
			atIndex:2];
		[enc setBytes:&sp length:sizeof(sp) atIndex:3];
		dispatch_1d(enc, pso_mhc_split_silu_, n_tokens * (hc.low_rank + cfg_.hc_mult));
	} else {
		encode_matmul(enc, mhc_xn_buf_, n_tokens, hc.down, nil, mhc_lo_buf_);
		const bool has_inj = (inject_out != nil && hc.inject.valid());
		if (has_inj)
			encode_matmul(enc, mhc_xn_buf_, n_tokens, hc.inject, nil, inject_out);

		MhcScaleSiluParams sp{};
		sp.n_tokens = n_tokens;
		sp.low_rank = hc.low_rank;
		sp.hc_mult = cfg_.hc_mult;
		sp.is_fused = 0u;
		sp.has_inject = has_inj ? 1u : 0u;

		[enc setComputePipelineState:pso_mhc_split_silu_];
		[enc setBuffer:dummy_buf_ offset:0 atIndex:0];
		[enc setBuffer:mhc_lo_buf_ offset:0 atIndex:1];
		[enc setBuffer:(has_inj ? inject_out : dummy_buf_) offset:0 atIndex:2];
		[enc setBytes:&sp length:sizeof(sp) atIndex:3];
		dispatch_1d(enc, pso_mhc_split_silu_,
		            n_tokens * (hc.low_rank + (has_inj ? cfg_.hc_mult : 0u)));
	}

	/* 3. Up projection -> mhc_gate_buf_ [n_tokens, hc_mult, d_model] */
	encode_matmul(enc, mhc_lo_buf_, n_tokens, hc.up, nil, mhc_gate_buf_);

	/* 4. Gated stream mix -> mixed_out [n_tokens, d_model] */
	{
		MhcMixGatedParams mp{n_tokens, cfg_.hc_mult, cfg_.d_model};
		[enc setComputePipelineState:pso_mhc_mix_gated_];
		[enc setBuffer:mhc_xn_buf_ offset:0 atIndex:0];
		[enc setBuffer:mhc_gate_buf_ offset:0 atIndex:1];
		[enc setBuffer:mixed_out offset:0 atIndex:2];
		[enc setBytes:&mp length:sizeof(mp) atIndex:3];
		dispatch_1d(enc, pso_mhc_mix_gated_, n_tokens * cfg_.d_model);
	}
}

void MetalBackend::encode_mhc_post_combine(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> res_hc,
                                           id<MTLBuffer> block_out, id<MTLBuffer> inject,
                                           uint32_t n_tokens) const
{
	MhcCombineParams cp{n_tokens, cfg_.hc_mult, cfg_.d_model};
	[enc setComputePipelineState:pso_mhc_combine_];
	[enc setBuffer:res_hc offset:0 atIndex:0];
	[enc setBuffer:block_out offset:0 atIndex:1];
	[enc setBuffer:inject offset:0 atIndex:2];
	[enc setBytes:&cp length:sizeof(cp) atIndex:3];
	dispatch_1d(enc, pso_mhc_combine_, n_tokens * cfg_.residual_dim());
}

/*
 * GLM-5.3 generalized mHC pre-mix of one sub-layer site: the branch input x_norm_buf_ [n][d_model] (stream collapse by the
 * pre gates, then the layer's RMSNorm) and the post / comb record in glm5_inject_buf_ for the matching post-mix.
 */
void MetalBackend::encode_glm5_mhc_pre(id<MTLComputeCommandEncoder> enc, const MetalGlm5Hc &hc,
                                       id<MTLBuffer> norm_w, uint32_t n_tokens) const
{
	Glm5MhcPreParams p{};
	p.n_tokens = n_tokens;
	p.hc = cfg_.hc_mult;
	p.dim = cfg_.d_model;
	p.sinkhorn_iters = cfg_.glm5.sinkhorn_iters;
	p.eps = cfg_.glm5.hc_eps;
	p.rms_eps = cfg_.rms_eps;
	p.scale_pre = hc.scale[0];
	p.scale_post = hc.scale[1];
	p.scale_comb = hc.scale[2];
	[enc setComputePipelineState:pso_glm5_mhc_pre_];
	[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
	[enc setBuffer:hc.fn offset:0 atIndex:1];
	[enc setBuffer:hc.base offset:0 atIndex:2];
	[enc setBuffer:norm_w offset:0 atIndex:3];
	[enc setBuffer:x_norm_buf_ offset:0 atIndex:4];
	[enc setBuffer:glm5_inject_buf_ offset:0 atIndex:5];
	[enc setBytes:&p length:sizeof(p) atIndex:6];
	[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

/* hidden[t][s] = post[s] * branch[t] + sum_j comb[j][s] * hidden[t][j], in place, from the record of the matching pre-mix. */
void MetalBackend::encode_glm5_mhc_post(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> branch,
                                        uint32_t n_tokens) const
{
	Glm5MhcPostParams p{};
	p.n_tokens = n_tokens;
	p.hc = cfg_.hc_mult;
	p.dim = cfg_.d_model;
	[enc setComputePipelineState:pso_glm5_mhc_post_];
	[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
	[enc setBuffer:branch offset:0 atIndex:1];
	[enc setBuffer:glm5_inject_buf_ offset:0 atIndex:2];
	[enc setBytes:&p length:sizeof(p) atIndex:3];
	dispatch_1d(enc, pso_glm5_mhc_post_, n_tokens * cfg_.d_model);
}

/* GLM-5.3 output head: the mean of the hc streams of n_rows rows starting at stream row x_row, RMS-normalized into out. */
void MetalBackend::encode_glm5_head_norm(id<MTLComputeCommandEncoder> enc, uint32_t x_row,
                                         uint32_t n_rows, id<MTLBuffer> out) const
{
	MhcBroadcastParams mp{n_rows, cfg_.hc_mult, cfg_.d_model};
	[enc setComputePipelineState:pso_mhc_mean_collapse_];
	[enc setBuffer:hidden_buf_
		 offset:static_cast<NSUInteger>(x_row) * cfg_.residual_dim() * sizeof(float)
		atIndex:0];
	[enc setBuffer:out offset:0 atIndex:1];
	[enc setBytes:&mp length:sizeof(mp) atIndex:2];
	dispatch_1d(enc, pso_mhc_mean_collapse_, n_rows * cfg_.d_model);
	encode_rmsnorm(enc, out, 0u, output_norm_w_, out, n_rows, cfg_.d_model, cfg_.rms_eps);
}

void MetalBackend::encode_gemma4_ple_layer(id<MTLComputeCommandEncoder> enc, uint32_t local_idx,
                                           const MetalLayerWeights &lw,
                                           const SlotBatchSpec &spec) const
{
	if (scope_ple_all_disabled(spec))
		return;
	if (!lw.has_gemma4_ple || gemma4_ple_cur_buf_ == nil || gemma4_ple_gate_buf_ == nil) {
		pending_error_ = true;
		return;
	}
	const uint32_t n_tokens = spec.n_tokens;
	const uint32_t d = cfg_.d_model;
	const uint32_t ple_d = cfg_.gemma4_ple_dim;
	const NSUInteger layer_byte_off =
		static_cast<NSUInteger>(local_idx) * scratch_tokens_ * ple_d * sizeof(float);
	bool has_disabled_item = false;
	if (spec.is_batched()) {
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (scope_disable_lookup_item(t)) {
				has_disabled_item = true;
				break;
			}
		}
	}
	if (!has_disabled_item) {
		encode_matmul(enc, hidden_buf_, n_tokens, lw.gemma4_ple_inp_gate, nil,
		              gemma4_ple_gate_buf_);
		ElemParams ep{n_tokens * ple_d};
		[enc setComputePipelineState:pso_geglu_mul_];
		[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:0];
		[enc setBuffer:gemma4_ple_cur_buf_ offset:layer_byte_off atIndex:1];
		[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:2];
		[enc setBytes:&ep length:sizeof(ep) atIndex:3];
		dispatch_1d(enc, pso_geglu_mul_, n_tokens * ple_d);
		encode_matmul(enc, gemma4_ple_gate_buf_, n_tokens, lw.gemma4_ple_proj, nil,
		              proj_buf_);
		encode_rmsnorm(enc, proj_buf_, 0u, lw.gemma4_ple_post_norm_w, proj_buf_, n_tokens,
		               d, cfg_.rms_eps);
		encode_add_residual(enc, hidden_buf_, proj_buf_, n_tokens * d);
		return;
	}
	for (uint32_t t = 0u; t < n_tokens; t++) {
		if (scope_disable_lookup_item(t))
			continue;
		const size_t h_off = static_cast<size_t>(t) * d * sizeof(float);
		const NSUInteger cur_off =
			layer_byte_off + static_cast<NSUInteger>(t) * ple_d * sizeof(float);
		encode_matmul(enc, hidden_buf_, 1u, lw.gemma4_ple_inp_gate, nil,
		              gemma4_ple_gate_buf_, h_off);
		ElemParams ep{ple_d};
		[enc setComputePipelineState:pso_geglu_mul_];
		[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:0];
		[enc setBuffer:gemma4_ple_cur_buf_ offset:cur_off atIndex:1];
		[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:2];
		[enc setBytes:&ep length:sizeof(ep) atIndex:3];
		dispatch_1d(enc, pso_geglu_mul_, ple_d);
		encode_matmul(enc, gemma4_ple_gate_buf_, 1u, lw.gemma4_ple_proj, nil, proj_buf_);
		encode_rmsnorm(enc, proj_buf_, 0u, lw.gemma4_ple_post_norm_w, proj_buf_, 1u, d,
		               cfg_.rms_eps);
		encode_add_residual(enc, hidden_buf_, proj_buf_, d, static_cast<NSUInteger>(h_off));
	}
}

/* dst[row(t) * dst_stride + dst_off + i] = src[t * src_stride + src_off + i] (row(t) = rows[t] when `rows` is set). */
void MetalBackend::encode_altup_copy(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
                                     NSUInteger src_byte_off, id<MTLBuffer> dst,
                                     NSUInteger dst_byte_off, uint32_t n_tokens,
                                     uint32_t src_stride, uint32_t src_off, uint32_t dst_stride,
                                     uint32_t dst_off, id<MTLBuffer> rows) const
{
	if (n_tokens == 0u)
		return;
	AltUpCopyParams cp{n_tokens, cfg_.d_model,          src_stride, src_off, dst_stride,
	                   dst_off,  rows != nil ? 1u : 0u, 0u};
	[enc setComputePipelineState:pso_altup_extract_];
	[enc setBuffer:src offset:src_byte_off atIndex:0];
	[enc setBuffer:dst offset:dst_byte_off atIndex:1];
	[enc setBuffer:(rows != nil ? rows : dummy_buf_) offset:0 atIndex:2];
	[enc setBytes:&cp length:sizeof(cp) atIndex:3];
	dispatch_1d(enc, pso_altup_extract_, n_tokens * cfg_.d_model);
}

/* dst (+)= proj * sqrt(mean(ref^2)) / sqrt(max(mean(proj^2), 1e-5)) per token. */
void MetalBackend::encode_altup_mag_norm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> ref,
                                         NSUInteger ref_byte_off, uint32_t ref_stride,
                                         id<MTLBuffer> proj, id<MTLBuffer> dst,
                                         NSUInteger dst_byte_off, uint32_t dst_stride,
                                         uint32_t dst_off, bool accumulate, uint32_t n_tokens,
                                         id<MTLBuffer> rows) const
{
	if (n_tokens == 0u)
		return;
	AltUpMagNormParams mp{n_tokens,
	                      cfg_.d_model,
	                      ref_stride,
	                      dst_stride,
	                      dst_off,
	                      accumulate ? 1u : 0u,
	                      rows != nil ? 1u : 0u,
	                      0u};
	[enc setComputePipelineState:pso_altup_mag_norm_];
	[enc setBuffer:ref offset:ref_byte_off atIndex:0];
	[enc setBuffer:proj offset:0 atIndex:1];
	[enc setBuffer:dst offset:dst_byte_off atIndex:2];
	[enc setBuffer:(rows != nil ? rows : dummy_buf_) offset:0 atIndex:3];
	[enc setBytes:&mp length:sizeof(mp) atIndex:4];
	[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(
							  (cfg_.d_model <= 128u) ? 128u : 256u,
							  [pso_altup_mag_norm_
								  maxTotalThreadsPerThreadgroup]),
	                                          1u, 1u)];
}

/*
 * Input expansion: h0 [n, d] becomes stream 0 of hidden_buf_ rows (row(t) = rows[t] when `rows` is set) and
 * streams 1..p-1 are magnitude-matched altup_proj[s - 1] projections of h0.
 */
void MetalBackend::encode_altup_expand(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h0,
                                       uint32_t n, id<MTLBuffer> rows) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t np = cfg_.altup_num_inputs;
	const uint32_t res = np * d;
	if (altup_proj_.size() != np - 1u || proj_buf_ == nil) {
		pending_error_ = true;
		return;
	}
	encode_altup_copy(enc, h0, 0u, hidden_buf_, 0u, n, d, 0u, res, 0u, rows);
	for (uint32_t k = 1u; k < np; k++) {
		encode_matmul(enc, h0, n, altup_proj_[k - 1u], nil, proj_buf_);
		encode_altup_mag_norm(enc, h0, 0u, d, proj_buf_, hidden_buf_, 0u, res, k * d, false,
		                      n, rows);
	}
}

/*
 * Output unembed: out [n, d] = (src[0] + sum_s magnitude_matched(altup_unembd_proj[s - 1] @ src[s])) / p,
 * with `src` holding n contiguous [p * d] rows starting at `src_byte_off`.
 */
void MetalBackend::encode_altup_collapse(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
                                         NSUInteger src_byte_off, uint32_t n,
                                         id<MTLBuffer> out) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t np = cfg_.altup_num_inputs;
	const uint32_t res = np * d;
	if (altup_unembd_proj_.size() != np - 1u || laurel_out_buf_ == nil || proj_buf_ == nil) {
		pending_error_ = true;
		return;
	}
	encode_altup_copy(enc, src, src_byte_off, out, 0u, n, res, 0u, d, 0u);
	for (uint32_t k = 1u; k < np; k++) {
		encode_altup_copy(enc, src, src_byte_off, laurel_out_buf_, 0u, n, res, k * d, d,
		                  0u);
		encode_matmul(enc, laurel_out_buf_, n, altup_unembd_proj_[k - 1u], nil, proj_buf_);
		encode_altup_mag_norm(enc, src, src_byte_off, res, proj_buf_, out, 0u, d, 0u, true,
		                      n);
	}
	encode_vec_scale(enc, out, n * d, 1.0f / static_cast<float>(np));
}

/* Final hidden -> x_norm_buf_ for AltUp trunks: unembed the p streams, then the output RMSNorm. */
void MetalBackend::encode_altup_unembed_norm(id<MTLComputeCommandEncoder> enc, uint32_t first_t,
                                             uint32_t out_tokens) const
{
	const NSUInteger off =
		static_cast<NSUInteger>(first_t) * cfg_.residual_dim() * sizeof(float);
	encode_altup_collapse(enc, hidden_buf_, off, out_tokens, altup_active_buf_);
	encode_rmsnorm(enc, altup_active_buf_, 0u, output_norm_w_, x_norm_buf_, out_tokens,
	               cfg_.d_model, cfg_.rms_eps);
}

/* modalities pre-tanh: routed = router(rmsnorm(x, router_norm) * (1 / d)) -> altup_routed_buf_ */
void MetalBackend::encode_altup_route(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
                                      id<MTLBuffer> x, uint32_t n) const
{
	const uint32_t d = cfg_.d_model;
	encode_rmsnorm(enc, x, 0u, lw.altup_router_norm_w, x_norm_buf_, n, d, cfg_.rms_eps);
	encode_vec_scale(enc, x_norm_buf_, n * d, 1.0f / static_cast<float>(d));
	encode_matmul(enc, x_norm_buf_, n, lw.altup_router, nil, altup_routed_buf_);
}

void MetalBackend::encode_gemma3n_layer(id<MTLComputeCommandEncoder> enc,
                                        const MetalLayerWeights &lw, MetalLayerState &st,
                                        uint32_t local_idx, const SlotBatchSpec &spec,
                                        bool skip_ple) const
{
	if (altup_pred_buf_ == nil || altup_active_buf_ == nil || altup_routed_buf_ == nil ||
	    laurel_out_buf_ == nil || (lw.has_laurel && laurel_mid_buf_ == nil) ||
	    lw.altup_predict_coef == nil || lw.altup_correct_coef == nil ||
	    lw.altup_router_norm_w == nil) {
		pending_error_ = true;
		return;
	}
	const uint32_t n = spec.n_tokens;
	const uint32_t d = cfg_.d_model;
	const uint32_t np = cfg_.altup_num_inputs;
	const uint32_t act = cfg_.altup_active_idx;
	const uint32_t res = np * d;
	const NSUInteger tg_d = (d <= 128u) ? 128u : 256u;

	/* 1. AltUp predict */
	encode_altup_copy(enc, hidden_buf_, 0u, altup_active_buf_, 0u, n, res, act * d, d, 0u);
	encode_altup_route(enc, lw, altup_active_buf_, n);
	{
		AltUpPredictParams pp{n, d, np, act};
		[enc setComputePipelineState:pso_altup_predict_];
		[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
		[enc setBuffer:altup_routed_buf_ offset:0 atIndex:1];
		[enc setBuffer:lw.altup_predict_coef offset:0 atIndex:2];
		[enc setBuffer:altup_pred_buf_ offset:0 atIndex:3];
		[enc setBuffer:altup_active_buf_ offset:0 atIndex:4];
		[enc setBytes:&pp length:sizeof(pp) atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
			threadsPerThreadgroup:
				MTLSizeMake(
					std::min<NSUInteger>(
						tg_d,
						[pso_altup_predict_ maxTotalThreadsPerThreadgroup]),
					1u, 1u)];
	}

	/* 2. Input RMSNorm of the active prediction + Laurel branch */
	encode_rmsnorm(enc, altup_active_buf_, 0u, lw.attn_norm_w, x_norm_buf_, n, d, cfg_.rms_eps);
	if (lw.has_laurel) {
		encode_matmul(enc, x_norm_buf_, n, lw.laurel_l, nil, laurel_mid_buf_);
		encode_matmul(enc, laurel_mid_buf_, n, lw.laurel_r, nil, laurel_out_buf_);
		encode_rmsnorm(enc, laurel_out_buf_, 0u, lw.laurel_post_norm_w, laurel_out_buf_, n,
		               d, cfg_.rms_eps);
		encode_add_residual(enc, laurel_out_buf_, x_norm_buf_, n * d);
	}

	/* 3. Self-attention (own or shared KV) -> proj_buf_, post-norm, Laurel combine */
	encode_full_attention_impl(enc, lw, st, spec, x_norm_buf_);
	if (lw.attn_post_norm_w != nil)
		encode_rmsnorm(enc, proj_buf_, 0u, lw.attn_post_norm_w, proj_buf_, n, d,
		               cfg_.rms_eps);
	if (lw.has_laurel) {
		LaurelCombineParams lp{n * d, 1.0f / std::sqrt(2.0f), 0u, 0u};
		[enc setComputePipelineState:pso_laurel_combine_];
		[enc setBuffer:altup_active_buf_ offset:0 atIndex:0];
		[enc setBuffer:proj_buf_ offset:0 atIndex:1];
		[enc setBuffer:laurel_out_buf_ offset:0 atIndex:2];
		[enc setBuffer:laurel_out_buf_ offset:0 atIndex:3];
		[enc setBytes:&lp length:sizeof(lp) atIndex:4];
		dispatch_1d(enc, pso_laurel_combine_, n * d);
	} else {
		encode_copy_f32(enc, altup_active_buf_, laurel_out_buf_, n * d);
		encode_add_residual(enc, laurel_out_buf_, proj_buf_, n * d);
	}

	/* 4. MLP (Gaussian Top-K on sparse layers) on attn_laurel; activated = attn_laurel + ffn_out */
	encode_rmsnorm(enc, laurel_out_buf_, 0u, lw.ffn_norm_w, x_norm_buf_, n, d, cfg_.rms_eps);
	encode_dense_swiglu_body(enc, lw, n, proj_buf_);
	if (lw.ffn_post_norm_w != nil)
		encode_rmsnorm(enc, proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n, d,
		               cfg_.rms_eps);
	encode_add_residual(enc, laurel_out_buf_, proj_buf_, n * d);

	/* 5. AltUp correct -> hidden_buf_, first_pred -> altup_active_buf_ */
	encode_altup_route(enc, lw, laurel_out_buf_, n);
	{
		AltUpCorrectParams cp{n,  d,  np, act, lw.altup_correct_scale != nil ? 1u : 0u,
		                      0u, 0u, 0u};
		[enc setComputePipelineState:pso_altup_correct_];
		[enc setBuffer:altup_pred_buf_ offset:0 atIndex:0];
		[enc setBuffer:laurel_out_buf_ offset:0 atIndex:1];
		[enc setBuffer:altup_routed_buf_ offset:0 atIndex:2];
		[enc setBuffer:lw.altup_correct_coef offset:0 atIndex:3];
		[enc setBuffer:(lw.altup_correct_scale != nil ? lw.altup_correct_scale : dummy_buf_)
			 offset:0
			atIndex:4];
		[enc setBuffer:hidden_buf_ offset:0 atIndex:5];
		[enc setBuffer:altup_active_buf_ offset:0 atIndex:6];
		[enc setBytes:&cp length:sizeof(cp) atIndex:7];
		[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
			threadsPerThreadgroup:
				MTLSizeMake(
					std::min<NSUInteger>(
						tg_d,
						[pso_altup_correct_ maxTotalThreadsPerThreadgroup]),
					1u, 1u)];
	}

	/* 6. Stateless token PLE injected into the inactive streams 1..p-1 */
	if (!lw.has_gemma4_ple || skip_ple || scope_ple_all_disabled(spec))
		return;
	if (gemma4_ple_cur_buf_ == nil || gemma4_ple_gate_buf_ == nil) {
		pending_error_ = true;
		return;
	}
	const uint32_t ple_d = cfg_.gemma4_ple_dim;
	const NSUInteger layer_byte_off =
		static_cast<NSUInteger>(local_idx) * scratch_tokens_ * ple_d * sizeof(float);
	bool has_mask = false;
	if (spec.is_batched()) {
		for (uint32_t t = 0u; t < n; t++) {
			if (scope_disable_lookup_item(t)) {
				has_mask = true;
				break;
			}
		}
	}
	std::vector<uint32_t> mask;
	if (has_mask) {
		/* Metal setBytes inline limit is 4 KiB. */
		if (n * sizeof(uint32_t) > 4096u) {
			pending_error_ = true;
			return;
		}
		mask.assign(n, 1u);
		for (uint32_t t = 0u; t < n; t++)
			mask[t] = scope_disable_lookup_item(t) ? 0u : 1u;
	}
	encode_matmul(enc, altup_active_buf_, n, lw.gemma4_ple_inp_gate, nil, gemma4_ple_gate_buf_);
	{
		ElemParams ep{n * ple_d};
		[enc setComputePipelineState:pso_geglu_mul_];
		[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:0];
		[enc setBuffer:gemma4_ple_cur_buf_ offset:layer_byte_off atIndex:1];
		[enc setBuffer:gemma4_ple_gate_buf_ offset:0 atIndex:2];
		[enc setBytes:&ep length:sizeof(ep) atIndex:3];
		dispatch_1d(enc, pso_geglu_mul_, n * ple_d);
	}
	encode_matmul(enc, gemma4_ple_gate_buf_, n, lw.gemma4_ple_proj, nil, proj_buf_);
	encode_rmsnorm(enc, proj_buf_, 0u, lw.gemma4_ple_post_norm_w, proj_buf_, n, d,
	               cfg_.rms_eps);
	{
		AltUpPleAddParams ap{n, d, np, has_mask ? 1u : 0u};
		[enc setComputePipelineState:pso_altup_ple_add_];
		[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
		[enc setBuffer:proj_buf_ offset:0 atIndex:1];
		if (has_mask)
			[enc setBytes:mask.data() length:mask.size() * sizeof(uint32_t) atIndex:2];
		else
			[enc setBuffer:dummy_buf_ offset:0 atIndex:2];
		[enc setBytes:&ap length:sizeof(ap) atIndex:3];
		dispatch_1d(enc, pso_altup_ple_add_, n * (np - 1u) * d);
	}
}

} /* namespace cinder::metal_internal */
