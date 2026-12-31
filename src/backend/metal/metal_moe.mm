/*
 * Cinder: backend/metal/metal_moe.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "base/log.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "core/engine_options.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

void MetalBackend::encode_moe_router_topk(id<MTLComputeCommandEncoder> enc,
                                          const MetalLayerWeights &lw, uint32_t n_tokens) const
{
	MoeRouterParams rp{};
	rp.n_tokens = n_tokens;
	rp.n_experts = cfg_.n_experts;
	rp.top_k = cfg_.n_experts_used;
	rp.norm_weights = (cfg_.moe_router_sigmoid ? cfg_.norm_topk_prob : cfg_.expert_weights_norm)
	                          ? 1u
	                          : 0u;
	rp.weights_scale = cfg_.expert_weights_scale;
	rp.softmax_after_topk = cfg_.moe_softmax_after_topk ? 1u : 0u;
	rp.sigmoid = cfg_.moe_router_sigmoid ? 1u : 0u;
	rp.has_per_expert_scale = (lw.moe_per_expert_scale != nil) ? 1u : 0u;

	[enc setComputePipelineState:pso_moe_router_];
	[enc setBuffer:moe_logits_buf_ offset:0 atIndex:0];
	[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:1];
	[enc setBuffer:moe_exp_weights_buf_ offset:0 atIndex:2];
	[enc setBytes:&rp length:sizeof(rp) atIndex:3];
	[enc setBuffer:(lw.moe_per_expert_scale != nil ? lw.moe_per_expert_scale : dummy_buf_)
		 offset:0
		atIndex:4];
	const size_t tg_bytes =
		align16(static_cast<size_t>(cfg_.n_experts) * (sizeof(float) + sizeof(uint8_t)));
	[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
	[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

/*
 * Router logits + expert selection. DeepSeek-family MLA checkpoints route with moe_router_noaux_tc
 * (sigmoid + score-correction bias or softmax, group-limited top-k); every other architecture keeps
 * the softmax top-k of moe_router_topk.
 */
void MetalBackend::encode_moe_route(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
                                    uint32_t n_tokens) const
{
	id<MTLBuffer> pre_gate_bias = (cfg_.moe_router_bias_pre_gate && lw.moe_router_bias != nil)
	                                      ? lw.moe_router_bias
	                                      : nil;
	if (cfg_.moe_router_rms_scale) {
		if (lw.moe_router_scale == nil) {
			pending_error_ = true;
			return;
		}
		const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(cfg_.d_model));
		encode_rmsnorm(enc, hidden_buf_, 0u, lw.moe_router_scale, x_norm_buf_, n_tokens,
		               cfg_.d_model, cfg_.rms_eps);
		encode_vec_scale(enc, x_norm_buf_, n_tokens * cfg_.d_model, inv_sqrt_d);
	}
	encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_gate_inp, pre_gate_bias, moe_logits_buf_);
	if (!cfg_.uses_noaux_tc_router()) {
		encode_moe_router_topk(enc, lw, n_tokens);
		return;
	}

	MlaRouterParams rp{};
	rp.n_tokens = n_tokens;
	rp.n_experts = cfg_.n_experts;
	rp.top_k = cfg_.n_experts_used;
	rp.n_group = cfg_.n_group;
	rp.topk_group = cfg_.topk_group;
	rp.norm_topk = cfg_.norm_topk_prob ? 1u : 0u;
	rp.sigmoid = cfg_.moe_router_sigmoid ? 1u : 0u;
	rp.has_bias = (lw.moe_router_bias != nil) ? 1u : 0u;
	rp.routed_scale = cfg_.routed_scaling_factor;

	[enc setComputePipelineState:pso_mla_router_];
	[enc setBuffer:moe_logits_buf_ offset:0 atIndex:0];
	[enc setBuffer:(lw.moe_router_bias != nil ? lw.moe_router_bias : dummy_buf_)
		 offset:0
		atIndex:1];
	[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:2];
	[enc setBuffer:moe_exp_weights_buf_ offset:0 atIndex:3];
	[enc setBytes:&rp length:sizeof(rp) atIndex:4];
	const size_t groups = std::max<size_t>(1u, cfg_.n_group);
	const size_t tg_bytes =
		align16((2u * static_cast<size_t>(cfg_.n_experts) + 2u * groups) * sizeof(float));
	[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
	[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

/*
 * Expert-id window the MoE kernels see: [exp_start, exp_end) for a resident layer, or the slot
 * range [0, moe_cache_slots) of a cached layer (router ids are remapped to slot ids per wave).
 */
uint32_t MetalBackend::moe_window_start(const MetalLayerWeights &lw)
{
	return lw.moe_cached ? 0u : lw.exp_start;
}

uint32_t MetalBackend::moe_window_end(const MetalLayerWeights &lw)
{
	return lw.moe_cached ? lw.moe_cache_slots : lw.exp_end;
}

/*
 * Token-grouped MoE prefill: moe_group_tokens (on-chip counting sort of the routed
 * (token, k-slot) pairs by local expert, plus the indirect dispatch records) ->
 * moe_gather_sorted_x -> grouped gate/up SwiGLU GEMM -> grouped down GEMM ->
 * moe_ungroup_weighted_reduce. Everything stays in the current command buffer (no CPU
 * readback, no device atomics). Returns true when `out_buf` was produced by the grouped
 * path; false sends the caller to the per-token kernels (small batches, the Scalar
 * path, more than 512 local experts, formats without grouped kernels, mixed
 * gate/up quantization).
 */
bool MetalBackend::layer_uses_custom_moe_gu(const MetalLayerWeights &lw) const
{
	return (cfg_.ffn_act == FfnActivation::GptOssSwiGlu) ||
	       (cfg_.moe_ffn_act == FfnActivation::GeGluTanh) ||
	       (lw.moe_fused_gate_up && cfg_.moe_gate_up_interleaved) || cfg_.moe_scale_input ||
	       (!cfg_.uses_mla() && cfg_.swiglu_limit > 0.0f) || lw.moe_gate_up_exps_bias != nil ||
	       lw.moe_gate_exps_bias != nil || lw.moe_up_exps_bias != nil;
}

MoeGptOssSwiGluParams MetalBackend::make_moe_swiglu_params(const MetalLayerWeights &lw,
                                                           uint32_t n_rows) const
{
	MoeGptOssSwiGluParams sp{};
	sp.n_rows = n_rows;
	sp.top_k = cfg_.n_experts_used;
	sp.d_ff_exp = cfg_.d_ff_expert;
	sp.exp_start = moe_window_start(lw);
	sp.exp_end = moe_window_end(lw);
	sp.is_fused = lw.moe_fused_gate_up ? 1u : 0u;
	sp.is_interleaved = (lw.moe_fused_gate_up && cfg_.moe_gate_up_interleaved) ? 1u : 0u;
	sp.use_gptoss_act = (cfg_.ffn_act == FfnActivation::GptOssSwiGlu) ? 1u : 0u;
	sp.has_gu_bias = (lw.moe_fused_gate_up && lw.moe_gate_up_exps_bias != nil) ? 1u : 0u;
	sp.has_g_bias = (!lw.moe_fused_gate_up && lw.moe_gate_exps_bias != nil) ? 1u : 0u;
	sp.has_u_bias = (!lw.moe_fused_gate_up && lw.moe_up_exps_bias != nil) ? 1u : 0u;
	sp.scale_input = cfg_.moe_scale_input ? 1u : 0u;
	sp.limit = cfg_.swiglu_limit;
	sp.alpha = cfg_.swiglu_alpha;
	sp.up_bias = cfg_.swiglu_up_bias;
	sp.use_geglu_tanh = (cfg_.moe_ffn_act == FfnActivation::GeGluTanh) ? 1u : 0u;
	return sp;
}

bool MetalBackend::encode_moe_grouped_experts(id<MTLComputeCommandEncoder> enc,
                                              const MetalLayerWeights &lw, uint32_t n_tokens,
                                              id<MTLBuffer> out_buf) const
{
	const MatmulPath path = active_matmul_path();
	const uint32_t n_local = moe_window_end(lw) - moe_window_start(lw);
	const uint32_t top_k = cfg_.n_experts_used;
	const uint32_t d_ff_exp = cfg_.d_ff_expert;
	const uint32_t d_model = cfg_.d_model;
	const bool custom_gu = layer_uses_custom_moe_gu(lw);
	if (n_tokens < kMoeGroupMinTokens || path == MatmulPath::Scalar || top_k == 0u ||
	    n_local == 0u || n_local > METAL_MOE_GROUP_MAX_LOCAL_EXPERTS ||
	    n_local > moe_group_experts_cap_ || moe_sorted_x_buf_ == nil ||
	    n_tokens > scratch_tokens_)
		return false;
	if (custom_gu && (moe_raw_gu_buf_ == nil || moe_indirect_gu_buf_ == nil ||
	                  (cfg_.moe_scale_input && moe_sorted_weights_buf_ == nil)))
		return false;
	/* Under Auto, stay on per-token MoE until experts average >= 4 routed rows
	 * (engages grouped MoE at default M=128 prefill chunks on 256-expert models
	 * while keeping small M=8..32 batches on per-token GEMV).
	 * Explicit Wmma/Mpp keep the kMoeGroupMinTokens (8) contract for exact/perf gates. */
	if (matmul_path_ == MatmulPath::Auto &&
	    static_cast<uint64_t>(n_tokens) * top_k < 4ULL * n_local)
		return false;
	const MetalExpertWeight &gate_w =
		lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
	const MetalExpertWeight &up_w = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;
	const MetalExpertWeight &down_w = lw.ffn_down_exps;
	const uint32_t tile_m =
		(path == MatmulPath::Mpp) ? METAL_MATMUL_BM_MPP : METAL_MATMUL_BM_MMA;
	const uint32_t n_rows = n_tokens * top_k;
	if (!quant_reg_.supports_grouped_moe_layer(gate_w, up_w, lw.moe_fused_gate_up, down_w,
	                                           n_rows))
		return false;

	MetalMoeGroupParams gp{};
	gp.n_tokens = n_tokens;
	gp.top_k = top_k;
	gp.exp_start = moe_window_start(lw);
	gp.exp_end = moe_window_end(lw);
	gp.tile_m = tile_m;
	gp.gate_up_cols = d_ff_exp;
	gp.down_cols = d_model;
	gp.col_tile = METAL_MATMUL_BN;
	[enc setComputePipelineState:pso_moe_group_];
	[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:0];
	[enc setBuffer:moe_expert_offsets_buf_ offset:0 atIndex:1];
	[enc setBuffer:moe_tile_offsets_buf_ offset:0 atIndex:2];
	[enc setBuffer:moe_sorted_idx_buf_ offset:0 atIndex:3];
	[enc setBuffer:moe_tok_slot_buf_ offset:0 atIndex:4];
	[enc setBuffer:moe_tile_map_buf_ offset:0 atIndex:5];
	[enc setBuffer:moe_indirect_buf_ offset:0 atIndex:6];
	[enc setBytes:&gp length:sizeof(gp) atIndex:7];
	[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

	if (cfg_.moe_scale_input) {
		[enc setComputePipelineState:pso_moe_scatter_weights_];
		[enc setBuffer:moe_tok_slot_buf_ offset:0 atIndex:0];
		[enc setBuffer:moe_exp_weights_buf_ offset:0 atIndex:1];
		[enc setBuffer:moe_sorted_weights_buf_ offset:0 atIndex:2];
		[enc setBytes:&n_rows length:sizeof(n_rows) atIndex:3];
		dispatch_1d(enc, pso_moe_scatter_weights_, n_rows);
	}

	MetalMoeGatherParams ga{};
	ga.d_model = d_model;
	ga.n_local = n_local;
	ga.max_rows = n_rows;
	[enc setComputePipelineState:pso_moe_gather_];
	[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
	[enc setBuffer:moe_sorted_idx_buf_ offset:0 atIndex:1];
	[enc setBuffer:moe_expert_offsets_buf_ offset:0 atIndex:2];
	[enc setBuffer:moe_sorted_x_buf_ offset:0 atIndex:3];
	[enc setBytes:&ga length:sizeof(ga) atIndex:4];
	[enc dispatchThreadgroups:MTLSizeMake((d_model + 255u) / 256u, n_rows, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

	int rc = 0;
	if (custom_gu) {
		const uint32_t gu_cols = lw.moe_fused_gate_up ? (2u * d_ff_exp) : d_ff_exp;
		[enc setComputePipelineState:pso_moe_set_gu_indirect_];
		[enc setBuffer:moe_indirect_buf_ offset:0 atIndex:0];
		[enc setBuffer:moe_indirect_gu_buf_ offset:0 atIndex:1];
		[enc setBytes:&gu_cols length:sizeof(gu_cols) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

		if (lw.moe_fused_gate_up) {
			rc = quant_reg_.encode_moe_grouped_down(
				enc, moe_sorted_x_buf_, lw.ffn_gate_up_exps, moe_tile_map_buf_,
				moe_indirect_gu_buf_, moe_raw_gu_buf_, d_model, 2u * d_ff_exp, path,
				n_rows);
		} else {
			rc = quant_reg_.encode_moe_grouped_down(enc, moe_sorted_x_buf_,
			                                        lw.ffn_gate_exps, moe_tile_map_buf_,
			                                        moe_indirect_gu_buf_, moe_act_buf_,
			                                        d_model, d_ff_exp, path, n_rows);
			if (rc == 0) {
				rc = quant_reg_.encode_moe_grouped_down(
					enc, moe_sorted_x_buf_, lw.ffn_up_exps, moe_tile_map_buf_,
					moe_indirect_gu_buf_, moe_raw_gu_buf_, d_model, d_ff_exp,
					path, n_rows);
			}
		}
		if (rc == -ENOTSUP)
			return false;
		if (rc == 0) {
			const MoeGptOssSwiGluParams sp = make_moe_swiglu_params(lw, n_rows);
			[enc setComputePipelineState:pso_moe_gptoss_swiglu_grp_];
			[enc setBuffer:moe_raw_gu_buf_ offset:0 atIndex:0];
			[enc setBuffer:(lw.moe_gate_up_exps_bias != nil ? lw.moe_gate_up_exps_bias
			                                                : dummy_buf_)
				 offset:0
				atIndex:1];
			[enc setBuffer:(lw.moe_gate_exps_bias != nil ? lw.moe_gate_exps_bias
			                                             : dummy_buf_)
				 offset:0
				atIndex:2];
			[enc setBuffer:(lw.moe_up_exps_bias != nil ? lw.moe_up_exps_bias
			                                           : dummy_buf_)
				 offset:0
				atIndex:3];
			[enc setBuffer:moe_tile_map_buf_ offset:0 atIndex:4];
			[enc setBuffer:moe_act_buf_ offset:0 atIndex:5];
			[enc setBytes:&sp length:sizeof(sp) atIndex:6];
			[enc setBuffer:(cfg_.moe_scale_input ? moe_sorted_weights_buf_ : dummy_buf_)
				 offset:0
				atIndex:7];
			[enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_buf_
					       indirectBufferOffset:0
					      threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
		}
	} else {
		/* sorted_act reuses moe_act_buf_; sorted_out reuses moe_sorted_x_buf_ (dead after gate/up) */
		rc = quant_reg_.encode_moe_grouped_gate_up(enc, moe_sorted_x_buf_, gate_w, up_w,
		                                           lw.moe_fused_gate_up, moe_tile_map_buf_,
		                                           moe_indirect_buf_, moe_act_buf_, d_model,
		                                           d_ff_exp, path, n_rows);
		if (rc == -ENOTSUP)
			return false;
	}
	if (rc == 0) {
		rc = quant_reg_.encode_moe_grouped_down(
			enc, moe_act_buf_, down_w, moe_tile_map_buf_, moe_indirect_buf_,
			moe_sorted_x_buf_, d_ff_exp, d_model, path, n_rows);
		if (rc == -ENOTSUP)
			return false;
	}
	if (rc != 0) {
		CINDER_LOG_ERROR("metal", "grouped MoE experts failed (rc=%d, fmt=%u)", rc,
		                 static_cast<unsigned>(gate_w.format));
		pending_error_ = true;
		return true;
	}

	id<MTLBuffer> reduce_weights = cfg_.moe_scale_input ? moe_ones_buf_ : moe_exp_weights_buf_;
	if (lw.moe_down_exps_bias != nil) {
		MoeDownBiasParams db{};
		db.n_tokens = n_tokens;
		db.top_k = top_k;
		db.d_model = d_model;
		db.exp_start = moe_window_start(lw);
		db.exp_end = moe_window_end(lw);
		[enc setComputePipelineState:pso_moe_ungroup_bias_];
		[enc setBuffer:moe_sorted_x_buf_ offset:0 atIndex:0];
		[enc setBuffer:moe_tok_slot_buf_ offset:0 atIndex:1];
		[enc setBuffer:reduce_weights offset:0 atIndex:2];
		[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:3];
		[enc setBuffer:lw.moe_down_exps_bias offset:0 atIndex:4];
		[enc setBuffer:out_buf offset:0 atIndex:5];
		[enc setBytes:&db length:sizeof(db) atIndex:6];
		[enc dispatchThreadgroups:MTLSizeMake((d_model + 255u) / 256u, n_tokens, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	} else {
		MetalMoeUngroupParams ug{};
		ug.n_tokens = n_tokens;
		ug.top_k = top_k;
		ug.d_model = d_model;
		[enc setComputePipelineState:pso_moe_ungroup_];
		[enc setBuffer:moe_sorted_x_buf_ offset:0 atIndex:0];
		[enc setBuffer:moe_tok_slot_buf_ offset:0 atIndex:1];
		[enc setBuffer:reduce_weights offset:0 atIndex:2];
		[enc setBuffer:out_buf offset:0 atIndex:3];
		[enc setBytes:&ug length:sizeof(ug) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((d_model + 255u) / 256u, n_tokens, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}
	return true;
}

/*
 * Routed experts of the local range, x_norm_buf_ [n_tokens, d_model] -> out_buf [n_tokens, d_model]. A latent
 * MoE (Nemotron-H) runs the experts in the latent space: latent_down, experts, latent_up. The up-projection
 * bias exists only on a primary backend, so an experts_only secondary returns the bias-free partial.
 */
void MetalBackend::encode_moe_local_experts(id<MTLComputeCommandEncoder> enc,
                                            const MetalLayerWeights &lw, uint32_t n_tokens,
                                            id<MTLBuffer> out_buf) const
{
	if (lw.moe_latent_dim == 0u) {
		encode_moe_experts_in(enc, lw, n_tokens, x_norm_buf_, cfg_.d_model, out_buf);
		return;
	}
	if (moe_lat_in_buf_ == nil || moe_lat_out_buf_ == nil) {
		pending_error_ = true;
		return;
	}
	encode_matmul(enc, x_norm_buf_, n_tokens, lw.moe_latent_down, lw.moe_latent_down_bias,
	              moe_lat_in_buf_);
	encode_moe_experts_in(enc, lw, n_tokens, moe_lat_in_buf_, lw.moe_latent_dim,
	                      moe_lat_out_buf_);
	encode_matmul(enc, moe_lat_out_buf_, n_tokens, lw.moe_latent_up, lw.moe_latent_up_bias,
	              out_buf);
}

/* Non-gated ReLU^2 routed experts: up -> (bias, ReLU^2) -> down over x_in [n_tokens, d_in] into out_buf [n_tokens, d_in]. */
void MetalBackend::encode_moe_nongated_experts(id<MTLComputeCommandEncoder> enc,
                                               const MetalLayerWeights &lw, uint32_t n_tokens,
                                               id<MTLBuffer> x_in, uint32_t d_in,
                                               id<MTLBuffer> out_buf) const
{
	const uint32_t top_k = cfg_.n_experts_used;
	const uint32_t d_ff_exp = cfg_.d_ff_expert;
	const uint32_t n_rows = n_tokens * top_k;
	if (moe_sorted_x_buf_ == nil || moe_ones_buf_ == nil || moe_act_buf_ == nil) {
		pending_error_ = true;
		return;
	}

	MoeRepeatXParams rxp{n_tokens, top_k, d_in, 0u};
	[enc setComputePipelineState:pso_moe_repeat_x_];
	[enc setBuffer:x_in offset:0 atIndex:0];
	[enc setBuffer:moe_sorted_x_buf_ offset:0 atIndex:1];
	[enc setBytes:&rxp length:sizeof(rxp) atIndex:2];
	[enc dispatchThreadgroups:MTLSizeMake((d_in + 255u) / 256u, n_rows, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

	int rc = quant_reg_.encode_moe_down(enc, moe_sorted_x_buf_, lw.ffn_up_exps,
	                                    moe_exp_ids_buf_, moe_ones_buf_, moe_act_buf_, n_rows,
	                                    1u, d_in, d_ff_exp, lw.exp_start, lw.exp_end);
	if (rc != 0) {
		CINDER_LOG_ERROR("metal", "non-gated expert up projection failed (rc=%d, fmt=%u)",
		                 rc, static_cast<unsigned>(lw.ffn_up_exps.format));
		pending_error_ = true;
		return;
	}

	MoeExpertRelu2Params rp{};
	rp.n_rows = n_rows;
	rp.d_ff = d_ff_exp;
	rp.exp_start = lw.exp_start;
	rp.exp_end = lw.exp_end;
	rp.has_bias = (lw.moe_up_exps_bias != nil) ? 1u : 0u;
	[enc setComputePipelineState:pso_moe_relu2_];
	[enc setBuffer:moe_act_buf_ offset:0 atIndex:0];
	[enc setBuffer:(lw.moe_up_exps_bias != nil ? lw.moe_up_exps_bias : dummy_buf_)
		 offset:0
		atIndex:1];
	[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:2];
	[enc setBytes:&rp length:sizeof(rp) atIndex:3];
	[enc dispatchThreads:MTLSizeMake(d_ff_exp, n_rows, 1u)
		threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256u, d_ff_exp), 1u, 1u)];

	rc = quant_reg_.encode_moe_down(enc, moe_act_buf_, lw.ffn_down_exps, moe_exp_ids_buf_,
	                                moe_exp_weights_buf_, out_buf, n_tokens, top_k, d_ff_exp,
	                                d_in, lw.exp_start, lw.exp_end);
	if (rc != 0) {
		CINDER_LOG_ERROR("metal", "non-gated expert down projection failed (rc=%d, fmt=%u)",
		                 rc, static_cast<unsigned>(lw.ffn_down_exps.format));
		pending_error_ = true;
		return;
	}
	if (lw.moe_down_exps_bias != nil) {
		MoeDownBiasParams db{};
		db.n_tokens = n_tokens;
		db.top_k = top_k;
		db.d_model = d_in;
		db.exp_start = lw.exp_start;
		db.exp_end = lw.exp_end;
		[enc setComputePipelineState:pso_moe_add_down_bias_];
		[enc setBuffer:lw.moe_down_exps_bias offset:0 atIndex:0];
		[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:1];
		[enc setBuffer:moe_exp_weights_buf_ offset:0 atIndex:2];
		[enc setBuffer:out_buf offset:0 atIndex:3];
		[enc setBytes:&db length:sizeof(db) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((d_in + 255u) / 256u, n_tokens, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}
}

void MetalBackend::encode_moe_experts_in(id<MTLComputeCommandEncoder> enc,
                                         const MetalLayerWeights &lw, uint32_t n_tokens,
                                         id<MTLBuffer> x_in, uint32_t d_in,
                                         id<MTLBuffer> out_buf) const
{
	if (lw.moe_non_gated && lw.exp_end > lw.exp_start && lw.ffn_down_exps.valid()) {
		encode_moe_nongated_experts(enc, lw, n_tokens, x_in, d_in, out_buf);
		return;
	}
	if (lw.exp_end <= lw.exp_start || !lw.ffn_down_exps.valid()) {
		encode_zero_f32(enc, out_buf, n_tokens * d_in);
		return;
	}
	if (lw.moe_gate_f16 != nil && lw.moe_up_f16 != nil) {
		encode_mla_limit_experts(enc, lw, n_tokens, out_buf);
		return;
	}
	if (x_in == x_norm_buf_ && encode_moe_grouped_experts(enc, lw, n_tokens, out_buf))
		return;

	const uint32_t top_k = cfg_.n_experts_used;
	const uint32_t d_ff_exp = cfg_.d_ff_expert;

	/* 1. Gate + up + activation for active local experts */
	const MetalExpertWeight &gate_w =
		lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
	const MetalExpertWeight &up_w = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;
	int rc = 0;
	if (layer_uses_custom_moe_gu(lw)) {
		if (moe_sorted_x_buf_ == nil || moe_raw_gu_buf_ == nil || moe_ones_buf_ == nil) {
			pending_error_ = true;
			return;
		}
		const uint32_t n_rows = n_tokens * top_k;
		MoeRepeatXParams rxp{n_tokens, top_k, d_in, 0u};
		[enc setComputePipelineState:pso_moe_repeat_x_];
		[enc setBuffer:x_in offset:0 atIndex:0];
		[enc setBuffer:moe_sorted_x_buf_ offset:0 atIndex:1];
		[enc setBytes:&rxp length:sizeof(rxp) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((d_in + 255u) / 256u, n_rows, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

		if (lw.moe_fused_gate_up) {
			rc = quant_reg_.encode_moe_down(
				enc, moe_sorted_x_buf_, lw.ffn_gate_up_exps, moe_exp_ids_buf_,
				moe_ones_buf_, moe_raw_gu_buf_, n_rows, 1u, d_in, 2u * d_ff_exp,
				moe_window_start(lw), moe_window_end(lw));
		} else {
			rc = quant_reg_.encode_moe_down(enc, moe_sorted_x_buf_, lw.ffn_gate_exps,
			                                moe_exp_ids_buf_, moe_ones_buf_,
			                                moe_act_buf_, n_rows, 1u, d_in, d_ff_exp,
			                                moe_window_start(lw), moe_window_end(lw));
			if (rc == 0) {
				rc = quant_reg_.encode_moe_down(
					enc, moe_sorted_x_buf_, lw.ffn_up_exps, moe_exp_ids_buf_,
					moe_ones_buf_, moe_raw_gu_buf_, n_rows, 1u, d_in, d_ff_exp,
					moe_window_start(lw), moe_window_end(lw));
			}
		}
		if (rc == 0) {
			const MoeGptOssSwiGluParams sp = make_moe_swiglu_params(lw, n_rows);
			[enc setComputePipelineState:pso_moe_gptoss_swiglu_dec_];
			[enc setBuffer:moe_raw_gu_buf_ offset:0 atIndex:0];
			[enc setBuffer:(lw.moe_gate_up_exps_bias != nil ? lw.moe_gate_up_exps_bias
			                                                : dummy_buf_)
				 offset:0
				atIndex:1];
			[enc setBuffer:(lw.moe_gate_exps_bias != nil ? lw.moe_gate_exps_bias
			                                             : dummy_buf_)
				 offset:0
				atIndex:2];
			[enc setBuffer:(lw.moe_up_exps_bias != nil ? lw.moe_up_exps_bias
			                                           : dummy_buf_)
				 offset:0
				atIndex:3];
			[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:4];
			[enc setBuffer:moe_act_buf_ offset:0 atIndex:5];
			[enc setBytes:&sp length:sizeof(sp) atIndex:6];
			[enc setBuffer:(cfg_.moe_scale_input ? moe_exp_weights_buf_ : dummy_buf_)
				 offset:0
				atIndex:7];
			[enc dispatchThreadgroups:MTLSizeMake((d_ff_exp + 255u) / 256u, n_rows, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		}
	} else {
		rc = quant_reg_.encode_moe_gate_up(enc, x_in, gate_w, up_w, lw.moe_fused_gate_up,
		                                   moe_exp_ids_buf_, moe_act_buf_, n_tokens, top_k,
		                                   d_in, d_ff_exp, moe_window_start(lw),
		                                   moe_window_end(lw));
	}
	if (rc != 0) {
		CINDER_LOG_ERROR("metal", "encode_moe_gate_up failed (rc=%d, fmt=%u)", rc,
		                 static_cast<unsigned>(gate_w.format));
		pending_error_ = true;
		return;
	}

	/* 2. Single-pass down projection + weighted reduction over active local experts */
	id<MTLBuffer> down_weights = cfg_.moe_scale_input ? moe_ones_buf_ : moe_exp_weights_buf_;
	rc = quant_reg_.encode_moe_down(enc, moe_act_buf_, lw.ffn_down_exps, moe_exp_ids_buf_,
	                                down_weights, out_buf, n_tokens, top_k, d_ff_exp, d_in,
	                                moe_window_start(lw), moe_window_end(lw));
	if (rc != 0) {
		CINDER_LOG_ERROR("metal", "encode_moe_down failed (rc=%d, fmt=%u)", rc,
		                 static_cast<unsigned>(lw.ffn_down_exps.format));
		pending_error_ = true;
		return;
	}
	if (lw.moe_down_exps_bias != nil) {
		MoeDownBiasParams db{};
		db.n_tokens = n_tokens;
		db.top_k = top_k;
		db.d_model = d_in;
		db.exp_start = moe_window_start(lw);
		db.exp_end = moe_window_end(lw);
		[enc setComputePipelineState:pso_moe_add_down_bias_];
		[enc setBuffer:lw.moe_down_exps_bias offset:0 atIndex:0];
		[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:1];
		[enc setBuffer:down_weights offset:0 atIndex:2];
		[enc setBuffer:out_buf offset:0 atIndex:3];
		[enc setBytes:&db length:sizeof(db) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((d_in + 255u) / 256u, n_tokens, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}
}

} /* namespace cinder::metal_internal */
