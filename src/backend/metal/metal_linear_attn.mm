/*
 * Cinder: backend/metal/metal_linear_attn.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "core/glm5_model.h"
#include "core/prefill_kernels.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "backend/common/backend_state_coordinator.h"
#include "core/engine_options.h"
#include "core/kv_types.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

void MetalBackend::encode_linear_attention_impl(id<MTLComputeCommandEncoder> enc,
                                                const MetalLayerWeights &lw, MetalLayerState &st,
                                                const SlotBatchSpec &spec) const
{
	const uint32_t n_tokens = spec.n_tokens;
	const bool batched = spec.is_batched();
	const NSUInteger meta_bytes = static_cast<NSUInteger>(n_tokens) * sizeof(uint32_t);
	const NSUInteger conv_off =
		batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.conv_bytes;
	const NSUInteger s_off = batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.s_bytes;
	const bool rec_hist = (!batched && spec.slot_id == 0u && rec_history_enabled_);
	const uint32_t ssm_hist_off = st.hist_ssm_cursor;

	if (lw.has_fused_qkvz) {
		encode_matmul_split_pair(enc, x_norm_buf_, n_tokens, lw.attn_qkvz, cfg_.ssm_qkv_dim,
		                         cfg_.ssm_inner_dim, lin_qkv_buf_, lin_z_buf_);
	} else {
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_qkv, nil, lin_qkv_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_gate, nil, lin_z_buf_);
	}
	if (lw.has_fused_ba) {
		encode_matmul_split_pair(enc, x_norm_buf_, n_tokens, lw.ssm_ba, cfg_.ssm_val_heads,
		                         cfg_.ssm_val_heads, lin_b_buf_, lin_a_buf_);
	} else {
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ssm_alpha, nil, lin_a_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ssm_beta, nil, lin_b_buf_);
	}

	{
		Conv1dParams cp{};
		cp.n_tokens = n_tokens;
		cp.qkv_dim = cfg_.ssm_qkv_dim;
		cp.conv_k = cfg_.ssm_conv_kernel;
		cp.record_history = (rec_hist && st.hist_conv != nil) ? 1u : 0u;
		cp.max_hist_slots = rec_hist ? rec_history_max_slots_ : 0u;
		cp.hist_slot_offset = rec_hist ? ssm_hist_off : 0u;

		[enc setComputePipelineState:(batched ? pso_conv1d_batched_ : pso_conv1d_)];
		[enc setBuffer:lin_qkv_buf_ offset:0 atIndex:0];
		[enc setBuffer:lw.ssm_conv1d_w offset:0 atIndex:1];
		[enc setBuffer:(st.conv_state != nil ? st.conv_state : dummy_buf_)
			 offset:(st.conv_state != nil ? conv_off : 0u)
			atIndex:2];
		[enc setBuffer:lin_qkv_conv_buf_ offset:0 atIndex:3];
		[enc setBytes:&cp length:sizeof(cp) atIndex:4];
		if (batched) {
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:5];
			const NSUInteger max_tg = std::max<NSUInteger>(
				1u, [pso_conv1d_batched_ maxTotalThreadsPerThreadgroup]);
			const NSUInteger tg_x =
				std::min<NSUInteger>(std::min<NSUInteger>(256u, max_tg),
			                             std::max<NSUInteger>(1u, cfg_.ssm_qkv_dim));
			[enc dispatchThreads:MTLSizeMake(cfg_.ssm_qkv_dim, n_tokens, 1u)
				threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];
		} else {
			[enc setBuffer:(st.hist_conv != nil ? st.hist_conv : dummy_buf_)
				 offset:0
				atIndex:5];
			dispatch_1d(enc, pso_conv1d_, cfg_.ssm_qkv_dim);
		}
	}

	const bool dn_chunk_ok =
		matmul_path_ != MatmulPath::Scalar && dn_q_norm_buf_ != nil &&
		dn_k_norm_buf_ != nil && dn_w_buf_ != nil && dn_u_buf_ != nil &&
		dn_g_cum_buf_ != nil && dn_y_raw_buf_ != nil &&
		deltanet_chunk_prefill_eligible(n_tokens, cfg_.ssm_key_dim, cfg_.ssm_val_dim,
	                                        batched, rec_hist && st.hist_s != nil);

	if (dn_chunk_ok) {
		const uint32_t n_chunks = (n_tokens + kDeltaNetChunkSize - 1u) / kDeltaNetChunkSize;
		DeltaNetChunkParams cp{};
		cp.n_tokens = n_tokens;
		cp.qkv_dim = cfg_.ssm_qkv_dim;
		cp.inner_dim = cfg_.ssm_inner_dim;
		cp.k_heads = cfg_.ssm_key_heads;
		cp.v_heads = cfg_.ssm_val_heads;
		cp.k_dim = cfg_.ssm_key_dim;
		cp.v_dim = cfg_.ssm_val_dim;
		cp.rms_eps = cfg_.rms_eps;
		cp.gate_sigmoid = cfg_.ssm_gate_sigmoid ? 1u : 0u;
		cp.n_chunks = n_chunks;
		cp.v_head_interleaved = cfg_.ssm_v_head_interleaved ? 1u : 0u;
		cp.state_is_bf16 =
			(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
		const MTLSize tg128 = MTLSizeMake(128u, 1u, 1u);

		/* 1. L2-norm Q/K, cumulative decay, exact WY factors W and U */
		[enc setComputePipelineState:pso_dn_chunk_wy_prep_];
		[enc setBuffer:lin_qkv_conv_buf_ offset:0 atIndex:0];
		[enc setBuffer:lin_a_buf_ offset:0 atIndex:1];
		[enc setBuffer:lin_b_buf_ offset:0 atIndex:2];
		[enc setBuffer:lw.ssm_dt_bias offset:0 atIndex:3];
		[enc setBuffer:lw.ssm_a offset:0 atIndex:4];
		[enc setBuffer:dn_q_norm_buf_ offset:0 atIndex:5];
		[enc setBuffer:dn_k_norm_buf_ offset:0 atIndex:6];
		[enc setBuffer:dn_w_buf_ offset:0 atIndex:7];
		[enc setBuffer:dn_u_buf_ offset:0 atIndex:8];
		[enc setBuffer:dn_g_cum_buf_ offset:0 atIndex:9];
		[enc setBytes:&cp length:sizeof(cp) atIndex:10];
		[enc dispatchThreadgroups:MTLSizeMake(cfg_.ssm_val_heads, n_chunks, 1u)
			threadsPerThreadgroup:tg128];

		/* 2. On-chip recurrent state across chunks + raw (un-normalized) outputs */
		[enc setComputePipelineState:(cfg_.ssm_key_dim == 64u
		                                      ? pso_dn_chunk_state_out_k64_
		                                      : pso_dn_chunk_state_out_k128_)];
		[enc setBuffer:dn_q_norm_buf_ offset:0 atIndex:0];
		[enc setBuffer:dn_k_norm_buf_ offset:0 atIndex:1];
		[enc setBuffer:dn_w_buf_ offset:0 atIndex:2];
		[enc setBuffer:dn_u_buf_ offset:0 atIndex:3];
		[enc setBuffer:dn_g_cum_buf_ offset:0 atIndex:4];
		[enc setBuffer:st.delta_s offset:s_off atIndex:5];
		[enc setBuffer:dn_y_raw_buf_ offset:0 atIndex:6];
		[enc setBytes:&cp length:sizeof(cp) atIndex:7];
		[enc dispatchThreadgroups:MTLSizeMake(cfg_.ssm_val_heads,
		                                      (cfg_.ssm_val_dim + kDeltaNetTileV - 1u) /
		                                              kDeltaNetTileV,
		                                      1u)
			threadsPerThreadgroup:tg128];

		/* 3. Per-head RMSNorm + SiLU / sigmoid output gate */
		[enc setComputePipelineState:pso_dn_rms_norm_gate_];
		[enc setBuffer:dn_y_raw_buf_ offset:0 atIndex:0];
		[enc setBuffer:lin_z_buf_ offset:0 atIndex:1];
		[enc setBuffer:lw.ssm_norm_w offset:0 atIndex:2];
		[enc setBuffer:lin_y_buf_ offset:0 atIndex:3];
		[enc setBytes:&cp length:sizeof(cp) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(cfg_.ssm_val_heads, n_tokens, 1u)
			threadsPerThreadgroup:tg128];
	} else {
		DeltaNetParams dp{};
		dp.n_tokens = n_tokens;
		dp.qkv_dim = cfg_.ssm_qkv_dim;
		dp.inner_dim = cfg_.ssm_inner_dim;
		dp.k_heads = cfg_.ssm_key_heads;
		dp.v_heads = cfg_.ssm_val_heads;
		dp.k_dim = cfg_.ssm_key_dim;
		dp.v_dim = cfg_.ssm_val_dim;
		dp.rms_eps = cfg_.rms_eps;
		dp.gate_sigmoid = cfg_.ssm_gate_sigmoid ? 1u : 0u;
		dp.record_history = (rec_hist && st.hist_s != nil) ? 1u : 0u;
		dp.max_hist_slots = rec_hist ? rec_history_max_slots_ : 0u;
		dp.hist_slot_offset = rec_hist ? ssm_hist_off : 0u;
		dp.v_head_interleaved = cfg_.ssm_v_head_interleaved ? 1u : 0u;
		dp.state_is_bf16 =
			(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;

		[enc setComputePipelineState:(batched ? pso_deltanet_batched_ : pso_deltanet_)];
		[enc setBuffer:lin_qkv_conv_buf_ offset:0 atIndex:0];
		[enc setBuffer:lin_z_buf_ offset:0 atIndex:1];
		[enc setBuffer:lin_a_buf_ offset:0 atIndex:2];
		[enc setBuffer:lin_b_buf_ offset:0 atIndex:3];
		[enc setBuffer:lw.ssm_dt_bias offset:0 atIndex:4];
		[enc setBuffer:lw.ssm_a offset:0 atIndex:5];
		[enc setBuffer:lw.ssm_norm_w offset:0 atIndex:6];
		[enc setBuffer:st.delta_s offset:s_off atIndex:7];
		[enc setBuffer:lin_y_buf_ offset:0 atIndex:8];
		[enc setBytes:&dp length:sizeof(dp) atIndex:9];
		if (batched)
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:10];
		else
			[enc setBuffer:(st.hist_s != nil ? st.hist_s : dummy_buf_)
				 offset:0
				atIndex:10];

		const size_t tg_bytes = align16((2u * static_cast<size_t>(cfg_.ssm_key_dim) +
		                                 static_cast<size_t>(cfg_.ssm_val_dim)) *
		                                sizeof(float));
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake(cfg_.ssm_val_heads, batched ? n_tokens : 1u,
		                                      1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	if (rec_hist && (st.hist_conv != nil || st.hist_s != nil))
		st.hist_ssm_cursor += n_tokens;

	encode_matmul(enc, lin_y_buf_, n_tokens, lw.ssm_out, nil, proj_buf_);
}

/*
 * Mamba-2 sublayer, x_norm_buf_ -> proj_buf_ (Nemotron-H, Granite 4.0 Hybrid, Bamba): fused in_proj
 * [z | xBC | dt], causal conv1d + SiLU of xBC, the scalar-decay SSM recurrence, the post-gate grouped RMSNorm
 * and out_proj. State and history use the CpuRefBackend layouts: conv_state [channel][k - 1], S [head][row][d_state].
 */
void MetalBackend::encode_mamba2_impl(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
                                      MetalLayerState &st, const SlotBatchSpec &spec) const
{
	const uint32_t n = spec.n_tokens;
	const bool batched = spec.is_batched();
	const uint32_t d_inner = cfg_.ssm_inner_dim;
	const uint32_t conv_d = cfg_.ssm_qkv_dim;
	const uint32_t n_heads = cfg_.ssm_val_heads;
	const uint32_t in_dim = d_inner + conv_d + n_heads;
	const uint32_t groups = cfg_.effective_ssm_norm_groups();
	const NSUInteger meta_bytes = static_cast<NSUInteger>(n) * sizeof(uint32_t);
	const NSUInteger conv_off =
		batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.conv_bytes;
	const NSUInteger s_off = batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.s_bytes;
	const bool rec_hist = (!batched && spec.slot_id == 0u && rec_history_enabled_);
	const bool rec_conv = rec_hist && st.hist_conv != nil;
	const bool rec_s = rec_hist && st.hist_s != nil;
	const bool bf16 = (state_coord_.live_state_format() == RecurrentStateFormat::Bf16);

	encode_matmul(enc, x_norm_buf_, n, lw.ssm_in, lw.ssm_in_bias, mamba_proj_buf_);

	{
		Mamba2ConvParams cp{};
		cp.n_tokens = batched ? 1u : n;
		cp.n_items = batched ? n : 1u;
		cp.conv_dim = conv_d;
		cp.conv_k = cfg_.ssm_conv_kernel;
		cp.in_stride = in_dim;
		cp.out_stride = conv_d;
		cp.has_bias = (lw.ssm_conv1d_bias != nil) ? 1u : 0u;
		cp.batched = batched ? 1u : 0u;
		cp.record_history = rec_conv ? 1u : 0u;
		cp.max_hist_slots = rec_hist ? rec_history_max_slots_ : 0u;
		cp.hist_slot_offset = rec_hist ? st.hist_ssm_cursor : 0u;
		[enc setComputePipelineState:pso_mamba2_conv_];
		[enc setBuffer:mamba_proj_buf_
			 offset:static_cast<NSUInteger>(d_inner) * sizeof(float)
			atIndex:0];
		[enc setBuffer:lw.ssm_conv1d_w offset:0 atIndex:1];
		[enc setBuffer:(lw.ssm_conv1d_bias != nil ? lw.ssm_conv1d_bias : dummy_buf_)
			 offset:0
			atIndex:2];
		[enc setBuffer:(st.conv_state != nil ? st.conv_state : dummy_buf_)
			 offset:(st.conv_state != nil ? conv_off : 0u)
			atIndex:3];
		[enc setBuffer:mamba_xbc_buf_ offset:0 atIndex:4];
		[enc setBytes:&cp length:sizeof(cp) atIndex:5];
		if (batched)
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:6];
		else
			[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
		[enc setBuffer:(rec_conv ? st.hist_conv : dummy_buf_) offset:0 atIndex:7];
		const NSUInteger tg_x = std::min<NSUInteger>(
			std::min<NSUInteger>(
				256u,
				std::max<NSUInteger>(
					1u, [pso_mamba2_conv_ maxTotalThreadsPerThreadgroup])),
			std::max<NSUInteger>(1u, conv_d));
		[enc dispatchThreads:MTLSizeMake(conv_d, cp.n_items, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];
	}

	{
		Mamba2SsmParams sp{};
		sp.n_tokens = batched ? 1u : n;
		sp.n_items = batched ? n : 1u;
		sp.n_heads = n_heads;
		sp.head_dim = cfg_.ssm_val_dim;
		sp.d_state = cfg_.ssm_key_dim;
		sp.n_groups = cfg_.ssm_key_heads;
		sp.d_inner = d_inner;
		sp.conv_dim = conv_d;
		sp.dt_stride = in_dim;
		sp.batched = batched ? 1u : 0u;
		sp.state_is_bf16 = bf16 ? 1u : 0u;
		sp.record_history = rec_s ? 1u : 0u;
		sp.max_hist_slots = rec_hist ? rec_history_max_slots_ : 0u;
		sp.hist_slot_offset = rec_hist ? st.hist_ssm_cursor : 0u;
		sp.dt_min = cfg_.ssm_dt_min;
		sp.dt_max = cfg_.ssm_dt_max;
		id<MTLComputePipelineState> pso =
			(sp.n_tokens == 1u)
				? (bf16 ? pso_mamba2_decode_bf16_ : pso_mamba2_decode_f32_)
				: (bf16 ? pso_mamba2_ssd_bf16_ : pso_mamba2_ssd_f32_);
		[enc setComputePipelineState:pso];
		[enc setBuffer:mamba_xbc_buf_ offset:0 atIndex:0];
		[enc setBuffer:mamba_proj_buf_
			 offset:static_cast<NSUInteger>(d_inner + conv_d) * sizeof(float)
			atIndex:1];
		[enc setBuffer:lw.ssm_dt_bias offset:0 atIndex:2];
		[enc setBuffer:lw.ssm_a offset:0 atIndex:3];
		[enc setBuffer:lw.ssm_d offset:0 atIndex:4];
		[enc setBuffer:st.delta_s offset:s_off atIndex:5];
		[enc setBuffer:mamba_y_buf_ offset:0 atIndex:6];
		[enc setBytes:&sp length:sizeof(sp) atIndex:7];
		if (batched)
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:8];
		else
			[enc setBuffer:dummy_buf_ offset:0 atIndex:8];
		[enc setBuffer:(rec_s ? st.hist_s : dummy_buf_) offset:0 atIndex:9];
		[enc dispatchThreadgroups:MTLSizeMake(n_heads, (sp.head_dim + 7u) / 8u, sp.n_items)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	{
		Mamba2NormParams np{};
		np.n_rows = n;
		np.d_inner = d_inner;
		np.norm_groups = groups;
		np.z_stride = in_dim;
		np.eps = cfg_.effective_ssm_norm_eps();
		[enc setComputePipelineState:pso_mamba2_norm_];
		[enc setBuffer:mamba_y_buf_ offset:0 atIndex:0];
		[enc setBuffer:mamba_proj_buf_ offset:0 atIndex:1];
		[enc setBuffer:lw.ssm_norm_w offset:0 atIndex:2];
		[enc setBuffer:mamba_y_buf_ offset:0 atIndex:3];
		[enc setBytes:&np length:sizeof(np) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(groups, n, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	if (rec_conv || rec_s)
		st.hist_ssm_cursor += n;

	encode_matmul(enc, mamba_y_buf_, n, lw.ssm_out, lw.ssm_out_bias, proj_buf_);
}

/* LFM2 ShortConv sublayer, x_norm_buf_ -> proj_buf_: in_proj [B | C | x], C * conv1d(B * x), out_proj (conv-only state). */
void MetalBackend::encode_shortconv_impl(id<MTLComputeCommandEncoder> enc,
                                         const MetalLayerWeights &lw, MetalLayerState &st,
                                         const SlotBatchSpec &spec) const
{
	const uint32_t n = spec.n_tokens;
	const bool batched = spec.is_batched();
	const NSUInteger meta_bytes = static_cast<NSUInteger>(n) * sizeof(uint32_t);
	const NSUInteger conv_off =
		batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.conv_bytes;
	const bool rec_hist = (!batched && spec.slot_id == 0u && rec_history_enabled_);
	const bool rec_conv = rec_hist && st.hist_conv != nil;

	encode_matmul(enc, x_norm_buf_, n, lw.ssm_in, lw.ssm_in_bias, mamba_proj_buf_);

	ShortConvParams cp{};
	cp.n_tokens = batched ? 1u : n;
	cp.n_items = batched ? n : 1u;
	cp.d_model = cfg_.d_model;
	cp.conv_k = cfg_.shortconv_l_cache;
	cp.has_bias = (lw.ssm_conv1d_bias != nil) ? 1u : 0u;
	cp.batched = batched ? 1u : 0u;
	cp.record_history = rec_conv ? 1u : 0u;
	cp.max_hist_slots = rec_hist ? rec_history_max_slots_ : 0u;
	cp.hist_slot_offset = rec_hist ? st.hist_ssm_cursor : 0u;
	[enc setComputePipelineState:pso_shortconv_];
	[enc setBuffer:mamba_proj_buf_ offset:0 atIndex:0];
	[enc setBuffer:lw.ssm_conv1d_w offset:0 atIndex:1];
	[enc setBuffer:(lw.ssm_conv1d_bias != nil ? lw.ssm_conv1d_bias : dummy_buf_)
		 offset:0
		atIndex:2];
	[enc setBuffer:(st.conv_state != nil ? st.conv_state : dummy_buf_)
		 offset:(st.conv_state != nil ? conv_off : 0u)
		atIndex:3];
	[enc setBuffer:mamba_y_buf_ offset:0 atIndex:4];
	[enc setBytes:&cp length:sizeof(cp) atIndex:5];
	if (batched)
		[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:6];
	else
		[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
	[enc setBuffer:(rec_conv ? st.hist_conv : dummy_buf_) offset:0 atIndex:7];
	const NSUInteger tg_x = std::min<NSUInteger>(
		std::min<NSUInteger>(
			256u,
			std::max<NSUInteger>(1u, [pso_shortconv_ maxTotalThreadsPerThreadgroup])),
		std::max<NSUInteger>(1u, cfg_.d_model));
	[enc dispatchThreads:MTLSizeMake(cfg_.d_model, cp.n_items, 1u)
		threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

	if (rec_conv)
		st.hist_ssm_cursor += n;

	encode_matmul(enc, mamba_y_buf_, n, lw.ssm_out, lw.ssm_out_bias, proj_buf_);
}

/* h += residual_scale * delta (Granite 4.0 Hybrid); a plain add when the scale is 1. */
void MetalBackend::encode_block_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h,
                                         id<MTLBuffer> delta, uint32_t count) const
{
	if (!cfg_.has_residual_scale()) {
		encode_add_residual(enc, h, delta, count);
		return;
	}
	ScaleAddParams p{count, cfg_.residual_scale, 0u, 0u};
	[enc setComputePipelineState:pso_add_res_scaled_];
	[enc setBuffer:h offset:0 atIndex:0];
	[enc setBuffer:delta offset:0 atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	dispatch_1d(enc, pso_add_res_scaled_, count);
}

/* Whether the layer carries an FFN / MoE sublayer after its mixer (Nemotron-H mixer blocks do not). */
bool MetalBackend::layer_runs_ffn(const MetalLayerWeights &lw) const
{
	return !cfg_.single_sublayer_blocks || layer_kind_is_ffn_only(lw.kind);
}

/*
 * Kimi Delta Attention sublayer, x_norm_buf_ -> proj_buf_: the q / k / v projections and the low-rank decay / output
 * gates, the causal convolution + SiLU of q | k | v, L2 normalization, the delta-rule recurrence (the chunked WY form
 * for multi-token single-sequence calls, token by token otherwise and while the history ring records), the per-head
 * gated RMSNorm and the output projection. State and history use the CpuRefBackend layouts.
 */
void MetalBackend::encode_kda_attention_impl(id<MTLComputeCommandEncoder> enc,
                                             const MetalLayerWeights &lw, MetalLayerState &st,
                                             const SlotBatchSpec &spec) const
{
	const KdaParams &kp = cfg_.glm5.kda;
	const MetalKdaWeights &a = lw.kda;
	const uint32_t n = spec.n_tokens;
	const uint32_t H = kp.num_heads;
	const uint32_t hd = kp.head_dim;
	const uint32_t W = kp.width();
	const bool batched = spec.is_batched();
	const NSUInteger conv_off =
		batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.conv_bytes;
	const NSUInteger s_off = batched ? 0u : static_cast<NSUInteger>(spec.slot_id) * st.s_bytes;
	const bool rec_hist = (!batched && spec.slot_id == 0u && rec_history_enabled_);
	const bool rec_conv = rec_hist && st.hist_conv != nil;
	const bool rec_s = rec_hist && st.hist_s != nil;
	const NSUInteger meta_bytes = static_cast<NSUInteger>(n) * sizeof(uint32_t);

	encode_matmul(enc, x_norm_buf_, n, lw.attn_q, nil, kda_q_buf_);
	encode_matmul(enc, x_norm_buf_, n, lw.attn_k, nil, kda_k_buf_);
	encode_matmul(enc, x_norm_buf_, n, lw.attn_v, nil, kda_v_buf_);
	encode_matmul(enc, x_norm_buf_, n, a.f_a, nil, kda_low_buf_);
	encode_matmul(enc, kda_low_buf_, n, a.f_b, nil, kda_f_buf_);
	encode_matmul(enc, x_norm_buf_, n, a.g_a, nil, kda_low_buf_);
	encode_matmul(enc, kda_low_buf_, n, a.g_b, nil, kda_g_buf_);
	encode_matmul(enc, x_norm_buf_, n, a.b, nil, kda_b_buf_);

	/* f_raw -> g_log and b_raw -> beta, in place */
	{
		Glm5KdaGateParams gp{};
		gp.n_tokens = n;
		gp.n_heads = H;
		gp.head_dim = hd;
		gp.lower_bound = kp.gate_lower_bound;
		[enc setComputePipelineState:pso_kda_gate_];
		[enc setBuffer:kda_f_buf_ offset:0 atIndex:0];
		[enc setBuffer:a.dt_bias offset:0 atIndex:1];
		[enc setBuffer:a.a_log offset:0 atIndex:2];
		[enc setBuffer:kda_b_buf_ offset:0 atIndex:3];
		[enc setBytes:&gp length:sizeof(gp) atIndex:4];
		dispatch_1d(enc, pso_kda_gate_, n * (W + H));
	}

	/* causal convolution + SiLU of q | k | v, in place */
	{
		Glm5KdaConvParams cp{};
		cp.n_tokens = n;
		cp.width = W;
		cp.conv_k = kp.conv_kernel;
		cp.record_history = rec_conv ? 1u : 0u;
		cp.max_hist_slots = rec_hist ? rec_history_max_slots_ : 0u;
		cp.hist_slot_offset = rec_hist ? st.hist_ssm_cursor : 0u;
		[enc setComputePipelineState:(batched ? pso_kda_conv_batched_ : pso_kda_conv_)];
		[enc setBuffer:kda_q_buf_ offset:0 atIndex:0];
		[enc setBuffer:kda_k_buf_ offset:0 atIndex:1];
		[enc setBuffer:kda_v_buf_ offset:0 atIndex:2];
		[enc setBuffer:a.conv_w offset:0 atIndex:3];
		[enc setBuffer:(st.conv_state != nil ? st.conv_state : dummy_buf_)
			 offset:(st.conv_state != nil ? conv_off : 0u)
			atIndex:4];
		if (batched) {
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:5];
			[enc setBytes:&cp length:sizeof(cp) atIndex:6];
			const NSUInteger tg_x = std::min<NSUInteger>(
				std::min<NSUInteger>(
					256u, std::max<NSUInteger>(
						      1u, [pso_kda_conv_batched_
								  maxTotalThreadsPerThreadgroup])),
				3u * W);
			[enc dispatchThreads:MTLSizeMake(3u * W, n, 1u)
				threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];
		} else {
			[enc setBuffer:(rec_conv ? st.hist_conv : dummy_buf_) offset:0 atIndex:5];
			[enc setBytes:&cp length:sizeof(cp) atIndex:6];
			dispatch_1d(enc, pso_kda_conv_, 3u * W);
		}
	}

	/* q *= q_scale / ||q||, k /= ||k|| per head */
	{
		Glm5KdaNormParams np{};
		np.n_tokens = n;
		np.n_heads = H;
		np.head_dim = hd;
		np.q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
		np.eps = 1e-6f;
		[enc setComputePipelineState:pso_kda_l2norm_];
		[enc setBuffer:kda_q_buf_ offset:0 atIndex:0];
		[enc setBuffer:kda_k_buf_ offset:0 atIndex:1];
		[enc setBytes:&np length:sizeof(np) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake(H, n, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	const bool chunked = !batched && n >= kKdaChunkMinTokens && !rec_hist;
	if (chunked) {
		/* Windows of kKdaChunkWindow tokens bound the chunk factors' scratch; the state carries across them. */
		for (uint32_t w0 = 0u; w0 < n; w0 += kKdaChunkWindow) {
			const uint32_t wn = std::min<uint32_t>(kKdaChunkWindow, n - w0);
			Glm5KdaChunkParams kc{};
			kc.n_tokens = wn;
			kc.n_heads = H;
			kc.head_dim = hd;
			kc.n_chunks = (wn + kKdaChunkSize - 1u) / kKdaChunkSize;
			kc.state_is_bf16 =
				(state_coord_.live_state_format() == RecurrentStateFormat::Bf16)
					? 1u
					: 0u;
			const NSUInteger w_off = static_cast<NSUInteger>(w0) * W * sizeof(float);
			const NSUInteger b_off = static_cast<NSUInteger>(w0) * H * sizeof(float);

			[enc setComputePipelineState:pso_kda_chunk_prep_];
			[enc setBuffer:kda_q_buf_ offset:w_off atIndex:0];
			[enc setBuffer:kda_k_buf_ offset:w_off atIndex:1];
			[enc setBuffer:kda_v_buf_ offset:w_off atIndex:2];
			[enc setBuffer:kda_f_buf_ offset:w_off atIndex:3];
			[enc setBuffer:kda_b_buf_ offset:b_off atIndex:4];
			[enc setBuffer:kda_gc_buf_ offset:0 atIndex:5];
			[enc setBuffer:kda_w_buf_ offset:0 atIndex:6];
			[enc setBuffer:kda_u_buf_ offset:0 atIndex:7];
			[enc setBuffer:kda_qt_buf_ offset:0 atIndex:8];
			[enc setBuffer:kda_kh_buf_ offset:0 atIndex:9];
			[enc setBuffer:kda_aq_buf_ offset:0 atIndex:10];
			[enc setBuffer:kda_dend_buf_ offset:0 atIndex:11];
			[enc setBytes:&kc length:sizeof(kc) atIndex:12];
			[enc dispatchThreadgroups:MTLSizeMake(kc.n_chunks, H, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

			[enc setComputePipelineState:pso_kda_chunk_out_];
			[enc setBuffer:kda_w_buf_ offset:0 atIndex:0];
			[enc setBuffer:kda_u_buf_ offset:0 atIndex:1];
			[enc setBuffer:kda_qt_buf_ offset:0 atIndex:2];
			[enc setBuffer:kda_kh_buf_ offset:0 atIndex:3];
			[enc setBuffer:kda_aq_buf_ offset:0 atIndex:4];
			[enc setBuffer:kda_dend_buf_ offset:0 atIndex:5];
			[enc setBuffer:st.delta_s offset:s_off atIndex:6];
			[enc setBuffer:kda_y_buf_ offset:w_off atIndex:7];
			[enc setBytes:&kc length:sizeof(kc) atIndex:8];
			[enc dispatchThreadgroups:MTLSizeMake((hd + 3u) / 4u, H, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}
	} else {
		Glm5KdaStepParams sp{};
		sp.n_tokens = batched ? 1u : n;
		sp.n_items = batched ? n : 1u;
		sp.n_heads = H;
		sp.head_dim = hd;
		sp.is_batched = batched ? 1u : 0u;
		sp.record_history = rec_s ? 1u : 0u;
		sp.max_hist_slots = rec_hist ? rec_history_max_slots_ : 0u;
		sp.hist_slot_offset = rec_hist ? st.hist_ssm_cursor : 0u;
		sp.state_is_bf16 =
			(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
		[enc setComputePipelineState:pso_kda_step_];
		[enc setBuffer:kda_q_buf_ offset:0 atIndex:0];
		[enc setBuffer:kda_k_buf_ offset:0 atIndex:1];
		[enc setBuffer:kda_v_buf_ offset:0 atIndex:2];
		[enc setBuffer:kda_f_buf_ offset:0 atIndex:3];
		[enc setBuffer:kda_b_buf_ offset:0 atIndex:4];
		[enc setBuffer:st.delta_s offset:s_off atIndex:5];
		[enc setBuffer:kda_y_buf_ offset:0 atIndex:6];
		[enc setBuffer:(rec_s ? st.hist_s : dummy_buf_) offset:0 atIndex:7];
		if (batched)
			[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:8];
		else
			[enc setBuffer:dummy_buf_ offset:0 atIndex:8];
		[enc setBytes:&sp length:sizeof(sp) atIndex:9];
		[enc dispatchThreadgroups:MTLSizeMake((hd + 3u) / 4u, H, sp.n_items)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	/* rmsnorm(y; o_norm) * sigmoid(g_raw) per head, in place */
	{
		Glm5KdaOutGateParams op{};
		op.n_tokens = n;
		op.n_heads = H;
		op.head_dim = hd;
		op.eps = cfg_.rms_eps;
		[enc setComputePipelineState:pso_kda_out_gate_];
		[enc setBuffer:kda_y_buf_ offset:0 atIndex:0];
		[enc setBuffer:kda_g_buf_ offset:0 atIndex:1];
		[enc setBuffer:a.o_norm_w offset:0 atIndex:2];
		[enc setBytes:&op length:sizeof(op) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(H, n, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	if (rec_hist && (rec_conv || rec_s))
		st.hist_ssm_cursor += n;

	encode_matmul(enc, kda_y_buf_, n, lw.attn_output, nil, proj_buf_);
}

} /* namespace cinder::metal_internal */
