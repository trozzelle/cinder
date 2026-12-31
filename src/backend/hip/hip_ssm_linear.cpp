/*
 * Cinder: backend/hip/hip_ssm_linear.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/engine_options.h"
#include "core/kv_types.h"
#include "core/prefill_kernels.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include "backend/common/backend_state_coordinator.h"

namespace cinder::hip_internal
{

/* Chunked WY DeltaNet prefill applies to single-sequence prefill without per-token history on a
 * non-scalar matmul path, once its 3 kernels and all 6 FP32 scratch buffers are resident. */
bool HipBackend::deltanet_chunk_dispatch_ok(uint32_t n_tokens, bool record_history) const
{
	if (active_matmul_path() == MatmulPath::Scalar ||
	    !deltanet_chunk_prefill_eligible(n_tokens, cfg_.ssm_key_dim, cfg_.ssm_val_dim,
	                                     /*is_batched=*/false, record_history))
		return false;
	if (n_tokens > scratch_tokens_)
		return false;
	const hipFunction_t fn_state = (cfg_.ssm_key_dim == 64u) ? fn_deltanet_chunk_state_k64_
	                                                         : fn_deltanet_chunk_state_k128_;
	return fn_deltanet_chunk_wy_prep_ && fn_state && fn_deltanet_rms_norm_gate_ &&
	       dn_q_norm_buf_ && dn_k_norm_buf_ && dn_w_buf_ && dn_u_buf_ && dn_g_cum_buf_ &&
	       dn_y_raw_buf_;
}
int HipBackend::run_linear_attention(const HipLayerWeights &lw, HipLayerState &st,
                                     uint32_t n_tokens, uint32_t slot_id) const
{
	int rc = 0;
	if (lw.has_fused_qkvz) {
		rc = launch_matmul_split_pair(x_norm_buf_, n_tokens, lw.attn_qkvz, cfg_.ssm_qkv_dim,
		                              cfg_.ssm_inner_dim, lin_qkv_buf_, lin_z_buf_);
	} else {
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.attn_qkv, nullptr, lin_qkv_buf_);
		if (rc == 0)
			rc = launch_matmul(x_norm_buf_, n_tokens, lw.attn_gate, nullptr,
			                   lin_z_buf_);
	}
	if (rc != 0)
		return rc;
	if (lw.has_fused_ba) {
		rc = launch_matmul_split_pair(x_norm_buf_, n_tokens, lw.ssm_ba, cfg_.ssm_val_heads,
		                              cfg_.ssm_val_heads, lin_b_buf_, lin_a_buf_);
	} else {
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.ssm_alpha, nullptr, lin_a_buf_);
		if (rc == 0)
			rc = launch_matmul(x_norm_buf_, n_tokens, lw.ssm_beta, nullptr, lin_b_buf_);
	}
	if (rc != 0)
		return rc;

	const uint32_t rec_h =
		(slot_id == 0u && rec_history_enabled_ && (st.hist_conv || st.hist_s)) ? 1u : 0u;
	const uint32_t max_sl = rec_history_max_slots_;
	const uint32_t sl_off = st.hist_ssm_cursor;

	/* Causal depthwise conv1d + rolling conv_state update + SiLU */
	if (cfg_.ssm_qkv_dim > 0u) {
		void *c_state = slot_ptr(st.conv_state, slot_id, st.conv_bytes);
		rc = launch(fn_conv1d_, (cfg_.ssm_qkv_dim + 255u) / 256u, 1u, 256u, 0u,
		            lin_qkv_buf_, lw.ssm_conv1d_w, c_state ? c_state : dummy_buf_,
		            lin_qkv_conv_buf_, st.hist_conv ? st.hist_conv : dummy_buf_, n_tokens,
		            cfg_.ssm_qkv_dim, cfg_.ssm_conv_kernel, rec_h, max_sl, sl_off);
		if (rc != 0)
			return rc;
	}

	/* Gated DeltaNet recurrence + per-head RMSNorm + SiLU(z) / Sigmoid(z) gate */
	{
		void *delta_s_slot = slot_ptr(st.delta_s, slot_id, st.s_bytes);
		const uint32_t g_sig = cfg_.ssm_gate_sigmoid ? 1u : 0u;
		const uint32_t vh_int = cfg_.ssm_v_head_interleaved ? 1u : 0u;
		const uint32_t state_is_bf16 =
			(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
		if (deltanet_chunk_dispatch_ok(n_tokens, rec_h != 0u)) {
			/* 2-stage on-chip-state Chunked WY prefill (single sequence, no per-token history). */
			const uint32_t v_heads = cfg_.ssm_val_heads;
			const uint32_t n_chunks =
				(n_tokens + kDeltaNetChunkSize - 1u) / kDeltaNetChunkSize;
			rc = launch(fn_deltanet_chunk_wy_prep_, v_heads, n_chunks, 128u, 0u,
			            lin_qkv_conv_buf_, lin_a_buf_, lin_b_buf_, lw.ssm_dt_bias,
			            lw.ssm_a, dn_q_norm_buf_, dn_k_norm_buf_, dn_w_buf_, dn_u_buf_,
			            dn_g_cum_buf_, n_tokens, cfg_.ssm_qkv_dim, cfg_.ssm_key_heads,
			            v_heads, cfg_.ssm_key_dim, cfg_.ssm_val_dim, n_chunks, vh_int);
			if (rc != 0)
				return rc;
			rc = launch((cfg_.ssm_key_dim == 64u) ? fn_deltanet_chunk_state_k64_
			                                      : fn_deltanet_chunk_state_k128_,
			            v_heads, cfg_.ssm_val_dim / kDeltaNetTileV, 128u, 0u,
			            dn_q_norm_buf_, dn_k_norm_buf_, dn_w_buf_, dn_u_buf_,
			            dn_g_cum_buf_, delta_s_slot, dn_y_raw_buf_, n_tokens, v_heads,
			            cfg_.ssm_val_dim, n_chunks, state_is_bf16);
			if (rc != 0)
				return rc;
			rc = launch(fn_deltanet_rms_norm_gate_, v_heads, n_tokens, 128u, 0u,
			            dn_y_raw_buf_, lin_z_buf_, lw.ssm_norm_w, lin_y_buf_, n_tokens,
			            cfg_.ssm_inner_dim, v_heads, cfg_.ssm_val_dim, cfg_.rms_eps,
			            g_sig);
			if (rc != 0)
				return rc;
		} else {
			const unsigned int shared_bytes =
				align16_u32((2u * static_cast<size_t>(cfg_.ssm_key_dim) +
			                     static_cast<size_t>(cfg_.ssm_val_dim)) *
			                    sizeof(float));
			rc = launch(fn_deltanet_, cfg_.ssm_val_heads, 1u, 128u, shared_bytes,
			            lin_qkv_conv_buf_, lin_z_buf_, lin_a_buf_, lin_b_buf_,
			            lw.ssm_dt_bias, lw.ssm_a, lw.ssm_norm_w, delta_s_slot,
			            lin_y_buf_, st.hist_s ? st.hist_s : dummy_buf_, n_tokens,
			            cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim, cfg_.ssm_key_heads,
			            cfg_.ssm_val_heads, cfg_.ssm_key_dim, cfg_.ssm_val_dim,
			            cfg_.rms_eps, g_sig, rec_h, max_sl, sl_off, vh_int,
			            state_is_bf16);
			if (rc != 0)
				return rc;
		}
	}

	if (rec_h != 0u)
		st.hist_ssm_cursor += n_tokens;

	return launch_matmul(lin_y_buf_, n_tokens, lw.ssm_out, nullptr, proj_buf_);
}
int HipBackend::run_linear_attention_batched(const HipLayerWeights &lw, HipLayerState &st,
                                             uint32_t n_items) const
{
	int rc = 0;
	if (lw.has_fused_qkvz) {
		rc = launch_matmul_split_pair(x_norm_buf_, n_items, lw.attn_qkvz, cfg_.ssm_qkv_dim,
		                              cfg_.ssm_inner_dim, lin_qkv_buf_, lin_z_buf_);
	} else {
		rc = launch_matmul(x_norm_buf_, n_items, lw.attn_qkv, nullptr, lin_qkv_buf_);
		if (rc == 0)
			rc = launch_matmul(x_norm_buf_, n_items, lw.attn_gate, nullptr, lin_z_buf_);
	}
	if (rc != 0)
		return rc;
	if (lw.has_fused_ba) {
		rc = launch_matmul_split_pair(x_norm_buf_, n_items, lw.ssm_ba, cfg_.ssm_val_heads,
		                              cfg_.ssm_val_heads, lin_b_buf_, lin_a_buf_);
	} else {
		rc = launch_matmul(x_norm_buf_, n_items, lw.ssm_alpha, nullptr, lin_a_buf_);
		if (rc == 0)
			rc = launch_matmul(x_norm_buf_, n_items, lw.ssm_beta, nullptr, lin_b_buf_);
	}
	if (rc != 0)
		return rc;

	const uint32_t conv_total = n_items * cfg_.ssm_qkv_dim;
	if (conv_total > 0u) {
		rc = launch(fn_conv1d_batched_, (conv_total + 255u) / 256u, 1u, 256u, 0u,
		            lin_qkv_buf_, lw.ssm_conv1d_w,
		            st.conv_state ? st.conv_state : dummy_buf_, lin_qkv_conv_buf_,
		            batch_slots_buf_, n_items, cfg_.ssm_qkv_dim, cfg_.ssm_conv_kernel);
		if (rc != 0)
			return rc;
	}

	{
		const unsigned int shared_bytes =
			align16_u32((2u * static_cast<size_t>(cfg_.ssm_key_dim) +
		                     static_cast<size_t>(cfg_.ssm_val_dim)) *
		                    sizeof(float));
		const uint32_t g_sig = cfg_.ssm_gate_sigmoid ? 1u : 0u;
		const uint32_t vh_int = cfg_.ssm_v_head_interleaved ? 1u : 0u;
		const uint32_t state_is_bf16 =
			(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
		rc = launch(fn_deltanet_batched_, cfg_.ssm_val_heads, n_items, 128u, shared_bytes,
		            lin_qkv_conv_buf_, lin_z_buf_, lin_a_buf_, lin_b_buf_, lw.ssm_dt_bias,
		            lw.ssm_a, lw.ssm_norm_w, st.delta_s, lin_y_buf_, batch_slots_buf_,
		            n_items, cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim, cfg_.ssm_key_heads,
		            cfg_.ssm_val_heads, cfg_.ssm_key_dim, cfg_.ssm_val_dim, cfg_.rms_eps,
		            g_sig, vh_int, state_is_bf16);
		if (rc != 0)
			return rc;
	}

	return launch_matmul(lin_y_buf_, n_items, lw.ssm_out, nullptr, proj_buf_);
}
/*
 * Mamba-2 mixer (single slot, n_tokens rows) or multi-slot decode (batched: one token per slot of batch_slots_buf_):
 * in_proj -> causal conv1d + SiLU -> SSM recurrence (sequential kernel, or exact chunked SSD for multi-token prefill without
 * per-token history) -> post-gate grouped RMSNorm -> out_proj into proj_buf_.
 */
int HipBackend::run_mamba2_layer(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
                                 uint32_t slot_id, bool batched) const
{
	const uint32_t d_inner = cfg_.ssm_inner_dim;
	const uint32_t d_conv_in = cfg_.ssm_qkv_dim;
	const uint32_t n_heads = cfg_.ssm_val_heads;
	const uint32_t head_dim = cfg_.ssm_val_dim;
	const uint32_t n_groups = cfg_.ssm_key_heads;
	const uint32_t d_state = cfg_.ssm_key_dim;
	const uint32_t in_proj_dim = d_inner + d_conv_in + n_heads;
	const uint32_t row_groups = (head_dim + kMamba2RowsPerBlock - 1u) / kMamba2RowsPerBlock;
	const uint32_t is_bf16 =
		(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
	if (!hy_proj_buf_ || !hy_conv_buf_ || !hy_y_buf_ || !st.delta_s ||
	    (st.conv_bytes > 0u && !st.conv_state))
		return -EINVAL;

	int rc = launch_matmul(x_norm_buf_, n_tokens, lw.ssm_in, lw.ssm_in_bias, hy_proj_buf_);
	if (rc != 0)
		return rc;

	const uint32_t rec_h =
		(!batched && slot_id == 0u && rec_history_enabled_ && (st.hist_conv || st.hist_s))
			? 1u
			: 0u;
	const uint32_t max_sl = rec_history_max_slots_;
	const uint32_t sl_off = st.hist_ssm_cursor;
	void *no_slots = nullptr;
	void *conv_state =
		batched ? st.conv_state : slot_ptr(st.conv_state, slot_id, st.conv_bytes);
	void *s_state = batched ? st.delta_s : slot_ptr(st.delta_s, slot_id, st.s_bytes);
	void *slot_ids = batched ? batch_slots_buf_ : no_slots;
	void *hist_c = st.hist_conv ? st.hist_conv : dummy_buf_;
	void *hist_s = st.hist_s ? st.hist_s : dummy_buf_;

	/* causal depthwise conv1d + rolling conv_state + SiLU over the xBC columns of the in_proj rows */
	rc = launch(fn_m2_conv_, (d_conv_in + 255u) / 256u, batched ? n_tokens : 1u, 256u, 0u,
	            hy_proj_buf_, lw.ssm_conv1d_w, lw.ssm_conv1d_bias,
	            conv_state ? conv_state : dummy_buf_, hy_conv_buf_, hist_c, slot_ids, n_tokens,
	            d_conv_in, in_proj_dim, d_inner, cfg_.ssm_conv_kernel, rec_h, max_sl, sl_off);
	if (rc != 0)
		return rc;

	if (!batched && n_tokens > 1u && rec_h == 0u) {
		rc = launch(is_bf16 ? fn_m2_ssd_bf16_ : fn_m2_ssd_f32_, n_heads, row_groups, 256u,
		            0u, hy_proj_buf_, hy_conv_buf_, lw.ssm_dt_bias, lw.ssm_a, lw.ssm_d,
		            s_state, hy_y_buf_, n_tokens, d_inner, d_conv_in, in_proj_dim, n_heads,
		            head_dim, n_groups, d_state, cfg_.ssm_dt_min, cfg_.ssm_dt_max);
	} else {
		rc = launch3d(is_bf16 ? fn_m2_ssm_bf16_ : fn_m2_ssm_f32_, n_heads, row_groups,
		              batched ? n_tokens : 1u, 256u, 0u, hy_proj_buf_, hy_conv_buf_,
		              lw.ssm_dt_bias, lw.ssm_a, lw.ssm_d, s_state, hy_y_buf_, hist_s,
		              slot_ids, n_tokens, d_inner, d_conv_in, in_proj_dim, n_heads,
		              head_dim, n_groups, d_state, cfg_.ssm_dt_min, cfg_.ssm_dt_max, rec_h,
		              max_sl, sl_off);
	}
	if (rc != 0)
		return rc;

	/* rmsnorm_grouped(y * silu(z)) * ssm_norm_w; the convolved rows are dead, so hy_conv_buf_ takes the result */
	rc = launch(fn_m2_gated_norm_, cfg_.effective_ssm_norm_groups(), n_tokens, 256u, 0u,
	            hy_y_buf_, hy_proj_buf_, lw.ssm_norm_w, hy_conv_buf_, n_tokens, d_inner,
	            in_proj_dim, cfg_.effective_ssm_norm_groups(), cfg_.effective_ssm_norm_eps());
	if (rc != 0)
		return rc;
	if (rec_h != 0u)
		st.hist_ssm_cursor += n_tokens;
	return launch_matmul(hy_conv_buf_, n_tokens, lw.ssm_out, lw.ssm_out_bias, proj_buf_);
}
/* LFM2 ShortConv: in_proj -> [B | C | x]; C * causal_conv(B * x) -> out_proj into proj_buf_. */
int HipBackend::run_shortconv_layer(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
                                    uint32_t slot_id, bool batched) const
{
	const uint32_t d = cfg_.d_model;
	if (!hy_proj_buf_ || !hy_y_buf_ || (st.conv_bytes > 0u && !st.conv_state))
		return -EINVAL;
	int rc = launch_matmul(x_norm_buf_, n_tokens, lw.sc_in, lw.sc_in_bias, hy_proj_buf_);
	if (rc != 0)
		return rc;

	const uint32_t rec_h =
		(!batched && slot_id == 0u && rec_history_enabled_ && st.hist_conv) ? 1u : 0u;
	const uint32_t max_sl = rec_history_max_slots_;
	const uint32_t sl_off = st.hist_ssm_cursor;
	void *no_slots = nullptr;
	void *conv_state =
		batched ? st.conv_state : slot_ptr(st.conv_state, slot_id, st.conv_bytes);
	rc = launch(fn_sc_fused_, (d + 255u) / 256u, batched ? n_tokens : 1u, 256u, 0u,
	            hy_proj_buf_, lw.sc_conv_w, lw.sc_conv_bias,
	            conv_state ? conv_state : dummy_buf_, hy_y_buf_,
	            st.hist_conv ? st.hist_conv : dummy_buf_, batched ? batch_slots_buf_ : no_slots,
	            n_tokens, d, cfg_.shortconv_l_cache, rec_h, max_sl, sl_off);
	if (rc != 0)
		return rc;
	if (rec_h != 0u)
		st.hist_ssm_cursor += n_tokens;
	return launch_matmul(hy_y_buf_, n_tokens, lw.sc_out, lw.sc_out_bias, proj_buf_);
}

} /* namespace cinder::hip_internal */
