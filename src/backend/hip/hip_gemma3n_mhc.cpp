/*
 * Cinder: backend/hip/hip_gemma3n_mhc.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "core/model_config.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cinder::hip_internal
{

/* ------------------------------------------------------------------ */
/* Gemma 3n: AltUp residual streams, Laurel, Gaussian Top-K MLP        */
/* ------------------------------------------------------------------ */

/* dst[row(r)][dst_off + i] = src[r][src_off + i] (* col_scale[i]), see altup_extract_stream_f32. */
int HipBackend::g3n_extract(const void *src, void *dst, const void *dst_rows, const void *col_scale,
                            uint32_t n, uint32_t src_stride, uint32_t src_off, uint32_t dst_stride,
                            uint32_t dst_off) const
{
	if (n == 0u)
		return 0;
	return launch(fn_g3n_extract_, n, 1u, 256u, 0u, src, dst, dst_rows, col_scale, n,
	              cfg_.d_model, src_stride, src_off, dst_stride, dst_off);
}
/* modalities pre-activation: router(rmsnorm(x, router_norm) / d_model), x contiguous [n][d_model]. */
int HipBackend::g3n_router_logits(void *x, const HipLayerWeights &lw, uint32_t n) const
{
	const uint32_t d = cfg_.d_model;
	int rc = launch_rmsnorm(x, 0u, lw.altup_router_norm_w, g3n_tmp_buf_, n, d, cfg_.rms_eps);
	if (rc == 0)
		rc = launch_vec_scale(g3n_tmp_buf_, static_cast<uint64_t>(n) * d,
		                      1.0f / static_cast<float>(d));
	if (rc == 0)
		rc = launch_matmul(g3n_tmp_buf_, n, lw.altup_router, nullptr, g3n_logits_buf_);
	return rc;
}
/*
 * AltUp input expansion: h0 (contiguous [n][d_model], the embedding) becomes stream 0 and streams 1 .. p - 1 are
 * magnitude-matched projections of it. Rows land at rows[r] of hidden when rows is given, else at r.
 */
int HipBackend::g3n_expand_streams(void *h0, uint32_t n, void *hidden, const void *rows) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t p = cfg_.altup_num_inputs;
	const uint32_t res_d = d * p;
	if (altup_proj_.size() + 1u != p || !fn_g3n_extract_ || !fn_g3n_mag_norm_)
		return -EINVAL;
	int rc = g3n_extract(h0, hidden, rows, nullptr, n, d, 0u, res_d, 0u);
	for (uint32_t s = 1u; rc == 0 && s < p; s++) {
		rc = launch_matmul(h0, n, altup_proj_[s - 1u], nullptr, proj_buf_);
		if (rc == 0)
			rc = launch(fn_g3n_mag_norm_, n, 1u, 256u, 0u, h0, proj_buf_, hidden, rows,
			            n, d, d, res_d, s * d, 0u, 1.0f);
	}
	return rc;
}
/*
 * AltUp output unembed: out[r] = (h[0] + sum_s magnitude_matched(unembd_proj[s - 1](h[s]))) / p for n rows of the
 * [n][p * d_model] residual state `hidden`; out is contiguous [n][d_model].
 */
int HipBackend::g3n_unembed(void *hidden, uint32_t n, void *out) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t p = cfg_.altup_num_inputs;
	const uint32_t res_d = d * p;
	if (altup_unembd_proj_.size() + 1u != p || !g3n_tmp_buf_ || !fn_g3n_extract_ ||
	    !fn_g3n_mag_norm_)
		return -EINVAL;
	int rc = g3n_extract(hidden, out, nullptr, nullptr, n, res_d, 0u, d, 0u);
	for (uint32_t s = 1u; rc == 0 && s < p; s++) {
		rc = g3n_extract(hidden, g3n_tmp_buf_, nullptr, nullptr, n, res_d, s * d, d, 0u);
		if (rc == 0)
			rc = launch_matmul(g3n_tmp_buf_, n, altup_unembd_proj_[s - 1u], nullptr,
			                   proj_buf_);
		if (rc == 0) {
			const float final_scale =
				(s + 1u == p) ? 1.0f / static_cast<float>(p) : 1.0f;
			rc = launch(fn_g3n_mag_norm_, n, 1u, 256u, 0u, hidden, proj_buf_, out,
			            static_cast<const void *>(nullptr), n, d, res_d, d, 0u, 1u,
			            final_scale);
		}
	}
	return rc;
}
/* The Gemma 3n MLP of one layer: x_norm_buf_ -> proj_buf_, with Gaussian Top-K gating on sparse layers. */
int HipBackend::g3n_ffn(const HipLayerWeights &lw, uint32_t n) const
{
	const bool sparse = std::isfinite(lw.ffn_sparsity_std_mul) && !lw.ffn_gate_up.valid() &&
	                    lw.ffn_gate.valid();
	if (!sparse)
		return run_dense_swiglu_body(lw, n, proj_buf_);
	if (cfg_.ffn_act != FfnActivation::GeGluTanh)
		return -ENOTSUP;
	const uint32_t d_ff = lw.ffn_gate.R;
	int rc = launch_matmul(x_norm_buf_, n, lw.ffn_gate, lw.ffn_gate_bias, ffn_gate_buf_);
	if (rc == 0)
		rc = launch_matmul(x_norm_buf_, n, lw.ffn_up, lw.ffn_up_bias, ffn_up_buf_);
	if (rc == 0)
		rc = launch(fn_g3n_topk_geglu_, n, 1u, 256u, 0u, ffn_gate_buf_, ffn_up_buf_,
		            ffn_gate_buf_, n, d_ff, lw.ffn_sparsity_std_mul);
	if (rc == 0)
		rc = launch_matmul(ffn_gate_buf_, n, lw.ffn_down, lw.ffn_down_bias, proj_buf_);
	return rc;
}
/*
 * Token PLE of a Gemma 3n layer: first = corrected[active] * correct_scale, delta = post_norm(proj(gelu(inp_gate(first))
 * * ple)), added to the inactive streams 1 .. p - 1 of every enabled token (stream 0 is untouched).
 */
int HipBackend::g3n_ple(const HipLayerWeights &lw, uint32_t n, bool batched) const
{
	if (!lw.has_gemma4_ple || n == 0u || scope_gemma4_ple_all_disabled(n, batched))
		return 0;
	if (!gemma4_ple_buf_ || !gemma4_ple_gate_buf_ || gemma4_ple_tokens_ != n)
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	const uint32_t p = cfg_.altup_num_inputs;
	const uint32_t res_d = d * p;
	const uint32_t ple_d = cfg_.gemma4_ple_dim;
	const uint32_t n_local = static_cast<uint32_t>(layers_.size());
	const uint32_t local_idx = lw.layer_index - layer_start_;
	bool has_disabled_item = false;
	if (batched) {
		for (uint32_t t = 0u; t < n; t++) {
			if (scope_disable_lookup_item(t)) {
				has_disabled_item = true;
				break;
			}
		}
	}
	const uint32_t act_off = cfg_.altup_active_idx * d;
	/* Rows [t0, t0 + rows) of the layer state, one batched pass or one row at a time around disabled items. */
	auto run_rows = [&](uint32_t t0, uint32_t rows) -> int {
		void *h_rows =
			ptr_add_bytes(hidden_buf_, static_cast<size_t>(t0) * res_d * sizeof(float));
		void *ple_rows = ptr_add_bytes(gemma4_ple_buf_, static_cast<size_t>(t0) * n_local *
		                                                        ple_d * sizeof(float));
		int rc = g3n_extract(h_rows, g3n_tmp_buf_, nullptr, lw.altup_correct_scale, rows,
		                     res_d, act_off, d, 0u);
		if (rc == 0)
			rc = launch_matmul(g3n_tmp_buf_, rows, lw.gemma4_ple_inp_gate, nullptr,
			                   gemma4_ple_gate_buf_);
		if (rc == 0) {
			const uint64_t total = static_cast<uint64_t>(rows) * ple_d;
			rc = launch(fn_gelu_tanh_mul_,
			            static_cast<uint32_t>((total + 255ull) / 256ull), 1u, 256u, 0u,
			            gemma4_ple_gate_buf_, ple_rows, rows, ple_d, n_local,
			            local_idx);
		}
		if (rc == 0)
			rc = launch_matmul(gemma4_ple_gate_buf_, rows, lw.gemma4_ple_proj, nullptr,
			                   proj_buf_);
		if (rc == 0)
			rc = launch_rmsnorm(proj_buf_, 0u, lw.gemma4_ple_post_norm_w, proj_buf_,
			                    rows, d, cfg_.rms_eps);
		if (rc == 0)
			rc = launch(fn_g3n_ple_add_, rows, 1u, 256u, 0u, h_rows,
			            static_cast<const void *>(proj_buf_), rows, d, p);
		return rc;
	};
	if (!has_disabled_item)
		return run_rows(0u, n);
	for (uint32_t t = 0u; t < n; t++) {
		if (scope_disable_lookup_item(t))
			continue;
		const int rc = run_rows(t, 1u);
		if (rc != 0)
			return rc;
	}
	return 0;
}
/*
 * One Gemma 3n decoder layer over the [n][p * d_model] residual state in hidden_buf_: AltUp predict, input norm,
 * Laurel branch, attention (own or shared KV), Laurel combine, MLP, AltUp correct and the token PLE.
 */
int HipBackend::run_gemma3n_layer_impl(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
                                       uint32_t n, uint32_t slot_id, const uint32_t *batch_slots,
                                       const uint32_t *batch_positions,
                                       const GraphDecodeStep *ind) const
{
	if (!lw.has_altup || lw.kind != LayerKind::FullAttention || !g3n_pred_buf_ ||
	    !fn_g3n_predict_ || (lw.has_laurel && !lw.laurel_l.valid()))
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	const uint32_t p = cfg_.altup_num_inputs;
	const uint32_t act = cfg_.altup_active_idx;
	const uint32_t res_d = d * p;
	const uint64_t nd = static_cast<uint64_t>(n) * d;

	/* 1. AltUp predict over the streams; active_pred is the contiguous active stream of the prediction */
	int rc = g3n_extract(hidden_buf_, g3n_active_buf_, nullptr, nullptr, n, res_d, act * d, d,
	                     0u);
	if (rc == 0)
		rc = g3n_router_logits(g3n_active_buf_, lw, n);
	if (rc == 0)
		rc = launch(fn_g3n_predict_, n, 1u, 256u, 0u, hidden_buf_, g3n_logits_buf_,
		            lw.altup_predict_coef, g3n_pred_buf_, n, d, p);
	if (rc == 0)
		rc = g3n_extract(g3n_pred_buf_, g3n_active_buf_, nullptr, nullptr, n, res_d,
		                 act * d, d, 0u);
	/* 2. input norm of the active prediction and the Laurel low-rank branch on it */
	if (rc == 0)
		rc = launch_rmsnorm(g3n_active_buf_, 0u, lw.attn_norm_w, x_norm_buf_, n, d,
		                    cfg_.rms_eps);
	if (rc == 0 && lw.has_laurel) {
		rc = launch_matmul(x_norm_buf_, n, lw.laurel_l, nullptr, g3n_laurel_mid_buf_);
		if (rc == 0)
			rc = launch_matmul(g3n_laurel_mid_buf_, n, lw.laurel_r, nullptr,
			                   g3n_laurel_buf_);
	}
	/* 3. attention on the normed active prediction (proj_buf_ = attention output) */
	if (rc == 0) {
		rc = batch_slots
		             ? run_full_attention_batched(lw, st, batch_slots, batch_positions, n,
		                                          x_norm_buf_)
		             : run_full_attention(lw, st, pos, n, slot_id, false, ind, x_norm_buf_);
	}
	if (rc == 0 && lw.attn_post_norm_w)
		rc = launch_rmsnorm(proj_buf_, 0u, lw.attn_post_norm_w, proj_buf_, n, d,
		                    cfg_.rms_eps);
	/* 4. attn_laurel = ((active_pred + attn_out) + laurel_out) / sqrt(2), or the plain sum without Laurel */
	if (rc == 0) {
		void *laurel_raw = lw.has_laurel ? g3n_laurel_buf_ : nullptr;
		rc = launch(fn_g3n_laurel_, n, 1u, 256u, 0u, g3n_active_buf_, proj_buf_,
		            x_norm_buf_, laurel_raw, lw.laurel_post_norm_w, g3n_attn_buf_, n, d,
		            cfg_.rms_eps);
	}
	/* 5. MLP on the normed attn_laurel; activated = attn_laurel + post-normed MLP output */
	if (rc == 0)
		rc = launch_rmsnorm(g3n_attn_buf_, 0u, lw.ffn_norm_w, x_norm_buf_, n, d,
		                    cfg_.rms_eps);
	if (rc == 0)
		rc = g3n_ffn(lw, n);
	if (rc == 0 && lw.ffn_post_norm_w)
		rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n, d,
		                    cfg_.rms_eps);
	if (rc == 0)
		rc = launch_add_residual(g3n_attn_buf_, proj_buf_, static_cast<uint32_t>(nd));
	/* 6. AltUp correct writes the new residual state back into hidden_buf_ */
	if (rc == 0)
		rc = g3n_router_logits(g3n_attn_buf_, lw, n);
	if (rc == 0)
		rc = launch(fn_g3n_correct_, n, 1u, 256u, 0u, g3n_pred_buf_, g3n_attn_buf_,
		            g3n_logits_buf_, lw.altup_correct_coef, hidden_buf_, n, d, p, act);
	/* 7. token PLE into the inactive streams */
	if (rc == 0)
		rc = g3n_ple(lw, n, batch_slots != nullptr);
	return rc;
}
/* ------------------------------------------------------------------ */
/* mHC, PLE, QSA, Attention, DeltaNet, MoE sublayer helpers           */
/* ------------------------------------------------------------------ */

int HipBackend::launch_mhc_broadcast(void *emb, void *res_hc, uint32_t n_tokens) const
{
	uint32_t hc = cfg_.hc_mult;
	uint32_t d = cfg_.d_model;
	const uint32_t total = n_tokens * hc * d;
	if (total == 0u)
		return 0;
	return launch(fn_mhc_broadcast_, (total + 255u) / 256u, 1u, 256u, 0u, emb, res_hc, n_tokens,
	              hc, d);
}
int HipBackend::launch_mhc_rmsnorm(void *res_hc, uint32_t x_elem_offset, void *w_norm, void *xn,
                                   uint32_t n_tokens) const
{
	uint32_t hc = cfg_.hc_mult;
	uint32_t d = cfg_.d_model;
	float eps = cfg_.rms_eps;
	const unsigned int block = (d <= 128u) ? 128u : 256u;
	return launch(fn_mhc_rmsnorm_, n_tokens * hc, 1u, block, 0u, res_hc, w_norm, xn, n_tokens,
	              hc, d, eps, x_elem_offset);
}
int HipBackend::launch_mhc_mean_collapse(void *res_hc, void *out, uint32_t n_tokens) const
{
	uint32_t hc = cfg_.hc_mult;
	uint32_t d = cfg_.d_model;
	const uint32_t total = n_tokens * d;
	if (total == 0u)
		return 0;
	return launch(fn_mhc_mean_collapse_, (total + 255u) / 256u, 1u, 256u, 0u, res_hc, out,
	              n_tokens, hc, d);
}
int HipBackend::run_mhc_pre_mix(void *res_hc, uint32_t x_elem_offset, const HipMhcWeights &hc,
                                uint32_t n_tokens, void *mixed_out, void *inject_out) const
{
	uint32_t lr = hc.low_rank;
	uint32_t hc_mult = cfg_.hc_mult;
	uint32_t is_fused = hc.is_fused ? 1u : 0u;
	uint32_t has_inj = (inject_out != nullptr && (hc.is_fused || hc.inject.valid())) ? 1u : 0u;

	int rc = launch_mhc_rmsnorm(res_hc, x_elem_offset, hc.norm_w, mhc_xn_buf_, n_tokens);
	if (rc != 0)
		return rc;

	if (hc.is_fused) {
		rc = launch_matmul(mhc_xn_buf_, n_tokens, hc.down_inject, nullptr, mhc_fused_buf_);
		if (rc != 0)
			return rc;
		void *fused_p = mhc_fused_buf_;
		void *lo_p = mhc_lo_buf_;
		void *inj_p = inject_out ? inject_out : dummy_buf_;
		const uint32_t total = n_tokens * (lr + hc_mult);
		rc = launch(fn_mhc_scale_silu_, (total + 255u) / 256u, 1u, 256u, 0u, fused_p, lo_p,
		            inj_p, n_tokens, lr, hc_mult, is_fused, has_inj);
		if (rc != 0)
			return rc;
	} else {
		rc = launch_matmul(mhc_xn_buf_, n_tokens, hc.down, nullptr, mhc_lo_buf_);
		if (rc != 0)
			return rc;
		if (has_inj != 0u) {
			rc = launch_matmul(mhc_xn_buf_, n_tokens, hc.inject, nullptr, inject_out);
			if (rc != 0)
				return rc;
		}
		void *fused_p = dummy_buf_;
		void *lo_p = mhc_lo_buf_;
		void *inj_p = (has_inj != 0u) ? inject_out : dummy_buf_;
		const uint32_t total = n_tokens * (lr + (has_inj != 0u ? hc_mult : 0u));
		rc = launch(fn_mhc_scale_silu_, (total + 255u) / 256u, 1u, 256u, 0u, fused_p, lo_p,
		            inj_p, n_tokens, lr, hc_mult, is_fused, has_inj);
		if (rc != 0)
			return rc;
	}

	rc = launch_matmul(mhc_lo_buf_, n_tokens, hc.up, nullptr, mhc_gate_buf_);
	if (rc != 0)
		return rc;

	void *xn_p = mhc_xn_buf_;
	void *gate_p = mhc_gate_buf_;
	uint32_t d = cfg_.d_model;
	const uint32_t total = n_tokens * d;
	return launch(fn_mhc_mix_gated_, (total + 255u) / 256u, 1u, 256u, 0u, xn_p, gate_p,
	              mixed_out, n_tokens, hc_mult, d);
}
int HipBackend::run_mhc_post_combine(void *res_hc, void *block_out, void *inject,
                                     uint32_t n_tokens) const
{
	uint32_t hc = cfg_.hc_mult;
	uint32_t d = cfg_.d_model;
	const uint32_t total = n_tokens * hc * d;
	if (total == 0u)
		return 0;
	return launch(fn_mhc_post_combine_, (total + 255u) / 256u, 1u, 256u, 0u, res_hc, block_out,
	              inject, n_tokens, hc, d);
}
bool HipBackend::layer_uses_mhc(const HipLayerWeights &lw)
{
	return lw.hc_attn.valid || lw.glm5_hc_attn.valid;
}

} /* namespace cinder::hip_internal */
