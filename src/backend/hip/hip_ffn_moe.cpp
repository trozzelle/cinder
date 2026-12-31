/*
 * Cinder: backend/hip/hip_ffn_moe.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder::hip_internal
{

int HipBackend::run_pre_ffn_norm(const HipLayerWeights &lw, uint32_t n_tokens) const
{
	if (lw.glm5_hc_ffn.valid)
		return run_glm5_hc_pre(lw.glm5_hc_ffn, lw.ffn_norm_w, n_tokens);
	if (lw.hc_ffn.valid) {
		return run_mhc_pre_mix(hidden_buf_, 0u, lw.hc_ffn, n_tokens, x_norm_buf_,
		                       mhc_inject_buf_);
	}
	if (cfg_.use_layer_norm) {
		return launch_layernorm(hidden_buf_, lw.ffn_norm_w, lw.ffn_norm_b, x_norm_buf_,
		                        n_tokens, cfg_.d_model);
	}
	return launch_rmsnorm(hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_, n_tokens, cfg_.d_model,
	                      cfg_.rms_eps);
}
int HipBackend::run_post_ffn_residual(const HipLayerWeights &lw, uint32_t n_tokens,
                                      void *ffn_out) const
{
	if (lw.glm5_hc_ffn.valid)
		return run_glm5_hc_post(ffn_out, n_tokens);
	if (lw.hc_ffn.valid)
		return run_mhc_post_combine(hidden_buf_, ffn_out, mhc_inject_buf_, n_tokens);
	return launch_block_residual(hidden_buf_, ffn_out, n_tokens * cfg_.d_model);
}
int HipBackend::run_dense_swiglu_body(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
                                      void *x_in) const
{
	void *ffn_in = x_in ? x_in : x_norm_buf_;
	if (!lw.ffn_gate_up.valid() && !lw.ffn_gate.valid()) {
		/* 2-matrix non-gated ReLU^2 FFN (Nemotron-H): down(relu2(up(x))) */
		int rc = launch_matmul(ffn_in, n_tokens, lw.ffn_up, lw.ffn_up_bias, ffn_gate_buf_);
		if (rc == 0)
			rc = launch_relu2(ffn_gate_buf_,
			                  static_cast<uint64_t>(n_tokens) * lw.ffn_up.R);
		if (rc != 0)
			return rc;
		return launch_matmul(ffn_gate_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias,
		                     out_buf);
	}
	const uint32_t d_ff = lw.ffn_gate_up.valid() ? (lw.ffn_gate_up.R / 2u) : lw.ffn_gate.R;
	const uint64_t n_ff64 = static_cast<uint64_t>(n_tokens) * d_ff;
	const uint32_t n_ff = static_cast<uint32_t>(n_ff64);
	if (lw.ffn_gate_up.valid()) {
		if (!enc_gu_buf_)
			return -EINVAL;
		int rc = launch_matmul(ffn_in, n_tokens, lw.ffn_gate_up, lw.ffn_gate_up_bias,
		                       enc_gu_buf_);
		if (rc != 0)
			return rc;
		if (n_ff64 > 0u) {
			if (cfg_.ffn_act == FfnActivation::GptOssSwiGlu) {
				for (uint32_t t0 = 0u; t0 < n_tokens; t0 += 65535u) {
					const uint32_t rows = std::min(65535u, n_tokens - t0);
					void *gu_chunk = ptr_add_bytes(
						enc_gu_buf_, static_cast<size_t>(t0) * 2u * d_ff *
								     sizeof(float));
					void *out_chunk = ptr_add_bytes(
						ffn_gate_buf_,
						static_cast<size_t>(t0) * d_ff * sizeof(float));
					rc = launch(fn_gpt_oss_swiglu_fused_, (d_ff + 255u) / 256u,
					            rows, 256u, 0u, gu_chunk, out_chunk, rows, d_ff,
					            cfg_.swiglu_limit, cfg_.swiglu_alpha,
					            cfg_.swiglu_up_bias, 0u);
					if (rc != 0)
						return rc;
				}
			} else if (cfg_.ffn_act != FfnActivation::GeGluTanh &&
			           cfg_.ffn_act != FfnActivation::GeGluExact && cfg_.is_glm5() &&
			           cfg_.swiglu_limit > 0.0f) {
				for (uint32_t t0 = 0u; t0 < n_tokens; t0 += 65535u) {
					const uint32_t rows = std::min(65535u, n_tokens - t0);
					void *gu_chunk = ptr_add_bytes(
						enc_gu_buf_, static_cast<size_t>(t0) * 2u * d_ff *
								     sizeof(float));
					void *out_chunk = ptr_add_bytes(
						ffn_gate_buf_,
						static_cast<size_t>(t0) * d_ff * sizeof(float));
					rc = launch(fn_glm5_swiglu_fused_, (d_ff + 255u) / 256u,
					            rows, 256u, 0u, gu_chunk, out_chunk, rows, d_ff,
					            cfg_.swiglu_limit);
					if (rc != 0)
						return rc;
				}
			} else {
				const uint32_t mode =
					(cfg_.ffn_act == FfnActivation::GeGluExact)
						? 0u
						: ((cfg_.ffn_act == FfnActivation::GeGluTanh) ? 1u
				                                                              : 2u);
				rc = launch(fn_enc_geglu_,
				            static_cast<unsigned int>((n_ff64 + 255ull) / 256ull),
				            1u, 256u, 0u, enc_gu_buf_, enc_gu_buf_, ffn_gate_buf_,
				            n_tokens, d_ff, /*fused=*/1u, mode);
				if (rc != 0)
					return rc;
			}
		}
		return launch_matmul(ffn_gate_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias,
		                     out_buf);
	}

	int rc = -ENOTSUP;
	const bool geglu_tanh = (cfg_.ffn_act == FfnActivation::GeGluTanh);
	const bool geglu_exact = (cfg_.ffn_act == FfnActivation::GeGluExact);
	const bool gptoss_act = (cfg_.ffn_act == FfnActivation::GptOssSwiGlu);
	const bool has_gate_or_up_lora =
		has_active_lora_for_weight(&lw.ffn_gate) || has_active_lora_for_weight(&lw.ffn_up);
	if (cfg_.swiglu_limit <= 0.0f && n_ff > 0u && !geglu_tanh && !geglu_exact && !gptoss_act &&
	    !lw.ffn_gate_bias && !lw.ffn_up_bias && !has_gate_or_up_lora) {
		rc = quant_registry_.launch_gate_up_swiglu(quant_launch_ctx(), ffn_in, n_tokens,
		                                           lw.ffn_gate, lw.ffn_up, ffn_gate_buf_);
	}
	if (rc == -ENOTSUP) {
		rc = launch_matmul(ffn_in, n_tokens, lw.ffn_gate, lw.ffn_gate_bias, ffn_gate_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(ffn_in, n_tokens, lw.ffn_up, lw.ffn_up_bias, ffn_up_buf_);
		if (rc != 0)
			return rc;

		if (n_ff > 0u) {
			if (geglu_exact) {
				rc = launch(fn_enc_geglu_,
				            static_cast<unsigned int>((n_ff64 + 255ull) / 256ull),
				            1u, 256u, 0u, ffn_gate_buf_, ffn_up_buf_, ffn_gate_buf_,
				            n_tokens, d_ff, /*fused=*/0u,
				            /*mode=*/0u);
			} else if (gptoss_act) {
				rc = launch(fn_gpt_oss_swiglu_, (n_ff + 255u) / 256u, 1u, 256u, 0u,
				            ffn_gate_buf_, ffn_up_buf_, ffn_gate_buf_, n_ff,
				            cfg_.swiglu_limit, cfg_.swiglu_alpha,
				            cfg_.swiglu_up_bias);
			} else if (!geglu_tanh && cfg_.is_glm5() && cfg_.swiglu_limit > 0.0f) {
				/* GLM-5.3 clamps its dense SwiGLU like the experts': silu(min(gate, L)) * clamp(up, -L, L) */
				rc = launch(fn_mla_swiglu_limit_, (n_ff + 255u) / 256u, 1u, 256u,
				            0u, ffn_gate_buf_, ffn_up_buf_, ffn_gate_buf_, n_ff,
				            cfg_.swiglu_limit);
			} else {
				rc = launch(geglu_tanh ? fn_geglu_ : fn_swiglu_,
				            (n_ff + 255u) / 256u, 1u, 256u, 0u, ffn_gate_buf_,
				            ffn_up_buf_, ffn_gate_buf_, n_ff);
			}
			if (rc != 0)
				return rc;
		}
	} else if (rc != 0) {
		return rc;
	}

	return launch_matmul(ffn_gate_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias, out_buf);
}
int HipBackend::launch_moe_router_topk(const HipLayerWeights &lw, uint32_t n_tokens) const
{
	if (cfg_.uses_noaux_tc_router()) {
		/* DeepSeek / MiniMax-M2 noaux_tc (sigmoid + score-correction bias + group limit) or V2 softmax group-limited greedy */
		return launch(fn_moe_router_noaux_, n_tokens, 1u, 128u, 0u, moe_logits_buf_,
		              lw.moe_router_bias ? lw.moe_router_bias : dummy_buf_,
		              moe_exp_ids_buf_, moe_exp_weights_buf_, n_tokens, cfg_.n_experts,
		              cfg_.n_experts_used, cfg_.n_group, cfg_.topk_group,
		              cfg_.norm_topk_prob ? 1u : 0u, cfg_.moe_router_sigmoid ? 1u : 0u,
		              lw.moe_router_bias ? 1u : 0u, cfg_.routed_scaling_factor);
	}

	void *logits = moe_logits_buf_;
	void *ids = moe_exp_ids_buf_;
	void *wts = moe_exp_weights_buf_;
	uint32_t n_exp = cfg_.n_experts;
	uint32_t top_k = cfg_.n_experts_used;
	uint32_t norm_w = (cfg_.moe_router_sigmoid ? cfg_.norm_topk_prob : cfg_.expert_weights_norm)
	                          ? 1u
	                          : 0u;
	float wscale = cfg_.expert_weights_scale;
	uint32_t softmax_after_topk = cfg_.moe_softmax_after_topk ? 1u : 0u;
	uint32_t sigmoid = cfg_.moe_router_sigmoid ? 1u : 0u;

	void *per_exp_scale = lw.moe_per_expert_scale;
	const unsigned int sh = align16_u32(static_cast<size_t>(n_exp) * sizeof(float));
	return launch(fn_moe_router_, n_tokens, 1u, 128u, sh, logits, ids, wts, n_tokens, n_exp,
	              top_k, norm_w, wscale, softmax_after_topk, sigmoid, per_exp_scale);
}
int HipBackend::run_moe_router_logits_and_topk(const HipLayerWeights &lw, void *router_in,
                                               uint32_t n_tokens, void *scaled_scratch) const
{
	void *eff_in = router_in;
	int rc = 0;
	if (cfg_.moe_router_rms_scale) {
		if (!scaled_scratch || !lw.moe_router_scale)
			return -EINVAL;
		const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(cfg_.d_model));
		const unsigned int block = (cfg_.d_model <= 128u) ? 128u : 256u;
		rc = launch(fn_rmsnorm_unit_scale_, n_tokens, 1u, block, 0u, router_in,
		            lw.moe_router_scale, scaled_scratch, n_tokens, cfg_.d_model,
		            cfg_.rms_eps, inv_sqrt_d);
		if (rc != 0)
			return rc;
		eff_in = scaled_scratch;
	}
	void *router_bias = (cfg_.moe_router_bias_pre_gate && lw.moe_router_bias)
	                            ? lw.moe_router_bias
	                            : nullptr;
	rc = launch_matmul(eff_in, n_tokens, lw.ffn_gate_inp, router_bias, moe_logits_buf_);
	if (rc != 0)
		return rc;
	return launch_moe_router_topk(lw, n_tokens);
}
/*
 * Device view of one local expert of an expert tensor as an ordinary matrix: every plane advances by its expert stride and
 * nothing is copied, so the registry's matmul serves it whatever the quantization. (A fused gate_up tensor yields the
 * [gate | up] matrix of 2 * d_ff_expert rows.)
 */
int HipBackend::expert_weight_view(const HipExpertWeight &ew, uint32_t local, HipWeight &out) const
{
	out = HipWeight{};
	if (!ew.valid() || local >= ew.n_local)
		return -EINVAL;
	out.format = ew.format;
	out.type = ew.type;
	out.n_planes = ew.n_planes;
	out.bits = ew.bits;
	out.group_size = ew.group_size;
	out.format_flags = ew.format_flags;
	out.format_meta[0] = ew.format_meta[0];
	out.format_meta[1] = ew.format_meta[1];
	out.K = ew.K;
	out.R = ew.R;
	for (uint32_t p = 0u; p < ew.n_planes; p++) {
		out.plane_dtypes[p] = ew.plane_dtypes[p];
		out.plane_layouts[p] = ew.plane_layouts[p];
		out.row_bytes[p] = ew.row_bytes[p];
		out.plane_bytes[p] = static_cast<size_t>(
			ew.expert_stride[p] > 0u ? ew.expert_stride[p] : ew.plane_bytes[p]);
		out.tile_r[p] = ew.tile_r[p];
		out.tile_k[p] = ew.tile_k[p];
		out.tile_row_phase[p] = 0u;
		out.bufs[p] =
			ptr_add_bytes(ew.bufs[p], static_cast<size_t>(ew.expert_stride[p]) * local);
	}
	return 0;
}
int HipBackend::run_shared_expert_add(const HipLayerWeights &lw, uint32_t n_tokens, void *moe_out,
                                      bool fuse_hidden_residual, void *next_norm_w,
                                      void *x_in) const
{
	void *shexp_in = x_in ? x_in : x_norm_buf_;
	const uint32_t d_sh = lw.shared_non_gated
	                              ? lw.ffn_up_shexp.R
	                              : (lw.has_fused_shexp_gu ? (lw.ffn_gate_up_shexp.R / 2u)
	                                                       : lw.ffn_gate_shexp.R);
	const uint32_t n_sh = n_tokens * d_sh;

	int rc = -ENOTSUP;
	if (lw.shared_non_gated) {
		/* 2-matrix ReLU^2 shared expert: down(relu2(up(x))) */
		rc = launch_matmul(shexp_in, n_tokens, lw.ffn_up_shexp, nullptr, shexp_gate_buf_);
		if (rc == 0)
			rc = launch_relu2(shexp_gate_buf_, n_sh);
		if (rc != 0)
			return rc;
	} else if (!lw.has_fused_shexp_gu && cfg_.swiglu_limit <= 0.0f && n_sh > 0u) {
		rc = quant_registry_.launch_gate_up_swiglu(quant_launch_ctx(), shexp_in, n_tokens,
		                                           lw.ffn_gate_shexp, lw.ffn_up_shexp,
		                                           shexp_gate_buf_);
	}
	if (rc == -ENOTSUP && !lw.shared_non_gated) {
		if (lw.has_fused_shexp_gu) {
			rc = launch_matmul_split_pair(shexp_in, n_tokens, lw.ffn_gate_up_shexp,
			                              d_sh, d_sh, shexp_gate_buf_, shexp_up_buf_);
			if (rc != 0)
				return rc;
		} else {
			rc = launch_matmul(shexp_in, n_tokens, lw.ffn_gate_shexp, nullptr,
			                   shexp_gate_buf_);
			if (rc != 0)
				return rc;
			rc = launch_matmul(shexp_in, n_tokens, lw.ffn_up_shexp, nullptr,
			                   shexp_up_buf_);
			if (rc != 0)
				return rc;
		}
		if (n_sh > 0u) {
			void *gp = shexp_gate_buf_;
			void *up = shexp_up_buf_;
			void *op = shexp_gate_buf_;
			uint32_t c = n_sh;
			if (cfg_.swiglu_limit > 0.0f) {
				/* DeepSeek-family activation limit: silu(min(gate, L)) * clamp(up, -L, L) */
				float limit = cfg_.swiglu_limit;
				rc = launch(fn_mla_swiglu_limit_, (c + 255u) / 256u, 1u, 256u, 0u,
				            gp, up, op, c, limit);
			} else {
				rc = launch(fn_swiglu_, (c + 255u) / 256u, 1u, 256u, 0u, gp, up, op,
				            c);
			}
			if (rc != 0)
				return rc;
		}
	} else if (rc != 0) {
		return rc;
	}
	rc = launch_matmul(shexp_gate_buf_, n_tokens, lw.ffn_down_shexp, nullptr, shexp_out_buf_);
	if (rc != 0)
		return rc;

	void *xn = shexp_in;
	void *gw = lw.ffn_gate_inp_shexp ? lw.ffn_gate_inp_shexp : dummy_buf_;
	void *so = shexp_out_buf_;
	uint32_t dm = cfg_.d_model;
	uint32_t hgat = lw.ffn_gate_inp_shexp ? 1u : 0u;
	if (fuse_hidden_residual && next_norm_w && fn_shexp_gate_add_res_rmsnorm_) {
		void *hid = hidden_buf_;
		float eps = cfg_.rms_eps;
		return launch(fn_shexp_gate_add_res_rmsnorm_, n_tokens, 1u, 256u, 0u, xn, gw, so,
		              moe_out, hid, next_norm_w, n_tokens, dm, hgat, eps);
	}
	if (fuse_hidden_residual && fn_shexp_gate_add_res_) {
		void *hid = hidden_buf_;
		return launch(fn_shexp_gate_add_res_, n_tokens, 1u, 256u, 0u, xn, gw, so, moe_out,
		              hid, n_tokens, dm, hgat);
	}
	return launch(fn_shexp_gate_add_, n_tokens, 1u, 256u, 0u, xn, gw, so, moe_out, n_tokens, dm,
	              hgat);
}
int HipBackend::read_back_moe_routing(uint32_t n_tokens, bool batched,
                                      std::vector<int32_t> &ids_out,
                                      std::vector<float> &wts_out) const
{
	const size_t top_k = cfg_.n_experts_used;
	const size_t row0 = batched ? 0u : static_cast<size_t>(n_tokens - 1u);
	const size_t n_rows = batched ? static_cast<size_t>(n_tokens) : 1u;
	const size_t total = n_rows * top_k;
	ids_out.resize(total);
	wts_out.resize(total);
	int rc = memcpy_async(ids_out.data(),
	                      ptr_add_bytes(moe_exp_ids_buf_, row0 * top_k * sizeof(int32_t)),
	                      total * sizeof(int32_t), kHipMemcpyDeviceToHost);
	if (rc == 0)
		rc = memcpy_async(wts_out.data(),
		                  ptr_add_bytes(moe_exp_weights_buf_, row0 * top_k * sizeof(float)),
		                  total * sizeof(float), kHipMemcpyDeviceToHost);
	if (rc != 0) {
		(void)sync_impl();
		return rc;
	}
	return sync_impl();
}

} /* namespace cinder::hip_internal */
