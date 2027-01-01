/*
 * Cinder: backend/hip/hip_encoder.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "core/model_config.h"
#include "formats/encoder_model.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cinder::hip_internal
{

bool HipBackend::enc_type_ids_wanted() const
{
	return !experts_only_ && token_type_embd_ != nullptr;
}
uint32_t HipBackend::enc_act_mode(FfnActivation a)
{
	switch (a) {
	case FfnActivation::GeluExact:
	case FfnActivation::GeGluExact:
		return 0u;
	case FfnActivation::GeluTanh:
	case FfnActivation::GeGluTanh:
		return 1u;
	case FfnActivation::SwiGlu:
	case FfnActivation::GptOssSwiGlu:
	case FfnActivation::ReLU2:
		break;
	}
	return 2u;
}
/* LayerNorm of n_rows rows of dim; out may alias x; w / bias may be null. */
int HipBackend::launch_layernorm(void *x, void *w, void *bias, void *out, uint32_t n_rows,
                                 uint32_t dim) const
{
	if (n_rows == 0u || dim == 0u)
		return 0;
	const float eps = cfg_.rms_eps;
	return launch(fn_enc_layernorm_, n_rows, 1u, 256u, 0u, x, w, bias, out, n_rows, dim, eps);
}
/* In-place per-head no-bias LayerNorm with 2D [n_heads, head_dim] weight. */
int HipBackend::launch_layernorm_heads_2d(void *x, void *w, uint32_t n_tokens, uint32_t n_heads,
                                          uint32_t head_dim) const
{
	const uint64_t total_rows = static_cast<uint64_t>(n_tokens) * n_heads;
	if (total_rows == 0u || head_dim == 0u)
		return 0;
	if (total_rows > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	return launch(fn_enc_layernorm_heads_2d_, static_cast<unsigned int>(total_rows), 1u, 256u,
	              0u, x, w, n_tokens, n_heads, head_dim, cfg_.rms_eps);
}
/* Output norm: no-bias / optional-bias LayerNorm when use_layer_norm, else RMSNorm. */
int HipBackend::launch_output_norm(void *x, uint32_t x_elem_offset, void *out,
                                   uint32_t n_rows) const
{
	if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
		return launch_layernorm(
			ptr_add_bytes(x, static_cast<size_t>(x_elem_offset) * sizeof(float)),
			output_norm_w_, output_norm_b_, out, n_rows, cfg_.d_model);
	}
	return launch_rmsnorm(x, x_elem_offset, output_norm_w_, out, n_rows, cfg_.d_model,
	                      cfg_.rms_eps);
}
/* Encoder pre-norm: LayerNorm (+ optional bias) or RMSNorm, per the model's norm family. */
int HipBackend::launch_enc_norm(void *x, void *w, void *bias, void *out, uint32_t n_rows,
                                uint32_t dim) const
{
	if (cfg_.encoder.use_layer_norm)
		return launch_layernorm(x, w, bias, out, n_rows, dim);
	return launch_rmsnorm(x, 0u, w, out, n_rows, dim, cfg_.rms_eps);
}
/* Final output_norm of the encoder hidden rows into x_norm_buf_ (no norm: a plain copy). */
int HipBackend::run_enc_final_norm(uint32_t n_tokens)
{
	const uint32_t d = cfg_.d_model;
	if (!output_norm_w_)
		return memcpy_async(x_norm_buf_, hidden_buf_,
		                    static_cast<size_t>(n_tokens) * d * sizeof(float),
		                    kHipMemcpyDeviceToDevice);
	return launch_enc_norm(hidden_buf_, output_norm_w_, output_norm_b_, x_norm_buf_, n_tokens,
	                       d);
}
/*
 * Token embedding lookup (through the quantization registry) followed by the encoder embedding stage on the
 * device: h = h * embed_scale + position_embd[pos_offset + t] + token_type_embd[type_id], then the optional
 * embedding LayerNorm (BERT / XLM-R / ModernBERT).
 */
int HipBackend::embed_tokens_with_types(const int32_t *token_ids, const int32_t *token_type_ids,
                                        uint32_t n_tokens)
{
	if (!has_embed_ || !token_ids || n_tokens == 0u || !token_embd_.valid())
		return -EINVAL;
	if (!enc_embed_extras_)
		return embed_tokens_base(token_ids, n_tokens);
	const uint32_t d = cfg_.d_model;
	if (position_embd_ &&
	    static_cast<uint64_t>(cfg_.encoder.pos_embd_offset) + n_tokens > position_rows_)
		return -EINVAL;
	if (token_type_embd_ && token_type_ids) {
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (token_type_ids[t] < 0 ||
			    static_cast<uint64_t>(token_type_ids[t]) >= type_rows_)
				return -EINVAL;
		}
	}

	int rc = embed_tokens_base(token_ids, n_tokens);
	if (rc != 0)
		return rc;

	void *dev_types = nullptr;
	if (token_type_embd_ && token_type_ids) {
		if (type_ids_pending_) {
			rc = sync();
			if (rc != 0)
				return rc;
		}
		host_type_ids_.assign(token_type_ids, token_type_ids + n_tokens);
		rc = memcpy_async(enc_type_ids_buf_, host_type_ids_.data(),
		                  static_cast<size_t>(n_tokens) * sizeof(int32_t),
		                  kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		type_ids_pending_ = true;
		dev_types = enc_type_ids_buf_;
	}

	if (position_embd_ || token_type_embd_ || cfg_.encoder.embed_scale != 1.0f) {
		const uint64_t total = static_cast<uint64_t>(n_tokens) * d;
		const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
		const uint32_t pos_off = cfg_.encoder.pos_embd_offset;
		const float scale = cfg_.encoder.embed_scale;
		rc = launch(fn_enc_pos_type_, blocks, 1u, 256u, 0u, hidden_buf_, position_embd_,
		            token_type_embd_, dev_types, n_tokens, d, pos_off, scale);
		if (rc != 0)
			return rc;
	}
	if (token_embd_norm_w_)
		rc = launch_layernorm(hidden_buf_, token_embd_norm_w_, token_embd_norm_b_,
		                      hidden_buf_, n_tokens, d);
	return rc;
}
/*
 * Bidirectional encoder layers over the whole sequence (no KV cache): BERT / XLM-R (post-norm LayerNorm, biases),
 * ModernBERT (pre-norm, fused Wqkv + Wi, dual-theta NeoX RoPE, global + local sliding window) and bidirectional
 * EmbeddingGemma (four RMSNorms, QK-norm, dual-theta NeoX RoPE, global + local sliding window). Every projection
 * goes through the quantization registry's FP32-activation matmul, so embeddings never stage through FP16 tiles.
 */
int HipBackend::run_bidir_layers_hip(uint32_t layer_start, uint32_t layer_end, uint32_t n_tokens)
{
	const uint32_t d = cfg_.d_model;
	const uint32_t H = cfg_.n_heads;
	const uint32_t KV = cfg_.n_kv_heads;
	const uint32_t HD = cfg_.head_dim;
	if (KV == 0u || (H % KV) != 0u || HD == 0u || HD > 256u)
		return -EINVAL;
	if (!q_raw_buf_ || !k_buf_ || !v_buf_ || !attn_out_buf_ || !x_norm_buf_ || !proj_buf_ ||
	    !hidden_buf_)
		return -EINVAL;

	const bool post_norm = cfg_.encoder.post_norm;
	const bool post_sub = cfg_.encoder.has_post_sublayer_norm;
	const uint32_t act_mode = enc_act_mode(cfg_.encoder.ffn_act);
	const float scale = (cfg_.encoder.attn_scale_override > 0.0f)
	                            ? cfg_.encoder.attn_scale_override
	                            : (1.0f / std::sqrt(static_cast<float>(HD)));
	const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : HD;
	const uint32_t neox = cfg_.rope_neox ? 1u : 0u;
	const uint32_t n_d = n_tokens * d;

	for (uint32_t l = layer_start; l < layer_end; l++) {
		const size_t idx = l - layer_start_;
		const HipLayerWeights &lw = layers_[idx];
		const HipLayerState &st = states_[idx];
		int rc = 0;

		/* Attention sublayer */
		void *attn_in = hidden_buf_;
		if (!post_norm && lw.attn_norm_w) {
			rc = launch_enc_norm(hidden_buf_, lw.attn_norm_w, lw.attn_norm_b,
			                     x_norm_buf_, n_tokens, d);
			if (rc != 0)
				return rc;
			attn_in = x_norm_buf_;
		}
		if (lw.has_fused_qkv) {
			if (!fused_qkv_buf_ || !fn_split_qkv_)
				return -EINVAL;
			const uint32_t q_dim = H * HD;
			const uint32_t kv_dim = KV * HD;
			rc = launch_matmul_fp32(attn_in, n_tokens, lw.attn_qkv_full,
			                        lw.attn_qkv_bias, fused_qkv_buf_);
			if (rc != 0)
				return rc;
			const uint64_t total = static_cast<uint64_t>(n_tokens) *
			                       (static_cast<uint64_t>(q_dim) +
			                        2ull * static_cast<uint64_t>(kv_dim));
			if (total > 0u) {
				const unsigned int grid_x =
					static_cast<unsigned int>((total + 255ull) / 256ull);
				rc = launch(fn_split_qkv_, grid_x, 1u, 256u, 0u, fused_qkv_buf_,
				            q_raw_buf_, k_buf_, v_buf_, n_tokens, q_dim, kv_dim);
				if (rc != 0)
					return rc;
			}
		} else if ((rc = launch_matmul_fp32(attn_in, n_tokens, lw.attn_q, lw.attn_q_bias,
		                                    q_raw_buf_)) != 0 ||
		           (rc = launch_matmul_fp32(attn_in, n_tokens, lw.attn_k, lw.attn_k_bias,
		                                    k_buf_)) != 0 ||
		           (rc = launch_matmul_fp32(attn_in, n_tokens, lw.attn_v, lw.attn_v_bias,
		                                    v_buf_)) != 0) {
			return rc;
		}
		if (lw.attn_q_norm_w &&
		    (rc = launch_rmsnorm(q_raw_buf_, 0u, lw.attn_q_norm_w, q_raw_buf_, n_tokens * H,
		                         HD, cfg_.rms_eps)) != 0)
			return rc;
		if (lw.attn_k_norm_w && (rc = launch_rmsnorm(k_buf_, 0u, lw.attn_k_norm_w, k_buf_,
		                                             n_tokens * KV, HD, cfg_.rms_eps)) != 0)
			return rc;
		if (cfg_.encoder.use_rope) {
			const void *tbl = rope_table_for(st);
			const float ms = rope_mscale_for(st);
			if (!tbl)
				return -EINVAL;
			if ((rc = launch_rope(q_raw_buf_, n_tokens, H, HD, rdim, 0u, neox, false,
			                      tbl, ms)) != 0 ||
			    (rc = launch_rope(k_buf_, n_tokens, KV, HD, rdim, 0u, neox, false, tbl,
			                      ms)) != 0)
				return rc;
		}

		const uint32_t swa_r = encoder_swa_radius(cfg_, l);
		rc = launch(fn_enc_attn_, n_tokens, H, 128u, 0u, q_raw_buf_, k_buf_, v_buf_,
		            attn_out_buf_, n_tokens, H, KV, HD, scale, swa_r);
		if (rc != 0)
			return rc;
		rc = launch_matmul_fp32(attn_out_buf_, n_tokens, lw.attn_output,
		                        lw.attn_output_bias, proj_buf_);
		if (rc != 0)
			return rc;
		if (post_norm) {
			if ((rc = launch_add_residual(hidden_buf_, proj_buf_, n_d)) != 0 ||
			    (rc = launch_layernorm(hidden_buf_, lw.attn_post_norm_w,
			                           lw.attn_post_norm_b, hidden_buf_, n_tokens,
			                           d)) != 0)
				return rc;
		} else {
			if (post_sub && lw.attn_post_norm_w &&
			    (rc = launch_rmsnorm(proj_buf_, 0u, lw.attn_post_norm_w, proj_buf_,
			                         n_tokens, d, cfg_.rms_eps)) != 0)
				return rc;
			if ((rc = launch_add_residual(hidden_buf_, proj_buf_, n_d)) != 0)
				return rc;
		}

		/* FFN sublayer */
		void *ffn_in = hidden_buf_;
		if (!post_norm && lw.ffn_norm_w) {
			rc = launch_enc_norm(hidden_buf_, lw.ffn_norm_w, lw.ffn_norm_b, x_norm_buf_,
			                     n_tokens, d);
			if (rc != 0)
				return rc;
			ffn_in = x_norm_buf_;
		}
		const uint32_t d_ff = lw.ffn_down.K;
		void *act = nullptr;
		if (lw.ffn_gate_up.valid()) {
			if (!enc_gu_buf_)
				return -EINVAL;
			if ((rc = launch_matmul_fp32(ffn_in, n_tokens, lw.ffn_gate_up,
			                             lw.ffn_gate_up_bias, enc_gu_buf_)) != 0)
				return rc;
			const uint64_t total = static_cast<uint64_t>(n_tokens) * d_ff;
			const uint32_t fused = 1u;
			rc = launch(fn_enc_geglu_, static_cast<uint32_t>((total + 255u) / 256u), 1u,
			            256u, 0u, enc_gu_buf_, enc_gu_buf_, ffn_gate_buf_, n_tokens,
			            d_ff, fused, act_mode);
			act = ffn_gate_buf_;
		} else if (!lw.ffn_gate.valid()) {
			if ((rc = launch_matmul_fp32(ffn_in, n_tokens, lw.ffn_up, lw.ffn_up_bias,
			                             ffn_up_buf_)) != 0)
				return rc;
			const uint32_t count = n_tokens * d_ff;
			rc = launch(fn_enc_gelu_, (count + 255u) / 256u, 1u, 256u, 0u, ffn_up_buf_,
			            count, act_mode);
			act = ffn_up_buf_;
		} else {
			if ((rc = launch_matmul_fp32(ffn_in, n_tokens, lw.ffn_gate,
			                             lw.ffn_gate_bias, ffn_gate_buf_)) != 0 ||
			    (rc = launch_matmul_fp32(ffn_in, n_tokens, lw.ffn_up, lw.ffn_up_bias,
			                             ffn_up_buf_)) != 0)
				return rc;
			const uint64_t total = static_cast<uint64_t>(n_tokens) * d_ff;
			const uint32_t fused = 0u;
			rc = launch(fn_enc_geglu_, static_cast<uint32_t>((total + 255u) / 256u), 1u,
			            256u, 0u, ffn_gate_buf_, ffn_up_buf_, ffn_gate_buf_, n_tokens,
			            d_ff, fused, act_mode);
			act = ffn_gate_buf_;
		}
		if (rc != 0)
			return rc;
		rc = launch_matmul_fp32(act, n_tokens, lw.ffn_down, lw.ffn_down_bias, proj_buf_);
		if (rc != 0)
			return rc;
		if (post_norm) {
			if ((rc = launch_add_residual(hidden_buf_, proj_buf_, n_d)) != 0 ||
			    (rc = launch_layernorm(hidden_buf_, lw.ffn_post_norm_w,
			                           lw.ffn_post_norm_b, hidden_buf_, n_tokens, d)) !=
			            0)
				return rc;
		} else {
			if (post_sub && lw.ffn_post_norm_w &&
			    (rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_,
			                         n_tokens, d, cfg_.rms_eps)) != 0)
				return rc;
			if ((rc = launch_add_residual(hidden_buf_, proj_buf_, n_d)) != 0)
				return rc;
		}
	}
	return 0;
}

} /* namespace cinder::hip_internal */
