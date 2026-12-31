/*
 * Cinder: modalities/tts/core/hip/tts_hip_talker.cpp
 */

#include "modalities/tts/core/hip/internal/tts_hip_impl.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{
namespace tts_hip_detail
{

int HipTtsBackend::talker_forward(const float *inputs_embeds, uint32_t n_tokens, uint32_t start_pos,
                                  std::vector<float> &out_last_hidden,
                                  std::vector<float> &out_logits, std::string *err)
{
	out_last_hidden.clear();
	out_logits.clear();
	if (!initialized_) {
		set_err(err, "HipTtsBackend: not initialized");
		return -EINVAL;
	}
	if (!inputs_embeds || n_tokens == 0u) {
		set_err(err, "HipTtsBackend::talker_forward invalid input");
		return -EINVAL;
	}
	if (static_cast<uint64_t>(start_pos) + n_tokens > cfg_.max_position_embeddings) {
		set_err(err, "HipTtsBackend::talker_forward exceeds "
		             "max_position_embeddings");
		return -EINVAL;
	}

	const int rc = talker_forward_impl(inputs_embeds, n_tokens, start_pos, out_last_hidden,
	                                   out_logits, err);
	const int src = sync();
	if (rc != 0) {
		out_last_hidden.clear();
		out_logits.clear();
		return rc;
	}
	if (src != 0) {
		out_last_hidden.clear();
		out_logits.clear();
		set_err(err, "HipTtsBackend: HIP stream synchronize failed");
		return src;
	}
	talker_kv_len_ = std::max<uint32_t>(talker_kv_len_, start_pos + n_tokens);
	return 0;
}

int HipTtsBackend::code_predictor_step(const float *inputs_embeds, uint32_t n_tokens,
                                       uint32_t start_pos, uint32_t group_idx,
                                       std::vector<float> &out_logits, std::string *err)
{
	out_logits.clear();
	if (!initialized_) {
		set_err(err, "HipTtsBackend: not initialized");
		return -EINVAL;
	}
	if (!inputs_embeds || n_tokens == 0u) {
		set_err(err, "HipTtsBackend::code_predictor_step invalid input");
		return -EINVAL;
	}
	if (static_cast<uint64_t>(start_pos) + n_tokens > kCodePredictorMaxTokens) {
		set_err(err, "HipTtsBackend::code_predictor_step exceeds 64-token limit");
		return -EINVAL;
	}
	if (group_idx >= cfg_.num_code_groups - 1u) {
		set_err(err, "HipTtsBackend::code_predictor_step group_idx out of range");
		return -EINVAL;
	}

	const int rc = code_predictor_step_impl(inputs_embeds, n_tokens, start_pos, group_idx,
	                                        out_logits, err);
	const int src = sync();
	if (rc != 0) {
		out_logits.clear();
		return rc;
	}
	if (src != 0) {
		out_logits.clear();
		set_err(err, "HipTtsBackend: HIP stream synchronize failed");
		return src;
	}
	return 0;
}

unsigned int HipTtsBackend::blocks_for(uint64_t n)
{
	return static_cast<unsigned int>((n + 255u) / 256u);
}

int HipTtsBackend::rmsnorm(const void *x, const DevVec &w, void *out, uint32_t rows, uint32_t dim,
                           float eps)
{
	if (rows == 0u)
		return 0;
	return launch(fn_.rmsnorm, rows, 1u, 256u, x, static_cast<const void *>(w.p), out, rows,
	              dim, eps);
}

int HipTtsBackend::linear_f16(const void *x, uint32_t rows, const DevLinearF16 &lin, void *y,
                              bool add_residual)
{
	if (rows == 0u)
		return 0;
	const uint32_t has_bias = lin.b.p != nullptr ? 1u : 0u;
	const uint32_t res_u32 = add_residual ? 1u : 0u;
	if (rows == 1u) {
		return launch(fn_.gemv_f16, (lin.w.rows + 7u) / 8u, 1u, 256u, x,
		              static_cast<const void *>(lin.w.w),
		              static_cast<const void *>(lin.b.p), y, lin.w.rows, lin.w.cols,
		              has_bias, res_u32);
	}
	return launch(fn_.gemm_f16, (lin.w.rows + 63u) / 64u, (rows + 63u) / 64u, 128u, x,
	              static_cast<const void *>(lin.w.w), static_cast<const void *>(lin.b.p), y,
	              rows, lin.w.rows, lin.w.cols, has_bias, res_u32);
}

int HipTtsBackend::linear_f32(const void *x, uint32_t rows, const DevLinearF32 &lin, void *y,
                              bool add_residual)
{
	if (rows == 0u)
		return 0;
	const uint32_t has_bias = lin.b.p != nullptr ? 1u : 0u;
	const uint32_t res_u32 = add_residual ? 1u : 0u;
	return launch(fn_.gemm_f32, (lin.w.rows + 31u) / 32u, (rows + 31u) / 32u, 256u, x,
	              static_cast<const void *>(lin.w.w), static_cast<const void *>(lin.b.p), y,
	              rows, lin.w.rows, lin.w.cols, has_bias, res_u32);
}

int HipTtsBackend::run_qwen3_layer_f16(const DevQwen3LayerF16 &lw, uint32_t n_tokens,
                                       uint32_t start_pos, uint32_t hidden, uint32_t n_heads,
                                       uint32_t n_kv_heads, uint32_t head_dim, uint32_t inter,
                                       float rms_eps, const DevVec &inv_freq, void *h,
                                       void *k_cache, void *v_cache, void *norm_buf, void *q_buf,
                                       void *k_buf, void *attn_buf, void *gate_buf, void *up_buf)
{
	const uint32_t kv_dim = n_kv_heads * head_dim;
	const uint32_t kv_len = start_pos + n_tokens;
	void *v_dst = static_cast<uint8_t *>(v_cache) +
	              static_cast<size_t>(start_pos) * kv_dim * sizeof(float);

	int rc = rmsnorm(h, lw.input_ln, norm_buf, n_tokens, hidden, rms_eps);
	if (rc == 0)
		rc = linear_f16(norm_buf, n_tokens, lw.q_proj, q_buf);
	if (rc == 0)
		rc = linear_f16(norm_buf, n_tokens, lw.k_proj, k_buf);
	if (rc == 0)
		rc = linear_f16(norm_buf, n_tokens, lw.v_proj, v_dst);
	if (rc == 0) {
		/* Talker & CodePredictor 1D RoPE both use NeoX half-split rotate_half. */
		rc = launch(fn_.qk_norm_rope, n_tokens, n_heads + n_kv_heads, 256u, q_buf,
		            static_cast<const void *>(k_buf), k_cache,
		            static_cast<const void *>(lw.q_norm.p),
		            static_cast<const void *>(lw.k_norm.p),
		            static_cast<const void *>(inv_freq.p), n_tokens, start_pos, n_heads,
		            n_kv_heads, head_dim, rms_eps, 0u);
	}
	if (rc == 0) {
		rc = launch(fn_.gqa_attn, n_tokens, n_heads, 256u, static_cast<const void *>(q_buf),
		            static_cast<const void *>(k_cache), static_cast<const void *>(v_cache),
		            attn_buf, n_tokens, start_pos, kv_len, n_heads, n_kv_heads, head_dim,
		            0u);
	}
	if (rc == 0)
		rc = linear_f16(attn_buf, n_tokens, lw.o_proj, h, true);
	if (rc == 0)
		rc = rmsnorm(h, lw.post_attn_ln, norm_buf, n_tokens, hidden, rms_eps);
	if (rc == 0)
		rc = linear_f16(norm_buf, n_tokens, lw.gate_proj, gate_buf);
	if (rc == 0)
		rc = linear_f16(norm_buf, n_tokens, lw.up_proj, up_buf);
	if (rc == 0) {
		const uint64_t mid_elems = static_cast<uint64_t>(n_tokens) * inter;
		rc = launch(fn_.swiglu, blocks_for(mid_elems), 1u, 256u,
		            static_cast<const void *>(gate_buf), static_cast<const void *>(up_buf),
		            gate_buf, mid_elems);
	}
	if (rc == 0)
		rc = linear_f16(gate_buf, n_tokens, lw.down_proj, h, true);
	return rc;
}

int HipTtsBackend::run_qwen3_layer_f32(const DevQwen3LayerF32 &lw, uint32_t n_tokens,
                                       uint32_t hidden, uint32_t n_heads, uint32_t n_kv_heads,
                                       uint32_t head_dim, uint32_t inter, float rms_eps,
                                       const DevVec &inv_freq, uint32_t sliding_window, void *h,
                                       void *k_cache, void *v_cache, void *norm_buf, void *q_buf,
                                       void *k_buf, void *attn_buf, void *proj_buf, void *gate_buf,
                                       void *up_buf)
{
	int rc = rmsnorm(h, lw.input_ln, norm_buf, n_tokens, hidden, rms_eps);
	if (rc == 0)
		rc = linear_f32(norm_buf, n_tokens, lw.q_proj, q_buf);
	if (rc == 0)
		rc = linear_f32(norm_buf, n_tokens, lw.k_proj, k_buf);
	if (rc == 0)
		rc = linear_f32(norm_buf, n_tokens, lw.v_proj, v_cache);
	if (rc == 0) {
		rc = launch(fn_.qk_norm_rope, n_tokens, n_heads + n_kv_heads, 256u, q_buf,
		            static_cast<const void *>(k_buf), k_cache,
		            static_cast<const void *>(lw.q_norm.p),
		            static_cast<const void *>(lw.k_norm.p),
		            static_cast<const void *>(inv_freq.p), n_tokens, 0u, n_heads,
		            n_kv_heads, head_dim, rms_eps, 0u);
	}
	if (rc == 0) {
		rc = launch(fn_.gqa_attn, n_tokens, n_heads, 256u, static_cast<const void *>(q_buf),
		            static_cast<const void *>(k_cache), static_cast<const void *>(v_cache),
		            attn_buf, n_tokens, 0u, n_tokens, n_heads, n_kv_heads, head_dim,
		            sliding_window);
	}
	if (rc == 0) {
		if (lw.attn_scale.p != nullptr) {
			rc = linear_f32(attn_buf, n_tokens, lw.o_proj, proj_buf, false);
			if (rc == 0) {
				const uint64_t elems = static_cast<uint64_t>(n_tokens) * hidden;
				rc = launch(fn_.layer_scale_add, blocks_for(elems), 1u, 256u, h,
				            static_cast<const void *>(proj_buf),
				            static_cast<const void *>(lw.attn_scale.p), n_tokens,
				            hidden);
			}
		} else {
			rc = linear_f32(attn_buf, n_tokens, lw.o_proj, h, true);
		}
	}
	if (rc == 0)
		rc = rmsnorm(h, lw.post_attn_ln, norm_buf, n_tokens, hidden, rms_eps);
	if (rc == 0)
		rc = linear_f32(norm_buf, n_tokens, lw.gate_proj, gate_buf);
	if (rc == 0)
		rc = linear_f32(norm_buf, n_tokens, lw.up_proj, up_buf);
	if (rc == 0) {
		const uint64_t mid_elems = static_cast<uint64_t>(n_tokens) * inter;
		rc = launch(fn_.swiglu, blocks_for(mid_elems), 1u, 256u,
		            static_cast<const void *>(gate_buf), static_cast<const void *>(up_buf),
		            gate_buf, mid_elems);
	}
	if (rc == 0) {
		if (lw.mlp_scale.p != nullptr) {
			rc = linear_f32(gate_buf, n_tokens, lw.down_proj, proj_buf, false);
			if (rc == 0) {
				const uint64_t elems = static_cast<uint64_t>(n_tokens) * hidden;
				rc = launch(fn_.layer_scale_add, blocks_for(elems), 1u, 256u, h,
				            static_cast<const void *>(proj_buf),
				            static_cast<const void *>(lw.mlp_scale.p), n_tokens,
				            hidden);
			}
		} else {
			rc = linear_f32(gate_buf, n_tokens, lw.down_proj, h, true);
		}
	}
	return rc;
}

int HipTtsBackend::reserve_talker(uint32_t n_tokens, std::string *err)
{
	uint32_t q_dim = 0u;
	uint32_t kv_dim = 0u;
	size_t h_bytes = 0u;
	size_t q_bytes = 0u;
	size_t kv_bytes = 0u;
	size_t inter_bytes = 0u;
	if (!checked_mul_u32_bound(cfg_.num_attention_heads, cfg_.head_dim, kMaxKernelElems,
	                           q_dim) ||
	    !checked_mul_u32_bound(cfg_.num_key_value_heads, cfg_.head_dim, kMaxKernelElems,
	                           kv_dim) ||
	    !checked_elem_bytes(n_tokens, cfg_.hidden_size, sizeof(float), h_bytes) ||
	    !checked_elem_bytes(n_tokens, q_dim, sizeof(float), q_bytes) ||
	    !checked_elem_bytes(n_tokens, kv_dim, sizeof(float), kv_bytes) ||
	    !checked_elem_bytes(n_tokens, cfg_.intermediate_size, sizeof(float), inter_bytes)) {
		set_err(err, "HipTtsBackend: Talker scratch size overflow");
		return -EINVAL;
	}

	int rc = reserve(tk_h_, h_bytes);
	if (rc == 0)
		rc = reserve(tk_norm_, h_bytes);
	if (rc == 0)
		rc = reserve(tk_q_, q_bytes);
	if (rc == 0)
		rc = reserve(tk_k_, kv_bytes);
	if (rc == 0)
		rc = reserve(tk_attn_, q_bytes);
	if (rc == 0)
		rc = reserve(tk_gate_, inter_bytes);
	if (rc == 0)
		rc = reserve(tk_up_, inter_bytes);
	if (rc != 0)
		set_err(err, "HipTtsBackend: Talker scratch allocation failed");
	return rc;
}

int HipTtsBackend::talker_forward_impl(const float *inputs_embeds, uint32_t n_tokens,
                                       uint32_t start_pos, std::vector<float> &out_last_hidden,
                                       std::vector<float> &out_logits, std::string *err)
{
	int rc = ensure_talker_kv(start_pos + n_tokens, err);
	if (rc == 0 && start_pos > talker_kv_len_) {
		const uint32_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
		const size_t gap_off = static_cast<size_t>(talker_kv_len_) * kv_dim * sizeof(float);
		const size_t gap_bytes =
			static_cast<size_t>(start_pos - talker_kv_len_) * kv_dim * sizeof(float);
		for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
			if (rt_->memset_async(static_cast<uint8_t *>(talker_k_[l].p) + gap_off, 0,
			                      gap_bytes, nullptr, nullptr) != 0 ||
			    rt_->memset_async(static_cast<uint8_t *>(talker_v_[l].p) + gap_off, 0,
			                      gap_bytes, nullptr, nullptr) != 0) {
				set_err(err, "HipTtsBackend: Talker KV gap zeroing failed");
				return -EIO;
			}
		}
	}
	if (rc == 0)
		rc = reserve_talker(n_tokens, err);
	if (rc != 0)
		return rc;

	const size_t in_bytes = static_cast<size_t>(n_tokens) * cfg_.hidden_size * sizeof(float);
	rc = upload(tk_h_.p, inputs_embeds, in_bytes);
	if (rc != 0) {
		set_err(err, "HipTtsBackend: Talker embedding upload failed");
		return rc;
	}

	for (uint32_t l = 0u; rc == 0 && l < cfg_.num_hidden_layers; ++l) {
		rc = run_qwen3_layer_f16(talker_layers_[l], n_tokens, start_pos, cfg_.hidden_size,
		                         cfg_.num_attention_heads, cfg_.num_key_value_heads,
		                         cfg_.head_dim, cfg_.intermediate_size, cfg_.rms_norm_eps,
		                         talker_inv_freq_, tk_h_.p, talker_k_[l].p, talker_v_[l].p,
		                         tk_norm_.p, tk_q_.p, tk_k_.p, tk_attn_.p, tk_gate_.p,
		                         tk_up_.p);
	}
	if (rc == 0) {
		const void *last_h =
			static_cast<const uint8_t *>(tk_h_.p) +
			static_cast<size_t>(n_tokens - 1u) * cfg_.hidden_size * sizeof(float);
		rc = rmsnorm(last_h, talker_norm_, tk_last_norm_.p, 1u, cfg_.hidden_size,
		             cfg_.rms_norm_eps);
	}
	if (rc == 0)
		rc = linear_f16(tk_last_norm_.p, 1u, talker_codec_head_, tk_logits_.p);
	if (rc != 0) {
		set_err(err, "HipTtsBackend: Talker kernel launch failed");
		return rc;
	}

	out_last_hidden.resize(cfg_.hidden_size);
	out_logits.resize(cfg_.vocab_size);
	if (rt_->copy_d2h(out_last_hidden.data(), tk_last_norm_.p,
	                  static_cast<size_t>(cfg_.hidden_size) * sizeof(float), nullptr,
	                  nullptr) != 0 ||
	    rt_->copy_d2h(out_logits.data(), tk_logits_.p,
	                  static_cast<size_t>(cfg_.vocab_size) * sizeof(float), nullptr,
	                  nullptr) != 0) {
		set_err(err, "HipTtsBackend: Talker D2H copy failed");
		return -EIO;
	}
	return 0;
}

int HipTtsBackend::reserve_cp(uint32_t n_tokens, std::string *err)
{
	const size_t h_bytes = static_cast<size_t>(n_tokens) * cfg_.cp_hidden_size * sizeof(float);
	const size_t q_bytes = static_cast<size_t>(n_tokens) * cfg_.cp_num_attention_heads *
	                       cfg_.cp_head_dim * sizeof(float);
	const size_t kv_bytes = static_cast<size_t>(n_tokens) * cfg_.cp_num_key_value_heads *
	                        cfg_.cp_head_dim * sizeof(float);
	const size_t inter_bytes =
		static_cast<size_t>(n_tokens) * cfg_.cp_intermediate_size * sizeof(float);

	int rc = 0;
	if (has_small_to_mtp_) {
		rc = reserve(cp_in_,
		             static_cast<size_t>(n_tokens) * cfg_.hidden_size * sizeof(float));
	}
	if (rc == 0)
		rc = reserve(cp_h_, h_bytes);
	if (rc == 0)
		rc = reserve(cp_norm_buf_, h_bytes);
	if (rc == 0)
		rc = reserve(cp_q_, q_bytes);
	if (rc == 0)
		rc = reserve(cp_k_buf_, kv_bytes);
	if (rc == 0)
		rc = reserve(cp_attn_, q_bytes);
	if (rc == 0)
		rc = reserve(cp_gate_, inter_bytes);
	if (rc == 0)
		rc = reserve(cp_up_, inter_bytes);
	if (rc != 0)
		set_err(err, "HipTtsBackend: CodePredictor scratch allocation failed");
	return rc;
}

int HipTtsBackend::code_predictor_step_impl(const float *inputs_embeds, uint32_t n_tokens,
                                            uint32_t start_pos, uint32_t group_idx,
                                            std::vector<float> &out_logits, std::string *err)
{
	if (!has_small_to_mtp_ && cfg_.hidden_size != cfg_.cp_hidden_size) {
		set_err(err, "HipTtsBackend: hidden_size != cp_hidden_size without "
		             "small_to_mtp_projection");
		return -EINVAL;
	}
	int rc = reserve_cp(n_tokens, err);
	if (rc != 0)
		return rc;

	const size_t in_bytes = static_cast<size_t>(n_tokens) * cfg_.hidden_size * sizeof(float);
	if (has_small_to_mtp_) {
		rc = upload(cp_in_.p, inputs_embeds, in_bytes);
		if (rc == 0)
			rc = linear_f16(cp_in_.p, n_tokens, small_to_mtp_proj_, cp_h_.p);
	} else {
		rc = upload(cp_h_.p, inputs_embeds, in_bytes);
	}
	if (rc != 0) {
		set_err(err, "HipTtsBackend: CodePredictor input setup failed");
		return rc;
	}

	for (uint32_t l = 0u; rc == 0 && l < cfg_.cp_num_hidden_layers; ++l) {
		rc = run_qwen3_layer_f16(cp_layers_[l], n_tokens, start_pos, cfg_.cp_hidden_size,
		                         cfg_.cp_num_attention_heads, cfg_.cp_num_key_value_heads,
		                         cfg_.cp_head_dim, cfg_.cp_intermediate_size,
		                         cfg_.cp_rms_norm_eps, cp_inv_freq_, cp_h_.p, cp_k_[l].p,
		                         cp_v_[l].p, cp_norm_buf_.p, cp_q_.p, cp_k_buf_.p,
		                         cp_attn_.p, cp_gate_.p, cp_up_.p);
	}
	if (rc == 0) {
		const void *last_h =
			static_cast<const uint8_t *>(cp_h_.p) +
			static_cast<size_t>(n_tokens - 1u) * cfg_.cp_hidden_size * sizeof(float);
		rc = rmsnorm(last_h, cp_norm_, cp_last_norm_.p, 1u, cfg_.cp_hidden_size,
		             cfg_.cp_rms_norm_eps);
	}
	if (rc == 0)
		rc = linear_f16(cp_last_norm_.p, 1u, cp_lm_heads_[group_idx], cp_logits_.p);
	if (rc != 0) {
		set_err(err, "HipTtsBackend: CodePredictor kernel launch failed");
		return rc;
	}

	out_logits.resize(cfg_.cp_vocab_size);
	if (rt_->copy_d2h(out_logits.data(), cp_logits_.p,
	                  static_cast<size_t>(cfg_.cp_vocab_size) * sizeof(float), nullptr,
	                  nullptr) != 0) {
		set_err(err, "HipTtsBackend: CodePredictor logits D2H copy failed");
		return -EIO;
	}
	return 0;
}

} /* namespace tts_hip_detail */

} /* namespace cinder */
