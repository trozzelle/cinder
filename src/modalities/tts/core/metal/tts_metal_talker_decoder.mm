/*
 * Cinder: modalities/tts/core/metal/tts_metal_talker_decoder.mm
 */

#include "modalities/tts/core/metal/internal/tts_metal_impl.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
namespace tts_metal_detail
{

void MetalTtsBackend::reset_talker_kv()
{
	if (!initialized_)
		return;
	if (talker_kv_cap_ > 0u) {
		const size_t kv_bytes = static_cast<size_t>(talker_kv_cap_) *
		                        cfg_.num_key_value_heads * cfg_.head_dim * sizeof(float);
		for (id<MTLBuffer> buf : talker_k_) {
			if (buf != nil)
				std::memset([buf contents], 0, kv_bytes);
		}
		for (id<MTLBuffer> buf : talker_v_) {
			if (buf != nil)
				std::memset([buf contents], 0, kv_bytes);
		}
	}
	talker_kv_len_ = 0u;
}

void MetalTtsBackend::reset_code_predictor_kv()
{
	if (!initialized_)
		return;
	const size_t kv_bytes = static_cast<size_t>(kCodePredictorMaxTokens) *
	                        cfg_.cp_num_key_value_heads * cfg_.cp_head_dim * sizeof(float);
	for (id<MTLBuffer> buf : cp_k_) {
		if (buf != nil)
			std::memset([buf contents], 0, kv_bytes);
	}
	for (id<MTLBuffer> buf : cp_v_) {
		if (buf != nil)
			std::memset([buf contents], 0, kv_bytes);
	}
}

int MetalTtsBackend::talker_forward(const float *inputs_embeds, uint32_t n_tokens,
                                    uint32_t start_pos, std::vector<float> &out_last_hidden,
                                    std::vector<float> &out_logits, std::string *err)
{
	if (!initialized_) {
		set_err(err, "MetalTtsBackend not initialized");
		return -EINVAL;
	}
	if (!inputs_embeds || n_tokens == 0u) {
		set_err(err, "MetalTtsBackend::talker_forward invalid input");
		return -EINVAL;
	}
	if (static_cast<uint64_t>(start_pos) + n_tokens > cfg_.max_position_embeddings) {
		set_err(err, "MetalTtsBackend::talker_forward exceeds max_position_embeddings");
		return -EINVAL;
	}

	const uint32_t needed_len = start_pos + n_tokens;
	const uint32_t hidden = cfg_.hidden_size;
	const uint32_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;

	@autoreleasepool {
		int rc = ensure_talker_kv(needed_len);
		if (rc == 0)
			rc = ensure_talker_scratch(n_tokens);
		if (rc != 0) {
			if (rc == -EINVAL)
				set_err(err, "Metal Talker buffer size overflow");
			else
				set_err(err, "failed to allocate Metal Talker buffers");
			return rc;
		}

		if (start_pos > talker_kv_len_) {
			const size_t gap_off = static_cast<size_t>(talker_kv_len_) * kv_dim;
			const size_t gap_bytes = static_cast<size_t>(start_pos - talker_kv_len_) *
			                         kv_dim * sizeof(float);
			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				std::memset(static_cast<float *>([talker_k_[l] contents]) + gap_off,
				            0, gap_bytes);
				std::memset(static_cast<float *>([talker_v_[l] contents]) + gap_off,
				            0, gap_bytes);
			}
		}

		std::memcpy([tk_h_ contents], inputs_embeds,
		            static_cast<size_t>(n_tokens) * hidden * sizeof(float));

		MetalCmdBatch cmd(*rt_);
		id<MTLComputeCommandEncoder> enc = cmd.encoder();
		if (enc == nil)
			return -EIO;

		for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
			if (l > 0u && (l % kLayersPerCommandBuffer) == 0u) {
				cmd.commit_step();
				enc = cmd.encoder();
				if (enc == nil)
					return -EIO;
			}
			encode_qwen3_layer(enc, talker_layers_[l], n_tokens, start_pos, needed_len,
			                   hidden, cfg_.num_attention_heads,
			                   cfg_.num_key_value_heads, cfg_.head_dim,
			                   cfg_.intermediate_size, cfg_.rms_norm_eps,
			                   /*interleaved=*/false, 0u, tk_inv_freq_, tk_h_, tk_norm_,
			                   tk_q_, tk_k_, tk_v_, tk_attn_, nil, tk_gate_, tk_up_,
			                   talker_k_[l], talker_v_[l]);
		}

		dispatch_rmsnorm(enc, tk_h_, talker_norm_, tk_last_norm_, 1u, hidden,
		                 (n_tokens - 1u) * hidden, cfg_.rms_norm_eps);
		dispatch_linear(enc, tk_last_norm_, talker_codec_head_, tk_logits_, 1u, false);

		rc = cmd.flush(err);
		if (rc != 0) {
			set_err(err, "Metal Talker command buffer failed");
			return rc;
		}
		talker_kv_len_ = std::max<uint32_t>(talker_kv_len_, needed_len);

		out_last_hidden.resize(hidden);
		std::memcpy(out_last_hidden.data(), [tk_last_norm_ contents],
		            static_cast<size_t>(hidden) * sizeof(float));
		out_logits.resize(cfg_.vocab_size);
		std::memcpy(out_logits.data(), [tk_logits_ contents],
		            static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
		return 0;
	}
}

int MetalTtsBackend::code_predictor_step(const float *inputs_embeds, uint32_t n_tokens,
                                         uint32_t start_pos, uint32_t group_idx,
                                         std::vector<float> &out_logits, std::string *err)
{
	if (!initialized_) {
		set_err(err, "MetalTtsBackend not initialized");
		return -EINVAL;
	}
	if (!inputs_embeds || n_tokens == 0u) {
		set_err(err, "MetalTtsBackend::code_predictor_step invalid input");
		return -EINVAL;
	}
	if (static_cast<uint64_t>(start_pos) + n_tokens > kCodePredictorMaxTokens) {
		set_err(err, "MetalTtsBackend::code_predictor_step exceeds 64-token limit");
		return -EINVAL;
	}
	if (group_idx >= cfg_.num_code_groups - 1u) {
		set_err(err, "MetalTtsBackend::code_predictor_step group_idx out of range");
		return -EINVAL;
	}
	const uint32_t cp_h = cfg_.cp_hidden_size;
	if (!has_small_to_mtp_ && cfg_.hidden_size != cp_h) {
		set_err(err, "hidden_size != cp_hidden_size without small_to_mtp_projection");
		return -EINVAL;
	}

	@autoreleasepool {
		if (has_small_to_mtp_) {
			std::memcpy([cp_in_ contents], inputs_embeds,
			            static_cast<size_t>(n_tokens) * cfg_.hidden_size *
			                    sizeof(float));
		} else {
			std::memcpy([cp_h_ contents], inputs_embeds,
			            static_cast<size_t>(n_tokens) * cp_h * sizeof(float));
		}

		MetalCmdBatch cmd(*rt_);
		id<MTLComputeCommandEncoder> enc = cmd.encoder();
		if (enc == nil)
			return -EIO;

		if (has_small_to_mtp_) {
			dispatch_linear(enc, cp_in_, small_to_mtp_proj_, cp_h_, n_tokens, false);
		}

		const uint32_t kv_len = start_pos + n_tokens;
		for (uint32_t l = 0u; l < cfg_.cp_num_hidden_layers; ++l) {
			encode_qwen3_layer(enc, cp_layers_[l], n_tokens, start_pos, kv_len, cp_h,
			                   cfg_.cp_num_attention_heads, cfg_.cp_num_key_value_heads,
			                   cfg_.cp_head_dim, cfg_.cp_intermediate_size,
			                   cfg_.cp_rms_norm_eps,
			                   /*interleaved=*/false, 0u, cp_inv_freq_, cp_h_, cp_norm_,
			                   cp_q_, cp_k_tmp_, cp_v_tmp_, cp_attn_, nil, cp_gate_,
			                   cp_up_, cp_k_[l], cp_v_[l]);
		}

		dispatch_rmsnorm(enc, cp_h_, cp_norm_w_, cp_last_norm_, 1u, cp_h,
		                 (n_tokens - 1u) * cp_h, cfg_.cp_rms_norm_eps);
		dispatch_linear(enc, cp_last_norm_, cp_lm_heads_[group_idx], cp_logits_, 1u, false);

		const int rc = cmd.flush(err);
		if (rc != 0) {
			set_err(err, "Metal CodePredictor command buffer failed");
			return rc;
		}

		out_logits.resize(cfg_.cp_vocab_size);
		std::memcpy(out_logits.data(), [cp_logits_ contents],
		            static_cast<size_t>(cfg_.cp_vocab_size) * sizeof(float));
		return 0;
	}
}

int MetalTtsBackend::decode_audio_codes(const int32_t *codes, uint32_t n_frames,
                                        std::vector<float> &out_pcm_24k, std::string *err)
{
	if (!initialized_) {
		set_err(err, "MetalTtsBackend not initialized");
		return -EINVAL;
	}
	if (!codes || n_frames == 0u) {
		set_err(err, "MetalTtsBackend::decode_audio_codes invalid input");
		return -EINVAL;
	}

	const uint32_t G = cfg_.num_code_groups;
	DecScratchLayout layout;
	if (compute_dec_scratch_layout(n_frames, layout) != 0) {
		set_err(err, "decode_audio_codes length overflow");
		return -EINVAL;
	}

	for (uint64_t i = 0u; i < layout.total_codes; ++i) {
		const int32_t c = codes[i];
		if (c < 0 || static_cast<uint32_t>(c) >= cfg_.dec_codebook_size) {
			set_err(err, "decode_audio_codes codec ID out of range at index " +
			                     std::to_string(i));
			return -EINVAL;
		}
	}

	@autoreleasepool {
		int rc = ensure_dec_scratch(n_frames);
		if (rc != 0) {
			if (rc == -EINVAL) {
				set_err(err, "decode_audio_codes length overflow");
			} else {
				set_err(err, "failed to allocate Metal decoder scratch buffers");
			}
			return rc;
		}

		std::memcpy([dec_codes_ contents], codes, layout.codes_bytes);

		MetalCmdBatch cmd(*rt_);
		id<MTLComputeCommandEncoder> enc = cmd.encoder();
		if (enc == nil)
			return -EIO;

		const uint32_t T = n_frames;
		const uint32_t vq_dim = dec_.vq_dim;
		const uint32_t cb_dim = cfg_.dec_codebook_dim;
		const uint32_t lat = cfg_.dec_latent_dim;
		const uint32_t pt_h = cfg_.dec_hidden_size;

		/* 1. RVQ lookup -> linear out_proj -> add -> transpose [T, cb_dim] -> [cb_dim, T] */
		dispatch_rvq_lookup(enc, dec_codes_, dec_.rvq_first_cb, dec_.rvq_rest_cb,
		                    dec_first_tc_, dec_rest_tc_, T, G, cfg_.dec_codebook_size,
		                    vq_dim);
		dispatch_linear(enc, dec_first_tc_, dec_.rvq_first_out_proj, dec_proj_tc_, T,
		                false);
		dispatch_linear(enc, dec_rest_tc_, dec_.rvq_rest_out_proj, dec_proj_tc_, T, true);
		dispatch_transpose(enc, dec_proj_tc_, dec_a_, T, cb_dim);

		/* 2. Pre-conv: [cb_dim, T] -> [lat, T] */
		dispatch_causal_conv1d(enc, dec_a_, dec_.pre_conv, dec_b_, T, T);

		/* 3. Pre-transformer: [lat, T] -> [T, lat] -> [T, pt_h] -> SWA layers -> [T, lat] -> [lat, T] */
		dispatch_transpose(enc, dec_b_, dec_pt_in_, lat, T);
		dispatch_linear(enc, dec_pt_in_, dec_.pre_tf_in_proj, dec_pt_state_, T, false);

		for (uint32_t l = 0u; l < cfg_.dec_num_hidden_layers; ++l) {
			if (l > 0u && (l % kLayersPerCommandBuffer) == 0u) {
				cmd.commit_step();
				enc = cmd.encoder();
				if (enc == nil)
					return -EIO;
			}
			encode_qwen3_layer(enc, dec_.pre_tf_layers[l], T, /*start_pos=*/0u, T, pt_h,
			                   cfg_.dec_num_attention_heads,
			                   cfg_.dec_num_key_value_heads, cfg_.dec_head_dim,
			                   cfg_.dec_intermediate_size, cfg_.dec_rms_norm_eps,
			                   /*interleaved=*/false, cfg_.dec_sliding_window,
			                   dec_inv_freq_, dec_pt_state_, dec_pt_norm_, dec_pt_q_,
			                   dec_pt_k_tmp_, dec_pt_v_tmp_, dec_pt_attn_,
			                   dec_pt_attn_tmp_, dec_pt_gate_, dec_pt_up_,
			                   dec_pt_k_cache_, dec_pt_v_cache_);
		}

		dispatch_rmsnorm(enc, dec_pt_state_, dec_.pre_tf_norm, dec_pt_norm_, T, pt_h, 0u,
		                 cfg_.dec_rms_norm_eps);
		dispatch_linear(enc, dec_pt_norm_, dec_.pre_tf_out_proj, dec_pt_in_, T, false);
		dispatch_transpose(enc, dec_pt_in_, dec_a_, T, lat);

		/* 4. Upsample stages: CausalConvTranspose1d + ConvNeXtBlock */
		id<MTLBuffer> cur_buf = dec_a_;
		id<MTLBuffer> tmp_b = dec_b_;
		id<MTLBuffer> tmp_c = dec_c_;
		uint32_t cur_T = T;

		for (size_t i = 0u; i < dec_.upsample.size(); ++i) {
			const DevUpsampleStage &st = dec_.upsample[i];
			const uint32_t next_T = cur_T * st.conv_t.stride;

			dispatch_causal_conv_transpose1d(enc, cur_buf, st.conv_t, tmp_b, cur_T,
			                                 next_T);
			dispatch_causal_conv1d(enc, tmp_b, st.convnext.dwconv, tmp_c, next_T,
			                       next_T);
			dispatch_layernorm(enc, tmp_c, st.convnext.norm_w, st.convnext.norm_b,
			                   cur_buf, lat, next_T, 1e-6f);
			dispatch_linear(enc, cur_buf, st.convnext.pwconv1, dec_pw1_, next_T, false);
			const uint64_t pw1_cnt = static_cast<uint64_t>(next_T) * 4u * lat;
			dispatch_gelu_exact(enc, dec_pw1_, static_cast<uint32_t>(pw1_cnt));
			dispatch_linear(enc, dec_pw1_, st.convnext.pwconv2, tmp_c, next_T, false);
			dispatch_gamma_res_add(enc, tmp_c, st.convnext.gamma, tmp_b, lat, next_T);

			std::swap(cur_buf, tmp_b);
			cur_T = next_T;
		}

		/* 5. Decoder: initial CausalConv1d(k=7) -> BigVGAN blocks -> final SnakeBeta + CausalConv1d(k=7) */
		uint32_t cur_C = cfg_.dec_decoder_dim;
		dispatch_causal_conv1d(enc, cur_buf, dec_.dec_in_conv, tmp_b, cur_T, cur_T);
		std::swap(cur_buf, tmp_b);

		for (size_t b = 0u; b < dec_.dec_blocks.size(); ++b) {
			if (b > 0u) {
				cmd.commit_step();
				enc = cmd.encoder();
				if (enc == nil)
					return -EIO;
			}
			const DevDecoderBlock &blk = dec_.dec_blocks[b];
			const uint32_t r = blk.conv_t.stride;
			const uint32_t c_out = blk.conv_t.out_channels;
			const uint32_t next_T = cur_T * r;

			dispatch_snake_beta(enc, cur_buf, blk.snake, tmp_b, cur_C, cur_T);
			dispatch_causal_conv_transpose1d(enc, tmp_b, blk.conv_t, tmp_c, cur_T,
			                                 next_T);
			std::swap(cur_buf, tmp_c);
			cur_C = c_out;
			cur_T = next_T;

			for (size_t u = 0u; u < 3u; ++u) {
				const DevDecoderResUnit &ru = blk.res_units[u];
				dispatch_snake_beta(enc, cur_buf, ru.act1, tmp_b, cur_C, cur_T);
				dispatch_causal_conv1d(enc, tmp_b, ru.conv1, tmp_c, cur_T, cur_T);
				dispatch_snake_beta(enc, tmp_c, ru.act2, tmp_b, cur_C, cur_T);
				dispatch_causal_conv1d(enc, tmp_b, ru.conv2, tmp_c, cur_T, cur_T);
				dispatch_res_add(enc, tmp_c, cur_buf, cur_C * cur_T);
			}
		}

		dispatch_snake_beta(enc, cur_buf, dec_.dec_out_snake, tmp_b, cur_C, cur_T);
		dispatch_causal_conv1d(enc, tmp_b, dec_.dec_out_conv, dec_pcm_, cur_T, cur_T);
		dispatch_clamp(enc, dec_pcm_, cur_T);

		rc = cmd.flush(err);
		if (rc != 0) {
			set_err(err, "Metal 12 Hz decoder command buffer failed");
			return rc;
		}

		out_pcm_24k.resize(cur_T);
		std::memcpy(out_pcm_24k.data(), [dec_pcm_ contents],
		            static_cast<size_t>(cur_T) * sizeof(float));
		return 0;
	}
}

} /* namespace tts_metal_detail */

} /* namespace cinder */
