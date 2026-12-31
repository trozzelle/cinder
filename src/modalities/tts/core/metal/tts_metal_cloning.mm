/*
 * Cinder: modalities/tts/core/metal/tts_metal_cloning.mm
 */

#include "modalities/tts/core/metal/internal/tts_metal_impl.h"
#include "modalities/audio/audio_mel.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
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

bool MetalTtsBackend::supports_voice_cloning() const
{
	return initialized_ && has_speaker_encoder_ && has_speech_encoder_;
}

int MetalTtsBackend::extract_speaker_embedding(const float *pcm_24k, size_t n_samples,
                                               std::vector<float> &out_embedding, std::string *err)
{
	out_embedding.clear();
	if (!initialized_) {
		set_err(err, "MetalTtsBackend not initialized");
		return -EINVAL;
	}
	if (!has_speaker_encoder_) {
		set_err(err, "speaker_encoder weights are not loaded (Base checkpoint "
		             "required)");
		return -ENOTSUP;
	}
	if (!pcm_24k || n_samples == 0u) {
		set_err(err, "empty reference PCM for speaker_encoder");
		return -EINVAL;
	}
	for (size_t i = 0u; i < n_samples; ++i) {
		if (!std::isfinite(pcm_24k[i])) {
			set_err(err, "reference PCM contains non-finite samples");
			return -EINVAL;
		}
	}

	std::vector<float> mel;
	uint32_t T = 0u;
	int rc = audio_compute_qwen3_spk_mel(pcm_24k, n_samples, cfg_.spk_sample_rate,
	                                     cfg_.spk_mel_dim, cfg_.spk_n_fft, cfg_.spk_hop_length,
	                                     cfg_.spk_win_length, cfg_.spk_fmin, cfg_.spk_fmax, mel,
	                                     T, err);
	if (rc != 0)
		return rc;
	if (T == 0u) {
		set_err(err, "speaker_encoder mel produced 0 frames");
		return -EINVAL;
	}

	@autoreleasepool {
		rc = ensure_spk_scratch(T);
		if (rc != 0) {
			set_err(err, rc == -EINVAL ? "speaker_encoder buffer length overflow"
			                           : "failed to allocate Metal speaker_encoder "
			                             "scratch");
			return rc;
		}

		std::memcpy([spk_mel_ contents], mel.data(), mel.size() * sizeof(float));

		MetalCmdBatch cmd(*rt_);
		id<MTLComputeCommandEncoder> enc = cmd.encoder();
		if (enc == nil)
			return -EIO;

		/* Block 0: TDNN (reflect-pad k=5 + ReLU) */
		dispatch_conv1d_reflect(enc, spk_mel_, spk_.block0, spk_x_, T,
		                        /*act_mode=*/1u, 0u, 0u);

		/* Blocks 1..3: SE-Res2Net blocks */
		const uint32_t c4 = cfg_.spk_channels[4];
		uint32_t prev_c = cfg_.spk_channels[0];
		uint32_t mfa_elem_off = 0u;

		for (size_t b = 0u; b < 3u; ++b) {
			const DevSeRes2NetBlock &blk = spk_.blocks[b];
			const uint32_t C = cfg_.spk_channels[b + 1u];
			const uint32_t S = cfg_.spk_res2net_scale;
			const uint32_t chunk_c = C / S;
			const uint32_t chunk_elems = chunk_c * T;

			dispatch_conv1d_reflect(enc, spk_x_, blk.tdnn1, spk_y_, T,
			                        /*act_mode=*/1u, 0u, 0u);

			dispatch_vec_add(enc, spk_y_, dummy_, spk_r2_, chunk_elems, 0u, 0u, 0u,
			                 false);
			for (uint32_t s = 1u; s < S; ++s) {
				const uint32_t s_off = s * chunk_elems;
				if (s == 1u) {
					dispatch_conv1d_reflect(enc, spk_y_, blk.res2[0], spk_r2_,
					                        T, /*act_mode=*/1u, s_off, s_off);
				} else {
					const uint32_t prev_off = (s - 1u) * chunk_elems;
					dispatch_vec_add(enc, spk_y_, spk_r2_, spk_slice_,
					                 chunk_elems, s_off, prev_off, 0u, true);
					dispatch_conv1d_reflect(enc, spk_slice_, blk.res2[s - 1u],
					                        spk_r2_, T, /*act_mode=*/1u, 0u,
					                        s_off);
				}
			}

			dispatch_conv1d_reflect(enc, spk_r2_, blk.tdnn2, spk_y_, T,
			                        /*act_mode=*/1u, 0u, 0u);

			/* Squeeze-and-Excitation */
			dispatch_channel_mean(enc, spk_y_, spk_se_mean_, C, T);
			dispatch_conv1d_reflect(enc, spk_se_mean_, blk.se_conv1, spk_se_mid_, 1u,
			                        /*act_mode=*/1u, 0u, 0u);
			dispatch_conv1d_reflect(enc, spk_se_mid_, blk.se_conv2, spk_se_gate_, 1u,
			                        /*act_mode=*/0u, 0u, 0u);
			dispatch_se_gate_res(enc, spk_y_, spk_se_gate_, spk_x_, C, T, prev_c == C);

			dispatch_vec_add(enc, spk_y_, dummy_, spk_mfa_in_, C * T, 0u, 0u,
			                 mfa_elem_off, false);
			mfa_elem_off += C * T;

			std::swap(spk_x_, spk_y_);
			prev_c = C;
		}

		/* Multi-layer Feature Aggregation + ASP + FC */
		dispatch_conv1d_reflect(enc, spk_mfa_in_, spk_.mfa, spk_m_, T,
		                        /*act_mode=*/1u, 0u, 0u);
		dispatch_asp_stats_cat(enc, spk_m_, spk_asp_cat_, c4, T);
		dispatch_conv1d_reflect(enc, spk_asp_cat_, spk_.asp_tdnn, spk_asp_h_, T,
		                        /*act_mode=*/2u, 0u, 0u);
		dispatch_conv1d_reflect(enc, spk_asp_h_, spk_.asp_conv, spk_asp_logits_, T,
		                        /*act_mode=*/0u, 0u, 0u);
		dispatch_asp_pool(enc, spk_m_, spk_asp_logits_, spk_pooled_, c4, T);
		dispatch_conv1d_reflect(enc, spk_pooled_, spk_.fc, spk_out_, 1u,
		                        /*act_mode=*/0u, 0u, 0u);

		rc = cmd.flush(err);
		if (rc != 0) {
			set_err(err, "Metal speaker_encoder command buffer failed");
			return rc;
		}

		const uint32_t edim = cfg_.resolved_spk_enc_dim();
		out_embedding.resize(edim);
		std::memcpy(out_embedding.data(), [spk_out_ contents],
		            static_cast<size_t>(edim) * sizeof(float));
		return 0;
	}
}

int MetalTtsBackend::encode_audio_codes(const float *pcm_24k, size_t n_samples,
                                        std::vector<int32_t> &out_codes, uint32_t &out_n_frames,
                                        std::string *err)
{
	out_codes.clear();
	out_n_frames = 0u;
	if (!initialized_) {
		set_err(err, "MetalTtsBackend not initialized");
		return -EINVAL;
	}
	if (!has_speech_encoder_) {
		set_err(err, "speech_tokenizer encoder weights are not loaded (Base "
		             "checkpoint required)");
		return -ENOTSUP;
	}
	if (!pcm_24k || n_samples == 0u) {
		set_err(err, "empty reference PCM for speech_tokenizer encoder");
		return -EINVAL;
	}
	if (n_samples > static_cast<size_t>(kMaxMaxRefAudioSec) * cfg_.enc_input_sample_rate) {
		set_err(err, "reference audio exceeds maximum sample count");
		return -EINVAL;
	}
	for (size_t i = 0u; i < n_samples; ++i) {
		if (!std::isfinite(pcm_24k[i])) {
			set_err(err, "reference PCM contains non-finite samples");
			return -EINVAL;
		}
	}

	const uint32_t in_T = static_cast<uint32_t>(n_samples);

	@autoreleasepool {
		int rc = ensure_enc_scratch(in_T);
		if (rc != 0) {
			set_err(err, rc == -EINVAL ? "encode_audio_codes length overflow"
			                           : "failed to allocate Metal speech_encoder "
			                             "scratch");
			return rc;
		}

		std::memcpy([enc_a_ contents], pcm_24k, n_samples * sizeof(float));

		MetalCmdBatch cmd(*rt_);
		id<MTLComputeCommandEncoder> enc = cmd.encoder();
		if (enc == nil)
			return -EIO;

		/* 1. SEANet causal encoder */
		uint32_t cur_T = in_T;
		uint32_t cur_C = cfg_.enc_num_filters;
		dispatch_mimi_causal_conv1d(enc, enc_a_, enc_.in_conv, enc_b_, cur_T, cur_T);
		std::swap(enc_a_, enc_b_);

		for (size_t s = 0u; s < enc_.res_units.size(); ++s) {
			const uint32_t mid_c = cur_C / cfg_.enc_compress;
			const uint32_t r = enc_.down_convs[s].stride;
			const uint32_t next_C = cur_C * 2u;
			const uint32_t next_T = (cur_T + r - 1u) / r;

			dispatch_elu(enc, enc_a_, enc_b_, cur_C * cur_T);
			dispatch_mimi_causal_conv1d(enc, enc_b_, enc_.res_units[s].conv1, enc_c_,
			                            cur_T, cur_T);
			dispatch_elu(enc, enc_c_, enc_c_, mid_c * cur_T);
			dispatch_mimi_causal_conv1d(enc, enc_c_, enc_.res_units[s].conv2, enc_b_,
			                            cur_T, cur_T);
			dispatch_res_add(enc, enc_b_, enc_a_, cur_C * cur_T);

			dispatch_elu(enc, enc_a_, enc_a_, cur_C * cur_T);
			dispatch_mimi_causal_conv1d(enc, enc_a_, enc_.down_convs[s], enc_b_, cur_T,
			                            next_T);
			std::swap(enc_a_, enc_b_);
			cur_C = next_C;
			cur_T = next_T;
		}

		dispatch_elu(enc, enc_a_, enc_a_, cur_C * cur_T);
		dispatch_mimi_causal_conv1d(enc, enc_a_, enc_.out_conv, enc_b_, cur_T, cur_T);

		/* 2. Causal encoder transformer ([T, enc_hidden_size]) */
		const uint32_t H = cfg_.enc_hidden_size;
		dispatch_transpose(enc, enc_b_, enc_tf_state_, H, cur_T);

		for (uint32_t l = 0u; l < cfg_.enc_num_hidden_layers; ++l) {
			if (l > 0u && (l % kLayersPerCommandBuffer) == 0u) {
				cmd.commit_step();
				enc = cmd.encoder();
				if (enc == nil)
					return -EIO;
			}
			const DevMimiTfLayer &lw = enc_.tf_layers[l];
			dispatch_layernorm(enc, enc_tf_state_, lw.input_ln_w, lw.input_ln_b,
			                   enc_tf_norm_, H, cur_T, cfg_.enc_norm_eps,
			                   /*in_is_tc=*/true);
			dispatch_linear(enc, enc_tf_norm_, lw.q_proj, enc_tf_q_, cur_T, false);
			dispatch_linear(enc, enc_tf_norm_, lw.k_proj, enc_tf_k_, cur_T, false);
			dispatch_linear(enc, enc_tf_norm_, lw.v_proj, enc_tf_v_, cur_T, false);
			dispatch_rope_neox(enc, enc_tf_q_, enc_tf_k_, enc_.inv_freq, cur_T,
			                   cfg_.enc_num_attention_heads,
			                   cfg_.enc_num_key_value_heads, cfg_.enc_head_dim);
			dispatch_gqa_attn(enc, enc_tf_q_, enc_tf_k_, enc_tf_v_, enc_tf_attn_, cur_T,
			                  /*start_pos=*/0u, cur_T, cfg_.enc_num_attention_heads,
			                  cfg_.enc_num_key_value_heads, cfg_.enc_head_dim,
			                  cfg_.enc_sliding_window);
			dispatch_linear(enc, enc_tf_attn_, lw.o_proj, enc_tf_tmp_, cur_T, false);
			dispatch_layer_scale_add(enc, enc_tf_tmp_, lw.attn_scale, enc_tf_state_,
			                         cur_T, H);

			dispatch_layernorm(enc, enc_tf_state_, lw.post_attn_ln_w, lw.post_attn_ln_b,
			                   enc_tf_norm_, H, cur_T, cfg_.enc_norm_eps,
			                   /*in_is_tc=*/true);
			dispatch_linear(enc, enc_tf_norm_, lw.fc1, enc_tf_mlp_, cur_T, false);
			dispatch_gelu_exact(enc, enc_tf_mlp_, cur_T * cfg_.enc_intermediate_size);
			dispatch_linear(enc, enc_tf_mlp_, lw.fc2, enc_tf_tmp_, cur_T, false);
			dispatch_layer_scale_add(enc, enc_tf_tmp_, lw.mlp_scale, enc_tf_state_,
			                         cur_T, H);
		}

		/* 3. Optional 25 Hz -> 12.5 Hz causal downsample */
		id<MTLBuffer> latent_tc = enc_tf_state_;
		uint32_t T_out = cur_T;
		if (enc_.has_downsample) {
			const uint32_t ds = enc_.downsample.stride;
			T_out = (cur_T + ds - 1u) / ds;
			dispatch_transpose(enc, enc_tf_state_, enc_a_, cur_T, H);
			dispatch_mimi_causal_conv1d(enc, enc_a_, enc_.downsample, enc_b_, cur_T,
			                            T_out, /*replicate_pad=*/true);
			dispatch_transpose(enc, enc_b_, enc_latent_tc_, H, T_out);
			latent_tc = enc_latent_tc_;
		}

		/* 4. Split semantic + acoustic RVQ quantization */
		const uint32_t G = cfg_.num_code_groups;
		const uint32_t cb_size = cfg_.enc_codebook_size;
		const uint32_t cb_dim = cfg_.enc_codebook_dim;

		dispatch_linear(enc, latent_tc, enc_.sem_in_proj, enc_sem_z_, T_out, false);
		dispatch_linear(enc, latent_tc, enc_.ac_in_proj, enc_ac_z_, T_out, false);

		dispatch_rvq_nearest_l2(enc, enc_sem_z_, enc_.sem_codebook, enc_codes_, T_out, G,
		                        cb_size, cb_dim, 0u, false);
		for (uint32_t g = 0u; g < G - 1u; ++g) {
			dispatch_rvq_nearest_l2(enc, enc_ac_z_, enc_.ac_codebooks[g], enc_codes_,
			                        T_out, G, cb_size, cb_dim, g + 1u, true);
		}

		rc = cmd.flush(err);
		if (rc != 0) {
			set_err(err, "Metal speech_encoder command buffer failed");
			return rc;
		}

		out_n_frames = T_out;
		out_codes.resize(static_cast<size_t>(T_out) * G);
		std::memcpy(out_codes.data(), [enc_codes_ contents],
		            out_codes.size() * sizeof(int32_t));
		return 0;
	}
}

} /* namespace tts_metal_detail */

} /* namespace cinder */
