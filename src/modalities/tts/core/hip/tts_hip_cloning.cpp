/*
 * Cinder: modalities/tts/core/hip/tts_hip_cloning.cpp
 */

#include "modalities/tts/core/hip/internal/tts_hip_impl.h"
#include "modalities/audio/audio_mel.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
namespace tts_hip_detail
{

bool HipTtsBackend::supports_voice_cloning() const
{
	return initialized_ && has_speaker_encoder_ && has_speech_encoder_;
}

int HipTtsBackend::extract_speaker_embedding(const float *pcm_24k, size_t n_samples,
                                             std::vector<float> &out_embedding, std::string *err)
{
	out_embedding.clear();
	if (!initialized_) {
		set_err(err, "HipTtsBackend: not initialized");
		return -EINVAL;
	}
	if (!has_speaker_encoder_) {
		set_err(err, "HipTtsBackend: speaker_encoder weights are not loaded (Base "
		             "checkpoint required)");
		return -ENOTSUP;
	}
	if (!pcm_24k || n_samples == 0u) {
		set_err(err, "HipTtsBackend::extract_speaker_embedding empty reference PCM");
		return -EINVAL;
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
		set_err(err, "HipTtsBackend::extract_speaker_embedding zero mel frames");
		return -EINVAL;
	}

	rc = extract_speaker_embedding_impl(mel.data(), T, out_embedding, err);
	const int src = sync();
	if (rc != 0) {
		out_embedding.clear();
		return rc;
	}
	if (src != 0) {
		out_embedding.clear();
		set_err(err, "HipTtsBackend: HIP stream synchronize failed");
		return src;
	}
	return 0;
}

int HipTtsBackend::encode_audio_codes(const float *pcm_24k, size_t n_samples,
                                      std::vector<int32_t> &out_codes, uint32_t &out_n_frames,
                                      std::string *err)
{
	out_codes.clear();
	out_n_frames = 0u;
	if (!initialized_) {
		set_err(err, "HipTtsBackend: not initialized");
		return -EINVAL;
	}
	if (!has_speech_encoder_) {
		set_err(err, "HipTtsBackend: speech_tokenizer encoder weights are not "
		             "loaded (Base checkpoint required)");
		return -ENOTSUP;
	}
	if (!pcm_24k || n_samples == 0u) {
		set_err(err, "HipTtsBackend::encode_audio_codes empty reference PCM");
		return -EINVAL;
	}
	if (n_samples > static_cast<size_t>(kMaxMaxRefAudioSec) * cfg_.enc_input_sample_rate) {
		set_err(err, "HipTtsBackend::encode_audio_codes reference audio exceeds "
		             "maximum sample count");
		return -EINVAL;
	}
	for (size_t i = 0u; i < n_samples; ++i) {
		if (!std::isfinite(pcm_24k[i])) {
			set_err(err, "HipTtsBackend::encode_audio_codes reference PCM "
			             "contains non-finite samples");
			return -EINVAL;
		}
	}

	const int rc = encode_audio_codes_impl(pcm_24k, static_cast<uint32_t>(n_samples), out_codes,
	                                       out_n_frames, err);
	const int src = sync();
	if (rc != 0) {
		out_codes.clear();
		out_n_frames = 0u;
		return rc;
	}
	if (src != 0) {
		out_codes.clear();
		out_n_frames = 0u;
		set_err(err, "HipTtsBackend: HIP stream synchronize failed");
		return src;
	}
	return 0;
}

int HipTtsBackend::conv1d_reflect(const void *in, const DevConv1dF32 &c, void *out, uint32_t T,
                                  uint32_t act_mode)
{
	return launch(fn_.conv1d_reflect, blocks_for(T), c.out_ch, 256u, in,
	              static_cast<const void *>(c.w.p), static_cast<const void *>(c.b.p), out,
	              c.in_ch, c.out_ch, T, c.ksize, c.dilation, act_mode);
}

int HipTtsBackend::mimi_causal_conv1d(const void *in, const DevConv1dF32 &c, void *out,
                                      uint32_t T_in, uint32_t T_out, bool add_residual,
                                      bool replicate)
{
	const uint32_t res_u32 = add_residual ? 1u : 0u;
	const uint32_t rep_u32 = replicate ? 1u : 0u;
	return launch(fn_.mimi_causal_conv1d, blocks_for(T_out), c.out_ch, 256u, in,
	              static_cast<const void *>(c.w.p), static_cast<const void *>(c.b.p), out,
	              c.in_ch, c.out_ch, T_in, T_out, c.ksize, c.stride, res_u32, rep_u32);
}

int HipTtsBackend::reserve_speaker_encoder(uint32_t T, std::string *err)
{
	const uint32_t c0 = cfg_.spk_channels[0];
	const uint32_t c4 = cfg_.spk_channels[4];
	const uint32_t edim = cfg_.resolved_spk_enc_dim();
	const uint32_t max_blk_c =
		std::max({cfg_.spk_channels[1], cfg_.spk_channels[2], cfg_.spk_channels[3]});
	const uint32_t max_chunk_c = max_blk_c / cfg_.spk_res2net_scale;
	const uint32_t mfa_in_c =
		cfg_.spk_channels[1] + cfg_.spk_channels[2] + cfg_.spk_channels[3];

	size_t mel_bytes = 0u;
	size_t x_bytes = 0u;
	size_t y_bytes = 0u;
	size_t slice_bytes = 0u;
	size_t mfa_in_bytes = 0u;
	size_t m_bytes = 0u;
	size_t asp_cat_bytes = 0u;
	size_t asp_h_bytes = 0u;
	size_t se_mean_bytes = 0u;
	size_t se_mid_bytes = 0u;
	size_t pooled_bytes = 0u;
	size_t out_bytes = 0u;
	if (T > kMaxKernelElems ||
	    !checked_elem_bytes(cfg_.spk_mel_dim, T, sizeof(float), mel_bytes) ||
	    !checked_elem_bytes(c0, T, sizeof(float), x_bytes) ||
	    !checked_elem_bytes(max_blk_c, T, sizeof(float), y_bytes) ||
	    !checked_elem_bytes(max_chunk_c, T, sizeof(float), slice_bytes) ||
	    !checked_elem_bytes(mfa_in_c, T, sizeof(float), mfa_in_bytes) ||
	    !checked_elem_bytes(c4, T, sizeof(float), m_bytes) ||
	    !checked_elem_bytes(3u * c4, T, sizeof(float), asp_cat_bytes) ||
	    !checked_elem_bytes(cfg_.spk_attention_channels, T, sizeof(float), asp_h_bytes) ||
	    !checked_bytes(max_blk_c, sizeof(float), se_mean_bytes) ||
	    !checked_bytes(cfg_.spk_se_channels, sizeof(float), se_mid_bytes) ||
	    !checked_bytes(static_cast<size_t>(2u) * c4, sizeof(float), pooled_bytes) ||
	    !checked_bytes(edim, sizeof(float), out_bytes)) {
		set_err(err, "HipTtsBackend: speaker_encoder buffer size overflow");
		return -EINVAL;
	}

	int rc = reserve(spk_mel_, mel_bytes);
	if (rc == 0)
		rc = reserve(spk_x_, x_bytes);
	if (rc == 0)
		rc = reserve(spk_y_, y_bytes);
	if (rc == 0)
		rc = reserve(spk_r2_, y_bytes);
	if (rc == 0)
		rc = reserve(spk_slice_, slice_bytes);
	if (rc == 0)
		rc = reserve(spk_se_mean_, se_mean_bytes);
	if (rc == 0)
		rc = reserve(spk_se_mid_, se_mid_bytes);
	if (rc == 0)
		rc = reserve(spk_se_gate_, se_mean_bytes);
	if (rc == 0)
		rc = reserve(spk_mfa_in_, mfa_in_bytes);
	if (rc == 0)
		rc = reserve(spk_m_, m_bytes);
	if (rc == 0)
		rc = reserve(spk_asp_cat_, asp_cat_bytes);
	if (rc == 0)
		rc = reserve(spk_asp_h_, asp_h_bytes);
	if (rc == 0)
		rc = reserve(spk_asp_logits_, m_bytes);
	if (rc == 0)
		rc = reserve(spk_pooled_, pooled_bytes);
	if (rc == 0)
		rc = reserve(spk_out_, out_bytes);
	if (rc != 0)
		set_err(err, "HipTtsBackend: speaker_encoder scratch allocation failed");
	return rc;
}

int HipTtsBackend::extract_speaker_embedding_impl(const float *mel, uint32_t T,
                                                  std::vector<float> &out_embedding,
                                                  std::string *err)
{
	int rc = reserve_speaker_encoder(T, err);
	if (rc != 0)
		return rc;

	const size_t mel_bytes = static_cast<size_t>(cfg_.spk_mel_dim) * T * sizeof(float);
	rc = upload(spk_mel_.p, mel, mel_bytes);
	if (rc != 0) {
		set_err(err, "HipTtsBackend: speaker_encoder mel upload failed");
		return rc;
	}

	const uint32_t c0 = cfg_.spk_channels[0];
	const uint32_t c4 = cfg_.spk_channels[4];
	const uint32_t edim = cfg_.resolved_spk_enc_dim();
	const uint32_t S = cfg_.spk_res2net_scale;

	/* Block 0: reflect-pad k=5 + ReLU */
	rc = conv1d_reflect(spk_mel_.p, spk_.block0, spk_x_.p, T, 1u);

	/* Blocks 1..3: SE-Res2Net (writing directly into contiguous spk_mfa_in_ slices) */
	size_t prev_off = 0u;
	size_t cur_off = 0u;
	uint32_t prev_c = c0;
	for (size_t b = 0u; rc == 0 && b < 3u; ++b) {
		const auto &blk = spk_.blocks[b];
		const uint32_t C = cfg_.spk_channels[b + 1u];
		const uint32_t chunk_c = C / S;
		const uint64_t chunk_elems = static_cast<uint64_t>(chunk_c) * T;
		const size_t chunk_bytes = static_cast<size_t>(chunk_elems) * sizeof(float);
		const void *in_ptr =
			(b == 0u) ? spk_x_.p
				  : static_cast<const void *>(
					    static_cast<const uint8_t *>(spk_mfa_in_.p) + prev_off);
		void *out_ptr = static_cast<uint8_t *>(spk_mfa_in_.p) + cur_off;

		rc = conv1d_reflect(in_ptr, blk.tdnn1, spk_y_.p, T, 1u);
		if (rc == 0) {
			if (rt_->copy_d2d(spk_r2_.p, spk_y_.p, chunk_bytes, nullptr, nullptr) !=
			    0) {
				set_err(err, "HipTtsBackend: Res2Net D2D copy failed");
				return -EIO;
			}
		}
		for (uint32_t s = 1u; rc == 0 && s < S; ++s) {
			const uint8_t *ys = static_cast<const uint8_t *>(spk_y_.p) +
			                    static_cast<size_t>(s) * chunk_bytes;
			uint8_t *dst = static_cast<uint8_t *>(spk_r2_.p) +
			               static_cast<size_t>(s) * chunk_bytes;
			if (s == 1u) {
				rc = conv1d_reflect(ys, blk.res2[0], dst, T, 1u);
			} else {
				const uint8_t *prev = static_cast<const uint8_t *>(spk_r2_.p) +
				                      static_cast<size_t>(s - 1u) * chunk_bytes;
				rc = launch(fn_.vec_add, blocks_for(chunk_elems), 1u, 256u,
				            static_cast<const void *>(ys),
				            static_cast<const void *>(prev), spk_slice_.p,
				            chunk_elems);
				if (rc == 0) {
					rc = conv1d_reflect(spk_slice_.p, blk.res2[s - 1u], dst, T,
					                    1u);
				}
			}
		}
		if (rc == 0)
			rc = conv1d_reflect(spk_r2_.p, blk.tdnn2, out_ptr, T, 1u);
		if (rc == 0) {
			rc = launch(fn_.se_mean, C, 1u, 256u, static_cast<const void *>(out_ptr),
			            spk_se_mean_.p, C, T);
		}
		if (rc == 0)
			rc = conv1d_reflect(spk_se_mean_.p, blk.se_conv1, spk_se_mid_.p, 1u, 1u);
		if (rc == 0)
			rc = conv1d_reflect(spk_se_mid_.p, blk.se_conv2, spk_se_gate_.p, 1u, 0u);
		if (rc == 0) {
			const void *res_ptr = (prev_c == C) ? in_ptr : nullptr;
			rc = launch(fn_.se_gate_res, blocks_for(T), C, 256u, out_ptr,
			            static_cast<const void *>(spk_se_gate_.p), res_ptr, C, T);
		}

		prev_off = cur_off;
		cur_off += static_cast<size_t>(C) * T * sizeof(float);
		prev_c = C;
	}

	/* MFA + Attentive Statistics Pooling + Final FC */
	if (rc == 0)
		rc = conv1d_reflect(spk_mfa_in_.p, spk_.mfa, spk_m_.p, T, 1u);
	if (rc == 0) {
		rc = launch(fn_.asp_cat, c4, 1u, 256u, static_cast<const void *>(spk_m_.p),
		            spk_asp_cat_.p, c4, T);
	}
	if (rc == 0)
		rc = conv1d_reflect(spk_asp_cat_.p, spk_.asp_tdnn, spk_asp_h_.p, T, 3u);
	if (rc == 0)
		rc = conv1d_reflect(spk_asp_h_.p, spk_.asp_conv, spk_asp_logits_.p, T, 0u);
	if (rc == 0) {
		rc = launch(fn_.asp_pool, c4, 1u, 256u, static_cast<const void *>(spk_m_.p),
		            static_cast<const void *>(spk_asp_logits_.p), spk_pooled_.p, c4, T);
	}
	if (rc == 0)
		rc = conv1d_reflect(spk_pooled_.p, spk_.fc, spk_out_.p, 1u, 0u);
	if (rc != 0) {
		set_err(err, "HipTtsBackend: speaker_encoder kernel launch failed");
		return rc;
	}

	out_embedding.resize(edim);
	if (rt_->copy_d2h(out_embedding.data(), spk_out_.p,
	                  static_cast<size_t>(edim) * sizeof(float), nullptr, nullptr) != 0) {
		set_err(err, "HipTtsBackend: speaker_embedding D2H copy failed");
		return -EIO;
	}
	return 0;
}

int HipTtsBackend::reserve_speech_encoder(uint32_t n_samples, uint32_t &out_tf_T, uint32_t &out_T,
                                          std::string *err)
{
	uint32_t cur_T = n_samples;
	uint32_t cur_C = cfg_.enc_num_filters;
	uint32_t max_feat_elems = 0u;
	uint32_t max_mid_elems = 1u;
	if (n_samples > kMaxKernelElems ||
	    !checked_mul_u32_bound(cur_C, cur_T, kMaxKernelElems, max_feat_elems)) {
		set_err(err, "HipTtsBackend: speech_encoder SEANet size overflow");
		return -EINVAL;
	}

	for (size_t s = 0u; s < enc_.down_convs.size(); ++s) {
		const uint32_t mid_c = enc_.res_conv1[s].out_ch;
		uint32_t mid_elems = 0u;
		if (!checked_mul_u32_bound(mid_c, cur_T, kMaxKernelElems, mid_elems)) {
			set_err(err, "HipTtsBackend: speech_encoder residual size overflow");
			return -EINVAL;
		}
		max_mid_elems = std::max(max_mid_elems, mid_elems);

		const uint32_t r = enc_.down_convs[s].stride;
		const uint32_t next_T = (cur_T + r - 1u) / r;
		const uint32_t next_C = enc_.down_convs[s].out_ch;
		uint32_t next_elems = 0u;
		if (!checked_mul_u32_bound(next_C, next_T, kMaxKernelElems, next_elems)) {
			set_err(err, "HipTtsBackend: speech_encoder stage size overflow");
			return -EINVAL;
		}
		max_feat_elems = std::max(max_feat_elems, next_elems);
		cur_T = next_T;
		cur_C = next_C;
	}

	const uint32_t H = cfg_.enc_hidden_size;
	out_tf_T = cur_T;
	uint32_t tf_h_elems = 0u;
	if (!checked_mul_u32_bound(H, out_tf_T, kMaxKernelElems, tf_h_elems)) {
		set_err(err, "HipTtsBackend: speech_encoder transformer size overflow");
		return -EINVAL;
	}
	max_feat_elems = std::max(max_feat_elems, tf_h_elems);

	out_T = out_tf_T;
	if (enc_.has_downsample) {
		const uint32_t ds_s = enc_.downsample.stride;
		out_T = (out_tf_T + ds_s - 1u) / ds_s;
	}

	uint32_t q_dim = 0u;
	uint32_t kv_dim = 0u;
	size_t in_bytes = 0u;
	size_t feat_bytes = 0u;
	size_t mid_bytes = 0u;
	size_t tf_h_bytes = 0u;
	size_t tf_q_bytes = 0u;
	size_t tf_kv_bytes = 0u;
	size_t tf_inter_bytes = 0u;
	size_t cb_z_bytes = 0u;
	size_t codes_bytes = 0u;
	if (!checked_mul_u32_bound(cfg_.enc_num_attention_heads, cfg_.enc_head_dim, kMaxKernelElems,
	                           q_dim) ||
	    !checked_mul_u32_bound(cfg_.enc_num_key_value_heads, cfg_.enc_head_dim, kMaxKernelElems,
	                           kv_dim) ||
	    !checked_bytes(n_samples, sizeof(float), in_bytes) ||
	    !checked_bytes(max_feat_elems, sizeof(float), feat_bytes) ||
	    !checked_bytes(max_mid_elems, sizeof(float), mid_bytes) ||
	    !checked_elem_bytes(out_tf_T, H, sizeof(float), tf_h_bytes) ||
	    !checked_elem_bytes(out_tf_T, q_dim, sizeof(float), tf_q_bytes) ||
	    !checked_elem_bytes(out_tf_T, kv_dim, sizeof(float), tf_kv_bytes) ||
	    !checked_elem_bytes(out_tf_T, cfg_.enc_intermediate_size, sizeof(float),
	                        tf_inter_bytes) ||
	    !checked_elem_bytes(out_T, cfg_.enc_codebook_dim, sizeof(float), cb_z_bytes) ||
	    !checked_elem_bytes(out_T, cfg_.num_code_groups, sizeof(int32_t), codes_bytes)) {
		set_err(err, "HipTtsBackend: speech_encoder buffer size overflow");
		return -EINVAL;
	}

	int rc = reserve(enc_in_, in_bytes);
	if (rc == 0)
		rc = reserve(enc_feat_a_, feat_bytes);
	if (rc == 0)
		rc = reserve(enc_feat_b_, feat_bytes);
	if (rc == 0)
		rc = reserve(enc_feat_c_, mid_bytes);
	if (rc == 0)
		rc = reserve(enc_tf_state_, tf_h_bytes);
	if (rc == 0)
		rc = reserve(enc_tf_norm_, tf_h_bytes);
	if (rc == 0)
		rc = reserve(enc_tf_q_, tf_q_bytes);
	if (rc == 0)
		rc = reserve(enc_tf_k_, tf_kv_bytes);
	if (rc == 0)
		rc = reserve(enc_tf_k_cache_, tf_kv_bytes);
	if (rc == 0)
		rc = reserve(enc_tf_v_cache_, tf_kv_bytes);
	if (rc == 0)
		rc = reserve(enc_tf_attn_, tf_q_bytes);
	if (rc == 0)
		rc = reserve(enc_tf_proj_, tf_h_bytes);
	if (rc == 0)
		rc = reserve(enc_tf_mid_, tf_inter_bytes);
	if (rc == 0)
		rc = reserve(enc_sem_z_, cb_z_bytes);
	if (rc == 0)
		rc = reserve(enc_ac_z_, cb_z_bytes);
	if (rc == 0)
		rc = reserve(enc_codes_, codes_bytes);
	if (rc != 0)
		set_err(err, "HipTtsBackend: speech_encoder scratch allocation failed");
	return rc;
}

int HipTtsBackend::encode_audio_codes_impl(const float *pcm_24k, uint32_t n_samples,
                                           std::vector<int32_t> &out_codes, uint32_t &out_n_frames,
                                           std::string *err)
{
	uint32_t tf_T = 0u;
	uint32_t T_out = 0u;
	int rc = reserve_speech_encoder(n_samples, tf_T, T_out, err);
	if (rc != 0)
		return rc;

	rc = upload(enc_in_.p, pcm_24k, static_cast<size_t>(n_samples) * sizeof(float));
	if (rc != 0) {
		set_err(err, "HipTtsBackend: speech_encoder PCM upload failed");
		return rc;
	}

	/* 1. SEANet causal encoder */
	ScratchBuf *cur_buf = &enc_feat_a_;
	ScratchBuf *tmp1 = &enc_feat_b_;
	ScratchBuf *tmp2 = &enc_feat_c_;
	uint32_t cur_T = n_samples;
	uint32_t cur_C = cfg_.enc_num_filters;

	rc = mimi_causal_conv1d(enc_in_.p, enc_.in_conv, cur_buf->p, n_samples, cur_T);
	for (size_t s = 0u; rc == 0 && s < enc_.down_convs.size(); ++s) {
		const uint64_t cur_elems = static_cast<uint64_t>(cur_C) * cur_T;
		const uint32_t mid_c = enc_.res_conv1[s].out_ch;
		const uint64_t mid_elems = static_cast<uint64_t>(mid_c) * cur_T;
		const uint32_t r = enc_.down_convs[s].stride;
		const uint32_t next_T = (cur_T + r - 1u) / r;

		rc = launch(fn_.elu, blocks_for(cur_elems), 1u, 256u,
		            static_cast<const void *>(cur_buf->p), tmp1->p, cur_elems);
		if (rc == 0) {
			rc = mimi_causal_conv1d(tmp1->p, enc_.res_conv1[s], tmp2->p, cur_T, cur_T);
		}
		if (rc == 0) {
			rc = launch(fn_.elu, blocks_for(mid_elems), 1u, 256u,
			            static_cast<const void *>(tmp2->p), tmp2->p, mid_elems);
		}
		if (rc == 0) {
			rc = mimi_causal_conv1d(tmp2->p, enc_.res_conv2[s], cur_buf->p, cur_T,
			                        cur_T, true);
		}
		if (rc == 0) {
			rc = launch(fn_.elu, blocks_for(cur_elems), 1u, 256u,
			            static_cast<const void *>(cur_buf->p), cur_buf->p, cur_elems);
		}
		if (rc == 0) {
			rc = mimi_causal_conv1d(cur_buf->p, enc_.down_convs[s], tmp1->p, cur_T,
			                        next_T);
		}
		std::swap(cur_buf, tmp1);
		cur_T = next_T;
		cur_C = enc_.down_convs[s].out_ch;
	}

	if (rc == 0) {
		const uint64_t final_elems = static_cast<uint64_t>(cur_C) * cur_T;
		rc = launch(fn_.elu, blocks_for(final_elems), 1u, 256u,
		            static_cast<const void *>(cur_buf->p), cur_buf->p, final_elems);
	}
	if (rc == 0) {
		rc = mimi_causal_conv1d(cur_buf->p, enc_.out_conv, tmp1->p, cur_T, cur_T);
		std::swap(cur_buf, tmp1);
	}

	/* 2. Causal encoder transformer ([tf_T, enc_hidden_size]) */
	const uint32_t H = cfg_.enc_hidden_size;
	const uint32_t n_heads = cfg_.enc_num_attention_heads;
	const uint32_t n_kv_heads = cfg_.enc_num_key_value_heads;
	const uint32_t head_dim = cfg_.enc_head_dim;
	const uint32_t inter = cfg_.enc_intermediate_size;
	if (rc == 0)
		rc = transpose_f32(cur_buf->p, enc_tf_state_.p, H, tf_T);

	for (uint32_t l = 0u; rc == 0 && l < cfg_.enc_num_hidden_layers; ++l) {
		const auto &lw = enc_.tf_layers[l];
		rc = launch(fn_.layernorm_rows, tf_T, 1u, 256u,
		            static_cast<const void *>(enc_tf_state_.p),
		            static_cast<const void *>(lw.input_ln_w.p),
		            static_cast<const void *>(lw.input_ln_b.p), enc_tf_norm_.p, tf_T, H,
		            cfg_.enc_norm_eps);
		if (rc == 0)
			rc = linear_f32(enc_tf_norm_.p, tf_T, lw.q_proj, enc_tf_q_.p);
		if (rc == 0)
			rc = linear_f32(enc_tf_norm_.p, tf_T, lw.k_proj, enc_tf_k_.p);
		if (rc == 0) {
			rc = linear_f32(enc_tf_norm_.p, tf_T, lw.v_proj, enc_tf_v_cache_.p);
		}
		if (rc == 0) {
			rc = launch(fn_.qk_norm_rope, tf_T, n_heads + n_kv_heads, 256u, enc_tf_q_.p,
			            static_cast<const void *>(enc_tf_k_.p), enc_tf_k_cache_.p,
			            static_cast<const void *>(nullptr),
			            static_cast<const void *>(nullptr),
			            static_cast<const void *>(enc_inv_freq_.p), tf_T, 0u, n_heads,
			            n_kv_heads, head_dim, cfg_.enc_norm_eps, 0u);
		}
		if (rc == 0) {
			rc = launch(fn_.gqa_attn, tf_T, n_heads, 256u,
			            static_cast<const void *>(enc_tf_q_.p),
			            static_cast<const void *>(enc_tf_k_cache_.p),
			            static_cast<const void *>(enc_tf_v_cache_.p), enc_tf_attn_.p,
			            tf_T, 0u, tf_T, n_heads, n_kv_heads, head_dim,
			            cfg_.enc_sliding_window);
		}
		if (rc == 0)
			rc = linear_f32(enc_tf_attn_.p, tf_T, lw.o_proj, enc_tf_proj_.p);
		if (rc == 0) {
			const uint64_t elems = static_cast<uint64_t>(tf_T) * H;
			rc = launch(fn_.layer_scale_add, blocks_for(elems), 1u, 256u,
			            enc_tf_state_.p, static_cast<const void *>(enc_tf_proj_.p),
			            static_cast<const void *>(lw.attn_scale.p), tf_T, H);
		}
		if (rc == 0) {
			rc = launch(fn_.layernorm_rows, tf_T, 1u, 256u,
			            static_cast<const void *>(enc_tf_state_.p),
			            static_cast<const void *>(lw.post_attn_ln_w.p),
			            static_cast<const void *>(lw.post_attn_ln_b.p), enc_tf_norm_.p,
			            tf_T, H, cfg_.enc_norm_eps);
		}
		if (rc == 0)
			rc = linear_f32(enc_tf_norm_.p, tf_T, lw.fc1, enc_tf_mid_.p);
		if (rc == 0) {
			const uint64_t mid_elems = static_cast<uint64_t>(tf_T) * inter;
			rc = launch(fn_.gelu_exact, blocks_for(mid_elems), 1u, 256u,
			            static_cast<const void *>(enc_tf_mid_.p), enc_tf_mid_.p,
			            mid_elems);
		}
		if (rc == 0)
			rc = linear_f32(enc_tf_mid_.p, tf_T, lw.fc2, enc_tf_proj_.p);
		if (rc == 0) {
			const uint64_t elems = static_cast<uint64_t>(tf_T) * H;
			rc = launch(fn_.layer_scale_add, blocks_for(elems), 1u, 256u,
			            enc_tf_state_.p, static_cast<const void *>(enc_tf_proj_.p),
			            static_cast<const void *>(lw.mlp_scale.p), tf_T, H);
		}
	}

	/* 3. Optional 25 Hz -> 12.5 Hz causal downsample */
	if (rc == 0 && enc_.has_downsample) {
		rc = transpose_f32(enc_tf_state_.p, cur_buf->p, tf_T, H);
		if (rc == 0) {
			rc = mimi_causal_conv1d(cur_buf->p, enc_.downsample, tmp1->p, tf_T, T_out,
			                        /*add_residual=*/false,
			                        /*replicate=*/true);
		}
		if (rc == 0)
			rc = transpose_f32(tmp1->p, enc_tf_state_.p, H, T_out);
	}

	/* 4. Split semantic + acoustic RVQ quantization */
	const uint32_t G = cfg_.num_code_groups;
	const uint32_t cb_dim = cfg_.enc_codebook_dim;
	const uint32_t cb_size = cfg_.enc_codebook_size;
	if (rc == 0)
		rc = linear_f32(enc_tf_state_.p, T_out, enc_.sem_in_proj, enc_sem_z_.p);
	if (rc == 0)
		rc = linear_f32(enc_tf_state_.p, T_out, enc_.ac_in_proj, enc_ac_z_.p);
	if (rc == 0) {
		rc = launch(fn_.rvq_nearest_l2, T_out, 1u, 256u, enc_sem_z_.p,
		            static_cast<const void *>(enc_.sem_codebook.p), enc_codes_.p, T_out,
		            cb_size, cb_dim, G, 0u, 0u);
	}
	for (uint32_t g = 0u; rc == 0 && g < G - 1u; ++g) {
		rc = launch(fn_.rvq_nearest_l2, T_out, 1u, 256u, enc_ac_z_.p,
		            static_cast<const void *>(enc_.ac_codebooks[g].p), enc_codes_.p, T_out,
		            cb_size, cb_dim, G, g + 1u, 1u);
	}
	if (rc != 0) {
		set_err(err, "HipTtsBackend: speech_encoder kernel launch failed");
		return rc;
	}

	const size_t total_codes = static_cast<size_t>(T_out) * G;
	out_codes.resize(total_codes);
	out_n_frames = T_out;
	if (rt_->copy_d2h(out_codes.data(), enc_codes_.p, total_codes * sizeof(int32_t), nullptr,
	                  nullptr) != 0) {
		set_err(err, "HipTtsBackend: speech_encoder codes D2H copy failed");
		return -EIO;
	}
	return 0;
}

} /* namespace tts_hip_detail */

} /* namespace cinder */
