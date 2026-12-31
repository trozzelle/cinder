/*
 * Cinder: modalities/tts/core/hip/tts_hip_weights.cpp
 */

#include "modalities/tts/core/hip/internal/tts_hip_impl.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cinder
{
namespace tts_hip_detail
{

int HipTtsBackend::upload(void *dst, const void *src, size_t bytes)
{
	return rt_ ? rt_->copy_h2d_chunked(dst, src, bytes, nullptr, nullptr) : -ENODEV;
}

int HipTtsBackend::upload_vec_f32(const std::vector<float> &v, DevVec &out, std::string *err,
                                  const char *what)
{
	out = DevVec();
	if (v.empty())
		return 0;
	if (v.size() > std::numeric_limits<uint32_t>::max()) {
		set_err(err, std::string("HipTtsBackend: vector too large: ") + what);
		return -EINVAL;
	}
	out.p = alloc_dev(v.size() * sizeof(float));
	if (!out.p) {
		set_err(err, "HipTtsBackend: device allocation failed");
		return -ENOMEM;
	}
	out.n = static_cast<uint32_t>(v.size());
	const int rc = upload(out.p, v.data(), v.size() * sizeof(float));
	if (rc != 0)
		set_err(err, std::string("HipTtsBackend: upload failed for ") + what);
	return rc;
}

int HipTtsBackend::upload_mat_f16(const std::vector<float> &v, uint64_t rows, uint64_t cols,
                                  DevMatF16 &out, std::string *err, const char *what)
{
	out = DevMatF16();
	if (rows == 0u || cols == 0u || v.size() != rows * cols ||
	    rows > std::numeric_limits<uint32_t>::max() ||
	    cols > std::numeric_limits<uint32_t>::max()) {
		set_err(err, std::string("HipTtsBackend: unexpected matrix shape: ") + what);
		return -EINVAL;
	}
	std::vector<uint16_t> h(v.size());
	for (size_t i = 0u; i < v.size(); ++i)
		h[i] = f32_to_f16_bits(v[i]);
	out.w = alloc_dev(h.size() * sizeof(uint16_t));
	if (!out.w) {
		set_err(err, "HipTtsBackend: device allocation failed");
		return -ENOMEM;
	}
	out.rows = static_cast<uint32_t>(rows);
	out.cols = static_cast<uint32_t>(cols);
	const int rc = upload(out.w, h.data(), h.size() * sizeof(uint16_t));
	if (rc != 0)
		set_err(err, std::string("HipTtsBackend: upload failed for ") + what);
	return rc;
}

int HipTtsBackend::upload_mat_f32(const std::vector<float> &v, uint64_t rows, uint64_t cols,
                                  DevMatF32 &out, std::string *err, const char *what)
{
	out = DevMatF32();
	if (rows == 0u || cols == 0u || v.size() != rows * cols ||
	    rows > std::numeric_limits<uint32_t>::max() ||
	    cols > std::numeric_limits<uint32_t>::max()) {
		set_err(err, std::string("HipTtsBackend: unexpected matrix shape: ") + what);
		return -EINVAL;
	}
	out.w = alloc_dev(v.size() * sizeof(float));
	if (!out.w) {
		set_err(err, "HipTtsBackend: device allocation failed");
		return -ENOMEM;
	}
	out.rows = static_cast<uint32_t>(rows);
	out.cols = static_cast<uint32_t>(cols);
	const int rc = upload(out.w, v.data(), v.size() * sizeof(float));
	if (rc != 0)
		set_err(err, std::string("HipTtsBackend: upload failed for ") + what);
	return rc;
}

int HipTtsBackend::upload_linear_f16(const TtsLinearF32 &src, DevLinearF16 &dst, std::string *err,
                                     const char *what)
{
	int rc = upload_mat_f16(src.weight, src.out_dim, src.in_dim, dst.w, err, what);
	if (rc == 0)
		rc = upload_vec_f32(src.bias, dst.b, err, what);
	return rc;
}

int HipTtsBackend::upload_linear_f32(const TtsLinearF32 &src, DevLinearF32 &dst, std::string *err,
                                     const char *what)
{
	int rc = upload_mat_f32(src.weight, src.out_dim, src.in_dim, dst.w, err, what);
	if (rc == 0)
		rc = upload_vec_f32(src.bias, dst.b, err, what);
	return rc;
}

int HipTtsBackend::upload_conv1d_f32(const TtsConv1dF32 &src, DevConv1dF32 &dst, std::string *err,
                                     const char *what)
{
	dst.out_ch = src.out_channels;
	dst.in_ch = src.in_channels;
	dst.ksize = src.kernel_size;
	dst.stride = src.stride;
	dst.dilation = src.dilation;
	dst.groups = src.groups;
	int rc = upload_vec_f32(src.weight, dst.w, err, what);
	if (rc == 0)
		rc = upload_vec_f32(src.bias, dst.b, err, what);
	return rc;
}

int HipTtsBackend::upload_conv_t_f32(const TtsConvTranspose1dF32 &src, DevConvTranspose1dF32 &dst,
                                     std::string *err, const char *what)
{
	dst.in_ch = src.in_channels;
	dst.out_ch = src.out_channels;
	dst.ksize = src.kernel_size;
	dst.stride = src.stride;
	int rc = upload_vec_f32(src.weight, dst.w, err, what);
	if (rc == 0)
		rc = upload_vec_f32(src.bias, dst.b, err, what);
	return rc;
}

int HipTtsBackend::upload_snake_f32(const TtsSnakeBetaF32 &src, DevSnakeBetaF32 &dst,
                                    std::string *err, const char *what)
{
	int rc = upload_vec_f32(src.alpha, dst.alpha, err, what);
	if (rc == 0)
		rc = upload_vec_f32(src.beta, dst.beta, err, what);
	return rc;
}

int HipTtsBackend::upload_inv_freq(uint32_t head_dim, float theta, DevVec &dst, std::string *err,
                                   const char *what)
{
	const uint32_t half = head_dim / 2u;
	std::vector<float> inv_freq(half);
	const double dtheta = static_cast<double>(theta);
	const double ddim = static_cast<double>(head_dim);
	for (uint32_t i = 0u; i < half; ++i) {
		inv_freq[i] = static_cast<float>(
			1.0 / std::pow(dtheta, static_cast<double>(2u * i) / ddim));
	}
	return upload_vec_f32(inv_freq, dst, err, what);
}

int HipTtsBackend::upload_qwen3_layers_f16(const std::vector<TtsQwen3LayerWeights> &src,
                                           std::vector<DevQwen3LayerF16> &dst, std::string *err,
                                           const char *prefix)
{
	dst.resize(src.size());
	for (size_t l = 0u; l < src.size(); ++l) {
		const auto &sw = src[l];
		auto &dw = dst[l];
		int rc = upload_vec_f32(sw.input_ln, dw.input_ln, err, prefix);
		if (rc == 0)
			rc = upload_vec_f32(sw.post_attn_ln, dw.post_attn_ln, err, prefix);
		if (rc == 0)
			rc = upload_vec_f32(sw.q_norm, dw.q_norm, err, prefix);
		if (rc == 0)
			rc = upload_vec_f32(sw.k_norm, dw.k_norm, err, prefix);
		if (rc == 0)
			rc = upload_linear_f16(sw.q_proj, dw.q_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f16(sw.k_proj, dw.k_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f16(sw.v_proj, dw.v_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f16(sw.o_proj, dw.o_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f16(sw.gate_proj, dw.gate_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f16(sw.up_proj, dw.up_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f16(sw.down_proj, dw.down_proj, err, prefix);
		if (rc != 0)
			return rc;
	}
	return 0;
}

int HipTtsBackend::upload_qwen3_layers_f32(const std::vector<TtsQwen3LayerWeights> &src,
                                           std::vector<DevQwen3LayerF32> &dst, std::string *err,
                                           const char *prefix)
{
	dst.resize(src.size());
	for (size_t l = 0u; l < src.size(); ++l) {
		const auto &sw = src[l];
		auto &dw = dst[l];
		int rc = upload_vec_f32(sw.input_ln, dw.input_ln, err, prefix);
		if (rc == 0)
			rc = upload_vec_f32(sw.post_attn_ln, dw.post_attn_ln, err, prefix);
		if (rc == 0)
			rc = upload_vec_f32(sw.q_norm, dw.q_norm, err, prefix);
		if (rc == 0)
			rc = upload_vec_f32(sw.k_norm, dw.k_norm, err, prefix);
		if (rc == 0)
			rc = upload_vec_f32(sw.attn_scale, dw.attn_scale, err, prefix);
		if (rc == 0)
			rc = upload_vec_f32(sw.mlp_scale, dw.mlp_scale, err, prefix);
		if (rc == 0)
			rc = upload_linear_f32(sw.q_proj, dw.q_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f32(sw.k_proj, dw.k_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f32(sw.v_proj, dw.v_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f32(sw.o_proj, dw.o_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f32(sw.gate_proj, dw.gate_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f32(sw.up_proj, dw.up_proj, err, prefix);
		if (rc == 0)
			rc = upload_linear_f32(sw.down_proj, dw.down_proj, err, prefix);
		if (rc != 0)
			return rc;
	}
	return 0;
}

int HipTtsBackend::upload_weights(const TtsHostWeights &w, const Qwen3TtsConfig &cfg,
                                  std::string *err)
{
	int rc = upload_inv_freq(cfg.head_dim, cfg.rope_theta, talker_inv_freq_, err,
	                         "talker.inv_freq");
	if (rc == 0)
		rc = upload_inv_freq(cfg.cp_head_dim, cfg.cp_rope_theta, cp_inv_freq_, err,
		                     "cp.inv_freq");
	if (rc == 0)
		rc = upload_inv_freq(cfg.dec_head_dim, cfg.dec_rope_theta, dec_inv_freq_, err,
		                     "dec.inv_freq");
	if (rc == 0)
		rc = upload_qwen3_layers_f16(w.talker_layers, talker_layers_, err, "talker.layer");
	if (rc == 0)
		rc = upload_vec_f32(w.talker_norm, talker_norm_, err, "talker.norm");
	if (rc == 0)
		rc = upload_linear_f16(w.talker_codec_head, talker_codec_head_, err,
		                       "talker.codec_head");

	has_small_to_mtp_ = w.has_small_to_mtp;
	if (rc == 0 && has_small_to_mtp_) {
		rc = upload_linear_f16(w.small_to_mtp_proj, small_to_mtp_proj_, err,
		                       "cp.small_to_mtp");
	}
	if (rc == 0)
		rc = upload_qwen3_layers_f16(w.cp_layers, cp_layers_, err, "cp.layer");
	if (rc == 0)
		rc = upload_vec_f32(w.cp_norm, cp_norm_, err, "cp.norm");
	if (rc == 0) {
		cp_lm_heads_.resize(w.cp_lm_heads.size());
		for (size_t g = 0u; rc == 0 && g < w.cp_lm_heads.size(); ++g) {
			rc = upload_linear_f16(w.cp_lm_heads[g], cp_lm_heads_[g], err,
			                       "cp.lm_head");
		}
	}

	/* 12 Hz Speech Tokenizer Decoder (FP32) */
	const auto &sdec = w.decoder;
	dec_.vq_dim = sdec.vq_dim;
	if (rc == 0)
		rc = upload_vec_f32(sdec.rvq_first_codebook, dec_.rvq_first_cb, err,
		                    "dec.rvq_first_cb");
	if (rc == 0)
		rc = upload_linear_f32(sdec.rvq_first_out_proj, dec_.rvq_first_out_proj, err,
		                       "dec.rvq_first_out_proj");
	if (rc == 0) {
		std::vector<float> flat_rest;
		size_t total_rest = 0u;
		for (const auto &cb : sdec.rvq_rest_codebooks)
			total_rest += cb.size();
		flat_rest.reserve(total_rest);
		for (const auto &cb : sdec.rvq_rest_codebooks)
			flat_rest.insert(flat_rest.end(), cb.begin(), cb.end());
		rc = upload_vec_f32(flat_rest, dec_.rvq_rest_cbs, err, "dec.rvq_rest_cbs");
	}
	if (rc == 0)
		rc = upload_linear_f32(sdec.rvq_rest_out_proj, dec_.rvq_rest_out_proj, err,
		                       "dec.rvq_rest_out_proj");
	if (rc == 0)
		rc = upload_conv1d_f32(sdec.pre_conv, dec_.pre_conv, err, "dec.pre_conv");
	if (rc == 0)
		rc = upload_linear_f32(sdec.pre_tf_in_proj, dec_.pre_tf_in_proj, err,
		                       "dec.pre_tf_in_proj");
	if (rc == 0)
		rc = upload_qwen3_layers_f32(sdec.pre_tf_layers, dec_.pre_tf_layers, err,
		                             "dec.pre_tf_layer");
	if (rc == 0)
		rc = upload_vec_f32(sdec.pre_tf_norm, dec_.pre_tf_norm, err, "dec.pre_tf_norm");
	if (rc == 0)
		rc = upload_linear_f32(sdec.pre_tf_out_proj, dec_.pre_tf_out_proj, err,
		                       "dec.pre_tf_out_proj");

	dec_.upsample.resize(sdec.upsample.size());
	for (size_t i = 0u; rc == 0 && i < sdec.upsample.size(); ++i) {
		const auto &su = sdec.upsample[i];
		auto &du = dec_.upsample[i];
		rc = upload_conv_t_f32(su.conv_t, du.conv_t, err, "dec.up.conv_t");
		if (rc == 0)
			rc = upload_conv1d_f32(su.convnext.dwconv, du.convnext.dwconv, err,
			                       "dec.up.dwconv");
		if (rc == 0)
			rc = upload_vec_f32(su.convnext.norm_w, du.convnext.norm_w, err,
			                    "dec.up.norm_w");
		if (rc == 0)
			rc = upload_vec_f32(su.convnext.norm_b, du.convnext.norm_b, err,
			                    "dec.up.norm_b");
		if (rc == 0)
			rc = upload_linear_f32(su.convnext.pwconv1, du.convnext.pwconv1, err,
			                       "dec.up.pwconv1");
		if (rc == 0)
			rc = upload_linear_f32(su.convnext.pwconv2, du.convnext.pwconv2, err,
			                       "dec.up.pwconv2");
		if (rc == 0)
			rc = upload_vec_f32(su.convnext.gamma, du.convnext.gamma, err,
			                    "dec.up.gamma");
	}
	if (rc == 0)
		rc = upload_conv1d_f32(sdec.dec_in_conv, dec_.dec_in_conv, err, "dec.in_conv");

	dec_.dec_blocks.resize(sdec.dec_blocks.size());
	for (size_t b = 0u; rc == 0 && b < sdec.dec_blocks.size(); ++b) {
		const auto &sb = sdec.dec_blocks[b];
		auto &db = dec_.dec_blocks[b];
		rc = upload_snake_f32(sb.snake, db.snake, err, "dec.block.snake");
		if (rc == 0)
			rc = upload_conv_t_f32(sb.conv_t, db.conv_t, err, "dec.block.conv_t");
		for (size_t u = 0u; rc == 0 && u < 3u; ++u) {
			rc = upload_snake_f32(sb.res_units[u].act1, db.res_units[u].act1, err,
			                      "dec.ru.act1");
			if (rc == 0)
				rc = upload_conv1d_f32(sb.res_units[u].conv1, db.res_units[u].conv1,
				                       err, "dec.ru.conv1");
			if (rc == 0)
				rc = upload_snake_f32(sb.res_units[u].act2, db.res_units[u].act2,
				                      err, "dec.ru.act2");
			if (rc == 0)
				rc = upload_conv1d_f32(sb.res_units[u].conv2, db.res_units[u].conv2,
				                       err, "dec.ru.conv2");
		}
	}
	if (rc == 0)
		rc = upload_snake_f32(sdec.dec_out_snake, dec_.dec_out_snake, err, "dec.out_snake");
	if (rc == 0)
		rc = upload_conv1d_f32(sdec.dec_out_conv, dec_.dec_out_conv, err, "dec.out_conv");

	/* Optional Base ECAPA-TDNN Speaker Encoder (FP32) */
	if (rc == 0 && w.has_speaker_encoder) {
		has_speaker_encoder_ = true;
		const auto &sspk = w.speaker_encoder;
		rc = upload_conv1d_f32(sspk.block0, spk_.block0, err, "spk.block0");
		for (size_t b = 0u; rc == 0 && b < 3u; ++b) {
			const auto &sb = sspk.blocks[b];
			auto &db = spk_.blocks[b];
			rc = upload_conv1d_f32(sb.tdnn1, db.tdnn1, err, "spk.tdnn1");
			db.res2.resize(sb.res2.size());
			for (size_t s = 0u; rc == 0 && s < sb.res2.size(); ++s) {
				rc = upload_conv1d_f32(sb.res2[s], db.res2[s], err, "spk.res2");
			}
			if (rc == 0)
				rc = upload_conv1d_f32(sb.tdnn2, db.tdnn2, err, "spk.tdnn2");
			if (rc == 0)
				rc = upload_conv1d_f32(sb.se_conv1, db.se_conv1, err,
				                       "spk.se_conv1");
			if (rc == 0)
				rc = upload_conv1d_f32(sb.se_conv2, db.se_conv2, err,
				                       "spk.se_conv2");
		}
		if (rc == 0)
			rc = upload_conv1d_f32(sspk.mfa, spk_.mfa, err, "spk.mfa");
		if (rc == 0)
			rc = upload_conv1d_f32(sspk.asp_tdnn, spk_.asp_tdnn, err, "spk.asp_tdnn");
		if (rc == 0)
			rc = upload_conv1d_f32(sspk.asp_conv, spk_.asp_conv, err, "spk.asp_conv");
		if (rc == 0)
			rc = upload_conv1d_f32(sspk.fc, spk_.fc, err, "spk.fc");
	}

	/* Optional Base Mimi 12 Hz Speech Tokenizer Encoder (FP32) */
	if (rc == 0 && w.has_speech_encoder) {
		has_speech_encoder_ = true;
		const auto &senc = w.speech_encoder;
		rc = upload_inv_freq(cfg.enc_head_dim, cfg.enc_rope_theta, enc_inv_freq_, err,
		                     "enc.inv_freq");
		if (rc == 0)
			rc = upload_conv1d_f32(senc.in_conv, enc_.in_conv, err, "enc.in_conv");
		enc_.res_conv1.resize(senc.res_units.size());
		enc_.res_conv2.resize(senc.res_units.size());
		enc_.down_convs.resize(senc.down_convs.size());
		for (size_t s = 0u; rc == 0 && s < senc.res_units.size(); ++s) {
			rc = upload_conv1d_f32(senc.res_units[s].conv1, enc_.res_conv1[s], err,
			                       "enc.res_conv1");
			if (rc == 0)
				rc = upload_conv1d_f32(senc.res_units[s].conv2, enc_.res_conv2[s],
				                       err, "enc.res_conv2");
			if (rc == 0)
				rc = upload_conv1d_f32(senc.down_convs[s], enc_.down_convs[s], err,
				                       "enc.down_conv");
		}
		if (rc == 0)
			rc = upload_conv1d_f32(senc.out_conv, enc_.out_conv, err, "enc.out_conv");

		enc_.tf_layers.resize(senc.tf_layers.size());
		for (size_t l = 0u; rc == 0 && l < senc.tf_layers.size(); ++l) {
			const auto &sl = senc.tf_layers[l];
			auto &dl = enc_.tf_layers[l];
			rc = upload_vec_f32(sl.input_ln_w, dl.input_ln_w, err, "enc.tf.in_ln_w");
			if (rc == 0)
				rc = upload_vec_f32(sl.input_ln_b, dl.input_ln_b, err,
				                    "enc.tf.in_ln_b");
			if (rc == 0)
				rc = upload_vec_f32(sl.post_attn_ln_w, dl.post_attn_ln_w, err,
				                    "enc.tf.post_ln_w");
			if (rc == 0)
				rc = upload_vec_f32(sl.post_attn_ln_b, dl.post_attn_ln_b, err,
				                    "enc.tf.post_ln_b");
			if (rc == 0)
				rc = upload_vec_f32(sl.attn_scale, dl.attn_scale, err,
				                    "enc.tf.attn_scale");
			if (rc == 0)
				rc = upload_vec_f32(sl.mlp_scale, dl.mlp_scale, err,
				                    "enc.tf.mlp_scale");
			if (rc == 0)
				rc = upload_linear_f32(sl.q_proj, dl.q_proj, err, "enc.tf.q_proj");
			if (rc == 0)
				rc = upload_linear_f32(sl.k_proj, dl.k_proj, err, "enc.tf.k_proj");
			if (rc == 0)
				rc = upload_linear_f32(sl.v_proj, dl.v_proj, err, "enc.tf.v_proj");
			if (rc == 0)
				rc = upload_linear_f32(sl.o_proj, dl.o_proj, err, "enc.tf.o_proj");
			if (rc == 0)
				rc = upload_linear_f32(sl.fc1, dl.fc1, err, "enc.tf.fc1");
			if (rc == 0)
				rc = upload_linear_f32(sl.fc2, dl.fc2, err, "enc.tf.fc2");
		}
		enc_.has_downsample = senc.has_downsample;
		if (rc == 0 && enc_.has_downsample) {
			rc = upload_conv1d_f32(senc.downsample, enc_.downsample, err,
			                       "enc.downsample");
		}
		if (rc == 0)
			rc = upload_linear_f32(senc.sem_in_proj, enc_.sem_in_proj, err,
			                       "enc.sem_in_proj");
		if (rc == 0)
			rc = upload_vec_f32(senc.sem_codebook, enc_.sem_codebook, err,
			                    "enc.sem_codebook");
		if (rc == 0)
			rc = upload_linear_f32(senc.ac_in_proj, enc_.ac_in_proj, err,
			                       "enc.ac_in_proj");
		enc_.ac_codebooks.resize(senc.ac_codebooks.size());
		for (size_t g = 0u; rc == 0 && g < senc.ac_codebooks.size(); ++g) {
			rc = upload_vec_f32(senc.ac_codebooks[g], enc_.ac_codebooks[g], err,
			                    "enc.ac_codebook");
		}
	}

	return rc;
}

} /* namespace tts_hip_detail */

} /* namespace cinder */
