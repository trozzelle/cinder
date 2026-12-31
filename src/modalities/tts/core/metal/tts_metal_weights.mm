/*
 * Cinder: modalities/tts/core/metal/tts_metal_weights.mm
 */

#include "modalities/tts/core/metal/internal/tts_metal_impl.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cinder
{
namespace tts_metal_detail
{

int MetalTtsBackend::upload_f32(const std::vector<float> &v, id<MTLBuffer> &out)
{
	if (v.empty())
		return 0;
	out = rt_->alloc_shared_buffer(v.size() * sizeof(float), v.data());
	if (out == nil)
		return -ENOMEM;
	mem_bytes_ += static_cast<size_t>([out length]);
	return 0;
}

int MetalTtsBackend::upload_f16(const std::vector<float> &v, id<MTLBuffer> &out)
{
	if (v.empty())
		return 0;
	id<MTLBuffer> b = new_shared(v.size() * sizeof(_Float16));
	if (b == nil)
		return -ENOMEM;
	_Float16 *dst = static_cast<_Float16 *>([b contents]);
	for (size_t i = 0u; i < v.size(); ++i)
		dst[i] = static_cast<_Float16>(v[i]);
	out = b;
	return 0;
}

int MetalTtsBackend::upload_linear(const TtsLinearF32 &src, bool use_f32, DevLinear &dst)
{
	dst.out_dim = src.out_dim;
	dst.in_dim = src.in_dim;
	dst.is_f32 = use_f32;
	int rc = use_f32 ? upload_f32(src.weight, dst.w) : upload_f16(src.weight, dst.w);
	if (rc == 0)
		rc = upload_f32(src.bias, dst.b);
	return rc;
}

int MetalTtsBackend::upload_conv1d(const TtsConv1dF32 &src, DevConv1d &dst)
{
	dst.out_channels = src.out_channels;
	dst.in_channels = src.in_channels;
	dst.kernel_size = src.kernel_size;
	dst.stride = src.stride;
	dst.dilation = src.dilation;
	dst.groups = src.groups;
	int rc = upload_f32(src.weight, dst.w);
	if (rc == 0)
		rc = upload_f32(src.bias, dst.b);
	return rc;
}

int MetalTtsBackend::upload_conv_transpose1d(const TtsConvTranspose1dF32 &src,
                                             DevConvTranspose1d &dst)
{
	dst.in_channels = src.in_channels;
	dst.out_channels = src.out_channels;
	dst.kernel_size = src.kernel_size;
	dst.stride = src.stride;
	int rc = upload_f32(src.weight, dst.w);
	if (rc == 0)
		rc = upload_f32(src.bias, dst.b);
	return rc;
}

int MetalTtsBackend::upload_snake(const TtsSnakeBetaF32 &src, uint32_t channels, DevSnakeBeta &dst)
{
	dst.channels = channels;
	int rc = upload_f32(src.alpha, dst.alpha);
	if (rc == 0)
		rc = upload_f32(src.beta, dst.beta);
	return rc;
}

int MetalTtsBackend::upload_qwen3_layer(const TtsQwen3LayerWeights &src, bool use_f32,
                                        DevQwen3Layer &dst)
{
	int rc = upload_f32(src.input_ln, dst.input_ln);
	if (rc == 0)
		rc = upload_f32(src.post_attn_ln, dst.post_attn_ln);
	if (rc == 0)
		rc = upload_f32(src.q_norm, dst.q_norm);
	if (rc == 0)
		rc = upload_f32(src.k_norm, dst.k_norm);
	if (rc == 0)
		rc = upload_f32(src.attn_scale, dst.attn_scale);
	if (rc == 0)
		rc = upload_f32(src.mlp_scale, dst.mlp_scale);
	if (rc == 0)
		rc = upload_linear(src.q_proj, use_f32, dst.q_proj);
	if (rc == 0)
		rc = upload_linear(src.k_proj, use_f32, dst.k_proj);
	if (rc == 0)
		rc = upload_linear(src.v_proj, use_f32, dst.v_proj);
	if (rc == 0)
		rc = upload_linear(src.o_proj, use_f32, dst.o_proj);
	if (rc == 0)
		rc = upload_linear(src.gate_proj, use_f32, dst.gate_proj);
	if (rc == 0)
		rc = upload_linear(src.up_proj, use_f32, dst.up_proj);
	if (rc == 0)
		rc = upload_linear(src.down_proj, use_f32, dst.down_proj);
	return rc;
}

int MetalTtsBackend::upload_weights(const TtsHostWeights &w)
{
	int rc = 0;

	/* Talker (FP16 linears, FP32 norms/inv_freq) */
	talker_layers_.resize(w.talker_layers.size());
	for (size_t l = 0u; rc == 0 && l < w.talker_layers.size(); ++l)
		rc = upload_qwen3_layer(w.talker_layers[l], false, talker_layers_[l]);
	if (rc == 0)
		rc = upload_f32(w.talker_norm, talker_norm_);
	if (rc == 0)
		rc = upload_linear(w.talker_codec_head, false, talker_codec_head_);
	if (rc == 0)
		rc = upload_f32(build_inv_freq(cfg_.head_dim, cfg_.rope_theta), tk_inv_freq_);

	/* CodePredictor (FP16 linears, FP32 norms/inv_freq) */
	has_small_to_mtp_ = w.has_small_to_mtp;
	if (rc == 0 && has_small_to_mtp_)
		rc = upload_linear(w.small_to_mtp_proj, false, small_to_mtp_proj_);
	cp_layers_.resize(w.cp_layers.size());
	for (size_t l = 0u; rc == 0 && l < w.cp_layers.size(); ++l)
		rc = upload_qwen3_layer(w.cp_layers[l], false, cp_layers_[l]);
	if (rc == 0)
		rc = upload_f32(w.cp_norm, cp_norm_w_);
	cp_lm_heads_.resize(w.cp_lm_heads.size());
	for (size_t g = 0u; rc == 0 && g < w.cp_lm_heads.size(); ++g)
		rc = upload_linear(w.cp_lm_heads[g], false, cp_lm_heads_[g]);
	if (rc == 0)
		rc = upload_f32(build_inv_freq(cfg_.cp_head_dim, cfg_.cp_rope_theta), cp_inv_freq_);

	/* 12 Hz Speech Tokenizer Decoder (FP32 weights throughout) */
	const TtsSpeechDecoderWeights &dsrc = w.decoder;
	dec_.vq_dim = dsrc.vq_dim;
	if (rc == 0)
		rc = upload_f32(dsrc.rvq_first_codebook, dec_.rvq_first_cb);
	if (rc == 0)
		rc = upload_linear(dsrc.rvq_first_out_proj, true, dec_.rvq_first_out_proj);
	if (rc == 0 && !dsrc.rvq_rest_codebooks.empty()) {
		const size_t each = dsrc.rvq_rest_codebooks[0].size();
		std::vector<float> flat(dsrc.rvq_rest_codebooks.size() * each, 0.0f);
		for (size_t g = 0u; g < dsrc.rvq_rest_codebooks.size(); ++g) {
			if (dsrc.rvq_rest_codebooks[g].size() != each)
				return -EINVAL;
			std::memcpy(flat.data() + g * each, dsrc.rvq_rest_codebooks[g].data(),
			            each * sizeof(float));
		}
		rc = upload_f32(flat, dec_.rvq_rest_cb);
	}
	if (rc == 0)
		rc = upload_linear(dsrc.rvq_rest_out_proj, true, dec_.rvq_rest_out_proj);
	if (rc == 0)
		rc = upload_conv1d(dsrc.pre_conv, dec_.pre_conv);
	if (rc == 0)
		rc = upload_linear(dsrc.pre_tf_in_proj, true, dec_.pre_tf_in_proj);
	dec_.pre_tf_layers.resize(dsrc.pre_tf_layers.size());
	for (size_t l = 0u; rc == 0 && l < dsrc.pre_tf_layers.size(); ++l)
		rc = upload_qwen3_layer(dsrc.pre_tf_layers[l], true, dec_.pre_tf_layers[l]);
	if (rc == 0)
		rc = upload_f32(dsrc.pre_tf_norm, dec_.pre_tf_norm);
	if (rc == 0)
		rc = upload_linear(dsrc.pre_tf_out_proj, true, dec_.pre_tf_out_proj);
	if (rc == 0)
		rc = upload_f32(build_inv_freq(cfg_.dec_head_dim, cfg_.dec_rope_theta),
		                dec_inv_freq_);

	dec_.upsample.resize(dsrc.upsample.size());
	for (size_t i = 0u; rc == 0 && i < dsrc.upsample.size(); ++i) {
		const auto &us = dsrc.upsample[i];
		auto &ud = dec_.upsample[i];
		rc = upload_conv_transpose1d(us.conv_t, ud.conv_t);
		if (rc == 0)
			rc = upload_conv1d(us.convnext.dwconv, ud.convnext.dwconv);
		if (rc == 0)
			rc = upload_f32(us.convnext.norm_w, ud.convnext.norm_w);
		if (rc == 0)
			rc = upload_f32(us.convnext.norm_b, ud.convnext.norm_b);
		if (rc == 0)
			rc = upload_linear(us.convnext.pwconv1, true, ud.convnext.pwconv1);
		if (rc == 0)
			rc = upload_linear(us.convnext.pwconv2, true, ud.convnext.pwconv2);
		if (rc == 0)
			rc = upload_f32(us.convnext.gamma, ud.convnext.gamma);
	}

	if (rc == 0)
		rc = upload_conv1d(dsrc.dec_in_conv, dec_.dec_in_conv);
	dec_.dec_blocks.resize(dsrc.dec_blocks.size());
	for (size_t b = 0u; rc == 0 && b < dsrc.dec_blocks.size(); ++b) {
		const auto &bs = dsrc.dec_blocks[b];
		auto &bd = dec_.dec_blocks[b];
		const uint32_t c_in = cfg_.dec_decoder_dim >> b;
		const uint32_t c_out = c_in >> 1;
		rc = upload_snake(bs.snake, c_in, bd.snake);
		if (rc == 0)
			rc = upload_conv_transpose1d(bs.conv_t, bd.conv_t);
		for (size_t u = 0u; rc == 0 && u < 3u; ++u) {
			rc = upload_snake(bs.res_units[u].act1, c_out, bd.res_units[u].act1);
			if (rc == 0)
				rc = upload_conv1d(bs.res_units[u].conv1, bd.res_units[u].conv1);
			if (rc == 0)
				rc = upload_snake(bs.res_units[u].act2, c_out,
				                  bd.res_units[u].act2);
			if (rc == 0)
				rc = upload_conv1d(bs.res_units[u].conv2, bd.res_units[u].conv2);
		}
	}

	const uint32_t out_dim = cfg_.dec_decoder_dim >> dec_.dec_blocks.size();
	if (rc == 0)
		rc = upload_snake(dsrc.dec_out_snake, out_dim, dec_.dec_out_snake);
	if (rc == 0)
		rc = upload_conv1d(dsrc.dec_out_conv, dec_.dec_out_conv);

	/* Optional Base speaker_encoder (FP32 weights) */
	if (rc == 0 && w.has_speaker_encoder) {
		const TtsSpeakerEncoderWeights &ssrc = w.speaker_encoder;
		rc = upload_conv1d(ssrc.block0, spk_.block0);
		for (size_t b = 0u; rc == 0 && b < 3u; ++b) {
			const TtsSeRes2NetBlockWeights &bs = ssrc.blocks[b];
			DevSeRes2NetBlock &bd = spk_.blocks[b];
			rc = upload_conv1d(bs.tdnn1, bd.tdnn1);
			bd.res2.resize(bs.res2.size());
			for (size_t s = 0u; rc == 0 && s < bs.res2.size(); ++s)
				rc = upload_conv1d(bs.res2[s], bd.res2[s]);
			if (rc == 0)
				rc = upload_conv1d(bs.tdnn2, bd.tdnn2);
			if (rc == 0)
				rc = upload_conv1d(bs.se_conv1, bd.se_conv1);
			if (rc == 0)
				rc = upload_conv1d(bs.se_conv2, bd.se_conv2);
		}
		if (rc == 0)
			rc = upload_conv1d(ssrc.mfa, spk_.mfa);
		if (rc == 0)
			rc = upload_conv1d(ssrc.asp_tdnn, spk_.asp_tdnn);
		if (rc == 0)
			rc = upload_conv1d(ssrc.asp_conv, spk_.asp_conv);
		if (rc == 0)
			rc = upload_conv1d(ssrc.fc, spk_.fc);
		if (rc == 0)
			has_speaker_encoder_ = true;
	}

	/* Optional Base speech_tokenizer encoder (FP32 weights) */
	if (rc == 0 && w.has_speech_encoder) {
		const TtsSpeechEncoderWeights &esrc = w.speech_encoder;
		rc = upload_conv1d(esrc.in_conv, enc_.in_conv);
		enc_.res_units.resize(esrc.res_units.size());
		enc_.down_convs.resize(esrc.down_convs.size());
		for (size_t s = 0u; rc == 0 && s < esrc.res_units.size(); ++s) {
			rc = upload_conv1d(esrc.res_units[s].conv1, enc_.res_units[s].conv1);
			if (rc == 0)
				rc = upload_conv1d(esrc.res_units[s].conv2,
				                   enc_.res_units[s].conv2);
			if (rc == 0)
				rc = upload_conv1d(esrc.down_convs[s], enc_.down_convs[s]);
		}
		if (rc == 0)
			rc = upload_conv1d(esrc.out_conv, enc_.out_conv);

		enc_.tf_layers.resize(esrc.tf_layers.size());
		for (size_t l = 0u; rc == 0 && l < esrc.tf_layers.size(); ++l) {
			const TtsMimiTransformerLayerWeights &ls = esrc.tf_layers[l];
			DevMimiTfLayer &ld = enc_.tf_layers[l];
			rc = upload_f32(ls.input_ln_w, ld.input_ln_w);
			if (rc == 0)
				rc = upload_f32(ls.input_ln_b, ld.input_ln_b);
			if (rc == 0)
				rc = upload_f32(ls.post_attn_ln_w, ld.post_attn_ln_w);
			if (rc == 0)
				rc = upload_f32(ls.post_attn_ln_b, ld.post_attn_ln_b);
			if (rc == 0)
				rc = upload_f32(ls.attn_scale, ld.attn_scale);
			if (rc == 0)
				rc = upload_f32(ls.mlp_scale, ld.mlp_scale);
			if (rc == 0)
				rc = upload_linear(ls.q_proj, true, ld.q_proj);
			if (rc == 0)
				rc = upload_linear(ls.k_proj, true, ld.k_proj);
			if (rc == 0)
				rc = upload_linear(ls.v_proj, true, ld.v_proj);
			if (rc == 0)
				rc = upload_linear(ls.o_proj, true, ld.o_proj);
			if (rc == 0)
				rc = upload_linear(ls.fc1, true, ld.fc1);
			if (rc == 0)
				rc = upload_linear(ls.fc2, true, ld.fc2);
		}
		if (rc == 0)
			rc = upload_f32(build_inv_freq(cfg_.enc_head_dim, cfg_.enc_rope_theta),
			                enc_.inv_freq);

		enc_.has_downsample = esrc.has_downsample;
		if (rc == 0 && enc_.has_downsample)
			rc = upload_conv1d(esrc.downsample, enc_.downsample);

		/* tts_mimi_causal_conv1d_f32 implements dilation 1 only. */
		if (rc == 0) {
			bool dil_ok = enc_.in_conv.dilation == 1u && enc_.out_conv.dilation == 1u &&
			              (!enc_.has_downsample || enc_.downsample.dilation == 1u);
			for (const DevConv1d &c : enc_.down_convs)
				dil_ok = dil_ok && c.dilation == 1u;
			for (const auto &ru : enc_.res_units)
				dil_ok = dil_ok && ru.conv1.dilation == 1u &&
				         ru.conv2.dilation == 1u;
			if (!dil_ok)
				rc = -EINVAL; /* mimi_causal_conv1d is dilation-1 only */
		}

		if (rc == 0)
			rc = upload_linear(esrc.sem_in_proj, true, enc_.sem_in_proj);
		if (rc == 0)
			rc = upload_f32(esrc.sem_codebook, enc_.sem_codebook);
		if (rc == 0)
			rc = upload_linear(esrc.ac_in_proj, true, enc_.ac_in_proj);
		enc_.ac_codebooks.resize(esrc.ac_codebooks.size(), nil);
		for (size_t g = 0u; rc == 0 && g < esrc.ac_codebooks.size(); ++g)
			rc = upload_f32(esrc.ac_codebooks[g], enc_.ac_codebooks[g]);

		if (rc == 0)
			has_speech_encoder_ = true;
	}
	return rc;
}

} /* namespace tts_metal_detail */

} /* namespace cinder */
