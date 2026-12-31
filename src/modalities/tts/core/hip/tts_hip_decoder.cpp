/*
 * Cinder: modalities/tts/core/hip/tts_hip_decoder.cpp
 */

#include "modalities/tts/core/hip/internal/tts_hip_impl.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
namespace tts_hip_detail
{

int HipTtsBackend::decode_audio_codes(const int32_t *codes, uint32_t n_frames,
                                      std::vector<float> &out_pcm_24k, std::string *err)
{
	out_pcm_24k.clear();
	if (!initialized_) {
		set_err(err, "HipTtsBackend: not initialized");
		return -EINVAL;
	}
	if (!codes || n_frames == 0u) {
		set_err(err, "HipTtsBackend::decode_audio_codes invalid input");
		return -EINVAL;
	}

	const uint32_t G = cfg_.num_code_groups;
	uint64_t total_codes = 0u;
	uint64_t total_pcm = 0u;
	if (n_frames > kMaxKernelElems ||
	    __builtin_mul_overflow(static_cast<uint64_t>(n_frames), static_cast<uint64_t>(G),
	                           &total_codes) ||
	    total_codes > std::numeric_limits<size_t>::max() / sizeof(int32_t) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(n_frames),
	                           static_cast<uint64_t>(cfg_.decode_upsample_rate), &total_pcm) ||
	    total_pcm > kMaxKernelElems) {
		set_err(err, "HipTtsBackend::decode_audio_codes length overflow");
		return -EINVAL;
	}

	for (uint64_t i = 0u; i < total_codes; ++i) {
		const int32_t c = codes[i];
		if (c < 0 || static_cast<uint32_t>(c) >= cfg_.dec_codebook_size) {
			set_err(err, "HipTtsBackend::decode_audio_codes codec ID out of "
			             "range");
			return -EINVAL;
		}
	}

	const int rc = decode_audio_codes_impl(codes, n_frames, static_cast<uint32_t>(total_pcm),
	                                       out_pcm_24k, err);
	const int src = sync();
	if (rc != 0) {
		out_pcm_24k.clear();
		return rc;
	}
	if (src != 0) {
		out_pcm_24k.clear();
		set_err(err, "HipTtsBackend: HIP stream synchronize failed");
		return src;
	}
	return 0;
}

int HipTtsBackend::reserve_decoder(uint32_t T, uint32_t total_pcm, std::string *err)
{
	const uint32_t G = cfg_.num_code_groups;
	const uint32_t vq_dim = dec_.vq_dim;
	const uint32_t cb_dim = cfg_.dec_codebook_dim;
	const uint32_t lat = cfg_.dec_latent_dim;
	const uint32_t pt_h = cfg_.dec_hidden_size;
	const uint32_t pt_inter = cfg_.dec_intermediate_size;

	uint32_t pt_q = 0u;
	uint32_t pt_kv = 0u;
	uint32_t max_feat_elems = 0u;
	if (T > kMaxKernelElems || total_pcm > kMaxKernelElems ||
	    !checked_mul_u32_bound(cfg_.dec_num_attention_heads, cfg_.dec_head_dim, kMaxKernelElems,
	                           pt_q) ||
	    !checked_mul_u32_bound(cfg_.dec_num_key_value_heads, cfg_.dec_head_dim, kMaxKernelElems,
	                           pt_kv) ||
	    !checked_mul_u32_bound(lat, T, kMaxKernelElems, max_feat_elems)) {
		set_err(err, "HipTtsBackend: 12 Hz Decoder buffer size overflow");
		return -EINVAL;
	}

	uint32_t cur_T = T;
	for (size_t i = 0u; i < dec_.upsample.size(); ++i) {
		uint32_t four_lat = 0u;
		uint32_t stage_elems = 0u;
		if (!checked_mul_u32_bound(cur_T, dec_.upsample[i].conv_t.stride, kMaxKernelElems,
		                           cur_T) ||
		    !checked_mul_u32_bound(4u, lat, kMaxKernelElems, four_lat) ||
		    !checked_mul_u32_bound(four_lat, cur_T, kMaxKernelElems, stage_elems)) {
			set_err(err, "HipTtsBackend: 12 Hz Decoder upsample size overflow");
			return -EINVAL;
		}
		max_feat_elems = std::max(max_feat_elems, stage_elems);
	}

	uint32_t cur_C = cfg_.dec_decoder_dim;
	uint32_t feat_elems = 0u;
	if (!checked_mul_u32_bound(cur_C, cur_T, kMaxKernelElems, feat_elems)) {
		set_err(err, "HipTtsBackend: 12 Hz Decoder feature size overflow");
		return -EINVAL;
	}
	max_feat_elems = std::max(max_feat_elems, feat_elems);

	for (size_t b = 0u; b < dec_.dec_blocks.size(); ++b) {
		const auto &blk = dec_.dec_blocks[b];
		if (!checked_mul_u32_bound(cur_T, blk.conv_t.stride, kMaxKernelElems, cur_T)) {
			set_err(err, "HipTtsBackend: 12 Hz Decoder upsample size overflow");
			return -EINVAL;
		}
		cur_C = blk.conv_t.out_ch;
		if (!checked_mul_u32_bound(cur_C, cur_T, kMaxKernelElems, feat_elems)) {
			set_err(err, "HipTtsBackend: 12 Hz Decoder feature size overflow");
			return -EINVAL;
		}
		max_feat_elems = std::max(max_feat_elems, feat_elems);
	}

	size_t codes_bytes = 0u;
	size_t vq_bytes = 0u;
	size_t cb_bytes = 0u;
	size_t pt_ab_bytes = 0u;
	size_t pt_h_bytes = 0u;
	size_t pt_q_bytes = 0u;
	size_t pt_kv_bytes = 0u;
	size_t pt_inter_bytes = 0u;
	size_t feat_bytes = 0u;
	size_t pcm_bytes = 0u;
	if (!checked_elem_bytes(T, G, sizeof(int32_t), codes_bytes) ||
	    !checked_elem_bytes(T, vq_dim, sizeof(float), vq_bytes) ||
	    !checked_elem_bytes(T, cb_dim, sizeof(float), cb_bytes) ||
	    !checked_elem_bytes(T, std::max(lat, pt_h), sizeof(float), pt_ab_bytes) ||
	    !checked_elem_bytes(T, pt_h, sizeof(float), pt_h_bytes) ||
	    !checked_elem_bytes(T, pt_q, sizeof(float), pt_q_bytes) ||
	    !checked_elem_bytes(T, pt_kv, sizeof(float), pt_kv_bytes) ||
	    !checked_elem_bytes(T, pt_inter, sizeof(float), pt_inter_bytes) ||
	    !checked_bytes(static_cast<size_t>(max_feat_elems), sizeof(float), feat_bytes) ||
	    !checked_bytes(static_cast<size_t>(total_pcm), sizeof(float), pcm_bytes)) {
		set_err(err, "HipTtsBackend: 12 Hz Decoder buffer size overflow");
		return -EINVAL;
	}

	int rc = reserve(dec_codes_, codes_bytes);
	if (rc == 0)
		rc = reserve(dec_vq_a_, vq_bytes);
	if (rc == 0)
		rc = reserve(dec_vq_b_, vq_bytes);
	if (rc == 0)
		rc = reserve(dec_cb_tc_, cb_bytes);
	if (rc == 0)
		rc = reserve(dec_cb_ct_, cb_bytes);
	if (rc == 0)
		rc = reserve(dec_pt_a_, pt_ab_bytes);
	if (rc == 0)
		rc = reserve(dec_pt_b_, pt_ab_bytes);
	if (rc == 0)
		rc = reserve(dec_pt_norm_, pt_h_bytes);
	if (rc == 0)
		rc = reserve(dec_pt_q_, pt_q_bytes);
	if (rc == 0)
		rc = reserve(dec_pt_k_tmp_, pt_kv_bytes);
	if (rc == 0)
		rc = reserve(dec_pt_k_cache_, pt_kv_bytes);
	if (rc == 0)
		rc = reserve(dec_pt_v_cache_, pt_kv_bytes);
	if (rc == 0)
		rc = reserve(dec_pt_attn_, pt_q_bytes);
	if (rc == 0)
		rc = reserve(dec_pt_proj_, pt_h_bytes);
	if (rc == 0)
		rc = reserve(dec_pt_gate_, pt_inter_bytes);
	if (rc == 0)
		rc = reserve(dec_pt_up_, pt_inter_bytes);
	if (rc == 0)
		rc = reserve(dec_feat_a_, feat_bytes);
	if (rc == 0)
		rc = reserve(dec_feat_b_, feat_bytes);
	if (rc == 0)
		rc = reserve(dec_feat_c_, feat_bytes);
	if (rc == 0)
		rc = reserve(dec_pcm_, pcm_bytes);
	if (rc != 0)
		set_err(err, "HipTtsBackend: 12 Hz Decoder scratch allocation failed");
	return rc;
}

int HipTtsBackend::conv1d(const void *in, const DevConv1dF32 &c, void *out, uint32_t T,
                          bool add_residual)
{
	const uint32_t res_u32 = add_residual ? 1u : 0u;
	return launch(fn_.causal_conv1d, blocks_for(T), c.out_ch, 256u, in,
	              static_cast<const void *>(c.w.p), static_cast<const void *>(c.b.p), out,
	              c.in_ch, c.out_ch, T, c.ksize, c.dilation, c.groups, res_u32);
}

int HipTtsBackend::conv_transpose1d(const void *in, const DevConvTranspose1dF32 &ct, void *out,
                                    uint32_t T_in, uint32_t T_out)
{
	return launch(fn_.causal_conv_transpose1d, blocks_for(T_out), ct.out_ch, 256u, in,
	              static_cast<const void *>(ct.w.p), static_cast<const void *>(ct.b.p), out,
	              ct.in_ch, ct.out_ch, T_in, T_out, ct.ksize, ct.stride);
}

int HipTtsBackend::snake_beta(const void *in, const DevSnakeBetaF32 &sb, void *out, uint32_t C,
                              uint32_t T)
{
	return launch(fn_.snake_beta, blocks_for(T), C, 256u, in,
	              static_cast<const void *>(sb.alpha.p), static_cast<const void *>(sb.beta.p),
	              out, C, T);
}

int HipTtsBackend::transpose_f32(const void *in, void *out, uint32_t rows, uint32_t cols)
{
	const unsigned int gx = (cols + 15u) / 16u;
	const unsigned int gy = (rows + 15u) / 16u;
	return launch(fn_.transpose, gx, gy, 256u, in, out, rows, cols);
}

int HipTtsBackend::decode_audio_codes_impl(const int32_t *codes, uint32_t T, uint32_t total_pcm,
                                           std::vector<float> &out_pcm_24k, std::string *err)
{
	int rc = reserve_decoder(T, total_pcm, err);
	if (rc != 0)
		return rc;

	const uint32_t G = cfg_.num_code_groups;
	rc = upload(dec_codes_.p, codes, static_cast<size_t>(T) * G * sizeof(int32_t));
	if (rc != 0) {
		set_err(err, "HipTtsBackend: codec upload failed");
		return rc;
	}

	const uint32_t vq_dim = dec_.vq_dim;
	const uint32_t cb_dim = cfg_.dec_codebook_dim;
	const uint32_t lat = cfg_.dec_latent_dim;
	const uint32_t pt_h = cfg_.dec_hidden_size;

	/* 1. RVQ lookup + projections -> z_ct [cb_dim, T] */
	rc = launch(fn_.rvq_lookup, blocks_for(static_cast<uint64_t>(T) * vq_dim), 1u, 256u,
	            static_cast<const void *>(dec_codes_.p),
	            static_cast<const void *>(dec_.rvq_first_cb.p),
	            static_cast<const void *>(dec_.rvq_rest_cbs.p), dec_vq_a_.p, dec_vq_b_.p, T, G,
	            cfg_.dec_codebook_size, vq_dim);
	if (rc == 0)
		rc = linear_f32(dec_vq_a_.p, T, dec_.rvq_first_out_proj, dec_cb_tc_.p);
	if (rc == 0)
		rc = linear_f32(dec_vq_b_.p, T, dec_.rvq_rest_out_proj, dec_cb_tc_.p, true);
	if (rc == 0)
		rc = transpose_f32(dec_cb_tc_.p, dec_cb_ct_.p, T, cb_dim);

	/* 2. Pre-conv -> [lat, T] */
	if (rc == 0)
		rc = conv1d(dec_cb_ct_.p, dec_.pre_conv, dec_pt_a_.p, T);

	/* 3. Pre-transformer */
	if (rc == 0)
		rc = transpose_f32(dec_pt_a_.p, dec_pt_b_.p, lat, T);
	if (rc == 0)
		rc = linear_f32(dec_pt_b_.p, T, dec_.pre_tf_in_proj, dec_pt_a_.p);

	for (uint32_t l = 0u; rc == 0 && l < cfg_.dec_num_hidden_layers; ++l) {
		rc = run_qwen3_layer_f32(
			dec_.pre_tf_layers[l], T, pt_h, cfg_.dec_num_attention_heads,
			cfg_.dec_num_key_value_heads, cfg_.dec_head_dim, cfg_.dec_intermediate_size,
			cfg_.dec_rms_norm_eps, dec_inv_freq_, cfg_.dec_sliding_window, dec_pt_a_.p,
			dec_pt_k_cache_.p, dec_pt_v_cache_.p, dec_pt_norm_.p, dec_pt_q_.p,
			dec_pt_k_tmp_.p, dec_pt_attn_.p, dec_pt_proj_.p, dec_pt_gate_.p,
			dec_pt_up_.p);
	}
	if (rc == 0)
		rc = rmsnorm(dec_pt_a_.p, dec_.pre_tf_norm, dec_pt_norm_.p, T, pt_h,
		             cfg_.dec_rms_norm_eps);
	if (rc == 0)
		rc = linear_f32(dec_pt_norm_.p, T, dec_.pre_tf_out_proj, dec_pt_b_.p);
	if (rc == 0)
		rc = transpose_f32(dec_pt_b_.p, dec_feat_a_.p, T, lat);

	/* 4. Upsample stages: CausalConvTranspose1d + ConvNeXtBlock */
	ScratchBuf *cur_buf = &dec_feat_a_;
	ScratchBuf *tmp1 = &dec_feat_b_;
	ScratchBuf *tmp2 = &dec_feat_c_;
	uint32_t cur_T = T;
	for (size_t i = 0u; rc == 0 && i < dec_.upsample.size(); ++i) {
		const auto &st = dec_.upsample[i];
		const uint32_t next_T = cur_T * st.conv_t.stride;
		rc = conv_transpose1d(cur_buf->p, st.conv_t, tmp2->p, cur_T, next_T);
		std::swap(cur_buf, tmp2);
		if (rc == 0)
			rc = conv1d(cur_buf->p, st.convnext.dwconv, tmp1->p, next_T);
		if (rc == 0) {
			rc = launch(fn_.layernorm, next_T, 1u, 256u,
			            static_cast<const void *>(tmp1->p),
			            static_cast<const void *>(st.convnext.norm_w.p),
			            static_cast<const void *>(st.convnext.norm_b.p), tmp2->p, lat,
			            next_T, 1e-6f);
		}
		if (rc == 0)
			rc = linear_f32(tmp2->p, next_T, st.convnext.pwconv1, tmp1->p);
		if (rc == 0) {
			const uint64_t pw_elems = static_cast<uint64_t>(next_T) * 4u * lat;
			rc = launch(fn_.gelu_exact, blocks_for(pw_elems), 1u, 256u,
			            static_cast<const void *>(tmp1->p), tmp1->p, pw_elems);
		}
		if (rc == 0)
			rc = linear_f32(tmp1->p, next_T, st.convnext.pwconv2, tmp2->p);
		if (rc == 0) {
			rc = launch(fn_.gamma_res_add, blocks_for(next_T), lat, 256u, cur_buf->p,
			            static_cast<const void *>(tmp2->p),
			            static_cast<const void *>(st.convnext.gamma.p), lat, next_T);
		}
		cur_T = next_T;
	}

	/* 5. BigVGAN Decoder */
	uint32_t cur_C = cfg_.dec_decoder_dim;
	if (rc == 0) {
		rc = conv1d(cur_buf->p, dec_.dec_in_conv, tmp1->p, cur_T);
		std::swap(cur_buf, tmp1);
	}
	for (size_t b = 0u; rc == 0 && b < dec_.dec_blocks.size(); ++b) {
		const auto &blk = dec_.dec_blocks[b];
		const uint32_t r = blk.conv_t.stride;
		const uint32_t c_out = blk.conv_t.out_ch;
		const uint32_t next_T = cur_T * r;
		rc = snake_beta(cur_buf->p, blk.snake, tmp1->p, cur_C, cur_T);
		if (rc == 0) {
			rc = conv_transpose1d(tmp1->p, blk.conv_t, tmp2->p, cur_T, next_T);
			std::swap(cur_buf, tmp2);
		}
		cur_C = c_out;
		cur_T = next_T;
		for (size_t u = 0u; rc == 0 && u < 3u; ++u) {
			const auto &ru = blk.res_units[u];
			rc = snake_beta(cur_buf->p, ru.act1, tmp1->p, cur_C, cur_T);
			if (rc == 0)
				rc = conv1d(tmp1->p, ru.conv1, tmp2->p, cur_T);
			if (rc == 0)
				rc = snake_beta(tmp2->p, ru.act2, tmp1->p, cur_C, cur_T);
			if (rc == 0)
				rc = conv1d(tmp1->p, ru.conv2, cur_buf->p, cur_T, true);
		}
	}

	if (rc == 0)
		rc = snake_beta(cur_buf->p, dec_.dec_out_snake, tmp1->p, cur_C, cur_T);
	if (rc == 0)
		rc = conv1d(tmp1->p, dec_.dec_out_conv, dec_pcm_.p, cur_T);
	if (rc == 0) {
		rc = launch(fn_.clamp, blocks_for(cur_T), 1u, 256u,
		            static_cast<const void *>(dec_pcm_.p), dec_pcm_.p,
		            static_cast<uint64_t>(cur_T), -1.0f, 1.0f);
	}
	if (rc != 0) {
		set_err(err, "HipTtsBackend: 12 Hz Decoder kernel launch failed");
		return rc;
	}

	out_pcm_24k.resize(cur_T);
	if (rt_->copy_d2h(out_pcm_24k.data(), dec_pcm_.p,
	                  static_cast<size_t>(cur_T) * sizeof(float), nullptr, nullptr) != 0) {
		set_err(err, "HipTtsBackend: PCM D2H copy failed");
		return -EIO;
	}
	return 0;
}

} /* namespace tts_hip_detail */

} /* namespace cinder */
