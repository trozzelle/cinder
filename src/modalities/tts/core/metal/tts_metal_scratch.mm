/*
 * Cinder: modalities/tts/core/metal/tts_metal_scratch.mm
 */

#include "modalities/tts/core/metal/internal/tts_metal_impl.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cinder
{
namespace tts_metal_detail
{

int MetalTtsBackend::alloc_persistent_buffers()
{
	talker_k_.assign(cfg_.num_hidden_layers, nil);
	talker_v_.assign(cfg_.num_hidden_layers, nil);
	talker_kv_cap_ = 0u;
	talker_kv_len_ = 0u;

	tk_last_norm_ = new_shared(static_cast<size_t>(cfg_.hidden_size) * sizeof(float));
	tk_logits_ = new_shared(static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
	if (tk_last_norm_ == nil || tk_logits_ == nil)
		return -ENOMEM;

	/* CodePredictor persistent KV + scratch (max 64 tokens) */
	const size_t cp_kv_bytes = static_cast<size_t>(kCodePredictorMaxTokens) *
	                           cfg_.cp_num_key_value_heads * cfg_.cp_head_dim * sizeof(float);
	cp_k_.assign(cfg_.cp_num_hidden_layers, nil);
	cp_v_.assign(cfg_.cp_num_hidden_layers, nil);
	for (uint32_t l = 0u; l < cfg_.cp_num_hidden_layers; ++l) {
		cp_k_[l] = new_shared(cp_kv_bytes);
		cp_v_[l] = new_shared(cp_kv_bytes);
		if (cp_k_[l] == nil || cp_v_[l] == nil)
			return -ENOMEM;
		std::memset([cp_k_[l] contents], 0, cp_kv_bytes);
		std::memset([cp_v_[l] contents], 0, cp_kv_bytes);
	}

	const size_t cp_t = kCodePredictorMaxTokens;
	const size_t cp_q_dim = static_cast<size_t>(cfg_.cp_num_attention_heads) * cfg_.cp_head_dim;
	if (has_small_to_mtp_) {
		cp_in_ = new_shared(cp_t * cfg_.hidden_size * sizeof(float));
		if (cp_in_ == nil)
			return -ENOMEM;
	}
	cp_h_ = new_shared(cp_t * cfg_.cp_hidden_size * sizeof(float));
	cp_norm_ = new_shared(cp_t * cfg_.cp_hidden_size * sizeof(float));
	cp_q_ = new_shared(cp_t * cp_q_dim * sizeof(float));
	cp_k_tmp_ = new_shared(cp_kv_bytes);
	cp_v_tmp_ = new_shared(cp_kv_bytes);
	cp_attn_ = new_shared(cp_t * cp_q_dim * sizeof(float));
	cp_gate_ = new_shared(cp_t * cfg_.cp_intermediate_size * sizeof(float));
	cp_up_ = new_shared(cp_t * cfg_.cp_intermediate_size * sizeof(float));
	cp_last_norm_ = new_shared(static_cast<size_t>(cfg_.cp_hidden_size) * sizeof(float));
	cp_logits_ = new_shared(static_cast<size_t>(cfg_.cp_vocab_size) * sizeof(float));
	if (cp_h_ == nil || cp_norm_ == nil || cp_q_ == nil || cp_k_tmp_ == nil ||
	    cp_v_tmp_ == nil || cp_attn_ == nil || cp_gate_ == nil || cp_up_ == nil ||
	    cp_last_norm_ == nil || cp_logits_ == nil) {
		return -ENOMEM;
	}
	return 0;
}

int MetalTtsBackend::compute_dec_scratch_layout(uint32_t n_frames, DecScratchLayout &out) const
{
	const uint64_t T = n_frames;
	const uint64_t G = cfg_.num_code_groups;
	const uint64_t vq_dim = dec_.vq_dim;
	const uint64_t cb_dim = cfg_.dec_codebook_dim;
	const uint64_t lat = cfg_.dec_latent_dim;
	const uint64_t pt_h = cfg_.dec_hidden_size;

	uint64_t pt_q_dim = 0u;
	uint64_t pt_kv_dim = 0u;
	uint64_t total_codes = 0u;
	uint64_t total_pcm = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(cfg_.dec_num_attention_heads),
	                           static_cast<uint64_t>(cfg_.dec_head_dim), &pt_q_dim) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(cfg_.dec_num_key_value_heads),
	                           static_cast<uint64_t>(cfg_.dec_head_dim), &pt_kv_dim) ||
	    __builtin_mul_overflow(T, G, &total_codes) ||
	    __builtin_mul_overflow(T, static_cast<uint64_t>(cfg_.decode_upsample_rate),
	                           &total_pcm)) {
		return -EINVAL;
	}

	uint64_t up_T = T;
	for (uint32_t r : cfg_.dec_upsampling_ratios) {
		if (__builtin_mul_overflow(up_T, static_cast<uint64_t>(r), &up_T))
			return -EINVAL;
	}

	uint64_t cb_t_elems = 0u;
	uint64_t lat_up_elems = 0u;
	uint64_t dec_up_elems = 0u;
	if (__builtin_mul_overflow(cb_dim, T, &cb_t_elems) ||
	    __builtin_mul_overflow(lat, up_T, &lat_up_elems) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(cfg_.dec_decoder_dim), up_T,
	                           &dec_up_elems)) {
		return -EINVAL;
	}
	uint64_t max_stage_elems = std::max({cb_t_elems, lat_up_elems, dec_up_elems});

	uint64_t dec_T = up_T;
	uint32_t cur_C = cfg_.dec_decoder_dim;
	for (uint32_t r : cfg_.dec_upsample_rates) {
		cur_C >>= 1u;
		if (__builtin_mul_overflow(dec_T, static_cast<uint64_t>(r), &dec_T))
			return -EINVAL;
		uint64_t stage_elems = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(cur_C), dec_T, &stage_elems)) {
			return -EINVAL;
		}
		max_stage_elems = std::max(max_stage_elems, stage_elems);
	}

	uint64_t four_lat = 0u;
	uint64_t pw1_elems = 0u;
	uint64_t pt_ffn_elems = 0u;
	uint64_t pt_q_elems = 0u;
	uint64_t pt_kv_elems = 0u;
	uint64_t vq_elems = 0u;
	uint64_t lat_t_elems = 0u;
	uint64_t pt_h_elems = 0u;
	if (__builtin_mul_overflow(uint64_t{4u}, lat, &four_lat) ||
	    __builtin_mul_overflow(four_lat, up_T, &pw1_elems) ||
	    __builtin_mul_overflow(T, static_cast<uint64_t>(cfg_.dec_intermediate_size),
	                           &pt_ffn_elems) ||
	    __builtin_mul_overflow(T, pt_q_dim, &pt_q_elems) ||
	    __builtin_mul_overflow(T, pt_kv_dim, &pt_kv_elems) ||
	    __builtin_mul_overflow(T, vq_dim, &vq_elems) ||
	    __builtin_mul_overflow(T, lat, &lat_t_elems) ||
	    __builtin_mul_overflow(T, pt_h, &pt_h_elems)) {
		return -EINVAL;
	}

	const NSUInteger max_buf_len = static_cast<NSUInteger>(rt_->max_buffer_length());
	size_t total_pcm_bytes = 0u;
	size_t up_t_bytes = 0u;
	if (!checked_buf_bytes(total_codes, sizeof(int32_t), max_buf_len, out.codes_bytes) ||
	    !checked_buf_bytes(vq_elems, sizeof(float), max_buf_len, out.vq_bytes) ||
	    !checked_buf_bytes(cb_t_elems, sizeof(float), max_buf_len, out.cb_bytes) ||
	    !checked_buf_bytes(lat_t_elems, sizeof(float), max_buf_len, out.lat_bytes) ||
	    !checked_buf_bytes(pt_h_elems, sizeof(float), max_buf_len, out.pt_h_bytes) ||
	    !checked_buf_bytes(pt_q_elems, sizeof(float), max_buf_len, out.pt_q_bytes) ||
	    !checked_buf_bytes(pt_kv_elems, sizeof(float), max_buf_len, out.pt_kv_bytes) ||
	    !checked_buf_bytes(pt_ffn_elems, sizeof(float), max_buf_len, out.pt_ffn_bytes) ||
	    !checked_buf_bytes(max_stage_elems, sizeof(float), max_buf_len, out.stage_bytes) ||
	    !checked_buf_bytes(pw1_elems, sizeof(float), max_buf_len, out.pw1_bytes) ||
	    !checked_buf_bytes(dec_T, sizeof(float), max_buf_len, out.pcm_bytes) ||
	    !checked_buf_bytes(total_pcm, sizeof(float), max_buf_len, total_pcm_bytes) ||
	    !checked_buf_bytes(up_T, sizeof(float), max_buf_len, up_t_bytes)) {
		return -EINVAL;
	}

	out.total_codes = total_codes;
	out.total_pcm = total_pcm;
	return 0;
}

int MetalTtsBackend::ensure_talker_kv(uint32_t needed_len)
{
	if (needed_len <= talker_kv_cap_)
		return 0;

	uint32_t new_cap = std::max<uint32_t>(needed_len, 64u);
	if (talker_kv_cap_ > 0u && talker_kv_cap_ <= cfg_.max_position_embeddings / 2u)
		new_cap = std::max<uint32_t>(new_cap, talker_kv_cap_ * 2u);
	new_cap = std::min<uint32_t>(new_cap, cfg_.max_position_embeddings);

	uint64_t kv_dim = 0u;
	uint64_t kv_elems = 0u;
	size_t new_bytes = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(cfg_.num_key_value_heads),
	                           static_cast<uint64_t>(cfg_.head_dim), &kv_dim) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(new_cap), kv_dim, &kv_elems) ||
	    !checked_buf_bytes(kv_elems, sizeof(float),
	                       static_cast<NSUInteger>(rt_->max_buffer_length()), new_bytes)) {
		return -EINVAL;
	}
	const size_t keep_bytes =
		static_cast<size_t>(talker_kv_len_) * static_cast<size_t>(kv_dim) * sizeof(float);

	for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
		id<MTLBuffer> nk = new_shared(new_bytes);
		id<MTLBuffer> nv = new_shared(new_bytes);
		if (nk == nil || nv == nil) {
			release_buf(nk);
			release_buf(nv);
			return -ENOMEM;
		}
		std::memset([nk contents], 0, new_bytes);
		std::memset([nv contents], 0, new_bytes);
		if (keep_bytes > 0u) {
			if (talker_k_[l] != nil)
				std::memcpy([nk contents], [talker_k_[l] contents], keep_bytes);
			if (talker_v_[l] != nil)
				std::memcpy([nv contents], [talker_v_[l] contents], keep_bytes);
		}
		release_buf(talker_k_[l]);
		release_buf(talker_v_[l]);
		talker_k_[l] = nk;
		talker_v_[l] = nv;
	}
	talker_kv_cap_ = new_cap;
	return 0;
}

int MetalTtsBackend::ensure_talker_scratch(uint32_t n_tokens)
{
	if (n_tokens <= cap_tk_tokens_)
		return 0;

	const uint32_t alloc_t = std::max<uint32_t>(n_tokens, 32u);
	const uint64_t t = alloc_t;
	uint64_t q_dim = 0u;
	uint64_t kv_dim = 0u;
	uint64_t h_elems = 0u;
	uint64_t q_elems = 0u;
	uint64_t kv_elems = 0u;
	uint64_t ffn_elems = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(cfg_.num_attention_heads),
	                           static_cast<uint64_t>(cfg_.head_dim), &q_dim) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(cfg_.num_key_value_heads),
	                           static_cast<uint64_t>(cfg_.head_dim), &kv_dim) ||
	    __builtin_mul_overflow(t, static_cast<uint64_t>(cfg_.hidden_size), &h_elems) ||
	    __builtin_mul_overflow(t, q_dim, &q_elems) ||
	    __builtin_mul_overflow(t, kv_dim, &kv_elems) ||
	    __builtin_mul_overflow(t, static_cast<uint64_t>(cfg_.intermediate_size), &ffn_elems)) {
		return -EINVAL;
	}

	const NSUInteger max_buf_len = static_cast<NSUInteger>(rt_->max_buffer_length());
	size_t h_bytes = 0u;
	size_t q_bytes = 0u;
	size_t kv_bytes = 0u;
	size_t ffn_bytes = 0u;
	if (!checked_buf_bytes(h_elems, sizeof(float), max_buf_len, h_bytes) ||
	    !checked_buf_bytes(q_elems, sizeof(float), max_buf_len, q_bytes) ||
	    !checked_buf_bytes(kv_elems, sizeof(float), max_buf_len, kv_bytes) ||
	    !checked_buf_bytes(ffn_elems, sizeof(float), max_buf_len, ffn_bytes)) {
		return -EINVAL;
	}

	release_talker_scratch();

	tk_h_ = new_shared(h_bytes);
	tk_norm_ = new_shared(h_bytes);
	tk_q_ = new_shared(q_bytes);
	tk_k_ = new_shared(kv_bytes);
	tk_v_ = new_shared(kv_bytes);
	tk_attn_ = new_shared(q_bytes);
	tk_gate_ = new_shared(ffn_bytes);
	tk_up_ = new_shared(ffn_bytes);
	if (tk_h_ == nil || tk_norm_ == nil || tk_q_ == nil || tk_k_ == nil || tk_v_ == nil ||
	    tk_attn_ == nil || tk_gate_ == nil || tk_up_ == nil) {
		release_talker_scratch();
		return -ENOMEM;
	}
	cap_tk_tokens_ = alloc_t;
	return 0;
}

int MetalTtsBackend::ensure_dec_scratch(uint32_t n_frames)
{
	if (n_frames <= cap_dec_frames_)
		return 0;

	DecScratchLayout layout;
	const int lrc = compute_dec_scratch_layout(n_frames, layout);
	if (lrc != 0)
		return lrc;

	release_dec_scratch();

	dec_codes_ = new_shared(layout.codes_bytes);
	dec_first_tc_ = new_shared(layout.vq_bytes);
	dec_rest_tc_ = new_shared(layout.vq_bytes);
	dec_proj_tc_ = new_shared(layout.cb_bytes);
	dec_pt_in_ = new_shared(layout.lat_bytes);
	dec_pt_state_ = new_shared(layout.pt_h_bytes);
	dec_pt_norm_ = new_shared(layout.pt_h_bytes);
	dec_pt_q_ = new_shared(layout.pt_q_bytes);
	dec_pt_k_tmp_ = new_shared(layout.pt_kv_bytes);
	dec_pt_v_tmp_ = new_shared(layout.pt_kv_bytes);
	dec_pt_k_cache_ = new_shared(layout.pt_kv_bytes);
	dec_pt_v_cache_ = new_shared(layout.pt_kv_bytes);
	dec_pt_attn_ = new_shared(layout.pt_q_bytes);
	dec_pt_attn_tmp_ = new_shared(layout.pt_h_bytes);
	dec_pt_gate_ = new_shared(layout.pt_ffn_bytes);
	dec_pt_up_ = new_shared(layout.pt_ffn_bytes);
	dec_a_ = new_shared(layout.stage_bytes);
	dec_b_ = new_shared(layout.stage_bytes);
	dec_c_ = new_shared(layout.stage_bytes);
	dec_pw1_ = new_shared(layout.pw1_bytes);
	dec_pcm_ = new_shared(layout.pcm_bytes);

	id<MTLBuffer> bufs[] = {
		dec_codes_,      dec_first_tc_,   dec_rest_tc_, dec_proj_tc_,     dec_pt_in_,
		dec_pt_state_,   dec_pt_norm_,    dec_pt_q_,    dec_pt_k_tmp_,    dec_pt_v_tmp_,
		dec_pt_k_cache_, dec_pt_v_cache_, dec_pt_attn_, dec_pt_attn_tmp_, dec_pt_gate_,
		dec_pt_up_,      dec_a_,          dec_b_,       dec_c_,           dec_pw1_,
		dec_pcm_,
	};
	for (id<MTLBuffer> b : bufs) {
		if (b == nil) {
			release_dec_scratch();
			return -ENOMEM;
		}
	}
	cap_dec_frames_ = n_frames;
	return 0;
}

int MetalTtsBackend::ensure_spk_scratch(uint32_t n_frames)
{
	if (n_frames <= cap_spk_frames_)
		return 0;

	const uint64_t T = n_frames;
	const uint32_t max_c = std::max({cfg_.spk_channels[0], cfg_.spk_channels[1],
	                                 cfg_.spk_channels[2], cfg_.spk_channels[3]});
	const uint32_t S = cfg_.spk_res2net_scale;
	const uint32_t max_chunk_c = std::max(
		{cfg_.spk_channels[1] / S, cfg_.spk_channels[2] / S, cfg_.spk_channels[3] / S});
	const uint64_t c4 = cfg_.spk_channels[4];
	const uint64_t edim = cfg_.resolved_spk_enc_dim();

	uint64_t mel_elems = 0u;
	uint64_t xy_elems = 0u;
	uint64_t slice_elems = 0u;
	uint64_t c4_elems = 0u;
	uint64_t asp_cat_elems = 0u;
	uint64_t asp_h_elems = 0u;
	uint64_t pooled_elems = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(cfg_.spk_mel_dim), T, &mel_elems) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(max_c), T, &xy_elems) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(max_chunk_c), T, &slice_elems) ||
	    __builtin_mul_overflow(c4, T, &c4_elems) ||
	    __builtin_mul_overflow(uint64_t{3u}, c4_elems, &asp_cat_elems) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(cfg_.spk_attention_channels), T,
	                           &asp_h_elems) ||
	    __builtin_mul_overflow(uint64_t{2u}, c4, &pooled_elems)) {
		return -EINVAL;
	}

	const NSUInteger max_buf_len = static_cast<NSUInteger>(rt_->max_buffer_length());
	size_t mel_bytes = 0u;
	size_t xy_bytes = 0u;
	size_t slice_bytes = 0u;
	size_t se_c_bytes = 0u;
	size_t se_mid_bytes = 0u;
	size_t c4_bytes = 0u;
	size_t asp_cat_bytes = 0u;
	size_t asp_h_bytes = 0u;
	size_t pooled_bytes = 0u;
	size_t out_bytes = 0u;
	if (!checked_buf_bytes(mel_elems, sizeof(float), max_buf_len, mel_bytes) ||
	    !checked_buf_bytes(xy_elems, sizeof(float), max_buf_len, xy_bytes) ||
	    !checked_buf_bytes(slice_elems, sizeof(float), max_buf_len, slice_bytes) ||
	    !checked_buf_bytes(max_c, sizeof(float), max_buf_len, se_c_bytes) ||
	    !checked_buf_bytes(cfg_.spk_se_channels, sizeof(float), max_buf_len, se_mid_bytes) ||
	    !checked_buf_bytes(c4_elems, sizeof(float), max_buf_len, c4_bytes) ||
	    !checked_buf_bytes(asp_cat_elems, sizeof(float), max_buf_len, asp_cat_bytes) ||
	    !checked_buf_bytes(asp_h_elems, sizeof(float), max_buf_len, asp_h_bytes) ||
	    !checked_buf_bytes(pooled_elems, sizeof(float), max_buf_len, pooled_bytes) ||
	    !checked_buf_bytes(edim, sizeof(float), max_buf_len, out_bytes)) {
		return -EINVAL;
	}

	release_spk_scratch();

	spk_mel_ = new_shared(mel_bytes);
	spk_x_ = new_shared(xy_bytes);
	spk_y_ = new_shared(xy_bytes);
	spk_r2_ = new_shared(xy_bytes);
	spk_slice_ = new_shared(slice_bytes);
	spk_se_mean_ = new_shared(se_c_bytes);
	spk_se_mid_ = new_shared(se_mid_bytes);
	spk_se_gate_ = new_shared(se_c_bytes);
	spk_mfa_in_ = new_shared(c4_bytes);
	spk_m_ = new_shared(c4_bytes);
	spk_asp_cat_ = new_shared(asp_cat_bytes);
	spk_asp_h_ = new_shared(asp_h_bytes);
	spk_asp_logits_ = new_shared(c4_bytes);
	spk_pooled_ = new_shared(pooled_bytes);
	spk_out_ = new_shared(out_bytes);

	id<MTLBuffer> bufs[] = {
		spk_mel_,     spk_x_,      spk_y_,          spk_r2_,     spk_slice_,
		spk_se_mean_, spk_se_mid_, spk_se_gate_,    spk_mfa_in_, spk_m_,
		spk_asp_cat_, spk_asp_h_,  spk_asp_logits_, spk_pooled_, spk_out_,
	};
	for (id<MTLBuffer> b : bufs) {
		if (b == nil) {
			release_spk_scratch();
			return -ENOMEM;
		}
	}
	cap_spk_frames_ = n_frames;
	return 0;
}

int MetalTtsBackend::ensure_enc_scratch(uint32_t n_samples)
{
	if (n_samples <= cap_enc_samples_)
		return 0;

	uint32_t cur_T = n_samples;
	uint32_t cur_C = cfg_.enc_num_filters;
	uint64_t max_seanet_elems =
		std::max<uint64_t>(n_samples, static_cast<uint64_t>(cur_C) * cur_T);
	uint64_t max_mid_elems = 1u;
	for (size_t s = 0u; s < enc_.down_convs.size(); ++s) {
		const uint32_t r = enc_.down_convs[s].stride;
		const uint32_t next_T = (cur_T + r - 1u) / r;
		const uint32_t next_C = cur_C * 2u;
		uint64_t e_cur = 0u;
		uint64_t e_next = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(cur_C), cur_T, &e_cur) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(next_C), next_T, &e_next)) {
			return -EINVAL;
		}
		max_seanet_elems = std::max({max_seanet_elems, e_cur, e_next});
		max_mid_elems = std::max<uint64_t>(
			max_mid_elems, static_cast<uint64_t>(cur_C / cfg_.enc_compress) * cur_T);
		cur_T = next_T;
		cur_C = next_C;
	}

	const uint64_t tf_T = cur_T;
	const uint64_t H = cfg_.enc_hidden_size;
	uint64_t tf_h_elems = 0u;
	if (__builtin_mul_overflow(H, tf_T, &tf_h_elems))
		return -EINVAL;
	max_seanet_elems = std::max(max_seanet_elems, tf_h_elems);

	const uint64_t T_out =
		enc_.has_downsample
			? ((tf_T + enc_.downsample.stride - 1u) / enc_.downsample.stride)
			: tf_T;

	uint64_t q_dim = 0u;
	uint64_t kv_dim = 0u;
	uint64_t tf_q_elems = 0u;
	uint64_t tf_kv_elems = 0u;
	uint64_t tf_mlp_elems = 0u;
	uint64_t lat_elems = 0u;
	uint64_t cb_elems = 0u;
	uint64_t code_elems = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(cfg_.enc_num_attention_heads),
	                           static_cast<uint64_t>(cfg_.enc_head_dim), &q_dim) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(cfg_.enc_num_key_value_heads),
	                           static_cast<uint64_t>(cfg_.enc_head_dim), &kv_dim) ||
	    __builtin_mul_overflow(tf_T, q_dim, &tf_q_elems) ||
	    __builtin_mul_overflow(tf_T, kv_dim, &tf_kv_elems) ||
	    __builtin_mul_overflow(tf_T, static_cast<uint64_t>(cfg_.enc_intermediate_size),
	                           &tf_mlp_elems) ||
	    __builtin_mul_overflow(T_out, H, &lat_elems) ||
	    __builtin_mul_overflow(T_out, static_cast<uint64_t>(cfg_.enc_codebook_dim),
	                           &cb_elems) ||
	    __builtin_mul_overflow(T_out, static_cast<uint64_t>(cfg_.num_code_groups),
	                           &code_elems)) {
		return -EINVAL;
	}

	const NSUInteger max_buf_len = static_cast<NSUInteger>(rt_->max_buffer_length());
	size_t seanet_bytes = 0u;
	size_t mid_bytes = 0u;
	size_t tf_h_bytes = 0u;
	size_t tf_q_bytes = 0u;
	size_t tf_kv_bytes = 0u;
	size_t tf_mlp_bytes = 0u;
	size_t lat_bytes = 0u;
	size_t cb_bytes = 0u;
	size_t code_bytes = 0u;
	if (!checked_buf_bytes(max_seanet_elems, sizeof(float), max_buf_len, seanet_bytes) ||
	    !checked_buf_bytes(max_mid_elems, sizeof(float), max_buf_len, mid_bytes) ||
	    !checked_buf_bytes(tf_h_elems, sizeof(float), max_buf_len, tf_h_bytes) ||
	    !checked_buf_bytes(tf_q_elems, sizeof(float), max_buf_len, tf_q_bytes) ||
	    !checked_buf_bytes(tf_kv_elems, sizeof(float), max_buf_len, tf_kv_bytes) ||
	    !checked_buf_bytes(tf_mlp_elems, sizeof(float), max_buf_len, tf_mlp_bytes) ||
	    !checked_buf_bytes(lat_elems, sizeof(float), max_buf_len, lat_bytes) ||
	    !checked_buf_bytes(cb_elems, sizeof(float), max_buf_len, cb_bytes) ||
	    !checked_buf_bytes(code_elems, sizeof(int32_t), max_buf_len, code_bytes)) {
		return -EINVAL;
	}

	release_enc_scratch();

	enc_a_ = new_shared(seanet_bytes);
	enc_b_ = new_shared(seanet_bytes);
	enc_c_ = new_shared(mid_bytes);
	enc_tf_state_ = new_shared(tf_h_bytes);
	enc_tf_norm_ = new_shared(tf_h_bytes);
	enc_tf_q_ = new_shared(tf_q_bytes);
	enc_tf_k_ = new_shared(tf_kv_bytes);
	enc_tf_v_ = new_shared(tf_kv_bytes);
	enc_tf_attn_ = new_shared(tf_q_bytes);
	enc_tf_tmp_ = new_shared(tf_h_bytes);
	enc_tf_mlp_ = new_shared(tf_mlp_bytes);
	enc_latent_tc_ = new_shared(lat_bytes);
	enc_sem_z_ = new_shared(cb_bytes);
	enc_ac_z_ = new_shared(cb_bytes);
	enc_codes_ = new_shared(code_bytes);

	id<MTLBuffer> bufs[] = {
		enc_a_,      enc_b_,         enc_c_,     enc_tf_state_, enc_tf_norm_,
		enc_tf_q_,   enc_tf_k_,      enc_tf_v_,  enc_tf_attn_,  enc_tf_tmp_,
		enc_tf_mlp_, enc_latent_tc_, enc_sem_z_, enc_ac_z_,     enc_codes_,
	};
	for (id<MTLBuffer> b : bufs) {
		if (b == nil) {
			release_enc_scratch();
			return -ENOMEM;
		}
	}
	cap_enc_samples_ = n_samples;
	return 0;
}

} /* namespace tts_metal_detail */

} /* namespace cinder */
