/*
 * Cinder: modalities/tts/core/metal/tts_metal_runtime.mm
 */

#include "modalities/tts/core/metal/internal/tts_metal_impl.h"
#include "base/log.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <memory>
#include <string>

namespace cinder
{
namespace tts_metal_detail
{

MetalTtsBackend::MetalTtsBackend(MetalRuntime *shared_rt) : shared_rt_(shared_rt) {}

MetalTtsBackend::~MetalTtsBackend()
{
	shutdown();
}

int MetalTtsBackend::init_device()
{
	if (rt_ != nullptr)
		return 0;
	if (shared_rt_ != nullptr) {
		if (!shared_rt_->ready())
			return -ENODEV;
		rt_ = shared_rt_;
	} else {
		owned_rt_ = std::make_unique<MetalRuntime>();
		MetalRuntimeConfig rcfg;
		rcfg.residency_label = "cinder-tts";
		const int crc = owned_rt_->init(rcfg);
		if (crc != 0) {
			owned_rt_.reset();
			return crc;
		}
		rt_ = owned_rt_.get();
	}

	int rc = 0;
	@autoreleasepool {
		dummy_ = rt_->alloc_shared_buffer(64u);
		if (dummy_ == nil) {
			rc = -ENOMEM;
		} else {
			std::memset([dummy_ contents], 0, 64u);
			rc = build_pipelines();
		}
	}
	if (rc != 0)
		shutdown();
	return rc;
}

const char *MetalTtsBackend::name() const
{
	return "metal";
}

size_t MetalTtsBackend::memory_bytes() const
{
	return initialized_ ? mem_bytes_ : 0u;
}

int MetalTtsBackend::init(const ModelStore &store, const Qwen3TtsConfig &cfg, std::string *err)
{
	unload();
	if (!cfg.valid()) {
		set_err(err, "invalid Qwen3TtsConfig");
		return -EINVAL;
	}
	if (cfg.head_dim > kMaxTtsHeadDim || cfg.cp_head_dim > kMaxTtsHeadDim ||
	    cfg.dec_head_dim > kMaxTtsHeadDim ||
	    (cfg.is_base() && cfg.enc_head_dim > kMaxTtsHeadDim)) {
		set_err(err, "unsupported Qwen3-TTS head_dim for Metal backend (max 512)");
		return -EINVAL;
	}
	const int drc = init_device();
	if (drc != 0) {
		set_err(err, "failed to initialize Metal device for Qwen3-TTS");
		return drc;
	}

	TtsHostWeights w;
	int rc = tts_load_host_weights(store, cfg, w, err, /*load_clone_encoders=*/true);
	if (rc != 0)
		return rc;

	cfg_ = cfg;
	@autoreleasepool {
		rc = upload_weights(w);
		if (rc == 0)
			rc = alloc_persistent_buffers();
	}
	if (rc != 0) {
		unload();
		set_err(err, "failed to allocate Metal Qwen3-TTS buffers");
		return rc;
	}
	initialized_ = true;
	return 0;
}

void MetalTtsBackend::unload()
{
	unload_impl();
}

void MetalTtsBackend::release_buf(id<MTLBuffer> &b)
{
	if (b == nil)
		return;
	mem_bytes_ -= std::min(mem_bytes_, static_cast<size_t>([b length]));
	if (rt_ != nullptr) {
		rt_->release_buffer(b);
	} else {
		[b release];
		b = nil;
	}
}

id<MTLComputePipelineState> MetalTtsBackend::make_pso(const char *name)
{
	std::string pso_err;
	id<MTLComputePipelineState> pso = rt_->new_pso(name, &pso_err);
	if (pso == nil)
		CINDER_LOG_ERROR("metal", "%s", pso_err.c_str());
	return pso;
}

int MetalTtsBackend::build_pipelines()
{
	struct Spec {
		const char *name;
		id<MTLComputePipelineState> TtsPsos::*slot;
	};
	const Spec specs[] = {
		{"tts_rmsnorm_f32", &TtsPsos::rmsnorm},
		{"tts_qk_norm_rope_f32", &TtsPsos::qk_norm_rope},
		{"tts_gemm_f16", &TtsPsos::gemm_f16},
		{"tts_gemv_f16", &TtsPsos::gemv_f16},
		{"tts_gemm_f32", &TtsPsos::gemm_f32},
		{"tts_gemv_f32", &TtsPsos::gemv_f32},
		{"tts_swiglu_f32", &TtsPsos::swiglu},
		{"tts_gqa_attn_f32", &TtsPsos::gqa_attn},
		{"tts_layer_scale_add_f32", &TtsPsos::layer_scale_add},
		{"tts_rvq_lookup_f32", &TtsPsos::rvq_lookup},
		{"tts_transpose_f32", &TtsPsos::transpose},
		{"tts_causal_conv1d_f32", &TtsPsos::causal_conv1d},
		{"tts_causal_conv_transpose1d_f32", &TtsPsos::causal_conv_transpose1d},
		{"tts_snake_beta_f32", &TtsPsos::snake_beta},
		{"tts_layernorm_f32", &TtsPsos::layernorm},
		{"tts_gelu_exact_f32", &TtsPsos::gelu_exact},
		{"tts_gamma_res_add_f32", &TtsPsos::gamma_res_add},
		{"tts_res_add_f32", &TtsPsos::res_add},
		{"tts_clamp_f32", &TtsPsos::clamp},
		{"tts_conv1d_reflect_f32", &TtsPsos::conv1d_reflect},
		{"tts_vec_add_f32", &TtsPsos::vec_add},
		{"tts_channel_mean_f32", &TtsPsos::channel_mean},
		{"tts_se_gate_res_f32", &TtsPsos::se_gate_res},
		{"tts_asp_stats_cat_f32", &TtsPsos::asp_stats_cat},
		{"tts_asp_pool_f32", &TtsPsos::asp_pool},
		{"tts_elu_f32", &TtsPsos::elu},
		{"tts_mimi_causal_conv1d_f32", &TtsPsos::mimi_causal_conv1d},
		{"tts_rope_neox_f32", &TtsPsos::rope_neox},
		{"tts_rvq_nearest_l2_f32", &TtsPsos::rvq_nearest_l2},
	};
	for (const Spec &s : specs) {
		psos_.*(s.slot) = make_pso(s.name);
		if (psos_.*(s.slot) == nil)
			return -EINVAL;
	}
	return 0;
}

id<MTLBuffer> MetalTtsBackend::new_shared(size_t bytes)
{
	id<MTLBuffer> b = rt_->alloc_shared_buffer(std::max<size_t>(bytes, 16u));
	if (b != nil)
		mem_bytes_ += static_cast<size_t>([b length]);
	return b;
}

void MetalTtsBackend::release_linear(DevLinear &l)
{
	release_buf(l.w);
	release_buf(l.b);
	l.out_dim = 0u;
	l.in_dim = 0u;
	l.is_f32 = false;
}

void MetalTtsBackend::release_conv1d(DevConv1d &c)
{
	release_buf(c.w);
	release_buf(c.b);
	c.out_channels = 0u;
	c.in_channels = 0u;
}

void MetalTtsBackend::release_conv_transpose1d(DevConvTranspose1d &c)
{
	release_buf(c.w);
	release_buf(c.b);
	c.in_channels = 0u;
	c.out_channels = 0u;
}

void MetalTtsBackend::release_snake(DevSnakeBeta &s)
{
	release_buf(s.alpha);
	release_buf(s.beta);
	s.channels = 0u;
}

void MetalTtsBackend::release_qwen3_layer(DevQwen3Layer &l)
{
	release_buf(l.input_ln);
	release_buf(l.post_attn_ln);
	release_buf(l.q_norm);
	release_buf(l.k_norm);
	release_buf(l.attn_scale);
	release_buf(l.mlp_scale);
	release_linear(l.q_proj);
	release_linear(l.k_proj);
	release_linear(l.v_proj);
	release_linear(l.o_proj);
	release_linear(l.gate_proj);
	release_linear(l.up_proj);
	release_linear(l.down_proj);
}

void MetalTtsBackend::release_talker_scratch()
{
	id<MTLBuffer> *bufs[] = {&tk_h_, &tk_norm_, &tk_q_,    &tk_k_,
	                         &tk_v_, &tk_attn_, &tk_gate_, &tk_up_};
	for (auto *b : bufs)
		release_buf(*b);
	cap_tk_tokens_ = 0u;
}

void MetalTtsBackend::release_dec_scratch()
{
	id<MTLBuffer> *bufs[] = {
		&dec_codes_,    &dec_first_tc_,    &dec_rest_tc_,    &dec_proj_tc_,
		&dec_pt_in_,    &dec_pt_state_,    &dec_pt_norm_,    &dec_pt_q_,
		&dec_pt_k_tmp_, &dec_pt_v_tmp_,    &dec_pt_k_cache_, &dec_pt_v_cache_,
		&dec_pt_attn_,  &dec_pt_attn_tmp_, &dec_pt_gate_,    &dec_pt_up_,
		&dec_a_,        &dec_b_,           &dec_c_,          &dec_pw1_,
		&dec_pcm_,
	};
	for (auto *b : bufs)
		release_buf(*b);
	cap_dec_frames_ = 0u;
}

void MetalTtsBackend::release_spk_scratch()
{
	id<MTLBuffer> *bufs[] = {
		&spk_mel_,     &spk_x_,      &spk_y_,          &spk_r2_,     &spk_slice_,
		&spk_se_mean_, &spk_se_mid_, &spk_se_gate_,    &spk_mfa_in_, &spk_m_,
		&spk_asp_cat_, &spk_asp_h_,  &spk_asp_logits_, &spk_pooled_, &spk_out_,
	};
	for (auto *b : bufs)
		release_buf(*b);
	cap_spk_frames_ = 0u;
}

void MetalTtsBackend::release_enc_scratch()
{
	id<MTLBuffer> *bufs[] = {
		&enc_a_,      &enc_b_,         &enc_c_,     &enc_tf_state_, &enc_tf_norm_,
		&enc_tf_q_,   &enc_tf_k_,      &enc_tf_v_,  &enc_tf_attn_,  &enc_tf_tmp_,
		&enc_tf_mlp_, &enc_latent_tc_, &enc_sem_z_, &enc_ac_z_,     &enc_codes_,
	};
	for (auto *b : bufs)
		release_buf(*b);
	cap_enc_samples_ = 0u;
}

void MetalTtsBackend::unload_impl()
{
	@autoreleasepool {
		release_talker_scratch();
		release_dec_scratch();
		release_spk_scratch();
		release_enc_scratch();

		for (auto &b : talker_k_)
			release_buf(b);
		for (auto &b : talker_v_)
			release_buf(b);
		talker_k_.clear();
		talker_v_.clear();
		talker_kv_cap_ = 0u;
		talker_kv_len_ = 0u;

		release_buf(tk_last_norm_);
		release_buf(tk_logits_);
		release_buf(tk_inv_freq_);
		for (auto &l : talker_layers_)
			release_qwen3_layer(l);
		talker_layers_.clear();
		release_buf(talker_norm_);
		release_linear(talker_codec_head_);

		for (auto &b : cp_k_)
			release_buf(b);
		for (auto &b : cp_v_)
			release_buf(b);
		cp_k_.clear();
		cp_v_.clear();

		id<MTLBuffer> *cp_bufs[] = {
			&cp_in_,     &cp_h_,      &cp_norm_,     &cp_q_,  &cp_k_tmp_,
			&cp_v_tmp_,  &cp_attn_,   &cp_gate_,     &cp_up_, &cp_last_norm_,
			&cp_logits_, &cp_norm_w_, &cp_inv_freq_,
		};
		for (auto *b : cp_bufs)
			release_buf(*b);

		release_linear(small_to_mtp_proj_);
		has_small_to_mtp_ = false;
		for (auto &l : cp_layers_)
			release_qwen3_layer(l);
		cp_layers_.clear();
		for (auto &h : cp_lm_heads_)
			release_linear(h);
		cp_lm_heads_.clear();

		release_buf(dec_.rvq_first_cb);
		release_linear(dec_.rvq_first_out_proj);
		release_buf(dec_.rvq_rest_cb);
		release_linear(dec_.rvq_rest_out_proj);
		release_conv1d(dec_.pre_conv);
		release_linear(dec_.pre_tf_in_proj);
		for (auto &l : dec_.pre_tf_layers)
			release_qwen3_layer(l);
		dec_.pre_tf_layers.clear();
		release_buf(dec_.pre_tf_norm);
		release_linear(dec_.pre_tf_out_proj);
		release_buf(dec_inv_freq_);

		for (auto &st : dec_.upsample) {
			release_conv_transpose1d(st.conv_t);
			release_conv1d(st.convnext.dwconv);
			release_buf(st.convnext.norm_w);
			release_buf(st.convnext.norm_b);
			release_linear(st.convnext.pwconv1);
			release_linear(st.convnext.pwconv2);
			release_buf(st.convnext.gamma);
		}
		dec_.upsample.clear();

		release_conv1d(dec_.dec_in_conv);
		for (auto &blk : dec_.dec_blocks) {
			release_snake(blk.snake);
			release_conv_transpose1d(blk.conv_t);
			for (size_t u = 0u; u < 3u; ++u) {
				release_snake(blk.res_units[u].act1);
				release_conv1d(blk.res_units[u].conv1);
				release_snake(blk.res_units[u].act2);
				release_conv1d(blk.res_units[u].conv2);
			}
		}
		dec_.dec_blocks.clear();
		release_snake(dec_.dec_out_snake);
		release_conv1d(dec_.dec_out_conv);

		release_conv1d(spk_.block0);
		for (auto &blk : spk_.blocks) {
			release_conv1d(blk.tdnn1);
			for (auto &c : blk.res2)
				release_conv1d(c);
			blk.res2.clear();
			release_conv1d(blk.tdnn2);
			release_conv1d(blk.se_conv1);
			release_conv1d(blk.se_conv2);
		}
		release_conv1d(spk_.mfa);
		release_conv1d(spk_.asp_tdnn);
		release_conv1d(spk_.asp_conv);
		release_conv1d(spk_.fc);
		has_speaker_encoder_ = false;

		release_conv1d(enc_.in_conv);
		for (auto &ru : enc_.res_units) {
			release_conv1d(ru.conv1);
			release_conv1d(ru.conv2);
		}
		enc_.res_units.clear();
		for (auto &dc : enc_.down_convs)
			release_conv1d(dc);
		enc_.down_convs.clear();
		release_conv1d(enc_.out_conv);
		for (auto &lw : enc_.tf_layers) {
			release_buf(lw.input_ln_w);
			release_buf(lw.input_ln_b);
			release_buf(lw.post_attn_ln_w);
			release_buf(lw.post_attn_ln_b);
			release_buf(lw.attn_scale);
			release_buf(lw.mlp_scale);
			release_linear(lw.q_proj);
			release_linear(lw.k_proj);
			release_linear(lw.v_proj);
			release_linear(lw.o_proj);
			release_linear(lw.fc1);
			release_linear(lw.fc2);
		}
		enc_.tf_layers.clear();
		release_buf(enc_.inv_freq);
		release_conv1d(enc_.downsample);
		enc_.has_downsample = false;
		release_linear(enc_.sem_in_proj);
		release_buf(enc_.sem_codebook);
		release_linear(enc_.ac_in_proj);
		for (auto &cb : enc_.ac_codebooks)
			release_buf(cb);
		enc_.ac_codebooks.clear();
		has_speech_encoder_ = false;
	}
	mem_bytes_ = 0u;
	initialized_ = false;
}

void MetalTtsBackend::shutdown()
{
	unload_impl();
	@autoreleasepool {
		id<MTLComputePipelineState> *all[] = {
			&psos_.rmsnorm,
			&psos_.qk_norm_rope,
			&psos_.gemm_f16,
			&psos_.gemv_f16,
			&psos_.gemm_f32,
			&psos_.gemv_f32,
			&psos_.swiglu,
			&psos_.gqa_attn,
			&psos_.layer_scale_add,
			&psos_.rvq_lookup,
			&psos_.transpose,
			&psos_.causal_conv1d,
			&psos_.causal_conv_transpose1d,
			&psos_.snake_beta,
			&psos_.layernorm,
			&psos_.gelu_exact,
			&psos_.gamma_res_add,
			&psos_.res_add,
			&psos_.clamp,
			&psos_.conv1d_reflect,
			&psos_.vec_add,
			&psos_.channel_mean,
			&psos_.se_gate_res,
			&psos_.asp_stats_cat,
			&psos_.asp_pool,
			&psos_.elu,
			&psos_.mimi_causal_conv1d,
			&psos_.rope_neox,
			&psos_.rvq_nearest_l2,
		};
		for (auto *p : all)
			release_pso(*p);
		if (rt_ != nullptr)
			rt_->release_buffer(dummy_);
		else if (dummy_ != nil) {
			[dummy_ release];
			dummy_ = nil;
		}
	}
	rt_ = nullptr;
	owned_rt_.reset();
}

} /* namespace tts_metal_detail */

std::unique_ptr<TtsBackend> create_metal_tts_backend(MetalRuntime *shared_rt)
{
	auto backend = std::make_unique<tts_metal_detail::MetalTtsBackend>(shared_rt);
	if (backend->init_device() != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
