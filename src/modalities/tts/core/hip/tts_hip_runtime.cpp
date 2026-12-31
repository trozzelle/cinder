/*
 * Cinder: modalities/tts/core/hip/tts_hip_runtime.cpp
 */

#include "modalities/tts/core/hip/internal/tts_hip_impl.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace cinder
{
namespace tts_hip_detail
{

HipTtsBackend::HipTtsBackend(HipRuntime *shared_rt, const HipRuntimeConfig *rt_cfg)
    : shared_rt_(shared_rt), has_cfg_(rt_cfg != nullptr)
{
	if (rt_cfg)
		cfg_rt_ = *rt_cfg;
}

HipTtsBackend::~HipTtsBackend()
{
	unload();
}

const char *HipTtsBackend::name() const
{
	return "hip";
}

size_t HipTtsBackend::memory_bytes() const
{
	return dev_bytes_;
}

int HipTtsBackend::init(const ModelStore &store, const Qwen3TtsConfig &cfg, std::string *err)
{
	unload();
	if (!cfg.valid()) {
		set_err(err, "HipTtsBackend: invalid Qwen3TtsConfig");
		return -EINVAL;
	}
	if (cfg.head_dim > kTtsMaxHeadDim || cfg.cp_head_dim > kTtsMaxHeadDim ||
	    cfg.dec_head_dim > kTtsMaxHeadDim) {
		set_err(err, "HipTtsBackend: head_dim exceeds HIP attention kernel "
		             "bound (256)");
		return -EINVAL;
	}

	TtsHostWeights w;
	int rc = tts_load_host_weights(store, cfg, w, err, /*load_clone_encoders=*/true);
	if (rc != 0)
		return rc;
	if (w.has_speech_encoder && cfg.enc_head_dim > kTtsMaxHeadDim) {
		set_err(err, "HipTtsBackend: enc_head_dim exceeds HIP attention kernel "
		             "bound (256)");
		return -EINVAL;
	}

	rc = init_runtime(err);
	if (rc == 0)
		rc = upload_weights(w, cfg, err);
	if (rc == 0)
		rc = allocate_persistent_buffers(cfg, err);
	if (rc != 0) {
		unload();
		return rc;
	}

	cfg_ = cfg;
	initialized_ = true;
	return 0;
}

void HipTtsBackend::reset_talker_kv()
{
	if (!initialized_)
		return;
	(void)reset_talker_kv_locked();
	(void)sync();
	talker_kv_len_ = 0u;
}

void HipTtsBackend::reset_code_predictor_kv()
{
	if (!initialized_)
		return;
	(void)reset_code_predictor_kv_locked();
	(void)sync();
}

int HipTtsBackend::init_runtime(std::string *err)
{
	if (shared_rt_) {
		if (!shared_rt_->ready()) {
			set_err(err, "HipTtsBackend: borrowed HipRuntime not ready");
			return -ENODEV;
		}
		rt_ = shared_rt_;
	} else {
		owned_rt_ = std::make_unique<HipRuntime>();
		const int rc = owned_rt_->init(has_cfg_ ? cfg_rt_ : HipRuntimeConfig{}, err);
		if (rc != 0) {
			owned_rt_.reset();
			return rc;
		}
		rt_ = owned_rt_.get();
	}

	struct Spec {
		const char *name;
		hipFunction_t Fns::*slot;
	};
	static const Spec kSpecs[] = {
		{"tts_rmsnorm_f32", &Fns::rmsnorm},
		{"tts_qk_norm_rope_f32", &Fns::qk_norm_rope},
		{"tts_gemm_f16", &Fns::gemm_f16},
		{"tts_gemv_f16", &Fns::gemv_f16},
		{"tts_gemm_f32", &Fns::gemm_f32},
		{"tts_swiglu_f32", &Fns::swiglu},
		{"tts_gqa_attn_f32", &Fns::gqa_attn},
		{"tts_layer_scale_add_f32", &Fns::layer_scale_add},
		{"tts_rvq_lookup_f32", &Fns::rvq_lookup},
		{"tts_transpose_f32", &Fns::transpose},
		{"tts_causal_conv1d_f32", &Fns::causal_conv1d},
		{"tts_causal_conv_transpose1d_f32", &Fns::causal_conv_transpose1d},
		{"tts_snake_beta_f32", &Fns::snake_beta},
		{"tts_layernorm_f32", &Fns::layernorm},
		{"tts_gelu_exact_f32", &Fns::gelu_exact},
		{"tts_gamma_res_add_f32", &Fns::gamma_res_add},
		{"tts_clamp_f32", &Fns::clamp},
		{"tts_conv1d_reflect_f32", &Fns::conv1d_reflect},
		{"tts_vec_add_f32", &Fns::vec_add},
		{"tts_se_mean_f32", &Fns::se_mean},
		{"tts_se_gate_res_f32", &Fns::se_gate_res},
		{"tts_asp_cat_f32", &Fns::asp_cat},
		{"tts_asp_pool_f32", &Fns::asp_pool},
		{"tts_mimi_causal_conv1d_f32", &Fns::mimi_causal_conv1d},
		{"tts_elu_f32", &Fns::elu},
		{"tts_layernorm_rows_f32", &Fns::layernorm_rows},
		{"tts_rvq_nearest_l2_f32", &Fns::rvq_nearest_l2},
	};
	for (const auto &spec : kSpecs) {
		hipFunction_t &fn = fn_.*(spec.slot);
		const int rc = rt_->get_function(spec.name, &fn, err);
		if (rc != 0)
			return rc;
	}
	return 0;
}

int HipTtsBackend::sync() const
{
	return rt_ ? rt_->sync_stream(nullptr, nullptr) : -ENODEV;
}

void *HipTtsBackend::alloc_dev(size_t bytes)
{
	if (bytes == 0u || !rt_)
		return nullptr;
	void *p = nullptr;
	if (rt_->malloc_device(&p, bytes, nullptr) != 0 || !p)
		return nullptr;
	allocs_.push_back({p, bytes});
	dev_bytes_ += bytes;
	return p;
}

void HipTtsBackend::free_dev(void *&p)
{
	if (!p)
		return;
	for (size_t i = 0u; i < allocs_.size(); ++i) {
		if (allocs_[i].p == p) {
			dev_bytes_ -= allocs_[i].bytes;
			allocs_.erase(allocs_.begin() + static_cast<ptrdiff_t>(i));
			break;
		}
	}
	if (rt_ && rt_->ready())
		rt_->free_device(p);
	else
		p = nullptr;
}

void HipTtsBackend::free_all_device()
{
	if (rt_ && rt_->ready()) {
		for (const auto &a : allocs_) {
			void *p = a.p;
			rt_->free_device(p);
		}
	}
	allocs_.clear();
	dev_bytes_ = 0u;
}

void HipTtsBackend::reset_scratch_buf(ScratchBuf &b)
{
	b.p = nullptr;
	b.cap = 0u;
}

void HipTtsBackend::unload()
{
	if (rt_ && rt_->ready())
		(void)sync();
	free_all_device();
	rt_ = nullptr;
	owned_rt_.reset();
	fn_ = Fns{};
	cfg_ = Qwen3TtsConfig();
	initialized_ = false;
	has_small_to_mtp_ = false;
	has_speaker_encoder_ = false;
	has_speech_encoder_ = false;
	talker_kv_cap_ = 0u;
	talker_kv_len_ = 0u;

	talker_inv_freq_ = DevVec();
	cp_inv_freq_ = DevVec();
	dec_inv_freq_ = DevVec();
	enc_inv_freq_ = DevVec();
	talker_layers_.clear();
	talker_norm_ = DevVec();
	talker_codec_head_ = DevLinearF16();
	small_to_mtp_proj_ = DevLinearF16();
	cp_layers_.clear();
	cp_norm_ = DevVec();
	cp_lm_heads_.clear();
	dec_ = DevSpeechDecoderF32();
	spk_ = DevSpeakerEncoderF32();
	enc_ = DevSpeechEncoderF32();

	talker_k_.clear();
	talker_v_.clear();
	cp_k_.clear();
	cp_v_.clear();

	reset_scratch_buf(tk_h_);
	reset_scratch_buf(tk_norm_);
	reset_scratch_buf(tk_q_);
	reset_scratch_buf(tk_k_);
	reset_scratch_buf(tk_attn_);
	reset_scratch_buf(tk_gate_);
	reset_scratch_buf(tk_up_);
	reset_scratch_buf(tk_last_norm_);
	reset_scratch_buf(tk_logits_);

	reset_scratch_buf(cp_in_);
	reset_scratch_buf(cp_h_);
	reset_scratch_buf(cp_norm_buf_);
	reset_scratch_buf(cp_q_);
	reset_scratch_buf(cp_k_buf_);
	reset_scratch_buf(cp_attn_);
	reset_scratch_buf(cp_gate_);
	reset_scratch_buf(cp_up_);
	reset_scratch_buf(cp_last_norm_);
	reset_scratch_buf(cp_logits_);

	reset_scratch_buf(dec_codes_);
	reset_scratch_buf(dec_vq_a_);
	reset_scratch_buf(dec_vq_b_);
	reset_scratch_buf(dec_cb_tc_);
	reset_scratch_buf(dec_cb_ct_);
	reset_scratch_buf(dec_pt_a_);
	reset_scratch_buf(dec_pt_b_);
	reset_scratch_buf(dec_pt_norm_);
	reset_scratch_buf(dec_pt_q_);
	reset_scratch_buf(dec_pt_k_tmp_);
	reset_scratch_buf(dec_pt_k_cache_);
	reset_scratch_buf(dec_pt_v_cache_);
	reset_scratch_buf(dec_pt_attn_);
	reset_scratch_buf(dec_pt_proj_);
	reset_scratch_buf(dec_pt_gate_);
	reset_scratch_buf(dec_pt_up_);
	reset_scratch_buf(dec_feat_a_);
	reset_scratch_buf(dec_feat_b_);
	reset_scratch_buf(dec_feat_c_);
	reset_scratch_buf(dec_pcm_);

	reset_scratch_buf(spk_mel_);
	reset_scratch_buf(spk_x_);
	reset_scratch_buf(spk_y_);
	reset_scratch_buf(spk_r2_);
	reset_scratch_buf(spk_slice_);
	reset_scratch_buf(spk_se_mean_);
	reset_scratch_buf(spk_se_mid_);
	reset_scratch_buf(spk_se_gate_);
	reset_scratch_buf(spk_mfa_in_);
	reset_scratch_buf(spk_m_);
	reset_scratch_buf(spk_asp_cat_);
	reset_scratch_buf(spk_asp_h_);
	reset_scratch_buf(spk_asp_logits_);
	reset_scratch_buf(spk_pooled_);
	reset_scratch_buf(spk_out_);

	reset_scratch_buf(enc_in_);
	reset_scratch_buf(enc_feat_a_);
	reset_scratch_buf(enc_feat_b_);
	reset_scratch_buf(enc_feat_c_);
	reset_scratch_buf(enc_tf_state_);
	reset_scratch_buf(enc_tf_norm_);
	reset_scratch_buf(enc_tf_q_);
	reset_scratch_buf(enc_tf_k_);
	reset_scratch_buf(enc_tf_k_cache_);
	reset_scratch_buf(enc_tf_v_cache_);
	reset_scratch_buf(enc_tf_attn_);
	reset_scratch_buf(enc_tf_proj_);
	reset_scratch_buf(enc_tf_mid_);
	reset_scratch_buf(enc_sem_z_);
	reset_scratch_buf(enc_ac_z_);
	reset_scratch_buf(enc_codes_);
	dev_bytes_ = 0u;
}

int HipTtsBackend::reserve(ScratchBuf &b, size_t bytes)
{
	if (bytes == 0u)
		bytes = 16u;
	if (b.p && b.cap >= bytes)
		return 0;
	if (b.p) {
		const int rc = sync();
		if (rc != 0)
			return rc;
		free_dev(b.p);
		b.cap = 0u;
	}
	b.p = alloc_dev(bytes);
	if (!b.p)
		return -ENOMEM;
	b.cap = bytes;
	return 0;
}

int HipTtsBackend::allocate_persistent_buffers(const Qwen3TtsConfig &cfg, std::string *err)
{
	const uint32_t tk_kv_dim = cfg.num_key_value_heads * cfg.head_dim;
	const uint32_t init_tk_cap =
		std::min<uint32_t>(cfg.max_position_embeddings, kInitialTalkerKvCap);
	const size_t tk_kv_bytes = static_cast<size_t>(init_tk_cap) * tk_kv_dim * sizeof(float);

	talker_k_.resize(cfg.num_hidden_layers);
	talker_v_.resize(cfg.num_hidden_layers);
	int rc = 0;
	for (uint32_t l = 0u; rc == 0 && l < cfg.num_hidden_layers; ++l) {
		rc = reserve(talker_k_[l], tk_kv_bytes);
		if (rc == 0)
			rc = reserve(talker_v_[l], tk_kv_bytes);
	}
	if (rc == 0) {
		talker_kv_cap_ = init_tk_cap;
		talker_kv_len_ = 0u;
		rc = reset_talker_kv_locked();
		if (rc == 0)
			rc = sync();
	}

	const uint32_t cp_kv_dim = cfg.cp_num_key_value_heads * cfg.cp_head_dim;
	const size_t cp_kv_bytes =
		static_cast<size_t>(kCodePredictorMaxTokens) * cp_kv_dim * sizeof(float);
	cp_k_.resize(cfg.cp_num_hidden_layers);
	cp_v_.resize(cfg.cp_num_hidden_layers);
	for (uint32_t l = 0u; rc == 0 && l < cfg.cp_num_hidden_layers; ++l) {
		rc = reserve(cp_k_[l], cp_kv_bytes);
		if (rc == 0)
			rc = reserve(cp_v_[l], cp_kv_bytes);
	}
	if (rc == 0) {
		rc = reset_code_predictor_kv_locked();
		if (rc == 0)
			rc = sync();
	}

	if (rc == 0)
		rc = reserve(tk_last_norm_, static_cast<size_t>(cfg.hidden_size) * sizeof(float));
	if (rc == 0)
		rc = reserve(tk_logits_, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
	if (rc == 0)
		rc = reserve(cp_last_norm_,
		             static_cast<size_t>(cfg.cp_hidden_size) * sizeof(float));
	if (rc == 0)
		rc = reserve(cp_logits_, static_cast<size_t>(cfg.cp_vocab_size) * sizeof(float));
	if (rc != 0) {
		set_err(err, "HipTtsBackend: KV/output buffer allocation failed");
		return rc;
	}
	return 0;
}

int HipTtsBackend::reset_talker_kv_locked()
{
	for (uint32_t l = 0u; l < talker_k_.size(); ++l) {
		if (!talker_k_[l].p || !talker_v_[l].p)
			continue;
		if (!rt_ ||
		    rt_->memset_async(talker_k_[l].p, 0, talker_k_[l].cap, nullptr, nullptr) != 0 ||
		    rt_->memset_async(talker_v_[l].p, 0, talker_v_[l].cap, nullptr, nullptr) != 0) {
			return -EIO;
		}
	}
	return 0;
}

int HipTtsBackend::reset_code_predictor_kv_locked()
{
	for (uint32_t l = 0u; l < cp_k_.size(); ++l) {
		if (!cp_k_[l].p || !cp_v_[l].p)
			continue;
		if (!rt_ || rt_->memset_async(cp_k_[l].p, 0, cp_k_[l].cap, nullptr, nullptr) != 0 ||
		    rt_->memset_async(cp_v_[l].p, 0, cp_v_[l].cap, nullptr, nullptr) != 0) {
			return -EIO;
		}
	}
	return 0;
}

int HipTtsBackend::ensure_talker_kv(uint32_t needed_len, std::string *err)
{
	uint32_t kv_dim = 0u;
	if (__builtin_mul_overflow(cfg_.num_key_value_heads, cfg_.head_dim, &kv_dim)) {
		set_err(err, "HipTtsBackend: Talker KV cache size overflow");
		return -EINVAL;
	}
	if (needed_len > talker_kv_cap_) {
		uint32_t new_cap = std::max<uint32_t>(needed_len, 64u);
		if (talker_kv_cap_ > 0u && talker_kv_cap_ <= cfg_.max_position_embeddings / 2u) {
			new_cap = std::max<uint32_t>(new_cap, talker_kv_cap_ * 2u);
		}
		new_cap = std::min<uint32_t>(new_cap, cfg_.max_position_embeddings);
		size_t new_elems = 0u;
		size_t new_bytes = 0u;
		size_t copy_elems = 0u;
		size_t copy_bytes = 0u;
		if (__builtin_mul_overflow(static_cast<size_t>(new_cap),
		                           static_cast<size_t>(kv_dim), &new_elems) ||
		    __builtin_mul_overflow(new_elems, sizeof(float), &new_bytes) ||
		    __builtin_mul_overflow(static_cast<size_t>(talker_kv_len_),
		                           static_cast<size_t>(kv_dim), &copy_elems) ||
		    __builtin_mul_overflow(copy_elems, sizeof(float), &copy_bytes)) {
			set_err(err, "HipTtsBackend: Talker KV cache size overflow");
			return -EINVAL;
		}
		if (copy_bytes > 0u) {
			const int src = sync();
			if (src != 0) {
				set_err(err, "HipTtsBackend: Talker KV cache pre-grow "
				             "sync failed");
				return src;
			}
		}
		for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
			void *nk = alloc_dev(new_bytes);
			void *nv = alloc_dev(new_bytes);
			if (!nk || !nv) {
				free_dev(nk);
				free_dev(nv);
				set_err(err, "HipTtsBackend: Talker KV cache grow failed");
				return -ENOMEM;
			}
			if (rt_->memset_async(nk, 0, new_bytes, nullptr, nullptr) != 0 ||
			    rt_->memset_async(nv, 0, new_bytes, nullptr, nullptr) != 0) {
				(void)sync();
				free_dev(nk);
				free_dev(nv);
				set_err(err, "HipTtsBackend: Talker KV cache zeroing failed");
				return -EIO;
			}
			if (copy_bytes > 0u) {
				if (rt_->copy_d2d(nk, talker_k_[l].p, copy_bytes, nullptr,
				                  nullptr) != 0 ||
				    rt_->copy_d2d(nv, talker_v_[l].p, copy_bytes, nullptr,
				                  nullptr) != 0) {
					(void)sync();
					free_dev(nk);
					free_dev(nv);
					set_err(err, "HipTtsBackend: Talker KV cache D2D "
					             "copy failed");
					return -EIO;
				}
			}
			const int src = sync();
			if (src != 0) {
				(void)sync();
				free_dev(nk);
				free_dev(nv);
				set_err(err, "HipTtsBackend: Talker KV cache post-copy "
				             "sync failed");
				return src;
			}
			free_dev(talker_k_[l].p);
			free_dev(talker_v_[l].p);
			talker_k_[l].p = nk;
			talker_k_[l].cap = new_bytes;
			talker_v_[l].p = nv;
			talker_v_[l].cap = new_bytes;
		}
		talker_kv_cap_ = new_cap;
	}
	return 0;
}

} /* namespace tts_hip_detail */

std::unique_ptr<TtsBackend> create_hip_tts_backend(HipRuntime *shared_rt,
                                                   const HipRuntimeConfig *rt_cfg)
{
	return std::make_unique<tts_hip_detail::HipTtsBackend>(shared_rt, rt_cfg);
}

} /* namespace cinder */
