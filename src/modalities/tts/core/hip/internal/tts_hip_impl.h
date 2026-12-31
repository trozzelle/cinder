/*
 * Cinder: modalities/tts/core/hip/internal/tts_hip_impl.h
 *
 * Private implementation declarations for src/modalities/tts/core/hip/.
 * Never include outside src/modalities/tts/core/.
 */
#ifndef CINDER_MODALITIES_TTS_CORE_HIP_INTERNAL_TTS_HIP_IMPL_H
#define CINDER_MODALITIES_TTS_CORE_HIP_INTERNAL_TTS_HIP_IMPL_H

#include "backend/hip/hip_runtime.h"
#include "core/tts_config.h"
#include "modalities/tts/core/tts_backend.h"

#include <array>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{
namespace tts_hip_detail
{

using hipFunction_t = void *;
constexpr uint32_t kTtsMaxHeadDim = 256u; /* TTS_ATTN_MAX_HEAD_DIM of tts_ops.hip */
constexpr uint32_t kCodePredictorMaxTokens = 64u;
constexpr uint32_t kInitialTalkerKvCap = 1024u;
constexpr uint32_t kMaxKernelElems = std::numeric_limits<uint32_t>::max() - 255u;

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline bool checked_mul_u32_bound(uint32_t a, uint32_t b, uint32_t max_val, uint32_t &out)
{
	uint32_t prod = 0u;
	if (__builtin_mul_overflow(a, b, &prod) || prod > max_val)
		return false;
	out = prod;
	return true;
}

inline bool checked_bytes(size_t elems, size_t elem_size, size_t &out)
{
	return !__builtin_mul_overflow(elems, elem_size, &out);
}

inline bool checked_elem_bytes(uint32_t a, uint32_t b, size_t elem_size, size_t &out_bytes,
                               uint32_t max_elems = kMaxKernelElems)
{
	uint32_t elems = 0u;
	return checked_mul_u32_bound(a, b, max_elems, elems) &&
	       checked_bytes(static_cast<size_t>(elems), elem_size, out_bytes);
}

inline uint16_t f32_to_f16_bits(float v)
{
	return std::bit_cast<uint16_t>(static_cast<_Float16>(v));
}

struct DevVec {
	void *p = nullptr; /* FP32 [n] */
	uint32_t n = 0u;
};

struct DevMatF16 {
	void *w = nullptr; /* FP16 bits [rows, cols] */
	uint32_t rows = 0u;
	uint32_t cols = 0u;
};

struct DevMatF32 {
	void *w = nullptr; /* FP32 [rows, cols] */
	uint32_t rows = 0u;
	uint32_t cols = 0u;
};

struct DevLinearF16 {
	DevMatF16 w;
	DevVec b;
};

struct DevLinearF32 {
	DevMatF32 w;
	DevVec b;
};

struct DevConv1dF32 {
	DevVec w; /* [out_ch, in_ch, ksize] */
	DevVec b; /* [out_ch] */
	uint32_t out_ch = 0u;
	uint32_t in_ch = 0u;
	uint32_t ksize = 0u;
	uint32_t stride = 1u;
	uint32_t dilation = 1u;
	uint32_t groups = 1u;
};

struct DevConvTranspose1dF32 {
	DevVec w; /* [in_ch, out_ch, ksize] */
	DevVec b; /* [out_ch] */
	uint32_t in_ch = 0u;
	uint32_t out_ch = 0u;
	uint32_t ksize = 0u;
	uint32_t stride = 1u;
};

struct DevSnakeBetaF32 {
	DevVec alpha;
	DevVec beta;
};

struct DevQwen3LayerF16 {
	DevVec input_ln;
	DevVec post_attn_ln;
	DevVec q_norm;
	DevVec k_norm;
	DevLinearF16 q_proj;
	DevLinearF16 k_proj;
	DevLinearF16 v_proj;
	DevLinearF16 o_proj;
	DevLinearF16 gate_proj;
	DevLinearF16 up_proj;
	DevLinearF16 down_proj;
};

struct DevQwen3LayerF32 {
	DevVec input_ln;
	DevVec post_attn_ln;
	DevVec q_norm;
	DevVec k_norm;
	DevVec attn_scale;
	DevVec mlp_scale;
	DevLinearF32 q_proj;
	DevLinearF32 k_proj;
	DevLinearF32 v_proj;
	DevLinearF32 o_proj;
	DevLinearF32 gate_proj;
	DevLinearF32 up_proj;
	DevLinearF32 down_proj;
};

struct DevConvNeXtF32 {
	DevConv1dF32 dwconv;
	DevVec norm_w;
	DevVec norm_b;
	DevLinearF32 pwconv1;
	DevLinearF32 pwconv2;
	DevVec gamma;
};

struct DevUpsampleStageF32 {
	DevConvTranspose1dF32 conv_t;
	DevConvNeXtF32 convnext;
};

struct DevDecoderResUnitF32 {
	DevSnakeBetaF32 act1;
	DevConv1dF32 conv1;
	DevSnakeBetaF32 act2;
	DevConv1dF32 conv2;
};

struct DevDecoderBlockF32 {
	DevSnakeBetaF32 snake;
	DevConvTranspose1dF32 conv_t;
	DevDecoderResUnitF32 res_units[3];
};

struct DevSpeechDecoderF32 {
	uint32_t vq_dim = 256u;
	DevVec rvq_first_cb;
	DevLinearF32 rvq_first_out_proj;
	DevVec rvq_rest_cbs; /* [num_code_groups - 1, codebook_size, vq_dim] */
	DevLinearF32 rvq_rest_out_proj;
	DevConv1dF32 pre_conv;
	DevLinearF32 pre_tf_in_proj;
	std::vector<DevQwen3LayerF32> pre_tf_layers;
	DevVec pre_tf_norm;
	DevLinearF32 pre_tf_out_proj;
	std::vector<DevUpsampleStageF32> upsample;
	DevConv1dF32 dec_in_conv;
	std::vector<DevDecoderBlockF32> dec_blocks;
	DevSnakeBetaF32 dec_out_snake;
	DevConv1dF32 dec_out_conv;
};

struct DevSeRes2NetBlockF32 {
	DevConv1dF32 tdnn1;
	std::vector<DevConv1dF32> res2;
	DevConv1dF32 tdnn2;
	DevConv1dF32 se_conv1;
	DevConv1dF32 se_conv2;
};

struct DevSpeakerEncoderF32 {
	DevConv1dF32 block0;
	std::array<DevSeRes2NetBlockF32, 3> blocks;
	DevConv1dF32 mfa;
	DevConv1dF32 asp_tdnn;
	DevConv1dF32 asp_conv;
	DevConv1dF32 fc;
};

struct DevMimiTransformerLayerF32 {
	DevVec input_ln_w;
	DevVec input_ln_b;
	DevVec post_attn_ln_w;
	DevVec post_attn_ln_b;
	DevVec attn_scale;
	DevVec mlp_scale;
	DevLinearF32 q_proj;
	DevLinearF32 k_proj;
	DevLinearF32 v_proj;
	DevLinearF32 o_proj;
	DevLinearF32 fc1;
	DevLinearF32 fc2;
};

struct DevSpeechEncoderF32 {
	DevConv1dF32 in_conv;
	std::vector<DevConv1dF32> res_conv1;
	std::vector<DevConv1dF32> res_conv2;
	std::vector<DevConv1dF32> down_convs;
	DevConv1dF32 out_conv;
	std::vector<DevMimiTransformerLayerF32> tf_layers;
	bool has_downsample = false;
	DevConv1dF32 downsample;
	DevLinearF32 sem_in_proj;
	DevVec sem_codebook;
	DevLinearF32 ac_in_proj;
	std::vector<DevVec> ac_codebooks;
};

struct ScratchBuf {
	void *p = nullptr;
	size_t cap = 0u;
};

class HipTtsBackend final : public TtsBackend
{
public:
	explicit HipTtsBackend(HipRuntime *shared_rt = nullptr,
	                       const HipRuntimeConfig *rt_cfg = nullptr);
	~HipTtsBackend() override;
	const char *name() const override;
	size_t memory_bytes() const override;
	int init(const ModelStore &store, const Qwen3TtsConfig &cfg, std::string *err) override;
	void reset_talker_kv() override;
	void reset_code_predictor_kv() override;
	int talker_forward(const float *inputs_embeds, uint32_t n_tokens, uint32_t start_pos,
	                   std::vector<float> &out_last_hidden, std::vector<float> &out_logits,
	                   std::string *err) override;
	int code_predictor_step(const float *inputs_embeds, uint32_t n_tokens, uint32_t start_pos,
	                        uint32_t group_idx, std::vector<float> &out_logits,
	                        std::string *err) override;
	int decode_audio_codes(const int32_t *codes, uint32_t n_frames,
	                       std::vector<float> &out_pcm_24k, std::string *err) override;
	bool supports_voice_cloning() const override;
	int extract_speaker_embedding(const float *pcm_24k, size_t n_samples,
	                              std::vector<float> &out_embedding, std::string *err) override;
	int encode_audio_codes(const float *pcm_24k, size_t n_samples,
	                       std::vector<int32_t> &out_codes, uint32_t &out_n_frames,
	                       std::string *err) override;

private:
	struct Fns {
		hipFunction_t rmsnorm = nullptr;
		hipFunction_t qk_norm_rope = nullptr;
		hipFunction_t gemm_f16 = nullptr;
		hipFunction_t gemv_f16 = nullptr;
		hipFunction_t gemm_f32 = nullptr;
		hipFunction_t swiglu = nullptr;
		hipFunction_t gqa_attn = nullptr;
		hipFunction_t layer_scale_add = nullptr;
		hipFunction_t rvq_lookup = nullptr;
		hipFunction_t transpose = nullptr;
		hipFunction_t causal_conv1d = nullptr;
		hipFunction_t causal_conv_transpose1d = nullptr;
		hipFunction_t snake_beta = nullptr;
		hipFunction_t layernorm = nullptr;
		hipFunction_t gelu_exact = nullptr;
		hipFunction_t gamma_res_add = nullptr;
		hipFunction_t clamp = nullptr;
		hipFunction_t conv1d_reflect = nullptr;
		hipFunction_t vec_add = nullptr;
		hipFunction_t se_mean = nullptr;
		hipFunction_t se_gate_res = nullptr;
		hipFunction_t asp_cat = nullptr;
		hipFunction_t asp_pool = nullptr;
		hipFunction_t mimi_causal_conv1d = nullptr;
		hipFunction_t elu = nullptr;
		hipFunction_t layernorm_rows = nullptr;
		hipFunction_t rvq_nearest_l2 = nullptr;
	};
	struct Alloc {
		void *p = nullptr;
		size_t bytes = 0u;
	};
	int init_runtime(std::string *err);
	int sync() const;
	void *alloc_dev(size_t bytes);
	void free_dev(void *&p);
	void free_all_device();
	void reset_scratch_buf(ScratchBuf &b);

public:
	void unload() override;

private:
	int upload(void *dst, const void *src, size_t bytes);
	int upload_vec_f32(const std::vector<float> &v, DevVec &out, std::string *err,
	                   const char *what);
	int upload_mat_f16(const std::vector<float> &v, uint64_t rows, uint64_t cols,
	                   DevMatF16 &out, std::string *err, const char *what);
	int upload_mat_f32(const std::vector<float> &v, uint64_t rows, uint64_t cols,
	                   DevMatF32 &out, std::string *err, const char *what);
	int upload_linear_f16(const TtsLinearF32 &src, DevLinearF16 &dst, std::string *err,
	                      const char *what);
	int upload_linear_f32(const TtsLinearF32 &src, DevLinearF32 &dst, std::string *err,
	                      const char *what);
	int upload_conv1d_f32(const TtsConv1dF32 &src, DevConv1dF32 &dst, std::string *err,
	                      const char *what);
	int upload_conv_t_f32(const TtsConvTranspose1dF32 &src, DevConvTranspose1dF32 &dst,
	                      std::string *err, const char *what);
	int upload_snake_f32(const TtsSnakeBetaF32 &src, DevSnakeBetaF32 &dst, std::string *err,
	                     const char *what);
	int upload_inv_freq(uint32_t head_dim, float theta, DevVec &dst, std::string *err,
	                    const char *what);
	int upload_qwen3_layers_f16(const std::vector<TtsQwen3LayerWeights> &src,
	                            std::vector<DevQwen3LayerF16> &dst, std::string *err,
	                            const char *prefix);
	int upload_qwen3_layers_f32(const std::vector<TtsQwen3LayerWeights> &src,
	                            std::vector<DevQwen3LayerF32> &dst, std::string *err,
	                            const char *prefix);
	int upload_weights(const TtsHostWeights &w, const Qwen3TtsConfig &cfg, std::string *err);
	int reserve(ScratchBuf &b, size_t bytes);
	int allocate_persistent_buffers(const Qwen3TtsConfig &cfg, std::string *err);
	int reset_talker_kv_locked();
	int reset_code_predictor_kv_locked();
	int ensure_talker_kv(uint32_t needed_len, std::string *err);
	template <typename... Args>
	int launch(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int bx,
	           Args... args)
	{
		if (!rt_)
			return -ENODEV;
		void *params[] = {const_cast<void *>(static_cast<const void *>(&args))...};
		return rt_->launch_kernel(fn, gx, gy, 1u, bx, 1u, 1u, 0u, params, nullptr, nullptr);
	}
	static unsigned int blocks_for(uint64_t n);
	int rmsnorm(const void *x, const DevVec &w, void *out, uint32_t rows, uint32_t dim,
	            float eps);
	int linear_f16(const void *x, uint32_t rows, const DevLinearF16 &lin, void *y,
	               bool add_residual = false);
	int linear_f32(const void *x, uint32_t rows, const DevLinearF32 &lin, void *y,
	               bool add_residual = false);
	int run_qwen3_layer_f16(const DevQwen3LayerF16 &lw, uint32_t n_tokens, uint32_t start_pos,
	                        uint32_t hidden, uint32_t n_heads, uint32_t n_kv_heads,
	                        uint32_t head_dim, uint32_t inter, float rms_eps,
	                        const DevVec &inv_freq, void *h, void *k_cache, void *v_cache,
	                        void *norm_buf, void *q_buf, void *k_buf, void *attn_buf,
	                        void *gate_buf, void *up_buf);
	int run_qwen3_layer_f32(const DevQwen3LayerF32 &lw, uint32_t n_tokens, uint32_t hidden,
	                        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
	                        uint32_t inter, float rms_eps, const DevVec &inv_freq,
	                        uint32_t sliding_window, void *h, void *k_cache, void *v_cache,
	                        void *norm_buf, void *q_buf, void *k_buf, void *attn_buf,
	                        void *proj_buf, void *gate_buf, void *up_buf);
	int reserve_talker(uint32_t n_tokens, std::string *err);
	int talker_forward_impl(const float *inputs_embeds, uint32_t n_tokens, uint32_t start_pos,
	                        std::vector<float> &out_last_hidden, std::vector<float> &out_logits,
	                        std::string *err);
	int reserve_cp(uint32_t n_tokens, std::string *err);
	int code_predictor_step_impl(const float *inputs_embeds, uint32_t n_tokens,
	                             uint32_t start_pos, uint32_t group_idx,
	                             std::vector<float> &out_logits, std::string *err);
	int reserve_decoder(uint32_t T, uint32_t total_pcm, std::string *err);
	int conv1d(const void *in, const DevConv1dF32 &c, void *out, uint32_t T,
	           bool add_residual = false);
	int conv_transpose1d(const void *in, const DevConvTranspose1dF32 &ct, void *out,
	                     uint32_t T_in, uint32_t T_out);
	int snake_beta(const void *in, const DevSnakeBetaF32 &sb, void *out, uint32_t C,
	               uint32_t T);
	int transpose_f32(const void *in, void *out, uint32_t rows, uint32_t cols);
	int decode_audio_codes_impl(const int32_t *codes, uint32_t T, uint32_t total_pcm,
	                            std::vector<float> &out_pcm_24k, std::string *err);
	int conv1d_reflect(const void *in, const DevConv1dF32 &c, void *out, uint32_t T,
	                   uint32_t act_mode = 0u);
	int mimi_causal_conv1d(const void *in, const DevConv1dF32 &c, void *out, uint32_t T_in,
	                       uint32_t T_out, bool add_residual = false, bool replicate = false);
	int reserve_speaker_encoder(uint32_t T, std::string *err);
	int extract_speaker_embedding_impl(const float *mel, uint32_t T,
	                                   std::vector<float> &out_embedding, std::string *err);
	int reserve_speech_encoder(uint32_t n_samples, uint32_t &out_tf_T, uint32_t &out_T,
	                           std::string *err);
	int encode_audio_codes_impl(const float *pcm_24k, uint32_t n_samples,
	                            std::vector<int32_t> &out_codes, uint32_t &out_n_frames,
	                            std::string *err);
	HipRuntime *shared_rt_ = nullptr;
	bool has_cfg_ = false;
	HipRuntimeConfig cfg_rt_{};
	std::unique_ptr<HipRuntime> owned_rt_;
	HipRuntime *rt_ = nullptr;
	Fns fn_;
	Qwen3TtsConfig cfg_;
	bool initialized_ = false;
	bool has_small_to_mtp_ = false;
	bool has_speaker_encoder_ = false;
	bool has_speech_encoder_ = false;
	uint32_t talker_kv_cap_ = 0u;
	uint32_t talker_kv_len_ = 0u;
	std::vector<Alloc> allocs_;
	size_t dev_bytes_ = 0u;
	DevVec talker_inv_freq_;
	DevVec cp_inv_freq_;
	DevVec dec_inv_freq_;
	DevVec enc_inv_freq_;
	std::vector<DevQwen3LayerF16> talker_layers_;
	DevVec talker_norm_;
	DevLinearF16 talker_codec_head_;
	DevLinearF16 small_to_mtp_proj_;
	std::vector<DevQwen3LayerF16> cp_layers_;
	DevVec cp_norm_;
	std::vector<DevLinearF16> cp_lm_heads_;
	DevSpeechDecoderF32 dec_;
	DevSpeakerEncoderF32 spk_;
	DevSpeechEncoderF32 enc_;
	std::vector<ScratchBuf> talker_k_;
	std::vector<ScratchBuf> talker_v_;
	std::vector<ScratchBuf> cp_k_;
	std::vector<ScratchBuf> cp_v_;
	ScratchBuf tk_h_;
	ScratchBuf tk_norm_;
	ScratchBuf tk_q_;
	ScratchBuf tk_k_;
	ScratchBuf tk_attn_;
	ScratchBuf tk_gate_;
	ScratchBuf tk_up_;
	ScratchBuf tk_last_norm_;
	ScratchBuf tk_logits_;
	ScratchBuf cp_in_;
	ScratchBuf cp_h_;
	ScratchBuf cp_norm_buf_;
	ScratchBuf cp_q_;
	ScratchBuf cp_k_buf_;
	ScratchBuf cp_attn_;
	ScratchBuf cp_gate_;
	ScratchBuf cp_up_;
	ScratchBuf cp_last_norm_;
	ScratchBuf cp_logits_;
	ScratchBuf dec_codes_;
	ScratchBuf dec_vq_a_;
	ScratchBuf dec_vq_b_;
	ScratchBuf dec_cb_tc_;
	ScratchBuf dec_cb_ct_;
	ScratchBuf dec_pt_a_;
	ScratchBuf dec_pt_b_;
	ScratchBuf dec_pt_norm_;
	ScratchBuf dec_pt_q_;
	ScratchBuf dec_pt_k_tmp_;
	ScratchBuf dec_pt_k_cache_;
	ScratchBuf dec_pt_v_cache_;
	ScratchBuf dec_pt_attn_;
	ScratchBuf dec_pt_proj_;
	ScratchBuf dec_pt_gate_;
	ScratchBuf dec_pt_up_;
	ScratchBuf dec_feat_a_;
	ScratchBuf dec_feat_b_;
	ScratchBuf dec_feat_c_;
	ScratchBuf dec_pcm_;
	ScratchBuf spk_mel_;
	ScratchBuf spk_x_;
	ScratchBuf spk_y_;
	ScratchBuf spk_r2_;
	ScratchBuf spk_slice_;
	ScratchBuf spk_se_mean_;
	ScratchBuf spk_se_mid_;
	ScratchBuf spk_se_gate_;
	ScratchBuf spk_mfa_in_;
	ScratchBuf spk_m_;
	ScratchBuf spk_asp_cat_;
	ScratchBuf spk_asp_h_;
	ScratchBuf spk_asp_logits_;
	ScratchBuf spk_pooled_;
	ScratchBuf spk_out_;
	ScratchBuf enc_in_;
	ScratchBuf enc_feat_a_;
	ScratchBuf enc_feat_b_;
	ScratchBuf enc_feat_c_;
	ScratchBuf enc_tf_state_;
	ScratchBuf enc_tf_norm_;
	ScratchBuf enc_tf_q_;
	ScratchBuf enc_tf_k_;
	ScratchBuf enc_tf_k_cache_;
	ScratchBuf enc_tf_v_cache_;
	ScratchBuf enc_tf_attn_;
	ScratchBuf enc_tf_proj_;
	ScratchBuf enc_tf_mid_;
	ScratchBuf enc_sem_z_;
	ScratchBuf enc_ac_z_;
	ScratchBuf enc_codes_;
};

} /* namespace tts_hip_detail */
} /* namespace cinder */

#endif /* CINDER_MODALITIES_TTS_CORE_HIP_INTERNAL_TTS_HIP_IMPL_H */
