/*
 * Cinder: modalities/tts/core/metal/internal/tts_metal_impl.h
 *
 * Private implementation declarations for src/modalities/tts/core/metal/.
 * Never include outside src/modalities/tts/core/.
 */
#ifndef CINDER_MODALITIES_TTS_CORE_METAL_INTERNAL_TTS_METAL_IMPL_H
#define CINDER_MODALITIES_TTS_CORE_METAL_INTERNAL_TTS_METAL_IMPL_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/metal_runtime.h"
#include "core/tts_config.h"
#include "modalities/tts/core/tts_backend.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{
namespace tts_metal_detail
{

constexpr uint32_t kLayersPerCommandBuffer = 8u;
constexpr uint32_t kCodePredictorMaxTokens = 64u;
constexpr uint32_t kMaxTtsHeadDim = 512u;
constexpr uint32_t kGemmMinM = 8u;

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline void release_pso(id<MTLComputePipelineState> &p)
{
	if (p != nil) {
		[p release];
		p = nil;
	}
}

struct DevLinear {
	id<MTLBuffer> w = nil; /* [out_dim, in_dim] FP16 or FP32 */
	id<MTLBuffer> b = nil; /* [out_dim] FP32 (optional) */
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
	bool is_f32 = false;
};

struct DevConv1d {
	id<MTLBuffer> w = nil;
	id<MTLBuffer> b = nil;
	uint32_t out_channels = 0u;
	uint32_t in_channels = 0u;
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
	uint32_t dilation = 1u;
	uint32_t groups = 1u;
};

struct DevConvTranspose1d {
	id<MTLBuffer> w = nil;
	id<MTLBuffer> b = nil;
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
};

struct DevSnakeBeta {
	id<MTLBuffer> alpha = nil;
	id<MTLBuffer> beta = nil;
	uint32_t channels = 0u;
};

struct DevQwen3Layer {
	id<MTLBuffer> input_ln = nil;
	id<MTLBuffer> post_attn_ln = nil;
	id<MTLBuffer> q_norm = nil;
	id<MTLBuffer> k_norm = nil;
	id<MTLBuffer> attn_scale = nil;
	id<MTLBuffer> mlp_scale = nil;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear o_proj;
	DevLinear gate_proj;
	DevLinear up_proj;
	DevLinear down_proj;
};

struct DevConvNeXt {
	DevConv1d dwconv;
	id<MTLBuffer> norm_w = nil;
	id<MTLBuffer> norm_b = nil;
	DevLinear pwconv1;
	DevLinear pwconv2;
	id<MTLBuffer> gamma = nil;
};

struct DevUpsampleStage {
	DevConvTranspose1d conv_t;
	DevConvNeXt convnext;
};

struct DevDecoderResUnit {
	DevSnakeBeta act1;
	DevConv1d conv1;
	DevSnakeBeta act2;
	DevConv1d conv2;
};

struct DevDecoderBlock {
	DevSnakeBeta snake;
	DevConvTranspose1d conv_t;
	DevDecoderResUnit res_units[3];
};

struct DevSpeechDecoder {
	uint32_t vq_dim = 256u;
	id<MTLBuffer> rvq_first_cb = nil;
	DevLinear rvq_first_out_proj;
	id<MTLBuffer> rvq_rest_cb = nil; /* [num_code_groups - 1, codebook_size, vq_dim] */
	DevLinear rvq_rest_out_proj;

	DevConv1d pre_conv;
	DevLinear pre_tf_in_proj;
	std::vector<DevQwen3Layer> pre_tf_layers;
	id<MTLBuffer> pre_tf_norm = nil;
	DevLinear pre_tf_out_proj;

	std::vector<DevUpsampleStage> upsample;
	DevConv1d dec_in_conv;
	std::vector<DevDecoderBlock> dec_blocks;
	DevSnakeBeta dec_out_snake;
	DevConv1d dec_out_conv;
};

struct DevSeRes2NetBlock {
	DevConv1d tdnn1;
	std::vector<DevConv1d> res2;
	DevConv1d tdnn2;
	DevConv1d se_conv1;
	DevConv1d se_conv2;
};

struct DevSpeakerEncoder {
	DevConv1d block0;
	std::array<DevSeRes2NetBlock, 3> blocks;
	DevConv1d mfa;
	DevConv1d asp_tdnn;
	DevConv1d asp_conv;
	DevConv1d fc;
};

struct DevMimiResUnit {
	DevConv1d conv1;
	DevConv1d conv2;
};

struct DevMimiTfLayer {
	id<MTLBuffer> input_ln_w = nil;
	id<MTLBuffer> input_ln_b = nil;
	id<MTLBuffer> post_attn_ln_w = nil;
	id<MTLBuffer> post_attn_ln_b = nil;
	id<MTLBuffer> attn_scale = nil;
	id<MTLBuffer> mlp_scale = nil;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear o_proj;
	DevLinear fc1;
	DevLinear fc2;
};

struct DevSpeechEncoder {
	DevConv1d in_conv;
	std::vector<DevMimiResUnit> res_units;
	std::vector<DevConv1d> down_convs;
	DevConv1d out_conv;
	std::vector<DevMimiTfLayer> tf_layers;
	id<MTLBuffer> inv_freq = nil;
	bool has_downsample = false;
	DevConv1d downsample;
	DevLinear sem_in_proj;
	id<MTLBuffer> sem_codebook = nil;
	DevLinear ac_in_proj;
	std::vector<id<MTLBuffer>> ac_codebooks;
};

struct TtsPsos {
	id<MTLComputePipelineState> rmsnorm = nil;
	id<MTLComputePipelineState> qk_norm_rope = nil;
	id<MTLComputePipelineState> gemm_f16 = nil;
	id<MTLComputePipelineState> gemv_f16 = nil;
	id<MTLComputePipelineState> gemm_f32 = nil;
	id<MTLComputePipelineState> gemv_f32 = nil;
	id<MTLComputePipelineState> swiglu = nil;
	id<MTLComputePipelineState> gqa_attn = nil;
	id<MTLComputePipelineState> layer_scale_add = nil;
	id<MTLComputePipelineState> rvq_lookup = nil;
	id<MTLComputePipelineState> transpose = nil;
	id<MTLComputePipelineState> causal_conv1d = nil;
	id<MTLComputePipelineState> causal_conv_transpose1d = nil;
	id<MTLComputePipelineState> snake_beta = nil;
	id<MTLComputePipelineState> layernorm = nil;
	id<MTLComputePipelineState> gelu_exact = nil;
	id<MTLComputePipelineState> gamma_res_add = nil;
	id<MTLComputePipelineState> res_add = nil;
	id<MTLComputePipelineState> clamp = nil;
	id<MTLComputePipelineState> conv1d_reflect = nil;
	id<MTLComputePipelineState> vec_add = nil;
	id<MTLComputePipelineState> channel_mean = nil;
	id<MTLComputePipelineState> se_gate_res = nil;
	id<MTLComputePipelineState> asp_stats_cat = nil;
	id<MTLComputePipelineState> asp_pool = nil;
	id<MTLComputePipelineState> elu = nil;
	id<MTLComputePipelineState> mimi_causal_conv1d = nil;
	id<MTLComputePipelineState> rope_neox = nil;
	id<MTLComputePipelineState> rvq_nearest_l2 = nil;
};

inline std::vector<float> build_inv_freq(uint32_t head_dim, float theta)
{
	const uint32_t half = head_dim / 2u;
	std::vector<float> out(half, 0.0f);
	const double dtheta = static_cast<double>(theta);
	const double ddim = static_cast<double>(head_dim);
	for (uint32_t i = 0u; i < half; ++i)
		out[i] = static_cast<float>(1.0 /
		                            std::pow(dtheta, static_cast<double>(2u * i) / ddim));
	return out;
}

inline bool checked_buf_bytes(uint64_t elems, size_t elem_sz, NSUInteger max_buf_len,
                              size_t &out_bytes)
{
	if (elems > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max() - 255u))
		return false;
	uint64_t bytes = 0u;
	if (__builtin_mul_overflow(elems, static_cast<uint64_t>(elem_sz), &bytes))
		return false;
	if (bytes > static_cast<uint64_t>(max_buf_len) ||
	    bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
		return false;
	}
	out_bytes = static_cast<size_t>(bytes);
	return true;
}

class MetalTtsBackend final : public TtsBackend
{
public:
	explicit MetalTtsBackend(MetalRuntime *shared_rt = nullptr);
	~MetalTtsBackend() override;
	MetalTtsBackend(const MetalTtsBackend &) = delete;
	MetalTtsBackend &operator=(const MetalTtsBackend &) = delete;
	int init_device();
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
	                              std::vector<float> &out_embedding,
	                              std::string *err = nullptr) override;
	int encode_audio_codes(const float *pcm_24k, size_t n_samples,
	                       std::vector<int32_t> &out_codes, uint32_t &out_n_frames,
	                       std::string *err = nullptr) override;
	void unload() override;

private:
	void release_buf(id<MTLBuffer> &b);
	id<MTLComputePipelineState> make_pso(const char *name);
	int build_pipelines();
	id<MTLBuffer> new_shared(size_t bytes);
	int upload_f32(const std::vector<float> &v, id<MTLBuffer> &out);
	int upload_f16(const std::vector<float> &v, id<MTLBuffer> &out);
	int upload_linear(const TtsLinearF32 &src, bool use_f32, DevLinear &dst);
	int upload_conv1d(const TtsConv1dF32 &src, DevConv1d &dst);
	int upload_conv_transpose1d(const TtsConvTranspose1dF32 &src, DevConvTranspose1d &dst);
	int upload_snake(const TtsSnakeBetaF32 &src, uint32_t channels, DevSnakeBeta &dst);
	int upload_qwen3_layer(const TtsQwen3LayerWeights &src, bool use_f32, DevQwen3Layer &dst);
	int upload_weights(const TtsHostWeights &w);
	int alloc_persistent_buffers();
	struct DecScratchLayout {
		uint64_t total_codes = 0u;
		uint64_t total_pcm = 0u;
		size_t codes_bytes = 0u;
		size_t vq_bytes = 0u;
		size_t cb_bytes = 0u;
		size_t lat_bytes = 0u;
		size_t pt_h_bytes = 0u;
		size_t pt_q_bytes = 0u;
		size_t pt_kv_bytes = 0u;
		size_t pt_ffn_bytes = 0u;
		size_t stage_bytes = 0u;
		size_t pw1_bytes = 0u;
		size_t pcm_bytes = 0u;
	};
	int compute_dec_scratch_layout(uint32_t n_frames, DecScratchLayout &out) const;
	int ensure_talker_kv(uint32_t needed_len);
	int ensure_talker_scratch(uint32_t n_tokens);
	int ensure_dec_scratch(uint32_t n_frames);
	int ensure_spk_scratch(uint32_t n_frames);
	int ensure_enc_scratch(uint32_t n_samples);
	void release_linear(DevLinear &l);
	void release_conv1d(DevConv1d &c);
	void release_conv_transpose1d(DevConvTranspose1d &c);
	void release_snake(DevSnakeBeta &s);
	void release_qwen3_layer(DevQwen3Layer &l);
	void release_talker_scratch();
	void release_dec_scratch();
	void release_spk_scratch();
	void release_enc_scratch();
	void unload_impl();
	void shutdown();
	/* ---------------------------------------------------------------- */
	/* Dispatch helpers                                                 */
	/* ---------------------------------------------------------------- */

	void dispatch_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
	                      id<MTLBuffer> out, uint32_t rows, uint32_t dim, uint32_t x_elem_off,
	                      float eps) const;
	void dispatch_qk_norm_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q,
	                           id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> q_norm,
	                           id<MTLBuffer> k_norm, id<MTLBuffer> inv_freq,
	                           id<MTLBuffer> k_cache, id<MTLBuffer> v_cache, uint32_t n_tokens,
	                           uint32_t start_pos, uint32_t n_heads, uint32_t n_kv_heads,
	                           uint32_t head_dim, bool interleaved, float eps) const;
	void dispatch_linear(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, const DevLinear &W,
	                     id<MTLBuffer> C, uint32_t M, bool add_residual) const;
	void dispatch_swiglu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> gate, id<MTLBuffer> up,
	                     uint32_t count) const;
	void dispatch_gqa_attn(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> Q, id<MTLBuffer> K,
	                       id<MTLBuffer> V, id<MTLBuffer> O, uint32_t n_tokens,
	                       uint32_t start_pos, uint32_t kv_len, uint32_t n_heads,
	                       uint32_t n_kv_heads, uint32_t head_dim,
	                       uint32_t sliding_window) const;
	void dispatch_layer_scale_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                              id<MTLBuffer> scale, id<MTLBuffer> dst, uint32_t rows,
	                              uint32_t dim) const;
	void encode_qwen3_layer(id<MTLComputeCommandEncoder> enc, const DevQwen3Layer &lw,
	                        uint32_t n_tokens, uint32_t start_pos, uint32_t kv_len,
	                        uint32_t hidden, uint32_t n_heads, uint32_t n_kv_heads,
	                        uint32_t head_dim, uint32_t inter, float rms_eps, bool interleaved,
	                        uint32_t sliding_window, id<MTLBuffer> inv_freq, id<MTLBuffer> h,
	                        id<MTLBuffer> norm, id<MTLBuffer> q, id<MTLBuffer> k,
	                        id<MTLBuffer> v, id<MTLBuffer> attn_out, id<MTLBuffer> attn_tmp,
	                        id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> k_cache,
	                        id<MTLBuffer> v_cache) const;
	void dispatch_rvq_lookup(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> codes,
	                         id<MTLBuffer> first_cb, id<MTLBuffer> rest_cb,
	                         id<MTLBuffer> first_out, id<MTLBuffer> rest_out, uint32_t n_frames,
	                         uint32_t num_code_groups, uint32_t codebook_size,
	                         uint32_t vq_dim) const;
	void dispatch_transpose(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                        id<MTLBuffer> out, uint32_t rows, uint32_t cols) const;
	void dispatch_causal_conv1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                            const DevConv1d &c, id<MTLBuffer> out, uint32_t in_len,
	                            uint32_t out_len) const;
	void dispatch_causal_conv_transpose1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                                      const DevConvTranspose1d &c, id<MTLBuffer> out,
	                                      uint32_t in_len, uint32_t out_len) const;
	void dispatch_snake_beta(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                         const DevSnakeBeta &sb, id<MTLBuffer> out, uint32_t channels,
	                         uint32_t len) const;
	void dispatch_layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, id<MTLBuffer> w,
	                        id<MTLBuffer> b, id<MTLBuffer> out_tc, uint32_t channels,
	                        uint32_t len, float eps, bool in_is_tc = false) const;
	void dispatch_gelu_exact(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> data,
	                         uint32_t count) const;
	void dispatch_gamma_res_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_tc,
	                            id<MTLBuffer> gamma, id<MTLBuffer> res_ct, uint32_t channels,
	                            uint32_t len) const;
	void dispatch_res_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                      id<MTLBuffer> dst, uint32_t count) const;
	void dispatch_clamp(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> data,
	                    uint32_t count) const;
	void dispatch_conv1d_reflect(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                             const DevConv1d &c, id<MTLBuffer> out, uint32_t len,
	                             uint32_t act_mode, uint32_t in_elem_offset,
	                             uint32_t out_elem_offset) const;
	void dispatch_vec_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a, id<MTLBuffer> b,
	                      id<MTLBuffer> dst, uint32_t count, uint32_t a_off, uint32_t b_off,
	                      uint32_t dst_off, bool has_b) const;
	void dispatch_channel_mean(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                           id<MTLBuffer> out_mean, uint32_t channels, uint32_t len) const;
	void dispatch_se_gate_res(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> y,
	                          id<MTLBuffer> gate, id<MTLBuffer> x_res, uint32_t channels,
	                          uint32_t len, bool has_res) const;
	void dispatch_asp_stats_cat(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> m,
	                            id<MTLBuffer> asp_cat, uint32_t channels, uint32_t len) const;
	void dispatch_asp_pool(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> m,
	                       id<MTLBuffer> asp_logits, id<MTLBuffer> pooled, uint32_t channels,
	                       uint32_t len) const;
	void dispatch_elu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, id<MTLBuffer> out,
	                  uint32_t count) const;
	void dispatch_mimi_causal_conv1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                                 const DevConv1d &c, id<MTLBuffer> out, uint32_t in_len,
	                                 uint32_t out_len, bool replicate_pad = false) const;
	void dispatch_rope_neox(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q, id<MTLBuffer> k,
	                        id<MTLBuffer> inv_freq, uint32_t n_tokens, uint32_t n_heads,
	                        uint32_t n_kv_heads, uint32_t head_dim) const;
	void dispatch_rvq_nearest_l2(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> vecs,
	                             id<MTLBuffer> codebook, id<MTLBuffer> out_codes,
	                             uint32_t n_frames, uint32_t num_code_groups,
	                             uint32_t codebook_size, uint32_t cb_dim, uint32_t group_idx,
	                             bool subtract_residual) const;
	MetalRuntime *shared_rt_ = nullptr;
	std::unique_ptr<MetalRuntime> owned_rt_;
	MetalRuntime *rt_ = nullptr;
	id<MTLBuffer> dummy_ = nil;
	TtsPsos psos_;
	Qwen3TtsConfig cfg_;
	bool initialized_ = false;
	size_t mem_bytes_ = 0u;
	/* Talker weights & KV & scratch */
	std::vector<DevQwen3Layer> talker_layers_;
	id<MTLBuffer> talker_norm_ = nil;
	DevLinear talker_codec_head_;
	id<MTLBuffer> tk_inv_freq_ = nil;
	std::vector<id<MTLBuffer>> talker_k_;
	std::vector<id<MTLBuffer>> talker_v_;
	uint32_t talker_kv_cap_ = 0u;
	uint32_t talker_kv_len_ = 0u;
	uint32_t cap_tk_tokens_ = 0u;
	id<MTLBuffer> tk_h_ = nil;
	id<MTLBuffer> tk_norm_ = nil;
	id<MTLBuffer> tk_q_ = nil;
	id<MTLBuffer> tk_k_ = nil;
	id<MTLBuffer> tk_v_ = nil;
	id<MTLBuffer> tk_attn_ = nil;
	id<MTLBuffer> tk_gate_ = nil;
	id<MTLBuffer> tk_up_ = nil;
	id<MTLBuffer> tk_last_norm_ = nil;
	id<MTLBuffer> tk_logits_ = nil;
	/* CodePredictor weights & KV & scratch */
	bool has_small_to_mtp_ = false;
	DevLinear small_to_mtp_proj_;
	std::vector<DevQwen3Layer> cp_layers_;
	id<MTLBuffer> cp_norm_w_ = nil;
	std::vector<DevLinear> cp_lm_heads_;
	id<MTLBuffer> cp_inv_freq_ = nil;
	std::vector<id<MTLBuffer>> cp_k_;
	std::vector<id<MTLBuffer>> cp_v_;
	id<MTLBuffer> cp_in_ = nil;
	id<MTLBuffer> cp_h_ = nil;
	id<MTLBuffer> cp_norm_ = nil;
	id<MTLBuffer> cp_q_ = nil;
	id<MTLBuffer> cp_k_tmp_ = nil;
	id<MTLBuffer> cp_v_tmp_ = nil;
	id<MTLBuffer> cp_attn_ = nil;
	id<MTLBuffer> cp_gate_ = nil;
	id<MTLBuffer> cp_up_ = nil;
	id<MTLBuffer> cp_last_norm_ = nil;
	id<MTLBuffer> cp_logits_ = nil;
	/* 12 Hz Speech Tokenizer Decoder weights & scratch */
	DevSpeechDecoder dec_;
	id<MTLBuffer> dec_inv_freq_ = nil;
	uint32_t cap_dec_frames_ = 0u;
	id<MTLBuffer> dec_codes_ = nil;
	id<MTLBuffer> dec_first_tc_ = nil;
	id<MTLBuffer> dec_rest_tc_ = nil;
	id<MTLBuffer> dec_proj_tc_ = nil;
	id<MTLBuffer> dec_pt_in_ = nil;
	id<MTLBuffer> dec_pt_state_ = nil;
	id<MTLBuffer> dec_pt_norm_ = nil;
	id<MTLBuffer> dec_pt_q_ = nil;
	id<MTLBuffer> dec_pt_k_tmp_ = nil;
	id<MTLBuffer> dec_pt_v_tmp_ = nil;
	id<MTLBuffer> dec_pt_k_cache_ = nil;
	id<MTLBuffer> dec_pt_v_cache_ = nil;
	id<MTLBuffer> dec_pt_attn_ = nil;
	id<MTLBuffer> dec_pt_attn_tmp_ = nil;
	id<MTLBuffer> dec_pt_gate_ = nil;
	id<MTLBuffer> dec_pt_up_ = nil;
	id<MTLBuffer> dec_a_ = nil;
	id<MTLBuffer> dec_b_ = nil;
	id<MTLBuffer> dec_c_ = nil;
	id<MTLBuffer> dec_pw1_ = nil;
	id<MTLBuffer> dec_pcm_ = nil;
	/* Optional Base speaker_encoder weights & scratch */
	bool has_speaker_encoder_ = false;
	DevSpeakerEncoder spk_;
	uint32_t cap_spk_frames_ = 0u;
	id<MTLBuffer> spk_mel_ = nil;
	id<MTLBuffer> spk_x_ = nil;
	id<MTLBuffer> spk_y_ = nil;
	id<MTLBuffer> spk_r2_ = nil;
	id<MTLBuffer> spk_slice_ = nil;
	id<MTLBuffer> spk_se_mean_ = nil;
	id<MTLBuffer> spk_se_mid_ = nil;
	id<MTLBuffer> spk_se_gate_ = nil;
	id<MTLBuffer> spk_mfa_in_ = nil;
	id<MTLBuffer> spk_m_ = nil;
	id<MTLBuffer> spk_asp_cat_ = nil;
	id<MTLBuffer> spk_asp_h_ = nil;
	id<MTLBuffer> spk_asp_logits_ = nil;
	id<MTLBuffer> spk_pooled_ = nil;
	id<MTLBuffer> spk_out_ = nil;
	/* Optional Base speech_tokenizer encoder weights & scratch */
	bool has_speech_encoder_ = false;
	DevSpeechEncoder enc_;
	uint32_t cap_enc_samples_ = 0u;
	id<MTLBuffer> enc_a_ = nil;
	id<MTLBuffer> enc_b_ = nil;
	id<MTLBuffer> enc_c_ = nil;
	id<MTLBuffer> enc_tf_state_ = nil;
	id<MTLBuffer> enc_tf_norm_ = nil;
	id<MTLBuffer> enc_tf_q_ = nil;
	id<MTLBuffer> enc_tf_k_ = nil;
	id<MTLBuffer> enc_tf_v_ = nil;
	id<MTLBuffer> enc_tf_attn_ = nil;
	id<MTLBuffer> enc_tf_tmp_ = nil;
	id<MTLBuffer> enc_tf_mlp_ = nil;
	id<MTLBuffer> enc_latent_tc_ = nil;
	id<MTLBuffer> enc_sem_z_ = nil;
	id<MTLBuffer> enc_ac_z_ = nil;
	id<MTLBuffer> enc_codes_ = nil;
};

} /* namespace tts_metal_detail */
} /* namespace cinder */

#endif /* CINDER_MODALITIES_TTS_CORE_METAL_INTERNAL_TTS_METAL_IMPL_H */
