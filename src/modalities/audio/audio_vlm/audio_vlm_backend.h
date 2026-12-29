/*
 * Cinder: engine/audio_vlm_backend.h
 *
 * Format-agnostic AudioVlmBackend interface and shared canonical audio_vlm.*
 * weight loader (dequantizing once via ModelStore::materialize_bundle() +
 * dequant_weight_row() for full ADR 0002 compliance) for Gemma 4 USM
 * AudioConformer and Qwen2.5-Omni Audio Tower.
 */
#ifndef CINDER_ENGINE_AUDIO_VLM_BACKEND_H
#define CINDER_ENGINE_AUDIO_VLM_BACKEND_H

#include "modalities/audio/audio_embed_cache.h"
#include "core/audio_vlm_config.h"
#include "formats/model_store.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{

class MetalRuntime;
class HipRuntime;
struct HipRuntimeConfig;

struct AudioVlmClippedLinear {
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
	std::vector<float> weight; /* [out_dim, in_dim] row-major */
	std::vector<float> bias;   /* optional [out_dim] */
	bool has_clip = false;
	float input_min = -std::numeric_limits<float>::infinity();
	float input_max = std::numeric_limits<float>::infinity();
	float output_min = -std::numeric_limits<float>::infinity();
	float output_max = std::numeric_limits<float>::infinity();
};

struct AudioVlmConv2dF32 {
	uint32_t out_ch = 0u;
	uint32_t in_ch = 0u;
	uint32_t kh = 3u;
	uint32_t kw = 3u;
	uint32_t stride = 2u;
	uint32_t pad = 1u;
	std::vector<float> weight; /* canonical [out_ch, in_ch, kh, kw] */
	std::vector<float> bias;   /* optional [out_ch] */
};

struct AudioVlmGemma4LayerWeights {
	std::vector<float> ff1_pre_ln;
	AudioVlmClippedLinear ff1_l1;
	AudioVlmClippedLinear ff1_l2;
	std::vector<float> ff1_post_ln;

	std::vector<float> norm_pre_attn;
	AudioVlmClippedLinear q_proj;
	AudioVlmClippedLinear k_proj;
	AudioVlmClippedLinear v_proj;
	AudioVlmClippedLinear post_proj;
	AudioVlmClippedLinear rel_k_proj;
	std::vector<float> per_dim_scale; /* [head_dim] */
	std::vector<float> norm_post_attn;

	std::vector<float> lconv_pre_ln;
	AudioVlmClippedLinear lconv_start; /* [2*H, H] */
	std::vector<float> lconv_dw_w;     /* [H, conv_kernel_size] */
	std::vector<float> lconv_norm;     /* [H] */
	AudioVlmClippedLinear lconv_end;   /* [H, H] */

	std::vector<float> ff2_pre_ln;
	AudioVlmClippedLinear ff2_l1;
	AudioVlmClippedLinear ff2_l2;
	std::vector<float> ff2_post_ln;

	std::vector<float> norm_out;
};

struct AudioVlmOmniLayerWeights {
	std::vector<float> ln1_w, ln1_b;
	AudioVlmClippedLinear q_proj, k_proj, v_proj, o_proj;
	std::vector<float> ln2_w, ln2_b;
	AudioVlmClippedLinear fc1, fc2;
};

struct AudioVlmHostWeights {
	AudioVlmConfig cfg;

	/* Gemma 4 USM AudioConformer */
	AudioVlmConv2dF32 sub_conv0;
	std::vector<float> sub_norm0;
	AudioVlmConv2dF32 sub_conv1;
	std::vector<float> sub_norm1;
	AudioVlmClippedLinear sub_in_proj;
	std::vector<AudioVlmGemma4LayerWeights> gemma4_layers;
	AudioVlmClippedLinear gemma4_out_proj;   /* [output_proj_dims, hidden_size] */
	AudioVlmClippedLinear gemma4_embed_proj; /* [out_hidden_size, output_proj_dims] */

	/* Qwen2.5-Omni Audio Tower */
	std::vector<float> omni_conv1_w, omni_conv1_b; /* [H, n_mels, 3] */
	std::vector<float> omni_conv2_w, omni_conv2_b; /* [H, H, 3] */
	std::vector<AudioVlmOmniLayerWeights> omni_layers;
	std::vector<float> omni_ln_post_w, omni_ln_post_b;
	AudioVlmClippedLinear omni_proj1;
	AudioVlmClippedLinear omni_proj2;
};

/*
 * Materialize and dequantize canonical `audio_vlm.*` tensors from `store` via
 * ModelStore::materialize_bundle() + dequant_weight_row(). Handles both HF
 * [O, I, KH, KW] / [O, I, K] and MLX [O, KH, KW, I] / [O, K, I] conv layouts.
 */
int audio_vlm_load_host_weights(const ModelStore &store, const AudioVlmConfig &cfg,
                                AudioVlmHostWeights &out, std::string *err = nullptr);

/* Symmetric compute backend for Audio-in-VLM encoders. */
class AudioVlmBackend
{
public:
	virtual ~AudioVlmBackend() = default;

	virtual const char *device_name() const = 0;
	virtual size_t memory_bytes() const = 0;

	virtual int init(const ModelStore &store, const AudioVlmConfig &cfg,
	                 std::string *err = nullptr) = 0;
	virtual void unload() = 0;

	/*
	 * Encode mono FP32 PCM at `cfg.sample_rate` (16 kHz) into
	 * `out.embeddings` (`[out.n_tokens, cfg.out_hidden_size]` FP32).
	 */
	virtual int encode(const float *pcm_16k, size_t n_samples, AudioVlmOutput &out,
	                   std::string *err = nullptr, std::function<void()> on_heartbeat = {}) = 0;
};

std::unique_ptr<AudioVlmBackend> create_cpu_audio_vlm_backend();
std::unique_ptr<AudioVlmBackend> create_metal_audio_vlm_backend(MetalRuntime *shared_rt = nullptr);
std::unique_ptr<AudioVlmBackend>
create_hip_audio_vlm_backend(HipRuntime *shared_rt = nullptr,
                             const HipRuntimeConfig *rt_cfg = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_AUDIO_VLM_BACKEND_H */
