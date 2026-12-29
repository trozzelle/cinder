/*
 * Cinder: engine/snac_decoder_backend.h
 *
 * Symmetric SNAC 24 kHz neural audio codec decoder interface and model discovery
 * shared across CPU, Metal 4, and R9700 HIP 7 backends.
 */
#ifndef CINDER_ENGINE_SNAC_DECODER_BACKEND_H
#define CINDER_ENGINE_SNAC_DECODER_BACKEND_H

#include "modalities/tts/core/tts_backend.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{

class MetalRuntime;
class HipRuntime;
struct HipRuntimeConfig;

struct SnacConfig {
	uint32_t sampling_rate = 24000u;
	uint32_t encoder_dim = 48u;
	uint32_t decoder_dim = 1024u;
	uint32_t codebook_size = 4096u;
	uint32_t codebook_dim = 8u;
	std::array<uint32_t, 4> decoder_rates = {8u, 8u, 4u, 2u};
	std::array<uint32_t, 3> vq_strides = {4u, 2u, 1u};
	bool noise = true;
	bool depthwise = true;
	uint32_t latent_dim_override = 0u;

	uint32_t latent_dim() const
	{
		if (latent_dim_override > 0u)
			return latent_dim_override;
		return encoder_dim * 16u; /* 48 * 2^4 = 768 */
	}

	uint32_t decoder_hop() const
	{
		return decoder_rates[0] * decoder_rates[1] * decoder_rates[2] * decoder_rates[3];
	}

	uint32_t samples_per_frame() const
	{
		return decoder_hop() * vq_strides[0];
	}

	bool valid() const
	{
		if (sampling_rate == 0u || encoder_dim == 0u || decoder_dim < 16u ||
		    (decoder_dim % 16u) != 0u || codebook_size == 0u || codebook_dim == 0u)
			return false;
		for (uint32_t r : decoder_rates) {
			if (r == 0u || (r % 2u) != 0u)
				return false;
		}
		return vq_strides[0] == 4u && vq_strides[1] == 2u && vq_strides[2] == 1u;
	}
};

struct SnacResUnitWeights {
	std::vector<float> act1_alpha;
	TtsConv1dF32 conv1; /* depthwise k=7, dilation d */
	std::vector<float> act2_alpha;
	TtsConv1dF32 conv2; /* pointwise k=1 */
	uint32_t dilation = 1u;
};

struct SnacDecoderBlockWeights {
	std::vector<float> snake_alpha;
	TtsConvTranspose1dF32 conv_t;
	TtsConv1dF32 noise_linear;
	SnacResUnitWeights res[3];
	uint32_t stride = 1u;
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
};

struct SnacHostWeights {
	std::array<std::vector<float>, 3> codebooks;
	std::array<TtsConv1dF32, 3> out_proj;
	TtsConv1dF32 stem_conv0;
	TtsConv1dF32 stem_conv1;
	std::array<SnacDecoderBlockWeights, 4> blocks;
	std::vector<float> head_alpha;
	TtsConv1dF32 head_conv;
};

/*
 * Load SNAC 24 kHz config.json (if present beside `model_path`) and safetensors
 * checkpoint into canonical FP32 host tensors, folding weight_norm and
 * normalizing MLX [O,K,I] / PyTorch [O,I,K] conv layouts.
 */
int snac_load_host_weights(const std::string &model_path, SnacConfig &cfg, SnacHostWeights &out,
                           std::string *err = nullptr);

class SnacDecoderBackend
{
public:
	virtual ~SnacDecoderBackend() = default;

	virtual const char *name() const = 0;
	virtual bool is_ready() const = 0;
	virtual size_t memory_bytes() const = 0;
	virtual const SnacConfig &config() const = 0;
	virtual uint32_t output_sample_rate() const = 0;
	virtual uint32_t samples_per_frame() const = 0;

	/* Load SNAC 24 kHz weights from `model_path` (directory containing model.safetensors or .safetensors file). */
	virtual int init(const std::string &model_path, std::string *err = nullptr) = 0;
	virtual void unload() = 0;

	/*
	 * Decode `n_frames * 7` raw SNAC codebook indices (each in `[0, codebook_size)`)
	 * into `n_frames * samples_per_frame()` mono FP32 samples in `[-1, 1]`.
	 */
	virtual int decode_frames(const int32_t *frames_7, uint32_t n_frames,
	                          std::vector<float> &out_pcm_24k, bool zero_noise = false,
	                          uint64_t noise_seed = 0u, std::string *err = nullptr) = 0;
};

/*
 * Resolve SNAC 24 kHz weights path using order:
 *   1) explicit_path (--snac-model)
 *   2) <orpheus_model_dir>/snac_24khz/
 *   3) <orpheus_model_dir>/snac.safetensors
 *   4) local cache (~/.cache/cinder/models/mlx-community--snac_24khz, HF hub cache)
 */
int snac_resolve_model_path(const std::string &explicit_path, const std::string &orpheus_model_dir,
                            std::string &out_path, std::string *err = nullptr);

std::unique_ptr<SnacDecoderBackend> create_cpu_snac_decoder_backend();
std::unique_ptr<SnacDecoderBackend>
create_metal_snac_decoder_backend(MetalRuntime *shared_rt = nullptr);
std::unique_ptr<SnacDecoderBackend>
create_hip_snac_decoder_backend(HipRuntime *shared_rt = nullptr,
                                const HipRuntimeConfig *rt_cfg = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_SNAC_DECODER_BACKEND_H */
