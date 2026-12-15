/*
 * Cinder: engine/audio_vlm_config.h
 *
 * Plain-data Audio-in-VLM configuration, canonical audio_vlm.* tensor naming
 * helpers, and audio span descriptors shared across HF/MLX loaders,
 * DualGpuEngine multimodal prefill, and CPU / Metal 4 / R9700 HIP 7
 * AudioVlmBackend implementations (Gemma 4 USM AudioConformer & Qwen2.5-Omni).
 */
#ifndef CINDER_ENGINE_AUDIO_VLM_CONFIG_H
#define CINDER_ENGINE_AUDIO_VLM_CONFIG_H

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

constexpr size_t kDefaultMaxVlmAudioBytes = 25u * 1024u * 1024u; /* 25 MiB */
constexpr uint32_t kDefaultMaxVlmAudioSec = 30u;
constexpr uint32_t kMaxMaxVlmAudioSec = 120u;
constexpr uint32_t kDefaultMaxVlmAudiosPerReq = 4u;
constexpr size_t kDefaultAudioEmbedCacheMb = 256u;

enum class AudioVlmArch : uint32_t {
	None = 0u,
	Gemma4Conformer = 1u, /* Google Gemma 4 E2B/E4B USM Conformer audio_tower */
	Qwen25Omni = 2u,      /* Qwen2.5-Omni Whisper-style audio_tower + 2-layer MLP */
};

inline const char *audio_vlm_arch_name(AudioVlmArch a)
{
	switch (a) {
	case AudioVlmArch::None:
		return "none";
	case AudioVlmArch::Gemma4Conformer:
		return "gemma4_audio";
	case AudioVlmArch::Qwen25Omni:
		return "qwen25_omni_audio";
	}
	return "unknown";
}

inline bool is_audio_vlm_canonical_name(std::string_view name)
{
	return name.size() > 10u && name.compare(0u, 10u, "audio_vlm.") == 0;
}

struct AudioVlmSpan {
	uint32_t prompt_offset = 0u; /* index in prompt_ids of first audio soft token */
	uint32_t n_tokens = 0u;      /* number of placeholder tokens replaced */
	uint32_t audio_index = 0u;   /* index into GenerateRequest::audios */
	uint64_t content_hash = 0u;  /* collision-free prefix cache hash */
};

struct AudioVlmConfig {
	AudioVlmArch arch = AudioVlmArch::None;

	/* Shared Mel spectrogram frontend */
	uint32_t sample_rate = 16000u;
	uint32_t n_mels = 128u;
	uint32_t n_fft = 512u;
	uint32_t win_length = 320u; /* 20 ms for Gemma 4; 400 (25 ms) for Qwen2.5-Omni */
	uint32_t hop_length = 160u; /* 10 ms */
	float f_min_hz = 125.0f;
	float f_max_hz = 7500.0f;
	uint32_t max_soft_tokens = 750u; /* 30 s * 25 Hz */

	/* Conformer / Transformer dimensions */
	uint32_t hidden_size = 1024u;
	uint32_t intermediate_size = 4096u; /* 4 * hidden_size */
	uint32_t num_hidden_layers = 12u;
	uint32_t num_attention_heads = 8u;
	uint32_t head_dim = 128u;
	uint32_t conv_kernel_size = 5u;
	uint32_t output_proj_dims = 1536u; /* Gemma 4 audio_tower.output_proj out_dim */
	uint32_t out_hidden_size = 1536u;  /* LLM d_model */

	/* Gemma 4 USM Conformer specifics */
	std::array<uint32_t, 2> subsampling_conv_channels = {128u, 32u};
	uint32_t attention_chunk_size = 12u;
	uint32_t attention_context_left = 13u;
	uint32_t attention_context_right = 0u;
	float attention_logit_cap = 50.0f;
	float residual_weight = 0.5f;
	float rms_norm_eps = 1e-6f;
	bool use_clipped_linears = true;

	/* Special multimodal framing token IDs (-1 when unset) */
	int32_t audio_token_id = -1;
	int32_t boa_token_id = -1;
	int32_t eoa_token_id = -1;

	bool enabled() const
	{
		return arch != AudioVlmArch::None;
	}

	/* Compute soft token count produced for `n_mel_frames` 10 ms mel frames. */
	uint32_t compute_soft_token_count(uint32_t n_mel_frames) const
	{
		if (n_mel_frames == 0u)
			return 0u;
		uint32_t t = n_mel_frames;
		if (arch == AudioVlmArch::Gemma4Conformer) {
			/* Two stride-2 pad=1 convs: floor((t + 1) / 2) twice */
			t = (t + 1u) / 2u;
			t = (t + 1u) / 2u;
		} else if (arch == AudioVlmArch::Qwen25Omni) {
			/* Conv1d stride-2 + AvgPool1d stride-2 -> 4x downsample */
			t = (t + 1u) / 2u;
			t = std::max(1u, t / 2u);
		}
		if (max_soft_tokens > 0u && t > max_soft_tokens)
			t = max_soft_tokens;
		return t;
	}

	/* Compute exact soft token count produced for `n_samples` mono PCM samples at sample_rate. */
	uint32_t compute_soft_token_count_for_samples(size_t n_samples) const
	{
		if (n_samples == 0u || hop_length == 0u)
			return 0u;
		uint32_t n_frames = 0u;
		if (arch == AudioVlmArch::Gemma4Conformer) {
			const size_t nf = (n_samples <= win_length)
			                          ? 1u
			                          : ((n_samples - win_length) / hop_length + 1u);
			n_frames = static_cast<uint32_t>(std::min<size_t>(nf, 65536u));
		} else if (arch == AudioVlmArch::Qwen25Omni) {
			const size_t nf =
				std::max<size_t>(4u, (n_samples + hop_length - 1u) / hop_length);
			n_frames = static_cast<uint32_t>(std::min<size_t>(nf, 32768u));
		}
		return compute_soft_token_count(n_frames);
	}

	bool valid() const
	{
		if (arch == AudioVlmArch::None)
			return true;
		if (sample_rate == 0u || n_mels == 0u || n_mels > 512u)
			return false;
		if (n_fft < 2u || (n_fft % 2u) != 0u || win_length == 0u || win_length > n_fft ||
		    hop_length == 0u || hop_length > n_fft)
			return false;
		if (hidden_size == 0u || hidden_size > 16384u || intermediate_size == 0u ||
		    num_hidden_layers == 0u || num_hidden_layers > 64u)
			return false;
		if (num_attention_heads == 0u || head_dim == 0u ||
		    num_attention_heads * head_dim != hidden_size)
			return false;
		if (out_hidden_size == 0u || out_hidden_size > 32768u)
			return false;
		if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f)
			return false;
		if (arch == AudioVlmArch::Gemma4Conformer) {
			if (subsampling_conv_channels[0] == 0u ||
			    subsampling_conv_channels[1] == 0u || conv_kernel_size == 0u ||
			    output_proj_dims == 0u || attention_chunk_size == 0u)
				return false;
			if (!std::isfinite(residual_weight) || residual_weight <= 0.0f)
				return false;
		}
		return true;
	}
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_AUDIO_VLM_CONFIG_H */
