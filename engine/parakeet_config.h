/*
 * Cinder: engine/parakeet_config.h
 *
 * Plain-data NVIDIA Parakeet FastConformer-TDT configuration, NeMo log-Mel
 * parameters, subsampling geometry helpers, and validation contracts shared
 * across HF/MLX config loaders, audio frontend, ParakeetEngine, and backends.
 */
#ifndef CINDER_ENGINE_PARAKEET_CONFIG_H
#define CINDER_ENGINE_PARAKEET_CONFIG_H

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

struct ParakeetMelConfig {
	uint32_t sample_rate = 16000u;
	uint32_t features = 128u;
	uint32_t n_fft = 512u;
	float window_size_sec = 0.025f;
	float window_stride_sec = 0.01f;
	float preemph = 0.97f;
	float log_zero_guard_value = 5.9604645e-8f; /* 2^-24 */
	bool log = true;
	bool normalize_per_feature = true;
	bool periodic_window = false;

	uint32_t win_length() const
	{
		if (!std::isfinite(window_size_sec) || window_size_sec <= 0.0f || sample_rate == 0u)
			return 0u;
		const long v = std::lround(static_cast<double>(window_size_sec) *
		                           static_cast<double>(sample_rate));
		return (v > 0l && v <= static_cast<long>(std::numeric_limits<uint32_t>::max()))
		               ? static_cast<uint32_t>(v)
		               : 0u;
	}

	uint32_t hop_length() const
	{
		if (!std::isfinite(window_stride_sec) || window_stride_sec <= 0.0f ||
		    sample_rate == 0u)
			return 0u;
		const long v = std::lround(static_cast<double>(window_stride_sec) *
		                           static_cast<double>(sample_rate));
		return (v > 0l && v <= static_cast<long>(std::numeric_limits<uint32_t>::max()))
		               ? static_cast<uint32_t>(v)
		               : 0u;
	}

	bool valid() const
	{
		if (sample_rate == 0u || sample_rate > 192000u)
			return false;
		if (features == 0u || features > 512u)
			return false;
		if (n_fft < 2u || (n_fft & (n_fft - 1u)) != 0u || n_fft > 16384u)
			return false;
		const uint32_t wl = win_length();
		const uint32_t hl = hop_length();
		if (wl == 0u || wl > n_fft || hl == 0u || hl > 16384u)
			return false;
		if (!std::isfinite(preemph) || preemph < 0.0f || preemph >= 1.0f)
			return false;
		if (!std::isfinite(log_zero_guard_value) || log_zero_guard_value <= 0.0f)
			return false;
		return true;
	}
};

struct ParakeetConfig {
	ParakeetMelConfig mel;

	/* FastConformer encoder */
	uint32_t feat_in = 128u;
	uint32_t n_layers = 24u;
	uint32_t d_model = 1024u;
	uint32_t n_heads = 8u;
	uint32_t ff_expansion_factor = 4u;
	uint32_t subsampling_factor = 8u;
	uint32_t subsampling_conv_channels = 256u;
	uint32_t conv_kernel_size = 9u;
	uint32_t pos_emb_max_len = 5000u;
	float batch_norm_eps = 1e-5f;
	float layer_norm_eps = 1e-5f;
	bool use_bias = false;
	bool xscaling = false;

	/* RNNT / TDT LSTM prediction network */
	uint32_t vocab_size = 0u;
	int32_t blank_id = 0;
	bool blank_as_pad = true;
	uint32_t pred_hidden = 640u;
	uint32_t pred_rnn_layers = 2u;

	/* Joint network + TDT durations */
	uint32_t num_classes = 0u;
	uint32_t num_extra_outputs = 5u;
	uint32_t joint_hidden = 640u;
	uint32_t joint_encoder_hidden = 1024u;
	uint32_t joint_pred_hidden = 640u;
	std::vector<uint32_t> durations = {0u, 1u, 2u, 3u, 4u};
	std::vector<std::string> vocabulary;

	uint32_t head_dim() const
	{
		return n_heads > 0u ? (d_model / n_heads) : 0u;
	}

	uint32_t d_ff() const
	{
		return d_model * ff_expansion_factor;
	}

	uint32_t subsampling_stages() const
	{
		if (subsampling_factor < 2u ||
		    (subsampling_factor & (subsampling_factor - 1u)) != 0u)
			return 0u;
		uint32_t stages = 0u;
		uint32_t f = subsampling_factor;
		while (f > 1u) {
			f >>= 1u;
			++stages;
		}
		return stages;
	}

	/*
	 * Output time/frequency count after `dw_striding` Conv2d subsampling
	 * (`stages` stride-2 3x3 pad-1 convolutions: T_out = floor((T_in + 1) / 2) per stage).
	 */
	uint32_t subsampled_frames(uint32_t mel_frames) const
	{
		const uint32_t stages = subsampling_stages();
		if (stages == 0u || mel_frames == 0u)
			return 0u;
		uint32_t t = mel_frames;
		for (uint32_t s = 0u; s < stages; ++s)
			t = (t + 1u) / 2u;
		return t;
	}

	uint32_t subsampled_freq() const
	{
		return subsampled_frames(feat_in);
	}

	uint32_t pre_encode_out_in_dim() const
	{
		const uint64_t v = static_cast<uint64_t>(subsampling_conv_channels) *
		                   static_cast<uint64_t>(subsampled_freq());
		return (v <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		               ? static_cast<uint32_t>(v)
		               : 0u;
	}

	double frame_duration_sec() const
	{
		const uint32_t hl = mel.hop_length();
		if (mel.sample_rate == 0u || hl == 0u || subsampling_factor == 0u)
			return 0.0;
		return (static_cast<double>(hl) / static_cast<double>(mel.sample_rate)) *
		       static_cast<double>(subsampling_factor);
	}

	uint32_t joint_out_dim() const
	{
		const uint64_t total = static_cast<uint64_t>(vocab_size) + 1ull +
		                       static_cast<uint64_t>(durations.size());
		return (total <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		               ? static_cast<uint32_t>(total)
		               : 0u;
	}

	bool valid() const
	{
		if (!mel.valid())
			return false;
		if (feat_in == 0u || feat_in != mel.features)
			return false;
		if (n_layers == 0u || n_layers > 256u)
			return false;
		if (d_model == 0u || d_model > 16384u)
			return false;
		if (n_heads == 0u || (d_model % n_heads) != 0u || (head_dim() % 2u) != 0u)
			return false;
		if (ff_expansion_factor == 0u || ff_expansion_factor > 16u)
			return false;
		if (subsampling_factor != 8u)
			return false;
		if (subsampling_conv_channels == 0u || subsampling_conv_channels > 4096u)
			return false;
		if (subsampled_freq() == 0u || pre_encode_out_in_dim() == 0u)
			return false;
		if (conv_kernel_size == 0u || (conv_kernel_size % 2u) != 1u ||
		    conv_kernel_size > 127u)
			return false;
		if (pos_emb_max_len == 0u || pos_emb_max_len > 65536u)
			return false;
		if (!std::isfinite(batch_norm_eps) || batch_norm_eps <= 0.0f)
			return false;
		if (!std::isfinite(layer_norm_eps) || layer_norm_eps <= 0.0f)
			return false;
		if (vocab_size == 0u || vocab_size > 1000000u)
			return false;
		if (num_classes != 0u && num_classes != vocab_size)
			return false;
		if (blank_id < 0 || static_cast<uint32_t>(blank_id) != vocab_size)
			return false;
		if (pred_hidden == 0u || pred_hidden > 8192u)
			return false;
		if (pred_rnn_layers == 0u || pred_rnn_layers > 16u)
			return false;
		if (joint_hidden == 0u || joint_hidden > 8192u)
			return false;
		if (joint_encoder_hidden != d_model || joint_pred_hidden != pred_hidden)
			return false;
		if (durations.empty() || durations.size() > 64u)
			return false;
		if (num_extra_outputs != durations.size())
			return false;
		if (!vocabulary.empty() && vocabulary.size() != vocab_size)
			return false;
		return true;
	}
};

/* True if `name` is a Parakeet encoder/decoder/joint tensor name. */
inline bool parakeet_is_canonical_tensor(std::string_view name)
{
	return (name.size() > 8u && name.substr(0u, 8u) == "encoder.") ||
	       (name.size() > 8u && name.substr(0u, 8u) == "decoder.") ||
	       (name.size() > 6u && name.substr(0u, 6u) == "joint.");
}

} /* namespace cinder */

#endif /* CINDER_ENGINE_PARAKEET_CONFIG_H */
