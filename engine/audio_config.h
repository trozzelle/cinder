/*
 * Cinder: engine/audio_config.h
 *
 * Plain-data Whisper Speech-to-Text configuration, limits, and canonical
 * whisper.* tensor naming contracts shared across HF/MLX loaders, Mel
 * frontend, WhisperEngine decoder, and CPU / Metal 4 / R9700 HIP 7 backends.
 */
#ifndef CINDER_ENGINE_AUDIO_CONFIG_H
#define CINDER_ENGINE_AUDIO_CONFIG_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cinder
{

class Tokenizer;

/* OpenAI-compatible audio upload defaults and safety bounds. */
constexpr uint64_t kDefaultMaxAudioBytes = 25ull * 1024ull * 1024ull; /* 25 MiB */
constexpr uint64_t kMinMaxAudioBytes = 1ull * 1024ull * 1024ull;      /* 1 MiB */
constexpr uint64_t kMaxMaxAudioBytes = 256ull * 1024ull * 1024ull;    /* 256 MiB */
constexpr uint32_t kDefaultMaxAudioSec = 7200u;                       /* 2 hours */
constexpr uint32_t kMaxAudioSec = 28800u;                             /* 8 hours */

struct WhisperConfig {
	uint32_t num_mel_bins = 80u;           /* 80 (v1/v2) or 128 (v3 / large-v3-turbo) */
	uint32_t max_source_positions = 1500u; /* 30 s -> 3000 mel frames -> stride-2 -> 1500 */
	uint32_t max_target_positions = 448u;
	uint32_t d_model = 0u;
	uint32_t encoder_layers = 0u;
	uint32_t encoder_attention_heads = 0u;
	uint32_t encoder_ffn_dim = 0u;
	uint32_t decoder_layers = 0u;
	uint32_t decoder_attention_heads = 0u;
	uint32_t decoder_ffn_dim = 0u;
	uint32_t vocab_size = 0u;

	uint32_t sample_rate = 16000u;
	uint32_t n_fft = 400u;
	uint32_t hop_length = 160u;
	uint32_t chunk_length_sec = 30u;
	float layer_norm_eps = 1e-5f;
	bool is_multilingual = true;
	bool tied_embeddings = true;

	int32_t bos_token_id = 50257;
	int32_t eos_token_id = 50257;
	int32_t decoder_start_token_id = 50258; /* <|startoftranscript|> */
	int32_t pad_token_id = 50257;
	int32_t translate_token_id = -1;       /* <|translate|> */
	int32_t transcribe_token_id = -1;      /* <|transcribe|> */
	int32_t startofprev_token_id = -1;     /* <|startofprev|> */
	int32_t startoflm_token_id = -1;       /* <|startoflm|> */
	int32_t no_speech_token_id = -1;       /* <|nospeech|> or <|nocaptions|> */
	int32_t no_timestamps_token_id = -1;   /* <|notimestamps|> */
	int32_t timestamp_begin_id = -1;       /* <|0.00|> */
	uint32_t num_timestamp_tokens = 1501u; /* 0.00 .. 30.00 in 0.02 s increments */

	std::vector<int32_t> suppress_tokens;
	std::vector<int32_t> begin_suppress_tokens;
	std::unordered_map<std::string, int32_t> lang_to_id;

	uint32_t mel_frames_per_chunk() const
	{
		if (hop_length == 0u)
			return 0u;
		const uint64_t samples = static_cast<uint64_t>(sample_rate) *
		                         static_cast<uint64_t>(chunk_length_sec);
		const uint64_t frames = samples / static_cast<uint64_t>(hop_length);
		return frames > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())
			       ? 0u
			       : static_cast<uint32_t>(frames);
	}

	uint32_t encoder_head_dim() const
	{
		return encoder_attention_heads > 0u ? (d_model / encoder_attention_heads) : 0u;
	}

	uint32_t decoder_head_dim() const
	{
		return decoder_attention_heads > 0u ? (d_model / decoder_attention_heads) : 0u;
	}

	bool valid() const
	{
		if (num_mel_bins == 0u || num_mel_bins > 256u)
			return false;
		if (max_source_positions == 0u || max_source_positions > 8192u)
			return false;
		if (max_target_positions < 8u || max_target_positions > 4096u)
			return false;
		if (d_model == 0u || d_model > 8192u)
			return false;
		if (encoder_layers == 0u || encoder_layers > 256u || decoder_layers == 0u ||
		    decoder_layers > 256u)
			return false;
		if (encoder_attention_heads == 0u || (d_model % encoder_attention_heads) != 0u ||
		    decoder_attention_heads == 0u || (d_model % decoder_attention_heads) != 0u)
			return false;
		if (encoder_ffn_dim == 0u || encoder_ffn_dim > 65536u || decoder_ffn_dim == 0u ||
		    decoder_ffn_dim > 65536u)
			return false;
		if (vocab_size == 0u || vocab_size > 1000000u)
			return false;
		if (sample_rate == 0u || n_fft < 2u || (n_fft % 2u) != 0u || hop_length == 0u ||
		    chunk_length_sec == 0u)
			return false;
		if (!std::isfinite(layer_norm_eps) || layer_norm_eps <= 0.0f)
			return false;
		const uint32_t mel_frames = mel_frames_per_chunk();
		if (mel_frames == 0u)
			return false;
		const uint64_t enc_frames =
			(static_cast<uint64_t>(mel_frames) + 2ull - 3ull) / 2ull + 1ull;
		if (enc_frames > static_cast<uint64_t>(max_source_positions))
			return false;
		return true;
	}
};

/* True if `name` is a canonical `whisper.*` tensor name. */
inline bool whisper_is_canonical_tensor(std::string_view name)
{
	return name.size() > 8u && name.substr(0u, 8u) == "whisper.";
}

/* Populate any missing special token IDs and language map entries from `tok`. */
void whisper_resolve_tokenizer_ids(const Tokenizer &tok, WhisperConfig &cfg);

/* Normalize an ISO-639-1 code or English language name (e.g. "English" -> "en"); empty if unknown. */
std::string whisper_normalize_language(std::string_view raw);

} /* namespace cinder */

#endif /* CINDER_ENGINE_AUDIO_CONFIG_H */
