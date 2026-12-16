/*
 * Cinder: engine/tts_config.h
 *
 * Plain-data Qwen3-TTS 12 Hz configuration, voice/language resolution helpers,
 * safety bounds, and audio format contracts shared across HF/MLX loaders,
 * Qwen3TtsEngine, WSOLA time-stretch, audio encoders, and CPU / Metal 4 /
 * R9700 HIP 7 backends.
 */
#ifndef CINDER_ENGINE_TTS_CONFIG_H
#define CINDER_ENGINE_TTS_CONFIG_H

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cinder
{

/* OpenAI-compatible TTS safety defaults and bounds. */
constexpr uint32_t kDefaultMaxTtsChars = 4096u;
constexpr uint32_t kMinMaxTtsChars = 64u;
constexpr uint32_t kMaxMaxTtsChars = 32768u;
constexpr uint32_t kDefaultMaxTtsSec = 300u; /* 5 minutes */
constexpr uint32_t kMinMaxTtsSec = 1u;
constexpr uint32_t kMaxMaxTtsSec = 1800u; /* 30 minutes */
constexpr float kMinTtsSpeed = 0.25f;
constexpr float kMaxTtsSpeed = 4.0f;
constexpr size_t kDefaultMaxRefAudioBytes = 16u * 1024u * 1024u; /* 16 MiB */
constexpr uint32_t kDefaultMaxRefAudioSec = 30u;
constexpr uint32_t kMaxMaxRefAudioSec = 120u;
constexpr float kMinRefAudioSec = 0.5f;
constexpr size_t kDefaultTtsVoiceCacheMb = 64u;

enum class Qwen3TtsMode : uint8_t {
	CustomVoice = 0,
	VoiceDesign = 1,
	Base = 2,
};

inline const char *qwen3_tts_mode_name(Qwen3TtsMode m)
{
	switch (m) {
	case Qwen3TtsMode::CustomVoice:
		return "custom_voice";
	case Qwen3TtsMode::VoiceDesign:
		return "voice_design";
	case Qwen3TtsMode::Base:
		return "base";
	}
	return "custom_voice";
}

inline std::string tts_ascii_lower(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (unsigned char c : s) {
		if (c >= 'A' && c <= 'Z')
			out.push_back(static_cast<char>(c - 'A' + 'a'));
		else
			out.push_back(static_cast<char>(c));
	}
	return out;
}

inline std::string_view tts_trim_sv(std::string_view s)
{
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
		s.remove_prefix(1u);
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
		s.remove_suffix(1u);
	return s;
}

/* Map standard OpenAI TTS voice names to Qwen3-TTS CustomVoice built-in speakers. */
inline std::string_view qwen3_tts_openai_voice_alias(std::string_view lower_voice)
{
	if (lower_voice == "alloy")
		return "vivian";
	if (lower_voice == "echo")
		return "ryan";
	if (lower_voice == "fable")
		return "serena";
	if (lower_voice == "onyx")
		return "uncle_fu";
	if (lower_voice == "nova")
		return "aiden";
	if (lower_voice == "shimmer")
		return "ono_anna";
	if (lower_voice == "ash")
		return "dylan";
	if (lower_voice == "coral")
		return "sohee";
	if (lower_voice == "sage")
		return "eric";
	if (lower_voice == "ballad")
		return "serena";
	if (lower_voice == "verse")
		return "ryan";
	return {};
}

/* Map ISO-639-1 / common names to Qwen3-TTS codec_language_id keys. */
inline std::string qwen3_tts_canonical_language_key(std::string_view raw)
{
	const std::string lc = tts_ascii_lower(tts_trim_sv(raw));
	if (lc.empty() || lc == "auto")
		return "auto";
	if (lc == "en" || lc == "en-us" || lc == "en-gb")
		return "english";
	if (lc == "zh" || lc == "zh-cn" || lc == "zh-hans" || lc == "zh-tw" || lc == "mandarin")
		return "chinese";
	if (lc == "ja" || lc == "jp")
		return "japanese";
	if (lc == "ko" || lc == "kr")
		return "korean";
	if (lc == "de")
		return "german";
	if (lc == "fr")
		return "french";
	if (lc == "es")
		return "spanish";
	if (lc == "it")
		return "italian";
	if (lc == "pt" || lc == "pt-br")
		return "portuguese";
	if (lc == "ru")
		return "russian";
	return lc;
}

struct Qwen3TtsConfig {
	Qwen3TtsMode mode = Qwen3TtsMode::CustomVoice;
	std::string model_size; /* "0b6" or "1b7" */

	/* Talker (28-layer Qwen3 backbone) */
	uint32_t hidden_size = 1024u;
	uint32_t text_hidden_size = 2048u;
	uint32_t intermediate_size = 3072u;
	uint32_t num_hidden_layers = 28u;
	uint32_t num_attention_heads = 16u;
	uint32_t num_key_value_heads = 8u;
	uint32_t head_dim = 128u;
	uint32_t vocab_size = 3072u;
	uint32_t text_vocab_size = 151936u;
	uint32_t max_position_embeddings = 32768u;
	float rms_norm_eps = 1e-6f;
	float rope_theta = 1000000.0f;
	bool mrope_interleaved = true;
	std::array<uint32_t, 3> mrope_section = {24u, 20u, 20u};

	/* CodePredictor (5-layer Qwen3 acoustic codebook predictor) */
	uint32_t cp_hidden_size = 1024u;
	uint32_t cp_intermediate_size = 3072u;
	uint32_t cp_num_hidden_layers = 5u;
	uint32_t cp_num_attention_heads = 16u;
	uint32_t cp_num_key_value_heads = 8u;
	uint32_t cp_head_dim = 128u;
	uint32_t cp_vocab_size = 2048u;
	uint32_t num_code_groups = 16u;
	float cp_rms_norm_eps = 1e-6f;
	float cp_rope_theta = 1000000.0f;
	bool has_small_to_mtp_projection =
		false; /* true on 1.7B where hidden_size != cp_hidden_size */

	/* Text special token IDs */
	int32_t im_start_token_id = 151644;
	int32_t im_end_token_id = 151645;
	int32_t assistant_token_id = 77091;
	int32_t tts_bos_token_id = 151672;
	int32_t tts_eos_token_id = 151673;
	int32_t tts_pad_token_id = 151671;

	/* Codec special token IDs */
	int32_t codec_pad_id = 2148;
	int32_t codec_bos_id = 2149;
	int32_t codec_eos_token_id = 2150;
	int32_t codec_think_id = 2154;
	int32_t codec_nothink_id = 2155;
	int32_t codec_think_bos_id = 2156;
	int32_t codec_think_eos_id = 2157;

	/* Speaker & language tables from talker_config */
	std::unordered_map<std::string, int32_t> spk_id;
	std::unordered_map<std::string, std::string> spk_is_dialect;
	std::unordered_map<std::string, int32_t> codec_language_id;

	/* Generation defaults from generation_config.json */
	float default_temperature = 0.9f;
	float default_top_p = 1.0f;
	int32_t default_top_k = 50;
	float default_repetition_penalty = 1.05f;
	float subtalker_temperature = 0.9f;
	float subtalker_top_p = 1.0f;
	int32_t subtalker_top_k = 50;
	uint32_t default_max_new_tokens = 8192u;

	/* Speech Tokenizer 12 Hz Decoder (speech_tokenizer/config.json) */
	uint32_t output_sample_rate = 24000u;
	uint32_t decode_upsample_rate = 1920u;
	uint32_t dec_codebook_dim = 512u;
	uint32_t dec_codebook_size = 2048u;
	uint32_t dec_latent_dim = 1024u;
	uint32_t dec_decoder_dim = 1536u;
	uint32_t dec_hidden_size = 512u;
	uint32_t dec_intermediate_size = 1024u;
	uint32_t dec_num_hidden_layers = 8u;
	uint32_t dec_num_attention_heads = 16u;
	uint32_t dec_num_key_value_heads = 16u;
	uint32_t dec_head_dim = 64u;
	uint32_t dec_sliding_window = 72u;
	float dec_rms_norm_eps = 1e-5f;
	float dec_rope_theta = 10000.0f;
	std::vector<uint32_t> dec_upsampling_ratios = {2u, 2u};
	std::vector<uint32_t> dec_upsample_rates = {8u, 5u, 4u, 3u};
	std::string speech_tokenizer_dir;

	/* ECAPA-TDNN Speaker Encoder (Base checkpoints; config.json speaker_encoder_config) */
	uint32_t spk_enc_dim = 0u; /* 0 = inherit hidden_size (1024 for 0.6B, 2048 for 1.7B) */
	uint32_t spk_sample_rate = 24000u;
	uint32_t spk_mel_dim = 128u;
	uint32_t spk_n_fft = 1024u;
	uint32_t spk_hop_length = 256u;
	uint32_t spk_win_length = 1024u;
	float spk_fmin = 0.0f;
	float spk_fmax = 12000.0f;
	std::array<uint32_t, 5> spk_channels = {512u, 512u, 512u, 512u, 1536u};
	std::array<uint32_t, 5> spk_kernel_sizes = {5u, 3u, 3u, 3u, 1u};
	std::array<uint32_t, 5> spk_dilations = {1u, 2u, 3u, 4u, 1u};
	uint32_t spk_attention_channels = 128u;
	uint32_t spk_res2net_scale = 8u;
	uint32_t spk_se_channels = 128u;

	/* Speech Tokenizer 12 Hz Encoder (speech_tokenizer/config.json encoder_config) */
	uint32_t enc_input_sample_rate = 24000u;
	uint32_t encode_downsample_rate = 1920u;
	uint32_t enc_valid_num_quantizers = 16u;
	uint32_t enc_num_semantic_quantizers = 1u;
	uint32_t enc_codebook_size = 2048u;
	uint32_t enc_codebook_dim = 256u;
	uint32_t enc_hidden_size = 512u;
	uint32_t enc_intermediate_size = 2048u;
	uint32_t enc_num_hidden_layers = 8u;
	uint32_t enc_num_attention_heads = 8u;
	uint32_t enc_num_key_value_heads = 8u;
	uint32_t enc_head_dim = 64u;
	uint32_t enc_num_filters = 64u;
	uint32_t enc_compress = 2u;
	uint32_t enc_kernel_size = 7u;
	uint32_t enc_last_kernel_size = 3u;
	uint32_t enc_residual_kernel_size = 3u;
	uint32_t enc_sliding_window = 250u;
	float enc_norm_eps = 1e-5f;
	float enc_rope_theta = 10000.0f;
	std::vector<uint32_t> enc_upsampling_ratios = {8u, 6u, 5u, 4u};

	uint32_t resolved_spk_enc_dim() const
	{
		return spk_enc_dim != 0u ? spk_enc_dim : hidden_size;
	}

	uint32_t resolved_enc_downsample_stride() const
	{
		uint64_t seanet_prod = 1ull;
		for (uint32_t r : enc_upsampling_ratios) {
			if (r == 0u)
				return 1u;
			seanet_prod *= static_cast<uint64_t>(r);
		}
		if (seanet_prod == 0ull || encode_downsample_rate <= seanet_prod)
			return 1u;
		if ((encode_downsample_rate % seanet_prod) != 0ull)
			return 0u;
		return static_cast<uint32_t>(encode_downsample_rate / seanet_prod);
	}

	bool is_custom_voice() const
	{
		return mode == Qwen3TtsMode::CustomVoice;
	}
	bool is_voice_design() const
	{
		return mode == Qwen3TtsMode::VoiceDesign;
	}
	bool is_base() const
	{
		return mode == Qwen3TtsMode::Base;
	}

	double frame_rate_hz() const
	{
		if (decode_upsample_rate == 0u)
			return 12.5;
		return static_cast<double>(output_sample_rate) /
		       static_cast<double>(decode_upsample_rate);
	}

	/* Returns sorted native speaker names from spk_id. */
	std::vector<std::string> supported_voices() const
	{
		std::vector<std::string> out;
		out.reserve(spk_id.size());
		for (const auto &kv : spk_id)
			out.push_back(kv.first);
		std::sort(out.begin(), out.end());
		return out;
	}

	/*
	 * Resolve `voice` (native spk_id or OpenAI voice alias) on CustomVoice checkpoints.
	 * Empty `voice` picks "vivian" if present, else the lexicographically first speaker.
	 * Returns -1 if unknown or if spk_id is empty.
	 */
	int32_t resolve_speaker_id(std::string_view voice,
	                           std::string *resolved_name = nullptr) const
	{
		if (spk_id.empty())
			return -1;
		const std::string lc = tts_ascii_lower(tts_trim_sv(voice));
		if (lc.empty()) {
			auto it = spk_id.find("vivian");
			if (it != spk_id.end()) {
				if (resolved_name)
					*resolved_name = it->first;
				return it->second;
			}
			const auto voices = supported_voices();
			if (resolved_name)
				*resolved_name = voices.front();
			return spk_id.at(voices.front());
		}
		auto it = spk_id.find(lc);
		if (it != spk_id.end()) {
			if (resolved_name)
				*resolved_name = it->first;
			return it->second;
		}
		const std::string_view alias = qwen3_tts_openai_voice_alias(lc);
		if (!alias.empty()) {
			auto ait = spk_id.find(std::string(alias));
			if (ait != spk_id.end()) {
				if (resolved_name)
					*resolved_name = ait->first;
				return ait->second;
			}
		}
		return -1;
	}

	/*
	 * Resolve language string to codec_language_id key ("auto" -> "", unknown -> empty with
	 * out_valid = false).
	 */
	int32_t resolve_language_id(std::string_view raw, bool &out_valid,
	                            std::string *resolved_name = nullptr) const
	{
		const std::string key = qwen3_tts_canonical_language_key(raw);
		if (key == "auto") {
			out_valid = true;
			if (resolved_name)
				*resolved_name = "auto";
			return -1;
		}
		auto it = codec_language_id.find(key);
		if (it != codec_language_id.end()) {
			out_valid = true;
			if (resolved_name)
				*resolved_name = it->first;
			return it->second;
		}
		out_valid = false;
		return -1;
	}

	bool valid() const
	{
		if (hidden_size == 0u || hidden_size > 16384u || text_hidden_size == 0u ||
		    text_hidden_size > 16384u)
			return false;
		if (intermediate_size == 0u || intermediate_size > 65536u)
			return false;
		if (num_hidden_layers == 0u || num_hidden_layers > 256u)
			return false;
		if (num_attention_heads == 0u || num_key_value_heads == 0u ||
		    (num_attention_heads % num_key_value_heads) != 0u)
			return false;
		if (head_dim == 0u || (head_dim % 2u) != 0u || head_dim > 512u)
			return false;
		if (vocab_size <= 1024u || vocab_size > 1000000u || text_vocab_size == 0u ||
		    text_vocab_size > 1000000u)
			return false;
		if (max_position_embeddings < 16u || max_position_embeddings > 1048576u)
			return false;
		if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f ||
		    !std::isfinite(rope_theta) || rope_theta <= 0.0f)
			return false;
		if (cp_hidden_size == 0u || cp_hidden_size > 16384u || cp_intermediate_size == 0u ||
		    cp_intermediate_size > 65536u)
			return false;
		if (cp_num_hidden_layers == 0u || cp_num_hidden_layers > 64u)
			return false;
		if (cp_num_attention_heads == 0u || cp_num_key_value_heads == 0u ||
		    (cp_num_attention_heads % cp_num_key_value_heads) != 0u)
			return false;
		if (cp_head_dim == 0u || (cp_head_dim % 2u) != 0u || cp_head_dim > 512u)
			return false;
		if (cp_vocab_size == 0u || cp_vocab_size > 65536u || num_code_groups < 2u ||
		    num_code_groups > 64u)
			return false;
		if (!std::isfinite(cp_rms_norm_eps) || cp_rms_norm_eps <= 0.0f ||
		    !std::isfinite(cp_rope_theta) || cp_rope_theta <= 0.0f)
			return false;
		if (codec_eos_token_id < 0 ||
		    static_cast<uint32_t>(codec_eos_token_id) >= vocab_size)
			return false;
		if (codec_bos_id < 0 || static_cast<uint32_t>(codec_bos_id) >= vocab_size ||
		    codec_pad_id < 0 || static_cast<uint32_t>(codec_pad_id) >= vocab_size)
			return false;
		if (tts_bos_token_id < 0 ||
		    static_cast<uint32_t>(tts_bos_token_id) >= text_vocab_size ||
		    tts_eos_token_id < 0 ||
		    static_cast<uint32_t>(tts_eos_token_id) >= text_vocab_size ||
		    tts_pad_token_id < 0 ||
		    static_cast<uint32_t>(tts_pad_token_id) >= text_vocab_size)
			return false;
		/* Speech tokenizer decoder validation */
		if (output_sample_rate == 0u || decode_upsample_rate == 0u)
			return false;
		if (dec_codebook_dim == 0u || (dec_codebook_dim % 2u) != 0u ||
		    dec_codebook_size == 0u || dec_latent_dim == 0u || dec_decoder_dim == 0u)
			return false;
		if (dec_hidden_size == 0u || dec_intermediate_size == 0u ||
		    dec_num_hidden_layers == 0u || dec_num_hidden_layers > 64u)
			return false;
		if (dec_num_attention_heads == 0u || dec_num_key_value_heads == 0u ||
		    (dec_num_attention_heads % dec_num_key_value_heads) != 0u)
			return false;
		if (dec_head_dim == 0u || (dec_head_dim % 2u) != 0u || dec_head_dim > 512u ||
		    dec_sliding_window == 0u)
			return false;
		if (!std::isfinite(dec_rms_norm_eps) || dec_rms_norm_eps <= 0.0f ||
		    !std::isfinite(dec_rope_theta) || dec_rope_theta <= 0.0f)
			return false;
		if (dec_upsample_rates.empty() || dec_upsample_rates.size() > 8u ||
		    dec_upsampling_ratios.size() > 8u)
			return false;
		const uint32_t div_pow = 1u << dec_upsample_rates.size();
		if (dec_decoder_dim < div_pow || (dec_decoder_dim % div_pow) != 0u)
			return false;
		uint64_t prod = 1ull;
		for (uint32_t r : dec_upsampling_ratios) {
			if (r == 0u || r > 64u)
				return false;
			prod *= static_cast<uint64_t>(r);
		}
		for (uint32_t r : dec_upsample_rates) {
			if (r == 0u || r > 64u)
				return false;
			prod *= static_cast<uint64_t>(r);
		}
		if (prod != static_cast<uint64_t>(decode_upsample_rate))
			return false;
		/* Speaker encoder & speech tokenizer encoder validation (required on Base) */
		if (is_base()) {
			const uint32_t edim = resolved_spk_enc_dim();
			if (edim != hidden_size)
				return false;
			if (spk_sample_rate == 0u || spk_mel_dim == 0u || spk_mel_dim > 512u)
				return false;
			if (spk_n_fft < 2u || spk_n_fft > 16384u || (spk_n_fft % 2u) != 0u ||
			    spk_hop_length == 0u || spk_hop_length > spk_n_fft ||
			    spk_win_length == 0u || spk_win_length > spk_n_fft)
				return false;
			if (!std::isfinite(spk_fmin) || !std::isfinite(spk_fmax) ||
			    spk_fmin < 0.0f || spk_fmax <= spk_fmin ||
			    spk_fmax > static_cast<float>(spk_sample_rate) * 0.5f + 1e-3f)
				return false;
			if (spk_res2net_scale < 2u || spk_res2net_scale > 32u ||
			    spk_attention_channels == 0u || spk_se_channels == 0u)
				return false;
			for (size_t i = 0u; i < 5u; ++i) {
				if (spk_channels[i] == 0u || spk_kernel_sizes[i] == 0u ||
				    (spk_kernel_sizes[i] % 2u) == 0u || spk_dilations[i] == 0u)
					return false;
			}
			for (size_t i = 1u; i <= 3u; ++i) {
				if ((spk_channels[i] % spk_res2net_scale) != 0u)
					return false;
			}
			if (spk_channels[4] != spk_channels[1] + spk_channels[2] + spk_channels[3])
				return false;
			if (enc_input_sample_rate == 0u || encode_downsample_rate == 0u ||
			    enc_valid_num_quantizers < num_code_groups ||
			    enc_num_semantic_quantizers != 1u || enc_codebook_size == 0u ||
			    enc_codebook_dim == 0u || enc_hidden_size == 0u ||
			    enc_intermediate_size == 0u || enc_num_hidden_layers == 0u ||
			    enc_num_hidden_layers > 64u || enc_num_attention_heads == 0u ||
			    enc_num_key_value_heads == 0u ||
			    (enc_num_attention_heads % enc_num_key_value_heads) != 0u ||
			    enc_head_dim == 0u || (enc_head_dim % 2u) != 0u ||
			    enc_num_filters == 0u || enc_compress == 0u ||
			    (enc_num_filters % enc_compress) != 0u || enc_kernel_size == 0u ||
			    enc_last_kernel_size == 0u || enc_residual_kernel_size == 0u ||
			    enc_sliding_window == 0u || enc_upsampling_ratios.empty() ||
			    enc_upsampling_ratios.size() > 8u)
				return false;
			if (!std::isfinite(enc_norm_eps) || enc_norm_eps <= 0.0f ||
			    !std::isfinite(enc_rope_theta) || enc_rope_theta <= 0.0f)
				return false;
			const uint32_t ds_stride = resolved_enc_downsample_stride();
			if (ds_stride == 0u || ds_stride > 16u)
				return false;
		}
		return true;
	}
};

/* Explicit TTS architecture override (--tts-arch auto|qwen3|orpheus|kokoro). */
enum class TtsArchOverride : uint8_t {
	Auto = 0,
	Qwen3 = 1,
	Orpheus = 2,
	Kokoro = 3,
};

inline bool parse_tts_arch_override(std::string_view s, TtsArchOverride &out)
{
	const std::string lc = tts_ascii_lower(tts_trim_sv(s));
	if (lc == "auto") {
		out = TtsArchOverride::Auto;
		return true;
	}
	if (lc == "qwen3" || lc == "qwen3_tts" || lc == "qwen3-tts") {
		out = TtsArchOverride::Qwen3;
		return true;
	}
	if (lc == "orpheus" || lc == "orpheus_tts" || lc == "orpheus-tts") {
		out = TtsArchOverride::Orpheus;
		return true;
	}
	if (lc == "kokoro") {
		out = TtsArchOverride::Kokoro;
		return true;
	}
	return false;
}

inline const char *tts_arch_override_name(TtsArchOverride a)
{
	switch (a) {
	case TtsArchOverride::Auto:
		return "auto";
	case TtsArchOverride::Qwen3:
		return "qwen3";
	case TtsArchOverride::Orpheus:
		return "orpheus";
	case TtsArchOverride::Kokoro:
		return "kokoro";
	}
	return "auto";
}

/* True if `name` is a Qwen3-TTS talker tensor name. */
inline bool qwen3_tts_is_talker_tensor(std::string_view name)
{
	return name.size() > 7u && name.substr(0u, 7u) == "talker.";
}

} /* namespace cinder */

#endif /* CINDER_ENGINE_TTS_CONFIG_H */
