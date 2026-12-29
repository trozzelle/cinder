/*
 * Cinder: engine/orpheus_config.h
 *
 * Plain-data Orpheus-3B configuration, special token IDs, prompt builder,
 * 7-token SNAC frame unpacker, and built-in voice/alias resolvers.
 */
#ifndef CINDER_ENGINE_ORPHEUS_CONFIG_H
#define CINDER_ENGINE_ORPHEUS_CONFIG_H

#include "core/tts_config.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

inline constexpr uint32_t kOrpheusOutputSampleRate = 24000u;
inline constexpr uint32_t kOrpheusSamplesPerFrame = 2048u;
inline constexpr uint32_t kOrpheusTokensPerFrame = 7u;
inline constexpr uint32_t kOrpheusCodebookSize = 4096u;
inline constexpr int32_t kOrpheusAudioTokenBase = 128266;
inline constexpr int32_t kOrpheusAudioTokenMax = 156937; /* 128266 + 7 * 4096 - 1 */

/* Llama-3.2 + Orpheus custom special tokens */
inline constexpr int32_t kOrpheusBosTokenId = 128000;
inline constexpr int32_t kOrpheusEosTokenId = 128001;
inline constexpr int32_t kOrpheusEotTokenId = 128009;
inline constexpr int32_t kOrpheusStartOfSpeechId = 128257;    /* <custom_token_1> */
inline constexpr int32_t kOrpheusEndOfSpeechId = 128258;      /* <custom_token_2> */
inline constexpr int32_t kOrpheusStartOfHumanId = 128259;     /* <custom_token_3> */
inline constexpr int32_t kOrpheusEndOfHumanId = 128260;       /* <custom_token_4> */
inline constexpr int32_t kOrpheusStartOfAiId = 128261;        /* <custom_token_5> */
inline constexpr int32_t kOrpheusEndOfAiId = 128262;          /* <custom_token_6> */
inline constexpr int32_t kOrpheusFirstAudioMarkerId = 128266; /* <custom_token_10> */

inline constexpr std::array<const char *, 8> kOrpheusBuiltinVoices = {
	"tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe",
};

inline constexpr std::array<const char *, 8> kOrpheusEmotionTags = {
	"<laugh>", "<chuckle>", "<sigh>", "<cough>", "<sniffle>", "<groan>", "<yawn>", "<gasp>",
};

inline std::string_view orpheus_openai_voice_alias(std::string_view lower_voice)
{
	if (lower_voice == "alloy")
		return "tara";
	if (lower_voice == "echo")
		return "leo";
	if (lower_voice == "fable")
		return "leah";
	if (lower_voice == "onyx")
		return "dan";
	if (lower_voice == "nova")
		return "jess";
	if (lower_voice == "shimmer")
		return "mia";
	if (lower_voice == "ash")
		return "zac";
	if (lower_voice == "coral")
		return "zoe";
	if (lower_voice == "sage")
		return "leo";
	if (lower_voice == "ballad")
		return "leah";
	if (lower_voice == "verse")
		return "dan";
	return {};
}

inline bool orpheus_is_stop_token(int32_t id)
{
	return id == kOrpheusEndOfSpeechId || id == kOrpheusEosTokenId || id == kOrpheusEotTokenId;
}

/*
 * Unpack 7 consecutive Orpheus audio tokens into raw SNAC codebook indices [0, 4096).
 * Accepts code == 0 cleanly (fixing the upstream decoder.py `if token > 0:` bug).
 */
inline bool orpheus_unpack_frame(const int32_t frame_tokens[kOrpheusTokensPerFrame],
                                 int32_t out_codes[kOrpheusTokensPerFrame])
{
	if (!frame_tokens || !out_codes)
		return false;
	for (uint32_t s = 0u; s < kOrpheusTokensPerFrame; ++s) {
		const int32_t code = frame_tokens[s] - kOrpheusAudioTokenBase -
		                     static_cast<int32_t>(s * kOrpheusCodebookSize);
		if (code < 0 || code >= static_cast<int32_t>(kOrpheusCodebookSize))
			return false;
		out_codes[s] = code;
	}
	return true;
}

struct OrpheusTtsConfig {
	uint32_t output_sample_rate = kOrpheusOutputSampleRate;
	uint32_t samples_per_frame = kOrpheusSamplesPerFrame;
	float default_temperature = 0.6f;
	float default_top_p = 0.9f;
	float default_repetition_penalty = 1.1f;
	uint32_t default_max_new_tokens = 16384u;
	bool has_custom_token_markers = false;
	std::string model_dir;
	std::string snac_model_path;

	std::vector<std::string> supported_voices() const
	{
		std::vector<std::string> out;
		out.reserve(kOrpheusBuiltinVoices.size());
		for (const char *v : kOrpheusBuiltinVoices)
			out.emplace_back(v);
		return out;
	}

	bool resolve_voice(std::string_view voice, std::string &resolved_name) const
	{
		const std::string lc = tts_ascii_lower(tts_trim_sv(voice));
		if (lc.empty()) {
			resolved_name = "tara";
			return true;
		}
		for (const char *v : kOrpheusBuiltinVoices) {
			if (lc == v) {
				resolved_name = v;
				return true;
			}
		}
		const std::string_view alias = orpheus_openai_voice_alias(lc);
		if (!alias.empty()) {
			resolved_name = std::string(alias);
			return true;
		}
		return false;
	}

	bool valid() const
	{
		if (output_sample_rate == 0u || samples_per_frame == 0u)
			return false;
		if (!std::isfinite(default_temperature) || default_temperature < 0.0f)
			return false;
		if (!std::isfinite(default_top_p) || default_top_p <= 0.0f || default_top_p > 1.0f)
			return false;
		if (!std::isfinite(default_repetition_penalty) || default_repetition_penalty < 1.0f)
			return false;
		return default_max_new_tokens >= kOrpheusTokensPerFrame;
	}
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_ORPHEUS_CONFIG_H */
