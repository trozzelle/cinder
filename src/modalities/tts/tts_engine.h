/*
 * Cinder: engine/tts_engine.h
 *
 * Polymorphic TTS engine seam (Qwen3-TTS, Orpheus-3B + SNAC 24 kHz, Kokoro-82M)
 * shared by CLI, HTTP server (/v1/audio/speech, /v1/audio/voices), and unit tests.
 */
#ifndef CINDER_ENGINE_TTS_ENGINE_H
#define CINDER_ENGINE_TTS_ENGINE_H

#include "core/tts_config.h"
#include "modalities/tts/core/tts_voice_cache.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

struct TtsRequest {
	std::string input;
	std::string voice;
	std::string instructions;
	std::string language = "auto";
	float speed = 1.0f;
	float temperature = -1.0f;        /* <0 = use cfg default */
	float top_p = -1.0f;              /* <0 = use cfg default */
	int32_t top_k = -1;               /* <0 = use cfg default */
	float repetition_penalty = -1.0f; /* <0 = use cfg default */
	float subtalker_temperature = -1.0f;
	float subtalker_top_p = -1.0f;
	int32_t subtalker_top_k = -1;
	uint32_t max_audio_seconds = kDefaultMaxTtsSec;
	uint64_t seed = 0u;
	bool has_seed = false;
	std::optional<std::vector<float>>
		speaker_embedding;            /* Precomputed Base speaker embedding */
	std::optional<TtsIclRef> icl_ref;     /* Precomputed Base ICL ref */
	std::vector<float> ref_audio_pcm_24k; /* Base reference PCM (24 kHz mono) */
	std::string ref_text;                 /* Optional transcript for ICL mode */
	bool x_vector_only = false;           /* Skip Mimi codec ICL when true */
	std::function<bool(const float *pcm, size_t n_samples)>
		on_pcm_chunk; /* return false to cancel */
	std::function<bool()> should_cancel;
};

struct TtsResult {
	std::vector<float>
		pcm_24k; /* populated when !req.on_pcm_chunk, or always populated if <= max */
	uint32_t sample_rate = 24000u;
	double duration_sec = 0.0;
	uint32_t n_codec_frames = 0u;
	std::string resolved_voice;
	std::string resolved_language;
	bool cancelled = false;
};

class TtsEngine
{
public:
	virtual ~TtsEngine() = default;

	virtual const char *arch_name() const = 0; /* "qwen3_tts" | "orpheus_tts" | "kokoro" */
	virtual const char *
	mode_name() const = 0; /* "custom_voice" | "base" | "orpheus" | "kokoro" */
	virtual const char *
	backend_name() const = 0; /* "cpu" | "metal" | "hip" | "dual_gpu+metal" */
	virtual bool is_ready() const = 0;
	virtual uint32_t output_sample_rate() const = 0; /* 24000 */
	virtual uint32_t ref_sample_rate() const
	{
		return output_sample_rate();
	}
	virtual bool requires_explicit_voice() const
	{
		return false; /* true for Qwen3-TTS Base */
	}
	virtual std::vector<std::string> supported_voices() const = 0;

	/* Voice cloning capability (true only on Qwen3-TTS Base). */
	virtual bool supports_voice_cloning() const
	{
		return false;
	}
	virtual int register_voice_profile(const std::string &, const float *, size_t,
	                                   std::string_view, bool, std::string *err = nullptr)
	{
		if (err)
			*err = "voice cloning not supported by this TTS architecture";
		return -ENOTSUP;
	}
	virtual bool remove_voice_profile(std::string_view)
	{
		return false;
	}
	virtual std::vector<std::shared_ptr<const TtsVoiceProfile>> list_voice_profiles() const
	{
		return {};
	}

	virtual int synthesize(const TtsRequest &req, TtsResult &out,
	                       std::string *err = nullptr) = 0;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_TTS_ENGINE_H */
