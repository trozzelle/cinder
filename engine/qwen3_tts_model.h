/*
 * Cinder: engine/qwen3_tts_model.h
 *
 * Backend-agnostic Qwen3-TTS 12 Hz speech synthesis engine: prompt construction
 * (CustomVoice / VoiceDesign / Base + ICL hook), autoregressive Talker +
 * 5-layer CodePredictor generation loop, chunked streaming vocoding, and
 * WSOLA time-scaling.
 */
#ifndef CINDER_ENGINE_QWEN3_TTS_MODEL_H
#define CINDER_ENGINE_QWEN3_TTS_MODEL_H

#include "tokenizer.h"
#include "tts_backend.h"
#include "tts_config.h"
#include "tts_voice_cache.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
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

class Qwen3TtsEngine
{
public:
	Qwen3TtsEngine() = default;

	int init(const ModelStore &store, const Qwen3TtsConfig &cfg, const Tokenizer &tok,
	         std::unique_ptr<TtsBackend> backend, std::string *err = nullptr);

	bool is_ready() const
	{
		return ready_;
	}
	const Qwen3TtsConfig &config() const
	{
		return cfg_;
	}
	const char *backend_name() const
	{
		if (backend_)
			return backend_->name();
		return "none";
	}

	bool supports_voice_cloning() const
	{
		return ready_ && cfg_.is_base() && backend_ && backend_->supports_voice_cloning();
	}

	/*
	 * Extract and register a named reusable Base voice profile (speaker embedding +
	 * optional ICL reference) from mono 24 kHz PCM so subsequent requests can pass
	 * `voice = name` without re-uploading reference audio.
	 */
	int register_voice_profile(const std::string &name, const float *pcm_24k, size_t n_samples,
	                           std::string_view ref_text, bool x_vector_only,
	                           std::string *err = nullptr);
	bool remove_voice_profile(std::string_view name);
	std::vector<std::shared_ptr<const TtsVoiceProfile>> list_voice_profiles() const;
	TtsVoiceCacheStats voice_cache_stats() const;

	int synthesize(const TtsRequest &req, TtsResult &out, std::string *err = nullptr);

private:
	int extract_voice_profile(const float *pcm_24k, size_t n_samples, std::string_view ref_text,
	                          bool x_vector_only, std::string_view profile_name,
	                          std::shared_ptr<const TtsVoiceProfile> &out_profile,
	                          std::string *err);
	int text_embed_proj(int32_t tid, float *dst, std::string *err) const;

	bool ready_ = false;
	Qwen3TtsConfig cfg_;
	Tokenizer tok_;
	std::unique_ptr<TtsBackend> backend_;
	TtsHostWeights emb_weights_;
	TtsVoiceCache voice_cache_{kDefaultTtsVoiceCacheMb * 1024u * 1024u};

	std::vector<float> tts_bos_emb_;
	std::vector<float> tts_eos_emb_;
	std::vector<float> tts_pad_emb_;
	std::vector<int32_t> newline_ids_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_QWEN3_TTS_MODEL_H */
