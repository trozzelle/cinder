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

#include "text/tokenizer.h"
#include "modalities/tts/core/tts_backend.h"
#include "core/tts_config.h"
#include "modalities/tts/tts_engine.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{

class Qwen3TtsEngine final : public TtsEngine
{
public:
	Qwen3TtsEngine() = default;

	int init(const ModelStore &store, const Qwen3TtsConfig &cfg, const Tokenizer &tok,
	         std::unique_ptr<TtsBackend> backend, std::string *err = nullptr);

	const char *arch_name() const override
	{
		return "qwen3_tts";
	}
	const char *mode_name() const override
	{
		return qwen3_tts_mode_name(cfg_.mode);
	}
	const char *backend_name() const override
	{
		if (backend_)
			return backend_->name();
		return "none";
	}
	bool is_ready() const override
	{
		return ready_;
	}
	uint32_t output_sample_rate() const override
	{
		return cfg_.output_sample_rate;
	}
	bool requires_explicit_voice() const override
	{
		return cfg_.is_base();
	}
	std::vector<std::string> supported_voices() const override
	{
		return cfg_.supported_voices();
	}
	const Qwen3TtsConfig &config() const
	{
		return cfg_;
	}

	bool supports_voice_cloning() const override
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
	                           std::string *err = nullptr) override;
	bool remove_voice_profile(std::string_view name) override;
	std::vector<std::shared_ptr<const TtsVoiceProfile>> list_voice_profiles() const override;
	TtsVoiceCacheStats voice_cache_stats() const;

	int synthesize(const TtsRequest &req, TtsResult &out, std::string *err = nullptr) override;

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
