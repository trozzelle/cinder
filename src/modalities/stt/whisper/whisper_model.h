/*
 * Cinder: engine/whisper_model.h
 *
 * Backend-agnostic Whisper decoding engine (language auto-detection, OpenAI
 * timestamp finite-state logit rules, zlib compression-ratio & logprob
 * temperature fallback, long-form >30 s sliding-window seek, SSE delta
 * streaming, and JSON / verbose_json / SRT / VTT / text formatters).
 */
#ifndef CINDER_ENGINE_WHISPER_MODEL_H
#define CINDER_ENGINE_WHISPER_MODEL_H

#include "core/audio_config.h"
#include "modalities/stt/stt_engine.h"
#include "text/tokenizer.h"
#include "modalities/stt/whisper/whisper_backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

using WhisperRequest = SttRequest;
using WhisperSegment = SttSegment;
using WhisperResult = SttResult;

/* Compute exact zlib compression ratio = raw_bytes / zlib_compressed_bytes (1.0f for empty). */
float whisper_compression_ratio(std::string_view text);

/* Apply OpenAI Whisper timestamp state-machine + suppress_tokens masks to `logits` in place. */
void whisper_apply_logit_rules(const WhisperConfig &cfg,
                               const std::vector<int32_t> &generated_tokens,
                               bool timestamps_enabled, uint32_t max_initial_timestamp_idx,
                               std::vector<float> &logits);

class WhisperEngine : public SttEngine
{
public:
	WhisperEngine() = default;

	int init(std::unique_ptr<WhisperBackend> backend, const WhisperConfig &cfg, Tokenizer tok,
	         std::string *err = nullptr);

	bool is_ready() const
	{
		return backend_ != nullptr && cfg_.valid();
	}
	const WhisperConfig &config() const
	{
		return cfg_;
	}
	const Tokenizer &tokenizer() const
	{
		return tok_;
	}
	const char *arch_name() const override
	{
		return "whisper";
	}
	const char *backend_name() const override
	{
		return backend_ ? backend_->name() : "none";
	}
	uint32_t sample_rate() const override
	{
		return cfg_.sample_rate;
	}
	bool supports_translation() const override
	{
		return true;
	}

	/*
	 * Transcribe or translate mono FP32 PCM audio (at cfg.sample_rate, 16 kHz).
	 * Returns 0 on success, -ECANCELED if cancelled via on_text_delta, or negative errno.
	 */
	int transcribe(const float *pcm, size_t n_samples, const WhisperRequest &req,
	               WhisperResult &out, std::string *err = nullptr) override;

private:
	std::unique_ptr<WhisperBackend> backend_;
	WhisperConfig cfg_{};
	Tokenizer tok_;
};

std::string whisper_format_json(const WhisperResult &res);
std::string whisper_format_verbose_json(const WhisperResult &res);
std::string whisper_format_srt(const WhisperResult &res);
std::string whisper_format_vtt(const WhisperResult &res);
std::string whisper_format_text(const WhisperResult &res);

} /* namespace cinder */

#endif /* CINDER_ENGINE_WHISPER_MODEL_H */
