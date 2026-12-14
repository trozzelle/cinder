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

#include "audio_config.h"
#include "tokenizer.h"
#include "whisper_backend.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

struct WhisperRequest {
	std::string language;     /* empty = auto-detect (multilingual) or "en" (.en model) */
	std::string prompt;       /* optional initial text conditioning */
	bool translate = false;   /* true for /v1/audio/translations */
	float temperature = 0.0f; /* 0.0 = greedy (+ fallback if temperature_fallback) */
	bool temperature_fallback = true;
	bool timestamps = true; /* false forces <|notimestamps|> */
	bool condition_on_previous_text = true;
	uint64_t seed = 42ull;
	/* Called incrementally as decoded text becomes available; return false to cancel. */
	std::function<bool(std::string_view delta)> on_text_delta;
};

struct WhisperSegment {
	uint32_t id = 0u;
	uint32_t seek = 0u; /* frame offset (10 ms/frame) */
	double start_sec = 0.0;
	double end_sec = 0.0;
	std::string text;
	std::vector<int32_t> tokens;
	float temperature = 0.0f;
	float avg_logprob = 0.0f;
	float compression_ratio = 1.0f;
	float no_speech_prob = 0.0f;
};

struct WhisperResult {
	std::string task;     /* "transcribe" | "translate" */
	std::string language; /* detected or requested ISO-639-1 code */
	double duration_sec = 0.0;
	std::string text;
	std::vector<WhisperSegment> segments;
	uint64_t decode_tokens = 0u;
};

/* Compute exact zlib compression ratio = raw_bytes / zlib_compressed_bytes (1.0f for empty). */
float whisper_compression_ratio(std::string_view text);

/* Apply OpenAI Whisper timestamp state-machine + suppress_tokens masks to `logits` in place. */
void whisper_apply_logit_rules(const WhisperConfig &cfg,
                               const std::vector<int32_t> &generated_tokens,
                               bool timestamps_enabled, uint32_t max_initial_timestamp_idx,
                               std::vector<float> &logits);

class WhisperEngine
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
	const char *backend_name() const
	{
		return backend_ ? backend_->name() : "none";
	}

	/*
	 * Transcribe or translate mono FP32 PCM audio (at cfg.sample_rate, 16 kHz).
	 * Returns 0 on success, -ECANCELED if cancelled via on_text_delta, or negative errno.
	 */
	int transcribe(const float *pcm, size_t n_samples, const WhisperRequest &req,
	               WhisperResult &out, std::string *err = nullptr);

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
