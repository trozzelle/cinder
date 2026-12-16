/*
 * Cinder: engine/stt_engine.h
 *
 * Polymorphic speech-to-text engine interface and shared request/segment/result
 * value types implemented by WhisperEngine and ParakeetEngine.
 */
#ifndef CINDER_ENGINE_STT_ENGINE_H
#define CINDER_ENGINE_STT_ENGINE_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

struct SttRequest {
	std::string language;     /* empty = auto-detect (multilingual) or "en" (.en model) */
	std::string prompt;       /* optional initial text conditioning */
	bool translate = false;   /* true for /v1/audio/translations */
	float temperature = 0.0f; /* 0.0 = greedy (+ fallback if temperature_fallback) */
	bool temperature_fallback = true;
	bool timestamps = true; /* false disables segment/token timestamps */
	bool condition_on_previous_text = true;
	uint64_t seed = 42ull;
	/* Called incrementally as decoded text becomes available; return false to cancel. */
	std::function<bool(std::string_view delta)> on_text_delta;
};

struct SttSegment {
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

struct SttResult {
	std::string task;     /* "transcribe" | "translate" */
	std::string language; /* detected or requested ISO-639-1 code */
	double duration_sec = 0.0;
	std::string text;
	std::vector<SttSegment> segments;
	uint64_t decode_tokens = 0u;
};

class SttEngine
{
public:
	virtual ~SttEngine() = default;

	virtual const char *arch_name() const = 0;
	virtual const char *backend_name() const = 0;
	virtual uint32_t sample_rate() const = 0;
	virtual bool supports_translation() const = 0;

	/*
	 * Transcribe (or translate when supports_translation()) mono FP32 PCM audio
	 * at sample_rate() Hz. Returns 0 on success, -ECANCELED if cancelled via
	 * on_text_delta, -ENOTSUP if unsupported mode requested, or negative errno.
	 */
	virtual int transcribe(const float *pcm, size_t n_samples, const SttRequest &req,
	                       SttResult &out, std::string *err = nullptr) = 0;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_STT_ENGINE_H */
