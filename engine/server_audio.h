/*
 * Cinder: engine/server_audio.h
 *
 * Pure wire-translation module for OpenAI-compatible audio endpoints:
 *   - POST /v1/audio/transcriptions, /v1/audio/translations (STT)
 *   - POST /v1/audio/speech (TTS)
 *   - GET/POST/DELETE /v1/audio/voices* (voice listing & cloning)
 *
 * Zero sockets, zero DualGpuEngine, and zero GPU headers so every parser and
 * formatter is unit-testable offline.
 */
#ifndef CINDER_ENGINE_SERVER_AUDIO_H
#define CINDER_ENGINE_SERVER_AUDIO_H

#include "base/audio_encode_pcm.h"
#include "modalities/stt/stt_engine.h"
#include "modalities/tts/core/tts_voice_cache.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cinder
{

struct AudioTranscriptionRequest {
	std::string raw_audio_bytes;
	std::string filename;
	std::string language;
	std::string prompt;
	std::string response_format = "json";
	float temperature = 0.0f;
	bool stream = false;
};

struct AudioTranscriptionFormatted {
	const char *content_type = "application/json";
	std::string body;
};

struct AudioSpeechRequest {
	std::string input;
	std::string voice;
	bool voice_explicit = false;
	std::string instructions;
	std::string language = "auto";
	TtsAudioFormat format = TtsAudioFormat::Wav;
	float speed = 1.0f;
	bool stream = false;
	uint64_t seed = 0u;
	bool has_seed = false;
	std::vector<uint8_t> ref_bytes;
	std::string ref_filename = "ref.wav";
	std::string ref_text;
	bool x_vector_only = false;
};

struct AudioVoiceCreateRequest {
	std::string name;
	std::string ref_text;
	bool x_vector_only = false;
	std::vector<uint8_t> ref_bytes;
	std::string ref_filename = "ref.wav";
};

/* Returns 0, -EINVAL (HTTP 400), or -EFBIG (HTTP 413) with `err` populated. */
int parse_audio_transcription_request(const std::string &body,
                                      const std::unordered_map<std::string, std::string> &headers,
                                      bool translate, uint64_t max_audio_bytes,
                                      bool is_whisper_arch, AudioTranscriptionRequest &out,
                                      std::string &err);

std::string format_audio_transcription_delta_sse(std::string_view delta);
std::string format_audio_transcription_done_sse(std::string_view text);
AudioTranscriptionFormatted format_audio_transcription_response(const SttResult &res,
                                                                std::string_view response_format);

/* Returns 0, -EINVAL (HTTP 400), or -EFBIG (HTTP 413) with `err` populated. */
int parse_audio_speech_request(const std::string &body,
                               const std::unordered_map<std::string, std::string> &headers,
                               uint32_t max_tts_chars, bool requires_explicit_voice,
                               AudioSpeechRequest &out, std::string &err);

/* Returns 0, -EINVAL (HTTP 400), or -EFBIG (HTTP 413) with `err` populated. */
int parse_audio_voice_create_request(const std::string &body,
                                     const std::unordered_map<std::string, std::string> &headers,
                                     AudioVoiceCreateRequest &out, std::string &err);

std::string format_audio_voices_list_response(
	const std::string &model, const std::string &arch_name, const std::string &mode_name,
	const std::string &backend_name, bool voice_cloning,
	std::vector<std::string> builtin_voices,
	const std::vector<std::shared_ptr<const TtsVoiceProfile>> &cloned_voices);

std::string format_audio_voice_created_response(const std::string &name, bool x_vector_only,
                                                double ref_duration_sec,
                                                const std::string &ref_text);

std::string format_audio_voice_deleted_response(const std::string &name);

std::string format_supported_voices_suffix(std::vector<std::string> voices);

} /* namespace cinder */

#endif /* CINDER_ENGINE_SERVER_AUDIO_H */
