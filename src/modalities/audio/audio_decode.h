/*
 * Cinder: engine/audio_decode.h
 *
 * Native macOS audio container decoder (AudioToolbox primary + AVFoundation
 * fallback) producing mono FP32 PCM at the requested target sample rate with
 * strict byte-size, duration, and file-descriptor security bounds.
 */
#ifndef CINDER_ENGINE_AUDIO_DECODE_H
#define CINDER_ENGINE_AUDIO_DECODE_H

#include "core/audio_config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

struct DecodedAudio {
	std::vector<float> pcm;
	uint32_t sample_rate = 16000u;
	double duration_sec = 0.0;
};

struct AudioDecodeOptions {
	uint32_t target_sample_rate = 16000u;
	size_t max_raw_bytes = kDefaultMaxAudioBytes;
	uint32_t max_duration_sec = kDefaultMaxAudioSec;
};

/* Decode in-memory audio container bytes (WAV, MP3, M4A, FLAC, AIFF, CAF, MP4, MOV, WebM). */
int audio_decode_bytes(const uint8_t *data, size_t len, std::string_view filename_hint,
                       const AudioDecodeOptions &opt, DecodedAudio &out,
                       std::string *err = nullptr);

/* Decode a regular local audio file with O_NONBLOCK/fstat and size/duration safety bounds. */
int audio_decode_file(const std::string &path, const AudioDecodeOptions &opt, DecodedAudio &out,
                      std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_AUDIO_DECODE_H */
