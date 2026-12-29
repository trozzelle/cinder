/*
 * Cinder: engine/audio_encode.h
 *
 * Native macOS speech synthesis audio container encoder:
 *   - Wav / Pcm: delegates to deterministic audio_encode_wav_or_pcm()
 *   - Flac: AudioToolbox kAudioFileFLACType (16-bit lossless FLAC)
 *   - Aac: AudioToolbox kAudioFileM4AType (MPEG-4 AAC)
 */
#ifndef CINDER_ENGINE_AUDIO_ENCODE_H
#define CINDER_ENGINE_AUDIO_ENCODE_H

#include "base/audio_encode_pcm.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{

/*
 * Encode mono FP32 PCM samples (clamping non-finite to 0.0f and [-1.0, 1.0])
 * into `out` in the requested TtsAudioFormat.
 * Returns 0 on success or negative errno on validation/encoding failure.
 */
int audio_encode_bytes(const float *pcm, size_t n_samples, uint32_t sample_rate, TtsAudioFormat fmt,
                       std::vector<uint8_t> &out, std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_AUDIO_ENCODE_H */
