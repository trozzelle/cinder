/*
 * Cinder: engine/audio_encode_pcm.h
 *
 * Speech synthesis output format descriptors, RIFF/WAVE header writer, and
 * deterministic FP32 [-1.0, 1.0] -> PCM S16LE encoder.
 */
#ifndef CINDER_ENGINE_AUDIO_ENCODE_PCM_H
#define CINDER_ENGINE_AUDIO_ENCODE_PCM_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

enum class TtsAudioFormat : uint8_t {
	Wav = 0,
	Pcm = 1,
	Flac = 2,
	Aac = 3,
};

/* Case-insensitive parser for "wav", "pcm", "flac", "aac"; rejects unknown formats. */
bool parse_tts_audio_format(std::string_view raw, TtsAudioFormat &out);

const char *tts_audio_mime_type(TtsAudioFormat fmt);
const char *tts_audio_format_name(TtsAudioFormat fmt);

/*
 * Convert `n_samples` FP32 PCM samples (clamping non-finite to 0.0f and [-1, 1] ->
 * [-32767, 32767]) into little-endian signed 16-bit PCM bytes in `out`.
 */
void audio_pcm_f32_to_s16le(const float *pcm, size_t n_samples, std::vector<uint8_t> &out);

/*
 * Write a 44-byte RIFF/WAVE PCM S16LE header into `out`.
 * When `streaming == true`, writes 0xFFFFFFFF for RIFF chunk size and data subchunk size.
 */
void audio_write_wav_header(uint32_t sample_rate, uint16_t channels, uint32_t data_bytes,
                            bool streaming, std::vector<uint8_t> &out);

/*
 * Encode mono FP32 PCM as WAV or raw PCM S16LE into `out`.
 * Returns -ENOTSUP for Flac/Aac, -EFBIG if WAV data_bytes overflows uint32_t.
 */
int audio_encode_wav_or_pcm(const float *pcm, size_t n_samples, uint32_t sample_rate,
                            TtsAudioFormat fmt, std::vector<uint8_t> &out,
                            std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_AUDIO_ENCODE_PCM_H */
