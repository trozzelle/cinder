/*
 * Cinder: engine/audio_mel.h
 *
 * Pure C++20 deterministic Slaney Mel filterbank and log-Mel spectrogram
 * frontend matching OpenAI Whisper (80-bin v1/v2 and 128-bin v3/turbo).
 */
#ifndef CINDER_ENGINE_AUDIO_MEL_H
#define CINDER_ENGINE_AUDIO_MEL_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{

/*
 * Build the Slaney-normalized triangular Mel filterbank matching
 * librosa.filters.mel(sr=sample_rate, n_fft=n_fft, n_mels=n_mels, htk=False, norm='slaney').
 * Output shape: [n_mels, n_fft / 2 + 1] row-major FP32.
 */
int audio_build_slaney_mel_filters(uint32_t n_fft, uint32_t n_mels, uint32_t sample_rate,
                                   std::vector<float> &out_filters, std::string *err = nullptr);

/*
 * Build Slaney-normalized triangular Mel filterbank over explicit frequency
 * range [f_min_hz, f_max_hz]. Output shape: [n_mels, n_fft / 2 + 1] FP32.
 */
int audio_build_slaney_mel_filters_range(uint32_t n_fft, uint32_t n_mels, uint32_t sample_rate,
                                         double f_min_hz, double f_max_hz,
                                         std::vector<float> &out_filters,
                                         std::string *err = nullptr);

/*
 * Compute Whisper log-Mel spectrogram over mono FP32 PCM samples.
 * Pads or trims the PCM window to `target_frames * hop_length` samples
 * (matching openai/whisper pad_or_trim + center=True reflect STFT + drop last frame),
 * then computes log10(max(mel, 1e-10)), clamps to max - 8.0, and scales (x + 4.0) / 4.0.
 * Output shape: [n_mels, target_frames] row-major FP32.
 */
int audio_compute_log_mel(const float *pcm, size_t n_samples, uint32_t sample_rate, uint32_t n_mels,
                          uint32_t n_fft, uint32_t hop_length, uint32_t target_frames,
                          std::vector<float> &out_mel, std::string *err = nullptr);

/*
 * Compute Gemma 4 USM AudioConformer log-Mel spectrogram over mono 16 kHz FP32
 * PCM (`n_mels=128`, `n_fft=512`, `win_length=320`, `hop_length=160`,
 * `f_min=125 Hz`, `f_max=7500 Hz`, `ln(max(mel, 1e-3))`).
 * Output shape: `[out_frames, n_mels]` row-major FP32.
 */
int audio_compute_gemma4_mel(const float *pcm, size_t n_samples, uint32_t sample_rate,
                             uint32_t n_mels, uint32_t n_fft, uint32_t win_length,
                             uint32_t hop_length, float f_min_hz, float f_max_hz,
                             std::vector<float> &out_mel_tf, uint32_t &out_frames,
                             std::string *err = nullptr);

/*
 * Compute Qwen3-TTS ECAPA-TDNN speaker-encoder log-Mel spectrogram over mono FP32
 * PCM (typically 24 kHz, n_mels=128, n_fft=1024, hop_length=256, win_length=1024,
 * f_min=0, f_max=12000): reflect pad (n_fft - hop_length) / 2, periodic Hann window,
 * magnitude spectrum sqrt(|X|^2 + 1e-9), Slaney mel projection, and ln(max(mel, 1e-5)).
 * Output shape: [n_mels, out_frames] row-major FP32.
 */
int audio_compute_qwen3_spk_mel(const float *pcm, size_t n_samples, uint32_t sample_rate,
                                uint32_t n_mels, uint32_t n_fft, uint32_t hop_length,
                                uint32_t win_length, float f_min_hz, float f_max_hz,
                                std::vector<float> &out_mel, uint32_t &out_frames,
                                std::string *err = nullptr);

/*
 * Compute NeMo / Parakeet log-Mel spectrogram over mono FP32 PCM samples.
 * Applies pre-emphasis, center constant zero-padding (n_fft / 2), periodic or
 * symmetric Hann window of `win_length` centered inside `n_fft`, radix-2 FFT
 * power spectrum, Slaney Mel filterbank, natural log ln(mel + log_zero_guard_value)
 * (when `apply_log=true`), and optional per-feature mean/std normalization.
 * Output shape: [n_mels, out_frames] row-major FP32.
 */
int audio_compute_nemo_log_mel(const float *pcm, size_t n_samples, uint32_t sample_rate,
                               uint32_t n_mels, uint32_t n_fft, uint32_t win_length,
                               uint32_t hop_length, float preemph, float log_zero_guard_value,
                               bool normalize_per_feature, bool periodic_window,
                               std::vector<float> &out_mel, uint32_t &out_frames,
                               std::string *err = nullptr, bool apply_log = true);

} /* namespace cinder */

#endif /* CINDER_ENGINE_AUDIO_MEL_H */
