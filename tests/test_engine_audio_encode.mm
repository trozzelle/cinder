/*
 * Cinder: tests/test_engine_audio_encode.mm
 *
 * Offline ASan/UBSan test suite for engine/audio_encode.{h,mm}:
 *   - Wav, Pcm, Flac, and Aac encoding of a 24 kHz 440 Hz sine wave (1.0 s)
 *   - Container magic byte verification (RIFF/WAVE, fLaC, ftyp)
 *   - Round-trip decode via audio_decode_bytes() verifying duration and 440 Hz spectral peak
 *   - NaN/Inf/out-of-range sample clamping
 *   - Invalid argument & empty input handling, and zero leaked temp files
 */
#include "modalities/audio/audio_decode.h"
#include "modalities/audio/audio_encode.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

using namespace cinder;
namespace fs = std::filesystem;

static int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define CHECK_NEAR(a, b, eps)                                                                      \
	do {                                                                                       \
		const double _a = static_cast<double>(a);                                          \
		const double _b = static_cast<double>(b);                                          \
		if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (eps)) {      \
			std::fprintf(stderr, "FAIL %s:%d: %s (%.6f) != %s (%.6f), eps=%.6f\n",     \
			             __FILE__, __LINE__, #a, _a, #b, _b,                           \
			             static_cast<double>(eps));                                    \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

namespace
{

size_t count_cinder_enc_temps()
{
	@autoreleasepool {
		NSString *ns_tmp = NSTemporaryDirectory();
		fs::path dir = (ns_tmp && [ns_tmp length] > 0u) ? fs::path([ns_tmp UTF8String])
		                                                : fs::path("/tmp");
		std::error_code ec;
		size_t count = 0u;
		for (const auto &entry : fs::directory_iterator(dir, ec)) {
			const std::string name = entry.path().filename().string();
			if (name.rfind("cinder-enc-", 0u) == 0u)
				++count;
		}
		return count;
	}
}

std::vector<float> make_sine(uint32_t sr, double dur_sec, double freq_hz, float amp = 0.5f)
{
	const size_t n = static_cast<size_t>(std::llround(dur_sec * sr));
	std::vector<float> pcm(n, 0.0f);
	constexpr double kTwoPi = 6.28318530717958647692;
	for (size_t i = 0u; i < n; ++i)
		pcm[i] = amp * static_cast<float>(std::sin(kTwoPi * freq_hz * i / sr));
	return pcm;
}

double dft_magnitude(const std::vector<float> &pcm, uint32_t sr, double freq_hz)
{
	if (pcm.size() < 64u)
		return 0.0;
	const size_t begin = pcm.size() / 4u;
	const size_t end = (pcm.size() * 3u) / 4u;
	const size_t n = end - begin;
	if (n == 0u)
		return 0.0;
	constexpr double kTwoPi = 6.28318530717958647692;
	double re = 0.0, im = 0.0;
	for (size_t i = begin; i < end; ++i) {
		const double ang = kTwoPi * freq_hz * static_cast<double>(i) / sr;
		re += static_cast<double>(pcm[i]) * std::cos(ang);
		im += static_cast<double>(pcm[i]) * std::sin(ang);
	}
	return std::sqrt(re * re + im * im) / static_cast<double>(n);
}

void check_decoded_sine(const DecodedAudio &dec, uint32_t sr, double freq_hz, double dur_sec,
                        double dur_tol)
{
	CHECK(dec.sample_rate == sr);
	CHECK(!dec.pcm.empty());
	CHECK_NEAR(dec.duration_sec, dur_sec, dur_tol);
	for (float s : dec.pcm) {
		if (!std::isfinite(s)) {
			CHECK(false);
			break;
		}
	}
	const double peak = dft_magnitude(dec.pcm, dec.sample_rate, freq_hz);
	const double off1 = dft_magnitude(dec.pcm, dec.sample_rate, freq_hz * 0.5);
	const double off2 = dft_magnitude(dec.pcm, dec.sample_rate, freq_hz * 1.7);
	CHECK(peak > 0.10);
	CHECK(peak > off1 * 15.0);
	CHECK(peak > off2 * 15.0);
}

} /* namespace */

int main()
{
	const size_t temps_before = count_cinder_enc_temps();

	constexpr uint32_t kSr = 24000u;
	constexpr double kDur = 1.0;
	constexpr double kFreq = 440.0;
	const std::vector<float> sine = make_sine(kSr, kDur, kFreq, 0.5f);

	AudioDecodeOptions dec_opt;
	dec_opt.target_sample_rate = kSr;

	std::string err;

	/* 1. WAV + PCM */
	std::vector<uint8_t> wav_bytes;
	CHECK(audio_encode_bytes(sine.data(), sine.size(), kSr, TtsAudioFormat::Wav, wav_bytes,
	                         &err) == 0);
	CHECK(wav_bytes.size() == 44u + sine.size() * 2u);
	CHECK(std::memcmp(wav_bytes.data(), "RIFF", 4u) == 0);
	CHECK(std::memcmp(wav_bytes.data() + 8u, "WAVE", 4u) == 0);

	std::vector<uint8_t> pcm_bytes;
	CHECK(audio_encode_bytes(sine.data(), sine.size(), kSr, TtsAudioFormat::Pcm, pcm_bytes,
	                         &err) == 0);
	CHECK(pcm_bytes.size() == sine.size() * 2u);
	CHECK(std::memcmp(wav_bytes.data() + 44u, pcm_bytes.data(), pcm_bytes.size()) == 0);

	DecodedAudio wav_dec;
	CHECK(audio_decode_bytes(wav_bytes.data(), wav_bytes.size(), "tone.wav", dec_opt, wav_dec,
	                         &err) == 0);
	check_decoded_sine(wav_dec, kSr, kFreq, kDur, 0.05);

	/* 2. FLAC */
	std::vector<uint8_t> flac_bytes;
	CHECK(audio_encode_bytes(sine.data(), sine.size(), kSr, TtsAudioFormat::Flac, flac_bytes,
	                         &err) == 0);
	CHECK(flac_bytes.size() >= 32u);
	CHECK(std::memcmp(flac_bytes.data(), "fLaC", 4u) == 0);

	DecodedAudio flac_dec;
	CHECK(audio_decode_bytes(flac_bytes.data(), flac_bytes.size(), "tone.flac", dec_opt,
	                         flac_dec, &err) == 0);
	check_decoded_sine(flac_dec, kSr, kFreq, kDur, 0.05);

	/* 3. AAC (M4A) */
	std::vector<uint8_t> aac_bytes;
	CHECK(audio_encode_bytes(sine.data(), sine.size(), kSr, TtsAudioFormat::Aac, aac_bytes,
	                         &err) == 0);
	CHECK(aac_bytes.size() >= 32u);
	CHECK(std::memcmp(aac_bytes.data() + 4u, "ftyp", 4u) == 0);

	DecodedAudio aac_dec;
	CHECK(audio_decode_bytes(aac_bytes.data(), aac_bytes.size(), "tone.m4a", dec_opt, aac_dec,
	                         &err) == 0);
	check_decoded_sine(aac_dec, kSr, kFreq, kDur, 0.15);

	/* 4. NaN / Inf / out-of-range clamping */
	{
		std::vector<float> dirty = make_sine(kSr, 0.25, kFreq, 0.4f);
		dirty[0] = std::numeric_limits<float>::quiet_NaN();
		dirty[1] = std::numeric_limits<float>::infinity();
		dirty[2] = -std::numeric_limits<float>::infinity();
		dirty[3] = 3.5f;
		dirty[4] = -4.2f;

		std::vector<uint8_t> dirty_flac;
		CHECK(audio_encode_bytes(dirty.data(), dirty.size(), kSr, TtsAudioFormat::Flac,
		                         dirty_flac, &err) == 0);
		DecodedAudio df;
		CHECK(audio_decode_bytes(dirty_flac.data(), dirty_flac.size(), "dirty.flac",
		                         dec_opt, df, &err) == 0);
		CHECK(df.pcm.size() == dirty.size());
		for (float s : df.pcm) {
			CHECK(std::isfinite(s));
			CHECK(s >= -1.001f && s <= 1.001f);
		}
		CHECK_NEAR(df.pcm[0], 0.0f, 1e-3);
		CHECK_NEAR(df.pcm[1], 0.0f, 1e-3);
		CHECK_NEAR(df.pcm[2], 0.0f, 1e-3);
		CHECK_NEAR(df.pcm[3], 1.0f, 1e-3);
		CHECK_NEAR(df.pcm[4], -1.0f, 1e-3);

		std::vector<uint8_t> dirty_aac;
		CHECK(audio_encode_bytes(dirty.data(), dirty.size(), kSr, TtsAudioFormat::Aac,
		                         dirty_aac, &err) == 0);
		DecodedAudio da;
		CHECK(audio_decode_bytes(dirty_aac.data(), dirty_aac.size(), "dirty.m4a", dec_opt,
		                         da, &err) == 0);
		CHECK(!da.pcm.empty());
		for (float s : da.pcm) {
			if (!std::isfinite(s)) {
				CHECK(false);
				break;
			}
		}
	}

	/* 5. Invalid args & empty input handling */
	{
		std::vector<uint8_t> out;
		CHECK(audio_encode_bytes(nullptr, 100u, kSr, TtsAudioFormat::Wav, out, &err) ==
		      -EINVAL);
		CHECK(audio_encode_bytes(sine.data(), 100u, 0u, TtsAudioFormat::Wav, out, &err) ==
		      -EINVAL);
		CHECK(audio_encode_bytes(sine.data(), 100u, 7999u, TtsAudioFormat::Flac, out,
		                         &err) == -EINVAL);
		CHECK(audio_encode_bytes(sine.data(), 100u, 192001u, TtsAudioFormat::Aac, out,
		                         &err) == -EINVAL);
		CHECK(audio_encode_bytes(sine.data(), 100u, kSr, static_cast<TtsAudioFormat>(99),
		                         out, &err) == -EINVAL);

		/* Empty input: Wav/Pcm follow audio_encode_pcm.cpp; compressed formats reject -EINVAL */
		CHECK(audio_encode_bytes(nullptr, 0u, kSr, TtsAudioFormat::Pcm, out, &err) == 0);
		CHECK(out.empty());
		CHECK(audio_encode_bytes(nullptr, 0u, kSr, TtsAudioFormat::Wav, out, &err) == 0);
		CHECK(out.size() == 44u);
		CHECK(audio_encode_bytes(nullptr, 0u, kSr, TtsAudioFormat::Flac, out, &err) ==
		      -EINVAL);
		CHECK(audio_encode_bytes(nullptr, 0u, kSr, TtsAudioFormat::Aac, out, &err) ==
		      -EINVAL);
	}

	const size_t temps_after = count_cinder_enc_temps();
	CHECK(temps_after == temps_before);

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_audio_encode: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_audio_encode: ALL PASS\n");
	return 0;
}
