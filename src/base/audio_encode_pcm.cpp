/*
 * Cinder: engine/audio_encode_pcm.cpp
 *
 * Speech synthesis output format descriptors, RIFF/WAVE header writer, and
 * deterministic FP32 -> PCM S16LE encoder.
 */
#include "base/audio_encode_pcm.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{
namespace
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string ascii_lower_trimmed(std::string_view raw)
{
	while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.front())))
		raw.remove_prefix(1u);
	while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back())))
		raw.remove_suffix(1u);
	std::string out;
	out.reserve(raw.size());
	for (unsigned char c : raw) {
		if (c >= 'A' && c <= 'Z')
			out.push_back(static_cast<char>(c - 'A' + 'a'));
		else
			out.push_back(static_cast<char>(c));
	}
	return out;
}

void write_u16_le(uint8_t *dst, uint16_t v)
{
	dst[0] = static_cast<uint8_t>(v & 0xFFu);
	dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32_le(uint8_t *dst, uint32_t v)
{
	dst[0] = static_cast<uint8_t>(v & 0xFFu);
	dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
	dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
	dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void encode_s16le_into(const float *pcm, size_t n_samples, uint8_t *dst)
{
	for (size_t i = 0u; i < n_samples; ++i) {
		float x = pcm[i];
		if (!std::isfinite(x))
			x = 0.0f;
		if (x > 1.0f)
			x = 1.0f;
		if (x < -1.0f)
			x = -1.0f;
		long scaled = std::lround(static_cast<double>(x) * 32767.0);
		scaled = std::clamp<long>(scaled, -32767l, 32767l);
		const uint16_t u = static_cast<uint16_t>(static_cast<int16_t>(scaled));
		write_u16_le(dst + i * 2u, u);
	}
}

void write_wav_header_into(uint32_t sample_rate, uint16_t channels, uint32_t data_bytes,
                           bool streaming, uint8_t *hdr)
{
	uint32_t riff_size = static_cast<uint32_t>(36ull + data_bytes);
	if (streaming)
		riff_size = 0xFFFFFFFFu;
	const uint32_t data_size = streaming ? 0xFFFFFFFFu : data_bytes;
	const uint16_t block_align = static_cast<uint16_t>(channels * 2u);
	const uint32_t byte_rate = static_cast<uint32_t>(static_cast<uint64_t>(sample_rate) *
	                                                 static_cast<uint64_t>(block_align));

	hdr[0] = 'R';
	hdr[1] = 'I';
	hdr[2] = 'F';
	hdr[3] = 'F';
	write_u32_le(hdr + 4, riff_size);
	hdr[8] = 'W';
	hdr[9] = 'A';
	hdr[10] = 'V';
	hdr[11] = 'E';
	hdr[12] = 'f';
	hdr[13] = 'm';
	hdr[14] = 't';
	hdr[15] = ' ';
	write_u32_le(hdr + 16, 16u);
	write_u16_le(hdr + 20, 1u);
	write_u16_le(hdr + 22, channels);
	write_u32_le(hdr + 24, sample_rate);
	write_u32_le(hdr + 28, byte_rate);
	write_u16_le(hdr + 32, block_align);
	write_u16_le(hdr + 34, 16u);
	hdr[36] = 'd';
	hdr[37] = 'a';
	hdr[38] = 't';
	hdr[39] = 'a';
	write_u32_le(hdr + 40, data_size);
}

} /* namespace */

bool parse_tts_audio_format(std::string_view raw, TtsAudioFormat &out)
{
	const std::string lc = ascii_lower_trimmed(raw);
	if (lc == "wav") {
		out = TtsAudioFormat::Wav;
		return true;
	}
	if (lc == "pcm") {
		out = TtsAudioFormat::Pcm;
		return true;
	}
	if (lc == "flac") {
		out = TtsAudioFormat::Flac;
		return true;
	}
	if (lc == "aac") {
		out = TtsAudioFormat::Aac;
		return true;
	}
	return false;
}

const char *tts_audio_mime_type(TtsAudioFormat fmt)
{
	switch (fmt) {
	case TtsAudioFormat::Wav:
		return "audio/wav";
	case TtsAudioFormat::Pcm:
		return "audio/pcm";
	case TtsAudioFormat::Flac:
		return "audio/flac";
	case TtsAudioFormat::Aac:
		return "audio/aac";
	}
	return "audio/wav";
}

const char *tts_audio_format_name(TtsAudioFormat fmt)
{
	switch (fmt) {
	case TtsAudioFormat::Wav:
		return "wav";
	case TtsAudioFormat::Pcm:
		return "pcm";
	case TtsAudioFormat::Flac:
		return "flac";
	case TtsAudioFormat::Aac:
		return "aac";
	}
	return "wav";
}

void audio_pcm_f32_to_s16le(const float *pcm, size_t n_samples, std::vector<uint8_t> &out)
{
	out.clear();
	if (!pcm || n_samples == 0u)
		return;
	out.resize(n_samples * 2u);
	encode_s16le_into(pcm, n_samples, out.data());
}

void audio_write_wav_header(uint32_t sample_rate, uint16_t channels, uint32_t data_bytes,
                            bool streaming, std::vector<uint8_t> &out)
{
	out.assign(44u, 0u);
	write_wav_header_into(sample_rate, channels, data_bytes, streaming, out.data());
}

int audio_encode_wav_or_pcm(const float *pcm, size_t n_samples, uint32_t sample_rate,
                            TtsAudioFormat fmt, std::vector<uint8_t> &out, std::string *err)
{
	out.clear();
	if (fmt == TtsAudioFormat::Flac || fmt == TtsAudioFormat::Aac) {
		set_err(err, std::string(tts_audio_format_name(fmt)) +
		                     " encoding is not supported by audio_encode_wav_or_pcm");
		return -ENOTSUP;
	}
	if (fmt != TtsAudioFormat::Wav && fmt != TtsAudioFormat::Pcm) {
		set_err(err, "unsupported audio format");
		return -EINVAL;
	}
	if (!pcm && n_samples > 0u) {
		set_err(err, "null PCM buffer with non-zero sample count");
		return -EINVAL;
	}

	if (fmt == TtsAudioFormat::Pcm) {
		audio_pcm_f32_to_s16le(pcm, n_samples, out);
		return 0;
	}

	if (sample_rate == 0u) {
		set_err(err, "sample_rate must be non-zero for WAV output");
		return -EINVAL;
	}
	constexpr uint64_t kMaxWavDataBytes =
		static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 36ull;
	if (n_samples > static_cast<size_t>(kMaxWavDataBytes / 2ull)) {
		set_err(err, "WAV payload exceeds 32-bit RIFF size limit");
		return -EFBIG;
	}

	const uint32_t data_bytes = static_cast<uint32_t>(n_samples * 2u);
	out.resize(44u + static_cast<size_t>(data_bytes));
	write_wav_header_into(sample_rate, 1u, data_bytes, false, out.data());
	if (n_samples > 0u)
		encode_s16le_into(pcm, n_samples, out.data() + 44u);
	return 0;
}

} /* namespace cinder */
