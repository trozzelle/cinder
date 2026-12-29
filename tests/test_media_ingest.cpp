/*
 * Cinder Unit Tests: tests/test_media_ingest.cpp
 *
 * Offline ASan/UBSan unit tests for engine/media_ingest.{h,cpp}:
 *   - Image count & decoded pixel caps and file:// URL rejection
 *   - Video role, fps, max_frames validation and native vs frame expansion
 *   - Reference audio data URI decoding, extension hint inference & size limit
 *   - OpenAI input_audio decoding & format validation
 */
#include "server/media_ingest.h"
#include "base/json.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

#define CHECK_MSG(cond, msg)                                                                       \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s -- %s\n", __FILE__, __LINE__, #cond,  \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

std::string b64_encode(const uint8_t *data, size_t len)
{
	static constexpr char kTab[] =
		"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string out;
	out.reserve(((len + 2u) / 3u) * 4u);
	for (size_t i = 0u; i < len; i += 3u) {
		const uint32_t b0 = data[i];
		const uint32_t b1 = (i + 1u < len) ? data[i + 1u] : 0u;
		const uint32_t b2 = (i + 2u < len) ? data[i + 2u] : 0u;
		const uint32_t n = (b0 << 16u) | (b1 << 8u) | b2;
		out.push_back(kTab[(n >> 18u) & 63u]);
		out.push_back(kTab[(n >> 12u) & 63u]);
		out.push_back((i + 1u < len) ? kTab[(n >> 6u) & 63u] : '=');
		out.push_back((i + 2u < len) ? kTab[n & 63u] : '=');
	}
	return out;
}

uint32_t png_crc32(const uint8_t *buf, size_t len)
{
	uint32_t c = 0xFFFFFFFFu;
	for (size_t i = 0; i < len; i++) {
		c ^= buf[i];
		for (int b = 0; b < 8; b++)
			c = (c >> 1) ^ (0xEDB88320u & (~(c & 1u) + 1u));
	}
	return c ^ 0xFFFFFFFFu;
}

void push_be32(std::vector<uint8_t> &out, uint32_t v)
{
	out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
	out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
	out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
	out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void push_png_chunk(std::vector<uint8_t> &out, const char type[4], const std::vector<uint8_t> &data)
{
	push_be32(out, static_cast<uint32_t>(data.size()));
	const size_t start = out.size();
	out.insert(out.end(), type, type + 4);
	out.insert(out.end(), data.begin(), data.end());
	push_be32(out, png_crc32(out.data() + start, out.size() - start));
}

std::vector<uint8_t> make_png(uint32_t w, uint32_t h)
{
	std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
	std::vector<uint8_t> ihdr;
	push_be32(ihdr, w);
	push_be32(ihdr, h);
	ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});
	push_png_chunk(png, "IHDR", ihdr);

	std::vector<uint8_t> raw;
	for (uint32_t y = 0; y < h; y++) {
		raw.push_back(0);
		for (uint32_t x = 0; x < w; x++) {
			raw.push_back(static_cast<uint8_t>(10u + x));
			raw.push_back(static_cast<uint8_t>(20u + y));
			raw.push_back(30u);
			raw.push_back(255u);
		}
	}
	std::vector<uint8_t> zlib_block = {0x78, 0x01, 0x01};
	const uint16_t len = static_cast<uint16_t>(raw.size());
	const uint16_t nlen = static_cast<uint16_t>(~len);
	zlib_block.push_back(static_cast<uint8_t>(len & 0xFFu));
	zlib_block.push_back(static_cast<uint8_t>(len >> 8));
	zlib_block.push_back(static_cast<uint8_t>(nlen & 0xFFu));
	zlib_block.push_back(static_cast<uint8_t>(nlen >> 8));
	zlib_block.insert(zlib_block.end(), raw.begin(), raw.end());
	uint32_t s1 = 1u, s2 = 0u;
	for (uint8_t b : raw) {
		s1 = (s1 + b) % 65521u;
		s2 = (s2 + s1) % 65521u;
	}
	push_be32(zlib_block, (s2 << 16) | s1);
	push_png_chunk(png, "IDAT", zlib_block);
	push_png_chunk(png, "IEND", {});
	return png;
}

std::string png_data_uri(uint32_t w, uint32_t h)
{
	const auto bytes = make_png(w, h);
	return "data:image/png;base64," + b64_encode(bytes.data(), bytes.size());
}

/* Minimal valid 2-frame 4x4 animated GIF89a. */
std::string make_2frame_gif_uri()
{
	const uint8_t gif[] = {
		'G',
		'I',
		'F',
		'8',
		'9',
		'a',
		0x04,
		0x00,
		0x04,
		0x00,
		0x80,
		0x00,
		0x00,
		0xFF,
		0x00,
		0x00,
		0x00,
		0xFF,
		0x00,
		0x21,
		0xFF,
		0x0B,
		'N',
		'E',
		'T',
		'S',
		'C',
		'A',
		'P',
		'E',
		'2',
		'.',
		'0',
		0x03,
		0x01,
		0x00,
		0x00,
		0x00,
		/* Frame 1 */
		0x21,
		0xF9,
		0x04,
		0x04,
		0x0A,
		0x00,
		0x00,
		0x00,
		0x2C,
		0x00,
		0x00,
		0x00,
		0x00,
		0x04,
		0x00,
		0x04,
		0x00,
		0x00,
		0x02,
		0x05,
		0x84,
		0x8F,
		0xA9,
		0xCB,
		0xED,
		0x00,
		/* Frame 2 */
		0x21,
		0xF9,
		0x04,
		0x04,
		0x0A,
		0x00,
		0x00,
		0x00,
		0x2C,
		0x00,
		0x00,
		0x00,
		0x00,
		0x04,
		0x00,
		0x04,
		0x00,
		0x00,
		0x02,
		0x05,
		0x84,
		0x8F,
		0xA9,
		0xCB,
		0xED,
		0x00,
		0x3B,
	};
	return "data:image/gif;base64," + b64_encode(gif, sizeof(gif));
}

std::string make_wav_pcm16(uint32_t sample_rate, float duration_sec)
{
	const uint32_t n_samples = static_cast<uint32_t>(sample_rate * duration_sec);
	const uint32_t data_bytes = n_samples * 2u;
	const uint32_t riff_size = 36u + data_bytes;
	std::string out;
	out.reserve(44u + data_bytes);
	auto put_u16 = [&](uint16_t v) {
		out.push_back(static_cast<char>(v & 0xffu));
		out.push_back(static_cast<char>((v >> 8u) & 0xffu));
	};
	auto put_u32 = [&](uint32_t v) {
		out.push_back(static_cast<char>(v & 0xffu));
		out.push_back(static_cast<char>((v >> 8u) & 0xffu));
		out.push_back(static_cast<char>((v >> 16u) & 0xffu));
		out.push_back(static_cast<char>((v >> 24u) & 0xffu));
	};
	out.append("RIFF", 4u);
	put_u32(riff_size);
	out.append("WAVEfmt ", 8u);
	put_u32(16u);
	put_u16(1u);
	put_u16(1u);
	put_u32(sample_rate);
	put_u32(sample_rate * 2u);
	put_u16(2u);
	put_u16(16u);
	out.append("data", 4u);
	put_u32(data_bytes);
	for (uint32_t i = 0u; i < n_samples; ++i) {
		const double s = std::sin(6.283185307179586 * 440.0 * i / sample_rate);
		const int16_t v = static_cast<int16_t>(s * 12000.0);
		put_u16(static_cast<uint16_t>(v));
	}
	return out;
}

void test_image_caps_and_url_policy()
{
	const std::string uri8x8 = png_data_uri(8u, 8u);

	/* 1. max_images enforcement */
	{
		MediaIngestLimits lim;
		lim.max_images = 2u;
		MediaIngest ing;
		std::string err;
		CHECK_MSG(media_ingest_image(uri8x8, VisionDetailLevel::Low, false, lim, ing,
		                             &err) == 0,
		          err);
		CHECK_MSG(media_ingest_image(uri8x8, VisionDetailLevel::High, false, lim, ing,
		                             &err) == 0,
		          err);
		CHECK(ing.images.size() == 2u);
		CHECK(ing.details.size() == 2u);
		CHECK(ing.details[0] == VisionDetailLevel::Low);
		CHECK(ing.details[1] == VisionDetailLevel::High);

		err.clear();
		CHECK(media_ingest_image(uri8x8, VisionDetailLevel::Auto, false, lim, ing, &err) ==
		      -EINVAL);
		CHECK_MSG(err.find("too many images") != std::string::npos, err);
	}

	/* 2. max_decoded_pixels enforcement across multiple images */
	{
		MediaIngestLimits lim;
		lim.max_images = 10u;
		lim.max_decoded_pixels = 100u; /* 8x8 = 64 px; 2nd image makes 128 > 100 */
		MediaIngest ing;
		std::string err;
		CHECK_MSG(media_ingest_image(uri8x8, VisionDetailLevel::Auto, false, lim, ing,
		                             &err) == 0,
		          err);
		err.clear();
		CHECK(media_ingest_image(uri8x8, VisionDetailLevel::Auto, false, lim, ing, &err) ==
		      -EINVAL);
		CHECK_MSG(err.find("pixel") != std::string::npos, err);
	}

	/* 3. file:// URL rejection (allow_local_files is always false) and remote URL blocking */
	{
		MediaIngestLimits lim;
		lim.allow_remote_urls = false;
		MediaIngest ing;
		std::string err;
		CHECK(media_ingest_image("file:///etc/passwd", VisionDetailLevel::Auto, false, lim,
		                         ing, &err) == -EINVAL);
		CHECK(!err.empty());

		err.clear();
		CHECK(media_ingest_image("http://127.0.0.1/image.png", VisionDetailLevel::Auto,
		                         false, lim, ing, &err) == -EINVAL);
		CHECK(!err.empty());
	}
}

void test_video_validation_and_ingest()
{
	const std::string gif_uri = make_2frame_gif_uri();
	MediaIngestLimits lim;

	/* Non-user role rejected */
	{
		MediaIngest ing;
		std::string err;
		CHECK(media_ingest_video(gif_uri, 1.0, 4u, VisionDetailLevel::Auto, false, true,
		                         lim, ing, &err) == -EINVAL);
		CHECK(!err.empty());
	}

	/* Out-of-range fps rejected */
	for (double bad_fps : {0.0, 0.05, 30.5, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
		MediaIngest ing;
		std::string err;
		CHECK(media_ingest_video(gif_uri, bad_fps, 4u, VisionDetailLevel::Auto, true, true,
		                         lim, ing, &err) == -EINVAL);
		CHECK(!err.empty());
	}

	/* max_frames == 0 rejected */
	{
		MediaIngest ing;
		std::string err;
		CHECK(media_ingest_video(gif_uri, 1.0, 0u, VisionDetailLevel::Auto, true, true, lim,
		                         ing, &err) == -EINVAL);
		CHECK(!err.empty());
	}

	/* file:// rejected */
	{
		MediaIngest ing;
		std::string err;
		CHECK(media_ingest_video("file:///tmp/nonexistent.mp4", 1.0, 4u,
		                         VisionDetailLevel::Auto, true, true, lim, ing,
		                         &err) == -EINVAL);
		CHECK(!err.empty());
	}

	/* Native video vs frame expansion */
	{
		MediaIngest ing_native;
		std::string err;
		CHECK_MSG(media_ingest_video(gif_uri, 1.0, 4u, VisionDetailLevel::Low, true, true,
		                             lim, ing_native, &err) == 0,
		          err);
		CHECK(ing_native.videos.size() == 1u);
		CHECK(ing_native.video_details.size() == 1u);
		CHECK(ing_native.video_details[0] == VisionDetailLevel::Low);

		MediaIngest ing_frames;
		CHECK_MSG(media_ingest_video(gif_uri, 1.0, 4u, VisionDetailLevel::High, true, false,
		                             lim, ing_frames, &err) == 0,
		          err);
		CHECK(ing_frames.videos.empty());
		CHECK(ing_frames.images.size() >= 1u);
		CHECK(ing_frames.details.size() == ing_frames.images.size());
	}
}

void test_ref_audio_and_openai_audio_decoding()
{
	const std::string wav = make_wav_pcm16(16000u, 0.25f);
	const std::string b64_wav =
		b64_encode(reinterpret_cast<const uint8_t *>(wav.data()), wav.size());

	/* data:audio/wav;base64, stripping and extension hint */
	{
		std::vector<uint8_t> bytes;
		std::string hint;
		std::string err;
		CHECK_MSG(media_decode_ref_audio_uri("data:audio/wav;base64," + b64_wav, bytes,
		                                     hint, &err) == 0,
		          err);
		CHECK(hint == "wav");
		CHECK(bytes.size() == wav.size());

		std::string legacy_hint;
		std::vector<uint8_t> legacy_bytes;
		CHECK_MSG(decode_ref_audio_b64_or_data_uri("data:audio/flac;base64," + b64_wav,
		                                           legacy_bytes, legacy_hint, &err) == 0,
		          err);
		CHECK(legacy_hint == "ref.flac");

		std::vector<uint8_t> uc_bytes;
		std::string uc_hint;
		CHECK_MSG(media_decode_ref_audio_uri("DATA:AUDIO/MP3;BASE64," + b64_wav, uc_bytes,
		                                     uc_hint, &err) == 0,
		          err);
		CHECK(uc_hint == "mp3");
		CHECK(uc_bytes.size() == wav.size());
	}

	/* Missing comma or non-base64 rejected */
	{
		std::vector<uint8_t> bytes;
		std::string hint;
		std::string err;
		CHECK(media_decode_ref_audio_uri("data:audio/wav;base64", bytes, hint, &err) ==
		      -EINVAL);
		CHECK(media_decode_ref_audio_uri("data:audio/wav,abc", bytes, hint, &err) ==
		      -EINVAL);
	}

	/* kDefaultMaxRefAudioBytes cap enforcement */
	{
		const size_t over_b64_len = ((kDefaultMaxRefAudioBytes + 64u + 2u) / 3u) * 4u;
		std::string oversized(over_b64_len, 'A');
		std::vector<uint8_t> bytes;
		std::string hint;
		std::string err;
		const int rc = media_decode_ref_audio_uri(oversized, bytes, hint, &err);
		CHECK(rc == -EFBIG);
		CHECK(!err.empty());
	}

	/* OpenAI input_audio decode & format validation */
	{
		JsonValue part = JsonValue::make_object();
		JsonValue ia = JsonValue::make_object();
		ia["data"] = b64_wav;
		ia["format"] = "wav";
		part["input_audio"] = std::move(ia);

		std::vector<float> pcm;
		std::string err;
		CHECK_MSG(media_decode_openai_input_audio(part, pcm, &err) == 0, err);
		CHECK(!pcm.empty());

		JsonValue bad = JsonValue::make_object();
		JsonValue bad_ia = JsonValue::make_object();
		bad_ia["data"] = b64_wav;
		bad_ia["format"] = "../wav";
		bad["input_audio"] = std::move(bad_ia);
		err.clear();
		CHECK(media_decode_openai_input_audio(bad, pcm, &err) == -EINVAL);
		CHECK(!err.empty());
	}
}

} /* namespace */

int main()
{
	test_image_caps_and_url_policy();
	test_video_validation_and_ingest();
	test_ref_audio_and_openai_audio_decoding();
	if (g_fails != 0) {
		std::fprintf(stderr, "[FAIL] test_media_ingest: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_media_ingest\n");
	return 0;
}
