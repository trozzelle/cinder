/*
 * Cinder: tests/test_engine_audio_decode.mm
 *
 * Offline ASan/UBSan test suite for engine/audio_decode.{h,mm}:
 *   - In-memory and file WAV decode (16 kHz mono and 44.1 kHz stereo PCM16 resampled to
 *     16 kHz mono, verified via spectral frequency peak check)
 *   - Synthesized M4A (ExtAudioFileCreateWithURL) and MP4/MOV with video+audio tracks
 *     (AVAssetWriter) exercising both AudioToolbox and AVFoundation fallback paths
 *   - Error & security boundaries: empty (-EINVAL), corrupt (-EINVAL), oversized (-EFBIG),
 *     duration cap (-EFBIG), directory (-EISDIR), non-blocking FIFO (-EINVAL), zero temp leaks
 */
#include "modalities/audio/audio_decode.h"

#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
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

template <class T> struct CFPtr {
	T p = nullptr;
	CFPtr() = default;
	explicit CFPtr(T v) : p(v) {}
	CFPtr(const CFPtr &) = delete;
	CFPtr &operator=(const CFPtr &) = delete;
	~CFPtr()
	{
		if (p)
			CFRelease(p);
	}
};

template <class T> struct ObjCPtr {
	T p = nil;
	ObjCPtr() = default;
	explicit ObjCPtr(T v) : p(v) {}
	ObjCPtr(const ObjCPtr &) = delete;
	ObjCPtr &operator=(const ObjCPtr &) = delete;
	~ObjCPtr()
	{
		if (p)
			[p release];
	}
};

struct SemGuard {
	dispatch_semaphore_t s = nullptr;
	explicit SemGuard(long val) : s(dispatch_semaphore_create(val)) {}
	SemGuard(const SemGuard &) = delete;
	SemGuard &operator=(const SemGuard &) = delete;
	~SemGuard()
	{
		if (s)
			dispatch_release(s);
	}
};

size_t count_cinder_aud_temps()
{
	@autoreleasepool {
		NSString *ns_tmp = NSTemporaryDirectory();
		fs::path dir = (ns_tmp && [ns_tmp length] > 0u) ? fs::path([ns_tmp UTF8String])
		                                                : fs::path("/tmp");
		std::error_code ec;
		size_t count = 0u;
		for (const auto &entry : fs::directory_iterator(dir, ec)) {
			const std::string name = entry.path().filename().string();
			if (name.rfind("cinder-aud-", 0u) == 0u)
				++count;
		}
		return count;
	}
}

std::vector<uint8_t> read_file_bytes(const fs::path &p)
{
	std::ifstream ifs(p, std::ios::binary | std::ios::ate);
	if (!ifs)
		return {};
	const auto sz = ifs.tellg();
	if (sz <= 0)
		return {};
	std::vector<uint8_t> out(static_cast<size_t>(sz));
	ifs.seekg(0);
	ifs.read(reinterpret_cast<char *>(out.data()), sz);
	return ifs ? out : std::vector<uint8_t>{};
}

void write_le16(std::vector<uint8_t> &dst, uint16_t v)
{
	dst.push_back(static_cast<uint8_t>(v & 0xFFu));
	dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void write_le32(std::vector<uint8_t> &dst, uint32_t v)
{
	dst.push_back(static_cast<uint8_t>(v & 0xFFu));
	dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
	dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
	dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

std::vector<uint8_t> make_sine_wav_pcm16(uint32_t sample_rate, uint16_t channels, double dur_sec,
                                         double freq_hz, float amp = 0.5f)
{
	const uint32_t n_frames = static_cast<uint32_t>(std::llround(dur_sec * sample_rate));
	const uint32_t data_bytes = n_frames * channels * 2u;
	std::vector<uint8_t> out;
	out.reserve(44u + data_bytes);

	out.insert(out.end(), {'R', 'I', 'F', 'F'});
	write_le32(out, 36u + data_bytes);
	out.insert(out.end(), {'W', 'A', 'V', 'E'});
	out.insert(out.end(), {'f', 'm', 't', ' '});
	write_le32(out, 16u);
	write_le16(out, 1u); /* PCM */
	write_le16(out, channels);
	write_le32(out, sample_rate);
	write_le32(out, sample_rate * channels * 2u);
	write_le16(out, static_cast<uint16_t>(channels * 2u));
	write_le16(out, 16u);
	out.insert(out.end(), {'d', 'a', 't', 'a'});
	write_le32(out, data_bytes);

	constexpr double kTwoPi = 6.28318530717958647692;
	for (uint32_t i = 0u; i < n_frames; ++i) {
		const double s =
			amp * std::sin(kTwoPi * freq_hz * static_cast<double>(i) / sample_rate);
		const int32_t q = std::clamp<int32_t>(
			static_cast<int32_t>(std::llround(s * 32767.0)), -32768, 32767);
		const uint16_t u = static_cast<uint16_t>(static_cast<int16_t>(q));
		for (uint16_t c = 0u; c < channels; ++c)
			write_le16(out, u);
	}
	return out;
}

std::vector<uint8_t> make_stereo_wav_pcm16(uint32_t sample_rate, double dur_sec, double freq_l_hz,
                                           float amp_l, double freq_r_hz, float amp_r)
{
	constexpr uint16_t kChannels = 2u;
	const uint32_t n_frames = static_cast<uint32_t>(std::llround(dur_sec * sample_rate));
	const uint32_t data_bytes = n_frames * kChannels * 2u;
	std::vector<uint8_t> out;
	out.reserve(44u + data_bytes);

	out.insert(out.end(), {'R', 'I', 'F', 'F'});
	write_le32(out, 36u + data_bytes);
	out.insert(out.end(), {'W', 'A', 'V', 'E'});
	out.insert(out.end(), {'f', 'm', 't', ' '});
	write_le32(out, 16u);
	write_le16(out, 1u); /* PCM */
	write_le16(out, kChannels);
	write_le32(out, sample_rate);
	write_le32(out, sample_rate * kChannels * 2u);
	write_le16(out, static_cast<uint16_t>(kChannels * 2u));
	write_le16(out, 16u);
	out.insert(out.end(), {'d', 'a', 't', 'a'});
	write_le32(out, data_bytes);

	constexpr double kTwoPi = 6.28318530717958647692;
	auto quant_sample = [](double s) -> uint16_t {
		const int32_t q = std::clamp<int32_t>(
			static_cast<int32_t>(std::llround(s * 32767.0)), -32768, 32767);
		return static_cast<uint16_t>(static_cast<int16_t>(q));
	};
	for (uint32_t i = 0u; i < n_frames; ++i) {
		const double sl =
			amp_l * std::sin(kTwoPi * freq_l_hz * static_cast<double>(i) / sample_rate);
		const double sr =
			amp_r * std::sin(kTwoPi * freq_r_hz * static_cast<double>(i) / sample_rate);
		write_le16(out, quant_sample(sl));
		write_le16(out, quant_sample(sr));
	}
	return out;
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

void check_spectral_peak(const DecodedAudio &aud, double expected_hz, double expected_dur_sec)
{
	CHECK(aud.sample_rate == 16000u);
	CHECK(!aud.pcm.empty());
	CHECK_NEAR(aud.duration_sec, expected_dur_sec, 0.15);
	for (float s : aud.pcm) {
		if (!std::isfinite(s)) {
			CHECK(false);
			break;
		}
	}
	const double peak = dft_magnitude(aud.pcm, aud.sample_rate, expected_hz);
	const double off1 = dft_magnitude(aud.pcm, aud.sample_rate, expected_hz * 0.5);
	const double off2 = dft_magnitude(aud.pcm, aud.sample_rate, expected_hz * 1.7);
	CHECK(peak > 0.10);
	CHECK(peak > off1 * 15.0);
	CHECK(peak > off2 * 15.0);
}

bool write_synthetic_m4a(const fs::path &path, double dur_sec, double freq_l_hz,
                         uint32_t channels = 1u, double freq_r_hz = 0.0, float amp_l = 0.5f,
                         float amp_r = 0.5f)
{
	@autoreleasepool {
		std::error_code ec;
		fs::remove(path, ec);

		NSString *ns_path = [NSString stringWithUTF8String:path.c_str()];
		NSURL *url = ns_path ? [NSURL fileURLWithPath:ns_path] : nil;
		if (!url)
			return false;

		AudioStreamBasicDescription out_asbd{};
		out_asbd.mFormatID = kAudioFormatMPEG4AAC;
		out_asbd.mSampleRate = 44100.0;
		out_asbd.mChannelsPerFrame = channels;

		ExtAudioFileRef ext = nullptr;
		OSStatus st = ExtAudioFileCreateWithURL((__bridge CFURLRef)url, kAudioFileM4AType,
		                                        &out_asbd, nullptr,
		                                        kAudioFileFlags_EraseFile, &ext);
		if (st != noErr || !ext)
			return false;

		AudioStreamBasicDescription in_asbd{};
		in_asbd.mSampleRate = 44100.0;
		in_asbd.mFormatID = kAudioFormatLinearPCM;
		in_asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
		in_asbd.mBitsPerChannel = 32u;
		in_asbd.mChannelsPerFrame = channels;
		in_asbd.mFramesPerPacket = 1u;
		in_asbd.mBytesPerFrame = channels * sizeof(float);
		in_asbd.mBytesPerPacket = channels * sizeof(float);

		st = ExtAudioFileSetProperty(ext, kExtAudioFileProperty_ClientDataFormat,
		                             sizeof(in_asbd), &in_asbd);
		if (st != noErr) {
			ExtAudioFileDispose(ext);
			return false;
		}

		const uint32_t total_frames =
			static_cast<uint32_t>(std::llround(dur_sec * 44100.0));
		std::vector<float> pcm(static_cast<size_t>(total_frames) * channels);
		constexpr double kTwoPi = 6.28318530717958647692;
		for (uint32_t i = 0u; i < total_frames; ++i) {
			pcm[static_cast<size_t>(i) * channels] =
				amp_l *
				static_cast<float>(std::sin(kTwoPi * freq_l_hz * i / 44100.0));
			if (channels > 1u) {
				pcm[static_cast<size_t>(i) * channels + 1u] =
					amp_r * static_cast<float>(
							std::sin(kTwoPi * freq_r_hz * i / 44100.0));
			}
		}

		uint32_t offset = 0u;
		while (offset < total_frames) {
			const UInt32 chunk = std::min<UInt32>(total_frames - offset, 4096u);
			AudioBufferList abl{};
			abl.mNumberBuffers = 1u;
			abl.mBuffers[0].mNumberChannels = channels;
			abl.mBuffers[0].mDataByteSize = chunk * channels * sizeof(float);
			abl.mBuffers[0].mData = pcm.data() + static_cast<size_t>(offset) * channels;
			st = ExtAudioFileWrite(ext, chunk, &abl);
			if (st != noErr) {
				ExtAudioFileDispose(ext);
				return false;
			}
			offset += chunk;
		}

		st = ExtAudioFileDispose(ext);
		return st == noErr;
	}
}

bool write_synthetic_mp4_audio(const fs::path &path, AVFileType file_type, bool with_video,
                               double dur_sec, double freq_l_hz, uint32_t channels = 1u,
                               double freq_r_hz = 0.0, float amp_l = 0.5f, float amp_r = 0.5f)
{
	@autoreleasepool {
		std::error_code ec;
		fs::remove(path, ec);

		NSString *ns_path = [NSString stringWithUTF8String:path.c_str()];
		NSURL *url = ns_path ? [NSURL fileURLWithPath:ns_path] : nil;
		if (!url)
			return false;

		NSError *werr = nil;
		ObjCPtr<AVAssetWriter *> writer([[AVAssetWriter alloc] initWithURL:url
									  fileType:file_type
									     error:&werr]);
		if (!writer.p || werr)
			return false;

		NSDictionary *audio_settings = @{
			AVFormatIDKey : @(kAudioFormatMPEG4AAC),
			AVSampleRateKey : @44100.0,
			AVNumberOfChannelsKey : @(channels),
			AVEncoderBitRateKey : @(channels > 1u ? 128000 : 64000),
		};
		ObjCPtr<AVAssetWriterInput *> audio_in([[AVAssetWriterInput alloc]
			initWithMediaType:AVMediaTypeAudio
			   outputSettings:audio_settings]);
		if (!audio_in.p || ![writer.p canAddInput:audio_in.p])
			return false;
		audio_in.p.expectsMediaDataInRealTime = NO;
		[writer.p addInput:audio_in.p];

		ObjCPtr<AVAssetWriterInput *> video_in;
		ObjCPtr<AVAssetWriterInputPixelBufferAdaptor *> adaptor;
		if (with_video) {
			NSDictionary *vid_settings = @{
				AVVideoCodecKey : AVVideoCodecTypeH264,
				AVVideoWidthKey : @64,
				AVVideoHeightKey : @64,
			};
			video_in.p = [[AVAssetWriterInput alloc] initWithMediaType:AVMediaTypeVideo
								    outputSettings:vid_settings];
			if (!video_in.p || ![writer.p canAddInput:video_in.p])
				return false;
			video_in.p.expectsMediaDataInRealTime = NO;
			NSDictionary *pix_attrs = @{
				(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
				(id)kCVPixelBufferWidthKey : @64,
				(id)kCVPixelBufferHeightKey : @64,
			};
			adaptor.p = [[AVAssetWriterInputPixelBufferAdaptor alloc]
				   initWithAssetWriterInput:video_in.p
				sourcePixelBufferAttributes:pix_attrs];
			if (!adaptor.p)
				return false;
			[writer.p addInput:video_in.p];
		}

		AudioStreamBasicDescription asbd{};
		asbd.mSampleRate = 44100.0;
		asbd.mFormatID = kAudioFormatLinearPCM;
		asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
		asbd.mBitsPerChannel = 32u;
		asbd.mChannelsPerFrame = channels;
		asbd.mFramesPerPacket = 1u;
		asbd.mBytesPerFrame = channels * sizeof(float);
		asbd.mBytesPerPacket = channels * sizeof(float);

		CMAudioFormatDescriptionRef raw_fmt = nullptr;
		if (CMAudioFormatDescriptionCreate(kCFAllocatorDefault, &asbd, 0u, nullptr, 0u,
		                                   nullptr, nullptr, &raw_fmt) != noErr ||
		    !raw_fmt)
			return false;
		CFPtr<CMAudioFormatDescriptionRef> fmt(raw_fmt);

		const uint32_t total_frames =
			static_cast<uint32_t>(std::llround(dur_sec * 44100.0));
		std::vector<float> pcm(static_cast<size_t>(total_frames) * channels);
		constexpr double kTwoPi = 6.28318530717958647692;
		for (uint32_t i = 0u; i < total_frames; ++i) {
			const double s_l = std::sin(kTwoPi * freq_l_hz * i / 44100.0);
			pcm[static_cast<size_t>(i) * channels] = amp_l * static_cast<float>(s_l);
			if (channels > 1u) {
				const double s_r = std::sin(kTwoPi * freq_r_hz * i / 44100.0);
				pcm[static_cast<size_t>(i) * channels + 1u] =
					amp_r * static_cast<float>(s_r);
			}
		}

		if (![writer.p startWriting])
			return false;
		[writer.p startSessionAtSourceTime:kCMTimeZero];

		const int vframes =
			with_video ? std::max(1, static_cast<int>(std::llround(dur_sec * 5.0))) : 0;
		int v_idx = 0;
		uint32_t offset = 0u;
		bool video_done = !with_video;
		bool audio_done = (total_frames == 0u);
		if (audio_done)
			[audio_in.p markAsFinished];

		auto append_one_video = [&]() -> bool {
			CVPixelBufferRef pb = nullptr;
			if (CVPixelBufferCreate(kCFAllocatorDefault, 64, 64,
			                        kCVPixelFormatType_32BGRA, nullptr,
			                        &pb) != kCVReturnSuccess ||
			    !pb)
				return false;
			CVPixelBufferLockBaseAddress(pb, 0);
			std::memset(CVPixelBufferGetBaseAddress(pb), 0x80,
			            CVPixelBufferGetBytesPerRow(pb) * 64u);
			CVPixelBufferUnlockBaseAddress(pb, 0);
			const BOOL ok = [adaptor.p appendPixelBuffer:pb
						withPresentationTime:CMTimeMake(v_idx, 5)];
			CVPixelBufferRelease(pb);
			if (!ok)
				return false;
			++v_idx;
			if (v_idx >= vframes) {
				[video_in.p markAsFinished];
				video_done = true;
			}
			return true;
		};

		auto append_one_audio = [&]() -> bool {
			const uint32_t chunk = std::min<uint32_t>(total_frames - offset, 2048u);
			CMSampleBufferRef raw_sb = nullptr;
			CMSampleTimingInfo timing{};
			timing.duration = CMTimeMake(1, 44100);
			timing.presentationTimeStamp = CMTimeMake(offset, 44100);
			timing.decodeTimeStamp = kCMTimeInvalid;
			const size_t sample_size = channels * sizeof(float);
			if (CMSampleBufferCreate(kCFAllocatorDefault, nullptr, false, nullptr,
			                         nullptr, fmt.p, static_cast<CMItemCount>(chunk), 1,
			                         &timing, 1, &sample_size, &raw_sb) != noErr ||
			    !raw_sb)
				return false;
			CFPtr<CMSampleBufferRef> sb(raw_sb);

			AudioBufferList abl{};
			abl.mNumberBuffers = 1u;
			abl.mBuffers[0].mNumberChannels = channels;
			abl.mBuffers[0].mDataByteSize = chunk * channels * sizeof(float);
			abl.mBuffers[0].mData = pcm.data() + static_cast<size_t>(offset) * channels;
			if (CMSampleBufferSetDataBufferFromAudioBufferList(
				    sb.p, kCFAllocatorDefault, kCFAllocatorDefault, 0u, &abl) !=
			    noErr)
				return false;
			if (![audio_in.p appendSampleBuffer:sb.p]) {
				NSError *err = [writer.p error];
				if (err)
					std::fprintf(stderr, "appendSampleBuffer failed: %s\n",
					             [[err localizedDescription] UTF8String]);
				return false;
			}
			offset += chunk;
			if (offset >= total_frames) {
				[audio_in.p markAsFinished];
				audio_done = true;
			}
			return true;
		};

		/* Interleave video and audio by presentation timestamp so AVAssetWriter's
		 * track interleaver never stalls waiting for the lagging track. */
		int idle_spins = 0;
		while (!video_done || !audio_done) {
			const bool v_ready = !video_done && [video_in.p isReadyForMoreMediaData];
			const bool a_ready = !audio_done && [audio_in.p isReadyForMoreMediaData];
			const double v_pts = static_cast<double>(v_idx) / 5.0;
			const double a_pts = static_cast<double>(offset) / 44100.0;
			bool progressed = false;
			if (v_ready && (!a_ready || v_pts <= a_pts)) {
				if (!append_one_video())
					return false;
				progressed = true;
			} else if (a_ready) {
				if (!append_one_audio())
					return false;
				progressed = true;
			}
			if (progressed) {
				idle_spins = 0;
			} else {
				if (++idle_spins >= 15000)
					return false;
				::usleep(1000);
			}
		}
		SemGuard sem(0);
		if (!sem.s)
			return false;
		dispatch_semaphore_t raw_sem = sem.s;
		dispatch_retain(raw_sem);
		[writer.p finishWritingWithCompletionHandler:^{
		  dispatch_semaphore_signal(raw_sem);
		  dispatch_release(raw_sem);
		}];
		dispatch_semaphore_wait(sem.s, DISPATCH_TIME_FOREVER);
		return [writer.p status] == AVAssetWriterStatusCompleted;
	}
}

void test_wav_decode(const fs::path &root)
{
	std::string err;
	AudioDecodeOptions opt;

	/* 16 kHz mono WAV (1.0 s @ 440 Hz) */
	const std::vector<uint8_t> wav_16k = make_sine_wav_pcm16(16000u, 1u, 1.0, 440.0);
	DecodedAudio aud_mem;
	CHECK(audio_decode_bytes(wav_16k.data(), wav_16k.size(), "tone.wav", opt, aud_mem, &err) ==
	      0);
	CHECK(aud_mem.pcm.size() == 16000u);
	check_spectral_peak(aud_mem, 440.0, 1.0);

	const fs::path wav_16k_path = root / "mono16k.wav";
	{
		std::ofstream ofs(wav_16k_path, std::ios::binary);
		ofs.write(reinterpret_cast<const char *>(wav_16k.data()),
		          static_cast<std::streamsize>(wav_16k.size()));
	}
	DecodedAudio aud_file;
	CHECK(audio_decode_file(wav_16k_path.string(), opt, aud_file, &err) == 0);
	CHECK(aud_file.pcm.size() == 16000u);
	check_spectral_peak(aud_file, 440.0, 1.0);

	/* 44.1 kHz stereo WAV (1.2 s @ 1000 Hz) resampled to 16 kHz mono */
	const std::vector<uint8_t> wav_44k = make_sine_wav_pcm16(44100u, 2u, 1.2, 1000.0);
	DecodedAudio aud_44k;
	CHECK(audio_decode_bytes(wav_44k.data(), wav_44k.size(), "", opt, aud_44k, &err) == 0);
	check_spectral_peak(aud_44k, 1000.0, 1.2);

	/* Asymmetric stereo WAV: ch0 silent, ch1 carrying 900 Hz tone (AudioToolbox) */
	const std::vector<uint8_t> wav_asym =
		make_stereo_wav_pcm16(44100u, 1.2, 0.0, 0.0f, 900.0, 0.8f);
	DecodedAudio aud_asym;
	CHECK(audio_decode_bytes(wav_asym.data(), wav_asym.size(), "asym.wav", opt, aud_asym,
	                         &err) == 0);
	check_spectral_peak(aud_asym, 900.0, 1.2);

	/* Distinct L/R stereo WAV: ch0 @ 600 Hz, ch1 @ 1100 Hz -> both survive mean downmix */
	const std::vector<uint8_t> wav_dual =
		make_stereo_wav_pcm16(44100u, 1.2, 600.0, 0.6f, 1100.0, 0.6f);
	DecodedAudio aud_dual;
	CHECK(audio_decode_bytes(wav_dual.data(), wav_dual.size(), "dual.wav", opt, aud_dual,
	                         &err) == 0);
	CHECK(aud_dual.sample_rate == 16000u);
	CHECK_NEAR(aud_dual.duration_sec, 1.2, 0.15);
	CHECK(dft_magnitude(aud_dual.pcm, aud_dual.sample_rate, 600.0) > 0.10);
	CHECK(dft_magnitude(aud_dual.pcm, aud_dual.sample_rate, 1100.0) > 0.10);
	CHECK(dft_magnitude(aud_dual.pcm, aud_dual.sample_rate, 300.0) < 0.01);
}

void test_m4a_and_mp4_decode(const fs::path &root)
{
	std::string err;
	AudioDecodeOptions opt;

	/* M4A (AudioToolbox primary + extensionless byte buffer) */
	const fs::path m4a_path = root / "synth.m4a";
	CHECK(write_synthetic_m4a(m4a_path, 1.2, 520.0));
	const std::vector<uint8_t> m4a_bytes = read_file_bytes(m4a_path);
	CHECK(!m4a_bytes.empty());

	DecodedAudio m4a_file;
	CHECK(audio_decode_file(m4a_path.string(), opt, m4a_file, &err) == 0);
	check_spectral_peak(m4a_file, 520.0, 1.2);

	DecodedAudio m4a_mem;
	CHECK(audio_decode_bytes(m4a_bytes.data(), m4a_bytes.size(), "clip.m4a", opt, m4a_mem,
	                         &err) == 0);
	check_spectral_peak(m4a_mem, 520.0, 1.2);

	/* MP4 audio-only */
	const fs::path mp4_path = root / "synth_audio.mp4";
	CHECK(write_synthetic_mp4_audio(mp4_path, AVFileTypeMPEG4, false, 1.2, 660.0));
	const std::vector<uint8_t> mp4_bytes = read_file_bytes(mp4_path);
	CHECK(!mp4_bytes.empty());

	DecodedAudio mp4_file;
	CHECK(audio_decode_file(mp4_path.string(), opt, mp4_file, &err) == 0);
	check_spectral_peak(mp4_file, 660.0, 1.2);

	DecodedAudio mp4_mem;
	CHECK(audio_decode_bytes(mp4_bytes.data(), mp4_bytes.size(), "clip.mp4", opt, mp4_mem,
	                         &err) == 0);
	check_spectral_peak(mp4_mem, 660.0, 1.2);

	/* MOV with H.264 video + AAC audio -> exercises AVFoundation fallback */
	const fs::path mov_path = root / "synth_av.mov";
	CHECK(write_synthetic_mp4_audio(mov_path, AVFileTypeQuickTimeMovie, true, 1.2, 780.0));
	const std::vector<uint8_t> mov_bytes = read_file_bytes(mov_path);
	CHECK(!mov_bytes.empty());

	DecodedAudio mov_file;
	CHECK(audio_decode_file(mov_path.string(), opt, mov_file, &err) == 0);
	check_spectral_peak(mov_file, 780.0, 1.2);

	DecodedAudio mov_mem;
	CHECK(audio_decode_bytes(mov_bytes.data(), mov_bytes.size(), "clip.mov", opt, mov_mem,
	                         &err) == 0);
	check_spectral_peak(mov_mem, 780.0, 1.2);

	/* Asymmetric stereo M4A (ch0 silent, ch1 @ 850 Hz) -> AudioToolbox stereo downmix */
	const fs::path m4a_asym_path = root / "synth_asym_stereo.m4a";
	CHECK(write_synthetic_m4a(m4a_asym_path, 1.2, 0.0, 2u, 850.0, 0.0f, 0.8f));
	const std::vector<uint8_t> m4a_asym_bytes = read_file_bytes(m4a_asym_path);
	CHECK(!m4a_asym_bytes.empty());

	DecodedAudio m4a_asym_file;
	CHECK(audio_decode_file(m4a_asym_path.string(), opt, m4a_asym_file, &err) == 0);
	check_spectral_peak(m4a_asym_file, 850.0, 1.2);

	DecodedAudio m4a_asym_mem;
	CHECK(audio_decode_bytes(m4a_asym_bytes.data(), m4a_asym_bytes.size(), "asym.m4a", opt,
	                         m4a_asym_mem, &err) == 0);
	check_spectral_peak(m4a_asym_mem, 850.0, 1.2);

	/* Asymmetric stereo MOV with H.264 video + stereo AAC (ch0 silent, ch1 @ 780 Hz) ->
	 * AVFoundation stereo downmix */
	const fs::path mov_asym_path = root / "synth_asym_av.mov";
	CHECK(write_synthetic_mp4_audio(mov_asym_path, AVFileTypeQuickTimeMovie, true, 1.2, 0.0, 2u,
	                                780.0, 0.0f, 0.8f));
	const std::vector<uint8_t> mov_asym_bytes = read_file_bytes(mov_asym_path);
	CHECK(!mov_asym_bytes.empty());

	DecodedAudio mov_asym_file;
	CHECK(audio_decode_file(mov_asym_path.string(), opt, mov_asym_file, &err) == 0);
	check_spectral_peak(mov_asym_file, 780.0, 1.2);

	DecodedAudio mov_asym_mem;
	CHECK(audio_decode_bytes(mov_asym_bytes.data(), mov_asym_bytes.size(), "asym.mov", opt,
	                         mov_asym_mem, &err) == 0);
	check_spectral_peak(mov_asym_mem, 780.0, 1.2);

	/* Distinct L/R stereo MOV with video (ch0 @ 600 Hz, ch1 @ 1100 Hz) */
	const fs::path mov_dual_path = root / "synth_dual_av.mov";
	CHECK(write_synthetic_mp4_audio(mov_dual_path, AVFileTypeQuickTimeMovie, true, 1.2, 600.0,
	                                2u, 1100.0, 0.6f, 0.6f));
	DecodedAudio mov_dual_file;
	CHECK(audio_decode_file(mov_dual_path.string(), opt, mov_dual_file, &err) == 0);
	CHECK(mov_dual_file.sample_rate == 16000u);
	CHECK_NEAR(mov_dual_file.duration_sec, 1.2, 0.15);
	CHECK(dft_magnitude(mov_dual_file.pcm, mov_dual_file.sample_rate, 600.0) > 0.10);
	CHECK(dft_magnitude(mov_dual_file.pcm, mov_dual_file.sample_rate, 1100.0) > 0.10);
	CHECK(dft_magnitude(mov_dual_file.pcm, mov_dual_file.sample_rate, 300.0) < 0.01);
}

void test_errors_and_security(const fs::path &root)
{
	std::string err;
	DecodedAudio out;
	AudioDecodeOptions opt;

	/* Empty -> -EINVAL */
	CHECK(audio_decode_bytes(nullptr, 0u, "a.wav", opt, out, &err) == -EINVAL);
	const uint8_t one = 0u;
	CHECK(audio_decode_bytes(&one, 0u, "a.wav", opt, out, &err) == -EINVAL);

	const fs::path empty_file = root / "empty.wav";
	{
		std::ofstream ofs(empty_file, std::ios::binary);
	}
	CHECK(audio_decode_file(empty_file.string(), opt, out, &err) == -EINVAL);

	/* Corrupt bytes -> -EINVAL */
	const char junk[] = "definitely not valid audio data";
	CHECK(audio_decode_bytes(reinterpret_cast<const uint8_t *>(junk), sizeof(junk) - 1u,
	                         "bad.wav", opt, out, &err) == -EINVAL);

	/* Oversized bytes -> -EFBIG */
	const std::vector<uint8_t> wav_1s = make_sine_wav_pcm16(16000u, 1u, 1.0, 440.0);
	AudioDecodeOptions small_bytes_opt;
	small_bytes_opt.max_raw_bytes = 128u;
	CHECK(audio_decode_bytes(wav_1s.data(), wav_1s.size(), "a.wav", small_bytes_opt, out,
	                         &err) == -EFBIG);
	const fs::path wav_1s_path = root / "big_test.wav";
	{
		std::ofstream ofs(wav_1s_path, std::ios::binary);
		ofs.write(reinterpret_cast<const char *>(wav_1s.data()),
		          static_cast<std::streamsize>(wav_1s.size()));
	}
	CHECK(audio_decode_file(wav_1s_path.string(), small_bytes_opt, out, &err) == -EFBIG);

	/* Duration cap -> -EFBIG (2.5 s WAV with max_duration_sec = 1) */
	const std::vector<uint8_t> wav_long = make_sine_wav_pcm16(16000u, 1u, 2.5, 440.0);
	AudioDecodeOptions short_dur_opt;
	short_dur_opt.max_duration_sec = 1u;
	CHECK(audio_decode_bytes(wav_long.data(), wav_long.size(), "long.wav", short_dur_opt, out,
	                         &err) == -EFBIG);

	const fs::path mov_long_path = root / "long.mov";
	CHECK(write_synthetic_mp4_audio(mov_long_path, AVFileTypeQuickTimeMovie, true, 2.5, 440.0));
	CHECK(audio_decode_file(mov_long_path.string(), short_dur_opt, out, &err) == -EFBIG);
	const std::vector<uint8_t> mov_long_bytes = read_file_bytes(mov_long_path);
	CHECK(audio_decode_bytes(mov_long_bytes.data(), mov_long_bytes.size(), "long.mov",
	                         short_dur_opt, out, &err) == -EFBIG);

	/* Directory -> -EISDIR */
	CHECK(audio_decode_file(root.string(), opt, out, &err) == -EISDIR);

	/* FIFO non-blocking -> -EINVAL */
	const fs::path fifo_path = root / "audio_pipe";
	CHECK(::mkfifo(fifo_path.c_str(), 0600) == 0);
	CHECK(audio_decode_file(fifo_path.string(), opt, out, &err) == -EINVAL);
}

} /* namespace */

int main()
{
	const fs::path root =
		fs::temp_directory_path() /
		("cinder_audio_decode_test_" + std::to_string(static_cast<long>(::getpid())));
	std::error_code ec;
	fs::remove_all(root, ec);
	CHECK(fs::create_directories(root, ec));

	const size_t temps_before = count_cinder_aud_temps();

	test_wav_decode(root);
	test_m4a_and_mp4_decode(root);
	test_errors_and_security(root);

	const size_t temps_after = count_cinder_aud_temps();
	CHECK(temps_after == temps_before);

	fs::remove_all(root, ec);

	if (g_failures == 0)
		std::printf("test_engine_audio_decode: PASS\n");
	else
		std::fprintf(stderr, "test_engine_audio_decode: %d failure(s)\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
