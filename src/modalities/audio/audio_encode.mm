/*
 * Cinder: engine/audio_encode.mm
 *
 * Native macOS AudioToolbox audio container encoder for FLAC and M4A/AAC,
 * delegating WAV and raw PCM S16LE to audio_encode_wav_or_pcm().
 *
 * Compiled with -ObjC++ -fno-objc-arc: every CF/ObjC object is released manually.
 */
#include "modalities/audio/audio_encode.h"

#import <AudioToolbox/AudioToolbox.h>
#import <Foundation/Foundation.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cinder
{
namespace
{

constexpr uint32_t kMinEncodeSampleRate = 8000u;
constexpr uint32_t kMaxEncodeSampleRate = 192000u;
constexpr UInt32 kEncodeChunkFrames = 16384u;
constexpr UInt32 kTargetAacBitrate = 128000u;

int fail(std::string *err, const char *msg, int code)
{
	if (err)
		*err = msg;
	return code;
}

struct TempDirGuard {
	std::string dir;
	std::string file;
	TempDirGuard() = default;
	TempDirGuard(const TempDirGuard &) = delete;
	TempDirGuard &operator=(const TempDirGuard &) = delete;
	~TempDirGuard()
	{
		if (!file.empty())
			::unlink(file.c_str());
		if (!dir.empty())
			::rmdir(dir.c_str());
	}
};

struct FdGuard {
	int fd = -1;
	explicit FdGuard(int f) : fd(f) {}
	FdGuard(const FdGuard &) = delete;
	FdGuard &operator=(const FdGuard &) = delete;
	~FdGuard()
	{
		if (fd >= 0)
			::close(fd);
	}
};

struct ExtAudioFileGuard {
	ExtAudioFileRef id = nullptr;
	ExtAudioFileGuard() = default;
	ExtAudioFileGuard(const ExtAudioFileGuard &) = delete;
	ExtAudioFileGuard &operator=(const ExtAudioFileGuard &) = delete;
	~ExtAudioFileGuard()
	{
		if (id)
			ExtAudioFileDispose(id);
	}
};

void configure_aac_bitrate(ExtAudioFileRef ext)
{
	AudioConverterRef conv = nullptr;
	UInt32 prop_sz = sizeof(conv);
	if (ExtAudioFileGetProperty(ext, kExtAudioFileProperty_AudioConverter, &prop_sz, &conv) !=
	            noErr ||
	    conv == nullptr) {
		return;
	}

	UInt32 target = kTargetAacBitrate;
	UInt32 rates_sz = 0u;
	if (AudioConverterGetPropertyInfo(conv, kAudioConverterApplicableEncodeBitRates, &rates_sz,
	                                  nullptr) == noErr &&
	    rates_sz >= sizeof(AudioValueRange)) {
		const size_t n_ranges = rates_sz / sizeof(AudioValueRange);
		std::vector<AudioValueRange> ranges(n_ranges);
		if (AudioConverterGetProperty(conv, kAudioConverterApplicableEncodeBitRates,
		                              &rates_sz, ranges.data()) == noErr) {
			bool matched = false;
			Float64 best_val = 0.0;
			Float64 best_dist = std::numeric_limits<double>::infinity();
			for (const AudioValueRange &r : ranges) {
				if (r.mMinimum <= 0.0 && r.mMaximum <= 0.0)
					continue;
				if (static_cast<Float64>(target) >= r.mMinimum &&
				    static_cast<Float64>(target) <= r.mMaximum) {
					matched = true;
					break;
				}
				const Float64 cand = (static_cast<Float64>(target) < r.mMinimum)
				                             ? r.mMinimum
				                             : r.mMaximum;
				const Float64 dist = std::fabs(cand - static_cast<Float64>(target));
				if (dist < best_dist) {
					best_dist = dist;
					best_val = cand;
				}
			}
			if (!matched && best_val > 0.0)
				target = static_cast<UInt32>(std::llround(best_val));
		}
	}

	if (AudioConverterSetProperty(conv, kAudioConverterEncodeBitRate, sizeof(target),
	                              &target) == noErr) {
		CFArrayRef cfg = nullptr;
		UInt32 cfg_sz = sizeof(cfg);
		if (AudioConverterGetProperty(conv, kAudioConverterPropertySettings, &cfg_sz,
		                              &cfg) == noErr &&
		    cfg != nullptr) {
			ExtAudioFileSetProperty(ext, kExtAudioFileProperty_ConverterConfig, cfg_sz,
			                        &cfg);
			CFRelease(cfg);
		}
	}
}

int read_entire_file(const std::string &path, std::vector<uint8_t> &out, std::string *err)
{
	FdGuard fg(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
	if (fg.fd < 0)
		return fail(err, "failed to open encoded audio file", -(errno ? errno : EIO));

	struct stat st;
	std::memset(&st, 0, sizeof(st));
	if (::fstat(fg.fd, &st) != 0)
		return fail(err, "failed to stat encoded audio file", -(errno ? errno : EIO));
	if (!S_ISREG(st.st_mode) || st.st_uid != ::geteuid())
		return fail(err, "encoded audio file failed ownership or type check", -EACCES);
	if (st.st_size > 0) {
		if (static_cast<uint64_t>(st.st_size) >
		    static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
			return fail(err, "encoded audio file too large", -EOVERFLOW);
		}
		out.reserve(static_cast<size_t>(st.st_size));
	}

	uint8_t buf[65536];
	for (;;) {
		const ssize_t r = ::read(fg.fd, buf, sizeof(buf));
		if (r < 0) {
			if (errno == EINTR)
				continue;
			return fail(err, "failed to read encoded audio file",
			            -(errno ? errno : EIO));
		}
		if (r == 0)
			break;
		out.insert(out.end(), buf, buf + static_cast<size_t>(r));
	}
	return 0;
}

bool verify_magic(TtsAudioFormat fmt, const std::vector<uint8_t> &bytes)
{
	if (fmt == TtsAudioFormat::Flac)
		return bytes.size() >= 4u && std::memcmp(bytes.data(), "fLaC", 4u) == 0;
	if (fmt == TtsAudioFormat::Aac)
		return bytes.size() >= 12u && std::memcmp(bytes.data() + 4u, "ftyp", 4u) == 0;
	return false;
}

} /* namespace */

int audio_encode_bytes(const float *pcm, size_t n_samples, uint32_t sample_rate, TtsAudioFormat fmt,
                       std::vector<uint8_t> &out, std::string *err)
{
	out.clear();
	if (!pcm && n_samples > 0u)
		return fail(err, "null PCM buffer with non-zero sample count", -EINVAL);
	if (sample_rate < kMinEncodeSampleRate || sample_rate > kMaxEncodeSampleRate)
		return fail(err, "sample_rate must be in [8000, 192000]", -EINVAL);

	if (fmt == TtsAudioFormat::Wav || fmt == TtsAudioFormat::Pcm)
		return audio_encode_wav_or_pcm(pcm, n_samples, sample_rate, fmt, out, err);

	if (fmt != TtsAudioFormat::Flac && fmt != TtsAudioFormat::Aac)
		return fail(err, "unsupported audio format", -EINVAL);
	if (n_samples == 0u)
		return fail(err, "cannot encode zero samples to compressed audio format", -EINVAL);

	@autoreleasepool {
		NSString *ns_tmp = NSTemporaryDirectory();
		std::string dir = (ns_tmp && [ns_tmp length] > 0u)
		                          ? std::string([ns_tmp UTF8String])
		                          : std::string("/tmp/");
		if (!dir.empty() && dir.back() != '/')
			dir.push_back('/');

		const std::string ext_str = (fmt == TtsAudioFormat::Flac) ? ".flac" : ".m4a";
		std::string dir_tmpl = dir + "cinder-enc-XXXXXX";

		TempDirGuard temp;
		char *created_dir = ::mkdtemp(&dir_tmpl[0]);
		if (!created_dir)
			return fail(err, "failed to create temporary audio encode directory",
			            -(errno ? errno : EIO));
		temp.dir = created_dir;
		temp.file = temp.dir + "/out" + ext_str;

		NSString *ns_path = [NSString stringWithUTF8String:temp.file.c_str()];
		NSURL *url = ns_path ? [NSURL fileURLWithPath:ns_path] : nil;
		if (url == nil)
			return fail(err, "failed to create NSURL for audio encode output", -EINVAL);

		AudioStreamBasicDescription out_asbd;
		std::memset(&out_asbd, 0, sizeof(out_asbd));
		out_asbd.mSampleRate = static_cast<Float64>(sample_rate);
		out_asbd.mChannelsPerFrame = 1u;

		AudioFileTypeID file_type = kAudioFileM4AType;
		if (fmt == TtsAudioFormat::Flac) {
			file_type = kAudioFileFLACType;
			out_asbd.mFormatID = kAudioFormatFLAC;
			out_asbd.mFormatFlags = kAppleLosslessFormatFlag_16BitSourceData;
			/* macOS AudioToolbox defaults FLAC to 4608-sample blocks and drops audio
			 * if total frames < mFramesPerPacket; pick a smaller standard block size
			 * for short utterances (>= 192 samples / 8 ms @ 24 kHz). */
			if (n_samples < 576u)
				out_asbd.mFramesPerPacket = 192u;
			else if (n_samples < 1152u)
				out_asbd.mFramesPerPacket = 576u;
			else if (n_samples < 4608u)
				out_asbd.mFramesPerPacket = 1152u;
		} else {
			file_type = kAudioFileM4AType;
			out_asbd.mFormatID = kAudioFormatMPEG4AAC;
		}

		ExtAudioFileGuard ext_file;
		CFURLRef cf_url = (__bridge CFURLRef)url;
		OSStatus st = ExtAudioFileCreateWithURL(cf_url, file_type, &out_asbd, nullptr,
		                                        kAudioFileFlags_EraseFile, &ext_file.id);
		if (st != noErr || ext_file.id == nullptr)
			return fail(err, "ExtAudioFileCreateWithURL failed", -EIO);

		AudioStreamBasicDescription in_asbd;
		std::memset(&in_asbd, 0, sizeof(in_asbd));
		in_asbd.mSampleRate = static_cast<Float64>(sample_rate);
		in_asbd.mFormatID = kAudioFormatLinearPCM;
		in_asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
		in_asbd.mBitsPerChannel = 32u;
		in_asbd.mChannelsPerFrame = 1u;
		in_asbd.mFramesPerPacket = 1u;
		in_asbd.mBytesPerFrame = sizeof(float);
		in_asbd.mBytesPerPacket = sizeof(float);

		st = ExtAudioFileSetProperty(ext_file.id, kExtAudioFileProperty_ClientDataFormat,
		                             sizeof(in_asbd), &in_asbd);
		if (st != noErr)
			return fail(err, "ExtAudioFileSetProperty(ClientDataFormat) failed", -EIO);

		if (fmt == TtsAudioFormat::Aac)
			configure_aac_bitrate(ext_file.id);

		std::vector<float> chunk(kEncodeChunkFrames, 0.0f);
		size_t offset = 0u;
		while (offset < n_samples) {
			const UInt32 n_chunk = static_cast<UInt32>(
				std::min<size_t>(n_samples - offset, kEncodeChunkFrames));
			for (UInt32 i = 0u; i < n_chunk; ++i) {
				const float s = pcm[offset + i];
				if (!std::isfinite(s))
					chunk[i] = 0.0f;
				else if (s > 1.0f)
					chunk[i] = 1.0f;
				else if (s < -1.0f)
					chunk[i] = -1.0f;
				else
					chunk[i] = s;
			}

			AudioBufferList abl;
			std::memset(&abl, 0, sizeof(abl));
			abl.mNumberBuffers = 1u;
			abl.mBuffers[0].mNumberChannels = 1u;
			abl.mBuffers[0].mDataByteSize = n_chunk * sizeof(float);
			abl.mBuffers[0].mData = chunk.data();

			st = ExtAudioFileWrite(ext_file.id, n_chunk, &abl);
			if (st != noErr)
				return fail(err, "ExtAudioFileWrite failed", -EIO);
			offset += n_chunk;
		}

		ExtAudioFileRef raw_ext = ext_file.id;
		ext_file.id = nullptr;
		st = ExtAudioFileDispose(raw_ext);
		if (st != noErr)
			return fail(err, "ExtAudioFileDispose failed", -EIO);

		const int rrc = read_entire_file(temp.file, out, err);
		if (rrc != 0) {
			out.clear();
			return rrc;
		}
		if (out.empty() || !verify_magic(fmt, out)) {
			out.clear();
			return fail(err, "encoded audio output failed container magic verification",
			            -EIO);
		}
		return 0;
	}
}

} /* namespace cinder */
