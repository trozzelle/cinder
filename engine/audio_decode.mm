/*
 * Cinder: engine/audio_decode.mm
 *
 * Native macOS audio container decoder:
 *   - Primary: AudioToolbox (AudioFileOpenWithCallbacks + ExtAudioFileWrapAudioFileID)
 *     streaming 16 kHz mono FP32 PCM directly from memory with zero temp files.
 *   - Fallback: AVFoundation (AVURLAsset with AVAssetReferenceRestrictionForbidAll +
 *     AVAssetReaderTrackOutput) for MP4/MOV/M4V/WebM and other media containers.
 *
 * Compiled with -ObjC++ -fno-objc-arc: every CF/ObjC object is released manually.
 */
#include "audio_decode.h"

#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>

#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cinder
{
namespace
{

constexpr uint32_t kMaxTargetSampleRate = 192000u;
constexpr UInt32 kAudioReadChunkFrames = 8192u;

int fail(std::string *err, const char *msg, int code)
{
	if (err)
		*err = msg;
	return code;
}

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
	operator T() const
	{
		return p;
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
	operator T() const
	{
		return p;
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

struct FdGuard {
	int fd = -1;
	explicit FdGuard(int f) : fd(f) {}
	FdGuard(const FdGuard &) = delete;
	FdGuard &operator=(const FdGuard &) = delete;
	~FdGuard()
	{
		close_fd();
	}
	void close_fd()
	{
		if (fd >= 0) {
			::close(fd);
			fd = -1;
		}
	}
};

struct TempFileGuard {
	int fd = -1;
	std::string path;
	TempFileGuard() = default;
	TempFileGuard(const TempFileGuard &) = delete;
	TempFileGuard &operator=(const TempFileGuard &) = delete;
	~TempFileGuard()
	{
		close_fd();
		if (!path.empty())
			::unlink(path.c_str());
	}
	void close_fd()
	{
		if (fd >= 0) {
			::close(fd);
			fd = -1;
		}
	}
};

struct AudioFileGuard {
	AudioFileID id = nullptr;
	AudioFileGuard() = default;
	AudioFileGuard(const AudioFileGuard &) = delete;
	AudioFileGuard &operator=(const AudioFileGuard &) = delete;
	~AudioFileGuard()
	{
		if (id)
			AudioFileClose(id);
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

inline uint32_t read_be32(const uint8_t *p)
{
	return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
	       (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

std::string lower_ext(std::string_view hint)
{
	const size_t slash = hint.find_last_of("/\\");
	const size_t dot = hint.find_last_of('.');
	if (dot == std::string_view::npos || (slash != std::string_view::npos && dot < slash))
		return {};
	const std::string_view raw = hint.substr(dot + 1u);
	if (raw.empty() || raw.size() > 8u)
		return {};
	std::string ext = ".";
	for (char c : raw) {
		const unsigned char uc = static_cast<unsigned char>(c);
		if (!std::isalnum(uc))
			return {};
		ext.push_back(static_cast<char>(std::tolower(uc)));
	}
	return ext;
}

AudioFileTypeID hint_for_ext(std::string_view ext)
{
	if (ext == ".wav" || ext == ".wave")
		return kAudioFileWAVEType;
	if (ext == ".mp3")
		return kAudioFileMP3Type;
	if (ext == ".m4a")
		return kAudioFileM4AType;
	if (ext == ".mp4")
		return kAudioFileMPEG4Type;
	if (ext == ".aac")
		return kAudioFileAAC_ADTSType;
	if (ext == ".flac")
		return kAudioFileFLACType;
	if (ext == ".aiff" || ext == ".aif")
		return kAudioFileAIFFType;
	if (ext == ".aifc")
		return kAudioFileAIFCType;
	if (ext == ".caf")
		return kAudioFileCAFType;
	return 0;
}

AudioFileTypeID hint_for_magic(const uint8_t *d, size_t n)
{
	if (!d || n < 4u)
		return 0;
	if (n >= 12u && std::memcmp(d, "RIFF", 4u) == 0 && std::memcmp(d + 8, "WAVE", 4u) == 0)
		return kAudioFileWAVEType;
	if (std::memcmp(d, "fLaC", 4u) == 0)
		return kAudioFileFLACType;
	if (n >= 12u && std::memcmp(d, "FORM", 4u) == 0) {
		if (std::memcmp(d + 8, "AIFF", 4u) == 0)
			return kAudioFileAIFFType;
		if (std::memcmp(d + 8, "AIFC", 4u) == 0)
			return kAudioFileAIFCType;
	}
	if (std::memcmp(d, "caff", 4u) == 0)
		return kAudioFileCAFType;
	if (std::memcmp(d, "ID3", 3u) == 0 ||
	    (d[0] == 0xFFu && (d[1] & 0xE6u) == 0xE2u)) /* MPEG audio frame sync */
		return kAudioFileMP3Type;
	if (n >= 12u && std::memcmp(d + 4, "ftyp", 4u) == 0) {
		if (std::memcmp(d + 8, "M4A ", 4u) == 0 || std::memcmp(d + 8, "M4B ", 4u) == 0)
			return kAudioFileM4AType;
	}
	return 0;
}

std::string detect_container_ext(const uint8_t *d, size_t n, std::string_view hint)
{
	if (d && n >= 4u) {
		if (n >= 12u && std::memcmp(d, "RIFF", 4u) == 0 &&
		    std::memcmp(d + 8, "WAVE", 4u) == 0)
			return ".wav";
		if (std::memcmp(d, "fLaC", 4u) == 0)
			return ".flac";
		if (n >= 12u && std::memcmp(d, "FORM", 4u) == 0 &&
		    std::memcmp(d + 8, "AIFF", 4u) == 0)
			return ".aiff";
		if (std::memcmp(d, "caff", 4u) == 0)
			return ".caf";
		if (std::memcmp(d, "OggS", 4u) == 0)
			return ".ogg";
		if (d[0] == 0x1Au && d[1] == 0x45u && d[2] == 0xDFu && d[3] == 0xA3u)
			return ".webm";
		if (n >= 12u && std::memcmp(d + 4, "ftyp", 4u) == 0) {
			const uint32_t atom_sz = read_be32(d);
			if (atom_sz == 0u || atom_sz == 1u || atom_sz >= 8u) {
				if (std::memcmp(d + 8, "qt  ", 4u) == 0)
					return ".mov";
				if (std::memcmp(d + 8, "M4A ", 4u) == 0 ||
				    std::memcmp(d + 8, "M4B ", 4u) == 0)
					return ".m4a";
				if (std::memcmp(d + 8, "M4V ", 4u) == 0)
					return ".m4v";
				return ".mp4";
			}
		}
		if (std::memcmp(d, "ID3", 3u) == 0 || (d[0] == 0xFFu && (d[1] & 0xE6u) == 0xE2u))
			return ".mp3";
	}
	const std::string ext = lower_ext(hint);
	if (ext == ".mp4" || ext == ".m4a" || ext == ".mov" || ext == ".m4v" || ext == ".webm" ||
	    ext == ".aac" || ext == ".mp3" || ext == ".wav" || ext == ".flac" || ext == ".ogg" ||
	    ext == ".opus" || ext == ".caf" || ext == ".aiff" || ext == ".aif") {
		return ext;
	}
	return ".bin";
}

const char *mime_for_audio_ext(std::string_view ext)
{
	if (ext == ".mp4")
		return "video/mp4";
	if (ext == ".m4a")
		return "audio/mp4";
	if (ext == ".mov")
		return "video/quicktime";
	if (ext == ".m4v")
		return "video/x-m4v";
	if (ext == ".webm")
		return "video/webm";
	if (ext == ".wav")
		return "audio/wav";
	if (ext == ".mp3")
		return "audio/mpeg";
	if (ext == ".aac")
		return "audio/aac";
	if (ext == ".flac")
		return "audio/flac";
	if (ext == ".ogg" || ext == ".opus")
		return "audio/ogg";
	if (ext == ".caf")
		return "audio/x-caf";
	if (ext == ".aiff" || ext == ".aif")
		return "audio/aiff";
	return nullptr;
}

struct MemoryAudioSource {
	const uint8_t *data = nullptr;
	size_t len = 0u;
};

OSStatus mem_read_proc(void *inClientData, SInt64 inPosition, UInt32 requestCount, void *buffer,
                       UInt32 *actualCount)
{
	if (actualCount)
		*actualCount = 0u;
	const auto *src = static_cast<const MemoryAudioSource *>(inClientData);
	if (!src || !buffer || inPosition < 0)
		return kAudioFilePositionError;
	const uint64_t pos = static_cast<uint64_t>(inPosition);
	if (pos >= src->len)
		return noErr;
	const size_t avail = src->len - static_cast<size_t>(pos);
	const UInt32 n = static_cast<UInt32>(std::min<size_t>(avail, requestCount));
	if (n > 0u)
		std::memcpy(buffer, src->data + pos, n);
	if (actualCount)
		*actualCount = n;
	return noErr;
}

SInt64 mem_get_size_proc(void *inClientData)
{
	const auto *src = static_cast<const MemoryAudioSource *>(inClientData);
	return src ? static_cast<SInt64>(src->len) : 0;
}

int validate_options(const AudioDecodeOptions &opt, std::string *err)
{
	if (opt.target_sample_rate == 0u || opt.target_sample_rate > kMaxTargetSampleRate)
		return fail(err, "invalid target_sample_rate", -EINVAL);
	if (opt.max_raw_bytes == 0u)
		return fail(err, "max_raw_bytes must be positive", -EINVAL);
	if (opt.max_duration_sec == 0u)
		return fail(err, "max_duration_sec must be positive", -EINVAL);
	return 0;
}

int decode_audiotoolbox_bytes(const uint8_t *data, size_t len, std::string_view filename_hint,
                              const AudioDecodeOptions &opt, uint64_t max_frames, DecodedAudio &out,
                              std::string *err)
{
	out = DecodedAudio{};
	MemoryAudioSource src{data, len};

	AudioFileGuard af;
	AudioFileTypeID hint = hint_for_magic(data, len);
	if (hint == 0)
		hint = hint_for_ext(lower_ext(filename_hint));

	OSStatus st = AudioFileOpenWithCallbacks(&src, mem_read_proc, nullptr, mem_get_size_proc,
	                                         nullptr, hint, &af.id);
	if (st != noErr && hint != 0) {
		af.id = nullptr;
		st = AudioFileOpenWithCallbacks(&src, mem_read_proc, nullptr, mem_get_size_proc,
		                                nullptr, 0, &af.id);
	}
	if (st != noErr || !af.id)
		return fail(err, "AudioToolbox failed to open audio stream", -EINVAL);

	ExtAudioFileGuard ext;
	st = ExtAudioFileWrapAudioFileID(af.id, false, &ext.id);
	if (st != noErr || !ext.id)
		return fail(err, "ExtAudioFileWrapAudioFileID failed", -EINVAL);

	AudioStreamBasicDescription file_asbd{};
	UInt32 prop_size = sizeof(file_asbd);
	st = ExtAudioFileGetProperty(ext.id, kExtAudioFileProperty_FileDataFormat, &prop_size,
	                             &file_asbd);
	if (st != noErr || !std::isfinite(file_asbd.mSampleRate) || file_asbd.mSampleRate <= 0.0 ||
	    file_asbd.mChannelsPerFrame == 0u || file_asbd.mChannelsPerFrame > 64u) {
		return fail(err, "invalid audio stream format", -EINVAL);
	}

	SInt64 file_frames = 0;
	UInt32 frames_prop_size = sizeof(file_frames);
	if (ExtAudioFileGetProperty(ext.id, kExtAudioFileProperty_FileLengthFrames,
	                            &frames_prop_size, &file_frames) == noErr &&
	    file_frames > 0) {
		const double est_dur = static_cast<double>(file_frames) / file_asbd.mSampleRate;
		if (est_dur > static_cast<double>(opt.max_duration_sec) + 1.0)
			return fail(err, "audio duration exceeds max_duration_sec", -EFBIG);
	}

	AudioStreamBasicDescription client_asbd{};
	client_asbd.mSampleRate = static_cast<Float64>(opt.target_sample_rate);
	client_asbd.mFormatID = kAudioFormatLinearPCM;
	client_asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
	client_asbd.mBitsPerChannel = 32u;
	client_asbd.mChannelsPerFrame = 1u;
	client_asbd.mFramesPerPacket = 1u;
	client_asbd.mBytesPerFrame = sizeof(float);
	client_asbd.mBytesPerPacket = sizeof(float);

	st = ExtAudioFileSetProperty(ext.id, kExtAudioFileProperty_ClientDataFormat,
	                             sizeof(client_asbd), &client_asbd);
	if (st != noErr)
		return fail(err, "failed to configure AudioToolbox PCM output format", -EINVAL);

	std::vector<float> chunk(kAudioReadChunkFrames, 0.0f);
	for (;;) {
		AudioBufferList abl{};
		abl.mNumberBuffers = 1u;
		abl.mBuffers[0].mNumberChannels = 1u;
		abl.mBuffers[0].mDataByteSize = static_cast<UInt32>(chunk.size() * sizeof(float));
		abl.mBuffers[0].mData = chunk.data();

		UInt32 io_frames = kAudioReadChunkFrames;
		st = ExtAudioFileRead(ext.id, &io_frames, &abl);
		if (st != noErr) {
			out = DecodedAudio{};
			return fail(err, "AudioToolbox failed reading audio frames", -EINVAL);
		}
		if (io_frames == 0u)
			break;
		if (static_cast<uint64_t>(io_frames) > max_frames - out.pcm.size()) {
			out = DecodedAudio{};
			return fail(err, "decoded audio duration exceeds max_duration_sec", -EFBIG);
		}
		const size_t prev_sz = out.pcm.size();
		out.pcm.resize(prev_sz + io_frames);
		for (UInt32 i = 0u; i < io_frames; ++i) {
			const float s = chunk[i];
			out.pcm[prev_sz + i] = std::isfinite(s) ? s : 0.0f;
		}
	}

	if (out.pcm.empty())
		return fail(err, "audio stream decoded zero samples", -EINVAL);

	out.sample_rate = opt.target_sample_rate;
	out.duration_sec =
		static_cast<double>(out.pcm.size()) / static_cast<double>(opt.target_sample_rate);
	return 0;
}

struct TrackLoadResult {
	NSArray<AVAssetTrack *> *tracks = nil;
	NSError *error = nil;
};

int decode_avfoundation_url(NSURL *url, const AudioDecodeOptions &opt, uint64_t max_frames,
                            DecodedAudio &out, std::string *err, const char *override_mime)
{
	out = DecodedAudio{};
	if (!url)
		return fail(err, "invalid audio URL", -EINVAL);

	@autoreleasepool {
		NSMutableDictionary *asset_opts = [NSMutableDictionary dictionaryWithDictionary:@{
			AVURLAssetPreferPreciseDurationAndTimingKey : @YES,
			AVURLAssetReferenceRestrictionsKey :
				@(AVAssetReferenceRestrictionForbidAll),
		}];
		if (override_mime && override_mime[0] != '\0') {
			NSString *ns_mime = [NSString stringWithUTF8String:override_mime];
			if (ns_mime)
				[asset_opts setObject:ns_mime forKey:AVURLAssetOverrideMIMETypeKey];
		}
		ObjCPtr<AVURLAsset *> asset([[AVURLAsset alloc] initWithURL:url
								    options:asset_opts]);
		if (!asset.p)
			return fail(err, "failed to initialize AVURLAsset", -EINVAL);

		SemGuard track_sem(0);
		if (!track_sem.s)
			return fail(err, "failed to create dispatch semaphore", -ENOMEM);

		TrackLoadResult track_res;
		TrackLoadResult *track_ptr = &track_res;
		dispatch_semaphore_t track_block_sem = track_sem.s;
		dispatch_retain(track_block_sem);
		[asset.p loadTracksWithMediaType:AVMediaTypeAudio
			       completionHandler:^(NSArray<AVAssetTrack *> *loaded,
			                           NSError *load_err) {
				 track_ptr->tracks = loaded ? [loaded retain] : nil;
				 track_ptr->error = load_err ? [load_err retain] : nil;
				 dispatch_semaphore_signal(track_block_sem);
				 dispatch_release(track_block_sem);
			       }];

		const int64_t track_timeout_ns = 30ll * 1000000000ll;
		if (dispatch_semaphore_wait(
			    track_sem.s, dispatch_time(DISPATCH_TIME_NOW, track_timeout_ns)) != 0) {
			[asset.p cancelLoading];
			dispatch_semaphore_wait(track_sem.s, DISPATCH_TIME_FOREVER);
			ObjCPtr<NSArray<AVAssetTrack *> *> drop_tracks(track_res.tracks);
			ObjCPtr<NSError *> drop_err(track_res.error);
			return fail(err, "timed out loading audio tracks", -ETIMEDOUT);
		}
		ObjCPtr<NSArray<AVAssetTrack *> *> tracks(track_res.tracks);
		ObjCPtr<NSError *> track_err(track_res.error);

		if (track_err.p && (!tracks.p || [tracks.p count] == 0u)) {
			const std::string msg = std::string("failed to load audio track: ") +
			                        [[track_err.p localizedDescription] UTF8String];
			return fail(err, msg.c_str(), -EINVAL);
		}
		if (!tracks.p || [tracks.p count] == 0u)
			return fail(err, "media contains no audio track", -EINVAL);

		AVAssetTrack *track = [tracks.p objectAtIndex:0u];
		CMTime dur_time = [asset.p duration];
		if (!CMTIME_IS_NUMERIC(dur_time) || CMTimeGetSeconds(dur_time) <= 0.0) {
			const CMTime track_dur = [track timeRange].duration;
			if (CMTIME_IS_NUMERIC(track_dur) &&
			    (!CMTIME_IS_NUMERIC(dur_time) || CMTimeGetSeconds(track_dur) > 0.0))
				dur_time = track_dur;
		}
		if (CMTIME_IS_NUMERIC(dur_time)) {
			const double dur_sec = CMTimeGetSeconds(dur_time);
			if (std::isfinite(dur_sec) &&
			    dur_sec > static_cast<double>(opt.max_duration_sec) + 1.0) {
				return fail(err, "audio duration exceeds max_duration_sec", -EFBIG);
			}
		}

		NSError *reader_err = nil;
		ObjCPtr<AVAssetReader *> reader([[AVAssetReader alloc] initWithAsset:asset.p
									       error:&reader_err]);
		if (!reader.p) {
			const std::string msg =
				reader_err ? (std::string("failed to create AVAssetReader: ") +
				              [[reader_err localizedDescription] UTF8String])
				           : std::string("failed to create AVAssetReader");
			return fail(err, msg.c_str(), -EINVAL);
		}

		NSDictionary *out_settings = @{
			AVFormatIDKey : @(kAudioFormatLinearPCM),
			AVSampleRateKey : @(static_cast<double>(opt.target_sample_rate)),
			AVNumberOfChannelsKey : @1,
			AVLinearPCMBitDepthKey : @32,
			AVLinearPCMIsFloatKey : @YES,
			AVLinearPCMIsBigEndianKey : @NO,
			AVLinearPCMIsNonInterleaved : @NO,
		};
		ObjCPtr<AVAssetReaderTrackOutput *> output([[AVAssetReaderTrackOutput alloc]
			 initWithTrack:track
			outputSettings:out_settings]);
		if (!output.p)
			return fail(err, "failed to create AVAssetReaderTrackOutput", -EINVAL);
		output.p.alwaysCopiesSampleData = NO;

		if (![reader.p canAddOutput:output.p])
			return fail(err, "AVAssetReader cannot attach audio track output", -EINVAL);
		[reader.p addOutput:output.p];

		if (![reader.p startReading]) {
			NSError *st_err = [reader.p error];
			const std::string msg =
				st_err ? (std::string("AVAssetReader failed to start: ") +
				          [[st_err localizedDescription] UTF8String])
				       : std::string("AVAssetReader failed to start");
			return fail(err, msg.c_str(), -EINVAL);
		}

		for (;;) {
			CFPtr<CMSampleBufferRef> sb([output.p copyNextSampleBuffer]);
			if (!sb.p)
				break;

			size_t needed_size = 0u;
			OSStatus st = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
				sb.p, &needed_size, nullptr, 0u, nullptr, nullptr, 0u, nullptr);
			if (st != noErr || needed_size < sizeof(AudioBufferList)) {
				[reader.p cancelReading];
				out = DecodedAudio{};
				return fail(err, "failed to inspect audio sample buffer", -EINVAL);
			}

			std::vector<uint8_t> abl_storage(needed_size, 0u);
			AudioBufferList *abl =
				reinterpret_cast<AudioBufferList *>(abl_storage.data());
			CMBlockBufferRef raw_bb = nullptr;
			st = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
				sb.p, nullptr, abl, needed_size, kCFAllocatorDefault,
				kCFAllocatorDefault,
				kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment, &raw_bb);
			CFPtr<CMBlockBufferRef> bb(raw_bb);
			if (st != noErr) {
				[reader.p cancelReading];
				out = DecodedAudio{};
				return fail(err, "failed to read audio sample buffer", -EINVAL);
			}

			for (UInt32 b = 0u; b < abl->mNumberBuffers; ++b) {
				const AudioBuffer &ab = abl->mBuffers[b];
				if (!ab.mData || ab.mDataByteSize == 0u)
					continue;
				if ((ab.mDataByteSize % sizeof(float)) != 0u) {
					[reader.p cancelReading];
					out = DecodedAudio{};
					return fail(err, "unaligned PCM buffer from AVAssetReader",
					            -EINVAL);
				}
				const size_t n_floats = ab.mDataByteSize / sizeof(float);
				if (n_floats > max_frames - out.pcm.size()) {
					[reader.p cancelReading];
					out = DecodedAudio{};
					return fail(
						err,
						"decoded audio duration exceeds max_duration_sec",
						-EFBIG);
				}
				const float *src = static_cast<const float *>(ab.mData);
				const size_t prev_sz = out.pcm.size();
				out.pcm.resize(prev_sz + n_floats);
				for (size_t i = 0u; i < n_floats; ++i) {
					const float s = src[i];
					out.pcm[prev_sz + i] = std::isfinite(s) ? s : 0.0f;
				}
			}
		}

		if ([reader.p status] != AVAssetReaderStatusCompleted) {
			NSError *rd_err = [reader.p error];
			const std::string msg =
				rd_err ? (std::string("AVAssetReader failed: ") +
				          [[rd_err localizedDescription] UTF8String])
				       : std::string("AVAssetReader did not complete");
			out = DecodedAudio{};
			return fail(err, msg.c_str(), -EINVAL);
		}
		if (out.pcm.empty())
			return fail(err, "audio track decoded zero samples", -EINVAL);

		out.sample_rate = opt.target_sample_rate;
		out.duration_sec = static_cast<double>(out.pcm.size()) /
		                   static_cast<double>(opt.target_sample_rate);
		return 0;
	}
}

int decode_avfoundation_bytes(const uint8_t *data, size_t len, const std::string &ext,
                              const char *override_mime, const AudioDecodeOptions &opt,
                              uint64_t max_frames, DecodedAudio &out, std::string *err)
{
	@autoreleasepool {
		NSString *ns_tmp = NSTemporaryDirectory();
		std::string dir = (ns_tmp && [ns_tmp length] > 0u)
		                          ? std::string([ns_tmp UTF8String])
		                          : std::string("/tmp/");
		if (!dir.empty() && dir.back() != '/')
			dir.push_back('/');

		std::string tmpl = dir + "cinder-aud-XXXXXX" + ext;
		TempFileGuard guard;
		guard.fd = ::mkstemps(&tmpl[0], static_cast<int>(ext.size()));
		if (guard.fd < 0)
			return fail(err, "failed to create temporary audio file",
			            -(errno ? errno : EIO));
		guard.path = tmpl;
		if (::fcntl(guard.fd, F_SETFD, FD_CLOEXEC) != 0)
			return fail(err, "failed to set FD_CLOEXEC on temporary audio file",
			            -(errno ? errno : EIO));

		constexpr size_t kWriteChunk = 64u * 1024u * 1024u;
		size_t off = 0u;
		while (off < len) {
			const size_t chunk = std::min<size_t>(len - off, kWriteChunk);
			const ssize_t w = ::write(guard.fd, data + off, chunk);
			if (w < 0) {
				if (errno == EINTR)
					continue;
				return fail(err, "failed to write temporary audio file",
				            -(errno ? errno : EIO));
			}
			if (w == 0)
				return fail(err, "short write to temporary audio file", -EIO);
			off += static_cast<size_t>(w);
		}
		guard.close_fd();

		NSString *ns_path = [NSString stringWithUTF8String:guard.path.c_str()];
		NSURL *url = ns_path ? [NSURL fileURLWithPath:ns_path] : nil;
		return decode_avfoundation_url(url, opt, max_frames, out, err, override_mime);
	}
}

} /* namespace */

int audio_decode_bytes(const uint8_t *data, size_t len, std::string_view filename_hint,
                       const AudioDecodeOptions &opt, DecodedAudio &out, std::string *err)
{
	out = DecodedAudio{};
	const int vrc = validate_options(opt, err);
	if (vrc != 0)
		return vrc;
	if (!data || len == 0u)
		return fail(err, "empty audio payload", -EINVAL);
	if (len > opt.max_raw_bytes)
		return fail(err, "audio payload exceeds max_raw_bytes", -EFBIG);

	const uint64_t max_frames = static_cast<uint64_t>(opt.max_duration_sec) *
	                            static_cast<uint64_t>(opt.target_sample_rate);

	std::string at_err;
	const int at_rc =
		decode_audiotoolbox_bytes(data, len, filename_hint, opt, max_frames, out, &at_err);
	if (at_rc == 0)
		return 0;
	if (at_rc == -EFBIG || at_rc == -ENOMEM)
		return fail(err, at_err.c_str(), at_rc);

	const std::string ext = detect_container_ext(data, len, filename_hint);
	const char *override_mime = mime_for_audio_ext(ext);
	std::string av_err;
	const int av_rc = decode_avfoundation_bytes(data, len, ext, override_mime, opt, max_frames,
	                                            out, &av_err);
	if (av_rc == 0)
		return 0;

	if (av_rc == -EFBIG || av_rc == -ETIMEDOUT || av_rc == -ENOMEM)
		return fail(err, av_err.c_str(), av_rc);
	if (err)
		*err = !av_err.empty() ? av_err : at_err;
	return av_rc;
}

int audio_decode_file(const std::string &path, const AudioDecodeOptions &opt, DecodedAudio &out,
                      std::string *err)
{
	out = DecodedAudio{};
	const int vrc = validate_options(opt, err);
	if (vrc != 0)
		return vrc;

	FdGuard fg(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
	if (fg.fd < 0) {
		const int e = errno ? errno : EIO;
		return fail(err, "cannot open audio file", -e);
	}

	struct stat st{};
	if (::fstat(fg.fd, &st) != 0) {
		const int e = errno ? errno : EIO;
		return fail(err, "cannot stat audio file", -e);
	}
	if (S_ISDIR(st.st_mode))
		return fail(err, "audio path is a directory", -EISDIR);
	if (!S_ISREG(st.st_mode))
		return fail(err, "audio path is not a regular file", -EINVAL);
	if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > opt.max_raw_bytes)
		return fail(err, "audio file exceeds max_raw_bytes", -EFBIG);
	if (st.st_size == 0)
		return fail(err, "empty audio file", -EINVAL);

	char path_buf[PATH_MAX];
	std::string resolved_path = path;
	if (::fcntl(fg.fd, F_GETPATH, path_buf) == 0 && path_buf[0] != '\0')
		resolved_path = path_buf;

	std::vector<uint8_t> bytes;
	bytes.reserve(static_cast<size_t>(st.st_size));
	uint8_t chunk[65536];
	for (;;) {
		const size_t rem = opt.max_raw_bytes - bytes.size();
		const size_t want = (rem >= sizeof(chunk)) ? sizeof(chunk) : (rem + 1u);
		const ssize_t r = ::read(fg.fd, chunk, want);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno ? errno : EIO;
			return fail(err, "error reading audio file", -e);
		}
		if (r == 0)
			break;
		const size_t got = static_cast<size_t>(r);
		if (got > rem)
			return fail(err, "audio file exceeds max_raw_bytes", -EFBIG);
		bytes.insert(bytes.end(), chunk, chunk + got);
	}
	fg.close_fd();

	if (bytes.empty())
		return fail(err, "empty audio file", -EINVAL);

	const uint64_t max_frames = static_cast<uint64_t>(opt.max_duration_sec) *
	                            static_cast<uint64_t>(opt.target_sample_rate);

	std::string at_err;
	const int at_rc = decode_audiotoolbox_bytes(bytes.data(), bytes.size(), resolved_path, opt,
	                                            max_frames, out, &at_err);
	if (at_rc == 0)
		return 0;
	if (at_rc == -EFBIG || at_rc == -ENOMEM)
		return fail(err, at_err.c_str(), at_rc);

	const std::string ext_file = lower_ext(resolved_path);
	const std::string ext_det = detect_container_ext(bytes.data(), bytes.size(), resolved_path);
	const char *override_mime =
		(ext_file == ext_det && !ext_file.empty()) ? nullptr : mime_for_audio_ext(ext_det);

	@autoreleasepool {
		NSString *ns_path = [NSString stringWithUTF8String:resolved_path.c_str()];
		NSURL *url = ns_path ? [NSURL fileURLWithPath:ns_path] : nil;
		std::string av_err;
		const int av_rc =
			decode_avfoundation_url(url, opt, max_frames, out, &av_err, override_mime);
		if (av_rc == 0)
			return 0;
		if (av_rc == -EFBIG || av_rc == -ETIMEDOUT || av_rc == -ENOMEM)
			return fail(err, av_err.c_str(), av_rc);
		if (err)
			*err = !av_err.empty() ? av_err : at_err;
		return av_rc;
	}
}

} /* namespace cinder */
